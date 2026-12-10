"""Run: pytest Code/test_autolabel.py  (no GPU, no model: the detector is a stub)."""
import json
import math
from pathlib import Path

import pytest
import yaml
from PIL import Image, ImageDraw

import autolabel as al

REPO = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load(open(REPO / "config.yaml"))
NAMES, PARENTS = al.load_classes(REPO / "Data/objects_table.csv")


def make_root(tmp_path, recs, n_images=6):
    syn = tmp_path / "synthetic"
    (syn / "images").mkdir(parents=True)
    for i in range(n_images):
        Image.new("RGB", (100, 100), "gray").save(syn / f"images/{i}.png")
    (syn / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return tmp_path


def rec(i, *boxes):
    return {"image": f"synthetic/images/{i}.png", "method": "add_objects", "boxes": list(boxes)}


def box(cls, xyxy, origin="synthetic"):
    return {"class": cls, "xyxy": xyxy, "origin": origin}


def stub(seen=None, boxes=((12, 12, 52, 52),)):
    def detect(img, phrase):
        if seen is not None:
            seen.append(phrase)
        return [] if phrase == "gas cylinder" else [list(b) for b in boxes]
    return detect


def test_classes_and_yolo():
    assert NAMES[0] == "fire_extinguisher" and PARENTS["fake_extinguisher"] == "fire_extinguisher"
    assert al.to_yolo(2, [10, 20, 30, 60], 100, 200) == "2 0.200000 0.200000 0.200000 0.200000"
    assert al.clip_box([-5, 0, 150, 50], 100, 100) == [0, 0, 100, 50]
    assert al.clip_box([float("nan"), 0, 50, 50], 100, 100) is None
    assert al.clip_box([150, 0, 200, 50], 100, 100) is None  # outside the image


def test_only_synthetic_boxes_are_verified(tmp_path):
    recs = [
        rec(0, box("fire_extinguisher", [10, 10, 50, 50])),  # detector agrees
        rec(1, box("fake_extinguisher", [10, 10, 50, 50])),  # lookalike is checked with its parent's phrase
        rec(2, box("gas_cylinder", [10, 10, 50, 50])),  # detector finds nothing
        # a real, hand-drawn gas cylinder box the detector would miss must not reject the image
        rec(3, box("gas_cylinder", [60, 60, 90, 90], "source"), box("fire_extinguisher", [10, 10, 50, 50])),
        rec(4, box("gas_cylinder", [60, 60, 90, 90], "source")),  # scene edit: nothing to verify
        rec(5, box("glass_item", [float("nan"), 0, 50, 50])),
    ]
    root = make_root(tmp_path, recs)
    seen = []
    assert al.run(CFG, root, NAMES, PARENTS, stub(seen)) == {"ok": 4, "rejected": 2}
    out = {e["image"][-5]: e for e in map(json.loads, open(root / "synthetic/autolabel.jsonl"))}
    assert [out[str(i)]["status"] for i in range(6)] == ["ok", "ok", "rejected", "ok", "ok", "rejected"]
    assert "gas_cylinder: detector IoU 0.00" in out["2"]["reason"] and "not finite" in out["5"]["reason"]
    assert seen == ["fire extinguisher", "fire extinguisher", "gas cylinder", "fire extinguisher"]
    lab = root / "synthetic/labels"
    assert (lab / "0.txt").read_text().startswith("0 0.300000 0.300000 0.400000 0.400000")
    assert (lab / "1.txt").read_text().startswith("1 ")  # the lookalike keeps its own class id
    assert len((lab / "3.txt").read_text().splitlines()) == 2 and not (lab / "2.txt").exists()


def test_refine_clips_to_the_image(tmp_path):
    cfg = {**CFG, "autolabel": {**CFG["autolabel"], "refine": True}}
    root = make_root(tmp_path, [rec(0, box("fire_extinguisher", [60, 60, 98, 98]))])
    assert al.run(cfg, root, NAMES, PARENTS, stub(boxes=[(58, 58, 130, 140)])) == {"ok": 1, "rejected": 0}
    vals = [float(v) for v in (root / "synthetic/labels/0.txt").read_text().split()[1:]]
    assert all(0 <= v <= 1 for v in vals) and vals[0] + vals[2] / 2 <= 1.0


def test_room_expansion_rejects_new_scene_objects(tmp_path):
    edited = rec(0, box("gas_cylinder", [35, 35, 50, 50], "source"))
    edited.update(method="scene_edits", edit_type="room_size", factor=2.0, source="source.png")
    root = make_root(tmp_path, [edited])
    Image.new("RGB", (100, 100), "white").save(root / edited["source"])

    def detect(img, phrase):
        if phrase == "column. pillar. ceiling beam":
            return [[20, 20, 50, 50]] if img.getpixel((0, 0)) == (255, 255, 255) else [[35, 35, 50, 50]]
        if phrase == "television. sofa. armchair. table. chair" and img.getpixel((0, 0)) != (255, 255, 255):
            return [[70, 70, 90, 90]]
        return []

    status, reason, _, _ = al.label_image(edited, root, NAMES, PARENTS, CFG, detect)
    assert status == "rejected"
    assert reason == "possible new object in scene edit: television. sofa. armchair. table. chair"


def test_person_at_correct_position_is_rejected_if_too_short(tmp_path):
    edited = rec(0, box("gas_cylinder", [5, 20, 20, 50], "source"))
    edited.update(edit_type="add_people", attributes={"placement": [30, 20, 70, 85], "expected_person_height": 65})
    root = make_root(tmp_path, [edited])
    status, reason, _, _ = al.label_image(edited, root, NAMES, PARENTS, CFG, stub(boxes=[(42, 55, 57, 83)]))
    assert status == "rejected"
    assert reason == "person height 28px differs from scene estimate 65px"
    status, _, _, _ = al.label_image(edited, root, NAMES, PARENTS, CFG, stub(boxes=[(42, 23, 57, 83)]))
    assert status == "ok"


@pytest.mark.parametrize("source_has, edited_has, expected", [
    (False, False, "rejected"),
    (True, True, "rejected"),
    (False, True, "ok"),
])
def test_add_furniture_must_be_detected_and_absent_from_source(tmp_path, source_has, edited_has, expected):
    item = rec(0, box("vent_cover", [5, 5, 20, 20], "source"))
    item.update(edit_type="add_furniture", source="source.png",
                attributes={"furniture": "bench", "placement": [24, 24, 76, 76]})
    root = make_root(tmp_path, [item])
    Image.new("RGB", (100, 100), "white").save(root / "source.png")

    def detect(image, phrase):
        assert phrase == "bench"
        if image.size != (100, 100):
            return []
        present = source_has if image.getpixel((0, 0)) == (255, 255, 255) else edited_has
        return [[25, 25, 75, 75]] if present else []

    status, reason, _, _ = al.label_image(item, root, NAMES, PARENTS, CFG, detect)
    assert status == expected
    if source_has and edited_has:
        assert "already present" in reason
    elif not edited_has:
        assert "no bench detected" in reason


def test_small_sign_crop_uses_same_iou_threshold(tmp_path):
    root = make_root(tmp_path, [rec(0, box("shelter_sign", [40, 45, 60, 55]))])
    item = rec(0, box("shelter_sign", [40, 45, 60, 55]))

    def detector(image, phrase):
        assert phrase == "sign"
        return [] if image.size == (100, 100) else [[24, 24, 44, 34]]

    assert al.label_image(item, root, NAMES, PARENTS, CFG, detector)[0] == "ok"
    assert al.label_image(item, root, NAMES, PARENTS, CFG, lambda img, p: [[1, 1, 4, 4]])[0] == "rejected"


def test_source_pixels_prevent_false_new_object_flag(tmp_path):
    item = rec(0, box("vent_cover", [5, 5, 20, 20], "source"))
    item.update(edit_type="room_style", source="source.png")
    root = make_root(tmp_path, [item])
    source = Image.new("RGB", (100, 100), "gray")
    source.save(root / item["source"])
    edited = source.copy()
    edited.paste("white", (75, 75, 95, 95))
    detector = lambda image, _: [[30, 30, 60, 60]] if image.getpixel((80, 80)) != source.getpixel((80, 80)) else []
    assert al.added_scene_object(item, root, edited, ["window"], 0.4, detector) is None
    edited.paste("black", (30, 30, 60, 60))
    assert al.added_scene_object(item, root, edited, ["window"], 0.4, detector) == "window"


def test_room_size_ignores_whole_ceiling_detection_but_flags_narrow_beam(tmp_path):
    item = rec(0, box("vent_cover", [5, 5, 20, 20], "source"))
    item.update(edit_type="room_size", source="source.png", factor=1.3)
    root = make_root(tmp_path, [item])
    Image.new("RGB", (100, 100), "white").save(root / item["source"])
    edited = Image.new("RGB", (100, 100), "black")
    phrase = "column. pillar. ceiling beam"
    def detect(image, _):
        return [[0, 0, 100, 30]] if image.getpixel((0, 0)) == (0, 0, 0) else []
    assert al.added_scene_object(item, root, edited, [phrase], 0.4, detect) is None
    assert al.added_scene_object(item, root, edited, [phrase], 0.4, lambda image, _: [[20, 12, 80, 20]] if detect(image, _) else []) == phrase


def test_room_size_border_check_rejects_padding_and_blur(tmp_path):
    source = Image.new("RGB", (128, 128), (114, 114, 114))
    draw = ImageDraw.Draw(source)
    for x in range(128):
        draw.line((x, 16, x, 111), fill=(80, 132 if x % 2 else 210, 155))
    source.save(tmp_path / "source.png")
    item = {"source": "source.png", "factor": 2.0}
    genuine = source.copy()
    assert al.room_size_border_issue(item, tmp_path, genuine) is None

    padding = genuine.copy()
    padding.paste((114, 114, 114), (0, 40, 30, 88))
    assert "left: flat gray padding" in al.room_size_border_issue(item, tmp_path, padding)

    blurred = genuine.copy()
    blurred.paste((80, 170, 155), (98, 40, 128, 88))
    assert "right: blurred extension" in al.room_size_border_issue(item, tmp_path, blurred)


def test_resume(tmp_path):
    root = make_root(tmp_path, [rec(0, box("fire_extinguisher", [10, 10, 50, 50])),
                                rec(0, box("fire_extinguisher", [10, 10, 50, 50])),  # duplicate row
                                rec(1, box("fire_extinguisher", [10, 10, 50, 50]))])
    assert al.run(CFG, root, NAMES, PARENTS, stub()) == {"ok": 2, "rejected": 0}
    assert al.run(CFG, root, NAMES, PARENTS, stub()) == {"ok": 0, "rejected": 0}
    syn = root / "synthetic"
    assert len(open(syn / "autolabel.jsonl").readlines()) == 2
    # the label file of image 0 is lost, and a disconnect cut the journal's last line in half
    (syn / "labels/0.txt").unlink()
    lines = open(syn / "autolabel.jsonl").read().splitlines()
    (syn / "autolabel.jsonl").write_text(lines[0] + "\n" + lines[1][:20])
    (syn / "metadata.jsonl").write_text(open(syn / "metadata.jsonl").read() + '{"image": "synthetic/images/2.p')
    assert al.run(CFG, root, NAMES, PARENTS, stub()) == {"ok": 2, "rejected": 0}
    assert (syn / "labels/0.txt").exists() and (syn / "labels/1.txt").exists()
    assert len(open(syn / "autolabel.jsonl").readlines()) == 2


def test_unknown_class_is_an_error(tmp_path):
    root = make_root(tmp_path, [rec(0, box("tv", [0, 0, 9, 9]))])
    with pytest.raises(ValueError):
        al.run(CFG, root, NAMES, PARENTS, stub())


def test_prelabel(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    for n in ("b.jpg", "a.jpg"):
        Image.new("RGB", (100, 80), "gray").save(real / n)
    (real / "annotations.json").write_text("{}")  # not a photo, ignored

    def detect(img, phrase):
        return [[10, 10, 50, 50], [float("nan"), 0, 5, 5]] if phrase == "gas cylinder" else []

    assert al.prelabel(CFG, real, NAMES, detect) == {"images": 2, "boxes": 2}
    coco = json.load(open(real / "prelabels.json"))
    assert [i["file_name"] for i in coco["images"]] == ["a.jpg", "b.jpg"]
    gas = NAMES.index("gas_cylinder") + 1
    assert [(a["image_id"], a["category_id"], a["bbox"]) for a in coco["annotations"]] == [(1, gas, [10, 10, 40, 40]), (2, gas, [10, 10, 40, 40])]
    assert len(coco["categories"]) == len(NAMES) and coco["categories"][gas - 1]["name"] == "gas_cylinder"
    assert not any(c["name"] == "fake_extinguisher" and c["id"] in {a["category_id"] for a in coco["annotations"]} for c in coco["categories"])


def test_roboflow_upload(tmp_path, monkeypatch):
    import sys, types
    real = tmp_path / "real"
    real.mkdir()
    Image.new("RGB", (10, 10)).save(real / "a.jpg")
    (real / "prelabels.json").write_text("{}")
    calls = []

    class WS:
        def project(self, name):
            if name == "missing":
                raise RuntimeError("404")

        def upload_dataset(self, stage, project, **kw):
            calls.append((sorted(p.name for p in Path(stage).iterdir()), project, kw))

    fake = types.ModuleType("roboflow")
    fake.Roboflow = lambda api_key: types.SimpleNamespace(workspace=lambda name: WS() if name == "w" else None)
    monkeypatch.setitem(sys.modules, "roboflow", fake)
    for n in ("ROBOFLOW_API_KEY", "ROBOFLOW_WORKSPACE", "ROBOFLOW_PROJECT"):
        monkeypatch.delenv(n, raising=False)
    with pytest.raises(RuntimeError, match="ROBOFLOW_API_KEY, ROBOFLOW_WORKSPACE, ROBOFLOW_PROJECT"):
        al.roboflow_upload(real)
    monkeypatch.setenv("ROBOFLOW_API_KEY", "key")
    monkeypatch.setenv("ROBOFLOW_WORKSPACE", "w")
    monkeypatch.setenv("ROBOFLOW_PROJECT", "p")
    al.roboflow_upload(real)
    assert calls == [(["_annotations.coco.json", "a.jpg"], "p", {"is_prediction": True, "batch_name": "prelabels"})]
    monkeypatch.setenv("ROBOFLOW_PROJECT", "missing")
    with pytest.raises(RuntimeError, match="Create it in the Roboflow UI"):
        al.roboflow_upload(real)
    assert len(calls) == 1  # nothing is created or uploaded when the project does not exist


def test_error_rates_count_any_overlapping_prediction_not_only_the_top_one():
    glass, water, fake = [0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]
    images = [
        # glass: a more confident "water" box and a "glass" box on the same object -> detected
        ([("glass_item", glass)], [("drinking_water", glass), ("glass_item", glass)]),
        # glass seen as the other forbidden object -> still detected; a lookalike also seen as the real one -> confirmed
        ([("glass_item", water), ("fake_extinguisher", fake)],
         [("gas_cylinder", water), ("fake_extinguisher", fake), ("fire_extinguisher", fake)]),
        # glass with only a non-forbidden box, and a prediction elsewhere -> missed
        ([("glass_item", glass)], [("drinking_water", glass), ("glass_item", fake)]),
    ]
    rates = al.error_rates(images, {"fake_extinguisher": "fire_extinguisher"}, ["gas_cylinder", "glass_item"])
    got = {r["error"]: (r["rate"], r["of_objects"]) for r in rates}
    assert got["fake_extinguisher detected as fire_extinguisher"] == (1.0, 1)
    assert got["glass_item not detected"] == (pytest.approx(1 / 3), 3)
    assert math.isnan(got["gas_cylinder not detected"][0]) and got["gas_cylinder not detected"][1] == 0


def test_read_yolo_reads_back_what_to_yolo_writes(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text(al.to_yolo(3, [10, 20, 30, 60], 100, 100) + "\n\n")
    assert al.read_yolo(p) == [(3, [0.2, 0.4, 0.2, 0.4])]


@pytest.mark.parametrize("line", ["3 0.1 0.2 0.3", "3 0.1 0.2 0.3 0.4 0.5", "cat 0.1 0.2 0.3 0.4", "3 0.1 0.2 0.3 x"])
def test_read_yolo_rejects_a_broken_line(tmp_path, line):
    p = tmp_path / "a.txt"
    p.write_text("1 0.5 0.5 0.1 0.1\n" + line + "\n")
    with pytest.raises(ValueError, match="line 2"):
        al.read_yolo(p)
