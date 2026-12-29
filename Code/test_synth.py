"""Run: pytest Code/test_synth.py  (no GPU, no model: the painter is a stub)."""
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

import augmentation
import synth

REPO = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load(open(REPO / "config.yaml"))
ROWS = synth.load_objects(REPO / "Data/objects_table.csv")
NAMES = [r["name"] for r in ROWS]
PROMPTS = {**{k: [f"{k} one", f"{k} two"] for k in synth.PROMPT_LISTS},
         "object_variants": {n: [f"{n} variant a", f"{n} variant b"] for n in NAMES}}


def make_real(tmp_path, n=10):
    """n labeled 800x600 photos, one fire extinguisher each, in tmp_path/real."""
    real = tmp_path / "real"
    real.mkdir()
    rng = np.random.default_rng(0)
    images, anns = [], []
    for i in range(n):
        Image.fromarray(rng.integers(0, 255, (600, 800, 3), dtype=np.uint8)).save(real / f"p{i}.jpg")
        images.append({"id": i, "file_name": f"p{i}.jpg", "width": 800, "height": 600})
        anns.append({"id": i, "image_id": i, "category_id": 7, "bbox": [400, 300, 80, 150]})
    json.dump({"images": images, "annotations": anns, "categories": [{"id": 7, "name": "fire_extinguisher"}]}, open(real / "annotations.json", "w"))
    return real


def stub(leak=False):
    """Paints the mask white. leak=True also repaints the extinguisher box (256,256,307,352), like a model ignoring the mask."""
    def paint(canvas, mask, job):
        out = np.asarray(canvas).copy()
        out[np.asarray(mask) > 0] = 255
        if leak:
            out[250:360, 250:330] = 0
        return Image.fromarray(out)
    return paint


def small_cfg(**gen):
    cfg = json.loads(json.dumps(CFG))
    cfg["generation"].update({"image_size": 512, "images_per_class": 2, "images_per_edit_type": 2, "overshoot": 1.0, "exclude_classes": [], **gen})
    return cfg


def setup(tmp_path):
    real = make_real(tmp_path)
    items = synth.load_real(real, NAMES, 512)
    split = synth.load_split(real, items, 42)
    return real, items, split


def test_table_is_valid_and_sizes_parse():
    assert len(ROWS) == 10 and synth.size_range(ROWS[0]) == (40, 160)


def test_split_is_deterministic_and_disjoint(tmp_path):
    real, items, split = setup(tmp_path)
    assert (len(split["train"]), len(split["val"]), len(split["test"])) == (7, 1, 2)
    assert not set(split["train"]) & set(split["test"])
    (real / "split.json").unlink()
    assert synth.load_split(real, items, 42) == split


def test_real_boxes_are_scaled_to_512(tmp_path):
    _, items, _ = setup(tmp_path)
    assert items[0]["boxes"] == [{"class": "fire_extinguisher", "xyxy": [256.0, 256.0, 307.2, 352.0]}]


def test_plan_is_deterministic_extendable_and_keeps_free_of_existing_boxes(tmp_path):
    _, items, split = setup(tmp_path)
    cfg = small_cfg()
    a = synth.plan_jobs(cfg, ROWS, PROMPTS, items, split)
    assert a == synth.plan_jobs(cfg, ROWS, PROMPTS, items, split)
    assert len(a) == 10 * 2 + 4 * 2 and {j["source"] for j in a} <= set(split["train"])
    more = synth.plan_jobs(small_cfg(images_per_class=3), ROWS, PROMPTS, items, split)
    assert {j["id"]: j for j in a}.items() <= {j["id"]: j for j in more}.items()  # raising a count only appends
    for j in a:
        assert not any(synth.overlap(p, b["xyxy"]) for p in j["paint_boxes"] for b in j["source_boxes"])
    fake = next(j for j in a if j.get("cls") == "fake_extinguisher")
    assert "hose" in fake["negative"]


def test_prompts_come_from_the_config_and_are_checked():
    prompts = synth.load_prompts(CFG, NAMES)
    assert prompts is CFG["prompts"] and synth.validate_prompts(prompts, NAMES) == []  # the committed prompts have no warnings
    with pytest.raises(ValueError, match="no `prompts` section"):
        synth.load_prompts({}, NAMES)
    with pytest.raises(ValueError, match="lighting"):
        synth.load_prompts({"prompts": {**prompts, "lighting": []}}, NAMES)
    no_gas = {k: v for k, v in prompts["object_variants"].items() if k != "gas_cylinder"}
    with pytest.raises(ValueError, match="gas_cylinder"):
        synth.load_prompts({"prompts": {**prompts, "object_variants": no_gas}}, NAMES)
    assert synth.validate_prompts({**PROMPTS, "lighting": ["dim, no windows"]}, NAMES) == ["lighting: 'dim, no windows'"]


def test_run_resume_contract_and_protected_boxes(tmp_path):
    real, items, split = setup(tmp_path)
    cfg = small_cfg()
    jobs = synth.plan_jobs(cfg, ROWS, PROMPTS, items, split)
    assert synth.run(cfg, tmp_path, jobs, stub(), limit=5) == 5  # "disconnect"
    assert synth.run(cfg, tmp_path, jobs, stub()) == len(jobs) - 5  # resume: only the rest
    assert synth.run(cfg, tmp_path, jobs, stub()) == 0
    syn = tmp_path / "synthetic"
    recs = [json.loads(l) for l in open(syn / "metadata.jsonl")]
    assert len(recs) == len(jobs)
    for r in recs:  # the fields Code/autolabel.py reads
        assert (tmp_path / r["image"]).exists() and (tmp_path / r["source"]).exists()
        assert r["method"] in ("add_objects", "scene_edits") and all(b["class"] in NAMES and len(b["xyxy"]) == 4 for b in r["boxes"])
        if r["edit_type"] != "room_size":  # protected boxes are byte-identical to the source copy
            kept = [b["xyxy"] for b in r["boxes"] if b["origin"] == "source"]
            assert synth.box_change(Image.open(tmp_path / r["image"]), Image.open(tmp_path / r["source"]), kept) == 0
    added = next(r for r in recs if r["method"] == "add_objects")
    assert [b["origin"] for b in added["boxes"]] == ["source", "synthetic"]
    cov = synth.coverage(tmp_path, ROWS)
    assert cov["per_class"]["gas_cylinder"] == 2 and cov["per_edit_type"] == {e: 2 for e in synth.EDITS}


def test_native_960_generation_and_resolution_guard(tmp_path):
    real, _, split = setup(tmp_path)
    cfg = small_cfg(image_size=960, images_per_class=1, images_per_edit_type=1)
    items = synth.load_real(real, NAMES, 960)
    assert items[0]["boxes"][0]["xyxy"] == [480, 480, 576, 660]
    assert items[0]["pad"] == [[0, 0, 960, 120], [0, 840, 960, 960]]
    jobs = synth.plan_jobs(cfg, ROWS, PROMPTS, items, split)
    for job in jobs:
        if job["method"] == "add_objects":
            (x, y, u, v), = job["paint_boxes"]
            lo, hi = synth.size_range(ROWS[NAMES.index(job["cls"])])
            assert round(lo * 1.875) <= max(u - x, v - y) <= round(hi * 1.875)
        source = synth.load_photo(real / job["source"], 960)
        canvas, mask, _, feather = synth.paint_inputs(job, source, cfg)
        assert canvas.size == mask.size == (960, 960)
        assert feather == (22 if job["edit_type"] == "room_size" else 4)
    synth.run(cfg, tmp_path, jobs[:1], stub())
    rec = synth.read_jsonl(tmp_path / "synthetic/metadata.jsonl")[0]
    assert rec["source"].startswith("synthetic/source_960/")
    for key in ("image", "source"):
        with Image.open(tmp_path / rec[key]) as im:
            assert im.size == (960, 960)
    with pytest.raises(RuntimeError, match="resolution"):
        synth.run(small_cfg(), tmp_path, jobs[:1], stub())


def test_room_size_remaps_boxes(tmp_path):
    real, items, split = setup(tmp_path)
    cfg = small_cfg(scene_edits=["room_size"], room_scale_factors=[2.0])
    jobs = [j for j in synth.plan_jobs(cfg, ROWS, PROMPTS, items, split) if j["edit_type"] == "room_size"]
    synth.run(cfg, tmp_path, jobs, stub())
    r = json.loads(open(tmp_path / "synthetic/metadata.jsonl").readline())
    assert r["boxes"][0]["xyxy"] == [256.0, 256.0, 281.6, 304.0]  # box * 0.5 + 128
    # the shrunken original survives in the middle of the saved image
    assert synth.box_change(Image.open(tmp_path / r["image"]), synth.shrink_canvas(Image.open(tmp_path / r["source"]), 2.0, 512)[0], [[256, 256, 281, 304]]) == 0


@pytest.mark.parametrize("pad, sample", [([[0, 0, 64, 512], [448, 0, 512, 512]], (144, 256))])
def test_room_size_paints_side_letterbox_padding(pad, sample):
    cfg = small_cfg(feather=0)
    source = Image.new("RGB", (512, 512), (114, 114, 114))
    job = {"id": "room_size_0000", "source": "room.jpg", "source_boxes": [], "pad": pad,
           "method": "scene_edits", "edit_type": "room_size", "factor": 2.0, "strength": 1.0,
           "attributes": {}, "prompt": "larger room", "negative": "", "seed": 42}
    image, _ = synth.render(job, source, stub(), cfg)
    assert image.getpixel(sample) == (255, 255, 255)
    assert image.getpixel((256, 256)) == (114, 114, 114)


def test_widening_keeps_top_and_bottom_letterbox_outside_the_mask():
    source = Image.new("RGB", (512, 512), (70, 100, 130))
    job = {"edit_type": "room_size", "factor": 1.3, "strength": 1.0, "source_boxes": [],
           "pad": [[0, 0, 512, 64], [0, 448, 512, 512]]}
    canvas, mask, _, _ = synth.paint_inputs(job, source, small_cfg())
    assert canvas.getpixel((256, 0)) == synth.PAD_GRAY
    assert mask.getpixel((256, 0)) == 0
    assert mask.getpixel((0, 256)) == 255
    assert mask.getpixel((256, 256)) == 0


def test_person_placement_requires_floor_and_clear_space():
    surfaces = np.ones((128, 128), dtype=np.uint8)
    assert synth.person_placements(surfaces, []) == []
    surfaces[80:] = 2
    surfaces[40:100, 48:72] = 0  # existing person or furniture
    blocked = [[88, 44, 106, 104]]
    boxes = synth.person_placements(surfaces, blocked)
    assert boxes
    for left, top, right, bottom in boxes:
        assert bottom - top >= 36
        assert np.all(surfaces[bottom - 2:bottom, left:right] == 2)
        assert np.all(surfaces[top:bottom, left:right] != 0)
        assert not synth.overlap([left, top, right, bottom], blocked[0])


def test_room_style_preserves_pixels_outside_surface_mask():
    cfg = small_cfg()
    source = Image.new("RGB", (512, 512), (114, 114, 114))
    surface = Image.new("L", source.size)
    surface.paste(255, (80, 80, 300, 300))
    job = {"id": "room_style_0000", "source": "room.jpg", "source_boxes": [], "pad": [],
           "method": "scene_edits", "edit_type": "room_style", "strength": 0.75, "surface_mask": surface,
           "attributes": {}, "prompt": "stone wall", "negative": "", "seed": 42}
    image, _ = synth.render(job, source, stub(), cfg)
    assert image.getpixel((100, 100)) == (255, 255, 255)
    outside = np.asarray(surface) == 0
    assert np.array_equal(np.asarray(image)[outside], np.asarray(source)[outside])


def test_person_scale_uses_nearby_chair_height():
    surfaces = np.ones((128, 128), dtype=np.uint8)
    surfaces[80:] = 2
    assert synth.person_placements(surfaces, [], scaled=True) == []
    surfaces[80:104, 28:40] = 5
    placements = synth.person_placements(surfaces, [], scaled=True)
    assert placements
    assert all(height == round(24 * 1.95) for _, height in placements)


def test_person_height_tracks_depth_at_feet():
    surfaces = np.ones((128, 128), dtype=np.uint8)
    surfaces[80:] = 2
    surfaces[80:104, 28:40] = 5
    depth = np.full(surfaces.shape, 4.0)
    depth[104:] = 3.0
    heights = {height for _, height in synth.person_placements(surfaces, [], scaled=True, depth=depth)}
    assert round(24 * 1.95) in heights
    assert round(round(24 * 1.95) * 4 / 3) in heights


def test_person_placement_needs_no_door_or_chair_with_depth():
    surfaces = np.ones((128, 128), dtype=np.uint8)
    surfaces[64:] = 2
    depth = np.full(surfaces.shape, 8.0)
    depth[96:] = 4.0
    blocked = [[50, 20, 70, 90]]
    placements = synth.person_placements(surfaces, blocked, scaled=True, depth=depth)
    focal = synth.DEFAULT_FOCAL * 128
    assert {height for _, height in placements} == {round(focal * 1.7 / 8), round(focal * 1.7 / 4)}
    assert not any(synth.overlap(box, blocked[0]) for box, _ in placements)


def test_person_focal_is_clipped():
    surfaces = np.ones((128, 128), dtype=np.uint8)
    surfaces[80:104, 28:40] = 5
    assert synth.person_focal(surfaces, np.full(surfaces.shape, 0.1)) == synth.FOCAL_RANGE[0] * 128
    assert synth.person_focal(surfaces, np.full(surfaces.shape, 50.0)) == synth.FOCAL_RANGE[1] * 128


def test_mounted_object_uses_requested_surface_and_scales_by_depth():
    surfaces = np.ones((128, 128), dtype=np.uint8)
    surfaces[:48] = 3
    depth = np.full(surfaces.shape, 4.0)
    depth[:, :50] = 2.0
    placements = synth.object_placements(surfaces, depth, [], ["ceiling"], (12, 40), 2)
    assert placements
    assert all(name == "ceiling" and box[3] <= 48 for box, name, _ in placements)
    near = [box[2] - box[0] for box, _, z in placements if z == 2]
    far = [box[2] - box[0] for box, _, z in placements if z == 4]
    assert min(near) > max(far)


def test_sign_placement_uses_wall_above_door():
    surfaces = np.ones((128, 128), dtype=np.uint8)
    surfaces[48:120, 32:96] = 4
    depth = np.full(surfaces.shape, 4.0)
    placements = synth.object_placements(surfaces, depth, [], ["wall"], (24, 56), 2, "shelter_sign")
    assert placements
    for (left, top, right, bottom), _, _ in placements:
        assert 54 <= (left + right) / 2 <= 74
        assert 20 <= bottom <= 36
        assert right - left <= 44
    for cls in ("shelter_sign", "wrong_sign"):
        _, prompt = synth.placed_object_prompt(cls, "wall", ["sign on a door"], random.Random(42))
        assert "above the door frame" in prompt


def test_furniture_placement_needs_clear_floor_and_avoids_existing_furniture():
    surfaces = np.ones((128, 128), dtype=np.uint8)
    surfaces[64:] = 2
    surfaces[72:117, :48] = 0
    depth = np.full(surfaces.shape, 4.0)
    placements = synth.object_placements(surfaces, depth, [], ["floor"], (25, 36), 1.65, "add_furniture")
    assert placements
    for (left, top, right, bottom), _, _ in placements:
        assert np.all(surfaces[bottom - 4:bottom + 4, left:right] == 2)
        assert (surfaces[top:bottom, left:right] > 0).all()


def test_vent_mount_avoids_door_edges_and_visible_wire():
    surfaces = np.ones((128, 128), dtype=np.uint8)
    surfaces[:, :28] = 4
    depth = np.full(surfaces.shape, 4.0)
    edges = np.zeros_like(surfaces, dtype=bool)
    edges[:, 48:52] = True
    placements = synth.object_placements(surfaces, depth, [], ["wall"], (20, 24), 1, "vent_cover", edges)
    assert placements
    assert all(left > 52 and right <= 118 for (left, _, right, _), _, _ in placements)


def test_person_composite_discards_the_generated_rectangle():
    canvas = Image.new("RGB", (128, 128), (160, 160, 160))
    raw = Image.new("RGB", canvas.size, (230, 230, 230))
    region = np.zeros((128, 128), dtype=bool)
    region[15:115, 20:110] = True
    floor = np.zeros_like(region)
    floor[98:] = True
    labels = np.zeros((128, 128), dtype=np.uint8)
    labels[30:101, 55:73] = 6
    out, found = synth.composite_person(canvas, raw, region, floor, lambda _: labels)
    assert found
    assert out.getpixel((64, 60)) == (230, 230, 230)
    assert out.getpixel((64, 104))[0] < 160
    assert out.getpixel((24, 24)) == canvas.getpixel((24, 24))
    assert out.getpixel((105, 104)) == canvas.getpixel((105, 104))


def test_sign_lettering_is_deterministic_and_confined_to_box():
    source = Image.new("RGB", (128, 128), "gray")
    box = [24, 40, 104, 72]
    shelter = synth.render_sign(source, box, "SHELTER")
    assert shelter.tobytes() == synth.render_sign(source, box, "SHELTER").tobytes()
    assert shelter.tobytes() != synth.render_sign(source, box, "STORAGE ONLY").tobytes()
    changed = np.any(np.asarray(source) != np.asarray(shelter), axis=2)
    assert changed[40:72, 24:104].all()
    assert changed.sum() == 80 * 32


def test_a_leaking_model_or_a_blank_image_is_rejected_with_a_reason(tmp_path):
    real, items, split = setup(tmp_path)
    cfg = small_cfg()
    jobs = [j for j in synth.plan_jobs(cfg, ROWS, PROMPTS, items, split) if j["edit_type"] == "add_people"]
    synth.run(cfg, tmp_path, jobs[:1], stub(leak=True))
    blank = lambda canvas, mask, job: Image.new("RGB", canvas.size)
    synth.run(cfg, tmp_path, jobs[1:], blank)
    assert not (tmp_path / "synthetic/metadata.jsonl").exists()
    reasons = [" | ".join(json.loads(l)["filter"]["reasons"]) for l in open(tmp_path / "synthetic/rejected.jsonl")]
    assert "protected box changed by 0.5" in reasons[0] and "blank" in reasons[1]
    folders = {"add_objects": "add_objects", "scene_edits": "room_changes"}
    assert all((tmp_path / f"synthetic/images/{folders[j['method']]}/{j['id']}.png").exists() for j in jobs)  # dropped images stay on disk
    assert synth.coverage(tmp_path, ROWS)["rejected_reasons"] == {
        "pixels inside a protected box changed by #": 2, "image is blank (safety checker or failed generation)": 1}


def test_a_black_painted_area_is_rejected_though_the_photo_around_it_is_fine(tmp_path):
    real, items, split = setup(tmp_path)
    cfg = small_cfg()
    job = next(j for j in synth.plan_jobs(cfg, ROWS, PROMPTS, items, split) if j["method"] == "add_objects")

    def black_inside(canvas, mask, job):  # the safety checker's black crop, pasted back into the photo
        return Image.composite(Image.new("RGB", canvas.size), canvas, mask)

    rec = synth.render(job, synth.load_photo(real / job["source"], 512), black_inside, cfg)[1]
    assert rec["filter"]["reasons"] == ["image is blank (safety checker or failed generation)"]


def test_inpaint_is_called_with_the_mask_crop(monkeypatch):
    seen = {}

    class Pipe:
        from_pretrained = classmethod(lambda cls, *a, **k: cls())
        to = lambda self, device: self

        def __call__(self, **kw):
            seen.update(kw)
            return SimpleNamespace(images=[kw["image"]])

    torch = SimpleNamespace(float16=None, float32=None, cuda=SimpleNamespace(is_available=lambda: False),
                            Generator=lambda device: SimpleNamespace(manual_seed=lambda seed: None))
    names = ("ControlNetModel", "StableDiffusionControlNetInpaintPipeline", "StableDiffusionGLIGENPipeline")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(AutoPipelineForInpainting=Pipe, **dict.fromkeys(names)))
    job = {"method": "add_objects", "prompt": "p", "negative": "n", "seed": 1, "strength": 1.0}
    synth.make_painter(CFG)(Image.new("RGB", (960, 960)), Image.new("L", (960, 960), 255), job)
    assert seen["padding_mask_crop"] == 60
    assert seen["height"] == seen["width"] == 960

    seen.clear()
    canvas = Image.new("RGB", (960, 960), synth.PAD_GRAY)
    canvas.paste((10, 20, 30), (0, 200, 960, 760))
    mask = Image.new("L", canvas.size, 0)
    mask.paste(255, (0, 200, 100, 760))
    job = {**job, "method": "scene_edits", "edit_type": "room_size"}
    result = synth.make_painter(CFG)(canvas, mask, job)
    assert (seen["width"], seen["height"]) == seen["image"].size == (960, 560)  # the gray bars are cut off
    assert "padding_mask_crop" not in seen
    assert result.tobytes() == canvas.tobytes()


def test_photos_are_fitted_not_stretched(tmp_path):
    real, items, _ = setup(tmp_path)  # 800x600 -> 512x384 inside 512x512, 64 px gray bars above and below
    assert items[0]["pad"] == [[0, 0, 512, 64], [0, 448, 512, 512]]
    assert synth.load_photo(real / "p0.jpg", 512).getpixel((10, 10)) == synth.PAD_GRAY
    sq = {"images": [{"id": 1, "file_name": "p0.jpg", "width": 800, "height": 600}], "categories": [{"id": 7, "name": "gas_cylinder"}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 7, "bbox": [100, 100, 200, 200]}]}  # a square box
    json.dump(sq, open(real / "annotations.json", "w"))
    x0, y0, x1, y1 = synth.load_real(real, NAMES, 512)[0]["boxes"][0]["xyxy"]
    assert x1 - x0 == pytest.approx(y1 - y0, abs=0.2)
    for bad in ({"width": 0}, {"width": 640}):  # zero size, or not the size of the file
        sq["images"][0].update(bad)
        json.dump(sq, open(real / "annotations.json", "w"))
        with pytest.raises(ValueError):
            synth.load_real(real, NAMES, 512)


def test_nothing_is_painted_in_the_gray_border(tmp_path):
    _, items, split = setup(tmp_path)
    for j in synth.plan_jobs(small_cfg(), ROWS, PROMPTS, items, split):
        assert not any(synth.overlap(p, pad) for p in j["paint_boxes"] for pad in j["pad"])


def test_room_style_mask_keeps_a_grid_margin_around_boxes_and_the_border(tmp_path):
    _, items, split = setup(tmp_path)
    cfg = small_cfg()
    job = next(j for j in synth.plan_jobs(cfg, ROWS, PROMPTS, items, split) if j["edit_type"] == "room_style")
    seen = {}
    def spy(canvas, mask, job):
        seen["mask"] = np.asarray(mask)
        return canvas
    synth.render(job, Image.new("RGB", (512, 512)), spy, cfg)
    m = seen["mask"]
    assert m[248:360, 248:316].max() == 0  # box (256,256,307,352) plus 8 px, on the 8 px grid
    assert m[:64].max() == 0 and m[448:].max() == 0 and m[200:210, 100:110].min() == 255
    assert synth.grid_round([256, 256, 307.2, 352], 512) == [248, 248, 320, 360]


def test_scene_edits_get_the_class_negative_prompt_and_prompts_are_checked(tmp_path):
    _, items, split = setup(tmp_path)
    jobs = synth.plan_jobs(small_cfg(), ROWS, PROMPTS, items, split)
    assert all("ceiling light" in j["negative"] for j in jobs if j["method"] == "scene_edits")
    warn = synth.validate_prompts({**PROMPTS, "room_style": ["green walls, bright ceiling lights"], "furniture": ["wooden bench"]}, NAMES)
    assert len(warn) == 1 and "unlabeled class" in warn[0]


def test_curated_variants_give_every_placed_class_at_least_three_appearances():
    variants = CFG["prompts"]["object_variants"]
    for name in ("fire_extinguisher", "fake_extinguisher", "light_fixture"):
        assert len(set(variants[name])) >= 3, name
    assert all("red" in v for v in variants["fake_extinguisher"])  # the colour check needs a red decoy
    assert all("ceiling" in v for v in variants["light_fixture"])
    for name, surfaces in (("fire_extinguisher", ("wall", "floor")), ("fake_extinguisher", ("floor",))):
        for surface in surfaces:  # no variant is dropped as incompatible with the support, and each fits the CLIP limit
            _, prompt = synth.placed_object_prompt(name, surface, variants[name], random.Random(1))
            assert len(prompt.split()) < 50
        kept = {synth.placed_object_prompt(name, surface, variants[name], random.Random(s))[0]
                for surface in surfaces for s in range(60)}
        assert len(kept) >= 3, name


def test_light_fixture_picks_ceiling_variants_only():
    variants = CFG["prompts"]["object_variants"]["light_fixture"] + ["wall sconce", "hanging ceiling lamp"]
    picked = {synth.placed_object_prompt("light_fixture", "ceiling", variants, random.Random(s))[0] for s in range(80)}
    assert len(picked) == len(CFG["prompts"]["object_variants"]["light_fixture"])
    assert not any("sconce" in p or "hanging" in p for p in picked)


def test_placed_prompt_respects_surface_and_illuminated_diffuser():
    rng = random.Random(42)
    _, light = synth.placed_object_prompt("light_fixture", "ceiling", ["wall sconce"], rng)
    assert "illuminated white diffuser" in light and "ceiling" in light and "wall sconce" not in light
    _, water = synth.placed_object_prompt("drinking_water", "floor", ["bottle resting on a bench"], rng)
    assert "on the floor" in water and "bench" not in water
    _, vent = synth.placed_object_prompt("vent_no_cover", "wall", ["opening without a cover"], rng)
    assert "opening" in vent and "without" not in vent and "cut into the wall" in vent
    _, gas = synth.placed_object_prompt("gas_cylinder", "floor", ["green gas cylinder placed beside storage crates"], rng)
    assert "crates" not in gas and "on the floor" in gas


@pytest.mark.parametrize("with_surfaces", [False, True])
def test_jobs_use_the_config_variants(tmp_path, monkeypatch, with_surfaces):
    _, items, split = setup(tmp_path)
    cfg = small_cfg(scene_edits=[], render_vent_cover=False, render_open_vent=False)
    g, variants = cfg["generation"], CFG["prompts"]["object_variants"]
    inputs = {}
    if with_surfaces:
        def sites(seg, depth, blocked, surfaces, sizes, aspect, name, edges):
            return [([25, 25, 65, 65], surfaces[0], 2.0)]
        monkeypatch.setattr(synth, "object_placements", sites)
        inputs = dict(segment=lambda _: None, estimate_depth=lambda _: None)
    jobs = synth.plan_jobs(cfg, ROWS, CFG["prompts"], items, split, **inputs)
    assert {r["name"] for r in ROWS} - set(g.get("exclude_classes", [])) <= {job["cls"] for job in jobs}
    for job in jobs:
        name, variant = job["cls"], job["attributes"]["variant"]
        if name in ("shelter_sign", "wrong_sign") and with_surfaces:
            continue  # signs are drawn from a fixed phrase with their lettering, not from the variants
        assert any(v.startswith(variant) for v in variants[name])  # a placed object keeps the part before "resting on..."
        if name in ("fire_extinguisher", "fake_extinguisher", "vent_cover", "vent_no_cover"):
            assert g["class_negative"][name] in job["negative"]


def test_solid_vent_cover_is_repeatable_and_resumable(tmp_path):
    real, items, split = setup(tmp_path)
    cfg = small_cfg(scene_edits=[], images_per_class=1)
    jobs = synth.plan_jobs(cfg, [r for r in ROWS if r["name"] == "vent_cover"], PROMPTS, items, split)
    job, = jobs
    source = synth.load_photo(real / job["source"], 512)
    image, rec = synth.render(job, source, None, cfg)
    assert rec["model"] == "bolted-cover-v1" and rec["placement"] == "procedural"
    assert rec["filter"]["passed"] and rec["filter"]["box_change"] == 0
    x, y, u, v = job["paint_boxes"][0]
    outside = np.ones((512, 512), dtype=bool)
    outside[y:v, x:u] = False
    assert np.array_equal(np.asarray(image)[outside], np.asarray(source)[outside])
    assert synth.run(cfg, tmp_path, jobs, None) == 1
    assert Image.open(tmp_path / rec["image"]).tobytes() == image.tobytes()
    assert synth.run(cfg, tmp_path, jobs, None) == 0


def test_fan_styles_share_one_box_per_housing(tmp_path):
    real, items, split = setup(tmp_path)
    cfg = small_cfg(scene_edits=[], vent_styles=["twin", "single"])
    rows = [r for r in ROWS if r["name"] == "vent_cover"]
    jobs = synth.plan_jobs(cfg, rows, PROMPTS, items, split)
    for job, style in zip(jobs, ["twin", "single"], strict=True):
        assert job["attributes"]["vent_style"] == style
        (x, y, u, v), = job["paint_boxes"]
        assert (u - x > v - y) == (style == "twin")
        source = synth.load_photo(real / job["source"], 512)
        image, rec = synth.render(job, source, None, cfg)
        assert image.size == source.size and rec["model"] == "vent-fan-v1"
        assert rec["filter"]["passed"] and rec["filter"]["box_change"] == 0
        assert [b["class"] for b in rec["boxes"] if b["origin"] == "synthetic"] == ["vent_cover"]


def test_vent_shapes_do_not_get_a_conflicting_grille_prefix():
    for name in ("vent_cover", "vent_no_cover"):
        for variant in CFG["prompts"]["object_variants"][name]:
            appearance, prompt = synth.placed_object_prompt(name, "wall", [variant], random.Random(0))
            assert appearance == variant and prompt.startswith(variant)
            assert "wall" in prompt


def test_scene_prompts_express_the_edit_scope(tmp_path):
    real, items, split = setup(tmp_path)
    prompts = {**PROMPTS, "room_style": ["polished concrete floor"]}
    seg = np.ones((512, 512), dtype=np.uint8)
    seg[:160] = 3
    seg[350:] = 2
    cfg = small_cfg(scene_edits=["room_style", "room_size"])
    jobs = synth.plan_jobs(cfg, [], prompts, items, split, segment=lambda _: seg)
    style = next(j for j in jobs if j["edit_type"] == "room_style")
    assert style["attributes"]["surfaces"] == ["floor"]
    assert "refinish the floor" in style["prompt"] and "ceiling" not in style["prompt"].split(":")[0]
    _, mask, _, _ = synth.paint_inputs(style, synth.load_photo(real / style["source"], 512), cfg)
    assert np.asarray(mask)[:350].max() == 0
    size = next(j for j in jobs if j["edit_type"] == "room_size")
    assert "continuation of the existing walls, ceiling and floor" in size["prompt"]
    assert all(word in size["negative"] for word in ("pillar", "props"))


def test_split_is_validated(tmp_path):
    real, items, split = setup(tmp_path)
    json.dump({**split, "test": split["test"] + split["train"][:1]}, open(real / "split.json", "w"))
    with pytest.raises(ValueError, match="more than one part"):
        synth.load_split(real, items, 42)
    json.dump({**split, "test": ["nope.jpg"]}, open(real / "split.json", "w"))
    with pytest.raises(ValueError, match="nope.jpg"):
        synth.load_split(real, items, 42)


def test_resume_survives_a_cut_line_and_refuses_changed_runs(tmp_path):
    real, items, split = setup(tmp_path)
    cfg = small_cfg()
    jobs = synth.plan_jobs(cfg, ROWS, PROMPTS, items, split)
    synth.run(cfg, tmp_path, jobs, stub(), limit=4)
    log = tmp_path / "synthetic/metadata.jsonl"
    whole = log.read_text()
    log.write_text(whole + '{"id": "cut off mid-wr')  # the runtime died while writing
    assert synth.run(cfg, tmp_path, jobs, stub()) == len(jobs) - 4  # the cut record is dropped, its job is not lost or doubled
    assert all(l.startswith("{") and l.endswith("}") for l in log.read_text().splitlines())
    lines = log.read_text().splitlines()
    log.write_text("\n".join(["not json"] + lines[1:]) + "\n")
    with pytest.raises(ValueError, match="line 1"):
        synth.read_jsonl(log)
    log.write_text("\n".join(lines) + "\n")
    other = json.loads(json.dumps(cfg)); other["seed"] = 7
    with pytest.raises(RuntimeError, match="another seed"):
        synth.run(other, tmp_path, synth.plan_jobs(other, ROWS, PROMPTS, items, split), stub())


def test_resume_refuses_images_built_from_another_or_a_non_train_photo(tmp_path):
    real, items, split = setup(tmp_path)
    cfg = small_cfg()
    jobs = synth.plan_jobs(cfg, ROWS, PROMPTS, items, split)
    synth.run(cfg, tmp_path, jobs, stub(), limit=1)
    used = jobs[0]["source"]
    other = next(f for f in split["train"] if f != used)
    with pytest.raises(RuntimeError, match="another source photo"):
        synth.run(cfg, tmp_path, [{**jobs[0], "source": other}], stub())
    moved = {**split, "train": [f for f in split["train"] if f != used], "test": split["test"] + [used]}
    (real / "split.json").write_text(json.dumps(moved))
    with pytest.raises(RuntimeError, match="not in train"):
        synth.run(cfg, tmp_path, [], stub())  # also catches a saved image whose job is no longer planned


def test_source_copies_of_a_b_and_a_underscore_b_do_not_collide(tmp_path):
    cfg = small_cfg()
    job = lambda src: {"id": "x", "method": "scene_edits", "edit_type": "add_people", "source": src, "source_boxes": [], "pad": [],
                       "paint_boxes": [[300, 300, 340, 400]], "prompt": "p", "negative": "n", "attributes": {}, "seed": 1, "strength": 1.0}
    rec = lambda src: synth.render(job(src), Image.new("RGB", (512, 512), "gray"), stub(), cfg)[1]["source"]
    assert rec("a/b.jpg") != rec("a_b.jpg")


def test_real_boxes_that_are_empty_or_outside_the_photo_stop_the_run(tmp_path):
    real = make_real(tmp_path)
    for bbox in ([400, 300, 0, 150], [750, 300, 80, 150], [-5, 300, 80, 150]):
        coco = json.load(open(real / "annotations.json"))
        coco["annotations"][0]["bbox"] = bbox
        json.dump(coco, open(real / "annotations.json", "w"))
        with pytest.raises(ValueError, match="p0.jpg"):
            synth.load_real(real, NAMES, 512)


def test_export_yolo_follows_the_shared_split(tmp_path):
    real = make_real(tmp_path)
    out = synth.export_yolo(real, tmp_path / "yolo", NAMES, 512, 42)
    split = json.load(open(real / "split.json"))
    for part in ("train", "val", "test"):
        assert [Path(p).name for p in out[part]] == [f"{f}.png" for f in split[part]]
        for p in map(Path, out[part]):
            assert Image.open(p).size == (512, 512)
            label = p.parent.parent / "labels" / f"{p.stem}.txt"
            assert label.read_text() == "0 0.550000 0.593750 0.100000 0.187500"
    data = yaml.safe_load(open(out["yaml"]))
    assert data["names"] == NAMES and (Path(data["path"]) / data["test"]).is_dir()


def test_export_yolo_rebuild_drops_old_files_and_fingerprint_follows_the_labels(tmp_path):
    real = make_real(tmp_path)
    a = synth.export_yolo(real, tmp_path / "yolo", NAMES, 512, 42)
    assert synth.export_yolo(real, tmp_path / "yolo", NAMES, 512, 42)["fingerprint"] == a["fingerprint"]
    coco = json.load(open(real / "annotations.json"))
    coco["annotations"][0]["bbox"] = [100, 100, 80, 150]
    json.dump(coco, open(real / "annotations.json", "w"))
    (real / "split.json").unlink()
    b = synth.export_yolo(real, tmp_path / "yolo", NAMES, 512, 7)
    assert b["fingerprint"] != a["fingerprint"]
    assert len(list((tmp_path / "yolo").rglob("*.png"))) == 10


def test_export_yolo_stops_on_a_stale_split_or_a_copy_across_parts(tmp_path):
    real = make_real(tmp_path)
    synth.export_yolo(real, tmp_path / "yolo", NAMES, 512, 42)
    split = json.load(open(real / "split.json"))
    original = (real / split["train"][0]).read_bytes()
    (real / split["train"][0]).write_bytes((real / split["test"][0]).read_bytes())
    with pytest.raises(ValueError, match="same photo"):
        synth.export_yolo(real, tmp_path / "yolo", NAMES, 512, 42)
    (real / split["train"][0]).write_bytes(original)
    split["train"] = split["train"][1:]
    json.dump(split, open(real / "split.json", "w"))
    with pytest.raises(ValueError, match="delete split.json"):
        synth.export_yolo(real, tmp_path / "yolo", NAMES, 512, 42)


def test_make_folds_keeps_test_photos_out_and_copies_together(tmp_path):
    real = make_real(tmp_path, 14)
    (real / "p1.jpg").write_bytes((real / "p0.jpg").read_bytes())    # a copy inside the training pool
    (real / "p12.jpg").write_bytes((real / "p2.jpg").read_bytes())   # a test photo that looks like a training photo
    items = synth.load_real(real, NAMES, 512)
    split = {"train": [f"p{i}.jpg" for i in range(10)], "val": ["p10.jpg", "p11.jpg"], "test": ["p12.jpg", "p13.jpg"]}
    folds, copies, leaks = synth.make_folds(real, items, split, NAMES, 5, 42)
    assert len(folds) == 5 and all(folds)
    assert sorted(f for fold in folds for f in fold) == sorted(split["train"] + split["val"])  # each once, no test photo
    assert any({"p0.jpg", "p1.jpg"} <= set(fold) for fold in folds)
    assert copies == [("p0.jpg", "p1.jpg")] and leaks == [("p2.jpg", "p12.jpg")]
    assert synth.make_folds(real, items, split, NAMES, 5, 42)[0] == folds


def test_source_part_finds_the_split_part_of_a_synthetic_source():
    split_of = {"p1.jpg": "test", "images/p2.jpg": "val"}
    assert synth.source_part("real/p1.jpg", split_of) == "test"
    assert synth.source_part("real/images/p2.jpg", split_of) == "val"  # a COCO file name may hold a folder
    assert synth.source_part(r"real\images\p2.jpg", split_of) == "val"


@pytest.mark.parametrize("source", ["real/other.jpg", "synthetic/source_512/p1_0a.png", None, float("nan")])
def test_source_part_is_none_when_the_source_cannot_be_told(source):
    assert synth.source_part(source, {"p1.jpg": "test"}) is None


def fake_synthetic(root, records):
    """records: (id, method, source photo, autolabel status), laid out like 01_generate + autolabel write them."""
    syn = root / "synthetic"
    (syn / "images").mkdir(parents=True, exist_ok=True)
    coco_path = syn / "annotations.json"
    coco = json.loads(coco_path.read_text()) if coco_path.exists() else {"images": [], "annotations": [], "categories": []}
    for ident, method, source, status in records:
        image = f"synthetic/images/{ident}.png"
        (root / image).write_bytes(ident.encode())
        if status == "ok":  # one box, "0 0.5 0.5 0.1 0.1" in YOLO
            n = len(coco["images"])
            coco["images"].append({"id": n, "file_name": f"images/{ident}.png", "width": 100, "height": 100})
            coco["annotations"].append({"id": n, "image_id": n, "category_id": 0, "bbox": [45, 45, 10, 10], "area": 100, "iscrowd": 0})
        for name, row in (("metadata", {"image": image, "method": method, "source_real": f"real/{source}"}),
                          ("autolabel", {"image": image, "status": status})):
            with open(syn / f"{name}.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
    coco_path.write_text(json.dumps(coco))


SPLIT = {"train": ["a.jpg", "b.jpg"], "val": ["c.jpg"], "test": ["t.jpg"]}


def test_setup_s1_is_real_only_and_s2_adds_the_verified_add_objects_images(tmp_path):
    fake_synthetic(tmp_path, [("good", "add_objects", "a.jpg", "ok"), ("bad", "add_objects", "a.jpg", "rejected"),
                              ("edit", "scene_edits", "b.jpg", "ok")])
    assert synth.load_setup(tmp_path, "S1", SPLIT) == {**SPLIT, "synthetic": []}
    s2 = synth.load_setup(tmp_path, "S2", SPLIT)
    assert [s["image"] for s in s2["synthetic"]] == ["synthetic/images/good.png"]
    assert {p: s2[p] for p in SPLIT} == SPLIT
    assert (tmp_path / "splits/S1.json").exists() and (tmp_path / "splits/S2.json").exists()


def test_setup_file_is_fixed_once_created(tmp_path):
    fake_synthetic(tmp_path, [("one", "add_objects", "a.jpg", "ok")])
    first = synth.load_setup(tmp_path, "S2", SPLIT)
    fake_synthetic(tmp_path, [("two", "add_objects", "b.jpg", "ok")])
    assert synth.load_setup(tmp_path, "S2", SPLIT) == first
    (tmp_path / "synthetic/images/one.png").write_bytes(b"regenerated")
    with pytest.raises(ValueError, match="changed"):
        synth.load_setup(tmp_path, "S2", SPLIT)


def test_setup_refuses_other_test_photos_a_leaked_source_and_an_empty_s2(tmp_path):
    with pytest.raises(ValueError, match="unknown setup"):
        synth.load_setup(tmp_path, "S9", SPLIT)
    with pytest.raises(ValueError, match="no verified synthetic"):
        synth.load_setup(tmp_path, "S2", SPLIT)
    synth.load_setup(tmp_path, "S1", SPLIT)
    with pytest.raises(ValueError, match="another split"):
        synth.load_setup(tmp_path, "S1", {**SPLIT, "test": ["a.jpg"], "train": ["t.jpg", "b.jpg"]})
    fake_synthetic(tmp_path, [("leak", "add_objects", "t.jpg", "ok")])
    with pytest.raises(ValueError, match="not in train"):
        synth.load_setup(tmp_path, "S2", SPLIT)
    assert not (tmp_path / "splits/S2.json").exists()


def test_a_fold_gets_only_synthetic_images_of_its_own_training_photos():
    setup_ = {"synthetic": [{"image": "1", "source": "real/a.jpg"}, {"image": "2", "source": "real/b.jpg"}]}
    assert [s["image"] for s in synth.fold_synthetic(setup_, ["a.jpg", "c.jpg"])] == ["1"]


def test_setup_s3_adds_scene_edits_and_s4_is_as_big_as_s2_half_from_each_method(tmp_path):
    fake_synthetic(tmp_path, [(f"add{i}", "add_objects", "a.jpg", "ok") for i in range(4)]
                   + [(f"edit{i}", "scene_edits", "b.jpg", "ok") for i in range(6)])
    count = lambda name: sorted(s["image"].split("/")[-1][:3] for s in synth.load_setup(tmp_path, name, SPLIT)["synthetic"])
    assert count("S2") == ["add"] * 4
    assert count("S3") == ["edi"] * 6
    assert count("S4") == ["add"] * 2 + ["edi"] * 2


def images(setup_):
    return sorted(s["image"].split("/")[-1][:3] for s in setup_["synthetic"])


def test_s4_takes_its_size_from_the_fixed_s2_even_after_more_images_were_generated(tmp_path):
    fake_synthetic(tmp_path, [(f"add{i}", "add_objects", "a.jpg", "ok") for i in range(5)])
    synth.load_setup(tmp_path, "S2", SPLIT)
    fake_synthetic(tmp_path, [(f"add{i}", "add_objects", "a.jpg", "ok") for i in range(5, 20)] + [("edit0", "scene_edits", "b.jpg", "ok")])
    with pytest.raises(ValueError, match="as big as S2"):  # 5 in S2 needs 3 scene edits, there is 1
        synth.load_setup(tmp_path, "S4", SPLIT)
    fake_synthetic(tmp_path, [(f"edit{i}", "scene_edits", "b.jpg", "ok") for i in range(1, 9)])
    assert images(synth.load_setup(tmp_path, "S4", SPLIT)) == ["add"] * 2 + ["edi"] * 3


def drop_box(coco):
    coco["annotations"].clear()  # the image is still listed, its label is now empty


def drop_image(coco):
    coco["images"].clear()  # the label is gone
    coco["annotations"].clear()


def change_class(coco):
    coco["annotations"][0]["category_id"] = 1


@pytest.mark.parametrize("break_label", [drop_box, drop_image, change_class])
def test_a_missing_or_changed_label_stops_a_fixed_setup(tmp_path, break_label):
    fake_synthetic(tmp_path, [("one", "add_objects", "a.jpg", "ok")])
    synth.load_setup(tmp_path, "S2", SPLIT)
    path = tmp_path / "synthetic/annotations.json"
    coco = json.loads(path.read_text())
    break_label(coco)
    path.write_text(json.dumps(coco))
    with pytest.raises(ValueError, match="changed"):
        synth.load_setup(tmp_path, "S2", SPLIT)


def test_a_missing_annotations_file_stops_a_fixed_setup(tmp_path):
    fake_synthetic(tmp_path, [("one", "add_objects", "a.jpg", "ok")])
    synth.load_setup(tmp_path, "S2", SPLIT)
    (tmp_path / "synthetic/annotations.json").unlink()
    with pytest.raises(ValueError, match="changed or are missing"):
        synth.load_setup(tmp_path, "S2", SPLIT)


def test_labels_to_coco_names_the_label_without_exactly_one_image(tmp_path):
    syn = tmp_path / "synthetic"
    (syn / "labels").mkdir(parents=True)
    (syn / "images/add_objects").mkdir(parents=True)
    (syn / "labels/lonely_0001.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    with pytest.raises(ValueError, match=r"lonely_0001\.txt.*found 0"):
        synth.labels_to_coco(syn, ["a"])


def test_labels_to_coco_and_back_gives_the_same_yolo_text(tmp_path):
    syn = tmp_path / "synthetic"
    (syn / "images/add_objects").mkdir(parents=True)
    (syn / "labels").mkdir()
    text = "2 0.349531 0.167708 0.083021 0.135208\n7 0.593750 0.548958 0.029167 0.058333\n"
    Image.new("RGB", (960, 960)).save(syn / "images/add_objects/x_0001.png")
    (syn / "labels/x_0001.txt").write_text(text)
    synth.labels_to_coco(syn, ["a", "b", "c"])
    coco = json.loads((syn / "annotations.json").read_text())
    assert coco["images"][0]["file_name"] == "images/add_objects/x_0001.png" and len(coco["annotations"]) == 2
    assert synth.synthetic_labels(syn) == {"x_0001": text}
    assert synth.synthetic_labels(tmp_path / "nothing") == {}


def test_a_setup_is_not_fixed_before_it_is_confirmed(tmp_path):
    fake_synthetic(tmp_path, [("one", "add_objects", "a.jpg", "ok")])
    asked = []
    with pytest.raises(ValueError, match="was not created"):
        synth.load_setup(tmp_path, "S2", SPLIT, confirm=lambda message: asked.append(message))
    assert "1 synthetic images" in asked[0] and not (tmp_path / "splits/S2.json").exists()
    synth.load_setup(tmp_path, "S2", SPLIT, confirm=lambda message: True)
    synth.load_setup(tmp_path, "S2", SPLIT, confirm=lambda message: pytest.fail("a fixed setup is not asked about again"))


def test_a_setup_reads_the_synthetic_images_from_the_repo_folder(tmp_path):
    fake_synthetic(tmp_path / "make", [("one", "add_objects", "a.jpg", "ok")])
    repo_folder = tmp_path / "repo" / "Data" / "synthetic_images"
    repo_folder.parent.mkdir(parents=True)
    (tmp_path / "make" / "synthetic").rename(repo_folder)  # the synthetic/ folder, committed under that name
    drive = tmp_path / "drive"
    s2 = synth.load_setup(drive, "S2", SPLIT, synthetic_dir=repo_folder)
    assert synth.synthetic_file(repo_folder, s2["synthetic"][0]["image"]) == repo_folder / "images/one.png"
    assert (drive / "splits/S2.json").exists()
    assert synth.load_setup(drive, "S2", SPLIT, synthetic_dir=repo_folder) == s2

def test_open_duct_class_only(tmp_path):
    real, items, split = setup(tmp_path)
    cfg = small_cfg(scene_edits=[], images_per_class=5)
    rows = [r for r in ROWS if r["name"] == "vent_no_cover"]
    jobs = synth.plan_jobs(cfg, rows, PROMPTS, items, split)
    assert {j["attributes"]["open_vent"] for j in jobs} == {"round", "side", "rect", "flange"}
    for job in jobs:
        source = synth.load_photo(real / job["source"], 512)
        image, rec = synth.render(job, source, None, cfg)
        assert rec["model"] == "open-duct-v1" and rec["filter"]["box_change"] == 0
        x, y, u, v = job["paint_boxes"][0]
        assert max(image.getpixel(((x + u) // 2, (y + v) // 2))) < 60
        assert rec["boxes"][-1]["class"] == "vent_no_cover"


def test_lookalikes_are_not_detector_classes_and_have_no_boxes_in_the_data():
    rows = synth.load_objects(REPO / "Data" / "objects_table.csv")
    classes = synth.detector_classes(rows)
    assert len(classes) == 7 and not {"fake_extinguisher", "vent_no_cover", "wrong_sign"} & set(classes)
    for folder in ("real", "synthetic_images"):
        coco = json.loads((REPO / "Data" / folder / "annotations.json").read_text(encoding="utf-8"))
        names = {c["id"]: c["name"] for c in coco["categories"]}
        assert {names[a["category_id"]] for a in coco["annotations"]} == set(classes)
        assert set(names.values()) == set(classes)
    assert [c["name"] for c in coco["categories"]] == classes  # synthetic ids are the YOLO ids
    assert [c["id"] for c in coco["categories"]] == list(range(len(classes)))


@pytest.mark.parametrize("condition", CFG["augmentation"]["conditions"])
def test_s5_condition_edits_pixels_without_changing_geometry(condition):
    pixels = np.random.default_rng(1).integers(0, 255, (30, 50, 3), dtype=np.uint8)
    photo = Image.fromarray(pixels)
    edited = augmentation.apply_condition(photo, condition, np.random.default_rng(42))
    assert edited.size == photo.size and edited.mode == photo.mode
    assert not np.array_equal(edited, pixels)
    assert np.array_equal(photo, pixels)
    if condition == "dark":
        assert np.asarray(edited).mean() < pixels.mean()
    if condition == "bright":
        assert np.asarray(edited).mean() > pixels.mean()
    if condition == "blur":
        assert np.asarray(edited).std() < pixels.std()


def test_notebook_s5_edits_half_the_training_photos_without_synthetic_data(tmp_path, monkeypatch):
    real = make_real(tmp_path, n=8)
    split = {"train": [f"p{i}.jpg" for i in range(6)], "val": ["p6.jpg"], "test": ["p7.jpg"]}
    (real / "split.json").write_text(json.dumps(split))
    data = synth.export_yolo(real, tmp_path / "export", NAMES, 80, 42)
    pool = {f: p for part in ("train", "val") for f, p in zip(split[part], data[part])}
    folds = [split["train"][:3], split["train"][3:] + split["val"]]
    notebook = json.loads((REPO / "Code" / "03_finetune.ipynb").read_text(encoding="utf-8"))
    dataset_cell = next(cell for cell in notebook["cells"] if cell["id"] == "cell-7")
    prepare = compile("".join(dataset_cell["source"]), "03_finetune.ipynb dataset cell", "exec")
    monkeypatch.setenv("SHELTER_SETUP", "S5")  # no prompt in the test

    def run(name):
        scope = dict(SETUP=name, ROOT=str(tmp_path / "run"), REPO=str(tmp_path), cfg={**CFG, "synthetic_dir": "synthetic"},
                     REAL=real, split=split, data=data, pool=pool, fold_files=folds, test_files=split["test"],
                     K=len(folds), CLASSES=NAMES, SEED=42, local_root=True, synth=synth, os=os, json=json, Path=Path)
        exec(prepare, scope)
        return scope

    before = {f: Path(path).read_bytes() for f, path in pool.items()}
    s1 = run("S1")
    s5 = run("S5")
    assert [len(records) for records in s5["augmented"].values()] == [2, 1]
    for k, yaml_file in enumerate(s5["fold_yaml"]):
        fold_dir = Path(yaml_file).parent
        baseline = Path(s1["fold_yaml"][k]).parent
        info = json.loads(Path(yaml_file).read_text())
        assert info["test"] == str(Path(data["test"][0]).parent)
        train = fold_dir / info["train"]
        assert sorted(p.name for p in train.iterdir()) == sorted(p.name for p in (baseline / info["train"]).iterdir())
        edited_sources = {record["source"] for record in s5["augmented"][k]}
        assert edited_sources <= set(folds[1 - k])
        for source in folds[1 - k]:
            name = Path(pool[source]).name
            aug_path = train / name
            assert (aug_path.read_bytes() != before[source]) == (source in edited_sources)
            label = fold_dir / "labels" / "train" / f"{aug_path.stem}.txt"
            assert label.read_bytes() == (baseline / "labels" / "train" / label.name).read_bytes()
            with Image.open(pool[source]) as original, Image.open(aug_path) as in_fold:
                assert original.size == in_fold.size
                assert np.array_equal(np.asarray(original)[:10], np.asarray(in_fold)[:10])
        for source in folds[k]:
            name = Path(pool[source]).name
            assert (fold_dir / info["val"] / name).read_bytes() == before[source]
    assert {f: Path(path).read_bytes() for f, path in pool.items()} == before
    assert run("S5")["augmented"] == s5["augmented"]
