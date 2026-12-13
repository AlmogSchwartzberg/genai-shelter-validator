"""Run: pytest Code/test_realism.py  (no GPU: only the counting and scoring logic of the realism checks)."""
import csv
import json
import math
from pathlib import Path

import pytest
import yaml

import realism

REPO = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load(open(REPO / "config.yaml"))
CLASSES = [{"name": r["name"], "role": r["role"]} for r in csv.DictReader(open(REPO / "Data/objects_table.csv", encoding="utf8"))]
SIZE = 960


def rec(i, cls, side, method="add_objects", edit_type=None, extra=()):
    boxes = [{"class": cls, "xyxy": [100, 100, 100 + side, 100 + side], "origin": "synthetic"}] + list(extra)
    return {"id": i, "image": f"synthetic/images/{i}.png", "method": method, "edit_type": edit_type, "boxes": boxes}


def entry(i, status, reason=None):
    return {"image": f"synthetic/images/{i}.png", "status": status, "reason": reason, "boxes": []}


def test_size_bucket_uses_the_512_reference():
    # 960 px image: 60 px on the image = 32 px at 512, the small/medium border
    assert realism.size_bucket([0, 0, 59, 10], SIZE) == "small"
    assert realism.size_bucket([0, 0, 60, 10], SIZE) == "medium"
    assert realism.size_bucket([0, 0, 10, 180], SIZE) == "large"   # 96 px at 512
    assert realism.size_bucket([0, 0, 10, 179], SIZE) == "medium"


def test_coverage_counts_generated_and_passed_per_class():
    meta = [rec("a", "glass_item", 40), rec("b", "glass_item", 90), rec("c", "glass_item", 200), rec("d", "vent_cover", 40)]
    journal = [entry("a", "ok"), entry("b", "rejected", "x"), entry("c", "ok"), entry("d", "ok")]
    rows = {r["class"]: r for r in realism.coverage_table(meta, journal, CLASSES, SIZE, target=2)}
    g = rows["glass_item"]
    assert (g["generated"], g["passed"]) == (3, 2)
    assert (g["passed_small"], g["passed_medium"], g["passed_large"]) == (1, 0, 1)
    assert g["meets_target"] is True and rows["vent_cover"]["meets_target"] is False
    assert rows["fire_extinguisher"]["generated"] == 0  # every class has a row, also an empty one


def test_real_boxes_do_not_count_for_a_class():
    kept = {"class": "light_fixture", "xyxy": [0, 0, 50, 50], "origin": "source"}
    rows = {r["class"]: r for r in realism.coverage_table([rec("a", "glass_item", 40, extra=[kept])], [entry("a", "ok")], CLASSES, SIZE)}
    assert rows["light_fixture"]["generated"] == 0 and rows["glass_item"]["generated"] == 1


def test_an_image_without_a_journal_line_is_generated_but_not_passed():
    rows = {r["class"]: r for r in realism.coverage_table([rec("a", "glass_item", 40)], [], CLASSES, SIZE)}
    assert (rows["glass_item"]["generated"], rows["glass_item"]["passed"]) == (1, 0)


def test_coverage_splits_passed_images_by_method():
    meta = [rec("a", "glass_item", 40), rec("b", "glass_item", 40, method="scene_edits", edit_type="add_people")]
    row = {r["class"]: r for r in realism.coverage_table(meta, [entry("a", "ok"), entry("b", "ok")], CLASSES, SIZE)}["glass_item"]
    assert (row["passed_add_objects"], row["passed_scene_edits"]) == (1, 1)


def test_edit_table_counts_each_edit_type():
    meta = [rec("a", "glass_item", 40, method="scene_edits", edit_type="add_people"),
            rec("b", "glass_item", 40, method="scene_edits", edit_type="add_people"),
            rec("c", "glass_item", 40)]
    rows = {r["edit_type"]: r for r in realism.edit_table(meta, [entry("a", "ok"), entry("b", "rejected", "x")], ("add_people", "room_size"))}
    assert (rows["add_people"]["generated"], rows["add_people"]["passed"]) == (2, 1)
    assert rows["room_size"]["generated"] == 0


def test_rejections_group_by_reason_without_the_numbers():
    journal = [entry("a", "rejected", "glass_item: detector IoU 0.00 < 0.4"), entry("b", "rejected", "glass_item: detector IoU 0.36 < 0.4"),
               entry("c", "rejected", "vent_cover: detector IoU 0.10 < 0.4"), entry("d", "ok")]
    assert realism.rejection_table(journal) == [{"reason": "glass_item: detector IoU # < #", "images": 2},
                                                {"reason": "vent_cover: detector IoU # < #", "images": 1}]


def files(prefix, n):
    return [f"{prefix}{i}.jpg" for i in range(n)]


def test_eye_test_has_n_of_each_kind_and_is_reproducible():
    items = realism.eye_test_items(files("r", 30), files("s", 30), n=20, seed=1)
    assert len(items) == 40 and sum(i["kind"] == "real" for i in items) == 20
    assert [i["id"] for i in items][:3] == ["01", "02", "03"]
    assert all(i["file"].startswith("r" if i["kind"] == "real" else "s") for i in items)
    assert items == realism.eye_test_items(files("r", 30), files("s", 30), n=20, seed=1)
    assert [i["kind"] for i in items] != [i["kind"] for i in sorted(items, key=lambda i: i["kind"])]  # shuffled


def test_eye_test_needs_enough_files():
    with pytest.raises(ValueError):
        realism.eye_test_items(files("r", 19), files("s", 30), n=20)


def test_binomial_p_is_exact():
    assert realism.binomial_p(0, 10) == pytest.approx(1.0)
    assert realism.binomial_p(10, 10) == pytest.approx(1 / 1024)
    assert realism.binomial_p(20, 40) == pytest.approx(0.5627, abs=1e-3)


def test_score_eye_test_perfect_and_chance_level():
    items = realism.eye_test_items(files("r", 20), files("s", 20), n=20, seed=3)
    perfect = realism.score_eye_test(items, {i["id"]: i["kind"] for i in items})
    assert perfect["accuracy"] == 1 and perfect["p_by_chance"] < 1e-9
    flipped = realism.score_eye_test(items, {i["id"]: "real" if i["kind"] == "synthetic" else "synthetic" for i in items})
    assert flipped["accuracy"] == 0 and flipped["synthetic_called_real"] == 1 and flipped["real_called_synthetic"] == 1
    all_real = realism.score_eye_test(items, {i["id"]: "real" for i in items})
    assert all_real["accuracy"] == 0.5 and all_real["synthetic_called_real"] == 1 and all_real["real_called_synthetic"] == 0


def test_score_eye_test_ignores_unanswered_and_unknown_ids():
    items = realism.eye_test_items(files("r", 20), files("s", 20), n=20, seed=3)
    one = {items[0]["id"]: items[0]["kind"], "99": "real"}
    s = realism.score_eye_test(items, one)
    assert (s["answered"], s["correct"]) == (1, 1)
    assert math.isnan(realism.score_eye_test(items, {})["accuracy"])


def test_report_keeps_all_five_checks_and_lists_classes_below_target(tmp_path):
    meta = [rec(str(i), "glass_item", 40) for i in range(3)]
    journal = [entry("0", "ok"), entry("1", "ok"), entry("2", "rejected", "glass_item: detector IoU 0.00 < 0.4")]
    cov = realism.coverage_table(meta, journal, CLASSES, SIZE, target=2)
    report = realism.build_report(cov, realism.edit_table(meta, journal, ("add_people",)), realism.rejection_table(journal),
                                  {"fid_all_real": 120.5}, {"synthetic_mean": 3.1, "synthetic_std": 0.2}, None)
    assert set(report) == {"filter", "fid", "inception_score", "coverage", "scene_edits", "eye_test", "classes_below_target"}
    assert "glass_item" not in report["classes_below_target"] and "vent_cover" in report["classes_below_target"]
    assert report["filter"]["rejected"] == 1 and report["filter"]["passed"] == 2
    text = realism.report_markdown(report)
    assert "120.500" in text and "not run" in text and "| glass_item | forbidden | 3 | 2 |" in text
    realism.write_report(report, tmp_path / "out")
    assert json.loads((tmp_path / "out/realism_report.json").read_text())["filter"]["passed"] == 2
    assert (tmp_path / "out/realism_report.md").read_text(encoding="utf-8").startswith("# Realism report")


def test_the_committed_synthetic_data_can_be_counted():
    """The real metadata and journal of the repo give a row per class and as many passed instances as the journal has ok images."""
    syn = REPO / CFG["synthetic_dir"]
    meta = [json.loads(l) for l in open(syn / "metadata.jsonl", encoding="utf-8") if l.strip()]
    journal = [json.loads(l) for l in open(syn / "autolabel.jsonl", encoding="utf-8") if l.strip()]
    cov = realism.coverage_table(meta, journal, CLASSES, CFG["generation"]["image_size"])
    assert [r["class"] for r in cov] == [c["name"] for c in CLASSES]
    assert sum(r["passed"] for r in cov) == sum(e["status"] == "ok" for e in journal)
    assert all(r["passed"] == r["passed_small"] + r["passed_medium"] + r["passed_large"] for r in cov)
