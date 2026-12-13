"""Realism checks for the synthetic images (PRD 3.7), the logic behind notebook 02_validate.

The notebook does the GPU work (Grounding-DINO filter, Inception features for FID and IS). Everything that can be
checked without a GPU lives here, so it has tests:
  coverage_table   images per class (generated / passed the filter), by method and by object size
  edit_table       the same for the scene edits (method B)
  rejection_table  why images were rejected
  eye_test_items   20 real + 20 synthetic photos in random order, with the answer key kept apart
  score_eye_test   how many the team guessed right, and how likely that is by chance
  build_report     one dict with all 5 checks, and report_markdown for the written version
Input is the synthetic folder: metadata.jsonl (Code/synth.py) and autolabel.jsonl (Code/autolabel.py).
"""
import json
import math
import random
import re
from collections import Counter

REFERENCE_PX = 512  # object sizes are compared at 512 px, the unit of `size_range` in Data/objects_table.csv
SIZE_BUCKETS = ("small", "medium", "large")


def size_bucket(box, image_size, small_px=32, large_px=96):
    """Long side of an xyxy box scaled to a 512 px image -> "small" (< small_px), "medium" or "large" (>= large_px)."""
    side = max(box[2] - box[0], box[3] - box[1]) * REFERENCE_PX / image_size
    return "small" if side < small_px else "large" if side >= large_px else "medium"


def settled(metadata, journal):
    """-> {image: (record, status)}; an image with no journal line yet counts as "pending"."""
    status = {e["image"]: e["status"] for e in journal}
    return {m["image"]: (m, status.get(m["image"], "pending")) for m in metadata}


def coverage_table(metadata, journal, classes, image_size, small_px=32, target=100):
    """One row per class (in the order of the objects table): how many images were generated for it, how many passed
    the filter, split by method and by the size of the painted object, and whether the PRD target is met.
    classes: [{"name", "role"}]. Only the painted (origin "synthetic") boxes count for a class."""
    rows = {c["name"]: {"class": c["name"], "role": c["role"], "generated": 0, "passed": 0,
                        **{f"passed_{b}": 0 for b in SIZE_BUCKETS}, "passed_add_objects": 0, "passed_scene_edits": 0}
            for c in classes}
    for rec, status in settled(metadata, journal).values():
        for cls in {b["class"] for b in rec["boxes"] if b.get("origin") == "synthetic"}:
            if cls not in rows:
                continue
            row = rows[cls]
            row["generated"] += 1
            if status != "ok":
                continue
            row["passed"] += 1
            row[f"passed_{rec['method']}"] = row.get(f"passed_{rec['method']}", 0) + 1
            box = max((b for b in rec["boxes"] if b["class"] == cls and b.get("origin") == "synthetic"),
                      key=lambda b: (b["xyxy"][2] - b["xyxy"][0]) * (b["xyxy"][3] - b["xyxy"][1]))
            row[f"passed_{size_bucket(box['xyxy'], image_size, small_px)}"] += 1
    out = list(rows.values())
    for row in out:
        row["meets_target"] = row["passed"] >= target
    return out


def edit_table(metadata, journal, edit_types):
    """Scene edits (method B): generated and passed images per edit type. Empty counts when method B has not run."""
    rows = {e: {"edit_type": e, "generated": 0, "passed": 0} for e in edit_types}
    for rec, status in settled(metadata, journal).values():
        if rec["method"] != "scene_edits" or rec.get("edit_type") not in rows:
            continue
        rows[rec["edit_type"]]["generated"] += 1
        rows[rec["edit_type"]]["passed"] += status == "ok"
    return list(rows.values())


def rejection_table(journal):
    """-> [{"reason", "images"}], most frequent first. Numbers in a reason are replaced by # so that
    "glass_item: detector IoU 0.00 < 0.4" and "... IoU 0.36 < 0.4" count as one reason per class."""
    reasons = Counter(re.sub(r"\d+(\.\d+)?", "#", (e["reason"] or "").strip()) for e in journal if e["status"] == "rejected")
    return [{"reason": r, "images": n} for r, n in reasons.most_common()]


def eye_test_items(real_files, synthetic_files, n=20, seed=42):
    """n real + n synthetic files in random order -> [{"id": "01".., "kind": "real"|"synthetic", "file"}].
    The key (kind per id) must not be shown to the people who guess."""
    rng = random.Random(seed)
    if min(len(real_files), len(synthetic_files)) < n:
        raise ValueError(f"need {n} real and {n} synthetic files, have {len(real_files)} and {len(synthetic_files)}")
    picked = [("real", f) for f in rng.sample(sorted(real_files), n)] + [("synthetic", f) for f in rng.sample(sorted(synthetic_files), n)]
    rng.shuffle(picked)
    width = len(str(len(picked)))
    return [{"id": str(i + 1).zfill(width), "kind": k, "file": f} for i, (k, f) in enumerate(picked)]


def binomial_p(correct, n, p=0.5):
    """Probability of getting at least `correct` of n right by guessing (one-sided, exact)."""
    return sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(correct, n + 1))


def score_eye_test(items, guesses):
    """guesses: {id: "real" | "synthetic"} -> accuracy overall and per kind, and p of that by chance.
    Ids with no guess are not counted. Accuracy near 0.5 means people cannot tell them apart."""
    key = {i["id"]: i["kind"] for i in items}
    answered = {i: g for i, g in guesses.items() if i in key}
    if not answered:
        return {"answered": 0, "correct": 0, "accuracy": math.nan, "p_by_chance": math.nan,
                "synthetic_called_real": math.nan, "real_called_synthetic": math.nan}
    correct = sum(g == key[i] for i, g in answered.items())

    def called(kind, wrong):  # share of the images of `kind` that were taken for `wrong`
        ids = [i for i in answered if key[i] == kind]
        return sum(answered[i] == wrong for i in ids) / len(ids) if ids else math.nan

    return {"answered": len(answered), "correct": correct, "accuracy": correct / len(answered),
            "p_by_chance": binomial_p(correct, len(answered)),
            "synthetic_called_real": called("synthetic", "real"), "real_called_synthetic": called("real", "synthetic")}


def build_report(coverage, edits, rejections, fid, inception, eye):
    """All five PRD 3.7 checks in one dict. fid / inception / eye are dicts from the notebook (or None if not run)."""
    return {"filter": {"rejections": rejections, "rejected": sum(r["images"] for r in rejections),
                       "passed": sum(r["passed"] for r in coverage)},
            "fid": fid, "inception_score": inception, "coverage": coverage, "scene_edits": edits, "eye_test": eye,
            "classes_below_target": [r["class"] for r in coverage if not r["meets_target"]]}


def report_markdown(report):
    """The report as text for the repo and the slides."""
    def fmt(v):
        return "not run" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))

    lines = ["# Realism report", ""]
    f = report["filter"]
    lines += ["## 1. Automatic filter", f"- {f['passed']} images passed, {f['rejected']} images rejected."]
    lines += [f"  - {r['images']} x {r['reason'] or 'no reason recorded'}" for r in f["rejections"][:10]]
    fid = report["fid"] or {}
    lines += ["", "## 2. FID (lower is closer to real photos; diagnostic only, few images make it noisy)"]
    lines += [f"- {k}: {fmt(v)}" for k, v in fid.items()] or ["- not run"]
    isc = report["inception_score"] or {}
    lines += ["", "## 3. Inception Score (higher is more varied and recognisable)"]
    lines += [f"- {k}: {fmt(v)}" for k, v in isc.items()] or ["- not run"]
    lines += ["", "## 4. Coverage (images that passed the filter per class)", "",
              "| class | role | generated | passed | small | medium | large | target met |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['class']} | {r['role']} | {r['generated']} | {r['passed']} | {r['passed_small']} | "
              f"{r['passed_medium']} | {r['passed_large']} | {'yes' if r['meets_target'] else 'NO'} |" for r in report["coverage"]]
    eye = report["eye_test"]
    lines += ["", "## 5. Human eye test"]
    lines += ([f"- {eye['correct']} of {eye['answered']} right (accuracy {fmt(eye['accuracy'])}, by chance p = {fmt(eye['p_by_chance'])}); "
               f"{fmt(eye['synthetic_called_real'])} of the synthetic images were taken for real."]
              if eye and eye["answered"] else ["- not run"])
    return "\n".join(lines) + "\n"


def write_report(report, folder):
    """Save realism_report.json and realism_report.md in folder."""
    from pathlib import Path
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "realism_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    (folder / "realism_report.md").write_text(report_markdown(report), encoding="utf-8")
