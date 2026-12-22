"""Auto-label synthetic images: verify generated boxes, write YOLO labels (PRD 3.4, 3.7 check 5).

Input : {drive_root}/synthetic/metadata.jsonl, written by 01_generate (Code/synth.py, README "Synthetic data format").
        Used fields per line: "image" (path relative to drive_root) and
        "boxes": [{"class": name from objects_table.csv, "xyxy": [x0, y0, x1, y1] pixels of the saved image,
                   "origin": "synthetic" | "source"}]
        "synthetic" = the painted object (add_objects). "source" = a box from the real photo, kept and protected
        (shifted/scaled for room_size). Only synthetic boxes can be wrong, so only they go to the detector;
        source boxes are kept as they are (clipped to the image). A missing origin counts as synthetic.
Output: {drive_root}/synthetic/labels/<image stem>.txt   YOLO lines, only for images that pass
        {drive_root}/synthetic/autolabel.jsonl           one line per image: status ok|rejected, reason, boxes
        Labels stay in one folder, also when the images are in subfolders of synthetic/images/. A rejected image
        has no label file: train only on images that have one (YOLO treats a missing label as background).
Real photos (config real_dir, in the repo) are labeled by the team in Roboflow, not here.
Class id = row order of Data/objects_table.csv without the lookalikes. A painted lookalike is verified but gets no
label line: it stays background, so an image with only a lookalike has an empty label file. Rerun resumes: the detector skips an image if its
journal line says rejected, or says ok and its label file exists. Label files of ok images are written again from the
journal on every run: it keeps class names, so a file written with older class ids is corrected.
"""
import csv
import json
import math
import os
from pathlib import Path

from PIL import Image, ImageChops


def load_classes(csv_path):
    """-> (names in row order, {lookalike name: the object it imitates})."""
    rows = list(csv.DictReader(open(csv_path, encoding="utf8")))
    return [r["name"] for r in rows], {r["name"]: r["lookalike_of"] for r in rows if r["lookalike_of"]}


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def error_rates(images, forbidden, threshold=0.5):
    """Missed forbidden objects (PRD 3.9). images: [(ground truth, predictions)], each a list of (class name, xyxy).
    Every ground-truth object is checked against all predictions, not against a one-to-one match: the detector can put
    two classes on one object.
    A forbidden object is missed only if no box of any forbidden class overlaps it (the shelter is invalid either way).
    -> [{"error", "rate" (nan with no such object), "of_objects"}]"""
    def rate(cls):
        hits = [not any(p in forbidden and iou(box, b) >= threshold for p, b in preds)
                for gt, preds in images for c, box in gt if c == cls]
        return {"rate": sum(hits) / len(hits) if hits else math.nan, "of_objects": len(hits)}

    return [{"error": f"{c} not detected", **rate(c)} for c in forbidden]


def red_fraction(img, box):
    """Share of pixels inside box that are clearly red (hue within about 17 degrees of red, saturated, not dark).
    The detector confirms the kind of object, not its colour, and the generator sometimes paints a black or gray one."""
    import numpy as np

    left, top, right, bottom = (int(round(v)) for v in box)
    pixels = np.asarray(img.convert("RGB").crop((left, top, right, bottom)).convert("HSV"))
    if pixels.size == 0:
        return 0.0
    hue, saturation, value = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    red = ((hue <= 12) | (hue >= 236)) & (saturation >= 100) & (value >= 60)
    return float(red.mean())


def clip_box(xyxy, w, h):
    """Box clipped to the image, or None if a coordinate is not finite or less than 2 px is left."""
    x0, y0, x1, y1 = (float(v) for v in xyxy)
    if not all(map(math.isfinite, (x0, y0, x1, y1))):
        return None
    x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)
    return [x0, y0, x1, y1] if x1 - x0 >= 2 and y1 - y0 >= 2 else None


def to_yolo(class_id, xyxy, w, h):
    x0, y0, x1, y1 = xyxy
    return f"{class_id} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


def read_yolo(path):
    """A label file -> [(class id, [xc, yc, w, h]), ...]. A broken line is a ValueError that names it."""
    out = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            cid, xc, yc, w, h = line.split()
            out.append((int(cid), [float(xc), float(yc), float(w), float(h)]))
        except ValueError:
            raise ValueError(f"{path} line {n}: expected 'class xc yc w h', got {line!r}") from None
    return out


def read_jsonl(path):
    """Lines as dicts. A half-written last line (disconnect) is ignored; a bad line anywhere else is an error."""
    if not path.exists():
        return []
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    out = []
    for i, l in enumerate(lines):
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            if i < len(lines) - 1:
                raise
    return out


def grounding_dino(cfg):
    """Zero-shot detector as detect(image, phrase) -> [xyxy, ...]. Needs transformers and a GPU for speed."""
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    al = cfg["autolabel"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = AutoProcessor.from_pretrained(al["detector"])
    model = AutoModelForZeroShotObjectDetection.from_pretrained(al["detector"]).to(device).eval()

    def detect(img, phrase):
        inputs = proc(images=img.convert("RGB"), text=phrase.lower().rstrip(".") + ".", return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs)
        # positional args: the keyword for the box threshold differs between transformers versions
        res = proc.post_process_grounded_object_detection(
            out, inputs.input_ids, al["box_threshold"], al["text_threshold"], [img.size[::-1]])[0]
        return res["boxes"].detach().cpu().tolist()

    return detect


def added_scene_object(rec, root, img, prompts, min_iou, detect):
    """Flag detections in the edit that lack a matching detection in the source."""
    with Image.open(root / rec["source"]) as source_file:
        source = source_file.convert("RGB")
    size = source.width
    inner = round(size / (rec.get("factor") or 1))
    offset = (size - inner) // 2
    scale = inner / size
    reference = source.resize((inner, inner), Image.Resampling.LANCZOS) if scale != 1 else source

    def unchanged(box):
        x0, y0, x1, y1 = [round(v) for v in box]
        if not (offset <= x0 < x1 <= offset + inner and offset <= y0 < y1 <= offset + inner):
            return False
        prior = reference.crop((x0 - offset, y0 - offset, x1 - offset, y1 - offset))
        diff = ImageChops.difference(prior, img.crop((x0, y0, x1, y1)).convert("RGB"))
        histogram = diff.histogram()
        return sum(sum(histogram[start:start + 3]) for start in (0, 256, 512)) >= 0.98 * 3 * prior.width * prior.height

    for phrase in prompts:
        edited = [box for raw in detect(img, phrase) if (box := clip_box(raw, *img.size))]
        if rec.get("edit_type") == "room_size" and phrase == "column. pillar. ceiling beam":
            # An almost full-width swath from the top edge is the ceiling itself, not a beam.
            edited = [box for box in edited if not (box[1] <= img.height * 0.015
                      and box[2] - box[0] >= img.width * 0.90 and box[3] - box[1] >= img.height * 0.18)]
        if not edited:
            continue
        original = [
            [v * scale + offset for v in box]
            for raw in detect(source, phrase)
            if (box := clip_box(raw, *source.size))
        ]
        if any(not unchanged(new) and not any(iou(new, old) >= min_iou for old in original) for new in edited):
            return phrase
    return None


def detect_near_box(img, target, phrase, detect):
    left, top, right, bottom = target
    margin = max(24, round(max(right - left, bottom - top) * 0.55))
    crop = (max(0, math.floor(left) - margin), max(0, math.floor(top) - margin),
            min(img.width, math.ceil(right) + margin), min(img.height, math.ceil(bottom) + margin))
    patch = img.crop(crop)
    return [[v + crop[i % 2] for i, v in enumerate(box)]
            for raw in detect(patch, phrase) if (box := clip_box(raw, *patch.size))]


def room_size_border_issue(rec, root, img):
    """Reject lateral extensions left as flat padding or blurred edge streaks."""
    import numpy as np
    from scipy.ndimage import gaussian_filter

    with Image.open(root / rec["source"]) as source_file:
        source = source_file.convert("RGB")
    size = source.width
    pad_gray = 114
    bounds = ImageChops.difference(source, Image.new("RGB", source.size, (pad_gray,) * 3)).getbbox()
    if bounds is None:
        return "source contains no visible room"
    inner = round(size / (rec.get("factor") or 1))
    offset, scale = (size - inner) // 2, inner / size
    left, top, right, bottom = [offset + round(value * scale) for value in bounds]
    # Ignore intentional padding above and below the room, plus the feathered join.
    trim = max(2, size // 64)
    rows = slice(top + trim, bottom - trim)
    if rows.stop - rows.start < 2 * trim:
        return "no visible room area to verify"
    pixels = np.asarray(img.convert("RGB"), dtype=np.float32)
    luminance = pixels @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    detail = np.abs(luminance - gaussian_filter(luminance, 1))
    reference_width = max(trim * 2, round(size * 0.07))
    sides = (
        ("left", slice(0, left - trim), slice(left + trim, left + trim + reference_width)),
        ("right", slice(right + trim, size), slice(right - trim - reference_width, right - trim)),
    )
    issues = []
    for name, side, reference in sides:
        if side.stop - side.start < trim:
            continue
        strip, values = pixels[rows, side], luminance[rows, side]
        side_detail = float(detail[rows, side].mean())
        room_detail = float(detail[rows, reference].mean())
        neutral = (np.ptp(strip, axis=2) <= 10) & (np.abs(values - pad_gray) <= 15)
        reference_gray = (np.ptp(pixels[rows, reference], axis=2) <= 10) & (np.abs(luminance[rows, reference] - pad_gray) <= 15)
        window = max(3 * trim, neutral.shape[0] // 4)
        has_gray_patch = any(
            neutral[start:start + window].mean() >= 0.85
            and reference_gray[start:start + window].mean() < 0.70
            and detail[rows, side][start:start + window].mean() <= 0.55
            for start in range(0, neutral.shape[0] - window + 1, trim)
        )
        if has_gray_patch or (neutral.mean() >= 0.72 and side_detail <= 0.65 and reference_gray.mean() < 0.72):
            issues.append(f"{name}: flat gray padding in the extension")
            continue
        horizontal_spread = float(values.std(axis=1).mean())
        vertical_spread = float(values.mean(axis=1).std())
        texture_lost = room_detail >= 0.9 and side_detail <= room_detail * 0.30
        streaked = horizontal_spread <= 1.7 and vertical_spread >= 8
        if texture_lost and (side_detail <= 0.55 or streaked):
            issues.append(f"{name}: blurred extension ({side_detail:.2f} detail vs {room_detail:.2f} in source-side strip)")
    return "; ".join(issues) or None


def verify_added_furniture(rec, root, img, min_iou, detect):
    """Require newly detected furniture overlapping the intended region."""
    attrs = rec.get("attributes", {})
    furniture, target = attrs.get("furniture"), attrs.get("placement")
    if furniture not in ("bench", "table") or not target:
        return "missing furniture class or planned placement"
    left, top, right, bottom = target
    margin = max(16, round((right - left) * 0.3))
    crop = (max(0, left - margin), max(0, top - margin),
            min(img.width, right + margin), min(img.height, bottom + margin))

    def detections(image):
        found = [box for raw in detect(image, furniture) if (box := clip_box(raw, *image.size))]
        patch = image.crop(crop)
        for raw in detect(patch, furniture):
            box = clip_box(raw, *patch.size)
            if box:
                found.append([v + crop[i % 2] for i, v in enumerate(box)])
        return found

    edited = [box for box in detections(img) if iou(box, target) >= min_iou]
    if not edited:
        return f"no {furniture} detected with IoU >= {min_iou:.2f} in the edited region"
    with Image.open(root / rec["source"]) as source_file:
        original = detections(source_file.convert("RGB"))
    if all(any(iou(box, prior) >= min_iou for prior in original) for box in edited):
        return f"detected {furniture} was already present in the source"
    return None


def label_image(rec, root, names, parents, cfg, detect):
    """-> (status, reason, boxes, (w, h)). Rejects the whole image if any box is invalid or a synthetic box fails."""
    al = cfg["autolabel"]
    img = Image.open(root / rec["image"])
    w, h = img.size
    if not rec["boxes"]:
        return "rejected", "no boxes", [], (w, h)
    out = []
    for b in rec["boxes"]:
        cls = b["class"]
        if cls not in names:
            raise ValueError(f"class {cls!r} is not in objects_table.csv")
        box = clip_box(b["xyxy"], w, h)
        if box is None:
            return "rejected", f"{cls}: box is not finite, empty or outside the image", out, (w, h)
        if b.get("origin", "synthetic") == "source":
            out.append({"class": cls, "xyxy": box})
            continue
        # a lookalike is checked with its own phrase if set, else with the object it imitates: the detector
        # confirms "an object of this kind sits here", not that the defect is right (that stays a manual check)
        phrase = al["prompts"].get(cls) or al["prompts"][parents[cls]]
        dets = [d for d in (clip_box(d, w, h) for d in detect(img, phrase)) if d]  # compare inside the image
        best = max(dets, key=lambda d: iou(box, d), default=None)
        score = iou(box, best) if best else 0.0
        if score < al["min_iou"] and cls in ("shelter_sign", "wrong_sign"):
            cropped = detect_near_box(img, box, phrase, detect)
            best = max(cropped, key=lambda d: iou(box, d), default=None)
            score = iou(box, best) if best else 0.0
        if score < al["min_iou"]:
            return "rejected", f"{cls}: detector IoU {score:.2f} < {al['min_iou']}", out, (w, h)
        min_red = al.get("min_red_fraction", {}).get(cls)
        if min_red is not None and (red := red_fraction(img, box)) < min_red:
            return "rejected", f"{cls}: red pixels {red:.2f} < {min_red}", out, (w, h)
        out.append({"class": cls, "xyxy": best if al["refine"] else box, "iou": round(score, 3)})
    attributes = rec.get("attributes", {})
    if rec.get("edit_type") == "room_size":
        reason = room_size_border_issue(rec, root, img)
        if reason:
            return "rejected", reason, out, (w, h)
    if rec.get("edit_type") == "add_furniture":
        reason = verify_added_furniture(rec, root, img, al["min_iou"], detect)
        if reason:
            return "rejected", reason, out, (w, h)
    expected_height = attributes.get("expected_person_height")
    if rec.get("edit_type") == "add_people" and expected_height is not None:
        left, top, right, bottom = attributes["placement"]
        people = [box for raw in detect(img, "person") if (box := clip_box(raw, w, h))]
        within = [box for box in people if left <= (box[0] + box[2]) / 2 <= right and top <= box[3] <= bottom + h * 0.025]
        if not within:
            return "rejected", "no person detected at the planned floor position", out, (w, h)
        height = max(box[3] - box[1] for box in within)
        if height < 0.8 * expected_height or height > 1.2 * expected_height:
            return "rejected", f"person height {height:.0f}px differs from scene estimate {expected_height}px", out, (w, h)
    prompts = al.get("scene_extra_prompts", {}).get(rec.get("edit_type"), ())
    if prompts and (phrase := added_scene_object(rec, root, img, prompts, al["min_iou"], detect)):
        return "rejected", f"possible new object in scene edit: {phrase}", out, (w, h)
    return "ok", None, out, (w, h)


def run(cfg, root, names, parents, detect):
    """Label every image in metadata.jsonl that autolabel.jsonl does not settle yet. -> counts per status."""
    root = Path(root)
    syn = root / "synthetic"
    classes = [n for n in names if n not in parents]  # parents holds exactly the lookalikes
    (syn / "labels").mkdir(parents=True, exist_ok=True)

    def write_label(image, boxes, w, h):
        lines = [to_yolo(classes.index(b["class"]), b["xyxy"], w, h) for b in boxes if b["class"] not in parents]
        (syn / "labels" / (Path(image).stem + ".txt")).write_text("".join(l + "\n" for l in lines))

    journal = syn / "autolabel.jsonl"
    # keep one line per image; drop an "ok" whose label file is gone and a half-written last line, so they are redone
    done = {e["image"]: e for e in read_jsonl(journal)
            if e["status"] == "rejected" or (syn / "labels" / (Path(e["image"]).stem + ".txt")).exists()}
    tmp = journal.with_name(journal.name + ".tmp")
    tmp.write_text("".join(json.dumps(e) + "\n" for e in done.values()))
    os.replace(tmp, journal)
    for e in done.values():
        if e["status"] == "ok" and (root / e["image"]).is_file():
            with Image.open(root / e["image"]) as img:
                write_label(e["image"], e["boxes"], *img.size)
    counts = {"ok": 0, "rejected": 0}
    with journal.open("a") as f:
        for rec in read_jsonl(syn / "metadata.jsonl"):
            if rec["image"] in done:  # also skips a duplicate row of this run
                continue
            status, reason, boxes, (w, h) = label_image(rec, root, names, parents, cfg, detect)
            if status == "ok":
                write_label(rec["image"], boxes, w, h)
            entry = {"image": rec["image"], "status": status, "reason": reason, "boxes": boxes}
            f.write(json.dumps(entry) + "\n")  # label first, journal second: a crash in between just redoes the image
            f.flush()
            done[rec["image"]] = entry
            counts[status] += 1
    return counts
