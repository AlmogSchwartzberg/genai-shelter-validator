"""Synthetic image generation (PRD 3.4-3.6, 3.11). Plain helpers plus one Stable Diffusion painter;
Code/01_generate.ipynb drives it. Everything except make_painter() runs without a GPU (see test_synth.py).

Drive layout (drive_root):
  real/                       real photos + annotations.json (COCO, boxes proposed by Code/autolabel.py and reviewed by hand);
                              split.json is written here. It lives in the repo (config real_dir, Data/real), not in Drive
                              (photos are fitted into image_size x image_size without stretching: gray padding, boxes shifted)
  synthetic/images/add_objects/<id>.png    generated image (method A), image_size x image_size
  synthetic/images/room_changes/<id>.png   generated image (method B, scene edits)
  synthetic/source_<size>/       fitted copy of the real photo each image started from (<stem>_<crc32 of the path>.png)
  synthetic/metadata.jsonl    images that passed the generation filter, one JSON per line (input of Code/autolabel.py)
  synthetic/rejected.jsonl    images the filter dropped, same fields; the png stays on disk (PRD 8)
The prompts are written by hand in the `prompts` section of config.yaml (PRD 3.11); load_prompts checks their structure.

metadata.jsonl line:
  {"id", "image": "synthetic/images/<add_objects|room_changes>/<id>.png", "method": "add_objects"|"scene_edits",
   "edit_type": null|"add_people"|"add_furniture"|"room_size"|"room_style",
   "source": "synthetic/source_<size>/<stem>.png", "source_real": "real/<file>",
   "boxes": [{"class", "xyxy": [x0,y0,x1,y1] px of the saved image, "origin": "synthetic"|"source"}],
   "prompt", "negative_prompt", "attributes", "seed", "model", "placement", "strength",
   "filter": {"passed", "reasons", "box_change", "paint_change"}}
Class id = row order of Data/objects_table.csv (0-based), the same as Code/autolabel.py.
"""
import csv
import hashlib
import json
import math
import random
import re
import shutil
import zlib
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from autolabel import read_yolo, to_yolo

EDITS = ("add_people", "add_furniture", "room_size", "room_style")
# Region sizes for people / furniture at 512 px: (width range, height range, how many). Assumed values.
REGIONS = {"add_people": ((40, 100), (120, 260), (1, 2)), "add_furniture": ((100, 240), (60, 150), (1, 1))}
PROMPT_LISTS = ("shelter_types", "lighting", "clutter", "people", "furniture", "room_style")
# Phrases in these lists reach scene edits, where a new light, picture, bottle... would be an unlabeled class instance.
SCENE_LISTS = ("lighting", "clutter", "people", "furniture", "room_style")
UNLABELED = r"\b(lights?|lamps?|fixtures?|pictures?|frames?|framed|mirrors?|glass|vases?|jars?|bottles?|water|extinguishers?|cylinders?|signs?|vents?)\b"
PAD_GRAY = (114, 114, 114)  # the same gray YOLO letterboxing uses
VENT_PAINT = {"gray": (132, 147, 149), "off-white": (216, 215, 201),
              "rust red": (155, 77, 60), "sage green": (134, 154, 131)}


# ---------- objects table, real photos, attributes ----------
def load_objects(path):
    """Rows of objects_table.csv; every column filled (lookalike_of only for lookalikes) and every lookalike
    points to a required object (PRD 3.2, 10)."""
    rows = list(csv.DictReader(open(path, encoding="utf8")))
    by_name = {r["name"]: r for r in rows}
    for r in rows:
        blank = [k for k, v in r.items() if not (v or "").strip() and not (k == "lookalike_of" and r["role"] != "lookalike")]
        if blank:
            raise ValueError(f"{r['name']}: empty column(s) {blank}")
        if r["role"] == "lookalike" and by_name.get(r["lookalike_of"], {}).get("role") != "required":
            raise ValueError(f"{r['name']}: lookalike_of {r['lookalike_of']!r} is not a required object in the table")
    return rows


def detector_classes(rows):
    """The classes a detector learns, in YOLO id order. A lookalike has no box: it stays in the photo as background."""
    return [r["name"] for r in rows if r["role"] != "lookalike"]


def size_range(row):
    """'40-160 px (estimate)' -> (40, 160): longer side of the box at 512 px."""
    return tuple(int(v) for v in re.search(r"(\d+)\s*-\s*(\d+)", row["size_range"]).groups())


def letterbox(w, h, size):
    """Fit a w x h photo into size x size without stretching -> (x scale, y scale, x offset, y offset, new w, new h)."""
    if w <= 0 or h <= 0:
        raise ValueError(f"image size {w}x{h} is not positive")
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    return nw / w, nh / h, (size - nw) // 2, (size - nh) // 2, nw, nh


def load_photo(path, size):
    """-> the photo fitted into size x size on a gray canvas, the same transform load_real applies to the boxes."""
    img = Image.open(path).convert("RGB")
    _, _, ox, oy, nw, nh = letterbox(*img.size, size)
    canvas = Image.new("RGB", (size, size), PAD_GRAY)
    canvas.paste(img.resize((nw, nh), Image.LANCZOS), (ox, oy))
    return canvas


def load_real(real_dir, names, size):
    """Images listed in real/annotations.json (COCO) -> [{"file", "boxes": [{"class", "xyxy"}], "pad": [xyxy, ...]}]
    with boxes moved to the fitted photo (see letterbox) and `pad` the gray border rectangles, where nothing may be
    painted. An image missing from the file is unlabeled: skipped. The file's width/height must match the photo."""
    real_dir = Path(real_dir)
    coco = json.load(open(real_dir / "annotations.json"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    unknown = sorted(set(cats.values()) - set(names))
    if unknown:
        raise ValueError(f"classes in annotations.json but not in objects_table.csv: {unknown}")
    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)
    items = []
    for im in sorted(coco["images"], key=lambda i: i["file_name"]):
        path = real_dir / im["file_name"]
        if not path.exists():
            raise FileNotFoundError(path)
        sx, sy, ox, oy, nw, nh = letterbox(im["width"], im["height"], size)
        if Image.open(path).size != (im["width"], im["height"]):
            raise ValueError(f"{im['file_name']}: annotations.json says {im['width']}x{im['height']}, the file is {Image.open(path).size}")
        boxes = []
        for a in anns[im["id"]]:
            x, y, w, h = a["bbox"]
            if not (w > 0 and h > 0 and x >= 0 and y >= 0 and x + w <= im["width"] + 1 and y + h <= im["height"] + 1):
                raise ValueError(f"{im['file_name']}: box {a['bbox']} is empty or outside the photo")
            boxes.append({"class": cats[a["category_id"]], "xyxy": [round(x * sx + ox, 1), round(y * sy + oy, 1), round((x + w) * sx + ox, 1), round((y + h) * sy + oy, 1)]})
        pad = [[0, 0, ox, size], [ox + nw, 0, size, size], [0, 0, size, oy], [0, oy + nh, size, size]]
        items.append({"file": im["file_name"], "boxes": boxes, "pad": [p for p in pad if p[2] > p[0] and p[3] > p[1]]})
    return items


def load_split(real_dir, items, seed, test=0.2, val=0.1):
    """real/split.json, created once with the seed (PRD 3.3): {"train", "val", "test"} lists of file names.
    Checked every time: no photo in two parts, every listed photo exists. Photos added later are in no list
    until split.json is deleted and rebuilt."""
    path = Path(real_dir) / "split.json"
    if path.exists():
        split = json.load(open(path))
    else:
        files = sorted(i["file"] for i in items)
        random.Random(seed).shuffle(files)
        n_test = round(len(files) * test)
        n_val = round((len(files) - n_test) * val)
        split = {"test": files[:n_test], "val": files[n_test:n_test + n_val], "train": files[n_test + n_val:]}
        json.dump(split, open(path, "w"), indent=1)
    listed = [f for part in ("train", "val", "test") for f in split.get(part, [])]
    dup = sorted(f for f, n in Counter(listed).items() if n > 1)
    missing = sorted(set(listed) - {i["file"] for i in items})
    if dup or missing:
        raise ValueError(f"{path}: photos in more than one part: {dup}; listed but not in annotations.json: {missing}")
    return split


def source_part(source_real, split_of):
    """Which part of the real split a synthetic image was built from, or None when that cannot be told.
    run() writes source_real as real/<file name in annotations.json>. split_of: {file name: part}."""
    if not isinstance(source_real, str):
        return None
    return split_of.get(source_real.replace("\\", "/").removeprefix("real/"))


def validate_prompts(prompts, names):
    """Raises on a wrong structure; returns warnings: negations (Stable Diffusion ignores 'no'/'without') and words in
scene-edit lists that name a class object (light, picture, mirror, bottle...), which would be painted without a box."""
    for key in PROMPT_LISTS:
        if not prompts.get(key) or not all(isinstance(s, str) and s.strip() for s in prompts[key]):
            raise ValueError(f"prompts: {key!r} must be a non-empty list of strings")
    missing = [n for n in names if not prompts.get("object_variants", {}).get(n)]
    if missing:
        raise ValueError(f"prompts: object_variants has no entries for {missing}")
    phrases = [(k, s) for k in PROMPT_LISTS for s in prompts[k]] + [(n, s) for n, v in prompts["object_variants"].items() for s in v]
    warnings = [f"{k}: {s!r}" for k, s in phrases if re.search(r"\b(no|not|without|lacking|missing)\b", s, re.I)]
    return warnings + [f"{k}: {s!r} (a scene edit may paint an unlabeled class)" for k in SCENE_LISTS for s in prompts[k] if re.search(UNLABELED, s, re.I)]


def load_prompts(cfg, names):
    """The prompts written by hand in the `prompts` section of config.yaml. Raises on a wrong structure.
    Warnings (negations, class objects in scene-edit lists) come from validate_prompts."""
    if not cfg.get("prompts"):
        raise ValueError("config.yaml has no `prompts` section")
    validate_prompts(cfg["prompts"], names)
    return cfg["prompts"]


# ---------- geometry ----------
def overlap(a, b, margin=0):
    return a[0] - margin < b[2] and b[0] - margin < a[2] and a[1] - margin < b[3] and b[1] - margin < a[3]


def scaled_px(value, size):
    """Convert 512-based design lengths to pixels on the generated canvas."""
    return round(value * size / 512)


def place(rng, size, w, h, avoid, y_min=0, margin=None, tries=60):
    """Random w x h box fully inside the image and at least `margin` px away from every box in `avoid`."""
    if margin is None:
        margin = scaled_px(8, size)
    if w > size or h > size:
        return None
    for _ in range(tries):
        x0, y0 = rng.randint(0, size - w), rng.randint(min(y_min, size - h), size - h)
        box = [x0, y0, x0 + w, y0 + h]
        if not any(overlap(box, a, margin) for a in avoid):
            return box
    return None


def rects_mask(size, boxes):
    mask = np.zeros((size, size), np.uint8)
    for x0, y0, x1, y1 in boxes:
        mask[int(y0):int(y1), int(x0):int(x1)] = 255
    return Image.fromarray(mask)


def grid_round(box, size, margin=None):
    """Box grown by `margin` px and rounded out to the 8 px grid of the Stable Diffusion latent, so a mask edge
    never cuts through the box (the mask is downsampled 8x, an edge inside a block repaints the whole block)."""
    if margin is None:
        margin = scaled_px(8, size)
    x0, y0, x1, y1 = box
    return [max(0, int((x0 - margin) // 8 * 8)), max(0, int((y0 - margin) // 8 * 8)),
            min(size, math.ceil((x1 + margin) / 8) * 8), min(size, math.ceil((y1 + margin) / 8) * 8)]


def shrink_canvas(img, factor, size, pad=()):
    """Shrink the photo by 1/factor and mark the outer border and letterbox padding for outpainting.
    -> canvas, mask (255 = paint), scale, offset (box = box * scale + offset)."""
    inner = round(size / factor)
    off = (size - inner) // 2
    canvas = Image.new("RGB", (size, size), (127, 127, 127))
    canvas.paste(img.resize((inner, inner), Image.LANCZOS), (off, off))
    mask = np.full((size, size), 255, np.uint8)
    mask[off:off + inner, off:off + inner] = 0
    scale = inner / size
    for x0, y0, x1, y1 in pad:
        left, top = math.floor(x0 * scale) + off, math.floor(y0 * scale) + off
        right, bottom = math.ceil(x1 * scale) + off, math.ceil(y1 * scale) + off
        mask[top:bottom, left:right] = 255
    return canvas, Image.fromarray(mask), scale, off


def export_yolo(real_dir, out_dir, names, size, seed, test=0.2, val=0.1):
    """The real photos in the layout Ultralytics trains on (PRD 3.8: COCO converted to YOLO):
    out_dir/<train|val|test>/images/<file>.png + labels/<file>.txt and out_dir/data.yaml. Photos are fitted like
    load_real, parts come from real/split.json. Stops if a photo is in no part or one photo is in two parts.
    -> {"yaml", "fingerprint" of photos + labels + parts, "train" / "val" / "test": image paths}"""
    real_dir, out_dir = Path(real_dir), Path(out_dir).resolve()
    items = {i["file"]: i for i in load_real(real_dir, names, size)}
    split = load_split(real_dir, list(items.values()), seed, test, val)
    parts = ("train", "val", "test")
    stale = sorted(set(items) - {f for part in parts for f in split[part]})
    if stale:
        raise ValueError(f"{len(stale)} photo(s) are in no part of split.json, e.g. {stale[:3]}: delete split.json to rebuild it")
    seen, out, fingerprint = {}, {"yaml": str(out_dir / "data.yaml")}, hashlib.md5()
    for part in parts:
        shutil.rmtree(out_dir / part, ignore_errors=True)  # files of an older split would leak between parts
        (out_dir / part / "images").mkdir(parents=True)
        (out_dir / part / "labels").mkdir()
        out[part] = []
        for f in split[part]:
            digest = hashlib.md5((real_dir / f).read_bytes()).hexdigest()
            other_file, other_part = seen.setdefault(digest, (f, part))
            if other_part != part:
                raise ValueError(f"the same photo is in two parts: {other_file} ({other_part}) and {f} ({part})")
            name = f.replace("/", "_")
            image = out_dir / part / "images" / f"{name}.png"
            load_photo(real_dir / f, size).save(image)
            labels = "\n".join(to_yolo(names.index(b["class"]), b["xyxy"], size, size) for b in items[f]["boxes"])
            (out_dir / part / "labels" / f"{name}.txt").write_text(labels)
            fingerprint.update(f"{part} {f} {digest} {labels};".encode())
            out[part].append(str(image))
    data = {"path": out_dir.as_posix(), **{part: f"{part}/images" for part in parts}, "names": list(names)}
    Path(out["yaml"]).write_text(json.dumps(data), encoding="utf8")  # JSON is valid YAML
    out["fingerprint"] = fingerprint.hexdigest()[:8]
    return out


def dhash(path):
    """64-bit difference hash: the same picture resized or re-encoded gives (almost) the same bits."""
    g = np.asarray(Image.open(path).convert("L").resize((9, 8), Image.LANCZOS), np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


def make_folds(real_dir, items, split, names, k, seed, near_bits=6, manual_groups=()):
    """K-fold cross-validation (PRD 3.8): the train + val photos of `split` in k folds, the test photos in none.
    Near-identical photos (hashes differ in <= near_bits bits) and each of manual_groups share a fold. Folds get a
    similar number of boxes of each class, rarest classes first.
    -> (k lists of file names, near-identical pairs inside the pool, (pool photo, test photo) pairs that look alike)"""
    pool, test = sorted(split["train"] + split["val"]), split["test"]
    hashes = {f: dhash(Path(real_dir) / f) for f in pool + test}
    near = lambda a, b: int((hashes[a] != hashes[b]).sum()) <= near_bits
    copies = [(a, b) for i, a in enumerate(pool) for b in pool[i + 1:] if near(a, b)]
    leaks = [(a, t) for a in pool for t in test if near(a, t)]
    parent = {f: f for f in pool}  # union-find
    def find(f):
        while parent[f] != f:
            parent[f] = parent[parent[f]]
            f = parent[f]
        return f
    manual = [[f for f in g if f in parent] for g in manual_groups]
    for a, b in copies + [(g[0], f) for g in manual for f in g[1:]]:
        parent[find(a)] = find(b)
    groups = defaultdict(list)
    for f in pool:
        groups[find(f)].append(f)
    groups = list(groups.values())

    boxes = {i["file"]: Counter(b["class"] for b in i["boxes"]) for i in items}
    vecs = [np.array([sum(boxes[f][n] for f in g) for n in names]) for g in groups]
    total = np.maximum(sum(vecs), 1)
    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    rarity = lambda i: min(total[vecs[i] > 0], default=10**9)
    order.sort(key=lambda i: (rarity(i), -len(groups[i])))
    counts, folds = np.zeros((k, len(names))), [[] for _ in range(k)]
    cap = math.ceil(len(pool) / k) + 1  # keeps fold sizes close
    for i in order:
        open_folds = [j for j in range(k) if len(folds[j]) + len(groups[i]) <= cap] or range(k)
        j = min(open_folds, key=lambda j: ((counts[j] / total) @ vecs[i], len(folds[j])))
        folds[j] += groups[i]
        counts[j] += vecs[i]
    return folds, copies, leaks


# Training setups (PRD 3.9): which generation methods are added to the real training photos
SETUPS = {"S1": [], "S2": ["add_objects"], "S3": ["scene_edits"], "S4": ["add_objects", "scene_edits"]}


def labels_to_coco(syn_dir, names):
    """syn_dir/labels/*.txt (YOLO, what autolabel.py writes) + syn_dir/images/ -> syn_dir/annotations.json (COCO, pixels), so the
    repo keeps one file instead of one .txt per image. The class id stays the YOLO id. Run it once, then delete labels/."""
    syn = Path(syn_dir)
    images, annotations = [], []
    for label in sorted((syn / "labels").glob("*.txt")):
        found = list((syn / "images").glob(f"*/{label.stem}.png"))
        if len(found) != 1:
            raise ValueError(f"{label.name}: expected one images/<folder>/{label.stem}.png, found {len(found)}")
        path = found[0]
        with Image.open(path) as im:
            w, h = im.size
        images.append({"id": len(images), "file_name": path.relative_to(syn).as_posix(), "width": w, "height": h})
        for cid, (xc, yc, bw, bh) in read_yolo(label):
            box = [round(v, 6) for v in ((xc - bw / 2) * w, (yc - bh / 2) * h, bw * w, bh * h)]
            annotations.append({"id": len(annotations), "image_id": images[-1]["id"], "category_id": cid,
                                "bbox": box, "area": round(box[2] * box[3], 6), "iscrowd": 0})
    coco = {"images": images, "annotations": annotations, "categories": [{"id": i, "name": n} for i, n in enumerate(names)]}
    (syn / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")


def synthetic_labels(syn_dir):
    """syn_dir/annotations.json -> {image stem: YOLO label text}, the text autolabel.py wrote. {} when there is no file (S1)."""
    path = Path(syn_dir) / "annotations.json"
    if not path.exists():
        return {}
    coco = json.loads(path.read_text(encoding="utf-8"))
    lines = defaultdict(list)
    size = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        lines[a["image_id"]].append(to_yolo(a["category_id"], (x, y, x + w, y + h), *size[a["image_id"]]) + "\n")
    return {Path(im["file_name"]).stem: "".join(lines[im["id"]]) for im in coco["images"]}


def synthetic_file(synthetic_dir, image):
    """Where a metadata path ("synthetic/images/<id>.png") is inside the folder that holds the synthetic data."""
    return Path(synthetic_dir) / image.removeprefix("synthetic/")


def load_setup(root, name, split, confirm=None, synthetic_dir=None):
    """{root}/splits/<name>.json: the split of the real photos plus the synthetic images this setup trains on.
    Created once and then fixed, so a rerun repeats the same experiment. Every setup uses the same real parts as
    `split`, so their test scores can be compared. Only images that passed autolabel (autolabel.jsonl "ok") and
    were built from a train photo are used. S4 is as big as S2, so it creates S2 first if needed.
    The synthetic data is read from synthetic_dir (config synthetic_dir, in the repo), default root/synthetic.
    The code cannot tell whether the generation has finished, so before a new file with synthetic images is
    written, confirm(message) is called and must return True.
    -> {"train", "val", "test": file names, "synthetic": [{"image", "source", "md5", "label_md5"}]}"""
    if name not in SETUPS:
        raise ValueError(f"unknown setup {name!r}, choose one of {list(SETUPS)}")
    root = Path(root)
    path = root / "splits" / f"{name}.json"
    parts = ("train", "val", "test")
    syn = Path(synthetic_dir) if synthetic_dir else root / "synthetic"
    digest = lambda file: hashlib.md5(file.read_bytes()).hexdigest() if file.exists() else None
    picture = lambda image: synthetic_file(syn, image)
    texts = synthetic_labels(syn)  # the labels live in annotations.json, one entry per image
    label = lambda image: hashlib.md5(texts[Path(image).stem].encode()).hexdigest() if Path(image).stem in texts else None
    if path.exists():
        setup = json.loads(path.read_text(encoding="utf-8"))
        if any(setup[p] != split[p] for p in parts):
            raise ValueError(f"{path} was made with another split of the real photos. Delete it to build it again")
        changed = [s["image"] for s in setup["synthetic"]
                   if (digest(picture(s["image"])), label(s["image"])) != (s["md5"], s["label_md5"])]
        if changed:
            raise ValueError(f"{len(changed)} synthetic images or labels of {path} changed or are missing, e.g. {changed[:3]}. Delete it to build it again")
        return setup
    synthetic = []
    if SETUPS[name]:
        status = {e["image"]: e["status"] for e in read_jsonl(syn / "autolabel.jsonl")}
        records = [r for r in read_jsonl(syn / "metadata.jsonl") if r["method"] in SETUPS[name] and status.get(r["image"]) == "ok"]
        if len(SETUPS[name]) == 2:  # PRD 3.9: as many images as S2 has, half from each method
            total = len(load_setup(root, "S2", split, confirm, syn)["synthetic"])
            added, edited = ([r for r in records if r["method"] == m] for m in SETUPS[name])
            want = total // 2, total - total // 2
            if len(added) < want[0] or len(edited) < want[1]:
                raise ValueError(f"{name} needs {want[0]} add_objects and {want[1]} scene_edits images to be as big as S2 "
                                 f"({total}), found {len(added)} and {len(edited)}")
            records = random.Random(0).sample(added, want[0]) + random.Random(0).sample(edited, want[1])
        if not records:
            raise ValueError(f"{name}: no verified synthetic images in {syn}. It needs metadata.jsonl, autolabel.jsonl, "
                             "images/ and annotations.json from a generation run")
        split_of = {f: "train" for f in split["train"]}
        leaked = [r["image"] for r in records if source_part(r["source_real"], split_of) != "train"]
        if leaked:
            raise ValueError(f"{len(leaked)} synthetic images were built from a photo that is not in train, e.g. {leaked[:3]}. "
                             f"Delete {syn} and generate again")
        synthetic = [{"image": r["image"], "source": r["source_real"], "md5": digest(picture(r["image"])),
                      "label_md5": label(r["image"])} for r in records]
        incomplete = [s["image"] for s in synthetic if not (s["md5"] and s["label_md5"])]
        if incomplete:
            raise ValueError(f"{len(incomplete)} synthetic images have no image or label file, e.g. {incomplete[:3]}")
        classes = Counter(b["class"] for r in records for b in r.get("boxes", []) if b.get("origin") == "synthetic")
        message = f"{name} will be fixed on {len(synthetic)} synthetic images. Added objects per class: {dict(classes)}"
        if confirm and not confirm(message):
            raise ValueError(f"{name} was not created. Run again when the generation has finished")
    setup = {**{p: split[p] for p in parts}, "synthetic": synthetic}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(setup, indent=1), encoding="utf-8")
    return setup


def fold_synthetic(setup, train_files):
    """The synthetic images of a setup that one fold may train on: those built from its training photos (PRD 3.8)."""
    sources = {f"real/{f}" for f in train_files}
    return [s for s in setup["synthetic"] if s["source"] in sources]


def box_change(a, b, boxes):
    """Largest mean absolute pixel change (0..1) inside any of the boxes between two same-size images."""
    a, b = np.asarray(a.convert("RGB"), np.float32), np.asarray(b.convert("RGB"), np.float32)
    changes = [np.abs(a[int(y0):int(y1), int(x0):int(x1)] - b[int(y0):int(y1), int(x0):int(x1)]).mean() / 255
               for x0, y0, x1, y1 in boxes if y1 > y0 and x1 > x0]
    return float(max(changes, default=0.0))


# ---------- planning (deterministic: same seed, same job list; raising a count only appends jobs) ----------
def make_prompt(kind, prompts, rng, cls=None):
    """-> (prompt, the attribute values it was built from)."""
    shelter, light = rng.choice(prompts["shelter_types"]), rng.choice(prompts["lighting"])
    used = {"shelter_type": shelter, "lighting": light}
    tail = f"{light}, high resolution photo"
    if kind == "add_objects":
        used["variant"] = rng.choice(prompts["object_variants"][cls])
        return f"{used['variant']}, inside a {shelter}, {tail}", used
    if kind == "add_people":
        used["person"] = rng.choice(prompts["people"])
        return f"{used['person']}, standing inside a {shelter}, {tail}", used
    if kind == "add_furniture":
        used["furniture"] = rng.choice(prompts["furniture"])
        return f"{used['furniture']} inside a {shelter}, {tail}", used
    if kind == "room_size":
        rng.choice(prompts["clutter"])  # preserve the random sequence for subsequent job sources
        return f"seamless continuation of the existing walls, ceiling and floor, flat uninterrupted ceiling, continuous floor, matching perspective, {tail}", used
    used["room_style"] = rng.choice(prompts["room_style"])
    used["surfaces"] = style_surfaces(used["room_style"])
    surfaces = " and ".join(used["surfaces"])
    return f"existing room layout, refinish the {surfaces}: {used['room_style']}, {tail}", used


def style_surfaces(style):
    """Interpret material descriptions once for both the style prompt and its mask."""
    patterns = {"wall": r"\bwalls?\b", "floor": r"\bfloor(?:s|ing)?\b", "ceiling": r"\bceilings?\b"}
    return [name for name, pattern in patterns.items() if re.search(pattern, style, re.I)] or ["wall", "floor"]


def placed_object_prompt(name, surface, variants, rng):
    """Use an appearance compatible with the selected support and anchor it explicitly."""
    if name == "light_fixture":
        # only curated ceiling-light phrases are used: the free attribute list may hold wall sconces or lamps
        ceiling = [v for v in variants if re.search(r"\bceiling\b", v, re.I)
                   and not re.search(r"\b(?:wall|sconce|floor|table|desk|pendant|hanging)\b", v, re.I)]
        appearance = rng.choice(ceiling) if ceiling else \
            "rectangular flush-mounted ceiling light with a bright illuminated white diffuser and a thin visible metal frame"
        return appearance, f"{appearance}, realistic photo"
    if name in ("shelter_sign", "wrong_sign"):
        lettering = "SHELTER" if name == "shelter_sign" else "STORAGE ONLY"
        appearance = f"rectangular sign reading {lettering}"
        return appearance, f"{appearance}, mounted on the wall directly above the door frame, realistic photo"
    fallback = {
        "fire_extinguisher": "red fire extinguisher with a white label and black hose along the side",
        "fake_extinguisher": "plain red metal flask with a black screw cap",
        "vent_cover": "solid round steel plate with bolts around the rim",
        "vent_no_cover": "open circular air duct with dark interior",
        "shelter_sign": "rectangular sign reading SHELTER",
        "wrong_sign": "rectangular sign reading STORAGE ONLY",
        "drinking_water": "sealed transparent drinking water bottle",
        "gas_cylinder": "upright metal gas cylinder with a valve cap",
        "glass_item": "glass mirror" if surface == "wall" else "upright glass jar",
    }
    incompatible = {
        "wall": r"\b(?:doors?|floor|ceiling|overhead|crate|shelf|table|bench|standing)\b",
        "door": r"\b(?:wall|floor|ceiling|overhead|crate|shelf|table|bench)\b",
        "floor": r"\b(?:bench|shelf|crate|table|ceiling|overhead|wall.mounted|mirror|hanging|poster|picture)\b",
    }
    choices = []
    for phrase in variants:
        if not re.search(incompatible[surface], phrase, re.I):
            appearance = re.split(
                r"\b(?:(?:completely\s+)?(?:lacking|without|missing|devoid of|with no)|"
                r"(?:placed|resting|standing|sitting|stored)\s+(?:upright\s+)?(?:near|beside|against|on|inside))\b",
                phrase, maxsplit=1, flags=re.I,
            )[0].strip()
            if appearance:
                choices.append(appearance)
    appearance = rng.choice(choices) if choices else fallback[name]
    if name in ("fire_extinguisher", "fake_extinguisher"):
        mount = "standing upright on the floor" if surface == "floor" else "secured upright to a wall bracket"
        return appearance, f"one {appearance}, {mount}, full object visible, realistic photo"
    if name == "vent_no_cover":
        return appearance, f"{appearance}, cut into the wall, realistic photo"
    mount = f"standing on the {surface}" if surface == "floor" else f"flush mounted on the {surface}"
    return appearance, f"{appearance}, {mount}, realistic photo"


def make_scene_segmenter(cfg):
    """Classify structural surfaces, size references, and people in a fitted photo."""
    import torch
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    settings = cfg["generation"]
    model_name, size = settings["surface_model"], settings["image_size"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = SegformerForSemanticSegmentation.from_pretrained(model_name).to(device).eval()
    surfaces = {int(i): name.split(",")[0] for i, name in model.config.id2label.items()}

    def segment(image):
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model(**inputs)
            labels = processor.post_process_semantic_segmentation(output, target_sizes=[(size, size)])[0].cpu().numpy()
        result = np.zeros((size, size), np.uint8)
        for value, name in enumerate(("wall", "floor", "ceiling", "door", "chair", "person"), start=1):
            ids = [i for i, label in surfaces.items() if name == label]
            result[np.isin(labels, ids)] = value
        return result

    return segment


def make_depth_estimator(cfg):
    """Estimate indoor depth in the same pixel coordinates as the fitted photo."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    name = cfg["generation"]["depth_model"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForDepthEstimation.from_pretrained(name).to(device).eval()

    def estimate(image):
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.inference_mode():
            prediction = model(**inputs).predicted_depth[:, None]
            depth = torch.nn.functional.interpolate(prediction, size=image.size[::-1], mode="bilinear", align_corners=False)
        return depth[0, 0].cpu().numpy()

    return estimate


def cached_source_analysis(cfg, real_dir, analyze_image):
    from functools import lru_cache

    size = cfg["generation"]["image_size"]

    @lru_cache(maxsize=None)
    def segment(file):
        return analyze_image(load_photo(Path(real_dir) / file, size))

    return segment


ADULT_HEIGHT_M = 1.7
# Camera focal length as a share of image_size (assumed values): used when a photo has no door or chair to
# calibrate on, and the range that a calibration is clipped to.
DEFAULT_FOCAL = 1.0
FOCAL_RANGE = (0.75, 1.3)


def person_focal(surfaces, depth):
    """Focal length in pixels, from the apparent height and metric depth of the doors and chairs in the photo."""
    from scipy.ndimage import find_objects, label

    size = surfaces.shape[0]
    edge = max(1, size // 64)
    estimates = []
    for category, adult_ratio in ((4, 0.86), (5, 1.95)):
        components, _ = label(surfaces == category)
        for index, (ys, xs) in enumerate(find_objects(components), start=1):
            h, w = ys.stop - ys.start, xs.stop - xs.start
            if w < size * 0.035 or h < size * 0.06 or ys.start <= edge or ys.stop >= size - edge:
                continue  # too small, or cut by the frame
            distance = float(np.median(depth[ys, xs][components[ys, xs] == index]))
            if np.isfinite(distance) and distance > 0:
                estimates.append(round(h * adult_ratio) * distance / ADULT_HEIGHT_M)
    focal = float(np.median(estimates)) if estimates else DEFAULT_FOCAL * size
    return float(np.clip(focal, FOCAL_RANGE[0] * size, FOCAL_RANGE[1] * size))


def person_placements(surfaces, blocked, scaled=False, depth=None):
    """Find full-body rectangles with floor under both feet and clear space above.
    With scaled and a metric depth map, the height at every floor point follows its distance from the camera,
    and each placement is returned as (box, person height in pixels)."""
    size = surfaces.shape[0]
    clear = (surfaces >= 1) & (surfaces <= 3)
    for box in blocked:
        x0, y0, x1, y1 = grid_round(box, size)
        clear[y0:y1, x0:x1] = False
    floor = clear & (surfaces == 2)
    placements = []
    step = max(1, size // 64)
    if scaled and depth is not None:
        focal = person_focal(surfaces, depth)
        stride = min(16, 2 * step)
        for feet in range(step, size - step, stride):
            for x in range(step, size - step, stride):
                if not floor[feet, x] or not (np.isfinite(depth[feet, x]) and depth[feet, x] > 0):
                    continue
                height = round(focal * ADULT_HEIGHT_M / float(depth[feet, x]))
                if not size * 0.15 <= height <= size * 0.7:
                    continue
                width = round(height * 0.40)
                left, top = x - width // 2, feet - height
                right = left + width
                if top < 0 or left < step or right > size - step:
                    continue
                if clear[top:feet + step, left:right].all() and floor[feet - step:feet + step, left:right].all():
                    placements.append(([left, top, right, feet + step], height))
        return placements
    references = []
    if scaled:
        from scipy.ndimage import find_objects, label

        # Use the apparent height of a nearby door or chair at roughly the same depth.
        for category, adult_ratio in ((4, 0.86), (5, 1.95)):
            components, _ = label(surfaces == category)
            for ys, xs in find_objects(components):
                h, w = ys.stop - ys.start, xs.stop - xs.start
                height = round(h * adult_ratio)
                if w >= size * 0.035 and size * 0.24 <= height <= size * 0.68 and ys.stop < size - step:
                    references.append((ys.stop, (xs.start + xs.stop) // 2, height))
    else:
        references = [(None, None, round(size * ratio)) for ratio in (0.28, 0.34, 0.40)]
    for ref_feet, ref_x, expected_height in references:
        start = size // 2 if ref_feet is None else max(size // 2, ref_feet - 10 * step)
        stop = size - 2 * step if ref_feet is None else min(size - 2 * step, ref_feet + 10 * step)
        stride = min(16, 2 * step)  # Keep narrow valid positions at higher resolutions.
        for feet in range(start, stop, stride):
            for x in range(step, size - step, stride):
                if not floor[feet, x] or (ref_x is not None and abs(x - ref_x) > size * 0.30):
                    continue
                height = expected_height
                width = round(height * (0.40 if scaled else 0.48))
                left, top = x - width // 2, feet - height
                right = left + width
                if top < 0 or left < step or right > size - step:
                    continue
                if clear[top:feet + step, left:right].all() and floor[feet - step:feet + step, left:right].all():
                    box = [left, top, right, feet + step]
                    placements.append((box, height) if scaled else box)
    return placements


def mounting_edges(image):
    """Map visible edges, including cables and trim missed by semantic segmentation."""
    from scipy.ndimage import gaussian_filter, sobel

    gray = gaussian_filter(np.asarray(image.convert("L"), dtype=np.float32), 0.7)
    return np.hypot(sobel(gray, axis=0), sobel(gray, axis=1)) > 48


def object_placements(surfaces, depth, blocked, allowed, bounds, aspect, cls=None, edges=None):
    """Find unoccupied boxes on a support surface, scaled by depth at the anchor."""
    size = surfaces.shape[0]
    free = (surfaces >= 1) & (surfaces <= (2 if cls == "add_furniture" else 4))
    for box in blocked:
        x0, y0, x1, y1 = grid_round(box, size)
        free[y0:y1, x0:x1] = False
    lo, hi = bounds
    placements = []
    ranked = []
    step = max(4, size // 64)
    surface_ids = {"wall": 1, "floor": 2, "ceiling": 3, "door": 4}
    for name in allowed:
        support = free & (surfaces == surface_ids[name]) & np.isfinite(depth) & (depth > 0)
        if not support.any():
            continue
        reference = float(np.median(depth[support]))
        doors = None
        if cls in ("shelter_sign", "wrong_sign"):
            from scipy.ndimage import find_objects, label

            door_components, _ = label(surfaces == surface_ids["door"])
            doors = []
            for index, (ys, xs) in enumerate(find_objects(door_components), start=1):
                height, width = ys.stop - ys.start, xs.stop - xs.start
                filled = (door_components[ys, xs] == index).mean()
                if height >= size * 0.14 and 0.42 * height <= width <= height and filled >= 0.65:
                    doors.append((xs.start, ys.start, width, height))
        upper_wall = name == "wall" and cls in ("vent_cover", "vent_no_cover", "light_fixture")
        rank_mount = edges is not None and cls in ("vent_cover", "vent_no_cover", "light_fixture")
        if rank_mount:
            from scipy.ndimage import distance_transform_edt

            clearance = distance_transform_edt(np.pad(support, 1))[1:-1, 1:-1]
        wall_spans = {}
        ceiling_bottom = {}
        if upper_wall:
            for x in range(0, size, step):
                wall = np.flatnonzero(surfaces[:, x] == surface_ids["wall"])
                if wall.size:
                    wall_spans[x] = (int(wall[0]), int(wall[-1]))
                if cls == "vent_no_cover":
                    ceiling = np.flatnonzero(surfaces[:, x] == surface_ids["ceiling"])
                    if ceiling.size >= step:
                        ceiling_bottom[x] = int(ceiling[-1])
        for y, x in zip(*np.nonzero(support[::step, ::step])):
            y, x = int(y) * step, int(x) * step
            long_side = round(np.clip(math.sqrt(lo * hi) * reference / depth[y, x], lo, hi))
            if doors is not None:
                door = min((door for door in doors
                            if abs(x - (door[0] + door[2] / 2)) <= 0.16 * door[2] and y < door[1]),
                           key=lambda door: door[1] - y, default=None)
                if door is None:
                    continue
                dx, dy, dw, dh = door
                long_side = min(long_side, round(dw * 0.68))
                if long_side < lo:
                    continue
            if upper_wall:
                first, last = wall_spans[x]
                if last - first < 2 * step or not 0.16 <= (y - first) / (last - first) <= 0.48:
                    continue
            w, h = (round(long_side * aspect), long_side) if aspect < 1 else (long_side, round(long_side / aspect))
            left = x - w // 2
            top = y - h if name == "floor" else y - h // 2
            right, bottom = left + w, top + h
            if not (0 <= left < right <= size and 0 <= top < bottom <= size):
                continue
            if doors is not None and not 3.5 * step <= dy - bottom <= min(8 * step, 0.45 * dh):
                continue
            if cls == "vent_no_cover":
                ceiling_y = ceiling_bottom.get(x)
                if ceiling_y is None or not step <= top - ceiling_y <= size * 0.18:
                    continue
            if not free[top:bottom, left:right].all():
                continue
            if name == "floor":
                if not support[y:min(y + 2, size), left:right].all():
                    continue
                if cls == "add_furniture" and not support[y - step:min(y + step, size), left:right].all():
                    continue
                if cls == "add_furniture" and not support[top:bottom, left:right].all():
                    continue
            else:
                margin = step if upper_wall or cls == "light_fixture" else 0
                if min(top, left, size - bottom, size - right) < margin:
                    continue
                if not support[top - margin:bottom + margin, left - margin:right + margin].all():
                    continue
                if upper_wall:
                    plane = depth[top - margin:bottom + margin, left - margin:right + margin]
                    near, far = np.percentile(plane, (5, 95))
                    if far > near * 1.18:
                        continue
            placement = ([left, top, right, bottom], name, round(float(depth[y, x]), 2))
            if not rank_mount:
                placements.append(placement)
                continue
            border = min(top, left, size - bottom, size - right)
            halo = max(step, round(size * (0.02 if name == "ceiling" else 0.035)))
            if border < round(size * (0.05 if name == "ceiling" else 0.075)):
                continue
            gap = clearance[top:bottom, left:right].min()
            if gap < halo:
                continue
            inside_edges = edges[top:bottom, left:right].mean()
            nearby_edges = edges[top - halo:bottom + halo, left - halo:right + halo].mean()
            # Reward clearance up to one object width, then prefer low-contrast wall or ceiling patches.
            score = min(float(gap) / min(w, h), 1.0) - 8 * inside_edges - 4 * nearby_edges
            ranked.append((score, placement))
    if ranked:
        ranked.sort(key=lambda candidate: candidate[0], reverse=True)
        placements.extend(placement for _, placement in ranked[:max(1, len(ranked) // 10)])
    return placements


def plan_jobs(cfg, rows, prompts, items, split, segment=None, estimate_depth=None, edges=None):
    """Jobs for method add_objects (images_per_class per class) and scene_edits (images_per_edit_type per edit type),
    interleaved so every class and edit type grows together. Counts are multiplied by `overshoot` because the filter
    drops some images. Backgrounds come from the train part of the real split only (PRD 3.5, 10)."""
    g, seed, size = cfg["generation"], cfg["seed"], cfg["generation"]["image_size"]
    train_files = set(split["train"])
    train = [i for i in items if i["file"] in train_files]
    if not train:
        raise ValueError("no labeled real photos in the train split: collect and annotate real photos first")
    groups = []
    placements = {}
    object_sites = {}

    def group(gid, method, edit, count, build, sources=train):
        rng, jobs = random.Random(f"{seed}/{gid}"), []
        person_sources = []
        for k in range(math.ceil(count * g["overshoot"])):
            if segment is not None and edit == "add_people":
                if not person_sources:
                    person_sources = rng.sample(sources, len(sources))
                room = person_sources.pop()
            for _ in range(20):  # a photo with no free spot for the region is skipped
                src = room if segment is not None and edit == "add_people" else rng.choice(sources)
                job = build(rng, src, k)
                if job:
                    break
            else:
                # Mounting sites can be rare. Search the rest of the training split before failing.
                if (method == "add_objects" or edit == "add_furniture") and segment is not None and estimate_depth is not None:
                    for src in rng.sample(sources, len(sources)):
                        job = build(rng, src, k)
                        if job:
                            break
                if not job:
                    raise ValueError(f"{gid}: no suitable placement found in the candidate training photos")
            job.update(id=f"{gid}_{k:04d}", method=method, edit_type=edit, source=src["file"], source_boxes=src["boxes"], pad=src["pad"],
                       strength=g.get("edit_strength", {}).get(edit, 1.0))
            job["seed"] = seed + zlib.crc32(job["id"].encode())
            if job.get("cls") == "vent_cover" and g.get("render_vent_cover"):
                color = random.Random(job["seed"]).choice(list(VENT_PAINT))
                style = job["attributes"]["vent_style"]
                variant = {"plate": f"solid round {color} steel cover with perimeter bolts",
                           "single": f"single exhaust fan with visible blades in a {color} casing",
                           "twin": f"two exhaust fans with visible blades in one {color} housing"}[style]
                job["attributes"].update(variant=variant, vent_paint=color)
                job.update(prompt=f"{variant} on the wall", negative="", model="bolted-cover-v1" if style == "plate" else "vent-fan-v1")
            if job.get("cls") == "vent_no_cover" and g.get("render_open_vent"):
                style = ("flange", "round", "side", "round", "rect")[k % 5]
                variant = {"round": "open round duct with a recessed concrete lip",
                           "flange": "dark open duct with a pale bolted rim",
                           "side": "open circular duct viewed obliquely",
                           "rect": "open rectangular duct with a recessed lip"}[style]
                job["attributes"].update(variant=variant, open_vent=style)
                job.update(prompt=f"{variant} on the wall", negative="", model="open-duct-v1")
            jobs.append(job)
        groups.append(jobs)

    for row in rows:
        name = row["name"]
        if name in g.get("exclude_classes", []):
            continue

        def build_a(rng, src, index, row=row, name=name):
            lo, hi = (scaled_px(v, size) for v in size_range(row))
            long_side, aspect = rng.randint(lo, hi), g["aspect"].get(name, 1.0)
            style = None
            if name == "vent_cover" and g.get("render_vent_cover"):
                styles = g.get("vent_styles", ["plate"])
                style = styles[index % len(styles)]
                if style == "twin":
                    aspect = 1.65
                    lo = max(lo, scaled_px(56, size))
                    long_side = max(lo, long_side)
            if name == "vent_no_cover" and g.get("render_open_vent"):
                aspect = (1, 1, .77, 1, 1.85)[index % 5]
            w, h = (round(long_side * aspect), long_side) if aspect < 1 else (long_side, round(long_side / aspect))
            blocked = [b["xyxy"] for b in src["boxes"]] + src["pad"]
            surface = None
            if segment is not None and estimate_depth is not None:
                key = (name, src["file"], aspect, lo)
                if key not in object_sites:
                    object_sites[key] = object_placements(
                        segment(src["file"]), estimate_depth(src["file"]), blocked,
                        g["object_surfaces"][name], (lo, hi), aspect, name,
                        edges(src["file"]) if edges is not None and name in ("vent_cover", "vent_no_cover", "light_fixture") else None)
                if not object_sites[key]:
                    return None
                box, surface, distance = rng.choice(object_sites[key])
            else:
                box = place(rng, size, w, h, blocked)
            if not box:
                return None
            prompt, used = make_prompt("add_objects", prompts, rng, name)
            if surface:
                used.update(surface=surface, depth_m=distance)
                used["variant"], prompt = placed_object_prompt(name, surface, prompts["object_variants"][name], rng)
                if name in ("shelter_sign", "wrong_sign"):
                    used["sign_text"] = "SHELTER" if name == "shelter_sign" else "STORAGE ONLY"
            if style:
                used["vent_style"] = style
            base_negative = g["negative_prompt"]
            if name in ("shelter_sign", "wrong_sign"):
                base_negative = ", ".join(term.strip() for term in base_negative.split(",") if term.strip().lower() != "text")
            neg = ", ".join(s for s in (base_negative, g.get("class_negative", {}).get(name)) if s)
            return {"cls": name, "paint_boxes": [box], "prompt": prompt, "attributes": used, "negative": neg}

        group(name, "add_objects", None, g["images_per_class"], build_a)

    for edit in g["scene_edits"]:
        sources = train
        if segment is not None and edit == "add_people":
            for src in train:
                placements[src["file"]] = person_placements(
                    segment(src["file"]), [b["xyxy"] for b in src["boxes"]] + src["pad"], scaled=True,
                    depth=estimate_depth(src["file"]) if estimate_depth is not None else None)
            sources = [src for src in train if placements[src["file"]]]
            if not sources:
                raise ValueError("add_people: no training photo has floor space with a usable size reference")

        def build_b(rng, src, index, edit=edit):
            job = {"paint_boxes": []}
            if segment is not None and edit == "add_people":
                placement, expected_height = rng.choice(placements[src["file"]])
                job["paint_boxes"] = [placement]
            elif segment is not None and estimate_depth is not None and edit == "add_furniture":
                key = (edit, src["file"])
                if key not in object_sites:
                    blocked = [b["xyxy"] for b in src["boxes"]] + src["pad"]
                    object_sites[key] = object_placements(
                        segment(src["file"]), estimate_depth(src["file"]), blocked, ["floor"],
                        (round(size * 0.18), round(size * 0.34)), 1.65, edit)
                if not object_sites[key]:
                    return None
                placement, _, distance = rng.choice(object_sites[key])
                job["paint_boxes"] = [placement]
                job["attributes"] = {"depth_m": distance, "placement": placement}
            elif edit in REGIONS:
                (w0, w1), (h0, h1), (n0, n1) = REGIONS[edit]
                w0, w1, h0, h1 = (scaled_px(v, size) for v in (w0, w1, h0, h1))
                avoid = [b["xyxy"] for b in src["boxes"]] + src["pad"]
                for _ in range(rng.randint(n0, n1)):
                    box = place(rng, size, rng.randint(w0, w1), rng.randint(h0, h1), avoid, y_min=size // 2)
                    if box:
                        job["paint_boxes"].append(box)
                        avoid.append(box)
                if not job["paint_boxes"]:
                    return None
            if edit == "room_size":
                job["factor"] = rng.choice(g["room_scale_factors"])
            prompt, used = make_prompt(edit, prompts, rng)
            job["prompt"] = prompt
            job["attributes"] = used | job.get("attributes", {})
            if "depth_m" in job["attributes"]:
                furniture, description = rng.choice((
                    ("bench", "wooden bench with a solid brown seat and four visible legs"),
                    ("table", "small wooden table with a rectangular top and four visible legs"),
                ))
                job["prompt"] = f"one {description}, full piece of furniture in view on the floor, realistic photo"
                job["attributes"].update(furniture=furniture, surface="floor")
            if segment is not None and edit == "add_people":
                job["prompt"] = rng.choice(g["standing_person_prompts"])
                job["floor_mask"] = segment(src["file"]) == 2
                job["attributes"] = {"person": job["prompt"], "placement": placement,
                                     "expected_person_height": expected_height}
            if segment is not None and edit == "room_style":
                surface_ids = {"wall": 1, "floor": 2, "ceiling": 3}
                allowed = np.isin(segment(src["file"]), [surface_ids[name] for name in job["attributes"]["surfaces"]])
                job["surface_mask"] = Image.fromarray(allowed).convert("L").filter(ImageFilter.MinFilter(2 * scaled_px(4, size) + 1))
                if not job["surface_mask"].getbbox():
                    return None
            edit_negative = g.get("scene_edit_negative", {}).get(edit)
            if segment is not None and edit == "add_people":
                job["negative"] = ", ".join(filter(None, (g["negative_prompt"], edit_negative)))
            else:
                base_negative = g["negative_prompt"]
                if edit == "room_size":
                    base_negative = ", ".join(base_negative.split(", ")[:3])
                job["negative"] = ", ".join(filter(None, (edit_negative, g["scene_negative"], base_negative)))
            return job

        group(edit, "scene_edits", edit, g["images_per_edit_type"], build_b, sources)
    return [j for batch in zip_longest(*groups) for j in batch if j]


def long_prompts(jobs, tokenizer, limit=77):
    """Ids of jobs whose prompt is cut by the CLIP token limit (PRD course guidance: 77 tokens)."""
    return [j["id"] for j in jobs if len(tokenizer(j["prompt"]).input_ids) > limit]


# ---------- one image ----------
def composite_person(canvas, raw, region, floor, segment_image):
    """Paste the largest person silhouette and darken a small patch of the original floor at the feet."""
    from scipy.ndimage import label

    components, count = label((segment_image(raw) == 6) & region)
    if not count:
        return canvas, False
    areas = np.bincount(components.ravel())
    silhouette = components == (1 + areas[1:].argmax())
    ys, xs = np.nonzero(silhouette)
    height = int(ys.max() - ys.min() + 1)
    feet = xs[ys >= ys.max() - max(2, height // 20)]
    radius = max(5, int((feet.max() - feet.min()) / 2) + height // 22)
    x, y = int(np.median(feet)), int(ys.max())
    shadow = Image.new("L", canvas.size)
    depth = max(2, height // 26)
    ImageDraw.Draw(shadow).ellipse((x - radius, y - depth, x + radius, y + depth), fill=80)
    shadow = np.asarray(shadow.filter(ImageFilter.GaussianBlur(max(1, depth / 2))))
    shadow = Image.fromarray(np.where(floor & region, shadow, 0).astype(np.uint8))
    shaded = Image.composite(Image.new("RGB", canvas.size), canvas, shadow)
    alpha = Image.fromarray(silhouette).convert("L").filter(ImageFilter.GaussianBlur(scaled_px(1, canvas.width)))
    alpha = Image.fromarray(np.where(region, np.asarray(alpha), 0).astype(np.uint8))
    return Image.composite(raw, shaded, alpha), True


def paint_inputs(job, src_img, cfg):
    """Edit one image. paint(canvas, mask, job) -> PIL image of the same size (the Stable Diffusion call).
    -> (final image, metadata record). Pixels outside the mask, protected boxes included, are copied back from the
    canvas, so a box can only 'change' inside the raw model output; that is what the filter measures."""
    g, size = cfg["generation"], cfg["generation"]["image_size"]
    src_boxes = job["source_boxes"]
    feather = scaled_px(g["feather"], size)
    if job["edit_type"] == "room_size":
        canvas, mask, scale, off = shrink_canvas(src_img, job["factor"], size, job["pad"])
        bounds = mask.point(lambda value: 255 - value).getbbox()
        keep =[{"class": b["class"], "xyxy": [round(v * scale + off, 1) for v in b["xyxy"]]} for b in src_boxes]
        # Give the model room to match colors and textures across the original image edge.
        if feather:
            feather = max(feather, scaled_px(12, size))
            overlap = np.asarray(mask.filter(ImageFilter.MaxFilter(2 * scaled_px(16, size) + 1))).copy()
            for box in keep:
                x0, y0, x1, y1 = grid_round(box["xyxy"], size)
                overlap[y0:y1, x0:x1] = 0
            mask = Image.fromarray(overlap)
        if bounds:
            # Widen the view at its existing top and bottom. Keep letterbox padding outside the scene.
            _, upper, _, lower = bounds
            bands = [(0, 0, size, upper), (0, lower, size, size)]
            for band in bands:
                canvas.paste(PAD_GRAY, band)
                mask.paste(0, band)
    else:
        canvas, keep = src_img, src_boxes
        if job["edit_type"] == "room_style":  # everything except the boxes (with a margin on the 8 px grid) and the gray border
            surface_mask = job.get("surface_mask")
            mask = np.array(surface_mask) if surface_mask is not None else np.full((size, size), 255, np.uint8)
            for x0, y0, x1, y1 in [grid_round(b["xyxy"], size) for b in src_boxes] + job["pad"]:
                mask[int(y0):int(y1), int(x0):int(x1)] = 0
            mask = Image.fromarray(mask)
        else:
            mask = rects_mask(size, job["paint_boxes"])
    return canvas, mask, keep, feather


def scene_rows(canvas):
    """-> (top, bottom) of the rows that are not flat letterbox gray, rounded inwards to the 8 px grid of the model."""
    rows = np.where(np.any(np.asarray(canvas) != np.array(PAD_GRAY), axis=(1, 2)))[0]
    if not rows.size:
        return 0, canvas.height
    return (int(rows[0]) + 7) // 8 * 8, (int(rows[-1]) + 1) // 8 * 8


def render_open_vent(canvas, box, style, seed):
    """Recessed empty bore, with an optional metal flange. No texture across the opening."""
    rng = random.Random(seed)
    patch = canvas.crop(box)
    wall = np.asarray(patch, dtype=float)
    h, w = wall.shape[:2]
    y, x = np.mgrid[:h, :w]
    x, y = ((x + .5) / w - .5) * 2, ((y + .5) / h - .5) * 2
    if style == "rect":
        radius = np.maximum(abs(x), abs(y))
    else:
        radius = np.hypot(x, y)
    light = np.clip(wall.mean() / 170, .35, 1.18)
    noise = np.random.default_rng(seed).normal(0, 2.5, (h, w))
    pixels = wall.copy()
    flange = style == "flange"
    if flange:
        pixels[np.hypot(x - .04, y - .05) < .94] *= .48
        metal = np.array([198, 200, 187]) * light
        disk = radius < .93
        pixels[disk] = metal * (1 - .10*y[disk, None] - .06*x[disk, None])
        for angle in np.arange(8) * math.tau / 8:
            bolt = np.hypot(x - .81*math.cos(angle), y - .81*math.sin(angle))
            pixels[bolt < .058] = metal * 1.12
            pixels[bolt < .044] = metal * .22
    rim = .68 if flange else rng.uniform(.85, .95)
    inside = radius < rim
    # The near edge is in shadow. The opposite inside wall catches light.
    tint = np.array(rng.choice([(22, 20, 19), (15, 18, 24), (34, 28, 23)]))
    depth = np.clip((radius / rim - .72) / .28, 0, 1)
    bevel = depth**2 * np.clip(.38 + .55*y + rng.choice([-.4, .4])*x, 0, 1)
    bore = tint * light + (8*y + 4*x + 94*light*bevel)[..., None]
    pixels[inside] = bore[inside]
    pixels[radius < .95] += noise[radius < .95, None]
    tile = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    result = canvas.copy()
    result.paste(tile.filter(ImageFilter.GaussianBlur(max(.6, min(w, h)*.012))), box)
    return result


def render_vent_fan(canvas, box, attrs, seed):
    """One housing and one annotation, even for a paired exhaust unit."""
    rng = random.Random(seed)
    left, top, right, bottom = map(int, box)
    patch = canvas.crop((left, top, right, bottom))
    w, h = patch.width * 5, patch.height * 5
    tile = patch.resize((w, h))
    draw = ImageDraw.Draw(tile)
    exposure = np.clip((np.asarray(patch).mean() + 55) / 210, .45, 1.15)
    paint = np.array(VENT_PAINT[attrs["vent_paint"]])
    ivory = np.array(rng.choice([(218, 211, 184), (191, 193, 185), (166, 165, 148)]))

    def tone(rgb, gain=1):
        return tuple(np.clip(rgb * exposure * gain, 0, 255).astype(int))

    stroke = max(1, scaled_px(3, canvas.width))
    count = 2 if attrs["vent_style"] == "twin" else 1
    radius = min(.445*h, .46*w/count)
    blades = rng.choice((5, 6, 8, 8))
    draw.rectangle((.05*w, .07*h, .99*w, .99*h), fill=tone(paint, .31))
    draw.rectangle((.02*w, .02*h, .96*w, .94*h), fill=tone(paint, .83), outline=tone(paint, .53), width=stroke)
    for x in (.06*w, .92*w):
        for y in (.07*h, .89*h):
            draw.ellipse((x-stroke, y-stroke, x+stroke, y+stroke), fill=tone(paint, .3))
    for i in range(count):
        cx, cy = w*(.49 + (i - (count-1)/2)*.46), h*.47

        def circle(r, color):
            d = r * radius
            draw.ellipse((cx-d, cy-d, cx+d, cy+d), fill=color)

        circle(1, tone(ivory, .43))
        circle(.97, tone(ivory))
        circle(.89, tone(ivory, .57))
        circle(.84, tone(ivory, .15))
        for r in (.46, .58, .70, .79):
            d = r * radius
            draw.ellipse((cx-d, cy-d, cx+d, cy+d), outline=tone(ivory, .32), width=max(1, scaled_px(2, canvas.width)))
        phase = rng.random() * math.tau
        for k in range(blades):
            angle = phase + math.tau*k/blades
            points = [(cx + radius*r*math.cos(angle+a), cy + radius*r*math.sin(angle+a))
                      for r, a in ((.15, -.28), (.76, -.04), (.82, .22), (.65, .30), (.15, .18))]
            draw.polygon(points, fill=tone(ivory, rng.uniform(.6, .9)))
            draw.line(points[:2], fill=tone(ivory, 1.13), width=stroke)
        circle(.31, tone(ivory, .5))
        circle(.27, tone(ivory, 1.08))
        circle(.115, tone(ivory, .2))
    result = canvas.copy()
    result.paste(tile.resize(patch.size, Image.Resampling.LANCZOS), (left, top))
    return result


def render_vent_cover(canvas, box, color, seed):
    """Draw a solid plate at 4x resolution, matching the local exposure and wall texture."""
    rng = random.Random(seed)
    left, top, right, bottom = map(int, box)
    patch = canvas.crop((left, top, right, bottom))
    w, h = patch.width * 4, patch.height * 4
    wall = np.asarray(patch.resize((w, h)), dtype=float)
    light = wall.mean(axis=2)
    exposure = np.clip((light.mean() + 48) / 215, .38, 1.16)
    base = np.array(VENT_PAINT[color]) * exposure
    y, x = np.mgrid[:h, :w]
    x = (x / w - .48) / rng.uniform(.38, .45)
    y = (y / h - .47) / .448
    radius = np.hypot(x, y)
    shade = .98 - .07*x - .10*y + .12*(light - light.mean())/160
    shade += np.random.default_rng(seed).normal(0, .055, shade.shape)
    # Contact shadow, visible thickness and a narrow beveled lip.
    shadow = np.clip((1.18 - np.hypot(x - .105, y - .11)) / .24, 0, 1)
    pixels = wall * (1 - .58*shadow[..., None])
    pixels[np.hypot(x - .045, y - .045) < 1] = base * .48
    shade[radius > .97] *= .68
    shade[(radius > .93) & (radius <= .97)] += .14
    face = radius <= 1
    pixels[face] = shade[face, None] * base
    phase = rng.uniform(0, math.pi)
    count = rng.choice((6, 8, 8, 10))
    for i in range(count):
        angle = phase + i * math.tau / count
        dx, dy = x - .86*math.cos(angle), y - .86*math.sin(angle)
        pixels[np.hypot(dx - .021, dy - .025) < .077] = base * .32
        bolt = np.hypot(dx, dy) < .061
        pixels[bolt] = base * (.82 - 5*dx[bolt] - 6*dy[bolt])[:, None]
    tile = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    result = canvas.copy()
    result.paste(tile.resize(patch.size, Image.Resampling.LANCZOS), (left, top))
    return result


def render_sign(canvas, box, text):
    """Paint exact lettering into the planned sign rather than sampling glyphs."""
    left, top, right, bottom = map(int, box)
    width, height = (right - left) * 3, (bottom - top) * 3
    sign = Image.new("RGB", (width, height), "#216244" if text == "SHELTER" else "#27364e")
    draw = ImageDraw.Draw(sign)
    border = max(1, height // 14)
    draw.rectangle((border, border, width - border - 1, height - border - 1), outline="#e6e5db", width=border)
    font_size = max(1, round(height * 0.62))
    font = ImageFont.load_default(size=font_size)
    while font_size > 1 and font.getlength(text) > width - 6 * border:
        font_size -= 1
        font = ImageFont.load_default(size=font_size)
    draw.text((width / 2, height / 2), text, fill="#f5f3e8", font=font, anchor="mm")
    result = canvas.copy()
    result.paste(sign.resize((right - left, bottom - top), Image.Resampling.LANCZOS), (left, top))
    return result


def render(job, src_img, paint, cfg, segment_image=None):
    """Paint one job and return its composite and verification metadata."""
    g = cfg["generation"]
    canvas, mask, keep, feather = paint_inputs(job, src_img, cfg)
    sign_text = job["attributes"].get("sign_text")
    if "open_vent" in job["attributes"]:
        raw = render_open_vent(canvas, job["paint_boxes"][0], job["attributes"]["open_vent"], job["seed"])
    elif job["attributes"].get("vent_style") in ("single", "twin"):
        raw = render_vent_fan(canvas, job["paint_boxes"][0], job["attributes"], job["seed"])
    elif "vent_paint" in job["attributes"]:
        raw = render_vent_cover(canvas, job["paint_boxes"][0], job["attributes"]["vent_paint"], job["seed"])
    elif sign_text:
        raw = render_sign(canvas, job["paint_boxes"][0], sign_text)
    else:
        raw = paint(canvas, mask, job).convert("RGB")
    protected = [b["xyxy"] for b in keep]
    changed = box_change(canvas, raw, protected)
    inside = np.asarray(mask) > 0
    paint_change = float(np.abs(np.asarray(raw, np.float32) - np.asarray(canvas, np.float32))[inside].mean() / 255)
    reasons = []
    if changed > g["box_change_threshold"]:
        reasons.append(f"pixels inside a protected box changed by {changed:.2f}")
    if np.asarray(raw)[inside].max() < 3:  # black painted area (safety checker); the rest is the real photo
        reasons.append("image is blank (safety checker or failed generation)")
    elif paint_change < g["min_paint_change"]:
        reasons.append(f"painted area barely changed ({paint_change:.3f})")
    if "floor_mask" in job:
        if segment_image is None:
            raise ValueError("Person compositing requires a scene segmenter")
        final, found = composite_person(canvas, raw, inside, job["floor_mask"], segment_image)
        if not found:
            reasons.append("no person silhouette detected in the placement mask")
    else:
        alpha = mask.filter(ImageFilter.GaussianBlur(feather)) if feather else mask
        if job.get("surface_mask") is not None:
            alpha = Image.fromarray(np.minimum(np.asarray(alpha), np.asarray(mask)))
        final = Image.composite(raw, canvas, alpha)
    new = [{"class": job["cls"], "xyxy": b, "origin": "synthetic"} for b in job["paint_boxes"]] if job["method"] == "add_objects" else []
    boxes = [{**b, "origin": "source"} for b in keep] + new
    stem = f"{Path(job['source']).stem}_{zlib.crc32(job['source'].encode()):08x}"  # the hash keeps a/b.jpg and a_b.jpg apart
    folder = "add_objects" if job["method"] == "add_objects" else "room_changes"
    rec = {"id": job["id"], "image": f"synthetic/images/{folder}/{job['id']}.png", "method": job["method"], "edit_type": job["edit_type"],
           "source": f"synthetic/source_{g['image_size']}/{stem}.png", "source_real": f"real/{job['source']}", "boxes": boxes,
           "prompt": job["prompt"], "negative_prompt": job["negative"], "attributes": job["attributes"], "seed": job["seed"],
           "model": job.get("model", g["model"]),
           "placement": "procedural" if "vent_paint" in job["attributes"] or "open_vent" in job["attributes"] else (g["placement"] if job["method"] == "add_objects" else "inpaint"),
           "strength": job["strength"], "factor": job.get("factor"),
           "filter": {"passed": not reasons, "reasons": reasons, "box_change": round(changed, 4), "paint_change": round(paint_change, 4)}}
    # feathered edge against a visible seam; the boxes are then copied back exactly, the feather cannot reach them
    for x0, y0, x1, y1 in protected:
        box = (math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1))
        final.paste(canvas.crop(box), box[:2])
    return final, rec


def read_jsonl(path):
    """Records of a jsonl file. A last line cut by a disconnect is removed from the file; any other bad line is an error."""
    path = Path(path)
    if not path.exists():
        return []
    lines, recs = path.read_text().splitlines(keepends=True), []
    for i, line in enumerate(lines):
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            if i < len(lines) - 1:
                raise ValueError(f"{path}: line {i + 1} is corrupt, not only cut off at the end")
            lines = lines[:-1]
    fixed = "".join(l if l.endswith("\n") else l + "\n" for l in lines)  # the next record starts on its own line
    if fixed != path.read_text():
        path.write_text(fixed)
    return recs


def run(cfg, root, jobs, paint, limit=None, log=print, real_dir=None, segment_image=None):
    """Generate every job that has no record yet in metadata.jsonl or rejected.jsonl (resume after a disconnect).
    Image first, record second: a crash in between only repeats that one image. A job id that already has a record
    made with another seed, prompt or model (config or attributes changed since) is an error, not a silent skip.
    So is a record built from another source photo, or from a photo that is no longer in train (split.json changed):
    keeping it would leak a val or test photo into training.
    The real photos are read from real_dir (config real_dir, in the repo), default root/real.
    -> number of new images."""
    root, g = Path(root), cfg["generation"]
    real = Path(real_dir) if real_dir else root / "real"
    syn = root / "synthetic"
    source_dir = f"source_{g['image_size']}"
    done = {r["id"]: r for name in ("metadata", "rejected") for r in read_jsonl(syn / f"{name}.jsonl")}
    if any(Path(r["source"]).parent.name != source_dir for r in done.values()):
        raise RuntimeError("Saved generation resolution differs from image_size. Use a fresh output root.")
    (syn / source_dir).mkdir(parents=True, exist_ok=True)
    split_file = real / "split.json"
    if split_file.exists():
        split_of = {f: part for part, files in json.loads(split_file.read_text()).items() for f in files}
        leaked = sorted(i for i, r in done.items() if source_part(r.get("source_real"), split_of) != "train")
        if leaked:
            raise RuntimeError(f"{len(leaked)} saved images were built from a photo that is not in train, for example "
                               f"{leaked[:3]}. Use a new drive_root, or delete the synthetic/ folder")
    made = 0
    for job in jobs:
        old = done.get(job["id"])
        if old:
            if (old["seed"], old["prompt"], old["model"]) != (job["seed"], job["prompt"], job.get("model", g["model"])):
                raise RuntimeError(f"{job['id']} already exists with another seed, prompt or model. Use a new drive_root, or "
                                   "delete the synthetic/ folder, before changing the seed, the attributes or the model")
            if old.get("source_real") != f"real/{job['source']}":
                raise RuntimeError(f"{job['id']} already exists, built from another source photo. Use a new drive_root, or "
                                   "delete the synthetic/ folder")
            continue
        if limit is not None and made >= limit:
            break
        img = load_photo(real / job["source"], g["image_size"])
        final, rec = render(job, img, paint, cfg, segment_image)
        copy = root / rec["source"]
        if not copy.exists():
            img.save(copy)
        (root / rec["image"]).parent.mkdir(parents=True, exist_ok=True)
        final.save(root / rec["image"])
        with open(syn / ("metadata.jsonl" if rec["filter"]["passed"] else "rejected.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        made += 1
        if made % 25 == 0:
            log(f"{made} new images, last: {job['id']}")
    return made


def coverage(root, rows):
    """Passed images per generated class and per edit type, and which classes are under images_per_class (PRD 3.7)."""
    syn = Path(root) / "synthetic"
    recs = read_jsonl(syn / "metadata.jsonl")
    per_class = Counter(b["class"] for r in recs for b in r["boxes"] if b["origin"] == "synthetic")
    per_edit = Counter(r["edit_type"] for r in recs if r["method"] == "scene_edits")
    rejected = Counter(re.sub(r"[\d.]+", "#", x) for r in read_jsonl(syn / "rejected.jsonl") for x in r["filter"]["reasons"])
    return {"per_class": {r["name"]: per_class[r["name"]] for r in rows}, "per_edit_type": dict(per_edit), "rejected_reasons": dict(rejected)}


# ---------- Stable Diffusion (GPU) ----------
def make_painter(cfg):
    """-> paint(canvas, mask, job). add_objects uses generation.placement: inpaint (SD inpainting with the box as mask),
    controlnet (ControlNet inpaint) or gligen (GLIGEN grounded box); scene_edits always use plain SD inpainting
    because they need a free-form mask. Pipelines load on first use. Not run in CI: needs a GPU and Hugging Face."""
    import torch
    from diffusers import AutoPipelineForInpainting, ControlNetModel, StableDiffusionControlNetInpaintPipeline, StableDiffusionGLIGENPipeline

    g, size = cfg["generation"], cfg["generation"]["image_size"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipes = {}

    def pipe(kind):
        if kind not in pipes:
            if kind == "inpaint":
                p = AutoPipelineForInpainting.from_pretrained(g["model"], torch_dtype=dtype, variant="fp16" if device == "cuda" else None)
            elif kind == "controlnet":
                net = ControlNetModel.from_pretrained(g["controlnet"], torch_dtype=dtype)
                p = StableDiffusionControlNetInpaintPipeline.from_pretrained(g["controlnet_base"], controlnet=net, torch_dtype=dtype)
            else:
                p = StableDiffusionGLIGENPipeline.from_pretrained(g["gligen"], torch_dtype=dtype)
            pipes[kind] = p.to(device)
        return pipes[kind]

    def paint(canvas, mask, job):
        kind = g["placement"] if job["method"] == "add_objects" else "inpaint"
        common = dict(prompt=job["prompt"], negative_prompt=job["negative"], num_inference_steps=g["steps"],
                      guidance_scale=g["guidance_scale"], generator=torch.Generator(device).manual_seed(job["seed"]))
        if job.get("edit_type") == "room_size":
            # The model only sees the scene rows: with the gray bars in view it continued them sideways as gray blocks.
            # Without padding_mask_crop the pipeline also changes unmasked pixels, so they are copied back here.
            top, bottom = scene_rows(canvas)
            area = (0, top, size, bottom)
            out = pipe(kind)(image=canvas.crop(area), mask_image=mask.crop(area), strength=job["strength"],
                             height=bottom - top, width=size, **common).images[0]
            painted = canvas.copy()
            painted.paste(out, (0, top))
            return Image.composite(painted, canvas, mask.convert("L"))
        if kind == "inpaint":
            # padding_mask_crop: paints an enlarged crop around the mask and copies every pixel outside the mask from canvas.
            # Without it the 9-channel model shifts the whole image, and box_change drops good images.
            crop = g["padding_mask_crop"]
            if job.get("edit_type") == "add_furniture":
                crop = g.get("furniture_mask_crop", crop)
                common["guidance_scale"] = g.get("furniture_guidance_scale", g["guidance_scale"])
            if job.get("cls") == "fire_extinguisher":
                crop = min(16, crop) if crop is not None else 16
                common["guidance_scale"] = max(10.0, common["guidance_scale"])
            return pipe(kind)(image=canvas, mask_image=mask, strength=job["strength"], height=size, width=size,
                              padding_mask_crop=scaled_px(crop, size) if crop is not None else None, **common).images[0]
        if kind == "controlnet":
            a, m = np.asarray(canvas, np.float32) / 255, np.asarray(mask.convert("L"), np.float32) / 255
            a[m > 0.5] = -1.0  # masked pixels are -1 in the control image (diffusers ControlNet inpaint recipe)
            control = torch.from_numpy(a[None].transpose(0, 3, 1, 2))
            return pipe(kind)(image=canvas, mask_image=mask, control_image=control, eta=1.0, **common).images[0]
        x0, y0, x1, y1 = job["paint_boxes"][0]
        return pipe(kind)(gligen_phrases=[job["attributes"]["variant"]], gligen_boxes=[[x0 / size, y0 / size, x1 / size, y1 / size]],
                          gligen_inpaint_image=canvas, gligen_scheduled_sampling_beta=1, output_type="pil", **common).images[0]

    return paint
