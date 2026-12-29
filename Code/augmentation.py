"""Photometric copies for S5. The exported YOLO boxes and letterbox padding stay in place."""
import hashlib
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from synth import letterbox


CONDITIONS = {"dark", "bright", "side_light", "glare", "blur", "noise"}


def gaussian_blur(pixels, sigma):
    """Average neighboring pixels horizontally and vertically, with more weight near the center."""
    radius = int(np.ceil(3 * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    # Extend edge colors so the average also works on the first and last rows and columns.
    padded = np.pad(pixels, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    horizontal = np.apply_along_axis(np.convolve, 1, padded, weights, mode="valid")
    padded = np.pad(horizontal, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    return np.apply_along_axis(np.convolve, 0, padded, weights, mode="valid")


def apply_condition(photo, condition, rng):
    pixels = np.array(photo, dtype=np.float32)
    width, height = photo.size
    if condition == "dark":
        pixels *= rng.uniform(0.45, 0.70)
    elif condition == "bright":
        pixels *= rng.uniform(1.25, 1.55)
    elif condition == "blur":
        pixels = np.rint(gaussian_blur(pixels, rng.uniform(1.5, 3.5)))
    elif condition == "side_light":
        gain = np.linspace(0.55, 1.45, width, dtype=np.float32)
        if rng.random() < 0.5:
            gain = gain[::-1]
        pixels *= gain[None, :, None]
    elif condition == "glare":
        x = np.linspace(0, 1, width, dtype=np.float32)
        y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
        cx, cy = rng.uniform(0.15, 0.85, size=2)
        radius = rng.uniform(0.12, 0.23)
        alpha = (0.8 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * radius ** 2)))[:, :, None]
        pixels += (255 - pixels) * alpha
    elif condition == "noise":
        pixels += rng.normal(0, rng.uniform(8, 20), size=pixels.shape)
    else:
        raise ValueError(f"Unknown S5 condition: {condition!r}")
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def write_fold(fold_dir, real_dir, pool, train_files, count, conditions, seed):
    """Write exactly count image/label pairs from this fold's training photos. Return their provenance."""
    conditions = tuple(conditions)
    if not conditions or len(set(conditions)) != len(conditions) or set(conditions) - CONDITIONS:
        raise ValueError("S5 needs a non-empty list of distinct, known augmentation conditions")
    if count and not train_files:
        raise ValueError("S5 cannot augment an empty training fold")

    rng = random.Random(seed)
    sources = sorted(train_files)
    effects = list(conditions)
    records = []
    for index in range(count):
        if index % len(sources) == 0:
            rng.shuffle(sources)
        if index % len(effects) == 0:
            rng.shuffle(effects)
        source = sources[index % len(sources)]
        condition = effects[index % len(effects)]
        exported = Path(pool[source])
        name = f"aug_{index:05d}"
        with Image.open(Path(real_dir) / source) as original, Image.open(exported) as photo:
            _, _, x, y, w, h = letterbox(*original.size, photo.width)
            content = photo.crop((x, y, x + w, y + h))
            edited = apply_condition(content, condition, np.random.default_rng(rng.getrandbits(64)))
            photo.paste(edited, (x, y))
            photo.save(fold_dir / "images" / "train" / f"{name}.png")
            digest = hashlib.sha256(photo.tobytes()).hexdigest()
        label = exported.parent.parent / "labels" / f"{exported.stem}.txt"
        shutil.copyfile(label, fold_dir / "labels" / "train" / f"{name}.txt")
        records.append({"image": f"{name}.png", "source": source, "condition": condition, "sha256": digest})
    return records
