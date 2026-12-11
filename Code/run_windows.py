"""Run the implemented shelter dataset pipeline on a local CUDA machine."""

import argparse
import json
import os
import shutil
from html import escape
from pathlib import Path

import yaml

import autolabel
import synth


REPO = Path(__file__).resolve().parents[1]


def prepare_attributes(cfg, rows, path):
    if path.exists():
        return
    approved = REPO / "Data" / "attributes.json"
    if approved.is_file():
        synth.load_attributes(approved, [row["name"] for row in rows])
        shutil.copyfile(approved, path)
        return

    synth.load_env(REPO / ".env")
    key_name = cfg["llm"]["key_env"]
    key = os.environ.get(key_name)
    if not key:
        raise SystemExit(f"Add {key_name} to {REPO / '.env'} to generate attributes.")
    attrs, warnings = synth.generate_attributes(cfg, rows, key)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(attrs, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"Draft ready for review: {path}", flush=True)
    for warning in warnings:
        print(warning)


def check_cuda():
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable in this Python environment.")
    tensor = torch.ones(4, device="cuda")
    assert tensor.sum().item() == 4
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name()}", flush=True)


def write_preview(cfg, root, real, jobs, tokenizer):
    from PIL import Image

    folder = root / "preview"
    images = folder / "images"
    images.mkdir(parents=True, exist_ok=True)
    cards, manifest = [], []
    for job in sorted(jobs, key=lambda item: item["id"]):
        ident = job["id"]
        source = synth.load_photo(real / job["source"], cfg["generation"]["image_size"])
        canvas, mask, _, _ = synth.paint_inputs(job, source, cfg)
        overlay = Image.composite(Image.blend(canvas, Image.new("RGB", canvas.size, "#fa39a4"), 0.38), canvas, mask)
        pictures = []
        for name, label, image in (("source", "Source", source), ("canvas", "Model input", canvas),
                                   ("overlay", "Edit area", overlay), ("mask", "Exact mask", mask)):
            image.save(images / f"{ident}-{name}.png")
            path = f"images/{ident}-{name}.png"
            pictures.append(f'<figure><a href="{path}"><img src="{path}" alt="{label}"></a><figcaption>{label}</figcaption></figure>')
        positive = len(tokenizer(job["prompt"], verbose=False).input_ids)
        negative = len(tokenizer(job["negative"], verbose=False).input_ids)
        manifest.append({key: job[key] for key in ("id", "source", "method", "edit_type", "seed", "prompt", "negative", "attributes")}
                        | {"positive_tokens": positive, "negative_tokens": negative})
        cards.append(
            f'<section><h2>{escape(ident)}</h2><p>{escape(job["source"])} · seed {job["seed"]}</p>'
            f'<div class="images">{"".join(pictures)}</div>'
            f'<p><b>Prompt ({positive} tokens)</b><br>{escape(job["prompt"])}</p>'
            f'<p><b>Negative prompt ({negative} tokens)</b><br>{escape(job["negative"])}</p></section>'
        )
    (folder / "jobs.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (folder / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>Generation preview</title><style>'
        'body{max-width:1100px;margin:32px auto;padding:0 16px;font:16px/1.45 system-ui;color:#152333;background:#f3f5f7}'
        'section{background:white;padding:20px;margin:16px 0;border:1px solid #d7dde3;border-radius:8px}'
        'h2{margin:0}.images{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}'
        'figure{margin:0}img{width:100%;display:block}figcaption{padding-top:5px;color:#455467}'
        '</style><h1>Generation preview</h1>'
        f'<p>{len(jobs)} planned jobs. Pink and white mark the paint area. '
        f'The detector IoU threshold is {cfg["autolabel"]["min_iou"]:.2f}. No generated outputs.</p>'
        + "".join(cards) + "</html>", encoding="utf-8",
    )
    over_limit = [item["id"] for item in manifest if max(item["positive_tokens"], item["negative_tokens"]) > 77]
    print(f"Preview: {folder / 'index.html'}", flush=True)
    print(f"Jobs exceeding CLIP's 77-token limit: {over_limit}", flush=True)


def generate(cfg, rows, attrs, root, pilot, preview=False):
    import torch
    from transformers import CLIPTokenizer

    g = cfg["generation"]
    if pilot:
        g.update(images_per_class=2, images_per_edit_type=2, overshoot=1.0)
    real = REPO / cfg["real_dir"]
    names = [row["name"] for row in rows]
    items = synth.load_real(real, names, g["image_size"])
    split = synth.load_split(real, items, cfg["seed"], cfg["split"]["test"], cfg["split"]["val_from_train"])
    segment_image = synth.make_scene_segmenter(cfg)
    segment = synth.cached_source_analysis(cfg, real, segment_image)
    depth = synth.cached_source_analysis(cfg, real, synth.make_depth_estimator(cfg))
    edges = synth.cached_source_analysis(cfg, real, synth.mounting_edges)
    jobs = synth.plan_jobs(cfg, rows, attrs, items, split, segment, depth, edges)
    del segment, depth, edges
    torch.cuda.empty_cache()
    print(f"{len(jobs)} generation jobs from {len(split['train'])} training photos", flush=True)
    tokenizer = CLIPTokenizer.from_pretrained(g["model"], subfolder="tokenizer")
    if preview:
        write_preview(cfg, root, real, jobs, tokenizer)
        return
    too_long = synth.long_prompts(jobs, tokenizer)
    print(f"{len(too_long)} prompts exceed CLIP's token limit. First IDs: {too_long[:10]}", flush=True)
    painter = synth.make_painter(cfg)
    print(f"{synth.run(cfg, root, jobs, painter, real_dir=real, segment_image=segment_image)} new images", flush=True)
    del painter
    torch.cuda.empty_cache()
    if not synth.read_jsonl(root / "synthetic" / "metadata.jsonl"):
        raise SystemExit("No synthetic images passed the generation filter.")

    names, parents = autolabel.load_classes(REPO / "Data" / "objects_table.csv")
    print("Label verification:", autolabel.run(cfg, root, names, parents, autolabel.grounding_dino(cfg)), flush=True)
    labels = synth.read_jsonl(root / "synthetic" / "autolabel.jsonl")
    if not any(record["status"] == "ok" for record in labels):
        raise SystemExit("No synthetic images passed label verification.")
    print("Generation coverage:", synth.coverage(root, rows), flush=True)


def execute_notebooks(root):
    import nbformat
    from nbclient import NotebookClient

    os.environ.setdefault("SHELTER_SETUP", "S1")  # notebook 03 asks which setup, and there is no keyboard here
    os.environ.update(
        SHELTER_LOCAL_RUN=str(root),
        EDA_DATA=str(root),
        EDA_OUT=str(root),
        MPLBACKEND="Agg",
    )
    destination = root / "notebooks"
    destination.mkdir(exist_ok=True)
    for name in ("03_finetune.ipynb", "05_eda.ipynb"):
        notebook = nbformat.read(REPO / "Code" / name, as_version=4)
        print(f"Executing {name}", flush=True)
        try:
            NotebookClient(notebook, timeout=None, kernel_name="shelter-windows",
                           resources={"metadata": {"path": str(REPO)}}).execute()
        finally:
            nbformat.write(notebook, destination / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "attributes", "preview", "pilot", "full"))
    parser.add_argument("--output", type=Path, default=REPO / "local-run")
    args = parser.parse_args()
    if args.stage == "check":
        check_cuda()
        return

    root = args.output.resolve()
    cfg = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    rows = synth.load_objects(REPO / "Data" / "objects_table.csv")
    path = root / "synthetic" / "attributes.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    prepare_attributes(cfg, rows, path)
    if args.stage == "attributes":
        print(f"Attributes: {path}", flush=True)
        return

    try:
        attrs = synth.load_attributes(path, [row["name"] for row in rows])
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
    check_cuda()
    preview = args.stage == "preview"
    pilot = args.stage in ("preview", "pilot")
    generate(cfg, rows, attrs, root / "pilot" if args.stage == "pilot" else root, pilot, preview)
    if not pilot:
        execute_notebooks(root)


if __name__ == "__main__":
    main()
