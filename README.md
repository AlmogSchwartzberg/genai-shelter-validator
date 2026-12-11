# GenAI Shelter Validator

Course project for *Deep Generative Models for Visual Data* (HIT).
We test whether synthetic images generated with Stable Diffusion improve light fine-tuning of existing Hugging Face object detection models, measured on real images only. Domain: shelters. The models detect the objects a valid shelter must contain and lookalikes that appear valid but are not. Full requirements: [PRD.md](PRD.md).

## Structure

| Path | Purpose |
|---|---|
| `config.yaml` | All parameters: domain, models, conditions, amounts, seed |
| `Data/objects_table.csv` | Required objects and their lookalikes: appearance, cause, size, how to generate |
| `Code/00_environment_check.ipynb` | Checks GPU, packages, Drive, generation and detection |
| `Code/01_generate.ipynb` | Generate synthetic images (attribute list from an LLM, method A, method B) |
| `Code/synth.py` | Generation logic used by notebook 01 (test: `pytest Code/test_synth.py`, no GPU needed) |
| `Data/attributes.json` | The approved LLM attribute list, committed after the team reviewed it. Notebook 01 works on `synthetic/attributes.json` in Drive and refuses to generate until a person sets `"reviewed": true` |
| `Code/autolabel.py` | Verifies generated boxes with Grounding-DINO and writes YOLO labels; proposes boxes for real photos (`real/prelabels.json`) for a person to review, optionally uploaded to Roboflow (input format in its docstring; test: `pytest Code/test_autolabel.py`) |
| `Code/02_validate.ipynb` | Realism checks |
| `Code/03_finetune.ipynb` | Fine-tune detection models with 5-fold cross-validation (so far: the YOLO baseline on real photos, with evaluation and error analysis) |
| `Code/04_results.ipynb` | Results table and plots |
| `Code/05_eda.ipynb` | EDA of the real and synthetic data (lecturer's EDA guide; real only until there are synthetic images): coverage, balance, boxes, duplicates, FID/IS, leakage. Tables to `Results/eda/`, figures to `Visuals/eda/` |

The real photos live in the repo, in `Data/real/` (`real_dir` in `config.yaml`), with their `annotations.json` and `split.json` (team decision, PRD 13; the photos are web images, so check the copyright risk before the repo goes public). Generated images, checkpoints and models are stored in Google Drive (`drive_root` in `config.yaml`), never in Git. Drive holds two folders, each created when first needed: `synthetic` and `results`.

## Getting started

1. Open [`00_environment_check.ipynb` in Colab](https://colab.research.google.com/github/AlmogSchwartzberg/genai-shelter-validator/blob/dev/Code/00_environment_check.ipynb).
2. Runtime > Change runtime type > **T4 GPU**.
3. Runtime > Run all. The last cell prints a pass/fail summary.

## Local Windows run

From PowerShell in the repo root, create a Python 3.12 environment and install
the CUDA wheels and pipeline dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r Code/requirements-windows.txt
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name shelter-windows
.\.venv\Scripts\python.exe Code/run_windows.py check
```

Set `GEMINI_API_KEY` in the repo's `.env` and run the attributes stage. Review
`local-run/synthetic/attributes.json`, edit any unsuitable phrases, and set
`"reviewed": true` before proceeding.

```powershell
.\.venv\Scripts\python.exe Code/run_windows.py attributes
.\.venv\Scripts\python.exe Code/run_windows.py pilot
.\.venv\Scripts\python.exe Code/run_windows.py full
```

The pilot saves a small batch to `local-run/pilot` for inspection. The full
run generates and verifies the synthetic dataset and runs the implemented YOLO
real-photo baseline and EDA notebooks. It saves their executed notebooks and
reports under `local-run`. The remaining training variants and final results
notebook are still planned.

## YOLO baseline in Colab

Run `Code/03_finetune.ipynb` in Colab on a T4 (Runtime > Run all). It needs no data upload: `synth.export_yolo` converts `Data/real` (COCO) to YOLO format and splits it by `real/split.json`. The first cell asks which setup to run: `S1` is real photos only, `S2` adds the synthetic images with added objects to the training part, `S3` adds the synthetic scene edits, `S4` adds both (as many as S2, half each). Synthetic images are read from `Data/synthetic_images/` in the repo: copy the `synthetic/` folder of a generation run there (`images/`, `labels/`, `metadata.jsonl`, `autolabel.jsonl`) and commit it; each setup records its photos in `drive_root/splits/<setup>.json`. When that file is first created with synthetic images, the notebook shows how many there are and asks before locking them in. Validation and test always use real photos only. The `test` photos stay aside; the `train` and `val` photos are split into 5 folds and the model is trained 5 times, each time stopping early on a different fold (about 5 times the run time of one training). Metrics are mean ± std over the 5 models on the test photos. They are written to `results/` in Drive with the confusion matrix and the worst test photos. The number of folds and the image size are `detection.folds` and `detection.image_size` in `config.yaml`. After adding photos to `Data/real`, delete `split.json` so the split is rebuilt; the run stops if a photo is in no part.

## API keys

Keys live in a `.env` file, never in Git (`.env` is in `.gitignore`). Copy `.env.example` to `.env` and fill it in. In Colab put the file in the Drive folder (`drive_root`), because the repo is cloned fresh on every run; locally put it in the repo root. Notebook 01 reads the Gemini key `GEMINI_API_KEY` from it (the name is `llm.key_env` in `config.yaml`); a real environment variable or a Colab secret of the same name also works.

## Workflow

Each team member works on their own branch and opens a PR to `dev`. Keep each notebook in its own file to avoid merge conflicts. To run a notebook from a branch, set `BRANCH` in its first cell.

## Synthetic data format

Written by `Code/01_generate.ipynb` under `drive_root`. Real photos go in `Data/real/` in the repo (`*.jpg` and `annotations.json`, COCO, boxes proposed by `autolabel.prelabel` (`real/prelabels.json`) and reviewed by hand, class names as in `Data/objects_table.csv`); notebook 01 creates `real/split.json` once (seed 42, `train` / `val` / `test` lists of file names). Generation starts only from `train`. Photos are fitted into 512x512 without stretching (gray 114 padding, like YOLO letterboxing); boxes are shifted and scaled with the photo, and nothing is painted in the padding. `annotations.json` must give each photo's true width and height.

| Path | Content |
|---|---|
| `synthetic/images/add_objects/<id>.png` | Generated image with an added object, 512x512. Dropped images stay here too |
| `synthetic/images/room_changes/<id>.png` | Generated image with a scene edit |
| `synthetic/metadata.jsonl` | One JSON per image that **passed** the generation filter |
| `synthetic/rejected.jsonl` | Same record for images the filter dropped; the reason is in `filter.reasons` |
| `synthetic/source_512/` | The real photo each image started from, fitted to 512x512 (file name `<stem>_<hash of the path>.png`) |
| `synthetic/attributes.json` | Working copy of the attribute list |

Class id = row order of `Data/objects_table.csv`, starting at 0. Ids look like `fire_extinguisher_0007` (method `add_objects`) or `add_people_0012` (method `scene_edits`).

```json
{"id": "fake_extinguisher_0003", "image": "synthetic/images/add_objects/fake_extinguisher_0003.png",
 "method": "add_objects", "edit_type": null,
 "source": "synthetic/source_512/p12.png", "source_real": "real/p12.jpg",
 "boxes": [{"class": "fire_extinguisher", "xyxy": [256.0, 256.0, 307.2, 384.0], "origin": "source"},
           {"class": "fake_extinguisher", "xyxy": [40, 300, 96, 440], "origin": "synthetic"}],
 "prompt": "...", "negative_prompt": "...", "attributes": {"variant": "...", "shelter_type": "...", "lighting": "..."},
 "seed": 123, "model": "stable-diffusion-v1-5/stable-diffusion-inpainting", "placement": "inpaint", "strength": 1.0, "factor": null,
 "filter": {"passed": true, "reasons": [], "box_change": 0.0, "paint_change": 0.31}}
```

- `method`: `add_objects` (method A) or `scene_edits` (method B). `edit_type`: `add_people`, `add_furniture`, `room_size`, `room_style` (only for `scene_edits`).
- `boxes` is the complete label set of the image. `origin: "source"` boxes come from the real photo (kept, protected, rescaled for `room_size`); `origin: "synthetic"` is the object that was painted in (only `add_objects`). `xyxy` is in pixels of the saved image.
- `filter` is the generation-time check: pixels inside a protected box changed by more than `box_change_threshold` in the raw model output, a blank image, or a painted area that barely changed. Scene edits also carry the class objects in the negative prompt, but a scene edit can still paint a light, picture or bottle that has no box: look for it in the pilot. The real pixels of protected boxes are copied back after generation, so they are identical to `source`. It does **not** check that the painted object looks right: that is `Code/autolabel.py` plus the manual check in PRD 3.4.
- The job list is deterministic (seed in `config.yaml`): rerunning continues after the last saved image, and raising `images_per_class`, `images_per_edit_type` or `overshoot` only adds images. A record cut off by a disconnect is dropped and redone. Changing the seed, the attributes or the model while records exist stops with an error: use a new `drive_root` or delete `synthetic/`.

