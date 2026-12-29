# YOLO, classical augmentation (S5 in the notebook): real photos, half of each fold edited

Run `yolo_cv_S5_9f913757` of `Code/03_finetune.ipynb` in Colab: yolov8s, imgsz 960, 5 folds, up to 50 epochs, patience 30, seed 42.
S5 edits half of each fold's training photos (43 to 45: dark, bright, side light, glare, blur, noise) and adds none.
S1 is the real-photos-only baseline, run `yolo_cv_c08740e7` (PR #60), with the same photos, folds and settings.
All 5 folds ran 50 epochs, about 4.5 minutes each.

## Test photos (28), mean ± std over the 5 fold models

| | S1 | S5 |
|---|---|---|
| mAP50 | 0.317 ± 0.041 | **0.336 ± 0.059** |
| mAP50-95 | 0.230 ± 0.023 | 0.240 ± 0.047 |
| precision | **0.813 ± 0.191** | 0.625 ± 0.116 |
| recall | 0.256 ± 0.031 | **0.306 ± 0.059** |

At confidence 0.25, summed over the 5 models (555 objects):

| | S1 | S5 |
|---|---|---|
| detected correctly | 266 | 263 |
| detections where there is no object | **44** | 50 |

## Reading the numbers

- No clear gain: mAP50 rose in 3 folds and fell in 2, and the difference (0.019) is smaller than the spread between folds.
- The higher mean comes from gas_cylinder and shelter_sign, 8 test objects together.
- The two forbidden classes (gas_cylinder, glass_item) were still not detected at all at confidence 0.25.
- S1 ran on an RTX 4080 and S5 in Colab, so small differences can also come from the hardware or library version.

## What is here

- `cv_*.csv`, `cv_confusion_sum.png`: metrics and confusion matrix
- `failure_*.png`: the test photos the fold 0 model got most wrong
- `fold_k/`: `results.csv` (metrics per epoch) and `BoxPR_curve.svg`
- `folds.json`: the photos of each split, and the edit applied to each edited photo

The weights and the other plots are not here. They are in the run folder in Drive.
