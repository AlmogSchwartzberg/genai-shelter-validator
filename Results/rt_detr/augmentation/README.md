# RT-DETR, classical augmentation (S5 in the notebook): real photos, half of each fold edited

`Code/03_finetune.ipynb` with `rtdetr`: rtdetr-l, imgsz 960, 5 folds, up to 50 epochs, patience 30, seed 42.
S5 edits half of each fold's training photos (dark, bright, side light, glare, blur, noise) and adds none.
S1 is the real-photos-only baseline (`Results/rt_detr/baseline`), with the same photos, folds and settings.
The edited photos and the edit on each one are identical to the YOLO S5 run.

## Test photos (28), mean ± std over the 5 fold models

| | S1 | S5 |
|---|---|---|
| mAP50 | 0.377 ± 0.040 | 0.378 ± 0.036 |
| mAP50-95 | 0.295 ± 0.036 | 0.301 ± 0.038 |
| precision | **0.701 ± 0.099** | 0.628 ± 0.096 |
| recall | 0.382 ± 0.060 | **0.402 ± 0.025** |

At confidence 0.25, summed over the 5 models (555 objects):

| | S1 | S5 |
|---|---|---|
| detected correctly | 347 | 348 |
| forbidden objects detected (of 80) | 7 | **15** |
| detections where there is no object | **261** | 358 |

## Reading the numbers

- No gain in mAP50: it rose in 3 folds and fell in 2, and the means are 0.001 apart.
- More gas_cylinder and glass_item objects were found at confidence 0.25, but there were also 97 more detections where there is no object.

## What is here

- `cv_*.csv`, `cv_confusion_sum.png`: metrics and confusion matrix
- `failure_*.png`: the test photos the fold 0 model got most wrong
- `folds.json`: the photos of each split, and the edit applied to each edited photo

The per-fold files (`results.csv`, PR curve), the weights and the other plots are not here.
