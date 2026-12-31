# Faster R-CNN, classical augmentation (S5 in the notebook): real photos, half of each fold edited

`Code/03_finetune.ipynb` with `faster_rcnn` in Colab: fasterrcnn_resnet50_fpn_v2, imgsz 960, 5 folds, up to 50 epochs,
patience 30, seed 42.
S5 edits half of each fold's training photos (dark, bright, side light, glare, blur, noise) and adds none.
S1 is the real-photos-only baseline (`Results/faster_rcnn/baseline`), with the same photos, folds and settings.
The edited photos and the edit on each one are identical to the YOLO S5 run.

## Test photos (28), mean ± std over the 5 fold models

| | S1 | S5 |
|---|---|---|
| mAP50 | **0.430 ± 0.033** | 0.406 ± 0.044 |
| mAP50-95 | **0.317 ± 0.027** | 0.285 ± 0.040 |
| precision | **0.647 ± 0.123** | 0.507 ± 0.154 |
| recall | 0.425 ± 0.045 | **0.448 ± 0.046** |

At confidence 0.25, summed over the 5 models (555 objects):

| | S1 | S5 |
|---|---|---|
| detected correctly | 361 | **375** |
| forbidden objects detected (of 80) | 19 | **21** |
| detections where there is no object | **184** | 282 |

## Reading the numbers

- No gain in mAP50: it fell in 4 folds and rose in 1, and the difference (0.023) is smaller than the spread between folds.
- Most of the drop comes from glass_item, drinking_water and shelter_sign (10, 3 and 2 test objects).
- Slightly more objects were found at confidence 0.25, but there were also 98 more detections where there is no object.

## What is here

- `cv_*.csv`, `cv_confusion_sum.png`: metrics and confusion matrix
- `failure_*.png`: the test photos the fold 0 model got most wrong
- `folds.json`: the photos of each split, and the edit applied to each edited photo

The per-fold files (`results.csv`, PR curve), the weights and the other plots are not here.
