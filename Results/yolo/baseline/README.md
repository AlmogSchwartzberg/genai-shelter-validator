# YOLO, baseline (S1 in the notebook): real photos only

Run `yolo_cv_c08740e7` of `Code/03_finetune.ipynb`: yolov8s, imgsz 960, 5 folds, up to 50 epochs, patience 30, seed 42
(ultralytics 8.4.231, RTX 4080). The notebook with the outputs of that run is in commit 1972aec.

## Test photos (28), mean ± std over the 5 fold models

| mAP50 | mAP50-95 | precision | recall |
|---|---|---|---|
| 0.317 ± 0.041 | 0.230 ± 0.023 | 0.813 ± 0.191 | 0.256 ± 0.031 |

The two forbidden classes (gas_cylinder, glass_item) were not detected at all at confidence 0.25.

## What is here

- `cv_*.csv`, `cv_confusion_sum.png`: metrics and confusion matrix
- `failure_*.png`: the test photos the fold 0 model got most wrong
- `fold_k/`: `results.csv` (metrics per epoch) and `BoxPR_curve.png`. The other automatic plots are in commit 1972aec
- `S1.json`: the photos of each split

## Weights

The `best.pt` of each fold is not kept in the repo (113 MB per run). No other setup needs it: every setup starts from
`yolov8s.pt`. It is only for running this model again. To get the one of fold 0 (same for folds 1 to 4):

    git fetch origin pull/60/head
    git show 1972aec55ed4e1522e1d4996a0206acd45158cf6:Results/yolo_cv_c08740e7/fold_0/weights/best.pt > best.pt

Run the last command in Git Bash: older PowerShell versions damage binary files written with `>`.

    from ultralytics import YOLO
    YOLO("best.pt").predict("photo.jpg", imgsz=960, conf=0.25)
