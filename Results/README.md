# Post-midterm results: YOLO baseline, setup S1 (real photos only)

Run `yolo_cv_c08740e7` of `Code/03_finetune.ipynb`: yolov8s, imgsz 960, 5 folds, up to 50 epochs, patience 30, seed 42
(ultralytics 8.4.231, RTX 4080). The notebook on this branch holds the outputs of that run.

## Test photos (28), mean ± std over the 5 fold models

| mAP50 | mAP50-95 | precision | recall |
|---|---|---|---|
| 0.317 ± 0.041 | 0.230 ± 0.023 | 0.813 ± 0.191 | 0.256 ± 0.031 |

The two forbidden classes (gas_cylinder, glass_item) were not detected at all at confidence 0.25.

## What is here

- `yolo_cv_c08740e7/cv_*.csv`, `cv_confusion_sum.png`: metrics and confusion matrix
- `yolo_cv_c08740e7/failure_*.png`: the test photos the fold 0 model got most wrong
- `yolo_cv_c08740e7/fold_k/`: `weights/best.pt`, training curves and sample batches (`last.pt` is not included)
- `splits/S1.json`: the photos of each split

## Getting it

Windows: some file names in `Data/real` are very long, so enable long paths first: `git config core.longpaths true`

    git fetch origin
    git switch post-midterm-results

## Using the weights

    from ultralytics import YOLO
    model = YOLO("Results/yolo_cv_c08740e7/fold_0/weights/best.pt")
    model.predict("photo.jpg", imgsz=960, conf=0.25)

## Skipping the training in Colab

Copy `yolo_cv_c08740e7/` to `<drive_root>/results/` and `splits/S1.json` to `<drive_root>/splits/`, then run
`03_finetune` with setup S1. A fold that has `done` and `weights/best.pt` is not trained again, as long as the run
name the notebook prints is `yolo_cv_c08740e7` (same photos, labels, folds and training settings).
