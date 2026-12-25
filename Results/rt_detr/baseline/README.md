# RT-DETR, baseline (S1 in the notebook): real photos only

Run `rtdetr_cv_bc6a65a9` of `Code/03_finetune.ipynb` in Colab: rtdetr-l, imgsz 960, 5 folds, up to 50 epochs, patience 30, seed 42,
AdamW, learning rate 0.0001. It is compared with YOLO, run `yolo_cv_c08740e7` (`Results/yolo/baseline`), with the same photos and folds.

## Test photos (28), mean ± std over the 5 fold models

| | YOLO | RT-DETR |
|---|---|---|
| mAP50 | 0.317 ± 0.041 | **0.377 ± 0.040** |
| mAP50-95 | 0.230 ± 0.023 | **0.295 ± 0.036** |
| precision | **0.813 ± 0.191** | 0.701 ± 0.099 |
| recall | 0.256 ± 0.031 | **0.382 ± 0.060** |

At confidence 0.25, summed over the 5 models (555 objects):

| | YOLO | RT-DETR |
|---|---|---|
| detected correctly | 266 | **347** |
| detected as another class | **2** | 19 |
| missed | 287 | **189** |
| detections where there is no object | **44** | 261 |

## Test AP50 per class

| class | test objects | YOLO | RT-DETR |
|---|---|---|---|
| fire_extinguisher | 3 | 0.047 | 0.043 |
| vent_cover | 41 | 0.718 | 0.746 |
| shelter_sign | 2 | 0.510 | 0.404 |
| light_fixture | 46 | 0.711 | 0.757 |
| drinking_water | 3 | 0.209 | 0.353 |
| gas_cylinder | 6 | 0.024 | 0.132 |
| glass_item | 10 | 0.001 | 0.205 |

## Reading the numbers

- Test mAP50 rose in 3 of the 5 folds (+0.111, +0.085, +0.122) and stayed about the same in 2 (-0.002, -0.016).
- RT-DETR finds more objects but has about 6 times more false detections at confidence 0.25. In `failure_1.png` and `failure_5.png`
  some objects get two boxes of different classes in the same place. How many of the 261 are such duplicates was not counted.
- The same confidence threshold does not have to suit both models. No other threshold was tried.
- YOLO ran on an RTX 4080 and RT-DETR in Colab, and RT-DETR trains without deterministic mode, so small differences can also come from that.

The weights and the other plots are not here. They are in the run folder in Drive.
