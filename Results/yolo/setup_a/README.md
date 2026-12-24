# YOLO, setup A (S2 in the notebook): real photos + synthetic images with added objects

Run `yolo_cv_S2_49297cbc` of `Code/03_finetune.ipynb` in Colab on 7 classes: yolov8s, imgsz 960, 5 folds, up to 50 epochs, patience 30, seed 42.
Training adds the verified `add_objects` images of `Data/synthetic_images` (729, of which 567 to 592 per fold).
S1 is the real-photos-only baseline, run `yolo_cv_c08740e7` (PR #60), with the same photos, folds and settings.

## Test photos (28), mean ± std over the 5 fold models

| | S1 | S2 |
|---|---|---|
| mAP50 | 0.317 ± 0.041 | **0.427 ± 0.036** |
| precision | **0.813 ± 0.191** | 0.547 ± 0.207 |
| recall | 0.256 ± 0.031 | **0.396 ± 0.036** |

At confidence 0.25, summed over the 5 models (555 objects):

| | S1 | S2 |
|---|---|---|
| detected correctly | 266 | 271 |
| detected as another class | 2 | 8 |
| missed | 287 | 276 |
| detections where there is no object | **44** | 101 |

## Test AP50 per class

| class | test objects | S1 | S2 |
|---|---|---|---|
| fire_extinguisher | 3 | 0.047 | 0.369 |
| vent_cover | 41 | 0.718 | 0.681 |
| shelter_sign | 2 | 0.510 | 0.805 |
| light_fixture | 46 | 0.711 | 0.679 |
| drinking_water | 3 | 0.209 | 0.337 |
| gas_cylinder | 6 | 0.024 | 0.097 |
| glass_item | 10 | 0.001 | 0.018 |

## Reading the numbers

- mAP50 rose in all 5 folds, but about 80% of the gain comes from fire_extinguisher and shelter_sign, 5 test objects together. No synthetic signs were generated.
- False detections more than doubled. gas_cylinder went from 1 to 18. The cause was not checked yet.
- S1 ran on an RTX 4080 and S2 in Colab, so small differences can also come from the hardware or library version.

The weights and plots are not here. They are in the run folder in Drive.
