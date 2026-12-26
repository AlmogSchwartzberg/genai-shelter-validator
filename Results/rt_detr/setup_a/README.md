# RT-DETR, setup A (S2 in the notebook): real photos + synthetic images with added objects

Run `rtdetr_cv_S2_9ee2cf81` of `Code/03_finetune.ipynb` in Colab: rtdetr-l, imgsz 960, 5 folds, **10 epochs**, seed 42, AdamW, learning rate 0.0001.
Training adds the verified `add_objects` images of `Data/synthetic_images` (729 in total; each fold uses only those built from its own training photos).
S1 is the real-photos-only run `rtdetr_cv_bc6a65a9` (`Results/rt_detr/baseline`), with the same photos and folds. YOLO S2 is `Results/yolo/setup_a`.
Both of those runs had up to 50 epochs. This one had 10, because 50 would take about 15 hours in Colab.

## Test photos (28), mean ± std over the 5 fold models

| | RT-DETR S1 | RT-DETR S2 | YOLO S2 |
|---|---|---|---|
| mAP50 | 0.377 ± 0.040 | **0.476 ± 0.055** | 0.427 ± 0.036 |
| mAP50-95 | 0.295 ± 0.036 | **0.375 ± 0.056** | 0.295 ± 0.038 |
| precision | 0.701 ± 0.099 | **0.734 ± 0.049** | 0.547 ± 0.207 |
| recall | 0.382 ± 0.060 | **0.449 ± 0.072** | 0.396 ± 0.036 |

At confidence 0.25, summed over the 5 models (555 objects):

| | RT-DETR S1 | RT-DETR S2 | YOLO S2 |
|---|---|---|---|
| detected correctly | 347 | **362** | 271 |
| detected as another class | 19 | **4** | 8 |
| missed | **189** | **189** | 276 |
| detections where there is no object | 261 | 480 | **101** |

## Test AP50 per class

| class | test objects | RT-DETR S1 | RT-DETR S2 | YOLO S2 |
|---|---|---|---|---|
| fire_extinguisher | 3 | 0.043 | 0.637 | 0.369 |
| vent_cover | 41 | 0.746 | 0.664 | 0.681 |
| shelter_sign | 2 | 0.404 | 0.308 | 0.805 |
| light_fixture | 46 | 0.757 | 0.759 | 0.679 |
| drinking_water | 3 | 0.353 | 0.338 | 0.337 |
| gas_cylinder | 6 | 0.132 | 0.314 | 0.097 |
| glass_item | 10 | 0.205 | 0.312 | 0.018 |

## Reading the numbers

- Against RT-DETR S1, mAP50 rose in all 5 folds, but about 86% of the gain comes from fire_extinguisher, 3 test objects. vent_cover (41 objects) went down.
- Against YOLO S2, mAP50 is higher in 4 of the 5 folds (+0.060, -0.064, +0.083, +0.050, +0.118), so the advantage is not proven.
- False detections at confidence 0.25 rose from 261 to 480, mostly light_fixture (89 to 230). In `failure_1.png`, `failure_2.png` and `failure_4.png`
  many low-confidence boxes pile up in the bottom right corner, partly on the gray padding. The cause is not known, and how many of the 480 are such boxes was not counted.
- No other confidence threshold was tried. A new one should be chosen on the validation photos, not on the test photos.

The weights and the other plots are not here. They are in the run folder in Drive.
