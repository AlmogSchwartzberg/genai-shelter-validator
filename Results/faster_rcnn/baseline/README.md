# Faster R-CNN, baseline (S1 in the notebook): real photos only

`Code/03_finetune.ipynb` with `faster_rcnn` in Colab: fasterrcnn_resnet50_fpn_v2, imgsz 960, batch 4, 5 folds, up to 50 epochs,
patience 30, seed 42, SGD, learning rate 0.005. Same photos and folds as YOLO (`Results/yolo/baseline`) and RT-DETR
(`Results/rt_detr/baseline`).

## Test photos (28), mean ± std over the 5 fold models

| | YOLO | RT-DETR | Faster R-CNN |
|---|---|---|---|
| mAP50 | 0.317 ± 0.041 | 0.377 ± 0.040 | **0.430 ± 0.033** |
| mAP50-95 | 0.230 ± 0.023 | 0.295 ± 0.036 | **0.317 ± 0.027** |
| precision | **0.813 ± 0.191** | 0.701 ± 0.099 | 0.647 ± 0.123 |
| recall | 0.256 ± 0.031 | 0.382 ± 0.060 | **0.425 ± 0.045** |

At confidence 0.25, summed over the 5 models (555 objects):

| | YOLO | RT-DETR | Faster R-CNN |
|---|---|---|---|
| detected correctly | 266 | 347 | **361** |
| detected as another class | **2** | 19 | 14 |
| missed | 287 | 189 | **180** |
| detections where there is no object | **44** | 261 | 184 |

## Test AP50 per class

| class | test objects | YOLO | RT-DETR | Faster R-CNN |
|---|---|---|---|---|
| fire_extinguisher | 3 | 0.047 | 0.043 | 0.163 |
| vent_cover | 41 | 0.718 | 0.746 | 0.726 |
| shelter_sign | 2 | 0.510 | 0.404 | 0.562 |
| light_fixture | 46 | 0.711 | 0.757 | 0.788 |
| drinking_water | 3 | 0.209 | 0.353 | 0.303 |
| gas_cylinder | 6 | 0.024 | 0.132 | 0.168 |
| glass_item | 10 | 0.001 | 0.205 | 0.298 |

## Reading the numbers

- Test mAP50 is higher than YOLO and RT-DETR in all 5 folds.
- About three quarters of the gain over RT-DETR comes from fire_extinguisher and shelter_sign, with only 3 and 2 test objects.
  The folds also share training photos and test photos, so this is not a claim of statistical significance.
- The same confidence threshold does not have to suit all models. No other threshold was tried.
- YOLO ran on an RTX 4080 and the other two in Colab, so small differences can also come from that.
- Faster R-CNN is scored by `Code/faster_rcnn.py`, the other two by Ultralytics. The notebook cell that compares the two scorings
  prints its result in Colab, and that output is not recorded here.

The weights and the per-fold plots are not here. They are in the run folder in Drive.
