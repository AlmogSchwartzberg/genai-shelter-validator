# Faster R-CNN, setup_a_b (S4 in the notebook)

Run `faster_rcnn_cv_S4_80ab5d12` of `Code/03_finetune.ipynb`, run locally on an RTX 4080. Settings from `config.yaml`, 5 folds.

## Test photos (28), mean ± std over the 5 fold models

| metric | value |
|---|---|
| mAP50 | 0.452 ± 0.018 |
| mAP50-95 | 0.312 ± 0.018 |
| precision | 0.655 ± 0.053 |
| recall | 0.428 ± 0.033 |

The weights are not here. They are in `local-run/missing-runs/results/` on the machine that ran it.
