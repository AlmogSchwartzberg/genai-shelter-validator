# Faster R-CNN, setup_b (S3 in the notebook)

Run `faster_rcnn_cv_S3_b29803a1` of `Code/03_finetune.ipynb`, run locally on an RTX 4080. Settings from `config.yaml`, 5 folds.

## Test photos (28), mean ± std over the 5 fold models

| metric | value |
|---|---|
| mAP50 | 0.437 ± 0.035 |
| mAP50-95 | 0.316 ± 0.028 |
| precision | 0.676 ± 0.131 |
| recall | 0.452 ± 0.038 |

The weights are not here. They are in `local-run/missing-runs/results/` on the machine that ran it.
