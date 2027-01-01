# Faster R-CNN, setup_a (S2 in the notebook)

Run `faster_rcnn_cv_S2_c2cf11a3` of `Code/03_finetune.ipynb`, run locally on an RTX 4080. Settings from `config.yaml`, 5 folds.

## Test photos (28), mean ± std over the 5 fold models

| metric | value |
|---|---|
| mAP50 | 0.489 ± 0.018 |
| mAP50-95 | 0.336 ± 0.016 |
| precision | 0.629 ± 0.079 |
| recall | 0.476 ± 0.019 |

The weights are not here. They are in `local-run/missing-runs/results/` on the machine that ran it.
