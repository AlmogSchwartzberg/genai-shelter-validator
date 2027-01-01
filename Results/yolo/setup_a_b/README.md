# YOLO, setup_a_b (S4 in the notebook)

Run `yolo_cv_S4_0042f12c` of `Code/03_finetune.ipynb`, run locally on an RTX 4080. Settings from `config.yaml`, 5 folds.

## Test photos (28), mean ± std over the 5 fold models

| metric | value |
|---|---|
| mAP50 | 0.401 ± 0.015 |
| mAP50-95 | 0.288 ± 0.023 |
| precision | 0.594 ± 0.166 |
| recall | 0.357 ± 0.037 |

The weights are not here. They are in `local-run/missing-runs/results/` on the machine that ran it.
