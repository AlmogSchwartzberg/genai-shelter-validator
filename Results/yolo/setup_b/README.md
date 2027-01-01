# YOLO, setup_b (S3 in the notebook)

Run `yolo_cv_S3_e8efb00f` of `Code/03_finetune.ipynb`, run locally on an RTX 4080. Settings from `config.yaml`, 5 folds.

## Test photos (28), mean ± std over the 5 fold models

| metric | value |
|---|---|
| mAP50 | 0.366 ± 0.068 |
| mAP50-95 | 0.269 ± 0.042 |
| precision | 0.668 ± 0.178 |
| recall | 0.328 ± 0.085 |

The weights are not here. They are in `local-run/missing-runs/results/` on the machine that ran it.
