# RT-DETR, setup_b (S3 in the notebook)

Run `rtdetr_cv_S3_d4af4be0` of `Code/03_finetune.ipynb`, run locally on an RTX 4080. Settings from `config.yaml`, 5 folds.

## Test photos (28), mean ± std over the 5 fold models

| metric | value |
|---|---|
| mAP50 | 0.437 ± 0.058 |
| mAP50-95 | 0.351 ± 0.046 |
| precision | 0.630 ± 0.102 |
| recall | 0.440 ± 0.041 |

The weights are not here. They are in `local-run/missing-runs/results/` on the machine that ran it.
