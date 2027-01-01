# RT-DETR, setup_a_b (S4 in the notebook)

Run `rtdetr_cv_S4_0d818369` of `Code/03_finetune.ipynb`, run locally on an RTX 4080. Settings from `config.yaml`, 5 folds.

## Test photos (28), mean ± std over the 5 fold models

| metric | value |
|---|---|
| mAP50 | 0.467 ± 0.039 |
| mAP50-95 | 0.380 ± 0.041 |
| precision | 0.607 ± 0.094 |
| recall | 0.460 ± 0.038 |

The weights are not here. They are in `local-run/missing-runs/results/` on the machine that ran it.
