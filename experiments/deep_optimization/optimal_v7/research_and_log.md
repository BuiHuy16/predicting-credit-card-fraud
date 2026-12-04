# Optimal V7 — Round 27

Baseline: Optimal V6 Public ROC-AUC **0.95017**, as reported by the user.

## EBM memory diagnosis and refit

V6 failed its system RAM guard at 86.5% on EBM fold 0 while process RSS was
about 1.84 GiB. The machine's baseline system usage was already roughly 74–75%.
An initial V7 attempt that retained both validation and test matrices and used
categorical dtype reached 85.3% and 2.08 GiB RSS, and was stopped safely.
Using only the test matrix for final refit, releasing intermediate tables, and
fitting with one EBM worker allowed all five folds to finish below the guard.
The V4 model settings, features, fold-local preprocessing and target encoding
were retained. Fold fit times: 107.14, 96.84, 88.62, 100.70, and 94.60 s
(approximately 488 s total). Each fold used 559,968 labeled training rows.

## Leave-One-Out encoding screen

Compared smoothed leave-one-out encoding (smoothing 30, minimum support 20)
with the existing inner-fold digit target encoding in the same numeric-extended
XGBoost architecture and five old-protocol folds. Training rows excluded their
own label from the encoding; outer validation and holdout mappings used only
the corresponding outer training rows. No external data.

| Encoding | OOF ROC-AUC | OOF PR-AUC | Old holdout ROC-AUC | Old holdout PR-AUC |
|---|---:|---:|---:|---:|
| Existing digit encoding | 0.949210 | 0.522211 | 0.946455 | 0.508920 |
| Leave-One-Out | 0.789398 | 0.070637 | 0.780965 | 0.068068 |

Leave-One-Out was rejected. For low-support groups, exclusion of a row's own
label creates an adverse train/validation relationship even with smoothing.

## EBM capacity screen

Three small, motivated variants were compared with V4 EBM on the identical
old-protocol fold 0. These are screens, not full OOF evidence, and none was
selected for final refit.

| EBM setting | Fold 0 ROC-AUC | Fold 0 PR-AUC |
|---|---:|---:|
| V4: max_bins 128, interactions 8, rate 0.03 | 0.948780 | 0.518492 |
| max_bins 64 | 0.948645 | 0.519044 |
| interactions 4 | 0.948465 | 0.517606 |
| learning rate 0.05 | 0.948691 | 0.518131 |

## Final choice and limits

V7 uses five-fold full-data EBM test predictions with V6's already full-data
XGBoost components and frozen prior ML/DL test predictions. V4's ensemble
structure and weights are unchanged. This is a partial refit because the
prior ML/DL component remains frozen; its effective V2 probability weight is
4% before the V4 rank blend. Additional ML/DL refit was not justified by its
small weight, training cost, and the absence of evidence that it would improve
the frozen ensemble.

The old holdout is contained in the full-data EBM and XGBoost training folds.
It was never used to evaluate those refits or to choose a V7 output. There is
no honest local V7 ROC-AUC or PR-AUC estimate; Public score remains unknown
without a Kaggle submission. No Kaggle upload, commit, or push was made.

Exported only `outputs/submissions/final_submission_optimal_v7.csv`: 299,984
rows, schema `id,is_fraud`, unique IDs in sample submission order, finite
predictions in [0.00000600032, 1]. SHA-256:
`2213137e2765ed9cc11b18125e2c41cdadaf4fcf7e240db86f57161f19f1f79e`.
