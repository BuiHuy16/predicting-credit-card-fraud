# Final S6E11 shared-fold ensemble

Five shared stratified folds (seed 42) were trained inside the protocol's 559,968-row training partition. The unchanged 139,992-row holdout supplies the fair comparison with earlier runs. Each tree pipeline fit feature engineering, target encoding, and preprocessing inside its fold; the MLP fit its preprocessing inside each fold. Logistic stacking used cross-fitted OOF predictions for its OOF score.

| Candidate | OOF ROC-AUC | OOF PR-AUC | Holdout ROC-AUC | Holdout PR-AUC |
|---|---:|---:|---:|---:|
| Probability average | 0.946585 | 0.508270 | 0.943705 | 0.496107 |
| Rank average | 0.946629 | 0.508026 | **0.943855** | **0.496070** |
| Logistic stack | 0.944784 | 0.507522 | 0.943498 | 0.495522 |
| Prior optimized rank (same holdout) | — | — | 0.944010 | 0.496158 |
| Prior probability baseline (same holdout) | — | — | 0.943525 | — |

Rank average won among the new CV candidates. Its holdout ROC-AUC is 0.000155 below the previous optimized rank ensemble, so this run does not establish an improvement over the strongest local baseline. The new submission has no Kaggle Public score; the prior Public scores (probability 0.94678, rank 0.94658) are separate from these holdout metrics.

Training summed to 629.49 seconds across 20 models; end-to-end wall time was 637.94 seconds (10 minutes 38 seconds). The output is `outputs/submissions/final_submission_cv_ensemble.csv` with 299,984 rows. Schema, ID order, uniqueness, probability range, and reconstruction from averaged fold predictions were verified. No Kaggle upload was performed.

See `config.yaml` for fixed parameters, `manifest.json` for per-fold times, metrics, weights, hashes and paths, and `aggregate_predictions.npz` for OOF and mean holdout/test predictions.
