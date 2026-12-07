# S6E11 Optimal V3: rounds 10–13

Date: 30 November 2026. Branch: `feature/optimal_v1`. Starting point: Optimal V2 Public ROC-AUC **0.94970** (user reported), OOF **0.949599**, holdout **0.946724**. Public score was not used to choose models or weights. No external data was used.

## Round 10 — OOF residual analysis

Reconstructed V2 OOF predictions from saved fold artifacts, aligned to the protocol training IDs. Of 9,351 fraud rows, 2,568 scored below the global 95th score percentile. Within `No Authentication`, fraud rate was 6.44%, while the model's within-group ROC-AUC was 0.9350. This motivated target encoding of risk/velocity digit prefixes crossed with `auth_method`. Full subgroup metrics and counts are in `round10_residual.json`.

The numeric source values have roughly one decimal place for risk and velocity; precision features use tenths, integer last digit, and three-digit prefix at 0.1 resolution. A third decimal would have been constant and was not used.

## Rounds 11–12 — candidate screen on a different split

Three stratified folds with seed 2026 screened precision XGBoost, CatBoost, LightGBM and two XGBoost seeds. All target encoding was learned inside each outer fold with five inner folds. The LightGBM configuration matched an Optimal V2 screen, so its existing OOF artifact was reused. An initially started duplicate LightGBM run was stopped after two folds; it contributed no result to selection.

| Candidate | 3-fold OOF ROC-AUC | V2 + candidate probability blend ROC-AUC |
|---|---:|---:|
| Precision XGBoost | 0.948235 | 0.949889 at 30% candidate |
| LightGBM combined (reused) | 0.948438 | 0.949751 at 30% |
| CatBoost combined | 0.947097 | 0.949661 at 20% |
| XGBoost seed 17 | 0.949114 | 0.949942 at 30% |
| XGBoost seed 73 | 0.949171 | 0.949967 at 30% |

The 3-fold V2 comparison vector was its saved 5-fold OOF prediction on the same rows, not a newly trained 3-fold V2 model. Both are out-of-fold, but the outer fold assignments differ. The screen is directional; final decisions use shared 5-fold predictions. CatBoost and LightGBM were dropped after their weaker blend contribution. See `rounds11_12_screen.json` and `round12_screen_blends.json`.

## Round 13 — five-fold confirmation

Precision XGBoost and seeds 17/73 were trained on the same five folds as V2. Eight fixed probability/rank blends were evaluated. A candidate had to gain at least 0.0001 OOF ROC-AUC, improve at least 4/5 folds, and exceed V2 holdout ROC-AUC. The holdout served as a guard, not a weight search.

| Candidate | OOF ROC-AUC | Holdout ROC-AUC | Holdout PR-AUC | Positive folds |
|---|---:|---:|---:|---:|
| Optimal V2 | 0.949599 | 0.946724 | 0.509922 | — |
| V2 70% + precision 30%, probability | 0.949736 | 0.946814 | 0.510395 | 4/5 |
| V2 60% + precision 20% + seed 73 20% | 0.949725 | 0.946789 | 0.510581 | 4/5 |
| **V2 80% + precision 20%, rank** | **0.949737** | **0.946788** | **0.510320** | **5/5** |

The rank blend was selected by OOF ROC-AUC among candidates passing the fold gate. Relative to V2 it adds **0.000138 OOF ROC-AUC**, **0.000064 holdout ROC-AUC**, and **0.000397 holdout PR-AUC**. The holdout gain is small, and this holdout has been examined in earlier rounds; the gain may be within sampling noise. The alternative 3-fold screen and the 5/5 fold direction support the candidate, but only a Kaggle submission can establish its Public score.

One submission was exported: `outputs/submissions/final_submission_optimal_v3.csv`. The goal Public ROC-AUC >0.95000 is not yet verified. `final_manifest.json` records every fold score, time, artifact and blend metric; `config.yaml` fixes the feature and selection settings. Large fold models and prediction arrays are retained locally and ignored by Git. No upload was performed.

Training time summed to 1,052.71 seconds for final five-fold fits and 380.01 seconds for the new three-fold screens (23 minutes 53 seconds combined); the reused LightGBM artifact adds no training time here. The final CSV was independently reconstructed from the saved fold test predictions, checked against the sample submission IDs, and matched its SHA-256 manifest hash.
