# S6E11 optimization after Round 6

Date: 30 November 2026. Branch: `feature/optimal_v1`. No external data and no Kaggle upload.

## Starting point

Round 6: Public ROC-AUC 0.94951 (reported by user), OOF ROC-AUC 0.948943, holdout ROC-AUC 0.945997. The Public score was never used for model selection or weight tuning. Existing five-fold predictions and the Round 6 submission supplied the frozen baseline component.

## Round 7: numeric signal audit on protocol training rows

Single-feature AUCs were 0.749903 for `merchant_risk_score`, 0.712591 for `velocity_score`, 0.710328 for `cvv_retry_count`, 0.627159 for `customer_age`, and 0.622630 for `txn_count_last_24h`. `time_of_day_hour` was 0.500476. This motivated adding CVV retries, age, 24-hour transaction count and prior disputes to digit target encoding. Full results: `round7_feature_strength.json`.

## Round 8: 3-fold screening

All target encodings used five inner stratified folds inside each outer training fold. Outer validation labels were never used to fit encodings or preprocessing. Three digit × original-feature keys were tested: merchant-risk prefix × CVV retries, velocity prefix × new-merchant flag, and amount prefix × merchant category.

| Model and feature set | OOF ROC-AUC | OOF PR-AUC |
|---|---:|---:|
| Numeric extended, XGBoost depth 3 | 0.949092 | 0.521148 |
| Interactions alone, XGBoost depth 3 | 0.947722 | 0.516343 |
| Combined, XGBoost depth 3 | 0.948439 | 0.518747 |
| Combined, XGBoost depth 2 | 0.948968 | 0.520455 |
| Combined, XGBoost depth 4 | 0.947043 | 0.512454 |
| Combined, LightGBM depth 3 | 0.948438 | 0.515746 |

The best fixed screening blend was 50% numeric-extended depth 3 + 50% combined depth 2 at 0.949429 OOF ROC-AUC. LightGBM did not add enough in the same screening comparison; CatBoost was not retrained because its native-categorical run in the previous optimization was weaker and there was no stronger signal to justify another expensive fit. See `rounds7_8_screen.json` and `screen_blends.json`.

## Round 9: five-fold confirmation and one final submission

The two selected XGBoost pipelines were refit on the shared five folds. Among five fixed blends, OOF ROC-AUC selected 40% numeric-extended depth 3 + 40% combined depth 2 + 20% Round 6. The Round 6 component retains MLP with effective weight 0.2%.

| Candidate | OOF ROC-AUC | OOF PR-AUC | Holdout ROC-AUC | Holdout PR-AUC |
|---|---:|---:|---:|---:|
| Round 6 | 0.948943 | 0.522384 | 0.945997 | 0.508393 |
| New models 50/50 | 0.949520 | 0.524445 | 0.946687 | 0.509247 |
| **Selected 40/40/20** | **0.949599** | **0.525124** | **0.946724** | **0.509922** |

Improvement over Round 6: **+0.000656 OOF ROC-AUC**, **+0.000727 holdout ROC-AUC** and **+0.001529 holdout PR-AUC**. The holdout was used as a single guard after OOF selection; it was not used to tune the weights. This run adds another model-selection round to a holdout that prior rounds have already examined, so holdout optimism remains a limitation.

The sole exported submission for this optimization is `outputs/submissions/final_submission_optimal_v2.csv`. It has 299,984 rows. The final Public ROC-AUC is unknown until the user submits it; the target of >0.95000 cannot be claimed from local metrics. The summed five-fold training time was 341.68 seconds; 3-fold screening added approximately 469.26 seconds. Full parameters, fold metrics, paths and hash are in `config.yaml` and `final_manifest.json`. Large fold models and prediction arrays are saved locally and ignored by Git.
