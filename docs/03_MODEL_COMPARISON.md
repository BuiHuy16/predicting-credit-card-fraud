# ML/DL Model Comparison and INT-02 Selection

> This is the INT-02 probability-ensemble baseline snapshot. The later
> feature/rank-averaging optimization supersedes its selected candidate; see
> [`experiments/comparison/summary.md`](../experiments/comparison/summary.md)
> and [`experiments/comparison/optimized_submission_manifest.json`](../experiments/comparison/optimized_submission_manifest.json).

**Run date:** 30/11/2026  
**Validation split:** `stratified-holdout-v1-seed42-val20-34abc885ee94`  
**Validation rows:** 139,992 (2,338 fraud)  
**Primary metric:** ROC-AUC  
**Secondary metric:** average precision, reported as PR-AUC

## Verification

The five newly generated ML validation files and all five existing DL validation files were checked against `experiments/validation/validation_ids_seed42.csv` and labels loaded from `datasets/raw/train.csv`. All had the same ordered IDs, target labels, and `split_id`; probabilities were finite and in `[0, 1]`. ML metrics recomputed from predictions matched their run manifests. Test prediction files for the five new ML runs matched the 299,984 sample-submission IDs in order.

The ML runs use the existing `configs/ml.yaml` pipeline and new timestamped run IDs. DL checkpoints and preprocessors were reused, not retrained. The former tracked comparison metadata refers to older ML artifacts that were unavailable; the table below uses the newly generated predictions and recomputed metrics.

## Individual model results

| Family | Run | ROC-AUC | PR-AUC |
|---|---|---:|---:|
| ML | `20261130_183832_logistic_regression_seed42` | 0.939222 | 0.473676 |
| ML | `20261130_183917_random_forest_seed42` | 0.924625 | 0.357432 |
| ML | `20261130_183951_xgboost_seed42` | **0.942850** | 0.488621 |
| ML | `20261130_184010_lightgbm_seed42` | 0.942481 | 0.487108 |
| ML | `20261130_184059_catboost_seed42` | 0.942661 | **0.492784** |
| DL | `dl_mlp_seed42_baseline_v1` | 0.922535 | 0.425522 |
| DL | `dl_mlp_seed42_baseline_v2` | 0.940256 | 0.478447 |
| DL | `dl_mlp_seed42_tune_dropout030_v2` | 0.940269 | 0.478175 |
| DL | `dl_mlp_seed42_tune_lr0005_v2` | 0.940281 | 0.479217 |
| DL | `dl_mlp_seed42_tune_posweight_v2` | 0.939942 | 0.476999 |

## Ensemble search and selection

The final search used the existing validation predictions for XGBoost,
CatBoost, LightGBM, and the best individual MLP run by ROC-AUC
(`dl_mlp_seed42_tune_lr0005_v2`). All component predictions had the same
ordered validation IDs and labels. A positive-weight simplex grid with
0.05 increments tested **969 combinations**, requiring every component to
have a positive weight.

| Candidate | ROC-AUC | PR-AUC | Decision |
|---|---:|---:|---|
| XGBoost `20261130_183951_xgboost_seed42` | 0.942850 | 0.488621 | Individual baseline |
| 50/50 XGBoost + MLP probability mean | 0.942761 | 0.491238 | Not selected |
| Weighted XGBoost + CatBoost + LightGBM + MLP (40/30/25/5) | **0.943525** | 0.494312 | **Selected** |

The selected combination is the highest-ROC-AUC ML+DL blend in the tested grid.
Each of the three ML components and the MLP has a positive weight. Weights sum
to 1.0. PR-AUC is reported as the secondary metric.

## Final candidate submission

- File: `outputs/submissions/final_submission_ml_dl_ensemble.csv`
- Uses the selected weights on existing ML test prediction files and test
  probabilities inferred in memory from the existing MLP checkpoint and
  preprocessor. No model was retrained and no intermediate single-model
  submission was written.
- Verified after saving: exact columns `id,is_fraud`; 299,984 rows; unique, non-null IDs in exact test/sample order; finite probabilities in `[0,1]`; probabilities are the selected weighted combination of component test predictions.
- Weights: XGBoost `0.40`, CatBoost `0.30`, LightGBM `0.25`, MLP `0.05`.
- SHA-256: `6fdde1e91737bcb13ec6b6fb8d35a8f773713c68241710d7c533962cf4f2550c`
- Model and submission artifacts are local generated files excluded by `.gitignore`. Run manifest, comparison CSV and selection manifest are stored under `experiments/`.

No Kaggle upload or Kaggle score is claimed.

Structured evidence:

- [`experiments/comparison/int02_model_comparison.csv`](../experiments/comparison/int02_model_comparison.csv)
- [`experiments/comparison/int02_final_selection.json`](../experiments/comparison/int02_final_selection.json)
- [`experiments/ml/results.csv`](../experiments/ml/results.csv)
