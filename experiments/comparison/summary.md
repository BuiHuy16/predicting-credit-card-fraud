# ML vs DL & Ensemble Model Comparison (Seed 42 Validation Split)

## Current final optimization — 30/11/2026

The current candidate uses enhanced-feature XGBoost and LightGBM runs, the
existing CatBoost run, and the existing MLP. For each rank-averaging candidate,
predictions were converted to normalized average ranks `(rank - 1) / (n - 1)`.
A 0.05-step simplex grid tested 969 positive-weight combinations per search.

| Candidate | ROC-AUC | PR-AUC | Weights (XGBoost/CatBoost/LightGBM/MLP) |
|---|---:|---:|---|
| Existing models, weighted rank average | 0.943659 | 0.494794 | 0.30/0.30/0.30/0.10 |
| Enhanced XGBoost/LightGBM, weighted probability average | 0.943809 | 0.495644 | 0.45/0.20/0.30/0.05 |
| **Enhanced XGBoost/LightGBM, weighted rank average (selected)** | **0.944010** | **0.496160** | **0.30/0.30/0.35/0.05** |

Enhanced individual runs: XGBoost `20261130_191040_xgboost_seed42`
(ROC-AUC 0.943388, PR-AUC 0.492438) and LightGBM
`20261130_191111_lightgbm_seed42` (ROC-AUC 0.943060, PR-AUC 0.488550).
The selected validation ROC-AUC exceeds the supplied probability-ensemble
baseline (0.943525). The test submission uses rank averaging with the same
weights and is saved at
`outputs/submissions/final_submission_optimized.csv`.

The extra Kaggle dataset is listed as CC0 and synthetic; competition rules
permit qualifying public external data. Course-specific permission was not
available in the repository, so the dataset was not used. No Public Leaderboard
score was used for model selection.

> **Historical snapshot:** these ensemble figures were computed using older ML prediction files that are not present in the current workspace. For the verified 30/11/2026 reruns, checked validation IDs/labels and final candidate selection, see [`docs/03_MODEL_COMPARISON.md`](../../docs/03_MODEL_COMPARISON.md) and `ensemble_model_comparison.csv`. Do not treat this snapshot as a reproducible current result.

- **Validation Split:** `stratified-holdout-v1-seed42-val20-34abc885ee94` (139,992 rows, 2,338 fraud positives)
- **Primary Metric:** ROC-AUC | **Secondary Metric:** PR-AUC
- **Ensemble Method:** Percentile Rank Averaging (`[0, 1]`) with non-negative simplex weight optimization (`sum(w) = 1`)

## 1. Overall Leaderboard

| Rank | Run ID | Family | Stage | Model | ROC-AUC | PR-AUC |
|---:|---|---|---|---|---:|---:|
| 1 | `ensemble_rank_avg_ml_dl` | Ensemble | ensemble_ml_dl | RankAveraging | 0.943886 | 0.496380 |
| 2 | `ensemble_rank_avg_ml_only` | Ensemble | ensemble_ml_only | RankAveraging | 0.943882 | 0.496363 |
| 3 | `20261123_174806_catboost_seed42` | ML | ml_round1 | catboost | 0.943224 | 0.491744 |
| 4 | `20261123_203521_xgboost_seed42` | ML | ml_round2 | xgboost | 0.943026 | 0.489072 |
| 5 | `20261123_204843_catboost_seed42` | ML | ml_round2 | catboost | 0.942758 | 0.492996 |
| 6 | `20261123_203310_lightgbm_seed42` | ML | ml_round2 | lightgbm | 0.942481 | 0.487108 |
| 7 | `20261123_174640_xgboost_seed42` | ML | ml_round1 | xgboost | 0.940691 | 0.471981 |
| 8 | `dl_mlp_seed42_tune_lr0005_v2` | DL | dl_mlp | FraudMLP | 0.940281 | 0.479217 |
| 9 | `dl_mlp_seed42_tune_dropout030_v2` | DL | dl_mlp | FraudMLP | 0.940269 | 0.478175 |
| 10 | `dl_mlp_seed42_baseline_v2` | DL | dl_mlp | FraudMLP | 0.940256 | 0.478447 |
| 11 | `dl_mlp_seed42_tune_posweight_v2` | DL | dl_mlp | FraudMLP | 0.939942 | 0.476999 |
| 12 | `20261130_120112_logistic_regression_seed42` | ML | ml_round2 | logistic_regression | 0.939222 | 0.473676 |
| 13 | `20261123_174008_logistic_regression_seed42` | ML | ml_round1 | logistic_regression | 0.938950 | 0.472556 |
| 14 | `20261130_120231_random_forest_seed42` | ML | ml_round2 | random_forest | 0.924625 | 0.357432 |
| 15 | `20261123_174122_random_forest_seed42` | ML | ml_round1 | random_forest | 0.923125 | 0.347477 |
| 16 | `dl_mlp_seed42_baseline_v1` | DL | dl_mlp | FraudMLP | 0.922535 | 0.425522 |
| 17 | `20261123_174701_lightgbm_seed42` | ML | ml_round1 | lightgbm | 0.869050 | 0.153792 |

## 2. Ensemble Weights & Cross-Validation Check

### Tổ hợp A: ML-only (5 models)
- **Val ROC-AUC:** `0.943882` | **Val PR-AUC (on rank score):** `0.496363`
- **5-Fold CV OOF ROC-AUC:** `0.943775`
- **Equal-Weight 5-Model ROC-AUC:** `0.943675`

| Model Run ID | Optimal Weight |
|---|---:|
| `20261123_174806_catboost_seed42` | 0.369500 |
| `20261123_203521_xgboost_seed42` | 0.242201 |
| `20261123_204843_catboost_seed42` | 0.197441 |
| `20261123_203310_lightgbm_seed42` | 0.190845 |
| `20261130_120112_logistic_regression_seed42` | 0.000012 |

### Tổ hợp B: ML + DL (6 models)
- **Val ROC-AUC:** `0.943886` | **Val PR-AUC (on rank score):** `0.496380`
- **5-Fold CV OOF ROC-AUC:** `0.943757`
- **Equal-Weight 6-Model ROC-AUC:** `0.943499`
- **MLP (`dl_mlp_seed42_tune_lr0005_v2`) Weight:** `0.039145`

| Model Run ID | Optimal Weight |
|---|---:|
| `20261123_174806_catboost_seed42` | 0.323722 |
| `20261123_203521_xgboost_seed42` | 0.245733 |
| `20261123_204843_catboost_seed42` | 0.184807 |
| `20261123_203310_lightgbm_seed42` | 0.206593 |
| `20261130_120112_logistic_regression_seed42` | 0.000000 |
| `dl_mlp_seed42_tune_lr0005_v2` | 0.039145 |

## 3. CLI Usage for Submissions

```bash
# Export ML-only ensemble (outputs/submissions/submission_ml_ensemble.csv) and comparison tables
python -m src.prediction.ensemble --update-comparison

# Export ML + DL ensemble once DL test CSV is available
python -m src.prediction.ensemble --dl-test-path outputs/submissions/submission_dl_tuned_v2_trial.csv
```
