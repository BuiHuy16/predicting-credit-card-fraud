# S6E11 deep optimization, 30 November 2026

## Sources checked

- [Official S6E11 overview](https://www.kaggle.com/competitions/playground-series-s6e11/overview/abstract): ROC-AUC, `is_fraud`, and a synthetic Playground dataset. The page does not disclose the exact generation algorithm. Its stated deadline is 30 November 2026, 23:59 UTC.
- [Alex Chilton's S6E11 notebook](https://www.kaggle.com/code/alexchilton/credit-card-fraud-lb-0-9550-shallow-tree-stack): Kaggle displays a Public score above 0.950, but the visible notebook also lists the original 2026 dataset, digit CNN, TabPFN, and a target-first language model as inputs. Therefore its score cannot be attributed to shallow trees alone. We tested only a local shallow-tree hypothesis and did not import those external predictions.
- [Public S6E11 XGBoost project](https://github.com/mrjohnsonsea/playground-series-s6e11): reports 0.9472 five-fold tuning score with depth 3, learning rate about 0.044, roughly 1,300 estimators and `scale_pos_weight` around 2.3. We tested this configuration on the local protocol partition.
- [Public original-data project](https://github.com/jamesaycheese/kaggle-credit-card-fraud): identifies Udit Jain's 20,000-row Credit Card Fraud Detection 2026 as the source dataset and reports only a small gain from original-data lookup features. This is the relevant original dataset, distinct from the unrelated 100,000-row dataset with a similar title.
- [Udit Jain's dataset](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026): publicly listed as 20,000 transactions with roughly 1.7% fraud. The repository contains no course rubric permitting external data. No external rows or labels were used.
- [Kaggle S6E11 writeup indexed under an S6E10 URL](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/s6e10-champion-orthogonal-stacking) discusses amount cent endings and ratios, but its page URL/title mismatch makes attribution uncertain. We treated the feature ideas as hypotheses only; our own CV and train distribution determined whether to keep them.
- [S6E11 feature notebook](https://www.kaggle.com/code/hittmg/261114playground-s6e11day2-fe) is a competition notebook about digit-derived features. Its full code was not retrievable from the public page in this environment, so our digit extraction and fold-local target encoding are an independent implementation, not a claimed reproduction of that notebook.

## Local data and hypothesis checks

The fixed protocol holdout was left untouched during screening. On 559,968 training rows, amounts ending in `.00` had fraud rate 2.032%, `.99` had 1.464%, and other endings had 1.668%. The claim that both `.00` and `.99` strongly indicate fraud did not reproduce here. Domain/cents features lowered shallow LightGBM CV compared with the same raw-feature model at depths 1 and 2. The exact synthetic generation method remains unknown; no transaction timestamp or account identifier suitable for group/time splitting is present in this competition schema.

## Experiment ledger

| Round | Hypothesis | Best relevant internal result | Action |
|---|---:|---:|---|
| 1: 3-fold screening | LightGBM stumps/depth 2, raw vs cent/ratio features | depth 2 raw 0.945318 OOF ROC-AUC; domain depth 3 0.945904 | Retain domain depth 3 for blend test |
| 2: 3-fold focused | LightGBM depths 3/4, ratios, native CatBoost | depth 4 raw plus prior blend: 0.946912 OOF | Train 5 folds; CatBoost and ratios had no ensemble benefit |
| 2: five-fold holdout | Prior ML/DL ensemble with shallow LightGBM | 0.944001 holdout ROC-AUC, 0.497084 PR-AUC | Better than prior probability CV, below prior optimized rank by 0.000008 |
| 3: 3-fold focused | Shallow XGBoost from public configuration | raw depth 3: 0.947187 OOF; 40% blend: 0.947585 | Train 5 folds; engineered feature version was weaker |
| 3: five-fold holdout | XGBoost depth 3 plus prior ML/DL and LightGBM depth 4 | 0.944460 holdout ROC-AUC, 0.500012 PR-AUC | Best local result; +0.000451 over optimized rank baseline on same holdout |
| 4: 3-fold focused | XGBoost depth 2 vs depth 3 without class weight | Best new model 0.947276 OOF; blend 0.947497 | Below round 3 blend 0.947585 in the comparable 3-fold screen; no further holdout selection |
| 5: digit target encoding | 9 digit keys of amount, velocity and merchant risk, inner 5-fold encoding | 0.947757 3-fold OOF; 0.948300 5-fold ensemble OOF | Blend held out at 0.945064 ROC-AUC, 0.504868 PR-AUC |
| 6: extended digit encoding | Add hours since last transaction, distance and balance | 0.948453 3-fold OOF; 0.948943 selected 5-fold ensemble OOF | Best selected holdout 0.945997 ROC-AUC, 0.508393 PR-AUC |

Round 4 results are stored in `round4_results.json`; rounds 5 and 6 are in their own manifests. The Public goal of 0.95000 cannot be verified without user submission, and the historical Public scores are not used to tune this run. The selected round 6 blend retains MLP at an effective 1% weight through the prior ML/DL component. The 0.945997 holdout ROC-AUC is 0.001987 above the previous optimized-rank baseline on the same holdout, but is not an estimate of its Public score.

Summed training time for all screens and final fold fits in rounds 1–6 was 1,212.37 seconds (20 minutes 12 seconds). This excludes data loading, validation, analysis, and file writing. The final submission is `outputs/submissions/final_submission_optimal_v1_round6.csv`, independently reconstructed from fold test predictions and checked against the manifest hash. The repository test suite passed: 23 tests plus 3 subtests. No Kaggle upload occurred.

All experiment configurations and per-fold scores are in the JSON files in this directory. Model artifacts and fold predictions use the same directory; large binary files are ignored by Git but retained locally. The training entry point is `python -m src.training.deep_optimal_v1 <stage>`.
