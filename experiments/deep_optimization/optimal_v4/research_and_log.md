# S6E11 Optimal V4: rounds 14+

Starting point: Optimal V2, with reported Public ROC-AUC 0.94970, OOF ROC-AUC
0.949599, and shared holdout ROC-AUC 0.946724. Optimal V3's reported Public
score was 0.94957. Public scores are context only and are not used for model
selection. No external data is used.

## Reused evidence

- The V1, V2, and V3 research logs and final manifests were read before this run.
- V2's five-fold predictions and the exact protocol holdout were reused. The
  baseline was reconstructed from saved predictions and checked against the
  existing V2 submission and its validation metrics; no prior model was trained
  again.
- Precision digit target encodings and their risk/velocity-by-authentication
  interactions reuse the leakage-safe outer-fold/inner-fold implementation
  developed before Round 14.
- No old checkpoint, model artifact, submission, or external dataset was changed.

## Round 14 — EBM / low-order interactions

Trained a five-fold Explainable Boosting Machine using fold-local precision
digit target encodings, native categorical inputs, and eight selected pairwise
interactions. OOF ROC-AUC was **0.950001** (PR-AUC **0.526761**); shared holdout
ROC-AUC was **0.946944** (PR-AUC **0.513976**). Its fold ROC-AUCs were
0.948780, 0.945138, 0.951819, 0.948728, and 0.955763. The EBM was the strongest
standalone new candidate and complemented V2.

## Round 15 — Logistic regression with digit encodings and interactions

Used scaled numeric features, one-hot categorical features, and the same
leakage-safe digit target encodings/interactions. Logistic Regression converged
in 47–50 iterations across folds with no convergence warnings. OOF ROC-AUC was
**0.946477** (PR-AUC **0.513831**); holdout ROC-AUC was **0.942321** (PR-AUC
**0.496101**). It was not selected as a standalone model.

## Round 16 — MLP with fold-local digit target encodings

Trained the existing 128/64 MLP for 12 epochs on scaled raw and fold-local digit
target-encoded features. OOF ROC-AUC was **0.947169** (PR-AUC **0.508577**);
holdout ROC-AUC was **0.943955** (PR-AUC **0.498214**). It was not selected as
a standalone model.

## Round 17 — V2 integration and candidate selection

Compared fixed probability and percentile-rank blends of V2 with the new
models. The selected candidate is **80% V2 + 20% EBM percentile ranks**:

| Candidate | OOF ROC-AUC | OOF PR-AUC | Holdout ROC-AUC | Holdout PR-AUC |
|---|---:|---:|---:|---:|
| Optimal V2 baseline | 0.949599 | 0.525124 | 0.946724 | 0.509922 |
| V2 80% + EBM 20%, probability | 0.949828 | 0.526850 | 0.946869 | 0.511828 |
| **V2 80% + EBM 20%, rank** | **0.949976** | **0.526992** | **0.946940** | **0.511701** |

The selected rank blend gained **0.000377 OOF ROC-AUC**, **0.000216 holdout
ROC-AUC**, and **0.001778 holdout PR-AUC** versus V2. Fold ROC-AUC deltas were
positive in **5/5 folds**: +0.000528, +0.000324, +0.000326, +0.000331, and
+0.000349. It passed the predeclared OOF/fold/holdout gate.

Created `outputs/submissions/final_submission_optimal_v4.csv` with 299,984 rows.
Its schema and ID order match `sample_submission.csv`; probabilities are finite
and in [0, 1]. Its SHA-256 is recorded in `final_manifest.json`. No Kaggle
upload occurred; the Public score is therefore unknown.

All three prediction sets use the same frozen `split_id`, training IDs,
validation labels, and test ID order. No V1/V2/V3 model was retrained, and no
external data was used. During EBM fitting, Interpret/Joblib emitted
non-fatal Windows `resource_tracker` cleanup `KeyError` traces; all five EBM
fits completed, produced finite predictions, and passed ID/label alignment
checks. The first runner invocation also exposed a missing cache-details field;
the runner was corrected and resumed from the already-saved fold-0 predictions.
