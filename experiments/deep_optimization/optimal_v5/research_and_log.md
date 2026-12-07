# S6E11 Optimal V5 — Round 18 onward

Date: 1 December 2026 (Asia/Saigon). Current branch at start:
`feature/optimal_v2`. Baseline Optimal V4: Public ROC-AUC **0.94978**
(reported by user), OOF **0.949976**, fixed holdout **0.946940**.
Public scores are context only and are not used to select a candidate.

## Prior evidence and research

Read V1–V4 configs, manifests, metrics and research logs. Rounds 1–17 had
already tested raw and digit-target-encoded shallow XGBoost, LightGBM,
CatBoost, multi-seed XGBoost, EBM, linear models and a small MLP. V4's EBM
was the strongest new standalone model (0.950001 OOF, 0.946944 holdout);
its 20% rank blend with V2 gained 0.000377 OOF and 0.000216 holdout over V2.

Public S6E11 research:

- [RealMLP + board model notebook](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95531) reports Public 0.95687 but lists external OOF banks and pinned model artifacts as inputs. The score is not evidence that RealMLP alone reaches that level.
- [Shallow tree stack](https://www.kaggle.com/code/alexchilton/credit-card-fraud-lb-0-9524-shallow-tree-stack) reports Public above 0.95 with original data, digit CNN, TabPFN and language-model artifacts. These inputs are excluded here.
- [Independent S6E11 repository](https://github.com/IvyRockwell/kaggle-s6e11-credit-card-fraud) found additive shallow LightGBM and its depth-2 blend useful, but its Public result was 0.94810. Its tests also found small effects for ordinary interactions and a capacity penalty for deeper trees. EBM already explores an additive model on this protocol.
- [PyTabKit documentation](https://pytabkit.readthedocs.io/en/latest/models/01_sklearn_interfaces.html) describes RealMLP with automatic numerical preprocessing and fold-local fit. This motivates a direct competition-only model screen.

No external dataset or predictions were imported. The competition's unknown
synthetic generation process limits claims about precise signal mechanisms.

An additional [xRFM implementation](https://github.com/dmbeaglehole/xRFM)
provides a kernel feature learning method with recursive partitioning. This
is a distinct inductive bias from the tree, EBM, linear and MLP models tried
earlier, so it motivated a single-fold competition-only screen in Round 22.

## Round 18 — RealMLP

Screening a pre-tuned tabular neural model with 20 epochs and automatic
fold-local preprocessing on the 24 competition features. Categorical codes
represent category identity only; labels are never used to construct them.
The first of three planned screen folds completed in **317.0 s** on CPU:
RealMLP ROC-AUC **0.942090**, PR-AUC **0.496438**. On exactly the same
186,656 rows, frozen V4 gave ROC-AUC **0.949202**, PR-AUC **0.527289**.
Adding 10% of RealMLP ranks decreased V4 fold ROC-AUC to **0.949180**;
20% decreased it further to **0.949005**. Two remaining screen folds and
the final five-fold training were not justified by this large deficit and
training cost. The fold-0 prediction artifact and runtime are retained.

## Round 19 — cross-fitted logit stacking

Combined frozen V2, EBM, logistic and MLP OOF streams. The meta Logistic
Regression is fit on 4/5 of the OOF rows and evaluated on the excluded fifth,
repeated five times. The frozen V4 baseline is compared on identical rows.

| Candidate | OOF ROC-AUC | OOF PR-AUC | Holdout ROC-AUC | Holdout PR-AUC |
|---|---:|---:|---:|---:|
| V4 baseline | 0.949976 | 0.526992 | 0.946940 | 0.511701 |
| Cross-fitted stack | 0.950294 | 0.528467 | 0.947018 | 0.513555 |

OOF gain: +0.000319, positive on 5/5 original folds. Holdout gain:
+0.000079. A stratified paired bootstrap with 120 replicates gave OOF 95%
CI [+0.000188, +0.000467], but holdout 95% CI
[-0.000134, +0.000369]. Holdout does not establish a reliable gain.

## Round 20 — alternate meta folds

Repeated the same fixed logistic meta configuration with meta-fold seed 2026
while preserving the existing base-model OOF predictions. OOF ROC-AUC was
0.950338, gain +0.000362 against V4, positive in 4/5 reassigned folds. This
checks meta-fold sensitivity only, not independent base-model refits.

## Decision after Round 20

The cross-fitted stack is not eligible for a V5 submission because its
holdout gain is below the conservative 0.0002 guard and its holdout bootstrap
interval includes zero. The holdout has already been examined during earlier
rounds, so tiny gains are especially vulnerable to selection bias. RealMLP
had a substantial deficit to V4 on the same screen fold. Neither candidate
provides credible evidence of a gain likely to overcome the 0.00022 Public
gap at that point. No V5 submission had been created.

## Round 21 — focused OOF residual audit

Using Round 19 cross-fitted OOF probabilities, inspected amount/balance and
velocity×risk deciles, amount cents, risk and velocity deciles, and selected
authentication and device interactions. The largest standardized group
residual among groups with at least 1,000 rows was only |z|≈2.2 (one cent
value) across many inspected groups. No broad, stable residual pattern emerged
to justify another target-encoded interaction. See `round21_residual_audit.json`.

## Round 22 — xRFM screen

Started a default recursive feature machine on the same first 3-fold screen
split as RealMLP, with a 300-second fit cap. This model uses only competition
data and fold-local preprocessing. The first attempt found a missing optional
`xrfm` dependency; after installing it, the CPU screen terminated without
producing valid predictions. It is recorded as **inconclusive due to runtime
resources**, not as a negative model-quality result. No follow-on training
was warranted without a trustworthy screen score.

## Round 23 — piecewise-linear LightGBM, raw features

[LightGBM's official documentation](https://lightgbm.readthedocs.io/en/stable/Parameters.html)
describes `linear_tree=true`: ordinary tree splits but a linear model in
each leaf, which could smooth within-leaf ordering. On the first 3-fold
screen fold, raw-feature model ROC-AUC was **0.942670** (PR-AUC 0.499622),
versus frozen V4's **0.949202** (PR-AUC 0.527289) on identical rows.
A fixed 10% rank blend reduced AUC to **0.949096**. The raw view was dropped.

## Round 24 — piecewise-linear LightGBM with fold-local digit encoding

Retained the same model settings and supplied the leakage-safe precision
digit encoding from V4. Every outer training fold obtains target encodings
from five inner folds; the validation fold sees a map fit only on outer
training labels. Three screen folds (seed 2026) produced standalone OOF
ROC-AUC **0.947924** and fixed 90% V4 + 10% linear-tree rank blend
**0.950077**, versus V4 **0.949976**. Gain **+0.000101**; each screen fold
was positive (+0.000045, +0.000140, +0.000124). The gain was small, but
the common direction and low fit cost justified shared-fold confirmation.

## Round 25 — shared five-fold confirmation

Trained the Round 24 pipeline on V4's exact five folds. Encodings, scaler,
categorical mapping and model were fit separately in each outer fold. Each
fold saved its model, encoding maps, OOF, holdout and test predictions.
Total preprocessing plus training time: **416.7 s**.

| Candidate | OOF ROC-AUC | OOF PR-AUC | Holdout ROC-AUC | Holdout PR-AUC |
|---|---:|---:|---:|---:|
| V4 frozen | 0.949976 | 0.526992 | 0.946940 | 0.511701 |
| Linear tree alone | 0.948084 | 0.514424 | 0.944470 | 0.498166 |
| 90% V4 + 10% linear tree, rank | 0.950033 | 0.527138 | 0.946900 | 0.511465 |
| Round 19 stack | 0.950294 | 0.528467 | 0.947018 | 0.513555 |
| 90% stack + 10% linear tree, rank | 0.950290 | 0.528319 | 0.946944 | 0.513066 |

The V4 blend gained only **0.000058 OOF ROC-AUC** and lost **0.000040
holdout ROC-AUC**. The stack blend was worse than the stack on both OOF
and holdout. This is a concrete example of why the positive 3-fold screen
was insufficient evidence. Neither fixed blend passed the V5 guard.

## Final decision

No candidate showed a sufficiently large and stable improvement over V4.
Round 19's stack gained OOF AUC but had only +0.000079 holdout AUC, with a
paired bootstrap interval crossing zero. Round 25 did not preserve its
screen improvement on holdout. This holdout has been used repeatedly across
earlier rounds, increasing selection bias; a tiny gain cannot justify a
new submission. **No `final_submission_optimal_v5.csv` was created and no
Kaggle upload was made.** The existing V4 submission remains the best
defensible deliverable. Public ROC-AUC >0.95000 is unverified.

## Export after user instruction

The user explicitly requested a submission from the frozen Round 19 stack. The saved test predictions were exported without refitting, tuning or a new experiment. This supersedes the earlier decision not to issue a V5 file. The holdout gain is +0.000079 ROC-AUC and its paired bootstrap 95% interval [-0.000134, +0.000369] includes zero; the improvement is not statistically established. No Kaggle upload occurred.
