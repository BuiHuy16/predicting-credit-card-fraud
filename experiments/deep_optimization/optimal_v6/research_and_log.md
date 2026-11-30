# Optimal V6 — Round 26

Frozen V4 reconstruction on all 699,960 labeled competition rows. Five outer
stratified folds, seed 42. Every model and fold runs in a separate Python
process, with fold-local preprocessing and nested target encoding. CPU thread
limit is two; the RAM watchdog pauses before writing a fold artifact if system
usage exceeds 85% or process RSS exceeds 6 GiB. Completed folds are reused on
resume. The old protocol holdout is part of training and is never scored or
used to select a configuration.

All 20 XGBoost folds finished: five each for numeric extended depth 3,
combined depth 2, digit6 depth 3, and digit3 depth 3. Each used 559,968
training rows. Summed model-fit times were 567.69, 417.78, 615.88, and
378.02 seconds respectively (1,979.38 seconds total, about 33 minutes).

EBM fold 0 triggered the system RAM guard at 86.5%. Releasing intermediate
tables and reducing EBM to one worker still triggered the guard at 85.8% and
85.2%. No EBM fold artifact was accepted. Its frozen V4 test predictions were
therefore reused. The prior ML/DL test component nested in Round 6 was also
reused as planned. This is a **partial refit**: EBM retains 20% of the V4 rank
blend, while prior ML/DL has effective 4% probability weight inside V2 before
the rank blend. Both reused artifacts were checked against test ID order and
recorded by SHA-256 in the manifest. No external data or Kaggle upload.

The four refitted XGBoost test predictions were averaged over five folds,
then combined with the two frozen components using V4's weights and rank
formula. The sole new submission is
`outputs/submissions/final_submission_optimal_v6.csv`.

The file has 299,984 rows, columns `id,is_fraud`, unique IDs in sample
submission order, finite predictions in [0.0000113339, 1], and SHA-256
`23155ee2807e0bbb93ef1543e6d7a55c544712cce1450400895fd8dca0fccdb2`.
The reference V4 Public ROC-AUC was 0.94978. V6 has no new honest local
ROC-AUC or PR-AUC because its training folds include the former holdout; its
Public score is unknown until an independently authorized submission.
