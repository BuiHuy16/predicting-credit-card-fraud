"""Bootstrap ghép cặp, phân tầng để so vòng 19 với lựa chọn V4 đã cố định."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from src.training.optimal_v3 import collect_old

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "experiments" / "deep_optimization" / "optimal_v4"
OUT = ROOT / "experiments" / "deep_optimization" / "optimal_v5"


def rank(x):
    return rankdata(x, method="average") / len(x)


# Bootstrap theo hàng để ước lượng biến động của chênh ROC-AUC.
def boot(y, a, b, seed, reps=120):
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    deltas = np.empty(reps)
    for i in range(reps):
        ix = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        deltas[i] = roc_auc_score(y[ix], b[ix]) - roc_auc_score(y[ix], a[ix])
    return {"point_delta": float(roc_auc_score(y, b)-roc_auc_score(y, a)),
            "ci95_percentile": np.quantile(deltas, [0.025, .975]).tolist(),
            "fraction_positive": float(np.mean(deltas > 0)), "replicates": reps}


# So mức tăng stacking kèm độ bất định thống kê.
def main():
    with np.load(V4 / "ebm_predictions.npz") as f:
        ebm = {k:f[k].copy() for k in f.files}
    with np.load(OUT / "round19_stack_predictions.npz") as f:
        stack = {k:f[k].copy() for k in f.files}
    if not np.array_equal(ebm["train_ids"], stack["train_ids"]):
        raise ValueError("Train IDs mismatch")
    if not np.array_equal(ebm["holdout_ids"], stack["holdout_ids"]):
        raise ValueError("Holdout IDs mismatch")
    v2_oof, v2_holdout, _ = collect_old(ebm["y"], ebm["train_ids"])
    baseline_oof = .8*rank(v2_oof)+.2*rank(ebm["oof"])
    baseline_holdout = .8*rank(v2_holdout)+.2*rank(ebm["holdout"])
    result = {"round": 19, "comparison": "stack minus frozen V4 rank ensemble",
              "oof": boot(ebm["y"], baseline_oof, stack["oof"], 1919),
              "holdout": boot(ebm["holdout_y"], baseline_holdout, stack["holdout"], 1920)}
    (OUT / "round19_significance.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
