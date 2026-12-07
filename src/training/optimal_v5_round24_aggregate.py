"""Gom các fold sàng lọc vòng 24 và so với OOF V4 đã cố định."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from src.training.optimal_v3 import collect_old

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "experiments" / "deep_optimization" / "optimal_v4"
OUT = ROOT / "experiments" / "deep_optimization" / "optimal_v5"


def rank(x):
    return rankdata(x, method="average") / len(x)


def metric(y,p):
    return {"roc_auc":float(roc_auc_score(y,p)),
            "pr_auc":float(average_precision_score(y,p))}


# Gộp prediction từng fold rồi so rank blend với V4.
def main():
    with np.load(V4 / "ebm_predictions.npz") as f:
        y = f["y"].copy()
        ids = f["train_ids"].copy()
        ebm = f["oof"].copy()
    v2, _, _ = collect_old(y, ids)
    base = .8*rank(v2)+.2*rank(ebm)
    pred = np.full(len(y), np.nan)
    fold_rows = []
    for fold in range(3):
        with np.load(OUT / f"round24_linear_tree_fold{fold}.npz") as f:
            ix = f["validation_indices"].copy()
            if not np.array_equal(f["validation_ids"], ids[ix]):
                raise ValueError("Screen fold ID mismatch")
            if np.isfinite(pred[ix]).any():
                raise ValueError("Duplicate screen OOF rows")
            p = f["prediction"].copy()
            pred[ix] = p
            blend = .9*rank(base[ix])+.1*rank(p)
            fold_rows.append({"fold":fold, "baseline":metric(y[ix],base[ix]),
                              "candidate":metric(y[ix],p), "blend":metric(y[ix],blend)})
    if not np.isfinite(pred).all():
        raise ValueError("Incomplete screen OOF")
    blend = .9*rank(base)+.1*rank(pred)
    result = {"round":24, "screen_folds":3, "screen_seed":2026,
              "baseline_oof":metric(y,base), "candidate_oof":metric(y,pred),
              "blend_10pct_oof":metric(y,blend),
              "delta_roc_auc":float(roc_auc_score(y,blend)-roc_auc_score(y,base)),
              "positive_folds":sum(row["blend"]["roc_auc"] > row["baseline"]["roc_auc"] for row in fold_rows),
              "folds":fold_rows,
              "caveat":"V4 OOF uses seed42 5 folds; new model screen uses seed2026 3 folds. Each row is OOF in both, but train sizes differ."}
    (OUT / "round24_linear_tree_aggregate.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
