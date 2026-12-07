"""Vòng 20: lặp lại meta cross-fitting của vòng 19 với seed chia fold mới."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.training.optimal_v3 import collect_old

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "experiments" / "deep_optimization" / "optimal_v4"
OUT = ROOT / "experiments" / "deep_optimization" / "optimal_v5"


def rank(x):
    return rankdata(x, method="average") / len(x)


# Đổi seed meta folds để đo độ nhạy của stacking.
def main():
    values = {}
    for name in ("ebm", "logistic", "mlp"):
        with np.load(V4 / f"{name}_predictions.npz") as f:
            values[name] = {k:f[k].copy() for k in ("train_ids", "y", "oof")}
    ref = values["ebm"]
    for v in values.values():
        if not np.array_equal(v["train_ids"], ref["train_ids"]):
            raise ValueError("ID alignment failed")
    y = ref["y"]
    v2, _, _ = collect_old(y, ref["train_ids"])
    baseline = .8*rank(v2)+.2*rank(ref["oof"])
    x = np.column_stack([logit(np.clip(z, 1e-6, 1-1e-6)) for z in
                         (v2, ref["oof"], values["logistic"]["oof"], values["mlp"]["oof"])])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    pred = np.full(len(y), np.nan)
    rows = []
    for fold, (tr, va) in enumerate(cv.split(x, y)):
        scaler = StandardScaler().fit(x[tr])
        model = LogisticRegression(C=.1, max_iter=500).fit(scaler.transform(x[tr]), y[tr])
        pred[va] = model.predict_proba(scaler.transform(x[va]))[:, 1]
        rows.append({"fold": fold, "roc_auc_delta": float(roc_auc_score(y[va], pred[va])-
                                                   roc_auc_score(y[va], baseline[va]))})
    result = {"round": 20, "seed": 2026,
              "note": "meta fold reassignment; base OOF remains fixed at seed 42",
              "roc_auc_baseline": float(roc_auc_score(y, baseline)),
              "roc_auc_stack": float(roc_auc_score(y, pred)),
              "folds": rows}
    (OUT / "round20_meta_stability.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
