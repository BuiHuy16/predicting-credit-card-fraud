"""Vòng 19: kết hợp logit trơn bằng cross-fitting từ các thành phần V2/V4 đã cố định."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.training.optimal_v3 import collect_old

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "deep_optimization" / "optimal_v5"
OUT.mkdir(parents=True, exist_ok=True)
V4 = ROOT / "experiments" / "deep_optimization" / "optimal_v4"


def metric(y, p):
    return {"roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p))}


def ranks(x):
    return rankdata(x, method="average") / len(x)


# Stacking dùng OOF của base models để tránh meta model học in-sample.
def main():
    started = time.perf_counter()
    arrays = {}
    for name in ("ebm", "logistic", "mlp"):
        with np.load(V4 / f"{name}_predictions.npz") as f:
            arrays[name] = {k: f[k].copy() for k in f.files}
    ref = arrays["ebm"]
    for a in arrays.values():
        for key in ("split_id", "train_ids", "y", "holdout_ids", "holdout_y", "test_ids"):
            if not np.array_equal(a[key], ref[key]):
                raise ValueError(f"V4 artifact alignment error: {key}")
    y = ref["y"]
    v2_oof, v2_holdout, v2_test = collect_old(y, ref["train_ids"])
    base = {"oof": .8*ranks(v2_oof)+.2*ranks(ref["oof"]),
            "holdout": .8*ranks(v2_holdout)+.2*ranks(ref["holdout"])}
    raw = {"oof": [v2_oof] + [arrays[n]["oof"] for n in ("ebm", "logistic", "mlp")],
           "holdout": [v2_holdout] + [arrays[n]["holdout"] for n in ("ebm", "logistic", "mlp")],
           "test": [v2_test] + [arrays[n]["test"] for n in ("ebm", "logistic", "mlp")]}
    features = {key: np.column_stack([logit(np.clip(z, 1e-6, 1-1e-6)) for z in seq])
                for key, seq in raw.items()}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.full(len(y), np.nan)
    fold_rows = []
    for fold, (tr, va) in enumerate(cv.split(features["oof"], y)):
        scaler = StandardScaler().fit(features["oof"][tr])
        model = LogisticRegression(C=0.1, max_iter=500)
        model.fit(scaler.transform(features["oof"][tr]), y[tr])
        oof[va] = model.predict_proba(scaler.transform(features["oof"][va]))[:, 1]
        fold_rows.append({"fold": fold, "baseline_roc_auc": float(roc_auc_score(y[va], base["oof"][va])),
                          "stack_roc_auc": float(roc_auc_score(y[va], oof[va])),
                          "coefficients": model.coef_[0].tolist()})
    scaler = StandardScaler().fit(features["oof"])
    model = LogisticRegression(C=0.1, max_iter=500)
    model.fit(scaler.transform(features["oof"]), y)
    holdout = model.predict_proba(scaler.transform(features["holdout"]))[:, 1]
    test = model.predict_proba(scaler.transform(features["test"]))[:, 1]
    result = {"round": 19, "method": "cross-fitted logistic stacking on standardized logits",
              "C": 0.1, "input_models": ["V2", "V4 EBM", "V4 logistic", "V4 MLP"],
              "leakage_note": "meta validation rows excluded from their meta fit; base OOF from fixed 5-fold models",
              "baseline_oof": metric(y, base["oof"]), "stack_oof": metric(y, oof),
              "baseline_holdout": metric(ref["holdout_y"], base["holdout"]),
              "stack_holdout": metric(ref["holdout_y"], holdout),
              "folds": fold_rows, "seconds": time.perf_counter()-started,
              "final_coefficients": model.coef_[0].tolist()}
    np.savez_compressed(OUT / "round19_stack_predictions.npz", train_ids=ref["train_ids"], y=y,
                        oof=oof, holdout_ids=ref["holdout_ids"], holdout_y=ref["holdout_y"],
                        holdout=holdout, test_ids=ref["test_ids"], test=test)
    (OUT / "round19_stack_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
