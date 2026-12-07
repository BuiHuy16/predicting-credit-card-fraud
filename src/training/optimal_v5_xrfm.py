"""Vòng 22: sàng lọc xRFM mặc định trên các đặc trưng của cuộc thi."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data.loading import BINARY_FEATURES, CATEGORICAL_FEATURES, load_train
from src.data.splitting import load_split
from src.training.optimal_v3 import collect_old

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "experiments" / "deep_optimization" / "optimal_v4"
OUT = ROOT / "experiments" / "deep_optimization" / "optimal_v5"
OUT.mkdir(parents=True, exist_ok=True)


def rank(x):
    return rankdata(x, method="average") / len(x)


# Sàng lọc xRFM và chỉ so sánh khi có prediction hợp lệ.
def main():
    from pytabkit import XRFM_D_Classifier
    split = load_split(load_train())
    x = split.X_train.reset_index(drop=True).copy()
    y = split.y_train.to_numpy(dtype=np.int8)
    ids = split.train_ids.to_numpy()
    for col in CATEGORICAL_FEATURES:
        x[col] = pd.Categorical(x[col]).codes.astype(np.int32)
    for col in BINARY_FEATURES:
        x[col] = x[col].astype(np.int8)
    fit_idx, val_idx = next(iter(StratifiedKFold(n_splits=3, shuffle=True,
                                                 random_state=2026).split(x, y)))
    model = XRFM_D_Classifier(device="cpu", random_state=2026,
                               n_threads=4, verbosity=1,
                               time_limit_s=300)
    started = time.perf_counter()
    model.fit(x.iloc[fit_idx], y[fit_idx], cat_col_names=list(CATEGORICAL_FEATURES))
    elapsed = time.perf_counter()-started
    pred = model.predict_proba(x.iloc[val_idx])[:, 1]
    if not np.isfinite(pred).all():
        raise ValueError("Invalid xRFM predictions")
    np.savez_compressed(OUT / "round22_xrfm_fold0.npz", validation_indices=val_idx,
                        validation_ids=ids[val_idx], prediction=pred,
                        train_seconds=np.asarray(elapsed))
    with np.load(V4 / "ebm_predictions.npz") as f:
        if not np.array_equal(f["train_ids"], ids):
            raise ValueError("V4 ID alignment failed")
        ebm = f["oof"].copy()
    v2, _, _ = collect_old(y, ids)
    base = .8*rank(v2)+.2*rank(ebm)
    result = {"round":22, "model":"pytabkit XRFM_D_Classifier default",
              "train_seconds":elapsed, "rows_train":len(fit_idx), "rows_validation":len(val_idx),
              "model_roc_auc":float(roc_auc_score(y[val_idx], pred)),
              "model_pr_auc":float(average_precision_score(y[val_idx], pred)),
              "v4_roc_auc":float(roc_auc_score(y[val_idx], base[val_idx])),
              "v4_pr_auc":float(average_precision_score(y[val_idx], base[val_idx])),
              "rank_blend_10pct_roc_auc":float(roc_auc_score(y[val_idx],
                                        .9*rank(base[val_idx])+.1*rank(pred))),
              "artifact":"experiments/deep_optimization/optimal_v5/round22_xrfm_fold0.npz"}
    (OUT / "round22_xrfm_screen_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
