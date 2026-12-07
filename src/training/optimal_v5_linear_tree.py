"""Vòng 23: sàng lọc LightGBM piecewise-linear trên split ba fold cố định."""
from __future__ import annotations

import json
import time
import argparse
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.data.loading import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_train
from src.data.splitting import load_split
from src.training.optimal_v3 import collect_old, encode as encode_precision

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "deep_optimization" / "optimal_v5"
V4 = ROOT / "experiments" / "deep_optimization" / "optimal_v4"
OUT.mkdir(parents=True, exist_ok=True)


def rank(x):
    return rankdata(x, method="average") / len(x)


# Thử LightGBM linear-tree và so với baseline cùng fold.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", action="store_true")
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()
    round_number = 24 if args.precision else 23
    if args.fold not in (0, 1, 2):
        raise ValueError("Screen fold must be 0, 1, or 2")
    stem = f"round{round_number}_linear_tree_fold{args.fold}"
    split = load_split(load_train())
    x = split.X_train.reset_index(drop=True)
    y = split.y_train.to_numpy(dtype=np.int8)
    ids = split.train_ids.to_numpy()
    fit_idx, val_idx = list(StratifiedKFold(n_splits=3, shuffle=True,
                                           random_state=2026).split(x, y))[args.fold]
    train = x.iloc[fit_idx].copy()
    valid = x.iloc[val_idx].copy()
    if args.precision:
        train, valid, _ = encode_precision(train.reset_index(drop=True),
                                            y[fit_idx], valid.reset_index(drop=True),
                                            "precision")
    scaler = StandardScaler()
    numeric = [*NUMERIC_FEATURES,
               *[col for col in train if col.startswith("digit_te_")]]
    scaled_train = scaler.fit_transform(train.loc[:, numeric])
    scaled_valid = scaler.transform(valid.loc[:, numeric])
    for j, col in enumerate(numeric):
        train[col] = scaled_train[:, j]
        valid[col] = scaled_valid[:, j]
    for col in CATEGORICAL_FEATURES:
        categories = pd.Index(train[col].unique())
        train[col] = pd.Categorical(train[col], categories=categories)
        valid[col] = pd.Categorical(valid[col], categories=categories)
    for col in BINARY_FEATURES:
        train[col] = train[col].astype(np.int8)
        valid[col] = valid[col].astype(np.int8)
    model = lgb.LGBMClassifier(
        objective="binary", linear_tree=True, n_estimators=500,
        learning_rate=.03, max_depth=2, num_leaves=4,
        min_child_samples=100, reg_lambda=5., max_bin=128,
        n_jobs=4, random_state=42, verbosity=-1,
    )
    started = time.perf_counter()
    model.fit(train, y[fit_idx], categorical_feature=list(CATEGORICAL_FEATURES))
    elapsed = time.perf_counter()-started
    pred = model.predict_proba(valid)[:,1]
    if not np.isfinite(pred).all():
        raise ValueError("Invalid linear-tree probabilities")
    np.savez_compressed(OUT / f"{stem}.npz", validation_indices=val_idx,
                        validation_ids=ids[val_idx], prediction=pred,
                        train_seconds=np.asarray(elapsed))
    joblib.dump({"model":model,"scaler":scaler,"categories":
                 {col:list(train[col].cat.categories) for col in CATEGORICAL_FEATURES}},
                OUT / f"{stem}.joblib", compress=3)
    with np.load(V4 / "ebm_predictions.npz") as f:
        if not np.array_equal(f["train_ids"], ids):
            raise ValueError("V4 alignment failed")
        ebm = f["oof"].copy()
    v2, _, _ = collect_old(y, ids)
    base = .8*rank(v2)+.2*rank(ebm)
    result = {"round":round_number, "fold":args.fold,
              "model":"LightGBM piecewise linear leaves",
              "precision_digit_target_encoding":args.precision,
              "train_seconds":elapsed, "rows_train":len(fit_idx), "rows_validation":len(val_idx),
              "model_roc_auc":float(roc_auc_score(y[val_idx],pred)),
              "model_pr_auc":float(average_precision_score(y[val_idx],pred)),
              "v4_roc_auc":float(roc_auc_score(y[val_idx],base[val_idx])),
              "v4_pr_auc":float(average_precision_score(y[val_idx],base[val_idx])),
              "rank_blend_10pct_roc_auc":float(roc_auc_score(y[val_idx],
                                                  .9*rank(base[val_idx])+.1*rank(pred))),
              "prediction_artifact":f"experiments/deep_optimization/optimal_v5/{stem}.npz",
              "model_artifact":f"experiments/deep_optimization/optimal_v5/{stem}.joblib"}
    (OUT / f"round{round_number}_linear_tree_fold{args.fold}_metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
