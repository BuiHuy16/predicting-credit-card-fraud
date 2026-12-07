"""Vòng 27: sàng lọc leave-one-out encoding theo fold trên giao thức validation cũ."""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.data.loading import NUMERIC_FEATURES, load_train
from src.data.splitting import load_split
from src.models.ml import make_tree_preprocessor
from src.training.optimal_v2 import key_features, params

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/deep_optimization/optimal_v7"
OUT.mkdir(parents=True, exist_ok=True)


def guard():
    v = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss
    if v.percent > 85 or rss > 6 * 2**30:
        raise MemoryError(f"RAM guard: system {v.percent:.1f}%, RSS {rss / 2**30:.2f} GiB")


def watch(stop):
    while not stop.wait(2):
        try:
            guard()
        except MemoryError as error:
            (OUT / "loo_ram_guard_event.json").write_text(json.dumps({"reason": str(error), "time": time.time()}), encoding="utf-8")
            os._exit(75)


# Thử leave-one-out encoding cho các đặc trưng số.
def encode(train, y, valid):
    train_keys = key_features(train, "numeric_extended")
    valid_keys = key_features(valid, "numeric_extended")
    a, b = train.copy(), valid.copy()
    prior = float(y.mean())
    for name, key in train_keys.items():
        key = key.reset_index(drop=True)
        stat = pd.DataFrame({"key": key.to_numpy(), "y": y}).groupby("key").y.agg(["sum", "count"])
        sums = key.map(stat["sum"]).to_numpy(dtype=float)
        counts = key.map(stat["count"]).to_numpy(dtype=float)
        support = counts - 1
        loo = (sums - y + 30 * prior) / (support + 30)
        loo[support < 20] = prior
        a[f"digit_te_{name}"] = loo
        mapping = (stat["sum"] + 30 * prior) / (stat["count"] + 30)
        mapping[stat["count"] < 20] = prior
        b[f"digit_te_{name}"] = valid_keys[name].map(mapping).fillna(prior).to_numpy()
    return a, b


# Lưu prediction theo fold để so với cách mã hóa trước.
def fit_fold(fold):
    path = OUT / f"loo_numeric_fold{fold}.npz"
    if path.exists():
        print(f"resume fold {fold}", flush=True)
        return
    guard()
    split = load_split(load_train())
    y = split.y_train.to_numpy(dtype=np.int8)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    tr, va = folds[fold]
    train = split.X_train.iloc[tr].reset_index(drop=True)
    evaluation = pd.concat([split.X_train.iloc[va], split.X_validation], ignore_index=True)
    start = time.perf_counter()
    stop = threading.Event()
    monitor = threading.Thread(target=watch, args=(stop,), daemon=True)
    monitor.start()
    try:
        a, b = encode(train, y[tr], evaluation)
        extra = [c for c in a if c.startswith("digit_te_")]
        pre = make_tree_preprocessor(numeric_features=[*NUMERIC_FEATURES, *extra])
        aa = pre.fit_transform(a)
        bb = pre.transform(b)
        p = params(3, "xgb")
        p["n_jobs"] = 2
        model = XGBClassifier(**p)
        model.fit(aa, y[tr])
        pred = model.predict_proba(bb)[:, 1]
        guard()
        seconds = time.perf_counter() - start
    finally:
        stop.set()
        monitor.join(timeout=3)
    n = len(va)
    np.savez_compressed(path, oof_ids=split.train_ids.to_numpy()[va], oof_y=y[va],
                        oof=pred[:n], holdout_ids=split.validation_ids.to_numpy(),
                        holdout_y=split.y_validation.to_numpy(dtype=np.int8),
                        holdout=pred[n:], seconds=np.asarray(seconds))
    print(json.dumps({"fold": fold, "oof_roc_auc": roc_auc_score(y[va], pred[:n]),
                      "oof_pr_auc": average_precision_score(y[va], pred[:n]),
                      "seconds": seconds}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    fit_fold(parser.parse_args().fold)
