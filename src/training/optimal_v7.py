"""Vòng 27: refit EBM có giới hạn tài nguyên với đặc trưng và cấu hình V4 cố định."""
from __future__ import annotations

import argparse
import gc
import json
import os
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import psutil
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from src.data.loading import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_test, load_train
from src.training.optimal_v3 import encode as encode_precision

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/deep_optimization/optimal_v7"
OUT.mkdir(parents=True, exist_ok=True)


def guard() -> None:
    v = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss
    if v.percent > 85 or rss > 6 * 2**30:
        raise MemoryError(f"RAM guard: system {v.percent:.1f}%, RSS {rss / 2**30:.2f} GiB")


def watch(stop: threading.Event) -> None:
    while not stop.wait(2):
        try:
            guard()
        except MemoryError as error:
            (OUT / "ram_guard_event.json").write_text(json.dumps({"reason": str(error), "time": time.time()}), encoding="utf-8")
            os._exit(75)


# Refit EBM theo năm fold trên full data, giữ nguyên các thành phần V6.
def fit_fold(fold: int) -> None:
    pred_path = OUT / f"ebm_fold{fold}.npz"
    model_path = OUT / f"ebm_fold{fold}.joblib"
    if pred_path.exists() and model_path.exists():
        print(f"resume fold {fold}", flush=True)
        return
    if pred_path.exists() or model_path.exists():
        raise FileExistsError(f"Incomplete fold {fold} artifacts")
    guard()
    data = load_train()
    test = load_test()
    y = data.is_fraud.to_numpy(dtype=np.int8)
    test_ids = test.id.to_numpy()
    fold_pairs = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    tr, _ = fold_pairs[fold]
    del fold_pairs
    features = test.columns[1:]
    train_x = data.iloc[tr].loc[:, features].reset_index(drop=True)
    test_x = test.loc[:, features].reset_index(drop=True)
    del data, test
    gc.collect()
    start = time.perf_counter()
    stop = threading.Event()
    monitor = threading.Thread(target=watch, args=(stop,), daemon=True)
    monitor.start()
    try:
        a, b, maps = encode_precision(train_x, y[tr], test_x, "precision")
        del train_x, test_x
        extra = [c for c in a if c.startswith("digit_te_")]
        names = [*NUMERIC_FEATURES, *extra, *CATEGORICAL_FEATURES, *BINARY_FEATURES]
        aa = a.loc[:, names].copy()
        bb = b.loc[:, names].copy()
        del a, b
        for column in (*CATEGORICAL_FEATURES, *BINARY_FEATURES):
            aa[column] = aa[column].fillna("__MISSING__").astype(str)
            bb[column] = bb[column].fillna("__MISSING__").astype(str)
        gc.collect()
        guard()
        model = ExplainableBoostingClassifier(
            feature_names=names,
            feature_types=["continuous"] * (len(NUMERIC_FEATURES) + len(extra))
            + ["nominal"] * (len(CATEGORICAL_FEATURES) + len(BINARY_FEATURES)),
            max_bins=128, max_interaction_bins=32, interactions=8,
            outer_bags=2, inner_bags=0, learning_rate=0.03, max_rounds=3000,
            early_stopping_rounds=75, validation_size=0.15, min_samples_leaf=50,
            n_jobs=1, random_state=42 + fold,
        )
        model.fit(aa, y[tr])
        pred = model.predict_proba(bb)[:, 1]
        guard()
        elapsed = time.perf_counter() - start
    finally:
        stop.set()
        monitor.join(timeout=3)
    if len(pred) != len(test_ids) or not np.isfinite(pred).all():
        raise ValueError("Invalid prediction")
    joblib.dump({"model": model, "feature_names": names, "maps": maps}, model_path, compress=3)
    np.savez_compressed(pred_path, test_ids=test_ids, test=pred, seconds=np.asarray(elapsed))
    print(json.dumps({"fold": fold, "seconds": elapsed, "system_ram_percent": psutil.virtual_memory().percent,
                      "rss_gib": psutil.Process().memory_info().rss / 2**30}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    fit_fold(parser.parse_args().fold)
