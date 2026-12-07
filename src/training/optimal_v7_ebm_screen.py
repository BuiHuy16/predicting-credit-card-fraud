"""Sàng lọc năng lực EBM trên một fold cố định của giao thức cũ."""
from __future__ import annotations

import argparse
import gc
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import psutil
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data.loading import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_train
from src.data.splitting import load_split
from src.training.optimal_v3 import encode as encode_precision

OUT = Path(__file__).resolve().parents[2] / "experiments/deep_optimization/optimal_v7"
OUT.mkdir(parents=True, exist_ok=True)
CONFIGS = {
    "fewer_bins": {"max_bins": 64, "interactions": 8, "learning_rate": 0.03},
    "fewer_interactions": {"max_bins": 128, "interactions": 4, "learning_rate": 0.03},
    "faster_learning": {"max_bins": 128, "interactions": 8, "learning_rate": 0.05},
}


def guard():
    v = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss
    if v.percent > 85 or rss > 6 * 2**30:
        raise MemoryError(f"RAM guard: system {v.percent:.1f}%, RSS {rss/2**30:.2f} GiB")


def watch(stop):
    while not stop.wait(2):
        try:
            guard()
        except MemoryError as error:
            (OUT / "ebm_screen_ram_guard_event.json").write_text(json.dumps({"reason": str(error), "time": time.time()}), encoding="utf-8")
            os._exit(75)


# Sàng lọc cấu hình EBM trên một fold trước khi fit đủ năm fold.
def run(name):
    path = OUT / f"ebm_screen_{name}_fold0.npz"
    if path.exists():
        print(f"resume {name}", flush=True)
        return
    guard()
    split = load_split(load_train())
    y = split.y_train.to_numpy(dtype=np.int8)
    tr, va = next(iter(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)))
    train = split.X_train.iloc[tr].reset_index(drop=True)
    valid = split.X_train.iloc[va].reset_index(drop=True)
    ids = split.train_ids.to_numpy()[va]
    del split
    gc.collect()
    start = time.perf_counter()
    stop = threading.Event()
    monitor = threading.Thread(target=watch, args=(stop,), daemon=True)
    monitor.start()
    try:
        a, b, _ = encode_precision(train, y[tr], valid, "precision")
        del train, valid
        extra = [c for c in a if c.startswith("digit_te_")]
        names = [*NUMERIC_FEATURES, *extra, *CATEGORICAL_FEATURES, *BINARY_FEATURES]
        aa, bb = a.loc[:, names].copy(), b.loc[:, names].copy()
        del a, b
        for col in (*CATEGORICAL_FEATURES, *BINARY_FEATURES):
            aa[col] = aa[col].fillna("__MISSING__").astype(str)
            bb[col] = bb[col].fillna("__MISSING__").astype(str)
        gc.collect()
        c = CONFIGS[name]
        model = ExplainableBoostingClassifier(
            feature_names=names,
            feature_types=["continuous"]*(len(NUMERIC_FEATURES)+len(extra))+["nominal"]*(len(CATEGORICAL_FEATURES)+len(BINARY_FEATURES)),
            max_bins=c["max_bins"], max_interaction_bins=32, interactions=c["interactions"],
            outer_bags=2, inner_bags=0, learning_rate=c["learning_rate"], max_rounds=3000,
            early_stopping_rounds=75, validation_size=0.15, min_samples_leaf=50,
            n_jobs=1, random_state=42)
        model.fit(aa, y[tr])
        pred = model.predict_proba(bb)[:,1]
        guard()
        seconds = time.perf_counter()-start
    finally:
        stop.set()
        monitor.join(timeout=3)
    np.savez_compressed(path, valid_ids=ids, valid_y=y[va], valid=pred, seconds=np.asarray(seconds))
    print(json.dumps({"name": name, "roc_auc": roc_auc_score(y[va], pred),
                      "pr_auc": average_precision_score(y[va], pred), "seconds": seconds}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", choices=CONFIGS, required=True)
    run(parser.parse_args().name)
