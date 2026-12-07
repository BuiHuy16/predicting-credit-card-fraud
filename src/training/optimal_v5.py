"""Vòng 18: sàng lọc RealMLP theo fold so với dự đoán Optimal V4 đã cố định."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data.loading import BINARY_FEATURES, CATEGORICAL_FEATURES, load_train
from src.data.splitting import load_split


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "deep_optimization" / "optimal_v5"
OUT.mkdir(parents=True, exist_ok=True)


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {"roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p))}


# Sàng lọc RealMLP trên fold đã chọn trước khi chạy rộng hơn.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--max-folds", type=int, default=3)
    args = parser.parse_args()
    from pytabkit import RealMLP_TD_Classifier

    split = load_split(load_train())
    x = split.X_train.reset_index(drop=True).copy()
    y = split.y_train.to_numpy(dtype=np.int8)
    ids = split.train_ids.to_numpy()
    # Mã số tránh lỗi tương thích sklearn/pandas trong bước kiểm tra
    # đầu vào của gói; RealMLP vẫn nhận các chỉ báo phân loại riêng.
    for col in CATEGORICAL_FEATURES:
        x[col] = pd.Categorical(x[col]).codes.astype(np.int32)
    for col in BINARY_FEATURES:
        x[col] = x[col].astype(np.int8)
    baseline_file = ROOT / "experiments" / "deep_optimization" / "optimal_v4" / "ebm_predictions.npz"
    with np.load(baseline_file) as f:
        if not np.array_equal(f["train_ids"], ids) or not np.array_equal(f["y"], y):
            raise ValueError("Optimal V4 prediction alignment failed")
    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    summary = {"round": 18, "model": "RealMLP_TD_Classifier", "folds": args.folds,
               "seed": args.seed, "epochs": args.epochs, "split": "protocol training partition",
               "external_data": False, "fold_metrics": []}
    for fold, (fit_idx, val_idx) in enumerate(cv.split(x, y)):
        if fold >= args.max_folds:
            break
        artifact = OUT / f"round18_realmlp_{args.folds}fold_seed{args.seed}_fold{fold}.npz"
        if artifact.exists():
            with np.load(artifact) as f:
                if not np.array_equal(f["validation_ids"], ids[val_idx]):
                    raise ValueError("Existing fold artifact ID mismatch")
                prediction = f["prediction"]
                elapsed = float(f["train_seconds"])
        else:
            model = RealMLP_TD_Classifier(
                device="cpu", random_state=args.seed + fold, n_cv=1,
                val_fraction=0.1, n_threads=4, verbosity=0,
                n_epochs=args.epochs, batch_size=4096,
                val_metric_name="1-auc_ovr", use_early_stopping=True,
            )
            started = time.perf_counter()
            model.fit(x.iloc[fit_idx], y[fit_idx], cat_col_names=list(CATEGORICAL_FEATURES))
            elapsed = time.perf_counter() - started
            prediction = model.predict_proba(x.iloc[val_idx])[:, 1]
            if not np.isfinite(prediction).all():
                raise ValueError("Non-finite RealMLP predictions")
            np.savez_compressed(artifact, validation_ids=ids[val_idx],
                                validation_indices=val_idx, prediction=prediction,
                                train_seconds=np.asarray(elapsed))
        row = {"fold": fold, "validation_rows": len(val_idx), "train_seconds": elapsed,
               "scores": scores(y[val_idx], prediction), "artifact": str(artifact.relative_to(ROOT))}
        summary["fold_metrics"].append(row)
        (OUT / "round18_screen_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
