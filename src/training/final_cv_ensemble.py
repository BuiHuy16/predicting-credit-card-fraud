"""Ensemble ML/DL trên các fold dùng chung; giữ nguyên holdout của giao thức."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.loading import FEATURE_COLUMNS, load_test, load_train
from src.data.preprocessing import make_preprocessor
from src.data.splitting import load_split
from src.models.ml import build_model
from src.models.mlp import FraudMLP
from src.training.train_dl import dense_float32, set_seed

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "experiments" / "comparison" / "final_cv_ensemble_seed42"
MODELS = ("xgboost", "catboost", "lightgbm", "mlp")
# Trọng số prior theo thứ tự MODELS, tổng bằng một.
WEIGHTS = np.array([0.30, 0.30, 0.35, 0.05])
SEED = 42


def scores(y, p):
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}


def ranks(a):
    return pd.DataFrame(a).rank(method="average", pct=True).to_numpy(dtype=float)


def predict_mlp(model, array):
    model.eval()
    out = []
    with torch.inference_mode():
        for (x,) in DataLoader(TensorDataset(torch.from_numpy(array)), batch_size=16384):
            out.append(torch.sigmoid(model(x)).numpy().reshape(-1))
    return np.concatenate(out)


# Mỗi fold fit MLP và preprocessor bằng phần train của fold.
def fit_mlp(x_fit, y_fit, x_oof, x_hold, x_test, fold):
    set_seed(SEED + fold)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    pre = make_preprocessor(scale_numeric=True, sparse_threshold=0.0)
    a = dense_float32(pre.fit_transform(x_fit))
    b = dense_float32(pre.transform(x_oof))
    c = dense_float32(pre.transform(x_hold))
    d = dense_float32(pre.transform(x_test))
    model = FraudMLP(a.shape[1], (128, 64), 0.2)
    opt = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=0.0)
    criterion = nn.BCEWithLogitsLoss()
    target = y_fit.astype(np.float32).reshape(-1, 1)
    loader = DataLoader(TensorDataset(torch.from_numpy(a), torch.from_numpy(target)),
                        batch_size=4096, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED + fold))
    for epoch in range(11):
        model.train()
        for features, labels in loader:
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            opt.step()
        print(f"fold={fold} model=mlp epoch={epoch + 1}/11", flush=True)
    return predict_mlp(model, b), predict_mlp(model, c), predict_mlp(model, d)


# Mỗi mô hình cây tạo OOF, holdout và test prediction theo fold.
def fit_tree(name, cfg, x_fit, y_fit, x_oof, x_hold, x_test):
    params = dict(cfg["models"][name]["params"])
    # Cố định từ các lượt holdout trước; nhãn outer fold không điều khiển Early Stopping.
    if name == "xgboost":
        params["n_estimators"] = 508
    elif name == "lightgbm":
        params["n_estimators"] = 432
    else:
        params["iterations"] = 999
        params["thread_count"] = 4
    if name in ("xgboost", "lightgbm"):
        params["n_jobs"] = 4
    model = build_model(name, params=params, handle_imbalance=False,
                        use_feature_engineering=True, random_seed=SEED)
    model.fit(x_fit, y_fit)
    return tuple(model.predict_fraud_probability(x) for x in (x_oof, x_hold, x_test))


# Đối chiếu ID và nhãn trước khi ghép prediction nền.
def baseline(y_hold, ids):
    paths = {
        "xgboost": "outputs/predictions/validation/20261130_191040_xgboost_seed42_val_predictions.csv",
        "catboost": "outputs/predictions/validation/20261130_184059_catboost_seed42_val_predictions.csv",
        "lightgbm": "outputs/predictions/validation/20261130_191111_lightgbm_seed42_val_predictions.csv",
        "mlp": "experiments/dl/dl_mlp_seed42_tune_lr0005_v2/validation_probabilities.csv",
    }
    cols = []
    for name in MODELS:
        frame = pd.read_csv(ROOT / paths[name])
        if not np.array_equal(frame.id.to_numpy(), ids) or not np.array_equal(frame.y_true.to_numpy(), y_hold):
            raise ValueError(f"Baseline alignment failed: {name}")
        cols.append(frame.is_fraud.to_numpy())
    matrix = np.column_stack(cols)
    return {
        "optimized_rank": scores(y_hold, ranks(matrix) @ WEIGHTS),
        "optimized_probability_same_weights": scores(y_hold, matrix @ WEIGHTS),
    }


# OOF của base models làm đầu vào stacking mà không dùng dự đoán in-sample.
def main():
    began = time.perf_counter()
    RUN.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/ml.yaml").read_text(encoding="utf-8"))
    train, test = load_train(), load_test()
    split = load_split(train)
    x = split.X_train.reset_index(drop=True)
    y = split.y_train.to_numpy(dtype=np.int8)
    x_hold = split.X_validation
    y_hold = split.y_validation.to_numpy(dtype=np.int8)
    x_test = test.loc[:, FEATURE_COLUMNS]
    hold_ids = split.validation_ids.to_numpy()
    if len(x) != 559968 or len(x_hold) != 139992 or int(y.sum()) != 9351:
        raise ValueError("Unexpected validation protocol partition")
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(x, y))
    fold_number = np.empty(len(x), dtype=np.int8)
    for i, (_, va) in enumerate(folds):
        fold_number[va] = i
    fold_df = pd.DataFrame({"id": split.train_ids.to_numpy(), "fold": fold_number})
    fold_path = RUN / "fold_assignments.csv"
    if not fold_path.exists():
        fold_df.to_csv(fold_path, index=False)
    elif not fold_df.equals(pd.read_csv(fold_path)):
        raise ValueError("Stored fold assignments changed")
    sha = hashlib.sha256(fold_path.read_bytes()).hexdigest()
    oof = np.full((len(x), len(MODELS)), np.nan)
    hold_folds = np.full((5, len(x_hold), len(MODELS)), np.nan)
    test_folds = np.full((5, len(test), len(MODELS)), np.nan)
    records = []
    for fold, (tr, va) in enumerate(folds):
        for j, name in enumerate(MODELS):
            path = RUN / f"fold_{fold}_{name}.npz"
            if path.exists():
                with np.load(path) as saved:
                    pred = tuple(saved[k] for k in ("oof", "holdout", "test"))
                    duration = float(saved["train_seconds"])
            else:
                print(f"starting fold={fold} model={name}", flush=True)
                started = time.perf_counter()
                args = (x.iloc[tr], y[tr], x.iloc[va], x_hold, x_test)
                pred = fit_mlp(*args, fold) if name == "mlp" else fit_tree(name, cfg, *args)
                duration = time.perf_counter() - started
                np.savez_compressed(path, oof=pred[0], holdout=pred[1], test=pred[2],
                                    train_seconds=duration)
            if tuple(map(len, pred)) != (len(va), len(x_hold), len(test)):
                raise ValueError(f"Prediction lengths incorrect: fold={fold} model={name}")
            if any(not np.isfinite(p).all() or np.min(p) < 0 or np.max(p) > 1 for p in pred):
                raise ValueError(f"Invalid probabilities: fold={fold} model={name}")
            oof[va, j], hold_folds[fold, :, j], test_folds[fold, :, j] = pred
            records.append({"fold": fold, "model": name, "train_seconds": duration,
                            "oof": scores(y[va], pred[0]), "artifact": str(path.relative_to(ROOT))})
            print(f"done fold={fold} model={name} seconds={duration:.1f} auc={records[-1]['oof']['roc_auc']:.6f}", flush=True)
    hold = hold_folds.mean(axis=0)
    test_pred = test_folds.mean(axis=0)
    aggregate_path = RUN / "aggregate_predictions.npz"
    if not aggregate_path.exists():
        np.savez_compressed(aggregate_path, train_ids=split.train_ids.to_numpy(),
                            y_train=y, oof=oof, holdout_ids=hold_ids,
                            y_holdout=y_hold, holdout=hold, test_ids=test.id.to_numpy(),
                            test=test_pred, model_names=np.array(MODELS))
    # Meta OOF chỉ dự đoán các hàng ngoài fold dùng để fit meta model.
    meta_oof = np.full(len(x), np.nan)
    for tr, va in folds:
        meta = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
        meta.fit(oof[tr], y[tr])
        meta_oof[va] = meta.predict_proba(oof[va])[:, 1]
    meta = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    # Sau CV, fit meta model trên toàn bộ OOF để suy luận holdout/test.
    meta.fit(oof, y)
    candidates = {
        "probability_average": (oof @ WEIGHTS, hold @ WEIGHTS, test_pred @ WEIGHTS),
        "rank_average": (ranks(oof) @ WEIGHTS, ranks(hold) @ WEIGHTS, ranks(test_pred) @ WEIGHTS),
        "logistic_stack": (meta_oof, meta.predict_proba(hold)[:, 1], meta.predict_proba(test_pred)[:, 1]),
    }
    metrics = {name: {"oof": scores(y, p[0]), "holdout": scores(y_hold, p[1])}
               for name, p in candidates.items()}
    base = baseline(y_hold, hold_ids)
    # Chọn bằng shared holdout cố định; OOF stacking luôn được cross-fit.
    fold_best = max(("probability_average", "rank_average"),
                    key=lambda n: metrics[n]["holdout"]["roc_auc"])
    selected = "logistic_stack" if metrics["logistic_stack"]["holdout"]["roc_auc"] > metrics[fold_best]["holdout"]["roc_auc"] else fold_best
    final = ROOT / "outputs/submissions/final_submission_cv_ensemble.csv"
    if final.exists():
        raise FileExistsError(final)
    submission = pd.DataFrame({"id": test.id, "is_fraud": candidates[selected][2]})
    sample = pd.read_csv(ROOT / "datasets/raw/sample_submission.csv")
    if list(submission.columns) != list(sample.columns) or not np.array_equal(submission.id, sample.id):
        raise ValueError("Submission schema or ID order differs from sample")
    if submission.id.duplicated().any() or not np.isfinite(submission.is_fraud).all() or not submission.is_fraud.between(0, 1).all():
        raise ValueError("Invalid submission")
    submission.to_csv(final, index=False)
    verify = pd.read_csv(final)
    if not np.array_equal(verify.id, sample.id) or not verify.is_fraud.between(0, 1).all():
        raise ValueError("Submission read-back failed")
    report = {
        "created_at": datetime.now().astimezone().isoformat(),
        "split_id": "stratified-holdout-v1-seed42-val20-34abc885ee94",
        "cv": {"folds": 5, "seed": SEED, "rows": len(x), "fold_assignments": str(fold_path.relative_to(ROOT)), "sha256": sha},
        "holdout_rows": len(x_hold), "holdout_positives": int(y_hold.sum()),
        "models": list(MODELS), "features_ml": "MLFeatureEngineer per fold with inner 5-fold target encoding",
        "preprocessing": "all transformers fit within each outer training fold",
        "tree_rounds": {"xgboost": 508, "lightgbm": 432, "catboost": 999},
        "ml_config": "configs/ml.yaml", "mlp_config": "experiments/dl/dl_mlp_seed42_tune_lr0005_v2/config.yaml",
        "weights": dict(zip(MODELS, WEIGHTS.tolist())),
        "meta_model": {"type": "LogisticRegression", "C": 1.0, "cross_fit_folds": 5,
                       "coefficients": meta.coef_.tolist(), "intercept": meta.intercept_.tolist()},
        "baseline_holdout": base, "candidate_metrics": metrics,
        "selected": selected, "selection_metric": "holdout ROC-AUC",
        "training_seconds_sum": sum(r["train_seconds"] for r in records),
        "wall_seconds": time.perf_counter() - began,
        "fold_results": records,
        "aggregate_predictions": str(aggregate_path.relative_to(ROOT)),
        "submission": {"path": str(final.relative_to(ROOT)), "rows": len(verify),
                       "sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
                       "min": float(verify.is_fraud.min()), "max": float(verify.is_fraud.max())},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "torch": torch.__version__},
        "kaggle_upload": "not performed",
    }
    (RUN / "manifest.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"selected": selected, "metrics": metrics, "baseline": base,
                      "wall_seconds": report["wall_seconds"], "submission": str(final)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
