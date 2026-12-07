"""Thí nghiệm Optimal V4 theo fold, tránh Data Leakage, cho S6E11."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.loading import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    load_test,
    load_train,
)
from src.data.splitting import load_split, validation_split_id
from src.models.mlp import FraudMLP
from src.models.ml import make_linear_preprocessor
from src.training.optimal_v3 import collect_old as collect_v2_baseline
from src.training.optimal_v3 import encode as encode_precision

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "deep_optimization" / "optimal_v4"
OUT.mkdir(parents=True, exist_ok=True)
EXPECTED_SPLIT_ID = "stratified-holdout-v1-seed42-val20-34abc885ee94"
FOLD_COUNT = 5
FOLD_SEED = 42
INNER_FOLD_COUNT = 5
INNER_FOLD_SEED = 42


def metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    if len(y) != len(prediction):
        raise ValueError("Target and prediction lengths differ.")
    if not np.isfinite(prediction).all():
        raise ValueError("Predictions contain NaN or Inf.")
    return {
        "roc_auc": float(roc_auc_score(y, prediction)),
        "pr_auc": float(average_precision_score(y, prediction)),
    }


def _check_probabilities(prediction: np.ndarray, name: str) -> None:
    if prediction.ndim != 1 or not np.isfinite(prediction).all():
        raise ValueError(f"{name} predictions must be a finite vector.")
    if np.min(prediction) < 0 or np.max(prediction) > 1:
        raise ValueError(f"{name} predictions fall outside [0, 1].")


# Kiểm tra split và baseline V2 trước khi so sánh ứng viên.
def _load_context() -> dict[str, Any]:
    train = load_train()
    split = load_split(train)
    test = load_test()
    y = split.y_train.to_numpy(dtype=np.int8)
    holdout_y = split.y_validation.to_numpy(dtype=np.int8)
    train_ids = split.train_ids.to_numpy()
    holdout_ids = split.validation_ids.to_numpy()
    test_ids = test["id"].to_numpy()

    frozen_ids_path = ROOT / "experiments" / "validation" / "validation_ids_seed42.csv"
    frozen_ids = pd.read_csv(frozen_ids_path)["id"].to_numpy()
    split_id = validation_split_id(frozen_ids.tolist())
    if split_id != EXPECTED_SPLIT_ID:
        raise ValueError(f"Unexpected validation split: {split_id}")
    if not np.array_equal(holdout_ids, frozen_ids):
        raise ValueError("Loaded holdout IDs differ from the frozen validation IDs.")
    if tuple(split.X_train.columns) != FEATURE_COLUMNS:
        raise ValueError("Training feature columns differ from the dataset contract.")
    if tuple(test.columns[1:]) != FEATURE_COLUMNS:
        raise ValueError("Test feature columns differ from the dataset contract.")

    folds = list(
        StratifiedKFold(
            n_splits=FOLD_COUNT,
            shuffle=True,
            random_state=FOLD_SEED,
        ).split(np.zeros(len(y)), y)
    )
    baseline_oof, baseline_holdout, baseline_test = collect_v2_baseline(y, train_ids)
    for name, prediction, expected in (
        ("V2 OOF", baseline_oof, len(y)),
        ("V2 holdout", baseline_holdout, len(holdout_y)),
        ("V2 test", baseline_test, len(test_ids)),
    ):
        if len(prediction) != expected:
            raise ValueError(f"{name} length does not match its IDs.")
        _check_probabilities(prediction, name)
    baseline_submission_path = ROOT / "outputs" / "submissions" / "final_submission_optimal_v2.csv"
    baseline_submission = pd.read_csv(baseline_submission_path)
    if not np.array_equal(baseline_submission["id"].to_numpy(), test_ids):
        raise ValueError("V2 submission IDs differ from the current test row order.")
    if not np.allclose(
        baseline_submission["is_fraud"].to_numpy(),
        baseline_test,
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Reconstructed V2 test predictions differ from its saved submission.")

    baseline_metrics = {
        "oof": metrics(y, baseline_oof),
        "holdout": metrics(holdout_y, baseline_holdout),
    }
    if not np.isclose(baseline_metrics["oof"]["roc_auc"], 0.9495988764758356, atol=1e-9):
        raise ValueError(f"Reconstructed V2 OOF metric is unexpected: {baseline_metrics['oof']}")
    if not np.isclose(
        baseline_metrics["holdout"]["roc_auc"], 0.946724205789741, atol=1e-9
    ):
        raise ValueError(f"Reconstructed V2 holdout metric is unexpected: {baseline_metrics['holdout']}")

    return {
        "split": split,
        "test": test,
        "y": y,
        "holdout_y": holdout_y,
        "train_ids": train_ids,
        "holdout_ids": holdout_ids,
        "test_ids": test_ids,
        "split_id": split_id,
        "folds": folds,
        "baseline_oof": baseline_oof,
        "baseline_holdout": baseline_holdout,
        "baseline_test": baseline_test,
        "baseline_metrics": baseline_metrics,
    }


# Tạo digit target encoding chỉ từ train fold.
def _prepared_features(
    train_x: pd.DataFrame,
    y: np.ndarray,
    evaluation_x: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train_features, evaluation_features, _ = encode_precision(
        train_x,
        y,
        evaluation_x,
        "precision",
    )
    digit_columns = [
        column for column in train_features.columns if column.startswith("digit_te_")
    ]
    if not digit_columns:
        raise ValueError("Leakage-safe digit target encoding produced no features.")
    numeric_features = [*NUMERIC_FEATURES, *digit_columns]
    if train_features[numeric_features].isna().any().any():
        raise ValueError("Training features contain missing digit encodings.")
    if evaluation_features[numeric_features].isna().any().any():
        raise ValueError("Evaluation features contain missing digit encodings.")
    return train_features, evaluation_features, numeric_features


def _mlp_predict(
    train_features: pd.DataFrame,
    evaluation_features: pd.DataFrame,
    numeric_features: list[str],
    y: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)

    preprocessor = make_linear_preprocessor(
        numeric_features=numeric_features,
        scale_numeric=True,
        sparse_threshold=0.0,
    )
    train_values = preprocessor.fit_transform(train_features)
    evaluation_values = preprocessor.transform(evaluation_features)
    if hasattr(train_values, "toarray"):
        train_values = train_values.toarray()
    if hasattr(evaluation_values, "toarray"):
        evaluation_values = evaluation_values.toarray()
    train_array = np.ascontiguousarray(train_values, dtype=np.float32)
    evaluation_array = np.ascontiguousarray(evaluation_values, dtype=np.float32)
    if not np.isfinite(train_array).all() or not np.isfinite(evaluation_array).all():
        raise ValueError("MLP preprocessing produced non-finite features.")

    targets = np.ascontiguousarray(y.astype(np.float32).reshape(-1, 1))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_array), torch.from_numpy(targets)),
        batch_size=4096,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    model = FraudMLP(input_dim=train_array.shape[1], hidden_dims=(128, 64), dropout=0.20)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0)
    epoch_losses: list[float] = []
    started = time.perf_counter()
    for _ in range(12):
        model.train()
        weighted_loss = 0.0
        rows = 0
        for batch_features, batch_targets in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = criterion(logits, batch_targets)
            if not torch.isfinite(loss):
                raise RuntimeError("MLP training loss became NaN or Inf.")
            loss.backward()
            optimizer.step()
            weighted_loss += float(loss.item()) * len(batch_targets)
            rows += len(batch_targets)
        epoch_losses.append(weighted_loss / rows)

    model.eval()
    predictions: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(evaluation_array), 16384):
            batch = torch.from_numpy(evaluation_array[start : start + 16384])
            predictions.append(torch.sigmoid(model(batch)).numpy().reshape(-1))
    prediction = np.concatenate(predictions)
    details = {
        "seed": seed,
        "epochs": 12,
        "input_dim": int(train_array.shape[1]),
        "batch_size": 4096,
        "epoch_train_loss": epoch_losses,
        "seconds": time.perf_counter() - started,
    }
    del preprocessor, train_array, evaluation_array, model, loader
    gc.collect()
    return prediction, details


# So EBM, Logistic Regression và MLP trên cùng fold.
def _fit_candidate(
    name: str,
    train_features: pd.DataFrame,
    evaluation_features: pd.DataFrame,
    numeric_features: list[str],
    y: np.ndarray,
    fold: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    seed = FOLD_SEED + fold
    if name == "logistic":
        preprocessor = make_linear_preprocessor(
            numeric_features=numeric_features,
            scale_numeric=True,
            sparse_threshold=1.0,
        )
        train_values = preprocessor.fit_transform(train_features)
        evaluation_values = preprocessor.transform(evaluation_features)
        model = LogisticRegression(
            C=0.2,
            solver="lbfgs",
            max_iter=250,
            tol=1e-4,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train_values, y)
        convergence_warnings = [
            str(item.message)
            for item in caught
            if issubclass(item.category, ConvergenceWarning)
        ]
        prediction = model.predict_proba(evaluation_values)[:, 1]
        details = {
            "C": 0.2,
            "solver": "lbfgs",
            "max_iter": 250,
            "n_iter": int(model.n_iter_[0]),
            "convergence_warnings": convergence_warnings,
        }
        del preprocessor, train_values, evaluation_values, model
    elif name == "ebm":
        try:
            from interpret.glassbox import ExplainableBoostingClassifier
        except ImportError as error:
            raise RuntimeError(
                "The EBM experiment requires the optional interpret package."
            ) from error
        feature_names = [*numeric_features, *CATEGORICAL_FEATURES, *BINARY_FEATURES]
        train_values = train_features.loc[:, feature_names].copy()
        evaluation_values = evaluation_features.loc[:, feature_names].copy()
        for column in (*CATEGORICAL_FEATURES, *BINARY_FEATURES):
            train_values[column] = train_values[column].fillna("__MISSING__").astype(str)
            evaluation_values[column] = (
                evaluation_values[column].fillna("__MISSING__").astype(str)
            )
        model = ExplainableBoostingClassifier(
            feature_names=feature_names,
            feature_types=(
                ["continuous"] * len(numeric_features)
                + ["nominal"] * len(CATEGORICAL_FEATURES)
                + ["nominal"] * len(BINARY_FEATURES)
            ),
            max_bins=128,
            max_interaction_bins=32,
            interactions=8,
            outer_bags=2,
            inner_bags=0,
            learning_rate=0.03,
            max_rounds=3000,
            early_stopping_rounds=75,
            validation_size=0.15,
            min_samples_leaf=50,
            n_jobs=4,
            random_state=seed,
        )
        model.fit(train_values, y)
        prediction = model.predict_proba(evaluation_values)[:, 1]
        details = {
            "max_rounds": 3000,
            "interactions": 8,
            "outer_bags": 2,
            "n_terms": len(model.term_names_),
        }
        del train_values, evaluation_values, model
    elif name == "mlp":
        prediction, details = _mlp_predict(
            train_features,
            evaluation_features,
            numeric_features,
            y,
            seed,
        )
    else:
        raise ValueError(f"Unknown candidate: {name}")

    _check_probabilities(prediction, f"{name} fold {fold}")
    details["seconds"] = time.perf_counter() - started
    gc.collect()
    return prediction, details


def _load_fold_artifact(
    path: Path,
    split_id: str,
    fold: int,
    train_ids: np.ndarray,
    holdout_ids: np.ndarray,
    test_ids: np.ndarray,
    y: np.ndarray,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as artifact:
        if str(artifact["split_id"].item()) != split_id:
            raise ValueError(f"Stale split_id in {path}.")
        if int(artifact["fold"].item()) != fold:
            raise ValueError(f"Unexpected fold number in {path}.")
        indices = artifact["oof_indices"]
        if not np.array_equal(artifact["oof_ids"], train_ids[indices]):
            raise ValueError(f"OOF IDs do not match in {path}.")
        if not np.array_equal(artifact["y"], y[indices]):
            raise ValueError(f"OOF labels do not match in {path}.")
        if not np.array_equal(artifact["holdout_ids"], holdout_ids):
            raise ValueError(f"Holdout IDs do not match in {path}.")
        if not np.array_equal(artifact["test_ids"], test_ids):
            raise ValueError(f"Test IDs do not match in {path}.")
        details = json.loads(str(artifact["details"].item()))
        result = {key: artifact[key].copy() for key in (
            "oof_indices", "oof", "holdout", "test"
        )}
        result["seconds"] = (
            artifact["seconds"].copy()
            if "seconds" in artifact.files
            else np.asarray(details["seconds"])
        )
        result["details"] = details
        result["details"].pop("selected_rounds", None)
    for key in ("oof", "holdout", "test"):
        _check_probabilities(result[key], f"{path.name} {key}")
    return result


# Ghép OOF năm fold và thử rank blend với V2.
def run() -> dict[str, Any]:
    context = _load_context()
    split = context["split"]
    test = context["test"]
    y = context["y"]
    folds = context["folds"]
    test_features = test.loc[:, FEATURE_COLUMNS]
    evaluation_holdout = split.X_validation.reset_index(drop=True)
    evaluation_test = test_features.reset_index(drop=True)

    model_names = ("ebm", "logistic", "mlp")
    prediction_state = {
        name: {
            "oof": np.full(len(y), np.nan, dtype=np.float64),
            "holdout_by_fold": [],
            "test_by_fold": [],
            "folds": [],
        }
        for name in model_names
    }

    for fold, (train_indices, valid_indices) in enumerate(folds):
        fold_started = time.perf_counter()
        existing: dict[str, dict[str, Any] | None] = {}
        for name in model_names:
            existing[name] = _load_fold_artifact(
                OUT / f"round14_16_{name}_fold{fold}.npz",
                context["split_id"],
                fold,
                context["train_ids"],
                context["holdout_ids"],
                context["test_ids"],
                y,
            )

        missing = [name for name in model_names if existing[name] is None]
        if missing:
            train_x = split.X_train.iloc[train_indices].reset_index(drop=True)
            evaluation_x = pd.concat(
                [
                    split.X_train.iloc[valid_indices],
                    evaluation_holdout,
                    evaluation_test,
                ],
                ignore_index=True,
            )
            train_features, evaluation_features, numeric_features = _prepared_features(
                train_x,
                y[train_indices],
                evaluation_x,
            )
            holdout_start = len(valid_indices)
            test_start = holdout_start + len(context["holdout_ids"])
            for name in missing:
                prediction, details = _fit_candidate(
                    name,
                    train_features,
                    evaluation_features,
                    numeric_features,
                    y[train_indices],
                    fold,
                )
                valid_prediction = prediction[:holdout_start]
                holdout_prediction = prediction[holdout_start:test_start]
                test_prediction = prediction[test_start:]
                artifact_path = OUT / f"round14_16_{name}_fold{fold}.npz"
                np.savez_compressed(
                    artifact_path,
                    split_id=np.asarray(context["split_id"]),
                    fold=np.asarray(fold, dtype=np.int64),
                    oof_indices=valid_indices,
                    oof_ids=context["train_ids"][valid_indices],
                    y=y[valid_indices],
                    oof=valid_prediction,
                    holdout_ids=context["holdout_ids"],
                    holdout=holdout_prediction,
                    test_ids=context["test_ids"],
                    test=test_prediction,
                    seconds=np.asarray(details["seconds"]),
                    details=np.asarray(json.dumps(details)),
                )
                existing[name] = {
                    "oof_indices": valid_indices.copy(),
                    "oof": valid_prediction,
                    "holdout": holdout_prediction,
                    "test": test_prediction,
                    "seconds": np.asarray(details["seconds"]),
                    "details": details,
                }
            del train_x, evaluation_x, train_features, evaluation_features
            gc.collect()

        for name in model_names:
            artifact = existing[name]
            if artifact is None:
                raise RuntimeError(f"Missing completed predictions for {name} fold {fold}.")
            indices = artifact["oof_indices"]
            prediction_state[name]["oof"][indices] = artifact["oof"]
            prediction_state[name]["holdout_by_fold"].append(artifact["holdout"])
            prediction_state[name]["test_by_fold"].append(artifact["test"])
            prediction_state[name]["folds"].append(
                {
                    "fold": fold,
                    "oof": metrics(y[indices], artifact["oof"]),
                    "seconds": float(artifact["seconds"]),
                    "details": artifact["details"],
                }
            )
        print(
            f"fold={fold} completed models={','.join(model_names)} "
            f"seconds={time.perf_counter() - fold_started:.1f}",
            flush=True,
        )

    baseline_oof = context["baseline_oof"]
    baseline_holdout = context["baseline_holdout"]
    candidates: dict[str, dict[str, Any]] = {}
    candidate_predictions: dict[str, dict[str, np.ndarray]] = {}

    def rank(values: np.ndarray) -> np.ndarray:
        return pd.Series(values).rank(method="average", pct=True).to_numpy()

    specifications: list[tuple[str, str, dict[str, float]]] = []
    for name in model_names:
        for weight in (0.10, 0.20, 0.30):
            specifications.append(
                (f"prob_v2_{int((1-weight)*100)}_{name}_{int(weight*100)}", "probability", {name: weight})
            )
            if weight <= 0.20:
                specifications.append(
                    (f"rank_v2_{int((1-weight)*100)}_{name}_{int(weight*100)}", "rank", {name: weight})
                )
    for name_a, name_b in (("ebm", "logistic"), ("ebm", "mlp"), ("logistic", "mlp")):
        specifications.append(
            (
                f"prob_v2_80_{name_a}_10_{name_b}_10",
                "probability",
                {name_a: 0.10, name_b: 0.10},
            )
        )
    specifications.append(
        ("prob_v2_70_ebm_10_logistic_10_mlp_10", "probability",
         {"ebm": 0.10, "logistic": 0.10, "mlp": 0.10})
    )

    baseline_fold_metrics = [
        metrics(y[valid], baseline_oof[valid]) for _, valid in folds
    ]
    for candidate_name, method, weights in specifications:
        baseline_weight = 1.0 - sum(weights.values())
        if baseline_weight <= 0 or any(weight <= 0 for weight in weights.values()):
            raise ValueError(f"Invalid blend weights: {candidate_name}")

        def blend(values: dict[str, np.ndarray], base: np.ndarray) -> np.ndarray:
            components = [baseline_weight * (rank(base) if method == "rank" else base)]
            components.extend(
                weight * (rank(values[name]) if method == "rank" else values[name])
                for name, weight in weights.items()
            )
            return np.sum(components, axis=0)

        oof_components = {
            name: prediction_state[name]["oof"] for name in weights
        }
        holdout_components = {
            name: np.mean(prediction_state[name]["holdout_by_fold"], axis=0)
            for name in weights
        }
        test_components = {
            name: np.mean(prediction_state[name]["test_by_fold"], axis=0)
            for name in weights
        }
        oof_prediction = blend(oof_components, baseline_oof)
        holdout_prediction = blend(holdout_components, baseline_holdout)
        test_prediction = blend(test_components, context["baseline_test"])
        fold_deltas = []
        for fold_index, (_, valid) in enumerate(folds):
            fold_deltas.append(
                metrics(y[valid], oof_prediction[valid])["roc_auc"]
                - baseline_fold_metrics[fold_index]["roc_auc"]
            )
        candidates[candidate_name] = {
            "method": method,
            "weights": {"optimal_v2": baseline_weight, **weights},
            "oof": metrics(y, oof_prediction),
            "holdout": metrics(context["holdout_y"], holdout_prediction),
            "oof_roc_auc_gain_vs_v2": float(
                metrics(y, oof_prediction)["roc_auc"]
                - context["baseline_metrics"]["oof"]["roc_auc"]
            ),
            "holdout_roc_auc_gain_vs_v2": float(
                metrics(context["holdout_y"], holdout_prediction)["roc_auc"]
                - context["baseline_metrics"]["holdout"]["roc_auc"]
            ),
            "fold_delta_roc_auc": [float(value) for value in fold_deltas],
            "positive_folds": int(sum(value > 0 for value in fold_deltas)),
        }
        candidate_predictions[candidate_name] = {
            "oof": oof_prediction,
            "holdout": holdout_prediction,
            "test": test_prediction,
        }

    # Chọn bằng OOF và số fold cải thiện trước khi kiểm tra holdout.
    eligible = [
        name
        for name, result in candidates.items()
        if result["oof_roc_auc_gain_vs_v2"] >= 0.0001
        and result["positive_folds"] >= 4
    ]
    selected_by_oof = (
        max(eligible, key=lambda name: candidates[name]["oof"]["roc_auc"])
        if eligible
        else None
    )
    holdout_guard_passed = False
    if selected_by_oof is not None:
        selected_result = candidates[selected_by_oof]
        holdout_guard_passed = (
            selected_result["holdout_roc_auc_gain_vs_v2"] >= 0.00005
            and selected_result["holdout"]["pr_auc"]
            >= context["baseline_metrics"]["holdout"]["pr_auc"] - 0.00005
        )

    model_results: dict[str, dict[str, Any]] = {}
    for name in model_names:
        state = prediction_state[name]
        oof = state["oof"]
        holdout = np.mean(state["holdout_by_fold"], axis=0)
        test_prediction = np.mean(state["test_by_fold"], axis=0)
        if not np.isfinite(oof).all():
            raise ValueError(f"{name} OOF predictions are incomplete.")
        model_results[name] = {
            "oof": metrics(y, oof),
            "holdout": metrics(context["holdout_y"], holdout),
            "folds": state["folds"],
        }
        np.savez_compressed(
            OUT / f"{name}_predictions.npz",
            split_id=np.asarray(context["split_id"]),
            train_ids=context["train_ids"],
            y=y,
            oof=oof,
            holdout_ids=context["holdout_ids"],
            holdout_y=context["holdout_y"],
            holdout=holdout,
            test_ids=context["test_ids"],
            test=test_prediction,
        )
        _check_probabilities(holdout, f"{name} holdout")
        _check_probabilities(test_prediction, f"{name} test")

    submission_meta = None
    if selected_by_oof is not None and holdout_guard_passed:
        submission_path = ROOT / "outputs" / "submissions" / "final_submission_optimal_v4.csv"
        if submission_path.exists():
            raise FileExistsError(f"Refusing to overwrite {submission_path}.")
        sample_path = ROOT / "datasets" / "raw" / "sample_submission.csv"
        sample = pd.read_csv(sample_path)
        submission = pd.DataFrame(
            {
                "id": context["test_ids"],
                "is_fraud": candidate_predictions[selected_by_oof]["test"],
            }
        )
        if (
            list(submission.columns) != list(sample.columns)
            or not np.array_equal(submission["id"].to_numpy(), sample["id"].to_numpy())
            or submission["id"].duplicated().any()
            or not submission["is_fraud"].between(0, 1).all()
            or not np.isfinite(submission["is_fraud"]).all()
        ):
            raise ValueError("Optimal V4 submission contract failed.")
        submission.to_csv(submission_path, index=False)
        readback = pd.read_csv(submission_path)
        if (
            list(readback.columns) != list(sample.columns)
            or len(readback) != len(sample)
            or not np.array_equal(readback["id"].to_numpy(), sample["id"].to_numpy())
            or not np.allclose(
                readback["is_fraud"].to_numpy(),
                submission["is_fraud"].to_numpy(),
                rtol=0,
                atol=1e-12,
            )
        ):
            raise ValueError("Optimal V4 submission readback failed.")
        submission_meta = {
            "path": str(submission_path.relative_to(ROOT)),
            "rows": len(submission),
            "sha256": hashlib.sha256(submission_path.read_bytes()).hexdigest(),
            "schema": list(submission.columns),
            "ids_match_sample_submission_order": True,
            "probability_min": float(submission["is_fraud"].min()),
            "probability_max": float(submission["is_fraud"].max()),
        }

    metrics_report = {
        "split_id": context["split_id"],
        "folds": FOLD_COUNT,
        "fold_seed": FOLD_SEED,
        "baseline_optimal_v2": context["baseline_metrics"],
        "models": model_results,
        "blends": candidates,
        "selection": {
            "eligible_by_oof_and_folds": eligible,
            "selected_by_oof": selected_by_oof,
            "holdout_guard_passed": holdout_guard_passed,
        },
    }
    manifest = {
        "experiment": "optimal_v4",
        "split_id": context["split_id"],
        "folds": FOLD_COUNT,
        "fold_seed": FOLD_SEED,
        "inner_target_encoding_folds": INNER_FOLD_COUNT,
        "inner_target_encoding_seed": INNER_FOLD_SEED,
        "external_data_used": False,
        "kaggle_uploaded": False,
        "baseline": context["baseline_metrics"],
        "models": model_results,
        "blends": candidates,
        "selection": metrics_report["selection"],
        "submission": submission_meta,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics_report, indent=2), encoding="utf-8")
    (OUT / "final_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("run",))
    arguments = parser.parse_args()
    if arguments.stage == "run":
        run()
