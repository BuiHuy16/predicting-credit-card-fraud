"""Export model evaluation from saved models, predictions, and training logs.

Read-only with respect to all original experiment artifacts. No model fitting.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from src.models.ml_features import MLFeatureEngineer


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "evaluation" / "model_analysis"
SPLIT = "stratified-holdout-v1-seed42-val20-34abc885ee94"
THRESHOLD = 0.5
ML_RUNS = [
    "20261130_183832_logistic_regression_seed42",
    "20261130_183917_random_forest_seed42",
    "20261130_183951_xgboost_seed42",
    "20261130_184010_lightgbm_seed42",
    "20261130_184059_catboost_seed42",
    "20261130_191040_xgboost_seed42",
    "20261130_191111_lightgbm_seed42",
]
DL_RUNS = [
    "dl_mlp_seed42_baseline_v1",
    "dl_mlp_seed42_baseline_v2",
    "dl_mlp_seed42_tune_dropout030_v2",
    "dl_mlp_seed42_tune_lr0005_v2",
    "dl_mlp_seed42_tune_posweight_v2",
]


def save_chart(name: str) -> None:
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close()


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    pred = p >= THRESHOLD
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc_ap": average_precision_score(y, p),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def checked_predictions(path: Path, ids: np.ndarray, y: np.ndarray, run: str) -> np.ndarray:
    frame = pd.read_csv(path)
    assert len(frame) == len(ids) and np.array_equal(frame.id.to_numpy(), ids), path
    assert np.array_equal(frame.y_true.to_numpy().astype(int), y), path
    if "split_id" in frame:
        assert (frame.split_id == SPLIT).all(), path
    if "run_id" in frame:
        assert (frame.run_id == run).all(), path
    p = frame.is_fraud.to_numpy(dtype=float)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), path
    return p


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(ROOT / "datasets/raw/train.csv")
    val_ids = pd.read_csv(ROOT / "experiments/validation/validation_ids_seed42.csv").id.to_numpy()
    is_val = raw.id.isin(val_ids)
    train, val = raw.loc[~is_val], raw.loc[is_val]
    assert len(train) == 559968 and len(val) == 139992
    assert np.array_equal(val.id.to_numpy(), val_ids)
    y_train = train.is_fraud.to_numpy(dtype=int)
    y_val = val.is_fraud.to_numpy(dtype=int)
    x_train = train.drop(columns=["id", "is_fraud"])
    x_val = val.drop(columns=["id", "is_fraud"])
    assert y_train.sum() == 9351 and y_val.sum() == 2338

    # Recreate the deterministic 5-fold target encoding used for model fitting.
    # This fits only feature statistics to the original training partition.
    x_train_oof = MLFeatureEngineer().fit_transform(x_train, y_train)
    ml_rows, importance_rows = [], []
    selected = "20261130_191040_xgboost_seed42"
    selected_p = None
    for run in ML_RUNS:
        manifest = json.loads((ROOT / "experiments/ml/run_manifests" / f"{run}.json").read_text(encoding="utf-8"))
        assert manifest["split_id"] == SPLIT
        model = joblib.load(ROOT / "outputs/models" / f"{run}.joblib")
        train_features = x_train_oof if model.feature_engineer is not None else x_train
        p_train = model.estimator.predict_proba(model.preprocessor.transform(train_features))[:, 1]
        p_val = checked_predictions(ROOT / "outputs/predictions/validation" / f"{run}_val_predictions.csv", val.id.to_numpy(), y_val, run)
        # Verify the loaded model matches its frozen validation predictions.
        p_val_model = model.predict_fraud_probability(x_val)
        assert np.max(np.abs(p_val_model - p_val)) < 2e-5, run
        a, b = scores(y_train, p_train), scores(y_val, p_val)
        assert abs(b["roc_auc"] - manifest["metrics"]["roc_auc"]) < 1e-6
        ml_rows.append({"run_id": run, "model": manifest["model"], "split_id": SPLIT,
                        "train_rows": len(train), "validation_rows": len(val), "threshold": THRESHOLD,
                        "train_roc_auc": a["roc_auc"], "validation_roc_auc": b["roc_auc"],
                        "roc_auc_gap_train_minus_validation": a["roc_auc"] - b["roc_auc"],
                        "train_pr_auc_ap": a["pr_auc_ap"], "validation_pr_auc_ap": b["pr_auc_ap"],
                        "pr_auc_gap_train_minus_validation": a["pr_auc_ap"] - b["pr_auc_ap"],
                        **{f"validation_{key}": b[key] for key in ("precision", "recall", "f1", "tn", "fp", "fn", "tp")}})
        estimator = model.estimator
        names = model.preprocessor.get_feature_names_out()
        if hasattr(estimator, "feature_importances_"):
            values = np.asarray(estimator.feature_importances_)
            method = {"random_forest": "mean_decrease_impurity", "xgboost": "normalized_gain",
                      "lightgbm": "split_count", "catboost": "prediction_values_change"}[manifest["model"]]
        elif hasattr(estimator, "coef_"):
            values = np.abs(estimator.coef_[0])
            method = "absolute_coefficient_after_preprocessing"
        else:
            continue
        assert len(names) == len(values), run
        for name, value in zip(names, values):
            importance_rows.append({"run_id": run, "model": manifest["model"], "method": method,
                                    "transformed_feature": name, "importance": float(value)})
        if run == selected:
            selected_p = p_val

    ml = pd.DataFrame(ml_rows)
    ml.to_csv(OUT / "ml_train_validation_gap.csv", index=False, float_format="%.9f")
    importance = pd.DataFrame(importance_rows)
    importance.to_csv(OUT / "ml_feature_importance.csv", index=False, float_format="%.9f")
    top = importance[importance.run_id == selected].nlargest(15, "importance").iloc[::-1]
    plt.figure(figsize=(9, 6))
    plt.barh(top.transformed_feature, top.importance, color="#29678a")
    plt.xlabel("Normalized XGBoost gain")
    plt.title("Enhanced XGBoost: top transformed features")
    save_chart("ml_feature_importance_top15.png")
    plt.figure(figsize=(9, 4))
    plt.barh(ml.run_id.str.replace("20261130_", "", regex=False), ml.roc_auc_gap_train_minus_validation)
    plt.axvline(0, color="black", linewidth=0.7)
    plt.xlabel("Train ROC-AUC − validation ROC-AUC")
    save_chart("ml_train_validation_gap.png")

    # Error analysis on the frozen enhanced XGBoost predictions, at the protocol threshold.
    assert selected_p is not None
    errors = val[["id", "channel", "merchant_category"]].copy()
    errors["y_true"] = y_val
    errors["probability"] = selected_p
    errors["prediction"] = (selected_p >= THRESHOLD).astype(int)
    errors["outcome"] = np.select(
        [(errors.y_true == 1) & (errors.prediction == 1),
         (errors.y_true == 1) & (errors.prediction == 0),
         (errors.y_true == 0) & (errors.prediction == 1)],
        ["TP", "FN", "FP"], default="TN")
    errors["score_band"] = pd.cut(selected_p, [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.000001], right=False,
                                  labels=["[0,.01)", "[.01,.05)", "[.05,.1)", "[.1,.25)",
                                          "[.25,.5)", "[.5,.75)", "[.75,1]"])
    profile = errors.groupby(["score_band", "outcome"], observed=False).size().unstack(fill_value=0)
    profile = profile.reindex(columns=["TN", "FP", "FN", "TP"], fill_value=0)
    profile.to_csv(OUT / "ml_error_score_bands.csv")
    channel = errors.groupby(["channel", "outcome"], observed=False).size().unstack(fill_value=0)
    channel = channel.reindex(columns=["TN", "FP", "FN", "TP"], fill_value=0)
    channel.to_csv(OUT / "ml_error_by_channel.csv")
    profile[["FP", "FN"]].plot(kind="bar", figsize=(9, 4), color=["#d67a31", "#a83b47"])
    plt.ylabel("Validation errors")
    plt.xticks(rotation=30, ha="right")
    save_chart("ml_error_score_bands.png")

    dl_rows, curve_rows = [], []
    for run in DL_RUNS:
        folder = ROOT / "experiments/dl" / run
        meta = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        assert meta["split_id"] == SPLIT
        p = checked_predictions(folder / "validation_probabilities.csv", val.id.to_numpy(), y_val, run)
        s = scores(y_val, p)
        assert abs(s["roc_auc"] - meta["validation_roc_auc"]) < 1e-6
        dl_rows.append({"run_id": run, "split_id": SPLIT, "validation_rows": len(val),
                        "validation_fraud": int(y_val.sum()), "threshold": THRESHOLD, **s,
                        "best_epoch": meta["best_epoch"]})
        log = pd.read_csv(folder / "train_log.csv")
        assert int(log.epoch.max()) >= meta["best_epoch"]
        log.insert(0, "run_id", run)
        curve_rows.append(log)
    dl = pd.DataFrame(dl_rows)
    dl.to_csv(OUT / "dl_validation_threshold_metrics.csv", index=False, float_format="%.9f")
    curves = pd.concat(curve_rows, ignore_index=True)
    curves.to_csv(OUT / "dl_learning_curves.csv", index=False, float_format="%.9f")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    for run, group in curves.groupby("run_id", sort=False):
        label = run.replace("dl_mlp_seed42_", "")
        loss_ax = axes[1] if "posweight" in run else axes[0]
        loss_ax.plot(group.epoch, group.train_loss, label=f"{label} train", linestyle="--")
        loss_ax.plot(group.epoch, group.validation_loss, label=f"{label} val")
        axes[2].plot(group.epoch, group.validation_roc_auc, label=label)
    axes[0].set(title="Unweighted BCE loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Weighted BCE loss", xlabel="Epoch", ylabel="Loss")
    axes[2].set(title="Validation ROC-AUC", xlabel="Epoch", ylabel="ROC-AUC")
    axes[0].legend(fontsize=7, ncol=2)
    axes[1].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    save_chart("dl_learning_curves.png")
    best = dl.loc[dl.run_id == "dl_mlp_seed42_tune_lr0005_v2"].iloc[0]
    cm = np.array([[best.tn, best.fp], [best.fn, best.tp]], dtype=int)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, f"{value:,}", ha="center", va="center", color="black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Pred 0", "Pred 1"],
           yticklabels=["True 0", "True 1"], title="MLP lr0005: validation confusion matrix, p ≥ 0.50")
    save_chart("dl_confusion_matrix_best_mlp.png")
    # Scores and submission filenames are recorded in docs/06_KAGGLE_RESULTS.md.
    kaggle_rows = [
        ("MLP", "submission_dl_tuned_v2_trial.csv", 0.94320, 0.93858),
        ("XGBoost", "final_submission_xgboost_20261130.csv", 0.94603, 0.94246),
        ("ML/DL Ensemble", "final_submission_ml_dl_ensemble.csv", 0.94678, 0.94290),
        ("Optimized Rank Ensemble", "final_submission_optimized.csv", 0.94658, 0.94245),
        ("CV Ensemble", "final_submission_cv_ensemble.csv", 0.94638, 0.94242),
        ("Optimal V1", "final_submission_optimal_v1_round6.csv", 0.94951, 0.94619),
        ("Optimal V2", "final_submission_optimal_v2.csv", 0.94970, 0.94702),
        ("Optimal V3", "final_submission_optimal_v3.csv", 0.94957, 0.94710),
        ("Optimal V4", "final_submission_optimal_v4.csv", 0.94978, 0.94718),
        ("Optimal V5", "final_submission_optimal_v5.csv", 0.94976, 0.94723),
        ("Optimal V6", "final_submission_optimal_v6.csv", 0.95017, 0.94746),
        ("Optimal V7", "final_submission_optimal_v7.csv", 0.95024, 0.94738),
    ]
    kaggle = pd.DataFrame(kaggle_rows, columns=["submission", "file_name", "public_roc_auc", "private_roc_auc"])
    kaggle.to_csv(OUT / "kaggle_submissions.csv", index=False, float_format="%.5f")
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(kaggle))
    ax.plot(x, kaggle.public_roc_auc, "o-", label="Public")
    ax.plot(x, kaggle.private_roc_auc, "s-", label="Private")
    ax.set(xticks=x, xticklabels=kaggle.submission, ylabel="ROC-AUC", title="12 Kaggle submissions: user-supplied scores")
    ax.tick_params(axis="x", labelrotation=45)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    ax.legend()
    save_chart("kaggle_scores.png")
    print(f"Exported model evaluation tables/charts to {OUT}")
    print(ml[["model", "train_roc_auc", "validation_roc_auc", "roc_auc_gap_train_minus_validation"]].to_string(index=False))
    print(dl[["run_id", "precision", "recall", "f1", "tn", "fp", "fn", "tp"]].to_string(index=False))


if __name__ == "__main__":
    main()
