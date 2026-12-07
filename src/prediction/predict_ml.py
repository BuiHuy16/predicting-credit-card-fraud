"""Tiện ích suy luận và tạo submission cho pipeline ML."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from ..data.loading import FEATURE_COLUMNS, ID_COLUMN, load_test, load_train
from ..data.splitting import load_split
from ..evaluation.metrics import compute_metrics
from ..models.ml import MLPipeline

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("predict_ml")

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# Nạp pipeline đã fit cùng bước xử lý đặc trưng.
def load_pipeline(model_path: str | Path) -> MLPipeline:
    """Nạp artifact MLPipeline đã tuần tự hóa từ đĩa."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found at {path}")
    pipeline = joblib.load(path)
    if not isinstance(pipeline, MLPipeline):
        logger.warning(
            "Loaded object is of type %s, expected MLPipeline.", type(pipeline).__name__
        )
    return pipeline


# Trả xác suất fraud thay vì nhãn sau threshold.
def predict_probabilities(
    pipeline: MLPipeline,
    frame: pd.DataFrame,
    id_column: str = ID_COLUMN,
) -> pd.DataFrame:
    """Dự đoán xác suất lớp dương (is_fraud) cho DataFrame.

    Trả DataFrame có cột [id, is_fraud] theo đúng thứ tự hàng đầu vào.
    """
    if id_column not in frame.columns:
        raise ValueError(f"Input DataFrame must contain id column: {id_column!r}")

    features = frame.loc[:, list(FEATURE_COLUMNS)]
    probabilities = pipeline.predict_fraud_probability(features)

    # Kiểm tra xác suất đầu ra
    if not np.isfinite(probabilities).all():
        raise ValueError("Predicted probabilities contain NaN or infinite values.")
    if (probabilities < 0.0).any() or (probabilities > 1.0).any():
        raise ValueError("Predicted probabilities fall outside the [0, 1] range.")

    return pd.DataFrame(
        {
            id_column: frame[id_column].values,
            "is_fraud": probabilities,
        }
    )


# Giữ đúng thứ tự ID và schema mẫu khi xuất submission.
def generate_submission(
    model_path: str | Path,
    test_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> Path:
    """Tạo CSV submission từ test.csv đúng định dạng Kaggle."""
    pipeline = load_pipeline(model_path)
    logger.info("Loading test data (path=%s)...", test_path or "default")
    test_df = load_test(test_path)

    logger.info("Running inference on %d test rows...", len(test_df))
    submission_df = predict_probabilities(pipeline, test_df)

    if output_path is None:
        model_name = Path(model_path).stem
        out_dir = Path("outputs/submissions")
        out_dir.mkdir(parents=True, exist_ok=True)
        final_out_path = out_dir / f"{model_name}_submission.csv"
    else:
        final_out_path = Path(output_path)
        final_out_path.parent.mkdir(parents=True, exist_ok=True)

    submission_df.to_csv(final_out_path, index=False)
    logger.info("Submission successfully written to %s", final_out_path)
    return final_out_path


def _resolve_project_path(raw_path: str | Path) -> Path:
    """Nếu đường dẫn cấu hình chưa tuyệt đối, xác định nó theo PROJECT_ROOT."""
    path = Path(raw_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def run_prediction_from_config(
    config_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Chọn mô hình tốt nhất từ results.csv, xuất dự đoán validation/test và ghi submission.csv."""
    cfg_file = Path(config_path)
    if not cfg_file.is_file():
        cfg_file = _resolve_project_path(config_path)
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(cfg_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    paths_cfg = config.get("paths", {})
    eval_cfg = config.get("evaluation", {})
    primary_metric = str(eval_cfg.get("primary_metric", "roc_auc"))
    secondary_metric = str(eval_cfg.get("secondary_metric", "pr_auc"))
    threshold = float(eval_cfg.get("default_threshold", 0.50))

    results_csv_path = _resolve_project_path(
        paths_cfg.get("results_csv", "experiments/ml/results.csv")
    )
    if not results_csv_path.is_file():
        raise FileNotFoundError(f"Experiment results CSV not found: {results_csv_path}")

    results_df = pd.read_csv(results_csv_path)
    if results_df.empty:
        raise ValueError(f"Experiment results CSV is empty: {results_csv_path}")

    sort_cols = [primary_metric]
    if secondary_metric in results_df.columns and secondary_metric != primary_metric:
        sort_cols.append(secondary_metric)

    best_row = results_df.sort_values(by=sort_cols, ascending=False).iloc[0]
    run_id = str(best_row["run_id"])
    artifact_rel = Path(str(best_row["artifact_path"]).replace("\\", "/"))
    model_path = _resolve_project_path(artifact_rel)

    logger.info(
        "Selected best model run_id=%s (model=%s, %s=%.6f, %s=%.6f)",
        run_id,
        best_row["model"],
        primary_metric,
        float(best_row[primary_metric]),
        secondary_metric,
        float(best_row[secondary_metric]),
    )

    pipeline = load_pipeline(model_path)

    train_data_path = _resolve_project_path(
        paths_cfg.get("train_data", "datasets/raw/train.csv")
    )
    test_data_path = _resolve_project_path(
        paths_cfg.get("test_data", "datasets/raw/test.csv")
    )
    val_ids_path = _resolve_project_path(
        paths_cfg.get("validation_ids", "experiments/validation/validation_ids_seed42.csv")
    )
    val_preds_dir = _resolve_project_path(
        paths_cfg.get("validation_predictions_dir", "outputs/predictions/validation")
    )
    test_preds_dir = _resolve_project_path(
        paths_cfg.get("test_predictions_dir", "outputs/submissions")
    )
    val_preds_dir.mkdir(parents=True, exist_ok=True)
    test_preds_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading train data and official validation split from %s...", val_ids_path)
    train_df = load_train(train_data_path)
    split = load_split(train_df, validation_ids_path=val_ids_path)

    logger.info("Predicting OOF validation probabilities (%d rows)...", len(split.validation_ids))
    val_probs = pipeline.predict_fraud_probability(split.X_validation)
    if not np.isfinite(val_probs).all():
        raise ValueError("Validation probabilities contain NaN or infinite values.")
    if (val_probs < 0.0).any() or (val_probs > 1.0).any():
        raise ValueError("Validation probabilities fall outside the [0, 1] range.")

    val_metrics = compute_metrics(split.y_validation, val_probs, threshold=threshold)
    logger.info(
        "Verified Validation Metrics [%s] -> ROC-AUC: %.6f | PR-AUC: %.6f",
        run_id,
        val_metrics["roc_auc"],
        val_metrics["pr_auc"],
    )

    val_pred_df = pd.DataFrame(
        {
            ID_COLUMN: split.validation_ids,
            "y_true": split.y_validation,
            "is_fraud": val_probs,
        }
    )
    val_pred_path = val_preds_dir / f"{run_id}_val_predictions.csv"
    val_pred_df.to_csv(val_pred_path, index=False)
    logger.info("Validation OOF predictions written to: %s", val_pred_path)

    logger.info("Loading test data from %s...", test_data_path)
    test_df = load_test(test_data_path)
    logger.info("Predicting test probabilities (%d rows)...", len(test_df))
    test_pred_df = predict_probabilities(pipeline, test_df)

    run_submission_path = test_preds_dir / f"{run_id}_submission.csv"
    test_pred_df.to_csv(run_submission_path, index=False)
    logger.info("Run-specific test predictions written to: %s", run_submission_path)

    final_submission_path = (
        Path(output_path) if output_path is not None else test_preds_dir / "submission.csv"
    )
    final_submission_path.parent.mkdir(parents=True, exist_ok=True)
    test_pred_df.to_csv(final_submission_path, index=False)
    logger.info("Primary Kaggle submission written to: %s", final_submission_path)

    return {
        "run_id": run_id,
        "model": str(best_row["model"]),
        "metrics": val_metrics,
        "val_pred_path": str(val_pred_path),
        "run_submission_path": str(run_submission_path),
        "submission_path": str(final_submission_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict fraud probabilities using a trained ML pipeline."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file to auto-select best model from results.csv.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to serialized ML pipeline (.joblib).",
    )
    parser.add_argument(
        "--test-path",
        type=str,
        default=None,
        help="Optional path to test.csv. Uses datasets/raw/test.csv if not provided.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to output submission CSV.",
    )
    args = parser.parse_args()

    if not args.config and not args.model_path:
        parser.error("Either --config or --model-path must be provided.")

    if args.model_path:
        generate_submission(
            model_path=args.model_path,
            test_path=args.test_path,
            output_path=args.output,
        )
    else:
        run_prediction_from_config(
            config_path=args.config,
            output_path=args.output,
        )


if __name__ == "__main__":
    main()
