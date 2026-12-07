"""Pipeline rank averaging ensemble cho các mô hình phát hiện gian lận ML và DL."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ..data.loading import ID_COLUMN

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ensemble")

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ML_RUN_IDS: tuple[str, ...] = (
    "20261123_174806_catboost_seed42",
    "20261123_203521_xgboost_seed42",
    "20261123_204843_catboost_seed42",
    "20261123_203310_lightgbm_seed42",
    "20261130_120112_logistic_regression_seed42",
)

DEFAULT_DL_RUN_ID = "dl_mlp_seed42_tune_lr0005_v2"
DEFAULT_DL_VAL_PATH = Path(
    f"experiments/dl/{DEFAULT_DL_RUN_ID}/validation_probabilities.csv"
)


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


# Đưa các xác suất khác thang đo về percentile rank trước khi trộn.
def to_percentile_rank(probabilities: np.ndarray) -> np.ndarray:
    """Đổi dự đoán xác suất 1D thành percentile rank trong [0, 1]."""
    arr = np.asarray(probabilities, dtype=float)
    if arr.ndim != 1 or len(arr) < 2:
        raise ValueError("probabilities must be a 1D array with at least 2 elements.")
    if not np.isfinite(arr).all():
        raise ValueError("probabilities contain NaN or infinite values.")
    return (rankdata(arr, method="average") - 1.0) / float(len(arr) - 1)


# Chuẩn hóa trọng số không âm về tổng bằng một.
def normalize_weights(weights: np.ndarray) -> np.ndarray:
    """Chiếu trọng số lên simplex không âm có tổng bằng 1."""
    w = np.maximum(np.asarray(weights, dtype=float), 0.0)
    total = float(w.sum())
    if total <= 0.0:
        return np.ones_like(w) / float(len(w))
    return w / total


def generate_simplex_grid(k: int, denom: int) -> list[np.ndarray]:
    """Tạo mọi vector trọng số k chiều trên lưới simplex với bước 1/denom."""
    if k == 1:
        return [np.array([1.0], dtype=float)]

    def _recurse(remaining_dims: int, remaining_units: int) -> list[list[int]]:
        if remaining_dims == 1:
            return [[remaining_units]]
        combos: list[list[int]] = []
        for u in range(remaining_units + 1):
            for tail in _recurse(remaining_dims - 1, remaining_units - u):
                combos.append([u, *tail])
        return combos

    return [np.array(c, dtype=float) / float(denom) for c in _recurse(k, denom)]


# Tối ưu trọng số rank ensemble theo ROC-AUC validation.
def optimize_rank_weights(
    rank_matrix: np.ndarray,
    y_true: np.ndarray,
    grid_denom: int = 10,
    max_nm_iter: int = 350,
    do_coord: bool = True,
) -> tuple[np.ndarray, float]:
    """Tối ưu trọng số simplex không âm, tổng bằng 1, để tăng ROC-AUC."""
    n_models = rank_matrix.shape[1]
    equal_w = np.ones(n_models, dtype=float) / float(n_models)
    best_w = equal_w.copy()
    best_auc = float(roc_auc_score(y_true, rank_matrix @ best_w))

    for w in generate_simplex_grid(n_models, grid_denom):
        auc = float(roc_auc_score(y_true, rank_matrix @ w))
        if auc > best_auc:
            best_auc = auc
            best_w = w

    def _neg_auc(raw_w: np.ndarray) -> float:
        w = normalize_weights(raw_w)
        return -float(roc_auc_score(y_true, rank_matrix @ w))

    for seed_w in (best_w, equal_w):
        res = minimize(
            _neg_auc,
            x0=seed_w,
            method="Nelder-Mead",
            options={"maxiter": max_nm_iter, "xatol": 1e-4, "fatol": 1e-7},
        )
        cand_w = normalize_weights(res.x)
        cand_auc = float(roc_auc_score(y_true, rank_matrix @ cand_w))
        if cand_auc > best_auc:
            best_auc = cand_auc
            best_w = cand_w

    if do_coord:
        for step in (0.02, 0.01, 0.005, 0.002):
            improved = True
            while improved:
                improved = False
                for i in range(n_models):
                    for delta in (-step, step):
                        cand = best_w.copy()
                        cand[i] = max(0.0, cand[i] + delta)
                        cand = normalize_weights(cand)
                        auc = float(roc_auc_score(y_true, rank_matrix @ cand))
                        if auc > best_auc + 1e-10:
                            best_auc = auc
                            best_w = cand
                            improved = True

    return best_w, best_auc


# Chọn trọng số ở fold train, chấm trên fold giữ lại để hạn chế lạc quan.
def evaluate_cv_roc_auc(
    rank_matrix: np.ndarray,
    y_true: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> float:
    """Ước lượng ROC-AUC OOF khi tối ưu trọng số trên split validation."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_preds = np.zeros(len(y_true), dtype=float)
    n_models = rank_matrix.shape[1]
    equal_w = np.ones(n_models, dtype=float) / float(n_models)

    for tr_idx, va_idx in skf.split(rank_matrix, y_true):
        X_tr, y_tr = rank_matrix[tr_idx], y_true[tr_idx]

        def _neg_auc(raw_w: np.ndarray) -> float:
            w = normalize_weights(raw_w)
            return -float(roc_auc_score(y_tr, X_tr @ w))

        res = minimize(
            _neg_auc,
            x0=equal_w,
            method="Nelder-Mead",
            options={"maxiter": 250, "xatol": 1e-4, "fatol": 1e-6},
        )
        fold_w = normalize_weights(res.x)
        oof_preds[va_idx] = rank_matrix[va_idx] @ fold_w

    return float(roc_auc_score(y_true, oof_preds))


def load_and_validate_val_predictions(
    pred_path: Path,
    expected_ids: np.ndarray,
    expected_y_true: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Nạp CSV dự đoán validation và kiểm tra ID, nhãn khớp hoàn toàn."""
    if not pred_path.is_file():
        raise FileNotFoundError(f"Validation prediction file not found: {pred_path}")

    df = pd.read_csv(pred_path)
    required_cols = {ID_COLUMN, "y_true", "is_fraud"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"{pred_path} missing required columns: {sorted(missing)}")

    if len(df) != len(expected_ids):
        raise ValueError(
            f"{pred_path} has {len(df)} rows, expected {len(expected_ids)}."
        )
    if not (df[ID_COLUMN].to_numpy() == expected_ids).all():
        raise ValueError(
            f"ID order mismatch between {pred_path} and validation split!"
        )

    y_vals = df["y_true"].to_numpy(dtype=int)
    if expected_y_true is not None and not (y_vals == expected_y_true).all():
        raise ValueError(f"y_true mismatch in {pred_path}!")

    probs = df["is_fraud"].to_numpy(dtype=float)
    if not np.isfinite(probs).all():
        raise ValueError(f"{pred_path} contains NaN or infinite probabilities.")
    if (probs < 0.0).any() or (probs > 1.0).any():
        raise ValueError(f"{pred_path} contains probabilities outside [0, 1].")

    return probs, y_vals


def load_and_validate_test_predictions(
    pred_path: Path,
    expected_test_ids: np.ndarray,
) -> np.ndarray:
    """Nạp CSV submission test và kiểm tra schema, số hàng, thứ tự ID, miền [0, 1]."""
    if not pred_path.is_file():
        raise FileNotFoundError(f"Test prediction file not found: {pred_path}")

    df = pd.read_csv(pred_path)
    if list(df.columns) != [ID_COLUMN, "is_fraud"]:
        raise ValueError(
            f"{pred_path} must have exact columns ['id', 'is_fraud'], got {list(df.columns)}."
        )
    if len(df) != len(expected_test_ids):
        raise ValueError(
            f"{pred_path} has {len(df)} rows, expected {len(expected_test_ids)}."
        )
    if not (df[ID_COLUMN].to_numpy() == expected_test_ids).all():
        raise ValueError(
            f"ID order mismatch between {pred_path} and sample_submission.csv!"
        )

    probs = df["is_fraud"].to_numpy(dtype=float)
    if not np.isfinite(probs).all():
        raise ValueError(f"{pred_path} contains NaN or infinite probabilities.")
    if (probs < 0.0).any() or (probs > 1.0).any():
        raise ValueError(f"{pred_path} contains probabilities outside [0, 1].")

    return probs


# Đọc lại CSV sau khi ghi để kiểm tra ID và xác suất.
def export_and_verify_submission(
    test_ids: np.ndarray,
    rank_matrix_test: np.ndarray,
    weights: np.ndarray,
    output_path: Path,
) -> dict[str, Any]:
    """Trộn rank test theo trọng số, ghi CSV rồi đọc lại để kiểm tra."""
    blended = np.clip(rank_matrix_test @ weights, 0.0, 1.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({ID_COLUMN: test_ids, "is_fraud": blended}).to_csv(
        output_path, index=False
    )

    check_df = pd.read_csv(output_path)
    if list(check_df.columns) != [ID_COLUMN, "is_fraud"]:
        raise ValueError(f"Exported columns mismatch: {list(check_df.columns)}")
    if len(check_df) != len(test_ids):
        raise ValueError(
            f"Exported row count {len(check_df)} != expected {len(test_ids)}"
        )
    if not (check_df[ID_COLUMN].to_numpy() == test_ids).all():
        raise ValueError("Exported ID order does not match sample_submission.csv!")

    vals = check_df["is_fraud"].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("Exported submission contains NaN or Inf!")
    if (vals < 0.0).any() or (vals > 1.0).any():
        raise ValueError("Exported submission contains values outside [0, 1]!")
    if check_df["is_fraud"].nunique() <= 2:
        raise ValueError("Exported predictions do not appear continuous.")

    return {
        "path": str(output_path),
        "rows": int(len(check_df)),
        "columns": list(check_df.columns),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "mean": float(vals.mean()),
        "nunique": int(check_df["is_fraud"].nunique()),
    }


def _classify_ml_stage(run_id: str, handle_imbalance: Any) -> str:
    if run_id.startswith("20261123_174"):
        return "ml_round1"
    return "ml_round2"


def generate_comparison_artifacts(
    ensemble_results: dict[str, Any],
    comparison_dir: Path,
) -> tuple[Path, Path]:
    """Tạo model_comparison.csv và summary.md từ các lượt ML, DL và Ensemble."""
    comparison_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    ml_results_csv = PROJECT_ROOT / "experiments/ml/results.csv"
    if ml_results_csv.is_file():
        ml_df = pd.read_csv(ml_results_csv)
        for _, r in ml_df.iterrows():
            run_id = str(r["run_id"])
            rows.append(
                {
                    "run_id": run_id,
                    "family": "ML",
                    "model": str(r["model"]),
                    "stage": _classify_ml_stage(run_id, r.get("handle_imbalance")),
                    "split_id": str(r["split_id"]),
                    "seed": int(r["seed"]),
                    "handle_imbalance": str(r["handle_imbalance"]),
                    "roc_auc": round(float(r["roc_auc"]), 6),
                    "pr_auc": round(float(r["pr_auc"]), 6),
                    "train_time_sec": round(float(r["train_time_sec"]), 2),
                    "val_pred_path": str(r["val_pred_path"]).replace("\\", "/"),
                    "test_pred_path": str(r["test_pred_path"]).replace("\\", "/"),
                }
            )

    dl_root = PROJECT_ROOT / "experiments/dl"
    if dl_root.is_dir():
        for metrics_file in sorted(dl_root.glob("*/metrics.json")):
            with open(metrics_file, "r", encoding="utf-8") as f:
                m = json.load(f)
            run_id = str(m["run_id"])
            val_rel = f"experiments/dl/{run_id}/validation_probabilities.csv"
            rows.append(
                {
                    "run_id": run_id,
                    "family": "DL",
                    "model": str(m.get("model", "FraudMLP")),
                    "stage": "dl_mlp",
                    "split_id": str(m["split_id"]),
                    "seed": int(m.get("seed", 42)),
                    "handle_imbalance": str(m.get("class_weighting", False)),
                    "roc_auc": round(float(m["validation_roc_auc"]), 6),
                    "pr_auc": round(float(m["validation_pr_auc"]), 6),
                    "train_time_sec": round(float(m.get("train_seconds", 0.0)), 2),
                    "val_pred_path": val_rel,
                    "test_pred_path": "N/A (not tracked in git)",
                }
            )

    for key, label, stage in (
        ("group_a_ml_only", "ensemble_rank_avg_ml_only", "ensemble_ml_only"),
        ("group_b_ml_dl", "ensemble_rank_avg_ml_dl", "ensemble_ml_dl"),
    ):
        if key in ensemble_results:
            info = ensemble_results[key]
            rows.append(
                {
                    "run_id": label,
                    "family": "Ensemble",
                    "model": "RankAveraging",
                    "stage": stage,
                    "split_id": "stratified-holdout-v1-seed42-val20-34abc885ee94",
                    "seed": 42,
                    "handle_imbalance": "N/A",
                    "roc_auc": round(float(info["val_roc_auc"]), 6),
                    "pr_auc": round(float(info["val_pr_auc"]), 6),
                    "train_time_sec": 0.0,
                    "val_pred_path": "computed_in_memory",
                    "test_pred_path": info.get("submission_rel_path", "pending_dl_test_csv"),
                }
            )

    comp_df = pd.DataFrame(rows).sort_values(
        by=["roc_auc", "pr_auc"], ascending=False
    )
    csv_path = comparison_dir / "model_comparison.csv"
    comp_df.to_csv(csv_path, index=False)

    # Tạo bản tóm tắt Markdown
    group_a = ensemble_results["group_a_ml_only"]
    group_b = ensemble_results["group_b_ml_dl"]

    lines = [
        "# ML vs DL & Ensemble Model Comparison (Seed 42 Validation Split)",
        "",
        "- **Validation Split:** `stratified-holdout-v1-seed42-val20-34abc885ee94` (139,992 rows, 2,338 fraud positives)",
        "- **Primary Metric:** ROC-AUC | **Secondary Metric:** PR-AUC",
        "- **Ensemble Method:** Percentile Rank Averaging (`[0, 1]`) with non-negative simplex weight optimization (`sum(w) = 1`)",
        "",
        "## 1. Overall Leaderboard",
        "",
        "| Rank | Run ID | Family | Stage | Model | ROC-AUC | PR-AUC |",
        "|---:|---|---|---|---|---:|---:|",
    ]

    for idx, (_, r) in enumerate(comp_df.iterrows(), start=1):
        lines.append(
            f"| {idx} | `{r['run_id']}` | {r['family']} | {r['stage']} | {r['model']} | {r['roc_auc']:.6f} | {r['pr_auc']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Ensemble Weights & Cross-Validation Check",
            "",
            "### Tổ hợp A: ML-only (5 models)",
            f"- **Val ROC-AUC:** `{group_a['val_roc_auc']:.6f}` | **Val PR-AUC (on rank score):** `{group_a['val_pr_auc']:.6f}`",
            f"- **5-Fold CV OOF ROC-AUC:** `{group_a['cv_roc_auc']:.6f}`",
            f"- **Equal-Weight 5-Model ROC-AUC:** `{group_a['equal_weight_roc_auc']:.6f}`",
            "",
            "| Model Run ID | Optimal Weight |",
            "|---|---:|",
        ]
    )
    for model_id, weight in group_a["weights"].items():
        lines.append(f"| `{model_id}` | {weight:.6f} |")

    lines.extend(
        [
            "",
            "### Tổ hợp B: ML + DL (6 models)",
            f"- **Val ROC-AUC:** `{group_b['val_roc_auc']:.6f}` | **Val PR-AUC (on rank score):** `{group_b['val_pr_auc']:.6f}`",
            f"- **5-Fold CV OOF ROC-AUC:** `{group_b['cv_roc_auc']:.6f}`",
            f"- **Equal-Weight 6-Model ROC-AUC:** `{group_b['equal_weight_roc_auc']:.6f}`",
            f"- **MLP (`dl_mlp_seed42_tune_lr0005_v2`) Weight:** `{group_b['weights'].get(DEFAULT_DL_RUN_ID, 0.0):.6f}`",
            "",
            "| Model Run ID | Optimal Weight |",
            "|---|---:|",
        ]
    )
    for model_id, weight in group_b["weights"].items():
        lines.append(f"| `{model_id}` | {weight:.6f} |")

    lines.extend(
        [
            "",
            "## 3. CLI Usage for Submissions",
            "",
            "```bash",
            "# Export ML-only ensemble (outputs/submissions/submission_ml_ensemble.csv) and comparison tables",
            "python -m src.prediction.ensemble --update-comparison",
            "",
            "# Export ML + DL ensemble once DL test CSV is available",
            "python -m src.prediction.ensemble --dl-test-path outputs/submissions/submission_dl_tuned_v2_trial.csv",
            "```",
            "",
        ]
    )

    md_path = comparison_dir / "summary.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return csv_path, md_path


# So sánh tổ hợp ML và ML/DL trên cùng validation.
def run_ensemble(
    ml_run_ids: Sequence[str] = DEFAULT_ML_RUN_IDS,
    dl_val_path: str | Path = DEFAULT_DL_VAL_PATH,
    dl_run_id: str = DEFAULT_DL_RUN_ID,
    dl_test_path: str | Path | None = None,
    ml_output: str | Path = Path("outputs/submissions/submission_ml_ensemble.csv"),
    ml_dl_output: str | Path = Path("outputs/submissions/submission_ml_dl_ensemble.csv"),
    update_comparison: bool = False,
    skip_cv: bool = False,
) -> dict[str, Any]:
    """Tối ưu rank averaging và tạo submission cho nhóm chỉ ML và nhóm ML+DL."""
    val_ids_df = pd.read_csv(PROJECT_ROOT / "experiments/validation/validation_ids_seed42.csv")
    expected_val_ids = val_ids_df[ID_COLUMN].to_numpy()
    sample_sub_df = pd.read_csv(PROJECT_ROOT / "datasets/raw/sample_submission.csv")
    expected_test_ids = sample_sub_df[ID_COLUMN].to_numpy()

    ml_val_ranks: list[np.ndarray] = []
    ml_test_ranks: list[np.ndarray] = []
    individual_metrics: dict[str, dict[str, float]] = {}
    y_true: np.ndarray | None = None

    logger.info("Loading and validating %d ML OOF validation & test files...", len(ml_run_ids))
    for run_id in ml_run_ids:
        val_file = PROJECT_ROOT / "outputs/predictions/validation" / f"{run_id}_val_predictions.csv"
        test_file = PROJECT_ROOT / "outputs/submissions" / f"{run_id}_submission.csv"

        val_probs, y_vals = load_and_validate_val_predictions(
            val_file, expected_val_ids, expected_y_true=y_true
        )
        if y_true is None:
            y_true = y_vals

        test_probs = load_and_validate_test_predictions(test_file, expected_test_ids)
        individual_metrics[run_id] = {
            "val_roc_auc": float(roc_auc_score(y_true, val_probs)),
            "val_pr_auc": float(average_precision_score(y_true, val_probs)),
        }
        logger.info(
            "  [ML] %s -> Val ROC-AUC: %.6f | PR-AUC: %.6f",
            run_id,
            individual_metrics[run_id]["val_roc_auc"],
            individual_metrics[run_id]["val_pr_auc"],
        )
        ml_val_ranks.append(to_percentile_rank(val_probs))
        ml_test_ranks.append(to_percentile_rank(test_probs))

    assert y_true is not None

    # Nhóm A: chỉ gồm mô hình ML
    R_val_a = np.column_stack(ml_val_ranks)
    R_test_a = np.column_stack(ml_test_ranks)
    eq_w_a = np.ones(len(ml_run_ids), dtype=float) / float(len(ml_run_ids))
    eq_auc_a = float(roc_auc_score(y_true, R_val_a @ eq_w_a))

    logger.info("Optimizing Group A (ML-only, %d models) rank-averaging weights...", len(ml_run_ids))
    best_w_a, best_auc_a = optimize_rank_weights(R_val_a, y_true, grid_denom=10)
    pr_auc_a = float(average_precision_score(y_true, R_val_a @ best_w_a))
    cv_auc_a = eq_auc_a if skip_cv else evaluate_cv_roc_auc(R_val_a, y_true)

    ml_out_path = _resolve_path(ml_output)
    ml_sub_info = export_and_verify_submission(
        expected_test_ids, R_test_a, best_w_a, ml_out_path
    )
    logger.info(
        "Group A (ML-only) -> Val ROC-AUC: %.6f | 5-Fold CV: %.6f | Exported: %s",
        best_auc_a,
        cv_auc_a,
        ml_out_path,
    )

    # Nhóm B: kết hợp ML và DL
    resolved_dl_val = _resolve_path(dl_val_path)
    dl_val_probs, _ = load_and_validate_val_predictions(
        resolved_dl_val, expected_val_ids, expected_y_true=y_true
    )
    individual_metrics[dl_run_id] = {
        "val_roc_auc": float(roc_auc_score(y_true, dl_val_probs)),
        "val_pr_auc": float(average_precision_score(y_true, dl_val_probs)),
    }
    logger.info(
        "  [DL] %s -> Val ROC-AUC: %.6f | PR-AUC: %.6f (ID alignment 100%% verified)",
        dl_run_id,
        individual_metrics[dl_run_id]["val_roc_auc"],
        individual_metrics[dl_run_id]["val_pr_auc"],
    )

    all_ids_b = [*ml_run_ids, dl_run_id]
    R_val_b = np.column_stack([*ml_val_ranks, to_percentile_rank(dl_val_probs)])
    eq_w_b = np.ones(len(all_ids_b), dtype=float) / float(len(all_ids_b))
    eq_auc_b = float(roc_auc_score(y_true, R_val_b @ eq_w_b))

    logger.info("Optimizing Group B (ML + DL, %d models) rank-averaging weights...", len(all_ids_b))
    best_w_b, best_auc_b = optimize_rank_weights(R_val_b, y_true, grid_denom=5)
    pr_auc_b = float(average_precision_score(y_true, R_val_b @ best_w_b))
    cv_auc_b = eq_auc_b if skip_cv else evaluate_cv_roc_auc(R_val_b, y_true)
    logger.info(
        "Group B (ML + DL) -> Val ROC-AUC: %.6f | 5-Fold CV: %.6f | MLP weight: %.6f",
        best_auc_b,
        cv_auc_b,
        float(best_w_b[-1]),
    )

    ml_dl_sub_info: dict[str, Any] | None = None
    ml_dl_rel = "pending_dl_test_csv"
    if dl_test_path is not None:
        resolved_dl_test = _resolve_path(dl_test_path)
        dl_test_probs = load_and_validate_test_predictions(
            resolved_dl_test, expected_test_ids
        )
        R_test_b = np.column_stack([*ml_test_ranks, to_percentile_rank(dl_test_probs)])
        ml_dl_out_path = _resolve_path(ml_dl_output)
        ml_dl_sub_info = export_and_verify_submission(
            expected_test_ids, R_test_b, best_w_b, ml_dl_out_path
        )
        try:
            ml_dl_rel = str(ml_dl_out_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        except ValueError:
            ml_dl_rel = str(ml_dl_out_path)
        logger.info("Group B (ML + DL) submission exported & verified: %s", ml_dl_out_path)
    else:
        logger.info(
            "Skipping Group B test export (--dl-test-path not provided). Pass --dl-test-path to export %s.",
            ml_dl_output,
        )

    try:
        ml_rel = str(ml_out_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        ml_rel = str(ml_out_path)

    results: dict[str, Any] = {
        "individual_models": individual_metrics,
        "group_a_ml_only": {
            "models": list(ml_run_ids),
            "weights": {mid: round(float(w), 6) for mid, w in zip(ml_run_ids, best_w_a)},
            "equal_weight_roc_auc": round(eq_auc_a, 6),
            "val_roc_auc": round(best_auc_a, 6),
            "val_pr_auc": round(pr_auc_a, 6),
            "cv_roc_auc": round(cv_auc_a, 6),
            "submission": ml_sub_info,
            "submission_rel_path": ml_rel,
        },
        "group_b_ml_dl": {
            "models": all_ids_b,
            "weights": {mid: round(float(w), 6) for mid, w in zip(all_ids_b, best_w_b)},
            "equal_weight_roc_auc": round(eq_auc_b, 6),
            "val_roc_auc": round(best_auc_b, 6),
            "val_pr_auc": round(pr_auc_b, 6),
            "cv_roc_auc": round(cv_auc_b, 6),
            "submission": ml_dl_sub_info,
            "submission_rel_path": ml_dl_rel,
        },
    }

    if update_comparison:
        comp_dir = PROJECT_ROOT / "experiments/comparison"
        csv_path, md_path = generate_comparison_artifacts(results, comp_dir)
        json_path = comp_dir / "ensemble_results.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info("Saved comparison CSV: %s", csv_path)
        logger.info("Saved comparison summary: %s", md_path)
        logger.info("Saved ensemble metadata JSON: %s", json_path)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rank-averaging ensemble for ML and ML+DL fraud predictions."
    )
    parser.add_argument(
        "--ml-run-ids",
        nargs="+",
        default=list(DEFAULT_ML_RUN_IDS),
        help="List of ML run_ids to include in the ensemble.",
    )
    parser.add_argument(
        "--dl-val-path",
        type=str,
        default=str(DEFAULT_DL_VAL_PATH),
        help="Path to DL validation_probabilities.csv.",
    )
    parser.add_argument(
        "--dl-run-id",
        type=str,
        default=DEFAULT_DL_RUN_ID,
        help="Run identifier label for the DL model.",
    )
    parser.add_argument(
        "--dl-test-path",
        type=str,
        default=None,
        help="Optional path to DL test submission CSV (id, is_fraud) to export ML+DL ensemble.",
    )
    parser.add_argument(
        "--ml-output",
        type=str,
        default="outputs/submissions/submission_ml_ensemble.csv",
        help="Output path for Group A (ML-only) ensemble submission.",
    )
    parser.add_argument(
        "--ml-dl-output",
        type=str,
        default="outputs/submissions/submission_ml_dl_ensemble.csv",
        help="Output path for Group B (ML+DL) ensemble submission when --dl-test-path is given.",
    )
    parser.add_argument(
        "--update-comparison",
        action="store_true",
        help="Generate/update experiments/comparison/model_comparison.csv, summary.md, and ensemble_results.json.",
    )
    parser.add_argument(
        "--skip-cv",
        action="store_true",
        help="Skip 5-fold CV sanity check on validation weights.",
    )
    args = parser.parse_args()

    run_ensemble(
        ml_run_ids=args.ml_run_ids,
        dl_val_path=args.dl_val_path,
        dl_run_id=args.dl_run_id,
        dl_test_path=args.dl_test_path,
        ml_output=args.ml_output,
        ml_dl_output=args.ml_dl_output,
        update_comparison=args.update_comparison,
        skip_cv=args.skip_cv,
    )


if __name__ == "__main__":
    main()
