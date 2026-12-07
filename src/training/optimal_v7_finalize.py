"""Xuất V7 với trọng số V4 cố định và EBM refit trên toàn bộ dữ liệu."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
V6 = ROOT / "experiments/deep_optimization/optimal_v6"
V7 = ROOT / "experiments/deep_optimization/optimal_v7"
SUB = ROOT / "outputs/submissions/final_submission_optimal_v7.csv"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


# Gộp EBM V7 với prediction XGBoost và prior đã đóng băng.
def main():
    if SUB.exists():
        raise FileExistsError(SUB)
    sample = pd.read_csv(ROOT / "datasets/raw/sample_submission.csv")
    ids = sample.id.to_numpy()
    component = {}
    paths = []
    for name in ("numeric_extended_xgb_d3", "combined_xgb_d2", "digit6_xgb_d3", "digit3_xgb_d3"):
        preds = []
        for fold in range(5):
            path = V6 / f"round26_{name}_fold{fold}.npz"
            with np.load(path) as z:
                if not np.array_equal(z["test_ids"], ids):
                    raise ValueError(f"ID order mismatch: {path}")
                preds.append(z["test"].copy())
            paths.append(path)
        component[name] = np.mean(preds, axis=0)
    ebm_preds = []
    ebm_seconds = []
    for fold in range(5):
        path = V7 / f"ebm_fold{fold}.npz"
        model_path = V7 / f"ebm_fold{fold}.joblib"
        with np.load(path) as z:
            if not np.array_equal(z["test_ids"], ids):
                raise ValueError(f"ID order mismatch: {path}")
            ebm_preds.append(z["test"].copy())
            ebm_seconds.append(float(z["seconds"]))
        paths.extend([path, model_path])
    component["ebm"] = np.mean(ebm_preds, axis=0)
    prior_path = ROOT / "experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz"
    with np.load(prior_path) as z:
        if not np.array_equal(z["test_ids"], ids):
            raise ValueError("Prior ML/DL ID order mismatch")
        prior = z["test"] @ np.array([.30, .30, .35, .05])
    paths.append(prior_path)
    r6 = .5 * component["digit6_xgb_d3"] + .3 * component["digit3_xgb_d3"] + .2 * prior
    v2 = .4 * component["numeric_extended_xgb_d3"] + .4 * component["combined_xgb_d2"] + .2 * r6
    rank = lambda p: rankdata(p, method="average") / len(p)
    final = .8 * rank(v2) + .2 * rank(component["ebm"])
    if len(final) != 299984 or not np.isfinite(final).all() or final.min() < 0 or final.max() > 1:
        raise ValueError("Invalid final predictions")
    frame = pd.DataFrame({"id": ids, "is_fraud": final})
    with SUB.open("x", encoding="utf-8", newline="") as f:
        frame.to_csv(f, index=False)
    readback = pd.read_csv(SUB)
    if list(readback.columns) != list(sample.columns) or len(readback) != 299984 or not np.array_equal(readback.id, ids):
        raise ValueError("Submission schema or ID order mismatch")
    if not readback.id.is_unique or not np.isfinite(readback.is_fraud).all() or readback.is_fraud.min() < 0 or readback.is_fraud.max() > 1:
        raise ValueError("Submission ID or prediction validity failure")
    manifest = {
        "experiment": "optimal_v7_round27",
        "baseline_v6_public_roc_auc_user_reported": .95017,
        "selection": "V4 EBM configuration previously selected by old-protocol OOF and holdout; no new hyperparameter selected",
        "full_data_ebm_refit": True,
        "partial_refit": True,
        "reused": "V6 full-data XGBoost folds and frozen prior ML/DL test predictions",
        "ebm_fold_seconds": ebm_seconds,
        "ebm_total_seconds": sum(ebm_seconds),
        "weights": {"v4_v2_rank": .8, "v4_ebm_rank": .2, "v2_numeric": .4, "v2_combined": .4,
                    "v2_round6": .2, "round6_digit6": .5, "round6_digit3": .3, "round6_prior": .2,
                    "prior_ml_dl": [.30, .30, .35, .05]},
        "artifacts": [{"path": str(p.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(p)} for p in paths],
        "submission": {"path": str(SUB.relative_to(ROOT)).replace("\\", "/"), "rows": len(readback),
                       "columns": list(readback.columns), "id_order_matches": True,
                       "minimum": float(readback.is_fraud.min()), "maximum": float(readback.is_fraud.max()),
                       "sha256": sha(SUB)},
        "evaluation": "No V7 ROC-AUC/PR-AUC estimate from former holdout because it is included in full-data training",
        "external_data": False,
        "kaggle_uploaded": False,
    }
    (V7 / "final_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["submission"]), flush=True)


if __name__ == "__main__":
    main()
