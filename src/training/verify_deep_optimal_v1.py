"""Independently reconstruct and verify the chosen S6E11 submission."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "experiments/deep_optimization/optimal_v1"


def main():
    old = np.load(ROOT / "experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz")
    old_test = old["test"] @ np.array([.30, .30, .35, .05])
    xgb = np.mean([np.load(RUN / f"final_xgb_shallow_fold{k}.npz")["test"] for k in range(5)], axis=0)
    lgbm = np.mean([np.load(RUN / f"final_depth4_raw_fold{k}.npz")["test"] for k in range(5)], axis=0)
    expected = .20 * old_test + .60 * xgb + .20 * lgbm
    path = ROOT / "outputs/submissions/final_submission_optimal_v1_round3.csv"
    sub = pd.read_csv(path)
    sample = pd.read_csv(ROOT / "datasets/raw/sample_submission.csv")
    manifest = json.loads((RUN / "round3_final_manifest.json").read_text(encoding="utf-8"))
    assert list(sub.columns) == ["id", "is_fraud"] == list(sample.columns)
    assert len(sub) == 299984 and sub.id.is_unique
    assert np.array_equal(sub.id.to_numpy(), sample.id.to_numpy())
    assert np.array_equal(sub.id.to_numpy(), old["test_ids"])
    assert np.isfinite(sub.is_fraud).all() and sub.is_fraud.between(0, 1).all()
    assert np.allclose(sub.is_fraud.to_numpy(), expected, atol=1e-12)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["submission"]["sha256"]
    print("verified", len(sub), "rows", manifest["submission"]["sha256"])
    digit = np.mean([np.load(RUN / f"final_digit_te_fold{k}.npz")["test"] for k in range(5)], axis=0)
    expected5 = .50 * digit + .30 * xgb + .20 * old_test
    path5 = ROOT / "outputs/submissions/final_submission_optimal_v1_round5.csv"
    sub5 = pd.read_csv(path5)
    manifest5 = json.loads((RUN / "round5_final_manifest.json").read_text(encoding="utf-8"))
    assert manifest5["selected_by_oof"] == "digit_50_shallow_30_prior_20"
    assert list(sub5.columns) == list(sample.columns)
    assert len(sub5) == 299984 and sub5.id.is_unique
    assert np.array_equal(sub5.id.to_numpy(), sample.id.to_numpy())
    assert np.isfinite(sub5.is_fraud).all() and sub5.is_fraud.between(0, 1).all()
    assert np.allclose(sub5.is_fraud.to_numpy(), expected5, atol=1e-12)
    assert hashlib.sha256(path5.read_bytes()).hexdigest() == manifest5["submission"]["sha256"]
    print("verified", len(sub5), "rows", manifest5["submission"]["sha256"])
    digit6 = np.mean([np.load(RUN / f"final_digit6_fold{k}.npz")["test"] for k in range(5)], axis=0)
    expected6 = .50 * digit6 + .30 * digit + .20 * old_test
    path6 = ROOT / "outputs/submissions/final_submission_optimal_v1_round6.csv"
    sub6 = pd.read_csv(path6)
    manifest6 = json.loads((RUN / "round6_final_manifest.json").read_text(encoding="utf-8"))
    assert manifest6["selected_by_oof"] == "digit6_50_digit3_30_prior_20"
    assert list(sub6.columns) == list(sample.columns)
    assert len(sub6) == 299984 and sub6.id.is_unique
    assert np.array_equal(sub6.id.to_numpy(), sample.id.to_numpy())
    assert np.isfinite(sub6.is_fraud).all() and sub6.is_fraud.between(0, 1).all()
    assert np.allclose(sub6.is_fraud.to_numpy(), expected6, atol=1e-12)
    assert hashlib.sha256(path6.read_bytes()).hexdigest() == manifest6["submission"]["sha256"]
    print("verified", len(sub6), "rows", manifest6["submission"]["sha256"])


if __name__ == "__main__":
    main()
