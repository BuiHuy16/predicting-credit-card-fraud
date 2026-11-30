"""Collect completed fold predictions into an easy-to-audit artifact."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.training.final_cv_ensemble import MODELS, ROOT, RUN, WEIGHTS, ranks


def main() -> None:
    fold_df = pd.read_csv(RUN / "fold_assignments.csv")
    fold_numbers = fold_df.fold.to_numpy()
    oof = np.full((len(fold_df), len(MODELS)), np.nan)
    holdout = []
    test = []
    for fold in range(5):
        hold_cols = []
        test_cols = []
        for j, model in enumerate(MODELS):
            with np.load(RUN / f"fold_{fold}_{model}.npz") as saved:
                oof[fold_numbers == fold, j] = saved["oof"]
                hold_cols.append(saved["holdout"])
                test_cols.append(saved["test"])
        holdout.append(np.column_stack(hold_cols))
        test.append(np.column_stack(test_cols))
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete OOF predictions")
    hold_ids = pd.read_csv(ROOT / "experiments/validation/validation_ids_seed42.csv").id
    test_ids = pd.read_csv(ROOT / "datasets/raw/sample_submission.csv", usecols=["id"]).id
    path = RUN / "aggregate_predictions.npz"
    if not path.exists():
        np.savez_compressed(path, train_ids=fold_df.id.to_numpy(), fold=fold_numbers,
                            oof=oof, holdout_ids=hold_ids.to_numpy(),
                            holdout=np.mean(holdout, axis=0), test_ids=test_ids.to_numpy(),
                            test=np.mean(test, axis=0), model_names=np.array(MODELS))
    with np.load(path) as saved:
        if not np.array_equal(saved["train_ids"], fold_df.id.to_numpy()) or not np.allclose(saved["oof"], oof):
            raise ValueError("Aggregate OOF artifact differs from fold artifacts")
        if not np.allclose(saved["test"], np.mean(test, axis=0)):
            raise ValueError("Aggregate test artifact differs from fold mean")
    submission = pd.read_csv(ROOT / "outputs/submissions/final_submission_cv_ensemble.csv")
    expected = ranks(np.mean(test, axis=0)) @ WEIGHTS
    if (list(submission.columns) != ["id", "is_fraud"]
            or not np.array_equal(submission.id.to_numpy(), test_ids.to_numpy())
            or not np.allclose(submission.is_fraud.to_numpy(), expected, atol=1e-12)
            or not submission.id.is_unique
            or not submission.is_fraud.between(0, 1).all()):
        raise ValueError("Final submission failed reconstruction or contract checks")
    manifest_path = RUN / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["aggregate_predictions"] = str(path.relative_to(ROOT)).replace("\\", "/")
    manifest["baseline_holdout"]["probability_ensemble_reference"] = {
        "roc_auc": 0.943525436750749,
        "source": "experiments/comparison/optimized_submission_manifest.json",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Verified {path} ({path.stat().st_size} bytes) and {len(submission)} submission rows")


if __name__ == "__main__":
    main()
