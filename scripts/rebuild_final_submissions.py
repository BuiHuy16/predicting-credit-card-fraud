"""Rebuild Optimal V6/V7 CSVs from frozen predictions, without training.

Run from repository root: python -m scripts.rebuild_final_submissions --version v6 --output-dir PATH
The output directory must be separate from outputs/submissions. Existing files are never replaced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
BRANCHES = ("numeric_extended_xgb_d3", "combined_xgb_d2", "digit6_xgb_d3", "digit3_xgb_d3")
PRIOR = "experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def checked_npz(relative: str, expected: str, ids: np.ndarray) -> np.ndarray:
    path = ROOT / relative
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {relative}")
    with np.load(path) as saved:
        if not np.array_equal(saved["test_ids"], ids):
            raise ValueError(f"Test ID mismatch: {relative}")
        return saved["test"].copy()


def rebuild(version: str, output_dir: Path) -> Path:
    if version not in ("v6", "v7"):
        raise ValueError(version)
    output_dir = output_dir.resolve()
    original_dir = (ROOT / "outputs/submissions").resolve()
    if output_dir == original_dir or original_dir in output_dir.parents:
        raise ValueError("Choose an output directory separate from original submissions")
    target = output_dir / f"final_submission_optimal_{version}.csv"
    if target.exists():
        raise FileExistsError(target)
    manifest_path = ROOT / f"experiments/deep_optimization/optimal_{version}/final_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sample = pd.read_csv(ROOT / "datasets/raw/sample_submission.csv")
    ids = sample.id.to_numpy()
    if len(ids) != 299984 or list(sample.columns) != ["id", "is_fraud"]:
        raise ValueError("Unexpected sample submission contract")
    checksums = {entry["path"]: entry["sha256"] for entry in manifest["artifacts"]}
    # Check every artifact recorded by the final manifest, including serialized models.
    for relative, expected in checksums.items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"SHA-256 mismatch: {relative}")
    component = {}
    for name in BRANCHES:
        preds = []
        for fold in range(5):
            relative = f"experiments/deep_optimization/optimal_v6/round26_{name}_fold{fold}.npz"
            preds.append(checked_npz(relative, checksums[relative], ids))
        component[name] = np.mean(preds, axis=0)
    if version == "v6":
        ebm_relative = manifest["ebm_reused_artifact"]
        ebm = checked_npz(ebm_relative, manifest["ebm_reused_sha256"], ids)
        prior_expected = manifest["reused_sha256"]
    else:
        ebm = np.mean([
            checked_npz(f"experiments/deep_optimization/optimal_v7/ebm_fold{fold}.npz",
                        checksums[f"experiments/deep_optimization/optimal_v7/ebm_fold{fold}.npz"], ids)
            for fold in range(5)
        ], axis=0)
        prior_expected = checksums[PRIOR]
    prior_matrix = checked_npz(PRIOR, prior_expected, ids)
    prior = prior_matrix @ np.array([.30, .30, .35, .05])
    r6 = .5 * component["digit6_xgb_d3"] + .3 * component["digit3_xgb_d3"] + .2 * prior
    v2 = .4 * component["numeric_extended_xgb_d3"] + .4 * component["combined_xgb_d2"] + .2 * r6
    rank = lambda p: rankdata(p, method="average") / len(p)
    final = .8 * rank(v2) + .2 * rank(ebm)
    if not np.isfinite(final).all() or final.min() < 0 or final.max() > 1:
        raise ValueError("Invalid final probabilities")
    frame = pd.DataFrame({"id": ids, "is_fraud": final})
    data = frame.to_csv(index=False).encode("utf-8")
    actual = hashlib.sha256(data).hexdigest()
    expected = manifest["submission"]["sha256"]
    if actual != expected:
        raise ValueError(f"Rebuilt CSV SHA-256 mismatch: {actual} != {expected}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(data)
    print(f"{target}  SHA-256 {actual}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v6", "v7"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rebuild(args.version, args.output_dir)


if __name__ == "__main__":
    main()
