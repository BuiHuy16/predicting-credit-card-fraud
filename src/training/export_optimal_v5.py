"""Xuất dự đoán stack vòng 19 đã cố định và ghi lại các phép kiểm tra."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "deep_optimization" / "optimal_v5"
PREDICTIONS = OUT / "round19_stack_predictions.npz"
SAMPLE = ROOT / "datasets" / "raw" / "sample_submission.csv"
SUBMISSION = ROOT / "outputs" / "submissions" / "final_submission_optimal_v5.csv"
V4_SUBMISSION = ROOT / "outputs" / "submissions" / "final_submission_optimal_v4.csv"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if SUBMISSION.exists():
        raise FileExistsError(f"Refusing to overwrite {SUBMISSION}")
    manifest_path = OUT / "final_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha(V4_SUBMISSION) != manifest["baseline_v4_submission"]["sha256"]:
        raise ValueError("V4 submission checksum changed")
    sample = pd.read_csv(SAMPLE)
    with np.load(PREDICTIONS) as saved:
        test_ids = saved["test_ids"].copy()
        prediction = saved["test"].copy()
    if list(sample.columns) != ["id", "is_fraud"] or len(sample) != 299984:
        raise ValueError("Unexpected sample submission schema or row count")
    if len(prediction) != len(sample) or not np.array_equal(test_ids, sample["id"].to_numpy()):
        raise ValueError("Round 19 test IDs do not match sample submission order")
    if not np.isfinite(prediction).all() or prediction.min() < 0 or prediction.max() > 1:
        raise ValueError("Invalid Round 19 test probabilities")
    frame = pd.DataFrame({"id": test_ids, "is_fraud": prediction})
    with SUBMISSION.open("x", encoding="utf-8", newline="") as stream:
        frame.to_csv(stream, index=False)
    readback = pd.read_csv(SUBMISSION)
    if list(readback.columns) != list(sample.columns) or len(readback) != 299984:
        raise ValueError("Exported submission schema or row count is invalid")
    if not np.array_equal(readback["id"].to_numpy(), sample["id"].to_numpy()):
        raise ValueError("Exported submission ID order changed")
    p = readback["is_fraud"].to_numpy()
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Exported probabilities are invalid")
    if not np.allclose(p, prediction, rtol=0, atol=1e-15):
        raise ValueError("Exported probabilities differ from frozen Round 19 predictions")
    submission = {"path": str(SUBMISSION.relative_to(ROOT)).replace("\\", "/"),
                  "rows": len(readback), "schema": list(readback.columns),
                  "ids_match_sample_order": True,
                  "prediction_min": float(p.min()), "prediction_max": float(p.max()),
                  "finite": True, "sha256": sha(SUBMISSION),
                  "source_predictions": str(PREDICTIONS.relative_to(ROOT)).replace("\\", "/")}

    metrics_path = OUT / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["decision"] = {
        "submission_created": True,
        "candidate": "round19_crossfit_stack",
        "exported_at_user_request": True,
        "holdout_gain_statistically_established": False,
        "holdout_bootstrap_ci95": metrics["round19_crossfit_stack"]["paired_bootstrap"]["holdout"]["ci95_percentile"],
        "public_goal_verified": False,
    }
    metrics["submission"] = submission
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    config_path = OUT / "config.yaml"
    config = config_path.read_text(encoding="utf-8")
    config = config.replace("  created: false\n", "  created: true\n  exported_at_user_request: true\n  holdout_gain_statistically_established: false\n")
    config_path.write_text(config, encoding="utf-8")

    log_path = OUT / "research_and_log.md"
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write("\n## Export after user instruction\n\n")
        stream.write("The user explicitly requested a submission from the frozen Round 19 stack. ")
        stream.write("The saved test predictions were exported without refitting, tuning or a new experiment. ")
        stream.write("This supersedes the earlier decision not to issue a V5 file. ")
        stream.write("The holdout gain is +0.000079 ROC-AUC and its paired bootstrap 95% interval ")
        stream.write("[-0.000134, +0.000369] includes zero; the improvement is not statistically established. ")
        stream.write("No Kaggle upload occurred.\n")

    manifest["selected_candidate"] = "round19_crossfit_stack"
    manifest["submission_created"] = True
    manifest["submission_path"] = submission["path"]
    manifest["submission"] = submission
    manifest["selection_context"] = {
        "exported_at_user_request": True,
        "original_evidence_gate_passed": False,
        "holdout_gain_statistically_established": False,
        "holdout_roc_auc_gain_vs_v4": 7.867384190340942e-05,
        "holdout_roc_auc_delta_bootstrap_ci95": [-0.00013411039205268594, 0.00036915463142291033],
    }
    manifest["reason"] = "User-requested export of frozen Round 19 stack despite inconclusive holdout improvement."
    manifest["exported_at_local"] = datetime.now().astimezone().isoformat()
    for artifact in manifest["artifacts"]:
        path = ROOT / artifact["path"]
        artifact["bytes"] = path.stat().st_size
        artifact["sha256"] = sha(path)
    source_path = Path(__file__)
    manifest["artifacts"].append({"path": str(source_path.relative_to(ROOT)).replace("\\", "/"),
                                  "bytes": source_path.stat().st_size, "sha256": sha(source_path)})
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(submission), flush=True)


if __name__ == "__main__":
    main()
