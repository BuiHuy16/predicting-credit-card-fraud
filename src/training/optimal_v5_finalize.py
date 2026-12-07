"""Chốt ledger thí nghiệm V5 mà không tạo submission thiếu căn cứ."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "deep_optimization" / "optimal_v5"
V4_SUB = ROOT / "outputs" / "submissions" / "final_submission_optimal_v4.csv"
V5_SUB = ROOT / "outputs" / "submissions" / "final_submission_optimal_v5.csv"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


# Chốt V5 từ prediction đã có mà không huấn luyện lại.
def main():
    metrics_path=OUT / "metrics.json"
    manifest_path=OUT / "final_manifest.json"
    if metrics_path.exists() or manifest_path.exists():
        raise FileExistsError("Final V5 metrics or manifest already exists")
    if V5_SUB.exists():
        raise ValueError("V5 submission exists despite failed evidence gate")
    expected_v4="29d4eed3aeffee71dfff1ff57a4f1d12153898e4794828f226e844c68649c3dc"
    actual_v4=sha(V4_SUB)
    if actual_v4 != expected_v4:
        raise ValueError("V4 submission checksum changed")
    r18=read("round18_screen_metrics.json")
    r19=read("round19_stack_metrics.json")
    sig=read("round19_significance.json")
    r20=read("round20_meta_stability.json")
    r21=read("round21_residual_audit.json")
    r23=read("round23_linear_tree_screen_metrics.json")
    r24=read("round24_linear_tree_aggregate.json")
    r25=read("round25_confirmation_metrics.json")
    base=r25["v4_holdout"]
    stack=r25["stack_holdout"]
    gain=stack["roc_auc"]-base["roc_auc"]
    guard={"minimum_oof_roc_auc_gain":.0002,"minimum_positive_folds":4,
           "minimum_holdout_roc_auc_gain":.0002,
           "holdout_bootstrap_lower_bound_positive":True,
           "holdout_pr_auc_not_lower":True}
    observed={"stack_oof_gain":r19["stack_oof"]["roc_auc"]-r19["baseline_oof"]["roc_auc"],
              "stack_positive_original_folds":sum(f["stack_roc_auc"]>f["baseline_roc_auc"] for f in r19["folds"]),
              "stack_holdout_gain":gain,
              "stack_holdout_bootstrap_ci95":sig["holdout"]["ci95_percentile"],
              "linear_tree_v4_blend_oof_gain":r25["fixed_10pct_rank_blends"]["v4"]["oof"]["roc_auc"]-r25["v4_oof"]["roc_auc"],
              "linear_tree_v4_blend_holdout_gain":r25["fixed_10pct_rank_blends"]["v4"]["holdout"]["roc_auc"]-base["roc_auc"]}
    result={"baseline":{"public_roc_auc_user_reported":.94978,
                        "oof":r25["v4_oof"],"holdout":base},
            "round18_realmlp":{"folds_completed":len(r18["fold_metrics"]),
                               "fold0":r18["fold_metrics"][0]},
            "round19_crossfit_stack":{"oof":r19["stack_oof"],"holdout":stack,
                                      "train_seconds":r19["seconds"],"paired_bootstrap":sig},
            "round20_meta_stability":r20,
            "round21_residual_audit":{"groups_recorded":len(r21["groups"]),
                                       "largest_abs_z":max(abs(row["z"]) for row in r21["groups"])},
            "round22_xrfm":{"status":"inconclusive_runtime_terminated_no_prediction"},
            "round23_raw_linear_tree":r23,
            "round24_precision_linear_tree_screen":r24,
            "round25_shared_fivefold":r25,
            "submission_gate":guard,"observed_gains":observed,
            "decision":{"submission_created":False,
                        "reason":"No candidate met the holdout gain and paired-bootstrap guard. The reused holdout raises selection-bias risk.",
                        "best_experimental_candidate":"round19_crossfit_stack",
                        "public_goal_verified":False}}
    metrics_path.write_text(json.dumps(result,indent=2),encoding="utf-8")
    branch=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True).strip()
    artifacts=[]
    for path in sorted(OUT.iterdir()):
        if path.is_file() and path.name!="final_manifest.json":
            artifacts.append({"path":str(path.relative_to(ROOT)).replace("\\","/"),
                              "bytes":path.stat().st_size,"sha256":sha(path)})
    manifest={"experiment":"optimal_v5","created_at_local":datetime.now().astimezone().isoformat(),
              "branch":branch,"external_data_used":False,"kaggle_uploaded":False,
              "baseline_v4_submission":{"path":str(V4_SUB.relative_to(ROOT)).replace("\\","/"),
                                        "sha256":actual_v4},
              "split_id":"stratified-holdout-v1-seed42-val20-34abc885ee94",
              "screen_seed":2026,"confirmation_folds":5,"confirmation_seed":42,
              "selected_candidate":None,"submission_created":False,
              "submission_path":None,
              "reason":"No credible improvement over Optimal V4 under the recorded OOF, holdout and bootstrap guard.",
              "artifacts":artifacts}
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps({"branch":branch,"submission_created":False,
                      "v4_sha256":actual_v4,"artifacts":len(artifacts),
                      "best_oof":r19["stack_oof"],"best_holdout":stack,
                      "holdout_gain":gain}),flush=True)


if __name__=="__main__":
    main()
