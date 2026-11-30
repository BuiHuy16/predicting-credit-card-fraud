"""Independently reconstruct the selected rank blend and validate its CSV."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/"experiments/deep_optimization/optimal_v3"


def main():
    manifest=json.loads((RUN/"final_manifest.json").read_text(encoding="utf-8"))
    assert manifest["guard_passed"] and manifest["selected"]=="rank_v2_80_precision_20"
    old=pd.read_csv(ROOT/"outputs/submissions/final_submission_optimal_v2.csv")
    precision=np.mean([np.load(RUN/f"final_xgb_precision_fold{k}.npz")["test"] for k in range(5)],axis=0)
    rank=lambda a:pd.Series(a).rank(method="average",pct=True).to_numpy()
    expected=.8*rank(old.is_fraud.to_numpy())+.2*rank(precision)
    path=ROOT/"outputs/submissions/final_submission_optimal_v3.csv"
    sub=pd.read_csv(path)
    sample=pd.read_csv(ROOT/"datasets/raw/sample_submission.csv")
    assert list(sub.columns)==list(sample.columns)==["id","is_fraud"]
    assert len(sub)==len(sample)==299984 and sub.id.is_unique
    assert np.array_equal(sub.id.to_numpy(),sample.id.to_numpy())
    assert np.array_equal(old.id.to_numpy(),sample.id.to_numpy())
    assert np.isfinite(sub.is_fraud).all() and sub.is_fraud.between(0,1).all()
    assert np.allclose(sub.is_fraud.to_numpy(),expected,atol=1e-12)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest["submission"]["sha256"]
    print("verified",len(sub),"rows",manifest["submission"]["sha256"])


if __name__=="__main__": main()
