"""Independent reconstruction of the single optimal_v2 submission."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.training.optimal_v2 import ROOT, OUT


def main():
    manifest=json.loads((OUT/"final_manifest.json").read_text(encoding="utf-8"))
    assert manifest["chosen_after_holdout_guard"]=="numeric_40_combined_40_round6_20"
    a=np.mean([np.load(OUT/f"final_numeric_extended_xgb_d3_fold{k}.npz")["test"] for k in range(5)],axis=0)
    b=np.mean([np.load(OUT/f"final_combined_xgb_d2_fold{k}.npz")["test"] for k in range(5)],axis=0)
    old=pd.read_csv(ROOT/"outputs/submissions/final_submission_optimal_v1_round6.csv")
    expected=.4*a+.4*b+.2*old.is_fraud.to_numpy()
    sub_path=ROOT/"outputs/submissions/final_submission_optimal_v2.csv"
    sub=pd.read_csv(sub_path)
    sample=pd.read_csv(ROOT/"datasets/raw/sample_submission.csv")
    assert list(sub.columns)==list(sample.columns)==["id","is_fraud"]
    assert len(sub)==len(sample)==299984 and sub.id.is_unique
    assert np.array_equal(sub.id.to_numpy(),sample.id.to_numpy())
    assert np.array_equal(old.id.to_numpy(),sample.id.to_numpy())
    assert np.isfinite(sub.is_fraud).all() and sub.is_fraud.between(0,1).all()
    assert np.allclose(sub.is_fraud.to_numpy(),expected,atol=1e-12)
    assert hashlib.sha256(sub_path.read_bytes()).hexdigest()==manifest["submission"]["sha256"]
    print("verified",len(sub),"rows",manifest["submission"]["sha256"])


if __name__=="__main__": main()
