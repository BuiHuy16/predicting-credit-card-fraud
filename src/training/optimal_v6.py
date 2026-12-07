"""Vòng 26: refit V4 trên toàn bộ nhãn theo trình tự, có thể tiếp tục khi gián đoạn."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.data.loading import (BINARY_FEATURES, CATEGORICAL_FEATURES,
                              NUMERIC_FEATURES, load_test, load_train)
from src.models.ml import make_tree_preprocessor
from src.training.optimal_v1 import digit_target_features
from src.training.optimal_v2 import encode as encode_v2, params as params_v2
from src.training.optimal_v3 import encode as encode_precision

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "deep_optimization" / "optimal_v6"
OUT.mkdir(parents=True, exist_ok=True)
SUB = ROOT / "outputs" / "submissions" / "final_submission_optimal_v6.csv"
MODELS = ("numeric_extended_xgb_d3", "combined_xgb_d2", "digit6_xgb_d3",
          "digit3_xgb_d3", "ebm")
REFIT_MODELS = MODELS[:-1]
EXPECTED_TEST_ROWS = 299984


def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


# Giám sát RAM trước và trong full-data refit.
def check_ram() -> None:
    vm=psutil.virtual_memory()
    rss=psutil.Process().memory_info().rss
    if vm.percent>85 or rss>6*2**30:
        raise MemoryError(f"RAM guard triggered: system={vm.percent:.1f}%, process={rss/2**30:.2f} GiB")


def watchdog(stop: threading.Event) -> None:
    while not stop.wait(2):
        vm=psutil.virtual_memory()
        rss=psutil.Process().memory_info().rss
        if vm.percent>85 or rss>6*2**30:
            marker={"status":"paused_ram_guard","system_percent":vm.percent,
                    "process_gib":rss/2**30,"time":time.time()}
            (OUT/"pause_state.json").write_text(json.dumps(marker,indent=2),encoding="utf-8")
            os._exit(75)


# Refit XGBoost trên full data theo fold; holdout cũ không còn độc lập.
def fit_one(name: str, fold: int) -> None:
    path=OUT/f"round26_{name}_fold{fold}.npz"
    model_path=OUT/f"round26_{name}_fold{fold}.joblib"
    if path.exists() and model_path.exists():
        print(f"resume {name} fold={fold}",flush=True)
        return
    if path.exists() or model_path.exists():
        raise FileExistsError(f"Incomplete fold artifacts for {name} fold {fold}")
    check_ram()
    data=load_train(); test=load_test()
    x=data.loc[:,test.columns[1:]]
    y=data["is_fraud"].to_numpy(dtype=np.int8)
    ids=test["id"].to_numpy()
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
    tr,_=folds[fold]
    del folds
    train=x.iloc[tr].reset_index(drop=True)
    tx=test.iloc[:,1:].reset_index(drop=True)
    started=time.perf_counter()
    stop=threading.Event()
    monitor=threading.Thread(target=watchdog,args=(stop,),daemon=True)
    monitor.start()
    try:
        if name in ("numeric_extended_xgb_d3","combined_xgb_d2"):
            variant="numeric_extended" if name.startswith("numeric") else "combined"
            depth=3 if variant=="numeric_extended" else 2
            a,b,maps=encode_v2(train,y[tr],tx,variant)
            extra=[c for c in a if c.startswith("digit_te_")]
            pre=make_tree_preprocessor(numeric_features=[*NUMERIC_FEATURES,*extra])
            aa=pre.fit_transform(a);bb=pre.transform(b)
            params=params_v2(depth,"xgb");params["n_jobs"]=2
            model=XGBClassifier(**params)
            model.fit(aa,y[tr])
            p=model.predict_proba(bb)[:,1]
            package={"model":model,"preprocessor":pre,"maps":maps,
                     "variant":variant,"params":params}
        elif name in ("digit6_xgb_d3","digit3_xgb_d3"):
            cols=("amount_usd","hours_since_last_txn","distance_from_home_km",
                  "account_balance_usd","velocity_score","merchant_risk_score") if name.startswith("digit6") else (
                  "amount_usd","velocity_score","merchant_risk_score")
            a,b,maps=digit_target_features(train,y[tr],tx,return_maps=True,columns=cols)
            extra=[c for c in a if c.startswith("digit_te_")]
            pre=make_tree_preprocessor(numeric_features=[*NUMERIC_FEATURES,*extra])
            aa=pre.fit_transform(a);bb=pre.transform(b)
            params=params_v2(3,"xgb");params["n_jobs"]=2
            model=XGBClassifier(**params)
            model.fit(aa,y[tr])
            p=model.predict_proba(bb)[:,1]
            package={"model":model,"preprocessor":pre,"maps":maps,
                     "columns":cols,"params":params}
        elif name=="ebm":
            from interpret.glassbox import ExplainableBoostingClassifier
            a,b,maps=encode_precision(train,y[tr],tx,"precision")
            extra=[c for c in a if c.startswith("digit_te_")]
            numeric=[*NUMERIC_FEATURES,*extra]
            names=[*numeric,*CATEGORICAL_FEATURES,*BINARY_FEATURES]
            aa=a.loc[:,names].copy();bb=b.loc[:,names].copy()
            for col in (*CATEGORICAL_FEATURES,*BINARY_FEATURES):
                aa[col]=aa[col].fillna("__MISSING__").astype(str)
                bb[col]=bb[col].fillna("__MISSING__").astype(str)
            # Khi fit EBM tốn RAM, chỉ giữ các ma trận fold đã chuẩn bị.
            del data, test, x, train, tx, a, b
            gc.collect()
            model=ExplainableBoostingClassifier(
                feature_names=names,
                feature_types=["continuous"]*len(numeric)+["nominal"]*(len(CATEGORICAL_FEATURES)+len(BINARY_FEATURES)),
                max_bins=128,max_interaction_bins=32,interactions=8,
                outer_bags=2,inner_bags=0,learning_rate=.03,max_rounds=3000,
                early_stopping_rounds=75,validation_size=.15,min_samples_leaf=50,
                n_jobs=1,random_state=42+fold)
            model.fit(aa,y[tr])
            p=model.predict_proba(bb)[:,1]
            package={"model":model,"maps":maps,"feature_names":names}
        else:
            raise ValueError(name)
        check_ram()
        if len(p)!=EXPECTED_TEST_ROWS or not np.isfinite(p).all() or p.min()<0 or p.max()>1:
            raise ValueError("Invalid test predictions")
        seconds=time.perf_counter()-started
    finally:
        stop.set();monitor.join(timeout=3)
    joblib.dump(package,model_path,compress=3)
    np.savez_compressed(path,test_ids=ids,test=p,fold=np.asarray(fold),
                        train_rows=np.asarray(len(tr)),seconds=np.asarray(seconds))
    print(json.dumps({"model":name,"fold":fold,"train_rows":len(tr),
                      "seconds":seconds,"ram_percent":psutil.virtual_memory().percent}),flush=True)


def run() -> None:
    for name in REFIT_MODELS:
        for fold in range(5):
            check_ram()
            cmd=[sys.executable,"-m","src.training.optimal_v6","--model",name,"--fold",str(fold)]
            result=subprocess.run(cmd,cwd=ROOT)
            if result.returncode:
                print(f"Paused/stopped at {name} fold {fold}: exit {result.returncode}",flush=True)
                raise SystemExit(result.returncode)
    finalize()


# Trộn rank V2 và EBM V4 với trọng số 80/20.
def finalize() -> None:
    if SUB.exists():
        raise FileExistsError(SUB)
    sample=pd.read_csv(ROOT/"datasets/raw/sample_submission.csv")
    test_ids=sample["id"].to_numpy()
    means={}
    durations={}
    artifact_meta=[]
    for name in REFIT_MODELS:
        chunks=[];secs=[]
        for fold in range(5):
            path=OUT/f"round26_{name}_fold{fold}.npz"
            with np.load(path) as z:
                if not np.array_equal(z["test_ids"],test_ids):
                    raise ValueError(f"Test IDs mismatch: {path}")
                chunks.append(z["test"].copy());secs.append(float(z["seconds"]))
            artifact_meta.append({"path":str(path.relative_to(ROOT)).replace("\\","/"),"sha256":digest(path)})
            model_path=OUT/f"round26_{name}_fold{fold}.joblib"
            artifact_meta.append({"path":str(model_path.relative_to(ROOT)).replace("\\","/"),"sha256":digest(model_path)})
        means[name]=np.mean(chunks,axis=0)
        durations[name]=sum(secs)
    ebm_prior=ROOT/"experiments/deep_optimization/optimal_v4/ebm_predictions.npz"
    with np.load(ebm_prior) as z:
        if not np.array_equal(z["test_ids"],test_ids):
            raise ValueError("Frozen V4 EBM test IDs mismatch")
        means["ebm"]=z["test"].copy()
    prior=ROOT/"experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz"
    with np.load(prior) as z:
        if not np.array_equal(z["test_ids"],test_ids):
            raise ValueError("Frozen prior ML/DL test IDs mismatch")
        prior_test=z["test"]@np.array([.30,.30,.35,.05])
    r6=.5*means["digit6_xgb_d3"]+.3*means["digit3_xgb_d3"]+.2*prior_test
    v2=.4*means["numeric_extended_xgb_d3"]+.4*means["combined_xgb_d2"]+.2*r6
    rank=lambda p:rankdata(p,method="average")/len(p)
    # Blend theo rank: 80% V2 và 20% EBM V4 đã đóng băng.
    final=.8*rank(v2)+.2*rank(means["ebm"])
    if not np.isfinite(final).all() or final.min()<0 or final.max()>1:
        raise ValueError("Invalid final probabilities")
    frame=pd.DataFrame({"id":test_ids,"is_fraud":final})
    with SUB.open("x",encoding="utf-8",newline="") as f:
        frame.to_csv(f,index=False)
    readback=pd.read_csv(SUB)
    if list(readback.columns)!=list(sample.columns) or len(readback)!=EXPECTED_TEST_ROWS or not np.array_equal(readback["id"],test_ids):
        raise ValueError("Submission schema, rows or ID order invalid")
    if not np.isfinite(readback["is_fraud"]).all() or readback["is_fraud"].min()<0 or readback["is_fraud"].max()>1:
        raise ValueError("Submission prediction range invalid")
    meta={"experiment":"optimal_v6_round26","external_data":False,"kaggle_uploaded":False,
          "full_training_rows":699960,"folds":5,"seed":42,
          "partial_refit":True,"reused_components":["V4 EBM test predictions (20% rank component)",
              "prior ML/DL ensemble within Round6 (effective V2 probability weight 0.04 before rank blend)"],
          "ebm_refit_status":"RAM guard stopped fold 0 above 85% system memory; V4 test prediction reused",
          "ebm_reused_artifact":str(ebm_prior.relative_to(ROOT)).replace("\\","/"),
          "ebm_reused_sha256":digest(ebm_prior),
          "reused_artifact":str(prior.relative_to(ROOT)).replace("\\","/"),"reused_sha256":digest(prior),
          "weights":{"v4_v2_rank":.8,"v4_ebm_rank":.2,"v2_numeric_d3":.4,"v2_combined_d2":.4,
                     "v2_round6":.2,"round6_digit6":.5,"round6_digit3":.3,"round6_prior_ml_dl":.2,
                     "prior_xgb":.3,"prior_catboost":.3,"prior_lightgbm":.35,"prior_mlp":.05},
          "training_seconds_by_model":durations,"artifacts":artifact_meta,
          "submission":{"path":str(SUB.relative_to(ROOT)).replace("\\","/"),"rows":len(readback),
                        "schema":list(readback.columns),"ids_match":True,
                        "min":float(readback["is_fraud"].min()),"max":float(readback["is_fraud"].max()),
                        "sha256":digest(SUB)}}
    (OUT/"final_manifest.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(json.dumps(meta["submission"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",choices=MODELS)
    parser.add_argument("--fold",type=int,choices=range(5))
    args=parser.parse_args()
    if args.model is not None:
        if args.fold is None: raise ValueError("--fold required")
        fit_one(args.model,args.fold)
    else:
        run()
