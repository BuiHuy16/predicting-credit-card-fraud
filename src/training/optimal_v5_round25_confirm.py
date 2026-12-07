"""Vòng 25: xác nhận phần bổ sung linear-tree precision trên các fold dùng chung."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.data.loading import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_test, load_train
from src.data.splitting import load_split
from src.training.optimal_v3 import collect_old, encode as encode_precision

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "deep_optimization" / "optimal_v5"
V4 = ROOT / "experiments" / "deep_optimization" / "optimal_v4"
OUT.mkdir(parents=True, exist_ok=True)


def rank(x):
    return rankdata(x, method="average") / len(x)


def metric(y,p):
    return {"roc_auc":float(roc_auc_score(y,p)),
            "pr_auc":float(average_precision_score(y,p))}


# Xác nhận blend trên năm fold sau màn sàng lọc.
def main():
    split = load_split(load_train())
    test = load_test()
    x = split.X_train.reset_index(drop=True)
    holdout_x = split.X_validation.reset_index(drop=True)
    test_x = test.iloc[:, 1:].reset_index(drop=True)
    y = split.y_train.to_numpy(dtype=np.int8)
    hy = split.y_validation.to_numpy(dtype=np.int8)
    ids = split.train_ids.to_numpy()
    hids = split.validation_ids.to_numpy()
    tids = test["id"].to_numpy()
    with np.load(V4 / "ebm_predictions.npz") as f:
        ebm = {k:f[k].copy() for k in f.files}
    with np.load(OUT / "round19_stack_predictions.npz") as f:
        stack = {k:f[k].copy() for k in f.files}
    for key, expected in (("train_ids",ids),( "holdout_ids",hids),("test_ids",tids)):
        if not np.array_equal(ebm[key], expected) or not np.array_equal(stack[key], expected):
            raise ValueError(f"Frozen artifact {key} mismatch")
    v2_oof, v2_holdout, v2_test = collect_old(y, ids)
    v4 = {"oof":.8*rank(v2_oof)+.2*rank(ebm["oof"]),
          "holdout":.8*rank(v2_holdout)+.2*rank(ebm["holdout"]),
          "test":.8*rank(v2_test)+.2*rank(ebm["test"])}
    cv = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(x,y))
    oof = np.full(len(y), np.nan)
    hp = []
    tp = []
    fold_rows = []
    for fold,(fit_idx,val_idx) in enumerate(cv):
        artifact = OUT / f"round25_linear_tree_fold{fold}.npz"
        model_path = OUT / f"round25_linear_tree_fold{fold}.joblib"
        if artifact.exists():
            with np.load(artifact) as f:
                if not np.array_equal(f["oof_ids"], ids[val_idx]) or \
                   not np.array_equal(f["holdout_ids"], hids) or \
                   not np.array_equal(f["test_ids"], tids):
                    raise ValueError(f"Fold {fold} artifact IDs mismatch")
                vp=f["oof"].copy(); hv=f["holdout"].copy(); tv=f["test"].copy()
                elapsed=float(f["seconds"])
        else:
            start=time.perf_counter()
            train_x=x.iloc[fit_idx].reset_index(drop=True)
            eval_x=pd.concat([x.iloc[val_idx],holdout_x,test_x],ignore_index=True)
            train, eval_frame, maps=encode_precision(train_x,y[fit_idx],eval_x,"precision")
            numeric=[*NUMERIC_FEATURES,*[c for c in train if c.startswith("digit_te_")]]
            scaler=StandardScaler()
            a=scaler.fit_transform(train[numeric])
            b=scaler.transform(eval_frame[numeric])
            for j,col in enumerate(numeric):
                train[col]=a[:,j]
                eval_frame[col]=b[:,j]
            categories={}
            for col in CATEGORICAL_FEATURES:
                cats=list(pd.Index(train[col].unique()))
                train[col]=pd.Categorical(train[col],categories=cats)
                eval_frame[col]=pd.Categorical(eval_frame[col],categories=cats)
                categories[col]=cats
            for col in BINARY_FEATURES:
                train[col]=train[col].astype(np.int8)
                eval_frame[col]=eval_frame[col].astype(np.int8)
            model=lgb.LGBMClassifier(objective="binary",linear_tree=True,
                       n_estimators=500,learning_rate=.03,max_depth=2,num_leaves=4,
                       min_child_samples=100,reg_lambda=5.,max_bin=128,
                       n_jobs=4,random_state=42,verbosity=-1)
            model.fit(train,y[fit_idx],categorical_feature=list(CATEGORICAL_FEATURES))
            pred=model.predict_proba(eval_frame)[:,1]
            vp=pred[:len(val_idx)]
            hv=pred[len(val_idx):len(val_idx)+len(hids)]
            tv=pred[len(val_idx)+len(hids):]
            elapsed=time.perf_counter()-start
            for q in (vp,hv,tv):
                if not np.isfinite(q).all() or q.min()<0 or q.max()>1:
                    raise ValueError("Invalid fold probabilities")
            np.savez_compressed(artifact,oof_indices=val_idx,oof_ids=ids[val_idx],oof=vp,
                                holdout_ids=hids,holdout=hv,test_ids=tids,test=tv,
                                seconds=np.asarray(elapsed))
            joblib.dump({"model":model,"scaler":scaler,"categories":categories,
                         "target_encoding_maps":maps,"numeric_features":numeric},
                        model_path,compress=3)
        oof[val_idx]=vp
        hp.append(hv);tp.append(tv)
        fold_rows.append({"fold":fold,"seconds":elapsed,"model":metric(y[val_idx],vp),
                          "v4":metric(y[val_idx],v4["oof"][val_idx]),
                          "artifact":str(artifact.relative_to(ROOT))})
        print(json.dumps(fold_rows[-1]),flush=True)
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete OOF")
    predictions={"oof":oof,"holdout":np.mean(hp,axis=0),"test":np.mean(tp,axis=0)}
    np.savez_compressed(OUT / "round25_linear_tree_predictions.npz",
                        train_ids=ids,y=y,oof=oof,holdout_ids=hids,holdout_y=hy,
                        holdout=predictions["holdout"],test_ids=tids,test=predictions["test"])
    candidates={}
    for name,base in (("v4",v4),("stack",stack)):
        blend={key:.9*rank(base[key])+.1*rank(predictions[key]) for key in ("oof","holdout","test")}
        candidates[name]={"oof":metric(y,blend["oof"]),
                          "holdout":metric(hy,blend["holdout"]),
                          "fold_deltas":[float(roc_auc_score(y[ix],blend["oof"][ix])-
                                               roc_auc_score(y[ix],v4["oof"][ix]))
                                         for _,ix in cv]}
        np.savez_compressed(OUT / f"round25_blend_{name}.npz",train_ids=ids,y=y,
                            oof=blend["oof"],holdout_ids=hids,holdout_y=hy,
                            holdout=blend["holdout"],test_ids=tids,test=blend["test"])
    result={"round":25,"model":"precision-digit LightGBM with linear leaves",
            "model_oof":metric(y,oof),"model_holdout":metric(hy,predictions["holdout"]),
            "v4_oof":metric(y,v4["oof"]),"v4_holdout":metric(hy,v4["holdout"]),
            "stack_oof":metric(y,stack["oof"]),"stack_holdout":metric(hy,stack["holdout"]),
            "fixed_10pct_rank_blends":candidates,"folds":fold_rows,
            "total_train_seconds":sum(row["seconds"] for row in fold_rows)}
    (OUT / "round25_confirmation_metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="folds"}),flush=True)


if __name__=="__main__":
    main()
