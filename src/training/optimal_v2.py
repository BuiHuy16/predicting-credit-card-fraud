"""Các vòng S6E11 từ vòng 7: thử mã hóa digit và tương tác trong từng fold."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.data.loading import FEATURE_COLUMNS, NUMERIC_FEATURES, CATEGORICAL_FEATURES, load_train, load_test
from src.data.splitting import load_split
from src.models.ml import make_tree_preprocessor

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/"experiments/deep_optimization/optimal_v1"
OUT=ROOT/"experiments/deep_optimization/optimal_v2"
OUT.mkdir(parents=True,exist_ok=True)
SIX=("amount_usd","hours_since_last_txn","distance_from_home_km",
     "account_balance_usd","velocity_score","merchant_risk_score")
EXTRA=("txn_count_last_24h","cvv_retry_count","customer_age","prior_disputes")


def score(y,p):
    return {"roc_auc":float(roc_auc_score(y,p)),"pr_auc":float(average_precision_score(y,p))}


# Tạo đặc trưng số và tương tác để cây bắt tín hiệu phi tuyến.
def key_features(x,variant):
    keys={}
    for col in SIX+(EXTRA if variant in ("numeric_extended","combined") else ()):
        v=np.abs(x[col].to_numpy(dtype=float))
        scaled=np.rint(v*100).astype(np.int64)
        # Khóa hai chữ số cuối trùng với cents, nên chỉ tạo một bản.
        keys[f"{col}_cent"]=pd.Series(scaled%100,index=x.index).astype(str)
        keys[f"{col}_leading2"]=pd.Series(scaled,index=x.index).astype(str).str.lstrip("0").str[:2].replace("","0")
    if variant in ("interactions","combined"):
        category=x["merchant_category"].astype(str)
        cvv=x["cvv_retry_count"].astype(str)
        new=x["is_new_merchant"].astype(str)
        risk=keys["merchant_risk_score_leading2"]
        velocity=keys["velocity_score_leading2"]
        amount=keys["amount_usd_leading2"]
        keys["risk_digit_x_cvv"]=risk+"|"+cvv
        keys["velocity_digit_x_new_merchant"]=velocity+"|"+new
        keys["amount_digit_x_category"]=amount+"|"+category
    return keys


# Target encoding học mapping từ các inner folds còn lại.
def encode(train,y,valid,variant):
    train_keys=key_features(train,variant)
    valid_keys=key_features(valid,variant)
    a=train.copy(); b=valid.copy(); maps={}
    inner=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    prior=float(y.mean())
    for name,key in train_keys.items():
        key=key.reset_index(drop=True)
        encoded=np.full(len(y),np.nan)
        for tr,va in inner.split(np.zeros(len(y)),y):
            sub=pd.DataFrame({"key":key.iloc[tr].to_numpy(),"y":y[tr]})
            stat=sub.groupby("key").y.agg(["sum","count"])
            fp=float(y[tr].mean())
            mapping=(stat["sum"]+30*fp)/(stat["count"]+30)
            encoded[va]=key.iloc[va].map(mapping).fillna(fp).to_numpy()
        stat=pd.DataFrame({"key":key.to_numpy(),"y":y}).groupby("key").y.agg(["sum","count"])
        mapping=(stat["sum"]+30*prior)/(stat["count"]+30)
        a[f"digit_te_{name}"]=encoded
        b[f"digit_te_{name}"]=valid_keys[name].map(mapping).fillna(prior).to_numpy()
        maps[name]=mapping.to_dict()
    if not np.isfinite(a.filter(like="digit_te_").to_numpy()).all():
        raise ValueError("Incomplete inner OOF encoding")
    return a,b,maps


def params(depth,algorithm):
    if algorithm=="xgb":
        return dict(n_estimators=1300,max_depth=depth,learning_rate=.044,
                    subsample=.85,colsample_bytree=.85,scale_pos_weight=2.3,
                    eval_metric="auc",n_jobs=4,random_state=42,tree_method="hist")
    return dict(n_estimators=900,max_depth=depth,num_leaves=2**depth,
                learning_rate=.03,min_child_samples=80,reg_lambda=2.0,
                verbosity=-1,n_jobs=4,random_state=42,objective="binary")


def fit_predict(train,y,valid,variant,depth,algorithm):
    a,b,maps=encode(train,y,valid,variant)
    extra=[c for c in a.columns if c.startswith("digit_te_")]
    pre=make_tree_preprocessor(numeric_features=[*NUMERIC_FEATURES,*extra])
    x=pre.fit_transform(a); v=pre.transform(b)
    model=XGBClassifier(**params(depth,algorithm)) if algorithm=="xgb" else lgb.LGBMClassifier(**params(depth,algorithm))
    model.fit(x,y)
    return model.predict_proba(v)[:,1], {"model":model,"preprocessor":pre,"maps":maps,
                                        "variant":variant,"prior":float(y.mean()),"feature_order":list(a.columns)}


# Tái dựng prediction V1 đúng fold và thứ tự ID.
def baseline_vectors(y,train_ids):
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
    def collect(name):
        zs=[np.load(OLD/f"final_{name}_fold{k}.npz") for k in range(5)]
        oof=np.full(len(y),np.nan)
        for k,(_,va) in enumerate(folds): oof[va]=zs[k]["oof"]
        return (oof,np.mean([z["holdout"] for z in zs],axis=0),
                np.mean([z["test"] for z in zs],axis=0))
    d6=collect("digit6"); d3=collect("digit_te")
    prior=np.load(ROOT/"experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz")
    if not np.array_equal(prior["train_ids"],train_ids): raise ValueError("Baseline IDs differ")
    p=tuple(prior[k]@np.array([.30,.30,.35,.05]) for k in ("oof","holdout","test"))
    return tuple(.5*a+.3*b+.2*c for a,b,c in zip(d6,d3,p))


def analyze():
    split=load_split(load_train()); y=split.y_train.to_numpy()
    rows=[]
    for col in NUMERIC_FEATURES:
        v=split.X_train[col].to_numpy(dtype=float)
        auc=roc_auc_score(y,v)
        rows.append({"feature":col,"single_feature_auc":float(max(auc,1-auc)),
                     "unique_values":int(pd.Series(v).nunique())})
    rows.sort(key=lambda z:-z["single_feature_auc"])
    (OUT/"round7_feature_strength.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print(json.dumps(rows,indent=2),flush=True)


def screen():
    split=load_split(load_train()); y=split.y_train.to_numpy()
    folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=2026).split(np.zeros(len(y)),y))
    cases=(("numeric_extended",3,"xgb"),("interactions",3,"xgb"),
           ("combined",3,"xgb"),("combined",2,"xgb"),("combined",4,"xgb"),
           ("combined",3,"lgb"))
    results=[]
    for variant,depth,algorithm in cases:
        name=f"{variant}_{algorithm}_d{depth}"
        oof=np.full(len(y),np.nan); fs=[]; started=time.perf_counter()
        for k,(tr,va) in enumerate(folds):
            pred,_=fit_predict(split.X_train.iloc[tr],y[tr],split.X_train.iloc[va],
                               variant,depth,algorithm)
            oof[va]=pred; fs.append(score(y[va],pred))
            print(name,k,fs[-1],flush=True)
        path=OUT/f"screen_{name}.npz"
        np.savez_compressed(path,id=split.train_ids.to_numpy(),y=y,pred=oof)
        results.append({"name":name,"variant":variant,"depth":depth,"algorithm":algorithm,
                        "oof":score(y,oof),"folds":fs,"seconds":time.perf_counter()-started,
                        "artifact":str(path.relative_to(ROOT))})
        (OUT/"rounds7_8_screen.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2),flush=True)


def analyze_screen():
    y=np.load(OLD/"round6_digit_te_six_columns_oof.npz")["y"]
    old=np.load(OLD/"round6_digit_te_six_columns_oof.npz")["pred"]
    names=("numeric_extended_xgb_d3","combined_xgb_d2","combined_lgb_d3")
    p={n:np.load(OUT/f"screen_{n}.npz")["pred"] for n in names}
    result={"old_digit6":score(y,old)}
    for n in names:
        result[n]=score(y,p[n])
        result[f"old_50_{n}_50"]=score(y,.5*old+.5*p[n])
    result["numeric_50_combined_d2_50"]=score(y,.5*p[names[0]]+.5*p[names[1]])
    result["numeric_50_lgb_50"]=score(y,.5*p[names[0]]+.5*p[names[2]])
    result["numeric_60_combined_d2_20_lgb_20"]=score(y,.6*p[names[0]]+.2*p[names[1]]+.2*p[names[2]])
    (OUT/"screen_blends.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


# Chọn ứng viên bằng OOF và kiểm tra thêm trên holdout.
def final():
    start=time.perf_counter()
    split=load_split(load_train()); test=load_test()
    y=split.y_train.to_numpy(); yh=split.y_validation.to_numpy()
    train_ids=split.train_ids.to_numpy()
    old=baseline_vectors(y,train_ids)
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
    cases=(("numeric_extended_xgb_d3","numeric_extended",3,"xgb"),
           ("combined_xgb_d2","combined",2,"xgb"))
    both=pd.concat([split.X_validation,test.loc[:,FEATURE_COLUMNS]],ignore_index=True)
    nh=len(split.X_validation)
    vectors={}; training=[]
    for name,variant,depth,algorithm in cases:
        oof=np.full(len(y),np.nan); hp=[]; tp=[]
        for k,(tr,va) in enumerate(folds):
            pred_path=OUT/f"final_{name}_fold{k}.npz"
            model_path=OUT/f"final_{name}_fold{k}.joblib"
            if pred_path.exists():
                with np.load(pred_path) as z:
                    p,ph,pt=z["oof"],z["holdout"],z["test"]
                    duration=float(z["seconds"])
            else:
                started=time.perf_counter()
                valid=pd.concat([split.X_train.iloc[va],both],ignore_index=True)
                prediction,bundle=fit_predict(split.X_train.iloc[tr],y[tr],valid,
                                              variant,depth,algorithm)
                p=prediction[:len(va)]
                ph=prediction[len(va):len(va)+nh]
                pt=prediction[len(va)+nh:]
                duration=time.perf_counter()-started
                joblib.dump(bundle,model_path)
                np.savez_compressed(pred_path,oof=p,holdout=ph,test=pt,seconds=duration)
            if tuple(map(len,(p,ph,pt)))!=(len(va),len(split.X_validation),len(test)):
                raise ValueError("Fold prediction shape mismatch")
            if any(not np.isfinite(v).all() or np.min(v)<0 or np.max(v)>1 for v in (p,ph,pt)):
                raise ValueError("Invalid fold probabilities")
            oof[va]=p; hp.append(ph); tp.append(pt)
            row={"name":name,"fold":k,"seconds":duration,"oof":score(y[va],p),
                 "model":str(model_path.relative_to(ROOT)),"predictions":str(pred_path.relative_to(ROOT))}
            training.append(row)
            print(name,k,row["oof"],flush=True)
        vectors[name]=(oof,np.mean(hp,axis=0),np.mean(tp,axis=0))
    a=vectors[cases[0][0]]; b=vectors[cases[1][0]]
    candidates={
        "round6":old,
        "new_50_50":tuple(.5*x+.5*z for x,z in zip(a,b)),
        "numeric_40_combined_40_round6_20":tuple(.4*x+.4*z+.2*q for x,z,q in zip(a,b,old)),
        "numeric_45_combined_35_round6_20":tuple(.45*x+.35*z+.2*q for x,z,q in zip(a,b,old)),
        "numeric_30_combined_30_round6_40":tuple(.3*x+.3*z+.4*q for x,z,q in zip(a,b,old)),
    }
    results={name:{"oof":score(y,p[0]),"holdout":score(yh,p[1])} for name,p in candidates.items()}
    selected=max(candidates,key=lambda n:results[n]["oof"]["roc_auc"])
    # Holdout là bước kiểm tra độc lập, không dùng để dò trọng số.
    chosen=selected if results[selected]["holdout"]["roc_auc"]>results["round6"]["holdout"]["roc_auc"] else "round6"
    target=ROOT/"outputs/submissions/final_submission_optimal_v2.csv"
    if target.exists(): raise FileExistsError(target)
    submission=pd.DataFrame({"id":test.id,"is_fraud":candidates[chosen][2]})
    sample=pd.read_csv(ROOT/"datasets/raw/sample_submission.csv")
    if (list(submission.columns)!=list(sample.columns) or not np.array_equal(submission.id,sample.id)
            or not submission.id.is_unique or not np.isfinite(submission.is_fraud).all()
            or not submission.is_fraud.between(0,1).all()):
        raise ValueError("Submission contract failed")
    submission.to_csv(target,index=False)
    verify=pd.read_csv(target)
    if not np.array_equal(verify.id,sample.id) or not np.allclose(verify.is_fraud,submission.is_fraud):
        raise ValueError("Submission readback failed")
    manifest={"selected_by_oof":selected,"chosen_after_holdout_guard":chosen,
              "candidates":results,"models":{name:{"variant":variant,"depth":depth,
              "algorithm":algorithm,"params":params(depth,algorithm)} for name,variant,depth,algorithm in cases},
              "training":training,"training_seconds_sum":sum(r["seconds"] for r in training),
              "wall_seconds":time.perf_counter()-start,
              "folds":5,"fold_seed":42,"inner_encoding_folds":5,"external_data_used":False,
              "submission":{"path":str(target.relative_to(ROOT)),"rows":len(submission),
                            "sha256":hashlib.sha256(target.read_bytes()).hexdigest()},
              "kaggle_uploaded":False}
    (OUT/"final_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("stage",choices=["analyze","screen","analyze_screen","final"])
    args=parser.parse_args()
    if args.stage=="analyze": analyze()
    elif args.stage=="screen": screen()
    elif args.stage=="analyze_screen": analyze_screen()
    else: final()
