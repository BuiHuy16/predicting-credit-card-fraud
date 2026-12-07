"""Các vòng S6E11 từ vòng 10 dựa trên phần dư; không dùng dữ liệu ngoài hay chọn theo leaderboard."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from src.data.loading import FEATURE_COLUMNS, NUMERIC_FEATURES, load_train, load_test
from src.data.splitting import load_split
from src.models.ml import make_tree_preprocessor
from src.training.optimal_v2 import encode as encode_v2, key_features as keys_v2, params as params_v2

ROOT=Path(__file__).resolve().parents[2]
V1=ROOT/"experiments/deep_optimization/optimal_v1"
V2=ROOT/"experiments/deep_optimization/optimal_v2"
OUT=ROOT/"experiments/deep_optimization/optimal_v3"
OUT.mkdir(parents=True,exist_ok=True)


def score(y,p): return {"roc_auc":float(roc_auc_score(y,p)),"pr_auc":float(average_precision_score(y,p))}


def collect_old(y,ids):
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
    def get(path_pattern):
        zs=[np.load(path_pattern(k)) for k in range(5)]
        o=np.full(len(y),np.nan)
        for k,(_,va) in enumerate(folds): o[va]=zs[k]["oof"]
        return o,np.mean([z["holdout"] for z in zs],axis=0),np.mean([z["test"] for z in zs],axis=0)
    a=get(lambda k:V2/f"final_numeric_extended_xgb_d3_fold{k}.npz")
    b=get(lambda k:V2/f"final_combined_xgb_d2_fold{k}.npz")
    d6=get(lambda k:V1/f"final_digit6_fold{k}.npz")
    d3=get(lambda k:V1/f"final_digit_te_fold{k}.npz")
    prior=np.load(ROOT/"experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz")
    if not np.array_equal(prior["train_ids"],ids): raise ValueError("Old OOF ID mismatch")
    p=tuple(prior[k]@np.array([.30,.30,.35,.05]) for k in ("oof","holdout","test"))
    r6=tuple(.5*x+.3*z+.2*q for x,z,q in zip(d6,d3,p))
    return tuple(.4*x+.4*z+.2*q for x,z,q in zip(a,b,r6))


# Xem lỗi còn lại của V2 để tìm tín hiệu mới.
def residual():
    split=load_split(load_train()); y=split.y_train.to_numpy()
    pred=collect_old(y,split.train_ids.to_numpy())[0]
    x=split.X_train.reset_index(drop=True)
    rows=[]
    for feature in ("merchant_risk_score","velocity_score","cvv_retry_count",
                    "customer_age","txn_count_last_24h","merchant_category",
                    "auth_method","is_new_merchant"):
        series=x[feature]
        if feature in ("merchant_risk_score","velocity_score","customer_age","txn_count_last_24h"):
            group=pd.qcut(series,q=5,duplicates="drop").astype(str)
        else: group=series.astype(str)
        for value,indices in group.groupby(group).groups.items():
            idx=np.asarray(list(indices),dtype=int)
            if len(idx)<1000 or y[idx].sum()<15: continue
            rows.append({"feature":feature,"group":str(value),"rows":len(idx),
                         "positive":int(y[idx].sum()),"fraud_rate":float(y[idx].mean()),
                         "mean_score":float(pred[idx].mean()),
                         "auc":float(roc_auc_score(y[idx],pred[idx])),
                         "positive_mean_score":float(pred[idx][y[idx]==1].mean())})
    missed=(y==1)&(pred<np.quantile(pred,0.95))
    report={"baseline_oof":score(y,pred),"missed_positives_below_global_95th_percentile":int(missed.sum()),
            "groups":rows}
    (OUT/"round10_residual.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)


# Kết hợp digit với phương thức xác thực để tạo khóa precision.
def precision_keys(x):
    keys=keys_v2(x,"numeric_extended")
    for col in ("merchant_risk_score","velocity_score"):
        v=np.abs(x[col].to_numpy(dtype=float))
        scaled=np.rint(v*10).astype(np.int64)
        keys[f"{col}_tenths_digit"]=pd.Series(scaled%10,index=x.index).astype(str)
        keys[f"{col}_integer_last_digit"]=pd.Series((scaled//10)%10,index=x.index).astype(str)
        keys[f"{col}_leading3"]=pd.Series(scaled,index=x.index).astype(str).str.lstrip("0").str[:3].replace("","0")
    amount=np.rint(np.abs(x.amount_usd.to_numpy(dtype=float))*100).astype(np.int64)
    keys["amount_dollar_last_digit"]=pd.Series((amount//100)%10,index=x.index).astype(str)
    keys["risk_digit_x_auth"]=keys["merchant_risk_score_leading2"]+"|"+x.auth_method.astype(str)
    keys["velocity_digit_x_auth"]=keys["velocity_score_leading2"]+"|"+x.auth_method.astype(str)
    return keys


# Mã hóa target theo inner folds để tránh leakage.
def encode(train,y,valid,variant):
    if variant!="precision": return encode_v2(train,y,valid,variant)
    kt=precision_keys(train); kv=precision_keys(valid)
    a=train.copy(); b=valid.copy(); maps={}
    inner=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
    prior=float(y.mean())
    for name,key in kt.items():
        key=key.reset_index(drop=True); enc=np.full(len(y),np.nan)
        for tr,va in inner:
            stat=pd.DataFrame({"key":key.iloc[tr].to_numpy(),"y":y[tr]}).groupby("key").y.agg(["sum","count"])
            fp=float(y[tr].mean()); mapping=(stat["sum"]+30*fp)/(stat["count"]+30)
            enc[va]=key.iloc[va].map(mapping).fillna(fp).to_numpy()
        stat=pd.DataFrame({"key":key.to_numpy(),"y":y}).groupby("key").y.agg(["sum","count"])
        mapping=(stat["sum"]+30*prior)/(stat["count"]+30)
        a[f"digit_te_{name}"]=enc
        b[f"digit_te_{name}"]=kv[name].map(mapping).fillna(prior).to_numpy()
        maps[name]=mapping.to_dict()
    return a,b,maps


def model_config(name):
    if name=="cat_combined": return "combined",4,"cat",42
    if name=="lgb_combined": return "combined",3,"lgb",42
    if name=="xgb_precision": return "precision",3,"xgb",42
    if name=="xgb_seed17": return "numeric_extended",3,"xgb",17
    if name=="xgb_seed73": return "numeric_extended",3,"xgb",73
    raise ValueError(name)


def fit(train,y,valid,name):
    variant,depth,algo,seed=model_config(name)
    a,b,maps=encode(train,y,valid,variant)
    extra=[c for c in a.columns if c.startswith("digit_te_")]
    pre=make_tree_preprocessor(numeric_features=[*NUMERIC_FEATURES,*extra])
    x=pre.fit_transform(a); v=pre.transform(b)
    if algo=="xgb":
        p=params_v2(depth,"xgb"); p["random_state"]=seed
        model=XGBClassifier(**p)
    elif algo=="lgb":
        p=params_v2(depth,"lgb"); model=LGBMClassifier(**p)
    else:
        p=dict(iterations=800,depth=depth,learning_rate=.04,loss_function="Logloss",
               verbose=False,thread_count=4,random_seed=seed)
        model=CatBoostClassifier(**p)
    model.fit(x,y)
    return model.predict_proba(v)[:,1],{"model":model,"preprocessor":pre,"maps":maps,
                                      "variant":variant,"params":p,"prior":float(y.mean())}


def screen():
    split=load_split(load_train()); y=split.y_train.to_numpy()
    folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=2026).split(np.zeros(len(y)),y))
    results=[]
    for name in ("xgb_precision","lgb_combined","cat_combined","xgb_seed17","xgb_seed73"):
        path=OUT/f"screen_{name}.npz"
        if name=="lgb_combined":
            path=V2/"screen_combined_lgb_d3.npz"
            z=np.load(path); oof=z["pred"]; seconds=0.0
        elif path.exists():
            z=np.load(path); oof=z["pred"]; seconds=float(z["seconds"])
        else:
            oof=np.full(len(y),np.nan); started=time.perf_counter()
            for k,(tr,va) in enumerate(folds):
                p,_=fit(split.X_train.iloc[tr],y[tr],split.X_train.iloc[va],name)
                oof[va]=p
                print(name,k,score(y[va],p),flush=True)
            seconds=time.perf_counter()-started
            np.savez_compressed(path,id=split.train_ids.to_numpy(),y=y,pred=oof,seconds=seconds)
        results.append({"name":name,"oof":score(y,oof),"seconds":seconds,
                        "artifact":str(path.relative_to(ROOT))})
        (OUT/"rounds11_12_screen.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2),flush=True)


def analyze_screen():
    split=load_split(load_train()); y=split.y_train.to_numpy()
    old=collect_old(y,split.train_ids.to_numpy())[0]
    names=("xgb_precision","lgb_combined","cat_combined","xgb_seed17","xgb_seed73")
    p={n:np.load((V2/"screen_combined_lgb_d3.npz") if n=="lgb_combined" else (OUT/f"screen_{n}.npz"))["pred"] for n in names}
    report={"v2":score(y,old)}
    for n in names:
        report[n]=score(y,p[n])
        for w in (.10,.20,.30): report[f"v2_{1-w:.2f}_{n}_{w:.2f}"]=score(y,(1-w)*old+w*p[n])
    report["v2_80_seed17_10_seed73_10"]=score(y,.8*old+.1*p["xgb_seed17"]+.1*p["xgb_seed73"])
    rank=lambda a:pd.Series(a).rank(method="average",pct=True).to_numpy()
    for n in names: report[f"v2_rank80_{n}_20"]=score(y,.8*rank(old)+.2*rank(p[n]))
    (OUT/"round12_screen_blends.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)


# So blend xác suất và rank theo OOF, rồi áp điều kiện holdout.
def final():
    started=time.perf_counter()
    split=load_split(load_train()); test=load_test()
    y=split.y_train.to_numpy(); yh=split.y_validation.to_numpy()
    ids=split.train_ids.to_numpy(); old=collect_old(y,ids)
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
    both=pd.concat([split.X_validation,test.loc[:,FEATURE_COLUMNS]],ignore_index=True)
    nh=len(split.X_validation); vectors={}; rows=[]
    for name in ("xgb_precision","xgb_seed17","xgb_seed73"):
        oof=np.full(len(y),np.nan); hp=[]; tp=[]
        for k,(tr,va) in enumerate(folds):
            pred_path=OUT/f"final_{name}_fold{k}.npz"
            model_path=OUT/f"final_{name}_fold{k}.joblib"
            if pred_path.exists():
                with np.load(pred_path) as z:
                    p,ph,pt=z["oof"],z["holdout"],z["test"]
                    seconds=float(z["seconds"])
            else:
                t0=time.perf_counter()
                valid=pd.concat([split.X_train.iloc[va],both],ignore_index=True)
                predictions,bundle=fit(split.X_train.iloc[tr],y[tr],valid,name)
                p=predictions[:len(va)]
                ph=predictions[len(va):len(va)+nh]
                pt=predictions[len(va)+nh:]
                seconds=time.perf_counter()-t0
                joblib.dump(bundle,model_path)
                np.savez_compressed(pred_path,oof=p,holdout=ph,test=pt,seconds=seconds)
            if tuple(map(len,(p,ph,pt)))!=(len(va),nh,len(test)):
                raise ValueError("Fold prediction lengths differ")
            if any(not np.isfinite(v).all() or np.min(v)<0 or np.max(v)>1 for v in (p,ph,pt)):
                raise ValueError("Invalid fold predictions")
            oof[va]=p; hp.append(ph); tp.append(pt)
            row={"model":name,"fold":k,"seconds":seconds,"oof":score(y[va],p),
                 "artifact_model":str(model_path.relative_to(ROOT)),
                 "artifact_predictions":str(pred_path.relative_to(ROOT))}
            rows.append(row); print(name,k,row["oof"],flush=True)
        vectors[name]=(oof,np.mean(hp,axis=0),np.mean(tp,axis=0))
    pr=vectors["xgb_precision"]; s17=vectors["xgb_seed17"]; s73=vectors["xgb_seed73"]
    def blend(*parts): return tuple(sum(w*p[i] for w,p in parts) for i in range(3))
    rank=lambda a:pd.Series(a).rank(method="average",pct=True).to_numpy()
    candidates={
        "v2":old,
        "v2_70_precision_30":blend((.7,old),(.3,pr)),
        "v2_70_seed73_30":blend((.7,old),(.3,s73)),
        "v2_70_seed17_15_seed73_15":blend((.7,old),(.15,s17),(.15,s73)),
        "v2_60_precision_20_seed73_20":blend((.6,old),(.2,pr),(.2,s73)),
        "v2_60_seed17_20_seed73_20":blend((.6,old),(.2,s17),(.2,s73)),
        "rank_v2_80_seed73_20":tuple(.8*rank(a)+.2*rank(b) for a,b in zip(old,s73)),
        "rank_v2_80_precision_20":tuple(.8*rank(a)+.2*rank(b) for a,b in zip(old,pr)),
    }
    report={}
    for name,p in candidates.items():
        deltas=[]
        for _,va in folds:
            deltas.append(float(roc_auc_score(y[va],p[0][va])-roc_auc_score(y[va],old[0][va])))
        report[name]={"oof":score(y,p[0]),"holdout":score(yh,p[1]),
                      "fold_delta_roc_auc":deltas,"positive_folds":sum(d>0 for d in deltas)}
    eligible=[n for n in candidates if n!="v2" and
              report[n]["oof"]["roc_auc"]-report["v2"]["oof"]["roc_auc"]>=.0001 and
              report[n]["positive_folds"]>=4]
    selected=max(eligible,key=lambda n:report[n]["oof"]["roc_auc"]) if eligible else None
    guard=selected is not None and report[selected]["holdout"]["roc_auc"]>report["v2"]["holdout"]["roc_auc"]
    sub_meta=None
    if guard:
        target=ROOT/"outputs/submissions/final_submission_optimal_v3.csv"
        if target.exists(): raise FileExistsError(target)
        sub=pd.DataFrame({"id":test.id,"is_fraud":candidates[selected][2]})
        sample=pd.read_csv(ROOT/"datasets/raw/sample_submission.csv")
        if (list(sub.columns)!=list(sample.columns) or not np.array_equal(sub.id,sample.id)
                or not sub.id.is_unique or not np.isfinite(sub.is_fraud).all()
                or not sub.is_fraud.between(0,1).all()):
            raise ValueError("Submission contract failed")
        sub.to_csv(target,index=False)
        check=pd.read_csv(target)
        if not np.array_equal(check.id,sample.id) or not np.allclose(check.is_fraud,sub.is_fraud):
            raise ValueError("Submission readback failed")
        sub_meta={"path":str(target.relative_to(ROOT)),"rows":len(sub),
                  "sha256":hashlib.sha256(target.read_bytes()).hexdigest()}
    manifest={"selected":selected,"guard_passed":guard,"candidates":report,
              "models":{n:{"variant":model_config(n)[0],"depth":model_config(n)[1],
                           "algorithm":model_config(n)[2],"seed":model_config(n)[3]} for n in vectors},
              "training":rows,"training_seconds_sum":sum(r["seconds"] for r in rows),
              "wall_seconds":time.perf_counter()-started,
              "fold_seed":42,"folds":5,"inner_target_encoding_folds":5,
              "external_data_used":False,"submission":sub_meta,"kaggle_uploaded":False}
    (OUT/"final_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps({"selected":selected,"guard_passed":guard,"candidates":report,
                      "training_seconds_sum":manifest["training_seconds_sum"],"submission":sub_meta},indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("stage",choices=["residual","screen","analyze_screen","final"])
    args=parser.parse_args()
    if args.stage=="residual": residual()
    elif args.stage=="screen": screen()
    elif args.stage=="analyze_screen": analyze_screen()
    else: final()
