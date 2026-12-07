"""Các thí nghiệm S6E11 trên phần train của giao thức validation."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data.loading import CATEGORICAL_FEATURES, FEATURE_COLUMNS, load_train, load_test
from src.data.splitting import load_split
from src.models.ml import build_model
from src.models.ml import make_tree_preprocessor
from src.data.loading import NUMERIC_FEATURES
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/deep_optimization/optimal_v1"
OUT.mkdir(parents=True, exist_ok=True)


def features(df: pd.DataFrame, engineered: bool) -> pd.DataFrame:
    x = df.loc[:, FEATURE_COLUMNS].copy()
    for c in CATEGORICAL_FEATURES:
        x[c] = x[c].astype("category")
    if engineered:
        cents = np.rint(x.amount_usd.to_numpy() * 100).astype(np.int32) % 100
        x["amount_cents"] = cents
        x["amount_round_00"] = (cents == 0).astype(np.int8)
        x["amount_ending_99"] = (cents == 99).astype(np.int8)
        x["amount_cents_last_digit"] = cents % 10
        x["amount_balance_ratio"] = x.amount_usd / (x.account_balance_usd + 1.0)
        x["velocity_risk"] = x.velocity_score * x.merchant_risk_score
        x["cvv_no_auth"] = x.cvv_retry_count * (x.auth_method.astype(str) == "none").astype(np.int8)
    return x


def config(name: str):
    settings = {
        "stump_raw": (1, False), "depth2_raw": (2, False),
        "stump_domain": (1, True), "depth2_domain": (2, True),
        "depth3_domain": (3, True),
    }
    depth, engineered = settings[name]
    params = dict(n_estimators=900 if depth == 1 else 650, learning_rate=0.03,
                  max_depth=depth, num_leaves=2**depth, min_child_samples=80,
                  reg_lambda=2.0, subsample=0.9, subsample_freq=1,
                  colsample_bytree=1.0, verbosity=-1, n_jobs=4,
                  random_state=42, objective="binary")
    return params, engineered


def metrics(y, p):
    return dict(roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)))


# Sàng lọc ứng viên bằng OOF ba fold trước khi fit rộng hơn.
def screen():
    split = load_split(load_train())
    y = split.y_train.to_numpy()
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))
    raw = features(split.X_train, False)
    domain = features(split.X_train, True)
    report = []
    for name in ("stump_raw", "depth2_raw", "stump_domain", "depth2_domain", "depth3_domain"):
        params, engineered = config(name)
        x = domain if engineered else raw
        oof = np.full(len(y), np.nan)
        started = time.perf_counter()
        fold_metrics = []
        for k, (tr, va) in enumerate(folds):
            model = lgb.LGBMClassifier(**params)
            model.fit(x.iloc[tr], y[tr], categorical_feature=list(CATEGORICAL_FEATURES))
            p = model.predict_proba(x.iloc[va])[:, 1]
            oof[va] = p
            fold_metrics.append(metrics(y[va], p))
            print(name, k, fold_metrics[-1], flush=True)
        path = OUT / f"screen_{name}_oof.npz"
        np.savez_compressed(path, id=split.train_ids.to_numpy(), y=y, pred=oof)
        result = dict(name=name, params=params, engineered=engineered,
                      cv=metrics(y, oof), folds=fold_metrics,
                      seconds=time.perf_counter()-started, artifact=str(path.relative_to(ROOT)))
        report.append(result)
        (OUT / "screen_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def analyze():
    split = load_split(load_train())
    y = split.y_train.to_numpy()
    cents = np.rint(split.X_train.amount_usd.to_numpy() * 100).astype(np.int32) % 100
    groups = {}
    for label, mask in {"00": cents == 0, "99": cents == 99,
                        "other": (cents != 0) & (cents != 99)}.items():
        groups[label] = {"rows": int(mask.sum()), "fraud_rate": float(y[mask].mean())}
    prior = np.load(ROOT / "experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz")
    if not np.array_equal(prior["train_ids"], split.train_ids.to_numpy()):
        raise ValueError("Existing OOF IDs differ")
    prior_score = prior["oof"] @ np.array([0.30, 0.30, 0.35, 0.05])
    blends = {"prior": metrics(y, prior_score)}
    for name in ("depth2_raw", "depth3_domain"):
        z = np.load(OUT / f"screen_{name}_oof.npz")
        if not np.array_equal(z["id"], split.train_ids.to_numpy()):
            raise ValueError("Screen OOF IDs differ")
        p = z["pred"]
        blends[name] = metrics(y, p)
        for w in (0.2, 0.4, 0.6):
            blends[f"prior_{1-w:.1f}_{name}_{w:.1f}"] = metrics(y, (1-w)*prior_score+w*p)
    result = {"cent_distribution": groups, "blends": blends}
    (OUT / "analysis_round1.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def round2():
    split = load_split(load_train())
    y = split.y_train.to_numpy()
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))
    x_raw = features(split.X_train, False)
    x_domain = features(split.X_train, True)
    x_domain = x_domain.drop(columns=["amount_cents", "amount_round_00", "amount_ending_99", "amount_cents_last_digit"])
    prior = np.load(ROOT / "experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz")
    prior_score = prior["oof"] @ np.array([0.30, 0.30, 0.35, 0.05])
    results = []
    for name, depth, x in (("depth3_raw", 3, x_raw), ("depth4_raw", 4, x_raw),
                            ("depth3_ratios", 3, x_domain), ("catboost_native", 4, x_raw)):
        params = dict(n_estimators=750, learning_rate=0.03, max_depth=depth,
                      num_leaves=2**depth, min_child_samples=80,
                      reg_lambda=2.0, verbosity=-1, n_jobs=4, random_state=42)
        oof = np.full(len(y), np.nan)
        started = time.perf_counter()
        fold_scores = []
        for k, (tr, va) in enumerate(folds):
            if name == "catboost_native":
                cat_x = x.copy()
                for col in CATEGORICAL_FEATURES:
                    cat_x[col] = cat_x[col].astype(str)
                model = CatBoostClassifier(iterations=700, depth=4, learning_rate=0.04,
                                           loss_function="Logloss", verbose=False,
                                           thread_count=4, random_seed=42)
                model.fit(cat_x.iloc[tr], y[tr], cat_features=list(CATEGORICAL_FEATURES))
                p = model.predict_proba(cat_x.iloc[va])[:, 1]
            else:
                model = lgb.LGBMClassifier(**params)
                model.fit(x.iloc[tr], y[tr], categorical_feature=list(CATEGORICAL_FEATURES))
                p = model.predict_proba(x.iloc[va])[:, 1]
            oof[va] = p
            fold_scores.append(metrics(y[va], p))
            print(name, k, fold_scores[-1], flush=True)
        path = OUT / f"round2_{name}_oof.npz"
        np.savez_compressed(path, id=split.train_ids.to_numpy(), y=y, pred=oof)
        result = dict(name=name, params=params if name != "catboost_native" else
                      dict(iterations=700, depth=4, learning_rate=0.04),
                      oof=metrics(y, oof), folds=fold_scores,
                      blend_20=metrics(y, 0.8*prior_score+0.2*oof),
                      blend_40=metrics(y, 0.6*prior_score+0.4*oof),
                      seconds=time.perf_counter()-started, artifact=str(path.relative_to(ROOT)))
        results.append(result)
        (OUT / "round2_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


# Lưu OOF, holdout và test riêng để đánh giá và tái sử dụng.
def final():
    split = load_split(load_train())
    test_df = load_test()
    y, yh = split.y_train.to_numpy(), split.y_validation.to_numpy()
    old = np.load(ROOT / "experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz")
    if not np.array_equal(old["train_ids"], split.train_ids.to_numpy()) or not np.array_equal(old["holdout_ids"], split.validation_ids.to_numpy()):
        raise ValueError("Baseline predictions not aligned")
    old_w = np.array([0.30, 0.30, 0.35, 0.05])
    old_o, old_h, old_t = (old[k] @ old_w for k in ("oof", "holdout", "test"))
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    x_raw = features(split.X_train, False)
    x_hold_raw = features(split.X_validation, False)
    x_test_raw = features(test_df, False)
    x_domain = features(split.X_train, True)
    x_hold_domain = features(split.X_validation, True)
    x_test_domain = features(test_df, True)
    output = {}
    training = []
    for name, depth, x, h, t in (("depth4_raw", 4, x_raw, x_hold_raw, x_test_raw),
                                  ("depth3_domain", 3, x_domain, x_hold_domain, x_test_domain)):
        params = dict(n_estimators=750 if depth == 4 else 650, learning_rate=0.03,
                      max_depth=depth, num_leaves=2**depth, min_child_samples=80,
                      reg_lambda=2.0, verbosity=-1, n_jobs=4, random_state=42,
                      objective="binary")
        oof = np.full(len(y), np.nan)
        hp, tp = [], []
        for k, (tr, va) in enumerate(folds):
            model_path = OUT / f"final_{name}_fold{k}.joblib"
            pred_path = OUT / f"final_{name}_fold{k}.npz"
            if pred_path.exists():
                z = np.load(pred_path)
                p, ph, pt = z["oof"], z["holdout"], z["test"]
                duration = float(z["seconds"])
            else:
                started = time.perf_counter()
                model = lgb.LGBMClassifier(**params)
                model.fit(x.iloc[tr], y[tr], categorical_feature=list(CATEGORICAL_FEATURES))
                p = model.predict_proba(x.iloc[va])[:, 1]
                ph = model.predict_proba(h)[:, 1]
                pt = model.predict_proba(t)[:, 1]
                duration = time.perf_counter() - started
                joblib.dump(model, model_path)
                np.savez_compressed(pred_path, oof=p, holdout=ph, test=pt, seconds=duration)
            oof[va] = p
            hp.append(ph)
            tp.append(pt)
            training.append(dict(name=name, fold=k, seconds=duration,
                                 oof=metrics(y[va], p), model=str(model_path.relative_to(ROOT)),
                                 predictions=str(pred_path.relative_to(ROOT))))
            print(name, k, training[-1]["oof"], flush=True)
        output[name] = (oof, np.mean(hp, axis=0), np.mean(tp, axis=0))
    d4, d3 = output["depth4_raw"], output["depth3_domain"]
    candidates = {
        "prior_cv_probability": (old_o, old_h, old_t),
        "prior_60_depth4_40": tuple(0.6*a+0.4*b for a,b in zip((old_o,old_h,old_t), d4)),
        "prior_60_depth4_20_domain_20": tuple(0.6*a+0.2*b+0.2*c for a,b,c in zip((old_o,old_h,old_t), d4,d3)),
        "prior_60_domain_40": tuple(0.6*a+0.4*c for a,c in zip((old_o,old_h,old_t), d3)),
    }
    report = {name: {"oof": metrics(y, p[0]), "holdout": metrics(yh,p[1])}
              for name,p in candidates.items()}
    selected = max(candidates, key=lambda n: report[n]["holdout"]["roc_auc"])
    baseline = {"optimized_rank_holdout_roc_auc": 0.9440095947038112,
                "probability_public_roc_auc": 0.94678, "rank_public_roc_auc": 0.94658}
    submission_path = ROOT / "outputs/submissions/final_submission_optimal_v1.csv"
    if submission_path.exists():
        raise FileExistsError(submission_path)
    sub = pd.DataFrame({"id": test_df.id, "is_fraud": candidates[selected][2]})
    sample = pd.read_csv(ROOT / "datasets/raw/sample_submission.csv")
    if (list(sub.columns) != list(sample.columns) or not np.array_equal(sub.id,sample.id)
            or not sub.id.is_unique or not sub.is_fraud.between(0,1).all()
            or not np.isfinite(sub.is_fraud).all()):
        raise ValueError("Invalid submission")
    sub.to_csv(submission_path, index=False)
    readback = pd.read_csv(submission_path)
    if not np.array_equal(readback.id, sample.id) or not np.allclose(readback.is_fraud,sub.is_fraud):
        raise ValueError("Submission readback differs")
    manifest = {"selection": selected, "candidates": report, "baseline": baseline,
                "model_metrics": {n: {"oof":metrics(y,p[0]), "holdout":metrics(yh,p[1])} for n,p in output.items()},
                "training": training, "train_seconds_sum": sum(r["seconds"] for r in training),
                "split_id": "stratified-holdout-v1-seed42-val20-34abc885ee94",
                "folds": 5, "seed": 42, "external_data_used": False,
                "submission": {"path": str(submission_path.relative_to(ROOT)), "rows": len(sub),
                               "sha256": hashlib.sha256(submission_path.read_bytes()).hexdigest()},
                "kaggle_uploaded": False}
    (OUT / "final_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2),flush=True)


def round3():
    split = load_split(load_train())
    y = split.y_train.to_numpy()
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))
    prior = np.load(ROOT / "experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz")
    prior_score = prior["oof"] @ np.array([0.30, 0.30, 0.35, 0.05])
    results = []
    for name, depth, eng in (("xgb_shallow_raw", 3, False),
                             ("xgb_shallow_engineered", 3, True),
                             ("xgb_depth4_raw", 4, False)):
        params = dict(n_estimators=1300, max_depth=depth, learning_rate=0.044,
                      subsample=0.85, colsample_bytree=0.85,
                      scale_pos_weight=2.3, eval_metric="auc", n_jobs=4,
                      random_state=42, tree_method="hist")
        oof = np.full(len(y), np.nan)
        started = time.perf_counter()
        fold_metrics = []
        for k, (tr, va) in enumerate(folds):
            model = build_model("xgboost", params=params, handle_imbalance=False,
                                use_feature_engineering=eng, random_seed=42)
            model.fit(split.X_train.iloc[tr], y[tr])
            p = model.predict_fraud_probability(split.X_train.iloc[va])
            oof[va] = p
            fold_metrics.append(metrics(y[va], p))
            print(name, k, fold_metrics[-1], flush=True)
        path = OUT / f"round3_{name}_oof.npz"
        np.savez_compressed(path, id=split.train_ids.to_numpy(), y=y, pred=oof)
        results.append(dict(name=name, params=params, feature_engineering=eng,
                            oof=metrics(y,oof), folds=fold_metrics,
                            blend_20=metrics(y,0.8*prior_score+0.2*oof),
                            blend_40=metrics(y,0.6*prior_score+0.4*oof),
                            seconds=time.perf_counter()-started,
                            artifact=str(path.relative_to(ROOT))))
        (OUT / "round3_results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2),flush=True)


def final_round3():
    split = load_split(load_train())
    test_df = load_test()
    y, yh = split.y_train.to_numpy(), split.y_validation.to_numpy()
    old = np.load(ROOT / "experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz")
    if not np.array_equal(old["train_ids"], split.train_ids.to_numpy()):
        raise ValueError("Baseline alignment failed")
    prior = tuple(old[k] @ np.array([0.30,0.30,0.35,0.05]) for k in ("oof","holdout","test"))
    folds = list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
    params = dict(n_estimators=1300,max_depth=3,learning_rate=0.044,subsample=0.85,
                  colsample_bytree=0.85,scale_pos_weight=2.3,eval_metric="auc",
                  n_jobs=4,random_state=42,tree_method="hist")
    oof = np.full(len(y),np.nan)
    hp,tp,training=[],[],[]
    for k,(tr,va) in enumerate(folds):
        model_path = OUT / f"final_xgb_shallow_fold{k}.joblib"
        pred_path = OUT / f"final_xgb_shallow_fold{k}.npz"
        if pred_path.exists():
            z=np.load(pred_path)
            p,ph,pt=z["oof"],z["holdout"],z["test"]
            duration=float(z["seconds"])
        else:
            started=time.perf_counter()
            model=build_model("xgboost",params=params,handle_imbalance=False,
                              use_feature_engineering=False,random_seed=42)
            model.fit(split.X_train.iloc[tr],y[tr])
            p=model.predict_fraud_probability(split.X_train.iloc[va])
            ph=model.predict_fraud_probability(split.X_validation)
            pt=model.predict_fraud_probability(test_df.loc[:,FEATURE_COLUMNS])
            duration=time.perf_counter()-started
            joblib.dump(model,model_path)
            np.savez_compressed(pred_path,oof=p,holdout=ph,test=pt,seconds=duration)
        oof[va]=p; hp.append(ph); tp.append(pt)
        training.append(dict(fold=k,seconds=duration,oof=metrics(y[va],p),
                             model=str(model_path.relative_to(ROOT)),
                             predictions=str(pred_path.relative_to(ROOT))))
        print("xgb_shallow",k,training[-1]["oof"],flush=True)
    xgb=(oof,np.mean(hp,axis=0),np.mean(tp,axis=0))
    d4_parts=[]
    for k in range(5):
        z=np.load(OUT/f"final_depth4_raw_fold{k}.npz")
        d4_parts.append(z)
    d4_oof=np.full(len(y),np.nan)
    for k,(_,va) in enumerate(folds): d4_oof[va]=d4_parts[k]["oof"]
    d4=(d4_oof,np.mean([z["holdout"] for z in d4_parts],axis=0),
        np.mean([z["test"] for z in d4_parts],axis=0))
    candidates={
        "xgb_shallow":xgb,
        "prior_60_xgb_40":tuple(.6*a+.4*b for a,b in zip(prior,xgb)),
        "prior_40_xgb_40_depth4_20":tuple(.4*a+.4*b+.2*c for a,b,c in zip(prior,xgb,d4)),
        "prior_20_xgb_60_depth4_20":tuple(.2*a+.6*b+.2*c for a,b,c in zip(prior,xgb,d4)),
    }
    report={n:{"oof":metrics(y,p[0]),"holdout":metrics(yh,p[1])} for n,p in candidates.items()}
    selected=max(candidates,key=lambda n:report[n]["holdout"]["roc_auc"])
    selected_auc=report[selected]["holdout"]["roc_auc"]
    previous=json.loads((OUT/"final_manifest.json").read_text(encoding="utf-8"))
    previous_auc=previous["candidates"][previous["selection"]]["holdout"]["roc_auc"]
    submission_path=None
    if selected_auc>previous_auc:
        submission_path=ROOT/"outputs/submissions/final_submission_optimal_v1_round3.csv"
        if submission_path.exists(): raise FileExistsError(submission_path)
        sub=pd.DataFrame({"id":test_df.id,"is_fraud":candidates[selected][2]})
        sample=pd.read_csv(ROOT/"datasets/raw/sample_submission.csv")
        if not np.array_equal(sub.id,sample.id) or not sub.id.is_unique or not sub.is_fraud.between(0,1).all():
            raise ValueError("Invalid submission")
        sub.to_csv(submission_path,index=False)
        if not np.array_equal(pd.read_csv(submission_path).id,sample.id):
            raise ValueError("Submission readback failed")
    result=dict(selected=selected,candidates=report,training=training,
                train_seconds_sum=sum(row["seconds"] for row in training),
                previous_selected_holdout=previous_auc,
                submission=None if submission_path is None else
                {"path":str(submission_path.relative_to(ROOT)),
                 "sha256":hashlib.sha256(submission_path.read_bytes()).hexdigest(),
                 "rows":len(test_df)},
                external_data_used=False,kaggle_uploaded=False)
    (OUT/"round3_final_manifest.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


def round4():
    split=load_split(load_train())
    y=split.y_train.to_numpy()
    folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=2026).split(np.zeros(len(y)),y))
    prior=np.load(ROOT/"experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz")
    prior_score=prior["oof"]@np.array([.30,.30,.35,.05])
    shallow=np.load(OUT/"round3_xgb_shallow_raw_oof.npz")["pred"]
    results=[]
    for name,depth,pos_weight in (("xgb_depth2_weight23",2,2.3),
                                   ("xgb_depth3_weight1",3,1.0)):
        params=dict(n_estimators=1300,max_depth=depth,learning_rate=.044,
                    subsample=.85,colsample_bytree=.85,scale_pos_weight=pos_weight,
                    eval_metric="auc",n_jobs=4,random_state=42,tree_method="hist")
        oof=np.full(len(y),np.nan)
        started=time.perf_counter()
        fold_scores=[]
        for k,(tr,va) in enumerate(folds):
            model=build_model("xgboost",params=params,handle_imbalance=False,
                              use_feature_engineering=False,random_seed=42)
            model.fit(split.X_train.iloc[tr],y[tr])
            p=model.predict_fraud_probability(split.X_train.iloc[va])
            oof[va]=p
            fold_scores.append(metrics(y[va],p))
            print(name,k,fold_scores[-1],flush=True)
        path=OUT/f"round4_{name}_oof.npz"
        np.savez_compressed(path,id=split.train_ids.to_numpy(),y=y,pred=oof)
        results.append(dict(name=name,params=params,oof=metrics(y,oof),folds=fold_scores,
                            blended=metrics(y,.2*prior_score+.6*shallow+.2*oof),
                            seconds=time.perf_counter()-started,
                            artifact=str(path.relative_to(ROOT))))
        (OUT/"round4_results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2),flush=True)


def digit_keys(x,columns=("amount_usd","velocity_score","merchant_risk_score")):
    keys={}
    for col in columns:
        v=np.abs(x[col].to_numpy(dtype=float))
        scaled=np.rint(v*100).astype(np.int64)
        keys[f"{col}_cent"]=pd.Series(scaled%100,index=x.index).astype(str)
        keys[f"{col}_leading2"]=pd.Series(scaled,index=x.index).astype(str).str.lstrip("0").str[:2].replace("", "0")
        keys[f"{col}_last2"]=pd.Series(scaled%100,index=x.index).astype(str)
    return keys


# Inner folds ngăn hàng train nhìn chính nhãn của mình khi target encoding.
def digit_target_features(x_train,y_train,x_val,return_maps=False,columns=("amount_usd","velocity_score","merchant_risk_score")):
    train_keys=digit_keys(x_train,columns)
    val_keys=digit_keys(x_val,columns)
    a=x_train.copy(); b=x_val.copy()
    # Inner CV loại nhãn của hàng được mã hóa khỏi target mean.
    inner=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(y_train)),y_train))
    prior=float(np.mean(y_train))
    maps={}
    for name,key in train_keys.items():
        encoded=np.full(len(y_train),np.nan)
        key=key.reset_index(drop=True)
        for tr,va in inner:
            frame=pd.DataFrame({"key":key.iloc[tr].to_numpy(),"y":y_train[tr]})
            stat=frame.groupby("key").y.agg(["sum","count"])
            fold_prior=float(np.mean(y_train[tr]))
            mapping=(stat["sum"]+30*fold_prior)/(stat["count"]+30)
            encoded[va]=key.iloc[va].map(mapping).fillna(fold_prior).to_numpy()
        stat=pd.DataFrame({"key":key.to_numpy(),"y":y_train}).groupby("key").y.agg(["sum","count"])
        mapping=(stat["sum"]+30*prior)/(stat["count"]+30)
        maps[name]=mapping.to_dict()
        a[f"digit_te_{name}"]=encoded
        b[f"digit_te_{name}"]=val_keys[name].map(mapping).fillna(prior).to_numpy()
    return (a,b,maps) if return_maps else (a,b)


def round5():
    split=load_split(load_train())
    y=split.y_train.to_numpy()
    folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=2026).split(np.zeros(len(y)),y))
    baseline=np.load(OUT/"round3_xgb_shallow_raw_oof.npz")["pred"]
    oof=np.full(len(y),np.nan)
    fold_scores=[]; started=time.perf_counter()
    params=dict(n_estimators=1300,max_depth=3,learning_rate=.044,
                subsample=.85,colsample_bytree=.85,scale_pos_weight=2.3,
                eval_metric="auc",n_jobs=4,random_state=42,tree_method="hist")
    for k,(tr,va) in enumerate(folds):
        a,b=digit_target_features(split.X_train.iloc[tr],y[tr],split.X_train.iloc[va])
        extra=[c for c in a.columns if c.startswith("digit_te_")]
        pre=make_tree_preprocessor(numeric_features=[*NUMERIC_FEATURES,*extra])
        train_arr=pre.fit_transform(a); val_arr=pre.transform(b)
        model=XGBClassifier(**params)
        model.fit(train_arr,y[tr])
        p=model.predict_proba(val_arr)[:,1]
        oof[va]=p
        fold_scores.append(metrics(y[va],p))
        print("digit_te",k,fold_scores[-1],flush=True)
    path=OUT/"round5_digit_te_oof.npz"
    np.savez_compressed(path,id=split.train_ids.to_numpy(),y=y,pred=oof)
    result=dict(name="digit_target_encoding",params=params,
                encoding="nine numeric digit keys, 5-fold inner OOF, smoothing 30",
                oof=metrics(y,oof),folds=fold_scores,
                blend_50=metrics(y,.5*baseline+.5*oof),
                seconds=time.perf_counter()-started,artifact=str(path.relative_to(ROOT)))
    (OUT/"round5_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


def final_round5():
    split=load_split(load_train()); test_df=load_test()
    y=split.y_train.to_numpy(); yh=split.y_validation.to_numpy()
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
    old=np.load(ROOT/"experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz")
    prior=tuple(old[k]@np.array([.30,.30,.35,.05]) for k in ("oof","holdout","test"))
    def collect(name):
        zs=[np.load(OUT/f"final_{name}_fold{k}.npz") for k in range(5)]
        o=np.full(len(y),np.nan)
        for k,(_,va) in enumerate(folds): o[va]=zs[k]["oof"]
        return (o,np.mean([z["holdout"] for z in zs],axis=0),
                np.mean([z["test"] for z in zs],axis=0))
    shallow=collect("xgb_shallow"); d4=collect("depth4_raw")
    both=pd.concat([split.X_validation,test_df.loc[:,FEATURE_COLUMNS]],ignore_index=True)
    nh=len(split.X_validation)
    params=dict(n_estimators=1300,max_depth=3,learning_rate=.044,
                subsample=.85,colsample_bytree=.85,scale_pos_weight=2.3,
                eval_metric="auc",n_jobs=4,random_state=42,tree_method="hist")
    oof=np.full(len(y),np.nan); hp=[]; tp=[]; training=[]
    for k,(tr,va) in enumerate(folds):
        pred_path=OUT/f"final_digit_te_fold{k}.npz"
        model_path=OUT/f"final_digit_te_fold{k}.joblib"
        if pred_path.exists():
            z=np.load(pred_path)
            p,ph,pt=z["oof"],z["holdout"],z["test"]
            duration=float(z["seconds"])
        else:
            started=time.perf_counter()
            a,b,maps=digit_target_features(split.X_train.iloc[tr],y[tr],
                                           pd.concat([split.X_train.iloc[va],both],ignore_index=True),
                                           return_maps=True)
            extra=[c for c in a.columns if c.startswith("digit_te_")]
            pre=make_tree_preprocessor(numeric_features=[*NUMERIC_FEATURES,*extra])
            train_arr=pre.fit_transform(a)
            eval_arr=pre.transform(b)
            model=XGBClassifier(**params)
            model.fit(train_arr,y[tr])
            pred=model.predict_proba(eval_arr)[:,1]
            p=pred[:len(va)]; ph=pred[len(va):len(va)+nh]; pt=pred[len(va)+nh:]
            duration=time.perf_counter()-started
            joblib.dump({"model":model,"preprocessor":pre,"digit_maps":maps,
                         "prior":float(np.mean(y[tr])),"feature_order":list(a.columns)},model_path)
            np.savez_compressed(pred_path,oof=p,holdout=ph,test=pt,seconds=duration)
        oof[va]=p; hp.append(ph); tp.append(pt)
        training.append(dict(fold=k,seconds=duration,oof=metrics(y[va],p),
                             model=str(model_path.relative_to(ROOT)),
                             predictions=str(pred_path.relative_to(ROOT))))
        print("digit_te_final",k,training[-1]["oof"],flush=True)
    digit=(oof,np.mean(hp,axis=0),np.mean(tp,axis=0))
    candidates={
        "digit_solo":digit,
        "digit_50_shallow_50":tuple(.5*a+.5*b for a,b in zip(digit,shallow)),
        "digit_50_shallow_30_prior_20":tuple(.5*a+.3*b+.2*c for a,b,c in zip(digit,shallow,prior)),
        "digit_40_shallow_40_depth4_20":tuple(.4*a+.4*b+.2*c for a,b,c in zip(digit,shallow,d4)),
        "digit_40_shallow_40_depth4_10_prior_10":tuple(.4*a+.4*b+.1*c+.1*d for a,b,c,d in zip(digit,shallow,d4,prior)),
    }
    report={n:{"oof":metrics(y,p[0]),"holdout":metrics(yh,p[1])} for n,p in candidates.items()}
    selected=max(candidates,key=lambda n:report[n]["oof"]["roc_auc"])
    previous=json.loads((OUT/"round3_final_manifest.json").read_text(encoding="utf-8"))
    previous_auc=previous["candidates"][previous["selected"]]["holdout"]["roc_auc"]
    selected_auc=report[selected]["holdout"]["roc_auc"]
    submission_path=None
    if selected_auc>previous_auc:
        submission_path=ROOT/"outputs/submissions/final_submission_optimal_v1_round5.csv"
        if submission_path.exists(): raise FileExistsError(submission_path)
        sub=pd.DataFrame({"id":test_df.id,"is_fraud":candidates[selected][2]})
        sample=pd.read_csv(ROOT/"datasets/raw/sample_submission.csv")
        if not np.array_equal(sub.id,sample.id) or not sub.id.is_unique or not sub.is_fraud.between(0,1).all():
            raise ValueError("Invalid submission")
        sub.to_csv(submission_path,index=False)
    result=dict(selected_by_oof=selected,candidates=report,training=training,
                train_seconds_sum=sum(r["seconds"] for r in training),
                previous_best_holdout=previous_auc,
                submission=None if submission_path is None else
                {"path":str(submission_path.relative_to(ROOT)),"rows":len(test_df),
                 "sha256":hashlib.sha256(submission_path.read_bytes()).hexdigest()},
                external_data_used=False,kaggle_uploaded=False)
    (OUT/"round5_final_manifest.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


def round6():
    split=load_split(load_train())
    y=split.y_train.to_numpy()
    folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=2026).split(np.zeros(len(y)),y))
    columns=("amount_usd","hours_since_last_txn","distance_from_home_km",
             "account_balance_usd","velocity_score","merchant_risk_score")
    params=dict(n_estimators=1300,max_depth=3,learning_rate=.044,
                subsample=.85,colsample_bytree=.85,scale_pos_weight=2.3,
                eval_metric="auc",n_jobs=4,random_state=42,tree_method="hist")
    oof=np.full(len(y),np.nan); scores=[]; started=time.perf_counter()
    for k,(tr,va) in enumerate(folds):
        a,b=digit_target_features(split.X_train.iloc[tr],y[tr],split.X_train.iloc[va],columns=columns)
        extra=[c for c in a.columns if c.startswith("digit_te_")]
        pre=make_tree_preprocessor(numeric_features=[*NUMERIC_FEATURES,*extra])
        model=XGBClassifier(**params)
        model.fit(pre.fit_transform(a),y[tr])
        p=model.predict_proba(pre.transform(b))[:,1]
        oof[va]=p
        scores.append(metrics(y[va],p))
        print("digit_te_six_columns",k,scores[-1],flush=True)
    prior=np.load(OUT/"round5_digit_te_oof.npz")["pred"]
    path=OUT/"round6_digit_te_six_columns_oof.npz"
    np.savez_compressed(path,id=split.train_ids.to_numpy(),y=y,pred=oof)
    result=dict(name="digit_te_six_columns",columns=columns,params=params,
                oof=metrics(y,oof),folds=scores,
                blend_50=metrics(y,.5*prior+.5*oof),seconds=time.perf_counter()-started,
                artifact=str(path.relative_to(ROOT)))
    (OUT/"round6_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


# Ghép digit encoding với prior rồi kiểm tra trên holdout.
def final_round6():
    split=load_split(load_train()); test_df=load_test()
    y=split.y_train.to_numpy(); yh=split.y_validation.to_numpy()
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
    old=np.load(ROOT/"experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz")
    prior=tuple(old[k]@np.array([.30,.30,.35,.05]) for k in ("oof","holdout","test"))
    def collect(name):
        zs=[np.load(OUT/f"final_{name}_fold{k}.npz") for k in range(5)]
        o=np.full(len(y),np.nan)
        for k,(_,va) in enumerate(folds): o[va]=zs[k]["oof"]
        return (o,np.mean([z["holdout"] for z in zs],axis=0),
                np.mean([z["test"] for z in zs],axis=0))
    digit3=collect("digit_te"); shallow=collect("xgb_shallow")
    columns=("amount_usd","hours_since_last_txn","distance_from_home_km",
             "account_balance_usd","velocity_score","merchant_risk_score")
    params=dict(n_estimators=1300,max_depth=3,learning_rate=.044,
                subsample=.85,colsample_bytree=.85,scale_pos_weight=2.3,
                eval_metric="auc",n_jobs=4,random_state=42,tree_method="hist")
    both=pd.concat([split.X_validation,test_df.loc[:,FEATURE_COLUMNS]],ignore_index=True)
    nh=len(split.X_validation)
    oof=np.full(len(y),np.nan); hp=[]; tp=[]; training=[]
    for k,(tr,va) in enumerate(folds):
        pred_path=OUT/f"final_digit6_fold{k}.npz"
        model_path=OUT/f"final_digit6_fold{k}.joblib"
        if pred_path.exists():
            z=np.load(pred_path)
            p,ph,pt=z["oof"],z["holdout"],z["test"]
            duration=float(z["seconds"])
        else:
            started=time.perf_counter()
            a,b,maps=digit_target_features(split.X_train.iloc[tr],y[tr],
                                           pd.concat([split.X_train.iloc[va],both],ignore_index=True),
                                           return_maps=True,columns=columns)
            extra=[c for c in a.columns if c.startswith("digit_te_")]
            pre=make_tree_preprocessor(numeric_features=[*NUMERIC_FEATURES,*extra])
            arr=pre.fit_transform(a); eval_arr=pre.transform(b)
            model=XGBClassifier(**params); model.fit(arr,y[tr])
            pred=model.predict_proba(eval_arr)[:,1]
            p=pred[:len(va)]; ph=pred[len(va):len(va)+nh]; pt=pred[len(va)+nh:]
            duration=time.perf_counter()-started
            joblib.dump({"model":model,"preprocessor":pre,"digit_maps":maps,
                         "prior":float(np.mean(y[tr])),"feature_order":list(a.columns)},model_path)
            np.savez_compressed(pred_path,oof=p,holdout=ph,test=pt,seconds=duration)
        oof[va]=p; hp.append(ph); tp.append(pt)
        training.append(dict(fold=k,seconds=duration,oof=metrics(y[va],p),
                             model=str(model_path.relative_to(ROOT)),
                             predictions=str(pred_path.relative_to(ROOT))))
        print("digit6_final",k,training[-1]["oof"],flush=True)
    digit6=(oof,np.mean(hp,axis=0),np.mean(tp,axis=0))
    candidates={
        "digit6_solo":digit6,
        "digit6_50_digit3_50":tuple(.5*a+.5*b for a,b in zip(digit6,digit3)),
        "digit6_40_digit3_30_shallow_20_prior_10":tuple(.4*a+.3*b+.2*c+.1*d for a,b,c,d in zip(digit6,digit3,shallow,prior)),
        "digit6_50_digit3_30_prior_20":tuple(.5*a+.3*b+.2*c for a,b,c in zip(digit6,digit3,prior)),
        "digit6_40_digit3_40_prior_20":tuple(.4*a+.4*b+.2*c for a,b,c in zip(digit6,digit3,prior)),
    }
    report={n:{"oof":metrics(y,p[0]),"holdout":metrics(yh,p[1])} for n,p in candidates.items()}
    selected=max(candidates,key=lambda n:report[n]["oof"]["roc_auc"])
    previous=json.loads((OUT/"round5_final_manifest.json").read_text(encoding="utf-8"))
    previous_auc=previous["candidates"][previous["selected_by_oof"]]["holdout"]["roc_auc"]
    selected_auc=report[selected]["holdout"]["roc_auc"]
    submission_path=None
    if selected_auc>previous_auc:
        submission_path=ROOT/"outputs/submissions/final_submission_optimal_v1_round6.csv"
        if submission_path.exists(): raise FileExistsError(submission_path)
        sub=pd.DataFrame({"id":test_df.id,"is_fraud":candidates[selected][2]})
        sample=pd.read_csv(ROOT/"datasets/raw/sample_submission.csv")
        if not np.array_equal(sub.id,sample.id) or not sub.id.is_unique or not sub.is_fraud.between(0,1).all():
            raise ValueError("Invalid submission")
        sub.to_csv(submission_path,index=False)
    result=dict(selected_by_oof=selected,candidates=report,training=training,
                train_seconds_sum=sum(r["seconds"] for r in training),
                previous_best_holdout=previous_auc,
                submission=None if submission_path is None else
                {"path":str(submission_path.relative_to(ROOT)),"rows":len(test_df),
                 "sha256":hashlib.sha256(submission_path.read_bytes()).hexdigest()},
                external_data_used=False,kaggle_uploaded=False)
    (OUT/"round6_final_manifest.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["screen", "analyze", "round2", "final", "round3", "final_round3", "round4", "round5", "final_round5", "round6", "final_round6"])
    args = parser.parse_args()
    if args.stage == "screen": screen()
    if args.stage == "analyze": analyze()
    if args.stage == "round2": round2()
    if args.stage == "final": final()
    if args.stage == "round3": round3()
    if args.stage == "final_round3": final_round3()
    if args.stage == "round4": round4()
    if args.stage == "round5": round5()
    if args.stage == "final_round5": final_round5()
    if args.stage == "round6": round6()
    if args.stage == "final_round6": final_round6()
