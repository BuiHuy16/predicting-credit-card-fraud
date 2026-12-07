"""Vòng 21: phân tích phần dư OOF theo các nhóm tín hiệu nghiệp vụ."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loading import load_train
from src.data.splitting import load_split

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "deep_optimization" / "optimal_v5"


# Xem phần dư để tìm nhóm giao dịch còn sai có hệ thống.
def main():
    split = load_split(load_train())
    x = split.X_train.reset_index(drop=True)
    y = split.y_train.to_numpy()
    with np.load(OUT / "round19_stack_predictions.npz") as f:
        if not np.array_equal(f["train_ids"], split.train_ids.to_numpy()):
            raise ValueError("OOF ID alignment failed")
        p = f["oof"].copy()
    amount = x["amount_usd"].to_numpy()
    balance = x["account_balance_usd"].to_numpy()
    velocity = x["velocity_score"].to_numpy()
    risk = x["merchant_risk_score"].to_numpy()
    groups = {
        "amount_to_balance_decile": pd.qcut(amount/(balance+1), 10, duplicates="drop"),
        "velocity_times_risk_decile": pd.qcut(velocity*risk, 10, duplicates="drop"),
        "risk_decile": pd.qcut(risk, 10, duplicates="drop"),
        "velocity_decile": pd.qcut(velocity, 10, duplicates="drop"),
        "amount_cents": ((np.rint(amount*100).astype(np.int64)) % 100),
        "cvv_retry_x_auth": x["cvv_retry_count"].clip(upper=3).astype(str) + "|" + x["auth_method"].astype(str),
        "is_new_merchant_x_auth": x["is_new_merchant"].astype(str) + "|" + x["auth_method"].astype(str),
        "channel_x_device": x["channel"].astype(str) + "|" + x["device_type"].astype(str),
    }
    rows = []
    for name, key in groups.items():
        frame = pd.DataFrame({"group": np.asarray(key, dtype=str), "y": y, "p": p})
        agg = frame.groupby("group").agg(n=("y", "size"), positives=("y", "sum"),
                                           predicted=("p", "sum"), expected_var=("p", lambda v:float(np.sum(v*(1-v)))))
        agg["residual"] = agg["positives"] - agg["predicted"]
        agg["z"] = agg["residual"] / np.sqrt(agg["expected_var"].clip(lower=1))
        agg["group"] = agg.index.astype(str)
        for row in agg.loc[agg["n"] >= 1000].sort_values("z", key=abs, ascending=False).head(12).to_dict("records"):
            rows.append({"feature": name, **{k:(int(v) if k in ("n","positives") else float(v) if k != "group" else v)
                                            for k,v in row.items()}})
    result = {"round":21, "basis":"cross-fitted Round19 OOF probability residuals",
              "multiple_testing_note":"exploratory; group z values are not a candidate-selection test",
              "groups": rows}
    (OUT / "round21_residual_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
