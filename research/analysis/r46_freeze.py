"""冻结 PV 的 2026 年模型（训练口径与 r45 完全相同），并核对与 r45 预测一致；估算封存段检验能力。"""
import hashlib
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm, rankdata

import r33_cn_xs as x
from lab import lake, trials
from lab.paths import REPO_ROOT, data_root

FE = [*x.SIG, "ON", "ID"]
A = pickle.load(open(x.OUT / "n12.pkl", "rb"))
Z = pickle.load(open(data_root() / "research/r45_main/z.pkl", "rb"))
days = pd.to_datetime(lake.scan("cn_stock_1d").filter(pl.col("volume") > 0, pl.col("close") > 0).select(pl.col("ts").dt.date().unique().sort()).collect()["ts"].to_numpy())
ts = sorted(A)
last = sum(days[t].year < 2026 for t in ts) - 1
X, Y = [], []
for t in ts[:last]:
    z = A[t]
    i = np.where(z["ok"] & np.isfinite(z["q"]) & np.isfinite(z["fw"]))[0]
    if len(i) > 10:
        X.append(np.column_stack([z[f][i] for f in FE]).astype(np.float32))
        Y.append(rankdata(z["fw"][i]) / len(i))
m = lgb.LGBMRegressor(n_estimators=300, learning_rate=.03, num_leaves=31, min_child_samples=500, subsample=.7, subsample_freq=1, colsample_bytree=.7,
                      n_jobs=6, verbose=-1, seed=0).fit(np.vstack(X), np.concatenate(Y))
f = REPO_ROOT / "configs/strategies/opp009_pv_2026.lgb.txt"
m.booster_.save_model(f)
b = lgb.Booster(model_file=str(f))
t = [t for t in sorted(Z) if days[t].year == 2026][0]
z = Z[t]
i = np.where(np.isfinite(z["ml"]))[0]
d = np.abs(b.predict(np.column_stack([z[k][i] for k in FE]).astype(np.float32)) - z["ml"][i]).max()
print("训练信号止于", days[ts[last - 1]].date(), "与 r45 最大差", d, "大小KB", f.stat().st_size // 1024)
h = hashlib.sha256(f.read_bytes()).hexdigest()
pw = {}
for n, t160 in (("PV−随机", 7.5), ("PV−中证1000", 3.94)):
    for k in (8, 20):
        e = t160 / 160**.5 * k**.5
        pw[f"{n}:{k}个月"] = {"期望t": round(e, 2), "p<0.05把握": round(float(norm.sf(1.645 - e)), 2), "差值为正的把握": round(float(norm.cdf(e)), 2)}
print(h, pw)
trials.record("r46_freeze", variant="power", sample="in_sample", params={"model_sha256": h}, metrics=pw, note="冻结模型；假设未来与历史一样好，偏乐观")
