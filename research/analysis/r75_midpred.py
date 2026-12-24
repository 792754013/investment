"""短线优化：为 r76 生成 BTC/ETH 60～480 分钟滚动预测并存盘（季度重训，训练只用该季度之前的数据）。
变体 all：全部特征；noclk：去掉钟点、星期、资金费时钟；hist：去掉持仓量和多空比。用法：r75_midpred.py BTC|ETH"""
import sys
from datetime import UTC, datetime

import lightgbm as lgb
import numpy as np
import polars as pl

from lab import trials
from r51_ts import D, c_, panel
from r72_mid import Q, SEG

if __name__ == "__main__":
    coin = sys.argv[1]; d, F = panel(coin)
    d = d.filter((c_("ts") >= datetime(2022, 1, 3, tzinfo=UTC)) & (c_("ts") < datetime(2026, 5, 1, tzinfo=UTC)) & (c_("ts").dt.minute() % 5 == 0)).select("ts", "close", *F)
    t = d["ts"].dt.epoch("s").to_numpy(); sd = np.exp(d["v60"].to_numpy()); lc = np.log(d["close"].to_numpy()); o = {"ts": d["ts"], "close": d["close"], "sd": sd, "sd1d": np.exp(d["v1d"].to_numpy())}
    P = dict(objective="l2", learning_rate=.03, num_leaves=15, min_data_in_leaf=1500, feature_fraction=.3, bagging_fraction=.5, bagging_freq=1, lambda_l2=30, verbose=-1, max_bin=63, num_threads=6); M = {}
    CL = ["hr", "dow", "mi", "m2f"]; EX = ["oi1h", "oi1d", "ls", "ls1d", "tls", "tk"]
    for tag, G, hs in (("all", F, (60, 120, 240, 480)), ("noclk", [f for f in F if f not in CL], (60, 240)), ("hist", [f for f in F if f not in EX], (60, 240))):
        X = d.select(G).to_numpy().astype("f4")
        for h in hs:
            n = h // 5; y = np.r_[lc[n:] - lc[:-n], np.full(n, np.nan)]; z = np.clip(y / (sd * h**.5), -4, 4); p = np.full(len(t), np.nan); im = 0
            for a, b in zip(Q[:-1], Q[1:]):
                a, b = a.timestamp(), b.timestamp(); tr = (t < a - h * 60 - 3600) & np.isfinite(z); te = (t >= a) & (t < b); ds = lgb.Dataset(X[tr], z[tr], params=P).construct(); q = 0
                for s in (1, 2): m = lgb.train(P | {"seed": s}, ds, 150); q = q + m.predict(X[te]) / 2; im = im + m.feature_importance("gain")
                p[te] = q
            o[f"{tag}_{h}"] = p; w = np.isfinite(p) & np.isfinite(y); M[f"{tag}_{h}"] = round(float(np.corrcoef(p[w], (y / sd)[w])[0, 1]), 4)
            print(coin, tag, h, M[f"{tag}_{h}"], [G[i] for i in np.argsort(-im)[:8]], flush=True)
    pl.DataFrame(o).write_parquet(D / f"mid_{coin}.parquet", compression="zstd"); trials.record("r51_short", variant=f"midpred_{coin}", sample="in_sample", params={"wf": "季度"}, metrics=M)
