"""短线优化：r76 主设置的重训稳健性。lag1h：持仓量、多空比整体晚 1 小时才可用；seed：换种子；min：只留持仓数据 + 波动 + 24 小时涨跌的 9 个特征；ridge：同样 9 个特征的岭回归。用法：r77_midrobust.py BTC|ETH"""
import sys
import warnings

import lightgbm as lgb
import numpy as np

from lab import trials
from r51_ts import c_, panel
from r72_mid import Q
from r76_midport import HH, U, fpay, fund, pnl, pos, segs, signal

EX = ["oi1h", "oi1d", "ls", "ls1d", "tls", "tk"]; S9 = EX + ["v1d", "ret1440", "ret240"]
if __name__ == "__main__":
    warnings.simplefilter("ignore"); coin = sys.argv[1]; d, F = panel(coin); d = d.with_columns([c_(k).shift(60).alias("L" + k) for k in EX])
    d = d.filter((c_("ts") >= U(2022, 1)) & (c_("ts") < U(2026, 5)) & (c_("ts").dt.minute() % 5 == 0)).with_columns(sd1d=c_("v1d").exp())[576:]
    t = d["ts"].dt.epoch("s").to_numpy(); sd = np.exp(d["v60"].to_numpy()); lc = np.log(d["close"].to_numpy()); i0 = np.flatnonzero(t >= Q[0].timestamp())[0]; e = d[i0:]; ft, fr = fund(coin); R = {}
    P = dict(objective="l2", learning_rate=.03, num_leaves=15, min_data_in_leaf=1500, feature_fraction=.3, bagging_fraction=.5, bagging_freq=1, lambda_l2=30, verbose=-1, max_bin=63, num_threads=4)
    for tag, G, sds in (("lag1h", [("L" + f if f in EX else f) for f in F], (1, 2)), ("seed", F, (11, 12)), ("min", S9, (1, 2)), ("ridge", S9, None)):
        X = d.select(G).to_numpy().astype("f4"); Z = {}
        for h in HH:
            n = h // 5; y = np.r_[lc[n:] - lc[:-n], np.full(n, np.nan)]; z = np.clip(y / (sd * h**.5), -4, 4); p = np.full(len(t), np.nan)
            for a, b in zip(Q[:-1], Q[1:]):
                a, b = a.timestamp(), b.timestamp(); tr = (t < a - h * 60 - 3600) & np.isfinite(z); te = (t >= a) & (t < b)
                if sds: ds = lgb.Dataset(X[tr], z[tr], params=P).construct(); p[te] = sum(lgb.train(P | {"seed": s}, ds, 150).predict(X[te]) for s in sds)
                else:
                    m, s = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0); N = lambda x: np.clip(np.nan_to_num((x - m) / s), -4, 4).astype("f8"); A = N(X[tr]); p[te] = N(X[te]) @ np.linalg.solve(A.T @ A + np.eye(A.shape[1]) * len(A) * .01, A.T @ z[tr])
            Z[f"k{h}"] = p[i0:]
        w = pos(e, signal(Z, list(Z)) if False else signal({k: __import__("polars").Series(v) for k, v in Z.items()}, list(Z))); u, x, tn = pnl(e, w); x = x - fpay(e, w, ft, fr); R[tag] = segs(u, x); print(coin, tag, "日换手", round(tn.mean(), 2), R[tag], flush=True)
    trials.record("r51_short", variant=f"midrobust_{coin}", sample="in_sample", params={"variants": list(R)}, metrics=R, note="一行汇总 4 组")
