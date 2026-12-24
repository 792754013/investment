"""短线优化：BTC/ETH 15～240 分钟持有，按季度滚动重训（2023Q1～2026-04，不含封存段）。
信号折成连续仓位（预测 / 波动，截断到 ±1，每 15 分钟更新并平滑），报告不同单边成本下的结果。用法：r72_mid.py BTC|ETH"""
import sys
from datetime import UTC, datetime

import lightgbm as lgb
import numpy as np
import polars as pl

from lab import trials
from r51_ts import c_, panel

U = lambda y, m: datetime(y, m, 1, tzinfo=UTC)
Q = [U(y, m) for y in (2023, 2024, 2025) for m in (1, 4, 7, 10)] + [U(2026, 1), U(2026, 5)]
SEG = {"2023": (U(2023, 1), U(2024, 1)), "2024": (U(2024, 1), U(2025, 1)), "2025": (U(2025, 1), U(2026, 1)), "2026C": (U(2026, 1), U(2026, 5)), "全部": (U(2023, 1), U(2026, 5))}


def st(x): return round(x.mean() * 36500, 1), round(x.mean() / x.std() * 365**.5, 2)


if __name__ == "__main__":
    coin = sys.argv[1]; d, F = panel(coin); print(d["ts"][0], d["ts"][-1], len(F), flush=True)
    d = d.filter((c_("ts") >= datetime(2022, 1, 3, tzinfo=UTC)) & (c_("ts") < U(2026, 5)) & (c_("ts").dt.minute() % 5 == 0)).select("ts", "close", *[f for f in F if f != "close"], "y15", "y60", "y240")
    t = d["ts"].dt.epoch("s").to_numpy(); X = d.select(F).to_numpy().astype("f4"); sd = np.exp(d["v60"].to_numpy()); s1 = np.exp(d["v1d"].to_numpy()); lc = np.log(d["close"].to_numpy())
    P = dict(objective="l2", learning_rate=.03, num_leaves=15, min_data_in_leaf=1500, feature_fraction=.3, bagging_fraction=.5, bagging_freq=1, lambda_l2=30, verbose=-1, max_bin=63, num_threads=5)
    Z = {}
    for h in (15, 60, 240):
        y = d[f"y{h}"].to_numpy(); z = np.clip(y / (sd * h**.5), -4, 4); p = np.full(len(t), np.nan)
        for a, b in zip(Q[:-1], Q[1:]):
            a, b = a.timestamp(), b.timestamp(); tr = (t < a - h * 60 - 3600) & np.isfinite(z); te = (t >= a) & (t < b); ds = lgb.Dataset(X[tr], z[tr], params=P).construct()
            p[te] = sum(lgb.train(P | {"seed": s}, ds, 150).predict(X[te]) / 2 for s in (1, 2))
        Z[h] = p; o = {}
        for k, (a, b) in SEG.items():
            w = (t >= a.timestamp()) & (t < b.timestamp()) & np.isfinite(y); q = p[w] * sd[w]; g = np.abs(q) >= np.quantile(np.abs(q), .95); o[k] = (round(float(np.corrcoef(p[w], y[w] / sd[w])[0, 1]), 4), round(float((np.sign(q[g]) * y[w][g]).mean() * 1e4), 2))
        print(coin, h, "分钟 (IC, 前5%毛利bp)", o, flush=True); trials.record("r51_short", variant=f"mid_{coin}_{h}m", sample="in_sample", params={"wf": "季度"}, metrics=o)
    ok = np.isfinite(Z[60]); i0 = np.flatnonzero(ok)[0]; sl = slice(i0, None); r = np.diff(lc[sl], append=lc[-1]); day = t[sl] // 86400; ud, ix = np.unique(day, return_inverse=True); res = {}
    for nm, hs in (("15", (15,)), ("60", (60,)), ("240", (240,)), ("全", (15, 60, 240))):
        z = sum(Z[h][sl] / np.nanstd(Z[h][sl][:20000]) for h in hs) / len(hs); z = np.nan_to_num(z)
        for hl in (3, 12, 48):
            a = 1 - .5 ** (1 / hl); w = np.zeros(len(z)); x = 0.; lev = np.clip(.0004 / s1[sl], .2, 2)
            for i in range(len(z)):
                if i % 3 == 0:
                    g = np.clip(z[i] / 2, -1, 1) * lev[i]; q = x + a * (g - x) if hl else g
                    if abs(q - x) > .02: x = q
                w[i] = x
            tn = np.abs(np.diff(w, prepend=0)); G = np.bincount(ix, w * r); T = np.bincount(ix, tn); e = {}
            for c in (0, 1, 2, 5): e[c] = {k: st((G - T * c * 1e-4)[(ud >= u.timestamp() // 86400) & (ud < v.timestamp() // 86400)]) for k, (u, v) in SEG.items()}
            res[f"{nm}_hl{hl}"] = {"turn": round(float(T.mean()), 1), "be_bp": round(float(G.sum() / T.sum() * 1e4), 2), **{f"c{c}": e[c] for c in (1, 2)}}; print(coin, nm, "半衰期", hl, "日换手", round(T.mean(), 1), "打平bp/边", round(G.sum() / T.sum() * 1e4, 2), "成本1bp", e[1], "2bp", e[2]["全部"], "5bp", e[5]["全部"], flush=True)
    trials.record("r51_short", variant=f"mid_{coin}_port", sample="in_sample", params={"configs": 12}, metrics=res, note="一行汇总 12 组")
