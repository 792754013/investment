"""山寨对冲 v3：滚动训练 + 因子中性组合。目标 = 期间收益（已扣资金费）先对 [1, beta, 波动排名, 规模排名] 做截面回归取残差，再除以波动。
特征只用截面排名。季度滚动重训；训练集与预测期之间空出目标长度。用法：r84_v3model.py pred [后缀] [截止]"""
import sys
import warnings
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

D = Path.home() / "lab-data/short"; c_ = pl.col; T0 = datetime(2020, 1, 1, tzinfo=UTC); U = lambda y, m: datetime(y, m, 1, tzinfo=UTC); hh = lambda x: int((x - T0).total_seconds() // 3600)
HS = (24, 72, 168); PAR = dict(objective="l2", learning_rate=.03, num_leaves=15, min_data_in_leaf=1000, feature_fraction=.25, bagging_fraction=.5, bagging_freq=1, lambda_l2=50, verbose=-1, max_bin=63, num_threads=8)
Q0 = [U(y, m) for y in range(2021, 2028) for m in (1, 4, 7, 10)]


def load(suf=""):
    q = pl.read_parquet(D / f"v3f{suf}.parquet").sort("t", "i"); t = q["t"].to_numpy(); F = [k for k in q.columns if k.startswith("f_")]
    X = q.with_columns(c_(pl.Float32).fill_nan(None)).select([((c_(k).rank().over("t") - .5) / c_(k).count().over("t") - .5).cast(pl.Float32) for k in F]).to_numpy()
    st = np.r_[0, np.flatnonzero(np.diff(t)) + 1, len(t)]; Y = {}; sd = q["sd"].to_numpy().astype(float); be = q["bt"].to_numpy().astype(float); rv = X[:, F.index("f_lsd")]; rz = X[:, F.index("f_lv30")]
    for h in HS:
        y = q[f"y{h}"].to_numpy().astype(float); e = np.full(len(y), np.nan)
        for a, b in zip(st[:-1], st[1:]):
            k = np.flatnonzero(np.isfinite(y[a:b])) + a
            if len(k) < 20: continue
            iv = 1 / sd[k]; A = np.stack([np.ones(len(k)), be[k], rv[k], rz[k]], 1) * iv[:, None]; yy = y[k] * iv; e[k] = np.clip((yy - A @ np.linalg.lstsq(A, yy, rcond=None)[0]) / h**.5, -3, 3)
        Y[h] = e
    return q, t, F, X, Y, st


def pred(t, X, Y, end, wh=None, hs=HS, start=U(2021, 7), seeds=(1, 2), nr=250, ridge=True):
    """wh：样本权重半衰期（年），None 为等权。"""
    R = {}
    for h in hs:
        y = Y[h]; p = np.full(len(t), np.nan); rd = p.copy()
        for a, b in zip(Q0[:-1], Q0[1:]):
            if a < start or a >= end: continue
            tr = (t < hh(a) - h - 2) & np.isfinite(y); te = (t >= hh(a)) & (t < hh(b)); w = .5 ** ((hh(a) - t[tr]) / 8760 / wh) if wh else np.ones(tr.sum())
            if not te.any(): continue
            ds = lgb.Dataset(X[tr], y[tr], weight=w, params=PAR).construct(); p[te] = sum(lgb.train(PAR | {"seed": s}, ds, nr).predict(X[te]) for s in seeds) / len(seeds)
            if ridge: Z = np.nan_to_num(X[tr]).astype("f8"); A = (Z * w[:, None]).T @ Z + np.eye(Z.shape[1]) * w.sum() * .01 / 12; rd[te] = np.nan_to_num(X[te]) @ np.linalg.solve(A, (Z * w[:, None]).T @ y[tr])
        R[f"lgb{h}"] = p; R[f"rid{h}"] = rd
    return R


class Book:
    def __init__(s, suf=""):
        z = np.load(D / f"v3m{suf}.npz"); s.PF, s.ok, s.FU, s.ids, s.V, s.rk = z["PF"], z["ok"], z["FU"], z["ids"], z["V"], z["rk"]; T = len(s.ok); s.last = np.where(s.ok.any(0), T - 1 - s.ok[::-1].argmax(0), 0); s.last[s.last > T - 72] = T + 99  # 最后一次成交的小时（下架）


def cs(t, st, p):
    """每个时刻的截面排名 → 正态分位。"""
    from scipy.stats import norm, rankdata
    o = np.full(len(p), np.nan)
    for a, b in zip(st[:-1], st[1:]):
        k = np.isfinite(p[a:b])
        if k.sum() >= 20: o[a:b][k] = norm.ppf((rankdata(p[a:b][k]) - .5) / k.sum())
    return o


def sim(bk, q, st, z, hl=24., cap=.05, band=.002, neu=("one", "beta", "vol", "size"), keep=None, delay=0, wpow=1.):
    """每 4 小时更新目标，按半衰期 hl 小时靠近。逐小时计价。返回字典：毛价格收益、资金费、换手（按决策格），W。"""
    t, i, sd, be = (q[k].to_numpy() for k in ("t", "i", "sd", "bt")); sd = sd.astype(float); N = len(bk.ids); w = np.zeros(N); a = 1 - .5 ** (4 / hl); n = len(st) - 1; pr, fu, tn, gr, W = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros((n, N), "f4"); cf = np.vstack([np.zeros((1, N)), np.cumsum(bk.FU, 0)]); T = len(bk.PF)
    pp = np.zeros((n, N), "f4")
    for m in range(n):
        s0, s1 = st[m], st[m + 1]; tt = t[s0] + delay; g = np.zeros(N); k = np.flatnonzero(np.isfinite(z[s0:s1])) + s0
        if keep is not None: k = k[keep[k]]
        if len(k) >= 15:
            v = sd[k]; x = (z[k] - z[k].mean()) / v**wpow; r = lambda y: np.argsort(np.argsort(y)) / len(y) - .5
            A = np.stack([{"one": np.ones(len(k)), "beta": np.clip(be[k], .2, 3), "vol": r(v), "size": r(-bk.rk[min(t[s0], T - 1), i[k]])}[f] for f in neu], 1); iv = 1 / v**(2 * wpow)
            for _ in range(3): x = x - (A * iv[:, None]) @ np.linalg.solve(A.T @ (A * iv[:, None]), A.T @ x); x = x / np.abs(x).sum(); x = np.clip(x, -cap, cap)
            g[i[k]] = x / np.abs(x).sum()
        if tt >= T - 1: break
        if tt >= 24: w = np.where(bk.ok[tt - 24:tt + 1].any(0), w, 0.)  # 停牌满 24 小时按最后价了结，防止重新上线后按新价计入
        dw = a * (g - w); dw = np.where(np.abs(g - w) < band, np.where(g == 0, dw, 0), dw); dead = (g == 0) & (np.abs(w) < .0005); dw = np.where(dead, -w, dw); dw = np.where(bk.ok[tt], dw, 0); dw = np.where(tt > bk.last, -w, dw); w = w + dw; tn[m] = np.abs(dw).sum(); W[m] = w; gr[m] = np.abs(w).sum()
        e = min((t[st[m + 1]] if m + 1 < n else t[s0] + 4) + delay, T - 1); R = np.nan_to_num(bk.PF[e] / bk.PF[tt] - 1); pp[m] = w * R - w * (cf[e + 1] - cf[tt + 1]); pr[m] = (w * R).sum(); fu[m] = (w * (cf[e + 1] - cf[tt + 1])).sum(); w = w * (1 + R)
    return dict(t=t[st[:-1]], pr=pr, fu=fu, tn=tn, gr=gr, W=W, pp=pp)


def daily(o, c):
    d = o["t"] // 24; u = np.arange(d[0], d[-1] + 1); return u, np.bincount(d - d[0], o["pr"] - o["fu"] - o["tn"] * c * 1e-4)


SEG = [("21H2", U(2021, 7), U(2022, 1)), ("2022", U(2022, 1), U(2023, 1)), ("2023", U(2023, 1), U(2024, 1)), ("2024", U(2024, 1), U(2025, 1)), ("2025", U(2025, 1), U(2026, 1)), ("26C", U(2026, 1), U(2026, 5)), ("26S", U(2026, 5), U(2026, 10)), ("选", U(2021, 7), U(2026, 5))]
def st_(x): return (round(float(x.mean()) * 36500, 1), round(float(x.mean() / x.std() * 365**.5), 2)) if len(x) and x.std() > 0 else None
def segs(o, c, S=SEG): u, x = daily(o, c); return {k: st_(x[(u >= hh(a) // 24) & (u < hh(b) // 24)]) for k, a, b in S}
def turn(o): return round(o["tn"].sum() / (len(o["tn"]) / 6), 2)


if __name__ == "__main__":
    warnings.simplefilter("ignore"); suf = sys.argv[2] if len(sys.argv) > 2 else ""; end = datetime.fromisoformat(sys.argv[3]).replace(tzinfo=UTC) if len(sys.argv) > 3 else U(2026, 5); q, t, F, X, Y, st = load(suf); print(X.shape, flush=True); O = {"t": t, "i": q["i"].to_numpy()}
    for tag, wh in (("eq", None), ("w1", 1.)):
        for k, v in pred(t, X, Y, end, wh).items(): O[f"{tag}_{k}"] = v
        print(tag, flush=True)
    for h in HS: O[f"e{h}"] = Y[h]
    pl.DataFrame(O).write_parquet(D / f"v3p{suf}.parquet", compression="zstd")
