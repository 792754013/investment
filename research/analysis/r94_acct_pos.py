"""跟随赚钱账户：按小时跟仓位的组合。每 7 天按过去 N 天日盈亏 t 值选前 K 个账户（日换手 ≤ 上限），把各自仓位除以其过去平均持仓额后相加，归一成总敞口 1 倍；每小时向目标移动，Lighter 整点后 15 分钟真实吃单价成交，含 Lighter 资金费。
对照：同条件下随机选人、选最差的人。只做有资金费数据的永续市场。用法：r94_acct_pos.py"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl

from lab import trials
from r64_ltpanel import MK
from r68_port2 import stat
from r91_acct_persist import H0, MIN, O, c_, feats, ffill, prices

CF = [(N, K, tu, hl) for N in (30, 60) for K in (30, 100, 300) for tu in (2, 8) for hl in (3, 12)]


def init():
    global G; warnings.simplefilter("ignore"); Z = dict(np.load(O / "daily.npz")); ms, M = prices(); T = len(M); B, S, QB, QS = (prices(c, T)[1] for c in ("buy", "sell", "qb", "qs")); f = pl.read_parquet(O.parent.parent / "lighter/funding.parquet"); inv = {v[0]: k for k, v in MK.items()}; f = f.with_columns(m=c_("sym").replace_strict(inv, default=None), t=c_("ts").dt.epoch("s") // 3600 - H0).filter(c_("m").is_in(ms) & (c_("t") >= 0) & (c_("t") < T))
    F = np.zeros((T, len(ms))); F[f["t"].to_numpy(), f["m"].replace_strict({m: i for i, m in enumerate(ms)}, return_dtype=pl.Int64).to_numpy()] = np.nan_to_num(f["rate"].to_numpy()); ok = np.isin(ms, f["m"].unique().to_list()); G = Z, ms, M, B, S, np.nan_to_num(QB), np.nan_to_num(QS), F, ok


def target(N, K, tu, mode, seed=0):
    Z, ms, M, *_ , ok = G; T = len(M); W = np.zeros((T, len(ms))); P = np.nan_to_num(ffill(M)) / 1e6; r = np.random.default_rng(seed); wk = []
    for D in range(N, Z["pnl"].shape[1], 7):
        f = feats(Z, D, N); k = np.flatnonzero((f["act"] >= N * .6) & (f["cum"] >= MIN) & (f["turn"] <= tu) & (f["ex"] >= 3000)); o = k[np.argsort(-f["t"][k])]; s = {"好": o[:K], "差": o[-K:], "随机": r.choice(k, min(K, len(k)), False)}[mode]; wk.append((D, Z["ids"][s], f["ex"][s]))
    al = np.unique(np.concatenate([w[1] for w in wk])); fl = pl.scan_parquet(O / "f_*.parquet").filter(c_("a").is_in(pl.Series(al).implode())).select("m", "a", "h", "ds").collect(engine="streaming").filter(c_("m").is_in([m for m, q in zip(ms, ok) if q])).sort("h"); mi = {m: i for i, m in enumerate(ms)}; j = fl["m"].replace_strict(mi, return_dtype=pl.Int64).to_numpy(); ai = np.searchsorted(al, fl["a"].to_numpy()); h = fl["h"].to_numpy() - H0; ds = fl["ds"].to_numpy(); po = np.zeros((len(al), len(ms))); c = 0; wt = np.zeros(len(al)); nx = {w[0] * 24: w for w in wk}
    for t in range(T):
        e = np.searchsorted(h, t, "right"); np.add.at(po, (ai[c:e], j[c:e]), ds[c:e]); c = e
        if t in nx: _, a, ex = nx[t]; wt = np.zeros(len(al)); wt[np.searchsorted(al, a)] = 1 / ex
        if wt.any(): v = np.clip(po * P[t] * wt[:, None], -2, 2).sum(0); W[t] = v / max(np.abs(v).sum(), 1e-9)
    return np.clip(W, -.25, .25)


def sim(W, hl, neutral, cap=5e4):
    _, ms, M0, B, S, QB, QS, F, ok = G; M = ffill(M0); T, n = M.shape; a = 1 - .5 ** (1 / hl); w = np.zeros(n); net = np.zeros(T - 1); tn = net.copy(); cs = net.copy(); ng = net.copy()
    for t in range(T - 1):
        g = W[t].copy()
        if neutral: g[ms.index(1)] -= g.sum()
        dw = a * (g - w); dw = np.where(np.abs(g - w) < .002, 0, dw); px = np.where(dw > 0, B[t], S[t]); q = np.where(dw > 0, QB[t], QS[t]); can = np.isfinite(px) & np.isfinite(M0[t]); dw = np.where(can, np.sign(dw) * np.minimum(np.abs(dw), .25 * q / cap), 0); c = np.nansum(np.where(dw != 0, dw * (px / M[t] - 1), 0)); w = w + dw; R = np.nan_to_num(M[t + 1] / M[t] - 1); net[t] = (w * R).sum() - c - (w * F[t + 1]).sum(); tn[t] = np.abs(dw).sum(); cs[t] = c; ng[t] = w.sum(); w = w * (1 + R)
    return net, tn, cs, ng


def job(x):
    N, K, tu, mode, seed = x; W = target(N, K, tu, mode, seed); o = {}
    for hl in (3, 12):
        for ne in (0, 1):
            n, t, c, g = sim(W, hl, ne); a, b = slice(60 * 24, 184 * 24), slice(184 * 24, None); o[hl, ne] = [tuple(float(v) for v in stat(n[s]).values()) for s in (a, b)] + [round(float(t[a].mean() * 24), 2), round(float(c.sum() / max(t.sum(), 1e-9) * 1e4), 1), round(float(g[60 * 24:].mean()), 2)]
    return x, o


if __name__ == "__main__":
    J = [(N, K, tu, md, 0) for N in (30, 60) for K in (30, 200) for tu in (2, 8) for md in ("好", "差")] + [(30, 200, 8, "随机", s) for s in range(1, 5)]; R = {}
    print("(回看天, 人数, 日换手上限, 选谁, 种子) [半衰期, 是否对冲BTC]：2025-09～12、2026-01～04 各 (年化%, 夏普, t, 回撤%)，日换手，成本bp/边，净敞口")
    with ProcessPoolExecutor(4, initializer=init) as ex:
        for x, o in ex.map(job, J):
            for k, v in o.items(): R[f"{x}_{k}"] = v; print(x, k, *v, flush=True)
    trials.record("lt_follow", variant="position", sample="in_sample", params={"configs": len(R)}, metrics=R, note=f"按小时跟仓位；一行汇总 {len(R)} 组")
