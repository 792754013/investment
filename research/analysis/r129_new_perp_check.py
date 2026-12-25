"""D61 自查：不用 r129_new_perp_short 的矩阵和模拟器，直接从数据湖按字典逐小时重算主口径，和 d61_main_fix.npz 对日收益（篮子已按方案剔除；第一版漏了同一处，所以当时没查出来）。不写试验日志（同一口径的复算）。"""
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from lab import lake

sys.path.insert(0, str(Path(__file__).parent))
from r129_new_perp_short import NOFUND, RENAMED, notcoin

H = 3600; t0 = 1577836800; c = pl.col; hr = lambda e: (e - t0) // H
bad = notcoin(); bars = {}; fund = {}
names = sorted(p.stem for p in (Path(__file__).parents[2] / "data/lake/bn_swap_1h").glob("*.parquet"))
for i in range(0, len(names), 100):
    q = lake.scan("bn_swap_1h").filter(c("inst_id").is_in(names[i:i + 100]) & (c("volume") > 0)).select("inst_id", c("ts").dt.epoch("s"), c("close").cast(pl.Float32), c("quote_volume").cast(pl.Float32), v=(c("quote_volume") / c("volume")).clip(c("low"), c("high")).cast(pl.Float32)).sort("inst_id", "ts").collect()
    for (s,), g in q.group_by("inst_id", maintain_order=True): bars[s] = (hr(g["ts"].to_numpy()).astype("i4"), g["close"].to_numpy(), g["quote_volume"].to_numpy(), g["v"].to_numpy())
    q = lake.scan("bn_swap_fund").filter(c("inst_id").is_in(names[i:i + 100])).select("inst_id", c("ts").dt.epoch("s"), "funding_rate").collect()
    for (s,), g in q.group_by("inst_id", maintain_order=True):
        dd = defaultdict(float)
        for a, b in zip(((g["ts"].to_numpy() - t0 + 1800) // H).tolist(), g["funding_rate"].to_list()): dd[a] += b
        fund[s] = dd
# 切段
segs = []
for s, (h, cl, v, x) in bars.items():
    cut = [0, *(np.flatnonzero(np.diff(h) > 240) + 1).tolist(), len(h)]
    for k, (a, b) in enumerate(zip(cut[:-1], cut[1:])): segs.append((s, s.removesuffix("USDT"), k, h[a:b], cl[a:b], v[a:b], x[a:b]))


class Seg:
    def __init__(q, z): q.s, q.b, q.k, q.h, q.c, q.v, q.x = z; q.f = fund.get(q.s, {}); q.cv = np.r_[0, np.cumsum(q.v, dtype=float)]; q.d0, q.d1 = int(q.h[0]), int(q.h[-1])
    def ix(q, t): return int(np.searchsorted(q.h, t))  # 第一根 h >= t
    def vol(q, d, n): return (q.cv[q.ix(24 * d)] - q.cv[q.ix(24 * d - 24 * n)]) / n
    def px(q, t): i = q.ix(t); return float(q.x[i]) if i < len(q.h) and q.h[i] == t else None
    def cl(q, t): i = q.ix(t + 1) - 1; return float(q.c[i])  # 不晚于 t 的最后收盘
    def sig(q, d):
        a = max(24 * d - 720, q.d0); full = np.array([q.cl(t) for t in range(a - (a > q.d0), 24 * d)], float); r = np.diff(np.log(full)); return float(np.sqrt((r**2).sum() / len(r)))


Z = [Seg(z) for z in segs]; ent = defaultdict(list)
for q in Z:
    if q.k or q.b in bad | RENAMED | NOFUND or q.d0 < 168: continue
    for d in range(366, 2312):
        age = 24 * d - q.d0
        if age < 168: continue
        if age >= 45 * 24 or 24 * d > q.d1: break
        if q.vol(d, 7) > 1e7 and sum(v for t, v in q.f.items() if 24 * d - 72 <= t < 24 * d) * 365 / 3 >= -.5 and q.px(24 * d + 1): ent[24 * d + 1].append(q); q.out = -(-(q.d0 + 1440) // 24) * 24 + 1; break
univ = [q for q in Z if q.k == 0 and q.b not in bad | RENAMED | NOFUND]; print("进场", sum(map(len, ent.values())))
S, L, half, ep, todo = {}, {}, {}, {}, set(); cash = 1.; eq = 1.; daily = []; K = .0015; last_d = 1.
def bask(d): r = sorted(((q.vol(d, 30), i) for i, q in enumerate(univ) if 24 * d - q.d0 >= 1440 and q.d1 >= 24 * d), reverse=True)[:50]; s = sum(a for a, _ in r); return {univ[i]: a / s for a, i in r}
def w8(d, qs): sg = [q.sig(d) for q in qs]; m = statistics.median(sg); n = max(20, len(qs)); return {q: min(.03, min(2, max(.5, m / s)) / n) for q, s in zip(qs, sg)}
for t in range(366 * 24, 2312 * 24):
    for q, u in S.items(): cash += u * q.cl(t - 1) * q.f.get(t, 0.)
    for q, u in L.items(): cash -= u * q.cl(t - 1) * q.f.get(t, 0.)
    chg = 0.; tr = False
    for q in [q for q in S if q.d1 == t - 1]: v = S.pop(q) * q.cl(t - 1); cash -= v * (1 + K); chg -= v; tr = True
    for q in [q for q in L if q.d1 == t - 1]: v = L.pop(q) * q.cl(t - 1); cash += v * (1 - K)
    for q in [q for q in S if t >= q.out and q.px(t)]: v = S.pop(q) * q.px(t); cash -= v * (1 + K); chg -= v; tr = True; todo.discard(q)
    for q in [q for q in todo if q in S and q.px(t)]: v = S[q] / 2 * q.px(t); S[q] /= 2; half[q] = .5; cash -= v * (1 + K); chg -= v; todo.discard(q); tr = True
    new = ent.get(t, []); d = t // 24; had = bool(S)
    if new:
        w = w8(d, list(S) + new)
        for q in new: v = w[q] * eq; S[q] = v / q.px(t); cash += v * (1 - K); chg += v; half[q] = 1.; ep[q] = q.px(t); tr = True
    if t % 24 == 1 and (d + 2) % 7 == 0 and S:
        w = w8(d, list(S))
        for q in S:
            p = q.px(t)
            if p: u = w[q] * half[q] * eq / p; cash += (u - S[q]) * p - K * abs(u - S[q]) * p; S[q] = u
        tot = sum(u * (q.px(t) or q.cl(t - 1)) for q, u in S.items()); B = bask(d)
        for q in set(B) | set(L):
            p = q.px(t)
            if p: u = B.get(q, 0.) * tot / p; dv = (u - L.get(q, 0.)) * p; cash -= dv + K * abs(dv); L[q] = u
        L = {q: u for q, u in L.items() if u}
    elif tr:
        if not S:
            for q in list(L):
                if q.px(t): v = L.pop(q) * q.px(t); cash += v * (1 - K)
        elif chg > 0:
            for q, b in bask(d).items():
                if q.px(t): cash -= chg * b * (1 + K); L[q] = L.get(q, 0.) + chg * b / q.px(t)
        elif chg < 0:
            o = [q for q in L if q.px(t)]; tot = sum(L[q] * q.px(t) for q in o); m = max(0., 1 + chg / tot)
            for q in o: v = L[q] * (1 - m) * q.px(t); L[q] *= m; cash += v * (1 - K)
    eq = cash + sum(u * q.cl(t) for q, u in L.items()) - sum(u * q.cl(t) for q, u in S.items())
    for q in S:
        if half[q] == 1. and q.cl(t) / ep[q] >= 1.6: todo.add(q)
    if t % 24 == 23: daily.append(eq / last_d - 1); last_d = eq
a = np.array(daily); b = np.load("C:/Users/79275/lab-data/deep10/d61_main_fix.npz")["dr"]; print("期末净值", np.prod(1 + a), np.prod(1 + b), "相关", np.corrcoef(a, b)[0, 1], "最大日差", np.abs(a - b).max(), "在第", int(np.abs(a - b).argmax()), "天")
