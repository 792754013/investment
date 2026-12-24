"""山寨对冲 v3 在 Lighter 真实成交价上的结果（冻结文件列为只报告、不判定）。信号与规则不变，名单只留 Lighter 有的币。
成交：决策后 15 分钟内别人同向吃单的加权价，单笔不超过该窗口同向成交额 25%，组合 5 万美元；按 Lighter 中间价计价，Lighter 资金费，手续费 0。用法：r88_v3lighter.py"""
import warnings
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy.stats import t as tdist

import r71_sealed as r
from lab import trials
from r84_v3model import D, U, c_, hh, st_
from r87_v3final import book

warnings.simplefilter("ignore"); bk, q, st, z = book(); T = len(bk.ok); N = len(bk.ids); mp = r.ltmap(); nm = {str(x).removesuffix("USDT"): k for k, x in enumerate(bk.ids)}; ix = {}
for s, o in mp.select("sym", "okx").rows():
    k = nm.get(o, nm.get("1000" + o)); 
    if k is not None: ix[s] = k
h = pl.concat([pl.read_parquet(D / "lthour.parquet").filter(c_("ts") < U(2026, 1)).select("ts", "sym", "mid", "buy15", "qb15", "sell15", "qs15")] + [pl.read_parquet(D / f"lthour2_{x}.parquet").select("ts", "sym", "mid", "buy15", "qb15", "sell15", "qs15").filter((c_("ts") >= a) & (c_("ts") < b)) for x, a, b in (("2026-01-01", U(2026, 1), U(2026, 5)), ("2026-05-01", U(2026, 5), U(2026, 10)), ("2026-10-01", U(2026, 10), U(2027, 1)))]).filter(c_("sym").is_in(list(ix)))
print("Lighter 小时表", h["ts"].min(), h["ts"].max(), "币", len(ix)); e0 = int(datetime(2020, 1, 1, tzinfo=UTC).timestamp()); ti = ((h["ts"].dt.epoch("s") - e0) // 3600).to_numpy(); ii = h["sym"].replace_strict(ix, return_dtype=pl.Int64).to_numpy(); L = {}
for k in ("mid", "buy15", "qb15", "sell15", "qs15"): m = np.full((T, N), np.nan); s = ti < T; m[ti[s], ii[s]] = h[k].to_numpy()[s]; L[k] = m
f = pl.concat([pl.read_parquet(p) for p in sorted((D.parent / "lighter").glob("funding*.parquet"))]).unique(["ts", "sym"]).filter(c_("sym").is_in(list(ix))); FU = np.zeros((T, N)); tf = ((f["ts"].dt.epoch("s") - e0) // 3600).to_numpy(); s = (tf >= 0) & (tf < T); FU[tf[s], f["sym"].replace_strict(ix, return_dtype=pl.Int64).to_numpy()[s]] = f["rate"].to_numpy()[s]
M = L["mid"].copy(); a0 = hh(U(2025, 7))
for t in range(a0 + 1, T): M[t] = np.where(np.isfinite(M[t]), M[t], M[t - 1])
t_, i_, sd, be = q["t"].to_numpy(), q["i"].to_numpy(), q["sd"].to_numpy().astype(float), q["bt"].to_numpy().astype(float); cf = np.vstack([np.zeros((1, N)), np.cumsum(np.nan_to_num(FU), 0)])


def run(cap_usd=5e4, extra=0., hl=24.):
    w = np.zeros(N); a = 1 - .5 ** (4 / hl); out = []
    for m in range(len(st) - 1):
        s0, s1 = st[m], st[m + 1]; t = t_[s0]
        if t < a0 + 24 or t + 4 >= T: continue
        w = np.where(np.isfinite(L['mid'][t - 24:t + 1]).any(0), w, 0.); k = np.arange(s0, s1); k = k[np.isfinite(z[k]) & np.isfinite(L["mid"][t, i_[k]])]; g = np.zeros(N)
        if len(k) >= 15:
            v = sd[k]; x = (z[k] - z[k].mean()) / v; rr = lambda y: np.argsort(np.argsort(y)) / len(y) - .5; A = np.stack([np.ones(len(k)), np.clip(be[k], .2, 3), rr(v), rr(-bk.rk[t, i_[k]])], 1); iv = 1 / v**2
            for _ in range(3): x = x - (A * iv[:, None]) @ np.linalg.solve(A.T @ (A * iv[:, None]), A.T @ x); x = np.clip(x / np.abs(x).sum(), -.05, .05)
            g[i_[k]] = x / np.abs(x).sum()
        dw = a * (g - w); dw = np.where(np.abs(g - w) < .002, np.where(g == 0, dw, 0), dw); px = np.where(dw > 0, L["buy15"][t], L["sell15"][t]); qv = np.nan_to_num(np.where(dw > 0, L["qb15"][t], L["qs15"][t])); dw = np.where(np.isfinite(px) & np.isfinite(M[t]), dw, 0); dw = np.sign(dw) * np.minimum(np.abs(dw), .25 * qv / cap_usd)
        c = np.nansum(np.where(dw != 0, dw * (px / M[t] - 1), 0)) + np.abs(dw).sum() * extra * 1e-4; w = w + dw; R = np.nan_to_num(M[t + 4] / M[t] - 1); fu = w * (cf[t + 5] - cf[t + 1]); out.append((t, (w * R).sum(), c, fu.sum(), np.abs(dw).sum(), np.abs(w).sum(), len(k), abs(w.sum()))); w = w * (1 + R)
    return np.array(out)


SG = {"25H2": (U(2025, 7), U(2026, 1)), "26-01～04": (U(2026, 1), U(2026, 5)), "26-05～09": (U(2026, 5), U(2026, 10)), "26-10～12-20": (U(2026, 10), U(2027, 1)), "26-05～12-20": (U(2026, 5), U(2027, 1)), "全部": (U(2025, 7), U(2027, 1))}; R = {}
for tag, kw in (("5万美元", {}), ("每边再加2bp", dict(extra=2.)), ("1万美元", dict(cap_usd=1e4)), ("20万美元", dict(cap_usd=2e5))):
    o = run(**kw); print(tag); R[tag] = {}
    for k, (a, b) in SG.items():
        s = (o[:, 0] >= hh(a)) & (o[:, 0] < hh(b)); y = o[s]; n = y[:, 1] - y[:, 2] - y[:, 3]; d = (y[:, 0] // 24).astype(int); x = np.bincount(d - d[0], n); e = np.cumsum(x); R[tag][k] = v = dict(天=len(x), 净=round(n.sum() * 100, 1), 年化=st_(x)[0], 夏普=st_(x)[1], 回撤=round(float((np.maximum.accumulate(np.r_[0, e])[1:] - e).max()) * 100, 1), p=round(float(tdist.sf(x.mean() / x.std(ddof=1) * len(x)**.5, len(x) - 1)), 3), 价格=round(y[:, 1].sum() * 100, 1), 成本=round(y[:, 2].sum() * 100, 1), bp=round(y[:, 2].sum() / y[:, 4].sum() * 1e4, 1), 资金费=round(y[:, 3].sum() * 100, 1), 日换手=round(y[:, 4].sum() / len(x), 2), 毛=round(y[:, 5].mean(), 2), 币=round(y[:, 6].mean()), 净敞口=round(y[:, 7].mean(), 3)); print("  ", k, {a: float(b) for a, b in v.items()})
trials.record("r51_short", variant="xsv3_lighter", sample="sealed", params={"hl": 24, "configs": 4}, metrics=R, note="v3 Lighter 真实成交；冻结文件列为只报告")
