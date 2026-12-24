"""短线优化：跨所资金费差。Lighter 和 OKX 同一币一多一空，吃两边资金费之差；价格风险对冲掉，只剩基差。
OKX 单边 7bp（吃单 5 + 滑点 2），Lighter 按真实吃单加权价。收益按"每条腿合计名义 = 本金"计（两边各用一半本金、2 倍杠杆）。"""
import warnings

import numpy as np
import polars as pl

from lab import trials
from r68_port2 import D, Data, U, c_, stat

SEG = {"25H2": (U(2025, 7), U(2026, 1)), "C": (U(2026, 1), U(2026, 5))}


def ff(M):
    M = M.copy()
    for t in range(1, len(M)): M[t] = np.where(np.isfinite(M[t]), M[t], M[t - 1])
    return M


def load(k):
    d = Data(*SEG[k], ["lgb_24h"], ltonly=True); mp = pl.read_parquet(D / "ltmap.parquet"); inv = dict(zip(mp["sym"], mp["okx"] + "-USDT-SWAP"))
    f = pl.read_parquet(D.parent / "lighter/funding.parquet").with_columns(i=c_("sym").replace_strict(inv, default=None), t=(c_("ts").dt.epoch("s") - d.t0) // 3600).filter(c_("i").is_in(d.ids) & (c_("t") >= 0) & (c_("t") <= d.nT))
    FL = np.zeros_like(d.FU); FL[f["t"].to_numpy(), f["i"].replace_strict(d.ix, return_dtype=pl.Int64).to_numpy()] = f["rate"].fill_nan(0).fill_null(0).to_numpy(); return d, FL


def run(d, FL, look, ein, eout, nmax=10, okc=7.):
    """信号：过去 look 小时两边资金费之差（折成每天 bp）。高于 ein 进、低于 eout 出；每币 1/nmax。"""
    df = np.nan_to_num(FL - d.FU); cs = np.cumsum(df, 0); n = len(d.ids); mL, mO = ff(d.L["mid"]), ff(d.P); w = np.zeros(n); net = np.zeros(d.nT - 1); tn = net.copy(); fu = net.copy(); bs = net.copy(); gr = net.copy(); trades = 0
    for t in range(look, d.nT - 1):
        s = (cs[t] - cs[t - look]) / look * 24e4; b, q = d.L["buy15"][t], d.L["sell15"][t]; can = np.isfinite(b) & np.isfinite(q) & np.isfinite(d.P[t]) & np.isfinite(d.L["mid"][t]) & (np.minimum(d.L["qb15"][t], d.L["qs15"][t]) > 2e4)
        g = np.where(np.sign(s) * np.sign(w) * np.abs(s) > eout, w, 0.); free = nmax - (g != 0).sum()
        if free > 0:
            for i in np.argsort(-np.abs(s) * can):
                if free <= 0 or not can[i] or abs(s[i]) < ein: break
                if g[i] == 0: g[i] = np.sign(s[i]) / nmax; free -= 1
        dw = np.where(can, g - w, 0)  # w>0：空 Lighter、多 OKX
        px = np.where(dw > 0, q, b); c = np.nansum(np.where(dw != 0, np.abs(dw) * np.where(dw > 0, 1 - px / mL[t], px / mL[t] - 1), 0)) + np.abs(dw).sum() * okc * 1e-4
        w = w + dw; trades += (dw != 0).sum(); rb = np.nan_to_num(w * ((mO[t + 1] / mO[t]) - (mL[t + 1] / mL[t]))).sum(); rf = (w * df[t + 1]).sum(); net[t] = rb + rf - c; tn[t] = np.abs(dw).sum(); fu[t] = rf; bs[t] = rb; gr[t] = np.abs(w).sum()
    r = stat(net); return dict(ann=float(r["ann"]), sr=float(r["sr"]), dd=float(r["dd"]), 占用=round(gr.mean(), 2), 笔=int(trades), 资金费=round(fu.sum() * 100, 1), 基差=round(bs.sum() * 100, 1), 成本=round((fu.sum() + bs.sum() - net.sum()) * 100, 1))


if __name__ == "__main__":
    warnings.simplefilter("ignore"); out = {}
    for k in SEG:
        d, FL = load(k); df = np.abs((FL - d.FU).mean(0)) * 24e4; print(k, "币", len(d.ids), "平均资金费差 |bp/天| 中位", round(float(np.median(df)), 2), "最大", np.round(np.sort(df)[-6:], 1), flush=True)
        for look in (24, 72, 168):
            for ein, eout in ((3, 1), (6, 2), (12, 3)):
                r = run(d, FL, look, ein, eout); out[f"{k}_{look}_{ein}"] = r; print(k, "回看", look, "进/出", ein, eout, r, flush=True)
    trials.record("r51_short", variant="venue_carry", sample="in_sample", params={"look": [24, 72, 168], "enter": [3, 6, 12], "okx_cost": 7}, metrics=out, note="跨所资金费差；一行汇总 9 组 × 2 段")
