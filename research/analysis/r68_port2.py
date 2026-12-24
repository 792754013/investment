"""短线：横截面 v2 的组合模拟。每小时调仓，多空对冲，毛敞口 1 倍。
两种计价：okx（整点后 1 分钟价 + 假设成本）；lt（Lighter 整点后 W 分钟内别人真实吃单的加权价，成本自然包含在内，另可加 extra bp）。"""
from datetime import UTC, datetime

import numpy as np
import polars as pl

from lab import lake
from r67_xs2 import D, U, c_


def rank_ts(q, k):
    return q.select(((c_(k).fill_nan(None).rank().over("ts") - .5) / c_(k).fill_nan(None).count().over("ts") - .5))[k].fill_null(np.nan).to_numpy()


class Data:
    """T 小时 × N 币的矩阵。a～b 为评估区间。"""
    def __init__(s, a, b, cols, ltonly=False, maxrk=80, pred="xs2_pred.parquet", px="okx5m.parquet", hr="lthour.parquet", mp=None, fkw={}):
        q = pl.scan_parquet(D / pred).filter((c_("ts") >= a) & (c_("ts") < b) & (c_("rk") <= maxrk)).collect().sort("ts", "inst_id")
        s.syms = None
        if ltonly:
            mp = pl.read_parquet(D / "ltmap.parquet") if mp is None else mp; mp = dict(zip((mp["okx"] + "-USDT-SWAP").to_list(), mp["sym"].to_list()))
            q = q.filter(c_("inst_id").is_in(list(mp)))
        s.ids = q["inst_id"].unique().sort().to_list(); s.ix = {k: i for i, k in enumerate(s.ids)}; n = len(s.ids)
        s.t0 = int(a.timestamp()); s.nT = int((b - a).total_seconds() // 3600)
        ti = ((q["ts"].dt.epoch("s") - s.t0) // 3600).to_numpy(); ii = q["inst_id"].replace_strict(s.ix, return_dtype=pl.Int64).to_numpy()
        def mat(v):
            m = np.full((s.nT, n), np.nan); m[ti, ii] = v; return m
        s.S = {k: mat(rank_ts(q, k)) for k in cols}; s.raw = {k: mat(q[k].fill_null(np.nan).to_numpy()) for k in cols}; s.V = mat(q["sd7"].to_numpy()); s.B = mat(q["beta"].to_numpy())
        p = pl.scan_parquet(D / px).filter(c_("inst_id").is_in(s.ids) & (c_("ts") >= a) & (c_("ts") < b) & (c_("ts").dt.minute() == 0)).select("ts", "inst_id", "c1").collect()
        s.P = np.full((s.nT, n), np.nan); s.P[((p["ts"].dt.epoch("s") - s.t0) // 3600).to_numpy(), p["inst_id"].replace_strict(s.ix, return_dtype=pl.Int64).to_numpy()] = p["c1"].to_numpy()
        f = lake.scan("okx_funding", **fkw).filter(c_("inst_id").is_in(s.ids) & (c_("ts") >= a) & (c_("ts") < b)).collect(); s.FU = np.zeros((s.nT + 1, n))
        np.add.at(s.FU, (np.ceil((f["ts"].dt.epoch("s").to_numpy() - 600 - s.t0) / 3600).astype(int).clip(0, s.nT), f["inst_id"].replace_strict(s.ix, return_dtype=pl.Int64).to_numpy()), f["funding_rate"].to_numpy())
        if ltonly:
            inv = {v: k for k, v in mp.items()}
            h = pl.scan_parquet(D / hr).filter((c_("ts") >= a) & (c_("ts") < b) & c_("sym").is_in([mp[i] for i in s.ids])).collect().with_columns(c_("sym").replace_strict(inv).alias("inst_id"))
            tj = ((h["ts"].dt.epoch("s") - s.t0) // 3600).to_numpy(); ij = h["inst_id"].replace_strict(s.ix, return_dtype=pl.Int64).to_numpy(); s.L = {}
            for k in [k for k in h.columns if k not in ("ts", "sym", "inst_id")]:
                m = np.full((s.nT, n), np.nan); m[tj, ij] = h[k].to_numpy(); s.L[k] = m


def target(d, sig, t, mode="prop", top=.2, minn=15, ok=None):
    s = sig[t]; k = np.isfinite(s) & np.isfinite(d.V[t]) & np.isfinite(d.B[t])
    if ok is not None: k &= ok
    n = len(s); g = np.zeros(n)
    if k.sum() < minn: return g
    x, v, b = s[k], d.V[t, k], np.clip(d.B[t, k], .2, 3)
    if mode == "prop": w = (x - x.mean()) / v
    else:
        lo, hi = np.quantile(x, [top, 1 - top]); w = np.where(x >= hi, 1., np.where(x <= lo, -1., 0.)) / v
    # 去掉净敞口和 beta 敞口（以 1/v² 为度量投影）
    A = np.stack([np.ones_like(b), b], 1); iv = 1 / v**2
    w = w - (A * iv[:, None]) @ np.linalg.solve(A.T @ (A * iv[:, None]), A.T @ w)
    w = np.clip(w / np.abs(w).sum(), -.08, .08); g[k] = w / np.abs(w).sum(); return g


def sim(d, sig, hl=6, mode="prop", top=.2, cost=2., venue="okx", W=5, extra=0., band=0., qmin=0., cap=None):
    """band：目标与现仓差小于 band 不动。cap：组合美元规模，单笔超过窗口内同向吃单额的 25% 时只成交一部分。返回每小时净收益、换手、成本。"""
    a = 1 - .5 ** (1 / hl) if hl else 1.; n = len(d.ids); w = np.zeros(n); net, tn, cs, gr = (np.zeros(d.nT - 1) for _ in range(4))
    if venue == "okx": M = d.P
    else: M = d.L["mid"].copy()
    M = M.copy()
    for t in range(1, d.nT): M[t] = np.where(np.isfinite(M[t]), M[t], M[t - 1])
    for t in range(d.nT - 1):
        ok = np.isfinite(M[t])
        if venue == "lt": ok &= np.isfinite(d.L["mid"][t])
        g = target(d, sig, t, mode, top, ok=ok); dw = a * (g - w); dw = np.where(np.abs(g - w) < band, np.where(g == 0, dw, 0), dw)
        if venue == "okx":
            dw = np.where(np.isfinite(M[t]), dw, 0); c = np.abs(dw).sum() * cost * 1e-4
        else:
            bu, se = d.L[f"buy{W}"][t], d.L[f"sell{W}"][t]; px = np.where(dw > 0, bu, se); qv = np.where(dw > 0, d.L[f"qb{W}"][t], d.L[f"qs{W}"][t])
            can = np.isfinite(px) & np.isfinite(M[t]) & (qv >= qmin); dw = np.where(can, dw, 0)
            if cap: dw = np.sign(dw) * np.minimum(np.abs(dw), .25 * np.nan_to_num(qv) / cap)
            c = np.nansum(np.where(dw != 0, dw * (px / M[t] - 1), 0)) + np.abs(dw).sum() * extra * 1e-4
        w = w + dw; tn[t] = np.abs(dw).sum(); R = np.nan_to_num(M[t + 1] / M[t] - 1); f = (w * np.nan_to_num(d.FU[t + 1])).sum()
        net[t] = (w * R).sum() - c - f; cs[t] = c; gr[t] = np.abs(w).sum(); w = w * (1 + R)
    return net, tn, cs, gr


def stat(net, tn=None):
    m = len(net) // 24 * 24; x = net[:m].reshape(-1, 24).sum(1); e = np.cumsum(net)
    o = dict(ann=round(x.mean() * 36500, 1), sr=round(x.mean() / x.std() * 365**.5, 2), t=round(x.mean() / x.std() * len(x)**.5, 2), dd=round((np.maximum.accumulate(np.r_[0, e])[1:] - e).max() * 100, 1))
    if tn is not None: o["turn"] = round(tn.sum() / len(x), 2)
    return o


def halves(net, k):
    H = len(net) // k; return [stat(net[i * H:(i + 1) * H])["sr"] for i in range(k)]
