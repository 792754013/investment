"""OPP-008 失败原因：把 2023-07～2026-09 拼成一个小时矩阵（OKX 前 80 币），重放冻结规则并拆解收益。
2026-05～09 已在 r71 用掉，这里只作事后诊断。用法：r80_diag.py build | run"""
import sys
import warnings

import numpy as np
import polars as pl

from lab import lake
from r67_xs2 import D, U, c_
from r68_port2 import rank_ts, stat, target

A, Z = U(2023, 7), U(2026, 10)
FE = ["lsd7", "ret48", "ret288", "ret864", "ret2016", "res288", "res2016", "fund", "lage", "amih", "volr288", "skew", "max1d", "pos2016", "vwap1d"]
SEG = {"23H2": (U(2023, 7), U(2024, 1)), "24H1": (U(2024, 1), U(2024, 7)), "24H2": (U(2024, 7), U(2025, 1)), "25H1": (U(2025, 1), U(2025, 7)), "25H2": (U(2025, 7), U(2026, 1)), "26C": (U(2026, 1), U(2026, 5)), "26S": (U(2026, 5), U(2026, 10))}


def build():
    q = pl.concat([pl.scan_parquet(D / "xs2_pred.parquet").filter(c_("ts") < U(2026, 5)).select("ts", "inst_id", "sd7", "beta", "rk", "lgb_12h", "lgb_24h").collect(),
                   pl.scan_parquet(D / "xs2_pred_s.parquet").filter(c_("ts") >= U(2026, 5)).select("ts", "inst_id", "sd7", "beta", "rk", "lgb_12h", "lgb_24h").collect()]).filter((c_("ts") >= A) & (c_("ts") < Z)).sort("ts", "inst_id")
    f = pl.scan_parquet(D / "xsfeat80_all.parquet").filter((c_("ts") >= A) & (c_("ts") < Z) & (c_("ts").dt.minute() == 0)).select("ts", "inst_id", "v30", *FE).collect()
    q = q.join(f, on=["ts", "inst_id"], how="left").sort("ts", "inst_id"); ids = q["inst_id"].unique().sort().to_list(); ix = {k: i for i, k in enumerate(ids)}; t0 = int(A.timestamp()); T = int((Z - A).total_seconds() // 3600)
    ti = ((q["ts"].dt.epoch("s") - t0) // 3600).to_numpy(); ii = q["inst_id"].replace_strict(ix, return_dtype=pl.Int64).to_numpy(); o = {}
    def mat(v): m = np.full((T, len(ids)), np.nan, "f8"); m[ti, ii] = v; return m
    for k in ("sd7", "beta", "rk", "v30"): o[k] = mat(q[k].cast(pl.Float64).fill_null(np.nan).to_numpy())
    for k in ("lgb_12h", "lgb_24h", *FE): o["q_" + k] = mat(rank_ts(q, k))
    P = np.full((T, len(ids)), np.nan)
    for fn, a, b in (("okx5m.parquet", A, U(2026, 5)), ("okx5m_s.parquet", U(2026, 5), Z)):
        p = pl.scan_parquet(D / fn).filter(c_("inst_id").is_in(ids) & (c_("ts") >= a) & (c_("ts") < b) & (c_("ts").dt.minute() == 0)).select("ts", "inst_id", "c1").collect(); P[((p["ts"].dt.epoch("s") - t0) // 3600).to_numpy(), p["inst_id"].replace_strict(ix, return_dtype=pl.Int64).to_numpy()] = p["c1"].to_numpy()
    fu = lake.scan("okx_funding", unseal=True, reason="OPP-008 事后诊断（该段已用掉）").filter(c_("inst_id").is_in(ids) & (c_("ts") >= A) & (c_("ts") < Z)).collect(); F = np.zeros((T + 1, len(ids)))
    np.add.at(F, (np.ceil((fu["ts"].dt.epoch("s").to_numpy() - 600 - t0) / 3600).astype(int).clip(0, T), fu["inst_id"].replace_strict(ix, return_dtype=pl.Int64).to_numpy()), fu["funding_rate"].to_numpy())
    np.savez(D / "diag.npz", P=P, FU=F, ids=np.array(ids), **o); print(P.shape)


class M:
    def __init__(s):
        z = np.load(D / "diag.npz"); s.ids = z["ids"].tolist(); s.P = z["P"]; s.FU = z["FU"]; s.V = z["sd7"]; s.B = z["beta"]; s.rk = z["rk"]; s.v30 = z["v30"]; s.Q = {k[2:]: z[k] for k in z.files if k.startswith("q_")}; s.nT = len(s.P)
        s.PF = s.P.copy()
        for t in range(1, s.nT): s.PF[t] = np.where(np.isfinite(s.PF[t]), s.PF[t], s.PF[t - 1])
        s.R = np.nan_to_num(s.PF[1:] / s.PF[:-1] - 1); s.bt = s.ids.index("BTC-USDT-SWAP")


def h(x): return int((x - A).total_seconds() // 3600)


def replay(d, sig, hl=5, band=.004, tgt=target, uni=None):
    """返回每小时持仓 W（T-1 × N，含漂移）和换手。成本另扣。"""
    a = 1 - .5 ** (1 / hl); w = np.zeros(len(d.ids)); W = np.zeros((d.nT - 1, len(d.ids))); tn = np.zeros(d.nT - 1)
    for t in range(d.nT - 1):
        ok = np.isfinite(d.PF[t])
        if uni is not None: ok = ok & uni[t]
        g = tgt(d, sig, t, ok=ok); dw = a * (g - w); dw = np.where(np.abs(g - w) < band, np.where(g == 0, dw, 0), dw); w = w + dw; W[t] = w; tn[t] = np.abs(dw).sum(); w = w * (1 + d.R[t])
    return W, tn


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if sys.argv[1] == "build": build(); sys.exit()
    d = M(); sig = d.Q["lgb_12h"] + d.Q["lgb_24h"]; W, tn = replay(d, sig); np.savez(D / "diag_w.npz", W=W, tn=tn)
    G = W * d.R; fu = W * d.FU[1:-1]; L = np.where(W > 0, G, 0).sum(1); S = np.where(W < 0, G, 0).sum(1); y24 = np.full_like(d.PF, np.nan); y24[:-24] = d.PF[24:] / d.PF[:-24] - 1
    print("段 | 毛收益 多 空 资金费 换手成本2bp 净% | 天 | 24h 秩IC、线性IC(1/v 标准化)、线性IC(原始收益) | 山寨等权超额BTC")
    for k, (a, b) in SEG.items():
        i, j = h(a), min(h(b), d.nT - 1); ic, lc, rc, mk = [], [], [], []
        for t in range(i, j - 24, 6):
            s, y, v, be = sig[t], y24[t], d.V[t], d.B[t]; g = np.isfinite(s) & np.isfinite(y) & np.isfinite(v)
            if g.sum() < 20: continue
            e = y - be * y24[t, d.bt]; r = lambda x: np.argsort(np.argsort(x[g])); ic.append(np.corrcoef(r(s), r(e / v))[0, 1]); lc.append(np.corrcoef(s[g], (e / v)[g])[0, 1]); rc.append(np.corrcoef(s[g], e[g])[0, 1]); mk.append(e[g].mean())
        D_ = (j - i) / 24; print(k, *(round(float(x[i:j].sum()) * 100, 1) for x in (G.sum(1), L, S, -fu.sum(1), -tn * 2e-4, G.sum(1) - fu.sum(1) - tn * 2e-4)), "|", round(D_), "|", *(round(float(np.nanmean(x)), 4) for x in (ic, lc, rc)), "|", round(float(np.mean(mk)) * 36500), "%/年", "| 净", stat((G.sum(1) - fu.sum(1) - tn * 2e-4)[i:j])["sr"])
    print("持仓对各特征的平均暴露（Σ w·截面排名，毛敞口 1）与该特征自身多空收益相关")
    for k in FE: 
        x = np.nan_to_num(d.Q[k][:-1]); print(k.ljust(8), *[round(float((W[h(a):h(b)] * x[h(a):h(b)]).sum(1).mean()), 3) for a, b in SEG.values()])
    print("封存段各币贡献%（最亏 / 最赚）"); i = h(U(2026, 5)); c = G[i:].sum(0) * 100; o = np.argsort(c)
    for q in (o[:12], o[::-1][:12]): print([(d.ids[z][:-10], round(c[z], 2), round(float(W[i:, z].mean()) * 100, 1)) for z in q])
