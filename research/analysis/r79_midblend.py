"""短线优化：9 特征岭回归、LightGBM、两者等权三种信号 × 调仓速度 × 单边成本；岭回归系数的符号；Lighter 真实成交口径。用法：r79_midblend.py"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl

from lab import trials
from r51_ts import D, c_, panel
from r69_final import boot
from r72_mid import Q
from r76_midport import HH, U, fpay, fund, lighter, load, pnl, pos, segs, signal, st

S9 = ["oi1h", "oi1d", "ls", "ls1d", "tls", "tk", "v1d", "ret1440", "ret240"]


def job(coin):
    warnings.simplefilter("ignore"); d, _ = panel(coin); d = d.filter((c_("ts") >= U(2022, 1)) & (c_("ts") < U(2026, 5)) & (c_("ts").dt.minute() % 5 == 0)).select("ts", "close", "v60", "v1d", *[k for k in S9 if k != "v1d"])[576:]
    t = d["ts"].dt.epoch("s").to_numpy(); sd = np.exp(d["v60"].to_numpy()); lc = np.log(d["close"].to_numpy()); X = d.select(S9).to_numpy().astype("f8"); Z = {}; cf = []
    for h in HH:
        n = h // 5; y = np.r_[lc[n:] - lc[:-n], np.full(n, np.nan)]; z = np.clip(y / (sd * h**.5), -4, 4); p = np.full(len(t), np.nan)
        for a, b in zip(Q[:-1], Q[1:]):
            a, b = a.timestamp(), b.timestamp(); tr = (t < a - h * 60 - 3600) & np.isfinite(z); te = (t >= a) & (t < b); m, s = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0); N = lambda x: np.clip(np.nan_to_num((x - m) / s), -4, 4); A = N(X[tr]); k = np.linalg.solve(A.T @ A + np.eye(9) * len(A) * .01, A.T @ z[tr]); p[te] = N(X[te]) @ k
            if h == 240: cf.append(k * 100)
        Z[f"r{h}"] = p
    e = load(coin); e = e[np.flatnonzero(np.isfinite(e["all_60"].to_numpy()))[0]:]; R = pl.DataFrame({"ts": d["ts"], **{k: v for k, v in Z.items()}}); e = e.join(R, on="ts", how="left"); zl, zr = signal(e, [f"all_{h}" for h in HH]), signal(e, list(Z)); ft, fr = fund(coin); out = {}; X1 = {}; txt = [f"{coin} 岭回归系数×100（240 分）：均值 " + str({k: round(float(v), 2) for k, v in zip(S9, np.mean(cf, 0))}) + " 符号一致的季度占比 " + str({k: round(float(v), 2) for k, v in zip(S9, np.abs(np.mean(np.sign(cf), 0)) / 2 + .5)})]
    for nm, z in (("lgb", zl), ("线性", zr), ("混合", (zl + zr) / 2)):
        for hl in (3, 12, 48):
            w = pos(e, z, hl=hl, band=.05 if hl == 48 else .03); fp = fpay(e, w, ft, fr)
            for c in (1, 3, 7): u, x, tn = pnl(e, w, cost=c); x = x - fp; out[f"{nm}_hl{hl}_c{c}"] = segs(u, x); X1[f"{nm}_hl{hl}_c{c}"] = x
            _, l, _, cc = lighter(coin, e, w); L = (st(l[:184]), st(l[184:])); out[f"{nm}_hl{hl}_lt"] = L; X1[f"{nm}_hl{hl}_lt"] = l
            txt.append(f"{coin} {nm} 半衰期{hl*15}分 换手{tn.mean():.2f} 平均仓{w.mean():.2f}/{np.abs(w).mean():.2f} | 1bp {out[f'{nm}_hl{hl}_c1']} | 3bp {out[f'{nm}_hl{hl}_c3']['全部']} | 7bp {out[f'{nm}_hl{hl}_c7']['全部']} | Lighter 25H2,C {[tuple(q.values()) for q in L]}")
    return coin, out, X1, txt, u


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex: J = list(ex.map(job, ("BTC", "ETH")))
    for j in J: print("\n".join(j[3]))
    a, b, u = J[0][2], J[1][2], J[0][4]; print("BTC+ETH 各 1 份"); C = {}
    for k in a:
        v = a[k] + b[k]
        if k.endswith("lt"): C[k] = [tuple(st(q).values()) for q in (v[:184], v[184:])]
        else: C[k] = segs(u, v); C[k]["p20"] = boot(v, 20)
        print(k, C[k])
    pl.DataFrame({"d": u, **{k: a[k] + b[k] for k in a if not k.endswith("lt")}}).write_parquet(D / "mid_blend_daily.parquet"); pl.DataFrame({k: a[k] + b[k] for k in a if k.endswith("lt")}).write_parquet(D / "mid_blend_lt.parquet")
    trials.record("r51_short", variant="midblend", sample="in_sample", params={"signals": 3, "hl": [3, 12, 48], "cost": [1, 3, 7, "lighter"]}, metrics=C, note="一行汇总 9 组 × 4 种成本")
