"""爆仓反弹：复核后的修正口径（不改判定）。进场仍等 60 秒；进场后平仓一直等到下一笔真实成交（最长到次日 08 点数据末尾）；不截尾。"""
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

import r99_liq_event as r
from lab import trials

c_ = pl.col; N = Path.home() / "lab-data/short/liq_late"; SP = date(2025, 10, 10)
def rets(P, t, sg):
    A, C = P[sg > 0], P[sg < 0]; en = r.first(*A[:2], t + 1000); return {h: (r.first(*C[:2], t + 1000 + h * 1000, 10**9) / en - 1) * sg * 1e4 - 2 * r.SLIP for h in r.HD}
def day(d): r.O = N; r.rets = rets; r.day(d)
def ts(z, c="e"):
    g = z.group_by("d").agg(c_(c).mean(), s=c_(c).sum(), n=pl.len()); v = g[c].to_numpy(); m = z[c].mean(); return {"按天": (round(float(v.mean()), 1), round(float(v.mean() / v.std(ddof=1) * len(v)**.5), 1)), "按笔": (round(m, 1), round(float(m * z.height / ((g["s"] - g["n"] * m)**2).sum()**.5), 1)), "去最好5天": round(float(np.sort(v)[:-5].mean()), 1)}
if __name__ == "__main__":
    N.mkdir(exist_ok=True); pl.read_parquet(r.O / "vol.parquet").write_parquet(N / "vol.parquet")
    with ProcessPoolExecutor(6) as ex: list(ex.map(day, [r.S + timedelta(i) for i in range((r.END - r.S).days + 1)]))
    x = pl.read_parquet(N / "ev_*.parquet").filter(c_("k") > 0).with_columns(y=pl.when(c_("d") < date(2025, 7, 1)).then(pl.lit("25上")).when(c_("d") < date(2026, 1, 1)).then(pl.lit("25下")).otherwise(pl.lit("26"))); R = {}
    for k in r.KS:
        for h in (1800, 7200, 28800):
            z = x.filter(c_("k") == k).with_columns(e=c_(f"r{h}").fill_nan(None)).drop_nulls("e"); q = {"全部": ts(z), "去10-10": ts(z.filter(c_("d") != SP)), "2025按天": ts(z.filter(c_("y") != "26"))["按天"], "2026按天": ts(z.filter(c_("y") == "26"))["按天"], "2026按笔": ts(z.filter(c_("y") == "26"))["按笔"]}; o, u = [], []
            for w in z.sort("ts").iter_rows(named=True):
                o = [a for a in o if a > w["ts"]]
                if len(o) < 2: o.append(w["ts"] + h * 1000 + 1000); u.append((w["y"], w["d"], min(2e4, .1 * w["cap"]) * w["e"] / 1e4))
            A = pl.DataFrame(u, schema=["y", "d", "p"], orient="row"); D = np.sort(A.group_by("d").agg(c_("p").sum())["p"].to_numpy()); q["账户"] = {**{s: round(A.filter(c_("y") == s)["p"].sum()) for s in ("25上", "25下", "26")}, "合计": round(float(D.sum())), "日t": round(float(D.mean() / D.std(ddof=1) * len(D)**.5), 1), "去最好1天": round(float(D[:-1].sum())), "去最好5天": round(float(D[:-5].sum())), "去10-10": round(A.filter(c_("d") != SP)["p"].sum())}
            R[f"{k}_{h}"] = q; print(k, h, *[f"\n   {a}: {b}" for a, b in q.items()])
    trials.record("lt_liq", variant="late_exit", sample="in_sample", params={"exit": "next print", "clip": None}, metrics=R, note="复核后修正平仓口径，描述，不改判定")
