"""爆仓反弹：汇总与判定（规则见 docs/research/LIQ-plan.md）。"""
from datetime import date

import numpy as np
import polars as pl

from lab import trials
from r99_liq_event import HD, KS, O, c_

x = pl.read_parquet(O / "ev_*.parquet").with_columns([c_(f"{a}{h}").fill_nan(None).clip(-3000, 3000) for a in "rf" for h in HD]).with_columns(y=pl.when(c_("d") < date(2025, 7, 1)).then(pl.lit("25上")).when(c_("d") < date(2026, 1, 1)).then(pl.lit("25下")).otherwise(pl.lit("26"))); R = {}
def st(z, c):
    g = z.drop_nulls(c).group_by("d").agg(c_(c).mean())[c].to_numpy(); return (round(float(g.mean()), 1), round(float(g.mean() / g.std(ddof=1) * len(g)**.5), 1), len(g)) if len(g) > 2 else (None, None, len(g))
UN = {"全部": pl.lit(True), "BTC/ETH": c_("m").is_in([0, 1]), "其他": ~c_("m").is_in([0, 1])}; ev = x.filter(c_("k") > 0)
for k in KS: z = ev.filter(c_("k") == k); print("k", k, "信号", z.height, "天", z["d"].n_unique(), z.group_by("y").len().sort("y").rows(), "信号前 60 秒同向 bp 中位", round(z["mv"].fill_nan(None).median() or 0, 1), "10-10/11 占", round((z["d"].is_in([date(2025, 10, 10), date(2025, 10, 11)])).mean(), 3))
print("每笔净收益 bp（按天平均, t, 天数）：25上 | 25下 | 26 | 全部")
for un, f in UN.items():
    for a, nm in (("r", "反着做"), ("f", "顺着做")):
        for k in KS:
            for h in HD:
                z = ev.filter((c_("k") == k) & f); v = [st(z.filter(c_("y") == y), f"{a}{h}") for y in ("25上", "25下", "26")] + [st(z, f"{a}{h}")]; R[f"{un}_{nm}_{k}_{h}"] = v; print(un, nm, k, h, *v)
# 配对对照：同市场同方向、±30 天、60 秒幅度最接近
def pair(k, h):
    e = ev.filter(c_("k") == k).drop_nulls(f"r{h}").with_columns(c_("mv").fill_nan(None)).drop_nulls("mv").filter(c_("mv") >= 10); c = x.filter(c_("k") == 0).drop_nulls(f"r{h}"); C = {q: (g["mv"].to_numpy(), g["ts"].to_numpy(), g[f"r{h}"].to_numpy()) for q, g in c.sort("mv").partition_by("m", "u", as_dict=True).items()}; o = []
    for r in e.iter_rows(named=True):
        q = C.get((r["m"], r["u"]))
        if q is None: continue
        i = np.flatnonzero((np.abs(q[1] - r["ts"]) < 30 * 86_400_000) & (np.abs(q[0] / r["mv"] - 1) < .25))
        if len(i): i = i[np.argsort(np.abs(q[0][i] - r["mv"]))[:5]]; o.append((r["d"], r["y"], r[f"r{h}"], float(q[2][i].mean()), r["mv"], float(q[0][i].mean())))
    return pl.DataFrame(o, schema=["d", "y", "e", "c", "me", "mc"], orient="row").with_columns(df=c_("e") - c_("c")), e.height
print("配对：爆仓 / 无爆仓同幅度 / 差（bp, t）")
for k in KS:
    for h in (300, 1800, 7200): p, n = pair(k, h); v = [st(p, "e"), st(p, "c"), st(p, "df"), st(p.filter(c_("y") != "26"), "df"), st(p.filter(c_("y") == "26"), "df")]; R[f"pair_{k}_{h}"] = v; print(k, h, "配上", p.height, "/", n, "幅度", round(p["me"].median(), 1), round(p["mc"].median(), 1), *v)
M = ev.filter(c_("k") == .3).drop_nulls("r1800"); g = M.group_by("d").agg(c_("r1800").mean())["r1800"].sort(descending=True).to_numpy(); y25 = st(M.filter(c_("y") != "26"), "r1800"); y26 = st(M.filter(c_("y") == "26"), "r1800"); nb = [R[f"全部_反着做_{k}_{h}"][3][0] for k, h in ((.1, 1800), (1., 1800), (.3, 300), (.3, 7200))]
b, usd, used = [], [], 0
for r in M.sort("ts").iter_rows(named=True):
    b = [t for t in b if t > r["ts"]]
    if len(b) < 2: b.append(r["ts"] + 1_801_000); usd.append((r["y"], min(2e4, .1 * r["cap"]) * r["r1800"] / 1e4))
yr = (date(2026, 4, 30) - date(2025, 1, 18)).days / 365; amt = sum(u[1] for u in usd) * 7 / yr
J = {"1 2025": y25, "2 2026": y26, "3 去最好5天": round(float(g[5:].mean()), 1), "4 相邻": nb, "5 配对差": R["pair_0.3_1800"][2], "6 元/年": round(amt), "分段美元": {y: round(sum(u[1] for u in usd if u[0] == y)) for y in ("25上", "25下", "26")}, "笔数": len(usd)}
P = [y25[0] > 0 and y25[1] >= 2, y26[0] > 0, J["3 去最好5天"] > 0, sum(v > 0 for v in nb) >= 3, J["5 配对差"][0] > 0 and J["5 配对差"][1] >= 2, amt >= 3000]; print("主口径", J, "\n通过", P)
print("10-10/11 以外主口径", st(M.filter(~c_("d").is_in([date(2025, 10, 10), date(2025, 10, 11)])), "r1800"), "按笔平均", round(M["r1800"].mean(), 1), "中位", round(M["r1800"].median(), 1), "胜率", round((M["r1800"] > 0).mean(), 2)); R["main"] = J; R["pass"] = [bool(p) for p in P]
trials.record("lt_liq", variant="fade_event", sample="in_sample", params={"k": KS, "h": HD, "cells": 90, "main": "k=0.3,h=1800,全部"}, metrics=R, note="爆仓后反弹快速否证；一行汇总 90 格加配对对照")
