"""D57 复核后修正：逐条核实独立复核的意见（全部事后，不改主口径）。

用法：python research/analysis/r128_btc_weekend_fix.py robust|cost|book|daily|segs|gap|spread|size
"""

import datetime as dt
import sys
from collections import defaultdict
from functools import cache

import numpy as np
import polars as pl
from r128_btc_weekend_vol import BASE, CUTS, EXP, H, PUB, TR0, Y23, YR, CAP, boot, bs, days, deliv, fee, fills, iv, inst, pick, px, run, rvol, side_iv, take

from lab import lake, trials

NOTE = "复核后修正，事后"


def f3(x):
    x = np.asarray(x, float)
    return f"n{len(x)} R{x.mean():+.4f} p{boot(x):.4f}"


def rec(lab, params, m):
    trials.record(EXP, variant="复核后修正 " + lab, params=params, metrics=m, sample="in_sample", note=NOTE)


def summ(z):
    """z: [(日期, R)]"""
    return {k: dict(n=len(q), R=round(float(np.mean(q)), 4), p=round(boot(q), 4)) for k, f in CUTS.items() if len(q := [r for d, r in z if f(d)]) > 5}


def ok(c, wd=(4,)):
    return [r for r in run(c, wd) if r["ok"]]


def robust():
    a = [r for r in ok(BASE) if r["d"] >= Y23]
    R, y = np.array([r["R"] for r in a]), np.array([r["d"].year for r in a])
    print("分块×种子", {b: [round(boot(R, b, seed=s), 4) for s in range(5)] for b in (1, 2, 4, 8, 13)})
    o = np.argsort(R)
    for k in (1, 2, 3, 5):
        print("去最好", k, f3(R[np.sort(o[:-k])]))
    for q in range(2023, 2027):
        print("去掉", q, f3(R[y != q]))


def cost():
    for lab, u in {"全程统一让价": dict(h_dir=1.0), "全程不看方向并统一让价": dict(nodir=True), "全程都不让价（有方向按吃单方向）": dict(rel=0.0, flat=0.0), "全程不看方向、都不让价": dict(nodir=True, rel=0.0, flat=0.0), "窗口2小时": dict(win=2)}.items():
        m = summ([(r["d"], r["R"]) for r in ok(BASE | u)])
        rec(lab, BASE | u, m)
        print(lab, m)


@cache
def marks():
    z = defaultdict(list)
    x = lake.scan("d10_drb_opt_trades").filter(pl.col("ts").dt.hour().is_between(14, 15)).select("ts", "instrument_name", "mark_price").sort("ts").collect()
    for t, n, m in x.iter_rows():
        z[t.date(), n].append((t, m))
    return z


def mark_iv(P, k, cp):
    at = P["at"]
    for n, kk, _, _ in sorted((x for x in P["L"] if x[2] == cp), key=lambda x: abs(x[1] - k)):
        for t, m in reversed(marks().get((P["d"], n), ())):
            if at - dt.timedelta(hours=2) <= t < at and (v := iv(m, px(t), kk, (P["e"] - t).total_seconds() / YR, cp)):
                return v
    return P["v"]


@cache
def legs0(d, src):
    """四条腿 16:00 的理论价（不扣成本）。src = trade 用成交反推，mark 用成交记录里的标记价反推。"""
    P = pick(d, BASE)
    if P is None:
        return None
    a, b = P["at"] - dt.timedelta(hours=2), P["at"] - dt.timedelta(minutes=1)
    return P, [bs(P["s"], k, P["T"], side_iv(fills("d2"), d, P, k, cp, a, b) if src == "trade" else mark_iv(P, k, cp), cp)[0] for _, k, cp, _ in P["legs"]]


def one(d, src, ss, bb, fees=True):
    z = legs0(d, src)
    if z is None:
        return None
    P, q = z
    S, cr, fe, pay = deliv()[P["e"]], 0.0, 0.0, 0.0
    for (_, k, cp, side), p in zip(P["legs"], q, strict=True):
        p = max(p - ss, 0.0) if side < 0 else p + bb
        u = max(cp * (S - k), 0.0)
        cr -= side * p
        fe += fee(p)
        pay += side * u
        if P["e"].weekday() == 4 and u > 0:
            fe += min(0.00015, 0.125 * u / S)
    if not fees:
        fe = 0.0
    K = [x[1] for x in P["legs"]]
    return ((cr - fe) * S + pay) / (max(abs(K[1] - K[0]), abs(K[3] - K[2])) - (cr - fe) * P["s"])


def book():
    for src, a, cs in (("trade", dt.date(2020, 2, 3), ((0.0005, 0.0002), (0.0007, 0.0005), (0.0008, 0.0002), (0.0005, 0.0005))), ("mark", TR0, ((0.0005, 0.0002), (0.0008, 0.0002), (0.0007, 0.0005)))):
        for ss, bb in cs:
            m = {}
            for w, wd in (("周五", (4,)), ("平日", (0, 1, 2, 3))):
                m[w] = summ([(d, r) for d in days(wd, a) if (r := one(d, src, ss, bb)) is not None])
            rec(f"16:00 {src} 卖-{ss} 买+{bb}", dict(src=src, ss=ss, bb=bb), m)
            print(src, ss, bb, {k: v for k, v in m["周五"].items()}, "平日", {k: v["R"] for k, v in m["平日"].items()})


def daily():
    for fees in (True, False):
        m = {w: summ([(d, r) for d in days(wd) if (r := one(d, "trade", 0.0, 0.0, fees)) is not None]) for w, wd in (("周五", (4,)), ("平日", (0, 1, 2, 3)))}
        rec("16:00 不让价" + ("" if fees else " 也不收手续费"), dict(src="trade", ss=0, bb=0, fees=fees), m)
        print("收手续费" if fees else "零成本", m)


def segs():
    """主口径不让价时的平日；2023 年起拆成"让价段"和"不让价段"。"""
    c = BASE | dict(rel=0.0, flat=0.0)
    m = summ([(r["d"], r["R"]) for r in ok(c, (0, 1, 2, 3))])
    rec("主口径不让价 周一到周四", c, m)
    print("主口径不让价 平日", m)
    for lab, u in (("主口径", {}), ("不让价", dict(rel=0.0, flat=0.0))):
        a = [r for r in ok(BASE | u) if r["d"] >= Y23]
        print(lab, "2023～2024-11-21", f3([r["R"] for r in a if r["d"] < TR0]), "2024-11-22 起", f3([r["R"] for r in a if r["d"] >= TR0]))


def gap():
    a = ok(BASE)
    for k in ("全段", "20-22", "23+", "发表后"):
        for lo, hi in ((0, 60), (60, 120), (120, 241)):
            q = [r for r in a if CUTS[k](r["d"]) and lo <= r["gap"] < hi]
            m = [one(r["d"], "trade", 0.0005, 0.0002) for r in q]
            print(k, lo, hi, f3([r["R"] for r in q]), "| 同一批周末 16:00 同时定价", f3(m), "| 占名义宽", round(np.mean([r["w"] for r in q]), 3))
    x, y = np.array([r["gap"] for r in a]), np.array([r["R"] for r in a])
    rng = np.random.default_rng(0)
    d = y[x >= 120].mean() - y[x < 60].mean()
    z = [s[x >= 120].mean() - s[x < 60].mean() for s in (rng.permutation(y) for _ in range(10000))]
    print("中位时间差", np.median(x), "长减短", round(d, 3), "双侧置换 p", np.mean(np.abs(z) >= abs(d)))


def spread():
    e = {n: (k, cp, x) for n, (k, cp, x) in inst()[1].items()}
    q = lake.scan("d10_tardis_drb_quotes").sort("ts").collect()
    print("总天数", q["ts"].dt.date().unique().sort().to_list(), q.columns)
    last = q.group_by("instrument_name", pl.col("ts").dt.date().alias("d")).last()
    z = defaultdict(list)
    for r in last.iter_rows(named=True):
        n, t = r["instrument_name"], r["ts"]
        if n not in e or not r["ask_price"]:
            continue
        k, cp, x = e[n]
        T = (x - t).total_seconds()
        s = px(t)
        if not s or not 0 < T <= 72 * 3600 or (k - s) * cp <= 0:
            continue
        dl = abs(bs(s, k, T / YR, rvol(t - dt.timedelta(30), t), cp)[1])
        if dl > 0.02:
            leg = "卖出腿" if dl > 0.2 else "保护腿"
            z[leg].append((str(r["d"]), (r["ask_price"] - (r["bid_price"] or 0)) / 2, not r["bid_price"]))
    for leg, v in z.items():
        h = np.array([a[1] for a in v])
        print(leg, "n", len(v), "天", sorted({a[0] for a in v}), "半价差均值", h.mean().round(6), "中位", np.median(h).round(6), "无买价", sum(a[2] for a in v), {d: round(float(np.mean([a[1] for a in v if a[0] == d])), 6) for d in sorted({a[0] for a in v})})


def size():
    x = lake.scan("d10_drb_opt_trades").filter(~pl.col("block") & ~pl.col("combo")).select("ts", "instrument_name", "direction", "amount").collect()
    am = {}
    for t, n, dr, q in x.iter_rows():
        am.setdefault((t, n, dr), q)
    z = []
    for r in ok(BASE):
        if r["d"] < TR0:
            continue
        P = pick(r["d"], BASE)
        for n, _, _, side in P["legs"]:
            f = take(fills("d2"), r["d"], n, side, P["at"], P["at"] + dt.timedelta(hours=4))
            z.append((am[f[0], n, "sell" if side < 0 else "buy"], 0.03 * CAP / r["ml"]))
    z = np.array(z)
    print("n", len(z), "成交量中位", np.median(z[:, 0]), "所需中位", np.median(z[:, 1]).round(2), "小于所需", (z[:, 0] < z[:, 1]).mean().round(3))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        print("##", a)
        globals()[a]()
