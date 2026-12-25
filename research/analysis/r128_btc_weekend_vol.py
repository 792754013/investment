"""D57 BTC 周末卖波动率 + M4 用真实成交价重做（方案 docs/research/deep10/D57-plan.md）。

用法：python research/analysis/r128_btc_weekend_vol.py fill|calib|m4_fill|main|grid|lots|m4|post|post_px|post_m4|post_rob|show
  fill、calib、m4_fill 只看成交有没有、价差多大，不算损益（写方案前可以跑）；其余在方案登记之后才跑。
价格单位 BTC / 每 1 BTC 名义；损益换算成美元。
"""

import datetime as dt
import math
import sys
from collections import defaultdict
from functools import cache
from statistics import NormalDist, median

import numpy as np
import polars as pl

from lab import lake, trials

N = NormalDist().cdf
EXP = "deep10_d57"
TR0 = dt.date(2024, 11, 22)  # 从这天起有吃单方向
END = dt.datetime(2026, 5, 1, tzinfo=dt.UTC)
CAP = 300_000 / 7.1  # 30 万元折美元
YR = 365 * 86400
FEE, FEE_CAP, DLV = 0.0003, 0.125, 0.00015


def H(d, h):
    return dt.datetime(d.year, d.month, d.day, tzinfo=dt.UTC) + dt.timedelta(hours=h)


def bs(s, k, t, v, cp):
    """返回（BTC 价格, delta）。t 单位年，不计利率。"""
    if t <= 0:
        return max(cp * (s - k), 0) / s, float(cp * (s - k) > 0) * cp
    a = v * math.sqrt(t)
    d1 = math.log(s / k) / a + a / 2
    return cp * (N(cp * d1) - k / s * N(cp * (d1 - a))), cp * N(cp * d1)


def iv(p, s, k, t, cp):
    if p <= bs(s, k, t, 0.02, cp)[0] or p >= bs(s, k, t, 6.0, cp)[0]:
        return None
    lo, hi = 0.02, 6.0
    for _ in range(40):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if bs(s, k, t, m, cp)[0] < p else (lo, m)
    return (lo + hi) / 2


@cache
def perp():
    x = lake.scan("d10_drb_perp_1m").select("ts", "open", "close").sort("ts").collect()
    return x["ts"].dt.epoch("s").to_numpy() // 60, x["open"].to_numpy(), x["close"].to_numpy()


def px(t):
    """t 所在分钟的永续开盘价（缺分钟用前一根收盘）。"""
    m, o, c = perp()
    q = int(t.timestamp()) // 60
    i = int(np.searchsorted(m, q))
    if i < len(m) and m[i] == q:
        return float(o[i])
    return float(c[i - 1]) if i > 0 and q - m[i - 1] <= 60 else None


@cache
def rv_hour():
    m, o, _ = perp()
    s = m % 60 == 0
    return m[s] // 60, np.log(o[s])


def rvol(t0, t1):
    h, lp = rv_hour()
    a, b = np.searchsorted(h, [int(t0.timestamp()) // 3600, int(t1.timestamp()) // 3600])
    r = np.diff(lp[a:b + 1])
    return float(np.sqrt((r**2).mean() * 8760)) if len(r) > 5 else None


@cache
def deliv():
    return dict(lake.scan("d10_drb_delivery").select("ts", "delivery_price").collect().iter_rows())


@cache
def inst():
    by, info = defaultdict(list), {}
    x = lake.scan("d10_drb_inst").filter(pl.col("expiry") >= H(dt.date(2020, 1, 1), 0)).select("instrument_name", "strike", "option_type", "expiry", "created").collect()
    for n, k, o, e, c in x.iter_rows():
        cp = 1 if o == "call" else -1
        by[e].append((n, k, cp, c))
        info[n] = (k, cp, e)
    return by, info


@cache
def fills(kind):
    """{(日期, 合约): [(时间, 最低, 最高, 方向)]}。kind = d2（两日）或 m（约 30 天）。方向 None = 不知道。"""
    info, out = inst()[1], defaultdict(list)
    b = lake.scan("d10_drb_opt_bars_1m" if kind == "d2" else "d10_drb_opt_bars30_1m").select("ts", "instrument_name", "low", "high").sort("ts").collect()
    for t, n, lo, hi in b.iter_rows():
        if t.date() < TR0:
            out[t.date(), n].append((t, lo, hi, None))
    x = lake.scan("d10_drb_opt_trades").filter(~pl.col("block") & ~pl.col("combo")).select("ts", "instrument_name", "price", "direction").sort("ts").collect()
    for t, n, p, d in x.iter_rows():
        if n in info and (kind == "m" and 19 < (info[n][2] - t).days < 46 or kind == "d2" and info[n][2] == H(t.date(), 56)):
            out[t.date(), n].append((t, p, p, d))
    return out


def hair(p, rel=0.05, flat=0.0005):
    return max(flat, rel * p)


def take(F, d, n, side, t0, t1, h=hair, h_dir=0.0, nodir=False):
    """在 [t0, t1) 里第一笔能成交的价。side = -1 卖、+1 买。返回（时间, 价）或 None。"""
    for t, lo, hi, dr in F.get((d, n), ()):
        if t < t0:
            continue
        if t >= t1:
            return None
        p = lo if side < 0 else hi
        if dr is None or nodir:
            return t, max(p + side * h(p), 0.0)
        if (dr == "sell") == (side < 0):
            return t, max(p + side * h_dir * h(p), 0.0)
    return None


def fee(p):
    return min(FEE, FEE_CAP * p)


def atm_iv(F, d, e, L, at):
    """16:00 以前两小时同到期、离现价 3% 以内的成交反推的隐含波动率中位数；不足 3 个用过去 30 天实现波动率。"""
    v = []
    for n, k, cp, _ in L:
        for t, lo, hi, _ in F.get((d, n), ()):
            if t >= at - dt.timedelta(minutes=1):  # 分钟线到 16:00 才走完
                break
            s = px(t)
            if s and abs(k / s - 1) < 0.03:
                x = iv((lo + hi) / 2, s, k, (e - t).total_seconds() / YR, cp)
                if x:
                    v.append(x)
    return (median(v), "opt") if len(v) >= 3 else (rvol(at - dt.timedelta(30), at), "rv")


def pick(d, cfg):
    """16:00 选四条腿，只用 16:00 以前的信息。"""
    F, by = fills("d2"), inst()[0]
    at = H(d, cfg["hour"])
    e = H(d, 56)
    s = px(at)
    L = [x for x in by.get(e, ()) if x[3] < at]
    if not L or s is None or e not in deliv():
        return None
    v, src = atm_iv(F, d, e, L, at)
    T = (e - at).total_seconds() / YR
    legs = []
    for cp in (1, -1):
        c = [(n, k, abs(bs(s, k, T, v, cp)[1])) for n, k, o, _ in L if o == cp and (k - s) * cp > 0]
        if len(c) < 2:
            return None
        a = min(c, key=lambda x: abs(x[2] - cfg["ds"]))
        legs.append((a[0], a[1], cp, -1))
        if cfg["dw"]:
            w = [x for x in c if (x[1] - a[1]) * cp > 0]
            if not w:
                return None
            b = min(w, key=lambda x: abs(x[2] - cfg["dw"]))
            legs.append((b[0], b[1], cp, 1))
    return dict(d=d, at=at, e=e, s=s, v=v, src=src, T=T, legs=legs, L=L)


BASE = dict(late=False, model=False, extra=0.0, hour=16, ds=0.35, dw=0.08, win=4, rel=0.05, flat=0.0005, h_dir=0.0, nodir=False, impute=False, combo=False, filt=False)


def side_iv(F, d, P, k, cp, t0, t1):
    """补价用：同侧、行权价最近的有成交合约的隐含波动率；先用 16:00 以前的成交，没有才用以后的。"""
    z, at = [], P["at"]
    for n, kk, o, _ in P["L"]:
        if o != cp or (kk - P["s"]) * cp < -0.02 * P["s"]:
            continue
        for t, lo, hi, _ in F.get((d, n), ()):
            if t0 <= t < t1:
                x = iv((lo + hi) / 2, px(t), kk, (P["e"] - t).total_seconds() / YR, cp)
                if x:
                    z.append((t >= at, abs(kk - k), abs((t - at).total_seconds()), x))
    return min(z)[3] if z else P["v"]


def trade(d, cfg):
    """一笔铁鹰。返回 dict；missing 表示哪条腿没成交。"""
    P = pick(d, cfg)
    if P is None:
        return None
    F, t1 = fills("d2"), P["at"] + dt.timedelta(hours=cfg["win"])

    def h(p):
        return hair(p, cfg["rel"], cfg["flat"])
    got, miss = [], []
    for n, k, cp, side in P["legs"]:
        if cfg["model"]:  # 事后：四条腿都在 16:00 按此前两小时的隐含波动率定价
            p = bs(P["s"], k, P["T"], side_iv(F, d, P, k, cp, P["at"] - dt.timedelta(hours=2), P["at"] - dt.timedelta(minutes=1)), cp)[0]
            got.append((P["at"], max(p + side * h(p), 0.0001 if side > 0 else 0.0)))
            continue
        f = take(F, d, n, side, P["at"], t1, h, cfg["h_dir"], cfg["nodir"])
        if f is None:
            miss.append(side)
            if cfg["impute"]:
                q = t1 if cfg["late"] else P["at"]  # 事后：late = 等到窗口结束才按当时现价补，不含未来信息
                p = bs(px(q), k, (P["e"] - q).total_seconds() / YR, side_iv(F, d, P, k, cp, P["at"] - dt.timedelta(hours=2), P["at"] + dt.timedelta(hours=4)), cp)[0]
                f = (q, max(p + side * h(p), 0.0001 if side > 0 else 0.0))
        got.append(f)
    r = dict(d=d, wd=d.weekday(), miss=len(miss), miss_sell=miss.count(-1), src=P["src"], v=P["v"], s=P["s"], legs=P["legs"])
    if any(g is None for g in got):
        return r | dict(ok=False)
    got = [(t, max(p + side * cfg["extra"], 0.0)) for (t, p), (*_, side) in zip(got, P["legs"], strict=True)]
    S = deliv()[P["e"]]
    cr = sum(-side * f[1] for (_, _, _, side), f in zip(P["legs"], got, strict=True))
    fs = [(side, fee(f[1])) for (_, _, _, side), f in zip(P["legs"], got, strict=True)]
    fe = sum(x for _, x in fs)
    if cfg["combo"] and cfg["dw"]:
        fe = max(sum(x for z, x in fs if z == q) for q in (1, -1))
    pay = 0.0
    for _, k, cp, side in P["legs"]:
        u = max(cp * (S - k), 0.0)
        pay += side * u
        if P["e"].weekday() == 4 and u > 0:  # 周五到期不是日期权，收交割费
            fe += min(DLV, FEE_CAP * u / S)
    pnl = (cr - fe) * S + pay  # 币本位权利金留到结算时按结算价折美元
    if cfg["dw"]:
        w = max(abs(P["legs"][1][1] - P["legs"][0][1]), abs(P["legs"][3][1] - P["legs"][2][1]))
    else:
        w = 0.2 * P["s"]
    ml = w - (cr - fe) * P["s"]
    gap = max(f[0] for f in got) - min(f[0] for f in got)
    return r | dict(ok=True, S=S, cr=cr, fe=fe, pay=pay, pnl=pnl, bp=pnl / P["s"], ml=ml, R=pnl / ml, prem=cr * P["s"], gap=gap.total_seconds() / 60, w=w / P["s"], px=[f[1] for f in got])


def days(wd=range(5), a=dt.date(2020, 2, 3)):
    b = dt.date(2026, 4, 28)  # 到期日不晚于 4-30
    while a <= b:
        if a.weekday() in wd:
            yield a
        a += dt.timedelta(1)


def boot(x, block=4, n=10000, seed=0):
    """均值 > 0 的单侧 p：去均值后循环分块重抽样。"""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 12:
        return float("nan")
    rng, T = np.random.default_rng(seed), len(x)
    m = math.ceil(T / block)
    idx = (rng.integers(0, T, (n, m))[:, :, None] + np.arange(block)).reshape(n, -1)[:, :T] % T
    return float(((x - x.mean())[idx].mean(1) >= x.mean()).mean())


def seg(d):
    return "20-22" if d.year < 2023 else "23+"


def fill():
    for lab, c in {"主（窗口4小时）": BASE, "窗口2小时": BASE | {"win": 2}, "无保护腿": BASE | {"dw": 0}}.items():
        z = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
        for d in days():
            r = trade_fill_only(d, c)
            g = ("dir" if d >= TR0 else str(d.year), "五" if d.weekday() == 4 else "一~四")
            z[g][0] += 1
            if r is None:
                z[g][1] += 1
                continue
            z[g][2] += r[0] == 0
            z[g][3] += r[1] > 0
            z[g][4] += r[0] - r[1] > 0
            z[g][5] += r[2] == "rv"
        print(lab, "分组: [天数, 无合约, 四腿全成交, 卖腿缺, 保护腿缺, 波动率用rv]")
        for g in sorted(z):
            print("  ", g, z[g], f"成交率 {z[g][2] / z[g][0]:.0%}")


def trade_fill_only(d, cfg):
    P = pick(d, cfg)
    if P is None:
        return None
    m = [side for n, k, cp, side in P["legs"] if take(fills("d2"), d, n, side, P["at"], P["at"] + dt.timedelta(hours=cfg["win"])) is None]
    return len(m), m.count(-1), P["src"]


def calib():
    """有方向的样本里：不看方向取第一笔再让价，和真正的吃单价比，差多少。只比价格，不算损益。"""
    F = fills("d2")
    for side in (-1, 1):
        for rel in (0.0, 0.05):
            z = []
            for d in days(a=TR0):
                P = pick(d, BASE)
                if P is None:
                    continue
                for n, _, _, s in P["legs"]:
                    if s == side:
                        t1 = P["at"] + dt.timedelta(hours=BASE["win"])
                        a = take(F, d, n, s, P["at"], t1)
                        b = take(F, d, n, s, P["at"], t1, h=(lambda p: 0.0) if rel == 0 else hair, nodir=True)
                        if a and b:
                            z.append((a[1], b[1]))
            z = np.array(z)
            print("卖" if side < 0 else "买", "让价" if rel else "不让价", "n", len(z), "真实吃单价均值", z[:, 0].mean().round(5), "近似价均值", z[:, 1].mean().round(5), "近似对我不利", (side * (z[:, 1] - z[:, 0])).mean().round(6))


MB = dict(rel=0.01, flat=0.0005, h_dir=0.0, hc=0.0005, alt=False, win=6, exp=30)


def hair_m(c):
    return lambda p: hair(p, c["rel"], c["flat"])


def m4_pick(d, cfg):
    """周五 16:00：到期日最接近 30 天、行权价最接近永续价的跨式。返回两条腿的成交。"""
    by, at = inst()[0], H(d, 16)
    s = px(at)
    c = [e for e, L in by.items() if 20 <= (e - at).total_seconds() / 86400 <= 45 and any(x[3] < at for x in L)]
    if not c or s is None:
        return None
    e = min(c, key=lambda e: abs((e - at).total_seconds() / 86400 - cfg["exp"]))
    if e not in deliv():
        return None
    ks = defaultdict(dict)
    for n, k, cp, cr in by[e]:
        if cr < at:
            ks[k][cp] = n
    ks = sorted((k for k in ks if len(ks[k]) == 2), key=lambda k: abs(k - s))[:4 if cfg["alt"] else 1]
    F, t1 = fills("m"), at + dt.timedelta(hours=cfg["win"])
    names = {(k, cp): n for n, k, cp, _ in by[e]}
    for k in ks:
        f = {cp: take(F, d, names[k, cp], -1, at, t1, hair_m(cfg), cfg["h_dir"]) for cp in (1, -1)}
        if all(f.values()):
            return dict(d=d, e=e, k=k, s=s, f=f)
    return dict(d=d, e=e, k=ks[0], s=s, f=None)


def m4_fill():
    for lab, c in {"最近行权价": MB, "4 个里取有成交的": MB | {"alt": True}}.items():
        z = defaultdict(lambda: [0, 0, 0])
        for d in days((4,), dt.date(2020, 2, 7)):
            if d > dt.date(2026, 4, 1):
                break
            r = m4_pick(d, c)
            q = z["dir" if d >= TR0 else d.year]
            q[0] += 1
            q[1] += r is None
            q[2] += bool(r and r["f"])
        print(lab, {str(k): v for k, v in z.items()})


Y23, PUB = dt.date(2023, 1, 1), dt.date(2025, 6, 1)


def wk_rv(d):
    return rvol(H(d, 16), H(d, 56))


def run(cfg, wd=(4,)):
    out = []
    for d in days(wd):
        if cfg["filt"]:
            P = pick(d, cfg)
            w = [wk_rv(d - dt.timedelta(7 * i)) for i in range(1, 9)]
            if P and P["v"] < np.mean([x for x in w if x]):
                continue
        r = trade(d, cfg)
        if r:
            out.append(r)
    return out


def stat(rs, n_weeks=None):
    x = [r for r in rs if r["ok"]]
    if len(x) < 5:
        return dict(n=len(x))
    R = np.array([r["R"] for r in x])
    y = np.array([r["d"].year for r in x])
    yrs = {int(a): round(float(R[y == a].sum()), 2) for a in np.unique(y)}
    best = max(yrs, key=yrs.get)
    eq = np.cumprod(1 + 0.03 * R)
    span = ((x[-1]["d"] - x[0]["d"]).days + 7) / 365.25
    return dict(n=len(x), R=round(R.mean(), 4), sd=round(R.std(ddof=1), 3), p=round(boot(R), 4), win=round((R > 0).mean(), 3), bp=round(1e4 * np.mean([r["bp"] for r in x]), 2),
                gross_bp=round(1e4 * np.mean([(r["cr"] * r["S"] + r["pay"]) / r["s"] for r in x]), 2), prem_bp=round(1e4 * np.mean([r["prem"] / r["s"] for r in x]), 1), fee_bp=round(1e4 * np.mean([r["fe"] for r in x]), 1),
                ml_bp=round(1e4 * np.mean([r["ml"] / r["s"] for r in x])), sumR=round(R.sum(), 2), ex5=round(np.sort(R)[:-5].sum(), 2), exbest=round(R[y != best].sum(), 2), best=best,
                worst=round(R.min(), 2), worst_d=str(x[int(R.argmin())]["d"]), dd=round(float((1 - eq / np.maximum.accumulate(np.r_[1, eq])[1:]).max()), 3), yuan=round(300000 * 0.03 * R.sum() / span), years=yrs)


CUTS = {"全段": lambda d: True, "20-22": lambda d: d < Y23, "23+": lambda d: d >= Y23, "发表后": lambda d: d >= PUB, "有方向": lambda d: d >= TR0}


def report(lab, cfg, wd=(4,), show=True):
    rs = run(cfg, wd)
    m = {k: stat([r for r in rs if f(r["d"])]) for k, f in CUTS.items()}
    m["skip"] = {k: round(1 - np.mean([r["ok"] for r in rs if f(r["d"])]), 3) for k, f in CUTS.items()}
    trials.record(EXP, variant=lab, params=cfg | {"wd": list(wd)}, metrics=m, sample="in_sample")
    if show:
        print("==", lab)
        for k in CUTS:
            print("  ", k, "跳过", m["skip"][k], m[k])
    return rs, m


def pair(a, b):
    """同一周：周五 R − 其他四天 R 均值。"""
    o = defaultdict(list)
    for r in b:
        if r["ok"]:
            o[r["d"].isocalendar()[:2]].append(r["R"])
    z = [(r["d"], r["R"] - np.mean(o[r["d"].isocalendar()[:2]])) for r in a if r["ok"] and o.get(r["d"].isocalendar()[:2])]
    return {k: dict(n=len(q), diff=round(float(np.mean(q)), 4), p=round(boot(q), 4)) for k, f in CUTS.items() if (q := [v for d, v in z if f(d)])}


def main():
    for lab, c in {"主口径": BASE, "补价口径": BASE | {"impute": True}}.items():
        a, _ = report(lab, c)
        b, _ = report(lab + " 周一到周四", c, (0, 1, 2, 3))
        q = pair(a, b)
        trials.record(EXP, variant=lab + " 周五减平日", params=c, metrics=q, sample="in_sample")
        print("  周五减平日", q)
        for w in range(4):
            print("   周", w + 1, {k: stat([r for r in b if r["wd"] == w and f(r["d"])]).get("R") for k, f in CUTS.items()})


def lots():
    for lab, c in {"主口径": BASE, "补价口径": BASE | {"impute": True}}.items():
        x = [r for r in run(c) if r["ok"]]
        for k, f in CUTS.items():
            u = [(math.floor(0.03 * CAP / r["ml"] * 10) / 10, r) for r in x if f(r["d"])]
            print(lab, k, "取整后每年元", round(7.1 * sum(q * r["pnl"] for q, r in u) / ((u[-1][1]["d"] - u[0][1]["d"]).days + 7) * 365.25), "份数中位", median(q for q, _ in u), "做不了", sum(q < 0.1 for q, _ in u))


GRID = {"不让价": dict(rel=0.0, flat=0.0), "半档让价": dict(rel=0.025, flat=0.00025), "有方向段也让价": dict(h_dir=1.0), "全程不看方向": dict(nodir=True), "窗口2小时": dict(win=2),
        "卖delta0.25": dict(ds=0.25), "卖delta0.50": dict(ds=0.5), "保护delta0.05": dict(dw=0.05), "保护delta0.15": dict(dw=0.15), "无保护腿": dict(dw=0),
        "15点": dict(hour=15), "17点": dict(hour=17, win=3), "组合减免": dict(combo=True), "隐含波动过滤": dict(filt=True)}


def grid():
    for imp in (False, True):
        for lab, u in GRID.items():
            _, m = report(lab + (" 补价" if imp else ""), BASE | {"impute": imp} | u, show=False)
            print(f"{lab + (' 补价' if imp else ''):<14}", " | ".join(f"{k} n{m[k]['n']} R{m[k].get('R')} p{m[k].get('p')} bp{m[k].get('bp')}" for k in CUTS))


@cache
def fund():
    x = lake.scan("bn_swap_fund").filter(pl.col("inst_id") == "BTCUSDT").select("ts", "funding_rate").sort("ts").collect()
    return x["ts"].dt.epoch("s").to_numpy(), np.r_[0, np.cumsum(x["funding_rate"].to_numpy())]


@cache
def dvol():
    return dict(lake.scan("d10_drb_dvol_1h").select("ts", "close").collect().iter_rows())


def m4_book(legs, e, cfg, S=None, hh=8):
    """legs = [(成交时刻, 价, 行权价, 看涨1/看跌-1)]，各卖 1 份；永续每天 hh 点按合计 delta 调仓，持有到结算。返回美元损益和各腿波动率。

    cfg["net"] = False 时两条腿各自对冲、各自收费（第一次计算用的口径，重复收了相互抵消的部分）。
    """
    S = S or deliv()[e]
    ft, fc = fund()
    pnl, vs, tr = 0.0, [], []
    for t0, p, k, cp in legs:
        s0 = px(t0)
        v = iv(p, s0, k, (e - t0).total_seconds() / YR, cp) or 0.6
        u = max(cp * (S - k), 0)
        pnl += (p - fee(p)) * s0 - u - min(DLV * S, FEE_CAP * u)
        vs.append(v)
    ts = {t0 for t0, *_ in legs}
    t = H(min(ts).date(), hh)
    while t < e:
        if t > min(ts):
            ts.add(t)
        t += dt.timedelta(1)
    ts = sorted(ts)
    pos = np.zeros(len(legs))
    for i, t in enumerate(ts):
        s = px(t)
        q = np.array([bs(s, k, (e - t).total_seconds() / YR, v, cp)[1] if t >= t0 else 0.0 for (t0, _, k, cp), v in zip(legs, vs, strict=True)])
        nx = ts[i + 1] if i + 1 < len(ts) else e
        s1 = px(nx) if nx < e else S
        chg = abs((q - pos).sum()) if cfg.get("net", True) else np.abs(q - pos).sum()
        pnl += q.sum() * (s1 - s) - cfg["hc"] * chg * s
        if cfg.get("fund", True):
            a, b = np.searchsorted(ft, [t.timestamp(), nx.timestamp()], side="right")
            pnl -= q.sum() * s * (fc[b] - fc[a])
        pos = q
    return pnl - cfg["hc"] * (abs(pos.sum()) if cfg.get("net", True) else np.abs(pos).sum()) * S, vs


def m4_run(cfg, price="real"):
    out = []
    for d in days((4,), dt.date(2020, 2, 7)):
        if d > dt.date(2026, 4, 1):
            break
        r = m4_pick(d, cfg)
        if not r or not r["f"]:
            continue
        at, legs = H(d, 16), []
        dv = dvol().get(H(d, 15))
        if price != "real" and dv is None:
            continue
        pr = 0.0
        for cp in (1, -1):
            t0, p = r["f"][cp]
            if price != "real":
                p = bs(px(t0), r["k"], (r["e"] - t0).total_seconds() / YR, dv / 100 - price, cp)[0]
            legs.append((t0, p, r["k"], cp))
            pr += p
        x, vs = m4_book(legs, r["e"], cfg)
        gap = [v * 100 - dv if dv else np.nan for v in vs]
        out.append((d, x / r["s"], (r["e"] - at).total_seconds() / 86400, float(np.mean(gap)), pr))
    return out


def m4_stat(z):
    x, T = np.array([a[1] for a in z]), np.mean([a[2] for a in z])
    y = np.array([a[0].year for a in z])
    return dict(n=len(x), per=round(x.mean(), 5), ann=round(x.mean() * 365 / T, 4), p=round(boot(x, 9), 4), win=round((x > 0).mean(), 3), worst=round(x.min(), 4), worst_d=str(z[int(x.argmin())][0]),
                sd=round(x.std(ddof=1), 4), iv_gap=round(float(np.nanmean([a[3] for a in z])), 2), prem=round(float(np.mean([a[4] for a in z])), 4), years={int(a): round(x[y == a].mean(), 4) for a in np.unique(y)})


def m4():
    c0 = dt.date(2021, 3, 26)
    M = MB | {"alt": True}
    for lab, (c, pr) in {"真实价 主": (M, "real"), "同批 DVOL-3点": (M, 0.03), "同批 DVOL-0": (M, 0.0), "真实价 让价5%": (M | {"rel": 0.05}, "real"), "真实价 不让价": (M | {"rel": 0.0, "flat": 0.0}, "real"),
                         "真实价 最近行权价": (MB, "real"), "真实价 对冲15bp": (M | {"hc": 0.0015}, "real"), "真实价 不计资金费": (M | {"fund": False}, "real"), "真实价 21天": (M | {"exp": 21}, "real"),
                         "同批 DVOL-3点 对冲15bp": (M | {"hc": 0.0015}, 0.03), "两腿分开对冲（首次口径）": (M | {"net": False}, "real")}.items():
        z = m4_run(c, pr)
        m = {k: m4_stat(q) for k, f in {"全段": lambda d: True, "21-03起": lambda d: d >= c0, "21-03~22": lambda d: c0 <= d < Y23, "20-22": lambda d: d < Y23, "23+": lambda d: d >= Y23, "有方向": lambda d: d >= TR0}.items() if (q := [a for a in z if f(a[0])])}
        trials.record(EXP, variant="M4 净额对冲 " + lab, params=c | {"price": pr}, metrics=m, sample="in_sample")
        print("== M4", lab)
        for k, v in m.items():
            print("  ", k, v)


def post():
    """事后检查，看过主结果后加做。"""
    X = {"事后 缺腿等到窗口末再补": dict(impute=True, late=True), "事后 全部按16点前波动率定价": dict(model=True), "事后 同上 半档让价": dict(model=True, rel=0.025, flat=0.00025), "事后 同上 不让价": dict(model=True, rel=0.0, flat=0.0)}
    X |= {f"事后 每腿再让{e}": dict(extra=e) for e in (0.0001, 0.0002, 0.0003, 0.0005)}
    X |= {f"事后 每腿再让{e} 缺腿窗口末补": dict(extra=e, impute=True, late=True) for e in (0.0002, 0.0003, 0.0005)}
    for lab, u in X.items():
        a, _ = report(lab, BASE | u, show=False)
        q = None
        if "每腿" not in lab:
            q = pair(a, report(lab + " 周一到周四", BASE | u, (0, 1, 2, 3), show=False)[0])
        m = {k: stat([r for r in a if f(r["d"])]) for k, f in CUTS.items()}
        print(f"{lab:<18}", " | ".join(f"{k} n{m[k]['n']} R{m[k]['R']:.3f} p{m[k]['p']:.4f} bp{m[k]['bp']:.1f} 元{m[k]['yuan']}" for k in CUTS), {k: (float(v["diff"]), v["p"]) for k, v in q.items()} if q else "")


def post_px():
    """成交质量：吃单成交价离标记价多远、一笔有多大；隐含和实现波动率。不算损益。"""
    x = lake.scan("d10_drb_opt_trades").filter(~pl.col("block") & ~pl.col("combo")).collect()
    ix = {(a, b): i for i, (a, b) in enumerate(zip(x["ts"], x["instrument_name"], strict=True))}
    z = defaultdict(list)
    for d in days((4,), TR0):
        P = pick(d, BASE)
        for n, _, _, side in P["legs"]:
            f = take(fills("d2"), d, n, side, P["at"], P["at"] + dt.timedelta(hours=4))
            if f:
                r = x.row(ix[f[0], n], named=True)
                z[side].append((r["price"], r["mark_price"], r["amount"], (f[0] - P["at"]).total_seconds() / 60, r["index_price"] / px(f[0]) - 1))
    for side, v in z.items():
        v = np.array(v)
        e = side * (v[:, 0] - v[:, 1])
        print("卖" if side < 0 else "买", "n", len(v), "价", v[:, 0].mean().round(5), "比标记价差（正=对我不利）均值", e.mean().round(6), "中位", np.median(e).round(6), "数量中位", np.median(v[:, 2]), "<0.7 BTC 占比", (v[:, 2] < 0.7).mean().round(2), "等待分钟中位", np.median(v[:, 3]).round(1), "指数/永续", v[:, 4].mean().round(6))
    for lab, wd in (("周五", (4,)), ("周一到周四", (0, 1, 2, 3))):
        for k, f in CUTS.items():
            q = [(P["v"], rvol(P["at"], P["e"])) for d in days(wd) if f(d) and (P := pick(d, BASE))]
            q = np.array(q)
            print(lab, k, "隐含", (q[:, 0] ** 2).mean() ** 0.5 * 100 // 0.1 / 10, "实现", (q[:, 1] ** 2).mean() ** 0.5 * 100 // 0.1 / 10, "方差比", round((q[:, 1] ** 2).mean() / (q[:, 0] ** 2).mean(), 3), "中位比", round(float(np.median(q[:, 1] / q[:, 0])), 3))


def post_m4():
    """事后：用本脚本的对冲函数照 M4 原口径（周三进场、整 30 天、行权价等于现价、DVOL 定价、0 点调仓）重算，核对代码。"""
    for hair_v, hc in ((0.03, 0.0015), (0.0, 0.0005)):
        for hh, wd, t in ((0, 2, 0), (8, 4, 16), (0, 4, 0)):
            z = []
            for d in days((wd,), dt.date(2023, 1, 1)):
                a, e = H(d, t), H(d, t) + dt.timedelta(30)
                dv = dvol().get(a - dt.timedelta(hours=1))
                if e >= END or dv is None:
                    continue
                s = px(a)
                L = [(a, bs(s, s, 30 / 365, dv / 100 - hair_v, cp)[0], s, cp) for cp in (1, -1)]
                z.append(m4_book(L, e, dict(hc=hc, fund=False), S=px(e), hh=hh)[0] / s)
            z = np.array(z)
            print("DVOL-", hair_v, "对冲", hc, "进场周", wd + 1, t, "点，调仓", hh, "点 n", len(z), "年化", round(z.mean() * 365 / 30, 4), "p", round(boot(z, 9), 4))


def show(k=4):
    """人工核对几笔。"""
    for r in [r for r in run(BASE) if r["ok"]][::60][:k]:
        print({a: b for a, b in r.items() if a != "legs"}, [x[0] for x in r["legs"]])


def post_rob():
    """事后：p 值对分块和种子的敏感、分年周五减平日、连续亏损、DVOL 与平值波动率的差。"""
    for lab, u in {"主口径": {}, "补价窗口末": dict(impute=True, late=True), "16点前定价": dict(model=True)}.items():
        c = BASE | u
        a, b = [r for r in run(c) if r["ok"]], [r for r in run(c, (0, 1, 2, 3)) if r["ok"]]
        for k in ("全段", "23+"):
            R = np.array([r["R"] for r in a if CUTS[k](r["d"])])
            print(lab, k, "p（块1、4、8、13）", [round(boot(R, q, seed=1), 4) for q in (1, 4, 8, 13)], "周夏普年化", round(R.mean() / R.std(ddof=1) * math.sqrt(52 * len(R) / (((a[-1]["d"] if k == "23+" else a[-1]["d"]) - (Y23 if k == "23+" else a[0]["d"])).days / 7)), 2), "最差连续4次", round(np.convolve(R, np.ones(4), "valid").min(), 2), "R<-0.9 次数", int((R < -0.9).sum()))
        print("  分年 周五/平日 R", {y: (round(np.mean([r["R"] for r in a if r["d"].year == y]), 3), round(np.mean([r["R"] for r in b if r["d"].year == y]), 3)) for y in range(2020, 2027)})
    info = inst()[1]
    x = lake.scan("d10_tardis_drb_trades").collect()
    z = defaultdict(list)
    for t, n, dr, p, _ in x.iter_rows():
        if n in info and dr == "sell" and 20 <= (info[n][2] - t).total_seconds() / 86400 <= 45:
            k, cp, e = info[n]
            s, dv = px(t), dvol().get(t.replace(minute=0, second=0, microsecond=0) - dt.timedelta(hours=1))
            if s and dv and abs(k / s - 1) < 0.02:
                v = iv(p, s, k, (e - t).total_seconds() / YR, cp)
                if v:
                    z[t.year, t.date(), cp].append(v * 100 - dv)
    g = defaultdict(list)
    for (y, d, cp), v in z.items():
        g[y].append(np.median(v))
    print("Tardis 每月1日 吃单卖出 平值约30天波动率 − DVOL", {y: (len(v), round(float(np.mean(v)), 1)) for y, v in sorted(g.items())})


if __name__ == "__main__":
    for a in sys.argv[1:]:
        globals()[a]()
