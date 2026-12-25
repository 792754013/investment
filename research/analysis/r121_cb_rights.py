"""D95 可转债原股东优先配售：T-1 收盘买正股、T 日开盘卖，配到的转债在上市首日开盘卖。
方案 docs/research/deep10/D95-plan.md，结论 docs/research/deep10/D95.md。数据只用 2026-05-01 之前。

  round   沪市精确算法的进位门槛：论坛实测 + 股东持股分布模拟（不涉及收益）
  data    事件表和行情拼接、数据核对（不打印收益）
  main    主口径；grid 敏感性；scale 放大口径；late 事后诊断；review 独立复核后补做的事后变体
用法：.venv/Scripts/python.exe research/analysis/r121_cb_rights.py round|data|register|main|grid|scale|ctrl|late|review
"""

import hashlib
import json
import math
import sys
from datetime import date

import numpy as np
import polars as pl

from lab import calendar as C
from lab import lake, trials
from lab.costs import FEES_CB, FEES_STOCK, commission
from lab.paths import REPO_ROOT

EXP = "deep10_d95"
PLAN = REPO_ROOT / "docs/research/deep10/D95-plan.md"
SEAL = date(2026, 5, 1)
CASH = 0.02  # 占用资金的年化机会成本
# 退市后换了代码的券，还原成原来的转债代码和正股代码
FIX = {"404004": ("110072", "600297"), "404002": ("128100", "002503"), "404003": ("128085", "002002"),
       "404001": ("123015", "300297"), "404005": ("123099", "300630")}

# 论坛实测（集思录 352888、517829、310229 等帖，2026-05 以前）：转债、股数、每股配售额（元）、结果
EVID = [("嘉澳转债", 200, 2.522, "部分", "2017-11"), ("苏租转债", 300, 1.674, "多数没配到", "2021-11"),
        ("豪能转债", 400, 1.269, "没配到", "2022-11"), ("众和转债", 500, 1.018, "配到", "2023-07"),
        ("福蓉转债", 600, 0.944, "配到", "2023-07"), ("岱美转债", 700, 0.714, "配到", "2023-07"),
        ("燃23转债", 600, 1.042, "配到", "2023-07"), ("蓝天转债", 400, 1.255, "没配到", "2023-08"),
        ("蓝天转债", 450, 1.255, "没配到", "2023-08"), ("蓝天转债", 500, 1.255, "配到", "2023-08"),
        ("华康转债", 100, 5.554, "部分（约 55%）", "2023-12"), ("合顺转债", 600, 1.071, "部分", "2024-07"),
        ("合顺转债", 1500, 1.071, "尾数没进位", "2024-07"), ("澳弘转债", 150, 4.058, "部分", "2025-12"),
        ("龙建转债", 600, 0.986, "部分（约一半）", "2026-01"), ("龙建转债", 650, 0.986, "配到", "2026-01"),
        ("海天转债", 300, 1.734, "没配到", "2026-02"), ("海天转债", 350, 1.734, "没配到", "2026-02"),
        ("海天转债", 5000, 1.734, "尾数没进位", "2026-02"), ("海天转债", 400, 1.734, "部分", "2026-02"),
        ("祥和转债", 500, 1.201, "没配到", "2026-03"), ("祥和转债", 502, 1.201, "配到", "2026-03")]


def events() -> pl.DataFrame:
    t = lake.scan("d10_cb_terms").collect()
    t = t.with_columns(
        pl.col("SECURITY_CODE").replace({k: v[0] for k, v in FIX.items()}).alias("bond"),
        pl.when(pl.col("SECURITY_CODE").is_in(list(FIX))).then(pl.col("SECURITY_CODE").replace({k: v[1] for k, v in FIX.items()}))
        .otherwise(pl.col("CONVERT_STOCK_CODE")).alias("stk"))
    t = t.with_columns(
        pl.when(pl.col("stk").str.starts_with("60")).then(pl.lit("SH")).when(pl.col("stk").str.starts_with("00")).then(pl.lit("SZ"))
        .otherwise(pl.lit("GEM")).alias("mkt"),
        (pl.when(pl.col("stk").str.starts_with("6")).then(pl.lit("sh")).otherwise(pl.lit("sz")) + pl.col("stk")).alias("code"))
    return t.filter(pl.col("PUBLIC_START_DATE") >= date(2017, 9, 1)).select(
        "bond", "SECURITY_NAME_ABBR", "stk", "code", "mkt", pl.col("PUBLIC_START_DATE").alias("T"),
        pl.col("FIRST_PER_PREPLACING").alias("q"), pl.col("ACTUAL_ISSUE_SCALE").alias("size"),
        pl.col("INITIAL_TRANSFER_PRICE").alias("k")).rename({"SECURITY_NAME_ABBR": "name"}).sort("T", "bond")


def round_study():
    print("论坛实测：尾数（手）和结果")
    for n, sh, q, res, d in sorted(EVID, key=lambda e: (e[1] * e[2] / 1000) % 1):
        print(f"  {(sh * q / 1000) % 1:.3f}  {n} {sh} 股 {res} {d}")
    ev = events().filter((pl.col("mkt") == "SH") & (pl.col("T") >= date(2019, 1, 1)))
    h = lake.scan("cn_holders").select(pl.col("code").alias("stk"), pl.col("ts").dt.date().alias("nd"), "holder_num").collect()
    j = ev.join(h, on="stk", how="left").filter(pl.col("nd") < pl.col("T")).sort("nd").group_by("bond", maintain_order=True).last()
    rng = np.random.default_rng(0)
    for top in (0.4, 0.6):
        for sg in (1.3, 1.7):
            th = []
            for r in j.iter_rows(named=True):
                shares, H = r["size"] * 1e8 / r["q"], int(min(r["holder_num"], 60000))
                scale = r["holder_num"] / H
                mean = shares * (1 - top) / (H * scale)
                x = rng.lognormal(math.log(mean) - sg**2 / 2, sg, H)
                x = np.maximum(100, np.round(x / 100) * 100)
                f = np.round(x * r["q"] / 1000, 3) % 1
                k = int(round(f.sum()))
                th.append(np.sort(f)[::-1][min(k, H - 1)])
            th = np.array(th)
            print(f"模拟 前十大占 {top:.0%}、对数标准差 {sg}：{len(th)} 只，进位门槛 10/50/90 分位 {np.quantile(th, [.1, .5, .9]).round(3)}，> 0.6 的占 {(th > 0.6).mean():.1%}")


_PX = {}


def panel(codes: list[str], start=date(2017, 7, 1)) -> dict:
    """code -> 以日期为键的行情字典（不复权价、乘法因子、成交额）。"""
    out = {}
    for ds in ("cn_stock_1d", "cn_stock_gem_1d"):
        d = (lake.scan(ds).filter(pl.col("code").is_in(codes) & (pl.col("ts").dt.date() >= start))
             .select("code", pl.col("ts").dt.date().alias("d"), "open", "high", "low", "close", "volume", "amount", "turn", "adj").collect())
        for (c,), g in d.group_by(["code"]):
            out.setdefault(c, {}).update({r[1]: r[2:] for r in g.iter_rows()})
    return out


O, H_, L_, CL, V, A, TN, AD = range(8)


def lots_of(n, q, mkt, thr):
    """n 股能配到的面值（元）。沪市按手（1000 元）、尾数 ≥ thr 才算进位；深市按张（100 元）、尾数一律不算。"""
    if mkt == "SZ" or mkt == "SZGEM":
        return math.floor(round(n * q / 100, 6)) * 100
    x = round(n * q / 1000, 3)
    fl = math.floor(x)
    return (fl + (1 if x - fl >= thr - 1e-9 else 0)) * 1000


def min_shares(q, mkt, thr):
    n = 100
    while lots_of(n, q, mkt, thr) < 1000:
        n += 100
    return n


def stamp(d):
    return 0.001 if d < date(2023, 8, 28) else 0.0005


def bond_exit(days, how):
    """days: 该券按日期排序的 [(d, o, h, l, c)]。返回 (日期, 价格)。"""
    d, o, h, lo, c = days[0]
    if how == "open1":
        return d, o
    if how == "close1":
        return d, c
    prev = 100.0  # 首个不以涨停收盘的交易日收盘卖；2022-08-01 以前没有涨跌幅
    for i, (d, o, h, lo, c) in enumerate(days[:10]):
        cap = prev * (1.573 if i == 0 else 1.2)
        if d < date(2022, 8, 1) or c < cap - 0.01:
            return d, c
        prev = c
    return d, c


def sell_stock(px, cal, i, how):
    """从第 i 个交易日开始卖。开在跌停价：当天打开过就按跌停价成交，全天封死就顺延到下一日。返回 (日期序号, 价格)。"""
    c = px
    for j in range(i, min(i + 15, len(cal))):
        r, p = c.get(cal[j]), None
        if r is None or not r[V]:
            continue
        k = j - 1
        while c.get(cal[k]) is None or not c[cal[k]][V]:
            k -= 1
        pre = c[cal[k]]
        lim = round(pre[CL] * pre[AD] / r[AD] * 0.9 + 1e-9, 2)
        want = r[O] if how == "open" else r[CL]
        if want > lim + 0.005:
            p = want
        elif how == "open" and r[H_] > lim + 0.005:
            p = lim
        if p is not None:
            return j, p * r[AD]
    return None


def bonds():
    b = (lake.scan("cb_daily").filter((pl.col("volume") > 0) & (pl.col("ts").dt.date() >= date(2017, 9, 1)))
         .select("bond_code", pl.col("ts").dt.date().alias("d"), "open", "high", "low", "close").sort("bond_code", "d").collect())
    return {c: [r[1:] for r in g.iter_rows()][:15] for (c,), g in b.group_by(["bond_code"], maintain_order=True)}


def simulate(ev, px, bd, cal, idx, *, entry="c-1", exit_="open0", bexit="open1", thr=0.75, slip=0.001, prob=None, budget=None):
    """逐事件返回字典列表。entry：c-1 / o-1 / o-2；exit_：open0 / close0 / open1；budget：放大口径，返回买入金额的函数。"""
    out = []
    for r in ev.iter_rows(named=True):
        p, T = px.get(r["code"], {}), r["T"]
        i, days = idx[T], bd.get(r["bond"])
        j = i - (2 if entry == "o-2" else 1)
        row = dict(bond=r["bond"], name=r["name"], T=T, mkt=r["mkt"], skip="")
        b = p.get(cal[j])
        if days is None or days[0][0] <= T:
            row["skip"] = "转债在封存段上市或无行情"
        elif b is None or not b[V] or p.get(cal[i]) is None:
            row["skip"] = "停牌"
        else:
            k = j - 1
            while p.get(cal[k]) is None or not p[cal[k]][V]:
                k -= 1
            pre = p[cal[k]]
            up = round(pre[CL] * pre[AD] / b[AD] * 1.1 + 1e-9, 2)
            want = b[CL] if entry == "c-1" else b[O]
            if want >= up - 0.005:
                row["skip"] = "买入时涨停"
        if row["skip"]:
            out.append(row)
            continue
        m = "SZGEM" if r["mkt"] == "GEM" and r["code"].startswith("sz") else r["mkt"]
        n = min_shares(r["q"], m, thr)
        if budget is not None:
            n = max(int(budget(r, b) / want // 100) * 100, 0)
            if n == 0:
                row["skip"] = "容量不足"
                out.append(row)
                continue
        face = lots_of(n, r["q"], m, thr)
        x = round(n * r["q"] / 1000, 3) % 1
        w = 1.0 if prob is None else prob(x)
        s = sell_stock(p, cal, i + (1 if exit_ == "open1" else 0), "close" if exit_ == "close0" else "open")
        buy = n * want * (1 + slip)
        gross_s = n * s[1] / b[AD]
        sell = gross_s * (1 - slip)
        sd = cal[s[0]]
        cost_s = commission(buy) + buy * FEES_STOCK + commission(sell) + sell * (FEES_STOCK + stamp(sd))
        pnl_s = sell - buy - cost_s - buy * CASH * (sd - cal[j]).days / 365
        bd_d, bp = bond_exit(days, bexit)
        amt = face / 100 * bp * (1 - slip)
        pnl_b = (amt - face - commission(amt) - amt * FEES_CB - face * CASH * (bd_d - T).days / 365) if face else 0.0
        pnl_b *= w
        row.update(n=n, face=face, buy=buy, pnl_s=pnl_s, pnl_b=pnl_b, pnl=pnl_s + pnl_b, r=(pnl_s + pnl_b) / buy,
                   rs=s[1] / b[AD] / want - 1, rb=bp / 100 - 1, frac=x, hq=r["q"] / want, hold=(bd_d - T).days,
                   delay=s[0] - i, d_in=cal[j], amt=b[A], fcap=b[A] / b[TN] * 100 if b[TN] else None, code=r["code"])
        out.append(row)
    return out


def month_t(x, T):
    """按月聚类的单侧 t 检验（均值 > 0），另给按月重抽样的 p。"""
    x = np.asarray(x, float)
    m = np.array([t.year * 12 + t.month for t in T])
    u, inv = np.unique(m, return_inverse=True)
    e = np.bincount(inv, x - x.mean())
    G, N = len(u), len(x)
    se = math.sqrt((e**2).sum() * G / (G - 1)) / N
    from statistics import NormalDist
    z = x.mean() / se
    sums, cnt = np.bincount(inv, x), np.bincount(inv)
    idx = np.random.default_rng(0).integers(0, G, (10000, G))
    bs = sums[idx].sum(1) / cnt[idx].sum(1)
    return dict(mean=float(x.mean()), se=float(se), t=float(z), p=float(1 - NormalDist().cdf(z)), p_boot=float((bs <= 0).mean()), months=G)


def summ(rows, key="pnl"):
    ok = [r for r in rows if not r["skip"]]
    x, T = np.array([r[key] for r in ok]), [r["T"] for r in ok]
    s = month_t(x, T)
    yr = {}
    for v, t in zip(x, T):
        yr[t.year] = yr.get(t.year, 0) + v
    best = max(yr, key=yr.get)
    s.update(n=len(x), skipped=len(rows) - len(ok), median=float(np.median(x)), win=float((x > 0).mean()), total=float(x.sum()),
             drop5=float(np.sort(x)[:-5].sum()), drop_year=float(x.sum() - yr[best]), best_year=best,
             by_year={k: round(float(v), 4 if key == "r" else 0) for k, v in yr.items()},
             n_year={y: T_c for y, T_c in zip(*np.unique([t.year for t in T], return_counts=True))},
             rs=float(np.mean([r["rs"] for r in ok])), rb=float(np.mean([r["rb"] for r in ok])),
             buy_med=float(np.median([r["buy"] for r in ok])), pnl_s=float(np.mean([r["pnl_s"] for r in ok])),
             pnl_b=float(np.mean([r["pnl_b"] for r in ok])), worst=float(x.min()), sd=float(x.std()))
    s["n_year"] = {int(k): int(v) for k, v in s["n_year"].items()}
    return s


def setup():
    ev = events()
    cal = C.trading_days()
    return ev, panel(ev["code"].unique().to_list()), bonds(), cal, {d: i for i, d in enumerate(cal)}


def sel(ev, mkts=("SH",), start=date(2019, 1, 1)):
    return ev.filter(pl.col("mkt").is_in(mkts) & (pl.col("T") >= start) & (pl.col("T") < SEAL))


def data_check():
    ev, px, bd, cal, idx = setup()
    e = sel(ev)
    print("沪市主板 2019 起", e.height, "深市主板", sel(ev, ("SZ",)).height, "创业科创", sel(ev, ("GEM",)).height)
    rows = simulate(e, px, bd, cal, idx)
    print("剔除", [(r["name"], str(r["T"]), r["skip"]) for r in rows if r["skip"]])
    ok = [r for r in rows if not r["skip"]]
    n = np.array([r["n"] for r in ok])
    print("股数分位", np.quantile(n, [0, .25, .5, .75, 1]), "买入金额分位", np.quantile([r["buy"] for r in ok], [0, .25, .5, .75, 1]).round())
    print("含权率分位", np.quantile([r["hq"] for r in ok], [0, .1, .5, .9, 1]).round(3), "配售到上市自然日", np.quantile([r["hold"] for r in ok], [0, .5, .9, 1]))
    print("多配到（面值 / 理论）", np.mean([r["face"] / (r["n"] * r["hq"] * r["buy"] / r["n"] / 1.001) for r in ok]).round(3))
    # 两个来源的正股价格核对
    s2 = lake.scan("stock_daily").select("stock_code", pl.col("ts").dt.date().alias("d"), "open", "close").filter(pl.col("d") >= date(2017, 9, 1)).collect()
    m2 = {(a, b): (o, c) for a, b, o, c in s2.iter_rows()}
    bad = tot = 0
    for r in ev.filter(pl.col("T") < SEAL).iter_rows(named=True):
        for d in (cal[idx[r["T"]] - 1], r["T"]):
            a, b = px[r["code"]].get(d), m2.get((r["stk"], d))
            if a and b:
                tot += 1
                bad += abs(a[O] - b[0]) > 0.011 or abs(a[CL] - b[1]) > 0.011
    print("正股开收盘两来源核对", tot, "不一致", bad)


def register():
    h = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    trials.record(EXP, variant="plan", params={"sha256": h, "file": "docs/research/deep10/D95-plan.md"}, metrics={}, sample="in_sample")
    print(h)


PROB = [(0.70, 1.0), (0.65, 0.8), (0.60, 0.7), (0.55, 0.5), (0.50, 0.25)]


def prob_of(x):
    """尾数 → 经验进位概率。x 只在"恰好靠进位拿到第 1 手"时使用。"""
    return next((p for lo, p in PROB if x >= lo - 1e-9), 0.0)


def rec(variant, params, m):
    keep = ("n", "mean", "t", "p", "p_boot", "median", "win", "total", "drop5", "drop_year", "rs", "rb")
    trials.record(EXP, variant=variant, params=params, metrics={k: round(m[k], 5) for k in keep}, sample="in_sample")


def line(tag, m):
    print(f"{tag:32s} n={m['n']:3d} 均值 {m['mean']:9.4g} 中位 {m['median']:8.4g} t {m['t']:5.2f} p {m['p']:.3f} 胜率 {m['win']:.0%} "
          f"去5 {m['drop5']:9.4g} 去年 {m['drop_year']:9.4g} 股 {m['rs']:+.2%} 债 {m['rb']:+.1%} 股盈亏 {m['pnl_s']:8.1f} 债盈亏 {m['pnl_b']:8.1f}")


def main_run():
    ev, px, bd, cal, idx = setup()
    rows = simulate(sel(ev), px, bd, cal, idx)
    m = summ(rows)
    rec("main", dict(entry="c-1", exit="open0", bexit="open1", thr=0.75, mkt="SH", start="2019-01"), m)
    line("主口径", m)
    print({k: v for k, v in m.items() if k not in ("by_year", "n_year")})
    print("分年总额", m["by_year"], "笔数", m["n_year"])
    line("其中 2022-08 起", summ([r for r in rows if r["T"] >= date(2022, 8, 1)]))
    line("按占买入额百分比", summ(rows, "r"))
    ok = sorted([r for r in rows if not r["skip"]], key=lambda r: r["pnl"])
    for r in ok[:6] + ok[-6:]:
        print(f"  {r['T']} {r['name']} {r['n']} 股 买入 {r['buy']:.0f} 面值 {r['face']} 股 {r['rs']:+.1%} 债 {r['rb']:+.1%} 净 {r['pnl']:.0f} 顺延 {r['delay']}")
    print("正股顺延卖出", sum(r["delay"] > 0 for r in ok), "剔除", [(r["name"], r["skip"]) for r in rows if r["skip"]])


def grid():
    ev, px, bd, cal, idx = setup()
    e = sel(ev)
    for en in ("c-1", "o-1", "o-2"):
        for ex in ("open0", "close0", "open1"):
            for b in ("open1", "close1", "unlock"):
                if (en, ex, b) == ("c-1", "open0", "open1"):
                    continue
                m = summ(simulate(e, px, bd, cal, idx, entry=en, exit_=ex, bexit=b))
                rec("grid", dict(entry=en, exit=ex, bexit=b), m)
                line(f"{en} {ex} {b}", m)
    for tag, kw in (("不给进位", dict(thr=1.0)), ("尾数>=0.70", dict(thr=0.70)), ("尾数>=0.60 概率", dict(thr=0.60, prob=True)), ("尾数>=0.50 概率", dict(thr=0.50, prob=True))):
        if kw.pop("prob", None):
            kw["prob"] = prob_of
        rows = simulate(e, px, bd, cal, idx, **kw)
        m = summ(rows)
        rec("round", dict(thr=kw["thr"], prob="prob" in kw), m)
        line(tag, m)
    for tag, ee in (("深市主板", sel(ev, ("SZ",))), ("沪深主板", sel(ev, ("SH", "SZ"))), ("创业科创", sel(ev, ("GEM",))),
                    ("2017-09 起", sel(ev, start=date(2017, 9, 1))), ("2022-08 起", sel(ev, start=date(2022, 8, 1)))):
        m = summ(simulate(ee, px, bd, cal, idx))
        rec("sample", dict(tag=tag), m)
        line(tag, m)
        print("     分年", m["by_year"], m["n_year"])
    m = summ(simulate(e, px, bd, cal, idx, slip=0.003))
    rec("slip", dict(slip=0.003), m)
    line("滑点 0.3%", m)
    rows = simulate(e, px, bd, cal, idx)
    for tag, f in (("含权率 >= 10.7%", lambda r: r["hq"] >= 0.107), ("含权率 < 10.7%", lambda r: r["hq"] < 0.107)):
        m = summ([r for r in rows if not r["skip"] and f(r)])
        rec("hq", dict(tag=tag), m)
        line(tag, m)


def scale():
    ev, px, bd, cal, idx = setup()
    for tag, mk in (("沪市主板", ("SH",)), ("沪深主板", ("SH", "SZ"))):
        e = sel(ev, mk)
        cnt = dict(e.group_by("T").len().iter_rows())
        rows = simulate(e, px, bd, cal, idx, budget=lambda r, b: min(240000 / cnt[r["T"]], 0.01 * b[A]))
        m = summ(rows, "r")
        rec("scale", dict(tag=tag, cap=240000, part=0.01), m)
        line("放大 " + tag, m)
        y = summ(rows)
        print("     元", round(y["mean"]), "买入中位", round(y["buy_med"]), "分年元", y["by_year"], y["n_year"], "p", round(y["p"], 3), "去5", round(y["drop5"]), "最差", round(y["worst"]))


def ctrl():
    """正股相对同市值 20 只主板股票的收益。"""
    ev, px, bd, cal, idx = setup()
    e = sel(ev, ("SH", "SZ"))
    rows = [r for r in simulate(e, px, bd, cal, idx) if not r["skip"]]
    need = sorted({cal[idx[r["T"]] + k] for r in rows for k in (-1, 0, 1)})
    p = (lake.scan("cn_stock_1d").filter(pl.col("ts").dt.date().is_in(need) & (pl.col("volume") > 0))
         .select("code", pl.col("ts").dt.date().alias("d"), "open", "close", "amount", "turn", "adj").collect())
    P = {d: {r[0]: r[2:] for r in g.iter_rows()} for (d,), g in p.group_by(["d"])}
    evd = {}
    for r in ev.iter_rows(named=True):
        evd.setdefault(r["code"], []).append(idx.get(r["T"], 10**9))
    res = []
    for r in rows:
        i = idx[r["T"]]
        d0, d1, d2 = cal[i - 1], cal[i], cal[i + 1]
        base = {c: v for c, v in P[d0].items() if v[3] and v[3] > 0 and c != r["code"] and not any(abs(x - i) <= 10 for x in evd.get(c, []))}
        cs = list(base)
        cap = np.array([math.log(base[c][2] / base[c][3] * 100) if base[c][2] > 0 else 1e9 for c in cs])
        pick = [cs[k] for k in np.argsort(np.abs(cap - math.log(r["fcap"])))[:20]]

        def ret(c, d, col):
            a, b = P[d0].get(c), P[d].get(c)
            return b[col] * b[4] / (a[1] * a[4]) - 1 if a and b else np.nan
        row = dict(T=r["T"], mkt=r["mkt"], hq=r["hq"], skip="")
        for k, d, col in (("o0", d1, 0), ("c0", d1, 1), ("o1", d2, 0)):
            row[k] = ret(r["code"], d, col)
            row[k + "x"] = row[k] - np.nanmean([ret(c, d, col) for c in pick])
        res.append(row)
    for mk in ("SH", "SZ"):
        for tag, f in (("全部", lambda r: True), ("2022-08 起", lambda r: r["T"] >= date(2022, 8, 1)), ("含权高", lambda r: r["hq"] >= .107), ("含权低", lambda r: r["hq"] < .107)):
            s = [r for r in res if r["mkt"] == mk and f(r)]
            out = []
            for k in ("o0", "o0x", "c0", "c0x", "o1", "o1x"):
                v = [(r[k], r["T"]) for r in s if not np.isnan(r[k])]
                z = month_t([a for a, _ in v], [b for _, b in v])
                out.append(f"{k} {z['mean']:+.2%} (t {z['t']:.1f})")
            print(mk, tag, len(s), " | ".join(out))
    trials.record(EXP, variant="ctrl", params=dict(k=20), metrics=dict(sh_o0=float(np.nanmean([r["o0"] for r in res if r["mkt"] == "SH"])),
                  sh_o0x=float(np.nanmean([r["o0x"] for r in res if r["mkt"] == "SH"]))), sample="in_sample")


def late():
    """事后诊断：看过主结果和网格之后加做的，全部不能当作检验。"""
    ev, px, bd, cal, idx = setup()
    e = sel(ev)
    g = globals()
    for tag, kw in (("事后 0.50 每次都进位", dict(thr=0.50)), ("事后 0.60 每次都进位", dict(thr=0.60))):
        for sub, ee in (("全部", e), ("2022-08 起", sel(ev, start=date(2022, 8, 1)))):
            m = summ(simulate(ee, px, bd, cal, idx, **kw))
            rec("posthoc", dict(tag=tag, sub=sub), m)
            line(tag + " " + sub, m)
    old = {k: g[k] for k in ("commission", "FEES_STOCK", "FEES_CB", "CASH", "stamp")}
    g.update(commission=lambda x: 0.0, FEES_STOCK=0.0, FEES_CB=0.0, CASH=0.0, stamp=lambda d: 0.0)
    for tag, kw in (("事后 零成本", {}), ("事后 零成本 首日收盘卖债", dict(bexit="close1"))):
        for sub, ee in (("全部", e), ("2022-08 起", sel(ev, start=date(2022, 8, 1)))):
            m = summ(simulate(ee, px, bd, cal, idx, slip=0.0, **kw))
            rec("posthoc", dict(tag=tag, sub=sub), m)
            line(tag + " " + sub, m)
    g.update(old)
    a = {b: simulate(e, px, bd, cal, idx, bexit=b) for b in ("open1", "close1", "unlock")}
    t2 = simulate(e, px, bd, cal, idx, entry="o-2", exit_="close0", bexit="unlock")
    t2o = simulate(e, px, bd, cal, idx, entry="o-2")
    print("年 笔数 | 正股 T-1收→T开 | 转债 首日开 / 收 / 首个非涨停收 | 净额 主口径 / 首日收盘卖 / 首个非涨停收 | T-2 开盘买：主卖法净额 / 最好一格净额、中位")
    for y in range(2019, 2027):
        def mm(rows, k):
            v = [r[k] for r in rows if not r["skip"] and r["T"].year == y]
            return np.mean(v), np.median(v), len(v)
        print(y, mm(a["open1"], "pnl")[2], f"| {mm(a['open1'], 'rs')[0]:+.2%} | {mm(a['open1'], 'rb')[0]:+.1%} {mm(a['close1'], 'rb')[0]:+.1%} {mm(a['unlock'], 'rb')[0]:+.1%} | "
              f"{mm(a['open1'], 'pnl')[0]:.0f} {mm(a['close1'], 'pnl')[0]:.0f} {mm(a['unlock'], 'pnl')[0]:.0f} | {mm(t2o, 'pnl')[0]:.0f} / {mm(t2, 'pnl')[0]:.0f} {mm(t2, 'pnl')[1]:.0f}")
    for tag, rows in (("T-2 开盘买 主卖法", t2o), ("T-2 开盘买 最好一格", t2)):
        m = summ([r for r in rows if r["T"] >= date(2022, 8, 1)])
        rec("posthoc", dict(tag=tag, sub="2022-08 起"), m)
        line(tag + " 2022-08 起", m)
        m = summ(rows, "r")
        line(tag + " 按百分比", m)
    # 只吃"抢权"上涨、不配债：T-2 开盘买，T-1 收盘卖
    out = []
    for r in e.iter_rows(named=True):
        i, p = idx[r["T"]], px[r["code"]]
        z, b, c = p.get(cal[i - 3]), p.get(cal[i - 2]), p.get(cal[i - 1])
        if not (z and b and c) or not (b[V] and c[V]):
            continue
        if b[O] >= round(z[CL] * z[AD] / b[AD] * 1.1 + 1e-9, 2) - 0.005:
            continue
        out.append((c[CL] * c[AD] / (b[O] * b[AD]) - 1, r["T"], r["q"] / b[O], b[O] * b[AD] / (z[CL] * z[AD]) - 1))
    for tag, f in (("全部", lambda T: True), ("2022-08 起", lambda T: T >= date(2022, 8, 1))):
        v = [o for o in out if f(o[1])]
        k = month_t([o[0] - 0.0035 for o in v], [o[1] for o in v])
        trials.record(EXP, variant="posthoc", params=dict(tag="只吃抢权上涨 T-2开→T-1收", sub=tag, cost=0.0035), metrics={a: round(k[a], 5) for a in ("mean", "t", "p")}, sample="in_sample")
        print("事后 T-2 开→T-1 收（扣 0.35%）", tag, len(v), f"均值 {k['mean']:+.2%} 中位 {np.median([o[0] for o in v]) - .0035:+.2%} t {k['t']:.2f}；T-2 高开 {np.mean([o[3] for o in v]):+.2%}")


def review():
    """事后（复核后补登）：独立复核指出的卖法 × 进位门槛，全部不能当作检验。已在 late / grid 登记过的配置不重复登记。"""
    ev, px, bd, cal, idx = setup()
    e, cut = sel(ev), date(2022, 8, 1)
    tag = "事后（复核后补登）"
    for thr in (0.50, 0.60, 0.65, 0.70, 0.75):
        for ex, b in (("open0", "open1"), ("open0", "close1"), ("open0", "unlock"), ("close0", "unlock")):
            rows = simulate(e, px, bd, cal, idx, thr=thr, exit_=ex, bexit=b)
            main_exit = (ex, b) == ("open0", "open1")
            for sub, f in (("2022-08 起", lambda T: T >= cut), ("2022-08 以前", lambda T: T < cut)):
                if sub == "2022-08 以前" and (not main_exit or thr == 0.70):
                    continue
                m = summ([r for r in rows if f(r["T"])])
                line(f"{thr} {ex} {b} {sub}", m)
                if not (sub == "2022-08 起" and main_exit and thr in (0.50, 0.60, 0.75)):
                    rec("posthoc_review", dict(tag=tag, thr=thr, exit=ex, bexit=b, sub=sub), m)
            m = summ(rows)
            print("     2023～2025 年平均每年元", round(sum(m["by_year"][y] for y in (2023, 2024, 2025)) / 3))
    m = summ(simulate(e, px, bd, cal, idx, entry="o-2", exit_="close0", bexit="unlock"), "r")
    rec("posthoc_review", dict(tag=tag, entry="o-2", exit="close0", bexit="unlock", key="占买入额百分比", sub="全部"), m)
    line("T-2 开盘买 最好一格 百分比", m)
    cnt = dict(e.group_by("T").len().iter_rows())
    rows = simulate(e, px, bd, cal, idx, exit_="close0", bexit="unlock", budget=lambda r, b: min(240000 / cnt[r["T"]], 0.01 * b[A]))
    for sub, f in (("全部", lambda T: True), ("2022-08 起", lambda T: T >= cut)):
        rr = [r for r in rows if f(r["T"])]
        m = summ(rr, "r")
        rec("posthoc_review", dict(tag=tag, exit="close0", bexit="unlock", scale=240000, part=0.01, sub=sub), m)
        line("放大 T 收盘卖股 + 首个非涨停收盘卖债 " + sub, m)
        print("     分年元", summ(rr)["by_year"])


if __name__ == "__main__":
    {"round": round_study, "data": data_check, "register": register, "main": main_run, "grid": grid, "scale": scale, "ctrl": ctrl,
     "late": late, "review": review}[sys.argv[1]]()
