"""全市场方向复核 M2～M5、M7（方案：docs/research/SCAN-2026-12-plan.md）。

用法：.venv/bin/python research/analysis/r20_market_scan.py m2|m3|m4|m5|m7
输出 data/research/r20_market_scan/<编号>.json；每个变体记一行试验。
"""

import datetime
import json
import math
import sys

import numpy as np
import polars as pl
from scipy.stats import norm

from lab import lake, trials
from lab.costs import a_share_cost
from lab.metrics import max_drawdown
from lab.paths import data_root

OUT = data_root() / "research" / "r20_market_scan"
SEAL = pl.datetime(2026, 5, 1, time_zone="UTC")


def rec(key, variant, params, metrics):
    trials.record("r20_market_scan", variant=f"{key}:{variant}", params=params, metrics=metrics, sample="in_sample",
                  note="快速否证，方案见 SCAN-2026-12-plan.md")
    print(key, variant, json.dumps(metrics, ensure_ascii=False, default=str))
    return {"variant": variant, **params, **metrics}


def boot_p(x, block, n=5000, seed=0):
    """均值 ≤ 0 的单侧 p（循环分块重抽样，围绕 0 居中）。"""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    k = math.ceil(len(x) / block)
    idx = (rng.integers(0, len(x), (n, k))[:, :, None] + np.arange(block)) % len(x)
    m = (x - x.mean())[idx.reshape(n, -1)[:, : len(x)]].mean(1)
    return float((np.sum(m >= x.mean()) + 1) / (n + 1))


# 人工核对公告原文后的修正（2026-12-24）：价格、预定数量、正式报告书日期、结果
FIX = {("600643", 2018): {"qty": 104883445}, ("600283", 2018): {"qty": 35299576}, ("600750", 2019): {"price": 17.56, "accepted": 14657},
       ("600239", 2018): {"full": (2019, 2, 15)}, ("000418", 2014): {"price": 10.45}, ("600978", 2021): {"full": (2021, 1, 16)},
       ("300087", 2025): {"qty": 189466350}, ("000597", 2020): {"price": 5.19, "qty": 135150172, "accepted": 147434}}
EXTRA = [dict(code="600777", name="ST新潮(金帝)", summary=(2025, 1, 18), full=(2025, 4, 3), price=3.10, qty=1.36e9, accepted=9631998, result=(2025, 5, 9)),
         dict(code="600777", name="ST新潮(伊泰)", summary=(2025, 4, 19), full=(2025, 4, 19), price=3.40, qty=3468252870, accepted=3407350144, result=(2025, 5, 24)),
         dict(code="000597", name="东北制药(二次)", summary=(2020, 8, 12), full=(2020, 8, 21), price=6.59, qty=135150172, accepted=264833324, result=(2020, 9, 29))]
VOID = {("600255", 2020), ("601268", 2015), ("300475", 2020), ("600777", 2025)}  # 未达生效条件，股份全部退回


def m1():
    D = datetime.date
    ev = []
    for r in lake.scan("tender_events").collect().iter_rows(named=True):
        f = FIX.get((r["code"], r["summary"].year), {})
        r.update({k: D(*v) if isinstance(v, tuple) else v for k, v in f.items()})
        if r["code"] == "600777":
            r.update(full=None, result=None)  # 2024-08 汇能要约，未进入正式要约即终止
        ev.append(r)
    ev += [{**x, **{k: D(*x[k]) for k in ("summary", "full", "result")}, "usd_hkd": False} for x in EXTRA]
    # 收盘封在最高价且当日涨 ≥ 4.8% 视为涨停买不到，入场顺延到第一个能买到的交易日
    px = {k[0]: (g["d"].to_list(), g["close"].to_numpy(), g["high"].to_numpy()) for k, g in lake.scan("tender_px").filter(pl.col("volume") > 0).collect().sort("code", "d").group_by("code", maintain_order=True)}
    res, detail = [], []
    for entry in ("full", "summary"):
        rows, unk = [], []
        for r in ev:
            if r["code"] not in px or not r["price"] or not r[entry] or r["code"][0] in "29":
                continue
            d, c, hi = px[r["code"]]
            i = next((k for k, x in enumerate(d) if x >= r[entry] and not (k and c[k] >= hi[k] - 1e-9 and c[k] / c[k - 1] >= 1.048)), None)
            if i is None or (d[i] - r[entry]).days > 40:
                continue
            spr = r["price"] / c[i] - 1
            void = (r["code"], r["summary"].year) in VOID and "伊泰" not in r["name"]
            end = r["result"] or (r["summary"] + datetime.timedelta(days=180) if entry == "summary" else None)
            if end is not None and d[i] >= end - datetime.timedelta(days=5):
                continue
            if end is None:
                if spr >= 0.01:
                    unk.append((r["name"], str(r["summary"]), round(spr, 3)))
                continue
            before = [k for k, x in enumerate(d) if i < k and x < end]
            after = next((k for k, x in enumerate(d) if x >= end and k > i), None)
            dec = before[-4] if len(before) >= 4 else i
            pend = float(c[after]) if after is not None else 0.0  # 之后再无成交（退市）按 0 计
            if r["result"] is None:
                got, ratio, how = pend, 0.0, "未完成"
            elif c[dec] > r["price"] and dec > i:
                got, ratio, how = float(c[dec]), 0.0, "市价卖出"
            else:
                ratio = 0.0 if void else min(1.0, r["qty"] / r["accepted"]) if r["qty"] and r["accepted"] else 1.0
                got, how = ratio * r["price"] + (1 - ratio) * pend, "预受"
            sh = int(30000 / c[i] // 100) * 100
            if sh == 0:
                continue
            buy, sell = sh * c[i], sh * got
            net = sell - buy - a_share_cost(buy, "buy", slip=0.001) - a_share_cost(sell, "sell", slip=0.001)
            rows.append(dict(name=r["name"], code=r["code"], d=d[i], spr=round(spr, 4), ratio=round(ratio, 3), how=how, days=(end - d[i]).days, net=round(net), pct=round(net / buy, 4), post=pend, price=r["price"]))
        detail += [{"入场": entry, **x, "d": str(x["d"])} for x in rows if x["spr"] >= 0.01]
        for thr in (0.01, 0.03, 0.05):
            g = sorted([x for x in rows if x["spr"] >= thr], key=lambda x: x["net"])
            n = np.array([x["net"] for x in g])
            yr = sorted({x["d"].year for x in g})
            pct = np.array([x["pct"] for x in g])
            rng = np.random.default_rng(0)
            p = float((rng.choice(pct, (5000, len(pct))).mean(1) <= 0).mean())
            res.append(rec("m1", f"{'正式报告书' if entry == 'full' else '摘要'}≥{thr:.0%}", {"每笔元": 30000}, {
                "n": len(g), "每年笔数": round(len(g) / 12.33, 1), "每笔净%": round(float(pct.mean()) * 100, 2), "中位%": round(float(np.median(pct)) * 100, 2),
                "胜率": round(float((n > 0).mean()), 2), "年均元": round(float(n.sum()) / 12.33), "去掉最好3笔年均元": round(float(n[:-3].sum()) / 12.33),
                "2021年后年均元": round(sum(x["net"] for x in g if x["d"].year >= 2021) / 5.33), "2021年后笔数": sum(x["d"].year >= 2021 for x in g),
                "单侧p": p, "平均天数": round(float(np.mean([x["days"] for x in g]))), "最差%": float(pct.min() * 100), "分年": {y: [sum(x["d"].year == y for x in g), sum(x["net"] for x in g if x["d"].year == y)] for y in yr}}))
        print("结果未知（未计入）", entry, unk)
    (OUT / "m1_detail.json").write_text(json.dumps(detail, ensure_ascii=False, indent=0))
    return res


def m2(path):
    """公开事件表的算术核对；每笔 3 万元。"""
    d = pl.read_csv(path, infer_schema_length=None).filter(pl.col("ret").is_not_null() & (pl.col("t0") < "2025-07-01"))
    d = d.with_columns(pl.col("t0").str.slice(0, 4).cast(int).alias("y"),
                       (pl.col("ret") - pl.when(pl.col("outcome") == "completed").then(0.0027).otherwise(0.0054)).alias("net"))
    d = d.filter(pl.col("y") >= 2019)
    yr = d.group_by("y").agg(pl.len().alias("n"), (pl.col("net").sum() * 3e4).round(0).alias("yuan"),
                             (pl.col("outcome") != "completed").sum().alias("fail")).sort("y")
    net = np.sort(d["net"].to_numpy())
    return [rec("m2", "公开事件表", {"每笔元": 30000}, {
        "n": len(d), "失败": int((d["outcome"] != "completed").sum()), "每笔净收益": round(float(net.mean()), 4),
        "去掉最好3笔": round(float(net[:-3].mean()), 4), "年均元": round(float(net.sum()) * 3e4 / 6.5),
        "分年": yr.to_dicts()})]


def m3():
    def ser(ds, key, name, lag):
        s = lake.scan(ds).filter(pl.col(key) == name).collect()
        v = "value" if ds == "ext_macro" else "close"
        return s.select((pl.col("ts").dt.date() + pl.duration(days=lag)).alias("d"), pl.col(v).alias(name)).sort("d")
    base = ser("idx_long", "index", "H00300", 0)
    df = base
    for a in [("idx_long", "index", "H00905", 0), ("alloc_px", "asset", "cn_bond_all", 0),
              ("alloc_px", "asset", "spx_price", 1), ("alloc_px", "asset", "usdcny", 1), ("ext_macro", "series", "gold", 1)]:
        df = df.join_asof(ser(*a), on="d", strategy="backward")
    df = df.drop_nulls().filter(pl.col("d") >= pl.date(2006, 11, 7))
    p = {k: df[k].to_numpy() for k in df.columns if k != "d"}
    ret = lambda x: np.r_[0, x[1:] / x[:-1] - 1]  # noqa: E731
    R = np.c_[0.5 * ret(p["H00300"]) + 0.5 * ret(p["H00905"]), ret(p["spx_price"] * p["usdcny"]) + 0.0162 / 243,
              ret(p["cn_bond_all"]), ret(p["gold"] * p["usdcny"])] - np.array([.002, .006, .003, .006]) / 243
    P = np.cumprod(1 + R, axis=0)
    T, k = P.shape
    S = np.zeros_like(P)
    for n in (20, 50, 100, 200):
        c = np.cumsum(np.vstack([np.zeros(k), P]), axis=0)
        S[n - 1:] += P[n - 1:] > (c[n:] - c[:-n]) / n
    for n in (20, 60, 120, 250):
        S[n:] += P[n:] > P[:-n]
    S /= 8
    dates = df["d"].to_list()
    start = next(i for i, d in enumerate(dates) if d.year == 2008)
    cash = 0.015 / 243

    def run(target, lag=1, freq="W", cost=0.001):
        w, held, nav, out = np.zeros(k), None, 1.0, np.zeros(T)
        pend = {}
        turn = 0.0
        for i in range(start, T):
            r = float(w @ R[i] + (1 - w.sum()) * cash)
            out[i] = r
            w = w * (1 + R[i]) / (1 + r)
            per = lambda d: d.isocalendar()[:2] if freq == "W" else (d.year, d.month)  # noqa: E731
            if i == start or per(dates[i]) != per(dates[i - 1]):
                pend[i - 1 + lag if i > start else i] = target[i - 1]
            if i in pend:
                tw = pend.pop(i)
                x = np.abs(tw - w).sum()
                out[i] = (1 + out[i]) * (1 - cost * x) - 1
                turn += x
                w = tw.copy()
        return out[start:], turn
    yrs = np.array([d.year for d in dates[start:]])

    def st(r, m=slice(None)):
        r = r[m]
        e = np.cumprod(1 + r)
        ex = r - cash
        return {"年化": round(float(e[-1] ** (243 / len(r)) - 1), 4), "夏普": round(float(ex.mean() / ex.std() * 243 ** .5), 3),
                "回撤": round(float(abs(max_drawdown(np.r_[1, e]))), 4)}
    trend = 0.25 * S
    avg = np.tile(trend[start:].mean(0), (T, 1))
    res, series = [], {}
    for name, tg, lag, fq in [("趋势", trend, 1, "W"), ("固定25%", np.full((T, k), .25), 1, "M"), ("同仓位固定", avg, 1, "M"),
                              ("趋势_再晚1周", trend, 6, "W"), ("趋势_月度", trend, 1, "M")]:
        r, tu = run(tg, lag, fq)
        series[name] = r
        res.append(rec("m3", name, {"调仓": fq, "延迟": lag}, {
            "全段": st(r), "2008-2016": st(r, yrs < 2017), "2017-2026": st(r, yrs >= 2017), "年换手": round(tu / len(r) * 243, 2)}))
    d = series["趋势"] - series["同仓位固定"]
    res.append({"年化差的单侧p": boot_p(d, 60), "平均仓位": trend[start:].mean(0).round(3).tolist(),
                "起止": [str(dates[start]), str(dates[-1])]})
    print(res[-1])
    return res


def m4():
    v = lake.scan("dvol_1d").filter(pl.col("currency") == "BTC").select(pl.col("ts").dt.date().alias("d"), pl.col("close").alias("iv")).collect()
    s = lake.scan("bn_spot_1d").filter(pl.col("inst_id") == "BTCUSDT").select(pl.col("ts").dt.date().alias("d"), pl.col("close").alias("s")).collect()
    df = s.join(v, on="d").sort("d")
    S, IV, D = df["s"].to_numpy(), df["iv"].to_numpy() / 100, df["d"].to_list()

    def bs(s, k, t, sig, cp):
        d1 = (np.log(s / k) + sig ** 2 / 2 * t) / (sig * np.sqrt(t))
        d2 = d1 - sig * np.sqrt(t)
        return cp * (s * norm.cdf(cp * d1) - k * norm.cdf(cp * d2)), cp * norm.cdf(cp * d1)
    H, res = 30, []
    for name, legs in {"平值跨式": [(1.0, 1), (1.0, -1)], "看涨高10%": [(1.1, 1)], "看跌低10%": [(0.9, -1)]}.items():
        for hair, hc in ((0.03, 0.0015), (0.0, 0.0005)):
            pn, dd = [], []
            for i in range(0, len(S) - H, 7):
                pnl, delta = 0.0, np.zeros(H)
                for m, cp in legs:
                    K = S[i] * m
                    prem = bs(S[i], K, H / 365, IV[i] - hair, cp)[0]
                    pnl += prem - max(cp * (S[i + H] - K), 0) - 2 * min(0.0003 * S[i], 0.125 * prem)
                    delta += np.array([bs(S[i + j], K, (H - j) / 365, IV[i], cp)[1] for j in range(H)])
                pnl += float(delta @ np.diff(S[i:i + H + 1]))
                pnl -= hc * float(np.abs(np.diff(np.r_[0, delta, 0])) @ S[i:i + H + 1])
                pn.append(pnl / S[i])
                dd.append(D[i])
            pn = np.array(pn)
            y = np.array([d.year for d in dd])
            roll = np.convolve(pn, np.ones(4) / 4, "valid")
            res.append(rec("m4", name, {"波动率扣减": hair, "对冲成本": hc}, {
                "笔数": len(pn), "每笔占名义": round(float(pn.mean()), 5), "年化占名义": round(float(pn.mean() * 365 / H), 4),
                "单侧p": round(boot_p(pn, 9), 4), "胜率": round(float((pn > 0).mean()), 3), "最差一笔": round(float(pn.min()), 4),
                "最差4笔均值": round(float(roll.min()), 4),
                "2023年起年化": round(float(pn[y >= 2023].mean() * 365 / H), 4), "2023年起p": round(boot_p(pn[y >= 2023], 9), 4),
                "分年均值": {int(a): round(float(pn[y == a].mean()), 4) for a in np.unique(y)}}))
    return res


def m5():
    x = lake.scan("scan_ipo").filter(pl.col("LISTING_DATE") < "2026-05-01").collect().with_columns(pl.col("ts").dt.year().alias("y"))
    reform = pl.datetime(2023, 2, 17, time_zone="UTC")
    a = x.filter(pl.col("MARKET").is_not_null() & pl.col("PROFIT").is_not_null() & (pl.col("ONLINE_ISSUE_LWR") > 0)).with_columns(
        pl.when((pl.col("MARKET").str.contains("上交所")) & (pl.col("MARKET_TYPE_NEW") != "科创板") & (pl.col("ts") < reform)).then(1000).otherwise(500).alias("lot"))
    a = a.with_columns(pl.min_horizontal(pl.when(pl.col("lot") == 1000).then(15).otherwise(30), pl.col("ONLINE_APPLY_UPPER") // pl.col("lot")).alias("u"))
    a = a.with_columns((pl.col("u") * pl.col("ONLINE_ISSUE_LWR") / 100).alias("win"),
                       pl.when(pl.col("MARKET_TYPE_NEW") == "科创板").then(pl.lit("科创板")).when(pl.col("MARKET").str.contains("创业板")).then(pl.lit("创业板")).otherwise(pl.lit("主板")).alias("board"))
    a = a.with_columns((pl.col("win") * pl.col("PROFIT")).alias("e"))
    res = []
    for b in ("主板", "创业板", "科创板"):
        g = a.filter((pl.col("board") == b) & (pl.col("y") >= 2019)).group_by("y").agg(pl.len().alias("n"), pl.col("win").sum().round(3).alias("期望中签数"), pl.col("e").sum().round(0).alias("期望元")).sort("y")
        res.append(rec("m5", b, {"单市场市值": 150000}, {"分年": g.to_dicts()}))
    bj = x.filter((pl.col("IS_BEIJING") == 1) & (pl.col("ONLINE_ISSUE_LWR") > 0) & (pl.col("y") >= 2022)).with_columns(
        (pl.min_horizontal(3e5 / pl.col("ISSUE_PRICE"), pl.col("ONLINE_APPLY_UPPER")) * pl.col("ONLINE_ISSUE_LWR") / 100).alias("sh"))
    g = bj.with_columns((pl.col("sh") * pl.col("ISSUE_PRICE") * pl.col("LD_CLOSE_CHANGE") / 100).alias("e")).group_by("y").agg(
        pl.len().alias("n"), pl.col("sh").median().round(1).alias("可分得股数中位"), (pl.col("sh") >= 100).sum().alias("稳中100股的只数"), pl.col("e").sum().round(0).alias("忽略100股门槛的上限元")).sort("y")
    res.append(rec("m5", "北交所", {"现金": 300000}, {"分年": g.to_dicts()}))
    c = lake.scan("scan_cb").filter(pl.col("LISTING_DATE") < "2026-05-01").collect()
    f = lake.scan("cb_daily").sort("ts").group_by("bond_code").agg(pl.col("close").first().alias("c1")).collect()
    c = c.join(f, left_on="SECURITY_CODE", right_on="bond_code").filter(pl.col("ONLINE_GENERAL_LWR") > 0).with_columns(
        pl.col("ts").dt.year().alias("y"), (1000 * pl.col("ONLINE_GENERAL_LWR") / 100 * (pl.col("c1") - 100) * 10).alias("e"))
    g = c.filter(pl.col("y") >= 2019).group_by("y").agg(pl.len().alias("n"), pl.col("ONLINE_GENERAL_LWR").mean().round(5).alias("中签率%"), pl.col("e").sum().round(0).alias("期望元")).sort("y")
    res.append(rec("m5", "可转债", {"顶格签数": 1000}, {"分年": g.to_dicts()}))
    return res


def m6():
    u = lake.scan("unlock_daily").with_columns(pl.col("ts").dt.date().alias("d")).collect().sort("gecko_id", "ts")
    u = u.with_columns(pl.col("unlocked").shift(1).over("gecko_id").alias("p")).filter((pl.col("p") > 0) & (pl.col("unlocked") / pl.col("p") - 1 >= 0.01))
    px = lake.scan("bn_spot_1d").select(pl.col("inst_id").str.replace("USDT$", "").alias("c"), pl.col("ts").dt.date().alias("d"), "close").collect()
    fu = lake.scan("bn_funding").select(pl.col("inst_id").str.replace("USDT$", "").alias("c"), (pl.col("ts") - pl.duration(seconds=1)).dt.date().alias("d"), "funding_rate").group_by("c", "d").agg(pl.col("funding_rate").sum().alias("f")).collect()
    P = {k[0]: dict(zip(g["d"], g["close"], strict=True)) for k, g in px.group_by("c")}
    F = {k[0]: dict(zip(g["d"], g["f"], strict=True)) for k, g in fu.group_by("c")}
    td = datetime.timedelta
    res = []
    for size in (0.01, 0.03):
        ev = u.filter(pl.col("unlocked") / pl.col("p") - 1 >= size)
        for name, a, b in (("前14天", -15, -1), ("前30天", -31, -1), ("后14天", -1, 13)):
            rows, last = [], {}
            for r in ev.iter_rows(named=True):
                c, d = r["symbol"], r["d"]
                if c not in P or c not in F or c == "BTC":
                    continue
                d0, d1 = d + td(a), d + td(b)
                if any(x not in P[c] or x not in P["BTC"] for x in (d0, d1)) or d1 >= datetime.date(2026, 5, 1) or last.get(c, d0) > d0:
                    continue
                span = [d0 + td(i) for i in range(1, (d1 - d0).days + 1)]
                if sum(x in F[c] for x in span) < len(span) * 0.9:
                    continue
                last[c] = d1
                tok, btc = P[c][d1] / P[c][d0] - 1, P["BTC"][d1] / P["BTC"][d0] - 1
                fund = sum(F[c].get(x, 0) - F["BTC"].get(x, 0) for x in span)
                rows.append((d0, c, btc - tok + fund - 0.006, btc - tok))
            net = np.array([x[2] for x in rows])
            ym = np.array([f"{x[0]:%Y-%m}" for x in rows])
            # 对照：同一币种在全部日期上的同窗口平均（小币长期跑输 BTC 的部分）
            ctl = []
            for c in {x[1] for x in rows}:
                ds = sorted(P[c])
                h = b - a
                v = [P["BTC"][x + td(h)] / P["BTC"][x] - P[c][x + td(h)] / P[c][x] for x in ds[60::7] if x + td(h) in P[c]]
                ctl += [(c, np.mean(v))] if v else []
            cm = dict(ctl)
            exc = np.array([x[3] - cm[x[1]] for x in rows if x[1] in cm])
            rng = np.random.default_rng(0)
            um = np.unique(ym)
            grp = [net[ym == m] for m in um]
            bs = np.array([np.concatenate([grp[i] for i in rng.integers(0, len(um), len(um))]).mean() for _ in range(3000)])
            s = np.sort(net)
            y = np.array([x[0].year for x in rows])
            res.append(rec("m6", name, {"解锁占比": size}, {
                "n": len(net), "币种": len({x[1] for x in rows}), "每笔净": round(float(net.mean()), 4), "中位": round(float(np.median(net)), 4),
                "单侧p_按月": round(float((bs <= 0).mean()), 4), "去掉最好5笔": round(float(s[:-5].mean()), 4),
                "扣除该币平时跑输后的毛超额": round(float(exc.mean()), 4), "最差": round(float(s[0]), 3),
                "分年": {int(a_): [int((y == a_).sum()), round(float(net[y == a_].mean()), 4)] for a_ in np.unique(y)}}))
    return res


def m7():
    def daily(ds, sym):
        return lake.scan(ds).with_columns(sym.alias("c"), (pl.col("ts") - pl.duration(seconds=1)).dt.date().alias("d")).group_by("c", "d").agg(pl.col("funding_rate").sum().alias(ds)).collect()
    strip = lambda e: e.str.replace(r"^1000+|^1M", "")  # noqa: E731
    o = daily("okx_funding", pl.col("inst_id").str.replace("-USDT-SWAP", ""))
    b = daily("bn_funding", strip(pl.col("inst_id").str.replace("USDT$", "")))
    vol = lake.scan("bn_spot_1d").select(pl.col("inst_id").str.replace("USDT$", "").alias("c"), pl.col("ts").dt.date().alias("d"), pl.col("quote_volume").alias("q")).collect()
    j = o.join(b, on=["c", "d"]).join(vol, on=["c", "d"]).sort("c", "d").with_columns((pl.col("okx_funding") - pl.col("bn_funding")).alias("x"))
    j = j.with_columns((pl.col("x").rolling_mean(7).over("c") * 365).alias("m"), pl.col("q").rolling_mean(7).over("c").alias("q7"))
    days = sorted(j["d"].unique())
    by = {k[0]: g for k, g in j.group_by("d")}
    by = {d: {r["c"]: (r["x"], r["m"], r["q7"]) for r in g.iter_rows(named=True)} for d, g in by.items()}
    res = []
    for thr in (0.2, 0.4, 0.8):
        for leg in (0.0015, 0.0007):
            pos, out, n, hold = {}, [], 0, []
            for i, d in enumerate(days[1:], 1):
                y, t = by[days[i - 1]], by[d]
                r = 0.0
                for c in list(pos):
                    if c not in t or c not in y or y[c][1] is None or pos[c][0] * y[c][1] <= 0:
                        r -= 2 * leg / 5
                        hold.append((d - pos.pop(c)[1]).days)
                for c, (_, m, q) in sorted(y.items(), key=lambda z: -abs(z[1][1] or 0)):
                    if len(pos) >= 5:
                        break
                    if m is not None and abs(m) >= thr and q and q >= 5e6 and c not in pos and c in t:
                        pos[c] = (np.sign(m), d)
                        n += 1
                        r -= 2 * leg / 5
                r += sum(pos[c][0] * t[c][0] for c in pos) / 5
                out.append(r)
            out = np.array(out)
            ym = np.array([f"{d:%Y-%m}" for d in days[1:]])
            mo = np.sort([out[ym == a].sum() for a in np.unique(ym)])
            yy = np.array([d.year for d in days[1:]])
            res.append(rec("m7", f"阈值{thr:.0%}", {"单边成本": leg}, {
                "年化": round(float(out.mean() * 365), 4), "笔数": n, "持有天数中位": float(np.median(hold or [0])),
                "去掉最好3个月合计": round(float(mo[:-3].sum()), 4), "分年": {int(a): round(float(out[yy == a].sum()), 4) for a in np.unique(yy)}}))
    return res


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    k = sys.argv[1]
    r = globals()[k](*sys.argv[2:])
    (OUT / f"{k}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str))
