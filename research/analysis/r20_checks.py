"""r20 的压力检查：解锁做空的扣减对照与止损、资金费差的价差风险。每个变体记试验。"""
import datetime

import numpy as np
import polars as pl
from r20_market_scan import rec

from lab import lake

td = datetime.timedelta


def unlock():
    """解锁前 14 天做空：同一币种非解锁窗口作对照；同时持仓的真实组合口径（每笔 3 万元、最多 5 笔）。"""
    u = lake.scan("unlock_daily").with_columns(pl.col("ts").dt.date().alias("d")).collect().sort("gecko_id", "ts")
    u = u.with_columns(pl.col("unlocked").shift(1).over("gecko_id").alias("p")).filter((pl.col("p") > 0) & (pl.col("unlocked") / pl.col("p") - 1 >= 0.01))
    px = lake.scan("bn_spot_1d").select(pl.col("inst_id").str.replace("USDT$", "").alias("c"), pl.col("ts").dt.date().alias("d"), "close", "high").collect()
    fu = lake.scan("bn_funding").select(pl.col("inst_id").str.replace("USDT$", "").alias("c"), (pl.col("ts") - pl.duration(seconds=1)).dt.date().alias("d"), "funding_rate").group_by("c", "d").agg(pl.col("funding_rate").sum()).collect()
    P = {k[0]: dict(zip(g["d"], g["close"], strict=True)) for k, g in px.group_by("c")}
    F = {k[0]: dict(zip(g["d"], g["funding_rate"], strict=True)) for k, g in fu.group_by("c")}
    B, FB = P["BTC"], F["BTC"]

    def window(c, d0, h=14):
        d1 = d0 + td(h)
        span = [d0 + td(i) for i in range(1, h + 1)]
        if d1 >= datetime.date(2026, 5, 1) or d0 not in P[c] or d1 not in P[c] or sum(x in F[c] for x in span) < h * 0.9:
            return None
        return B[d1] / B[d0] - P[c][d1] / P[c][d0] + sum(F[c].get(x, 0) - FB.get(x, 0) for x in span)
    ev = {}
    for r in u.iter_rows(named=True):
        if r["symbol"] in P and r["symbol"] in F and r["symbol"] != "BTC":
            ev.setdefault(r["symbol"], []).append(r["d"])
    diff, mon = [], []
    for c, ds in ev.items():
        S = set(ds)
        last = None
        for d in sorted(ds):
            d0 = d - td(15)
            if last and d0 < last:
                continue
            x = window(c, d0)
            if x is None:
                continue
            last = d0 + td(14)
            # 对照：事件前后 120 天内、窗口内及其后一天都没有解锁的同长度窗口
            ctl = []
            for k in range(-120, 121, 7):
                a = d0 + td(k)
                if not any(a <= a + td(i) and (a + td(i)) in S for i in range(0, 17)):
                    y = window(c, a)
                    if y is not None:
                        ctl.append(y)
            if len(ctl) >= 3:
                diff.append(x - np.mean(ctl))
                mon.append(f"{d0:%Y-%m}")
    diff, mon = np.array(diff), np.array(mon)
    um = np.unique(mon)
    rng = np.random.default_rng(0)
    g = [diff[mon == m] for m in um]
    b = np.array([np.concatenate([g[i] for i in rng.integers(0, len(um), len(um))]).mean() for _ in range(3000)])
    rec("m6b", "前14天减同币种无解锁窗口", {"解锁占比": 0.01}, {"有对照的事件": len(diff), "差": round(float(diff.mean()), 4), "单侧p_按月": round(float((b <= 0).mean()), 4),
        "2024年后差": round(float(diff[mon >= "2024"].mean()), 4)})
    # 组合：按日先到先得，最多 5 笔，每笔占资金 20%，空头与 BTC 多头等额
    allev = sorted((d - td(15), c) for c, ds in ev.items() for d in ds)
    for stop in (None, 0.3):
        pos, day, out, dates = {}, datetime.date(2021, 1, 1), [], []
        k = 0
        while day < datetime.date(2026, 4, 30):
            r = 0.0
            for c in list(pos):
                q = pos[c]
                if day not in P[c] or day - td(1) not in P[c]:
                    del pos[c]
                    r -= 0.003 * 0.2
                    continue
                base, bb = P[c][q[0]], B[q[0]]
                r += 0.2 * (-(P[c][day] - P[c][day - td(1)]) / base + (B[day] - B[day - td(1)]) / bb + F[c].get(day, 0) - FB.get(day, 0))
                if day >= q[0] + td(14) or (stop and P[c][day] / base - 1 > stop):
                    del pos[c]
                    r -= 0.003 * 0.2
            while k < len(allev) and allev[k][0] <= day:
                d0, c = allev[k]
                k += 1
                if d0 == day and len(pos) < 5 and c not in pos and day in P[c] and day in F[c]:
                    pos[c] = (day,)
                    r -= 0.003 * 0.2
            out.append(r)
            dates.append(day)
            day += td(1)
        out = np.array(out)
        y = np.array([d.year for d in dates])
        e = np.cumsum(out)
        rec("m6b", "组合5仓", {"止损": stop}, {"年化(单利)": round(float(out.mean() * 365), 4), "夏普": round(float(out.mean() / out.std() * 365 ** .5), 2),
            "最大回撤(单利)": round(float((np.maximum.accumulate(e) - e).max()), 3), "分年": {int(a): round(float(out[y == a].sum()), 3) for a in np.unique(y)}})


def funding():
    """资金费差：把两家永续的价差变动计入（OKX 1 小时线对币安现货日收盘是近似，只看量级），并去掉逐年贡献最大的币。"""
    o = lake.scan("okx_funding").with_columns(pl.col("inst_id").str.replace("-USDT-SWAP", "").alias("c"), (pl.col("ts") - pl.duration(seconds=1)).dt.date().alias("d")).group_by("c", "d").agg(pl.col("funding_rate").sum().alias("o")).collect()
    b = lake.scan("bn_funding").with_columns(pl.col("inst_id").str.replace("USDT$", "").alias("c"), (pl.col("ts") - pl.duration(seconds=1)).dt.date().alias("d")).group_by("c", "d").agg(pl.col("funding_rate").sum().alias("b")).collect()
    j = o.join(b, on=["c", "d"]).with_columns((pl.col("o") - pl.col("b")).alias("x"), pl.col("d").dt.year().alias("y")).sort("c", "d")
    j = j.with_columns(pl.col("x").rolling_mean(7).over("c").shift(1).alias("m"))
    big = j.filter(pl.col("m").abs() * 365 >= 0.4).with_columns((pl.col("m").sign() * pl.col("x")).alias("k"))
    print(big.group_by("y").agg(pl.len().alias("币日"), pl.col("c").n_unique(), (pl.col("k").mean() * 365).alias("后一日年化"), (pl.col("k").median() * 365).alias("中位")).sort("y"))
    print(big.group_by("c").agg(pl.len(), pl.col("k").sum()).sort("k", descending=True).head(12))


if __name__ == "__main__":
    unlock()
    funding()
