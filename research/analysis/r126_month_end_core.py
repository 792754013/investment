"""D37 / D40 共用：取数、债券收益拼接、论文的再平衡信号（Harvey、Mazzoleni、Melone，NBER 33554 附录 B）。"""
import numpy as np
import polars as pl

from lab import lake


def ret(x):
    return np.r_[np.nan, x[1:] / x[:-1] - 1]


def par_ret(y, T=10.0):
    """10 年期恒定期限收益率换算的日回报：昨天平价发行的 T 年债按今天收益率重估，加一天票息。"""
    y0, y1, n = y[:-1], y[1:], int(2 * T)
    v = (1 + y1 / 2) ** -n
    return np.r_[np.nan, y0 / y1 * (1 - v) + v - 1 + y0 / 252]


def load() -> dict:
    d = lake.scan("d10_us_daily").collect()
    a = d.pivot(on="series", index="ts", values="adj").sort("ts")
    o = (d.filter(pl.col("series").is_in(["SPY", "IEF", "TLT"]))
         .with_columns((pl.col("open") * pl.col("adj") / pl.col("close")).alias("ao"))
         .pivot(on="series", index="ts", values="ao").rename({k: k + "_o" for k in ("SPY", "IEF", "TLT")}))
    y = lake.scan("ext_macro").filter(pl.col("series") == "us10y").select("ts", pl.col("value").alias("y10")).collect()
    w = (a.join(o, on="ts", how="left").join(y, on="ts", how="left").filter(pl.col("SPY").is_not_null()).sort("ts")
         .with_columns(pl.col("y10", "IRX").forward_fill()))
    g = lambda c: w[c].to_numpy().astype(float)  # noqa: E731
    R = {c: ret(g(c)) for c in ("SPY", "SP500TR", "ES_F", "ZN_F", "IEF", "TLT", "VFITX", "VUSTX", "ZB_F", "SHY")}
    R["P10"] = par_ret(g("y10") / 100)
    # 债券腿：IEF 上市前（2002-07-30 以前）用 10 年期收益率换算；TLT 上市前用 VUSTX（先锋长期国债基金净值）
    R["B10"] = np.where(np.isnan(R["IEF"]), R["P10"], R["IEF"])
    R["B20"] = np.where(np.isnan(R["TLT"]), R["VUSTX"], R["TLT"])
    irx = g("IRX") / 100
    ts = w["ts"].dt.date().to_numpy()
    gap = np.r_[1, (ts[1:] - ts[:-1]).astype("timedelta64[D]").astype(int)]
    R["RF"] = np.r_[np.nan, irx[:-1]] * gap / 360  # 前一天的 3 个月国库券利率 × 日历天数
    ym = ts.astype("datetime64[M]")
    n = len(ts)
    # 月内倒数第几天（1 = 最后一个交易日）和正数第几天
    last = np.zeros(n, int); first = np.zeros(n, int)
    for m in np.unique(ym):
        i = np.where(ym == m)[0]
        first[i] = np.arange(1, len(i) + 1); last[i] = np.arange(len(i), 0, -1)
    return {"ts": ts, "ym": ym, "R": R, "last": last, "first": first, "w": w}


DELTAS = np.round(np.arange(0, 2.51, 0.1), 1) / 100


def threshold(rs, rb, deltas=DELTAS, mode="same", target=0.6):
    """阈值信号，按 deltas 平均。mode：same = 当天偏离超过阈值即当天收盘调回，次日从 60% 起重新漂移；
    lit = 附录 B 字面（次日权重直接等于 60%，次日的涨跌不计入）。"""
    S = np.zeros((len(deltas), len(rs)))
    w = np.full(len(deltas), target)
    for t in range(1, len(rs)):
        reb = np.abs(w - target) > deltas if mode == "lit" else np.abs(w - target) >= deltas
        w0 = np.where(reb, target, w)
        a = w0 * (1 + rs[t]); wn = a / (a + (1 - w0) * (1 + rb[t]))
        w = np.where(reb, target, wn) if mode == "lit" else wn
        S[:, t] = w - target
    return S


def calendar(rs, rb, last, mode="same", target=0.6):
    s = np.zeros(len(rs)); w = target
    for t in range(1, len(rs)):
        reb = last[t - 1] == 1
        w0 = target if reb else w
        a = w0 * (1 + rs[t]); wn = a / (a + (1 - w0) * (1 + rb[t]))
        w = target if (reb and mode == "lit") else wn
        s[t] = w - target
    return s
