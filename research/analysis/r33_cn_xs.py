"""D1：A 股主板个股横截面（DEEP-2026-12-plan.md 第 3 节），样本内。
用法：python r33_cn_xs.py feat | run
"""
import json
import sys

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import rankdata

from lab import lake, trials
from lab.metrics import perf
from lab.paths import data_root

OUT = data_root() / "research" / "r33_cn_xs"
OUT.mkdir(parents=True, exist_ok=True)
CAP = 300_000
SIG = ["SIZE", "TURN", "REV", "VOL", "MAX", "ILLIQ", "MOM", "PVC"]


def feat(ds="cn_stock_1d", lim_expr=None):
    """lim_expr：涨跌停幅度的 polars 表达式，默认 10%。"""
    L = pl.lit(.10) if lim_expr is None else lim_expr
    d = lake.scan(ds).filter(pl.col("volume") > 0, pl.col("close") > 0).sort("code", "ts").collect()
    o = "code"
    d = d.with_columns((pl.col("close") * pl.col("adj")).alias("tr"), pl.col("close").shift(1).over(o).alias("pc"),
                       pl.col("adj").shift(1).over(o).alias("pa"))
    d = d.with_columns((pl.col("tr") / pl.col("tr").shift(1).over(o) - 1).alias("r"), (pl.col("pc") * pl.col("pa") / pl.col("adj")).alias("ref"),
                       (pl.col("amount") / (pl.col("turn") / 100)).alias("fcap"), pl.int_range(pl.len()).over(o).alias("n"))
    lim = lambda k: ((pl.col("ref") * (1 + k) * 100 + 1e-6).round(0) / 100)  # noqa: E731
    d = d.with_columns(((pl.col("close") - lim(.05)).abs() < .006).alias("u5"), ((pl.col("close") - lim(-.05)).abs() < .006).alias("d5"),
                       (pl.col("close") >= lim(L) - .006).alias("up10"), (pl.col("close") <= lim(-L) + .006).alias("dn10"))
    ro = lambda e, w, f, m: getattr(e, f"rolling_{f}")(w, min_samples=m).over(o)  # noqa: E731
    d = d.with_columns(
        (ro((pl.col("u5") | pl.col("d5")).cast(pl.Float64), 60, "sum", 20) >= 2).alias("a"), (ro(pl.col("r").abs(), 60, "max", 20) <= .053).alias("b"),
        ro(pl.col("amount"), 20, "mean", 15).alias("amt20"), ro(pl.col("turn"), 20, "mean", 15).alias("TURN"),
        (pl.col("tr") / pl.col("tr").shift(20).over(o) - 1).alias("REV"), ro(pl.col("r"), 60, "std", 40).alias("VOL"),
        ro(pl.col("r"), 20, "max", 15).alias("MAX"), ro(pl.col("r").abs() / pl.col("amount"), 20, "mean", 15).alias("ILLIQ"),
        (pl.col("tr").shift(20).over(o) / pl.col("tr").shift(240).over(o) - 1).alias("MOM"),
        pl.rolling_corr(pl.col("close"), pl.col("volume"), window_size=20, min_samples=15).over(o).alias("PVC"))
    d = d.with_columns((pl.col("a") & pl.col("b")).alias("st"), pl.col("fcap").alias("SIZE"))
    # ST 涨跌停按 5% 判断
    d = d.with_columns((pl.col("up10") | (pl.col("st") & pl.col("u5"))).alias("lu"), (pl.col("dn10") | (pl.col("st") & pl.col("d5"))).alias("ld"))
    d.select("code", "ts", "close", "tr", "r", "n", "amt20", "st", "lu", "ld", *SIG).write_parquet(OUT / "feat.parquet")
    print(d.shape, d["code"].n_unique(), "极端日收益", d.filter(pl.col("r").abs() > .5, pl.col("n") > 5).shape[0])


def load():
    d = pl.read_parquet(OUT / "feat.parquet").with_columns(pl.col("ts").dt.date().alias("d")).drop("ts")
    days = d["d"].unique().sort().to_list()
    di = {x: i for i, x in enumerate(days)}
    codes = sorted(d["code"].unique().to_list())
    ci = {x: i for i, x in enumerate(codes)}
    i = d["d"].replace_strict(di, return_dtype=pl.Int32).to_numpy()
    j = d["code"].replace_strict(ci, return_dtype=pl.Int32).to_numpy()
    M = {}
    for c in ["close", "tr", "n", "amt20", "st", "lu", "ld", *SIG]:
        a = np.full((len(days), len(codes)), np.nan, dtype=np.float32 if c != "tr" else np.float64)
        a[i, j] = d[c].cast(pl.Float64).to_numpy()
        M[c] = a
    return pd.to_datetime(days), codes, M


def rank(x, ok, sign):
    z = np.full(len(x), np.nan)
    m = ok & np.isfinite(x)
    if m.sum():
        z[m] = rankdata(sign * x[m]) / m.sum()
    return z


SGN = {"SIZE": -1, "TURN": -1, "REV": -1, "VOL": -1, "MAX": -1, "ILLIQ": 1, "MOM": 1, "PVC": -1}


def prep(days, M, start="2009-12-25", amt=5e6):
    ym = days.year * 12 + days.month
    me = np.where(np.r_[ym[1:] != ym[:-1], False])[0]
    me = [t for t in me if days[t] >= pd.Timestamp(start)]
    out = {}
    for t in me:
        ok = np.isfinite(M["close"][t]) & (M["n"][t] >= 250) & (M["amt20"][t] >= amt) & (M["close"][t] >= 2) & (M["st"][t] != 1)
        k = {s: rank(M[s][t], ok, SGN[s]) for s in SIG}
        q = (k["TURN"] + k["REV"] + k["VOL"] + k["MAX"]) / 4
        out[t] = (ok, k, q, k["SIZE"] > 2 / 3)
    return out


def pick(P, kind, n):
    sel = {}
    for t, (ok, k, q, sm) in P.items():
        s = {"QUIET": np.where(sm, q, np.nan), "QUIET_ALL": q}.get(kind)
        if kind == "SMALL":
            sel[t] = np.where(sm & ok)[0]
        elif kind == "ALL":
            sel[t] = np.where(ok)[0]
        else:
            v = np.where(np.isfinite(s))[0]
            sel[t] = v[np.argsort(-s[v], kind="stable")[:n]]
    return sel


def bt(days, M, sel, lag=1, slip=.002, small_ticket=True, rate=.0003, stamp_fix=None, gone=None):
    """逐日盯市；按金额成交（不计整手误差）。返回日收益。gone：真正退市的列，None 表示停止交易即视为退市。"""
    tr = pd.DataFrame(M["tr"]).ffill().to_numpy()
    traded = np.isfinite(M["close"])
    lu, ld = M["lu"] == 1, M["ld"] == 1
    lastday = np.array([np.where(traded[:, j])[0][-1] for j in range(traded.shape[1])])
    T = len(days)
    if gone is not None:
        lastday = np.where(gone, lastday, T)
    exe = {t + lag: s for t, s in sel.items() if t + lag < T}
    t0 = min(exe)
    val, cash, eq, pend = {}, float(CAP), [], set()
    fee = lambda a: max(a * rate, 5.0) if small_ticket else a * rate  # noqa: E731
    turn = 0.0
    for t in range(t0, T):
        for j in list(val):
            val[j] *= tr[t, j] / tr[t - 1, j]
            if t == lastday[j] + 1 and t < T - 1:  # 退市：再扣 50%
                cash += val.pop(j) * .5
                pend.discard(j)
        stamp = stamp_fix or (.001 if days[t] < pd.Timestamp("2023-08-28") else .0005)

        def sell(j, a):
            nonlocal cash, turn
            cash += a - fee(a) - a * (stamp + 6.4e-5 + slip)
            turn += a
        for j in list(pend):
            if j in val and traded[t, j] and not ld[t, j]:
                sell(j, val.pop(j))
                pend.discard(j)
        if t in exe:
            want = set(exe[t].tolist())
            pend -= want
            tot = cash + sum(val.values())
            tg = tot / max(len(want), 1)
            for j in list(val):
                if j not in want:
                    if traded[t, j] and not ld[t, j]:
                        sell(j, val.pop(j))
                    else:
                        pend.add(j)
                elif val[j] > tg * 1.2 and traded[t, j] and not ld[t, j]:
                    a = val[j] - tg
                    sell(j, a)
                    val[j] -= a
            for j in want:
                if traded[t, j] and not lu[t, j]:
                    a = tg - val.get(j, 0.0)
                    if a > .2 * tg:
                        a = min(a, cash / (1 + slip + .0006))
                        if a > .1 * tg:
                            c = fee(a) + a * (6.4e-5 + slip)
                            cash -= a + c
                            val[j] = val.get(j, 0.0) + a
                            turn += a
        eq.append(cash + sum(val.values()))
    s = pd.Series(eq, index=days[t0:])
    r = s.pct_change()
    r.iloc[0] = s.iloc[0] / CAP - 1
    return r, turn / 2 / s.mean() / (len(s) / 244)


def mboot(x, block=6, n=5000):
    x = np.asarray(x)
    g = np.random.default_rng(0)
    st = g.integers(0, len(x) - block + 1, (n, len(x) // block))
    return float((x[(st[:, :, None] + np.arange(block)).reshape(n, -1)].mean(1) <= 0).mean())


SEGS = {"dev": ("2010-01-01", "2018-12-31"), "test": ("2019-01-01", "2026-04-30"), "post202404": ("2024-04-01", "2026-04-30")}


def run():
    days, codes, M = load()
    P = prep(days, M)
    idx = lake.scan("idx_long").collect().to_pandas()
    k = next(c for c in idx.columns if c not in ("ts", "close"))
    I = idx.pivot(index="ts", columns=k, values="close")
    I.index = pd.to_datetime(I.index.date)
    I = I.reindex(days).ffill().pct_change()
    c1000 = next(c for c in I if "852" in c or "H00852" in c)
    c500 = next(c for c in I if "905" in c)
    print("池平均只数", np.mean([v[0].sum() for v in P.values()]), "首末", [int(P[t][0].sum()) for t in (min(P), max(P))])
    # 单信号秩相关：信号次日收盘 → 下次调仓次日收盘
    tr = pd.DataFrame(M["tr"]).ffill().to_numpy()
    ts = sorted(P)
    ic = {s: [] for s in [*SIG, "QUIET_ALL", "QUIET(小市值内)"]}
    for a, b in zip(ts[:-1], ts[1:]):
        f = tr[b + 1] / tr[a + 1] - 1
        ok, kk, q, sm = P[a]
        for s, v in {**kk, "QUIET_ALL": q, "QUIET(小市值内)": np.where(sm, q, np.nan)}.items():
            m = np.isfinite(v) & np.isfinite(f)
            ic[s].append((days[a], np.corrcoef(rankdata(v[m]), rankdata(f[m]))[0, 1]))
    icr = {}
    for s, v in ic.items():
        z = pd.Series(dict(v))
        icr[s] = {g: (round(z[a:b].mean(), 4), round(z[a:b].mean() / z[a:b].std() * np.sqrt(len(z[a:b])), 1)) for g, (a, b) in SEGS.items()}
        trials.record("r33_cn_xs", variant=f"IC:{s}", sample="in_sample", params={}, metrics=icr[s], note="D1 初筛")
    print("秩相关 (均值, t)")
    for s, v in icr.items():
        print("  ", s, v)
    res = {}
    ser = {}
    cfg = {"QUIET30": ("QUIET", 30, {}), "QUIET20": ("QUIET", 20, {}), "QUIET50": ("QUIET", 50, {}), "QUIET30_lag5": ("QUIET", 30, {"lag": 6}),
           "QUIET30_slip0.5%": ("QUIET", 30, {"slip": .005}), "QUIET_ALL30": ("QUIET_ALL", 30, {}),
           "SMALL": ("SMALL", 0, {"small_ticket": False}), "ALL": ("ALL", 0, {"small_ticket": False})}
    for name, (kind, n, kw) in cfg.items():
        ser[name], to = bt(days, M, pick(P, kind, n), **kw)
        res[name] = {"年换手": round(to, 1)}
    ser["中证1000全收益"], ser["中证500全收益"] = I[c1000], I[c500]
    S = pd.DataFrame(ser)
    S.to_csv(OUT / "ret.csv")
    for name in S:
        o = res.setdefault(name, {})
        for g, (a, b) in SEGS.items():
            x = S[name][a:b].dropna()
            y = S["中证1000全收益"][a:b].reindex(x.index).fillna(0)
            p = perf(x, 244)
            mx = (1 + x).groupby(x.index.strftime("%Y-%m")).prod() - (1 + y).groupby(y.index.strftime("%Y-%m")).prod()
            yr = (1 + x).groupby(x.index.year).prod() - (1 + y).groupby(y.index.year).prod()
            o[g] = {"年化": round(p["cagr"], 3), "夏普": round(p["sharpe"], 2), "回撤": round(p["max_dd"], 3), "超额p": round(mboot(mx), 3),
                    "去最好年超额均值": round(float(yr.drop(yr.idxmax()).mean()), 3)}
        trials.record("r33_cn_xs", variant=name, sample="in_sample", params={}, metrics=o, note="D1 初筛")
        print(name, o)
    print(((1 + S[["QUIET30", "SMALL", "ALL", "中证1000全收益"]]).groupby(S.index.year).prod() - 1).round(3))
    json.dump({"ic": icr, "bt": res}, open(OUT / "res.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    {"feat": feat, "run": run}[sys.argv[1]]()
