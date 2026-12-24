"""第二批 N3、N4、N5（DEEP2-2026-12-plan.md）。用法：python r40_misc.py n3|n4|n5"""
import json
import sys

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm

from lab import lake, trials
from lab.metrics import perf
from lab.paths import data_root

ROOT = data_root() / "research"


def nw(x, lag=6):
    """均值的 Newey-West t 和单侧 p。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    e = x - x.mean()
    s = (e**2).mean() + 2 * sum((1 - k / (lag + 1)) * (e[k:] * e[:-k]).sum() / len(x) for k in range(1, min(lag, len(x) - 2) + 1))
    t = x.mean() / np.sqrt(max(s, (e**2).mean() * .5) / len(x))  # 负自相关最多只把方差减半，避免过度乐观
    return round(float(t), 2), round(float(1 - norm.cdf(t)), 4)


def seg(m, segs):
    """m 为月度序列（PeriodIndex）。"""
    out = {}
    for g, (a, b) in segs.items():
        z = m[a:b].dropna()
        t, p = nw(z)
        out[g] = {"月均%": round(z.mean() * 100, 2), "t": t, "p": p, "n": len(z)}
    a, b = segs["test"]
    z = m[a:b]
    z = z[~z.index.year.isin([2022, 2023])]
    out["test去2022～23"] = {"月均%": round(z.mean() * 100, 2), "t": nw(z)[0]}
    z = m["2024-04":]
    out["2024-04起"] = {"月均%": round(z.mean() * 100, 2), "t": nw(z)[0]}
    return out


def rec(name, m, note="第二批"):
    trials.record("r40_deep2", variant=name, sample="in_sample", params={}, metrics=m, note=note)
    print(name, json.dumps(m, ensure_ascii=False), flush=True)


CN = {"dev": ("2010-01", "2018-12"), "test": ("2019-01", "2026-04")}
monthly = lambda r: (1 + r).groupby(r.index.to_period("M")).prod() - 1  # noqa: E731


def n3():
    r = pd.read_csv(ROOT / "r33_cn_xs/ret.csv", index_col=0, parse_dates=True).SMALL.dropna()
    a = pd.read_csv(ROOT / "r33_cn_xs/avoid_ret.csv", index_col=0, parse_dates=True).AVOID
    m = monthly(r)
    for g, (s, e) in CN.items():
        z = m[s:e]
        b = z.index.month.isin([1, 4])
        d = z[~b].mean() - z[b].mean()
        t = d / np.sqrt(z[~b].var() / (~b).sum() + z[b].var() / b.sum())
        rec(f"N3:{g}", {"差%": round(d * 100, 2), "t": round(t, 2), "p": round(1 - norm.cdf(t), 4), "分月均值%": (z.groupby(z.index.month).mean() * 100).round(1).to_dict()})
        x = a[s:e].copy()
        out = x.index.month.isin([1, 4])
        y = x.where(~out, 0.0)
        y[(out != np.r_[False, out[:-1]])] -= .003  # 每次清仓或重建单边约 0.3%
        rec(f"N3:{g}:AVOID空仓1、4月", {"原": {k: round(v, 3) for k, v in perf(x, 244).items() if k in ("cagr", "sharpe", "max_dd")},
                                    "空仓": {k: round(v, 3) for k, v in perf(y, 244).items() if k in ("cagr", "sharpe", "max_dd")}})


def n5():
    import warnings
    warnings.filterwarnings("ignore")
    import r31_perp_xs as e
    X, F, Rx = e.X, e.F.fillna(0), e.Rx
    first = e.C.apply(lambda s: s.first_valid_index())
    t0 = pd.Timestamp("2022-01-20", tz="UTC")
    ev = first[first > t0].sort_values()
    btc = Rx["BTC-USDT-SWAP"].fillna(0)
    bf = F["BTC-USDT-SWAP"]
    for hold in (60, 30):
        for cost in (.0015, .003):
            pnl = pd.Series(0.0, index=X.index)
            live, trades = [], []
            for c, d in ev.items():
                i0 = X.index.get_loc(d) + 3
                live = [x for x in live if x > i0]
                if len(live) >= 20 or i0 + 1 >= len(X) or np.isnan(X[c].iloc[i0]):
                    continue
                w, tot = 1.0, 0.0
                i1 = min(i0 + hold, len(X) - 1)
                hb = 1.0
                for i in range(i0, i1):
                    r = Rx[c].iloc[i]
                    if np.isnan(r):
                        i1 = i
                        break
                    dp = -w * r + w * F[c].iloc[i] + hb * btc.iloc[i] - hb * bf.iloc[i]
                    if i == i0:
                        dp -= 2 * cost
                    pnl.iloc[i] += .05 * dp
                    tot += dp
                    w *= 1 + r
                    hb *= 1 + btc.iloc[i]
                pnl.iloc[max(i1 - 1, i0)] -= .05 * cost * (w + hb)
                tot -= cost * (w + hb)
                trades.append((X.index[i0], c, tot))
                live.append(i1)
            T = pd.DataFrame(trades, columns=["d", "c", "r"])
            pnl = pnl["2022-02-01":]
            pnl.index = pnl.index.tz_localize(None)
            m = pnl.groupby(pnl.index.to_period("M")).sum()
            o = seg(m, {"dev": ("2022-02", "2024-06"), "test": ("2024-07", "2026-04")})
            for g, (a, b) in {"dev": ("2022-02", "2024-06"), "test": ("2024-07", "2026-04")}.items():
                q = perf(pnl[a:b], 365)
                tt = T[(T.d >= a) & (T.d.dt.tz_localize(None) <= pd.Period(b).end_time)].r
                o[g] |= {"年化": round(q["cagr"], 3), "夏普": round(q["sharpe"], 2), "回撤": round(q["max_dd"], 3), "笔数": len(tt), "每笔中位%": round(tt.median() * 100, 1),
                         "每笔平均%": round(tt.mean() * 100, 1), "最差一笔%": round(tt.min() * 100)}
            rec(f"N5:{hold}天:成本{cost}", o)


def n4():
    v = lake.scan("cb_value").select("ts", "bond_code", "conv_premium", "conv_value").collect()
    d = lake.scan("cb_daily").select("ts", "bond_code", "close", "volume").collect().join(v, on=["ts", "bond_code"], how="left")
    lst = lake.scan("cb_list").select("bond_code", "stock_code").collect()
    stk = lake.scan("stock_daily").select("ts", "stock_code", pl.col("close").alias("sc")).collect()
    d = d.join(lst, on="bond_code", how="left").join(stk, on=["ts", "stock_code"], how="left").filter(pl.col("ts") >= pl.datetime(2017, 9, 1, time_zone="UTC"))
    d = d.to_pandas()
    d["ts"] = d.ts.dt.tz_localize(None).dt.normalize()
    d["amt"] = d.close * d.volume
    p = lambda c: d.pivot_table(index="ts", columns="bond_code", values=c).sort_index()  # noqa: E731
    raw = p("close")
    C, A, PR, SC = raw, p("amt").reindex_like(raw), p("conv_premium").reindex_like(raw), p("sc").reindex_like(raw).ffill()
    trd = raw.notna() & (A > 0)
    CF = raw.ffill()
    R = CF.pct_change()
    n = raw.notna().cumsum()
    a20 = A.fillna(0).rolling(20).mean()
    sig = {"双低": -(CF + PR.ffill(limit=5)), "波动": -R.rolling(20).std(), "放量": -(a20 / A.fillna(0).rolling(60, min_periods=20).mean()), "涨幅": -(CF / CF.shift(20) - 1)}
    ok = trd & (CF >= 80) & (SC >= 1.5) & (a20 >= 5e6) & (n >= 20)
    days = raw.index
    ym = days.year * 12 + days.month
    me = [t for t in np.where(np.r_[ym[1:] != ym[:-1], False])[0] if days[t] >= pd.Timestamp("2017-12-25")]
    rk = {k: s.where(ok).rank(axis=1, pct=True) for k, s in sig.items()}
    Q = sum(rk.values()) / 4
    Qr = Q.rank(axis=1, pct=True)
    cf, tr = CF.to_numpy(), trd.to_numpy()
    lastd = np.array([np.where(raw[c].notna())[0][-1] for c in raw])
    ic = {k: [] for k in [*sig, "CBQ"]}
    for a, b in zip(me[:-1], me[1:]):
        f = pd.Series(cf[b + 1] / cf[a + 1] - 1, index=raw.columns)
        for k, z in {**rk, "CBQ": Q}.items():
            ic[k].append(z.iloc[a].corr(f, method="spearman"))
    S = {"dev": ("2018-01", "2021-12"), "test": ("2022-01", "2026-04")}
    for k, z in ic.items():
        rec(f"N4:IC:{k}", seg(pd.Series(z, index=pd.PeriodIndex(days[me[1:]], freq="M")), S))

    def sim(avoid, seed, slip, N=30, cap=75000., order=None):
        g = np.random.default_rng(seed).random(raw.shape[1])
        held, val, cash, eq = [], {}, cap, []
        tg = {}
        for t in me:
            o, q = ok.iloc[t].to_numpy(), Qr.iloc[t].to_numpy()
            keep = [j for j in held if o[j] and (not avoid or q[j] >= .3)]
            c = np.where(o & ((q >= .5) if avoid else np.isfinite(q)))[0]
            c = c[~np.isin(c, keep)]
            c = c[np.argsort((g[c] + t * .618034) % 1)]
            held = keep + c[:N - len(keep)].tolist()
            tg[t + 1] = held
        t0 = min(tg)
        want = []
        fee = lambda x: max(x * .0002, 5) + x * (1e-5 + slip)  # noqa: E731
        for t in range(t0, len(days)):
            for j in list(val):
                val[j] *= cf[t, j] / cf[t - 1, j]
                if t > lastd[j] and lastd[j] < len(days) - 1:
                    cash += val.pop(j) * (1 if cf[t, j] >= 95 else 0)
            if t in tg:
                want = tg[t]
            for j in list(val):
                if j not in want and tr[t, j]:
                    x = val.pop(j)
                    cash += x - fee(x)
            if t in tg:
                each = (cash + sum(val.values())) / N
                for j in want:
                    if tr[t, j] and each - val.get(j, 0) > .2 * each:
                        x = min(each - val.get(j, 0), cash / 1.006)
                        if x > .1 * each:
                            cash -= x + fee(x)
                            val[j] = val.get(j, 0) + x
            eq.append(cash + sum(val.values()))
        s = pd.Series(eq, index=days[t0:])
        return s.pct_change().fillna(0)
    I = lake.scan("cb_index").filter(pl.col("index_code") == "000832").select("ts", "close").collect().to_pandas()
    I = I.assign(ts=I.ts.dt.tz_localize(None).dt.normalize()).set_index("ts").close.reindex(days).ffill().pct_change()
    res = {}
    for nm, slip in (("", .001), ("冲击0.5%", .005)):
        for av in (True, False):
            z = pd.concat([sim(av, s, slip) for s in range(20)], axis=1)
            res[av, nm] = z.mean(axis=1)
            for g, (a, b) in S.items():
                q = [perf(z.iloc[:, i][a:b], 244) for i in range(20)]
                print("N4", nm, "避坑" if av else "随机", g, {k: round(float(np.median([w[k] for w in q])), 3) for k in ("cagr", "sharpe", "max_dd")})
        rec(f"N4:避坑−随机{nm}", seg(monthly(res[True, nm]) - monthly(res[False, nm]), S))
        rec(f"N4:避坑−中证转债{nm}", seg(monthly(res[True, nm]) - monthly(I.reindex(res[True, nm].index).fillna(0)), S))
    print("指数", {g: {k: round(v, 3) for k, v in perf(I[a:b].dropna(), 244).items() if k in ("cagr", "sharpe", "max_dd")} for g, (a, b) in S.items()})
    pd.DataFrame({"CB避坑": res[True, ""], "CB随机": res[False, ""], "转债指数": I}).to_csv(ROOT / "r33_cn_xs/cb_ret.csv")


if __name__ == "__main__":
    {"n3": n3, "n4": n4, "n5": n5}[sys.argv[1]]()
