"""多资产组合复核（COMBO-review-plan.md）。样本内。"""
import json

import numpy as np
import pandas as pd
import polars as pl

import r09_trend_families as t9
from lab import lake, trials
from lab.metrics import perf
from lab.paths import data_root

OUT = data_root() / "research" / "r48_combo"
OUT.mkdir(parents=True, exist_ok=True)


def piv(ds, k, v):
    a = lake.scan(ds).collect().to_pandas().pivot(index="ts", columns=k, values=v)
    a.index = pd.to_datetime(a.index.date)
    return a


I, A = piv("idx_long", "index", "close"), piv("alloc_px", "asset", "close")
N, PX, NAV = piv("cn_etf_nav", "code", "ret"), piv("cn_etf_nav", "code", "close"), piv("cn_etf_nav", "code", "nav")
g = lake.scan("ext_macro").filter(pl.col("series") == "gold").collect().to_pandas()
gold = pd.Series(g.value.to_numpy(), index=pd.to_datetime(g.ts.dt.date)).groupby(level=0).last()
CAL = I["H00300"].dropna().index
C = t9.load_prices()["close"][t9.MAJ]
R = C.pct_change(fill_method=None)
b0 = t9.execute(t9.size(t9.ens8(C), R, .5), R)
b0.index = b0.index.tz_localize(None)
hold = R.mean(axis=1)
hold.index = hold.index.tz_localize(None)


def on(level):
    """任意日历的净值 → A 股交易日收益。"""
    s = level.dropna()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(CAL.union(s.index)).ffill().reindex(CAL).pct_change()


eq = lambda r: (1 + r.fillna(0)).cumprod()  # noqa: E731
fx = A["usdcny"]
f2 = lambda s: on(s.dropna() * fx.dropna().reindex(s.dropna().index.union(fx.dropna().index)).ffill().reindex(s.dropna().index))  # noqa: E731
ml = pd.read_csv(data_root() / "research/r33_cn_xs/n12_ret.csv", index_col=0, parse_dates=True)
X = pd.DataFrame({"沪深300": on(I["H00300"]), "中证1000": on(I["H00852"]), "全债": on(A["cn_bond_all"]), "黄金": f2(gold), "标普": f2(A["spx_price"]), "B0": on(eq(b0)),
                  "ML小票": on(eq(ml["ML"])), "加密持有": on(eq(hold)),
                  "300ETF": on(eq(N["510300"])), "1000ETF": on(eq(N["512100"])), "国债ETF": on(eq(N["511260"])), "黄金ETF": on(eq(N["518880"])), "标普ETF": on(eq(N["513500"]))})
prem = (PX["513500"] / NAV["513500"]).dropna()
prem = prem[(prem > .8) & (prem < 1.5)]


def port(D, w=None, cost=.002, every="Q"):
    D = D.fillna(0)
    w = np.full(D.shape[1], 1 / D.shape[1]) if w is None else np.array(w, float)
    key = D.index.to_period(every)
    v, out, q = w.copy(), [], None
    for k, row in zip(key, D.to_numpy()):
        if q is not None and k != q:  # 上期末收盘后调仓，从今天起按新比例
            t = v.sum()
            v = w * (t - np.abs(w * t - v).sum() * cost)
        v = v * (1 + row)
        q = k
        out.append(v.sum())
    s = pd.Series(out, index=D.index)
    r = s.pct_change()
    r.iloc[0] = s.iloc[0] - 1
    return r


def st(r):
    p = perf(r, 244)
    e = (1 + r).cumprod()
    e = pd.concat([pd.Series([1.0], index=[r.index[0] - pd.Timedelta(days=1)]), e])
    pk = e.cummax()
    under = pd.Series(e.index, index=e.index).where(e >= pk * (1 - 1e-12)).ffill()
    y = e / e.shift(244) - 1
    return {"年化%": round(p["cagr"] * 100, 1), "波动%": round(r.std() * 244**.5 * 100, 1), "夏普": round(p["sharpe"], 2), "回撤%": round(p["max_dd"] * 100, 1),
            "最长未回本(年)": round(float((pd.Series(e.index, index=e.index) - under).max().days / 365), 1), "最差12个月%": round(float(y.min()) * 100, 1)}


def match(r, eqt, bond):
    """波动相同的股债组合（比例用全段估，只作风险对齐）。"""
    lo, hi = 0.0, 1.0
    Z = pd.concat([eqt, bond], axis=1).reindex(r.index)
    for _ in range(18):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if port(Z, [m, 1 - m]).std() < r.std() else (lo, m)
    return port(Z, [lo, 1 - lo]), round(lo, 3)


mon = lambda r: (1 + r).groupby(r.index.to_period("M")).prod() - 1  # noqa: E731


def boot(d, n=20000, L=6):
    d = d.to_numpy()
    rng = np.random.default_rng(0)
    k = int(np.ceil(len(d) / L))
    i = (rng.integers(0, len(d), (n, k))[:, :, None] + np.arange(L)) % len(d)
    m = d[i].reshape(n, -1)[:, :len(d)].mean(1) - d.mean()
    return float((np.sum(m >= d.mean()) + 1) / (n + 1))


def test(name, D, e, b):
    p = port(D)
    q, w = match(p, X[e], X[b])
    d = mon(p) - mon(q)
    o = {"组合": st(p), f"同波动股债(股{w})": st(q), "月差%": round(d.mean() * 100, 2), "p": round(boot(d), 4)}
    print(f"\n## {name}\n", *[f"  {k}: {v}\n" for k, v in o.items()])
    trials.record("r48_combo", variant=name, sample="in_sample", params={"weights": "等权", "rebalance": "Q"}, metrics=o, note="COMBO-review-plan.md")
    return p, q, o


def main():
    lag = pd.DataFrame({k: [X[k].corr(X[f].shift(s)) for s in (-1, 0, 1)] for k, f in {"黄金": "黄金ETF", "标普": "标普ETF", "沪深300": "300ETF"}.items()}, index=["ETF晚1天", "同日", "ETF早1天"])
    print("指数与 ETF 日收益相关\n", lag.round(2))
    w = X["黄金ETF"].nsmallest(3)
    print("黄金 ETF 最差三天", [(str(d.date()), round(v, 3), "国际金价人民币前后三天", X["黄金"].loc[d - pd.Timedelta(days=5):d].round(3).tolist(), "场内价", round(PX["518880"].pct_change().get(d, np.nan), 3)) for d, v in w.items()])
    T = slice("2018-06", "2026-04")
    prod = ["300ETF", "国债ETF", "黄金ETF", "标普ETF", "B0"]
    print("单项 2018-06 起"); print(pd.DataFrame({c: st(X[c][T]) for c in X}).T.to_string())
    print("周相关"); print(X[prod][T].resample("W").apply(lambda z: (1 + z).prod() - 1).corr().round(2).to_string())
    res = {}
    # 问题 1
    base = ["全债", "黄金", "标普", "B0"]
    for a in ("ML小票", "中证1000", "沪深300"):
        res["指数:" + a] = test(f"指数口径五项，A股={a}", X[[a, *base]][T], "沪深300", "全债")[2]
    # 问题 2 / H1
    p1, q1, res["H1"] = test("H1 产品口径五项", X[prod][T], "300ETF", "国债ETF")
    res["产品1000"] = test("产品口径五项，中证1000ETF", X[["1000ETF", *prod[1:]]][T], "300ETF", "国债ETF")[2]
    res["产品四项"] = test("产品口径四项，不含加密", X[prod[:4]][T], "300ETF", "国债ETF")[2]
    # H2
    p2, q2, res["H2"] = test("H2 指数四项 2007 起", X[["沪深300", "全债", "黄金", "标普"]]["2007-01":"2026-04"], "沪深300", "全债")
    # H3
    loo = {}
    for k in prod:
        r = port(X[[c for c in prod if c != k]][T])
        q, w = match(r, X["300ETF"], X["国债ETF"])
        loo["去掉" + k] = {**st(r), "同波动股债年化%": st(q)["年化%"]}
    print("\nH3 逐项去掉"); print(pd.DataFrame(loo).T.to_string())
    lo2 = {}
    F = ["沪深300", "全债", "黄金", "标普"]
    for k in F:
        r = port(X[[c for c in F if c != k]]["2007-01":"2026-04"])
        q, _ = match(r, X["沪深300"], X["全债"])
        lo2["2007起去掉" + k] = {**st(r), "同波动股债年化%": st(q)["年化%"]}
    print(pd.DataFrame(lo2).T.to_string())
    # 问题 3
    yr = lambda r: ((1 + r).groupby(r.index.year).prod() - 1)  # noqa: E731
    print("\n分年 %"); print((pd.DataFrame({"产品五项": yr(p1), "同波动股债": yr(q1), "指数四项": yr(p2), "其股债": yr(q2)}) * 100).round(1).T.to_string())
    # 问题 4
    D = X[prod][T]
    s4 = {}
    for c in (0, .05, .1, .2):
        s4[f"加密{c:.0%}"] = st(port(D, [(1 - c) / 4] * 4 + [c]))
    s4["B0换成一直持有"] = st(port(X[prod[:4] + ["加密持有"]][T]))
    for e, n in (("M", "每月"), ("Y", "每年")):
        s4[n + "再平衡"] = st(port(D, every=e))
    s4["成本0.5%"] = st(port(D, cost=.005))
    for y in (2019, 2020, 2021, 2022, 2023, 2024):
        s4[f"{y}起"] = st(port(D[str(y):]))
    dr = lambda k, a: D.assign(**{k: D[k] - np.log(1 + a) / 244})  # noqa: E731
    s4["黄金每年少10点"] = st(port(dr("黄金ETF", .1)))
    s4["B0每年少15点"] = st(port(dr("B0", .15)))
    s4["五项都少5点"] = st(port(D - .05 / 244))
    s4["B0单日归零后不补"] = None
    z = D.copy()
    k0 = np.where(z.index.year == 2022)[0][0]
    z.iloc[k0, 4] = -1
    z.iloc[k0 + 1:, 4] = 0
    s4["B0单日归零后不补"] = st(port(z))
    print("\n敏感性"); print(pd.DataFrame(s4).T.to_string())
    # 长期四项的危机表现
    F4 = X[F]
    cr = {n: {**{c: round(float((1 + F4[c][a:b]).prod() - 1) * 100, 1) for c in F}, "组合": round(float((1 + p2[a:b]).prod() - 1) * 100, 1)} for n, (a, b) in
          {"2008": ("2008-01", "2008-12"), "2013": ("2013-01", "2013-12"), "2015-06～2016-02": ("2015-06-13", "2016-02"), "2018": ("2018-01", "2018-12"), "2020-02～03": ("2020-02-20", "2020-03-23"), "2022": ("2022-01", "2022-12")}.items()}
    print("\n危机 %"); print(pd.DataFrame(cr).T.to_string())
    # 重抽样：未来 5 年最大回撤分布（产品五项与四项）
    rng = np.random.default_rng(1)
    for n, r in (("产品五项", p1), ("指数四项", p2)):
        x = r.to_numpy()
        i = (rng.integers(0, len(x), (4000, 21))[:, :, None] + np.arange(61)) % len(x)
        e = np.cumprod(1 + x[i].reshape(4000, -1)[:, :1220], axis=1)
        dd = 1 - (e / np.maximum.accumulate(np.maximum(e, 1), axis=1)).min(1)
        res["5年重抽样:" + n] = {"回撤中位%": round(np.median(dd) * 100, 1), "回撤95分位%": round(np.quantile(dd, .95) * 100, 1), "5年亏钱占比": round(float((e[:, -1] < 1).mean()), 3)}
        print(n, res["5年重抽样:" + n])
    q = prem["2018-06":]
    print("标普ETF 场内溢价%：中位", round((q.median() - 1) * 100, 2), "95分位", round((q.quantile(.95) - 1) * 100, 2), "最高", round((q.max() - 1) * 100, 2), "2024年起中位", round((q["2024":].median() - 1) * 100, 2), "期末", round((q.iloc[-1] - 1) * 100, 2))
    ps = sorted([("H1", res["H1"]["p"]), ("H2", res["H2"]["p"])], key=lambda t: t[1])
    adj = {ps[0][0]: min(1, 2 * ps[0][1]), ps[1][0]: max(min(1, 2 * ps[0][1]), ps[1][1])}
    res["判定"] = {"Holm p": adj, "H3": all(v["年化%"] > v["同波动股债年化%"] for v in loo.values())}
    print("\n判定", res["判定"])
    trials.record("r48_combo", variant="敏感性与判定", sample="in_sample", params={"variants": len(s4) + len(loo) + len(lo2)}, metrics={**res["判定"], "逐项去掉": loo, "敏感性": s4}, note="COMBO-review-plan.md")
    json.dump(res | {"逐项去掉": loo, "长期逐项去掉": lo2, "敏感性": s4, "危机": cr}, open(OUT / "res.json", "w"), ensure_ascii=False, indent=1, default=str)
    X.to_parquet(OUT / "x.parquet")
    pd.DataFrame({"H1": p1, "H1基准": q1, "H2": p2, "H2基准": q2}).to_parquet(OUT / "ret.parquet")


if __name__ == "__main__":
    main()
