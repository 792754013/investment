"""N3 补充判定（C3～C5）、ML 对指数、N7 组合（DEEP2-2026-12-plan.md）。"""
import numpy as np
import pandas as pd
import polars as pl

import r33_cn_xs as x
from lab import lake
from lab.metrics import perf
from r40_misc import CN, monthly, rec, seg

S = pd.read_csv(x.OUT / "n12_ret.csv", index_col=0, parse_dates=True)
sm = pd.read_csv(x.OUT / "ret.csv", index_col=0, parse_dates=True)
idx = lake.scan("idx_long").collect().to_pandas()
I = idx.pivot(index="ts", columns="index", values="close")
I.index = pd.to_datetime(I.index.date)
I = I.reindex(S.index).ffill().pct_change()
pf = lambda r: {k: round(v, 3) for k, v in perf(r, 244).items() if k in ("cagr", "sharpe", "max_dd")}  # noqa: E731
m = monthly(S.join(I[["H00852", "H00300"]]).fillna(0)["2013-02":])
seg13 = {"dev": ("2013-02", "2018-12"), "test": CN["test"]}
for u in ("ML", "ML顶部", "ML:0.5%", "ML顶部:0.5%"):
    rec(f"N2说明:{u}−随机", seg(m[u] - m["随机" + (":0.5%" if "0.5" in u else "")], seg13))
    rec(f"N2说明:{u}−中证1000", seg(m[u] - m["H00852"], seg13))
print(((1 + S[["ML", "ML顶部", "Q", "随机"]].join(I["H00852"]).fillna(0)).groupby(S.index.year).prod() - 1).round(3))


def cal(r, c=.003):
    out = r.index.month.isin([1, 4])
    y = r.where(~out, 0.0)
    y[(out != np.r_[out[0], out[:-1]])] -= c
    return y


M = monthly(sm["SMALL"].dropna())
for g, z in {"去2022～23": M["2019":][~M["2019":].index.year.isin([2022, 2023])], "2024-04起": M["2024-04":], "去2024": M["2019":][M["2019":].index.year != 2024]}.items():
    b = z.index.month.isin([1, 4])
    d = z[~b].mean() - z[b].mean()
    rec("N3:" + g, {"差%": round(d * 100, 2), "t": round(d / np.sqrt(z[~b].var() / (~b).sum() + z[b].var() / b.sum()), 2)})
for g, (a, b, _) in {"dev": ("2013-02", "2018-12", 0), "test": ("2019-01", "2026-04", 0), "2024-04起": ("2024-04", "2026-04", 0)}.items():
    for u in ("ML", "随机"):
        rec(f"N3:{g}:{u}", {"原": pf(S[u][a:b].dropna()), "空仓1、4月": pf(cal(S[u][a:b].dropna())), "空仓且换仓成本0.6%": pf(cal(S[u][a:b].dropna(), .006))})

A = lake.scan("alloc_px").collect().to_pandas()
k = next(c for c in A if A[c].dtype == object or str(A[c].dtype).startswith("str"))
A = A.pivot(index="ts", columns=k, values=next(c for c in ("close", "value") if c in A))
A.index = pd.to_datetime(A.index.date)
g = lake.scan("ext_macro").filter(pl.col("series") == "gold").collect().to_pandas()
g = pd.Series(g.value.to_numpy(), index=pd.to_datetime(g.ts.dt.date))
print("alloc", A.columns.tolist())
fx = A[next(c for c in A if "usd" in c.lower() or "cny" in c.lower())]
bond = A[next(c for c in A if "H11001" in c or "bond" in c.lower() or "全债" in c)]
spx = A[next(c for c in A if "spx" in c.lower())]
r = lambda s: (s := s.dropna().groupby(level=0).last()).reindex(S.index.union(s.index)).ffill().reindex(S.index).pct_change()  # noqa: E731
import r09_trend_families as t9  # noqa: E402

px = t9.load_prices()
C = px["close"][t9.MAJ]
R = C.pct_change(fill_method=None)
b0 = t9.execute(t9.size(t9.ens8(C), R, .5), R)
b0.index = b0.index.tz_localize(None)
eq = (1 + b0.fillna(0)).cumprod()

D = pd.DataFrame({"ML小票": S["ML"], "全债": r(bond), "黄金(人民币)": r(g) + r(fx), "标普(人民币)": r(spx) + r(fx), "B0加密": r(eq)})["2018-06":].fillna(0)
W = D.resample("W").apply(lambda z: (1 + z).prod() - 1)
print("周收益相关\n", W.corr().round(2))


def port(w, D=D, cost=.002):
    """每季度再平衡。"""
    v, out, q = np.array(w, float), [], None
    for d, row in zip(D.index, D.to_numpy()):
        v = v * (1 + row)
        if q is not None and d.quarter != q:
            t = v.sum()
            n = np.array(w) * t
            t -= np.abs(n - v).sum() * cost
            v = np.array(w) * t
        q = d.quarter
        out.append(v.sum())
    return pd.Series(out, index=D.index).pct_change().fillna(0)


iv = 1 / D[:"2020"].std()
sets = {"等权": np.full(5, .2), "波动倒数(只用2018～2020估)": (iv / iv.sum()).to_numpy()}
for n, w in sets.items():
    p = port(w)
    rec("N7:" + n, {"权重": dict(zip(D, w.round(2).tolist())), "2018-06起": pf(p), "2021起": pf(p["2021":]), "分年": ((1 + p).groupby(p.index.year).prod() - 1).round(3).to_dict()})
for c in D:
    print(c, pf(D[c]), "2021起", pf(D[c]["2021":]))
