"""r49 核对：再平衡频率和月份、独立写法、分散起点。"""
import numpy as np
import pandas as pd

from lab import trials
from r48_combo_review import X, port, st
from r49_loss_cap import F, drift

D = X[F]["2007-01":"2026-04"].fillna(0)


def sim(D, w, months, cost=.002):
    """独立写法：分段累乘，每段首日前调仓。"""
    w = np.array(w, float)
    m = D.index.month
    new = np.r_[False, (m[1:] != m[:-1]) & np.isin(m[1:], months)]
    seg = np.cumsum(new)
    lv, out, prev = 1.0, [], None
    for s in np.unique(seg):
        if prev is not None:
            lv *= 1 - np.abs(prev / prev.sum() - w).sum() * cost
        g = (1 + D.to_numpy()[seg == s]).cumprod(0) * w
        out.append(lv * g.sum(1))
        lv, prev = out[-1][-1], g[-1]
    return pd.Series(np.concatenate(out), index=D.index)


def dd(e):
    e = np.r_[1, e.to_numpy()]
    return (1 - e / np.maximum.accumulate(e)).max() * 100


Q = [1, 4, 7, 10]
G = pd.read_csv("data/research/r49_loss_cap/grid.csv")
err = max(abs(dd(sim(D, r[F] / 100, Q)) - r["回撤"]) for _, r in G.iterrows())
print("两种写法回撤最大差(点)", round(err, 3))
fr = {"每月": list(range(1, 13)), "每季": Q, **{f"每年{k}月": [k] for k in (1, 4, 7, 10)}}
B = D.copy(); B.loc["2008", "全债"] = 0
rows = []
for s in (10, 15, 20, 25, 30, 35, 40):
    for g in (0, 10, 20):
        w = np.array([s / 2, 100 - s - g, g, s / 2]) / 100
        rows.append({"股票": s, "黄金": g, **{k: round(dd(sim(D, w, v)), 1) for k, v in fr.items()}, "每季_债08不涨": round(dd(sim(B, w, Q)), 1), "季年化": st(port(D, w))["年化%"],
                     "保守年化": st(port(D.assign(黄金=drift(D["黄金"], .05), 标普=drift(D["标普"], .07), 全债=drift(D["全债"], .025)), w))["年化%"]})
R = pd.DataFrame(rows)
print(R.to_string(index=False))
R.to_csv("data/research/r49_loss_cap/freq.csv", index=False)
ok = G[G["最严回撤"] <= 20]
print("\n全过 20 个"); print(ok[[*F, "年化", "回撤", "最严回撤", "2008年", "未回本年", "保守年化", "2018起年化"]].sort_values(["股票"] if 0 else F).to_string(index=False))
h = G[(G["回撤"] <= 20) & (G["最严回撤"] > 20)]
print("\n只过历史"); print(h[[*F, "年化", "回撤", "最严回撤", "保守年化"]].to_string(index=False))
trials.record("r49_loss_cap", variant="再平衡频率与月份", sample="in_sample", params={"rows": len(R), "freq": len(fr)}, metrics={"写法最大差": round(float(err), 3)}, note="核对，不挑最优")
