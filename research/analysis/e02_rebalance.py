"""E2 再平衡规则：沪深300 15%、标普 15%、黄金 10%、债券 60%（用户 2026-12-24 选股票 30%）。样本内，不挑最优。"""
import json

import numpy as np
import pandas as pd

from lab import trials
from lab.paths import data_root
from r48_combo_review import X

OUT = data_root() / "research" / "e02"
OUT.mkdir(parents=True, exist_ok=True)
W = np.array([.15, .60, .10, .15])
D = X[["沪深300", "全债", "黄金", "标普"]]["2007-01":"2026-04"].fillna(0)
V = 300_000.0


def sim(D, months=(), band=None, rel=None, check="M", start=0):
    """months：到这些月的第一个交易日调；band：任一资产偏离目标 ≥ band（绝对点）；rel：偏离 ≥ 目标×rel。
    每次全部调回目标。成本按实付：佣金万 2.5 最低 5 元 + 价差 0.02%。返回净值、调仓次数、成本元、换手。"""
    r = D.to_numpy()[start:]
    ix = D.index[start:]
    m = ix.month.to_numpy()
    first = np.r_[False, m[1:] != m[:-1]]
    h, n, c, tn = W * V, 0, 0.0, 0.0
    out = np.empty(len(r))
    for t in range(len(r)):
        if t and ((first[t] and m[t] in months) or ((band or rel) and (check == "D" or first[t]))):
            s = h.sum()
            dv = np.abs(h / s - W)
            if (first[t] and m[t] in months) or (band and dv.max() >= band) or (rel and (dv / W).max() >= rel):
                q = np.abs(h - W * s)
                q = q[q > 1]
                f = (np.maximum(5, q * .00025) + q * .0002).sum()
                h = W * (s - f)
                n, c, tn = n + 1, c + f / s * V, tn + q.sum() / 2 / s  # 成本折回 30 万规模
        h = h * (1 + r[t])
        out[t] = h.sum() / V
    y = len(r) / 244
    e = np.r_[1, out]
    return {"年化%": (out[-1] ** (1 / y) - 1) * 100, "回撤%": (1 - e / np.maximum.accumulate(e)).max() * 100, "次/年": n / y, "成本元/年": c / y, "换手%/年": tn / y * 100}


Q = (1, 4, 7, 10)
RULES = {"从不调": [{}], "每月": [{"months": range(1, 13)}], "每季": [{"months": tuple((k + j - 1) % 12 + 1 for j in (0, 3, 6, 9))} for k in (1, 2, 3)],
         "每半年": [{"months": (k, k + 6)} for k in range(1, 7)], "每年": [{"months": (k,)} for k in range(1, 13)],
         **{f"偏离{b}点(月查)": [{"band": b / 100}] for b in (2, 3, 4, 5, 6, 7.5, 10)}, **{f"偏离{b}点(日查)": [{"band": b / 100, "check": "D"}] for b in (3, 5, 7.5)},
         **{f"相对{int(b * 100)}%(月查)": [{"rel": b}] for b in (.2, .25, .33, .5)}, **{f"每年+偏离{b}点": [{"months": (k,), "band": b / 100} for k in range(1, 13)] for b in (3, 5)}}
starts = [int(np.searchsorted(D.index, pd.Timestamp(d))) for d in ("2007-01-01", "2007-07-01", "2007-10-16", "2008-07-01", "2010-01-01", "2013-01-01", "2015-06-12", "2018-01-01")]
rows, by = [], {}
for k, v in RULES.items():
    a = pd.DataFrame([sim(D, **p) for p in v])
    al = pd.DataFrame([sim(D, **p, start=s) for p in v[:: max(1, len(v) // 4)] for s in starts])
    n = len(v[:: max(1, len(v) // 4)])
    by[k] = al["年化%"].to_numpy().reshape(n, -1).mean(0)
    rows.append({"规则": k, "年化%": a["年化%"].mean(), "回撤均": a["回撤%"].mean(), "回撤最小": a["回撤%"].min(), "回撤最大": a["回撤%"].max(), "次/年": a["次/年"].mean(), "换手%/年": a["换手%/年"].mean(), "成本元/年": a["成本元/年"].mean(), "8起点年化均": al["年化%"].mean(), "8起点回撤最大": al["回撤%"].max()})
T = pd.DataFrame(rows).set_index("规则")
print(T.round(2).to_string())
print("\n分起点年化"); print(pd.DataFrame(by, index=[str(D.index[s].date()) for s in starts]).T.round(2).to_string())
# 债券 2008 不涨
B = D.copy(); B.loc["2008", "全债"] = 0
print("\n2008 债券不涨时回撤", {k: round(max(sim(B, **p)["回撤%"] for p in RULES[k]), 1) for k in ("每季", "每半年", "每年", "偏离5点(月查)", "每年+偏离5点")})
T.to_csv(OUT / "rules.csv")
trials.record("e02_rebalance", variant=f"{len(RULES)} 类规则", sample="in_sample", params={"weights": W.tolist(), "variants": sum(map(len, RULES.values())), "starts": len(starts)}, metrics=json.loads(T[["年化%", "回撤最大"]].round(2).T.to_json(force_ascii=False)), note="执行研究 E2，描述性，不挑最优")
