"""最多亏 20% 时有哪些配置（描述性筛选，样本内，不挑最优）。

网格：沪深300、全债、黄金、标普，每 10% 一档，共 286 个；2007-01～2026-04，每季再平衡，双边各 0.2%。
亏损压力：① 历史回撤；② 2008 年债券收益记 0（当年债券大涨，帮了忙）；③ 加密部分全部亏光，且与四项最差时点同时发生。
收益压力：黄金 5%、标普 7%、债券 2.5%（均为假设，波动保持原样），沪深300 用历史值。
"""
import itertools
import json

import numpy as np
import pandas as pd

from lab import trials
from lab.paths import data_root
from r48_combo_review import X, port, st

OUT = data_root() / "research" / "r49_loss_cap"
OUT.mkdir(parents=True, exist_ok=True)
F = ["沪深300", "全债", "黄金", "标普"]
E = ["300ETF", "国债ETF", "黄金ETF", "标普ETF"]
CAP = 20.0


def drift(s, a):
    """把年化（几何）改成 a，保留波动。"""
    lg = np.log1p(s.fillna(0))
    return np.expm1(lg - lg.mean() + np.log1p(a) / 244)


def main():
    D = X[F]["2007-01":"2026-04"].fillna(0)
    P = X[E]["2018-06":"2026-04"].fillna(0)
    S = D.copy()
    S.loc["2008", "全债"] = 0.0
    L = D.assign(黄金=drift(D["黄金"], .05), 标普=drift(D["标普"], .07), 全债=drift(D["全债"], .025))
    print("单项 2007 起\n", pd.DataFrame({c: st(D[c]) for c in F}).T.to_string())
    print("假设后单项年化", {c: st(L[c])["年化%"] for c in F})
    rows = []
    for a, b, g in itertools.product(range(11), repeat=3):
        u = 10 - a - b - g
        if u < 0:
            continue
        w = np.array([a, b, g, u]) / 10
        r = port(D, w)
        h, z, l5, p = st(r), st(port(S, w)), st(port(L, w)), st(port(P, w))
        rows.append(dict(zip(F, (np.array([a, b, g, u]) * 10).tolist())) | {"年化": h["年化%"], "回撤": h["回撤%"], "回撤_债券08不涨": z["回撤%"], "2008年": round(((1 + r["2008"]).prod() - 1) * 100, 1),
                    "最差12月": h["最差12个月%"], "未回本年": h["最长未回本(年)"], "保守年化": l5["年化%"], "保守回撤": l5["回撤%"], "2018起年化": p["年化%"], "2018起回撤": p["回撤%"]})
    T = pd.DataFrame(rows)
    T["股票"] = T["沪深300"] + T["标普"]
    T["最严回撤"] = T[["回撤", "回撤_债券08不涨", "保守回撤"]].max(axis=1)
    for c in (5, 10):
        T[f"加{c}%加密亏光"] = (c + (100 - c) / 100 * T["最严回撤"]).round(1)
    T.to_csv(OUT / "grid.csv", index=False)
    ok, ok2 = T[T["回撤"] <= CAP], T[T["最严回撤"] <= CAP]
    print("\n历史回撤≤20:", len(ok), " 三种口径都≤20:", len(ok2), "/", len(T))
    print("\n按股票占比：过关数/总数"); print(T.groupby("股票").apply(lambda q: pd.Series({"总": len(q), "历史过": (q["回撤"] <= CAP).sum(), "全过": (q["最严回撤"] <= CAP).sum(), "回撤最小": q["回撤"].min(), "回撤最大": q["回撤"].max()}), include_groups=False).to_string())
    print("\n按黄金占比（全过者）年化/保守年化/最严回撤 中位"); print(ok2.groupby("黄金")[["年化", "保守年化", "最严回撤"]].median().to_string())
    # 示意：股票中外各半，按股票与黄金比例排成规则表（不按收益挑）
    q = T[(T["沪深300"] == T["标普"]) & T["股票"].isin([0, 20, 40, 60]) & T["黄金"].isin([0, 10, 20, 30])]
    print("\n股票中外各半"); print(q.sort_values(["股票", "黄金"]).to_string(index=False))
    # 加密：产品口径实际历史
    PP = X[[*E, "B0"]]["2018-06":"2026-04"].fillna(0)
    cx = {f"{w}+加密{c}%": st(port(PP, [*(np.array(w) / 100 * (1 - c / 100)), c / 100])) for w in ([10, 70, 10, 10], [20, 50, 10, 20], [20, 40, 20, 20], [20, 60, 0, 20]) for c in (0, 5, 10)}
    print("\n加密（真实基金 2018-06 起）"); print(pd.DataFrame(cx).T.to_string())
    trials.record("r49_loss_cap", variant="四资产网格 286 个", sample="in_sample", params={"step": 10, "cap": CAP, "scenarios": 4, "crypto_rows": len(cx)}, metrics={"历史过": len(ok), "全过": len(ok2)}, note="描述性筛选，不挑最优")
    json.dump({"加密": cx}, open(OUT / "res.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
