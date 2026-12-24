"""D4 的破坏性检查（事后，仅说明）：延迟、市值门槛、流动性门槛、小市值风险、与 B0 相关。30 个种子。"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import r33_cn_xs as x
import r35_cn_avoid as a
from lab import trials
from lab.metrics import perf


def init(kind):
    a.init()
    M, P = a.G["M"], a.G["P"]
    for t in list(P):
        ok, k, q, sm = P[t]
        if kind == "成交额≥2000万":
            ok = ok & (M["amt20"][t] >= 2e7)
        elif kind == "市值≥20亿":
            ok = ok & (M["SIZE"][t] >= 2e9)
        elif kind == "股价3～60元":
            ok = ok & (M["close"][t] >= 3) & (M["close"][t] <= 60)
        P[t] = (ok, k, q, sm)
    a.G["lag"] = 6 if kind == "晚5日成交" else 1


def job(z):
    av, s = z
    return x.bt(a.G["d"], a.G["M"], a.select(s, av, 50, "small"), lag=a.G["lag"])[0]


def main():
    res = {}
    for kind in ["晚5日成交", "成交额≥2000万", "市值≥20亿", "股价3～60元"]:
        with ProcessPoolExecutor(5, initializer=init, initargs=(kind,)) as ex:
            r = list(ex.map(job, [(v, s) for v in (True, False) for s in range(15)]))
        o = {}
        for g, (b, c) in x.SEGS.items():
            f = lambda q: round(float(np.median([perf(z[b:c], 244)["cagr"] for z in q])), 3)  # noqa: E731
            o[g] = {"AVOID": f(r[:15]), "RAND": f(r[15:])}
        res[kind] = o
        trials.record("r36_cn_stress", variant=kind, sample="in_sample", params={"seeds": 15}, metrics=o, note="事后检查")
        print(kind, o, flush=True)
    A = pd.read_csv(x.OUT / "avoid_ret.csv", index_col=0, parse_dates=True)
    w = (1 + A[["AVOID", "RAND", "IDX"]]).cumprod()
    for u in w:
        print(u, "2024-01～02 收益", round(w[u][:"2024-02-07"].iloc[-1] / w[u][:"2023-12-29"].iloc[-1] - 1, 3))
    json.dump(res, open(x.OUT / "stress.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
