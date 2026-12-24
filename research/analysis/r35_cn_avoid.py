"""D4：避坑组合 AVOID 对随机对照 RAND（DEEP-2026-12-plan.md 第 7 节）。用法：python r35_cn_avoid.py"""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

import r33_cn_xs as x
from lab import lake, trials
from lab.metrics import perf

G = {}


def init():
    G["d"], _, G["M"] = x.load()
    G["P"] = x.prep(G["d"], G["M"])


def select(seed, avoid, n, tier):
    """tier: small=最小 1/3；mid=中间 1/3。SIZE 排名越大越小。"""
    g = np.random.default_rng(seed)
    lo, hi, klo, khi = {"small": (2 / 3, 1.01, .5, 1.01), "mid": (1 / 3, 2 / 3, 1 / 6, 5 / 6)}[tier]
    pri = g.random(G["M"]["tr"].shape[1])
    held, sel = np.array([], int), {}
    for t in sorted(G["P"]):
        ok, k, q, _ = G["P"][t]
        s = np.nan_to_num(k["SIZE"], nan=-1)
        inn = ok & (s > lo) & (s <= hi) & np.isfinite(q)
        if inn.sum() < 100:
            continue
        rk = np.full(len(s), np.nan)
        rk[inn] = pd.Series(q[inn]).rank(pct=True)
        thr = np.sort(q[inn])
        r_all = np.searchsorted(thr, np.nan_to_num(q, nan=-1)) / len(thr)  # 已出池的按同一标尺比
        keep = [j for j in held if ok[j] and klo < s[j] <= khi and (not avoid or r_all[j] >= .3)]
        cand = np.where(inn & ((rk >= .5) if avoid else True))[0]
        cand = cand[~np.isin(cand, keep)]
        cand = cand[np.argsort((pri[cand] + t * .6180339887) % 1)]
        held = np.array(keep + cand[: max(n - len(keep), 0)].tolist(), int)
        sel[t] = held
    return sel


def one(cfg, seed):
    avoid, n, tier, slip = cfg
    r, to = x.bt(G["d"], G["M"], select(seed, avoid, n, tier), slip=slip)
    return r, to


def main():
    trials.record("r30_deep", variant="protocol_D4", sample="in_sample", metrics={}, note="D4 计算前登记",
                  params={"plan_sha256": hashlib.sha256(open("docs/research/DEEP-2026-12-plan.md", "rb").read()).hexdigest()})
    cfgs = {"AVOID": (True, 50, "small", .002), "RAND": (False, 50, "small", .002), "AVOID_0.5%": (True, 50, "small", .005), "RAND_0.5%": (False, 50, "small", .005),
            "AVOID_mid": (True, 50, "mid", .002), "RAND_mid": (False, 50, "mid", .002), "AVOID_30": (True, 30, "small", .002), "RAND_30": (False, 30, "small", .002)}
    out, avg = {}, {}
    idx = lake.scan("idx_long").collect().to_pandas()
    I = idx[idx["index"] == "H00852"].set_index("ts").close
    I.index = pd.to_datetime(I.index.date)
    with ProcessPoolExecutor(6, initializer=init) as ex:
        for name, c in cfgs.items():
            ns = 100 if name in ("AVOID", "RAND") else 30
            z = list(ex.map(partial(one, c), range(ns), chunksize=2))
            R = pd.concat([a for a, _ in z], axis=1)
            avg[name] = R.mean(axis=1)
            o = {"年换手": round(float(np.mean([b for _, b in z])), 2)}
            for g, (a, b) in x.SEGS.items():
                p = [perf(R[c2][a:b], 244) for c2 in R.columns] if R.columns.is_unique else [perf(R.iloc[:, i][a:b], 244) for i in range(R.shape[1])]
                cg = np.array([q["cagr"] for q in p])
                o[g] = {"年化中位": round(float(np.median(cg)), 3), "10～90%": [round(float(v), 3) for v in np.quantile(cg, [.1, .9])],
                        "夏普中位": round(float(np.median([q["sharpe"] for q in p])), 2), "回撤中位": round(float(np.median([q["max_dd"] for q in p])), 3)}
            out[name] = o
            trials.record("r35_cn_avoid", variant=name, sample="in_sample", params={"n": c[1], "tier": c[2], "slip": c[3], "seeds": ns}, metrics=o, note="D4")
            print(name, o, flush=True)
    A = pd.DataFrame(avg)
    A["IDX"] = I.reindex(A.index).ffill().pct_change().fillna(0)
    A.to_csv(x.OUT / "avoid_ret.csv")
    mo = (1 + A).groupby(A.index.to_period("M")).prod() - 1
    yr = (1 + A).groupby(A.index.year).prod() - 1
    st = {}
    for u, v in [("AVOID", "RAND"), ("AVOID", "IDX"), ("RAND", "IDX"), ("AVOID_0.5%", "RAND_0.5%"), ("AVOID_0.5%", "IDX"), ("AVOID_mid", "RAND_mid"), ("AVOID_mid", "IDX")]:
        for g, (a, b) in x.SEGS.items():
            m = (mo[u] - mo[v])[a:b]
            y = (yr[u] - yr[v]).loc[int(a[:4]):int(b[:4])]
            st[f"{u}-{v}:{g}"] = {"月均差%": round(float(m.mean() * 100), 2), "t": round(float(m.mean() / m.std() * np.sqrt(len(m))), 2), "p": round(x.mboot(m), 4),
                                  "去最好年": round(float(y.drop(y.idxmax()).mean()), 3), "正年": f"{int((y > 0).sum())}/{len(y)}"}
            print(f"{u}-{v}:{g}", st[f"{u}-{v}:{g}"])
    print(yr[["AVOID", "RAND", "AVOID_mid", "IDX"]].round(3))
    trials.record("r35_cn_avoid", variant="paired", sample="in_sample", params={}, metrics=st, note="D4 配对")
    json.dump({"cfg": out, "paired": st}, open(x.OUT / "avoid.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
