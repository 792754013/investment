"""N8 大中市值、N9 加密横截面的机器学习（DEEP2-2026-12-plan.md 补充登记）。用法：python r43_ml_ext.py n8|n9"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from lab.metrics import perf
from r40_misc import CN, monthly, nw, rec, seg


def n8sel(lo, hi, ml, seed, n=50):
    import r41_cn_ml as a
    pri = np.random.default_rng(seed).random(a.G["M"]["tr"].shape[1])
    held, sel = np.array([], int), {}
    for t in sorted(a.G["Z"]):
        z = a.G["Z"][t]
        if "ml" not in z:
            continue
        ok, s, sz = z["ok"], z["ml"], np.nan_to_num(z["SIZE"], nan=-1)
        inn = ok & (sz > lo) & (sz <= hi) & np.isfinite(s) & np.isfinite(z["fu"])
        if inn.sum() < 100:
            continue
        srt = np.sort(s[inn])
        r = np.searchsorted(srt, np.nan_to_num(s, nan=-9), side="right") / len(srt)
        keep = [j for j in held if ok[j] and lo - 1 / 6 < sz[j] <= hi + 1 / 6 and np.isfinite(s[j]) and (not ml or r[j] >= .3)]
        c = np.where(inn & ((r >= .5) if ml else True))[0]
        c = c[~np.isin(c, keep)]
        c = c[np.argsort((pri[c] + t * .6180339887) % 1)]
        held = np.array(keep + c[: max(n - len(keep), 0)].tolist(), int)
        sel[t] = held
    return sel


def n8job(k):
    import r33_cn_xs as x
    import r41_cn_ml as a
    lo, hi, ml, slip, seed = k
    return x.bt(a.G["d"], a.G["M"], n8sel(lo, hi, ml, seed), slip=slip)[0]


def n8():
    import r33_cn_xs as x
    import r41_cn_ml as a
    sg = {"dev": ("2013-02", "2018-12"), "test": CN["test"]}
    out = {}
    with ProcessPoolExecutor(4, initializer=a.init) as ex:
        for nm, lo, hi in (("大1/3", -.01, 1 / 3), ("中1/3", 1 / 3, 2 / 3)):
            for slip in (.002, .005):
                R = {ml: list(ex.map(n8job, [(lo, hi, ml, slip, s) for s in range(12)])) for ml in (True, False)}
                m = {k: pd.concat(v, axis=1).mean(axis=1) for k, v in R.items()}
                out[f"{nm}ML{slip}"], out[f"{nm}随机{slip}"] = m[True], m[False]
                o = seg(monthly(m[True]) - monthly(m[False]), sg)
                for g, (b, c) in x.SEGS.items():
                    o.setdefault("年化:" + g, {})
                    for k, v in R.items():
                        q = [perf(r[b:c], 244) for r in v]
                        o["年化:" + g]["ML" if k else "随机"] = [round(float(np.median([w[f] for w in q])), 3) for f in ("cagr", "sharpe", "max_dd")]
                rec(f"N8:{nm}:冲击{slip}", o)
    pd.DataFrame(out).to_csv(x.OUT / "n8_ret.csv")


def n9():
    import lightgbm as lgb

    import r31_perp_xs as e
    ok = (e.ageL >= 30) & e.X.notna()
    u = e.q30.where(ok).rank(axis=1, ascending=False) <= 60
    f = {k: v.where(u).rank(axis=1, pct=True) for k, v in e.raw.items()}
    mons = [d for d in e.C.index if d.dayofweek == 0 and d >= e.S0]
    X, Y, N = [], [], []
    for i, d in enumerate(mons):
        a = pd.DataFrame({k: v.loc[d] for k, v in f.items()}).dropna()
        y = e.X.loc[mons[i + 1], a.index] / e.X.loc[d, a.index] - 1 if i + 1 < len(mons) else pd.Series(np.nan, a.index)
        X.append(a.to_numpy())
        Y.append(y.rank(pct=True).to_numpy())
        N.append(a.index)
    S = pd.DataFrame(np.nan, index=e.C.index, columns=e.C.columns)
    ic = {}
    for i in range(53, len(mons), 13):
        a, b = np.vstack(X[: i - 1]), np.concatenate(Y[: i - 1])
        g = np.isfinite(b)
        mod = lgb.LGBMRegressor(n_estimators=100, learning_rate=.03, num_leaves=7, min_child_samples=200, subsample=.7, subsample_freq=1, colsample_bytree=.7, verbose=-1, seed=0).fit(a[g], b[g])
        for j in range(i, min(i + 13, len(mons))):
            v = mod.predict(X[j])
            S.loc[mons[j], N[j]] = v
            ic[mons[j]] = pd.Series(v).corr(pd.Series(Y[j]), method="spearman")
    e.S0 = mons[53]
    I = pd.Series(ic)
    for c in (.0015, .003):
        s = e.run(*e.build(S), c)[0]
        w = s.resample("W").sum()
        o = {}
        for g, (a, b) in {"dev": ("2023-02", "2024-06-30"), "test": ("2024-07", "2026-04-30")}.items():
            p = perf(s[a:b], 365)
            t, pv = nw(w[a:b], 8)
            o[g] = {"年化": round(p["cagr"], 3), "夏普": round(p["sharpe"], 2), "回撤": round(p["max_dd"], 3), "t": t, "p": pv, "IC%": round(I[a:b].mean() * 100, 2), "IC_t": nw(I[a:b].dropna())[0]}
        z = w["2024-01":]
        o["去2022～23"] = {"周均%": round(z.mean() * 100, 2), "t": nw(z, 8)[0]}
        rec(f"N9:成本{c}", o)


if __name__ == "__main__":
    {"n8": n8, "n9": n9}[sys.argv[1]]()
