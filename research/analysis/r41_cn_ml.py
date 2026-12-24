"""第二批 N1 财务、N2 机器学习、N6 隔夜（DEEP2-2026-12-plan.md）。用法：python r41_cn_ml.py prep|ml|run"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import rankdata

import r33_cn_xs as x
from lab import lake
from lab.metrics import perf
from r40_misc import CN, monthly, rec, seg

F = x.OUT / "n12.pkl"
FUND = ["BP", "EP", "DROE", "HOLD", "ACC"]


def fund_panel(days, codes, me):
    """每个月末：公告时间（公告日 16:00 UTC = 次日 0 点）早于当日收盘的最新一期。"""
    r = lake.scan("cn_report").collect().to_pandas()
    r = r.sort_values(["code", "period"]).drop_duplicates(["code", "period"])
    r["y"], r["q"] = r.period.str[:4].astype(int), r.period.str[5:7].astype(int)
    k = r.set_index(["code", "y", "q"])[["weightavg_roe", "ts"]]
    look = lambda dy, q: k.weightavg_roe.reindex(pd.MultiIndex.from_arrays([r.code, r.y + dy, q])).to_numpy()  # noqa: E731
    py = look(-1, r.q)
    fy = look(-1, np.full(len(r), 12))
    r["ttm"] = np.where(r.q == 12, r.weightavg_roe, r.weightavg_roe + fy - py)
    r["droe"] = r.weightavg_roe - py
    r["acc"] = r.mgjyxjje / r.bps * 100 - r.weightavg_roe
    r.loc[r.bps <= 0, ["acc", "bps"]] = np.nan
    h = lake.scan("cn_holders").collect().to_pandas().sort_values(["code", "period"])
    ci = {c[2:]: j for j, c in enumerate(codes)}
    out = {f: np.full((len(me), len(codes)), np.nan, np.float32) for f in ("bps", "rd", "ttm", "droe", "acc", "hold")}
    dd = days.values
    for df, cols, tmax in ((r, ["bps", "ttm", "droe", "acc"], 200), (h.rename(columns={"holder_num_ratio": "hold"}), ["hold"], 200)):
        df = df[df.code.isin(ci)]
        nt = df.ts.dt.tz_localize(None).dt.normalize().to_numpy()  # 公告日 D，次日起可用
        pe = pd.to_datetime(df.period).to_numpy()
        jj = df.code.map(ci).to_numpy()
        vals = df[cols].to_numpy(dtype=float)
        for m, t in enumerate(me):
            ok = (nt < dd[t]) & ((dd[t] - pe) / np.timedelta64(1, "D") <= tmax)
            i = np.where(ok)[0]  # 已按报告期升序，后写覆盖
            for c, name in enumerate(cols):
                out[name][m, jj[i]] = vals[i, c]
            if "bps" in cols:
                out["rd"][m, jj[i]] = np.searchsorted(dd, pe[i], side="right") - 1
    return out


def prep():
    days, codes, M = x.load()
    P = x.prep(days, M)
    me = sorted(P)
    fp = fund_panel(days, codes, me)
    o = lake.scan("cn_stock_1d").filter(pl.col("volume") > 0, pl.col("close") > 0).select("code", "ts", "open", "close", "adj").sort("code", "ts").collect()
    o = o.with_columns((pl.col("open") * pl.col("adj") / (pl.col("close") * pl.col("adj")).shift(1).over("code")).log().alias("on"), (pl.col("close") / pl.col("open")).log().alias("id"))
    o = o.with_columns(pl.col("on").rolling_sum(20, min_samples=15).over("code").alias("ON"), pl.col("id").rolling_sum(20, min_samples=15).over("code").alias("ID"))
    di = {d: i for i, d in enumerate(days)}
    ci = {c: j for j, c in enumerate(codes)}
    i = pd.to_datetime(o["ts"].dt.date().to_numpy()).map(di).to_numpy()
    j = o["code"].replace_strict(ci, return_dtype=pl.Int32).to_numpy()
    S2 = {}
    for c in ("ON", "ID", "adj", "open"):
        a = np.full((len(days), len(codes)), np.nan, np.float64)
        a[i, j] = o[c].to_numpy()
        S2[c] = a
    adjf = pd.DataFrame(S2["adj"]).ffill().bfill().to_numpy()
    tr = pd.DataFrame(M["tr"]).ffill().to_numpy()
    recs = {}
    for m, t in enumerate(me):
        ok, k, q, sm = P[t]
        rd = fp["rd"][m]
        a0 = np.array([adjf[int(d), c] if np.isfinite(d) and d >= 0 else np.nan for c, d in enumerate(rd)])
        bp = fp["bps"][m] * a0 / adjf[t] / M["close"][t]  # 每股净资产按送转调整到当前股本
        f = {"BP": bp, "EP": bp * fp["ttm"][m], "DROE": fp["droe"][m], "HOLD": -fp["hold"][m], "ACC": fp["acc"][m]}
        fr = {n: x.rank(v, ok, 1) for n, v in f.items()}
        fu = np.mean([fr[n] for n in FUND], axis=0)  # 任一缺失即缺失
        extra = {"ON": x.rank(S2["ON"][t], ok, -1), "ID": x.rank(S2["ID"][t], ok, -1)}
        fw = tr[me[m + 1] + 1] / tr[t + 1] - 1 if m + 1 < len(me) and me[m + 1] + 1 < len(tr) else np.full(len(ok), np.nan)
        oo = S2["open"][t + 1] * S2["adj"][t + 1] if t + 1 < len(tr) else np.full(len(ok), np.nan)
        recs[t] = {"ok": ok, "sm": sm, "q": q, "fu": fu, **k, **fr, **extra, "fw": fw, "oc": oo / tr[min(t + 1, len(tr) - 1)] - 1}
    pickle.dump(recs, open(F, "wb"))
    t = me[-3]
    print({n: int(np.isfinite(recs[t][n]).sum()) for n in ["q", "fu", *FUND, "ON"]}, int(recs[t]["ok"].sum()))


def ml():
    import lightgbm as lgb
    Z = pickle.load(open(F, "rb"))
    days = x.load()[0]
    me = sorted(Z)
    feats = [*x.SIG, *FUND, "ON", "ID"]
    X, Y, I = [], [], []
    for m, t in enumerate(me):
        z = Z[t]
        i = np.where(z["ok"] & np.isfinite(z["q"]))[0]
        X.append(np.column_stack([z[f][i] for f in feats]).astype(np.float32))
        y = np.full(len(i), np.nan)
        g = np.isfinite(z["fw"][i])
        if g.sum() > 10:
            y[g] = rankdata(z["fw"][i][g]) / g.sum()
        Y.append(y)
        I.append(i)
    imp = np.zeros(len(feats))
    for yr in range(2013, 2027):
        te = [m for m, t in enumerate(me) if days[t].year == yr]
        tn = range(te[0] - 1)  # 空出 1 个月
        a, b = np.vstack([X[m] for m in tn]), np.concatenate([Y[m] for m in tn])
        g = np.isfinite(b)
        mod = lgb.LGBMRegressor(n_estimators=300, learning_rate=.03, num_leaves=31, min_child_samples=500, subsample=.7, subsample_freq=1, colsample_bytree=.7, n_jobs=8, verbose=-1, seed=0)
        mod.fit(a[g], b[g])
        imp += mod.booster_.feature_importance("gain") / mod.booster_.feature_importance("gain").sum() / 14
        for m in te:
            v = np.full(len(Z[me[m]]["ok"]), np.nan)
            if len(I[m]):
                v[I[m]] = mod.predict(X[m])
            Z[me[m]]["ml"] = v
    pickle.dump(Z, open(F, "wb"))
    print("重要性", dict(sorted(zip(feats, imp.round(3)), key=lambda a: -a[1])))


G = {}


def init():
    G["d"], _, G["M"] = x.load()
    G["Z"] = pickle.load(open(F, "rb"))


def select(score, need, seed, buy=.5, sell=.3, start=0, avoid=True, top=False, n=50):
    pri = np.random.default_rng(seed).random(G["M"]["tr"].shape[1])
    held, sel = np.array([], int), {}
    for t in sorted(G["Z"]):
        z = G["Z"][t]
        if G["d"][t].year < start or score not in z:
            continue
        ok, s, sz = z["ok"], z[score], np.nan_to_num(z["SIZE"], nan=-1)
        inn = ok & (sz > 2 / 3) & np.isfinite(s) & np.isfinite(z[need])
        if inn.sum() < 100:
            continue
        srt = np.sort(s[inn])
        r = np.searchsorted(srt, np.nan_to_num(s, nan=-9), side="right") / len(srt)
        keep = [j for j in held if ok[j] and sz[j] > .5 and np.isfinite(s[j]) and (not avoid or r[j] >= sell)]
        c = np.where(inn & ((r >= buy) if avoid else True))[0]
        c = c[~np.isin(c, keep)]
        c = c[np.argsort(-s[c], kind="stable")] if top else c[np.argsort((pri[c] + t * .6180339887) % 1)]
        held = np.array(keep + c[: max(n - len(keep), 0)].tolist(), int)
        sel[t] = held
    return sel


def job(a):
    kw, slip, seed = a
    return x.bt(G["d"], G["M"], select(seed=seed, **kw), slip=slip)


def run():
    Z = pickle.load(open(F, "rb"))
    days = x.load()[0]
    me = sorted(Z)
    for t in me:
        z = Z[t]
        rq = lambda v: x.rank(v, z["ok"], 1)  # noqa: E731
        z["qf"] = (rq(z["q"]) + rq(z["fu"])) / 2
        z["qo"] = (z["TURN"] + z["REV"] + z["VOL"] + z["MAX"] + z["ON"]) / 5
        z["one"] = np.where(z["ok"], 0.0, np.nan)
    pickle.dump(Z, open(F, "wb"))
    for f in ["q", "fu", "qf", "qo", "ml", *FUND, "ON", "ID"]:
        for pool in ("全池", "小市值"):
            v = {}
            for t in me:
                z = Z[t]
                if f not in z:
                    continue
                g = np.isfinite(z[f]) & np.isfinite(z["fw"]) & np.isfinite(z["fu"]) & (z["sm"] if pool == "小市值" else True)
                if g.sum() > 100:
                    v[days[t].to_period("M") + 1] = np.corrcoef(rankdata(z[f][g]), rankdata(z["fw"][g]))[0, 1]
            rec(f"IC:{f}:{pool}", seg(pd.Series(v), CN))
    oc = pd.Series({days[t].to_period("M") + 1: np.nanmean(Z[t]["oc"][Z[t]["sm"] & Z[t]["ok"]]) for t in me})
    rec("N6:次日开盘价相对收盘价（负=开盘买便宜）", seg(-oc, CN))
    A = {"Q": dict(score="q", need="fu"), "QF": dict(score="qf", need="fu"), "随机": dict(score="q", need="fu", avoid=False), "QO": dict(score="qo", need="fu"),
         "Q13": dict(score="q", need="fu", start=2013), "ML": dict(score="ml", need="fu", start=2013), "ML顶部": dict(score="ml", need="fu", start=2013, top=True, sell=.7)}
    av = {}
    with ProcessPoolExecutor(6, initializer=init) as ex:
        for nm, slip in (("", .002), (":0.5%", .005)):
            for k, kw in A.items():
                N = 1 if kw.get("top") else 24
                z = list(ex.map(job, [(kw, slip, s) for s in range(N)]))
                R = [a for a, _ in z]
                av[k + nm] = pd.concat(R, axis=1).mean(axis=1)
                o = {"年换手": round(float(np.mean([b for _, b in z])), 2)}
                for g, (a, b) in x.SEGS.items():
                    p = [perf(r[a:b], 244) for r in R]
                    o[g] = {q: round(float(np.median([w[q] for w in p])), 3) for q in ("cagr", "sharpe", "max_dd")}
                rec("组合:" + k + nm, o)
    S = pd.DataFrame(av)
    S.to_csv(x.OUT / "n12_ret.csv")
    m = pd.DataFrame({c: monthly(S[c].dropna()) for c in S})
    for nm in ("", ":0.5%"):
        for tag, u, v in (("N1", "QF", "Q"), ("N1说明", "QF", "随机"), ("N6", "QO", "Q"), ("N2", "ML", "Q13"), ("N2说明顶部", "ML顶部", "Q13"), ("N2说明顶部对随机", "ML顶部", "随机"), ("说明", "Q", "随机")):
            rec(f"{tag}:{u}−{v}{nm}", seg(m[u + nm] - m[v + nm], {"dev": ("2013-02" if "ML" in u else "2010-01", "2018-12"), "test": CN["test"]}))
    json.dump(None, open(x.OUT / "n12.done", "w"))


if __name__ == "__main__":
    {"prep": prep, "ml": ml, "run": run}[sys.argv[1]]()
