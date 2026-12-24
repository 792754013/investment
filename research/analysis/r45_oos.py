"""冻结规则 PV 在两块未看过数据上的独立验证（DEEP3-2026-12-plan.md）。用法：python r45_oos.py main|gem|old"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import rankdata

import r33_cn_xs as x
from lab import lake, trials
from lab.metrics import perf
from lab.paths import data_root
from r40_misc import monthly, nw

KIND = sys.argv[1]
FE = [*x.SIG, "ON", "ID"]
MAIN = x.OUT / "n12.pkl"
DS, START, END, AMT, STAMP = {"main": ("cn_stock_1d", "2013-01", "2026-04", 5e6, None), "gem": ("cn_stock_gem_1d", "2013-01", "2026-04", 5e6, None),
                              "old": ("cn_stock_old_1d", "2001-01", "2009-12", 1e6, .003)}[KIND]
LIM = (pl.when(pl.col("code").str.starts_with("sh688") | (pl.col("ts") >= pl.datetime(2020, 8, 24, time_zone="UTC"))).then(.20).otherwise(.10)) if KIND == "gem" else None
G = {}


def load():
    x.OUT = data_root() / "research" / f"r45_{KIND}"
    x.OUT.mkdir(parents=True, exist_ok=True)
    if not (x.OUT / "feat.parquet").exists():
        x.feat(DS, LIM)
    return x.load()


def build():
    days, codes, M = load()
    first = (pd.Timestamp(START + "-01") - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    P = x.prep(days, M, start=first, amt=AMT)
    o = lake.scan(DS).filter(pl.col("volume") > 0, pl.col("close") > 0).select("code", "ts", "open", "close", "adj").sort("code", "ts").collect()
    o = o.with_columns((pl.col("open") * pl.col("adj") / (pl.col("close") * pl.col("adj")).shift(1).over("code")).log().alias("on"), (pl.col("close") / pl.col("open")).log().alias("id"))
    o = o.with_columns(pl.col("on").rolling_sum(20, min_samples=15).over("code").alias("ON"), pl.col("id").rolling_sum(20, min_samples=15).over("code").alias("ID"))
    i = pd.to_datetime(o["ts"].dt.date().to_numpy()).map({d: k for k, d in enumerate(days)}).to_numpy()
    j = o["code"].replace_strict({c: k for k, c in enumerate(codes)}, return_dtype=pl.Int32).to_numpy()
    S = {}
    for c in ("ON", "ID"):
        S[c] = np.full((len(days), len(codes)), np.nan)
        S[c][i, j] = o[c].to_numpy()
    tr = pd.DataFrame(M["tr"]).ffill().to_numpy()
    me = sorted(P)
    Z = {}
    for m, t in enumerate(me):
        ok, k, q, _ = P[t]
        b = me[m + 1] + 1 if m + 1 < len(me) else len(tr)
        fw = tr[b] / tr[t + 1] - 1 if b < len(tr) else np.full(len(ok), np.nan)
        Z[t] = {"ok": ok, "q": q, **k, "ON": x.rank(S["ON"][t], ok, -1), "ID": x.rank(S["ID"][t], ok, -1), "fw": fw}
    # 训练集：只用主板
    A = pickle.load(open(MAIN, "rb"))
    mdays = pd.to_datetime(lake.scan("cn_stock_1d").filter(pl.col("volume") > 0, pl.col("close") > 0).select(pl.col("ts").dt.date().unique().sort()).collect()["ts"].to_numpy())
    ts = sorted(A)

    def fit(last):
        X, Y = [], []
        for t in ts[:last]:
            z = A[t]
            i = np.where(z["ok"] & np.isfinite(z["q"]) & np.isfinite(z["fw"]))[0]
            if len(i) > 10:
                X.append(np.column_stack([z[f][i] for f in FE]).astype(np.float32))
                Y.append(rankdata(z["fw"][i]) / len(i))
        return lgb.LGBMRegressor(n_estimators=300, learning_rate=.03, num_leaves=31, min_child_samples=500, subsample=.7, subsample_freq=1, colsample_bytree=.7,
                                 n_jobs=6, verbose=-1, seed=0).fit(np.vstack(X), np.concatenate(Y))
    yr = np.array([mdays[t].year for t in ts])
    mods = {}
    ic = {}
    for t in me:
        # 组合月份 = 信号的次月；主板口径下模型按信号所在年滚动
        y = "old" if KIND == "old" else max(days[t].year, 2013)
        if y not in mods:
            mods[y] = fit(int((yr <= 2018).sum()) - 1 if y == "old" else int((yr < y).sum()) - 1)
        z = Z[t]
        i = np.where(z["ok"] & np.isfinite(z["q"]))[0]
        z["ml"] = np.full(len(z["ok"]), np.nan)
        if len(i) < 30:
            continue
        z["ml"][i] = mods[y].predict(np.column_stack([z[f][i] for f in FE]).astype(np.float32))
        g = i[np.isfinite(z["fw"][i]) & (z["SIZE"][i] > 2 / 3)]
        if len(g) > 30:
            ic[days[t].to_period("M") + 1] = np.corrcoef(rankdata(z["ml"][g]), rankdata(z["fw"][g]))[0, 1]
    pickle.dump(Z, open(x.OUT / "z.pkl", "wb"))
    return days, me, Z, pd.Series(ic)


def init():
    G["d"], _, G["M"] = load()
    G["Z"] = pickle.load(open(x.OUT / "z.pkl", "rb"))


def select(ml, seed, n=50):
    pri = np.random.default_rng(seed).random(G["M"]["tr"].shape[1])
    held, sel = np.array([], int), {}
    for t in sorted(G["Z"]):
        z = G["Z"][t]
        ok, s, sz = z["ok"], z["ml"], np.nan_to_num(z["SIZE"], nan=-1)
        inn = ok & (sz > 2 / 3) & np.isfinite(s)
        if inn.sum() < 100:  # 池太小就不做（与冻结规则一致）
            continue
        srt = np.sort(s[inn])
        r = np.searchsorted(srt, np.nan_to_num(s, nan=-9), side="right") / len(srt)
        keep = [j for j in held if ok[j] and sz[j] > .5 and np.isfinite(s[j]) and (not ml or r[j] >= .3)]
        c = np.where(inn & ((r >= .5) if ml else True))[0]
        c = c[~np.isin(c, keep)]
        c = c[np.argsort((pri[c] + t * .6180339887) % 1)]
        held = np.array(keep + c[: max(n - len(keep), 0)].tolist(), int)
        sel[t] = held
    return sel


def job(a):
    ml, seed, slip = a
    if ml == "ALL":
        s0 = min(select(True, 0))
        return x.bt(G["d"], G["M"], {t: np.where(z["ok"])[0] for t, z in G["Z"].items() if t >= s0}, slip=slip, small_ticket=False, stamp_fix=STAMP)[0]
    return x.bt(G["d"], G["M"], select(ml, seed), slip=slip, stamp_fix=STAMP)[0]


def main():
    days, me, Z, ic = build()
    n = [int(Z[t]["ok"].sum()) for t in me]
    print(KIND, "月数", len(me), "池只数 首/中/末", n[0], n[len(n) // 2], n[-1], "首个可做月", next((str(days[t].date()) for t, k in zip(me, n) if k >= 300), None))
    out = {}
    with ProcessPoolExecutor(5, initializer=init) as ex:
        for nm, slip in (("", .002), (":0.5%", .005)):
            for k in (True, False):
                R = list(ex.map(job, [(k, s, slip) for s in range(24)]))
                key = ("PV" if k else "随机") + nm
                out[key] = pd.concat(R, axis=1).mean(axis=1)
                q = [perf(r[START:END], 244) for r in R]
                print(key, {f: round(float(np.median([w[f] for w in q])), 3) for f in ("cagr", "sharpe", "max_dd")})
        out["池等权"] = list(ex.map(job, [("ALL", 0, .002)]))[0]
    D = pd.DataFrame(out)
    I = lake.scan("idx_long").collect().to_pandas()
    I = I[I["index"] == ("399006" if KIND == "gem" else "H00852")].set_index("ts").close
    I.index = pd.to_datetime(I.index.date)
    D["指数"] = I.reindex(D.index).ffill().pct_change()
    D = D[START:END]
    D.to_csv(x.OUT / "ret.csv")
    for c in ("池等权", "指数"):
        print(c, {a: round(b, 3) for a, b in perf(D[c].dropna(), 244).items() if a in ("cagr", "sharpe", "max_dd")})
    m = pd.DataFrame({c: monthly(D[c].dropna()) for c in D})
    res = {"IC": (round(ic.mean(), 3), nw(ic)[0])}
    for u, v in (("PV", "随机"), ("PV", "池等权"), ("PV", "指数"), ("PV:0.5%", "随机:0.5%"), ("随机", "池等权")):
        z = (m[u] - m[v]).dropna()
        if v == "指数" and KIND == "old":
            z = z["2005-01":]
        t, p = nw(z)
        h = len(z) // 2
        yr = z.groupby(z.index.year).sum()
        res[f"{u}−{v}"] = {"月均%": round(z.mean() * 100, 2), "t": t, "p": p, "n": len(z), "前半%": round(z[:h].mean() * 100, 2), "后半%": round(z[h:].mean() * 100, 2), "正年": f"{(yr > 0).sum()}/{len(yr)}",
                           "去2022～23%": round(z[~z.index.year.isin([2022, 2023])].mean() * 100, 2)}
    for k, v in res.items():
        print(k, v)
    print((((1 + D[["PV", "随机", "池等权", "指数"]].fillna(0)).groupby(D.index.year).prod() - 1) * 100).round(0).T.to_string())
    trials.record("r45_oos", variant=KIND, sample="in_sample", params={"seeds": 24}, metrics=res, note="main=代码复现；gem、old=未看过数据的独立验证，各只跑一次")


if __name__ == "__main__":
    main()
