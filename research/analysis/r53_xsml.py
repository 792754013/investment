"""短线：横截面 LightGBM，半年滚动重训；小时调仓的多空组合模拟，扣吃单费、滑点、资金费。只看到 2025-06，测试段不碰。"""
import sys
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from lab import lake, trials

D = Path.home() / "lab-data/short"
c_ = pl.col
U = lambda y, m: datetime(y, m, 1, tzinfo=UTC)
NOF = {"ts", "inst_id", "close", "sd", "sd7", "beta", "rk", "v30", "lage", "lage_right", "N"}
STEP = {"15m": 15, "1h": 60, "4h": 240, "12h": 720, "24h": 1440}


def load(path="xsfeat.parquet", hi=U(2025, 7)):
    r = pl.scan_parquet(D / path).filter((c_("ts") < hi) & (c_("ts").dt.minute() == 0)).collect().with_columns(pl.col(pl.Float32).fill_nan(None))
    r = r.with_columns(N=pl.len().over("ts")).filter(c_("N") >= 15).with_columns(hr=c_("ts").dt.hour().cast(pl.Float32), logv=c_("v30").log().cast(pl.Float32))
    F = [x for x in r.columns if x not in NOF and not x.startswith("y")]
    rk = [x for x in F if x not in ("hr", "mk1", "mk4", "mk24")]
    r = r.with_columns([((c_(x).rank().over("ts") - 0.5) / c_("N")).cast(pl.Float32).alias("q_" + x) for x in ("lsd", "lsd7", "fund", "ret12", "ret48", "ret288", "ret2016", "skew", "max1d", "amih", "volr288", "pos288")])
    return r.sort("ts", "inst_id"), F + [x for x in r.columns if x.startswith("q_")]


def wf(r, F, h, folds, seed=1, raw=False):
    y = r[f"y{h}"].to_numpy().astype("f8")
    s = r["sd7"].to_numpy()
    df = r.select("ts").with_columns(y=pl.Series(np.clip(y / s, -60, 60)))
    if not raw:
        df = df.with_columns(y=c_("y") - c_("y").fill_nan(None).mean().over("ts"))
    z = df["y"].to_numpy()
    X = r.select(F).to_numpy().astype("f4")
    ts = r["ts"].dt.epoch("s").to_numpy()
    p = np.full(len(r), np.nan)
    for a, b in folds:
        a_, b_ = a.timestamp(), b.timestamp()
        tr = (ts < a_ - STEP[h] * 60 - 3600) & np.isfinite(z)
        te = (ts >= a_) & (ts < b_)
        m = lgb.train(dict(objective="l2", learning_rate=0.03, num_leaves=15, min_data_in_leaf=3000, feature_fraction=0.3, bagging_fraction=0.5, bagging_freq=1, lambda_l2=50, verbose=-1, seed=seed),
                      lgb.Dataset(X[tr], z[tr]), 200)
        p[te] = m.predict(X[te])
    return p


def mats(r, sealed=None):
    """价格、资金费、名单矩阵：T 小时 × N 币。"""
    ids = r["inst_id"].unique().sort().to_list()
    t0, t1 = r["ts"].min(), r["ts"].max()
    T = pl.datetime_range(t0, t1, "1h", eager=True)
    ix = {k: i for i, k in enumerate(ids)}
    src = pl.scan_parquet(D / (sealed or "okx5m.parquet")).filter(c_("inst_id").is_in(ids) & (c_("ts") >= t0) & (c_("ts") <= t1) & (c_("ts").dt.minute() == 0)).select("ts", "inst_id", "c1").collect()
    ti = ((src["ts"].dt.epoch("s") - int(t0.timestamp())) // 3600).to_numpy()
    P = np.full((len(T), len(ids)), np.nan)
    P[ti, src["inst_id"].replace_strict(ix, return_dtype=pl.Int64).to_numpy()] = src["c1"].to_numpy()
    f = lake.scan("okx_funding", **({} if sealed is None else dict(reason="OPP-008 短线最终验证"))).filter(c_("inst_id").is_in(ids) & (c_("ts") >= t0) & (c_("ts") <= t1)).collect()
    fi = np.ceil((f["ts"].dt.epoch("s").to_numpy() - 600 - t0.timestamp()) / 3600).astype(int).clip(0, len(T) - 1)
    FU = np.zeros_like(P)
    np.add.at(FU, (fi, f["inst_id"].replace_strict(ix, return_dtype=pl.Int64).to_numpy()), f["funding_rate"].to_numpy())
    return T, ids, ix, P, FU


def sim(r, p, M, mode="rank", hl=12, top=0.2, cost=10e-4, every=1, volw=True, beta=True):
    """目标权重：两端各取 top，按 1/波动加权，可做 beta 中性；毛敞口 1；用半衰期 hl 小时平滑控制换手。返回每小时净收益、换手。"""
    T, ids, ix, P, FU = M
    ok = np.isfinite(p)
    q = r.filter(pl.Series(ok)).select("ts", "inst_id", "sd7", "beta").with_columns(p=pl.Series(p[ok]))
    ti = ((q["ts"].dt.epoch("s") - int(T[0].timestamp())) // 3600).to_numpy()
    ii = q["inst_id"].replace_strict(ix, return_dtype=pl.Int64).to_numpy()
    S, V, B = (np.full(P.shape, np.nan) for _ in range(3))
    S[ti, ii], V[ti, ii], B[ti, ii] = q["p"].to_numpy(), q["sd7"].to_numpy(), q["beta"].to_numpy()
    R = np.nan_to_num(P[1:] / P[:-1] - 1, nan=0, posinf=0, neginf=0)
    FU = np.nan_to_num(FU)
    w = np.zeros(len(ids)); a = 1 - 0.5 ** (every / hl) if hl else 1.0
    st, en = ti.min(), ti.max()
    net, turn, W = np.zeros(en - st), np.zeros(en - st), np.zeros((en - st, len(ids)))
    for t in range(st, en):
        if (t - st) % every == 0:
            s = S[t]; k = np.isfinite(s) & np.isfinite(V[t]) & np.isfinite(B[t]) & np.isfinite(P[t])
            tgt = np.zeros(len(ids))
            if k.sum() >= 15:
                j = np.where(k)[0]; o = j[np.argsort(s[j])]; n = max(int(len(j) * top), 2)
                for g, sg in ((o[-n:], 1), (o[:n], -1)):
                    x = 1 / V[t, g] if volw else np.ones(n)
                    x = x / x.sum()
                    if beta:
                        x = x / max((x * B[t, g]).sum(), 0.3)
                    tgt[g] = sg * x
                tgt /= np.abs(tgt).sum()
            nw = w + a * (tgt - w)
            nw[~np.isfinite(P[t])] = 0
            nw[(np.abs(nw) < 0.002) & (tgt == 0)] = 0
            turn[t - st] = np.abs(nw - w).sum(); w = nw
        W[t - st] = w
        net[t - st] = (w * R[t]).sum() - turn[t - st] * cost - (w * FU[t + 1]).sum()
        w = w * (1 + R[t])
    return net, turn, W, st


def stat(net, turn):
    d = net[: len(net) // 24 * 24].reshape(-1, 24).sum(1)
    eq = np.cumsum(net)
    return dict(ann=round(float(d.mean()) * 365 * 100, 1), sr=round(float(d.mean() / d.std()) * 365**0.5, 2), dd=round(float((np.maximum.accumulate(eq) - eq).max()) * 100, 1), turn_d=round(float(turn.sum()) / len(d), 2))


if __name__ == "__main__":
    r, F = load()
    M = mats(r)
    folds = [(U(2023, 7), U(2024, 1)), (U(2024, 1), U(2024, 7)), (U(2024, 7), U(2025, 1)), (U(2025, 1), U(2025, 7))]
    P = {h: wf(r, F, h, folds) for h in ("1h", "4h", "24h")}
    np.savez(D / "xs_pred.npz", **{k: v for k, v in P.items()})
    lv = -r["lsd"].to_numpy().astype(float); lv[~np.isfinite(P["4h"])] = np.nan
    P["lowvol"] = lv
    y = {h: r[f"y{h}"].to_numpy() for h in STEP}
    for h, p in P.items():
        k = np.isfinite(p)
        for hy in ("1h", "4h", "24h"):
            g = r.filter(pl.Series(k)).select("ts").with_columns(p=pl.Series(p[k]), y=pl.Series(y[hy][k])).drop_nulls().group_by("ts").agg(ic=pl.corr("p", "y", method="spearman"))["ic"].fill_nan(None)
            print(h, "->", hy, "rankIC", round(g.mean(), 4), end=" | ")
        print()
        for hl in (1, 6, 24, 72):
            for top in (0.2,):
                out = {}
                for c in (0, 10e-4):
                    n, tn, W, st = sim(r, p, M, hl=hl, top=top, cost=c)
                    out["gross" if c == 0 else "net"] = stat(n, tn)
                H = len(n) // 4
                out["net_by_half"] = [stat(n[i * H:(i + 1) * H], tn[i * H:(i + 1) * H])["sr"] for i in range(4)]
                print("  hl", hl, "top", top, out, flush=True)
                trials.record("r51_short", variant=f"xs_{h}_hl{hl}", sample="in_sample", params={"top": top, "cost": 10}, metrics=out)
