"""D2：加密永续横截面多空（DEEP-2026-12-plan.md 第 4 节），OKX，样本内。"""
import json

import numpy as np
import pandas as pd
import polars as pl

from lab import lake, trials
from lab.metrics import block_bootstrap_p, perf
from lab.paths import data_root

OUT = data_root() / "research" / "r31_perp_xs"
OUT.mkdir(parents=True, exist_ok=True)
S0, DEV_END = pd.Timestamp("2022-02-07", tz="UTC"), pd.Timestamp("2024-07-01", tz="UTC")
SIGS = ["CARRY", "MOM", "REV", "LOWVOL", "MAX", "AGE", "VOLSHK"]


def load():
    h = lake.scan("okx_swap_1h").select("ts", "inst_id", "close", "vol_quote")
    # 日线：标为 d 的一行 = d 当天 24 小时（d+1 00:00 可知）；c1 = d+1 日 00:00 起第一根小时线收盘（信号后 1 小时成交价）
    d = (h.with_columns(pl.col("ts").dt.truncate("1d").alias("d")).group_by("d", "inst_id")
         .agg(pl.col("close").sort_by("ts").last().alias("c"), pl.col("vol_quote").sum().alias("q"))).collect()
    x = h.filter(pl.col("ts").dt.hour() == 0).select(pl.col("ts").alias("d"), "inst_id", pl.col("close").alias("x")).collect()
    p = lambda t, v: t.to_pandas().pivot(index="d", columns="inst_id", values=v).sort_index()  # noqa: E731
    C, Q, X = p(d, "c"), p(d, "q"), p(x, "x")
    f = (lake.scan("okx_funding").with_columns(pl.col("ts").dt.truncate("1h").alias("h")).select("h", "inst_id", "funding_rate").collect())
    # 持仓从 01:00 到下一个 01:00：00:00 的结算归前一天
    f = f.with_columns((pl.col("h") - pl.duration(hours=1)).dt.truncate("1d").alias("d")).group_by("d", "inst_id").agg(pl.col("funding_rate").sum().alias("f"))
    F = p(f, "f")
    idx = pd.date_range(C.index.min(), C.index.max(), freq="D")
    return [z.reindex(index=idx, columns=C.columns) for z in (C, Q, X, F)]


C, Q, X, F = load()
R = C / C.shift(1) - 1
age = C.notna().cumsum()
sd = R.rolling(30, min_periods=25).std()
raw = {"CARRY": -F.rolling(7, min_periods=5).sum(), "MOM": C / C.shift(28) - 1, "REV": -(C / C.shift(7) - 1), "LOWVOL": -sd,
       "MAX": -R.rolling(30, min_periods=25).max(), "AGE": age.astype(float),
       "VOLSHK": -(Q.rolling(7).mean() / Q.rolling(30, min_periods=25).mean())}
raw = {k: v.shift(1) for k, v in raw.items()}  # 周一 d 用到周日为止
q30, ageL, sdL = Q.rolling(30, min_periods=25).mean().shift(1), age.shift(1), sd.shift(1)
Rx = X.shift(-1) / X - 1  # d 日 01:00 → d+1 日 01:00
last = X.ffill()


def build(score, frac=.2, topn=60):
    W = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    mons = [d for d in C.index if d.dayofweek == 0 and d >= S0]
    for d in mons:
        ok = (ageL.loc[d] >= 30) & X.loc[d].notna() & score.loc[d].notna() & sdL.loc[d].gt(0)
        u = q30.loc[d].where(ok).rank(ascending=False) <= topn
        s = score.loc[d].where(u).dropna()
        if len(s) < 20:
            continue
        k = max(int(len(s) * frac), 3)
        o = s.sort_values(kind="stable")
        for names, sign in ((o.index[-k:], .5), (o.index[:k], -.5)):
            iv = 1 / sdL.loc[d, names]
            W.loc[d, names] = sign * iv / iv.sum()
    return W, mons


def run(W, mons, cost=.0015):
    """每周一 01:00 调到目标，周内名义随价格漂移（按本金固定比例近似，每日盈亏相对本金）。"""
    ms = set(mons)
    cur = np.zeros(W.shape[1])
    out, to = [], 0.0
    rx, f, w, xx = Rx.to_numpy(), F.fillna(0).to_numpy(), W.to_numpy(), X.to_numpy()
    for i, d in enumerate(W.index[:-1]):
        c = 0.0
        if d in ms:
            tgt = w[i]
            t = np.abs(tgt - cur).sum()
            c, cur, to = t * cost, tgt.copy(), to + t
        r = np.nan_to_num(rx[i])
        pnl = (cur * r).sum() - (cur * f[i]).sum() - c
        out.append(pnl)
        cur = cur * (1 + r)
        dead = np.isnan(xx[i + 1]) & (cur != 0)
        if dead.any():
            out[-1] -= np.abs(cur[dead]).sum() * cost
            cur[dead] = 0
    s = pd.Series(out, index=W.index[:-1])
    return s[s.index >= S0], to


def rep(name, s, extra=None):
    m = {}
    for seg, z in (("dev", s[s.index < DEV_END]), ("test", s[s.index >= DEV_END])):
        a = perf(z, 365)
        mo = z.groupby(z.index.strftime("%Y-%m")).sum()
        m[seg] = {"cagr": round(a["cagr"], 3), "sharpe": round(a["sharpe"], 2), "dd": round(a["max_dd"], 3),
                  "p": round(block_bootstrap_p(z, np.zeros(len(z)), block=28), 3), "ex_best_month": round(mo.sum() - mo.max(), 3)}
    trials.record("r31_perp_xs", variant=name, sample="in_sample", params=extra or {}, metrics=m, note="D2 初筛")
    print(name, m, flush=True)
    return m


def rk(k):
    ok = (ageL >= 30) & X.notna()
    u = q30.where(ok).rank(axis=1, ascending=False) <= 60
    return raw[k].where(u).rank(axis=1, pct=True)


if __name__ == "__main__":
    res = {}
    crowd = sum(rk(k) for k in ("CARRY", "LOWVOL", "MAX", "AGE")) / 4
    W, ms = build(crowd)
    s, to = run(W, ms)
    print("周换手", to / len(ms))
    s.to_csv(OUT / "crowd.csv")
    res["CROWD"] = rep("CROWD", s)
    res["CROWD_cost2x"] = rep("CROWD_cost2x", run(W, ms, .003)[0], {"cost": .003})
    for k in SIGS:
        res[k] = rep(k, run(*build(raw[k]))[0])
    json.dump(res, open(OUT / "res.json", "w"), ensure_ascii=False, indent=1)
