"""D3：ATTN 在 Binance 2020-03～2022-01 上的独立验证（DEEP-2026-12-plan.md 第 6 节）。复用 r31 的引擎。"""
import warnings

import numpy as np
import pandas as pd
import polars as pl

warnings.filterwarnings("ignore")
import r31_perp_xs as e  # noqa: E402
from r09_trend_families import STABLE  # noqa: E402

from lab import lake, trials  # noqa: E402
from lab.metrics import block_bootstrap_p, perf  # noqa: E402


def attn(topn):
    ok = (e.ageL >= 30) & e.X.notna()
    u = e.q30.where(ok).rank(axis=1, ascending=False) <= topn
    r = {k: v.where(u).rank(axis=1, pct=True) for k, v in e.raw.items()}
    return {"ATTN": (r["MOM"] + r["AGE"] + 1 - r["VOLSHK"]) / 3, "MOM": r["MOM"], "AGE": r["AGE"], "-VOLSHK": 1 - r["VOLSHK"]}


def show(name, s):
    a = perf(s, 365)
    mo = s.groupby(s.index.strftime("%Y-%m")).sum()
    m = {"cagr": round(a["cagr"], 3), "sharpe": round(a["sharpe"], 2), "dd": round(a["max_dd"], 3), "ex_best_month": round(float(mo.sum() - mo.max()), 3),
         "p": round(block_bootstrap_p(s, np.zeros(len(s)), block=28), 3)}
    trials.record("r32_attn", variant=name, sample="in_sample", params={}, metrics=m, note="D3")
    print(name, m)


for n, sc in attn(60).items():
    if n == "ATTN":
        show("okx_说明:ATTN", e.run(*e.build(sc))[0])

d = lake.scan("bn_spot_1d").filter(pl.col("ts") < pl.datetime(2022, 2, 1, time_zone="UTC")).select("ts", "inst_id", "open", "close", "quote_volume").collect().to_pandas()
d = d[~d.inst_id.str[:-4].isin(STABLE)]
p = lambda v: d.pivot(index="ts", columns="inst_id", values=v).sort_index()  # noqa: E731
C, Q, X = p("close"), p("quote_volume"), p("open")
f = lake.scan("bn_funding").filter(pl.col("ts") < pl.datetime(2022, 2, 1, time_zone="UTC")).collect().to_pandas()
# 00:00 结算归前一天（持仓从 d 日开盘到 d+1 日开盘）
f["d"] = (f.ts.dt.floor("h") - pd.Timedelta(hours=1)).dt.floor("D")
F = f.groupby(["d", "inst_id"]).funding_rate.sum().unstack().reindex(index=C.index, columns=C.columns)
R = C / C.shift(1) - 1
age = C.notna().cumsum()
e.C, e.Q, e.F, e.R = C, Q, F, R
e.X = X.where(F.ffill(limit=2).shift(1).notna() | F.notna())  # 只有永续存在时才可交易
e.Rx = X.shift(-1) / X - 1
sd = R.rolling(30, min_periods=25).std()
e.raw = {"MOM": (C / C.shift(28) - 1).shift(1), "AGE": age.astype(float).shift(1), "VOLSHK": -(Q.rolling(7).mean() / Q.rolling(30, min_periods=25).mean()).shift(1)}
e.q30, e.ageL, e.sdL = Q.rolling(30, min_periods=25).mean().shift(1), age.shift(1), sd.shift(1)
e.S0 = pd.Timestamp("2020-03-02", tz="UTC")
for n, sc in attn(40).items():
    show("bn2020_21:" + n, e.run(*e.build(sc, topn=40))[0])
