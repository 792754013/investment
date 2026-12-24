"""短线优化：中周期 BTC/ETH（M）与山寨币对冲（X）在 Lighter 口径下合并，2025-07～2026-04。用法：r78_midcombo.py"""
import warnings

import numpy as np
import polars as pl

from lab import trials
from r69_final import boot
from r76_midport import D, HH, U, lighter, load, pos, signal, st

warnings.simplefilter("ignore"); M = {}
for coin in ("BTC", "ETH"):
    d = load(coin); d = d[np.flatnonzero(np.isfinite(d["all_60"].to_numpy()))[0]:]; w = pos(d, signal(d, [f"all_{h}" for h in HH])); u, x, _, _ = lighter(coin, d, w); M[coin] = pl.DataFrame({"d": u * 86400, coin: x})
    u, y, _, _ = lighter(coin, d, w, sl=1.0); print(coin, "每边另加 1bp", st(y))
j = M["BTC"].join(M["ETH"], on="d"); X = pl.concat([pl.read_parquet(D / f"final_x_{s}.parquet").select("d", X="x") for s in ("dev", "C")]).with_columns(pl.col("d").cast(pl.Int64)); j = j.with_columns(pl.col("d").cast(pl.Int64)).join(X, on="d", how="left").with_columns(pl.col("X").fill_null(0)).sort("d")
m = (j["BTC"] + j["ETH"]).to_numpy(); x = j["X"].to_numpy(); c = j["d"].to_numpy() >= U(2026, 1).timestamp(); print("天数", len(m), "M 与 X 相关", round(np.corrcoef(m, x)[0, 1], 2)); R = {}
for nm, v in (("M：BTC+ETH 各 1 份", m), ("X：山寨对冲 1 倍", x), ("M+X", m + x), ("M+0.5X", m + .5 * x), ("2×(M+X)", 2 * (m + x))):
    R[nm] = dict(H2=st(v[~c]), C=st(v[c]), 全=st(v), 最差一天=round(v.min() * 100, 1)); print(nm, R[nm])
print("C 段 p：M", boot(m[c]), "M+X", boot((m + x)[c])); mo = j.with_columns(m=pl.from_epoch("d").dt.strftime("%Y-%m"), t=pl.Series(m)).group_by("m").agg((pl.col("t").sum() * 100).round(1).alias("M"), (pl.col("X").sum() * 100).round(1)).sort("m"); print(mo.rows())
a = pl.read_parquet(D / "mid_daily.parquet"); v = (a["btc"] + a["eth"]).to_numpy(); print("Binance 口径 3.3 年 BTC+ETH 各 1 份", st(v), "20 日块重抽 p", boot(v, 20)); y = a.with_columns(m=pl.from_epoch(pl.col("d").cast(pl.Int64) * 86400).dt.strftime("%Y-%m"), v=pl.Series(v)).group_by("m").agg(pl.col("v").sum()).sort("m"); q = y["v"].to_numpy(); print("月份", len(q), "赚钱月", int((q > 0).sum()), "最差月%", round(q.min() * 100, 1), "去掉最好 3 个月合计%", round((q.sum() - np.sort(q)[-3:].sum()) * 100, 1), "合计%", round(q.sum() * 100, 1))
trials.record("r51_short", variant="midcombo", sample="in_sample", params={"configs": 5}, metrics=R, note="Lighter 口径合并")
