"""短线：横截面 v2。80 币名单，4/12/24 小时三个目标，按季度滚动重训，LightGBM（多种子）+ 岭回归。输出 xs2_pred.parquet（ts, inst_id, sd7, beta, rk, lgb_*, rid_*）。
目标：去掉 beta×BTC 之后的波动标准化收益，再减截面均值。训练集与预测期之间空出目标长度 + 1 小时。
用法：r67_xs2.py"""
import gc
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

D = Path.home() / "lab-data/short"
c_ = pl.col
U = lambda y, m: datetime(y, m, 1, tzinfo=UTC)
HS = {"4h": 4, "12h": 12, "24h": 24}
BAD = {"ts", "inst_id", "close", "sd", "sd7", "beta", "rk", "v30", "lage", "lage_right", "N", "mk1", "mk4", "mk24"}
QS = [U(2023, 7), U(2023, 10)] + [U(y, m) for y in (2024, 2025) for m in (1, 4, 7, 10)] + [U(2026, 1), U(2026, 4), U(2026, 5)]


def load(src="xsfeat80.parquet"):
    r = pl.scan_parquet(D / src).filter(c_("ts").dt.minute() == 0).collect().with_columns(pl.col(pl.Float32).fill_nan(None))
    r = r.with_columns(N=pl.len().over("ts")).filter(c_("N") >= 15).with_columns(logv=c_("v30").log().cast(pl.Float32))
    F = [x for x in r.columns if x not in BAD and not x.startswith("y")]
    r = r.with_columns([(((c_(x).rank().over("ts") - 0.5) / c_(x).count().over("ts")) - .5).cast(pl.Float32).alias("q_" + x) for x in F])
    r = r.with_columns([(c_(f"y{h}") - c_("beta") * c_(f"y{h}").filter(c_("inst_id") == "BTC-USDT-SWAP").first().over("ts")).alias(f"e{h}") for h in HS])
    r = r.with_columns([(c_(f"e{h}") / c_("sd7")).clip(-60, 60).alias(f"e{h}") for h in HS]).with_columns([(c_(f"e{h}") - c_(f"e{h}").mean().over("ts")).cast(pl.Float32).alias(f"e{h}") for h in HS])
    return r.sort("ts", "inst_id"), F


if __name__ == "__main__":
    r, F = load(); Q = ["q_" + x for x in F]
    ts = r["ts"].dt.epoch("s").to_numpy(); hr = (ts // 3600) % 2 == 0
    X = r.select(F + Q + ["mk1", "mk4", "mk24"]).to_numpy().astype("f4"); Z = np.nan_to_num(X[:, len(F):len(F) + len(Q)]).copy()
    out = r.select("ts", "inst_id", "sd7", "beta", "rk", *[f"e{h}" for h in HS], *[f"y{h}" for h in ("1h", "4h", "24h")])
    Y = {h: r[f"e{h}"].to_numpy().astype("f8") for h in HS}; del r; gc.collect()
    print(X.shape, "特征", len(F), flush=True)
    P = dict(objective="l2", learning_rate=0.03, num_leaves=15, min_data_in_leaf=3000, feature_fraction=0.25, bagging_fraction=0.5, bagging_freq=1, lambda_l2=50, verbose=-1, max_bin=63)
    R = {f"{k}_{h}": np.full(len(ts), np.nan) for k in ("lgb", "rid") for h in HS}
    for a, b in zip(QS[:-1], QS[1:]):
        t = time.time(); te = (ts >= a.timestamp()) & (ts < b.timestamp())
        for h, n in HS.items():
            y = Y[h]; tr = (ts < a.timestamp() - (n + 1) * 3600) & np.isfinite(y)
            k = tr & hr; d = lgb.Dataset(X[k], y[k], params=P).construct(); p = 0
            for s in (1, 2):
                p = p + lgb.train(P | {"seed": s}, d, 250).predict(X[te]) / 2
            R[f"lgb_{h}"][te] = p
            z = Z[tr]; A = z.T @ z + np.eye(Z.shape[1]) * 0.01 * len(z) / 12; R[f"rid_{h}"][te] = Z[te] @ np.linalg.solve(A, z.T @ np.clip(y[tr], -20, 20))
        print(a.date(), int(te.sum()), round(time.time() - t), "秒", flush=True)
    out.with_columns(**{k: pl.Series(v) for k, v in R.items()}).filter(c_("ts") >= QS[0]).write_parquet(D / "xs2_pred.parquet", compression="zstd")
