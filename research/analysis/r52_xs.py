"""短线：OKX 永续横截面。15 分钟决策，成交额前 40、上市满 180 天；进出场用决策后第 1 分钟收盘。
步骤：r52_xs.py feat（建特征）| single（单因子）| lgb（模型）"""
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from lab import lake, trials

D = Path.home() / "lab-data/short"
c_ = pl.col
HZ = {"15m": 3, "1h": 12, "4h": 48, "12h": 144, "24h": 288}
T0, T2 = datetime(2025, 1, 1, tzinfo=UTC), datetime(2025, 7, 1, tzinfo=UTC)
NT = 40


def feat(src="okx5m.parquet", dst="xsfeat.parquet", lo=None):
    s = pl.scan_parquet(D / src)
    daily = (s.group_by("inst_id", day=c_("ts").dt.truncate("1d")).agg(v=c_("vol").sum(), age=c_("age").max()).collect().sort("inst_id", "day")
             .with_columns(v30=c_("v").shift(1).rolling_mean(30, min_samples=20).over("inst_id")).drop_nulls().filter(c_("age") >= 180))
    # 2022 上半年因数据从 2022 开始，上市天数按数据起点算，会晚半年入选
    uni = daily.with_columns(rk=c_("v30").rank("ordinal", descending=True).over("day")).filter(c_("rk") <= NT).select("inst_id", "day", "rk", "v30")
    fund = lake.scan("okx_funding").collect() if lo is None else lake.scan("okx_funding", **lo).collect()
    fr = next(x for x in fund.columns if "rate" in x)
    fk = "inst_id" if "inst_id" in fund.columns else None
    btc = s.filter(c_("inst_id") == "BTC-USDT-SWAP").sort("ts").select("ts", b=c_("close").log()).collect()
    out = []
    for i in uni["inst_id"].unique().sort():
        d = s.filter(c_("inst_id") == i).sort("ts").collect()
        t = pl.DataFrame({"ts": pl.datetime_range(d["ts"][0], d["ts"][-1], "5m", eager=True)})
        d = t.join(d, on="ts", how="left").with_columns(c_("close").forward_fill(), c_("vol").fill_null(0), c_("rv").fill_null(0)).with_columns(
            c1=c_("c1").fill_null(c_("close")), high=c_("high").fill_null(c_("close")), low=c_("low").fill_null(c_("close"))).join(btc, on="ts", how="left").with_columns(c_("b").forward_fill())
        lc = c_("close").log()
        d = d.with_columns(r=lc.diff(), rb=c_("b").diff())
        d = d.with_columns(sd=(c_("rv").rolling_sum(288) / 288).sqrt().clip(2e-4), sd7=(c_("rv").rolling_sum(2016) / 2016).sqrt().clip(2e-4),
                           beta=(pl.rolling_cov(c_("r"), c_("rb"), window_size=2016) / c_("rb").rolling_var(2016)).clip(0, 3))
        e = {}
        for n in (1, 3, 6, 12, 24, 48, 96, 288, 864, 2016):
            e[f"ret{n}"] = lc.diff(n) / (c_("sd7") * n**0.5)
            e[f"res{n}"] = (lc.diff(n) - c_("beta") * c_("b").diff(n)) / (c_("sd7") * n**0.5)
            if n <= 288:
                e[f"volr{n}"] = (c_("vol").rolling_mean(n) / c_("vol").rolling_mean(2016).clip(1)).log1p()
        for n in (3, 12, 48, 288):
            e[f"rvr{n}"] = (c_("rv").rolling_mean(n).sqrt() / c_("sd7")).log1p()
        for n in (12, 48, 288, 2016):
            hi, lw = c_("high").rolling_max(n), c_("low").rolling_min(n)
            e[f"pos{n}"] = (c_("close") - lw) / (hi - lw + 1e-12)
        e["max1d"] = c_("r").rolling_max(288) / c_("sd7")
        e["min1d"] = c_("r").rolling_min(288) / c_("sd7")
        e["skew"] = c_("r").rolling_skew(288)
        e["vwap1d"] = (lc - ((c_("close") * c_("vol")).rolling_sum(288) / c_("vol").rolling_sum(288).clip(1)).log()) / (c_("sd7") * 17)
        e["amih"] = (c_("r").abs().rolling_sum(288) / c_("vol").rolling_sum(288).clip(1)).log()
        e["lsd"], e["lsd7"], e["lage"] = c_("sd").log(), c_("sd7").log(), c_("age").forward_fill().log1p()
        px = c_("c1").log().shift(-1)
        y = {f"y{k}": px.shift(-n) - px for k, n in HZ.items()}
        d = d.with_columns(**e, **y, day=c_("ts").dt.truncate("1d"), mk1=c_("b").diff(12), mk4=c_("b").diff(48), mk24=c_("b").diff(288))
        d = d.with_columns(ts=c_("ts").dt.offset_by("5m"))  # 5 分钟条结束后才可决策
        if fk:
            q = fund.filter(c_(fk) == i).sort("ts").select(c_("ts").cast(d.schema["ts"]), fund=c_(fr))
            d = d.join_asof(q, on="ts", strategy="backward")
        d = d.filter(c_("ts").dt.minute() % 15 == 0).join(uni.filter(c_("inst_id") == i).drop("inst_id"), on="day", how="inner")
        d = d.with_columns(inst_id=pl.lit(i)).drop("open", "high", "low", "rv", "h1", "l1", "r", "rb", "b", "c1", "vol", "age", "day")
        out.append(d.with_columns(pl.col(pl.Float64).cast(pl.Float32)))
    r = pl.concat(out, how="diagonal").sort("ts", "inst_id")
    r.write_parquet(D / dst, compression="zstd")
    print(r.shape, r["ts"].min(), r["ts"].max(), r["inst_id"].n_unique())


NOF = {"ts", "inst_id", "close", "sd", "sd7", "beta", "rk", "v30"} | {f"y{k}" for k in HZ}


def single():
    r = pl.scan_parquet(D / "xsfeat.parquet").filter((c_("ts") < T2) & (c_("ts").dt.minute() == 0)).collect().with_columns(pl.col(pl.Float32).fill_nan(None))
    F = [x for x in r.columns if x not in NOF and x not in ("mk1", "mk4", "mk24")]
    r = r.with_columns(seg=pl.when(c_("ts") < datetime(2023, 7, 1, tzinfo=UTC)).then(1).when(c_("ts") < T0).then(2).otherwise(3), N=pl.len().over("ts"))
    r = r.filter(c_("N") >= 20)
    rows = []
    for f in F:
        q = r.select("ts", "seg", *[f"y{k}" for k in HZ], z=(c_(f).rank().over("ts") - 0.5) / c_("N")).drop_nulls("z")
        for k in HZ:
            g = q.group_by("seg").agg(ls=(c_(f"y{k}").filter(c_("z") > 0.8).mean() - c_(f"y{k}").filter(c_("z") <= 0.2).mean()) * 1e4).sort("seg")["ls"].to_list()
            rows.append((f, k, *[round(x, 1) if x is not None else float('nan') for x in g]))
    t = pl.DataFrame(rows, schema=["f", "h", "s1", "s2", "s3"], orient="row").with_columns(m=pl.min_horizontal(c_("s1").abs(), c_("s2").abs(), c_("s3").abs()), same=(c_("s1").sign() == c_("s2").sign()) & (c_("s2").sign() == c_("s3").sign()))
    pl.Config.set_tbl_rows(60)
    for k in HZ:
        print(t.filter((c_("h") == k) & c_("same")).sort("m", descending=True).head(9))
    trials.record("r51_short", variant="xs_single", sample="in_sample", params={"factors": len(F), "horizons": list(HZ)}, metrics={"tests": len(rows)})


if __name__ == "__main__":
    {"feat": feat, "single": single}[sys.argv[1]]()
