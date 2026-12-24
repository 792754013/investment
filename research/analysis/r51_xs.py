"""短线阶段 0：OKX 永续横截面，5 分钟决策网格。名单每天按此前 30 天成交额前 40，上市满 180 天。先出单因子表，再出 LightGBM。"""
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from lab import lake

D = Path.home() / "lab-data/short"
c_ = pl.col


def build():
    f = D / "okx5m.parquet"
    if f.exists():
        return pl.read_parquet(f)
    out = []
    ids = lake.scan("okx_swap_1m").select("inst_id").unique().collect()["inst_id"].sort().to_list()
    for i in ids:
        d = lake.scan("okx_swap_1m").filter(c_("inst_id") == i).sort("ts").collect()
        if d.height < 1000:
            continue
        g = d.group_by_dynamic("ts", every="5m").agg(open=c_("open").first(), high=c_("high").max(), low=c_("low").min(), close=c_("close").last(),
                                                     vol=c_("vol_quote").sum(), rv=(c_("close").log().diff() ** 2).sum(), c1=c_("close").first(), h1=c_("high").first(), l1=c_("low").first())
        out.append(g.with_columns(inst_id=pl.lit(i), age=(c_("ts") - c_("ts").first()).dt.total_days()))
    r = pl.concat(out)
    r.write_parquet(f, compression="zstd")
    return r


if __name__ == "__main__":
    d = build()
    print(d.height, d["inst_id"].n_unique(), d["ts"].min(), d["ts"].max())
