"""短线阶段 0：Binance BTC/ETH 1 秒成交 → 1 分钟特征条，存 ~/lab-data/short/bn1m_*.parquet。用法：r51_bars.py BTC|ETH"""
import sys
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from lab import lake

OUT = Path.home() / "lab-data/short"


def month(inst: str, y: int, m: int) -> pl.DataFrame:
    a = datetime(y, m, 1, tzinfo=UTC)
    b = datetime(y + m // 12, m % 12 + 1, 1, tzinfo=UTC)
    s = lake.scan("bn_swap_1s").filter((pl.col("inst_id") == inst) & (pl.col("ts") >= a) & (pl.col("ts") < b)).sort("ts").collect()
    s = s.with_columns(sec=pl.col("ts").dt.second(), sv=2 * pl.col("buy_quote") - pl.col("vol_quote"),
                       r=pl.col("close").log().diff().fill_null(0))
    return s.group_by_dynamic("ts", every="1m").agg(
        open=pl.col("open").first(), high=pl.col("high").max(), low=pl.col("low").min(), close=pl.col("close").last(),
        vol=pl.col("vol_quote").sum(), sv=pl.col("sv").sum(), sv10=pl.col("sv").filter(pl.col("sec") >= 50).sum(),
        v10=pl.col("vol_quote").filter(pl.col("sec") >= 50).sum(), n=pl.col("n_trades").sum(),
        big=pl.col("max_trade_quote").max(), rv=(pl.col("r") ** 2).sum(),
        r10=pl.col("r").filter(pl.col("sec") >= 50).sum(),
        # 下一分钟吃单用的不利价：本分钟第 1～3 秒的最高、最低
        ask=pl.col("high").filter(pl.col("sec").is_between(1, 3)).max(), bid=pl.col("low").filter(pl.col("sec").is_between(1, 3)).min())


if __name__ == "__main__":
    c = sys.argv[1]
    df = pl.concat([month(f"{c}-USDT-SWAP", y, m) for y in range(2022, 2027) for m in range(1, 13) if (y, m) <= (2026, 4)])
    df.write_parquet(OUT / f"bn1m_{c}.parquet", compression="zstd")
    print(c, df.height, df["ts"].min(), df["ts"].max(), df.null_count().row(0))
