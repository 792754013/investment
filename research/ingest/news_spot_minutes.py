"""Verified BTC/ETH spot minutes for the open NEWS research period."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from time import sleep
from zipfile import ZipFile

import httpx
import polars as pl
from lab import lake
from lab.paths import lake_dir


def get(part, dataset="news_spot_1m"):
    symbol, month = part.split("_")
    if (lake_dir() / dataset / (part + ".parquet")).exists():
        return
    url = f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/1m/{symbol}-1m-{month}.zip"
    for k in range(4):
        try:
            with httpx.Client(timeout=40, follow_redirects=True) as client:
                body = client.get(url).raise_for_status().content
                digest = (
                    client.get(url + ".CHECKSUM").raise_for_status().text.split()[0]
                )
                assert sha256(body).hexdigest() == digest
                with ZipFile(BytesIO(body)) as z:
                    d = pl.read_csv(
                        z.read(z.namelist()[0]), has_header=False, infer_schema_length=0
                    ).select(ts="column_0", open="column_1", close="column_4")
                unit = "ms" if month < "2025-01" else "us"
                d = d.with_columns(
                    pl.from_epoch(pl.col("ts").cast(pl.Int64), time_unit=unit)
                    .dt.cast_time_unit("us")
                    .dt.replace_time_zone("UTC"),
                    pl.col("open", "close").cast(pl.Float64),
                    pl.lit(symbol).alias("inst_id"),
                    pl.lit(digest).alias("sha"),
                )
                assert (
                    d["ts"].dt.strftime("%Y-%m").unique().to_list() == [month]
                    and d["ts"].n_unique() == d.height
                )
                lake.write(dataset, d, ts_col="ts", part=part)
                return
        except (httpx.HTTPError, OSError, ValueError, AssertionError):
            if k == 3:
                raise
            sleep(k + 1)


if __name__ == "__main__":
    parts = [
        f"{a}USDT_{y}-{m:02}"
        for y in range(2022, 2027)
        for m in range(1, 13)
        if (y, m) < (2026, 5)
        for a in ["BTC", "ETH"]
    ]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(get, parts))
    print(len(list((lake_dir() / "news_spot_1m").glob("*.parquet"))))
