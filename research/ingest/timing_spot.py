"""Additional minute bars for timing research. Never extend the r20 dataset."""

from concurrent.futures import ThreadPoolExecutor

import polars as pl
from lab import lake
from lab.seal import load_seal
from news_spot_minutes import get
from okx_history import ms_to_utc, okx_raw, read_zip_csv


def load_okx():
    for a in ("BTC", "ETH"):
        parts = []
        for y in range(2022, 2027):
            for m in range(1, 13):
                if (y, m) > (2026, 4):
                    break
                file = okx_raw() / "spot_1m" / f"{y}{m:02d}" / f"{a}-USDT.zip"
                frame = read_zip_csv(file).select(
                    ms_to_utc("open_time").alias("ts"),
                    pl.col("open", "close").cast(pl.Float64),
                    pl.lit(a + "USDT").alias("inst_id"),
                )
                parts.append(frame)
        df = pl.concat(parts).unique("ts").sort("ts")
        assert df["ts"].max() < load_seal().start
        print(a, len(df), df["ts"].min(), df["ts"].max(), flush=True)
        lake.write("timing_okx_1m", df, ts_col="ts", part=a)


def pre(part):
    get(part, "timing_early_1m")


if __name__ == "__main__":
    items = [
        f"{a}USDT_{y}-{m:02d}"
        for y in range(2017, 2022)
        for m in range(1, 13)
        if (y, m) >= (2017, 8)
        for a in ("BTC", "ETH")
    ]
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(pre, part) for part in items]
        load_okx()
        for j in jobs:
            j.result()
    print(len(items), "monthly parts verified")
