"""Open history only. Perpetual hourly taker turnover, spot minutes, OKX archive."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from time import sleep
from zipfile import ZipFile

import httpx
import polars as pl
from lab import lake
from lab.paths import lake_dir
from okx_history import ms_to_utc, okx_raw, read_zip_csv

BASE = [
    "BNB",
    "SOL",
    "XRP",
    "DOT",
    "SAND",
    "LUNA",
    "AVAX",
    "DOGE",
    "ADA",
    "FTM",
    "TRX",
    "MATIC",
    "POL",
    "S",
    "LUNC",
]
EXTRA = [
    "LTC",
    "CHZ",
    "LINK",
    "SHIB",
    "RUNE",
    "NEAR",
    "DYDX",
    "PEPE",
    "SUI",
    "WIF",
    "WLD",
    "ZEC",
    "ENA",
]


def valid(a, m):
    if a == "LUNA":
        return m <= "2022-05"
    if a == "LUNC":
        return m >= "2022-09"
    if a == "FTM":
        return m <= "2025-01"
    if a == "S":
        return m >= "2025-01"
    if a == "MATIC":
        return m <= "2024-09"
    if a == "POL":
        return m >= "2024-09"
    return True


def okx(a, timing=False):
    parts = []
    for y in range(2022, 2027):
        for m in range(1, 13):
            if (y, m) > (2026, 4):
                break
            f = okx_raw() / "spot_1m" / f"{y}{m:02d}" / f"{a}-USDT.zip"
            if timing and not f.exists():
                raise FileNotFoundError(f)
            if f.exists() and valid(a, f"{y}-{m:02d}"):
                parts.append(
                    read_zip_csv(f).select(
                        ms_to_utc("open_time").alias("ts"),
                        pl.col("open", "close").cast(pl.Float64),
                        pl.lit(a).alias("asset"),
                    )
                )
    if parts:
        data = pl.concat(parts).unique("ts").sort("ts")
        if timing:
            data = data.with_columns(inst_id=pl.lit(a + "USDT")).drop("asset")
        lake.write(
            "timing_okx_1m" if timing else "transfer_okx", data, ts_col="ts", part=a
        )
        print("OK", a, len(data), flush=True)


def fetch(client, job, dataset=None):
    a, m, fut = job
    inst = (("1000" + a) if fut and a in ["SHIB", "PEPE", "LUNC"] else a) + "USDT"
    kind, tf, ds = (
        ("futures/um", "1h", "transfer_z") if fut else ("spot", "1m", "transfer_spot")
    )
    part = f"{a}_{m}"
    if dataset:
        assert not fut
        ds = dataset
        part = f"{inst}_{m}"
    if (lake_dir() / ds / (part + ".parquet")).exists():
        return
    url = f"https://data.binance.vision/data/{kind}/monthly/klines/{inst}/{tf}/{inst}-{tf}-{m}.zip"
    for retry in range(4):
        try:
            f = client.get(url)
            if f.status_code == 404 and not dataset:
                print("absent", part, tf, flush=True)
                return
            raw = f.raise_for_status().content
            sha = client.get(url + ".CHECKSUM").raise_for_status().text.split()[0]
            assert sha256(raw).hexdigest() == sha
            with ZipFile(BytesIO(raw)) as z:
                csv = z.read(z.namelist()[0])
            d = pl.read_csv(
                BytesIO(csv),
                has_header=False,
                skip_rows=int(csv.startswith(b"open_time")),
                infer_schema_length=0,
            )
            d.columns = [f"column_{i + 1}" for i in range(d.width)]
            unit = "us" if int(d[0, 0]) > 10**14 else "ms"
            d = d.select(
                ts=pl.from_epoch(pl.col("column_1").cast(pl.Int64), time_unit=unit)
                .dt.cast_time_unit("us")
                .dt.replace_time_zone("UTC"),
                asset=pl.lit(a),
                open=pl.col("column_2").cast(pl.Float64),
                close=pl.col("column_5").cast(pl.Float64),
                vol=pl.col("column_8").cast(pl.Float64),
                buy=pl.col("column_11").cast(pl.Float64),
                sha=pl.lit(sha),
            )
            assert d["ts"].dt.strftime("%Y-%m").unique().to_list() == [m] and d[
                "ts"
            ].n_unique() == len(d)
            if dataset:
                d = d.select(
                    "ts", "open", "close", inst_id=pl.lit(inst), sha=pl.col("sha")
                )
            lake.write(ds, d, ts_col="ts", part=part)
            return
        except (
            httpx.HTTPError,
            OSError,
            ValueError,
            AssertionError,
            pl.exceptions.PolarsError,
        ) as e:
            if retry == 3:
                raise RuntimeError((part, tf)) from e
            else:
                sleep(1 + retry)


def transfer_jobs():
    dates = (
        lake.scan("bn_spot_1d")
        .select(
            a=pl.col("inst_id").str.strip_suffix("USDT"),
            m=pl.col("ts").dt.strftime("%Y-%m"),
        )
        .unique()
        .collect()
    )
    available = set(dates.iter_rows())
    return [
        (a, m, f)
        for a in BASE + EXTRA + ["BTC", "ETH"]
        for b, m in sorted(available)
        if a == b and valid(a, m) and m >= ("2021-01" if a in BASE else "2022-01")
        for f in (True, False)
        if (f and m >= "2022-01") or (not f)
    ]


def main():
    parser = ArgumentParser(
        description="Historical news study ingestion, through April 2026 only"
    )
    parser.add_argument("stage", choices=("spot", "timing", "transfer"))
    stage = parser.parse_args().stage
    dataset = None
    local = []
    if stage == "transfer":
        jobs = transfer_jobs()
        local = BASE
    else:
        early = stage == "timing"
        dataset = "timing_early_1m" if early else "news_spot_1m"
        if early:
            local = ["BTC", "ETH"]
        jobs = [
            (a, f"{y}-{m:02}", False)
            for y in range(2017, 2027)
            for m in range(1, 13)
            if (2017, 8) <= (y, m) < (2026, 5) and (y < 2022) == early
            for a in ("BTC", "ETH")
        ]
    assert all(m < "2026-05" for _, m, _ in jobs)
    with (
        httpx.Client(timeout=40, follow_redirects=True) as client,
        ThreadPoolExecutor(8) as pool,
    ):
        work = [pool.submit(okx, a, stage == "timing") for a in local]
        work.extend(pool.submit(fetch, client, j, dataset) for j in jobs)
        for task in work:
            task.result()
    print(stage, len(jobs), "monthly jobs processed", len(local), "OKX assets")


if __name__ == "__main__":
    main()
