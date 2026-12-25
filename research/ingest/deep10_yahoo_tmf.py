"""deep10 / D40 事后核对用：TMF（三倍做多长债 ETF）、TBT、^TYX（30 年期收益率）→ d10_us_daily。只请求 2026-05-01 之前。"""
from datetime import UTC, datetime

import httpx

import deep10_yahoo as y
from lab import lake

if __name__ == "__main__":
    with httpx.Client(headers=y.UA, timeout=60, follow_redirects=True) as c:
        for sym, name in {"TMF": "TMF", "^TYX": "TYX"}.items():
            df = y.yahoo(c, sym, name).drop_nulls("close").unique("ts", keep="last").sort("ts")
            df = df.with_columns(y.pl.lit(name).alias("series")).select("ts", "series", "open", "high", "low", "close", "adj", "volume")
            assert df["ts"].max() < datetime(2026, 5, 1, tzinfo=UTC)
            lake.write("d10_us_daily", df, ts_col="ts", part=name)
            print(name, df.height, df["ts"].min().date(), df["ts"].max().date())
