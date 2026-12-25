"""deep10 / D37、D40：Yahoo 日线（SPY、IEF、TLT 等，含复权收盘）→ 数据湖 d10_us_daily。

FRED 当天连不上（超时），10 年期收益率改用已有的 ext_macro.us10y，3 个月国库券用 Yahoo ^IRX。

只请求 2026-05-01 之前的数据（period2 截止），不会把封存段下载到本地。
长表：ts（交易日 00:00 UTC）、series、open、high、low、close、adj（分红再投资复权收盘）、volume。

用法：.venv/Scripts/python.exe research/ingest/deep10_yahoo.py
"""
import json
import time
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import httpx
import polars as pl

from lab import lake
from lab.paths import raw_dir

NY = ZoneInfo("America/New_York")
UA = {"User-Agent": "Mozilla/5.0"}
P1 = int(datetime(1990, 1, 1, tzinfo=UTC).timestamp())
P2 = int(datetime(2026, 5, 1, tzinfo=UTC).timestamp())
SYMS = {"SPY": "SPY", "IEF": "IEF", "TLT": "TLT", "SHY": "SHY", "BIL": "BIL", "AGG": "AGG", "EDV": "EDV",
        "VFITX": "VFITX", "VUSTX": "VUSTX", "ES=F": "ES_F", "ZN=F": "ZN_F", "ZB=F": "ZB_F",
        "^GSPC": "GSPC", "^IRX": "IRX", "^SP500TR": "SP500TR"}
ROOT = raw_dir() / "deep10_yahoo"


def yahoo(c: httpx.Client, sym: str, name: str) -> pl.DataFrame:
    p = ROOT / f"{name}.json"
    if not p.exists():
        for i in range(5):
            r = c.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
                      params={"period1": P1, "period2": P2, "interval": "1d", "events": "div,split"})
            if r.status_code == 200:
                break
            time.sleep(3 * 2 ** i)
        r.raise_for_status()
        p.write_bytes(r.content)
        time.sleep(1)
    d = json.loads(p.read_text())["chart"]["result"][0]
    q = d["indicators"]["quote"][0]
    adj = d["indicators"].get("adjclose", [{}])[0].get("adjclose") or q["close"]
    # 期货的时间戳是纽约时间 0 点；meta.gmtoffset 只有当前一个值，夏令时会错一天，所以按纽约时区换算
    dates = [datetime.fromtimestamp(t, NY).replace(hour=0, minute=0, second=0, tzinfo=UTC) for t in d["timestamp"]]
    return pl.DataFrame({"ts": dates, "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
                         "adj": adj, "volume": [None if v is None else float(v) for v in q["volume"]]},
                        schema_overrides={k: pl.Float64 for k in ("open", "high", "low", "close", "adj", "volume")},
                        strict=False).with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC")))


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    cols = ["ts", "series", "open", "high", "low", "close", "adj", "volume"]
    with httpx.Client(headers=UA, timeout=60, follow_redirects=True) as c:
        for sym, name in SYMS.items():
            try:
                df = yahoo(c, sym, name)
            except Exception as e:  # noqa: BLE001
                print(name, "失败", repr(e)[:200])
                continue
            df = (df.drop_nulls("close").unique("ts", keep="last").sort("ts")
                  .with_columns(pl.lit(name).alias("series")).select(cols))
            assert df["ts"].max() < datetime(2026, 5, 1, tzinfo=UTC)
            lake.write("d10_us_daily", df, ts_col="ts", part=name)
            print(name, df.height, df["ts"].min().date(), df["ts"].max().date())


if __name__ == "__main__":
    main()
