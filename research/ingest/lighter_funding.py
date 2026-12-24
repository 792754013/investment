"""Lighter 每小时资金费（公开接口）。用法：lighter_funding.py [起 止 输出文件名]。输出 ~/lab-data/lighter/funding.parquet：ts, sym, rate（多头付为正，小数，不是百分数）。"""
import json
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

L = Path.home() / "lab-data/lighter"
A, B = (int(datetime(*d, tzinfo=UTC).timestamp()) for d in ((2025, 7, 1), (2026, 5, 1)))
if len(sys.argv) > 3: A, B = (int(datetime.fromisoformat(x).replace(tzinfo=UTC).timestamp()) for x in sys.argv[1:3])
URL = "https://mainnet.zklighter.elliot.ai/api/v1/fundings?market_id={}&resolution=1h&start_timestamp={}&end_timestamp={}&count_back=700"


def get(u):
    for k in range(6):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30))
            return r.get("fundings") or []
        except Exception as e:
            err = e; time.sleep(5 * (k + 1))
    raise err


if __name__ == "__main__":
    from r64_ltpanel import MK
    ok = set(pl.read_parquet(L.parent / "short/ltmap.parquet")["sym"].to_list()); out = []
    for m, s in [(m, v[0]) for m, v in MK.items()] + [(28, "MKR"), (51, "RESOLV"), (57, "PROVE")]:
        if s not in ok | {"MKR", "RESOLV", "PROVE"}: continue
        n0 = len(out)
        for a in range(A, B, 600 * 3600):
            for f in get(URL.format(m, a, min(a + 600 * 3600, B))):
                out.append((f["timestamp"], s, float(f["rate"]) / 100 * (1 if f["direction"] == "long" else -1)))
            time.sleep(1.1)
        print(m, s, len(out) - n0, flush=True)
    d = pl.DataFrame(out, schema=["t", "sym", "rate"], orient="row").unique(["t", "sym"]).with_columns(ts=pl.from_epoch("t").dt.replace_time_zone("UTC").cast(pl.Datetime("us", "UTC"))).select("ts", "sym", "rate").sort("ts", "sym")
    d.write_parquet(L / (sys.argv[3] if len(sys.argv) > 3 else "funding.parquet"), compression="zstd"); print(d.shape, d["sym"].n_unique(), d["ts"].min(), d["ts"].max())
