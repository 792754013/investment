"""baostock 当日 ST 标记与独立收盘价（只给 OPP-009 判定的修正口径和核对用）。
用法：uv run --no-project --with baostock --with polars python research/ingest/cn_st_flag.py <输出目录> <分片> <总片数>
"""
import json
import sys
from pathlib import Path

import baostock as bs
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
out, k, n = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
b = json.loads((ROOT / "data/raw/cn_stock/basic.json").read_text())
cs = [x[0] for x in b if x[0][3:5] in ("60", "00") and x[2] < "2025-12" and (not x[3] or x[3] > "2026-04")][k::n]
bs.login()
rows, bad = [], []
for c in cs:
    for _ in range(3):
        r = bs.query_history_k_data_plus(c, "date,code,close,preclose,pctChg,tradestatus,isST", start_date="2026-05-01", end_date="2026-12-23", frequency="d", adjustflag="3")
        if r.error_code == "0":
            break
        bs.login()
    else:
        bad.append(c)
        continue
    while r.next():
        rows.append(r.get_row_data())
bs.logout()
pl.DataFrame(rows, schema=["date", "code", "close", "preclose", "pctChg", "tradestatus", "isST"], orient="row").with_columns(pl.col("code").str.replace(r"\.", "")).write_parquet(out / f"st_{k}.parquet")
print(k, len(cs), len(rows), "失败", bad)
