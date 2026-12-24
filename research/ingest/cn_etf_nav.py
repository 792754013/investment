"""代表性 ETF 的净值日收益（天天基金，含分红拆分）和场内收盘价（腾讯，不复权，只取到 2026-04-30）。
数据集 cn_etf_nav：code, nav（单位净值）, ret（日收益）, close（场内价，缺则空）, ts。
"""
import json
import re

import httpx
import polars as pl

from lab import lake

CODES = {"510300": "sh", "512100": "sh", "511260": "sh", "518880": "sh", "513500": "sh"}
fr = []
for c, m in CODES.items():
    t = httpx.get(f"https://fund.eastmoney.com/pingzhongdata/{c}.js", timeout=30, headers={"Referer": "https://fund.eastmoney.com/"}).text
    n = json.loads(re.search(r"Data_netWorthTrend\s*=\s*(\[.*?\]);", t, re.S).group(1))
    a = pl.DataFrame({"x": [r["x"] for r in n], "nav": [float(r["y"]) for r in n], "ret": [float(r["equityReturn"] or 0) / 100 for r in n]})
    a = a.with_columns((pl.from_epoch("x", time_unit="ms").dt.offset_by("8h")).dt.date().alias("d")).drop("x")
    p = {}
    for y in range(2011, 2027, 2):
        e = min(f"{y + 1}-12-31", "2026-04-30")
        j = httpx.get("https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get", params={"param": f"{m}{c},day,{y}-01-01,{e},640,"}, timeout=30).json()["data"]
        p |= {r[0]: float(r[2]) for r in (j[m + c].get("day") or [])} if isinstance(j, dict) else {}
    b = pl.DataFrame({"d": list(p), "close": list(p.values())}).with_columns(pl.col("d").str.to_date())
    a = a.join(b, on="d", how="left").with_columns(pl.lit(c).alias("code"), pl.col("d").cast(pl.Datetime("us")).dt.offset_by("7h").dt.replace_time_zone("UTC").alias("ts")).drop("d")
    s = a.filter(pl.col("ts") < pl.datetime(2026, 5, 1, time_zone="UTC"))
    print(c, len(s), s["ts"].min().date(), s["ts"].max().date(), "最大日涨跌", s["ret"].max(), s["ret"].min(), "缺场内价", s["close"].null_count())
    fr.append(a)
lake.write("cn_etf_nav", pl.concat(fr), ts_col="ts", part="all")
