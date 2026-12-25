"""沪深 300 / 中证 500 / 中证 1000 指数增强基金（A 类）净值日收益 → fund_enh_nav。来源：天天基金 pingzhongdata。只有现存基金（幸存者偏差）；封存段由 lake.write 自动分开。"""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import polars as pl

from lab import lake

cli = httpx.Client(timeout=20, headers={"Referer": "https://fund.eastmoney.com/"}, follow_redirects=True)


def get(u):
    for i in range(8):
        try:
            r = cli.get(u)
            if r.status_code == 200: return r.text
        except httpx.HTTPError: pass
        time.sleep(1 + i)
    return ""


def one(z):
    c, n, k = z; m = re.search(r"Data_netWorthTrend = (\[.*?\]);", get(f"https://fund.eastmoney.com/pingzhongdata/{c}.js"))
    d = json.loads(m.group(1)) if m else []
    return [(x["x"], c, n, k, float(x["equityReturn"] or 0) / 100, float(x["y"])) for x in d]


t = get("https://fund.eastmoney.com/js/fundcode_search.js"); U = []
for c, _, n, ty, _ in json.loads(t[t.index("["):t.rindex("]") + 1]):
    k = [i for i in ("沪深300", "中证500", "中证1000") if i in n]
    if k and re.search("增强|指增", n) and "债" not in n and not re.search(r"[B-Z]$", n.replace("ETF", "").replace("LOF", "")): U.append((c, n, k[0]))
with ThreadPoolExecutor(4) as ex: R = [r for z in ex.map(one, U) for r in z]
d = pl.DataFrame(R, schema=["x", "code", "name", "idx", "ret", "nav"], orient="row").with_columns(ts=(pl.from_epoch("x", time_unit="ms").dt.replace_time_zone("UTC").dt.offset_by("8h").dt.truncate("1d").dt.offset_by("7h")).cast(pl.Datetime("us", "UTC"))).drop("x")
for y, g in d.with_columns(y=pl.col("ts").dt.year()).group_by("y"): lake.write("fund_enh_nav", g.drop("y"), ts_col="ts", part=str(y[0]))
print(len(U), d["code"].n_unique(), d.height, d["ts"].min(), d.group_by("idx").agg(pl.col("code").n_unique()))
