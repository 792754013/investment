"""D35：临时停牌日期 → d10_etfprem_halt（纳指、标普、日经三组，2019 年起、2026-05-01 以前）。

正文接口 np-cnotice-fund.eastmoney.com 抓到 272 份后按 IP 断连，不再硬抓。改为：
  1. 标题含"停牌"的溢价类公告：停牌日 = 公告日（天天基金的公告日就是生效日；用已抓到的正文核对）。
  2. 已抓到的正文里另写明了停牌日的，补进来（标题只写"溢价风险提示"的也会停牌）。
停牌方式几乎都是"开市起至 10:30"；全天停牌以日线缺失为准，不靠这张表。
字段：code、ts（停牌当天 07:00 UTC）、how（title / body）。
"""
import json
import re

import polars as pl

from lab import lake
from lab.paths import raw_dir

RAW = raw_dir() / "deep10_etfprem" / "halt"
n = (lake.scan("d10_etfprem_notice").filter(pl.col("grp") != "hstech", pl.col("ts") >= pl.datetime(2019, 1, 1, time_zone="UTC"),
     pl.col("title").str.contains("停牌|溢价"), ~pl.col("title").str.contains("估值|联接")).collect().with_columns(pl.col("ts").dt.strftime("%Y-%m-%d").alias("d")))
rows, ok, bad, got, extra = [], 0, [], 0, 0
for r in n.iter_rows(named=True):
    tit, dates = "停牌" in r["title"], []
    p = RAW / f"{r['id']}.json"
    if p.exists():
        got += 1
        t = re.sub(r"\s+", "", json.loads(p.read_text(encoding="utf-8"))["c"] or "")
        for s in re.split(r"[。；]", t):
            if "停牌" not in s or re.search(r"有权|可能|若本基金|未有效回落|估值", s):
                continue
            m = re.search(r"(20\d\d)年(\d{1,2})月(\d{1,2})日", s)
            if m:
                dates.append(f"{m[1]}-{int(m[2]):02d}-{int(m[3]):02d}")
        if tit and dates:
            ok += dates[0] == r["d"]
            if dates[0] != r["d"]:
                bad.append((r["code"], r["d"], dates[0]))
        extra += (not tit) and bool(dates)
    if tit:
        rows.append(dict(code=r["code"], d=r["d"], how="title"))
    rows += [dict(code=r["code"], d=d, how="body") for d in dates]
a = pl.DataFrame(rows).unique(["code", "d"]).filter(pl.col("d") <= "2026-04-30").sort("code", "d")
print("公告", len(n), "有正文", got, "标题日=正文日", ok, "不一致", bad, "只有正文写停牌", extra, "停牌日", len(a))
print(a.group_by("code", pl.col("d").str.slice(0, 4).alias("y")).len().sort("code", "y").to_pandas().to_string())
lake.write("d10_etfprem_halt", a.with_columns(pl.col("d").str.to_date().cast(pl.Datetime("us")).dt.offset_by("7h").dt.replace_time_zone("UTC").alias("ts")).drop("d"), ts_col="ts", part="all")
