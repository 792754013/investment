"""D95 可转债优先配售：条款、发行公告日、中止发行公告。全部公开接口，不需要 Key，可重复运行。

  terms     东方财富数据中心 RPT_BOND_CB_LIST 整表 → raw/deep10_cbrights/terms.json → lake d10_cb_terms（按申购日，封存段自动分流）
            每股配售额 FIRST_PER_PREPLACING（元/股）、股权登记日 SECURITY_START_DATE、申购日 PUBLIC_START_DATE、初始转股价、规模、上市日。
            不入库 FIRST_PROFIT 等收益字段和当前价字段。
  abort     巨潮标题检索“可转债 + 中止/暂停/暂缓/取消/终止发行”，2017-09～2026-04 → raw → lake d10_cb_abort
  notice    巨潮按月检索“可转换公司债券发行公告”（正式发行公告，2017-09～2026-04）→ lake d10_cb_notice，用来找“发了公告但没发成”的券
用法：.venv/Scripts/python.exe research/ingest/deep10_cbrights.py terms|abort|notice
"""

import json
import re
import sys
import time

import httpx
import polars as pl

from lab import lake
from lab.paths import raw_dir

ROOT = raw_dir() / "deep10_cbrights"
C = httpx.Client(timeout=40, headers={"User-Agent": "Mozilla/5.0"}, follow_redirects=True)
COLS = ["SECURITY_CODE", "SECURITY_NAME_ABBR", "TRADE_MARKET", "CONVERT_STOCK_CODE", "SECURITY_SHORT_NAME",
        "PUBLIC_START_DATE", "SECURITY_START_DATE", "BOND_START_DATE", "LISTING_DATE", "ACTUAL_ISSUE_SCALE",
        "FIRST_PER_PREPLACING", "INITIAL_TRANSFER_PRICE", "RATING", "CORRECODE", "CORRECODEO", "PARAM_NAME",
        "ONLINE_GENERAL_LWR"]


def get(url, **kw):
    for i in range(5):
        try:
            r = C.request(kw.pop("method", "GET"), url, **kw)
            r.raise_for_status()
            return r
        except httpx.HTTPError:
            if i == 4:
                raise
            time.sleep(2 * (i + 1))


def terms():
    rows, p, pages = [], 1, 1
    while p <= pages:
        d = get("https://datacenter-web.eastmoney.com/api/data/v1/get", params=dict(
            sortColumns="PUBLIC_START_DATE", sortTypes=-1, pageSize=500, pageNumber=p,
            reportName="RPT_BOND_CB_LIST", columns="ALL", source="WEB", client="WEB")).json()["result"]
        pages = d["pages"]
        rows += [{c: r.get(c) for c in COLS} for r in d["data"]]
        p += 1
        time.sleep(0.5)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "terms.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    df = pl.DataFrame(rows, infer_schema_length=None, strict=False).filter(pl.col("PUBLIC_START_DATE").is_not_null())
    for c in ("PUBLIC_START_DATE", "SECURITY_START_DATE", "BOND_START_DATE", "LISTING_DATE"):
        df = df.with_columns(pl.col(c).str.slice(0, 10).str.to_date("%Y-%m-%d"))
    df = df.with_columns((pl.col("PUBLIC_START_DATE").cast(pl.Datetime("us")) + pl.duration(hours=7))
                         .dt.replace_time_zone("UTC").alias("ts"))
    lake.write("d10_cb_terms", df, ts_col="ts", part="all")
    print("d10_cb_terms", df.height, "封存前", df.filter(pl.col("PUBLIC_START_DATE") < pl.date(2026, 5, 1)).height)


KW = ["可转换公司债券 中止发行", "可转换公司债券 暂停发行", "可转换公司债券 暂缓发行", "可转换公司债券 取消发行",
      "可转换公司债券 终止发行", "可转换公司债券 推迟发行", "可转换公司债券 延期发行", "可转债 中止发行", "可转债 暂停发行",
      "可转换公司债券 发行失败", "可转换公司债券 调整发行"]
PAT = re.compile(r"中止|暂停|暂缓|取消|终止|推迟|延期|延迟|失败|调整")


def abort():
    out = {}
    for kw in KW:
        page = 1
        while True:
            d = get("http://www.cninfo.com.cn/new/hisAnnouncement/query", method="POST", data=dict(
                pageNum=page, pageSize=30, column="szse", tabName="fulltext", plate="", stock="", searchkey=kw,
                secid="", category="", trade="", seDate="2017-09-01~2026-04-30", sortName="", sortType="",
                isHLtitle="false")).json()
            for a in d.get("announcements") or []:
                t = re.sub(r"</?em>", "", a["announcementTitle"])
                if PAT.search(t) and re.search(r"可转|可转换", t):
                    out[a["announcementId"]] = dict(code=a["secCode"], name=a["secName"], title=t,
                                                    t_ms=a["announcementTime"], url=a["adjunctUrl"])
            if not d.get("hasMore") or page >= 20:
                break
            page += 1
            time.sleep(0.6)
        print(kw, "累计", len(out), flush=True)
        time.sleep(0.6)
    df = pl.DataFrame(list(out.values())).with_columns(
        pl.from_epoch("t_ms", time_unit="ms").dt.cast_time_unit("us").dt.replace_time_zone("UTC").alias("ts")).drop("t_ms")
    (ROOT / "abort.json").write_text(json.dumps(list(out.values()), ensure_ascii=False), encoding="utf-8")
    lake.write("d10_cb_abort", df, ts_col="ts", part="all")
    print("d10_cb_abort", df.height)


def notice():
    from datetime import date, timedelta
    out, d0 = {}, date(2017, 9, 1)
    while d0 < date(2026, 5, 1):
        d1 = (d0.replace(day=28) + timedelta(days=4)).replace(day=1)
        page = 1
        while True:
            d = get("http://www.cninfo.com.cn/new/hisAnnouncement/query", method="POST", data=dict(
                pageNum=page, pageSize=30, column="szse", tabName="fulltext", plate="", stock="",
                searchkey="可转换公司债券发行公告", secid="", category="", trade="",
                seDate=f"{d0}~{d1 - timedelta(days=1)}", sortName="", sortType="", isHLtitle="false")).json()
            for a in d.get("announcements") or []:
                t = re.sub(r"</?em>", "", a["announcementTitle"])
                if "发行公告" in t and "可转" in t and "提示" not in t:
                    out[a["announcementId"]] = dict(code=a["secCode"], name=a["secName"], title=t,
                                                    t_ms=a["announcementTime"], url=a["adjunctUrl"])
            if not d.get("hasMore") or page >= 30:
                break
            page += 1
            time.sleep(0.4)
        print(d0, "页", page, "累计", len(out), flush=True)
        d0 = d1
        time.sleep(0.4)
    df = pl.DataFrame(list(out.values())).with_columns(
        pl.from_epoch("t_ms", time_unit="ms").dt.cast_time_unit("us").dt.replace_time_zone("UTC").alias("ts")).drop("t_ms")
    lake.write("d10_cb_notice", df, ts_col="ts", part="all")
    print("d10_cb_notice", df.height)


if __name__ == "__main__":
    {"terms": terms, "abort": abort, "notice": notice}[sys.argv[1]]()
