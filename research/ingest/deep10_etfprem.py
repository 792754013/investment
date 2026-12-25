"""D35 同指数跨境 ETF：场内日线（腾讯，不复权，含开高低收、成交额）、净值（天天基金，含分红拆分）、公告标题与停牌正文（东方财富 F10）。

只留 2026-05-01 以前：价格请求时就截到 2026-04-30；净值和公告的原始接口会返回全部历史，
下载后先截断再落盘（data/raw/deep10_etfprem/），再用 lab.lake.write 写入数据湖。

用法（仓库根目录）：
  .venv/Scripts/python.exe research/ingest/deep10_etfprem.py px       # 场内日线 → d10_etfprem_px
  .venv/Scripts/python.exe research/ingest/deep10_etfprem.py nav      # 净值、分红拆分 → d10_etfprem_nav
  .venv/Scripts/python.exe research/ingest/deep10_etfprem.py notice   # 公告标题 → d10_etfprem_notice；停牌公告正文 → raw
"""
import json
import re
import sys
import time

import httpx
import polars as pl

from lab import lake
from lab.paths import raw_dir

GROUPS = {
    "ndx": ["513100", "159941", "513300", "159632", "159659", "159660", "159513", "159696", "159501", "513110", "513870", "513390"],
    "spx": ["513500", "513650", "159655", "159612"],
    "n225": ["513880", "513520", "159866", "513000"],
    "hstech": ["513180", "513130", "513010", "513260", "513380", "513580", "513890", "159740", "159741", "159742", "520570", "520590", "520920"],
}
CODES = [(g, c) for g, cs in GROUPS.items() for c in cs]
END = "2026-04-30"
H = {"User-Agent": "Mozilla/5.0"}
RAW = raw_dir() / "deep10_etfprem"


def get(c, url, **kw):
    for i in range(5):
        try:
            r = c.get(url, **kw)
            if r.status_code == 200:
                return r
        except httpx.HTTPError:
            pass
        time.sleep(2 * (i + 1))
    raise RuntimeError(url)


def ts(df):
    """交易日 / 净值日记为当天 07:00 UTC（北京 15:00）。"""
    return df.with_columns(pl.col("d").str.to_date().cast(pl.Datetime("us")).dt.offset_by("7h").dt.replace_time_zone("UTC").alias("ts")).drop("d")


def px():
    fr = []
    with httpx.Client(headers=H, timeout=30) as c:
        for g, code in CODES:
            m = ("sh" if code[0] == "5" else "sz") + code
            rows = {}
            for y in range(2013, 2027, 2):
                e = min(f"{y + 1}-12-31", END)
                j = get(c, "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get", params={"param": f"{m},day,{y}-01-01,{e},640,"}).json()["data"]
                if isinstance(j, dict):
                    for r in j[m].get("day") or []:
                        if r[0] <= END:
                            rows[r[0]] = r
                time.sleep(0.15)
            rows = [rows[k] for k in sorted(rows)]
            (RAW / "px").mkdir(parents=True, exist_ok=True)
            (RAW / "px" / f"{code}.json").write_text(json.dumps(rows), encoding="utf-8")
            a = pl.DataFrame({"d": [r[0] for r in rows], **{k: [float(r[i]) for r in rows] for i, k in ((1, "open"), (2, "close"), (3, "high"), (4, "low"), (5, "vol"))},
                              "amt_wan": [float(r[8]) if len(r) > 8 and r[8] else None for r in rows]}).with_columns(pl.lit(code).alias("code"), pl.lit(g).alias("grp"))
            print(g, code, len(a), a["d"].min(), a["d"].max(), "成交额空", a["amt_wan"].null_count(), flush=True)
            fr.append(ts(a))
    lake.write("d10_etfprem_px", pl.concat(fr), ts_col="ts", part="all")


def nav():
    fr = []
    with httpx.Client(headers={**H, "Referer": "https://fund.eastmoney.com/"}, timeout=30) as c:
        for g, code in CODES:
            t = get(c, f"https://fund.eastmoney.com/pingzhongdata/{code}.js").text
            n = json.loads(re.search(r"Data_netWorthTrend\s*=\s*(\[.*?\]);", t, re.S).group(1))
            a = pl.DataFrame({"x": [r["x"] for r in n], "nav": [float(r["y"]) for r in n], "ret": [float(r["equityReturn"] or 0) / 100 for r in n], "event": [str(r.get("unitMoney") or "") for r in n]})
            a = a.with_columns(pl.from_epoch("x", time_unit="ms").dt.offset_by("8h").dt.strftime("%Y-%m-%d").alias("d"), pl.lit(code).alias("code"), pl.lit(g).alias("grp")).drop("x")
            s = a.filter(pl.col("d") <= END)
            (RAW / "nav").mkdir(parents=True, exist_ok=True)
            s.write_parquet(RAW / "nav" / f"{code}.parquet")
            print(g, code, len(s), s["d"].min(), s["d"].max(), "事件", s.filter(pl.col("event") != "").select("d", "event").rows(), flush=True)
            fr.append(ts(s))
            time.sleep(0.3)
    lake.write("d10_etfprem_nav", pl.concat(fr), ts_col="ts", part="all")


def notice():
    (RAW / "notice").mkdir(parents=True, exist_ok=True)
    (RAW / "halt").mkdir(parents=True, exist_ok=True)
    fr = []
    with httpx.Client(headers={**H, "Referer": "https://fundf10.eastmoney.com/"}, timeout=30) as c:
        for g, code in CODES:
            rows, page = [], 1
            while True:
                d = get(c, "https://api.fund.eastmoney.com/f10/JJGG", params=dict(fundcode=code, pageIndex=page, pageSize=100, type=0)).json()
                it = d.get("Data") or []
                rows += [dict(d=str(x.get("PUBLISHDATEDesc"))[:10], id=x["ID"], title=x.get("TITLE") or "") for x in it]
                if not it or page * 100 >= (d.get("TotalCount") or 0):
                    break
                page += 1
                time.sleep(0.25)
            a = pl.DataFrame(rows, schema={"d": pl.Utf8, "id": pl.Utf8, "title": pl.Utf8}).filter(pl.col("d") <= END).with_columns(pl.lit(code).alias("code"), pl.lit(g).alias("grp"))
            a.write_parquet(RAW / "notice" / f"{code}.parquet")
            print(g, code, len(a), "含停牌", a.filter(pl.col("title").str.contains("停牌")).height, "含溢价", a.filter(pl.col("title").str.contains("溢价")).height, flush=True)
            fr.append(ts(a))
    lake.write("d10_etfprem_notice", pl.concat(fr), ts_col="ts", part="all")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    globals()[sys.argv[1]]()
