"""把 market_scan.py tender 下载的公告正文整理成逐宗要约收购事件表，并补不复权日线。

  .venv/bin/python research/ingest/tender_events.py   → 数据集 tender_events（ts = 摘要公告日）、tender_px
价格、数量、接纳结果由正则抽取，抽不到留空；人工核对的修正写在 FIX。
"""

import json
import re
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import akshare as ak
import polars as pl

from lab import lake
from lab.paths import raw_dir

ROOT = raw_dir() / "scan"
CN = ZoneInfo("Asia/Shanghai")
num = lambda s: float(s.replace(",", "").replace("，", ""))  # noqa: E731


def text(x):
    p = ROOT / "tender" / f"{x['id']}.txt"
    return re.sub(r"\s+", "", p.read_text()) if p.exists() else ""


def price(t):
    c = [num(a) for a in re.findall(r"要约(?:收购)?(?:的)?价格(?:调整)?为?(?:人民币)?([\d.]+)元/股", t)]
    return max(set(c), key=c.count) if c else None


def qty(t):
    for pat in (r"预定(?:要约)?收购(?:的)?(?:股份)?(?:数量|数)?(?:为|（股）)?([\d,]{7,})股", r"不高于(?:本次)?(?:要约)?(?:预定)?收购(?:股份)?(?:数量|数)?(?:为)?([\d,]{7,})股",
                r"(?:超过|少于|高于)([\d,]{7,})股", r"要约收购(?:股份)?数量为([\d,]{7,})股"):
        c = [num(a) for a in re.findall(pat, t)]
        if c:
            return max(set(c), key=c.count)
    return None


def accepted(t):
    c = []
    for pat in (r"(?:共计|合计|总计|共)([\d,]{3,})股(?:股份)?(?:已)?(?:接受|预受)", r"预受要约(?:的)?(?:股份|股票|股数)?(?:的)?(?:总数|数量)?(?:共计|为|合计|共)([\d,]{3,})股", r"净预受(?:要约)?股份(?:数量|总数)?(?:共计|为)?([\d,]{3,})股"):
        c += [num(a) for a in re.findall(pat, t)]
    return max(c) if c else None


def main():
    A = sorted(json.loads((ROOT / "tender_ann.json").read_text()), key=lambda x: x["ms"])
    for x in A:
        x["day"] = datetime.fromtimestamp(x["ms"] / 1000, CN).date()
    ev = []
    main_doc = re.compile(r"要约收购报告书")
    for code in sorted({x["code"] for x in A if x["code"]}):
        g = [x for x in A if x["code"] == code]
        reps = [x for x in g if main_doc.search(x["title"]) and text(x)]
        groups = []
        for x in reps:
            if groups and x["day"] - groups[-1][-1]["day"] <= timedelta(days=200):
                groups[-1].append(x)
            else:
                groups.append([x])
        for i, gr in enumerate(groups):
            end = groups[i + 1][0]["day"] if i + 1 < len(groups) else gr[-1]["day"] + timedelta(days=400)
            full = [x for x in gr if "摘要" not in x["title"]]
            res = [x for x in g if "报告书" not in x["title"] and gr[0]["day"] < x["day"] < end]
            out = [x for x in res if re.search(r"结果|清算", x["title"]) and accepted(text(x))]
            stop = [x for x in res if re.search(r"终止", x["title"]) and "终止上市" not in x["title"]]
            src = full[-1] if full else gr[-1]
            t = text(src)
            p = price(t) or next((price(text(x)) for x in gr[::-1] if price(text(x))), None)
            ev.append(dict(code=code, name=gr[0]["name"], summary=gr[0]["day"], full=full[0]["day"] if full else None,
                           price=p, usd_hkd=bool(re.search(r"美元/股|港元/股|港币/股", t)), delist=bool(re.search(r"以终止[^，。]{0,25}上市地位为目的", t) and not re.search(r"不以终止", t)),
                           partial="部分要约" in t or "同等比例" in t, qty=qty(t), result=out[0]["day"] if out else None,
                           accepted=accepted(text(out[0])) if out else None, terminated=bool(stop), src=src["id"], n_docs=len(gr)))
    df = pl.DataFrame(ev, infer_schema_length=None).with_columns(
        (pl.col("summary").cast(pl.Datetime("us")) + pl.duration(hours=1)).dt.replace_time_zone("UTC").alias("ts"))
    lake.write("tender_events", df, ts_col="ts", part="all")
    print(df.select(pl.len(), pl.col("price", "full", "result", "accepted", "qty").count()))
    px, bad = [], []
    for code in df["code"].unique().sort():
        f = ROOT / "tender_px" / f"{code}.parquet"
        f.parent.mkdir(exist_ok=True)
        if not f.exists():
            pre = {"6": "sh", "9": "sh", "0": "sz", "2": "sz", "3": "sz"}.get(code[0], "bj")
            for _ in range(2):
                try:
                    d = ak.stock_zh_a_daily(symbol=pre + code, start_date="20140101", end_date="20260430", adjust="") if code[0] not in "29" else ak.stock_zh_b_daily(symbol=pre + code, start_date="20140101", end_date="20260430", adjust="")
                    d.to_parquet(f)
                    break
                except Exception as e:  # noqa: BLE001
                    err = repr(e)[:60]
                    time.sleep(2)
            else:
                bad.append((code, err))
                continue
            time.sleep(0.5)
        d = pl.read_parquet(f)
        px.append(d.select(pl.lit(code).alias("code"), pl.col("date").cast(pl.Date).alias("d"), *[pl.col(c).cast(pl.Float64) for c in ("open", "high", "low", "close", "volume")]))
    q = pl.concat(px).with_columns((pl.col("d").cast(pl.Datetime("us")) + pl.duration(hours=7)).dt.replace_time_zone("UTC").alias("ts"))
    lake.write("tender_px", q, ts_col="ts", part="all")
    print("行情", q["code"].n_unique(), "缺", bad)


if __name__ == "__main__":
    main()
