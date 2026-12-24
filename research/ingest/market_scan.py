"""全市场方向复核用的数据（docs/research/SCAN-2026-12-plan.md）。全部是公开接口，不需要 Key，可重复运行。

  uv run python research/ingest/market_scan.py ipo|cb|dvol|unlock|unlock_ingest|tender
raw 在 data/raw/scan/；入库数据集：scan_ipo、scan_cb、dvol_1d、unlock_daily。tender 只下载公告列表和 PDF 文字。
"""

import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import httpx
import polars as pl

from lab import lake
from lab.paths import raw_dir

ROOT = raw_dir() / "scan"
C = httpx.Client(timeout=40, headers={"User-Agent": "Mozilla/5.0"}, follow_redirects=True)


def get(url, **kw):
    for i in range(4):
        try:
            r = C.get(url, **kw)
            r.raise_for_status()
            return r
        except httpx.HTTPError:
            if i == 3:
                raise
            time.sleep(2 * (i + 1))


def em(report, sort):
    """东方财富数据中心，整表分页。"""
    def page(p):
        return get("https://datacenter-web.eastmoney.com/api/data/v1/get", params=dict(
            sortColumns=sort, sortTypes=-1, pageSize=500, pageNumber=p, reportName=report,
            columns="ALL", source="WEB", client="WEB")).json()["result"]
    first = page(1)
    rows = first["data"]
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(page, range(2, first["pages"] + 1)):
            rows += r["data"]
    return rows


def save_em(report, sort, dataset, cols):
    rows = em(report, sort)
    (ROOT / f"{dataset}.json").write_text(json.dumps(rows, ensure_ascii=False))
    df = pl.DataFrame([{c: r.get(c) for c in cols} for r in rows], infer_schema_length=None, strict=False)
    df = df.filter(pl.col(sort).is_not_null()).with_columns(
        (pl.col(sort).str.slice(0, 10).str.to_datetime("%Y-%m-%d") + pl.duration(hours=7))
        .dt.replace_time_zone("UTC").alias("ts"))
    lake.write(dataset, df, ts_col="ts", part="all")
    print(dataset, len(df))


def ipo():
    save_em("RPTA_APP_IPOAPPLY", "APPLY_DATE", "scan_ipo", [
        "SECURITY_CODE", "SECURITY_NAME", "APPLY_DATE", "LISTING_DATE", "MARKET", "MARKET_TYPE_NEW", "ISSUE_PRICE",
        "ONLINE_APPLY_UPPER", "ONLINE_ISSUE_LWR", "EACHBALLOT_SHARES", "LD_CLOSE_CHANGE", "LD_OPEN_PREMIUM",
        "TOTAL_CHANGE", "PROFIT", "OPEN_PRICE", "CLOSE_PRICE", "OPEN_AVERAGE_PRICE", "CONTINUOUS_1WORD_NUM", "IS_BEIJING"])


def cb():
    save_em("RPT_BOND_CB_LIST", "PUBLIC_START_DATE", "scan_cb", [
        "SECURITY_CODE", "SECURITY_NAME_ABBR", "PUBLIC_START_DATE", "LISTING_DATE", "ONLINE_GENERAL_LWR",
        "ONLINE_GENERAL_AAU", "ACTUAL_ISSUE_SCALE"])


def dvol():
    out = []
    for cur in ("BTC", "ETH"):
        end = int(datetime.now(UTC).timestamp() * 1000)
        while True:
            r = get("https://www.deribit.com/api/v2/public/get_volatility_index_data", params=dict(
                currency=cur, start_timestamp=1609459200000, end_timestamp=end, resolution="1D")).json()["result"]
            out += [(cur, *x) for x in r["data"]]
            if not r.get("continuation"):
                break
            end = r["continuation"]
    df = pl.DataFrame(out, schema=["currency", "ms", "open", "high", "low", "close"], orient="row").unique(["currency", "ms"])
    df = df.with_columns(pl.from_epoch("ms", time_unit="ms").dt.cast_time_unit("us").dt.replace_time_zone("UTC").alias("ts")).sort("currency", "ts")
    lake.write("dvol_1d", df.drop("ms"), ts_col="ts", part="all")
    print("dvol_1d", len(df))


def unlock():
    d = ROOT / "unlock"
    d.mkdir(parents=True, exist_ok=True)
    names = get("https://defillama-datasets.llama.fi/emissionsProtocolsList").json()

    def one(n):
        p = d / f"{n}.json"
        if not p.exists():
            try:
                p.write_bytes(get(f"https://defillama-datasets.llama.fi/emissions/{n}").content)
            except httpx.HTTPError:
                return n
    with ThreadPoolExecutor(8) as ex:
        bad = [x for x in ex.map(one, names) if x]
    print("unlock", len(names), "失败", bad[:20])


def unlock_ingest():
    """逐币汇总每日累计解锁量（不含挖矿激励和非流通类），代码经 CoinGecko 列表对应到交易代码。"""
    sym = {x["id"]: x["symbol"].upper() for x in get("https://api.coingecko.com/api/v3/coins/list").json()}
    out = []
    for f in sorted((ROOT / "unlock").glob("*.json")):
        x = json.loads(f.read_text())
        g = x.get("gecko_id")
        if g not in sym:
            continue
        cat = x.get("categories") or {}
        skip = set(cat.get("farming", [])) | set(cat.get("noncirculating", [])) | set(cat.get("burned", []))
        tot = {}
        for sec in (x.get("documentedData") or {}).get("data", []):
            if sec["label"] in skip:
                continue
            for r in sec["data"]:
                tot[r["timestamp"]] = tot.get(r["timestamp"], 0) + (r["unlocked"] or 0)
        out += [(g, sym[g], t, float(v)) for t, v in tot.items()]
    df = pl.DataFrame(out, schema=["gecko_id", "symbol", "s", "unlocked"], orient="row").with_columns(
        pl.from_epoch("s").dt.cast_time_unit("us").dt.replace_time_zone("UTC").alias("ts")).drop("s").sort("gecko_id", "ts")
    lake.write("unlock_daily", df, ts_col="ts", part="all")
    print("unlock_daily", df["gecko_id"].n_unique(), len(df))


def cninfo(kw, a, b):
    cache = ROOT / "cninfo" / f"{kw}_{a}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    rows, p = [], 1
    while True:
        for i in range(4):
            try:
                r = C.post("http://www.cninfo.com.cn/new/hisAnnouncement/query", data=dict(
                    pageNum=p, pageSize=30, column="szse", tabName="fulltext", plate="", stock="", searchkey=kw,
                    secid="", category="", trade="", seDate=f"{a}~{b}", sortName="", sortType="", isHLtitle="false")).json()
                break
            except (httpx.HTTPError, ValueError) as e:
                err = repr(e)[:150]
                time.sleep(4 * (i + 1))
        else:
            raise RuntimeError(f"cninfo {kw} {a} 第 {p} 页失败 {err}")
        rows += r["announcements"] or []
        if not r["announcements"] or not r.get("hasMore"):
            cache.parent.mkdir(exist_ok=True)
            cache.write_text(json.dumps(rows, ensure_ascii=False))
            return rows
        time.sleep(0.3)
        p += 1


def tender():
    """公告只取封存起点之前的。"""
    jobs = [(kw, f"{y}-01-01", "2026-04-30" if y == 2026 else f"{y}-12-31")
            for kw in ("要约收购报告书", "要约收购结果", "要约收购清算", "终止要约收购") for y in range(2014, 2027)]
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(lambda j: cninfo(*j), jobs))
    ann = {x["announcementId"]: {
        "id": x["announcementId"], "code": x["secCode"], "name": x["secName"], "ms": x["announcementTime"],
        "title": re.sub("<.*?>", "", x["announcementTitle"]), "url": x["adjunctUrl"]} for r in res for x in r}
    (ROOT / "tender_ann.json").write_text(json.dumps(list(ann.values()), ensure_ascii=False, indent=0))
    noise = re.compile(r"法律意见|财务顾问|核查|关注|问询|回复|督导|英文|（英）|提示性公告|董事会")
    want = [x for x in ann.values() if x["url"].upper().endswith("PDF")
            and not (("报告书" in x["title"]) and noise.search(x["title"]))]
    d = ROOT / "tender"
    d.mkdir(exist_ok=True)

    def one(x):
        t = d / f"{x['id']}.txt"
        if t.exists():
            return
        try:
            pdf = d / f"{x['id']}.pdf"
            pdf.write_bytes(get("http://static.cninfo.com.cn/" + x["url"]).content)
            subprocess.run([sys.executable, "-I", "-c",
                            "import sys,pypdf;r=pypdf.PdfReader(sys.argv[1]);"
                            "open(sys.argv[2],'w').write('\\n'.join((p.extract_text() or '') for p in r.pages[:25]))",
                            str(pdf), str(t)], check=True, capture_output=True, timeout=120)
        except Exception as e:  # noqa: BLE001 单个文件失败只记录
            return f"{x['id']} {x['title'][:30]} {type(e).__name__}"
    with ThreadPoolExecutor(6) as ex:
        bad = [r for r in ex.map(one, want) if r]
    print("公告", len(ann), "正文", len(want), "失败", len(bad), bad[:5])


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    globals()[sys.argv[1]]()
