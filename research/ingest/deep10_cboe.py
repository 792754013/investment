"""D36：VX 期货逐合约日线、VIX 类指数、波动率 ETF 和标普全收益日线。

来源（都免费、无需账号）：
  CBOE 新文件  https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_<到期日>.csv（2013 年起到期）
  CBOE 旧文件  https://cdn.cboe.com/resources/futures/archive/volume-and-price/CFE_<月代码><年>_VX.csv（2004～2013 年 4 月到期）
  CBOE 指数    https://cdn-api.cboe.com/api/global/us_indices/daily_prices/<代码>_History.csv
  ProShares 净值 https://accounts.profunds.com/etfdata/ByFund/<代码>-historical_nav.csv（VIXY、UVXY、SVXY，核对合成序列用）
  Yahoo        https://query1.finance.yahoo.com/v8/finance/chart/<代码>（截止 2026-05-01，不取之后的行情）

封存：下载后先删掉 2026-05-01 以后的行，再写盘；入库再走 lab.lake.write 自动分流。
用法：python research/ingest/deep10_cboe.py download | ingest
"""

import io
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone

import polars as pl

from lab import lake
from lab.paths import REPO_ROOT

RAW = REPO_ROOT / "data" / "raw" / "deep10_cboe"
CUT = date(2026, 5, 1)
CUT_TS = int(datetime(2026, 5, 1, tzinfo=timezone.utc).timestamp())
UA = {"User-Agent": "Mozilla/5.0"}
LIST = "https://www.cboe.com/us/futures/market_statistics/historical_data/product/list/VX/"
CODES = "FGHJKMNQUVXZ"
YAHOO = ["VIXY", "UVXY", "SVXY", "VXX", "^SP500TR", "^VIX3M", "^IRX", "BIL", "SHY"]
INDEX = ["VIX", "VIX3M", "PUT"]
NAV = ["VIXY", "UVXY", "SVXY"]


def get(url: str) -> bytes | None:
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            time.sleep(2 * 2**k)
        except Exception:
            time.sleep(2 * 2**k)
    return None


def pdate(s: str) -> date | None:
    s = s.strip()
    for f in ("%Y-%m-%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(s, f).date()
        except ValueError:
            pass
    return None


def trim(b: bytes) -> str:
    """只留表头和封存起点之前的行。"""
    out = []
    for ln in b.decode("utf-8", "replace").splitlines():
        d = pdate(ln.split(",")[0])
        if d is None:
            if re.search("date", ln, re.I):
                out.append(ln)
        elif d < CUT:
            out.append(ln)
    return "\n".join(out) + "\n"


def one(job):
    url, path = job
    if path.exists():
        return path.name, "skip"
    b = get(url)
    if b is None:
        return path.name, "missing"
    path.write_text(trim(b), encoding="utf-8")
    return path.name, "ok"


def download():
    (RAW / "vx").mkdir(parents=True, exist_ok=True)
    lst = json.loads(get(LIST))
    rows = [r for y in lst.values() for r in y]
    (RAW / "vx_list.json").write_text(json.dumps(rows), encoding="utf-8")
    print("清单", len(rows), {k: sum(r["duration_type"] == k for r in rows) for k in {r["duration_type"] for r in rows}})
    jobs = [("https://cdn.cboe.com/" + r["path"], RAW / "vx" / f"VX_{r['expire_date']}.csv")
            for r in rows if r["duration_type"] == "M" and r["expire_date"] < "2027-01-01"]
    jobs += [(f"https://cdn.cboe.com/resources/futures/archive/volume-and-price/CFE_{c}{y:02d}_VX.csv",
              RAW / "vx" / f"OLD_20{y:02d}-{i + 1:02d}.csv") for y in range(4, 14) for i, c in enumerate(CODES)
             if y < 13 or i < 4]  # 2013 年 1～4 月到期的合约，新文件里没有结算价
    jobs += [(f"https://cdn-api.cboe.com/api/global/us_indices/daily_prices/{s}_History.csv", RAW / f"idx_{s}.csv") for s in INDEX]
    jobs += [(f"https://accounts.profunds.com/etfdata/ByFund/{s}-historical_nav.csv", RAW / f"nav_{s}.csv") for s in NAV]
    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(one, jobs))
    print("ok", sum(s == "ok" for _, s in res), "skip", sum(s == "skip" for _, s in res), "missing", [n for n, s in res if s == "missing"])
    for s in YAHOO:
        p = RAW / f"yh_{s.strip('^')}.json"
        if p.exists():
            continue
        b = get(f"https://query1.finance.yahoo.com/v8/finance/chart/{s.replace('^', '%5E')}?period1=0&period2={CUT_TS}&interval=1d&events=div%2Csplits")
        r = json.loads(b)["chart"]["result"][0]
        r.pop("meta", None)  # meta 里有当前行情，不留
        assert max(r["timestamp"]) < CUT_TS
        p.write_text(json.dumps(r), encoding="utf-8")
        print(s, len(r["timestamp"]))
        time.sleep(1)


def third_friday(y, m):
    d = date(y, m, 15)
    return date.fromordinal(d.toordinal() + (4 - d.weekday()) % 7)


def read_vx(p):
    rows = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        x = ln.split(",")
        d = pdate(x[0])
        if d is None or len(x) < 11:
            continue
        v = [float(z) if z.strip() not in ("", "NA") else None for z in x[2:11]]
        rows.append((d, *v))
    c = ["d", "open", "high", "low", "close", "settle", "change", "volume", "efp", "oi"]
    return pl.DataFrame(rows, schema=c, orient="row", schema_overrides={k: pl.Float64 for k in c[1:]}) if rows else None


def ingest():
    fr = []
    for p in sorted((RAW / "vx").glob("*.csv")):
        df = read_vx(p)
        if df is None or df.is_empty():
            continue
        tag = p.stem.split("_")[1]
        df = df.unique("d", keep="last").sort("d")
        if p.stem.startswith("OLD"):  # 旧文件名只有月份；到期日取最后一个交易日，未到期的不会出现在旧文件里
            exp = df["d"].max()
        else:
            exp = date.fromisoformat(tag)
        fr.append(df.with_columns(pl.lit(exp).alias("expiry"), pl.lit(p.stem).alias("src")))
    df = pl.concat(fr)
    # 2007-03-26 之前按 VIX 的 10 倍报价，统一成 1 倍
    k = pl.when((pl.col("d") < date(2007, 3, 26))).then(0.1).otherwise(1.0)
    df = df.with_columns([(pl.col(c) * k).alias(c) for c in ("open", "high", "low", "close", "settle", "change")])
    df = df.with_columns((pl.col("d").cast(pl.Datetime("us")) + pl.duration(hours=21)).dt.replace_time_zone("UTC").alias("ts"))
    df = df.sort("expiry", "d", "settle").unique(["d", "expiry"], keep="last").sort("expiry", "d")
    lake.write("d10_vx_contract", df, ts_col="ts", part="all")
    print(df.shape, df["d"].min(), df["d"].max(), df["expiry"].n_unique())

    out = []
    for s in INDEX:
        for ln in (RAW / f"idx_{s}.csv").read_text(encoding="utf-8").splitlines():
            x = ln.split(",")
            d = pdate(x[0])
            if d is None:
                continue
            v = [float(z) for z in x[1:]]
            o, h, l, c = v if len(v) == 4 else (None, None, None, v[-1])
            out.append((d, f"cboe_{s}", o, h, l, c, None))
    for s in YAHOO:
        r = json.loads((RAW / f"yh_{s.strip('^')}.json").read_text(encoding="utf-8"))
        q = r["indicators"]["quote"][0]
        adj = r["indicators"].get("adjclose", [{}])[0].get("adjclose") or q["close"]
        for i, t in enumerate(r["timestamp"]):
            if q["close"][i] is None:
                continue
            d = datetime.fromtimestamp(t - 5 * 3600, timezone.utc).date()
            out.append((d, f"yh_{s.strip('^')}", q["open"][i], q["high"][i], q["low"][i], q["close"][i], adj[i]))
    for s in NAV:  # adjclose 存“净值涨跌幅”（小数），不受拆并股影响
        for ln in (RAW / f"nav_{s}.csv").read_text(encoding="utf-8").splitlines():
            x = ln.split(",")
            d = pdate(x[0])
            if d and x[3]:
                out.append((d, f"nav_{s}", None, None, None, float(x[3]), float(x[5]) / 100))
    c = ["d", "sym", "open", "high", "low", "close", "adjclose"]
    ix = pl.DataFrame(out, schema=c, orient="row", schema_overrides={k: pl.Float64 for k in c[2:]}, infer_schema_length=None)
    ix = ix.unique(["d", "sym"], keep="last").sort("sym", "d").with_columns(
        (pl.col("d").cast(pl.Datetime("us")) + pl.duration(hours=21)).dt.replace_time_zone("UTC").alias("ts"))
    lake.write("d10_vix_index", ix, ts_col="ts", part="all")
    print(ix.group_by("sym").agg(pl.len(), pl.col("d").min().alias("a"), pl.col("d").max().alias("b")).sort("sym"))


if __name__ == "__main__":
    {"download": download, "ingest": ingest}[sys.argv[1]]()
