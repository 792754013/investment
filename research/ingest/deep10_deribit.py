"""Deribit 期权历史（D57 用）。只取 2026-05-01 之前。

用法：python research/ingest/deep10_deribit.py meta|perp|dvol|trades|bars|bars30|tardis|quotes|write
来源：
  history.deribit.com（逐笔成交，2026-12 实测只保留 2024-11-21 以后）
  www.deribit.com get_tradingview_chart_data（已到期期权的 1 分钟线，2020 起可取，没有买卖方向）
  datasets.tardis.dev（每月 1 日的逐笔成交和最优买卖价，免费、不需要 key）
raw：data/raw/deep10_deribit/；入库数据集 d10_drb_*。
"""

import datetime as dt
import gzip
import json
import math
import sys
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

import polars as pl

from lab import lake
from lab.paths import REPO_ROOT

RAW = REPO_ROOT / "data" / "raw" / "deep10_deribit"
H = "https://history.deribit.com/api/v2/public/"
W = "https://www.deribit.com/api/v2/public/"
CUT = dt.datetime(2026, 5, 1, tzinfo=dt.UTC)
CUT_MS = int(CUT.timestamp() * 1000)
TR0 = dt.date(2024, 11, 22)  # 逐笔成交可取的第一个完整交易日
BAR0 = dt.date(2020, 2, 3)
UA = {"User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip"}


def ms(d, h=0):
    return int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.UTC).timestamp() * 1000) + int(h * 3600000)


def get(url, tries=8):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                b = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    b = gzip.decompress(b)
                return json.loads(b)["result"]
        except urllib.error.HTTPError as e:
            if e.code == 400:
                return None
            time.sleep(min(60, 2 ** i))
        except Exception:
            time.sleep(min(60, 2 ** i))
    raise RuntimeError(url)


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=5) as f:
        json.dump(obj, f, separators=(",", ":"))
    tmp.replace(path)


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def tsc(df, c="ms", out="ts"):
    return df.with_columns(pl.from_epoch(pl.col(c), time_unit="ms").dt.replace_time_zone("UTC").alias(out))


def meta():
    r = get(H + "get_instruments?currency=BTC&kind=option&expired=true&include_old=true")
    r = [{k: x[k] for k in ("instrument_name", "strike", "option_type", "expiration_timestamp", "creation_timestamp", "settlement_period")}
         for x in r if x["expiration_timestamp"] < CUT_MS]
    dump(RAW / "inst.json.gz", r)
    df = tsc(tsc(pl.DataFrame(r), "expiration_timestamp", "expiry"), "creation_timestamp", "created")
    lake.write("d10_drb_inst", df.drop("expiration_timestamp", "creation_timestamp"), ts_col="expiry", part="all")
    out, off = [], 0
    while True:
        x = get(W + f"get_delivery_prices?index_name=btc_usd&count=1000&offset={off}")
        out += [y for y in x["data"] if y["date"] < "2026-05-01"]
        off += len(x["data"])
        if not x["data"] or off >= x["records_total"]:
            break
    dump(RAW / "delivery.json.gz", out)
    d = pl.DataFrame(out).unique("date").with_columns(pl.col("date").str.to_datetime("%Y-%m-%d", time_zone="UTC").alias("ts") + pl.duration(hours=8)).sort("ts")
    lake.write("d10_drb_delivery", d.drop("date"), ts_col="ts", part="all")
    print("inst", len(df), "delivery", len(d), d["ts"].min(), d["ts"].max())


def perp():
    step = 4900 * 60000
    starts = list(range(ms(dt.date(2019, 12, 1)), CUT_MS, step))

    def one(s):
        p = RAW / "perp" / f"{s}.json.gz"
        if not p.exists():
            r = get(W + f"get_tradingview_chart_data?instrument_name=BTC-PERPETUAL&start_timestamp={s}&end_timestamp={min(s + step, CUT_MS) - 60000}&resolution=1")
            dump(p, {"t": r["ticks"], "o": r["open"], "c": r["close"], "v": r["volume"]})
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(one, starts))
    df = pl.concat([pl.DataFrame(load(p), schema_overrides={"o": pl.Float64, "c": pl.Float64, "v": pl.Float64}, strict=False) for p in sorted((RAW / "perp").glob("*.gz"))])
    df = tsc(df.filter(pl.col("t") < CUT_MS).unique("t").sort("t"), "t").select("ts", pl.col("o").alias("open"), pl.col("c").alias("close"), pl.col("v").alias("volume"))
    for y, g in df.group_by(pl.col("ts").dt.year()):
        lake.write("d10_drb_perp_1m", g.sort("ts"), ts_col="ts", part=str(y[0]))
    print("perp", len(df), df["ts"].min(), df["ts"].max())


def dvol():
    s, rows = ms(dt.date(2021, 3, 24)), []
    while s < CUT_MS:
        e = min(s + 900 * 3600000, CUT_MS) - 1
        rows += get(W + f"get_volatility_index_data?currency=BTC&start_timestamp={s}&end_timestamp={e}&resolution=3600")["data"]
        s = e + 1
    dump(RAW / "dvol.json.gz", rows)
    df = tsc(pl.DataFrame(rows, schema=["ms", "open", "high", "low", "close"], orient="row").unique("ms").sort("ms"))
    lake.write("d10_drb_dvol_1h", df.drop("ms"), ts_col="ts", part="all")
    print("dvol", len(df), df["ts"].min(), df["ts"].max())


def days(a, b, wd=range(5)):
    while a < b:
        if a.weekday() in wd:
            yield a
        a += dt.timedelta(1)


def trades():
    """工作日 14:00～22:00 UTC 的全部 BTC 期权成交。"""
    def one(d):
        p = RAW / "trades" / f"{d}.json.gz"
        if p.exists():
            return
        s, e, out = ms(d, 14), ms(d, 22), {}
        while True:
            r = get(H + f"get_last_trades_by_currency_and_time?currency=BTC&kind=option&start_timestamp={s}&end_timestamp={e}&count=10000&sorting=asc")
            t = r["trades"]
            for x in t:
                out[x["trade_id"]] = x
            if not r["has_more"] or not t:
                break
            s = t[-1]["timestamp"]
        dump(p, list(out.values()))
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(one, days(TR0, dt.date(2026, 5, 1))))
    keep = ("trade_id", "timestamp", "instrument_name", "direction", "price", "mark_price", "iv", "index_price", "amount", "block_trade_id", "combo_id", "liquidation")
    by = {}
    for p in sorted((RAW / "trades").glob("*.gz")):
        by.setdefault(p.name[:7], []).extend([{k: x.get(k) for k in keep} for x in load(p)])
        done = [m for m in by if m < p.name[:7]]
        for m in done:
            _wtr(m, by.pop(m))
    for m, r in by.items():
        _wtr(m, r)


def _wtr(m, rows):
    df = pl.DataFrame(rows, infer_schema_length=None, schema_overrides={"price": pl.Float64, "amount": pl.Float64, "iv": pl.Float64, "mark_price": pl.Float64,
                                                                       "index_price": pl.Float64, "block_trade_id": pl.String, "combo_id": pl.String, "liquidation": pl.String}, strict=False)
    df = tsc(df, "timestamp").drop("timestamp").with_columns(pl.col("block_trade_id").is_not_null().alias("block"), pl.col("combo_id").is_not_null().alias("combo")).drop("block_trade_id", "combo_id").sort("ts")
    lake.write("d10_drb_opt_trades", df, ts_col="ts", part=m)
    print("trades", m, len(df), flush=True)


def _perp_px():
    """每日 16:00 的永续价和截至前一日的 30 日实现波动率（只用于决定下载哪些行权价）。"""
    h = lake.scan("d10_drb_perp_1m").filter(pl.col("ts").dt.minute() == 0).select("ts", "open").collect().sort("ts")
    h = h.with_columns(pl.col("open").log().diff().alias("r")).with_columns((pl.col("r").rolling_std(720) * math.sqrt(8760)).alias("rv"))
    h = h.filter(pl.col("ts").dt.hour() == 14)
    return {t.date(): (o, v) for t, o, v in h.select("ts", "open", "rv").iter_rows()}


def _inst():
    by = {}
    for n, k, o, e, c in lake.scan("d10_drb_inst").select("instrument_name", "strike", "option_type", "expiry", "created").collect().iter_rows():
        by.setdefault(e, []).append((n, k, o, c))
    return by


def _bars(name, s, e):
    r = get(W + f"get_tradingview_chart_data?instrument_name={name}&start_timestamp={s}&end_timestamp={e}&resolution=1")
    if not r or r.get("status") != "ok":
        return []
    return [[t, o, h, lo, c, v] for t, o, h, lo, c, v in zip(r["ticks"], r["open"], r["high"], r["low"], r["close"], r["volume"], strict=True) if v > 0]


def jobs_bars():
    px, inst, out = _perp_px(), _inst(), {}
    for d in days(BAR0, TR0):
        ex = dt.datetime(d.year, d.month, d.day, 8, tzinfo=dt.UTC) + dt.timedelta(2)
        if ex not in inst or d not in px:
            continue
        s, rv = px[d]
        w = min(max(2.3 * max(rv or 0.6, 0.4) * math.sqrt(42 / 8760), 0.05), 0.17)
        at = dt.datetime(d.year, d.month, d.day, 16, tzinfo=dt.UTC)
        out[d] = [n for n, k, o, c in inst[ex] if c < at and ((o == "call" and 0.985 * s <= k <= (1 + w) * s) or (o == "put" and (1 - w) * s <= k <= 1.015 * s))]
    return out


def bars():
    J = jobs_bars()
    print("日", len(J), "合约", sum(map(len, J.values())), flush=True)

    def one(d):
        p = RAW / "bars" / f"{d}.json.gz"
        if not p.exists():
            dump(p, {n: _bars(n, ms(d, 14), ms(d, 20) - 60000) for n in J[d]})
    with ThreadPoolExecutor(4) as ex:
        for i, _ in enumerate(ex.map(one, sorted(J, reverse=True))):
            if i % 50 == 0:
                print(i, dt.datetime.now(), flush=True)


def jobs_30():
    px, inst, out = _perp_px(), _inst(), {}
    for d in days(BAR0, dt.date(2026, 4, 1), wd=(4,)):
        at = dt.datetime(d.year, d.month, d.day, 16, tzinfo=dt.UTC)
        cand = [e for e, l in inst.items() if e <= CUT and 20 <= (e - at).total_seconds() / 86400 <= 45 and any(c < at for *_, c in l)]
        if not cand or d not in px:
            continue
        ex = min(cand, key=lambda e: abs((e - at).total_seconds() / 86400 - 30))
        ks = sorted({k for _, k, _, c in inst[ex] if c < at}, key=lambda k: abs(k - px[d][0]))[:4]
        out[d] = [n for n, k, o, c in inst[ex] if c < at and k in ks]
    return out


def bars30():
    """每周五、到期日最接近 30 天、最靠近现价的 4 个行权价，14:00～24:00 的 1 分钟线。"""
    J = {d: v for d, v in jobs_30().items() if d < TR0}
    print("周", len(J), "合约", sum(map(len, J.values())), flush=True)

    def one(d):
        p = RAW / "bars30" / f"{d}.json.gz"
        if not p.exists():
            dump(p, {n: _bars(n, ms(d, 14), ms(d, 24) - 60000) for n in J[d]})
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(one, sorted(J)))


def write():
    for kind in ("bars", "bars30"):
        by = {}
        for p in sorted((RAW / kind).glob("*.gz")):
            by.setdefault(p.name[:4], []).extend([(n, *r) for n, l in load(p).items() for r in l])
        for y, rows in by.items():
            df = tsc(pl.DataFrame(rows, schema={"instrument_name": pl.String, "ms": pl.Int64, "open": pl.Float64, "high": pl.Float64, "low": pl.Float64, "close": pl.Float64, "volume": pl.Float64}, orient="row", strict=False)).drop("ms")
            lake.write(f"d10_drb_opt_{kind}_1m", df.sort("ts", "instrument_name"), ts_col="ts", part=y)
            print(kind, y, len(df))


def first_days():
    d = dt.date(2020, 3, 1)
    while d < dt.date(2026, 5, 1):
        yield d
        d = (d.replace(day=28) + dt.timedelta(5)).replace(day=1)


def tardis():
    """每月 1 日全部期权逐笔成交（side 是吃单方向）。"""
    def one(d):
        p = RAW / "tardis_trades" / f"{d}.csv.gz"
        if p.exists():
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(f"https://datasets.tardis.dev/v1/deribit/trades/{d:%Y/%m/%d}/OPTIONS.csv.gz", headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r:
            p.write_bytes(r.read())
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(one, first_days()))
    L = []
    for p in sorted((RAW / "tardis_trades").glob("*.gz")):
        df = pl.read_csv(p, schema_overrides={"id": pl.String, "price": pl.Float64, "amount": pl.Float64}).filter(pl.col("symbol").str.starts_with("BTC-"))
        L.append(df.with_columns(pl.from_epoch("timestamp", time_unit="us").dt.replace_time_zone("UTC").alias("ts")).select("ts", pl.col("symbol").alias("instrument_name"), pl.col("side").alias("direction"), "price", "amount"))
    df = pl.concat(L).sort("ts")
    lake.write("d10_tardis_drb_trades", df, ts_col="ts", part="all")
    print("tardis", len(df), df["ts"].min(), df["ts"].max())


def quotes():
    """每季度第一个月 1 日 16:00 前后的真实最优买卖价：边下边解压，只留 15:58～18:00 里需要的合约。"""
    ds = [d for d in first_days() if d.month in (1, 4, 7, 10)]

    def one(d):
        p = RAW / "tardis_quotes" / f"{d}.csv.gz"
        if p.exists():
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        want = {e: (dt.datetime(d.year, d.month, d.day, 8, tzinfo=dt.UTC) + dt.timedelta(e)) for e in (2,)}
        tags = tuple(f"BTC-{x.day}{x:%b}{x:%y}-".upper() for x in want.values())
        a, b = ms(d, 15.95) * 1000, ms(d, 18) * 1000
        z, tail, out, head = zlib.decompressobj(31), b"", [], None
        with urllib.request.urlopen(urllib.request.Request(f"https://datasets.tardis.dev/v1/deribit/quotes/{d:%Y/%m/%d}/OPTIONS.csv.gz", headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r:
            stop = False
            while not stop:
                c = r.read(1 << 20)
                if not c:
                    break
                buf = tail + z.decompress(c)
                while z.eof and z.unused_data:
                    u = z.unused_data
                    z = zlib.decompressobj(31)
                    buf += z.decompress(u)
                lines = buf.split(b"\n")
                tail = lines.pop()
                if head is None:
                    head = lines.pop(0)
                if not lines:
                    continue
                last = lines[-1].split(b",", 3)
                if int(last[2]) < a:
                    continue
                for ln in lines:
                    f = ln.split(b",", 4)
                    t = int(f[2])
                    if t > b:
                        stop = True
                        break
                    if t >= a and f[1].decode().startswith(tags):
                        out.append(ln)
        with gzip.open(p, "wb") as f:
            f.write(b"\n".join([head, *out]))
        print("quotes", d, len(out), flush=True)
    for d in ds:
        for i in range(8):
            try:
                one(d)
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                print(d, repr(e), flush=True)
                time.sleep(30 * (i + 1))
        time.sleep(5)
    L = []
    for p in sorted((RAW / "tardis_quotes").glob("*.gz")):
        df = pl.read_csv(p, infer_schema_length=0)
        if len(df):
            L.append(df.select(pl.from_epoch(pl.col("timestamp").cast(pl.Int64), time_unit="us").dt.replace_time_zone("UTC").alias("ts"), pl.col("symbol").alias("instrument_name"),
                               *[pl.col(c).cast(pl.Float64, strict=False) for c in ("bid_price", "bid_amount", "ask_price", "ask_amount")]))
    df = pl.concat(L).sort("ts")
    lake.write("d10_tardis_drb_quotes", df, ts_col="ts", part="all")
    print("quotes", len(df))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        globals()[a]()
