"""Binance U 本位永续：全部 USDT 合约（含已下架）的 1 小时 K 线（带主动买入额）和资金费，2020-01～2026-12-20。
来源 data.binance.vision 公开归档，不需要 Key；月度文件 + 2026-12 的逐日文件。按 S3 列表下载，不猜 URL。
写入 bn_swap_1h（ts=K 线开始）、bn_swap_fund，part = 合约。原始 zip 放 data/raw/binance_perp1h/。
用法：binance_perp1h.py download | ingest"""
import asyncio
import re
import sys

import httpx
import polars as pl

from binance_daily import BASE, KCOLS, S3, UA, _get, read_csv, to_ts
from lab import lake
from lab.paths import raw_dir

ROOT = raw_dir() / "binance_perp1h"; END = "2026-12-20"


async def keys(c, pre, delim=False):
    out, mk = [], ""
    while True:
        x = (await _get(c, S3, params={"prefix": pre, "marker": mk, "max-keys": 1000} | ({"delimiter": "/"} if delim else {}))).text
        k = re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", x) if delim else re.findall(r"<Key>([^<]+)</Key>", x); out += k
        if "<IsTruncated>true" not in x: return out
        nm = re.findall(r"<NextMarker>([^<]+)<", x); mk = nm[0] if nm else k[-1]


async def main():
    sem = asyncio.Semaphore(48)
    async with httpx.AsyncClient(timeout=60, headers=UA, limits=httpx.Limits(max_connections=60)) as c:
        sy = [p.split("/")[-2] for p in await keys(c, "data/futures/um/monthly/klines/", True)]; sy = [s for s in sy if s.endswith("USDT")]; print("合约", len(sy), flush=True)
        async def ls(p):
            async with sem: return await keys(c, p)
        L = await asyncio.gather(*[ls(f"data/futures/um/monthly/klines/{s}/1h/") for s in sy], *[ls(f"data/futures/um/monthly/fundingRate/{s}/") for s in sy], *[ls(f"data/futures/um/daily/klines/{s}/1h/{s}-1h-2026-12") for s in sy])
        ks = [k for x in L for k in x if k.endswith(".zip")]; ks = [k for k in ks if not ("/daily/" in k and k[-14:-4] > END)]; print("文件", len(ks), flush=True); n = 0
        async def get(k):
            nonlocal n
            p = ROOT / k.removeprefix("data/futures/um/")
            if not p.exists():
                async with sem: r = await _get(c, BASE.removesuffix("/data") + "/" + k)
                r.raise_for_status(); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(r.content)
            n += 1
            if n % 5000 == 0: print(n, flush=True)
        await asyncio.gather(*[get(k) for k in ks])
    print("完成", n)


def ingest():
    F = ["open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_quote_volume"]; bad = 0
    for s in sorted({p.name for p in (ROOT / "monthly/klines").iterdir()}):
        fs = sorted((ROOT / f"monthly/klines/{s}/1h").glob("*.zip")) + sorted((ROOT / f"daily/klines/{s}/1h").glob("*.zip"))
        k = pl.concat([read_csv(p, KCOLS).select(to_ts("open_time").alias("ts"), *(pl.col(x).cast(pl.Float64) for x in F)) for p in fs]).unique("ts").sort("ts").with_columns(inst_id=pl.lit(s)); lake.write("bn_swap_1h", k, ts_col="ts", part=s)
        fs = sorted((ROOT / f"monthly/fundingRate/{s}").glob("*.zip"))
        if not fs: bad += 1; continue
        f = pl.concat([read_csv(p, ["calc_time", "funding_interval_hours", "last_funding_rate"]).select(to_ts("calc_time").alias("ts"), pl.col("last_funding_rate").cast(pl.Float64).alias("funding_rate")) for p in fs]).unique("ts").sort("ts").with_columns(inst_id=pl.lit(s)); lake.write("bn_swap_fund", f, ts_col="ts", part=s)
    print("无资金费", bad)


def funddec():
    """月度归档没有的 2026-12 资金费，从公开接口批量补（不带合约名，每次 1000 条，间隔 5 秒；被限频就停），part = 合约@2026-12。"""
    import time
    from datetime import UTC, datetime
    s0, b = (int(datetime(2026, 12, d, tzinfo=UTC).timestamp() * 1000) for d in (1, 21)); rows = []; k = 0
    with httpx.Client(timeout=30, headers=UA) as c:
        while s0 < b:
            r = c.get("https://fapi.binance.com/fapi/v1/fundingRate", params={"startTime": s0, "endTime": b - 1, "limit": 1000}); k += 1; r.raise_for_status(); x = r.json(); rows += x; t = max((int(y["fundingTime"]) for y in x), default=b)
            if len(x) < 1000: break
            if t == s0: raise RuntimeError("同一毫秒超过 1000 条")
            s0 = t; time.sleep(5)
    d = pl.DataFrame({"ts": [int(x["fundingTime"]) for x in rows], "inst_id": [x["symbol"] for x in rows], "funding_rate": [float(x["fundingRate"]) for x in rows]}).unique(["ts", "inst_id"]).filter(pl.col("inst_id").str.ends_with("USDT")).with_columns(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC")).sort("inst_id", "ts")
    for (s,), g in d.group_by("inst_id", maintain_order=True): lake.write("bn_swap_fund", g.select("ts", "funding_rate", "inst_id"), ts_col="ts", part=f"{s}@2026-12")
    print("补资金费 请求", k, "合约", d["inst_id"].n_unique(), "行", d.height, d["ts"].min(), d["ts"].max())


if __name__ == "__main__": {"download": lambda: asyncio.run(main()), "ingest": ingest, "funddec": funddec}[sys.argv[1]]()
