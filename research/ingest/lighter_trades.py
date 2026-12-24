"""Lighter 主网逐笔成交（AWS 公开数据集）→ ~/lab-data/lighter/trades/日期.parquet。只按列读取，不下载整个文件。
字段：ts（毫秒）、market_id、price、size、is_maker_ask（True=吃单方买入）、ask/bid_account_id。
用法：lighter_trades.py 2025-07-01 2026-04-30 [线程数]；已有的日期跳过。"""
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import httpx
import polars as pl
import pyarrow.parquet as pq

OUT = Path.home() / "lab-data/lighter/trades"
URL = "https://aws-public-blockchain.s3.us-east-2.amazonaws.com/v1.1/lighter/core/mainnet/trades/date={}/trades.parquet"
COLS = ["timestamp", "market_id", "price", "size", "is_maker_ask", "ask_account_id", "bid_account_id"]


class Remote(io.RawIOBase):
    def __init__(self, c, url):
        self.c, self.u, self.pos, self.got = c, url, 0, 0
        self.n = int(c.head(url).raise_for_status().headers["content-length"])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else self.n + o
        return self.pos

    def read(self, k=-1):
        if k < 0: k = self.n - self.pos
        if k == 0: return b""
        for i in range(5):
            try:
                b = self.c.get(self.u, headers={"Range": f"bytes={self.pos}-{self.pos + k - 1}"}).raise_for_status().content
                break
            except httpx.HTTPError:
                if i == 4: raise
        self.pos += len(b); self.got += len(b)
        return b


def one(d):
    f = OUT / f"{d}.parquet"
    if f.exists(): return
    with httpx.Client(timeout=120) as c:
        r = Remote(c, URL.format(d))
        t = pq.ParquetFile(r, pre_buffer=False).read(columns=COLS)
        df = pl.from_arrow(t)
    df = df.sort("market_id", "timestamp")
    tmp = f.with_suffix(".tmp"); df.write_parquet(tmp, compression="zstd", compression_level=6)
    assert pl.scan_parquet(tmp).select(pl.len()).collect().item() == df.height
    tmp.rename(f)
    print(d, df.height, f"取{r.got / 1e6:.0f}MB 存{f.stat().st_size / 1e6:.0f}MB", flush=True)


def _try(d):
    try:
        one(d)
    except Exception as e:
        print(d, "失败", type(e).__name__, str(e)[:100], flush=True)
        return True


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    a, b = map(date.fromisoformat, sys.argv[1:3])
    ds = [a + timedelta(i) for i in range((b - a).days + 1)]
    with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 6) as ex:
        errs = [d for d, e in zip(ds, ex.map(_try, ds)) if e]
    print("失败", errs)
