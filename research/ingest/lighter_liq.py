"""Lighter 爆仓、自动减仓标记（AWS 公开数据集）。只取 2026-05-01 之前（之后是封存段）。
2025-07 起本地已有逐笔（lighter/trades），这里只取标记列，写 lighter/liq/日期.parquet：ts, m, is_maker_ask, kind, n（该键下爆仓笔数）, nall（该键下全部笔数）。
2025-01-17～06-30 本地没有逐笔，写 lighter/trades_early/日期.parquet（与 trades 同列，另加 trade_type），并同样写 liq。用法：lighter_liq.py [线程数]"""
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import httpx
import polars as pl
import pyarrow.parquet as pq

from lighter_trades import COLS, URL, Remote

B = Path.home() / "lab-data/lighter"; S, M, E = date(2025, 1, 17), date(2025, 7, 1), date(2026, 4, 30); c_ = pl.col


def one(d):
    f = B / f"liq/{d}.parquet"
    if f.exists(): return 0
    for k in range(4):
        try:
            with httpx.Client(timeout=120) as c:
                r = Remote(c, URL.format(d)); x = pl.from_arrow(pq.ParquetFile(r, pre_buffer=False).read(columns=["timestamp", "market_id", "is_maker_ask", "trade_type"] if d >= M else [*COLS, "trade_type"]))
            break
        except Exception as e:
            if k == 3: print(d, "失败", type(e).__name__, str(e)[:120], flush=True); return 0
    if d < M: x.sort("market_id", "timestamp").write_parquet(B / f"trades_early/{d}.parquet", compression="zstd")
    K = ["timestamp", "market_id", "is_maker_ask"]; q = x.filter(c_("trade_type") != "trade").group_by(*K, "trade_type").len("n"); q = q.join(x.join(q.select(K).unique(), on=K, how="semi").group_by(K).len("nall"), on=K).rename({"timestamp": "ts", "market_id": "m", "trade_type": "kind"}).sort("m", "ts"); t = f.with_suffix(".tmp"); q.write_parquet(t); t.rename(f); return r.got


if __name__ == "__main__":
    for s in ("liq", "trades_early"): (B / s).mkdir(exist_ok=True)
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex: g = sum(ex.map(one, [S + timedelta(i) for i in range((E - S).days + 1)]))
    print("完成", len(list((B / "liq").glob("*.parquet"))), "天，下载 GB", round(g / 1e9, 2))
