"""Lighter 逐笔实付手续费（AWS 公开数据集）→ lighter/fees/日期.parquet，按 市场 × 账户 汇总。只取 2025-07-01～2026-04-30。
原始费率字段 1 = 0.01 bp（1e-6）。字段：m, a, mq 挂单额, tq 吃单额, mf 挂单费, tf 吃单费（不含强平罚金）, lf 强平罚金（强平成交的 taker_fee，约 1%）, fi 接入方费用；金额单位美元。
过滤与 r90 一致：价格 > 0、非自成交、市场 < 2000。用法：lighter_fees.py [线程数]"""
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import httpx
import polars as pl
import pyarrow.parquet as pq

from lighter_trades import URL, Remote

O = Path.home() / "lab-data/lighter/fees"; S, E = date(2025, 7, 1), date(2026, 4, 30); c_ = pl.col
C = ["market_id", "price", "size", "is_maker_ask", "ask_account_id", "bid_account_id", "trade_type", "maker_fee", "taker_fee", "integrator_maker_fee", "integrator_taker_fee"]


def one(d):
    f = O / f"{d}.parquet"
    if f.exists(): return 0
    for k in range(4):
        try:
            with httpx.Client(timeout=120) as c: r = Remote(c, URL.format(d)); x = pl.from_arrow(pq.ParquetFile(r, pre_buffer=False).read(columns=C))
            break
        except Exception as e:
            if k == 3: print(d, "失败", type(e).__name__, str(e)[:120], flush=True); return 0
    x = x.filter((c_("price") > 0) & (c_("ask_account_id") != c_("bid_account_id")) & (c_("market_id") < 2000)).select(m=c_("market_id").cast(pl.Int32), q=c_("price") * c_("size") / 1e6, mk=pl.when("is_maker_ask").then("ask_account_id").otherwise("bid_account_id"), tk=pl.when("is_maker_ask").then("bid_account_id").otherwise("ask_account_id"), lq=c_("trade_type") == "liquidation", **{k: c_(k).fill_null(0) for k in C[7:]})
    e = lambda k: c_("q") * c_(k) * 1e-6; z = pl.lit(0.); a = x.select("m", a="mk", mq="q", tq=z, mf=e("maker_fee"), tf=z, lf=z, fi=e("integrator_maker_fee")); b = x.select("m", a="tk", mq=z, tq="q", mf=z, tf=pl.when("lq").then(0.).otherwise(e("taker_fee")), lf=pl.when("lq").then(e("taker_fee")).otherwise(0.), fi=e("integrator_taker_fee"))
    t = f.with_suffix(".tmp"); pl.concat([a, b]).group_by("m", "a").agg(pl.all().sum()).write_parquet(t, compression="zstd"); t.rename(f); return r.got


if __name__ == "__main__":
    O.mkdir(exist_ok=True)
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 12) as ex: g = sum(ex.map(one, [S + timedelta(i) for i in range((E - S).days + 1)]))
    print("完成", len(list(O.glob("*.parquet"))), "天，下载 GB", round(g / 1e9, 2))
