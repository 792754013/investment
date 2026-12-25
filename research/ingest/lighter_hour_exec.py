"""Lighter 逐笔 → 每小时可成交价：lighter/hexec/日期.parquet。字段 ts(整点), sym, b10/s10 整点后 10 分钟内主动买/卖均价, bq/sq 对应美元额, last 该小时最后成交价, vol 该小时成交额。
只处理 2025-07-01～2026-04-30。"""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import polars as pl

L = Path.home() / "lab-data/lighter"; O = L / "hexec"; c = pl.col
M = pl.DataFrame([(x["market_id"], x["symbol"], 10.0 ** x["supported_price_decimals"], 10.0 ** x["supported_size_decimals"]) for x in json.load(open(L / "markets.json"))["order_books"] if x["market_type"] == "perp"], schema=["market_id", "sym", "pd", "sd"], orient="row").with_columns(c("market_id").cast(pl.Int16))


def one(d):
    f = O / f"{d}.parquet"
    if f.exists(): return
    x = pl.scan_parquet(L / f"trades/{d}.parquet").filter((c("price") > 0) & (c("ask_account_id") != c("bid_account_id"))).select("timestamp", "market_id", "price", "size", "is_maker_ask").join(M.lazy(), on="market_id").with_columns(ts=pl.from_epoch("timestamp", time_unit="ms").dt.replace_time_zone("UTC"), p=c("price") / c("pd")).with_columns(q=c("p") * c("size") / c("sd"), h=c("ts").dt.truncate("1h"))
    e = (c("ts") - c("h")) < pl.duration(minutes=10); B, S = e & c("is_maker_ask"), e & ~c("is_maker_ask")
    vw = lambda k: c("q").filter(k).sum() / (c("q") / c("p")).filter(k).sum()
    x.sort("timestamp").group_by("h", "sym").agg(b10=vw(B), bq=c("q").filter(B).sum(), s10=vw(S), sq=c("q").filter(S).sum(), last=c("p").last(), vol=c("q").sum()).rename({"h": "ts"}).sort("ts", "sym").collect().write_parquet(f)


if __name__ == "__main__":
    O.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as ex: list(ex.map(one, [date(2025, 7, 1) + timedelta(i) for i in range(304)]))
    print(len(list(O.glob("*.parquet"))))
