"""短线：Binance 秒级信号 + Lighter 成交 → 每月一个 1 秒网格 parquet。
fb{d}/fs{d}：决策时刻（该秒结束）后 d 毫秒起，Lighter 上第一笔吃单买 / 卖的成交价，即别人真实付出的价格。等待超过 10 秒记空。
用法：r54_sec.py BTC 2025-07 2026-04 [sealed]"""
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from lab import lake

L = Path.home() / "lab-data/lighter"
O = Path.home() / "lab-data/short"
c_ = pl.col
MK = {x["symbol"]: (x["market_id"], x["supported_price_decimals"], x["supported_size_decimals"]) for x in json.load(open(L / "markets.json"))["order_books"] if x["market_type"] == "perp"}
DELAYS = (500, 1000, 3000)


def ltr(coin, a, b):
    m, pd, sd = MK[coin]
    fs = [f for f in sorted((L / "trades").glob("*.parquet")) if a.strftime("%Y-%m-%d") <= f.stem < b.strftime("%Y-%m-%d")]
    d = pl.concat([pl.scan_parquet(f).filter((c_("market_id") == m) & (c_("price") > 0)).select("timestamp", "is_maker_ask", px=c_("price") / 10**pd, q=c_("size") * c_("price") / 10 ** (pd + sd)) for f in fs]).collect()
    return d.sort("timestamp")


def month(coin, y, m, sealed=False):
    a, b = datetime(y, m, 1, tzinfo=UTC), datetime(y + m // 12, m % 12 + 1, 1, tzinfo=UTC)
    d = ltr(coin, a, b)
    t0 = int(a.timestamp()); n = int(b.timestamp()) - t0
    grid = pl.DataFrame({"s": np.arange(t0, t0 + n)})
    z = d.group_by(s=c_("timestamp") // 1000).agg(px=c_("px").last(), hi=c_("px").max(), lo=c_("px").min(), v=c_("q").sum(), bq=c_("q").filter(c_("is_maker_ask")).sum(), nt=pl.len().cast(pl.Int64), mx=c_("q").max()) if coin not in ("BTC", "ETH") else lake.scan("bn_swap_1s", **(dict(reason="OPP-008 短线最终验证") if sealed else {})).filter((c_("inst_id") == f"{coin}-USDT-SWAP") & (c_("ts") >= a) & (c_("ts") < b)).select(
        s=c_("ts").dt.epoch("s"), px="close", hi="high", lo="low", v="vol_quote", bq="buy_quote", nt="n_trades", mx="max_trade_quote").collect()
    g = grid.join(z, on="s", how="left").sort("s").with_columns(c_("px").forward_fill().backward_fill(), c_("v", "bq", "nt", "mx").fill_null(0))
    g = g.with_columns(c_("hi").fill_null(c_("px")), c_("lo").fill_null(c_("px")))
    e = d.group_by(s=c_("timestamp") // 1000).agg(lpx=c_("px").last(), lv=c_("q").sum(), lbq=c_("q").filter(c_("is_maker_ask")).sum(),
                                                 lb=c_("px").filter(c_("is_maker_ask")).last(), la=c_("px").filter(~c_("is_maker_ask")).last())
    g = g.join(e, on="s", how="left").sort("s").with_columns(c_("lpx", "lb", "la").forward_fill(), c_("lv", "lbq").fill_null(0))
    for side, nm in ((True, "fb"), (False, "fs")):
        q = d.filter(c_("is_maker_ask") == side)
        tt, pp = q["timestamp"].to_numpy(), q["px"].to_numpy()
        for dl in DELAYS:
            w = (g["s"].to_numpy() + 1) * 1000 + dl
            i = np.searchsorted(tt, w); j = np.minimum(i, len(tt) - 1)
            x = np.where((i < len(tt)) & (tt[j] - w <= 10000), pp[j], np.nan)
            g = g.with_columns(pl.Series(f"{nm}{dl}", x))
    g.with_columns(c_(pl.Float64).cast(pl.Float32) if False else pl.all()).write_parquet(O / f"sec_{coin}_{y}-{m:02d}.parquet", compression="zstd")
    print(coin, y, m, g.height, "Lighter笔数", d.height, "缺成交价", round(g["fb1000"].is_nan().mean(), 4), flush=True)


if __name__ == "__main__":
    c, a, b = sys.argv[1:4]
    y, m = map(int, a.split("-"))
    while f"{y}-{m:02d}" <= b:
        month(c, y, m, len(sys.argv) > 4)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
