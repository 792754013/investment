"""短线：Lighter 每小时的真实成交价。整点后 1 秒起 W 分钟内，别人吃单买 / 卖的成交额加权价（剔除自成交），即分批吃单能拿到的价格。
输出 lthour.parquet：ts, sym, mid（整点前最后一笔买卖中点）, buy{W}, sell{W}, qb{W}, qs{W}。用法：r66_lthour.py [进程数]"""
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone

import numpy as np
import polars as pl

from r64_ltpanel import L, MK, last

WS = (1, 5, 15)
OUT = L.parent / "short/lthour.parquet"


def day(d):
    t0 = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000)
    x = pl.scan_parquet(L / f"trades/{d}.parquet").filter((pl.col("price") > 0) & (pl.col("ask_account_id") != pl.col("bid_account_id"))).collect().sort("market_id", "timestamp")
    w = t0 + np.arange(24) * 3_600_000; out = []
    for (m,), z in x.group_by("market_id", maintain_order=True):
        if m not in MK or z.height < 500: continue
        s, pd, sd = MK[m]
        t = z["timestamp"].to_numpy(); p = z["price"].to_numpy() / 10.0**pd; q = z["size"].to_numpy() * p / 10.0**sd; b = z["is_maker_ask"].to_numpy()
        o = {"ts": w, "sym": [s] * 24}
        side = {}
        for nm, k in (("buy", b), ("sell", ~b)):
            tt, pp, qq = t[k], p[k], q[k]
            if len(tt) < 50: break
            side[nm] = last(tt, pp, w + 1000)
            cq, cv = np.concatenate([[0], np.cumsum(qq)]), np.concatenate([[0], np.cumsum(qq * pp)])
            i = np.searchsorted(tt, w + 1000)
            for W in WS:
                j = np.searchsorted(tt, w + W * 60_000); g = cq[j] - cq[i]
                o[f"{nm}{W}"] = np.where(g > 0, (cv[j] - cv[i]) / np.maximum(g, 1e-9), np.nan); o[f"q{nm[0]}{W}"] = g
        if len(side) < 2: continue
        o["mid"] = np.where(np.maximum(side["buy"][1], side["sell"][1]) < 600_000, (side["buy"][0] + side["sell"][0]) / 2, np.nan)
        out.append(pl.DataFrame(o))
    return pl.concat(out)


if __name__ == "__main__":
    a = date(2025, 7, 1)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as ex:
        r = pl.concat(list(ex.map(day, [a + timedelta(i) for i in range(304)], chunksize=4)))
    r = r.with_columns(ts=pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").cast(pl.Datetime("us", "UTC"))).sort("ts", "sym")
    r.write_parquet(OUT, compression="zstd"); print(r.shape, r["sym"].n_unique())
