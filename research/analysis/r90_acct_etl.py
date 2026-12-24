"""跟随赚钱账户：Lighter 逐笔 → 每小时账户净成交、每小时市场价格。只处理 2026-05 之前（封存段另行征得同意）。
输出 lab-data/short/acct/：f_日期.parquet（m 市场, a 账户, h 小时序号, ds 净买入数量（原始整数单位）, cash 现金流 USD, g 成交额, tk 吃单额）；
p_日期.parquet（m, h, mid 该整点中间价, buy/sell 整点后 1 秒～15 分钟别人吃单的加权价, qb/qs 对应成交额）。
小时序号 h：成交落在 (h-1, h] 的归到整点 h，即整点 h 时已知。价格用原始整数，price×size/1e6 = USD（价格与数量小数位之和恒为 6）。
用法：r90_acct_etl.py 起 止 [进程数]"""
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

L = Path.home() / "lab-data/lighter/trades"; O = Path.home() / "lab-data/short/acct"; H = 3_600_000; c_ = pl.col


def last(t, p, w):
    i = np.searchsorted(t, w, "right") - 1; return np.where(i >= 0, p[np.maximum(i, 0)], np.nan), np.where(i >= 0, w - t[np.maximum(i, 0)], 1e12)


def day(d):
    if (O / f"p_{d}.parquet").exists(): return
    t0 = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000); rd = lambda x: pl.scan_parquet(L / f"{x}.parquet").filter((c_("price") > 0) & (c_("ask_account_id") != c_("bid_account_id")) & (c_("market_id") < 2000))
    x = rd(d).with_columns(q=c_("price") * c_("size") / 1e6, h=(c_("timestamp") + H - 1) // H).collect()
    b = x.select(m="market_id", a="bid_account_id", h="h", ds="size", cash=-c_("q"), g="q", tk=pl.when("is_maker_ask").then("q").otherwise(0.)); s = x.select(m="market_id", a="ask_account_id", h="h", ds=-c_("size"), cash="q", g="q", tk=pl.when("is_maker_ask").then(0.).otherwise("q"))
    pl.concat([b, s]).group_by("m", "a", "h").agg(c_("ds").sum(), c_("cash", "g", "tk").sum()).with_columns(c_("h").cast(pl.Int32), c_("cash", "g", "tk").cast(pl.Float32)).write_parquet(O / f"f_{d}.parquet", compression="zstd")
    pv, nx = d - timedelta(1), d + timedelta(1); z = [x.select("timestamp", "market_id", "price", "q", "is_maker_ask")]
    if (L / f"{pv}.parquet").exists(): z.insert(0, rd(pv).filter(c_("timestamp") >= t0 - H).with_columns(q=c_("price") * c_("size") / 1e6).select(z[0].columns).collect())
    y = pl.concat(z).sort("market_id", "timestamp"); w = t0 + np.arange(24) * H; out = []
    for (m,), k in y.group_by("market_id", maintain_order=True):
        t, p, q, u = (k[c].to_numpy() for c in ("timestamp", "price", "q", "is_maker_ask")); o = {"m": np.full(24, m, "i2"), "h": (w // H).astype("i4")}; e = []
        for nm, f in (("buy", u), ("sell", ~u)):
            tt, pp, qq = t[f], p[f].astype("f8"), q[f]
            if not len(tt): break
            e.append(last(tt, pp, w)); cq, cv = np.r_[0, np.cumsum(qq)], np.r_[0, np.cumsum(qq * pp)]; i, j = np.searchsorted(tt, w + 1000), np.searchsorted(tt, w + 900_000); g = cq[j] - cq[i]; o[nm] = np.where(g > 0, (cv[j] - cv[i]) / np.maximum(g, 1e-9), np.nan); o["q" + nm[0]] = g
        if len(e) < 2: continue
        o["mid"] = np.where(np.maximum(e[0][1], e[1][1]) < H, (e[0][0] + e[1][0]) / 2, np.nan); out.append(pl.DataFrame(o))
    pl.concat(out).write_parquet(O / f"p_{d}.parquet", compression="zstd"); return d


if __name__ == "__main__":
    O.mkdir(parents=True, exist_ok=True); a, b = map(date.fromisoformat, sys.argv[1:3]); assert b < date(2026, 5, 1) or len(sys.argv) > 4, "封存段需用户同意"
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 7) as ex: n = sum(r is not None for r in ex.map(day, [a + timedelta(i) for i in range((b - a).days + 1)]))
    print("完成", n)
