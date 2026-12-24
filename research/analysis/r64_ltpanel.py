"""短线：Lighter 全市场逐笔 → 每天一个 10 秒面板，以及账户成交后盈亏（markout）。
面板 ltp/日期.npz：arr[市场, 8640, K]，K 见 COL；决策时刻 w = 该 10 秒格的结束。只用 w 之前的成交算特征，成交价从 w+1 秒起找。
账户 ltacc/日期.parquet：按 市场×账户×角色 汇总名义额和 1/10/60/300 秒后的盈亏（USD，按中间价估值）。
用法：r64_ltpanel.py 2025-07-01 2025-12-31 [进程数]"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

L = Path.home() / "lab-data/lighter"
P, A = Path.home() / "lab-data/short/ltp", Path.home() / "lab-data/short/ltacc"
COL = ["mid", "la", "lb", "age", "flow", "vol", "fb", "fs", "fbq", "fsq", "hi", "lo"]
G = 10_000
MK = {x["market_id"]: (x["symbol"], x["supported_price_decimals"], x["supported_size_decimals"]) for x in json.load(open(L / "markets.json"))["order_books"] if x["market_type"] == "perp"}
IDS = sorted(MK)
HZ = (1, 10, 60, 300)


def last(t, p, w):
    i = np.searchsorted(t, w) - 1
    return np.where(i >= 0, p[np.maximum(i, 0)], np.nan), np.where(i >= 0, w - t[np.maximum(i, 0)], 1e12)


def first(t, p, q, w, need=2000.0, wait=10_000):
    """w 起同方向吃单累计到 need 美元的加权价；wait 毫秒内凑不满记 NaN。"""
    if len(t) == 0: return np.full(len(w), np.nan), np.zeros(len(w))
    cq = np.concatenate([[0], np.cumsum(q)]); cv = np.concatenate([[0], np.cumsum(q * p)])
    i = np.searchsorted(t, w); j = np.minimum(np.searchsorted(cq, cq[i] + need), len(t)); k = np.minimum(np.searchsorted(t, w + wait), len(t))
    ok = (cq[j] - cq[i] >= need) & (j <= k); jj = np.maximum(j, 1)
    v = cv[jj] - cv[i] - (cq[jj] - cq[i] - need) * p[jj - 1]
    return np.where(ok, v / need, np.nan), cq[k] - cq[i]


def day(d):
    f = P / f"{d}.npz"
    if f.exists(): return
    t0 = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000)
    x = pl.read_parquet(L / f"trades/{d}.parquet").filter(pl.col("price") > 0).sort("market_id", "timestamp")
    w = t0 + (np.arange(8640) + 1) * G
    arr = np.full((len(IDS), 8640, len(COL)), np.nan, "f8"); acc = []
    for (m,), z in x.group_by("market_id", maintain_order=True):
        if m not in MK or z.height < 2000: continue
        _, pd, sd = MK[m]
        t = z["timestamp"].to_numpy(); p = z["price"].to_numpy() / 10.0**pd; q = z["size"].to_numpy() * p / 10.0**sd; b = z["is_maker_ask"].to_numpy()
        tb, pb, qb, ts, ps, qs = t[b], p[b], q[b], t[~b], p[~b], q[~b]
        if min(len(tb), len(ts)) < 500: continue
        la, ab = last(tb, pb, w); lb, as_ = last(ts, ps, w)
        c = np.concatenate([[0], np.cumsum(q)]); s = np.concatenate([[0], np.cumsum(q * np.where(b, 1, -1))])
        i1, i0 = np.searchsorted(t, w), np.searchsorted(t, w - G)
        fb, fbq = first(tb, pb, qb, w + 1000); fs, fsq = first(ts, ps, qs, w + 1000)
        g = np.clip((t - t0) // G, 0, 8639); hi = np.full(8640, np.nan); lo = hi.copy()
        np.fmax.at(hi, g, p); np.fmin.at(lo, g, p)
        arr[IDS.index(m)] = np.stack([(la + lb) / 2, la, lb, np.maximum(ab, as_), s[i1] - s[i0], c[i1] - c[i0], fb, fs, fbq, fsq, hi, lo], 1)
        o = {}
        for h in HZ:
            a1, g1 = last(tb, pb, t + h * 1000); b1, g2 = last(ts, ps, t + h * 1000)
            fm = np.where((t + h * 1000 < t0 + 86_400_000) & (np.maximum(g1, g2) < 120_000), (a1 + b1) / 2, np.nan)
            o[f"pnl{h}"] = np.nan_to_num((fm / p - 1) * np.where(b, 1, -1) * q)
        r = z.select("ask_account_id", "bid_account_id").with_columns(b=b, q=q, **o)
        tk = r.select(a=pl.when("b").then("bid_account_id").otherwise("ask_account_id"), q="q", **{k: pl.col(k) for k in o}, role=pl.lit(1, pl.Int8))
        mk = r.select(a=pl.when("b").then("ask_account_id").otherwise("bid_account_id"), q="q", **{k: -pl.col(k) for k in o}, role=pl.lit(0, pl.Int8))
        acc.append(pl.concat([tk, mk]).group_by("a", "role").agg(pl.len().alias("n"), pl.col("q", *o).sum()).with_columns(m=pl.lit(m, pl.Int16)))
    pl.concat(acc).write_parquet(A / f"{d}.parquet", compression="zstd")
    tmp = P / f"{d}.tmp.npz"; np.savez_compressed(tmp, arr=arr.astype("f4") if False else arr); tmp.replace(f)
    return f"{d} 市场{int(np.isfinite(arr[:, -1, 0]).sum())}"


if __name__ == "__main__":
    P.mkdir(parents=True, exist_ok=True); A.mkdir(parents=True, exist_ok=True)
    a, b = map(date.fromisoformat, sys.argv[1:3])
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 6) as ex:
        for r in ex.map(day, [a + timedelta(i) for i in range((b - a).days + 1)]):
            if r: print(r, flush=True)
