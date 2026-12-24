"""爆仓后反弹的快速否证（规则见 docs/research/LIQ-plan.md，看结果前已提交）。
vol：每天每市场成交额；run：逐日找信号、算反着做/顺着做净收益，并给出无爆仓时刻的对照候选；sum：汇总判定。"""
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

B = Path.home() / "lab-data/lighter"; O = Path.home() / "lab-data/short/liq"; S, END = date(2025, 1, 18), date(2026, 4, 30); KS = (.1, .3, 1.); HD = (60, 300, 1800, 7200, 28800); SLIP = 1.; c_ = pl.col; E0 = date(1970, 1, 1)
src = lambda d: B / ("trades" if d >= date(2025, 7, 1) else "trades_early") / f"{d}.parquet"
rd = lambda d: pl.scan_parquet(src(d)).filter((c_("price") > 0) & (c_("market_id") < 2000) & (c_("ask_account_id") != c_("bid_account_id"))).select(ts="timestamp", m="market_id", px="price", u="is_maker_ask", q=c_("price") * c_("size") / 1e6)


def vol(d): return rd(d).group_by("m").agg(c_("q").sum()).collect().with_columns(d=pl.lit(d))


def first(t, p, w, wait=60_000):
    i = np.searchsorted(t, w); j = np.minimum(i, len(t) - 1); return np.where((i < len(t)) & (t[j] - w <= wait), p[j], np.nan)


def rets(P, t, sg):
    """sg=+1 买入再卖出。P[True]=别人买的价，P[False]=别人卖的价。"""
    A, C = P[sg > 0], P[sg < 0]; en = first(*A[:2], t + 1000); return {h: (first(*C[:2], t + 1000 + h * 1000) / en - 1) * sg * 1e4 - 2 * SLIP for h in HD}


def day(d):
    f = O / f"ev_{d}.parquet"
    if f.exists(): return
    V = pl.read_parquet(O / "vol.parquet").filter((c_("d") == d - timedelta(1)) & (c_("q") >= 5e5)); V = dict(zip(V["m"], V["q"])); L = pl.read_parquet(B / f"liq/{d}.parquet").filter(c_("m") < 2000).rename({"is_maker_ask": "u"}); K = ["ts", "m", "u"]
    y = rd(d).filter(c_("m").is_in(list(V))).collect(); nx = d + timedelta(1); t0 = (d - E0).days * 86_400_000
    # 自动减仓不是盘口成交：同键全部剔除
    dl = L.filter(c_("kind") == "deleverage").select(K); y = y.join(dl, on=K, how="anti"); lq = y.join(L.filter(c_("kind") == "liquidation"), on=K).with_columns(q=c_("q") * c_("n") / c_("nall")).group_by(K).agg(c_("q").sum()).sort("ts")
    if nx <= END: y = pl.concat([y, rd(nx).filter(c_("m").is_in(list(V)) & (c_("ts") < t0 + 86_400_000 + 29_000_000)).collect().join(pl.read_parquet(B / f"liq/{nx}.parquet").filter(c_("kind") == "deleverage").rename({"is_maker_ask": "u"}).select(K), on=K, how="anti")])
    out = []
    for (m,), z in y.sort("ts").partition_by("m", as_dict=True).items():
        P = {}
        for u in (True, False): w = z.filter(c_("u") == u); P[u] = (w["ts"].to_numpy(), w["px"].to_numpy().astype("f8"), np.r_[0, np.cumsum(w["q"].to_numpy())])
        if min(len(P[True][0]), len(P[False][0])) < 50: continue
        def mid(w):
            r = 0
            for u in (True, False): t, p, _ = P[u]; i = np.searchsorted(t, w, "right") - 1; r = r + np.where(i >= 0, p[np.maximum(i, 0)], np.nan)
            return r / 2
        def add(t, u, k):
            # u=True：爆的是空头（系统买入），反着做 = 卖出
            sg = -1 if u else 1; A = P[sg > 0]; i, j = np.searchsorted(A[0], t + 1000), np.searchsorted(A[0], t + 61_000); a, b = rets(P, t, sg), rets(P, t, -sg)
            out.append(pl.DataFrame({"ts": t, "m": np.full(len(t), m, "i4"), "u": np.full(len(t), u), "k": np.full(len(t), k), "mv": (mid(t) / mid(t - 60_000) - 1) * 1e4 * (1 if u else -1), "cap": A[2][j] - A[2][i], **{f"r{h}": a[h] for h in HD}, **{f"f{h}": b[h] for h in HD}}))
        for u in (True, False):
            g = lq.filter((c_("m") == m) & (c_("u") == u)); t, q = g["ts"].to_numpy(), g["q"].to_numpy()
            if len(t):
                cs = np.r_[0, np.cumsum(q)]; s = cs[1:] - cs[np.searchsorted(t, t - 60_000)]
                for k in KS:
                    ok = t[s >= max(k * V[m] / 1440, 1000)]; e, last = [], -1e18
                    for x in ok:
                        if x - last >= 3_600_000: e.append(x); last = x
                    if e: add(np.array(e, "i8"), u, k)
            # 对照候选：整分钟、前 10 分钟两个方向都没有爆仓，且同向走了 ≥ 10 bp
            w = t0 + np.arange(1, 1440) * 60_000; a = lq.filter(c_("m") == m)["ts"].to_numpy(); w = w[np.searchsorted(a, w, "right") == np.searchsorted(a, w - 600_000)]; v = (mid(w) / mid(w - 60_000) - 1) * 1e4 * (1 if u else -1); w = w[np.nan_to_num(v) >= 10]
            if len(w): add(w, u, 0.)
    if out: pl.concat(out).with_columns(d=pl.lit(d)).write_parquet(f, compression="zstd")


if __name__ == "__main__":
    O.mkdir(exist_ok=True); D = [S - timedelta(1) + timedelta(i) for i in range((END - S).days + 2)]
    with ProcessPoolExecutor(8) as ex:
        if sys.argv[1] == "vol": pl.concat(ex.map(vol, D)).write_parquet(O / "vol.parquet")
        else: list(ex.map(day, D[1:]))
