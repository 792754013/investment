"""跟随赚钱账户：短线账户的吃单，晚 δ 秒跟进、持有 h 后平仓，还剩多少。
每 14 天只用过去 30 天数据选人：活跃 ≥ 60% 的天、累计成交 ≥ 50 万美元、日换手 ≥ 3 倍、吃单占比 ≥ 50%；按日盈亏 t 值取前 50、前 51～200、中间 200、最差 200。
事件：同账户同市场同方向，10 秒内合并。进场价 = 信号后 δ 秒起别人同向吃单的第一笔价，出场 = 再过 h 后反向吃单第一笔价；等待超过 60 秒算没成交。零手续费，价差已含在内。
用法：r92_acct_event.py sel | run | sum"""
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import numpy as np
import polars as pl

from lab import trials
from r90_acct_etl import L
from r91_acct_persist import D0, MIN, O, c_, feats

DL = (1, 10, 60); HD = (60, 300, 1800, 7200, 28800); END = date(2026, 4, 30)


def sel():
    Z = dict(np.load(O / "daily.npz")); out = []
    for D in range(30, Z["pnl"].shape[1], 14):
        f = feats(Z, D, 30); k = np.flatnonzero((f["act"] >= 18) & (f["cum"] >= MIN) & (f["turn"] >= 3) & (f["tk"] >= .5) & (f["ex"] >= 300)); o = k[np.argsort(-f["t"][k])]; n = len(o); mid = n // 2 - 100
        for g, ix in (("前50", o[:50]), ("51~200", o[50:200]), ("中间200", o[max(mid, 0):mid + 200]), ("最差200", o[-200:])): out.append(pl.DataFrame({"D": D, "a": Z["ids"][ix], "g": g, "t": f["t"][ix], "pnl": f["pnl"][ix], "turn": f["turn"][ix]}))
        print(D0 + timedelta(D), "合格", n, "前50 t 中位", round(float(np.median(f["t"][o[:50]])), 2))
    pl.concat(out).write_parquet(O / "sel.parquet")


def first(t, p, w, wait=60_000):
    i = np.searchsorted(t, w); j = np.minimum(i, len(t) - 1); return np.where((i < len(t)) & (t[j] - w <= wait), p[j], np.nan)


def day(d):
    n = (d - D0).days
    if n < 30: return
    S = pl.read_parquet(O / "sel.parquet").filter(c_("D") == (n - 30) // 14 * 14 + 30).select("a", "g"); rd = lambda x: pl.scan_parquet(L / f"{x}.parquet").filter((c_("price") > 0) & (c_("ask_account_id") != c_("bid_account_id")) & (c_("market_id") < 2000)); x = rd(d).with_columns(a=pl.when("is_maker_ask").then("bid_account_id").otherwise("ask_account_id"), q=c_("price") * c_("size") / 1e6)
    e = x.join(S.lazy(), on="a").select("timestamp", "market_id", "price", "is_maker_ask", "a", "g", "q").collect().sort("a", "market_id", "is_maker_ask", "timestamp")
    e = e.with_columns(nw=(c_("timestamp").diff() > 10_000).fill_null(True).cast(pl.Int64) | (pl.struct("a", "market_id", "is_maker_ask") != pl.struct("a", "market_id", "is_maker_ask").shift()).fill_null(True).cast(pl.Int64)).with_columns(k=c_("nw").cum_sum()).group_by("k").agg(c_("timestamp").first(), c_("market_id").first(), c_("is_maker_ask").first(), c_("a").first(), c_("g").first(), px=(c_("price") * c_("q")).sum() / c_("q").sum(), q=c_("q").sum())
    ms = e["market_id"].unique().to_list(); y = [rd(d).filter(c_("market_id").is_in(ms)).select("timestamp", "market_id", "price", "is_maker_ask").collect()]; nx = d + timedelta(1)
    if nx <= END: t1 = (nx - date(1970, 1, 1)).days * 86_400_000; y.append(rd(nx).filter(c_("market_id").is_in(ms) & (c_("timestamp") < t1 + 29_000_000)).select(y[0].columns).collect())
    y = dict(((m[0], b[0] if False else m[1]), (z["timestamp"].to_numpy(), z["price"].to_numpy().astype("f8"))) for m, z in pl.concat(y).sort("timestamp").group_by("market_id", "is_maker_ask", maintain_order=True) for b in [m]); out = []
    for (m, b), z in e.group_by("market_id", "is_maker_ask"):
        if (m, True) not in y or (m, False) not in y: continue
        A, B = y[m, b], y[m, not b]; t = z["timestamp"].to_numpy(); sg = 1 if b else -1; o = {}
        own = z["px"].to_numpy()
        for h in HD: o[f"own_{h}"] = (first(*B, t + h * 1000) / own - 1) * sg * 1e4
        for dl in DL:
            en = first(*A, t + dl * 1000)
            for h in HD: o[f"d{dl}_{h}"] = (first(*B, t + (dl + h) * 1000) / en - 1) * sg * 1e4
        out.append(z.select("a", "g", "q", "market_id", ts="timestamp").with_columns(side=pl.lit(sg), **{k: pl.Series(v).cast(pl.Float32) for k, v in o.items()}))
    pl.concat(out).write_parquet(O / f"e_{d}.parquet", compression="zstd")


def summ():
    e = pl.scan_parquet(O / "e_*.parquet").with_columns(d=c_("ts") // 86_400_000).with_columns(y=pl.when(c_("d") < (date(2026, 1, 1) - date(1970, 1, 1)).days).then(pl.lit("2025")).otherwise(pl.lit("2026"))); K = [f"{a}_{h}" for a in ("own", *[f"d{x}" for x in DL]) for h in HD]
    e = e.with_columns([pl.when(c_(k).is_finite()).then(c_(k).clip(-1000, 1000)).alias(k) for k in K])
    ad = e.group_by("y", "g", "d", "a").agg([c_(k).mean() for k in K] + [pl.len().alias("n")]).group_by("y", "g", "d").agg([c_(k).mean() for k in K] + [c_("n").sum()]).collect(); ev = e.group_by("y", "g", "d").agg([c_(k).mean() for k in K]).collect(); R = {}
    for nm, z in (("账户等权", ad), ("事件等权", ev)):
        print(nm, "每笔净收益 bp（按日 t 值）；列 = 持有", HD, "秒")
        for g in ("前50", "51~200", "中间200", "最差200"):
            for y in ("2025", "2026"):
                w = z.filter((c_("g") == g) & (c_("y") == y)); r = {}
                for a in ("own", *[f"d{x}" for x in DL]): r[a] = [(round(float(w[f"{a}_{h}"].mean()), 1), round(float(w[f"{a}_{h}"].mean() / w[f"{a}_{h}"].std() * w.height**.5), 1)) for h in HD]
                R[f"{nm}_{g}_{y}"] = r; print(f"  {g} {y}", "日均笔数", int(w["n"].mean()) if "n" in w.columns else "", " ".join(f"{k}:{v}" for k, v in r.items()))
    trials.record("lt_follow", variant="event", sample="in_sample", params={"delay": DL, "hold": HD}, metrics=R, note="跟随短线账户吃单；一行汇总 4 组 × 15 种")


if __name__ == "__main__":
    k = sys.argv[1]
    if k == "sel": sel()
    elif k == "sum": summ()
    else:
        with ProcessPoolExecutor(7) as ex: list(ex.map(day, [D0 + timedelta(i) for i in range((END - D0).days + 1)]))
