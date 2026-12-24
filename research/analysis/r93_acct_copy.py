"""跟随赚钱账户：对全部账户计算"跟他能赚多少、反着做能赚多少"（按我们真实能拿到的进出价），再按过去的跟单成绩选人，看以后。
c = 跟单，r = 反着做；延迟 1、10 秒；持有 5 分钟、30 分钟、2 小时。用法：r93_acct_copy.py run | sum"""
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import numpy as np
import polars as pl

from lab import trials
from r90_acct_etl import L
from r91_acct_persist import D0, O, c_
from r92_acct_event import END, first

DL, HD = (1, 10), (300, 1800, 7200); K = [f"{s}{d}_{h}" for s in "cr" for d in DL for h in HD]


def day(d):
    rd = lambda x: pl.scan_parquet(L / f"{x}.parquet").filter((c_("price") > 0) & (c_("ask_account_id") != c_("bid_account_id")) & (c_("market_id") < 2000)); x = rd(d).with_columns(a=pl.when("is_maker_ask").then("bid_account_id").otherwise("ask_account_id"), q=c_("price") * c_("size") / 1e6).select("timestamp", "market_id", "price", "is_maker_ask", "a", "q").collect()
    e = x.sort("a", "market_id", "is_maker_ask", "timestamp").with_columns(nw=(c_("timestamp").diff() > 10_000).fill_null(True) | (c_("a").diff() != 0).fill_null(True) | (c_("market_id").diff() != 0).fill_null(True) | (c_("is_maker_ask") != c_("is_maker_ask").shift()).fill_null(True)).filter("nw").sort("timestamp")
    y = [x.select("timestamp", "market_id", "price", "is_maker_ask")]; nx = d + timedelta(1)
    if nx <= END: t1 = (nx - date(1970, 1, 1)).days * 86_400_000; y.append(rd(nx).filter(c_("timestamp") < t1 + 7_300_000).select(y[0].columns).collect())
    y = {(m, b): (z["timestamp"].to_numpy(), z["price"].to_numpy().astype("f8")) for (m, b), z in pl.concat(y).sort("timestamp").group_by("market_id", "is_maker_ask", maintain_order=True)}; out = []
    for (m, b), z in e.group_by("market_id", "is_maker_ask"):
        if (m, True) not in y or (m, False) not in y: continue
        A, B = y[m, b], y[m, not b]; t = z["timestamp"].to_numpy(); sg = 1 if b else -1; o = {}
        for dl in DL:
            ea, eb = first(*A, t + dl * 1000), first(*B, t + dl * 1000)
            for h in HD: w = t + (dl + h) * 1000; o[f"c{dl}_{h}"] = (first(*B, w) / ea - 1) * sg * 1e4; o[f"r{dl}_{h}"] = -(first(*A, w) / eb - 1) * sg * 1e4
        out.append(z.select("a").with_columns(**{k: pl.Series(v.clip(-1000, 1000)).cast(pl.Float32).fill_nan(None) for k, v in o.items()}))
    pl.concat(out).group_by("a").agg([c_(k).mean() for k in K] + [pl.len().alias("n")]).with_columns(d=pl.lit((d - D0).days, pl.Int16)).write_parquet(O / f"c_{d}.parquet", compression="zstd")


def summ():
    z = pl.concat([pl.read_parquet(f) for f in sorted(O.glob("c_*.parquet"))]); R = {}; print("账户天数", z.height)
    keep = z.group_by("a").len().filter(c_("len") >= 10)["a"]; z = z.filter(c_("a").is_in(keep.implode())); C = {}
    for N in (30, 60):
        for D in range(N, 304, 7):
            p = z.filter((c_("d") >= D - N) & (c_("d") < D - 0)).group_by("a").agg([(c_(k).sum() / ((c_(k)**2).sum() + 1).sqrt()).alias(k) for k in K] + [c_("n").sum(), pl.len().alias("dd")]).filter(c_("dd") >= N // 3); u = z.filter((c_("d") >= D) & (c_("d") < D + 7))
            for k in K:
                q = p.select("a", s=k).sort("s", descending=True, nulls_last=True)
                for top in (50, 200, 1000):
                    r = u.join(q.head(top).select("a"), on="a").group_by("d").agg(c_(k).mean(), n=c_("n").sum()); C.setdefault((N, k, top), []).append(r)
    print("每笔净收益 bp（按日 t），[2025, 2026 年 1～4 月]；c=跟，r=反着做；延迟_持有秒")
    for (N, k, top), v in C.items():
        w = pl.concat(v).drop_nulls(); r = []
        for q in (w.filter(c_("d") < 184), w.filter(c_("d") >= 184)): r.append((round(float(q[k].mean()), 2), round(float(q[k].mean() / q[k].std() * q.height**.5), 1), int(q["n"].mean())))
        R[f"{N}_{k}_{top}"] = r
        print(N, k, "前", top, r)
    b = z.group_by("d").agg([c_(k).mean() for k in K]); print("全体账户基准", {k: (round(b.filter(c_("d") < 184)[k].mean(), 2), round(b.filter(c_("d") >= 184)[k].mean(), 2)) for k in K})
    trials.record("lt_follow", variant="copy_score", sample="in_sample", params={"N": [30, 60], "top": [50, 200, 1000], "k": K}, metrics=R, note="按过去跟单成绩选人；一行汇总 72 组")


if __name__ == "__main__":
    if sys.argv[1] == "sum": summ()
    else:
        with ProcessPoolExecutor(6) as ex: list(ex.map(day, [D0 + timedelta(i) for i in range(304)]))
