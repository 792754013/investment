"""爆仓反弹：检验后诊断（不改判定）。持有 2、8 小时偏正是不是真的能赚：按笔/按天、去掉最好几天、多空、对冲 BTC、有限资金账户。"""
from datetime import date

import numpy as np
import polars as pl

from lab import trials
from r99_liq_event import E0, HD, O, c_, first, rd, END

x = pl.read_parquet(O / "ev_*.parquet").filter(c_("k") > 0).with_columns([c_(f"r{h}").fill_nan(None).clip(-3000, 3000) for h in HD]).with_columns(sg=pl.when("u").then(-1).otherwise(1), y=pl.when(c_("d") < date(2025, 7, 1)).then(pl.lit("25上")).when(c_("d") < date(2026, 1, 1)).then(pl.lit("25下")).otherwise(pl.lit("26"))); R = {}
# BTC 同期涨跌（每分钟最后一笔）
f = O / "btc1m.parquet"
if not f.exists(): pl.concat([rd(d).filter(c_("m") == 1).with_columns(k=c_("ts") // 60_000).group_by("k").agg(c_("px").last()).collect() for d in pl.date_range(date(2025, 1, 18), END, eager=True)]).sort("k").write_parquet(f)
b = pl.read_parquet(f); T = b["k"].to_numpy(); P = b["px"].to_numpy().astype("f8"); at = lambda w: P[np.clip(np.searchsorted(T, w // 60_000, "right") - 1, 0, None)]
def ts(v): v = np.asarray(v, "f8"); return round(float(v.mean()), 1), round(float(v.mean() / v.std(ddof=1) * len(v)**.5), 1)
for k in (.1, .3, 1.):
    for h in (7200, 28800):
        z = x.filter(c_("k") == k).drop_nulls(f"r{h}"); t = z["ts"].to_numpy(); z = z.with_columns(e=c_(f"r{h}"), hd=c_(f"r{h}") - pl.Series((at(t + h * 1000) / at(t) - 1) * 1e4) * c_("sg")); dy = z.group_by("d").agg(c_("e").mean(), c_("hd").mean(), s=c_("e").sum(), n=pl.len()); g = np.sort(dy["e"].to_numpy())[::-1]; r = {"按天": ts(dy["e"]), "按笔": round(z["e"].mean(), 1), "按笔中位": round(z["e"].median(), 1), "按天聚类t(按笔)": round(float(dy["s"].sum() / np.sqrt(((dy["s"] - dy["n"] * z["e"].mean())**2).sum())), 1), "去最好5天": round(float(g[5:].mean()), 1), "对冲BTC按天": ts(dy["hd"]), "对冲BTC按笔": round(z["hd"].mean(), 1), "买入按天": ts(z.filter(c_("sg") == 1).group_by("d").agg(c_("e").mean())["e"]), "卖出按天": ts(z.filter(c_("sg") == -1).group_by("d").agg(c_("e").mean())["e"])}
        q = dy.sort("n"); m = q.height // 5; r["按当天信号数五组(少→多)按笔"] = [round(float(q[i * m:(i + 1) * m if i < 4 else None]["s"].sum() / q[i * m:(i + 1) * m if i < 4 else None]["n"].sum()), 1) for i in range(5)]
        # 有限资金：同时最多 2 笔，各 ≤ 2 万美元，≤ 进场后 1 分钟同向成交额 10%
        o, u = [], []
        for w in z.sort("ts").iter_rows(named=True):
            o = [a for a in o if a > w["ts"]]
            if len(o) < 2: o.append(w["ts"] + h * 1000 + 1000); u.append((w["y"], w["d"], min(2e4, .1 * w["cap"]) * w["e"] / 1e4))
        A = pl.DataFrame(u, schema=["y", "d", "p"], orient="row"); D = A.group_by("d").agg(c_("p").sum()).sort("d"); c = D["p"].cum_sum().to_numpy(); r["账户美元"] = {**{s: round(A.filter(c_("y") == s)["p"].sum()) for s in ("25上", "25下", "26")}, "合计": round(float(c[-1])), "回撤": round(float((np.maximum.accumulate(np.r_[0, c]) - np.r_[0, c]).max())), "日t": ts(D["p"])[1], "去最好5天": round(float(np.sort(D["p"].to_numpy())[:-5].sum())), "笔": A.height, "每笔中位额": round(z.select(pl.min_horizontal(pl.lit(2e4), c_("cap") * .1)).to_series().median())}
        R[f"{k}_{h}"] = r; print(k, h, *[f"\n   {a}: {v}" for a, v in r.items()])
z = x.filter(c_("k") == .3); print("30 分钟没成交占比", z.group_by("y").agg(c_("r1800").is_null().mean()).rows()); z = z.drop_nulls("r1800"); dy = z.group_by("d").agg(s=c_("r1800").sum(), n=pl.len()).sort("s"); print("30 分钟 按笔最差/最好 5 天", dy.head(5).rows(), dy.tail(5).rows()); trials.record("lt_liq", variant="diag", sample="in_sample", params={"k": [.1, .3, 1], "h": [7200, 28800]}, metrics=R, note="检验后诊断，不改判定")
