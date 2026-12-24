"""r99 的口径修正：估值价改用成交后 h 秒起、双边各自第一笔新成交的平均（最多等 30 分钟），避免冷门币用旧价把价差当利润。
另给最悲观口径：h 秒后用吃单平仓（卖出按别人吃单卖价、买回按吃单买价），即单边挂单、另一边付价差。
延续性：1～2 月在该档位选人，看 3～4 月。样本 2026-01～04 每 4 天 1 天，未扣手续费。描述性。"""
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import numpy as np
import polars as pl

from lab import trials
from r90_acct_etl import L
from r91_acct_persist import c_
from r92_acct_event import first
from r95_acct_source import at

DS = [date(2026, 1, 1) + timedelta(i) for i in range(0, 120, 4)]; H = (60, 600)


def day(d):
    assert d < date(2026, 5, 1)
    x = pl.scan_parquet(L / f"{d}.parquet").filter((c_("price") > 0) & (c_("ask_account_id") != c_("bid_account_id")) & (c_("market_id") < 2000)).select(m="market_id", ts="timestamp", px=c_("price").cast(pl.Float64), u="is_maker_ask", q=c_("price") * c_("size") / 1e6, a=pl.when("is_maker_ask").then("ask_account_id").otherwise("bid_account_id")).collect().sort("m", "ts"); o = []
    for _, z in x.partition_by("m", as_dict=True).items():
        t, p, u, q = z["ts"].to_numpy(), z["px"].to_numpy(), z["u"].to_numpy(), z["q"].to_numpy()
        if u.all() or not u.any(): continue
        sg = np.where(u, -1, 1); c = {}; ok = np.ones(len(t), bool)
        for h in H:
            A, B = first(t[u], p[u], t + h * 1000, 1_800_000), first(t[~u], p[~u], t + h * 1000, 1_800_000); c[f"g{h}"] = sg * ((A + B) / 2 / p - 1); c[f"x{h}"] = sg * (np.where(u, A, B) / p - 1); ok &= np.isfinite(c[f"g{h}"])
        o.append(z.select("m", "a", "q").with_columns(sd=pl.Series(sg * q), ok=pl.Series(ok * q), **{k: pl.Series(np.where(ok, np.clip(v, -.05, .05), 0) * q) for k, v in c.items()}))
    return pl.concat(o).group_by("m", "a").agg(c_("q", "ok", "sd", "g60", "x60", "g600", "x600").sum(), n=pl.len()).with_columns(d=pl.lit(d))


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex: x = pl.concat(ex.map(day, DS))
    nd = len(DS); R = {}; pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(220); K = ("g60", "x60", "g600", "x600"); v = x.group_by("m").agg(c_("q").sum()).sort("q", descending=True).with_row_index("rk")
    x = x.join(v.select("m", "rk"), on="m").with_columns(档=pl.when(c_("rk") < 2).then(pl.lit("1 BTC/ETH")).when(c_("rk") < 10).then(pl.lit("2 第3~10")).when(c_("rk") < 30).then(pl.lit("3 第11~30")).when(c_("rk") < 80).then(pl.lit("4 第31~80")).otherwise(pl.lit("5 其余")))
    bp = lambda c: (c_(c).sum() / c_("ok").sum() * 1e4).round(2); dt = x.group_by("档", "d").agg(b=(c_("g600").sum() - .4e-4 * c_("ok").sum()) / c_("ok").sum() * 1e4).group_by("档").agg(扣04日t=(c_("b").mean() / c_("b").std() * nd**.5).round(1))
    t = x.group_by("档").agg(有效量=(c_("ok").sum() / c_("q").sum()).round(2), 日百万=(c_("q").sum() / nd / 1e6).round(1), **{k: bp(k) for k in K}, 日毛利600=(c_("g600").sum() / nd).round(0), 日净利扣04=((c_("g600").sum() - .4e-4 * c_("ok").sum()) / nd).round(0)).join(dt, on="档").sort("档"); print("g=按新中间价, x=吃单平仓；60/600 秒\n", t); R["档"] = t.to_dicts()
    z = x.with_columns(h=c_("d") < date(2026, 3, 2), 大=c_("rk") < 10).group_by("大", "a", "h").agg(c_("q", "ok", "g600").sum(), dd=c_("d").n_unique()); n2 = sum(d >= date(2026, 3, 2) for d in DS)
    for big, lo in ((True, 1e7), (False, 5e5)):
        w = z.filter(c_("大") == big); p = w.filter(c_("h") & (c_("q") > lo) & (c_("dd") >= 6)).select("a", b0=c_("g600") / c_("ok") * 1e4).join(w.filter(~c_("h")).select("a", "ok", "q", "g600"), on="a", how="left").sort("b0", descending=True).with_row_index("i").with_columns(组=c_("i") * 4 // pl.len(), 净=c_("g600") - .4e-4 * c_("ok")); t = p.group_by("组").agg(账户=pl.len(), 后期还在=c_("q").is_not_null().sum(), 前bp=c_("b0").median().round(2), 后bp=bp("g600"), 后期户日均百万=(c_("q").median() / n2 / 1e6).round(2), 户日净利中位=(c_("净").median() / n2).round(1), 户日净利均值=(c_("净").mean() / n2).round(1), 净赚比例=(c_("净") > 0).mean().round(2)).sort("组"); print("前10大市场" if big else "第11名以后的市场", "1～2 月排名四组 → 3～4 月，净利扣 0.4bp\n", t); R[f"延续_{'大' if big else '小'}"] = t.to_dicts()
    # 小市场新进场的挂单者：1～2 月样本里没有、3 月以后才出现，全部计入
    w = z.filter(~c_("大")); new = w.filter(~c_("h") & (c_("q") > 5e5)).join(w.filter("h").select("a"), on="a", how="anti"); r = {"新人数": new.height, "每边bp": round(new["g600"].sum() / new["ok"].sum() * 1e4, 2), "扣0.4bp后赚钱比例": round(float(((new["g600"] - .4e-4 * new["ok"]) > 0).mean()), 2), "户日净利中位": round(float((new["g600"] - .4e-4 * new["ok"]).median() / n2), 1)}; print("小市场新人", r); R["新人"] = r
    trials.record("lt_follow", variant="maker_small", sample="in_sample", params={"days": nd, "h": H}, metrics=R, note="挂单毛利，用新成交价估值（描述性，不是策略）")
