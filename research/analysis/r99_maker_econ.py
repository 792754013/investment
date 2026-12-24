"""挂单做市的账：全部挂单成交（不只选中的账户），2026-01～04 每 4 天抽 1 天，按市场大小、按账户当日挂单额分组。
每笔挂单赚 = 成交价对之后 60 秒中间价（同方向吃单最后价与反方向最后价的平均），bp，未扣手续费。描述性，不是策略。
注意：账户按当日挂单额分组是事后分组，只说明规模与每边利润的关系。"""
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import numpy as np
import polars as pl

from lab import trials
from r64_ltpanel import MK
from r90_acct_etl import L
from r91_acct_persist import c_
from r95_acct_source import at

DS = [date(2026, 1, 1) + timedelta(i) for i in range(0, 120, 4)]


def day(d):
    assert d < date(2026, 5, 1)
    x = pl.scan_parquet(L / f"{d}.parquet").filter((c_("price") > 0) & (c_("ask_account_id") != c_("bid_account_id")) & (c_("market_id") < 2000)).select(m="market_id", ts="timestamp", px=c_("price").cast(pl.Float64), u="is_maker_ask", q=c_("price") * c_("size") / 1e6, a=pl.when("is_maker_ask").then("ask_account_id").otherwise("bid_account_id")).collect().sort("m", "ts"); o = []
    for _, z in x.partition_by("m", as_dict=True).items():
        t, p, u = z["ts"].to_numpy(), z["px"].to_numpy(), z["u"].to_numpy()
        if u.all() or not u.any(): continue
        mid = lambda w: (at(t[u], p[u], w) + at(t[~u], p[~u], w)) / 2; sg = np.where(u, -1, 1); m0, f = mid(t - 1), mid(t + 60_000); q = z["q"].to_numpy(); ok = np.isfinite(m0) & np.isfinite(f)
        o.append(z.select("m", "a", "q").with_columns(sp=pl.Series(sg * (m0 / p - 1) * q), g=pl.Series(np.clip(sg * (f / p - 1), -.05, .05) * q)).filter(pl.Series(ok)))
    return pl.concat(o).group_by("m", "a").agg(c_("q", "sp", "g").sum(), n=pl.len()).with_columns(d=pl.lit(d))


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex: x = pl.concat(ex.map(day, DS))
    R = {}; nd = len(DS); bp = lambda c: (c_(c).sum() / c_("q").sum() * 1e4).round(2); v = x.group_by("m").agg(c_("q").sum()).sort("q", descending=True).with_row_index("rk"); x = x.join(v.select("m", "rk"), on="m"); pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(220)
    x = x.with_columns(档=pl.when(c_("rk") < 2).then(pl.lit("1 最大2个")).when(c_("rk") < 10).then(pl.lit("2 第3~10")).when(c_("rk") < 30).then(pl.lit("3 第11~30")).when(c_("rk") < 80).then(pl.lit("4 第31~80")).otherwise(pl.lit("5 其余")))
    day_ = x.group_by("档", "d").agg(b=c_("g").sum() / c_("q").sum() * 1e4).group_by("档").agg(正天=(c_("b") > 0).mean().round(2)); tp = x.group_by("档", "m", "d", "a").agg(c_("q").sum()).group_by("档", "m", "d").agg(s=c_("q").top_k(5).sum(), q=c_("q").sum()).group_by("档").agg(前5家占比=(c_("s").sum() / c_("q").sum()).round(2))
    t = x.group_by("档").agg(市场=c_("m").n_unique(), 日挂单百万=(c_("q").sum() / nd / 1e6).round(1), 价差bp=bp("sp"), 剩1分钟bp=bp("g"), 日毛利美元=(c_("g").sum() / nd).round(0)).join(day_, on="档").join(tp, on="档").sort("档"); print(t); R["市场档"] = t.to_dicts()
    a = x.group_by("d", "a").agg(c_("q", "sp", "g").sum()).with_columns(规模=pl.when(c_("q") < 1e4).then(pl.lit("a <1万")).when(c_("q") < 1e5).then(pl.lit("b 1~10万")).when(c_("q") < 1e6).then(pl.lit("c 10~100万")).when(c_("q") < 1e7).then(pl.lit("d 100~1000万")).when(c_("q") < 1e8).then(pl.lit("e 1000万~1亿")).otherwise(pl.lit("f >1亿")))
    t = a.group_by("规模").agg(日均账户=(pl.len() / nd).round(0), 量占比=(c_("q").sum() / x["q"].sum()).round(3), 价差bp=bp("sp"), 剩1分钟bp=bp("g"), 户均日毛利=c_("g").mean().round(1), **{f"扣{f}bp后为正": (c_("g") > c_("q") * f / 1e4).mean().round(2) for f in (0, .2, .4)}).sort("规模"); print(t); R["账户规模"] = t.to_dicts()
    # 前半选、后半看：按账户×市场档，只看 1～2 月为正的大挂单者在 3～4 月怎样
    z = x.with_columns(h=c_("d") < date(2026, 3, 2)); k = z.group_by("a", "h").agg(c_("q", "g").sum(), dd=c_("d").n_unique()); p = k.filter(c_("h") & (c_("q") > 1e7) & (c_("dd") >= 8)).select("a", b0=c_("g") / c_("q") * 1e4).join(k.filter(~c_("h")).select("a", "q", "g"), on="a").sort("b0", descending=True).with_row_index("i").with_columns(组=(c_("i") * 5 // pl.len())); t = p.group_by("组").agg(账户=pl.len(), 前期bp=c_("b0").median().round(2), 后期bp=bp("g"), 后期每户日毛利中位=(c_("g").median() / (nd / 2)).round(0), 后期扣02=((c_("g") / c_("q") * 1e4) > .2).mean().round(2), 后期扣04=((c_("g") / c_("q") * 1e4) > .4).mean().round(2)).sort("组"); print(t); R["延续"] = t.to_dicts()
    t = x.group_by("m", "rk").agg(日百万=(c_("q").sum() / nd / 1e6).round(2), 价差bp=bp("sp"), 剩bp=bp("g"), 日毛利=(c_("g").sum() / nd).round(0), 户=(pl.len() / nd).round(0)).sort("rk").head(40).with_columns(sym=c_("m").map_elements(lambda m: MK.get(m, ("?",))[0], return_dtype=pl.String)); print(t); R["市场"] = t.to_dicts()
    trials.record("lt_follow", variant="maker_econ", sample="in_sample", params={"days": nd, "horizon_s": 60}, metrics=R, note="挂单做市毛利结构（描述性，不是策略）")
