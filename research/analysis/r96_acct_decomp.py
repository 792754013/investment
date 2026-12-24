"""把 r95 抽出的成交拆成利润来源。agg：逐日汇总到 账户 × 市场 × 挂单/吃单；sum：分组报告。
每笔成交到当日收盘的盈亏 = 价差（成交价对成交前中间价）+ 0～1 秒 + 1～10 秒 + 10～60 秒 + 1～5 分 + 5～30 分 + 30 分～收盘；隔夜 = 账户总盈亏 − 成交部分。不含资金费和手续费。"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from lab import trials
from r91_acct_persist import D0, O, c_
from r95_acct_source import S

SEG = [("价差", "px", "m0"), ("0-1s", "m0", "f1"), ("1-10s", "f1", "f10"), ("10-60s", "f10", "f60"), ("1-5m", "f60", "f300"), ("5-30m", "f300", "f1800"), ("30m-收盘", "f1800", "eod")]; N = [s[0] for s in SEG]


def one(p):
    d = p.stem[6:]; o = S / f"agg_{d}.parquet"
    if o.exists(): return
    k = c_("sg") * c_("size") / 1e6
    # 当天开盘不久、之前没有价格的成交：缺的标记用成交价补，差额归入后一段
    x = pl.scan_parquet(p).with_columns(m0=c_("m0").fill_nan(None).fill_null(c_("px").cast(pl.Float64)))
    for _, u, v in SEG[1:]: x = x.with_columns(c_(v).fill_nan(None).fill_null(c_(u)))
    x.group_by("a", "m", "mk").agg(pl.len().alias("n"), c_("q").sum(), *[(k * (c_(b) - c_(a))).sum().alias(n) for n, a, b in SEG], 顺势5m=((c_("m0") / c_("b300") - 1) * c_("sg") * 1e4 * c_("q")).fill_nan(None).sum(), 净买=(k * c_("px")).sum()).with_columns(d=pl.lit((np.datetime64(d) - np.datetime64(D0)).astype(int), pl.Int32)).collect().write_parquet(o)


def summ():
    x = pl.read_parquet(S / "agg_*.parquet").with_columns(D=(c_("d") - 30) // 14 * 14 + 30, y=pl.when(c_("d") < 184).then(pl.lit("2025")).otherwise(pl.lit("2026"))); s = pl.read_parquet(S / "sel.parquet").select("D", "a", "g", "tk"); Z = np.load(O / "daily.npz"); ids, pnl = Z["ids"], Z["pnl"]; R = {}
    ad = x.group_by("D", "d", "y", "a").agg(c_(N).sum(), c_("q").sum()); ad = ad.with_columns(tot=pl.Series(pnl[np.searchsorted(ids, ad["a"].to_numpy()), ad["d"].to_numpy()]).cast(pl.Float64)).with_columns(成交=pl.sum_horizontal(N)).with_columns(隔夜=c_("tot") - c_("成交"))
    print("一、金额拆分，万美元（样本外全部加总）"); xs = x.join(s, on=["D", "a"]); ads = ad.join(s, on=["D", "a"])
    for g in ("前50", "51~200", "中间200", "最差200", "吃单前50"):
        for y in ("2025", "2026"):
            v = xs.filter((c_("g") == g) & (c_("y") == y)); w = ads.filter((c_("g") == g) & (c_("y") == y)); r = {"总": w["tot"].sum() / 1e4, "隔夜": w["隔夜"].sum() / 1e4}; 
            for mk, nm in ((True, "挂单"), (False, "吃单")):
                u = v.filter(c_("mk") == mk); q = max(u["q"].sum(), 1); r[nm] = {"额亿": round(q / 1e8, 2), "万元合计": round(sum(u[n].sum() for n in N) / 1e4, 1), "bp": {n: round(u[n].sum() / q * 1e4, 2) for n in N}, "顺势5m_bp": round(u["顺势5m"].sum() / q, 2)}
            r = {k: round(z, 1) if isinstance(z, float) else z for k, z in r.items()}; R[f"{g}_{y}"] = r; print(g, y, r)
    print("二、按账户看（账户-窗口为单位），成交部分中挂单贡献占比与盈利"); a = xs.group_by("g", "D", "a").agg(挂=pl.sum_horizontal(N).filter(c_("mk")).sum(), 吃=pl.sum_horizontal(N).filter(~c_("mk")).sum(), qm=c_("q").filter(c_("mk")).sum(), q=c_("q").sum(), nm=c_("m").n_unique()).join(ads.group_by("g", "D", "a").agg(c_("tot").sum(), c_("隔夜").sum()), on=["g", "D", "a"]).with_columns(类=pl.when(c_("qm") / c_("q") > .7).then(pl.lit("挂单为主")).when(c_("qm") / c_("q") < .3).then(pl.lit("吃单为主")).otherwise(pl.lit("混合")))
    with pl.Config(tbl_rows=30, tbl_cols=20, tbl_width_chars=200): t = a.group_by("g", "类").agg(窗口数=pl.len(), 账户=c_("a").n_unique(), 赚钱比例=(c_("tot") > 0).mean(), 中位=c_("tot").median(), 合计万=c_("tot").sum() / 1e4, 挂万=c_("挂").sum() / 1e4, 吃万=c_("吃").sum() / 1e4, 隔夜万=c_("隔夜").sum() / 1e4, 最大账户万=c_("tot").max() / 1e4, 市场数=c_("nm").median()).sort("g", "类"); print(t)
    a.write_parquet(S / "acctwin.parquet"); R["类"] = t.to_dicts(); trials.record("lt_follow", variant="source_decomp", sample="in_sample", params={"groups": 5}, metrics=R, note="赚钱账户利润来源拆分（描述性，不是策略）")


if __name__ == "__main__":
    if sys.argv[1] == "agg":
        with ProcessPoolExecutor(3) as ex: list(ex.map(one, sorted(S.glob("fills_*.parquet"))))
    else: summ()
