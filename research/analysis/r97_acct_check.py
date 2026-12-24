"""利润来源的核对：bn 币安领先性（BTC/ETH，每 6 天抽 1 天）；rob 稳健性、市场分布、资金费、跟进跟出。"""
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
import polars as pl

from lab import lake, trials
from r91_acct_persist import D0, H0, O, c_
from r95_acct_source import S
from r96_acct_decomp import N

GS = ("前50", "51~200", "中间200", "最差200", "吃单前50")


def bn(p):
    d = date.fromisoformat(p.stem[6:]); n = (d - D0).days; t0 = (d - date(1970, 1, 1)).days * 86400; out = []; s = pl.read_parquet(S / "sel.parquet").filter(c_("D") == (n - 30) // 14 * 14 + 30).select("a", "g")
    for m, sy in ((0, "ETH-USDT-SWAP"), (1, "BTC-USDT-SWAP")):
        b = lake.scan("bn_swap_1s").filter((c_("inst_id") == sy) & (c_("ts").dt.date() == d)).select(k=c_("ts").dt.epoch("s") - t0, close="close").collect().sort("k"); P = np.full(86400, np.nan); P[b["k"].to_numpy()] = b["close"].to_numpy(); i = np.where(np.isfinite(P), np.arange(86400), 0); P = P[np.maximum.accumulate(i)]
        x = pl.scan_parquet(p).filter((c_("m") == m) & c_("m0").is_finite()).select("a", "sg", "mk", "q", "ts", "m0", "f10").collect(); k = (x["ts"].to_numpy() // 1000 - t0); ok = (k > 10) & (k < 86390)
        # 只用成交那一秒之前已收完的币安 1 秒线（k-1），再往前 5 秒；k+10 只用于看事后
        z = np.clip(k, 6, 86388); b0, b5, b1 = P[z - 1], P[z - 6], P[z + 10]; x = x.with_columns(bs=pl.Series(x["m0"].to_numpy() / b0), k5=pl.Series(k // 300), r5=pl.Series((b0 / b5 - 1) * 1e4), ra=pl.Series((b1 / b0 - 1) * 1e4)).filter(pl.Series(ok)); x = x.with_columns(dev=(c_("bs") / c_("bs").median().over("k5") - 1) * 1e4 * c_("sg"), r5=c_("r5") * c_("sg"), ra=c_("ra") * c_("sg"), l10=(c_("f10") / c_("m0") - 1) * 1e4 * c_("sg"))
        out.append(x.join(s, on="a").group_by("g", "mk").agg(c_("q").sum(), *[(c_(c).fill_nan(None) * c_("q")).sum() for c in ("dev", "r5", "ra", "l10")]).with_columns(m=pl.lit(sy[:3]), n=pl.lit(n)))
    return pl.concat(out)


def rob():
    x = pl.read_parquet(S / "agg_*.parquet").with_columns(D=(c_("d") - 30) // 14 * 14 + 30); s = pl.read_parquet(S / "sel.parquet").select("D", "a", "g"); a = pl.read_parquet(S / "acctwin.parquet"); Z = np.load(O / "daily.npz"); ids, pnl = Z["ids"], Z["pnl"]; R = {}
    print("一、每天合计盈亏（剔除每天最赚的 5 个账户再看）；窗口 = 20 个 14 天"); w = s.join(pl.DataFrame({"d": np.arange(30, pnl.shape[1])}).with_columns(D=(c_("d") - 30) // 14 * 14 + 30), on="D"); w = w.with_columns(p=pl.Series(pnl[np.searchsorted(ids, w["a"].to_numpy()), w["d"].to_numpy()]))
    for g in GS:
        v = w.filter(c_("g") == g).group_by("d").agg(t=c_("p").sum(), x5=c_("p").sum() - c_("p").top_k(5).sum()); u = a.filter(c_("g") == g); W = u.group_by("D").agg(c_("tot").sum()); top = u.group_by("a").agg(c_("tot").sum()).sort("tot", descending=True)["tot"]; t = lambda c: round(float(v[c].mean() / v[c].std() * v.height**.5), 1)
        R[g] = r = {"日均$": round(v["t"].mean()), "日t": t("t"), "正天数": round((v["t"] > 0).mean(), 2), "日均中位$": round(v["t"].median()), "窗口正": f"{(W['tot'] > 0).sum()}/{W.height}", "去掉整段最赚5户后万": round((top.sum() - top[:5].sum()) / 1e4), "合计万": round(top.sum() / 1e4)}; print(g, r)
    print("二、市场：成交部分盈亏（万）和每边 bp"); v = x.join(s, on=["D", "a"]).with_columns(M=pl.when(c_("m") == 1).then(pl.lit("BTC")).when(c_("m") == 0).then(pl.lit("ETH")).otherwise(pl.lit("其他"))).group_by("g", "mk", "M").agg(亿=c_("q").sum() / 1e8, 到1分钟bp=pl.sum_horizontal(N[:4]).sum() / c_("q").sum() * 1e4, 到收盘bp=pl.sum_horizontal(N).sum() / c_("q").sum() * 1e4, 价差bp=c_("价差").sum() / c_("q").sum() * 1e4).filter(c_("g").is_in(["前50", "51~200", "吃单前50", "中间200"])).sort("g", "mk", "M")
    with pl.Config(tbl_rows=40): print(v)
    print("三、晚 1 秒按对手价跟进、跟出（每边 bp，金额加权）= 吃单价差 + 1 秒后到 1 分钟、到 5 分钟、到收盘");
    for g in GS:
        for y, f in (("2025", c_("d") < 184), ("2026", c_("d") >= 184)):
            u = x.filter(f & ~c_("mk")).join(s.filter(c_("g") == g), on=["D", "a"]); q = u["q"].sum(); e = [u[n].sum() / q * 1e4 for n in N]; R[f"follow_{g}_{y}"] = r = {"本人到1分钟": round(sum(e[:4]), 2), "跟到1分钟": round(e[0] + sum(e[2:4]), 2), "跟到5分钟": round(e[0] + sum(e[2:5]), 2), "跟到收盘": round(e[0] + sum(e[2:]), 2)}; print(" ", g, y, r)
    print("四、资金费（按日末持仓近似，正数 = 账户收到）");
    from r64_ltpanel import MK
    inv = {v[0]: k for k, v in MK.items()}; f = pl.read_parquet(O.parent.parent / "lighter/funding.parquet").with_columns(m=c_("sym").replace_strict(inv, default=None), d=(c_("ts").dt.epoch("s") // 3600 - H0 - 1) // 24).drop_nulls("m").group_by("m", "d").agg(r=c_("rate").sum()).with_columns(c_("m").cast(pl.Int16), c_("d").cast(pl.Int64)); al = s.select("a").unique(); y = pl.scan_parquet(O / "f_*.parquet").join(al.lazy(), on="a", how="semi").with_columns(d=((c_("h") - H0 - 1) // 24).clip(0).cast(pl.Int64)).group_by("a", "m", "d").agg(c_("ds").sum()).collect(engine="streaming").sort("a", "m", "d").with_columns(po=c_("ds").cum_sum().over("a", "m"), e=c_("d").shift(-1).over("a", "m").fill_null(304)); px = pl.read_parquet(O / "p_*.parquet").with_columns(d=((c_("h") - H0) // 24).cast(pl.Int64)).group_by("m", "d").agg(c_("mid").fill_nan(None).drop_nulls().last()); y = y.with_columns(k=pl.int_ranges("d", "e")).filter(c_("e") > c_("d")).explode("k").select("a", "m", "po", d="k").join(px, on=["m", "d"]).join(f.with_columns(c_("d") - 1), on=["m", "d"]).with_columns(fd=-c_("po") * c_("mid") / 1e6 * c_("r"), d=c_("d") + 1).group_by("a", "d").agg(c_("fd").sum()).filter(c_("d") >= 30).with_columns(D=(c_("d") - 30) // 14 * 14 + 30)
    y = y.join(s.with_columns(c_("D").cast(pl.Int64)), on=["D", "a"]).group_by("g").agg(资金费万=c_("fd").sum() / 1e4); print(y.to_dicts()); R["funding"] = y.to_dicts(); R["market_volume_share"] = z = {g: round(float(x.filter(c_("mk")).join(s.filter(c_("g") == g), on=["D", "a"])["q"].sum() / (Z["g"][:, 30:].sum(dtype="f8") / 2)), 3) for g in ("前50", "51~200")}; print("挂单量占全市场", z); trials.record("lt_follow", variant="source_check", sample="in_sample", params={}, metrics=R, note="利润来源核对（描述性）")


if __name__ == "__main__":
    if sys.argv[1] == "rob": rob()
    else:
        with ProcessPoolExecutor(3) as ex: z = pl.concat(ex.map(bn, sorted(S.glob("fills_*.parquet"))[::6]))
        q = c_("q").sum(); z = z.group_by("g", "m", "mk").agg(亿=q / 1e8, 偏离bp=c_("dev").sum() / q, 币安前5秒bp=c_("r5").sum() / q, 币安后10秒bp=c_("ra").sum() / q, Lighter后10秒bp=c_("l10").sum() / q).sort("g", "m", "mk")
        with pl.Config(tbl_rows=40): print(z)
