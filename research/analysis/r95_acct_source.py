"""赚钱账户的利润来源：把样本外盈亏精确拆成 挂单/吃单 × 成交后各时段 + 隔夜持仓。
选人（每 14 天，只用过去 30 天）：活跃 ≥ 18 天、累计成交 ≥ 50 万美元、日换手 ≥ 3 倍、平均持仓 ≥ 300 美元；按日盈亏 t 值取前 50、51～200、中间 200、最差 200；吃单占比不限（r92 只看了吃单 ≥ 50% 的）。
另加 r92 的"吃单前 50"作对照。sel 选人；run 逐日抽取这些账户的全部成交和中间价标记。只用 2026-05 之前的数据。
fills_日期.parquet：a, g, m, ts, sg 买 +1 卖 −1, mk 是否挂单, px, size, q, cp 对手方, m0 成交前中间价, f1..f1800 之后中间价, eod 当日收盘中间价, b60/b300/b3600 之前中间价。"""
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from r90_acct_etl import L
from r91_acct_persist import D0, MIN, O, c_, feats

S = Path.home() / "lab-data/short/acct_src"; FW = (1, 10, 60, 300, 1800); BW = (60, 300, 3600); END = date(2026, 4, 30)


def sel():
    Z = dict(np.load(O / "daily.npz")); out = []
    for D in range(30, Z["pnl"].shape[1], 14):
        f = feats(Z, D, 30); k = np.flatnonzero((f["act"] >= 18) & (f["cum"] >= MIN) & (f["turn"] >= 3) & (f["ex"] >= 300)); o = k[np.argsort(-f["t"][k])]; n = len(o); mid = max(n // 2 - 100, 0); T = o[f["tk"][o] >= .5]
        for g, ix in (("前50", o[:50]), ("51~200", o[50:200]), ("中间200", o[mid:mid + 200]), ("最差200", o[-200:]), ("吃单前50", T[:50])):
            out.append(pl.DataFrame({"D": D, "a": Z["ids"][ix], "g": g, **{c: f[c][ix] for c in ("t", "pnl", "turn", "ex", "tk")}, "oos": Z["pnl"][ix, D:D + 14].sum(1), "oos_ex": Z["ex"][ix, D:D + 14].mean(1)}))
    s = pl.concat(out); S.mkdir(exist_ok=True); s.write_parquet(S / "sel.parquet"); print(s.group_by("g").agg(pl.len(), c_("a").n_unique(), c_("t", "pnl", "turn", "ex", "tk", "oos").median(), 赚钱比例=(c_("oos") > 0).mean(), oos合计=c_("oos").sum()).to_dicts())


def at(t, p, w):
    i = np.searchsorted(t, w, "right") - 1; return np.where(i >= 0, p[np.maximum(i, 0)], np.nan)


def day(d):
    n = (d - D0).days
    if n < 30 or (S / f"fills_{d}.parquet").exists(): return
    s = pl.read_parquet(S / "sel.parquet").filter(c_("D") == (n - 30) // 14 * 14 + 30).select("a").unique(); x = pl.scan_parquet(L / f"{d}.parquet").filter((c_("price") > 0) & (c_("ask_account_id") != c_("bid_account_id")) & (c_("market_id") < 2000)).rename({"ask_account_id": "A", "bid_account_id": "B"})
    f = lambda me, cp, sg, mk: x.join(s.lazy(), left_on=me, right_on="a", how="semi").select(a=me, cp=cp, m="market_id", ts="timestamp", sg=pl.lit(sg, pl.Int8), mk=mk, px="price", size="size")
    e = pl.concat([f("A", "B", -1, c_("is_maker_ask")), f("B", "A", 1, ~c_("is_maker_ask"))]).collect(); y = x.filter(c_("market_id").is_in(e["m"].unique().implode())).select("market_id", "timestamp", "price", "is_maker_ask").collect().sort("market_id", "timestamp"); P = dict(((k[0]), v) for k, v in y.partition_by("market_id", as_dict=True).items()); out = []
    for (m,), z in e.partition_by("m", as_dict=True).items():
        v = P[m]; t, p, u = v["timestamp"].to_numpy(), v["price"].to_numpy().astype("f8"), v["is_maker_ask"].to_numpy()
        if u.all() or not u.any(): continue
        ta, pa, tb, pb = t[u], p[u], t[~u], p[~u]; mid = lambda w: (at(ta, pa, w) + at(tb, pb, w)) / 2; w = z["ts"].to_numpy()
        out.append(z.with_columns(m0=mid(w - 1), eod=pl.lit(float(mid(np.array([t[-1]]))[0])), **{f"f{h}": mid(w + h * 1000) for h in FW}, **{f"b{h}": mid(w - h * 1000) for h in BW}))
    pl.concat(out).with_columns(q=c_("px") * c_("size") / 1e6).write_parquet(S / f"fills_{d}.parquet", compression="zstd")


if __name__ == "__main__":
    if sys.argv[1] == "sel": sel()
    else:
        ds = [D0 + timedelta(i) for i in range(30, (END - D0).days + 1)]; ds = ds[:int(sys.argv[2])] if len(sys.argv) > 2 else ds
        with ProcessPoolExecutor(2) as ex: list(ex.map(day, ds))
