"""v3 检验结果的更正：修掉"停牌后重新上线按新价计价"的错误（复核发现）。规则不变，不改判定。首次结果仍在 v3_final.parquet。用法：r90_v3fixed.py"""
import warnings

import numpy as np
import polars as pl

from lab import trials
from r84_v3model import D, daily, sim
from r86_v3robust import okxset
from r87_v3final import KW, book, rep

warnings.simplefilter("ignore"); bk, q, st, z = book(); o = sim(bk, q, st, z, **KW); R = {f"主_{c}bp": rep(o, c) for c in (0, 7, 10, 15)}; R["OKX有的币_7bp"] = rep(sim(bk, q, st, z, keep=okxset(bk.ids)[q["i"].to_numpy()], **KW), 7)
for k, v in R.items(): print(k); [print("  ", a, b) for a, b in v.items()]
u, x = daily(o, 7); d = pl.DataFrame({"day": u, "x": x}).with_columns(y=pl.from_epoch(pl.col("day") * 86400 + 1577836800).dt.strftime("%Y")); print("分年%", d.group_by("y").agg((pl.col("x").sum() * 100).round(1)).sort("y").rows()); e = np.cumsum(x); print("全程回撤%", round(float((np.maximum.accumulate(np.r_[0, e])[1:] - e).max()) * 100, 1), "最差一天%", round(x.min() * 100, 1)); d.write_parquet(D / "v3_fixed.parquet")
trials.record("r51_short", variant="xsv3_final_fixed", sample="sealed", params={k: str(v) for k, v in KW.items()}, metrics=R, note="修正停牌重新上线的计价错误后重算，规则未改")
