"""短线：组合与变体比较。预测来源可多个取平均；阈值随币设定；输出两币合并的日度统计。
用法：r63_port.py A|B tag1+tag2 ... （tag 空串写作 base）"""
import sys

import numpy as np
import polars as pl

from lab import trials
from r56_long import O, c_
from r58_exec import Tape, run, summ

MS = {"A": [(2025, m) for m in (7, 8, 9, 10)], "B": [(2025, 11), (2025, 12)], "C": [(2026, m) for m in (1, 2, 3, 4)]}
SC = np.sqrt([2, 1, .5])


def sig(coin, fold, tags):
    x = None
    for t in tags:
        d = pl.read_parquet(O / f"pred_{coin}_{fold}{'' if t == 'base' else '_' + t}.parquet").select("s", z=(c_("p30") * SC[0] + c_("p60") + c_("p120") * SC[2]) / 3).filter(c_("z").is_finite())
        x = d if x is None else x.join(d, on="s", suffix="2").select("s", z=c_("z") + c_("z2"))
    x = x.sort("s"); return x["s"].to_numpy(), x["z"].to_numpy() / len(tags)


def ic(coin, fold, sg):
    d = pl.read_parquet([O / f"sec_{coin}_{y}-{m:02d}.parquet" for y, m in MS[fold]], columns=["s", "fb1000", "fs1000"]).sort("s")
    m = np.log(d["fb1000"].to_numpy() * d["fs1000"].to_numpy()) * 5e3; i = sg[0] - d["s"][0]; i = i[(i >= 0) & (i + 60 < len(m))]; n = len(i); y = m[i + 60] - m[i]; x = sg[1][:n]; k = np.isfinite(y)
    return round(float(np.corrcoef(x[k], y[k])[0, 1]), 4)


if __name__ == "__main__":
    fold = sys.argv[1]; T = {k: Tape(k, MS[fold]) for k in ("BTC", "ETH")}
    for tg in sys.argv[2:]:
        tags = tg.split("+"); S = {k: sig(k, fold, tags) for k in T}
        print(fold, tg, "IC60(Lighter)", {k: ic(k, fold, S[k]) for k in T}, "分位99", {k: round(float(np.quantile(np.abs(S[k][1]), .99)), 2) for k in T}, flush=True)
        for en in (1, 1.5, 2, 3):
            R = {k: run(k, None, None, en, 0, 300, tape=T[k], sig=S[k]) for k in T}; r = {k: summ(v) for k, v in R.items()}; r["合"] = summ(pl.concat(R.values()).sort("s0"))
            for k in r: print("  ", en, k, {a: r[k].get(a) for a in ("n", "per_day", "net", "win", "t_day", "usd_yr", "dd_bp", "ex5")}, flush=True)
            trials.record("r51_short", variant=f"port_{fold}_{tg}", sample="in_sample", params={"enter": en, "hold": 300}, metrics=r)
