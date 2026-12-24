"""山寨对冲 v3 的最终检验（标准见 docs/research/OPP008-v3-freeze.md）。用法：r87_v3final.py pred | final（只跑一次）"""
import sys
import warnings

import numpy as np
import polars as pl
from scipy.stats import t as tdist

from lab import trials
from r69_final import boot
from r84_v3model import D, HS, U, daily, hh, load, pred, sim, st_, turn
from r85_v3grid import comb, prep
from r86_v3robust import ALL, okxset

KW = dict(hl=24., cap=.05, band=.002); E = hh(U(2026, 12)) + 20 * 24; SG = {"开发 21-07～26-04": (hh(U(2021, 7)), hh(U(2026, 5))), "26-05～09": (hh(U(2026, 5)), hh(U(2026, 10))), "干净 26-10～12-20": (hh(U(2026, 10)), E), "合并 26-05～12-20": (hh(U(2026, 5)), E)}


def rep(o, c):
    u, x = daily(o, c); r = {}
    for k, (a, b) in SG.items():
        y = x[(u >= a // 24) & (u < b // 24)]; e = np.cumsum(y); r[k] = dict(天=len(y), 合计=round(float(y.sum()) * 100, 1), 年化=st_(y)[0], 夏普=st_(y)[1], 回撤=round(float((np.maximum.accumulate(np.r_[0, e])[1:] - e).max()) * 100, 1), p=round(float(tdist.sf(y.mean() / y.std(ddof=1) * len(y)**.5, len(y) - 1)), 3), 块重抽=boot(y))
    return r


def book(suf="_f"):
    bk, q, st = prep(suf, b=U(2027, 1)); return bk, q, st, comb(q, st, ALL)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if sys.argv[1] == "pred":
        q, t, F, X, Y, st = load("_f"); O = {"t": t, "i": q["i"].to_numpy()}; print(X.shape, flush=True); p0 = pl.read_parquet(D / "v3p.parquet")
        n0 = pl.DataFrame(O).with_columns(i=pl.col("i").cast(pl.Int32)); print("旧面板行", p0.height)
        ids0, ids1 = np.load(D / "v3m.npz")["ids"], np.load(D / "v3m_f.npz")["ids"]; mp = {k: v for v, k in enumerate(ids1)}; p0 = p0.with_columns(i=pl.col("i").replace_strict({k: mp[x] for k, x in enumerate(ids0)}, return_dtype=pl.Int32)).filter(pl.col("t") < hh(U(2026, 10)))
        for tag, wh in (("eq", None), ("w1", 1.)):
            for k, v in pred(t, X, Y, U(2027, 1), wh, start=U(2026, 10)).items(): O[f"{tag}_{k}"] = v
        n = pl.DataFrame(O).with_columns(i=pl.col("i").cast(pl.Int32)); a = n.filter(pl.col("t") < hh(U(2026, 10))).select("t", "i").join(p0.select("t", "i", *ALL), on=["t", "i"], how="left"); b = n.filter(pl.col("t") >= hh(U(2026, 10))).select("t", "i", *ALL)
        print("前段缺预测", a.filter(pl.col("t") >= hh(U(2021, 7)))[ALL[0]].null_count()); pl.concat([a, b]).sort("t", "i").write_parquet(D / "v3p_f.parquet", compression="zstd"); sys.exit()
    if (D / "v3_final.parquet").exists(): sys.exit("已经跑过一次，不能再跑")
    bk, q, st, z = book(); i = q["i"].to_numpy(); R = {}; o = sim(bk, q, st, z, **KW)
    for c in (7, 15): R[f"主_{c}bp"] = rep(o, c)
    R["零成本"] = rep(o, 0); R["晚4小时_7bp"] = rep(sim(bk, q, st, z, delay=4, **KW), 7); R["OKX有的币_7bp"] = rep(sim(bk, q, st, z, keep=okxset(bk.ids)[i], **KW), 7)
    for k, v in R.items(): print(k); [print("  ", a, b) for a, b in v.items()]
    print("日换手", turn(o), "毛敞口", round(float(o["gr"].mean()), 2)); u, x = daily(o, 7); d = pl.DataFrame({"day": u, "x": x}).with_columns(m=pl.from_epoch(pl.col("day") * 86400 + 1577836800).dt.strftime("%Y-%m")); print(d.filter(pl.col("m") >= "2026-01").group_by("m").agg((pl.col("x").sum() * 100).round(1)).sort("m").rows())
    for k, (a, b) in list(SG.items())[1:]:
        s = (o["t"] >= a) & (o["t"] < b); W, P = o["W"][s], o["pp"][s]; pc = np.sort(P.sum(0))[::-1]; print(k, "多头%", round(float(np.where(W > 0, P, 0).sum()) * 100, 1), "空头%", round(float(np.where(W < 0, P, 0).sum()) * 100, 1), "资金费%", round(-float(o["fu"][s].sum()) * 100, 1), "最赚10币合计%", round(float(pc[:10].sum()) * 100, 1), "最亏10币合计%", round(float(pc[-10:].sum()) * 100, 1))
    d.write_parquet(D / "v3_final.parquet"); trials.record("r51_short", variant="xsv3_final", sample="sealed", params={k: str(v) for k, v in KW.items()}, metrics=R, note="v3 最终检验，标准 OPP008-v3-freeze.md")
