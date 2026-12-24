"""v3 的独立补充检验（标准 docs/research/OPP008-v3-indep-criteria.md）。用法：r101_v3indep.py panel | pred | final（只跑一次）"""
import sys
import warnings
from datetime import UTC, datetime

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import t as tdist

import r83_bnpanel as P3
from lab import trials
from r69_final import boot
from r84_v3model import D, HS, PAR, Q0, Book, U, c_, daily, hh, load, sim, st_, turn
from r85_v3grid import NC, comb
from r86_v3robust import ALL
from r87_v3final import E, KW


def fit(X, y, w, Xt):
    ds = lgb.Dataset(X, y, weight=w, params=PAR).construct(); a = sum(lgb.train(PAR | {"seed": s}, ds, 250).predict(Xt) for s in (1, 2)) / 2
    Z = np.nan_to_num(X).astype("f8"); A = (Z * w[:, None]).T @ Z + np.eye(Z.shape[1]) * w.sum() * .01 / 12; return a, np.nan_to_num(Xt) @ np.linalg.solve(A, (Z * w[:, None]).T @ y)


def predict():
    _, t, F, X, Y, _ = load("_f"); qa, ta, Fa, Xa, _, _ = load("_a"); assert F == Fa; print(X.shape, Xa.shape, flush=True)
    OA = {k: np.full(len(ta), np.nan) for k in ALL}; b0, b1 = hh(U(2020, 7)), hh(U(2021, 7)); m = (t >= b0) & (t < b1); OB = {}
    for tag, wh in (("eq", None), ("w1", 1.)):
        for h in HS:
            y = Y[h]
            for a, b in zip(Q0[:-1], Q0[1:]):
                te = (ta >= hh(a)) & (ta < hh(b))
                if a < U(2021, 7) or not te.any(): continue
                tr = (t < hh(a) - h - 2) & np.isfinite(y); w = .5 ** ((hh(a) - t[tr]) / 8760 / wh) if wh else np.ones(tr.sum()); OA[f"{tag}_lgb{h}"][te], OA[f"{tag}_rid{h}"][te] = fit(X[tr], y[tr], w, Xa[te])
            tr = (t >= hh(U(2021, 10))) & (t < hh(U(2026, 5)) - h - 2) & np.isfinite(y); w = .5 ** ((t[tr] - b1) / 8760 / wh) if wh else np.ones(tr.sum()); OB[f"{tag}_lgb{h}"], OB[f"{tag}_rid{h}"] = fit(X[tr], y[tr], w, X[m]); print(tag, h, flush=True)
    pl.DataFrame({"t": ta, "i": qa["i"]} | OA).write_parquet(D / "v3p_a.parquet"); q = pl.read_parquet(D / "v3f_f.parquet").sort("t", "i"); q.filter(pl.Series(m)).select("t", "i").with_columns(**{k: pl.Series(v) for k, v in OB.items()}).write_parquet(D / "v3p_b.parquet")


def run(suf, pf, a, b, c):
    bk = Book(suf); bad = [k for k, x in enumerate(bk.ids) if x in NC]; q = pl.read_parquet(D / f"v3f{suf}.parquet").join(pl.read_parquet(D / pf), on=["t", "i"], how="inner").filter((c_("t") >= a) & (c_("t") < b) & ~c_("i").is_in(bad)).sort("t", "i").with_columns(c_(pl.Float32, pl.Float64).fill_nan(None)); t = q["t"].to_numpy(); st = np.r_[0, np.flatnonzero(np.diff(t)) + 1, len(t)]; z = comb(q, st, ALL); print(suf, "每年平均币数", {y: round(float(np.diff(st)[(t[st[:-1]] >= hh(U(y, 1))) & (t[st[:-1]] < hh(U(y + 1, 1)))].mean())) for y in range(2020, 2027) if ((t >= hh(U(y, 1))) & (t < hh(U(y + 1, 1)))).any()}); return sim(bk, q, st, z, **KW)


def s1(o, c, a, b):
    u, x = daily(o, c); y = x[(u >= a // 24) & (u < b // 24)]; e = np.cumsum(y); return dict(天=len(y), 合计=round(float(y.sum()) * 100, 1), 年化=st_(y)[0], 夏普=st_(y)[1], 回撤=round(float((np.maximum.accumulate(np.r_[0, e])[1:] - e).max()) * 100, 1), p=round(float(tdist.sf(y.mean() / y.std(ddof=1) * len(y)**.5, len(y) - 1)), 4), 块重抽=boot(y))


if __name__ == "__main__":
    warnings.simplefilter("ignore"); k = sys.argv[1]
    if k == "panel": P3.LO, P3.NT, P3.MINV = 120, 240, 1e6; P3.build(datetime(2026, 12, 21, tzinfo=UTC), "_a", True)
    elif k == "pred": predict()
    else:
        if (D / "v3_indep.parquet").exists(): sys.exit("已经跑过一次，不能再跑")
        R = {}; oa = run("_a", "v3p_a.parquet", hh(U(2021, 7)), E, 15); ob = run("_f", "v3p_b.parquet", hh(U(2020, 7)), hh(U(2021, 7)), 7)
        for nm, a, b in [("A 全程", hh(U(2021, 7)), E)] + [(f"A {y}", max(hh(U(y, 1)), hh(U(2021, 7))), min(hh(U(y + 1, 1)), E)) for y in range(2022, 2027)] + [("A 26-05～12-20", hh(U(2026, 5)), E), ("A 26-10～12-20", hh(U(2026, 10)), E)]:
            R[nm] = {c: s1(oa, c, a, b) for c in (0, 7, 15, 25)}; print(nm, "15bp", R[nm][15], "| 零成本/7/25 合计", [R[nm][c]["合计"] for c in (0, 7, 25)])
        R["B"] = {c: s1(ob, c, hh(U(2020, 7)), hh(U(2021, 7))) for c in (0, 7, 15)}; print("B", R["B"]); print("换手", turn(oa), turn(ob)); pc = np.sort(oa["pp"].sum(0))[::-1]; print("A 毛收益", round(float(pc.sum()) * 100, 1), "最赚10币", round(float(pc[:10].sum()) * 100, 1), "最赚30币", round(float(pc[:30].sum()) * 100, 1))
        u, x = daily(oa, 15); v = pl.read_parquet(D / "v3_fixed.parquet"); j = pl.DataFrame({"day": u, "a": x}).join(v, on="day"); print("A 与主组合日收益相关", round(float(np.corrcoef(j["a"], j["x"])[0, 1]), 3)); pl.DataFrame({"day": u, "x": x}).write_parquet(D / "v3_indep.parquet")
        trials.record("r51_short", variant="xsv3_indep", sample="sealed", params={k: str(v) for k, v in KW.items()}, metrics=R, note="独立补充检验，标准 OPP008-v3-indep-criteria.md")
