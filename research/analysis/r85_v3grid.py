"""山寨对冲 v3：信号、速度、名单、中性化的比较。只打印 2026-04 之前；2026-05 起不参与选择。用法：r85_v3grid.py"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl

from lab import trials
from r84_v3model import D, Book, SEG, U, c_, cs, hh, segs, sim, turn

NC = {x + "USDT" for x in "SAMSUNG SKHYNIX OPENAI BE STRC ANTHROPIC PANW CXMT UNITREE GIGADEV ZHONGJI ZHIPU MINIMAX CSOPSKHYNIX2L NVDL".split()}; S0 = SEG[:6] + SEG[7:]


def prep(suf="", a=U(2021, 7), b=U(2026, 5)):
    bk = Book(suf); bad = [k for k, x in enumerate(bk.ids) if x in NC]; f = (c_("t") >= hh(a)) & (c_("t") < hh(b)) & ~c_("i").is_in(bad)
    q = pl.read_parquet(D / f"v3f{suf}.parquet").sort("t", "i"); p = pl.read_parquet(D / f"v3p{suf}.parquet"); q = pl.concat([q, p.drop("t", "i")], how="horizontal").filter(f).with_columns(c_(pl.Float32, pl.Float64).fill_nan(None)); t = q["t"].to_numpy(); return bk, q, np.r_[0, np.flatnonzero(np.diff(t)) + 1, len(t)]


def comb(q, st, cols): return cs(q["t"].to_numpy(), st, sum(np.nan_to_num(cs(None, st, q[c].fill_null(np.nan).to_numpy().astype(float))) for c in cols))


def init(): global B; warnings.simplefilter("ignore"); B = prep()


SIG = {f"{w}_{m}_{n}": [f"{w}_{k}{h}" for k in (("lgb", "rid") if m == "both" else (m,)) for h in hs] for w in ("eq", "w1") for m in ("lgb", "rid", "both") for n, hs in (("24", (24,)), ("72", (72,)), ("168", (168,)), ("all", (24, 72, 168)))}


def job(a):
    nm, hl, top, neu = a; bk, q, st = B; z = comb(q, st, SIG[nm]); o = sim(bk, q, st, z, hl=hl, keep=(q["rk"].to_numpy() < top), neu=neu); return a, turn(o), segs(o, 0, S0), segs(o, 7, S0)


if __name__ == "__main__":
    ALLN = ("one", "beta", "vol", "size"); J = [(s, hl, 120, ALLN) for s in SIG for hl in (24, 72)] + [("eq_both_all", hl, top, n) for hl in (24, 72, 168) for top in (40, 80, 120) for n in (ALLN, ("one", "beta"))]
    R = {}
    with ProcessPoolExecutor(8, initializer=init) as ex:
        for a, tn, g, n in ex.map(job, J): R[str(a)] = {"turn": tn, "gross": g, "net7": n}; print(a[0], a[1], a[2], len(a[3]), "换手", tn, "毛", [g[k] for k in g], "| 7bp", [n[k] for k in n], flush=True)
    trials.record("r51_short", variant="xsv3_grid", sample="in_sample", params={"configs": len(J)}, metrics=R, note="v3 Binance 面板；一行汇总；只含 2026-04 前")
