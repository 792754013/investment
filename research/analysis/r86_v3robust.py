"""山寨对冲 v3 候选（12 个信号等权、半衰期 48 小时、前 120、四因子中性）的压力测试，只用 2026-04 之前。用法：r86_v3robust.py"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl
from scipy.stats import t as tdist

from lab import trials
from r84_v3model import D, daily, segs, sim, turn
from r85_v3grid import S0, comb, prep

ALL = [f"{w}_{m}{h}" for w in ("eq", "w1") for m in ("lgb", "rid") for h in (24, 72, 168)]; HL = 48.; KW = dict(hl=HL, cap=.05, band=.002)


def okxset(ids):
    s = {k.removesuffix("-USDT-SWAP") for k in np.load(D / "diag.npz")["ids"]} | {p.stem.removesuffix("-USDT-SWAP") for p in __import__("lab.paths", fromlist=["x"]).lake_dir().joinpath("okx_swap_1m").glob("*.parquet")}
    b = [str(x).removesuffix("USDT") for x in ids]; return np.array([(x in s) or (x.removeprefix("1000") in s) for x in b])


def ltset(ids):
    s = set(pl.read_parquet(D / "ltmap.parquet")["okx"].to_list()); return np.array([(str(x).removesuffix("USDT") in s) or (str(x).removesuffix("USDT").removeprefix("1000") in s) for x in ids])


def init(): global B, Z0; warnings.simplefilter("ignore"); B = prep(); Z0 = comb(B[1], B[2], ALL)


def job(nm):
    bk, q, st = B; i = q["i"].to_numpy(); rk = q["rk"].to_numpy(); kw = dict(KW); keep = None; c = 7; z = Z0
    if nm.startswith("半衰期"): kw["hl"] = float(nm[3:])
    if nm.startswith("延迟"): kw["delay"] = int(nm[2:])
    if nm == "单币上限2%": kw["cap"] = .02
    if nm == "单币上限10%": kw["cap"] = .10
    if nm == "只用OKX有的币": keep = okxset(bk.ids)[i]
    if nm == "只用Lighter有的币": keep = ltset(bk.ids)[i]
    if nm == "前60": keep = rk < 60
    if nm == "去掉前20大": keep = rk >= 20
    if nm.startswith("换币"):
        r = np.random.default_rng(int(nm[2:])); z = z.copy()
        pm = r.permutation(len(bk.ids)); o = np.argsort(np.lexsort((pm[i], q["t"].to_numpy())))
        for a, b in zip(st[:-1], st[1:]): z[a:b] = z[a:b][np.argsort(np.argsort(pm[i[a:b]]))] if False else np.sort(z[a:b])[np.argsort(np.argsort((pm[i[a:b]] * 7919 + 13) % 10007))]
    o = sim(bk, q, st, z, keep=keep, **kw); u, x = daily(o, 7); r = {"turn": turn(o), "gr": round(float(o["gr"].mean()), 2), "net7": segs(o, 7, S0), "net15": segs(o, 15, S0)}
    if nm == "主": 
        r["gross"] = segs(o, 0, S0); pc = o["pp"].sum(0); s = np.sort(pc)[::-1]; e = np.cumsum(x); mo = np.add.reduceat(x, np.arange(0, len(x), 30)); r |= {"合计%": round(x.sum() * 100, 1), "去掉最赚10币%": round((x.sum() - s[:10].sum()) * 100, 1), "去掉最赚30币%": round((x.sum() - s[:30].sum()) * 100, 1), "回撤%": round((np.maximum.accumulate(np.r_[0, e])[1:] - e).max() * 100, 1), "t": round(x.mean() / x.std() * len(x)**.5, 2), "30天块为正比例": round(float((mo > 0).mean()), 2), "最差一天%": round(x.min() * 100, 1), "多头%": round(np.where(o["W"] > 0, o["pp"], 0).sum() * 100, 1), "空头%": round(np.where(o["W"] < 0, o["pp"], 0).sum() * 100, 1), "资金费%": round(-o["fu"].sum() * 100, 1)}
    return nm, r


if __name__ == "__main__":
    J = ["主", "半衰期12", "半衰期24", "半衰期96", "延迟2", "延迟4", "延迟12", "延迟24", "单币上限2%", "单币上限10%", "只用OKX有的币", "只用Lighter有的币", "前60", "去掉前20大"] + [f"换币{k}" for k in range(20)]; R = {}
    with ProcessPoolExecutor(8, initializer=init) as ex:
        for nm, r in ex.map(job, J):
            R[nm] = r
            if not nm.startswith("换币"): print(nm, r["turn"], r["gr"], "7bp", list(r["net7"].values()), "15bp 全", r["net15"]["选"], {k: v for k, v in r.items() if k not in ("turn", "gr", "net7", "net15")}, flush=True)
    p = [R[k]["net7"]["选"][1] for k in R if k.startswith("换币")]; print("随机换币 20 次夏普 平均", round(np.mean(p), 2), "最大", max(p)); trials.record("r51_short", variant="xsv3_robust", sample="in_sample", params={"configs": len(J)}, metrics=R, note="v3 候选压力测试；一行汇总")
