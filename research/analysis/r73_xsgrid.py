"""短线优化：横截面信号换组合、换调仓速度。OKX 前 80 币、每边 2bp 和 4bp；分三段看。选择只看前两段，C 段是事后参考。"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lab import trials
from r68_port2 import Data, U, sim, stat

A = ["lgb_4h", "lgb_12h", "lgb_24h", "rid_4h", "rid_12h", "rid_24h"]
SG = {"原": A[1:3], "lgb24": A[2:3], "lgb全": A[:3], "rid": A[4:6], "lgb+rid": A[1:3] + A[4:6]}
SEG = {"23H2-24H1": (U(2023, 7), U(2024, 7)), "24H2-25H1": (U(2024, 7), U(2025, 7)), "25H2": (U(2025, 7), U(2026, 1)), "C": (U(2026, 1), U(2026, 5))}


def job(k):
    warnings.simplefilter("ignore"); d = Data(*SEG[k], A); o = {}
    for nm, cs in SG.items():
        s = sum(d.S[c] for c in cs)
        for hl in (5, 12, 24, 48):
            n, t, _, _ = sim(d, s, hl=hl, band=.002 if hl > 12 else .004, cost=0); v = {}
            for c in (2, 4): r = stat(n - t * c * 1e-4, t); v[c] = (float(r["ann"]), float(r["sr"]))
            o[f"{nm}_hl{hl}"] = v
    return k, o


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: R = dict(ex.map(job, SEG))
    print("设置 | 每段 (年化%, 夏普) @2bp | @4bp")
    for x in R["C"]: print(x, *[R[k][x][2] for k in SEG], "|", *[R[k][x][4] for k in SEG])
    trials.record("r51_short", variant="xs3_grid", sample="in_sample", params={"configs": 20, "cost": [2, 4]}, metrics={k: {x: v[2] for x, v in o.items()} for k, o in R.items()}, note="一行汇总 20 组 × 4 段")
