"""改善来自哪里：旧信号逐步加上新做法（OKX 前 80 币矩阵，含资金费）；以及 v3 对隐藏因子的暴露。用法：r89_ablate.py"""
import warnings

import numpy as np

from lab import trials
from r67_xs2 import D, U
from r68_port2 import stat, target
from r80_diag import M, SEG, h, replay
from r81_factor import X, ols

warnings.simplefilter("ignore"); d = M(); d.FU = np.nan_to_num(d.FU); sig = d.Q["lgb_12h"] + d.Q["lgb_24h"]


def tn4(d, s_, t, ok=None):
    s = s_[t]; k = np.isfinite(s) & np.isfinite(d.V[t]) & np.isfinite(d.B[t]) & ok; g = np.zeros(len(s))
    if k.sum() < 15: return g
    x, v = s[k], d.V[t, k]; w = (x - x.mean()) / v; r = lambda y: np.argsort(np.argsort(y)) / len(y) - .5; A = np.stack([np.ones(k.sum()), np.clip(d.B[t, k], .2, 3), r(v), r(d.v30[t, k])], 1); iv = 1 / v**2
    for _ in range(3): w = w - (A * iv[:, None]) @ np.linalg.solve(A.T @ (A * iv[:, None]), A.T @ w); w = np.clip(w / np.abs(w).sum(), -.05, .05)
    g[k] = w / np.abs(w).sum(); return g


R = {}
for nm, hl, tg in (("旧版", 5, target), ("旧信号 + 四因子中性", 5, tn4), ("旧信号 + 慢调仓", 24, target), ("旧信号 + 两者", 24, tn4)):
    W, tn = replay(d, sig, hl=hl, tgt=tg); g = (W * (d.R - d.FU[1:-1])).sum(1); al = lambda a, b: ols(*(lambda i, j: (g[:len(g) // 24 * 24].reshape(-1, 24).sum(1)[i:j], [X[f][i:j] for f in X]))(h(a) // 24, h(b) // 24))
    R[nm] = {k: (float(stat((g - tn * 7e-4)[h(a):h(b)])["ann"]), float(stat((g - tn * 4e-4)[h(a):h(b)])["ann"]), float(stat(g[h(a):h(b)])["ann"])) for k, (a, b) in SEG.items()}; b_, t_, _ = al(*SEG["26S"]); print(nm, "日换手", round(tn.sum() / len(tn) * 24, 2), "年化%（7bp, 4bp, 零成本）", R[nm], "| 26S 对 ALT 系数", round(b_[2], 3), "剥离后 alpha 年化", round(b_[0] * 36500, 1), flush=True)
import polars as pl
from r84_v3model import hh
v = pl.read_parquet(D / "v3_final.parquet"); x = v["x"].to_numpy(); u = v["day"].to_numpy(); o = hh(U(2023, 7)) // 24
for k, (a, b) in SEG.items():
    s = (u >= hh(a) // 24) & (u < hh(b) // 24); y = x[s]; i = hh(a) // 24 - o; F = [X[f][i:i + len(y)] for f in X]; n = min(len(y), len(F[0])); b_, t_, r2 = ols(y[:n], [f[:n] for f in F]); print("v3", k, "净年化%", round(y.mean() * 36500, 1), "ALT", round(b_[2], 3), "VOL", round(b_[3], 3), "R2", round(r2, 2), "alpha 年化", round(b_[0] * 36500, 1), "t", round(t_[0], 2))
trials.record("r51_short", variant="xsv3_ablate", sample="sealed", params={"configs": 4}, metrics=R, note="失败原因消融，事后分析")
