"""OPP-008 失败原因二：策略日收益对隐藏因子的回归。因子都是 OKX 前 80 币、逐小时、滞后排名构造、不扣成本。
MKT=BTC；ALT=等权山寨−beta×BTC；VOL=低波动减高波动（各取三分之一，等金额）；SIZE=大减小。"""
import warnings

import numpy as np

from r67_xs2 import D
from r80_diag import M, SEG, h

warnings.simplefilter("ignore"); d = M(); d.FU = np.nan_to_num(d.FU); z = np.load(D / "diag_w.npz"); W, tn = z["W"], z["tn"]
ok = np.isfinite(d.V[:-1]) & np.isfinite(d.P[:-1]); R = d.R - d.FU[1:-1]
def ew(k): w = k.astype(float); return w / np.maximum(w.sum(1, keepdims=True), 1)
def rk(x): x = np.where(ok, x, np.nan); r = np.full_like(x, np.nan); n = np.isfinite(x).sum(1); o = np.argsort(np.argsort(np.where(np.isfinite(x), x, np.inf), 1), 1); return np.where(np.isfinite(x), (o + .5) / np.maximum(n, 1)[:, None], np.nan)
bt = d.R[:, d.bt]; q = rk(d.V[:-1]); s = rk(d.v30[:-1]); al = ew(ok); be = np.nan_to_num(np.clip(d.B[:-1], .2, 3))
F = {"MKT": bt, "ALT": (al * d.R).sum(1) - (al * be).sum(1) * bt, "VOL": ((ew(q < 1/3) - ew(q > 2/3)) * R).sum(1), "SIZE": ((ew(s > 2/3) - ew(s < 1/3)) * R).sum(1)}
net = (W * R).sum(1); dy = lambda x: x[:len(x) // 24 * 24].reshape(-1, 24).sum(1)
Y = dy(net); X = {k: dy(v) for k, v in F.items()}; T = dy(tn)
def ols(y, xs):
    A = np.c_[np.ones(len(y)), np.stack(xs, 1)]; b, *_ = np.linalg.lstsq(A, y, rcond=None); e = y - A @ b; s2 = e @ e / (len(y) - A.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A))); return b, b / se, 1 - e.var() / y.var()
if __name__ == "__main__":
    print("零成本、含资金费的日收益。段 | 年化% 夏普 | 因子年化 | beta(ALT,VOL,SIZE) t | R2 | 剥离后 alpha 年化 t | 日换手")
    for k, (a, b) in list(SEG.items()) + [("全部", (SEG["23H2"][0], SEG["26S"][1]))]:
        i, j = h(a) // 24, min(h(b) // 24, len(Y)); y = Y[i:j]; xs = [X[f][i:j] for f in F]; b_, t_, r2 = ols(y, xs)
        print(k, "|", round(y.mean() * 36500, 1), round(y.mean() / y.std() * 365**.5, 2), "|", {f: round(X[f][i:j].mean() * 36500) for f in F}, "|", {f: (round(b_[n + 1], 3), round(t_[n + 1], 1)) for n, f in enumerate(F)}, round(r2, 2), "| alpha", round(b_[0] * 36500, 1), round(t_[0], 2), "|", round(T[i:j].mean(), 2))
