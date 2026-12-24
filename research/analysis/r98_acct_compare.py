"""跟随赚钱账户：把 r94 的"跟最差的人 / 跟最好的人"各 8 组等权合并，和随机选人、纯币价反转比较；看显著性、集中度、控制反转后的剩余。用法：r98_acct_compare.py"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import r94_acct_pos as P
from lab import trials
from r68_port2 import stat
from r69_final import boot
from r91_acct_persist import ffill

NT = {60: 60 * 24, 184: 184 * 24}


def tg(x): return x, P.target(*x).astype("f4")


def rev(N):
    """纯币价反转：过去 N 天跌得多的做多、涨得多的做空，按截面排名，只做有成交的市场，每 7 天换一次目标。"""
    _, ms, M0, B, S, QB, QS, F, ok = P.G; M = ffill(M0); W = np.zeros(M.shape); w = np.zeros(M.shape[1])
    for t in range(60 * 24, len(M)):
        if (t - 60 * 24) % 168 == 0:
            r = M[t] / M[t - N * 24] - 1; q = QB[t - 720:t].mean(0) + QS[t - 720:t].mean(0); k = np.isfinite(r) & ok & (q > 5e3); w = np.zeros(M.shape[1]); x = -(np.argsort(np.argsort(r[k])) / max(k.sum() - 1, 1) - .5); w[k] = x / np.abs(x).sum()
        W[t] = w
    return W


def d(n): n = n[60 * 24:]; m = len(n) // 24 * 24; return n[:m].reshape(-1, 24).sum(1)
def show(nm, x): a, b = x[:124], x[124:]; r = [tuple(float(v) for v in stat(np.repeat(q / 24, 24)).values()) for q in (a, b, x)]; print(nm, *r, "块重抽p", round(boot(x), 3), flush=True); return r


if __name__ == "__main__":
    warnings.simplefilter("ignore"); P.init(); cf = [(N, K, tu, md, 0) for N in (30, 60) for K in (30, 200) for tu in (2, 8) for md in ("差", "好")] + [(30, 200, 8, "随机", s) for s in (1, 2, 3)] + [(60, 200, 8, "随机", 4)]
    with ProcessPoolExecutor(5, initializer=P.init) as ex: T = dict(ex.map(tg, cf))
    R = {}; print("都对冲 BTC、半衰期 12 小时；(年化%, 夏普, t, 回撤%)：2025-09～12 | 2026-01～04 | 合计"); X = {}; W = {}
    for md in ("差", "好", "随机"):
        w = np.mean([v for k, v in T.items() if k[3] == md], 0); w[:60 * 24] = 0; W[md] = w; X[md] = d(P.sim(w, 12, 1)[0]); R[md] = show("跟" + md, X[md])
    w = W["差"] - W["随机"]; w = w / np.maximum(np.abs(w).sum(1, keepdims=True), 1e-9); X["差-随机"] = d(P.sim(w, 12, 1)[0]); R["差-随机"] = show("差减随机", X["差-随机"])
    for N in (7, 30, 60): X[f"rev{N}"] = d(P.sim(rev(N), 12, 1)[0]); R[f"rev{N}"] = show(f"纯反转 {N} 天", X[f"rev{N}"])
    A = np.column_stack([np.ones(len(X["差"])), X["rev7"], X["rev30"], X["rev60"], X["随机"]]); b, *_ = np.linalg.lstsq(A, X["差"], rcond=None); e = X["差"] - A[:, 1:] @ b[1:]; print("相关", {k: round(float(np.corrcoef(X["差"], X[k])[0, 1]), 2) for k in X}); R["控制后"] = show("跟差：控制反转和随机后", e)
    ms, M0, F = P.G[1], P.G[2], P.G[7]; M = ffill(M0); r = np.nan_to_num(M[1:] / M[:-1] - 1); g = W["差"][:-1].copy(); g[:, ms.index(1)] -= g.sum(1); c = (g * (r - F[1:])).sum(0) * 100; o = np.argsort(-c); nm = lambda i: P.MK.get(ms[i], ("?",))[0]; print("毛收益合计%", round(c.sum(), 1), "最赚", [(nm(i), round(float(c[i]), 1)) for i in o[:8]], "最亏", [(nm(i), round(float(c[i]), 1)) for i in o[-5:]], "去掉最赚 5 个市场", round(c.sum() - c[o[:5]].sum(), 1))
    for h in (24, 168): z = np.vstack([np.zeros((h, W["差"].shape[1])), W["差"][:-h]]); R[f"晚{h}"] = show(f"跟差：晚 {h} 小时", d(P.sim(z, 12, 1)[0]))
    trials.record("lt_follow", variant="check", sample="in_sample", params={"configs": len(R)}, metrics=R, note="跟最差的人：对照与归因，一行汇总")
