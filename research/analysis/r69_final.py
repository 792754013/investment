"""短线：冻结候选的检验（规则见 docs/research/OPP008-xs-freeze.md）。
用法：r69_final.py dev（2025-07～12，核对程序）| C（2026-01～04，只跑一次）"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl
from scipy.stats import norm

from lab import trials
from r68_port2 import D, Data, U, c_, sim, stat

SEG = {"dev": (U(2025, 7), U(2026, 1)), "C": (U(2026, 1), U(2026, 5))}
C = ["lgb_12h", "lgb_24h"]
KW = dict(hl=5, band=.004, venue="lt", W=15, cap=5e4)


def data(seg):
    d = Data(*SEG[seg], C, ltonly=True)
    mp = pl.read_parquet(D / "ltmap.parquet"); inv = dict(zip(mp["sym"].to_list(), (mp["okx"] + "-USDT-SWAP").to_list()))
    f = pl.read_parquet(D.parent / "lighter/funding.parquet").with_columns(i=c_("sym").replace_strict(inv, default=None), t=(c_("ts").dt.epoch("s") - d.t0) // 3600).filter(c_("i").is_in(d.ids) & (c_("t") >= 0) & (c_("t") <= d.nT))
    d.FO = d.FU.copy(); d.FU = np.zeros_like(d.FU); d.FU[f["t"].to_numpy(), f["i"].replace_strict(d.ix, return_dtype=pl.Int64).to_numpy()] = f["rate"].to_numpy()
    d.sig = d.S[C[0]] + d.S[C[1]]; return d


def day(n): m = len(n) // 24 * 24; return n[:m].reshape(-1, 24).sum(1)


def boot(x, L=5, n=10000):
    """按块重抽的单侧 p 值：均值小于等于 0 的概率（以 0 为中心）。"""
    r = np.random.default_rng(1); k = len(x) // L + 1; i = (r.integers(0, len(x), (n, k))[:, :, None] + np.arange(L)).reshape(n, -1)[:, :len(x)] % len(x)
    return float(((x - x.mean())[i].mean(1) >= x.mean()).mean())


def init(seg):
    global G; warnings.simplefilter("ignore"); G = data(seg)


def plac(s):
    """每个币的信号整列换给另一个币。"""
    r = np.random.default_rng(s); return float(day(sim(G, G.sig[:, r.permutation(len(G.ids))], **KW)[0]).sum())


def lever(x, k):
    e = np.cumprod(np.r_[1, 1 + k * x]); return f"{k}倍: 收益 {(e[-1]-1)*100:.1f}% 最大回撤 {(1-e/np.maximum.accumulate(e)).max()*100:.1f}% 最差一天 {k*x.min()*100:.1f}%"


if __name__ == "__main__":
    seg = sys.argv[1]; warnings.simplefilter("ignore"); d = data(seg); n, t, c, g = sim(d, d.sig, **KW); x = day(n); f = lambda o: {k: float(v) for k, v in o.items()}
    print("币数", len(d.ids), "天数", len(x)); print("X 主结果", f(stat(n, t)), "成本 bp/边", round(c.sum() / t.sum() * 1e4, 2), "平均毛敞口", round(g.mean(), 2))
    p = 1 - norm.cdf(x.mean() / x.std(ddof=1) * len(x)**.5); print("p 值 正态", round(p, 4), "块重抽", boot(x))
    dt = pl.DataFrame({"d": [d.t0 + i * 86400 for i in range(len(x))], "x": x}).with_columns(m=pl.from_epoch("d").dt.strftime("%Y-%m")); print(dt.group_by("m").agg(pct=c_("x").sum() * 100).sort("m").rows())
    e, _, _, _ = sim(d, d.sig, **KW, extra=2); print("每边再加 2bp", f(stat(e)))
    lg = np.r_[np.full((1, d.sig.shape[1]), np.nan), d.sig[:-1]]; l, _, _, _ = sim(d, lg, **KW); print("晚 1 小时", f(stat(l)))
    o = sim(d, d.sig, hl=5, band=.004, cost=2)[0]; print("OKX 价 + 2bp", f(stat(o)))
    for k in (1, 3, 5): print("  ", lever(x, k))
    with ProcessPoolExecutor(5, initializer=init, initargs=(seg,)) as ex: q = np.array(list(ex.map(plac, range(200), chunksize=10)))
    print("安慰剂 200 次：平均", round(q.mean() * 100, 2), "真实", round(x.sum() * 100, 2), "赢过比例", float((q < x.sum()).mean()))
    trials.record("r51_short", variant=f"xs2_final_{seg}", sample="in_sample", note="C 段首次检验" if seg == "C" else "", params={k: str(v) for k, v in KW.items()}, metrics=f(stat(n, t)) | {"p_boot": boot(x)})
    dt.write_parquet(D / f"final_x_{seg}.parquet")
