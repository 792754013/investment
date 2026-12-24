"""跟随赚钱账户：账户每日盈亏（按当日收盘中间价盯市，不含资金费）和持仓额，再看过去成绩能否预测以后。
panel：写 acct/daily.npz（ids, pnl[账户, 天], ex 平均持仓额, g 成交额, tk 吃单额）；persist：每 14 天按过去 N 天成绩分十组，看以后 14 天每 1 美元持仓的日收益。
起始日之前就有的仓位看不到，按 0 起算；单市场单日盈亏异常由分组中位数和截尾处理。用法：r91_acct_persist.py panel|persist"""
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from lab import trials

O = Path.home() / "lab-data/short/acct"; c_ = pl.col; D0 = date(2025, 7, 1); H0 = (D0 - date(1970, 1, 1)).days * 24; MIN = 5e5


def prices(col="mid", n=None):
    p = pl.read_parquet(O / "p_*.parquet").sort("m", "h"); ms = p["m"].unique().sort().to_list(); T = n or int(p["h"].max() - H0 + 1); M = np.full((T, len(ms)), np.nan); ix = {m: i for i, m in enumerate(ms)}; k = (p["h"] >= H0) & (p["h"] < H0 + T); p = p.filter(k); M[(p["h"] - H0).to_numpy(), p["m"].replace_strict(ix, return_dtype=pl.Int64).to_numpy()] = p[col].to_numpy(); return ms, M


def ffill(M):
    M = M.copy()
    for t in range(1, len(M)): M[t] = np.where(np.isfinite(M[t]), M[t], M[t - 1])
    return M


def panel():
    f = pl.scan_parquet(O / "f_*.parquet").with_columns(d=((c_("h") - H0 - 1) // 24).clip(0)); tot = f.group_by("a").agg(c_("g").cast(pl.Float64).sum()).filter(c_("g") >= MIN).select("a").collect(engine="streaming").sort("a"); ids = tot["a"].to_numpy(); print("账户", len(ids), flush=True)
    x = f.join(tot.lazy(), on="a", how="semi").group_by("m", "a", "d").agg(c_("ds").sum(), c_("cash", "g", "tk").cast(pl.Float64).sum()).collect(engine="streaming").sort("m", "a", "d"); print(x.height, flush=True)
    ms, M = prices(); M = ffill(M); nd = len(M) // 24; E = np.vstack([M[24:nd * 24:24], M[-1:]]); A = len(ids); R = {k: np.zeros((A, nd), "f4") for k in ("pnl", "ex", "g", "tk")}
    for (m,), z in x.group_by("m", maintain_order=True):
        if m not in ms: continue
        j = ms.index(m); a, d = z["a"].to_numpy(), z["d"].to_numpy(); u, ix = np.unique(a, return_inverse=True); gi = np.searchsorted(ids, u); P = np.nan_to_num(E[:, j]) / 1e6; ds, ca = (np.zeros((len(u), nd)) for _ in range(2)); ds[ix, d] = z["ds"].to_numpy(); ca[ix, d] = z["cash"].to_numpy(); po = np.cumsum(ds, 1); v = po * P; pn = ca + v; pn[:, 1:] -= po[:, :-1] * P[:-1]
        R["pnl"][gi] += pn; R["ex"][gi] += (np.abs(v) + np.abs(np.c_[np.zeros(len(u)), v[:, :-1]])) / 2
        np.add.at(R["g"], (gi[ix], d), z["g"].to_numpy()); np.add.at(R["tk"], (gi[ix], d), z["tk"].to_numpy())
    np.savez(O / "daily.npz", ids=ids, **R); print("天", nd, "全体盈亏合计 USD", round(float(R["pnl"].sum())), "（应接近 0）", "绝对值合计", round(float(np.abs(R["pnl"]).sum())))


def feats(Z, D, N):
    """D 当天开始前可知的过去 N 天指标。"""
    s = slice(D - N, D); p, e, g = Z["pnl"][:, s], Z["ex"][:, s], Z["g"][:, s]; act = (e > 100).sum(1); me = e.mean(1); tt = p.sum(1) / np.sqrt((p**2).sum(1) + 1); roi = p.sum(1) / np.maximum(e.sum(1), 1); turn = g.sum(1) / np.maximum(e.sum(1), 1); cum = Z["g"][:, :D].sum(1); return dict(t=tt, roi=roi, act=act, ex=me, turn=turn, cum=cum, tk=Z["tk"][:, s].sum(1) / np.maximum(g.sum(1), 1), pnl=p.sum(1))


def persist():
    Z = dict(np.load(O / "daily.npz")); nd = Z["pnl"].shape[1]; F = 14; out = {}
    from scipy.stats import spearmanr
    for N in (30, 60):
        for lo, hi, nm in ((0, 1, "持仓超过约2天"), (1, 6, "持仓约8小时～2天"), (6, 1e9, "更快")):
            for key in ("t", "roi"):
                rc, T = {"25": [], "26": []}, {"25": [], "26": []}
                for D in range(N, nd - F + 1, F):
                    f = feats(Z, D, N); k = (f["act"] >= N * .6) & (f["ex"] >= 3000) & (f["cum"] >= MIN) & (f["turn"] >= lo) & (f["turn"] < hi); s = slice(D, D + F); e = Z["ex"][k, s].sum(1); r = Z["pnl"][k, s].sum(1) / np.maximum(e, 1) * 1e4; q = e > 3000 * F * .2; x = f[key][k][q]; r = np.clip(r[q], -2000, 2000)
                    if len(x) < 100: continue
                    y = "25" if D + F <= 184 else "26"; rc[y].append(spearmanr(x, r)[0]); o = np.argsort(x); T[y].append([r[i].mean() for i in np.array_split(o, 10)] + [r[o[-max(len(o) // 50, 5):]].mean(), len(x)])
                res = {y: (round(float(np.mean(rc[y])), 3), [round(float(v), 1) for v in np.mean(T[y], 0)]) for y in T if T[y]}; out[f"{N}_{nm}_{key}"] = res; print(N, "天", nm, key); [print("   20" + y, "秩相关", v[0], "十组日收益bp(低→高)", v[1][:10], "最好2%", v[1][10], "账户数", v[1][11]) for y, v in res.items()]
    trials.record("lt_follow", variant="persist", sample="in_sample", params={"N": [30, 60], "F": 14}, metrics=out, note="账户成绩延续性；一行汇总")


if __name__ == "__main__": {"panel": panel, "persist": persist}[sys.argv[1]]()
