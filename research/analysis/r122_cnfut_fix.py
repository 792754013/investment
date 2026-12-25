"""D17/D18 独立复核后的修正与补充，沿用 r122_cnfut_carry 的引擎，不改主口径（docs/research/deep10/D17.md 第 11 节）。

用法：python r122_cnfut_fix.py runs | family | perm     全部是事后。
"""
import math
import pickle
import sys

import numpy as np
import polars as pl
import r122_cnfut_carry as o
from lab import lake, trials
from lab.metrics import block_bootstrap_p

OUT = o.CACHE.with_name("r122_fix.pkl")
FAM = o.CACHE.with_name("r122_fix_family.pkl")
_sig = o.signal
o.signal = lambda P, S, k: k["arr"] if k.get("arr") is not None else _sig(P, S, k)   # 允许直接给信号矩阵


def years(R):
    return np.array([d.year for d in R["ts"]])


def rec(exp, name, g, x, note):
    o.rec(exp, name, {k: (v if k != "arr" else "见代码") for k, v in g.items()}, x, note)


def resid(P, S, y, xs):
    """每天在 A 版的池子里，把信号的名次对其他信号的名次做截面回归，取残差。"""
    out = np.full_like(y, np.nan)
    unit = np.array([[P.mult[m] * P.g("mark", m, t) if (m := S["main"][p, t]) >= 0 else np.nan for t in range(P.T)] for p in range(len(y))])
    ok = (S["v1"] >= 1e4) & (S["v2"] >= 1e4) & (unit <= 1e5) & ~np.isnan(S["sd"]) & ~np.isnan(S["sdd"]) & ~np.isnan(y)
    for x in xs:
        ok &= ~np.isnan(x)
    rk = lambda z: np.argsort(np.argsort(z)) / len(z)
    for t in range(P.T):
        i = np.flatnonzero(ok[:, t])
        if len(i) >= 10:
            A = np.column_stack([np.ones(len(i))] + [rk(x[i, t]) for x in xs]); b = rk(y[i, t])
            out[i, t] = b - A @ np.linalg.lstsq(A, b, rcond=None)[0]
    return out


def loss3(R):
    c = np.r_[0, np.cumsum(R["pnl"])]; w = [c[a:a + 244] for a in range(len(c) - 243)]
    return (round(float(np.mean([(x - x[0]).min() <= -3e4 for x in w])), 3), round(float(np.mean([(np.maximum.accumulate(x) - x).max() >= 3e4 for x in w])), 3))


def runs():
    P = o.Panel(); S = P.select(); A = dict(o.AV); keep = {}
    ex = dict(lake.scan("d10_cnfut_contract").select("product", "exch").unique().collect().iter_rows())
    print("交易所", sorted(set(ex.values())))
    q = (lake.scan("d10_cnfut_contract").filter(pl.col("traded") & (pl.col("ts").dt.year() >= 2011) & (pl.col("exch") != "CFFEX"))
         .group_by(pl.col("exch"), (pl.col("ts").dt.year() >= 2019).alias("2019起"))
         .agg(缺结算=(pl.col("settle").is_null() | ~(pl.col("settle") > 0)).mean(), 缺持仓=pl.col("oi").is_null().mean(), 零持仓=(pl.col("oi") == 0).mean(), n=pl.len()).sort("exch", "2019起").collect())
    print(q)
    dce = tuple(p for p in P.products if ex[p] == "DCE")

    def go(exp, base, name, g, phases=(0, 1), note="事后（复核）"):
        L = []
        for ph in phases:
            gg = dict(g, phase=ph); R = o.simulate(P, gg, base); x = o.stats(P, R); rec(exp, f"复核{name}相位{ph}", gg, x, note)
            yr = years(R); x["sr20"] = round(o.sharpe(R["r"][yr <= 2020]), 3); L.append((x, R))
        av = lambda k: np.mean([x[k] for x, _ in L])
        print(f"{name:<18} 夏普 {[x['sr'] for x, _ in L]} 均{av('sr'):.2f} | 20前 {av('sr20'):.2f} 21后 {[x['sr21'] for x, _ in L]} 均{av('sr21'):.2f} | 元/年 {[x['yuan'] for x, _ in L]} 均{av('yuan'):.0f} | 回撤 {[x['mdd'] for x, _ in L]} p {[x['p'] for x, _ in L]}", flush=True)
        keep[name] = [dict(r=R["r"], pnl=R["pnl"], ts=R["ts"], byp=R["byp"], side=R["side"]) for _, R in L]
        return L

    a = go("deep10_d18", o.BASE18, "A版", A, note="复核后修正")
    go("deep10_d18", o.BASE18, "D18主口径", {}, note="复核后修正")
    go("deep10_d17", o.BASE17, "D17主口径", {}, phases=(0,), note="复核后修正")
    go("deep10_d17", o.BASE17, "D17两周", dict(every=2), note="复核后修正")
    for w in (1, 2, 3, 4):
        go("deep10_d17", o.BASE17, f"D17周{w}决策", dict(wd=w), phases=(0,), note="复核后修正")
    go("deep10_d18", o.BASE18, "A去大商所", dict(A, drop=dce))
    go("deep10_d18", o.BASE18, "A只大商所", dict(A, drop=tuple(p for p in P.products if p not in dce)))
    for ph, (x, R) in enumerate(a):
        yr = years(R); tot = R["byp"].sum(1); top = tuple(P.products[i] for i in np.argsort(-tot)[:3])
        go("deep10_d18", o.BASE18, f"A去最好3 {top}", dict(A, drop=top), phases=(ph,))
        y = {b: R["pnl"][yr == b].sum() for b in set(yr)}; b2 = sorted(y, key=y.get)[-2:]; k = ~np.isin(yr, b2)
        print("相位", ph, "去最好2年", b2, "元/年", round(R["pnl"][k].mean() * 243), "夏普", round(o.sharpe(R["r"][k]), 2), "最差年", min((round(v), b) for b, v in y.items()),
              "多/空 元每年", (R["side"].mean(1) * 243).round(), "多/空 夏普", [round(o.sharpe(s), 2) for s in R["side"]], "亏满3万 起点/高点", loss3(R),
              "p 5千次/2万次", x["p"], block_bootstrap_p(R["r"], np.zeros(len(R["r"])), block=20, n=20000))
        d = np.array([p in dce for p in P.products])
        for u, v in ((2011, 2018), (2019, 2020), (2021, 2026)):
            k = (yr >= u) & (yr <= v)
            print("   ", u, v, "大商所/其他 元每年", round(R["byp"][d][:, k].sum() / k.sum() * 243), round(R["byp"][~d][:, k].sum() / k.sum() * 243))
        k = yr <= 2018; R2 = keep["A去大商所"][ph]
        print("    去大商所重跑 2011-18 元/年", round(R2["pnl"][k].mean() * 243))
    for n in ("D17主口径", "D18主口径"):
        print(n, "亏满3万 起点/高点", [loss3(R) for R in keep[n]])
    for L in (20, 40, 60, 90, 120, 180, 250):
        go("deep10_d18", o.BASE18, f"A回看{L}", dict(A, look=L)) if L != 120 else None
    bm = o.signal(P, S, dict(o.BASE18)); fast = o.signal(P, S, dict(o.BASE17)); slow = o.signal(P, S, dict(o.BASE17, smooth=120)); mom = o.signal(P, S, dict(o.BASE18, kind="mom"))
    go("deep10_d18", o.BASE18, "慢展期120", dict(A, arr=slow))
    go("deep10_d18", o.BASE18, "动量120", dict(A, arr=mom))
    for n, xs in (("5日展期", [fast]), ("慢展期", [slow]), ("动量", [mom]), ("三者", [slow, fast, mom])):
        go("deep10_d18", o.BASE18, f"A剔除{n}", dict(A, arr=resid(P, S, bm, xs)))
    for i in (0, 1):
        y, x, m = (keep[n][i]["r"] for n in ("A版", "慢展期120", "动量120")); yr = years(keep["A版"][i])
        for t, k in (("全段", yr > 0), ("20前", yr <= 2020), ("21后", yr >= 2021)):
            print("相位", i, t, "A对慢展期", o.ols(y[k], [x[k]]), "反过来", o.ols(x[k], [y[k]]), "A对慢展期+动量", o.ols(y[k], [x[k], m[k]]), "相关", round(np.corrcoef(y[k], x[k])[0, 1], 2))
    # 均量不拼接：用合约自己的 20 日均量
    own = {}
    for key, sel in (("v1", "main"), ("v2", "sec")):
        z = np.zeros((len(P.products), P.T))
        for p, t in np.argwhere(S[sel] >= 0):
            c = S[sel][p, t]; e = P.off[c] + t - P.s0[c]; z[p, t] = P.vol[max(P.off[c], e - 19):e + 1].sum() / 20
        own[key] = z
    P.sel[("own", 21)] = dict(S, **own)
    go("deep10_d17", o.BASE17, "D17均量不拼接", dict(mode="own"), phases=(0,))
    go("deep10_d18", o.BASE18, "D18均量不拼接", dict(mode="own"))
    go("deep10_d18", o.BASE18, "A均量不拼接", dict(A, mode="own"))
    pickle.dump(keep, OUT.open("wb"))


def family():
    """方案事先列出的全部配置，去均值后同步分块重抽样，取最大夏普。"""
    P = o.Panel(); X = {}
    for w, base, G in ((17, o.BASE17, o.G17), (18, o.BASE18, o.G18)):
        L = {f"{w}整手{n}": g for n, g in {"主": {}, **G}.items()}
        L.update({f"{w}理论{n}": dict(o.THEO, **g) for n, g in {"主": {}, **G}.items() if not n.startswith("一手")})
        L[f"{w}理论同池"] = dict(integer=False)
        for n, g in L.items():
            R = o.simulate(P, g, base); x = np.zeros(P.T); x[R["t0"]:] = R["r"]; X[n] = x
    t0 = next(t for t in range(P.T) if P.dates[t].year >= 2011); yr = np.array([d.year for d in P.dates[t0:]])
    M = np.column_stack([v[t0:] for v in X.values()]); nm = list(X); a = nm.index("18整手A版"); res = {}
    pickle.dump((nm, M, yr), FAM.open("wb"))
    print("D17 整手网格 2021 后夏普≥0.3：", [(n, round(o.sharpe(M[yr >= 2021, i]), 3)) for i, n in enumerate(nm) if n.startswith("17整手") and o.sharpe(M[yr >= 2021, i]) >= .29])
    for t, k in (("全段", yr > 0), ("21后", yr >= 2021), ("20前", yr <= 2020)):
        Z = M[k]; s = o.sharpe(Z[:, a]); C = Z - Z.mean(0); n = len(C); rng = np.random.default_rng(20261225); mx = []
        for _ in range(5000):
            z = C[(rng.integers(0, n, n // 20 + 1)[:, None] + np.arange(20)).ravel()[:n] % n]
            with np.errstate(all="ignore"):
                mx.append(np.nanmax(z.mean(0) / z.std(0)) * math.sqrt(243))
        mx = np.array(mx); res[t] = dict(sr=round(s, 3), p=round(float((mx >= s).mean()), 4), q95=round(float(np.quantile(mx, .95)), 2))
        print(len(nm), t, res[t], flush=True)
    trials.record("deep10_d18", variant="复核A版最大值校正", params=dict(n=len(nm), boot=5000, block=20), metrics=res, sample="in_sample", note="事后（复核）")


def perm():
    """随机打乱品种标签（信号整条换给别的品种，保留持续性），跑同样 54 格取最大值。简化的向量版。"""
    P = o.Panel(); S = P.select(); NP = len(P.products); wk = [d.isocalendar()[:2] for d in P.dates]
    dec = np.array([t for t in range(P.T - 1) if wk[t] != wk[t + 1]]); idx = np.arange(len(dec))
    use = np.array([P.dates[t].year >= 2011 for t in dec]); dec, idx = dec[use], idx[use]; nd = len(dec)
    px = np.array([[P.g("mark", S["main"][p, t], t) if S["main"][p, t] >= 0 else np.nan for t in dec] for p in range(NP)])
    mu = np.array([[P.mult[S["main"][p, t]] if S["main"][p, t] >= 0 else np.nan for t in dec] for p in range(NP)])
    sp = [P.spec[p] for p in P.products]; col = lambda k: np.array([s[k] for s in sp], float)[:, None]
    cr = np.nan_to_num(np.maximum(col("tick") / px, 2e-4) + 2 * (col("fee_open_rate") + col("fee_open_yuan") / (px * mu)))
    pool = (S["v1"][:, dec] >= 1e4) & (S["v2"][:, dec] >= 1e4) & (px * mu <= 1e5) & ~np.isnan(S["sd"][:, dec]) & ~np.isnan(S["sdd"][:, dec])
    sd = np.maximum(np.nan_to_num(S["sd"][:, dec], nan=1), .08)
    # 每个决策期的收益：决策次日收盘起持有到下个决策次日收盘
    cum = np.cumsum(np.nan_to_num(S["rm"]), 1); en = np.minimum(np.r_[dec[1:] + 1, P.T - 1], P.T - 1); ret = cum[:, en] - cum[:, np.minimum(dec + 1, P.T - 1)]

    def fast(B, q, st, ph):
        w = np.zeros((NP, nd)); cur = np.zeros(NP)
        for i in range(nd):
            if idx[i] % st == ph:
                u = np.flatnonzero(pool[:, i] & ~np.isnan(B[:, i])); cur = np.zeros(NP)
                if len(u) >= 10:
                    n = max(2, round(q * len(u))); s = u[np.argsort(-B[u, i])]; cur[s[:n]] = 1; cur[s[-n:]] = -1
                    cur = np.clip(cur * .1 / (sd[:, i] * math.sqrt(2 * n)), -.25, .25); cur *= min(1, 2.5 / np.abs(cur).sum())
            w[:, i] = cur
        y = (w * ret).sum(0) - (np.abs(np.diff(w, axis=1, prepend=0)) * cr).sum(0)
        return float(y.mean() / y.std() * math.sqrt(52))
    Ls = (20, 40, 60, 120, 180, 250); B = {L: o.signal(P, S, dict(o.BASE18, look=L))[:, dec] for L in Ls}
    G = [(L, q, st) for L in Ls for q in (.1, .2, .3) for st in (1, 2, 4)]
    real = {g: fast(B[g[0]], g[1], g[2], 0) for g in G}; A = (120, .2, 2); a = [real[A], fast(B[120], .2, 2, 1)]
    print("简化版真实 A 两相位", np.round(a, 2), "54 格最大", round(max(real.values()), 2), flush=True)
    print("2011 年第一个决策周的相位", idx[0] % 2)
    for fill in (False, True):
        null(B, G, A, a, real, fast, pool, fill)


def null(B, G, A, a, real, fast, pool, fill):
    """fill：换来的品种当时没有信号时，按同一随机次序顺延到下一个有信号的品种，池子不缩小。"""
    NP = len(pool); rng = np.random.default_rng(20261225); one, mx, cov = [], [], []
    for _ in range(200):
        pi = rng.permutation(NP); Z = {}
        for L, b in B.items():
            x = b[pi].copy()
            for j in range(1, NP if fill else 1):
                bad = np.isnan(x) & pool
                if not bad.any():
                    break
                x = np.where(bad, b[np.roll(pi, -j)], x)
            Z[L] = x
        cov.append((pool & ~np.isnan(Z[120])).sum() / (pool & ~np.isnan(B[120])).sum())
        z = {g: fast(Z[g[0]], g[1], g[2], 0) for g in G}; one.append(z[A]); mx.append(max(z.values()))
    one, mx = np.array(one), np.array(mx)
    r = dict(real_A=a, real_max=max(real.values()), single_ge_A=float((one >= a[0]).mean()), gridmax_ge_A=float((mx >= a[0]).mean()), gridmax_ge_Aphase1=float((mx >= a[1]).mean()),
             gridmax_ge_avg=float((mx >= np.mean(a)).mean()), gridmax_ge_max=float((mx >= max(real.values())).mean()), single_mean=one.mean(), gridmax_mean=mx.mean(), gridmax_q95=float(np.quantile(mx, .95)), cover=float(np.mean(cov)))
    print("补齐缺失" if fill else "缺失就不入池", {k: np.round(v, 3).tolist() for k, v in r.items()}, flush=True)
    trials.record("deep10_d18", variant="复核A版打乱品种标签" + ("，补齐" if fill else ""), params=dict(perm=200, grid=54, fill=fill), metrics=r, sample="in_sample", note="事后（复核），简化向量版")


if __name__ == "__main__":
    {"runs": runs, "family": family, "perm": perm}[sys.argv[1]]()
