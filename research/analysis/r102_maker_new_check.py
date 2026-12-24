"""r101 的核对：大赢家的利润是做市价差还是持仓方向；只用头 14 天能看到的条件能否挑出后 30 天会赚的人；做市奖励要拿多少份额才够补。"""
import numpy as np
import polars as pl

from lab import trials
from r91_acct_persist import c_
from r101_maker_new import ND, Q

Z = np.load(Q.parent / "maker_new.npz"); ids, d0, net, MQ, TQ = (Z[k] for k in ("ids", "d0", "net", "MQ", "TQ")); n = len(ids); R = {}
x = pl.concat([pl.read_parquet(f) for f in sorted(Q.glob("*.parquet"))]).filter(c_("a").is_in(pl.Series(ids).implode())).group_by("a", "d").agg(c_("g", "ok", "n").sum()); G, K = np.zeros((n, ND)), np.zeros((n, ND)); i = np.searchsorted(ids, x["a"].to_numpy()); G[i, x["d"].to_numpy()] = x["g"].to_numpy(); K[i, x["d"].to_numpy()] = x["ok"].to_numpy()
su = lambda A, lo, hi: np.array([A[j, d0[j] + lo:min(d0[j] + hi, ND)].sum() for j in range(n)])
p, g, q, t = su(net, 3, 33), su(G - .4e-4 * K, 3, 33), su(MQ, 3, 33), su(TQ, 3, 33); o = np.argsort(-p)
for nm, s in (("最赚 5 户", o[:5]), ("最赚 6~50", o[5:50]), ("最亏 50", o[-50:])): R[nm] = r = {"净盈亏$": round(p[s].sum()), "其中挂单价差部分$": round(g[s].sum()), "挂单额百万": round(q[s].sum() / 1e6), "吃单额百万": round(t[s].sum() / 1e6), "单日最大占比": round(float(np.mean([np.abs(net[j, d0[j] + 3:d0[j] + 33]).max() / max(np.abs(net[j, d0[j] + 3:d0[j] + 33]).sum(), 1) for j in s])), 2)}; print(nm, r)
print("一直认真做的（头 14 天至少 10 天有挂单、日均挂单 ≥ 1 万美元），之后 30 天："); k0 = d0 <= ND - 44; ac = np.array([(MQ[j, d0[j]:d0[j] + 14] > 0).sum() for j in range(n)]); q14 = su(MQ, 0, 14); p14, g14, k14 = su(net, 0, 14), su(G, 0, 14), su(K, 0, 14); b = su(net, 14, 44); bg = su(G - .4e-4 * K, 14, 44); bk = su(K, 14, 44); base = k0 & (ac >= 10) & (q14 >= 1.4e5); m14 = g14 / np.maximum(k14, 1) * 1e4
for nm, k in (("全部", base), ("2025", base & (d0 < 184)), ("2026", base & (d0 >= 184)), ("前 14 天毛利>0.4bp", base & (m14 > .4)), ("前 14 天毛利>0.4bp 且净赚", base & (m14 > .4) & (p14 > 0)), ("同上·2026", base & (m14 > .4) & (p14 > 0) & (d0 >= 184)), ("同上·日均≤100万", base & (m14 > .4) & (p14 > 0) & (q14 < 1.4e7))):
    v = np.sort(b[k])[::-1]; w = np.array([b[k][d0[k] // 7 == u].mean() for u in np.unique(d0[k] // 7)]); R[nm] = r = {"户": int(k.sum()), "赚钱比例": round(float((v > 0).mean()), 2), "中位$": round(float(np.median(v))), "均值$": round(float(v.mean())), "合计$": round(v.sum()), "去最赚5户$": round(v[5:].sum()), "最差$": round(v[-1]), "周t": round(float(w.mean() / w.std(ddof=1) * len(w)**.5), 1), "挂单净bp": round(float(bg[k].sum() / max(bk[k].sum(), 1) * 1e4), 2)}; print(" ", nm, r)
LIT = 2.46
for w, nm in ((434, "权重10的市场"), (1084, "权重25的市场")): print(nm, "每周奖励$", round(w * LIT), "拿 1%/5%/10% 每月$", [round(w * LIT * s * 52 / 12) for s in (.01, .05, .1)])
trials.record("lt_follow", variant="maker_newcomer_check", sample="in_sample", params={}, metrics=R, note="新做市商队列核对（描述性）")
