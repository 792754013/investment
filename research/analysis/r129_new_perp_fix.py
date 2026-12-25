"""D61 独立复核后的修正：篮子按方案剔除（hx=True）重跑主口径和去掉 10 个币；每币一笔的拆账；账户里最亏的币的资金费。网格、老币组合对照没有重跑。"""
import json
import warnings

import numpy as np
from r129_new_perp_short import BASE, EXP, ROOT, D, basket, events, match, rec, sim

from lab import trials

warnings.simplefilter("ignore"); X = D(); E = events(X, BASE); o = {}
R, m, _ = rec(X, "主口径（篮子按方案剔除）", dict(hx=True), full=True, note="复核后修正"); tot = R["cr"] + R["ch"]; np.savez(ROOT / "d61_main_fix.npz", **{k: R[k] for k in ("eq", "dr", "gs", "gl", "leg", "cr", "ch", "run")}, E=np.array(E))
best = X.base[np.argsort(-tot)[:10]].tolist(); rec(X, "去掉最赚10个币（篮子按方案剔除）", dict(drop=best), full=True, note="复核后修正")
w1 = X.base[np.argsort(tot)[:10]].tolist(); w2 = X.base[np.argsort(R["cr"])[:10]].tolist(); print("最赚", best, "\n最亏（含对冲）", w1, "\n最亏（只算空头腿）", w2); rec(X, "去掉最亏10个币", dict(drop=w2), full=True, note="事后：只看集中度，事前挑不出来")
if set(w1) != set(w2): rec(X, "去掉最亏10个币（含对冲排序）", dict(drop=w1), full=True, note="事后：只看集中度，事前挑不出来")


def per(E, g):
    W = {}; r = []
    for j, t, x in E:
        x = min(x, X.last[j] + 1, X.C.shape[0] - 1); d = t // 24
        if d not in W: W[d] = basket(X, d, g, "vw")
        bj, bw = W[d]; p0 = float(X.X[t, j]); C = np.asarray(X.C[t:x, j], float); b1 = np.array([X.C[min(x - 1, X.last[q]), q] for q in bj], float); r.append((1 - C[-1] / p0, float((bw * (b1 / np.asarray(X.C[t, bj], float) - 1)).sum()), float((np.asarray(X.F[t + 1:x, j], float) * C[:-1] / p0).sum()), C.max() / p0, np.max(X.H[t:x, j]) / p0))
    a = np.array(r); return a, a[:, 0] + a[:, 1] + a[:, 2] - .006


def desc(a, n):
    q = np.sort(n); return {"价格/篮子/资金费/成本 平均%": [*(a[:, :3].mean(0) * 100).round(2).tolist(), -.6], "平均%": n.mean() * 100, "中位%": np.median(n) * 100, "胜率%": (n > 0).mean() * 100, "最差%": q[0] * 100, "去掉最差1笔%": q[1:].mean() * 100, "去掉最差10笔%": q[10:].mean() * 100, "翻倍 收盘/最高价%": [(a[:, 3] >= 2).mean() * 100, (a[:, 4] >= 2).mean() * 100]}


for hx in (False, True):
    a, n = per(E, BASE | dict(hx=hx)); o["新币 " + ("修正后" if hx else "旧篮子")] = desc(a, n)
i = np.argsort(n)[:6]; o["最差几笔 净%/价格/篮子/资金费/最高收盘倍数/最高价倍数"] = {X.base[E[k][0]]: [round(float(v), 3) for v in (n[k], *a[k])] for k in i}
j, t, x = E[i[0]]; f = np.asarray(X.F[t + 1:x, j], float) * np.asarray(X.C[t:x - 1, j], float) / float(X.X[t, j]); c = np.asarray(X.C[t:x - 1, j], float) / float(X.X[t, j]); o["最差一笔资金费里，价格在进场价 5 倍以上时付的占比"] = float(f[c >= 5].sum() / f.sum())
q = [desc(*per(match(X, E, s), BASE)) for s in range(5)]; o["老币 5 组平均 修正后"] = {k: np.mean([z[k] for z in q], 0).tolist() for k in q[0]}
tk = np.argsort(R["cr"])[:4]; Q = sim(X, E, BASE | dict(track=tk)); s0 = 24 * BASE["start"]
for u, j in enumerate(tk):
    v = np.nan_to_num(np.diff(Q["TR"][s0:, u], prepend=0.)); nt = Q["NT"][:, j]; r = lambda k: round(float(np.convolve(v, np.ones(k), "valid").min()) * 100, 1); o["账户 " + X.base[j]] = {"空头合计%": round(float(R["cr"][j]) * 100, 1), "其中资金费%": round(float((nt[:-1] * np.asarray(X.F[1:, j], float)).sum()) * 100, 1), "最差24小时%": r(24), "最差7天%": r(168), "占净值最高%": round(float(nt.max()) * 100, 1)}
o = json.loads(json.dumps(o, default=lambda v: v.item())); trials.record(EXP, variant="拆解（复核后修正）", params={}, metrics=o, sample="in_sample", note="复核后修正；只解释不判定"); print(json.dumps(o, ensure_ascii=False, indent=0)); print("试验行数", trials.count(EXP))
