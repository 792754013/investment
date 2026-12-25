"""D61 拆解：每币一笔的分布、单币逼空、逐仓强平、按上线周龄的相对涨跌、回撤起止。只解释，不判定；一次性写一行试验日志。复核前的旧篮子（hx=False），修正后的数在 r129_new_perp_fix.py。"""
import json
import warnings

import numpy as np
from r129_new_perp_short import BASE, EXP, ROOT, T0, D, basket, events, sim
from datetime import timedelta

from lab import trials

warnings.simplefilter("ignore"); X = D(); BASE = BASE | dict(hx=False); E = events(X, BASE); z = np.load(ROOT / "d61_main.npz"); tot = z["cr"] + z["ch"]; W = {}; rows = []; o = {}
ff = lambda j, t: float(X.C[min(t, X.last[j]), j])
for j, t, x in E:  # 单笔口径：等名义做空、同额篮子，中途不调仓
    x = min(x, X.last[j] + 1, X.C.shape[0] - 1); d = t // 24
    if d not in W: W[d] = basket(X, d, BASE, "vw")
    bj, bw = W[d]; p0 = float(X.X[t, j]); p1 = ff(j, x - 1); C = np.asarray(X.C[t:x, j], float); fu = float((np.asarray(X.F[t + 1:x, j], float) * C[:-1] / p0).sum()); b0 = np.asarray(X.C[t, bj], float); b1 = np.array([ff(q, x - 1) for q in bj]); br = float((bw * (b1 / b0 - 1)).sum()); hi = np.asarray(X.H[t:x, j], float) / p0
    rows.append((j, t, 1 - p1 / p0, br, fu, hi.max(), (1 - p1 / p0) + br + fu - .006, x - t))
A = np.array([r[1:] for r in rows]); net = A[:, 5]; mon = np.array([(T0 + timedelta(hours=int(t))).strftime("%Y-%m") for t in A[:, 0]]); yr = np.array([m[:4] for m in mon]); g = np.array([net[mon == m].mean() for m in np.unique(mon)])
o["每币一笔"] = {"n": len(net), "净收益中位%": np.median(net) * 100, "平均%": net.mean() * 100, "胜率%": (net > 0).mean() * 100, "最差%": net.min() * 100, "最好%": net.max() * 100, "资金费平均%": A[:, 3].mean() * 100, "币价跌幅中位%": np.median(A[:, 1]) * 100, "同期篮子平均%": A[:, 2].mean() * 100, "按上线月份聚类t": g.mean() / g.std(ddof=1) * len(g)**.5, "月组": len(g), "去掉最差10笔平均%": np.sort(net)[10:].mean() * 100, "去掉最好10笔平均%": np.sort(net)[:-10].mean() * 100}
o["分年 中位/平均/笔数"] = {y: [round(float(np.median(net[yr == y])) * 100, 1), round(float(net[yr == y].mean()) * 100, 1), int((yr == y).sum())] for y in np.unique(yr)}
up = A[:, 4]; o["持有期最高涨幅"] = {"涨60%以上": int((up >= 1.6).sum()), "翻倍以上": int((up >= 2).sum()), "3倍以上": int((up >= 3).sum()), "5倍以上": int((up >= 5).sum()), "最大倍数": float(up.max()), "前10": [(X.base[rows[i][0]], round(float(up[i]), 1)) for i in np.argsort(-up)[:10]], "逐仓2倍会爆(涨40%)%": float((up >= 1.4).mean() * 100), "逐仓3倍会爆(涨25%)%": float((up >= 1.25).mean() * 100)}
# 周龄：每周相对篮子的对数收益，截面平均和中位
wk = {}
for j, t, x in E:
    bj, bw = W[t // 24]
    for w in range(8):
        a, b = t + 168 * w, min(t + 168 * (w + 1), x, X.last[j], X.C.shape[0] - 1)
        if b - a < 168: break
        wk.setdefault(w, []).append((X.C[b, j] / X.C[a, j] - 1) - float((bw * np.array([ff(q, b) / ff(q, a) - 1 for q in bj])).sum()))
o["进场后第几周 相对篮子 中位/平均%"] = {w + 1: [round(float(np.median(v)) * 100, 2), round(float(np.mean(v)) * 100, 2), len(v)] for w, v in wk.items()}
# 账户口径：单币对净值的影响
top = np.argsort(tot)[:4]; R = sim(X, E, BASE | dict(track=top)); s = 24 * BASE["start"]; ex = {}
for i, j in enumerate(top):
    v = np.nan_to_num(np.diff(R["TR"][s:, i], prepend=0.)); v24 = np.convolve(v, np.ones(24), "valid"); v168 = np.convolve(v, np.ones(168), "valid"); ex[str(X.base[j])] = {"空头腿合计%": round(float(z["cr"][j]) * 100, 1), "最差24小时%": round(float(v24.min()) * 100, 1), "最差7天%": round(float(v168.min()) * 100, 1), "起": str(T0 + timedelta(hours=int(s + v168.argmin())))[:10], "占净值最高%": round(float(R["NT"][:, j].max()) * 100, 1)}
o["最亏的币"] = ex; eq = np.r_[1., z["eq"]]; pk = np.maximum.accumulate(eq); i = int((1 - eq / pk).argmax()); k = int(eq[:i + 1].argmax()); o["回撤"] = {"高点": str(T0 + timedelta(hours=s + k))[:10], "低点": str(T0 + timedelta(hours=s + i))[:10], "幅度": float(1 - eq[i] / eq[k])}
days = eq[::24]; dr = days[1:] / days[:-1] - 1; w = np.argsort(dr)[:5]; o["最差5天"] = [(str(T0 + timedelta(days=BASE["start"] + int(q)))[:10], round(float(dr[q]) * 100, 1)) for q in w]
o["去掉最亏2个币后账户合计贡献%"] = float((tot.sum() - np.sort(tot)[:2].sum()) * 100); o["各币贡献合计%"] = float(tot.sum() * 100)
b = np.asarray(X.C[s - 1::24, X.btc], float); br = b[1:] / b[:-1] - 1; n = min(len(br), len(dr)); o["对BTC日收益 beta/相关"] = [float(np.polyfit(br[:n], dr[:n], 1)[0]), float(np.corrcoef(br[:n], dr[:n])[0, 1])]
gs = z["gs"][::24]; ys = np.array([(T0 + timedelta(days=BASE["start"] + q)).year for q in range(len(gs))]); o["平均空头敞口分年"] = {int(y): round(float(gs[ys == y].mean()), 2) for y in np.unique(ys)}
print(json.dumps(o, ensure_ascii=False, indent=0, default=lambda v: v.item() if hasattr(v, "item") else str(v))); trials.record(EXP, variant="拆解", params={}, metrics=json.loads(json.dumps(o, default=lambda v: v.item() if hasattr(v, "item") else str(v))), sample="in_sample", note="只解释不判定")
