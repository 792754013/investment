"""D61 事后补充：老币对照的每币一笔分布（和新币同口径）；主口径月均收益的置信区间；网格汇总。只解释。复核前的旧篮子（hx=False），修正后的数在 r129_new_perp_fix.py。"""
import csv
import json
import warnings

import numpy as np
from r129_new_perp_short import BASE, EXP, ROOT, D, basket, events, match

from lab import trials
from lab.paths import RESEARCH_ROOT

warnings.simplefilter("ignore"); X = D(); BASE = BASE | dict(hx=False); E = events(X, BASE); W = {}


def per(E):
    r = []
    for j, t, x in E:
        x = min(x, X.last[j] + 1, X.C.shape[0] - 1); d = t // 24
        if d not in W: W[d] = basket(X, d, BASE, "vw")
        bj, bw = W[d]; p0 = float(X.X[t, j]); C = np.asarray(X.C[t:x, j], float); b1 = np.array([X.C[min(x - 1, X.last[q]), q] for q in bj], float); r.append((1 - C[-1] / p0, float((bw * (b1 / np.asarray(X.C[t, bj], float) - 1)).sum()), float((np.asarray(X.F[t + 1:x, j], float) * C[:-1] / p0).sum()), C.max() / p0))
    a = np.array(r); n = a[:, 0] + a[:, 1] + a[:, 2] - .006; return {"中位%": np.median(n) * 100, "平均%": n.mean() * 100, "胜率%": (n > 0).mean() * 100, "币价跌幅中位%": np.median(a[:, 0]) * 100, "最差%": n.min() * 100, "翻倍以上%": (a[:, 3] >= 2).mean() * 100}


o = {"新币": per(E)}; q = [per(match(X, E, s)) for s in range(5)]; o["老币（5 组平均）"] = {k: float(np.mean([z[k] for z in q])) for k in q[0]}
dr = np.load(ROOT / "d61_main.npz")["dr"]; rng = np.random.default_rng(0); n = len(dr); ix = (rng.integers(0, n - 30, (5000, n // 30))[:, :, None] + np.arange(30)).reshape(5000, -1); o["年化算术均值% 点估计和90%区间"] = [dr.mean() * 36500, *np.percentile(dr[ix].mean(1) * 36500, [5, 95])]
R = [r for r in csv.DictReader(open(RESEARCH_ROOT / "trials.csv", encoding="utf-8")) if r["experiment"] == EXP]; skip = {"plan", "主口径", "去掉最赚10个币", "OKX同规则", "进21出30", "老币对照20组", "拆解", "事后补充"}; M = {r["variant"]: json.loads(r["metrics"]) for r in R if r["variant"] not in skip}
o["网格"] = {"有效配置": len(M), "年化为正": sum(m["年化"] > 0 for m in M.values()), "年化中位": float(np.median([m["年化"] for m in M.values()])), "年化最高": max((m["年化"], k) for k, m in M.items()), "回撤最小": min((m["回撤"], k) for k, m in M.items()), "回撤<=25%": sum(m["回撤"] <= .25 for m in M.values()), "p最小": min((m["p"], k) for k, m in M.items())}
trials.record(EXP, variant="事后补充", params={}, metrics=o, sample="in_sample", note="事后：看过主口径后加做，只解释"); print(json.dumps(o, ensure_ascii=False, indent=0, default=float)); print("试验行数", trials.count(EXP))
