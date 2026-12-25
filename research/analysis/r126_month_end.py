"""D37 月末股债再平衡（论文复现）和 D40 美债月末买盘。方案 docs/research/deep10/D37-plan.md（先登记后计算）。

用法：.venv/Scripts/python.exe research/analysis/r126_month_end.py d37 | reg | event | d40
输出打印并记入 research/trials.csv（deep10_d37、deep10_d40）。
"""
import sys

import numpy as np

from lab import trials
from r126_month_end_core import DELTAS, calendar, load, ret, threshold

D = load()
TS, YM, R, LAST, FIRST = D["ts"], D["ym"], D["R"], D["last"], D["first"]
N = len(TS)
YEAR = TS.astype("datetime64[Y]").astype(int) + 1970
RS, RB, RT = (np.nan_to_num(R[k]) for k in ("SPY", "B10", "B20"))
START = np.datetime64("2000-01-01")
SEG = {"全样本": TS >= START, "2000-2012": (YEAR >= 2000) & (YEAR <= 2012), "2013-2022": (YEAR >= 2013) & (YEAR <= 2022),
       "2023起": YEAR >= 2023}
FUND = 0.5e-4
CAP = 300_000


def boot_p(x, block=3, n=10_000, seed=0):
    """单侧 p：按 block 期一块重抽样，均值 ≤ 0 的比例（把样本均值移到 0 后，重抽样均值 ≥ 样本均值的比例）。"""
    x = np.asarray(x, float); T = len(x); m = x.mean(); z = x - m
    rng = np.random.default_rng(seed); k = int(np.ceil(T / block))
    st = rng.integers(0, T, (n, k))
    idx = ((st[:, :, None] + np.arange(block)) % T).reshape(n, -1)[:, :T]
    return float(((z[idx].mean(1) >= m).sum() + 1) / (n + 1))


def cal_leg(cal, win=5, rev=True):
    """论文第 4 节的 C(t)：最后 win 天 sign(-Cal)；次月首日 sign(Cal(倒数第 4 天))。"""
    c = np.where(LAST <= win, np.sign(-cal), 0.0)
    if rev:
        i = np.where(FIRST == 1)[0]
        i = i[i >= 4]
        c[i] = np.sign(cal[i - 4])
    return c


def run(w, rs, rb, cs=5e-4, cb=1e-4, fund=FUND, mask=None):
    """w[t] 在 t 收盘建仓，赚 t+1 的 rs-rb。返回按 t+1 记账的毛、净、换手（一边名义）。"""
    p = np.r_[0.0, w[:-1]]  # 当天持有的仓位
    q = np.r_[0.0, p[:-1]]
    turn = np.abs(p - q)  # 前一天收盘的调仓量，记到当天
    g = p * (rs - rb)
    net = g - turn * (cs + cb) - np.abs(p) * fund
    if mask is not None:
        g, net, turn = np.where(mask, g, 0), np.where(mask, net, 0), np.where(mask, turn, 0)
    return g, net, turn, p


def stats(g, net, turn, m, ann=252, p=True):
    y = m.sum() / ann
    mon = np.array([net[m & (YM == k)].sum() for k in np.unique(YM[m])])
    c = np.cumsum(net[m]); dd = float((np.maximum.accumulate(np.r_[0, c]) - np.r_[0, c]).max())
    out = {"毛年化%": g[m].sum() / y * 100, "净年化%": net[m].sum() / y * 100,
           "毛夏普": g[m].mean() / g[m].std() * ann ** .5, "净夏普": net[m].mean() / net[m].std() * ann ** .5,
           "波动%": net[m].std() * ann ** .5 * 100, "单利回撤%": dd * 100, "年往返": turn[m].sum() / 2 / y,
           "单次毛bp": g[m].sum() / max(turn[m].sum() / 2, 1e-9) * 1e4, "月数": len(mon)}
    if p:
        out["p"] = boot_p(mon)
    return {k: round(float(v), 4) for k, v in out.items()}


def report(name, w, rs=RS, rb=RB, rec=True, note="", **kw):
    g, net, turn, p = run(w, rs, rb, **kw)
    res = {s: stats(g, net, turn, m) for s, m in SEG.items()}
    print(f"\n## {name}")
    for s, r in res.items():
        print(f"  {s:10} " + "  ".join(f"{k} {v:.2f}" if k != "p" else f"p {v:.4f}" for k, v in r.items()))
    if rec:
        trials.record("deep10_d37", variant=name, params={"cost": {k: v for k, v in kw.items() if k != "mask"}, "note": note},
                      metrics=res, sample="in_sample", note=note)
    return g, net, turn, p


def signals(target=0.6, deltas=DELTAS, mode="same", rb=RB, rs=RS):
    return threshold(rs, rb, deltas, mode, target).mean(0), calendar(rs, rb, LAST, mode, target)


def conc(net, m):
    yr = {int(y): net[m & (YEAR == y)].sum() * 100 for y in np.unique(YEAR[m])}
    ms = np.unique(YM[m]); mon = np.array([net[m & (YM == k)].sum() for k in ms]) * 100
    best = max(yr, key=yr.get); ny = m.sum() / 252
    o = np.argsort(-mon)
    return {"分年%": {k: round(v, 1) for k, v in yr.items()}, "正年占比": round(np.mean([v > 0 for v in yr.values()]), 2),
            "最好年": best, "去最好年后年化%": round((sum(yr.values()) - yr[best]) / (ny - 1), 2),
            "去最好5月后年化%": round((mon.sum() - mon[o[:5]].sum()) / ny, 2),
            "最好5月": [(str(ms[i]), round(mon[i], 1)) for i in o[:5]], "最差5月": [(str(ms[i]), round(mon[i], 1)) for i in o[-5:]]}


def d37():
    thr, cal = signals()
    T, C = -thr / 0.015, cal_leg(cal)
    W = (T + C) / 2
    g, net, turn, p = report("主口径", W, note="论文第4节；股票腿5bp债券腿1bp资金费0.5bp/天")
    c = conc(net, SEG["全样本"]); print(c)
    print("净|W| 均值/中位/最大", np.abs(W[SEG['全样本']]).mean().round(3), np.median(np.abs(W[SEG['全样本']])).round(3), np.abs(W[SEG['全样本']]).max().round(2),
          "空头占比", (W[SEG['全样本']] < 0).mean().round(2))
    trials.record("deep10_d37", variant="主口径_集中度", params={}, metrics=c, sample="in_sample")
    m = SEG["2023起"] & (TS >= np.datetime64("2023-03-20"))
    print("论文样本外 2023-03-20 起", stats(g, net, turn, m)); m = TS >= np.datetime64("2025-04-01")
    print("论文公开后 2025-04 起", stats(g, net, turn, m, p=False))
    m = (TS >= np.datetime64("1997-09-10")) & (TS <= np.datetime64("2023-03-17")); print("论文样本期复现", stats(g, net, turn, m))
    # 1 成本
    report("成本0", W, cs=0, cb=0, fund=0)
    report("成本两腿1bp", W, cs=1e-4, cb=1e-4)
    report("成本两腿5bp", W, cs=5e-4, cb=5e-4)
    report("成本10+2bp", W, cs=1e-3, cb=2e-4)
    # 2 只做股票腿
    RF = np.nan_to_num(R["RF"])
    report("只股票腿", W, RS, RF, cb=0)
    # 3 次日开盘
    so = ret(D["w"]["SPY_o"].to_numpy().astype(float)); bo = ret(D["w"]["IEF_o"].to_numpy().astype(float))
    # 收盘 t 的信号 → t+1 开盘进、t+2 开盘出；IEF 上市前没有开盘价，用收盘口径的换算值
    bo = np.where(np.isnan(bo), RB, bo)
    report("次日开盘成交", np.r_[0.0, W[:-1]], np.nan_to_num(so), bo, note="收益=开盘到开盘")
    # 4 拆开
    report("只日历", C); report("只阈值", T)
    # 5 窗口
    for k in (3, 4, 6, 7):
        report(f"只日历_窗口{k}", cal_leg(cal, k))
    # 6 去掉反转
    report("无反转仓", (T + cal_leg(cal, rev=False)) / 2); report("只日历_无反转", cal_leg(cal, rev=False))
    # 7 目标权重（信号按 q(1-q)/0.24 缩放，保持风险相同）
    for q in (.5, .7, .8):
        t2, c2 = signals(target=q); k = q * (1 - q) / .24
        report(f"目标{int(q*100)}", (-t2 / .015 / k + cal_leg(c2)) / 2)
    # 8 δ
    for nm, dl in (("0-2", DELTAS[:21]), ("1", DELTAS[10:11]), ("2", DELTAS[20:21])):
        t2, _ = signals(deltas=dl); report(f"δ{nm}", (-t2 / .015 + C) / 2)
    # 9 字面写法
    t2, c2 = signals(mode="lit"); report("附录B字面", (-t2 / .015 + cal_leg(c2)) / 2)
    # 10 TLT
    report("债券腿TLT", W, RS, RT)
    # 11 上限
    g, net, turn, p = report("权重上限1", np.clip(W, -1, 1)); print(conc(net, SEG["全样本"]))
    # 12 ES/ZN
    es, zn = np.nan_to_num(R["ES_F"]), np.nan_to_num(R["ZN_F"]); t2, c2 = signals(rs=es, rb=zn)
    report("ES_ZN连续合约", (-t2 / .015 + cal_leg(c2)) / 2, es, zn)
    # 13 5 日反转
    xa = RS - RB; x5 = np.convolve(xa, np.ones(5))[:N]
    report("对照_5日反转", -.24 * x5 / .015)
    # 14 提案版
    w = np.where(LAST <= 5, -cal / .015, 0.0); prev = np.zeros(N); v = 0.0
    for t in range(N):
        if LAST[t] == 1:
            v = cal[t]
        prev[t] = v
    # 月末收盘到次月第 5 天收盘反向：在 LAST==1 收盘起换成反向仓，持有到 FIRST==5
    w = np.where((LAST == 1) | (FIRST <= 4), prev / .015, np.where((LAST <= 5) & (LAST >= 2), -cal / .015, 0.0))
    report("提案版", w)
    # 15 去掉危机
    ex = ~(((TS >= np.datetime64("2008-09-01")) & (TS < np.datetime64("2009-04-01"))) | (YM == np.datetime64("2020-03")))
    report("去掉两次危机", W, mask=ex)


def ols(X, y):
    X = np.column_stack([np.ones(len(y)), *X]); b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b; XtX = np.linalg.inv(X.T @ X); V = XtX @ (X.T * e ** 2) @ X @ XtX * len(y) / (len(y) - X.shape[1])
    return b, np.sqrt(np.diag(V))


def reg():
    thr, cal = signals(); xa = RS - RB
    mom = np.mean([np.sign(np.convolve(xa, np.ones(k))[:N]) for k in (*range(11, 21), 21, 42, 63, 126, 252)], axis=0)
    wk = (LAST <= 5).astype(float)
    segs = {"论文期1997-09~2023-03": (TS >= np.datetime64("1997-09-10")) & (TS <= np.datetime64("2023-03-17")), **SEG,
            "2023-03-20起": TS >= np.datetime64("2023-03-20")}
    out = {}
    for s, m in segs.items():
        i = np.where(m)[0]; i = i[i + 1 < N]
        for ctl in (0, 1):
            X = [thr[i], cal[i] * wk[i], wk[i], xa[i]] + ([mom[i]] if ctl else [])
            b, se = ols(X, xa[i + 1]); bs, ses = ols(X, RS[i + 1]); bb, seb = ols(X, RB[i + 1])
            out[f"{s}|动量{ctl}"] = {"阈值": [b[1], b[1] / se[1]], "日历x最后5天": [b[2], b[2] / se[2]],
                                     "股票腿": [bs[1], bs[1] / ses[1], bs[2], bs[2] / ses[2]], "债券腿": [bb[1], bb[1] / seb[1], bb[2], bb[2] / seb[2]],
                                     "1sd阈值bp": b[1] * thr[i].std() * 1e4, "1sd日历bp": b[2] * cal[i][wk[i] > 0].std() * 1e4, "n": len(i)}
    for k, v in out.items():
        v = {a: [round(float(q), 3) for q in x] if isinstance(x, list) else round(float(x), 2) for a, x in v.items()}; out[k] = v; print(k, v)
    trials.record("deep10_d37", variant="论文回归", params={"SE": "HC1"}, metrics=out, sample="in_sample")
    hz = {}
    for s in ("论文期1997-09~2023-03", "2023起", "全样本"):
        m = segs[s]; rows = []
        for h in range(1, 16):
            i = np.where(m)[0]; i = i[i + h < N]
            b, se = ols([thr[i], cal[i] * wk[i], wk[i], xa[i]], xa[i + h]); rows.append([round(float(b[1]), 3), round(float(b[1] / se[1]), 1), round(float(b[2]), 3), round(float(b[2] / se[2]), 1)])
        hz[s] = rows; print(s, "第h天系数[阈值,t,日历,t]"); [print("  ", h + 1, r) for h, r in enumerate(rows)]
    trials.record("deep10_d37", variant="第1到15天系数", params={}, metrics=hz, sample="in_sample")


def event():
    """按月末事件记一笔：日历信号满权重，顺势段（最后 5 天信号 → 5 个次日）和反转段（1 天）。"""
    _, cal = signals(); C = cal_leg(cal); xa = RS - RB
    out = {}
    e = []
    for k in np.unique(YM[TS >= START]):
        i = np.where((YM == k) & (LAST <= 5))[0]; i = i[i + 1 < N]
        if len(i) == 0:
            continue
        a = (C[i] * xa[i + 1]).sum(); j = i[-1] + 1; rev = C[j] * xa[j + 1] if (LAST[i[-1]] == 1 and j + 1 < N) else 0.0
        flips = (np.abs(np.diff(C[i])) > 0).sum()
        e.append((k, a, rev, flips, cal[i[0]], (C[i[:-1]] * xa[i[:-1] + 1]).sum()))
    ks = np.array([x[0] for x in e]); yr = ks.astype("datetime64[Y]").astype(int) + 1970
    A = np.array([x[1:] for x in e], float)
    big = np.abs(A[:, 3]) > np.median(np.abs(A[:, 3]))
    segs = {"全样本": yr > 0, "2000-2012": yr <= 2012, "2013-2022": (yr > 2012) & (yr < 2023), "2023起": yr >= 2023,
            "股票偏多(做空)": A[:, 3] > 0, "股票偏少(做多)": A[:, 3] < 0, "偏离大的一半": big, "偏离小的一半": ~big}
    for s, m in segs.items():
        for nm, c in (("月末段5天", 0), ("月末段只到最后一天", 4), ("反转段1天", 1)):
            x = A[m, c] * 1e4; sx = np.sort(x)
            out[f"{s}|{nm}"] = r = {"笔": int(m.sum()), "均值bp": x.mean(), "中位bp": np.median(x), "sd": x.std(), "胜率": (x > 0).mean(), "p": boot_p(x),
                                "去最好5笔均值bp": sx[:-5].mean(), "最差": sx[0], "平均翻向次数": A[m, 2].mean()}
            r = {a: round(float(b), 3) for a, b in r.items()}; out[f"{s}|{nm}"] = r; print(s, nm, r)
    trials.record("deep10_d37", variant="日历信号按事件", params={}, metrics=out, sample="in_sample")


def d40():
    RF = np.nan_to_num(R["RF"]); so = {k: ret(D["w"][k + "_o"].to_numpy().astype(float)) for k in ("IEF", "TLT")}
    months = np.unique(YM[TS >= START]); yr = months.astype("datetime64[Y]").astype(int) + 1970
    mo = months.astype("datetime64[M]").astype(int) % 12 + 1
    segs = {"全样本": yr > 0, "2000-2012": yr <= 2012, "2013-2022": (yr > 2012) & (yr < 2023), "2023起": yr >= 2023, "2019起(论文样本外)": yr >= 2019}

    def trades(r, k, shift=0):
        x = r - RF; o = np.full(len(months), np.nan)
        for a, m in enumerate(months):
            i = np.where((YM == m) & (LAST <= k))[0] + shift
            i = i[i < N]
            if len(i) == k and not np.isnan(x[i]).any():
                o[a] = x[i].sum()
        return o

    def rep(name, x, cost, sub=None, rec=True, base=None):
        out = {}
        for s, m in segs.items():
            m = m & ~np.isnan(x) & (True if sub is None else sub)
            if m.sum() < 5:
                continue
            g = x[m] * 1e4; n = g - cost - (0 if base is None else base[s]); sx = np.sort(n); y = yr[m]
            by = {int(q): n[y == q].sum() for q in np.unique(y)}; best = max(by, key=by.get)
            per = len(n) / max(len(by), 1)
            out[s] = {"笔": int(m.sum()), "毛bp": g.mean(), "净bp": n.mean(), "sd": n.std(), "胜率": (n > 0).mean(), "夏普": n.mean() / n.std() * 12 ** .5,
                      "p": boot_p(n), "去最好5笔": sx[:-5].mean(), "去最好年": n[y != best].mean() if len(by) > 1 else np.nan, "正年": np.mean([v > 0 for v in by.values()]),
                      "最差": sx[0], "年净%": n.mean() * per / 100}
            out[s] = {a: round(float(b), 3) for a, b in out[s].items()}
        print("\n##", name)
        for s, v in out.items():
            print("  ", s, v)
        if rec:
            trials.record("deep10_d40", variant=name, params={"cost_bp": cost}, metrics=out, sample="in_sample")
        return out

    main = trades(R["B20"], 3)
    rep("主口径_TLT最后3天_往返10bp", main, 10)
    m = ~np.isnan(main); by = {int(q): round(main[(yr == q) & m].sum() * 100 - .1 * ((yr == q) & m).sum(), 1) for q in np.unique(yr)}
    print("分年净%", by); trials.record("deep10_d40", variant="主口径_分年", params={}, metrics=by, sample="in_sample")
    for c in (0, 3, 20):
        rep(f"TLT3天_往返{c}bp", main, c)
    print("\n### 天数网格（毛 bp / p / 2023起毛）")
    grid = {}
    for nm in ("B20", "B10"):
        for k in range(1, 11):
            x = trades(R[nm], k)
            grid[f"{nm}|{k}"] = r = [round(float(v), 4) for v in (np.nanmean(x) * 1e4, boot_p(x[~np.isnan(x)]), *[np.nanmean(x[s]) * 1e4 for s in list(segs.values())[1:]])]
            trials.record("deep10_d40", variant=f"{nm}_最后{k}天_毛", params={"k": k}, metrics={"[全样本毛bp,p,2000-12,2013-22,2023起,2019起]": r}, sample="in_sample")
            print(nm, k, r)
    rep("EDV3天_往返10bp", trades(np.r_[np.nan, ret(D["w"]["EDV"].to_numpy().astype(float))[1:]], 3), 10)
    rep("TLT3天_次日开盘", trades(so["TLT"], 3, shift=1), 10)
    rep("再融资月", main, 10, np.isin(mo, (2, 5, 8, 11))); rep("非再融资月", main, 10, ~np.isin(mo, (2, 5, 8, 11)))
    rep("季末月", main, 10, mo % 3 == 0); rep("非季末月", main, 10, mo % 3 != 0)
    x = R["B20"] - RF
    base = {}
    for s, m in segs.items():
        ok = np.isin(YM, months[m]) & ~np.isnan(x); base[s] = np.nanmean(x[ok]) * 3 * 1e4
    print("所有日子 3 天平均 bp", {k: round(float(v), 1) for k, v in base.items()})
    rep("TLT3天_减所有日子平均_毛", main, 0, base=base)
    # 和 D37 的关系
    _, cal = signals(); idx = np.array([np.where((YM == k) & (LAST == 4))[0][0] for k in months])
    c4 = cal[idx]; ok = ~np.isnan(main); print("与月末日历信号相关", np.corrcoef(c4[ok], main[ok])[0, 1].round(3))
    rep("股票偏多的月", main, 10, c4 > 0); rep("股票偏少的月", main, 10, c4 < 0)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        print(f"\n######## {a}"); globals()[a]()
