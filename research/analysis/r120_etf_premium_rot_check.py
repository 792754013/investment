"""D35 自查：逐笔列出、用 Yahoo 日线核对成交价、从原始价手工重算每笔、更早纳指的稳健性（事后）、高溢价时段个数。"""
import sys

import httpx
import numpy as np
import pandas as pd

import r120_etf_premium_rot as R

D = R.load()
if sys.argv[1] == "trades":
    c = httpx.Client(headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    Y, tot = {}, []

    def yh(code):
        if code not in Y:
            j = c.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{code}.{'SS' if code[0] == '5' else 'SZ'}", params={"period1": 1688140800, "period2": 1777507200, "interval": "1d"}).json()["chart"]["result"][0]
            q = j["indicators"]["quote"][0]
            Y[code] = pd.DataFrame({"open": q["open"], "close": q["close"]}, index=(pd.to_datetime(j["timestamp"], unit="s") + pd.Timedelta(hours=8)).normalize())
        return Y[code]

    for g in R.MAIN:
        o, G = R.group(D[g]), D[g]
        L = R.level(G)
        for (d, a, b), (pnl, n, gap, t) in sorted(o["pair"].items()):
            i = G["cal"].get_loc(d)
            e = G["cal"][min(i + n - 1, len(G["cal"]) - 1)]
            hv = bool(G["halt"].loc[d, a] or G["halt"].loc[d, b])
            pa, pb = (G["rawc"] if hv else G["rawo"]).loc[d, [a, b]]
            hand = np.log(G["rawc"].loc[e, b] / pb) - np.log(G["rawc"].loc[e, a] / pa) + np.log(1 - .002)
            ya, yb = (yh(k)["close" if hv else "open"].get(d, np.nan) for k in (a, b))
            sd = G["cal"][t]
            tot.append(dict(g=g, 成交日=d.date(), 卖=a, 买=b, 停牌=hv, 差pct=round(gap * 100, 2), 卖出溢价=round(L.loc[sd, a] * 100, 1), 买入溢价=round(L.loc[sd, b] * 100, 1), 天数=n, 每笔pct=round(pnl * 100, 2), 手算=round(hand * 100, 2),
                            卖价差bp=round((ya / pa - 1) * 1e4, 1), 买价差bp=round((yb / pb - 1) * 1e4, 1)))
    T = pd.DataFrame(tot)
    print(T.to_string())
    print("手算最大差", (T["每笔pct"] - T["手算"]).abs().max())
elif sys.argv[1] == "yahoo":  # 全区间收盘、开盘对比
    c = httpx.Client(headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    for g in ("ndx", "spx", "n225"):
        for code in D[g]["codes"]:
            j = c.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{code}.{'SS' if code[0] == '5' else 'SZ'}", params={"period1": 1688140800, "period2": 1777507200, "interval": "1d"}).json()["chart"]["result"][0]
            q = j["indicators"]["quote"][0]
            y = pd.DataFrame({"open": q["open"], "close": q["close"]}, index=(pd.to_datetime(j["timestamp"], unit="s") + pd.Timedelta(hours=8)).normalize())
            for k, col in (("open", "rawo"), ("close", "rawc")):
                a = pd.concat([D[g][col][code], y[k]], axis=1).dropna()
                r = (a.iloc[:, 1] / a.iloc[:, 0] - 1).abs()
                if k == "open" or (r > .002).sum():
                    print(g, code, k, "天", len(r), "差>0.2%", int((r > .002).sum()), "最大%", round(r.max() * 100, 2), str(r.idxmax().date()))
elif sys.argv[1] == "early":
    rows = []
    for g, s in (("ndx", "2016-01-04"), ("n225", "2019-10-08")):
        for x in (.01, .015, .02, .03):
            for w in (0, 60, 120):
                o = R.group(D[g], start=s, end="2023-06-30", x=x, win=w)
                rows.append(dict(g=g, x=x, w=w, first=str(o["exc"].index[0].date()), ann=round(R.ann(o["exc"]) * 100, 2), sw=round(o["n_sw"], 1), **{str(y): round(v * 100, 1) for y, v in o["exc"].groupby(o["exc"].index.year).sum().items()}))
                R.rec(f"事后_更早_{g}_x{x * 100:g}_w{w}", {**R.BASE, "start": s, "end": "2023-06-30", "x": x, "win": w}, rows[-1], "事后：看过更早区间为负之后加做")
    print(pd.DataFrame(rows).to_string())
    o = R.group(D["ndx"], start="2016-01-04", end="2023-06-30")
    for k, v in sorted(o["pair"].items()):
        print(k[0].date(), k[1:], round(v[0] * 100, 2), v[1], round(v[2] * 100, 2))
elif sys.argv[1] == "epi":
    for g in ("ndx", "spx3", "n225"):
        m = R.level(D[g]).median(axis=1).dropna()["2020":]
        hi = m > .06
        k = (hi != hi.shift()).cumsum()[hi]
        ep = []
        for _, idx in k.groupby(k).groups.items():
            if ep and (idx[0] - ep[-1][1]).days <= 30:
                ep[-1][1] = idx[-1]
            else:
                ep.append([idx[0], idx[-1]])
        print(g, "溢价中位>6% 的独立时段(间隔 30 天内合并)", [(str(a.date()), str(b.date()), round(m[a:b].max() * 100, 1)) for a, b in ep])
elif sys.argv[1] == "post":  # 事后：标准误对块长的依赖、按独立成交日的 t、对固定持有某一只
    res = {g: R.group(D[g]) for g in R.MAIN}
    c = R.combine(res)
    rng, x, T, m = np.random.default_rng(1), c.values, len(c), {}
    for b in (1, 5, 20, 60, 120):
        idx = (rng.integers(0, T, (4000, T // b))[:, :, None] + np.arange(b)).reshape(4000, -1) % T
        v = x[idx].mean(1) * 25200
        m[f"块{b}"] = (round(float(v.std()), 2), round(float((v <= 0).mean()), 4))
    P = pd.concat([pd.Series({k: v[0] for k, v in res[g]["pair"].items()}).groupby(level=0).mean() for g in R.MAIN]).groupby(level=0).mean() * 100
    m |= {"独立成交日": len(P), "每笔均值%": round(P.mean(), 2), "t": round(P.mean() / P.std() * len(P) ** .5, 2), "去最好5笔均值%": round(P.sort_values()[:-5].mean(), 2), "累计回撤%": round(float((c.cumsum() - c.cumsum().cummax()).min()) * 100, 2)}
    for g in R.MAIN:
        o = res[g]
        Z, i0, i1 = o["Z"], o["i0"], o["i1"]
        m[f"{g}_比固定持有多%/年"] = {k: round(float(o["abs"].sum() - np.log(Z["cc"][i1, j] / Z["cc"][i0, j])) / (i1 - i0) * 25200, 1) for j, k in enumerate(Z["codes"]) if Z["has"][i0, j]}
    R.rec("事后_标准误与固定持有对照", R.BASE, m, "事后加做，只描述")
    print(m)
elif sys.argv[1] == "fix":  # 复核后修正：补收盘涨跌停检查后全部重算；和日志里原来那行一致的不重复登记，只登记变了的
    import csv
    import json

    old = {}
    for r in csv.reader(open("research/trials.csv", encoding="utf8")):
        if len(r) > 5 and r[1] == R.EXP and r[2] not in old:
            old[r[2]] = json.loads(r[5])
    same, diff, real = [], [], R.trials.record

    def rec(var, params, metrics, note=""):
        m = json.loads(json.dumps(metrics, ensure_ascii=False))
        if m == old.get(var):
            same.append(var)
            return
        diff.append(var)
        print("变了", var, {k: (old.get(var, {}).get(k), v) for k, v in m.items() if old.get(var, {}).get(k) != v})
        real(R.EXP, variant="修正_" + var, params=params, metrics=metrics, sample="in_sample", note="复核后修正：按收盘价成交时补查涨跌停")

    R.rec = rec
    for f in (R.main_, R.grid, R.early, R.static, R.line, R.placebo):
        f()
    for g, s in (("ndx", "2016-01-04"), ("n225", "2019-10-08")):  # 与 early 相同的 24 格，只比对年化
        for x in (.01, .015, .02, .03):
            for w in (0, 60, 120):
                v = f"事后_更早_{g}_x{x * 100:g}_w{w}"
                a = round(R.ann(R.group(D[g], start=s, end="2023-06-30", x=x, win=w)["exc"]) * 100, 2)
                same.append(v) if a == old[v]["ann"] else print("变了", v, old[v]["ann"], a)
    real(R.EXP, variant="修正_核对未变的格子", params=R.BASE, metrics={"未变": len(same), "变了": len(diff)}, sample="in_sample", note="复核后修正：" + "、".join(same))
    print("未变", len(same), same, "\n变了", len(diff), diff)
elif sys.argv[1] == "post2":  # 事后：固定期限、自相关、信号平移、去掉 2024 年、更早区间可选只数
    res = {g: R.group(D[g]) for g in R.MAIN}
    c = R.combine(res)
    m, e = {}, c.values - c.mean()
    m["自相关1~5"] = [round(float(e[q:] @ e[:-q] / (e @ e)), 2) for q in range(1, 6)]
    y = c[c.index.year != 2024]
    m["去2024"] = (round(R.ann(y) * 100, 2), round(R.block_bootstrap_p(y.values, np.zeros(len(y)), 20), 3))
    for H in (5, 10, 20, 40, 60):
        w = {}
        for g in R.MAIN:
            Z = res[g]["Z"]
            for (d, a, b), v in res[g]["pair"].items():
                n, h, j = v[3] + 1, Z["codes"].index(a), Z["codes"].index(b)
                if n + H - 1 < len(Z["cal"]):  # 成交日算第 1 天
                    q = Z["cc"] if Z["halt"][n, h] or Z["halt"][n, j] else Z["op"]
                    z = Z["cc"][n + H - 1]
                    w.setdefault(d, []).append(np.log(z[j] / q[n, j]) - np.log(z[h] / q[n, h]) - .002)
        v = np.array([np.mean(z) for z in w.values()]) * 100
        m[f"固定{H}日"] = dict(n=len(v), 均=round(v.mean(), 2), 胜率=round(float((v > 0).mean()), 2), t=round(v.mean() / v.std(ddof=1) * len(v) ** .5, 2))
    rng, K, out = np.random.default_rng(11), 400, []
    for g in R.MAIN:  # 信号整体平移若干天，可选名单、停牌、价格不动
        o = res[g]
        Z, i0, i1 = dict(o["Z"]), o["i0"], o["i1"]
        a0, el0, z = Z["a"], Z["el"], []
        for _ in range(K):
            a = a0.copy()
            a[i0:i1 + 1] = np.roll(a0[i0:i1 + 1], int(rng.integers(60, i1 + 1 - i0 - 60)), 0)
            a[~np.isfinite(a0)] = np.nan
            Z["a"], Z["el"] = a, el0 & np.isfinite(a)
            z.append(R.ann(np.mean([R.run(Z, i0, i1, int(h), .015, "open", .002)[0] for h in np.flatnonzero(el0[i0])], 0) - o["b"]))
        out.append(z)
    out, real = np.array(out).mean(0) * 100, np.mean([R.ann(res[g]["exc"]) for g in R.MAIN]) * 100
    m["平移400次"] = dict(真实=round(real, 2), 均值=round(out.mean(), 2), 标准差=round(out.std(), 2), 分位95=round(float(np.quantile(out, .95)), 2), p=round(float((1 + (out >= real).sum()) / (K + 1)), 4))
    for g, s in (("ndx", "2016-01-04"), ("n225", "2019-10-08"), ("hstech", "2021-09-01"), ("spx", "2022-10-10")):
        o = R.group(D[g], start=s, end="2023-06-30")
        k = o["Z"]["el"][o["i0"]:o["i1"]].sum(1)
        m[f"更早可选只数_{g}"] = dict(天数=len(k), 零只=int((k == 0).sum()), 一只=int((k == 1).sum()), 两只以上=int((k >= 2).sum()))
    R.rec("事后_复核补充", R.BASE | {"K": K}, m, "事后：复核后补的描述统计，固定期限、自相关、信号平移、更早可选只数")
    print(m)
