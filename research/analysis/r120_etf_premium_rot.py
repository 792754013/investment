"""D35 同指数跨境 ETF 溢价轮动（方案 docs/research/deep10/D35-plan.md，先登记后计算）。

用法：.venv/Scripts/python.exe research/analysis/r120_etf_premium_rot.py main|grid|static|half|early|risk|line|placebo
"""
import sys

import numpy as np
import pandas as pd

from lab import lake, trials
from lab.metrics import block_bootstrap_p, by_year

EXP = "deep10_d35"
SPX3 = ["513500", "513650", "159655"]
MAIN = ("ndx", "spx3", "n225")
BASE = dict(win=60, x=0.015, lag=2, ex="open", cost=0.002, amt=1000.0, start="2023-07-03", end="2026-04-30")


def load():
    p = lake.scan("d10_etfprem_px").collect().to_pandas()
    n = lake.scan("d10_etfprem_nav").collect().to_pandas()
    h = lake.scan("d10_etfprem_halt").collect().to_pandas()
    cal = pd.DatetimeIndex([t.date() for t in lake.scan("trade_cal").collect().to_pandas()["ts"]])
    for d in (p, n, h):
        d["d"] = pd.to_datetime(d["ts"].dt.date)
    out = {}
    for g in ("ndx", "spx", "spx3", "n225", "hstech"):
        P = p[p.grp == g] if g != "spx3" else p[p.code.isin(SPX3)]
        N = n[n.grp == g] if g != "spx3" else n[n.code.isin(SPX3)]
        c = cal[(cal >= P.d.min()) & (cal <= "2026-04-30")]
        pv = {k: P.pivot(index="d", columns="code", values=k).reindex(c) for k in ("open", "close", "amt_wan")}
        codes = pv["close"].columns
        nav = N.pivot(index="d", columns="code", values="nav")[codes]
        ret = N.pivot(index="d", columns="code", values="ret")[codes]
        f = (1 + ret) / (nav / nav.shift())
        f = f.where((f - 1).abs() > 0.05, 1.0).fillna(1.0)  # 只认拆分；小偏差是净值取整
        F = f.cumprod().reindex(c.union(nav.index)).ffill().fillna(1.0)
        nav = (nav * f.cumprod()).reindex(c.union(nav.index)).ffill().reindex(c)
        Fp = F.reindex(c).shift(1).fillna(1.0)  # 场内价从次日起按新份额报价
        hal = pd.DataFrame(False, index=c, columns=codes)
        for code, d in h[h.code.isin(codes) & h.d.isin(c)][["code", "d"]].itertuples(index=False):
            hal.loc[d, code] = True
        out[g] = dict(cal=c, codes=list(codes), nav=nav, close=pv["close"] * Fp, open=pv["open"] * Fp, rawc=pv["close"], rawo=pv["open"],
                      amt=pv["amt_wan"], halt=hal, fp=Fp, us=g in ("ndx", "spx", "spx3"))
    return out


def signal(G, win, lag, **_):
    """相对溢价 s、调整后 a（都是 D 日收盘可知）。"""
    c = G["close"]
    s = np.log(c / G["nav"].shift(lag)).where(c.notna().cumsum() >= 20)
    s = s.where(c.notna())
    s = s.sub(s.median(axis=1), axis=0)
    prev = s.shift(1)
    if win:
        a = s - prev.rolling(win, min_periods=max(10, win * 2 // 3)).median()
    else:
        a = s.where(prev.notna().rolling(60, min_periods=1).sum() >= 40)
    return s, a


def prep(G, **k):
    s, a = signal(G, **k)
    el = a.notna() & (G["amt"].shift(0).rolling(20, min_periods=15).mean() >= k["amt"]) & G["close"].notna()
    c = G["close"].ffill()
    pc = G["close"].ffill().shift(1) / G["fp"]  # 前收盘换算到当天份额
    lo, hi = np.round(pc.values * 0.9, 3) + 1e-9, np.round(pc.values * 1.1, 3) - 1e-9
    return dict(s=s.values, a=a.values, el=el.values, cc=c.values, op=G["open"].values, has=G["close"].notna().values, halt=G["halt"].values,
                dn=G["rawo"].values <= lo, up=G["rawo"].values >= hi, dnc=G["rawc"].values <= lo, upc=G["rawc"].values >= hi,  # 开盘、收盘的跌停和涨停
                nav=G["nav"].values, cal=G["cal"], codes=G["codes"])


def bounds(Z, start, end):
    cal = Z["cal"]
    ok = np.flatnonzero((cal >= start) & (cal <= end) & (Z["el"].sum(1) >= 2))
    return ok[0], np.flatnonzero(cal <= end)[-1]


def run(Z, i0, i1, h0, x, ex, cost, reverse=False, rng=None, sched=None, cap=None, **_):
    """从第 i0 天收盘持有 h0 起跑，返回 i0+1..i1 的对数收益、每天收盘持仓、换仓列表。"""
    cc, op, el, a = Z["cc"], Z["op"], Z["el"], Z["a"]
    h, r, hold, sw = h0, np.zeros(i1 - i0), np.zeros(i1 - i0, int), []
    for t in range(i0, i1):
        tgt = -1
        if sched is not None:
            if t in sched:
                o = [j for j in np.flatnonzero(el[t]) if j != h and Z["has"][t + 1, j]]
                tgt = int(rng.choice(o)) if o else -1
        elif np.isfinite(a[t, h]) and Z["has"][t, h]:
            e = el[t].copy()
            if cap is not None:
                e &= cap[t]
            if e.any():
                v = np.where(e, a[t], np.nan)
                j = int(np.nanargmax(v) if reverse else np.nanargmin(v))
                if j != h and ((a[t, j] - a[t, h]) if reverse else (a[t, h] - a[t, j])) > x:
                    tgt = j
        n, full = t + 1, np.log(cc[t + 1] / cc[t])
        done = False
        if tgt >= 0:
            if ex == "same":  # 当日收盘就成交（乐观）；收盘跌停卖不出、涨停买不到
                if Z["dnc"][t, h] or Z["upc"][t, tgt]:
                    r[n - i0 - 1], hold[n - i0 - 1] = np.nan_to_num(full[h]), h
                    continue
                r[n - i0 - 1] = full[tgt] + np.log(1 - cost)
                sw.append((n, h, tgt, a[t, h] - a[t, tgt], t))
                h, done = tgt, True
            elif Z["has"][n, h] and Z["has"][n, tgt]:
                part = Z["halt"][n, h] or Z["halt"][n, tgt]
                if ex == "close" or part:
                    if not (Z["dnc"][n, h] or Z["upc"][n, tgt]):  # 复核后补：按收盘价成交也要查涨跌停
                        r[n - i0 - 1] = full[h] + np.log(1 - cost)
                        done = True
                elif not (Z["dn"][n, h] or Z["up"][n, tgt]):
                    r[n - i0 - 1] = np.log(op[n, h] / cc[t, h]) + np.log(cc[n, tgt] / op[n, tgt]) + np.log(1 - cost)
                    done = True
                if done:
                    sw.append((n, h, tgt, a[t, h] - a[t, tgt], t))
                    h = tgt
        if not done:
            r[n - i0 - 1] = np.nan_to_num(full[h])
        hold[n - i0 - 1] = h
    return r, hold, sw


def ew(Z, i0, i1):
    """每日等权（前一日可选的 ETF），与各只对数收益的平均。"""
    R = np.nan_to_num(np.exp(np.log(Z["cc"][i0 + 1:i1 + 1] / Z["cc"][i0:i1])) - 1)
    E = Z["el"][i0:i1].astype(float)
    k = E.sum(1)
    for t in range(len(k)):  # 当天没有可选的，沿用前一天名单
        if k[t] == 0:
            E[t] = E[t - 1]
    E = E / E.sum(1, keepdims=True)
    return np.log1p((R * E).sum(1)), (np.log1p(R) * E).sum(1), E


def group(G, detail=False, **kw):
    k = {**BASE, **kw}
    Z = prep(G, **k)
    if k.get("capv"):
        Z["cap"] = (level(G) <= k["capv"]).values
    i0, i1 = bounds(Z, k["start"], k["end"])
    b, b2, _ = ew(Z, i0, i1)
    st = np.flatnonzero(Z["el"][i0])
    ks = {q: k[q] for q in ("x", "ex", "cost")} | {"reverse": k.get("reverse", False), "cap": Z.get("cap")}
    runs = [run(Z, i0, i1, int(h), **ks) for h in st]
    R = np.array([r[0] for r in runs])
    d = Z["cal"][i0 + 1:i1 + 1]
    exc = pd.Series(R.mean(0) - b, index=d)
    # 一笔 = 从换入到下一次换出的持有段；多条路径合并，按权重
    sp, pair = {}, {}
    for r, hold, sw in runs:
        ed = [s[0] for s in sw] + [i1 + 1]
        for q, s in enumerate(sw):
            sl = slice(s[0] - i0 - 1, ed[q + 1] - i0 - 1)
            key = (Z["cal"][s[0]], Z["codes"][s[1]], Z["codes"][s[2]])
            old = np.log(Z["cc"][ed[q + 1] - 1, s[1]] / Z["cc"][s[0] - 1, s[1]])
            pair[key] = (float(r[sl].sum() - old), ed[q + 1] - s[0], float(s[3]), s[4])
            k2 = (Z["cal"][s[0]], Z["codes"][s[2]])
            sp[k2] = sp.get(k2, 0) + (r[sl] - b[sl]).sum() / len(runs)
    n_sw = np.mean([len(r[2]) for r in runs])
    o = dict(exc=exc, alt=pd.Series(R.mean(0) - b2, index=d), n_sw=n_sw, spells=sp, pair=pair, Z=Z, i0=i0, i1=i1, runs=runs, b=b, abs=pd.Series(R.mean(0), index=d), bs=pd.Series(b, index=d))
    return o


def ann(e):
    return float(np.mean(e) * 252)


def stats(e, block=20):
    e = pd.Series(e).dropna()
    return dict(ann=round(ann(e) * 100, 2), te=round(float(e.std() * np.sqrt(252)) * 100, 2), ir=round(float(e.mean() / e.std() * np.sqrt(252)), 2) if e.std() > 0 else None,
                p=round(block_bootstrap_p(e.values, np.zeros(len(e)), block), 4) if e.std() > 0 else 1.0, n=len(e), first=str(e.index[0].date()))


def combine(res, gs=MAIN, key="exc"):
    return pd.concat([res[g][key] for g in gs], axis=1).mean(axis=1)


def rec(var, params, metrics, note=""):
    trials.record(EXP, variant=var, params=params, metrics=metrics, sample="in_sample", note=note)


def level(G):
    """溢价水平：美股类用前一日净值，日经、恒生科技用当日净值；两边都已还原拆分。"""
    return G["close"] / G["nav"].shift(1 if G["us"] else 0) - 1


def main_():
    D = load()
    res = {g: group(D[g]) for g in ("ndx", "spx3", "spx", "n225", "hstech")}
    rows = {}
    for g, o in res.items():
        s = stats(o["exc"])
        pr = pd.Series({k: v[0] for k, v in o["pair"].items()})
        by = pr.groupby(level=0).mean()
        rows[g] = {**s, "对随机一只": round(ann(o["alt"]) * 100, 2), "换仓/年": round(o["n_sw"] / (s["n"] / 252), 1), "笔数": len(pr), "独立日": len(by), "每笔相对不换%": round(by.mean() * 100, 2),
                   "中位%": round(by.median() * 100, 2), "胜率": round((by > 0).mean(), 2), "t": round(by.mean() / by.std() * np.sqrt(len(by)), 2), "持有天中位": float(np.median([v[1] for v in o["pair"].values()])),
                   "策略年化%": round(ann(o["abs"]) * 100, 1), "等权年化%": round(ann(o["bs"]) * 100, 1)}
        for y, v in (o["exc"].groupby(o["exc"].index.year).sum() * 100).items():
            rows[g][str(y)] = round(v, 2)
        rec(f"主口径_{g}", BASE, rows[g])
    c = combine(res)
    s = stats(c)
    s["p60"] = round(block_bootstrap_p(c.values, np.zeros(len(c)), 60), 4)
    yr = c.groupby(c.index.year).sum()
    s |= {str(y): round(v * 100, 2) for y, v in yr.items()}
    s["去最好年"] = round(ann(c[c.index.year != yr.idxmax()]) * 100, 2)
    sp = sorted(((v / 3, g, *k) for g in MAIN for k, v in res[g]["spells"].items()), key=lambda z: -z[0])
    s["去最好5笔"] = round(ann(c) * 100 - sum(z[0] for z in sp[:5]) * 100 / (len(c) / 252), 2)
    s["对随机一只"] = round(ann(combine(res, key="alt")) * 100, 2)
    rec("主口径_合并", BASE | {"groups": MAIN}, s)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string())
    print("合并", s)
    print("最好 5 笔（对合并的贡献%）", [(round(z[0] * 100, 2), z[1], str(z[2].date()), z[3]) for z in sp[:5]])
    print("相关", pd.concat([res[g]["exc"].rename(g) for g in MAIN], axis=1).corr().round(2).to_dict())
    # 净值部分与溢价部分
    for g in ("ndx", "spx3", "spx", "n225", "hstech"):
        o = res[g]
        Z, i0, i1 = o["Z"], o["i0"], o["i1"]
        nr = np.nan_to_num(np.log(Z["nav"][i0 + 1:i1 + 1] / Z["nav"][i0:i1]))
        _, _, E = ew(Z, i0, i1)
        nv = np.mean([nr[np.arange(len(nr)), np.r_[h0[1][0], h0[1][:-1]]] for h0 in o["runs"]], 0) - (nr * E).sum(1)
        print(g, "净值部分年化%", round(ann(nv) * 100, 2), "溢价及成本部分%", round(ann(o["exc"]) * 100 - ann(nv) * 100, 2))


def grid():
    D = load()
    gs = ("ndx", "spx3", "spx", "n225", "hstech")

    def one(var, **kw):
        res = {g: group(D[g], **kw) for g in gs}
        m = {g: round(ann(res[g]["exc"]) * 100, 2) for g in gs}
        c = combine(res)
        m |= {"合并": round(ann(c) * 100, 2), "p": round(block_bootstrap_p(c.values, np.zeros(len(c)), 20, 2000), 4), "换仓/年": round(float(np.mean([res[g]["n_sw"] / len(res[g]["exc"]) * 252 for g in MAIN])), 1)}
        rec(var, {**BASE, **kw}, m)
        return {"口径": var, **m}

    rows = [one(f"网格_x{x * 100:g}_w{w}", x=x, win=w) for w in (0, 20, 60, 120, 250) for x in (0.01, 0.015, 0.02, 0.03)]
    T = pd.DataFrame(rows)
    print(T.to_string(index=False))
    print("合并为正", (T["合并"] > 0).sum(), "中位", T["合并"].median())
    rows = [one("净值D-1", lag=1), one("净值D-3", lag=3), one("次日收盘成交", ex="close"), one("当日收盘成交_乐观", ex="same"), one("成本0.1%", cost=0.001), one("成本0.4%", cost=0.004),
            one("成交额不限", amt=0.0), one("成交额5000万", amt=5000.0), one("反着做", reverse=True)]
    print(pd.DataFrame(rows).to_string(index=False))


def placebo(n=500):
    D = load()
    res = {g: group(D[g]) for g in MAIN}
    rng = np.random.default_rng(0)
    out = np.zeros((n, 3))
    for a, g in enumerate(MAIN):
        o = res[g]
        ks = {q: BASE[q] for q in ("x", "ex", "cost")}
        for q in range(n):
            r0 = o["runs"][q % len(o["runs"])]
            sched = {s[4] for s in r0[2]}
            r, _, _ = run(o["Z"], o["i0"], o["i1"], int(np.flatnonzero(o["Z"]["el"][o["i0"]])[q % len(o["runs"])]), rng=rng, sched=sched, **ks)
            out[q, a] = ann(r - o["b"])
    real = np.array([ann(res[g]["exc"]) for g in MAIN])
    m = {"真实": (real * 100).round(2).tolist(), "随机均值": (out.mean(0) * 100).round(2).tolist(), "随机95%": (np.quantile(out, .95, axis=0) * 100).round(2).tolist(),
         "p各组": ((out >= real).mean(0)).round(4).tolist(), "p合并": round(float((out.mean(1) >= real.mean()).mean()), 4)}
    rec("安慰剂_随机换仓", BASE | {"n": n}, m)
    print(m)


def early():
    D = load()
    for g, s, e in (("ndx", "2016-01-04", "2023-06-30"), ("n225", "2019-10-08", "2023-06-30"), ("hstech", "2021-09-01", "2023-06-30"), ("spx", "2022-10-10", "2023-06-30")):
        o = group(D[g], start=s, end=e)
        m = stats(o["exc"]) | {"换仓/年": round(o["n_sw"] / len(o["exc"]) * 252, 1)} | {str(y): round(v * 100, 2) for y, v in o["exc"].groupby(o["exc"].index.year).sum().items()}
        rec(f"更早_{g}", {**BASE, "start": s, "end": e}, m)
        print(g, m)


def static():
    """每月第一个交易日选当时最便宜（s 最低）的一只：拿着不动 对 从同一只开始轮动，12 个月。"""
    D = load()
    k = BASE
    for g in ("ndx", "spx3", "spx", "n225", "hstech"):
        Z = prep(D[g], **k)
        i0, i1 = bounds(Z, k["start"], k["end"])
        cal = Z["cal"]
        rows = []
        first = [i for i in range(i0, i1 - 120) if i == i0 or cal[i].month != cal[i - 1].month]
        for i in first:
            e = np.flatnonzero(Z["el"][i])
            if len(e) < 2:
                continue
            h = int(e[np.argmin(Z["s"][i, e])])
            j = min(i + 244, i1)
            b, _, _ = ew(Z, i, j)
            st = np.log(Z["cc"][j, h] / Z["cc"][i, h]) - b.sum()
            r, _, sw = run(Z, i, j, h, k["x"], k["ex"], k["cost"])
            # 起点单独选最便宜，但只在起点选：轮动再多赚多少
            rows.append((cal[i], (j - i) / 252, st, r.sum() - b.sum(), len(sw)))
        T = pd.DataFrame(rows, columns=["d", "yr", "st", "rot", "n"])
        m = {"起点数": len(T), "固定不动相对等权%/年": round((T.st / T.yr).mean() * 100, 2), "轮动相对等权%/年": round((T.rot / T.yr).mean() * 100, 2), "轮动相对固定%/年": round(((T.rot - T.st) / T.yr).mean() * 100, 2),
             "轮动胜固定的起点占比": round((T.rot > T.st).mean(), 2)}
        i = first[0]
        e = np.flatnonzero(Z["el"][i])
        h = int(e[np.argmin(Z["s"][i, e])])
        b, _, _ = ew(Z, i, i1)
        r, _, _ = run(Z, i, i1, h, k["x"], k["ex"], k["cost"])
        y = (i1 - i) / 252
        m |= {"期初那只": Z["codes"][h], "期初买入拿到底_固定%/年": round((np.log(Z["cc"][i1, h] / Z["cc"][i, h]) - b.sum()) / y * 100, 2), "同起点轮动%/年": round((r.sum() - b.sum()) / y * 100, 2)}
        rec(f"固定不动_{g}", {**k, "h": 244}, m)
        print(g, m)


def half():
    D = load()
    K = [0, 1, 2, 3, 5, 10, 20, 40, 60, 90, 120]
    allv = []
    for g in ("ndx", "spx3", "spx", "n225", "hstech"):
        Z = prep(D[g], **BASE)
        i0, i1 = bounds(Z, BASE["start"], BASE["end"])
        s, rows = Z["s"], []
        for t in range(i0, i1):
            v = np.where(Z["el"][t], Z["a"][t], np.nan)
            if np.isfinite(v).sum() < 2 or np.nanmax(v) - np.nanmin(v) < 0.015:
                continue
            hi, lo = int(np.nanargmax(v)), int(np.nanargmin(v))
            base = (s[t, hi] - v[hi]) - (s[t, lo] - v[lo])
            rows.append([s[t + q, hi] - s[t + q, lo] - base if t + q <= i1 else np.nan for q in range(121)])
        A = np.array(rows)
        m = np.nanmean(A, 0)
        hl = next((q for q in range(121) if m[q] <= m[0] / 2), None)
        full = A[~np.isnan(A[:, 60])] if len(A) else A
        d = {"信号日": len(A), "占比": round(len(A) / (i1 - i0), 2), "半衰期(交易日)": hl, **{f"+{q}": round(m[q] * 100, 2) for q in K}, "满60日样本": len(full)}
        rec(f"半衰期_{g}", BASE, d)
        print(g, d)
        if g in MAIN:
            allv.append(A)
    m = np.nanmean(np.vstack(allv), 0)
    print("三组合并半衰期", next((q for q in range(121) if m[q] <= m[0] / 2), None), [round(m[q] * 100, 2) for q in K])


def risk():
    """整组溢价塌掉、1% 线。"""
    D = load()
    for g in ("ndx", "spx3", "n225", "hstech"):
        L = level(D[g]).where(D[g]["close"].notna())
        el = L.where(L.notna().cumsum() >= 20)
        med = el.median(axis=1).dropna()
        med = med["2020-01":]
        print("==", g, "组内溢价中位 按年", (med.groupby(med.index.year).median() * 100).round(2).to_dict(), "最高", round(med.max() * 100, 1), str(med.idxmax().date()))
        o = {}
        for h in (5, 20, 60, 120):
            f = np.log((1 + med.shift(-h)) / (1 + med)).dropna()
            w = f.nsmallest(1)
            o[f"{h}日最坏"] = (round(w.iloc[0] * 100, 1), str(w.index[0].date()))
            for lo, hi in ((-1, .01), (.01, .03), (.03, .06), (.06, 1)):
                b = f[(med.reindex(f.index) > lo) & (med.reindex(f.index) <= hi)]
                o[f"{h}日_{lo * 100:g}~{hi * 100:g}%"] = (len(b), round(b.mean() * 100, 2) if len(b) else None, round(b.quantile(.05) * 100, 2) if len(b) else None)
        print("  起点溢价分档：(天数, 平均变化%, 5%分位%)", o)
        rec(f"整组溢价_{g}", {"start": "2020-01"}, {k: str(v) for k, v in o.items()})


def line():
    D = load()
    for g in ("ndx", "spx3", "n225", "hstech"):
        G = D[g]
        L = level(G).where(G["close"].notna())
        mn = L.min(axis=1)["2023-07":]
        ok = mn <= .01
        run_ = (~ok).astype(int).groupby(ok.cumsum()).sum()
        m = {"≤1%天数占比": round(ok.mean(), 2), **{str(y): round(v, 2) for y, v in ok.groupby(ok.index.year).mean().items()}, "最长连续等不到(交易日)": int(run_.max())}
        base, cap = group(G), group(G, capv=.01)
        Lv = L.reindex(columns=base["Z"]["codes"])
        tg = [Lv.loc[base["Z"]["cal"][v[3]], k[2]] for k, v in base["pair"].items()]
        m |= {"换仓目标≤1%占比": round(float(np.mean(np.array(tg) <= .01)), 2), "换仓目标溢价中位%": round(float(np.median(tg)) * 100, 2), "不限_超额%/年": round(ann(base["exc"]) * 100, 2),
              "只换到≤1%的_超额%/年": round(ann(cap["exc"]) * 100, 2), "只换到≤1%的_换仓/年": round(cap["n_sw"] / len(cap["exc"]) * 252, 1),
              "可买日的超额占全部": round(float(base["exc"][ok.reindex(base["exc"].index).fillna(False)].sum() / base["exc"].sum()), 2)}
        rec(f"1%线_{g}", BASE | {"capv": .01}, m)
        print(g, m)


if __name__ == "__main__":
    {"main": main_, "grid": grid, "placebo": placebo, "early": early, "static": static, "half": half, "risk": risk, "line": line}[sys.argv[1]]()
