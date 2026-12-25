"""D19 国内商品期货多品种趋势（方案 docs/research/deep10/D19-plan.md）。

python research/analysis/r123_cnfut_trend.py check      只核对数据和路径，不算任何策略收益
python research/analysis/r123_cnfut_trend.py register   登记方案哈希
python research/analysis/r123_cnfut_trend.py run        主口径、对照、敏感性

做法：先为每个品种定出一条与持仓方向无关的合约路径（选主力、换月、能不能成交），
再逐日模拟；q 的形状是（品种, 路径数），随机方向对照和主策略走同一段代码。
"""

import hashlib
import json
import sys
from datetime import date, timedelta

import numpy as np
import polars as pl

from lab import lake, metrics, trials
from lab.paths import REPO_ROOT

EXP = "deep10_d19"
PLAN = REPO_ROOT / "docs/research/deep10/D19-plan.md"
OUT = REPO_ROOT / "data/raw/deep10_d19"  # 中间结果，不进 git
CAP, VOL_T, ANN = 300_000.0, 0.12, 244
START, MID = date(2008, 1, 1), date(2016, 1, 1)
BOND = ["TS", "TF", "T", "TL"]
SUCC = {"ME": "MA", "TC": "ZC", "RO": "OI", "WS": "WH", "WT": "PM", "ER": "RI", "FUOLD": "FU", "LR": "RI"}
SECT = {
    "黑色": "RB HC WR I J JM SF SM SS ZC TC", "有色": "CU BC AL AD AO PB ZN NI SN", "贵金属": "AU AG PT PD",
    "能化": "SC FU FUOLD LU BU PG TA PX PR PF EG EB BZ PL MA ME L V PP UR SA SH FG RU NR BR SP OP",
    "油脂油料": "A B M Y P OI RO RM RS PK", "农产": "C CS CF CY SR AP CJ JD LH RR JR LR PM RI WH WS WT ER LG FB BB",
    "新能源": "SI LC PS", "航运": "EC", "国债": "TS TF T TL",
}
SEC = {p: k for k, v in SECT.items() for p in v.split()}
FEE_FIX = {"ZC": (5e-4, 0.0), "WH": (3e-4, 0.0), "PM": (3e-4, 0.0)}  # 现行是限制性费率，不代表当年
FEE_FIX |= {o: FEE_FIX[n] for o, n in SUCC.items() if n in FEE_FIX}   # 复核后修正：老代码 TC、WS、WT 原来漏了
MARGIN_CAP = None   # 复核后修正：原来封顶 0.25，方案里没有写
TAG, NOTE = "修正后-", "复核后修正"


def spec() -> dict:
    s = {r["product"]: r for r in lake.scan("d10_cnfut_spec").collect().to_dicts()}
    for o, n in SUCC.items():
        if o not in s:
            s[o] = dict(s[n])
    s["LR"]["access"] = "直接"
    s["RO"]["tick"] = 2.0
    return s


def load_product(p: str, cal: np.ndarray) -> dict:
    """合约 × 日 的矩阵。"""
    code = "FU" if p == "FUOLD" else p
    d = (lake.scan("d10_cnfut_contract").filter(pl.col("product") == code)
         .select(pl.col("ts").dt.date().alias("d"), "contract", "open", "high", "low", "close", "settle", "volume",
                 "mult", "traded").collect())
    ym = pl.col("contract").str.slice(-4).cast(pl.Int32)
    if code == "FU":
        d = d.filter(ym < 1901 if p == "FUOLD" else ym >= 1901)
    cs = d.select("contract", ym.alias("ym"), "mult").unique("contract").sort("ym")
    ix = {c: i for i, c in enumerate(cs["contract"])}
    r = d["contract"].replace_strict(ix, return_dtype=pl.Int32).to_numpy()
    c = np.searchsorted(cal, d["d"].to_numpy())
    m = {}
    tr = d["traded"].to_numpy()
    for k in ("open", "high", "low", "close", "settle"):
        a = np.full((len(ix), len(cal)), np.nan)
        v = d[k].cast(pl.Float64).to_numpy().copy()
        v[~(v > 0)] = np.nan
        if k != "settle":
            v[~tr] = np.nan
        a[r, c] = v
        m[k] = a
    a = np.zeros((len(ix), len(cal)))
    a[r, c] = np.where(tr, d["volume"].fill_null(0).to_numpy(), 0)
    m["vol"] = a
    m["ym"] = cs["ym"].to_numpy()
    m["mult"] = cs["mult"].to_numpy()
    return m


def path(p: str, m: dict, cal: np.ndarray) -> dict:
    """逐日合约路径。换月在开盘做；当天合约只由前一日成交量决定；只往后换；交割月 1 日前 15 天必须换完。"""
    nC, T = m["close"].shape
    deliv = np.array([np.datetime64(f"{2000 + y // 100}-{y % 100:02d}-01") for y in m["ym"]])
    cut = deliv - np.timedelta64(15, "D")
    O = {k: np.zeros(T) for k in ("on", "id", "mult0", "mult1", "op", "cl", "oldop", "vol", "ret")}
    F = {k: np.zeros(T, bool) for k in ("have", "trade", "roll", "nobuy", "nosell", "late")}
    con = np.full(T, -1)
    cur, mark, seen = -1, np.nan, 0
    last = np.full(nC, np.nan)   # 每个合约最近收盘
    ref = np.full(nC, np.nan)    # 涨跌停参照：前结算，没有就用前收盘

    def lock(i, t):
        o, h, lo = m["open"][i, t], m["high"][i, t], m["low"][i, t]
        x = o / ref[i] - 1
        one = h == lo
        return (x >= 0.02 and one) or (x >= 0.035 and o >= h), (x <= -0.02 and one) or (x <= -0.035 and o <= lo)

    for t in range(T):
        dead = False
        if t:
            v = np.where(cut > cal[t], m["vol"][:, t - 1], 0)
            if cur >= 0:   # 只往后换；换错到远月时，较近合约的量超过 3 倍才允许换回
                near = m["ym"] < m["ym"][cur]
                v[near & (v <= 3 * m["vol"][cur, t - 1])] = 0
            cand = int(v.argmax()) if v.max() > 0 else cur
            new = cur
            if cand != cur and np.isfinite(m["open"][cand, t]) and np.isfinite(last[cand]):
                if cur < 0:
                    new = cand
                elif np.isfinite(m["open"][cur, t]) and not any(lock(cand, t)) and not any(lock(cur, t)):
                    new = cand
                elif t - seen >= 10:   # 旧合约连续 10 天没有成交：按最后价了结，直接转到新合约
                    new, cur, dead = cand, -1, True
            if new >= 0:
                F["have"][t] = True
                old = cur if cur >= 0 else new
                m0 = mark if cur >= 0 else last[new]
                oo, on = m["open"][old, t], m["open"][new, t]
                cl = m["close"][new, t]
                O["mult0"][t], O["mult1"][t] = m["mult"][old], m["mult"][new]
                if np.isfinite(on) and np.isfinite(oo) and np.isfinite(cl):
                    O["on"][t], O["id"][t] = oo - m0, cl - on
                    O["oldop"][t], O["op"][t], O["cl"][t] = oo, on, cl
                    F["trade"][t] = True
                    F["nobuy"][t], F["nosell"][t] = lock(new, t) if np.isfinite(ref[new]) else (True, True)
                    F["roll"][t] = new != old or dead
                    O["ret"][t] = oo / m0 * cl / on - 1
                    mark = cl
                elif np.isfinite(cl):   # 有收盘没开盘：只盯市，不能成交
                    O["on"][t], O["ret"][t] = cl - m0, cl / m0 - 1
                    mark = cl
                    O["cl"][t] = cl
                else:
                    mark = m0
                    O["cl"][t] = m0
                O["vol"][t] = m["vol"][new, t]
                F["late"][t] = cal[t] >= cut[new]
                cur = new
                con[t] = new
        c = m["close"][:, t]
        if cur >= 0 and (np.isfinite(m["open"][cur, t]) or con[t] != con[t - 1]):
            seen = t
        last = np.where(np.isfinite(c), c, last)
        s = m["settle"][:, t]
        ref = np.where(np.isfinite(s) & np.isfinite(c), s, np.where(np.isfinite(c), c, ref))
    return {**O, **F, "con": con, "ym": m["ym"]}


def build(products: list[str]) -> dict:
    d = (lake.scan("d10_cnfut_contract").select(pl.col("ts").dt.date().alias("d")).unique().sort("d").collect())
    cal = d["d"].to_numpy().astype("datetime64[D]")
    sp = spec()
    X = {}
    for p in products:
        pt = path(p, load_product(p, cal), cal)
        for k, v in pt.items():
            if k != "ym":
                X.setdefault(k, []).append(v)
    X = {k: np.array(v) for k, v in X.items()}
    X["cal"], X["prod"] = cal, products
    f = lambda k: np.array([sp[p][k] for p in products], float)
    X["fr"], X["fy"] = f("fee_open_rate"), f("fee_open_yuan")
    cr, cy = f("fee_close_rate"), f("fee_close_yuan")
    X["fr"], X["fy"] = np.maximum(X["fr"], cr), np.maximum(X["fy"], cy)
    for p, (a, b) in FEE_FIX.items():
        if p in products:
            X["fr"][products.index(p)], X["fy"][products.index(p)] = a, b
    X["tick"] = f("tick")
    X["margin"] = f("margin_broker") if MARGIN_CAP is None else np.minimum(f("margin_broker"), MARGIN_CAP)
    X["access"] = np.array([sp[p]["access"] for p in products])
    X["sec"] = np.array([SEC[p] for p in products])
    # 以下只由 t 日及以前的数据决定
    R = X["ret"]
    X["n_hist"] = np.cumsum(X["have"], 1)
    X["lr"] = np.cumsum(np.log1p(R), 1)
    med = np.zeros_like(R)
    for t in range(60, R.shape[1]):
        med[:, t] = np.median(X["vol"][:, t - 59:t + 1], 1)
    X["med"] = med
    return X


def rolling_std(R, w):
    c1 = np.cumsum(np.pad(R, ((0, 0), (1, 0))), 1)
    c2 = np.cumsum(np.pad(R**2, ((0, 0), (1, 0))), 1)
    o = np.zeros_like(R)
    a, b = (c1[:, w:] - c1[:, :-w]) / w, (c2[:, w:] - c2[:, :-w]) / w
    o[:, w - 1:] = np.sqrt(np.maximum(b - a**2, 0) * ANN)
    return o


def week_ends(cal, dow=None):
    """每周最后一个交易日；dow 给定时用该周不晚于周 dow 的最后一个交易日。最后一日之后没有下一天，不影响。"""
    out = {}
    for i, d in enumerate(cal.astype(object)):
        if dow is None or d.weekday() <= dow:
            out[d.isocalendar()[:2]] = i
    return np.array(sorted(out.values()))


BASE = dict(access=("直接", "10万"), lbs=(20, 60, 120, 250), vw=60, liq=5000, cost=1, fill="open", dow=None,
            integer=False, cap=CAP, sector_cap=0.25, nvmax=None, sect=None, step=1, renorm=True)


def sector_mult(cnt, cap, renorm):
    """各板块每个品种的风险额度倍数。renorm：压低后重新归一，使每个板块占总额度都不超过上限（复核后修正）。"""
    cnt, G = np.asarray(cnt, float), len(cnt)
    lim = max(cap, 1 / G)
    if not renorm:   # 原来的写法：按压低前的总额算，压低后占比仍可能超过上限
        return np.minimum(1, lim * cnt.sum() / cnt)
    if lim * G <= 1 + 1e-9:
        return cnt.min() / cnt
    hit = np.zeros(G, bool)
    while True:
        tot = cnt[~hit].sum() / (1 - hit.sum() * lim)
        new = ~hit & (cnt > lim * tot * (1 + 1e-9))
        if not new.any():
            return np.where(hit, lim * tot / cnt, 1)
        hit |= new


def eligible(X, c):
    e = np.isin(X["access"], c["access"])[:, None] & (X["n_hist"] >= 251) & (X["med"] >= c["liq"])
    if c["sect"]:
        e &= np.isin(X["sec"], c["sect"])[:, None]
    else:
        e &= (X["sec"] != "国债")[:, None]
    if c["nvmax"]:
        e &= X["cl"] * X["mult1"] <= c["nvmax"]
    return e & (X["cl"] > 0)


def signal(X, lbs):
    s = np.zeros_like(X["lr"])
    for w in lbs:
        s[:, w:] += np.sign(np.round(X["lr"][:, w:] - X["lr"][:, :-w], 12)) / len(lbs)
    return s


def simulate(X, c, S, mode="risk"):
    """S：（品种, 日, 路径）的信号函数，按调仓日取。返回每日净损益 / 本金（日, 路径）和附带统计。"""
    P, T = X["ret"].shape
    E, sig = eligible(X, c), np.maximum(rolling_std(X["ret"], c["vw"]), 0.05)
    we = week_ends(X["cal"], c["dow"])[::c["step"]]
    we = we[X["cal"][we] >= np.datetime64(START) - np.timedelta64(8, "D")]
    isw = np.zeros(T, bool)
    isw[we] = True
    N = S(we[0]).shape[1]
    q, tgt = np.zeros((P, N)), np.zeros((P, N))
    net, gross, prod_pnl = np.zeros((T, N)), np.zeros((T, N)), np.zeros((P, T))
    st = dict(turn=np.zeros(T), marg=np.zeros(T), held=np.zeros(T), notional=np.zeros(T), blocked=0, cost=np.zeros(T),
              dir=np.zeros((P, T)))
    slip_t, slip_bp, fee_m = {1: (1, 2e-4, 2), 2: (2, 4e-4, 3), 0: (0, 0, 0)}[c["cost"]]
    secs = X["sec"]
    for t in range(we[0], T):
        tr = X["trade"][:, t]
        m0, m1 = X["mult0"][:, t], X["mult1"][:, t]
        pnl = q * (m0 * X["on"][:, t])[:, None]
        cost = np.zeros((P, N))
        rl = X["roll"][:, t]

        def ucost(px, mult):   # 每手单边成本
            tick = np.where((X["prodn"] == "FB") & (mult == 500), 0.05, X["tick"])
            return np.maximum(slip_t * tick, slip_bp * px) * mult + fee_m * (X["fr"] * px * mult + X["fy"])

        cn = ucost(X["op"][:, t], m1)
        if rl.any():
            q2 = q * np.where(rl & (m1 > 0), m0 / np.where(m1 > 0, m1, 1), 1)[:, None]
            if c["integer"]:
                q2 = np.round(q2)
            co = ucost(X["oldop"][:, t], m0)
            cost += np.where(rl[:, None], np.abs(q) * co[:, None] + np.abs(q2) * cn[:, None], 0)
            q = q2
        dq = tgt - q
        ok = tr[:, None] & ~((dq > 0) & X["nobuy"][:, t][:, None]) & ~((dq < 0) & X["nosell"][:, t][:, None])
        if t > we[0]:
            st["blocked"] += int(((~ok[:, 0]) & (np.abs(dq[:, 0]) > 1e-9)).sum())
        dq = np.where(ok, dq, 0)
        if c["fill"] == "open":
            q = q + dq
            pnl += q * (m1 * X["id"][:, t])[:, None]
            cost += np.abs(dq) * cn[:, None]
        else:
            pnl += q * (m1 * X["id"][:, t])[:, None]
            q = q + dq
            cost += np.abs(dq) * ucost(X["cl"][:, t], m1)[:, None]
        gross[t], net[t] = pnl.sum(0), (pnl - cost).sum(0)
        prod_pnl[:, t] = pnl[:, 0] - cost[:, 0]
        nv = X["cl"][:, t] * m1
        st["turn"][t] = (np.abs(dq[:, 0]) * nv).sum()
        st["cost"][t] = cost[:, 0].sum()
        st["notional"][t] = (np.abs(q[:, 0]) * nv).sum()
        st["marg"][t] = (np.abs(q[:, 0]) * nv * X["margin"]).sum()
        st["held"][t] = (np.abs(q[:, 0]) > 1e-9).sum()
        st["dir"][:, t] = np.sign(q[:, 0])
        if isw[t]:
            e = E[:, t]
            n = e.sum()
            if n == 0:
                tgt[:] = 0
                continue
            mlt = np.zeros(P)
            gs = [g for g in np.unique(secs[e])]
            for g, x in zip(gs, sector_mult([(e & (secs == g)).sum() for g in gs], c["sector_cap"], c["renorm"])):
                mlt[e & (secs == g)] = x
            s = S(t)
            w = s * (mlt / sig[:, t])[:, None] if mode == "risk" else s * e[:, None]
            w = np.where(e[:, None], w, 0)
            pv = (X["ret"][:, t - 119:t + 1].T @ w).std(0) * np.sqrt(ANN)
            w *= np.divide(VOL_T, pv, out=np.zeros(N), where=pv > 1e-9)
            mg = (np.abs(w) * X["margin"][:, None]).sum(0)
            w *= np.minimum(1, 0.5 / np.maximum(mg, 1e-9))
            tgt = np.where(e[:, None], w * c["cap"] / np.where(e, nv, 1)[:, None], 0)
            if c["integer"]:
                tgt = np.sign(tgt) * np.floor(np.abs(tgt) + 0.5)
    i = X["cal"] >= np.datetime64(START)
    st = {k: (v[..., i] if isinstance(v, np.ndarray) else v) for k, v in st.items()}
    st["prod_pnl"], st["gross"] = prod_pnl[:, i], gross[i] / c["cap"]
    return net[i] / c["cap"], st


def sr(x):
    s = x.std(0)
    return np.divide(x.mean(0), s, out=np.zeros_like(s), where=s > 0) * np.sqrt(ANN)


def stat(days, x, st=None, cap=CAP):
    x = x[:, 0] if x.ndim > 1 else x
    o = {}
    yrs = np.array([d.year for d in days])
    for k, i in (("全期", yrs >= 2008), ("2016起", yrs >= 2016)):
        z, y = x[i], yrs[i]
        yr = {int(a): float(z[y == a].sum()) for a in np.unique(y)}
        eq = np.cumsum(z)
        o[k] = dict(ann=float(z.mean() * ANN), vol=float(z.std() * ANN**0.5), sharpe=float(sr(z)),
                    maxdd=float((np.maximum.accumulate(np.r_[0, eq])[1:] - eq).max()),
                    p=metrics.block_bootstrap_p(z, np.zeros_like(z)), sum=float(z.sum()),
                    ex_best2=float(z.sum() - sum(sorted(yr.values())[-2:])), pos_years=f"{sum(v > 0 for v in yr.values())}/{len(yr)}",
                    yuan=float(z.mean() * ANN * 300_000), years=yr)
        if st:
            j = i
            ny = j.sum() / ANN
            o[k] |= dict(cost=float(st["cost"][j].sum() / ny / cap), gross_sharpe=float(sr(st["gross"][j, 0])),
                         turn=float(st["turn"][j].sum() / ny / cap), lev=float(st["notional"][j].mean() / cap),
                         held=float(st["held"][j].mean()), marg=float(st["marg"][j].mean() / cap), marg_max=float(st["marg"][j].max() / cap))
    return o


def rand_S(X, c, s, N, seed, common=False):
    """随机方向对照：每个品种把自己可交易期内的周信号循环平移一个随机周数，换手、持有期、多空比例都不变。"""
    rng = np.random.default_rng(seed)
    E = eligible(X, c)
    we = week_ends(X["cal"], c["dow"])[::c["step"]]
    we = we[X["cal"][we] >= np.datetime64(START) - np.timedelta64(8, "D")]
    cube = np.zeros((len(we), s.shape[0], N), np.float32)
    u0 = rng.random(N)
    for p in range(s.shape[0]):
        k = np.flatnonzero(E[p, we])
        L = len(k)
        if L < 4:
            cube[k, p] = (s[p, we[k]][:, None] * rng.choice([-1, 1], N)) if L else 0
            continue
        g = min(26, L // 4)
        sh = (g + np.floor((u0 if common else rng.random(N)) * (L - 2 * g + 1))).astype(int)
        cube[k, p] = s[p, we[k]][(np.arange(L)[:, None] + sh) % L]
    pos = {int(t): i for i, t in enumerate(we)}
    return lambda t: cube[pos[int(t)]].astype(float)


def universe():
    a = sorted(lake.scan("d10_cnfut_contract").select("product").unique().collect()["product"].to_list())
    return a + ["FUOLD"]


def get():
    X = build(universe())
    X["prodn"] = np.array(X["prod"])
    X["days"] = [d for d in X["cal"].astype(object) if d >= START]
    return X


def rec(variant, params, o, note=""):
    m = {f"{k}_{a}": (round(v[a], 4) if isinstance(v[a], float) else v[a]) for k, v in o.items() for a in v if a != "years"}
    trials.record(EXP, variant=variant, params={k: v for k, v in params.items()}, metrics=m, sample="in_sample", note=note)


def show(name, o):
    for k in ("全期", "2016起"):
        v = o[k]
        print(f"{name:22s}{k:7s} 年化{v['ann']:7.2%} 波动{v['vol']:6.1%} 夏普{v['sharpe']:6.2f} 毛{v.get('gross_sharpe', 0):5.2f} 回撤{v['maxdd']:6.1%} p{v['p']:6.3f}"
              f" 去最好两年{v['ex_best2']:7.1%} 正年{v['pos_years']:>6s} 元/年{v['yuan']:8.0f} 成本{v.get('cost', 0):5.2%} 换手{v.get('turn', 0):5.1f} 杠杆{v.get('lev', 0):4.2f} 持{v.get('held', 0):4.1f} 保证金{v.get('marg', 0):4.0%}/{v.get('marg_max', 0):4.0%}", flush=True)


def check():
    X = get()
    cal = X["cal"]
    i0 = cal >= np.datetime64(START)
    print("日历", cal[0], cal[-1], len(cal))
    E = eligible(X, BASE)
    we = [t for t in week_ends(cal) if i0[t]]
    yrs = np.array([cal[t].astype(object).year for t in we])
    for lab, c in (("主池", BASE), ("无门槛", BASE | {"access": ("直接",)}), ("小合约6万", BASE | {"nvmax": 60000})):
        e = eligible(X, c)
        print(lab, {int(y): round(float(e[:, np.array(we)[yrs == y]].sum(0).mean()), 1) for y in np.unique(yrs)})
    print("曾入主池", E[:, i0].any(1).sum(), "从未", [p for p, a in zip(X["prod"], E[:, i0].any(1)) if not a])
    h = E & i0
    print("入池品种日", h.sum(), "不可成交", (h & ~X["trade"]).sum(), "禁买", (h & X["nobuy"]).sum(), "禁卖", (h & X["nosell"]).sum(),
          "过了换月截止仍持有", (h & X["late"]).sum(), "换月/品种年", round((h & X["roll"]).sum() / (h.sum() / ANN), 2))
    late = {p: int(a) for p, a in zip(X["prod"], (h & X["late"]).sum(1)) if a}
    print("late", late)
    # 数据异常：同合约单日涨跌
    big = np.argwhere(h & (np.abs(X["ret"]) > 0.12))
    print("同合约单日变动超过 12% 的品种日", len(big), [(X["prod"][a], str(cal[b])) for a, b in big[:40]])
    # 单边成本，以基点计
    for p in ("RB", "M", "C", "AU", "CU", "MA", "V", "FG", "TA", "ZC"):
        k = X["prod"].index(p)
        t = np.flatnonzero(E[k])[-1]
        px, mu = X["cl"][k, t], X["mult1"][k, t]
        sl = max(X["tick"][k], 2e-4 * px) / px
        print(p, f"一手{px * mu:.0f}元 单边滑点{sl * 1e4:.1f}bp 手续费x2 {2 * (X['fr'][k] + X['fy'][k] / px / mu) * 1e4:.1f}bp")
    # 每手年化波动金额对比 30 万元预算
    sig = rolling_std(X["ret"], 60)
    t = we[-2]
    e = E[:, t]
    risk = (sig[:, t] * X["cl"][:, t] * X["mult1"][:, t])[e]
    print("一手年化波动金额 分位（元）", np.percentile(risk, [10, 25, 50, 75, 90]).round())


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "check":
        check()
    elif a == "register":
        h = hashlib.sha256(PLAN.read_bytes()).hexdigest()
        trials.record(EXP, variant="plan", params={"sha256": h}, metrics={}, sample="in_sample")
        print(h)
    elif a == "run":
        from pickle import dump
        OUT.mkdir(parents=True, exist_ok=True)
        assert trials.count(EXP) >= 1, "先登记方案"
        X = get()
        res = {}
        s = signal(X, BASE["lbs"])

        def go(name, c, sg=None, mode="risk"):
            sg = signal(X, c["lbs"]) if sg is None else sg
            net, st = simulate(X, c, lambda t: sg[:, t][:, None], mode)
            o = stat(X["days"], net, st, c["cap"])
            show(name, o)
            rec(TAG + name, c | {"mode": mode}, o, NOTE)
            res[name] = (o, net[:, 0], st)
            return o

        T1, I1 = BASE, BASE | {"integer": True}
        ones = np.ones_like(s)
        for lab, c in (("理论", T1), ("整手30万", I1)):
            go(f"主口径-{lab}", c)
            go(f"等权持有-{lab}", c, ones, "eq")
            go(f"等风险持有-{lab}", c, ones, "risk")
        i16 = np.array([d >= MID for d in X["days"]])
        for lab, c in (("理论", T1), ("整手30万", I1)):
            for common in (False, True):
                N = 1000 if not common else 500
                parts = [simulate(X, c, rand_S(X, c, s, 250, 100 + b, common))[0].astype(np.float32) for b in range(N // 250)]
                rn = np.concatenate(parts, 1)
                a = res[f"主口径-{lab}"][1]
                o = {}
                for k, i in (("全期", slice(None)), ("2016起", i16)):
                    v, me = sr(rn[i]), float(sr(a[i]))
                    o[k] = dict(sharpe=me, rand_mean=float(v.mean()), rand_sd=float(v.std()), rand_p95=float(np.percentile(v, 95)),
                                p=float((1 + (v >= me).sum()) / (1 + N)), rand_ann=float(rn[i].mean() * ANN), rand_vol=float(rn[i].std(0).mean() * ANN**.5))
                nm = f"随机方向-{lab}-{'同步平移' if common else '各自平移'}"
                print(nm, {k: {a: round(b, 3) for a, b in v.items()} for k, v in o.items()}, flush=True)
                rec(TAG + nm, c | {"n": N, "common": common}, o, NOTE)
                res[nm] = (o, None, None)
        grid = {
            "无门槛品种": dict(access=("直接",)), "悲观成本": dict(cost=2), "零成本": dict(cost=0), "次日收盘成交": dict(fill="close"),
            "单周期20": dict(lbs=(20,)), "单周期60": dict(lbs=(60,)), "单周期120": dict(lbs=(120,)), "单周期250": dict(lbs=(250,)),
            "周期x0.5": dict(lbs=(10, 30, 60, 125)), "周期x0.75": dict(lbs=(15, 45, 90, 188)), "周二调仓": dict(dow=1), "双周调仓": dict(step=2),
            "波动窗口120": dict(vw=120), "流动性2万手": dict(liq=20000), "不设板块上限": dict(sector_cap=1.0),
            "小合约6万": dict(nvmax=60000), "加原油": dict(access=("直接", "10万", "50万")),
        }
        for n, g in grid.items():
            for lab, c in (("理论", T1), ("整手30万", I1)):
                go(f"{n}-{lab}", c | g)
        for cap in (1e6, 3e6):
            go(f"整手{cap / 1e4:.0f}万元", I1 | {"cap": cap})
        go("只做国债-理论", T1 | dict(access=("50万",), sect=("国债",)))
        go("商品加国债-理论", T1 | dict(access=("直接", "10万", "50万"), sect=tuple(SECT)))
        with open(OUT / "res_fix.pkl", "wb") as f:
            dump(dict(res=res, prod=X["prod"], sec=X["sec"], days=X["days"]), f)
        print("试验次数", trials.count(EXP))
