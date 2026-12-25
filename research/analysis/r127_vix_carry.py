"""D36：VIX 期限结构升水时做空波动率（快速否证）。

方案 docs/research/deep10/D36-plan.md，结论 docs/research/deep10/D36.md，试验名 deep10_d36。
数据：d10_vx_contract（VX 月度合约逐日）、d10_vix_index（VIX、VIX3M、标普全收益、波动率 ETF），
      入库脚本 research/ingest/deep10_cboe.py。只用 2026-05-01 之前。

用法：python research/analysis/r127_vix_carry.py qa    数据核对，不输出任何策略收益
      python research/analysis/r127_vix_carry.py run   登记过方案之后才能跑
"""

import sys
from datetime import date

import numpy as np
import polars as pl

from lab import lake, metrics, trials

EXP = "deep10_d36"


# ---------- 固定 30 天期限序列（按标普 SPVXSP 的滚动规则，只用月度合约） ----------
def contracts() -> pl.DataFrame:
    # 2013-03-21～2013-05-17 两份 CBOE 文件的结算价都是 0，用当日收盘价代替
    px = pl.when(pl.col("settle") > 0).then(pl.col("settle")).otherwise(pl.col("close"))
    return lake.scan("d10_vx_contract").with_columns(px.alias("settle")).filter(pl.col("settle") > 0).select(
        "d", "expiry", "open", "high", "low", "settle", "volume", "oi").collect()


def cm_index() -> pl.DataFrame:
    # 美股休市而 VX 有日期的 3 天（2015-04-03、2018-12-05、2025-01-09）并入下一交易日
    c = contracts().join(index_px("yh_SP500TR").select("d"), on="d", how="semi")
    days = c["d"].unique().sort().to_list()
    exps = c["expiry"].unique().sort().to_list()
    px = {(r[0], r[1]): r[2:] for r in c.iter_rows()}
    pos = {d: i for i, d in enumerate(days)}
    # 到期日所在的交易日序号；晚于数据末尾的用工作日近似
    def idx(e):
        i = int(np.searchsorted(np.array(days, dtype="datetime64[D]"), np.datetime64(e)))
        return i if i < len(days) else len(days) - 1 + int(np.busday_count(days[-1], e))
    ei = np.array([idx(e) for e in exps])
    w = {}
    for i, d in enumerate(days):
        k = int(np.searchsorted(ei, i + 1, side="right"))  # 第一个到期日晚于下一交易日的合约；信号里的“近月”也用它，所以结算前一天已换成下一个合约
        if k + 1 >= len(exps) or k == 0:
            continue
        dt = ei[k] - ei[k - 1]
        dr = ei[k] - i - 1
        w1 = dr / dt
        w[i] = (exps[k], exps[k + 1], w1, 1 - w1)
    out = []
    for i in range(1, len(days)):
        if i - 1 not in w:
            continue
        a, b, wa, wb = w[i - 1]
        d0, d1 = days[i - 1], days[i]
        need = [(e, x) for e, x in ((a, wa), (b, wb)) if x > 1e-9]
        if any((d0, e) not in px or (d1, e) not in px for e, _ in need):
            out.append((d1, None, None, None, None, None, None, None, None))
            continue
        base = sum(x * px[(d0, e)][3] for e, x in need)
        s = sum(x * px[(d1, e)][3] for e, x in need) / base - 1
        h = sum(x * max(px[(d1, e)][1] or 0, px[(d1, e)][3]) for e, x in need) / base - 1
        o = sum(x * (px[(d1, e)][0] or px[(d1, e)][3]) for e, x in need) / base - 1
        nx = w.get(i)
        f = nx and px.get((d1, nx[0]))
        f2 = nx and px.get((d1, nx[1]))
        out.append((d1, s, h, o, base, f[3] if f else None, f2[3] if f2 else None, f[4] if f else None,
                    nx[2] if nx else None))
    return pl.DataFrame(out, schema=["d", "ret", "ret_high", "ret_open", "level", "m1", "m2", "vol1", "w1"], orient="row",
                        schema_overrides={k: pl.Float64 for k in ("ret", "ret_high", "ret_open", "level", "m1", "m2", "vol1", "w1")})


def index_px(sym: str, col: str = "close") -> pl.DataFrame:
    return lake.scan("d10_vix_index").filter(pl.col("sym") == sym).select("d", pl.col(col)).collect().sort("d")


def qa():
    c = contracts()
    ex = c["expiry"].unique().sort()
    print("月度合约数", len(ex))
    gaps = [(a, b) for a, b in zip(ex[:-1], ex[1:]) if (b - a).days > 40]
    print("到期间隔超过 40 天：", gaps)
    ix = cm_index()
    print("2007 年起缺值日", ix.filter(pl.col("ret").is_null() & (pl.col("d") >= date(2007, 1, 1)))["d"].to_list(), ix["ret"].null_count(), "最后缺值", ix.filter(pl.col("ret").is_null())["d"].max())
    print("首尾", ix["d"].min(), ix["d"].max(), "最高价等于 0 或低于结算的合约日", c.filter(pl.col("high") < pl.col("settle") - 1e-6).height)
    # 报价口径切换
    print(c.filter(pl.col("d").is_between(date(2007, 3, 21), date(2007, 3, 28)) & (pl.col("expiry") == date(2007, 4, 18))).select("d", "settle"))
    # 对 VIXY、VXX、UVXY、SVXY 的跟踪（只看差，不看水平）
    for s, lev in (("yh_VIXY", 1.0), ("yh_VXX", 1.0), ("yh_UVXY", None), ("yh_SVXY", None)):
        e = index_px(s).with_columns((pl.col("close") / pl.col("close").shift(1) - 1).alias("e"))
        j = ix.join(e.select("d", "e"), on="d", how="inner").drop_nulls()
        L = pl.lit(lev) if lev else (pl.when(pl.col("d") < date(2018, 2, 28)).then(2.0 if s == "yh_UVXY" else -1.0).otherwise(1.5 if s == "yh_UVXY" else -0.5))
        j = j.with_columns((pl.col("e") - L * pl.col("ret")).alias("diff"))
        for a, b in ((2011, 2019), (2020, 2026)):
            q = j.filter(pl.col("d").dt.year().is_between(a, b))
            if q.height < 50:
                continue
            x = q["diff"].to_numpy()
            print(s, a, b, "n", q.height, "corr %.4f" % np.corrcoef(q["e"], q["ret"])[0, 1],
                  "日差均值×252 %.2f%%" % (x.mean() * 25200), "跟踪误差年化 %.2f%%" % (x.std() * np.sqrt(252) * 100),
                  "最大单日差", [(r[0].isoformat(), round(r[1], 4)) for r in q.with_columns(pl.col("diff").abs().alias("z")).sort("z", descending=True).select("d", "diff").head(4).iter_rows()])
    for s, l1, l2 in (("VIXY", 1.0, 1.0), ("UVXY", 2.0, 1.5), ("SVXY", -1.0, -0.5)):
        e = lake.scan("d10_vix_index").filter(pl.col("sym") == f"nav_{s}").select("d", pl.col("adjclose").alias("e")).collect()
        j = ix.join(e, on="d", how="inner").drop_nulls().with_columns(
            (pl.col("e") - pl.when(pl.col("d") < date(2018, 2, 28)).then(l1).otherwise(l2) * pl.col("ret")).alias("diff"))
        for a, b in ((2011, 2017), (2018, 2020), (2021, 2026)):
            q = j.filter(pl.col("d").dt.year().is_between(a, b))
            x = q["diff"].to_numpy()
            print("净值", s, a, b, "n", q.height, "corr %.5f" % np.corrcoef(q["e"], q["ret"])[0, 1],
                  "日差均值×252 %.2f%%" % (x.mean() * 25200), "跟踪误差年化 %.2f%%" % (x.std() * np.sqrt(252) * 100),
                  "最大单日差", [(r[0].isoformat(), round(r[1], 4)) for r in q.with_columns(pl.col("diff").abs().alias("z")).sort("z", descending=True).select("d", "diff").head(4).iter_rows()])
    a = index_px("yh_VIX3M"); b = index_px("cboe_VIX3M")
    j = a.join(b, on="d", suffix="_c")
    dd = (j["close"] - j["close_c"]).abs()
    print("VIX3M 两源", j.height, "差>0.05 的天数", int((dd > 0.05).sum()))
    p = index_px("cboe_PUT")
    print("PUT 逐年行数", dict(p.group_by(pl.col("d").dt.year()).len().sort("d").iter_rows()))
    miss = ix.join(index_px("cboe_VIX"), on="d", how="anti")["d"].to_list()
    print("VX 有而 VIX 没有的日期", miss)
    miss = ix.filter(pl.col("d") >= date(2006, 7, 17)).join(a, on="d", how="anti")["d"].to_list()
    print("VX 有而 VIX3M 没有的日期", len(miss), miss[:10])
    miss = ix.filter(pl.col("d") >= date(2006, 7, 17)).join(index_px("yh_SP500TR"), on="d", how="anti")["d"].to_list()
    print("VX 有而标普没有的日期", len(miss), miss[:20])


# ---------- 回测 ----------
START, RECENT = date(2007, 1, 3), date(2018, 3, 1)
MAIN = dict(ratio=0.95, contango=True, exec="next_settle", rebal="week", notional=0.10, margin=1.0, cost=1.0, chan="vx", fund=0.0)
MM = 0.05  # 维持保证金率


def panel() -> pl.DataFrame:
    x = cm_index().with_columns((pl.col("w1") * pl.col("m1") + (1 - pl.col("w1")) * pl.col("m2")).alias("px"))
    for sym, nm in (("cboe_VIX", "vix"), ("yh_VIX3M", "vix3m"), ("yh_SP500TR", "spx"), ("yh_IRX", "irx"), ("cboe_PUT", "put")):
        x = x.join(index_px(sym).rename({"close": nm}), on="d", how="left")
    u = lake.scan("d10_vix_index").filter(pl.col("sym") == "yh_UVXY").select("d", pl.col("close").alias("uv"), pl.col("high").alias("uvh")).collect()
    v = index_px("yh_SVXY").rename({"close": "sv"})
    x = x.join(u, on="d", how="left").join(v, on="d", how="left").sort("d")
    x = x.with_columns(pl.col("irx").forward_fill()).with_columns(
        (pl.col("irx").shift(1) / 100 / 252).alias("rf"),
        (pl.col("uv") / pl.col("uv").shift(1) - 1).alias("uv_r"), (pl.col("uvh") / pl.col("uv").shift(1) - 1).alias("uv_h"),
        (pl.col("sv") / pl.col("sv").shift(1) - 1).alias("sv_r"))
    x = x.with_columns((pl.col("spx") / pl.col("spx").shift(1) - 1 - pl.col("rf")).alias("spx_x"),
                       (pl.col("put") / pl.col("put").shift(1) - 1 - pl.col("rf")).alias("put_x"),
                       (pl.col("d").dt.iso_year() * 100 + pl.col("d").dt.week()).alias("wk"))
    return x.with_columns((pl.col("wk") != pl.col("wk").shift(-1)).fill_null(True).alias("eow"))


def signal(x, ratio, contango):
    s = np.ones(x.height, bool)
    if ratio is not None:
        r = (x["vix"] / x["vix3m"]).to_numpy()
        s &= np.nan_to_num(r, nan=9.0) < ratio
    if contango:
        s &= (x["m1"] > x["vix"]).fill_null(False).to_numpy()
    return s


def sim(x: pl.DataFrame, start: date, **kw):
    """返回 (日期, 每日超额收益, 每段持仓盈亏列表, 强平日列表, 持仓天数占比)。从 start 前一日空仓开始。
    每段盈亏 = (结束日, 占当时本金的比例, 按初始本金 1 计的金额)。"""
    c = MAIN | kw
    S = signal(x, c["ratio"], c["contango"])
    d = x["d"].to_list()
    eow = x["eow"].to_numpy()
    px = x["px"].to_numpy()
    r, rh, ro = (x[k].to_numpy() for k in ("ret", "ret_high", "ret_open"))
    sgn, n0, roll, fund = -1.0, c["notional"], 2 / 21 * 0.025 * c["cost"], 0.0
    if c["chan"] == "vx":
        cost = 0.05 * c["cost"] / px
    else:
        cost = np.full(len(px), 0.0015 * c["cost"])
        roll = 0.0
        if c["chan"] == "uvxy":
            r, rh, n0 = x["uv_r"].to_numpy(), np.fmax(x["uv_h"].to_numpy(), 1.5 * rh), n0 / 1.5
            fund = c["fund"] / 21
        else:
            r, sgn, n0 = x["sv_r"].to_numpy(), 1.0, n0 * 2
    i0 = next(i for i, z in enumerate(d) if z >= start)
    E, N, M, block = 1.0, 0.0, 0.0, False
    out, eps, liq, cur, held = [], [], [], 0.0, 0
    op = c["exec"] == "next_open"

    def step(k, E, N, M, a, h):
        """持仓从一段的开头到结尾：a 收益，h 段内最高。返回 (盈亏, N, M, 是否强平)。"""
        if N and sgn < 0 and c["margin"] is not None and M - N * h < MM * N * (1 + h):
            return -M, 0.0, 0.0, True
        g = sgn * N * a
        return g, N * (1 + a), M + g, False

    for k in range(i0, len(d)):
        E0 = E
        held += N > 0
        segs = [(r[k], rh[k], False)]
        if op:
            a = ro[k]
            segs = [(a, max(a, 0.0), True), ((1 + r[k]) / (1 + a) - 1, max((1 + rh[k]) / (1 + a) - 1, 0.0), False)]
        for a, h, is_open in segs:
            if N:
                g, N, M, lq = step(k, E, N, M, a, max(h, a))
                E += g
                cur += g
                if lq:
                    liq.append(d[k])
                    eps.append((d[k], cur / E0, cur))
                    cur, block = 0.0, True
            # 决定这一段结束时的目标
            if op and not is_open:
                sig = None  # 开盘执行时，结算价只做周度重置
            else:
                sig = S[k] if c["exec"] == "same_settle" else S[k - 1]
            if not (op and is_open) and eow[k]:
                block = False
            if sig is False or (sig is not None and not sig):
                if N:
                    q = N * cost[k]
                    E -= q
                    eps.append((d[k], (cur - q) / E0, cur - q))
                    cur, N, M = 0.0, 0.0, 0.0
            elif sig and not N and not block:
                N = n0 * E
                M = N * (c["margin"] or 0)
                E -= N * cost[k]
                cur = -N * cost[k]
            elif N and not is_open and (c["rebal"] == "day" or (c["rebal"] == "week" and eow[k])):
                t = n0 * E
                q = abs(t - N) * cost[k]
                E -= q
                cur -= q
                N, M = t, t * (c["margin"] or 0)
        if N:
            q = N * (roll / px[k] + fund)
            E -= q
            M -= q
            cur -= q
        out.append(E / E0 - 1)
    if N:
        eps.append((d[-1], cur / E, cur))
    return d[i0:], np.array(out), eps, liq, held / (len(d) - i0)


def weekly(x, d, r, cols=("spx_x",)):
    f = pl.DataFrame({"d": d, "s": r}).join(x.select("d", "wk", *cols), on="d", how="left")
    return f.group_by("wk", maintain_order=True).agg([((1 + pl.col(c)).product() - 1).alias(c) for c in ("s", *cols)] + [pl.col("d").last()])


def reg(y, X):
    A = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    e = y - A @ b
    L = 8
    Z = A * e[:, None]
    V = Z.T @ Z
    for j in range(1, L + 1):
        G = Z[j:].T @ Z[:-j]
        V += (1 - j / (L + 1)) * (G + G.T)
    iA = np.linalg.inv(A.T @ A)
    return b, float(b[0] / np.sqrt((iA @ V @ iA)[0, 0])), float(e.std())


def boot_p(y, X, block=13, n=5000, seed=36):
    X = np.asarray(X).reshape(len(y), -1)
    rng = np.random.default_rng(seed)
    T = len(y)
    hits = 0
    A = np.column_stack([np.ones(T), X])
    for _ in range(n):
        st = rng.integers(0, T - block + 1, T // block + 1)
        i = (st[:, None] + np.arange(block)).ravel()[:T]
        a, b = A[i], y[i]
        hits += np.linalg.solve(a.T @ a, a.T @ b)[0] <= 0
    return hits / n


def same_dd(dd, bench):
    """同回撤的标普加短债：返回 (权重, 年化超额)。"""
    lo, hi = 0.0, 3.0
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if metrics.max_drawdown(metrics.equity(m * bench)) < dd else (lo, m)
    return lo, metrics.perf(lo * bench, 252)["cagr"]


def summarize(x, start, p=False, **kw):
    d, r, eps, liq, held = sim(x, start, **kw)
    m = metrics.perf(r, 252)
    w = weekly(x, d, r)
    y, b = w["s"].to_numpy(), w["spx_x"].to_numpy()
    co, t, es = reg(y, b)
    bench = pl.DataFrame({"d": d}).join(x.select("d", "spx_x"), on="d", how="left")["spx_x"].to_numpy()
    ws, cs = same_dd(m["max_dd"], bench)
    o = dict(net=m["cagr"], sharpe=m["sharpe"], dd=m["max_dd"], vol=m["vol"], alpha=co[0] * 52, beta=co[1], t=t, a_sr=co[0] / es * np.sqrt(52),
             spx_w=ws, spx_net=cs, held=held, n_eps=len(eps), n_liq=len(liq), worst=float(r.min()), worst_d=d[int(r.argmin())].isoformat(), weeks=len(y))
    if p:
        o["p"] = boot_p(y, b)
    return o, (d, r, eps, liq, w)


F = "{:<34}{:>8.2%}{:>7.2f}{:>8.2%}{:>8.2%}{:>7.2f}{:>7.2f}{:>7.2f}{:>9.2%}{:>7.0%}{:>6}{:>4}{:>9.2%} {}"
H = "{:<34}{:>8}{:>7}{:>8}{:>8}{:>7}{:>7}{:>7}{:>9}{:>7}{:>6}{:>4}{:>9}".format("cfg", "net", "SR", "MDD", "alpha", "beta", "t_NW", "a_SR", "SPXsameDD", "held", "eps", "liq", "worst")


def show(tag, o):
    print(F.format(tag, o["net"], o["sharpe"] or 0, o["dd"], o["alpha"], o["beta"], o["t"], o["a_sr"], o["spx_net"], o["held"], o["n_eps"], o["n_liq"], o["worst"], o["worst_d"]) + (f"  p={o['p']:.4f}" if "p" in o else ""))


GRID = ([(f"比值<{q}", dict(ratio=q)) for q in (0.85, 0.90, 0.92, 0.98, 1.00)]
        + [("只看比值0.95", dict(contango=False)), ("只看近月高于现货", dict(ratio=None)), ("一直做空", dict(ratio=None, contango=False))]
        + [("次日开盘执行", dict(exec="next_open")), ("当日结算(做不到)", dict(exec="same_settle"))]
        + [("每天再平衡", dict(rebal="day")), ("进场后不调", dict(rebal="none"))]
        + [(f"名义{int(q * 100)}%", dict(notional=q)) for q in (0.05, 0.15, 0.20)]
        + [("保证金50%", dict(margin=0.5)), ("保证金200%", dict(margin=2.0)), ("不设强平", dict(margin=None))]
        + [("成本0倍", dict(cost=0.0)), ("成本2倍", dict(cost=2.0))])
CHAN = [(f"UVXY 资金费每月{int(f * 100)}%", dict(chan="uvxy", fund=f)) for f in (0.0, 0.01, 0.02, 0.04, 0.06)] + [("SVXY 做多", dict(chan="svxy", margin=None))]


def jr(o):
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in o.items()}


def run():
    if trials.count(EXP) < 1:
        raise SystemExit("先登记方案")
    x = panel()
    print(H)
    res = {}
    for nm, st in (("full", START), ("recent", RECENT)):
        res[nm] = summarize(x, st, p=True)
        show(f"主口径 {st}", res[nm][0])
    trials.record(EXP, variant="main", params=MAIN | {"start": START}, metrics={k: jr(v[0]) for k, v in res.items()}, sample="in_sample")
    for tag, kw in GRID:
        a, _ = summarize(x, START, **kw)
        b, _ = summarize(x, RECENT, **kw)
        show(tag + " 全段", a)
        show(tag + " 2018-03起", b)
        trials.record(EXP, variant=tag, params=MAIN | kw, metrics={"full": jr(a), "recent": jr(b)}, sample="in_sample")
    for tag, kw in CHAN:
        b, _ = summarize(x, RECENT, **kw)
        show(tag, b)
        trials.record(EXP, variant=tag, params=MAIN | kw, metrics={"recent": jr(b)}, sample="in_sample")
    detail(x, res)


def detail(x, res):
    for nm in ("full", "recent"):
        o, (d, r, eps, liq, w) = res[nm]
        print("====", nm)
        yr = metrics.by_year(d, r)
        bench = pl.DataFrame({"d": d}).join(x.select("d", "spx_x"), on="d", how="left")["spx_x"].to_numpy()
        ys = metrics.by_year(d, bench)
        print("分年（策略 / 标普超额）", {y: f"{v:.2%} / {ys[y]:.0%}" for y, v in yr.items()})
        con = metrics.concentration(d, r)
        print("集中度", con)
        ww = w.filter(pl.col("d").dt.year() != con["best_year"])
        co, t, _ = reg(ww["s"].to_numpy(), ww["spx_x"].to_numpy())
        print("去掉最好一年 alpha %.2f%% t %.2f" % (co[0] * 5200, t))
        e = np.array([z[1] for z in eps])
        print("持仓段", len(e), "胜率 %.0f%%" % (100 * (e > 0).mean()), "合计 %.2f%%" % (100 * e.sum()), "去掉最好5段 %.2f%%" % (100 * metrics.drop_top(e, 5)),
              "最差5段", [(z[0].isoformat(), f"{z[1]:.2%}") for z in sorted(eps, key=lambda z: z[1])[:5]])
        print("强平日", [z.isoformat() for z in liq])
        dn = w.filter(pl.col("spx_x") < -0.02)
        up = w.filter(pl.col("spx_x") >= -0.02)
        print("标普周跌超过2%% 的 %d 周：策略均值 %.3f%%，其余 %d 周 %.3f%%" % (dn.height, 100 * dn["s"].mean(), up.height, 100 * up["s"].mean()))
        wp = weekly(x, d, r, ("spx_x", "put_x")).drop_nulls()
        X = wp.select("spx_x", "put_x").to_numpy()
        co, t, _ = reg(wp["s"].to_numpy(), X)
        print("再控制 PutWrite：alpha %.2f%% t %.2f beta_spx %.3f beta_put %.3f p %.3f" % (co[0] * 5200, t, co[1], co[2], boot_p(wp["s"].to_numpy(), X, n=2000)))
        neg = np.minimum(w["spx_x"].to_numpy(), 0)
        co, t, _ = reg(w["s"].to_numpy(), np.column_stack([w["spx_x"].to_numpy(), neg]))
        print("加下跌周 beta：alpha %.2f%% t %.2f beta %.3f 下跌额外 %.3f" % (co[0] * 5200, t, co[1], co[2]))
        a = np.array([np.prod(1 + r[(np.array(d) >= z[0]) & (np.array(d) <= z[1])]) - 1 for z in EV])
        ds, rs, _, lqs, _ = sim(x, START if nm == "full" else RECENT, ratio=None, contango=False)
        dn_ = np.array(ds)
        for z, q in zip(EV, a):
            m = (dn_ >= z[0]) & (dn_ <= z[1])
            if not m.any():
                continue
            print("事件", z[0], z[1], "主口径 %.2f%%（最差日 %.2f%%） 一直做空 %.2f%%（最差日 %.2f%%） 标普 %.1f%% 序列期间最大单日涨 %.0f%%" % (
                100 * q, 100 * r[m].min(), 100 * (np.prod(1 + rs[m]) - 1), 100 * rs[m].min(), 100 * (np.prod(1 + bench[m]) - 1),
                100 * x.filter(pl.col("d").is_between(z[0], z[1]))["ret"].max()), "一直做空强平", [q.isoformat() for q in lqs if z[0] <= q <= z[1]])


EV = [(date(2007, 2, 20), date(2007, 3, 16)), (date(2008, 9, 2), date(2008, 11, 28)), (date(2010, 4, 26), date(2010, 5, 28)), (date(2011, 7, 25), date(2011, 9, 30)),
      (date(2015, 8, 17), date(2015, 9, 30)), (date(2018, 2, 1), date(2018, 2, 28)), (date(2020, 2, 19), date(2020, 3, 31)), (date(2024, 8, 1), date(2024, 8, 30)),
      (date(2025, 4, 1), date(2025, 4, 30))]


if __name__ == "__main__":
    globals()[sys.argv[1]]()
