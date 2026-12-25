"""D02：按规模选指数增强基金，间接参与网下打新。方案 docs/research/deep10/D02-plan.md。
  python research/analysis/r124_fund_ipo.py check   # 只核对数据：名称匹配、参与率、分组数量，不算收益
  python research/analysis/r124_fund_ipo.py run     # 按已登记的方案计算全部配置并写 trials
  python research/analysis/r124_fund_ipo.py post    # 看过主结果之后加做的核对，全部是事后
  python research/analysis/r124_fund_ipo.py steps   # 独立复核后逐项修正，各改动对主口径和回归的影响
run、post 现在的代码是复核修正后的，登记名加前缀 rv_；修正前的结果是 trials 里不带前缀的那些。
"""
import bisect
import hashlib
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from lab import lake, metrics, trials
from lab.paths import REPO_ROOT, raw_dir

EXP = "deep10_d02"
PLAN = REPO_ROOT / "docs/research/deep10/D02-plan.md"
ETF = {"沪深300指数": "510300", "中证500指数": "510500", "中证1000指数": "512100", "中证A500指数": "159338"}
IDX = list(ETF)
c = pl.col


def norm(s):
    return re.sub(r"[\s（）()]|型|式|LOF$", "", s.replace("（LOF）", "").replace("(LOF)", ""))


# 公告里的名称和天天基金现用全称不一致的（改名、简称），逐只核对后列出
ALIAS = {
    "国泰君安中证1000指数增强型证券投资基金": "国泰海通中证1000指数增强型证券投资基金",
    "国泰君安中证500指数增强型证券投资基金": "国泰海通中证500指数增强型证券投资基金",
    "国泰君安中证A500指数增强型证券投资基金": "国泰海通中证A500指数增强型证券投资基金",
    "国泰君安沪深300指数增强型发起式证券投资基金": "国泰海通沪深300指数增强型发起式证券投资基金",
    "浦银安盛沪深300指数增强型证券投资基金": "浦银沪深300指数增强型证券投资基金",
    "浦银安盛中证A500指数增强型发起式证券投资基金": "浦银中证A500指数增强型发起式证券投资基金",
    "泰达宏利中证500指数增强型证券投资基金": "宏利中证500指数增强型证券投资基金(LOF)",
    "兴证全球中证A500指数增强型证券投资基金": "兴全中证A500指数增强型证券投资基金",
    "华宝沪深300指数增强型发起式证券投资基金": "华宝沪深300增强策略交易型开放式指数证券投资基金发起式联接基金",
}


def funds():
    """每只基金一行（A/C 合并）：代表份额代码、全称、指数、是否场内 ETF、是否已清盘；以及全部份额代码到全称的映射。"""
    M = pl.concat([pl.read_csv(raw_dir() / f"deep10_fund/{f}.csv", infer_schema=False) for f in ("meta", "meta_extra")]).filter(c("index").is_in(IDX))
    k = c("name").str.extract(r"([A-Z])$").fill_null("")
    M = M.with_columns(etf=c("full").str.contains("交易型开放式") & ~c("full").str.contains("联接"), rk=pl.when(k == "A").then(0).when(k == "").then(1).otherwise(2))
    return M.sort("full", "rk", "code").group_by("full", maintain_order=True).first(), M.select("code", "full")


def sizes(share):
    """基金 × 季度末合并净资产（亿元），ts = 可用日。只用真正的季度末（非季末日期是成立规模）。"""
    d = lake.scan("d10_fund_size").filter(c("q").dt.month().is_in([3, 6, 9, 12]) & (c("q").dt.day() >= 30) & c("size").is_not_null()).collect()
    d = d.filter(c("q") == c("q").dt.month_end())
    return d.join(share, on="code").group_by("full", "q").agg(size=c("size").sum(), ts=c("ts").first()).with_columns(d=c("ts").dt.date())


def ipos():
    """沪深两市有网下发行的新股。gain = 开板日（注册制为首日）均价相对发行价的涨幅；gain_c = 首日收盘涨幅。
    per = 每个网下配售对象平均的打新收益（元）。d10_ipo 里 603135、688288 各有两行，去重。"""
    d = lake.scan("d10_ipo").filter((c("IS_BEIJING") != 1) & c("OFFLINE_VAP_RATIO").is_not_null()).collect().unique("SECURITY_CODE", keep="first", maintain_order=True)
    px = pl.coalesce("OPEN_AVERAGE_PRICE", "LD_AVERAGE_PRICE")
    return d.select(code="SECURITY_CODE", d=c("ts").dt.date(), price="ISSUE_PRICE", up=c("OFFLINE_PLACING_UPPER").cast(pl.Float64), rate=c("OFFLINE_VAP_RATIO") / 100,
                    gain=px / c("ISSUE_PRICE") - 1, gain_c=c("LD_CLOSE_CHANGE") / 100,
                    per=c("OFFLINE_PLACING_NUM") * (px - c("ISSUE_PRICE")) / c("OFFLINE_VAP_OBJECT")).sort("d")


FIXED_IPO = ["600930", "688809", "688347", "688717"]  # 修正前因不足 1000 行被整只漏掉，明细其实完整（688809 是解析问题）
NOCLS = ["301203", "301488"]  # 公告没有类别列


def alloc(U, old_cap=False, old_cls=False, old_ipo=()):
    """指增基金逐只新股获配：full, code, cls, shares。名称只比对该条记录末尾（who 的前半段是上一条记录）。
    另返回有可用明细的新股（≥300 行）的 A 类获配股数中位数。old_* 还原复核前的处理，只给 steps 用。"""
    A = lake.scan("d10_ipo_alloc").collect()
    A = A.with_columns(r=c("shares") / c("apply_wan"))
    if old_cls:
        A = A.with_columns(cls=pl.when(c("code").is_in(NOCLS)).then(pl.lit("")).otherwise(c("cls")))
    A = A.filter(~c("code").is_in(list(old_ipo)))
    ok = A.group_by("code").agg(n=pl.len(), med=c("shares").filter(c("cls") != "B").median(), mr=c("r").filter(c("cls") != "B").median()).filter(c("n") >= 300)
    W = A.select("who").unique()
    keys = {norm(f): f for f in U["full"].to_list()} | {norm(a): f for a, f in ALIAS.items()}
    ln = sorted({len(k) for k in keys}, reverse=True)
    hit = []
    for w in W["who"].to_list():
        x = norm(w)
        for n in ln:
            if x[-n:] in keys:
                hit.append((w, keys[x[-n:]]))
                break
    H = pl.DataFrame(hit, schema=["who", "full"], orient="row")
    R = A.join(H, on="who").join(ok, on="code").unique(["code", "full"], keep="first", maintain_order=True)
    # 坏行按"获配 ÷ 申购"判断：偏离该新股 A 类中位比例 20 倍以上（科创板分档最多差 9 倍），改成申购量 × 中位比例
    if old_cap:
        R = R.with_columns(shares=pl.when(c("shares") > 5 * c("med")).then(c("med")).otherwise(c("shares")))
    else:
        R = R.with_columns(shares=pl.when((c("r") > 20 * c("mr")) | (c("r") < c("mr") / 20)).then(c("apply_wan") * c("mr")).otherwise(c("shares")))
    return R.select("full", "code", "cls", "shares"), ok


STARTS = [date(y, m, 1) for y in range(2016, 2027) for m in (2, 5, 8, 11) if date(y, m, 1) < date(2026, 5, 1)]
DATA_END = date(2026, 5, 1)


def panel(U, share, Nav, R, ok, I):
    """基金 × 季度（起点 = 规模可用日）：size、上市以来净值天数、过去一季作为 A 类的参与率。全部只用起点之前的信息。"""
    S = sizes(share)
    cal = {k: sorted(v) for k, v in Nav.group_by("code").agg("d").iter_rows()}
    seen = {}
    for f, k, cls in R.select("full", "code", "cls").iter_rows():
        if cls == "A":
            seen.setdefault(f, set()).add(k)
    Iok = I.join(ok, on="code")
    sz = {(f, d): s for f, d, s in S.select("full", "d", "size").iter_rows()}
    rows = []
    for t0 in STARTS:
        p0 = date(t0.year - (t0.month == 2), {2: 11, 5: 2, 8: 5, 11: 8}[t0.month], 1)
        past = set(Iok.filter((c("d") >= p0) & (c("d") < t0))["code"].to_list())
        for f, code, ix, etf, dead in U.select("full", "code", "index", "etf", "dead").iter_rows():
            s = sz.get((f, t0))
            if s is None or code not in cal:
                continue
            age = bisect.bisect_left(cal[code], t0)
            if age == 0 or cal[code][-1] < t0:
                continue
            rows.append((t0, f, code, ix, etf, int(dead), s, age, len(past), len(seen.get(f, set()) & past) / len(past) if past else None))
    return pl.DataFrame(rows, schema=["t0", "full", "code", "index", "etf", "dead", "size", "age", "npast", "part"], orient="row", infer_schema_length=None)


def load(**old):
    U, share = funds()
    R, ok = alloc(U, **old)
    I = ipos()
    codes = U["code"].to_list()
    Nav = lake.scan("d10_fund_nav").filter(c("code").is_in(codes)).select("code", "ret", "nav", d=c("ts").dt.date()).collect()
    return U, share, R, ok, I, Nav, panel(U, share, Nav, R, ok, I)


def check():
    pl.Config.set_tbl_rows(90); pl.Config.set_tbl_width_chars(170); pl.Config.set_fmt_str_lengths(60)
    U, share, R, ok, I, Nav, P = load()
    print("基金", U.height, "其中已清盘", U["dead"].cast(int).sum(), "有净值", Nav["code"].n_unique(), "有明细的新股", ok.height)
    P = P.filter((c("age") >= 120) & ~c("etf"))
    q = P.filter(c("t0") >= date(2023, 5, 1))
    print(q.select("npast", "part").describe())
    b = pl.when(c("size") < 2).then(pl.lit("a<2")).when(c("size") <= 6).then(pl.lit("b2-6")).when(c("size") <= 15).then(pl.lit("c6-15")).otherwise(pl.lit("d>15"))
    q = q.with_columns(b=b, ok=c("part") >= 0.8)
    print(q.group_by("b").agg(n=pl.len(), part=c("part").mean(), ge80=c("ok").mean(), zero=(c("part") == 0).mean()).sort("b"))
    print(q.filter("ok").group_by("t0", "index").agg(npast=c("npast").first(), s=(c("b") == "b2-6").sum(), l=(c("b") == "d>15").sum()).sort("index", "t0"))
    print(P.with_columns(b=b).group_by("t0", "index").agg(s=(c("b") == "b2-6").sum(), l=(c("b") == "d>15").sum()).filter(c("s") + c("l") > 0).sort("index", "t0").filter((c("t0").dt.month() == 2)))


def tstat(x):
    x = np.asarray(x, float)
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 else float("nan")


def pone(t, df):
    """单侧 p（t 分布，数值积分，避免依赖 scipy）。"""
    from math import gamma, pi, sqrt
    if not np.isfinite(t):
        return float("nan")
    z = np.linspace(0, abs(t), 20001)
    f = gamma((df + 1) / 2) / (sqrt(df * pi) * gamma(df / 2)) * (1 + z**2 / df) ** (-(df + 1) / 2)
    a = float(np.trapezoid(f, z))
    return 0.5 - a if t > 0 else 0.5 + a


class World:
    def __init__(self, **old):
        self.U, self.share, self.R, self.ok, self.I, Nav, self.P = load(**old)
        E = lake.scan("d10_etf_nav").filter(c("code").is_in(list(ETF.values()))).select("code", "ret", d=c("ts").dt.date()).collect()
        self.days = sorted(E.filter(c("code") == "510300")["d"].to_list())
        ix = {d: i for i, d in enumerate(self.days)}
        self.ret, self.end = {}, {}
        for (k,), g in pl.concat([Nav.select("code", "ret", "d"), E.select("code", "ret", "d")]).group_by("code"):
            v = np.zeros(len(self.days))
            for d, r in g.select("d", "ret").iter_rows():
                if d in ix:
                    v[ix[d]] = r
            self.ret[k], self.end[k] = v, ix.get(g["d"].max(), bisect.bisect_right(self.days, g["d"].max()) - 1)

    def win(self, t0, lag=0):
        """申购日（含）之后一天到下一次申购日的收益下标。"""
        k = STARTS.index(t0)
        t1 = STARTS[k + 1] if k + 1 < len(STARTS) else DATA_END
        a = bisect.bisect_left(self.days, t0) + lag
        b = bisect.bisect_left(self.days, t1) + (lag if t1 < DATA_END else -1)
        return a + 1, min(b, len(self.days) - 1) + 1

    def fund_ret(self, code, ix, a, b):
        r, e = self.ret[code][a:b].copy(), self.end[code]
        if e < b - 1:
            r[max(e + 1 - a, 0):] = self.ret[ETF[ix]][max(e + 1, a):b]
        return r

    def basket(self, codes, ix, a, b):
        """等权买入持有的日收益。"""
        eq = np.cumprod(1 + np.array([self.fund_ret(k, ix, a, b) for k in codes]), axis=1).mean(0)
        return eq / np.concatenate([[1.0], eq[:-1]]) - 1

    def contrib(self, gain="gain", size_col="size"):
        """基金 × 季度的打新贡献（占起点规模的比例）。"""
        X = self.R.join(self.I, on="code").with_columns(pnl=c("shares") * c("price") * c(gain) / 1e8)
        rows = []
        for t0 in STARTS:
            t1 = STARTS[STARTS.index(t0) + 1] if t0 != STARTS[-1] else DATA_END
            g = X.filter((c("d") >= t0) & (c("d") < t1)).group_by("full").agg(pnl=c("pnl").sum())
            rows.append(g.with_columns(t0=pl.lit(t0)))
        return self.P.join(pl.concat(rows), on=["t0", "full"], how="left").with_columns(contrib=c("pnl").fill_null(0) / c(size_col))


def run_groups(W, S, L, start=date(2023, 5, 1), etf=False, indices=IDX, ms=3, ml=2, lag=0, P=None):
    """S、L 是筛选表达式。返回季度差、日度差、贡献差、组内只数、换手。"""
    P = (W.P if P is None else P).filter((c("age") >= 120) & (c("t0") >= start))
    if not etf:
        P = P.filter(~c("etf"))
    q, dsl, dse, dmk, prev, turn = [], [], [], [], {}, []
    for t0 in [t for t in STARTS if t >= start]:
        a, b = W.win(t0, lag)
        sl, se, mk, ns, nl, cs, cl, w = [], [], [], 0, 0, [], [], {}
        for ix in indices:
            g = P.filter((c("t0") == t0) & (c("index") == ix))
            s, l = g.filter(S), g.filter(L) if L is not None else g.head(0)
            if s.height < ms:
                continue
            rs, re_ = W.basket(s["code"].to_list(), ix, a, b), W.ret[ETF[ix]][a:b]
            se.append((rs, re_))
            w |= {k: 1 / s.height for k in s["code"]}
            if l.height >= ml:
                sl.append((rs, W.basket(l["code"].to_list(), ix, a, b)))
                mk.append(re_)
                ns, nl = ns + s.height, nl + l.height
                if "contrib" in s.columns:
                    cs.append(s["contrib"].mean()); cl.append(l["contrib"].mean())
        f = lambda z, j: np.mean([np.prod(1 + x[j]) - 1 for x in z])
        n = len(se)
        w = {k: v / n for k, v in w.items()} if n else {}
        turn.append(1 - sum(min(v, prev.get(k, 0)) for k, v in w.items()) if w else 0.0)
        prev = w
        q.append(dict(t0=t0, sl=f(sl, 0) - f(sl, 1) if sl else np.nan, se=f(se, 0) - f(se, 1) if se else np.nan, ns=ns, nl=nl,
                      cs=np.mean(cs) if cs else np.nan, cl=np.mean(cl) if cl else np.nan, turn=turn[-1]))
        if sl:
            dsl.append(np.mean([x - y for x, y in sl], axis=0)); dmk.append(np.mean(mk, axis=0))
        if se:
            dse.append(np.mean([x - y for x, y in se], axis=0))
    Q = pl.DataFrame(q, infer_schema_length=None)
    cat = lambda z: np.concatenate(z) if z else np.zeros(0)
    return Q, cat(dsl), cat(dse), cat(dmk)


def cost(Q):
    """每季费用：首次申购 0.15%，之后每单位换手 0.15% + 0.5%，最后一季赎回 0.25%。"""
    k = np.array([0.0065 * t for t in Q["turn"].to_list()])
    k[0] = 0.0015
    k[-1] += 0.0025
    return k


def stat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    t = tstat(x)
    return dict(ann=round(float(x.mean() * 4), 5), se=round(float(x.std(ddof=1) / np.sqrt(len(x)) * 4), 5), t=round(t, 2), p=round(pone(t, len(x) - 1), 4), nq=len(x),
                ex2=round(float(np.sort(x)[:-2].mean() * 4), 5), pos=round(float((x > 0).mean()), 2))


def summ(Q, dsl, dse):
    m = {}
    if np.isfinite(Q["sl"].to_numpy()).sum() > 2:
        m["SL"] = stat(Q["sl"].to_numpy())
        m["SL"]["p_boot"] = metrics.block_bootstrap_p(dsl, np.zeros(len(dsl)))
    net = Q["se"].to_numpy() - cost(Q)
    m["SE_gross"], m["SE_net"] = stat(Q["se"].to_numpy()), stat(net)
    m["contrib_S"], m["contrib_L"] = (round(float(np.nanmean(Q[k].to_numpy()) * 4), 5) for k in ("cs", "cl"))
    m["turn"], m["ns"], m["nl"] = round(float(Q["turn"][1:].mean()), 3), round(float(Q["ns"].mean()), 1), round(float(Q["nl"].mean()), 1)
    return m


def regress(W, D, ycol="y", fund_fe=False, lnsize=False):
    """y 对 contrib，指数×季度固定效应（可加基金固定效应），按季度聚类。"""
    y, X = D[ycol].to_numpy(), [D["contrib"].to_numpy()]
    if lnsize:
        X.append(np.log(D["size"].to_numpy()))
    X = np.column_stack(X)
    Z = np.column_stack([y, X])
    g1 = (D["index"] + D["t0"].cast(pl.String)).rank("dense").to_numpy().astype(int) - 1
    G = [g1] + ([D["full"].rank("dense").to_numpy().astype(int) - 1] if fund_fe else [])
    for _ in range(200 if fund_fe else 1):
        for g in G:
            n = np.bincount(g)
            Z = Z - np.column_stack([np.bincount(g, Z[:, j]) / n for j in range(Z.shape[1])])[g]
    y, X = Z[:, 0], Z[:, 1:]
    XX = np.linalg.inv(X.T @ X)
    b = XX @ X.T @ y
    e, q = y - X @ b, D["t0"].rank("dense").to_numpy().astype(int) - 1
    nG = q.max() + 1
    M = np.array([X[q == k].T @ e[q == k] for k in range(nG)])
    V = XX @ (M.T @ M) @ XX * nG / (nG - 1)
    se = float(np.sqrt(V[0, 0]))
    t = float(b[0] / se)
    return dict(b=round(float(b[0]), 3), se=round(se, 3), t=round(t, 2), p=round(pone(t, nG - 1), 4), p_vs1=round(pone((b[0] - 1) / se, nG - 1), 4), n=len(y), nq=int(nG))


def regdata(W, C):
    D = C.filter((c("age") >= 120) & ~c("etf") & (c("size") >= 0.5) & (c("t0") >= date(2023, 5, 1)))
    y = []
    for t0, code, ix in D.select("t0", "code", "index").iter_rows():
        a, b = W.win(t0)
        y.append(np.prod(1 + W.fund_ret(code, ix, a, b)) - np.prod(1 + W.ret[ETF[ix]][a:b]))
    return D.with_columns(y=pl.Series(y))


def hold1y(W, C):
    """4 批重叠：每季用 1/4 资金买当季合格的，持有 4 季，规模 > 10 或参与率 < 80% 时换出（钱放同指数 ETF 到这一批期满）。"""
    P = C.filter(~c("etf"))
    key = {(t, k): (s, p or 0) for t, k, s, p in P.select("t0", "code", "size", "part").iter_rows()}
    ts = [t for t in STARTS if t >= date(2023, 5, 1)]
    q, live = [], []
    for t0 in ts:
        g = P.filter((c("t0") == t0) & (c("age") >= 120) & c("size").is_between(2, 6) & (c("part") >= 0.8))
        live = [x for x in live if x[0] > 0]
        for x in live:
            x[1] = [(k, ix, on and (z := key.get((t0, k), (99, 0)))[0] <= 10 and z[1] >= 0.8) for k, ix, on in x[1]]
        G = g.group_by("index").len().filter(c("len") >= 3)["index"].to_list()
        live.append([4, [(k, ix, True) for k, ix in g.filter(c("index").is_in(G)).select("code", "index").iter_rows()]])
        a, b = W.win(t0)
        r = []
        for x in live:
            by = {}
            for k, ix, on in x[1]:
                m = np.prod(1 + W.ret[ETF[ix]][a:b])
                by.setdefault(ix, []).append(np.prod(1 + W.fund_ret(k, ix, a, b)) - m if on else 0.0)
            r.append(np.mean([np.mean(v) for v in by.values()]))
            x[0] -= 1
        q.append(np.mean(r))
    # 费用：一年一轮，申购 0.15% + 赎回 0.25%，折到每季
    return stat(np.array(q) - 0.001), stat(np.array(q))


def run():
    sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    W = World()
    C = W.contrib()
    P8 = c("part") >= 0.8
    S0, L0 = c("size").is_between(2, 6), c("size") > 15
    out = {}

    def go(name, S, L, params, **kw):
        Q, dsl, dse, dmk = run_groups(W, S, L, P=C, **kw)
        m = summ(Q, dsl, dse)
        out[name] = (Q, dsl, dse, dmk, m)
        rec(name, params, m)
        return m

    def rec(name, params, m):
        print(name, m, flush=True)
        trials.record(EXP, variant="rv_" + name, params=params | {"plan": sha[:12]}, metrics=m, sample="in_sample", note="复核后修正")

    go("M0", S0 & P8, L0 & P8, dict(S="2-6", L=">15", part=0.8, start="2023-05"))
    Q, dsl, dse, dmk, _ = out["M0"]
    pl.Config.set_tbl_rows(40)
    print(Q.with_columns(net=pl.Series(Q["se"].to_numpy() - cost(Q)), cdiff=c("cs") - c("cl")))
    x, y = (Q["cs"] - Q["cl"]).to_numpy(), Q["sl"].to_numpy()
    k = np.isfinite(x) & np.isfinite(y)
    hi = x >= np.median(x[k])
    print("S−L 与贡献差的相关", np.corrcoef(x[k], y[k])[0, 1], "高贡献季", y[k & hi].mean() * 4, "低贡献季", y[k & ~hi].mean() * 4)

    for nm, S, L in [("S1-3", c("size").is_between(1, 3), L0), ("S2-10", c("size").is_between(2, 10), L0), ("S3-10", c("size").is_between(3, 10), L0), ("L>10", S0, c("size") > 10), ("L>20", S0, c("size") > 20)]:
        go(nm, S & P8, L & P8, dict(band=nm, part=0.8))
    go("S<2_nopart", c("size") < 2, L0, dict(S="<2", L=">15", part=None))
    go("nopart", S0, L0, dict(part=None))
    for p in (0.6, 0.9):
        go(f"part{p}", S0 & (c("part") >= p), L0 & (c("part") >= p), dict(part=p))
    go("from2023-02_nopart", S0, L0, dict(part=None, start="2023-02"), start=date(2023, 2, 1))
    go("from2019-02_nopart", S0, L0, dict(part=None, start="2019-02"), start=date(2019, 2, 1))
    for ix in IDX[:3]:
        go(f"only_{ix}", S0 & P8, L0 & P8, dict(index=ix, ms=2, ml=1), indices=[ix], ms=2, ml=1)
    go("with_etf", S0 & P8, L0 & P8, dict(etf=True), etf=True)
    go("lag5", S0 & P8, L0 & P8, dict(lag=5), lag=5)
    n, g = hold1y(W, C)
    rec("hold1y", dict(hold="1y", cohorts=4, drop=">10 or part<0.8"), dict(SE_net=n, SE_gross=g))
    go("no_dead", S0 & P8 & (c("dead") == 0), L0 & P8 & (c("dead") == 0), dict(drop_dead=True))
    X = np.column_stack([np.ones(len(dmk)), dmk])
    b = np.linalg.lstsq(X, dsl, rcond=None)[0]
    adj = dsl - b[1] * dmk
    rec("beta_adj", dict(adj="daily beta to ETF"), dict(alpha_ann=round(float(b[0] * 243), 5), beta=round(float(b[1]), 4), p_boot=metrics.block_bootstrap_p(adj, np.zeros(len(adj)))))

    # 按上一季打新贡献排名
    prevt = {t: STARTS[i - 1] for i, t in enumerate(STARTS) if i}
    pc = C.select(c("t0").alias("tp"), "full", pc="contrib")
    CP = C.with_columns(tp=c("t0").replace_strict(prevt, default=None, return_dtype=pl.Date)).join(pc, on=["tp", "full"], how="left")
    CP = CP.filter((c("age") >= 120) & ~c("etf") & P8 & c("pc").is_not_null()).with_columns(rk=c("pc").rank("ordinal").over("t0", "index") / pl.len().over("t0", "index"))
    Q1, a1, b1, _ = run_groups(W, c("rk") > 2 / 3, c("rk") <= 1 / 3, start=date(2023, 8, 1), P=CP, ms=2, ml=2)
    rec("rank_prev_contrib", dict(sort="上一季打新贡献", top="1/3"), summ(Q1, a1, b1))

    # 随机挑 4 只（每个指数内不足时取全部，先随机挑指数再挑基金）
    rng = np.random.default_rng(0)
    pool = []
    for t0 in [t for t in STARTS if t >= date(2023, 5, 1)]:
        a, b_ = W.win(t0)
        g = C.filter((c("t0") == t0) & (c("age") >= 120) & ~c("etf") & S0 & P8)
        pool.append(np.array([np.prod(1 + W.fund_ret(k, ix, a, b_)) - np.prod(1 + W.ret[ETF[ix]][a:b_]) for k, ix in g.select("code", "index").iter_rows()]))
    sim = np.array([np.mean([rng.choice(x, 4, replace=False).mean() for x in pool]) * 4 for _ in range(2000)])
    rec("pick4", dict(pick=4, n=2000), dict(mean=round(float(sim.mean()), 5), p5=round(float(np.quantile(sim, .05)), 5), p95=round(float(np.quantile(sim, .95)), 5), neg=round(float((sim < 0).mean()), 3)))

    D = regdata(W, C)
    rec("reg_main", dict(fe="index×quarter"), regress(W, D))
    rec("reg_fundfe", dict(fe="+fund"), regress(W, D, fund_fe=True))
    rec("reg_close", dict(gain="首日收盘"), regress(W, regdata(W, W.contrib("gain_c"))))
    nxt = {t: STARTS[i + 1] for i, t in enumerate(STARTS[:-1])}
    s2 = W.P.select(c("t0").alias("tn"), "full", sz2="size")
    CN = C.with_columns(tn=c("t0").replace_strict(nxt, default=None, return_dtype=pl.Date)).join(s2, on=["tn", "full"], how="left")
    CN = CN.with_columns(contrib=c("pnl").fill_null(0) / c("sz2")).filter(c("contrib").is_not_null() & (c("sz2") >= 0.5))
    rec("reg_simsize", dict(size="当季末实际规模（前视）"), regress(W, regdata(W, CN)))
    rec("reg_lnsize", dict(ctrl="ln size"), regress(W, D, lnsize=True))
    rec("reg_trim1", dict(trim="top1%"), regress(W, D.filter(c("contrib") <= D["contrib"].quantile(0.99))))
    ss = [m["SL"]["ann"] for *_, m in out.values() if "SL" in m]
    print("S−L 为正的格子", sum(x > 0 for x in ss), "/", len(ss), "试验条数", trials.count(EXP))


def post():
    pl.Config.set_tbl_rows(60)
    W = World()
    C = W.contrib()
    S0, L0, P8 = c("size").is_between(2, 6), c("size") > 15, c("part") >= 0.8

    def rec(name, params, m):
        print(name, m, flush=True)
        trials.record(EXP, variant="rv_post_" + name, params=params, metrics=m, sample="in_sample", note="事后；复核后修正")

    # 1 基准核对：逐日收益连乘与净值比值（差额应等于分红、份额折算）
    E = lake.scan("d10_etf_nav").filter(c("code").is_in(list(ETF.values()))).select("code", "ret", "nav", d=c("ts").dt.date()).collect().sort("code", "d")
    E = E.with_columns(gap=c("ret") - (c("nav") / c("nav").shift(1).over("code") - 1))
    print(E.filter((c("gap").abs() > 0.001) & (c("d") >= date(2019, 1, 1))).select("code", "d", "ret", "gap"))
    print(E.filter(c("d") >= date(2019, 1, 1)).group_by("code", y=c("d").dt.year()).agg(r=(1 + c("ret")).product() - 1, n=pl.len()).sort("code", "y"))
    F = lake.scan("d10_fund_nav").filter(c("code").is_in(W.U["code"].to_list()) & (c("ts") >= pl.datetime(2019, 1, 1, time_zone="UTC"))).select("code", "ret", "nav", "ts").collect().sort("code", "ts")
    F = F.with_columns(gap=c("ret") - (c("nav") / c("nav").shift(1).over("code") - 1)).filter(c("gap").abs() > 0.001)
    print("基金净值比值与日收益不一致的天数", F.height, "其中日收益低于净值比值（可疑）", F.filter(c("gap") < -0.001).height, F.filter(c("gap") < -0.001).head(8))

    # 2 分指数、分季度
    for ix in IDX[:3]:
        Q, *_ = run_groups(W, S0 & P8, L0 & P8, P=C, indices=[ix], ms=2, ml=1)
        print(ix, [(str(t), round(x, 4), round(y, 4)) for t, x, y in Q.select("t0", "sl", "se").iter_rows()])
    # 3 主口径减去打新贡献差之后的剩余；费率差
    Q, dsl, dse, _ = run_groups(W, S0 & P8, L0 & P8, P=C)
    rec("resid", dict(), dict(SL_minus_contrib=stat((Q["sl"] - Q["cs"] + Q["cl"]).to_numpy()), SE_minus_contrib=stat((Q["se"] - Q["cs"]).to_numpy())))
    fee = pl.concat([pl.read_csv(raw_dir() / f"deep10_fund/{f}.csv", infer_schema=False) for f in ("meta", "meta_extra")]).select("code", fee=c("mgmt").cast(pl.Float64) + c("custody").cast(pl.Float64))
    X = C.filter((c("age") >= 120) & ~c("etf") & (c("t0") >= date(2023, 5, 1)) & P8).join(fee, on="code")
    print("现行管理+托管费率 S、L", X.filter(S0)["fee"].mean(), X.filter(L0)["fee"].mean(), "S 中已清盘", X.filter(S0)["dead"].sum(), "/", X.filter(S0).height)
    Y = C.filter((c("age") >= 120) & ~c("etf") & (c("t0") >= date(2023, 5, 1)))
    print("已清盘基金占比（规模<2、2-6、>6）", [(Y.filter(z)["dead"].sum(), Y.filter(z).height) for z in (c("size") < 2, S0, c("size") > 6)])
    # 4 回归：只在参与率 ≥80% 的基金里（只剩规模造成的差别）；安慰剂 = 组内打乱；逐年
    D = regdata(W, C)
    rec("reg_part80", dict(sample="part>=0.8"), regress(W, D.filter(P8)))
    rec("reg_part80_SL", dict(sample="part>=0.8 且 S 或 L"), regress(W, D.filter(P8 & (S0 | L0))))
    for y in (2023, 2024, 2025):
        rec(f"reg_{y}", dict(t0_year=y), regress(W, D.filter(c("t0").dt.year() == y)))
    rng = np.random.default_rng(1)
    z = []
    for _ in range(200):
        g = D.with_columns(u=pl.Series(rng.random(D.height))).sort("t0", "index", "u")
        h = D.sort("t0", "index")
        z.append(regress(W, h.with_columns(contrib=g["contrib"]))["b"])
    rec("reg_placebo", dict(n=200, how="指数×季度内打乱贡献"), dict(mean=round(float(np.mean(z)), 3), sd=round(float(np.std(z)), 3), max=round(float(np.max(z)), 3)))
    # 5 长样本分年
    Q, *_ = run_groups(W, S0, L0, P=C, start=date(2019, 2, 1))
    print(Q.with_columns(y=(c("t0") - pl.duration(days=31)).dt.year()).group_by("y").agg(sl=c("sl").sum(), se=c("se").sum(), n=pl.len()).sort("y"))
    a = Q.filter(c("t0") < date(2023, 2, 1))
    rec("2019-02_2023-01", dict(part=None), dict(SL=stat(a["sl"].to_numpy()), SE=stat(a["se"].to_numpy())))
    net = Q["se"].to_numpy() - cost(Q)
    for nm, k in (("2019-02_2022-01", (Q["t0"] < date(2022, 2, 1)).to_numpy()), ("2022-02_2026-04", (Q["t0"] >= date(2022, 2, 1)).to_numpy())):
        rec(nm, dict(part=None), dict(SL=stat(Q["sl"].to_numpy()[k]), SE_net=stat(net[k]), nl_min=int(Q["nl"].to_numpy()[k].min()), nl_max=int(Q["nl"].to_numpy()[k].max())))
    print(W.I.filter(c("d") >= date(2019, 2, 1)).with_columns(y=(c("d") - pl.duration(days=31)).dt.year()).group_by("y").agg(n=pl.len(), rate=c("rate").median(), gain=c("gain").median(), per_wan=c("per").sum() / 1e4).sort("y"))
    # 6 最后一期合格名单（看能不能执行）
    print(C.filter((c("t0") == date(2026, 2, 1)) & (c("age") >= 120) & ~c("etf") & S0 & P8).join(fee, on="code").select("code", "full", "size", "part", "fee").sort("full").rows())
    # 7 净值坏行：日收益记为 0 但单位净值变了的，改用净值比值（修正前登记为 post_fix_*）
    #   004190 在 2022-03-07～09 是单位净值错、日收益对（连乘能接上 03-10 的净值），日收益不是 0，不受影响
    F = lake.scan("d10_fund_nav").filter(c("code").is_in(W.U["code"].to_list())).select("code", "ret", "nav", d=c("ts").dt.date()).collect().sort("code", "d")
    F = F.with_columns(n=pl.int_range(pl.len()).over("code"), nr=c("nav") / c("nav").shift(1).over("code") - 1)
    B = F.filter((c("n") >= 120) & (c("d") >= date(2019, 2, 1)) & (c("ret") == 0) & c("nr").abs().is_between(0.001, 0.2, closed="none"))
    ix, k = {d: i for i, d in enumerate(W.days)}, 0
    for code, d, nr in B.select("code", "d", "nr").iter_rows():
        if d in ix:
            W.ret[code][ix[d]] = nr
            k += 1
    for nm, S, L, st in (("fix_M0", S0 & P8, L0 & P8, date(2023, 5, 1)), ("fix_2019", S0, L0, date(2019, 2, 1))):
        Q, a, b, _ = run_groups(W, S, L, P=C, start=st)
        rec(nm, dict(fix="日收益为 0 但净值变动的行改用净值比值", n=k), summ(Q, a, b))
    rec("fix_reg", dict(fix="同上", n=k), regress(W, regdata(W, C)))
    print("试验条数", trials.count(EXP))


def steps():
    """逐项打开复核后的修正。step0 应复现修正前登记的 M0、reg_main，不重复登记。603135 去重始终生效，影响另行打印。"""
    P8 = c("part") >= 0.8
    S, L = c("size").is_between(2, 6) & P8, (c("size") > 15) & P8
    for nm, old in (("step0", dict(old_cap=True, old_cls=True, old_ipo=FIXED_IPO)), ("step1_ratio", dict(old_cls=True, old_ipo=FIXED_IPO)), ("step2_cls", dict(old_ipo=FIXED_IPO)),
                    ("step3_600930_688809", dict(old_ipo=FIXED_IPO[2:])), ("step4_688347_688717", {})):
        W = World(**old)
        if nm == "step0":
            W.I = pl.concat([W.I, W.I.filter(c("code") == "603135")]).sort("d")
        C = W.contrib()
        Q, a, b, _ = run_groups(W, S, L, P=C)
        m = summ(Q, a, b) | {"reg": regress(W, regdata(W, C))}
        x, y = (Q["cs"] - Q["cl"]).to_numpy(), Q["sl"].to_numpy()
        hi = x >= np.median(x)
        print(nm, m, "相关", np.corrcoef(x, y)[0, 1], y[hi].mean() * 4, y[~hi].mean() * 4, flush=True)
        if nm != "step0":
            trials.record(EXP, variant="rv2_" + nm, params=dict(kept_old={k: str(v) for k, v in old.items()}), metrics=m, sample="in_sample", note="复核后修正，逐项累加；取代同日 rv_step*（那次误把 301387 也算作原先漏掉的）")


if __name__ == "__main__":
    {"check": check, "run": run, "post": post, "steps": steps}[sys.argv[1]]()
