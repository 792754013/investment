"""D55 交易所下架、监控标签公告后做空（方案 docs/research/deep10/D55-plan.md）。只读 2026-05-01 之前。
用法：r125_delist_short.py plan（登记方案哈希）| run | post（事后诊断）| review（按独立复核意见加做，事后）。事件表和分钟线由 research/ingest/deep10_exevents.py 入湖。"""
import hashlib
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from lab import lake, trials
from lab.paths import REPO_ROOT

c = pl.col; END = datetime(2026, 5, 1, tzinfo=UTC); H = timedelta(hours=1); M = timedelta(minutes=1); PLAN = REPO_ROOT / "docs/research/deep10/D55-plan.md"; UNIT = 12000
OUT = Path.home() / "lab-data/deep10"; E0 = np.datetime64("2021-12-31T00:00", "m")
idx = lambda t: int((np.datetime64(t.replace(tzinfo=None), "m") - E0).astype(int))
def rec(v, p, m, note=""): trials.record("deep10_d55", variant=v, params=p, metrics=m, sample="in_sample", note=note); print(v, json.dumps(p, ensure_ascii=False), json.dumps(m, ensure_ascii=False), flush=True)


class Px:  # 每个合约一段连续分钟数组（事件窗口内），缺的分钟为 nan
    def __init__(s):
        s.m = lake.scan("d10_ex_min").collect(); s.c = {}; b = lake.scan("okx_swap_1m").filter(c("inst_id") == "BTC-USDT-SWAP").select("ts", "open", "high", "low", "close").collect().sort("ts"); s.btc = s.arr(b); s.f = {}
        s.bf = s.fund("ok", "BTC-USDT-SWAP")
    def arr(s, d):
        i = ((d["ts"].dt.replace_time_zone(None).to_numpy().astype("datetime64[m]") - E0).astype(int)); lo = i[0]; A = np.full((i[-1] - lo + 1, 4), np.nan); A[i - lo] = d.select("open", "high", "low", "close").to_numpy(); return lo, A
    def get(s, ven, sym, t):  # 只取公告前 1 小时到公告后 74 小时
        k = (ven, sym, t)
        if k not in s.c:
            q = c("ts").is_between(t - H, t + 74 * H)
            d = s.m.filter((c("ven") == ven) & (c("sym") == sym) & q).sort("ts") if ven != "ok" else lake.scan("okx_swap_1m").filter((c("inst_id") == sym) & q).select("ts", "open", "high", "low", "close").collect().sort("ts"); s.c[k] = s.arr(d) if len(d) else (0, np.empty((0, 4)))
        return s.c[k]
    def fund(s, ven, sym):
        if (ven, sym) not in s.f:
            l = lake.scan("d10_ex_fund").filter(c("sym") == sym) if ven == "by" else lake.scan("bn_swap_fund" if ven == "bn" else "okx_funding").filter(c("inst_id") == sym)
            s.f[ven, sym] = l.select("ts", "funding_rate").sort("ts").collect().rows()
        return s.f[ven, sym]


def win(P, a, n):
    lo, A = P; a -= lo; return A[max(a, 0):max(a + n, 0)]


def trade(X, e, hold=24, ent=5, stop=.25, side=15e-4, hedge=True, slip=.01):
    """一笔：返回 dict；没有进场价返回 None。"""
    t = e["ts"]; m0 = idx(t + timedelta(seconds=59, microseconds=999999)); P = X.get(e["ven"], e["sym"], t); w = win(P, m0 + ent, 5)
    if not len(w) or np.isnan(w).all() or t + hold * H + (ent + 6) * M > END: return None
    p0 = np.nanmean(w); b0 = np.nanmean(win(X.btc, m0 + ent, 5)); i0 = m0 + ent + 5; i1 = m0 + ent + hold * 60; Z = win(P, i0, i1 - i0); hi = Z[:, 1]; hit = np.flatnonzero(hi >= p0 * (1 + stop)) if stop else []; x = win(P, i1, 5); cut = False
    if len(hit):
        k = hit[0]; p1 = np.nanmax(hi[k:k + 2]) * (1 + slip); j1 = i0 + k; b1 = win(X.btc, j1, 1)[0, 3]; st = True
    else:
        st = False
        if len(x) and not np.isnan(x).all(): p1 = np.nanmean(x); j1 = i1 + 2; b1 = np.nanmean(win(X.btc, i1, 5))
        else: g = np.flatnonzero(~np.isnan(Z[:, 3])); p1 = Z[g[-1], 3]; j1 = i0 + g[-1]; b1 = win(X.btc, j1, 1)[0, 3]; cut = True
    ta = datetime.fromtimestamp((E0 + np.timedelta64(i0, "m")).astype("datetime64[s]").astype(int), UTC); tb = datetime.fromtimestamp((E0 + np.timedelta64(j1, "m")).astype("datetime64[s]").astype(int), UTC)
    fu = sum(r * (win(P, idx(q) - 1, 1)[0, 3] / p0 if len(win(P, idx(q) - 1, 1)) and not np.isnan(win(P, idx(q) - 1, 1)[0, 3]) else 1.) for q, r in X.fund(e["ven"], e["sym"]) if ta - 5 * M < q <= tb); fb = sum(r for q, r in X.bf if ta - 5 * M < q <= tb)
    pre = win(P, m0 - 1, 1); pre = pre[0, 3] if len(pre) else np.nan; gross = -(p1 / p0 - 1); hd = (b1 / b0 - 1 - fb - 14e-4) if hedge else 0.
    return dict(grp=e["grp"], ts=t, day=t.date(), tok=e["tok"], ven=e["ven"], sym=e["sym"], qv=e["qv24"], miss=p0 / pre - 1, gross=gross, btc=b1 / b0 - 1, fund=fu, net=gross + fu + hd - 2 * side, stop=st, cut=cut, t0=ta, t1=tb, leg=b1 / b0 - 1 - fb, mae=float(np.nanmax(hi) / p0 - 1) if len(hi) else 0.)


def sample(which, th=1e6, venues=("bn", "ok", "by"), cat=False, dd=24, top=None):
    p = lake.scan("d10_ex_perp").collect(); ev = lake.scan("d10_ex_events").collect(); r = c("pperp") / c("pspot")
    p = p.filter(c("ven").is_in(venues) & (c("nh") >= 12) & (c("pspot").is_null() | r.is_between(1 / 1.3, 1.3) | (c("grp").is_in(["bn", "tag", "tag0"]) & r.is_between(.7, 1.45))))
    p = p.filter(c("grp").is_in(which)).sort("qv24", descending=True).unique(["grp", "ts", "tok"], keep="first").filter(c("qv24") >= th)
    if top: p = p.filter(c("qv24") <= top)
    if not cat: p = p.filter(~((c("tok") == "CAT") & (c("grp") == "bybit")))
    o = []
    for e in p.sort("ts", "tok").iter_rows(named=True):
        if e["grp"] in ("okx", "bybit"):
            q = ev.filter((c("tok") == e["tok"]) & (c("ts") < e["ts"]) & (c("ts") > e["ts"] - dd * H) & c("grp").is_in(["bn", "tag", "tag0", "okx", "bybit"]))
            if len(q): continue
        o.append(e)
    return o


def pval(g):
    n = len(g); t = g.mean() / g.std(ddof=1) * n ** .5; R = np.random.default_rng(0); f = (R.choice([-1., 1.], (20000, n)) * g).mean(1); return t, max(float(stats.t.sf(t, n - 1)), float((1 + (f >= g.mean() - 1e-12).sum()) / 20001))


def summ(T, full=True, unit=UNIT):
    T = [t for t in T if t]; d = pl.DataFrame(T); D = d.group_by("day").agg(c("net").mean()).sort("day"); g = D["net"].to_numpy(); s = np.sort(d["net"].to_numpy())[::-1]; n = len(g); t, p = pval(g); R = lambda x: round(100 * float(x), 2)
    o = {"笔": len(s), "日": n, "按日均%": R(g.mean()), "t": round(float(t), 2), "p": round(p, 4), "每笔%": R(s.mean()), "中位%": R(np.median(s)), "去最好5笔%": R(s[5:].mean())}
    if full:
        se = g.std(ddof=1) / n ** .5; yr = (max(d["ts"]) - min(d["ts"])).days / 365.25; y = {k: [m, R(u), R(v)] for k, m, u, v in d.with_columns(y=c("ts").dt.year()).group_by("y").agg(pl.len(), c("net").mean(), s_=c("net").sum()).sort("y").iter_rows()}; bt = [k for k in y if y[k][2] == max(v[2] for v in y.values())][0]; tk = d.group_by("tok").agg(c("net").sum()).sort("net", descending=True)
        o |= {"按日标准差%": R(g.std(ddof=1)), "单侧95%上限%": R(g.mean() + stats.t.ppf(.95, n - 1) * se), "单侧95%下限%": R(g.mean() - stats.t.ppf(.95, n - 1) * se), "赚钱日占比": round(float((g > 0).mean()), 2), "胜率": round(float((s > 0).mean()), 2), "最差%": R(s[-1]), "最好%": R(s[0]), "毛%": R(d["gross"].mean()), "BTC%": R(d["btc"].mean()), "资金费%": R(d["fund"].mean()), "止损笔": int(d["stop"].sum()), "中途停牌笔": int(d["cut"].sum()), "最大逆行%": R(d["mae"].max()), "公告到进场%": R(d["miss"].mean()), "分年[笔,每笔%,合计%]": y, "去最好年按日均%": R(d.filter(c("ts").dt.year() != bt).group_by("day").agg(c("net").mean())["net"].mean()) if len(y) > 1 else None, "去最好3币每笔%": R(d.filter(~c("tok").is_in(tk["tok"][:3].to_list()))["net"].mean()), "年": round(yr, 2), "每年元": round(float(s.sum()) * unit / yr), "最差一天元": round(float(d.group_by("day").agg(c("net").sum())["net"].min()) * unit)}
    return o, d


def placebo(T):
    B = lake.scan("bn_swap_1h").filter(c("inst_id") == "BTCUSDT").select("ts", "open").collect(); bt = dict(B.rows()); a, b = [], []
    for t in T:
        if not t or t["ven"] != "bn": continue
        h = t["ts"].replace(minute=0, second=0, microsecond=0) + H; q = dict(lake.scan("bn_swap_1h").filter((c("inst_id") == t["sym"]) & (c("ts") >= h - timedelta(days=30)) & (c("ts") <= h)).select("ts", "open").collect().rows()); v = [-(q[u + 24 * H] / q[u] - 1) + bt[u + 24 * H] / bt[u] - 1 for u in (h - timedelta(days=k) for k in range(4, 29)) if u in q and u + 24 * H in q]
        if len(v) >= 10: a.append((t["day"], np.mean(v))); b.append(t["gross"] + t["btc"])
    d = pl.DataFrame({"day": [x[0] for x in a], "pl": [x[1] for x in a], "ev": b}).group_by("day").agg(pl.all().mean()); e = (d["ev"] - d["pl"]).to_numpy(); return {"日": len(d), "公告毛%": round(100 * d["ev"].mean(), 2), "平时毛%": round(100 * d["pl"].mean(), 2), "差%": round(100 * e.mean(), 2), "差p": round(pval(e)[1], 4)}


G = {"D55_OKX+Bybit": ("okx", "bybit"), "D59_监控标签": ("tag",)}
def run():
    X = Px(); ps = {}
    for g, w in G.items():
        S = sample(w); T = [trade(X, e) for e in S]; o, d = summ(T); ps[g] = o["p"]; rec("主_" + g, dict(hold=24, ent=5, stop=.25, side=15, th=1e6), o); d.write_parquet(OUT / f"d55_{w[0]}.parquet")
        with pl.Config(tbl_rows=100, tbl_cols=20, tbl_width_chars=220): print(d.select("grp", "ts", "tok", "ven", c("qv") / 1e6, *[(c(k) * 100).round(1) for k in ("miss", "gross", "btc", "fund", "net", "mae")], "stop", "cut"))
        rec("诊断_安慰剂_" + g, {}, placebo(T)); L = []
        def sens(name, SS=None, **k):
            q, _ = summ([trade(X, e, **k) for e in (SS if SS is not None else S)], False); L.append(q["按日均%"]); rec("敏感_" + g, dict(改=name), q)
        for h in (4, 12, 48, 72): sens(f"持有{h}h", hold=h)
        for q in (0, 15, 30, 60): sens(f"进场第{q}～{q + 5}分钟", ent=q)
        for th in (3e5, 3e6, 5e6): sens(f"门槛{th / 1e6}百万", sample(w, th))
        for s in (None, .15, .4): sens(f"止损{s}", stop=s)
        for s in (30, 50): sens(f"永续每边{s}bp", side=s * 1e-4)
        sens("不对冲", hedge=False); sens("只Binance永续", sample(w, venues=("bn",)))
        if "okx" in w: sens("加CAT", sample(w, cat=True)); sens("去重7天", sample(w, dd=168)); sens("只OKX", [e for e in S if e["grp"] == "okx"]); sens("只Bybit", [e for e in S if e["grp"] == "bybit"])
        else: sens("加2023-07首批", sample(("tag", "tag0"))); sens("去大币>5000万", sample(w, top=5e7))
        print(g, "网格为正比例", round(float(np.mean(np.array(L) > 0)), 2), "范围", min(L), max(L))
    a, b = sorted(ps, key=ps.get); print("Holm", {a: min(1, 2 * ps[a]), b: min(1, max(2 * ps[a], ps[b]))})
    q, _ = summ([trade(X, e) for w in G.values() for e in sample(w)]); rec("敏感_两组合并", {}, q); bn(X)


def bn(X):
    """Binance 下架组复算（第 6 节）。"""
    p = lake.scan("d10_ex_perp").filter(c("grp") == "bn").collect(); K = {}
    def hp(ds, i):
        if i not in K: K[i] = {t: (o, q, v) for t, o, q, v in lake.scan(ds).filter(c("inst_id") == i).select("ts", "open", "close", "quote_volume" if ds[0] == "b" else "vol_quote").collect().iter_rows()}
        return K[i]
    BT = hp("bn_swap_1h", "BTCUSDT"); A, B, dead = [], [], []
    for r in lake.scan("d10_ex_events").filter(c("grp") == "bn").sort("ts", "tok").collect().iter_rows(named=True):
        h0 = r["ts"].replace(minute=0, second=0, microsecond=0) + H; e = None
        for i, ds, v in ((r["tok"] + "USDT", "bn_swap_1h", "bn"), ("1000" + r["tok"] + "USDT", "bn_swap_1h", "bn"), (r["tok"] + "-USDT-SWAP", "okx_swap_1h", "ok")):
            if h0 in hp(ds, i): e = (i, ds, v); break
        if not e or h0 + 24 * H > END: continue
        P = hp(*e[1::-1]); v = [h0 + u * H for u in range(24) if h0 + u * H in P]; le = v[-1]; fu = sum(q for t, q in X.fund(e[2], e[0]) if h0 < t <= le + H); n = -(P[le][1] / P[h0][0] - 1) + BT[le][1] / BT[h0][0] - 1 + fu - .0044; q24 = sum(P[u][2] for u in P if h0 - 25 * H <= u < h0 - H)
        A.append(dict(ts=r["ts"], day=r["ts"].date(), tok=r["tok"], net=n, qv=q24)); f = dict(r, ven=e[2], sym=e[0], qv24=q24)
        if q24 == 0: dead.append(r["tok"]); continue
        t = trade(X, f, stop=None); B.append(t)
        if t: A[-1]["mnet"] = t["net"]
    a = summ([{k: v for k, v in x.items() if k != "mnet"} for x in A], False)[0]; rec("复算A_整点小时线", {}, a); live = [{k: v for k, v in x.items() if k != "mnet"} for x in A if x["qv"] > 0]; rec("复算A2_整点去掉停牌合约", dict(停牌=dead), summ(live, False)[0]); rec("复算B_第5分钟无止损", {}, summ(B)[0])
    o, d = summ([trade(X, e) for e in sample(("bn",))]); rec("复算C_本方案主口径", {}, o); d.write_parquet(OUT / "d55_bn.parquet"); rec("诊断_安慰剂_bn", {}, placebo(d.to_dicts()))


def post():
    """事后：换交易所复算、去掉单个币、逐日剔除、复算 A/B 差在哪、极端笔的分钟线。"""
    X = Px(); pr = lake.scan("d10_ex_perp").collect(); note = "事后"
    for g, w in {**G, "bn": ("bn",)}.items():
        S = sample(w); T = [trade(X, e) for e in S]; o, d = summ(T, False); y = []
        for e, t in zip(S, T):  # 同一事件换成成交额第二大的合约
            for q in pr.filter((c("grp") == e["grp"]) & (c("ts") == e["ts"]) & (c("tok") == e["tok"]) & (c("ven") != e["ven"]) & (c("qv24") > 2e5) & (c("nh") >= 12)).sort("qv24", descending=True).head(1).iter_rows(named=True):
                u = trade(X, q)
                if t and u: y.append((e["tok"], str(e["ts"])[:10], e["ven"], q["ven"], round(100 * t["net"], 1), round(100 * u["net"], 1)))
        df = np.array([a[4] - a[5] for a in y]); rec("事后_换交易所_" + g, {}, {"对": len(y), "差均值%": round(float(df.mean()), 2), "差绝对值中位%": round(float(np.median(abs(df))), 2), "差>3%的": [a for a in y if abs(a[4] - a[5]) > 3]}, note)
        D = d.group_by("day").agg(c("net").mean()).sort("day"); z = D["net"].to_numpy(); l = [(z.sum() - v) / (len(z) - 1) for v in z]; k = np.argsort(z)
        rec("事后_逐日剔除_" + g, {}, {"按日均最小%": round(100 * min(l), 2), "最大%": round(100 * max(l), 2), "最好3日": [(str(D["day"][int(i)]), round(100 * z[i], 1)) for i in k[::-1][:3]], "最差3日": [(str(D["day"][int(i)]), round(100 * z[i], 1)) for i in k[:3]], "去最好3日%": round(100 * float(np.sort(z)[:-3].mean()), 2)}, note)
    S = sample(("okx", "bybit")); rec("事后_D55去KDA", {}, summ([trade(X, e) for e in S if e["tok"] != "KDA"], False)[0], note); rec("事后_D55去MAX", {}, summ([trade(X, e) for e in S if e["tok"] != "MAX"], False)[0], note); rec("事后_D55去GFT(永续当天停牌)", {}, summ([trade(X, e) for e in S if e["tok"] != "GFT"], False)[0], note)
    S = [e for e in S if len(pr.filter((c("grp") == e["grp"]) & (c("ts") == e["ts"]) & (c("tok") == e["tok"])))]; rec("事后_D55门槛300万且每边50bp", {}, summ([trade(X, e, side=50e-4) for e in sample(("okx", "bybit"), 3e6)], False)[0], note)
    for tk in ("MAX", "KDA", "BSV"):
        for e in S:
            if e["tok"] != tk: continue
            m0 = idx(e["ts"] + timedelta(seconds=59)); p0 = np.nanmean(win(X.get(e["ven"], e["sym"], e["ts"]), m0 + 5, 5)); Z = win(X.get(e["ven"], e["sym"], e["ts"]), m0, 1450); k = int(np.nanargmax(Z[:, 1])); h = np.flatnonzero(Z[:, 1] >= p0 * 1.25); print(tk, str(e["ts"])[:16], "最高点在第", k, "分钟；首破 +25% 前后逐分钟（开高低收 ÷ 进场价）", None if not len(h) else np.round(Z[h[0] - 3:h[0] + 6] / p0, 3).tolist(), "每 2 小时收盘", np.round(Z[::120, 3] / p0, 3).tolist())


OBS = {"D55_OKX+Bybit": datetime(2024, 1, 1, tzinfo=UTC), "D59_监控标签": datetime(2023, 10, 1, tzinfo=UTC)}  # 观察期起点；终点都是 END
def altleg(T, full=False, live=False):
    """把 BTC 腿换成同期全部 Binance USDT 永续涨跌幅的中位数（进、出场各取之后第一个整点开盘；不含资金费，成本不变）。full：提前平仓的也按满 24 小时算（复核原做法）；live：去掉进场那小时没有成交的合约。"""
    B = lake.scan("bn_swap_1h").filter(c("inst_id").str.ends_with("USDT")).select("ts", "inst_id", "open", "quote_volume"); o = []; up = lambda t: t if t == t.replace(minute=0, second=0, microsecond=0) else t.replace(minute=0, second=0, microsecond=0) + H
    for t in T:
        if not t: continue
        a = up(t["t0"]); b = a + 24 * H if full else up(t["t1"]); m = 0.
        if a < b: q = B.filter((c("ts") == a) & (c("quote_volume") > (0 if live else -1))).join(B.filter(c("ts") == b), on="inst_id").select((c("open_right") / c("open") - 1).median()).collect().item(); m = float(q)
        o.append(t | dict(net=t["net"] - t["leg"] + m, leg=m))
    return o


def review():
    """事后（复核）：独立复核提出的变体，主口径不变。先打印主口径核对，不重复登记。"""
    X = Px(); note = "事后（复核）"; pr = lake.scan("d10_ex_perp").collect(); K = {}
    for g, w in G.items():
        S = sample(w); T = [trade(X, e) for e in S]; o, d = summ(T); s = d["net"].sum(); K[g] = (S, T); yr = (END - OBS[g]).days / 365.25; print("核对主口径", g, o); print("每年元：观察期", round(yr, 2), "年", round(s * UNIT / yr), "；原分母", o["年"], "年", o["每年元"])
        print("安慰剂漏掉的非 Binance 永续", [(t["tok"], t["ven"], round(100 * t["net"], 1)) for t in T if t and t["ven"] != "bn"]); print("无现货价", [e["tok"] for e, t in zip(S, T) if t and e["pspot"] is None], "价比在 1/1.3～1.3 外", [(e["tok"], str(e["ts"])[:10], round(e["pperp"] / e["pspot"], 3)) for e, t in zip(S, T) if t and e["pspot"] and not 1 / 1.3 <= e["pperp"] / e["pspot"] <= 1.3])
        for x in (.05, .10): rec("复核_止损滑点_" + g, dict(slip=x), summ([trade(X, e, slip=x) for e in S], False)[0], note)
        for nm, k in (("随平仓时刻", {}), ("固定24小时", dict(full=True)), ("固定24小时且去掉无成交合约", dict(full=True, live=True))): A = altleg(T, **k); rec("复核_全部永续中位数对冲_" + g, dict(对冲窗口=nm), summ(A, False)[0] | {"对冲腿均值%": round(100 * float(np.mean([t["leg"] for t in A])), 2)}, note)
    S, T = K["D55_OKX+Bybit"]; k0 = min(t["day"] for t in T if t["tok"] == "KDA")
    rec("复核_KDA两天并一天", {}, summ([t | dict(day=k0) if t["tok"] == "KDA" else t for t in T], False)[0], note)
    rec("复核_去重30天", dict(dd=720), summ([trade(X, e) for e in sample(("okx", "bybit"), dd=720)], False)[0], note)
    rec("复核_标签按提案", dict(hold=72, th=5e6, 对冲="全部永续中位数"), summ(altleg([trade(X, e, hold=72) for e in sample(("tag",), 5e6)]), False)[0], note)


def plan(): h = hashlib.sha256(PLAN.read_bytes()).hexdigest(); trials.record("deep10_d55", variant="plan", params={"sha256": h}, metrics={}, sample="in_sample"); print(h)


if __name__ == "__main__": {"plan": plan, "run": run, "post": post, "review": review}[sys.argv[1]]()
