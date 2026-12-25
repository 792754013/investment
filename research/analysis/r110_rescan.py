"""旧方向重审与新线索（方案 docs/research/RESCAN-2026-12-plan.md）。用法：r110_rescan.py a|b|c|e。只读 2026-05-01 之前。"""
import json
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from lab import lake, trials
from lab.metrics import max_drawdown

c = pl.col; H = Path.home() / "lab-data/lighter"; END = datetime(2026, 5, 1, tzinfo=UTC)
def rec(v, p, m, note=""): trials.record("r110_rescan", variant=v, params=p, metrics=m, sample="in_sample", note=note); print(v, p, json.dumps(m, ensure_ascii=False), flush=True)
def tst(x): x = np.asarray(x, float); return round(float(x.mean() / x.std(ddof=1) * len(x) ** .5), 2) if len(x) > 2 else None


def a():
    f = pl.read_parquet(H / "funding.parquet").with_columns(c("ts").dt.truncate("1h")).filter(c("ts") < END); syms = [s for s in f["sym"].unique().sort().to_list()]
    T0 = datetime(2025, 7, 1, tzinfo=UTC); n = int((END - T0).total_seconds() // 3600); hx = lambda e: ((e - pl.lit(T0)).dt.total_hours())
    ids = [s + "USDT" for s in syms]; k = lake.scan("bn_swap_1h").filter(c("inst_id").is_in(ids) & (c("ts") >= T0) & (c("ts") < END)).select("ts", "inst_id", "open", "close").collect()
    fb = lake.scan("bn_swap_fund").filter(c("inst_id").is_in(ids) & (c("ts") >= T0) & (c("ts") < END)).collect().with_columns(c("ts").dt.truncate("1h"))
    x = pl.concat([pl.read_parquet(p) for p in sorted((H / "hexec").glob("*.parquet"))]).filter(c("sym").is_in(syms)); J = {s: i for i, s in enumerate(syms)}
    def mat(d, col, key, fill=np.nan):
        M = np.full((n, len(syms)), fill); d = d.with_columns(i=hx(c("ts"))).filter(c("i").is_between(0, n - 1)); M[d["i"].to_numpy(), [J[s.removesuffix("USDT") if key == "inst_id" else s] for s in d[key]]] = d[col].to_numpy(); return M
    bo, bc = mat(k, "open", "inst_id"), mat(k, "close", "inst_id"); FB = mat(fb, "funding_rate", "inst_id", 0.); FL = mat(f, "rate", "sym", 0.); lb, lbq, ls, lsq, ll, lv = (mat(x, q, "sym", 0. if q in ("bq", "sq", "vol") else np.nan) for q in ("b10", "bq", "s10", "sq", "last", "vol"))
    for M in (ll,):  # 没有成交的小时沿用上一价
        for i in range(1, n): M[i] = np.where(np.isnan(M[i]), M[i - 1], M[i])
    cs = lambda M: np.vstack([np.zeros(len(syms)), np.cumsum(M, 0)]); CB, CL, CV = cs(FB), cs(FL), cs(lv); print("币", len(syms), "币安有价", int((~np.isnan(bc)).any(0).sum()))
    def sim(th=.4, lk=72, slots=10, step=8, extra=0., ex=0.):
        pos, pnl, by, nt, tr = {}, np.zeros(n), {}, 0, []; comp = dict(资金费=0., 价差=0., 成本=0.)
        for h in range(max(lk, 24), n):
            # 结算 h 点的资金费：持仓跨过 h 点才算
            for j, p in pos.items():
                g = p["s"] * (FB[h, j] * p["qb"] * bo[h, j] - FL[h, j] * p["ql"] * ll[h - 1, j]) if not np.isnan(bo[h, j]) else 0.; pnl[h] += g; p["f"] += g
            if h % step == 0:
                d = ((CB[h + 1] - CB[h + 1 - lk]) - (CL[h + 1] - CL[h + 1 - lk])) / lk * 8760
                for j in list(pos):
                    p = pos[j]; dead = np.isnan(bo[h, j])
                    if p["s"] * d[j] <= ex or dead or h > n - step:
                        xb = bc[h - 1, j] if dead else bo[h, j]; xl = (ls if p["s"] > 0 else lb)[h, j]; xl = ll[h, j] if np.isnan(xl) else xl  # s=1：空币安多 Lighter
                        xb = p["mb"] if np.isnan(xb) else xb; g = p["s"] * (-(xb - p["mb"]) * p["qb"] + (xl - p["ml"]) * p["ql"]); k_ = 7e-4 * p["qb"] * xb + extra * p["ql"] * xl; pnl[h] += g - k_; comp["价差"] += p["pp"] + g; comp["成本"] -= p["k"] + k_; comp["资金费"] += p["f"]; t = p["pp"] + g + p["f"] - p["k"] - k_; tr.append((syms[j], t, h - p["h"])); by[syms[j]] = by.get(syms[j], 0) + t; del pos[j]
                if h <= n - step - 24:
                    for j in np.argsort(-np.abs(np.nan_to_num(d))):
                        if len(pos) >= slots or abs(d[j]) < th: break
                        s = 1 if d[j] > 0 else -1; pl_, q_ = ((lb, lbq) if s > 0 else (ls, lsq)); pr = pl_[h, j]
                        if j in pos or np.isnan(bo[h, j]) or np.isnan(pr) or q_[h, j] < 5000 or CV[h, j] - CV[h - 24, j] < 1e6 or abs(pr / bo[h, j] - 1) > .05: continue
                        N = 1 / slots; p = dict(s=s, qb=N / bo[h, j], ql=N / pr, mb=bo[h, j], ml=pr, f=0., pp=0., k=N * (7e-4 + extra), h=h); pnl[h] -= p["k"]; pos[j] = p
            for j, p in pos.items():
                b_, l_ = bc[h, j], ll[h, j]
                if np.isnan(b_): continue
                g = p["s"] * (-(b_ - p["mb"]) * p["qb"] + (l_ - p["ml"]) * p["ql"]); p["mb"], p["ml"] = b_, l_; p["pp"] += g; pnl[h] += g
        D = pnl[: n // 24 * 24].reshape(-1, 24).sum(1); mo = [float(D[i:i + 30].sum()) for i in range(0, len(D), 30)]; z = sorted(by.values(), reverse=True); yr = len(D) / 365; v = [t for _, t, _ in tr]; bl = [D[i:i + 7].sum() for i in range(0, len(D) - 6, 7)]
        return {"年化%": round(D.sum() / yr * 100, 1), "周t": tst(bl), "最大回撤%": round(100 * float(np.max(np.maximum.accumulate(np.r_[0, D.cumsum()]) - np.r_[0, D.cumsum()])), 1), "去最好月%": round(100 * (D.sum() - max(mo)), 1), "去最好3币%": round(100 * (D.sum() - sum(z[:3])), 1), "合计%": round(100 * D.sum(), 1), "笔": len(tr), "持有h中位": float(np.median([t[2] for t in tr])) if tr else None, "胜率": round(np.mean(np.array(v) > 0), 2) if v else None, **{q: round(100 * u, 1) for q, u in comp.items()}, "逐月%": [round(100 * m, 1) for m in mo], "最好币": sorted(by.items(), key=lambda t: -t[1])[:3], "最差币": sorted(by.items(), key=lambda t: t[1])[:3]}
    rec("A主", dict(th=.4, lk=72), sim())
    for th, lk in ((.2, 72), (.8, 72), (.4, 24), (.4, 168)): r = sim(th, lk); rec("A敏感", dict(th=th, lk=lk), {q: r[q] for q in ("年化%", "周t", "最大回撤%", "去最好月%", "去最好3币%", "笔", "资金费", "价差", "成本")})
    r = sim(extra=2e-4); rec("A压力", dict(lighter_extra_bp=2), {q: r[q] for q in ("年化%", "周t", "最大回撤%")})


def b():
    n = lake.scan("news_items").filter((c("source") == "binance_delist") & c("title").str.contains(r"(?i)^Binance (Will Delist|Announced the .* Vote to Delist)") & ~c("title").str.contains("(?i)option|futures|margin|pairs")).sort("known_at").collect(); ev = []
    for t, s in n.select("known_at", "title").iter_rows():
        z = re.split(r"(?i)will delist", s)[-1]; z = re.split(r" on \d| \(", z)[0]; ev += [(t, w) for w in re.findall(r"\b[0-9A-Z]{2,12}\b", z) if w not in ("BUSD", "USDT", "ON", "AND")]
    K = {}; bn = set(lake.scan("bn_swap_1h").select(c("inst_id").unique()).collect()["inst_id"]); ok = set(lake.scan("okx_swap_1h").select(c("inst_id").unique()).collect()["inst_id"])
    def px(i, src): 
        if i not in K:
            d = lake.scan(src).filter(c("inst_id") == i).select("ts", "open", "close").sort("ts").collect(); fd = lake.scan("bn_swap_fund" if src[0] == "b" else "okx_funding").filter(c("inst_id") == i).select("ts", "funding_rate").collect(); K[i] = ({t: (o, q) for t, o, q in d.iter_rows()}, fd["ts"].to_list(), fd["funding_rate"].to_numpy())
        return K[i]
    BT = px("BTCUSDT", "bn_swap_1h")[0]; rows = []; miss = []
    for t, w in ev:
        h0 = t.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1); cand = [(w + "USDT", "bn_swap_1h"), ("1000" + w + "USDT", "bn_swap_1h"), (w + "-USDT-SWAP", "okx_swap_1h")]; got = None
        for i, src in cand:
            if (i in bn or i in ok) and h0 in px(i, src)[0]: got = (i, src); break
        if not got: miss.append(w); continue
        P, ft, fr = px(*got); pre = P.get(h0 - timedelta(hours=1), (np.nan,) * 2); o0 = P[h0][0]
        for hold in (24, 72, 168):
            e = h0 + timedelta(hours=hold)
            if e > END: continue
            v = [u for u in range(hold) if h0 + timedelta(hours=u) in P]; le = h0 + timedelta(hours=v[-1]); x1 = P[le][1]; b1 = BT[le][1] / BT[h0][0] - 1; fu = sum(q for a_, q in zip(ft, fr) if h0 < a_ <= le + timedelta(hours=1)); worst = max(P[h0 + timedelta(hours=u)][1] for u in v) / o0 - 1
            rows.append((t.date(), t.year, w, got[1][:2], hold, o0 / pre[0] - 1, -(x1 / o0 - 1) + b1 + fu - .0030 - .0014, -(x1 / o0 - 1), fu, worst, len(v) < hold))
    d = pl.DataFrame(rows, schema=["day", "y", "sym", "src", "hold", "pre", "net", "gross", "fund", "worst", "cut"], orient="row"); d.write_parquet(H.parent / "short/r110_delist.parquet"); print("事件币", len(ev), "无合约", len(miss))
    for hold in (72, 24, 168):
        z = d.filter(c("hold") == hold); g = z.group_by("day").agg(c("net").mean()).sort("day")["net"].to_numpy(); s = np.sort(z["net"].to_numpy())[::-1]; yrs = 4.2
        rec("B主" if hold == 72 else "B敏感", dict(hold=hold), {"笔": len(s), "公告日": len(g), "每笔%": round(100 * s.mean(), 2), "中位%": round(100 * float(np.median(s)), 2), "按日均%": round(100 * g.mean(), 2), "按日t": tst(g), "去最好5笔均%": round(100 * s[5:].mean(), 2), "胜率": round((s > 0).mean(), 2), "最差%": round(100 * s[-1], 1), "持有中最大逆行%": round(100 * z["worst"].max(), 1), "每笔3万年净额元": round(s.sum() * 30000 / yrs), "公告当小时涨跌%": round(100 * float(z["pre"].mean()), 1), "资金费%": round(100 * float(z["fund"].mean()), 2), "分年": {str(y): [m, round(100 * u, 1)] for y, m, u in z.group_by("y").agg(pl.len(), c("net").mean()).sort("y").iter_rows()}})


def cc():
    I = {"沪深300": "H00300", "中证500": "H00905", "中证1000": "H00852"}; nav = lake.scan("fund_enh_nav").filter(c("ts") < END).select("ts", "code", "idx", "ret").collect(); L = lake.scan("idx_long").select("ts", "index", "close").collect()
    pm = lake.scan("fund_e1_meta").collect(); pn = lake.scan("fund_e1_nav").collect(); print(pm.columns, pn.columns)
    for k, ic in I.items():
        ix = L.filter(c("index") == ic).sort("ts").with_columns(r=c("close") / c("close").shift() - 1).select("ts", "r"); z = nav.filter(c("idx") == k).with_columns(c("ts").dt.truncate("1d")).sort("code", "ts").with_columns(n=pl.int_range(pl.len()).over("code")).filter((c("n") >= 120) & (c("ts") >= datetime(2015, 1, 1, tzinfo=UTC))); ix = ix.with_columns(c("ts").dt.truncate("1d"))
        z = z.join(ix, on="ts"); m = z.with_columns(m=c("ts").dt.strftime("%Y-%m")).group_by("code", "m").agg(f=(1 + c("ret")).product() - 1, i=(1 + c("r")).product() - 1, nd=pl.len()).filter(c("nd") >= 10).with_columns(x=c("f") - c("i")); M = m.group_by("m").agg(c("x").mean(), n=pl.len()).sort("m")
        def s(M): return {"月均超额%": round(100 * M["x"].mean(), 3), "年化%": round(1200 * M["x"].mean(), 2), "t": tst(M["x"]), "月": len(M)}
        out = {"对全收益指数": s(M), "2023起": s(M.filter(c("m") >= "2023")), "只数": [int(M["n"][0]), int(M["n"][-1])], "分年%": {y: round(100 * v, 1) for y, v in M.with_columns(y=c("m").str.slice(0, 4)).group_by("y").agg(c("x").sum()).sort("y").iter_rows()}}
        if k == "沪深300":
            kc = [q for q in pm.columns if q in ("kind", "cat", "asset", "type", "cls")][0]; code = pm.filter((c(kc) == k))["code"].to_list(); rc = [q for q in pn.columns if q in ("ret", "nav_ret", "r")][0]
            p = pn.filter(c("code").is_in(code)).with_columns(c("ts").dt.truncate("1d"), m=c("ts").dt.strftime("%Y-%m")).filter(c("ts") < END).group_by("code", "m").agg(f=(1 + c(rc)).product() - 1, nd=pl.len()).filter(c("nd") >= 10).group_by("m").agg(p=c("f").median()); q = m.group_by("m").agg(c("f").mean()).join(p, on="m").sort("m").with_columns(x=c("f") - c("p")); out["对普通基金"] = s(q); out["对普通基金2023起"] = s(q.filter(c("m") >= "2023"))
        # 延续性：每年末按过去 12 个月超额排序，看下一年
        w = m.with_columns(y=c("m").str.slice(0, 4).cast(int)).group_by("code", "y").agg(c("x").sum(), n=pl.len()).filter(c("n") >= 4); v = w.join(w.with_columns(y=c("y") + 1).select("code", "y", x0="x"), on=["code", "y"]).filter(c("y") <= 2026).with_columns(q=(c("x0").rank("ordinal").over("y") - 1) * 3 // pl.len().over("y")); g = v.group_by("y", "q").agg(c("x").mean()).pivot("q", index="y", values="x").sort("y"); g = g.filter(pl.all_horizontal(c("0", "2").is_not_null())); e = (g["2"] - g["0"]).to_numpy(); out["前1/3减后1/3，下一年%"] = {"均值": round(100 * e.mean(), 2), "年": len(e), "为正年": int((e > 0).sum()), "t": tst(e)}
        rec("C", dict(index=k), out)


def e():
    def summ(ts, r, name):
        r = np.array(r); d = np.array([(ts[i + 1] - ts[i]).total_seconds() / 86400 for i in range(len(r))]); o = {}
        for lab, a_ in (("全程", datetime(2000, 1, 1, tzinfo=UTC)), ("最近12个月", END - timedelta(days=365)), ("最近6个月", END - timedelta(days=182))):
            k = np.array([t >= a_ for t in ts[1:]]); eq = np.cumprod(1 + r[k]); yr = d[k].sum() / 365; o[lab] = {"年化%": round(100 * (eq[-1] ** (1 / yr) - 1), 1), "最大回撤%": round(100 * abs(max_drawdown(np.r_[1, eq])), 1), "为负段占比": round(float((r[k] < 0).mean()), 2), "段": int(k.sum()), "起": str(ts[1:][int(np.argmax(k))].date())}
        rec("E", dict(vault=name), o)
    j = httpx.post("https://api.hyperliquid.xyz/info", json={"type": "vaultDetails", "vaultAddress": "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"}, timeout=30).json(); p = dict(j["portfolio"])["allTime"]; q = [(datetime.fromtimestamp(a_[0] / 1000, UTC), float(a_[1]), float(b_[1])) for a_, b_ in zip(p["accountValueHistory"], p["pnlHistory"])]; q = [u for u in q if u[0] < END and u[1] > 1e6]; summ([u[0] for u in q], [(q[i + 1][2] - q[i][2]) / q[i][1] for i in range(len(q) - 1)], "HLP")
    j = httpx.get("https://mainnet.zklighter.elliot.ai/api/v1/pnl?by=index&value=281474976710654&resolution=1d&start_timestamp=1737000000&end_timestamp=1777593600&count_back=500", timeout=60).json()["pnl"]; j = [u for u in j if u["timestamp"] < END.timestamp()]
    print([{k: u[k] for k in ("timestamp", "trade_pnl", "trade_spot_pnl", "inflow", "outflow", "pool_pnl", "pool_inflow", "pool_outflow", "pool_total_shares", "staking_pnl")} for u in j[::60]])
    pn = np.array([u["trade_pnl"] + u["trade_spot_pnl"] for u in j]); fl = np.array([u["inflow"] - u["outflow"] for u in j]); V = pn + fl; print("累计口径？ 盈亏单调性", (np.diff(pn) < 0).mean(), "净值首尾", V[0], V[-1]); T = [datetime.fromtimestamp(u["timestamp"], UTC) for u in j]; i0 = int(np.argmax(V > 1e6)); summ(T[i0:], [(pn[i + 1] - pn[i]) / V[i] for i in range(i0, len(j) - 1)], "LLP")


{"a": a, "b": b, "c": cc, "e": e}[sys.argv[1]]()
