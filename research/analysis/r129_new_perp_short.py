"""D61 新上线永续分散做空（docs/research/deep10/D61-plan.md）。
build [bn|okx]：小时线 → 按断档切段的矩阵（内存映射，放 lab-data/deep10/d61_<源>/）。
main：主口径；grid A|B|C：敏感性；placebo：老币对照；diag：拆解和单币极端情况。只读 2026-05-01 之前（lake.scan 不解封）。"""
import json
import sys
import warnings
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from lab import lake, metrics, trials
from lab.paths import raw_dir

c_ = pl.col; T0 = datetime(2020, 1, 1, tzinfo=UTC); END = datetime(2026, 5, 1, tzinfo=UTC); T = int((END - T0).total_seconds() // 3600); ND = T // 24
ROOT = Path("C:/Users/79275/lab-data/deep10"); EXP = "deep10_d61"; GAP = 240; M7 = ("C", "X", "H", "L", "V", "F")
day = lambda y, m, d=1: (datetime(y, m, d, tzinfo=UTC) - T0).days
# 2020-01-01 起第 k 天对应的星期（周一 = 0）
WD = lambda k: (k + 2) % 7
RENAMED = {"1000BTTC", "1000LUNC", "DODOX", "RENDER", "RAYSOL", "KAIA", "POL", "S", "VIC", "FORM", "A", "SKY", "G", "NOM", "D", "HEI", "AWE", "T", "COMBO", "MANTRA", "FRAX"}
NOFUND = {"BNX", "ICP", "TLM"}


def notcoin():
    """剔除名单：现行交易规则里类型不是 COIN 的，加已下架的指数、黄金代币、稳定币。NU、ANT、MDT 早年是加密币（第一段），现在的同名合约是股票（第二段，样本内没有）。"""
    S = json.load(open(raw_dir() / "deep10_bn_info/exchangeInfo_2026-12-25.json", encoding="utf-8"))["symbols"]
    return ({s["baseAsset"] for s in S if s["underlyingType"] != "COIN"} - {"NU", "ANT", "MDT"}) | {"DOTECO", "FOOTBALL", "BLUEBIRD", "XAUT", "PAXG", "USDC", "BTCDOM", "DEFI", "ALL"}


def build(src):
    out = ROOT / f"d61_{src}"; out.mkdir(parents=True, exist_ok=True); bn = src == "bn"; ds, fd = ("bn_swap_1h", "bn_swap_fund") if bn else ("okx_swap_1h", "okx_funding")
    vq = "quote_volume" if bn else "vol_quote"; suf = "USDT" if bn else "-USDT-SWAP"
    tr = lake.scan(ds).filter((c_(vq) > 0) & (c_("ts") >= T0) & (c_("ts") < END)).select("inst_id", h=(c_("ts") - T0).dt.total_hours().cast(pl.Int32)).sort("inst_id", "h").collect()
    tr = tr.with_columns(seg=((c_("h") - c_("h").shift(1)).over("inst_id") > GAP).fill_null(False).cum_sum().over("inst_id"))
    m = tr.group_by("inst_id", "seg").agg(first=c_("h").min(), last=c_("h").max(), n=pl.len()).sort("inst_id", "seg").with_row_index("j").with_columns(base=c_("inst_id").str.strip_suffix(suf)); N = m.height; del tr
    A = {k: np.lib.format.open_memmap(out / f"{k}.npy", "w+", np.float32, (T, N)) for k in M7}
    ids = m["inst_id"].unique(maintain_order=True).to_list(); bad = 0
    for a in range(0, len(ids), 60):
        b = ids[a:a + 60]; k = lake.scan(ds).filter(c_("inst_id").is_in(b) & (c_(vq) > 0) & (c_("ts") >= T0) & (c_("ts") < END)).with_columns(h=(c_("ts") - T0).dt.total_hours().cast(pl.Int32)).collect(); f = lake.scan(fd).filter(c_("inst_id").is_in(b) & (c_("ts") >= T0) & (c_("ts") < END)).collect().with_columns(h=(c_("ts").dt.epoch("s") - int(T0.timestamp()) + 1800) // 3600)
        for r in m.filter(c_("inst_id").is_in(b)).iter_rows(named=True):
            j, i0, i1 = r["j"], r["first"], r["last"] + 1; q = k.filter((c_("inst_id") == r["inst_id"]) & (c_("h") >= i0) & (c_("h") < i1)).sort("h"); h = q["h"].to_numpy() - i0; n = i1 - i0
            cl = np.full(n, np.nan); cl[h] = q["close"].to_numpy(); ix = np.where(np.isfinite(cl), np.arange(n), 0); cl = cl[np.maximum.accumulate(ix)]
            px = (q["quote_volume"] / q["volume"]).to_numpy() if bn else ((q["open"] + q["high"] + q["low"] + q["close"]) / 4).to_numpy(); hi, lo = q["high"].to_numpy(), q["low"].to_numpy(); bad += int(((px > hi * 1.001) | (px < lo * .999)).sum()); px = np.clip(px, lo, hi)
            for key, v, fill in (("X", px, None), ("H", hi, cl), ("L", lo, cl), ("V", q[vq].to_numpy(), 0.)):
                z = np.full(n, np.nan) if fill is None else (fill.copy() if isinstance(fill, np.ndarray) else np.zeros(n)); z[h] = v; A[key][:, j] = np.nan if key != "V" else 0; A[key][i0:i1, j] = z
            A["C"][:, j] = np.nan; A["C"][i0:i1, j] = cl; z = np.zeros(T); g = f.filter((c_("inst_id") == r["inst_id"]) & (c_("h") >= i0) & (c_("h") < i1)); np.add.at(z, g["h"].to_numpy(), np.nan_to_num(g["funding_rate"].to_numpy())); A["F"][:, j] = z
    for v in A.values(): v.flush()
    # 日频特征：第 d 天 00:00 已知
    V, F = A["V"], A["F"]; dv = np.zeros((ND, N)); df = np.zeros((ND, N)); r2 = np.zeros((ND, N)); rn = np.zeros((ND, N)); prev = np.full(N, np.nan)
    for d in range(ND):
        s = slice(24 * d, 24 * d + 24); dv[d] = V[s].sum(0, dtype=float); df[d] = F[s].sum(0, dtype=float); r = np.diff(np.log(np.vstack([prev, A["C"][s]]).astype(float)), axis=0); r2[d] = np.nansum(r**2, 0); rn[d] = np.isfinite(r).sum(0); prev = np.asarray(A["C"][24 * d + 23], float)
    cs = lambda x, n: (lambda k: np.stack([k[d] - k[max(d - n, 0)] for d in range(ND)]))(np.vstack([np.zeros((1, N)), np.cumsum(x, 0)]))
    np.savez(out / "day.npz", v7=cs(dv, 7) / 7, v30=cs(dv, 30) / 30, sig=np.sqrt(cs(r2, 30) / np.maximum(cs(rn, 30), 1)), f3=cs(df, 3) * 365 / 3); m.write_parquet(out / "meta.parquet"); print(src, "列", N, "均价越界", bad)


class D:
    def __init__(s, src="bn"):
        p = ROOT / f"d61_{src}"; s.src = src; [setattr(s, k, np.load(p / f"{k}.npy", mmap_mode="r")) for k in M7]; z = np.load(p / "day.npz"); s.v7, s.v30, s.sig, s.f3 = (z[k] for k in ("v7", "v30", "sig", "f3"))
        m = pl.read_parquet(p / "meta.parquet"); s.m = m; s.base = np.array(m["base"].to_list()); s.first = m["first"].to_numpy().astype(int); s.last = m["last"].to_numpy().astype(int); s.seg = m["seg"].to_numpy(); nc = notcoin(); s.nc = np.isin(s.base, list(nc)); s.btc = int(np.flatnonzero((s.base == "BTC") & (s.seg == 0))[0])


BASE = dict(a0=7, a1=60, minv=1e7, cap=.03, nmin=20, stop="half60", fmin=-.5, hedge="vw", cost=.0015, reb=0, volw=True, start=day(2021, 1), lag=1, extra=None, drop=(), hx=True)


def events(X, g):
    """每个合约最多一笔：(列, 成交小时, 出场小时)。只用 00:00 之前走完的数据。"""
    ok = ~X.nc & (X.first > (0 if X.src == "bn" else 24 * 19 + 24 * day(2022, 1)))
    if g["extra"] != "rename": ok &= (X.seg == 0) & ~np.isin(X.base, list(RENAMED))
    if g["extra"] != "nofund": ok &= ~np.isin(X.base, list(NOFUND)) | (X.src != "bn")
    ok &= ~np.isin(X.base, list(g["drop"])); E = []
    for j in np.flatnonzero(ok):
        if X.first[j] < 24 * 7: continue  # 数据起点就在的合约，不知道上线日
        f = X.first[j]
        for d in range(max(-(-f // 24) + g["a0"], g["start"]), ND):
            if 24 * d - f < 24 * g["a0"]: continue
            if 24 * d - f >= 24 * (g["a1"] - 15): break
            if 24 * d > X.last[j]: break
            if not (X.v7[d, j] > g["minv"] and X.f3[d, j] >= g["fmin"]): continue
            t = 24 * d + g["lag"]
            if t < T and np.isfinite(X.X[t, j]): dx = -(-(f + 24 * g["a1"]) // 24); E.append((int(j), t, 24 * dx + g["lag"])); break
    return E


def basket(X, d, g, kind):
    if kind == "btc": return np.array([X.btc]), np.ones(1)
    ex = X.nc | (X.seg > 0) | np.isin(X.base, list(RENAMED | (NOFUND if X.src == "bn" else set()))) if g["hx"] else X.nc  # 方案第 3 节：对冲篮子也要剔除名单；hx=False 是复核前的旧口径
    e = ~ex & (24 * d - X.first >= 24 * max(60, g["a1"])) & (X.last >= 24 * d) & (X.v30[d] > 0); j = np.flatnonzero(e); j = j[np.argsort(-X.v30[d, j])][:50]; w = X.v30[d, j] if kind == "vw" else np.ones(len(j)); return j, w / w.sum()


def sim(X, E, g):
    N = len(X.base); S = np.zeros(N); L = np.zeros(N); hf = np.ones(N); ep = np.full(N, np.nan); nx = np.full(N, np.inf); cash, eq = 1., 1.; k = g["cost"]; t0 = 24 * g["start"]; EQ = np.full(T, np.nan); GS = np.zeros(T); GL = np.zeros(T); leg = np.zeros(5); cr = np.zeros(N); worst = np.inf; dead = None
    EN = {}; [EN.setdefault(t, []).append((j, x)) for j, t, x in E]; EX = {}; run = np.zeros(N); info = []; ch = np.zeros(N); tk = g.get("track"); TR = np.full((T, len(tk)), np.nan) if tk is not None else None; NT = np.zeros((T, N), np.float32) if tk is not None else None; pend = {}; wk = np.zeros(N)
    def trade(arr, sgn, j, u, px):  # 把 j 的数量改到 u；sgn = −1 空、+1 多
        nonlocal cash
        dl = u - arr[j]; cash -= (sgn * dl * px).sum(); co = k * np.abs(dl * px); cash -= co.sum(); leg[4] -= co.sum() / eq; arr[j] = u; return co, dl * px
    def tgt(d, js):
        n = len(js); s = X.sig[d, js]; b = 1 / max(g["nmin"], n); return np.minimum(b * (np.clip(np.median(s) / np.maximum(s, 1e-9), .5, 2) if g["volw"] else np.ones(n)), g["cap"])
    for t in range(t0, T):
        a = np.flatnonzero(S); b = np.flatnonzero(L); eq0 = eq; d = t // 24; dn = 0.; c0 = cr.sum()
        if len(a):
            pc = np.asarray(X.C[t - 1, a], float); f = np.asarray(X.F[t, a], float); nota = S[a] * pc
            if g["extra"] == "nofund" and t % 24 == 0: f = np.where(np.isin(X.base[a], list(NOFUND)), -.0015, f)
            fu = nota * f; cash += fu.sum(); leg[2] += fu.sum() / eq0; cr[a] += fu / eq0
        if len(b): fl = L[b] * np.asarray(X.C[t - 1, b], float) * np.asarray(X.F[t, b], float); cash -= fl.sum(); leg[3] -= fl.sum() / eq0
        S0, L0 = S[a].copy(), L[b].copy(); prev_a = nota if len(a) else None; pb = np.asarray(X.C[t - 1, b], float) if len(b) else None; px = np.asarray(X.X[t], float); tp = {}  # 本小时成交价
        # 段尾了结：按最后收盘价
        for j in a[X.last[a] == t - 1]: q = float(X.C[t - 1, j]); co, dv = trade(S, -1, np.array([j]), 0., q); cr[j] -= co[0] / eq0; dn += dv[0]; tp[j] = q
        z = b[X.last[b] == t - 1]
        if len(z): trade(L, 1, z, 0., np.asarray(X.C[t - 1, z], float)); zq = dict(zip(z, np.asarray(X.C[t - 1, z], float)))
        else: zq = {}
        # 出场（到期后遇到没有成交的小时就顺延）
        x = [j for j in np.flatnonzero(S) if t >= EX[j] and np.isfinite(px[j])]
        if x: x = np.array(x); co, dv = trade(S, -1, x, 0., px[x]); cr[x] -= co / eq0; dn += dv.sum()
        # 减半
        h = np.array([j for j in np.flatnonzero(S) if j in pend and np.isfinite(px[j])], int)
        if len(h): m = np.array([pend.pop(j) for j in h]); hf[h] *= m; co, dv = trade(S, -1, h, S[h] * m, px[h]); cr[h] -= co / eq0; dn += dv.sum()
        n = [j for j, _ in EN.get(t, []) if np.isfinite(px[j]) and S[j] == 0]; EX |= {j: x for j, x in EN.get(t, []) if j in n}
        full = t % 24 == g["lag"] % 24 and (g["reb"] == "daily" or g["reb"] == WD(d)) and (len(n) or S.any())
        if n:
            n = np.array(n); js = np.r_[np.flatnonzero(S), n]; w = tgt(d, js)[-len(n):]; co, dv = trade(S, -1, n, w * eq0 / px[n], px[n]); cr[n] -= co / eq0; dn += dv.sum(); ep[n] = px[n]; hf[n] = 1; nx[n] = 1.6; wk[n] = px[n]
            info += [(int(j), t, float(px[j]), float(S[j] * px[j] / eq0)) for j in n]; run[n] = 0
        if full:
            js = np.flatnonzero(S); w = tgt(d, js) * hf[js] * eq0; o = np.isfinite(px[js]); co, _ = trade(S, -1, js[o], w[o] / px[js[o]], px[js[o]]); cr[js[o]] -= co / eq0; wk[js[o]] = px[js[o]]
        if g["hedge"] and (full or dn or n is not None and len(n)):
            js = np.flatnonzero(S); cur = np.flatnonzero(L); bj, bw = basket(X, d, g, g["hedge"])
            if not len(js): o = cur[np.isfinite(px[cur])]; trade(L, 1, o, 0., px[o])
            elif full: tot = (S[js] * np.where(np.isfinite(px[js]), px[js], X.C[t - 1, js])).sum(); u = np.zeros(N); u[bj] = bw * tot; al = np.union1d(cur, bj); al = al[np.isfinite(px[al])]; trade(L, 1, al, u[al] / px[al], px[al])
            elif dn > 0: o = np.isfinite(px[bj]); trade(L, 1, bj[o], L[bj[o]] + dn * bw[o] / px[bj[o]], px[bj[o]])
            elif dn < 0 and len(cur): o = cur[np.isfinite(px[cur])]; v = (L[o] * px[o]).sum(); trade(L, 1, o, L[o] * max(0., 1 + dn / v), px[o])
        # 盯市
        a2, b2 = np.flatnonzero(S), np.flatnonzero(L); ca, cb = np.asarray(X.C[t, a2], float), np.asarray(X.C[t, b2], float); eq = cash + (L[b2] * cb).sum() - (S[a2] * ca).sum(); EQ[t] = eq; GS[t] = (S[a2] * ca).sum() / eq; GL[t] = (L[b2] * cb).sum() / eq
        # 拆账（价格部分）：老仓位从上一收盘到成交价，新仓位从成交价到收盘
        if len(a) or len(a2):
            al = np.union1d(a, a2); q0 = np.zeros(N); q0[a] = S0; p0 = np.zeros(N); p0[a] = prev_a / np.where(S0 > 0, S0, 1) if len(a) else 0; pm = np.where(np.isfinite(px[al]), px[al], 0.)
            pm = np.array([tp.get(j, v) for j, v in zip(al, pm)]); cl = np.nan_to_num(np.asarray(X.C[t, al], float)); nt = pm == 0; pm = np.where(nt, cl, pm); g1 = -q0[al] * (pm - np.where(q0[al] > 0, p0[al], pm)) - S[al] * (cl - pm); cr[al] += g1 / eq0; leg[0] += g1.sum() / eq0
        z = a if len(a) else a2  # 多头腿这一小时的全部盈亏，按空头名义分摊到各币
        if tk is not None: TR[t] = cr[tk]; NT[t, a2] = S[a2] * ca / eq
        if len(z): v = nota if len(a) else S[a2] * ca; ch[z] += ((eq - eq0) / eq0 - (cr.sum() - c0)) * v / v.sum()
        if len(a2):
            hi, lo = np.asarray(X.H[t, a2], float), np.asarray(X.L[t, b2], float); e = cash + (L[b2] * lo).sum() - (S[a2] * hi).sum(); mm = .1 * (S[a2] * hi).sum() + .05 * (L[b2] * lo).sum(); worst = min(worst, e / mm)
            if e < mm: dead = t; EQ[t:] = 1e-9; break
            r = ca / ep[a2]; run[a2] = np.maximum(run[a2], hi / ep[a2])
            st = g["stop"]
            if st:
                for j, v in zip(a2, r):
                    if st == "half60" and hf[j] == 1 and v >= 1.6: pend[j] = .5
                    elif st == "exit60" and v >= 1.6: pend[j] = 0.
                    elif st == "half100" and hf[j] == 1 and v >= 2: pend[j] = .5
                    elif st == "multi60" and v >= nx[j]: pend[j] = .5; nx[j] = v * 1.6
    e = np.r_[1., EQ[t0:]]; dr = e[24::24] / e[:-24:24] - 1; lr = np.diff(np.r_[1., EQ[t0:]]) / np.r_[1., EQ[t0:-1]]; leg[1] = lr.sum() - leg[0] - leg[2] - leg[3] - leg[4]
    return dict(TR=TR, NT=NT, eq=EQ[t0:], dr=dr, gs=GS[t0:], gl=GL[t0:], leg=leg, cr=cr, ch=ch, run=run, worst=worst, dead=dead, info=info, dates=[(T0 + timedelta(days=g["start"] + i)) for i in range(len(dr))])


def summ(R, g, X, full=False):
    dr, dt = R["dr"], R["dates"]; p = metrics.perf(dr); e = np.r_[1., R["eq"]]; mdd = metrics.max_drawdown(e); y = metrics.by_year(dt, dr); mo = np.array([d.year * 12 + d.month for d in dt]); mr = np.array([np.prod(1 + dr[mo == k]) - 1 for k in np.unique(mo)]); x = R["cr"]; n = len(R["info"])
    o = {"年化": p["cagr"], "夏普": p["sharpe"], "回撤": mdd, "p": metrics.block_bootstrap_p(dr, np.zeros(len(dr)), block=30), "币数": n, "月均%": mr.mean() * 100, "月标准差%": mr.std(ddof=1) * 100, "月t": mr.mean() / mr.std(ddof=1) * len(mr)**.5, "月数": len(mr), "平均空头": R["gs"].mean(), "爆仓": R["dead"] is not None, "最低保证金倍数": R["worst"], "分年": {k: round(v, 3) for k, v in y.items()}}
    if full: cc = metrics.concentration(dt, dr); o |= {"去掉最好一年年化": cc["cagr_ex_best_year"], "最好年": cc["best_year"], "空头价格/多头价格/空头资金费/多头资金费/成本": [round(float(v), 3) for v in R["leg"]], "期末净值": float(R["eq"][-1])}
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in o.items()}


def rec(X, name, over=None, E=None, note="", full=False, quiet=False):
    g = BASE | (over or {}); E = events(X, g) if E is None else E; R = sim(X, E, g); o = summ(R, g, X, full); trials.record(EXP, variant=name, params={k: str(v)[:300] for k, v in (over or {}).items()}, metrics=o, sample="in_sample", note=note)
    if not quiet: print(name, {k: v for k, v in o.items() if k not in ("月数", "爆仓")} | ({"爆仓": True} if o["爆仓"] else {}), flush=True)
    return R, o, E


def grid():
    G = [(f"进{a}出{b}", dict(a0=a, a1=b)) for a in (3, 7, 14, 21) for b in (30, 45, 60, 90) if (a, b) != (7, 60)]
    G += [("成交额300万", dict(minv=3e6)), ("成交额3000万", dict(minv=3e7)), ("上限2%", dict(cap=.02)), ("上限5%", dict(cap=.05)), ("不减半", dict(stop=None)), ("+60%全平", dict(stop="exit60")), ("+100%减半", dict(stop="half100")), ("每60%减半", dict(stop="multi60"))]
    G += [("资金费不过滤", dict(fmin=-9e9)), ("资金费≥-20%", dict(fmin=-.2)), ("资金费≥0", dict(fmin=0.)), ("对冲等权", dict(hedge="ew")), ("对冲BTC", dict(hedge="btc")), ("不对冲", dict(hedge=None)), ("成本5bp", dict(cost=.0005)), ("成本30bp", dict(cost=.003))]
    G += [(f"周{'一二三四五六日'[k]}调仓", dict(reb=k)) for k in range(1, 7)] + [("每天调仓", dict(reb="daily")), ("不调仓", dict(reb=None)), ("不按波动", dict(volw=False)), ("2020-03起", dict(start=day(2020, 3))), ("2022起", dict(start=day(2022, 1))), ("晚24小时", dict(lag=25)), ("含改名重上", dict(extra="rename")), ("含缺资金费", dict(extra="nofund"))]
    return G


def match(X, E, seed, k=5):
    """老币对照：同一时刻、成交额和波动最接近的 5 个老币里抽 1 个。"""
    rng = np.random.default_rng(seed); busy = {}; out = []
    for j, t, x in sorted(E, key=lambda e: e[1]):
        d = t // 24; ok = ~X.nc & (24 * d - X.first >= 24 * 180) & (X.last >= t) & np.isfinite(X.X[t]) & (X.v7[d] > 0); ok[[q for q, u in busy.items() if u >= t]] = False; q = np.flatnonzero(ok); ds = np.abs(np.log(X.v7[d, q] / X.v7[d, j])) + 2 * np.abs(np.log(X.sig[d, q] / X.sig[d, j])); s = int(rng.choice(q[np.argsort(ds)[:k]])); busy[s] = x; out.append((s, t, x))
    return out


if __name__ == "__main__":
    warnings.simplefilter("ignore"); cmd = sys.argv[1]
    if cmd == "build": build(sys.argv[2])
    elif cmd == "main":
        X = D(); R, o, E = rec(X, "主口径", full=True); cr = R["cr"] + R["ch"]; np.savez(ROOT / "d61_main.npz", **{k: R[k] for k in ("eq", "dr", "gs", "gl", "leg", "cr", "ch", "run")}, E=np.array(E)); print(json.dumps(o, ensure_ascii=False, indent=0))
        top = X.base[np.argsort(-cr)[:10]].tolist(); print("最赚", [(X.base[j], round(cr[j] * 100, 2)) for j in np.argsort(-cr)[:10]], "\n最亏", [(X.base[j], round(cr[j] * 100, 2)) for j in np.argsort(cr)[:10]]); rec(X, "去掉最赚10个币", dict(drop=top), full=True)
    elif cmd == "grid":
        X = D(); G = grid(); k, n = int(sys.argv[2]), int(sys.argv[3])
        only = sys.argv[4].split(",") if len(sys.argv) > 4 else None  # 补跑指定项
        for name, ov in G[k::n]:
            if not only or name in only: rec(X, name, ov)
    elif cmd == "placebo":  # 老币对照：20 组，和主口径同时刻同规则
        X = D(); E = events(X, BASE); m0 = sim(X, E, BASE); a, b = int(sys.argv[2]), int(sys.argv[3]); Q = []
        for sd in range(a, b): R = sim(X, match(X, E, sd), BASE); o = summ(R, BASE, X, True); Q.append(R["dr"]); print(sd, o["年化"], o["夏普"], o["回撤"], o["分年"], o["空头价格/多头价格/空头资金费/多头资金费/成本"], flush=True)
        np.save(ROOT / f"d61_pl_{a}.npy", np.array(Q))
    elif cmd == "plsum":
        Q = np.vstack([np.load(p) for p in sorted(ROOT.glob("d61_pl_*.npy"))]); z = np.load(ROOT / "d61_main.npz")["dr"]; dt = [(T0 + timedelta(days=BASE["start"] + i)) for i in range(len(z))]; P = [metrics.perf(q) for q in Q]; av = Q.mean(0); df = z - av
        o = {"组数": len(Q), "老币年化中位": np.median([p["cagr"] for p in P]), "老币年化范围": [min(p["cagr"] for p in P), max(p["cagr"] for p in P)], "老币夏普中位": np.median([p["sharpe"] for p in P]), "老币回撤中位": np.median([p["max_dd"] for p in P]), "平均组分年": metrics.by_year(dt, av), "差年化算术": df.mean() * 365, "差夏普": df.mean() / df.std() * 365**.5, "差p": metrics.block_bootstrap_p(df, np.zeros(len(df)), block=30), "差分年": metrics.by_year(dt, df)}
        trials.record(EXP, variant="老币对照20组", params={"k": 5, "seeds": len(Q)}, metrics=o, sample="in_sample"); print(json.dumps(o, ensure_ascii=False, default=float))
    elif cmd == "okx": X = D("okx"); rec(X, "OKX同规则", dict(start=day(2022, 1)), full=True)
