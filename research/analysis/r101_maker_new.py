"""冷门市场的新做市商到底赚不赚：从进场起全程跟踪，退出的也算。只用 2026-05 之前的数据。
mk：逐日算每个 市场×账户 的挂单额、净方向、10 分钟后新成交价毛利（BTC/ETH/SOL/HYPE 一直在前列，不算）。
co：队列。冷门 = 进场当天按过去 30 天成交额排第 11 名以后（不用未来排名）。做市商 = 首个冷门挂单日起 3 天内：挂单 ≥ 100 笔、≥ 5,000 美元，买卖净额 ≤ 50%，冷门成交里挂单 ≥ 70%。
从第 4 天起跟踪 30 / 60 天的真实盈亏（现金流 + 持仓按日末价），手续费按现行 Advanced：挂单 0.4bp、吃单 2.8bp；另列零手续费。首个挂单日须在 2025-07-31 以后（之前可能是老账户）。"""
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta

import numpy as np
import polars as pl

from lab import trials
from r90_acct_etl import L
from r91_acct_persist import D0, H0, O, c_, ffill, prices
from r92_acct_event import END, first

Q = O.parent / "mk"; TOP = [0, 1, 2, 24]; ND = 304


def mk(i):
    d = D0 + timedelta(i); o = Q / f"{d}.parquet"
    if o.exists(): return
    assert d <= END
    x = pl.scan_parquet(L / f"{d}.parquet").filter((c_("price") > 0) & (c_("ask_account_id") != c_("bid_account_id")) & (c_("market_id") < 2000) & ~c_("market_id").is_in(TOP)).select(m="market_id", ts="timestamp", px=c_("price").cast(pl.Float64), u="is_maker_ask", q=c_("price") * c_("size") / 1e6, a=pl.when("is_maker_ask").then("ask_account_id").otherwise("bid_account_id")).collect().sort("m", "ts"); r = []
    for _, z in x.partition_by("m", as_dict=True).items():
        t, p, u, q = (z[k].to_numpy() for k in ("ts", "px", "u", "q"))
        if u.all() or not u.any(): continue
        sg = np.where(u, -1, 1); v = sg * ((first(t[u], p[u], t + 600_000, 1_800_000) + first(t[~u], p[~u], t + 600_000, 1_800_000)) / 2 / p - 1); ok = np.isfinite(v); r.append(z.select("m", "a", "q").with_columns(sd=pl.Series(sg * q), ok=pl.Series(ok * q), g=pl.Series(np.where(ok, np.clip(v, -.05, .05), 0) * q)))
    pl.concat(r).group_by("m", "a").agg(c_("q", "sd", "ok", "g").sum(), n=pl.len()).with_columns(d=pl.lit(i, pl.Int32)).write_parquet(o)


def desc(v, wk, nm):
    v = np.asarray(v, float); s = np.sort(v)[::-1]; w = np.array([v[wk == k].mean() for k in np.unique(wk)]); r = {"户": len(v), "赚钱比例": round(float((v > 0).mean()), 2), "中位$": round(float(np.median(v)), 1), "均值$": round(float(v.mean())), "合计$": round(float(v.sum())), "去掉最赚5户$": round(float(s[5:].sum())), "去掉最赚最亏各5户$": round(float(s[5:-5].sum())), "10/90分位$": [round(float(x)) for x in np.quantile(v, [.1, .9])], "按进场周t": round(float(w.mean() / w.std(ddof=1) * len(w)**.5), 1) if len(w) > 2 else None}; print("  ", nm, r, flush=True); return r


def co():
    x = pl.concat([pl.read_parquet(f) for f in sorted(Q.glob("*.parquet"))]); f = pl.scan_parquet(O / "f_*.parquet").with_columns(d=((c_("h") - H0 - 1) // 24).clip(0).cast(pl.Int32)); mv = f.group_by("m", "d").agg(c_("g").cast(pl.Float64).sum()).collect(engine="streaming"); nm = int(mv["m"].max()) + 1; V = np.zeros((ND, nm)); V[mv["d"].to_numpy(), mv["m"].to_numpy()] = mv["g"].to_numpy(); C = np.vstack([np.zeros(nm), np.cumsum(V, 0)]); cold = np.zeros((ND, nm), bool)
    for d in range(ND): s = C[d] - C[max(d - 30, 0)]; cold[d] = np.argsort(np.argsort(-s)) >= 10
    x = x.with_columns(cold=pl.Series(cold[x["d"].to_numpy(), x["m"].to_numpy()])).filter("cold"); e = x.group_by("a").agg(d0=c_("d").min()).filter((c_("d0") >= 30) & (c_("d0") <= ND - 33)); w = x.join(e, on="a").filter(c_("d") < c_("d0") + 3).group_by("a", "d0").agg(c_("n", "q", "sd", "g", "ok").sum()).filter((c_("n") >= 100) & (c_("q") >= 5000) & (c_("sd").abs() <= .5 * c_("q")))
    y = f.join(w.select("a", "d0").lazy(), on="a", how="inner").group_by("a", "d0", "m", "d").agg(c_("ds").sum(), c_("cash", "g", "tk").cast(pl.Float64).sum()).collect(engine="streaming"); y = y.with_columns(cold=pl.Series(cold[y["d0"].to_numpy(), y["m"].to_numpy()])); s = y.filter(c_("cold") & (c_("d") >= c_("d0")) & (c_("d") < c_("d0") + 3)).group_by("a").agg(c_("g", "tk").sum()).filter(c_("tk") <= .3 * c_("g")); w = w.filter(c_("a").is_in(s["a"].implode())).sort("a"); y = y.filter(c_("a").is_in(w["a"].implode())); print("合格新做市商", w.height)
    ms, M = prices(); M = ffill(M); E = np.nan_to_num(np.vstack([M[24:ND * 24:24], M[-1:]])) / 1e6; mi = {m: i for i, m in enumerate(ms)}; ids = w["a"].to_numpy(); d0 = w["d0"].to_numpy(); n = len(ids); PN = {k: np.zeros((n, ND)) for k in ("cold", "all")}; MQ, TQ = (np.zeros((n, ND)) for _ in range(2)); EX = np.zeros((n, ND))
    for (a, m), z in y.sort("d").group_by("a", "m", maintain_order=True):
        if m not in mi: continue
        i = np.searchsorted(ids, a); ds, ca = np.zeros(ND), np.zeros(ND); d = z["d"].to_numpy(); ds[d] = z["ds"].to_numpy(); ca[d] = z["cash"].to_numpy(); po = np.cumsum(ds); v = po * E[:, mi[m]]; p = ca + v; p[1:] -= v[:-1]; PN["all"][i] += p
        if z["cold"][0]: PN["cold"][i] += p; MQ[i, d] += (z["g"] - z["tk"]).to_numpy(); TQ[i, d] += z["tk"].to_numpy(); EX[i] += np.abs(v)
    net = PN["cold"] - .4e-4 * MQ - 2.8e-4 * TQ; mo = x.filter(c_("a").is_in(w["a"].implode())).group_by("a", "d").agg(c_("q", "g", "ok").sum()); G, K = np.zeros((n, ND)), np.zeros((n, ND)); ai = np.searchsorted(ids, mo["a"].to_numpy()); G[ai, mo["d"].to_numpy()] = mo["g"].to_numpy(); K[ai, mo["d"].to_numpy()] = mo["ok"].to_numpy()
    su = lambda A, lo, hi, k: np.array([A[i, d0[i] + lo:d0[i] + hi].sum() for i in np.flatnonzero(k)]); R = {}; wk = d0 // 7
    per = {"全部": np.ones(n, bool), "2025 进场": d0 < 184, "2026 进场": d0 >= 184}
    for nm, k in per.items():
        q = su(MQ, 3, 33, k); act = np.array([(MQ[i, d0[i] + 23:d0[i] + 33] > 0).any() for i in np.flatnonzero(k)]); g, o = su(G, 3, 33, k), su(K, 3, 33, k); info = {"第24~33天还在做": round(float(act.mean()), 2), "户日均挂单$中位": round(float(np.median(q) / 30)), "10分钟毛利bp(合计)": round(float(g.sum() / o.sum() * 1e4), 2), "日末持仓$中位": round(float(np.median(su(EX, 3, 33, k) / 30)))}; print(nm, "第4~33天", info); R[nm] = {"info": info}
        for lab, A in (("扣费盈亏", net), ("零手续费盈亏", PN["cold"]), ("零手续费·含热门市场", PN["all"])): R[nm][lab] = desc(su(A, 3, 33, k), wk[k], lab)
        R[nm]["毛利口径扣费"] = desc(su(G, 3, 33, k) - .4e-4 * o, wk[k], "10分钟毛利−0.4bp（不含吃单平仓和持仓）")
    k = d0 <= ND - 63; R["60天"] = desc(su(net, 3, 63, k), wk[k], "第4~63天 扣费盈亏"); R["头3天"] = desc(su(net, 0, 3, per["全部"]), wk, "头 3 天 扣费盈亏")
    k = d0 <= ND - 44; a, b = su(net, 0, 14, k), su(net, 14, 44, k); W = wk[k]; print("先做 14 天，赚了才继续 → 之后 30 天"); R["赚了继续"] = desc(b[a > 0], W[a > 0], "前 14 天赚"); R["亏了继续"] = desc(b[a <= 0], W[a <= 0], "前 14 天亏"); o = np.argsort(-a); R["前1/4"] = desc(b[o[:len(o) // 4]], W[o[:len(o) // 4]], "前 14 天最好的 1/4")
    q3 = su(MQ, 0, 3, per["全部"]) / 3; b = su(net, 3, 33, per["全部"]); print("按头 3 天日均挂单额分组")
    for lo, hi in ((0, 1e4), (1e4, 1e5), (1e5, 1e12)): j = (q3 >= lo) & (q3 < hi); R[f"规模{lo:.0f}"] = desc(b[j], wk[j], f"{lo:.0f}~{hi:.0f}")
    np.savez(Q.parent / "maker_new.npz", ids=ids, d0=d0, net=net, cold=PN["cold"], MQ=MQ, TQ=TQ); trials.record("lt_follow", variant="maker_newcomer", sample="in_sample", params={"fee_bp": [.4, 2.8], "track": [30, 60]}, metrics=R, note="冷门市场新做市商队列，含退出者（描述性）")


if __name__ == "__main__":
    if sys.argv[1] == "mk":
        Q.mkdir(exist_ok=True)
        with ProcessPoolExecutor(8) as ex: list(ex.map(mk, range(ND)))
    else: co()
