"""用逐笔实付手续费重算 ACCT-source.md 第 2～4 部分的扣费口径。名单、筛选、毛利算法都不变，只换手续费；先复现旧数字再换。
口径：旧 = 挂单 0.4bp、吃单 2.8bp；实付 = lighter/fees 里各账户当天实际付的（含强平罚金和接入方费用）。用法：p2 | p3 | p4 | sel"""
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import numpy as np
import polars as pl

from lab import trials
from r91_acct_persist import D0, O, c_
from r101_maker_new import ND, Q, desc

FE = O.parent.parent / "lighter/fees"; ALL = ["mf", "tf", "lf", "fi"]
def fees(ds=None):
    ds = ds or [D0 + timedelta(i) for i in range(ND)]; return pl.concat([pl.read_parquet(FE / f"{d}.parquet").with_columns(d=pl.lit((d - D0).days, pl.Int32)) for d in ds])


def p2():
    from r95_acct_source import S
    s = pl.read_parquet(S / "sel.parquet").select("D", "a", "g"); al = s.select("a").unique(); f = pl.concat([pl.read_parquet(FE / f"{D0 + timedelta(i)}.parquet").join(al, on="a", how="semi").group_by("a").agg(c_("mq", "tq", *ALL).sum()).with_columns(d=pl.lit(i)) for i in range(30, ND)]).with_columns(D=((c_("d") - 30) // 14 * 14 + 30).cast(pl.Int32)); w = pl.read_parquet(S / "acctwin.parquet").select("g", "D", "a", "tot", "挂", "吃", "隔夜"); R = {}
    v = f.group_by("D", "a").agg(c_("mq", "tq", *ALL).sum()); w = w.join(v, on=["D", "a"], how="left").with_columns(c_("mq", "tq", *ALL).fill_null(0)).with_columns(net=c_("tot") - pl.sum_horizontal(ALL)); day = f.with_columns(fee=pl.sum_horizontal(ALL)); Z = np.load(O / "daily.npz"); ids, pnl = Z["ids"], Z["pnl"]
    for g in ("前50", "51~200", "中间200", "最差200", "吃单前50"):
        z = w.filter(c_("g") == g); top = z.group_by("a").agg(c_("net").sum())["net"].sort(descending=True); W = z.group_by("D").agg(c_("net").sum())["net"]; mem = s.filter(c_("g") == g).join(pl.DataFrame({"d": np.arange(30, ND)}).with_columns(D=((c_("d") - 30) // 14 * 14 + 30).cast(pl.Int32)), on="D"); mem = mem.with_columns(p=pl.Series(pnl[np.searchsorted(ids, mem["a"].to_numpy()), mem["d"].to_numpy()]).cast(pl.Float64)).join(day.select("a", c_("d").cast(pl.Int64), "fee"), on=["a", "d"], how="left").group_by("d").agg(n=c_("p").sum() - c_("fee").fill_null(0).sum())["n"]
        r = {"毛盈亏万": z["tot"].sum() / 1e4, "挂单毛利万": z["挂"].sum() / 1e4, **{f"{k}万": z[k].sum() / 1e4 for k in ALL}, "净盈亏万": z["net"].sum() / 1e4, "挂单费bp": z["mf"].sum() / z["mq"].sum() * 1e4, "挂单净bp": (z["挂"].sum() - z["mf"].sum()) / z["mq"].sum() * 1e4, "吃单费bp": z["tf"].sum() / z["tq"].sum() * 1e4, "吃单净万": (z["吃"].sum() - z["tf"].sum()) / 1e4, "日t": mem.mean() / mem.std() * mem.len()**.5, "赚钱窗口": f"{(W > 0).sum()}/{W.len()}", "账户窗口赚钱比例": (z["net"] > 0).mean(), "去最赚5户万": top[5:].sum() / 1e4}; r = {k: round(float(x), 2) if not isinstance(x, str) else x for k, x in r.items()}; R[g] = r; print(g, r)
    trials.record("lt_follow", variant="actual_fee_p2", sample="in_sample", params={}, metrics=R, note="第 2 部分扣逐笔实付手续费")


def p3():
    from r100_maker_small import DS, H, day
    with ProcessPoolExecutor(6) as ex: x = pl.concat(ex.map(day, DS))
    f = fees(DS).with_columns(d=pl.lit(D0) + pl.duration(days=c_("d"))).select(c_("m").cast(x["m"].dtype), "a", "d", "mq", "mf", fi0="fi"); x = x.join(f, on=["m", "a", "d"], how="left"); print("对接：挂单额差", round(float((x["mq"].fill_null(0) - x["q"]).abs().sum() / x["q"].sum()), 5))
    # 只对能估值的成交额扣费，和毛利口径一致
    x = x.with_columns(fa=c_("mf").fill_null(0) * c_("ok") / c_("q")); nd = len(DS); R = {}; pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(220); v = x.group_by("m").agg(c_("q").sum()).sort("q", descending=True).with_row_index("rk"); x = x.join(v.select("m", "rk"), on="m").with_columns(档=pl.when(c_("rk") < 2).then(pl.lit("1 BTC/ETH")).when(c_("rk") < 10).then(pl.lit("2 第3~10")).when(c_("rk") < 30).then(pl.lit("3 第11~30")).when(c_("rk") < 80).then(pl.lit("4 第31~80")).otherwise(pl.lit("5 其余")), ne=c_("g600") - c_("fa"), no=c_("g600") - .4e-4 * c_("ok")); nw = c_("d") >= date(2026, 3, 2)
    bp = lambda c, k=pl.lit(True): (c_(c).filter(k).sum() / c_("ok").filter(k).sum() * 1e4).round(2); tt = lambda c: x.group_by("档", "d").agg(b=c_(c).sum() / c_("ok").sum()).group_by("档").agg((c_("b").mean() / c_("b").std() * nd**.5).round(1).alias("t_" + c))
    t = x.group_by("档").agg(毛bp=bp("g600"), 实付费bp=bp("fa"), 费bp_1到2月=bp("fa", ~nw), 费bp_3到4月=bp("fa", nw), 旧净bp=bp("no"), 实付净bp=bp("ne"), 旧日净利=(c_("no").sum() / nd).round(0), 实付日净利=(c_("ne").sum() / nd).round(0)).join(tt("no"), on="档").join(tt("ne"), on="档").sort("档"); print(t); R["档"] = t.to_dicts()
    z = x.with_columns(h=~nw, 大=c_("rk") < 10).group_by("大", "a", "h").agg(c_("q", "ok", "g600", "ne", "no").sum(), dd=c_("d").n_unique()); n2 = sum(d >= date(2026, 3, 2) for d in DS)
    for big, lo in ((True, 1e7), (False, 5e5)):
        w = z.filter(c_("大") == big); p = w.filter(c_("h") & (c_("q") > lo) & (c_("dd") >= 6)).select("a", b0=c_("g600") / c_("ok") * 1e4).join(w.filter(~c_("h")).select("a", "ok", "g600", "ne", "no"), on="a", how="left").sort("b0", descending=True).with_row_index("i").with_columns(组=c_("i") * 4 // pl.len()); t = p.group_by("组").agg(账户=pl.len(), 还在=c_("ok").is_not_null().sum(), 后毛bp=bp("g600"), 旧赚钱比例=(c_("no") > 0).mean().round(2), 实付赚钱比例=(c_("ne") > 0).mean().round(2), 旧户日中位=(c_("no").median() / n2).round(1), 实付户日中位=(c_("ne").median() / n2).round(1)).sort("组"); print("前10大" if big else "第11名以后", t); R[f"延续_{big}"] = t.to_dicts()
    w = z.filter(~c_("大")); new = w.filter(~c_("h") & (c_("q") > 5e5)).join(w.filter("h").select("a"), on="a", how="anti"); r = {"新人": new.height, **{k: [round(float((new[c] > 0).mean()), 2), round(float(new[c].median() / n2), 1)] for k, c in (("旧", "no"), ("实付", "ne"))}}; print("新人 [赚钱比例, 户日中位]", r); R["新人"] = r; trials.record("lt_follow", variant="actual_fee_p3", sample="in_sample", params={"days": nd}, metrics=R, note="第 3 部分扣逐笔实付手续费")


def p4():
    # cold = 毛盈亏；MQ、TQ 只含冷门市场（按进场日排名）。冷门名单按 r101 同样算法重建
    Z = np.load(Q.parent / "maker_new.npz"); ids, d0, old, G0, MQ, TQ = (Z[k] for k in ("ids", "d0", "net", "cold", "MQ", "TQ")); n = len(ids); from r91_acct_persist import H0, prices
    f = pl.scan_parquet(O / "f_*.parquet").with_columns(d=((c_("h") - H0 - 1) // 24).clip(0).cast(pl.Int32)); mv = f.group_by("m", "d").agg(c_("g").cast(pl.Float64).sum()).collect(engine="streaming"); nm = int(mv["m"].max()) + 1; V = np.zeros((ND, nm)); V[mv["d"].to_numpy(), mv["m"].to_numpy()] = mv["g"].to_numpy(); C = np.vstack([np.zeros(nm), np.cumsum(V, 0)]); cold = np.zeros((ND, nm), bool)
    for d in range(ND): s = C[d] - C[max(d - 30, 0)]; cold[d] = np.argsort(np.argsort(-s)) >= 10
    me = pl.DataFrame({"a": ids, "d0": d0.astype("i4"), "i": np.arange(n)}); y = pl.concat([pl.read_parquet(FE / f"{D0 + timedelta(i)}.parquet").join(me, on="a").with_columns(d=pl.lit(i, pl.Int32)) for i in range(ND)]).filter(c_("m").is_in(prices()[0])); y = y.filter(pl.Series(cold[y["d0"].to_numpy(), y["m"].to_numpy()])).group_by("i", "d").agg(c_("mq", "tq", *ALL).sum()); A = {}
    for k in ("mq", "tq", *ALL): A[k] = np.zeros((n, ND)); A[k][y["i"].to_numpy(), y["d"].to_numpy()] = y[k].to_numpy()
    print("对接：挂单额", round(A["mq"].sum() / MQ.sum(), 4), "吃单额", round(A["tq"].sum() / TQ.sum(), 4)); fee = sum(A[k] for k in ALL); net = G0 - fee; nl = net + A["lf"]; su = lambda X, lo, hi, k: np.array([X[i, d0[i] + lo:min(d0[i] + hi, ND)].sum() for i in np.flatnonzero(k)]); wk = d0 // 7; al = np.ones(n, bool); R = {}
    for nm_, k in (("全部", al), ("2025 进场", d0 < 184), ("2026 进场", d0 >= 184)):
        s = {c: su(A[c], 3, 33, k).sum() for c in ("mq", "tq", *ALL)}; R[nm_] = {"费": {c: round(float(v)) for c, v in s.items()}, "挂单费bp": round(s["mf"] / s["mq"] * 1e4, 3), "吃单费bp": round(s["tf"] / s["tq"] * 1e4, 3)}; print(nm_, R[nm_])
        for lab, X in (("旧 0.4/2.8bp", old), ("实付", net), ("实付·不计强平罚金", nl), ("零手续费", G0)): R[nm_][lab] = desc(su(X, 3, 33, k), wk[k], lab)
    k = d0 <= ND - 44; a, b = su(net, 0, 14, k), su(net, 14, 44, k); R["赚了继续"] = desc(b[a > 0], wk[k][a > 0], "实付：前 14 天赚的人，之后 30 天")
    x = pl.concat([pl.read_parquet(p) for p in sorted(Q.glob("*.parquet"))]).filter(c_("a").is_in(pl.Series(ids).implode())).group_by("a", "d").agg(c_("g", "ok").sum()); G, K = np.zeros((n, ND)), np.zeros((n, ND)); i = np.searchsorted(ids, x["a"].to_numpy()); G[i, x["d"].to_numpy()] = x["g"].to_numpy(); K[i, x["d"].to_numpy()] = x["ok"].to_numpy()
    ac = np.array([(MQ[j, d0[j]:d0[j] + 14] > 0).sum() for j in range(n)]); q14, g14, k14, f14 = (su(X, 0, 14, al) for X in (MQ, G, K, A["mf"])); base = k & (ac >= 10) & (q14 >= 1.4e5); mg = g14 / np.maximum(k14, 1) * 1e4; m0 = f14 / np.maximum(q14, 1) * 1e4
    for lab, X, th in (("旧", old, .4), ("实付", net, m0)):
        p14 = su(X, 0, 14, al); b = su(X, 14, 44, al)
        for nm_, j in (("认真做的", base), ("毛利够付费且净赚", base & (mg > th) & (p14 > 0)), ("同上 2026", base & (mg > th) & (p14 > 0) & (d0 >= 184))): R[f"{lab}_{nm_}"] = desc(b[j], wk[j], f"{lab}·{nm_}")
    o = np.argsort(-su(net, 3, 33, al))[:5]; print("实付口径最赚 5 户", su(net, 3, 33, al)[o].round(), "其中 10 分钟挂单净利", (su(G, 3, 33, al) - su(A["mf"], 3, 33, al))[o].round()); trials.record("lt_follow", variant="actual_fee_p4", sample="in_sample", params={"fee": "actual vs .4/2.8"}, metrics=R, note="第 4 部分扣逐笔实付手续费")


def sel():
    """按扣费后的盈亏重新选人（其余条件同 r95），看选中之后 14 天扣费后的盈亏；毛盈亏选人作对照。"""
    from r91_acct_persist import MIN, feats
    from scipy.stats import spearmanr
    Z = dict(np.load(O / "daily.npz")); ids = Z["ids"]; F = np.zeros_like(Z["pnl"]); al = pl.DataFrame({"a": ids})
    for i in range(ND): y = pl.read_parquet(FE / f"{D0 + timedelta(i)}.parquet").join(al, on="a", how="semi").group_by("a").agg(pl.sum_horizontal(c_(ALL).sum()).alias("f")); F[np.searchsorted(ids, y["a"].to_numpy()), i] = y["f"].to_numpy()
    N = {**Z, "pnl": Z["pnl"] - F}; R = {}
    for lab, X in (("按毛盈亏选", Z), ("按净盈亏选", N)):
        P = {g: [] for g in ("前50", "51~200", "中间200", "最差200")}; W = []; top = {}; rc = []
        for D in range(30, ND, 14):
            f = feats(X, D, 30); k = np.flatnonzero((f["act"] >= 18) & (f["cum"] >= MIN) & (f["turn"] >= 3) & (f["ex"] >= 300)); o = k[np.argsort(-f["t"][k])]; m = max(len(o) // 2 - 100, 0); rc.append(spearmanr(f["t"][k], N["pnl"][k, D:D + 14].sum(1) / np.maximum(Z["ex"][k, D:D + 14].sum(1), 1000))[0])
            for g, ix in (("前50", o[:50]), ("51~200", o[50:200]), ("中间200", o[m:m + 200]), ("最差200", o[-200:])):
                q = N["pnl"][ix, D:D + 14]; P[g].append((q.sum(0), q.sum(), (q.sum(1) > 0).mean(), float(np.median(q.sum(1))), Z["pnl"][ix, D:D + 14].sum(), 1 - Z["tk"][ix, D:D + 14].sum() / max(Z["g"][ix, D:D + 14].sum(), 1)))
                for a, v in zip(ix, q.sum(1)): top[g, a] = top.get((g, a), 0) + v
        print(lab, "过去 t 与之后净收益秩相关", round(float(np.mean(rc)), 3)); R[lab] = {"秩相关": round(float(np.mean(rc)), 3)}
        for g, v in P.items(): d = np.concatenate([a[0] for a in v]); w = np.array([a[1] for a in v]); t5 = sorted((x for (h, _), x in top.items() if h == g), reverse=True); R[lab][g] = r = {"毛万": round(sum(a[4] for a in v) / 1e4), "净万": round(w.sum() / 1e4), "日t": round(float(d.mean() / d.std(ddof=1) * len(d)**.5), 1), "窗口": f"{(w > 0).sum()}/{len(w)}", "账户赚钱比例": round(float(np.mean([a[2] for a in v])), 2), "户中位$": round(float(np.median([a[3] for a in v]))), "去最赚5户万": round(sum(t5[5:]) / 1e4), "挂单占比": round(float(np.mean([a[5] for a in v])), 2), "2026净万": round(sum(a[1] for a in v[11:]) / 1e4)}; print("  ", g, r)
    trials.record("lt_follow", variant="actual_fee_reselect", sample="in_sample", params={"N": 30, "F": 14}, metrics=R, note="按扣费后盈亏重新选人")


if __name__ == "__main__": {"p2": p2, "p3": p3, "p4": p4, "sel": sel}[sys.argv[1]]()
