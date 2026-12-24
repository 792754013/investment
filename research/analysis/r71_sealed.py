"""OPP-008 封存段最终检验（标准见 docs/research/OPP008-sealed-criteria.md）。交易规则与 r69_final 相同，只改三处计量缺陷：
0 点用前一天的成交补中间价；去掉"全天满 500 笔"过滤；补回 MKR / RESOLV / PROVE。
用法：r71_sealed.py hours 起 止 | c5m | feat | pred | check（在 2026-01～04 核对）| final（只跑一次）。c5m、feat、final 需要 LAB_UNSEAL=1。"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, date, datetime, timedelta, timezone

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import t as tdist

from lab import lake, trials
from r64_ltpanel import L, MK, last
from r67_xs2 import HS
from r67_xs2 import load as xload
from r68_port2 import D, Data, U, c_, sim, stat
from r69_final import boot, lever

WHY = "OPP-008 封存段最终检验，用户 2026-12-24 同意解封"
XT = {28: "MKR", 51: "RESOLV", 57: "PROVE"}  # 市场表快照里已没有的市场；价格与数量小数位之和恒为 6
MM = {m: (s, p, q) for m, (s, p, q) in MK.items()} | {m: (s, 0, 6) for m, s in XT.items()}
S0 = datetime(2026, 5, 1, tzinfo=UTC); W0 = datetime(2026, 4, 20, tzinfo=UTC)
C = ["lgb_12h", "lgb_24h"]; KW = dict(hl=5, band=.004, venue="lt", W=15, cap=5e4)


def ltmap():
    m = pl.read_parquet(D / "ltmap.parquet").select("sym", "okx"); return pl.concat([m, pl.DataFrame({"sym": list(XT.values()), "okx": list(XT.values())})])


def hday(d):
    ok = set(ltmap()["sym"]); t0 = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000)
    rd = lambda f: pl.scan_parquet(f).filter((c_("price") > 0) & (c_("ask_account_id") != c_("bid_account_id")))
    f0 = L / f"trades/{d - timedelta(1)}.parquet"; fr = [rd(L / f"trades/{d}.parquet")] + ([rd(f0).filter(c_("timestamp") >= t0 - 900_000)] if f0.exists() else [])
    x = pl.concat(fr).collect().sort("market_id", "timestamp"); w = t0 + np.arange(24) * 3_600_000; out = []
    for (m,), z in x.group_by("market_id", maintain_order=True):
        if m not in MM or MM[m][0] not in ok: continue
        s, pd, sd = MM[m]; t = z["timestamp"].to_numpy(); p = z["price"].to_numpy() / 10.0**pd; q = z["size"].to_numpy() * p / 10.0**sd; b = z["is_maker_ask"].to_numpy(); o = {"ts": w, "sym": [s] * 24}; sm = []
        for nm, k in (("buy", b), ("sell", ~b)):
            tt, pp, qq = t[k], p[k], q[k]
            if len(tt) == 0: break
            sm.append(last(tt, pp, w + 1000)); cq, cv = np.r_[0, np.cumsum(qq)], np.r_[0, np.cumsum(qq * pp)]; i, j = np.searchsorted(tt, w + 1000), np.searchsorted(tt, w + 900_000); g = cq[j] - cq[i]
            o[f"{nm}15"] = np.where(g > 0, (cv[j] - cv[i]) / np.maximum(g, 1e-9), np.nan); o[f"q{nm[0]}15"] = g
        if len(sm) < 2: continue
        o["mid"] = np.where(np.maximum(sm[0][1], sm[1][1]) < 600_000, (sm[0][0] + sm[1][0]) / 2, np.nan); out.append(pl.DataFrame(o))
    return pl.concat(out)


def hours(a, b):
    with ProcessPoolExecutor(5) as ex: r = pl.concat(list(ex.map(hday, [a + timedelta(i) for i in range((b - a).days + 1)], chunksize=4)))
    r.with_columns(ts=pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").cast(pl.Datetime("us", "UTC"))).sort("ts", "sym").write_parquet(D / f"lthour2_{a}.parquet"); print(r.shape)


def c5m():
    """封存段 5 分钟条，接在旧文件 2025-12 起的部分之后（滚动窗口按行数算，留足余量）；上市天数沿用旧文件的起点。"""
    old = pl.scan_parquet(D / "okx5m.parquet"); first = {r[0]: r[1] for r in old.group_by("inst_id").agg((c_("ts") - pl.duration(days=c_("age"))).min()).collect().rows()}
    q = lake.scan("okx_swap_1m", unseal=True, reason=WHY).filter(c_("ts") >= S0); ids = q.select("inst_id").unique().collect()["inst_id"].sort().to_list(); out = []
    for i in ids:
        d = q.filter(c_("inst_id") == i).sort("ts").collect(); f = first.get(i, d["ts"][0])
        g = d.group_by_dynamic("ts", every="5m").agg(open=c_("open").first(), high=c_("high").max(), low=c_("low").min(), close=c_("close").last(), vol=c_("vol_quote").sum(), rv=(c_("close").log().diff() ** 2).sum(), c1=c_("close").first(), h1=c_("high").first(), l1=c_("low").first())
        out.append(g.with_columns(inst_id=pl.lit(i), age=(c_("ts") - pl.lit(f)).dt.total_days()))
    n = pl.concat(out); o = old.filter(c_("ts") >= datetime(2025, 12, 1, tzinfo=UTC)).collect(); pl.concat([o.select(n.columns).cast(dict(n.schema)), n]).write_parquet(D / "okx5m_s.parquet", compression="zstd")
    e = n.group_by("inst_id").agg(c_("ts").max())["ts"]; print("品种", len(ids), "最晚", e.max(), "BTC 最晚", n.filter(c_("inst_id") == "BTC-USDT-SWAP")["ts"].max())


def feat():
    import r52_xs as x
    x.NT = 80; x.feat("okx5m_s.parquet", "xsfeat80_s.parquet", lo=dict(unseal=True, reason=WHY))
    n = pl.read_parquet(D / "xsfeat80_s.parquet"); o = pl.read_parquet(D / "xsfeat80.parquet").select(n.columns).cast(dict(n.schema))
    j = o.filter(c_("ts") >= W0).join(n.filter(c_("ts") >= W0), on=["ts", "inst_id"], suffix="_b")  # 两种算法在重叠段应一致
    print("重叠行", o.filter(c_("ts") >= W0).height, j.height, "差异", {k: round(float((j[k] - j[k + "_b"]).abs().fill_nan(None).max() or 0), 4) for k in ("ret2016", "sd7", "beta", "lage", "fund", "volr288")})
    pl.concat([o.filter(c_("ts") < W0), n.filter(c_("ts") >= W0)]).sort("ts", "inst_id").write_parquet(D / "xsfeat80_all.parquet", compression="zstd")


def pred():
    r, F = xload("xsfeat80_all.parquet"); Q = ["q_" + k for k in F]; ts = r["ts"].dt.epoch("s").to_numpy(); hr = (ts // 3600) % 2 == 0
    X = r.select(F + Q + ["mk1", "mk4", "mk24"]).to_numpy().astype("f4"); out = r.select("ts", "inst_id", "sd7", "beta", "rk"); Y = {h: r[f"e{h}"].to_numpy().astype("f8") for h in ("12h", "24h")}; del r
    P = dict(objective="l2", learning_rate=0.03, num_leaves=15, min_data_in_leaf=3000, feature_fraction=0.25, bagging_fraction=0.5, bagging_freq=1, lambda_l2=50, verbose=-1, max_bin=63); R = {k: np.full(len(ts), np.nan) for k in C}
    for a, b in ((U(2026, 4), U(2026, 7)), (U(2026, 7), U(2026, 10)), (U(2026, 10), U(2027, 1))):
        te = (ts >= a.timestamp()) & (ts < b.timestamp())
        for h in ("12h", "24h"):
            tr = (ts < a.timestamp() - (HS[h] + 1) * 3600) & np.isfinite(Y[h]) & hr; ds = lgb.Dataset(X[tr], Y[h][tr], params=P).construct()
            R[f"lgb_{h}"][te] = sum(lgb.train(P | {"seed": s}, ds, 250).predict(X[te]) / 2 for s in (1, 2))
        print(a.date(), int(te.sum()), flush=True)
    n = out.with_columns(**{k: pl.Series(v) for k, v in R.items()}).filter(c_("ts") >= U(2026, 4)); n.write_parquet(D / "xs2_pred_s.parquet", compression="zstd")
    j = pl.read_parquet(D / "xs2_pred.parquet").join(n.filter(c_("ts") < W0), on=["ts", "inst_id"], suffix="_b"); print("4 月与旧预测相关", {k: round(float(np.corrcoef(j[k], j[k + "_b"])[0, 1]), 5) for k in C})


def mk(a, b, lt, pred, px, hr, unseal):
    kw = dict(unseal=True, reason=WHY) if unseal else {}
    return Data(a, b, C, ltonly=lt, pred=pred, px=px, hr=hr, mp=ltmap(), fkw=kw)


def ltfund(d):
    inv = dict(zip(ltmap()["sym"], ltmap()["okx"] + "-USDT-SWAP")); f = pl.concat([pl.read_parquet(p) for p in sorted((D.parent / "lighter").glob("funding*.parquet"))]).unique(["ts", "sym"])
    f = f.with_columns(i=c_("sym").replace_strict(inv, default=None), t=(c_("ts").dt.epoch("s") - d.t0) // 3600).filter(c_("i").is_in(d.ids) & (c_("t") >= 0) & (c_("t") <= d.nT))
    FO = d.FU; d.FU = np.zeros_like(FO); has = set(f["i"]); d.FU[f["t"].to_numpy(), f["i"].replace_strict(d.ix, return_dtype=pl.Int64).to_numpy()] = f["rate"].to_numpy()
    for i in d.ids:
        if i not in has: d.FU[:, d.ix[i]] = FO[:, d.ix[i]]; print("用 OKX 资金费代替", i)


def day(n): m = len(n) // 24 * 24; return n[:m].reshape(-1, 24).sum(1)
def pt(x): return float(tdist.sf(x.mean() / x.std(ddof=1) * len(x)**.5, len(x) - 1))
F_ = lambda o: {k: float(v) for k, v in o.items()}


def report(a, b, pred, px, hr, unseal, tag):
    d = mk(a, b, True, pred, px, hr, unseal); ltfund(d); sg = d.S[C[0]] + d.S[C[1]]; n, t, c, g = sim(d, sg, **KW); x = day(n)
    print("Lighter 币数", len(d.ids), "天数", len(x), F_(stat(n, t)), "合计%", round(x.sum() * 100, 2), "成本", round(c.sum() / t.sum() * 1e4, 2), "p", round(pt(x), 4), "块重抽", boot(x))
    q = pl.DataFrame({"d": [d.t0 + i * 86400 for i in range(len(x))], "x": x}).with_columns(m=pl.from_epoch("d").dt.strftime("%Y-%m")); print(q.group_by("m").agg(p=(c_("x").sum() * 100).round(2)).sort("m").rows())
    eh = sim(d, sg, **KW, extra=2)[0]; e = day(eh); print("每边 +2bp", F_(stat(eh)), "合计%", round(e.sum() * 100, 2))
    for k in (1, 3, 5): print("  ", lever(x, k))
    o = mk(a, b, False, pred, px, hr, unseal); so = o.S[C[0]] + o.S[C[1]]; n2, t2, _, _ = sim(o, so, hl=5, band=.004, cost=2); y = day(n2); print("OKX 全部币 2bp：品种", len(o.ids), F_(stat(n2, t2)), "合计%", round(y.sum() * 100, 2), "p", round(pt(y), 4), "零成本合计%", round((y.sum() + t2[:len(y) * 24].sum() * 2e-4) * 100, 2))
    q.write_parquet(D / f"final_{tag}.parquet")
    trials.record("r51_short", variant=f"xs2_{tag}", sample="sealed" if unseal else "in_sample", params={k: str(v) for k, v in KW.items()}, metrics={"lighter": F_(stat(n, t)), "p": pt(x), "stress_sum": float(e.sum()), "okx80": F_(stat(n2, t2)), "p_okx": pt(y)}, note=WHY if unseal else "计量修正后的核对")


if __name__ == "__main__":
    warnings.simplefilter("ignore"); k = sys.argv[1]
    if k == "hours": hours(date.fromisoformat(sys.argv[2]), date.fromisoformat(sys.argv[3]))
    elif k in ("c5m", "feat", "pred"): globals()[k]()
    elif k == "check": report(U(2026, 1), U(2026, 5), "xs2_pred.parquet", "okx5m.parquet", "lthour2_2026-01-01.parquet", False, "check_C")
    elif k == "final":
        if (D / "final_sealed.parquet").exists(): sys.exit("已经跑过一次，不能再跑")
        b = min(pl.scan_parquet(D / "okx5m_s.parquet").filter(c_("inst_id") == "BTC-USDT-SWAP").select(c_("ts").max()).collect().item(), pl.scan_parquet(D / "lthour2_2026-05-01.parquet").select(c_("ts").max()).collect().item() + timedelta(hours=1)); b = b.replace(hour=0, minute=0, second=0, microsecond=0)
        print("检验段", S0, "～", b); report(S0, b, "xs2_pred_s.parquet", "okx5m_s.parquet", "lthour2_2026-05-01.parquet", True, "sealed")
