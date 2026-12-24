"""OPP-008 中周期方案的冻结版与封存段最终检验（规则和判定见 docs/research/OPP008-mid-freeze.md）。
与 r75 / r79 的混合版相同，只改一处：持仓数据按 Binance 时间戳口径变化修正，并多等 5 分钟才使用。
用法：r86_midfinal.py old BTC|ETH（2023～2026-04 重算并存预测）| dry（用 2026-01～04 走一遍检验程序）| seal BTC|ETH（只生成封存段预测，不算收益）| final（只跑一次）。seal、final 需要 LAB_UNSEAL=1。"""
import sys
import warnings
from datetime import UTC, datetime, timedelta
from functools import partial
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import t as tdist

import r51_bars
import r51_ts as B
from lab import lake, trials
from r51_ts import D, c_
from r54_sec import ltr
from r72_mid import Q as Q0
from r76_midport import HH, U, fpay, fund, pnl, pos, segs, signal, st

WHY = "OPP-008 中周期方案最终检验，用户 2026-12-24 同意"
EX = ["oi1h", "oi1d", "ls", "ls1d", "tls", "tk"]; S9 = EX + ["v1d", "ret1440", "ret240"]; SW = datetime(2024, 3, 4, tzinfo=UTC); END = U(2026, 12)
P = dict(objective="l2", learning_rate=.03, num_leaves=15, min_data_in_leaf=1500, feature_fraction=.3, bagging_fraction=.5, bagging_freq=1, lambda_l2=30, verbose=-1, max_bin=63, num_threads=6)


def scan(ds, sealed): return lake.scan(ds, unseal=True, reason=WHY) if sealed else lake.scan(ds)


def bars(coin, sealed):
    d = pl.read_parquet(D / f"bn1m_{coin}.parquet")
    if not sealed: return d
    f = D / f"bn1m_{coin}_s.parquet"
    if not f.exists():
        r51_bars.lake = SimpleNamespace(scan=partial(lake.scan, unseal=True, reason=WHY)); pl.concat([r51_bars.month(f"{coin}-USDT-SWAP", 2026, m) for m in range(5, 12)]).write_parquet(f, compression="zstd")
    return pl.concat([d, pl.read_parquet(f).select(d.columns).cast(dict(d.schema))])


def base(d):
    t = pl.DataFrame({"ts": pl.datetime_range(d["ts"][0], d["ts"][-1], "1m", eager=True)}); d = t.join(d, on="ts", how="left").with_columns(c_("close").forward_fill())
    return d.with_columns([c_(x).fill_null(c_("close")) for x in ("open", "high", "low", "ask", "bid")] + [c_(x).fill_null(0) for x in ("vol", "sv", "sv10", "v10", "n", "big", "rv", "r10")])


def panel(coin, sealed):
    """同 r51_ts.panel，只改持仓数据可用时刻：2024-03-04 起时间戳是窗口起点，晚 10 分钟；此前是终点，晚 5 分钟 + 5 分钟。"""
    d, f = B.feats(base(bars(coin, sealed))); o, _ = B.feats(base(bars("ETH" if coin == "BTC" else "BTC", sealed))); cross = [x for x in f if x.startswith(("ret", "flow")) or x in ("f10", "r10s", "volr1", "volr5", "vwap120")]
    d = d.join(o.select("ts", *[c_(x).alias("o_" + x) for x in cross]), on="ts", how="left"); d = d.with_columns(rel60=c_("ret60") - c_("o_ret60"), rel5=c_("ret5") - c_("o_ret5"), rel240=c_("ret240") - c_("o_ret240"))
    m = scan("bn_metrics", sealed).filter(c_("inst_id") == f"{coin}-USDT-SWAP").collect().unique("ts").sort("ts")
    m = m.with_columns(ts=(c_("ts") + pl.when(c_("ts") >= SW).then(pl.duration(minutes=10)).otherwise(pl.duration(minutes=5))).cast(d.schema["ts"]), oi1h=c_("oi_value").log().diff(12), oi1d=c_("oi_value").log().diff(288), ls=c_("ls_ratio").log(), ls1d=c_("ls_ratio").log().diff(288), tls=c_("top_ls_ratio").log(), tk=c_("taker_ls_vol").log())
    d = d.sort("ts").join_asof(m.unique("ts", keep="last").sort("ts").select("ts", *EX), on="ts", strategy="backward").with_columns(hr=c_("ts").dt.hour(), dow=c_("ts").dt.weekday(), mi=c_("ts").dt.minute(), m2f=(c_("ts").dt.epoch("s") // 60) % 480)
    return d, f + ["o_" + x for x in cross] + ["rel5", "rel60", "rel240"] + EX + ["hr", "dow", "mi", "m2f"]


def predict(coin, sealed, edges):
    d, F = panel(coin, sealed); d = d.filter((c_("ts") >= datetime(2022, 1, 3, tzinfo=UTC)) & (c_("ts") < edges[-1]) & (c_("ts").dt.minute() % 5 == 0)).select("ts", "close", *F)
    t = d["ts"].dt.epoch("s").to_numpy(); sd = np.exp(d["v60"].to_numpy()); lc = np.log(d["close"].to_numpy()); X = d.select(F).to_numpy().astype("f4"); W = d.select(S9).to_numpy().astype("f8"); W[~np.isfinite(W)] = np.nan
    o = {"ts": d["ts"], "close": d["close"], "sd1d": np.exp(d["v1d"].to_numpy())}
    for h in HH:
        n = h // 5; y = np.r_[lc[n:] - lc[:-n], np.full(n, np.nan)]; z = np.clip(y / (sd * h**.5), -4, 4); p, q = (np.full(len(t), np.nan) for _ in range(2))
        for a, b in zip(edges[:-1], edges[1:]):
            a, b = a.timestamp(), b.timestamp(); tr = (t < a - h * 60 - 3600) & np.isfinite(z); te = (t >= a) & (t < b); ds = lgb.Dataset(X[tr], z[tr], params=P).construct(); p[te] = sum(lgb.train(P | {"seed": s}, ds, 150).predict(X[te]) / 2 for s in (1, 2))
            m, s = np.nanmean(W[tr], 0), np.nanstd(W[tr], 0); N = lambda x: np.clip(np.nan_to_num((x - m) / s), -4, 4); A = N(W[tr]); q[te] = N(W[te]) @ np.linalg.solve(A.T @ A + np.eye(9) * len(A) * .01, A.T @ z[tr])
        o[f"all_{h}"], o[f"r{h}"] = p, q
    return pl.DataFrame(o).filter(c_("ts") >= edges[0])


def weights(d):
    zl, zr = signal(d, [f"all_{h}" for h in HH]), signal(d, [f"r{h}" for h in HH]); return {"混合": pos(d, (zl + zr) / 2), "树": pos(d, zl), "线性": pos(d, zr), "线性慢": pos(d, zr, hl=48, band=.05)}


def fills(coin, d, a, b):
    """a～b 每个 5 分钟点：决策后 1 秒起第一笔吃单买、卖价。"""
    t = d.filter((c_("ts") >= a) & (c_("ts") < b))["ts"].dt.epoch("ms").to_numpy() + 61_000; bu, se = (np.full(len(t), np.nan) for _ in range(2)); x = a; late = 0
    while x < b:
        y = min(x + timedelta(10), b); r = ltr(coin, x, y + timedelta(1)); k = (t >= x.timestamp() * 1000) & (t < y.timestamp() * 1000 + 61_000)
        for v, s in ((bu, True), (se, False)):
            z = r.filter(c_("is_maker_ask") == s); tt, pp = z["timestamp"].to_numpy(), z["px"].to_numpy(); i = np.searchsorted(tt, t[k]); j = np.minimum(i, len(tt) - 1); v[k] = pp[j]; late += int((tt[j] - t[k] > 10_000).sum())
        x = y
    return bu, se, late / len(t) / 2


def lt(coin, d, w, a, b, bs, f, sl=0.):
    k = ((d["ts"] >= a) & (d["ts"] < b)).to_numpy(); bu, se, _ = bs; v = w[k]; m = (bu + se) / 2; dv = np.diff(v, prepend=0); r = np.append(m[1:] / m[:-1] - 1, 0); c = np.where(dv > 0, dv * (bu / m - 1), dv * (se / m - 1)) + np.abs(dv) * sl * 1e-4; e = d.filter(pl.Series(k)); ix = np.unique(e["ts"].dt.epoch("s").to_numpy() // 86400, return_inverse=True)[1]
    pf = fpay(e, v, f["ts"].dt.epoch("s").to_numpy(), f["rate"].to_numpy()); return np.bincount(ix, v * r - c) - pf, float(c.sum() / np.abs(dv).sum() * 1e4), float(np.abs(dv).sum() / (ix[-1] + 1)), float(pf.sum()), v.mean()


def pt(x): return float(tdist.sf(x.mean() / x.std(ddof=1) * len(x)**.5, len(x) - 1))


def report(a, b, load, fn, tag, sealed):
    R = {}; X = {}; E = {}
    for coin in ("BTC", "ETH"):
        d = load(coin); f = pl.read_parquet(D.parent / f"lighter/{fn}.parquet").filter(c_("sym") == coin); assert f["ts"].min() <= a + timedelta(hours=2) and f["ts"].max() >= b - timedelta(hours=2), "资金费不全"; g = f.filter((c_("ts") >= a) & (c_("ts") < b)).height; bs = fills(coin, d, a, b); print(coin, "资金费小时数", g, "应有", int((b - a).total_seconds() // 3600), "成交等待超 10 秒的比例", round(bs[2], 4))
        for nm, w in weights(d).items():
            x, c, tn, pf, mw = lt(coin, d, w, a, b, bs, f); X[coin, nm] = x; E[coin, nm] = lt(coin, d, w, a, b, bs, f, 1.)[0]; R[f"{coin}_{nm}"] = st(x) | {"合计%": round(float(x.sum() * 100), 2)}; print(" ", coin, nm, R[f"{coin}_{nm}"], "成本bp/边", round(c, 2), "日换手", round(tn, 2), "资金费%", round(pf * 100, 2), "平均仓", round(float(mw), 2))
        k = ((d["ts"] >= a) & (d["ts"] < b)).to_numpy(); print("  一直持有", coin, round((d["close"].to_numpy()[k][-1] / d["close"].to_numpy()[k][0] - 1) * 100, 1), "%")
        w = weights(d)["线性慢"]; u, x7, _ = pnl(d, w, cost=7); q = (u >= a.timestamp() // 86400) & (u < b.timestamp() // 86400); X[coin, "慢7bp"] = x7[q]; E[coin, "慢7bp"] = x7[q]
    days = np.arange(len(X["BTC", "混合"])) * 86400 + int(a.timestamp())
    for nm in ("混合", "树", "线性", "线性慢", "慢7bp"):
        x, e = ((Y["BTC", nm] + Y["ETH", nm]) / 2 for Y in (X, E)); R[nm] = st(x) | {"合计%": round(float(x.sum() * 100), 2), "p": round(pt(x), 4), "再加1bp合计%": round(float(e.sum() * 100), 2)}; print("【主】" if nm == "混合" else "  参考", nm, "天数", len(x), R[nm])
        if nm == "混合": print("   逐月%", pl.DataFrame({"d": days, "x": x}).group_by(pl.from_epoch("d").dt.strftime("%Y-%m").alias("m")).agg((c_("x").sum() * 100).round(2)).sort("m").rows(), "最差一天%", round(x.min() * 100, 2)); pl.DataFrame({"d": days, "x": x, "btc": X["BTC", nm], "eth": X["ETH", nm]}).write_parquet(D / f"midfinal_{tag}.parquet")
    trials.record("r51_short", variant=f"midfinal_{tag}", sample="sealed" if sealed else "in_sample", params={"rule": "OPP008-mid-freeze"}, metrics=R, note=WHY if sealed else "检验程序预演")


if __name__ == "__main__":
    warnings.simplefilter("ignore"); k = sys.argv[1]; old = lambda c: pl.read_parquet(D / f"mid2_{c}.parquet")
    if k == "old":
        c = sys.argv[2]; d = predict(c, False, Q0); d.write_parquet(D / f"mid2_{c}.parquet"); ft, fr = fund(c); R = {}
        for nm, w in weights(d).items(): u, x, tn = pnl(d, w); R[nm] = segs(u, x - fpay(d, w, ft, fr)); print(c, nm, round(tn.mean(), 2), R[nm], flush=True)
        trials.record("r51_short", variant=f"mid2_{c}", sample="in_sample", params={"metrics_lag": "修正 + 5 分钟"}, metrics=R)
    elif k == "dry": report(U(2026, 1), U(2026, 5), old, "funding", "dry", False)
    elif k == "seal":
        c = sys.argv[2]; d = predict(c, True, [U(2026, 5), U(2026, 7), U(2026, 10), END]); d.write_parquet(D / f"mid2_{c}_s.parquet"); print(c, d.height, d["ts"][0], d["ts"][-1], "空值", int(sum(d[f"all_{h}"].is_nan().sum() for h in HH)))
    elif k == "final":
        if (D / "midfinal_sealed.parquet").exists(): sys.exit("已经跑过一次，不能再跑")
        report(U(2026, 5), END, lambda c: pl.concat([old(c), pl.read_parquet(D / f"mid2_{c}_s.parquet")]).sort("ts"), "funding_s", "sealed", True)
