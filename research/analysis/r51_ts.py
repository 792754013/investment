"""短线阶段 0：BTC/ETH 时间序列预测（指标、买卖流、波动率、持仓）。训练 2022-01～2024-12，验证 2025H1，不看测试段。
用法：r51_ts.py BTC|ETH"""
import sys
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from lab import lake, trials

D = Path.home() / "lab-data/short"
c_ = pl.col


def base(coin):
    d = pl.read_parquet(D / f"bn1m_{coin}.parquet")
    t = pl.DataFrame({"ts": pl.datetime_range(d["ts"][0], d["ts"][-1], "1m", eager=True)})
    d = t.join(d, on="ts", how="left").with_columns(c_("close").forward_fill())
    return d.with_columns([c_(x).fill_null(c_("close")) for x in ("open", "high", "low", "ask", "bid")]
                          + [c_(x).fill_null(0) for x in ("vol", "sv", "sv10", "v10", "n", "big", "rv", "r10")])


def feats(d, p=""):
    lc = c_("close").log()
    d = d.with_columns(r1=lc.diff(), v60=(c_("rv").rolling_sum(60) / 60).sqrt().clip(1e-5), v1d=(c_("rv").rolling_sum(1440) / 1440).sqrt().clip(1e-5))
    e = {}
    for n in (1, 2, 3, 5, 10, 15, 30, 60, 120, 240, 720, 1440):
        e[f"ret{n}"] = lc.diff(n) / (c_("v60") * n**0.5)
    for n in (1, 3, 5, 15, 60, 240):
        e[f"flow{n}"] = c_("sv").rolling_sum(n) / c_("vol").rolling_sum(n).clip(1)
        e[f"volr{n}"] = (c_("vol").rolling_mean(n) / c_("vol").rolling_mean(1440).clip(1)).log1p()
    for n in (5, 15, 240):
        e[f"rvr{n}"] = ((c_("rv").rolling_mean(n).sqrt()) / c_("v1d")).log1p()
    e["v60"], e["v1d"], e["r60d"] = c_("v60").log(), c_("v1d").log(), (c_("v60") / c_("v1d"))
    e["f10"] = c_("sv10") / c_("v10").clip(1)
    e["r10s"] = c_("r10") / c_("v60")
    e["bigr"] = c_("big") / c_("vol").clip(1)
    e["avgsz"] = (c_("vol") / c_("n").clip(1)).log() - (c_("vol").rolling_sum(1440) / c_("n").rolling_sum(1440)).log()
    for n in (14, 60):  # RSI
        u, w = c_("r1").clip(0).ewm_mean(span=n), (-c_("r1")).clip(0).ewm_mean(span=n)
        e[f"rsi{n}"] = u / (u + w + 1e-9)
    for n in (20, 120, 480):  # 布林 z、KDJ 位置、VWAP 偏离
        e[f"bb{n}"] = (c_("close") - c_("close").rolling_mean(n)) / (c_("close").rolling_std(n) + 1e-9)
        hi, lo = c_("high").rolling_max(n), c_("low").rolling_min(n)
        e[f"kdj{n}"] = (c_("close") - lo) / (hi - lo + 1e-9)
        e[f"vwap{n}"] = (lc - ((c_("close") * c_("vol")).rolling_sum(n) / c_("vol").rolling_sum(n).clip(1)).log()) / (c_("v60") * n**0.5)
    for a, b in ((12, 26), (60, 130)):
        m = c_("close").ewm_mean(span=a) - c_("close").ewm_mean(span=b)
        e[f"macd{a}"] = m / (c_("close") * c_("v60"))
    e["atr"] = ((c_("high") - c_("low")) / c_("close")).rolling_mean(14) / c_("v60")
    e["clv"] = (2 * c_("close") - c_("high") - c_("low")) / (c_("high") - c_("low") + 1e-9)
    return d.with_columns(**e), list(e)


def panel(coin):
    d, f = feats(base(coin))
    o, _ = feats(base("ETH" if coin == "BTC" else "BTC"))
    cross = [x for x in f if x.startswith(("ret", "flow")) or x in ("f10", "r10s", "volr1", "volr5", "vwap120")]
    d = d.join(o.select("ts", *[c_(x).alias("o_" + x) for x in cross]), on="ts", how="left")
    d = d.with_columns(rel60=c_("ret60") - c_("o_ret60"), rel5=c_("ret5") - c_("o_ret5"), rel240=c_("ret240") - c_("o_ret240"))
    m = lake.scan("bn_metrics").filter(c_("inst_id") == f"{coin}-USDT-SWAP").sort("ts").collect()
    m = m.with_columns(ts=c_("ts").dt.offset_by("5m").cast(d.schema["ts"]), oi1h=c_("oi_value").log().diff(12), oi1d=c_("oi_value").log().diff(288),
                       ls=c_("ls_ratio").log(), ls1d=c_("ls_ratio").log().diff(288), tls=c_("top_ls_ratio").log(), tk=c_("taker_ls_vol").log())
    ex = ["oi1h", "oi1d", "ls", "ls1d", "tls", "tk"]
    d = d.sort("ts").join_asof(m.select("ts", *ex), on="ts", strategy="backward")
    d = d.with_columns(hr=c_("ts").dt.hour(), dow=c_("ts").dt.weekday(), mi=c_("ts").dt.minute(), m2f=(c_("ts").dt.epoch("s") // 60) % 480)
    f = f + ["o_" + x for x in cross] + ["rel5", "rel60", "rel240"] + ex + ["hr", "dow", "mi", "m2f"]
    lc = c_("close").log()
    # 进出场都按决策后第 1～3 秒的不利价
    for h in (1, 5, 15, 60, 240):
        d = d.with_columns((lc.shift(-h) - lc).alias(f"y{h}"), (c_("bid").shift(-h - 1).log() - c_("ask").shift(-1).log()).alias(f"L{h}"),
                           (c_("bid").shift(-1).log() - c_("ask").shift(-h - 1).log()).alias(f"S{h}"))
    return d, f


def ic(a, b):
    return float(np.corrcoef(a, b)[0, 1])


if __name__ == "__main__":
    coin = sys.argv[1]
    d, F = panel(coin)
    T0, T1, T2 = (datetime(2025, 1, 1, tzinfo=UTC), datetime(2025, 1, 2, tzinfo=UTC), datetime(2025, 6, 30, tzinfo=UTC))
    tr = d.filter((c_("ts") > datetime(2022, 1, 3, tzinfo=UTC)) & (c_("ts") < T0) & (c_("ts").dt.epoch("s") // 60 % 3 == 0))
    va = d.filter((c_("ts") >= T1) & (c_("ts") < T2))
    del d
    Xt, Xv = tr.select(F).to_numpy().astype("f4"), va.select(F).to_numpy().astype("f4")
    vt, vv = tr["v60"].to_numpy(), va["v60"].to_numpy()
    st, sv = np.exp(vt), np.exp(vv)
    for h in (1, 5, 15, 60, 240):
        yt, yv = tr[f"y{h}"].to_numpy(), va[f"y{h}"].to_numpy()
        z = np.clip(yt / (st * h**0.5), -4, 4)
        ok = np.isfinite(z)
        P = dict(objective="l2", learning_rate=0.03, num_leaves=31, min_data_in_leaf=2000, feature_fraction=0.4, bagging_fraction=0.5, bagging_freq=1, lambda_l2=10, verbose=-1, seed=1)
        cut = int(ok.sum() * 0.85)
        ds, dv = lgb.Dataset(Xt[ok][:cut], z[ok][:cut]), lgb.Dataset(Xt[ok][cut + 500:], z[ok][cut + 500:])
        m = lgb.train(P, ds, 600, valid_sets=[dv], callbacks=[lgb.early_stopping(50, verbose=False)])
        p = m.predict(Xv) * sv * h**0.5
        L, S = va[f"L{h}"].to_numpy(), va[f"S{h}"].to_numpy()
        out = {"iter": m.best_iteration, "ic": round(ic(p, yv), 4), "ic_z": round(ic(p / sv, yv / sv), 4)}
        for q in (0.05, 0.01, 0.002):
            k = np.abs(p) >= np.quantile(np.abs(p), 1 - q)
            out[f"g{q}"] = round(float((np.sign(p[k]) * yv[k]).mean() * 1e4), 2)
            out[f"x{q}"] = round(float(np.nanmean(np.where(p[k] > 0, L[k], S[k])) * 1e4), 2)
        imp = sorted(zip(m.feature_importance("gain"), F), reverse=True)[:8]
        print(coin, h, out, [x[1] for x in imp], flush=True)
        trials.record("r51_short", variant=f"ts_lgb_{coin}_{h}m", sample="in_sample", params={"stage": 0, "h": h}, metrics=out)
