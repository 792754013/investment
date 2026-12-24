"""短线：秒级 LightGBM，预测 Lighter 上延迟成交价的未来变动。训练 2025-07～10，开发 2025-11～12。
收益口径：多 = 出场时别人吃单卖的价 / 进场时别人吃单买的价，两次都延迟 d 毫秒；零手续费。"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from lab import trials

O = Path.home() / "lab-data/short"
c_ = pl.col
LAGS = (1, 2, 5, 10, 30, 60, 300, 900, 3600)
HS = (10, 30, 60, 300, 900)


def load(coin, months):
    return pl.concat([pl.read_parquet(O / f"sec_{coin}_{m}.parquet") for m in months], how="vertical_relaxed").sort("s").with_columns(
        [pl.when(c_(x) > 0).then(c_(x)).alias(x) for x in ("lpx", "lb", "la", *[f"{k}{dl}" for k in ("fb", "fs") for dl in (500, 1000, 3000)])]).with_columns(c_("lpx", "lb", "la").forward_fill())


def make(coin, months, step=10, hs=HS):
    d = load(coin, months)
    oth = [x for x in ("BTC", "ETH") if x != coin]
    lc = c_("px").log(); ll = c_("lpx").log()
    d = d.with_columns(r=lc.diff(), sv=2 * c_("bq") - c_("v"), lsv=2 * c_("lbq") - c_("lv"), bs=ll - lc)
    d = d.with_columns(vol=((c_("r") ** 2).rolling_mean(600)).sqrt().clip(3e-6), vol1h=((c_("r") ** 2).rolling_mean(3600)).sqrt().clip(3e-6))
    e = {}
    for n in LAGS:
        e[f"ret{n}"] = lc.diff(n) / (c_("vol") * n**0.5)
        e[f"flow{n}"] = c_("sv").rolling_sum(n) / c_("v").rolling_sum(n).clip(1)
        if n < 3600:
            e[f"vr{n}"] = (c_("v").rolling_mean(n) / c_("v").rolling_mean(3600).clip(1)).log1p()
    for n in (1, 10, 60, 300):
        e[f"lflow{n}"] = c_("lsv").rolling_sum(n) / c_("lv").rolling_sum(n).clip(1)
        e[f"lret{n}"] = ll.diff(n) / (c_("vol") * n**0.5)
    for n in (60, 600, 3600):
        e[f"bs{n}"] = (c_("bs") - c_("bs").rolling_mean(n)) * 1e4
    e["lspr"] = (c_("lb") / c_("la") - 1) * 1e4
    for n in (60, 600, 3600):
        hi, lo = c_("hi").rolling_max(n), c_("lo").rolling_min(n)
        e[f"pos{n}"] = (c_("px") - lo) / (hi - lo + 1e-9)
    e["lvol"], e["lvol1h"] = c_("vol").log(), c_("vol1h").log()
    e["mx10"] = c_("mx").rolling_max(10) / c_("v").rolling_mean(3600).clip(1)
    e["nt5"] = (c_("nt").rolling_sum(5) / c_("nt").rolling_sum(3600).clip(1)).log1p()
    d = d.with_columns(**e)
    F = list(e)
    for x in oth:
        o = load(x, months); l2 = c_("px").log()
        o = o.with_columns(r=l2.diff(), sv=2 * c_("bq") - c_("v")).with_columns(vol=((c_("r") ** 2).rolling_mean(600)).sqrt().clip(3e-6))
        q = {f"{x}_ret{n}": l2.diff(n) / (c_("vol") * n**0.5) for n in (1, 2, 5, 10, 60, 300, 3600)} | {f"{x}_flow{n}": c_("sv").rolling_sum(n) / c_("v").rolling_sum(n).clip(1) for n in (1, 5, 30, 300)}
        d = d.join(o.select("s", **q), on="s", how="left"); F += list(q)
    d = d.with_columns(hr=(c_("s") // 3600) % 24); F.append("hr")
    for dl in (500, 1000, 3000):
        d = d.with_columns(c_(f"fb{dl}", f"fs{dl}").fill_nan(None))
        mid = (c_(f"fb{dl}").log() + c_(f"fs{dl}").log()) / 2
        for h in hs:
            d = d.with_columns((c_(f"fs{dl}").shift(-h).log() - c_(f"fb{dl}").log()).alias(f"L{h}_{dl}"), (c_(f"fs{dl}").log() - c_(f"fb{dl}").shift(-h).log()).alias(f"S{h}_{dl}"))
            if dl == 1000:
                d = d.with_columns((mid.shift(-h) - mid).alias(f"y{h}"))
    keep = ["s", "vol", *F, *[f"y{h}" for h in hs], *[f"{a}{h}_{dl}" for a in "LS" for h in hs for dl in (500, 1000, 3000)]]
    return d.filter((c_("s") % step == 0) & (pl.int_range(pl.len()) > 3700)).select(c_(k).cast(pl.Float64 if k == "s" else pl.Float32) for k in keep), F


def evalu(p, d, h, qs=(0.1, 0.03, 0.01, 0.003, 0.001)):
    y = d[f"y{h}"].to_numpy(); ok = np.isfinite(y)
    o = {"ic": round(float(np.corrcoef(p[ok], y[ok])[0, 1]), 4)}
    for q in qs:
        k = np.abs(p) >= np.quantile(np.abs(p), 1 - q)
        row = [round(float(np.nanmean(np.sign(p[k]) * y[k])) * 1e4, 2)]
        for dl in (500, 1000, 3000):
            row.append(round(float(np.nanmean(np.where(p[k] > 0, d[f"L{h}_{dl}"].to_numpy()[k], d[f"S{h}_{dl}"].to_numpy()[k]))) * 1e4, 2))
        o[str(q)] = row
    return o


if __name__ == "__main__":
    coin = sys.argv[1]
    HS = (10, 30, 60, 300)
    TR, DV = ["2025-07", "2025-08", "2025-09", "2025-10"], ["2025-11", "2025-12"]
    a, F = make(coin, TR); b, _ = make(coin, DV)
    Xa, Xb = a.select(F).to_numpy(), b.select(F).to_numpy()
    print(coin, Xa.shape, Xb.shape, flush=True)
    for h in HS:
        y = a[f"y{h}"].to_numpy(); z = np.clip(y / (a["vol"].to_numpy() * h**0.5), -5, 5); ok = np.isfinite(z)
        m = lgb.train(dict(objective="l2", learning_rate=0.04, num_leaves=31, min_data_in_leaf=1500, feature_fraction=0.4, bagging_fraction=0.5, bagging_freq=1, lambda_l2=20, verbose=-1, seed=1), lgb.Dataset(Xa[ok], z[ok]), 250)
        p = m.predict(Xb) * b["vol"].to_numpy() * h**0.5
        o = evalu(p, b, h)
        imp = [x[1] for x in sorted(zip(m.feature_importance("gain"), F), reverse=True)[:7]]
        print(coin, h, "s  [毛, 净0.5s, 净1s, 净3s] bp", o, imp, flush=True)
        trials.record("r51_short", variant=f"sec_lgb_{coin}_{h}s", sample="in_sample", params={"stage": "lighter_dev"}, metrics=o)
        m.save_model(str(O / f"sec_{coin}_{h}.lgb"))
