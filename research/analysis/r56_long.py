"""短线：BTC/ETH 秒级模型，用 Binance 2023-01～2025-10 长样本训练（目标为 1 秒后起算的 Binance 价格变动），在 Lighter 2025-11～12 上按真实成交价评估。"""
import sys
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from lab import lake, trials
from r55_secml import evalu

O = Path.home() / "lab-data/short"
c_ = pl.col
HS = (10, 30, 60, 120, 300)
LAGS = (1, 2, 3, 5, 10, 20, 30, 60, 180, 600, 1800, 7200)


def grid(coin, a, b, sealed=False):
    t0, t1 = int(a.timestamp()) - 7300, int(b.timestamp()) + 400
    z = lake.scan("bn_swap_1s", **(dict(reason="OPP-008 短线最终验证") if sealed else {})).filter((c_("inst_id") == f"{coin}-USDT-SWAP") & (c_("ts") >= datetime.fromtimestamp(t0, UTC)) & (c_("ts") < datetime.fromtimestamp(t1, UTC))).select(
        s=c_("ts").dt.epoch("s"), px="close", hi="high", lo="low", v="vol_quote", bq="buy_quote", nt="n_trades", mx="max_trade_quote").collect()
    g = pl.DataFrame({"s": np.arange(t0, t1)}).join(z, on="s", how="left").sort("s").with_columns(c_("px").forward_fill().backward_fill(), c_("v", "bq", "nt", "mx").fill_null(0))
    return g.with_columns(c_("hi").fill_null(c_("px")), c_("lo").fill_null(c_("px")))


def fe(g, p=""):
    lc = c_("px").log()
    g = g.with_columns(r=lc.diff(), sv=2 * c_("bq") - c_("v")).with_columns(vol=(c_("r") ** 2).rolling_mean(600).sqrt().clip(3e-6), vol2h=(c_("r") ** 2).rolling_mean(7200).sqrt().clip(3e-6))
    e = {}
    for n in LAGS:
        e[f"{p}ret{n}"] = lc.diff(n) / (c_("vol") * n**0.5)
        e[f"{p}flow{n}"] = c_("sv").rolling_sum(n) / c_("v").rolling_sum(n).clip(1)
        if n < 7200:
            e[f"{p}vr{n}"] = (c_("v").rolling_mean(n) / c_("v").rolling_mean(7200).clip(1)).log1p()
            e[f"{p}imp{n}"] = c_("sv").rolling_sum(n) / (c_("v").rolling_mean(7200).clip(1) * n**0.5)
    for n in (10, 60, 600, 3600):
        hi, lo = c_("hi").rolling_max(n), c_("lo").rolling_min(n)
        e[f"{p}pos{n}"] = (c_("px") - lo) / (hi - lo + 1e-9)
    e[f"{p}lvol"], e[f"{p}lvol2h"] = c_("vol").log(), c_("vol2h").log()
    e[f"{p}v10"] = ((c_("r") ** 2).rolling_mean(10).sqrt() / c_("vol")).log1p()
    e[f"{p}mx10"] = c_("mx").rolling_max(10) / c_("v").rolling_mean(7200).clip(1)
    e[f"{p}nt5"] = (c_("nt").rolling_mean(5) / c_("nt").rolling_mean(7200).clip(1)).log1p()
    e[f"{p}cum"] = (c_("r") * c_("sv").sign()).rolling_mean(60) / c_("vol")
    return g.with_columns(**e), list(e)


def month(coin, y, m, step=10, sealed=False):
    f = O / f"lf_{coin}_{y}-{m:02d}.parquet"
    a, b = datetime(y, m, 1, tzinfo=UTC), datetime(y + m // 12, m % 12 + 1, 1, tzinfo=UTC)
    if f.exists():
        return pl.read_parquet(f)
    g, F = fe(grid(coin, a, b, sealed)); o, G = fe(grid("ETH" if coin == "BTC" else "BTC", a, b, sealed), "o_")
    lc = c_("px").log()
    g = g.with_columns([(lc.shift(-h - 1) - lc.shift(-1)).alias(f"y{h}") for h in HS]).join(o.select("s", *G), on="s")
    g = g.with_columns(hr=(c_("s") // 3600) % 24)
    r = g.filter((c_("s") >= int(a.timestamp())) & (c_("s") < int(b.timestamp())) & (c_("s") % step == 0)).select("s", "vol", *F, *G, "hr", *[f"y{h}" for h in HS])
    r = r.with_columns(pl.exclude("s").cast(pl.Float32))
    r.write_parquet(f, compression="zstd")
    return r


def months(a, b):
    y, m = map(int, a.split("-")); out = []
    while f"{y}-{m:02d}" <= b:
        out.append((y, m)); y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def fills(coin, ms, hs=HS):
    d = pl.concat([pl.read_parquet(O / f"sec_{coin}_{y}-{m:02d}.parquet", columns=["s", *[f"{k}{dl}" for k in ("fb", "fs") for dl in (500, 1000, 3000)]]) for y, m in ms]).sort("s")
    d = d.with_columns(pl.when(pl.exclude("s") > 0).then(pl.exclude("s")).name.keep())
    for dl in (500, 1000, 3000):
        b, s = c_(f"fb{dl}").log(), c_(f"fs{dl}").log()
        for h in hs:
            d = d.with_columns((s.shift(-h) - b).alias(f"L{h}_{dl}"), (s - b.shift(-h)).alias(f"S{h}_{dl}"))
            if dl == 1000:
                d = d.with_columns(((b + s).shift(-h) / 2 - (b + s) / 2).alias(f"Y{h}"))
    return d.filter(c_("s") % 10 == 0).select("s", *[f"Y{h}" for h in hs], *[f"{a}{h}_{dl}" for a in "LS" for h in hs for dl in (500, 1000, 3000)])


if __name__ == "__main__":
    coin = sys.argv[1]
    tr = pl.concat([month(coin, y, m).filter(c_("s") % 20 == 0) for y, m in months("2023-01", "2025-10")])
    DV = months("2025-11", "2025-12")
    dv = pl.concat([month(coin, y, m) for y, m in DV]).join(fills(coin, DV), on="s", how="left")
    F = [x for x in tr.columns if x not in ("s", "vol") and not x.startswith("y")]
    X, V = tr.select(F).to_numpy(), dv.select(F).to_numpy()
    print(coin, X.shape, V.shape, flush=True)
    for h in HS:
        z = np.clip(tr[f"y{h}"].to_numpy() / (tr["vol"].to_numpy() * h**0.5), -5, 5); ok = np.isfinite(z)
        m = lgb.train(dict(objective="l2", learning_rate=0.05, num_leaves=63, min_data_in_leaf=2000, feature_fraction=0.3, bagging_fraction=0.5, bagging_freq=1, lambda_l2=20, verbose=-1, seed=1), lgb.Dataset(X[ok], z[ok]), 400)
        p = m.predict(V) * dv["vol"].to_numpy() * h**0.5
        yy = dv[f"y{h}"].to_numpy(); k = np.isfinite(yy)
        o = evalu(p, dv.drop([f"y{q}" for q in HS]).rename({f"Y{q}": f"y{q}" for q in HS}), h)
        print(coin, h, "s Binance IC", round(float(np.corrcoef(p[k], yy[k])[0, 1]), 4), "Lighter [毛,0.5s,1s,3s]", o, flush=True)
        trials.record("r51_short", variant=f"long_lgb_{coin}_{h}s", sample="in_sample", params={"train": "2023-01~2025-10"}, metrics=o)
        m.save_model(str(O / f"long_{coin}_{h}.lgb"))
