"""短线：Bybit 订单簿特征 + Binance 成交特征 → LightGBM。订单簿从 2025-08-21 起，训练从 2025-09 起。对比同窗口不带订单簿的模型。
A：需另补 2025-03～06 的 ob500 数据才能跑；B：训练到 10 月 → 预测 11～12；B2：到 11 月 → 12；C：到 12 月 → 2026-01～04。预测存 pred_{coin}_{fold}_{ob|nob}.parquet
用法：r60_ob.py BTC B,B2"""
import gc
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

from lab import trials
from r56_long import O, c_, month, months

OB = O.parent / "bybit/ob1s"
HS = (30, 60, 120)
FOLD = {"A": ("2025-06", "2025-07", "2025-10"), "B": ("2025-10", "2025-11", "2025-12"), "B2": ("2025-11", "2025-12", "2025-12"), "C": ("2025-12", "2026-01", "2026-04")}


def obraw(coin, y, m):
    a = pl.datetime(y, m, 1, time_zone="UTC").dt.epoch("s"); e = pl.datetime(y + m // 12, m % 12 + 1, 1, time_zone="UTC").dt.epoch("s")
    t0, t1 = pl.select(a).item() - 3700, pl.select(e).item()
    fs = [f for f in sorted((OB / f"{coin}USDT").glob("*.parquet")) if f"{y}-{m:02d}" in f.stem]
    from datetime import date, timedelta
    pv = OB / f"{coin}USDT" / f"{date(y, m, 1) - timedelta(1)}.parquet"
    d = pl.concat([pl.read_parquet(f) for f in ([pv] if pv.exists() else []) + fs]).unique("s", keep="last")
    g = pl.DataFrame({"s": np.arange(t0, t1)}).join(d, on="s", how="left").sort("s").with_columns(has=c_("bid").is_not_null())
    fl = ["ofi1", "ofi5", "nmsg"]
    return g.with_columns(c_(fl).fill_null(0), pl.exclude("s", "has", *fl).forward_fill(limit=5)), t0 + 3700


def obfe(coin, y, m, p="b_"):
    f = O / f"obf_{coin}_{y}-{m:02d}.parquet"
    if f.exists(): return pl.read_parquet(f)
    g, t0 = obraw(coin, y, m); mid = (c_("bid") + c_("ask")) / 2
    g = g.with_columns(mid=mid, l=mid.log(), im1=(c_("bq") - c_("aq")) / (c_("bq") + c_("aq")), **{f"i{k}": (c_(f"db{k}") - c_(f"da{k}")) / (c_(f"db{k}") + c_(f"da{k}") + 1) for k in (1, 2, 5, 10)})
    dd = (c_("db5") + c_("da5")).rolling_mean(3600, min_samples=600)
    e = {"mic": ((c_("ask") * c_("bq") + c_("bid") * c_("aq")) / (c_("bq") + c_("aq")) / c_("mid") - 1) * 1e4, "spr": (c_("ask") / c_("bid") - 1) * 1e4,
         "imp1": c_("ia1") - c_("ib1"), "imp5": c_("ia5") - c_("ib5"), "impl": (c_("ia5") + c_("ib5")).log1p(), "dep": ((c_("db5") + c_("da5")) / dd).log1p(),
         "last": (c_("mid") / c_("mavg") - 1) * 1e4, "rg": (c_("mmax") / c_("mmin") - 1) * 1e4, "msg": (c_("nmsg").rolling_mean(10) / c_("nmsg").rolling_mean(3600, min_samples=600)).log1p()}
    for k in ("im1", "i1", "i2", "i5", "i10"):
        e[k] = c_(k)
        for n in (5, 30, 300): e[f"{k}m{n}"] = c_(k).rolling_mean(n)
        e[f"{k}d"] = c_(k) - c_(k).rolling_mean(60)
    for n in (1, 5, 10, 30, 60, 300, 1800):
        e[f"o1_{n}"] = c_("ofi1").rolling_sum(n) / dd / n**0.5; e[f"o5_{n}"] = c_("ofi5").rolling_sum(n) / dd / n**0.5
    r = g.with_columns(**e).filter((c_("s") >= t0) & (c_("s") % 10 == 0) & c_("has")).select("s", *[c_(k).cast(pl.Float32).alias(p + k) for k in e], bl="l")
    r.write_parquet(f, compression="zstd"); return r


def matrix(coin, ms, F=None):
    fs = []
    for y, m in ms:
        a = month(coin, y, m).join(obfe(coin, y, m), on="s")
        o = obfe("ETH" if coin == "BTC" else "BTC", y, m, "b_").select("s", "bl", *[c_(f"b_{k}").alias(f"ob_{k}") for k in ("mic", "i2", "i5", "i5d", "o1_5", "o1_30", "o5_5", "o5_30", "o5_300")])
        fs.append(a.join(o.drop("bl"), on="s", how="left"))
    d = pl.concat(fs).sort("s")
    F = [x for x in d.columns if x not in ("s", "vol", "bl") and not x.startswith("y")]
    return d, F


P = dict(objective="l2", learning_rate=0.05, num_leaves=63, min_data_in_leaf=2000, feature_fraction=0.3, bagging_fraction=0.5, bagging_freq=1, lambda_l2=20, verbose=-1, max_bin=127)
if __name__ == "__main__":
    coin = sys.argv[1]
    for fo in sys.argv[2].split(","):
        end, a, b = FOLD[fo]
        T, F = matrix(coin, months("2025-09", end)); V, _ = matrix(coin, months(a, b))
        V = V.with_columns(pl.exclude("s").fill_nan(None))
        for tag, G in (("nob", [x for x in F if not x.startswith(("b_", "ob_"))]), ("ob", F)):
            X = T.select(G).to_numpy().astype("f4"); Z = V.select(G).to_numpy().astype("f4"); D = V.select("s", "vol")
            ds = lgb.Dataset(X, label=np.zeros(len(X), "f4"), params=P).construct(); del X
            for h in HS:
                z = np.nan_to_num(np.clip(T[f"y{h}"].to_numpy() / (T["vol"].to_numpy() * h**0.5), -5, 5)).astype("f4"); ds.set_label(z); q = 0
                for sd in (1, 2):
                    m = lgb.train(P | {"seed": sd}, ds, 300); q = q + m.predict(Z) / 2
                p = q * V["vol"].to_numpy() * h**0.5 * 1e4; D = D.with_columns(pl.Series(f"p{h}", p.astype("f4")))
                if fo != "C":
                    y = V[f"y{h}"].to_numpy() * 1e4; k = np.isfinite(y.astype(float)); y = y[k].astype(float); pp = p[k]; o = {"ic": round(float(np.corrcoef(pp, y)[0, 1]), 4), "ric": round(float(np.corrcoef(q[k], y / (V["vol"].to_numpy()[k] * h**.5 * 1e4))[0, 1]), 4)}
                    for u in (.1, .01, .001):
                        w = np.abs(pp) >= np.quantile(np.abs(pp), 1 - u); o[str(u)] = round(float((np.sign(pp[w]) * y[w]).mean()), 2)
                    print(coin, fo, tag, h, T.height, len(G), o, [x[1] for x in sorted(zip(m.feature_importance("gain"), G), reverse=True)[:8]], flush=True)
                    trials.record("r51_short", variant=f"ob_{coin}_{fo}_{tag}_{h}", sample="in_sample", params={"train": f"2025-09~{end}"}, metrics=o)
            D.write_parquet(O / f"pred_{coin}_{fo}_{tag}.parquet"); del ds, Z; gc.collect()
