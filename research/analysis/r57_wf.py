"""短线：BTC/ETH 滚动训练，输出预测。A 段训练到 2025-06 → 预测 2025-07～10；B 到 2025-10 → 11～12；C 到 2025-12 → 2026-01～04（测试段，规则冻结前不看收益）。
用法：r57_wf.py BTC A,B,C"""
import gc
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

from r56_long import O, c_, month, months

FOLD = {"A": ("2025-06", "2025-07", "2025-10"), "B": ("2025-10", "2025-11", "2025-12"), "C": ("2025-12", "2026-01", "2026-04"), "D": ("2026-04", "2026-05", "2026-11")}
HS, SEEDS, ROUNDS = (30, 60, 120), (1, 2), 300


def matrix(coin, ms, step, F=None):
    fs = [month(coin, y, m, sealed=(y, m) >= (2026, 5)).filter(c_("s") % step == 0) for y, m in ms]
    F = F or [x for x in fs[0].columns if x not in ("s", "vol") and not x.startswith("y")]
    n = sum(f.height for f in fs); X = np.empty((n, len(F)), "f4"); i = 0; lab = []
    for k in range(len(fs)):
        f = fs[k]; fs[k] = None
        X[i:i + f.height] = f.select(F).to_numpy(); i += f.height
        lab.append(f.select("s", "vol", *[f"y{h}" for h in HS]))
    return X, pl.concat(lab), F


if __name__ == "__main__":
    coin = sys.argv[1]
    for fo in sys.argv[2].split(","):
        end, a, b = FOLD[fo]
        X, L, F = matrix(coin, months("2023-01", end), 20)
        L = L.with_columns(pl.exclude("s").fill_nan(None))
        P = dict(objective="l2", learning_rate=0.05, num_leaves=63, min_data_in_leaf=2000, feature_fraction=0.3, bagging_fraction=0.5, bagging_freq=1, lambda_l2=20, verbose=-1, max_bin=127)
        ds = lgb.Dataset(X, label=np.zeros(len(X), "f4"), params=P, free_raw_data=True).construct(); del X; gc.collect()
        V, D, _ = matrix(coin, months(a, b), 10, F)
        for h in HS:
            z = np.nan_to_num(np.clip(L[f"y{h}"].to_numpy() / (L["vol"].to_numpy() * h**0.5), -5, 5)).astype("f4")
            ds.set_label(z); q = 0
            for sd in SEEDS:
                m = lgb.train(P | {"seed": sd}, ds, ROUNDS); q = q + m.predict(V) / len(SEEDS)
                m.save_model(str(O / f"wf_{coin}_{fo}_{h}_{sd}.lgb"))
            D = D.with_columns(pl.Series(f"p{h}", (q * D["vol"].to_numpy() * h**0.5 * 1e4).astype("f4")))
        D.select("s", "vol", *[f"p{h}" for h in HS]).write_parquet(O / f"pred_{coin}_{fo}.parquet")
        print(coin, fo, D.height, flush=True); del V, ds; gc.collect()
