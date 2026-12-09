"""事件线 × 市场状态，第 1 步：市场状态层能否在价格之外提供信息（docs/research/STRESS-plan.md，看结果前写定）。

阶段：
  build     1 秒 → 1 分钟，算特征和标签，缓存到 data/research/r11_market_state/
  validate  第 5 节 A：训练段建模，验证段比较市场结构模型与价格基准的 AUC（停止条件 1）
  final     第 5 节 B：状态机阈值在验证段选，测试段只跑一次，折算金额（停止条件 2）

只用样本内 2022-01-01～2026-04-30。
用法：uv run python research/analysis/r11_market_state.py build|validate|final
"""

import json
import sys

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from lab import lake, trials
from lab.paths import data_root

EXPERIMENT = "r11_market_state"
OUT = data_root() / "research" / "r11_market_state"
COINS = {"BTC-USDT-SWAP": "BTCUSDT", "ETH-USDT-SWAP": "ETHUSDT"}
END = pd.Timestamp("2026-05-01", tz="UTC")
TRAIN_END, VAL_END = pd.Timestamp("2024-07-01", tz="UTC"), pd.Timestamp("2025-07-01", tz="UTC")
PURGE = pd.Timedelta(days=3)
DAY = 1440
BASE = ["dd24", "ret1h", "ret4h", "rv_ratio"]
STRUCT = ["nf1h", "nf4h", "lam_z", "rebound_sold", "persist", "delev", "oi_z", "taker_z", "ls_z", "fund_z"]
FULL = BASE + STRUCT
# 符号约束：+1 系数 ≥ 0，−1 系数 ≤ 0
SIGNS = {
    "y_down": {"nf1h": 1, "nf4h": 1, "lam_z": 1, "rebound_sold": 1, "persist": 1, "delev": 1},
    "y_bottom": {"lam_z": -1, "persist": -1, "rebound_sold": -1, "delev": 1},
}
RNG = np.random.default_rng(0)


# ---------------- build ----------------

def minute_bars(inst: str) -> pl.DataFrame:
    lf = lake.scan("bn_swap_1s").filter(pl.col("inst_id") == inst)
    m = (lf.with_columns(pl.col("ts").dt.truncate("1m").alias("m"))
         .group_by("m").agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(),
                            pl.col("close").last(), pl.col("vol_quote").sum(), pl.col("buy_quote").sum())
         .sort("m").collect(engine="streaming"))
    grid = pl.DataFrame({"m": pl.datetime_range(m["m"].min(), (END - pd.Timedelta(minutes=1)).to_pydatetime(), "1m",
                                                time_unit="us", time_zone="UTC", eager=True)})
    m = grid.join(m, on="m", how="left").with_columns(pl.col("close").is_null().alias("filled"))
    m = m.with_columns(pl.col("close").forward_fill()).with_columns(
        pl.col("open").fill_null(pl.col("close")), pl.col("high").fill_null(pl.col("close")),
        pl.col("low").fill_null(pl.col("close")), pl.col("vol_quote").fill_null(0.0), pl.col("buy_quote").fill_null(0.0))
    return m.rename({"m": "ts"})


def zs(col: str, w: int, minp: int) -> pl.Expr:
    c = pl.col(col).fill_nan(None)  # NaN 会污染整个滚动窗口，先转成缺失值
    sd = c.rolling_std(w, min_samples=minp)
    return pl.when(sd > 1e-12).then((c - c.rolling_mean(w, min_samples=minp)) / sd).otherwise(None)  # 长期不变时标准差为 0


def features(inst: str) -> pl.DataFrame:
    m = minute_bars(inst)
    # 每小时成交额的过去 30 天中位数（只用已结束的小时）
    h = (m.group_by_dynamic("ts", every="1h").agg(pl.col("vol_quote").sum().alias("vh"))
         .with_columns(pl.col("vh").rolling_median(720, min_samples=240).shift(1).alias("vmed"))
         .with_columns((pl.col("ts") + pl.duration(hours=1)).alias("avail")).select("avail", "vmed"))
    m = m.join_asof(h.sort("avail"), left_on="ts", right_on="avail", strategy="backward").drop("avail")
    m = m.with_columns(
        (pl.col("close") / pl.col("close").shift(1)).log().fill_null(0.0).alias("r"),
        (pl.col("vol_quote") - 2 * pl.col("buy_quote")).alias("nf"),
        (pl.col("vol_quote") - pl.col("buy_quote")).clip(0, None).alias("sell"),  # 个别分钟主动买入额大于成交额
    ).with_columns(
        (pl.col("nf") / (pl.col("vmed") / 60)).clip(-50, 50).alias("qn"),
    )
    m = m.with_columns(
        (pl.col("close") / pl.col("high").rolling_max(DAY) - 1).alias("dd24"),  # 方案写的是最高价
        pl.col("r").rolling_sum(60).alias("ret1h"),
        pl.col("r").rolling_sum(240).alias("ret4h"),
        (pl.col("nf").rolling_sum(60) / pl.col("vmed")).alias("nf1h"),
        (pl.col("nf").rolling_sum(240) / (4 * pl.col("vmed"))).alias("nf4h"),
        # 取负号：qn 正值是净卖出，卖出压价时斜率为负；取负后冲击越大 lam 越大（复核发现原来方向反了）
        (-(pl.col("r") * pl.col("qn")).rolling_sum(360) / (pl.col("qn") ** 2).rolling_sum(360)).alias("lam"),
        pl.when((pl.col("vol_quote") * (pl.col("r") > 0)).rolling_sum(240) > 1.0)  # 滚动求和的浮点误差可能让分母略小于 0
        .then(((pl.col("sell") * (pl.col("r") > 0)).rolling_sum(240) /
               (pl.col("vol_quote") * (pl.col("r") > 0)).rolling_sum(240)).clip(0, 1)).otherwise(None).alias("rebound_sold"),
        ((pl.col("r") < 0) & (pl.col("nf") > 0)).cast(pl.Float64).rolling_mean(60).alias("persist"),
        ((pl.col("r") ** 2).rolling_mean(60) / (pl.col("r") ** 2).rolling_mean(DAY)).sqrt().alias("rv_ratio"),
    ).with_columns(zs("lam", 90 * DAY, 30 * DAY).alias("lam_z"))

    # OI、多空比：5 分钟，晚 5 分钟可用
    met = (lake.scan("bn_metrics").filter(pl.col("inst_id") == inst).collect().sort("ts")
           .with_columns([pl.when(pl.col(c) > 0).then(pl.col(c)).otherwise(None).forward_fill().alias(c)
                          for c in ("oi_value", "ls_ratio", "taker_ls_vol")])  # OI 有 0 值（如 2022-03-07），视为缺失沿用上一个值
           .with_columns((pl.col("ts") + pl.duration(minutes=5)).alias("avail"),
                         (pl.col("oi_value") / pl.col("oi_value").shift(12) - 1).alias("doi1h"))
           .select("avail", "oi_value", "doi1h", "ls_ratio", "taker_ls_vol"))
    m = m.join_asof(met, left_on="ts", right_on="avail", strategy="backward", tolerance="30m").drop("avail")
    m = m.with_columns(
        pl.when(pl.col("ret1h") < 0).then((-pl.col("doi1h")).clip(0, None)).otherwise(0.0).alias("delev"),
        (pl.col("oi_value") / pl.col("close")).log().alias("loi"),
    ).with_columns(zs("loi", 90 * DAY, 30 * DAY).alias("oi_z"), zs("taker_ls_vol", 90 * DAY, 30 * DAY).alias("taker_z"),
                   zs("ls_ratio", 90 * DAY, 30 * DAY).alias("ls_z"))

    # 资金费：结算后可用
    f = lake.scan("bn_funding").collect().filter(pl.col("inst_id") == COINS[inst])
    f = f.sort("ts").with_columns(zs("funding_rate", 270, 90).alias("fund_z")).select(
        pl.col("ts").cast(m["ts"].dtype).alias("fts"), "fund_z")
    m = m.join_asof(f, left_on="ts", right_on="fts", strategy="backward").drop("fts")

    # 标签：未来 24 小时最低价、72 小时最低价和 72 小时后收盘价
    fut_min = lambda n: pl.col("low").reverse().rolling_min(n).reverse().shift(-1)  # noqa: E731
    m = m.with_columns(
        (fut_min(DAY) <= pl.col("close") * 0.95).alias("y_down"),
        (fut_min(DAY) <= pl.col("close") * 0.92).alias("y_down8"),
        ((fut_min(3 * DAY) >= pl.col("close") * 0.98) &
         (pl.col("close").shift(-3 * DAY) >= pl.col("close") * 1.03)).alias("y_bottom"),
        fut_min(3 * DAY).is_null().alias("no_label"),
    )
    return m.with_columns(pl.lit(inst).alias("inst"))


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for inst in COINS:
        m = features(inst)
        m.select("ts", "inst", "close", "r", "filled").write_parquet(OUT / f"min_{inst}.parquet")
        m = m.with_columns([pl.col(c).fill_nan(None) for c in FULL])
        pts = m.filter((pl.col("ts").dt.minute() % 5 == 0) & (pl.col("dd24") <= -0.03) & ~pl.col("no_label"))
        pts.select(["ts", "inst", "close"] + FULL + ["y_down", "y_down8", "y_bottom"]).write_parquet(OUT / f"pts_{inst}.parquet")
        print(inst, "分钟", m.height, "补齐", int(m["filled"].sum()), "承压点", pts.height, flush=True)


# ---------------- 建模 ----------------

def load_pts() -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(OUT / f"pts_{i}.parquet") for i in COINS], ignore_index=True)
    d = d[d.ts < END].sort_values(["inst", "ts"]).reset_index(drop=True)
    new = (d.inst != d.inst.shift()) | (d.ts - d.ts.shift() > pd.Timedelta(hours=12))
    d["ep"] = new.cumsum()
    d["w"] = 1.0 / d.groupby("ep").ts.transform("size")
    d["seg"] = np.select([d.ts < TRAIN_END - PURGE, (d.ts >= TRAIN_END) & (d.ts < VAL_END - PURGE), d.ts >= VAL_END],
                         ["train", "val", "test"], "purged")
    return d


def fit(X: np.ndarray, y: np.ndarray, w: np.ndarray, feats: list[str], signs: dict, n_ep: int) -> np.ndarray:
    k = X.shape[1]
    lam = 1.0 / n_ep
    ws = w / w.sum()

    def loss(b):
        z = b[0] + X @ b[1:]
        p = 1 / (1 + np.exp(-z))
        l = -(ws * (y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))).sum() + 0.5 * lam * (b[1:] ** 2).sum()
        g = p - y
        grad = np.concatenate([[(ws * g).sum()], X.T @ (ws * g) + lam * b[1:]])
        return l, grad

    bounds = [(None, None)] + [((0, None) if signs.get(f) == 1 else (None, 0) if signs.get(f) == -1 else (None, None))
                               for f in feats]
    return minimize(loss, np.zeros(k + 1), jac=True, method="L-BFGS-B", bounds=bounds).x


class Model:
    def __init__(self, tr: pd.DataFrame, feats: list[str], label: str):
        self.feats = feats
        X = tr[feats].astype(float).clip(-10, 10)  # 个别 z 值因窗口内几乎不变而极端
        self.mu, self.sd = X.mean(), X.std().replace(0, 1)
        self.b = fit(self._x(tr), tr[label].astype(float).to_numpy(), tr.w.to_numpy(), feats, SIGNS[label], tr.ep.nunique())

    def _x(self, d):
        return ((d[self.feats].astype(float).clip(-10, 10) - self.mu) / self.sd).clip(-5, 5).fillna(0.0).to_numpy()

    def predict(self, d):
        return 1 / (1 + np.exp(-(self.b[0] + self._x(d) @ self.b[1:])))


def wauc(y, p, w):
    return roc_auc_score(y, p, sample_weight=w) if len(np.unique(y)) == 2 else np.nan


def boot_delta(d: pd.DataFrame, label: str, pa: np.ndarray, pb: np.ndarray, n=2000) -> tuple[float, float]:
    eps = d.ep.unique()
    idx = {e: np.flatnonzero(d.ep.to_numpy() == e) for e in eps}
    y, w = d[label].to_numpy(), d.w.to_numpy()
    deltas = []
    for _ in range(n):
        ii = np.concatenate([idx[e] for e in RNG.choice(eps, len(eps))])
        deltas.append(wauc(y[ii], pa[ii], w[ii]) - wauc(y[ii], pb[ii], w[ii]))
    deltas = np.array(deltas)
    return float(np.nanmean(deltas)), float((deltas <= 0).mean())


def validate() -> None:
    d = load_pts()
    tr, va = d[d.seg == "train"], d[d.seg == "val"]
    out = {"n_points": {s: int((d.seg == s).sum()) for s in ("train", "val", "test")},
           "n_episodes": {s: int(d[d.seg == s].ep.nunique()) for s in ("train", "val", "test")}}
    for label in ("y_down", "y_bottom", "y_down8"):
        lab_signs = "y_down" if label == "y_down8" else label
        SIGNS.setdefault(label, SIGNS[lab_signs])
        uni = {}
        for f in FULL:
            x = d[f].astype(float)
            uni[f] = {s: round(float(wauc(g[label], x[g.index].fillna(x.median()), g.w)), 3) for s, g in (("train", tr), ("val", va))}
        mb, mf = Model(tr, BASE, label), Model(tr, FULL, label)
        pb, pf = mb.predict(va), mf.predict(va)
        delta, p = boot_delta(va, label, pf, pb)
        res = {"base_rate": {s: round(float(np.average(g[label], weights=g.w)), 3) for s, g in (("train", tr), ("val", va))},
               "auc_base_val": round(float(wauc(va[label], pb, va.w)), 4), "auc_full_val": round(float(wauc(va[label], pf, va.w)), 4),
               "auc_base_train": round(float(wauc(tr[label], mb.predict(tr), tr.w)), 4),
               "auc_full_train": round(float(wauc(tr[label], mf.predict(tr), tr.w)), 4),
               "delta_val_boot": round(delta, 4), "p_val": round(p, 4),
               "coef_full": dict(zip(FULL, np.round(mf.b[1:], 3).tolist())), "univariate_auc": uni}
        # 打乱标签检验：训练段标签按行情段打乱后，验证段 AUC 应接近 0.5
        sh = tr.copy()
        perm = dict(zip(sh.ep.unique(), RNG.permutation(sh.ep.unique())))
        lab_by_ep = sh.groupby("ep")[label].apply(list)
        sh[label] = np.concatenate([np.resize(lab_by_ep[perm[e]], len(g)) for e, g in sh.groupby("ep", sort=False)])
        res["auc_shuffled_val"] = round(float(wauc(va[label], Model(sh, FULL, label).predict(va), va.w)), 4)
        out[label] = res
        trials.record(EXPERIMENT, variant=f"validate_{label}", sample="in_sample", params={"label": label, "feats": FULL},
                      metrics={k: v for k, v in res.items() if k != "univariate_auc"}, note="第 1 步停止条件 1（验证段）")
        print(label, json.dumps({k: v for k, v in res.items() if k not in ("univariate_auc",)}, ensure_ascii=False), flush=True)
    (OUT / "validate.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out["n_points"]), json.dumps(out["n_episodes"]))
    for label in ("y_down", "y_bottom"):
        print(label, "单特征 AUC", json.dumps(out[label]["univariate_auc"], ensure_ascii=False))


if __name__ == "__main__":
    {"build": build, "validate": validate}[sys.argv[1]]()
