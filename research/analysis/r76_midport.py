"""短线优化：BTC/ETH 1～8 小时信号的组合模拟与稳健性。信号 = 各期限预测按过去 30 天标准差归一后等权平均（只用过去），仓位 = 截断(信号/2, ±1) × 波动目标，每 15 分钟更新、平滑、有死区。
计价：Binance 永续 5 分钟价，决策后 delay 分钟成交；Lighter 用别人真实吃单价 + Lighter 资金费（2025-07～2026-04）。用法：r76_midport.py"""
import warnings

import numpy as np
import polars as pl

from lab import lake, trials
from r51_ts import D, c_
from r72_mid import SEG, U

HH = (60, 120, 240, 480); VT = .30


def load(coin): return pl.read_parquet(D / f"mid_{coin}.parquet")


def signal(d, cols, lag=0):
    z = 0
    for k in cols:
        s = pl.Series(k, d[k].to_numpy()).fill_nan(None); sd = s.rolling_std(8640, min_samples=1000).shift(1).to_numpy(); z = z + np.nan_to_num(s.to_numpy().astype(float) / sd)
    z = z / len(cols); return np.r_[np.zeros(lag), z[:len(z) - lag]] if lag else z


def pos(d, z, hl=3, div=2., band=.03, mode=0):
    a = 1 - .5 ** (1 / hl); lev = np.clip(VT / (d["sd1d"].to_numpy() * 525600**.5), .1, 1.5); w = np.zeros(len(z)); x = 0.
    for i in range(len(z)):
        if i % 3 == 0:
            g = min(max(z[i] / div, -1), 1) * lev[i]
            if mode: g = max(g * mode, 0) * mode
            q = x + a * (g - x)
            if abs(q - x) > band * a: x = q
        w[i] = x
    return w


def pnl(d, w, cost=1., delay=1):
    """delay：晚几个 5 分钟成交（0 = 用决策那一刻的价）。返回按天净收益、换手。"""
    lc = np.log(d["close"].to_numpy()); r = np.diff(lc, append=lc[-1]); v = np.r_[np.zeros(delay), w[:len(w) - delay]] if delay else w; tn = np.abs(np.diff(v, prepend=0)); n = v * np.expm1(r) - tn * cost * 1e-4
    dy = d["ts"].dt.epoch("s").to_numpy() // 86400; u, ix = np.unique(dy, return_inverse=True); return u, np.bincount(ix, n), np.bincount(ix, tn)


def st(x): e = np.cumsum(x); return dict(ann=round(float(x.mean() * 36500), 1), sr=round(float(x.mean() / x.std() * 365**.5), 2), dd=round(float((np.maximum.accumulate(np.r_[0, e])[1:] - e).max() * 100), 1))
def segs(u, x): return {k: tuple(st(x[(u >= a.timestamp() // 86400) & (u < b.timestamp() // 86400)]).values()) for k, (a, b) in SEG.items()}


def fund(coin):
    f = lake.scan("bn_funding").filter(c_("inst_id").str.contains(coin + "USDT|" + coin + "-USDT")).collect(); k = "funding_rate" if "funding_rate" in f.columns else [c for c in f.columns if "rate" in c][0]
    f = f.filter(c_("inst_id").is_in([f"{coin}USDT", f"{coin}-USDT-SWAP"])); return f["ts"].dt.epoch("s").to_numpy(), f[k].to_numpy()


def fpay(d, w, ts, rate):
    t = d["ts"].dt.epoch("s").to_numpy() + 60; i = np.clip(np.searchsorted(t, ts) - 1, 0, len(t) - 1); u, ix = np.unique(d["ts"].dt.epoch("s").to_numpy() // 86400, return_inverse=True); k = (ts >= t[0]) & (ts <= t[-1]); return np.bincount(ix[i[k]], w[i[k]] * np.nan_to_num(rate[k]), minlength=len(u))


def lighter(coin, d, w, sl=0.):
    """真实成交：决策后 1 秒起第一笔同向吃单价；持仓按 Lighter 中间价计价。"""
    fs = [D / f"sec_{coin}_{y}-{m:02d}.parquet" for y, m in [(2025, m) for m in range(7, 13)] + [(2026, m) for m in range(1, 5)]]; x = pl.read_parquet(fs, columns=["s", "fb1000", "fs1000"]).sort("s"); s0 = x["s"][0]
    B, S = (pl.Series(x[k]).replace(0, None).fill_nan(None).fill_null(strategy="backward").fill_null(strategy="forward").to_numpy().astype(float) for k in ("fb1000", "fs1000")); t = d["ts"].dt.epoch("s").to_numpy() + 59; k = (t >= s0) & (t < s0 + len(B)); i = t[k] - s0; b, s, v = B[i], S[i], w[k]; m = (b + s) / 2
    dv = np.diff(v, prepend=0); r = np.append(m[1:] / m[:-1] - 1, 0); c = np.where(dv > 0, dv * (b / m - 1), dv * (s / m - 1)) + np.abs(dv) * sl * 1e-4; f = pl.read_parquet(D.parent / "lighter/funding.parquet").filter(c_("sym") == coin); ds = d.filter(pl.Series(k)); u, ix = np.unique(ds["ts"].dt.epoch("s").to_numpy() // 86400, return_inverse=True)
    return u, np.bincount(ix, v * r - c) - fpay(ds, v, f["ts"].dt.epoch("s").to_numpy(), f["rate"].to_numpy()), np.bincount(ix, np.abs(dv)), float(c.sum() / np.abs(dv).sum() * 1e4)


if __name__ == "__main__":
    warnings.simplefilter("ignore"); R = {}; A = [f"all_{h}" for h in HH]; X = {}; print("段：(年化%, 夏普, 回撤%)")
    for coin in ("BTC", "ETH"):
        d = load(coin); i0 = np.flatnonzero(np.isfinite(d["all_60"].to_numpy()))[0]; d = d[i0:]; z = signal(d, A); w = pos(d, z); ft, fr = fund(coin); lc = np.log(d["close"].to_numpy())
        def go(nm, w, **k):
            u, x, t = pnl(d, w, **k); x = x - fpay(d, w, ft, fr); R[f"{coin}_{nm}"] = segs(u, x); print(coin, nm, "日换手", round(t.mean(), 2), R[f"{coin}_{nm}"], flush=True); return u, x
        X[coin] = go("主：晚5分钟,1bp,含资金费", w); print("   平均仓位", round(w.mean(), 3), "平均|仓位|", round(np.abs(w).mean(), 3))
        go("当刻成交", w, delay=0); go("晚15分钟", w, delay=3); go("晚1小时", w, delay=12); go("2bp", w, cost=2); go("5bp", w, cost=5); go("只做多部分", pos(d, z, mode=1)); go("只做空部分", pos(d, z, mode=-1))
        for hl in (1, 6, 12): go(f"半衰期{hl}", pos(d, z, hl=hl))
        for h in HH: go(f"只用{h}分", pos(d, signal(d, [f"all_{h}"])))
        for v in ("noclk", "hist"): go(v, pos(d, signal(d, [f"{v}_60", f"{v}_240"])))
        x = X[coin][1]; r0 = np.random.default_rng(1); q = []
        for _ in range(100): v = np.roll(w, int(r0.integers(8640, len(w) - 8640))); q.append(st(pnl(d, v)[1])["sr"])
        print(coin, "随机错位 100 次：夏普平均", round(np.mean(q), 2), "最大", max(q)); mk = pnl(d, np.ones(len(w)), 0, 0)[1]; b = np.polyfit(mk, x, 1); print("  对大盘 beta", round(b[0], 3), "去 beta 后夏普", st(x - b[0] * mk)["sr"], "去掉最好 10 天", st(np.sort(x)[:-10])["ann"])
        u, l, t, c = lighter(coin, d, w); R[f"{coin}_lighter"] = {k: v for k, v in {"25H2": tuple(st(l[u < U(2026, 1).timestamp() // 86400]).values()), "C": tuple(st(l[u >= U(2026, 1).timestamp() // 86400]).values())}.items()}; print(coin, "Lighter 真实成交+资金费", R[f"{coin}_lighter"], "实际成本bp/边", round(c, 3))
    p = (X["BTC"][1] + X["ETH"][1]) / 2; R["合"] = segs(X["BTC"][0], p); print("两币各半", R["合"], "相关", round(np.corrcoef(X["BTC"][1], X["ETH"][1])[0, 1], 2)); pl.DataFrame({"d": X["BTC"][0], "btc": X["BTC"][1], "eth": X["ETH"][1]}).write_parquet(D / "mid_daily.parquet")
    trials.record("r51_short", variant="midport", sample="in_sample", params={"hl": 3, "div": 2, "VT": VT, "configs": 32}, metrics=R, note="一行汇总约 16 组 × 2 币")
