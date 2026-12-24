"""山寨对冲 v3 面板：Binance 全部 USDT 永续（含已下架）小时线 → 每 4 小时一行的特征和目标。
名单：每天按前 30 天日成交额中位数取前 120、上市满 90 天、剔除稳定币/法币/商品/代币化股票。只用决策时刻 t 之前结束的 K 线；成交价 = t 起 1 小时的成交均价。
输出 v3m.npz（小时矩阵：成交均价 P、当小时资金费 FU）与 v3f.parquet（特征）。用法：r83_bnpanel.py 截止时间 [输出后缀]"""
import sys
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from lab import lake

sys.path.insert(0, str(Path(__file__).parents[1] / "ingest"))
from binance_daily import STABLE_FIAT, TOKENIZED_STOCKS

D = Path.home() / "lab-data/short"; c_ = pl.col; T0 = datetime(2020, 1, 1, tzinfo=UTC); NT = 120; LO = 0; MINV = 2e6; STEP = 4
NOTCOIN = {x[:-1] for x in TOKENIZED_STOCKS} | {"XAU", "XAG", "XPT", "XPD", "PAXG", "XAUT", "BTCDOM", "DEFI", "FOOTBALL", "BLUEBIRD", "BTCST", "COPPER", "NATGAS", "CL", "BZ", "TSLA", "MSTR", "AMZN", "PLTR", "HOOD", "INTC", "COIN", "CRCL", "QQQ", "SPY", "EWY", "EWJ"}


def mats(end, unseal):
    kw = dict(unseal=True, reason="OPP-008 v3：用户 2026-12-24 允许使用封存段") if unseal else {}
    q = lake.scan("bn_swap_1h", **kw).filter((c_("ts") >= T0) & (c_("ts") < end)); t0 = int(T0.timestamp()); T = int((end - T0).total_seconds() // 3600)
    ids = [i for i in q.select("inst_id").unique().collect()["inst_id"].sort().to_list() if i.isascii() and i.removesuffix("USDT") not in STABLE_FIAT | NOTCOIN]; ix = {k: i for i, k in enumerate(ids)}; o = {}
    d = q.filter(c_("inst_id").is_in(ids)).select("ts", "inst_id", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_quote_volume").collect(); ti = ((d["ts"].dt.epoch("s") - t0) // 3600).to_numpy(); ii = d["inst_id"].replace_strict(ix, return_dtype=pl.Int64).to_numpy()
    for k in ("high", "low", "close", "volume", "quote_volume", "count", "taker_buy_quote_volume"): m = np.full((T, len(ids)), np.nan, "f8"); m[ti, ii] = d[k].to_numpy(); o[k] = m
    f = lake.scan("bn_swap_fund", **kw).filter((c_("ts") >= T0) & (c_("ts") < end) & c_("inst_id").is_in(ids)).collect(); FU = np.zeros((T, len(ids))); np.add.at(FU, (np.round((f["ts"].dt.epoch("s").to_numpy() - t0) / 3600).astype(int).clip(0, T - 1), f["inst_id"].replace_strict(ix, return_dtype=pl.Int64).to_numpy()), np.nan_to_num(f["funding_rate"].to_numpy()))
    return ids, o, FU


def ff(x):
    x = x.copy()
    for t in range(1, len(x)): x[t] = np.where(np.isfinite(x[t]), x[t], x[t - 1])
    return x


def rs(x, n):
    """过去 n 行之和，不含当前行（行 t 对应决策时刻 t，K 线 t 在 t 之后才走完）。"""
    c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(np.nan_to_num(x), 0)]); i = np.arange(len(x)); return c[i] - c[np.maximum(i - n, 0)]


def build(end, suf, unseal):
    ids, o, FU = mats(end, unseal); T, N = FU.shape; bt = ids.index("BTCUSDT"); live = np.isfinite(o["close"]); C = ff(o["close"]); V = np.nan_to_num(o["quote_volume"]); P = np.where(o["volume"] > 0, o["quote_volume"] / np.where(o["volume"] > 0, o["volume"], 1), np.nan); PF = ff(np.where(np.isfinite(P), P, C))
    first = np.where(live.any(0), live.argmax(0), T); age = (np.arange(T)[:, None] - first[None]) / 24
    lc = np.log(C); r = np.nan_to_num(np.diff(lc, axis=0, prepend=np.nan)); r[~live] = 0; L = np.vstack([np.full((1, N), np.nan), lc[:-1]])  # L[t]=t 时刻已知的最新收盘
    days = T // 24; dv = V[:days * 24].reshape(days, 24, N).sum(1); U = np.zeros((T, N), bool); rkm = np.full((T, N), np.nan); v30 = np.full((T, N), np.nan)
    for k in range(30, days + (T % 24 > 0)):
        m = np.median(dv[k - 30:k], 0); s = slice(k * 24, min((k + 1) * 24, T)); lv = live[k * 24 - 1]; e = lv & (age[k * 24] >= 90) & (m > MINV); j = np.where(e)[0]; j = j[np.argsort(-m[j])][LO:NT]; U[s, j] = True; rkm[s, j] = np.arange(len(j)); v30[s] = m
    var = lambda n: rs(r**2, n) / n; sd = np.sqrt(var(720)).clip(1e-3); sd7 = np.sqrt(var(168)).clip(1e-3); sd1 = np.sqrt(var(24)).clip(1e-4); rb = r[:, [bt]]
    beta = (rs(r * rb, 720) / rs(rb**2, 720).clip(1e-9)).clip(0, 3); F = {}
    lag = lambda n: np.vstack([np.full((n, N), np.nan), L[:-n]])
    for n in (4, 24, 72, 168, 336, 720, 1440): m = L - lag(n); F[f"ret{n}"] = m / (sd * n**.5); F[f"res{n}"] = (m - beta * m[:, [bt]]) / (sd * n**.5)
    F["mom_skip"] = F["res720"] - F["res72"]; tb = np.nan_to_num(o["taker_buy_quote_volume"])
    for n in (24, 72, 168, 720): F[f"tbi{n}"] = rs(tb, n) / rs(V, n).clip(1) - .5
    for n in (24, 72, 168): F[f"fund{n}"] = rs(np.vstack([FU[1:], np.zeros((1, N))]), n)  # 资金费在整点 t 已公布，计入 t 时刻可知
    F["fund720"] = rs(FU, 720); F["fundchg"] = F["fund24"] - F["fund168"] / 7
    for n in (24, 72, 168): F[f"volr{n}"] = np.log((rs(V, n) / n + 1) / (rs(V, 720) / 720 + 1))
    F["ats"] = np.log(rs(V, 168).clip(1) / rs(o["count"], 168).clip(1)); F["atsr"] = F["ats"] - np.log(rs(V, 720).clip(1) / rs(o["count"], 720).clip(1))
    F["lsd"] = np.log(sd); F["sdr1"] = np.log(sd1 / sd); F["sdr7"] = np.log(sd7 / sd); F["beta"] = beta; F["ivol"] = np.log(np.sqrt((var(720) - beta**2 * var(720)[:, [bt]]).clip(1e-8))); F["amih"] = np.log((rs(np.abs(r), 168) / rs(V, 168).clip(1)).clip(1e-16)); F["lv30"] = np.log(v30.clip(1)); F["lage"] = np.log(age.clip(1))
    F["volstab"] = np.log(rs(V, 168).clip(1) / 7) - np.log(v30.clip(1))
    from numpy.lib.stride_tricks import sliding_window_view as sw
    H, Lo = np.nan_to_num(o["high"], nan=-np.inf), np.nan_to_num(o["low"], nan=np.inf); g = np.arange(0, T, STEP); g = g[g >= 1440 + STEP]
    out = {}
    for n in (168, 720, 1440):
        hi = np.stack([H[t - n:t].max(0) for t in g]); lo = np.stack([Lo[t - n:t].min(0) for t in g]); out[f"pos{n}"] = (C[g - 1] - lo) / (hi - lo + 1e-12); out[f"dd{n}"] = np.log(C[g - 1] / hi) / (sd[g] * n**.5)
    out["max7"] = np.stack([r[t - 168:t].max(0) for t in g]) / sd[g]; out["min7"] = np.stack([r[t - 168:t].min(0) for t in g]) / sd[g]; out["max30"] = np.stack([r[t - 720:t].max(0) for t in g]) / sd[g]
    out["skew30"] = (rs(r**3, 720) / 720 / sd**3)[g]
    # 目标：从 t 起 1 小时均价进、t+h 起 1 小时均价出，减去期间资金费
    cf = np.cumsum(FU, 0)
    for h in (24, 72, 168): y = np.full((T, N), np.nan); y[:-h] = PF[h:] / PF[:-h] - 1 - (cf[h:] - cf[:-h]); out[f"y{h}"] = y[g]
    u = U[g] & np.isfinite(P[g]); ti, ii = np.where(u); q = {"t": g[ti].astype("i4"), "i": ii.astype("i4"), "rk": rkm[g][u].astype("f4"), "sd": sd[g][u].astype("f4"), "bt": beta[g][u].astype("f4")}
    for k, v in F.items(): q[("f_" + k)] = v[g][u].astype("f4")
    for k, v in out.items(): q[k if k[0] == "y" else "f_" + k] = v[u].astype("f4")
    pl.DataFrame(q).write_parquet(D / f"v3f{suf}.parquet", compression="zstd"); np.savez(D / f"v3m{suf}.npz", PF=PF.astype("f8"), ok=np.isfinite(P), FU=FU, V=V.astype("f4"), sd=sd.astype("f4"), beta=beta.astype("f4"), U=U, rk=rkm.astype("f4"), ids=np.array(ids))
    print("币", N, "小时", T, "行", len(ti), "特征", len(q) - 8, "每年平均名单", {y: round(float(U[int((datetime(y, 6, 1, tzinfo=UTC) - T0).total_seconds() // 3600)].sum())) for y in range(2020, end.year + (end.month > 6))})


if __name__ == "__main__":
    warnings.simplefilter("ignore"); e = datetime.fromisoformat(sys.argv[1]).replace(tzinfo=UTC); build(e, sys.argv[2] if len(sys.argv) > 2 else "", e > datetime(2026, 5, 1, tzinfo=UTC))
