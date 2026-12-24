"""OPP-007 B0 有效性验证（docs/research/OPP007-verify-plan.md，看结果前写定）。不调参。

用法：python research/analysis/r28_b0_verify.py open     # 样本内 + 早期段
      LAB_UNSEAL=1 python research/analysis/r28_b0_verify.py sealed "<用户同意的依据>"   # 只跑一次
"""

import hashlib
import json
import math
import sys

import numpy as np
import pandas as pd
import polars as pl
from r09_trend_families import MAJ, ens8, execute, size, stats

from lab import lake, trials
from lab.paths import REPO_ROOT, data_root

OUT = data_root() / "research" / "r28_b0_verify"
IS0, IS1 = pd.Timestamp("2018-05-04", tz="UTC"), pd.Timestamp("2026-04-30", tz="UTC")
RNG = np.random.default_rng(20261224)
OUTRES = {}


def rec(variant, params, metrics, sample="in_sample", note="B0 有效性验证，不调参"):
    trials.record("b0_verify", variant=variant, sample=sample, params=params, metrics=metrics, note=note)
    OUTRES[variant] = metrics
    print(variant, json.dumps(metrics, ensure_ascii=False, default=str), flush=True)


def spot(unseal=None) -> pd.DataFrame:
    d = lake.scan("bn_spot_1d", unseal=bool(unseal), reason=unseal)
    d = d.filter(pl.col("inst_id").is_in(MAJ)).select("ts", "inst_id", "close").collect().to_pandas()
    c = d.pivot_table(index="ts", columns="inst_id", values="close")[MAJ]
    full = pd.date_range(c.index.min(), c.index.max(), freq="D", tz="UTC")
    if len(full) != len(c) or c.isna().any().any():
        raise SystemExit(f"日线有缺口：{full.difference(c.index)[:5]}")
    return c


def early() -> pd.DataFrame:
    d = lake.scan("ext_onchain").filter(pl.col("series").is_in(["cm_btc_PriceUSD", "cm_eth_PriceUSD"])).collect().to_pandas()
    c = d.pivot_table(index="ts", columns="series", values="value")
    c.columns = MAJ
    return c[c.index < IS0]


def sharpe(x):
    return x.mean(axis=-1) / x.std(axis=-1) * math.sqrt(365)


def paired(a: pd.Series, b: pd.Series, block=20, n=5000) -> dict:
    x, T = np.column_stack([a, b]), len(a)
    s = RNG.integers(0, T - block + 1, (n, math.ceil(T / block)))
    idx = (s[:, :, None] + np.arange(block)).reshape(n, -1)[:, :T]
    d = sharpe(x[idx, 0]) - sharpe(x[idx, 1])
    return {"夏普差": round(float(sharpe(x[:, 0]) - sharpe(x[:, 1])), 3), "单侧p": round(float((d <= 0).mean()), 4),
            "90%区间": [round(float(q), 2) for q in np.quantile(d, [.05, .95])]}


def run(S, R, share, cost_mult=1.0, lag=1):
    p = execute(size(S, R, 1.0) * share, R, lag=lag)
    if cost_mult != 1.0:  # execute 固定按 0.1% 扣，额外部分用成交额补扣
        p = p - turnover(size(S, R, 1.0) * share, R, lag) * 0.001 * (cost_mult - 1)
    return p


def turnover(W, R, lag=1):
    """用零收益跑同一引擎，反推每天成交额。"""
    return -execute(W, R * 0.0, lag=lag) / 0.001


def held(W, lag=1):
    w, cur, out = W.fillna(0).to_numpy(), np.zeros(W.shape[1]), []
    for t in range(len(w)):
        if t >= lag:
            g = w[t - lag]
            cur = np.where((np.abs(g - cur) >= 0.05) | ((g == 0) & (cur != 0)), g, cur)
        out.append(cur)
    return pd.DataFrame(np.vstack([np.zeros(W.shape[1]), out[:-1]]), index=W.index, columns=W.columns)


def ledger(C: pd.DataFrame, start, cost=0.001) -> pd.Series:
    """C0：独立写法。逐日按份额和现金记账，只在触发调仓时交易，仓位随价格漂移；目标与上次生效目标比较。"""
    px = {k: C[k].to_numpy() for k in MAJ}
    qty, cash, last, nav = dict.fromkeys(MAJ, 0.0), 1.0, dict.fromkeys(MAJ, 0.0), []

    def target(p, t):
        if t < 250:
            return 0.0
        h = p[: t + 1]
        n = sum(h[-1] > h[-k:].mean() for k in (20, 50, 100, 200)) + sum(h[-1] > h[-1 - k] for k in (20, 60, 120, 250))
        v = np.diff(np.log(h[-61:])).std(ddof=1) * math.sqrt(365)
        return 0.5 * min(1.0, n / 8 * 0.4 / v)
    i0 = C.index.get_loc(start)
    for t in range(i0 - 40, len(C)):  # 提前 40 天热身，让上次生效目标稳定
        total = cash + sum(qty[k] * px[k][t] for k in MAJ)
        for k in MAJ:
            g = target(px[k], t - 1)
            if abs(g - last[k]) >= 0.05 or (g == 0 and last[k] != 0):
                dq = g * total / px[k][t] - qty[k]
                cash -= dq * px[k][t] + abs(dq) * px[k][t] * cost
                qty[k] += dq
                last[k] = g
        nav.append(cash + sum(qty[k] * px[k][t] for k in MAJ))
    s = pd.Series(nav, index=C.index[i0 - 40:]).pct_change()
    return s[s.index >= start]


def maxdd(p):
    e = np.concatenate([[1.0], np.cumprod(1 + np.asarray(p))])
    return float((1 - e / np.maximum.accumulate(e)).max())


def hold(C):
    e = (C / C.iloc[0]).mean(axis=1)
    return e.pct_change().iloc[1:]


def suite(tag, C, S, R, share, lo, hi, mult):
    m = (R.index >= lo) & (R.index <= hi)
    b0 = run(S, R, share, mult)[m]
    pos = held(size(S, R, 1.0) * share)[m]
    exp = float(pos.sum(axis=1).mean())
    rs = (share * R.fillna(0)).sum(axis=1)[m]
    fixed = exp * rs
    one = run(S * 0 + 1.0, R, share, mult)[m]
    par = {"成本": 0.001 * mult, "期间": [str(lo.date()), str(hi.date())]}
    rec(f"{tag}:B0", par, {**stats(b0), "平均仓位": round(exp, 3)})
    rec(f"{tag}:持有(每日再平衡)", par, stats(rs))
    rec(f"{tag}:C1固定比例", par, {**stats(fixed), **paired(b0, fixed)})
    rec(f"{tag}:C2只按波动定仓", par, {**stats(one), "平均仓位": round(float(held(size(S * 0 + 1.0, R, 1.0) * share)[m].sum(axis=1).mean()), 3), **paired(b0, one)})
    # C3：信号在检验段内循环错位
    seg, T = S[m].to_numpy(), int(m.sum())
    ks = np.unique(np.linspace(60, T - 60, 1000).astype(int))
    sh, dd = [], []
    v = size(S * 0 + 1.0, R, 1.0, cap=1e9)[m].to_numpy()  # = 目标波动/波动
    r, sr = R[m].fillna(0).to_numpy(), share[m].to_numpy()
    for k in ks:
        w = pd.DataFrame(np.clip(np.nan_to_num(np.roll(seg, k, axis=0) * v), 0, 1) * sr, index=R.index[m], columns=R.columns)
        p = execute(w, pd.DataFrame(r, index=w.index, columns=w.columns))
        if mult != 1:
            p = p - turnover(w, R[m].fillna(0)) * 0.001 * (mult - 1)
        sh.append(float(sharpe(p.to_numpy())))
        dd.append(maxdd(p))
    a = float(sharpe(b0.to_numpy()))
    rec(f"{tag}:C3错位", {**par, "错位数": len(ks)}, {"真实夏普": round(a, 3), "错位夏普中位": round(float(np.median(sh)), 3), "单侧p": round(float((np.array(sh) >= a).mean()), 4),
        "真实回撤": round(maxdd(b0), 4), "错位回撤中位": round(float(np.median(dd)), 4), "回撤p": round(float((np.array(dd) <= maxdd(b0)).mean()), 4)})
    return b0, fixed, rs


def main_open():
    OUT.mkdir(parents=True, exist_ok=True)
    plan = REPO_ROOT / "docs/research/OPP007-verify-plan.md"
    cfg = REPO_ROOT / "configs/strategies/opp007_b0.toml"
    rec("protocol", {"plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(), "cfg_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest()}, {}, note="判定标准在跑数之前登记")
    C = spot()
    R, S = C / C.shift() - 1, ens8(C)
    half = pd.DataFrame(0.5, index=C.index, columns=MAJ)
    b0, fixed, _ = suite("样本内", C, S, R, half, IS0, IS1, 1.0)
    led = ledger(C, IS0)
    rec("样本内:C0独立记账", {}, {**stats(led), "与原引擎日收益相关": round(float(np.corrcoef(led, b0)[0, 1]), 4)})
    for y in ("2022", "2024"):
        lo = pd.Timestamp(f"{y}-01-01", tz="UTC")
        x, f = b0[b0.index >= lo], fixed[fixed.index >= lo]
        h = hold(C[C.index >= lo - pd.Timedelta(days=1)])
        rec(f"样本内:C4 {y}起", {}, {"B0": stats(x), "固定比例": stats(f), "一直持有": stats(h), **paired(x, f)})
    n, a, b, ratio = 237, [], [], []
    for i in range(0, len(b0) - n, 7):
        w = b0.index[i: i + n]
        hd = maxdd(hold(C.loc[w[0] - pd.Timedelta(days=1): w[-1]]))
        exp_dd = maxdd(fixed.loc[w])
        a.append(maxdd(b0.loc[w]) <= .6 * hd)
        b.append(exp_dd <= .6 * hd)
        ratio.append(maxdd(b0.loc[w]) / hd)
    rec("样本内:C5 G1第1条辨别力", {"窗口天数": n, "步长": 7}, {"窗口数": len(a), "B0通过率": round(float(np.mean(a)), 3), "固定比例通过率": round(float(np.mean(b)), 3), "B0回撤比中位": round(float(np.median(ratio)), 3)})
    E = early()
    Re, Se = E / E.shift() - 1, ens8(E)
    age = E.notna().cumsum()
    ok = age >= 260
    sh = ok.astype(float).div(ok.sum(axis=1).clip(lower=1), axis=0)
    # ens8 对缺值记 0；ETH 未满 260 天时权重为 0
    for mult in (1.0, 5.0):
        suite(f"早期段(成本{mult / 10:.1f}%)", E, Se, Re, sh, pd.Timestamp("2012-01-01", tz="UTC"), pd.Timestamp("2018-05-03", tz="UTC"), mult)
    (OUT / "open.json").write_text(json.dumps(OUTRES, ensure_ascii=False, indent=1, default=str))


def evaluate(C, fng, base_day, tag, sample):
    """base_day 收盘净值记 1，此后到末尾为检验段。G1 第 1、2 条 + 只记录的项目。"""
    R, S = C / C.shift() - 1, ens8(C)
    m = R.index > base_day
    W = size(S, R, 0.5)
    pos = held(W)[m]
    b0 = execute(W, R)[m]
    bh = hold(C[C.index >= base_day])
    exp = float(pos.sum(axis=1).mean())
    fixed = exp * R[MAJ].mean(axis=1)[m]
    dd, hdd = maxdd(b0), maxdd(bh)
    eq = np.cumprod(1 + b0.to_numpy())
    odd = bool((eq <= 0).any() or (pos.to_numpy() < -1e-12).any() or (pos.to_numpy() > 0.5 + 1e-12).any())
    par = {"期间": [str(b0.index[0].date()), str(b0.index[-1].date())], "天数": len(b0)}
    rec(f"{tag}:G1", par, {"B0最大回撤": round(dd, 4), "持有最大回撤": round(hdd, 4), "比值": round(dd / hdd, 4), "第1条通过": dd <= 0.6 * hdd, "第2条通过": not odd}, sample)
    tot = lambda x: round(float(np.prod(1 + np.asarray(x)) - 1), 4)  # noqa: E731
    led = ledger(C, b0.index[0])
    f = fng.reindex(C.index).ffill(limit=3)
    ma = f.rolling(30).mean().shift(1)  # 指数晚 1 天使用
    e2 = execute(W.mul(np.where(ma > ma.shift(5), 1.0, 0.5), axis=0), R)[m]
    h4 = b0 + (1 - pos.sum(axis=1)) * 0.04 / 365
    res = {"B0": b0, "一直持有": bh, "固定比例": fixed, "延迟1天": execute(W, R, lag=2)[m], "独立记账": led, "影子E2": e2, "影子H4": h4}
    rec(f"{tag}:记录", par, {k: {"收益": tot(v), "回撤": round(maxdd(v), 4), "夏普": round(float(sharpe(np.asarray(v))), 2)} for k, v in res.items()} | {"平均仓位": round(exp, 3), "情绪数据截止": str(fng.index.max().date())}, sample)
    rec(f"{tag}:分月", par, {str(k.date())[:7]: [tot(g), tot(bh[g.index])] for k, g in b0.groupby(pd.Grouper(freq="MS"))}, sample)
    seg, v, r = S[m].to_numpy(), size(S * 0 + 1.0, R, 1.0, cap=1e9)[m].to_numpy(), R[m]
    sh, ds = [], []
    base = pd.DataFrame(np.clip(seg * v, 0, 1) * 0.5, index=r.index, columns=MAJ)
    a = execute(base, r)
    for k in range(20, len(seg) - 20):
        p = execute(pd.DataFrame(np.clip(np.roll(seg, k, axis=0) * v, 0, 1) * 0.5, index=r.index, columns=MAJ), r)
        sh.append(float(sharpe(p.to_numpy())))
        ds.append(maxdd(p))
    rec(f"{tag}:C3错位", par, {"错位数": len(sh), "真实夏普": round(float(sharpe(a.to_numpy())), 2), "错位夏普中位": round(float(np.median(sh)), 2), "单侧p": round(float((np.array(sh) >= sharpe(a.to_numpy())).mean()), 3), "回撤p": round(float((np.array(ds) <= maxdd(a)).mean()), 3)}, sample)
    rec(f"{tag}:C1固定比例", par, paired(b0, fixed), sample)
    return b0


def sentiment(unseal=None):
    d = lake.scan("ext_sentiment", unseal=bool(unseal), reason=unseal).filter(pl.col("series") == "fng").collect().to_pandas()
    return d.set_index("ts").value.sort_index()


def main_rehearse():
    """预演：把样本内最后 237 天当成封存段走一遍流程（结果不作证据）。"""
    evaluate(spot(), sentiment(), IS1 - pd.Timedelta(days=237), "预演", "in_sample")


def main_sealed(reason):
    done = OUT / "sealed.json"
    if done.exists():
        sys.exit("封存段已经检验过，只允许一次")
    evaluate(spot(reason), sentiment(reason), IS1, "封存段", "sealed")
    done.write_text(json.dumps(OUTRES, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    {"open": main_open, "rehearse": main_rehearse, "sealed": lambda: main_sealed(sys.argv[2])}[sys.argv[1]]()
