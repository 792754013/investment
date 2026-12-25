"""D36 自查和事后核对（在 r127_vix_carry.py run 之后写的，全部标“事后”）。

1. 用同一合成序列和同一信号，向量化核对“每天再平衡、零成本、不设强平”版本的盈亏相乘（不是主口径本身，也查不出合成序列、近月定义、成本或强平的错）；2. 信号逐日明细（几次冲击前后）；
3. 主指标的重抽样区间；4. 2007-01～2018-02 子段；5. 错一天敏感性（信号再晚一天）。
"""

from datetime import date

import numpy as np
import polars as pl

import r127_vix_carry as r
from lab import metrics, trials

x = r.panel()
d = np.array(x["d"].to_list())
S = r.signal(x, 0.95, True)
ret = x["ret"].to_numpy()
i0 = int(np.argmax(d >= r.START))

# 1 盈亏核对：每天恒定 10% 名义、零成本、信号 t 日、t+1 结算成交、收益从 t+2 计
pos = np.roll(S, 2).astype(float)
v = -0.10 * pos[i0:] * ret[i0:]
_, s, _, _, _ = r.sim(x, r.START, rebal="day", cost=0.0, margin=None)
print("向量化核对 对 逐日回测（每天再平衡、零成本）：年化均值 %.3f%% / %.3f%%，日差最大 %.6f" % (v.mean() * 25200, s.mean() * 25200, np.abs(v - s)[2:].max()))
# 换手和成本占用
flip = np.abs(np.diff(np.roll(S, 1)[i0:].astype(int))).sum()
print("开平次数 %d，年均 %.1f 次；开平成本约占本金年化 %.2f%%" % (flip, flip / 19.3, flip / 19.3 * 0.1 * np.nanmean(0.05 / x["px"].to_numpy()[i0:]) * 100))

# 2 冲击前后的信号
f = x.with_columns((pl.col("vix") / pl.col("vix3m")).alias("ratio"), pl.Series("S", S))
for a, b in ((date(2018, 1, 30), date(2018, 2, 7)), (date(2020, 2, 20), date(2020, 2, 26)), (date(2020, 6, 8), date(2020, 6, 12)),
             (date(2024, 7, 31), date(2024, 8, 6)), (date(2025, 3, 31), date(2025, 4, 7))):
    print(f.filter(pl.col("d").is_between(a, b)).select("d", "vix", "vix3m", pl.col("ratio").round(3), "m1", "S", pl.col("ret").round(3), pl.col("ret_high").round(3)))


def ci(y, X, n=5000, block=13, seed=36):
    rng = np.random.default_rng(seed)
    T = len(y)
    A = np.column_stack([np.ones(T), X])
    o = []
    for _ in range(n):
        i = (rng.integers(0, T - block + 1, T // block + 1)[:, None] + np.arange(block)).ravel()[:T]
        o.append(np.linalg.solve(A[i].T @ A[i], A[i].T @ y[i])[0] * 5200)
    return np.percentile(o, [2.5, 97.5]).round(2)


for tag, st, en, kw in (("主口径全段", r.START, None, {}), ("主口径 2018-03 起", r.RECENT, None, {}), ("主口径 2007-01～2018-02（事后）", r.START, r.RECENT, {}),
                        ("一直做空全段", r.START, None, dict(ratio=None, contango=False)), ("一直做空 2018-03 起", r.RECENT, None, dict(ratio=None, contango=False)),
                        ("UVXY 零资金费", r.RECENT, None, dict(chan="uvxy")), ("UVXY 资金费2%", r.RECENT, None, dict(chan="uvxy", fund=0.02))):
    xx = x.filter(pl.col("d") < en) if en else x
    dd, s, eps, _, _ = r.sim(xx, st, **kw)
    w = r.weekly(xx, dd, s)
    y, b = w["s"].to_numpy(), w["spx_x"].to_numpy()
    co, t, _ = r.reg(y, b)
    m = metrics.perf(s, 252)
    print(f"{tag}: 净 {m['cagr']:.2%} 回撤 {m['max_dd']:.2%} alpha {co[0] * 52:.2%} t {t:.2f} 95%区间 {ci(y, b)}  净收益95%区间 {ci(y, np.zeros((len(y), 0)))}")
    if en:
        trials.record(r.EXP, variant="事后_2007-2018-02", params=r.MAIN | {"start": st, "end": en}, metrics={"net": round(m["cagr"], 5), "alpha": round(co[0] * 52, 5), "t": round(t, 3)},
                      sample="in_sample", note="事后子段")

# 5 信号再晚一天（检查有没有靠成交时点）

orig = r.signal
r.signal = lambda z, ratio, contango: np.roll(orig(z, ratio, contango), 1)
for st in (r.START, r.RECENT):
    o, _ = r.summarize(x, st)
    r.show(f"事后：信号再晚一天 {st}", o)
    trials.record(r.EXP, variant="事后_信号再晚一天", params=r.MAIN | {"start": st}, metrics=r.jr(o), sample="in_sample", note="事后")
r.signal = orig
