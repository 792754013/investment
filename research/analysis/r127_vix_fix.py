"""D36 独立复核之后的核实和补算（note 一律写“复核后修正”；主口径没有改）。

1. 主口径重跑：确认数字不变，并把每段持仓盈亏按两种口径相加；
2. 近月的另一种定义（第一个到期日晚于当日的合约），只改信号；
3. UVXY 通道的重抽样区间；4. 2007-01～2018-02 子段里相邻规则的结果；
5. 一直做空：2010-05-06 强平日改用结算价；6. 数据集里结算价为 0 的范围。

用法：python research/analysis/r127_vix_fix.py
"""

import numpy as np
import polars as pl

import r127_vix_carry as r
from lab import lake, metrics, trials

NOTE = "复核后修正"
PENDING = []  # 全部跑完再登记，免得中途出错后重跑造成重复行


def boot(y, X, n=5000, block=13, seed=36):
    """与 r.boot_p 同样的 13 周分块，返回年化截距的重抽样值（百分比）。"""
    rng = np.random.default_rng(seed)
    T = len(y)
    A = np.column_stack([np.ones(T), X])
    o = []
    for _ in range(n):
        i = (rng.integers(0, T - block + 1, T // block + 1)[:, None] + np.arange(block)).ravel()[:T]
        o.append(np.linalg.solve(A[i].T @ A[i], A[i].T @ y[i])[0] * 5200)
    return np.array(o)


def one(tag, x, st, ci=False, rec=None, **kw):
    o, (d, s, eps, liq, w) = r.summarize(x, st, **kw)
    y, b = w["s"].to_numpy(), w["spx_x"].to_numpy()
    A = np.column_stack([np.ones(len(y)), b])
    e = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    o["t_ols"] = o["alpha"] / 52 / float(np.sqrt(e @ e / (len(y) - 2) * np.linalg.inv(A.T @ A)[0, 0]))
    g1, g2 = np.array([z[1] for z in eps]), np.array([z[2] for z in eps])
    o |= dict(eps_sum=g1.sum(), eps_ex5=metrics.drop_top(g1, 5), eps_sum0=g2.sum(), eps_ex5_0=metrics.drop_top(g2, 5))
    if ci:
        q = boot(y, b)
        o["p"], o["a_lo"], o["a_hi"] = float((q <= 0).mean()), *np.percentile(q, [2.5, 97.5]) / 100
        o["n_lo"], o["n_hi"] = np.percentile(boot(y, np.zeros((len(y), 0))), [2.5, 97.5]) / 100
    o = {k: float(v) if isinstance(v, np.floating) else v for k, v in o.items()}
    r.show(tag, o)
    print("      t_ols %.2f  强平 %s" % (o["t_ols"], [z.isoformat() for z in liq]),
          "p %.4f 扣标普区间 %.2f%%～%.2f%%  净收益区间 %.2f%%～%.2f%%" % (o["p"], *(100 * o[k] for k in ("a_lo", "a_hi", "n_lo", "n_hi"))) if ci else "")
    PENDING.append(dict(variant=f"复核后_{tag}", params=r.MAIN | {"start": st, "end": x["d"].max()} | kw | (rec or {}), metrics=r.jr(o), sample="in_sample", note=NOTE))
    return o


x = r.panel()
print(r.H)
print("# 1 主口径重跑")
for st in (r.START, r.RECENT):
    o = one(f"主口径 {st}", x, st, ci=True)
    print("      每段占当时本金相加 %.2f%%，去掉最好5段 %.2f%%；按初始本金计的金额相加 %.2f%%，去掉最好5段 %.2f%%" % tuple(100 * o[k] for k in ("eps_sum", "eps_ex5", "eps_sum0", "eps_ex5_0")))

print("# 2 近月 = 第一个到期日晚于当日的合约（只改信号，合成序列不变）")
m = r.contracts().filter(pl.col("expiry") > pl.col("d")).sort("d", "expiry").group_by("d", maintain_order=True).agg(pl.col("settle").first().alias("m1a"))
xa = x.join(m, on="d", how="left").sort("d")
q = xa.filter(pl.col("d") >= r.START)
s0, s1 = r.signal(xa, 0.95, True), r.signal(xa.with_columns(pl.col("m1a").alias("m1")), 0.95, True)
k = (xa["d"] >= r.START).to_numpy()
print("2007 年起近月价格不同的天数", int((q["m1"] - q["m1a"]).abs().gt(1e-9).sum()), "信号不同的天数", int((s0 != s1)[k].sum()))
xa = xa.with_columns(pl.col("m1a").alias("m1"))
for st in (r.START, r.RECENT):
    o = one(f"近月另一定义 {st}", xa, st, ci=True, rec={"near": "first_expiry_after_t"})
    print("      去掉最好5段：占当时本金 %.2f%%，按金额 %.2f%%" % (100 * o["eps_ex5"], 100 * o["eps_ex5_0"]))

print("# 3 UVXY 通道的区间")
for f in (0.0, 0.009, 0.01, 0.02):
    one(f"UVXY 资金费每月{f:.1%}", x, r.RECENT, ci=True, chan="uvxy", fund=f)

print("# 4 2007-01～2018-02 子段（事后切分）")
xs = x.filter(pl.col("d") < r.RECENT)
for tag, kw in ([("主口径", {})] + [(f"比值<{z}", dict(ratio=z)) for z in (0.85, 0.90, 0.92, 0.98, 1.00)]
                + [("只看比值0.95", dict(contango=False)), ("只看近月高于现货", dict(ratio=None)), ("一直做空", dict(ratio=None, contango=False)),
                   ("次日开盘执行", dict(exec="next_open")), ("成本2倍", dict(cost=2.0))]):
    one(f"早段 {tag}", xs, r.START, ci=True, **kw)
orig = r.signal
r.signal = lambda *a: np.roll(orig(*a), 1)
one("早段 信号再晚一天", xs, r.START, ci=True, rec={"lag": 2})
r.signal = orig

print("# 5 一直做空，2010-05-06 用结算价判断强平")
D = pl.date(2010, 5, 6)
print(r.contracts().filter((pl.col("d") == D) & (pl.col("expiry") < pl.date(2010, 7, 1))).select("d", "expiry", "open", "high", "settle"))
print(x.filter(pl.col("d") == D).select("d", "ret", "ret_high"))
one("一直做空 全段", x, r.START, ratio=None, contango=False)
one("一直做空 全段 2010-05-06不强平", x.with_columns(pl.when(pl.col("d") == D).then(pl.col("ret")).otherwise(pl.col("ret_high")).alias("ret_high")), r.START,
    ratio=None, contango=False, rec={"ret_high_20100506": "settle"})

print("# 6 结算价为 0 的行")
z = lake.scan("d10_vx_contract").filter(pl.col("settle") == 0).select("d", "expiry", "close", "src").collect()
f = z.with_columns((pl.col("d") == pl.col("d").min().over("expiry")).alias("x"))
print("共", z.height, "行", z["d"].min(), z["d"].max(), "其中 close 也为 0：", z.filter(pl.col("close") == 0).height)
print(z.filter(pl.col("d").dt.year() == 2013).group_by("src").agg(pl.len(), pl.col("d").min().alias("a"), pl.col("d").max().alias("b"), (pl.col("close") == 0).sum().alias("close0")).sort("src"))
first = lake.scan("d10_vx_contract").group_by("expiry").agg(pl.col("d").min().alias("d0")).collect()
o = z.filter(~pl.col("d").is_between(pl.date(2013, 1, 2), pl.date(2013, 5, 17))).join(first, on="expiry")
print("2013-01-02～05-17 之外", o.height, "行，其中挂牌首日", o.filter(pl.col("d") == pl.col("d0")).height, o["d"].min(), o["d"].max(), "close 也为 0", o.filter(pl.col("close") == 0).height)
print(o.filter(pl.col("d") != pl.col("d0")).head(12))
a = lake.scan("d10_vx_contract").filter(pl.col("d").is_between(pl.date(2013, 1, 2), pl.date(2013, 5, 17))).with_columns((pl.col("settle") == 0).alias("z0"), (pl.col("expiry") >= pl.date(2013, 5, 1)).alias("late")).group_by("late", "z0").len().collect()
print("2013-01-02～05-17 内：", a)

for z in PENDING:
    trials.record(r.EXP, **z)
print("登记", len(PENDING), "行")
