"""5 倍永续的风险量级：一小时内的不利波动（含强平），以及不同仓位下的回撤。

描述统计加假设模拟：方向随机、净优势是假设值，不是任何策略的回测，不记试验日志。
用法：uv run python research/analysis/r50_leverage_risk.py adverse|sizing
"""

import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from lab import lake

END = datetime(2026, 5, 1, tzinfo=UTC)
LEV = 5


def adverse() -> None:
    """整点开仓、持有到小时末：多空各算一次，不利波动超过各档的次数。"""
    h = lake.scan("okx_swap_1h").filter(pl.col("ts") < END).select(
        "ts", "inst_id", "vol_quote", dn=1 - pl.col("low") / pl.col("open"), up=pl.col("high") / pl.col("open") - 1).collect()
    # 山寨币：每天按此前 30 天成交额排第 3～32 名，不用事后名单
    d = (h.group_by("inst_id", day=pl.col("ts").dt.truncate("1d")).agg(v=pl.col("vol_quote").sum()).sort("inst_id", "day")
         .with_columns(v30=pl.col("v").shift(1).rolling_mean(30).over("inst_id")).drop_nulls()
         .with_columns(rk=pl.col("v30").rank("ordinal", descending=True).over("day")))
    h = h.with_columns(day=pl.col("ts").dt.truncate("1d")).join(d.select("inst_id", "day", "rk"), on=["inst_id", "day"])
    for name, f in (("BTC", pl.col("inst_id") == "BTC-USDT-SWAP"), ("ETH", pl.col("inst_id") == "ETH-USDT-SWAP"),
                    ("山寨 3～32 名", pl.col("rk").is_between(3, 32) & ~pl.col("inst_id").is_in(["BTC-USDT-SWAP", "ETH-USDT-SWAP"]))):
        g = h.filter(f)
        print(f"\n{name}：{g.height} 个币×小时；最大不利 做多 {g['dn'].max():.1%} 做空 {g['up'].max():.1%}")
        for x in (0.01, 0.02, 0.03, 0.05, 0.10, 0.18):
            a, b = (g["dn"] >= x).sum(), (g["up"] >= x).sum()
            days = g.filter(pl.max_horizontal("dn", "up") >= x)["day"].n_unique()
            print(f"  ≥{x:4.0%}（保证金 {x * LEV:4.0%}） 做多 {a:6d} 次 {a / g.height:.4%}  做空 {b:6d} 次 {b / g.height:.4%}  分布在 {days} 天")


def sizing() -> None:
    """用 BTC、ETH 高波动时段的真实 15 分钟涨跌做抽样，随机方向加上假设净优势，每天 10 笔、一年。"""
    a = datetime(2025, 1, 1, tzinfo=UTC)
    pool = []
    for c in ("BTC", "ETH"):
        s = (lake.scan("okx_swap_1m").filter((pl.col("inst_id") == f"{c}-USDT-SWAP") & (pl.col("ts") >= a) & (pl.col("ts") < END))
             .select("ts", "close").sort("ts").collect().filter(pl.col("ts").dt.minute() % 15 == 0))
        r = s.select(r=pl.col("close").pct_change())["r"]
        q = pl.DataFrame({"r": r, "v": r.rolling_std(12).shift(1)}).drop_nulls()
        pool.append(q.filter(pl.col("v") >= q["v"].quantile(0.9))["r"].to_numpy())
    pool = np.concatenate(pool)
    rng = np.random.default_rng(7)
    n, days, per = 4000, 365, 10
    x = rng.choice(pool, (n, days * per)) * rng.choice([-1, 1], (n, days * per))
    x -= x.mean()
    print(f"单笔标准差 {pool.std() * 1e4:.0f}bp，每天 {per} 笔，{n} 条路径")
    for margin in (0.1, 0.2, 0.5, 1.0):
        for e in (-3, 0, 1, 3, 5):
            eq = np.cumprod(np.maximum(1 + (x + e / 1e4) * LEV * margin, 1e-9), axis=1)
            dd = (1 - eq / np.maximum(np.maximum.accumulate(eq, axis=1), 1)).max(axis=1)
            print(f"保证金占账户 {margin:4.0%}（实际 {LEV * margin:.1f} 倍） 净优势 {e:+d}bp：一年中位 {np.median(eq[:, -1]) - 1:+8.0%}  "
                  f"最大回撤中位 {np.median(dd):4.0%}  亏到本金 90% 的概率 {(eq.min(axis=1) <= 0.9).mean():4.0%}  亏掉一半的概率 {(eq.min(axis=1) <= 0.5).mean():4.0%}")


if __name__ == "__main__":
    {"adverse": adverse, "sizing": sizing}[sys.argv[1]]()
