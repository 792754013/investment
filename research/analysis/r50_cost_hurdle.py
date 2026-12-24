"""短线研究的成本门槛：各持有时长的波动，对比来回成本，算打平所需的预测相关系数。

描述统计，不含信号和收益回测，不记试验日志。只读 2025-01～2026-04 的 lake 数据。
打平相关系数 = 来回成本 / (2.338 × σ)：只做信号最强的 5%（双侧）时，标准正态 |z| 的均值是 2.338。
线性、正态的近似，只用来判断量级。

用法：uv run python research/analysis/r50_cost_hurdle.py BTC|ETH|ALT
"""

import sys
from datetime import UTC, datetime

import polars as pl

from lab import lake

A, B = datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 5, 1, tzinfo=UTC)
TOP5 = 2.338
IN = (pl.col("ts") >= A) & (pl.col("ts") < B)


def show(name: str, r: pl.Series, costs: tuple[int, ...]) -> None:
    sd = r.std()
    need = "  ".join(f"{c}bp→{c / (TOP5 * sd):.3f}" for c in costs)
    print(f"{name:22s} σ={sd:6.1f}bp  平均涨跌={r.abs().mean():5.1f}bp  打平相关系数 {need}")


def major(coin: str) -> None:
    s = (lake.scan("bn_swap_1s").filter(IN & (pl.col("inst_id") == f"{coin}-USDT-SWAP"))
         .select("ts", "close").sort("ts").collect())
    for lab, sec in (("10秒", 10), ("1分钟", 60), ("5分钟", 300), ("15分钟", 900), ("1小时", 3600)):
        g = s.group_by_dynamic("ts", every=f"{sec}s").agg(pl.col("close").last())
        r = g.select(r=pl.col("close").log().diff() * 1e4, d=pl.col("ts").diff().dt.total_seconds()).filter(
            pl.col("d") == sec)["r"]
        show(f"{coin} {lab}", r, (3, 6, 9, 14))
        if sec in (300, 900):  # 只看此前 12 根波动最高的 10%
            d = pl.DataFrame({"r": r, "v": r.rolling_std(12).shift(1)}).drop_nulls()
            show(f"{coin} {lab} 高波动", d.filter(pl.col("v") >= d["v"].quantile(0.9))["r"], (3, 6, 9, 14))


def alts() -> None:
    """成交额第 3～32 名。名单按全期成交额取，有事后眼光，只用来看波动量级。"""
    lz = lake.scan("okx_swap_1m").filter(IN)
    ids = (lz.group_by("inst_id").agg(v=pl.col("vol_quote").sum(), n=pl.len()).filter(pl.col("n") > 400_000)
           .sort("v", descending=True).collect()["inst_id"][2:32].to_list())
    x = lz.filter(pl.col("inst_id").is_in(ids)).select("inst_id", "ts", "close").sort("inst_id", "ts").collect()
    for m in (1, 5, 15, 60):
        sd = (x.filter(pl.col("ts").dt.epoch("s") // 60 % m == 0)
              .with_columns(r=pl.col("close").log().diff().over("inst_id") * 1e4).drop_nulls()
              .group_by("inst_id").agg(s=pl.col("r").std()))["s"].median()
        print(f"山寨 {m} 分钟 σ中位={sd:.0f}bp  打平相关系数 "
              + "  ".join(f"{c}bp→{c / (TOP5 * sd):.3f}" for c in (6, 20)))


if __name__ == "__main__":
    alts() if sys.argv[1] == "ALT" else major(sys.argv[1])
