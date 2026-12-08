"""收益指标和显著性检验，从各轮研究里重复出现的写法提炼而来（2026-12-08）。

输入一律是按时间排好序的单期收益（numpy 数组或能转成数组的序列）；
periods_per_year：加密日线 365，A 股日线 252。
"""

import math
from statistics import NormalDist

import numpy as np

_N = NormalDist()


def equity(returns) -> np.ndarray:
    return np.cumprod(1 + np.asarray(returns, dtype=float))


def max_drawdown(eq) -> float:
    """最大回撤（正数，0.34 表示 34%）。eq 是净值序列。"""
    eq = np.asarray(eq, dtype=float)
    return float((1 - eq / np.maximum.accumulate(eq)).max())


def perf(returns, periods_per_year: int = 365) -> dict:
    """年化收益、波动、夏普、最大回撤、卡玛比。净值跌到 0 以下记为爆仓（cagr = -1）。"""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) < 2:
        return {}
    eq = equity(r)
    years = len(r) / periods_per_year
    dead = bool((eq <= 0).any())
    cagr = -1.0 if dead else float(eq[-1] ** (1 / years) - 1)
    sd = float(r.std() * math.sqrt(periods_per_year))
    dd = 1.0 if dead else max_drawdown(eq)
    return {
        "cagr": cagr,
        "vol": sd,
        "sharpe": float(r.mean() * periods_per_year / sd) if sd > 0 else None,
        "max_dd": dd,
        "calmar": cagr / dd if dd > 0 else None,
        "dead": dead,
    }


def by_year(ts, returns) -> dict[int, float]:
    """每个自然年的复利收益。ts 是与 returns 等长的日期或时间序列。"""
    years = np.array([t.year for t in ts])
    r = np.asarray(returns, dtype=float)
    return {int(y): float(np.prod(1 + r[years == y]) - 1) for y in np.unique(years)}


def concentration(ts, returns) -> dict:
    """收益是否靠少数年份：正收益年占比、最好的一年、去掉最好一年后的年化。

    前面几个方向都死在这里（只靠 2008 年、靠每期 1～2 只暴涨股），新方向的报告必须给出这几项。
    """
    yr = by_year(ts, returns)
    best = max(yr, key=yr.get)
    years = np.array([t.year for t in ts])
    rest = np.asarray(returns, dtype=float)[years != best]
    per_year = len(returns) / max(len(yr), 1)
    ex_best = float(np.prod(1 + rest) ** (per_year / len(rest)) - 1) if len(rest) else None
    return {"pos_years": sum(v > 0 for v in yr.values()) / len(yr), "best_year": best,
            "best_year_ret": yr[best], "cagr_ex_best_year": ex_best}


def drop_top(pnl, k: int = 5) -> float:
    """去掉最赚钱的 k 笔（或 k 天）后的总盈亏，用来检查收益是否靠极少数样本。"""
    x = np.sort(np.asarray(pnl, dtype=float))
    return float(x[:-k].sum()) if k > 0 else float(x.sum())


def block_bootstrap_p(a, b, block: int = 20, n: int = 5000, seed: int = 0) -> float:
    """策略 a 的夏普是否高于 b：分块重抽样的单侧 p 值（a、b 为同一时间轴上的收益）。

    p 小表示 a 显著更好。b 可以传全 0 序列，检验 a 的夏普是否大于 0。
    """
    x = np.column_stack([np.asarray(a, dtype=float), np.asarray(b, dtype=float)])
    x = x[~np.isnan(x).any(axis=1)]
    T = len(x)
    if T <= block:
        raise ValueError(f"样本长度 {T} 不足一个块（{block}）")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, T - block, (n, T // block))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)
    xa, xb = x[idx, 0], x[idx, 1]

    def sharpe(z):
        sd = z.std(1)
        return np.divide(z.mean(1), sd, out=np.zeros_like(sd), where=sd > 0)

    return float(((sharpe(xa) - sharpe(xb)) <= 0).mean())


def deflated_sharpe(sr_best: float, srs, T: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """Bailey & López de Prado 的折算夏普：考虑试了多少个方向之后，最好那个夏普真实大于 0 的概率。

    sr_best、srs 都是单期（如日频）夏普，srs 是全部试过的方向的夏普；T 是样本期数；kurt 为非超额峰度。
    """
    srs = list(srs)
    n = len(srs)
    emc = 0.5772156649
    if n > 1:
        sr0 = math.sqrt(float(np.var(srs))) * ((1 - emc) * _N.inv_cdf(1 - 1 / n) + emc * _N.inv_cdf(1 - 1 / (n * math.e)))
    else:
        sr0 = 0.0
    z = (sr_best - sr0) * math.sqrt(T - 1) / math.sqrt(1 - skew * sr_best + (kurt - 1) / 4 * sr_best**2)
    return float(_N.cdf(z))
