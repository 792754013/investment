"""A 股交易日历和"信息在哪一天能用"的对齐，从 E3、可转债事件研究、指数调样研究里提炼（2026-12-08）。

交易日来自数据集 trade_cal（cash_mm.py 入库，交易日按 07:00 UTC 记）。
事件研究里最容易犯的错是用到了收盘后才公布的信息：公告在 15:00（北京时间）之后发布，最早下一个交易日才能交易。
"""

from datetime import date, datetime, timedelta

import numpy as np

CST = timedelta(hours=8)
CLOSE_HOUR_CST = 15


def trading_days() -> np.ndarray:
    """全部 A 股交易日（datetime.date，升序）。只读封存起点之前的部分。"""
    from lab import lake

    return np.array(sorted(t.date() for t in lake.scan("trade_cal").collect()["ts"]))


def next_day(cal: np.ndarray, d: date, *, strict: bool = True) -> date:
    """d 之后（strict=False 时含 d 当天）的第一个交易日。"""
    i = np.searchsorted(cal, d, side="right" if strict else "left")
    if i >= len(cal):
        raise ValueError(f"{d} 之后的交易日超出日历范围（最后一天 {cal[-1]}）")
    return cal[i]


def prev_day(cal: np.ndarray, d: date, *, strict: bool = False) -> date:
    """d 之前（strict=False 时含 d 当天）的最后一个交易日。"""
    i = np.searchsorted(cal, d, side="left" if strict else "right") - 1
    if i < 0:
        raise ValueError(f"{d} 之前没有交易日（第一天 {cal[0]}）")
    return cal[i]


def first_tradable_day(cal: np.ndarray, ts_utc: datetime, *, pre_open: bool = False) -> date:
    """一条信息（UTC 时间戳）最早能在哪个交易日按收盘价成交。

    北京时间收盘（15:00）之前发布、且当天是交易日：当天可用；否则顺延到下一个交易日。
    pre_open=True 表示明确在开盘前发布（如盘前公告），当天可用。
    """
    t = ts_utc + CST
    d = t.date()
    same_day = pre_open or t.hour < CLOSE_HOUR_CST
    return next_day(cal, d, strict=not same_day)


def offset(cal: np.ndarray, d: date, n: int) -> date:
    """从交易日 d 起数第 n 个交易日（n 可为负）。d 必须是交易日。"""
    i = int(np.searchsorted(cal, d))
    if i >= len(cal) or cal[i] != d:
        raise ValueError(f"{d} 不是交易日")
    j = i + n
    if not 0 <= j < len(cal):
        raise ValueError(f"{d} 偏移 {n} 天超出日历范围")
    return cal[j]
