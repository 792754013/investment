"""交易成本，默认取悲观值（CLAUDE.md 研究纪律第 4 条），从各轮研究里提炼（2026-12-08）。

A 股规则数字来自 E4（docs/research/E04-tax-fees.md）；开户拿到书面费率后，调用时传入实际的 rate / minimum。
加密按 taker，费率来自 OPP-001 的交易所对比和 OPP-006、OPP-007 的成本口径（普通用户档）。
"""

# ---- A 股 ----
STAMP_SELL_STOCK = 0.0005  # 股票卖出印花税（2023-08-28 起）；ETF、LOF、可转债不征
FEES_STOCK = 0.0000341 + 0.00002 + 0.00001  # 经手费 + 证管费 + 过户费，双向
FEES_ETF = 0.00004  # ETF 经手费，双向
FEES_CB = 0.00001  # 可转债经手费，双向
COMMISSION_RATE = 0.0003  # 悲观档：万 3
COMMISSION_MIN = 5.0  # 每笔最低 5 元
_A_FEES = {"stock": FEES_STOCK, "etf": FEES_ETF, "cb": FEES_CB}


def commission(amount: float, rate: float = COMMISSION_RATE, minimum: float = COMMISSION_MIN) -> float:
    return max(rate * amount, minimum) if amount > 0 else 0.0


def a_share_cost(amount: float, side: str, kind: str = "stock", *, rate: float = COMMISSION_RATE,
                 minimum: float = COMMISSION_MIN, slip: float = 0.0) -> float:
    """A 股单笔成本（元）。side：buy / sell；kind：stock / etf / cb；slip：单边冲击成本比例。

    冲击成本因品种流动性差别很大，默认 0，需要按研究对象另给悲观值
    （参考：可转债按 0.1%，宽基 ETF 半个价差约 0.02%）。
    """
    if side not in ("buy", "sell") or kind not in _A_FEES:
        raise ValueError(f"side={side!r} kind={kind!r}")
    c = commission(amount, rate, minimum) + (_A_FEES[kind] + slip) * amount
    if kind == "stock" and side == "sell":
        c += STAMP_SELL_STOCK * amount
    return c


# ---- 加密 ----
TAKER = {"perp": 0.0005, "spot": 0.0010}  # Binance / OKX 普通用户 taker
CRYPTO_SLIP = 0.0010  # 单边滑点悲观值（OPP-001、OPP-006 用的口径）


def crypto_cost(notional: float, market: str = "perp", slip: float = CRYPTO_SLIP) -> float:
    """加密单边成交成本（元或 USDT，与 notional 同单位），taker 加滑点。"""
    return notional * (TAKER[market] + slip)
