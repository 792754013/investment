"""Live B0 snapshot for the morning email. No history stored or performance evaluated."""
import math
import statistics
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import httpx

CFG = tomllib.loads((Path(__file__).resolve().parents[1] / "configs/strategies/opp007_b0.toml").read_text())
DAY = 86400000


def closes(rows, cutoff):
    if len(rows) != 1000:
        raise ValueError("日线数量不足")
    prices = []
    for i, row in enumerate(rows, -len(rows)):
        start = cutoff + i * DAY
        price = float(row[4])
        if (row[0] != start or row[6] != start + DAY - 1
                or not math.isfinite(price) or price <= 0):
            raise ValueError("日线缺失、过期或价格异常")
        prices.append(price)
    return prices


def signal(p):
    s, size = CFG["signal"], CFG["sizing"]
    count = sum(p[-1] > statistics.fmean(p[-n:]) for n in s["ma_windows"])
    count += sum(p[-1] > p[-1-n] for n in s["mom_windows"])
    n = size["vol_window"]
    vol = statistics.stdev(math.log(b/a) for a,b in zip(p[-n-1:-1], p[-n:])) * math.sqrt(365)
    if vol == 0:
        raise ValueError("波动率异常")
    target = CFG["universe"]["share"] * min(size["cap"], count / 8 * size["target_vol"] / vol)
    return count, vol, target


def adjust(old, target):
    return target if target == 0 or abs(target - old) + 1e-12 >= CFG["execution"]["band"] else old


def snapshot(p):
    # A zero target resets band history unambiguously. Never assume an opening position.
    history = []
    for end in range(len(p), 250, -1):
        entry = signal(p[:end])
        history.append(entry)
        if len(history) >= 3 and entry[2] == 0:
            break
    else:
        raise ValueError("无法从近期日线确认前次生效目标")
    effective = 0
    for _, _, target in reversed(history[1:]):
        effective = adjust(effective, target)
    count, vol, raw = history[0]
    return (f"收盘 {p[-1]:,.2f} USDT，24h {p[-1]/p[-2]-1:+.2%}，"
            f"信号 {history[1][0]}/8 → {count}/8，年化波动 {vol:.2%}，"
            f"今日生效 {effective:.2%}，最新理论 {raw:.2%}，明日计划 {adjust(effective, raw):.2%}")


def main():
    cutoff = int(datetime.now(UTC).timestamp() * 1000) // DAY * DAY
    print(datetime.fromtimestamp(cutoff/1000, UTC).date(), "北京时间 08:00 收盘")
    for symbol in CFG["universe"]["assets"]:
        for host in ("data-api.binance.vision", "api.binance.com"):
            try:
                response = httpx.get(f"https://{host}/api/v3/klines", timeout=15, params={
                    "symbol": symbol, "interval": "1d", "limit": 1000, "endTime": cutoff-1})
                response.raise_for_status()
                report = snapshot(closes(response.json(), cutoff))
                print(symbol, report, response.url)
                break
            except (httpx.HTTPError, ValueError, TypeError, IndexError, KeyError) as exc:
                error = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        else:
            raise SystemExit(f"{symbol} 无法生成完整日报 {error}")


if __name__ == "__main__":
    main()
