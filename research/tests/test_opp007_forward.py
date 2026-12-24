"""前向记录逐日运行的结果必须和回测引擎一致；缺口按 G1 第 2 节处理。用合成价格，不读行情。"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE / "analysis"), str(BASE / "forward")]
import opp007_forward as f  # noqa: E402
from r09_trend_families import execute  # noqa: E402


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2020-01-01", periods=700, tz="UTC")
    drift = 0.004 * np.sign(np.sin(np.arange(700) / 60))[:, None]
    return pd.DataFrame(100 * np.exp(np.cumsum(drift + rng.normal(0, .03, (700, 2)), axis=0)), index=idx, columns=f.MAJ)


def replay(C, days):
    rows = []
    for i in days:
        row, gaps = f.next_row(rows[-1] if rows else None, C.iloc[: i + 1], 1.0)
        rows.append({k: str(v) for k, v in row.items()})
    return rows, gaps


def test_matches_backtest(prices):
    rows, _ = replay(prices, range(400, 700))
    got = f.account(rows, prices)
    want = execute(f.targets(prices), prices / prices.shift() - 1).loc[got.index]
    assert np.allclose(got, want, atol=1e-12)
    assert len({r["pos_btc"] for r in rows}) > 5
    assert np.allclose(f.account(rows, prices, "e2_"), got)


def test_gap_keeps_position(prices):
    full, _ = replay(prices, range(400, 700))
    i = next(k for k in range(5, 299) if full[k]["pos_btc"] != full[k - 1]["pos_btc"])  # 第 i 天本该调仓
    rows, gaps = replay(prices, [400 + k for k in range(i + 1) if k != i - 1])
    assert gaps == [full[i - 1]["day"]]
    assert rows[-1]["pos_btc"] == rows[-2]["pos_btc"] != full[i]["pos_btc"]
    assert len(f.account(rows, prices)) == i


def test_evaluate_refuses_early(prices, tmp_path):
    rows, _ = replay(prices, range(400, 410))
    f.check_frozen(tmp_path)
    for r in rows:
        f.append(tmp_path / "record.csv", f.COLS, r)
    with pytest.raises(SystemExit, match="未满 6 个月"):
        f.evaluate(tmp_path)
