from datetime import UTC, date, datetime

import numpy as np
import pytest

from lab import calendar, costs, metrics


# ---- metrics ----

def test_perf_simple_path():
    r = [0.1, -0.5, 1.0]  # 净值 1.1 → 0.55 → 1.1
    m = metrics.perf(r, periods_per_year=3)
    assert m["cagr"] == pytest.approx(0.1)
    assert m["max_dd"] == pytest.approx(0.5)
    assert not m["dead"]


def test_perf_marks_bust():
    m = metrics.perf([0.1, -1.2, 0.1], periods_per_year=3)
    assert m["dead"] and m["cagr"] == -1.0 and m["max_dd"] == 1.0


def test_by_year_and_concentration():
    ts = [date(2020, 1, 1), date(2020, 6, 1), date(2021, 1, 1), date(2022, 1, 1)]
    r = [0.1, 0.1, -0.05, 0.5]
    yr = metrics.by_year(ts, r)
    assert yr == pytest.approx({2020: 0.21, 2021: -0.05, 2022: 0.5})
    c = metrics.concentration(ts, r)
    assert c["best_year"] == 2022 and c["pos_years"] == pytest.approx(2 / 3)


def test_drop_top():
    assert metrics.drop_top([5, 1, -2, 10], k=2) == -1


def test_block_bootstrap_detects_clear_edge():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.01, 2000)
    assert metrics.block_bootstrap_p(noise + 0.003, noise * 0, block=20, n=500) < 0.05
    assert metrics.block_bootstrap_p(noise - 0.003, noise * 0, block=20, n=500) > 0.95


def test_deflated_sharpe_falls_with_more_trials():
    one = metrics.deflated_sharpe(0.08, [0.08], T=1500)
    many = metrics.deflated_sharpe(0.08, list(np.linspace(-0.05, 0.08, 50)), T=1500)
    assert one > many


# ---- costs ----

def test_a_share_min_commission_and_stamp():
    # 1 万元股票卖出：佣金 max(3, 5)=5，经手过户证管 0.641，印花税 5
    assert costs.a_share_cost(10_000, "sell") == pytest.approx(5 + 0.641 + 5)
    # ETF 买入没有印花税
    assert costs.a_share_cost(100_000, "buy", "etf") == pytest.approx(30 + 4)
    with pytest.raises(ValueError):
        costs.a_share_cost(1, "hold")


def test_crypto_cost_is_taker_plus_slip():
    assert costs.crypto_cost(10_000) == pytest.approx(15)
    assert costs.crypto_cost(10_000, "spot", slip=0) == pytest.approx(10)


# ---- calendar ----

CAL = np.array([date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7), date(2026, 1, 9)])


def test_next_prev_offset():
    assert calendar.next_day(CAL, date(2026, 1, 7)) == date(2026, 1, 9)
    assert calendar.next_day(CAL, date(2026, 1, 7), strict=False) == date(2026, 1, 7)
    assert calendar.prev_day(CAL, date(2026, 1, 8)) == date(2026, 1, 7)
    assert calendar.offset(CAL, date(2026, 1, 6), 2) == date(2026, 1, 9)
    with pytest.raises(ValueError):
        calendar.offset(CAL, date(2026, 1, 8), 1)


def test_first_tradable_day_respects_close():
    # 北京时间 1 月 6 日 14:00（UTC 06:00）发布 → 当天可用
    assert calendar.first_tradable_day(CAL, datetime(2026, 1, 6, 6, tzinfo=UTC)) == date(2026, 1, 6)
    # 北京时间 1 月 7 日 16:00（UTC 08:00）收盘后发布 → 顺延，1 月 8 日休市 → 1 月 9 日
    assert calendar.first_tradable_day(CAL, datetime(2026, 1, 7, 8, tzinfo=UTC)) == date(2026, 1, 9)
    # 北京时间 1 月 7 日 01:00 发布（UTC 1 月 6 日 17:00）→ 1 月 7 日
    assert calendar.first_tradable_day(CAL, datetime(2026, 1, 6, 17, tzinfo=UTC)) == date(2026, 1, 7)
