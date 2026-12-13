"""Offline arithmetic and timestamp checks for the high-exposure research archive."""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

OUT = Path(__file__).resolve().parents[2] / "docs/research/news/news-exposure"


def table(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_denominators():
    rows = table("02-exposure")
    assert len({r["id"] for r in rows}) == len(rows) == 35
    assert len(table("02-panel")) == 632
    assert len(table("01-screen")) == 276
    assert sum(int(r["len"]) for r in table("01-sources")) == 103098
    assert sum(int(r["major"]) for r in rows) == 21
    assert sum(int(r["legacy"]) for r in rows) == 22
    assert {r["id"] for r in rows if r["major"] == "1" and r["bucket"] == "high"} == {
        "556"
    }
    for r in rows:
        w = float(r["BTC"]) + float(r["ETH"])
        assert 0 <= w <= 1.00000001
        assert r["bucket"] == ("high" if w >= 0.50 else "mid" if w else "zero")
        if r["confirmed"]:
            assert datetime.fromisoformat(r["confirmed"]) >= datetime.fromisoformat(
                r["first_at"]
            )
    days = table("02-days")
    assert len(days) == 1581 and sum(d["bucket"] == "high" for d in days) == 645
    assert (
        sum(d["bucket"] == "high" and d["candidate_count"] == "0" for d in days) == 473
    )


def test_actions_and_exposures():
    data = table("04-event-windows")
    assert len(data) == 350
    assert {x["id"] for x in data if x["group"] == "D" and int(x["acted"])} == {
        "277",
        "283",
        "289",
        "304",
        "443",
    }
    assert not any(int(x["eligible"]) for x in data if x["group"] == "E")
    assert {x["id"] for x in data if x["group"] == "F" and int(x["acted"])} == {
        "143",
        "257",
    }
    for r in data:
        if r["eligible"] == "1":
            assert int(r["time_min"]) >= int(r["first_exec_min"])
        if r["early"] == "1":
            assert float(r["lead_signal_h"]) > 0 and r["pending"] == "0"
        assert float(r["min168"]) <= float(r["min72"]) <= float(r["min24"]) <= 0
    ftx = next(x for x in data if x["group"] == "C" and x["id"] == "143")
    assert float(ftx["lead_signal_h"]) == pytest.approx(13 + 1 / 3)
    assert float(ftx["lead_trade_h"]) == pytest.approx(37 + 1 / 3)


def test_base_vs_earlier_execution():
    log = table("04-trades")
    a = [x for x in log if x["group"] == "A"]
    b = [x for x in log if x["group"] == "B"]
    assert len(a) == len(b) == 427
    for slow, fast in zip(a, b, strict=True):
        assert int(slow["m"]) - int(fast["m"]) == 1439
        assert int(fast["m"]) % 1440 == 1
    for r in log:
        assert float(r["cash"]) >= -1e-5
        assert float(r["fee"]) == pytest.approx(
            (abs(float(r["BTC"])) + abs(float(r["ETH"])))
            * (0.003 if r["kind"] == "news" else 0.001)
        )


def test_summary_and_stress():
    s = json.loads((OUT / "04-summary.json").read_text())
    daily = table("04-daily")
    assert len(daily) == 1582 and all(r["A"] == r["E"] for r in daily)
    for k, v in s.items():
        assert float(daily[-1][k]) == pytest.approx(v["final"], abs=0.01)
        assert np.prod(1 + np.array(v["annual"])) * 200000 == pytest.approx(
            v["final"], abs=0.01
        )
        assert (v["final"] / 200000) ** (365.25 / 1581) - 1 == pytest.approx(
            v["cagr"], abs=1e-7
        )
    assert len({(r["mode"], r["group"]) for r in table("05-stress")}) == 120
    for r in table("06-audit"):
        assert float(r["ledger"]) == pytest.approx(s[r["group"]]["final"], abs=0.01)
    assert len(table("06-fast")) == 30
    assert all(
        r["low"] == r["high"] == ""
        for r in table("05-cluster-ci")
        if r["bucket"] == "high"
    )
    assert len(table("05-matches")) == 10
