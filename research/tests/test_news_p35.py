"""Reconcile published tables without using network, model cache or private market files."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

OUT = Path(__file__).resolve().parents[2] / "docs/research/news/news-audit"


def rows(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_same_step_alignment():
    a = rows("P0-steps")
    assert len({(r["line"], r["step"]) for r in a}) == len(a) == 130
    assert sum(r["path21"] == r["path22"] for r in a) == 104
    sets = [
        {(r["line"], r["step"]) for r in a if r[key] == "直接执行"}
        for key in ("path21", "path22")
    ]
    assert [len(x) for x in sets] == [12, 13]
    assert len(sets[0] & sets[1]) == 6


def test_model_scores():
    scored = rows("P2-answers")
    reference = {
        x["id"]: x["ref"] for x in rows("P1-reference") if x["group"] != "ledger"
    }
    assert len(scored) == len(reference) == 629
    assert all(
        r["ref"] == reference[r["id"]] and len(r["repeats"]) == 3 for r in scored
    )
    summary = json.loads((OUT / "P2-scores.json").read_text())
    for kind, records in [("all", scored), ("hc", [r for r in scored if r["hc"]])]:
        for model in ["pro", "flash"] if kind == "hc" else ["pro"]:
            pos = [r for r in records if r[model] not in ("O", "?")]
            success = sum(r[model] == r["ref"] for r in pos)
            assert summary[kind][model]["precision"] == pytest.approx(
                success / len(pos), abs=1e-5
            )
            assert summary[kind][model]["recall"] == pytest.approx(
                success / sum(r["ref"] != "O" for r in records), abs=1e-5
            )


def test_time_and_signals():
    s = rows("P3-signals")
    assert {r["group"] for r in s} == {"B", "C", "G"}
    for g in "BCG":
        one = [r for r in s if r["group"] == g]
        assert len({r["incident"] for r in one}) == (14 if g == "B" else len(one))
        assert next(r for r in one if r["entity"] == "Bybit")["signal"] >= "2025-02-23"
        crisis = [r for r in rows("P35-crises") if r["group"] == g]
        assert len(crisis) == 15 and sum(r["hit24"] == "True" for r in crisis) == 7
        assert not any(r["early"] == "True" for r in crisis)
    assert len(rows("P3-timeline")) == 112


def test_wealth_costs_and_stress():
    s = json.loads((OUT / "P35-summary.json").read_text())
    d = rows("P35-daily")
    trades = rows("P35-trades")
    assert len(d) == 1582
    for key in "ABCDEFGH":
        values = np.array([float(r[key]) for r in d])
        assert values[0] == 200000
        assert values[-1] == pytest.approx(s[key]["final"], abs=0.01)
        assert (values[-1] / values[0]) ** (365.25 / (len(d) - 1)) - 1 == pytest.approx(
            s[key]["cagr"]
        )
        assert min(values / np.maximum.accumulate(values) - 1) >= s[key]["mdd"] - 1e-8
        t = [r for r in trades if r["group"] == key]
        assert sum(float(r["fee"]) for r in t) == pytest.approx(
            s[key]["cost"], abs=0.02
        )
        assert all(float(r["cash"]) >= -0.001 for r in t)
        assert (
            sum(abs(float(r[k])) > 0.0001 for r in t for k in ["BTC", "ETH"])
            == s[key]["orders"]
        )
    assert all(r["D"] == r["A"] and r["F"] == r["E"] for r in d)
    stress = rows("P35-robustness")
    assert len({(r["scenario"], r["group"]) for r in stress}) == len(stress) == 104
    for r in stress:
        if r["group"] in "DF":
            assert abs(float(r["end_diff"])) < 0.01
    h = next(r for r in rows("P35-leave-one") if r["group"] == "H" and r["id"] == "143")
    assert float(h["change"]) / s["H"]["end_diff"] == pytest.approx(0.9346, abs=0.001)
