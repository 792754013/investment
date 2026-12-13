"""Offline checks for the fixed historical comparison and paired diagnostics."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "docs/research/news/timing-stability"


def table(name):
    return pd.read_csv(OUT / (name + ".csv"))


def test_panel_reconciliation():
    runs = table("02-runs").set_index("id")
    panels = table("03-panels")
    assert len(panels) == 369 and len(runs) == 1092
    for col in ["cagr", "dd", "final"]:
        a, b, c, d = [panels[k].map(runs[col]) for k in "ABCD"]
        for key, expected in [
            ("BA", b - a),
            ("DB", d - b),
            ("CA", c - a),
            ("DC", d - c),
            ("interaction", d - b - c + a),
        ]:
            np.testing.assert_allclose(panels[key + "_" + col], expected, atol=1e-8)
    assert len(panels.query("group=='omit'")) == 20
    assert len(panels.query("group=='parameter'")) == 8
    assert panels.query("group=='early'").D.isna().all()
    main = panels.query("group=='clock'")
    assert main.groupby("delay").h.nunique().to_dict() == {
        1: 24,
        30: 24,
        60: 24,
        180: 24,
        720: 24,
    }
    assert (main[main.delay == 1][["BA_cagr", "DB_cagr"]] > 0).all().all()


def test_primary_paths():
    nav = table("04-daily")
    assert pd.to_datetime(nav.utc).equals(
        pd.Series(pd.date_range("2022-01-01", periods=1582, tz="UTC"))
    )
    paths = nav[list("ABCD")].values
    np.testing.assert_allclose(paths[0], 200000)
    np.testing.assert_allclose(
        paths[-1], [371882.82, 411408.90, 395282.56, 430340.61], rtol=0, atol=0.01
    )
    t = table("05-periods").query("h==0")
    calendar = t.query("kind=='calendar' and period=='main'")
    np.testing.assert_allclose(
        (1 + calendar[list("ABCD")]).prod(), paths[-1] / paths[0]
    )
    assert t.query("kind=='rolling'").groupby("period").size().to_dict() == {
        "early": 9,
        "main": 14,
    }
    stats = table("06-inference")
    for n in (7, 30, 90):
        block = stats[stats.block == n]
        assert block.maxT.count() == 240 and block.holm.count() == 2
        assert (block.maxT.dropna() >= block.p.iloc[:240] - 1e-12).all()
        primary = block.iloc[:2]
        np.testing.assert_allclose(
            primary.annual_log, np.diff(np.log(paths[-1, [0, 1, 3]])) * 365.25 / 1581
        )
        assert (primary.lo < 0).all() and (primary.hi > 0).all()
        assert (primary.holm > 0.05).all()
