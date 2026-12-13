"""Reconcile frozen cross-asset experiments without accessing market archives."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "docs/research/news/transfer"


def table(n):
    return pd.read_csv(next(OUT.glob(f"{n:02d}-*.csv")))


def primary_rows():
    return table(8).query("tag in ['single', 'whole', 'core', 'scale']")


def test_experiment_scope():
    members = table(1)
    assert members.groupby("year").asset.nunique().to_dict() == dict.fromkeys(
        range(2022, 2027), 12
    )
    assert members.days.min() >= 300
    assert members.asset[:12].tolist() == [
        "BNB",
        "SOL",
        "XRP",
        "DOT",
        "SAND",
        "LUNA",
        "AVAX",
        "DOGE",
        "ADA",
        "FTM",
        "TRX",
        "MATIC",
    ]
    r = primary_rows()
    assert len(r) == 294
    assert r.groupby(["tag", "label"])["mode"].nunique().eq(6).all()
    assert set(r["mode"]) == {"H", "B", "C", "D", "N2", "N3"}
    assert r.groupby("tag").label.nunique().to_dict() == {
        "single": 14,
        "whole": 14,
        "core": 16,
        "scale": 5,
    }
    assert table(8).groupby("tag").size().to_dict() == {
        "single": 84,
        "whole": 84,
        "core": 96,
        "scale": 30,
        "cost": 180,
        "param": 720,
        "omit": 56,
        "clock": 2070,
        "venue": 232,
    }
    assert table(9).groupby("cap").size().to_dict() == {0.01: 105, 0.10: 105}
    assert table(16).groupby("tag").size().eq(30).all()
    assert table(15).query("type=='clock'").groupby("label").h.nunique().eq(24).all()


def test_transfer_known_times():
    local = table(3)
    events = table(4)
    assert len(local) == 25 and local.id.is_unique
    assert (
        (
            pd.to_datetime(local.signal, format="mixed", utc=True)
            - pd.to_datetime(local.time, format="mixed", utc=True)
        )
        .eq(pd.Timedelta(minutes=30))
        .all()
    )
    assert events.query("kind=='system'").groupby("asset").id.nunique().eq(22).all()
    stamp = pd.to_datetime(events.signal, format="mixed", utc=True)
    assert (
        (stamp - pd.Timestamp("2022-01-01", tz="UTC")).dt.total_seconds() // 60 + 1
        == events.start
    ).all()
    assert (events.stop - events.start >= 23 * 60).all()
    assert (events.stop <= 1581 * 1440).all()
    assert (
        pd.to_datetime(table(5).end, utc=True) < pd.Timestamp("2026-05-01", tz="UTC")
    ).all()


def test_nav_and_news():
    r = primary_rows()
    nav = table(14).set_index("utc")
    assert len(nav) == 1582
    for row in r.itertuples():
        key = f"{row.tag}_{row.label}_{row.mode}"
        if key not in nav:
            continue
        p = nav[key]
        assert p.iloc[0] == 200000 and (p > 0).all()
        np.testing.assert_allclose(p.iloc[-1], row.final, atol=0.00001)
        np.testing.assert_allclose(
            (p.iloc[-1] / 200000) ** (365.25 / 1581) - 1, row.cagr, atol=1e-9
        )
        np.testing.assert_allclose(
            p.pct_change().mean() / p.pct_change().std() * np.sqrt(365),
            row.sharpe,
            atol=1e-8,
        )
        assert (p / p.cummax() - 1).min() >= row.dd - 1e-9
    t = (
        r[r.tag == "single"]
        .pivot(index="label", columns="mode", values="final")
        .drop(["BTC", "ETH"])
    )
    assert (t.D > t.C).sum() == 12 and (t.C > t.B).sum() == 6
    ref = pd.read_csv(OUT.parent / "timing-stability/04-daily.csv")
    np.testing.assert_allclose(
        nav[["core_G0_B", "core_G0_C", "core_G0_D"]], ref[["A", "B", "D"]], rtol=1e-9
    )
    annual = table(11)
    np.testing.assert_allclose(
        (annual["return"] + 1).groupby(annual.id).prod() * 200000, r.final
    )
    assert (
        table(12).groupby(["tag", "label", "mode", "ref", "base"]).size().eq(14).all()
    )


def test_transfer_inference():
    stats = table(10)
    assert len(stats) == 23 and not stats["pass"].any()
    order = stats.p.argsort()
    np.testing.assert_allclose(
        stats.holm.to_numpy()[order],
        np.minimum(
            1, np.maximum.accumulate(stats.p.to_numpy()[order] * np.arange(23, 0, -1))
        ),
    )
    nav = table(14)
    for v in stats.itertuples():
        if v.test.startswith("avg"):
            continue
        val = (
            np.log(nav[v.test + "_D"].iloc[-1] / nav.core_G0_D.iloc[-1]) * 365.25 / 1581
        )
        np.testing.assert_allclose(val, v.log_per_year, atol=1e-9)


def test_view():
    text = (OUT / "compare.html").read_text()
    data = json.JSONDecoder().raw_decode(text.split("const data=", 1)[1])[0]
    assert len(data) == 294
    for row, r in zip(data, primary_rows().itertuples(), strict=True):
        assert row[0:2] == [r.tag, r.label] and row[3] == r.mode
        assert len(row[-1]) == 1582 and abs(row[-1][-1] * 10000 - r.final) < 0.1
