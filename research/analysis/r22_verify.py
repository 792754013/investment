"""Rebuild B0 from prior closes, audit prices and run secondary timing diagnostics."""

import json

import numpy as np
import pandas as pd
import polars as pl
from lab import lake, trials
from r22_high_news import (
    CAP,
    DATES,
    OUT,
    Book,
    digest,
    market,
    next_open,
    tweaks,
    windows,
    write,
)


def timings():
    # Independent rolling calculation, no r09 indicators or lead-shifted close.
    c = (
        lake.scan("bn_spot_1d")
        .filter(pl.col("inst_id").is_in(["BTCUSDT", "ETHUSDT"]))
        .select("ts", "inst_id", "close")
        .collect()
        .to_pandas()
        .pivot(index="ts", columns="inst_id", values="close")
        .sort_index()
    )
    score = sum((c > c.rolling(n).mean()).astype(int) for n in (20, 50, 100, 200))
    score += sum((c > c.shift(n)).astype(int) for n in (20, 60, 120, 250))
    target = 0.5 * (
        score / 8 * 0.40 / (np.log(c).diff().rolling(60).std() * np.sqrt(365))
    ).clip(0, 1)
    v = np.zeros(2)
    w = []
    for date, y in target.iloc[250:].iterrows():
        for j, u in enumerate(y):
            if u == 0 or abs(u - v[j]) >= 0.05:
                v[j] = u
        w.append((date + pd.Timedelta(days=2), *v))
    pos = (
        pd.DataFrame(w, columns=["date", "BTC", "ETH"])
        .set_index("date")
        .reindex(DATES)
        .to_numpy()
    )
    assert np.allclose(pos, market()[3], rtol=0, atol=1e-10)
    history = pd.read_csv(OUT / "04-trades.csv", keep_default_na=False)
    summary = json.loads((OUT / "04-summary.json").read_text())
    check = []
    marks = market()[2]
    for g, b in summary.items():
        cash = CAP * (1 - pos[0].sum())
        units = CAP * pos[0] / marks[0]
        count = 0
        for r in history[history.group == g].itertuples():
            cost = r.fee
            price = (
                next_open(r.m)[1] if r.kind == "news" or g == "B" else marks[r.m // 60]
            )
            delta = np.array([r.BTC, r.ETH])
            assert (
                abs(abs(delta).sum() * (0.003 if r.kind == "news" else 0.001) - cost)
                < 0.00001
            )
            cash -= delta.sum() + cost
            units += delta / price
            assert min(units) >= -1e-8 and cash >= -1e-5
            nav = cash + units @ price
            assert abs(nav - r.nav) < 0.001
            if g in "AB":
                d = tweaks(g == "B")[r.m]
                assert r.m == (d - 1) * 1440 + (1 if g == "B" else 1440)
                assert np.allclose(units * price / nav, pos[d], atol=1e-9)
                count += 1
        actual = cash + units @ marks[-1]
        assert abs(actual - b["final"]) < 0.01
        check.append(
            {
                "group": g,
                "ledger": actual,
                "reported": b["final"],
                "checked_targets": count,
            }
        )
    write(OUT / "06-audit.csv", check)
    print(check)


def sensitivity():
    report = []
    for wait in [1, 30, 60, 180, 720]:
        for name, g, omit in [
            ("fast", "B", ()),
            ("fast_old", "C", ()),
            ("fast_old_noFTX", "C", ("FTX",)),
            ("fast_high", "D", ()),
            ("fast_facts", "F", ()),
            ("fast_facts_noFTX", "F", ("FTX",)),
        ]:
            spans = windows(g, drop=omit)
            b = Book(g, spans, fast_delay=wait)
            if name == "fast":
                base = b.summary["final"]
            s = b.summary
            row = {
                "wait_min": wait,
                "mode": name,
                "final": s["final"],
                "increment": s["final"] - base,
                "cagr": s["cagr"],
                "mdd": s["mdd"],
                "cost": s["cost"],
            }
            report.append(row)
            trials.record(
                "r22_high",
                sample="in_sample",
                variant="diag-" + name,
                params={"wait": wait, "spans": digest(spans)},
                metrics=row,
                note="事后时钟敏感性，信号组合不改组，仓位按快速日线更新",
            )
    write(OUT / "06-fast.csv", report)


if __name__ == "__main__":
    timings()
    sensitivity()
