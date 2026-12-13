"""Audits supplementary to the prespecified comparison. Leave prices unchanged."""

import json

import numpy as np
import pandas as pd
from lab import trials
from r20_news_eval import (
    CAP,
    OUT,
    digest,
    intervals,
    market,
    run,
    signals,
    simulate,
    stats,
    write,
)


def main():
    s = signals()
    report = json.loads((OUT / "P35-summary.json").read_text())
    rows = []
    # Leave each independent alert out. Union of overlapping alerts is recomputed.
    for g in ["B", "C", "G", "H"]:
        key = "C" if g == "H" else g
        for i in sorted({i for h, i, *_ in s if h == key}):
            _, _, st = run(s, g, f"omit-{i}", omit=(i,))
            rows.append(
                {
                    "group": g,
                    "id": i,
                    "final_without": st["final"],
                    "increment_without": round(
                        st["final"] - report["E" if g == "H" else "A"]["final"], 2
                    ),
                    "change": round(report[g]["final"] - st["final"], 2),
                    "mdd_without": st["mdd"],
                }
            )
    write(OUT / "P35-leave-one.csv", rows)
    diag = []
    for key in "CG":
        for label, omit in [
            ("base", ()),
            ("skipFTX", (143,)),
            ("skip2022", tuple(range(1, 228))),
        ]:
            spans = intervals(s, key, omit=omit)
            curve, trades = simulate(spans, True)
            st = stats(curve, trades)
            trials.record(
                "r20_news",
                variant="overlay-" + key + "-" + label,
                params={"spans": digest(spans)},
                metrics=st,
                sample="in_sample",
                note="事后归因，日线分别叠加同事件编号的 AI 与规则",
            )
            diag.append(
                {
                    "group": "E+" + key,
                    "scenario": label,
                    "final": st["final"],
                    "vs_E": round(st["final"] - report["E"]["final"], 2),
                    "cagr": st["cagr"],
                    "mdd": st["mdd"],
                }
            )
    write(OUT / "P35-overlay.csv", diag)
    print(diag)
    # Reconstruct ending equity from signed spot cash flows alone, no strategy logic.
    ts, op, marks, w, _, _ = market()
    logs = pd.read_csv(OUT / "P35-trades.csv")
    verified = {}
    for g in "ABCDEFGH":
        start = w[0] if g in "EFH" else np.array([0.5, 0.5])
        balances = start * CAP / marks[0]
        cash = (1 - sum(start)) * CAP
        for r in logs[logs.group == g].itertuples():
            q = marks[r.m // 60] if r.kind == "B0" else op[np.searchsorted(ts, r.m)]
            trades = np.array([r.BTC, r.ETH])
            balances += trades / q
            cash -= sum(trades) + r.fee
            assert abs(cash - r.cash) < 0.02 and min(balances) > -1e-5
            assert abs(cash + balances @ q - r.nav) < 0.03
        final = cash + balances @ marks[-1]
        assert abs(final - report[g]["final"]) < 0.05
        verified[g] = round(float(final), 3)
    print(verified)
    print(pd.DataFrame(rows).sort_values("change").groupby("group").tail(1))
    print("missing", len(marks) * 60 - 60 - len(ts))


if __name__ == "__main__":
    main()
