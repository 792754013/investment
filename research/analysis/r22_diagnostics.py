"""Paired event counterfactuals and concentration analysis, open data only."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from lab import trials
from r21_exposure import OUT, read, reference, snapshot, write
from r22_high_news import (
    CAP,
    ROWS,
    N,
    clock,
    market,
    minute,
    next_open,
    rebalance,
    scheduled,
    simulate,
    tweaks,
    windows,
)


def local(k, ends):
    # Exact whole-account returns when this pair of alerts acts in isolation.
    states, _ = reference()
    _, _, marks, w, *_ = market()
    original = states[k // 1440]
    q = next_open(k)[1]
    start = original[0] + original[1:] @ q
    active = np.ones(2, bool)
    weight = np.minimum(w[k // 1440] * 0.5, original[1:] * q / start)
    state, delta, fee, _ = rebalance(original, q, weight, 0.003)
    sold = -sum(delta)
    stop = max(ends)
    for j in sorted(set(ends) | {x for x in tweaks(False) if k < x <= stop}):
        leave = np.array(ends) == j
        active[leave] = False
        q = next_open(j)[1] if leave.any() else marks[j // 60]
        state, _, cost, _ = rebalance(
            state,
            q,
            w[j // 1440] * np.where(active, 0.5, 1.0),
            0.003 if leave.any() else 0.001,
        )
        fee += cost
    base = states[stop // 1440]
    baseline = base[0] + base[1:] @ q
    value = state[0] + state[1:] @ q
    return (value - baseline) / start, (
        value - baseline
    ) / sold * 10000 if sold > 1 else None


@lru_cache
def dayinfo(day):
    return snapshot(day * 1440)


def placebo():
    data = read(OUT / "02-days.csv")
    allowed = [
        j for j, r in enumerate(data) if int(r["candidate_count"]) == 0 and j >= 1
    ]
    rng = np.random.default_rng(22)
    regimes = market()[4]

    def ret(k):
        return next_open(k)[1][0] / next_open(k - 1440)[1][0] - 1

    rows = []
    for g in ["D", "E", "F"]:
        spans = windows(g)
        matched = []
        actual = []
        for s in sorted({k for _, k, _, _ in spans}):
            legs = [x for x in spans if x[1] == s]
            assert [x[0] for x in legs] == [0, 1]
            ends = [x[2] for x in legs]
            i = legs[0][3][0]
            pre = minute(clock(ROWS[i]))
            offset = s - pre
            ref = snapshot(pre)

            def candidate(pre2, pre=pre, ref=ref):
                snap = snapshot(pre2)
                return (
                    snap["bucket"] == ref["bucket"]
                    and abs(snap["weight"] - ref["weight"]) <= 0.1
                    and snap["pending"] == ref["pending"]
                    and regimes[pre2 // 1440] == regimes[pre // 1440]
                    and abs(ret(pre2) - ret(pre)) <= 0.03
                )

            options = []
            for d in allowed:
                p = d * 1440 + pre % 1440
                k = p + offset
                stop = k + max(ends) - s
                if (
                    stop >= N
                    or k // 1440 not in allowed
                    or abs(p - pre) < 7 * 1440
                    or not candidate(p)
                ):
                    continue
                if any(b <= stop and e >= k for _, b, e, _ in spans):
                    continue
                v, _ = local(k, [k + end - s for end in ends])
                options.append(v)
            val, unit = local(s, ends)
            if options:
                rand = rng.choice(options, 2000)
                matched.append(rand)
                actual.append(val)
            rows.append(
                {
                    "group": g,
                    "id": i,
                    "n": len(options),
                    "actual": val,
                    "per_10k": unit,
                    "control_median": np.median(options) if options else None,
                    "percentile": np.mean(rand < val) if options else None,
                }
            )
        q = np.mean(np.mean(matched, axis=0) < np.mean(actual)) if matched else None
        rows.append(
            {
                "group": g,
                "id": "pool",
                "n": len(matched),
                "actual": np.mean(actual) if matched else None,
                "per_10k": None,
                "control_median": float(np.median(np.mean(matched, axis=0)))
                if matched
                else None,
                "percentile": q,
            }
        )
        trials.record(
            "r22_high",
            sample="in_sample",
            variant=g + "-matched",
            params={
                "n": 2000,
                "seed": 22,
                "regime": "prior trend, volatility, 24h return, exposure and pending",
            },
            metrics=rows[-1],
            note="匹配局部净差，不把重复抽样当独立事故",
        )
    write(OUT / "05-matches.csv", rows)
    print(rows)


def summary():
    z = pd.read_csv(OUT / "04-event-windows.csv")
    st = json.loads((OUT / "04-summary.json").read_text())
    rng = np.random.default_rng(21)
    scores = []
    for (g, b), data in z[z.major == 1].groupby(["group", "bucket"]):
        cells = data.groupby("cluster").gain72.mean().to_numpy()
        lo = hi = None
        if len(cells) >= 2:
            lo, hi = np.quantile(
                rng.choice(cells, (5000, len(cells))).mean(axis=1), [0.025, 0.975]
            )
        can = data[(data.weight > 0) & data.next_cut.notna()]
        scores.append(
            {
                "group": g,
                "bucket": b,
                "n": len(data),
                "clusters": len(cells),
                "hit24": int(data.hit24.sum()),
                "pending": int(data.pending.sum()),
                "eligible_for_lead": len(can),
                "early": int(can.early.sum()),
                "protected72": cells.mean(),
                "low": lo,
                "high": hi,
                "no_pending_72": data[data.pending == 0].gain72.mean()
                if (data.pending == 0).any()
                else None,
            }
        )
    write(OUT / "05-cluster-ci.csv", scores)
    trials.record(
        "r22_high",
        sample="in_sample",
        variant="cluster",
        params={"seed": 21, "rep": 5000},
        metrics={"strata": len(scores)},
        note="危机簇重采样，只对至少两簇的分层报告",
    )
    leave = []
    for g in "CDEFGH":
        clusters = {ROWS[i]["cluster"] for _, i, *_ in scheduled(g)}
        for cl in sorted(clusters):
            b = simulate(g, "leaveCluster", (cl,))
            leave.append(
                {
                    "group": g,
                    "cluster": cl,
                    "vs_A": b.summary["final"] - st["A"]["final"],
                    "mdd": b.summary["mdd"],
                    "removed_contribution": st[g]["final"] - b.summary["final"],
                }
            )
    write(OUT / "05-drop.csv", leave)
    years = []
    for g in st:
        a = np.array(st["A"]["annual"])
        b = np.array(st[g]["annual"])
        for j in range(5):
            years.append(
                {
                    "group": g,
                    "year": 2022 + j,
                    "ret": b[j],
                    "vs_A": b[j] - a[j],
                    "ex_year": CAP
                    * (np.prod(np.delete(1 + b, j)) - np.prod(np.delete(1 + a, j))),
                }
            )
    write(OUT / "05-years.csv", years)


if __name__ == "__main__":
    placebo()
    summary()
