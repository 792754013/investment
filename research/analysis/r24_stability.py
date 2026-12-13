"""Paired diagnostics on the completed and fixed r23 paths."""

import numpy as np
import pandas as pd
from lab import trials
from r23_timing import CACHE, OUT, WAITS, write

R = 10000


def paired(x, length):
    rng = np.random.default_rng(2301)
    n, k = x.shape
    q, r = divmod(n, length)
    prefix = np.vstack([np.zeros(k), np.cumsum(np.vstack([x, x[:length]]), axis=0)])
    blocks = prefix[length : n + length] - prefix[:n]
    partial = prefix[r : n + r] - prefix[:n]
    boot = np.empty((R, k))
    for i in range(0, R, 250):
        starts = rng.integers(n, size=(250, q + 1))
        counts = np.zeros((250, n))
        np.add.at(counts, (np.arange(250)[:, None], starts[:, :q]), 1)
        boot[i : i + 250] = (counts @ blocks + partial[starts[:, q]]) * (365.25 / n)
    obs = x.mean(axis=0) * 365.25
    sd = boot.std(axis=0, ddof=1)
    assert np.all(sd > 0)
    null = boot - obs
    p = (1 + (null >= obs).sum(axis=0)) / (R + 1)
    order = p[:2].argsort()
    holm = np.minimum(1, np.maximum.accumulate(p[order] * [2, 1]))[order.argsort()]
    maximum = (null[:, :240] / sd[:240]).max(axis=1)
    adj = (1 + (maximum[:, None] >= obs[:240] / sd[:240]).sum(axis=0)) / (R + 1)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    return [
        {
            "block": length,
            "annual_log": v,
            "lo": lo[j],
            "hi": hi[j],
            "p": p[j],
            "holm": holm[j] if j < 2 else None,
            "maxT": adj[j] if j < 240 else None,
        }
        for j, v in enumerate(obs)
    ]


def slices(paths, start, period):
    dates = pd.date_range(start, periods=paths.shape[-1] - 1)
    log = np.diff(np.log(paths), axis=-1)
    rows = []

    def add(kind, label, mask):
        tot = log[:, :, mask].sum(axis=-1)
        for h, v in enumerate(tot):
            a, b = v[:2]
            rows.append(
                dict(
                    period=period,
                    kind=kind,
                    label=label,
                    h=h,
                    days=int(mask.sum()),
                    BA_log=b - a,
                    DB_log=v[3] - b if len(v) == 4 else None,
                    CA_log=v[2] - a if len(v) == 4 else None,
                    **{k: np.expm1(y) for k, y in zip("ABCD", v)},
                )
            )

    for y in sorted(set(dates.year)):
        add("calendar", str(y), dates.year == y)
        add("omit", str(y), dates.year != y)
    for date in pd.date_range(
        max(dates[0], pd.Timestamp("2019-01-01")), dates[-1], freq="QS"
    ):
        end = date + pd.DateOffset(years=1)
        if end <= dates[-1] + pd.Timedelta(days=1):
            add("rolling", date.strftime("%Y-%m"), (dates >= date) & (dates < end))
    return rows


def main():
    with np.load(CACHE) as z:
        paths = z["main"]
        early = z["early"]
    assert paths.shape == (24, 5, 4, 1582)
    np.testing.assert_allclose(
        pd.read_csv(OUT / "04-daily.csv").values[:, 1:].astype(float), paths[0, 0].T
    )
    write(
        OUT / "05-periods.csv",
        slices(paths[:, 0], "2022-01-01", "main")
        + slices(early, "2018-06-01", "early"),
    )
    a, b, c, d = np.moveaxis(np.diff(np.log(paths), axis=-1), 2, 0)
    family = np.stack([b - a, d - b], axis=2).reshape(240, -1)
    x = np.vstack([family, (c - a)[0, 0], (d - c)[0, 0], (d - b - c + a)[0, 0]]).T
    keys = [(h, t, e) for h in range(24) for t in WAITS[1:] for e in ["BA", "DB"]] + [
        (0, 1, e) for e in ["CA", "DC", "interaction"]
    ]
    results = []
    for length in [30, 7, 90]:
        stats = paired(x, length)
        results.extend(
            dict(h=h, delay=t, effect=e, **row)
            for (h, t, e), row in zip(keys, stats, strict=True)
        )
        print(length, stats[:2], flush=True)
        trials.record(
            "r24_stability",
            variant="paired",
            params={"seed": 2301, "R": R, "block": length, "family": 240},
            metrics={"BA": float(stats[0]["maxT"]), "DB": float(stats[1]["maxT"])},
            sample="in_sample",
        )
    write(OUT / "06-inference.csv", results)


if __name__ == "__main__":
    main()
