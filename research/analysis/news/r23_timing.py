"""Fixed daily trend timing and news overlays, measured before statistical diagnostics."""

import hashlib
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import polars as pl
from lab import lake, trials
from lab.paths import data_root
from r19_audit import write
from r19_signals import intervals
from r22_high_news import CAP, ROWS, START, N, scheduled, windows
from r22_high_news import OUT as PREV

OUT = PREV.parent / "timing-stability"
DAY = 1440
WAITS = (1440, 1, 30, 60, 180, 720)


def minute(date):
    return int((pd.Timestamp(date, tz="UTC") - START).total_seconds() // 60)


RANGES = {
    "main": (0, N),
    "early": (minute("2018-06-01"), 0),
    "common": (minute("2023-01-01"), minute("2026-04-30")),
}
ASSETS = ("BTCUSDT", "ETHUSDT")
NEIGHBORS = {
    "window80": {"scale": 0.8},
    "window120": {"scale": 1.2},
    "vol35": {"tv": 0.35},
    "vol45": {"tv": 0.45},
    "look48": {"look": 48},
    "look72": {"look": 72},
    "band04": {"band": 0.04},
    "band06": {"band": 0.06},
}


@lru_cache
def tape(venue):
    datasets = (
        ["timing_early_1m", "news_spot_1m"] if venue == "BN" else ["timing_okx_1m"]
    )
    data = pl.concat(
        [lake.scan(k).select("ts", "inst_id", "open", "close") for k in datasets]
    ).collect()
    data = data.sort(["inst_id", "ts"])
    series = []
    for a in ASSETS:
        x = data.filter(pl.col("inst_id") == a)
        t = ((x["ts"] - START).dt.total_minutes()).to_numpy()
        assert np.all(np.diff(t) > 0) and t[-1] < N
        series.append((t, x["open"].to_numpy(), x["close"].to_numpy()))
    t, ix, iy = np.intersect1d(
        series[0][0], series[1][0], return_indices=True, assume_unique=True
    )
    op = np.column_stack([series[0][1][ix], series[1][1][iy]])
    cl = np.column_stack([series[0][2][ix], series[1][2][iy]])
    assert (
        np.isfinite(op).all()
        and np.isfinite(cl).all()
        and op.min() > 0
        and cl.min() > 0
    )
    return t, op, cl


@lru_cache
def daily(venue, h, scale=1.0, look=60, tv=0.40, band=0.05):
    t, _, cl = tape(venue)
    boundary = np.arange((t[0] // DAY) * DAY + 60 * h, t[-1] + 2, DAY)
    boundary = boundary[boundary > t[0]]
    idx = np.searchsorted(t, boundary) - 1
    c = pd.DataFrame(cl[idx])
    windows_ma = [round(n * scale) for n in (20, 50, 100, 200)]
    windows_mom = [round(n * scale) for n in (20, 60, 120, 250)]
    signals = sum((c > c.rolling(n).mean()).astype(float) for n in windows_ma) + sum(
        (c > c.shift(n)).astype(float) for n in windows_mom
    )
    vol = np.log1p(c.pct_change(fill_method=None)).rolling(look).std() * np.sqrt(365.0)
    tgt = 0.5 * (signals / 8 * tv / vol).clip(0, 1).fillna(0).to_numpy()
    tgt[: max(windows_mom)] = 0
    pos = np.zeros_like(tgt)
    for j, y in enumerate(tgt):
        prev = pos[j - 1]
        pos[j] = np.where((abs(y - prev) >= band) | (y == 0), y, prev)
    return boundary, pos, boundary - t[idx] - 1


@lru_cache
def prices(venue, period):
    start, end = RANGES[period]
    grid = np.arange(start, end + 1, 60)
    t, op, cl = tape(venue)
    assert t[0] < start and t[-1] >= end - 1
    p = cl[np.searchsorted(t, grid) - 1]
    p[0] = op[np.searchsorted(t, start)]
    return grid, p


@lru_cache
def schedule(venue, period, h, delay, setting, asset):
    t, op, cl = tape(venue)
    start, end = RANGES[period]
    boundary, w, stale = daily(venue, h, **NEIGHBORS.get(setting, {}))
    mature = np.searchsorted(boundary, start - delay, side="right") - 1
    assert mature >= 250
    if asset != "both":
        w = w.copy()
        w[:, 1 if asset == "BTC" else 0] = 0
    ds = np.flatnonzero(np.any(np.diff(w, axis=0) != 0, axis=1)) + 1
    ds = ds[(ds > mature) & (boundary[ds] + delay < end)]
    times = boundary[ds] + delay
    ix = np.searchsorted(t, times)
    if delay == DAY:
        quotes = cl[ix - 1]
        # In case a day-end minute is missing, wait for the next valid open.
        missing = t[ix - 1] != times - 1
        quotes[missing] = op[ix[missing]]
        times = np.where(missing, t[ix], times)
    else:
        quotes = op[ix]
        times = t[ix]
    sched = {
        int(k): (tuple(w[d]), tuple(q))
        for k, d, q in zip(times, ds, quotes, strict=True)
        if k < end
    }
    assert len(sched) == len(ds)
    return tuple(w[mature]), sched, int(max(stale[ds], default=0))


@lru_cache
def overlay(venue, period, mode, drop, asset):
    start, end = RANGES[period]
    t, op, _ = tape(venue)
    events = {}
    if mode == "none":
        return events
    ranges = (
        intervals([r for r in scheduled("C") if r[2].year != 2022], "C")
        if mode == "no2022"
        else windows("C", mode, drop)
    )
    for b, s, e, ids in ranges:
        if asset != "both" and b != int(asset == "ETH"):
            continue
        if not start <= s < end:
            continue
        for k, new in ((s, 0.5), (e, 1.0)):
            if k >= end:
                continue
            j = np.searchsorted(t, k)
            ts = int(t[j])
            events.setdefault(ts, ({}, tuple(op[j]), []))
            events[ts][0][b] = new
            events[ts][2].extend(ids)
    return events


def run(
    period="main",
    venue="BN",
    h=0,
    delay=1,
    mode="none",
    setting="fixed",
    asset="both",
    drop=(),
    cost="base",
):
    start, _end = RANGES[period]
    init, plan, stale = schedule(venue, period, h, delay, setting, asset)
    events = overlay(venue, period, mode, drop, asset)
    grid, p = prices(venue, period)
    fee, tf = {
        "base": (0.003, 0.001),
        "double": (0.006, 0.002),
        "equal": (0.003, 0.003),
    }[cost]
    wt0, wt1 = init
    cash = CAP * (1 - wt0 - wt1)
    a, b = CAP * np.array(init) / p[0]
    held = [1.0, 1.0]
    ledger = [(cash, a, b)]
    ticks = [start - 1]
    fees = 0.0
    alerts = traded = 0
    for k in sorted(plan.keys() | events.keys()):
        if k in plan:
            (wt0, wt1), (x, y) = plan[k]
        is_news = k in events
        if is_news:
            update, (x, y), _ = events[k]
            for leg, value in update.items():
                held[leg] = value
        rate = fee if is_news else tf
        u, v = wt0 * held[0], wt1 * held[1]
        before = cash + a * x + b * y
        nav = before
        for _ in range(7):
            nav = before - rate * (abs(nav * u - a * x) + abs(nav * v - b * y))
        delta0, delta1 = nav * u - a * x, nav * v - b * y
        expense = (abs(delta0) + abs(delta1)) * rate
        fees += expense
        cash -= delta0 + delta1 + expense
        a, b = nav * u / x, nav * v / y
        assert cash >= -1e-5 and abs(cash + a * x + b * y + expense - before) < 1e-5
        if abs(delta0) + abs(delta1) > 1e-6:
            traded += 1
            alerts += int(is_news)
        ledger.append((cash, a, b))
        ticks.append(k)
    states = np.array(ledger)[np.searchsorted(ticks, grid, side="right") - 1]
    equity = states[:, 0] + states[:, 1] * p[:, 0] + states[:, 2] * p[:, 1]
    assert abs(equity[0] - CAP) < 1e-5 and min(equity) > 0
    d = equity[::24]
    ret = np.diff(d) / d[:-1]
    metrics = {
        "final": float(d[-1]),
        "cagr": float((d[-1] / CAP) ** (365.25 / len(ret)) - 1),
        "dd": float(min(equity / np.maximum.accumulate(equity) - 1)),
        "sharpe": float(ret.mean() / ret.std(ddof=1) * np.sqrt(365)),
        "fees": float(fees),
        "trades": traded,
        "news_trades": alerts,
        "stale_minutes": stale,
    }
    params = {
        "period": period,
        "venue": venue,
        "hour": h,
        "delay": delay,
        "mode": mode,
        "setting": setting,
        "asset": asset,
        "omit": "|".join(drop),
        "cost": cost,
    }
    trials.record(
        "r23_timing",
        variant="replay",
        params=params,
        metrics=metrics,
        sample="in_sample",
        note="固定时钟与规则，未解封",
    )
    return {**params, **metrics}, d


def audit_data():
    records = []
    for venue, period in [
        ("BN", "main"),
        ("BN", "early"),
        ("BN", "common"),
        ("OKX", "common"),
    ]:
        t, _, _ = tape(venue)
        start, end = RANGES[period]
        good = t[(t >= start) & (t < end)]
        records.append(
            {
                "venue": venue,
                "period": period,
                "minutes": len(good),
                "missing": end - start - len(good),
                "max_gap": int(max(np.diff(good)) - 1),
            }
        )
    write(OUT / "01-data.csv", records)
    print(records, flush=True)


def anchors():
    ref = json.loads((PREV / "04-summary.json").read_text())
    for label, wait, mode in [
        ("A", 1440, "none"),
        ("B", 1, "none"),
        ("C", 1440, "base"),
        ("D", 1, "base"),
    ]:
        x, _ = run(delay=wait, mode=mode)
        fixed = ref[label]["final"] if label != "D" else 430340.61
        print(label, round(x["final"], 3), fixed, x["stale_minutes"], flush=True)
        assert abs(x["final"] - fixed) < 0.05


CACHE = data_root() / "research/r23/paths.npz"


def sweep():
    audit_data()
    anchors()
    runs = []
    panels = []

    @lru_cache
    def get(period, venue, h, d, m, setting, asset, drop, cost):
        row, path = run(period, venue, h, d, m, setting, asset, drop, cost)
        row["id"] = len(runs)
        runs.append(row)
        return row, path

    def panel(
        group,
        name,
        h=0,
        d=1,
        period="main",
        venue="BN",
        mode="base",
        setting="fixed",
        asset="both",
        drop=(),
        cost="base",
    ):
        items = [
            get(
                period,
                venue,
                h,
                wait,
                m,
                setting,
                asset,
                drop if m != "none" else (),
                cost,
            )
            for m in (["none"] if period == "early" else ["none", mode])
            for wait in [1440, d]
        ]
        result = {
            "group": group,
            "name": name,
            "h": h,
            "delay": d,
            "A": None,
            "B": None,
            "C": None,
            "D": None,
        }
        for key, (r, _) in zip("ABCD", items):
            result[key] = r["id"]
        for metric in ("final", "cagr", "dd"):
            vals = [r[metric] for r, _ in items]
            for k, v in zip(
                ["BA", "DB", "CA", "DC", "interaction"],
                np.array(
                    [
                        [-1, 1, 0, 0],
                        [0, -1, 0, 1],
                        [-1, 0, 1, 0],
                        [0, 0, -1, 1],
                        [1, -1, -1, 1],
                    ]
                )
                @ np.pad(vals, (0, 4 - len(vals))),
            ):
                result[k + "_" + metric] = v if len(items) == 4 or k == "BA" else None
        panels.append(result)
        return np.array([y for _, y in items])

    main = []
    early = []
    for h in range(24):
        main.append([panel("clock", "main", h, d) for d in WAITS[1:]])
        early.append(panel("early", "BN", h, period="early"))
        for v in ("BN", "OKX"):
            panel("common", v, h, period="common", venue=v)
        for a in ("BTC", "ETH"):
            panel("coin", a, h, asset=a)
        for c in ("double", "equal"):
            panel("cost", c, h, cost=c)
        panel("stress", "no2022", h, mode="no2022")
        panel("stress", "noFTX", h, drop=("FTX",))
        print(h, len(runs), flush=True)
    for s in NEIGHBORS:
        panel("parameter", s, setting=s)
    for m in ("noHack", "warm", "lag1", "lag3", "fixed72"):
        panel("stress", m, mode=m)
    for key in sorted({ROWS[i]["cluster"] for _, i, *_ in scheduled("C")}):
        panel("omit", key, drop=(key,))
    write(OUT / "02-runs.csv", runs)
    write(OUT / "03-panels.csv", panels)
    CACHE.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(CACHE, main=main, early=early)
    pd.DataFrame(
        np.array(main)[0, 0].T,
        index=pd.date_range(START, periods=len(main[0][0][0])),
        columns=list("ABCD"),
    ).to_csv(OUT / "04-daily.csv", index_label="utc")
    trials.record(
        "r23_timing",
        variant="sweep",
        params={"sha256": hashlib.sha256(CACHE.read_bytes()).hexdigest()},
        metrics={"runs": len(runs), "panels": len(panels)},
        sample="in_sample",
    )


if __name__ == "__main__":
    sweep()
