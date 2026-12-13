"""Unsealed data are never requested. Minute execution, hourly marks, UTC day-end returns."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd
import polars as pl
import r09_trend_families as trend
from lab import lake, trials
from lab.paths import REPO_ROOT
from r19_audit import OUT, digest, write
from r19_events import CASES, MAJOR, at
from r19_signals import END, START, intervals, minute, signals

N = minute(END)
DAYS = N // 1440
YRS = DAYS / 365.25
CAP = 200000.0
TIMES = np.arange(0, N + 1, 60)
DATES = pd.date_range(START, periods=DAYS + 1)
GROUPS = "ABCDEFGH"
BASE = dict(zip(GROUPS, "AAAAEEAE"))
NAMES = ["BTC", "ETH"]


@lru_cache
def market():
    spot = (
        lake.scan("news_spot_1m")
        .select("ts", "inst_id", "open", "close")
        .sort("ts")
        .collect()
    )
    d = (
        lake.scan("bn_spot_1d")
        .filter(pl.col("inst_id").is_in(trend.MAJ))
        .select("ts", "inst_id", "close")
        .collect()
        .to_pandas()
    )
    c = d.pivot(index="ts", columns="inst_id", values="close")[trend.MAJ].sort_index()
    r = c.pct_change(fill_method=None)
    w = trend.size(trend.ens8(c), r, 0.5)
    assert trend.BAND == 0.05 and trend.TV == 0.4
    current = np.zeros(2)
    positions = []
    for target in w.shift(1).fillna(0).to_numpy():
        current = np.where(
            (abs(target - current) >= trend.BAND) | (target == 0), target, current
        )
        positions.append(current.copy())
    targets = (
        pd.DataFrame(positions, index=c.index + pd.Timedelta(days=1))
        .reindex(DATES)
        .to_numpy()
    )
    raw = trend.execute(w, r).reindex(DATES[:-1]).to_numpy()
    assert np.isfinite(targets).all()
    cols = []
    for sym in trend.MAJ:
        f = spot.filter(pl.col("inst_id") == sym)
        t = ((f["ts"] - START).dt.total_minutes()).to_numpy()
        assert len(t) == len(set(t)) and t[0] == 0 and t[-1] == N - 1
        cols.append((t, f["open"].to_numpy(), f["close"].to_numpy()))
    assert np.array_equal(cols[0][0], cols[1][0])
    t = cols[0][0]
    op = np.array([v[1] for v in cols]).T
    cl = np.array([v[2] for v in cols]).T
    assert (op > 0).all() and (cl > 0).all()
    eod = c.loc[DATES[:-1]].to_numpy()
    dif = abs(cl[np.searchsorted(t, np.arange(1440, N + 1, 1440)) - 1] - eod)
    assert dif.max() < 0.011, dif.max()
    # Daily trades at close. Hourly marks use last observed close, never a future tick.
    marks = np.vstack([op[0], cl[np.searchsorted(t, TIMES[1:]) - 1]])
    btc = c["BTCUSDT"]
    regime = (
        (
            (btc > btc.shift(20)).astype(int)
            + 2 * (trend.vol(r)["BTCUSDT"] > 0.40).astype(int)
        )
        .shift()
        .loc[DATES[:-1]]
        .to_numpy()
    )
    return t, op, marks, targets, regime, raw


def next_open(k):
    t, p, *_ = market()
    j = np.searchsorted(t, k)
    if j >= len(t):
        return N, market()[2][-1]
    return int(t[j]), p[j]


def simulate(spans, b0=False, fee=0.003, trend_fee=0.001):
    _, _, p, w, *_ = market()
    events = {}
    for b, s, e, ids in spans:
        for k, action in [(s, 1), (e, 0)]:
            if k < N:
                events.setdefault(next_open(k)[0], []).append((b, action, ids))
    tweaks = (
        set((np.flatnonzero(np.any(np.diff(w, axis=0) != 0, axis=1)) + 1) * 1440)
        if b0
        else set()
    )
    # Day-end price and any next-minute news at the same timestamp are processed in this order.
    schedule = sorted(
        [(int(k), 0) for k in tweaks if k < N] + [(int(k), 1) for k in events]
    )
    weight = w[0] if b0 else np.array([0.5, 0.5])
    units = CAP * weight / p[0]
    cash = CAP * (1 - weight.sum())
    held = np.zeros(2, dtype=bool)
    parked = np.zeros(2)
    curve = np.empty(len(p))
    left = 0
    log = []
    for k, news in schedule:
        idx = (k + 59) // 60
        curve[left:idx] = cash + (p[left:idx] * units).sum(axis=1)
        left = idx
        q = next_open(k)[1] if news else p[k // 60]
        before = cash + units @ q
        prev = units.copy()
        ids = []
        if news:
            for b, entry, batch in events[k]:
                ids += batch
                assert held[b] != bool(entry)
                held[b] = bool(entry)
                if not b0:
                    if entry:
                        parked[b] = units[b] * q[b] * 0.5 * (1 - fee)
                        units[b] *= 0.5
                    else:
                        units[b] += parked[b] / (1 + fee) / q[b]
                        parked[b] = 0
        if b0:
            weight = w[k // 1440] * np.where(held, 0.5, 1.0)
            nav = before
            cost = fee if news else trend_fee
            for _ in range(8):
                nav = before - cost * np.abs(weight * nav - prev * q).sum()
            units = weight * nav / q
        delta = (units - prev) * q
        cost = np.abs(delta) * (fee if news else trend_fee)
        cash -= delta.sum() + cost.sum()
        assert (
            cash >= -1e-5
            and min(units) >= 0
            and abs(before - cost.sum() - cash - units @ q) < 1e-5
        )
        if np.abs(delta).sum() > 0.00001:
            log.append(
                {
                    "m": k,
                    "utc": str(START + pd.Timedelta(minutes=k)),
                    "kind": "news" if news else "B0",
                    "ids": "/".join(map(str, ids)),
                    "BTC": round(delta[0], 4),
                    "ETH": round(delta[1], 4),
                    "fee": round(cost.sum(), 5),
                    "cash": round(cash, 5),
                    "nav": round(cash + units @ q, 4),
                }
            )
    curve[left:] = cash + (p[left:] * units).sum(axis=1)
    assert curve[0] == CAP or abs(curve[0] - CAP) < 0.0001
    return curve, log


def annual(curve):
    indices = (
        [0]
        + [i * 24 for i, d in enumerate(DATES) if i and d.day == 1 and d.month == 1]
        + [len(curve) - 1]
    )
    return curve[indices[1:]] / curve[indices[:-1]] - 1


def stats(curve, log):
    days = curve[::24]
    ret = days[1:] / days[:-1] - 1
    years = annual(curve)
    return {
        "final": round(curve[-1], 2),
        "cagr": float((curve[-1] / CAP) ** (1 / YRS) - 1),
        "mdd": float(min(curve / np.maximum.accumulate(curve) - 1)),
        "sharpe": float(ret.mean() / ret.std(ddof=1) * np.sqrt(365)),
        "worst": float(min(years[:4])),
        "orders": sum(
            int(abs(x["BTC"]) > 0.0001) + int(abs(x["ETH"]) > 0.0001) for x in log
        ),
        "trade_times": len(log),
        "cost": round(sum(x["fee"] for x in log), 2),
        "annual": list(years),
    }


def compare(c, b):
    x, y = annual(c), annual(b)
    diff = x - y
    drop = np.argmax(diff)
    return {
        "end_diff": round(c[-1] - b[-1], 2),
        "cagr_diff": float((c[-1] / CAP) ** (1 / YRS) - (b[-1] / CAP) ** (1 / YRS)),
        "dd_gain": float(
            min(c / np.maximum.accumulate(c) - 1)
            - min(b / np.maximum.accumulate(b) - 1)
        ),
        "drop_year": 2022 + int(drop),
        "ex_best": round(
            CAP * (np.prod(1 + np.delete(x, drop)) - np.prod(1 + np.delete(y, drop))), 2
        ),
        "worst_cost": float(max(0.0, -min(diff))),
        "annual_diff": list(diff),
    }


def placebo(spans, n=2000):
    if not spans:
        return None
    t, p, marks, _, regime, _ = market()
    rng = np.random.default_rng(19)
    # Connected components preserve overlap across legs and relative clock times.
    blocks = []
    for b, s, e, ids in sorted(spans, key=lambda x: x[1]):
        if not blocks or s > blocks[-1][1]:
            blocks.append([s, e, []])
        blocks[-1][1] = max(e, blocks[-1][1])
        blocks[-1][2].append((b, s, e))
    scales = np.ones((n + 1, 2))
    taken = []
    for s, e, legs in sorted(blocks, key=lambda x: x[0] - x[1]):
        length = e - s
        pool = np.flatnonzero(regime == regime[s // 1440]) * 1440 + s % 1440
        pool = pool[pool + length < N]
        starts = rng.choice(pool, n)
        for _ in range(500):
            bad = np.zeros(n, dtype=bool)
            for a, z in taken:
                bad |= (starts <= z) & (starts + length >= a)
            if not bad.any():
                break
            starts[bad] = rng.choice(pool, bad.sum())
        assert not bad.any()
        taken.append((starts, starts + length))
        start = np.r_[starts, s]
        for b, i, j in legs:
            prices = (
                p[np.searchsorted(t, start + i - s), b]
                / p[np.searchsorted(t, start + j - s), b]
            )
            scales[:, b] *= 0.5 + 0.5 * prices * 0.997 / 1.003
    vals = (scales * marks[-1] / marks[0]).sum(axis=1) * CAP / 2
    actual = simulate(spans)[0][-1]
    assert abs(vals[-1] - actual) < 0.01
    return {
        "q": float((vals[:-1] < actual).mean()),
        "median": round(float(np.median(vals[:-1])), 2),
        "n": n,
    }


def run(signal, g, tag, delay=0, fee=0.003, tf=0.001, omit=()):
    spans = intervals(signal, "D" if g == "F" else "C" if g == "H" else g, delay, omit)
    curve, log = simulate(spans, g in "EFH", fee, tf)
    st = stats(curve, log)
    trials.record(
        "r20_news",
        variant=g + "-" + tag,
        sample="in_sample",
        params={
            "delay": delay,
            "fee": fee,
            "trend_fee": tf,
            "omit": omit,
            "spans": digest(spans),
        },
        metrics=st,
        note="现货组合 2022-01 至 2026-04，起始 20 万，小时回撤",
    )
    return curve, log, st


def lead_table(s, curves):
    _t, _p, marks, w, _, _ = market()
    leads = []
    cross = []
    for g, i, ts, assets, fact in s:
        k, price = next_open(minute(ts) + 1)
        d = k // 1440
        for b in range(2):
            if str(b + 1) not in assets:
                continue
            cuts = np.flatnonzero(np.diff(w[:, b]) < 0) + 1
            cuts = cuts[(cuts * 1440 > k) & (cuts * 1440 <= k + 10080)]
            lag = (int(cuts[0]) * 1440 - k) / 60 if len(cuts) else None
            stop = min(N, k + 10080) if lag is None else int(cuts[0]) * 1440
            news_curve = curves[g]

            def ratio(c, stop=stop, k=k):
                return c[stop // 60] / c[k // 60] - 1

            leads.append(
                {
                    "group": g,
                    "id": i,
                    "asset": NAMES[b],
                    "utc": str(START + pd.Timedelta(minutes=k)),
                    "weight": w[d, b],
                    "hours_to_B0_trade": lag,
                    "hours_to_B0_signal": lag - 24 if lag is not None else None,
                    "asset_return_to_cut_or_7d": marks[stop // 60, b] / price[b] - 1,
                    "portfolio_diff_hourly_to_cut_or_7d": CAP
                    * (ratio(news_curve) - ratio(curves["A"])),
                    "overlay_vs_E_to_cut_or_7d": CAP
                    * (ratio(curves["H"]) - ratio(curves["E"]))
                    if g == "C"
                    else None,
                }
            )
    write(OUT / "P35-lead.csv", leads)
    aliases = {
        1: [1, 2],
        18: [18, 21, 32],
        61: [63, 66],
        143: [143, 144],
        179: [180, 182],
        228: [228],
        257: [257, 258],
        449: [469],
    }
    for i, (name, desc, nxt, relief) in MAJOR.items():
        fact = at(i)
        k = minute(fact) + 31
        for g in GROUPS:
            key = {"H": "C", "F": "D"}.get(g, g)
            sig = [
                stamp for h, j, stamp, *_ in s if h == key and j in aliases.get(i, [i])
            ]
            delay = (min(sig) - fact).total_seconds() / 3600 if sig else None
            c = curves[g]
            v = {
                "id": i,
                "event": name,
                "group": g,
                "signal_delay_h": delay,
                "hit24": delay is not None and -168 <= delay <= 24,
                "early": delay is not None and -168 <= delay < 0,
            }
            for hours in (72, 168):
                sel = slice((k + 59) // 60, k // 60 + hours + 1)
                v[f"min{hours}"] = min(0.0, float(np.min(c[sel]) / c[k // 60] - 1))
                v[f"end{hours}"] = float(c[sel][-1] / c[k // 60] - 1)
                v[f"gain{hours}"] = round(
                    CAP
                    * (
                        v[f"end{hours}"]
                        - (curves[BASE[g]][sel][-1] / curves[BASE[g]][k // 60] - 1)
                    ),
                    2,
                )
            cross.append(v)
    write(OUT / "P35-crises.csv", cross)


def main():
    s = signals()
    trials.record(
        "r20_news",
        variant="freeze",
        sample="in_sample",
        params={
            "impl": digest((OUT / "implementation.md").read_text()),
            "code": digest(
                (REPO_ROOT / "research/analysis/r20_news_eval.py").read_text()
            ),
            "b0": digest((REPO_ROOT / "configs/strategies/opp007_b0.toml").read_text()),
        },
        metrics={},
        note="A–F 及 G/H，均在开放历史段，严禁解封",
    )
    allsets = {}
    ledger = []
    report = {}
    scenarios = {
        "base": {},
        "delay1": {"delay": 60},
        "delay3": {"delay": 180},
        "double": {"fee": 0.006, "tf": 0.002},
        "slip2": {"fee": 0.005},
        "equal": {"tf": 0.003},
        "skipCold": {"omit": (1,)},
        "noHack": {"omit": (469,)},
        "noFour": {"omit": (1, 18, 27, 63, 66, 67, 143, 144)},
        "noTerra": {"omit": (18, 27)},
        "noFTX": {"omit": (143, 180, 209, 237, 443)},
        "noCelsius": {"omit": (63, 67, 311)},
        "no2022": {"omit": tuple(i for i in CASES if at(i).year == 2022)},
    }
    for tag, opt in scenarios.items():
        curves = {}
        for g in GROUPS:
            curve, log, st = run(s, g, tag, **opt)
            curves[g] = curve
            diff = compare(curve, curves[BASE[g]])
            if tag == "base":
                spans = intervals(s, {"F": "D", "H": "C"}.get(g, g))
                pb = placebo(spans) if g in "BCDG" else None
                if pb:
                    trials.record(
                        "r20_news",
                        variant="placebo-" + g,
                        sample="in_sample",
                        params={"seed": 19, "n": 2000},
                        metrics=pb,
                        note="同方向波动分层，同步区间",
                    )
                report[g] = {
                    **st,
                    **diff,
                    "placebo": pb,
                    "duration": sum(e - a for b, a, e, _ in spans) / (N * 2),
                    "longest_h": max([(e - a) / 60 for b, a, e, _ in spans], default=0),
                }
                ledger.extend([dict(group=g, **row) for row in log])
                print(
                    g,
                    round(st["final"]),
                    round(st["mdd"], 3),
                    round(st["cagr"], 3),
                    pb,
                    flush=True,
                )
            allsets[(tag, g)] = dict(
                scenario=tag,
                group=g,
                **{k: v for k, v in {**st, **diff}.items() if not isinstance(v, list)},
            )
        if not any(row[0] == "D" for row in s):
            assert np.allclose(curves["D"], curves["A"]) and np.allclose(
                curves["F"], curves["E"]
            )
        if tag == "base":
            lead_table(s, curves)
            pd.DataFrame(curves, index=pd.date_range(START, END, freq="h")).iloc[
                ::24
            ].round(4).to_csv(OUT / "P35-daily.csv", index_label="utc")
            raw = np.r_[CAP, CAP * np.cumprod(1 + market()[-1])]
            ref = {
                "final": float(raw[-1]),
                "mdd": float(min(raw / np.maximum.accumulate(raw) - 1)),
                "cagr": float((raw[-1] / CAP) ** (1 / YRS) - 1),
            }
            trials.record(
                "r20_news",
                variant="r09-reference",
                sample="in_sample",
                params={},
                metrics=ref,
                note="冻结原函数日收盘参考",
            )
            report["r09"] = ref
    write(OUT / "P35-robustness.csv", list(allsets.values()))
    write(OUT / "P35-trades.csv", ledger)
    (OUT / "P35-summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=float)
    )


if __name__ == "__main__":
    main()
