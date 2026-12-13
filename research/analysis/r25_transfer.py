"""Frozen event-driven comparison. No access to live or sealed markets."""

import ctypes
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from lab import trials
from r25_events import OUT, PRIMARY
from r25_prepare import END, ROOT, stamp

CAP = 200000.0


def day(s):
    return int(stamp(s + " 00:00+00:00"))


PERIODS = {
    "full": (0, END),
    "cross": (day("2024-01-01"), day("2026-04-30")),
    "crossL": (day("2024-01-01"), day("2025-09-29")),
}
PARAM = {
    "base": {},
    "short": {"scale": 0.8},
    "long": {"scale": 1.2},
    "vol32": {"target": 0.32},
    "vol48": {"target": 0.48},
    "look48": {"look": 48},
    "look72": {"look": 72},
    "band4": {"width": 0.8},
    "band6": {"width": 1.2},
}
MEM = pd.read_csv(OUT / "01-members.csv")
ROT = {day(f"{y}-01-01"): PRIMARY[:2] + list(g.asset) for y, g in MEM.groupby("year")}
NEWS = pd.read_csv(OUT / "04-windows.csv")
ASSETS = list(dict.fromkeys(a for aa in ROT.values() for a in aa))


@lru_cache
def kernel():
    dll = ROOT / "replay.so"
    subprocess.run(
        [
            "cc",
            "-O3",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("r25_cash.c")),
            "-o",
            str(dll),
        ],
        check=True,
    )
    f = ctypes.CDLL(str(dll)).replay
    f.argtypes = [ctypes.c_int] * 2 + [
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ] * 7
    f.restype = None
    return f


@lru_cache(maxsize=36)
def quotes(v, a):
    with np.load(ROOT / f"{v}{a}.npz") as z:
        t, o, c, u = [z[k] for k in ("t", "op", "cl", "vol")]
    ok = u > 0
    return t[ok], o[ok], c[ok], u[ok]


@lru_cache(maxsize=1200)
def raw(v, a, h, scale=1, look=60, target=0.4):
    t, _, cl, _ = quotes(v, a)
    ticks = np.arange(t[0] // 1440 * 1440 + h * 60, t[-1] + 2, 1440)
    ticks = ticks[ticks > t[0]]
    j = t.searchsorted(ticks) - 1
    # No synthetic daily returns across suspensions.
    ok = t[j] >= ticks - 1440
    ticks = ticks[ok]
    c = pd.Series(cl[j[ok]])
    ma = [round(i * scale) for i in [20, 50, 100, 200]]
    mom = [round(i * scale) for i in [20, 60, 120, 250]]
    s = sum((c > c.rolling(n).mean()).astype(float) for n in ma) + sum(
        (c > c.shift(n)).astype(float) for n in mom
    )
    vol = np.log1p(c.pct_change(fill_method=None)).rolling(look).std() * np.sqrt(365)
    w = (s / 8 * target / vol).clip(0, 1).fillna(0).to_numpy().copy()
    w[: max(mom)] = 0
    return ticks, w


@lru_cache(maxsize=3000)
def target_path(v, a, h, budget, band, setting):
    kw = PARAM[setting].copy()
    threshold = band * kw.pop("width", 1)
    ts, w = raw(v, a, h, **kw)
    w = w * budget
    last = 0.0
    for i, y in enumerate(w):
        if abs(y - last) >= threshold or y == 0:
            last = y
        w[i] = last
    return ts, w


@lru_cache
def windows(a, mode):
    f = NEWS[NEWS.asset == a]
    if mode == "D":
        f = f[f.kind == "system"]
    if mode == "N2":
        f = f[f.kind == "local"]
    spans = []
    for x in f.sort_values("start").itertuples():
        if spans and x.start <= spans[-1][1]:
            spans[-1][1] = max(x.stop, spans[-1][1])
        else:
            spans.append([x.start, x.stop])
    return spans


@lru_cache(maxsize=128)
def marks(v, a, start, end):
    t, op, cl, _ = quotes(v, a)
    grid = np.arange(start, end + 1, 60)
    x = t.searchsorted(grid)
    p = cl[np.maximum(x - 1, 0)]
    p[x == 0] = op[0]
    if x[0] < len(t) and t[x[0]] == start:
        p[0] = op[x[0]]
    return p


@lru_cache(maxsize=9000)
def leg(v, a, h, budget, band, setting, fast, start, end):
    times, wt = target_path(v, a, h, budget, band, setting)
    times = times + (1 if fast else 1440)
    valid = np.flatnonzero(
        (times > start) & (times < end) & (np.diff(wt, prepend=0) != 0)
    )
    j = times.searchsorted(start, "right")
    return (wt[j - 1] if j else 0.0), times[valid], wt[valid]


def schedule(group, mode, v, h, setting, band, budget, start, end, dynamic):
    fast = mode != "B"
    book = {}
    initial = []
    members = ROT[0] if dynamic else group
    for i, a in enumerate(group):
        initial.append([budget, 1.0, float(a in members)])
        if mode != "H":
            init, t, w = leg(v, a, h, budget, band, setting, fast, start, end)
            initial[-1][0] = init
            for k, y in zip(t, w, strict=True):
                book.setdefault(k, []).append((0, i, y))
        if mode in ["D", "N2", "N3"]:
            for s, e in windows(a, mode):
                if start <= s < end:
                    book.setdefault(s, []).append((1, i, 0.5))
                    if e < end:
                        book.setdefault(e, []).append((1, i, 1.0))
                elif s < start < e:
                    initial[-1][1] = 0.5
                    if e < end:
                        book.setdefault(e, []).append((1, i, 1.0))
    if dynamic:
        for date, m in ROT.items():
            if date > start:
                book.setdefault(date + 1, []).extend(
                    (2, i, float(a in m)) for i, a in enumerate(group)
                )
    # Track inactive names in the virtual schedule but never let them trigger trades.
    state = np.array(initial).T.copy()
    init = state.prod(axis=0)
    ticks = []
    news = []
    changes = []
    for key in sorted(book):
        active = False
        event = False
        for field, i, y in book[key]:
            if field == 2 or state[2, i]:
                active = True
                event |= field == 1
            state[field, i] = y
        if active:
            ticks.append(key)
            news.append(event)
            changes.append(state.prod(axis=0))
    return (
        init,
        np.array(ticks, dtype=int),
        np.array(news, dtype=bool),
        np.array(changes).reshape(-1, len(group)),
    )


def prices(ticks, slow, v, a):
    t, op, cl, vol = quotes(v, a)
    j = t.searchsorted(ticks)
    nxt = j.clip(max=len(t) - 1)
    prev = (j - 1).clip(min=0)
    lag = slow & (t[prev] == ticks - 1)
    available = lag | (t[nxt] == ticks)
    return (
        np.where(lag, cl[prev], np.where(available, op[nxt], cl[prev])),
        available,
        vol[np.where(lag, prev, nxt)],
        t[nxt],
    )


def run(
    label,
    group,
    mode,
    *,
    v="BN",
    period="full",
    h=0,
    setting="base",
    cost=1,
    scaled=False,
    half=False,
    dynamic=False,
    tag="core",
):
    start, end = PERIODS[period]
    budget = 0.5 if half else 1 / (14 if dynamic else len(group))
    band = 0.1 * budget if scaled else 0.05
    init, ticks, news, w = schedule(
        group, mode, v, h, setting, band, budget, start, end, dynamic
    )
    grid = np.arange(start, end + 1, 60)
    mark = np.column_stack([marks(v, a, start, end) for a in group])
    k = len(group)
    slow = (~news) & (mode == "B") & (ticks % 1440 == h * 60)
    q = [prices(ticks, slow, v, a) for a in group]
    retry = []
    delayed = 0
    for j, (_, can, _, ts) in enumerate(q):
        blocked = (
            (~can)
            & (ts > ticks)
            & (ts < end)
            & (
                (w[:, j] > 0)
                | (np.maximum.accumulate(np.r_[init[j], w[:, j]])[:-1] > 0)
            )
        )
        delayed += int(blocked.sum())
        retry.extend(ts[blocked])
    if retry:
        # A suspended leg keeps its quantity until the next live quote. Newer instructions supersede old ones.
        ext = np.union1d(ticks, retry)
        j = ticks.searchsorted(ext, "right") - 1
        w = w[j]
        news = news[j]
        slow = slow[j] & (ext == ticks[j])
        ticks = ext
        q = [prices(ticks, slow, v, a) for a in group]
    n = len(ticks)
    px, can, volume = [
        np.column_stack([x[i] for x in q]).astype(float) for i in range(3)
    ]
    rates = np.where(news, 0.003, 0.001) * cost
    states = np.zeros((n + 1, k + 1))
    states[0] = np.r_[CAP * (1 - init.sum()), CAP * init / mark[0]]
    details = np.zeros((n, 5))
    assert np.all(w.sum(axis=1) <= 1 + 1e-10) and np.all(w >= 0)
    kernel()(n, k, px, w, rates, can, volume, states, details)
    assert states[:, 0].min() > -1e-5 and np.all(states[:, 1:] >= 0)
    np.testing.assert_allclose(
        states[1:, 0] + (states[1:, 1:] * px).sum(axis=1) + details[:, 0],
        details[:, 4],
        atol=1e-5,
        rtol=0,
    )
    z = states[ticks.searchsorted(grid, "right")]
    nav = z[:, 0] + (z[:, 1:] * mark).sum(axis=1)
    assert nav.min() > 0 and abs(nav[0] - CAP) < 1e-6
    daily = nav[::24]
    r = np.diff(daily) / daily[:-1]
    params = {
        "tag": tag,
        "label": label,
        "assets": " ".join(group),
        "mode": mode,
        "v": v,
        "period": period,
        "h": h,
        "setting": setting,
        "cost": cost,
        "scaled": scaled,
        "budget": budget,
    }
    active = details[:, 1] > 1e-5
    # Count nonzero protected targets at entry, separately from all news trades.
    hits = 0
    if mode in ["D", "N2", "N3"]:
        for j, a in enumerate(group):
            for s, e in windows(a, mode):
                if start <= s < end:
                    i = ticks.searchsorted(s)
                    if (
                        i < n
                        and ticks[i] == s
                        and w[i, j] > 0
                        and can[i, j]
                        and states[i, 1 + j] > states[i + 1, 1 + j] + 1e-12
                    ):
                        hits += 1
    metrics = {
        "final": daily[-1],
        "cagr": (daily[-1] / CAP) ** (365.25 / len(r)) - 1,
        "dd": (nav / np.maximum.accumulate(nav) - 1).min(),
        "sharpe": r.mean() / r.std(ddof=1) * np.sqrt(365),
        "fees": details[:, 0].sum(),
        "trades": int(active.sum()),
        "news_trades": int((active & news).sum()),
        "cuts": hits,
        "delayed": delayed,
        "over1pct": int(details[:, 2].sum()),
        "peak_fraction": details[:, 3].max(initial=0),
    }
    trials.record(
        "r25_transfer",
        variant="replay",
        params=params,
        metrics=metrics,
        sample="in_sample",
    )
    return params | metrics, daily


PAIRS = [PRIMARY[j : j + 2] for j in range(0, 14, 2)] + [
    [a, b] for a in PRIMARY[:2] for b in ["SOL", "BNB"]
]
PORT = (
    {f"G{i}": g for i, g in enumerate(PAIRS)}
    | {f"M{n}": PRIMARY[:n] for n in [4, 6, 10, 14]}
    | {"Dyn": ASSETS}
)


def sweep():
    rows = []
    paths = []

    def panel(label, g, modes=("B", "C", "D"), **kw):
        for mode in modes:
            row, d = run(label, g, mode, dynamic=label == "Dyn", **kw)
            row["id"] = len(rows)
            rows.append(row)
            paths.append(d)

    def save(name):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
        np.savez_compressed(
            ROOT / f"{name}.npz",
            paths=np.array(
                [np.pad(d, (0, 1582 - len(d)), constant_values=np.nan) for d in paths]
            ),
        )
        print(name, len(rows), flush=True)

    allm = ["H", "B", "C", "D", "N2", "N3"]
    for a in PRIMARY:
        for b in (True, False):
            panel(a, [a], allm, half=b, tag="single" if b else "whole")
    for label, g in PORT.items():
        panel(label, g, allm)
        if len(g) > 2:
            panel(label, g, allm, scaled=True, tag="scale")
    save("06-main")
    for a in PRIMARY:
        panel(
            "omit_" + a,
            [b for b in PRIMARY if b != a],
            ["H", "B", "C", "D"],
            tag="omit",
        )
    units = [(a, [a]) for a in PRIMARY] + list(PORT.items())
    for l, g in units:
        for cost in (2, 3):
            panel(l, g, tag="cost", half=len(g) == 1, cost=cost)
        for s in list(PARAM)[1:]:
            panel(l, g, tag="param", half=len(g) == 1, setting=s)
        print("stress", l, len(rows), flush=True)
    for l, g in units:
        if l == "Dyn":
            continue
        for v in ["BN", "OK"]:
            panel(
                l,
                g,
                ["H", "B", "C", "D"],
                tag="venue",
                half=len(g) == 1,
                v=v,
                period="crossL" if "LUNA" in g else "cross",
            )
    save("07-stress")
    for h in range(1, 24):
        for l, g in units:
            panel(l, g, h=h, tag="clock", half=len(g) == 1)
        print("clock", h, len(rows), flush=True)
    save("08-all")


if __name__ == "__main__":
    sweep()
