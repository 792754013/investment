"""Secondary capped execution replay. No intrabar liquidity is used to decide orders."""

import numpy as np
import pandas as pd
from lab import trials
from r25_transfer import CAP, END, OUT, PORT, PRIMARY, ROOT, marks, quotes, schedule


def capped(label, group, mode, cap, scaled=False):
    k = len(group)
    dynamic = label == "Dyn"
    share = 0.5 if k == 1 else 1 / (14 if dynamic else k)
    init, ticks, news, w = schedule(
        group,
        mode,
        "BN",
        0,
        "base",
        0.1 * share if scaled else 0.05,
        share,
        0,
        END,
        dynamic,
    )
    data = [quotes("BN", a) for a in group]
    mark = np.column_stack([marks("BN", a, 0, END) for a in group])
    cash = CAP * (1 - init.sum())
    qty = CAP * init / mark[0]
    ledger = [np.r_[cash, qty]]
    times = [0]
    fee = 0.0
    unfilled = trades = 0
    # Submit value targets based on last completed print, then cap execution
    # at participation * actual minute turnover. Cancel on superseding order or after one hour.
    start_idx = np.column_stack([t.searchsorted(ticks) for t, *_ in data])
    for i, s in enumerate(ticks):
        until = min(s + 60, ticks[i + 1] if i + 1 < len(ticks) else END)
        rate = 0.003 if news[i] else 0.001
        pos = start_idx[i]
        last = np.array([data[j][2][max(0, p - 1)] for j, p in enumerate(pos)])
        before = cash + qty @ last
        after = before
        for _ in range(7):
            after = before - rate * np.abs(w[i] * after - qty * last).sum()
        target = w[i] * after / last
        diff = np.flatnonzero(np.abs(qty - target) * last > 1e-5)
        if not len(diff):
            continue
        todo = {}
        for j in diff:
            t, _, cl, vol = data[j]
            lo = pos[j]
            hi = min(len(t), lo + until - s)
            for p in range(lo, hi):
                stamp = t[p]
                if stamp >= until:
                    break
                todo.setdefault(stamp, []).append((j, cl[p], vol[p] * 7 * cap))
                if vol[p] * 7 * cap >= abs(qty[j] - target[j]) * cl[p]:
                    break
        for tm, market in sorted(todo.items()):
            orders = []
            need = 0
            for j, px, limit in market:
                d = (target[j] - qty[j]) * px
                if abs(d) < 1e-6:
                    continue
                if d < 0:
                    amount = min(-d, limit)
                    cash += amount * (1 - rate)
                    fee += amount * rate
                    qty[j] = max(0.0, qty[j] - amount / px)
                    trades += 1
                else:
                    amount = min(d, limit)
                    orders.append((j, px, amount))
                    need += amount * (1 + rate)
            scale = min(1.0, max(0.0, cash) / need) if need else 1.0
            for j, px, amount in orders:
                cash -= scale * amount * (1 + rate)
                fee += scale * amount * rate
                qty[j] += scale * amount / px
                trades += 1
            assert cash >= -1e-5 and np.min(qty) >= 0
            times.append(tm + 1)
            ledger.append(np.r_[cash, qty])
        unfilled += int((abs(qty - target) * last > 1.0).sum())
    states = np.array(ledger)[
        np.searchsorted(times, np.arange(0, END + 1, 60), "right") - 1
    ]
    nav = states[:, 0] + (states[:, 1:] * mark).sum(axis=1)
    daily = nav[::24]
    assert nav.min() > 0 and abs(nav[0] - CAP) < 1e-5
    params = {"label": label, "mode": mode, "cap": cap, "scaled": scaled}
    metrics = {
        "final": nav[-1],
        "dd": (nav / np.maximum.accumulate(nav) - 1).min(),
        "cagr": (nav[-1] / CAP) ** (365.25 / 1581) - 1,
        "fees": fee,
        "residuals": unfilled,
        "fills": trades,
    }
    trials.record(
        "r26_liquidity",
        variant="capped",
        params=params,
        metrics=metrics,
        sample="in_sample",
    )
    return params | metrics, daily


def sweep():
    rows = []
    paths = []
    for label, g in [(a, [a]) for a in PRIMARY] + list(PORT.items()):
        for scaled in [False, True] if len(g) > 2 else [False]:
            for cap in [0.01, 0.10]:
                for mode in ["B", "C", "D"]:
                    r, d = capped(label, g, mode, cap, scaled)
                    rows.append(r)
                    paths.append(d)
        print(label, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "09-liquidity.csv", index=False)
    np.savez_compressed(ROOT / "09-liquidity.npz", paths=paths)


if __name__ == "__main__":
    sweep()
