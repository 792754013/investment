"""Daily BTC/ETH overlay. Minute entry clock, self-financing cash ledger."""

import json
from collections import defaultdict
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
from lab import trials
from r19_signals import intervals
from r20_news_eval import (
    CAP,
    DATES,
    DAYS,
    START,
    TIMES,
    N,
    compare,
    market,
    minute,
    next_open,
    stats,
)
from r21_exposure import OLD, OUT, digest, read, snapshot, write

ROWS = {int(x["id"]): x for x in read(OUT / "02-exposure.csv")}
GROUPS = "ABCDEFGHIJ"
CANDIDATES = {"C", "D", "G", "H", "J"}
FILTERED = {"E", "F", "I"}


def clock(x, kind="first_at"):
    return datetime.fromisoformat(x[kind])


def scheduled(g, mode="base", drop=()):
    signals = []
    for i, x in ROWS.items():
        if g in "AB" or x["cluster"] in drop:
            continue
        old = i in OLD
        if g in "CDIJ" and not old:
            continue
        if (
            mode == "noHack"
            and i == 469
            or mode == "noClock"
            and (x["earlier_url"] or i == 469)
        ):
            continue
        if mode == "warm" and i == 1:
            continue
        first = clock(x, "lake_first" if mode == "lake" else "first_at")
        snap = snapshot(minute(first))
        if g in "DEH" and snap["bucket"] != "high":
            continue
        if g not in "C" and snap["bucket"] == "zero":
            continue
        if mode == "noPending" and snap["pending"]:
            continue
        if g in FILTERED:
            if not int(x["qual"]):
                continue
            trigger = clock(x, "confirmed") + timedelta(minutes=30)
        elif old:
            trigger = datetime.fromisoformat(OLD[i]["signal"])
        else:
            trigger = first + timedelta(minutes=30)
        assert trigger >= first
        signals.append((g, i, trigger, "12", "news"))
    return signals


def windows(g, mode="base", drop=()):
    sig = scheduled(g, mode, drop)
    delay = {"lag1": 60, "lag3": 180}.get(mode, 0)
    if mode == "fixed72":
        merged = []
        for b in (0, 1):
            for _, i, trigger, *_ in sorted(sig, key=lambda x: x[2]):
                k = minute(trigger) + 1
                if merged and merged[-1][0] == b and k <= merged[-1][2]:
                    merged[-1][2] = k + 4320
                    merged[-1][3].append(i)
                else:
                    merged.append([b, k, k + 4320, [i]])
        return merged
    return intervals(sig, g, delay)


def rebalance(state, q, weight, rate):
    before = state[0] + state[1:] @ q
    old = state[1:] * q
    value = before
    for _ in range(7):
        value = before - rate * np.abs(weight * value - old).sum()
    holdings = weight * value
    trades = holdings - old
    fee = rate * np.abs(trades).sum()
    cash = state[0] - trades.sum() - fee
    assert cash >= -1e-5 and abs(before - fee - cash - holdings.sum()) < 1e-5
    return np.r_[cash, holdings / q], trades, fee, before


@lru_cache
def tweaks(fast):
    w = market()[3]
    ds = np.flatnonzero(np.any(np.diff(w, axis=0) != 0, axis=1)) + 1
    return {
        int((d - 1) * 1440 + 1 if fast else d * 1440): int(d)
        for d in ds
        if fast or d < DAYS
    }


class Book:
    def __init__(self, g, spans, fee=0.003, tf=0.001, fast_delay=None):
        self.group = g
        self.spans = spans
        _t, _op, marks, w, *_ = market()
        fast = g == "B" or fast_delay is not None
        plan = tweaks(fast)
        if fast_delay is not None:
            assert 1 <= fast_delay < 1440
            plan = {next_open(k + fast_delay - 1)[0]: d for k, d in plan.items()}
        actions = defaultdict(list)
        for b, s, e, ids in spans:
            for k, enter in [(s, True), (e, False)]:
                if k < N:
                    actions[next_open(k)[0]].append((b, enter, ids))
        state = CAP * np.r_[1 - w[0].sum(), w[0] / marks[0]]
        self.log = []
        self.curve = np.empty(len(marks))
        self.times = [-1]
        self.states = [state]
        start = 0
        held = np.zeros(2, bool)
        daily = w[0]
        for k in sorted(set(plan) | set(actions)):
            idx = (k + 59) // 60
            self.curve[start:idx] = state[0] + marks[start:idx] @ state[1:]
            start = idx
            ids = set()
            if k in plan:
                daily = w[plan[k]]
            entries = False
            if k in actions:
                for b, enter, batch in actions[k]:
                    assert held[b] != enter
                    held[b] = enter
                    ids.update(batch)
                    entries |= enter
            price = next_open(k)[1] if fast or ids else marks[k // 60]
            target = daily * np.where(held, 0.5, 1.0)
            if entries and k not in plan and g != "C":
                # Never increase a leg as a side effect of entering a protective signal.
                v = state[0] + state[1:] @ price
                target = np.minimum(target, state[1:] * price / v)
            state, delta, cost, before = rebalance(
                state, price, target, fee if ids else tf
            )
            self.times.append(k)
            self.states.append(state)
            if np.abs(delta).sum() > 1e-6:
                self.log.append(
                    {
                        "group": g,
                        "m": k,
                        "utc": (START + timedelta(minutes=k)).isoformat(),
                        "kind": "news" if ids else "B0",
                        "ids": "/".join(map(str, sorted(ids))),
                        "BTC": delta[0],
                        "ETH": delta[1],
                        "fee": cost,
                        "nav": before - cost,
                        "cash": state[0],
                    }
                )
        self.times = np.asarray(self.times)
        self.states = np.array(self.states)
        self.curve[start:] = state[0] + marks[start:] @ state[1:]
        self.summary = stats(self.curve, self.log)
        nav = np.array([r["nav"] for r in self.log])
        ix = np.argsort(np.r_[TIMES, [r["m"] for r in self.log]], kind="stable")
        y = np.r_[self.curve, nav][ix]
        self.summary["mdd_trades"] = float(min(y / np.maximum.accumulate(y) - 1))

    def value(self, k, before=False):
        j = np.searchsorted(self.times, k, side="left" if before else "right") - 1
        state = self.states[j]
        return state[0] + state[1:] @ next_open(k)[1]

    def path(self, k, end):
        t, op, *_ = market()
        a, b = np.searchsorted(t, [k, end])
        prices = op[a : b + 1]
        at = self.states[np.searchsorted(self.times, t[a : b + 1], side="right") - 1]
        vals = at[:, 0] + (at[:, 1:] * prices).sum(axis=1)
        return vals / self.value(k, True) - 1


def simulate(g, mode="base", drop=()):
    spans = windows(g, mode, drop)
    fee = {"double": 0.006, "slip2": 0.005}.get(mode, 0.003)
    tf = {"double": 0.002, "equal": 0.003}.get(mode, 0.001)
    b = Book(g, spans, fee, tf)
    trials.record(
        "r22_high",
        variant=f"{g}-{mode}",
        sample="in_sample",
        params={
            "intervals": digest(spans),
            "omit": list(drop),
            "news": fee,
            "daily": tf,
        },
        metrics=b.summary,
        note="高仓位描述性验证，开放段；无样本外结论",
    )
    return b


def lead(k):
    w = market()[3]
    cuts = (np.flatnonzero(np.any(np.diff(w, axis=0) < 0, axis=1)) + 1) * 1440
    sel = cuts[(cuts > k) & (cuts <= min(k + 10080, N - 1))]
    return int(sel[0]) if len(sel) else None


def details(books):
    decisions = []
    event = []
    unit = []
    t, _op, *_ = market()
    for g, book in books.items():
        sel = {i: next_open(minute(stamp) + 1)[0] for _, i, stamp, *_ in scheduled(g)}
        for i, x in ROWS.items():
            onset = minute(clock(x))
            k, q = next_open(onset + 31)
            trade = sel.get(i)
            hit = next(
                (
                    r
                    for r in book.log
                    if r["kind"] == "news"
                    and r["m"] == trade
                    and str(i) in r["ids"].split("/")
                    and min(r["BTC"], r["ETH"]) < -0.01
                ),
                None,
            )
            cut = lead(onset)
            lag = (cut - trade) / 60 if cut and trade is not None else None
            loss = q / next_open(k - 1440)[1] - 1
            row = {
                "group": g,
                "id": i,
                "cluster": x["cluster"],
                "major": int(x["major"]),
                "bucket": x["bucket"],
                "pending": int(x["pending"]),
                "weight": float(x["weight"]),
                "BTC_pre": loss[0],
                "ETH_pre": loss[1],
                "first": x["first_at"],
                "first_exec_min": k,
                "eligible": int(i in sel),
                "time_min": trade,
                "acted": int(bool(hit)),
                "delay_h": (trade - onset) / 60 if trade else None,
                "next_cut": cut,
                "lead_signal_h": lag - 24 if lag is not None else None,
                "lead_trade_h": lag,
                "early": int(bool(hit and lag is not None and lag > 24)),
                "hit24": int(bool(hit and trade - onset <= 1440)),
                "sold": 0 if not hit else -min(0, hit["BTC"]) - min(0, hit["ETH"]),
            }
            stop = cut or k + 10080

            def diff(start, stop, book=book):
                a = books["A"]
                return book.value(stop) / book.value(start, True) - a.value(
                    stop
                ) / a.value(start, True)

            row["to_cut_pp"] = diff(k, stop) * 100 if stop > k else None
            row["pre_event"] = book.value(k, True) / book.value(k - 1440, True) - 1
            ret = book.path(k, k + 10080)
            base = books["A"].path(k, k + 10080)
            for h in (24, 72, 168):
                j = np.searchsorted(t, k + 60 * h) - np.searchsorted(t, k)
                row[f"min{h}"] = min(0, ret[: j + 1].min())
                row[f"gain{h}"] = row[f"min{h}"] - min(0, base[: j + 1].min())
                row[f"net{h}"] = ret[j] - base[j]
                row[f"end{h}"] = ret[j]
            if hit:
                b_spans = [z for z in book.spans if i in z[3]]
                end = max(z[2] for z in b_spans)
                unit.append(
                    {
                        "group": g,
                        "id": i,
                        "from_min": trade,
                        "to_min": end,
                        "sold": row["sold"],
                        "net_per_10k": 10000
                        * diff(trade, end)
                        * book.value(trade, True)
                        / row["sold"],
                        "fee_total": sum(
                            z["fee"]
                            for z in book.log
                            if trade <= z["m"] <= end and z["kind"] == "news"
                        ),
                        "rebound_cost_72_per_200k": max(0, -row["net72"] * CAP),
                    }
                )
            event.append(row)
        if g not in "AB":
            for b, k, e, ids in book.spans:
                decisions.append(
                    {
                        "group": g,
                        "leg": b,
                        "enter": k,
                        "exit": e,
                        "ids": "/".join(map(str, ids)),
                        "hours": (e - k) / 60,
                    }
                )
    write(OUT / "04-event-windows.csv", event)
    write(OUT / "04-intervals.csv", decisions)
    write(OUT / "04-unit.csv", unit)
    return event


def main():
    stamp = {
        p.name: digest(p.read_text())
        for p in [
            OUT / "03-protocol.md",
            OUT / "02-exposure.csv",
            ROOT_PLAN,
            Path(__file__),
            Path(__file__).with_name("r21_exposure.py"),
        ]
    }
    trials.record(
        "r22_high",
        sample="in_sample",
        variant="freeze",
        params=stamp,
        metrics={
            "high_major": sum(
                x["bucket"] == "high" and int(x["major"]) for x in ROWS.values()
            )
        },
        note="新收益前冻结，评级上限 C",
    )
    results = []
    out = {}
    for mode in [
        "base",
        "lag1",
        "lag3",
        "equal",
        "double",
        "slip2",
        "warm",
        "noClock",
        "lake",
        "noHack",
        "noPending",
        "fixed72",
    ]:
        books = {g: simulate(g, mode) for g in GROUPS}
        a = books["A"]
        for g, b in books.items():
            delta = compare(b.curve, a.curve)
            vals = {**b.summary, **delta}
            results.append(
                dict(
                    group=g,
                    mode=mode,
                    **{k: v for k, v in vals.items() if not isinstance(v, list)},
                )
            )
            if mode == "base":
                out[g] = vals
        if mode != "base":
            continue
        print(
            [(g, round(out[g]["final"]), round(out[g]["mdd"], 4)) for g in GROUPS],
            flush=True,
        )
        assert abs(out["C"]["final"] - 395282.56) < 0.05
        assert abs(out["A"]["final"] - 371882.82) < 0.05
        write(OUT / "04-trades.csv", [x for b in books.values() for x in b.log])
        write(
            OUT / "04-daily.csv",
            [
                dict(
                    date=str(dt.date()),
                    **{g: b.curve[j * 24] for g, b in books.items()},
                )
                for j, dt in enumerate(DATES)
            ],
        )
        details(books)
        (OUT / "04-summary.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2, default=float)
        )
    write(OUT / "05-stress.csv", results)


ROOT_PLAN = OUT.parent / "NEWS-high-exposure-plan.md"
if __name__ == "__main__":
    main()
