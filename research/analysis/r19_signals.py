"""Freeze candidate paths before evaluating returns."""

import json
import re
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np
import polars as pl
import r18_news_switch as sw
from lab import trials
from r19_audit import CACHE, OUT, digest, write
from r19_events import CASES, at, episode, result, valid

START = sw.FULL[0]
END = sw.FULL[1]


def minute(t):
    return int((t - START).total_seconds() // 60)


def signals():
    codes = {
        "withdrawal_halt": "W",
        "insolvency": "I",
        "arrest": "J",
        "enforcement": "J",
        "depeg": "D",
    }
    facts = {
        r["title"]: codes.get(r["fact"])
        for r in pl.read_parquet(sw.r17.EV / "updates.parquet")
        .filter(pl.col("high_conf"))
        .to_dicts()
    }
    events = sw.load_events_v3b("defillama")
    candidates = []
    for e in events.values():
        r = next((r for r in e["rows"] if sw.trig(r) and r["fresh"]), None)
        if r is None:
            continue
        i = next(i for i, x in CASES.items() if x["title"] == r["title"])
        t = r["t"].astype("datetime64[s]").item().replace(tzinfo=START.tzinfo)
        if r["fact"] == "hack":
            ledger = next(
                j
                for j, x in CASES.items()
                if x["group"] == "ledger"
                and x["entity"] == e["entity"]
                and abs(at(j) - t) < timedelta(days=6)
            )
            t = max(t, at(ledger) + sw.r17.DELAY)
            i = ledger
        candidates.append(("B", i, t, "12", r["fact"]))
    assert len(candidates) == 17
    history = json.loads((CACHE / "context.json").read_text())
    blocked = []
    for group in ["G", "C"]:
        seen = set()
        for i, x in CASES.items():
            if not x["hc"] and x["group"] != "ledger":
                continue
            key = episode(x)
            if key in seen:
                continue
            if x["group"] == "ledger":
                if not any(j == i and g == "B" for g, j, *_ in candidates):
                    continue
                fact = "H"
            else:
                fact = facts[x["title"]]
                if group == "C" and valid(result(x["input"]), x["anon"]) != fact:
                    continue
            seen.add(key)
            t = at(i) + sw.r17.DELAY
            candidates.append((group, i, t, "12", fact))
            if group != "C" or fact == "J":
                continue
            for z in history:
                when = datetime.fromisoformat(z["time"])
                if z["key"] != key or not at(i) <= when <= at(i) + timedelta(days=7):
                    continue
                r = result(z["input"])
                if not r.get("sale"):
                    continue
                title = z["input"]["titles"][-1]
                quote = r.get("sale_quote", "")
                good = (
                    quote
                    and quote in title
                    and re.search("sell|liquidat|dump", quote, re.IGNORECASE)
                    and re.search(
                        "forced|must|debt|collateral|repay|margin call",
                        quote,
                        re.IGNORECASE,
                    )
                    and not re.search(
                        "could|would|[?]|already|to buy|build", title, re.IGNORECASE
                    )
                    and r["sale"] in ["1", "2", "12"]
                    and all("[主流币" + a + "]" in quote for a in r["sale"])
                )
                if not good:
                    blocked.append(
                        {
                            "id": i,
                            "time": z["time"],
                            "claim": r["sale"],
                            "evidence": quote,
                            "in_current": quote in title,
                            "why": r.get("why"),
                            "url": z["url"],
                        }
                    )
                    continue
                candidates.append(("D", i, when + sw.r17.DELAY, r["sale"], quote))
                break
    if blocked:
        write(OUT / "P3-rejections.csv", blocked)
    write(
        OUT / "P3-signals.csv",
        [
            {
                "group": g,
                "id": i,
                "entity": CASES[i]["entity"],
                "incident": episode(CASES[i]),
                "signal": t.isoformat(),
                "assets": a,
                "fact": f,
            }
            for g, i, t, a, f in candidates
        ],
    )
    return candidates


@lru_cache
def exits():
    out = {}
    for a, (t, z) in sw.load_z().items():
        m = ((t - sw.r17.ns(START)) / np.timedelta64(1, "m")).astype(int)
        hit = np.flatnonzero(
            (np.convolve((z < 0).astype(int), np.ones(24, int), "valid") == 24)
            & (m[23:] - m[:-23] == 23 * 60)
        )
        out[a] = (m[hit], m[hit + 23])
    return out


def intervals(signals, group, delay=0, omit=()):
    selected = []
    for g, i, stamp, assets, _ in signals:
        if g != group or i in omit:
            continue
        t = minute(stamp)
        for b, a in enumerate(["BTC", "ETH"]):
            if str(b + 1) not in assets:
                continue
            begin, end = exits()[a]
            j = np.searchsorted(begin, t + int(bool(stamp.second or stamp.microsecond)))
            t1 = end[j] if j < len(end) else minute(END)
            selected.append((b, t + 1 + delay, t1 + 1 + delay, i))
    merged = []
    for b, s, e, i in sorted(selected):
        if merged and merged[-1][0] == b and merged[-1][2] >= s:
            merged[-1][2] = int(max(merged[-1][2], e))
            merged[-1][3].append(i)
        else:
            merged.append([b, int(s), int(e), [i]])
    return merged


if __name__ == "__main__":
    s = signals()
    print([(g, [i for h, i, *_ in s if h == g]) for g in "BGCD"])
    trials.record(
        "r19_news",
        sample="in_sample",
        variant="freeze-signals",
        params={
            "protocol": digest((OUT / "implementation.md").read_text()),
            "signals": digest(str(s)),
            "crises": digest((OUT / "P1-crises.csv").read_text()),
        },
        metrics={g: len(intervals(s, g)) for g in "BGCD"},
        note="首答锁定，无法验证卖出方向的不动作",
    )
