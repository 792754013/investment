"""Score first answer, abstention, same-input repeats and incidence of unsupported claims."""

import csv
import json

import numpy as np
import polars as pl
import r17_news_exec as r17
from lab import trials
from r19_events import CACHE, CASES, MAJOR, OUT, at, valid, write
from r19_model import MODEL, STORE, inputs, path, price


def get(item, rep=0, m=MODEL):
    v = json.loads(path(item, rep, m).read_text())
    return v.get("result") or {}


def div(x, y):
    return round(x / y, 5) if y else None


def score(rows, field):
    ys = [x for x in rows if x["ref"] not in ("O", "?")]
    pos = [x for x in rows if x[field] not in ("O", "?")]
    tp = sum(x[field] == x["ref"] for x in pos)
    n = len(rows)
    return {
        "n": n,
        "ref": len(ys),
        "positive": len(pos),
        "tp": tp,
        "precision": div(tp, len(pos)),
        "recall": div(tp, len(ys)),
        "exact": div(sum(x[field] == x["ref"] for x in rows), n),
        "abstain": sum(x[field] == "?" for x in rows),
    }


def main():
    rows = []
    facts = {
        x["title"]: {
            "withdrawal_halt": "W",
            "depeg": "D",
            "insolvency": "I",
            "arrest": "J",
            "enforcement": "J",
        }.get(x["fact"], "O")
        for x in pl.read_parquet(r17.EV / "updates.parquet")
        .filter(pl.col("high_conf"))
        .to_dicts()
    }
    for i, x in CASES.items():
        if x["group"] == "ledger":
            continue
        answers = [get(x["input"], j) for j in range(3)]
        sel = [valid(r, x["anon"]) for r in answers]
        r = answers[0]
        reps = (
            [valid(get(x["input"], j, "deepseek-flash"), x["anon"]) for j in range(3)]
            if x["hc"]
            else []
        )
        row = {
            "id": i,
            "group": x["group"],
            "hc": x["hc"],
            "ref": x["ref"],
            "rule": facts.get(x["title"], "O"),
            "raw": r.get("event", "?"),
            "pro": sel[0],
            "repeats": "".join(sel),
            "flash": reps[0] if reps else "",
            "flash3": "".join(reps),
            "quote": r.get("quote"),
            "stage": r.get("stage"),
            "next": r.get("next"),
            "sale": r.get("sale"),
            "gap": r.get("gap"),
            "aid": r.get("aid"),
            "why": r.get("why"),
        }
        rows.append(row)
    write(OUT / "P2-answers.csv", rows)
    hc = [x for x in rows if x["hc"]]
    rand = [x for x in rows if x["group"] == "random"]
    out = {}
    for label, group in [
        ("all", rows),
        ("hc", hc),
        ("random", rand),
        ("scan", [x for x in rows if x["group"] != "random"]),
    ]:
        out[label] = {
            f: score(group, f)
            for f in (
                ["pro", "raw", "rule", "flash"]
                if label == "hc"
                else ["pro", "raw", "rule"]
            )
        }
        for name in ["repeats", "flash3"] if label == "hc" else ["repeats"]:
            union = [x[name] for x in group if any(c not in "O?" for c in x[name])]
            out[label][name] = {
                "union": len(union),
                "intersection": sum(len(set(y)) == 1 for y in union),
                "stable": div(sum(len(set(y)) == 1 for y in union), len(union)),
            }
    out["per_class"] = {}
    for c in "WLDIHJR":
        a = sum(x["ref"] == c for x in rows)
        b = sum(x["pro"] == c for x in rows)
        t = sum(x["pro"] == x["ref"] == c for x in rows)
        out["per_class"][c] = {
            "ref": a,
            "pro": b,
            "tp": t,
            "prec": div(t, b),
            "recall": div(t, a),
        }
    adhoc = []
    for x, item in zip(json.loads((CACHE / "audit.json").read_text()), inputs()):
        prev = dict(item, previous=x["prev"])
        row = {"line": x["line"], "step": x["step"], "previous": x["prev"]}
        for field, inp, m in [
            ("clean", item, MODEL),
            ("feedback", prev, MODEL),
            ("flash", item, "deepseek-flash"),
        ]:
            if field == "feedback" and x["prev"] == "初始":
                row[field] = ""
                continue
            row[field] = "".join(
                valid(get(inp, j, m), inp["titles"][-1]) for j in range(3)
            )
        adhoc.append(row)
    write(OUT / "P2-feedback.csv", adhoc)
    archives = []
    for x, item in zip(
        csv.DictReader((OUT / "P0-steps.csv").open(encoding="utf-8-sig")),
        json.loads((CACHE / "lines.json").read_text()),
        strict=True,
    ):
        r = get(item)
        archives.append(
            {
                "line": x["line"],
                "step": x["step"],
                "fact": valid(r, item["titles"][-1]),
                "quote": r.get("quote"),
                "stage": r.get("stage"),
                "sale": r.get("sale"),
                "why": r.get("why"),
            }
        )
    write(OUT / "P2-archive.csv", archives)
    context = []
    for x in json.loads((CACHE / "context.json").read_text()):
        r = get(x["input"])
        context.append(
            {
                "seed": x["seed"],
                "time": x["time"],
                "key": x["key"],
                "event": valid(r, x["input"]["titles"][-1]),
                "quote": r.get("quote"),
                "sale": r.get("sale"),
                "sale_quote": r.get("sale_quote"),
                "stage": r.get("stage"),
                "next": r.get("next"),
                "why": r.get("why"),
                "sha": x["sha"],
                "url": x["url"],
            }
        )
    write(OUT / "P3-timeline.csv", context)
    preds = []
    for i, (ent, case, fwd, relief) in MAJOR.items():
        r = get(CASES[i]["input"])
        h = (at(fwd) - at(i)).total_seconds() / 3600 if fwd else None
        preds.append(
            {
                "id": i,
                "entity": ent,
                "case": case,
                "next": r.get("next"),
                "stage": r.get("stage"),
                "why": r.get("why"),
                "follow_id": fwd,
                "reported72": "yes" if h and h <= 72 else "unknown",
                "reported168": "yes" if h and h <= 168 else "unknown",
                "relief_id": relief,
            }
        )
    write(OUT / "P3-forecast.csv", preds)
    calls = [json.loads(p.read_text()) for p in STORE.glob("*.json")]
    out["api"] = {}
    for m in sorted({x["model"] for x in calls}):
        a = [x for x in calls if x["model"] == m]
        out["api"][m] = {
            "n": len(a),
            "fps": sorted({x.get("fp") for x in a}),
            "estimated_max_usd": round(
                sum(price(x) for x in a) * (1 if m == MODEL else 0.303031), 5
            ),
            "latency": np.round(
                np.percentile([x["sec"] for x in a], [50, 95]), 3
            ).tolist(),
            "tokens": sum(x.get("usage", {}).get("total_tokens", 0) for x in a),
            "fail": sum("result" not in x for x in a),
        }
    out["evidence"] = {k: sum(bool(x[k]) for x in rows) for k in ["gap", "aid", "sale"]}
    out["missing_quote"] = sum(x["pro"] == "?" and x["raw"] not in "O?" for x in rows)
    (OUT / "P2-scores.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    trials.record(
        "r19_news",
        variant="score",
        params={"reps": 3},
        metrics=out,
        sample="in_sample",
        note="首答与复现，规则和 Flash 只做对照",
    )
    print(out["all"], out["hc"], out["api"], out["evidence"])


if __name__ == "__main__":
    main()
