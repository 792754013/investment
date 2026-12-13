"""Reconstruct two archived runs by actual news step, excluding induced silent steps."""

import csv
import hashlib
import json

import r15_flow as flow
from lab.paths import data_root
from study_files import EVIDENCE

OUT = EVIDENCE / "news-audit"
CACHE = data_root() / "research/r19"
CACHE.mkdir(exist_ok=True)


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def audit():
    rows = []
    selected = []
    lines = sorted(
        {int(r["line"]) for r in csv.DictReader((flow.ROOT / "check_local.csv").open())}
    )
    for lid in lines:
        runs = []
        for rep in (21, 22):
            _, data, em, ans = flow._state(lid, rep)
            assert len(em) == len(ans)
            runs.append(
                {
                    e["idx"]: (a, i)
                    for i, (e, a) in enumerate(zip(em, ans))
                    if e["kind"] == "news"
                }
            )
        assert runs[0].keys() == runs[1].keys()
        first = True
        for j, step in enumerate(data["steps"]):
            (a, i), (b, k) = [x[j] for x in runs]
            titles = [it["title"] for s in data["steps"][: j + 1] for it in s["items"]]
            row = {
                "line": lid,
                "step": j + 1,
                "h": step["end_h"],
                "new": " | ".join(it["title"] for it in step["items"]),
                "sha": digest(titles),
                "silent21": i - j,
                "silent22": k - j,
                "path21": a["path"],
                "path22": b["path"],
                "stage21": a["stage"],
                "stage22": b["stage"],
                "p21": a["p_escalate"],
                "p22": b["p_escalate"],
                "reason21": a["reason"],
                "reason22": b["reason"],
            }
            rows.append(row)
            if first and (
                lid in [140, 155, 203, 474, 621, 547, 863]
                and (a["path"] == "直接执行") != (b["path"] == "直接执行")
                or lid in [102, 170, 776, 814, 909]
                and (lid in [102, 170] or a["path"] == b["path"] == "直接执行")
            ):
                first = False
                selected.append(
                    dict(
                        row,
                        titles=titles,
                        prev="初始" if j == 0 else runs[0][j - 1][0]["path"],
                    )
                )
    assert len(selected) == 12
    write(OUT / "P0-steps.csv", rows)
    (CACHE / "audit.json").write_text(json.dumps(selected, ensure_ascii=False))
    for s in selected:
        print(
            s["line"], s["step"], s["new"][:140], s["reason21"][:70], s["reason22"][:70]
        )
    print(len(rows), sum(r["path21"] == r["path22"] for r in rows))


if __name__ == "__main__":
    audit()
