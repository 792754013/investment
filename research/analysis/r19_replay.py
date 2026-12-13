"""Additional fixed inputs, using the existing provider only. Run only with explicit CLI modes."""

import csv
import sys

from r19_events import CACHE, CASES, OUT, flow, json
from r19_model import inputs, run


def replay():
    ctx = json.loads((CACHE / "context.json").read_text())
    run([x["input"] for x in ctx], "timeline", reps=1)
    steps = list(csv.DictReader((OUT / "P0-steps.csv").open(encoding="utf-8-sig")))
    items = []
    for x in steps:
        st = flow._state(x["line"], 21)[1]["steps"][: int(x["step"])]
        items.append({"titles": [i["title"] for s in st for i in s["items"]][-6:]})
    (CACHE / "lines.json").write_text(json.dumps(items, ensure_ascii=False))
    run(items, "archive-all", reps=1)


def flash():
    # Secondary diagnostic, not involved in any trading rule.
    for i, items in enumerate(
        [inputs(), [x["input"] for x in CASES.values() if x["hc"]]]
    ):
        for j in range(0, len(items), 20):
            run(items[j : j + 20], f"flash-{i}-{j}", model="deepseek-flash", reps=3)


if __name__ == "__main__":
    {"timeline": replay, "flash": flash}[sys.argv[1]]()
