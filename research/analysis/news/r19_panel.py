"""Prelabel title evidence. Labels are never passed to the model or portfolio."""

import json
import sys

import r12_news_events as news
import r15_flow as flow
from lab import trials
from r19_audit import CACHE, OUT, digest, write
from r19_model import run

# Single-reviewer editorial reference, based on title main clause only. Not truth of underlying incident.
LABELS = {
    "W": "1 2 3 27 61 62 63 66 70 86 90 143 146 154-159 165 169 173-175 177 179 180 182 205 223 354 355",
    "L": "11 15 22-26 29 60 67-69 114 124 127 128 148 183 184 214 216 279 280 283 285 287 293 296 304 305 309 335 362 391 392 525 526 572",
    "D": "18 19 21 31 32 34-37 73 115 139 197 222 228 248 257 258 298 303 380 520",
    "I": "94 95 97-101 161 162 164 198-203 241 242 244 247 428",
    "H": "5 6 10 130 140 167 168 281 338 341-345 348 371 373 379 407 408 416-418 422 423 437 449 451 454 455 457 477 478 513 514 523 531 541",
    "R": "4 71 123 131 152 153 218 219 252 254 284 292 294 310 334 365 375 406 446-448 474 479 483 489 558 566",
    "J": "209 210 212 215 217 220 225 277 278 289-291 311-315 410 443",
}


def nums(s):
    return {
        i
        for token in s.split()
        for i in range(int(token.split("-")[0]), int(token.split("-")[-1]) + 1)
    }


def build():
    cases = json.loads((CACHE / "cases.json").read_text())
    syms, names, _, _ = news.token_dict()
    for x in cases:
        labels = [l for l, v in LABELS.items() if x["id"] in nums(v)]
        assert len(labels) <= 1
        x["ref"] = labels[0] if labels else "O"
        if x["group"] == "ledger":
            x["ref"] = "H"
        anon = flow.Anon(syms, names, {})
        x["anon"] = anon(x["title"])
        x["input"] = {"titles": [x["anon"]]}
    (CACHE / "panel.json").write_text(json.dumps(cases, ensure_ascii=False))
    write(
        OUT / "P1-reference.csv",
        [
            {
                k: x[k]
                for k in [
                    "id",
                    "time",
                    "source",
                    "entity",
                    "group",
                    "hc",
                    "ref",
                    "sha",
                    "url",
                ]
            }
            for x in cases
        ],
    )
    trials.record(
        "r19_news",
        variant="reference",
        sample="in_sample",
        params={"panel": digest(cases), "labels": LABELS},
        metrics={"n": len(cases)},
        note="读标题后单人参考标签，未读取新全样本输出",
    )


def infer():
    cases = json.loads((CACHE / "panel.json").read_text())
    items = [x["input"] for x in cases if x["group"] != "ledger"]
    for rep in [1, 3]:
        for start in range(0, len(items), 60):
            run(items[start : start + 60], f"panel-{rep}-{start}", reps=rep)


if __name__ == "__main__":
    {"build": build, "infer": infer}[sys.argv[1]]()
