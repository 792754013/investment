"""Build a timestamped universe without looking at prices or model outputs."""

import json

import polars as pl
import r12_rules as rules
import r17_news_exec as r17
from lab import lake
from r19_audit import CACHE, digest

SEARCH = r"(?i)(?:(?:paus|stop|suspend|suspens|limit|restrict|halt|freez|frozen|block|reopen|resum|disabl|delay|shut|restor|unabl|ban\b|unavail)\w*.{0,50}(?:withdraw|redeem|redemption)|(?:withdraw|redemption)\w*.{0,40}(?:stop|paus|suspend|freez|frozen|restrict|halt|block|delay)|de-?peg|los(?:e|t)\w* .{0,16}peg\b|(?:file[sd]?|filing|seek[si]?|declares?) .{0,20}bankrupt|(?:insolvent|insolvency)\b|(?:forced|must|needs? to|dump[sed]*|liquidat\w*|sells?|sold) .{0,24}(?:bitcoin\b|btc\b|ethereum\b|eth\b)|(?:hacked|stolen|hack\b|exploit\b).{0,18}\$\d+|\$\d+[.\d]*\s?(?:m|b|million|billion)\b.{0,25}(?:hack\b|stolen|exploit\b))"


def build():
    src = (
        lake.scan("news_items")
        .filter(pl.col("known_at") >= r17.CV[0], pl.col("known_at") < r17.TEST[1])
        .collect()
        .sort(["known_at", "title", "source"])
    )
    print("universe", src.height)
    updates = pl.read_parquet(r17.EV / "updates.parquet")
    threads = pl.read_parquet(r17.EV / "threads.parquet").filter(
        pl.col("group") == "S", pl.col("first") >= r17.CV[0]
    )
    u = updates.join(threads.select("id", "entity"), left_on="thread", right_on="id")
    hc = {x["title"]: x for x in u.filter(pl.col("high_conf")).to_dicts()}
    raw = {x["title"]: x for x in reversed(src.to_dicts())}
    panel = {}
    for x in src.filter(pl.col("title").str.contains(SEARCH)).iter_rows(named=True):
        t = x["title"]
        ent = next((k for k, rx in rules.SYS_INST_RE if rx.search(t)), None)
        if ent:
            panel.setdefault(t, dict(x, entity=ent, group="scan"))
    for t, x in hc.items():
        if t not in panel:
            panel[t] = dict(
                raw.get(
                    t,
                    {
                        "known_at": x["known_at"],
                        "source": x["source"],
                        "title": t,
                        "url": "",
                    },
                ),
                entity=x["entity"],
                group="hc",
            )
    for title in ["Bybit", "Binance Bridge", "FTX"]:
        for x in src.filter(
            pl.col("source") == "defillama_hack", pl.col("title") == title
        ).to_dicts():
            if json.loads(x["extra"])["amount"] >= 1e8:
                t = title + " hack $" + str(json.loads(x["extra"])["amount"])
                panel[t] = dict(x, title=t, entity=title.split()[0], group="ledger")
    cases = []
    for t, x in sorted(panel.items(), key=lambda pair: pair[1]["known_at"]):
        cases.append(
            {
                "id": len(cases) + 1,
                "time": x["known_at"].isoformat(),
                "entity": x["entity"],
                "group": x["group"],
                "hc": hc.get(t, {}).get("thread", ""),
                "title": t,
                "url": x.get("url"),
                "source": x["source"],
                "sha": digest(t),
            }
        )
    # one neutral sample per month, rotate across active media sources
    for (y, m), g in src.with_columns(
        pl.col("known_at").dt.year().alias("y"),
        pl.col("known_at").dt.month().alias("m"),
    ).group_by("y", "m", maintain_order=True):
        sources = sorted(set(g["source"]) - {"defillama_hack"})
        subset = g.filter(pl.col("source") == sources[(12 * y + m) % len(sources)])
        x = min(subset.to_dicts(), key=lambda a: digest(a["title"]))
        cases.append(
            {
                "id": len(cases) + 1,
                "time": x["known_at"].isoformat(),
                "entity": "control",
                "group": "random",
                "hc": "",
                "title": x["title"],
                "url": x["url"],
                "source": x["source"],
                "sha": digest(x["title"]),
            }
        )
    (CACHE / "cases.json").write_text(json.dumps(cases, ensure_ascii=False))
    print("cases", len(cases))
    for x in cases:
        if x["group"] != "random":
            print(x["id"], x["time"][2:10], x["title"][:85])


if __name__ == "__main__":
    build()
