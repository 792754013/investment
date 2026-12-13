"""Case registry and event clocks. No prices or P&L used to set crisis dates."""

import json
import re
from datetime import datetime, timedelta

import polars as pl
import r12_news_events as news
import r12_rules as rules
import r15_flow as flow
from lab import lake
from r19_audit import CACHE, OUT, digest, write
from r19_model import path

CASES = {x["id"]: x for x in json.loads((CACHE / "panel.json").read_text())}
# Index of primary reports. Propagation milestones are for evaluation only.
# Filter on r12 S institutions themselves, not unrelated tokens/affiliates sharing a headline.
MAJOR = {
    1: ("Crypto.com", "安全事件停提", None, 4),
    18: ("Terra", "UST 脱锚", 22, None),
    34: ("Tether", "USDT 偏离锚定", None, None),
    61: ("Celsius", "借贷平台冻结提现", 99, 123),
    86: ("Voyager", "冻结交易与提现", 94, 310),
    136: ("Binance", "跨链桥大额被盗", None, None),
    143: ("FTX", "提款受限", 154, 152),
    154: ("BlockFi", "FTX 后续停提", 198, 334),
    167: ("FTX", "破产后大额被盗", 188, None),
    179: ("Genesis", "借贷业务停提", 183, None),
    228: ("Tether", "媒体报道 USDT 脱锚", None, None),
    257: ("USDC", "USDC 脱锚", 260, None),
    298: ("Tether", "再次报道 USDT 脱锚", None, None),
    428: ("Silvergate", "控股公司申请破产", None, None),
    449: ("Bybit", "交易所大额被盗", None, 474),
}


def at(i):
    return datetime.fromisoformat(CASES[i]["time"])


def result(item, rep=0):
    p = path(item, rep)
    if not p.exists():
        return {}
    r = json.loads(p.read_text()).get("result")
    return r if isinstance(r, dict) else {}


def valid(r, title):
    c = r.get("event", "?")
    if c not in list("WLDIHJRO"):
        return "?"
    if c == "O":
        return c
    return c if r.get("quote") and r["quote"] in title else "?"


def context():
    """Follow each new HC report for 7 days, including collateral and bailout updates."""
    sg, names, *_ = news.token_dict()
    items = (
        lake.scan("news_items")
        .filter(
            pl.col("known_at").dt.year() >= 2022,
            pl.col("title").str.contains(
                r"(?i)withdraw|de-?peg|halt|bailout|rescu|liquidat|margin call|obligation|repay|debt|collateral|reserv|deficit|shortfall|redeem|redemption|(?:sold|sell|dump|loan|deploy)\w* .*?(?:BTC|ETH\b|bitcoin|ether)|bankrupt|insolven|reimburs|restor"
            ),
        )
        .sort(["known_at", "title"])
        .collect()
        .to_dicts()
    )
    episodes = {}
    for x in CASES.values():
        if not x["hc"] and x["group"] != "ledger":
            continue
        ent = x["entity"]
        t = at(x["id"])
        key = episode(x)
        if key in episodes:
            continue
        episodes[key] = {"entity": ent, "t": t, "id": x["id"]}
    replays = []
    for key, e in episodes.items():
        ent, t = e["entity"], e["t"]
        match = next(rx for k, rx in rules.SYS_INST_RE if k == ent)
        a = flow.Anon(sg, names, {})
        titles = [a(CASES[e["id"]]["title"])]
        seen = set(titles)
        for x in items:
            if not t < x["known_at"] <= t + timedelta(days=7):
                continue
            txt = x["title"]
            if not match.search(txt) and not (
                ent == "Terra" and re.search("LFG|Luna Foundation", txt)
            ):
                continue
            title = a(txt)
            if title in seen:
                continue
            seen.add(title)
            titles.append(title)
            if not re.search(
                r"(?i)bitcoin|\bBTC\b|ether|\bETH\b|liquidat|settle|shortfall|deficit|collateral|margin call|bailout|resum|restor|reimburs|insolven|bankrupt",
                txt,
            ):
                continue
            replays.append(
                {
                    "key": key,
                    "seed": e["id"],
                    "time": x["known_at"].isoformat(),
                    "url": x["url"],
                    "sha": digest(txt),
                    "input": {"titles": [titles[0]] + titles[1:][-5:]},
                }
            )
    (CACHE / "context.json").write_text(json.dumps(replays, ensure_ascii=False))
    print(len(replays))


def episode(x):
    # Observed item -> incident. Includes duplicate headlines and independent outages.
    i = x["id"]
    if i in [27, 67, 68, 69, 74, 205, 283, 285, 304, 305, 335, 420, 525]:
        return "Binance-" + str({68: 67, 69: 67, 74: 67, 285: 283, 305: 304}.get(i, i))
    if x["group"] == "ledger":
        return x["entity"] + "-hack-" + x["time"][:7]
    if x["entity"] in ("FTX", "Celsius", "Genesis", "Terra"):
        return x["entity"] + "-crisis" if i != 443 else "DCG-lawsuit"
    return str(x["hc"])


def register():
    rows = []
    for i, (ent, event, nxt, end) in MAJOR.items():
        dt = round((at(nxt) - at(i)).total_seconds() / 3600, 2) if nxt else None
        rows.append(
            {
                "id": i,
                "time": CASES[i]["time"],
                "entity": ent,
                "event": event,
                "source": CASES[i]["url"],
                "follow_id": nxt,
                "follow_h": dt,
                "relief_id": end,
                "cluster": "FTX"
                if i in [143, 154, 167, 179]
                else "Terra"
                if i in [18, 34]
                else str(i),
            }
        )
    write(OUT / "P1-crises.csv", rows)
    keys = json.loads((flow.LS.ROOT / "key.json").read_text())
    lines = []
    for lid in sorted(
        {
            int(x.split(",")[0])
            for x in (flow.ROOT / "check_local.csv").read_text().splitlines()[1:]
        }
    ):
        k = keys[str(lid)]
        lines.append(
            {
                "line": lid,
                "thread": k["thread"],
                "entity": k["entity"],
                "first": k["first"],
                "related_panel_ids": " ".join(
                    str(x["id"]) for x in CASES.values() if x["title"] in k["titles"]
                ),
            }
        )
    write(OUT / "P1-archive.csv", lines)
    context()


if __name__ == "__main__":
    register()
