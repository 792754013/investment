"""Fact inventory first. Pre-report exposures from an independent daily-only account."""

import csv
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np
import polars as pl
from lab import lake, trials
from lab.paths import REPO_ROOT
from r12_rules import SYS_INST_RE
from r19_audit import digest, write
from r19_events import CASES, MAJOR, at
from r20_news_eval import CAP, DAYS, END, START, market, minute

ROOT = REPO_ROOT / "docs/research"
OUT = ROOT / "news-exposure"
BASE = ROOT / "news-audit"


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


OLD = {int(x["id"]): x for x in read(BASE / "P3-signals.csv") if x["group"] == "G"}
EXPAND = r"(?i)shuts? down|clos(?:es|ed|ing)|wind[s]? down|fail(?:s|ed) to|seized|run on |bank run|stuck|redemption|can.t withdraw|unable to|liquidat(?:es|ion of|e the)|halts? (?:all|operation)|blocks? (?:all|user)|outage|shortfall|freeze[s]? (?:all|user)|cease|peg (?:lost|slips)|withdrawal (?:complaints|issues|problems)|cash crunch|default|paused|deposit[s]? frozen|system.wide|shuts shop|suspend.{0,12}conversion|halts? .{0,10}minting|reclaim .{0,6}peg|withdrawals remain offline|orderly liquidation|file.{0,12}chapter 11"
EXTRA = {
    701: (
        "Voyager",
        "Voyager Digital Serves Three Arrows",
        "3AC 借款违约通知",
        "Voyager",
    ),
    702: ("Silvergate", "as Silvergate Bank Shuts Shop", "银行有序清算", "Silvergate"),
    703: ("Signature", "Signature Bank closed by New York", "监管关闭银行", "SVB"),
    704: ("Gemini/DCG", "Gemini considers forbearance", "DCG 未按期偿付", "Genesis"),
    705: ("USDC", "Circle Confirms $3.3B", "储备存款受限", "SVB"),
    706: ("Paxos", "Paxos Halts BUSD Minting", "停止新铸币，未见停止赎回", "BUSD"),
    707: ("Coinbase", "Coinbase website down as", "技术中断", "Coinbase"),
    708: (
        "FTX",
        "FTX addresses user withdrawal complaints",
        "提款投诉，未证实限额",
        "FTX",
    ),
    709: (
        "Celsius",
        "Customers Complain About Withdrawal Issues",
        "提款投诉",
        "Celsius",
    ),
    710: (
        "USDC",
        "Coinbase, Binance Suspend USDC Conversions",
        "部分渠道暂停兑换",
        "SVB",
    ),
    711: ("DAI", "DAI struggles to reclaim", "偏离锚定，疑问标题", "DAI"),
}
# Additional incident facts without using any subsequent market return.
OTHER = {
    260: ("DAI", "DAI 脱锚", "SVB"),
    556: ("Binance", "交易所代币报价脱锚，事后公告", "Binance-depeg"),
}
# Every legacy high-confidence episode receives one fixed evidence decision.
CAUSE = {
    1: (3, "全体用户暂停，有安全原因，非已知维护"),
    18: (0, "缺储备受限或赎回中断证据"),
    27: (0, "部分链上代币"),
    63: (66, "全平台暂停提款"),
    67: (0, "仅 BTC 通道"),
    143: (146, "用户报告后，首席执行官确认实质停提"),
    180: (182, "借贷机构确认停提"),
    205: (0, "Ankr 事件未确认范围"),
    223: (0, "停提范围与原因待核实"),
    228: (0, "缺储备受限证据"),
    257: (705, "脱锚且确认储备受限"),
    277: (0, "执法未伴新增兑付限制"),
    283: (0, "BTC 网络拥堵"),
    287: (0, "仅质押奖励"),
    289: (0, "诉讼无新增兑付限制"),
    304: (0, "仅部分桥接币"),
    335: (0, "仅地区渠道"),
    410: (0, "既有案件进展"),
    420: (0, "下架币种安排"),
    443: (0, "旧案监管进展"),
    469: (0, "存在大额盗损，提现仍在运行"),
    525: (0, "云服务故障"),
    86: (86, "交易存取和奖励全面停止"),
    154: (155, "确认客户停提"),
    34: (0, "缺储备受限证据"),
    136: (0, "未证实平台全面停兑"),
    167: (0, "破产后盗损，未见新广泛限制"),
    298: (0, "缺赎回受限证据"),
    428: (0, "控股公司申请，未见新增客户冻结"),
    260: (0, "未见独立兑付限制"),
    556: (0, "事后价格事件"),
    701: (0, "借款人违约，平台未停兑"),
    702: (0, "有序退出，无直接停兑证据"),
    703: (0, "监管接管未证实存款损失"),
    704: (0, "逾期未见新客户冻结"),
}
FIRST = {27: 22, 63: 61, 180: 179, 469: 449, 283: 283, 304: 304}
CLUSTERS = {
    1: "Crypto.com",
    18: "Terra",
    27: "Terra",
    34: "Terra",
    61: "Celsius",
    63: "Celsius",
    86: "Voyager",
    136: "Bridge",
    143: "FTX",
    154: "FTX",
    167: "FTX",
    179: "FTX",
    180: "FTX",
    257: "SVB",
    260: "SVB",
    428: "Silvergate",
    449: "Bybit",
    469: "Bybit",
    443: "Genesis",
}


def inventory():
    news = (
        lake.scan("news_items")
        .filter(pl.col("known_at") >= START, pl.col("known_at") < END)
        .sort(["known_at", "source", "title"])
        .collect()
    )
    allitems = dict(CASES)
    scan = news.filter(pl.col("title").str.contains(EXPAND)).to_dicts()
    pool = {x["title"] for x in CASES.values()}
    extra = {}
    for x in scan:
        entity = next((e for e, rx in SYS_INST_RE if rx.search(x["title"])), None)
        if entity and x["title"] not in pool:
            extra.setdefault(x["title"], dict(x, entity=entity))
    for i, (ent, fragment, desc, cl) in EXTRA.items():
        x = next(x for x in scan if fragment in x["title"])
        allitems[i] = {
            "title": x["title"],
            "time": x["known_at"].isoformat(),
            "url": x["url"],
            "source": x["source"],
            "entity": ent,
        }
    rows = []
    for i, (qual, why) in CAUSE.items():
        first = FIRST.get(i, i)
        main = first in MAJOR or i in OTHER or i in (701, 702, 703, 704)
        x = allitems[first]
        if first in MAJOR:
            entity, desc = MAJOR[first][:2]
        elif i in EXTRA:
            entity, _, desc, _ = EXTRA[i]
        elif i in OTHER:
            entity, desc, _ = OTHER[i]
        else:
            entity, desc = OLD[i]["entity"], why
        cl = CLUSTERS.get(
            i, EXTRA[i][3] if i in EXTRA else OTHER[i][2] if i in OTHER else str(i)
        )
        # Facts with no action still appear in the denominator.
        raw = allitems[i]
        ev = allitems.get(qual)
        rows.append(
            {
                "id": i,
                "first": first,
                "entity": entity,
                "desc": desc,
                "cluster": cl,
                "major": int(main),
                "legacy": int(i in OLD),
                "first_at": x["time"],
                "candidate_at": raw["time"],
                "qual": qual,
                "confirmed": ev["time"] if ev else "",
                "reason": why,
                "source": x["source"],
                "url": x["url"],
                "sha": digest(x["title"]),
                "confirm_url": ev["url"] if ev else "",
            }
        )
    # Publication-date-only US notices use the end of the local calendar day.
    official = {
        704: (
            "2023-05-13T03:59:59+00:00",
            "https://www.gemini.com/earn/",
            "Gemini 5 月 12 日更新，按美东日末",
        ),
        702: (
            "2023-03-09T07:59:59+00:00",
            "https://www.sec.gov/Archives/edgar/data/1312109/000131210923000058/ex991sipressrelease3x8x23.htm",
            "公司 3 月 8 日公告，按美西日末",
        ),
        556: (
            "2025-10-11T01:24:00+00:00",
            "https://www.binance.com/en/support/announcement/detail/f3d5d97ed12c4f639019419bd891705e",
            "公告页面显示时间，暂按 UTC，缺历史接收戳",
        ),
    }
    for r in rows:
        r["lake_first"] = r["first_at"]
        r["first_at"], r["earlier_url"], r["clock_note"] = official.get(
            r["id"], (r["first_at"], "", "库内可知")
        )
        if r["id"] in official:
            r["candidate_at"] = r["first_at"]
    rows.sort(key=lambda x: x["first_at"])
    assert set(OLD) <= set(CAUSE) and set(MAJOR) <= {x["first"] for x in rows}
    write(OUT / "01-incidents.csv", rows)
    write(
        OUT / "01-supplement.csv",
        [
            {
                "id": i,
                "time": allitems[i]["time"],
                "entity": e,
                "description": desc,
                "cluster": cl,
                "url": allitems[i]["url"],
                "sha": digest(allitems[i]["title"]),
            }
            for i, (e, _, desc, cl) in EXTRA.items()
        ],
    )
    return rows, news, extra


@lru_cache
def reference():
    # Daily-only weights drift with prices between actual rebalances.
    _t, _op, marks, w, *_ = market()
    cash = CAP * (1 - w[0].sum())
    units = CAP * w[0] / marks[0]
    states = []
    for day in range(DAYS):
        if day and np.any(w[day] != w[day - 1]):
            q = marks[day * 24]
            nav = cash + units @ q
            v = nav
            for _ in range(8):
                v = nav - 0.001 * np.abs(w[day] * v - units * q).sum()
            units = w[day] * v / q
            cash = v * (1 - w[day].sum())
        states.append([cash, *units])
    assert abs(cash + units @ marks[-1] - 371882.82) < 0.01
    # for a report within minute k, use the last completed bar, not that minute's close.
    df = lake.scan("news_spot_1m").select("ts", "inst_id", "close").sort("ts").collect()
    close = np.column_stack(
        [
            df.filter(pl.col("inst_id") == a)["close"].to_numpy()
            for a in ["BTCUSDT", "ETHUSDT"]
        ]
    )
    return np.array(states), close


def snapshot(k):
    t, op, _p, w, *_ = market()
    states, cl = reference()
    day = k // 1440
    ix = int(np.searchsorted(t, k)) - 1
    q = cl[ix] if ix >= 0 else op[0]
    cash, b, e = states[day]
    v = q * [b, e]
    pct = v / (cash + v.sum())
    diff = w[day + 1] - w[day]
    return {
        "BTC": pct[0],
        "ETH": pct[1],
        "weight": pct.sum(),
        "bucket": "high" if pct.sum() >= 0.5 else "mid" if pct.sum() > 0 else "zero",
        "pending": int(np.any(diff < 0)),
        "pending_net": int(diff.sum() < 0),
        "target": w[day].sum(),
        "age_min": int(k - t[ix]) if ix >= 0 else 0,
    }


def run():
    rows, news, extra = inventory()
    trials.record(
        "r21_news",
        variant="inventory",
        sample="in_sample",
        params={"case_hash": digest(rows), "expand": EXPAND},
        metrics={"articles": news.height, "supplement": len(extra)},
        note="先按事实建目录，再读取日线参考账户",
    )
    reference()
    expanded = []
    for i, (title, x) in enumerate(extra.items()):
        expanded.append(
            dict(
                ref=i,
                time=x["known_at"].isoformat(),
                entity=x["entity"],
                sha=digest(title),
                url=x["url"],
                **snapshot(minute(x["known_at"])),
            )
        )
    write(OUT / "01-screen.csv", expanded)
    p0 = [
        dict(x, **snapshot(minute(datetime.fromisoformat(x["first_at"])))) for x in rows
    ]
    write(OUT / "02-exposure.csv", p0)
    sample = [
        dict(
            id=i,
            source=x["source"],
            time=x["time"],
            ref=x["ref"],
            **snapshot(minute(at(i))),
        )
        for i, x in CASES.items()
    ]
    write(OUT / "02-panel.csv", sample)
    src = (
        news.group_by("source")
        .agg(
            pl.len(),
            pl.col("known_at").min().alias("start"),
            pl.col("known_at").max().alias("end"),
        )
        .sort("source")
    )
    src.write_csv(OUT / "01-sources.csv")
    risk = np.zeros(DAYS, int)
    for x in sample + expanded:
        if "id" in x and CASES[x["id"]]["group"] == "random":
            continue
        risk[minute(datetime.fromisoformat(x["time"])) // 1440] += 1
    for row in p0:
        if row["earlier_url"]:
            risk[minute(datetime.fromisoformat(row["first_at"])) // 1440] += 1
    days = [
        dict(
            date=str((START + timedelta(days=i)).date()),
            candidate_count=risk[i],
            **snapshot(i * 1440),
        )
        for i in range(DAYS)
    ]
    write(OUT / "02-days.csv", days)
    print(
        "articles, supplement",
        news.height,
        len(extra),
        "high days, no alert",
        sum(d["bucket"] == "high" for d in days),
        sum(d["bucket"] == "high" and not d["candidate_count"] for d in days),
    )
    for r in p0:
        print(
            r["id"],
            r["entity"],
            r["major"],
            r["legacy"],
            round(r["weight"], 3),
            r["pending"],
            r["qual"],
        )
    trials.record(
        "r21_news",
        variant="exposure",
        sample="in_sample",
        params={"legacy": 22, "threshold": 0.5},
        metrics={
            "major_high": [x["id"] for x in p0 if x["major"] and x["weight"] >= 0.5]
        },
        note="E 独立账户上一分钟收盘估值，尚未计算新规则收益",
    )


if __name__ == "__main__":
    run()
