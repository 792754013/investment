"""Freeze asset universe and dated, asset-specific risk references before replay."""

import re
from hashlib import sha256
from pathlib import Path

import pandas as pd
from lab import lake, trials

OUT = Path(__file__).resolve().parents[2] / "docs/research/transfer"
PRIMARY = [
    "BTC",
    "ETH",
    "BNB",
    "SOL",
    "XRP",
    "DOT",
    "SAND",
    "LUNA",
    "AVAX",
    "DOGE",
    "ADA",
    "FTM",
    "TRX",
    "MATIC",
]
ALIASES = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "SOL": "solana",
    "BNB": "bnb chain|binance smart chain|bsc",
    "DOT": "polkadot",
    "SAND": "the sandbox",
    "LUNA": "terra classic|lunc|terra luna|terra blockchain",
    "AVAX": "avalanche",
    "DOGE": "dogecoin",
    "ADA": "cardano",
    "FTM": "fantom|sonic blockchain",
    "TRX": "tron",
    "MATIC": "polygon|POL token",
    "XRP": "ripple",
    "LTC": "litecoin",
    "CHZ": "chiliz",
    "LINK": "chainlink",
    "SHIB": "shiba inu",
    "RUNE": "thorchain",
    "NEAR": "near protocol",
    "DYDX": "dydx",
    "PEPE": "pepe",
    "SUI": "sui",
    "WIF": "dogwifhat",
    "WLD": "worldcoin",
    "ZEC": "zcash",
    "ENA": "ethena",
}


def ranks():
    d = lake.scan("bn_spot_1d").collect().to_pandas()
    d["asset"] = d.inst_id.str[:-4]
    res = []
    for y in range(2021, 2026):
        f = d[(d.ts.dt.year <= y) & ~d.asset.isin(["BTC", "ETH"])]
        n = f.groupby("asset").size()
        r = (
            f[f.ts >= pd.Timestamp(f"{y}-10-03", tz="UTC")]
            .groupby("asset")
            .quote_volume.agg(["median", "count"])
        )
        r["days"] = n
        top = r[(r["count"] == 90) & (r.days >= 300)].sort_values(
            "median", ascending=False
        )
        if y == 2021:
            assert list(top.index[:12]) == PRIMARY[2:]
        res.extend(
            [
                {
                    "year": y + 1,
                    "rank": i + 1,
                    "asset": a,
                    "eligible": len(top),
                    "median": v["median"],
                    "days": int(v.days),
                }
                for i, (a, v) in enumerate(top[:12].iterrows())
            ]
        )
    pd.DataFrame(res).to_csv(OUT / "01-members.csv", index=False)


def screen():
    x = lake.scan("news_items").collect().to_pandas().sort_values(["known_at", "title"])
    x = x[
        (x.known_at.dt.year >= 2022)
        & (x.known_at < pd.Timestamp("2026-05-01", tz="UTC"))
    ]
    x = x[
        x.title.str.contains(
            r"halt|down\b|outage|offline|restart|stalled|suspend|hack|stolen|exploit|attack|drain|breach|compromis|delist|cease trad|frozen|freez|paused|stops?|shut|bug\b|minted|arrest|indicted|charged|collaps|bankrupt|insolven|sued|sues|liquidat|withdrawal|inflation|double.sp[end]+|停止|宕机|攻击|下架",
            case=False,
            na=False,
        )
    ]
    rows = []
    for a, pat in ALIASES.items():
        code = a if a not in ["NEAR", "LINK", "SAND", "DOT"] else "[$]" + a
        y = x[
            x.title.str.contains(
                r"(?<!\w)(?:" + code + "|(?i:" + pat + r"))(?!\w)", na=False
            )
        ]
        for r in y.itertuples():
            if (
                a == "LUNA"
                and str(r.known_at) > "2022-05-28"
                and not re.search("classic|lunc", r.title, re.IGNORECASE)
            ):
                continue
            rows.append([a, r.known_at, r.title, r.source, r.url])
    pd.DataFrame(rows, columns=["asset", "time", "title", "source", "url"]).to_csv(
        OUT / "02-screen.csv", index_label="id"
    )
    print(len(rows))


if __name__ == "__main__":
    ranks()
    screen()
    trials.record(
        "r25_transfer",
        variant="protocol",
        params={
            p.name: sha256(p.read_bytes()).hexdigest() for p in OUT.glob("0[012]-*")
        },
        metrics={},
        sample="in_sample",
    )

# Offline review of explicit mainnet incidents, core organization compromise,
# direct legal action and suspension. No price series used. Retain report times.
CASES = {
    "outage": [
        3034,
        3044,
        3078,
        3086,
        3146,
        3205,
        3303,
        3868,
        3976,
        4861,
        5258,
        5291,
        6143,
        6146,
        6225,
        6316,
    ],
    "attack": [3677, 4522, 4690],
    "legal": [3112, 4753, 6377, 6444],
    "suspension": [3875, 6157],
}


def freeze():
    x = pd.read_csv(OUT / "02-screen.csv").set_index("id")
    y = pd.concat([x.loc[v].assign(category=k) for k, v in CASES.items()]).sort_values(
        "time"
    )
    y["signal"] = pd.to_datetime(y.time, format="mixed", utc=True) + pd.Timedelta(
        minutes=30
    )
    y.to_csv(OUT / "03-local.csv")
    trials.record(
        "r25_transfer",
        variant="local",
        params={"file": sha256((OUT / "03-local.csv").read_bytes()).hexdigest()},
        metrics={"events": len(y)},
        sample="in_sample",
    )


if __name__ == "__main__":
    freeze()
