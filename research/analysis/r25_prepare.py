"""Per-asset clocks and validated pre-seal quotes."""

import numpy as np
import pandas as pd
import polars as pl
from lab import lake
from lab.paths import data_root
from r19_signals import exits
from r25_events import ALIASES, OUT, PRIMARY

ROOT = data_root() / "research/r25"
ROOT.mkdir(exist_ok=True, parents=True)
START = pd.Timestamp("2022-01-01", tz="UTC")
END = 1581 * 1440
SWAP = {"FTM": "S", "MATIC": "POL", "LUNA": "LUNC"}


def stamp(t):
    return (pd.Timestamp(t) - START).total_seconds() / 60


def names(a):
    return [a, SWAP[a]] if a in SWAP else [a]


def clean(df, a):
    if a == "LUNA":
        df = df.filter(
            (pl.col("asset") != "LUNA")
            | (pl.col("ts") < pd.Timestamp("2022-05-28", tz="UTC"))
        )
    if a in SWAP:
        # Switch once, at successor listing or the final old quote, whichever occurs first.
        new = df.filter(pl.col("asset") == SWAP[a])
        if len(new):
            df = df.filter(
                (pl.col("asset") == SWAP[a]) | (pl.col("ts") < new["ts"].min())
            )
    return df.sort("ts")


def events():
    sy = pd.read_csv(OUT.parent / "news-audit/P3-signals.csv").query("group=='G'")
    loc = pd.read_csv(OUT / "03-local.csv")
    assert len(sy) == 22
    z = lake.scan("transfer_z").collect()
    rows = []
    for a in ALIASES:
        if a in ["BTC", "ETH"]:
            first, last = exits()[a]
            n = -1
        else:
            f = clean(z.filter(pl.col("asset").is_in(names(a))), a).to_pandas()
            s = (f.vol - 2 * f.buy).set_axis(f.ts).sort_index()
            assert s.index.is_unique
            x = s.rolling("24h", min_periods=20).sum().dropna()
            g = x.groupby(x.index.hour)
            y = g.transform(
                lambda u: (
                    (u - u.shift().rolling(30, min_periods=20).mean())
                    / u.shift().rolling(30, min_periods=20).std()
                )
            )
            y = y.dropna()
            n = len(y)
            idx = ((y.index - START).total_seconds() / 60).to_numpy(int) + 60
            good = (np.convolve((y < 0).astype(int), np.ones(24), "valid") == 24) & (
                idx[23:] - idx[:-23] == 1380
            )
            first, last = idx[:-23][good], idx[23:][good]
        for kind, group in [("system", sy), ("local", loc[loc.asset == a])]:
            for ev in group.itertuples():
                t = stamp(ev.signal)
                j = np.searchsorted(first, t)
                rows.append(
                    [
                        a,
                        kind,
                        ev.id,
                        ev.signal,
                        int(t) + 1,
                        int(last[j] + 1) if j < len(last) else END,
                        n,
                    ]
                )
    pd.DataFrame(
        rows, columns=["asset", "kind", "id", "signal", "start", "stop", "valid_z"]
    ).to_csv(OUT / "04-windows.csv", index=False)


def build():
    events()
    rows = []
    for venue in ["BN", "OK"]:
        for a in list(ALIASES) if venue == "BN" else PRIMARY:
            if a in ["BTC", "ETH"]:
                raw = (
                    ["timing_early_1m", "news_spot_1m"]
                    if venue == "BN"
                    else ["timing_okx_1m"]
                )
                frames = [
                    lake.scan(k)
                    .filter(pl.col("inst_id") == a + "USDT")
                    .select("ts", "open", "close", asset=pl.lit(a))
                    .collect()
                    for k in raw
                ]
                d = pl.concat(frames).sort("ts")
            else:
                k = "transfer_spot" if venue == "BN" else "transfer_okx"
                d = clean(
                    lake.scan(k).filter(pl.col("asset").is_in(names(a))).collect(), a
                )
            t = (
                ((d["ts"] - START.to_pydatetime()).dt.total_minutes())
                .to_numpy()
                .astype("i4")
            )
            assert (
                np.all(np.diff(t) > 0)
                and t[-1] < END
                and d["open"].min() > 0
                and d["close"].min() > 0
            )
            gap = int(np.max(np.diff(t)) - 1)
            vol = d["vol"].to_numpy() if "vol" in d.columns else np.full(len(t), np.inf)
            if a in ["BTC", "ETH"] and venue == "BN":
                extra = (
                    lake.scan("transfer_spot")
                    .filter(pl.col("asset") == a)
                    .sort("ts")
                    .collect()
                )
                assert extra["ts"].equals(d.filter(pl.col("ts") >= START)["ts"])
                vol[t >= 0] = extra["vol"].to_numpy()
            rows.append(
                [venue, a, d["ts"][0], d["ts"][-1], len(t), gap, int((vol == 0).sum())]
            )
            np.savez(
                ROOT / f"{venue}{a}.npz",
                t=t,
                op=d["open"].to_numpy(),
                cl=d["close"].to_numpy(),
                vol=vol.astype("f4"),
            )
            print(venue, a, len(d), gap, flush=True)
    pd.DataFrame(
        rows,
        columns=[
            "venue",
            "asset",
            "start",
            "end",
            "rows",
            "longest_gap_min",
            "zero_volume",
        ],
    ).to_csv(OUT / "05-quotes.csv", index=False)


if __name__ == "__main__":
    build()
