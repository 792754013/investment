"""Paired sample tests for every registered comparison, no asset resampling."""

from hashlib import sha256

import numpy as np
import pandas as pd
from lab import trials
from r25_transfer import OUT, PORT, PRIMARY, ROOT


def inference(x):
    n, k = x.shape
    rng = np.random.default_rng(2501)
    R = 10000
    L = 30
    q, r = divmod(n, L)
    c = np.vstack([np.zeros(k), np.cumsum(np.vstack([x, x[:L]]), axis=0)])
    blocks = c[L : L + n] - c[:n]
    rest = c[r : r + n] - c[:n]
    starts = rng.integers(n, size=(R, q + 1))
    sim = (blocks[starts[:, :-1]].sum(axis=1) + rest[starts[:, -1]]) * 365.25 / n
    est = x.to_numpy().mean(axis=0) * 365.25
    lo, hi = np.quantile(sim, [0.025, 0.975], axis=0)
    p = (1 + ((sim - est) >= est).sum(axis=0)) / (R + 1)
    ix = np.argsort(p)
    holm = np.minimum(1, np.maximum.accumulate(p[ix] * (k - np.arange(k))))[
        np.argsort(ix)
    ]
    return pd.DataFrame(
        {
            "log_per_year": est,
            "lo": lo,
            "hi": hi,
            "p": p,
            "holm": holm,
            "pass": (lo > 0) & (holm < 0.05),
        },
        index=x.columns,
    )


def main():
    data = pd.read_csv(OUT / "06-main.csv")
    nav = np.load(ROOT / "06-main.npz")["paths"]
    np.testing.assert_allclose(nav[:, -1], data.final)
    dates = pd.date_range("2022-01-01", periods=1581)
    log = np.diff(np.log(nav), axis=1)
    idx = {(x.tag, x.label, x.mode): x.id for x in data.itertuples()}

    def path(tag, a, m):
        return log[idx[tag, a, m]]

    effects = {}
    for m, b in [("B", "H"), ("C", "B"), ("D", "C")]:
        effects["avg_" + m + b] = np.mean(
            [path("single", a, m) - path("single", a, b) for a in PRIMARY[2:]], axis=0
        )
    for tag, labels in [
        ("core", list(PORT)[1:]),
        ("scale", ["M4", "M6", "M10", "M14", "Dyn"]),
    ]:
        for a in labels:
            effects[tag + "_" + a] = path(tag, a, "D") - path("core", "G0", "D")
    x = pd.DataFrame(effects, index=dates)
    stats = inference(x)
    stats.to_csv(OUT / "10-stats.csv", index_label="test")
    print(stats.round(4).to_string())
    trials.record(
        "r27_transfer",
        variant="paired",
        params={"family": len(effects), "seed": 2501, "block": 30, "draws": 10000},
        metrics={"passes": int(stats["pass"].sum())},
        sample="in_sample",
    )
    annual = []
    roll = []
    for y in range(2022, 2027):
        mask = dates.year == y
        values = log[:, mask].sum(axis=1)
        for z, r in zip(data.itertuples(), values, strict=True):
            annual.append(
                [
                    z.id,
                    z.tag,
                    z.label,
                    z.mode,
                    y,
                    mask.sum(),
                    np.expm1(r),
                    np.expm1(log[z.id].sum() - r),
                ]
            )
    pd.DataFrame(
        annual,
        columns=[
            "id",
            "tag",
            "label",
            "mode",
            "year",
            "days",
            "return",
            "without_year",
        ],
    ).to_csv(OUT / "11-years.csv", index=False)
    for tag, a, m in idx:
        if m not in ["B", "C", "D"]:
            continue
        pairs = [(tag, a, {"B": "H", "C": "B", "D": "C"}[m])]
        if m == "D" and tag in ["core", "scale"] and a != "G0":
            pairs.append(("core", "G0", "D"))
        for ref in pairs:
            left = path(tag, a, m)
            right = path(*ref)
            for date in pd.date_range("2022-01-01", "2025-04-01", freq="QS"):
                mask = (dates >= date) & (dates < date + pd.DateOffset(years=1))
                roll.append(
                    [
                        tag,
                        a,
                        m,
                        ref[1],
                        ref[2],
                        date,
                        np.expm1(left[mask].sum()),
                        np.expm1(right[mask].sum()),
                    ]
                )
    pd.DataFrame(
        roll, columns=["tag", "label", "mode", "ref", "base", "start", "ret", "control"]
    ).to_csv(OUT / "12-rolling.csv", index=False)
    annual = x.groupby(x.index.year).sum()
    diff = pd.DataFrame(
        {"best_year": annual.idxmax(), "remaining_log": annual.sum() - annual.max()}
    )
    diff.to_csv(OUT / "13-exclude.csv", index_label="test")
    main = data[
        data.tag.isin(["core", "single", "scale"]) & data["mode"].isin(["B", "C", "D"])
    ]
    pd.DataFrame(
        nav[main.id].T,
        index=pd.date_range("2022-01-01", periods=1582),
        columns=[f"{t.tag}_{t.label}_{t.mode}" for t in main.itertuples()],
    ).to_csv(OUT / "14-nav.csv", index_label="utc", float_format="%.6f")


def audit():
    data = pd.read_csv(OUT / "08-all.csv")
    paths = np.load(ROOT / "08-all.npz")["paths"]
    assert len(data) == len(paths)
    for period, g in data.groupby("period"):
        nav = paths[g.id]
        nav = nav[:, ~np.isnan(nav[0])]
        assert np.isfinite(nav).all()
        np.testing.assert_allclose(nav[:, -1], g.final)
        np.testing.assert_allclose(
            (nav[:, -1] / 200000) ** (365.25 / (nav.shape[1] - 1)) - 1, g.cagr
        )
    main = data[data.tag.isin(["core", "single"])]

    def summary(f, label):
        r = f.pivot(
            index=["label", "h", "cost", "setting"], columns="mode", values="final"
        )
        r["timing"] = r.C - r.B
        r["news"] = r.D - r.C
        r = r.reset_index()
        ref = r[r.label == "G0"].set_index(["h", "cost", "setting"]).D
        r["vsG0"] = r.D - r.set_index(["h", "cost", "setting"]).index.map(ref).astype(
            float
        )
        r["type"] = label
        return r

    t = summary(pd.concat([main, data[data.tag == "clock"]]), "clock")
    p = summary(data[data.tag == "param"], "param")
    c = summary(data[data.tag == "cost"], "cost")
    out = pd.concat([t, p, c])
    out.to_csv(OUT / "15-sensitivity.csv", index=False)
    for k in ["clock", "param", "cost"]:
        s = (
            out[out.type == k]
            .groupby("label")[["timing", "news", "vsG0"]]
            .agg(lambda y: int((y > 0).sum()))
        )
        print(k, s.loc[["G0", "G7", "G8", "G1", "M14"]])
    trials.record(
        "r27_transfer",
        variant="audit",
        params={"digest": sha256((OUT / "08-all.csv").read_bytes()).hexdigest()},
        metrics={"replays": len(data)},
        sample="in_sample",
    )


if __name__ == "__main__":
    main()
    audit()
