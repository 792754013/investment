"""短线：第二层。第一层预测 + Lighter 基差、买卖流 → 岭回归，目标为 Lighter 可成交中间价未来 60 秒变动。
滚动：预测某月时只用之前的 Lighter 月份（首月用 2025-07 训练）。输出 x（bp）供 r58 使用。"""
import sys

import numpy as np
import polars as pl

from r55_secml import load
from r56_long import O, c_

CUT = {"A": ["2025-07", "2025-08", "2025-09", "2025-10"], "B": ["2025-11", "2025-12"], "C": ["2026-01", "2026-02", "2026-03", "2026-04"], "D": [f"2026-{m:02d}" for m in range(5, 12)]}


def table(coin, fold, extra=None):
    d = load(coin, CUT[fold])
    d = d.with_columns(bs=(c_("lpx") / c_("px")).log() * 1e4, lsv=2 * c_("lbq") - c_("lv"), ll=c_("lpx").log() * 1e4)
    d = d.with_columns(**{f"bs{n}": (c_("bs") - c_("bs").rolling_mean(n)).clip(-20, 20) for n in (60, 600, 3600)},
                       **{f"lf{n}": c_("lsv").rolling_sum(n) / c_("lv").rolling_sum(n).clip(1) for n in (10, 60, 300)},
                       m=(c_("fb1000").fill_nan(None).log() + c_("fs1000").fill_nan(None).log()) * 5e3)
    d = d.with_columns(Y=c_("m").shift(-60) - c_("m")).filter(c_("s") % 10 == 0)
    p = pl.read_parquet(O / f"pred_{coin}_{fold}.parquet").with_columns(vb=c_("vol") * 60**0.5 * 1e4)
    d = d.join(p, on="s").with_columns([(c_(k) * c_("vb")).alias(k) for k in ("lf10", "lf60", "lf300")])
    if extra is not None:
        d = d.join(extra, on="s", how="left")
    return d


G = ["p30", "p60", "p120", "bs60", "bs600", "bs3600", "lf10", "lf60", "lf300"]


def fit(t, G=G, lam=50):
    t = t.select(*G, "Y", "vb").drop_nulls().filter(pl.all_horizontal(pl.all().is_finite()))
    w = 1 / t["vb"].to_numpy(); X = t.select(G).to_numpy() * w[:, None]; y = np.clip(t["Y"].to_numpy() * w, -5, 5)
    sc = X.std(0) + 1e-9; X = X / sc
    return np.linalg.solve(X.T @ X + lam * np.eye(len(G)), X.T @ y) / sc


def app(t, b, G=G):
    return np.nan_to_num(t.select(G).fill_null(0).to_numpy()) @ b


if __name__ == "__main__":
    from r58_exec import Tape, run, summ
    from lab import trials
    coin = sys.argv[1]
    A, B = table(coin, "A"), table(coin, "B")
    mo = pl.from_epoch(A["s"]).dt.month()
    out = {}
    X = [A.filter(mo == 7).height * [np.nan]]
    for m in (8, 9, 10):
        b = fit(A.filter(mo < m)); X.append(app(A.filter(mo == m), b))
    xa = np.nan_to_num(np.concatenate(X)); b = fit(A); xb = app(B, b)
    print(coin, dict(zip(G, np.round(b, 3))))
    for nm, T_, x, ms in (("A(8-10月)", A, xa, [(2025, m) for m in (7, 8, 9, 10)]), ("B", B, xb, [(2025, 11), (2025, 12)])):
        y = T_["Y"].to_numpy(); k = np.isfinite(y) & (x != 0)
        print(nm, "IC 叠加", round(np.corrcoef(x[k], y[k])[0, 1], 4), "原始", round(np.corrcoef(T_["p60"].to_numpy()[k], y[k])[0, 1], 4))
        tp = Tape(coin, ms); s = T_["s"].to_numpy()
        for en in (0.75, 1, 1.5, 2, 3):
            for ho in (60, 300):
                r = summ(run(coin, None, None, en, 0, ho, tape=tp, sig=(s, x))); print("  ", nm, en, ho, r, flush=True)
                trials.record("r51_short", variant=f"stack_{coin}_{nm}", sample="in_sample", params={"enter": en, "hold": ho}, metrics=r)
