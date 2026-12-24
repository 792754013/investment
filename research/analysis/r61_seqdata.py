"""短线：深度学习输入。BTC+ETH 每秒通道矩阵 → ~/lab-data/short/seq_{年月}.npy（float16，[秒, 通道]）与标签。用法：r61_seqdata.py 2024-01 2025-12"""
import sys
from datetime import UTC, datetime

import numpy as np

from r56_long import O, c_, grid, months


def one(y, m, sealed=False):
    f = O / f"seq_{y}-{m:02d}.npy"
    if f.exists(): return
    a, b = datetime(y, m, 1, tzinfo=UTC), datetime(y + m // 12, m % 12 + 1, 1, tzinfo=UTC)
    ch = []; lab = []
    for c in ("BTC", "ETH"):
        g = grid(c, a, b, sealed); lc = c_("px").log()
        g = g.with_columns(r=lc.diff().fill_null(0), l=lc).with_columns(vol=(c_("r") ** 2).rolling_mean(3600, min_samples=600).sqrt().clip(3e-6), vm=c_("v").rolling_mean(3600, min_samples=600).clip(1), nm=c_("nt").rolling_mean(3600, min_samples=600).clip(.01))
        g = g.with_columns(vol10=(c_("r") ** 2).rolling_mean(600, min_samples=100).sqrt().clip(3e-6))
        e = g.select(*[x.alias(f"k{i}") for i, x in enumerate([(c_("r") / c_("vol")).clip(-20, 20), ((c_("hi") / c_("lo") - 1) / c_("vol")).clip(0, 40), ((2 * c_("bq") - c_("v")) / c_("vm")).clip(-1e3, 1e3), (c_("v") / c_("vm")).log1p(), (c_("nt") / c_("nm")).log1p(), (c_("mx") / c_("vm")).log1p(),
                     ((c_("l") - c_("l").rolling_mean(600, min_samples=1)) / c_("vol") / 25).clip(-20, 20), ((c_("l") - c_("l").rolling_mean(3600, min_samples=1)) / c_("vol") / 60).clip(-20, 20), (c_("vol10") / c_("vol")).log(), (c_("vol").log() + 9)])]).to_numpy().astype("f4")
        e[:, 2] = np.sign(e[:, 2]) * np.log1p(np.abs(e[:, 2])); ch.append(np.nan_to_num(e).astype("f2"))
        l = g["l"].to_numpy(); n = len(l); Y = np.full((n, 3), np.nan, "f4")
        for i, h in enumerate((30, 60, 120)): Y[:n - h - 1, i] = l[h + 1:] - np.roll(l, -1)[:n - h - 1]
        lab.append(np.column_stack([Y, g["vol10"].to_numpy(), g["vol"].to_numpy()]).astype("f4"))
    s0 = int(a.timestamp()) - 7300; n = int(b.timestamp()) - s0
    np.save(f, np.concatenate(ch, 1)[:n]); np.save(O / f"seqy_{y}-{m:02d}.npy", np.stack(lab, 1)[:n]); print(y, m, n, flush=True)


if __name__ == "__main__":
    for y, m in months(sys.argv[1], sys.argv[2]): one(y, m, len(sys.argv) > 3)
