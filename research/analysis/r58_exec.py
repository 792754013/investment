"""短线：Lighter 上按持仓规则逐笔模拟。成交价 = 决策后 delay 毫秒起，别人同方向吃单的真实价格，按数量加权直到凑满 notional；5 秒内凑不满则余量按窗口内最差价。"""
import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from r54_sec import L, MK, ltr
from r56_long import O, c_, months
from lab import trials


class Tape:
    def __init__(s, coin, ms):
        s.t, s.p, s.q, s.c = {}, {}, {}, {}
        A = []
        for y, m in ms:
            a, b = datetime(y, m, 1, tzinfo=UTC), datetime(y + m // 12, m % 12 + 1, 1, tzinfo=UTC)
            A.append(ltr(coin, a, b))
        d = pl.concat(A)
        for sd in (True, False):
            z = d.filter(c_("is_maker_ask") == sd)
            s.t[sd], s.p[sd], s.q[sd] = z["timestamp"].to_numpy(), z["px"].to_numpy(), z["q"].to_numpy()

    def fill(s, buy, ms, notional):
        t, p, q = s.t[buy], s.p[buy], s.q[buy]
        i = np.searchsorted(t, ms); j = i; got = 0.0; val = 0.0
        while j < len(t) and t[j] - ms <= 60000 and got < notional:
            if t[j] - ms > 5000 and got > 0: break
            x = min(q[j], notional - got); got += x; val += x * p[j]; j += 1
        if got == 0: return np.nan
        if got < notional:
            w = p[i:j].max() if buy else p[i:j].min(); val += (notional - got) * w; got = notional
        return val / got


def signal(coin, folds, w=(1, 1, 1)):
    d = pl.concat([pl.read_parquet(O / f"pred_{coin}_{f}.parquet") for f in folds]).sort("s")
    # 各期限预测折算到 60 秒量级再平均
    x = (w[0] * d["p30"].to_numpy() * 2**0.5 + w[1] * d["p60"].to_numpy() + w[2] * d["p120"].to_numpy() / 2**0.5) / sum(w)
    return d["s"].to_numpy(), x


def run(coin, folds, ms, enter=1.0, exit_=0.0, hold=300, delay=1000, notional=2e4, tape=None, extra=0.0, sig=None):
    s, x = sig if sig is not None else signal(coin, folds)
    tape = tape or Tape(coin, ms)
    out = []; pos = 0
    for i in np.flatnonzero(np.abs(x) >= enter):
        if pos and s[i] < free: continue
        side = 1 if x[i] > 0 else -1
        j = i + 1
        while j < len(s) and s[j] - s[i] < hold and x[j] * side > exit_ and s[j] - s[j - 1] <= 20: j += 1
        if j >= len(s): break
        a = tape.fill(side > 0, (s[i] + 1) * 1000 + delay, notional); b = tape.fill(side < 0, (s[j] + 1) * 1000 + delay, notional)
        pos = 1; free = s[j] + 10
        if np.isfinite(a) and np.isfinite(b): out.append((s[i], s[j], side, x[i], (b / a - 1) * side * 1e4 - extra))
    return pl.DataFrame(out, schema=["s0", "s1", "side", "x", "net"], orient="row")


def summ(t, notional=2e4):
    if t.height < 5: return {"n": t.height}
    d = t.group_by(day=c_("s0") // 86400).agg(x=c_("net").sum())["x"]
    nd = (t["s0"].max() - t["s0"].min()) / 86400 + 1
    v = np.concatenate([d.to_numpy(), np.zeros(max(int(nd) - len(d), 0))])
    eq = np.cumsum(t["net"].to_numpy())
    return dict(n=t.height, per_day=round(t.height / nd, 1), net=round(float(t["net"].mean()), 2), med=round(float(t["net"].median()), 2), win=round(float((t["net"] > 0).mean()), 3), hold=round(float((t["s1"] - t["s0"]).mean())),
                t_day=round(float(v.mean() / v.std() * len(v)**0.5), 2), sr=round(float(v.mean() / v.std() * 365**0.5), 2), usd_yr=round(float(v.mean() * 365 * notional / 1e4)), dd_bp=round(float((np.maximum.accumulate(eq) - eq).max())), ex5=round(float(np.sort(v)[:-5].mean() * 365 * notional / 1e4)))


if __name__ == "__main__":
    coin = sys.argv[1]
    for folds, ms in ((["A"], months("2025-07", "2025-10")), (["B"], months("2025-11", "2025-12"))):
        T = Tape(coin, ms); sg = signal(coin, folds)
        print(coin, folds, "分位", np.round(np.quantile(np.abs(sg[1]), [.9, .97, .99, .997, .999]), 2))
        for en in (0.5, 1, 1.5, 2, 3, 5):
            for ho, ex in ((60, 0), (300, 0), (900, 0)):
                r = summ(run(coin, folds, ms, en, ex, ho, tape=T, sig=sg)); print(folds, en, ho, r, flush=True)
                trials.record("r51_short", variant=f"exec_{coin}_{folds[0]}", sample="in_sample", params={"enter": en, "hold": ho, "exit": ex}, metrics=r)
