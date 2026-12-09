"""OPP-007 日内踩踏减仓开关，第 0 步：完美减仓的上限（docs/research/OPP007-crash-overlay-step0-plan.md，看结果前写定）。

触发：第 t 天日内最低价 ≤ 前收 × (1 − d)，当天持有该币。触发价卖出（再扣 slip 滑点和 0.1% 成本），砍到 f 倍，
保持 k 天，第 t+k−1 天收盘按 B0 目标仓位买回。两种版本：全部触发 / 完美选择（只取砍了有利的事件，上限）。
只用样本内（bn_spot_1d，2018-05-04～2026-04-30）。

用法：uv run python research/analysis/r10_crash_overlay.py
"""

import itertools
import json

import numpy as np
import pandas as pd

from lab import trials
from lab.paths import data_root
from r09_trend_families import BAND, COST, MAJ, START, ens8, execute, load_prices, size, stats

EXPERIMENT = "r10_crash_overlay"
OUT = data_root() / "research" / "r10_crash_overlay"
CAPITAL = 300_000
DS, KS, FS = (0.03, 0.05, 0.08, 0.10, 0.15), (1, 2, 3), (0.0, 0.5)


def b0_positions(W: pd.DataFrame, R: pd.DataFrame) -> np.ndarray:
    """复现 r09.execute（lag=1，绝对阈值）的逐日持仓。"""
    w, r = W.reindex(R.index).fillna(0.0).to_numpy(), R.to_numpy()
    alive = ~np.isnan(r)
    T, N = w.shape
    pos, cur = np.zeros((T, N)), np.zeros(N)
    for t in range(T):
        if t >= 1:
            tgt = w[t - 1] * alive[t]
            ch = (np.abs(tgt - cur) >= BAND) | ((tgt == 0) & (cur != 0)) | ~alive[t]
            cur = np.where(ch, tgt, cur)
        pos[t] = cur
    return pos


def overlay(C, L, R, pos, d, k, f, slip, oracle):
    """返回（叠加后的逐日组合收益与 B0 的差，事件列表）。"""
    c, lo, r = C.to_numpy(), L.to_numpy(), np.nan_to_num(R.to_numpy())
    T, N = pos.shape
    prev = np.vstack([np.zeros(N), pos[:-1]])
    b0_day = prev * r - np.abs(pos - prev) * COST
    diff, events = np.zeros(T), []
    for i in range(N):
        t = 1
        while t < T:
            h = prev[t, i]
            x = c[t - 1, i] * (1 - d)
            if not (h > 0 and np.isfinite(lo[t, i]) and lo[t, i] <= x):
                t += 1
                continue
            end = min(t + k - 1, T - 1)
            new_pos = lambda s: pos[s, i] if s == end else f * pos[s, i]  # noqa: E731
            xr = x * (1 - slip) / c[t - 1, i] - 1
            ov = np.zeros(end - t + 1)
            ov[0] = f * h * r[t, i] + (1 - f) * h * xr - (1 - f) * h * COST - abs(new_pos(t) - f * h) * COST
            for j, s in enumerate(range(t + 1, end + 1), start=1):
                ov[j] = f * pos[s - 1, i] * r[s, i] - abs(new_pos(s) - new_pos(s - 1)) * COST
            g = ov - b0_day[t:end + 1, i]
            if oracle and g.sum() <= 0:
                t += 1
                continue
            diff[t:end + 1] += g
            events.append({"day": C.index[t].date().isoformat(), "coin": C.columns[i], "gain": float(g.sum()),
                           "day_ret": float(r[t, i]), "held": float(h)})
            t = end + 1
    return pd.Series(diff, index=C.index), events


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    P = load_prices()
    C, L = P["close"][MAJ], P["low"][MAJ]
    R = C / C.shift() - 1
    W = size(ens8(C), R, 0.5)
    pos = b0_positions(W, R)
    prev = np.vstack([np.zeros(2), pos[:-1]])
    b0 = pd.Series((prev * np.nan_to_num(R.to_numpy())).sum(1) - np.abs(pos - prev).sum(1) * COST, index=C.index)
    ref = execute(W, R)
    assert np.allclose(b0.to_numpy(), ref.to_numpy()), "B0 复现与 r09.execute 不一致"
    b0 = b0[b0.index >= START]
    s0 = stats(b0)
    print("B0", s0, flush=True)
    trials.record(EXPERIMENT, variant="b0_ref", sample="in_sample", params={}, metrics=s0, note="第 0 步 B0 基准复现")

    rows, ev_store = [], {}
    grid = [(d, k, f, 0.005) for d, k, f in itertools.product(DS, KS, FS)] + \
           [(d, k, 0.0, 0.01) for d, k in itertools.product(DS, KS)]
    for (d, k, f, slip), oracle in itertools.product(grid, (False, True)):
        diff, ev = overlay(C, L, R, pos, d, k, f, slip, oracle)
        p = b0 + diff[diff.index >= START]
        st = stats(p)
        ev = [e for e in ev if pd.Timestamp(e["day"], tz="UTC") >= START]
        gains = sorted((e["gain"] for e in ev), reverse=True)
        row = {"d": d, "k": k, "f": f, "slip": slip, "mode": "oracle" if oracle else "all",
               "cagr": st["cagr"], "max_dd": st["max_dd"], "sharpe": st["sharpe"],
               "d_cagr": round(st["cagr"] - s0["cagr"], 4), "d_dd": round(s0["max_dd"] - st["max_dd"], 4),
               "rmb_per_year": round((st["cagr"] - s0["cagr"]) * CAPITAL), "n_events": len(ev),
               "n_helpful": sum(g > 0 for g in gains)}
        if oracle:  # 去掉贡献最大的 2 次
            top = sorted(ev, key=lambda e: -e["gain"])[:2]
            drop = diff.copy()
            for e in top:
                d2, _ = overlay(C[[e["coin"]]], L[[e["coin"]]], R[[e["coin"]]],
                                pos[:, [MAJ.index(e["coin"])]], d, k, f, slip, True)
                # 只撤掉这一次事件的窗口
                t0 = C.index.get_loc(pd.Timestamp(e["day"], tz="UTC"))
                end = min(t0 + k - 1, len(C) - 1)
                drop.iloc[t0:end + 1] -= d2.iloc[t0:end + 1]
            st2 = stats(b0 + drop[drop.index >= START])
            row["rmb_drop_top2"] = round((st2["cagr"] - s0["cagr"]) * CAPITAL)
            ev_store[f"{d}_{k}_{f}_{slip}"] = ev
        rows.append(row)
        trials.record(EXPERIMENT, variant=f"d{d}_k{k}_f{f}_s{slip}_{row['mode']}", sample="in_sample",
                      params={"d": d, "k": k, "f": f, "slip": slip, "mode": row["mode"]},
                      metrics={kk: row[kk] for kk in row if kk not in ("d", "k", "f", "slip", "mode")},
                      note="OPP-007 踩踏减仓第 0 步上限")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "grid.csv", index=False)
    (OUT / "oracle_events.json").write_text(json.dumps(ev_store, ensure_ascii=False, indent=1))
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
