"""NEWS 线执行层回测（docs/research/NEWS-G1-criteria.md，用户 2026-12-09 确认）。

新闻规则：r12（规则方案 v2，S 组事件线）。市场条件：最近 60 分钟主动净卖出额相对过去 30 天同一时段的 z 值。
本文件在跑出任何收益之前冻结，sha256 记入 trials（variant=freeze）；之后不得为了结果修改。

  uv run python research/analysis/r17_news_exec.py min1     # 生成 1 分钟线和 5 分钟 z 值缓存（不算收益）
  uv run python research/analysis/r17_news_exec.py cv       # 交叉验证段（2022-01～2025-06）：G1 第 1～5 条
  uv run python research/analysis/r17_news_exec.py test     # 测试段：只有交叉验证段全部通过才允许跑（G1 第 6 条）

已知近似（写在这里，报告里照抄）：
  - "过去 30 天同一时段"按同一时段之前 30 个有数据的交易日计（数据缺口时略长于 30 个日历日），少于 20 个不算 z；
  - 同一币多条线重叠时取并集，仓位取重叠线里最大的权重（BTC 独占线 1、两币线各 0.5）；
  - 影子出场（卖压回到常态）在交易区间上事后截断，不重放之后的再进场机会；
  - 区间到 2026-04-30 数据末尾仍未出场的，按最后一分钟平仓，标记 censored。
"""

import hashlib
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from lab import lake, trials
from lab.costs import TAKER
from lab.paths import data_root

OUT = data_root() / "research" / "r17_news_exec"
EV = data_root() / "research" / "r12_news_events"
G1 = Path(__file__).resolve().parents[2] / "docs" / "research" / "NEWS-G1-criteria.md"
ASSETS = {"BTC": "BTC-USDT-SWAP", "ETH": "ETH-USDT-SWAP"}
DELAY = timedelta(minutes=30)
SLIP = 0.0020                 # 单边滑点：悲观值 0.10%，事件期间加倍
NOTIONAL = 300_000            # 元
GRID_K, GRID_N, GRID_X = (2, 3, 4), (3, 7, 14), (0.10, 0.50)
MAIN = {"k": 3, "N": 7, "X": 0.50, "entry": "A"}
CV = (datetime(2022, 1, 1, tzinfo=timezone.utc), datetime(2025, 7, 1, tzinfo=timezone.utc))
TEST = (datetime(2025, 7, 1, tzinfo=timezone.utc), datetime(2026, 5, 1, tzinfo=timezone.utc))
SHIFTS_H = (-1, 1, 3)
N_PLACEBO = 2000
MIN = np.timedelta64(1, "m")
INF = np.datetime64("2100-01-01", "ns")


def ns(t) -> np.datetime64:
    return np.datetime64(t.replace(tzinfo=None) if isinstance(t, datetime) else t, "ns")


# ---------------- 行情缓存 ----------------

def cmd_min1():
    OUT.mkdir(parents=True, exist_ok=True)
    for a, inst in ASSETS.items():
        parts = []
        d = date(2022, 1, 1)
        while d < date(2026, 5, 1):
            e = date(d.year + d.month // 12, d.month % 12 + 1, 1)
            lo, hi = datetime(d.year, d.month, 1, tzinfo=timezone.utc), datetime(e.year, e.month, 1, tzinfo=timezone.utc)
            parts.append(lake.scan("bn_swap_1s").filter((pl.col("inst_id") == inst) & (pl.col("ts") >= lo) & (pl.col("ts") < hi))
                         .with_columns(pl.col("ts").dt.truncate("1m").alias("m"))
                         .group_by("m").agg(pl.col("open").sort_by("ts").first(),
                                            (pl.col("vol_quote") - 2 * pl.col("buy_quote")).sum().alias("net_sell"))
                         .collect())
            d = e
        m1 = pl.concat(parts).sort("m")
        # 每分钟：截至该分钟收盘的 60 分钟净卖出；只取整 5 分钟的点；和之前 30 个交易日同一时段比
        roll = m1.rolling(index_column="m", period="60m").agg(pl.col("net_sell").sum().alias("x"))
        g = (m1.select("m").with_columns(roll["x"]).filter(pl.col("m").dt.minute() % 5 == 4)
             .with_columns(pl.col("m").dt.time().alias("slot")).sort("slot", "m")
             .with_columns(pl.col("x").shift(1).rolling_mean(30, min_samples=20).over("slot").alias("mu"),
                           pl.col("x").shift(1).rolling_std(30, min_samples=20).over("slot").alias("sd"))
             .with_columns(((pl.col("x") - pl.col("mu")) / pl.col("sd")).alias("z"),
                           (pl.col("m") + pl.duration(minutes=1)).alias("t_known"))   # 该分钟收盘后才知道
             .sort("m").select("t_known", "z"))
        m1.select("m", "open").write_parquet(OUT / f"min1_{a}.parquet")
        g.write_parquet(OUT / f"z_{a}.parquet")
        print(a, m1.height, "分钟", g.height, "个 z 点", m1["m"].min(), m1["m"].max())


class Market:
    def __init__(self):
        self.m, self.o, self.zt, self.zv, self.ft, self.fc = {}, {}, {}, {}, {}, {}
        for a, inst in ASSETS.items():
            m1 = pl.read_parquet(OUT / f"min1_{a}.parquet")
            z = pl.read_parquet(OUT / f"z_{a}.parquet").drop_nulls()
            self.m[a] = m1["m"].dt.replace_time_zone(None).to_numpy().astype("datetime64[ns]")
            self.o[a] = m1["open"].to_numpy()
            self.zt[a] = z["t_known"].dt.replace_time_zone(None).to_numpy().astype("datetime64[ns]")
            self.zv[a] = z["z"].to_numpy()
            f = lake.scan("okx_funding").filter(pl.col("inst_id") == inst).sort("ts").collect()
            self.ft[a] = f["ts"].dt.replace_time_zone(None).to_numpy().astype("datetime64[ns]")
            self.fc[a] = np.concatenate([[0.0], np.cumsum(f["funding_rate"].to_numpy())])
        self.end = min(x[-1] for x in self.m.values())

    def price_idx(self, a, t):
        return int(np.searchsorted(self.m[a], t, side="left"))

    def first_z(self, a, k, lo, hi):
        """[lo, hi) 内第一个 z ≥ k 的可知时间；没有返回 None。"""
        i, j = np.searchsorted(self.zt[a], lo), np.searchsorted(self.zt[a], hi)
        hit = np.nonzero(self.zv[a][i:j] >= k)[0]
        return self.zt[a][i + hit[0]] if hit.size else None

    def shadow_exit(self, a, entry, exit_):
        """进场满 1 小时后，z 连续 6 次 < 0 的时间（影子出场）。"""
        i, j = np.searchsorted(self.zt[a], entry + np.timedelta64(1, "h")), np.searchsorted(self.zt[a], exit_)
        neg = self.zv[a][i:j] < 0
        run = 0
        for n, v in enumerate(neg):
            run = run + 1 if v else 0
            if run == 6:
                return self.zt[a][i + n]
        return exit_

    def funding(self, a, t0, t1):
        i, j = np.searchsorted(self.ft[a], t0, side="right"), np.searchsorted(self.ft[a], t1, side="right")
        return float(self.fc[a][j] - self.fc[a][i])


# ---------------- 事件 ----------------

def load_events(shift_h=0):
    t = pl.read_parquet(EV / "threads.parquet").filter(
        (pl.col("group") == "S") & (pl.col("first") >= CV[0]) & (pl.col("first") < TEST[1]))
    u = pl.read_parquet(EV / "updates.parquet").join(t.select(pl.col("id").alias("thread"), "entity"), on="thread")
    spot = (lake.scan("bn_spot_1d").filter(pl.col("inst_id") == "BTCUSDT").select("ts", "quote_volume").collect()
            .sort("ts").with_columns(pl.col("quote_volume").shift(1).rolling_mean(30, min_samples=20).alias("adv"),
                                     pl.col("ts").dt.date().alias("d")))
    u = (u.with_columns(pl.col("known_at").dt.date().alias("d")).join(spot.select("d", "adv"), on="d", how="left")
         .with_columns((pl.col("known_at") + DELAY + pl.duration(hours=shift_h)).alias("t"))
         .sort("thread", "t"))
    events = {}
    for th, g in u.group_by("thread", maintain_order=True):
        ent = g["entity"][0]
        assets = {"BTC": ["BTC"], "ETH": ["ETH"]}.get(ent, ["BTC", "ETH"])
        rows = [{"t": ns(r["t"]), "subst": r["subst"], "reverse": r["reverse"], "esc": bool(r["escalation"]),
                 "hc": bool(r["high_conf"]), "hack_scale": (r["amount"] / r["adv"]) if r["fact"] == "hack" and r["amount"]
                 and r["adv"] else None, "title": r["title"]} for r in g.iter_rows(named=True)]
        events[th[0]] = {"assets": assets, "w": 1.0 if len(assets) == 1 else 0.5, "rows": rows, "entity": ent}
    return events


# ---------------- 状态机 ----------------

def run_thread(rows, a, mk, k, N, X, entry):
    """一条事件线在一个币上的交易区间：[(进场时间, 出场时间, 进场原因, 出场原因)]。"""
    idle = np.timedelta64(N, "D")
    out, pos, armed, last_sub = [], None, None, None   # pos=(t, 原因)；armed=(t, 原因)
    for e in rows + [{"t": mk.end, "sentinel": True}]:
        deadline = last_sub + idle if last_sub is not None else INF
        gap_end = min(e["t"], deadline)
        if pos is None and armed is not None:
            hit = mk.first_z(a, k, armed[0], gap_end)
            if hit is not None:
                pos, armed = (hit, armed[1] + "+卖压"), None
            elif deadline <= e["t"]:
                armed = None
        if pos is not None and deadline <= e["t"]:
            out.append((pos[0], deadline, pos[1], f"{N}天无实质消息"))
            pos = None
        if e.get("sentinel"):
            if pos is not None:
                out.append((pos[0], mk.end, pos[1], "数据末尾"))
            break
        if e["reverse"] or e["subst"] >= 1:
            last_sub = e["t"]
        if e["reverse"]:
            if pos is not None:
                out.append((pos[0], e["t"], pos[1], f"反向信号:{e['reverse']}"))
                pos = None
            armed = None
            continue
        direct = e["hc"] or (e["hack_scale"] is not None and e["hack_scale"] >= X)
        if pos is None and direct:
            if entry == "A":
                pos, armed = (e["t"], "直接执行"), None
            else:
                armed = (e["t"], "直接执行")
        elif pos is None and e["esc"] and armed is None:
            armed = (e["t"], "升级")
    return out


def trades(events, mk, k, N, X, entry, shadow=False):
    """合并成每个币的交易（并集，权重取最大），返回 DataFrame。"""
    rows = []
    for th, ev in events.items():
        for a in ev["assets"]:
            for t0, t1, why_in, why_out in run_thread(ev["rows"], a, mk, k, N, X, entry):
                if shadow:
                    s = mk.shadow_exit(a, t0, t1)
                    if s < t1:
                        t1, why_out = s, "卖压回到常态"
                if t1 > t0:
                    rows.append({"a": a, "t0": t0, "t1": t1, "w": ev["w"], "thread": th, "in": why_in, "out": why_out})
    rows.sort(key=lambda r: (r["a"], r["t0"]))
    merged = []
    for r in rows:
        if merged and merged[-1]["a"] == r["a"] and r["t0"] <= merged[-1]["t1"]:
            m = merged[-1]
            m["t1"], m["w"] = max(m["t1"], r["t1"]), max(m["w"], r["w"])
            m["threads"].append(r["thread"])
            if r["t1"] >= m["t1"]:
                m["out"] = r["out"]
        else:
            merged.append(r | {"threads": [r["thread"]]})
    out = []
    for m in merged:
        a = m["a"]
        i0, i1 = mk.price_idx(a, m["t0"]), min(mk.price_idx(a, m["t1"]), len(mk.m[a]) - 1)
        if i0 >= len(mk.m[a]) or i1 <= i0:
            continue
        r = mk.o[a][i1] / mk.o[a][i0] - 1
        fund = mk.funding(a, mk.m[a][i0], mk.m[a][i1])
        out.append({"asset": a, "entry": mk.m[a][i0], "exit": mk.m[a][i1], "w": m["w"], "ret": r,
                    "spot": m["w"] * (-r - 2 * (TAKER["spot"] + SLIP)),
                    "perp": m["w"] * (-r - 2 * (TAKER["perp"] + SLIP) + fund), "funding": fund,
                    "in": m["in"], "out": m["out"], "threads": ",".join(map(str, m["threads"])),
                    "censored": m["out"] == "数据末尾"})
    schema = {"asset": pl.String, "entry": pl.Datetime("ns"), "exit": pl.Datetime("ns"), "w": pl.Float64, "ret": pl.Float64,
              "spot": pl.Float64, "perp": pl.Float64, "funding": pl.Float64, "in": pl.String, "out": pl.String,
              "threads": pl.String, "censored": pl.Boolean}
    return pl.DataFrame(out, schema=schema)


def seg(df, lo, hi):
    return df.filter((pl.col("entry") >= ns(lo)) & (pl.col("entry") < ns(hi)))


def placebo_q(df, mk, lo, hi, col, seed=0):
    """同笔数、同时长、同标的、同权重的随机窗口，实际总收益在安慰剂分布中的分位。"""
    rng = np.random.default_rng(seed)
    tot = np.zeros(N_PLACEBO)
    for r in df.iter_rows(named=True):
        a, dur = r["asset"], np.timedelta64(r["exit"] - r["entry"]).astype("timedelta64[ns]")
        m = mk.m[a]
        i_lo, i_hi = np.searchsorted(m, ns(lo)), np.searchsorted(m, ns(hi) - dur)
        if i_hi <= i_lo:
            continue
        i0 = rng.integers(i_lo, i_hi, N_PLACEBO)
        i1 = np.minimum(np.searchsorted(m, m[i0] + dur), len(m) - 1)
        ret = mk.o[a][i1] / mk.o[a][i0] - 1
        if col == "spot":
            tot += r["w"] * (-ret - 2 * (TAKER["spot"] + SLIP))
        else:
            fc, ft = mk.fc[a], mk.ft[a]
            fund = fc[np.searchsorted(ft, m[i1], side="right")] - fc[np.searchsorted(ft, m[i0], side="right")]
            tot += r["w"] * (-ret - 2 * (TAKER["perp"] + SLIP) + fund)
    actual = df[col].sum()
    return float((tot < actual).mean()), float(np.median(tot))


def folds(df, col):
    out = {}
    for y in (2022, 2023, 2024, 2025):
        for h in (1, 2):
            lo = datetime(y, 1 if h == 1 else 7, 1, tzinfo=timezone.utc)
            hi = datetime(y, 7, 1, tzinfo=timezone.utc) if h == 1 else datetime(y + 1, 1, 1, tzinfo=timezone.utc)
            if lo >= CV[1]:
                continue
            out[f"{y}H{h}"] = round(float(seg(df, lo, hi)[col].sum()), 4)
    return out


def years(lo, hi):
    return (hi - lo).days / 365.25


def sha():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(__file__).with_name("r12_rules.py"), Path(__file__).with_name("r12_news_events.py"), G1)}


def cmd_freeze():
    trials.record("r17_news_exec", variant="freeze", sample="in_sample", params=sha(), metrics={},
                  note="执行层代码和 G1 条件文件冻结（未跑任何收益）")
    print(json.dumps(sha(), indent=1))


def cmd_cv():
    mk, ev = Market(), load_events()
    lo, hi = CV
    res = {"grid": {}, "shifts": {}}
    main = None
    for entry in ("A", "B"):
        for k in GRID_K:
            for N in GRID_N:
                for X in GRID_X:
                    d = seg(trades(ev, mk, k, N, X, entry), lo, hi)
                    key = f"{entry}_k{k}_N{N}_X{X}"
                    res["grid"][key] = {"n": d.height, "spot": round(float(d["spot"].sum()), 4),
                                        "perp": round(float(d["perp"].sum()), 4)}
                    if dict(k=k, N=N, X=X, entry=entry) == MAIN:
                        main = d
    for h in SHIFTS_H:
        d = seg(trades(load_events(h), mk, MAIN["k"], MAIN["N"], MAIN["X"], MAIN["entry"]), lo, hi)
        res["shifts"][f"{h:+d}h"] = {"n": d.height, "spot": round(float(d["spot"].sum()), 4)}
    sh = seg(trades(ev, mk, MAIN["k"], MAIN["N"], MAIN["X"], MAIN["entry"], shadow=True), lo, hi)
    q, med = placebo_q(main, mk, lo, hi, "spot")
    qp, medp = placebo_q(main, mk, lo, hi, "perp", seed=1)
    fs = folds(main, "spot")
    grid_main = [v["spot"] for kk, v in res["grid"].items() if kk.startswith(MAIN["entry"] + "_")]
    c = {
        "1_n>=20": main.height >= 20,
        "2_pnl>0_q>=0.90": bool(main["spot"].sum() > 0 and q >= 0.90),
        "3_plateau>=12/18": sum(v > 0 for v in grid_main) >= 12,
        "4_shifts>0": all(v["spot"] > 0 for v in res["shifts"].values()),
        "5_droptop3>0_folds>=4/7": bool(np.sort(main["spot"].to_numpy())[:-3].sum() > 0 if main.height > 3 else False)
                                   and sum(v >= 0 for v in fs.values()) >= 4,
    }
    res |= {"main": {"n": main.height, "spot": float(main["spot"].sum()), "perp": float(main["perp"].sum()),
                     "spot_yuan_per_year": float(main["spot"].sum()) * NOTIONAL / years(lo, hi),
                     "placebo_q_spot": q, "placebo_median_spot": med, "placebo_q_perp": qp,
                     "drop_top": {k: float(np.sort(main["spot"].to_numpy())[:-k].sum()) if main.height > k else None for k in (1, 3, 5)},
                     "folds": fs, "censored": int(main["censored"].sum()),
                     "hold_hours_median": float(((main["exit"] - main["entry"]).dt.total_minutes() / 60).median() or 0)},
            "shadow_exit": {"n": sh.height, "spot": float(sh["spot"].sum())},
            "conditions": c, "pass_cv": all(c.values())}
    OUT.mkdir(parents=True, exist_ok=True)
    main.write_parquet(OUT / "trades_cv_main.parquet")
    (OUT / "report_cv.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    trials.record("r17_news_exec", variant="cv", sample="in_sample", params=sha() | {"main": MAIN},
                  metrics={"main": res["main"], "conditions": c, "pass_cv": res["pass_cv"], "grid": res["grid"],
                           "shifts": res["shifts"], "shadow_exit": res["shadow_exit"]},
                  note="NEWS G1 第 1～5 条：交叉验证段 2022-01～2025-06")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


def cmd_test():
    rep = json.loads((OUT / "report_cv.json").read_text())
    if not rep.get("pass_cv"):
        raise SystemExit("交叉验证段没有通过 G1 第 1～5 条，按 G1 不跑测试段。")
    mk, ev = Market(), load_events()
    lo, hi = TEST
    d = seg(trades(ev, mk, MAIN["k"], MAIN["N"], MAIN["X"], MAIN["entry"]), lo, hi)
    yuan = float(d["spot"].sum()) * NOTIONAL / years(lo, hi)
    res = {"n": d.height, "spot": float(d["spot"].sum()), "perp": float(d["perp"].sum()), "spot_yuan_per_year": yuan,
           "condition_6": bool(d["spot"].sum() >= 0 and yuan >= 3000)}
    d.write_parquet(OUT / "trades_test_main.parquet")
    trials.record("r17_news_exec", variant="test", sample="test", params=sha() | {"main": MAIN}, metrics=res,
                  note="NEWS G1 第 6 条：测试段 2025-07～2026-04，只跑一次")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"min1": cmd_min1, "freeze": cmd_freeze, "cv": cmd_cv, "test": cmd_test}[sys.argv[1]]()
