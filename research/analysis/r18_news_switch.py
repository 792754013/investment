"""NEWS 规则 v3：底仓极端风险开关（docs/research/NEWS-plan.md 第 15 节，用户 2026-12-09 选定口径 A）。

规则（三个要素，参数固定）：
  ① 触发：S 组事件线出现"高确定事实"（r12 的 high_conf，或被盗金额 ≥ 前 30 天日均成交额的 50%），时间 = 可知时间 + 30 分钟；
  ② 确认：触发后 24 小时内，24 小时累计主动净卖出额的 z ≥ 3 才卖，卖一半；
  ③ 买回：卖出后 24 小时累计净卖出 z 第一次 < 0 时买回。同一条事件线只卖一次。

  uv run python research/analysis/r18_news_switch.py z24     # 生成 1 小时粒度的 24 小时净卖出 z 值缓存
  uv run python research/analysis/r18_news_switch.py count   # 只数卖出次数和空仓时间，不算收益
  uv run python research/analysis/r18_news_switch.py count_b # v3b（15.7 节）：同上
  uv run python research/analysis/r18_news_switch.py count_c # v3c（15.8 节）：同上
  uv run python research/analysis/r18_news_switch.py pnl     # v3c 的保险费和赔付（15.9 节）

v3b（用户 2026-12-09 按 15.6 节建议改）：
  ① 触发加"新鲜度"：同一机构的同一种事实，只在 2022 年以来第一次出现后 72 小时内能触发
     （被盗金额只认首报；诉讼进展、回顾、老案重提都过不了）；
  ② 去掉卖压确认：触发就卖一半；
  ③ 买回：24 小时净卖出 z 连续 24 个整点 < 0 时买回（敏感性 12、48）。同一条事件线只卖一次。

v3c（用户 2026-12-09）：被盗不再从新闻标题取金额，只认 DeFiLlama 被盗列表。新闻线里的被盗消息，只有在同一机构有
DeFiLlama 记录、且记录日期在消息时间 −6 天～+2 天内（和 r12 去重同一窗口）时才算数，金额用 DeFiLlama 的；
时间仍是那条消息的时间（r12 去重时已经把 DeFiLlama 记录换成了更早的媒体报道时间，没有报道的是发生日次日结束）。

已知近似：
  - z 按整点计算：x = 截至该整点的 24 小时净卖出合计（少于 20 个小时有数据不算），
    和之前 30 个有数据的日子同一整点的 x 比（少于 20 个不算）；整点收盘后才可知；
  - 同一币多条线的卖出区间重叠时取并集。
"""

import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r17_news_exec as r17  # noqa: E402

from lab import lake, trials  # noqa: E402
from lab.paths import data_root  # noqa: E402

OUT = data_root() / "research" / "r18_news_switch"
K, K_SENS, BACK, HACK_X = 3, (2, 4), 0.0, 0.50
WINDOW = np.timedelta64(24, "h")
FRESH = np.timedelta64(72, "h")
RUN, RUN_SENS = 24, (12, 48)
SEGS = {"cv_2022-01~2025-06": (r17.CV[0], r17.CV[1]), "test_2025-07~2026-04": (r17.TEST[0], r17.TEST[1])}


def cmd_z24():
    OUT.mkdir(parents=True, exist_ok=True)
    for a, inst in r17.ASSETS.items():
        parts, d = [], date(2021, 12, 1)
        while d < date(2026, 5, 1):
            e = date(d.year + d.month // 12, d.month % 12 + 1, 1)
            lo, hi = datetime(d.year, d.month, 1, tzinfo=timezone.utc), datetime(e.year, e.month, 1, tzinfo=timezone.utc)
            parts.append(lake.scan("bn_swap_1s").filter((pl.col("inst_id") == inst) & (pl.col("ts") >= lo) & (pl.col("ts") < hi))
                         .group_by(pl.col("ts").dt.truncate("1h").alias("h"))
                         .agg((pl.col("vol_quote") - 2 * pl.col("buy_quote")).sum().alias("net_sell"))
                         .collect())
            d = e
        h = pl.concat(parts).sort("h")
        roll = h.rolling(index_column="h", period="24h").agg(pl.col("net_sell").sum().alias("x"), pl.len().alias("nh"))
        g = (h.select("h").with_columns(roll["x"], roll["nh"]).filter(pl.col("nh") >= 20)
             .with_columns(pl.col("h").dt.hour().alias("slot")).sort("slot", "h")
             .with_columns(pl.col("x").shift(1).rolling_mean(30, min_samples=20).over("slot").alias("mu"),
                           pl.col("x").shift(1).rolling_std(30, min_samples=20).over("slot").alias("sd"))
             .with_columns(((pl.col("x") - pl.col("mu")) / pl.col("sd")).alias("z"),
                           (pl.col("h") + pl.duration(hours=1)).alias("t_known"))
             .sort("h").select("t_known", "z").drop_nulls())
        g.write_parquet(OUT / f"z24_{a}.parquet")
        print(a, h.height, "小时", g.height, "个 z 点", g["t_known"].min(), g["t_known"].max(),
              f"z≥3 占比 {(g['z'] >= 3).mean():.2%}")


def load_z():
    out = {}
    for a in r17.ASSETS:
        z = pl.read_parquet(OUT / f"z24_{a}.parquet")
        out[a] = (z["t_known"].dt.replace_time_zone(None).to_numpy().astype("datetime64[ns]"), z["z"].to_numpy())
    return out


def switch(events, z, k):
    """每条线每个币最多一次卖出：[(币, 卖出, 买回, 线, 触发标题)]；以及未确认的触发数。"""
    sells, unconfirmed = [], 0
    for th, ev in events.items():
        for a in ev["assets"]:
            zt, zv = z[a]
            for r in ev["rows"]:
                if not (r["hc"] or (r["hack_scale"] is not None and r["hack_scale"] >= HACK_X)):
                    continue
                i, j = np.searchsorted(zt, r["t"]), np.searchsorted(zt, r["t"] + WINDOW)
                hit = np.nonzero(zv[i:j] >= k)[0]
                if not hit.size:
                    unconfirmed += 1
                    continue
                s = i + hit[0]
                back = np.nonzero(zv[s + 1:] < BACK)[0]
                b = zt[s + 1 + back[0]] if back.size else zt[-1]
                sells.append((a, zt[s], b, th, r["title"]))
                break                                          # 同一条线只卖一次
    return sells, unconfirmed


def merge(sells):
    out = []
    for a, t0, t1, th, title in sorted(sells, key=lambda x: (x[0], x[1])):
        if out and out[-1]["a"] == a and t0 <= out[-1]["t1"]:
            out[-1]["t1"] = max(out[-1]["t1"], t1)
            out[-1]["threads"].append(th)
        else:
            out.append({"a": a, "t0": t0, "t1": t1, "threads": [th], "title": title})
    return out


def stats(merged, lo, hi):
    lo, hi = r17.ns(lo), r17.ns(hi)
    res = {}
    for a in r17.ASSETS:
        m = [x for x in merged if x["a"] == a and lo <= x["t0"] < hi]
        hours = [(x["t1"] - x["t0"]) / np.timedelta64(1, "h") for x in m]
        span = (hi - lo) / np.timedelta64(1, "h")
        out_h = sum((min(x["t1"], hi) - x["t0"] for x in m), np.timedelta64(0, "ns")) / np.timedelta64(1, "h")
        res[a] = {"sells": len(m), "per_year": round(len(m) / (span / 8766), 2),
                  "hold_h_median": round(float(np.median(hours)), 1) if hours else None,
                  "hold_h_max": round(max(hours), 1) if hours else None,
                  "time_reduced": round(out_h / span, 4)}
    return res


def defillama_hacks():
    """2022 年起 DeFiLlama 被盗记录里能对应到 S 组机构的：{机构: [(发生日, 金额)]}。"""
    import r12_rules as R
    d = (lake.scan("news_items").filter(pl.col("source") == "defillama_hack").collect()
         .with_columns(pl.col("extra").str.json_path_match("$.amount").cast(pl.Float64).alias("amt")))
    out = {}
    for r in d.iter_rows(named=True):
        e = R.systemic_entity(r["title"], "hack")
        if e and r["amt"]:
            out.setdefault(e, []).append((r17.ns(r["known_at"]), r["amt"]))
    return out


def load_events_v3b(hack_src="headline"):
    """r17.load_events 的事件线，每行补上事实类型 fact 和"新鲜"标记 fresh。
    hack_src="defillama"（v3c）：被盗金额改用匹配到的 DeFiLlama 记录，匹配不到的被盗消息不能触发。"""
    events = r17.load_events()
    if hack_src == "defillama":
        dl = defillama_hacks()
        adv = (lake.scan("bn_spot_1d").filter(pl.col("inst_id") == "BTCUSDT").select("ts", "quote_volume").collect().sort("ts")
               .with_columns(pl.col("quote_volume").shift(1).rolling_mean(30, min_samples=20).alias("adv")))
        adv_t, adv_v = adv["ts"].dt.replace_time_zone(None).to_numpy().astype("datetime64[ns]"), adv["adv"].to_numpy()
    u = (pl.read_parquet(r17.EV / "updates.parquet").select("thread", "known_at", "title", "fact")
         .with_columns((pl.col("known_at") + r17.DELAY).alias("t")))
    facts = {(r["thread"], r17.ns(r["t"]), r["title"]): r["fact"] for r in u.iter_rows(named=True)}
    for th, ev in events.items():
        for r in ev["rows"]:
            r["fact"] = facts.get((th, r["t"], r["title"]))
            if hack_src == "defillama" and r["fact"] == "hack":
                t0 = r["t"] - np.timedelta64(r17.DELAY)
                m = [amt for d, amt in dl.get(ev["entity"], []) if t0 - np.timedelta64(6, "D") <= d <= t0 + np.timedelta64(2, "D")]
                i = np.searchsorted(adv_t, t0, side="right") - 1
                r["hack_scale"] = max(m) / adv_v[i] if m and i >= 0 and np.isfinite(adv_v[i]) else None
    first = {}                                             # (机构, 事实类型) → 2022 年以来第一次出现的时间
    for th, ev in events.items():
        for r in ev["rows"]:
            key = (ev["entity"], r["fact"])
            if r["fact"] and trig(r) and (key not in first or r["t"] < first[key]):   # 只按触发消息的首报算
                first[key] = r["t"]
    for ev in events.values():
        for r in ev["rows"]:
            key = (ev["entity"], r["fact"])
            r["fresh"] = bool(key in first and r["t"] - first[key] <= FRESH)
    return events


def trig(r):
    return r["hc"] or (r["hack_scale"] is not None and r["hack_scale"] >= HACK_X)


def switch_b(events, z, run):
    """v3b：每条线每个币最多一次卖出；返回 [(币, 卖出, 买回, 线, 触发标题)]。"""
    sells = []
    for th, ev in events.items():
        for a in ev["assets"]:
            zt, zv = z[a]
            r = next((r for r in ev["rows"] if trig(r) and r["fresh"]), None)
            if r is None:
                continue
            i = np.searchsorted(zt, r["t"])
            neg = (zv[i:] < BACK).astype(np.int64)
            c = np.convolve(neg, np.ones(run, dtype=np.int64), "full")[:neg.size]   # 截至每个点的连续窗口内 < 0 的个数
            hit = np.nonzero(c >= run)[0]
            b = zt[i + hit[0]] if hit.size else zt[-1]
            sells.append((a, r["t"], b, th, r["title"]))
    return sells


def triggers_table(events):
    """只看新闻：每条有触发的线，首个触发行、是否新鲜。"""
    rows = []
    for th, ev in events.items():
        for r in ev["rows"]:
            if trig(r):
                rows.append({"line": th, "entity": ev["entity"], "t": r["t"].astype("datetime64[s]").item(),
                             "fact": r["fact"], "fresh": r["fresh"], "title": r["title"]})
                break
    return pl.DataFrame(rows).sort("t")


def cmd_count_b(tag="v3b"):
    events, z = load_events_v3b("defillama" if tag == "v3c" else "headline"), load_z()
    tt = triggers_table(events)
    with pl.Config(tbl_rows=200, fmt_str_lengths=70, tbl_width_chars=220):
        print(tt.filter(pl.col("fresh")))
    print("有触发的线", tt.height, "；首个触发行新鲜的", tt["fresh"].sum(),
          "；任一触发行新鲜的线", sum(any(trig(r) and r["fresh"] for r in ev["rows"]) for ev in events.values()))
    report = {}
    for run in (RUN, *RUN_SENS):
        merged = merge(switch_b(events, z, run))
        report[f"run{run}"] = {s: stats(merged, *rng) for s, rng in SEGS.items()}
        if run == RUN:
            rows = [{"asset": x["a"], "sell": x["t0"].astype("datetime64[s]").item(),
                     "buy_back": x["t1"].astype("datetime64[s]").item(),
                     "hours": round((x["t1"] - x["t0"]) / np.timedelta64(1, "h"), 1),
                     "threads": ",".join(map(str, x["threads"])), "trigger": x["title"]} for x in merged]
            pl.DataFrame(rows).write_parquet(OUT / f"sells_{tag}.parquet")
            with pl.Config(tbl_rows=200, fmt_str_lengths=70, tbl_width_chars=220):
                print(pl.DataFrame(rows).drop("threads"))
    (OUT / f"report_count_{tag}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(report, ensure_ascii=False, indent=1, default=float))
    trials.record("r18_news_switch", variant=f"count_{tag}", sample="in_sample",
                  params={"hack_src": "defillama" if tag == "v3c" else "headline", "fresh_h": 72, "run": RUN, "run_sens": RUN_SENS, "back": BACK, "hack_x": HACK_X, "confirm": None,
                          "position": 0.5},
                  metrics=report, note=f"规则 {tag}：新鲜度 72h、去卖压确认、z 连续 < 0 买回；只数次数和空仓时间，不算收益")


def cmd_count():
    events, z = r17.load_events(), load_z()
    report = {}
    for k in (K, *K_SENS):
        sells, unconf = switch(events, z, k)
        merged = merge(sells)
        report[f"k{k}"] = {"unconfirmed_triggers": unconf, **{s: stats(merged, *rng) for s, rng in SEGS.items()}}
        if k == K:
            rows = [{"asset": x["a"], "sell": x["t0"].astype("datetime64[s]").item(), "buy_back": x["t1"].astype("datetime64[s]").item(),
                     "hours": round((x["t1"] - x["t0"]) / np.timedelta64(1, "h"), 1),
                     "threads": ",".join(map(str, x["threads"])), "trigger": x["title"]} for x in merged]
            pl.DataFrame(rows).write_parquet(OUT / "sells_k3.parquet")
            with pl.Config(tbl_rows=200, fmt_str_lengths=70, tbl_width_chars=200):
                print(pl.DataFrame(rows).drop("threads"))
    (OUT / "report_count.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False, indent=1))
    trials.record("r18_news_switch", variant="count", sample="in_sample",
                  params={"k": K, "k_sens": K_SENS, "back": BACK, "hack_x": HACK_X, "window_h": 24, "position": 0.5},
                  metrics=report, note="规则 v3 风险开关：只数卖出次数和空仓时间，不算收益（2022-01～2026-04）")


SYSTEMIC = {1168, 1316, 1311, 1390, 1682, 1704, 1642, 1829, 1876, 2023, 2060, 3906}   # 15.8 节按标题分类（只看新闻）
MINOR = {1801, 2167, 2314, 3266, 3824}
PER = 100_000            # 每个币持有 10 万元
FULL = (datetime(2022, 1, 1, tzinfo=timezone.utc), datetime(2026, 5, 1, tzinfo=timezone.utc))


def trade_pnl(mk, merged):
    """每次减一半：省下的 = 0.5 ×（−区间涨跌）− 0.5 × 往返成本。按分钟开盘价，卖出、买回都在信号之后第一分钟。"""
    c = 2 * (r17.TAKER["spot"] + r17.SLIP)
    out = []
    for x in merged:
        a = x["a"]
        i0, i1 = mk.price_idx(a, x["t0"]), min(mk.price_idx(a, x["t1"]), len(mk.m[a]) - 1)
        r = mk.o[a][i1] / mk.o[a][i0] - 1
        kind = "系统性" if set(x["threads"]) & SYSTEMIC else "小事件" if set(x["threads"]) & MINOR else "?"
        out.append({"asset": a, "sell": x["t0"].astype("datetime64[s]").item(), "buy_back": x["t1"].astype("datetime64[s]").item(),
                    "days": round((x["t1"] - x["t0"]) / np.timedelta64(1, "D"), 1), "kind": kind, "price_chg": r,
                    "saved": 0.5 * (-r) - 0.5 * c, "cost": 0.5 * c, "title": x["title"][:60]})
    return pl.DataFrame(out)


def placebo(mk, df, seed=0, n=2000):
    """同标的、同时长的随机窗口（2022-01～2026-04 内），总"省下"的分布。"""
    rng, c, tot = np.random.default_rng(seed), 2 * (r17.TAKER["spot"] + r17.SLIP), np.zeros(n)
    for r in df.iter_rows(named=True):
        m, dur = mk.m[r["asset"]], np.timedelta64(int(r["days"] * 86400), "s")
        lo, hi = np.searchsorted(m, r17.ns(FULL[0])), np.searchsorted(m, r17.ns(FULL[1]) - dur)
        i0 = rng.integers(lo, hi, n)
        i1 = np.minimum(np.searchsorted(m, m[i0] + dur), len(m) - 1)
        tot += 0.5 * -(mk.o[r["asset"]][i1] / mk.o[r["asset"]][i0] - 1) - 0.5 * c
    return tot


def max_dd(mk, a, merged):
    """按整点价格的最大回撤：一直持有 vs 带开关（区间内持有一半，切换时扣成本）。"""
    m, o = mk.m[a], mk.o[a]
    idx = np.nonzero((m >= r17.ns(FULL[0])) & (m.astype("datetime64[m]").astype(np.int64) % 60 == 0))[0]
    t, p = m[idx], o[idx]
    ret = np.diff(p) / p[:-1]
    w, cost = np.ones(ret.size), np.zeros(ret.size)
    c = r17.TAKER["spot"] + r17.SLIP
    for x in merged:
        if x["a"] != a:
            continue
        i, j = np.searchsorted(t, x["t0"]), np.searchsorted(t, x["t1"])
        w[i:j] = 0.5
        cost[min(i, ret.size - 1)] += 0.5 * c       # 卖出、买回的成本各记在切换的那个小时
        cost[min(j, ret.size - 1)] += 0.5 * c
    dd = lambda e: float((e / np.maximum.accumulate(e) - 1).min())
    return dd(np.cumprod(1 + ret)), dd(np.cumprod(1 + w * ret - cost))


def cmd_pnl():
    events, z, mk = load_events_v3b("defillama"), load_z(), r17.Market()
    years = (FULL[1] - FULL[0]).days / 365.25
    report = {}
    for run in (RUN, *RUN_SENS):
        merged = merge(switch_b(events, z, run))
        df = trade_pnl(mk, merged)
        pb = placebo(mk, df)
        g = df.group_by("kind").agg(pl.len().alias("n"), (pl.col("saved").sum() * PER).round(0).alias("saved_yuan"),
                                    (pl.col("cost").sum() * PER).round(0).alias("cost_yuan")).sort("kind")
        tot = df["saved"].sum()
        rep = {"n": df.height, "saved_yuan_total": round(tot * PER), "saved_yuan_per_year": round(tot * PER / years),
               "cost_yuan_total": round(df["cost"].sum() * PER), "by_kind": g.to_dicts(),
               "placebo_q": float((pb < tot).mean()), "placebo_median_yuan": round(float(np.median(pb)) * PER),
               "drop_best": round((tot - df["saved"].max()) * PER),
               "max_dd": {a: dict(zip(("hold", "switch"), map(lambda v: round(v, 4), max_dd(mk, a, merged)))) for a in r17.ASSETS}}
        report[f"run{run}"] = rep
        if run == RUN:
            df.write_parquet(OUT / "pnl_v3c.parquet")
            with pl.Config(tbl_rows=60, fmt_str_lengths=60, tbl_width_chars=220, float_precision=4):
                print(df.drop("cost"))
    (OUT / "report_pnl_v3c.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(report, ensure_ascii=False, indent=1, default=float))
    trials.record("r18_news_switch", variant="pnl_v3c", sample="in_sample",
                  params={"rule": "v3c", "run": RUN, "run_sens": RUN_SENS, "position": 0.5, "per_asset_yuan": PER,
                          "cost_side": r17.TAKER["spot"] + r17.SLIP, "period": [str(FULL[0]), str(FULL[1])]},
                  metrics=report, note="v3c 保险费和赔付：每币 10 万元，减一半；结局多为已知事件，只作比较，不作证据")


if __name__ == "__main__":
    {"z24": cmd_z24, "count": cmd_count, "count_b": cmd_count_b, "count_c": lambda: cmd_count_b("v3c"), "pnl": cmd_pnl}[sys.argv[1]]()
