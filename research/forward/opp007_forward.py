"""OPP-007 B0 前向纸面记录（docs/research/OPP007-G1-criteria.md 第 1、2、4 节）。不下单，不用真钱。

  daily     每天 UTC 收盘后运行：记下当天收盘价、按冻结规则算出的目标，以及当天收盘"成交"后的仓位
  evaluate  满 6 个月后按 G1 判定；未满直接拒绝，也不显示收益

成交规则：第 D 天收盘按第 D−1 天记录的目标调仓。D−1 没有记录（休眠、断网）就不调仓，记入 gaps.csv，不补采、不插值。
规则直接用回测代码（r09 的 ens8、size），代码或冻结参数变了就拒绝运行。
用法：PYTHONPATH=research/src:research/analysis python research/forward/opp007_forward.py daily
"""

import csv
import hashlib
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from r09_trend_families import BAND, COST, MAJ, ens8, size

from lab import trials
from lab.paths import REPO_ROOT, data_root

DIR = data_root() / "forward" / "opp007"
FROZEN = ["configs/strategies/opp007_b0.toml", "research/analysis/r09_trend_families.py", "docs/research/OPP007-G1-criteria.md"]
COLS = ["day", "run_utc", "btc", "eth", "tgt_btc", "tgt_eth", "pos_btc", "pos_eth", "e2_mult", "e2_pos_btc", "e2_pos_eth"]


def adjust(cur, tgt):
    cur, tgt = np.asarray(cur, float), np.asarray(tgt, float)
    return np.where((np.abs(tgt - cur) >= BAND) | ((tgt == 0) & (cur != 0)), tgt, cur)


def targets(C: pd.DataFrame) -> pd.DataFrame:
    return size(ens8(C), C / C.shift() - 1, 0.5)


def next_row(prev: dict | None, C: pd.DataFrame, e2: float | None) -> tuple[dict, list[str]]:
    """prev 是上一条记录；C 截到当天收盘。返回当天的记录和缺口日期。"""
    day = C.index[-1].date()
    W = targets(C)
    tgt = W.iloc[-1].to_numpy()
    gaps = []
    if prev is None:  # 首日：回放近期日线，接上此前的生效仓位
        pos = np.zeros(2)
        for w in W.iloc[:-1].to_numpy():
            pos = adjust(pos, w)
        e2_pos = pos.copy()
    else:
        last = date.fromisoformat(prev["day"])
        gaps = [str(last + timedelta(days=i)) for i in range(1, (day - last).days)]
        pos = np.array([float(prev["pos_btc"]), float(prev["pos_eth"])])
        e2_pos = np.array([float(prev["e2_pos_btc"]), float(prev["e2_pos_eth"])])
        if not gaps:
            t = np.array([float(prev["tgt_btc"]), float(prev["tgt_eth"])])
            pos = adjust(pos, t)
            if prev["e2_mult"] not in ("", None):
                e2_pos = adjust(e2_pos, t * float(prev["e2_mult"]))
    c = C.iloc[-1]
    return dict(zip(COLS, [str(day), datetime.now(UTC).isoformat(timespec="seconds"), c.iloc[0], c.iloc[1], *map(float, tgt), *map(float, pos),
                           "" if e2 is None else e2, *map(float, e2_pos)], strict=True)), gaps


def fetch(now: datetime) -> pd.DataFrame:
    """最近约 1000 根已收盘日线；缺一天就报错。"""
    end = pd.Timestamp(now).floor("D")
    out = {}
    for s in MAJ:
        r = httpx.get("https://data-api.binance.vision/api/v3/klines", timeout=30,
                      params={"symbol": s, "interval": "1d", "limit": 1000, "endTime": int(end.timestamp() * 1000) - 1})
        r.raise_for_status()
        out[s] = pd.Series({pd.Timestamp(x[0], unit="ms", tz="UTC"): float(x[4]) for x in r.json()})
    C = pd.DataFrame(out)[MAJ]
    if len(C) != 1000 or C.isna().any().any() or C.index[-1] != end - pd.Timedelta(days=1) or (C.index[-1] - C.index[0]).days != 999:
        raise SystemExit("日线缺失或过期，本次不记录")
    return C


def fetch_e2(day: pd.Timestamp) -> float | None:
    """影子 E2 的倍数；指数晚 1 天使用。取不到就留空，不影响主策略。"""
    try:
        r = httpx.get("https://api.alternative.me/fng/", params={"limit": 60, "format": "json"}, timeout=30)
        r.raise_for_status()
        f = pd.Series({pd.Timestamp(int(x["timestamp"]), unit="s", tz="UTC").floor("D"): float(x["value"]) for x in r.json()["data"]}).sort_index()
        f = f.reindex(pd.date_range(day - pd.Timedelta(days=35), day - pd.Timedelta(days=1)))
        return None if f.isna().any() else (1.0 if f.iloc[-30:].mean() > f.iloc[-35:-5].mean() else 0.5)
    except (httpx.HTTPError, KeyError, ValueError):
        return None


def check_frozen(d: Path) -> None:
    now = {p: hashlib.sha256((REPO_ROOT / p).read_bytes()).hexdigest() for p in FROZEN}
    f = d / "frozen.json"
    if not f.exists():
        f.write_text(json.dumps(now, indent=1))
    elif json.loads(f.read_text()) != now:
        raise SystemExit("冻结参数、规则代码或 G1 文件变了，拒绝运行")


def read(d: Path) -> list[dict]:
    f = d / "record.csv"
    return list(csv.DictReader(f.open())) if f.exists() else []


def append(path: Path, cols: list[str], row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="") as h:
        w = csv.DictWriter(h, cols)
        if new:
            w.writeheader()
        w.writerow(row)


def daily(d: Path = DIR) -> None:
    d.mkdir(parents=True, exist_ok=True)
    check_frozen(d)
    rows, now = read(d), datetime.now(UTC)
    C = fetch(now)
    if rows and rows[-1]["day"] >= str(C.index[-1].date()):
        print("今天已记录")
        return
    row, gaps = next_row(rows[-1] if rows else None, C, fetch_e2(C.index[-1]))
    for g in gaps:
        append(d / "gaps.csv", ["day", "found_utc"], {"day": g, "found_utc": row["run_utc"]})
    append(d / "record.csv", COLS, row)
    print(f"已记录 {row['day']}：仓位 BTC {row['pos_btc']:.1%} ETH {row['pos_eth']:.1%}，下次目标 BTC {row['tgt_btc']:.1%} ETH {row['tgt_eth']:.1%}，缺口 {len(gaps)} 天")


def account(rows: list[dict], C: pd.DataFrame, pre: str = "") -> pd.Series:
    """首日收盘净值为 1。缺口日沿用仓位，用真实收盘价算损益。"""
    idx = pd.to_datetime([r["day"] for r in rows], utc=True)
    P = pd.DataFrame([[float(r[f"{pre}pos_btc"]), float(r[f"{pre}pos_eth"])] for r in rows], index=idx, columns=MAJ)
    P = P.reindex(pd.date_range(idx[0], idx[-1])).ffill()
    R = (C / C.shift() - 1).loc[P.index]
    return ((P.shift() * R).sum(axis=1) - P.diff().abs().sum(axis=1) * COST).iloc[1:]


def dd(x) -> float:
    e = np.concatenate([[1.0], np.cumprod(1 + np.asarray(x))])
    return float((1 - e / np.maximum.accumulate(e)).max())


def evaluate(d: Path = DIR) -> None:
    check_frozen(d)
    rows = read(d)
    if not rows:
        raise SystemExit("还没有记录")
    due = (pd.Timestamp(rows[0]["day"]) + pd.DateOffset(months=6)).date()
    if date.fromisoformat(rows[-1]["day"]) < due:
        raise SystemExit(f"未满 6 个月，最早 {due} 收盘后判定；现在不显示收益")
    C = fetch(datetime.now(UTC))
    b0, e2 = account(rows, C), account(rows, C, "e2_")
    H = C.loc[rows[0]["day"]: rows[-1]["day"]]
    hold = (H / H.iloc[0]).mean(axis=1).pct_change().iloc[1:]
    pos = np.array([[float(r["pos_btc"]), float(r["pos_eth"])] for r in rows])
    fixed = pos.sum(axis=1).mean() * (C / C.shift() - 1).mean(axis=1).loc[b0.index]
    res = {"期间": [rows[0]["day"], rows[-1]["day"]], "缺口天数": len(H) - len(rows), "比值": dd(b0) / dd(hold),
           "第1条通过": dd(b0) <= 0.6 * dd(hold), "第2条通过": bool((np.cumprod(1 + b0) > 0).all() and (pos >= 0).all() and (pos <= 0.5 + 1e-9).all()),
           **{k: {"收益": float(np.prod(1 + v) - 1), "回撤": dd(v)} for k, v in {"B0": b0, "一直持有": hold, "固定比例(只记录)": fixed, "影子E2": e2}.items()}}
    trials.record("opp007_forward", variant="G1", sample="forward", params={"起始": rows[0]["day"]}, metrics=res, note="前向纸面按 G1 判定")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"daily": daily, "evaluate": evaluate}[sys.argv[1]]()
