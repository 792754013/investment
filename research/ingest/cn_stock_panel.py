"""A 股主板个股日线（含已退市），不复权价 + 总回报。main/gem/old 只取到 2026-04-30；oos 是 OPP-009 判定用的封存段（用户 2026-12-24 同意）。

来源：腾讯 newfqkline（不复权价、成交量[手]、换手率%、成交额[万元]），新浪 hfq.js（乘法复权因子）。
腾讯自带的后复权是加法口径，日收益会失真，不能用。
股票清单 data/raw/cn_stock/basic.json 来自 baostock query_stock_basic（type=1，含退市）。
用法：uv run python research/ingest/cn_stock_panel.py download | ingest [main|gem|old|oos]
main=主板 2009 起；gem=创业板、科创板；old=主板 1999～2009。
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import polars as pl

from lab import lake
from lab.paths import data_root

RAW = data_root() / "raw" / "cn_stock"
KIND = sys.argv[2] if len(sys.argv) > 2 else "main"
PX, DS = {"main": ("px", "cn_stock_1d"), "gem": ("px_gem", "cn_stock_gem_1d"), "old": ("px_old", "cn_stock_old_1d"), "oos": ("px_oos", "cn_stock_oos_1d")}[KIND]
URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
SEG = [(f"{y}-01-01", f"{y + 1}-12-31") for y in range(2009, 2025, 2)] + [("2025-01-01", "2026-04-30")]
if KIND == "old":
    SEG = [(f"{y}-01-01", f"{y + 1}-12-31") for y in range(1999, 2009, 2)] + [("2009-01-01", "2009-12-31")]
if KIND == "oos":  # 4 月只用来和旧数据核对；2025-06 之后上市的取全程
    SEG = [("2025-06-01", "2026-12-23")]
cli = httpx.Client(timeout=15, limits=httpx.Limits(max_connections=16), headers={"Referer": "https://finance.sina.com.cn"})


def codes():
    b = json.loads((RAW / "basic.json").read_text())
    if KIND == "gem":
        return [(x[0].replace(".", ""), x[2], x[3]) for x in b if x[0][3:6] in ("300", "301", "688") and x[2] < "2025-06"]
    if KIND == "oos":
        return [(x[0].replace(".", ""), x[2], x[3]) for x in b if x[0][3:5] in ("60", "00") and x[2] < "2025-12" and (not x[3] or x[3] > "2026-04")]
    if KIND == "old":
        return [(x[0].replace(".", ""), x[2], x[3]) for x in b if x[0][3:5] in ("60", "00") and x[2] < "2009-01" and (not x[3] or x[3] > "2000-06")]
    return [(x[0].replace(".", ""), x[2], x[3]) for x in b if x[0][3:5] in ("60", "00") and x[2] < "2025-06"
            and (not x[3] or x[3] > "2009-06")]


def get(url, **kw):
    for i in range(5):
        try:
            r = cli.get(url, **kw)
            r.raise_for_status()
            return r
        except httpx.HTTPError:
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(url + str(kw))


def one(a):
    c, ipo, out = a
    f = RAW / PX / f"{c}.json"
    if f.exists():
        return 0
    bars = {}
    for s, e in SEG:
        if ipo > e or (out and out < s):
            continue
        d = get(URL, params={"param": f"{c},day,{s},{e},640,"}).json()["data"]
        for x in (d[c].get("day") or []) if isinstance(d, dict) else []:
            if s <= x[0] <= e:
                bars[x[0]] = [x[0], x[1], x[2], x[3], x[4], x[5], x[7], x[8]]
    t = get(f"https://finance.sina.com.cn/realstock/company/{c}/hfq.js").text
    try:
        fac = [(d["d"], d["f"]) for d in json.loads(t.split("=", 1)[1].split("\n")[0])["data"]]
    except (IndexError, ValueError, KeyError, TypeError):
        fac = []
    f.write_text(json.dumps({"bars": [bars[k] for k in sorted(bars)], "fac": fac}))
    return 1


def safe(a):
    try:
        return one(a)
    except Exception as e:  # noqa: BLE001
        print("失败", a[0], repr(e)[:120], flush=True)
        return 0


def download():
    (RAW / PX).mkdir(parents=True, exist_ok=True)
    cs = codes()
    t = time.time()
    with ThreadPoolExecutor(12) as ex:
        for i, _ in enumerate(ex.map(safe, cs), 1):
            if i % 300 == 0:
                print(i, len(cs), round(time.time() - t), flush=True)
    print("完成", len(cs), "缺", sum(not (RAW / PX / f"{c[0]}.json").exists() for c in cs))


def ingest():
    fr, nofac = [], []
    for c, _, _ in codes():
        f = RAW / PX / f"{c}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        if not d["bars"]:
            continue
        b = d["bars"]
        num = lambda i: np.array([float(x[i] or "nan") for x in b])  # noqa: E731
        day = np.array([x[0] for x in b])
        fac = sorted((a, float(v)) for a, v in d["fac"])
        if fac:
            fd, fv = np.array([a for a, _ in fac]), np.array([v for _, v in fac])
            adj = fv[np.clip(np.searchsorted(fd, day, side="right") - 1, 0, None)]
        else:
            nofac.append(c)
            adj = np.ones(len(b))
        fr.append(pl.DataFrame({"code": [c] * len(b), "day": day, "open": num(1), "close": num(2), "high": num(3), "low": num(4),
                                "volume": num(5), "turn": num(6), "amount": num(7) * 1e4, "adj": adj}))
    df = pl.concat(fr).with_columns((pl.col("day") + " 07:00:00").str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC").alias("ts")).drop("day")
    if KIND == "oos":  # 与样本内重叠的部分只核对，不重复入库
        old = lake.scan("cn_stock_1d").filter(pl.col("ts") >= pl.datetime(2025, 6, 1, time_zone="UTC")).select("code", "ts", "close", "adj").collect()
        j = df.join(old, on=["code", "ts"], suffix="_o")
        print("重叠", len(j), "收盘价不同", int((j["close"] != j["close_o"]).sum()), "因子不同", int(((j["adj"] / j["adj_o"] - 1).abs() > 1e-6).sum()))
        have = set(lake.scan("cn_stock_1d").select(pl.col("code").unique()).collect()["code"])
        df = df.filter((pl.col("ts") >= pl.datetime(2026, 5, 1, time_zone="UTC")) | ~pl.col("code").is_in(list(have)))
    for (y,), g in df.group_by(pl.col("ts").dt.year()):
        lake.write(DS, g.sort("code", "ts"), ts_col="ts", part=str(y))
    print(df.shape, df["code"].n_unique(), "无复权因子", len(nofac), nofac[:20])


if __name__ == "__main__":
    {"download": download, "ingest": ingest}[sys.argv[1]]()
