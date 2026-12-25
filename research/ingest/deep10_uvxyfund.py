"""D36：UVXY 永续的资金费率（只作“现在能不能执行”的费率核实，不参与任何收益计算）。

合约 2026-06 才上线，全部在封存起点之后：经 lake.write 会分流到封存段，这里只打印按月合计的费率。
只取费率，不取价格。原始文件 data/raw/deep10_uvxyfund/。
"""

import json
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone

import polars as pl

from lab import lake
from lab.paths import REPO_ROOT

RAW = REPO_ROOT / "data" / "raw" / "deep10_uvxyfund"
UA = {"User-Agent": "Mozilla/5.0"}


def get(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30) as r:
        return json.loads(r.read())


RAW.mkdir(parents=True, exist_ok=True)
rows = [("binance", x["fundingTime"], float(x["fundingRate"])) for x in
        get("https://fapi.binance.com/fapi/v1/fundingRate?symbol=UVXYUSDT&startTime=1781100000000&limit=1000")]
after = ""
while True:
    d = get(f"https://www.okx.com/api/v5/public/funding-rate-history?instId=UVXY-USDT-SWAP&limit=100{after}")["data"]
    if not d:
        break
    rows += [("okx", int(x["fundingTime"]), float(x["realizedRate"])) for x in d]
    after = f"&after={d[-1]['fundingTime']}"
    time.sleep(0.3)
(RAW / "funding.json").write_text(json.dumps(rows), encoding="utf-8")
df = pl.DataFrame(rows, schema=["venue", "ms", "rate"], orient="row").unique(["venue", "ms"]).sort("venue", "ms")
df = df.with_columns(pl.from_epoch("ms", time_unit="ms").dt.replace_time_zone("UTC").alias("ts"))
lake.write("d10_uvxy_funding", df, ts_col="ts", part="all")
for v in ("binance", "okx"):
    m = defaultdict(list)
    for r in df.filter(pl.col("venue") == v).iter_rows(named=True):
        m[r["ts"].strftime("%Y-%m")].append(r["rate"])
    print(v, "（正数 = 空头收，负数 = 空头付）")
    for k, x in sorted(m.items()):
        print("  ", k, len(x), "合计 %.3f%%" % (100 * sum(x)), "最低单次 %.3f%%" % (100 * min(x)), "为负占比 %.0f%%" % (100 * sum(z < 0 for z in x) / len(x)))
    tot = sum(sum(x) for x in m.values())
    n = sum(len(x) for x in m.values())
    print("   全部", n, "合计 %.2f%%" % (100 * tot), "折每月 %.2f%%" % (100 * tot / n * 91.3))
print("取数时间", datetime.now(timezone.utc).isoformat(timespec="seconds"))
