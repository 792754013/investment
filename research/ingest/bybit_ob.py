"""Bybit 历史订单簿 → 每秒特征 parquet（~/lab-data/bybit/ob1s/{SYM}/{日期}.parquet）。原始包处理完即删，不落长期盘。
用法：bybit_ob.py START END SYM,SYM [线程]"""
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

R = Path.home() / "lab-data/bybit/ob1s"
BIN = Path.home() / "lab-data/bin/ob_sec"
TICK = {"BTCUSDT": 0.1, "ETHUSDT": 0.01, "SOLUSDT": 0.01}
C = ["s", "bid", "ask", "bq", "aq", "db1", "da1", "db2", "da2", "db5", "da5", "db10", "da10", "ib1", "ia1", "ib5", "ia5", "ofi1", "ofi5", "nmsg", "mavg", "mmin", "mmax"]


def one(a):
    sym, d = a
    f = R / sym / f"{d}.parquet"
    if f.exists():
        return None
    f.parent.mkdir(parents=True, exist_ok=True)
    k = 500 if d < date(2025, 8, 21) else 200
    with tempfile.TemporaryDirectory(dir=R.parent) as t:
        z = f"{t}/a.zip"
        for _ in range(3):
            r = subprocess.run(["curl", "-sf", "--retry", "3", "-o", z, f"https://quote-saver.bycsi.com/orderbook/linear/{sym}/{d}_{sym}_ob{k}.data.zip"])
            if r.returncode == 0:
                break
        else:
            return f"失败 {sym} {d}"
        n = Path(z).stat().st_size
        p = subprocess.Popen(["unzip", "-p", z], stdout=subprocess.PIPE)
        x = subprocess.run([str(BIN), str(TICK[sym])], stdin=p.stdout, capture_output=True).stdout
        if p.wait() != 0:
            return f"解压失败 {sym} {d}"
    x = np.frombuffer(x).reshape(-1, len(C))
    pl.DataFrame({c: x[:, i] for i, c in enumerate(C)}).with_columns(pl.col("s").cast(pl.Int64), pl.exclude("s", "bid", "ask", "mavg", "mmin", "mmax").cast(pl.Float32)).write_parquet(f, compression="zstd")
    return f"{sym} {d} 取{n / 1e6:.0f}MB 存{f.stat().st_size / 1e6:.1f}MB 行{len(x)}"


if __name__ == "__main__":
    a, b = map(date.fromisoformat, sys.argv[1:3])
    js = [(s, a + timedelta(i)) for i in range((b - a).days + 1) for s in sys.argv[3].split(",")]
    with ThreadPoolExecutor(int(sys.argv[4]) if len(sys.argv) > 4 else 4) as ex:
        for r in ex.map(one, js):
            if r: print(r, flush=True)
