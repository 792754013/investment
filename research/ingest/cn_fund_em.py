"""东方财富数据中心：业绩报表、股东户数。只取公告日 < 2026-05-01。退市公司缺失（接口不返回）。
用法：uv run python research/ingest/cn_fund_em.py
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import polars as pl

from lab import lake
from lab.paths import data_root

U = "https://datacenter-web.eastmoney.com/api/data/v1/get"
RAW = data_root() / "raw" / "cn_fund"
CFG = {"cn_report": ("RPT_LICO_FN_CPD", "REPORTDATE", "NOTICE_DATE", ["BASIC_EPS", "PARENT_NETPROFIT", "WEIGHTAVG_ROE", "YSTZ", "SJLTZ", "BPS", "MGJYXJJE"]),
       "cn_holders": ("RPT_HOLDERNUM_DET", "END_DATE", "HOLD_NOTICE_DATE", ["HOLDER_NUM", "HOLDER_NUM_RATIO", "AVG_MARKET_CAP"])}
cli = httpx.Client(timeout=25)


def page(rn, flt, cols, p):
    for i in range(6):
        try:
            r = cli.get(U, params={"reportName": rn, "columns": ",".join(cols), "filter": flt, "pageSize": 500, "pageNumber": p,
                                   "sortColumns": "SECURITY_CODE", "sortTypes": 1, "source": "WEB", "client": "WEB"}).json()
            x = r.get("result")
            return (x["pages"], x["data"]) if x else (0, [])
        except (httpx.HTTPError, ValueError):
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(flt)


def job(a):
    name, q = a
    rn, pc, nc, vals = CFG[name]
    f = RAW / name / f"{q}.json"
    if f.exists():
        return
    flt = (f"({pc}='{q}')" if name == "cn_report" else f"({pc}>'{q[0]}')({pc}<='{q[1]}')") if isinstance(q, str) else f"({pc}>'{q[0]}')({pc}<='{q[1]}')"
    flt += f"({nc}<'2026-05-01')"
    f = RAW / name / (q if isinstance(q, str) else q[1])
    f = f.with_suffix(".json")
    if f.exists():
        return
    cols = ["SECURITY_CODE", pc, nc, *vals]
    n, d = page(rn, flt, cols, 1)
    for p in range(2, n + 1):
        d += page(rn, flt, cols, p)[1]
    f.write_text(json.dumps(d))


def main():
    qs = [f"{y}-{m}" for y in range(2008, 2027) for m in ("03-31", "06-30", "09-30", "12-31") if f"{y}-{m}" < "2026-04"]
    for n in CFG:
        (RAW / n).mkdir(parents=True, exist_ok=True)
    jobs = [("cn_report", q) for q in qs] + [("cn_holders", (a, b)) for a, b in zip(qs[:-1], qs[1:])] + [("cn_holders", ("2026-03-31", "2026-04-30"))]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(job, jobs))
    for n, (_, pc, nc, vals) in CFG.items():
        d = [r for f in (RAW / n).glob("*.json") for r in json.loads(f.read_text())]
        df = pl.DataFrame([{"code": r["SECURITY_CODE"], "period": r[pc][:10], "notice": (r[nc] or "")[:10], **{v.lower(): float(r[v]) if r[v] is not None else None for v in vals}} for r in d],
                          infer_schema_length=None)
        df = df.filter(pl.col("notice") != "", pl.col("code").str.slice(0, 2).is_in(["60", "00"])).unique(["code", "period"], keep="first")
        df = df.with_columns((pl.col("notice") + " 16:00:00").str.to_datetime(time_zone="UTC").alias("ts"))
        lake.write(n, df.sort("code", "period"), ts_col="ts", part="all")
        print(n, df.shape, df["code"].n_unique(), df["period"].min(), df["notice"].max())


if __name__ == "__main__":
    main()
