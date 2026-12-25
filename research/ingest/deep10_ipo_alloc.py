"""D02：新股网下初步配售结果公告（巨潮 PDF，逐户获配明细）→ d10_ipo_alloc（只保留公募基金类名称的行）。
  python research/ingest/deep10_ipo_alloc.py list      # 公告清单 → raw/deep10_cninfo/list.csv
  python research/ingest/deep10_ipo_alloc.py down      # 下载 PDF → lab-data/deep10/d02_ipo_pdf/
  uv run --with pymupdf python research/ingest/deep10_ipo_alloc.py parse   # 解析基金类配售对象的获配明细 → d10_ipo_alloc（ts = 上市日）
只取 2023-02-01～2026-04-28 公告的发行：起点是下面 lst() 里写死的检索起点，不是巨潮的数据边界。"""
import csv
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import httpx
import polars as pl

from lab import lake
from lab.paths import raw_dir

RAW = raw_dir() / "deep10_cninfo"
RAW.mkdir(parents=True, exist_ok=True)
PDF = Path("C:/Users/79275/lab-data/deep10/d02_ipo_pdf")
C = httpx.Client(timeout=120, headers={"User-Agent": "Mozilla/5.0", "Referer": "http://www.cninfo.com.cn/new/fulltextSearch"}, follow_redirects=True)


def lst():
    rows, a = {}, date(2023, 2, 1)
    while a <= date(2026, 4, 28):
        b = min((a.replace(day=1) + timedelta(days=32)).replace(day=1) - timedelta(days=1), date(2026, 4, 28))
        p = 1
        while True:
            for i in range(5):
                try:
                    r = C.post("http://www.cninfo.com.cn/new/hisAnnouncement/query", data=dict(
                        pageNum=p, pageSize=30, column="szse", tabName="fulltext", plate="", stock="", searchkey="网下初步配售结果", secid="",
                        category="", trade="", seDate=f"{a}~{b}", sortName="", sortType="", isHLtitle="false")).json()
                    break
                except (httpx.HTTPError, ValueError):
                    time.sleep(3 * (i + 1))
            for x in r["announcements"] or []:
                if re.search("初步配售结果", x["announcementTitle"]) and "可转" not in x["announcementTitle"]:
                    rows.setdefault(x["adjunctUrl"], (x["secCode"], x["secName"], x["announcementTitle"], x["adjunctUrl"], x["adjunctSize"]))
            p += 1
            time.sleep(0.5)
            if not r["hasMore"]:
                break
        a = b + timedelta(days=1)
    with open(RAW / "list.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["code", "name", "title", "url", "kb"])
        w.writerows(rows.values())
    print(len(rows), "份公告，合计 MB", sum(r[4] for r in rows.values()) / 1024)


def down():
    PDF.mkdir(parents=True, exist_ok=True)

    def one(r):
        p = PDF / f"{r['code']}_{r['url'].split('/')[-1]}"
        if p.exists() and p.stat().st_size > 10000:
            return 1
        for i in range(5):
            try:
                x = C.get("http://static.cninfo.com.cn/" + r["url"])
                if x.status_code == 200 and x.content[:4] == b"%PDF":
                    p.write_bytes(x.content)
                    return 1
            except httpx.HTTPError:
                pass
            time.sleep(3 * (i + 1))
        print("下载失败", r["code"], r["url"], flush=True)
        return 0
    R = list(csv.DictReader(open(RAW / "list.csv", encoding="utf-8")))
    with ThreadPoolExecutor(3) as ex:
        print("下载", sum(ex.map(one, R)), "/", len(R))


def px():
    d = lake.scan("d10_ipo").select("SECURITY_CODE", "ISSUE_PRICE", "OFFLINE_VAP_RATIO", "ts").collect()
    return {r[0]: r[1:] for r in d.iter_rows()}


# 每条明细里，配售对象名称以"基金"结尾，后面跟（可选）账户号、（可选）类别，再跟申购量、获配股数、金额；账户号也可能在名称前面，不影响
ANCHOR = re.compile(r"基\s*金(?:\s*[（(]\s*[A-Za-z\u4e00-\u9fff]+\s*[)）])?\s*(?=(?:[A-Z]\d{9}|0\d{9}|\d+(?:\.\d+)?)\s)")


def parse_one(a):
    import pymupdf
    path, code, price, ratio = a
    doc = pymupdf.open(path)
    t = "\n".join(p.get_text() for p in doc)
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    t = re.sub(r"([A-Z]\d{8})\s*\n\s*(\d)\s*\n", r"\1\2\n", t)  # 账户号末位被折到下一行（688809）
    out, bad = [], 0
    for x in ANCHOR.finditer(t):
        head = re.sub(r"\s+", "", t[max(0, x.start() - 160):x.end()])[-90:]
        nums, cls = [], ""
        for k, tok in enumerate(re.findall(r"\S+", t[x.end():x.end() + 220])):
            if k == 0 and re.fullmatch(r"[A-Z]\d{9}|0\d{9}", tok):
                continue
            if re.fullmatch(r"\d+(?:\.\d+)?", tok):
                nums.append(float(tok))
            elif m := re.fullmatch(r"([A-C])\d?类?", tok):
                cls = m.group(1)
                if nums:
                    break
            elif tok not in ("-", "—"):
                break
        sh = [n for n in nums if n == int(n) and n > 0 and any(abs(n * price - y) < max(1.0, 0.0002 * y) for y in nums if y != n)]
        if not sh and len(nums) >= 2 and nums[0] > 0 and 0.2 < nums[1] / (nums[0] * 1e4) / (ratio / 100) < 5:
            sh = [nums[1]]  # 没有金额列的版式：第二个数是获配股数，用网下中签率核对数量级
        if not sh:
            bad += 1
            continue
        out.append((code, head, cls, nums[0], max(sh)))
    return code, out, bad, len(doc), len(t)


def parse():
    P = px()
    jobs = []
    for r in csv.DictReader(open(RAW / "list.csv", encoding="utf-8")):
        if r["code"] in P and P[r["code"]][1]:
            jobs.append((str(PDF / f"{r['code']}_{r['url'].split('/')[-1]}"), r["code"], *P[r["code"]][:2]))
        else:
            print("跳过（封存前没上市，或没有网下数据）", r["code"], r["name"])
    rows, log = [], []
    with ProcessPoolExecutor(2) as ex:
        for code, o, bad, np_, nt in ex.map(parse_one, jobs, chunksize=4):
            log.append((code, len(o), bad, np_, nt))
            rows += [x for x in o if "私募" not in x[1][-30:]]
    d = pl.DataFrame(rows, schema=["code", "who", "cls", "apply_wan", "shares"], orient="row").unique(["code", "who"], keep="first", maintain_order=True)
    # 整份公告都没有类别列的（301203、301488）：公募属于 A 类，配售比例达到该公告中位数的记 A，更低的记 B
    r = pl.col("shares") / pl.col("apply_wan")
    d = d.with_columns(cls=pl.when((pl.col("cls") == "").all().over("code")).then(pl.when(r >= 0.98 * r.median().over("code")).then(pl.lit("A")).otherwise(pl.lit("B"))).otherwise(pl.col("cls")))
    ts = pl.DataFrame({"code": list(P), "ts": [v[2] for v in P.values()], "price": [v[0] for v in P.values()]})
    d = d.join(ts.with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC"))), on="code")
    lake.write("d10_ipo_alloc", d, ts_col="ts", part="all")
    pl.DataFrame(log, schema=["code", "n", "bad", "pages", "chars"], orient="row").write_csv(RAW / "parse_log.csv")
    print("公告", len(jobs), "行", d.height, "解析不出", sum(b for _, _, b, *_ in log), "不足 500 行的", [x for x in log if x[1] < 500])


if __name__ == "__main__":
    {"list": lst, "down": down, "parse": parse}[sys.argv[1]]()
