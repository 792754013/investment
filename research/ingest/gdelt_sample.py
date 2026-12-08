"""GDELT 小样（2026-12-09，NEWS-step0-coding.md 第 15 节）：主流媒体能不能让首条提前。

GDELT 检索接口对本机限流，这里下载原始的 GKG 2.1 文件（每 15 分钟一个，含文章网址和页面标题），
只下两个窗口：FTX 2022-11-01～11-08、Terra 2022-05-04～05-09；只留标题或网址提到相关标的的文章，下完即删压缩包。
GDELT 的时间是它抓到文章的时间（15 分钟一档），可能晚于真实发布。
  uv run python research/ingest/gdelt_sample.py
输出 data/raw/news/gdelt_sample/hits.jsonl
"""

import csv
import io
import json
import re
import sys
import time
import urllib.request
import zipfile
from datetime import UTC, datetime, timedelta

from lab.paths import data_root

OUT = data_root() / "raw" / "news" / "gdelt_sample"
UA = "Mozilla/5.0 (compatible; personal-research-client)"
WINDOWS = {
    "FTX": (datetime(2022, 11, 1, tzinfo=UTC), datetime(2022, 11, 8, 12, tzinfo=UTC),
            re.compile(r"(?:^|\W)(?:FTX|FTT|Alameda|Bankman|SBF)(?:\W|$)|ftx|alameda|bankman", re.I)),
    "Terra": (datetime(2022, 5, 4, tzinfo=UTC), datetime(2022, 5, 9, 12, tzinfo=UTC),
              re.compile(r"(?:^|\W)(?:Terra\w*|LUNA|UST|TerraUSD|Do Kwon|Anchor Protocol)(?:\W|$)|terra|terrausd|do-kwon", re.I)),
}
csv.field_size_limit(sys.maxsize)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "hits.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["file"] for l in out.read_text().splitlines() if l.strip()}
    with out.open("a") as fh:
        for name, (lo, hi, rx) in WINDOWS.items():
            t = lo
            while t < hi:
                stamp = t.strftime("%Y%m%d%H%M%S")
                t += timedelta(minutes=15)
                if stamp in done:
                    continue
                url = f"http://data.gdeltproject.org/gdeltv2/{stamp}.gkg.csv.zip"
                try:
                    raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=120).read()
                    z = zipfile.ZipFile(io.BytesIO(raw))
                    text = z.read(z.namelist()[0]).decode("utf-8", "replace")
                except Exception as e:  # noqa: BLE001
                    fh.write(json.dumps({"file": stamp, "window": name, "error": str(e)[:100]}) + "\n")
                    continue
                hits, n = [], 0
                for row in csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE):
                    n += 1
                    if len(row) < 5:
                        continue
                    doc = row[4]
                    m = re.search(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", row[-1] if len(row) > 26 else "")
                    title = m.group(1) if m else ""
                    if rx.search(title) or rx.search(doc):
                        hits.append({"date": row[1], "domain": row[3], "url": doc, "title": title})
                fh.write(json.dumps({"file": stamp, "window": name, "n": n, "hits": hits}, ensure_ascii=False) + "\n")
                fh.flush()
                if stamp.endswith("000000"):
                    print(name, stamp, n, len(hits), flush=True)
                time.sleep(1)


if __name__ == "__main__":
    main()
