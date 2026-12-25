"""D55：交易所公告（OKX、Bybit 下架；Binance 全部新闻目录里的监控标签、下架公告）。
来源：OKX v5/support/announcements；Bybit v5/announcements/index；Binance bapi cms article。都是公开接口，不需要 Key。
2026-05-01 以后的公告下载后立刻丢弃，不落盘。原始 json 放 data/raw/deep10_exann/。
用法：deep10_exann.py okx|bybit|binance|bndetail"""
import json
import re
import sys
import time

import httpx

from lab.paths import raw_dir

R = raw_dir() / "deep10_exann"; R.mkdir(parents=True, exist_ok=True)
CUT = 1777593600000  # 2026-05-01 UTC 毫秒
C = httpx.Client(timeout=40, headers={"User-Agent": "Mozilla/5.0"}, follow_redirects=True)


def get(u, **p):
    for i in range(6):
        try:
            r = C.get(u, params=p)
            if r.status_code == 200: return r.json()
            print("状态", r.status_code, u, p.get("page") or p.get("pageNo"), flush=True)
        except httpx.HTTPError as e:
            print("重试", type(e).__name__, flush=True)
        time.sleep(3 * 2 ** i)
    raise RuntimeError(u)


def okx():
    out = []; types = sys.argv[2:] or ["announcements-delistings"]
    for ty in types:
        pg, tot = 1, 1
        while pg <= tot:
            j = get("https://www.okx.com/api/v5/support/announcements", annType=ty, page=pg)["data"][0]; tot = int(j["totalPage"]); out += [a for a in j["details"] if int(a["pTime"]) < CUT]; pg += 1; time.sleep(.6)
        print(ty, tot, len(out), flush=True)
    (R / "okx.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")


def bybit():
    out = []; pg = 1
    while True:
        j = get("https://api.bybit.com/v5/announcements/index", locale="en-US", type="delistings", limit=50, page=pg)["result"]; L = j["list"]
        out += [a for a in L if max(a.get("publishTime") or 0, a["dateTimestamp"]) < CUT]; pg += 1; time.sleep(.6)
        if not L or (pg - 1) * 50 >= j["total"]: break
    print("bybit", j["total"], len(out)); (R / "bybit.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")


def binance():
    for cat in (49, 161, 48, 51, 157, 93, 128):
        out = []; pg = 1; tot = 0
        while True:
            j = get("https://www.binance.com/bapi/composite/v1/public/cms/article/list/query", type=1, catalogId=cat, pageNo=pg, pageSize=50)["data"]["catalogs"]
            if not j: break
            k = j[0]; tot = k["total"]; out += [dict(a, cat=k["catalogName"]) for a in k["articles"] if a["releaseDate"] < CUT]
            if not k["articles"] or pg * 50 >= tot: break
            pg += 1; time.sleep(1)
        (R / f"binance_{cat}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf8"); z = [a for a in out if re.search("monitoring", a["title"], re.I)]
        print(cat, out[0]["cat"] if out else None, tot, len(out), "监控标签", len(z), flush=True)


if __name__ == "__main__": globals()[sys.argv[1]]()
