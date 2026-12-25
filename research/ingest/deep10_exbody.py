"""D55：下载 OKX / Bybit 现货下架公告和 Binance 监控标签公告的正文，抽取受影响的交易对。
写 data/raw/deep10_exann/body_<okx|bybit|binance>.json：{url: 正文}。用法：deep10_exbody.py okx|bybit|binance"""
import html
import json
import re
import sys
import time

import httpx

from lab.paths import raw_dir

R = raw_dir() / "deep10_exann"; C = httpx.Client(timeout=40, headers={"User-Agent": "Mozilla/5.0"}, follow_redirects=True); w = sys.argv[1]; P = R / f"body_{w}.json"
D = json.loads(P.read_text(encoding="utf8")) if P.exists() else {}
txt = lambda s: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<(script|style)[^>]*>.*?</\1>", "", s, flags=re.S))))
if w == "okx": U = [a["url"] for a in json.load(open(R / "okx.json", encoding="utf8")) if "spot" in a["title"].lower()]
elif w == "bybit": U = [a["url"] for a in json.load(open(R / "bybit.json", encoding="utf8")) if not re.search(r"perpetual|contract|leveraged|collateral|grid bot|earn|alpha:|cfds", a["title"], re.I)]
else: U = [a["code"] for a in json.load(open(R / "binance_49.json", encoding="utf8")) if re.search("monitoring", a["title"], re.I)]
for u in U:
    if u in D: continue
    for i in range(5):
        try:
            r = C.get(u if u[:4] == "http" else "https://www.binance.com/bapi/composite/v1/public/cms/article/detail/query?articleCode=" + u)
            if r.status_code == 200: break
        except httpx.HTTPError: r = None
        time.sleep(3 * 2 ** i)
    if r is None or r.status_code != 200: print("失败", r and r.status_code, u); continue
    if w == "binance": b = r.json()["data"]["body"]; D[u] = re.sub(r"\s+", " ", " ".join(html.unescape(html.unescape(x)) for x in re.findall(r'"text":"((?:[^"\\]|\\.)*)"', b)))
    else: D[u] = txt(r.text) if len(txt(r.text)) > 400 else r.text[:60000]
    time.sleep(.7)
P.write_text(json.dumps(D, ensure_ascii=False), encoding="utf8"); print(w, len(U), len(D))
