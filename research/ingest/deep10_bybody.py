"""D55：Bybit 下架公告正文（页面内嵌的 articleDetail）。写 data/raw/deep10_exann/bybit_detail.json：{url: {title, date, keys, text}}。"""
import json
import re
import time

import httpx

from lab.paths import raw_dir

R = raw_dir() / "deep10_exann"; C = httpx.Client(timeout=40, headers={"User-Agent": "Mozilla/5.0"}, follow_redirects=True); P = R / "bybit_detail.json"
D = json.loads(P.read_text(encoding="utf8")) if P.exists() else {}
def tx(o): return (o.get("text", "") + " ".join(tx(x) for x in o.get("children", []))) if isinstance(o, dict) else ""
for a in json.load(open(R / "bybit.json", encoding="utf8")):
    u = a["url"]
    if u in D or re.search(r"perpetual|contract|leveraged|collateral|grid bot|earn|alpha:|cfds|relisting|swap", a["title"], re.I): continue
    for i in range(5):
        try:
            r = C.get(u)
            if r.status_code == 200: break
        except httpx.HTTPError: r = None
        time.sleep(3 * 2 ** i)
    if r is None or r.status_code != 200: print("失败", u); continue
    m = re.search(r'__NEXT_DATA__" type="application/json">(.*?)</script>', r.text, re.S); d = json.loads(m[1])["props"]["pageProps"].get("articleDetail")
    if not d: print("无正文", u); continue
    s = json.dumps({k: v for k, v in d.items()}, ensure_ascii=False); D[u] = {"title": d.get("title"), "date": d.get("date"), "keys": {k: v for k, v in d.items() if isinstance(v, (str, int))}, "text": re.sub(r"\s+", " ", " ".join(re.findall(r'"text": "((?:[^"\\]|\\.)*)"', s)))}
    time.sleep(.7)
P.write_text(json.dumps(D, ensure_ascii=False), encoding="utf8"); print(len(D))
