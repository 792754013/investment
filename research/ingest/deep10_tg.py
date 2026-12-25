"""D55：交易所官方 Telegram 频道的公开网页预览（t.me/s/），用来核对公告的首次发布时间。
只保留 2026-05-01 以前、正文含 delist / monitoring / 下架类字样的贴子。写 data/raw/deep10_exann/tg_<频道>.json。
用法：deep10_tg.py <频道> <查询词> [<查询词> ...]"""
import html
import json
import re
import sys
import time

import httpx

from lab.paths import raw_dir

R = raw_dir() / "deep10_exann"; C = httpx.Client(timeout=40, headers={"User-Agent": "Mozilla/5.0"}, follow_redirects=True)


def page(ch, q, before=None):
    for i in range(6):
        try:
            r = C.get(f"https://t.me/s/{ch}", params={"q": q} | ({"before": before} if before else {}))
            if r.status_code == 200: return r.text
        except httpx.HTTPError: pass
        time.sleep(3 * 2 ** i)
    raise RuntimeError(ch)


ch = sys.argv[1]; out = {}
for q in sys.argv[2:]:
    b = None; n = 0
    while True:
        t = page(ch, q, b); bl = re.split(r'(?=<div class="tgme_widget_message_wrap)', t)[1:]; ids = []
        for x in bl:
            m = re.search(r'data-post="[^"/]+/(\d+)"', x); d = re.search(r'<time datetime="([^"]+)" class="time"', x) or re.search(r'<time datetime="([^"]+)"', x)
            if not m or not d: continue
            i = int(m[1]); ids.append(i); tx = re.search(r'<div class="tgme_widget_message_text[^>]*>(.*?)</div>', x, re.S); s = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<br/?>", "\n", tx[1]))) if tx else ""
            if d[1] < "2026-05-01": out[i] = {"id": i, "t": d[1], "text": s, "links": re.findall(r'href="(https?://[^"]+)"', tx[1]) if tx else [], "edited": "edited" in x}
        n += 1
        if not ids or (b is not None and min(ids) >= b): break
        b = min(ids); time.sleep(.7)
    print(ch, q, "页", n, "累计", len(out), min(v["t"] for v in out.values()) if out else None, flush=True)
(R / f"tg_{ch}.json").write_text(json.dumps(sorted(out.values(), key=lambda v: v["id"]), ensure_ascii=False), encoding="utf8")
