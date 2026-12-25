"""D55：逐页回翻官方 Telegram 频道网页预览，保留 2026-05-01 以前与下架、监控标签有关的贴子，核对公告首次发布时间。
写 data/raw/deep10_exann/tgw_<频道>.json。用法：deep10_tgwalk.py <频道> <起始日期 YYYY-MM-DD> [最大页数]"""
import html
import json
import re
import sys
import time

import httpx

from lab.paths import raw_dir

R = raw_dir() / "deep10_exann"; C = httpx.Client(timeout=40, headers={"User-Agent": "Mozilla/5.0"}, follow_redirects=True)
ch, lo = sys.argv[1], sys.argv[2]; mx = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
P = R / f"tgw_{ch}.json"; st = json.loads(P.read_text(encoding="utf8")) if P.exists() else {"before": None, "n": 0, "posts": []}
b = st["before"]; n = st["n"]; fail = 0
for k in range(mx):
    try: r = C.get(f"https://t.me/s/{ch}", params={"before": b} if b else {})
    except httpx.HTTPError: r = None
    if r is None or r.status_code != 200:
        fail += 1; time.sleep(min(60, 3 * 2 ** fail))
        if fail > 6: print("停", r and r.status_code); break
        continue
    fail = 0; ids = []; dt = None
    for x in re.split(r'(?=<div class="tgme_widget_message_wrap)', r.text)[1:]:
        m = re.search(r'data-post="[^"/]+/(\d+)"', x); d = re.findall(r'<time datetime="([^"]+)"', x)
        if not m or not d: continue
        i = int(m[1]); ids.append(i); d = d[-1]; dt = min(dt or d, d); n += 1; tx = re.search(r'<div class="tgme_widget_message_text[^>]*>(.*?)</div>', x, re.S)
        if d >= "2026-05-01" or not tx: continue
        s = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<br/?>", "\n", tx[1])))
        if re.search(r"delist|monitoring tag|remov|discontinu|cease", s, re.I): st["posts"].append({"id": i, "t": d, "text": s[:1500], "links": re.findall(r'href="(https?://[^"]+)"', tx[1])})
    if not ids or (b and min(ids) >= b): break
    b = min(ids); st["before"], st["n"] = b, n
    if k % 50 == 0: P.write_text(json.dumps(st, ensure_ascii=False), encoding="utf8"); print(ch, k, b, dt, len(st["posts"]), flush=True)
    if dt < lo: break
    time.sleep(.35)
P.write_text(json.dumps(st, ensure_ascii=False), encoding="utf8"); print("完成", ch, b, dt, len(st["posts"]), n, flush=True)
