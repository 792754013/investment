"""D55：把交易所公告整理成事件表和候选永续表，写进数据湖。只用公告时间和公告之前的价格、成交额，不算任何公告后的收益。
events：d10_ex_events（ts 公告首次发布、grp=okx/bybit/tag/tag0/bn、tok、title、chk 正文或 Telegram 是否核对上）。
perps：d10_ex_perp（每个事件币 × 可能的永续：ven=bn/ok/by、sym、mult 倍数、qv24 公告前 24 小时成交额、nh 有价小时数、pperp 换算后的公告前价格、pspot 公告所参考的现货价格）。
min：d10_ex_min（候选永续公告前 30 分钟到公告后 73 小时的 1 分钟线；by 来自 Bybit v5，bn 来自 data.binance.vision，ok 直接用已有的 okx_swap_1m）。
fund：d10_ex_fund（Bybit 候选永续公告后 4 天内的资金费）。
原始公告由 deep10_exann/exbody/bybody/tgwalk 下载。用法：deep10_exevents.py events|perps|min|fund"""
import io
import json
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import httpx
import polars as pl

from lab import lake
from lab.paths import raw_dir

c = pl.col; R = raw_dir() / "deep10_exann"; END = datetime(2026, 5, 1, tzinfo=UTC); U = pl.Datetime("us", "UTC")
J = lambda n: json.loads((R / n).read_text(encoding="utf8")); ms = lambda x: datetime.fromtimestamp(int(x) / 1000, UTC)
PEG = {"WBTC", "PAXG", "EURT", "USDC", "BUSD", "USDT", "DAI", "CUSD", "MUSD", "BRZ", "BTC", "ETH", "EUR", "USD", "FDUSD", "TUSD", "VAI"}  # 稳定币、锚定币、主流计价币
words = lambda s: [w for w in re.findall(r"\b[0-9A-Z]{1,12}\b", s) if w not in ("ON", "AND", "OKX")]


def okx():
    B = J("body_okx.json")
    for a in J("okx.json"):
        if "spot" not in a["title"].lower(): continue
        b = B.get(a["url"], "").split("Execution time")[0]; pr = set(re.findall(r"\b([A-Z0-9]{1,12})\s?[/-]\s?USDT\b", b)); tk = words(re.sub(r"USD\S*/USD\S*|spot.*", "", a["title"].replace("OKX", ""))) if "several" not in a["title"] else sorted(pr)
        for w in tk:
            if w not in PEG: yield ("okx", ms(a["pTime"]), w, a["title"], w in pr)


def bybit():
    D = J("bybit_detail.json"); T = J("tgw_Bybit_Announcements.json")["posts"]
    for a in J("bybit.json"):
        if a["url"] not in D or not re.search(r"^(Notice on )?(Delisting (of|\d+)|Bybit to Delist)", a["title"], re.I) or re.search("Alpha|Margin|early", a["title"], re.I): continue
        x = D[a["url"]]["text"]; pr = set(re.findall(r"\b([A-Z0-9]{1,12})/USDT\b", x)); tl = re.sub(r"Bybit to Delist|and Support.*|on Bybit.*|Notice on|Delisting of", "", a["title"])
        tk = words(tl) if not re.search(r"Spot (trading )?pairs|/", a["title"]) else (sorted(pr) if re.search(r"\d+ Spot (trading )?pairs", a["title"], re.I) else [])  # 只下架个别交易对的不算
        if pr: tk = [w for w in tk if w in pr]
        tk = [w for w in tk if w not in PEG]
        if not tk: continue
        d0 = ms(a["dateTimestamp"]); q = [datetime.fromisoformat(p["t"]) for p in T if abs((datetime.fromisoformat(p["t"]) - d0).total_seconds()) < 8 * 86400 and re.search("delist", p["text"], re.I) and sum(bool(re.search(r"\b" + w + r"\b", p["text"])) for w in tk) >= max(1, len(tk) * .5)]
        k = [ms(a["publishTime"])] if a.get("publishTime") else []; t = min(q + k) if q + k else None
        if t is None: print("无可靠时间", a["title"]); continue
        for w in tk: yield ("bybit", t, w, a["title"], bool(q))


def tag():
    B = J("body_binance.json")
    for a in J("binance_49.json"):
        if not re.search(r"Extend the Monitoring Tag|Introducing Seed Tags & Monitoring", a["title"]): continue
        s = a["title"]; m = re.search(r"Extend the Monitoring Tag to (?:Include )?(.*?)(?:,? and Remove|, Remove| on \d{4})", s); g = "tag" if m else "tag0"
        for w in (words(m[1]) if m else re.findall(r"\(([A-Z0-9]{2,10})\)", re.split(r"Monitoring Tag , which will be applied", B[a["code"]])[1].split("Seed Tag")[0])):
            if w not in PEG: yield (g, ms(a["releaseDate"]), w, s, True)


def bn():
    n = lake.scan("news_items").filter((c("source") == "binance_delist") & c("title").str.contains(r"(?i)^Binance (Will Delist|Announced the .* Vote to Delist)") & ~c("title").str.contains("(?i)option|futures|margin|pairs")).sort("known_at").collect()
    for t, s in n.select("known_at", "title").iter_rows():
        z = re.split(r"(?i)will delist", s)[-1]; z = re.split(r" on \d| \(", z)[0]
        for w in re.findall(r"\b[0-9A-Z]{2,12}\b", z):
            if w not in ("BUSD", "USDT", "ON", "AND"): yield ("bn", t, w, s, True)



def events():
    d = pl.DataFrame([(g, t, w, s, f) for fn in (okx, bybit, tag, bn) for g, t, w, s, f in fn()], schema={"grp": pl.String, "ts": U, "tok": pl.String, "title": pl.String, "chk": pl.Boolean}, orient="row").unique(["grp", "ts", "tok"]).filter(c("ts") < END).sort("grp", "ts", "tok")
    lake.write("d10_ex_events", d, ts_col="ts", part="all"); print(d.group_by("grp").agg(pl.len(), c("ts").n_unique().alias("公告"), c("ts").min().alias("起"), c("ts").max().alias("止")))


H = httpx.Client(timeout=40, headers={"User-Agent": "Mozilla/5.0"})
def by(path, **p):
    for i in range(7):
        try: j = H.get("https://api.bybit.com/v5/market/" + path, params=p).json()
        except (httpx.HTTPError, ValueError): j = {"retCode": -1}
        if j["retCode"] in (0, 10001): time.sleep(.05); return (j.get("result") or {}).get("list") or []
        time.sleep(2 ** i)
    raise RuntimeError(p)


def perps():
    ev = lake.scan("d10_ex_events").collect(); bid = set(lake.scan("bn_swap_1h").select(c("inst_id").unique()).collect()["inst_id"]); oid = set(lake.scan("okx_swap_1h").select(c("inst_id").unique()).collect()["inst_id"]); osp = set(lake.scan("okx_spot_1h").select(c("inst_id").unique()).collect()["inst_id"])
    bys = set(re.findall(r'href="([^"]+)/"', H.get("https://public.bybit.com/trading/").text)); print("Bybit 归档合约", len(bys)); rows = []
    for e in ev.iter_rows(named=True):
        w = e["tok"]; h = e["ts"].replace(minute=0, second=0, microsecond=0)
        for m in (1, 1000, 10000, 100000, 1000000):
            for p in {("" if m == 1 else str(m)) + w + "USDT"} | ({"1M" + w + "USDT"} if m == 1000000 else set()) | ({"SHIB1000USDT"} if w == "SHIB" and m == 1000 else set()) | ({"NEIROETHUSDT"} if w == "NEIRO" and m == 1 else set()):
                if p in bid: rows.append((e["grp"], e["ts"], w, "bn", p, m, h))
                if p in bys: rows.append((e["grp"], e["ts"], w, "by", p, m, h))
        if w + "-USDT-SWAP" in oid: rows.append((e["grp"], e["ts"], w, "ok", w + "-USDT-SWAP", 1, h))
    k = pl.DataFrame(rows, schema={"grp": pl.String, "ts": U, "tok": pl.String, "ven": pl.String, "sym": pl.String, "mult": pl.Int64, "h": U}, orient="row"); o = []
    def pre(ds, q, z):  # 公告所在小时之前的 24 根小时线
        ids = z["sym"].unique().to_list(); p = lake.scan(ds).filter(c("inst_id").is_in(ids)).select(t="ts", sym="inst_id", px="close", q=q).collect()
        return z.join(p, on="sym", how="left").filter((c("t") < c("h")) & (c("t") >= c("h") - timedelta(hours=24))).sort("t").group_by("grp", "ts", "tok", "ven", "sym", "mult").agg(qv24=c("q").sum(), nh=pl.len(), px=c("px").last())
    o += [pre("bn_swap_1h", "quote_volume", k.filter(c("ven") == "bn")), pre("okx_swap_1h", "vol_quote", k.filter(c("ven") == "ok"))]; z = []
    for r in k.filter(c("ven") == "by").iter_rows(named=True):
        e = int(r["h"].timestamp()) * 1000; L = by("kline", category="linear", symbol=r["sym"], interval="60", start=e - 24 * 3600000, end=e - 1, limit=24)
        if L: z.append(tuple(r[x] for x in ("grp", "ts", "tok", "ven", "sym", "mult")) + (sum(float(x[6]) for x in L), len(L), float(L[0][4])))
    o.append(pl.DataFrame(z, schema=o[0].schema, orient="row")); d = pl.concat([x.select(o[0].columns).cast({"nh": pl.Int64}) for x in o]).with_columns(pperp=c("px") / c("mult")).drop("px"); s = []
    for e in d.select("grp", "ts", "tok").unique().iter_rows(named=True):
        h = e["ts"].replace(minute=0, second=0, microsecond=0); v = None
        if e["grp"] == "okx" and e["tok"] + "-USDT" in osp: q = lake.scan("okx_spot_1h").filter((c("inst_id") == e["tok"] + "-USDT") & (c("ts") < h) & (c("ts") >= h - timedelta(hours=24))).sort("ts").select("close").collect(); v = q["close"][-1] if len(q) else None
        elif e["grp"] == "bybit": x = int(h.timestamp()) * 1000; L = by("kline", category="spot", symbol=e["tok"] + "USDT", interval="60", start=x - 24 * 3600000, end=x - 1, limit=24); v = float(L[0][4]) if L else None
        elif e["grp"] in ("tag", "tag0", "bn"): q = lake.scan("bn_spot_1d").filter((c("inst_id") == e["tok"] + "USDT") & (c("ts") < h.replace(hour=0)) & (c("ts") >= h - timedelta(days=3))).sort("ts").select("close").collect(); v = q["close"][-1] if len(q) else None
        s.append((e["grp"], e["ts"], e["tok"], v))
    d = d.join(pl.DataFrame(s, schema={"grp": pl.String, "ts": U, "tok": pl.String, "pspot": pl.Float64}, orient="row"), on=["grp", "ts", "tok"]).sort("grp", "ts", "tok", "ven"); lake.write("d10_ex_perp", d, ts_col="ts", part="all"); print(d.group_by("grp", "ven").agg(pl.len(), c("tok").n_unique()).sort("grp", "ven"))


def minutes():
    k = lake.scan("d10_ex_perp").filter(c("nh") >= 12).select("ts", "ven", "sym").unique().sort("ven", "sym", "ts").collect(); cols = ["ts", "open", "high", "low", "close", "vol_quote"]
    def one_by(r):
        a = r["ts"].replace(second=0, microsecond=0) - timedelta(minutes=30); b = min(r["ts"] + timedelta(hours=73), END); x = a; L = []
        while x < b:
            y = min(x + timedelta(minutes=1000), b); L += by("kline", category="linear", symbol=r["sym"], interval="1", start=int(x.timestamp() * 1000), end=int(y.timestamp() * 1000) - 1, limit=1000); x = y
        return [(ms(q[0]), *map(float, q[1:5]), float(q[6]), "by", r["sym"]) for q in L if ms(q[0]) < END]
    def one_bn(sd):
        s, day = sd; u = f"https://data.binance.vision/data/futures/um/daily/klines/{s}/1m/{s}-1m-{day}.zip"
        for i in range(6):
            try:
                r = H.get(u)
                if r.status_code == 404: return []
                if r.status_code == 200: break
            except httpx.HTTPError: pass
            time.sleep(2 ** i)
        T = zipfile.ZipFile(io.BytesIO(r.content)); return [(ms(q[0]), *map(float, q[1:5]), float(q[7]), "bn", s) for q in (l.split(",") for l in T.read(T.namelist()[0]).decode().splitlines()) if q[0].isdigit()]
    sch = {**{x: (U if x == "ts" else pl.Float64) for x in cols}, "ven": pl.String, "sym": pl.String}
    days = sorted({(r["sym"], (r["ts"] - timedelta(minutes=30) + timedelta(days=i)).date()) for r in k.filter(c("ven") == "bn").iter_rows(named=True) for i in range(5) if (r["ts"] - timedelta(minutes=30) + timedelta(days=i)).date() < END.date()}); print("bn 日文件", len(days), "by 段", k.filter(c("ven") == "by").height, flush=True)
    with ThreadPoolExecutor(3) as X:
        for v, f, it in (("bn", one_bn, days), ("by", one_by, list(k.filter(c("ven") == "by").iter_rows(named=True)))):
            d = pl.DataFrame([q for z in X.map(f, it) for q in z], schema=sch, orient="row").unique(["ts", "sym"]).sort("sym", "ts"); lake.write("d10_ex_min", d, ts_col="ts", part=v); print(v, d.height, d["sym"].n_unique(), flush=True)


def fund():
    k = lake.scan("d10_ex_perp").filter((c("nh") >= 12) & (c("ven") == "by")).select("ts", "sym").unique().sort("sym").collect(); o = []
    for r in k.iter_rows(named=True):
        b = min(r["ts"] + timedelta(hours=96), END); L = by("funding/history", category="linear", symbol=r["sym"], startTime=int((r["ts"] - timedelta(hours=24)).timestamp() * 1000), endTime=int(b.timestamp() * 1000) - 1, limit=200); o += [(ms(q["fundingRateTimestamp"]), r["sym"], float(q["fundingRate"])) for q in L]
        if not L: print("无资金费", r)
    d = pl.DataFrame(o, schema={"ts": U, "sym": pl.String, "funding_rate": pl.Float64}, orient="row").unique(["ts", "sym"]).sort("sym", "ts"); lake.write("d10_ex_fund", d, ts_col="ts", part="by"); print(d.height, d["sym"].n_unique())


if __name__ == "__main__": {"events": events, "perps": perps, "min": minutes, "fund": fund}[sys.argv[1]]()
