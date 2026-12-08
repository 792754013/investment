"""新闻事件源（docs/research/NEWS-plan.md 第 3 节），只抓新闻，不碰价格。

来源（2026-12-08 核实）：
  - Cointelegraph 按月文章 sitemap（robots.txt 允许），再对候选文章抓页面取发布时间和标题。
    GDELT 接口对本机持续限流；CoinDesk、The Block 的 robots.txt 不允许 Claude 类程序抓取，所以不用。
  - DeFiLlama hacks 和 protocols（被盗事件、项目 → 代币）。
  - Binance 公告的下架目录（catalogId=161）。
  - 2026-12-08 补充的四家媒体（robots.txt 允许、文章页有发布时间）：decrypt.co（2018 年起，published_time
    不带时区，对照 news-sitemap 确认是 UTC）、bitcoinist.com、newsbtc.com（部分旧文已删除并跳到首页，记为 gone）、
    u.today。cryptoslate、cryptonews 的 sitemap 返回 403；thedefiant 文章页 403；bitcoinmagazine 禁按年 sitemap；
    Blockworks 308、Crypto Briefing 403。这些都不用。

  - 2026-12-09 补充官方公告（用户同意，只取列表页的标题和发布时间）：SEC 新闻稿（列表 154 页，时间到秒；
    SEC 要求程序标识里带联系邮箱，从环境变量 SEC_CONTACT 读取，由用户本人设置，不写进代码）、CFTC 新闻稿（约 150 页）、
    司法部新闻稿接口（含各地检察官办公室，约 27.7 万条，只取标题、日期、摘要）、Bitcoin Core 的 RSS（含安全公告，只有日期）。
    SEC 诉讼公告（litigation releases）的标题只有当事人姓名，看不出是否涉及加密，不用。

命令（可断点续跑，原始文件在 data/raw/news/）：
  uv run python research/ingest/news_sources.py ct-sitemaps     # 约 2 分钟
  uv run python research/ingest/news_sources.py ct-pages        # 候选文章逐页抓，每秒 1 次，数小时
  uv run python research/ingest/news_sources.py media-sitemaps  # 四家媒体的 sitemap
  uv run python research/ingest/news_sources.py media-pages     # 四家并行，每家每秒 1 次
  uv run python research/ingest/news_sources.py defillama
  uv run python research/ingest/news_sources.py binance
  SEC_CONTACT=… uv run python research/ingest/news_sources.py sec   # SEC 新闻稿，邮箱由用户本人提供
  uv run python research/ingest/news_sources.py cftc
  uv run python research/ingest/news_sources.py doj             # 约 5,500 页，每秒 1 次，约 2 小时
  uv run python research/ingest/news_sources.py bitcoincore
  uv run python research/ingest/news_sources.py cryptopanic     # 公开合集（CC0，20 MB 的 rar），只取 2021 年后的媒体网站
  uv run python research/ingest/news_sources.py ingest          # 写入 lab.lake 的 news_items（按 known_at 自动切封存段）
"""

import gzip
import json
from html import unescape as html_unescape
import os
import re
import sys
import time
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl

from lab import lake
from lab.paths import data_root

RAW = data_root() / "raw" / "news"
UA = "Mozilla/5.0 (compatible; personal-research-client)"
CT_FIRST, CT_LAST, CT_PAGES_LAST = (2017, 1), (2026, 12), (2026, 4)  # 页面只抓到封存起点前一个月

# 候选文章的关键词（作用于 URL slug 的单词）。只为了缩小抓页范围，宽一些；正式分类见 r12_news_events.py。
CANDIDATE = re.compile(r"(?:^|-)(" + "|".join([
    r"hack\w*", r"exploit\w*", r"stolen", r"steal\w*", r"drain\w*", r"attack\w*", r"breach\w*", r"compromis\w*",
    r"sue[sd]?", r"lawsuits?", r"charge[sd]?", r"indict\w*", r"arrest\w*", r"bans?", r"banned", r"crackdown",
    r"probes?", r"investigat\w*", r"subpoena\w*", r"fine[sd]?", r"penalt\w*", r"sanction\w*", r"halt\w*",
    r"suspend\w*", r"paus\w*", r"insolven\w*", r"bankrupt\w*", r"chapter", r"freez\w*", r"frozen", r"delist\w*",
    r"depeg\w*", r"collaps\w*", r"scams?", r"fraud\w*", r"ponzi", r"rug\w*", r"vulnerab\w*", r"bugs?", r"flaws?",
    r"quantum", r"warn\w*", r"seiz\w*", r"raid\w*", r"wells", r"desist", r"shut\w*", r"outage\w*", r"default\w*",
    r"contagion", r"crisis", r"emergency", r"exit", r"denie[sd]", r"deny", r"refut\w*", r"debunk\w*", r"resum\w*",
    r"reimburs\w*", r"refund\w*", r"recover\w*", r"return\w*", r"settle\w*", r"dismiss\w*",
    # 2026-12-08 修订 1：用户举例的"AI 破解加密"一类基础性威胁，以及早期阶段的恐慌、传闻用词
    r"cryptograph\w*", r"encrypt\w*", r"ecdsa", r"elliptic", r"sha-?256", r"private-keys?", r"signatures?",
    r"crack\w*", r"break", r"breaks", r"breaking", r"broke", r"broken", r"double-spend\w*", r"chain-split",
    r"threat\w*", r"fears?", r"feared", r"panic\w*", r"fud",
    # 修订 2：脱锚、挤兑、提币类的早期报道（Terra 2022-05-07～09 的报道原来没进候选）
    r"peg", r"pegs", r"pegged", r"unpeg\w*", r"re-?peg\w*", r"bank-run", r"run-on", r"withdrawals?",
    # 修订 3（2026-12-09）：流动性 / 偿付压力
    r"solvency", r"crunch", r"liquidity-(?:issues?|problems?|concerns?|fears?|shortfall)",
]) + r")(?:-|$)")


def get(url: str, timeout=60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def months(first, last):
    y, m = first
    while (y, m) <= last:
        yield y, m
        y, m = (y + (m == 12), m % 12 + 1)


# ---------------- Cointelegraph ----------------

def ct_sitemaps() -> None:
    d = RAW / "cointelegraph" / "sitemaps"
    d.mkdir(parents=True, exist_ok=True)
    for y, m in months(CT_FIRST, CT_LAST):
        f = d / f"{y}-{m:02d}.xml"
        if f.exists():
            continue
        try:
            f.write_bytes(get(f"https://cointelegraph.com/sitemap/articles/{y}-{m:02d}.xml"))
        except Exception as e:  # noqa: BLE001
            print("失败", y, m, e, flush=True)
        time.sleep(1)
    print("sitemap 文件数", len(list(d.glob("*.xml"))))


def ct_urls() -> pl.DataFrame:
    rows = []
    for f in sorted((RAW / "cointelegraph" / "sitemaps").glob("*.xml")):
        for loc in re.findall(r"<loc>([^<]+)</loc>", f.read_text(encoding="utf-8")):
            sec, _, slug = loc.removeprefix("https://cointelegraph.com/").partition("/")
            rows.append({"month": f.stem, "section": sec, "slug": slug, "url": loc})
    return pl.DataFrame(rows).unique("url", keep="first")


def ct_pages() -> None:
    out = RAW / "cointelegraph" / "pages.jsonl"
    done = set()
    if out.exists():
        done = {r["url"] for r in map(json.loads, filter(str.strip, out.read_text(encoding="utf-8").splitlines()))
                if r.get("published")}   # 出错或没取到时间的下次重抓
    u = ct_urls()
    last = f"{CT_PAGES_LAST[0]}-{CT_PAGES_LAST[1]:02d}"
    cand = u.filter((pl.col("section") == "news") & (pl.col("month") <= last)
                    & pl.col("slug").map_elements(lambda s: bool(CANDIDATE.search(s)), return_dtype=pl.Boolean))
    todo = [r for r in cand.iter_rows(named=True) if r["url"] not in done]
    print("新闻文章", u.filter(pl.col("section") == "news").height, "候选", cand.height, "待抓", len(todo), flush=True)
    with out.open("a", encoding="utf-8") as fh:
        for i, r in enumerate(todo):
            rec = {"url": r["url"], "month": r["month"], "slug": r["slug"]}
            try:
                html = get(r["url"]).decode("utf-8", "replace")
                m = re.search(r'"datePublished":"([^"]+)"', html) or re.search(r'article:published_time" content="([^"]+)"', html)
                t = re.search(r'<meta property="og:title" content="([^"]*)"', html)
                rec |= {"published": m.group(1) if m else None, "title": t.group(1) if t else None}
            except Exception as e:  # noqa: BLE001
                rec |= {"error": str(e)[:200]}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 200 == 0:
                print(i, len(todo), datetime.now(UTC).isoformat(timespec="seconds"), flush=True)
            time.sleep(1)


# ---------------- 其他媒体（WordPress 一类的 sitemap 索引） ----------------

MEDIA = {  # 站点 → (sitemap 索引, 文章 sitemap 的匹配, 排除的路径)
    "decrypt": ("https://decrypt.co/sitemap_index.xml", r"/post-sitemap\d*\.xml$", r"^/(es|fr|de|it|pt|jp|kr|tr|id)/"),
    "bitcoinist": ("https://bitcoinist.com/sitemap_index.xml", r"/post-sitemap\d*\.xml$", r"sponsored|press-release"),
    "newsbtc": ("https://www.newsbtc.com/sitemap_index.xml", r"/post-sitemap\d*\.xml$", r"^/(sponsored|press-releases?|es)/"),
    "utoday": ("https://u.today/sitemap.xml", r"sitemap\.xml\?page=\d+$", r"^/(market-releases|crypto-rewards|press-releases?)/"),
}


def media_sitemaps() -> None:
    for site, (index, pat, _) in MEDIA.items():
        d = RAW / site / "sitemaps"
        d.mkdir(parents=True, exist_ok=True)
        subs = [u.replace("&amp;", "&") for u in re.findall(r"<loc>([^<]+)</loc>", get(index).decode("utf-8", "replace"))]
        subs = [u for u in subs if re.search(pat, u)]
        for u in subs:
            f = d / (re.sub(r"\W+", "_", u.split("/")[-1]) + ".xml")
            if f.exists():
                continue
            try:
                f.write_bytes(get(u))
            except Exception as e:  # noqa: BLE001
                print("失败", site, u, e, flush=True)
            time.sleep(1)
        print(site, "sitemap 文件数", len(list(d.glob("*.xml"))), flush=True)


def media_urls(site: str) -> pl.DataFrame:
    excl = re.compile(MEDIA[site][2])
    rows = []
    for f in sorted((RAW / site / "sitemaps").glob("*.xml")):
        for loc in re.findall(r"<loc>([^<]+)</loc>", f.read_text(encoding="utf-8", errors="replace")):
            path = re.sub(r"^https?://[^/]+", "", loc)
            slug = [x for x in path.split("/") if x]
            if not slug or excl.search(path):
                continue
            rows.append({"slug": slug[-1], "url": loc})
    return pl.DataFrame(rows).unique("url", keep="first")


def media_pages_one(site: str, shard: tuple[int, int] = (0, 1)) -> None:
    """shard=(i, n)：只抓待抓列表的第 i 份（共 n 份）。decrypt 未缓存的页面要服务器现生成（3～18 秒），
    所以开 3 份并发；合计仍不到每秒 1 次。各份追加写同一个文件，每行一次写入。"""
    out = RAW / site / "pages.jsonl"
    done = set()
    if out.exists():
        done = {r["url"] for r in map(json.loads, filter(str.strip, out.read_text(encoding="utf-8").splitlines()))
                if r.get("published") or r.get("gone")}
    u = media_urls(site)
    cand = u.filter(pl.col("slug").map_elements(lambda s: bool(CANDIDATE.search(s)), return_dtype=pl.Boolean))
    todo = [r for r in cand.iter_rows(named=True) if r["url"] not in done][shard[0]::shard[1]]
    print(site, shard, "文章", u.height, "候选", cand.height, "待抓", len(todo), flush=True)
    with out.open("a", encoding="utf-8") as fh:
        for i, r in enumerate(todo):
            rec = {"url": r["url"], "slug": r["slug"]}
            try:
                req = urllib.request.Request(r["url"], headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
                with urllib.request.urlopen(req, timeout=60) as resp:   # 不压缩时 decrypt 每页要 4 秒多
                    body = resp.read()
                    if resp.headers.get("Content-Encoding") == "gzip":
                        body = gzip.decompress(body)
                    final, html = resp.geturl(), body.decode("utf-8", "replace")
                if final.rstrip("/").count("/") <= 2:      # 跳到首页：文章已删除
                    rec["gone"] = True
                else:
                    m = (re.search(r'article:published_time" content="([^"]+)"', html)
                         or re.search(r'"datePublished": ?"([^"]+)"', html))
                    t = re.search(r'<meta property="og:title" content="([^"]*)"', html)
                    pub = m.group(1) if m else None
                    if pub and site == "decrypt" and not re.search(r"(Z|[+-]\d\d:?\d\d)$", pub):
                        pub += "+00:00"                       # decrypt 不带时区，实为 UTC
                    rec |= {"published": pub, "title": t.group(1) if t else None}
            except Exception as e:  # noqa: BLE001
                rec |= {"error": str(e)[:200]}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 500 == 0:
                print(site, i, len(todo), datetime.now(UTC).isoformat(timespec="seconds"), flush=True)
            time.sleep(1)


def media_pages() -> None:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(len(MEDIA)) as ex:
        list(ex.map(media_pages_one, MEDIA))


# ---------------- DeFiLlama、Binance ----------------

def defillama() -> None:
    d = RAW / "defillama"
    d.mkdir(parents=True, exist_ok=True)
    for name, url in (("hacks", "https://api.llama.fi/hacks"), ("protocols", "https://api.llama.fi/protocols"),
                      ("chains", "https://api.llama.fi/v2/chains")):
        (d / f"{name}.json").write_bytes(get(url, timeout=120))
        time.sleep(1)
    print("hacks", len(json.loads((d / "hacks.json").read_text())))


def binance() -> None:
    d = RAW / "binance_announce"
    d.mkdir(parents=True, exist_ok=True)
    arts, page = [], 1
    while True:
        j = json.loads(get(f"https://www.binance.com/bapi/composite/v1/public/cms/article/list/query"
                           f"?type=1&catalogId=161&pageNo={page}&pageSize=50"))
        cat = j["data"]["catalogs"][0]
        arts += cat["articles"]
        if not cat["articles"] or len(arts) >= cat["total"]:
            break
        page += 1
        time.sleep(1)
    (d / "delisting.json").write_text(json.dumps(arts, ensure_ascii=False))
    print("下架公告", len(arts))


# ---------------- 官方公告（2026-12-09） ----------------

ROW_RE = re.compile(r'<time datetime="([^"]+)"[^>]*>.*?<a href="([^"]+)"[^>]*>(.*?)</a>', re.S)


def _list_pages(name: str, base: str, path: str, last_page: int, ua: str) -> None:
    """SEC、CFTC 的列表页：每行一个发布时间和标题。可断点续跑（已抓的页跳过）。"""
    d = RAW / name
    d.mkdir(parents=True, exist_ok=True)
    out = d / "rows.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["page"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    with out.open("a", encoding="utf-8") as fh:
        for page in range(last_page + 1):
            if page in done:
                continue
            req = urllib.request.Request(f"{base}{path}?page={page}", headers={"User-Agent": ua, "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
            html = body.decode("utf-8", "replace")
            tb = html[html.find("<tbody"):html.rfind("</tbody>")]
            rows = [{"published": t, "url": base + u if u.startswith("/") else u,
                     "title": re.sub(r"\s+", " ", html_unescape(re.sub(r"<[^>]+>", "", ti))).strip()}
                    for t, u, ti in ROW_RE.findall(tb)]
            fh.write(json.dumps({"page": page, "rows": rows}, ensure_ascii=False) + "\n")
            fh.flush()
            if page % 20 == 0:
                print(name, page, len(rows), rows[-1]["published"] if rows else None, flush=True)
            time.sleep(1)


def sec() -> None:
    contact = os.environ.get("SEC_CONTACT")
    if not contact:
        sys.exit("SEC 要求程序标识里带联系邮箱：请由本人设置环境变量 SEC_CONTACT 后再运行")
    _list_pages("sec", "https://www.sec.gov", "/newsroom/press-releases", 153,
                f"personal-research-client {contact}")


def cftc() -> None:
    _list_pages("cftc", "https://www.cftc.gov", "/PressRoom/PressReleases", 148, UA)


def doj() -> None:
    """司法部新闻稿接口，每页 50 条，只取标题、日期、摘要、部门。可断点续跑。"""
    d = RAW / "doj"
    d.mkdir(parents=True, exist_ok=True)
    out = d / "pages.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["page"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    first = json.loads(get("https://www.justice.gov/api/v1/press_releases.json?pagesize=1"))
    n_pages = (int(first["metadata"]["resultset"]["count"]) + 49) // 50
    print("doj 页数", n_pages, "已抓", len(done), flush=True)
    # 2026-12-09 改为 4 个并发：瓶颈是对方每页 5 秒多的响应，不是我们的间隔；4 个并发合计仍低于每秒 1 次
    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock = threading.Lock()
    todo = [p for p in range(n_pages) if p not in done]

    def one(page, fh):
        try:
            j = json.loads(get("https://www.justice.gov/api/v1/press_releases.json?pagesize=50&page="
                               f"{page}&fields=title,date,created,url,teaser,component", timeout=120))
        except Exception as e:  # noqa: BLE001
            print("doj 出错", page, str(e)[:100], flush=True)   # 跳过，下次运行补抓
            time.sleep(5)
            return
        with lock:
            fh.write(json.dumps({"page": page, "rows": j["results"]}, ensure_ascii=False) + "\n")
            fh.flush()
        if page % 200 == 0:
            print("doj", page, n_pages, datetime.now(UTC).isoformat(timespec="seconds"), flush=True)
        time.sleep(1)

    with out.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda p: one(p, fh), todo))


def bitcoincore() -> None:
    d = RAW / "bitcoincore"
    d.mkdir(parents=True, exist_ok=True)
    (d / "rss.xml").write_bytes(get("https://bitcoincore.org/en/rss.xml"))


# ---------------- CryptoPanic 公开合集（2026-12-09 用户决定入库作补充，排除推特）----------------
# GitHub soheilrahsaz/cryptoNewsDataset，CC0。时间是 UTC（和 Decrypt、U.Today 同标题文章分秒不差）。
# 只取：2021 年起（之前每年不到 1,100 条，覆盖太薄）；带域名的媒体网站；
# 排除推特、Reddit、Binance Square、Medium、YouTube 等社交和博客来源，排除我们自己已经抓全的五家媒体。
# 投票数是事后累积的，不入库（避免前视）。
CP_URL = "https://github.com/soheilrahsaz/cryptoNewsDataset/raw/HEAD/csvOutput/news_currencies_source_joinedResult.rar"
CP_START = "2021-01-01"
CP_OWN = {"cointelegraph.com", "decrypt.co", "u.today", "newsbtc.com", "bitcoinist.com"}
CP_SOCIAL = re.compile(r"twitter\.com|reddit|square\.binance\.com|medium\.com|youtube\.com|^r/|^@")
CP_ALIAS = {"theblockcrypto.com": "theblock.co", "www.blockhead.co": "blockhead.co", "catenaa.com": "investors.catenaa.com"}


def cryptopanic() -> None:
    import subprocess
    d = RAW / "cryptopanic"
    d.mkdir(parents=True, exist_ok=True)
    rar = d / "joined.rar"
    if not rar.exists():
        rar.write_bytes(get(CP_URL))
    subprocess.run(["tar", "-xf", str(rar), "-C", str(d)], check=True)   # macOS 自带的 bsdtar 能解 RAR5


def _cryptopanic_rows():
    f = RAW / "cryptopanic" / "news_currencies_source_joinedResult.csv"
    if not f.exists():
        return []
    df = (pl.read_csv(f, infer_schema_length=0)
          .filter((pl.col("newsDatetime") >= CP_START) & pl.col("sourceDomain").str.contains(r"\.")
                  & ~pl.col("sourceDomain").str.contains(CP_SOCIAL.pattern) & ~pl.col("sourceDomain").is_in(list(CP_OWN))))
    rows = []
    for r in df.iter_rows(named=True):
        dom = CP_ALIAS.get(r["sourceDomain"], r["sourceDomain"])
        t = datetime.strptime(r["newsDatetime"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
        rows.append({"known_at": t.isoformat(), "source": "cryptopanic", "title": " ".join((r["title"] or "").split()),
                     "url": r["url"], "time_precision": "second",
                     "extra": json.dumps({"domain": dom, "cp_id": r["id"], "source_url": r["sourceUrl"]})})
    return rows


# 官方公告只留和加密相关的（标题，司法部再加摘要）；和 r12 的标的识别无关，只为缩小范围。
# 2026-12-09 收紧：原来的 circle / terra / genesis / alameda / coin / tokens 等在司法部公告里撞上
# "Circle K 便利店""Aryan Circle 帮派""Alameda 县"之类，全部去掉；只认明确的加密词和具体的加密公司名。
OFFICIAL_CRYPTO = re.compile(
    r"(?:^|\W)(?:crypto\w*|bitcoin\w*|btc|ether|ethereum|digital[- ]assets?|digital currenc\w+|virtual (?:currenc\w+|assets?)"
    r"|blockchain|stablecoins?|defi|nfts?|non-fungible|altcoins?|litecoin|monero|dogecoin|tornado cash|initial coin offerings?|icos?"
    r"|binance|coinbase|ftx|kraken|bitmex|bitfinex|tether|celsius network|blockfi|kucoin|okx|okex|huobi|ripple labs|xrp"
    r"|crypto\.com|silvergate|paxos|gbtc|grayscale|terraform labs|do kwon|bankman-fried|alameda research|gemini trust)(?:\W|$)", re.I)


def _official_rows():
    rows = []
    for name in ("sec", "cftc"):
        f = RAW / name / "rows.jsonl"
        if not f.exists():
            continue
        seen = set()
        for l in f.read_text(encoding="utf-8").splitlines():
            for r in json.loads(l)["rows"]:
                if r["url"] in seen or not OFFICIAL_CRYPTO.search(r["title"]):
                    continue
                seen.add(r["url"])
                rows.append({"known_at": datetime.fromisoformat(r["published"].replace("Z", "+00:00")).astimezone(UTC)
                             .isoformat(), "source": name, "title": r["title"], "url": r["url"],
                             "time_precision": "second", "extra": "{}"})
    f = RAW / "doj" / "pages.jsonl"
    if f.exists():
        seen = set()
        for l in f.read_text(encoding="utf-8").splitlines():
            for r in json.loads(l)["rows"]:
                title, teaser = html_unescape(r.get("title") or ""), html_unescape(r.get("teaser") or "")
                if r["url"] in seen or not OFFICIAL_CRYPTO.search(title + " " + teaser):
                    continue
                seen.add(r["url"])
                m = re.search(r'datetime="([^"]+)"', r.get("created") or "")
                day = datetime.fromtimestamp(int(r["date"]), UTC).date() if r.get("date") else None
                created = datetime.fromisoformat(m.group(1)).astimezone(UTC) if m else None
                # created 和 date 同一天（按美东）才用 created 的时刻；否则只到天，按当天 UTC 结束才算已知
                if created and day and abs((created.date() - day).days) <= 1:
                    known, prec = created, "second"
                elif day:
                    known, prec = datetime.combine(day, datetime.max.time(), UTC).replace(microsecond=0), "day"
                else:
                    continue
                comp = r.get("component") or ""
                rows.append({"known_at": known.isoformat(), "source": "doj", "title": title, "url": r["url"],
                             "time_precision": prec, "extra": json.dumps({"teaser": teaser[:300], "component": str(comp)[:200]},
                                                                         ensure_ascii=False)})
    f = RAW / "bitcoincore" / "rss.xml"
    if f.exists():
        for it in re.findall(r"<item>(.*?)</item>", f.read_text(encoding="utf-8"), re.S):
            t = re.search(r"<title>(.*?)</title>", it, re.S)
            dt = re.search(r"<pubDate>(.*?)</pubDate>", it)
            ln = re.search(r"<link>(.*?)</link>", it)
            if not (t and dt):
                continue
            day = datetime.strptime(dt.group(1).strip()[:16], "%a, %d %b %Y").date()
            rows.append({"known_at": datetime.combine(day, datetime.max.time(), UTC).replace(microsecond=0).isoformat(),
                         "source": "bitcoincore", "title": html_unescape(t.group(1).strip()),
                         "url": ln.group(1).strip() if ln else "", "time_precision": "day", "extra": "{}"})
    return rows


# ---------------- 入库 ----------------

def ingest() -> None:
    rows = []
    # Cointelegraph：页面发布时间就是 known_at。
    # 2026-12-09 更正：页面的 datePublished 标着 Z，实际是伦敦当地时间，夏令时期间比真实 UTC 晚 1 小时。
    # 证据：和 CryptoPanic 合集里 671 篇同标题文章比，按伦敦时间换算后 667 篇分秒不差（不换算只有 36%）；
    # Wayback 最早快照也早于页面时间（Ronin 页面 17:31，快照 16:34；SEC 诉 Binance 页面 16:42，快照 15:48）。
    london = ZoneInfo("Europe/London")
    for l in (RAW / "cointelegraph" / "pages.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        if r.get("published"):
            local = datetime.fromisoformat(r["published"].replace("Z", "")).replace(tzinfo=None)
            known = local.replace(tzinfo=london).astimezone(UTC).isoformat()
            rows.append({"known_at": known, "source": "cointelegraph", "title": r.get("title") or r["slug"],
                         "url": r["url"], "time_precision": "second", "extra": json.dumps({"slug": r["slug"]})})
    # 其他媒体：同 Cointelegraph
    for site in MEDIA:
        f = RAW / site / "pages.jsonl"
        if not f.exists():
            continue
        for l in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            if r.get("published") and r["published"][:1].isdigit():   # U.Today 2018 年有 139 篇是"Sun, 02/11/2018 - 06:06"，无时区，跳过
                title = re.sub(r" - (Decrypt|U\.Today)$", "", html_unescape(r.get("title") or r["slug"]))
                known = datetime.fromisoformat(r["published"].replace("Z", "+00:00")).astimezone(UTC).isoformat()
                rows.append({"known_at": known, "source": site, "title": title,
                             "url": r["url"], "time_precision": "second", "extra": json.dumps({"slug": r["slug"]})})
    # DeFiLlama：只有日期；只保留首报时就有的字段（不用追回金额）
    for h in json.loads((RAW / "defillama" / "hacks.json").read_text()):
        # DeFiLlama 的日期是被盗发生日，不是公开日（Ronin 2022-03-23 被盗、03-29 才公开）。
        # 修订 2：按发生日的次日 UTC 结束才算已知；r12 里如果 7 天内有 Cointelegraph 报道同一事件，改用报道时间。
        day = datetime.fromtimestamp(h["date"], UTC) + timedelta(days=1)
        rows.append({"known_at": day.replace(hour=23, minute=59, second=59).isoformat(), "source": "defillama_hack",
                     "title": h.get("name") or "", "url": h.get("source") or "", "time_precision": "day",
                     "extra": json.dumps({k: h.get(k) for k in ("name", "classification", "technique", "amount", "chain",
                                                               "bridgeHack", "targetType", "defillamaId")}, ensure_ascii=False)})
    for a in json.loads((RAW / "binance_announce" / "delisting.json").read_text()):
        rows.append({"known_at": datetime.fromtimestamp(a["releaseDate"] / 1000, UTC).isoformat(), "source": "binance_delist",
                     "title": a["title"], "url": f"https://www.binance.com/en/support/announcement/{a['code']}",
                     "time_precision": "second", "extra": "{}"})
    rows += _official_rows()   # 2026-12-09 官方公告
    rows += _cryptopanic_rows()   # 2026-12-09 CryptoPanic 合集
    df = pl.DataFrame(rows).with_columns(
        pl.col("known_at").str.to_datetime(time_zone="UTC", strict=False).dt.cast_time_unit("us"))
    df = df.filter(pl.col("known_at").is_not_null()).sort("known_at")
    # decrypt 曾有两个进程同时抓，pages.jsonl 里同一篇有多行；媒体按 (来源, url) 去重
    media = pl.col("source").is_in(["cointelegraph", *MEDIA])
    df = pl.concat([df.filter(media).unique(["source", "url"], keep="first", maintain_order=True),
                    df.filter(~media)]).sort("known_at")
    for src in df["source"].unique():
        lake.write("news_items", df.filter(pl.col("source") == src), ts_col="known_at", part=src)
    print(df.group_by("source").agg(pl.len(), pl.col("known_at").min().alias("first"), pl.col("known_at").max().alias("last")))


if __name__ == "__main__":
    {"ct-sitemaps": ct_sitemaps, "ct-pages": ct_pages, "media-sitemaps": media_sitemaps, "media-pages": media_pages, "defillama": defillama, "binance": binance,
     "sec": sec, "cftc": cftc, "doj": doj, "bitcoincore": bitcoincore, "cryptopanic": cryptopanic,
     "ingest": ingest}[sys.argv[1]]()
