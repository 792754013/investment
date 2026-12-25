"""D02（按规模挑指数增强基金）入库。天天基金公开页面：
  python research/ingest/deep10_fund.py enum       # 枚举现有代码表里没有的代码，找已清盘 / 合并的指数增强基金 → raw/dead_names.csv
  python research/ingest/deep10_fund.py meta       # 现存 + 已清盘的宽基指数增强基金全部份额的基本信息（全称用来合并份额）→ raw/meta.csv
  python research/ingest/deep10_fund.py size       # 每个份额的季度末净资产 → d10_fund_size（ts = 披露后可用日，封存段由 lake.write 分流）
  python research/ingest/deep10_fund.py nav        # 主份额净值日收益 → d10_fund_nav；几只普通宽基 ETF → d10_etf_nav
  python research/ingest/deep10_fund.py extra      # 简称不含"增强"、按网下配售名单反查出来的 5 只补进各数据集（part=extra）和 raw/meta_extra.csv
  python research/ingest/deep10_fund.py ipo        # 新股网上网下发行数据 → d10_ipo（ts = 上市日），不保存任何现价字段
"""
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import httpx
import polars as pl

from lab import lake
from lab.paths import raw_dir

RAW = raw_dir() / "deep10_fund"
RAW.mkdir(parents=True, exist_ok=True)
C = httpx.Client(timeout=30, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://fund.eastmoney.com/"}, follow_redirects=True)
IDX = ("沪深300", "中证500", "中证1000", "A500", "中证800", "上证50", "中证2000", "国证2000", "创业板", "科创")


def get(u, **kw):
    for i in range(6):
        try:
            r = C.get(u, **kw)
            if r.status_code == 200:
                return r.text
        except httpx.HTTPError:
            pass
        time.sleep(1.5 * (i + 1))
    return ""


def is_enh(n):
    """宽基指数增强，按简称判断；联接基金和债券基金除外。"""
    return bool(re.search("增强|指增", n)) and any(k in n for k in IDX) and "债" not in n and "联接" not in n


def code_table():
    t = get("https://fund.eastmoney.com/js/fundcode_search.js")
    return {x[0]: x[2] for x in json.loads(t[t.index("["):t.rindex("]") + 1])}


def enum(lo, hi, tag):
    have = code_table()
    todo = [f"{i:06d}" for i in range(lo, hi) if f"{i:06d}" not in have]

    def one(c):
        t = get(f"https://fund.eastmoney.com/pingzhongdata/{c}.js")
        m = re.search(r'fS_name = "(.*?)"', t)
        return (c, m.group(1) if m else "", int("Data_netWorthTrend = [{" in t), int(t == ""))
    with ThreadPoolExecutor(3) as ex, open(RAW / f"dead_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["code", "name", "has_nav", "fail"])
        for r in ex.map(one, todo):
            if r[1] or r[3]:
                w.writerow(r)
                f.flush()
    print(tag, "枚举", len(todo))


def universe():
    """现存 + 已清盘，按简称筛出的宽基指数增强基金全部份额代码。"""
    u = {c: (n, 0) for c, n in code_table().items() if is_enh(n)}
    for p in sorted(RAW.glob("dead_*.csv")):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if is_enh(r["name"]):
                u.setdefault(r["code"], (r["name"], 1))
    return u


EXTRA = {"167601": "国金300指数增强A", "017925": "国金300指数增强C", "162216": "宏利500指数增强(LOF)", "673100": "西部利得沪深300指数A", "673101": "西部利得沪深300指数C",
         "005113": "平安沪深300指数量化A", "005114": "平安沪深300指数量化C", "003876": "华宝沪深300增强策略ETF发起式联接A", "007404": "华宝沪深300增强策略ETF发起式联接C"}


def extra():
    meta({k: (v, 0) for k, v in EXTRA.items()}, "meta_extra.csv")
    size("meta_extra.csv", "extra")
    put("d10_fund_nav", ["167601", "162216", "673100", "005113", "003876"], "extra_")


def meta(u=None, out="meta.csv"):
    u = u or universe()

    def one(c):
        t = re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", get(f"https://fundf10.eastmoney.com/jbgk_{c}.html")))
        g = lambda p: (m.group(1).strip() if (m := re.search(p, t)) else "")
        return dict(code=c, name=u[c][0], dead=u[c][1], full=g(r"基金全称 (.*?) 基金简称"), start=g(r"成立日期/规模 (\d{4}年\d{2}月\d{2}日)"),
                    mgmt=g(r"管理费率 ([\d.]+)%"), custody=g(r"托管费率 ([\d.]+)%"), service=g(r"销售服务费率 ([\d.]+)%"),
                    buy=g(r"最高申购费率 .*?天天基金优惠费率： ([\d.]+)%"), index=g(r"跟踪标的 (.*?) ◆"), last=g(r"净资产规模 .*?截止至：(\d{4}年\d{2}月\d{2}日)"))
    with ThreadPoolExecutor(3) as ex:
        R = list(ex.map(one, u))
    pl.DataFrame(R).write_csv(RAW / out)
    print(len(R), "无全称", sum(not r["full"] for r in R), "已清盘", sum(r["dead"] for r in R))


def avail(q):
    """季度末 → 最早可用日：季报在季后 15 个工作日内披露，统一按"季度末后第 1 个完整月的下一个月 1 日"，如 12-31 → 2-01，3-31 → 5-01。"""
    m, y = q.month + 2, q.year
    return date(y + (m > 12), (m - 1) % 12 + 1, 1)


def size(src="meta.csv", part="all"):
    M = pl.read_csv(RAW / src, schema_overrides={"code": pl.String})

    def one(c):
        t = get(f"https://fundf10.eastmoney.com/FundArchivesDatas.aspx?type=gmbd&mode=0&code={c}", headers={"Referer": "https://fundf10.eastmoney.com/"})
        out = []
        for r in re.findall(r"<tr><td>(\d{4}-\d{2}-\d{2})</td>(.*?)</tr>", t):
            v = [re.sub(r"<[^>]*>|[*]", "", x).strip() for x in re.findall(r"<td class='tor'>(.*?)</td>", r[1])]
            out.append((c, r[0], *[None if not re.search(r"\d", x) else float(x.replace(",", "")) for x in v[:4]]))
        return c, out
    with ThreadPoolExecutor(3) as ex:
        R = list(ex.map(one, M["code"].to_list()))
    print("没有规模记录的份额", [c for c, o in R if not o][:40], sum(not o for _, o in R))
    d = pl.DataFrame([x for _, o in R for x in o], schema=["code", "q", "buy", "redeem", "shares", "size"], orient="row", infer_schema_length=None)
    d = d.with_columns(pl.col("q").str.to_date())
    d = d.with_columns(ts=pl.col("q").map_elements(avail, return_dtype=pl.Date).cast(pl.Datetime("us")).dt.replace_time_zone("UTC"))
    lake.write("d10_fund_size", d, ts_col="ts", part=part)
    print("可用日在封存前的行", d.filter(pl.col("ts") < pl.datetime(2026, 5, 1, time_zone="UTC")).height)


def trend(c):
    m = re.search(r"Data_netWorthTrend = (\[.*?\]);", get(f"https://fund.eastmoney.com/pingzhongdata/{c}.js"))
    return [(x["x"], c, float(x["equityReturn"] or 0) / 100, float(x["y"])) for x in (json.loads(m.group(1)) if m else [])]


def put(ds, codes, pre=""):
    with ThreadPoolExecutor(3) as ex:
        R = list(ex.map(trend, codes))
    print(ds, len(codes), "没有净值", [c for c, r in zip(codes, R) if not r][:40])
    d = pl.DataFrame([x for r in R for x in r], schema=["x", "code", "ret", "nav"], orient="row")
    # 天天基金时间戳是北京时间 0 点；统一存成当日 07:00 UTC（15:00 北京）
    d = d.with_columns(ts=(pl.from_epoch("x", time_unit="ms").dt.replace_time_zone("UTC").dt.offset_by("8h").dt.truncate("1d").dt.offset_by("7h")).cast(pl.Datetime("us", "UTC"))).drop("x")
    for y, g in d.with_columns(y=pl.col("ts").dt.year()).group_by("y"):
        lake.write(ds, g.drop("y"), ts_col="ts", part=pre + str(y[0]))


def main_class(M):
    """每只基金（同一全称）取不带份额字母或 A 类的那一个份额做净值代表。"""
    M = M.with_columns(full=pl.when(pl.col("full").fill_null("") == "").then(pl.col("name").str.replace(r"[A-Z]$", "")).otherwise(pl.col("full")))
    k = pl.col("name").str.extract(r"([A-Z])$").fill_null("")
    return M.with_columns(rk=pl.when(k == "A").then(0).when(k == "").then(1).otherwise(2)).sort("full", "rk", "code").group_by("full", maintain_order=True).first()


def nav():
    M = main_class(pl.read_csv(RAW / "meta.csv", schema_overrides={"code": pl.String}))
    put("d10_fund_nav", M["code"].to_list())
    put("d10_etf_nav", ["510300", "510500", "512100", "159338", "159915", "588000", "515800"])


def ipo():
    cols = ["SECURITY_CODE", "SECURITY_NAME", "APPLY_DATE", "LISTING_DATE", "MARKET", "MARKET_TYPE_NEW", "ISSUE_PRICE", "ISSUE_NUM", "ONLINE_ISSUE_NUM",
            "OFFLINE_VAP_RATIO", "OFFLINE_VAP_OBJECT", "OFFLINE_VATS", "OFFLINE_PLACING_UPPER", "OFFLINE_PLACING_NUM", "OFFLINE_EP_OBJECT", "EACHBALLOT_SHARES",
            "PROFIT", "LD_CLOSE_CHANGE", "LD_OPEN_PREMIUM", "LD_AVERAGE_PRICE", "OPEN_AVERAGE_PRICE", "OPEN_DATE", "CONTINUOUS_1WORD_NUM", "ISSUE_WAY", "IS_BEIJING"]
    u = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    q = lambda p: json.loads(get(u, params=dict(sortColumns="LISTING_DATE", sortTypes=-1, pageSize=500, pageNumber=p, reportName="RPTA_APP_IPOAPPLY", columns=",".join(cols), source="WEB", client="WEB",
                                                filter="(LISTING_DATE<'2026-05-01')(LISTING_DATE>'2014-01-01')")))["result"]
    f = q(1)
    rows = f["data"] + [r for p in range(2, f["pages"] + 1) for r in q(p)["data"]]
    d = pl.DataFrame(rows, infer_schema_length=None, strict=False)
    d = d.with_columns(ts=(pl.col("LISTING_DATE").str.slice(0, 10).str.to_datetime("%Y-%m-%d", time_unit="us") + pl.duration(hours=7)).dt.replace_time_zone("UTC"))
    lake.write("d10_ipo", d, ts_col="ts", part="all")
    print("新股", d.height, d["ts"].min(), d["ts"].max(), "网下字段缺失", d.filter(pl.col("OFFLINE_VAP_RATIO").is_null()).height)


if __name__ == "__main__":
    k = sys.argv[1]
    enum(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]) if k == "enum" else globals()[k]()
