"""E1 用：沪深300、标普500、黄金、国债/政金债的场内外指数基金。
fund_e1_meta（当前费率、规模、申购状态）、fund_e1_nav（净值日收益，场内基金附收盘价和成交额）。
来源：天天基金、东方财富、腾讯。只覆盖仍存续的基金。价格只请求到 2026-04-30；净值接口返回全部，由 lake.write 分封存段。
"""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import akshare as ak
import httpx
import polars as pl

from lab import lake
from lab.paths import data_root

RAW = data_root() / "raw" / "fund_e1"
RAW.mkdir(parents=True, exist_ok=True)
H = {"Referer": "https://fund.eastmoney.com/"}
cli = httpx.Client(timeout=10, headers=H, follow_redirects=True)
PAT = {"沪深300": r"沪深300", "标普500": r"标普500", "黄金": r"黄金|上海金",
       "债券": r"国债|国开|政金债|政策性金融债|全债|新综合债"}
BAD = {"沪深300": r"增强|价值|成长|红利|低波|ESG|非银|医药|行业|等权|质量|自由现金|银行|信息|消费|能源|指增|基本面|金融|地产|安中|量化|分级|策略|因子|周期|Smart|优选",
       "标普500": r"等权|低波|消费|信息|增强|红利|美元|美汇|美钞", "黄金": r"股|产业|矿|主题|资源|精选|贵金属|全球|嘉实黄金", "债券": r"可转|地方|信用|增强"}


def get(u):
    for i in range(5):
        try:
            r = cli.get(u)
            if r.status_code == 200:
                return r.text
        except httpx.HTTPError:
            pass
        time.sleep(1 + i)
    raise RuntimeError(u)


def cached(name, u):
    f = RAW / name
    if not f.exists():
        f.write_text(get(u))
    return f.read_text()


def universe():
    t = cached("all.js", "https://fund.eastmoney.com/js/fundcode_search.js")
    out = []
    for c, _, n, ty, _ in json.loads(t[t.index("["):t.rindex("]") + 1]):
        for k, p in PAT.items():
            etf = c[:2] in ("51", "15") or c[:3] in ("511", "588", "530", "560", "561", "562", "563")
            if not re.search(p, n) or re.search(BAD[k], n) or not ty.startswith(("指数", "QDII")):
                continue
            if not etf and re.search(r"[B-Z]$", n) and not n.endswith("C") and not n.endswith("LOF"):
                continue  # I/T/Y/E/D/F 等特殊份额
            if k == "债券" and not etf and not re.search(r"7-10|5-10|3-5|5年|10年|综合|全债|中证政策", n):
                continue  # 场外债基只留中长久期，1～3 年的和全债差得远
            out.append((c, n, k, etf))
    return out


def safe(a):
    try:
        return one(a)
    except RuntimeError as e:
        return a, e


def one(a):
    c, n, k, etf = a
    s = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", cached(f"jbgk_{c}.html", f"https://fundf10.eastmoney.com/jbgk_{c}.html")))
    f = lambda p: (m := re.search(p, s)) and m.group(1).strip()  # noqa: E731
    pc = lambda x: float(x) if x and re.fullmatch(r"[\d.]+", x) else 0.0  # noqa: E731
    size = f(r"净资产规模 ([\d,.]+)亿元")
    d = re.search(r"成立日期/规模 (\d+)年(\d+)月(\d+)日", s)
    meta = {"code": c, "name": n, "kind": k, "etf": etf, "mgmt": pc(f(r"管理费率 ([\d.\-]+)%")), "custody": pc(f(r"托管费率 ([\d.\-]+)%")), "service": pc(f(r"销售服务费率 ([\d.\-]+)%")),
            "size": float(size.replace(",", "")) if size else None, "size_date": f(r"亿元（截止至：(.{11})）"), "index": f(r"跟踪标的 (\S+)"), "start": "-".join(d.groups()) if d else None}
    try:
        t = cached(f"nav_{c}.js", f"https://fund.eastmoney.com/pingzhongdata/{c}.js")
        w = json.loads(re.search(r"Data_netWorthTrend\s*=\s*(\[.*?\]);", t, re.S).group(1))
    except (RuntimeError, AttributeError):
        print("无净值", c, n)
        return meta, None
    if len(w) < 30:
        return meta, None
    nav = pl.DataFrame({"x": [r["x"] for r in w], "nav": [float(r["y"]) for r in w], "rr": [float(r["equityReturn"] or 0) / 100 for r in w]})
    q = pl.col("nav") / pl.col("nav").shift(1) - 1
    # 接口收益只有两位小数；没有分红拆分的日子用净值比值，更精确
    nav = nav.with_columns(pl.from_epoch("x", time_unit="ms").dt.offset_by("8h").dt.date().alias("d"), pl.when((q - pl.col("rr")).abs() < 2e-4).then(q).otherwise(pl.col("rr")).alias("ret")).drop("x", "rr").unique("d", keep="last").sort("d")
    if etf:
        m, p = ("sz" if c.startswith("1") else "sh"), {}
        for y in range(2019, 2027, 2):
            j = json.loads(cached(f"px_{c}_{y}.json", f"https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get?param={m}{c},day,{y}-01-01,{min(f'{y + 1}-12-31', '2026-04-30')},640,"))["data"]
            p |= {r[0]: (float(r[2]), float(r[2]) * float(r[5]) * 100) for r in (j[m + c].get("day") or [])} if isinstance(j, dict) else {}
        b = pl.DataFrame({"d": list(p), "close": [v[0] for v in p.values()], "amount": [v[1] for v in p.values()]}, schema={"d": pl.String, "close": pl.Float64, "amount": pl.Float64}).with_columns(pl.col("d").str.to_date())
        nav = nav.join(b, on="d", how="left")
    else:
        nav = nav.with_columns(pl.lit(None, pl.Float64).alias("close"), pl.lit(None, pl.Float64).alias("amount"))
    return meta, nav.with_columns(pl.lit(c).alias("code"), pl.col("d").cast(pl.Datetime("us")).dt.offset_by("7h").dt.replace_time_zone("UTC").alias("ts")).drop("d")


def main():
    U = universe()
    print("候选", len(U), {k: sum(u[2] == k for u in U) for k in PAT})
    with ThreadPoolExecutor(6) as ex:
        R = list(ex.map(safe, U))
        bad = [r[0] for r in R if isinstance(r[1], RuntimeError)]
        R = [r for r in R if not isinstance(r[1], RuntimeError)]
        print("首轮失败", len(bad))
        R += list(ex.map(one, bad))  # 再失败就报错，不静默缺数
    M = pl.DataFrame([r[0] for r in R], infer_schema_length=None)
    b = pl.from_pandas(ak.fund_purchase_em()[["基金代码", "申购状态", "赎回状态", "日累计限定金额", "手续费"]].astype({"基金代码": str, "日累计限定金额": float, "手续费": float})).rename({"基金代码": "code", "申购状态": "buy", "赎回状态": "sell", "日累计限定金额": "day_limit", "手续费": "buy_fee"})
    M = M.join(b, on="code", how="left").filter(pl.col("start").is_not_null()).with_columns((pl.col("start").str.to_date("%Y-%m-%d").cast(pl.Datetime("us")).dt.offset_by("7h").dt.replace_time_zone("UTC")).alias("ts"))
    lake.write("fund_e1_meta", M, ts_col="ts", part="all")
    N = pl.concat([r[1] for r in R if r[1] is not None], how="diagonal")
    lake.write("fund_e1_nav", N, ts_col="ts", part="all")
    print(M.shape, N.shape, N["code"].n_unique())


if __name__ == "__main__":
    main()
