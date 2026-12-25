"""国内商品期货、国债期货逐合约日线 → d10_cnfut_contract。说明见 docs/research/deep10/cnfut-data.md。

用法（仓库根目录）：
  .venv/Scripts/python.exe research/ingest/deep10_cnfut.py download shfe|ine|czce|gfex|cffex|sina [起始日 终止日]
  .venv/Scripts/python.exe research/ingest/deep10_cnfut.py build     # 原始文件 → 数据湖
来源：
  上期所、上期能源、郑商所、广期所：官网每日行情文件；中金所：官网月度压缩包；大商所：新浪逐合约日线（官网有反爬验证，不绕过）。
2026-05-01 及以后的行情不下载；新浪接口一次返回整段历史，落盘前先截断。
"""
import gzip
import io
import json
import re
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import httpx

RAW = Path(__file__).resolve().parents[2] / "data/raw/deep10_cnfut"
END = date(2026, 4, 30)          # 封存起点前一天
CUT = "2026-05-01"
UA = {"User-Agent": "Mozilla/5.0"}
START = {"shfe": date(2002, 1, 7), "ine": date(2018, 3, 26), "czce": date(2010, 8, 25), "gfex": date(2022, 12, 22), "cffex": date(2013, 9, 1)}
WORKERS = 3
SLOW = {"gfex": 2.5}              # 广期所并发 3 就被限流（返回 567），改为单线程、每次间隔 2.5 秒
GFEX = "SI LC PS PT PD".split()
DCE = "A B M Y P C CS JD L V PP J JM I FB BB EG RR EB PG LH LG BZ".split()
_loc = threading.local()


def cli():
    if not hasattr(_loc, "c"):
        _loc.c = httpx.Client(headers=UA, timeout=40, follow_redirects=True)
    return _loc.c


def fetch(method, url, ok404=True, **k):
    """返回内容；404 返回 b""；其他错误退避重试，最后抛出。"""
    err = None
    for i in range(7):
        try:
            r = cli().request(method, url, **k)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404 and ok404:
                return b""
            err = r.status_code
        except httpx.HTTPError as e:
            err = repr(e)
        time.sleep(1.5 * (i + 1) ** 1.5)
    raise RuntimeError(f"{url} {err}")


def day_file(src, d):
    s = f"{d:%Y%m%d}"
    if src in ("shfe", "ine"):
        return fetch("GET", f"https://www.{src}.{'com.cn' if src == 'shfe' else 'cn'}/data/tradedata/future/dailydata/kx{s}.dat")
    if src == "czce":
        u = f"DFSStaticFiles/Future/{d.year}/{s}/FutureDataDaily.txt" if d > date(2015, 11, 11) else f"exchange/{d.year}/datadaily/{s}.txt"
        return fetch("GET", f"http://www.czce.com.cn/cn/{u}")
    if src == "gfex":
        return fetch("POST", "http://www.gfex.com.cn/u/interfacesWebTiDayQuotes/loadList", data={"trade_date": s, "trade_type": "0"},
                     headers={"X-Requested-With": "XMLHttpRequest", "Referer": "http://www.gfex.com.cn/gfex/rihq/hqsj_tjsj.shtml"})
    raise ValueError(src)


def save(path, b):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(gzip.compress(b, 6))
    tmp.replace(path)


def dl_days(src, a, b):
    ds = [a + timedelta(i) for i in range((b - a).days + 1)]
    ds = [d for d in reversed(ds) if d.weekday() < 5 and d <= END]

    def one(d):
        p = RAW / src / str(d.year) / f"{d:%Y%m%d}.gz"
        if p.exists():
            return 0
        try:
            save(p, day_file(src, d))     # 节假日存空文件，表示查过
        except RuntimeError as e:
            print("失败", src, d, e, flush=True)
            return 2
        time.sleep(SLOW.get(src, 0))
        return 1
    with ThreadPoolExecutor(1 if src in SLOW else WORKERS) as ex:
        r = list(ex.map(one, ds))
    print(src, a, b, "新下载", r.count(1), "已有", r.count(0), "失败", r.count(2), flush=True)


def dl_cffex(a, b):
    """月度压缩包里有期权，体积大：只留国债期货行再落盘。"""
    ms = sorted({(d.year, d.month) for d in (a + timedelta(i) for i in range((min(b, END) - a).days + 1))}, reverse=True)

    def one(m):
        s = f"{m[0]}{m[1]:02d}"
        p = RAW / "cffex" / f"{s}.gz"
        if p.exists():
            return
        z = zipfile.ZipFile(io.BytesIO(fetch("GET", f"http://www.cffex.com.cn/sj/historysj/{s}/zip/{s}.zip", ok404=False)))
        out = {}
        for n in z.namelist():
            t = z.read(n).decode("gbk", "replace").splitlines()
            out[Path(n).name[:8]] = [t[0]] + [x for x in t[1:] if re.match(r"\s*(TS|TF|TL|T)\d", x)]
        save(p, json.dumps(out, ensure_ascii=False).encode())
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, ms))
    print("cffex 完成", len(ms), flush=True)


def sina_one(sym):
    b = fetch("GET", f"https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_{sym}=/InnerFuturesNewService.getDailyKLine?symbol={sym}", ok404=False)
    m = re.search(r"\((\[.*\])\)", b.decode("gbk", "replace"), re.S)
    return [x for x in json.loads(m.group(1)) if x["d"] < CUT] if m else []


def sina_old(sym):
    """新浪旧接口：能取到 2008 年起的已到期合约，但只有开高低收和成交量，没有结算价和持仓量。"""
    b = fetch("GET", f"http://stock2.finance.sina.com.cn/futures/api/json.php/IndexService.getInnerFuturesDailyKLine?symbol={sym}", ok404=False)
    return [x for x in (json.loads(b.decode("gbk", "replace")) or []) if x[0] < CUT]


def dl_sina(prods=DCE, sub="sina_dce", ym0=(2019, 1), ym1=(2027, 4), get=None):
    get = get or sina_one
    ym = [(y, m) for y in range(ym0[0], ym1[0] + 1) for m in range(1, 13) if ym0 <= (y, m) <= ym1]
    syms = [f"{p}{y % 100:02d}{m:02d}" for p in prods for y, m in ym]

    def one(s):
        p = RAW / sub / f"{s}.gz"
        if p.exists():
            return
        try:
            save(p, json.dumps(get(s)).encode())
        except (RuntimeError, ValueError) as e:
            print("失败", s, e, flush=True)
        time.sleep(0.05)
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, syms))
    print(sub, "完成", len(syms), flush=True)


# ---------- 解析 ----------
INE_P = {"SC", "NR", "LU", "BC", "EC"}
SINGLE = date(2020, 1, 1)         # 上期所、大商所、郑商所 2020-01-01 起成交量和持仓量由双边改为单边
COLS = ["d", "exch", "product", "contract", "open", "high", "low", "close", "settle", "pre_settle", "volume", "oi", "turnover", "src"]


def num(x):
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    x = x.replace(",", "").strip()
    try:
        return float(x)
    except ValueError:
        return None


def rd(p):
    return gzip.decompress(p.read_bytes())


def p_shfe(p, src):
    b = rd(p)
    if not b:
        return
    d = f"{p.name[:4]}-{p.name[4:6]}-{p.name[6:8]}"
    for x in json.loads(b)["o_curinstrument"]:
        g, m = (x.get("PRODUCTGROUPID") or x["PRODUCTID"]).strip().lower().removesuffix("_f"), str(x["DELIVERYMONTH"]).strip()
        if not re.fullmatch(r"[a-z]{2}", g) or not re.fullmatch(r"\d{4}", m):     # 去掉小计、总计、期转现 efp、sc_tas
            continue
        g = g.upper()
        yield (d, "INE" if g in INE_P else "SHFE", g, g + m, *(num(x[k]) for k in ("OPENPRICE", "HIGHESTPRICE", "LOWESTPRICE", "CLOSEPRICE", "SETTLEMENTPRICE", "PRESETTLEMENTPRICE", "VOLUME", "OPENINTEREST")), num(x.get("TURNOVER")), src)


def czce_code(c, d):
    """郑商所代码只有 3 位年月：取不早于交易月份的最近一个年份。"""
    g, y, m = c[:2], int(c[2]), int(c[3:5])
    yy = next(v for v in range(d.year, d.year + 10) if v % 10 == y and (v, m) >= (d.year, d.month))
    return g, f"{g}{yy % 100:02d}{m:02d}"


def p_czce(p):
    b = rd(p)
    if not b:
        return
    try:
        t = b.decode("utf8")
    except UnicodeDecodeError:
        t = b.decode("gbk", "replace")
    dd = date(int(p.name[:4]), int(p.name[4:6]), int(p.name[6:8]))
    head = re.search(r"\((\d{4}-\d\d-\d\d)\)", t[:200])
    if head and head.group(1) != str(dd):
        raise ValueError(f"{p} 表头日期 {head.group(1)}")
    for ln in t.splitlines():
        f = [z.strip() for z in (ln.split("|") if "|" in ln else ln.split(","))]
        if not re.fullmatch(r"[A-Z]{2}\d{3}", f[0]):
            continue
        g, c = czce_code(f[0], dd)
        v = [num(z) for z in f[1:13]]     # 昨结 开 高 低 收 结 涨跌1 涨跌2 量 仓 增减 额(万元)
        yield (str(dd), "CZCE", g, c, v[1], v[2], v[3], v[4], v[5], v[0], v[8], v[9], v[11], "czce")


def p_gfex(p):
    b = rd(p)
    if not b:
        return
    d = f"{p.name[:4]}-{p.name[4:6]}-{p.name[6:8]}"
    for x in json.loads(b).get("data") or []:
        g, m = (x.get("varietyOrder") or "").upper(), str(x.get("delivMonth") or "")
        if re.fullmatch(r"\d{4}", m) and re.fullmatch(r"[A-Z]{2}", g):
            yield (d, "GFEX", g, g + m, *(num(x[k]) for k in ("open", "high", "low", "close", "clearPrice", "lastClear", "volumn", "openInterest", "turnover")), "gfex")


def p_cffex(p):
    for k, ls in json.loads(rd(p)).items():
        h = [z.strip() for z in ls[0].split(",")]
        ix = [h.index(z) for z in ("今开盘", "最高价", "最低价", "今收盘", "今结算", "前结算", "成交量", "持仓量", "成交金额")]
        for ln in ls[1:]:
            f = [z.strip() for z in ln.split(",")]
            g = re.match(r"[A-Z]+", f[0]).group()
            yield (f"{k[:4]}-{k[4:6]}-{k[6:8]}", "CFFEX", g, f[0], *(num(f[i]) for i in ix), "cffex")


def p_sina(p, exch, old):
    c = p.name[:-3]
    for x in json.loads(rd(p)):
        g = c[:-4]
        if old:
            yield (x[0], exch, g, c, num(x[1]), num(x[2]), num(x[3]), num(x[4]), None, None, num(x[5]), None, None, "sina_old")
        else:
            yield (x["d"], exch, g, c, num(x["o"]), num(x["h"]), num(x["l"]), num(x["c"]), num(x["s"]), None, num(x["v"]), num(x["p"]), None, "sina")


def frame(it):
    import polars as pl
    sch = {c: (pl.String if c in ("d", "exch", "product", "contract", "src") else pl.Float64) for c in COLS}
    return pl.DataFrame(list(it), schema=sch, orient="row")


def split_recycled(o, others):
    """新浪旧接口在 2009 年以前把同月份的历年合约接在一个文件里（如 M0801 从 2000 年开始）。
    豆粕、玉米、豆油合约只存续 12 个月，每年在交割月第 10 个交易日后换下一年，据此还原真实合约；
    黄大豆 1 号存续 18 个月，接法不唯一，只留自己的那一段；其余品种超过 12 个月的行删除。"""
    import polars as pl
    days = pl.concat([f.filter(pl.col("src") == "shfe").select("d") for f in others]).unique().sort("d")
    days = days.with_columns(k=pl.col("d").rank("ordinal").over(pl.col("d").str.slice(0, 7)))
    o = o.join(days, on="d", how="inner")            # 同时去掉非交易日（2002-01-07 以前没有日历，一并舍去）
    yy, mm = pl.col("contract").str.slice(-4, 2).cast(pl.Int32), pl.col("contract").str.slice(-2, 2).cast(pl.Int32)
    o = o.with_columns(mo=(2000 + yy - pl.col("d").str.slice(0, 4).cast(pl.Int32)) * 12 + mm - pl.col("d").str.slice(5, 2).cast(pl.Int32))
    back = ((pl.col("mo") - 12).clip(0, None) / 12).ceil().cast(pl.Int32)
    back = pl.when((pl.col("mo") - back * 12 == 12) & (pl.col("k") <= 10)).then(back + 1).otherwise(back)
    o = o.with_columns(back=pl.when(pl.col("product") == "A").then(((pl.col("mo") > 18) | ((pl.col("mo") == 18) & (pl.col("k") <= 10))).cast(pl.Int32)).otherwise(back))
    fix = pl.col("product").is_in(["M", "C", "Y"]) & (yy <= 9) & (yy - pl.col("back") >= 2)
    print("新浪旧接口：原样", o.filter(pl.col("back") == 0).height, "还原到更早合约", o.filter((pl.col("back") > 0) & fix).height, "删除", o.filter((pl.col("back") > 0) & ~fix).height)
    o = o.filter((pl.col("back") == 0) | fix)
    new = pl.col("product") + (yy - pl.col("back")).cast(pl.String).str.zfill(2) + pl.col("contract").str.slice(-2, 2)
    return o.with_columns(contract=new, src=pl.when(pl.col("back") > 0).then(pl.lit("sina_old2")).otherwise(pl.col("src"))).select(COLS)


def build():
    import polars as pl

    from lab import lake
    F = []
    for src in ("shfe", "ine"):
        for yd in sorted((RAW / src).iterdir()):
            F.append(frame(r for p in sorted(yd.glob("*.gz")) for r in p_shfe(p, src)))
    for yd in sorted((RAW / "czce").iterdir()):
        F.append(frame(r for p in sorted(yd.glob("*.gz")) for r in p_czce(p)))
    F.append(frame(r for p in sorted((RAW / "gfex").glob("*/*.gz")) for r in p_gfex(p)))
    F.append(frame(r for p in sorted((RAW / "cffex").glob("*.gz")) for r in p_cffex(p)))
    F.append(frame(r for p in sorted((RAW / "sina_dce").glob("*.gz")) for r in p_sina(p, "DCE", False)))
    F.append(frame(r for p in sorted((RAW / "sina_gfex").glob("*.gz")) for r in p_sina(p, "GFEX", False)))
    F.append(split_recycled(frame(r for p in sorted((RAW / "sina_dce_old").glob("*.gz")) for r in p_sina(p, "DCE", True)), F))
    d = pl.concat([f for f in F if f.height]).with_columns(pl.col("d").str.to_date())
    assert d["d"].max() <= END
    n0 = d.height
    # 同一合约同一天有两个来源时，官网优先、新浪新接口其次、新浪旧接口最后
    rank = {"shfe": 1, "ine": 0, "czce": 0, "gfex": 0, "cffex": 0, "sina": 2, "sina_old": 3, "sina_old2": 4}
    d = (d.with_columns(rk=pl.col("src").replace_strict(rank, return_dtype=pl.Int8)).sort("contract", "d", "rk")
          .unique(["contract", "d"], keep="first", maintain_order=True).drop("rk"))
    # 价格为 0 表示当天没有成交或来源缺值，记为空
    P = ["open", "high", "low", "close", "settle", "pre_settle"]
    d = d.with_columns(pl.when(pl.col(c) > 0).then(pl.col(c)) for c in P)
    # 到期月：用于检查来源里的错行（新浪旧接口个别合约混入更早的同名合约）
    d = d.with_columns(ym=pl.date(2000 + pl.col("contract").str.slice(-4, 2).cast(pl.Int32), pl.col("contract").str.slice(-2, 2).cast(pl.Int32), 1))
    bad = (pl.col("d") >= pl.col("ym").dt.offset_by("1mo").dt.offset_by("12d")) | (pl.col("d") < pl.col("ym").dt.offset_by("-40mo"))
    print("到期后或上市前过早的行（删除）:", d.filter(bad).group_by("src", "exch").len().rows())
    d = d.filter(~bad).drop("ym")
    # 新浪旧接口混有少量非交易日的行：五个商品交易所交易日相同，以上期所官网有数据的日子为准
    days = d.filter(pl.col("exch") == "SHFE")["d"].unique()
    print("非交易日的行（删除）:", d.filter(~pl.col("d").is_in(days.implode())).group_by("src").len().rows())
    d = d.filter(pl.col("d").is_in(days.implode()))
    # 量、仓、额统一成单边
    two = (pl.col("d") < SINGLE) & pl.col("exch").is_in(["SHFE", "INE", "CZCE", "DCE"])
    d = d.with_columns((pl.when(two).then(pl.col(c) / 2).otherwise(pl.col(c))).alias(c) for c in ("volume", "oi", "turnover"))
    # 上期所 2018-09～2019-03 没有成交的行成交量是空串，记为 0
    d = d.with_columns(pl.when(pl.col("exch").is_in(["SHFE", "INE"])).then(pl.col("volume").fill_null(0)).otherwise(pl.col("volume")).alias("volume"))
    # traded：当天有盘中成交价。只有量没有价的行（最后交易日的交割配对、期转现）算 False，量保留。
    # 没有成交的行：开高低留空；收盘价上期所、广期所填当日结算价，郑商所为空，都不能当成交价用
    d = d.with_columns(traded=(pl.col("volume").fill_null(0) > 0) & pl.col("high").is_not_null() & pl.col("close").is_not_null())
    d = d.with_columns(pl.when(pl.col("traded")).then(pl.col(c)).alias(c) for c in ("open", "high", "low"))
    # 新浪旧接口有少量整行错值（例如 2017-05-25 玉米淀粉记成 7）：收盘价不到该合约中位数 10% 或超过 10 倍的整行删除
    err = pl.col("src").str.starts_with("sina_old") & ~(pl.col("close") / pl.col("close").median().over("contract")).fill_null(1).is_between(0.1, 10)
    print("错值行（删除）:", d.filter(err).height, d.filter(err)["contract"].unique().to_list())
    d = d.filter(~err)
    # 新浪旧接口有几天把前一交易日整行抄过来（2006-07-03、2006-07-18、2007-07-16 几乎全部合约）：开高低收量都相同的后一行删除
    d = d.sort("contract", "d")
    dup = pl.col("src").str.starts_with("sina_old") & (pl.col("volume") >= 20) & pl.all_horizontal([(pl.col(c) == pl.col(c).shift(1).over("contract")).fill_null(False) for c in ("open", "high", "low", "close", "volume")])
    print("整行重复（删除）:", d.filter(dup).height, d.filter(dup).group_by("d").len().sort("len", descending=True).head(4).rows())
    d = d.filter(~dup)
    d = d.with_columns(ts=pl.col("d").cast(pl.Datetime("us")).dt.offset_by("7h").dt.replace_time_zone("UTC")).drop("d")
    # 逐合约乘数：需要先跑过 spec；没有就留空
    try:
        sm = dict(lake.scan("d10_cnfut_spec").select("product", "mult").collect().iter_rows())
    except FileNotFoundError:
        sm = {}
    d = d.with_columns(mult=mult_expr(sm))
    d = d.select("ts", "exch", "product", "contract", "open", "high", "low", "close", "settle", "pre_settle", "volume", "oi", "turnover", "mult", "traded", "src").sort("ts", "exch", "contract")
    for (y,), g in d.with_columns(y=pl.col("ts").dt.year()).group_by("y"):
        lake.write("d10_cnfut_contract", g.drop("y"), ts_col="ts", part=str(y))
    print("原始行", n0, "入库行", d.height, d["ts"].min(), d["ts"].max())
    print(d.group_by("exch").agg(pl.col("product").n_unique(), pl.col("contract").n_unique(), pl.len(), pl.col("ts").min().dt.date().alias("a"), pl.col("ts").max().dt.date().alias("b")).sort("exch"))


# ---------- 合约规格 ----------
# 现行合约乘数以外的历史变更，全部用上期所日文件的成交额反推核实过（FB 按报价单位由 元/张 变 元/立方米 判断）
OLD_MULT = {"WS": 10, "WT": 10, "ER": 10, "RO": 5, "ME": 50, "TC": 200, "LR": 20}     # 已停用代码
# 境内个人开户后不能直接交易、需另行开通的品种（来源见说明文档第 5 节）
W50 = {"SC", "T", "TF", "TS", "TL"}
W10 = {"TA", "PX", "PR", "PF", "OI", "RM", "PK", "I", "A", "B", "M", "Y", "P", "NI", "BC", "EC", "LU", "NR", "LC"}
# 数据集起点早于本数据的品种：上市日期取自交易所公开资料（记忆核对，只作参考）；其余品种取数据里第一个交易日
LISTED = {"CU": "1993-03-01", "AL": "1992-05-28", "RU": "1993-11-01", "A": "2002-03-15", "M": "2000-07-17", "B": "2004-12-22", "C": "2004-09-22", "Y": "2006-01-09",
          "CF": "2004-06-01", "SR": "2006-01-06", "TA": "2006-12-18", "RO": "2007-06-08", "ER": "2009-04-20", "WS": "2003-03-28", "WT": "1993-05-28"}


def mult_expr(spec_mult):
    """逐合约乘数（每 1 单位报价对应的元数）。"""
    import polars as pl
    c, d = pl.col("contract"), pl.col("ts").dt.date()
    base = pl.col("product").replace_strict({**spec_mult, **OLD_MULT}, default=None, return_dtype=pl.Float64)
    return (pl.when(pl.col("product") == "RU").then(pl.when(c >= "RU1208").then(10.0).otherwise(5.0))
              .when(pl.col("product") == "FU").then(pl.when(c < "FU1202").then(10.0).when(c < "FU1901").then(50.0).otherwise(10.0))
              .when(pl.col("product") == "PB").then(pl.when(d < date(2013, 9, 2)).then(25.0).otherwise(5.0))
              .when(pl.col("product") == "FB").then(pl.when(c < "FB2005").then(500.0).otherwise(10.0))
              .otherwise(base))


def official_params(asof):
    """官网结算参数：{合约: (保证金率, 涨跌停幅度或 None)}，以及郑商所交易时间。大商所、中金所官网取不到。"""
    out, night = {}, {}
    for i in range(1, 12):
        d = asof - timedelta(i)
        t = fetch("GET", f"http://www.czce.com.cn/cn/DFSStaticFiles/Future/{d.year}/{d:%Y%m%d}/FutureDataClearParams.txt").decode("utf8") if d.weekday() < 5 else ""
        if "合约代码" in t:
            break
    for ln in t.splitlines():
        f = [z.strip() for z in ln.split("|")]
        if re.fullmatch(r"[A-Z]{2}\d{3}", f[0]):
            out[czce_code(f[0], d)[1]] = (float(f[4]) / 100, float(f[5].strip("±")) / 100)
    x = fetch("GET", f"http://www.czce.com.cn/cn/DFSStaticFiles/Future/{d.year}/{d:%Y%m%d}/FutureDataReferenceData.xml").decode("utf8")
    for g, h in re.findall(r"<PrdCd>([A-Z]{2})</PrdCd>\s*<PrdTp>期货</PrdTp>.*?<TrdHrs>(.*?)</TrdHrs>", x, re.S):
        m = re.match(r"21:00-(\d\d:\d\d)", h)
        night[g] = m.group(1) if m else ""
    for h in ("shfe.com.cn", "ine.cn"):
        for r in json.loads(fetch("GET", f"https://www.{h}/data/tradedata/future/dailydata/js{d:%Y%m%d}.dat"))["o_cursor"]:
            out[r["INSTRUMENTID"].upper()] = (float(r["SPECLONGMARGINRATIO"]), None)
    b = fetch("POST", "http://www.gfex.com.cn/u/interfacesWebTtQueryTradPara/loadDayList", data={"trade_type": "0"},
              headers={"X-Requested-With": "XMLHttpRequest", "Referer": "http://www.gfex.com.cn/gfex/rjycs/ywcs.shtml"})
    for r in json.loads(b)["data"]:
        if r.get("specBuyRate") and r.get("riseLimitRate"):          # 期权行没有这两个值
            out[r["contractId"].upper()] = (float(r["specBuyRate"]), float(r["riseLimitRate"]))
    return d, out, night


def spec():
    """现行规格快照。只取费率、保证金、涨跌停、交易时间，不保留快照里的行情。"""
    import pandas as pd
    import polars as pl

    from lab import lake
    asof = date.today()
    o = pd.read_html(io.StringIO(fetch("GET", "http://openctp.cn/fees.html").decode("utf8")))[0]
    o = o[~o["品种代码"].str.contains("_") & ~o["品种代码"].isin(["IF", "IH", "IC", "IM"])]
    o = o.sort_values("持仓量", ascending=False).drop_duplicates(["交易所", "品种代码"])      # 每个品种取持仓最大的合约
    g = pd.read_html(io.StringIO(fetch("GET", f"https://www.gtjaqh.com/pc/calendar?date={asof - timedelta(1):%Y%m%d}").decode("utf8")))[0]
    g.columns = [c[1] if isinstance(c, tuple) else c for c in g.columns]
    gt = {str(r["代码"]).upper(): r for _, r in g.iterrows()}
    pct = lambda x: round(float(str(x).strip("%")) / 100, 5)
    fee = lambda v: round(max(float(v) - 1e-6, 0), 7)       # openctp 在交易所标准上统一加了 0.01 元和百万分之一
    yuan = lambda v: round(max(float(v) - 0.01, 0), 2)
    first = dict(lake.scan("d10_cnfut_contract").group_by("product").agg(pl.col("ts").min().dt.date()).collect().iter_rows())
    pday, off, night = official_params(asof)
    print("官网参数日期", pday, len(off))
    rows = []
    for _, r in o.iterrows():
        p = r["品种代码"].upper()
        q = gt.get(p)
        if p not in first:       # 2026-05 以后才上市的品种，合约数据里没有，不收
            print("跳过新品种", r["交易所"], p, r["品种名称"])
            continue
        # 夜盘：只看新浪 60 分钟线的时刻，价格丢弃
        c = str(r["合约代码"])
        c4 = (c if re.fullmatch(r"[A-Za-z]+\d{4}", c) else re.sub(r"([A-Z]+)(\d)(\d\d)", lambda m: f"{m[1]}{asof.year // 10 % 10 + (int(m[2]) < asof.year % 10)}{m[2]}{m[3]}", c)).upper()
        b = fetch("GET", f"https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_x=/InnerFuturesNewService.getFewMinLine?symbol={c4}&type=30", ok404=False).decode("gbk", "replace")
        tm = {t for t in re.findall(r'"d":"[\d-]+ (\d\d:\d\d)', b)}
        nt = {t for t in tm if t > "20:00" or t < "05:00"}
        end = None if not tm else ("" if not nt else (max(t for t in nt if t < "05:00") if any(t < "05:00" for t in nt) else max(nt)))
        if r["交易所"] == "CZCE":
            end = night[p]                       # 郑商所以官网交易时间为准（不活跃品种没有分钟线）
        mo, lo = off.get(c4, (None, None))       # 保证金、涨跌停：有官网值用官网，否则用 openctp、国泰君安期货
        rows.append(dict(
            exch=r["交易所"], product=p, name=r["品种名称"], mult=float(r["合约乘数"]), tick=float(r["最小跳动"]), main_contract=c4,
            margin_exch=mo or float(r["做多保证金率"]), margin_src="官网" if mo else "openctp", margin_broker=pct(q["交易保证金比例"]) if q is not None else None, limit_pct=lo or (pct(q["涨跌停板幅度"]) if q is not None else None),
            fee_open_rate=fee(r["开仓费率"]), fee_open_yuan=yuan(r["开仓费用/手"]), fee_close_rate=fee(r["平仓费率"]), fee_close_yuan=yuan(r["平仓费用/手"]),
            fee_today_rate=fee(r["平今费率"]), fee_today_yuan=yuan(r["平今费用/手"]), night_end=end,
            access="50万" if p in W50 else "10万" if p in W10 else "直接", list_date=date.fromisoformat(LISTED[p]) if p in LISTED else first[p]))
    # ts 是品种上市日；费率、保证金等是 asof 当天的快照，不是历史值
    d = pl.DataFrame(rows, infer_schema_length=None).with_columns(asof=pl.lit(asof), ts=pl.col("list_date").cast(pl.Datetime("us")).dt.offset_by("7h").dt.replace_time_zone("UTC")).sort("exch", "product")
    lake.write("d10_cnfut_spec", d, ts_col="ts", part="spec")
    pl.Config.set_tbl_rows(100), pl.Config.set_tbl_cols(30), pl.Config.set_tbl_width_chars(260)
    print(d.drop("ts", "asof", "main_contract"))


if __name__ == "__main__":
    if sys.argv[1] == "spec":
        spec()
    if sys.argv[1] == "build":
        build()
    if sys.argv[1] == "download":
        src = sys.argv[2]
        if src == "sina":
            dl_sina()
            dl_sina(GFEX, "sina_gfex", (2023, 1))
            dl_sina(sub="sina_dce_old", ym0=(2005, 1), ym1=(2019, 12), get=sina_old)
        else:
            a = date.fromisoformat(sys.argv[3]) if len(sys.argv) > 3 else START[src]
            b = date.fromisoformat(sys.argv[4]) if len(sys.argv) > 4 else END
            (dl_cffex if src == "cffex" else lambda x, y: dl_days(src, x, y))(max(a, START[src]), b)
