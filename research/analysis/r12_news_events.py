"""NEWS-plan 第 0 步：事件库（在线归线、编码、对应标的）、计数、最小可检测效应。

规则：r12_rules.py（定稿说明 docs/research/NEWS-step0-coding.md，sha256 已记入 trials）。
  uv run python research/analysis/r12_news_events.py news    # 只用新闻：编码、归线、计数（不读价格）
  uv run python research/analysis/r12_news_events.py power   # 读事件前的现货日线：流动性门槛、规模、MDE
结果在 data/research/r12_news_events/。
"""

import json
import math
import os
import re
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import polars as pl

import r12_rules as R
from lab import lake, trials
from lab.paths import data_root

OUT = data_root() / "research" / "r12_news_events"
RAW = data_root() / "raw" / "news"
DBG = "_debug_partial" if os.environ.get("R12_DEBUG") else ""   # 抓取未完成时的调试运行
CV_START, CV_END = "2022-01-01", "2025-07-01"
PAIR = re.compile(r"\b[A-Za-z0-9]+/[A-Za-z0-9]+\b")
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*")


# ---------------- 代币词典 ----------------

def token_dict():
    syms = {s.removesuffix("USDT") for s in
            lake.scan("bn_spot_1d").select("inst_id").unique().collect()["inst_id"].to_list() if s.endswith("USDT")}
    syms -= R.A_EXCLUDE
    names: dict[str, str] = {}
    by_id: dict[str, str] = {}

    def add_name(name, sym):
        if not name or not sym or sym not in syms:
            return
        n = re.sub(r"\s+v\d+$", "", name.strip().lower())
        # 系统性实体（交易所、稳定币等）的名字不当作 A 组代币名（"Binance" 不对应 BNB）
        if len(n) >= 4 and n not in R.NAME_STOP and not R.SYSTEMIC.search(name):
            names.setdefault(n, sym)

    for p in json.loads((RAW / "defillama" / "protocols.json").read_text()):
        sym = (p.get("symbol") or "").upper()
        if sym in syms:
            by_id[str(p.get("id"))] = sym
        add_name(p.get("name"), sym)
    # 修订 2：DeFiLlama 里没有的主要币名称（补"Ethereum Classic"等，名称 → 代码）
    for n, sym in {"ethereum classic": "ETC", "bitcoin cash": "BCH", "bitcoin gold": "BTG", "bitcoin sv": "BSV",
                   "ripple": "XRP", "cardano": "ADA", "litecoin": "LTC", "dogecoin": "DOGE", "polkadot": "DOT",
                   "chainlink": "LINK", "solana": "SOL", "avalanche": "AVAX", "tron": "TRX", "stellar": "XLM",
                   "monero": "XMR", "tezos": "XTZ", "iota": "IOTA", "zcash": "ZEC", "shiba inu": "SHIB",
                   "axie infinity": "AXS", "ronin": "RONIN", "polygon": "POL", "toncoin": "TON", "eos": "EOS"}.items():
        if sym in syms:
            names[n] = sym
    chain_sym = {}
    for c in json.loads((RAW / "defillama" / "chains.json").read_text()):
        sym = (c.get("tokenSymbol") or "").upper()
        add_name(c.get("name"), sym)
        if c.get("name"):
            chain_sym[c["name"].lower()] = sym
    return syms, names, by_id, chain_sym


def find_tokens(title, syms, names, structured=False):
    out = []
    words = WORD.findall(title)
    for w in words:
        w2 = w.strip(".-")
        if w2.isupper() and len(w2) >= 3 and w2 in syms and (structured or w2 not in R.AMBIGUOUS):
            out.append(w2)
    low = [w.strip(".-").lower() for w in words]
    for n in (3, 2, 1):
        for i in range(len(low) - n + 1):
            s = names.get(" ".join(low[i:i + n]))
            if s:   # 名称本身不易混（"axie infinity"），易混表只管代码（修订 2）
                out.append(s)
    return list(dict.fromkeys(out))


# ---------------- 编码 ----------------

def code_items():
    syms, names, by_id, chain_sym = token_dict()
    df = lake.scan("news_items").collect().sort("known_at")
    # 修订 4：基础性威胁的确凿新进展（任一来源、不论能否对应标的），之后 7 天内的评论类标题照常算事件
    # 2026-12-09 CryptoPanic 合集：每家媒体单独算一个来源（cp:域名），按媒体对待
    df = df.with_columns(pl.when(pl.col("source") == "cryptopanic")
                         .then(pl.lit("cp:") + pl.col("extra").str.json_path_match("$.domain"))
                         .otherwise(pl.col("source")).alias("source"))
    anchors = [r["known_at"] for r in df.iter_rows(named=True)
               if (is_media(r["source"]) and R.foundation_strong(r["title"] or ""))
               or (r["source"] == "bitcoincore" and R.CORE_ADVISORY.search(r["title"] or ""))]   # 修订 5
    near_anchor = lambda t: any(timedelta(0) <= t - a <= timedelta(days=R.FOUNDATION_ANCHOR_DAYS) for a in anchors)
    rows = []
    for r in df.iter_rows(named=True):
        t, src = r["title"] or "", r["source"]
        if src == "defillama_hack":
            ex = json.loads(r["extra"])
            fam, rev, subst, tier = "hack", None, 2, 1
            amt = ex.get("amount")
            sym = by_id.get(str(ex.get("defillamaId")))
            toks = [sym] if sym else find_tokens(t, syms, names)
            if not toks and ex.get("targetType") == "Chain":
                cs = chain_sym.get((ex.get("chain") or [""])[0].lower() if isinstance(ex.get("chain"), list)
                                   else str(ex.get("chain") or "").lower())
                toks = [cs] if cs and cs in syms else []
        elif src == "bitcoincore":   # 修订 5：只取安全公告，算 BTC 的基础性威胁
            if not R.CORE_ADVISORY.search(t):
                continue
            fam, rev, subst, tier, amt, toks = "foundation", None, 1, 3, None, []
        else:
            fam, rev = R.family(t), R.reverse(t)
            if fam is None and R.foundation_commentary(t) and R.FOUNDATION_TOPIC.search(t) and near_anchor(r["known_at"]):
                fam = "foundation"
            subst, tier, amt = R.substance(t), R.tier(t, src), R.amount_usd(t)
            toks = (find_tokens(t, syms, {}, structured=True) if src == "binance_delist"   # 公告只认代码
                    else find_tokens(t, syms, names))
        if fam is None and rev is None:
            continue
        tg = PAIR.sub(" ", t)   # 交易对写法（LML/USDT）里的稳定币不算系统性实体
        if src == "bitcoincore":
            grp, sys_ent = "S", "BTC"
        elif fam:
            grp = R.group(tg, fam, toks, src)
            sys_ent = R.systemic_entity(tg, fam) if grp == "S" else None
        else:   # 纯反向信号：单币，或点名的系统性机构 / 链
            sys_ent = next((k for k, rx in R.SYS_INST_RE + R.CHAIN_CORE_RE if rx.search(tg)), None)
            grp = "A" if toks else ("S" if sys_ent else None)
        retro = bool(fam) and src != "defillama_hack" and R.retrospective(tg, r["known_at"].year, sys_ent, fam)   # 修订 4
        fct = R.fact(tg, fam, subst)   # 规则方案 v2
        rows.append({"known_at": r["known_at"], "source": src, "title": t, "precision": r["time_precision"],
                     "family": fam, "reverse": rev, "subst": subst, "tier": tier, "amount": amt,
                     "fact": fct, "high_conf": grp == "S" and R.high_conf(tg, fct, subst, sys_ent),
                     "group": grp, "sys_entity": sys_ent, "retro": retro,
                     "tokens": toks[:5] if grp == "A" else ["BTC", "ETH"] if grp == "S" else []})
    return dedupe_defillama(rows)


MEDIA_SRC = {"cointelegraph", "decrypt", "bitcoinist", "newsbtc", "utoday"}   # 2026-12-08 补充四家媒体


def is_media(src: str) -> bool:
    return src in MEDIA_SRC or src.startswith("cp:")   # 2026-12-09 加 CryptoPanic 合集里的媒体


def dedupe_defillama(rows):
    """修订 2：DeFiLlama 的日期是发生日。如果媒体（原为 Cointelegraph，现为任一家媒体，见 is_media）在它前后（已知时间 −2 天～+6 天）报道了同一标的的
    安全类事件，丢掉 DeFiLlama 这条，用报道时间；没有报道的保留（已知时间 = 发生日次日结束）。"""
    ct = defaultdict(list)
    for r in rows:
        if is_media(r["source"]) and r["family"] and R.FAMILY_GROUP[r["family"]] == "security":
            for e in (r["tokens"] if r["group"] == "A" else [r["sys_entity"]]):
                ct[e].append(r["known_at"])
    out = []
    for r in rows:
        if r["source"] == "defillama_hack" and r["group"]:
            ents = r["tokens"] if r["group"] == "A" else [r["sys_entity"]]
            lo, hi = r["known_at"] - timedelta(days=2), r["known_at"] + timedelta(days=6)
            if any(lo <= x <= hi for e in ents for x in ct.get(e, [])):
                continue
        out.append(r)
    return out


# ---------------- 在线归线 ----------------

def build_threads(items):
    active: dict[tuple, dict] = {}
    last_by_key: dict[tuple, dict] = {}   # 修订 4：每个（标的, 大类）最近一条线，含已结束的
    threads, updates = [], []
    idle = timedelta(days=R.THREAD_IDLE_DAYS)
    for it in items:
        if it["group"] is None:
            continue
        ents = [it["sys_entity"]] if it["group"] == "S" else it["tokens"]   # 修订 2：S 组按机构 / 链 / 辖区分线
        for ent in ents:
            # 过期的线先结束
            # 规则方案 v2：只有实质消息才重置"无进展"计时（last_subst）
            for k in [k for k, th in active.items() if it["known_at"] - th["last_subst"] > idle]:
                del active[k]
            if it["family"] is None:          # 纯反向信号：加入该标的最近一条存续线
                cands = [th for k, th in active.items() if k[0] == ent]
                if not cands:
                    continue
                th = max(cands, key=lambda x: x["last_subst"])
            else:
                key = (ent, R.FAMILY_GROUP[it["family"]])
                th = active.get(key)
                if th is None and it.get("retro"):
                    # 修订 4：回顾报道不另起事件线；挂到上一条同类线上，只计数，不更新状态、不出 update
                    if prev := last_by_key.get(key):
                        prev["n_retro"] += 1
                    continue
                if th is None:
                    th = {"id": len(threads), "entity": ent, "group": it["group"], "fgroup": key[1],
                          "first": it["known_at"], "last": it["known_at"], "last_subst": it["known_at"],
                          "max_subst": -1, "max_tier": -1, "facts": set(),
                          "n_esc": 0, "reverses": [], "times": [], "amount": None, "first_subst": it["subst"],
                          "first_precision": it["precision"], "first_title": it["title"], "families": set(), "n_retro": 0}
                    threads.append(th)
                    active[key] = th
                    last_by_key[key] = th
            new_fact = bool(it["fact"]) and it["fact"] not in th["facts"]
            esc = new_fact and bool(th["times"])   # 规则方案 v2：新事实类型首次出现算升级（不含首条）
            if it["family"] is not None:
                th["n_esc"] += esc
                if it["fact"]:
                    th["facts"].add(it["fact"])
                th["max_subst"] = max(th["max_subst"], it["subst"])
                th["max_tier"] = max(th["max_tier"], it["tier"])
                th["families"].add(it["family"])
                if th["amount"] is None and it["amount"]:
                    th["amount"] = it["amount"]
            if it["reverse"]:
                th["reverses"].append(it["reverse"])
            th["times"].append(it["known_at"])
            th["last"] = it["known_at"]
            if it["reverse"] or (it["family"] is not None and it["subst"] >= 1):
                th["last_subst"] = it["known_at"]
            recent = sum(1 for x in th["times"] if it["known_at"] - x <= timedelta(hours=R.H_BREADTH_HOURS))
            h = R.h_score(max(th["max_subst"], 0), max(th["max_tier"], 0), th["n_esc"], recent, None, th["reverses"])
            updates.append({"thread": th["id"], "known_at": it["known_at"], "h_noscale": h, "title": it["title"],
                            "source": it["source"], "subst": it["subst"], "tier": it["tier"], "reverse": it["reverse"],
                            "fact": it["fact"], "new_fact": new_fact, "escalation": esc, "high_conf": it["high_conf"],
                            "amount": it["amount"]})
            if it["reverse"] == "settle":
                active = {k: v for k, v in active.items() if v is not th}
    return threads, updates


def news():
    OUT.mkdir(parents=True, exist_ok=True)
    items = code_items()
    threads, updates = build_threads(items)
    tdf = pl.DataFrame([{k: (sorted(v) if isinstance(v, set) else v) for k, v in th.items() if k not in ("times",)}
                        | {"n_items": len(th["times"]), "families": ",".join(sorted(th["families"])),
                           "facts": ",".join(sorted(th["facts"])),
                           "reverses": ",".join(th["reverses"])} for th in threads], infer_schema_length=None)
    udf = pl.DataFrame(updates, infer_schema_length=None)
    idf = pl.DataFrame([it | {"tokens": ",".join(it["tokens"])} for it in items], infer_schema_length=None)
    tdf.write_parquet(OUT / "threads.parquet")
    udf.write_parquet(OUT / "updates.parquet")
    idf.write_parquet(OUT / "items.parquet")
    summ = summarize(tdf, idf)
    import hashlib
    sha = {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in ("r12_rules.py", "r12_news_events.py")}
    trials.record("r12_news_events", variant="rules_v2_facts" + DBG, sample="in_sample",
                  params=sha | {"change": "事实类型；新事实类型首次出现算升级；只有实质消息延长事件线（NEWS-plan 第 14 节）"},
                  metrics=summ, note="只用新闻：编码、归线、计数")
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=str))


def summarize(tdf, idf):
    t = tdf.with_columns(pl.col("first").dt.year().alias("year"), pl.col("first").dt.date().alias("day"))
    cv = t.filter((pl.col("first") >= pl.lit(CV_START).str.to_datetime(time_zone="UTC"))
                  & (pl.col("first") < pl.lit(CV_END).str.to_datetime(time_zone="UTC")))
    out = {"items_event": idf.height,
           "items_mapped": idf.filter(pl.col("group").is_not_null()).height,
           "items_by_source": dict(idf.group_by("source").len().iter_rows()),
           "threads": t.height}
    for g in ("S", "A"):
        x, xc = t.filter(pl.col("group") == g), cv.filter(pl.col("group") == g)
        out[g] = {"threads": x.height, "threads_cv": xc.height, "event_days_cv": xc["day"].n_unique(),
                  "by_fgroup": dict(x.group_by("fgroup").len().iter_rows()),
                  "by_year": dict(sorted(x.group_by("year").len().iter_rows())),
                  "early_stage_share": round(x.filter(pl.col("first_subst") == 0).height / max(x.height, 1), 3),
                  "multi_item_share": round(x.filter(pl.col("n_items") >= 2).height / max(x.height, 1), 3),
                  "escalated_share": round(x.filter(pl.col("n_esc") >= 1).height / max(x.height, 1), 3),
                  "day_precision_share": round(x.filter(pl.col("first_precision") == "day").height / max(x.height, 1), 3)}
    return out


# ---------------- 读价格（只读事件前的数据） ----------------

def power():
    tdf = pl.read_parquet(OUT / "threads.parquet")
    need = set(tdf.filter(pl.col("group") == "A")["entity"].to_list()) | {"BTC", "ETH"}
    px = (lake.scan("bn_spot_1d").filter(pl.col("inst_id").is_in([f"{x}USDT" for x in need]))
          .select("ts", "inst_id", "close", "quote_volume").collect()
          .with_columns(pl.col("inst_id").str.strip_suffix("USDT").alias("sym"), pl.col("ts").dt.date().alias("d"))
          .sort("sym", "d").with_columns(pl.col("close").log().diff().over("sym").alias("r")))
    series = {s: g for (s,), g in px.partition_by("sym", as_dict=True).items()}
    btc = series["BTC"].select("d", pl.col("r").alias("rb"))

    rows = []
    for th in tdf.iter_rows(named=True):
        d0 = th["first"].date()
        ents = ["BTC", "ETH"] if th["group"] == "S" else [th["entity"]]
        for e in ents:
            g = series.get(e)
            if g is None:
                rows.append({"thread": th["id"], "sym": e, "status": "no_spot"})
                continue
            pre30 = g.filter((pl.col("d") < d0) & (pl.col("d") >= d0 - timedelta(days=30)))
            adv = pre30["quote_volume"].mean() if pre30.height >= 20 else None
            win = (g.filter((pl.col("d") >= d0 - timedelta(days=60)) & (pl.col("d") <= d0 - timedelta(days=6)))
                   .join(btc, on="d").drop_nulls(["r", "rb"]))
            sigma = None
            if win.height >= 40:
                if th["group"] == "S":
                    sigma = win["r"].std() * math.sqrt(3)
                else:
                    x, y = win["rb"].to_numpy(), win["r"].to_numpy()
                    beta = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
                    sigma = (y - y.mean() - beta * (x - x.mean())).std(ddof=1) * math.sqrt(3)
            status = ("ok" if adv is not None and sigma is not None and (th["group"] == "S" or adv >= 20e6)
                      else "illiquid" if adv is not None and adv < 20e6 else "no_history")
            scale = th["amount"] / adv if th["amount"] and adv else None
            h = R.h_score(max(th["max_subst"], 0), max(th["max_tier"], 0), th["n_esc"], 0, scale,
                          [x for x in (th["reverses"] or "").split(",") if x])
            rows.append({"thread": th["id"], "sym": e, "status": status, "adv": adv, "sigma3": sigma, "scale": scale,
                         "h_final_noBreadth": h})
    edf = pl.DataFrame(rows, infer_schema_length=None).join(
        tdf.select(pl.col("id").alias("thread"), "group", "fgroup", "first", "first_precision"), on="thread")
    edf.write_parquet(OUT / "thread_assets.parquet")

    out = {"status": {g: dict(edf.filter(pl.col("group") == g).group_by("status").len().iter_rows()) for g in ("S", "A")}}
    ok = edf.filter(pl.col("status") == "ok").with_columns(pl.col("first").dt.date().alias("day"))
    for g, start in (("S", CV_START), ("A", CV_START), ("S_daily_2017", "2017-08-17")):
        grp = g[0]
        x = ok.filter((pl.col("group") == grp) & (pl.col("first") >= pl.lit(start).str.to_datetime(time_zone="UTC"))
                      & (pl.col("first") < pl.lit(CV_END).str.to_datetime(time_zone="UTC")))
        n = x["day"].n_unique()
        sig = x["sigma3"].median() if x.height else None
        out[g] = {"thread_assets": x.height, "threads": x["thread"].n_unique(), "event_days": n,
                  "sigma3_median": sig,
                  "mde_one_sample": 2.123 * sig / math.sqrt(n) if n and sig else None,
                  "mde_stop_rule": 4.246 * sig / math.sqrt(n) if n and sig else None,
                  "by_year": dict(sorted(x.group_by(pl.col("first").dt.year()).agg(pl.col("day").n_unique()).iter_rows())),
                  "by_fgroup_days": dict(x.group_by("fgroup").agg(pl.col("day").n_unique()).iter_rows())}
    out["control_coverage_A"] = control_coverage(ok.filter(pl.col("group") == "A"))
    stop = all(out[g]["mde_stop_rule"] is None or out[g]["mde_stop_rule"] > 0.05 for g in ("S", "A"))
    out["stop"] = stop
    trials.record("r12_news_events", variant="power" + DBG, sample="in_sample",
                  params={"liq_usd": 20e6, "sigma_window": [-60, -6], "cv": [CV_START, CV_END]}, metrics=out,
                  note="第 0 步：流动性门槛、规模、最小可检测效应（只读事件前现货日线）")
    (OUT / "power.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


def control_coverage(a_ok):
    """A 组代币在事件前 90 天有没有 Cointelegraph 文章（按全部新闻的 URL slug 匹配代码或名称）。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))
    from news_sources import ct_urls
    u = ct_urls().filter(pl.col("section") == "news")
    _, names, _, _ = token_dict()
    inv = defaultdict(set)
    for n, s in names.items():
        inv[s].add(n.replace(" ", "-"))
    mentions = defaultdict(set)   # sym -> {month}
    for month, slug in u.select("month", "slug").iter_rows():
        txt = "-" + slug + "-"
        for sym in set(a_ok["sym"].to_list()):
            keys = inv[sym] | ({sym.lower()} if sym not in R.AMBIGUOUS else set())
            if any(f"-{k}-" in txt for k in keys):
                mentions[sym].add(month)
    hit = 0
    for r in a_ok.iter_rows(named=True):
        d = r["first"]
        months = {f"{(d - timedelta(days=k)).year}-{(d - timedelta(days=k)).month:02d}" for k in (30, 60, 90)}   # slug 只有月份，事件当月可能含事后文章，不用
        hit += bool(mentions[r["sym"]] & months)
    return {"n": a_ok.height, "covered": hit, "share": round(hit / max(a_ok.height, 1), 3)}


if __name__ == "__main__":
    {"news": news, "power": power}[sys.argv[1]]()
