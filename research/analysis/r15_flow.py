"""NEWS 方向：判断流程 v1（docs/research/NEWS-plan.md 第 13 节，用户 2026-12-09 确认）。

和 r14_llm_judge（v0）的区别：
  - 匿名化：代号后附角色描述（每步给新出现代号的说明）；补漏掉的真名、"[机构A] Network"类后缀、月日、价位；
  - 输出：去掉 state，改为三条路径 path（直接执行 / 监控 / 解除），加升级概率 p_escalate 和受影响资产 target；
  - 处在"直接执行"时，即使没有新消息也每 24 小时问一次，直到事件线结束（最后一条消息后 14 天）。
开发样本只用来检查流程（格式、每步有没有路径、匿名化漏网、两次独立作答是否一致），不看收益。

  uv run python research/analysis/r15_flow.py build                 # 开发样本：泄漏筛查里没认出、部分认出的线
  uv run python research/analysis/r15_flow.py next L R              # 放出事件线 L 第 R 次作答的下一步
  uv run python research/analysis/r15_flow.py answer L R '<json>'
  uv run python research/analysis/r15_flow.py check                 # 汇总流程检查，记试验
"""

import hashlib
import json
import re
import sys
from datetime import timedelta
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
import r14_llm_judge as J  # noqa: E402
import r14_leak_screen as LS  # noqa: E402

from lab import lake, trials  # noqa: E402
from lab.paths import data_root  # noqa: E402

ROOT = data_root() / "research" / "r15_flow"
LINES = ROOT / "lines"
PROMPT = Path(__file__).with_name("r15_prompt_v2.md")   # v1 = r15_prompt.md（作答编号 1～2），v2 作答编号 11～12
SILENT_H = 24          # 处在"直接执行"时，没有新消息也每 24 小时问一次
THREAD_END_H = 14 * 24  # r12 事件线：14 天没有新消息即结束

INST_ROLE = {
    "Binance": "头部中心化交易所", "Coinbase": "美国上市的头部中心化交易所", "FTX": "头部中心化交易所（与其关联交易公司共用一个代号）",
    "OKX": "头部中心化交易所", "Kraken": "美国大型中心化交易所", "Bybit": "头部衍生品交易所", "Huobi": "大型中心化交易所",
    "Bitfinex": "老牌中心化交易所", "BitMEX": "衍生品交易所", "KuCoin": "大型中心化交易所", "Gemini": "美国中心化交易所",
    "Crypto.com": "大型中心化交易所", "Celsius": "加密借贷平台", "Voyager": "加密经纪和借贷平台", "BlockFi": "加密借贷平台",
    "Genesis": "机构加密借贷商", "MtGox": "多年前倒闭、仍在破产清算的交易所", "Silvergate": "服务加密行业的美国银行",
    "SignatureBank": "服务加密行业的美国银行", "Grayscale": "加密资管公司（[主流币1] 信托）", "Tether": "最大稳定币及其发行方",
    "USDC": "第二大稳定币及其发行方", "BUSD": "稳定币及其发行方", "DAI": "去中心化稳定币协议", "Terra": "算法稳定币及其公链",
    # r14 ORGS（小写键）
    "ftt": "交易所平台币", "luna": "公链代币", "ust": "算法稳定币", "terraform labs": "公链开发公司",
    "three arrows capital": "大型加密对冲基金", "digital currency group": "加密行业控股集团", "silicon valley bank": "美国中型银行",
    "binance.us": "头部交易所的美国分支", "bnb": "交易所平台币（市值前 5）", "busd": "稳定币", "paxos": "稳定币发行方",
    "ripple": "支付公司及其代币（市值前 10）", "solana": "公链（市值前 10）", "tron": "公链（市值前 20）", "polygon": "以太坊扩容链",
    "ronin": "游戏链", "axie infinity": "链游", "safe": "多签钱包", "wintermute": "做市商", "jump": "量化交易和做市公司",
    "galaxy digital": "加密金融公司", "blackrock": "全球最大资管公司", "google": "科技巨头", "ibm": "科技巨头",
    "microsoft": "科技巨头", "willow": "量子芯片", "bitwise": "加密资管公司", "strategy": "大量持有 [主流币1] 的上市公司",
    "robinhood": "美国零售券商", "cel": "借贷平台代币", "ethena": "合成美元协议", "tribe capital": "风险投资机构",
    "btq": "量子安全公司", "gemini": "美国中心化交易所", "kraken": "美国大型中心化交易所", "okx": "头部中心化交易所",
    "bitfinex": "老牌中心化交易所", "bitmex": "衍生品交易所", "kucoin": "大型中心化交易所", "crypto.com": "大型中心化交易所",
    "huobi": "大型中心化交易所",
}
EXTRA_ORGS = {
    "WazirX": "印度交易所", "Remitano": "交易所", "Northern Data": "数据中心公司", "Cumberland DRW": "做市商",
    "Galois Capital": "加密对冲基金", "Bittrex": "交易所", "Bitstamp": "老牌交易所", "Sullivan & Cromwell": "律师事务所",
    "LayerZero": "跨链协议", "Fahrenheit": "投资财团", "NovaWulf": "投资机构", "StakeHound": "质押服务商", "KeyFi": "DeFi 公司",
    "Citadel Securities": "大型做市商", "DWF Labs": "做市商", "Fir Tree": "对冲基金", "Osprey": "资管公司",
    "PayPal": "支付巨头", "PYUSD": "支付公司的稳定币", "AU10TIX": "身份验证服务商", "3Commas": "交易机器人平台",
    "Prince Group": "跨国企业集团", "Immutable": "游戏链公司", "Attestor": "投资机构", "Elliptic": "链上分析公司",
    "Chainalysis": "链上分析公司", "CertiK": "安全审计公司", "Anthropic": "AI 公司", "OpenAI": "AI 公司",
    "Cetus": "DeFi 协议", "Drift": "DeFi 协议", "Tornado Cash": "混币器", "Sinbad": "混币器", "Blender": "混币器",
    "Stack BTC": "购币应用", "Heco": "跨链桥", "Harmony": "公链", "Curve": "DeFi 协议", "Fireblocks": "托管技术公司",
    "Infinex": "DeFi 前端", "Swan Bitcoin": "[主流币1] 服务公司", "BitRiver": "矿企", "Mosaic Exchange": "交易平台",
    "Stablegains": "收益平台", "Temasek": "新加坡主权投资公司", "Pantera": "加密风投", "Liquid": "交易所", "Gate": "交易所", "CySEC": "塞浦路斯证券监管机构", "LedgerX": "衍生品交易平台", "OPNX": "交易平台", "Bithumb": "韩国交易所", "Capriole": "投资机构", "ShapeShift": "加密公司", "SkyBridge": "投资机构", "NYT": "大报", "Bitclout": "社交代币项目", "Ideanomics": "上市公司", "FAMEEX": "交易所", "CryptoQuant": "链上分析公司", "Eeon": "个人投资者", "Lejilex": "加密公司", "MEXC": "交易所", "Bitrue": "交易所",
}
PEOPLE_ROLE = {
    "Changpeng Zhao": "头部交易所创始人", "Sam Bankman-Fried": "交易所创始人", "Caroline Ellison": "交易公司前 CEO",
    "Do Kwon": "公链创始人", "Alex Mashinsky": "借贷平台创始人", "Justin Sun": "公链创始人、交易所实际控制人",
    "Ben Zhou": "交易所 CEO", "Brian Armstrong": "交易所 CEO", "Gary Gensler": "美国 SEC 主席", "Michael Saylor": "大量持有 [主流币1] 的上市公司董事长",
    "Vitalik Buterin": "第二大公链联合创始人", "Elon Musk": "科技企业家", "Donald Trump": "美国总统或前总统", "ZachXBT": "链上侦探",
    "Richard Teng": "交易所 CEO", "Jesse Powell": "交易所创始人", "Barry Silbert": "加密控股集团创始人", "Su Zhu": "对冲基金创始人",
    "Kyle Davies": "对冲基金创始人", "Paolo Ardoino": "稳定币发行方高管", "Jeremy Allaire": "稳定币发行方 CEO",
    "Arthur Hayes": "衍生品交易所创始人", "Adam Back": "[主流币1] 早期开发者", "Peter Schiff": "[主流币1] 批评者", "Nic Carter": "加密投资人",
    "Cathie Wood": "资管公司 CEO", "Christine Lagarde": "欧洲央行行长", "Fabio Panetta": "欧洲央行官员", "Janet Yellen": "美国财政部长",
    "Powell": "美联储主席", "Lazarus": "朝鲜黑客组织",
    # 泄漏筛查里漏网的真名（NEWS-step0-coding.md 第 17 节）
    "Ryan Salame": "交易所前高管", "Damian Williams": "美国联邦检察官", "Jesse Pollak": "交易所旗下公链负责人",
    "Nishad Singh": "交易所前高管", "Gary Wang": "交易所联合创始人", "Michelle Bond": "政治候选人", "Tigran Gambaryan": "交易所合规高管",
    "Kanav Kariya": "交易公司高管", "Paul Grewal": "交易所首席法务官", "John Reed Stark": "前 SEC 官员", "Andrew Cuomo": "前美国州长",
    "Winklevoss": "交易所创始人", "Kris Marszalek": "交易所 CEO", "Daniel Shin": "公链联合创始人", "Heather Morgan": "黑客案被告",
    "Ilya Lichtenstein": "黑客案被告", "Razzlekhan": "黑客案被告", "Satoshi Nakamoto": "[主流币1] 的匿名创始人", "Satoshi": "[主流币1] 的匿名创始人", "Anthony Scaramucci": "投资机构创始人", "Scaramucci": "投资机构创始人", "Nader Al-Naji": "项目创始人", "Andreessen": "风投创始人", "Armstrong": "交易所 CEO", "Sun": "公链创始人、交易所实际控制人", "Howard Lutnick": "美国商务部长", "Lutnick": "美国商务部长", "Warren": "美国参议员", "Chen Zhi": "企业集团董事长", "Edward Snowden": "知名人物", "Nayib Bukele": "萨尔瓦多总统",
    "Bukele": "萨尔瓦多总统", "Hester Peirce": "美国 SEC 委员", "Paul Atkins": "美国 SEC 主席", "Rostin Behnam": "美国 CFTC 主席",
    "Elizabeth Warren": "美国参议员", "Cynthia Lummis": "美国参议员", "Nigel Farage": "英国政党领袖", "Farage": "英国政党领袖",
    "Mike Novogratz": "加密投资人", "Dan Friedberg": "交易所前合规负责人", "Tom Brady": "体育明星", "Shaquille O'Neal": "体育明星",
    "Shaq": "体育明星", "Ki Young Ju": "链上分析公司 CEO", "Chun Wang": "矿池创始人", "Rushi Manche": "项目联合创始人",
    "Tyler Winklevoss": "交易所创始人", "Cameron Winklevoss": "交易所创始人", "Yi He": "头部交易所联合创始人", "Mark Cuban": "知名投资人", "Samson Mow": "加密公司 CEO",
}
PERSON_ALIAS = {"Armstrong": "Brian Armstrong", "Sun": "Justin Sun", "Lutnick": "Howard Lutnick", "Warren": "Elizabeth Warren", "Razzlekhan": "Heather Morgan", "Satoshi": "Satoshi Nakamoto", "Scaramucci": "Anthony Scaramucci", "Bukele": "Nayib Bukele", "Farage": "Nigel Farage", "Shaq": "Shaquille O'Neal", "Cuomo": "Andrew Cuomo",
                "Tyler Winklevoss": "Winklevoss", "Cameron Winklevoss": "Winklevoss"}
SUFFIX = r"(?:Network|Digital|Labs|Exchange|Global|Capital|Trust|Bank|Financial|Holdings|Group|Inc\.?|Ltd\.?|Markets|Investments|Research)"
PRICE_CTX = re.compile(r"(?i)price|level|above|below|hits?|reclaim|drops? to|falls? to|surges? to|support|resistance")


class Anon(J.Anon):
    """v0 的代号规则 + 补充名单、后缀合并、日期和价位；记录每个代号的角色。"""

    def __init__(self, syms, names, tiers):
        super().__init__(syms, names)
        self.tiers, self.roles = tiers, {}

    def label(self, key, kind):
        lab = super().label(key, kind)
        if lab not in self.roles:
            if kind == "人物":
                self.roles[lab] = PEOPLE_ROLE.get(key, "相关人物")
            elif kind == "代币":
                self.roles[lab] = self.tiers.get(key, "小币或没有在大交易所上市的代币")
            else:
                self.roles[lab] = INST_ROLE.get(key, EXTRA_ORGS.get(key, "其他机构"))
        return lab

    def __call__(self, t: str) -> str:
        t = re.sub(r"Heather\s+[\"'‘“]?Razzlekhan[\"'’”]?\s+Morgan", "Heather Morgan", t)
        # 全名先于简称（Justin Sun 先于 Sun）；代号键和 v0 的简称归并一致
        for name in sorted(set(PEOPLE_ROLE) | set(J.PEOPLE) | {"Cuomo"}, key=len, reverse=True):
            t = re.sub(rf"(?<![\w\[])({re.escape(name)})(?:['’]s)?(?![\w\]])",
                       lambda m, k=J.ALIAS.get(name, PERSON_ALIAS.get(name, name)): self.label(k, "人物"), t)
        for name in sorted(EXTRA_ORGS, key=len, reverse=True):
            t = re.sub(rf"(?<![\w\[])({re.escape(name)})(?![\w\]])", lambda m, k=name: self.label(k, "机构"), t)
        t = super().__call__(t)
        t = re.sub(rf"(\[机构[A-Z0-9]+\])\s+{SUFFIX}(?!\w)", r"\1", t)
        t = LS.scrub(t)
        if "[主流币" in t:   # 只抹主流币的价位，金额（罚款、被盗额）照实保留
            t = re.sub(r"\$\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\s*(?:million|billion|trillion|[MB]\b|bn))", "[价位]", t)
            t = re.sub(r"(?<![\w$.])\$?\d{1,3}(?:\.\d+)?[Kk](?!\w)", "[价位]", t)
        return t


def token_tiers(t0) -> dict[str, str]:
    """首条消息前 30 天 OKX 现货 USDT 成交额排名（当时可知），分三档。"""
    lo = t0 - timedelta(days=30)
    v = (lake.scan("okx_spot_1h").filter((pl.col("ts") >= lo) & (pl.col("ts") < t0) & pl.col("inst_id").str.ends_with("-USDT"))
         .group_by("inst_id").agg(pl.col("vol_quote").sum()).sort("vol_quote", descending=True).collect())
    out = {}
    for i, s in enumerate(v["inst_id"].to_list(), 1):
        out[s.removesuffix("-USDT")] = ("成交额前 10 的代币" if i <= 10 else "成交额前 50 的代币" if i <= 50 else "小币")
    return out


def build():
    import r12_news_events as N
    syms, names, _, _ = N.token_dict()
    key = json.loads((LS.ROOT / "key.json").read_text())
    grades = {str(g["id"]): g["grade"] for g in json.loads((LS.ROOT / "grades_in.json").read_text())}
    u = pl.read_parquet(LS.INP / "updates.parquet")
    LINES.mkdir(parents=True, exist_ok=True)
    summary = []
    for lid, k in sorted(key.items()):
        if grades.get(lid) == "认出":
            continue
        news = (u.filter(pl.col("thread") == k["thread"]).sort("known_at")
                .unique("title", keep="first", maintain_order=True).to_dicts())
        t0 = news[0]["known_at"]
        anon = Anon(syms, names, token_tiers(t0))
        steps, seen = {}, set()
        for n in news:
            b, end = J.bucket(n["known_at"] - t0)
            st = steps.setdefault(b, {"end_h": end.total_seconds() / 3600, "items": [], "legend": []})
            title = anon(n["title"])
            st["items"].append({"h": round((n["known_at"] - t0).total_seconds() / 3600, 1),
                                "src": LS.source_kind(n["source"]), "title": title, "raw": n["title"]})
            for lab in re.findall(r"\[(?:机构|代币|人物)[A-Z0-9]+\]", title):
                if lab not in seen:
                    seen.add(lab)
                    st["legend"].append(f"{lab}：{anon.roles.get(lab, '')}")
        ordered = [steps[b] | {"step": i} for i, b in enumerate(sorted(steps), 1)]
        d = LINES / f"L{lid}"
        d.mkdir(exist_ok=True)
        (d / "steps.dat").write_text(J._obf({"line": lid, "t0": str(t0), "steps": ordered,
                                             "end_h": ordered[-1]["items"][-1]["h"] + THREAD_END_H}))
        (d / "mapping.json").write_text(json.dumps({"map": anon.map, "roles": anon.roles}, ensure_ascii=False, indent=1))
        summary.append({"line": lid, "grade": grades.get(lid), "fgroup": k["fgroup"], "news": len(news), "steps": len(ordered)})
    (ROOT / "lines.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    # 匿名化残留：剩下的首字母大写词，供人工检查
    resid = {}
    for d in sorted(LINES.glob("L*")):
        for st in J._deobf((d / "steps.dat").read_text())["steps"]:
            for it in st["items"]:
                for w in re.findall(r"(?<![\w\[])[A-Z][a-zA-Z0-9.&'-]+(?:\s+[A-Z][a-zA-Z0-9.&'-]+)+", it["title"]):
                    resid[w] = resid.get(w, 0) + 1
    (ROOT / "residual.txt").write_text("\n".join(f"{n}\t{w}" for w, n in sorted(resid.items(), key=lambda x: -x[1])))
    print(f"{len(summary)} 条线，共 {sum(s['steps'] for s in summary)} 步；残留专名候选 {len(resid)} 个 → residual.txt")
    trials.record("r15_flow", variant="build_dev_v1", sample="in_sample",
                  params={"prompt_sha256": hashlib.sha256(PROMPT.read_bytes()).hexdigest(),
                          "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          "input": "r14_leak_screen 快照（r12 修订 5d）", "lines": "泄漏筛查中部分认出、未认出的线"},
                  metrics={"lines": len(summary), "steps": sum(s["steps"] for s in summary)},
                  note="流程 v1 开发样本：只查流程，不看收益")


def _paths(lid, rep):
    d = LINES / f"L{lid}"
    r = d / f"rep{int(rep)}"
    r.mkdir(exist_ok=True)
    return d, r


def _state(lid, rep):
    d, r = _paths(lid, rep)
    data = J._deobf((d / "steps.dat").read_text())
    emitted = json.loads((r / "emitted.json").read_text()) if (r / "emitted.json").exists() else []
    answers = [json.loads(x) for x in (r / "answers.jsonl").read_text().splitlines()] if (r / "answers.jsonl").exists() else []
    return r, data, emitted, answers


def next_step(lid, rep):
    r, data, emitted, answers = _state(lid, rep)
    if len(emitted) > len(answers):
        print(f"第 {len(emitted)} 步还没有回答，先用 answer 提交。")
        return
    real_done = sum(1 for e in emitted if e["kind"] == "news")
    last_end = emitted[-1]["end_h"] if emitted else 0
    executing = bool(answers) and answers[-1]["path"] == "直接执行"
    nxt = data["steps"][real_done] if real_done < len(data["steps"]) else None
    if executing and (nxt is None or nxt["items"][0]["h"] > last_end + SILENT_H) and last_end + SILENT_H <= data["end_h"]:
        e = {"kind": "silent", "end_h": last_end + SILENT_H}
    elif nxt is not None:
        e = {"kind": "news", "end_h": nxt["end_h"], "idx": real_done}
    else:
        print("这条事件线已经结束（最后一条消息后 14 天没有新消息）。作答完成。")
        return
    emitted.append(e)
    (r / "emitted.json").write_text(json.dumps(emitted))
    n = len(emitted)
    print(f"第 {n} 步　本步截至：距首条消息 +{e['end_h']:g} 小时")
    if e["kind"] == "silent":
        print("过去 24 小时这条事件线没有新消息。")
    else:
        st = data["steps"][e["idx"]]
        if st["legend"]:
            print("新出现的代号：")
            for x in st["legend"]:
                print(f"  {x}")
        print("新标题：")
        for it in st["items"]:
            print(f"  +{it['h']:g} 小时　[{it['src']}]　{it['title']}")
    print(f"请输出第 {n} 步的 JSON。")


ENUMS = {"nature": {"突发", "发酵", "不确定"},
         "scope": {"单个项目或代币", "单个交易所或平台", "稳定币", "多家机构或整个行业", "链或密码学基础", "监管或政府行动"},
         "stage": {"传闻", "证实", "升级", "补救", "平息"}, "horizon": {"数小时", "数天", "数周", "已结束"},
         "target": {"主流币1", "主流币2", "两者", "其他", "无"}, "path": {"直接执行", "监控", "解除"}}


def answer(lid, rep, js):
    r, data, emitted, answers = _state(lid, rep)
    errs = []
    try:
        a = json.loads(js)
    except json.JSONDecodeError as e:
        a, errs = {}, [f"不是合法 JSON：{e}"]
    want = len(answers) + 1
    if len(emitted) != want:
        errs.append("请先用 next 拿到下一步")
    if a.get("step") != want:
        errs.append(f"step 应为 {want}")
    for k, vs in ENUMS.items():
        if a.get(k) not in vs:
            errs.append(f"{k} 必须是 {sorted(vs)} 之一")
    if a.get("severity") not in (0, 1, 2, 3):
        errs.append("severity 必须是 0～3 的整数")
    if not (isinstance(a.get("p_escalate"), int) and 0 <= a["p_escalate"] <= 100):
        errs.append("p_escalate 必须是 0～100 的整数")
    if not isinstance(a.get("relevant_new"), int):
        errs.append("relevant_new 必须是整数")
    if not isinstance(a.get("reason"), str):
        errs.append("reason 必须是字符串")
    if errs:
        with (r / "rejects.jsonl").open("a") as fh:
            fh.write(json.dumps({"step": want, "errs": errs}, ensure_ascii=False) + "\n")
        print("没有记录：" + "；".join(errs))
        return
    with (r / "answers.jsonl").open("a") as fh:
        fh.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(f"已记录第 {want} 步。用 next 拿下一步。")


def check(ver="v2"):
    base = {"v1": 0, "v2": 10, "local": 20}[ver]   # local：r16_local_llm 的外部模型（DeepSeek / Ollama）作答，提示词同 v2
    rows = []
    for d in sorted(LINES.glob("L*")):
        data = J._deobf((d / "steps.dat").read_text())
        for r in sorted(d.glob("rep*")):
            if not (base < int(r.name[3:]) <= base + 9):
                continue
            _, _, emitted, ans = _state(d.name[1:], r.name[3:])
            rej = len((r / "rejects.jsonl").read_text().splitlines()) if (r / "rejects.jsonl").exists() else 0
            done = sum(e["kind"] == "news" for e in emitted) == len(data["steps"]) and len(ans) == len(emitted)
            paths = [a["path"] for a in ans]
            first_exec = next((e["end_h"] for e, a in zip(emitted, ans) if a["path"] == "直接执行"), None)
            rows.append({"line": d.name[1:], "rep": int(r.name[3:]), "steps": len(data["steps"]), "answered": len(ans),
                         "silent": sum(e["kind"] == "silent" for e in emitted), "done": done, "rejects": rej,
                         "first_exec_h": first_exec, "n_exec": paths.count("直接执行"), "n_monitor": paths.count("监控"),
                         "n_release": paths.count("解除"), "paths": "".join({"直接执行": "E", "监控": "M", "解除": "R"}[p] for p in paths),
                         "targets": ",".join(sorted({a["target"] for a in ans}))})
    df = pl.DataFrame(rows)
    df.write_csv(ROOT / f"check_{ver}.csv")
    with pl.Config(tbl_rows=200, fmt_str_lengths=80):
        print(df.drop("targets"))
    # 两次独立作答的一致性：逐步比较路径
    agree = []
    for lid in df.filter(pl.col("rep") == base + 2)["line"].to_list():
        a = df.filter((pl.col("line") == lid) & (pl.col("rep") == base + 1))["paths"].to_list()
        b = df.filter((pl.col("line") == lid) & (pl.col("rep") == base + 2))["paths"].to_list()
        if a and b:
            x, y = a[0], b[0]
            n = min(len(x), len(y))
            agree.append({"line": lid, "same_steps": sum(x[i] == y[i] for i in range(n)), "n": n,
                          "both_exec": ("E" in x) == ("E" in y)})
    if agree:
        print(pl.DataFrame(agree))
    prompt = PROMPT.with_name("r15_prompt.md") if ver == "v1" else PROMPT
    judge = {"judge": "Claude 子代理（无前文）", "model": "claude-opus-5-5"}
    if ver == "local":
        metas = {(r / "meta.json").read_text() for r in LINES.glob(f"L*/rep2[1-9]") if (r / "meta.json").exists()}
        fps = set()
        for r in LINES.glob("L*/rep2[1-9]"):
            if (r / "raw.jsonl").exists():
                fps |= {(x.get("api_model"), x.get("fingerprint")) for x in map(json.loads, (r / "raw.jsonl").read_text().splitlines())}
        judge = {"judge": "外部模型（r16_local_llm）", "meta": sorted(metas), "api_versions": sorted(map(str, fps))}
    (ROOT / f"agree_{ver}.json").write_text(json.dumps(agree, ensure_ascii=False, indent=1))
    trials.record("r15_flow", variant=f"check_dev_{ver}", sample="in_sample",
                  params={"prompt_sha256": hashlib.sha256(prompt.read_bytes()).hexdigest(),
                          "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          **judge},
                  metrics={"runs": len(rows), "done": int(df["done"].sum()), "rejects": int(df["rejects"].sum()),
                           "agree": agree},
                  note="流程检查：格式、路径、一致性；不看收益")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"build": build, "next": next_step, "answer": answer, "check": check}[cmd](*args)
