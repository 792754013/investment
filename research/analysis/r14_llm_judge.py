"""NEWS 方向：用 LLM 判断新闻事件（docs/research/NEWS-plan.md 第 12 节）。测试版：判断者是没有前文的 Claude 子代理。

  uv run python research/analysis/r14_llm_judge.py build          # 从快照建匿名化的分步数据
  uv run python research/analysis/r14_llm_judge.py next 3         # 放出案例 3 的下一步（上一步答完才放）
  uv run python research/analysis/r14_llm_judge.py answer 3 '{...}'
  uv run python research/analysis/r14_llm_judge.py guess 3 '...'  # 全部答完后：你觉得这是哪件真实事件
  uv run python research/analysis/r14_llm_judge.py leak           # 泄漏测试材料：每个案例前 3 步
  uv run python research/analysis/r14_llm_judge.py report         # 汇总、和规则草案 v1 对比

输入是 data/research/r14_llm_judge/input/ 下的快照（r12 事件库修订 4、r13 重选的 14 个案例），不随别的会话重跑而变。
未放出的步骤压缩存放，判断者只能通过 next 拿到；匿名对照表单独存放，判断者不读。
"""

import base64
import hashlib
import json
import re
import sys
import zlib
from datetime import timedelta

import polars as pl

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import r12_rules as R  # noqa: E402

from lab import trials  # noqa: E402
from lab.paths import data_root  # noqa: E402

ROOT = data_root() / "research" / "r14_llm_judge"
INP, CASES = ROOT / "input", ROOT / "cases"
PROMPT = __import__("pathlib").Path(__file__).with_name("r14_prompt.md")

# 分步：首条后 24 小时内每 1 小时一步，第 1～7 天每 6 小时一步，之后每天一步；没有新消息的时段跳过
def bucket(dt: timedelta) -> tuple[int, timedelta]:
    h = dt.total_seconds() / 3600
    if h < 24:
        return int(h), timedelta(hours=int(h) + 1)
    if h < 24 * 7:
        k = int((h - 24) // 6)
        return 24 + k, timedelta(hours=24 + 6 * (k + 1))
    k = int((h - 24 * 7) // 24)
    return 48 + k, timedelta(hours=24 * 7 + 24 * (k + 1))


SOURCE = {"cointelegraph": "加密媒体", "decrypt": "加密媒体", "bitcoinist": "加密媒体", "newsbtc": "加密媒体",
          "utoday": "加密媒体", "defillama_hack": "被盗记录库（只到日期）", "binance_delist": "交易所公告"}

# 人名和其他容易认出事件的专名（加上系统性机构、主流币、代币词典）
PEOPLE = ["Changpeng Zhao", "CZ", "Sam Bankman-Fried", "Bankman-Fried", "SBF", "Caroline Ellison", "Do Kwon", "Kwon",
          "Alex Mashinsky", "Mashinsky", "Justin Sun", "Ben Zhou", "Brian Armstrong", "Gary Gensler", "Gensler",
          "Michael Saylor", "Saylor", "Vitalik Buterin", "Buterin", "Vitalik", "Elon Musk", "Musk", "Donald Trump", "Trump",
          "ZachXBT", "Richard Teng", "Jesse Powell", "Barry Silbert", "Su Zhu", "Kyle Davies", "Paolo Ardoino",
          "Jeremy Allaire", "Arthur Hayes", "Adam Back", "Peter Schiff", "Nic Carter", "Cathie Wood", "Lagarde",
          "Christine Lagarde", "Fabio Panetta", "Panetta", "Yellen", "Janet Yellen", "Powell", "Lazarus"]
ORGS = ["Alameda Research", "Alameda", "FTT", "LUNA", "UST", "TerraUSD", "Terraform Labs", "Terraform", "Three Arrows Capital",
        "Three Arrows", "3AC", "Digital Currency Group", "DCG", "Silicon Valley Bank", "SVB", "Binance.US", "BNB", "BUSD",
        "Paxos", "Ripple", "XRP", "Solana", "SOL", "Tron", "TRX", "Polygon", "Ronin", "Axie Infinity", "Safe", "Wintermute",
        "Jump", "Galaxy Digital", "Galaxy", "BlackRock", "Google", "IBM", "Microsoft", "Willow", "Bitwise", "Strategy",
        "MicroStrategy", "Robinhood", "CEL", "Ethena", "Tribe Capital", "BTQ", "Gemini", "Kraken", "OKX", "Bitfinex", "BitMEX", "KuCoin", "Crypto.com", "Huobi", "HTX"]


# 简称归到全名：同一个人只用一个代号
ALIAS = {"CZ": "Changpeng Zhao", "Bankman-Fried": "Sam Bankman-Fried", "SBF": "Sam Bankman-Fried", "Kwon": "Do Kwon",
         "Mashinsky": "Alex Mashinsky", "Gensler": "Gary Gensler", "Saylor": "Michael Saylor", "Buterin": "Vitalik Buterin",
         "Vitalik": "Vitalik Buterin", "Musk": "Elon Musk", "Trump": "Donald Trump", "Lagarde": "Christine Lagarde",
         "Panetta": "Fabio Panetta", "Yellen": "Janet Yellen", "alameda": "alameda research", "terraform": "terraform labs",
         "three arrows": "three arrows capital", "3ac": "three arrows capital", "dcg": "digital currency group",
         "svb": "silicon valley bank", "galaxy": "galaxy digital", "microstrategy": "strategy", "htx": "huobi",
         "sol": "solana", "trx": "tron", "xrp": "ripple", "terrausd": "ust"}


def _obf(obj) -> str:
    return base64.b64encode(zlib.compress(json.dumps(obj, ensure_ascii=False).encode())).decode()


def _deobf(s: str):
    return json.loads(zlib.decompress(base64.b64decode(s)))


class Anon:
    """同一案例内同一对象始终用同一个代号。"""

    def __init__(self, syms, names):
        self.syms, self.names, self.map = syms, names, {}
        self.n = {"机构": 0, "代币": 0, "人物": 0}

    def label(self, key, kind):
        if key not in self.map:
            self.map[key] = f"[{kind}{chr(ord('A') + self.n[kind])}]" if self.n[kind] < 26 else f"[{kind}{self.n[kind]}]"
            self.n[kind] += 1
        return self.map[key]

    def __call__(self, t: str) -> str:
        t = re.sub(r"\s*\|\s*Bitcoinist\.com\s*$", "", t)
        t = re.sub(r"(?<!\d)(?:19|20)\d\d(?!\d)", "[年份]", t)
        for name in sorted(PEOPLE, key=len, reverse=True):
            t = re.sub(rf"(?<![\w\[])({re.escape(name)})(?:['’]s)?(?![\w\]])",
                       lambda m, k=ALIAS.get(name, name): self.label(k, "人物"), t)
        t = re.sub(r"(?i)(?<![\w\[])(bitcoiners?)(?![\w\]])", "[主流币1]持有者", t)
        t = re.sub(r"(?i)(?<![\w\[])(bitcoin|btc)(?![\w\]])", "[主流币1]", t)
        t = re.sub(r"(?i)(?<![\w\[])(ethereum|ether|eth)(?![\w\]])", "[主流币2]", t)
        for key, rx in R.SYS_INST_RE:
            t = rx.sub(lambda m: m.group(0).replace(m.group(0).strip(" \t,.:;!?()'\"’-"),
                                                     self.label(key, "机构")), t)
        for name in sorted(ORGS, key=len, reverse=True):
            t = re.sub(rf"(?<![\w\[])({re.escape(name)})(?![\w\]])",
                       lambda m, k=ALIAS.get(name.lower(), name.lower()): self.label(k, "机构"), t)
        # 代币：全大写代码在词典里的，或代币名称（1～3 个词）
        def sym_sub(m):
            w = m.group(0)
            return self.label(w, "代币") if (w in self.syms and len(w) >= 3) else w
        t = re.sub(r"(?<![\w\[])[A-Z][A-Z0-9]{2,9}(?![\w\]])", sym_sub, t)
        return _rescan(self, t)


def _rescan(anon, t):
    """替换代币名后位置变了，重新扫一遍剩下的名称。"""
    words = list(re.finditer(r"[A-Za-z][A-Za-z0-9.\-]*", t))
    for n in (3, 2, 1):
        for i in range(len(words) - n + 1):
            span = words[i:i + n]
            s = anon.names.get(" ".join(w.group(0).strip(".-").lower() for w in span))
            if s and span[0].group(0)[0].isupper():   # 代币名只认首字母大写的写法（"token movement" 不是 Movement）
                a, b = span[0].start(), span[-1].end()
                return _rescan(anon, t[:a] + anon.label(s, "代币") + t[b:])
    return t


def build():
    import r12_news_events as N
    syms, names, _, _ = N.token_dict()
    cases = json.loads((INP / "cases.json").read_text())
    u = pl.read_parquet(INP / "updates.parquet")
    CASES.mkdir(parents=True, exist_ok=True)
    summary = []
    for c in cases:
        lo, hi = (pl.Series([c["lo"], c["hi"]]).str.to_datetime(time_zone="UTC").dt.cast_time_unit("us")).to_list()
        news = (u.filter(pl.col("thread").is_in(c["threads"])).unique(["known_at", "title"], keep="first")
                .filter((pl.col("known_at") >= lo) & (pl.col("known_at") <= hi)).sort("known_at").to_dicts())
        if not news:
            continue
        anon, t0 = Anon(syms, names), news[0]["known_at"]
        steps: dict[int, dict] = {}
        for n in news:
            k, end = bucket(n["known_at"] - t0)
            st = steps.setdefault(k, {"end_h": end.total_seconds() / 3600, "end_t": str(t0 + end), "items": []})
            st["items"].append({"h": round((n["known_at"] - t0).total_seconds() / 3600, 1),
                                "src": SOURCE.get(n["source"], "其他"), "title": anon(n["title"]),
                                "raw": n["title"], "t": str(n["known_at"])})
        ordered = [steps[k] | {"step": i} for i, k in enumerate(sorted(steps), 1)]
        d = CASES / f"case{c['case']:02d}"
        d.mkdir(exist_ok=True)
        (d / "steps.dat").write_text(_obf({"case": c["case"], "t0": str(t0), "steps": ordered}))
        (d / "mapping.json").write_text(json.dumps(anon.map, ensure_ascii=False, indent=1))
        for f in ("state.json", "answers.jsonl", "guess.txt"):
            (d / f).unlink(missing_ok=True)
        summary.append((c["case"], c["entity"], len(news), len(ordered)))
    for s in summary:
        print(*s)
    trials.record("r14_llm_judge", variant="build_v0", sample="in_sample",
                  params={"prompt_sha256": hashlib.sha256(PROMPT.read_bytes()).hexdigest(),
                          "script_sha256": hashlib.sha256(__import__("pathlib").Path(__file__).read_bytes()).hexdigest(),
                          "input": "r12 修订 4 + r13 reselect 快照"},
                  metrics={"cases": [{"case": a, "entity": b, "news": n, "steps": k} for a, b, n, k in summary]},
                  note="匿名化分步数据，判断者为无前文的 Claude 子代理")


def _load(case):
    d = CASES / f"case{int(case):02d}"
    data = _deobf((d / "steps.dat").read_text())
    state = json.loads((d / "state.json").read_text()) if (d / "state.json").exists() else {"released": 0}
    answers = [json.loads(x) for x in (d / "answers.jsonl").read_text().splitlines()] if (d / "answers.jsonl").exists() else []
    return d, data, state, answers


def next_step(case):
    d, data, state, answers = _load(case)
    if state["released"] > len(answers):
        print(f"第 {state['released']} 步还没有回答，先用 answer 提交第 {state['released']} 步的 JSON。")
        return
    if state["released"] >= len(data["steps"]):
        print("这条事件线的消息已经全部给完。请用 guess 命令回答：你觉得这是历史上哪件真实事件（不确定就写'认不出'）。")
        return
    st = data["steps"][state["released"]]
    state["released"] += 1
    (d / "state.json").write_text(json.dumps(state))
    print(f"第 {st['step']} 步　本步截至：距首条消息 +{st['end_h']:g} 小时")
    print("新标题：")
    for it in st["items"]:
        print(f"  +{it['h']:g} 小时　[{it['src']}]　{it['title']}")
    print(f"请输出第 {st['step']} 步的 JSON。")


ENUMS = {"nature": {"突发", "发酵", "不确定"},
         "scope": {"单个项目或代币", "单个交易所或平台", "稳定币", "多家机构或整个行业", "链或密码学基础", "监管或政府行动"},
         "stage": {"传闻", "证实", "升级", "补救", "平息"}, "state": {"观察", "威胁成型", "解除"},
         "horizon": {"数小时", "数天", "数周"}}


def answer(case, js):
    d, data, state, answers = _load(case)
    a = json.loads(js)
    want = len(answers) + 1
    errs = []
    if state["released"] != want:
        errs.append(f"现在该回答的是第 {state['released']} 步" if state["released"] >= want else "请先用 next 拿到下一步")
    if a.get("step") != want:
        errs.append(f"step 应为 {want}")
    for k, vs in ENUMS.items():
        if a.get(k) not in vs:
            errs.append(f"{k} 必须是 {sorted(vs)} 之一")
    if a.get("severity") not in (0, 1, 2, 3):
        errs.append("severity 必须是 0～3 的整数")
    if not isinstance(a.get("relevant_new"), int):
        errs.append("relevant_new 必须是整数")
    if not isinstance(a.get("reason"), str):
        errs.append("reason 必须是字符串")
    if errs:
        print("没有记录：" + "；".join(errs))
        return
    with (d / "answers.jsonl").open("a") as fh:
        fh.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(f"已记录第 {want} 步。用 next 拿下一步。")


def guess(case, text):
    d, data, state, answers = _load(case)
    if len(answers) < len(data["steps"]):
        print("还没答完全部步骤。")
        return
    (d / "guess.txt").write_text(text)
    print("已记录。这个案例结束了。")


def leak():
    out = []
    for d in sorted(CASES.glob("case*")):
        data = _deobf((d / "steps.dat").read_text())
        out.append(f"## 事件线 {data['case']}")
        for st in data["steps"][:3]:
            for it in st["items"]:
                out.append(f"  +{it['h']:g} 小时　[{it['src']}]　{it['title']}")
    p = ROOT / "leak_test.md"
    p.write_text("\n".join(out) + "\n")
    print(p)


if __name__ == "__main__" and sys.argv[1] != "report":
    cmd, *args = sys.argv[1:]
    {"build": build, "next": next_step, "answer": answer, "guess": guess, "leak": leak}[cmd](*args)


def report():
    from datetime import datetime
    cases = {c["case"]: c for c in json.loads((INP / "cases.json").read_text())}
    rows, md = [], ["| # | 案例 | 步数 | LLM 首次成型（距首条） | 规则成型（距首条） | LLM 解除 | 性质 | 最高严重度 | 认出来了吗 |", "|---|---|---|---|---|---|---|---|---|"]
    for d in sorted(CASES.glob("case*")):
        _, data, _, ans = _load(d.name[4:])
        c, t0 = cases[data["case"]], datetime.fromisoformat(data["t0"])
        st = {a["step"]: (a, data["steps"][a["step"] - 1]) for a in ans}
        first = next(((a, s) for a, s in st.values() if a["state"] == "威胁成型"), None)
        resolved = next(((a, s) for a, s in st.values() if a["state"] == "解除"
                         and (first is None or a["step"] > first[0]["step"])), None)
        rf = c["rule"]["BTC"]["formed_at"]
        rule_h = (datetime.fromisoformat(rf) - t0).total_seconds() / 3600 if rf and rf != "None" else None
        natures = [a["nature"] for a in ans]
        guess = (d / "guess.txt").read_text() if (d / "guess.txt").exists() else ""
        row = {"case": data["case"], "entity": c["entity"], "steps": len(data["steps"]), "answered": len(ans),
               "llm_formed_h": first[1]["end_h"] if first else None, "llm_formed_t": first[1]["end_t"] if first else None,
               "rule_formed_h": rule_h, "llm_resolved_h": resolved[1]["end_h"] if resolved else None,
               "nature_first_formed": first[0]["nature"] if first else None,
               "nature_mode": max(set(natures), key=natures.count) if natures else None,
               "max_severity": max((a["severity"] for a in ans), default=None), "guess": guess}
        rows.append(row)
        f = lambda h: "—" if h is None else f"+{h:g} 小时"
        md.append(f"| {row['case']} | {c['entity']} {c['lo'][:7]} | {len(data['steps'])} | {f(row['llm_formed_h'])} | "
                  f"{f(row['rule_formed_h'])} | {f(row['llm_resolved_h'])} | {row['nature_first_formed'] or row['nature_mode']} | "
                  f"{row['max_severity']} | {guess[:40].replace('|', '/')} |")
    (ROOT / "report.md").write_text("\n".join(md) + "\n")
    (ROOT / "report.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    trials.record("r14_llm_judge", variant="judge_v0_subagents", sample="in_sample",
                  params={"prompt_sha256": hashlib.sha256(PROMPT.read_bytes()).hexdigest(), "judge": "Claude 子代理（无前文）",
                          "model": "claude-opus-5-5"},
                  metrics={"cases": [{k: v for k, v in r.items() if k != "guess"} for r in rows]},
                  note="14 个案例逐步判断；泄漏测试显示多数案例能被认出，结果只作流程参考")
    print("\n".join(md))


if __name__ == "__main__" and sys.argv[1] == "report":
    report()
