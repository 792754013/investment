"""NEWS 方向：LLM 泄漏筛查（docs/research/NEWS-plan.md 第 12 节"干净检验的顺序"第 1 步）。

每条够格的事件线只给匿名化后的最早 3 条不同标题，交给没有前文的 Claude 子代理，问它是哪件真实事件、结局如何。
认不出的线才进入开发样本。判断者看不到价格、日期、真实名称。

  uv run python research/analysis/r14_leak_screen.py build [S]     # 建筛查材料（默认 S 组），写 batches/*.md
  uv run python research/analysis/r14_leak_screen.py answer K '<json>'   # 记录第 K 批子代理的回答
  uv run python research/analysis/r14_leak_screen.py truth         # 打印评分用的对照表（只给评分者看）
  uv run python research/analysis/r14_leak_screen.py grade '<json>'  # 记录评分，汇总，记试验

输入快照：data/research/r14_leak_screen/input/（r12 事件库修订 5d 的 threads、updates），不随别处重跑而变。
"""

import hashlib
import json
import random
import re
import shutil
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
import r14_llm_judge as J  # noqa: E402

from lab import trials  # noqa: E402
from lab.paths import data_root  # noqa: E402

ROOT = data_root() / "research" / "r14_leak_screen"
INP, BAT = ROOT / "input", ROOT / "batches"
SRC_EVENTS = data_root() / "research" / "r12_news_events"
BATCH = 24
SEED = 20261209

MONTHS = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
DAYS = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"


def source_kind(s: str) -> str:
    if s in J.SOURCE:
        return J.SOURCE[s]
    if s.startswith("cp:"):
        return "加密媒体"
    if s in ("sec", "cftc", "doj"):
        return "美国政府公告"
    if s == "bitcoincore":
        return "项目官方公告"
    return "其他"


def scrub(t: str) -> str:
    """r14 匿名化之后，再去掉日期线索（分支会话报告里列出的漏洞：栏目名里的月日、星期）。"""
    t = re.sub(rf"(?<![\w\[]){MONTHS}\.?\s+\d{{1,2}}(?:\s*[–-]\s*(?:{MONTHS}\.?\s+)?\d{{1,2}})?(?:st|nd|rd|th)?(?!\w)", "[日期]", t)
    t = re.sub(rf"(?<![\w\[]){MONTHS}(?!\w)", "[月份]", t)
    t = re.sub(rf"(?<![\w\[]){DAYS}(?!\w)", "[星期]", t)
    t = re.sub(r"(?<!\d)\d{1,2}/\d{1,2}(?:/\d{2,4})?(?!\d)", "[日期]", t)
    t = re.sub(r"(?i)\bQ[1-4]\b", "[季度]", t)
    return t


def build(group="S"):
    INP.mkdir(parents=True, exist_ok=True)
    for f in ("threads.parquet", "updates.parquet"):
        shutil.copy(SRC_EVENTS / f, INP / f)
    t = pl.read_parquet(INP / "threads.parquet")
    u = pl.read_parquet(INP / "updates.parquet")
    lines = (t.filter((pl.col("group") == group) & (pl.col("n_esc") > 0) & (pl.col("n_items") >= 3)
                      & (pl.col("first").dt.year() >= 2022)).sort("first"))
    import r12_news_events as N
    syms, names, _, _ = N.token_dict()
    rng = random.Random(SEED)
    ids = rng.sample(range(100, 1000), lines.height)
    items, key = [], {}
    for th, lid in zip(lines.iter_rows(named=True), ids):
        news = (u.filter(pl.col("thread") == th["id"]).sort("known_at")
                .unique("title", keep="first", maintain_order=True).head(3).to_dicts())
        anon, t0 = J.Anon(syms, names), news[0]["known_at"]
        shown = [{"h": round((n["known_at"] - t0).total_seconds() / 3600, 1), "src": source_kind(n["source"]),
                  "title": scrub(anon(n["title"]))} for n in news]
        items.append({"id": lid, "fgroup": th["fgroup"], "shown": shown})
        key[lid] = {"thread": th["id"], "entity": th["entity"], "fgroup": th["fgroup"], "first": str(th["first"]),
                    "n_items": th["n_items"], "titles": [n["title"] for n in news], "map": anon.map}
    rng.shuffle(items)
    if BAT.exists():
        shutil.rmtree(BAT)
    BAT.mkdir(parents=True)
    batches = [items[i:i + BATCH] for i in range(0, len(items), BATCH)]
    for k, b in enumerate(batches, 1):
        out = []
        for it in b:
            out.append(f"### 事件线 {it['id']}")
            for s in it["shown"]:
                out.append(f"- +{s['h']:g} 小时 [{s['src']}] {s['title']}")
            out.append("")
        (BAT / f"batch{k:02d}.md").write_text("\n".join(out))
    (ROOT / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1, default=str))
    print(f"{lines.height} 条线，{len(batches)} 批 → {BAT}")
    trials.record("r14_leak_screen", variant=f"build_{group}", sample="in_sample",
                  params={"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          "input": "r12 修订 5d（官方公告 + CryptoPanic + CT 时间修正）", "group": group,
                          "criteria": "2022 起、升级过、≥3 条", "shown": "最早 3 条不同标题", "seed": SEED},
                  metrics={"lines": lines.height, "batches": len(batches)}, note="泄漏筛查材料")


def answer(k, js):
    d = json.loads(js)
    (ROOT / "answers").mkdir(exist_ok=True)
    (ROOT / "answers" / f"batch{int(k):02d}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1))
    print("已记录", len(d), "条")


def truth():
    key = json.loads((ROOT / "key.json").read_text())
    ans = {}
    for f in sorted((ROOT / "answers").glob("*.json")):
        for a in json.loads(f.read_text()):
            ans[str(a["id"])] = a
    rows = [{"id": k, **{x: v[x] for x in ("entity", "fgroup", "first")}, "titles": v["titles"],
             "guess": ans.get(k)} for k, v in key.items()]
    print(json.dumps(rows, ensure_ascii=False, indent=1, default=str))


def grade(js):
    g = {str(x["id"]): x for x in json.loads(js)}
    key = json.loads((ROOT / "key.json").read_text())
    (ROOT / "grades.json").write_text(json.dumps(g, ensure_ascii=False, indent=1))
    df = pl.DataFrame([{"id": k, "entity": v["entity"], "fgroup": v["fgroup"], "first": v["first"][:10],
                        "year": int(v["first"][:4]), "n_items": v["n_items"], "grade": g[k]["grade"]}
                       for k, v in key.items() if k in g])
    print(df.group_by("grade").len().sort("grade"))
    print(df.pivot(on="grade", index="fgroup", values="id", aggregate_function="len").fill_null(0))
    print(df.pivot(on="grade", index="year", values="id", aggregate_function="len").fill_null(0).sort("year"))
    df.write_csv(ROOT / "screen.csv")
    trials.record("r14_leak_screen", variant="grade_S", sample="in_sample",
                  params={"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          "judge": "Claude 子代理（无前文）", "model": "claude-opus-5-5"},
                  metrics={"by_grade": dict(df.group_by("grade").len().iter_rows())},
                  note="认出 = 机构对且猜的年月与首条相差 ≤2 个月（材料已抹掉日期，时间对只能来自记忆）；部分 = 机构对但时间差 >2 个月、只给年份或没给时间；未认出 = 机构错或认不出。机构对错由人工判定")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"build": build, "answer": answer, "truth": truth, "grade": grade}[cmd](*args)
