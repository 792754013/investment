"""NEWS 方向：用外部模型代替 Claude 子代理逐步作答（用户 2026-12-09 决定，省 token）。

两种后端：
  - deepseek（用户 2026-12-09 选定）：DeepSeek API，key 由用户本人写进 .env 的 DEEPSEEK_API_KEY，脚本用 uv run --env-file .env 读取；
  - ollama（备用）：用户 Windows 台式机上的本地模型，只当局域网模型服务器。
事件库、封存段、试验日志都留在 Mac；发出去的只有匿名化后的标题和提示词。
放消息、校验、记录全部复用 r15_flow 的 next / answer，作答格式和提示词与子代理完全相同（r15_prompt_v2.md）。

和子代理的区别（写在这里，报告里照抄）：
  - 每一步都是一次无状态调用：系统提示 + "到此为止的全部标题（按步分组）+ 自己此前每一步的路径 + 上一步的完整 JSON"。
    不保留整段对话，是为了让上下文有上限（8GB 显存放不下长对话）。
  - 温度 0；输出用 JSON schema 约束；格式被 answer 拒绝时把错误回给模型重答，最多 3 次，仍不合格就停这条线并记录。

  uv run --env-file .env python research/analysis/r16_local_llm.py ping --backend deepseek
  uv run --env-file .env python research/analysis/r16_local_llm.py run  --backend deepseek --model deepseek-chat --rep 21 [--lines 131,159]
  uv run python research/analysis/r16_local_llm.py run --backend ollama --url http://<台式机IP>:11434 --model qwen3:8b --rep 21
  uv run python research/analysis/r15_flow.py check local      # 汇总，记试验（作答编号 21～29）
  uv run python research/analysis/r16_local_llm.py compare --rep 21 --vs 11   # 和 Opus 子代理 v2 逐步比较路径

作答编号：21～29 留给外部模型（11～19 是 Opus 子代理 v2）。
DeepSeek 不能锁定模型版本，每次调用返回的 model、system_fingerprint 都存进 raw.jsonl，汇总时核对有没有中途换版本。
"""

import argparse
import contextlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
import r15_flow as F  # noqa: E402

NUM_CTX = 12288
MAX_RETRY = 3

SCHEMA = {
    "type": "object",
    "properties": {
        "step": {"type": "integer"},
        "relevant_new": {"type": "integer"},
        "nature": {"type": "string", "enum": sorted(F.ENUMS["nature"])},
        "scope": {"type": "string", "enum": sorted(F.ENUMS["scope"])},
        "severity": {"type": "integer", "enum": [0, 1, 2, 3]},
        "stage": {"type": "string", "enum": sorted(F.ENUMS["stage"])},
        "horizon": {"type": "string", "enum": sorted(F.ENUMS["horizon"])},
        "p_escalate": {"type": "integer", "minimum": 0, "maximum": 100},
        "target": {"type": "string", "enum": sorted(F.ENUMS["target"])},
        "path": {"type": "string", "enum": sorted(F.ENUMS["path"])},
        "reason": {"type": "string"},
    },
    "required": ["step", "relevant_new", "nature", "scope", "severity", "stage", "horizon", "p_escalate", "target", "path",
                 "reason"],
}


def _call(fn, *a) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*a)
    return buf.getvalue()


def _user_msg(history: list[str], answers: list[dict], cur: str) -> str:
    parts = []
    if history:
        parts.append("## 此前各步（你已经看过、已经作答）\n\n" + "\n\n".join(history))
        parts.append("你此前每一步选的路径：" + " → ".join(f"第{a['step']}步 {a['path']}" for a in answers))
        parts.append("你上一步的完整判断：\n" + json.dumps(answers[-1], ensure_ascii=False))
    parts.append("## 本步（新）\n\n" + cur)
    return "\n\n".join(parts)


DEEPSEEK = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")   # 只为本地测试可改


def _json_text(t: str) -> str:
    m = re.search(r"\{.*\}", t, re.S)   # 去掉 ```json 围栏等多余文字；没有花括号就原样交给 answer 去拒绝
    return m.group(0) if m else t


def chat(cli: httpx.Client, backend: str, url: str, model: str, system: str, user: str, think: bool) -> tuple[str, dict]:
    if backend == "deepseek":
        body = {"model": model, "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if model != "deepseek-reasoner":
            body["response_format"] = {"type": "json_object"}
        r = cli.post(f"{url}/chat/completions", json=body)
        r.raise_for_status()
        j = r.json()
        u = j.get("usage", {})
        return _json_text(j["choices"][0]["message"]["content"]), {
            "prompt_eval_count": u.get("prompt_tokens"), "eval_count": u.get("completion_tokens"),
            "cache_hit": u.get("prompt_cache_hit_tokens"), "api_model": j.get("model"), "fingerprint": j.get("system_fingerprint")}
    r = cli.post(f"{url}/api/chat", json={
        "model": model, "stream": False, "think": think, "format": SCHEMA,
        "options": {"temperature": 0, "seed": 0, "num_ctx": NUM_CTX},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    r.raise_for_status()
    j = r.json()
    return j["message"]["content"], {k: j.get(k) for k in ("prompt_eval_count", "eval_count", "total_duration")}


def model_digest(cli, backend, url, model) -> str:
    if backend == "deepseek":
        ids = [m["id"] for m in cli.get(f"{url}/models").json().get("data", [])]
        if model not in ids:
            raise SystemExit(f"DeepSeek 没有模型 {model}，可用：{ids}")
        return "api（不能锁定版本，见 raw.jsonl 的 api_model / fingerprint）"
    for m in cli.get(f"{url}/api/tags").json().get("models", []):
        if m["name"] == model or m["model"] == model:
            return m["digest"]
    raise SystemExit(f"台式机上没有模型 {model}，先在台式机上 ollama pull {model}")


def run_line(cli, backend, url, model, lid, rep, system, think) -> str:
    _, r = F._paths(lid, rep)
    history: list[str] = []
    _, _, emitted, answers = F._state(lid, rep)
    if emitted:
        return "已有作答记录，跳过（要重跑请换作答编号）"
    raw = (r / "raw.jsonl").open("a")
    while True:
        out = _call(F.next_step, lid, rep)
        if "作答完成" in out:
            return f"完成 {len(answers)} 步"
        cur = out.strip()
        user = _user_msg(history, answers, cur)
        for attempt in range(MAX_RETRY):
            t = time.time()
            content, stat = chat(cli, backend, url, model, system, user, think)
            raw.write(json.dumps({"step": len(answers) + 1, "attempt": attempt, "content": content, "sec": round(time.time() - t, 1),
                                  **stat}, ensure_ascii=False) + "\n")
            raw.flush()
            if backend == "ollama" and stat["prompt_eval_count"] and stat["prompt_eval_count"] >= NUM_CTX - 512:
                return f"第 {len(answers) + 1} 步上下文超过 {NUM_CTX}，停止这条线"
            res = _call(F.answer, lid, rep, content)
            if res.startswith("已记录"):
                break
            user = user + "\n\n上一次的输出没有被接受：" + res.strip() + "\n请按要求重新输出 JSON。"
        else:
            return f"第 {len(answers) + 1} 步格式连续 {MAX_RETRY} 次不合格，停止这条线"
        _, _, _, answers = F._state(lid, rep)
        history.append(re.sub(r"\n请输出第 \d+ 步的 JSON。\s*$", "", cur))


def client(a, timeout) -> httpx.Client:
    if a.backend == "deepseek":
        a.url = DEEPSEEK
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise SystemExit("没有 DEEPSEEK_API_KEY：请本人写进 .env，并用 uv run --env-file .env 运行")
        return httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {key}"})
    return httpx.Client(timeout=timeout)


def cmd_ping(a):
    with client(a, 20) as cli:
        if a.backend == "deepseek":
            r = cli.get(f"{a.url}/models")
            r.raise_for_status()
            print("连上了。可用模型：" + "、".join(m["id"] for m in r.json()["data"]))
            return
        ms = cli.get(f"{a.url}/api/tags").json().get("models", [])
        print("连上了。台式机上的模型：" + ("、".join(m["name"] for m in ms) or "（还没有）"))


def cmd_run(a):
    system = F.PROMPT.read_text()
    lines = a.lines.split(",") if a.lines else [d.name[1:] for d in sorted(F.LINES.glob("L*"))]
    with client(a, 600) as cli:
        digest = model_digest(cli, a.backend, a.url, a.model)
        for lid in lines:
            _, r = F._paths(lid, a.rep)
            (r / "meta.json").write_text(json.dumps({"judge": a.backend, "model": a.model, "digest": digest,
                                                     "think": a.think, "num_ctx": NUM_CTX if a.backend == "ollama" else None, "temperature": 0,
                                                     "prompt": F.PROMPT.name}, ensure_ascii=False))
            t = time.time()
            msg = run_line(cli, a.backend, a.url, a.model, lid, a.rep, system, a.think)
            print(f"L{lid}：{msg}（{time.time() - t:.0f} 秒）", flush=True)


def cmd_compare(a):
    rows = []
    for d in sorted(F.LINES.glob("L*")):
        x, y = d / f"rep{a.rep}" / "answers.jsonl", d / f"rep{a.vs}" / "answers.jsonl"
        if not (x.exists() and y.exists()):
            continue
        pa = [json.loads(s)["path"][0] for s in x.read_text().splitlines()]
        pb = [json.loads(s)["path"][0] for s in y.read_text().splitlines()]
        n = min(len(pa), len(pb))
        rows.append((d.name, "".join(pa), "".join(pb), sum(pa[i] == pb[i] for i in range(n)), n))
    print("路径缩写：直=直接执行 监=监控 解=解除；只比较两边都答到的步数（静默步可能错位）")
    for name, pa, pb, same, n in rows:
        print(f"{name:6} 本地 {pa:30} 对照 {pb:30} 一致 {same}/{n}")
    if rows:
        s, n = sum(r[3] for r in rows), sum(r[4] for r in rows)
        ex = sum(("直" in r[1]) == ("直" in r[2]) for r in rows)
        print(f"合计逐步一致 {s}/{n}（{s / n:.0%}）；'是否出现过直接执行'一致 {ex}/{len(rows)} 条线")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for c in ("ping", "run"):
        s = sub.add_parser(c)
        s.add_argument("--backend", choices=["deepseek", "ollama"], default="deepseek")
        s.add_argument("--url", default=os.environ.get("LOCAL_LLM_URL", "http://localhost:11434"))
    sr = sub.choices["run"]
    sr.add_argument("--model", default="deepseek-chat")
    sr.add_argument("--rep", type=int, default=21)
    sr.add_argument("--lines", default="")
    sr.add_argument("--think", action="store_true")
    sc = sub.add_parser("compare")
    sc.add_argument("--rep", type=int, default=21)
    sc.add_argument("--vs", type=int, default=11)
    a = p.parse_args()
    {"ping": cmd_ping, "run": cmd_run, "compare": cmd_compare}[a.cmd](a)
