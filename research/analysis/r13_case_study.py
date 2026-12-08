"""NEWS 方向案例研究（docs/research/NEWS-step0-coding.md 第 12 节）。

选案只用新闻特征；每个案例画出新闻时间线和每小时的买卖压力，供用户指出"形势成型"的位置。
  uv run python research/analysis/r13_case_study.py
输出 data/research/r13_case_study/cases.html、cases.json。

2026-12-08 补充新闻来源后：案例固定为只用 Cointelegraph 时选出的 14 个（cases_v1_ct_only.json，同一标的、
同一窗口），只把新闻换成五家媒体，便于前后对比；"72 小时内条数"另跑一个按媒体家数计的版本。
2026-12-09 修订 4 之后：`r13_case_study.py reselect` 按同样的选案规则（只用新闻特征）在新事件库上重选。
"""
import sys

import html
import json
from datetime import timedelta

import polars as pl

from lab import lake, trials
from lab.paths import data_root

SRC = data_root() / "research" / "r12_news_events"
OUT = data_root() / "research" / "r13_case_study"
QUOTA = {"foundation": 6, "solvency": 4, "legal": 4, "security": 2}
N_CASES, PRE, POST, MAX_SPAN = 14, timedelta(days=3), timedelta(days=3), timedelta(days=30)
TIER = {0: "传闻", 1: "行业媒体", 2: "主流媒体", 3: "当事方官方", 4: "政府/监管/法院"}
SUBST = {0: "传闻或警告", 1: "有细节", 2: "已发生"}


# ---------------- 选案（只用新闻） ----------------

def select_cases():
    t = pl.read_parquet(SRC / "threads.parquet")
    c = t.filter((pl.col("group") == "S") & (pl.col("n_esc") >= 1) & (pl.col("n_items") >= 3)
                 & (pl.col("first") >= pl.datetime(2022, 1, 1, time_zone="UTC")))
    ranked = {g: c.filter(pl.col("fgroup") == g).sort(["n_items", "first"], descending=[True, False]).to_dicts()
              for g in QUOTA}
    quota = dict(QUOTA)
    while True:
        cases = []
        for g, k in quota.items():
            for th in ranked[g][:k]:
                lo, hi = th["first"] - PRE, th["last"] + POST
                hit = next((cs for cs in cases if cs["entity"] == th["entity"] and lo <= cs["hi"] and cs["lo"] <= hi), None)
                if hit:
                    hit["threads"].append(th["id"])
                    hit["fgroups"].add(g)
                    hit["lo"], hit["hi"] = min(hit["lo"], lo), max(hit["hi"], hi)
                else:
                    cases.append({"entity": th["entity"], "threads": [th["id"]], "fgroups": {g}, "lo": lo, "hi": hi})
        grow = [g for g in ("solvency", "legal", "security") if quota[g] < len(ranked[g])]
        if len(cases) >= N_CASES or not grow:
            break
        g = min(grow, key=lambda x: quota[x] / QUOTA[x])   # 按原比例轮流往下补
        quota[g] += 1
    for cs in cases:
        cs["hi"] = min(cs["hi"], cs["lo"] + PRE + MAX_SPAN)
    return sorted(cases[:N_CASES], key=lambda x: x["lo"]), quota


def fixed_cases():
    """沿用旧的 14 个案例：同一标的、同一类型、与旧窗口重叠的新事件线。"""
    old = json.loads((OUT / "cases_v1_ct_only.json").read_text())
    t = pl.read_parquet(SRC / "threads.parquet").filter(pl.col("group") == "S")
    cases = []
    for c in old:
        lo, hi = (pl.Series([c["lo"], c["hi"]]).str.to_datetime(time_zone="UTC").dt.cast_time_unit("us")).to_list()
        ids = t.filter((pl.col("entity") == c["entity"]) & pl.col("fgroup").is_in(c["fgroups"])
                       & (pl.col("first") <= hi) & (pl.col("last") >= lo))["id"].to_list()
        cases.append({"entity": c["entity"], "threads": ids, "fgroups": set(c["fgroups"]), "lo": lo, "hi": hi})
    return cases, {"fixed_from": "cases_v1_ct_only.json"}


def case_news(cs):
    u = pl.read_parquet(SRC / "updates.parquet").filter(pl.col("thread").is_in(cs["threads"]))
    it = pl.read_parquet(SRC / "items.parquet").select("known_at", "title", "family").unique(["known_at", "title"])
    u = (u.join(it, on=["known_at", "title"], how="left").sort("known_at")
         .unique(["known_at", "title"], keep="first", maintain_order=True))
    return u.filter((pl.col("known_at") >= cs["lo"]) & (pl.col("known_at") <= cs["hi"])).to_dicts()


# ---------------- 市场数据（每小时） ----------------

def market(lo, hi):
    out = {}
    for inst in ("BTC-USDT-SWAP", "ETH-USDT-SWAP"):
        s = (lake.scan("bn_swap_1s").filter((pl.col("inst_id") == inst) & (pl.col("ts") >= lo - timedelta(days=30))
                                             & (pl.col("ts") < hi))
             .select("ts", "close", "vol_quote", "buy_quote").collect().sort("ts")
             .group_by_dynamic("ts", every="1h").agg(pl.col("close").last(), pl.col("vol_quote").sum(),
                                                     pl.col("buy_quote").sum()))
        s = s.with_columns((pl.col("vol_quote") - 2 * pl.col("buy_quote")).alias("net_sell"),
                           pl.col("ts").dt.hour().alias("h"))
        base = s.filter(pl.col("ts") < lo).group_by("h").agg(pl.col("vol_quote").median().alias("vol_med"))
        s = s.join(base, on="h", how="left").with_columns((pl.col("vol_quote") / pl.col("vol_med")).alias("vol_mult"))
        out[inst[:3]] = s.filter(pl.col("ts") >= lo).drop("h", "vol_med")
    oi = (lake.scan("bn_metrics").filter((pl.col("inst_id") == "BTC-USDT-SWAP") & (pl.col("ts") >= lo)
                                         & (pl.col("ts") < hi)).select("ts", "oi_value").collect().sort("ts")
          .group_by_dynamic("ts", every="1h").agg(pl.col("oi_value").last()))
    return out, oi


# ---------------- SVG ----------------

W, PADL, PADR = 980, 70, 20


def _x(ts, lo, hi):
    return PADL + (ts - lo) / (hi - lo) * (W - PADL - PADR)


def panel(title, series, lo, hi, news_x, height=150, bars=False, ref=None, marks=()):
    """series: [(label, [(ts, v)], color)]；marks: [(ts, v, 文字, 颜色)]"""
    vals = [v for _, pts, _ in series for _, v in pts if v is not None]
    if not vals:
        return ""
    vmin, vmax = min(vals + ([ref] if ref is not None else [])), max(vals + ([ref] if ref is not None else []))
    if vmax == vmin:
        vmax += 1
    y = lambda v: 20 + (1 - (v - vmin) / (vmax - vmin)) * (height - 35)
    g = [f'<text x="{PADL}" y="13" font-size="12" fill="#333">{html.escape(title)}</text>']
    for v in (vmin, vmax):
        g.append(f'<text x="{PADL - 5}" y="{y(v) + 4:.1f}" font-size="10" text-anchor="end" fill="#666">{v:,.4g}</text>')
    if ref is not None:
        g.append(f'<line x1="{PADL}" x2="{W - PADR}" y1="{y(ref):.1f}" y2="{y(ref):.1f}" stroke="#bbb" stroke-dasharray="3,3"/>')
    for n, x in news_x:
        g.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="18" y2="{height - 15}" stroke="#c0392b" stroke-opacity="0.35"/>')
    for label, pts, color in series:
        pts = [(t, v) for t, v in pts if v is not None]
        if bars:
            z = y(0) if vmin <= 0 <= vmax else y(vmin)
            for t, v in pts:
                g.append(f'<line x1="{_x(t, lo, hi):.1f}" x2="{_x(t, lo, hi):.1f}" y1="{z:.1f}" y2="{y(v):.1f}" '
                         f'stroke="{color if v >= 0 else "#2e86c1"}" stroke-width="1.5"/>')
        else:
            d = " ".join(f"{'M' if i == 0 else 'L'}{_x(t, lo, hi):.1f},{y(v):.1f}" for i, (t, v) in enumerate(pts))
            g.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.3"/>')
    for t, v, txt, color in marks:
        x = _x(t, lo, hi)
        g.append(f'<circle cx="{x:.1f}" cy="{y(v):.1f}" r="5" fill="{color}"/>'
                 f'<text x="{x:.1f}" y="{y(v) - 8:.1f}" font-size="11" font-weight="bold" text-anchor="middle" fill="{color}">{txt}</text>')
    lx = W - PADR - 200
    for i, (label, _, color) in enumerate(series):
        g.append(f'<text x="{lx + i * 100}" y="13" font-size="11" fill="{color}">— {html.escape(label)}</text>')
    return f'<svg width="{W}" height="{height}" style="display:block">{"".join(g)}</svg>'


def axis(lo, hi, news_x):
    g = []
    t = lo.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    step = timedelta(days=1 if (hi - lo).days <= 12 else 3)
    while t < hi:
        x = _x(t, lo, hi)
        g.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="0" y2="5" stroke="#999"/>'
                 f'<text x="{x:.1f}" y="16" font-size="10" text-anchor="middle" fill="#666">{t:%m-%d}</text>')
        t += step
    for n, x in news_x:
        g.append(f'<text x="{x:.1f}" y="32" font-size="10" text-anchor="middle" fill="#c0392b">{n}</text>')
    return f'<svg width="{W}" height="38" style="display:block">{"".join(g)}</svg>'


def render(cases):
    parts = ["""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>新闻事件链案例研究</title>
<style>body{font-family:-apple-system,"PingFang SC",sans-serif;margin:24px;color:#222;max-width:1020px}
h2{margin-top:40px;border-top:2px solid #ddd;padding-top:16px}table{border-collapse:collapse;font-size:12px;width:100%}
td,th{border-bottom:1px solid #eee;padding:3px 6px;text-align:left;vertical-align:top}th{background:#f6f6f6}
.n{color:#c0392b;font-weight:bold}.note{color:#555;font-size:13px}</style></head><body>
<h1>新闻事件链案例研究（14 个）· 规则草案 v1 的信号</h1>
<p class="note">用途：请你在每个案例里指出"形势成型"的位置——什么时候该卖（或减仓）、什么时候该买，用新闻编号或日期时间说明，也可以说"这个案例不算我说的那种事件"。
选案只看新闻（升级过、≥3 条消息、按类型取消息最多的），没有按价格挑；这些案例以后不参与检验。时间均为 UTC（北京时间 +8 小时）。<br>
图：① BTC 价格（左轴）；② 每小时主动卖出减主动买入（红 = 净卖出，蓝 = 净买入，BTC 永续）；③ BTC 永续持仓量；④ 成交额是平时同一小时的几倍（虚线 = 1 倍）。红色竖线是新闻，编号对应下表。<br>
新闻来源：Cointelegraph 加补充的媒体（本页实际用到的见每个案例表格的"媒体"列）的标题，加 DeFiLlama、Binance 公告；首条仍可能晚于真实的第一条（社交媒体、链上没有）。下方"规则信号"按 72h 内条数算，括号里另给按媒体家数算的结果。<br>局限：窗口从首条前 3 天开始，可以看到之前的行情，但看不到之前的新闻。</p>"""]
    for i, cs in enumerate(cases, 1):
        lo, hi = cs["lo"], cs["hi"]
        news_x = [(j, _x(n["known_at"], lo, hi)) for j, n in enumerate(cs["news"], 1)]
        m, oi = cs["mkt"], cs["oi"]
        pts = lambda df, col: list(zip(df["ts"].to_list(), df[col].to_list()))
        eth_scaled = m["ETH"].with_columns((pl.col("close") / m["ETH"]["close"][0] * m["BTC"]["close"][0]).alias("c"))
        parts.append(f'<h2>案例 {i}：{html.escape(cs["entity"])}（{"、".join(sorted(cs["fgroups"]))}）'
                     f'　{lo:%Y-%m-%d} ～ {hi:%m-%d}</h2>')
        parts.append(panel("① 价格（ETH 按窗口起点折算到 BTC 尺度）", [("BTC", pts(m["BTC"], "close"), "#222"),
                                                              ("ETH", pts(eth_scaled, "c"), "#8e44ad")], lo, hi, news_x, 190,
                           marks=[(g["t"], g["price"], ("卖" if g["kind"] == "卖" else "买"),
                                   "#c0392b" if g["kind"] == "卖" else "#27ae60") for g in cs["rule"]["BTC"]["signals"]]))
        parts.append(panel("② 每小时净主动卖出（百万美元，BTC 永续）",
                           [("净卖出", [(t, v / 1e6) for t, v in pts(m["BTC"], "net_sell")], "#c0392b")], lo, hi, news_x,
                           120, bars=True))
        parts.append(panel("③ BTC 永续持仓量（亿美元）", [("OI", [(t, v / 1e8 if v else None) for t, v in pts(oi, "oi_value")],
                                                     "#16a085")], lo, hi, news_x, 110))
        parts.append(panel("④ 成交额 ÷ 平时同小时中位数", [("倍数", pts(m["BTC"], "vol_mult"), "#d35400")], lo, hi, news_x,
                           110, ref=1.0))
        parts.append(axis(lo, hi, news_x))
        sig_rows = ""
        for k in ("BTC", "ETH"):
            rr = cs["rule"][k]
            fa = f'{rr["formed_at"]:%m-%d %H:%M}' if rr["formed_at"] else "没有成型"
            items = "".join(f'<li><b>{g["kind"]}</b> {g["t"]:%m-%d %H:%M}　价格 {g["price"]:,.0f}　{html.escape(g["why"])}</li>'
                            for g in rr["signals"]) or "<li>没有信号（新闻未成型，或成型时市场接住了）</li>"
            sig_rows += (f'<p><b>{k}</b>：首条消息时价格 {f"{rr['p0']:,.0f}" if rr["p0"] else "—"}；新闻成型 {fa}；窗口结束时状态：{rr["end_state"]}</p>'
                         f'<ul>{items}</ul>')
            if "rule_src" in cs:
                r2 = cs["rule_src"][k]
                alt = "；".join(f'{g["kind"]} {g["t"]:%m-%d %H:%M} @ {g["price"]:,.0f}' for g in r2["signals"]) or "没有信号"
                sig_rows += f'<p style="color:#666">（按媒体家数算：{alt}）</p>'
        parts.append(f'<div style="background:#f8f8f8;padding:6px 12px;margin:8px 0;font-size:13px">'
                     f'<b>规则草案给出的信号</b>（图上只标 BTC）{sig_rows}</div>')
        rows = "".join(
            f'<tr><td class="n">{j}</td><td>{n["known_at"]:%m-%d %H:%M}</td><td>{html.escape(n["source"])}</td><td>{TIER[n["tier"]]}</td>'
            f'<td>{SUBST[n["subst"]]}</td><td>{html.escape(str(n.get("family") or ("反向:" + str(n["reverse"]))))}</td>'
            f'<td>{n["h_noscale"]:.1f}</td><td>{html.escape(n["title"])}</td></tr>' for j, n in enumerate(cs["news"], 1))
        parts.append(f'<table><tr><th>#</th><th>时间 UTC</th><th>媒体</th><th>来源等级</th><th>实质</th><th>类型</th><th>H(t)</th>'
                     f'<th>标题</th></tr>{rows}</table>')
    parts.append("</body></html>")
    return "".join(parts)


# ---------------- 规则草案（第 13 节）：状态机 ----------------
H_FLOW, QUIET, BREADTH, VOL_FALL = 6, timedelta(hours=48), timedelta(hours=72), 0.5


def run_rule(news, m, breadth="items"):
    """news：按时间排序；m：该币每小时数据（ts 为小时起点，数据在 ts+1h 时已知）。只用截至当时已知的信息。"""
    df = m.with_columns((pl.col("ts") + timedelta(hours=1)).alias("t"),
                        pl.col("net_sell").rolling_sum(H_FLOW).alias("ns6"),
                        pl.col("vol_mult").rolling_mean(H_FLOW).alias("vm6"))
    if not news:   # 修订 4 之后有的案例不再有事件线（例如整条线都是回顾报道）
        return {"p0": None, "formed_at": None, "signals": [], "end_state": "无事件线"}
    first = news[0]["known_at"]
    pre = df.filter(pl.col("t") <= first)
    p0 = pre["close"][-1] if pre.height else df["close"][0]
    state, sig, vm_peak = "警戒", [], 0.0
    formed_at, last_esc, last_rev, armed_after = None, None, None, None
    for r in df.filter(pl.col("t") > first).iter_rows(named=True):
        t = r["t"]
        known = [n for n in news if n["known_at"] <= t]
        # 升级时刻：实质或来源等级创新高（含首条）
        ms, mt, esc = -1, -1, []
        for n in known:
            if n["subst"] > ms or n["tier"] > mt:
                esc.append(n["known_at"])
            ms, mt = max(ms, n["subst"]), max(mt, n["tier"])
        last_esc = esc[-1] if esc else None
        revs = [n["known_at"] for n in known if n["reverse"]]
        win = [n for n in known if t - n["known_at"] <= BREADTH]
        recent = len(win) if breadth == "items" else len({n["source"] for n in win})   # 条数 / 媒体家数
        formed = ms >= 2 or mt >= 3 or recent >= 3
        if armed_after is not None:   # 买回之后，要有新的升级才算再次成型
            formed = formed and last_esc is not None and last_esc > armed_after
        if r["vm6"] is not None:
            vm_peak = max(vm_peak, r["vm6"])
        if state in ("警戒", "接住了"):
            if formed and formed_at is None:
                formed_at = t
            if formed:
                if r["close"] < p0 and (r["ns6"] or 0) > 0:
                    state = "离场"
                    sig.append({"t": t, "kind": "卖", "price": r["close"],
                                "why": f"新闻成型（最高实质 {ms}、来源等级 {mt}、72h 内 {recent} {'条' if breadth == 'items' else '家'}）；价格 {r['close']:,.0f} < 首条时 {p0:,.0f}；6h 净卖出 {r['ns6'] / 1e6:+.0f}M"})
                    sell_t, vm_peak = t, (r["vm6"] or 0)
                else:
                    state = "接住了"
        elif state == "离场":
            quiet = last_esc is not None and t - max(last_esc, sell_t) >= QUIET
            rev_after = any(x > sell_t for x in revs)
            exhausted = (r["ns6"] or 0) < 0 and r["vm6"] is not None and r["vm6"] <= VOL_FALL * vm_peak
            if (quiet or rev_after) and exhausted:
                state, armed_after = "警戒", t
                sig.append({"t": t, "kind": "买", "price": r["close"],
                            "why": f"{'48h 无新升级' if quiet else '出现反向信号'}；6h 净买入 {-r['ns6'] / 1e6:.0f}M；成交倍数 {r['vm6']:.1f}（峰值 {vm_peak:.1f}）"})
    return {"p0": p0, "formed_at": formed_at, "signals": sig, "end_state": state}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reselect = "reselect" in sys.argv[1:]
    cases, quota = select_cases() if reselect or not (OUT / "cases_v1_ct_only.json").exists() else fixed_cases()
    for cs in cases:
        cs["news"] = case_news(cs)
        cs["mkt"], cs["oi"] = market(cs["lo"], cs["hi"])
        cs["rule"] = {k: run_rule(cs["news"], cs["mkt"][k]) for k in ("BTC", "ETH")}
        cs["rule_src"] = {k: run_rule(cs["news"], cs["mkt"][k], "sources") for k in ("BTC", "ETH")}
    (OUT / "cases.html").write_text(render(cases), encoding="utf-8")
    brief = lambda rr: {k: {"formed_at": str(v["formed_at"]), "end_state": v["end_state"],
                             "signals": [{"t": str(g["t"]), "kind": g["kind"], "price": g["price"]} for g in v["signals"]]}
                         for k, v in rr.items()}
    meta = [{"case": i, "entity": c["entity"], "threads": c["threads"], "fgroups": sorted(c["fgroups"]),
             "lo": c["lo"].isoformat(), "hi": c["hi"].isoformat(), "n_news": len(c["news"]),
             "first_news": str(c["news"][0]["known_at"]) if c["news"] else None,
             "by_source": dict(pl.DataFrame(c["news"])["source"].value_counts().iter_rows()) if c["news"] else {},
             "rule": brief(c["rule"]), "rule_breadth_sources": brief(c["rule_src"])}
            for i, c in enumerate(cases, 1)]
    (OUT / "cases.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    srcs = sorted(pl.read_parquet(SRC / "items.parquet")["source"].unique().to_list())
    trials.record("r13_case_study", variant=f"rule_draft_v1_cases_{len(srcs)}src" + ("_reselect" if reselect else ""),
                  sample="in_sample",
                  params={"quota": quota, "n": len(cases), "sources": srcs,
                          "breadth": ["items", "sources"]},
                  metrics={"cases": meta}, note="补新闻来源后，规则草案 v1 在同样 14 个案例上的信号；72h 按条数和按家数各一版")
    for c in meta:
        print(c["case"], c["entity"], c["lo"][:10], {k: (v["formed_at"][:16], [(g["kind"], g["t"][5:16]) for g in v["signals"]], v["end_state"]) for k, v in c["rule"].items()})


if __name__ == "__main__":
    main()
