"""Build docs/result.html offline from archived reports, without opening the market lake."""

import csv
import html
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

import mistune

HERE = Path(__file__).resolve().parent
DOC = HERE.parents[1] / "docs"
NEWS = DOC / "research/news"
TRANSFER = NEWS / "transfer"
TIMING = NEWS / "timing-stability"
EXPOSURE = NEWS / "news-exposure"
MODES = {
    "B": "原日线",
    "C": "快速日线",
    "D": "快速日线＋系统新闻",
    "S": "原日线＋系统新闻",
}


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metrics(row, path):
    assert len(path) == 1582 and abs(path[0] - 200000) < 0.01
    assert abs(path[-1] - float(row["final"])) < 0.01
    return {
        "nav": [round(v, 2) for v in path],
        **{k: float(row[k]) for k in ["cagr", "dd", "sharpe", "fees", "final"]},
    }


def portfolios():
    nav = read(TRANSFER / "14-nav.csv")
    series = {}
    for r in read(TRANSFER / "08-all.csv"):
        t, k, m = r["tag"], r["label"], r["mode"]
        if t not in ("core", "single", "scale") or m not in ("B", "C", "D"):
            continue
        name = (
            " + ".join(r["assets"].split())
            if k.startswith("G")
            else (
                "动态 14 币"
                if k == "Dyn"
                else (k[1:] + " 币组合" if k.startswith("M") and k[1:].isdigit() else k)
            )
        )
        item = series.setdefault(
            f"{t}_{k}", {"name": name, "tag": t, "assets": r["assets"], "runs": {}}
        )
        item["runs"][m] = metrics(r, [float(p[f"{t}_{k}_{m}"]) for p in nav])
    old = read(TIMING / "04-daily.csv")
    assert [r["utc"][:10] for r in old] == [r["utc"] for r in nav]
    slow = next(x for x in read(TIMING / "02-runs.csv") if x["id"] == "2")
    assert (slow["delay"], slow["mode"], slow["hour"]) == ("1440", "base", "0")
    series["core_G0"]["runs"]["S"] = metrics(slow, [float(p["C"]) for p in old])
    return series


def events():
    items = {r["id"]: r for r in read(EXPOSURE / "02-exposure.csv")}
    cuts = {r["id"]: r for r in read(EXPOSURE / "04-unit.csv") if r["group"] == "C"}
    rows = []
    for r in read(NEWS / "news-audit/P3-signals.csv"):
        if r["group"] != "G":
            continue
        q = items[r["id"]]
        c = cuts.get(r["id"])
        rows.append(
            [
                r["signal"][:16].replace("T", " "),
                q["entity"],
                q["desc"],
                round(float(q["weight"]) * 100, 2),
                round(float(c["sold"])) if c else None,
                round(float(c["net_per_10k"])) if c else None,
            ]
        )
    assert len(rows) == 22
    return rows


def render(file):
    # Only known anchor tags are allowed through from the Markdown source.
    text = file.read_text()
    md = mistune.create_markdown(escape=True, plugins=["table", "strikethrough"])
    markup = md(text)
    markup = re.sub(
        r'&lt;a id=&quot;([\w-]+)&quot;&gt;&lt;/a&gt;|&lt;a id="([\w-]+)"&gt;&lt;/a&gt;',
        lambda m: f'<span id="{m[1] or m[2]}"></span>',
        markup,
    )

    def link(m):
        url = html.unescape(m[1])
        x = urlsplit(url)
        if x.scheme or x.netloc:
            return m[0]
        dest = (file.parent / x.path) if x.path else file
        rel = os.path.relpath(dest, DOC)
        return (
            'href="'
            + html.escape(rel + ("#" + x.fragment if x.fragment else ""), quote=True)
            + '"'
        )

    return (
        re.sub(r'href="([^"]*)"', link, markup)
        .replace("<table>", '<div class="scroll"><table>')
        .replace("</table>", "</table></div>")
    )


def build():
    source = DOC / "result.md"
    sections = re.split(r"<h2>.*?</h2>", render(source))
    assert len(sections) == 6
    tables = re.findall(r"<tr>(.*?)</tr>", sections[1], re.DOTALL)
    findings = [re.findall(r"<td>(.*?)</td>", row, re.DOTALL) for row in tables[1:4]]
    assert len(findings) == 3 and all(len(row) == 3 for row in findings)
    catalog = render(DOC / "data-catalog.md")
    assets = catalog.split('id="news-data"')[1].split("</h3>", 1)[1].split("<h2>", 1)[0]
    docpaths = {
        source,
        DOC / "plan.md",
        DOC / "data-catalog.md",
        NEWS / "history.md",
        DOC / "research/NEWS-conclusion.md",
        DOC / "research/OPP007-G1-criteria.md",
        DOC / "research/NEWS-G1-criteria.md",
    }
    for x in re.findall(r"\]\(([^)]+\.md)(?:#[^)]*)?\)", source.read_text()):
        docpaths.add(DOC / x)
    reports = {}
    while docpaths:
        f = min(docpaths)
        docpaths.remove(f)
        key = str(f.relative_to(DOC))
        if key in reports:
            continue
        reports[key] = render(f)
        for href in re.findall(r'href="([^"#]+[.]md)(?:#[^"]*)?"', reports[key]):
            dest = (DOC / href).resolve()
            if dest.is_relative_to(DOC) and dest.is_file() and href not in reports:
                docpaths.add(dest)
    payload = {
        "portfolios": portfolios(),
        "modes": MODES,
        "reports": reports,
        "events": events(),
        "findings": findings,
    }
    bits = {
        "DATA": json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
        "DATE": re.search(r"更新于 (\d{4}-\d\d-\d\d)", source.read_text())[1],
        "STYLE": (HERE / "result.css").read_text(),
        "APP": (HERE / "result.js").read_text(),
        "LIB": (HERE / "vendor/echarts.common.min.js").read_text(),
        "ASSETS": assets,
        "LICENSE": html.escape(
            "\n".join((HERE / "vendor" / f).read_text() for f in ["NOTICE", "LICENSE"])
        ),
        "PLAN": sections[5],
        "OTHER": sections[2],
        "CASH": sections[3],
        "STOP": sections[4],
    }
    output = re.sub(
        r"@@([A-Z]+)@@",
        lambda m: bits[m[1]],
        (HERE / "result.template.html").read_text(),
    )
    assert "@@" not in re.sub("<script.*?</script>", "", output, flags=re.DOTALL)
    return output


if __name__ == "__main__":
    (DOC / "result.html").write_text(build())
    print("Updated docs/result.html")
