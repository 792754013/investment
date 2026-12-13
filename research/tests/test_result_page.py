"""Check that the offline dashboard is reproducible from public evidence."""

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[2]
DOC = BASE / "docs"


class OfflineCheck(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag in {"script", "img", "link", "iframe"}:
            assert not {"src", "href"} & dict(attrs).keys(), attrs


def test_assembled_report(monkeypatch):
    monkeypatch.syspath_prepend(str(BASE / "research/report"))
    from build_result import build

    page = (DOC / "result.html").read_text()
    assert build() == page
    OfflineCheck().feed(page)
    data = json.loads(
        page.split('id="dataset" type="application/json">')[1].split("</script>")[0]
    )
    p = data["portfolios"]
    assert len(p) == 35
    assert len(data["events"]) == 22
    assert len(data["findings"]) == 2
    assert sum(len(x["runs"]) for x in p.values()) == 106
    for label, expected in [("B", 371883), ("S", 395283), ("C", 411409), ("D", 430341)]:
        assert round(p["core_G0"]["runs"][label]["final"]) == expected
    assert p["core_G8"]["runs"]["D"]["cagr"] == pytest.approx(0.2386, abs=0.0001)
    assert "result.md" in data["reports"]
    for report in data["reports"].values():
        for url in re.findall(r'href="([^"]+)"', report):
            if url.startswith(("http:", "https:", "mailto:")):
                continue
            file, _, anchor = url.partition("#")
            assert (DOC / file).exists(), url
            if file.endswith(".md") and file.startswith("research/"):
                assert file in data["reports"]
                if anchor:
                    assert f'id="{anchor}"' in data["reports"][file]
