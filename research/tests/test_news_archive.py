"""Check the archive structure and consolidated importer with synthetic, local fixtures."""

import hashlib
import re
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/research"
SOURCE = ROOT / "research/analysis/news"


def test_archive_links():
    for page in [
        DOC / "NEWS-conclusion.md",
        SOURCE / "README.md",
        *(DOC / "news").rglob("*.md"),
    ]:
        for dest in re.findall(r"\]\(([^)]+)\)", page.read_text()):
            if dest.startswith(("https://", "http://")):
                continue
            rel, _, fragment = dest.partition("#")
            file = page.parent / rel if rel else page
            assert file.exists(), (page, dest)
            if fragment:
                assert f'id="{fragment}"' in file.read_text()


@pytest.mark.parametrize(
    ("stage", "asset", "month", "stamp", "futures"),
    [
        ("news_spot_1m", "BTC", "2025-01", 1735689600000000, False),
        ("timing_early_1m", "ETH", "2021-01", 1609459200000, False),
        ("transfer_spot", "SOL", "2022-01", 1640995200000, False),
        ("transfer_z", "LUNC", "2022-09", 1661990400000, True),
    ],
)
def test_market_archive_shapes(
    monkeypatch, tmp_path, stage, asset, month, stamp, futures
):
    monkeypatch.syspath_prepend(str(ROOT / "research/ingest"))
    monkeypatch.setenv("LAB_DATA_ROOT", str(tmp_path))
    import news_markets as m

    body = BytesIO()
    with ZipFile(body, "w") as z:
        header = (
            "open_time,open,high,low,close,v,end,q,count,buy,buyq,other\n"
            if futures
            else ""
        )
        z.writestr("month.csv", header + f"{stamp},2,4,1,3,2,0,50,1,1,20,0\n")
    data = body.getvalue()

    def serve(req):
        if futures:
            assert "1000LUNCUSDT" in req.url.path
        if req.url.path.endswith("CHECKSUM"):
            return httpx.Response(200, text=hashlib.sha256(data).hexdigest())
        return httpx.Response(200, content=data)

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        m.fetch(
            client,
            (asset, month, futures),
            stage if not stage.startswith("transfer") else None,
        )
    row = m.lake.scan(stage).collect().row(0, named=True)
    assert row["ts"].strftime("%Y-%m") == month
    assert (row["open"], row["close"]) == (2.0, 3.0)
    if stage.startswith("transfer"):
        assert (row["asset"], row["vol"], row["buy"]) == (asset, 50.0, 20.0)
    else:
        assert row["inst_id"] == asset + "USDT"
