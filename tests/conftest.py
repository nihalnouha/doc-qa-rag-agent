import pytest

from docqa.embeddings import HashingEmbedder
from docqa.index import build_index

PUMP_DOC = """# Pump X-1

## Performance

Rated flow: 30 m3/h. Maximum discharge pressure: 8 bar.

## Drive

Pump X-1 is driven by motor MX.
"""

MOTOR_DOC = """# Motor MX

## Nameplate

Rated current: 21 A. Rated power: 11 kW.

## Lubrication

Regrease the bearings every 3000 hours with 10 g of grease.
"""


@pytest.fixture
def docs_dir(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "pump_x1.md").write_text(PUMP_DOC, encoding="utf-8")
    (folder / "motor_mx.txt").write_text(MOTOR_DOC, encoding="utf-8")
    (folder / "ignored.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    return folder


@pytest.fixture
def index(docs_dir, tmp_path):
    return build_index(docs_dir, tmp_path / "index", HashingEmbedder())
