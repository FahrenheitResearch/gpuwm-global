"""A measurement's card is stated as its class and memory ("a 24 GB sm_89 card"), not a retail name.

Lines published with 0.4.0 keep their wording (tests/data/card_model_lines_0_4_0.json lists them);
any other line of README.md, CHANGELOG.md or docs/*.md that names a retail card fails here.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RETAIL = re.compile(r"RTX|GeForce|Quadro|\b(3080|3090|4080|4090|5070|5080|5090)\b|PRO [46][05]00")


def _published_lines():
    path = ROOT / "tests" / "data" / "card_model_lines_0_4_0.json"
    return set(json.loads(path.read_text(encoding="utf-8")))


def _documents():
    docs = [ROOT / "README.md", ROOT / "CHANGELOG.md"]
    docs += sorted((ROOT / "docs").rglob("*.md")) if (ROOT / "docs").is_dir() else []
    return [p for p in docs if p.is_file()]


def retail_lines(text, published):
    """Lines of text that name a retail card and are not 0.4.0's published wording."""
    return [line for line in text.splitlines() if RETAIL.search(line) and line.strip() not in published]


def test_new_lines_name_the_card_class_not_the_retail_card():
    documents = _documents()
    if not (ROOT / "CHANGELOG.md").is_file():
        pytest.skip("run from a source tree: the documents are not beside the tests")
    published = _published_lines()
    found = []
    for path in documents:
        for line in retail_lines(path.read_text(encoding="utf-8"), published):
            found.append(f"{path.relative_to(ROOT).as_posix()}: {line.strip()[:160]}")
    assert not found, "state the card as class and memory (a 24 GB sm_89 card):\n" + "\n".join(found)


def test_the_scan_catches_a_retail_name_and_passes_the_class_form():
    published = _published_lines()
    assert retail_lines("On an RTX 4090 the step takes 0.4 s.", published)
    assert retail_lines("one RTX PRO 6000 Blackwell", published)
    assert retail_lines("the 5090 held 21 GB", published)
    assert not retail_lines("On a 24 GB sm_89 card the step takes 0.4 s.", published)
    assert not retail_lines("a 96 GB sm_120 card; 15,090 steps", published)
