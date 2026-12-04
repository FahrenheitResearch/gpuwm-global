"""docs/adjoint.md: a section the page sends the reader to exists on the page.

THE BREAKAGE THIS PREVENTS: the page pointing at a section that is not there (0.5.1's candidate sent the
reader to "On 0.5.1" below for the one-step run of the worked example, and no such section existed), so a
reader is told a result is recorded when it is not.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

DOC = Path(__file__).resolve().parents[1] / "docs" / "adjoint.md"


def test_every_section_the_page_points_to_is_a_heading_on_it():
    if not DOC.exists():
        pytest.skip("not a source tree")
    text = DOC.read_text(encoding="utf-8")
    headings = [line.lstrip("#").strip() for line in text.splitlines() if line.startswith("#")]
    cited = re.findall(r'in "([^"]+)" (?:below|above)', " ".join(text.split()))
    missing = [name for name in cited if not any(name in h for h in headings)]
    assert missing == [], missing
