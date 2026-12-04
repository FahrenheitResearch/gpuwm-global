# SPDX-License-Identifier: Apache-2.0
"""What ships names the code and the defect, not who wrote it or which review round found it.

THE BREAKAGE IT PREVENTS: a docstring, comment, test or document that says where a change came from (a named
outside builder, a work-track number, a review round's label with its round and priority numbers) ships to every user as if it were
part of the package's record, and none of it can be checked against the package.  A file name that carries a
track number is the same text in another place.  The record of who did what lives with the project, not here.

The patterns are SPELLED IN PIECES because this file ships in the sdist and must not be an instance of what it
forbids.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHIPPED_DIRS = ("src", "docs", "tests", "tools", "rust")
TEXT_SUFFIXES = {".py", ".md", ".toml", ".cu", ".cuh", ".rs", ".txt", ".cfg", ".in", ".json", ".yaml", ".yml", ".sh"}

#: Words and labels that name a builder, a work track or a review finding's round and priority.
ORIGIN_WORDS = re.compile(
    r"\b(" + "Gem" + "ini" + "|" + "Ast" + "ra" + "|" + "Cod" + "ex" + ")\b"
    r"|\b" + "Tra" + r"ck \d+"
    r"|\bR\d+ P\d+(-\d+)?\b"
)
#: File names that carry a track number.
ORIGIN_PATH = re.compile(r"(^|[/_])(" + "tra" + r"ck\d+|" + "t1" + r"0)(_|\.|/)")


def _shipped_files():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        names = [n for n in out.splitlines() if n]
    except (OSError, subprocess.CalledProcessError):
        names = [p.relative_to(ROOT).as_posix() for d in SHIPPED_DIRS if (ROOT / d).is_dir()
                 for p in (ROOT / d).rglob("*") if p.is_file()]
        names += [p.name for p in ROOT.glob("*.md")]
    return sorted(n for n in names if n.split("/")[0] in SHIPPED_DIRS or "/" not in n)


def origin_lines(text):
    return [line.strip() for line in text.splitlines() if ORIGIN_WORDS.search(line)]


def test_shipped_text_does_not_name_builders_tracks_or_review_rounds():
    if not (ROOT / "CHANGELOG.md").is_file():
        pytest.skip("run from a source tree: the documents are not beside the tests")
    found = []
    for name in _shipped_files():
        if ORIGIN_PATH.search(name):
            found.append(f"{name}: file name")
        path = ROOT / name
        if path.suffix not in TEXT_SUFFIXES and path.name not in ("CHANGELOG.md", "README.md"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        found += [f"{name}: {line[:160]}" for line in origin_lines(text)]
    assert not found, "name the code and the defect, not its origin:\n" + "\n".join(found)


def test_the_scan_catches_origin_labels_and_passes_ordinary_text():
    assert origin_lines("Ported from " + "Tra" + "ck 10 (" + "Gem" + "ini, 2 Dec)")
    assert origin_lines("# Reproduces " + "Ast" + "ra R1 " + "P0: unit pulse")
    assert origin_lines("# 7. R3 " + "P0-2: short route")
    assert ORIGIN_PATH.search("tests/test_" + "tra" + "ck14_ocean.py")
    assert ORIGIN_PATH.search("tests/test_ocean_dyn_" + "t1" + "0_fixes.py")
    assert not origin_lines("the storm track over 10 days; R = 287 J/kg/K; P3 microphysics")
    assert not ORIGIN_PATH.search("src/arwen_global/configs/arwen_global_gdas_t1023_native.toml")
