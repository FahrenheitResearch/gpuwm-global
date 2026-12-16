"""The package's one fast switch: one reading, one list of members, the list and the docs held both ways.

THE BREAKAGE THESE PREVENT.  A fast part added to the code and left out of the
profile's table (or the reverse) leaves a user who typed the one switch with a
configuration the docs do not describe; the umbrella read one way in the
atmosphere and another in the ocean turns on half the package; and a switch
back that moved anything but the four new defaults would not be the 0.5.2 run.
"""
from __future__ import annotations

import re

import pytest

from arwen_global import fast_profile, turbo
from arwen_global.ocean_dyn import fast_switches


def _profile_table(repo_root) -> list[str]:
    text = (repo_root / "docs" / "ARWEN_GLOBAL.md").read_text(encoding="utf-8")
    start = text.index("## The fast profile: `ARWEN_GLOBAL_TURBO=1`")
    end = text.index("\n## ", start + 4)
    return re.findall(r"^\| `([A-Z0-9_]+)` \|", text[start:end], flags=re.MULTILINE)


def test_the_documented_members_are_the_code_members_both_ways(repo_root):
    documented = _profile_table(repo_root)
    assert len(documented) == len(set(documented))
    assert set(documented) == set(fast_profile.member_variables())


def test_every_atmosphere_part_and_both_ocean_switches_are_members():
    variables = set(fast_profile.member_variables())
    assert {variable for variable, _ in turbo.PARTS.values()} <= variables
    assert {fast_switches.FAST_CUDA, fast_switches.MIXED_PREC} <= variables
    assert turbo.UMBRELLA == fast_switches.UMBRELLA == "ARWEN_GLOBAL_TURBO"


@pytest.mark.parametrize("word", ["1", " 1 ", "true", "yes", "on", "0", "false", "no", "off", "", "2"])
def test_the_umbrella_is_read_one_way_in_both_halves(monkeypatch, word):
    for variable, _ in turbo.PARTS.values():
        monkeypatch.delenv(variable, raising=False)
    for name in (fast_switches.FAST_CUDA, fast_switches.MIXED_PREC):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(turbo.UMBRELLA, word)
    atmosphere = turbo.requested_parts() == tuple(turbo.PARTS)
    ocean = fast_switches.mixed_prec_on() and fast_switches.fast_cuda_on()
    assert atmosphere is ocean is turbo.umbrella_on() is (word.strip() == "1")


def test_the_one_switch_back_is_the_0_5_2_default(monkeypatch):
    """``ARWEN_GLOBAL_TURBO=0``: no atmosphere part runs, and the tripolar ocean
    keeps the fused step it ran by default in 0.5.2."""
    from gpuwm import numerics

    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    monkeypatch.setattr(turbo, "_EARLIER_PATH", False)
    for name in (*fast_profile.member_variables(), "GPUWM_NUMERICS", "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(turbo.UMBRELLA, "0")
    assert not any(turbo.enabled(part) for part in turbo.PARTS)
    assert fast_switches.fast_cuda_on(default=True) and not fast_switches.mixed_prec_on()
