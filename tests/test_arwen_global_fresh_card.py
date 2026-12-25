"""``da fresh`` reads the card before it fetches anything and runs what the card holds.

THE BREAKAGE THIS GATE PREVENTS: the plain command ran 32 ensemble members on
a 16 GB card, downloaded the analysis and the observations, and ran out of card in the control's first
hour (15.7 GB allocated, a 16 GB sm_120 card, 2026-11-23), because the card was never read first.
"""
from __future__ import annotations

import pytest

from arwen_global import da_door
from arwen_global.configs_dir import config_root
from arwen_global.da_door import (
    FRESH_CARD_PEAK_BYTES, LIGHT_FILTER, fresh_card_choice, fresh_card_need_bytes)
from arwen_global.sizing import GlobalMemoryRefusal

pytestmark = pytest.mark.cpu_only

GIB = 2 ** 30
LIGHT = FRESH_CARD_PEAK_BYTES[LIGHT_FILTER]
E16 = FRESH_CARD_PEAK_BYTES[16]
SMALL = LIGHT + GIB // 2          # holds the light method, not the ensemble
TINY = LIGHT - GIB                # holds neither
SIXTEEN_GB = 15 * GIB             # what a 16 GB card has free


def _choose(free, filter_name=None, members=None, truncation=255, ensemble_truncation=None):
    return fresh_card_choice(filter_name=filter_name, members=members, truncation=truncation,
                             ensemble_truncation=ensemble_truncation, free_bytes=free)


def test_the_measured_figures_and_their_floor():
    assert 0 < LIGHT < SIXTEEN_GB < E16
    assert fresh_card_need_bytes(LIGHT_FILTER, 1) == LIGHT
    assert fresh_card_need_bytes("letkf", 16) == E16
    assert fresh_card_need_bytes("letkf", 32) == E16          # at least the 16-member figure
    assert fresh_card_need_bytes("letkf", 8) is None          # below every measured count


def test_a_16_gb_card_runs_the_light_method_when_nothing_was_named():
    name, members, note = _choose(SIXTEEN_GB)
    assert (name, members) == (LIGHT_FILTER, None)
    assert "light method" in note and "15.0 GiB free" in note and "at least 17.8 GiB" in note


def test_a_named_ensemble_that_does_not_fit_is_refused_with_what_fits():
    with pytest.raises(GlobalMemoryRefusal, match="refused before anything is fetched; --filter successive"):
        _choose(SMALL, filter_name="letkf", members=32)
    with pytest.raises(GlobalMemoryRefusal, match="refused before anything is fetched"):
        _choose(SMALL, members=16)
    with pytest.raises(GlobalMemoryRefusal, match="no analysis fits this card"):
        _choose(TINY)


@pytest.mark.parametrize("free, shape, members", [
    (None, (255, None), None),               # the card could not be read
    (200 * GIB, (255, None), None),          # it holds the completed system
    (E16 + GIB, (255, None), 32),            # above the floor: run as asked
    (SMALL, (255, None), 8),                 # below every measured member count
    (SMALL, (383, None), None),              # a shape the figures were not measured at
    (SMALL, (255, 63), None),
])
def test_what_is_not_decided_here_is_left_as_asked(free, shape, members):
    assert _choose(free, members=members, truncation=shape[0], ensemble_truncation=shape[1]) == (
        None, members, None)


def test_the_light_method_named_is_never_moved():
    assert _choose(SMALL, filter_name=LIGHT_FILTER) == (LIGHT_FILTER, None, None)


def test_fresh_refuses_before_the_analysis_is_fetched(monkeypatch, tmp_path):
    monkeypatch.setattr(da_door, "_card_free_bytes", lambda: SMALL)
    monkeypatch.setattr(da_door, "fetch_analysis", lambda *a, **k: pytest.fail("fetched before the card was read"))
    with pytest.raises(GlobalMemoryRefusal):
        da_door.fresh(config_root() / "arwen_global_gdas_t255_native_sl_si_24h.toml", tmp_path / "fresh",
                      stream_specs=["iem-asos"], filter_name="letkf", members=32)


def test_fresh_on_a_small_card_says_so_before_the_fetch(monkeypatch, tmp_path):
    said = []

    class Fetched(Exception):
        pass

    def fetch(*a, **k):
        raise Fetched

    monkeypatch.setattr(da_door, "_card_free_bytes", lambda: SIXTEEN_GB)
    monkeypatch.setattr(da_door, "fetch_analysis", fetch)
    with pytest.raises(Fetched):
        da_door.fresh(config_root() / "arwen_global_gdas_t255_native_sl_si_24h.toml", tmp_path / "fresh",
                      stream_specs=["iem-asos"], progress=said.append)
    assert any(line.startswith("card: ") and "light method" in line for line in said)
