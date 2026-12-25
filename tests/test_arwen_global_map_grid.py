"""The grid the maps are drawn on is the model's own spacing, never coarser than half a degree.

THE BREAKAGE THIS GATE PREVENTS: every door wrote its tapes at 0.5 degree
(360 x 720) whatever the truncation, so a T799 (16.7 km) or T1023 (13.0 km) forecast was drawn at 55.6 km
and its detail averaged away, and `go` had no way to ask for more.
"""
from __future__ import annotations

import argparse
import types

import pytest

from arwen_global.config import load_config
from arwen_global.configs_dir import config_root
from arwen_global.wrfout_export import HALF_DEGREE_MAP_GRID, map_grid_shape


def _cfg(truncation, **extra):
    return types.SimpleNamespace(truncation=truncation, nlat=None, nlon=None, dealias_factor=1.5, **extra)


@pytest.mark.parametrize("truncation, shape", [
    (63, (360, 720)), (127, (360, 720)), (255, (384, 768)), (383, (576, 1152)),
    (799, (1200, 2400)), (1023, (1536, 3072)),
])
def test_the_default_map_grid_is_the_models_own_never_coarser_than_half_a_degree(truncation, shape):
    assert map_grid_shape(_cfg(truncation)) == shape


def test_the_shipped_t1023_day_is_drawn_at_its_own_13_km():
    cfg = load_config(config_root() / "arwen_global_gdas_t1023_native_sl_si_24h.toml")
    nlat, nlon = map_grid_shape(cfg)
    assert (nlat, nlon) == (1536, 3072)
    assert 40030.0 / nlon < 13.1


def test_a_grid_asked_for_is_kept_and_one_number_sets_the_other():
    cfg = _cfg(1023)
    assert map_grid_shape(cfg, 360, 720) == HALF_DEGREE_MAP_GRID
    assert map_grid_shape(cfg, 720) == (720, 1440)
    assert map_grid_shape(cfg, None, 1000) == (500, 1000)
    with pytest.raises(ValueError, match="at least 2 x 2"):
        map_grid_shape(cfg, 1, None)


@pytest.mark.parametrize("door", ["render", "go"])
def test_render_and_go_default_to_the_models_grid_and_take_nlat(door):
    if door == "render":
        from arwen_global.render_door import add_render_arguments as add
    else:
        from arwen_global.go_door import add_go_arguments as add
    parser = argparse.ArgumentParser()
    add(parser)
    required = ["arwen_global_gdas_t1023_native_sl_si_24h"] if door == "go" else ["x"]
    args = parser.parse_args(required + ["--outdir", "o"])
    assert args.nlat is None and args.nlon is None
    args = parser.parse_args(required + ["--outdir", "o", "--nlat", "900"])
    assert args.nlat == 900


def test_go_hands_its_map_grid_to_the_render_leg(monkeypatch, tmp_path):
    """The stopped-forecast leg of go (tests/test_arwen_global_go_partial.py) draws on the grid go was given."""
    from arwen_global import cli, go_door, render_door
    from test_arwen_global_go_partial import _args, _stopping_run

    legs = []
    monkeypatch.setattr(cli, "_run", _stopping_run((0, 12)))
    monkeypatch.setattr(render_door, "render", lambda leg: legs.append(leg) or 0)
    assert go_door.go(_args(tmp_path, nlat=720, nlon=None)) == go_door.EXIT_PARTIAL
    assert (legs[0].nlat, legs[0].nlon) == (720, None)
    legs.clear()
    assert go_door.go(_args(tmp_path / "b")) == go_door.EXIT_PARTIAL
    assert (legs[0].nlat, legs[0].nlon) == (None, None)


def test_run_tapes_take_the_same_default_grid():
    """``run --tapes`` writes on the grid ``export`` writes, unless --tape-nlat / --tape-nlon say otherwise."""
    from arwen_global import cli
    from arwen_global.runner import TapeRequest

    assert (TapeRequest("t").nlat, TapeRequest("t").nlon) == (None, None)
    plain = cli._tape_request(argparse.Namespace(tapes="t", tape_nlat=None, tape_nlon=None))
    assert (plain.nlat, plain.nlon) == (None, None)
    asked = cli._tape_request(argparse.Namespace(tapes="t", tape_nlat=90, tape_nlon=None))
    assert (asked.nlat, asked.nlon) == (90, None)
    with pytest.raises(ValueError, match="at least 2"):
        cli._tape_request(argparse.Namespace(tapes="t", tape_nlat=1, tape_nlon=None))
