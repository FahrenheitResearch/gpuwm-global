"""The 127-level GFS grid: its level table, its two shipped days and what refuses at 127 levels.

Opt-in and experimental (0.5.0): ``[vertical] coordinate = "gfs_l127"``.  The default 40-level
forecast is not touched by any of it; the default identity is proven at run scale (the record in
docs/arwen-global-l127.md), and here only by the default rows parsing to their recorded hashes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from arwen_global.config import load_config
from arwen_global.vertical import (
    VERTICAL_LEVEL_TABLES, HybridCoordinate, vertical_level_table,
)

CONFIGS = Path(__file__).resolve().parents[1] / "src" / "arwen_global" / "configs"
L127_DAYS = ("arwen_global_gdas_t255_l127_24h", "arwen_global_gdas_t255_l127_tempo_edmf_24h",
             "arwen_global_gdas_t383_l127_24h", "arwen_global_gdas_t383_l127_tempo_edmf_24h",
             "arwen_global_gdas_t574_l127_tempo_edmf_24h")
#: NOAA's global_hyblev.l128.txt (fix/am/20220805), the file the table was taken from.
FIX_FILE_SHA256 = "abdcdfc7e8e8e322def5e56d51bbea661451c7335fa8bde147eebda9f7cd9ec2"


def test_the_gfs_table_is_noaas_127_layer_grid_as_published():
    doc = vertical_level_table("gfs_l127")
    assert VERTICAL_LEVEL_TABLES["gfs_l127"] == "gfs-l127.json"
    assert doc["source"]["sha256"] == FIX_FILE_SHA256
    assert doc["source"]["url"].endswith("/fix/am/20220805/global_hyblev.l128.txt")
    grid = HybridCoordinate.from_table("gfs_l127")
    a, b = grid.a_half_pa, grid.b_half
    assert grid.nlev == 127 == doc["nlev"]
    # Top first: 0.999 Pa (about 80 km), pure pressure for the top 40 layers, A = 0 / B = 1 at the ground.
    assert a[0] == 0.999 and a[1] == 1.605 and b[0] == 0.0
    assert a[-1] == 0.0 and b[-1] == 1.0
    assert int(np.count_nonzero(b[:-1] == 0.0)) == 40
    # The cross-check against the GDAS analysis's own ak/bk agrees to float32.
    assert doc["cross_check"]["interfaces"] == 128
    assert doc["cross_check"]["max_abs_difference_a_pa"] <= 5.0e-4
    assert doc["cross_check"]["max_abs_difference_b"] <= 1.0e-8


def test_an_unknown_table_is_refused_by_name():
    with pytest.raises(ValueError, match="no published vertical level table 'gfs_l64'"):
        vertical_level_table("gfs_l64")


@pytest.mark.parametrize("name", L127_DAYS)
def test_the_l127_days_build_the_table_grid_from_the_mesosphere_mapping(name):
    from arwen_global.analysis_initial import resolve_analysis_mapping_row

    cfg = load_config(CONFIGS / f"{name}.toml")
    table = HybridCoordinate.from_table("gfs_l127")
    assert cfg.vertical_coordinate == "gfs_l127"
    assert cfg.vertical.nlev == 127
    assert np.array_equal(np.asarray(cfg.vertical.a_half_pa), table.a_half_pa)
    assert np.array_equal(np.asarray(cfg.vertical.b_half), table.b_half)
    row = resolve_analysis_mapping_row(cfg.analysis_mapping)
    assert row.path.name == "rw-wps-gdas-mesosphere-global-analysis-grib2.mapping.json"
    levels = json.loads(row.path.read_text())["coordinates"]["vertical"]["levels"]
    assert levels[:9] == [1, 2, 4, 7, 10, 20, 40, 70, 100]
    # The default row keeps its 1 to 1000 hPa levels.
    default = resolve_analysis_mapping_row("gdas-global").path
    base = json.loads(default.read_text())["coordinates"]["vertical"]["levels"]
    assert levels[8:] == base and base[0] == 100


def _with_vertical(tmp_path, block):
    src = (CONFIGS / "arwen_global_gdas_t255_l127_24h.toml").read_text(encoding="utf-8")
    old = '[vertical]\ncoordinate = "gfs_l127"\n'
    assert old in src
    path = tmp_path / "cfg.toml"
    path.write_text(src.replace(old, "[vertical]\n" + block), encoding="utf-8")
    return path


def test_a_table_grid_refuses_a_restated_count_or_top(tmp_path):
    same = load_config(_with_vertical(tmp_path, 'coordinate = "gfs_l127"\nnlev = 127\n'))
    assert same.vertical.nlev == 127
    with pytest.raises(ValueError, match="published 127-level set"):
        load_config(_with_vertical(tmp_path, 'coordinate = "gfs_l127"\nnlev = 126\n'))
    with pytest.raises(ValueError, match="has its top at 0.999 Pa"):
        load_config(_with_vertical(tmp_path, 'coordinate = "gfs_l127"\np_top_pa = 100.0\n'))


def test_the_level_cap_is_the_radiation_column(tmp_path):
    # 114 under a 100 Pa lid still parses (128 = 114 + 14 cap layers above the lid); 120 does not.
    # The gfs_l127 top (0.999 Pa) is under the 1.005 Pa coefficient floor, so it takes no cap layer.
    ok = load_config(_with_vertical(tmp_path, 'coordinate = "ifs_class"\nnlev = 114\n'))
    assert ok.vertical.nlev == 114
    with pytest.raises(ValueError, match="need 134 RRTMGP layers"):
        load_config(_with_vertical(tmp_path, 'coordinate = "ifs_class"\nnlev = 120\n'))


@pytest.mark.parametrize("name", L127_DAYS)
def test_the_l127_days_absorb_in_ln_p_from_0_3_hpa(name):
    # The 0.5.0 default absorber starts at 5 hPa, measured under the 1 hPa lid; under the 0.01 hPa lid
    # the 127-level days start it at 0.3 hPa (measured against 1 hPa, docs/arwen-global-l127.md).
    cfg = load_config(CONFIGS / f"{name}.toml")
    assert cfg.sponge_absorber_ramp == "log_pressure"
    assert cfg.sponge_base_pa == 30.0


def test_the_tempo_edmf_adjoint_refuses_127_levels_by_name():
    from arwen_global.ad import _state as S

    cfg = load_config(CONFIGS / "arwen_global_gdas_t255_l127_tempo_edmf_24h.toml")
    with pytest.raises(S.Unsupported, match="TEMPO_NZ_MAX = 45"):
        S.check_supported(cfg)
    forty = load_config(CONFIGS / "arwen_global_gdas_t255_tempo_edmf_24h.toml")
    S.check_supported(forty)


def _runtime_with_tempo_area(bands):
    from types import SimpleNamespace

    from arwen_global.physics.native_runtime import NativePhysicsRuntime, _BandCache

    rt = NativePhysicsRuntime.__new__(NativePhysicsRuntime)
    rt._bands = {key: _BandCache() for key in bands}
    rt._band_key = bands[-1]
    rt._tempo_rt = SimpleNamespace(_work=object(), _cols=object())
    return rt


def test_tempo_s_work_area_is_handed_back_at_one_band_and_held_when_banded():
    """THE BREAKAGE: handed back after every band's call, TEMPO's 3,949,448,576-byte work area at
    127 levels was asked for whole again into a pool that had split the space; T383 L127
    tempo_edmf at the door's eight-band plan ran out of a 32 GB card after step 12."""
    one = _runtime_with_tempo_area([(0, 384)])
    one._tempo_area_after_call()
    assert one._tempo_rt._work is None and one._tempo_rt._cols is None

    banded = _runtime_with_tempo_area([(0, 72), (72, 144)])
    banded._tempo_area_after_call()
    assert banded._tempo_rt._work is not None and banded._tempo_rt._cols is not None


def _t383_l127_tempo_edmf(tmp_path):
    text = (CONFIGS / "arwen_global_gdas_t255_l127_tempo_edmf_24h.toml").read_text(encoding="utf-8")
    assert text.count("truncation = 255") == 1 and text.count("dx_m = 52100.0") == 1
    path = tmp_path / "t383_l127_tempo_edmf.toml"
    path.write_text(text.replace("truncation = 255", "truncation = 383")
                    .replace("dx_m = 52100.0", "dx_m = 34750.0"), encoding="utf-8")
    return load_config(path)


def _plan(cfg, free_gib):
    import dataclasses

    from arwen_global import sizing

    estimate = dataclasses.replace(sizing.estimate_global_memory(cfg), backend="cupy")
    return sizing.plan_run_memory(cfg, int(free_gib * 2**30), estimate)


def test_t383_l127_tempo_edmf_is_refused_on_a_32_gb_card_with_the_measured_number(tmp_path):
    """THE BREAKAGE: priced at 25.83 GiB of card, the door admitted it on a 32 GB card (30.90 GiB
    free) at eight bands, where it ran out after step 49 (held TEMPO area) or step 12 (handed back)."""
    cfg = _t383_l127_tempo_edmf(tmp_path)
    plan = _plan(cfg, 30.90)
    assert plan.bands is None
    assert "nothing fits" in plan.reason and "needs at least 32.10 GiB of card" in plan.reason
    roomy = _plan(cfg, 75.0)
    assert roomy.bands is not None and roomy.card_bytes >= 34_462_790_656


def test_the_floor_leaves_the_shipped_127_level_days_where_they_were():
    tempo = load_config(CONFIGS / "arwen_global_gdas_t255_l127_tempo_edmf_24h.toml")
    plan = _plan(tempo, 30.90)
    assert plan.bands == 1 and plan.spill_slices == ()
    t383 = load_config(CONFIGS / "arwen_global_gdas_t383_l127_24h.toml")
    plan = _plan(t383, 30.90)
    assert plan.bands == 4


def test_the_t383_tempo_edmf_row_is_refused_on_a_32_gb_card_and_plans_one_band_on_a_bigger_one():
    """The shipped row of the shape the scratch config above measured: refused where it ran out of
    card (32 GB), planned at one band with nothing parked where the card holds it."""
    cfg = load_config(CONFIGS / "arwen_global_gdas_t383_l127_tempo_edmf_24h.toml")
    assert (cfg.truncation, cfg.vertical.nlev) == (383, 127)
    assert cfg.semilag.extrapolation == "settls_departure"
    assert _plan(cfg, 30.90).bands is None
    roomy = _plan(cfg, 177.82)
    assert roomy.bands == 1 and roomy.spill_slices == () and roomy.card_bytes >= 34_462_790_656


def test_the_t574_row_is_the_gfs_class_grid_and_plans_one_band_on_a_card_that_holds_it():
    """T574 L127 tempo_edmf: 863 x 1726 x 127, priced by the sizer (extrapolated above T383) at one
    band on a card with 177.82 GiB free, refused on a 32 GB card."""
    from arwen_global import sizing

    cfg = load_config(CONFIGS / "arwen_global_gdas_t574_l127_tempo_edmf_24h.toml")
    assert sizing.grid_shape_of(cfg) == (863, 1726)
    assert cfg.vertical.nlev == 127 and cfg.analysis_mapping == "gdas-mesosphere"
    assert cfg.semilag.extrapolation == "settls_departure"
    assert _plan(cfg, 30.90).bands is None
    roomy = _plan(cfg, 177.82)
    assert roomy.bands == 1 and roomy.spill_slices == ()
    assert 100 * 2**30 < roomy.card_bytes < 177.82 * 2**30
