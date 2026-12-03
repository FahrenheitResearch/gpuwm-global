"""Where the coupled ocean's river water comes from (``[ocean] coupled_ocean_rivers``).

"routed" (the default) is the atmosphere's land outflow routed to the nearest ocean columns, with
gpuwm-ocean's own river table off, so a case built with ``gpuwm-ocean init --runoff`` does not
turn its rivers on by itself; "table" (experimental, opt-in) is that case's river table, with the
routed outflow not handed over, so the same water is not counted twice. On the CPU:

* the key: refused without the coupled mode, refused at any other value, refused under "table"
  for a case with no river table; the default joins no identity (every coupled hash written
  before the key stays), "table" joins it with the table's SHA-256;
* the doors: ``--coupled-ocean-rivers`` on the run door only, refused without a coupled ocean,
  and ``--coupled-ocean`` keeps a TOML's choice;
* what reaches gpuwm-ocean: ``runoff=False`` under "routed" when the package has rivers, nothing
  when it has none; the case's ``runoff.npz`` under "table", refused by name without rivers;
* the routed land outflow: handed over under "routed"; under "table" none of it is handed over
  and all of it is booked; the river date is the window's midpoint.
"""
from __future__ import annotations

from datetime import datetime, timezone
import sys
import types

import numpy as np
import pytest

from arwen_global.boundary_options import OceanOptions, parse_ocean


def _fake_ocean(monkeypatch):
    pkg = types.ModuleType("gpuwm_ocean")
    pkg.__path__ = []
    coupling = types.ModuleType("gpuwm_ocean.coupling")
    coupling.INTERFACE_VERSION = 1
    coupling.INTERFACE_REVISION = 2
    pkg.coupling = coupling
    monkeypatch.setitem(sys.modules, "gpuwm_ocean", pkg)
    monkeypatch.setitem(sys.modules, "gpuwm_ocean.coupling", coupling)


def _case(tmp_path, *, rivers=False, name="case"):
    case = tmp_path / name
    case.mkdir()
    (case / "grid.bin").write_bytes(b"RGRD0001 test grid")
    (case / "case.json").write_text('{"date": "2026-11-08", "res_deg": 1.0}')
    (case / "start.npz").write_bytes(b"test start")
    if rivers:
        (case / "runoff.npz").write_bytes(b"test river table")
    return case


def _parse(tmp_path, table):
    return parse_ocean(dict(table), None, source_dir=tmp_path, surface_series=None,
                       duration_s=86400.0, initial_mode="analysis", statics_source="real")


# -- the key ---------------------------------------------------------------------------------

def test_the_key_is_read_only_under_the_coupled_mode(tmp_path):
    with pytest.raises(ValueError, match='coupled_ocean_rivers is read only under \\[ocean\\] mode = "coupled_ocean"'):
        _parse(tmp_path, {"mode": "anomaly", "coupled_ocean_rivers": "table"})


def test_routed_is_the_default_and_joins_no_identity(tmp_path, monkeypatch):
    _fake_ocean(monkeypatch)
    case = _case(tmp_path, rivers=True)  # a case built with --runoff: the default still routes
    plain = _parse(tmp_path, {"mode": "coupled_ocean", "coupled_case": str(case)})
    stated = _parse(tmp_path, {"mode": "coupled_ocean", "coupled_case": str(case),
                               "coupled_ocean_rivers": "routed"})
    assert plain.coupled_ocean_rivers == stated.coupled_ocean_rivers == "routed"
    assert plain.identity == stated.identity
    assert not any("river" in key for key in plain.identity)
    assert plain.receipt()["coupled_ocean_rivers"] == "routed"


def test_table_joins_the_identity_with_its_table(tmp_path, monkeypatch):
    _fake_ocean(monkeypatch)
    case = _case(tmp_path, rivers=True)
    routed = _parse(tmp_path, {"mode": "coupled_ocean", "coupled_case": str(case)})
    table = _parse(tmp_path, {"mode": "coupled_ocean", "coupled_case": str(case),
                              "coupled_ocean_rivers": "TABLE"})
    assert table.coupled_ocean_rivers == "table"
    assert table.identity["coupled_ocean_rivers"] == "table"
    import hashlib
    assert table.identity["coupled_river_table_sha256"] == hashlib.sha256(b"test river table").hexdigest()
    assert table.identity != routed.identity
    assert table.receipt()["coupled_ocean_rivers"] == "table"


def test_table_is_refused_by_name_for_a_case_with_no_rivers(tmp_path, monkeypatch):
    _fake_ocean(monkeypatch)
    case = _case(tmp_path)
    with pytest.raises(FileNotFoundError, match="no runoff.npz.*--runoff dai2017"):
        _parse(tmp_path, {"mode": "coupled_ocean", "coupled_case": str(case),
                          "coupled_ocean_rivers": "table"})


def test_another_value_is_refused(tmp_path, monkeypatch):
    _fake_ocean(monkeypatch)
    with pytest.raises(ValueError, match="coupled_ocean_rivers must be one of routed, table"):
        _parse(tmp_path, {"mode": "coupled_ocean", "coupled_case": str(_case(tmp_path)),
                          "coupled_ocean_rivers": "both"})


# -- the doors -------------------------------------------------------------------------------

def test_the_switch_is_on_the_run_door_only():
    from arwen_global.cli import build_parser

    parser = build_parser()
    sub = next(a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction")
    for door, door_parser in sub.choices.items():
        flags = {s for a in door_parser._actions for s in a.option_strings}
        assert ("--coupled-ocean-rivers" in flags) == (door == "run"), door
    action = next(a for a in sub.choices["run"]._actions if "--coupled-ocean-rivers" in a.option_strings)
    assert tuple(action.choices) == ("routed", "table") and action.default is None
    assert "experimental" in action.help and "off by default" in action.help


def test_the_switch_needs_a_coupled_ocean_and_the_case_switch_keeps_the_tomls_choice(tmp_path, monkeypatch):
    from arwen_global.boundary_options import with_coupled_ocean, with_coupled_ocean_rivers

    _fake_ocean(monkeypatch)
    with pytest.raises(ValueError, match="read only with\\s+--coupled-ocean"):
        with_coupled_ocean_rivers(OceanOptions(), "table")
    case = _case(tmp_path, rivers=True)
    toml = _parse(tmp_path, {"mode": "coupled_ocean", "coupled_case": str(case),
                             "coupled_ocean_rivers": "table"})
    assert with_coupled_ocean(toml, case).coupled_ocean_rivers == "table"
    assert with_coupled_ocean(OceanOptions(), case).coupled_ocean_rivers == "routed"
    on = with_coupled_ocean_rivers(with_coupled_ocean(OceanOptions(), case), "table")
    assert on.identity["coupled_ocean_rivers"] == "table"
    assert with_coupled_ocean_rivers(on, "routed").identity == with_coupled_ocean(OceanOptions(), case).identity
    with pytest.raises(FileNotFoundError, match="no runoff.npz"):
        with_coupled_ocean_rivers(with_coupled_ocean(OceanOptions(), _case(tmp_path, name="dry")), "table")


# -- what reaches gpuwm-ocean -----------------------------------------------------------------

class _WithRivers:
    def __init__(self, grid, mesh, remap, *, dt=1800.0, runoff=None, runoff_date=None):
        pass


class _WithoutRivers:
    def __init__(self, grid, mesh, remap, *, dt=1800.0):
        pass


def test_routed_turns_the_oceans_rivers_off(tmp_path):
    """Before this key a case built with --runoff turned the ocean's rivers on by itself (the
    package's default is "as the case was built"), and the routed land outflow came on top."""
    from arwen_global.ocean_coupled.coupler import river_kwargs

    case = _case(tmp_path, rivers=True)
    assert river_kwargs(_WithRivers, "routed", case) == {"runoff": False}
    assert river_kwargs(_WithoutRivers, "routed", case) == {}  # no rivers to turn off


def test_table_hands_the_case_table_and_is_refused_without_rivers(tmp_path):
    from arwen_global.ocean_coupled.coupler import river_kwargs

    case = _case(tmp_path, rivers=True)
    assert river_kwargs(_WithRivers, "table", case) == {"runoff": str(case / "runoff.npz")}
    with pytest.raises(ValueError, match='coupled_ocean_rivers = "table" needs a gpuwm-ocean with river runoff'):
        river_kwargs(_WithoutRivers, "table", case)
    with pytest.raises(ValueError, match='must be "routed" or "table"'):
        river_kwargs(_WithRivers, "case", case)


# -- the routed land outflow -----------------------------------------------------------------

def _provider(rivers_table: bool):
    """The coupler's land-outflow step alone, on the CPU: a 6 x 8 grid with its left half land."""
    from arwen_global.ocean_coupled.coupler import CoupledOceanIceProvider

    p = object.__new__(CoupledOceanIceProvider)
    p.latitude_deg = np.linspace(-75.0, 75.0, 6)
    p.longitude_deg = np.arange(8) * 45.0
    p.shape = (6, 8)
    owned = np.zeros(p.shape, dtype=bool)
    owned[:, 4:] = True
    p.owned = owned
    p.area_a = np.cos(np.deg2rad(p.latitude_deg))[:, None] * np.ones((1, 8)) * 1.0e10
    p._route_land_to_ocean = None
    p._device = {}
    p.rivers_table = rivers_table
    return p


class _Physics:
    def __init__(self, arrays):
        self.arrays = arrays


def _outflow_step(p):
    from arwen_global.ocean_coupled.coupler import NOT_ROUTED, OUTFLOW, PREFIX

    rng = np.random.default_rng(3)
    before = np.zeros(p.shape)
    now = np.where(p.owned, 0.0, rng.uniform(0.0, 2.0, p.shape))  # kg/m2 over the step, on land
    physics = _Physics({OUTFLOW: now, PREFIX + "prev_outflow": before})
    if p.rivers_table:
        physics.arrays[PREFIX + NOT_ROUTED] = np.zeros(p.shape)

    def plane(name, default=0.0):
        return np.asarray(physics.arrays[name], dtype=np.float64) if name in physics.arrays \
            else np.full(p.shape, default)

    handed = p._land_outflow(physics, plane, np)
    land_kg = float((now * p.area_a).sum())
    return physics, handed, land_kg


def test_routed_hands_the_land_outflow_to_the_ocean_columns():
    from arwen_global.ocean_coupled.coupler import NOT_ROUTED, OUTFLOW, PREFIX

    p = _provider(False)
    physics, handed, land_kg = _outflow_step(p)
    assert land_kg > 0.0
    assert np.all(handed[~p.owned] == 0.0)
    assert float((handed * p.area_a).sum()) == pytest.approx(land_kg, rel=1e-12)
    assert PREFIX + NOT_ROUTED not in physics.arrays
    np.testing.assert_array_equal(physics.arrays[PREFIX + "prev_outflow"], physics.arrays[OUTFLOW])


def test_table_hands_none_of_it_over_and_books_all_of_it():
    from arwen_global.ocean_coupled.coupler import NOT_ROUTED, OUTFLOW, PREFIX

    p = _provider(True)
    physics, handed, land_kg = _outflow_step(p)
    assert np.all(handed == 0.0)
    booked = float((physics.arrays[PREFIX + NOT_ROUTED] * p.area_a).sum())
    assert booked == pytest.approx(land_kg, rel=1e-12)
    np.testing.assert_array_equal(physics.arrays[PREFIX + "prev_outflow"], physics.arrays[OUTFLOW])


def test_table_carries_its_book_in_the_checkpoint_and_routed_carries_nothing_new():
    from arwen_global.ocean_coupled.coupler import ACCUMULATORS, NOT_ROUTED

    assert _provider(False)._accumulators() == ACCUMULATORS
    assert _provider(True)._accumulators() == ACCUMULATORS + (NOT_ROUTED,)


def test_the_river_date_is_the_windows_midpoint():
    p = _provider(True)
    p.start = datetime(2026, 11, 8, tzinfo=timezone.utc)
    seen = []
    p.model = types.SimpleNamespace(set_date=seen.append)
    when = p._set_river_date(86400.0 + 1800.0, 1800.0)
    assert seen == [when] and when == datetime(2026, 11, 9, 0, 15, tzinfo=timezone.utc)
