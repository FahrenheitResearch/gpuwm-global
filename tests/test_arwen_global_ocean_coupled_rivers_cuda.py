"""The coupled ocean's river choice on a card (``[ocean] coupled_ocean_rivers``; needs gpuwm-ocean
with river runoff and its remap program). The stand-in atmosphere and the idealized 5-degree
ocean of tests/test_arwen_global_ocean_coupled_cuda.py, with a river table on that grid:

* "table": each window books the ocean's rivers (volume, mass, heat at the top level's
  temperature) and hands over none of the routed land outflow; the outflow it leaves out is the
  water "routed" hands over on the same atmosphere, so the water is counted once; the ocean's
  volume change is its surface fresh water plus the rivers; the river date is each window's
  midpoint;
* "table": a restart inside a window reproduces the straight run byte for byte;
* "routed" on a case that carries a river table: the ocean's rivers stay off.

The CPU half is tests/test_arwen_global_ocean_coupled_rivers.py."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from arwen_global.boundary_options import OceanOptions
from test_arwen_global_ocean_coupled import _case
from test_arwen_global_ocean_coupled_cuda import DT, START, _atmosphere, _cold, _grid, _march, _ocean_or_skip, _state

RIVER_M_S = 2.0e-6


def _rivers_or_skip():
    _ocean_or_skip()
    import inspect

    from gpuwm_ocean.model import CoupledOceanIce

    if "runoff" not in inspect.signature(CoupledOceanIce.__init__).parameters:
        pytest.skip("gpuwm-ocean without river runoff")


def _river_table(case):
    """A river table on the idealized 5-degree grid: every wet cell from 10 to 20 N, a seasonal
    cycle, written as gpuwm-ocean's ``init --runoff`` writes ``runoff.npz``."""
    from gpuwm_ocean import grid as G

    ny, nx, nz, _level = G.GRIDS["idealized-5deg"]
    g = G.idealized(ny, nx, nz)
    f = np.asarray(g["f_cor"], dtype=np.float64)
    lat = np.degrees(np.arcsin(np.clip(f / (2.0 * 7.2921e-5), -1.0, 1.0)))
    lat = (lat.reshape(-1)[:, None] if lat.size == ny else lat.reshape(ny, -1)[:, :1]) + np.zeros((1, nx))
    band = (lat > 10.0) & (lat < 20.0) & (np.asarray(g["mask_t"]) > 0.5)
    month = 1.0 + 0.5 * np.cos(2.0 * np.pi * (np.arange(12) - 10) / 12.0)
    monthly = month[:, None, None] * np.where(band, RIVER_M_S, 0.0)[None]
    np.savez(case / "runoff.npz", monthly=monthly, table="test-band")
    return monthly


def _provider(tmp_path, monkeypatch, grid, rivers, *, name="case"):
    from gpuwm_ocean.model import CoupledOceanIce

    from arwen_global.boundary_options import with_coupled_ocean
    from arwen_global.ocean_coupled.coupler import CoupledOceanIceProvider

    data = tmp_path / "ocean-data"

    def idealized(case_dir, **kw):
        return CoupledOceanIce.idealized("idealized-5deg", data_dir=data, **kw)

    monkeypatch.setattr(CoupledOceanIce, "real", staticmethod(idealized))
    root = tmp_path / name
    root.mkdir(exist_ok=True)
    case = root / "case"
    if not case.exists():
        _case(root)
        _river_table(case)
    options = with_coupled_ocean(OceanOptions(), case, interval_s=1800.0, dt_ocn_s=1800.0, rivers=rivers)
    return CoupledOceanIceProvider(options, grid, start_time=START, cold_surface=_cold(grid),
                                   physics_mode="arwen-native")


def _run(provider, grid, steps=6):
    state = _state(grid)
    _atmosphere(state, grid, 0.0)
    provider.initialize(state)
    _march(provider, state, grid, steps)
    return state


@pytest.mark.gpu
def test_table_books_the_rivers_and_counts_the_land_water_once(tmp_path, monkeypatch):
    _rivers_or_skip()
    from gpuwm_ocean import grid as G

    grid = _grid()
    table = _provider(tmp_path, monkeypatch, grid, "table")
    assert table.model.runoff_on and table.rivers_table
    _run(table, grid)
    routed = _provider(tmp_path, monkeypatch, grid, "routed", name="routed")
    assert not routed.model.runoff_on  # the case carries a table; "routed" keeps it off
    _run(routed, grid)
    assert [b["time_s"] for b in table.books] == [1800.0, 3600.0]
    area = table.model.geo["area_t"].get()
    for b, r in zip(table.books, routed.books):
        assert b["finite"] and b["rivers"] == "table" and "rivers" not in r
        # none of the routed outflow is handed over; all of it is booked, and it is the water
        # "routed" hands over on the same atmosphere
        assert b["runoff_kg"] == 0.0
        assert r["runoff_kg"] > 0.0
        assert b["land_outflow_not_routed_kg"] == pytest.approx(r["runoff_kg"], rel=1e-12)
        # the rivers at the window's midpoint date
        mid = START + timedelta(seconds=b["time_s"] - 0.5 * b["window_s"])
        assert b["rivers_date"] == mid.isoformat()
        from gpuwm_ocean import rivers as RV

        monthly = np.load(table.case_dir / "runoff.npz")["monthly"]
        expect = float((RV.at_date(monthly, mid) * table.model.grid["mask_t"] * area).sum())
        assert b["rivers_m3_s"] == pytest.approx(expect, rel=1e-12) and expect > 0.0
        assert b["rivers_kg"] == pytest.approx(G.RHO0 * expect * 1800.0, rel=1e-12)
        assert b["rivers_heat_j"] > 0.0
        # the ocean's volume change is its surface fresh water plus the rivers
        assert abs(b["ocean_volume_residual_m3"]) <= 1e-9 * abs(b["ocean_volume_in_m3"]), b
        assert np.isfinite(b["ocean_heat_closure_with_rivers_rel"])
    receipt = table.receipt()
    assert receipt["rivers"] == "table" and receipt["river_table_sha256"]
    assert table.identity_block()["rivers"] == "table"
    assert "rivers" not in routed.identity_block() and routed.receipt()["rivers"] == "routed"
    assert table.stats["land_outflow_not_routed_kg"] == pytest.approx(
        sum(b["land_outflow_not_routed_kg"] for b in table.books), rel=1e-12)


@pytest.mark.gpu
def test_table_restart_inside_a_window_reproduces_the_straight_run(tmp_path, monkeypatch):
    _rivers_or_skip()
    import cupy as cp

    grid = _grid()
    straight = _provider(tmp_path, monkeypatch, grid, "table")
    state = _state(grid)
    _atmosphere(state, grid, 0.0)
    straight.initialize(state)
    _march(straight, state, grid, 4)  # 600 s into the second window
    host = {k: cp.asnumpy(v) for k, v in state.physics_state.arrays.items()}
    meta = {k: dict(v) if isinstance(v, dict) else v for k, v in state.physics_state.metadata.items()}
    _march(straight, state, grid, 2, start=5)

    resumed = _provider(tmp_path, monkeypatch, grid, "table")
    state2 = _state(grid, {k: cp.asarray(v) for k, v in host.items()}, meta)
    state2.time_s = 4 * DT
    resumed.check_state(state2, "the restart")
    _march(resumed, state2, grid, 2, start=5)
    a, b = state.physics_state.arrays, state2.physics_state.arrays
    assert a.keys() == b.keys()
    assert "ocean_coupled_acc_outflow_not_routed_kg_m2" in a
    for name in a:
        assert cp.asnumpy(a[name]).tobytes() == cp.asnumpy(b[name]).tobytes(), name
    assert straight.books[-1] == resumed.books[-1]
