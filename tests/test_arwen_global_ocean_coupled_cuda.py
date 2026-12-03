"""The coupled ocean on a card ([ocean] mode = "coupled_ocean"; needs gpuwm-ocean and its
remap program).  The atmosphere's side of the coupling is driven here by a stand-in
atmosphere state on a T21 Gaussian grid (the planes the arwen-native physics writes,
analytic in latitude and time), with gpuwm-ocean's idealized 5-degree ocean (its analytic
start) in place of a real-Earth case:

* a short coupled run: two windows, each closing its books (the interface's remap, both ways,
  for heat, freshwater and salt, to float64 rounding), the ocean moved and finite;
* a restart inside a window, from host copies of the physics namespace, reproduces the
  straight run byte for byte;
* a physics that writes no surface fluxes is refused by name at its first step;
* a restart off an ice-record boundary does not re-apply the record (the surface carries it);
* a non-finite or impossible ocean is stopped before the atmosphere sees it; an ocean step over
  the grid's step limit, a case of another start day and a physics without the air state are
  refused by name; the land's runoff routing keeps its mass.

The whole model through the run door is measured at T127 and T255 with real GDAS starts and
real-Earth oceans (tools/arwen_global_coupled_ocean_books.py reads a run's books).  The CPU half is
tests/test_arwen_global_ocean_coupled.py."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from arwen_global.boundary_options import OceanOptions
from test_arwen_global_ocean_coupled import _case

START = datetime(2026, 11, 8, tzinfo=timezone.utc)
DT = 600.0


def _ocean_or_skip():
    pytest.importorskip("cupy")
    coupling = pytest.importorskip("gpuwm_ocean.coupling")
    if getattr(coupling, "INTERFACE_REVISION", 0) < 2:
        pytest.skip("gpuwm-ocean older than coupling interface revision 1")
    from gpuwm_ocean import remap as R

    try:
        R.program("gpuwm-ocean-remap")
    except FileNotFoundError:
        pytest.skip("gpuwm-ocean-remap is not built")
    import cupy

    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001
        pytest.skip("no CUDA card")


def _grid():
    from arwen_global.spectral.grid import GaussianGrid

    return GaussianGrid.create(21, dealias_factor=1.5)


def _provider(tmp_path, monkeypatch, grid, *, interval_s=1800.0, dt_ocn_s=1800.0):
    from gpuwm_ocean.model import CoupledOceanIce

    from arwen_global.boundary_options import with_coupled_ocean
    from arwen_global.ocean_coupled.coupler import CoupledOceanIceProvider

    data = tmp_path / "ocean-data"

    def idealized(case_dir, **kw):
        return CoupledOceanIce.idealized("idealized-5deg", data_dir=data, **kw)

    monkeypatch.setattr(CoupledOceanIce, "real", staticmethod(idealized))
    case = tmp_path / "case"
    if not case.exists():
        _case(tmp_path)
    options = with_coupled_ocean(OceanOptions(), case, interval_s=interval_s, dt_ocn_s=dt_ocn_s)
    return CoupledOceanIceProvider(options, grid, start_time=START, cold_surface=_cold(grid),
                                   physics_mode="arwen-native")


def _cold(grid) -> dict:
    lat = np.asarray(grid.latitude_deg)[:, None] + np.zeros((1, int(grid.nlon)))
    lon = np.zeros((int(grid.nlat), 1)) + np.asarray(grid.longitude_deg)[None, :]
    land = (((lon > 250.0) & (lon < 300.0) & (np.abs(lat) < 50.0)) | (lat < -75.0)).astype(np.float64)
    ice = np.where(np.abs(lat) > 70.0, 1.0, 0.0) * (1.0 - land)
    return {"temperature_k": 300.0 - 40.0 * np.sin(np.radians(lat)) ** 2, "land_fraction": land,
            "lake_fraction": np.zeros_like(land), "sea_ice_fraction": ice,
            "sea_ice_thickness_m": ice}


def _state(grid, physics=None, metadata=None):
    import cupy as cp

    cold = _cold(grid)
    surface = SimpleNamespace(**{k: cp.asarray(v, dtype=cp.float32) for k, v in cold.items()},
                              albedo=cp.full(cold["land_fraction"].shape, 0.07, dtype=cp.float32),
                              emissivity=cp.full(cold["land_fraction"].shape, 0.98, dtype=cp.float32))
    return SimpleNamespace(surface=surface, time_s=0.0,
                           physics_state=SimpleNamespace(arrays=physics if physics is not None else {},
                                                         metadata=metadata if metadata is not None else {}))


def _atmosphere(state, grid, t):
    """The planes the arwen-native physics writes, analytic in latitude and time."""
    import cupy as cp

    lat = cp.asarray(np.radians(np.asarray(grid.latitude_deg)))[:, None] + cp.zeros((1, int(grid.nlon)))
    day = 2.0 * np.pi * t / 86400.0
    a = state.physics_state.arrays
    a["swdown"] = cp.maximum(0.0, 900.0 * cp.cos(lat) * np.cos(day)).astype(cp.float32)
    a["glw"] = (300.0 + 80.0 * cp.cos(lat)).astype(cp.float32)
    a["hfx"] = (10.0 + 5.0 * cp.sin(3.0 * lat)).astype(cp.float32)
    a["qfx"] = (3.0e-5 * cp.cos(lat) ** 2).astype(cp.float32)
    a["t2"] = (300.0 - 40.0 * cp.sin(lat) ** 2).astype(cp.float32)
    a["q2"] = (0.015 * cp.cos(lat) ** 2 + 1.0e-3).astype(cp.float32)
    a["u10"] = (-6.0 * cp.cos(3.0 * lat)).astype(cp.float32)
    a["v10"] = (1.5 * cp.sin(2.0 * lat)).astype(cp.float32)
    a["pbl_surface_stress_n_m2"] = (0.08 * cp.cos(lat) ** 2 + 0.01).astype(cp.float32)
    a["psfc"] = (101000.0 + 800.0 * cp.cos(2.0 * lat)).astype(cp.float32)
    a["rainnc"] = (1.0e-4 * t * cp.cos(lat) ** 2).astype(cp.float32)
    a["rainc"] = (5.0e-5 * t * cp.exp(-(lat / 0.2) ** 2)).astype(cp.float32)
    if t > 0.0:
        # the land's running outflow appears only after the first step, already large
        a["water_outflow_kg_m2"] = (1000.0 + 1.0e-3 * t / DT + 0.0 * lat).astype(cp.float32)
    state.time_s = float(t)


def _march(provider, state, grid, steps, start=1):
    for k in range(start, start + steps):
        _atmosphere(state, grid, k * DT)
        provider.advance(state)


@pytest.mark.gpu
def test_a_short_coupled_run_and_its_books(tmp_path, monkeypatch):
    _ocean_or_skip()
    grid = _grid()
    provider = _provider(tmp_path, monkeypatch, grid)
    state = _state(grid)
    _atmosphere(state, grid, 0.0)
    provider.initialize(state)
    t0 = state.physics_state.arrays["ocean_coupled_state__ocean__T"].copy()
    _march(provider, state, grid, 6)  # 3,600 s: windows end at 1,800 and 3,600 s
    assert [b["time_s"] for b in provider.books] == [1800.0, 3600.0]
    for b in provider.books:
        assert b["finite"], b
        assert max(b["interface_air_to_ocean_rel"].values()) <= 1e-13, b
        assert max(b["interface_ocean_to_air_rel"].values()) <= 1e-13, b
        assert b["ice_water_closure_rel"] <= 1e-12, b
        assert "over_ice_heat_mismatch_w_m2" in b
    t1 = state.physics_state.arrays["ocean_coupled_state__ocean__T"]
    assert t1.dtype == np.float64 and t1.ndim == 3 and not bool((t1 == t0).all())
    sst = state.physics_state.arrays["ocean_coupled_sst_atm"]
    owned = provider.owned
    assert bool((sst.get()[owned] > 260.0).all()) and bool((sst.get()[owned] < 310.0).all())
    assert provider.stats["planes_missing"] == []
    # every ocean column the ocean grid touches is the ocean's, the partly covered coast too
    partial = provider.owned & (provider.coverage < 0.5)
    assert bool(partial.any())
    assert not bool((provider.ocean & provider.wet_air & ~provider.owned).any())
    # the outflow's start value is not handed over as runoff: only its two later increments
    land_area = float((provider.area_a * ~provider.owned).sum())
    assert 0.0 < provider.books[0]["runoff_kg"] <= 2.5e-3 * land_area, provider.books[0]["runoff_kg"]
    # the ocean's z* heat moves with what it took (not a closure gate: frazil and the ice)
    assert all(np.isfinite(b["ocean_heat_closure_rel"]) for b in provider.books)
    receipt = provider.receipt()
    assert receipt["ocean_interface"][0] == 1 and len(receipt["books"]) == 2


@pytest.mark.gpu
def test_a_restart_inside_a_window_reproduces_the_straight_run(tmp_path, monkeypatch):
    _ocean_or_skip()
    import cupy as cp

    grid = _grid()
    straight = _provider(tmp_path, monkeypatch, grid)
    state = _state(grid)
    _atmosphere(state, grid, 0.0)
    straight.initialize(state)
    _march(straight, state, grid, 4)  # t = 2,400 s: 600 s into the second window
    host = {k: cp.asnumpy(v) for k, v in state.physics_state.arrays.items()}
    meta = {k: dict(v) if isinstance(v, dict) else v for k, v in state.physics_state.metadata.items()}
    _march(straight, state, grid, 2, start=5)

    resumed = _provider(tmp_path, monkeypatch, grid)
    state2 = _state(grid, {k: cp.asarray(v) for k, v in host.items()}, meta)
    state2.time_s = 4 * DT
    resumed.check_state(state2, "the restart")
    _march(resumed, state2, grid, 2, start=5)
    a, b = state.physics_state.arrays, state2.physics_state.arrays
    assert a.keys() == b.keys()
    for name in a:
        assert cp.asnumpy(a[name]).tobytes() == cp.asnumpy(b[name]).tobytes(), name
    assert state.physics_state.metadata == state2.physics_state.metadata


@pytest.mark.gpu
def test_a_physics_without_surface_fluxes_is_refused_by_name(tmp_path, monkeypatch):
    _ocean_or_skip()
    grid = _grid()
    provider = _provider(tmp_path, monkeypatch, grid)
    state = _state(grid)
    _atmosphere(state, grid, 0.0)
    provider.initialize(state)
    _atmosphere(state, grid, DT)
    for name in ("swdown", "hfx"):
        del state.physics_state.arrays[name]
    with pytest.raises(ValueError, match="writes no swdown, hfx"):
        provider.advance(state)


def _get(xp, surface, name):
    return getattr(surface, name)


@pytest.mark.gpu
def test_a_restart_does_not_reapply_an_ice_record_already_written(tmp_path, monkeypatch):
    _ocean_or_skip()
    import cupy as cp

    grid = _grid()
    straight = _provider(tmp_path, monkeypatch, grid)
    state = _state(grid)
    _atmosphere(state, grid, 0.0)
    straight.initialize(state)
    frac, thick, cols = straight.ice_record(0, cp, state.surface, _get)
    assert frac is not None and cols is not None
    _march(straight, state, grid, 4)  # 2,400 s: inside record 0, after a coupling moved the ice
    host = {k: cp.asnumpy(v) for k, v in state.physics_state.arrays.items()}
    meta = {k: dict(v) if isinstance(v, dict) else v for k, v in state.physics_state.metadata.items()}
    assert meta["ocean_coupled"]["ice_record"] == 0
    resumed = _provider(tmp_path, monkeypatch, grid)
    state2 = _state(grid, {k: cp.asarray(v) for k, v in host.items()}, meta)
    state2.time_s = 4 * DT
    resumed.check_state(state2, "the restart")
    assert resumed.ice_record(0, cp, state2.surface, _get) == (None, None, None)
    frac1, _thick1, cols1 = resumed.ice_record(1, cp, state2.surface, _get)
    assert frac1 is not None and cols1 is not None
    assert state2.physics_state.metadata["ocean_coupled"]["ice_record"] == 1


@pytest.mark.gpu
@pytest.mark.parametrize("poison", ["nan", "hot"])
def test_a_blown_up_ocean_is_stopped_before_the_atmosphere_sees_it(tmp_path, monkeypatch, poison):
    _ocean_or_skip()
    grid = _grid()
    provider = _provider(tmp_path, monkeypatch, grid)
    state = _state(grid)
    _atmosphere(state, grid, 0.0)
    provider.initialize(state)
    t = state.physics_state.arrays["ocean_coupled_state__ocean__T"]
    wet = provider.model.geo["mask_t"] > 0.0
    import cupy as cp

    j, i = (int(v) for v in cp.argwhere(wet)[len(cp.argwhere(wet)) // 2])
    t[0, j, i] = float("nan") if poison == "nan" else 80.0
    sst_before = state.physics_state.arrays["ocean_coupled_sst_atm"].copy()
    match = "non-finite" if poison == "nan" else "top-level temperature reached"
    with pytest.raises(FloatingPointError, match=match):
        _march(provider, state, grid, 3)
    after = state.physics_state.arrays["ocean_coupled_sst_atm"]
    assert after.tobytes() == sst_before.tobytes()


@pytest.mark.gpu
def test_an_ocean_step_over_the_grids_limit_is_refused_by_name(tmp_path, monkeypatch):
    _ocean_or_skip()
    with pytest.raises(ValueError, match="step limit of .* coupled_dt_ocn_s = .* fits this window"):
        _provider(tmp_path, monkeypatch, _grid(), interval_s=86400.0, dt_ocn_s=43200.0)


@pytest.mark.gpu
@pytest.mark.parametrize("ocean_grid", ["idealized-5deg", "idealized-1deg"])
def test_the_polar_filter_changes_nothing_where_it_does_not_act(tmp_path, monkeypatch, ocean_grid):
    """gpuwm-ocean's high-latitude polar filter acts only on rows narrower than its width; on
    the 5 and 1 degree grids no row is, so a coupled run with the filter as shipped equals one
    with it forced off, byte for byte, and the step limit is the narrowest cell's."""
    _ocean_or_skip()
    import cupy as cp
    from gpuwm_ocean.model import CoupledOceanIce

    from arwen_global.boundary_options import with_coupled_ocean
    from arwen_global.ocean_coupled.coupler import CoupledOceanIceProvider

    grid = _grid()
    _case(tmp_path)
    finals = []
    for forced_off in (False, True):
        def idealized(case_dir, **kw):
            if forced_off:
                kw["polar_filter_dx_m"] = 0.0
            return CoupledOceanIce.idealized(ocean_grid, data_dir=tmp_path / "ocean-data", **kw)

        monkeypatch.setattr(CoupledOceanIce, "real", staticmethod(idealized))
        options = with_coupled_ocean(OceanOptions(), tmp_path / "case", interval_s=1800.0, dt_ocn_s=1800.0)
        provider = CoupledOceanIceProvider(options, grid, start_time=START, cold_surface=_cold(grid),
                                           physics_mode="arwen-native")
        assert provider.model.polar_filter_passes == 0
        assert provider.dx_eff_min_m == provider.dx_min_m
        state = _state(grid)
        _atmosphere(state, grid, 0.0)
        provider.initialize(state)
        _march(provider, state, grid, 6)
        finals.append({k: cp.asnumpy(v).tobytes() for k, v in state.physics_state.arrays.items()})
    assert finals[0].keys() == finals[1].keys()
    assert [k for k in finals[0] if finals[0][k] != finals[1][k]] == []


@pytest.mark.gpu
def test_a_case_of_another_start_day_is_refused_by_name(tmp_path, monkeypatch):
    _ocean_or_skip()
    _case(tmp_path)
    (tmp_path / "case" / "case.json").write_text('{"date": "2026-11-09"}')
    with pytest.raises(ValueError, match="starts on 2026-11-09 and the atmosphere on 2026-11-08"):
        _provider(tmp_path, monkeypatch, _grid())


@pytest.mark.gpu
def test_a_physics_without_the_air_state_is_refused_by_name(tmp_path, monkeypatch):
    _ocean_or_skip()
    grid = _grid()
    provider = _provider(tmp_path, monkeypatch, grid)
    state = _state(grid)
    _atmosphere(state, grid, 0.0)
    provider.initialize(state)
    _atmosphere(state, grid, DT)
    del state.physics_state.arrays["t2"]
    with pytest.raises(ValueError, match="writes no t2/t2m"):
        provider.advance(state)


@pytest.mark.gpu
def test_the_runoff_routing_keeps_the_lands_mass(tmp_path, monkeypatch):
    _ocean_or_skip()
    import cupy as cp

    grid = _grid()
    provider = _provider(tmp_path, monkeypatch, grid)
    rng = np.random.default_rng(3)
    out = rng.uniform(-0.1, 1.0, provider.shape)
    routed = cp.asnumpy(provider._route_runoff(cp.asarray(out), cp))
    again = cp.asnumpy(provider._route_runoff(cp.asarray(out), cp))
    assert routed.tobytes() == again.tobytes()  # a fixed summation order: repeats to the byte
    host = provider._route_runoff(out, np)
    np.testing.assert_allclose(routed, host, rtol=1e-12, atol=0.0)
    land = ~provider.owned
    given = float((np.maximum(out, 0.0) * provider.area_a * land).sum())
    got = float((routed * provider.area_a).sum())
    assert abs(got - given) <= 1e-12 * given
    assert float(np.abs(routed[land]).max()) == 0.0


def _with_soil(state, grid):
    """The four-layer soil / sea-ice column the native surface carries (the coupler reads its
    top layer every step and writes the ice's layers back each window)."""
    import cupy as cp

    lat = np.asarray(grid.latitude_deg)[:, None] + np.zeros((1, int(grid.nlon)))
    column = np.stack([265.0 - 10.0 * np.sin(np.radians(lat)) ** 2 + 2.0 * k for k in range(4)])
    state.surface.soil_temperature_k = cp.asarray(column, dtype=cp.float32)
    state.physics_state.arrays["noah_tslb"] = cp.asarray(column, dtype=cp.float32)
    state.physics_state.arrays["noah_snowh"] = cp.asarray(0.05 + 0.0 * lat, dtype=cp.float32)
    return state


@pytest.mark.gpu
def test_a_coupled_run_on_a_state_the_host_tier_holds_is_the_resident_run(tmp_path, monkeypatch):
    """``--host-spill``: the surface and the physics namespace parked in pinned host memory
    before the coupler first touches them (a run whose plan spills from the start, and a
    fallback that resumes on the host tier).  The coupler reads every parked plane through
    the tier and writes the sea-ice column, skin and Noah layers back through it; two
    windows later every plane is the resident run's bytes.  MEASURED before the fix, T127
    tempo_edmf coupled to the 0.25 degree ocean on a 16 GB card: the first step after the
    fallback stopped on ``'SpilledArray' object is not subscriptable``."""
    _ocean_or_skip()
    import cupy as cp

    from arwen_global.spill import HostTier, spilled

    grid = _grid()
    runs = {}
    for parked in (False, True):
        provider = _provider(tmp_path, monkeypatch, grid)
        state = _with_soil(_state(grid), grid)
        _atmosphere(state, grid, 0.0)
        if parked:
            tier = HostTier(cp)
            for name in list(vars(state.surface)):
                setattr(state.surface, name, tier.park(f"surface__{name}", getattr(state.surface, name)))
            state.physics_state.arrays = tier.hold("physics", state.physics_state.arrays)
        provider.initialize(state)
        _march(provider, state, grid, 6)  # windows end at 1,800 and 3,600 s
        if parked:
            assert spilled(state.surface.soil_temperature_k) and spilled(state.surface.temperature_k)
            assert spilled(state.physics_state.arrays["noah_tslb"])
            tier.synchronize()
        planes = {f"surface__{k}": np.array(np.asarray(v) if spilled(v) else cp.asnumpy(v), copy=True)
                  for k, v in vars(state.surface).items()}
        planes.update({f"physics__{k}": np.array(np.asarray(v) if spilled(v) else cp.asnumpy(v), copy=True)
                       for k, v in state.physics_state.arrays.items()})
        runs[parked] = (planes, [dict(b) for b in provider.books], state.physics_state.metadata)
    (a, books_a, meta_a), (b, books_b, meta_b) = runs[False], runs[True]
    assert [x["time_s"] for x in books_a] == [1800.0, 3600.0]
    assert a.keys() == b.keys()
    differing = sorted(k for k in a if a[k].dtype != b[k].dtype or a[k].tobytes() != b[k].tobytes())
    assert not differing, differing
    assert books_a == books_b
    assert meta_a == meta_b
