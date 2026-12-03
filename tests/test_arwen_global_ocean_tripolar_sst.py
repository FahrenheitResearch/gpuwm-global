"""The tripolar ocean-only run's surface temperature (fix/050-q025-sst-hotspot).

On the GFSv17-class 1/4 degree run from 2026-10-20 the hottest sea surface
climbed from 32.39 to 38.10 C in 9 days.  Two causes, each tested here on the
CPU on a small tripolar grid:

* the run applied GODAS's THFLX, which is NCEP R2's flux plus GODAS's own
  relaxation of its top level to observed SST, without that relaxation, so a
  thin, calm column under a large flux into the sea heated without bound;
* the forcing was filled over GODAS's land (its shelves and shallow seas),
  so the Java Sea took the Indian Ocean's flux and temperature from beyond
  Java.
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np

from arwen_global.ocean_dyn import driver
from arwen_global.ocean_dyn import tripolar_case as tc
from arwen_global.ocean_dyn.grid import write_npz
from arwen_global.ocean_dyn.init import SCHEMA
from arwen_global.ocean_dyn.tripolar import idealized_tripolar, level_edges_gfsv17


def _grid(depth=500.0):
    edges = level_edges_gfsv17(nlev=12, bottom_m=500.0)
    return idealized_tripolar(nx=48, ny_south=4, ny_merc=12, ny_bipolar=10, nz=12,
                              depth_m=depth, z_edges_m=edges)


def _godas_source(wall_lon, land_east_deg=45.0, band=(-25.0, 25.0)):
    """A GODAS-like source on 1 x 1 degree: 300 W m-2 and 25 C west of the
    wall, 50 W m-2 and 30 C east of it; land (NaN) over the wall and a sea
    east of it between ``band`` latitudes (GODAS holding a shelf as land)."""
    lats = np.arange(-77.5, 65.0, 1.0)
    lons = np.arange(0.5, 360.0, 1.0)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    west = ((lo - wall_lon) % 360.0) > 180.0
    q = np.where(west, 300.0, 50.0)
    sst = np.where(west, 25.0, 30.0)
    rel = (lo - wall_lon) % 360.0
    land = (la > band[0]) & (la < band[1]) & ((rel < land_east_deg) | (rel > 356.0))
    nan = np.where(land, np.nan, 1.0)
    acc = {"THFLX": q * nan, "UFLX": 0.0 * nan, "VFLX": 0.0 * nan, "SLTFL": 0.0 * nan,
           "POT": (sst * nan)[None]}
    return acc, {"lats": lats, "lons": lons}


def test_forcing_comes_through_the_sea_not_over_godas_land(monkeypatch):
    grid0 = _grid()
    lon = grid0.lon_t2 % 360.0
    i_wall = 10
    wall_lon = float(lon[0, i_wall])
    # 7.5 degree columns; the model's land wall: two columns from the south edge to 40N, the basins joined further north
    H = np.full((grid0.ny, grid0.nx), 500.0)
    H[(grid0.lat_t2 < 40.0) & np.isin(np.arange(grid0.nx)[None, :], [i_wall, i_wall + 1])] = 0.0
    grid = _grid(H)
    acc, meta = _godas_source(wall_lon)
    monkeypatch.setattr(tc, "_godas_acc", lambda paths_weights, keys: (acc, meta))
    out = tc.godas_forcing([("unused", 1.0)], grid)
    lat = grid.lat_t2
    rel = (grid.lon_t2 % 360.0 - wall_lon) % 360.0
    # the model's sea that GODAS holds as land, east of the wall: its only water is the east basin
    shelf = grid.wet & (np.abs(lat) < 15.0) & (rel > 10.0) & (rel < 32.0)
    assert shelf.sum() >= 4
    assert np.allclose(out["q_ns"][shelf], 50.0, rtol=0, atol=1e-9), out["q_ns"][shelf].max()
    assert np.allclose(out["godas_sst_c"][shelf], 30.0, rtol=0, atol=1e-9)
    # GODAS's sea is read as before far from its land
    far = grid.wet & (np.abs(lat) > 30.0) & (np.abs(lat) < 60.0) & (rel > 60.0) & (rel < 120.0)
    assert np.allclose(out["q_ns"][far], 50.0, atol=1e-9)


class _CalmHeating:
    """GODAS stand-in: 150 W m-2 into the sea, a 0.002 N m-2 stress, the start's SST."""

    def __init__(self, grid, godas_dir, xp):
        self.grid = grid

    def at(self, when):
        wet = self.grid.wet
        z = np.zeros((self.grid.ny, self.grid.nx))
        return {"q_ns": np.where(wet, 150.0, 0.0), "taux": np.where(wet, 0.002, 0.0), "tauy": z.copy(),
                "salt_flux": z.copy(), "godas_sst_c": np.where(wet, 29.66, 0.0)}


def _run(tmp_path, monkeypatch, grid=None, config="gfsv17", **kw):
    grid = _grid() if grid is None else grid
    gpath = tmp_path / "grid.npz"
    grid.write(gpath)
    z = grid.z_t_nom[:, None, None]
    theta = np.where(grid.tmask, 29.66 - 0.02 * z, 0.0)
    salt = np.where(grid.tmask, 35.0, 0.0)
    ny, nx, nz = grid.ny, grid.nx, grid.nz
    arrays = {"schema": SCHEMA, "theta": theta, "salt": salt,
              "u": np.zeros((nz, ny, nx), np.float32), "v": np.zeros((nz, ny, nx), np.float32),
              "eta": np.zeros((ny, nx)), "valid_utc": "2026-10-20T00:00:00Z",
              "provenance_json": json.dumps({"test": True}),
              "sss_month": np.full((12, ny, nx), 35.0, np.float32),
              "sponge_t": np.zeros((12, nz, 0, nx), np.float32),
              "sponge_s": np.zeros((12, nz, 0, nx), np.float32),
              "sponge_rows": np.zeros(0, np.int32)}
    ipath = tmp_path / "init.npz"
    write_npz(ipath, arrays)
    monkeypatch.setattr(driver, "GodasForcing", _CalmHeating)
    out = tmp_path / kw.pop("name")
    driver.run(grid_path=gpath, init_path=ipath, godas_dir=tmp_path, start=datetime(2026, 10, 20),
               days=3.0, out_dir=out, xp=np, config=config, checkpoint_days=3.0, log=lambda s: None, **kw)
    state = np.load(sorted(out.glob("state-*.npz"))[-1])
    sst = state["theta"][0][grid.wet]
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    return float(sst.max() - 29.66), {**json.loads((out / "run.json").read_text()), "rows": rows}


def test_calm_heated_column_is_held_by_the_sst_feedback(tmp_path, monkeypatch):
    """3 days of 150 W m-2 into a calm sea on the 2 m top level: the default
    feedback (GODAS's 2 m/day piston, 95.6 W m-2 K-1) holds the rise under
    150 / 95.6 = 1.57 K; with it turned off the level runs away (about the
    flux over 2 m of water, 1.57 K a day)."""
    rise, meta = _run(tmp_path, monkeypatch, name="default")
    print(f"default: the warmest top cell rose {rise:.3f} K in 3 days")
    assert rise < 150.0 / (1035.0 * 3992.0 * 2.0 / 86400.0), rise
    assert meta["params"]["sst_restoring_days"] == 1.0
    # every day's row says the SST is restored, and carries the restoring's heat
    for r in meta["rows"]:
        assert r["sst_note"] == "restored to observed SST at 1 days: not a forecast score"
        assert r["sst_restoring_flux_mean_w_m2"] < 0.0          # it takes out heat the flux put in
        assert r["sst_restoring_flux_max_abs_w_m2"] <= 150.0 + 1e-6
    off, meta_off = _run(tmp_path, monkeypatch, name="off", sst_restore_days=0.0)
    assert meta_off["params"]["sst_restoring_days"] is None
    assert all("sst_note" not in r and "sst_restoring_flux_mean_w_m2" not in r for r in meta_off["rows"])
    print(f"feedback off: {off:.3f} K")
    assert off > 2.0 * rise and off > 3.0, (off, rise)


def test_the_1_degree_forcing_and_start_sea_level_come_through_the_sea(monkeypatch):
    """The stage-1 grid's GODAS forcing (and the start's sea level) took the same
    fill over GODAS's land: a shelf east of a wall took the far side's values."""
    from arwen_global.ocean_dyn import grib1, init
    from arwen_global.ocean_dyn.grid import idealized

    lat_e = np.arange(-60.0, 61.0, 5.0)
    lon_e = np.arange(0.0, 361.0, 5.0)
    depth = np.full((lat_e.size - 1, lon_e.size - 1), 500.0)
    lon_t = 0.5 * (lon_e[:-1] + lon_e[1:])
    lat_t = 0.5 * (lat_e[:-1] + lat_e[1:])
    wall = (lon_t > 100.0) & (lon_t < 110.0)        # a continent from the south edge to 40N
    depth[(lat_t < 40.0)[:, None] & wall[None, :]] = 0.0
    grid = idealized(lat_edges_deg=lat_e, lon_edges_deg=lon_e,
                     z_edges_m=np.array([0.0, 10.0, 50.0, 200.0, 500.0]), depth_m=depth)
    lats = np.arange(-74.5, 65.0, 1.0)
    lons = np.arange(0.5, 360.0, 1.0)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    west = lo < 105.0
    land = ((lo > 99.0) & (lo < 140.0) & (np.abs(la) < 25.0))   # the wall and a shelf GODAS lacks
    nan = np.where(land, np.nan, 1.0)
    q = np.where(west, 300.0, 50.0) * nan
    # a sea where GODAS has heat flux but no stress (as its Red Sea): the heat flux is its own there
    patch = (lo > 195.0) & (lo < 225.0) & (np.abs(la) < 15.0)
    q = np.where(patch, 80.0, q)
    no_stress = np.where(patch, np.nan, 0.0 * nan)
    fields = {"lats": lats, "lons": lons, "THFLX": q, "UFLX": no_stress, "VFLX": no_stress,
              "SLTFL": 0.0 * nan, "POT": (np.where(west, 25.0, 30.0) * nan)[None], "SSHG": q / 1000.0}
    monkeypatch.setattr(grib1, "godas_fields", lambda path: fields)
    out = init.godas_forcing([("unused", 1.0)], grid)
    shelf = grid.wet & (np.abs(lat_t) < 15.0)[:, None] & ((lon_t > 112.0) & (lon_t < 130.0))[None, :]
    assert shelf.sum() >= 12
    assert np.allclose(out["q_ns"][shelf], 50.0, rtol=0, atol=1e-9), out["q_ns"][shelf].max()
    assert np.allclose(out["godas_sst_c"][shelf], 30.0, rtol=0, atol=1e-9)
    inner = grid.wet & (np.abs(lat_t) < 8.0)[:, None] & ((lon_t > 203.0) & (lon_t < 217.0))[None, :]
    assert inner.sum() >= 4
    assert np.allclose(out["q_ns"][inner], 80.0, rtol=0, atol=1e-9), out["q_ns"][inner]
    eta = init._sea_2d(fields["SSHG"], lats, lons, grid)
    assert np.allclose(eta[shelf], 0.05, rtol=0, atol=1e-12)


def test_a_coupled_run_never_restores_its_sst(tmp_path):
    """Coupled runs answer the atmosphere's own fluxes: the SST restoring is
    refused by name, on either grid kind, and is off by default."""
    import pytest

    from arwen_global.boundary_options import parse_ocean
    from arwen_global.ocean_dyn.coupler import params_from_options

    kw = dict(source_dir=tmp_path, surface_series=None, duration_s=86400.0,
              initial_mode="analysis", statics_source="real")
    for name in ("c.npz", "q.npz", "g.npz", "i.npz"):
        (tmp_path / name).write_bytes(name.encode())
    base = {"mode": "dynamic", "climatology": "c.npz", "slab_qflux": "q.npz",
            "dynamic_grid": "g.npz", "dynamic_initial": "i.npz"}
    for kind in ("regular_1deg", "tripolar_025"):
        table = {**base, "dynamic_grid_kind": kind}
        opts = parse_ocean(table, None, **kw)
        assert opts.dynamic_sst_restoring_days is None
        assert params_from_options(opts).sst_restoring_days is None
        with pytest.raises(ValueError, match="dynamic_sst_restoring_days.*never restores"):
            parse_ocean({**table, "dynamic_sst_restoring_days": 1.0}, None, **kw)


def test_a_cell_without_an_sst_target_is_not_restored(monkeypatch):
    """Beyond GODAS's rows the tripolar forcing has no SST target (NaN), and such
    a cell keeps its own SST: before, a 0 there would have been pulled to 0 C."""
    from dataclasses import replace

    from arwen_global.ocean_dyn.model import OceanModel

    grid = _grid()
    acc, meta = _godas_source(float(grid.lon_t2[0, 10] % 360.0))
    monkeypatch.setattr(tc, "_godas_acc", lambda paths_weights, keys: (acc, meta))
    out = tc.godas_forcing([("unused", 1.0)], grid)
    north = grid.wet & (grid.lat_t2 > 66.0)
    assert north.any() and np.isnan(out["godas_sst_c"][north]).all()
    assert np.isfinite(out["godas_sst_c"][grid.wet & (np.abs(grid.lat_t2) < 50.0)]).all()
    p = driver.gfsv17_params(grid)
    z = grid.z_t_nom[:, None, None]
    T = np.where(grid.tmask, 12.0 - 0.01 * z, 0.0)
    S = np.where(grid.tmask, 35.0, 0.0)
    zero = np.zeros((grid.ny, grid.nx))
    fc = {"q_ns": zero, "taux": zero, "tauy": zero, "sst_target_c": np.full_like(zero, np.nan)}
    states = []
    for days in (None, 1.0):
        m = OceanModel(grid, replace(p, sst_restoring_days=days), np)
        st, diag = m.step(m.new_state(T, S), dict(fc))
        states.append(st["theta"])
        if days:
            assert np.abs(diag["sst_restoring_w_m2"]).max() == 0.0
    assert np.array_equal(states[0], states[1])


def test_the_1_degree_ocean_only_run_restores_only_when_asked_and_says_so(tmp_path, monkeypatch):
    """The stage-1 1 degree ocean-only run is not restored by default (its SST is
    a forecast); `--sst-restore-days N` restores it, and every row then says
    the SST is not a forecast score."""
    from arwen_global.ocean_dyn.grid import idealized

    lat_e = np.arange(-60.0, 61.0, 10.0)
    lon_e = np.arange(0.0, 361.0, 10.0)
    grid = idealized(lat_edges_deg=lat_e, lon_edges_deg=lon_e,
                     z_edges_m=np.array([0.0, 10.0, 50.0, 200.0, 500.0]),
                     depth_m=np.full((lat_e.size - 1, lon_e.size - 1), 500.0))
    rise, meta = _run(tmp_path, monkeypatch, grid=grid, config=None, name="deg1-default")
    assert meta["params"]["sst_restoring_days"] is None and "config" not in meta
    assert all("sst_note" not in r for r in meta["rows"])
    rise2, meta2 = _run(tmp_path, monkeypatch, grid=grid, config=None, name="deg1-restored",
                        sst_restore_days=2.0)
    assert meta2["params"]["sst_restoring_days"] == 2.0
    for r in meta2["rows"]:
        assert r["sst_note"] == "restored to observed SST at 2 days: not a forecast score"
        assert "sst_restoring_flux_mean_w_m2" in r
    assert rise2 < rise


def test_a_consumed_step_gives_the_same_bytes():
    """``step(consume=True)`` (the ocean-only driver's) drops the old state's
    arrays at their last use; the new state is the same, bit for bit."""
    from arwen_global.ocean_dyn.model import OceanModel

    grid = _grid()
    m = OceanModel(grid, driver.gfsv17_params(grid), np)
    z = grid.z_t_nom[:, None, None]
    st = m.new_state(np.where(grid.tmask, 20.0 - 0.01 * z, 0.0), np.where(grid.tmask, 35.0, 0.0))
    rng = np.random.default_rng(7)
    shape = (grid.ny, grid.nx)
    fcs = [{"q_ns": rng.normal(0, 100, shape), "taux": rng.normal(0, 0.1, shape),
            "tauy": rng.normal(0, 0.1, shape)} for _ in range(4)]
    a, b = dict(st), dict(st)
    for fc in fcs:
        a, _ = m.step(a, dict(fc))
        held = dict(b)
        b, _ = m.step(held, dict(fc), consume=True)
        assert not {"u", "v", "w", "gu2", "gv2"} & set(held)
    for k in a:
        assert np.asarray(a[k]).tobytes() == np.asarray(b[k]).tobytes(), k


def test_row_blocks_give_the_same_bytes():
    """by_rows writes each block's results into the whole arrays (no list of
    blocks joined at the end): a step in 5 row blocks is the 1-block step."""
    from arwen_global.ocean_dyn.column import by_rows
    from arwen_global.ocean_dyn.model import OceanModel

    rng = np.random.default_rng(3)
    a = rng.normal(size=(4, 13, 7))
    for ret in (lambda x: x * 2.0, lambda x: (x + 1.0, x[0] * 3.0), lambda x: {"p": x - 1.0, "q": x[1]}):
        whole = ret(a)
        blocks = by_rows(ret, 5, 13, np, a)
        if isinstance(whole, dict):
            assert all(np.array_equal(whole[k], blocks[k]) for k in whole)
        elif isinstance(whole, tuple):
            assert all(np.array_equal(u, v) for u, v in zip(whole, blocks))
        else:
            assert np.array_equal(whole, blocks)
    grid = _grid()
    z = grid.z_t_nom[:, None, None]
    T = np.where(grid.tmask, 20.0 - 0.01 * z, 0.0)
    S = np.where(grid.tmask, 35.0, 0.0)
    shape = (grid.ny, grid.nx)
    fc = {"q_ns": rng.normal(0, 100, shape), "taux": rng.normal(0, 0.1, shape), "tauy": rng.normal(0, 0.1, shape)}
    out = []
    for chunks in (1, 5):
        m = OceanModel(grid, driver.gfsv17_params(grid), np)
        m.chunks = chunks
        st = m.new_state(T, S)
        for _ in range(2):
            st, _ = m.step(st, dict(fc))
        out.append(st)
    for k in out[0]:
        assert np.asarray(out[0][k]).tobytes() == np.asarray(out[1][k]).tobytes(), k
