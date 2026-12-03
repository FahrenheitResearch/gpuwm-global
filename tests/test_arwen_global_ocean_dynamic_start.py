"""The dynamic ocean's start (`gpuwm-global ocean build-init`) in deep water.

From a real GODAS start (2026-10-29) the stage-1 ocean ran 2.5 to 3.9 m/s
near the floor of the Celebes, Banda and Cayman basins within two days.  The
start was the cause: each GODAS level was creep-filled across land, and below
GODAS's deepest level (4,478 m) WOA23's IN-SITU temperature took over as if
it were potential, so the trench columns held 0.76-2.09 C over 3.2-4.3 C at
4,461 m, an inversion the model turned into near-bottom jets.

These build a start through the real door (`build_init`) from synthetic
sources (the GRIB and netCDF readers are replaced by arrays) on a small
grid deeper than GODAS's deepest level, and check:

* every column of the start is statically stable;
* below GODAS's deepest level a column continues GODAS's water with WOA23's
  change with depth (as potential temperature), not WOA23's in-situ value;
* a basin walled off by land keeps its own deep water: GODAS's water is
  never carried across land;
* WOA23's in-situ temperature becomes potential temperature (UNESCO 1983's
  check value).
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from arwen_global.ocean_dyn import eos, init as init_mod
from arwen_global.ocean_dyn.grid import GRAVITY, RHO0, idealized, level_edges
from arwen_global.ocean_dyn.init import OceanInit

#: GODAS's 40 level depths (m)
GODAS_Z = np.array([5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145, 155, 165, 175, 185,
                    195, 205, 215, 225, 238, 262, 303, 366, 459, 584, 747, 949, 1193, 1479, 1807, 2174,
                    2579, 3016, 3483, 3972, 4478], dtype=np.float64)
WOA_Z = np.arange(0.0, 5501.0, 100.0)
SRC_LAT = np.arange(-5.5, 6.0, 1.0)
SRC_LON = np.arange(110.5, 140.0, 1.0)
WALLS = (120.5, 124.5, 128.5)        # land in the sources and in the model, every depth
BASIN = (125.5, 127.5)               # walled basin: GODAS has water only to 3,016 m


def _godas():
    nz, ny, nx = GODAS_Z.size, SRC_LAT.size, SRC_LON.size
    z = GODAS_Z[:, None, None]
    lon = np.broadcast_to(SRC_LON[None, None, :], (nz, ny, nx))
    open_t = 0.7 + 26.0 * np.exp(-z / 500.0)
    basin = (lon >= BASIN[0]) & (lon <= BASIN[1])
    pot = np.where(basin, np.maximum(open_t, 2.5), open_t) * np.ones((nz, ny, nx))
    pot = np.where(basin & (z > 3016.0), np.nan, pot)
    for w in WALLS:
        pot = np.where(np.isclose(lon, w), np.nan, pot)
    salt = np.where(np.isfinite(pot), 34.7, np.nan)
    zero3 = np.where(np.isfinite(pot), 0.0, np.nan)
    zero2 = np.zeros((ny, nx))
    return {"POT": pot, "SALTY": salt, "UOGRD": zero3, "VOGRD": zero3, "SSHG": zero2, "THFLX": zero2,
            "UFLX": zero2, "VFLX": zero2, "SLTFL": zero2, "lats": SRC_LAT, "lons": SRC_LON,
            "depth_m": GODAS_Z}


def _woa(path, var):
    """WOA23-like: 3.6 C in-situ below 1,500 m (warmer than GODAS's deep water,
    as the real WOA23 is in the Celebes Sea), salinity 34.6; walls land."""
    nz, ny, nx = WOA_Z.size, SRC_LAT.size, SRC_LON.size
    z = WOA_Z[:, None, None]
    lon = np.broadcast_to(SRC_LON[None, None, :], (nz, ny, nx))
    if var == "t_an":
        data = np.maximum(3.6, 0.7 + 26.0 * np.exp(-z / 500.0)) * np.ones((nz, ny, nx))
    else:
        data = np.full((nz, ny, nx), 34.6)
    for w in WALLS:
        data = np.where(np.isclose(lon, w), np.nan, data)
    return data, WOA_Z, SRC_LAT, SRC_LON


@pytest.fixture()
def start(tmp_path, monkeypatch):
    from arwen_global.ocean_dyn import grib1

    monkeypatch.setattr(grib1, "godas_fields", lambda path: _godas())
    monkeypatch.setattr(init_mod, "_woa", _woa)
    godas = tmp_path / "godas"
    woa = tmp_path / "woa23"
    godas.mkdir()
    woa.mkdir()
    for d in ("20261027", "20261101"):
        (godas / f"godas.P.{d}.grb").write_bytes(b"stand-in")
    for v in "ts":
        for m in range(13):
            (woa / f"woa23_decav91C0_{v}{m:02d}_01.nc").write_bytes(b"stand-in")
    lon_edges = np.arange(120.0, 129.0, 1.0)
    depth = np.full((8, 8), 5400.0)
    lon_t = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    for w in WALLS:
        depth[:, np.isclose(lon_t, w)] = 0.0
    grid = idealized(lat_edges_deg=np.arange(-4.0, 5.0, 1.0), lon_edges_deg=lon_edges,
                     z_edges_m=level_edges(), depth_m=depth, substeps=10)
    out = tmp_path / "init.npz"
    init_mod.build_init(grid, valid=datetime(2026, 10, 29), godas_dir=godas, woa_dir=woa, out_path=out)
    return grid, OceanInit(out).arrays, lon_t


def test_every_column_of_the_start_is_statically_stable(start):
    grid, a, _ = start
    th, s = a["theta"], a["salt"]
    p = RHO0 * GRAVITY * grid.z_t_nom
    worst = 0.0
    for k in range(grid.nz - 1):
        both = grid.tmask[k] & grid.tmask[k + 1]
        upper = eos.density(th[k], s[k], p[k + 1])
        lower = eos.density(th[k + 1], s[k + 1], p[k + 1])
        worst = max(worst, float(np.where(both, upper - lower, -np.inf).max()))
    # (the old start: 0.2 kg m-3 heavier water over lighter at 4,461 m)
    assert worst < 1.0e-4, f"denser water above lighter by {worst:.3g} kg m-3"


def test_below_godas_the_column_continues_godas_with_woa23s_change(start):
    grid, a, lon_t = start
    col = a["theta"][:, 4, 2]                      # open water, 122.5 E
    k_last = int(np.searchsorted(grid.z_t_nom, GODAS_Z[-1])) - 1
    below = slice(k_last + 1, int(grid.kmt[4, 2]))
    # WOA23 is 3.6 C in situ there (the old start took that, over GODAS's 0.7 C);
    # as potential temperature it falls with depth, and the column follows that change
    def theta(z):
        return eos.potential_temperature(3.6, 34.6, RHO0 * GRAVITY * z / 1.0e4)

    expect = col[k_last] + theta(grid.z_t_nom[below]) - theta(grid.z_t_nom[k_last])
    assert np.allclose(col[below], expect, rtol=0, atol=0.01), (col[below], expect)
    assert np.all(np.diff(col[k_last:below.stop]) < 0)


def test_a_walled_basin_keeps_its_own_deep_water(start):
    grid, a, lon_t = start
    i = int(np.argmin(np.abs(lon_t - 126.5)))
    deep = (grid.z_t_nom > 3016.0) & (grid.z_t_nom < GODAS_Z[-1])
    basin = a["theta"][deep, 4, i]
    # GODAS's basin water is 2.5 C to 3,016 m; across the wall the open ocean holds 0.7 C
    assert np.all(np.abs(basin - 2.5) < 0.2), basin


def test_fill_through_water_never_crosses_land():
    from arwen_global.ocean_dyn.init import fill_through_water

    field = np.array([[1.0, np.nan, np.nan, 0.0, np.nan]])
    wet = np.array([[True, True, False, True, True]])
    out = fill_through_water(field, np.isfinite(field), wet)
    # 1.0's water fills its side; 0.0 the other side, through the periodic seam too
    assert out[0, 1] == 1.0 and out[0, 4] in (0.0, 0.5)
    assert np.isnan(out[0, 2])


def _fill_whole_level(field, defined, wet, *, fold=False, max_iter=2000):
    """The fill as it was first written (every pass averages the whole level): the reference
    the front-only fill must match to the bit."""
    f = np.where(defined, np.asarray(field, dtype=np.float64), 0.0)
    ok = np.asarray(defined, dtype=bool) & wet
    for _ in range(max_iter):
        todo = wet & ~ok
        if not todo.any():
            break
        fo = f * ok
        okf = ok.astype(np.float64)
        s = np.roll(fo, 1, axis=1) + np.roll(fo, -1, axis=1)
        n = np.roll(okf, 1, axis=1) + np.roll(okf, -1, axis=1)
        s[1:] += fo[:-1]
        n[1:] += okf[:-1]
        s[:-1] += fo[1:]
        n[:-1] += okf[1:]
        if fold:
            s[-1] += fo[-1, ::-1]
            n[-1] += okf[-1, ::-1]
        new = todo & (n > 0)
        if not new.any():
            break
        f = np.where(new, s / np.maximum(n, 1.0), f)
        ok = ok | new
    return np.where(ok, f, np.nan)


@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("max_iter", [3, 2000])
def test_front_fill_is_the_whole_level_fill_to_the_bit(fold, max_iter):
    """The start's fill visits only the cells next to the water filled in the pass before;
    its values (signed zeros included) and its reach after ``max_iter`` passes are the
    whole-level fill's, bit for bit, with land islands, the periodic seam and the fold."""
    from arwen_global.ocean_dyn.init import fill_through_water, fill_through_water_many

    rng = np.random.default_rng(7)
    ny, nx = 37, 48
    wet = rng.random((ny, nx)) > 0.3
    wet[-1, : nx // 2] = True                      # water along the fold row
    t = rng.normal(2.0, 3.0, (ny, nx))
    t[rng.random((ny, nx)) < 0.2] = -0.0
    s = rng.normal(34.7, 0.2, (ny, nx))
    defined = (rng.random((ny, nx)) > 0.97) | ((np.arange(nx) == 3)[None] & (np.arange(ny) == ny - 1)[:, None])
    defined[5, 7] = True
    t[~defined] = np.nan
    s[~defined] = np.nan
    ref_t = _fill_whole_level(t, defined & wet, wet, fold=fold, max_iter=max_iter)
    ref_s = _fill_whole_level(s, defined & wet, wet, fold=fold, max_iter=max_iter)
    got_t, got_s = fill_through_water_many((t, s), defined & wet, wet, fold=fold, max_iter=max_iter)
    assert ref_t.tobytes() == got_t.tobytes()
    assert ref_s.tobytes() == got_s.tobytes()
    # defined cells on land too (a caller may pass them), as the whole-level fill takes them
    one = fill_through_water(t, defined, wet, fold=fold, max_iter=max_iter)
    assert one.tobytes() == _fill_whole_level(t, defined, wet, fold=fold, max_iter=max_iter).tobytes()
    assert np.isfinite(got_t).sum() > np.isfinite(np.where(wet, t, np.nan)).sum()


def _interp_points_whole(field, src_lat, src_lon, lat2, lon2, *, clamp_lat=False):
    """tripolar_case.interp_points as first written (whole-array corners): the reference."""
    lat = np.asarray(src_lat, dtype=np.float64)
    lon = np.asarray(src_lon, dtype=np.float64) % 360.0
    oi = np.argsort(lat)
    oj = np.argsort(lon)
    f = np.asarray(field, dtype=np.float64)[..., oi, :][..., oj]
    lat, lon = lat[oi], lon[oj]
    lonp = np.concatenate([lon[-1:] - 360.0, lon, lon[:1] + 360.0])
    fp = np.concatenate([f[..., -1:], f, f[..., :1]], axis=-1)
    x = np.mod(np.asarray(lon2, dtype=np.float64), 360.0)
    ix = np.clip(np.searchsorted(lonp, x, side="right") - 1, 0, lonp.size - 2)
    wx = (x - lonp[ix]) / (lonp[ix + 1] - lonp[ix])
    y = np.asarray(lat2, dtype=np.float64)
    inside = (y >= lat[0] - 1.0e-9) & (y <= lat[-1] + 1.0e-9)
    yc = np.clip(y, lat[0], lat[-1])
    iy = np.clip(np.searchsorted(lat, yc, side="right") - 1, 0, lat.size - 2)
    wy = np.clip((yc - lat[iy]) / (lat[iy + 1] - lat[iy]), 0.0, 1.0)
    out = ((1.0 - wy) * ((1.0 - wx) * fp[..., iy, ix] + wx * fp[..., iy, ix + 1])
           + wy * ((1.0 - wx) * fp[..., iy + 1, ix] + wx * fp[..., iy + 1, ix + 1]))
    return out if clamp_lat else np.where(inside, out, np.nan)


def _creep_fill_folded_whole(field, valid, max_iter=20000, smooth_iter=2000):
    """tripolar_case.creep_fill_folded as first written (whole-plane passes): the reference."""
    f = np.where(valid, np.asarray(field, dtype=np.float64), 0.0)
    ok = np.asarray(valid, dtype=bool).copy()
    for _ in range(max_iter):
        if ok.all():
            break
        fo = f * ok
        s = np.roll(fo, 1, axis=1) + np.roll(fo, -1, axis=1)
        n = np.roll(ok, 1, axis=1).astype(np.float64) + np.roll(ok, -1, axis=1)
        s[1:] += fo[:-1]
        n[1:] += ok[:-1]
        s[:-1] += fo[1:]
        n[:-1] += ok[1:]
        s[-1] += fo[-1, ::-1]
        n[-1] += ok[-1, ::-1]
        new = (~ok) & (n > 0)
        f = np.where(new, s / np.maximum(n, 1.0), f)
        ok = ok | new
    free = ~np.asarray(valid, dtype=bool)
    for _ in range(smooth_iter):
        s = np.roll(f, 1, axis=1) + np.roll(f, -1, axis=1)
        s[1:] += f[:-1]
        s[0] += f[0]
        s[:-1] += f[1:]
        s[-1] += f[-1, ::-1]
        f = np.where(free, 0.25 * s, f)
    return f


@pytest.mark.parametrize("clamp_lat", [False, True])
def test_tripolar_interpolation_is_the_whole_array_one_to_the_bit(clamp_lat):
    """The tripolar start's bilinear interpolation, one plane at a time, against the whole
    array at once: the same bytes, for levels and for a plane, inside and beyond the rows."""
    from arwen_global.ocean_dyn.tripolar_case import interp_points

    rng = np.random.default_rng(11)
    src_lat = np.linspace(-74.5, 64.5, 40)[::-1]           # descending, as some sources are
    src_lon = np.arange(0.5, 360.0, 3.0)
    field = rng.normal(10.0, 8.0, (6, src_lat.size, src_lon.size))
    lat2 = rng.uniform(-80.0, 89.0, (23, 31))
    lon2 = rng.uniform(-200.0, 400.0, (23, 31))
    for f in (field, field[2]):
        ref = _interp_points_whole(f, src_lat, src_lon, lat2, lon2, clamp_lat=clamp_lat)
        got = interp_points(f, src_lat, src_lon, lat2, lon2, clamp_lat=clamp_lat)
        assert got.shape == ref.shape and got.tobytes() == ref.tobytes()


def test_tripolar_sea_level_fill_is_the_whole_plane_one_to_the_bit():
    """The tripolar start's sea-level fill across land and the fold, then its relaxation:
    the same bytes as the whole-plane passes."""
    from arwen_global.ocean_dyn.tripolar_case import creep_fill_folded

    rng = np.random.default_rng(5)
    ny, nx = 29, 40
    field = rng.normal(0.0, 0.5, (ny, nx))
    valid = np.zeros((ny, nx), dtype=bool)
    valid[4:20] = rng.random((16, nx)) > 0.35               # the rows a source covers, with land
    field[~valid] = np.nan
    ref = _creep_fill_folded_whole(field, valid, smooth_iter=50)
    got = creep_fill_folded(field, valid, smooth_iter=50)
    assert got.tobytes() == ref.tobytes()
    assert np.isfinite(got).all() and (got[~valid] != 0.0).all()


def test_water_carried_along_a_trench_never_lies_lighter_under_the_column():
    """The Hjort Trench case: below a column's GODAS water, warmer water of the same depth
    reached through the model's water from far away would sit under the column's own
    colder water; the column continues its own water with WOA23's change instead."""
    from arwen_global.ocean_dyn.init import compose_start

    wet = np.ones((3, 1, 2), dtype=bool)
    g_t = np.array([[[10.0, 10.0]], [[2.0, 0.3]], [[2.0, np.nan]]])
    g_s = np.where(np.isfinite(g_t), 34.7, np.nan)
    cover = np.isfinite(g_t).astype(np.float64)
    w_dt = np.full((3, 1, 2), -0.01)
    w_ds = np.zeros((3, 1, 2))
    p = RHO0 * GRAVITY * np.array([5.0, 3000.0, 4000.0])
    t, s = compose_start(g_t, g_s, cover, w_dt, w_ds, np.ones((3, 1, 2)), wet, p)
    assert t[2, 0, 0] == 2.0
    assert t[2, 0, 1] == pytest.approx(0.29)          # not 2.0 under 0.3
    # and where the carried water is denser it is taken (GODAS's own neighbour)
    g_t[1, 0, 1] = 3.0
    t, s = compose_start(g_t, g_s, cover, w_dt, w_ds, np.ones((3, 1, 2)), wet, p)
    assert t[2, 0, 1] == 2.0


def test_woa23_in_situ_temperature_becomes_potential():
    # UNESCO (1983) check values: ATG and THETA at S 40, T68 40 C, 10,000 dbar
    assert abs(eos.adiabatic_lapse_rate(40.0, 40.0, 10000.0) - 3.255976e-4) < 1e-10
    assert abs(eos.potential_temperature(40.0 / 1.00024, 40.0, 10000.0) * 1.00024 - 36.89073) < 1e-5
    assert eos.potential_temperature(3.76, 34.59, 4700.0) == pytest.approx(3.29, abs=0.02)


def test_a_deep_channel_one_cell_wide_is_shoaled_and_a_wide_basin_kept():
    """The Hjort Trench case: below 2,000 m a cell with no wet neighbour at its level
    east-west or north-south carries no Coriolis force on its one face, and an
    along-channel pressure gradient ran it to 1.5 m/s in 15 days; the grid ends such a
    column one level up (never above 2,000 m), and leaves a basin two cells wide alone."""
    from arwen_global.ocean_dyn.grid import CHANNEL_DEPTH_M, partial_bottom, shoal_channels

    z = level_edges()
    depth = np.full((8, 10), 3000.0)
    depth[2:6, 2] = 5000.0                       # a north-south trench one cell wide
    depth[2:5, 6:8] = 5000.0                     # a basin two cells wide
    kmt, bot = partial_bottom(depth, z)
    k2, b2, n = shoal_channels(kmt, bot, z)
    assert n > 0
    assert np.all(k2[2:6, 2] == kmt[3, 0])        # back to its neighbours' floor
    assert np.all(z[k2[2:6, 2]] >= CHANNEL_DEPTH_M)
    assert np.array_equal(k2[2:5, 6:8], kmt[2:5, 6:8])
    assert np.array_equal(k2[:, 0], kmt[:, 0])


# -- grids and starts built before the fix are refused by name ---------------

#: a real 1 degree grid's provenance as gpuwm-global 0.4.0's build-grid wrote it
OLD_GRID_PROVENANCE = {"etopo_bed": "ETOPO_2022_v1_60s_N90W180_bed.nc", "etopo_bed_sha256": "0" * 64,
                       "etopo_surface_sha256": None, "min_depth_m": 30.0,
                       "straits": [], "wet_fraction_threshold": 0.5}


def _small_grid():
    return idealized(lat_edges_deg=np.arange(-4.0, 5.0, 1.0), lon_edges_deg=np.arange(120.0, 129.0, 1.0),
                     z_edges_m=level_edges(), depth_m=np.full((8, 8), 5400.0), substeps=10)


def test_a_grid_built_before_the_deep_channel_rule_is_refused_by_name(tmp_path):
    from arwen_global.ocean_dyn.grid import CHANNEL_DEPTH_M, OceanGrid

    grid = _small_grid()
    grid.provenance = dict(OLD_GRID_PROVENANCE)
    grid.write(tmp_path / "old.npz")
    with pytest.raises(ValueError, match=r"older gpuwm-global grid builder.*Rebuild the grid"):
        OceanGrid.load(tmp_path / "old.npz")
    grid.provenance = {**OLD_GRID_PROVENANCE, "channels_shoaled_below_m": CHANNEL_DEPTH_M}
    grid.write(tmp_path / "new.npz")
    assert OceanGrid.load(tmp_path / "new.npz").provenance["channels_shoaled_below_m"] == CHANNEL_DEPTH_M
    grid.provenance = {"idealized": True}
    grid.write(tmp_path / "ideal.npz")
    OceanGrid.load(tmp_path / "ideal.npz")


def test_a_tripolar_grid_built_before_the_deep_channel_rule_is_refused_by_name(tmp_path):
    from arwen_global.ocean_dyn.grid import OceanGrid
    from arwen_global.ocean_dyn.tripolar import idealized_tripolar

    grid = idealized_tripolar(nx=48, ny_south=4, ny_merc=12, ny_bipolar=10, nz=4, depth_m=1000.0)
    grid.provenance = {"tripolar": True, "etopo_bed": "bed.nc", "etopo_bed_sha256": "0" * 64,
                       "join_lat_deg": 65.0, "lon0_deg": 80.0, "min_depth_m": 30.0}
    grid.write(tmp_path / "old-tri.npz")
    with pytest.raises(ValueError, match=r"build-grid --kind tripolar_025"):
        OceanGrid.load(tmp_path / "old-tri.npz")


def test_a_start_built_before_the_start_rule_is_refused_by_name(start, tmp_path):
    import json

    from arwen_global.ocean_dyn.grid import write_npz

    _, arrays, _ = start
    prov = json.loads(str(arrays["provenance_json"]))
    assert prov["temperature_salinity"] == init_mod.START_RULE

    def written(name, provenance):
        path = tmp_path / name
        write_npz(path, {**arrays, "provenance_json": json.dumps(provenance, sort_keys=True)})
        return path

    old = {k: v for k, v in prov.items() if k != "temperature_salinity"}
    with pytest.raises(ValueError, match=r"older gpuwm-global start builder.*Rebuild the grid"):
        OceanInit(written("old.npz", old))
    # a spun-up start (init-from-state) is judged by the start it was built on
    with pytest.raises(ValueError, match=r"older gpuwm-global start builder"):
        OceanInit(written("old-state.npz", {"base_init": {"file": "old.npz", "provenance": old}}))
    OceanInit(written("new-state.npz", {"base_init": {"file": "init.npz", "provenance": prov}}))
    OceanInit(written("test.npz", {"test": True}))
