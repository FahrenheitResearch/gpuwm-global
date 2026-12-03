# SPDX-License-Identifier: Apache-2.0
"""The ocean exchange (arwen_global.ocean_dyn.exchange): geometry, conservation both ways, one
coastline, zero in zero out, repeatability. CPU only; each check is shown to fail on broken input."""
from __future__ import annotations

import numpy as np
import pytest

from arwen_global.ocean_dyn import exchange as X
from arwen_global.ocean_dyn.tripolar import idealized_tripolar


def _random_mesh(n: int, seed: int = 7) -> np.ndarray:
    """Generators of a Voronoi mesh on the sphere (the cell holding a point is the nearest one)."""
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    return p / np.linalg.norm(p, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def grid():
    # 72 x 44 tripolar with the two pole islands and a land strip (a sharp coast)
    g = idealized_tripolar(nx=72, ny_south=6, ny_merc=26, ny_bipolar=12, nz=4, pole_island_deg=6.0)
    return g


@pytest.fixture(scope="module")
def mesh():
    return _random_mesh(1500)


def _sea(gen, frac_land=0.0):
    lon = np.degrees(np.arctan2(gen[:, 1], gen[:, 0])) % 360.0
    return ~((lon > 100.0) & (lon < 100.0 + 360.0 * frac_land))


def test_subcell_areas_tile_each_ocean_cell(grid):
    """The corners are the cells' own: the exact sub-cell areas add up to the grid's area."""
    sw, se, ne, nw = X.ocean_cell_corners(grid)
    m = sw.reshape(-1, 3)
    _, sub = X.subcells(m, se.reshape(-1, 3), ne.reshape(-1, 3), nw.reshape(-1, 3), 4)
    r2 = 6371000.0 ** 2
    got = sub.sum(axis=1) * r2
    want = np.asarray(grid.area, dtype=np.float64).ravel()
    rel = np.abs(got - want) / want
    assert rel.max() < 1.0e-3, rel.max()
    # the same sum with two corners swapped is not the cell: the check can fail
    _, bad = X.subcells(m, ne.reshape(-1, 3), se.reshape(-1, 3), nw.reshape(-1, 3), 4)
    assert (np.abs(bad.sum(axis=1) * r2 - want) / want).max() > 1.0e-2


def test_conservation_both_ways_constant_random_and_sharp_coast(grid, mesh):
    rng = np.random.default_rng(3)
    for frac_land in (0.0, 0.3):
        w = X.build_weights(grid, mesh, _sea(mesh, frac_land), ns=4)
        ex = X.Exchange(w)
        owned = w.owned
        # constant: stays constant on every wet cell, and back on every owned cell
        g = ex.to_ocean(np.full(w.n_atm, 2.5))
        assert np.allclose(g[grid.wet], 2.5, rtol=0, atol=1e-13)
        assert np.all(g[~grid.wet] == 0.0)
        back = ex.to_atmosphere(np.where(grid.wet, 7.0, 0.0))
        assert np.allclose(back[owned], 7.0, rtol=0, atol=1e-13)
        assert np.all(back[~owned] == 0.0)
        # random: the global integrals agree to rounding, both ways
        f = rng.normal(size=w.n_atm) * 300.0 + 100.0
        a, o = ex.integral_atm(f), ex.integral_ocean(ex.to_ocean(f))
        assert abs(a - o) <= 1.0e-13 * ex.integral_atm(np.abs(f)), (a, o)
        h = np.where(grid.wet, rng.normal(size=grid.wet.shape) * 5.0 + 290.0, 0.0)
        o2, a2 = ex.integral_ocean(h), ex.integral_atm(ex.to_atmosphere(h))
        assert abs(o2 - a2) <= 1.0e-13 * ex.integral_ocean(np.abs(h)), (o2, a2)
        # the check can fail: one weight off by 0.1 % breaks it
        w_bad = X.ExchangeWeights(**{**w.__dict__, "a2o_w": w.a2o_w.copy()})
        w_bad.a2o_w[len(w_bad.a2o_w) // 2] *= 1.001
        ex_bad = X.Exchange(w_bad)
        a3, o3 = ex_bad.integral_atm(f), ex_bad.integral_ocean(ex_bad.to_ocean(f))
        assert abs(a3 - o3) > 1.0e-9 * ex_bad.integral_atm(np.abs(f))


def test_one_coastline_land_never_enters_and_ocean_never_reaches_land(grid, mesh):
    sea = _sea(mesh, 0.3)
    w = X.build_weights(grid, mesh, sea, ns=4)
    ex = X.Exchange(w)
    f = np.where(sea, 1.0, 1.0e9)        # a land value that would show anywhere it leaked
    g = ex.to_ocean(f)
    assert np.allclose(g[grid.wet], 1.0, rtol=0, atol=1e-12)
    sst = ex.to_atmosphere(np.where(grid.wet, 280.0, 0.0))
    assert np.all(sst[~sea] == 0.0)
    assert not np.any(w.owned & ~sea)
    # every wet ocean cell is fed, and the exchange areas sum to the wet area
    assert w.stats["exchange_area_m2"] == pytest.approx(w.stats["wet_area_m2"], rel=1e-13)
    assert w.stats["ocean_cells_fed_from_nearest_owned"] > 0


def test_zero_in_zero_out(grid, mesh):
    w = X.build_weights(grid, mesh, _sea(mesh, 0.3), ns=3)
    ex = X.Exchange(w)
    assert not np.any(ex.to_ocean(np.zeros(w.n_atm)))
    assert not np.any(ex.to_atmosphere(np.zeros(grid.wet.shape)))


def test_overlap_geometry_matches_exact_hemispheres(grid):
    """Two generators at the poles split the sphere at the equator: the sampled overlap of the
    northern cell is the wet area north of the equator, to the sampling."""
    gen = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    w = X.build_weights(grid, gen, np.array([True, True]), ns=8)
    lat = np.asarray(grid.lat_t2)
    area = np.asarray(grid.area)
    north_exact = float(area[grid.wet & (lat > 0)].sum())
    # cells that straddle the equator are split by the sampling: bound by the straddling row
    straddle = float(area[grid.wet & (np.abs(lat) < 2.0)].sum())
    # plus the rounding of the two sums: with no wet cell on the equator the straddle is 0, and two sums of
    # about 2.5e14 m2 taken in a different order differ in their last bits (0.22 m2 on Windows, 1e-15 relative)
    assert abs(w.overlap_area[0] - north_exact) <= straddle + 1e-13 * north_exact
    assert w.overlap_area.sum() == pytest.approx(float(area[grid.wet].sum()), rel=1e-13)


def test_repeatable_and_cached(grid, mesh, tmp_path):
    sea = _sea(mesh, 0.3)
    a = X.build_weights(grid, mesh, sea, ns=3)
    b = X.build_weights(grid, mesh, sea, ns=3, cache_dir=tmp_path)
    c = X.build_weights(grid, mesh, sea, ns=3, cache_dir=tmp_path)
    assert c.stats["cache_hit"] and not b.stats["cache_hit"]
    for k in ("a2o_indptr", "a2o_cols", "a2o_w", "o2a_indptr", "o2a_cols", "o2a_w", "s_area"):
        assert getattr(a, k).tobytes() == getattr(b, k).tobytes() == getattr(c, k).tobytes(), k


def test_coupling_books_close_and_can_fail(grid, mesh):
    """A window's heat and water: what the owned cells hand over equals what the ocean takes; a
    forcing that lost a cell's share does not."""
    rng = np.random.default_rng(11)
    w = X.build_weights(grid, mesh, _sea(mesh, 0.3), ns=4)
    ex = X.Exchange(w)
    window = 900.0
    q_sw, q_ns = rng.uniform(0.0, 600.0, w.n_atm), rng.normal(-80.0, 60.0, w.n_atm)
    fw = rng.normal(0.0, 1.0e-4, w.n_atm)
    fc = {"q_sw": ex.to_ocean(q_sw), "q_ns": ex.to_ocean(q_ns), "fw": ex.to_ocean(fw)}
    book = X.coupling_books(ex, heat_atm_j_m2=(q_sw + q_ns) * window, water_atm_kg_m2=fw * window, fc=fc,
                            window_s=window)
    assert book["heat_rel"] <= X.BOOKS_REL_TOL and book["water_rel"] <= X.BOOKS_REL_TOL, book
    assert abs(book["heat_atm_j"]) > 0.0 and abs(book["water_atm_kg"]) > 0.0
    lost = dict(fc)
    lost["q_sw"] = fc["q_sw"].copy()
    lost["q_sw"][np.unravel_index(int(np.argmax(np.where(grid.wet, grid.area, 0.0))), grid.wet.shape)] = 0.0
    bad = X.coupling_books(ex, heat_atm_j_m2=(q_sw + q_ns) * window, water_atm_kg_m2=fw * window, fc=lost,
                           window_s=window)
    assert bad["heat_rel"] > 1.0e-6


def test_the_spread_gives_the_ocean_what_the_atmosphere_lost_on_its_own_areas(grid, mesh):
    """Where the coastlines differ the atmosphere's own cell areas A_a are not the exchange's S_a:
    the books on A_a do not close by remapping alone, and do with the conserved fields spread."""
    rng = np.random.default_rng(5)
    w = X.build_weights(grid, mesh, _sea(mesh, 0.3), ns=4)
    own = w.owned
    # the atmosphere's own areas: its overlap where it is open sea, off by up to 40 % along coasts
    area_a = np.where(own, w.s_area * rng.uniform(0.6, 1.4, w.n_atm), rng.uniform(1e9, 2e9, w.n_atm))
    ex = X.Exchange(w, atm_area_m2=area_a)
    window = 900.0
    q_sw, q_ns = rng.uniform(0.0, 600.0, w.n_atm), rng.normal(-80.0, 60.0, w.n_atm)
    fw = rng.normal(0.0, 1.0e-4, w.n_atm)
    plain = {"q_sw": ex.to_ocean(q_sw), "q_ns": ex.to_ocean(q_ns), "fw": ex.to_ocean(fw)}
    gap = X.coupling_books(ex, heat_atm_j_m2=(q_sw + q_ns) * window, water_atm_kg_m2=fw * window, fc=plain,
                           window_s=window, own_area=True)
    assert gap["atm_area"] == "own" and gap["heat_rel"] > 1.0e-4 and gap["water_rel"] > 1.0e-4
    spread = {k: ex.to_ocean(v, spread=True) for k, v in (("q_sw", q_sw), ("q_ns", q_ns), ("fw", fw))}
    book = X.coupling_books(ex, heat_atm_j_m2=(q_sw + q_ns) * window, water_atm_kg_m2=fw * window, fc=spread,
                            window_s=window, own_area=True)
    assert book["heat_rel"] <= X.BOOKS_REL_TOL and book["water_rel"] <= X.BOOKS_REL_TOL, book
    # the spread is one offset per field, the same on every wet cell, nothing on land
    off = spread["q_ns"] - plain["q_ns"]
    assert np.ptp(off[grid.wet]) < 1e-9 and not np.any(off[~np.asarray(grid.wet)])
    assert abs(float(ex.last_residual) - (float((np.where(own, fw, 0) * area_a).sum())
                                         - ex.integral_ocean(plain["fw"]))) < 1e-9 * abs(float(ex.last_residual))
    # with the exchange's own areas there is nothing to spread
    same = X.Exchange(w, atm_area_m2=np.where(own, w.s_area, 1.0))
    assert np.allclose(same.to_ocean(q_ns, spread=True), same.to_ocean(q_ns), rtol=0, atol=1e-9)
    # without the areas the spread is refused, and the default books are unchanged
    with pytest.raises(ValueError, match="own cell areas"):
        X.Exchange(w).to_ocean(q_ns, spread=True)
    assert X.coupling_books(X.Exchange(w), heat_atm_j_m2=q_ns, water_atm_kg_m2=fw, fc=plain,
                            window_s=1.0)["atm_area"] == "exchange"


def test_unknown_atmosphere_is_refused(grid, mesh):
    with pytest.raises(ValueError, match="serves the atmospheres"):
        X.build_weights(grid, mesh, _sea(mesh), kind="spectral")


def test_coupled_params_turn_restoring_off_and_keep_the_tripolar_step(grid):
    p = X.coupled_params(grid, 900.0)
    assert p.dt == 900.0 and p.sss_piston_m_per_day is None and p.sst_restoring_days is None and not p.sponge
    with pytest.raises(ValueError, match="900 s"):
        X.coupled_params(grid, 3600.0)
