"""Unit & physics verification tests for the NOAA GFSv17-class Ocean & Sea-Ice
upgrade (Murray 1996 tripolar grid + 75L z*, 5-cat mEVP Bitz-Lipscomb sea ice,
Stage-2 CVMix mixing, biharmonic Smagorinsky viscosity, and 0 B Stage-1
backwards compatibility).

100% Apache-2.0 clean.
"""
from __future__ import annotations

import numpy as np
import pytest

from arwen_global.boundary_options import OceanOptions
from arwen_global.ocean_dyn import eos
from arwen_global.ocean_dyn.grid import GRAVITY, RHO0, idealized, level_edges
from arwen_global.ocean_dyn.kpp import (
    double_diffusion,
    internal_tide_mixing,
    langmuir_enhancement,
)
from arwen_global.ocean_dyn.model import BOOKS, OceanModel, OceanParams
from arwen_global.ocean_dyn.remap import Remap
from arwen_global.ocean_dyn.sea_ice_mevp import (
    ICE_BOOKS,
    SeaIceMEVP,
    SeaIceMEVPParams,
    ice_specific_enthalpy,
    ice_temp_from_enthalpy,
    surface_albedo,
)
from arwen_global.ocean_dyn.tripolar import (
    GFSV17_NX,
    GFSV17_NY,
    GFSV17_NZ,
    TripolarOceanGrid,
    bipolar_latlon,
    build_tripolar_coordinates,
    idealized_tripolar,
    level_edges_gfsv17,
    nj2_t,
    nj_t,
    nj_u_vec,
    nj_v_vec,
    project_v_fold,
    rotate_geo_to_grid,
    rotate_grid_to_geo,
    u_fold_indices,
)


def test_gfsv17_vertical_levels_75_start_at_2m_and_hit_5500m():
    edges = level_edges_gfsv17()
    assert edges.size == GFSV17_NZ + 1
    assert abs(edges[0] - 0.0) < 1e-12
    assert abs(edges[1] - 2.0) < 1e-12
    assert abs(edges[-1] - 5500.0) < 1e-9
    dz = np.diff(edges)
    assert np.all(dz > 0.0)
    assert np.all(np.diff(dz) >= -1e-9)  # monotonically stretching downward


def test_murray_bipolar_orthogonality_join_and_fold_symmetry():
    coords = build_tripolar_coordinates(nx=128, ny_south=8, ny_merc=24, ny_bipolar=20)
    assert coords["ortho_max_cos"] < 5e-3
    # Geographic North Pole lies exactly on the north fold corner Q(ny-1, nx//4 - 1)
    assert coords["lat_q2"][-1].max() > 89.999
    # Exact symmetry across north fold on row ny-1
    assert np.allclose(coords["dxt"][-1], coords["dxt"][-1, ::-1], rtol=0, atol=1e-12)
    assert np.allclose(coords["area"][-1], coords["area"][-1, ::-1], rtol=0, atol=1e-12)
    # Vector rotation roundtrip
    ue = np.ones_like(coords["cos_rot"]) * 3.5
    vn = np.ones_like(coords["cos_rot"]) * -2.1
    ug, vg = rotate_geo_to_grid(ue, vn, coords["cos_rot"], coords["sin_rot"])
    ue2, vn2 = rotate_grid_to_geo(ug, vg, coords["cos_rot"], coords["sin_rot"])
    assert np.allclose(ue2, ue, atol=1e-13)
    assert np.allclose(vn2, vn, atol=1e-13)


def test_tripolar_north_fold_halo_operators():
    ny, nx = 8, 16
    up = u_fold_indices(nx, np)
    t = np.arange(ny * nx, dtype=np.float64).reshape(ny, nx)
    assert np.array_equal(nj_t(t, np)[-1], t[-1, ::-1])
    assert np.array_equal(nj2_t(t, np)[-1], t[-2, ::-1])
    assert np.array_equal(nj2_t(t, np)[-2], t[-1, ::-1])
    u = np.arange(ny * nx, dtype=np.float64).reshape(ny, nx)
    un = nj_u_vec(u, up, np)
    assert np.array_equal(un[-1], -u[-1, up])
    v = np.arange(ny * nx, dtype=np.float64).reshape(ny, nx)
    vp = project_v_fold(v, np)
    assert np.allclose(vp[-1] + vp[-1, ::-1], 0.0, atol=1e-14)
    vn = nj_v_vec(vp, np)
    assert np.array_equal(vn[-1], -vp[-2, ::-1])


def test_tripolar_ocean_conservation_and_biharmonic(tmp_path):
    g = idealized_tripolar(nx=48, ny_south=4, ny_merc=12, ny_bipolar=10, nz=6, depth_m=2000.0)
    # Byte-reproducible save/load roundtrip
    sha1 = g.write(tmp_path / "tp1.npz")
    sha2 = g.write(tmp_path / "tp2.npz")
    assert sha1 == sha2
    g2 = TripolarOceanGrid.load(tmp_path / "tp1.npz")
    assert g2.tripolar and np.array_equal(g2.kmt, g.kmt)

    p = OceanParams(
        dt=1800.0, gm=True, kpp=True, mixing_stage2=True, sponge=False,
        sss_piston_m_per_day=None, visc_biharmonic=0.05, grid="tripolar_025",
    )
    m = OceanModel(g, p, np)
    z = g.z_t_nom[:, None, None]
    T = 2.0 + 18.0 * np.exp(-z / 300.0) + np.zeros((g.nz, g.ny, g.nx))
    S = np.full_like(T, 34.8)
    st = m.new_state(T, S)
    rng = np.random.default_rng(5)
    shape = (g.ny, g.nx)
    for _ in range(10):
        fc = {
            "q_ns": rng.normal(-10, 100, shape),
            "q_sw": np.clip(rng.normal(120, 60, shape), 0, None),
            "fw": rng.normal(0, 3e-5, shape),
            "taux": rng.normal(0, 0.06, shape),
            "tauy": rng.normal(0, 0.06, shape),
        }
        st, _ = m.step(st, fc)
    heat, salt, vol = m.contents(st)
    b = st["books"]
    ii = BOOKS.index
    assert abs(heat - b[ii("heat_content0_j")] - b[ii("heat_sources_j")]) < 1e-13 * abs(heat)
    assert abs(salt - b[ii("salt_content0")] - b[ii("salt_sources")]) < 1e-13 * abs(salt)
    assert abs(vol - b[ii("volume0_m3")]) < 1e-13 * abs(vol)
    assert np.abs(st["v"][:, -1, :] + st["v"][:, -1, ::-1]).max() < 1e-6


def test_mevp_5cat_sea_ice_ridging_thermo_and_conservation():
    t = np.array([-18.0, -4.0, -0.8, -0.45])
    s = np.array([1.0, 3.0, 5.0, 7.0])
    q = ice_specific_enthalpy(t, s, np)
    assert np.allclose(ice_temp_from_enthalpy(q, s, np), t, atol=1e-12)

    g = idealized_tripolar(nx=48, ny_south=4, ny_merc=12, ny_bipolar=10, nz=4, depth_m=1000.0)
    ice = SeaIceMEVP(g, SeaIceMEVPParams(dt=3600.0, n_subcycles=60, use_cuda_kernel=False), xp=np)
    arctic = g.wet & (g.lat_t2 > 70.0)
    a0 = np.zeros((5, g.ny, g.nx))
    v0 = np.zeros_like(a0)
    a0[0] = np.where(arctic, 0.55, 0.0)
    v0[0] = a0[0] * 0.4
    a0[1] = np.where(arctic, 0.45, 0.0)
    v0[1] = a0[1] * 1.1
    st = ice.new_state(a_cat=a0, v_cat=v0)
    fc = {"taux_air": np.full((g.ny, g.nx), 0.2), "tauy_air": np.full((g.ny, g.nx), 0.2),
          "f_sw_down": np.full((g.ny, g.nx), 250.0), "f_lw_down": np.full((g.ny, g.nx), 280.0)}
    for _ in range(6):
        st, _ = ice.step(st, fc)
    d = ice.diagnostics(st)
    assert d["max_concentration"] <= 1.0 + 1e-12
    assert abs(d["volume_residual_rel"]) < 1e-13
    assert abs(d["energy_residual_rel"]) < 1e-13


@pytest.mark.parametrize("s_ocn", [34.0, 30.0])
def test_mevp_frazil_under_a_full_cover_stays_in_the_books(s_ocn):
    """Frazil under a full cover with no Category 0 ice accretes to the ice that is there.
    At 30 psu the ice's freezing point (-1.62 C) is above the ocean's -1.8 C, so no lateral
    melt opens a lead: the frazil found no area, went into Category 0 as volume without area,
    and the rebinning dropped it (one step lost 7.5e-4 of the ice volume before the fix)."""
    g = idealized_tripolar(nx=16, ny_south=2, ny_merc=4, ny_bipolar=4, nz=3, depth_m=1000.0,
                           pole_island_deg=0.0)
    ice = SeaIceMEVP(g, SeaIceMEVPParams(dt=1800.0, dynamics=False, use_cuda_kernel=False), xp=np)
    shape = (g.ny, g.nx)
    a0 = np.zeros((5,) + shape)
    v0 = np.zeros_like(a0)
    a0[2] = np.where(g.wet, 1.0, 0.0)
    v0[2] = a0[2] * 1.5
    st = ice.new_state(a_cat=a0, v_cat=v0)
    fc = {"frazil_j_m2": np.where(g.wet, 3.0e5, 0.0), "t_ocn_c": np.full(shape, -1.8),
          "s_ocn": np.full(shape, s_ocn)}
    for _ in range(3):
        st, diag = ice.step(st, fc)
    d = ice.diagnostics(st)
    assert d["volume_residual_rel"] == pytest.approx(0.0, abs=1e-13)
    assert d["energy_residual_rel"] == pytest.approx(0.0, abs=1e-13)
    assert d["max_concentration"] <= 1.0 + 1e-12
    # every category that holds ice has area
    assert not ((st["v_cat"] > 0.0) & (st["a_cat"] <= 0.0)).any()
    # and the frazil was taken: the ice volume grew by what the books say
    assert (st["v_cat"].sum(axis=0)[g.wet] > 1.5).all()


def test_mevp_rebin_keeps_contents_that_have_no_area():
    """A category with volume, snow and enthalpy but no area (its area advected to zero, the
    thickest compressed to zero) joins the ice of its cell by area; a cell with no ice area
    forms new ice.  Before, the rebinning dropped them (has = a > 0 & v > 0)."""
    g = idealized_tripolar(nx=16, ny_south=2, ny_merc=4, ny_bipolar=4, nz=3, depth_m=1000.0,
                           pole_island_deg=0.0)
    ice = SeaIceMEVP(g, SeaIceMEVPParams(use_cuda_kernel=False), xp=np)
    shape = (5, 3, 1)
    a = np.zeros(shape)
    v = np.zeros(shape)
    a[:, 0, 0] = [0.0, 0.03, 0.97, 0.0, 0.0]          # Category 4: volume, no area
    v[:, 0, 0] = [0.0, 0.02, 1.50, 0.0, 8.2e-5]
    a[:, 1, 0] = [0.0, 0.0, 1.0, 0.0, 1.0e-3]          # ridging compresses Category 4 to 0
    v[:, 1, 0] = [0.0, 0.0, 1.50, 0.0, 6.0e-3]
    v[:, 2, 0] = [0.0, 0.0, 0.0, 0.05, 0.0]           # no ice area in the cell at all
    vs = 0.1 * v
    ei = -3.0e8 * np.repeat(v[:, None] / 4, 4, axis=1)
    es = -1.0e8 * vs
    out = ice._ridge_and_rebin(a, v, vs, ei, es, np.zeros(shape), np.zeros(shape))
    a1, v1, vs1, ei1, es1 = out[:5]
    for x0, x1 in ((v, v1), (vs, vs1), (es, es1)):
        np.testing.assert_allclose(x1.sum(axis=0), x0.sum(axis=0), rtol=1e-15, atol=0)
    np.testing.assert_allclose(ei1.sum(axis=(0, 1)), ei.sum(axis=(0, 1)), rtol=1e-15, atol=0)
    assert not ((v1 > 0.0) & (a1 <= 0.0)).any()
    assert a1.sum(axis=0).max() <= 1.0 + 1e-12
    assert a1[:, 2, 0].sum() > 0.0


def test_stage2_cvmix_langmuir_tides_and_double_diffusion():
    enh = langmuir_enhancement(np.array([0.01, 0.01]), ice_frac=np.array([0.0, 1.0]), xp=np)
    assert 1.2 < enh[0] < 1.65 and abs(enh[1] - 1.0) < 1e-12

    zw = np.linspace(50.0, 4000.0, 80)[:, None, None]
    kt = internal_tide_mixing(np.full((80, 1, 1), 1e-6), zw, np.array([[4000.0]]),
                              np.array([[200.0]]), np.ones((80, 1, 1), bool), np)
    assert kt[-1, 0, 0] > 50.0 * kt[0, 0, 0]

    th = np.array([[[20.0, -1.5]], [[18.0, 2.5]]])
    sa = np.array([[[36.0, 33.8]], [[35.5, 34.4]]])
    _, rt, rs = eos.density_derivatives(th, sa, np.full_like(th, 1e5))
    kt_dd, ks_dd = double_diffusion(th, sa, rt, rs, np.full_like(th, 20.0), np)
    assert ks_dd[0, 0, 0] > kt_dd[0, 0, 0] > 1e-5
    assert kt_dd[0, 0, 1] > ks_dd[0, 0, 1] > 1e-6


def test_stage1_defaults_identity_untouched():
    assert OceanOptions().identity is None
    p = OceanParams()
    assert "mixing_stage2" not in p.identity()
    assert "visc_biharmonic" not in p.identity()
    assert "sea_ice" not in p.identity()


def _dynamic_options(kind):
    from types import SimpleNamespace

    return SimpleNamespace(dynamic_sss_restoring_m_per_day=50.0 / 300.0, dynamic_sst_restoring_days=None,
                           dynamic_gm_kappa_m2_s=800.0, dynamic_grid_kind=kind, dynamic_sea_ice="none",
                           dynamic_mixing_stage2=False, dynamic_visc_biharmonic=0.0)


def test_a_tripolar_grid_takes_the_gfsv17_step_on_both_doors():
    """The stage-1 configuration (3600 s, GM, 1 degree settings) blew up the 1/4 degree
    tripolar grid's bipolar cap: 264 C at hour 3, non-finite by hour 9, from GODAS 2026-10-20.
    It reached a tripolar grid through `ocean run` without --preset and through the coupled
    door's dynamic_grid_kind = "tripolar_025"; both now take the 900 s GFSv17-class step."""
    from arwen_global.ocean_dyn.coupler import params_from_options
    from arwen_global.ocean_dyn.driver import GFSV17_PARAMS, resolve_preset

    tp = idealized_tripolar(nx=16, ny_south=2, ny_merc=4, ny_bipolar=4, nz=3, depth_m=1000.0)
    reg = idealized(lat_edges_deg=np.linspace(-60.0, 60.0, 7), lon_edges_deg=np.linspace(0.0, 360.0, 9),
                    z_edges_m=np.array([0.0, 10.0, 100.0]), depth_m=np.full((6, 8), 100.0))
    # ocean-only door
    assert resolve_preset(tp, None) == "gfsv17"
    assert resolve_preset(tp, "gfsv17") == "gfsv17"
    with pytest.raises(ValueError, match="blows up the bipolar cap"):
        resolve_preset(tp, "stage1")
    assert resolve_preset(reg, None) == "stage1"
    assert resolve_preset(reg, "stage1") == "stage1"
    # coupled door
    p = params_from_options(_dynamic_options("tripolar_025"))
    assert p.dt == GFSV17_PARAMS["dt"] == 900.0
    assert not p.gm and p.mixing_stage2 and not p.sponge and p.visc_biharmonic == 0.06
    assert p.grid == "tripolar_025" and p.sss_piston_m_per_day == 50.0 / 300.0
    # the 1 degree default is the stage-1 parameters, unchanged
    from dataclasses import replace

    assert params_from_options(_dynamic_options("regular_1deg")) == replace(
        OceanParams(), sss_piston_m_per_day=50.0 / 300.0, sst_restoring_days=None, gm_kappa=800.0)
    assert params_from_options(_dynamic_options("regular_1deg")).identity() == OceanParams().identity()
