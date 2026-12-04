# SPDX-License-Identifier: Apache-2.0
"""Ten ocean and sea-ice regression tests, rewritten to this package's API (gpuwm-global 0.5.x).

Each names the defect it guards.  Two of the ten targeted an older coupler (AtmoOceanCoupler), which
this package does not have: the gfs_v17 coupler that does that job is gpuwm's (gpuwm.core.gfs_v17_ocean_coupler),
and its brine and ice-density tests live with it there (tests/test_gfs_v17_ocean_couple.py).
"""
from __future__ import annotations

import numpy as np
import pytest

from arwen_global.ocean_dyn.model import BOOKS, OceanModel, OceanParams
from arwen_global.ocean_dyn.sea_ice_mevp import SeaIceMEVP, SeaIceMEVPParams
from arwen_global.ocean_dyn.tripolar import idealized_tripolar, u_fold_indices

def test_full_cover_frazil_conserves_volume_and_energy():
    g = idealized_tripolar(nx=32, ny_south=4, ny_merc=8, ny_bipolar=6, nz=4, depth_m=1000.0)
    ice = SeaIceMEVP(g, SeaIceMEVPParams(dt=1800.0, dynamics=False, use_cuda_kernel=False), xp=np)
    a0 = np.zeros((5, g.ny, g.nx), dtype=np.float64)
    v0 = np.zeros_like(a0)
    # 100% cover strictly in Category 4 (Category 0 empty)
    a0[4] = np.where(g.wet, 1.0, 0.0)
    v0[4] = a0[4] * 8.0
    st = ice.new_state(a_cat=a0, v_cat=v0)
    fc = {"frazil_j_m2": np.where(g.wet, 1.0e7, 0.0)}
    st2, diag = ice.step(st, fc)
    d = ice.diagnostics(st2)
    assert np.all(np.isfinite(st2["v_cat"]))
    assert float(st2["v_cat"].sum()) > float(st["v_cat"].sum())
    assert abs(d["energy_residual_rel"]) < 1e-13
    assert abs(d["volume_residual_rel"]) < 1e-13


def test_ice_advection_four_face_outflow_cfl_stays_nonnegative():
    # Reproduces: unit pulse with east/north outflow 0.22 and west/south outflow 0.44
    g = idealized_tripolar(nx=16, ny_south=4, ny_merc=6, ny_bipolar=4, nz=4, depth_m=1000.0)
    # Override metrics to unit square in interior so outflow = 0.22 + 0.22 + 0.44 + 0.44 = 1.32
    g.area[:] = 1.0
    g.dyu[:] = 1.0
    g.dxv[:] = 1.0
    g._device.clear()
    ice = SeaIceMEVP(g, SeaIceMEVPParams(dt=1.0, use_cuda_kernel=False), xp=np)
    ny, nx = g.ny, g.nx
    jc, ic = ny // 2, nx // 2
    q = np.zeros((1, ny, nx), dtype=np.float64)
    q[0, jc, ic] = 1.0
    u = np.zeros((ny, nx), dtype=np.float64)
    v = np.zeros((ny, nx), dtype=np.float64)
    u[jc, ic] = 0.22       # east face outflow
    u[jc, ic - 1] = -0.44  # west face outflow
    v[jc, ic] = 0.22       # north face outflow
    v[jc - 1, ic] = -0.44  # south face outflow
    out = ice._advect_2d(q, u, v, dt=1.0)
    assert float(out.min()) >= -1e-15
    assert abs(float(out.sum()) - 1.0) < 1e-14


def test_tripolar_viscosity_q_corner_north_fold_symmetry():
    g = idealized_tripolar(nx=16, ny_south=4, ny_merc=6, ny_bipolar=4, nz=4, depth_m=1000.0)
    p = OceanParams(dt=1800.0, visc_smag=2.0, visc_biharmonic=0.05, grid="tripolar_025")
    m = OceanModel(g, p, np)
    up = u_fold_indices(g.nx, np)
    # Construct reflection-symmetric FP32 north-fold velocity field with nonuniform floats
    rng = np.random.default_rng(7)
    u = rng.uniform(-0.7, 0.7, size=(g.nz, g.ny, g.nx)).astype(np.float32)
    v = rng.uniform(-0.7, 0.7, size=(g.nz, g.ny, g.nx)).astype(np.float32)
    # Enforce exact fold parity on u (odd across u_partner) and v (odd across nx-1-i)
    u[:, -1, :] = np.float32(0.5) * (u[:, -1, :] - u[:, -1, up])
    v[:, -1, :] = np.float32(0.5) * (v[:, -1, :] - v[:, -1, ::-1])
    um, vm, tm = m.g["umask"], m.g["vmask"], m.g["tmask"]
    qmask = um & m.nj_us(um) & vm & m.ex(vm)
    # Test production _viscosity & _biharmonic_viscosity directly
    vu, vv = m._viscosity(u, v, um, vm, tm, qmask)
    bu, bv = m._biharmonic_viscosity(u, v, um, vm, tm, qmask)
    assert np.all(np.isfinite(vu)) and np.all(np.isfinite(vv))
    assert np.all(np.isfinite(bu)) and np.all(np.isfinite(bv))
    # Exact 0.0 ULP pairwise Q-corner symmetry witness
    a = np.zeros((g.nz, g.ny, g.nx), dtype=np.float32)
    a[:, -1, :] = (np.linspace(1.13, 1450.37, g.nx, dtype=np.float32))[None, :]
    a_n = m.nj(a)
    aq = np.float32(0.25) * ((a + m.ex(a_n)) + (m.ex(a) + a_n))
    assert np.array_equal(aq[:, -1, :], aq[:, -1, up])
    assert float(np.max(np.abs(vv[:, -1, :] + vv[:, -1, ::-1]))) == 0.0
    assert float(np.max(np.abs(bv[:, -1, :] + bv[:, -1, ::-1]))) == 0.0


def test_dry_cell_forcing_nan_cannot_corrupt_wet_ocean():
    g = idealized_tripolar(nx=32, ny_south=4, ny_merc=8, ny_bipolar=6, nz=4, depth_m=1000.0)
    g.wet[0, :6] = False
    g.tmask[:, 0, :6] = False
    g._device.clear()
    m = OceanModel(g, OceanParams(dt=1800.0, sponge=False, sss_piston_m_per_day=None, grid="tripolar_025"), np)
    T = np.full((g.nz, g.ny, g.nx), 12.0)
    S = np.full_like(T, 35.0)
    st = m.new_state(T, S)
    fw = np.zeros((g.ny, g.nx))
    fw[0, :6] = np.nan
    qsw = np.full((g.ny, g.nx), 150.0)
    qsw[0, :6] = np.nan
    qns = np.zeros((g.ny, g.nx))
    qns[0, :6] = np.nan
    st2, _ = m.step(st, {"fw": fw, "q_sw": qsw, "q_ns": qns})
    for k, arr in st2.items():
        assert np.all(np.isfinite(arr)), f"Non-finite values in {k} from dry-cell forcing NaN"
    assert float(st2["salt"][g.tmask].min()) > 30.0


def test_warm_saline_ice_melt_conserves_energy():
    # Reproduces: new_state(t_ice_c=0) 0.3 m ice, 75% cover, 300 s step
    g = idealized_tripolar(nx=16, ny_south=4, ny_merc=6, ny_bipolar=4, nz=4, depth_m=1000.0)
    ice = SeaIceMEVP(g, SeaIceMEVPParams(dt=300.0, dynamics=False, use_cuda_kernel=False), xp=np)
    a0 = np.zeros((5, g.ny, g.nx), dtype=np.float64)
    v0 = np.zeros_like(a0)
    a0[0] = np.where(g.wet, 0.75, 0.0)
    v0[0] = a0[0] * 0.3
    st = ice.new_state(a_cat=a0, v_cat=v0, t_ice_c=0.0)
    st2, _ = ice.step(st, {"t_ocn_c": 1.0, "f_sw_down": 150.0})
    d = ice.diagnostics(st2)
    assert abs(d["energy_residual_rel"]) < 1e-13
    assert abs(d["volume_residual_rel"]) < 1e-13


def test_seaice_dry_nan_forcing_and_snowfall_area_closure():
    from arwen_global.ocean_dyn.sea_ice_mevp import RHO_ICE, RHO_SNOW

    g = idealized_tripolar(nx=16, ny_south=4, ny_merc=6, ny_bipolar=4, nz=4, depth_m=1000.0)
    g.wet[0, :4] = False
    g.tmask[:, 0, :4] = False
    g._device.clear()
    ice = SeaIceMEVP(g, SeaIceMEVPParams(dt=1800.0, dynamics=False, use_cuda_kernel=False), xp=np)
    # 1. Ice-free state with NaN land air temperature
    st_free = ice.new_state()
    t_air = np.full((g.ny, g.nx), -5.0)
    t_air[0, 0] = np.nan
    st_free2, _ = ice.step(st_free, {"t_air_c": t_air, "f_sw_down": 120.0})
    assert np.isfinite(ice.diagnostics(st_free2)["energy_residual_rel"])

    # 2. Snowfall + lateral melt area change: exact freshwater mass closure
    a0 = np.zeros((5, g.ny, g.nx), dtype=np.float64)
    v0 = np.zeros_like(a0)
    a0[1] = np.where(g.wet, 0.75, 0.0)
    v0[1] = a0[1] * 0.9
    st = ice.new_state(a_cat=a0, v_cat=v0, t_ice_c=-3.0)
    snow_rate = 1.0e-4  # kg m-2 s-1
    st2, diag = ice.step(st, {"t_ocn_c": 2.0, "snowfall_kg_m2_s": snow_rate, "t_air_c": -2.0})
    dv_i = st2["v_cat"].sum(axis=0) - st["v_cat"].sum(axis=0)
    dv_s = st2["vs_cat"].sum(axis=0) - st["vs_cat"].sum(axis=0)
    # Deposited snow onto pre-melt ice area a0[1]=0.75:
    snow_dep = np.where(g.wet, snow_rate * 1800.0 * 0.75, 0.0)
    expected_fw = -(RHO_ICE * dv_i + RHO_SNOW * dv_s) + snow_dep
    np.testing.assert_allclose(diag["fw_to_ocn_kg_m2"][g.wet], expected_fw[g.wet], rtol=0.0, atol=1e-12)


def test_seaice_rebin_carries_surface_temperature():
    g = idealized_tripolar(nx=16, ny_south=4, ny_merc=6, ny_bipolar=4, nz=4, depth_m=1000.0)
    ice = SeaIceMEVP(g, SeaIceMEVPParams(dt=1800.0, dynamics=False, thermodynamics=False, use_cuda_kernel=False), xp=np)
    a0 = np.zeros((5, g.ny, g.nx), dtype=np.float64)
    v0 = np.zeros_like(a0)
    # 1.0 m thick ice placed in category 0 -> rebins into category 1 (0.6..1.4 m)
    a0[0] = np.where(g.wet, 0.5, 0.0)
    v0[0] = a0[0] * 1.0
    st = ice.new_state(a_cat=a0, v_cat=v0, t_ice_c=-8.0)
    st2, _ = ice.step(st, {})
    assert np.all(st2["t_sf"][0, g.wet] == 0.0)
    np.testing.assert_allclose(st2["t_sf"][1, g.wet], -8.0, atol=1e-14)


def test_all_dry_ocean_produces_finite_books_and_column_fp32_dtype():
    from arwen_global.ocean_dyn.column import implicit_diffusion

    g = idealized_tripolar(nx=16, ny_south=4, ny_merc=6, ny_bipolar=4, nz=4, depth_m=1000.0)
    g.wet[:] = False
    g.tmask[:] = False
    g.umask[:] = False
    g.vmask[:] = False
    g._device.clear()
    m = OceanModel(g, OceanParams(dt=1800.0, grid="tripolar_025", sponge=False), np)
    st = m.new_state(np.zeros((g.nz, g.ny, g.nx)), np.full((g.nz, g.ny, g.nx), 35.0))
    st2, _ = m.step(st, {})
    assert np.all(np.isfinite(st2["books"]))

    # Column implicit_diffusion preserves FP32 dtype and masks dry phi NaN
    phi = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan]], dtype=np.float32)
    h = np.array([[10.0, 0.0], [10.0, 0.0], [10.0, 0.0]], dtype=np.float32)
    kappa = np.full((3, 2), 1e-3, dtype=np.float32)
    out = implicit_diffusion(phi, h, kappa, 1.0, np)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert np.all(out[:, 1] == 0.0)


def test_implicit_diffusion_broadcast_thickness_still_diffuses():
    """A layer thickness given as one row (shape (1, ncol)) for every level silently turned the
    vertical diffusion off (the neighbours below were taken before the row was expanded): [1, 4, 7] came back
    unchanged.  It must equal the same call with the thickness expanded."""
    from arwen_global.ocean_dyn.column import implicit_diffusion

    phi = np.array([[1.0, 1.0], [4.0, 4.0], [7.0, 7.0]])
    kappa = np.full((3, 2), 1.0)
    h_row = np.ones((1, 2))
    got = implicit_diffusion(phi, h_row, kappa, 1.0, np)
    want = implicit_diffusion(phi, np.ones((3, 2)), kappa, 1.0, np)
    assert np.array_equal(got, want)
    assert not np.array_equal(got[:, 0], phi[:, 0])
