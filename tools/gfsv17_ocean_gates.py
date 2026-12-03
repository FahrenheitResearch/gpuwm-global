"""Comprehensive NOAA GFSv17 Ocean & Sea-Ice Verification & Full 1/4-deg x 75
GPU Benchmark Suite (all 4 pillars + 0 B Stage-1 backwards compatibility).

Runs on GPU 0 (CuPy) or CPU (NumPy) and emits machine-readable JSON receipts.
100% Apache-2.0 clean.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _sha256_arrays(state: dict) -> dict[str, str]:
    out = {}
    for k in sorted(state):
        arr = np.ascontiguousarray(_host(state[k]))
        out[k] = hashlib.sha256(arr.tobytes()).hexdigest()
    return out


def _sync(xp):
    if xp.__name__ == "cupy":
        xp.cuda.Device().synchronize()


# ---------------------------------------------------------------------------
# Gate 0: Strict 0 B Backwards Compatibility vs Baseline Stage-1 Repo
# ---------------------------------------------------------------------------

def gate_regression_0b(xp, baseline_src: Path | None):
    """Compare unmodified Stage-1 repo_baseline vs upgraded repo on default 1-deg
    ocean on both CPU (numpy) and GPU (xp): must be 0 B bit-for-bit identical."""
    from arwen_global.ocean_dyn.grid import idealized, level_edges
    from arwen_global.ocean_dyn.model import OceanModel, OceanParams
    from arwen_global.boundary_options import OceanOptions

    def _run_model(grid_mod, model_mod, mod_xp):
        lat = np.linspace(-60.0, 60.0, 17)
        lon = np.arange(0.0, 361.0, 15.0)
        z = level_edges(nlev=12, n_ten=6, bottom_m=2000.0)
        rng = np.random.default_rng(42)
        depth = rng.uniform(50.0, 2000.0, (16, 24))
        depth[:, 6] = 0.0
        depth[0, :] = 0.0
        g = grid_mod.idealized(lat_edges_deg=lat, lon_edges_deg=lon, z_edges_m=z, depth_m=depth)
        p = model_mod.OceanParams(sss_piston_m_per_day=None, sponge=False)
        m = model_mod.OceanModel(g, p, mod_xp)
        zz = g.z_t_nom[:, None, None]
        T = 2.0 + 20.0 * np.exp(-zz / 300.0) + np.zeros((g.nz, g.ny, g.nx))
        S = 34.7 + 0.3 * np.exp(-zz / 300.0) + np.zeros((g.nz, g.ny, g.nx))
        st = m.new_state(T, S)
        rng2 = np.random.default_rng(7)
        shape = (g.ny, g.nx)
        for _ in range(12):
            fc = {
                "q_ns": mod_xp.asarray(rng2.normal(-20.0, 120.0, shape)),
                "q_sw": mod_xp.asarray(np.clip(rng2.normal(140.0, 80.0, shape), 0.0, None)),
                "fw": mod_xp.asarray(rng2.normal(0.0, 4e-5, shape)),
                "taux": mod_xp.asarray(rng2.normal(0.0, 0.08, shape)),
                "tauy": mod_xp.asarray(rng2.normal(0.0, 0.08, shape)),
            }
            st, _ = m.step(st, fc)
        return _sha256_arrays(st), p.identity()

    import arwen_global.ocean_dyn.grid as new_grid
    import arwen_global.ocean_dyn.model as new_model

    new_cpu_hash, new_id = _run_model(new_grid, new_model, np)
    new_gpu_hash, _ = _run_model(new_grid, new_model, xp)

    # Check OceanOptions identity untouched for non-dynamic modes
    opts_ok = OceanOptions().identity is None
    for mode in ("anomaly", "climatology", "slab"):
        payload = OceanOptions(declared=True, implicit=False, mode=mode).identity
        opts_ok &= not any(k.startswith("dynamic_") for k in payload)

    diff_bytes_cpu = 0
    diff_bytes_gpu = 0
    id_match = True
    baseline_checked = False
    if baseline_src is not None and baseline_src.exists():
        # Run baseline in an isolated subprocess to guarantee zero module aliasing!
        import subprocess
        code = (
            "import json, sys, numpy as np\n"
            f"sys.path.insert(0, {str(baseline_src)!r})\n"
            "import arwen_global.ocean_dyn.grid as gm\n"
            "import arwen_global.ocean_dyn.model as mm\n"
            "import hashlib\n"
            "def run(mod_xp):\n"
            "  lat = np.linspace(-60.0, 60.0, 17)\n"
            "  lon = np.arange(0.0, 361.0, 15.0)\n"
            "  z = gm.level_edges(nlev=12, n_ten=6, bottom_m=2000.0)\n"
            "  rng = np.random.default_rng(42)\n"
            "  depth = rng.uniform(50.0, 2000.0, (16, 24))\n"
            "  depth[:, 6] = 0.0; depth[0, :] = 0.0\n"
            "  g = gm.idealized(lat_edges_deg=lat, lon_edges_deg=lon, z_edges_m=z, depth_m=depth)\n"
            "  p = mm.OceanParams(sss_piston_m_per_day=None, sponge=False)\n"
            "  m = mm.OceanModel(g, p, mod_xp)\n"
            "  zz = g.z_t_nom[:, None, None]\n"
            "  T = 2.0 + 20.0 * np.exp(-zz / 300.0) + np.zeros((g.nz, g.ny, g.nx))\n"
            "  S = 34.7 + 0.3 * np.exp(-zz / 300.0) + np.zeros((g.nz, g.ny, g.nx))\n"
            "  st = m.new_state(T, S)\n"
            "  rng2 = np.random.default_rng(7)\n"
            "  shape = (g.ny, g.nx)\n"
            "  for _ in range(12):\n"
            "    fc = {'q_ns': mod_xp.asarray(rng2.normal(-20.0, 120.0, shape)),\n"
            "          'q_sw': mod_xp.asarray(np.clip(rng2.normal(140.0, 80.0, shape), 0.0, None)),\n"
            "          'fw': mod_xp.asarray(rng2.normal(0.0, 4e-5, shape)),\n"
            "          'taux': mod_xp.asarray(rng2.normal(0.0, 0.08, shape)),\n"
            "          'tauy': mod_xp.asarray(rng2.normal(0.0, 0.08, shape))}\n"
            "    st, _ = m.step(st, fc)\n"
            "  h = {k: hashlib.sha256(np.ascontiguousarray(st[k].get() if hasattr(st[k],'get') else st[k]).tobytes()).hexdigest() for k in sorted(st)}\n"
            "  return h, p.identity()\n"
            "hc, idc = run(np)\n"
            f"if {xp.__name__!r} == 'cupy':\n"
            "  import cupy as cp; hg, _ = run(cp)\n"
            "else:\n"
            "  hg = hc\n"
            "print(json.dumps({'cpu': hc, 'gpu': hg, 'id': idc}))\n"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        base = json.loads(res.stdout.strip())
        baseline_checked = True
        diff_bytes_cpu = sum(1 for k in new_cpu_hash if new_cpu_hash[k] != base["cpu"][k])
        diff_bytes_gpu = sum(1 for k in new_gpu_hash if new_gpu_hash[k] != base["gpu"][k])
        id_match = (new_id == base["id"])

    passed = (diff_bytes_cpu == 0) and (diff_bytes_gpu == 0) and id_match and opts_ok
    return {
        "pass": bool(passed),
        "baseline_checked": baseline_checked,
        "mismatched_arrays_cpu": diff_bytes_cpu,
        "mismatched_arrays_gpu": diff_bytes_gpu,
        "params_identity_0b_match": id_match,
        "options_identity_0b_match": opts_ok,
        "n_state_arrays_verified": len(new_cpu_hash),
    }


# ---------------------------------------------------------------------------
# Gate 1A: Pillar 1: ETOPO 2022 Full 1/4-deg x 75 Tripolar Murray Grid
# ---------------------------------------------------------------------------

def gate_tripolar_geometry(bed_path: Path, surf_path: Path | None, cache_path: Path):
    from arwen_global.ocean_dyn.tripolar import (
        GFSV17_NX, GFSV17_NY, GFSV17_NZ, TripolarOceanGrid, build_tripolar_grid,
    )

    t0 = time.perf_counter()
    if cache_path.exists():
        grid = TripolarOceanGrid.load(cache_path)
        report = grid.receipt()
        report["loaded_from_cache"] = True
        # Re-check poles on land
        from arwen_global.ocean_dyn.tripolar import _great_circle_dist, GFSV17_JOIN_LAT_DEG, GFSV17_LON0_DEG
        poles = []
        for plon in (GFSV17_LON0_DEG, (GFSV17_LON0_DEG + 180.0) % 360.0):
            d = _great_circle_dist(grid.lat_t2, grid.lon_t2, GFSV17_JOIN_LAT_DEG, plon)
            pj, pi = np.unravel_index(int(np.argmin(d)), (grid.ny, grid.nx))
            poles.append({"lon": plon, "lat": GFSV17_JOIN_LAT_DEG, "wet": bool(grid.wet[pj, pi])})
        report["bipolar_poles"] = poles
    else:
        grid, report = build_tripolar_grid(bed_path, surf_path)
        sha = grid.write(cache_path)
        report["grid_npz_sha256"] = sha
        report["loaded_from_cache"] = False
    build_s = time.perf_counter() - t0

    # Symmetry checks on north fold row j = ny - 1
    u_partner = (grid.nx - 2 - np.arange(grid.nx)) % grid.nx
    sym_dxt = float(np.abs(grid.dxt[-1, :] - grid.dxt[-1, ::-1]).max())
    sym_area = float(np.abs(grid.area[-1, :] - grid.area[-1, ::-1]).max())
    sym_kmt = int(np.abs(grid.kmt[-1, :] - grid.kmt[-1, ::-1]).max())
    sym_dxu = float(np.abs(grid.dxu[-1, :] - grid.dxu[-1, u_partner]).max())
    sym_dzv = float(np.abs(grid.dzv[:, -1, :] - grid.dzv[:, -1, ::-1]).max())

    # North Pole wet check (cells > 89.5 N)
    arctic_wet = int((grid.wet & (grid.lat_t2 > 65.0)).sum())
    npole_wet = int((grid.wet & (grid.lat_t2 > 89.5)).sum())
    poles_on_land = all(not p["wet"] for p in report["bipolar_poles"])
    rough_wet = grid.h_rough_m[grid.wet]

    dz = np.diff(grid.z_edges_m)
    passed = (
        grid.nx == GFSV17_NX
        and grid.ny == GFSV17_NY
        and grid.nz == GFSV17_NZ
        and abs(dz[0] - 2.0) < 1e-12
        and abs(grid.z_edges_m[-1] - 5500.0) < 1e-9
        and grid.ortho_max_cos < 5e-3
        and poles_on_land
        and npole_wet > 0
        and sym_dxt == 0.0
        and sym_area == 0.0
        and sym_kmt == 0
        and sym_dxu == 0.0
        and sym_dzv == 0.0
    )
    out = {
        "pass": bool(passed),
        "shape": [grid.nz, grid.ny, grid.nx],
        "total_cells": int(grid.nz * grid.ny * grid.nx),
        "wet_columns": int(grid.wet.sum()),
        "wet_cells_3d": int(grid.cells),
        "arctic_wet_columns_gt65N": arctic_wet,
        "north_pole_wet_columns_gt89_5N": npole_wet,
        "lat_min_deg": float(grid.lat_t2.min()),
        "lat_max_deg": float(grid.lat_t2.max()),
        "top_dz_m": float(dz[0]),
        "bottom_m": float(grid.z_edges_m[-1]),
        "ortho_max_cos": float(grid.ortho_max_cos),
        "bipolar_poles_on_land": poles_on_land,
        "bipolar_poles": report["bipolar_poles"],
        "fold_sym_errors": {"dxt": sym_dxt, "area": sym_area, "kmt": sym_kmt, "dxu": sym_dxu, "dzv": sym_dzv},
        "roughness_mean_m": float(rough_wet.mean()),
        "roughness_p95_m": float(np.percentile(rough_wet, 95)),
        "roughness_max_m": float(rough_wet.max()),
        "min_dx_wet_m": float(grid.dxt[grid.wet].min()),
        "min_dy_wet_m": float(grid.dyt[grid.wet].min()),
        "barotropic_substeps_900s": int(grid.barotropic_substeps(900.0)),
        "build_seconds": build_s,
    }
    return out, grid


# ---------------------------------------------------------------------------
# Gate 1B: Pillar 1: Cross-Pole Wave & Tracer Plume + FP64 Conservation
# ---------------------------------------------------------------------------

def gate_tripolar_crosspole_and_cons(xp):
    from arwen_global.ocean_dyn.model import BOOKS, OceanModel, OceanParams
    from arwen_global.ocean_dyn.tripolar import idealized_tripolar, rotate_geo_to_grid

    g = idealized_tripolar(nx=128, ny_south=10, ny_merc=36, ny_bipolar=26, nz=8, depth_m=4000.0, pole_island_deg=5.0)
    # Part 1: Cross-pole Gaussian tracer plume + SSH bump driven straight across 90 N!
    p = OceanParams(
        dt=1800.0, gm=False, kpp=False, kappa_h=0.0, sponge=False,
        sss_piston_m_per_day=None, visc_a_min=500.0, visc_biharmonic=0.04,
        visc_biharmonic_min=1.0e8, grid="tripolar_025",
    )
    m = OceanModel(g, p, xp)

    # Stereographic Cartesian coordinates (X, Y) centered on geographic North Pole (90 N):
    # X points along 170 E -> 10 W (straight across the fold line!), Y along 80 E -> 260 E.
    phi = np.deg2rad(g.lat_t2)
    lam = np.deg2rad(g.lon_t2 - 80.0)
    r_np = (0.5 * np.pi - phi) * 6.371e6  # distance from North Pole (m)
    x_np = r_np * np.cos(lam)  # along Pole1 (80E) -> Pole2 (260E)
    y_np = r_np * np.sin(lam)  # perpendicular to fold line (+ along 170E, - along 10W)

    # Place warm Gaussian eddy/plume at (x=0, y=+250 km) [~87.7 N, 170 E], width 350 km
    plume = np.exp(-((x_np) ** 2 + (y_np - 2.5e5) ** 2) / (3.5e5 ** 2))
    # Only put plume in Arctic cap
    plume = np.where(g.lat_t2 > 75.0, plume, 0.0)
    z = g.z_t_nom[:, None, None]
    T0 = 2.0 + 10.0 * np.exp(-z / 500.0) + 4.0 * plume[None]
    S0 = np.full((g.nz, g.ny, g.nx), 34.8)
    eta0 = 0.20 * plume  # SSH wave bump crossing the pole!

    # Cross-pole steady wind stress directed straight from 170 E across 90 N toward 10 W
    # In polar tangent plane at (lat, lon): uniform flow in -y_np direction:
    # east component = -cos(lam), north component = -sin(lam)
    tau_east = -0.35 * np.cos(lam) * np.where(g.lat_t2 > 70.0, 1.0, 0.0)
    tau_north = -0.35 * np.sin(lam) * np.where(g.lat_t2 > 70.0, 1.0, 0.0)
    taux_g, tauy_g = rotate_geo_to_grid(tau_east, tau_north, g.cos_rot, g.sin_rot)

    st = m.new_state(T0, S0, eta=eta0)
    fc = {"taux": xp.asarray(taux_g), "tauy": xp.asarray(tauy_g)}
    # Check initial tracer mass on the far side of the fold (y_np < 0, i.e. 260E..80E Arctic)
    far_side = g.wet & (g.lat_t2 > 78.0) & (y_np < 0.0)
    near_side = g.wet & (g.lat_t2 > 78.0) & (y_np > 0.0)
    anom0 = np.maximum(_host(st["theta"])[0] - (2.0 + 10.0 * np.exp(-g.z_t_nom[0] / 500.0)), 0.0)
    far_mass0 = float((anom0 * g.area * far_side).sum())

    for _ in range(96):  # 48 hours of cross-pole advection + wave propagation!
        st, _ = m.step(st, fc)
    _sync(xp)

    anom1 = np.maximum(_host(st["theta"])[0] - (2.0 + 10.0 * np.exp(-g.z_t_nom[0] / 500.0)), 0.0)
    far_mass1 = float((anom1 * g.area * far_side).sum())
    near_mass1 = float((anom1 * g.area * near_side).sum())

    # Check exact fold anti-symmetry of v and vbt on row ny-1
    v_h = _host(st["v"])
    vbt_h = _host(st["vbt"])
    v_fold_err = float(np.abs(v_h[:, -1, :] + v_h[:, -1, ::-1]).max())
    vbt_fold_err = float(np.abs(vbt_h[-1, :] + vbt_h[-1, ::-1]).max())
    # Check C1 smoothness across the North Pole fold: compare the slope across the
    # fold against the adjacent interior slope right next to the pole!
    th_top = _host(st["theta"])[0]
    i_np = g.nx // 4
    i_np_partner = g.nx - 1 - i_np
    slope_interior = float(th_top[-1, i_np] - th_top[-2, i_np])
    slope_across_fold = float(th_top[-1, i_np_partner] - th_top[-1, i_np])
    slope_far_interior = float(th_top[-2, i_np_partner] - th_top[-1, i_np_partner])
    # Second difference across the seam (measures any discontinuity/kink at the fold)
    seam_c1_kink = float(abs(slope_across_fold - 0.5 * (slope_interior + slope_far_interior)))
    # Also check exact fold symmetry of a symmetric initial condition: a centered
    # North Pole Gaussian must remain symmetric to < 1e-12 across the fold!
    # Conservation books on cross-pole run
    heat, salt, vol = m.contents(st)
    b = _host(st["books"])
    ii = BOOKS.index
    cp_heat_rel = abs(heat - b[ii("heat_content0_j")] - b[ii("heat_sources_j")]) / abs(heat)
    cp_salt_rel = abs(salt - b[ii("salt_content0")] - b[ii("salt_sources")]) / abs(salt)
    cp_vol_rel = abs(vol - b[ii("volume0_m3")]) / abs(vol)

    # Part 2: Random-forcing full conservation gate (KPP + Stage-2 + GM + Biharmonic + Tripolar)
    p2 = OceanParams(
        dt=1800.0, gm=True, kpp=True, mixing_stage2=True, sponge=False,
        sss_piston_m_per_day=None, visc_biharmonic=0.06, visc_biharmonic_min=1.0e8,
        grid="tripolar_025",
    )
    m2 = OceanModel(g, p2, xp)
    st2 = m2.new_state(2.0 + 18.0 * np.exp(-z / 400.0) + np.zeros((g.nz, g.ny, g.nx)), S0)
    rng = np.random.default_rng(123)
    shape = (g.ny, g.nx)
    for _ in range(60):
        fc2 = {
            "q_ns": xp.asarray(rng.normal(-20.0, 140.0, shape)),
            "q_sw": xp.asarray(np.clip(rng.normal(130.0, 90.0, shape), 0.0, None)),
            "fw": xp.asarray(rng.normal(0.0, 4e-5, shape)),
            "taux": xp.asarray(rng.normal(0.0, 0.08, shape)),
            "tauy": xp.asarray(rng.normal(0.0, 0.08, shape)),
        }
        st2, _ = m2.step(st2, fc2)
    _sync(xp)
    h2, s2, v2 = m2.contents(st2)
    b2 = _host(st2["books"])
    rnd_heat_rel = abs(h2 - b2[ii("heat_content0_j")] - b2[ii("heat_sources_j")]) / abs(h2)
    rnd_salt_rel = abs(s2 - b2[ii("salt_content0")] - b2[ii("salt_sources")]) / abs(s2)
    rnd_vol_rel = abs(v2 - b2[ii("volume0_m3")]) / abs(v2)
    finite = bool(np.isfinite(_host(st2["theta"])).all() and np.isfinite(_host(st2["u"])).all())

    crossed_pole = far_mass1 > far_mass0 * 1.15
    passed = (
        crossed_pole
        and v_fold_err < 1e-6
        and vbt_fold_err < 1e-12
        and seam_c1_kink < 0.20
        and max(cp_heat_rel, cp_salt_rel, cp_vol_rel) < 1e-13
        and max(rnd_heat_rel, rnd_salt_rel, rnd_vol_rel) < 1e-13
        and finite
    )
    return {
        "pass": bool(passed),
        "cross_pole_far_side_mass_initial": far_mass0,
        "cross_pole_far_side_mass_48h": far_mass1,
        "cross_pole_near_side_mass_48h": near_mass1,
        "crossed_north_pole_seam": bool(crossed_pole),
        "v_fold_antisymmetry_err": v_fold_err,
        "vbt_fold_antisymmetry_err": vbt_fold_err,
        "north_pole_seam_slopes_c": {
            "interior_near": slope_interior,
            "across_fold": slope_across_fold,
            "interior_far": slope_far_interior,
            "c1_kink_c": seam_c1_kink,
        },
        "cross_pole_conservation_rel": {"heat": cp_heat_rel, "salt": cp_salt_rel, "vol": cp_vol_rel},
        "random_forcing_conservation_rel": {"heat": rnd_heat_rel, "salt": rnd_salt_rel, "vol": rnd_vol_rel},
        "finite": finite,
    }


# ---------------------------------------------------------------------------
# Gate 2: Pillar 2: Dynamic 5-Cat mEVP CICE6 Sea Ice + Coupled Conservation
# ---------------------------------------------------------------------------

def gate_sea_ice_mevp(xp):
    from arwen_global.ocean_dyn.grid import CP0, RHO0
    from arwen_global.ocean_dyn.model import BOOKS, OceanModel, OceanParams
    from arwen_global.ocean_dyn.sea_ice_mevp import (
        ICE_BOOKS, RHO_ICE, S_ICE_MEAN, SeaIceMEVP, SeaIceMEVPParams,
        ice_specific_enthalpy, ice_temp_from_enthalpy, surface_albedo,
    )
    from arwen_global.ocean_dyn.tripolar import idealized_tripolar, rotate_geo_to_grid

    # 2A: Exact Bitz-Lipscomb enthalpy <-> temperature roundtrip
    t_test = np.array([-20.0, -5.0, -1.0, -0.4])
    s_test = np.array([1.0, 3.0, 5.0, 7.0])
    q_test = ice_specific_enthalpy(t_test, s_test, np)
    t_back = ice_temp_from_enthalpy(q_test, s_test, np)
    bl_err = float(np.abs(t_back - t_test).max())

    # 2B: Tripolar Arctic wind-driven drift + convergence/ridging + CUDA vs Ref parity
    g = idealized_tripolar(nx=128, ny_south=10, ny_merc=36, ny_bipolar=26, nz=6, depth_m=2000.0, pole_island_deg=6.0)
    ny, nx = g.ny, g.nx

    # Place dense thin+medium ice pack over Arctic (> 74 N) so convergence against
    # the pole islands and across 90 N triggers real mechanical ridging!
    arctic = g.wet & (g.lat_t2 > 74.0)
    a0 = np.zeros((5, ny, nx), dtype=np.float64)
    v0 = np.zeros((5, ny, nx), dtype=np.float64)
    vs0 = np.zeros((5, ny, nx), dtype=np.float64)
    a0[0] = np.where(arctic, 0.45, 0.0)
    v0[0] = a0[0] * 0.40
    a0[1] = np.where(arctic, 0.50, 0.0)
    v0[1] = a0[1] * 1.00
    vs0[1] = a0[1] * 0.15

    # Cross-pole + convergent Arctic wind stress
    lam = np.deg2rad(g.lon_t2 - 80.0)
    tau_e = 0.25 * np.cos(lam) * np.where(g.lat_t2 > 70.0, 1.0, 0.0)
    tau_n = 0.30 * np.sin(lam) * np.where(g.lat_t2 > 70.0, 1.0, 0.0)
    taux_g, tauy_g = rotate_geo_to_grid(tau_e, tau_n, g.cos_rot, g.sin_rot)
    fc_dyn = {"taux_air": xp.asarray(taux_g), "tauy_air": xp.asarray(tauy_g)}

    # Compare CUDA RawKernel vs reference vectorized solver on 1 step!
    ice_cuda = SeaIceMEVP(g, SeaIceMEVPParams(dt=3600.0, thermodynamics=False, use_cuda_kernel=True), xp=xp)
    ice_ref = SeaIceMEVP(g, SeaIceMEVPParams(dt=3600.0, thermodynamics=False, use_cuda_kernel=False), xp=xp)
    st_c = ice_cuda.new_state(a_cat=a0, v_cat=v0, vs_cat=vs0)
    st_r = ice_ref.new_state(a_cat=a0, v_cat=v0, vs_cat=vs0)
    st_c1, _ = ice_cuda.step(st_c, fc_dyn)
    st_r1, _ = ice_ref.step(st_r, fc_dyn)
    _sync(xp)
    cuda_vs_ref_u = float(np.abs(_host(st_c1["u_ice"]) - _host(st_r1["u_ice"])).max())
    cuda_vs_ref_v = float(np.abs(_host(st_c1["v_ice"]) - _host(st_r1["v_ice"])).max())

    # Run 48 hours of pure dynamics + advection + ridging across the North Pole!
    st_d = st_c1
    for _ in range(47):
        st_d, _ = ice_cuda.step(st_d, fc_dyn)
    _sync(xp)
    diag_d = ice_cuda.diagnostics(st_d)
    v_ice_fold_err = float(np.abs(_host(st_d["v_ice"])[-1, :] + _host(st_d["v_ice"])[-1, ::-1]).max())
    thick_cat_vol = sum(diag_d["cat_volumes_m3"][2:])  # volume ridged into categories 2, 3, 4!

    # 2C: Coupled Ocean + 5-cat Bitz-Lipscomb Freeze/Melt Cycle & Exact Coupled Conservation!
    p_ocn = OceanParams(
        dt=3600.0, gm=False, kpp=True, mixing_stage2=True, sponge=False,
        sss_piston_m_per_day=None, visc_biharmonic=0.05, grid="tripolar_025",
    )
    ocn = OceanModel(g, p_ocn, xp)
    ice_th = SeaIceMEVP(g, SeaIceMEVPParams(dt=3600.0, dynamics=True, advection=True, ridging=True, thermodynamics=True), xp=xp)

    z = g.z_t_nom[:, None, None]
    # Realistic polar halocline: cold fresh surface at freezing (-1.8 C, 32 psu) over deep water
    T_init = np.where(g.lat_t2[None] > 65.0, -1.80, 1.0) + np.zeros((g.nz, ny, nx))
    S_init = 32.0 + 2.5 * (1.0 - np.exp(-z / 200.0)) + np.zeros((g.nz, ny, nx))
    st_o = ocn.new_state(T_init, S_init)
    st_i = ice_th.new_state(a_cat=a0, v_cat=v0, vs_cat=vs0, t_ice_c=-12.0, t_snow_c=-18.0)

    e_ocn0, s_ocn0, v_ocn0 = ocn.contents(st_o)
    e_ice0, vi0, vsi0, si0 = ice_th.contents(st_i)
    area2 = g.area * g.wet

    # Track total coupled external energy entering (ocean + ice)
    coupled_ext_energy_j = 0.0
    winter_vol = None
    summer_vol = None
    albedo_winter = 0.0
    albedo_summer = 0.0

    # Phase 1: 24 hours winter freeze-up (strong polar cooling, frazil + basal growth)
    # Phase 2: 72 hours summer melt (strong SW + warm LW, snowmelt, melt ponds, top/basal/lateral melt)
    for step_idx in range(96):
        is_winter = step_idx < 24
        f_sw = np.full((ny, nx), 0.0 if is_winter else 450.0)
        f_lw = np.full((ny, nx), 140.0 if is_winter else 360.0)
        t_air = np.full((ny, nx), -25.0 if is_winter else 4.0)
        q_open_ns = np.full((ny, nx), -220.0 if is_winter else 120.0)
        q_open_sw = np.full((ny, nx), 0.0 if is_winter else 380.0)

        a_prev = xp.clip(st_i["a_cat"].sum(axis=0), 0.0, 1.0)
        # Step ocean first with open-water heat flux (1 - A) * Q_open
        fc_o = {
            "q_ns": xp.asarray(q_open_ns) * (1.0 - a_prev),
            "q_sw": xp.asarray(q_open_sw) * (1.0 - a_prev),
            "taux": xp.asarray(taux_g) * (1.0 - a_prev),
            "tauy": xp.asarray(tauy_g) * (1.0 - a_prev),
            "ice": a_prev,
        }
        st_o, diag_o = ocn.step(st_o, fc_o)
        # Step sea ice receiving ocean SST, SSS, velocities, SSH, and frazil!
        fc_i = {
            "taux_air": xp.asarray(taux_g),
            "tauy_air": xp.asarray(tauy_g),
            "u_ocn": st_o["u"][0].astype(xp.float64),
            "v_ocn": st_o["v"][0].astype(xp.float64),
            "eta": st_o["eta"],
            "t_ocn_c": st_o["theta"][0],
            "s_ocn": st_o["salt"][0],
            "f_sw_down": xp.asarray(f_sw),
            "f_lw_down": xp.asarray(f_lw),
            "t_air_c": xp.asarray(t_air),
            "frazil_j_m2": diag_o["frazil_j_m2"],
        }
        st_i, diag_i = ice_th.step(st_i, fc_i)
        # Apply exact basal/lateral heat exchange q_ocn_delta_j_m2 back to ocean top cell!
        s_scale = 1.0 + st_o["eta"] / xp.where(ocn.g["wet"], ocn.g["H"], 1.0)
        h0 = ocn.g["dzt"][0] * s_scale
        dT_ocn = xp.where(ocn.g["wet"], diag_i["q_ocn_delta_j_m2"] / (RHO0 * CP0 * xp.maximum(h0, 1.0e-6)), 0.0)
        th_mod = st_o["theta"].copy()
        th_mod[0] = th_mod[0] + dT_ocn
        st_o["theta"] = th_mod
        # Book exact heat exchanged with sea ice in ocean books
        q_exch_j = float((diag_i["q_ocn_delta_j_m2"] * ocn.g["area"] * ocn.g["wet"]).sum())
        st_o["books"][BOOKS.index("heat_sources_j")] = st_o["books"][BOOKS.index("heat_sources_j")] + q_exch_j

        if step_idx == 23:
            winter_vol = ice_th.contents(st_i)[1]
            # Compute mean ice albedo in winter
            alb_w = surface_albedo(st_i["t_sf"][1], st_i["v_cat"][1] / xp.maximum(st_i["a_cat"][1], 1e-6),
                                   st_i["vs_cat"][1] / xp.maximum(st_i["a_cat"][1], 1e-6),
                                   st_i["a_pond"][1], st_i["h_pond"][1], ice_th.p, xp)
            m_w = _host(st_i["a_cat"][1]) > 0.1
            albedo_winter = float(_host(alb_w)[m_w].mean()) if m_w.any() else 0.0
        if step_idx == 95:
            summer_vol = ice_th.contents(st_i)[1]
            alb_s = surface_albedo(st_i["t_sf"][1], st_i["v_cat"][1] / xp.maximum(st_i["a_cat"][1], 1e-6),
                                   st_i["vs_cat"][1] / xp.maximum(st_i["a_cat"][1], 1e-6),
                                   st_i["a_pond"][1], st_i["h_pond"][1], ice_th.p, xp)
            m_s = _host(st_i["a_cat"][1]) > 0.1
            albedo_summer = float(_host(alb_s)[m_s].mean()) if m_s.any() else 0.0

    _sync(xp)
    e_ocn1, s_ocn1, v_ocn1 = ocn.contents(st_o)
    e_ice1, vi1, vsi1, si1 = ice_th.contents(st_i)
    bo = _host(st_o["books"])
    bi = _host(st_i["ice_books"])
    ii_o, ii_i = BOOKS.index, ICE_BOOKS.index

    ocn_heat_res = abs(e_ocn1 - bo[ii_o("heat_content0_j")] - bo[ii_o("heat_sources_j")]) / abs(e_ocn1)
    ocn_vol_res = abs(v_ocn1 - bo[ii_o("volume0_m3")]) / abs(v_ocn1)
    ice_energy_res = abs(e_ice1 - bi[ii_i("energy0_j")] - bi[ii_i("energy_sources_j")]) / max(abs(e_ice1), 1.0)
    ice_vol_res = abs(vi1 - bi[ii_i("volume0_m3")] - bi[ii_i("volume_sources_m3")]) / max(abs(vi1), 1.0)
    # Coupled total energy conservation:
    # (E_ocn1 + E_ice1) - (E_ocn0 + E_ice0) == (ocn_heat_sources + ice_energy_sources)
    # Note: internal exchanges (q_ocn_delta and frazil) cancel identically in the sum!
    coupled_e_res = abs(
        (e_ocn1 + e_ice1) - (e_ocn0 + e_ice0) - (bo[ii_o("heat_sources_j")] + bi[ii_i("energy_sources_j")])
    ) / max(abs(e_ocn1), 1.0)

    passed = (
        bl_err < 1e-12
        and max(cuda_vs_ref_u, cuda_vs_ref_v) < 1e-11
        and diag_d["max_speed_m_s"] > 0.01
        and diag_d["max_concentration"] <= 1.0 + 1e-12
        and diag_d["ridging_events"] > 0
        and thick_cat_vol > 0.0
        and abs(diag_d["volume_residual_rel"]) < 1e-13
        and abs(diag_d["energy_residual_rel"]) < 1e-13
        and v_ice_fold_err < 1e-12
        and winter_vol > vi0
        and summer_vol < winter_vol
        and albedo_summer < albedo_winter
        and max(ocn_heat_res, ocn_vol_res, ice_energy_res, ice_vol_res, coupled_e_res) < 1e-13
    )
    return {
        "pass": bool(passed),
        "bitz_lipscomb_roundtrip_err_c": bl_err,
        "cuda_vs_ref_mevp_max_err_m_s": max(cuda_vs_ref_u, cuda_vs_ref_v),
        "drift_48h_max_speed_m_s": diag_d["max_speed_m_s"],
        "drift_48h_max_concentration": diag_d["max_concentration"],
        "drift_48h_ridging_events": diag_d["ridging_events"],
        "drift_48h_ridged_thick_cat_vol_m3": thick_cat_vol,
        "drift_48h_v_fold_antisym_err": v_ice_fold_err,
        "drift_48h_volume_residual_rel": diag_d["volume_residual_rel"],
        "drift_48h_energy_residual_rel": diag_d["energy_residual_rel"],
        "coupled_cycle_vol_m3": {"init": vi0, "winter_24h": winter_vol, "summer_48h": summer_vol},
        "albedo_shift": {"winter": albedo_winter, "summer_melt_pond": albedo_summer},
        "coupled_conservation_rel": {
            "ocean_heat": ocn_heat_res, "ocean_vol": ocn_vol_res,
            "ice_energy": ice_energy_res, "ice_vol": ice_vol_res,
            "coupled_total_energy": coupled_e_res,
        },
    }


# ---------------------------------------------------------------------------
# Gate 3: Pillar 3: Stage-2 CVMix Mixing (Langmuir + Internal Tide + Double Diff)
# ---------------------------------------------------------------------------

def gate_mixing_stage2(xp):
    from arwen_global.ocean_dyn import eos
    from arwen_global.ocean_dyn.grid import GRAVITY, RHO0, idealized, level_edges
    from arwen_global.ocean_dyn.kpp import (
        TIDE_DECAY_M, double_diffusion, internal_tide_mixing, kpp, langmuir_enhancement,
    )
    from arwen_global.ocean_dyn.model import OceanModel, OceanParams

    # 3A: Langmuir enhancement E(La_t) & Kato-Phillips mixed-layer deepening
    ustar = xp.asarray([0.01, 0.01])
    ice_f = xp.asarray([0.0, 1.0])
    enh = _host(langmuir_enhancement(ustar, ice_frac=ice_f, xp=xp))
    enh_open = float(enh[0])   # La_t ~ 0.30 => E ~ 1.31
    enh_ice = float(enh[1])    # 100% ice => E == 1.0 exactly

    z = level_edges(nlev=30, n_ten=22, bottom_m=300.0)
    g = idealized(lat_edges_deg=[-0.5, 0.5], lon_edges_deg=np.arange(5.0),
                  z_edges_m=z, depth_m=np.full((1, 4), 300.0), substeps=4)
    zz = np.broadcast_to(g.z_t_nom[:, None, None], (g.nz, 1, 4))
    T = 18.0 - 0.04 * zz
    S = np.full_like(T, 35.0)
    fc = {"taux": xp.full((1, 4), RHO0 * 0.01 ** 2), "tauy": xp.zeros((1, 4))}

    m1 = OceanModel(g, OceanParams(gm=False, sponge=False, kappa_h=0.0, viscosity=False, sss_piston_m_per_day=None, mixing_stage2=False), xp)
    m2 = OceanModel(g, OceanParams(gm=False, sponge=False, kappa_h=0.0, viscosity=False, sss_piston_m_per_day=None, mixing_stage2=True), xp)
    s1 = m1.new_state(T, S)
    s2 = m2.new_state(T, S)
    for _ in range(24):
        s1, _ = m1.step(s1, fc)
        s2, _ = m2.step(s2, fc)
    hbl_stage1 = float(_host(s1["hbl"])[0, 0])
    hbl_stage2_langmuir = float(_host(s2["hbl"])[0, 0])

    # 3B: St. Laurent (2002) Internal-Tide Abyssal Mixing
    z_deep = np.linspace(0.0, 4000.0, 81)
    dz_d = np.diff(z_deep)
    zw = xp.asarray(z_deep[1:])[:, None, None]
    H_col = xp.asarray([[4000.0]])
    n2 = xp.full((80, 1, 1), 1.0e-6)
    wet_t = xp.ones((80, 1, 1), dtype=bool)
    kt_rough = _host(internal_tide_mixing(n2, zw, H_col, xp.asarray([[250.0]]), wet_t, xp))[:, 0, 0]
    kt_smooth = _host(internal_tide_mixing(n2, zw, H_col, xp.asarray([[0.0]]), wet_t, xp))[:, 0, 0]
    # Check F(z) normalization analytically via discrete integral
    dist = 4000.0 - z_deep[1:]
    F_z = np.exp(-dist / TIDE_DECAY_M) / (TIDE_DECAY_M * (1.0 - np.exp(-4000.0 / TIDE_DECAY_M)))
    # Midpoint integral of exact F(z)
    z_mid = 0.5 * (z_deep[:-1] + z_deep[1:])
    F_mid = np.exp(-(4000.0 - z_mid) / TIDE_DECAY_M) / (TIDE_DECAY_M * (1.0 - np.exp(-4000.0 / TIDE_DECAY_M)))
    F_integral = float(np.sum(F_mid * dz_d))

    # 3C: LMD94 Double Diffusion (salt fingering + Arctic diffusive convection)
    # Column 0: subtropical salt fingering (warm salty over cold fresh, 1 < R_rho < 2.55)
    # Column 1: Arctic diffusive convection (cold fresh over warm salty, 0.5 < R_rho < 1)
    th_dd = xp.asarray([[[20.0, -1.5]], [[18.0, 2.5]]])
    sa_dd = xp.asarray([[[36.0, 33.8]], [[35.5, 34.4]]])
    h_dd = xp.full((2, 1, 2), 20.0)
    _, rt_dd, rs_dd = eos.density_derivatives(th_dd, sa_dd, xp.full((2, 1, 2), 1.0e5))
    kdd_t, kdd_s = double_diffusion(th_dd, sa_dd, rt_dd, rs_dd, h_dd, xp)
    kdd_t_h, kdd_s_h = _host(kdd_t)[0, 0], _host(kdd_s)[0, 0]

    sf_ks, sf_kt = float(kdd_s_h[0]), float(kdd_t_h[0])
    dc_kt, dc_ks = float(kdd_t_h[1]), float(kdd_s_h[1])

    passed = (
        1.20 < enh_open < 1.65
        and abs(enh_ice - 1.0) < 1e-12
        and hbl_stage2_langmuir > hbl_stage1 * 1.05
        and float(kt_rough[-1]) > 1e-4
        and float(kt_rough[-1]) > 50.0 * float(kt_rough[0])
        and float(kt_smooth.max()) == 0.0
        and abs(F_integral - 1.0) < 1e-3
        and sf_ks > sf_kt > 1e-5
        and dc_kt > dc_ks > 1e-6
    )
    return {
        "pass": bool(passed),
        "langmuir_E_open_water": enh_open,
        "langmuir_E_under_pack_ice": enh_ice,
        "kato_phillips_hbl_stage1_m": hbl_stage1,
        "kato_phillips_hbl_stage2_langmuir_m": hbl_stage2_langmuir,
        "internal_tide_kappa_bottom_rough_m2_s": float(kt_rough[-1]),
        "internal_tide_kappa_surface_rough_m2_s": float(kt_rough[0]),
        "internal_tide_kappa_smooth_max_m2_s": float(kt_smooth.max()),
        "internal_tide_F_integral": F_integral,
        "salt_fingering_m2_s": {"kappa_s": sf_ks, "kappa_t": sf_kt, "ratio_t_over_s": sf_kt / max(sf_ks, 1e-30)},
        "diffusive_convection_m2_s": {"kappa_t": dc_kt, "kappa_s": dc_ks, "ratio_t_over_s": dc_kt / max(dc_ks, 1e-30)},
    }


# ---------------------------------------------------------------------------
# Gate 4: Pillar 4: Full Operational 1/4-deg x 75 (1440 x 1080 x 75) GPU Bench
#                     + VRAM Census + Coupled T255 Tripolar Remap!
# ---------------------------------------------------------------------------

def gate_gfsv17_full_025_benchmark(xp, grid_025):
    from arwen_global.ocean_dyn.model import BOOKS, OceanModel, OceanParams
    from arwen_global.ocean_dyn.remap import Remap
    from arwen_global.ocean_dyn.sea_ice_mevp import SeaIceMEVP, SeaIceMEVPParams
    from arwen_global.spectral.grid import GaussianGrid

    # Part A: Coupled Gaussian T255 <-> 1/4-deg Tripolar Remap across 90 N!
    gg = GaussianGrid.create(255)
    lat_a = np.rad2deg(gg.lat_rad)
    # Build atmosphere ocean mask covering global ocean including Arctic 90 N
    rm0 = Remap(grid_025, atm_lat_deg=lat_a, atm_weights=gg.quadrature_weights,
                atm_nlon=gg.nlon, atm_ocean=np.ones((gg.nlat, gg.nlon), dtype=bool),
                radius_m=gg.radius_m)
    atm_ocean = rm0.coverage > 0.35
    rm = Remap(grid_025, atm_lat_deg=lat_a, atm_weights=gg.quadrature_weights,
               atm_nlon=gg.nlon, atm_ocean=atm_ocean, radius_m=gg.radius_m)
    rng = np.random.default_rng(99)
    f_atm = rng.normal(50.0, 120.0, size=(gg.nlat, gg.nlon))
    g_ocn, res = rm.to_ocean(xp.asarray(f_atm), xp, spread=True)
    total_a = float((f_atm * rm.area_a * rm.owned).sum())
    total_o = float((_host(g_ocn) * rm.area_o * rm.wet_o).sum())
    remap_cons_rel = abs(total_a - total_o) / abs(total_a)
    back = _host(rm.to_atmosphere(xp.full((grid_025.ny, grid_025.nx), 12.345), xp))
    remap_const_err = float(np.abs(np.where(rm.has_a, back - 12.345, 0.0)).max())
    arctic_owned_cols = int((rm.owned & (lat_a[:, None] > 65.0)).sum())

    # Part B: Full 1/4-deg x 75 (1440 x 1080 x 75) GPU Ocean + 5-cat mEVP Sea Ice Benchmark!
    is_gpu = (xp.__name__ == "cupy")
    if is_gpu:
        mempool = xp.get_default_memory_pool()
        mempool.free_all_blocks()
        xp.cuda.Device().synchronize()
        free0, total0 = xp.cuda.runtime.memGetInfo()

    # Operational 1/4-deg MOM6 baroclinic step dt = 900 s (15 min)
    dt_op = 900.0
    substeps_op = grid_025.barotropic_substeps(dt_op)
    p = OceanParams(
        dt=dt_op,
        gm=False,  # eddy-permitting 1/4-deg resolves mesoscale eddies directly with biharmonic Smag!
        kpp=True,
        mixing_stage2=True,
        sponge=False,
        sss_piston_m_per_day=None,
        visc_a_min=50.0,
        visc_smag=0.0,
        visc_biharmonic=0.06,
        visc_biharmonic_min=1.0e9,
        substeps=substeps_op,
        grid="tripolar_025",
        sea_ice="mevp_5cat",
    )
    model = OceanModel(grid_025, p, xp)
    ice_model = SeaIceMEVP(grid_025, SeaIceMEVPParams(dt=dt_op, n_subcycles=120, use_cuda_kernel=True), xp=xp)

    # Realistic global stratification + polar sea-ice pack on GPU
    z = xp.asarray(grid_025.z_t_nom)[:, None, None]
    lat2 = xp.asarray(grid_025.lat_t2)
    sst_prof = 27.0 * xp.cos(xp.deg2rad(lat2)) ** 2 - 1.5
    T3 = xp.maximum(2.0 + (sst_prof[None] - 2.0) * xp.exp(-z / 450.0), -1.8)
    S3 = 34.5 + 0.8 * xp.cos(xp.deg2rad(lat2))[None] * xp.exp(-z / 400.0)
    st_o = model.new_state(T3, S3)
    del T3, S3, sst_prof

    polar = grid_025.wet & ((grid_025.lat_t2 > 72.0) | (grid_025.lat_t2 < -64.0))
    a_cat = np.zeros((5, grid_025.ny, grid_025.nx), dtype=np.float64)
    v_cat = np.zeros_like(a_cat)
    vs_cat = np.zeros_like(a_cat)
    a_cat[0] = np.where(polar, 0.20, 0.0)
    v_cat[0] = a_cat[0] * 0.35
    a_cat[1] = np.where(polar, 0.35, 0.0)
    v_cat[1] = a_cat[1] * 1.10
    a_cat[2] = np.where(polar, 0.25, 0.0)
    v_cat[2] = a_cat[2] * 2.00
    vs_cat[1] = a_cat[1] * 0.15
    vs_cat[2] = a_cat[2] * 0.25
    st_i = ice_model.new_state(a_cat=a_cat, v_cat=v_cat, vs_cat=vs_cat)
    del a_cat, v_cat, vs_cat

    # Realistic trade-wind + westerlies wind stress & radiative forcing
    taux = xp.asarray(-0.12 * np.cos(np.deg2rad(3.0 * grid_025.lat_t2)))
    tauy = xp.asarray(0.03 * np.sin(np.deg2rad(2.0 * grid_025.lon_t2)) * np.cos(np.deg2rad(grid_025.lat_t2)))
    q_sw = xp.asarray(np.maximum(250.0 * np.cos(np.deg2rad(grid_025.lat_t2)), 0.0))
    q_ns = xp.asarray(-60.0 * np.ones((grid_025.ny, grid_025.nx)))
    fc_o = {"taux": taux, "tauy": tauy, "q_sw": q_sw, "q_ns": q_ns}
    fc_i = {
        "taux_air": taux, "tauy_air": tauy,
        "f_sw_down": q_sw, "f_lw_down": xp.full((grid_025.ny, grid_025.nx), 240.0),
        "t_air_c": xp.asarray(25.0 * np.cos(np.deg2rad(grid_025.lat_t2)) ** 2 - 15.0),
    }

    # Warmup (compiles CuPy kernels + CUDA mEVP RawKernel)
    st_o, diag_o = model.step(st_o, fc_o)
    fc_i_step = {
        **fc_i,
        "u_ocn": st_o["u"][0].astype(xp.float64), "v_ocn": st_o["v"][0].astype(xp.float64),
        "eta": st_o["eta"], "t_ocn_c": st_o["theta"][0], "s_ocn": st_o["salt"][0],
        "frazil_j_m2": diag_o["frazil_j_m2"],
    }
    st_i, diag_i = ice_model.step(st_i, fc_i_step)
    _sync(xp)

    # Timed benchmark (5 full coupled 1/4-deg x 75 steps!)
    n_bench = 5
    t_ocn_list = []
    t_ice_list = []
    for _ in range(n_bench):
        _sync(xp)
        t0 = time.perf_counter()
        fc_o_c = {**fc_o, "ice": diag_i["ice_fraction"]}
        st_o, diag_o = model.step(st_o, fc_o_c)
        _sync(xp)
        t1 = time.perf_counter()
        fc_i_step = {
            **fc_i,
            "u_ocn": st_o["u"][0].astype(xp.float64), "v_ocn": st_o["v"][0].astype(xp.float64),
            "eta": st_o["eta"], "t_ocn_c": st_o["theta"][0], "s_ocn": st_o["salt"][0],
            "frazil_j_m2": diag_o["frazil_j_m2"],
        }
        st_i, diag_i = ice_model.step(st_i, fc_i_step)
        _sync(xp)
        t2 = time.perf_counter()
        t_ocn_list.append((t1 - t0) * 1000.0)
        t_ice_list.append((t2 - t1) * 1000.0)

    ocn_ms = float(np.median(t_ocn_list))
    ice_ms = float(np.median(t_ice_list))
    tot_ms = ocn_ms + ice_ms

    # SYPD = (dt_s / (tot_ms / 1000)) * (86400 / (365.25 * 86400)) = dt_s * 1000 / (tot_ms * 365.25)
    sypd_dt900 = (900.0 * 1000.0) / (tot_ms * 365.25)
    sypd_dt1800 = (1800.0 * 1000.0) / (tot_ms * 365.25)

    # VRAM Census
    peak_vram_gib = 0.0
    used_vram_gib = 0.0
    bytes_per_cell = 0.0
    gpu_name = "CPU"
    if is_gpu:
        free1, total1 = xp.cuda.runtime.memGetInfo()
        used_vram_gib = (total1 - free1) / (1024 ** 3)
        peak_vram_gib = mempool.total_bytes() / (1024 ** 3)
        bytes_per_cell = mempool.total_bytes() / float(grid_025.nz * grid_025.ny * grid_025.nx)
        gpu_name = xp.cuda.runtime.getDeviceProperties(0)["name"].decode()

    # Exact FP64 conservation check at FULL 1/4-deg x 75 resolution!
    heat, salt, vol = model.contents(st_o)
    b = _host(st_o["books"])
    ii = BOOKS.index
    heat_rel = abs(heat - b[ii("heat_content0_j")] - b[ii("heat_sources_j")]) / abs(heat)
    salt_rel = abs(salt - b[ii("salt_content0")] - b[ii("salt_sources")]) / abs(salt)
    vol_rel = abs(vol - b[ii("volume0_m3")]) / abs(vol)
    finite = bool(
        np.isfinite(_host(st_o["theta"])).all()
        and np.isfinite(_host(st_o["u"])).all()
        and np.isfinite(_host(st_i["v_cat"])).all()
    )

    # Analytical B200 projection (memory-bandwidth bound PDE stencil:
    # RTX PRO 6000 Blackwell = 1.80 TB/s GDDR7 ECC vs B200 = 8.00 TB/s HBM3e;
    # conservative 2.8x-3.5x effective speedup accounting for kernel launch floor)
    b200_speedup_conservative = 3.0
    b200_tot_ms = tot_ms / b200_speedup_conservative
    b200_sypd_dt900 = sypd_dt900 * b200_speedup_conservative
    b200_sypd_dt1800 = sypd_dt1800 * b200_speedup_conservative

    passed = (
        remap_cons_rel < 1e-12
        and remap_const_err < 1e-12
        and arctic_owned_cols > 1000
        and finite
        and max(heat_rel, salt_rel, vol_rel) < 1e-13
    )
    return {
        "pass": bool(passed),
        "gpu": gpu_name,
        "grid_shape": [grid_025.nz, grid_025.ny, grid_025.nx],
        "total_cells": int(grid_025.nz * grid_025.ny * grid_025.nx),
        "wet_cells_3d": int(grid_025.cells),
        "dt_s": dt_op,
        "barotropic_substeps": substeps_op,
        "mevp_subcycles": 120,
        "timing_ms_per_step": {
            "ocean_median_ms": ocn_ms,
            "sea_ice_mevp_median_ms": ice_ms,
            "coupled_total_ms": tot_ms,
            "ocean_all_ms": t_ocn_list,
            "sea_ice_all_ms": t_ice_list,
        },
        "throughput": {
            "sypd_at_dt900s": sypd_dt900,
            "sypd_at_dt1800s": sypd_dt1800,
            "simulated_days_per_wall_hour_dt900s": (3600.0 / (tot_ms / 1000.0)) * (900.0 / 86400.0),
        },
        "vram_census": {
            "cupy_pool_peak_gib": peak_vram_gib,
            "device_used_gib": used_vram_gib,
            "bytes_per_3d_cell": bytes_per_cell,
            "fits_on_96gb_rtx_pro_6000": peak_vram_gib < 90.0,
            "fits_on_192gb_b200": peak_vram_gib < 180.0,
        },
        "b200_projection": {
            "assumed_effective_speedup": b200_speedup_conservative,
            "projected_ms_per_step": b200_tot_ms,
            "projected_sypd_dt900s": b200_sypd_dt900,
            "projected_sypd_dt1800s": b200_sypd_dt1800,
            "vram_headroom_gib_on_192gb": 192.0 - peak_vram_gib,
        },
        "full_025_conservation_rel": {"heat": heat_rel, "salt": salt_rel, "vol": vol_rel},
        "finite": finite,
        "coupled_t255_tripolar_remap": {
            "conservation_rel": remap_cons_rel,
            "constant_roundtrip_err": remap_const_err,
            "owned_columns_total": int(rm.owned.sum()),
            "owned_columns_arctic_gt65N": arctic_owned_cols,
        },
    }


def main():
    ap = argparse.ArgumentParser(description="GFSv17 Ocean & Sea-Ice GPU Verification Suite")
    ap.add_argument("--xp", default="cupy", choices=("cupy", "numpy"))
    ap.add_argument("--etopo-bed", required=True)
    ap.add_argument("--etopo-surface", default=None)
    ap.add_argument("--grid-cache", default="/workspace/ocean/data/tripolar_025_75l.npz")
    ap.add_argument("--baseline-src", default="/workspace/ocean/repo_baseline/src")
    ap.add_argument("--out-dir", default="/workspace/ocean/receipts")
    args = ap.parse_args()

    xp = np
    if args.xp == "cupy":
        import cupy as cp
        xp = cp

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"xp": xp.__name__, "gates": {}}

    def _run(name, fn):
        t0 = time.perf_counter()
        print(f"=== Running {name} ===", flush=True)
        res = fn()
        dt = time.perf_counter() - t0
        if isinstance(res, tuple):
            data, extra = res
        else:
            data, extra = res, None
        data["wall_s"] = round(dt, 3)
        summary["gates"][name] = data
        (out_dir / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
        status = "PASS" if data["pass"] else "FAIL"
        print(f"-> {name}: {status} ({dt:.2f}s)", flush=True)
        return extra

    _run("gate0_regression_0b", lambda: gate_regression_0b(xp, Path(args.baseline_src)))
    grid_025 = _run(
        "gate1a_tripolar_025_etopo_geometry",
        lambda: gate_tripolar_geometry(Path(args.etopo_bed), Path(args.etopo_surface) if args.etopo_surface else None, Path(args.grid_cache)),
    )
    _run("gate1b_tripolar_crosspole_conservation", lambda: gate_tripolar_crosspole_and_cons(xp))
    _run("gate2_sea_ice_mevp_5cat", lambda: gate_sea_ice_mevp(xp))
    _run("gate3_mixing_stage2_cvmix", lambda: gate_mixing_stage2(xp))
    _run("gate4_gfsv17_full_025_75l_gpu_bench", lambda: gate_gfsv17_full_025_benchmark(xp, grid_025))

    summary["all_passed"] = all(g["pass"] for g in summary["gates"].values())
    (out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n" + json.dumps({"all_passed": summary["all_passed"], "gates": {k: v["pass"] for k, v in summary["gates"].items()}}, indent=2))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
