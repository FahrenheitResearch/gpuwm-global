# SPDX-License-Identifier: Apache-2.0
"""Step the tripolar ocean (OceanModel) and the 5-category sea ice (SeaIceMEVP) on a real tripolar grid file
the way the gfs_v17 coupler sets them up, and write the sha256 of every state array after each model's last
step, the books, and the median step time.  Used to show that gpuwm-global 0.5.1 with every new switch
unset gives the 0.5.0 bytes, and to time GPUWM_OCEAN_FAST_CUDA=1 against it.

    python ocean_step_identity.py GRID.npz OUT.json [--steps 10] [--ice-steps 5] [--numpy]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _digest(a) -> str:
    h = _host(a)
    return hashlib.sha256(np.ascontiguousarray(h).tobytes() + str(h.dtype).encode() + str(h.shape).encode()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--ice-steps", type=int, default=5)
    ap.add_argument("--numpy", action="store_true")
    ap.add_argument("--dt", type=float, default=720.0)
    ap.add_argument("--save", help="write the final ocean and ice states here (npz) for a difference table")
    a = ap.parse_args()

    import arwen_global
    from arwen_global.ocean_dyn import model as M, sea_ice_mevp as I, tripolar as T

    if a.numpy:
        xp = np
    else:
        import cupy as xp
    grid = T.TripolarOceanGrid.load(a.grid)
    is_025 = grid.nx >= 1000
    params = M.OceanParams(
        dt=a.dt, gm=not is_025, kpp=True, mixing_stage2=True, sponge=False, sss_piston_m_per_day=None,
        visc_a_min=50.0 if is_025 else 500.0, visc_smag=0.0 if is_025 else 2.0,
        visc_biharmonic=0.06 if is_025 else 0.0, visc_biharmonic_min=1.0e9 if is_025 else 0.0,
        substeps=grid.barotropic_substeps(a.dt), grid="tripolar_025" if is_025 else "tripolar_100",
        sea_ice="mevp_5cat")
    ocean = M.OceanModel(grid, params, xp)
    ice = I.SeaIceMEVP(grid, I.SeaIceMEVPParams(dt=a.dt, n_subcycles=120, use_cuda_kernel=(xp is not np)), xp=xp)

    # a deterministic start: SST from latitude, the coupler's analytic profile below it
    lat2 = np.asarray(grid.lat_t2, dtype=np.float64)
    lon2 = np.asarray(grid.lon_t2, dtype=np.float64)
    wet = np.asarray(grid.wet, dtype=bool)
    sst = np.where(wet, np.clip(28.0 * np.cos(np.deg2rad(lat2)) ** 2 - 1.0 + 0.5 * np.sin(np.deg2rad(3 * lon2)), -1.8, 30.0), 0.0)
    z = np.asarray(grid.z_t_nom, dtype=np.float64)[:, None, None]
    T3 = np.maximum(2.0 + (sst[None] - 2.0) * np.exp(-z / 450.0), -1.8)
    S3 = 34.5 + 0.8 * np.cos(np.deg2rad(lat2))[None] * np.exp(-z / 400.0)
    st = ocean.new_state(xp.asarray(T3), xp.asarray(S3))
    ny, nx = grid.ny, grid.nx
    rng = np.random.default_rng(20261203)
    fc = {
        "taux": xp.asarray(np.where(wet, 0.1 * np.cos(np.deg2rad(2 * lat2)) + 0.01 * rng.standard_normal((ny, nx)), 0.0)),
        "tauy": xp.asarray(np.where(wet, 0.02 * np.sin(np.deg2rad(lon2)), 0.0)),
        "q_ns": xp.asarray(np.where(wet, -80.0 + 30.0 * np.cos(np.deg2rad(lat2)), 0.0)),
        "q_sw": xp.asarray(np.where(wet, 180.0 * np.cos(np.deg2rad(lat2)) ** 2, 0.0)),
        "fw": xp.asarray(np.where(wet, 2.0e-5 * np.sin(np.deg2rad(2 * lat2)), 0.0)),
        "ice": xp.asarray(np.where(wet & (np.abs(lat2) > 70.0), 0.8, 0.0)),
        "ice_growth_m": xp.zeros((ny, nx)),
    }
    out = {"arwen_global": arwen_global.__file__, "version": getattr(arwen_global, "__version__", "?"),
           "switches": {k: v for k, v in os.environ.items() if k.startswith(("GPUWM_OCEAN", "ARWEN_"))},
           "backend": xp.__name__, "grid": [grid.nz, grid.ny, grid.nx], "dt": a.dt, "substeps": ocean.nsub,
           "fast_runner": getattr(ocean, "_bt_runner", None) is not None}
    if xp is not np:
        out["card"] = xp.cuda.runtime.getDeviceProperties(0)["name"].decode()

    def sync():
        if xp is not np:
            xp.cuda.Device().synchronize()

    ms = []
    heat0, salt0, vol0 = ocean.contents(st)
    for n in range(a.steps):
        sync()
        t0 = time.perf_counter()
        st, diag = ocean.step(st, fc)
        sync()
        ms.append((time.perf_counter() - t0) * 1e3)
    heat, salt, vol = ocean.contents(st)
    b = _host(st["books"])
    ii = M.BOOKS.index
    out["ocean"] = {
        "step_ms": ms, "step_ms_median_after_first": float(np.median(ms[1:])) if len(ms) > 1 else ms[0],
        "sha256": {k: _digest(v) for k, v in sorted(st.items())},
        "nonfinite": int(sum(int((~np.isfinite(_host(v))).sum()) for v in st.values()
                             if np.issubdtype(_host(v).dtype, np.floating))),
        "books_rel": {
            "heat": abs(heat - b[ii("heat_content0_j")] - b[ii("heat_sources_j")]) / max(abs(heat), 1.0),
            "salt": abs(salt - b[ii("salt_content0")] - b[ii("salt_sources")]) / max(abs(salt), 1.0),
            "volume": abs(vol - b[ii("volume0_m3")]) / max(abs(vol), 1.0)},
        "north_fold_v_asym_max": float(np.abs(_host(st["v"])[0, -1, :] + _host(st["v"])[0, -1, ::-1]).max()),
    }

    # sea ice on the ocean's surface, polar ice start
    nc = ice.p.ncat
    a_cat = np.zeros((nc, ny, nx))
    v_cat = np.zeros_like(a_cat)
    polar = wet & (np.abs(lat2) > 66.0)
    a_cat[1] = np.where(polar, 0.3, 0.0)
    a_cat[2] = np.where(polar, 0.5, 0.0)
    v_cat[1] = a_cat[1] * 0.8
    v_cat[2] = a_cat[2] * 1.6
    ist = ice.new_state(a_cat=a_cat, v_cat=v_cat, vs_cat=0.1 * a_cat, t_ice_c=-5.0, t_snow_c=-8.0)
    ifc = {
        "taux_air": xp.asarray(np.where(wet, 0.08, 0.0)), "tauy_air": xp.asarray(np.where(wet, -0.05, 0.0)),
        "u_ocn": st["u"][0].astype(xp.float64), "v_ocn": st["v"][0].astype(xp.float64), "eta": st["eta"],
        "t_ocn_c": st["theta"][0], "s_ocn": st["salt"][0],
        "f_sw_down": xp.asarray(np.where(wet, 60.0, 0.0)), "f_lw_down": xp.asarray(np.where(wet, 230.0, 0.0)),
        "t_air_c": xp.asarray(np.where(wet, -12.0, 0.0)), "q_sens_lat_up": xp.asarray(np.where(wet, 10.0, 0.0)),
        "snowfall_kg_m2_s": xp.asarray(np.where(wet, 1.0e-6, 0.0)), "frazil_j_m2": diag["frazil_j_m2"],
    }
    ims = []
    e0 = ice.contents(ist)
    for n in range(a.ice_steps):
        sync()
        t0 = time.perf_counter()
        ist, idg = ice.step(ist, ifc)
        sync()
        ims.append((time.perf_counter() - t0) * 1e3)
    ie, iv, isv, iss = ice.contents(ist)
    bi = _host(ist["ice_books"])
    ij = I.ICE_BOOKS.index
    out["sea_ice"] = {
        "step_ms": ims, "step_ms_median_after_first": float(np.median(ims[1:])) if len(ims) > 1 else ims[0],
        "sha256": {k: _digest(v) for k, v in sorted(ist.items())},
        "nonfinite": int(sum(int((~np.isfinite(_host(v))).sum()) for v in ist.values())),
        "books_rel": {
            "energy": abs(ie - bi[ij("energy0_j")] - bi[ij("energy_sources_j")]) / max(abs(ie), 1.0),
            "volume": abs(iv - bi[ij("volume0_m3")] - bi[ij("volume_sources_m3")]) / max(abs(iv), 1.0)},
    }
    if a.save:
        np.savez(a.save, **{"ocean_" + k: _host(v) for k, v in st.items()}, **{"ice_" + k: _host(v) for k, v in ist.items()})
    if xp is not np:
        out["pool_peak_gib"] = xp.get_default_memory_pool().total_bytes() / 2 ** 30
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps({k: out[k] for k in ("backend", "grid", "fast_runner")}),
          "ocean ms", round(out["ocean"]["step_ms_median_after_first"], 2),
          "ice ms", round(out["sea_ice"]["step_ms_median_after_first"], 2),
          "nonfinite", out["ocean"]["nonfinite"], out["sea_ice"]["nonfinite"],
          "books", out["ocean"]["books_rel"], out["sea_ice"]["books_rel"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
