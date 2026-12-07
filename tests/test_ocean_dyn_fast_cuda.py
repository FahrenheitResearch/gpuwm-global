# SPDX-License-Identifier: Apache-2.0
"""GPUWM_OCEAN_FAST_CUDA on a card (the tripolar default; =0 takes the earlier kernels).

What each test prevents:
* the mEVP graph replay giving other bytes than the CUDA subcycle loop it replays (it must be the same kernels on
  the same inputs), or silently not being used;
* the fused ocean kernels breaking the books, the north fold or finiteness, or drifting from the referee beyond
  rounding-level differences;
* the switch at 0 reaching any of it (nothing built, nothing imported);
* the default changing silently, or strict numerics taking the fused kernels with nothing set.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # pragma: no cover
    pytest.skip("no CUDA device", allow_module_level=True)

from arwen_global.ocean_dyn import model as M
from arwen_global.ocean_dyn.sea_ice_mevp import SeaIceMEVP, SeaIceMEVPParams
from arwen_global.ocean_dyn.tripolar import idealized_tripolar


def _ice_run(monkeypatch, on: bool, steps=3):
    if on:
        monkeypatch.setenv("GPUWM_OCEAN_FAST_CUDA", "1")
    else:
        monkeypatch.setenv("GPUWM_OCEAN_FAST_CUDA", "0")
    g = idealized_tripolar(nx=48, ny_south=6, ny_merc=12, ny_bipolar=8, nz=4, depth_m=1500.0)
    ice = SeaIceMEVP(g, SeaIceMEVPParams(dt=1800.0, n_subcycles=21, use_cuda_kernel=True), xp=cp)
    ny, nx = g.ny, g.nx
    rng = np.random.default_rng(5)
    a = np.zeros((5, ny, nx))
    v = np.zeros_like(a)
    a[1, -10:] = 0.4
    a[2, -6:] = 0.3
    v[1] = a[1] * 0.9
    v[2] = a[2] * 1.8
    st = ice.new_state(a_cat=a, v_cat=v, u_ice=0.1 * rng.standard_normal((ny, nx)),
                       v_ice=0.1 * rng.standard_normal((ny, nx)))
    fc = {"taux_air": cp.full((ny, nx), 0.09), "tauy_air": cp.full((ny, nx), -0.04),
          "u_ocn": cp.asarray(0.05 * rng.standard_normal((ny, nx))), "v_ocn": cp.zeros((ny, nx)),
          "eta": cp.zeros((ny, nx)), "t_air_c": cp.full((ny, nx), -15.0)}
    for _ in range(steps):
        st, _ = ice.step(st, fc)
    return {k: cp.asnumpy(x) for k, x in st.items()}, ice.mevp_graph_used


def test_mevp_graph_replays_the_same_bytes(monkeypatch):
    # the dynamics alone: under the switch the rest of the ice step runs the fused kernels, held to the array
    # code at rounding (tests/test_ocean_dyn_fused_kernels.py), so whole steps are not the same bytes
    off, used_off = _ice_run(monkeypatch, False)
    assert used_off == 0
    g = idealized_tripolar(nx=48, ny_south=6, ny_merc=12, ny_bipolar=8, nz=4, depth_m=1500.0)
    ny, nx = g.ny, g.nx
    st = {k: cp.asarray(x) for k, x in off.items()}
    rng = np.random.default_rng(9)
    forcing = (cp.full((ny, nx), 0.09), cp.full((ny, nx), -0.04),
               cp.asarray(0.05 * rng.standard_normal((ny, nx))), cp.zeros((ny, nx)), cp.zeros((ny, nx)))
    got = {}
    for on in (False, True):
        if on:
            monkeypatch.setenv("GPUWM_OCEAN_FAST_CUDA", "1")
        else:
            monkeypatch.setenv("GPUWM_OCEAN_FAST_CUDA", "0")
        ice = SeaIceMEVP(g, SeaIceMEVPParams(dt=1800.0, n_subcycles=21, use_cuda_kernel=True), xp=cp)
        got[on] = [cp.asnumpy(x) for x in ice._solve_mevp(st, *forcing)]
        assert ice.mevp_graph_used == (1 if on else 0)
    for a, b in zip(got[False], got[True]):
        assert a.tobytes() == b.tobytes()


def _ocean_run(monkeypatch, on: bool, steps=4):
    if on:
        monkeypatch.setenv("GPUWM_OCEAN_FAST_CUDA", "1")
    else:
        monkeypatch.setenv("GPUWM_OCEAN_FAST_CUDA", "0")
    g = idealized_tripolar(nx=48, ny_south=6, ny_merc=12, ny_bipolar=8, nz=6, depth_m=2000.0)
    p = M.OceanParams(dt=1800.0, sponge=False, sss_piston_m_per_day=None, mixing_stage2=True,
                      visc_biharmonic=0.05, visc_biharmonic_min=1.0e9, grid="tripolar_025")
    m = M.OceanModel(g, p, cp)
    lat2 = np.asarray(g.lat_t2)
    T = np.broadcast_to(np.clip(25.0 * np.cos(np.deg2rad(lat2)), -1.5, 30.0), (g.nz, g.ny, g.nx)).copy()
    S = np.full_like(T, 35.0)
    st = m.new_state(cp.asarray(T), cp.asarray(S))
    wet = np.asarray(g.wet)
    fc = {"taux": cp.asarray(np.where(wet, 0.1, 0.0)), "q_ns": cp.asarray(np.where(wet, -50.0, 0.0)),
          "q_sw": cp.asarray(np.where(wet, 150.0, 0.0)), "fw": cp.asarray(np.where(wet, 1e-5, 0.0))}
    for _ in range(steps):
        st, _ = m.step(st, fc)
    heat, salt, vol = m.contents(st)
    b = cp.asnumpy(st["books"])
    ii = M.BOOKS.index
    books = (abs(heat - b[ii("heat_content0_j")] - b[ii("heat_sources_j")]) / abs(heat),
             abs(salt - b[ii("salt_content0")] - b[ii("salt_sources")]) / abs(salt),
             abs(vol - b[ii("volume0_m3")]) / abs(vol))
    return {k: cp.asnumpy(x) for k, x in st.items()}, books, m._bt_runner is not None


def test_fused_ocean_keeps_books_fold_and_stays_near_the_referee(monkeypatch):
    off, books_off, built_off = _ocean_run(monkeypatch, False)
    on, books_on, built_on = _ocean_run(monkeypatch, True)
    assert not built_off and built_on
    for k, x in on.items():
        assert np.isfinite(x).all(), k
    assert max(books_on) < 1e-14 and max(books_off) < 1e-14
    v = on["v"][0, -1, :]
    assert float(np.abs(v + v[::-1]).max()) == 0.0
    for k in ("theta", "salt", "eta"):
        scale = max(float(np.abs(off[k]).max()), 1.0)
        assert float(np.abs(on[k].astype(np.float64) - off[k]).max()) / scale < 1e-5, k


def test_switch_at_0_imports_nothing():
    """GPUWM_OCEAN_FAST_CUDA=0 is the earlier kernels: nothing of the fused step is imported or built."""
    code = ("import sys, os\n"
            "for k in ('GPUWM_OCEAN_FAST_CUDA', 'ARWEN_OCEAN_MIXED_PREC', 'ARWEN_GLOBAL_TURBO'):\n"
            "    os.environ.pop(k, None)\n"
            "os.environ['GPUWM_OCEAN_FAST_CUDA'] = '0'\n"
            "import cupy as cp\n"
            "from arwen_global.ocean_dyn import model as M\n"
            "from arwen_global.ocean_dyn.tripolar import idealized_tripolar\n"
            "g = idealized_tripolar(nx=24, ny_south=4, ny_merc=8, ny_bipolar=6, nz=4, depth_m=1500.0)\n"
            "m = M.OceanModel(g, M.OceanParams(dt=1800.0, grid='tripolar_025'), cp)\n"
            "assert m._bt_runner is None\n"
            "assert 'arwen_global.ocean_dyn._cuda_kernels' not in sys.modules\n"
            "assert 'arwen_global.ocean_dyn._fused_step_kernels' not in sys.modules\n"
            "assert 'arwen_global.ocean_dyn._fused_workspace' not in sys.modules\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("env,tripolar_fused,regular_fused", [
    ({}, True, False),                                  # the default: the fused step on a tripolar grid
    ({"GPUWM_OCEAN_FAST_CUDA": "0"}, False, False),     # the earlier kernels
    ({"GPUWM_OCEAN_FAST_CUDA": "1"}, True, False),      # a regular grid keeps its array step under the switch
    ({"GPUWM_NUMERICS": "strict"}, False, False),       # strict numerics take the earlier kernels by themselves
    ({"GPUWM_WRF_EXACT": "1"}, False, False),
])
def test_the_fused_step_is_the_tripolar_default_on_a_card(env, tripolar_fused, regular_fused):
    """THE BREAKAGE THIS PREVENTS: the default changing silently, or strict numerics taking the fused kernels
    when nothing is set (a proof run must stay on the referee's arithmetic without a word from the user)."""
    code = ("import sys, os, json\n"
            "import numpy as np\n"
            "import cupy as cp\n"
            "from arwen_global.ocean_dyn import model as M\n"
            "from arwen_global.ocean_dyn import sea_ice_mevp as I\n"
            "from arwen_global.ocean_dyn.grid import idealized\n"
            "from arwen_global.ocean_dyn.tripolar import idealized_tripolar\n"
            "g = idealized_tripolar(nx=24, ny_south=4, ny_merc=8, ny_bipolar=6, nz=4, depth_m=1500.0)\n"
            "m = M.OceanModel(g, M.OceanParams(dt=1800.0, grid='tripolar_025', visc_biharmonic=0.06), cp)\n"
            "ice = I.SeaIceMEVP(g, I.SeaIceMEVPParams(dt=1800.0), xp=cp)\n"
            "r = idealized(lat_edges_deg=np.linspace(-60, 60, 13), lon_edges_deg=np.linspace(0, 360, 25),\n"
            "              z_edges_m=np.array([0, 10, 25, 50, 100.0]), depth_m=np.full((12, 24), 100.0))\n"
            "mr = M.OceanModel(r, M.OceanParams(dt=1800.0), cp)\n"
            "print(json.dumps([m._bt_runner is not None, ice.fast_cuda, mr._bt_runner is not None]))\n")
    child = {k: v for k, v in os.environ.items()
             if k not in ("GPUWM_OCEAN_FAST_CUDA", "ARWEN_OCEAN_MIXED_PREC", "ARWEN_GLOBAL_TURBO",
                          "GPUWM_NUMERICS", "GPUWM_WRF_EXACT")}
    child.update(env)
    r = subprocess.run([sys.executable, "-c", code], env=child, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout.strip().splitlines()[-1]) == [tripolar_fused, tripolar_fused, regular_fused]
