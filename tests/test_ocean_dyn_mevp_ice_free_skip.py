# SPDX-License-Identifier: Apache-2.0
"""The mEVP stress kernel's ice-free shortcut (sea_ice_mevp.py ``mevp_stress_step``, on by default on a card).

Where the ice strength is zero (a T-cell with P == 0, a q-corner whose wet T-cells all have P == 0) the stress
update is the relaxation alone: zeta, eta and the replacement pressure are 0, so 2 zeta div - Pr - s1 is -s1
exactly and the kernel takes ``s -= s / alpha`` without computing the strain rates.  On an ocean that is mostly
ice-free that skips most of the kernel's arithmetic in every one of the 120 subcycles.

What this prevents: the shortcut giving other bytes than the kernel it replaced (0.5.1's, kept verbatim in
tests/data/mevp_stress_step_0_5_1.cu), in any cell, over chained subcycles, with stresses left over in cells
whose ice has gone (the cells the shortcut takes), signed zeros, and a tripolar fold.
"""
from __future__ import annotations

from pathlib import Path

import gpuwm  # noqa: F401  (arms the engine's compile boundary, as a forecast process does)
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # pragma: no cover
    pytest.skip("no CUDA device", allow_module_level=True)

from arwen_global.ocean_dyn import sea_ice_mevp as I
from arwen_global.ocean_dyn.tripolar import idealized_tripolar

OLD = Path(__file__).parent / "data" / "mevp_stress_step_0_5_1.cu"


def _fields(ny, nx, seed, tripolar=True):
    g = idealized_tripolar(nx=nx, ny_south=6, ny_merc=ny - 14, ny_bipolar=8, nz=4, depth_m=1500.0)
    rng = np.random.default_rng(seed)
    dev = g.on(cp)
    ny, nx = g.ny, g.nx
    wet = cp.asarray(np.asarray(g.wet, dtype=bool))
    qmask = dev["umask"][0] & dev["vmask"][0]
    # ice strength in the northern rows only, zero elsewhere; stresses everywhere (ice that has just gone)
    P = np.zeros((ny, nx))
    P[-6:] = 2.0e4 * rng.random((6, nx))
    P[-6:, ::7] = 0.0
    s = [rng.normal(scale=3.0e3, size=(ny, nx)) for _ in range(3)]
    for a in s:
        a[:, ::5] = 0.0
        a[:, 3::11] = -0.0
    u = rng.normal(scale=0.1, size=(ny, nx))
    v = rng.normal(scale=0.1, size=(ny, nx))
    met = {k: cp.ascontiguousarray(cp.broadcast_to(dev[k], (ny, nx)), dtype=cp.float64)
           for k in ("dxt", "dyt", "dxq", "dyq")}
    return (g, cp.asarray(u), cp.asarray(v), cp.asarray(P), met, wet, qmask,
            [cp.asarray(a) for a in s])


def _run(kernel, g, u, v, P, met, wet, qmask, s, nsub, tripolar):
    s1, s2, s12 = (a.copy() for a in s)
    ny, nx = g.ny, g.nx
    threads = 256
    blocks = (ny * nx + threads - 1) // threads
    inv_e2 = 1.0 / 4.0
    dmin = 2.0e-9
    for _ in range(nsub):
        kernel((blocks,), (threads,),
               (u, v, P, met["dxt"], met["dyt"], met["dxq"], met["dyq"],
                cp.ascontiguousarray(wet.astype(cp.uint8)), cp.ascontiguousarray(qmask.astype(cp.uint8)),
                s1, s2, s12, np.int32(ny), np.int32(nx), np.int32(1 if tripolar else 0),
                np.float64(inv_e2), np.float64(dmin * dmin), np.float64(dmin), np.float64(1.0 / 500.0)))
    return [cp.asnumpy(a) for a in (s1, s2, s12)]


@pytest.mark.parametrize("tripolar", [True, False])
@pytest.mark.parametrize("nsub", [1, 120])
def test_the_shortcut_gives_the_previous_kernels_bytes(tripolar, nsub):
    new = cp.RawKernel(I._MEVP_STRESS_SRC, "mevp_stress_step")
    old = cp.RawKernel(OLD.read_text(), "mevp_stress_step")
    g, u, v, P, met, wet, qmask, s = _fields(30, 48, 7)
    a = _run(new, g, u, v, P, met, wet, qmask, s, nsub, tripolar)
    b = _run(old, g, u, v, P, met, wet, qmask, s, nsub, tripolar)
    took = int((cp.asnumpy(P) == 0.0).sum())
    assert took > 0.5 * P.size  # the shortcut is reached in most cells
    for x, y, name in zip(a, b, ("sig1", "sig2", "sig12")):
        assert x.tobytes() == y.tobytes(), name


@pytest.mark.parametrize("fast", [None, "0"])
def test_the_default_ice_step_is_the_previous_kernels_bytes(monkeypatch, fast):
    """Three whole sea-ice steps through SeaIceMEVP with the shortcut against the same steps with the 0.5.1
    kernel swapped in: the default path (the fast switch unset, its graph-replayed subcycles) and the earlier
    path (=0)."""
    for name in ("GPUWM_OCEAN_FAST_CUDA", "ARWEN_OCEAN_MIXED_PREC", "ARWEN_GLOBAL_TURBO"):
        monkeypatch.delenv(name, raising=False)
    if fast is not None:
        monkeypatch.setenv("GPUWM_OCEAN_FAST_CUDA", fast)
    g = idealized_tripolar(nx=48, ny_south=6, ny_merc=12, ny_bipolar=8, nz=4, depth_m=1500.0)

    def run(swap):
        ice = I.SeaIceMEVP(g, I.SeaIceMEVPParams(dt=1800.0, n_subcycles=40, use_cuda_kernel=True), xp=cp)
        if swap:
            ice._kernels = (cp.RawKernel(OLD.read_text(), "mevp_stress_step"),) + ice._kernels[1:]
        ny, nx = g.ny, g.nx
        rng = np.random.default_rng(11)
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
        for _ in range(3):
            st, _ = ice.step(st, fc)
        return {k: cp.asnumpy(x) for k, x in st.items()}

    new, old = run(False), run(True)
    for k in old:
        assert new[k].tobytes() == old[k].tobytes(), k
