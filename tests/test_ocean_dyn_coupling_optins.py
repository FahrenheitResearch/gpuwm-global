"""Opt-in switches for the gfs_v17 ocean coupling (ARWEN_OCEAN_TAPE_SURFACE_CAST, ARWEN_ORDERED_DEVICE_RUNOFF):
each switch on gives the same bytes as off; a route that does not cover every donor is refused before launch."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest

import arwen_global.ocean_dyn.coupler as coupler_mod
from arwen_global.ocean_dyn.coupler import (
    DynamicOceanProvider,
    TAPE_NAMES,
    TAPE_PREFIX,
    _ORDERED_RUNOFF_GATHER_SRC,
)
from arwen_global.ocean_dyn.grid import idealized
from arwen_global.ocean_dyn.tripolar import idealized_tripolar

try:
    import cupy as cp
    _HAS_CUPY = True
except Exception:
    cp = None
    _HAS_CUPY = False


def _tripolar_grid():
    return idealized_tripolar(
        nx=24, ny_south=4, ny_merc=8, ny_bipolar=6, nz=4, depth_m=1500.0
    )


def _regular_grid():
    ny, nx, nz = 16, 24, 4
    return idealized(
        lat_edges_deg=np.linspace(-60.0, 60.0, ny + 1),
        lon_edges_deg=np.linspace(0.0, 360.0, nx + 1),
        z_edges_m=np.linspace(0.0, 1500.0, nz + 1),
        depth_m=np.full((ny, nx), 1500.0),
    )



def test_tape_currents_cast_only_surface_and_match_bytes(monkeypatch):
    for grid in (_regular_grid(), _tripolar_grid()):
        ny, nx, nz = grid.ny, grid.nx, grid.nz
        rng = np.random.default_rng(1403)

        class _FakeRemap:
            def to_atmosphere(self, plane, xp):
                return xp.asarray(plane, dtype=xp.float64)

        class _FakeModel:
            def __init__(self, g):
                self.g = g

        class _RecordingXP:
            __name__ = "numpy"

            def __init__(self):
                self.asarray_shapes = []

            def asarray(self, a, dtype=None):
                arr = np.asarray(a, dtype=dtype)
                if dtype is np.float64:
                    self.asarray_shapes.append(tuple(np.asarray(a).shape))
                return arr

            def __getattr__(self, name):
                return getattr(np, name)

        prov = object.__new__(DynamicOceanProvider)
        prov.ogrid = grid
        prov.owned = np.ones((ny, nx), dtype=bool)
        prov._device = {}
        prov.remap = _FakeRemap()
        g_dict = grid.on(np)
        prov.model = lambda xp, gd=g_dict: _FakeModel(gd)

        u_full = rng.standard_normal((nz, ny, nx)).astype(np.float32)
        v_full = rng.standard_normal((nz, ny, nx)).astype(np.float32)
        u_full[1:] = np.float32(999.25)
        v_full[1:] = np.float32(-888.75)

        # Horizontally negative-strided AND vertically strided volume so level 0 is non-contiguous
        u_strided = u_full[:, ::-1, ::-1].copy()[:, ::-1, ::-1]
        v_strided = v_full[:, ::-1, ::-1].copy()[:, ::-1, ::-1]
        assert not u_strided[0].flags.c_contiguous

        theta = np.linspace(26.0, 2.0, nz)[:, None, None] * np.ones((1, ny, nx), dtype=np.float64)
        eta = 0.05 * rng.standard_normal((ny, nx))
        hbl = 40.0 * np.ones((ny, nx), dtype=np.float64)

        for u_arr, v_arr in ((u_full, v_full), (u_strided, v_strided)):
            ost = {"theta": theta, "u": u_arr, "v": v_arr, "eta": eta, "hbl": hbl}
            rxp_off = _RecordingXP()
            monkeypatch.setenv("ARWEN_OCEAN_TAPE_SURFACE_CAST", "0")
            out_off = prov._tape_planes(ost, rxp_off)

            rxp_on = _RecordingXP()
            monkeypatch.setenv("ARWEN_OCEAN_TAPE_SURFACE_CAST", "1")
            out_on = prov._tape_planes(ost, rxp_on)

            assert set(out_off) == {TAPE_PREFIX + n for n in TAPE_NAMES}
            assert set(out_on) == set(out_off)
            for k in out_off:
                assert out_off[k].dtype == np.float32
                assert out_off[k].tobytes() == out_on[k].tobytes()

            assert rxp_off.asarray_shapes.count((nz, ny, nx)) == 2
            assert rxp_on.asarray_shapes.count((nz, ny, nx)) == 0
            assert rxp_on.asarray_shapes.count((ny, nx)) >= 2


def test_device_route_order_cpu_and_static_checks(monkeypatch):
    assert "atomicAdd" not in _ORDERED_RUNOFF_GATHER_SRC
    monkeypatch.setattr(coupler_mod, "_host", np.asarray)

    prov = object.__new__(DynamicOceanProvider)
    prov.ocean = np.zeros((3, 4), dtype=bool)
    prov._route = np.array([0, 0, 0, 5, 0, 5, 5, 11, 5, 0, 11, 11], dtype=np.int64)
    prov._area_flat = np.array(
        [10.0, 20.0, 30.0, 15.0, 25.0, 12.0, 18.0, 40.0, 22.0, 14.0, 35.0, 16.0],
        dtype=np.float64,
    )
    prov._route_csr = None
    prov._route_csr_key = None
    prov._route_csr_dev = {}
    prov._route_kernels = None

    # On CPU (np), ON dispatches directly to fast vectorized np.bincount
    inc = np.array(
        [1.0e15, -5.0e14, 0.5 / 30.0, -3.5, 0.0, 0.0, np.nan, 7.0, 1.0e-6, 0.0, 2.0, -0.125],
        dtype=np.float64,
    ).reshape(3, 4)
    monkeypatch.setenv("ARWEN_ORDERED_DEVICE_RUNOFF", "0")
    ref = prov._routed(inc, np)
    monkeypatch.setenv("ARWEN_ORDERED_DEVICE_RUNOFF", "1")
    got = prov._routed(inc, np)
    assert ref.tobytes() == got.tobytes()

    # Verify CSR builds in exact ascending donor order & rebuilds on in-place route mutation
    (d_ids, r_ptr, s_ids), fp1 = prov._build_route_csr()
    assert d_ids.dtype == np.int64 and r_ptr.dtype == np.int64 and s_ids.dtype == np.int64
    d0_idx = int(np.where(d_ids == 0)[0][0])
    donors_d0 = s_ids[r_ptr[d0_idx] : r_ptr[d0_idx + 1]]
    assert np.all(np.diff(donors_d0) > 0)
    prov._route[0] = 5
    (_, _, _), fp2 = prov._build_route_csr()
    assert fp2 != fp1


@pytest.mark.skipif(not _HAS_CUPY, reason="CuPy unavailable")
def test_device_route_order_gpu_regressions(monkeypatch):
    def _ref_host(route, area_flat, inc_arr, shape):
        inc = np.nan_to_num(np.asarray(inc_arr, dtype=np.float64).ravel())
        mass = np.bincount(route, weights=inc * area_flat, minlength=area_flat.size)
        return (mass / area_flat).reshape(shape)

    monkeypatch.setattr(coupler_mod, "_host", lambda v: cp.asnumpy(v) if isinstance(v, cp.ndarray) else np.asarray(v))
    monkeypatch.setenv("ARWEN_ORDERED_DEVICE_RUNOFF", "1")

    # 1. P0-1a: FMA-sensitive cancellation: [-1, 1 + 2^-27] with areas [1, 1 - 2^-27]
    prov = object.__new__(DynamicOceanProvider)
    prov.ocean = np.zeros((1, 2), dtype=bool)
    prov._route = np.array([0, 0], dtype=np.int64)
    prov._area_flat = np.array([1.0, 1.0 - 2.0 ** -27], dtype=np.float64)
    inc_fma = np.array([-1.0, 1.0 + 2.0 ** -27], dtype=np.float64).reshape(1, 2)
    ref_fma = _ref_host(prov._route, prov._area_flat, inc_fma, (1, 2))
    got_fma = cp.asnumpy(prov._routed(cp.asarray(inc_fma), cp))
    assert ref_fma.tobytes() == got_fma.tobytes()

    # 2. P0-1b: Opposite infinities with donor area 2.0 -> NaN (not +Inf)
    prov._area_flat = np.array([2.0, 2.0], dtype=np.float64)
    inc_inf = np.array([np.inf, -np.inf], dtype=np.float64).reshape(1, 2)
    ref_inf = _ref_host(prov._route, prov._area_flat, inc_inf, (1, 2))
    got_inf = cp.asnumpy(prov._routed(cp.asarray(inc_inf), cp))
    assert np.isnan(ref_inf[0, 0]) and np.isnan(got_inf[0, 0])

    # 3. P0-1c: FP32 subnormal increments +-2^-149 survive on GPU without FTZ
    prov._route = np.array([0, 1], dtype=np.int64)
    prov._area_flat = np.array([1.0, 1.0], dtype=np.float64)
    sub = np.float32(2.0 ** -149)
    inc_sub = np.array([sub, -sub], dtype=np.float32).reshape(1, 2)
    ref_sub = _ref_host(prov._route, prov._area_flat, inc_sub, (1, 2))
    got_sub = cp.asnumpy(prov._routed(cp.asarray(inc_sub), cp))
    assert ref_sub.tobytes() == got_sub.tobytes()

    # 4. P1-1: Zero-donor cells with zero, NaN, and negative area match HEAD division
    prov.ocean = np.zeros((1, 4), dtype=bool)
    prov._route = np.array([0, 0, 0, 0], dtype=np.int64)
    prov._area_flat = np.array([2.0, 0.0, np.nan, -3.0], dtype=np.float64)
    inc_zd = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64).reshape(1, 4)
    ref_zd = _ref_host(prov._route, prov._area_flat, inc_zd, (1, 4))
    got_zd = cp.asnumpy(prov._routed(cp.asarray(inc_zd), cp))
    assert np.isnan(got_zd[0, 1]) and np.isnan(got_zd[0, 2])
    assert got_zd[0, 3].tobytes() == ref_zd[0, 3].tobytes()  # -0.0 preserved!

    # 5. P0-2: Singleton broadcast works; oversized array raises ValueError
    prov.ocean = np.zeros((1, 3), dtype=bool)
    prov._route = np.array([0, 0, 0], dtype=np.int64)
    prov._area_flat = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    ref_bc = _ref_host(prov._route, prov._area_flat, np.array([1.0]), (1, 3))
    got_bc = cp.asnumpy(prov._routed(cp.asarray([1.0]), cp))
    assert ref_bc.tobytes() == got_bc.tobytes()
    with pytest.raises(ValueError):
        prov._routed(cp.ones((5,), dtype=cp.float64), cp)

    # 6. P1-2: In-place mutation of _route invalidates device cache
    prov.ocean = np.zeros((1, 2), dtype=bool)
    prov._route = np.array([0, 0], dtype=np.int64)
    prov._area_flat = np.array([1.0, 1.0], dtype=np.float64)
    out1 = cp.asnumpy(prov._routed(cp.asarray([1.0, 2.0]), cp))
    assert np.array_equal(out1, np.array([[3.0, 0.0]]))
    prov._route[:] = [1, 1]
    out2 = cp.asnumpy(prov._routed(cp.asarray([1.0, 2.0]), cp))
    assert np.array_equal(out2, np.array([[0.0, 3.0]]))

    # 7. Short route and long route both raise ValueError (never silently drop or OOB read)
    prov.ocean = np.zeros((1, 3), dtype=bool)
    prov._area_flat = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    for bad_route in (np.array([0, 0], dtype=np.int64), np.array([0, 0, 0, 0], dtype=np.int64)):
        prov._route = bad_route
        with pytest.raises(ValueError):
            prov._routed(cp.ones((1, 3), dtype=cp.float64), cp)


