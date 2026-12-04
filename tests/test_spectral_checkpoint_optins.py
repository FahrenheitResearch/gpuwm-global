"""Opt-in switches for the spectral guards and batched checkpoint copies (ARWEN_SPECTRAL_COMPACT_GUARDS,
ARWEN_CHECKPOINT_BATCHED_D2H): each switch on gives the same decisions and bytes as off."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from arwen_global.checkpoint import PinnedSnapshot
from arwen_global.spectral.backend import Backend
from arwen_global.spectral.initial_conditions import primitive_rest_state
from arwen_global.spectral.primitive import (
    EVOLVED_SURFACE_PRESSURE_FLOOR_PA,
    SURFACE_PRESSURE_CEILING_PA,
    PrimitiveDryModel,
    SigmaCoordinate,
    _PRESSURE_ROUNDTRIP_SLACK,
)
from arwen_global.spectral.transform import SphericalHarmonicTransform

try:
    import cupy as cp
    _HAS_CUPY = True
except Exception:
    cp = None
    _HAS_CUPY = False



# ---------------------------------------------------------------------------
# 2. ARWEN_SPECTRAL_COMPACT_GUARDS (CPU + GPU P0-4 regressions)
# ---------------------------------------------------------------------------
def test_compact_guards_match_decisions_and_transfer_sizes(monkeypatch):
    orig_to_numpy = Backend.to_numpy
    sizes: list[int] = []

    def _spy_to_numpy(self_b, arr):
        out = orig_to_numpy(self_b, arr)
        sizes.append(int(np.asarray(out).size))
        return out

    monkeypatch.setattr(Backend, "to_numpy", _spy_to_numpy)

    for dtype_name in ("float64", "float32"):
        real_dt = np.float64 if dtype_name == "float64" else np.float32
        transform = SphericalHarmonicTransform.create(8, precision=dtype_name)
        sigma = SigmaCoordinate(np.asarray([0.0, 0.2, 0.5, 0.75, 1.0]))
        model = PrimitiveDryModel(
            transform, sigma, integrator="ssprk3", mass_fixer=True, maximum_cfl=0.65
        )
        state = primitive_rest_state(
            transform, sigma.full_levels, perturbation_k=0.2, zonal_wavenumber=3
        )
        model.initialize_mass_target(state)

        monkeypatch.setenv("ARWEN_SPECTRAL_COMPACT_GUARDS", "0")
        sizes.clear()
        cfl_off = model.cfl(state, 30.0)
        cfl_sizes_off = list(sizes)
        sizes.clear()
        model.enforce(state)
        enf_sizes_off = list(sizes)
        st_off, info_off = model.step(state, 30.0)

        monkeypatch.setenv("ARWEN_SPECTRAL_COMPACT_GUARDS", "1")
        sizes.clear()
        cfl_on = model.cfl(state, 30.0)
        cfl_sizes_on = list(sizes)
        sizes.clear()
        model.enforce(state)
        enf_sizes_on = list(sizes)
        st_on, info_on = model.step(state, 30.0)

        assert cfl_off == cfl_on
        assert max(cfl_sizes_off) > 100
        assert cfl_sizes_on == [3]
        assert max(enf_sizes_off) > 100
        assert enf_sizes_on == [1, 4]
        assert st_off.step == st_on.step
        assert info_off == info_on
        for a, b in zip(st_off.fields(), st_on.fields()):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

        def _capture_exc(fn):
            try:
                fn()
            except Exception as exc:
                return type(exc), str(exc)
            return None, None

        monkeypatch.setenv("ARWEN_SPECTRAL_COMPACT_GUARDS", "0")
        e_off = _capture_exc(lambda: model.step(state, 1.0e5))
        monkeypatch.setenv("ARWEN_SPECTRAL_COMPACT_GUARDS", "1")
        e_on = _capture_exc(lambda: model.step(state, 1.0e5))
        assert e_off[0] is ValueError and e_off == e_on

        for part in ("real", "imag"):
            bad_vort = np.array(state.vorticity, copy=True)
            bad_vort[0, 0, 0] = complex(np.nan, 0.0) if part == "real" else complex(0.0, np.nan)
            bad_st = state.with_fields((bad_vort, state.divergence, state.temperature, state.log_surface_pressure))
            monkeypatch.setenv("ARWEN_SPECTRAL_COMPACT_GUARDS", "0")
            e_off = _capture_exc(lambda: model.enforce(bad_st))
            monkeypatch.setenv("ARWEN_SPECTRAL_COMPACT_GUARDS", "1")
            e_on = _capture_exc(lambda: model.enforce(bad_st))
            assert e_off[0] is FloatingPointError and e_off == e_on

        for bad_t in (119.5, 450.5):
            t_grid = np.full((4, transform.grid.nlat, transform.grid.nlon), bad_t, dtype=real_dt)
            t_spec = transform.forward(t_grid)
            bad_st = state.with_fields((state.vorticity, state.divergence, t_spec, state.log_surface_pressure))
            monkeypatch.setenv("ARWEN_SPECTRAL_COMPACT_GUARDS", "0")
            e_off = _capture_exc(lambda: model.enforce(bad_st))
            monkeypatch.setenv("ARWEN_SPECTRAL_COMPACT_GUARDS", "1")
            e_on = _capture_exc(lambda: model.enforce(bad_st))
            assert e_off[0] is FloatingPointError and e_off == e_on

        floor = EVOLVED_SURFACE_PRESSURE_FLOOR_PA * (1.0 - _PRESSURE_ROUNDTRIP_SLACK)
        ceiling = SURFACE_PRESSURE_CEILING_PA * (1.0 + _PRESSURE_ROUNDTRIP_SLACK)
        for target_ps in (
            float(np.nextafter(real_dt(floor), real_dt(0.0))) - 5.0,
            float(np.nextafter(real_dt(floor), real_dt(1e6))) + 5.0,
            float(np.nextafter(real_dt(ceiling), real_dt(0.0))) - 5.0,
            float(np.nextafter(real_dt(ceiling), real_dt(1e7))) + 5.0,
        ):
            lps_grid = np.full((transform.grid.nlat, transform.grid.nlon), math.log(target_ps), dtype=real_dt)
            lps_spec = transform.forward(lps_grid)
            test_st = state.with_fields((state.vorticity, state.divergence, state.temperature, lps_spec))
            monkeypatch.setenv("ARWEN_SPECTRAL_COMPACT_GUARDS", "0")
            e_off = _capture_exc(lambda: model.enforce(test_st))
            monkeypatch.setenv("ARWEN_SPECTRAL_COMPACT_GUARDS", "1")
            e_on = _capture_exc(lambda: model.enforce(test_st))
            assert e_off == e_on


@pytest.mark.skipif(not _HAS_CUPY, reason="CuPy unavailable")
def test_compact_guards_gpu_subnormal_and_signed_zero_regressions(monkeypatch):
    def _capture_exc(fn):
        try:
            return None, fn()
        except Exception as exc:
            return type(exc), str(exc)

    transform = SphericalHarmonicTransform.create(8, backend="cupy", precision="float32")
    sigma = SigmaCoordinate(np.asarray([0.0, 0.2, 0.5, 0.75, 1.0]))
    model = PrimitiveDryModel(transform, sigma, integrator="ssprk3", mass_fixer=True, maximum_cfl=0.65)
    state = primitive_rest_state(transform, sigma.full_levels, perturbation_k=0.2, zonal_wavenumber=3)

    # 1. FP32 subnormal ps = 2^-149 must match OFF (finite CFL, exact enforce text)
    sub = np.float32(2.0 ** -149)
    fake_grid_sub = {
        "u": cp.zeros((4, 8, 16), dtype=cp.float32),
        "v": cp.zeros((4, 8, 16), dtype=cp.float32),
        "temperature": cp.asarray(np.full((4, 8, 16), np.float32(250.0), dtype=np.float32)),
        "ps": cp.asarray(np.full((8, 16), sub, dtype=np.float32)),
    }
    monkeypatch.setattr(model, "grid_state", lambda _s: fake_grid_sub)
    monkeypatch.setenv("ARWEN_SPECTRAL_COMPACT_GUARDS", "0")
    r_cfl_off = _capture_exc(lambda: model.cfl(state, 30.0))
    r_enf_off = _capture_exc(lambda: model.enforce(state))
    monkeypatch.setenv("ARWEN_SPECTRAL_COMPACT_GUARDS", "1")
    r_cfl_on = _capture_exc(lambda: model.cfl(state, 30.0))
    r_enf_on = _capture_exc(lambda: model.enforce(state))
    assert r_cfl_off[0] is None and r_cfl_off == r_cfl_on
    assert r_enf_off[0] is FloatingPointError and r_enf_off == r_enf_on

    # 2. Signed zeros [+0.0, -0.0] in temperature produce exact identical exception text
    fake_grid_sz = {
        "u": cp.zeros((4, 2, 2), dtype=cp.float32),
        "v": cp.zeros((4, 2, 2), dtype=cp.float32),
        "temperature": cp.asarray([[[0.0, -0.0], [0.0, -0.0]]] * 4, dtype=cp.float32),
        "ps": cp.full((2, 2), np.float32(100000.0), dtype=cp.float32),
    }
    monkeypatch.setattr(model, "grid_state", lambda _s: fake_grid_sz)
    monkeypatch.setenv("ARWEN_SPECTRAL_COMPACT_GUARDS", "0")
    e_sz_off = _capture_exc(lambda: model.enforce(state))
    monkeypatch.setenv("ARWEN_SPECTRAL_COMPACT_GUARDS", "1")
    e_sz_on = _capture_exc(lambda: model.enforce(state))
    assert e_sz_off[0] is FloatingPointError and e_sz_off == e_sz_on


# ---------------------------------------------------------------------------
# 5. ARWEN_CHECKPOINT_BATCHED_D2H (CPU + P1-5 arena alias + P1-6 first-fail fence)
# ---------------------------------------------------------------------------
def test_batched_snapshot_waits_once_and_never_reuses_live_views(monkeypatch):
    import arwen_global.spill as spill_mod

    class _FakeStream:
        def __init__(self):
            self.pending = []
            self.sync_calls = 0

        def enqueue(self, src_bytes, dst_view):
            self.pending.append((src_bytes, dst_view))

        def synchronize(self):
            self.sync_calls += 1
            for src_bytes, dst_view in self.pending:
                dst_view[...] = src_bytes
            self.pending.clear()

    class _FakeDevArray:
        def __init__(self, arr, stream, *, fail_after_enqueue=False, contiguous=True):
            self._arr = np.asarray(arr)
            self._stream = stream
            self._fail_after_enqueue = fail_after_enqueue
            self.data = object()
            self.shape = self._arr.shape
            self.dtype = self._arr.dtype
            self.flags = SimpleNamespace(c_contiguous=contiguous)
            self.blocking_calls = 0
            self.async_calls = 0

        def get(self, *, stream=None, out=None, blocking=True):
            if not blocking:
                self.async_calls += 1
                self._stream.enqueue(self._arr.copy(), out)
                if self._fail_after_enqueue:
                    raise RuntimeError("injected device copy failure after enqueue")
                return out
            self.blocking_calls += 1
            if out is not None:
                out[...] = self._arr
                return out
            return self._arr.copy()

    class _FakeXP:
        def __init__(self, stream):
            self._stream = stream
            self.cuda = SimpleNamespace(get_current_stream=lambda: stream)
            self.ascontig_calls = 0

        def ascontiguousarray(self, arr):
            self.ascontig_calls += 1
            if isinstance(arr, _FakeDevArray):
                return _FakeDevArray(np.ascontiguousarray(arr._arr), arr._stream, contiguous=True)
            return np.ascontiguousarray(arr)

    monkeypatch.setattr(
        spill_mod, "pinned_host_array", lambda shape, dtype, *, xp=None: np.zeros(shape, dtype=dtype)
    )

    stream_off = _FakeStream()
    snap_off = PinnedSnapshot(_FakeXP(stream_off))
    stream_on = _FakeStream()
    xp_on = _FakeXP(stream_on)
    snap_on = PinnedSnapshot(xp_on)

    a1 = np.arange(24, dtype=np.float32).reshape(4, 6)
    a2 = np.linspace(-3.0, 5.0, 18, dtype=np.float64).reshape(3, 6)
    a3 = np.arange(12, dtype=np.int32).reshape(3, 4)

    d1_off = _FakeDevArray(a1, stream_off, contiguous=True)
    d2_off = _FakeDevArray(a2, stream_off, contiguous=False)
    d1_on = _FakeDevArray(a1, stream_on, contiguous=True)
    d2_on = _FakeDevArray(a2, stream_on, contiguous=False)

    monkeypatch.setenv("ARWEN_CHECKPOINT_BATCHED_D2H", "0")
    out_off = snap_off.copy({"dev_contig": d1_off, "dev_strided": d2_off, "host_arr": a3}, lambda x: x)
    assert stream_off.sync_calls == 0

    monkeypatch.setenv("ARWEN_CHECKPOINT_BATCHED_D2H", "1")
    out_on = snap_on.copy({"dev_contig": d1_on, "dev_strided": d2_on, "host_arr": a3}, lambda x: x)
    assert stream_on.sync_calls == 1
    assert len(stream_on.pending) == 0
    assert d1_on.async_calls == 1 and d1_on.blocking_calls == 0
    assert xp_on.ascontig_calls == 1
    for k in out_off:
        assert out_off[k].tobytes() == out_on[k].tobytes()

    # P1-6: First transfer starts DMA and raises -> MUST STILL fence stream in finally!
    stream_err = _FakeStream()
    snap_err = PinnedSnapshot(_FakeXP(stream_err))
    bad_first = _FakeDevArray(a1, stream_err, fail_after_enqueue=True, contiguous=True)
    monkeypatch.setenv("ARWEN_CHECKPOINT_BATCHED_D2H", "1")
    with pytest.raises(RuntimeError, match="injected device copy failure after enqueue"):
        snap_err.copy({"first": bad_first}, lambda x: x)
    assert stream_err.sync_calls == 1
    assert len(stream_err.pending) == 0

    # P1-5: Pinned arena alias (previous snapshot view passed as second source)
    # Must match OFF sequential order [11, 11] rather than stale [11, 3]!
    for flag in ("0", "1"):
        st_alias = _FakeStream()
        snap_a = PinnedSnapshot(_FakeXP(st_alias))
        monkeypatch.setenv("ARWEN_CHECKPOINT_BATCHED_D2H", flag)
        first = snap_a.copy(
            {"x": np.array([3], dtype=np.int32), "y": np.array([4], dtype=np.int32)},
            lambda v: v,
        )
        second = snap_a.copy(
            {"x": _FakeDevArray(np.array([11], dtype=np.int32), st_alias), "y": first["x"]},
            lambda v: v,
        )
        assert second["x"].tolist() == [11]
        assert second["y"].tolist() == [11]

    # Subclass of xp.ndarray overriding get(out=...) falls back safely to blocking get
    class _BaseNDArray:
        pass

    class _LegacySubclass(_BaseNDArray):
        def __init__(self, arr):
            self._arr = np.asarray(arr)
            self.data = object()
            self.shape = self._arr.shape
            self.dtype = self._arr.dtype
            self.flags = SimpleNamespace(c_contiguous=True)

        def get(self, out=None):
            if out is not None:
                out[...] = self._arr
                return out
            return self._arr.copy()

    st_sub = _FakeStream()
    xp_sub = _FakeXP(st_sub)
    xp_sub.ndarray = _BaseNDArray
    snap_sub = PinnedSnapshot(xp_sub)
    monkeypatch.setenv("ARWEN_CHECKPOINT_BATCHED_D2H", "1")
    out_sub = snap_sub.copy({"sub": _LegacySubclass(np.array([19], dtype=np.int32))}, lambda v: v)
    assert out_sub["sub"].tolist() == [19]
