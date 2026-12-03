# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Self-contained pure-Python live-interpose reverse-mode bridge for Noah-MP LSM.

Differentiates ``gpuwm.core.noahmp_runtime.noahmp_lsm_step`` (all active CUDA kernels,
all 9 slab helpers in ``gpuwm.core.noahmp_slab_libm``, and all intervening CuPy glue)
with 0 differing forward bits and records its exact reverse sweep on ``RecordingTape``.

All hooks (CuPy ufuncs/array ops, slab helpers, and kernel loaders) are installed ONLY
for the duration of the ``noahmp_lsm_step`` call via context managers and restored in
``finally`` blocks, leaving zero global state behind.  Zero external libraries are used.
"""
from __future__ import annotations

import contextlib
import re
import sys
from typing import Any, Callable

import cupy as cp
import numpy as np

from ..autograd import RecordingTape, Var
from . import noahmp_ad as _nmp_ad

NOOP_KERNELS = frozenset({
    "noahmp_glacier_driver_resident",
    "noahmp_energy_masks",
    "noahmp_take_rows",
})

_ACTIVE_TRACER: dict[str, Any] = {"engine": None, "enabled": False}

#: Module-level dicts in ``gpuwm.core.noahmp*`` that hold launched kernel handles (``_KERNEL_CACHE``,
#: ``_ROOT_FRACTION_KERNELS``, ...): emptied while a step is traced (``_hook_noahmp_slab_and_kernels``).
KERNEL_CACHE_NAME = re.compile(r"^_[A-Z0-9_]*(KERNELS|KERNEL_CACHE)$")


@contextlib.contextmanager
def _pause_tracer():
    prev = _ACTIVE_TRACER["enabled"]
    _ACTIVE_TRACER["enabled"] = False
    try:
        yield prev
    finally:
        _ACTIVE_TRACER["enabled"] = prev


def _is_float_arr(x: Any) -> bool:
    return isinstance(x, cp.ndarray) and x.dtype in (cp.float32, cp.float64)


def _raw(x: Any) -> Any:
    if isinstance(x, TracedArray):
        b = x.base
        if (
            type(b) is cp.ndarray
            and b.shape == x.shape
            and b.strides == x.strides
            and b.dtype == x.dtype
            and int(b.data.ptr) == int(x.data.ptr)
        ):
            return b
        return cp.ndarray.view(x, cp.ndarray)
    return x


def _wrap(x: Any, eng: "NoahmpTapeBridge") -> Any:
    if _is_float_arr(x) and not isinstance(x, TracedArray):
        eng.pin(x)
        return x.view(TracedArray)
    return x


def _root_array(a: cp.ndarray) -> cp.ndarray:
    r = a
    seen: set[int] = set()
    while isinstance(r.base, cp.ndarray) and id(r.base) not in seen:
        seen.add(id(r))
        r = r.base
    return cp.ndarray.view(r, cp.ndarray) if isinstance(r, TracedArray) else r


def _safe_tuple(x: Any) -> list[int]:
    if isinstance(x, (tuple, list)):
        return [int(v) for v in x]
    return [int(x)] if x is not None else []


_DET_SUM_LAST_K = None


def _get_det_sum_kernel():
    global _DET_SUM_LAST_K
    if _DET_SUM_LAST_K is None:
        _DET_SUM_LAST_K = cp.RawKernel(
            r"""
extern "C" __global__ void det_sum_last_f64(
    const double* __restrict__ x, double* __restrict__ out, long long outer, long long inner)
{
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= outer) return;
    const double* row = x + r * inner;
    double acc = 0.0;
    for (long long c = 0; c < inner; ++c) acc += row[c];
    out[r] = acc;
}
""",
            "det_sum_last_f64",
        )
    return _DET_SUM_LAST_K


def _det_sum_axis(arr: cp.ndarray, axis: int | tuple[int, ...], keepdims: bool = False) -> cp.ndarray:
    a = arr.astype(cp.float64, copy=False)
    ndim = a.ndim
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    axes = tuple(ax if ax >= 0 else ndim + ax for ax in axes)
    keep_axes = tuple(i for i in range(ndim) if i not in axes)
    perm = keep_axes + axes
    ap = cp.ascontiguousarray(cp.transpose(a, perm))
    outer = 1
    for i in keep_axes:
        outer *= int(a.shape[i])
    inner = int(ap.size // max(outer, 1))
    out = cp.empty(outer, dtype=cp.float64)
    if outer > 0:
        _get_det_sum_kernel()(
            ((outer + 127) // 128,),
            (128,),
            (ap, out, np.int64(outer), np.int64(inner)),
        )
    if keepdims:
        out_shape = tuple(1 if i in axes else int(a.shape[i]) for i in range(ndim))
    else:
        out_shape = tuple(int(a.shape[i]) for i in keep_axes)
    return out.reshape(out_shape)


def _reduce_broadcast_grad(g: cp.ndarray, target_shape: tuple[int, ...]) -> cp.ndarray:
    if g.shape == target_shape:
        return g
    res = g
    while res.ndim > len(target_shape):
        res = _det_sum_axis(res, 0, keepdims=False)
    for ax, (gs, ts) in enumerate(zip(res.shape, target_shape)):
        if ts == 1 and gs != 1:
            res = _det_sum_axis(res, ax, keepdims=True)
    return res.reshape(target_shape)


def _deterministic_index_add(gv: cp.ndarray, key: Any, cot: cp.ndarray) -> None:
    """Bitwise-deterministic scatter-add into ``gv[key] += cot``."""
    if isinstance(key, cp.ndarray) and key.ndim == 1 and key.dtype.kind in "iu":
        if key.size <= 1 or bool(cp.all(key[1:] > key[:-1]).item()):
            gv[key] += cot
            return
    if isinstance(key, tuple) and all(isinstance(k, cp.ndarray) and k.dtype.kind in "iu" for k in key):
        flat = cp.ravel_multi_index(key, gv.shape)
        if flat.size <= 1 or bool(cp.all(flat[1:] > flat[:-1]).item()):
            gv.reshape(-1)[flat] += cot.reshape(-1)
            return
    if (
        isinstance(key, tuple)
        and len(key) >= 2
        and isinstance(key[0], slice)
        and key[0] == slice(None)
        and all(isinstance(k, cp.ndarray) and k.dtype.kind in "iu" for k in key[1:])
    ):
        flat = cp.ravel_multi_index(key[1:], gv.shape[1:])
        if flat.size <= 1 or bool(cp.all(flat[1:] > flat[:-1]).item()):
            gv.reshape(gv.shape[0], -1)[:, flat] += cot.reshape(cot.shape[0], -1)
            return
    gv_np = cp.asnumpy(gv)
    cot_np = cp.asnumpy(cot)
    key_np = cp.asnumpy(key) if isinstance(key, cp.ndarray) else tuple(
        cp.asnumpy(k) if isinstance(k, cp.ndarray) else k for k in key
    )
    np.add.at(gv_np, key_np, cot_np)
    gv[...] = cp.asarray(gv_np)


# ---------------------------------------------------------------------------
# Pure-Python Host-Snapshotting Noah-MP Reverse Tape Bridge
# ---------------------------------------------------------------------------
class NoahmpTapeBridge:
    """Pure-Python reverse-mode engine for a single ``noahmp_lsm_step`` call."""

    def __init__(self) -> None:
        self._ops: list[tuple[str, Callable[[], None], tuple[int, ...], bool]] = []
        self._snaps: dict[int, tuple[cp.ndarray, np.ndarray]] = {}
        self._next_sid = 0
        self._keepalive: list[cp.ndarray] = []
        self._root_by_ptr: dict[int, cp.ndarray] = {}
        self._grad_by_root: dict[int, cp.ndarray] = {}
        self.active: bool = False
        self._in_hook: bool = False
        self.kernel_counts: dict[str, int] = {}
        self.unhandled_kernels: list[str] = []

    def close(self) -> None:
        self._ops.clear()
        self._snaps.clear()
        self._keepalive.clear()
        self._root_by_ptr.clear()
        self._grad_by_root.clear()
        self.active = False

    def pin(self, arr: cp.ndarray) -> cp.ndarray:
        if not isinstance(arr, cp.ndarray):
            return arr
        root = _root_array(arr)
        rptr = int(root.data.ptr)
        if rptr not in self._root_by_ptr:
            self._root_by_ptr[rptr] = root
            self._keepalive.append(root)
        if arr is not root:
            self._keepalive.append(_raw(arr))
        return arr

    def snapshot_array(self, arr: cp.ndarray) -> int:
        raw = _raw(arr)
        sid = self._next_sid
        self._next_sid += 1
        # Store pre-write snapshot in host RAM to keep GPU peak minimal
        self._snaps[sid] = (raw, cp.asnumpy(raw))
        return sid

    def grad_view(self, arr: cp.ndarray) -> cp.ndarray | None:
        if not isinstance(arr, cp.ndarray) or arr.dtype not in (cp.float32, cp.float64):
            return None
        root = _root_array(arr)
        raw = _raw(arr)
        rptr = int(root.data.ptr)
        if rptr not in self._root_by_ptr:
            self.pin(arr)
        g_flat = self._grad_by_root.get(rptr)
        if g_flat is None:
            g_flat = cp.zeros(root.size, dtype=cp.float64)
            self._grad_by_root[rptr] = g_flat
        itemsize = raw.dtype.itemsize
        byte_off = int(raw.data.ptr) - rptr
        if byte_off % itemsize != 0:
            raise RuntimeError(f"Unaligned float view offset {byte_off}")
        elem_off = byte_off // itemsize
        g_strides = tuple((s // itemsize) * 8 for s in raw.strides)
        memptr = g_flat.data + elem_off * 8
        return cp.ndarray(shape=raw.shape, dtype=cp.float64, memptr=memptr, strides=g_strides)

    def take_and_zero_grad(self, arr: cp.ndarray) -> cp.ndarray | None:
        if not isinstance(arr, cp.ndarray) or arr.dtype not in (cp.float32, cp.float64):
            return None
        raw = _raw(arr)
        root = _root_array(raw)
        rptr = int(root.data.ptr)
        if rptr not in self._grad_by_root:
            return None
        gv = self.grad_view(raw)
        if gv is None:
            return None
        cot = gv.copy()
        gv[...] = 0.0
        return cot

    def add_grad(self, arr: cp.ndarray, delta: cp.ndarray) -> None:
        gv = self.grad_view(arr)
        if gv is not None:
            gv += delta.astype(cp.float64, copy=False).reshape(gv.shape)

    def record_custom_op(
        self,
        name: str,
        fn: Callable[[], None],
        snapshot_ids: tuple[int, ...] = (),
        auto_restore: bool = True,
    ) -> None:
        self._ops.append((name, fn, tuple(snapshot_ids), bool(auto_restore)))

    def reverse_all(self) -> None:
        prev = self._in_hook
        self._in_hook = True
        try:
            while self._ops:
                _name, fn, sids, auto_restore = self._ops.pop()
                if auto_restore and sids:
                    for sid in sids:
                        target, host_saved = self._snaps.pop(sid)
                        target[...] = cp.asarray(host_saved)
                fn()
        finally:
            self._in_hook = prev

    def _build_meta(self, kname: str, grid, block, kargs, shared_mem: int = 0) -> dict[str, Any]:
        arg_specs = []
        for idx, a in enumerate(kargs):
            if isinstance(a, cp.ndarray):
                arg_specs.append({
                    "idx": idx,
                    "kind": "ndarray",
                    "shape": [int(s) for s in a.shape],
                    "dtype": str(a.dtype),
                    "nbytes": int(a.nbytes),
                    "f_contig": bool(a.flags.f_contiguous),
                    "c_contig": bool(a.flags.c_contiguous),
                })
            elif isinstance(a, (int, float, bool, np.number, np.bool_)):
                arg_specs.append({
                    "idx": idx,
                    "kind": "scalar",
                    "dtype": type(a).__name__,
                    "value": float(a) if isinstance(a, (float, np.floating)) else int(a),
                })
            else:
                arg_specs.append({"idx": idx, "kind": type(a).__name__})
        return {
            "kernel": kname,
            "grid": _safe_tuple(grid),
            "block": _safe_tuple(block),
            "shared_mem": int(shared_mem),
            "arg_specs": arg_specs,
        }

    def record_cuda_kernel(self, raw_fn, kname: str, args, kwargs):
        self._in_hook = True
        try:
            if len(args) >= 3:
                grid, block, kargs, extra = args[0], args[1], args[2], args[3:]
            else:
                grid = kwargs.pop("grid", args[0] if len(args) > 0 else None)
                block = kwargs.pop("block", args[1] if len(args) > 1 else None)
                kargs = kwargs.pop("args", args[2] if len(args) > 2 else ())
                extra = ()
            kargs_raw = tuple(_raw(a) for a in (kargs or ()))
            shared_mem = int(kwargs.get("shared_mem", 0))

            if kname in NOOP_KERNELS:
                return raw_fn(grid, block, kargs_raw, *extra, **kwargs)

            entry = _nmp_ad.AD_REGISTRY.get(kname)
            if entry is None:
                self.unhandled_kernels.append(kname)
                return raw_fn(grid, block, kargs_raw, *extra, **kwargs)

            self.kernel_counts[kname] = self.kernel_counts.get(kname, 0) + 1
            meta = self._build_meta(kname, grid, block, kargs_raw, shared_mem=shared_mem)

            for a in kargs_raw:
                if isinstance(a, cp.ndarray):
                    self.pin(a)

            in_idxs = list(entry["active_in_indices"])
            out_idxs = list(entry["active_out_indices"])
            inout_idxs = set(in_idxs) & set(out_idxs)
            deriv_fp64 = bool(entry.get("deriv_fp64", False))
            bwd_fn = entry["bwd"]

            sids: list[int] = []
            snap_ptrs: set[int] = set()
            for oi in out_idxs:
                if oi < len(kargs_raw) and isinstance(kargs_raw[oi], cp.ndarray):
                    arr_o = kargs_raw[oi]
                    if arr_o.dtype in (cp.float32, cp.float64) and arr_o.nbytes > 0:
                        ptr_o = int(arr_o.data.ptr)
                        if ptr_o not in snap_ptrs:
                            sids.append(self.snapshot_array(arr_o))
                            snap_ptrs.add(ptr_o)

            # Execute unmodified forward kernel (0 differing forward bits)
            res = raw_fn(grid, block, kargs_raw, *extra, **kwargs)
            kargs_saved = kargs_raw

            def _bwd_kernel():
                inputs_dev = {i: a for i, a in enumerate(kargs_saved) if isinstance(a, cp.ndarray)}
                dy_dev: dict[int, cp.ndarray] = {}
                any_nz = False
                for oi in out_idxs:
                    if oi not in inputs_dev:
                        continue
                    arr_o = inputs_dev[oi]
                    gv = self.grad_view(arr_o)
                    if gv is None:
                        continue
                    c_arr = gv.copy()
                    gv[...] = 0.0
                    if bool(cp.any(c_arr != 0.0).item()):
                        any_nz = True
                    target_dt = cp.float64 if deriv_fp64 else arr_o.dtype
                    dy_dev[oi] = cp.ascontiguousarray(c_arr, dtype=target_dt)
                if not any_nz:
                    return
                grads_in = bwd_fn(inputs_dev, dy_dev, meta)
                for ii, g_arr in grads_in.items():
                    if ii in inputs_dev and g_arr is not None:
                        self.add_grad(inputs_dev[ii], g_arr)

            self.record_custom_op(
                f"noahmp::{kname}",
                _bwd_kernel,
                snapshot_ids=tuple(sids),
                auto_restore=True,
            )
            return res
        finally:
            self._in_hook = False


# ---------------------------------------------------------------------------
# Zero-Copy TracedArray + Context-Managed CuPy Ufunc Interception
# ---------------------------------------------------------------------------
def _rec_add(eng: NoahmpTapeBridge, a, b, out):
    fa, fb = _is_float_arr(a), _is_float_arr(b)
    if not (fa or fb):
        return
    if fa: eng.pin(a)
    if fb: eng.pin(b)
    eng.pin(out)
    sa = a.shape if fa else None
    sb = b.shape if fb else None

    def _bwd():
        cot = eng.take_and_zero_grad(out)
        if cot is None:
            return
        if fa: eng.add_grad(a, _reduce_broadcast_grad(cot, sa))
        if fb: eng.add_grad(b, _reduce_broadcast_grad(cot, sb))

    eng.record_custom_op("traced::add", _bwd)


def _rec_sub(eng: NoahmpTapeBridge, a, b, out):
    fa, fb = _is_float_arr(a), _is_float_arr(b)
    if not (fa or fb):
        return
    if fa: eng.pin(a)
    if fb: eng.pin(b)
    eng.pin(out)
    sa = a.shape if fa else None
    sb = b.shape if fb else None

    def _bwd():
        cot = eng.take_and_zero_grad(out)
        if cot is None:
            return
        if fa: eng.add_grad(a, _reduce_broadcast_grad(cot, sa))
        if fb: eng.add_grad(b, _reduce_broadcast_grad(-cot, sb))

    eng.record_custom_op("traced::sub", _bwd)


def _rec_mul(eng: NoahmpTapeBridge, a, b, out):
    fa, fb = _is_float_arr(a), _is_float_arr(b)
    if not (fa or fb):
        return
    if fa: eng.pin(a)
    if fb: eng.pin(b)
    eng.pin(out)
    a64 = cp.asnumpy(_raw(a).astype(cp.float64, copy=False)) if (fb and fa) else (float(a) if (fb and not fa) else None)
    b64 = cp.asnumpy(_raw(b).astype(cp.float64, copy=False)) if (fa and fb) else (float(b) if (fa and not fb) else None)
    sa = a.shape if fa else None
    sb = b.shape if fb else None

    def _bwd():
        cot = eng.take_and_zero_grad(out)
        if cot is None:
            return
        if fa:
            bv = cp.asarray(b64) if isinstance(b64, np.ndarray) else b64
            eng.add_grad(a, _reduce_broadcast_grad(cot * bv, sa))
        if fb:
            av = cp.asarray(a64) if isinstance(a64, np.ndarray) else a64
            eng.add_grad(b, _reduce_broadcast_grad(cot * av, sb))

    eng.record_custom_op("traced::mul", _bwd)


def _rec_div(eng: NoahmpTapeBridge, a, b, out):
    fa, fb = _is_float_arr(a), _is_float_arr(b)
    if not (fa or fb):
        return
    if fa: eng.pin(a)
    if fb: eng.pin(b)
    eng.pin(out)
    a64 = cp.asnumpy(_raw(a).astype(cp.float64, copy=False)) if fa else float(a)
    b64 = cp.asnumpy(_raw(b).astype(cp.float64, copy=False)) if fb else float(b)
    sa = a.shape if fa else None
    sb = b.shape if fb else None

    def _bwd():
        cot = eng.take_and_zero_grad(out)
        if cot is None:
            return
        bv = cp.asarray(b64) if isinstance(b64, np.ndarray) else b64
        # a zero cotangent contributes exactly zero: where the glue masks a quotient whose divisor is 0 (Noah-MP's
        # ice fraction snice / (snice + snliq) in an empty snow layer, kept out by cp.where), 0 / 0 gave NaN
        live = cot != 0
        if fa:
            eng.add_grad(a, _reduce_broadcast_grad(cp.where(live, cot / bv, 0.0), sa))
        if fb:
            av = cp.asarray(a64) if isinstance(a64, np.ndarray) else a64
            eng.add_grad(b, _reduce_broadcast_grad(cp.where(live, -cot * av / (bv * bv), 0.0), sb))

    eng.record_custom_op("traced::div", _bwd)


def _rec_pow(eng: NoahmpTapeBridge, a, b, out):
    fa, fb = _is_float_arr(a), _is_float_arr(b)
    if not (fa or fb):
        return
    if fa: eng.pin(a)
    if fb: eng.pin(b)
    eng.pin(out)
    a64 = cp.asnumpy(_raw(a).astype(cp.float64, copy=False)) if fa else float(a)
    b64 = cp.asnumpy(_raw(b).astype(cp.float64, copy=False)) if fb else float(b)
    out64 = cp.asnumpy(_raw(out).astype(cp.float64, copy=False))
    sa = a.shape if fa else None
    sb = b.shape if fb else None

    def _bwd():
        cot = eng.take_and_zero_grad(out)
        if cot is None:
            return
        av = cp.asarray(a64) if isinstance(a64, np.ndarray) else a64
        bv = cp.asarray(b64) if isinstance(b64, np.ndarray) else b64
        ov = cp.asarray(out64)
        if fa:
            safe_a = cp.where(av != 0.0, av, 1.0)
            da = cp.where(av != 0.0, bv * cp.power(safe_a, bv - 1.0), 0.0)
            eng.add_grad(a, _reduce_broadcast_grad(cot * da, sa))
        if fb:
            safe_a = cp.where(av > 0.0, av, 1.0)
            db = cp.where(av > 0.0, ov * cp.log(safe_a), 0.0)
            eng.add_grad(b, _reduce_broadcast_grad(cot * db, sb))

    eng.record_custom_op("traced::pow", _bwd)


def _rec_copy_cast(eng: NoahmpTapeBridge, src, out, op_name: str = "traced::copy"):
    if not (_is_float_arr(src) and _is_float_arr(out)):
        return
    if (
        int(src.data.ptr) == int(out.data.ptr)
        and src.shape == out.shape
        and src.strides == out.strides
        and src.dtype == out.dtype
    ):
        return
    eng.pin(src)
    eng.pin(out)
    src_shape = src.shape

    def _bwd():
        cot = eng.take_and_zero_grad(out)
        if cot is not None:
            eng.add_grad(src, _reduce_broadcast_grad(cot, src_shape))

    eng.record_custom_op(op_name, _bwd)


_UFUNC_FORWARD = {np.add: "__add__", np.subtract: "__sub__", np.multiply: "__mul__", np.true_divide: "__truediv__",
                  np.power: "__pow__"}
_UFUNC_REFLECTED = {np.add: "__radd__", np.subtract: "__rsub__", np.multiply: "__rmul__",
                    np.true_divide: "__rtruediv__", np.power: "__rpow__"}


class TracedArray(cp.ndarray):
    """Zero-copy CuPy ndarray subclass recording glue ops on NoahmpTapeBridge."""

    def _eng(self) -> NoahmpTapeBridge | None:
        if _ACTIVE_TRACER["enabled"]:
            e = _ACTIVE_TRACER["engine"]
            if e is not None and e.active and not e._in_hook:
                return e
        return None

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        # A numpy scalar on the left (``np.float32(0.5) * dz1``, ``one + qv``: Noah-MP's slab glue spells its
        # constants so) reaches the array through numpy's ufunc protocol, not through __rmul__ / __radd__, and
        # CuPy's own __array_ufunc__ evaluated it untraced: the reference height z = 0.5 dz, the CO2 and O2
        # partial pressures and the q2 = qv / (1 + qv) denominator carried no derivative. Route the five
        # arithmetic ufuncs with one array operand through the traced operators.
        if method == "__call__" and not kwargs and len(inputs) == 2:
            a, b = inputs
            if b is self and not isinstance(a, cp.ndarray) and ufunc in _UFUNC_REFLECTED:
                return getattr(self, _UFUNC_REFLECTED[ufunc])(a)
            if a is self and not isinstance(b, cp.ndarray) and ufunc in _UFUNC_FORWARD:
                return getattr(self, _UFUNC_FORWARD[ufunc])(b)
        return cp.ndarray.__array_ufunc__(self, ufunc, method, *inputs, **kwargs)

    def __add__(self, other):
        out = cp.ndarray.__add__(_raw(self), _raw(other))
        e = self._eng()
        if e is not None and _is_float_arr(out):
            _rec_add(e, self, other, out)
            return _wrap(out, e)
        return out

    def __radd__(self, other):
        out = cp.ndarray.__radd__(_raw(self), _raw(other))
        e = self._eng()
        if e is not None and _is_float_arr(out):
            _rec_add(e, other, self, out)
            return _wrap(out, e)
        return out

    def __sub__(self, other):
        out = cp.ndarray.__sub__(_raw(self), _raw(other))
        e = self._eng()
        if e is not None and _is_float_arr(out):
            _rec_sub(e, self, other, out)
            return _wrap(out, e)
        return out

    def __rsub__(self, other):
        out = cp.ndarray.__rsub__(_raw(self), _raw(other))
        e = self._eng()
        if e is not None and _is_float_arr(out):
            _rec_sub(e, other, self, out)
            return _wrap(out, e)
        return out

    def __mul__(self, other):
        out = cp.ndarray.__mul__(_raw(self), _raw(other))
        e = self._eng()
        if e is not None and _is_float_arr(out):
            _rec_mul(e, self, other, out)
            return _wrap(out, e)
        return out

    def __rmul__(self, other):
        out = cp.ndarray.__rmul__(_raw(self), _raw(other))
        e = self._eng()
        if e is not None and _is_float_arr(out):
            _rec_mul(e, other, self, out)
            return _wrap(out, e)
        return out

    def __truediv__(self, other):
        out = cp.ndarray.__truediv__(_raw(self), _raw(other))
        e = self._eng()
        if e is not None and _is_float_arr(out):
            _rec_div(e, self, other, out)
            return _wrap(out, e)
        return out

    def __rtruediv__(self, other):
        out = cp.ndarray.__rtruediv__(_raw(self), _raw(other))
        e = self._eng()
        if e is not None and _is_float_arr(out):
            _rec_div(e, other, self, out)
            return _wrap(out, e)
        return out

    def __pow__(self, other):
        out = cp.ndarray.__pow__(_raw(self), _raw(other))
        e = self._eng()
        if e is not None and _is_float_arr(out):
            _rec_pow(e, self, other, out)
            return _wrap(out, e)
        return out

    def __rpow__(self, other):
        out = cp.ndarray.__rpow__(_raw(self), _raw(other))
        e = self._eng()
        if e is not None and _is_float_arr(out):
            _rec_pow(e, other, self, out)
            return _wrap(out, e)
        return out

    def __neg__(self):
        out = cp.ndarray.__neg__(_raw(self))
        e = self._eng()
        if e is not None and _is_float_arr(out):
            e.pin(self); e.pin(out)
            def _bwd():
                cot = e.take_and_zero_grad(out)
                if cot is not None:
                    e.add_grad(self, -cot)
            e.record_custom_op("traced::neg", _bwd)
            return _wrap(out, e)
        return out

    def __pos__(self):
        return self

    def __iadd__(self, other):
        e = self._eng()
        if e is not None and _is_float_arr(self):
            e.pin(self)
            fb = _is_float_arr(other)
            if fb:
                e.pin(other)
                sb = other.shape
            sid = e.snapshot_array(self)
            cp.ndarray.__iadd__(_raw(self), _raw(other))
            def _bwd():
                if fb:
                    gv = e.grad_view(self)
                    if gv is not None:
                        e.add_grad(other, _reduce_broadcast_grad(gv.copy(), sb))
            e.record_custom_op("traced::iadd", _bwd, snapshot_ids=(sid,), auto_restore=True)
            return self
        cp.ndarray.__iadd__(_raw(self), _raw(other))
        return self

    def __isub__(self, other):
        e = self._eng()
        if e is not None and _is_float_arr(self):
            e.pin(self)
            fb = _is_float_arr(other)
            if fb:
                e.pin(other)
                sb = other.shape
            sid = e.snapshot_array(self)
            cp.ndarray.__isub__(_raw(self), _raw(other))
            def _bwd():
                if fb:
                    gv = e.grad_view(self)
                    if gv is not None:
                        e.add_grad(other, _reduce_broadcast_grad(-gv, sb))
            e.record_custom_op("traced::isub", _bwd, snapshot_ids=(sid,), auto_restore=True)
            return self
        cp.ndarray.__isub__(_raw(self), _raw(other))
        return self

    def __imul__(self, other):
        e = self._eng()
        if e is not None and _is_float_arr(self):
            e.pin(self)
            fb = _is_float_arr(other)
            a64 = cp.asnumpy(_raw(self).astype(cp.float64, copy=False)) if fb else None
            b64 = cp.asnumpy(_raw(other).astype(cp.float64, copy=False)) if fb else float(other)
            sb = other.shape if fb else None
            if fb:
                e.pin(other)
            sid = e.snapshot_array(self)
            cp.ndarray.__imul__(_raw(self), _raw(other))
            def _bwd():
                cot = e.take_and_zero_grad(self)
                if cot is None:
                    return
                bv = cp.asarray(b64) if isinstance(b64, np.ndarray) else b64
                e.add_grad(self, cot * bv)
                if fb:
                    e.add_grad(other, _reduce_broadcast_grad(cot * cp.asarray(a64), sb))
            e.record_custom_op("traced::imul", _bwd, snapshot_ids=(sid,), auto_restore=True)
            return self
        cp.ndarray.__imul__(_raw(self), _raw(other))
        return self

    def __itruediv__(self, other):
        e = self._eng()
        if e is not None and _is_float_arr(self):
            e.pin(self)
            fb = _is_float_arr(other)
            a64 = cp.asnumpy(_raw(self).astype(cp.float64, copy=False)) if fb else None
            b64 = cp.asnumpy(_raw(other).astype(cp.float64, copy=False)) if fb else float(other)
            sb = other.shape if fb else None
            if fb:
                e.pin(other)
            sid = e.snapshot_array(self)
            cp.ndarray.__itruediv__(_raw(self), _raw(other))
            def _bwd():
                cot = e.take_and_zero_grad(self)
                if cot is None:
                    return
                bv = cp.asarray(b64) if isinstance(b64, np.ndarray) else b64
                e.add_grad(self, cot / bv)
                if fb:
                    e.add_grad(other, _reduce_broadcast_grad(-cot * cp.asarray(a64) / (bv * bv), sb))
            e.record_custom_op("traced::itruediv", _bwd, snapshot_ids=(sid,), auto_restore=True)
            return self
        cp.ndarray.__itruediv__(_raw(self), _raw(other))
        return self

    def astype(self, dtype, order="K", casting=None, subok=None, copy=True):
        out = cp.ndarray.astype(_raw(self), dtype, order=order, copy=copy)
        e = self._eng()
        if e is not None and _is_float_arr(out):
            _rec_copy_cast(e, self, out, "traced::astype")
            return _wrap(out, e)
        return out

    def copy(self, order="C"):
        out = cp.ndarray.copy(_raw(self), order=order)
        e = self._eng()
        if e is not None and _is_float_arr(out):
            _rec_copy_cast(e, self, out, "traced::copy")
            return _wrap(out, e)
        return out

    def reshape(self, *shape, order="C"):
        out = cp.ndarray.reshape(_raw(self), *shape, order=order)
        e = self._eng()
        if e is not None and _is_float_arr(out):
            if int(out.data.ptr) != int(self.data.ptr):
                src_shape = self.shape
                ord_saved = order
                e.pin(self); e.pin(out)
                def _bwd():
                    cot = e.take_and_zero_grad(out)
                    if cot is not None:
                        e.add_grad(self, cot.reshape(src_shape, order=ord_saved))
                e.record_custom_op("traced::reshape_copy", _bwd)
            return _wrap(out, e)
        return out

    def __getitem__(self, key):
        raw_key = _raw(key) if isinstance(key, TracedArray) else (
            tuple(_raw(k) for k in key) if isinstance(key, tuple) else key
        )
        out = cp.ndarray.__getitem__(_raw(self), raw_key)
        e = self._eng()
        if e is not None and _is_float_arr(out):
            r_self = _root_array(self)
            r_out = _root_array(out)
            if int(r_out.data.ptr) != int(r_self.data.ptr):
                e.pin(self); e.pin(out)
                saved_key = raw_key.copy() if isinstance(raw_key, cp.ndarray) else (
                    tuple(k.copy() if isinstance(k, cp.ndarray) else k for k in raw_key)
                    if isinstance(raw_key, tuple) else raw_key
                )
                def _bwd():
                    cot = e.take_and_zero_grad(out)
                    if cot is None:
                        return
                    gv = e.grad_view(self)
                    if gv is None:
                        return
                    if isinstance(saved_key, cp.ndarray) and saved_key.dtype == cp.bool_:
                        gv[saved_key] += cot
                    elif isinstance(saved_key, tuple) and all(isinstance(k, (slice, int, np.integer)) for k in saved_key):
                        gv[saved_key] += cot
                    else:
                        _deterministic_index_add(gv, saved_key, cot)
                e.record_custom_op("traced::getitem_fancy", _bwd)
            return _wrap(out, e)
        return out

    def __setitem__(self, key, value):
        raw_key = _raw(key) if isinstance(key, TracedArray) else (
            tuple(_raw(k) for k in key) if isinstance(key, tuple) else key
        )
        e = self._eng()
        if e is not None and _is_float_arr(self):
            e.pin(self)
            fv = _is_float_arr(value)
            if fv:
                e.pin(value)
                vshape = value.shape
            sid = e.snapshot_array(self)
            cp.ndarray.__setitem__(_raw(self), raw_key, _raw(value))
            saved_key = raw_key.copy() if isinstance(raw_key, cp.ndarray) else (
                tuple(k.copy() if isinstance(k, cp.ndarray) else k for k in raw_key)
                if isinstance(raw_key, tuple) else raw_key
            )
            def _bwd():
                gv = e.grad_view(self)
                if gv is None:
                    return
                cot = gv[saved_key].copy()
                gv[saved_key] = 0.0
                if fv:
                    e.add_grad(value, _reduce_broadcast_grad(cot, vshape))
            e.record_custom_op("traced::setitem", _bwd, snapshot_ids=(sid,), auto_restore=True)
            return
        cp.ndarray.__setitem__(_raw(self), raw_key, _raw(value))


def _has_traced(*objs) -> bool:
    for o in objs:
        if isinstance(o, TracedArray):
            return True
        if isinstance(o, (list, tuple)) and _has_traced(*o):
            return True
    return False


@contextlib.contextmanager
def _trace_cupy_glue(engine: NoahmpTapeBridge):
    prev_eng = _ACTIVE_TRACER["engine"]
    prev_en = _ACTIVE_TRACER["enabled"]
    _ACTIVE_TRACER["engine"] = engine
    _ACTIVE_TRACER["enabled"] = True

    names = (
        "where", "maximum", "minimum", "clip", "sqrt", "exp", "log",
        "power", "abs", "fabs", "stack", "concatenate",
        "ascontiguousarray", "asfortranarray", "asarray",
        "empty", "empty_like", "zeros", "zeros_like", "ones", "ones_like",
        "full", "full_like", "sin", "cos", "tanh", "square",
    )
    orig = {nm: getattr(cp, nm) for nm in names}

    def _eng() -> NoahmpTapeBridge | None:
        if _ACTIVE_TRACER["enabled"]:
            e = _ACTIVE_TRACER["engine"]
            if e is not None and e.active and not e._in_hook:
                return e
        return None

    def _w_where(cond, x=None, y=None):
        if x is None and y is None:
            return orig["where"](_raw(cond))
        out = orig["where"](_raw(cond), _raw(x), _raw(y))
        e = _eng()
        if e is not None and _is_float_arr(out) and _has_traced(x, y):
            c_bool = cp.asnumpy(orig["asarray"](_raw(cond), dtype=cp.bool_))
            fx, fy = _is_float_arr(x), _is_float_arr(y)
            if fx: e.pin(x)
            if fy: e.pin(y)
            e.pin(out)
            sx = x.shape if fx else None
            sy = y.shape if fy else None
            def _bwd():
                cot = e.take_and_zero_grad(out)
                if cot is None:
                    return
                cb = cp.asarray(c_bool)
                if fx: e.add_grad(x, _reduce_broadcast_grad(orig["where"](cb, cot, 0.0), sx))
                if fy: e.add_grad(y, _reduce_broadcast_grad(orig["where"](cb, 0.0, cot), sy))
            e.record_custom_op("traced::where", _bwd)
            return _wrap(out, e)
        return out

    def _w_maximum(x, y, *args, **kwargs):
        out = orig["maximum"](_raw(x), _raw(y), *args, **kwargs)
        e = _eng()
        if e is not None and _is_float_arr(out) and _has_traced(x, y):
            mask = cp.asnumpy(_raw(x) >= _raw(y))
            fx, fy = _is_float_arr(x), _is_float_arr(y)
            if fx: e.pin(x)
            if fy: e.pin(y)
            e.pin(out)
            sx = x.shape if fx else None
            sy = y.shape if fy else None
            def _bwd():
                cot = e.take_and_zero_grad(out)
                if cot is None:
                    return
                m = cp.asarray(mask)
                if fx: e.add_grad(x, _reduce_broadcast_grad(orig["where"](m, cot, 0.0), sx))
                if fy: e.add_grad(y, _reduce_broadcast_grad(orig["where"](m, 0.0, cot), sy))
            e.record_custom_op("traced::maximum", _bwd)
            return _wrap(out, e)
        return out

    def _w_minimum(x, y, *args, **kwargs):
        out = orig["minimum"](_raw(x), _raw(y), *args, **kwargs)
        e = _eng()
        if e is not None and _is_float_arr(out) and _has_traced(x, y):
            mask = cp.asnumpy(_raw(x) <= _raw(y))
            fx, fy = _is_float_arr(x), _is_float_arr(y)
            if fx: e.pin(x)
            if fy: e.pin(y)
            e.pin(out)
            sx = x.shape if fx else None
            sy = y.shape if fy else None
            def _bwd():
                cot = e.take_and_zero_grad(out)
                if cot is None:
                    return
                m = cp.asarray(mask)
                if fx: e.add_grad(x, _reduce_broadcast_grad(orig["where"](m, cot, 0.0), sx))
                if fy: e.add_grad(y, _reduce_broadcast_grad(orig["where"](m, 0.0, cot), sy))
            e.record_custom_op("traced::minimum", _bwd)
            return _wrap(out, e)
        return out

    def _w_clip(a, a_min=None, a_max=None, out=None):
        res = orig["clip"](_raw(a), _raw(a_min), _raw(a_max), out=_raw(out) if out is not None else None)
        e = _eng()
        if e is not None and _is_float_arr(res) and _has_traced(a, a_min, a_max):
            ra = _raw(a)
            m_lo = cp.asnumpy(ra < _raw(a_min)) if a_min is not None else np.zeros(ra.shape, dtype=np.bool_)
            m_hi = cp.asnumpy(ra > _raw(a_max)) if a_max is not None else np.zeros(ra.shape, dtype=np.bool_)
            m_mid = (~m_lo) & (~m_hi)
            fa, fl, fh = _is_float_arr(a), _is_float_arr(a_min), _is_float_arr(a_max)
            if fa: e.pin(a)
            if fl: e.pin(a_min)
            if fh: e.pin(a_max)
            e.pin(res)
            sa = a.shape if fa else None
            sl = a_min.shape if fl else None
            sh = a_max.shape if fh else None
            def _bwd():
                cot = e.take_and_zero_grad(res)
                if cot is None:
                    return
                if fa: e.add_grad(a, _reduce_broadcast_grad(orig["where"](cp.asarray(m_mid), cot, 0.0), sa))
                if fl: e.add_grad(a_min, _reduce_broadcast_grad(orig["where"](cp.asarray(m_lo), cot, 0.0), sl))
                if fh: e.add_grad(a_max, _reduce_broadcast_grad(orig["where"](cp.asarray(m_hi), cot, 0.0), sh))
            e.record_custom_op("traced::clip", _bwd)
            return _wrap(res, e)
        return res

    def _w_sqrt(x, *args, **kwargs):
        out = orig["sqrt"](_raw(x), *args, **kwargs)
        e = _eng()
        if e is not None and _is_float_arr(out) and _has_traced(x):
            e.pin(x); e.pin(out)
            o64 = cp.asnumpy(_raw(out).astype(cp.float64, copy=False))
            def _bwd():
                cot = e.take_and_zero_grad(out)
                if cot is not None:
                    ov = cp.asarray(o64)
                    e.add_grad(x, orig["where"](ov > 0.0, cot * (0.5 / orig["where"](ov > 0.0, ov, 1.0)), 0.0))
            e.record_custom_op("traced::sqrt", _bwd)
            return _wrap(out, e)
        return out

    def _w_exp(x, *args, **kwargs):
        out = orig["exp"](_raw(x), *args, **kwargs)
        e = _eng()
        if e is not None and _is_float_arr(out) and _has_traced(x):
            e.pin(x); e.pin(out)
            o64 = cp.asnumpy(_raw(out).astype(cp.float64, copy=False))
            def _bwd():
                cot = e.take_and_zero_grad(out)
                if cot is not None:
                    e.add_grad(x, cot * cp.asarray(o64))
            e.record_custom_op("traced::exp", _bwd)
            return _wrap(out, e)
        return out

    def _w_log(x, *args, **kwargs):
        out = orig["log"](_raw(x), *args, **kwargs)
        e = _eng()
        if e is not None and _is_float_arr(out) and _has_traced(x):
            e.pin(x); e.pin(out)
            x64 = cp.asnumpy(_raw(x).astype(cp.float64, copy=False))
            def _bwd():
                cot = e.take_and_zero_grad(out)
                if cot is not None:
                    e.add_grad(x, cot / cp.asarray(x64))
            e.record_custom_op("traced::log", _bwd)
            return _wrap(out, e)
        return out

    def _w_power(x, y, *args, **kwargs):
        out = orig["power"](_raw(x), _raw(y), *args, **kwargs)
        e = _eng()
        if e is not None and _is_float_arr(out) and _has_traced(x, y):
            _rec_pow(e, x, y, out)
            return _wrap(out, e)
        return out

    def _w_abs(x, *args, **kwargs):
        out = orig["abs"](_raw(x), *args, **kwargs)
        e = _eng()
        if e is not None and _is_float_arr(out) and _has_traced(x):
            e.pin(x); e.pin(out)
            sgn = cp.asnumpy(orig["where"](_raw(x) >= 0, 1.0, -1.0))
            def _bwd():
                cot = e.take_and_zero_grad(out)
                if cot is not None:
                    e.add_grad(x, cot * cp.asarray(sgn))
            e.record_custom_op("traced::abs", _bwd)
            return _wrap(out, e)
        return out

    def _w_stack(arrays, axis=0, *args, **kwargs):
        arr_list = list(arrays)
        out = orig["stack"]([_raw(a) for a in arr_list], axis=axis, *args, **kwargs)
        e = _eng()
        if e is not None and _is_float_arr(out) and _has_traced(*arr_list):
            for a in arr_list:
                if _is_float_arr(a):
                    e.pin(a)
            e.pin(out)
            ax = axis if axis >= 0 else out.ndim + axis
            def _bwd():
                cot = e.take_and_zero_grad(out)
                if cot is None:
                    return
                for i, a in enumerate(arr_list):
                    if _is_float_arr(a):
                        sl = [slice(None)] * cot.ndim
                        sl[ax] = i
                        e.add_grad(a, cot[tuple(sl)])
            e.record_custom_op("traced::stack", _bwd)
            return _wrap(out, e)
        return out

    def _w_concatenate(arrays, axis=0, *args, **kwargs):
        arr_list = list(arrays)
        out = orig["concatenate"]([_raw(a) for a in arr_list], axis=axis, *args, **kwargs)
        e = _eng()
        if e is not None and _is_float_arr(out) and _has_traced(*arr_list):
            for a in arr_list:
                if _is_float_arr(a):
                    e.pin(a)
            e.pin(out)
            ax = axis if axis >= 0 else out.ndim + axis
            sizes = [a.shape[ax] for a in arr_list]
            def _bwd():
                cot = e.take_and_zero_grad(out)
                if cot is None:
                    return
                off = 0
                for a, sz in zip(arr_list, sizes):
                    if _is_float_arr(a):
                        sl = [slice(None)] * cot.ndim
                        sl[ax] = slice(off, off + sz)
                        e.add_grad(a, cot[tuple(sl)])
                    off += sz
            e.record_custom_op("traced::concatenate", _bwd)
            return _wrap(out, e)
        return out

    def _make_copy_like(nm: str):
        ofn = orig[nm]
        def _w(a, *args, **kwargs):
            e = _eng()
            if e is not None:
                e._in_hook = True
                try:
                    out = ofn(_raw(a), *args, **kwargs)
                finally:
                    e._in_hook = False
                if _is_float_arr(out) and _has_traced(a):
                    _rec_copy_cast(e, a, out, f"traced::{nm}")
                    return _wrap(out, e)
                return out
            return ofn(_raw(a), *args, **kwargs)
        return _w

    def _make_alloc(nm: str):
        ofn = orig[nm]
        def _w(*args, **kwargs):
            r_args = tuple(_raw(a) if isinstance(a, TracedArray) else a for a in args)
            out = ofn(*r_args, **kwargs)
            e = _eng()
            if e is not None and _is_float_arr(out):
                return _wrap(out, e)
            return out
        return _w

    def _w_sin(x, *args, **kwargs):
        out = orig["sin"](_raw(x), *args, **kwargs)
        e = _eng()
        if e is not None and _is_float_arr(out) and _has_traced(x):
            e.pin(x); e.pin(out)
            c64 = cp.asnumpy(orig["cos"](_raw(x).astype(cp.float64, copy=False)))
            def _bwd():
                cot = e.take_and_zero_grad(out)
                if cot is not None:
                    e.add_grad(x, cot * cp.asarray(c64))
            e.record_custom_op("traced::sin", _bwd)
            return _wrap(out, e)
        return out

    def _w_cos(x, *args, **kwargs):
        out = orig["cos"](_raw(x), *args, **kwargs)
        e = _eng()
        if e is not None and _is_float_arr(out) and _has_traced(x):
            e.pin(x); e.pin(out)
            s64 = cp.asnumpy(orig["sin"](_raw(x).astype(cp.float64, copy=False)))
            def _bwd():
                cot = e.take_and_zero_grad(out)
                if cot is not None:
                    e.add_grad(x, -cot * cp.asarray(s64))
            e.record_custom_op("traced::cos", _bwd)
            return _wrap(out, e)
        return out

    def _w_tanh(x, *args, **kwargs):
        out = orig["tanh"](_raw(x), *args, **kwargs)
        e = _eng()
        if e is not None and _is_float_arr(out) and _has_traced(x):
            e.pin(x); e.pin(out)
            o64 = cp.asnumpy(_raw(out).astype(cp.float64, copy=False))
            def _bwd():
                cot = e.take_and_zero_grad(out)
                if cot is not None:
                    ov = cp.asarray(o64)
                    e.add_grad(x, cot * (1.0 - ov * ov))
            e.record_custom_op("traced::tanh", _bwd)
            return _wrap(out, e)
        return out

    def _w_square(x, *args, **kwargs):
        out = orig["square"](_raw(x), *args, **kwargs)
        e = _eng()
        if e is not None and _is_float_arr(out) and _has_traced(x):
            e.pin(x); e.pin(out)
            x64 = cp.asnumpy(_raw(x).astype(cp.float64, copy=False))
            def _bwd():
                cot = e.take_and_zero_grad(out)
                if cot is not None:
                    e.add_grad(x, cot * (2.0 * cp.asarray(x64)))
            e.record_custom_op("traced::square", _bwd)
            return _wrap(out, e)
        return out

    cp.where = _w_where
    cp.maximum = _w_maximum
    cp.minimum = _w_minimum
    cp.clip = _w_clip
    cp.sqrt = _w_sqrt
    cp.exp = _w_exp
    cp.log = _w_log
    cp.power = _w_power
    cp.abs = _w_abs
    cp.fabs = _w_abs
    cp.stack = _w_stack
    cp.concatenate = _w_concatenate
    cp.ascontiguousarray = _make_copy_like("ascontiguousarray")
    cp.asfortranarray = _make_copy_like("asfortranarray")
    cp.asarray = _make_copy_like("asarray")
    for nm in ("empty", "empty_like", "zeros", "zeros_like", "ones", "ones_like", "full", "full_like"):
        setattr(cp, nm, _make_alloc(nm))
    cp.sin = _w_sin
    cp.cos = _w_cos
    cp.tanh = _w_tanh
    cp.square = _w_square
    try:
        yield
    finally:
        for nm, fn in orig.items():
            setattr(cp, nm, fn)
        _ACTIVE_TRACER["engine"] = prev_eng
        _ACTIVE_TRACER["enabled"] = prev_en


# ---------------------------------------------------------------------------
# Context-Managed Noah-MP Slab Helper Hooks & Kernel Loader Interception
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _hook_noahmp_slab_and_kernels(engine: NoahmpTapeBridge):
    """Temporarily hook ``noahmp_slab_libm`` and CUDA kernel launchers; restore unconditionally."""
    import gpuwm.core.ieee_module as _im
    import gpuwm.core.kernels as _gk
    import gpuwm.core.noahmp_slab_libm as libm

    def _eng() -> NoahmpTapeBridge | None:
        if engine.active and not engine._in_hook:
            return engine
        return None

    # ---- 1. Kernel loader hooks ----
    class _InterposedKernel:
        def __init__(self, fn, kname: str):
            self._fn = fn
            self.name = str(kname)

        def __getattr__(self, item):
            return getattr(self._fn, item)

        def __call__(self, *args, **kwargs):
            e = _eng()
            if e is None:
                if len(args) >= 3 and isinstance(args[2], (tuple, list)):
                    kargs = tuple(_raw(a) for a in args[2])
                    return self._fn(args[0], args[1], kargs, *args[3:], **kwargs)
                return self._fn(*args, **kwargs)
            return e.record_cuda_kernel(self._fn, self.name, args, kwargs)

    saved_kernel_hooks: list[tuple[Any, str, Any]] = []

    def _patch(obj, attr, val):
        saved_kernel_hooks.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, val)

    # Patch gpuwm.core.kernels.get_kernel (handles already-cached kernel modules too!)
    _orig_get_kernel = _gk.get_kernel

    def _hook_get_kernel(name, func, *args, **kwargs):
        fn = _orig_get_kernel(name, func, *args, **kwargs)
        if str(name).startswith("noahmp"):
            return _InterposedKernel(fn, str(func))
        return fn

    _patch(_gk, "get_kernel", _hook_get_kernel)
    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and mod_name.startswith("gpuwm.core.noahmp") and getattr(mod, "get_kernel", None) is _orig_get_kernel:
            _patch(mod, "get_kernel", _hook_get_kernel)

    # Patch _LoadedModule.get_function (handles compile_runtime_unit / vegeflux / thermal / libm)
    _orig_lm_gf = _im._LoadedModule.get_function
    _patch(_im._LoadedModule, "get_function", lambda self, name: _InterposedKernel(_orig_lm_gf(self, name), str(name)))

    # The engine keeps the Function handles it launches in module-level dicts (noahmp_slab_libm's
    # _KERNEL_CACHE holds the expf / powf / tanhf kernels, and so on). A handle cached before this
    # hook -- any engine step in the same process caches them -- skips the loader hooks above, so its
    # launch ran untraced and its derivative was dropped without a word: the skin temperature, which
    # is powf(..., 0.25) of the tile-averaged emission, had no derivative at all. While the trace
    # runs, every such cache is an empty dict, so each launch is taken through the hooked loaders
    # (recorded, or refused by name if it has no derivative); the engine's own caches come back after.
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith("gpuwm.core.noahmp"):
            continue
        for attr, val in list(vars(mod).items()):
            if isinstance(val, dict) and KERNEL_CACHE_NAME.match(attr):
                _patch(mod, attr, {})

    for cls_name in ("_DirectNvrtcModule", "_DriverModule"):
        mc = getattr(_gk, cls_name, None)
        if mc is not None:
            orig_gf = mc.get_function
            _patch(mc, "get_function", (lambda ofn: lambda self, name: _InterposedKernel(ofn(self, name), str(name)))(orig_gf))

    # ---- 2. Slab helper hooks (all 9 helpers in noahmp_slab_libm) ----
    _orig_gather = libm.gather_slab_fields
    _orig_scatter = libm.scatter_slab_fields
    _orig_copy = libm.copy_slab_slots
    _orig_split = libm.split_slab_slots
    _orig_add_prod = libm.slab_add_product
    _orig_root_frac = libm.root_fraction_slabs
    _orig_energy_avg = libm.energy_average_slabs
    _orig_write_arith = libm.write_slab_arithmetic
    _orig_take_rows = libm.take_slab_rows

    def _hook_take_rows(index, sources, n):
        e = _eng()
        raw_sources = {k: _raw(v) for k, v in sources.items()}
        if e is None:
            return _orig_take_rows(_raw(index), raw_sources, n)
        e._in_hook = True
        try:
            with _pause_tracer() as was_en:
                res = _orig_take_rows(_raw(index), raw_sources, n)
            if was_en:
                for k, v in list(res.items()):
                    if _is_float_arr(v):
                        res[k] = _wrap(v, e)
            return res
        finally:
            e._in_hook = False

    def _hook_gather(j, i, sources, grid_shape):
        e = _eng()
        raw_j, raw_i = _raw(j), _raw(i)
        raw_sources = {k: _raw(v) for k, v in sources.items()}
        if e is None:
            return _orig_gather(raw_j, raw_i, raw_sources, grid_shape)
        e._in_hook = True
        try:
            with _pause_tracer() as was_en:
                res = _orig_gather(raw_j, raw_i, raw_sources, grid_shape)
                jc = cp.ascontiguousarray(raw_j, dtype=cp.int64).copy()
                ic = cp.ascontiguousarray(raw_i, dtype=cp.int64).copy()
                pairs = []
                for name, src in raw_sources.items():
                    out_arr = _raw(res[name])
                    if _is_float_arr(src) and _is_float_arr(out_arr):
                        e.pin(src); e.pin(out_arr)
                        pairs.append((src, out_arr))
                if pairs and jc.size > 0:
                    def _bwd_gather():
                        for src, out_arr in pairs:
                            cot = e.take_and_zero_grad(out_arr)
                            if cot is None:
                                continue
                            gv = e.grad_view(src)
                            if gv is None:
                                continue
                            if src.ndim == 2:
                                _deterministic_index_add(gv, (jc, ic), cot)
                            else:
                                _deterministic_index_add(gv, (slice(None), jc, ic), cot.T)
                    e.record_custom_op("noahmp::gather_slab_fields", _bwd_gather)
            if was_en:
                for k, v in list(res.items()):
                    if _is_float_arr(v):
                        res[k] = _wrap(v, e)
            return res
        finally:
            e._in_hook = False

    def _hook_scatter(j, i, blocks, *, active=None):
        e = _eng()
        raw_j, raw_i = _raw(j), _raw(i)
        raw_act = _raw(active) if active is not None else None
        raw_blocks = [(_raw(t), _raw(v)) for t, v in blocks]
        if e is None:
            return _orig_scatter(raw_j, raw_i, raw_blocks, active=raw_act)
        e._in_hook = True
        try:
            with _pause_tracer():
                jc = cp.ascontiguousarray(raw_j, dtype=cp.int64).copy()
                ic = cp.ascontiguousarray(raw_i, dtype=cp.int64).copy()
                act_bool = cp.ascontiguousarray(raw_act, dtype=cp.bool_).copy() if raw_act is not None else None
                sids = []
                snap_ptrs = set()
                active_pairs = []
                for target, value in raw_blocks:
                    if _is_float_arr(target):
                        e.pin(target)
                        ptr = int(target.data.ptr)
                        if ptr not in snap_ptrs:
                            sids.append(e.snapshot_array(target))
                            snap_ptrs.add(ptr)
                        fv = _is_float_arr(value)
                        if fv:
                            e.pin(value)
                        active_pairs.append((target, value if fv else None))
                _orig_scatter(raw_j, raw_i, raw_blocks, active=raw_act)
                if active_pairs and jc.size > 0:
                    jc_act = jc[act_bool] if act_bool is not None else jc
                    ic_act = ic[act_bool] if act_bool is not None else ic
                    def _bwd_scatter():
                        for target, val in active_pairs:
                            gv = e.grad_view(target)
                            if gv is None:
                                continue
                            if target.ndim == 2:
                                cot_act = gv[jc_act, ic_act].copy()
                                gv[jc_act, ic_act] = 0.0
                                if val is not None:
                                    if act_bool is not None:
                                        full_c = cp.zeros(jc.shape, dtype=cp.float64)
                                        full_c[act_bool] = cot_act
                                        e.add_grad(val, _reduce_broadcast_grad(full_c, val.shape))
                                    else:
                                        e.add_grad(val, _reduce_broadcast_grad(cot_act, val.shape))
                            else:
                                cot_act = gv[:, jc_act, ic_act].copy()
                                gv[:, jc_act, ic_act] = 0.0
                                if val is not None:
                                    if act_bool is not None:
                                        full_c = cp.zeros((jc.size, target.shape[0]), dtype=cp.float64)
                                        full_c[act_bool, :] = cot_act.T
                                        e.add_grad(val, _reduce_broadcast_grad(full_c, val.shape))
                                    else:
                                        e.add_grad(val, _reduce_broadcast_grad(cot_act.T, val.shape))
                    e.record_custom_op(
                        "noahmp::scatter_slab_fields",
                        _bwd_scatter,
                        snapshot_ids=tuple(sids),
                        auto_restore=True,
                    )
        finally:
            e._in_hook = False

    def _hook_copy(out, blocks):
        e = _eng()
        raw_out = _raw(out)
        raw_blocks = [(start, _raw(val)) for start, val in blocks]
        if e is None:
            return _orig_copy(raw_out, raw_blocks)
        e._in_hook = True
        try:
            with _pause_tracer() as was_en:
                e.pin(raw_out)
                sids = (e.snapshot_array(raw_out),) if (_is_float_arr(raw_out) and raw_out.nbytes > 0) else ()
                specs = []
                n = raw_out.shape[0]
                for start, val in raw_blocks:
                    if _is_float_arr(val):
                        e.pin(val)
                        w = 1 if val.ndim <= 1 else val.shape[1]
                        specs.append((int(start), int(w), val, val.shape))
                    else:
                        w = 1 if (not isinstance(val, cp.ndarray) or val.ndim <= 1) else val.shape[1]
                        specs.append((int(start), int(w), None, None))
                res = _orig_copy(raw_out, raw_blocks)
                if _is_float_arr(raw_out) and n > 0 and specs:
                    def _bwd_copy():
                        gv = e.grad_view(raw_out)
                        if gv is None:
                            return
                        for start, w, val, vshape in specs:
                            if w == 1:
                                cot = gv[:, start].copy()
                                gv[:, start] = 0.0
                            else:
                                cot = gv[:, start : start + w].copy()
                                gv[:, start : start + w] = 0.0
                            if val is not None:
                                e.add_grad(val, _reduce_broadcast_grad(cot, vshape))
                    e.record_custom_op("noahmp::copy_slab_slots", _bwd_copy, snapshot_ids=sids, auto_restore=True)
            return _wrap(res, e) if (was_en and _is_float_arr(res)) else res
        finally:
            e._in_hook = False

    def _hook_split(matrix, specs):
        e = _eng()
        raw_mat = _raw(matrix)
        if e is None:
            return _orig_split(raw_mat, specs)
        e._in_hook = True
        try:
            with _pause_tracer() as was_en:
                res = _orig_split(raw_mat, specs)
                if _is_float_arr(raw_mat) and raw_mat.shape[0] > 0 and res:
                    e.pin(raw_mat)
                    items = []
                    for name, (start, width) in specs.items():
                        arr_o = _raw(res[name])
                        if _is_float_arr(arr_o):
                            e.pin(arr_o)
                            items.append((int(start), int(width), arr_o))
                    if items:
                        def _bwd_split():
                            gv = e.grad_view(raw_mat)
                            if gv is None:
                                return
                            for start, width, arr_o in items:
                                cot = e.take_and_zero_grad(arr_o)
                                if cot is None:
                                    continue
                                if width == 1:
                                    gv[:, start] += cot.reshape(-1)
                                else:
                                    gv[:, start : start + width] += cot
                        e.record_custom_op("noahmp::split_slab_slots", _bwd_split)
            if was_en:
                for k, v in list(res.items()):
                    if _is_float_arr(v):
                        res[k] = _wrap(v, e)
            return res
        finally:
            e._in_hook = False

    def _hook_add_prod(a, b, c):
        e = _eng()
        ra, rb, rc = _raw(a), _raw(b), _raw(c)
        if e is None:
            return _orig_add_prod(ra, rb, rc)
        e._in_hook = True
        try:
            with _pause_tracer() as was_en:
                out = _orig_add_prod(ra, rb, rc)
                fa, fb, fc = _is_float_arr(ra), _is_float_arr(rb), _is_float_arr(rc)
                if (fa or fb or fc) and _is_float_arr(out):
                    e.pin(out)
                    if fa: e.pin(ra)
                    if fb: e.pin(rb)
                    if fc: e.pin(rc)
                    b64 = cp.asnumpy(rb.astype(cp.float64, copy=False)) if fb else float(rb)
                    c64 = cp.asnumpy(rc.astype(cp.float64, copy=False)) if fc else float(rc)
                    sa = ra.shape if fa else None
                    sb = rb.shape if fb else None
                    sc = rc.shape if fc else None
                    def _bwd_ap():
                        cot = e.take_and_zero_grad(out)
                        if cot is None:
                            return
                        if fa: e.add_grad(ra, _reduce_broadcast_grad(cot, sa))
                        if fb:
                            cv = cp.asarray(c64) if isinstance(c64, np.ndarray) else c64
                            e.add_grad(rb, _reduce_broadcast_grad(cot * cv, sb))
                        if fc:
                            bv = cp.asarray(b64) if isinstance(b64, np.ndarray) else b64
                            e.add_grad(rc, _reduce_broadcast_grad(cot * bv, sc))
                    e.record_custom_op("noahmp::slab_add_product", _bwd_ap)
            return _wrap(out, e) if (was_en and _is_float_arr(out)) else out
        finally:
            e._in_hook = False

    def _hook_root_frac(s, nsnow, nsoil, mpe, *, opt_btr=1):
        e = _eng()
        raw_s = {k: _raw(v) for k, v in s.items()}
        if e is None:
            return _orig_root_frac(raw_s, nsnow, nsoil, mpe, opt_btr=opt_btr)
        e._in_hook = True
        try:
            with _pause_tracer() as was_en:
                total, fractions = _orig_root_frac(raw_s, nsnow, nsoil, mpe, opt_btr=opt_btr)
                n = int(total.size)
                if opt_btr == 1 and n > 0:
                    w_arr, wilt_arr, ref_arr = raw_s["sh2o"], raw_s["smcwlt"], raw_s["smcref"]
                    zs_arr, dz_arr, roots_arr = raw_s["zsoil"], raw_s["dzsnso"], raw_s["nroot"]
                    for a in (w_arr, wilt_arr, ref_arr, zs_arr, dz_arr, total, fractions):
                        if _is_float_arr(a):
                            e.pin(a)
                    w64 = cp.asnumpy(cp.ascontiguousarray(w_arr, dtype=cp.float64).reshape(n, nsoil))
                    wilt_c = cp.ascontiguousarray(wilt_arr, dtype=cp.float64).reshape(-1, 1)
                    if wilt_c.shape[0] == 1:
                        wilt64 = cp.asnumpy(cp.broadcast_to(wilt_c, (n, nsoil)))
                    elif wilt_c.size == n:
                        wilt64 = cp.asnumpy(cp.broadcast_to(wilt_c.reshape(n, 1), (n, nsoil)))
                    else:
                        wilt64 = cp.asnumpy(wilt_c.reshape(n, nsoil))
                    ref_c = cp.ascontiguousarray(ref_arr, dtype=cp.float64)
                    if ref_c.size == 1:
                        ref64 = cp.asnumpy(cp.broadcast_to(ref_c.reshape(1, 1), (n, nsoil)))
                    elif ref_c.size == n:
                        ref64 = cp.asnumpy(cp.broadcast_to(ref_c.reshape(n, 1), (n, nsoil)))
                    else:
                        ref64 = cp.asnumpy(ref_c.reshape(n, nsoil))
                    zs64 = cp.asnumpy(cp.ascontiguousarray(zs_arr, dtype=cp.float64).reshape(n, nsoil))
                    dz64 = cp.asnumpy(cp.ascontiguousarray(dz_arr, dtype=cp.float64).reshape(n, nsnow + nsoil)[:, nsnow : nsnow + nsoil])
                    rt_i = cp.asnumpy(cp.ascontiguousarray(roots_arr, dtype=cp.int32).reshape(n))
                    mpe64 = float(mpe)

                    def _bwd_rf():
                        c_tot = e.take_and_zero_grad(total)
                        c_frac = e.take_and_zero_grad(fractions)
                        if c_tot is None and c_frac is None:
                            return
                        if c_tot is None: c_tot = cp.zeros(n, dtype=cp.float64)
                        if c_frac is None: c_frac = cp.zeros((n, nsoil), dtype=cp.float64)
                        w_d, wilt_d, ref_d = cp.asarray(w64), cp.asarray(wilt64), cp.asarray(ref64)
                        zs_d, dz_d, rt_d = cp.asarray(zs64), cp.asarray(dz64), cp.asarray(rt_i)
                        idx = (rt_d - 1) % nsoil
                        depth = -zs_d[cp.arange(n), idx][:, None]
                        denom = ref_d - wilt_d
                        gx_raw = (w_d - wilt_d) / denom
                        gx = cp.clip(gx_raw, 0.0, 1.0)
                        val_raw = (dz_d / depth) * gx
                        val_mpe = cp.maximum(val_raw, mpe64)
                        layer_ids = cp.arange(1, nsoil + 1, dtype=cp.int32)[None, :]
                        in_root = rt_d[:, None] >= layer_ids
                        val = cp.where(in_root, val_mpe, 0.0)
                        s_raw = _det_sum_axis(val, 1)
                        s_cl = cp.maximum(s_raw, mpe64)

                        g_val = cp.where(in_root, c_frac / s_cl[:, None], c_frac)
                        g_scl = c_tot + _det_sum_axis(cp.where(in_root, -c_frac * val / (s_cl[:, None] ** 2), 0.0), 1)
                        g_sraw = cp.where(s_raw > mpe64, g_scl, 0.0)
                        g_val = g_val + g_sraw[:, None]
                        g_val_mpe = cp.where(in_root, g_val, 0.0)
                        g_val_raw = cp.where(val_raw > mpe64, g_val_mpe, 0.0)
                        g_gx = g_val_raw * (dz_d / depth)
                        g_gx_raw = cp.where((gx_raw > 0.0) & (gx_raw < 1.0), g_gx, 0.0)
                        if _is_float_arr(w_arr):
                            e.add_grad(w_arr, (g_gx_raw / denom).reshape(w_arr.shape))
                        if _is_float_arr(dz_arr):
                            g_dz_full = cp.zeros((n, nsnow + nsoil), dtype=cp.float64)
                            g_dz_full[:, nsnow : nsnow + nsoil] = g_val_raw * (gx / depth)
                            e.add_grad(dz_arr, g_dz_full.reshape(dz_arr.shape))
                    e.record_custom_op("noahmp::root_fraction_slabs", _bwd_rf)
            if was_en:
                return _wrap(total, e), _wrap(fractions, e)
            return total, fractions
        finally:
            e._in_hook = False

    def _hook_energy_avg(s, g, e_tbl, v, b, sb):
        eng = _eng()
        raw_s = {k: _raw(val) for k, val in s.items()}
        raw_g = {k: _raw(val) for k, val in g.items()}
        raw_e = {k: _raw(val) for k, val in e_tbl.items()}
        raw_v = {k: _raw(val) for k, val in v.items()}
        raw_b = {k: _raw(val) for k, val in b.items()}
        if eng is None:
            return _orig_energy_avg(raw_s, raw_g, raw_e, raw_v, raw_b, sb)
        eng._in_hook = True
        try:
            with _pause_tracer() as was_en:
                out = _orig_energy_avg(raw_s, raw_g, raw_e, raw_v, raw_b, sb)
                n = int(raw_s["fveg"].size)
                if n > 0:
                    spec = {
                        "s": ("fveg", "pahg", "pahb", "pahv", "sfcprs", "lwdn", "parsun",
                              "laisun", "parsha", "laisha", "acc_ssoil", "dt"),
                        "g": ("z0m", "z0mg"), "e": ("emv", "emg"),
                        "v": ("tauxv", "tauyv", "irg", "irc", "shg", "shc", "evg", "ghv",
                              "evc", "tr", "tgv", "t2mv", "tv", "cmv", "chv", "eah",
                              "q2v", "rssun", "rssha", "psnsun", "psnsha"),
                        "b": ("tauxb", "tauyb", "irb", "shb", "evb", "ghb", "tgb", "t2mb",
                              "cmb", "chb", "qsfc", "q2b"),
                    }
                    tbls = {"s": raw_s, "g": raw_g, "e": raw_e, "v": raw_v, "b": raw_b}
                    in_refs: dict[str, Any] = {}
                    in_vals_h: dict[str, np.ndarray] = {}
                    for pref, nms in spec.items():
                        for nm in nms:
                            arr = tbls[pref][nm]
                            key = f"{pref}_{nm}"
                            in_refs[key] = arr
                            if _is_float_arr(arr):
                                eng.pin(arr)
                                in_vals_h[key] = cp.asnumpy(arr.astype(cp.float64, copy=False).reshape(n))
                            else:
                                in_vals_h[key] = np.full(n, float(arr), dtype=np.float64)
                    out_refs = {nm: _raw(arr) for nm, arr in out.items()}
                    for arr in out_refs.values():
                        if _is_float_arr(arr):
                            eng.pin(arr)
                    tile_h = cp.asnumpy(cp.ascontiguousarray(raw_e["tile_veg"], dtype=cp.bool_).reshape(n))
                    sb64 = float(sb)
                    steps64 = float(raw_s["soil_update_steps"])

                    def _bwd_eavg():
                        c = {}
                        any_nz = False
                        for nm, arr in out_refs.items():
                            gv = eng.take_and_zero_grad(arr)
                            if gv is not None:
                                c[nm] = gv.reshape(n)
                                any_nz = True
                            else:
                                c[nm] = cp.zeros(n, dtype=cp.float64)
                        if not any_nz:
                            return
                        in_vals = {k: cp.asarray(hv) for k, hv in in_vals_h.items()}
                        t = cp.asarray(tile_h)
                        f = in_vals["s_fveg"]
                        one = 1.0 - f
                        gin = {k: cp.zeros(n, dtype=cp.float64) for k in in_refs}

                        o_fira = cp.where(t, f * in_vals["v_irg"] + one * in_vals["b_irb"] + in_vals["v_irc"], in_vals["b_irb"])
                        fire = in_vals["s_lwdn"] + o_fira
                        emv = in_vals["e_emv"]
                        emg = in_vals["e_emg"]
                        om = 1.0 - emv
                        emiss = f * (emg * om + emv + emv * om * (1.0 - emg)) + one * emg

                        gin["s_dt"] += c["dt_soil"] * steps64
                        g_accum = c["acc_ssoil"] + c["ssoil_avg"] / steps64
                        gin["s_acc_ssoil"] += g_accum
                        c_ssoil = c["ssoil"] + g_accum

                        gin["v_psnsun"] += c["psn"] * in_vals["s_laisun"]
                        gin["s_laisun"] += c["psn"] * in_vals["v_psnsun"] + c["apar"] * in_vals["s_parsun"]
                        gin["v_psnsha"] += c["psn"] * in_vals["s_laisha"]
                        gin["s_laisha"] += c["psn"] * in_vals["v_psnsha"] + c["apar"] * in_vals["s_parsha"]
                        gin["s_parsun"] += c["apar"] * in_vals["s_laisun"]
                        gin["s_parsha"] += c["apar"] * in_vals["s_laisha"]

                        c_tb = c["_trad_base"]
                        num_tb = fire - (1.0 - emiss) * in_vals["s_lwdn"]
                        den_tb = emiss * sb64
                        g_fire = c["_fire"] + c_tb / den_tb
                        g_emiss = c["emissi"] + c_tb * (in_vals["s_lwdn"] / den_tb - num_tb / (den_tb * emiss))
                        gin["s_lwdn"] += c_tb * (-(1.0 - emiss) / den_tb) + g_fire
                        c_fira = c["fira"] + g_fire

                        A_em = emg * om + emv + emv * om * (1.0 - emg)
                        gin["s_fveg"] += g_emiss * (A_em - emg)
                        dA_demv = -emg + 1.0 + (1.0 - 2.0 * emv) * (1.0 - emg)
                        dA_demg = om - emv * om
                        gin["e_emv"] += g_emiss * f * dA_demv
                        gin["e_emg"] += g_emiss * (f * dA_demg + one)

                        c_tg = c["tg"] + cp.where(t, 0.0, c["ts"])
                        gin["v_tv"] += cp.where(t, c["ts"] * f, 0.0)
                        gin["b_tgb"] += cp.where(t, c["ts"] * one, 0.0)
                        gin["s_fveg"] += cp.where(t, c["ts"] * (in_vals["v_tv"] - in_vals["b_tgb"]), 0.0)

                        for _, vk, bk, co in (
                            ("taux", "v_tauxv", "b_tauxb", c["taux"]),
                            ("tauy", "v_tauyv", "b_tauyb", c["tauy"]),
                            ("fgev", "v_evg", "b_evb", c["fgev"]),
                            ("ssoil", "v_ghv", "b_ghb", c_ssoil),
                            ("tg", "v_tgv", "b_tgb", c_tg),
                            ("t2m", "v_t2mv", "b_t2mb", c["t2m"]),
                            ("cm", "v_cmv", "b_cmb", c["cm"]),
                            ("ch", "v_chv", "b_chb", c["ch"]),
                            ("q2e", "v_q2v", "b_q2b", c["q2e"]),
                        ):
                            gin[vk] += cp.where(t, co * f, 0.0)
                            gin[bk] += cp.where(t, co * one, co)
                            gin["s_fveg"] += cp.where(t, co * (in_vals[vk] - in_vals[bk]), 0.0)

                        for vk, bk, ck, co in (
                            ("v_irg", "b_irb", "v_irc", c_fira),
                            ("v_shg", "b_shb", "v_shc", c["fsh"]),
                            ("s_pahg", "s_pahb", "s_pahv", c["pah"]),
                        ):
                            gin[vk] += cp.where(t, co * f, 0.0)
                            gin[bk] += cp.where(t, co * one, co)
                            gin[ck] += cp.where(t, co, 0.0)
                            gin["s_fveg"] += cp.where(t, co * (in_vals[vk] - in_vals[bk]), 0.0)

                        gin["v_evc"] += cp.where(t, c["fcev"], 0.0)
                        gin["v_tr"] += cp.where(t, c["fctr"], 0.0)
                        gin["v_rssun"] += cp.where(t, c["rssun"], 0.0)
                        gin["v_rssha"] += cp.where(t, c["rssha"], 0.0)

                        gin["g_z0m"] += cp.where(t, c["z0wrf"], 0.0)
                        gin["g_z0mg"] += cp.where(t, 0.0, c["z0wrf"])
                        gin["v_tgv"] += cp.where(t, c["tgv"], 0.0)
                        gin["b_tgb"] += cp.where(t, 0.0, c["tgv"])
                        gin["v_chv"] += cp.where(t, c["chv"], 0.0)
                        gin["b_chb"] += cp.where(t, 0.0, c["chv"])

                        eah = in_vals["v_eah"]
                        sprs = in_vals["s_sfcprs"]
                        qden = sprs - 0.378 * eah
                        qv_term = (0.622 * eah) / qden
                        c_q1 = c["q1"]
                        gin["b_qsfc"] += cp.where(t, c_q1 * one, c_q1)
                        gin["s_fveg"] += cp.where(t, c_q1 * (qv_term - in_vals["b_qsfc"]), 0.0)
                        g_qvt = cp.where(t, c_q1 * f, 0.0)
                        gin["v_eah"] += g_qvt * (0.622 * sprs / (qden * qden))
                        gin["s_sfcprs"] += g_qvt * (-0.622 * eah / (qden * qden))

                        for key, g_arr in gin.items():
                            ref = in_refs[key]
                            if _is_float_arr(ref):
                                eng.add_grad(ref, _reduce_broadcast_grad(g_arr, ref.shape))

                    eng.record_custom_op("noahmp::energy_average_slabs", _bwd_eavg)
            if was_en:
                for k, val in list(out.items()):
                    if _is_float_arr(val):
                        out[k] = _wrap(val, eng)
            return out
        finally:
            eng._in_hook = False

    def _hook_write_arith(fields, j, i, values, *, nsoil, dt, active=None):
        e = _eng()
        raw_j, raw_i = _raw(j), _raw(i)
        raw_act = _raw(active) if active is not None else None
        raw_fields = {k: _raw(v) for k, v in fields.items()}
        raw_vals = {k: _raw(v) for k, v in values.items()}
        if e is None:
            return _orig_write_arith(raw_fields, raw_j, raw_i, raw_vals, nsoil=nsoil, dt=dt, active=raw_act)
        e._in_hook = True
        try:
            with _pause_tracer():
                outputs = ("qfx", "lh", "smstav", "smstot", "sfcrunoff", "udrunoff",
                           "albedo", "canwat", "acsnow", "acsnom", "pondingxy",
                           "q2mvxy", "q2mbxy", "rs", "soilenergy", "snowenergy")
                inputs = ("ecan", "edir", "etran", "fcev", "fgev", "fctr", "runsrf",
                          "runsub", "albedo", "canliq", "canice", "fpice", "qmelt",
                          "ponding", "ponding1", "ponding2", "q2v", "q2b", "laisun",
                          "laisha", "rb", "rssun", "rssha", "stc", "zsnso", "hcpct")
                sids = []
                snap_ptrs = set()
                for nm in outputs:
                    arr = raw_fields[nm]
                    e.pin(arr)
                    ptr = int(arr.data.ptr)
                    if ptr not in snap_ptrs:
                        sids.append(e.snapshot_array(arr))
                        snap_ptrs.add(ptr)
                e.pin(raw_fields["rainbl"])
                for nm in inputs:
                    if _is_float_arr(raw_vals[nm]):
                        e.pin(raw_vals[nm])

                n = int(raw_j.size)
                jc = cp.ascontiguousarray(raw_j, dtype=cp.int64).copy()
                ic = cp.ascontiguousarray(raw_i, dtype=cp.int64).copy()
                act_b = cp.ascontiguousarray(raw_act, dtype=cp.bool_).copy() if raw_act is not None else cp.ones(n, dtype=cp.bool_)
                isnow_h = cp.asnumpy(cp.ascontiguousarray(raw_vals["isnow"], dtype=cp.int32))
                rainbl_h = cp.asnumpy(raw_fields["rainbl"][jc, ic].astype(cp.float64, copy=False))
                in_h = {nm: cp.asnumpy(cp.ascontiguousarray(raw_vals[nm], dtype=cp.float64)) for nm in inputs}
                dt64 = float(dt)

                ok = _orig_write_arith(raw_fields, raw_j, raw_i, raw_vals, nsoil=nsoil, dt=dt, active=raw_act)
                if ok and n > 0:
                    jc_a, ic_a = jc[act_b], ic[act_b]

                    def _bwd_wa():
                        in_v = {nm: cp.asarray(hv) for nm, hv in in_h.items()}
                        isnow_i = cp.asarray(isnow_h)
                        rainbl_v = cp.asarray(rainbl_h)

                        def take_ow(nm):
                            gv = e.grad_view(raw_fields[nm])
                            if gv is None:
                                return cp.zeros(n, dtype=cp.float64)
                            c = cp.zeros(n, dtype=cp.float64)
                            c[act_b] = gv[jc_a, ic_a].copy()
                            gv[jc_a, ic_a] = 0.0
                            return c

                        def peek_acc(nm):
                            gv = e.grad_view(raw_fields[nm])
                            if gv is None:
                                return cp.zeros(n, dtype=cp.float64)
                            c = cp.zeros(n, dtype=cp.float64)
                            c[act_b] = gv[jc_a, ic_a].copy()
                            return c

                        gin = {nm: cp.zeros_like(in_v[nm]) for nm in inputs}
                        c_qfx = take_ow("qfx")
                        gin["ecan"] += c_qfx; gin["edir"] += c_qfx; gin["etran"] += c_qfx
                        c_lh = take_ow("lh")
                        gin["fcev"] += c_lh; gin["fgev"] += c_lh; gin["fctr"] += c_lh
                        _ = take_ow("smstav"); _ = take_ow("smstot")
                        gv_alb = e.grad_view(raw_fields["albedo"])
                        if gv_alb is not None:
                            alb_mask = act_b & (in_v["albedo"] > -999.0)
                            if bool(cp.any(alb_mask).item()):
                                ja, ia = jc[alb_mask], ic[alb_mask]
                                gin["albedo"][alb_mask] += gv_alb[ja, ia].copy()
                                gv_alb[ja, ia] = 0.0
                        c_cw = take_ow("canwat")
                        gin["canliq"] += c_cw; gin["canice"] += c_cw
                        c_pond = take_ow("pondingxy")
                        gin["ponding"] += c_pond; gin["ponding1"] += c_pond; gin["ponding2"] += c_pond

                        gin["runsrf"] += peek_acc("sfcrunoff")
                        gin["runsub"] += peek_acc("udrunoff")
                        c_acs = peek_acc("acsnow")
                        gin["fpice"] += c_acs * rainbl_v
                        gv_rb = e.grad_view(raw_fields["rainbl"])
                        if gv_rb is not None:
                            gv_rb[jc_a, ic_a] += (c_acs * in_v["fpice"])[act_b]
                        c_acsm = peek_acc("acsnom")
                        gin["qmelt"] += c_acsm * dt64
                        gin["ponding"] += c_acsm; gin["ponding1"] += c_acsm; gin["ponding2"] += c_acsm

                        for onm, inm in (("q2mvxy", "q2v"), ("q2mbxy", "q2b")):
                            co = take_ow(onm)
                            denom = 1.0 - in_v[inm]
                            gin[inm] += co / (denom * denom)

                        c_rs = take_ow("rs")
                        sun = cp.maximum(0.0, in_v["laisun"])
                        shade = cp.maximum(0.0, in_v["laisha"])
                        rb = cp.maximum(0.0, in_v["rb"])
                        closed = (in_v["rssun"] <= 0.0) | (in_v["rssha"] <= 0.0) | (sun == 0.0) | (shade == 0.0)
                        d1, d2 = in_v["rssun"] + rb, in_v["rssha"] + rb
                        inv_rs = cp.where(closed, 1.0, sun / cp.where(closed, 1.0, d1) + shade / cp.where(closed, 1.0, d2))
                        g_inv = cp.where(closed, 0.0, -c_rs / (inv_rs * inv_rs))
                        gin["laisun"] += cp.where((~closed) & (in_v["laisun"] > 0.0), g_inv / cp.where(closed, 1.0, d1), 0.0)
                        gin["laisha"] += cp.where((~closed) & (in_v["laisha"] > 0.0), g_inv / cp.where(closed, 1.0, d2), 0.0)
                        g_d1 = cp.where(~closed, -g_inv * sun / cp.where(closed, 1.0, d1 * d1), 0.0)
                        g_d2 = cp.where(~closed, -g_inv * shade / cp.where(closed, 1.0, d2 * d2), 0.0)
                        gin["rssun"] += g_d1; gin["rssha"] += g_d2
                        gin["rb"] += cp.where(in_v["rb"] > 0.0, g_d1 + g_d2, 0.0)

                        c_soil = take_ow("soilenergy")
                        c_snow = take_ow("snowenergy")
                        nlay = nsoil + 3
                        zsnso = in_v["zsnso"].reshape(n, nlay)
                        hcpct = in_v["hcpct"].reshape(n, nlay)
                        stc = in_v["stc"].reshape(n, nlay)
                        g_zsnso = cp.zeros_like(zsnso)
                        g_hcpct = cp.zeros_like(hcpct)
                        g_stc = cp.zeros_like(stc)
                        for k_idx in range(-2, nsoil + 1):
                            slot = k_idx + 2
                            co = c_soil if k_idx >= 1 else c_snow
                            active_k = (k_idx >= isnow_i + 1)
                            z = zsnso[:, slot]
                            above = zsnso[:, slot - 1] if slot > 0 else cp.zeros(n, dtype=cp.float64)
                            is_top = (k_idx == isnow_i + 1)
                            thick = cp.where(is_top, -z, above - z)
                            dT = stc[:, slot] - 273.16
                            hc = hcpct[:, slot]
                            gt = cp.where(active_k, co * 0.001, 0.0)
                            g_thick = gt * hc * dT
                            g_hcpct[:, slot] += gt * thick * dT
                            g_stc[:, slot] += gt * thick * hc
                            g_zsnso[:, slot] += -g_thick
                            if slot > 0:
                                g_zsnso[:, slot - 1] += cp.where(is_top, 0.0, g_thick)
                        gin["zsnso"] += g_zsnso.reshape(gin["zsnso"].shape)
                        gin["hcpct"] += g_hcpct.reshape(gin["hcpct"].shape)
                        gin["stc"] += g_stc.reshape(gin["stc"].shape)

                        for nm in inputs:
                            if _is_float_arr(raw_vals[nm]):
                                e.add_grad(raw_vals[nm], gin[nm].reshape(raw_vals[nm].shape))

                    e.record_custom_op("noahmp::write_slab_arithmetic", _bwd_wa, snapshot_ids=tuple(sids), auto_restore=True)
                return ok
        finally:
            e._in_hook = False

    patches = {
        "gather_slab_fields": _hook_gather,
        "scatter_slab_fields": _hook_scatter,
        "copy_slab_slots": _hook_copy,
        "split_slab_slots": _hook_split,
        "slab_add_product": _hook_add_prod,
        "root_fraction_slabs": _hook_root_frac,
        "energy_average_slabs": _hook_energy_avg,
        "write_slab_arithmetic": _hook_write_arith,
        "take_slab_rows": _hook_take_rows,
    }
    for nm, fn in patches.items():
        _patch(libm, nm, fn)
    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and mod_name.startswith("gpuwm.core.noahmp"):
            for nm, fn in patches.items():
                if hasattr(mod, nm):
                    _patch(mod, nm, fn)

    try:
        yield
    finally:
        for obj, attr, orig_val in reversed(saved_kernel_hooks):
            setattr(obj, attr, orig_val)


def run_noahmp_lsm_step_ad(
    tape: RecordingTape,
    *,
    field_vars: dict[str, Var],
    static_fields: dict[str, cp.ndarray],
    atmo_vars: dict[str, Var],
    precip_vars: dict[str, Var],
    params,
    geometry,
    coszen: cp.ndarray,
    dt: float,
    dx: float,
    dzs,
    itimestep: int,
    elapsed_seconds: float,
    output_keys: tuple[str, ...],
) -> tuple[dict[str, Var], dict[str, int]]:
    """Run unmodified ``gpuwm.core.noahmp_runtime.noahmp_lsm_step`` and record its exact AD on ``tape``.

    Returns ``(out_field_vars, kernel_counts)``.
    """
    from gpuwm.core import noahmp_runtime as nmp

    bridge = NoahmpTapeBridge()
    bridge.active = True

    # Build fresh float32 copies of active field & atmosphere arrays so in-place mutations
    # inside noahmp_lsm_step are completely isolated from upstream Vars.
    field_bufs: dict[str, cp.ndarray] = {}
    fields_arg: dict[str, Any] = {}
    for k, v in static_fields.items():
        fields_arg[k] = v.copy() if isinstance(v, cp.ndarray) else v
    for k, v in field_vars.items():
        buf = cp.ascontiguousarray(v.val, dtype=cp.float32).copy()
        bridge.pin(buf)
        field_bufs[k] = buf
        fields_arg[k] = buf.view(TracedArray)

    atmo_bufs: dict[str, cp.ndarray] = {}
    atmo_arg: dict[str, Any] = {}
    for k, v in atmo_vars.items():
        buf = cp.ascontiguousarray(v.val, dtype=cp.float32).copy()
        bridge.pin(buf)
        atmo_bufs[k] = buf
        atmo_arg[k] = buf.view(TracedArray)

    precip_bufs: dict[str, cp.ndarray] = {}
    precip_arg_map: dict[str, Any] = {}
    for k, v in precip_vars.items():
        buf = cp.ascontiguousarray(v.val, dtype=cp.float32).copy()
        bridge.pin(buf)
        precip_bufs[k] = buf
        precip_arg_map[k] = buf.view(TracedArray)

    precip = nmp.SurfacePrecipitationForcing(
        rain_convective=precip_arg_map["raincv"],
        rain_nonconvective=precip_arg_map["rainncv"],
        rain_shallow_convective=precip_arg_map["rainshv"],
        snow_nonconvective=precip_arg_map["snowncv"],
        graupel_nonconvective=precip_arg_map["graupelncv"],
        hail_nonconvective=precip_arg_map["hailncv"],
    )

    try:
        with _hook_noahmp_slab_and_kernels(bridge), _trace_cupy_glue(bridge):
            nmp.noahmp_lsm_step(
                fields_arg,
                atmo_arg,
                params=params,
                geometry=geometry,
                precipitation=precip,
                coszen=coszen,
                dt=float(dt),
                dx=float(dx),
                dzs=dzs,
                itimestep=int(itimestep),
                elapsed_seconds=float(elapsed_seconds),
                dveg=4,
                opt_run=3,
                opt_crop=0,
                opt_irr=0,
                opt_tdrn=0,
                opt_soil=1,
            )
    finally:
        bridge.active = False

    if bridge.unhandled_kernels:
        raise RuntimeError(f"Unhandled Noah-MP CUDA kernels during AD trace: {sorted(set(bridge.unhandled_kernels))}")

    for k, v in static_fields.items():
        if isinstance(v, cp.ndarray) and k in fields_arg:
            v[...] = _raw(fields_arg[k])

    out_vars: dict[str, Var] = {}
    out_raws: dict[str, cp.ndarray] = {}
    for k in output_keys:
        raw_arr = _raw(fields_arg[k])
        bridge.pin(raw_arr)
        out_raws[k] = raw_arr
        out_vars[k] = tape.var(raw_arr.copy(), requires_grad=True, name=f"noahmp_{k}")

    captured_out_items = tuple(out_vars.items())

    def _bwd_noahmp():
        try:
            any_nz = False
            for k, ov in captured_out_items:
                if ov.grad is not None and bool(cp.any(ov.grad != 0).item()):
                    bridge.add_grad(out_raws[k], ov.grad)
                    any_nz = True
            if not any_nz:
                return
            bridge.reverse_all()
            for k, v in field_vars.items():
                gv = bridge.take_and_zero_grad(field_bufs[k])
                if gv is not None:
                    v.acc_grad(gv.astype(v._grad_dtype(), copy=False))
            for k, v in atmo_vars.items():
                gv = bridge.take_and_zero_grad(atmo_bufs[k])
                if gv is not None:
                    v.acc_grad(gv.astype(v._grad_dtype(), copy=False))
            for k, v in precip_vars.items():
                gv = bridge.take_and_zero_grad(precip_bufs[k])
                if gv is not None:
                    v.acc_grad(gv.astype(v._grad_dtype(), copy=False))
        finally:
            bridge.close()
            _nmp_ad.clear_tape_cache()

    tape.record("noahmp_lsm_step", _bwd_noahmp, out_vars=tuple(ov for _, ov in captured_out_items))
    return dict(out_vars), dict(bridge.kernel_counts)
