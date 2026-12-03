# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Reverse-mode recording over CuPy arrays.

Each forward operation runs the ordinary CuPy operation (so the forward value is exactly what the
engine computes) and appends its reverse rule to an operation tape.  ``backward`` runs the rules
last-in, first-out.  The derivative CUDA kernels of each scheme (``arwen_global.ad.ops``) record
themselves on the same tape.

Pure Python: no compiled library is loaded.
"""
from __future__ import annotations

import os
from typing import Callable, Sequence

import cupy as cp
import numpy as np

#: A diagnostic, off by default: with GPUWM_GLOBAL_AD_CHECK_FINITE=1 every gradient a reverse rule hands
#: on is checked, and the first that is not finite is named (:data:`FIRST_NONFINITE`: the operation
#: that was reversing and the variable it wrote).  It reads every gradient back, so it is slow.
CHECK_FINITE_ENV = "GPUWM_GLOBAL_AD_CHECK_FINITE"
CHECK_FINITE = os.environ.get(CHECK_FINITE_ENV, "").strip() not in ("", "0")
FIRST_NONFINITE: dict | None = None
_REVERSING: list = [None]


class TapeError(RuntimeError):
    """The operation tape was used out of order (a snapshot id it does not hold, a closed tape)."""


class TapeStats:
    """What the tape held: operations recorded, snapshots, bytes."""

    __slots__ = ("n_buffers", "n_ops", "n_snapshots_vram", "n_snapshots_host", "current_vram_bytes",
                 "peak_vram_bytes", "current_host_bytes", "peak_host_bytes", "f_rec_ms", "b_ms")

    def __init__(self):
        for name in self.__slots__:
            setattr(self, name, 0)

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name in self.__slots__}


class OperationTape:
    """A last-in, first-out list of reverse rules, with optional snapshots of arrays an operation overwrites.

    ``record_op(name, fn, snapshot_ids, auto_restore)`` appends ``fn``; ``reverse_all`` pops each
    operation, copies back the arrays it snapshotted (when ``auto_restore``), then runs ``fn``.
    """

    def __init__(self, max_vram_bytes: int | None = None) -> None:
        self.max_vram_bytes = max_vram_bytes
        self._ops: list[tuple[str, Callable[[], None], tuple[int, ...], bool]] = []
        self._snaps: dict[int, tuple[cp.ndarray, cp.ndarray]] = {}
        self._next_sid = 0
        self._closed = False
        self._stats = TapeStats()

    def register_buffer(self, dev_ptr: int, nbytes: int, elem_size: int, name: str = "") -> None:
        self._stats.n_buffers += 1

    def snapshot_before_write(self, array: cp.ndarray) -> int:
        if self._closed:
            raise TapeError("the tape is closed")
        sid = self._next_sid
        self._next_sid += 1
        self._snaps[sid] = (array, array.copy())
        st = self._stats
        st.n_snapshots_vram += 1
        st.current_vram_bytes += int(array.nbytes)
        st.peak_vram_bytes = max(st.peak_vram_bytes, st.current_vram_bytes)
        return sid

    def record_op(self, op_name: str, fn: Callable[[], None], snapshot_ids: Sequence[int] = (),
                  auto_restore: bool = True) -> None:
        if self._closed:
            raise TapeError("the tape is closed")
        for sid in snapshot_ids:
            if sid not in self._snaps:
                raise TapeError(f"operation {op_name!r} names snapshot {sid}, which the tape does not hold")
        self._ops.append((op_name, fn, tuple(snapshot_ids), bool(auto_restore)))
        self._stats.n_ops += 1

    def reverse_all(self) -> None:
        while self._ops:
            _name, fn, sids, auto_restore = self._ops.pop()
            if auto_restore:
                for sid in sids:
                    target, saved = self._snaps.pop(sid)
                    target[...] = saved
                    self._stats.current_vram_bytes -= int(saved.nbytes)
            _REVERSING[0] = _name
            fn()
        _REVERSING[0] = None

    def stats(self) -> TapeStats:
        return self._stats

    def reset(self) -> None:
        self._ops.clear()
        self._snaps.clear()
        self._stats = TapeStats()

    def close(self) -> None:
        self.reset()
        self._closed = True


def _unbroadcast(grad: cp.ndarray, target_shape: tuple[int, ...], target_dtype) -> cp.ndarray:
    """Sum out broadcast axes so grad matches target_shape and target_dtype."""
    g = grad
    if g.ndim > len(target_shape):
        axes = tuple(range(g.ndim - len(target_shape)))
        g = cp.sum(g, axis=axes)
    if target_shape:
        sum_axes = tuple(i for i, (gs, ts) in enumerate(zip(g.shape, target_shape)) if ts == 1 and gs != 1)
        if sum_axes:
            g = cp.sum(g, axis=sum_axes, keepdims=True)
    if g.shape != target_shape:
        g = g.reshape(target_shape)
    if g.dtype != target_dtype:
        if cp.iscomplexobj(g) and not cp.iscomplexobj(cp.empty(0, dtype=target_dtype)):
            g = g.real
        g = g.astype(target_dtype, copy=False)
    return g


class RecordingTape:
    """The recording tape: variables, their gradients, and the operation tape that reverses them.

    ``grad_fp64`` accumulates gradients of float32 values in float64 (a diagnostic).

    ``forward_only``: the values are computed exactly as on a recording tape, but no reverse rule,
    snapshot or kernel capture is kept, and :meth:`backward` is refused.  The checkpointed window
    advances its checkpoints on such a tape: those segments are never reversed from it (each is
    recorded again, on a recording tape, when its turn in the reverse sweep comes).
    """

    def __init__(self, max_vram_bytes: int = 8 * 1024**3, grad_fp64: bool = False,
                 forward_only: bool = False) -> None:
        self.op_tape = OperationTape(max_vram_bytes=max_vram_bytes)
        self._vars: list[Var] = []
        self._op_count = 0
        self.grad_fp64 = bool(grad_fp64)
        self.forward_only = bool(forward_only)

    def var(self, data, *, requires_grad: bool = True, name: str = "") -> Var:
        arr = data if isinstance(data, cp.ndarray) else cp.asarray(data)
        v = Var(arr, tape=self if requires_grad else None, requires_grad=requires_grad, name=name)
        if requires_grad:
            self._vars.append(v)
            if arr.nbytes > 0:
                self.op_tape.register_buffer(
                    int(arr.data.ptr), int(arr.nbytes), int(arr.dtype.itemsize), name or f"v{len(self._vars)}"
                )
        return v

    def record(
        self,
        op_name: str,
        bwd_fn: Callable[[], None],
        snapshot_arrays: Sequence[cp.ndarray] = (),
        auto_restore: bool = True,
        out_vars: Sequence[Var] = (),
    ) -> None:
        if self.forward_only:
            self._op_count += 1
            return
        sids = []
        for a in snapshot_arrays:
            if isinstance(a, cp.ndarray) and a.nbytes > 0:
                sids.append(self.op_tape.snapshot_before_write(a))
        self._op_count += 1
        box = [bwd_fn]
        ovs = tuple(out_vars)
        def _run_and_release():
            fn = box[0]
            if fn is not None:
                fn()
                box[0] = None
            for ov in ovs:
                ov.grad = None
                ov._val = None
        self.op_tape.record_op(op_name, _run_and_release, snapshot_ids=sids, auto_restore=auto_restore)

    def offload_inactive_vals(self, keep_vars: Sequence[Var] = (), min_bytes: int = 65536) -> None:
        keep_ids = {id(v) for v in keep_vars if isinstance(v, Var)}
        for v in self._vars:
            if id(v) not in keep_ids:
                v.offload_val(min_bytes=min_bytes)

    def backward(self, outputs: Sequence[Var], out_grads: Sequence[cp.ndarray]) -> None:
        if self.forward_only:
            raise TapeError("this tape was recorded forward only: it holds no reverse rules")
        for v in self._vars:
            v.grad = None
        for v, g in zip(outputs, out_grads):
            if v.requires_grad:
                v.acc_grad(g)
        self.op_tape.reverse_all()

    def stats(self):
        return self.op_tape.stats()

    def reset(self) -> None:
        self.op_tape.reset()
        self._vars.clear()
        self._op_count = 0

    def close(self) -> None:
        self.op_tape.close()
        self._vars.clear()
        self._op_count = 0


def _note_nonfinite(g: cp.ndarray, name: str) -> None:
    global FIRST_NONFINITE
    if FIRST_NONFINITE is None:
        bad = int(cp.count_nonzero(~cp.isfinite(g)))
        if bad:
            FIRST_NONFINITE = {"operation": _REVERSING[0], "variable": name, "words": bad,
                               "shape": list(g.shape)}


def _unwrap(x):
    return x.val if isinstance(x, Var) else x


def _find_tape(*xs) -> RecordingTape | None:
    for x in xs:
        if isinstance(x, Var) and x.requires_grad and x.tape is not None:
            return x.tape
    return None


class Var:
    """CuPy array node on a RustAutogradTape with transparent host-RAM val offload."""

    __slots__ = ("_val", "_val_host", "_shape", "_dtype", "_ndim", "_size", "tape", "requires_grad", "grad", "name")
    __array_ufunc__ = None

    def __init__(self, val: cp.ndarray, tape: RecordingTape | None = None, requires_grad: bool = False, name: str = ""):
        self._val: cp.ndarray | None = val
        self._val_host: np.ndarray | None = None
        self._shape = val.shape
        self._dtype = val.dtype
        self._ndim = val.ndim
        self._size = val.size
        self.tape = tape
        self.requires_grad = requires_grad and (tape is not None)
        self.grad: cp.ndarray | None = None
        self.name = name

    @property
    def val(self) -> cp.ndarray:
        if self._val is not None:
            return self._val
        if self._val_host is not None:
            return cp.asarray(self._val_host)
        raise RuntimeError(f"Var {self.name!r} value was already released")

    @val.setter
    def val(self, arr: cp.ndarray) -> None:
        self._val = arr
        self._val_host = None
        if arr is not None:
            self._shape = arr.shape
            self._dtype = arr.dtype
            self._ndim = arr.ndim
            self._size = arr.size

    def offload_val(self, min_bytes: int = 65536) -> None:
        if self._val is not None and self._val.nbytes >= min_bytes:
            self._val_host = cp.asnumpy(self._val)
            self._val = None

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    @property
    def ndim(self):
        return self._ndim

    @property
    def size(self):
        return self._size

    def _grad_dtype(self):
        if self.tape is not None and getattr(self.tape, 'grad_fp64', False):
            if np.issubdtype(self._dtype, np.complexfloating):
                return np.dtype(np.complex128)
            if np.issubdtype(self._dtype, np.floating):
                return np.dtype(np.float64)
        return self._dtype

    def acc_grad(self, g: cp.ndarray) -> None:
        if not self.requires_grad or g is None:
            return
        gdt = self._grad_dtype()
        g_fit = _unbroadcast(g, self._shape, gdt)
        if CHECK_FINITE:
            _note_nonfinite(g_fit, self.name)
        if self.grad is None:
            self.grad = g_fit.copy()
        else:
            self.grad = self.grad + g_fit

    def zero_grad(self) -> cp.ndarray:
        return cp.zeros(self._shape, dtype=self._grad_dtype()) if self.grad is None else self.grad

    def detach(self) -> cp.ndarray:
        return self.val

    def copy(self) -> Var:
        if not self.requires_grad:
            return Var(self.val.copy())
        out = self.tape.var(self.val.copy(), requires_grad=True)
        def _bwd():
            if out.grad is not None:
                self.acc_grad(out.grad)
        self.tape.record("copy", _bwd, out_vars=(out,))
        return out

    def astype(self, dtype, copy: bool = True) -> Var:
        res = self.val.astype(dtype, copy=copy)
        if not self.requires_grad:
            return Var(res)
        out = self.tape.var(res, requires_grad=True)
        def _bwd():
            if out.grad is not None:
                self.acc_grad(out.grad.astype(self._dtype, copy=False))
        self.tape.record("astype", _bwd, out_vars=(out,))
        return out

    def reshape(self, *shape) -> Var:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        res = self.val.reshape(shape)
        if not self.requires_grad:
            return Var(res)
        orig_shape = self.val.shape
        out = self.tape.var(res, requires_grad=True)
        def _bwd():
            if out.grad is not None:
                self.acc_grad(out.grad.reshape(orig_shape))
        self.tape.record("reshape", _bwd, out_vars=(out,))
        return out

    def transpose(self, *axes) -> Var:
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        res = self.val.transpose(*axes) if axes else self.val.transpose()
        if not self.requires_grad:
            return Var(res)
        out = self.tape.var(res, requires_grad=True)
        if axes:
            inv = np.argsort(axes).tolist()
            def _bwd():
                if out.grad is not None:
                    self.acc_grad(out.grad.transpose(*inv))
        else:
            def _bwd():
                if out.grad is not None:
                    self.acc_grad(out.grad.transpose())
        self.tape.record("transpose", _bwd, out_vars=(out,))
        return out

    @property
    def T(self) -> Var:
        return self.transpose()

    def __getitem__(self, idx) -> Var:
        res = self.val[idx]
        if not isinstance(res, cp.ndarray):
            res = cp.asarray(res)
        if not self.requires_grad:
            return Var(res)
        out = self.tape.var(res, requires_grad=True)
        def _bwd():
            if out.grad is not None:
                g_full = cp.zeros(self._shape, dtype=self._grad_dtype())
                cp.add.at(g_full, idx, out.grad) if _is_fancy_index(idx) else _slice_add(g_full, idx, out.grad)
                self.acc_grad(g_full)
        self.tape.record("getitem", _bwd, out_vars=(out,))
        return out

    def __neg__(self) -> Var:
        res = -self.val
        if not self.requires_grad:
            return Var(res)
        out = self.tape.var(res, requires_grad=True)
        def _bwd():
            if out.grad is not None:
                self.acc_grad(-out.grad)
        self.tape.record("neg", _bwd, out_vars=(out,))
        return out

    def __add__(self, other) -> Var:
        return v_add(self, other)

    def __radd__(self, other) -> Var:
        return v_add(other, self)

    def __sub__(self, other) -> Var:
        return v_sub(self, other)

    def __rsub__(self, other) -> Var:
        return v_sub(other, self)

    def __mul__(self, other) -> Var:
        return v_mul(self, other)

    def __rmul__(self, other) -> Var:
        return v_mul(other, self)

    def __truediv__(self, other) -> Var:
        return v_div(self, other)

    def __rtruediv__(self, other) -> Var:
        return v_div(other, self)

    def __pow__(self, other) -> Var:
        return v_pow(self, other)

    def __rpow__(self, other) -> Var:
        return v_pow(other, self)

    def sum(self, axis=None, keepdims: bool = False) -> Var:
        return v_sum(self, axis=axis, keepdims=keepdims)

    def mean(self, axis=None, keepdims: bool = False) -> Var:
        return v_mean(self, axis=axis, keepdims=keepdims)


def _is_fancy_index(idx) -> bool:
    if isinstance(idx, (cp.ndarray, np.ndarray, list)):
        return True
    if isinstance(idx, tuple):
        return any(isinstance(i, (cp.ndarray, np.ndarray, list)) for i in idx)
    return False


def _slice_add(dst: cp.ndarray, idx, val: cp.ndarray) -> None:
    dst[idx] += val


def v_add(a, b) -> Var:
    av, bv = _unwrap(a), _unwrap(b)
    res = av + bv
    tape = _find_tape(a, b)
    if tape is None:
        return Var(cp.asarray(res))
    out = tape.var(cp.asarray(res), requires_grad=True)
    def _bwd():
        if out.grad is None:
            return
        if isinstance(a, Var) and a.requires_grad:
            a.acc_grad(out.grad)
        if isinstance(b, Var) and b.requires_grad:
            b.acc_grad(out.grad)
    tape.record("add", _bwd, out_vars=(out,))
    return out


def v_sub(a, b) -> Var:
    av, bv = _unwrap(a), _unwrap(b)
    res = av - bv
    tape = _find_tape(a, b)
    if tape is None:
        return Var(cp.asarray(res))
    out = tape.var(cp.asarray(res), requires_grad=True)
    def _bwd():
        if out.grad is None:
            return
        if isinstance(a, Var) and a.requires_grad:
            a.acc_grad(out.grad)
        if isinstance(b, Var) and b.requires_grad:
            b.acc_grad(-out.grad)
    tape.record("sub", _bwd, out_vars=(out,))
    return out


def v_mul(a, b) -> Var:
    av, bv = _unwrap(a), _unwrap(b)
    res = av * bv
    tape = _find_tape(a, b)
    if tape is None:
        return Var(cp.asarray(res))
    out = tape.var(cp.asarray(res), requires_grad=True)
    def _bwd():
        if out.grad is None:
            return
        if isinstance(a, Var) and a.requires_grad:
            gb = cp.conj(bv) if cp.iscomplexobj(bv) else bv
            a.acc_grad(out.grad * gb)
        if isinstance(b, Var) and b.requires_grad:
            ga = cp.conj(av) if cp.iscomplexobj(av) else av
            b.acc_grad(out.grad * ga)
    tape.record("mul", _bwd, out_vars=(out,))
    return out


def v_div(a, b) -> Var:
    av, bv = _unwrap(a), _unwrap(b)
    res = av / bv
    tape = _find_tape(a, b)
    if tape is None:
        return Var(cp.asarray(res))
    out = tape.var(cp.asarray(res), requires_grad=True)
    def _bwd():
        if out.grad is None:
            return
        if isinstance(a, Var) and a.requires_grad:
            a.acc_grad(out.grad / bv)
        if isinstance(b, Var) and b.requires_grad:
            b.acc_grad(-out.grad * res / bv)
    tape.record("div", _bwd, out_vars=(out,))
    return out


def v_pow(a, b) -> Var:
    av, bv = _unwrap(a), _unwrap(b)
    res = av ** bv
    tape = _find_tape(a, b)
    if tape is None:
        return Var(cp.asarray(res))
    out = tape.var(cp.asarray(res), requires_grad=True)
    def _bwd():
        if out.grad is None:
            return
        if isinstance(a, Var) and a.requires_grad:
            if isinstance(bv, (int, float, np.floating, np.integer)):
                da = bv * (av ** (bv - 1)) if bv != 0 else cp.zeros_like(av)
            else:
                da = cp.where((bv != 0) & (av != 0), bv * (av ** (bv - 1)), 0)
            a.acc_grad(out.grad * da)
        if isinstance(b, Var) and b.requires_grad:
            db = cp.where(av > 0, res * cp.log(cp.maximum(av, 1e-30)), 0)
            b.acc_grad(out.grad * db)
    tape.record("pow", _bwd, out_vars=(out,))
    return out


def v_exp(a) -> Var:
    av = _unwrap(a)
    res = cp.exp(av)
    tape = _find_tape(a)
    if tape is None:
        return Var(res)
    out = tape.var(res, requires_grad=True)
    def _bwd():
        if out.grad is not None:
            a.acc_grad(out.grad * res)
    tape.record("exp", _bwd, out_vars=(out,))
    return out


def v_log(a) -> Var:
    av = _unwrap(a)
    res = cp.log(av)
    tape = _find_tape(a)
    if tape is None:
        return Var(res)
    out = tape.var(res, requires_grad=True)
    def _bwd():
        if out.grad is not None:
            a.acc_grad(out.grad / av)
    tape.record("log", _bwd, out_vars=(out,))
    return out


def v_sqrt(a) -> Var:
    av = _unwrap(a)
    res = cp.sqrt(av)
    tape = _find_tape(a)
    if tape is None:
        return Var(res)
    out = tape.var(res, requires_grad=True)
    def _bwd():
        if out.grad is not None:
            a.acc_grad(out.grad * cp.where(av > 0, 0.5 / cp.maximum(res, 1e-30), 0))
    tape.record("sqrt", _bwd, out_vars=(out,))
    return out


def v_sin(a) -> Var:
    av = _unwrap(a)
    res = cp.sin(av)
    tape = _find_tape(a)
    if tape is None:
        return Var(res)
    out = tape.var(res, requires_grad=True)
    def _bwd():
        if out.grad is not None:
            a.acc_grad(out.grad * cp.cos(av))
    tape.record("sin", _bwd, out_vars=(out,))
    return out


def v_cos(a) -> Var:
    av = _unwrap(a)
    res = cp.cos(av)
    tape = _find_tape(a)
    if tape is None:
        return Var(res)
    out = tape.var(res, requires_grad=True)
    def _bwd():
        if out.grad is not None:
            a.acc_grad(-out.grad * cp.sin(av))
    tape.record("cos", _bwd, out_vars=(out,))
    return out


def v_maximum(a, b) -> Var:
    av, bv = _unwrap(a), _unwrap(b)
    res = cp.maximum(av, bv)
    tape = _find_tape(a, b)
    if tape is None:
        return Var(cp.asarray(res))
    out = tape.var(cp.asarray(res), requires_grad=True)
    mask = (av > bv) if not isinstance(b, Var) else (av >= bv)
    def _bwd():
        if out.grad is None:
            return
        if isinstance(a, Var) and a.requires_grad:
            a.acc_grad(cp.where(mask, out.grad, 0))
        if isinstance(b, Var) and b.requires_grad:
            b.acc_grad(cp.where(mask, 0, out.grad))
    tape.record("maximum", _bwd, out_vars=(out,))
    return out


def v_minimum(a, b) -> Var:
    av, bv = _unwrap(a), _unwrap(b)
    res = cp.minimum(av, bv)
    tape = _find_tape(a, b)
    if tape is None:
        return Var(cp.asarray(res))
    out = tape.var(cp.asarray(res), requires_grad=True)
    mask = (av < bv) if not isinstance(b, Var) else (av <= bv)
    def _bwd():
        if out.grad is None:
            return
        if isinstance(a, Var) and a.requires_grad:
            a.acc_grad(cp.where(mask, out.grad, 0))
        if isinstance(b, Var) and b.requires_grad:
            b.acc_grad(cp.where(mask, 0, out.grad))
    tape.record("minimum", _bwd, out_vars=(out,))
    return out


def v_where(cond, a, b) -> Var:
    cv = _unwrap(cond)
    av, bv = _unwrap(a), _unwrap(b)
    res = cp.where(cv, av, bv)
    tape = _find_tape(a, b)
    if tape is None:
        return Var(cp.asarray(res))
    out = tape.var(cp.asarray(res), requires_grad=True)
    def _bwd():
        if out.grad is None:
            return
        if isinstance(a, Var) and a.requires_grad:
            a.acc_grad(cp.where(cv, out.grad, 0))
        if isinstance(b, Var) and b.requires_grad:
            b.acc_grad(cp.where(cv, 0, out.grad))
    tape.record("where", _bwd, out_vars=(out,))
    return out


def v_clip(a, lo, hi) -> Var:
    av = _unwrap(a)
    lov = _unwrap(lo) if lo is not None else None
    hiv = _unwrap(hi) if hi is not None else None
    res = cp.clip(av, lov, hiv)
    tape = _find_tape(a, lo, hi)
    if tape is None:
        return Var(res)
    out = tape.var(res, requires_grad=True)
    def _bwd():
        if out.grad is None:
            return
        m_lo = (av < lov) if lov is not None else cp.zeros(av.shape, dtype=cp.bool_)
        m_hi = (av > hiv) if hiv is not None else cp.zeros(av.shape, dtype=cp.bool_)
        if isinstance(a, Var) and a.requires_grad:
            a.acc_grad(cp.where(m_lo | m_hi, 0, out.grad))
        if isinstance(lo, Var) and lo.requires_grad:
            lo.acc_grad(cp.where(m_lo, out.grad, 0))
        if isinstance(hi, Var) and hi.requires_grad:
            hi.acc_grad(cp.where(m_hi, out.grad, 0))
    tape.record("clip", _bwd, out_vars=(out,))
    return out


def v_sum(a: Var, axis=None, keepdims: bool = False) -> Var:
    av = _unwrap(a)
    res = cp.sum(av, axis=axis, keepdims=keepdims)
    tape = _find_tape(a)
    if tape is None:
        return Var(cp.asarray(res))
    out = tape.var(cp.asarray(res), requires_grad=True)
    orig_shape = av.shape
    def _bwd():
        if out.grad is None:
            return
        g = out.grad
        if axis is not None and not keepdims:
            ax_tup = (axis,) if isinstance(axis, int) else tuple(ax % len(orig_shape) for ax in axis)
            for ax in sorted(ax_tup):
                g = cp.expand_dims(g, axis=ax)
        a.acc_grad(cp.broadcast_to(g, orig_shape))
    tape.record("sum", _bwd, out_vars=(out,))
    return out


def v_mean(a: Var, axis=None, keepdims: bool = False) -> Var:
    av = _unwrap(a)
    res = cp.mean(av, axis=axis, keepdims=keepdims)
    tape = _find_tape(a)
    if tape is None:
        return Var(cp.asarray(res))
    out = tape.var(cp.asarray(res), requires_grad=True)
    orig_shape = av.shape
    if axis is None:
        n = av.size
    else:
        ax_tup = (axis,) if isinstance(axis, int) else tuple(ax % len(orig_shape) for ax in axis)
        n = int(np.prod([orig_shape[ax] for ax in ax_tup]))
    def _bwd():
        if out.grad is None:
            return
        g = out.grad / av.dtype.type(n)
        if axis is not None and not keepdims:
            ax_tup2 = (axis,) if isinstance(axis, int) else tuple(ax % len(orig_shape) for ax in axis)
            for ax in sorted(ax_tup2):
                g = cp.expand_dims(g, axis=ax)
        a.acc_grad(cp.broadcast_to(g, orig_shape))
    tape.record("mean", _bwd, out_vars=(out,))
    return out


def v_concatenate(seq: Sequence, axis: int = 0) -> Var:
    vals = [_unwrap(x) for x in seq]
    res = cp.concatenate(vals, axis=axis)
    tape = _find_tape(*seq)
    if tape is None:
        return Var(res)
    out = tape.var(res, requires_grad=True)
    sizes = [v.shape[axis] for v in vals]
    def _bwd():
        if out.grad is None:
            return
        ax = axis if axis >= 0 else out.grad.ndim + axis
        offset = 0
        for x, sz in zip(seq, sizes):
            if isinstance(x, Var) and x.requires_grad:
                sl = [slice(None)] * out.grad.ndim
                sl[ax] = slice(offset, offset + sz)
                x.acc_grad(out.grad[tuple(sl)])
            offset += sz
    tape.record("concatenate", _bwd, out_vars=(out,))
    return out


def v_stack(seq: Sequence, axis: int = 0) -> Var:
    vals = [_unwrap(x) for x in seq]
    res = cp.stack(vals, axis=axis)
    tape = _find_tape(*seq)
    if tape is None:
        return Var(res)
    out = tape.var(res, requires_grad=True)
    def _bwd():
        if out.grad is None:
            return
        ax = axis if axis >= 0 else out.grad.ndim + axis
        for i, x in enumerate(seq):
            if isinstance(x, Var) and x.requires_grad:
                sl = [slice(None)] * out.grad.ndim
                sl[ax] = i
                x.acc_grad(out.grad[tuple(sl)])
    tape.record("stack", _bwd, out_vars=(out,))
    return out


def v_cumsum(a: Var, axis: int = 0) -> Var:
    av = _unwrap(a)
    res = cp.cumsum(av, axis=axis)
    tape = _find_tape(a)
    if tape is None:
        return Var(res)
    out = tape.var(res, requires_grad=True)
    def _bwd():
        if out.grad is not None:
            a.acc_grad(cp.flip(cp.cumsum(cp.flip(out.grad, axis=axis), axis=axis), axis=axis))
    tape.record("cumsum", _bwd, out_vars=(out,))
    return out


def v_set_slice(base: Var, idx, value) -> Var:
    """Out-of-place differentiable slice update: copy base, assign base[idx] = value."""
    bv = _unwrap(base).copy()
    vv = _unwrap(value)
    bv[idx] = vv
    tape = _find_tape(base, value)
    if tape is None:
        return Var(bv)
    out = tape.var(bv, requires_grad=True)
    def _bwd():
        if out.grad is None:
            return
        if isinstance(value, Var) and value.requires_grad:
            value.acc_grad(out.grad[idx])
        if isinstance(base, Var) and base.requires_grad:
            gb = out.grad.copy()
            gb[idx] = 0
            base.acc_grad(gb)
    tape.record("set_slice", _bwd, out_vars=(out,))
    return out
