"""Whole-field readings of many arrays in one launch.

Two places of the step read a small fixed set of numbers off many
grid-sized arrays and nothing else: the tracer floor (the minimum, and the
maximum where the minimum is negative, of each of the ten grid tracers) and
the native suite's result check (whether each of fourteen prognostic
volumes is finite, and the minimum of the eleven bounded ones, which are
then clipped at zero).  Each reading was its own reduction kernel over its
own array, and the clip a new array.

:func:`batch_minmax` and :func:`validate_and_clip` take the arrays by device
address and read each once.  The readings are EXACT in any order: a minimum,
a maximum, a non-finite flag and a NaN flag do not depend on how a reduction
is split, so the numbers are the ones the per-array reductions gave,
including the NaN a NaN-holding array's ``xp.min`` returns (reported here by
its own flag).  The clip writes ``max(v, 0)`` with the same function CuPy's
``maximum`` evaluates and only where that changes the stored word, so the
clipped array holds the bits ``xp.maximum(v, 0.0)`` returned, -0.0 included.
"""
from __future__ import annotations

import numpy as np

_MODULE = {}

_SOURCE = r"""
__device__ __forceinline__ void ag_atomic_min(float* addr, float val) {
    int* iaddr = (int*)addr;
    int old = *iaddr, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) <= val) break;
        old = atomicCAS(iaddr, assumed, __float_as_int(val));
    } while (assumed != old);
}
__device__ __forceinline__ void ag_atomic_max(float* addr, float val) {
    int* iaddr = (int*)addr;
    int old = *iaddr, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(iaddr, assumed, __float_as_int(val));
    } while (assumed != old);
}
__device__ __forceinline__ void ag_atomic_min(double* addr, double val) {
    unsigned long long* iaddr = (unsigned long long*)addr;
    unsigned long long old = *iaddr, assumed;
    do {
        assumed = old;
        if (__longlong_as_double((long long)assumed) <= val) break;
        old = atomicCAS(iaddr, assumed,
                        (unsigned long long)__double_as_longlong(val));
    } while (assumed != old);
}
__device__ __forceinline__ void ag_atomic_max(double* addr, double val) {
    unsigned long long* iaddr = (unsigned long long*)addr;
    unsigned long long old = *iaddr, assumed;
    do {
        assumed = old;
        if (__longlong_as_double((long long)assumed) >= val) break;
        old = atomicCAS(iaddr, assumed,
                        (unsigned long long)__double_as_longlong(val));
    } while (assumed != old);
}

template <typename T> __device__ __forceinline__ T ag_inf();
template <> __device__ __forceinline__ float ag_inf<float>() {
    return __int_as_float(0x7f800000);
}
template <> __device__ __forceinline__ double ag_inf<double>() {
    return __longlong_as_double(0x7ff0000000000000LL);
}

/* mins/maxs start at +inf/-inf; nan[f] is set when field f holds a NaN.
   Grid (blocks, F), 256 threads. */
template <typename T>
__device__ __forceinline__ void minmax_body(
    const unsigned long long* __restrict__ ptrs, T* __restrict__ mins,
    T* __restrict__ maxs, int* __restrict__ nan, long long n)
{
    const int f = blockIdx.y;
    const T* a = reinterpret_cast<const T*>(ptrs[f]);
    T lo = ag_inf<T>(), hi = -ag_inf<T>();
    int bad = 0;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        const T v = a[i];
        if (v != v) { bad = 1; continue; }
        lo = v < lo ? v : lo;
        hi = v > hi ? v : hi;
    }
    __shared__ T s_lo[256];
    __shared__ T s_hi[256];
    __shared__ int s_bad[256];
    s_lo[threadIdx.x] = lo; s_hi[threadIdx.x] = hi; s_bad[threadIdx.x] = bad;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            const T l = s_lo[threadIdx.x + off], h = s_hi[threadIdx.x + off];
            if (l < s_lo[threadIdx.x]) s_lo[threadIdx.x] = l;
            if (h > s_hi[threadIdx.x]) s_hi[threadIdx.x] = h;
            s_bad[threadIdx.x] |= s_bad[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        ag_atomic_min(&mins[f], s_lo[0]);
        ag_atomic_max(&maxs[f], s_hi[0]);
        if (s_bad[0]) atomicOr(&nan[f], 1);
    }
}

extern "C" __global__ void ag_batch_minmax_f32(
    const unsigned long long* ptrs, float* mins, float* maxs, int* nan,
    long long n)
{ minmax_body<float>(ptrs, mins, maxs, nan, n); }

extern "C" __global__ void ag_batch_minmax_f64(
    const unsigned long long* ptrs, double* mins, double* maxs, int* nan,
    long long n)
{ minmax_body<double>(ptrs, mins, maxs, nan, n); }

/* For each field f: nonfinite[f] when any value is not finite; for the
   fields with clip[f], mins[f] is the minimum of the finite values and every
   value v becomes max(v, 0) (written only where that changes its word).
   float32 only.  Grid (blocks, F), 256 threads. */
extern "C" __global__ void ag_validate_and_clip_f32(
    const unsigned long long* __restrict__ ptrs,
    const int* __restrict__ clip, int* __restrict__ nonfinite,
    float* __restrict__ mins, long long n)
{
    const int f = blockIdx.y;
    float* a = reinterpret_cast<float*>(ptrs[f]);
    const int do_clip = clip[f];
    float lo = ag_inf<float>();
    int bad = 0;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        const float v = a[i];
        if (!isfinite(v)) { bad = 1; continue; }
        if (do_clip) {
            lo = v < lo ? v : lo;
            const float c = max(v, 0.0f);
            if (__float_as_int(c) != __float_as_int(v)) a[i] = c;
        }
    }
    __shared__ float s_lo[256];
    __shared__ int s_bad[256];
    s_lo[threadIdx.x] = lo; s_bad[threadIdx.x] = bad;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            const float l = s_lo[threadIdx.x + off];
            if (l < s_lo[threadIdx.x]) s_lo[threadIdx.x] = l;
            s_bad[threadIdx.x] |= s_bad[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (s_bad[0]) atomicOr(&nonfinite[f], 1);
        if (do_clip) ag_atomic_min(&mins[f], s_lo[0]);
    }
}
"""

#: Blocks per field: enough to fill a card, few enough that the per-block
#: atomics are noise.
_BLOCKS = 256
_THREADS = 256


def _module(xp):
    import cupy as cp

    key = int(cp.cuda.Device().id)
    module = _MODULE.get(key)
    if module is None:
        module = xp.RawModule(code=_SOURCE, options=("-std=c++17",))
        module.compile()
        _MODULE[key] = module
    return module


def _addresses(xp, arrays):
    return xp.asarray([int(a.data.ptr) for a in arrays], dtype=xp.uint64)


def applies(xp, arrays, dtypes=(np.float32, np.float64)) -> bool:
    """Whether :func:`batch_minmax` reads ``arrays``: CuPy, at least two,
    one shape, one dtype of ``dtypes``, each C-contiguous."""
    if getattr(xp, "__name__", "") != "cupy" or len(arrays) < 2:
        return False
    first = arrays[0]
    kind = np.dtype(first.dtype)
    if kind not in tuple(np.dtype(d) for d in dtypes):
        return False
    return all(
        type(a) is type(first) and tuple(a.shape) == tuple(first.shape)
        and np.dtype(a.dtype) == kind and bool(a.flags.c_contiguous)
        for a in arrays
    )


def batch_minmax(xp, arrays):
    """``(minima, maxima)`` of each array, two device vectors, in one launch.

    The entry of an array that holds a NaN is NaN in both, as ``xp.min``
    and ``xp.max`` return for it; otherwise they are its exact minimum and
    maximum.  :func:`applies` must hold.
    """
    kind = np.dtype(arrays[0].dtype)
    count = len(arrays)
    mins = xp.full((count,), np.inf, dtype=kind)
    maxs = xp.full((count,), -np.inf, dtype=kind)
    nan = xp.zeros((count,), dtype=xp.int32)
    n = int(arrays[0].size)
    blocks = max(1, min(_BLOCKS, (n + _THREADS - 1) // _THREADS))
    name = "ag_batch_minmax_f32" if kind == np.float32 else "ag_batch_minmax_f64"
    addresses = _addresses(xp, arrays)
    _module(xp).get_function(name)(
        (blocks, count), (_THREADS,),
        (addresses, mins, maxs, nan, np.int64(n)))
    flagged = nan != 0
    nan_value = kind.type(np.nan)
    return xp.where(flagged, nan_value, mins), xp.where(flagged, nan_value, maxs)


def validate_and_clip(xp, arrays, clip):
    """``(nonfinite, minima)``: an int flag per array, set when any value is
    not finite, and per clipped array (``clip[i]`` true) the minimum of its
    finite values, with each clipped array's values replaced IN PLACE by
    ``max(v, 0)``.  float32 C-contiguous CuPy arrays of one size.
    """
    count = len(arrays)
    n = int(arrays[0].size)
    flags = xp.asarray(np.asarray([1 if c else 0 for c in clip], dtype=np.int32))
    nonfinite = xp.zeros((count,), dtype=xp.int32)
    mins = xp.full((count,), np.inf, dtype=xp.float32)
    blocks = max(1, min(_BLOCKS, (n + _THREADS - 1) // _THREADS))
    addresses = _addresses(xp, arrays)
    _module(xp).get_function("ag_validate_and_clip_f32")(
        (blocks, count), (_THREADS,),
        (addresses, flags, nonfinite, mins, np.int64(n)))
    return nonfinite, mins


__all__ = ["applies", "batch_minmax", "validate_and_clip"]
