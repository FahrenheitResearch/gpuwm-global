"""The vapour hole filler and the level water readings in one kernel each.

EXPERIMENTAL, off by default: the ``ARWEN_GLOBAL_TURBO_POSITIVITY`` part
(:mod:`arwen_global.turbo`).  The default path is
``MoistHybridModel._fill_column_holes_band`` and ``_level_water_mass_rows``
in :mod:`arwen_global.dynamics`, a chain of array expressions; these kernels
compute the same quantities column by column in one pass each, with their
own summation order and contraction, so their words differ from the
default's at rounding level (the filled vapour of a column that needed no
fill is its input, where the default's ``max(q, 0) * 1`` turns a -0.0 into
+0.0).

Both are deterministic: no floating-point atomics, a fixed order per column
and per (level, row).
"""
from __future__ import annotations

import numpy as np

_MODULE = {}

#: Longest column the filler holds in registers and local memory.
MAX_LEVELS = 128

_SOURCE = r"""
#define AG_MAX_LEVELS 128

/* One thread per column of a (nlev, nrows, nlon) band, top first: the
   neighbour borrow, the proportional fill of what is left, the column
   readings.  A column with no negative vapour is copied as it is. */
extern "C" __global__ void ag_fill_column_holes_f32(
    const float* __restrict__ q, const float* __restrict__ dp,
    float* __restrict__ filled, float* __restrict__ created_out,
    float* __restrict__ unfillable_out, float* __restrict__ neighbour_out,
    float* __restrict__ rescale_out, int nlev, long long ncol)
{
    const long long col = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncol) return;
    bool any_negative = false;
    for (int k = 0; k < nlev; ++k) {
        if (q[(long long)k * ncol + col] < 0.0f) { any_negative = true; break; }
    }
    if (!any_negative) {
        for (int k = 0; k < nlev; ++k) {
            const long long i = (long long)k * ncol + col;
            filled[i] = q[i];
        }
        created_out[col] = 0.0f;
        unfillable_out[col] = 0.0f;
        neighbour_out[col] = 0.0f;
        rescale_out[col] = 0.0f;
        return;
    }
    float w[AG_MAX_LEVELS], m[AG_MAX_LEVELS], d[AG_MAX_LEVELS];
    float negative = 0.0f, positive_before = 0.0f;
    for (int k = 0; k < nlev; ++k) {
        const long long i = (long long)k * ncol + col;
        const float dpk = dp[i];
        const float wk = q[i] * dpk;
        d[k] = dpk; w[k] = wk; m[k] = wk;
        if (wk < 0.0f) negative += wk;
        if (wk > 0.0f) positive_before += wk;
    }
    /* Stage one: each negative layer is paid by the layer above, then the
       layer below, up to what they hold (dynamics._borrow_from_neighbours). */
    float moved = 0.0f;
    for (int k = 0; k < nlev; ++k) {
        if (m[k] < 0.0f && k > 0 && m[k - 1] > 0.0f) {
            const float g = fminf(m[k - 1], -m[k]);
            m[k - 1] -= g; m[k] += g; moved += g;
        }
        if (m[k] < 0.0f && k + 1 < nlev && m[k + 1] > 0.0f) {
            const float g = fminf(m[k + 1], -m[k]);
            m[k + 1] -= g; m[k] += g; moved += g;
        }
    }
    /* Stage two: what is left is paid by the column in proportion. */
    float remaining = 0.0f, positive = 0.0f;
    for (int k = 0; k < nlev; ++k) {
        if (m[k] < 0.0f) remaining += m[k];
        if (m[k] > 0.0f) positive += m[k];
    }
    const bool fillable = (positive > 0.0f) && (positive + remaining > 0.0f);
    const float scale = fillable ? (positive + remaining) / positive : 1.0f;
    float lost = 0.0f;
    for (int k = 0; k < nlev; ++k) {
        const long long i = (long long)k * ncol + col;
        const float q_local = (m[k] != w[k]) ? m[k] / d[k] : q[i];
        const float f = fmaxf(q_local, 0.0f) * scale;
        filled[i] = f;
        const float change = f * d[k] - w[k];
        if (change < 0.0f) lost -= change;
    }
    created_out[col] = negative;
    unfillable_out[col] = fillable ? 0.0f : remaining;
    neighbour_out[col] = moved;
    rescale_out[col] = positive_before > 0.0f ? lost / positive_before : 0.0f;
}

/* The level water mass of a band: out[0, k, row] the zonal mean of qv*dp and
   out[1, k, row] of (qc+qr+qi+qs+qg)*dp.  One 256-thread block per (row, k),
   a fixed reduction order. */
extern "C" __global__ void ag_level_water_mass_f32(
    const float* __restrict__ qv, const float* __restrict__ qc,
    const float* __restrict__ qr, const float* __restrict__ qi,
    const float* __restrict__ qs, const float* __restrict__ qg,
    const float* __restrict__ dp, float* __restrict__ out,
    int nlev, int nrows, int nlon)
{
    const int row = blockIdx.x;
    const int k = blockIdx.y;
    const long long base = ((long long)k * nrows + row) * nlon;
    float s0 = 0.0f, s1 = 0.0f;
    for (int i = threadIdx.x; i < nlon; i += blockDim.x) {
        const long long j = base + i;
        const float d = dp[j];
        s0 += qv[j] * d;
        s1 += (qc[j] + qr[j] + qi[j] + qs[j] + qg[j]) * d;
    }
    __shared__ float a0[256];
    __shared__ float a1[256];
    a0[threadIdx.x] = s0; a1[threadIdx.x] = s1;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            a0[threadIdx.x] += a0[threadIdx.x + off];
            a1[threadIdx.x] += a1[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const int o = k * nrows + row;
        out[o] = a0[0] / (float)nlon;
        out[nlev * nrows + o] = a1[0] / (float)nlon;
    }
}
"""


def _module(xp):
    import cupy as cp

    key = int(cp.cuda.Device().id)
    module = _MODULE.get(key)
    if module is None:
        module = xp.RawModule(code=_SOURCE, options=("-std=c++17",))
        module.compile()
        _MODULE[key] = module
    return module


def applies(xp, q) -> bool:
    """Whether the kernels take this band: CuPy, float32, at most
    :data:`MAX_LEVELS` levels."""
    return (getattr(xp, "__name__", "") == "cupy"
            and np.dtype(q.dtype) == np.float32
            and int(q.shape[0]) <= MAX_LEVELS)


def fill_column_holes(xp, q, dp):
    """``(filled, created, unfillable, neighbour, rescale)`` of one
    ``(nlev, nrows, nlon)`` band: the filled vapour and the four column
    planes ``MoistHybridModel._fill_column_holes_band`` feeds its
    accumulators (the per-level ledger is the caller's)."""
    q = xp.ascontiguousarray(q, dtype=xp.float32)
    dp = xp.ascontiguousarray(dp, dtype=xp.float32)
    nlev = int(q.shape[0])
    plane = tuple(int(s) for s in q.shape[1:])
    ncol = int(np.prod(plane))
    filled = xp.empty_like(q)
    created = xp.empty(plane, dtype=xp.float32)
    unfillable = xp.empty_like(created)
    neighbour = xp.empty_like(created)
    rescale = xp.empty_like(created)
    if ncol:
        _module(xp).get_function("ag_fill_column_holes_f32")(
            ((ncol + 255) // 256,), (256,),
            (q, dp, filled, created, unfillable, neighbour, rescale,
             np.int32(nlev), np.int64(ncol)))
    return filled, created, unfillable, neighbour, rescale


def level_water_mass_rows(xp, qv, condensates, dp):
    """``(2, nlev, nrows)``: the zonal-mean vapour and condensate layer
    masses of a band, as ``MoistHybridModel._level_water_mass_rows`` of
    ``stack([qv, sum(condensates)])`` reads them.  ``condensates`` is the
    five condensate species in CONDENSATE_SPECIES order."""
    arrays = [xp.ascontiguousarray(a, dtype=xp.float32)
              for a in (qv, *condensates, dp)]
    nlev, nrows, nlon = (int(s) for s in arrays[0].shape)
    out = xp.empty((2, nlev, nrows), dtype=xp.float32)
    _module(xp).get_function("ag_level_water_mass_f32")(
        (nrows, nlev), (256,),
        (*arrays, out, np.int32(nlev), np.int32(nrows), np.int32(nlon)))
    return out


__all__ = ["MAX_LEVELS", "applies", "fill_column_holes", "level_water_mass_rows"]
