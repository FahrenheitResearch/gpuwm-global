"""The semi-Lagrangian tracer mass fixer in four batched kernels.

EXPERIMENTAL, off by default: the ``ARWEN_GLOBAL_TURBO_TRACER_FIXER`` part
(:mod:`arwen_global.turbo`), reached from :func:`tracers.fix_mass` for the
``bermejo_conde``, ``mass_proportional`` and ``none`` forms on a float32
CuPy run.  It is :func:`tracers.fix_mass`'s algorithm, every species of a
call in one launch per stage: the floor and the three masses it reads, the
Bermejo-Conde capacity, each water-filling pass with its moved mass and
next capacity, and the uniform closing stage with its touched and closed
masses.

What differs from the default is the arithmetic of the masses: each
point's ``q * dp * cell`` is summed in binary64 per block and the blocks'
partial sums are added in a fixed order (deterministic: no floating-point
atomics), where the default sums the float32 products with CuPy's float32
reductions.  The fixer's corrections, which read those masses, therefore
differ at rounding level.  The ``semilag_tracer_clip_share`` reading is 0
for these forms, as it is in the default (it is the additive form's).
"""
from __future__ import annotations

import numpy as np

_MODULE = {}

#: Blocks per species: partial sums per block, added in block order.
BLOCKS = 256
_THREADS = 256

_SOURCE = r"""
#define AG_THREADS 256

/* Sum three per-thread doubles over the block in a fixed order and write
   them to the block's slot partial[(f * gridDim.x + block) * 3 + j]. */
__device__ __forceinline__ void ag_block_sum3(
    double a, double b, double c, double* __restrict__ partial, int f)
{
    __shared__ double s0[AG_THREADS], s1[AG_THREADS], s2[AG_THREADS];
    s0[threadIdx.x] = a; s1[threadIdx.x] = b; s2[threadIdx.x] = c;
    __syncthreads();
    for (int off = AG_THREADS / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            s0[threadIdx.x] += s0[threadIdx.x + off];
            s1[threadIdx.x] += s1[threadIdx.x + off];
            s2[threadIdx.x] += s2[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const long long o = ((long long)f * gridDim.x + blockIdx.x) * 3;
        partial[o] = s0[0]; partial[o + 1] = s1[0]; partial[o + 2] = s2[0];
    }
}

/* Floor (when do_floor) and the target, floored and raw masses. */
extern "C" __global__ void ag_fixer_floor_masses(
    const unsigned long long* __restrict__ before_ptrs,
    const unsigned long long* __restrict__ advected_ptrs,
    const unsigned long long* __restrict__ out_ptrs,
    const float* __restrict__ dp_before, const float* __restrict__ dp_after,
    const float* __restrict__ cell_lat, double* __restrict__ partial,
    int nk, int nj, int ni, int do_floor)
{
    const int f = blockIdx.y;
    const long long plane = (long long)nj * ni;
    const long long n = (long long)nk * plane;
    const float* before = reinterpret_cast<const float*>(before_ptrs[f]);
    const float* advected = reinterpret_cast<const float*>(advected_ptrs[f]);
    float* out = reinterpret_cast<float*>(out_ptrs[f]);
    double target = 0.0, floored = 0.0, raw = 0.0;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        const double cell = (double)cell_lat[(int)((i % plane) / ni)];
        const float a = advected[i];
        const float fl = (do_floor && a < 0.0f) ? 0.0f : a;
        if (do_floor) out[i] = fl;
        target += (double)(before[i] * dp_before[i]) * cell;
        floored += (double)(fl * dp_after[i]) * cell;
        raw += (double)(a * dp_after[i]) * cell;
    }
    ag_block_sum3(target, floored, raw, partial, f);
}

/* Bermejo-Conde room and weight (beta = 1: the weight is the room) and the
   capacity, the weight's mass. */
extern "C" __global__ void ag_fixer_bc_capacity(
    const unsigned long long* __restrict__ value_ptrs,
    const unsigned long long* __restrict__ low_ptrs,
    const unsigned long long* __restrict__ room_ptrs,
    const unsigned long long* __restrict__ weight_ptrs,
    const float* __restrict__ signs, const float* __restrict__ dp_after,
    const float* __restrict__ cell_lat, double* __restrict__ partial,
    int nk, int nj, int ni)
{
    const int f = blockIdx.y;
    const long long plane = (long long)nj * ni;
    const long long n = (long long)nk * plane;
    const float* value = reinterpret_cast<const float*>(value_ptrs[f]);
    const float* low = reinterpret_cast<const float*>(low_ptrs[f]);
    float* room = reinterpret_cast<float*>(room_ptrs[f]);
    float* weight = reinterpret_cast<float*>(weight_ptrs[f]);
    const float sign = signs[f];
    double capacity = 0.0;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        const float r = fmaxf(sign * (low[i] - value[i]), 0.0f);
        room[i] = r;
        weight[i] = r;
        if (r > 0.0f) {
            capacity += (double)(r * dp_after[i])
                        * (double)cell_lat[(int)((i % plane) / ni)];
        }
    }
    ag_block_sum3(capacity, 0.0, 0.0, partial, f);
}

/* One water-filling pass: step = min(lam * weight, room), the moved mass,
   and the next capacity (or, on the last pass, the corrected field's
   mass). */
extern "C" __global__ void ag_fixer_bc_pass(
    const unsigned long long* __restrict__ value_ptrs,
    const unsigned long long* __restrict__ room_ptrs,
    const unsigned long long* __restrict__ weight_ptrs,
    const float* __restrict__ signs, const float* __restrict__ lams,
    const int* __restrict__ active, const float* __restrict__ dp_after,
    const float* __restrict__ cell_lat, double* __restrict__ partial,
    int nk, int nj, int ni, int last_pass)
{
    const int f = blockIdx.y;
    if (!active[f]) {
        ag_block_sum3(0.0, 0.0, 0.0, partial, f);
        return;
    }
    const long long plane = (long long)nj * ni;
    const long long n = (long long)nk * plane;
    float* value = reinterpret_cast<float*>(value_ptrs[f]);
    float* room = reinterpret_cast<float*>(room_ptrs[f]);
    float* weight = reinterpret_cast<float*>(weight_ptrs[f]);
    const float sign = signs[f];
    const float lam = lams[f];
    double moved = 0.0, second = 0.0;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        const float r = room[i];
        const float w = weight[i];
        float v = value[i];
        const double dpc = (double)dp_after[i]
                           * (double)cell_lat[(int)((i % plane) / ni)];
        if (w > 0.0f && r > 0.0f) {
            const float step = fminf(lam * w, r);
            v = v + sign * step;
            value[i] = v;
            const float left = r - step;
            room[i] = left;
            const float next = left > 0.0f ? w : 0.0f;
            weight[i] = next;
            moved += (double)step * dpc;
            if (!last_pass && next > 0.0f) second += (double)next * dpc;
        }
        if (last_pass) second += (double)v * dpc;
    }
    ag_block_sum3(moved, second, 0.0, partial, f);
}

/* The uniform stage: value *= scale, with the held, touched and closed
   masses against the field the stage started from. */
extern "C" __global__ void ag_fixer_close(
    const unsigned long long* __restrict__ value_ptrs,
    const unsigned long long* __restrict__ start_ptrs,
    const float* __restrict__ scales, const int* __restrict__ active,
    const float* __restrict__ dp_after, const float* __restrict__ cell_lat,
    double* __restrict__ partial, float touched_relative,
    int nk, int nj, int ni)
{
    const int f = blockIdx.y;
    if (!active[f]) {
        ag_block_sum3(0.0, 0.0, 0.0, partial, f);
        return;
    }
    const long long plane = (long long)nj * ni;
    const long long n = (long long)nk * plane;
    float* value = reinterpret_cast<float*>(value_ptrs[f]);
    const float* start = reinterpret_cast<const float*>(start_ptrs[f]);
    const float scale = scales[f];
    double held = 0.0, touched = 0.0, closed = 0.0;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        const float s = start[i];
        const float v = value[i] * scale;
        value[i] = v;
        if (s != 0.0f || v != 0.0f) {
            const double dpc = (double)dp_after[i]
                               * (double)cell_lat[(int)((i % plane) / ni)];
            held += (double)s * dpc;
            if (fabsf(v - s) > touched_relative * s) touched += (double)s * dpc;
            closed += (double)v * dpc;
        }
    }
    ag_block_sum3(held, touched, closed, partial, f);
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


def _addresses(xp, arrays):
    return xp.asarray([int(a.data.ptr) for a in arrays], dtype=xp.uint64)


def _launch(xp, name, count, shape, args):
    """Launch ``name`` over ``count`` species and return their three block
    totals each, ``(count, 3)`` float64 on the host, summed in block order."""
    nk, nj, ni = shape
    blocks = max(1, min(BLOCKS, (nk * nj * ni + _THREADS - 1) // _THREADS))
    partial = xp.empty((count, blocks, 3), dtype=xp.float64)
    _module(xp).get_function(name)(
        (blocks, count), (_THREADS,), (*args[:-1], partial, *args[-1]))
    return xp.sum(partial, axis=1).get()


def fix_mass_batched(advected, before, dp_before, dp_after, transform, *,
                     scheme, stencil, consume, resident, gather_linear_batch,
                     passes, touched_relative, refuse_empty):
    """:func:`tracers.fix_mass` for ``bermejo_conde`` (beta 1),
    ``mass_proportional`` and ``none`` on float32 CuPy fields; the same
    ``(fixed, metrics)`` keys."""
    xp = transform.backend.xp
    names = list(advected)
    if not names:
        return {}, {}
    from .tracers import area_weights

    cell = area_weights(transform)
    cell_lat = xp.ascontiguousarray(cell.reshape(-1), dtype=xp.float32)
    dp_b = xp.ascontiguousarray(dp_before, dtype=xp.float32)
    dp_a = xp.ascontiguousarray(dp_after, dtype=xp.float32)
    shape = tuple(int(s) for s in dp_a.shape)
    nk, nj, ni = shape
    dims = (np.int32(nk), np.int32(nj), np.int32(ni))
    count = len(names)
    do_floor = 0 if scheme == "none" else 1

    sources, values, outs = [], [], []
    for name in names:
        value = advected.pop(name) if consume else advected[name]
        value = xp.ascontiguousarray(value, dtype=xp.float32)
        source = xp.ascontiguousarray(resident(xp, before[name]), dtype=xp.float32)
        sources.append(source)
        values.append(value)
        outs.append(xp.empty_like(value) if do_floor else value)
    masses = _launch(
        xp, "ag_fixer_floor_masses", count, shape,
        (_addresses(xp, sources), _addresses(xp, values), _addresses(xp, outs),
         dp_b, dp_a, cell_lat, (*dims, np.int32(do_floor))))
    del values

    metrics: dict[str, float] = {}
    fixed: dict[str, object] = {}
    active, targets, deltas = [], [], []
    for index, name in enumerate(names):
        target, floored, raw = (float(x) for x in masses[index])
        clamped = (floored - raw) if do_floor else 0.0
        after = floored if do_floor else raw
        delta = target - after
        relative = abs(delta) / max(abs(target), 1.0e-30)
        metrics[f"semilag_tracer_positivity_clamp_kg_m2__{name}"] = float(clamped)
        metrics[f"semilag_tracer_mass_fixer_relative__{name}"] = float(relative)
        metrics[f"semilag_tracer_mass_fixer_kg_m2__{name}"] = float(delta)
        metrics[f"semilag_tracer_clip_share__{name}"] = 0.0
        metrics[f"semilag_tracer_fixer_local_share__{name}"] = 0.0
        metrics[f"semilag_tracer_fixer_uniform_rescale__{name}"] = 0.0
        metrics[f"semilag_tracer_fixer_touched_mass_fraction__{name}"] = 0.0
        metrics[f"semilag_tracer_fixer_residual_relative__{name}"] = (
            0.0 if scheme != "none" else float(relative))
        if scheme == "none" or delta == 0.0:
            fixed[name] = outs[index]
        else:
            active.append(index)
            targets.append(target)
            deltas.append(delta)
    if not active:
        return fixed, metrics

    k = len(active)
    act_names = [names[i] for i in active]
    act_values = [outs[i] for i in active]
    act_starts = [v.copy() for v in act_values]
    signs = np.array([1.0 if d > 0.0 else -1.0 for d in deltas], dtype=np.float32)
    closing = [None] * k
    value_ptrs = _addresses(xp, act_values)
    if scheme == "bermejo_conde":
        lows = gather_linear_batch([sources[i] for i in active], stencil)
        rooms = [xp.empty_like(v) for v in act_values]
        weights = [xp.empty_like(v) for v in act_values]
        room_ptrs = _addresses(xp, rooms)
        weight_ptrs = _addresses(xp, weights)
        signs_d = xp.asarray(signs)
        capacity = _launch(
            xp, "ag_fixer_bc_capacity", k, shape,
            (value_ptrs, _addresses(xp, lows), room_ptrs, weight_ptrs, signs_d,
             dp_a, cell_lat, dims))[:, 0].copy()
        del lows
        remaining = np.array([abs(d) for d in deltas], dtype=np.float64)
        placed = np.zeros((k,), dtype=np.float64)
        for index in range(passes):
            flags = ((capacity > 0.0) & (remaining > 0.0)).astype(np.int32)
            if not np.any(flags):
                break
            lams = np.where(flags > 0, remaining / np.maximum(capacity, 1e-300),
                            0.0).astype(np.float32)
            last = 1 if index + 1 == passes else 0
            sums = _launch(
                xp, "ag_fixer_bc_pass", k, shape,
                (value_ptrs, room_ptrs, weight_ptrs, signs_d, xp.asarray(lams),
                 xp.asarray(flags), dp_a, cell_lat, (*dims, np.int32(last))))
            for j in range(k):
                if flags[j]:
                    moved = float(sums[j, 0])
                    remaining[j] -= moved
                    placed[j] += moved
                    if last:
                        closing[j] = float(sums[j, 1])
                    else:
                        capacity[j] = float(sums[j, 1])
        del rooms, weights, room_ptrs, weight_ptrs
        for j, name in enumerate(act_names):
            metrics[f"semilag_tracer_fixer_local_share__{name}"] = float(
                abs(placed[j]) / max(abs(deltas[j]), 1.0e-30))
    del sources

    missing = [j for j in range(k) if closing[j] is None]
    if missing:
        from .tracers import _mass_device, _read

        read = _read(xp, *[_mass_device(xp, act_values[j], dp_a, cell)
                           for j in missing])
        for j, mass in zip(missing, read):
            closing[j] = mass
    scales = np.ones((k,), dtype=np.float32)
    closes = np.zeros((k,), dtype=np.int32)
    for j, name in enumerate(act_names):
        weight = float(closing[j])
        rest = targets[j] - weight
        if weight == 0.0:
            if rest != 0.0:
                refuse_empty(name, rest)
            fixed[name] = act_values[j]
            continue
        factor = rest / weight
        metrics[f"semilag_tracer_fixer_uniform_rescale__{name}"] = float(abs(factor))
        scales[j] = np.float32(1.0 + factor)
        closes[j] = 1
    if np.any(closes):
        sums = _launch(
            xp, "ag_fixer_close", k, shape,
            (value_ptrs, _addresses(xp, act_starts), xp.asarray(scales),
             xp.asarray(closes), dp_a, cell_lat,
             (np.float32(touched_relative), *dims)))
        for j, name in enumerate(act_names):
            if closes[j]:
                held, touched, closed = (float(x) for x in sums[j])
                if held > 0.0:
                    metrics[f"semilag_tracer_fixer_touched_mass_fraction__{name}"] = (
                        float(touched / held))
                metrics[f"semilag_tracer_fixer_residual_relative__{name}"] = float(
                    abs(closed - targets[j]) / max(abs(targets[j]), 1.0e-30))
                fixed[name] = act_values[j]
    return fixed, metrics


__all__ = ["BLOCKS", "fix_mass_batched"]
