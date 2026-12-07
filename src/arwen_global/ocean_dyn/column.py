"""Column solvers: the tridiagonal (Thomas) solve along the level axis, and
the implicit vertical diffusion every vertical process uses.

Arrays are (nz, ...) with the solve along axis 0; a row whose thickness is 0
(below the sea floor) is the identity row, so a column of any depth is
solved in the same pass."""
from __future__ import annotations

from functools import lru_cache
import threading

import numpy as np


@lru_cache(maxsize=2)
def _thomas_cuda(dtype_name):
    import cupy

    scalar, mul, div = {"float32": ("float", "__fmul_rn", "__fdiv_rn"),
                        "float64": ("double", "__dmul_rn", "__ddiv_rn")}[dtype_name]
    source = r"""
    extern "C" __global__ void solve_columns(
        const Real* a, const Real* b, const Real* c, const Real* d,
        Real* cp, Real* x, long long ncol, int levels)
    {
        const long long col = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (col >= ncol) return;
        long long index = col;
        Real upper = DIV(c[index], b[index]);
        Real rhs = DIV(d[index], b[index]);
        cp[index] = upper;
        x[index] = rhs;
        for (int level = 1; level < levels; ++level) {
            index += ncol;
            const Real diagonal = b[index] - MUL(a[index], upper);
            upper = DIV(c[index], diagonal);
            rhs = DIV(d[index] - MUL(a[index], rhs), diagonal);
            cp[index] = upper;
            x[index] = rhs;
        }
        for (int level = levels - 2; level >= 0; --level) {
            index -= ncol;
            rhs = x[index] - MUL(cp[index], rhs);
            x[index] = rhs;
        }
    }
    """.replace("Real", scalar).replace("MUL", mul).replace("DIV", div)
    # Each original CuPy ufunc rounded once. Preserve its multiply and subtract
    # boundaries and its IEEE division when combining the recurrences.  The
    # products and quotients are the round-to-nearest intrinsics, which are
    # never merged into a multiply-add: gpuwm's default ("fast") numerics drop
    # --fmad=false at the compile boundary (gpuwm/numerics.py), and with plain
    # operators the kernel then contracts and differs from the ufuncs by an
    # ulp (measured on a 16 GB sm_120 card, CuPy 14.2, NVRTC 13.4).
    return cupy.RawKernel(source, "solve_columns",
                          options=("--fmad=false", "--prec-div=true", "--ftz=false"))



# Maximum horizontal columns per tile for the Thomas workspace scratch so peak
# transient VRAM stays bounded even on 75 x 1080 x 1440 (1/4-deg) grids.
_TILE_COLS_MAX = 262144
# Thread-local scratch cache prevents cross-thread collisions including under
# CUDA per-thread default streams (PTDS, where every thread sees handle 2).
_SCRATCH_TLS = threading.local()


def _use_cuda_column(xp, default: bool = False) -> bool:
    """The fused implicit-diffusion column under the fast switch (fast_switches.py): set to 1, or unset with
    ``default`` (True from the tripolar ocean's fused step; a direct caller's unset switch is off); refused
    by name under strict numerics when set to 1, whoever calls."""
    from .fast_switches import fast_cuda_on, refuse_under_strict

    if xp.__name__ == "cupy" and fast_cuda_on(default=default):
        refuse_under_strict()
        return True
    return False


def _get_scratch(cp, dtype_str: str, nz: int, ncols: int):
    cache = getattr(_SCRATCH_TLS, "cache", None)
    if cache is None:
        cache = _SCRATCH_TLS.cache = {}
    dev = int(cp.cuda.Device().id)
    stream_ptr = int(cp.cuda.get_current_stream().ptr)
    key = (dev, stream_ptr, dtype_str, int(nz), int(ncols))
    buf = cache.get(key)
    if buf is None:
        if len(cache) > 16:
            cache.clear()
        buf = cp.empty((int(nz), int(ncols)), dtype=np.dtype(dtype_str), order="C")
        cache[key] = buf
    return buf


@lru_cache(maxsize=4)
def _implicit_diff_kernel(dtype_str: str):
    import cupy as cp

    is_f32 = np.dtype(dtype_str) == np.float32
    real = "float" if is_f32 else "double"
    zero = "0.0f" if is_f32 else "0.0"
    one = "1.0f" if is_f32 else "1.0"
    half = "0.5f" if is_f32 else "0.5"
    code = f"""
    // Propagate NaN like NumPy/CuPy maximum(val, 0): returns 0 only for finite val < 0.
    __device__ __forceinline__ {real} _pos_part_{real}({real} v) {{
        return (v < {zero}) ? {zero} : v;
    }}

    extern "C" __global__ void implicit_diff_col_{real}(
        const {real}* __restrict__ phi,
        const {real}* __restrict__ h,
        const {real}* __restrict__ kappa,
        const {real}* __restrict__ top_flux,
        const {real}* __restrict__ bottom_drag,
        const {real}* __restrict__ top_drag,
        const {real}* __restrict__ w_adv,
        const {real}* __restrict__ h_old,
        const {real}* __restrict__ w_flux,
        {real}* __restrict__ cp_buf,
        {real}* __restrict__ out,
        {real} dt,
        int has_top_flux, int has_bottom_drag, int has_top_drag,
        int has_w_adv, int has_w_flux,
        int nz, long long total_cols, long long col_off, long long tile_cols
    ) {{
        long long lc = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (lc >= tile_cols) return;
        long long col = col_off + lc;
        if (col >= total_cols) return;

        {real} cp_prev = {zero};
        {real} dp_prev = {zero};
        {real} A_prev = {zero};
        {real} wb_prev = {zero};
        {real} delta_prev = {one};
        int wet_prev = 0;

        for (int k = 0; k < nz; ++k) {{
            long long idx = (long long)k * total_cols + col;
            {real} hk = h[idx];
            int wet = hk > {zero};
            {real} hh = wet ? hk : {one};
            {real} h_below = (k + 1 < nz) ? h[idx + total_cols] : {zero};
            {real} delta = {half} * (hk + h_below);
            int has_below = wet && (h_below > {zero});
            {real} A = has_below ? (dt * kappa[idx] / delta) : {zero};

            {real} ak = -A_prev;
            {real} ck = -A;
            {real} bk = hh + A_prev + A;

            {real} hh_rhs = hh;
            if (has_w_flux) {{
                {real} wb = has_below ? w_flux[idx] : {zero};
                {real} wt = wb_prev;
                {real} wt_pos = _pos_part_{real}(wt);
                {real} wt_neg = _pos_part_{real}(-wt);
                {real} wb_pos = _pos_part_{real}(wb);
                {real} wb_neg = _pos_part_{real}(-wb);
                bk = bk + dt * (wt_pos + wb_neg);
                ak = ak - dt * wt_neg;
                ck = ck - dt * wb_pos;
                hh_rhs = wet ? h_old[idx] : {one};
                wb_prev = wb;
            }}
            if (has_w_adv) {{
                {real} up = wet ? w_adv[idx] : {zero};
                {real} d_dn = has_below ? delta : {one};
                {real} d_up = wet_prev ? delta_prev : {one};
                {real} up_pos = _pos_part_{real}(up);
                {real} up_neg = _pos_part_{real}(-up);
                {real} rise = has_below ? (dt * hh * up_pos / d_dn) : {zero};
                {real} sink = wet_prev ? (dt * hh * up_neg / d_up) : {zero};
                bk = bk + rise + sink;
                ck = ck - rise;
                ak = ak - sink;
            }}

            // Mask dry cells before elimination so a NaN in dry phi cannot contaminate wet neighbors.
            {real} rhs = wet ? (hh_rhs * phi[idx]) : {zero};
            if (k == 0 && has_top_flux) {{
                rhs = rhs + dt * top_flux[col];
            }}
            if (k == 0 && has_top_drag) {{
                bk = bk + dt * top_drag[col];
            }}
            if (has_bottom_drag && wet && !has_below) {{
                bk = bk + dt * bottom_drag[col];
            }}

            if (k == 0) {{
                cp_prev = ck / bk;
                dp_prev = rhs / bk;
            }} else {{
                {real} m = bk - ak * cp_prev;
                cp_prev = ck / m;
                dp_prev = (rhs - ak * dp_prev) / m;
            }}
            cp_buf[(long long)k * tile_cols + lc] = cp_prev;
            out[idx] = dp_prev;

            A_prev = A;
            delta_prev = delta;
            wet_prev = wet;
        }}

        {real} x_next = dp_prev;
        long long last_idx = (long long)(nz - 1) * total_cols + col;
        out[last_idx] = (h[last_idx] > {zero}) ? x_next : {zero};
        for (int k = nz - 2; k >= 0; --k) {{
            long long idx = (long long)k * total_cols + col;
            x_next = out[idx] - cp_buf[(long long)k * tile_cols + lc] * x_next;
            out[idx] = (h[idx] > {zero}) ? x_next : {zero};
        }}
    }}
    """
    return cp.RawKernel(code, f"implicit_diff_col_{real}", options=("--fmad=false",))


def thomas(a, b, c, d, xp):
    """Solve a_k x_{k-1} + b_k x_k + c_k x_{k+1} = d_k (a_0 and c_{n-1}
    ignored)."""
    n = b.shape[0]
    if (xp.__name__ == "cupy" and n > 0 and b.size > 0
            and b.dtype.name in ("float32", "float64")
            and all(v.shape == b.shape and v.dtype == b.dtype for v in (a, c, d))):
        import numpy as np

        ncol = b.size // n
        cp = xp.empty(b.shape, dtype=b.dtype)
        x = xp.empty(b.shape, dtype=b.dtype)
        inputs = tuple(xp.ascontiguousarray(v) for v in (a, b, c, d))
        threads = 128
        _thomas_cuda(b.dtype.name)(
            ((ncol + threads - 1) // threads,), (threads,),
            (*inputs, cp, x, np.int64(ncol), np.int32(n)),
        )
        return x
    cp = xp.empty_like(b)
    dp = xp.empty_like(d)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for k in range(1, n):
        m = b[k] - a[k] * cp[k - 1]
        cp[k] = c[k] / m
        dp[k] = (d[k] - a[k] * dp[k - 1]) / m
    x = xp.empty_like(d)
    x[n - 1] = dp[n - 1]
    for k in range(n - 2, -1, -1):
        x[k] = dp[k] - cp[k] * x[k + 1]
    return x


def implicit_diffusion(phi, h, kappa, dt, xp, *, top_flux=None, bottom_drag=None,
                       top_drag=None, w_adv=None, h_old=None, w_flux=None, _fused_default=False):
    """Backward-Euler vertical diffusion of ``phi`` (nz, ...) with cell
    thicknesses ``h`` (0 below the floor) and interface diffusivities
    ``kappa`` (nz, ...; entry k is the interface below level k, 0 at and
    below the floor).  ``top_flux`` (per unit area, units of phi m s-1, into
    the top cell) is added explicitly; ``bottom_drag``/``top_drag`` (s-1 m:
    a linear coefficient r with flux -r phi) act implicitly on the bottom
    wet cell / the top cell.  Conserves sum(h phi) up to the fluxes.

    Implicit upwind vertical advection, either form:

    * ``w_adv`` (nz, ...): the vertical velocity (m s-1, up) at the level
      centres, advective form (momentum);
    * ``w_flux`` (nz, ...): the volume flux per area (m s-1, up) through the
      interface below each level, flux form, with ``h_old`` the thickness
      before it acts (so ``h = h_old + dt (w_flux below - w_flux above)``):
      a field uniform in the vertical stays uniform and sum(h phi) is
      conserved (tracers)."""
    if w_flux is not None and h_old is None:
        raise ValueError("implicit_diffusion with w_flux requires h_old")
    shape = np.broadcast_shapes(phi.shape, h.shape, kappa.shape)
    if w_adv is not None:
        shape = np.broadcast_shapes(shape, w_adv.shape)
    if w_flux is not None:
        shape = np.broadcast_shapes(shape, w_flux.shape, h_old.shape)
    nz = shape[0]
    if _use_cuda_column(xp, _fused_default):
        # Match NumPy 2 / CuPy 14 NEP-50 scalar promotion: Python float with
        # all-FP32 array operands preserves float32; explicit np.float64 dt promotes.
        arrs = [a for a in (phi, h, kappa, top_flux, bottom_drag, top_drag, w_adv, h_old, w_flux) if a is not None]
        is_dt_f64 = isinstance(dt, np.float64)
        all_f32 = (not is_dt_f64) and all(getattr(a, "dtype", np.float32) == np.float32 for a in arrs)
        all_f64 = all(getattr(a, "dtype", np.float64) == np.float64 for a in arrs)
        if all_f32 or all_f64:
            dtype = np.dtype(np.float32 if all_f32 else np.float64)
            phi_c = xp.ascontiguousarray(xp.broadcast_to(phi, shape), dtype=dtype)
            h_c = xp.ascontiguousarray(xp.broadcast_to(h, shape), dtype=dtype)
            kap_c = xp.ascontiguousarray(xp.broadcast_to(kappa, shape), dtype=dtype)
            out = xp.empty(shape, dtype=dtype, order="C")
            total_cols = int(out.size // nz) if nz > 0 else 0
            if total_cols == 0:
                return out
            col_shape = shape[1:]
            dummy = xp.empty(1, dtype=dtype, order="C")

            def _prep2d(arr):
                if arr is None:
                    return dummy
                a = xp.asarray(arr, dtype=dtype)
                if a.shape != col_shape:
                    a = xp.broadcast_to(a, col_shape)
                return xp.ascontiguousarray(a)

            tf_c = _prep2d(top_flux)
            bd_c = _prep2d(bottom_drag)
            td_c = _prep2d(top_drag)
            wa_c = xp.ascontiguousarray(xp.broadcast_to(w_adv, shape), dtype=dtype) if w_adv is not None else dummy
            ho_c = xp.ascontiguousarray(xp.broadcast_to(h_old, shape), dtype=dtype) if w_flux is not None else dummy
            wf_c = xp.ascontiguousarray(xp.broadcast_to(w_flux, shape), dtype=dtype) if w_flux is not None else dummy
            dt_val = np.float32(dt) if dtype == np.float32 else np.float64(dt)
            tile = min(total_cols, _TILE_COLS_MAX)
            cp_buf = _get_scratch(xp, dtype.str, nz, tile)
            kern = _implicit_diff_kernel(dtype.str)
            threads = 256
            for off in range(0, total_cols, tile):
                cur = min(tile, total_cols - off)
                blocks = (cur + threads - 1) // threads
                kern(
                    (blocks,), (threads,),
                    (phi_c, h_c, kap_c, tf_c, bd_c, td_c, wa_c, ho_c, wf_c,
                     cp_buf, out, dt_val,
                     np.int32(top_flux is not None),
                     np.int32(bottom_drag is not None),
                     np.int32(top_drag is not None),
                     np.int32(w_adv is not None),
                     np.int32(w_flux is not None),
                     np.int32(nz), np.int64(total_cols), np.int64(off), np.int64(cur)),
                )
            return out

    phi = xp.broadcast_to(phi, shape)
    h = xp.broadcast_to(h, shape)
    kappa = xp.broadcast_to(kappa, shape)
    if w_adv is not None:
        w_adv = xp.broadcast_to(w_adv, shape)
    if w_flux is not None:
        w_flux = xp.broadcast_to(w_flux, shape)
        h_old = xp.broadcast_to(h_old, shape)
    wet = h > 0.0
    hh = xp.where(wet, h, 1.0)
    below = xp.zeros_like(h)
    below[:-1] = h[1:]
    delta = 0.5 * (h + below)
    has_below = wet & (below > 0.0)
    A = xp.where(has_below, dt * kappa / xp.where(has_below, delta, 1.0), 0.0)
    A_up = xp.zeros_like(A)
    A_up[1:] = A[:-1]
    a = -A_up
    c = -A
    b = hh + A_up + A
    if w_flux is not None:
        wb = xp.where(has_below, w_flux, 0.0)          # interface below k
        wt = xp.zeros_like(wb)
        wt[1:] = wb[:-1]                                 # interface above k
        b = b + dt * (xp.maximum(wt, 0.0) + xp.maximum(-wb, 0.0))
        a = a - dt * xp.maximum(-wt, 0.0)
        c = c - dt * xp.maximum(wb, 0.0)
        hh_rhs = xp.where(wet, h_old, 1.0)
        del wb, wt
    else:
        hh_rhs = hh
    if w_adv is not None:
        up = xp.where(wet, w_adv, 0.0)
        has_above = xp.zeros_like(wet)
        has_above[1:] = wet[:-1]
        d_dn = xp.where(has_below, delta, 1.0)
        d_up = xp.zeros_like(delta)
        d_up[1:] = delta[:-1]
        d_up = xp.where(has_above, d_up, 1.0)
        rise = xp.where(has_below, dt * hh * xp.maximum(up, 0.0) / d_dn, 0.0)
        sink = xp.where(has_above, dt * hh * xp.maximum(-up, 0.0) / d_up, 0.0)
        b = b + rise + sink
        c = c - rise
        a = a - sink
        del up, rise, sink, d_dn, d_up
    rhs = xp.where(wet, hh_rhs * phi, 0.0)
    if top_flux is not None:
        rhs[0] = rhs[0] + dt * top_flux
    if top_drag is not None:
        b[0] = b[0] + dt * top_drag
    if bottom_drag is not None:
        bottom = wet & ~has_below
        b = b + xp.where(bottom, dt * bottom_drag, 0.0)
    out = thomas(a, b, c, rhs, xp)
    return xp.where(wet, out, 0.0)


def by_rows(fn, nchunks: int, ny: int, _xp, *args, **kwargs):
    """Call the column function ``fn`` on blocks of rows and join the
    results, so its temporaries live one block at a time (the card's
    transient memory falls by the block count; the arithmetic of every
    column is unchanged).  An array argument whose axis -2 has ``ny``
    entries is sliced there; everything else is passed whole.  ``fn``
    returns an array, a tuple of arrays or a dict of arrays."""
    # A 262144-element FP64 field occupies 2 MiB. For these small
    # independent solves the full workspace is modest and row splitting
    # just repeats each kernel launch. Keep the requested split for KPP,
    # which has level reductions, and for large ocean grids.
    # Under GPUWM_OCEAN_FAST_CUDA=1 the fused column kernels tile internally with bounded
    # scratch and write straight into the final output, so no row blocks are needed.
    if (_use_cuda_column(_xp, kwargs.get("_fused_default", False))
            and getattr(fn, "_cuda_fused_column", False) and kwargs.get("_allow_cuda_fused", True)):
        return fn(*args, **kwargs)
    if (nchunks <= 1 or
            (_xp.__name__ == "cupy" and fn in (thomas, implicit_diffusion)
             and args and args[0].size <= 262144)):
        return fn(*args, **kwargs)
    edges = [round(ny * i / nchunks) for i in range(nchunks + 1)]

    def cut(a, j0, j1):
        nd = getattr(a, "ndim", None)
        if isinstance(nd, int) and nd >= 2 and a.shape[-2] == ny:
            return a[..., j0:j1, :]
        return a

    # each block's results are copied into the whole arrays at once and dropped, so the
    # blocks' results and the joined arrays are never held together (the same values as a
    # concatenation of the blocks)
    out = None
    for j0, j1 in zip(edges[:-1], edges[1:]):
        if j1 <= j0:
            continue
        part = fn(*[cut(a, j0, j1) for a in args], **{k: cut(v, j0, j1) for k, v in kwargs.items()})
        items = part.items() if isinstance(part, dict) else enumerate(part if isinstance(part, tuple) else (part,))
        if out is None:
            out = {k: _xp.empty(v.shape[:-2] + (ny,) + v.shape[-1:], dtype=v.dtype) for k, v in items}
            items = part.items() if isinstance(part, dict) else enumerate(
                part if isinstance(part, tuple) else (part,))
        for k, v in items:
            out[k][..., j0:j1, :] = v
        kind = dict if isinstance(part, dict) else (tuple if isinstance(part, tuple) else None)
        del part, items
    if kind is dict:
        return out
    if kind is tuple:
        return tuple(out[i] for i in range(len(out)))
    return out[0]


implicit_diffusion._cuda_fused_column = True

__all__ = ["by_rows", "implicit_diffusion", "thomas"]
