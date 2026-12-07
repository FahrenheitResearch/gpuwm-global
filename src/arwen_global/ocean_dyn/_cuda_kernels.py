"""Fused CUDA kernels and CUDA-Graph-captured subcycle runners for
``arwen_global.ocean_dyn.OceanModel``.

All kernels compile with ``--fmad=false`` to preserve exact IEEE-754 rounding
order and FP64 conservation residuals (< 1e-13) on Blackwell ``sm_120`` /
``sm_103`` and older CUDA architectures. Never imported on CPU (NumPy) paths.
"""
from __future__ import annotations

from functools import lru_cache
import math
import os
import threading

import numpy as np

from .column import _TILE_COLS_MAX, _get_scratch
from .grid import GRAVITY, RHO0


def fast_cuda_enabled(xp, default: bool = False) -> bool:
    from .fast_switches import fast_cuda_on

    return xp.__name__ == "cupy" and fast_cuda_on(default=default)


def _stream_key(cp) -> tuple[int, int, int]:
    dev = int(cp.cuda.Device().id)
    ptr = int(cp.cuda.get_current_stream().ptr)
    # Per-thread default stream (PTDS) uses sentinel handle 2 on every thread
    tid = threading.get_ident() if ptr == 2 else 0
    return (dev, ptr, tid)


# ---------------------------------------------------------------------------
# 1. Fused GM (Ferrari et al. 2010) kernel: gradient + wave speed + Thomas +
#    slope clip + FP64 streamfunction difference in one launch per direction.
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2)
def _gm_kernel(is_x: bool):
    import cupy as cp

    name = "gm_fused_x" if is_x else "gm_fused_y"
    nb_expr = (
        "int nb_j = j; int nb_i = (i + 1 < nx) ? (i + 1) : 0;"
        if is_x
        else (
            "int nb_j = (j + 1 < ny) ? (j + 1) : (tripolar ? (ny - 1) : -1);"
            "int nb_i = (j + 1 < ny) ? i : (tripolar ? (nx - 1 - i) : 0);"
        )
    )
    code = f"""
    extern "C" __global__ void {name}(
        const double* __restrict__ r_t,
        const double* __restrict__ r_s,
        const double* __restrict__ theta,
        const double* __restrict__ salt,
        const double* __restrict__ n2,
        const double* __restrict__ hf64,
        const unsigned char* __restrict__ fmask,
        const float* __restrict__ dist,
        float* __restrict__ cp_buf,
        float* __restrict__ dp_buf,
        double* __restrict__ out,
        int nz, int ny, int nx, int tripolar,
        long long col_off, long long tile_cols,
        float rhs_scale, float psi_lim
    ) {{
        long long lc = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (lc >= tile_cols) return;
        long long ncols = (long long)ny * nx;
        long long col = col_off + lc;
        if (col >= ncols) return;

        int j = (int)(col / nx);
        int i = (int)(col - (long long)j * nx);
        {nb_expr}
        long long nb_col = (nb_j >= 0) ? ((long long)nb_j * nx + nb_i) : -1;
        float inv_d = dist[col];

        // Pass 1: accumulate wave speed c = clip(sum(sqrt(n2f)*ds)/pi, 0.1, 3.0)
        float c_sum = 0.0f;
        for (int k = 0; k < nz; ++k) {{
            int has_b = (k + 1 < nz) && (fmask[(long long)(k + 1) * ncols + col] != 0);
            if (has_b) {{
                long long idx = (long long)k * ncols + col;
                double n2_a = n2[idx];
                double n2_b = (nb_col >= 0) ? n2[(long long)k * ncols + nb_col] : 0.0;
                double n2_avg = 0.5 * (n2_a + n2_b);
                float n2f = (n2_avg < 0.0) ? 0.0f : (float)n2_avg;
                float h0 = (float)hf64[idx];
                float h1 = (float)hf64[idx + ncols];
                float ds = 0.5f * (h0 + h1);
                c_sum = c_sum + sqrtf(n2f) * ds;
            }}
        }}
        float c = c_sum / 3.14159265358979323846f;
        if (c < 0.1f) c = 0.1f;
        if (c > 3.0f) c = 3.0f;
        float c2 = c * c;

        // Helper lambda-equivalent: compute drho at level k
        // Pass 2: assemble FP32 tridiagonal system & run Thomas forward sweep
        float cp_prev = 0.0f;
        float dp_prev = 0.0f;

        // Precompute drho[0]
        float drho_cur = 0.0f;
        if (fmask[col] != 0) {{
            double rt_b = (nb_col >= 0) ? r_t[nb_col] : 0.0;
            double rs_b = (nb_col >= 0) ? r_s[nb_col] : 0.0;
            double th_b = (nb_col >= 0) ? theta[nb_col] : 0.0;
            double sa_b = (nb_col >= 0) ? salt[nb_col] : 0.0;
            float rt_f = (float)(0.5 * (r_t[col] + rt_b));
            float rs_f = (float)(0.5 * (r_s[col] + rs_b));
            float dth_f = (float)(th_b - theta[col]);
            float dsa_f = (float)(sa_b - salt[col]);
            drho_cur = (rt_f * dth_f + rs_f * dsa_f) / inv_d;
        }}

        for (int k = 0; k < nz; ++k) {{
            long long idx = (long long)k * ncols + col;
            int fm = fmask[idx] != 0;
            int fb = (k + 1 < nz) && (fmask[idx + ncols] != 0);

            float drho_nxt = drho_cur;
            if (k + 1 < nz) {{
                long long idx1 = idx + ncols;
                if (fmask[idx1] != 0) {{
                    long long nb1 = (nb_col >= 0) ? ((long long)(k + 1) * ncols + nb_col) : -1;
                    double rt_b = (nb1 >= 0) ? r_t[nb1] : 0.0;
                    double rs_b = (nb1 >= 0) ? r_s[nb1] : 0.0;
                    double th_b = (nb1 >= 0) ? theta[nb1] : 0.0;
                    double sa_b = (nb1 >= 0) ? salt[nb1] : 0.0;
                    float rt_f = (float)(0.5 * (r_t[idx1] + rt_b));
                    float rs_f = (float)(0.5 * (r_s[idx1] + rs_b));
                    float dth_f = (float)(th_b - theta[idx1]);
                    float dsa_f = (float)(sa_b - salt[idx1]);
                    drho_nxt = (rt_f * dth_f + rs_f * dsa_f) / inv_d;
                }} else {{
                    drho_nxt = 0.0f;
                }}
            }}

            float ak = 0.0f, bk = 1.0f, ck = 0.0f, rhsk = 0.0f;
            if (fb) {{
                double n2_a = n2[idx];
                double n2_b = (nb_col >= 0) ? n2[(long long)k * ncols + nb_col] : 0.0;
                double n2_avg = 0.5 * (n2_a + n2_b);
                float n2f = (n2_avg < 0.0) ? 0.0f : (float)n2_avg;
                float h0 = (float)hf64[idx];
                float h1 = (float)hf64[idx + ncols];
                float ds = 0.5f * (h0 + h1);
                float h0_s = fm ? h0 : 1.0f;
                float a_raw = c2 / (h0_s * ds);
                ck = c2 / (h1 * ds);
                bk = -a_raw - ck - n2f;
                ak = (k == 0) ? 0.0f : a_raw;
                rhsk = rhs_scale * (drho_cur + drho_nxt);
            }}

            if (k == 0) {{
                cp_prev = ck / bk;
                dp_prev = rhsk / bk;
            }} else {{
                float m = bk - ak * cp_prev;
                cp_prev = ck / m;
                dp_prev = (rhsk - ak * dp_prev) / m;
            }}
            cp_buf[(long long)k * tile_cols + lc] = cp_prev;
            dp_buf[(long long)k * tile_cols + lc] = dp_prev;

            drho_cur = drho_nxt;
        }}

        // Pass 3: Thomas back-substitution + clip + FP64 streamfunction diff
        float x_next = dp_prev;
        // Write clipped psi (FP32) into dp_buf so we can take psi_top - psi in FP64
        for (int k = nz - 1; k >= 0; --k) {{
            if (k < nz - 1) {{
                x_next = dp_buf[(long long)k * tile_cols + lc]
                       - cp_buf[(long long)k * tile_cols + lc] * x_next;
            }}
            int fb = (k + 1 < nz) && (fmask[(long long)(k + 1) * ncols + col] != 0);
            float clipped = x_next;
            if (clipped < -psi_lim) clipped = -psi_lim;
            if (clipped > psi_lim) clipped = psi_lim;
            dp_buf[(long long)k * tile_cols + lc] = fb ? clipped : 0.0f;
        }}
        for (int k = 0; k < nz; ++k) {{
            long long idx = (long long)k * ncols + col;
            if (fmask[idx] != 0) {{
                double psi_top = (k == 0) ? 0.0 : (double)dp_buf[(long long)(k - 1) * tile_cols + lc];
                double psi_bot = (double)dp_buf[(long long)k * tile_cols + lc];
                out[idx] = psi_top - psi_bot;
            }} else {{
                out[idx] = 0.0;
            }}
        }}
    }}
    """
    return cp.RawKernel(code, name, options=("--fmad=false",))


def gm_cuda(r_t, r_s, theta, salt, n2, hf64, fmask, dist_f32, direction: str,
            tripolar: bool, gm_kappa: float, gm_slope_max: float, cp):
    nz, ny, nx = theta.shape
    ncols = ny * nx
    is_x = (direction == "x")
    dist_2d = cp.ascontiguousarray(cp.broadcast_to(dist_f32, (ny, nx)), dtype=cp.float32)
    fmask_u8 = cp.ascontiguousarray(fmask.astype(cp.uint8))
    out = cp.empty((nz, ny, nx), dtype=cp.float64, order="C")
    if ncols == 0:
        return out
    tile = min(ncols, _TILE_COLS_MAX)
    # Two FP32 scratch buffers (cp_buf, dp_buf); reuse thread-local scratch for cp_buf
    cp_buf = _get_scratch(cp, np.dtype(np.float32).str, nz, tile)
    dp_buf = cp.empty((nz, tile), dtype=cp.float32, order="C")
    kern = _gm_kernel(is_x)
    rhs_scale = np.float32(0.5 * gm_kappa * GRAVITY / RHO0)
    psi_lim = np.float32(gm_kappa * gm_slope_max)
    threads = 256
    for off in range(0, ncols, tile):
        cur = min(tile, ncols - off)
        blocks = (cur + threads - 1) // threads
        kern(
            (blocks,), (threads,),
            (cp.ascontiguousarray(r_t, dtype=cp.float64),
             cp.ascontiguousarray(r_s, dtype=cp.float64),
             cp.ascontiguousarray(theta, dtype=cp.float64),
             cp.ascontiguousarray(salt, dtype=cp.float64),
             cp.ascontiguousarray(n2, dtype=cp.float64),
             cp.ascontiguousarray(hf64, dtype=cp.float64),
             fmask_u8, dist_2d, cp_buf, dp_buf, out,
             np.int32(nz), np.int32(ny), np.int32(nx), np.int32(1 if tripolar else 0),
             np.int64(off), np.int64(cur), rhs_scale, psi_lim),
        )
    return out


# ---------------------------------------------------------------------------
# 2. Fused CUDA Vertical Continuity & Implicit-Vertical Split Kernel
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _vertical_continuity_kernel():
    import cupy as cp

    code = r"""
    extern "C" __global__ void vertical_continuity_col(
        const double* __restrict__ Tx,
        const double* __restrict__ Ty,
        const double* __restrict__ h,
        const double* __restrict__ h_new,
        const double* __restrict__ area,
        const unsigned char* __restrict__ tm,
        float* __restrict__ w_store,
        double* __restrict__ w_imp,
        double* __restrict__ Tz,
        double* __restrict__ vol_res,
        double* __restrict__ cour_max_col,
        int nz, int ny, int nx,
        double dt, double cfl_max, int tracer_advection
    ) {
        long long col = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        long long ncols = (long long)ny * nx;
        if (col >= ncols) return;

        int j = (int)(col / nx);
        int i = (int)(col - (long long)j * nx);
        int im = (i == 0) ? (nx - 1) : (i - 1);
        long long w_col = (long long)j * nx + im;
        long long s_col = (j > 0) ? ((long long)(j - 1) * nx + i) : -1;
        double a_cell = area[col];

        double acc = 0.0;
        double c_max = 0.0;
        for (int k = nz - 1; k >= 0; --k) {
            long long idx = (long long)k * ncols + col;
            double wb_k = acc;
            w_store[idx] = (float)wb_k;

            double hn_k = h_new[idx];
            double hn_below = (k + 1 < nz) ? h_new[idx + ncols] : 0.0;
            double thin = (hn_k < hn_below) ? hn_k : hn_below;
            if (thin < 1.0e-6) thin = 1.0e-6;
            double cour = fabs(wb_k) * dt / thin;
            if (cour > c_max || isnan(cour)) c_max = cour;

            double frac = (cour > cfl_max) ? (cfl_max / ((cour > 1.0e-30) ? cour : 1.0e-30)) : 1.0;
            w_imp[idx] = tracer_advection ? (wb_k * (1.0 - frac)) : 0.0;
            Tz[idx] = wb_k * frac * a_cell;

            if (tm[idx] != 0) {
                double tx_e = Tx[idx];
                double tx_w = Tx[(long long)k * ncols + w_col];
                double ty_n = Ty[idx];
                double ty_s = (s_col >= 0) ? Ty[(long long)k * ncols + s_col] : 0.0;
                double divh = (tx_e - tx_w + ty_n - ty_s) / a_cell;
                double dh = (hn_k - h[idx]) / dt;
                acc = acc - divh - dh;
            } else {
                acc = 0.0;
            }
        }
        vol_res[col] = acc;
        cour_max_col[col] = c_max;
    }
    """
    return cp.RawKernel(code, "vertical_continuity_col", options=("--fmad=false",))


def vertical_continuity_cuda(Tx, Ty, h, h_new, area, tm, dt: float,
                             cfl_max: float, tracer_advection: bool, cp):
    nz, ny, nx = h.shape
    ncols = ny * nx
    area_2d = cp.ascontiguousarray(cp.broadcast_to(area, (ny, nx)), dtype=cp.float64)
    tm_u8 = cp.ascontiguousarray(tm.astype(cp.uint8))
    w_store = cp.empty((nz, ny, nx), dtype=cp.float32)
    w_imp = cp.empty((nz, ny, nx), dtype=cp.float64)
    Tz = cp.empty((nz, ny, nx), dtype=cp.float64)
    vol_res = cp.empty((ny, nx), dtype=cp.float64)
    cour_max_col = cp.empty((ny, nx), dtype=cp.float64)
    if ncols > 0:
        threads = 256
        blocks = (ncols + threads - 1) // threads
        _vertical_continuity_kernel()(
            (blocks,), (threads,),
            (cp.ascontiguousarray(Tx, dtype=cp.float64),
             cp.ascontiguousarray(Ty, dtype=cp.float64),
             cp.ascontiguousarray(h, dtype=cp.float64),
             cp.ascontiguousarray(h_new, dtype=cp.float64),
             area_2d, tm_u8,
             w_store, w_imp, Tz, vol_res, cour_max_col,
             np.int32(nz), np.int32(ny), np.int32(nx),
             np.float64(dt), np.float64(cfl_max), np.int32(1 if tracer_advection else 0)),
        )
    return w_store, w_imp, Tz, vol_res, cour_max_col.max()


# ---------------------------------------------------------------------------
# 3. Fused FP64 Barotropic Substeps + CUDA Graph Capture (Exact Alternating
#    U/V & Exact Murray (1996) Tripolar North-Fold V Projection)
# ---------------------------------------------------------------------------

_BT_KERNELS_SRC = r"""
extern "C" __global__ void bt_eta_ep(
    const double* __restrict__ U,
    const double* __restrict__ V,
    const double* __restrict__ em,
    const double* __restrict__ dyu,
    const double* __restrict__ dxv,
    const double* __restrict__ area,
    const unsigned char* __restrict__ wet,
    double* __restrict__ Usum,
    double* __restrict__ Vsum,
    double* __restrict__ en_out,
    double* __restrict__ ep_out,
    int ny, int nx, double dtb, double bebt
) {
    long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    long long total = (long long)ny * nx;
    if (idx >= total) return;
    long long j = idx / nx;
    long long i = idx - j * nx;
    long long im = (i == 0) ? (nx - 1) : (i - 1);

    double u_c = U[idx];
    double v_c = V[idx];
    Usum[idx] = Usum[idx] + u_c;
    Vsum[idx] = Vsum[idx] + v_c;

    if (wet[idx] != 0) {
        long long w_idx = j * nx + im;
        double uf_e = u_c * dyu[idx];
        double uf_w = U[w_idx] * dyu[w_idx];
        double vf_n = v_c * dxv[idx];
        long long s_idx = (j - 1) * nx + i;
        double vf_s = (j > 0) ? (V[s_idx] * dxv[s_idx]) : 0.0;
        double div = (uf_e - uf_w + vf_n - vf_s) / area[idx];
        double em_c = em[idx];
        double en = em_c - dtb * div;
        en_out[idx] = en;
        ep_out[idx] = en + bebt * (en - em_c);
    } else {
        en_out[idx] = 0.0;
        ep_out[idx] = 0.0;
    }
}

extern "C" __global__ void bt_update_u(
    const double* __restrict__ U_in,
    const double* __restrict__ V,
    const double* __restrict__ ep,
    const double* __restrict__ Du,
    const double* __restrict__ q_bt,
    const double* __restrict__ GU,
    const double* __restrict__ dxu,
    const unsigned char* __restrict__ umb,
    double* __restrict__ U_out,
    int ny, int nx, double dtb, double gravity
) {
    long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    long long total = (long long)ny * nx;
    if (idx >= total) return;
    if (umb[idx] == 0) {
        U_out[idx] = 0.0;
        return;
    }
    long long j = idx / nx;
    long long i = idx - j * nx;
    long long ip = (i == nx - 1) ? 0 : (i + 1);

    double ep_e = ep[j * nx + ip];
    double pgf = -gravity * Du[idx] * (ep_e - ep[idx]) / dxu[idx];

    double v_00 = V[idx];
    double v_01 = V[j * nx + ip];
    double q_s = (j > 0) ? q_bt[(j - 1) * nx + i] : 0.0;
    double v_10 = (j > 0) ? V[(j - 1) * nx + i] : 0.0;
    double v_11 = (j > 0) ? V[(j - 1) * nx + ip] : 0.0;
    double vbar = 0.5 * ((q_bt[idx] * 0.5) * (v_00 + v_01) + (q_s * 0.5) * (v_10 + v_11)) * Du[idx];

    U_out[idx] = U_in[idx] + dtb * (pgf + vbar + GU[idx]);
}

extern "C" __global__ void bt_update_v(
    const double* __restrict__ V_in,
    const double* __restrict__ U,
    const double* __restrict__ ep,
    const double* __restrict__ Dv,
    const double* __restrict__ q_bt,
    const double* __restrict__ GV,
    const double* __restrict__ dyv,
    const unsigned char* __restrict__ vmb,
    double* __restrict__ V_out,
    int ny, int nx, int tripolar, double dtb, double gravity
) {
    long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    long long total = (long long)ny * nx;
    if (idx >= total) return;
    if (vmb[idx] == 0) {
        V_out[idx] = 0.0;
        return;
    }
    long long j = idx / nx;
    long long i = idx - j * nx;
    long long im = (i == 0) ? (nx - 1) : (i - 1);

    double ep_n;
    if (j + 1 < ny) {
        ep_n = ep[(j + 1) * nx + i];
    } else if (tripolar) {
        ep_n = ep[(long long)(ny - 1) * nx + (nx - 1 - i)];
    } else {
        ep_n = 0.0;
    }
    double pgf = -gravity * Dv[idx] * (ep_n - ep[idx]) / dyv[idx];

    double u_c = U[idx];
    double u_w = U[j * nx + im];
    double u_n, u_wn;
    if (j + 1 < ny) {
        u_n = U[(j + 1) * nx + i];
        u_wn = U[(j + 1) * nx + im];
    } else if (tripolar) {
        long long pi = (nx - 2 - i + nx) % nx;
        long long pm = (nx - 2 - im + nx) % nx;
        long long top = (long long)(ny - 1) * nx;
        u_n = -U[top + pi];
        u_wn = -U[top + pm];
    } else {
        u_n = 0.0;
        u_wn = 0.0;
    }
    double q_w = q_bt[j * nx + im];
    double ubar = 0.5 * ((q_bt[idx] * 0.5) * (u_c + u_n) + (q_w * 0.5) * (u_w + u_wn)) * Dv[idx];

    V_out[idx] = V_in[idx] + dtb * (pgf - ubar + GV[idx]);
}

extern "C" __global__ void bt_fold_v(double* __restrict__ V, int ny, int nx) {
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= nx) return;
    long long ip = (long long)nx - 1 - i;
    long long base = (long long)(ny - 1) * nx;
    if (i < ip) {
        double vi = V[base + i];
        double vip = V[base + ip];
        V[base + i] = 0.5 * (vi - vip);
        V[base + ip] = 0.5 * (vip - vi);
    } else if (i == ip) {
        double vi = V[base + i];
        V[base + i] = 0.5 * (vi - vi);
    }
}
"""


@lru_cache(maxsize=1)
def _bt_kernels():
    import cupy as cp

    mod = cp.RawModule(code=_BT_KERNELS_SRC, options=("--fmad=false",))
    return (
        mod.get_function("bt_eta_ep"),
        mod.get_function("bt_update_u"),
        mod.get_function("bt_update_v"),
        mod.get_function("bt_fold_v"),
    )


class BarotropicGraphRunner:
    """Per-stream / per-config FP64 barotropic subcycle runner with CUDA Graph
    capture. Each ``(device, stream, M, dt, bebt)`` entry owns independent
    device staging buffers and a serialization lock, preventing cross-stream
    overwrites and stale captured parameters."""

    def __init__(self, grid, g_dev: dict, tripolar: bool, dt: float, M: int, bebt: float, cp):
        self.ny = int(grid.ny)
        self.nx = int(grid.nx)
        self.tripolar = bool(tripolar)
        self.default_M = int(M)
        self.default_dt = float(dt)
        self.default_bebt = float(bebt)
        self.cp = cp
        self.device_id = int(cp.cuda.Device().id)
        self._lock = threading.Lock()
        self._entries: dict[tuple, dict] = {}

        def _c2(a):
            return cp.ascontiguousarray(cp.broadcast_to(a, (self.ny, self.nx)), dtype=cp.float64)

        self.dyu = _c2(g_dev["dyu"])
        self.dxv = _c2(g_dev["dxv"])
        self.dxu = _c2(g_dev["dxu"])
        self.dyv = _c2(g_dev["dyv"])
        self.area = _c2(g_dev["area"])
        self.wet_u8 = cp.ascontiguousarray(cp.broadcast_to(g_dev["wet"], (self.ny, self.nx)).astype(cp.uint8))
        self.umb_u8 = cp.ascontiguousarray((g_dev["Hu"] > 0).astype(cp.uint8))
        self.vmb_u8 = cp.ascontiguousarray((g_dev["Hv"] > 0).astype(cp.uint8))
        # Record event so nonblocking streams see completed static uploads before reading them.
        self._static_ready = cp.cuda.Event()
        self._static_ready.record(cp.cuda.get_current_stream())

    def _launch_sequence(self, ws: dict, M: int, dtb_f: float, bebt_f: float):
        k_eta, k_u, k_v, k_fold = _bt_kernels()
        ny, nx = self.ny, self.nx
        threads = 256
        blocks = (ny * nx + threads - 1) // threads
        blocks_x = (nx + threads - 1) // threads
        trip_i = np.int32(1 if self.tripolar else 0)
        dtb = np.float64(dtb_f)
        bebt = np.float64(bebt_f)
        grav = np.float64(GRAVITY)

        U_cur, U_nxt = ws["U_a"], ws["U_b"]
        V_cur, V_nxt = ws["V_a"], ws["V_b"]
        em_cur, em_nxt = ws["em_a"], ws["em_b"]

        for m in range(M):
            k_eta(
                (blocks,), (threads,),
                (U_cur, V_cur, em_cur, self.dyu, self.dxv, self.area, self.wet_u8,
                 ws["Usum"], ws["Vsum"], em_nxt, ws["ep"],
                 np.int32(ny), np.int32(nx), dtb, bebt),
            )
            if m % 2 == 0:
                k_u(
                    (blocks,), (threads,),
                    (U_cur, V_cur, ws["ep"], ws["Du"], ws["q_bt"], ws["GU"], self.dxu,
                     self.umb_u8, U_nxt, np.int32(ny), np.int32(nx), dtb, grav),
                )
                k_v(
                    (blocks,), (threads,),
                    (V_cur, U_nxt, ws["ep"], ws["Dv"], ws["q_bt"], ws["GV"], self.dyv,
                     self.vmb_u8, V_nxt, np.int32(ny), np.int32(nx), trip_i, dtb, grav),
                )
                if self.tripolar:
                    k_fold((blocks_x,), (threads,), (V_nxt, np.int32(ny), np.int32(nx)))
            else:
                k_v(
                    (blocks,), (threads,),
                    (V_cur, U_cur, ws["ep"], ws["Dv"], ws["q_bt"], ws["GV"], self.dyv,
                     self.vmb_u8, V_nxt, np.int32(ny), np.int32(nx), trip_i, dtb, grav),
                )
                if self.tripolar:
                    k_fold((blocks_x,), (threads,), (V_nxt, np.int32(ny), np.int32(nx)))
                k_u(
                    (blocks,), (threads,),
                    (U_cur, V_nxt, ws["ep"], ws["Du"], ws["q_bt"], ws["GU"], self.dxu,
                     self.umb_u8, U_nxt, np.int32(ny), np.int32(nx), dtb, grav),
                )
            U_cur, U_nxt = U_nxt, U_cur
            V_cur, V_nxt = V_nxt, V_cur
            em_cur, em_nxt = em_nxt, em_cur

    def _get_entry(self, M: int, dt: float, bebt: float) -> dict:
        cp = self.cp
        if int(cp.cuda.Device().id) != self.device_id:
            raise RuntimeError(
                f"BarotropicGraphRunner bound to device {self.device_id}, got {int(cp.cuda.Device().id)}"
            )
        skey = _stream_key(cp)
        key = (skey, int(M), float(dt), float(bebt))
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                return entry

        shape = (self.ny, self.nx)
        ws = {
            name: cp.empty(shape, dtype=cp.float64, order="C")
            for name in ("U_a", "U_b", "V_a", "V_b", "em_a", "em_b", "ep",
                         "Usum", "Vsum", "Du", "Dv", "q_bt", "GU", "GV")
        }
        dtb_f = float(dt) / float(M)
        graph = None
        if os.environ.get("GPUWM_OCEAN_CUDA_GRAPH", "1") != "0":
            _bt_kernels()
            cap_stream = cp.cuda.Stream(non_blocking=True)
            capturing = False
            try:
                with cap_stream:
                    cap_stream.begin_capture()
                    capturing = True
                    self._launch_sequence(ws, int(M), dtb_f, float(bebt))
                    graph = cap_stream.end_capture()
                    capturing = False
                cap_stream.synchronize()
            except cp.cuda.runtime.CUDARuntimeError as exc:
                # Only fall back on recognized stream-capture unsupported/invalidated errors
                if getattr(exc, "status", None) not in {801, 900, 901, 902, 903, 904, 905, 906, 907, 908}:
                    raise
                graph = None
            finally:
                if capturing:
                    try:
                        cap_stream.end_capture()
                    except Exception:
                        pass

        entry = {
            "ws": ws,
            "graph": graph,
            "lock": threading.Lock(),
            "M": int(M),
            "dtb": dtb_f,
            "bebt": float(bebt),
            "final_is_b": (int(M) % 2 == 1),
        }
        with self._lock:
            if len(self._entries) > 16:
                self._entries.clear()
            self._entries[key] = entry
        return entry

    def run(self, U0, V0, eta, Du, Dv, q_bt, GU, GV, *, M: int | None = None,
            dt: float | None = None, bebt: float | None = None):
        cp = self.cp
        use_M = self.default_M if M is None else int(M)
        use_dt = self.default_dt if dt is None else float(dt)
        use_bebt = self.default_bebt if bebt is None else float(bebt)
        entry = self._get_entry(use_M, use_dt, use_bebt)
        cur_stream = cp.cuda.get_current_stream()
        cur_stream.wait_event(self._static_ready)
        ws = entry["ws"]
        with entry["lock"]:
            cp.copyto(ws["U_a"], cp.ascontiguousarray(U0, dtype=cp.float64))
            cp.copyto(ws["V_a"], cp.ascontiguousarray(V0, dtype=cp.float64))
            cp.copyto(ws["em_a"], cp.ascontiguousarray(eta, dtype=cp.float64))
            cp.copyto(ws["Du"], cp.ascontiguousarray(Du, dtype=cp.float64))
            cp.copyto(ws["Dv"], cp.ascontiguousarray(Dv, dtype=cp.float64))
            cp.copyto(ws["q_bt"], cp.ascontiguousarray(q_bt, dtype=cp.float64))
            cp.copyto(ws["GU"], cp.ascontiguousarray(GU, dtype=cp.float64))
            cp.copyto(ws["GV"], cp.ascontiguousarray(GV, dtype=cp.float64))
            ws["Usum"].fill(0.0)
            ws["Vsum"].fill(0.0)

            if entry["graph"] is not None:
                entry["graph"].launch(cur_stream)
            else:
                self._launch_sequence(ws, entry["M"], entry["dtb"], entry["bebt"])

            U_out = cp.array(ws["U_b"] if entry["final_is_b"] else ws["U_a"], dtype=cp.float64, order="C", copy=True)
            V_out = cp.array(ws["V_b"] if entry["final_is_b"] else ws["V_a"], dtype=cp.float64, order="C", copy=True)
            Usum_out = cp.array(ws["Usum"], dtype=cp.float64, order="C", copy=True)
            Vsum_out = cp.array(ws["Vsum"], dtype=cp.float64, order="C", copy=True)
        return U_out, V_out, Usum_out, Vsum_out


# ---------------------------------------------------------------------------
# 4. Fused Wright (1997) EOS Density + Analytic Derivatives Kernel (FP64)
# ---------------------------------------------------------------------------

_EOS_SRC = r"""
extern "C" __global__ void eos_wright_derivs(
    const double* __restrict__ t_c,
    const double* __restrict__ s,
    const double* __restrict__ p_pa,
    double* __restrict__ rho_out,
    double* __restrict__ drho_dt_out,
    double* __restrict__ drho_ds_out,
    int nz, long long ncols, int p_is_1d
) {
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)nz * ncols;
    if (gid >= total) return;
    int k = (int)(gid / ncols);
    double tc = t_c[gid];
    double sa = s[gid];
    double p = p_is_1d ? p_pa[k] : p_pa[gid];

    const double A0 = 7.057924e-4, A1 = 3.480336e-7, A2 = -1.112733e-7;
    const double B0 = 5.790749e8, B1 = 3.516535e6, B2 = -4.002714e4, B3 = 2.084372e2, B4 = 5.944068e5, B5 = -9.643486e3;
    const double C0 = 1.704853e5, C1 = 7.904722e2, C2 = -7.984422, C3 = 5.140652e-2, C4 = -2.302158e2, C5 = -3.079464;

    double alpha0 = A0 + A1 * tc + A2 * sa;
    double p0 = B0 + tc * (B1 + tc * (B2 + B3 * tc)) + sa * (B4 + B5 * tc);
    double lam = C0 + tc * (C1 + tc * (C2 + C3 * tc)) + sa * (C4 + C5 * tc);
    double pp = p + p0;
    double den = lam + alpha0 * pp;
    double rho = pp / den;
    double p0_t = B1 + tc * (2.0 * B2 + 3.0 * B3 * tc) + B5 * sa;
    double p0_s = B4 + B5 * tc;
    double lam_t = C1 + tc * (2.0 * C2 + 3.0 * C3 * tc) + C5 * sa;
    double lam_s = C4 + C5 * tc;
    double den_t = lam_t + A1 * pp + alpha0 * p0_t;
    double den_s = lam_s + A2 * pp + alpha0 * p0_s;
    double inv2 = 1.0 / (den * den);

    rho_out[gid] = rho;
    drho_dt_out[gid] = (p0_t * den - pp * den_t) * inv2;
    drho_ds_out[gid] = (p0_s * den - pp * den_s) * inv2;
}
"""


@lru_cache(maxsize=1)
def _eos_kernel():
    import cupy as cp

    return cp.RawKernel(_EOS_SRC, "eos_wright_derivs", options=("--fmad=false",))


def eos_density_derivatives_cuda(t_c, s, p_pa, cp):
    t_c = cp.ascontiguousarray(t_c, dtype=cp.float64)
    s = cp.ascontiguousarray(cp.broadcast_to(s, t_c.shape), dtype=cp.float64)
    p_c = cp.ascontiguousarray(p_pa, dtype=cp.float64)
    shape = t_c.shape
    rho = cp.empty(shape, dtype=cp.float64, order="C")
    rt = cp.empty(shape, dtype=cp.float64, order="C")
    rs = cp.empty(shape, dtype=cp.float64, order="C")
    nz = int(shape[0]) if len(shape) > 0 else 0
    ncols = int(t_c.size // nz) if nz > 0 else 0
    p_is_1d = (p_c.size == nz)
    if not p_is_1d and p_c.shape != shape:
        p_c = cp.ascontiguousarray(cp.broadcast_to(p_c, shape), dtype=cp.float64)
    total = nz * ncols
    if total > 0:
        threads = 256
        blocks = (total + threads - 1) // threads
        _eos_kernel()(
            (blocks,), (threads,),
            (t_c, s, p_c, rho, rt, rs, np.int32(nz), np.int64(ncols), np.int32(1 if p_is_1d else 0)),
        )
    return rho, rt, rs


# ---------------------------------------------------------------------------
# 5. Fused 3D Conservative Flux-Limited (MC) Tracer Advection (theta + salt)
#    and Fused Horizontal Diffusion Kernels (FP64 conservation, zero roll)
# ---------------------------------------------------------------------------

_ADVECT_HDIFF_SRC = r"""
__device__ __forceinline__ float mc_lim_f32(float r) {
    float a = 2.0f * r;
    float b = 0.5f * (1.0f + r);
    float m = (a < b) ? a : b;
    if (m > 2.0f) m = 2.0f;
    return (m > 0.0f) ? m : 0.0f;
}

__device__ __forceinline__ double face_mc_flux(
    double q_l, double q_r, double q_ll, double q_rr,
    int has_prev, int has_next, double T_face, double v_l, double v_r, double dt
) {
    int pos = (T_face >= 0.0);
    double up = pos ? q_l : q_r;
    double dn = pos ? q_r : q_l;
    double uu = pos ? (has_prev ? q_ll : q_l) : (has_next ? q_rr : q_r);
    double dd = dn - up;
    int nz_ = (fabs(dd) > 0.0);
    float r = (float)((up - uu) / (nz_ ? dd : 1.0));
    double vup = pos ? v_l : v_r;
    if (vup < 1.0e-30) vup = 1.0e-30;
    float c = (float)(fabs(T_face) * dt / vup);
    if (c > 1.0f) c = 1.0f;
    float lim = nz_ ? mc_lim_f32(r) : 0.0f;
    double corr = (double)(0.5f * (1.0f - c) * lim);
    double face = up + corr * dd;
    return T_face * face;
}

extern "C" __global__ void ocean_advect_flux_xy(
    const double* __restrict__ theta,
    const double* __restrict__ salt,
    const double* __restrict__ vol,
    const double* __restrict__ Tx,
    const double* __restrict__ Ty,
    const unsigned char* __restrict__ tm,
    const unsigned char* __restrict__ um,
    const unsigned char* __restrict__ vm,
    double* __restrict__ fx_th,
    double* __restrict__ fx_sa,
    double* __restrict__ fy_th,
    double* __restrict__ fy_sa,
    int nz, int ny, int nx, int tripolar, double dt
) {
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long plane = (long long)ny * nx;
    long long total = (long long)nz * plane;
    if (gid >= total) return;

    int k = (int)(gid / plane);
    long long rem = gid - (long long)k * plane;
    long long j = rem / nx;
    long long i = rem - j * nx;
    long long kbase = (long long)k * plane;

    long long im = (i == 0) ? ((long long)nx - 1) : (i - 1);
    long long ip = (i == (long long)nx - 1) ? 0 : (i + 1);
    long long ip2 = (ip == (long long)nx - 1) ? 0 : (ip + 1);

    double vc = (tm[gid] != 0) ? vol[gid] : 1.0e-30;
    double th_c = theta[gid];
    double sa_c = salt[gid];

    // X-face (U point)
    if (um[gid] != 0) {
        long long i_e = kbase + j * (long long)nx + ip;
        long long i_w = kbase + j * (long long)nx + im;
        long long i_e2 = kbase + j * (long long)nx + ip2;
        double ve = (tm[i_e] != 0) ? vol[i_e] : 1.0e-30;
        int has_w = (um[i_w] != 0);
        int has_e = (um[i_e] != 0);
        double tx = Tx[gid];
        fx_th[gid] = face_mc_flux(th_c, theta[i_e], theta[i_w], theta[i_e2], has_w, has_e, tx, vc, ve, dt);
        fx_sa[gid] = face_mc_flux(sa_c, salt[i_e], salt[i_w], salt[i_e2], has_w, has_e, tx, vc, ve, dt);
    } else {
        fx_th[gid] = 0.0;
        fx_sa[gid] = 0.0;
    }

    // Y-face (V point, exact tripolar north-fold stencil including nj2 & nj_vs)
    if (vm[gid] != 0) {
        long long i_n;
        double th_n, sa_n, vn;
        if (j + 1 < ny) {
            i_n = kbase + (j + 1) * (long long)nx + i;
            th_n = theta[i_n]; sa_n = salt[i_n];
            vn = (tm[i_n] != 0) ? vol[i_n] : 1.0e-30;
        } else if (tripolar) {
            i_n = kbase + (long long)(ny - 1) * nx + ((long long)nx - 1 - i);
            th_n = theta[i_n]; sa_n = salt[i_n];
            vn = (tm[i_n] != 0) ? vol[i_n] : 1.0e-30;
        } else {
            th_n = 0.0; sa_n = 0.0; vn = 1.0e-30;
        }
        int has_s = (j > 0) && (vm[kbase + (j - 1) * (long long)nx + i] != 0);
        double th_s = (j > 0) ? theta[kbase + (j - 1) * (long long)nx + i] : 0.0;
        double sa_s = (j > 0) ? salt[kbase + (j - 1) * (long long)nx + i] : 0.0;

        int has_n;
        double th_n2, sa_n2;
        if (j + 1 < ny) {
            has_n = (vm[kbase + (j + 1) * (long long)nx + i] != 0);
        } else if (tripolar) {
            has_n = (ny >= 2) && (vm[kbase + (long long)(ny - 2) * nx + ((long long)nx - 1 - i)] != 0);
        } else {
            has_n = 0;
        }
        if (j + 2 < ny) {
            long long i_n2 = kbase + (j + 2) * (long long)nx + i;
            th_n2 = theta[i_n2]; sa_n2 = salt[i_n2];
        } else if (tripolar) {
            if (j == ny - 2) {
                long long i_n2 = kbase + (long long)(ny - 1) * nx + ((long long)nx - 1 - i);
                th_n2 = theta[i_n2]; sa_n2 = salt[i_n2];
            } else {
                long long row_n2 = (ny >= 2) ? (long long)(ny - 2) : (long long)(ny - 1);
                long long i_n2 = kbase + row_n2 * nx + ((long long)nx - 1 - i);
                th_n2 = theta[i_n2];
                sa_n2 = salt[i_n2];
            }
        } else {
            th_n2 = 0.0; sa_n2 = 0.0;
        }

        double ty = Ty[gid];
        fy_th[gid] = face_mc_flux(th_c, th_n, th_s, th_n2, has_s, has_n, ty, vc, vn, dt);
        fy_sa[gid] = face_mc_flux(sa_c, sa_n, sa_s, sa_n2, has_s, has_n, ty, vc, vn, dt);
    } else {
        fy_th[gid] = 0.0;
        fy_sa[gid] = 0.0;
    }
}

extern "C" __global__ void ocean_fold_fy_pair(
    double* __restrict__ fy_th,
    double* __restrict__ fy_sa,
    int nz, int ny, int nx
) {
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)nz * nx;
    if (gid >= total) return;
    int k = (int)(gid / nx);
    long long i = gid - (long long)k * nx;
    long long ip = (long long)nx - 1 - i;
    long long base = ((long long)k * ny + (ny - 1)) * nx;
    if (i < ip) {
        double th_i = fy_th[base + i], th_ip = fy_th[base + ip];
        fy_th[base + i] = 0.5 * (th_i - th_ip);
        fy_th[base + ip] = 0.5 * (th_ip - th_i);
        double sa_i = fy_sa[base + i], sa_ip = fy_sa[base + ip];
        fy_sa[base + i] = 0.5 * (sa_i - sa_ip);
        fy_sa[base + ip] = 0.5 * (sa_ip - sa_i);
    } else if (i == ip) {
        double th_i = fy_th[base + i];
        double sa_i = fy_sa[base + i];
        fy_th[base + i] = 0.5 * (th_i - th_i);
        fy_sa[base + i] = 0.5 * (sa_i - sa_i);
    }
}

extern "C" __global__ void ocean_advect_z_update(
    const double* __restrict__ theta,
    const double* __restrict__ salt,
    const double* __restrict__ vol,
    const double* __restrict__ Tx,
    const double* __restrict__ Ty,
    const double* __restrict__ Tz,
    const double* __restrict__ fx_th,
    const double* __restrict__ fx_sa,
    const double* __restrict__ fy_th,
    const double* __restrict__ fy_sa,
    const unsigned char* __restrict__ tm,
    double* __restrict__ theta_out,
    double* __restrict__ salt_out,
    double* __restrict__ vol_out,
    int nz, int ny, int nx, double dt
) {
    long long col = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long plane = (long long)ny * nx;
    if (col >= plane) return;
    int j = (int)(col / nx);
    int i = (int)(col - (long long)j * nx);
    int im = (i == 0) ? (nx - 1) : (i - 1);
    long long w_col = (long long)j * nx + im;
    long long s_col = (j > 0) ? ((long long)(j - 1) * nx + i) : -1;

    double fz_th_above = 0.0, fz_sa_above = 0.0, tz_above = 0.0;
    for (int k = 0; k < nz; ++k) {
        long long idx = (long long)k * plane + col;
        int wet_k = (tm[idx] != 0);
        int wet_dn = (k + 1 < nz) && (tm[idx + plane] != 0);
        int face_z = wet_k && wet_dn;

        double tz_cur = -Tz[idx];
        double fz_th = 0.0, fz_sa = 0.0;
        if (face_z) {
            double v_k = vol[idx];
            double v_dn = vol[idx + plane];
            int has_above = (k > 0) && (tm[idx - plane] != 0) && wet_k;
            int has_dn2 = (k + 2 < nz) && wet_dn && (tm[idx + 2 * plane] != 0);
            double th_up = (k > 0) ? theta[idx - plane] : 0.0;
            double sa_up = (k > 0) ? salt[idx - plane] : 0.0;
            double th_dn2 = (k + 2 < nz) ? theta[idx + 2 * plane] : 0.0;
            double sa_dn2 = (k + 2 < nz) ? salt[idx + 2 * plane] : 0.0;
            fz_th = face_mc_flux(theta[idx], theta[idx + plane], th_up, th_dn2, has_above, has_dn2, tz_cur, v_k, v_dn, dt);
            fz_sa = face_mc_flux(salt[idx], salt[idx + plane], sa_up, sa_dn2, has_above, has_dn2, tz_cur, v_k, v_dn, dt);
        }

        if (wet_k) {
            long long idx_w = (long long)k * plane + w_col;
            long long idx_s = (s_col >= 0) ? ((long long)k * plane + s_col) : -1;
            double dv = (Tx[idx] - Tx[idx_w])
                      + (Ty[idx] - ((idx_s >= 0) ? Ty[idx_s] : 0.0))
                      + (tz_cur - tz_above);
            double v0 = vol[idx];
            double vn = v0 - dt * dv;
            double vn_safe = (vn != 0.0) ? vn : 1.0;
            double acc_th = (fx_th[idx] - fx_th[idx_w])
                          + (fy_th[idx] - ((idx_s >= 0) ? fy_th[idx_s] : 0.0))
                          + (fz_th - fz_th_above);
            double acc_sa = (fx_sa[idx] - fx_sa[idx_w])
                          + (fy_sa[idx] - ((idx_s >= 0) ? fy_sa[idx_s] : 0.0))
                          + (fz_sa - fz_sa_above);
            theta_out[idx] = (theta[idx] * v0 - dt * acc_th) / vn_safe;
            salt_out[idx] = (salt[idx] * v0 - dt * acc_sa) / vn_safe;
            vol_out[idx] = vn;
        } else {
            theta_out[idx] = 0.0;
            salt_out[idx] = 0.0;
            vol_out[idx] = 0.0;
        }
        fz_th_above = fz_th;
        fz_sa_above = fz_sa;
        tz_above = tz_cur;
    }
}

extern "C" __global__ void ocean_hdiff_update(
    const double* __restrict__ theta_in,
    const double* __restrict__ salt_in,
    const double* __restrict__ vol_a,
    const double* __restrict__ fx_th,
    const double* __restrict__ fx_sa,
    const double* __restrict__ fy_th,
    const double* __restrict__ fy_sa,
    const unsigned char* __restrict__ tm,
    double* __restrict__ theta_out,
    double* __restrict__ salt_out,
    int nz, int ny, int nx, double dt
) {
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long plane = (long long)ny * nx;
    long long total = (long long)nz * plane;
    if (gid >= total) return;
    if (tm[gid] == 0) {
        theta_out[gid] = 0.0;
        salt_out[gid] = 0.0;
        return;
    }
    int k = (int)(gid / plane);
    long long rem = gid - (long long)k * plane;
    long long j = rem / nx;
    long long i = rem - j * nx;
    long long im = (i == 0) ? ((long long)nx - 1) : (i - 1);
    long long kbase = (long long)k * plane;
    long long idx_w = kbase + j * (long long)nx + im;
    long long idx_s = (j > 0) ? (kbase + (j - 1) * (long long)nx + i) : -1;

    double va = vol_a[gid];
    double d_th = -dt * (fx_th[gid] - fx_th[idx_w] + fy_th[gid] - ((idx_s >= 0) ? fy_th[idx_s] : 0.0));
    double d_sa = -dt * (fx_sa[gid] - fx_sa[idx_w] + fy_sa[gid] - ((idx_s >= 0) ? fy_sa[idx_s] : 0.0));
    theta_out[gid] = (theta_in[gid] * va + d_th) / va;
    salt_out[gid] = (salt_in[gid] * va + d_sa) / va;
}
"""


@lru_cache(maxsize=1)
def _advect_hdiff_kernels():
    import cupy as cp

    mod = cp.RawModule(code=_ADVECT_HDIFF_SRC, options=("--fmad=false",))
    return (
        mod.get_function("ocean_advect_flux_xy"),
        mod.get_function("ocean_fold_fy_pair"),
        mod.get_function("ocean_advect_z_update"),
        mod.get_function("ocean_hdiff_update"),
    )


def ocean_advect_cuda(theta, salt, vol, Tx, Ty, Tz, um, vm, tm, tripolar: bool, dt: float, cp):
    nz, ny, nx = theta.shape
    plane = ny * nx
    total = nz * plane
    k_xy, k_fold, k_zupd, _ = _advect_hdiff_kernels()

    th_c = cp.ascontiguousarray(theta, dtype=cp.float64)
    sa_c = cp.ascontiguousarray(salt, dtype=cp.float64)
    vo_c = cp.ascontiguousarray(vol, dtype=cp.float64)
    tx_c = cp.ascontiguousarray(Tx, dtype=cp.float64)
    ty_c = cp.ascontiguousarray(Ty, dtype=cp.float64)
    tz_c = cp.ascontiguousarray(Tz, dtype=cp.float64)
    tm_u8 = cp.ascontiguousarray(tm.astype(cp.uint8))
    um_u8 = cp.ascontiguousarray(um.astype(cp.uint8))
    vm_u8 = cp.ascontiguousarray(vm.astype(cp.uint8))

    shape = (nz, ny, nx)
    fx_th = cp.empty(shape, dtype=cp.float64, order="C")
    fx_sa = cp.empty(shape, dtype=cp.float64, order="C")
    fy_th = cp.empty(shape, dtype=cp.float64, order="C")
    fy_sa = cp.empty(shape, dtype=cp.float64, order="C")
    th_out = cp.empty(shape, dtype=cp.float64, order="C")
    sa_out = cp.empty(shape, dtype=cp.float64, order="C")
    vo_out = cp.empty(shape, dtype=cp.float64, order="C")

    if total > 0:
        threads = 256
        blocks = (total + threads - 1) // threads
        k_xy(
            (blocks,), (threads,),
            (th_c, sa_c, vo_c, tx_c, ty_c, tm_u8, um_u8, vm_u8,
             fx_th, fx_sa, fy_th, fy_sa,
             np.int32(nz), np.int32(ny), np.int32(nx), np.int32(1 if tripolar else 0), np.float64(dt)),
        )
        if tripolar:
            blocks_f = (nz * nx + threads - 1) // threads
            k_fold((blocks_f,), (threads,), (fy_th, fy_sa, np.int32(nz), np.int32(ny), np.int32(nx)))
        blocks_c = (plane + threads - 1) // threads
        k_zupd(
            (blocks_c,), (threads,),
            (th_c, sa_c, vo_c, tx_c, ty_c, tz_c, fx_th, fx_sa, fy_th, fy_sa, tm_u8,
             th_out, sa_out, vo_out, np.int32(nz), np.int32(ny), np.int32(nx), np.float64(dt)),
        )
    return th_out, sa_out, vo_out


@lru_cache(maxsize=2)
def _hdiff_flux_kernel(dz_is_f32: bool):
    import cupy as cp

    dztype = "float" if dz_is_f32 else "double"
    code = f"""
    extern "C" __global__ void ocean_hdiff_flux_xy_{dztype}(
        const double* __restrict__ theta,
        const double* __restrict__ salt,
        const {dztype}* __restrict__ dzu,
        const {dztype}* __restrict__ dzv,
        const double* __restrict__ su_n,
        const double* __restrict__ sv_n,
        const double* __restrict__ dyu,
        const double* __restrict__ dxu,
        const double* __restrict__ dxv,
        const double* __restrict__ dyv,
        const unsigned char* __restrict__ um,
        const unsigned char* __restrict__ vm,
        double* __restrict__ fx_th,
        double* __restrict__ fx_sa,
        double* __restrict__ fy_th,
        double* __restrict__ fy_sa,
        int nz, int ny, int nx, int tripolar, double kappa_h
    ) {{
        long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        long long plane = (long long)ny * nx;
        long long total = (long long)nz * plane;
        if (gid >= total) return;

        int k = (int)(gid / plane);
        long long rem = gid - (long long)k * plane;
        long long j = rem / nx;
        long long i = rem - j * nx;
        long long ip = (i == (long long)nx - 1) ? 0 : (i + 1);
        long long kbase = (long long)k * plane;

        if (um[gid] != 0) {{
            long long i_e = kbase + j * (long long)nx + ip;
            double coeff = -kappa_h * (((double)dzu[gid] * su_n[rem]) * dyu[rem]) / dxu[rem];
            fx_th[gid] = coeff * (theta[i_e] - theta[gid]);
            fx_sa[gid] = coeff * (salt[i_e] - salt[gid]);
        }} else {{
            fx_th[gid] = 0.0;
            fx_sa[gid] = 0.0;
        }}

        if (vm[gid] != 0) {{
            double th_n, sa_n;
            if (j + 1 < ny) {{
                long long i_n = kbase + (j + 1) * (long long)nx + i;
                th_n = theta[i_n]; sa_n = salt[i_n];
            }} else if (tripolar) {{
                long long i_n = kbase + (long long)(ny - 1) * nx + ((long long)nx - 1 - i);
                th_n = theta[i_n]; sa_n = salt[i_n];
            }} else {{
                th_n = 0.0; sa_n = 0.0;
            }}
            double coeff = -kappa_h * (((double)dzv[gid] * sv_n[rem]) * dxv[rem]) / dyv[rem];
            fy_th[gid] = coeff * (th_n - theta[gid]);
            fy_sa[gid] = coeff * (sa_n - salt[gid]);
        }} else {{
            fy_th[gid] = 0.0;
            fy_sa[gid] = 0.0;
        }}
    }}
    """
    return cp.RawKernel(code, f"ocean_hdiff_flux_xy_{dztype}", options=("--fmad=false",))


def ocean_hdiff_cuda(theta_a, salt_a, vol_a, dzu, dzv, su_n, sv_n, dyu, dxu, dxv, dyv,
                     um, vm, tm, tripolar: bool, kappa_h: float, dt: float, cp):
    nz, ny, nx = theta_a.shape
    total = nz * ny * nx
    _, k_fold, _, k_hupd = _advect_hdiff_kernels()
    dz_is_f32 = (dzu.dtype == np.float32 and dzv.dtype == np.float32)
    dz_dt = cp.float32 if dz_is_f32 else cp.float64
    k_hflux = _hdiff_flux_kernel(dz_is_f32)

    def _c2(a):
        return cp.ascontiguousarray(cp.broadcast_to(a, (ny, nx)), dtype=cp.float64)

    th_c = cp.ascontiguousarray(theta_a, dtype=cp.float64)
    sa_c = cp.ascontiguousarray(salt_a, dtype=cp.float64)
    va_c = cp.ascontiguousarray(vol_a, dtype=cp.float64)
    dzu_c = cp.ascontiguousarray(dzu, dtype=dz_dt)
    dzv_c = cp.ascontiguousarray(dzv, dtype=dz_dt)
    tm_u8 = cp.ascontiguousarray(tm.astype(cp.uint8))
    um_u8 = cp.ascontiguousarray(um.astype(cp.uint8))
    vm_u8 = cp.ascontiguousarray(vm.astype(cp.uint8))

    shape = (nz, ny, nx)
    fx_th = cp.empty(shape, dtype=cp.float64, order="C")
    fx_sa = cp.empty(shape, dtype=cp.float64, order="C")
    fy_th = cp.empty(shape, dtype=cp.float64, order="C")
    fy_sa = cp.empty(shape, dtype=cp.float64, order="C")
    th_out = cp.empty(shape, dtype=cp.float64, order="C")
    sa_out = cp.empty(shape, dtype=cp.float64, order="C")

    if total > 0:
        threads = 256
        blocks = (total + threads - 1) // threads
        k_hflux(
            (blocks,), (threads,),
            (th_c, sa_c, dzu_c, dzv_c, _c2(su_n), _c2(sv_n),
             _c2(dyu), _c2(dxu), _c2(dxv), _c2(dyv), um_u8, vm_u8,
             fx_th, fx_sa, fy_th, fy_sa,
             np.int32(nz), np.int32(ny), np.int32(nx), np.int32(1 if tripolar else 0), np.float64(kappa_h)),
        )
        if tripolar:
            blocks_f = (nz * nx + threads - 1) // threads
            k_fold((blocks_f,), (threads,), (fy_th, fy_sa, np.int32(nz), np.int32(ny), np.int32(nx)))
        k_hupd(
            (blocks,), (threads,),
            (th_c, sa_c, va_c, fx_th, fx_sa, fy_th, fy_sa, tm_u8,
             th_out, sa_out, np.int32(nz), np.int32(ny), np.int32(nx), np.float64(dt)),
        )
    return th_out, sa_out


__all__ = [
    "BarotropicGraphRunner",
    "eos_density_derivatives_cuda",
    "fast_cuda_enabled",
    "gm_cuda",
    "ocean_advect_cuda",
    "ocean_hdiff_cuda",
    "vertical_continuity_cuda",
]
