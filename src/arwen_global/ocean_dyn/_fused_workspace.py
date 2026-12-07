# SPDX-License-Identifier: Apache-2.0
"""The fused ocean step on a persistent workspace (experimental, under the fast switch; fast_switches.py).

A tripolar grid of at most :data:`NZ_MAX` levels, without GM and with the mixing arrays on the card, runs its
step on one set of 3-D arrays allocated once and kept zero on dry cells, so the kernels skip dry columns and
the levels below the sea floor.  Column kernels for the equation of state with N^2, the baroclinic momentum,
its vertical solve with the barotropic forcing, the vertical continuity, the tracer advection (shared-memory
tiles, the tripolar fold taken in the tile), the horizontal diffusion, and the tracers' surface forcing with
their vertical solve.  The prognostic state, the barotropic subcycles and every flux divergence stay binary64;
with ARWEN_OCEAN_MIXED_PREC=1 the auxiliaries and fluxes are binary32 (fast_switches.py).
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np

from .grid import CP0, GRAVITY, RHO0


class OceanWorkspace:
    """The step's scratch arrays, zeroed once (dry cells and the levels below the sea floor stay zero, so the
    kernels need not write them) and shared between stages whose arrays are not alive at the same time."""

    def __init__(self, cp, nz: int, ny: int, nx: int, mixed: bool):
        self.nz = int(nz)
        self.ny = int(ny)
        self.nx = int(nx)
        self.mixed = bool(mixed)
        s3 = (self.nz, self.ny, self.nx)
        s2 = (self.ny, self.nx)
        aux_dt = cp.float32 if mixed else cp.float64

        # Core FP64 transport / thickness buffers (live across recon -> advect -> vdiff)
        self.h = cp.zeros(s3, dtype=cp.float64)
        self.h_new = cp.zeros(s3, dtype=cp.float64)
        self.vol0 = cp.zeros(s3, dtype=cp.float64)
        self.Tx = cp.zeros(s3, dtype=cp.float64)
        self.Ty = cp.zeros(s3, dtype=cp.float64)
        self.Tz = cp.zeros(s3, dtype=cp.float64)

        # KPP outputs (live from KPP through baroclinic_mom / tracer_vdiff)
        self.kappa_m = cp.zeros(s3, dtype=aux_dt)
        self.kappa_t = cp.zeros(s3, dtype=aux_dt)
        self.kappa_s = cp.zeros(s3, dtype=aux_dt)
        self.nonlocal_arr = cp.zeros(s3, dtype=aux_dt)
        self.hbl = cp.zeros(s2, dtype=cp.float64)

        # binary32 arrays of the mixed step, each stage's arrays reused by a later stage once dead:
        # pre-KPP, equation of state and KPP: depth_t, depth_w, sw_w, uT, vT, rhop, r_t, r_s, n2;
        # viscosity: lap_u, lap_v (depth_t, depth_w), vu_visc, vv_visc (sw_w, uT), the biharmonic a4 (r_t);
        # the momentum's vertical solve: uss, vss (depth_t, depth_w); the tracers: w_imp (vT), w_store
        if mixed:
            self.depth_t = cp.zeros(s3, dtype=cp.float32)
            self.depth_w = cp.zeros(s3, dtype=cp.float32)
            self.sw_w = cp.zeros(s3, dtype=cp.float32)
            self.uT = cp.zeros(s3, dtype=cp.float32)
            self.vT = cp.zeros(s3, dtype=cp.float32)
            self.rhop = cp.zeros(s3, dtype=cp.float32)
            self.r_t = cp.zeros(s3, dtype=cp.float32)
            self.r_s = cp.zeros(s3, dtype=cp.float32)
            self.n2 = cp.zeros(s3, dtype=cp.float32)
            self.lap_u = self.depth_t
            self.lap_v = self.depth_w
            self.vu_visc = self.sw_w
            self.vv_visc = self.uT
            self.qp = self.r_t
            self.uss = self.lap_u
            self.vss = self.lap_v
            self.w_store = cp.zeros(s3, dtype=cp.float32)  # the next state's w (copied when the caller keeps a state)
            self.w_imp = self.vT
            # the advection and diffusion ping-pong: two (theta, salt) pairs, and the volumes in h (dead after the
            # vertical continuity) and h_new (dead from the vertical continuity until the vertical solve)
            self.th_buf0 = cp.zeros(s3, dtype=cp.float64)
            self.sa_buf0 = cp.zeros(s3, dtype=cp.float64)
            self.vo_buf0 = self.h
            self.th_buf1 = cp.zeros(s3, dtype=cp.float64)
            self.sa_buf1 = cp.zeros(s3, dtype=cp.float64)
            self.vo_buf1 = self.h_new
        else:
            # binary64 step
            self.rhop = cp.zeros(s3, dtype=cp.float64)
            self.r_t = cp.zeros(s3, dtype=cp.float64)
            self.r_s = cp.zeros(s3, dtype=cp.float64)
            self.n2 = cp.zeros(s3, dtype=cp.float64)
            self.uss = cp.zeros(s3, dtype=cp.float32)
            self.vss = cp.zeros(s3, dtype=cp.float32)
            self.lap_u = cp.zeros(s3, dtype=cp.float32)
            self.lap_v = cp.zeros(s3, dtype=cp.float32)
            self.vu_visc = cp.zeros(s3, dtype=cp.float32)
            self.vv_visc = cp.zeros(s3, dtype=cp.float32)
            self.w_store = cp.zeros(s3, dtype=cp.float32)

        # 2-D slots
        self.GU = cp.zeros(s2, dtype=cp.float64)
        self.GV = cp.zeros(s2, dtype=cp.float64)
        self.vol_res = cp.zeros(s2, dtype=cp.float64)


def get_ocean_ws(model, nz: int, ny: int, nx: int, mixed: bool) -> OceanWorkspace:
    key = (int(nz), int(ny), int(nx), bool(mixed))
    ws = getattr(model, "_fused_ws", None)
    if ws is None or (ws.nz, ws.ny, ws.nx, ws.mixed) != key:
        ws = OceanWorkspace(model.xp, nz, ny, nx, mixed)
        model._fused_ws = ws
    return ws


#: The most levels a column kernel of this module holds in its local arrays (the 0.25 and 1 degree
#: tripolar grids have 75); a deeper grid runs the fused kernels of _fused_step_kernels.py instead.
NZ_MAX = 80

# -- binary32 with fast math: the momentum and the auxiliaries of the mixed-precision step (pre-KPP,
# -- equation of state, baroclinic momentum and its vertical solve), and the momentum vertical solve
_F32_SRC = f"#define NZ_MAX {NZ_MAX}" + r"""

extern "C" __global__ void ocean_pre_kpp_mixed_f32(
    const double* __restrict__ dzt,
    const float* __restrict__ zc32,
    const float* __restrict__ zw32,
    const double* __restrict__ s_old,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const int* __restrict__ kmt,
    const unsigned char* __restrict__ tm,
    double* __restrict__ h_out,
    float* __restrict__ depth_t_out,
    float* __restrict__ depth_w_out,
    float* __restrict__ sw_w_out,
    float* __restrict__ uT_out,
    float* __restrict__ vT_out,
    int nz, int ny, int nx,
    float jerlov_r, float inv_z1, float inv_z2)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    int kw = kmt[col];
    if (kw <= 0) return;  // dry column: the workspace holds zeros there
    int j = col / nx;
    int i = col - j * nx;
    int im = (i > 0) ? (i - 1) : (nx - 1);
    double sc = s_old[col];
    float scf = (float)sc;
    for (int k = 0; k < kw; ++k) {
        long long base = (long long)k * plane;
        long long idx = base + col;
        h_out[idx] = dzt[idx] * sc;
        depth_t_out[idx] = zc32[idx] * scf;
        float dw = zw32[idx] * scf;
        depth_w_out[idx] = dw;
        sw_w_out[idx] = jerlov_r * __expf(-dw * inv_z1) + (1.0f - jerlov_r) * __expf(-dw * inv_z2);
        uT_out[idx] = 0.5f * (u[idx] + u[base + j * nx + im]);
        float vs = (j > 0) ? v[base + (j - 1) * nx + i] : 0.0f;
        vT_out[idx] = 0.5f * (v[idx] + vs);
    }
}

// The binary64 step's momentum vertical solve (hu, hv, nu_u, nu_v from ocean_baroclinic_mom_cuda)
extern "C" __global__ void ocean_mom_vdiff_and_G_f32(
    const float* __restrict__ us,
    const float* __restrict__ vs,
    const float* __restrict__ u_old,
    const float* __restrict__ v_old,
    const float* __restrict__ hu,
    const float* __restrict__ hv,
    const float* __restrict__ nu_u,
    const float* __restrict__ nu_v,
    const float* __restrict__ w_adv_u,
    const float* __restrict__ w_adv_v,
    const float* __restrict__ top_flux_u,
    const float* __restrict__ top_flux_v,
    const float* __restrict__ bot_drag_u,
    const float* __restrict__ bot_drag_v,
    const float* __restrict__ top_drag_u,
    const float* __restrict__ top_drag_v,
    float* __restrict__ uss_out,
    float* __restrict__ vss_out,
    double* __restrict__ GU_out,
    double* __restrict__ GV_out,
    int nz, int ny, int nx, int has_w_adv, float dt)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    float inv_dt = 1.0f / dt;

    #define SOLVE_MOM(PHI, H, KAP, WADV, TF, BD, TD, OUT, UOLD, GOUT) do { \
        float cp_arr[NZ_MAX], x_arr[NZ_MAX]; \
        int k_wet = 0; \
        float A_up = 0.0f, d_up = 1.0f, upper = 0.0f, rhs_prev = 0.0f; \
        float bd_c = BD[col], td_c = TD[col], tf_c = TF[col]; \
        for (int k = 0; k < nz; ++k) { \
            long long idx = (long long)k * plane + col; \
            float hk = H[idx]; \
            if (hk <= 0.0f) break; \
            k_wet = k + 1; \
            float hb = (k + 1 < nz) ? H[idx + plane] : 0.0f; \
            bool has_below = (hb > 0.0f); \
            float delta = has_below ? (0.5f * (hk + hb)) : 1.0f; \
            float A = has_below ? (dt * KAP[idx] / delta) : 0.0f; \
            float a_k = -A_up, c_k = -A, b_k = hk + A_up + A; \
            if (has_w_adv) { \
                float up = WADV[idx]; \
                float rise = (has_below && up > 0.0f) ? (dt * hk * up / delta) : 0.0f; \
                float sink = (k > 0 && up < 0.0f) ? (dt * hk * (-up) / d_up) : 0.0f; \
                b_k += rise + sink; c_k -= rise; a_k -= sink; \
            } \
            float rhs = hk * PHI[idx]; \
            if (k == 0) { rhs += dt * tf_c; b_k += dt * td_c; } \
            if (!has_below) { b_k += dt * bd_c; } \
            if (k == 0) { \
                float inv_b = 1.0f / b_k; \
                upper = c_k * inv_b; rhs_prev = rhs * inv_b; \
            } else { \
                float inv_d = 1.0f / (b_k - a_k * upper); \
                upper = c_k * inv_d; rhs_prev = (rhs - a_k * rhs_prev) * inv_d; \
            } \
            cp_arr[k] = upper; x_arr[k] = rhs_prev; \
            A_up = A; d_up = delta; \
        } \
        double gsum = 0.0; \
        if (k_wet > 0) { \
            float sol = x_arr[k_wet - 1]; \
            long long lidx = (long long)(k_wet - 1) * plane + col; \
            OUT[lidx] = sol; \
            gsum += (double)H[lidx] * (double)(sol - UOLD[lidx]); \
            for (int k = k_wet - 2; k >= 0; --k) { \
                sol = x_arr[k] - cp_arr[k] * sol; \
                long long idx = (long long)k * plane + col; \
                OUT[idx] = sol; \
                gsum += (double)H[idx] * (double)(sol - UOLD[idx]); \
            } \
        } \
        GOUT[col] = gsum * (double)inv_dt; \
    } while (0)

    SOLVE_MOM(us, hu, nu_u, w_adv_u, top_flux_u, bot_drag_u, top_drag_u, uss_out, u_old, GU_out);
    SOLVE_MOM(vs, hv, nu_v, w_adv_v, top_flux_v, bot_drag_v, top_drag_v, vss_out, v_old, GV_out);
    #undef SOLVE_MOM
}


"""

# -- without fast math: the binary64 equation of state, the vertical continuity, the tracer advection and
# -- horizontal diffusion, and the tracers' surface forcing with their vertical solve
_F64_SRC = f"#define NZ_MAX {NZ_MAX}" + r"""

// Wright (1997) EOS + N^2 in binary64 internally (avoids ~1e-3 kg/m^3 float32 cancellation in rho - rho_ref),
// writing binary32 workspace outputs (rhop, r_t, r_s, n2).
extern "C" __global__ void ocean_eos_n2_out_f32(
    const double* __restrict__ theta,
    const double* __restrict__ salt,
    const double* __restrict__ rho_ref,
    const double* __restrict__ p_ref64,
    const double* __restrict__ h,
    const int* __restrict__ kmt,
    float* __restrict__ rhop_out,
    float* __restrict__ rt_out,
    float* __restrict__ rs_out,
    float* __restrict__ n2_out,
    int nz, int ny, int nx, double g_over_rho0)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    int kw = kmt[col];
    if (kw <= 0) return;  // dry column: the workspace holds zeros there

    const double a0 = 7.057924e-4, a1 = 3.480336e-7, a2 = -1.112733e-7;
    const double b0 = 5.790749e8,  b1 = 3.516535e6,  b2 = -4.002714e4;
    const double b3 = 2.084372e2,  b4 = 5.944068e5,  b5 = -9.643486e3;
    const double c0 = 1.704853e5,  c1 = 7.904722e2,  c2 = -7.984422;
    const double c3 = 5.140652e-2, c4 = -2.302158e2, c5 = -3.079464;

    double th_p = 0.0, sa_p = 0.0, rt_p = 0.0, rs_p = 0.0, h_p = 0.0;
    for (int k = 0; k < kw; ++k) {
        long long idx = (long long)k * plane + col;
        double t = theta[idx];
        double s = salt[idx];
        double p = p_ref64[k];

        double al0 = a0 + a1 * t + a2 * s;
        double p0  = b0 + t * (b1 + t * (b2 + t * b3)) + s * (b4 + b5 * t);
        double lam = c0 + t * (c1 + t * (c2 + t * c3)) + s * (c4 + c5 * t);
        double num = p + p0;
        double den = lam + al0 * num;
        double inv_d = 1.0 / den;
        double rho = num * inv_d;

        double dp0_dt  = b1 + t * (2.0 * b2 + 3.0 * b3 * t) + b5 * s;
        double dlam_dt = c1 + t * (2.0 * c2 + 3.0 * c3 * t) + c5 * s;
        double rt = (dp0_dt * den - num * (dlam_dt + a1 * num + al0 * dp0_dt)) * (inv_d * inv_d);

        double dp0_ds  = b4 + b5 * t;
        double dlam_ds = c4 + c5 * t;
        double rs = (dp0_ds * den - num * (dlam_ds + a2 * num + al0 * dp0_ds)) * (inv_d * inv_d);

        rhop_out[idx] = (float)(rho - rho_ref[k]);
        rt_out[idx] = (float)rt;
        rs_out[idx] = (float)rs;

        double hk = h[idx];
        if (k > 0) {
            long long prev = idx - plane;
            double delta = 0.5 * (h_p + hk);
            n2_out[prev] = (float)(-g_over_rho0 * (0.5 * (rt_p + rt) * (th_p - t) + 0.5 * (rs_p + rs) * (sa_p - s)) / delta);
        }
        th_p = t; sa_p = s; rt_p = rt; rs_p = rs; h_p = hk;
    }
    n2_out[(long long)(kw - 1) * plane + col] = 0.0f;
}

extern "C" __global__ void ocean_eos_n2_f64_col(
    const double* __restrict__ theta,
    const double* __restrict__ salt,
    const double* __restrict__ rho_ref,
    const double* __restrict__ p_ref,
    const double* __restrict__ h,
    const int* __restrict__ kmt,
    double* __restrict__ rhop_out,
    double* __restrict__ rt_out,
    double* __restrict__ rs_out,
    double* __restrict__ n2_out,
    int nz, int ny, int nx, double g_over_rho0)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    int kw = kmt[col];
    if (kw <= 0) return;  // dry column: the workspace holds zeros there
    const double a0 = 7.057924e-4, a1 = 3.480336e-7, a2 = -1.112733e-7;
    const double b0 = 5.790749e8,  b1 = 3.516535e6,  b2 = -4.002714e4;
    const double b3 = 2.084372e2,  b4 = 5.944068e5,  b5 = -9.643486e3;
    const double c0 = 1.704853e5,  c1 = 7.904722e2,  c2 = -7.984422;
    const double c3 = 5.140652e-2, c4 = -2.302158e2, c5 = -3.079464;

    double th_p = 0.0, sa_p = 0.0, rt_p = 0.0, rs_p = 0.0, h_p = 0.0;
    for (int k = 0; k < kw; ++k) {
        long long idx = (long long)k * plane + col;
        double t = theta[idx];
        double s = salt[idx];
        double p = p_ref[k];

        double al0 = a0 + a1 * t + a2 * s;
        double p0  = b0 + t * (b1 + t * (b2 + t * b3)) + s * (b4 + b5 * t);
        double lam = c0 + t * (c1 + t * (c2 + t * c3)) + s * (c4 + c5 * t);
        double num = p + p0;
        double den = lam + al0 * num;
        double rho = num / den;
        double inv_d = 1.0 / den;

        double dp0_dt  = b1 + t * (2.0 * b2 + 3.0 * b3 * t) + b5 * s;
        double dlam_dt = c1 + t * (2.0 * c2 + 3.0 * c3 * t) + c5 * s;
        double rt = (dp0_dt * den - num * (dlam_dt + a1 * num + al0 * dp0_dt)) * (inv_d * inv_d);

        double dp0_ds  = b4 + b5 * t;
        double dlam_ds = c4 + c5 * t;
        double rs = (dp0_ds * den - num * (dlam_ds + a2 * num + al0 * dp0_ds)) * (inv_d * inv_d);

        rhop_out[idx] = rho - rho_ref[k];
        rt_out[idx] = rt;
        rs_out[idx] = rs;

        double hk = h[idx];
        if (k > 0) {
            long long prev = idx - plane;
            double delta = 0.5 * (h_p + hk);
            n2_out[prev] = -g_over_rho0 * (0.5 * (rt_p + rt) * (th_p - t) + 0.5 * (rs_p + rs) * (sa_p - s)) / delta;
        }
        th_p = t; sa_p = s; rt_p = rt; rs_p = rs; h_p = hk;
    }
    n2_out[(long long)(kw - 1) * plane + col] = 0.0;
}

extern "C" __global__ void vertical_continuity_mixed_col(
    const double* __restrict__ Tx,
    const double* __restrict__ Ty,
    const double* __restrict__ h,
    const double* __restrict__ h_new,
    const double* __restrict__ area,
    const int* __restrict__ kmt,
    float* __restrict__ w_store_out,
    float* __restrict__ w_imp_out,
    double* __restrict__ Tz_out,
    double* __restrict__ vol_res_out,
    int nz, int ny, int nx,
    double dt, float cmax, int do_adv)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    int kw = kmt[col];
    if (kw <= 0) {
        vol_res_out[col] = 0.0;
        return;  // dry column: the workspace holds zeros there
    }
    int j = col / nx;
    int i = col - j * nx;
    int im = (i > 0) ? (i - 1) : (nx - 1);

    double ar = area[col];
    double inv_ar = (double)(1.0f / (float)ar);
    inv_ar *= (2.0 - ar * inv_ar);
    inv_ar *= (2.0 - ar * inv_ar);
    double inv_dt = 1.0 / dt;
    float dtf = (float)dt;

    double acc = 0.0;
    float h_below = 0.0f;
    for (int k = kw - 1; k >= 0; --k) {
        long long base = (long long)k * plane;
        long long idx = base + col;
        double wb = acc;
        float wbf = (float)wb;
        w_store_out[idx] = wbf;

        float hn_k = (float)h_new[idx];
        float thin = (hn_k < h_below) ? hn_k : h_below;
        if (thin < 1.0e-6f) thin = 1.0e-6f;
        float cour = fabsf(wbf) * dtf / thin;
        float frac = (cour > cmax) ? (cmax / cour) : 1.0f;
        w_imp_out[idx] = do_adv ? (wbf * (1.0f - frac)) : 0.0f;
        Tz_out[idx] = wb * (double)frac * ar;
        h_below = hn_k;

        double tx_w = Tx[base + j * nx + im];
        double ty_s = (j > 0) ? Ty[base + (j - 1) * nx + i] : 0.0;
        double divh = ((Tx[idx] - tx_w) + (Ty[idx] - ty_s)) * inv_ar;
        double dh = (h_new[idx] - h[idx]) * inv_dt;
        acc = wb - divh - dh;
    }
    vol_res_out[col] = acc;
}

__device__ __forceinline__ float mc_lim_ws(float r) {
    float a = 2.0f * r;
    float b = 0.5f * (1.0f + r);
    float m = (a < b) ? a : b;
    if (m > 2.0f) m = 2.0f;
    return (m > 0.0f) ? m : 0.0f;
}

__device__ __forceinline__ float face_mc_flux_ws_f32(
    float q_c, float q_n, float q_prev, float q_n2,
    int has_prev, int has_next, float T, float v_c, float v_n, float dt)
{
    int pos = (T >= 0.0f);
    float q_u  = pos ? q_c : q_n;
    float q_d  = pos ? q_n : q_c;
    float q_uu = pos ? (has_prev ? q_prev : q_c) : (has_next ? q_n2 : q_n);
    float vu   = pos ? v_c : v_n;
    float cfl  = (vu > 0.0f) ? (fabsf(T) * dt / vu) : 0.0f;
    if (cfl > 1.0f) cfl = 1.0f;
    float d = q_d - q_u;
    float f = q_u;
    if (d != 0.0f) {
        float r = (q_u - q_uu) / d;
        float lim = mc_lim_ws(r);
        f = q_u + 0.5f * (1.0f - cfl) * lim * d;
    }
    return T * f;
}

// Unsplit 3-D mixed-precision advection pass 1: X and Y face fluxes in binary32 using a 2-D shared-memory halo
// (tiles with no wet/active face are skipped; exact tripolar north-fold nj / nj2 / nj_vs stencil).
extern "C" __global__ void advect_xy_unsplit_mixed_smem(
    const double* __restrict__ th_in,
    const double* __restrict__ sa_in,
    const double* __restrict__ vol_in,
    const double* __restrict__ Tx,
    const double* __restrict__ Ty,
    const unsigned char* __restrict__ tm,
    const unsigned char* __restrict__ um,
    const unsigned char* __restrict__ vm,
    float* __restrict__ fx_th,
    float* __restrict__ fx_sa,
    float* __restrict__ fy_th,
    float* __restrict__ fy_sa,
    int nz, int ny, int nx, int tripolar, float dt)
{
    const int k = blockIdx.z;
    const int j0 = blockIdx.y * 16;
    const int i0 = blockIdx.x * 32;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int gi = i0 + tx;
    const int gj = j0 + ty;
    const long long kbase = (long long)k * ny * nx;
    const long long gid = kbase + (long long)gj * nx + gi;

    __shared__ int any_active;
    if (tx == 0 && ty == 0) any_active = 0;
    __syncthreads();
    unsigned char um_c = (gi < nx && gj < ny) ? um[gid] : 0;
    unsigned char vm_c = (gi < nx && gj < ny) ? vm[gid] : 0;
    if (__any_sync(0xffffffffu, (um_c | vm_c) != 0) && tx == 0) atomicOr(&any_active, 1);
    __syncthreads();
    if (!any_active) return;

    // Halo: rows [j0 - 1 .. j0 + 17] (19 rows), cols [i0 - 1 .. i0 + 33] (35 cols)
    __shared__ float s_th[19][35];
    __shared__ float s_sa[19][35];
    __shared__ float s_vo[19][35];
    const int tid = ty * 32 + tx;
    for (int idx_s = tid; idx_s < 19 * 35; idx_s += 512) {
        int r = idx_s / 35;
        int c = idx_s - r * 35;
        int lj = j0 + r - 1;
        int li = (i0 + c - 1) % nx;
        if (li < 0) li += nx;
        if (lj < 0) {
            s_th[r][c] = 0.0f; s_sa[r][c] = 0.0f; s_vo[r][c] = 1.0e-30f;
        } else if (lj < ny) {
            long long gidx = kbase + (long long)lj * nx + li;
            s_th[r][c] = (float)th_in[gidx];
            s_sa[r][c] = (float)sa_in[gidx];
            s_vo[r][c] = tm[gidx] ? (float)vol_in[gidx] : 1.0e-30f;
        } else if (tripolar) {
            int pj = 2 * ny - 1 - lj;
            if (pj < 0) pj = 0;
            int pi = nx - 1 - li;
            long long gidx = kbase + (long long)pj * nx + pi;
            s_th[r][c] = (float)th_in[gidx];
            s_sa[r][c] = (float)sa_in[gidx];
            s_vo[r][c] = tm[gidx] ? (float)vol_in[gidx] : 1.0e-30f;
        } else {
            s_th[r][c] = 0.0f; s_sa[r][c] = 0.0f; s_vo[r][c] = 1.0e-30f;
        }
    }
    __syncthreads();

    if (gi >= nx || gj >= ny) return;
    const int r = ty + 1;
    const int c = tx + 1;
    float th_c = s_th[r][c];
    float sa_c = s_sa[r][c];
    float vc = s_vo[r][c];

    if (um_c) {
        int im = (gi == 0) ? (nx - 1) : (gi - 1);
        int ip = (gi == nx - 1) ? 0 : (gi + 1);
        int has_w = (um[kbase + (long long)gj * nx + im] != 0);
        int has_e = (um[kbase + (long long)gj * nx + ip] != 0);
        float txf = (float)Tx[gid];
        float ve = s_vo[r][c + 1];
        fx_th[gid] = face_mc_flux_ws_f32(th_c, s_th[r][c + 1], s_th[r][c - 1], s_th[r][c + 2],
                                         has_w, has_e, txf, vc, ve, dt);
        fx_sa[gid] = face_mc_flux_ws_f32(sa_c, s_sa[r][c + 1], s_sa[r][c - 1], s_sa[r][c + 2],
                                         has_w, has_e, txf, vc, ve, dt);
    }

    if (vm_c) {
        int has_s = (gj > 0) && (vm[kbase + (long long)(gj - 1) * nx + gi] != 0);
        int has_n;
        if (gj + 1 < ny) {
            has_n = (vm[kbase + (long long)(gj + 1) * nx + gi] != 0);
        } else if (tripolar) {
            has_n = (ny >= 2) && (vm[kbase + (long long)(ny - 2) * nx + (nx - 1 - gi)] != 0);
        } else {
            has_n = 0;
        }
        float tyf = (float)Ty[gid];
        float vn = s_vo[r + 1][c];
        fy_th[gid] = face_mc_flux_ws_f32(th_c, s_th[r + 1][c], s_th[r - 1][c], s_th[r + 2][c],
                                         has_s, has_n, tyf, vc, vn, dt);
        fy_sa[gid] = face_mc_flux_ws_f32(sa_c, s_sa[r + 1][c], s_sa[r - 1][c], s_sa[r + 2][c],
                                         has_s, has_n, tyf, vc, vn, dt);
    }
}

// Antisymmetrize north-fold Y-flux pair (row ny-1) in binary32; masks inactive faces so skipped dry tiles cannot leak.
extern "C" __global__ void advect_fold_fy_pair_f32(
    float* __restrict__ fy_th,
    float* __restrict__ fy_sa,
    const unsigned char* __restrict__ vm,
    int nz, int ny, int nx)
{
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long half = (nx + 1) / 2;
    if (gid >= (long long)nz * half) return;
    int k = (int)(gid / half);
    int i = (int)(gid - (long long)k * half);
    int ip = nx - 1 - i;
    long long base = ((long long)k * ny + (ny - 1)) * nx;
    float th_i = vm[base + i] ? fy_th[base + i] : 0.0f;
    float sa_i = vm[base + i] ? fy_sa[base + i] : 0.0f;
    if (i < ip) {
        float th_ip = vm[base + ip] ? fy_th[base + ip] : 0.0f;
        float sa_ip = vm[base + ip] ? fy_sa[base + ip] : 0.0f;
        fy_th[base + i]  = 0.5f * (th_i - th_ip);
        fy_th[base + ip] = 0.5f * (th_ip - th_i);
        fy_sa[base + i]  = 0.5f * (sa_i - sa_ip);
        fy_sa[base + ip] = 0.5f * (sa_ip - sa_i);
    } else {
        fy_th[base + i] = 0.0f;
        fy_sa[base + i] = 0.0f;
    }
}

// Unsplit 3-D mixed-precision advection pass 2: Z face fluxes in binary32 + exact binary64 3-D flux divergence
// down to kmt[col] (dry columns and levels below the sea floor stay zero in the workspace).
extern "C" __global__ void advect_z_update_unsplit_mixed_col(
    const double* __restrict__ th_in,
    const double* __restrict__ sa_in,
    const double* __restrict__ vol_in,
    const double* __restrict__ Tx,
    const double* __restrict__ Ty,
    const double* __restrict__ Tz,
    const float* __restrict__ fx_th,
    const float* __restrict__ fx_sa,
    const float* __restrict__ fy_th,
    const float* __restrict__ fy_sa,
    const unsigned char* __restrict__ um,
    const unsigned char* __restrict__ vm,
    const int* __restrict__ kmt,
    double* __restrict__ th_out,
    double* __restrict__ sa_out,
    double* __restrict__ vol_out,
    int nz, int ny, int nx, double dt)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    int kw = kmt[col];
    if (kw <= 0) return;  // dry column: the workspace holds zeros there

    int j = col / nx;
    int i = col - j * nx;
    int im = (i == 0) ? (nx - 1) : (i - 1);
    int w_col = j * nx + im;
    int s_col = (j > 0) ? ((j - 1) * nx + i) : -1;
    float dtf = (float)dt;

    float fz_th_above = 0.0f, fz_sa_above = 0.0f;
    double tz_above = 0.0;
    float th_up = 0.0f, sa_up = 0.0f;
    double th_cur_d = th_in[col], sa_cur_d = sa_in[col], v_cur_d = vol_in[col];
    float th_cur = (float)th_cur_d, sa_cur = (float)sa_cur_d, v_cur = (float)v_cur_d;

    for (int k = 0; k < kw; ++k) {
        long long idx = (long long)k * plane + col;
        double tz_cur = -Tz[idx];
        float fz_th = 0.0f, fz_sa = 0.0f;
        double th_dn_d = 0.0, sa_dn_d = 0.0, v_dn_d = 0.0;
        float th_dn = 0.0f, sa_dn = 0.0f, v_dn = 1.0e-30f;

        if (k + 1 < kw) {
            long long idx_dn = idx + plane;
            th_dn_d = th_in[idx_dn]; sa_dn_d = sa_in[idx_dn]; v_dn_d = vol_in[idx_dn];
            th_dn = (float)th_dn_d; sa_dn = (float)sa_dn_d; v_dn = (float)v_dn_d;
            int has_above = (k > 0);
            int has_dn2 = (k + 2 < kw);
            float th_dn2 = has_dn2 ? (float)th_in[idx_dn + plane] : 0.0f;
            float sa_dn2 = has_dn2 ? (float)sa_in[idx_dn + plane] : 0.0f;
            float tzf = (float)tz_cur;
            fz_th = face_mc_flux_ws_f32(th_cur, th_dn, th_up, th_dn2, has_above, has_dn2, tzf, v_cur, v_dn, dtf);
            fz_sa = face_mc_flux_ws_f32(sa_cur, sa_dn, sa_up, sa_dn2, has_above, has_dn2, tzf, v_cur, v_dn, dtf);
        }

        long long idx_w = (long long)k * plane + w_col;
        long long idx_s = (s_col >= 0) ? ((long long)k * plane + s_col) : -1;
        double dv = (Tx[idx] - Tx[idx_w])
                  + (Ty[idx] - ((idx_s >= 0) ? Ty[idx_s] : 0.0))
                  + (tz_cur - tz_above);
        double vn = v_cur_d - dt * dv;
        double vn_safe = (vn != 0.0) ? vn : 1.0;

        double fxe_t = um[idx]   ? (double)fx_th[idx]   : 0.0;
        double fxw_t = um[idx_w] ? (double)fx_th[idx_w] : 0.0;
        double fyn_t = vm[idx]   ? (double)fy_th[idx]   : 0.0;
        double fys_t = (idx_s >= 0 && vm[idx_s]) ? (double)fy_th[idx_s] : 0.0;
        double acc_th = (fxe_t - fxw_t) + (fyn_t - fys_t) + ((double)fz_th - (double)fz_th_above);

        double fxe_s = um[idx]   ? (double)fx_sa[idx]   : 0.0;
        double fxw_s = um[idx_w] ? (double)fx_sa[idx_w] : 0.0;
        double fyn_s = vm[idx]   ? (double)fy_sa[idx]   : 0.0;
        double fys_s = (idx_s >= 0 && vm[idx_s]) ? (double)fy_sa[idx_s] : 0.0;
        double acc_sa = (fxe_s - fxw_s) + (fyn_s - fys_s) + ((double)fz_sa - (double)fz_sa_above);

        th_out[idx]  = (th_cur_d * v_cur_d - dt * acc_th) / vn_safe;
        sa_out[idx]  = (sa_cur_d * v_cur_d - dt * acc_sa) / vn_safe;
        vol_out[idx] = vn;

        fz_th_above = fz_th; fz_sa_above = fz_sa; tz_above = tz_cur;
        th_up = th_cur; sa_up = sa_cur;
        th_cur_d = th_dn_d; sa_cur_d = sa_dn_d; v_cur_d = v_dn_d;
        th_cur = th_dn; sa_cur = sa_dn; v_cur = v_dn;
    }
}

extern "C" __global__ void ocean_tracer_sfc_and_vdiff_pair_mixed(
    const double* __restrict__ theta_a,
    const double* __restrict__ salt_a,
    const double* __restrict__ vol_a,
    const float* __restrict__ zw32,
    const double* __restrict__ s_old,
    const double* __restrict__ area,
    const double* __restrict__ q_sw,
    const double* __restrict__ q_ns,
    const double* __restrict__ sflux,
    const float* __restrict__ nonlocal,
    const float* __restrict__ w_imp,
    const float* __restrict__ kappa_t,
    const float* __restrict__ kappa_s,
    const int* __restrict__ kmt,
    double* __restrict__ theta_c,
    double* __restrict__ salt_c,
    double* __restrict__ hh_new_out,
    int nz, int ny, int nx,
    double dt, double rc, float jerlov_r, float inv_z1, float inv_z2)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    int kw = kmt[col];
    if (kw <= 0) {
        // Fresh theta_c/salt_c were allocated with zeros (or zeroed): a dry column is left as it is
        return;
    }

    double s_c = s_old[col];
    float s_cf = (float)s_c;
    double ar = area[col];
    double inv_area = (double)(1.0f / (float)ar);
    inv_area *= (2.0 - ar * inv_area);
    inv_area *= (2.0 - ar * inv_area);
    double qsw_c = q_sw[col];
    double qns_c = q_ns[col];
    double sflx_c = sflux[col];
    double inv_rc = 1.0 / rc;
    int kbot = kw - 1;
    float dtf = (float)dt;

    // local arrays cp_t, x_t, cp_s, x_s and hn_arr (the back substitution reads no global memory)
    float cp_t[NZ_MAX], x_t[NZ_MAX];
    float cp_s[NZ_MAX], x_s[NZ_MAX];
    double hn_arr[NZ_MAX];
    double col_heat_bef = 0.0, col_sal_bef = 0.0, col_h_aft = 0.0;

    // 1-level lookahead carrying hh_cur & w_cur : each vol_a and w_imp is read once
    double top_w = 1.0, nl_up = 0.0;
    double hh_cur = vol_a[col] * inv_area;
    double w_cur = (double)w_imp[col];
    double hn_cur = hh_cur + dt * w_cur;

    float up_t = 0.0f, rhs_t = 0.0f, ct_up = 0.0f;
    float up_s = 0.0f, rhs_s = 0.0f, cs_up = 0.0f;
    float w_up = 0.0f;

    for (int k = 0; k < kw; ++k) {
        long long idx = (long long)k * plane + col;
        double hh = hh_cur;
        double w_c = w_cur;
        double hn = hn_cur;
        hn_arr[k] = hn;
        hh_new_out[idx] = hn;

        double hn_next = 0.0, hh_next = 0.0, w_next = 0.0;
        if (k + 1 < kw) {
            long long nidx = idx + plane;
            hh_next = vol_a[nidx] * inv_area;
            w_next = (double)w_imp[nidx];
            hn_next = hh_next + dt * (w_next - w_c);
        }
        hh_cur = hh_next; w_cur = w_next; hn_cur = hn_next;

        // Surface & nonlocal forcing -> heat_k, sal_k directly
        float dep = zw32[idx] * s_cf;
        double sw_w = (double)(jerlov_r * __expf(-dep * inv_z1) + (1.0f - jerlov_r) * __expf(-dep * inv_z2));
        double sw_bot = (k == kbot) ? 0.0 : sw_w;
        double sw_cell = top_w - sw_bot;
        top_w = sw_w;

        double nl_c = (double)nonlocal[idx];
        double dnl = nl_up - nl_c;
        nl_up = nl_c;

        double src = qsw_c * sw_cell + (k == 0 ? qns_c : 0.0) + qns_c * dnl;
        double ssrc = (k == 0 ? sflx_c : 0.0) + sflx_c * dnl;
        double heat_k = hh * theta_a[idx] + dt * src * inv_rc;
        double sal_k  = hh * salt_a[idx]  + dt * ssrc;
        col_heat_bef += heat_k;
        col_sal_bef  += sal_k;
        col_h_aft    += hn;

        // Simultaneous FP32 forward Thomas sweep for theta & salt
        float hnf = (float)hn;
        float ct_dn = 0.0f, cs_dn = 0.0f, w_dn = 0.0f;
        if (k + 1 < kw && hn_next > 0.0) {
            float inv_delta = 2.0f / (hnf + (float)hn_next);
            ct_dn = dtf * kappa_t[idx] * inv_delta;
            cs_dn = dtf * kappa_s[idx] * inv_delta;
            w_dn = dtf * (float)w_c;
        }
        float w_a = (w_up < 0.0f) ? (-w_up) : 0.0f;
        float w_c_ = (w_dn > 0.0f) ? w_dn : 0.0f;
        float w_b = ((w_up > 0.0f) ? w_up : 0.0f) + ((w_dn < 0.0f) ? (-w_dn) : 0.0f);

        float at = -ct_up - w_a, ct = -ct_dn - w_c_, bt = hnf + ct_up + ct_dn + w_b;
        if (k == 0) {
            float inv_b = 1.0f / bt;
            up_t = ct * inv_b; rhs_t = (float)heat_k * inv_b;
        } else {
            float inv_d = 1.0f / (bt - at * up_t);
            up_t = ct * inv_d; rhs_t = ((float)heat_k - at * rhs_t) * inv_d;
        }
        cp_t[k] = up_t; x_t[k] = rhs_t;

        float as_ = -cs_up - w_a, cs_ = -cs_dn - w_c_, bs_ = hnf + cs_up + cs_dn + w_b;
        if (k == 0) {
            float inv_b = 1.0f / bs_;
            up_s = cs_ * inv_b; rhs_s = (float)sal_k * inv_b;
        } else {
            float inv_d = 1.0f / (bs_ - as_ * up_s);
            up_s = cs_ * inv_d; rhs_s = ((float)sal_k - as_ * rhs_s) * inv_d;
        }
        cp_s[k] = up_s; x_s[k] = rhs_s;

        ct_up = ct_dn; cs_up = cs_dn; w_up = w_dn;
    }

    // Back-substitute IN PLACE into x_t, x_s from the local hn_arr
    double col_heat_aft = 0.0, col_sal_aft = 0.0;
    float st_v = x_t[kbot], ss_v = x_s[kbot];
    col_heat_aft += hn_arr[kbot] * (double)st_v;
    col_sal_aft  += hn_arr[kbot] * (double)ss_v;
    for (int k = kbot - 1; k >= 0; --k) {
        st_v = x_t[k] - cp_t[k] * st_v;
        ss_v = x_s[k] - cp_s[k] * ss_v;
        x_t[k] = st_v; x_s[k] = ss_v;
        double hnk = hn_arr[k];
        col_heat_aft += hnk * (double)st_v;
        col_sal_aft  += hnk * (double)ss_v;
    }
    double inv_ha = 0.0;
    if (col_h_aft > 0.0) {
        inv_ha = (double)(1.0f / (float)col_h_aft);
        inv_ha *= (2.0 - col_h_aft * inv_ha);
        inv_ha *= (2.0 - col_h_aft * inv_ha);
    }
    double corr_t = (col_heat_bef - col_heat_aft) * inv_ha;
    double corr_s = (col_sal_bef  - col_sal_aft)  * inv_ha;
    for (int k = 0; k < kw; ++k) {
        long long idx = (long long)k * plane + col;
        theta_c[idx] = (double)x_t[k] + corr_t;
        salt_c[idx]  = (double)x_s[k] + corr_s;
    }
}

// Surface forcing and the paired (theta, salt) vertical solve, binary64
extern "C" __global__ void ocean_tracer_sfc_and_vdiff_pair_f64(
    const double* __restrict__ theta_a,
    const double* __restrict__ salt_a,
    const double* __restrict__ vol_a,
    const double* __restrict__ zw,
    const double* __restrict__ s_old,
    const double* __restrict__ area,
    const double* __restrict__ q_sw,
    const double* __restrict__ q_ns,
    const double* __restrict__ sflux,
    const double* __restrict__ nonlocal,
    const double* __restrict__ w_imp,
    const double* __restrict__ kappa_t,
    const double* __restrict__ kappa_s,
    const int* __restrict__ kmt,
    double* __restrict__ theta_c,
    double* __restrict__ salt_c,
    double* __restrict__ hh_new_out,
    int nz, int ny, int nx,
    double dt, double rc, double jerlov_r, double inv_z1, double inv_z2)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    int kw = kmt[col];
    if (kw <= 0) return;  // dry column: theta_c, salt_c and hh_new_out hold zeros there

    double s_c = s_old[col];
    double ar = area[col];
    double qsw_c = q_sw[col];
    double qns_c = q_ns[col];
    double sflx_c = sflux[col];
    double inv_rc = 1.0 / rc;
    int kbot = kw - 1;

    double cp_t[NZ_MAX], x_t[NZ_MAX], cp_s[NZ_MAX], x_s[NZ_MAX];
    double top_w = 1.0, nl_up = 0.0;
    double hh_cur = vol_a[col] / ar;
    double w_cur = w_imp[col];
    double hn_cur = hh_cur + dt * w_cur;

    double up_t = 0.0, rhs_t = 0.0, ct_up = 0.0;
    double up_s = 0.0, rhs_s = 0.0, cs_up = 0.0;
    double w_up = 0.0;

    for (int k = 0; k < kw; ++k) {
        long long idx = (long long)k * plane + col;
        double hh = hh_cur;
        double w_c = w_cur;
        double hn = hn_cur;
        hh_new_out[idx] = hn;

        double hn_next = 0.0, hh_next = 0.0, w_next = 0.0;
        if (k + 1 < kw) {
            long long nidx = idx + plane;
            hh_next = vol_a[nidx] / ar;
            w_next = w_imp[nidx];
            hn_next = hh_next + dt * (w_next - w_c);
        }
        hh_cur = hh_next; w_cur = w_next; hn_cur = hn_next;

        double dep = zw[idx] * s_c;
        double sw_w = jerlov_r * exp(-dep * inv_z1) + (1.0 - jerlov_r) * exp(-dep * inv_z2);
        double sw_bot = (k == kbot) ? 0.0 : sw_w;
        double sw_cell = top_w - sw_bot;
        top_w = sw_w;

        double nl_c = nonlocal[idx];
        double dnl = nl_up - nl_c;
        nl_up = nl_c;

        double src = qsw_c * sw_cell + (k == 0 ? qns_c : 0.0) + qns_c * dnl;
        double ssrc = (k == 0 ? sflx_c : 0.0) + sflx_c * dnl;
        double heat_k = hh * theta_a[idx] + dt * src * inv_rc;
        double sal_k  = hh * salt_a[idx]  + dt * ssrc;

        double ct_dn = 0.0, cs_dn = 0.0, w_dn = 0.0;
        if (k + 1 < kw && hn_next > 0.0) {
            double delta = 0.5 * (hn + hn_next);
            ct_dn = dt * kappa_t[idx] / delta;
            cs_dn = dt * kappa_s[idx] / delta;
            w_dn = dt * w_c;
        }
        double w_a = (w_up < 0.0) ? (-w_up) : 0.0;
        double w_c_ = (w_dn > 0.0) ? w_dn : 0.0;
        double w_b = ((w_up > 0.0) ? w_up : 0.0) + ((w_dn < 0.0) ? (-w_dn) : 0.0);

        double at = -ct_up - w_a, ct = -ct_dn - w_c_, bt = hn + ct_up + ct_dn + w_b;
        if (k == 0) {
            up_t = ct / bt; rhs_t = heat_k / bt;
        } else {
            double dg = bt - at * up_t;
            up_t = ct / dg; rhs_t = (heat_k - at * rhs_t) / dg;
        }
        cp_t[k] = up_t; x_t[k] = rhs_t;

        double as_ = -cs_up - w_a, cs_ = -cs_dn - w_c_, bs_ = hn + cs_up + cs_dn + w_b;
        if (k == 0) {
            up_s = cs_ / bs_; rhs_s = sal_k / bs_;
        } else {
            double dg = bs_ - as_ * up_s;
            up_s = cs_ / dg; rhs_s = (sal_k - as_ * rhs_s) / dg;
        }
        cp_s[k] = up_s; x_s[k] = rhs_s;

        ct_up = ct_dn; cs_up = cs_dn; w_up = w_dn;
    }

    double st_v = x_t[kbot], ss_v = x_s[kbot];
    long long lidx = (long long)kbot * plane + col;
    theta_c[lidx] = st_v; salt_c[lidx] = ss_v;
    for (int k = kbot - 1; k >= 0; --k) {
        st_v = x_t[k] - cp_t[k] * st_v;
        ss_v = x_s[k] - cp_s[k] * ss_v;
        long long idx = (long long)k * plane + col;
        theta_c[idx] = st_v; salt_c[idx] = ss_v;
    }
}

// Single-pass 2D shared-memory XY horizontal diffusion (fluxes in shared memory; a tile with no wet cell is skipped)
extern "C" __global__ void hdiff_xy_fused_mixed_smem(
    const double* __restrict__ th_in, const double* __restrict__ sa_in,
    const double* __restrict__ vol,
    const float* __restrict__ dzu, const double* __restrict__ su,
    const float* __restrict__ dzv, const double* __restrict__ sv,
    const float* __restrict__ dyu, const float* __restrict__ dxu,
    const float* __restrict__ dxv, const float* __restrict__ dyv,
    const unsigned char* __restrict__ um,
    const unsigned char* __restrict__ vm,
    const unsigned char* __restrict__ tm,
    double* __restrict__ th_out, double* __restrict__ sa_out,
    int nz, int ny, int nx, int tripolar, float kappa_h, double dt)
{
    // Grid: ((nx+31)/32, (ny+15)/16, nz), Block: (32, 16, 1)
    const int k = blockIdx.z;
    const int j0 = blockIdx.y * 16;
    const int i0 = blockIdx.x * 32;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int gi = i0 + tx;
    const int gj = j0 + ty;
    const long long base = (long long)k * ny * nx;

    __shared__ int any_wet;
    if (tx == 0 && ty == 0) any_wet = 0;
    __syncthreads();
    unsigned char tm_self = (gi < nx && gj < ny) ? tm[base + (long long)gj * nx + gi] : 0;
    if (__any_sync(0xffffffffu, tm_self != 0) && tx == 0) atomicOr(&any_wet, 1);
    __syncthreads();
    if (!any_wet) return;  // 100% dry/rock tile: ws is pre-zeroed!

    __shared__ float s_th[18][34];
    __shared__ float s_sa[18][34];
    const int tid = ty * 32 + tx;  // 0..511
    for (int idx_s = tid; idx_s < 18 * 34; idx_s += 512) {
        int r = idx_s / 34;
        int c = idx_s - r * 34;
        int lj = j0 + r - 1;
        int li = (i0 + c - 1) % nx;
        if (li < 0) li += nx;
        if (lj < 0) {
            s_th[r][c] = 0.0f; s_sa[r][c] = 0.0f;
        } else if (lj < ny) {
            long long gidx = base + (long long)lj * nx + li;
            s_th[r][c] = (float)th_in[gidx];
            s_sa[r][c] = (float)sa_in[gidx];
        } else if (tripolar) {
            int pi = nx - 1 - li;
            long long gidx = base + (long long)(ny - 1) * nx + pi;
            s_th[r][c] = (float)th_in[gidx];
            s_sa[r][c] = (float)sa_in[gidx];
        } else {
            s_th[r][c] = 0.0f; s_sa[r][c] = 0.0f;
        }
    }
    __syncthreads();

    if (!tm_self) return;  // dry cell: the workspace holds zeros there
    long long idx = base + (long long)gj * nx + gi;
    int r2 = gj * nx + gi;
    int im = (gi > 0) ? (gi - 1) : (nx - 1);
    int r2_w = gj * nx + im;
    long long idx_w = base + r2_w;

    float th_c = s_th[ty + 1][tx + 1];
    float sa_c = s_sa[ty + 1][tx + 1];

    // X fluxes (exact telescoping: fx_e uses (gj, gi), fx_w uses (gj, im))
    float fx_th_e = 0.0f, fx_sa_e = 0.0f;
    if (um[idx]) {
        float cx = -kappa_h * (dzu[idx] * (float)su[r2]) * dyu[r2] / dxu[r2];
        fx_th_e = cx * (s_th[ty + 1][tx + 2] - th_c);
        fx_sa_e = cx * (s_sa[ty + 1][tx + 2] - sa_c);
    }
    float fx_th_w = 0.0f, fx_sa_w = 0.0f;
    if (um[idx_w]) {
        float cx = -kappa_h * (dzu[idx_w] * (float)su[r2_w]) * dyu[r2_w] / dxu[r2_w];
        fx_th_w = cx * (th_c - s_th[ty + 1][tx]);
        fx_sa_w = cx * (sa_c - s_sa[ty + 1][tx]);
    }

    // Y fluxes (exact telescoping: fy_n uses (gj, gi), fy_s uses (gj-1, gi))
    // On north fold gj == ny - 1, enforce exact antisymmetry 0.5*(fy(i) - fy(nx-1-i)) (the fold's flux cancels exactly)
    float fy_th_n = 0.0f, fy_sa_n = 0.0f;
    if (vm[idx]) {
        float cy = -kappa_h * (dzv[idx] * (float)sv[r2]) * dxv[r2] / dyv[r2];
        fy_th_n = cy * (s_th[ty + 2][tx + 1] - th_c);
        fy_sa_n = cy * (s_sa[ty + 2][tx + 1] - sa_c);
        if (gj == ny - 1 && tripolar) {
            int pi = nx - 1 - gi;
            int r2p = gj * nx + pi;
            long long idx_p = base + r2p;
            float fth_p = 0.0f, fsa_p = 0.0f;
            if (vm[idx_p]) {
                float cyp = -kappa_h * (dzv[idx_p] * (float)sv[r2p]) * dxv[r2p] / dyv[r2p];
                fth_p = cyp * (th_c - s_th[ty + 2][tx + 1]);
                fsa_p = cyp * (sa_c - s_sa[ty + 2][tx + 1]);
            }
            fy_th_n = 0.5f * (fy_th_n - fth_p);
            fy_sa_n = 0.5f * (fy_sa_n - fsa_p);
        }
    }
    float fy_th_s = 0.0f, fy_sa_s = 0.0f;
    if (gj > 0) {
        int r2_s = (gj - 1) * nx + gi;
        long long idx_s = base + r2_s;
        if (vm[idx_s]) {
            float cy = -kappa_h * (dzv[idx_s] * (float)sv[r2_s]) * dxv[r2_s] / dyv[r2_s];
            fy_th_s = cy * (th_c - s_th[ty][tx + 1]);
            fy_sa_s = cy * (sa_c - s_sa[ty][tx + 1]);
        }
    }

    double v = vol[idx];
    double inv_v = 0.0;
    if (v > 0.0) {
        inv_v = (double)(1.0f / (float)v);
        inv_v *= (2.0 - v * inv_v);
        inv_v *= (2.0 - v * inv_v);
    }
    double d_th = ((double)fx_th_e - (double)fx_th_w) + ((double)fy_th_n - (double)fy_th_s);
    double d_sa = ((double)fx_sa_e - (double)fx_sa_w) + ((double)fy_sa_n - (double)fy_sa_s);
    th_out[idx] = (v * th_in[idx] - dt * d_th) * inv_v;
    sa_out[idx] = (v * sa_in[idx] - dt * d_sa) * inv_v;
}

"""


@lru_cache(maxsize=1)
def _f32_module():
    """The mixed-precision step's binary32 kernels, with fast math."""
    import cupy as cp
    mod = cp.RawModule(code=_F32_SRC, options=("-std=c++17", "--use_fast_math"))
    mod.compile()
    return mod


@lru_cache(maxsize=1)
def _f32_ieee_module():
    """The same sources without fast math, for the binary64 step's momentum solve (binary32 as the momentum
    is, with IEEE division and no flush to zero, as the array solve it replaces)."""
    import cupy as cp
    mod = cp.RawModule(code=_F32_SRC, options=("-std=c++17",))
    mod.compile()
    return mod


@lru_cache(maxsize=1)
def _f64_module():
    import cupy as cp
    mod = cp.RawModule(code=_F64_SRC, options=("-std=c++17",))
    mod.compile()
    return mod


def _static_cache(model):
    cache = getattr(model, "_fused_static", None)
    if cache is not None:
        return cache
    cp = model.xp
    g, g32 = model.g, model.g32
    ny, nx = model.grid.ny, model.grid.nx
    from ._fused_step_kernels import _c2_f32, _c2_f64, _u8
    cache = {
        "dzt64": cp.ascontiguousarray(g["dzt"], dtype=cp.float64),
        "dzt32": cp.ascontiguousarray(g["dzt"], dtype=cp.float32),
        "dzu32": cp.ascontiguousarray(g["dzu"], dtype=cp.float32),
        "dzv32": cp.ascontiguousarray(g["dzv"], dtype=cp.float32),
        "zc64": cp.ascontiguousarray(model.zc, dtype=cp.float64),
        "zc32": cp.ascontiguousarray(model.zc, dtype=cp.float32),
        "zw64": cp.ascontiguousarray(model.zw, dtype=cp.float64),
        "zw32": cp.ascontiguousarray(model.zw, dtype=cp.float32),
        "p_ref64": cp.ascontiguousarray(model.p_ref.reshape(-1), dtype=cp.float64),
        "p_ref32": cp.ascontiguousarray(model.p_ref.reshape(-1), dtype=cp.float32),
        "p_ref64": cp.ascontiguousarray(model.p_ref.reshape(-1), dtype=cp.float64),
        "dz_nom32": cp.ascontiguousarray(g32["dz_nom"].reshape(-1), dtype=cp.float32),
        "dxu32": _c2_f32(cp, g32["dxu"], ny, nx),
        "dyu32": _c2_f32(cp, g32["dyu"], ny, nx),
        "dxv32": _c2_f32(cp, g32["dxv"], ny, nx),
        "dyv32": _c2_f32(cp, g32["dyv"], ny, nx),
        "area_q32": _c2_f32(cp, g32["area_q"], ny, nx),
        "f_q32": _c2_f32(cp, g32["f_q"], ny, nx),
        "area64": _c2_f64(cp, g["area"], ny, nx),
        "dyu64": _c2_f64(cp, g["dyu"], ny, nx),
        "dxv64": _c2_f64(cp, g["dxv"], ny, nx),
        "kmt": cp.ascontiguousarray(g["kmt"], dtype=cp.int32),
        "tm": _u8(cp, g["tmask"]),
        "um": _u8(cp, g["umask"]),
        "vm": _u8(cp, g["vmask"]),
        "umb": _u8(cp, g["Hu"] > 0),
        "vmb": _u8(cp, g["Hv"] > 0),
    }
    model._fused_static = cache
    return cache


def ocean_pre_kpp_mixed_f32_cuda(model, s_old, u, v, ws: OceanWorkspace):
    cp = model.xp
    p = model.p
    nz, ny, nx = u.shape
    c = _static_cache(model)
    plane = ny * nx
    _f32_module().get_function("ocean_pre_kpp_mixed_f32")(
        ((plane + 255) // 256,), (256,),
        (c["dzt64"], c["zc32"], c["zw32"],
         cp.ascontiguousarray(s_old, dtype=cp.float64),
         cp.ascontiguousarray(u, dtype=cp.float32),
         cp.ascontiguousarray(v, dtype=cp.float32),
         c["kmt"], c["tm"], ws.h, ws.depth_t, ws.depth_w, ws.sw_w, ws.uT, ws.vT,
         np.int32(nz), np.int32(ny), np.int32(nx),
         np.float32(p.jerlov_r), np.float32(1.0 / p.jerlov_z1), np.float32(1.0 / p.jerlov_z2)),
    )
    return ws.h, ws.depth_t, ws.depth_w, ws.sw_w, ws.uT, ws.vT


def ocean_eos_n2_out_f32_cuda(model, theta, salt, rho_ref, ws: OceanWorkspace):
    cp = model.xp
    nz, ny, nx = theta.shape
    c = _static_cache(model)
    plane = ny * nx
    _f64_module().get_function("ocean_eos_n2_out_f32")(
        ((plane + 255) // 256,), (256,),
        (cp.ascontiguousarray(theta, dtype=cp.float64),
         cp.ascontiguousarray(salt, dtype=cp.float64),
         cp.ascontiguousarray(rho_ref.reshape(-1), dtype=cp.float64),
         c["p_ref64"], ws.h, c["kmt"],
         ws.rhop, ws.r_t, ws.r_s, ws.n2,
         np.int32(nz), np.int32(ny), np.int32(nx), np.float64(GRAVITY / RHO0)),
    )
    return ws.rhop, ws.r_t, ws.r_s, ws.n2


def ocean_eos_n2_f64_cuda(model, theta, salt, rho_ref, h, ws: OceanWorkspace):
    cp = model.xp
    nz, ny, nx = theta.shape
    c = _static_cache(model)
    plane = ny * nx
    _f64_module().get_function("ocean_eos_n2_f64_col")(
        ((plane + 255) // 256,), (256,),
        (cp.ascontiguousarray(theta, dtype=cp.float64),
         cp.ascontiguousarray(salt, dtype=cp.float64),
         cp.ascontiguousarray(rho_ref.reshape(-1), dtype=cp.float64),
         c["p_ref64"], cp.ascontiguousarray(h, dtype=cp.float64), c["kmt"],
         ws.rhop, ws.r_t, ws.r_s, ws.n2,
         np.int32(nz), np.int32(ny), np.int32(nx), np.float64(GRAVITY / RHO0)),
    )
    return ws.rhop, ws.r_t, ws.r_s, ws.n2


def ocean_viscosity_v2_cuda(model, u, v, um, vm, tm, do_lap: bool, do_bih: bool, ws: OceanWorkspace):
    """The fused viscosity writing into the workspace."""
    import math
    cp = model.xp
    g32, p = model.g32, model.p
    nz, ny, nx = u.shape
    from ._fused_step_kernels import _visc_mod, _c2_f32, _u8
    cache = getattr(model, "_fused_visc_cache", None)
    if cache is None:
        dxq = g32["dxq"] if model.tripolar else g32["dxv"]
        dyq = g32["dyq"] if model.tripolar else g32["dyv"]
        cache = {
            "dxt": _c2_f32(cp, g32["dxt"], ny, nx),
            "dyt": _c2_f32(cp, g32["dyt"], ny, nx),
            "dxu": _c2_f32(cp, g32["dxu"], ny, nx),
            "dyu": _c2_f32(cp, g32["dyu"], ny, nx),
            "dxv": _c2_f32(cp, g32["dxv"], ny, nx),
            "dyv": _c2_f32(cp, g32["dyv"], ny, nx),
            "dxq": _c2_f32(cp, dxq, ny, nx),
            "dyq": _c2_f32(cp, dyq, ny, nx),
            "ax": _c2_f32(cp, model.ax_static, ny, nx),
            "ay": _c2_f32(cp, model.ay_static, ny, nx),
            "vlim": _c2_f32(cp, model.visc_lim, ny, nx),
            "bdel": _c2_f32(cp, getattr(model, "bih_delta4", model.visc_lim), ny, nx),
            "blim": _c2_f32(cp, getattr(model, "bih_lim", model.visc_lim), ny, nx),
            "um": _u8(cp, um),
            "vm": _u8(cp, vm),
            "tm": _u8(cp, tm),
        }
        model._fused_visc_cache = cache

    mod = _visc_mod()
    k1 = mod.get_function("visc_lap_and_bih_pass1")
    k_fold = mod.get_function("fold_v_3d_f32")
    k2 = mod.get_function("visc_bih_pass2")

    u_c = cp.ascontiguousarray(u, dtype=cp.float32)
    v_c = cp.ascontiguousarray(v, dtype=cp.float32)
    vu = ws.vu_visc
    vv = ws.vv_visc
    Lu = ws.lap_u if do_bih else vu
    Lv = ws.lap_v if do_bih else vv
    # qp is dead during viscosity (bc_pass2 runs after viscosity); in the binary64 step it is allocated once on the workspace
    if ws.mixed:
        a4 = ws.qp if do_bih else vu
    else:
        a4_buf = getattr(ws, "_a4_f32", None)
        if a4_buf is None:
            a4_buf = cp.zeros((nz, ny, nx), dtype=cp.float32)
            ws._a4_f32 = a4_buf
        a4 = a4_buf if do_bih else vu

    ntot = nz * ny * nx
    blocks = (ntot + 255) // 256
    trip_i = 1 if model.tripolar else 0
    do_smag = 1 if (do_lap and p.visc_smag > 0.0) else 0
    smag_c2 = np.float32((p.visc_smag / math.pi) ** 2)
    bih_c2 = np.float32(p.visc_biharmonic ** 2)
    bih_min = np.float32(p.visc_biharmonic_min)

    k1((blocks,), (256,), (
        u_c, v_c, cache["tm"], cache["um"], cache["vm"],
        cache["dxt"], cache["dyt"], cache["dxu"], cache["dyu"],
        cache["dxv"], cache["dyv"], cache["dxq"], cache["dyq"],
        cache["ax"], cache["ay"], cache["vlim"], cache["bdel"], cache["blim"],
        vu, vv, Lu, Lv, a4,
        np.int32(nz), np.int32(ny), np.int32(nx), np.int32(trip_i),
        np.int32(1 if do_lap else 0), np.int32(do_smag), smag_c2,
        np.int32(1 if do_bih else 0), bih_c2, bih_min,
    ))
    half_blocks = (nz * ((nx + 1) // 2) + 255) // 256
    if model.tripolar and do_lap:
        k_fold((half_blocks,), (256,), (vv, np.int32(nz), np.int32(ny), np.int32(nx)))
    if do_bih:
        if model.tripolar:
            k_fold((half_blocks,), (256,), (Lv, np.int32(nz), np.int32(ny), np.int32(nx)))
        k2((blocks,), (256,), (
            Lu, Lv, a4, cache["tm"], cache["um"], cache["vm"],
            cache["dxt"], cache["dyt"], cache["dxu"], cache["dyu"],
            cache["dxv"], cache["dyv"], cache["dxq"], cache["dyq"],
            vu, vv, np.int32(nz), np.int32(ny), np.int32(nx), np.int32(trip_i),
            np.int32(1 if do_lap else 0),
        ))
        if model.tripolar:
            k_fold((half_blocks,), (256,), (vv, np.int32(nz), np.int32(ny), np.int32(nx)))
    return vu, vv


def ocean_mom_vdiff_pair_and_G_cuda(model, us, vs, u_old, v_old, hu, hv, nu_u, nu_v,
                                    w_adv_u, w_adv_v, tf_u, tf_v, r_bu, r_bv, r_iu, r_iv, ws: OceanWorkspace):
    cp = model.xp
    nz, ny, nx = us.shape
    plane = ny * nx
    has_w = 1 if (w_adv_u is not None) else 0
    w_u = w_adv_u if has_w else us
    w_v = w_adv_v if has_w else vs
    _f32_ieee_module().get_function("ocean_mom_vdiff_and_G_f32")(
        ((plane + 255) // 256,), (256,),
        (us, vs,
         cp.ascontiguousarray(u_old, dtype=cp.float32),
         cp.ascontiguousarray(v_old, dtype=cp.float32),
         hu, hv, nu_u, nu_v, w_u, w_v,
         cp.ascontiguousarray(tf_u, dtype=cp.float32),
         cp.ascontiguousarray(tf_v, dtype=cp.float32),
         cp.ascontiguousarray(r_bu, dtype=cp.float32),
         cp.ascontiguousarray(r_bv, dtype=cp.float32),
         cp.ascontiguousarray(r_iu, dtype=cp.float32),
         cp.ascontiguousarray(r_iv, dtype=cp.float32),
         ws.uss, ws.vss, ws.GU, ws.GV,
         np.int32(nz), np.int32(ny), np.int32(nx), np.int32(has_w), np.float32(model.p.dt)),
    )
    if model.tripolar:
        from ._fused_step_kernels import _visc_mod
        half_blocks = (nz * ((nx + 1) // 2) + 255) // 256
        _visc_mod().get_function("fold_v_3d_f32")(
            (half_blocks,), (256,), (ws.vss, np.int32(nz), np.int32(ny), np.int32(nx))
        )
        ws.GV[-1, :] = (hv[:, -1, :] * (ws.vss[:, -1, :] - v_old[:, -1, :])).sum(axis=0, dtype=cp.float64) / model.p.dt
    return ws.uss, ws.vss, ws.GU, ws.GV


def ocean_bt_recon_v2_cuda(model, uss, vss, U, V, Um, Vm, s_old, s_new, ws: OceanWorkspace):
    cp = model.xp
    nz, ny, nx = uss.shape
    c = _static_cache(model)
    from ._fused_step_kernels import _ocean_mod, _visc_mod
    ker = _ocean_mod().get_function("ocean_bt_recon_transports")
    k_fv32 = _visc_mod().get_function("fold_v_3d_f32")
    k_fv64 = _ocean_mod().get_function("fold_v_3d_f64")

    u_new = cp.empty_like(uss)
    v_new = cp.empty_like(vss)
    plane = ny * nx
    trip_i = 1 if model.tripolar else 0
    ker(((plane + 255) // 256,), (256,), (
        uss, vss,
        cp.ascontiguousarray(U, dtype=cp.float64),
        cp.ascontiguousarray(V, dtype=cp.float64),
        cp.ascontiguousarray(Um, dtype=cp.float64),
        cp.ascontiguousarray(Vm, dtype=cp.float64),
        cp.ascontiguousarray(s_old, dtype=cp.float64),
        cp.ascontiguousarray(s_new, dtype=cp.float64),
        c["dzt64"], c["dzu32"], c["dzv32"],
        c["dyu64"], c["dxv64"], c["area64"],
        c["tm"], c["um"], c["vm"], c["umb"], c["vmb"],
        u_new, v_new, ws.Tx, ws.Ty, ws.vol0, ws.h_new,
        np.int32(nz), np.int32(ny), np.int32(nx), np.int32(trip_i),
    ))
    if model.tripolar:
        half_blocks = (nz * ((nx + 1) // 2) + 255) // 256
        k_fv32((half_blocks,), (256,), (v_new, np.int32(nz), np.int32(ny), np.int32(nx)))
        k_fv64((half_blocks,), (256,), (ws.Ty, np.int32(nz), np.int32(ny), np.int32(nx)))
    return u_new, v_new, ws.Tx, ws.Ty, ws.vol0, ws.h_new


def vertical_continuity_mixed_cuda(model, Tx, Ty, h, h_new, dt: float, cmax: float, do_adv: bool, ws: OceanWorkspace):
    nz, ny, nx = h.shape
    c = _static_cache(model)
    plane = ny * nx
    _f64_module().get_function("vertical_continuity_mixed_col")(
        ((plane + 255) // 256,), (256,),
        (Tx, Ty, h, h_new, c["area64"], c["kmt"],
         ws.w_store, ws.w_imp, ws.Tz, ws.vol_res,
         np.int32(nz), np.int32(ny), np.int32(nx),
         np.float64(dt), np.float32(cmax), np.int32(1 if do_adv else 0)),
    )
    return ws.w_store, ws.w_imp, ws.Tz, ws.vol_res


def ocean_advect_mixed_v2_cuda(model, theta, salt, vol, Tx, Ty, Tz, order: int, ws: OceanWorkspace):
    """The mixed step's unsplit 3-D tracer advection: binary32 MC face fluxes into dead workspace slots,
    exact north-fold antisymmetry, and binary64 3-D flux divergence down to kmt."""
    del order  # unsplit 3-D advection is direction-order invariant
    cp = model.xp
    nz, ny, nx = theta.shape
    c = _static_cache(model)
    f64mod = _f64_module()

    kxy = f64mod.get_function("advect_xy_unsplit_mixed_smem")
    kfold = f64mod.get_function("advect_fold_fy_pair_f32")
    kz = f64mod.get_function("advect_z_update_unsplit_mixed_col")

    plane = ny * nx
    trip_i = 1 if model.tripolar else 0
    dt = float(model.p.dt)

    th_in = cp.ascontiguousarray(theta, dtype=cp.float64)
    sa_in = cp.ascontiguousarray(salt, dtype=cp.float64)
    vo_in = vol  # ws.vol0
    # Dead binary32 workspace slots during tracer advection (vT is w_imp and stays untouched).
    fx_th, fx_sa, fy_th, fy_sa = ws.depth_t, ws.depth_w, ws.sw_w, ws.uT
    th_out, sa_out, vo_out = ws.th_buf0, ws.sa_buf0, ws.vo_buf0

    kxy(((nx + 31) // 32, (ny + 15) // 16, nz), (32, 16, 1), (
        th_in, sa_in, vo_in, Tx, Ty, c["tm"], c["um"], c["vm"],
        fx_th, fx_sa, fy_th, fy_sa,
        np.int32(nz), np.int32(ny), np.int32(nx), np.int32(trip_i), np.float32(dt),
    ))
    if model.tripolar:
        half = (nx + 1) // 2
        kfold(((nz * half + 255) // 256,), (256,), (
            fy_th, fy_sa, c["vm"], np.int32(nz), np.int32(ny), np.int32(nx),
        ))
    kz(((plane + 255) // 256,), (256,), (
        th_in, sa_in, vo_in, Tx, Ty, Tz,
        fx_th, fx_sa, fy_th, fy_sa, c["um"], c["vm"], c["kmt"],
        th_out, sa_out, vo_out, np.int32(nz), np.int32(ny), np.int32(nx), np.float64(dt),
    ))
    return th_out, sa_out, vo_out


def ocean_hdiff_mixed_v2_cuda(model, theta_a, salt_a, vol_a, su_n, sv_n, ws: OceanWorkspace):
    """The mixed step's horizontal diffusion in one pass (2-D tiles; a tile with no wet cell is skipped)."""
    cp = model.xp
    nz, ny, nx = theta_a.shape
    c = _static_cache(model)
    trip_i = 1 if model.tripolar else 0
    th_out = ws.th_buf1 if (theta_a.data.ptr == ws.th_buf0.data.ptr) else ws.th_buf0
    sa_out = ws.sa_buf1 if (salt_a.data.ptr == ws.sa_buf0.data.ptr) else ws.sa_buf0
    _f64_module().get_function("hdiff_xy_fused_mixed_smem")(
        ((nx + 31) // 32, (ny + 15) // 16, nz), (32, 16, 1),
        (theta_a, salt_a, vol_a,
         c["dzu32"], cp.ascontiguousarray(su_n, dtype=cp.float64),
         c["dzv32"], cp.ascontiguousarray(sv_n, dtype=cp.float64),
         c["dyu32"], c["dxu32"], c["dxv32"], c["dyv32"],
         c["um"], c["vm"], c["tm"],
         th_out, sa_out,
         np.int32(nz), np.int32(ny), np.int32(nx), np.int32(trip_i),
         np.float32(model.p.kappa_h), np.float64(model.p.dt)),
    )
    return th_out, sa_out


def ocean_tracer_sfc_and_vdiff_pair_mixed_cuda(
    model, theta_a, salt_a, vol_a, s_old, q_sw, q_ns, sflux,
    nonlocal_arr, w_imp, kappa_t, kappa_s, ws: OceanWorkspace,
    out_th=None, out_sa=None,
):
    cp = model.xp
    p = model.p
    nz, ny, nx = theta_a.shape
    c = _static_cache(model)
    from ._fused_step_kernels import _c2_f64
    theta_c = out_th if (out_th is not None and out_th.data.ptr != theta_a.data.ptr) else cp.zeros_like(theta_a)
    salt_c = out_sa if (out_sa is not None and out_sa.data.ptr != salt_a.data.ptr) else cp.zeros_like(salt_a)
    plane = ny * nx
    _f64_module().get_function("ocean_tracer_sfc_and_vdiff_pair_mixed")(
        ((plane + 255) // 256,), (256,),
        (theta_a, salt_a, vol_a, c["zw32"],
         cp.ascontiguousarray(s_old, dtype=cp.float64), c["area64"],
         _c2_f64(cp, q_sw, ny, nx), _c2_f64(cp, q_ns, ny, nx), _c2_f64(cp, sflux, ny, nx),
         nonlocal_arr, w_imp, kappa_t, kappa_s,
         c["kmt"], theta_c, salt_c, ws.h_new,
         np.int32(nz), np.int32(ny), np.int32(nx),
         np.float64(p.dt), np.float64(RHO0 * CP0),
         np.float32(p.jerlov_r), np.float32(1.0 / p.jerlov_z1), np.float32(1.0 / p.jerlov_z2)),
    )
    return theta_c, salt_c, ws.h_new


def ocean_tracer_sfc_and_vdiff_pair_f64_cuda(
    model, theta_a, salt_a, vol_a, s_old, q_sw, q_ns, sflux,
    nonlocal_arr, w_imp, kappa_t, kappa_s, ws: OceanWorkspace,
    out_th=None, out_sa=None,
):
    cp = model.xp
    p = model.p
    nz, ny, nx = theta_a.shape
    c = _static_cache(model)
    from ._fused_step_kernels import _c2_f64
    theta_c = out_th if (out_th is not None and out_th.data.ptr != theta_a.data.ptr) else cp.zeros_like(theta_a)
    salt_c = out_sa if (out_sa is not None and out_sa.data.ptr != salt_a.data.ptr) else cp.zeros_like(salt_a)
    plane = ny * nx
    _f64_module().get_function("ocean_tracer_sfc_and_vdiff_pair_f64")(
        ((plane + 255) // 256,), (256,),
        (cp.ascontiguousarray(theta_a, dtype=cp.float64),
         cp.ascontiguousarray(salt_a, dtype=cp.float64),
         cp.ascontiguousarray(vol_a, dtype=cp.float64),
         c["zw64"], cp.ascontiguousarray(s_old, dtype=cp.float64), c["area64"],
         _c2_f64(cp, q_sw, ny, nx), _c2_f64(cp, q_ns, ny, nx), _c2_f64(cp, sflux, ny, nx),
         cp.ascontiguousarray(nonlocal_arr, dtype=cp.float64),
         cp.ascontiguousarray(w_imp, dtype=cp.float64),
         cp.ascontiguousarray(kappa_t, dtype=cp.float64),
         cp.ascontiguousarray(kappa_s, dtype=cp.float64),
         c["kmt"], theta_c, salt_c, ws.h_new,
         np.int32(nz), np.int32(ny), np.int32(nx),
         np.float64(p.dt), np.float64(RHO0 * CP0),
         np.float64(p.jerlov_r), np.float64(1.0 / p.jerlov_z1), np.float64(1.0 / p.jerlov_z2)),
    )
    return theta_c, salt_c, ws.h_new

