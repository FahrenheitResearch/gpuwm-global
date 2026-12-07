# SPDX-License-Identifier: Apache-2.0
"""Fused CUDA kernels of the tripolar ocean step and the 5-category sea ice, imported only under the fast
switch (fast_switches.py: on by default on a tripolar grid on a card; ``GPUWM_OCEAN_FAST_CUDA=0`` and strict
numerics take the earlier array kernels).

* binary64 (``GPUWM_OCEAN_FAST_CUDA``, the default): the Laplacian and biharmonic viscosity (binary32, the momentum's
  own precision), N^2, the baroclinic momentum tendencies with AB3 and the vertical-viscosity coefficients,
  the barotropic-baroclinic reconciliation and the tracer transports, the pre-KPP depths, shortwave and
  T-point velocities, the tracers' surface forcing, and the sea ice's advection of every category and layer
  in one pass, its ridging and rebinning, and its thermodynamics.  Each is held to the array code it replaces
  (tests/test_ocean_dyn_fused_kernels.py): the same values to rounding (other orders of summation, products
  fused with their sums), the rebinning without ridging byte for byte.  The sea-ice kernels take
  sea_ice_mevp.py's and grid.py's constants (_ice_source); the viscosity takes the array code's corner
  averages across the north fold (nj of ex).
* binary32 parts (``ARWEN_OCEAN_MIXED_PREC=1``): the equation of state and N^2, the tracer advection and
  horizontal diffusion fluxes and the tracers' vertical solve, each with its flux divergence, volume and
  column integral kept in binary64 so heat, salt and volume close as before.
"""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np

from .grid import CP0, GRAVITY, RHO0


# ============================================================================
# 1. FUSED LAPLACIAN + BIHARMONIC SMAGORINSKY VISCOSITY (FP32, EXACT FOLD)
# ============================================================================

_VISC_SRC = r"""
__device__ __forceinline__ int ex_i(int i, int nx) { return (i + 1 < nx) ? (i + 1) : 0; }
__device__ __forceinline__ int wx_i(int i, int nx) { return (i > 0) ? (i - 1) : (nx - 1); }

__device__ __forceinline__ float read_nj_t_f32(const float* a, int k, int j, int i, int ny, int nx, int tripolar) {
    if (j + 1 < ny) return a[((long long)k * ny + (j + 1)) * nx + i];
    if (tripolar)   return a[((long long)k * ny + (ny - 1)) * nx + (nx - 1 - i)];
    return 0.0f;
}

// nj(ex(a)) of the array code at a corner's north-east T-cell: on the fold row the two shifts do not commute
// (ex first, then the fold partner of that cell: (nx - i) % nx), and the corner averages take them in that order
__device__ __forceinline__ float read_nj_ex_t2d_f32(const float* a, int j, int i, int ny, int nx, int tripolar) {
    if (j + 1 < ny) return a[(j + 1) * nx + ((i + 1 < nx) ? (i + 1) : 0)];
    if (tripolar)   return a[(ny - 1) * nx + ((nx - i) % nx)];
    return 0.0f;
}

__device__ __forceinline__ float read_nj_ex_t_f32(const float* a, int k, int j, int i, int ny, int nx, int tripolar) {
    if (j + 1 < ny) return a[((long long)k * ny + (j + 1)) * nx + ((i + 1 < nx) ? (i + 1) : 0)];
    if (tripolar)   return a[((long long)k * ny + (ny - 1)) * nx + ((nx - i) % nx)];
    return 0.0f;
}

__device__ __forceinline__ float read_nj_t2d_f32(const float* a, int j, int i, int ny, int nx, int tripolar) {
    if (j + 1 < ny) return a[(j + 1) * nx + i];
    if (tripolar)   return a[(ny - 1) * nx + (nx - 1 - i)];
    return 0.0f;
}

__device__ __forceinline__ float read_nj_uv_f32(const float* u, int k, int j, int i, int ny, int nx, int tripolar) {
    if (j + 1 < ny) return u[((long long)k * ny + (j + 1)) * nx + i];
    if (tripolar) {
        int ip = (nx - 2 - i);
        if (ip < 0) ip += nx;
        return -u[((long long)k * ny + (ny - 1)) * nx + ip];
    }
    return 0.0f;
}

__device__ __forceinline__ unsigned char read_nj_us_u8(const unsigned char* m, int k, int j, int i, int ny, int nx, int tripolar) {
    if (j + 1 < ny) return m[((long long)k * ny + (j + 1)) * nx + i];
    if (tripolar) {
        int ip = (nx - 2 - i);
        if (ip < 0) ip += nx;
        return m[((long long)k * ny + (ny - 1)) * nx + ip];
    }
    return 0;
}

extern "C" __global__ void visc_lap_and_bih_pass1(
    const float* __restrict__ u,
    const float* __restrict__ v,
    const unsigned char* __restrict__ tm,
    const unsigned char* __restrict__ um,
    const unsigned char* __restrict__ vm,
    const float* __restrict__ dxt,
    const float* __restrict__ dyt,
    const float* __restrict__ dxu,
    const float* __restrict__ dyu,
    const float* __restrict__ dxv,
    const float* __restrict__ dyv,
    const float* __restrict__ dxq,
    const float* __restrict__ dyq,
    const float* __restrict__ ax_static,
    const float* __restrict__ ay_static,
    const float* __restrict__ visc_lim,
    const float* __restrict__ bih_delta4,
    const float* __restrict__ bih_lim,
    float* __restrict__ vu_out,
    float* __restrict__ vv_out,
    float* __restrict__ Lu_out,
    float* __restrict__ Lv_out,
    float* __restrict__ a4_out,
    int nz, int ny, int nx, int tripolar,
    int do_lap, int do_smag, float smag_c2,
    int do_bih, float bih_c2, float bih_min)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long ntot = (long long)nz * ny * nx;
    if (idx >= ntot) return;
    int plane = ny * nx;
    int k = (int)(idx / plane);
    int rem = (int)(idx - (long long)k * plane);
    int j = rem / nx;
    int i = rem - j * nx;
    int ij = rem;
    long long base = (long long)k * plane;

    int ip = ex_i(i, nx);
    int im = wx_i(i, nx);

    auto get_u = [&](int jj, int ii) -> float { return u[base + jj * nx + ii]; };
    auto get_v = [&](int jj, int ii) -> float { return v[base + jj * nx + ii]; };
    auto get_um = [&](int jj, int ii) -> unsigned char { return um[base + jj * nx + ii]; };
    auto get_vm = [&](int jj, int ii) -> unsigned char { return vm[base + jj * nx + ii]; };
    auto get_tm = [&](int jj, int ii) -> unsigned char { return tm[base + jj * nx + ii]; };

    auto dS_at = [&](int jj, int ii) -> float {
        int iip = ex_i(ii, nx);
        unsigned char um_c = get_um(jj, ii);
        unsigned char um_n = read_nj_us_u8(um, k, jj, ii, ny, nx, tripolar);
        unsigned char vm_c = get_vm(jj, ii);
        unsigned char vm_e = get_vm(jj, iip);
        if (!(um_c & um_n & vm_c & vm_e)) return 0.0f;
        float un = read_nj_uv_f32(u, k, jj, ii, ny, nx, tripolar);
        float uc = get_u(jj, ii);
        float ve = get_v(jj, iip);
        float vc = get_v(jj, ii);
        int qij = jj * nx + ii;
        return (un - uc) / dyq[qij] + (ve - vc) / dxq[qij];
    };

    auto axT_at = [&](int jj, int ii) -> float {
        int tij = jj * nx + ii;
        float ax = ax_static[tij];
        if (!do_smag) return ax;
        int iim = wx_i(ii, nx);
        float dT = (get_u(jj, ii) - get_u(jj, iim)) / dxt[tij]
                 - (get_v(jj, ii) - (jj > 0 ? get_v(jj - 1, ii) : 0.0f)) / dyt[tij];
        float s00 = dS_at(jj, ii);
        float s01 = dS_at(jj, iim);
        float s10 = (jj > 0) ? dS_at(jj - 1, ii) : 0.0f;
        float s11 = (jj > 0) ? dS_at(jj - 1, iim) : 0.0f;
        float dS2 = 0.25f * (s00*s00 + s01*s01 + s10*s10 + s11*s11);
        float amag = smag_c2 * dxt[tij] * dyt[tij] * sqrtf(dT*dT + dS2);
        float lim = (1.0f / 3.0f) * visc_lim[tij];
        if (amag > lim) amag = lim;
        return (amag > ax) ? amag : ax;
    };

    if (do_bih) {
        float dT = (get_u(j, i) - get_u(j, im)) / dxt[ij]
                 - (get_v(j, i) - (j > 0 ? get_v(j - 1, i) : 0.0f)) / dyt[ij];
        float s00 = dS_at(j, i);
        float s01 = dS_at(j, im);
        float s10 = (j > 0) ? dS_at(j - 1, i) : 0.0f;
        float s11 = (j > 0) ? dS_at(j - 1, im) : 0.0f;
        float dS2 = 0.25f * (s00*s00 + s01*s01 + s10*s10 + s11*s11);
        float D = sqrtf(dT*dT + dS2);
        float a4 = bih_c2 * bih_delta4[ij] * D;
        if (a4 < bih_min) a4 = bih_min;
        float blim = bih_lim[ij];
        if (a4 > blim) a4 = blim;
        a4_out[idx] = a4;
    }

    unsigned char um_c = get_um(j, i);
    if (um_c) {
        float fx_c = get_tm(j, i)  ? (get_u(j, i)  - get_u(j, im)) / dxt[ij] : 0.0f;
        float fx_e = get_tm(j, ip) ? (get_u(j, ip) - get_u(j, i))  / dxt[j * nx + ip] : 0.0f;

        unsigned char um_n = read_nj_us_u8(um, k, j, i, ny, nx, tripolar);
        float fy_c = (um_c & um_n) ? (read_nj_uv_f32(u, k, j, i, ny, nx, tripolar) - get_u(j, i)) / dyq[ij] : 0.0f;

        float fy_s = 0.0f;
        if (j > 0) {
            unsigned char um_s = get_um(j - 1, i);
            if (um_s & um_c) {
                fy_s = (get_u(j, i) - get_u(j - 1, i)) / dyq[(j - 1) * nx + i];
            }
        }

        if (do_bih) {
            Lu_out[idx] = (fx_e - fx_c) / dxu[ij] + (fy_c - fy_s) / dyu[ij];
        }
        if (do_lap) {
            float ax_c = axT_at(j, i);
            float ax_e = axT_at(j, ip);
            float ay_c = 0.25f * (ay_static[ij] + ay_static[j * nx + ip]
                                + read_nj_t2d_f32(ay_static, j, i, ny, nx, tripolar)
                                + read_nj_ex_t2d_f32(ay_static, j, i, ny, nx, tripolar));
            float ay_s = 0.0f;
            if (j > 0) {
                int s_ij = (j - 1) * nx + i;
                ay_s = 0.25f * (ay_static[s_ij] + ay_static[(j - 1) * nx + ip]
                              + ay_static[ij] + ay_static[j * nx + ip]);
            }
            vu_out[idx] = (ax_e * fx_e - ax_c * fx_c) / dxu[ij] + (ay_c * fy_c - ay_s * fy_s) / dyu[ij];
        }
    } else {
        if (do_bih) Lu_out[idx] = 0.0f;
        if (do_lap) vu_out[idx] = 0.0f;
    }

    unsigned char vm_c = get_vm(j, i);
    if (vm_c) {
        unsigned char vm_e = get_vm(j, ip);
        unsigned char vm_w = get_vm(j, im);
        float gx_c = (vm_c & vm_e) ? (get_v(j, ip) - get_v(j, i)) / dxq[ij] : 0.0f;
        float gx_w = (vm_w & vm_c) ? (get_v(j, i) - get_v(j, im)) / dxq[j * nx + im] : 0.0f;

        float gy_c = get_tm(j, i) ? (get_v(j, i) - (j > 0 ? get_v(j - 1, i) : 0.0f)) / dyt[ij] : 0.0f;
        float gy_n = 0.0f;
        if (j + 1 < ny) {
            if (get_tm(j + 1, i)) {
                gy_n = (get_v(j + 1, i) - get_v(j, i)) / dyt[(j + 1) * nx + i];
            }
        } else if (tripolar) {
            int imir = nx - 1 - i;
            if (get_tm(ny - 1, imir)) {
                float v_mir = get_v(ny - 1, imir);
                float v_mir_s = (ny > 1) ? get_v(ny - 2, imir) : 0.0f;
                gy_n = (v_mir - v_mir_s) / dyt[(ny - 1) * nx + imir];
            }
        }

        if (do_bih) {
            Lv_out[idx] = (gx_c - gx_w) / dxv[ij] + (gy_n - gy_c) / dyv[ij];
        }
        if (do_lap) {
            float axq_c = 0.25f * (axT_at(j, i) + axT_at(j, ip)
                                 + (j + 1 < ny ? axT_at(j + 1, i) : (tripolar ? axT_at(ny - 1, nx - 1 - i) : 0.0f))
                                 + (j + 1 < ny ? axT_at(j + 1, ip) : (tripolar ? axT_at(ny - 1, (nx - i) % nx) : 0.0f)));
            float axq_w = 0.25f * (axT_at(j, im) + axT_at(j, i)
                                 + (j + 1 < ny ? axT_at(j + 1, im) : (tripolar ? axT_at(ny - 1, nx - 1 - im) : 0.0f))
                                 + (j + 1 < ny ? axT_at(j + 1, i) : (tripolar ? axT_at(ny - 1, (nx - im) % nx) : 0.0f)));
            float ay_c = ay_static[ij];
            float ay_n = read_nj_t2d_f32(ay_static, j, i, ny, nx, tripolar);
            vv_out[idx] = (axq_c * gx_c - axq_w * gx_w) / dxv[ij] + (ay_n * gy_n - ay_c * gy_c) / dyv[ij];
        }
    } else {
        if (do_bih) Lv_out[idx] = 0.0f;
        if (do_lap) vv_out[idx] = 0.0f;
    }
}

extern "C" __global__ void fold_v_3d_f32(float* __restrict__ v, int nz, int ny, int nx) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int half = (nx + 1) >> 1;
    int total = nz * half;
    if (tid >= total) return;
    int k = tid / half;
    int i = tid - k * half;
    int j = nx - 1 - i;
    long long row = ((long long)k * ny + (ny - 1)) * nx;
    float vi = v[row + i];
    float vj = v[row + j];
    float a = 0.5f * (vi - vj);
    v[row + i] = a;
    v[row + j] = -a;
}

extern "C" __global__ void visc_bih_pass2(
    const float* __restrict__ Lu,
    const float* __restrict__ Lv,
    const float* __restrict__ a4,
    const unsigned char* __restrict__ tm,
    const unsigned char* __restrict__ um,
    const unsigned char* __restrict__ vm,
    const float* __restrict__ dxt,
    const float* __restrict__ dyt,
    const float* __restrict__ dxu,
    const float* __restrict__ dyu,
    const float* __restrict__ dxv,
    const float* __restrict__ dyv,
    const float* __restrict__ dxq,
    const float* __restrict__ dyq,
    float* __restrict__ vu_inout,
    float* __restrict__ vv_inout,
    int nz, int ny, int nx, int tripolar, int add_to_out)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long ntot = (long long)nz * ny * nx;
    if (idx >= ntot) return;
    int plane = ny * nx;
    int k = (int)(idx / plane);
    int rem = (int)(idx - (long long)k * plane);
    int j = rem / nx;
    int i = rem - j * nx;
    int ij = rem;
    long long base = (long long)k * plane;
    int ip = ex_i(i, nx);
    int im = wx_i(i, nx);

    auto a4q_at = [&](int jj, int ii) -> float {
        int iip = ex_i(ii, nx);
        float a00 = a4[base + jj * nx + ii];
        float a01 = a4[base + jj * nx + iip];
        float a10 = read_nj_t_f32(a4, k, jj, ii, ny, nx, tripolar);
        float a11 = read_nj_ex_t_f32(a4, k, jj, ii, ny, nx, tripolar);
        return 0.25f * (a00 + a01 + a10 + a11);
    };

    unsigned char um_c = um[idx];
    if (um_c) {
        float fx_c = tm[idx] ? a4[idx] * (Lu[idx] - Lu[base + j * nx + im]) / dxt[ij] : 0.0f;
        float fx_e = tm[base + j * nx + ip] ? a4[base + j * nx + ip] * (Lu[base + j * nx + ip] - Lu[idx]) / dxt[j * nx + ip] : 0.0f;

        unsigned char um_n = read_nj_us_u8(um, k, j, i, ny, nx, tripolar);
        float fy_c = (um_c & um_n) ? a4q_at(j, i) * (read_nj_uv_f32(Lu, k, j, i, ny, nx, tripolar) - Lu[idx]) / dyq[ij] : 0.0f;
        float fy_s = 0.0f;
        if (j > 0) {
            unsigned char um_s = um[base + (j - 1) * nx + i];
            if (um_s & um_c) {
                fy_s = a4q_at(j - 1, i) * (Lu[idx] - Lu[base + (j - 1) * nx + i]) / dyq[(j - 1) * nx + i];
            }
        }
        float bu = -((fx_e - fx_c) / dxu[ij] + (fy_c - fy_s) / dyu[ij]);
        vu_inout[idx] = add_to_out ? (vu_inout[idx] + bu) : bu;
    } else if (!add_to_out) {
        vu_inout[idx] = 0.0f;
    }

    unsigned char vm_c = vm[idx];
    if (vm_c) {
        unsigned char vm_e = vm[base + j * nx + ip];
        unsigned char vm_w = vm[base + j * nx + im];
        float gx_c = (vm_c & vm_e) ? a4q_at(j, i)  * (Lv[base + j * nx + ip] - Lv[idx]) / dxq[ij] : 0.0f;
        float gx_w = (vm_w & vm_c) ? a4q_at(j, im) * (Lv[idx] - Lv[base + j * nx + im]) / dxq[j * nx + im] : 0.0f;

        float gy_c = tm[idx] ? a4[idx] * (Lv[idx] - (j > 0 ? Lv[base + (j - 1) * nx + i] : 0.0f)) / dyt[ij] : 0.0f;
        float gy_n = 0.0f;
        if (j + 1 < ny) {
            long long idx_n = base + (j + 1) * nx + i;
            if (tm[idx_n]) {
                gy_n = a4[idx_n] * (Lv[idx_n] - Lv[idx]) / dyt[(j + 1) * nx + i];
            }
        } else if (tripolar) {
            int imir = nx - 1 - i;
            long long idx_m = base + (ny - 1) * nx + imir;
            if (tm[idx_m]) {
                float lv_s = (ny > 1) ? Lv[base + (ny - 2) * nx + imir] : 0.0f;
                gy_n = a4[idx_m] * (Lv[idx_m] - lv_s) / dyt[(ny - 1) * nx + imir];
            }
        }
        float bv = -((gx_c - gx_w) / dxv[ij] + (gy_n - gy_c) / dyv[ij]);
        vv_inout[idx] = add_to_out ? (vv_inout[idx] + bv) : bv;
    } else if (!add_to_out) {
        vv_inout[idx] = 0.0f;
    }
}
"""


# ============================================================================
# 2. FUSED N2 + BAROCLINIC MOMENTUM + RECONCILIATION + SURFACE SW/NONLOCAL
# ============================================================================

_OCEAN_FUSED_SRC = r"""
extern "C" __global__ void ocean_n2_f64(
    const double* __restrict__ theta,
    const double* __restrict__ salt,
    const double* __restrict__ r_t,
    const double* __restrict__ r_s,
    const double* __restrict__ h,
    double* __restrict__ n2_out,
    int nz, int ny, int nx, double g_over_rho0)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long ntot = (long long)nz * ny * nx;
    if (idx >= ntot) return;
    long long plane = (long long)ny * nx;
    int k = (int)(idx / plane);
    if (k + 1 >= nz) { n2_out[idx] = 0.0; return; }
    long long nxt = idx + plane;
    double h0 = h[idx], h1 = h[nxt];
    if (h0 > 0.0 && h1 > 0.0) {
        double delta = 0.5 * (h0 + h1);
        double rt = 0.5 * (r_t[idx] + r_t[nxt]);
        double rs = 0.5 * (r_s[idx] + r_s[nxt]);
        double dth = theta[idx] - theta[nxt];
        double ds  = salt[idx] - salt[nxt];
        n2_out[idx] = -g_over_rho0 * (rt * dth + rs * ds) / delta;
    } else {
        n2_out[idx] = 0.0;
    }
}

extern "C" __global__ void ocean_bt_recon_transports(
    const float* __restrict__ uss,
    const float* __restrict__ vss,
    const double* __restrict__ U,
    const double* __restrict__ V,
    const double* __restrict__ Um,
    const double* __restrict__ Vm,
    const double* __restrict__ s_old,
    const double* __restrict__ s_new,
    const double* __restrict__ dzt,
    const float* __restrict__ dzu,
    const float* __restrict__ dzv,
    const double* __restrict__ dyu,
    const double* __restrict__ dxv,
    const double* __restrict__ area,
    const unsigned char* __restrict__ tm,
    const unsigned char* __restrict__ um,
    const unsigned char* __restrict__ vm,
    const unsigned char* __restrict__ umb,
    const unsigned char* __restrict__ vmb,
    float* __restrict__ u_new,
    float* __restrict__ v_new,
    double* __restrict__ Tx,
    double* __restrict__ Ty,
    double* __restrict__ vol0,
    double* __restrict__ h_new,
    int nz, int ny, int nx, int tripolar)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    int j = col / nx;
    int i = col - j * nx;
    int ip = (i + 1 < nx) ? (i + 1) : 0;

    double so_c = s_old[col];
    double sn_c = s_new[col];
    double so_e = s_old[j * nx + ip];
    double sn_e = s_new[j * nx + ip];
    double so_n = (j + 1 < ny) ? s_old[(j + 1) * nx + i] : (tripolar ? s_old[(ny - 1) * nx + (nx - 1 - i)] : 0.0);
    double sn_n = (j + 1 < ny) ? s_new[(j + 1) * nx + i] : (tripolar ? s_new[(ny - 1) * nx + (nx - 1 - i)] : 0.0);

    double su_o = 0.5 * (so_c + so_e);
    double su_n = 0.5 * (sn_c + sn_e);
    double sv_o = 0.5 * (so_c + so_n);
    double sv_n = 0.5 * (sn_c + sn_n);

    double Du_n = 0.0, Dv_n = 0.0, sum_hu_uss = 0.0, sum_hv_vss = 0.0;
    double Du_o = 0.0, Dv_o = 0.0;
    for (int k = 0; k < nz; ++k) {
        long long idx = (long long)k * plane + col;
        double dzu_k = (double)dzu[idx];
        double dzv_k = (double)dzv[idx];
        double hun = dzu_k * su_n;
        double hvn = dzv_k * sv_n;
        Du_n += hun;
        Dv_n += hvn;
        Du_o += dzu_k * su_o;
        Dv_o += dzv_k * sv_o;
        sum_hu_uss += hun * (double)uss[idx];
        sum_hv_vss += hvn * (double)vss[idx];
    }
    double corr_u = umb[col] ? (U[col] - sum_hu_uss) / Du_n : 0.0;
    double corr_v = vmb[col] ? (V[col] - sum_hv_vss) / Dv_n : 0.0;
    float corr_uf = (float)corr_u;
    float corr_vf = (float)corr_v;

    double sum_hu_un = 0.0, sum_hv_vn = 0.0;
    for (int k = 0; k < nz; ++k) {
        long long idx = (long long)k * plane + col;
        float un = um[idx] ? (uss[idx] + corr_uf) : 0.0f;
        float vn = vm[idx] ? (vss[idx] + corr_vf) : 0.0f;
        u_new[idx] = un;
        v_new[idx] = vn;
        sum_hu_un += ((double)dzu[idx] * su_o) * (double)un;
        sum_hv_vn += ((double)dzv[idx] * sv_o) * (double)vn;
    }
    double Du_s = umb[col] ? Du_o : 1.0;
    double Dv_s = vmb[col] ? Dv_o : 1.0;
    double ubar_n = sum_hu_un / Du_s;
    double vbar_n = sum_hv_vn / Dv_s;
    double um_mean = Um[col] / Du_s;
    double vm_mean = Vm[col] / Dv_s;
    double dyu_c = dyu[col];
    double dxv_c = dxv[col];
    double area_c = area[col];

    for (int k = 0; k < nz; ++k) {
        long long idx = (long long)k * plane + col;
        double huo = (double)dzu[idx] * su_o;
        double hvo = (double)dzv[idx] * sv_o;
        Tx[idx] = um[idx] ? (huo * ((double)u_new[idx] - ubar_n + um_mean) * dyu_c) : 0.0;
        Ty[idx] = vm[idx] ? (hvo * ((double)v_new[idx] - vbar_n + vm_mean) * dxv_c) : 0.0;
        double dzt_k = dzt[idx];
        vol0[idx] = (dzt_k * so_c) * area_c;
        h_new[idx] = dzt_k * sn_c;
    }
}

extern "C" __global__ void fold_v_3d_f64(double* __restrict__ v, int nz, int ny, int nx) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int half = (nx + 1) >> 1;
    int total = nz * half;
    if (tid >= total) return;
    int k = tid / half;
    int i = tid - k * half;
    int j = nx - 1 - i;
    long long row = ((long long)k * ny + (ny - 1)) * nx;
    double vi = v[row + i];
    double vj = v[row + j];
    double a = 0.5 * (vi - vj);
    v[row + i] = a;
    v[row + j] = -a;
}

extern "C" __global__ void ocean_pre_kpp_kernel(
    const double* __restrict__ dzt,
    const double* __restrict__ zc,
    const double* __restrict__ zw,
    const double* __restrict__ s_old,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const unsigned char* __restrict__ tm,
    double* __restrict__ h_out,
    double* __restrict__ depth_t_out,
    double* __restrict__ depth_w_out,
    double* __restrict__ sw_w_out,
    float* __restrict__ uT_out,
    float* __restrict__ vT_out,
    int nz, int ny, int nx,
    double jerlov_r, double inv_z1, double inv_z2, int fast_exp_f32)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long ntot = (long long)nz * ny * nx;
    if (idx >= ntot) return;
    int plane = ny * nx;
    int k = (int)(idx / plane);
    int rem = (int)(idx - (long long)k * plane);
    int j = rem / nx;
    int i = rem - j * nx;
    int im = (i > 0) ? (i - 1) : (nx - 1);
    long long base = (long long)k * plane;

    double sc = s_old[rem];
    h_out[idx] = dzt[idx] * sc;
    depth_t_out[idx] = zc[idx] * sc;
    double dw = zw[idx] * sc;
    depth_w_out[idx] = dw;
    if (tm[idx]) {
        if (fast_exp_f32) {
            float dwf = (float)dw;
            float jr = (float)jerlov_r;
            sw_w_out[idx] = (double)(jr * expf(-dwf * (float)inv_z1) + (1.0f - jr) * expf(-dwf * (float)inv_z2));
        } else {
            sw_w_out[idx] = jerlov_r * exp(-dw * inv_z1) + (1.0 - jerlov_r) * exp(-dw * inv_z2);
        }
    } else {
        sw_w_out[idx] = 0.0;
    }
    float uw = u[base + j * nx + im];
    float vs = (j > 0) ? v[base + (j - 1) * nx + i] : 0.0f;
    uT_out[idx] = 0.5f * (u[idx] + uw);
    vT_out[idx] = 0.5f * (v[idx] + vs);
}

extern "C" __global__ void ocean_tracer_surface_forcing(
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
    const int* __restrict__ kmt,
    const unsigned char* __restrict__ tm,
    double* __restrict__ theta_b,
    double* __restrict__ salt_b,
    double* __restrict__ hh_out,
    double* __restrict__ hh_new_out,
    int nz, int ny, int nx,
    double dt, double rc, double jerlov_r, double inv_z1, double inv_z2, int fast_exp_f32)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    double s_c = s_old[col];
    double area_c = area[col];
    double inv_area = 1.0 / area_c;
    double qsw_c = q_sw[col];
    double qns_c = q_ns[col];
    double sflx_c = sflux[col];
    int kbot = kmt[col] - 1;

    double top_w = 1.0;
    double nl_up = 0.0;
    double w_top = 0.0;
    for (int k = 0; k < nz; ++k) {
        long long idx = (long long)k * plane + col;
        if (!tm[idx]) {
            theta_b[idx] = 0.0;
            salt_b[idx] = 0.0;
            hh_out[idx] = 0.0;
            hh_new_out[idx] = 0.0;
            top_w = 0.0;
            nl_up = nonlocal[idx];
            w_top = w_imp[idx];
            continue;
        }
        double hh = vol_a[idx] * inv_area;
        double dep = zw[idx] * s_c;
        double sw_w;
        if (fast_exp_f32) {
            float df = (float)dep, jr = (float)jerlov_r;
            sw_w = (double)(jr * expf(-df * (float)inv_z1) + (1.0f - jr) * expf(-df * (float)inv_z2));
        } else {
            sw_w = jerlov_r * exp(-dep * inv_z1) + (1.0 - jerlov_r) * exp(-dep * inv_z2);
        }
        double sw_bot = (k == kbot) ? 0.0 : sw_w;
        double sw_cell = top_w - sw_bot;
        top_w = sw_w;

        double nl_c = nonlocal[idx];
        double dnl = nl_up - nl_c;
        nl_up = nl_c;

        double src = qsw_c * sw_cell + (k == 0 ? qns_c : 0.0) + qns_c * dnl;
        double ssrc = (k == 0 ? sflx_c : 0.0) + sflx_c * dnl;
        double inv_hh = (double)(1.0f / (float)hh);
        inv_hh *= (2.0 - hh * inv_hh);
        inv_hh *= (2.0 - hh * inv_hh);
        theta_b[idx] = (hh * theta_a[idx] + dt * src / rc) * inv_hh;
        salt_b[idx]  = (hh * salt_a[idx]  + dt * ssrc) * inv_hh;
        hh_out[idx] = hh;

        double w_c = w_imp[idx];
        hh_new_out[idx] = hh + dt * (w_c - w_top);
        w_top = w_c;
    }
}

extern "C" __global__ void ocean_bc_pass1_col(
    const double* __restrict__ rhop,
    const double* __restrict__ dzt,
    const float* __restrict__ dzu,
    const float* __restrict__ dzv,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const double* __restrict__ ubt,
    const double* __restrict__ vbt,
    const double* __restrict__ s_old,
    const unsigned char* __restrict__ um,
    const unsigned char* __restrict__ vm,
    const unsigned char* __restrict__ umb,
    const unsigned char* __restrict__ vmb,
    double* __restrict__ phi_out,
    float* __restrict__ ubar0_out,
    float* __restrict__ vbar0_out,
    double* __restrict__ Du_out,
    double* __restrict__ Dv_out,
    float* __restrict__ r_bu_out,
    float* __restrict__ r_bv_out,
    int* __restrict__ kbu_out,
    int* __restrict__ kbv_out,
    int nz, int ny, int nx, int tripolar,
    double g_over_rho0, float cd_bottom, float u_tide2)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    int j = col / nx;
    int i = col - j * nx;
    int ip = (i + 1 < nx) ? (i + 1) : 0;

    double so_c = s_old[col];
    double so_e = s_old[j * nx + ip];
    double so_n = (j + 1 < ny) ? s_old[(j + 1) * nx + i] : (tripolar ? s_old[(ny - 1) * nx + (nx - 1 - i)] : 0.0);
    double su = 0.5 * (so_c + so_e);
    double sv = 0.5 * (so_c + so_n);

    double csum = 0.0;
    double Du = 0.0, Dv = 0.0;
    int ku_cnt = 0, kv_cnt = 0;
    for (int k = 0; k < nz; ++k) {
        long long idx = (long long)k * plane + col;
        double rh = rhop[idx] * dzt[idx];
        csum += rh;
        phi_out[idx] = g_over_rho0 * (csum - 0.5 * rh);
        Du += (double)dzu[idx] * su;
        Dv += (double)dzv[idx] * sv;
        ku_cnt += (int)um[idx];
        kv_cnt += (int)vm[idx];
    }
    Du_out[col] = Du;
    Dv_out[col] = Dv;
    ubar0_out[col] = (float)(umb[col] ? (ubt[col] / Du) : ubt[col]);
    vbar0_out[col] = (float)(vmb[col] ? (vbt[col] / Dv) : vbt[col]);
    int kbu = ku_cnt - 1; if (kbu < 0) kbu = 0; if (kbu >= nz) kbu = nz - 1;
    int kbv = kv_cnt - 1; if (kbv < 0) kbv = 0; if (kbv >= nz) kbv = nz - 1;
    kbu_out[col] = kbu;
    kbv_out[col] = kbv;
    float ub = u[(long long)kbu * plane + col];
    float vb = v[(long long)kbv * plane + col];
    r_bu_out[col] = cd_bottom * sqrtf(ub * ub + u_tide2);
    r_bv_out[col] = cd_bottom * sqrtf(vb * vb + u_tide2);
}

extern "C" __global__ void ocean_bc_pass2_aux(
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ dzu,
    const float* __restrict__ dzv,
    const double* __restrict__ s_old,
    const float* __restrict__ dxu,
    const float* __restrict__ dyv,
    const float* __restrict__ area_q,
    const float* __restrict__ f_q,
    const float* __restrict__ ubar0,
    const float* __restrict__ vbar0,
    const unsigned char* __restrict__ um,
    const unsigned char* __restrict__ vm,
    float* __restrict__ hu_out,
    float* __restrict__ hv_out,
    float* __restrict__ qp_out,
    float* __restrict__ qr_out,
    float* __restrict__ Ut_bc_out,
    float* __restrict__ Vt_bc_out,
    float* __restrict__ K_out,
    int nz, int ny, int nx, int tripolar, int do_adv)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long ntot = (long long)nz * ny * nx;
    if (idx >= ntot) return;
    int plane = ny * nx;
    int k = (int)(idx / plane);
    int rem = (int)(idx - (long long)k * plane);
    int j = rem / nx;
    int i = rem - j * nx;
    long long base = (long long)k * plane;
    int ip = (i + 1 < nx) ? (i + 1) : 0;
    int im = (i > 0) ? (i - 1) : (nx - 1);

    auto su_at = [&](int jj, int ii) -> float {
        int iip = (ii + 1 < nx) ? (ii + 1) : 0;
        return (float)(0.5 * (s_old[jj * nx + ii] + s_old[jj * nx + iip]));
    };
    auto sv_at = [&](int jj, int ii) -> float {
        double sn = (jj + 1 < ny) ? s_old[(jj + 1) * nx + ii] : (tripolar ? s_old[(ny - 1) * nx + (nx - 1 - ii)] : 0.0);
        return (float)(0.5 * (s_old[jj * nx + ii] + sn));
    };

    float hu_c = (float)((double)dzu[idx] * (double)su_at(j, i));
    float hv_c = (float)((double)dzv[idx] * (double)sv_at(j, i));
    hu_out[idx] = hu_c;
    hv_out[idx] = hv_c;

    unsigned char um_c = um[idx];
    unsigned char vm_c = vm[idx];
    float u_c = u[idx];
    float v_c = v[idx];
    Ut_bc_out[idx] = um_c ? (u_c - ubar0[rem]) * hu_c : 0.0f;
    Vt_bc_out[idx] = vm_c ? (v_c - vbar0[rem]) * hv_c : 0.0f;

    int ip_u = (nx - 2 - i); if (ip_u < 0) ip_u += nx;
    unsigned char um_n = (j + 1 < ny) ? um[base + (j + 1) * nx + i] : (tripolar ? um[base + (ny - 1) * nx + ip_u] : 0);
    unsigned char vm_e = vm[base + j * nx + ip];
    float nface = (float)(um_c + um_n + vm_c + vm_e);
    float hu_n = (j + 1 < ny)
        ? (float)((double)dzu[base + (j + 1) * nx + i] * (double)su_at(j + 1, i))
        : (tripolar ? (float)((double)dzu[base + (ny - 1) * nx + ip_u] * (double)su_at(ny - 1, ip_u)) : 0.0f);
    float hv_e = (float)((double)dzv[base + j * nx + ip] * (double)sv_at(j, ip));
    float inv_hq = 0.0f;
    if (nface > 0.0f) {
        float hq = (hu_c + hu_n + hv_c + hv_e) / nface;
        if (hq < 1.0e-3f) hq = 1.0e-3f;
        inv_hq = 1.0f / hq;
    }
    qp_out[idx] = f_q[rem] * inv_hq;

    if (do_adv) {
        // the relative vorticity at corner (jj, ii), 0 off the corner mask (the array code's zeta)
        auto zeta_at = [&](int jj, int ii) -> float {
            int iip = (ii + 1 < nx) ? (ii + 1) : 0;
            int iiu = (nx - 2 - ii); if (iiu < 0) iiu += nx;
            long long c = base + jj * nx + ii;
            unsigned char m_n = (jj + 1 < ny) ? um[base + (jj + 1) * nx + ii] : (tripolar ? um[base + (ny - 1) * nx + iiu] : 0);
            if (!(um[c] & m_n & vm[c] & vm[base + jj * nx + iip])) return 0.0f;
            float u_dx_c = u[c] * dxu[jj * nx + ii];
            float u_dx_n = (jj + 1 < ny)
                ? (u[base + (jj + 1) * nx + ii] * dxu[(jj + 1) * nx + ii])
                : (tripolar ? (-u[base + (ny - 1) * nx + iiu] * dxu[(ny - 1) * nx + iiu]) : 0.0f);
            return (dyv[jj * nx + ii] * (v[base + jj * nx + iip] - v[c]) - (u_dx_n - u_dx_c)) / area_q[jj * nx + ii];
        };
        float zeta = zeta_at(j, i);
        if (tripolar && j == ny - 1) {
            // the fold's even symmetry on zeta itself, then the corner's own 1/h_q (as the array code folds)
            zeta = 0.5f * (zeta + zeta_at(ny - 1, ip_u));
        }
        qr_out[idx] = zeta * inv_hq;

        float u_w = u[base + j * nx + im];
        float v_s = (j > 0) ? v[base + (j - 1) * nx + i] : 0.0f;
        K_out[idx] = 0.25f * (u_c*u_c + u_w*u_w + v_c*v_c + v_s*v_s);
    }
}

extern "C" __global__ void ocean_bc_pass3_tend(
    const double* __restrict__ phi,
    const double* __restrict__ rhop,
    const double* __restrict__ zc_pos,
    const double* __restrict__ dxu64,
    const double* __restrict__ dyv64,
    const float* __restrict__ dxu32,
    const float* __restrict__ dyv32,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ hu,
    const float* __restrict__ hv,
    const float* __restrict__ qp,
    const float* __restrict__ qr,
    const float* __restrict__ Ut_bc,
    const float* __restrict__ Vt_bc,
    const float* __restrict__ K,
    const float* __restrict__ gu1,
    const float* __restrict__ gu2,
    const float* __restrict__ gv1,
    const float* __restrict__ gv2,
    const float* __restrict__ vu_visc,
    const float* __restrict__ vv_visc,
    const float* __restrict__ w_old,
    const double* __restrict__ kappa_m,
    const float* __restrict__ dz_nom,
    const int* __restrict__ kbu,
    const int* __restrict__ kbv,
    const unsigned char* __restrict__ um,
    const unsigned char* __restrict__ vm,
    float* __restrict__ Gu_out,
    float* __restrict__ Gv_out,
    float* __restrict__ us_out,
    float* __restrict__ vs_out,
    float* __restrict__ w_adv_u_out,
    float* __restrict__ w_adv_v_out,
    float* __restrict__ nu_u_out,
    float* __restrict__ nu_v_out,
    int nz, int ny, int nx, int tripolar,
    int do_adv, int n_ab, int has_visc,
    double g_over_rho0, float dt, float sliver_frac)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long ntot = (long long)nz * ny * nx;
    if (idx >= ntot) return;
    int plane = ny * nx;
    int k = (int)(idx / plane);
    int rem = (int)(idx - (long long)k * plane);
    int j = rem / nx;
    int i = rem - j * nx;
    long long base = (long long)k * plane;
    int ip = (i + 1 < nx) ? (i + 1) : 0;
    int im = (i > 0) ? (i - 1) : (nx - 1);
    int ip_u = (nx - 2 - i); if (ip_u < 0) ip_u += nx;
    int im_u = (nx - 2 - im); if (im_u < 0) im_u += nx;

    unsigned char um_c = um[idx];
    unsigned char vm_c = vm[idx];

    float Gu = 0.0f;
    if (um_c) {
        long long idx_e = base + j * nx + ip;
        double zc_c = -zc_pos[idx], zc_e = -zc_pos[idx_e];
        double pgf_u = -((phi[idx_e] - phi[idx]) + g_over_rho0 * 0.5 * (rhop[idx] + rhop[idx_e]) * (zc_e - zc_c)) / dxu64[rem];
        Gu = (float)pgf_u;

        float vt_c = Vt_bc[idx], vt_e = Vt_bc[idx_e];
        float qp_c = qp[idx];
        float cor_u = 0.25f * qp_c * (vt_c + vt_e);
        if (j > 0) {
            long long idx_s = base + (j - 1) * nx + i;
            long long idx_se = base + (j - 1) * nx + ip;
            cor_u += 0.25f * qp[idx_s] * (Vt_bc[idx_s] + Vt_bc[idx_se]);
        }
        Gu += cor_u;

        if (do_adv) {
            float v_full_c = v[idx] * hv[idx];
            float v_full_e = v[idx_e] * hv[idx_e];
            float cor_r = 0.25f * qr[idx] * (v_full_c + v_full_e);
            if (j > 0) {
                long long idx_s = base + (j - 1) * nx + i;
                long long idx_se = base + (j - 1) * nx + ip;
                cor_r += 0.25f * qr[idx_s] * (v[idx_s] * hv[idx_s] + v[idx_se] * hv[idx_se]);
            }
            Gu += cor_r - (K[idx_e] - K[idx]) / dxu32[rem];
        }
    }

    float Gv = 0.0f;
    if (vm_c) {
        long long idx_n = (j + 1 < ny) ? (base + (j + 1) * nx + i) : (tripolar ? (base + (ny - 1) * nx + (nx - 1 - i)) : -1);
        double phi_n = (idx_n >= 0) ? phi[idx_n] : 0.0;
        double rho_n = (idx_n >= 0) ? rhop[idx_n] : 0.0;
        double zc_n  = (idx_n >= 0) ? -zc_pos[idx_n] : 0.0;
        double zc_c  = -zc_pos[idx];
        double pgf_v = -((phi_n - phi[idx]) + g_over_rho0 * 0.5 * (rhop[idx] + rho_n) * (zc_n - zc_c)) / dyv64[rem];
        Gv = (float)pgf_v;

        long long idx_w = base + j * nx + im;
        float ut_c = Ut_bc[idx], ut_w = Ut_bc[idx_w];
        float ut_n  = (j + 1 < ny) ? Ut_bc[base + (j + 1) * nx + i]  : (tripolar ? -Ut_bc[base + (ny - 1) * nx + ip_u] : 0.0f);
        float ut_wn = (j + 1 < ny) ? Ut_bc[base + (j + 1) * nx + im] : (tripolar ? -Ut_bc[base + (ny - 1) * nx + im_u] : 0.0f);
        float cor_v = -0.25f * (qp[idx] * (ut_c + ut_n) + qp[idx_w] * (ut_w + ut_wn));
        Gv += cor_v;

        if (do_adv) {
            float uf_c = u[idx] * hu[idx];
            float uf_w = u[idx_w] * hu[idx_w];
            float uf_n = (j + 1 < ny)
                ? (u[base + (j + 1) * nx + i] * hu[base + (j + 1) * nx + i])
                : (tripolar ? (-u[base + (ny - 1) * nx + ip_u] * hu[base + (ny - 1) * nx + ip_u]) : 0.0f);
            float uf_wn = (j + 1 < ny)
                ? (u[base + (j + 1) * nx + im] * hu[base + (j + 1) * nx + im])
                : (tripolar ? (-u[base + (ny - 1) * nx + im_u] * hu[base + (ny - 1) * nx + im_u]) : 0.0f);
            float cor_rv = -0.25f * (qr[idx] * (uf_c + uf_n) + qr[idx_w] * (uf_w + uf_wn));
            float K_n = (idx_n >= 0) ? K[idx_n] : 0.0f;
            Gv += cor_rv - (K_n - K[idx]) / dyv32[rem];
        }
    }

    Gu_out[idx] = Gu;
    Gv_out[idx] = Gv;

    float Au, Av;
    if (n_ab <= 0) {
        Au = Gu; Av = Gv;
    } else if (n_ab == 1) {
        Au = 1.5f * Gu - 0.5f * gu1[idx];
        Av = 1.5f * Gv - 0.5f * gv1[idx];
    } else {
        Au = (23.0f * Gu - 16.0f * gu1[idx] + 5.0f * gu2[idx]) / 12.0f;
        Av = (23.0f * Gv - 16.0f * gv1[idx] + 5.0f * gv2[idx]) / 12.0f;
    }
    if (has_visc) {
        Au += vu_visc[idx];
        Av += vv_visc[idx];
    }
    us_out[idx] = um_c ? (u[idx] + dt * Au) : 0.0f;
    vs_out[idx] = vm_c ? (v[idx] + dt * Av) : 0.0f;

    if (do_adv) {
        long long idx_e = base + j * nx + ip;
        long long idx_n = (j + 1 < ny) ? (base + (j + 1) * nx + i) : (tripolar ? (base + (ny - 1) * nx + (nx - 1 - i)) : -1);
        float wbot_u = (k + 1 < nz && um[idx + plane]) ? 0.5f * (w_old[idx] + w_old[idx_e]) : 0.0f;
        float wtop_u = (k > 0 && um[idx]) ? 0.5f * (w_old[idx - plane] + w_old[idx_e - plane]) : 0.0f;
        w_adv_u_out[idx] = um_c ? 0.5f * (wbot_u + wtop_u) : 0.0f;

        float wn_c = (idx_n >= 0) ? w_old[idx_n] : 0.0f;
        float wbot_v = (k + 1 < nz && vm[idx + plane]) ? 0.5f * (w_old[idx] + wn_c) : 0.0f;
        float wtop_v = 0.0f;
        if (k > 0 && vm[idx]) {
            float wn_p = (idx_n >= 0) ? w_old[idx_n - plane] : 0.0f;
            wtop_v = 0.5f * (w_old[idx - plane] + wn_p);
        }
        w_adv_v_out[idx] = vm_c ? 0.5f * (wbot_v + wtop_v) : 0.0f;
    }

    float km_c = (float)kappa_m[idx];
    float km_e = (float)kappa_m[base + j * nx + ip];
    float km_n = (j + 1 < ny) ? (float)kappa_m[base + (j + 1) * nx + i]
               : (tripolar ? (float)kappa_m[base + (ny - 1) * nx + (nx - 1 - i)] : 0.0f);
    float nu_u = 0.5f * (km_c + km_e);
    float nu_v = 0.5f * (km_c + km_n);
    if (sliver_frac > 0.0f) {
        int kb_u = kbu[rem];
        if (kb_u >= 1 && k == kb_u - 1) {
            float ha = hu[idx];
            float hb = hu[idx + plane];
            if (ha > 0.0f && hb > 0.0f && hb < sliver_frac * dz_nom[kb_u]) {
                float want = hb * 0.5f * (ha + hb) / dt;
                if (want > nu_u) nu_u = want;
            }
        }
        int kb_v = kbv[rem];
        if (kb_v >= 1 && k == kb_v - 1) {
            float ha = hv[idx];
            float hb = hv[idx + plane];
            if (ha > 0.0f && hb > 0.0f && hb < sliver_frac * dz_nom[kb_v]) {
                float want = hb * 0.5f * (ha + hb) / dt;
                if (want > nu_v) nu_v = want;
            }
        }
    }
    nu_u_out[idx] = nu_u;
    nu_v_out[idx] = nu_v;
}

extern "C" __global__ void ocean_bc_fold_v_fix(
    const float* __restrict__ v,
    const float* __restrict__ gv1,
    const float* __restrict__ gv2,
    const float* __restrict__ vv_visc,
    const unsigned char* __restrict__ vm,
    float* __restrict__ Gv,
    float* __restrict__ vs,
    int nz, int ny, int nx, int n_ab, int has_visc, float dt)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int half = (nx + 1) >> 1;
    int total = nz * half;
    if (tid >= total) return;
    int k = tid / half;
    int i = tid - k * half;
    int j = nx - 1 - i;
    long long row = ((long long)k * ny + (ny - 1)) * nx;
    long long idx_i = row + i;
    long long idx_j = row + j;

    float gv_a = 0.5f * (Gv[idx_i] - Gv[idx_j]);
    Gv[idx_i] = gv_a;
    Gv[idx_j] = -gv_a;

    auto calc_vs = [&](long long p, float gv_val) -> float {
        if (!vm[p]) return 0.0f;
        float av;
        if (n_ab <= 0) av = gv_val;
        else if (n_ab == 1) av = 1.5f * gv_val - 0.5f * gv1[p];
        else av = (23.0f * gv_val - 16.0f * gv1[p] + 5.0f * gv2[p]) / 12.0f;
        if (has_visc) av += vv_visc[p];
        return v[p] + dt * av;
    };
    float vs_i = calc_vs(idx_i, gv_a);
    float vs_j = calc_vs(idx_j, -gv_a);
    float vs_a = 0.5f * (vs_i - vs_j);
    vs[idx_i] = vs_a;
    vs[idx_j] = -vs_a;
}
"""


# ============================================================================
# 3. FUSED 5-CAT mEVP SEA-ICE KERNELS (ADVECT + RIDGE/REBIN + THERMO)
# ============================================================================

_ICE_FUSED_SRC = r"""
__device__ __forceinline__ double mc_lim(double r) {
    double a = 2.0 * r;
    double b = 0.5 * (1.0 + r);
    double m = (a < b) ? a : b;
    if (m > 2.0) m = 2.0;
    return (m > 0.0) ? m : 0.0;
}

extern "C" __global__ void ice_advect_flux_xy(
    const double* __restrict__ q,
    const double* __restrict__ Tx,
    const double* __restrict__ Ty,
    const double* __restrict__ x_coeff,
    const double* __restrict__ y_coeff,
    const unsigned char* __restrict__ pos_x,
    const unsigned char* __restrict__ pos_y,
    const unsigned char* __restrict__ um,
    const unsigned char* __restrict__ vm,
    const unsigned char* __restrict__ um_w,
    const unsigned char* __restrict__ um_e,
    const unsigned char* __restrict__ vm_s,
    const unsigned char* __restrict__ vm_n,
    double* __restrict__ fx_out,
    double* __restrict__ fy_out,
    int nplanes, int ny, int nx, int tripolar)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long ntot = (long long)nplanes * ny * nx;
    if (idx >= ntot) return;
    int plane = ny * nx;
    int p = (int)(idx / plane);
    int rem = (int)(idx - (long long)p * plane);
    int j = rem / nx;
    int i = rem - j * nx;
    long long base = (long long)p * plane;

    int ip = (i + 1 < nx) ? (i + 1) : 0;
    int im = (i > 0) ? (i - 1) : (nx - 1);
    int ip2 = (ip + 1 < nx) ? (ip + 1) : 0;

    if (um[rem]) {
        double qc = q[idx];
        double qr = q[base + j * nx + ip];
        int px = pos_x[rem];
        double up = px ? qc : qr;
        double dn = px ? qr : qc;
        double uu = px ? (um_w[rem] ? q[base + j * nx + im] : qc)
                       : (um_e[rem] ? q[base + j * nx + ip2] : qr);
        double dd = dn - up;
        double face_x = up;
        if (fabs(dd) > 0.0) {
            face_x = up + x_coeff[rem] * mc_lim((up - uu) / dd) * dd;
        }
        fx_out[idx] = Tx[rem] * face_x;
    } else {
        fx_out[idx] = 0.0;
    }

    if (vm[rem]) {
        double qc = q[idx];
        double qn;
        if (j + 1 < ny) qn = q[base + (j + 1) * nx + i];
        else if (tripolar) qn = q[base + (ny - 1) * nx + (nx - 1 - i)];
        else qn = 0.0;

        int py = pos_y[rem];
        double up = py ? qc : qn;
        double dn = py ? qn : qc;
        double uu;
        if (py) {
            uu = (vm_s[rem] && j > 0) ? q[base + (j - 1) * nx + i] : qc;
        } else {
            if (vm_n[rem]) {
                if (j + 2 < ny) uu = q[base + (j + 2) * nx + i];
                else if (tripolar) {
                    if (j == ny - 2) uu = q[base + (ny - 1) * nx + (nx - 1 - i)];
                    else uu = (ny >= 2) ? q[base + (ny - 2) * nx + (nx - 1 - i)] : q[base + (ny - 1) * nx + (nx - 1 - i)];
                } else uu = 0.0;
            } else {
                uu = qn;
            }
        }
        double dd = dn - up;
        double face_y = up;
        if (fabs(dd) > 0.0) {
            face_y = up + y_coeff[rem] * mc_lim((up - uu) / dd) * dd;
        }
        fy_out[idx] = Ty[rem] * face_y;
    } else {
        fy_out[idx] = 0.0;
    }
}

extern "C" __global__ void ice_advect_update(
    const double* __restrict__ q_in,
    const double* __restrict__ fx,
    const double* __restrict__ fy,
    const double* __restrict__ dts_over_area,
    const unsigned char* __restrict__ wet,
    double* __restrict__ q_out,
    int nplanes, int ny, int nx)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long ntot = (long long)nplanes * ny * nx;
    if (idx >= ntot) return;
    int plane = ny * nx;
    int p = (int)(idx / plane);
    int rem = (int)(idx - (long long)p * plane);
    if (!wet[rem]) { q_out[idx] = 0.0; return; }
    int j = rem / nx;
    int i = rem - j * nx;
    long long base = (long long)p * plane;
    int im = (i > 0) ? (i - 1) : (nx - 1);
    double fx_c = fx[idx];
    double fx_w = fx[base + j * nx + im];
    double fy_c = fy[idx];
    double fy_s = (j > 0) ? fy[base + (j - 1) * nx + i] : 0.0;
    q_out[idx] = q_in[idx] - dts_over_area[rem] * (fx_c - fx_w + fy_c - fy_s);
}

extern "C" __global__ void ice_ridge_and_rebin_kernel(
    const double* __restrict__ a_in,
    const double* __restrict__ v_in,
    const double* __restrict__ vs_in,
    const double* __restrict__ ei_in,
    const double* __restrict__ es_in,
    const double* __restrict__ tsf_in,
    const double* __restrict__ ap_in,
    const double* __restrict__ hp_in,
    double* __restrict__ a_out,
    double* __restrict__ v_out,
    double* __restrict__ vs_out,
    double* __restrict__ ei_out,
    double* __restrict__ es_out,
    double* __restrict__ tsf_out,
    double* __restrict__ ap_out,
    double* __restrict__ hp_out,
    const int* __restrict__ n_ridged_cnt,
    int ny, int nx, int do_ridging, double ridge_mult, double h_frazil_new,
    double b1, double b2, double b3, double b4)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    const int NC = 5, NL = 4;

    double a[5], v[5], vs[5], es[5], tsf[5], ap[5], hp[5];
    double ei[5][4];
    double a_sum = 0.0;
    int any_data = 0;
    for (int n = 0; n < NC; ++n) {
        long long idx = (long long)n * plane + col;
        double av = a_in[idx]; if (av < 0.0) av = 0.0;
        double vv = v_in[idx]; if (vv < 0.0) vv = 0.0;
        double vsv = vs_in[idx]; if (vsv < 0.0) vsv = 0.0;
        a[n] = av; v[n] = vv; vs[n] = vsv;
        es[n] = es_in[idx];
        tsf[n] = tsf_in[idx];
        ap[n] = ap_in[idx];
        hp[n] = hp_in[idx];
        a_sum += av;
        if (av > 0.0 || vv > 0.0 || vsv > 0.0 || es[n] != 0.0) any_data = 1;
        for (int l = 0; l < NL; ++l) {
            double eiv = ei_in[((long long)n * NL + l) * plane + col];
            ei[n][l] = eiv;
            if (eiv != 0.0) any_data = 1;
        }
    }
    if (!any_data) {
        for (int n = 0; n < NC; ++n) {
            long long idx = (long long)n * plane + col;
            a_out[idx] = 0.0; v_out[idx] = 0.0; vs_out[idx] = 0.0;
            es_out[idx] = 0.0; tsf_out[idx] = 0.0; ap_out[idx] = 0.0; hp_out[idx] = 0.0;
            for (int l = 0; l < NL; ++l) ei_out[((long long)n * NL + l) * plane + col] = 0.0;
        }
        return;
    }

    double excess = (a_sum > 1.0) ? (a_sum - 1.0) : 0.0;
    // as _ridge_and_rebin: once any cell of the field is over-full by more than 1e-12 (n_ridged_cnt, counted
    // before the launch), every cell with any excess ridges it away
    if (excess > 0.0 && n_ridged_cnt[0] > 0) {
        if (do_ridging) {
            double rem = excess;
            for (int n = 0; n < NC - 1; ++n) {
                double hn = (a[n] > 1.0e-12) ? (v[n] / a[n]) : 0.5;
                double hn_c = (hn > 0.05) ? hn : 0.05;
                double h_ridge = 0.5 * (hn + 2.0 * sqrt(25.0 * hn_c));
                double k_ridge = h_ridge / hn_c;
                if (k_ridge < ridge_mult) k_ridge = ridge_mult;
                if (k_ridge > 8.0) k_ridge = 8.0;
                double factor = 1.0 - 1.0 / k_ridge;
                double max_close = a[n] * factor;
                double close = (rem < max_close) ? rem : max_close;
                double da_src = close / factor;
                double frac = 0.0;
                if (a[n] > 1.0e-15) {
                    frac = da_src / a[n];
                    if (frac < 0.0) frac = 0.0;
                    if (frac > 1.0) frac = 1.0;
                }
                int dst = (n + 2 < NC) ? (n + 2) : (NC - 1);
                double a_dst_old = a[dst];
                double da_dst = da_src / k_ridge;
                double a_dst_new = a_dst_old + da_dst;
                if (da_dst > 0.0 && a_dst_new > 1.0e-15) {
                    tsf[dst] = (tsf[dst] * a_dst_old + tsf[n] * da_dst) / a_dst_new;
                }
                double dv = frac * v[n], dvs = frac * vs[n], des = frac * es[n];
                a[n] -= da_src; v[n] -= dv; vs[n] -= dvs; es[n] -= des;
                a[dst] += da_dst; v[dst] += dv; vs[dst] += dvs; es[dst] += des;
                for (int l = 0; l < NL; ++l) {
                    double dei = frac * ei[n][l];
                    ei[n][l] -= dei;
                    ei[dst][l] += dei;
                }
                rem -= close;
                if (rem < 0.0) rem = 0.0;
            }
            double a_sum2 = a[0] + a[1] + a[2] + a[3] + a[4];
            if (a_sum2 > 1.0) {
                double na = a[4] - (a_sum2 - 1.0);
                a[4] = (na > 0.0) ? na : 0.0;
            }
        }
    }

    int any_stray = 0;
    double sv = 0.0, svs = 0.0, ses = 0.0, sei[4] = {0.0, 0.0, 0.0, 0.0};
    double den = 0.0;
    int kept[5], stray[5];
    for (int n = 0; n < NC; ++n) {
        kept[n] = (a[n] > 0.0 && v[n] > 0.0);
        int has_e = (ei[n][0] != 0.0 || ei[n][1] != 0.0 || ei[n][2] != 0.0 || ei[n][3] != 0.0);
        stray[n] = (!kept[n]) && (v[n] > 0.0 || vs[n] > 0.0 || es[n] != 0.0 || has_e);
        if (stray[n]) {
            any_stray = 1;
            sv += v[n]; svs += vs[n]; ses += es[n];
            for (int l = 0; l < NL; ++l) sei[l] += ei[n][l];
        }
        if (kept[n]) den += a[n];
    }
    if (any_stray) {
        int lone = (den <= 0.0 && sv > 0.0);
        if (lone) {
            double na0 = sv / h_frazil_new;
            a[0] = (na0 < 1.0) ? na0 : 1.0;
        }
        for (int n = 0; n < NC; ++n) {
            double share = (den > 0.0 && kept[n]) ? (a[n] / den) : 0.0;
            if (n == 0 && lone) share = 1.0;
            v[n]  = (stray[n] ? 0.0 : v[n])  + sv  * share;
            vs[n] = (stray[n] ? 0.0 : vs[n]) + svs * share;
            es[n] = (stray[n] ? 0.0 : es[n]) + ses * share;
            for (int l = 0; l < NL; ++l) {
                ei[n][l] = (stray[n] ? 0.0 : ei[n][l]) + sei[l] * share;
            }
        }
    }

    double an[5] = {0}, vn[5] = {0}, vsn[5] = {0}, esn[5] = {0}, tsfn[5] = {0}, tsf1[5] = {0}, apn[5] = {0}, hpn[5] = {0};
    double ein[5][4] = {{0}};
    int nin[5] = {0};
    for (int n = 0; n < NC; ++n) {
        if (!(a[n] > 0.0 && v[n] > 0.0)) continue;
        double hn = v[n] / a[n];
        int m = (hn < b1) ? 0 : (hn < b2) ? 1 : (hn < b3) ? 2 : (hn < b4) ? 3 : 4;
        an[m] += a[n];
        vn[m] += v[n];
        vsn[m] += vs[n];
        esn[m] += es[n];
        for (int l = 0; l < NL; ++l) ein[m][l] += ei[n][l];
        tsfn[m] += tsf[n] * a[n];
        tsf1[m] = tsf[n];
        nin[m] += 1;
        apn[m] += ap[n] * a[n];
        hpn[m] += hp[n] * a[n];
    }
    for (int m = 0; m < NC; ++m) {
        long long idx = (long long)m * plane + col;
        a_out[idx] = an[m];
        v_out[idx] = vn[m];
        vs_out[idx] = vsn[m];
        es_out[idx] = esn[m];
        for (int l = 0; l < NL; ++l) ei_out[((long long)m * NL + l) * plane + col] = ein[m][l];
        if (an[m] > 1.0e-15) {
            ap_out[idx] = apn[m] / an[m];
            hp_out[idx] = hpn[m] / an[m];
        } else {
            ap_out[idx] = 0.0;
            hp_out[idx] = 0.0;
        }
        if (nin[m] == 1) tsf_out[idx] = tsf1[m];
        else if (an[m] > 1.0e-15) tsf_out[idx] = tsfn[m] / an[m];
        else tsf_out[idx] = 0.0;
    }
}

extern "C" __global__ void ice_thermo_kernel(
    double* __restrict__ a_io,
    double* __restrict__ v_io,
    double* __restrict__ vs_io,
    double* __restrict__ ei_io,
    double* __restrict__ es_io,
    double* __restrict__ tsf_io,
    double* __restrict__ ap_io,
    double* __restrict__ hp_io,
    const double* __restrict__ t_ocn_c,
    const double* __restrict__ s_ocn,
    const double* __restrict__ f_sw_down,
    const double* __restrict__ f_lw_down,
    const double* __restrict__ t_air_c,
    const double* __restrict__ q_sl,
    const double* __restrict__ snowfall,
    const double* __restrict__ frazil_in,
    const double* __restrict__ u_rel,
    const unsigned char* __restrict__ wet,
    double* __restrict__ q_ocn_delta_out,
    double* __restrict__ ice_vol_chg_out,
    double* __restrict__ fw_to_ocn_out,
    double* __restrict__ atm_energy_in_out,
    double* __restrict__ frazil_used_out,
    int ny, int nx, double dt,
    double c_io, double ch_io, double ustar_io_min,
    double alb_ice_cold, double alb_ice_melt, double alb_snow_cold, double alb_snow_melt, double alb_ocean,
    double m1_lat, double m2_lat, double floe_diam_m, double pond_drain_days, double h_frazil_new)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    if (!wet[col]) {
        q_ocn_delta_out[col] = 0.0;
        ice_vol_chg_out[col] = 0.0;
        fw_to_ocn_out[col] = 0.0;
        atm_energy_in_out[col] = 0.0;
        frazil_used_out[col] = 0.0;
        return;
    }

    // the constants are sea_ice_mevp.py's and grid.py's own, written in by _ice_source()
    const double RHO_ICE = @RHO_ICE@, RHO_SNOW = @RHO_SNOW@, RHO_WATER = @RHO_WATER@;
    const double RHO0_ = @RHO0@, CP0_ = @CP0@;
    const double CP_ICE = @CP_ICE@, CP_WATER = @CP_WATER@, L_FUSION = @L_FUSION@;
    const double MU_SAL = @MU_SAL@, K_ICE_0 = @K_ICE_0@, BETA_K = @BETA_K@, K_SNOW = @K_SNOW@;
    const double STEFAN_BOLTZ = @STEFAN_BOLTZ@;
    const double S_LAY[4] = {@S_LAY0@, @S_LAY1@, @S_LAY2@, @S_LAY3@};
    const double S_ICE_MEAN = @S_ICE_MEAN@;
    const int NC = 5, NL = 4;

    double fraz = frazil_in[col]; if (fraz < 0.0) fraz = 0.0;
    double v_before = 0.0, vs_before = 0.0;
    int any_ice = (fraz > 0.0);
    for (int n = 0; n < NC; ++n) {
        long long idx = (long long)n * plane + col;
        double av = a_io[idx], vv = v_io[idx], vsv = vs_io[idx];
        v_before += vv; vs_before += vsv;
        if (av > 1.0e-12 && vv > 1.0e-12) any_ice = 1;
    }
    if (!any_ice) {
        q_ocn_delta_out[col] = 0.0;
        ice_vol_chg_out[col] = 0.0;
        fw_to_ocn_out[col] = 0.0;
        atm_energy_in_out[col] = 0.0;
        frazil_used_out[col] = 0.0;
        return;
    }

    auto ice_q = [&](double tc, double sal) -> double {
        double tm = -MU_SAL * sal;
        double t = (tc < tm - 1.0e-6) ? tc : (tm - 1.0e-6);
        double ratio = (sal > 0.0) ? (tm / t) : 0.0;
        return RHO_ICE * (CP_ICE * (t - tm) - L_FUSION * (1.0 - ratio) - CP_WATER * tm);
    };
    auto ice_T = [&](double qin, double sal) -> double {
        double tm = -MU_SAL * sal;
        double qm = -RHO_ICE * CP_WATER * tm;
        double q = (qin < qm) ? qin : qm;
        double A = CP_ICE;
        double B = -(q / RHO_ICE + (CP_ICE + CP_WATER) * tm + L_FUSION);
        double C = L_FUSION * tm;
        double disc = B * B - 4.0 * A * C;
        if (disc < 0.0) disc = 0.0;
        double t = (-B - sqrt(disc)) / (2.0 * A);
        return (t < tm) ? t : tm;
    };

    double t_ocn = t_ocn_c[col];
    double t_freeze = -MU_SAL * s_ocn[col];
    double ustar = sqrt(c_io) * u_rel[col];
    if (ustar < ustar_io_min) ustar = ustar_io_min;
    double dt_ocn = t_ocn - t_freeze; if (dt_ocn < 0.0) dt_ocn = 0.0;
    double f_bot_pot = RHO0_ * CP0_ * ch_io * ustar * dt_ocn;

    double fsw = f_sw_down[col], flw = f_lw_down[col], tair = t_air_c[col];
    double qsl = q_sl[col], sfall = snowfall[col]; if (sfall < 0.0) sfall = 0.0;
    double drain = exp(-dt / (pond_drain_days * 86400.0));
    double w_lat = m1_lat * pow(dt_ocn, m2_lat);

    double q_ocn_delta = 0.0, atm_energy_in = 0.0, snow_dep = 0.0;
    double a_sum_all = 0.0;

    for (int n = 0; n < NC; ++n) {
        long long idx = (long long)n * plane + col;
        double an = a_io[idx], vn = v_io[idx], vsn = vs_io[idx];
        if (!(an > 1.0e-12 && vn > 1.0e-12)) {
            a_sum_all += an;
            continue;
        }
        double a_orig = an;
        double esn = es_io[idx], tsfn = tsf_io[idx], apn = ap_io[idx], hpn = hp_io[idx];
        double ei[4];
        for (int l = 0; l < NL; ++l) ei[l] = ei_io[((long long)n * NL + l) * plane + col];

        double hi = vn / an;
        double hs = vsn / an;

        double dhs_fall = sfall * dt / RHO_SNOW;
        double t_fall = (tair < 0.0) ? tair : 0.0;
        double q_fall = RHO_SNOW * (CP_ICE * t_fall - L_FUSION);
        double dvs_fall = an * dhs_fall;
        vsn += dvs_fall;
        snow_dep += RHO_SNOW * dvs_fall;
        double e_sf = dvs_fall * q_fall;
        esn += e_sf;
        atm_energy_in += e_sf;
        hs = vsn / an;

        double dzi = hi / 4.0; if (dzi < 1.0e-6) dzi = 1.0e-6;
        double t_lay[4], k_lay[4], c_eff[4];
        double v_lay = vn / 4.0; if (v_lay < 1.0e-15) v_lay = 1.0e-15;
        for (int l = 0; l < NL; ++l) {
            double ql = ei[l] / v_lay;
            t_lay[l] = ice_T(ql, S_LAY[l]);
            double tml = -MU_SAL * S_LAY[l];
            double tneg = (t_lay[l] < -0.1) ? t_lay[l] : -0.1;
            double kl = K_ICE_0 + BETA_K * S_LAY[l] / tneg;
            k_lay[l] = (kl > 0.5) ? kl : 0.5;
            c_eff[l] = RHO_ICE * (CP_ICE + L_FUSION * (-tml) / (tneg * tneg));
        }

        int melting = (tsfn >= -0.05);
        double ai = melting ? alb_ice_melt : alb_ice_cold;
        double thin = hi / 0.5; if (thin < 0.0) thin = 0.0; if (thin > 1.0) thin = 1.0;
        ai = alb_ocean + (ai - alb_ocean) * sqrt(thin);
        double as = melting ? alb_snow_melt : alb_snow_cold;
        double fs = hs / (hs + 0.02);
        double hp_pos = (hpn > 0.0) ? hpn : 0.0;
        double apv = 0.27 + 0.15 * exp(-hp_pos / 0.20);
        double apc = apn; if (apc < 0.0) apc = 0.0; if (apc > 1.0 - fs) apc = 1.0 - fs;
        double rem_f = 1.0 - fs - apc; if (rem_f < 0.0) rem_f = 0.0;
        double alb = fs * as + apc * apv + rem_f * ai;

        double tsf_cl = tsfn; if (tsf_cl < -60.0) tsf_cl = -60.0; if (tsf_cl > 0.0) tsf_cl = 0.0;
        double tsf_k = tsf_cl + 273.15;
        double t2 = tsf_k * tsf_k;
        double f_surf = fsw * (1.0 - alb) + 0.98 * (flw - STEFAN_BOLTZ * t2 * t2) - qsl;

        double r_top = hs / K_SNOW + 0.5 * dzi / k_lay[0];
        double g_top = 1.0 / ((r_top > 1.0e-4) ? r_top : 1.0e-4);
        double g_bot = k_lay[3] / ((0.5 * dzi > 1.0e-4) ? (0.5 * dzi) : 1.0e-4);

        double df_dt = 4.0 * 0.98 * STEFAN_BOLTZ * t2 * tsf_k;
        double denom_tsf = g_top + df_dt; if (denom_tsf < 1.0e-6) denom_tsf = 1.0e-6;
        double t_sf_new = (t_lay[0] * g_top + f_surf + df_dt * tsfn) / denom_tsf;
        double t_sf_melt = (hs > 1.0e-6) ? 0.0 : (-MU_SAL * S_LAY[0]);
        int at_melt = (t_sf_new > t_sf_melt);
        if (at_melt) t_sf_new = t_sf_melt;
        double f_cond_top = g_top * (t_sf_new - t_lay[0]);
        double f_surf_new = f_surf - df_dt * (t_sf_new - tsfn);
        double f_top_melt = (at_melt && f_surf_new > f_cond_top) ? (f_surf_new - f_cond_top) : 0.0;
        tsfn = t_sf_new;
        atm_energy_in += an * dt * (f_cond_top + f_top_melt);

        double g_int[3];
        for (int l = 0; l < 3; ++l) {
            double gd = dzi * (k_lay[l] + k_lay[l + 1]); if (gd < 1.0e-6) gd = 1.0e-6;
            g_int[l] = 2.0 * k_lay[l] * k_lay[l + 1] / gd;
        }
        double a_t[4], b_t[4], c_t[4], d_t[4];
        for (int l = 0; l < 4; ++l) {
            double g_up = (l > 0) ? g_int[l - 1] : 0.0;
            double g_dn = (l < 3) ? g_int[l] : g_bot;
            double cap = c_eff[l] * dzi;
            a_t[l] = -dt * g_up;
            c_t[l] = -dt * ((l < 3) ? g_int[l] : 0.0);
            b_t[l] = cap + dt * (g_up + g_dn);
            double rhs = cap * t_lay[l];
            if (l == 0) rhs += dt * f_cond_top;
            if (l == 3) rhs += dt * g_bot * t_freeze;
            d_t[l] = rhs;
        }
        double cp_t[4], t_new[4];
        cp_t[0] = c_t[0] / b_t[0];
        t_new[0] = d_t[0] / b_t[0];
        for (int l = 1; l < 4; ++l) {
            double diag = b_t[l] - a_t[l] * cp_t[l - 1];
            cp_t[l] = c_t[l] / diag;
            t_new[l] = (d_t[l] - a_t[l] * t_new[l - 1]) / diag;
        }
        for (int l = 2; l >= 0; --l) {
            t_new[l] = t_new[l] - cp_t[l] * t_new[l + 1];
        }
        double f_cond_bot = g_bot * (t_freeze - t_new[3]);

        double e_excess_int = 0.0;
        for (int l = 0; l < 4; ++l) {
            double fl_top = (l == 0) ? f_cond_top : g_int[l - 1] * (t_new[l - 1] - t_new[l]);
            double fl_bot = (l == 3) ? f_cond_bot : -g_int[l] * (t_new[l] - t_new[l + 1]);
            ei[l] += an * dt * (fl_top + fl_bot);
            double tml = -MU_SAL * S_LAY[l];
            double e_max = (vn / 4.0) * (-RHO_ICE * CP_WATER * tml);
            if (ei[l] > e_max) {
                e_excess_int += (ei[l] - e_max);
                ei[l] = e_max;
            }
        }

        double e_melt_top = an * dt * f_top_melt + e_excess_int;
        double e_snow_need = -esn;
        double e_used_snow = (e_melt_top < e_snow_need) ? e_melt_top : e_snow_need;
        double dvs_melt = 0.0;
        if (e_snow_need > 0.0) {
            double frac_sm = e_used_snow / ((e_snow_need > 1.0e-30) ? e_snow_need : 1.0e-30);
            dvs_melt = frac_sm * vsn;
            vsn -= dvs_melt;
            esn += e_used_snow;
        }
        double e_melt_rem = e_melt_top - e_used_snow;

        double e_bot_ocn = an * dt * f_bot_pot;
        q_ocn_delta -= e_bot_ocn;
        double e_cond_bot = an * dt * f_cond_bot;
        double e_bot_net = e_bot_ocn - e_cond_bot;
        double e_total_melt = e_melt_rem + ((e_bot_net > 0.0) ? e_bot_net : 0.0);
        double e_total_grow = (e_bot_net < 0.0) ? (-e_bot_net) : 0.0;

        double s_bot_eff = 0.5 * ((s_ocn[col] > 0.0) ? s_ocn[col] : 0.0);
        if (s_bot_eff > S_LAY[3]) s_bot_eff = S_LAY[3];
        double q_new_bot = ice_q(t_freeze, s_bot_eff);
        double dv_grow = e_total_grow / ((-q_new_bot > 1.0) ? (-q_new_bot) : 1.0);
        vn += dv_grow;
        ei[3] -= e_total_grow;

        double e_ice_pool = -(ei[0] + ei[1] + ei[2] + ei[3]);
        double dv_melt = 0.0, e_surplus = 0.0;
        int warm_melt = (e_ice_pool <= 0.0 && e_total_melt > 0.0);
        if (e_ice_pool > 0.0) {
            double e_mu = (e_total_melt < e_ice_pool) ? e_total_melt : e_ice_pool;
            e_surplus = e_total_melt - e_mu;
            double fim = e_mu / ((e_ice_pool > 1.0e-30) ? e_ice_pool : 1.0e-30);
            dv_melt = fim * vn;
            vn -= dv_melt; if (vn < 0.0) vn = 0.0;
            for (int l = 0; l < 4; ++l) ei[l] *= (1.0 - fim);
        } else if (warm_melt) {
            e_surplus = e_total_melt;
            dv_melt = vn;
            vn = 0.0;
        }
        int gone = (vn <= 0.0 || warm_melt);
        if (gone) {
            q_ocn_delta += e_surplus + esn + ei[0] + ei[1] + ei[2] + ei[3];
            an = 0.0; vn = 0.0; vsn = 0.0; esn = 0.0; tsfn = 0.0; apn = 0.0; hpn = 0.0;
            ei[0] = ei[1] = ei[2] = ei[3] = 0.0;
        } else {
            q_ocn_delta += e_surplus;
            double r_side = (3.14159265358979323846 / floe_diam_m) * w_lat * dt;
            if (r_side < 0.0) r_side = 0.0; if (r_side > 0.5) r_side = 0.5;
            double e_lat = -r_side * (ei[0] + ei[1] + ei[2] + ei[3] + esn);
            q_ocn_delta -= e_lat;
            double keep = 1.0 - r_side;
            an *= keep; vn *= keep; vsn *= keep; esn *= keep;
            for (int l = 0; l < 4; ++l) ei[l] *= keep;

            double mw = (dvs_melt * (RHO_SNOW / RHO_WATER) + dv_melt * (RHO_ICE / RHO_WATER)) / a_orig;
            double hp_new = (hpn + 0.5 * mw) * drain;
            double hp_cap = 0.8 * (vn / a_orig); if (hp_cap < 0.0) hp_cap = 0.0;
            if (hp_new < 0.0) hp_new = 0.0; if (hp_new > hp_cap) hp_new = hp_cap;
            hpn = hp_new;
            double ap_new = 0.5 * hpn / 0.25;
            if (ap_new < 0.0) ap_new = 0.0; if (ap_new > 0.6) ap_new = 0.6;
            apn = ap_new;
        }

        a_io[idx] = an; v_io[idx] = vn; vs_io[idx] = vsn;
        es_io[idx] = esn; tsf_io[idx] = tsfn; ap_io[idx] = apn; hp_io[idx] = hpn;
        for (int l = 0; l < NL; ++l) ei_io[((long long)n * NL + l) * plane + col] = ei[l];
        a_sum_all += an;
    }

    if (fraz > 0.0) {
        double s_fr_eff = 0.5 * ((s_ocn[col] > 0.0) ? s_ocn[col] : 0.0);
        if (s_fr_eff > S_ICE_MEAN) s_fr_eff = S_ICE_MEAN;
        double q_fr = ice_q(t_freeze, s_fr_eff);
        double dv_fr = fraz / ((-q_fr > 1.0) ? (-q_fr) : 1.0);
        double open_a = 1.0 - a_sum_all; if (open_a < 0.0) open_a = 0.0;
        double da_fr = dv_fr / h_frazil_new; if (da_fr > open_a) da_fr = open_a;
        a_io[col] += da_fr;
        v_io[col] += dv_fr;
        for (int l = 0; l < NL; ++l) ei_io[(long long)l * plane + col] -= fraz / 4.0;
        if (dv_fr > 0.0 && tsf_io[col] == 0.0) tsf_io[col] = t_freeze;
    }

    double v_after = 0.0, vs_after = 0.0;
    for (int n = 0; n < NC; ++n) {
        long long idx = (long long)n * plane + col;
        v_after += v_io[idx]; vs_after += vs_io[idx];
    }
    double dv_ice = v_after - v_before;
    double dv_snow = vs_after - vs_before;
    q_ocn_delta_out[col] = q_ocn_delta;
    ice_vol_chg_out[col] = dv_ice;
    fw_to_ocn_out[col] = -(RHO_ICE * dv_ice + RHO_SNOW * dv_snow) + snow_dep;
    atm_energy_in_out[col] = atm_energy_in;
    frazil_used_out[col] = fraz;
}
"""


# ============================================================================
# 4. OPT-IN MIXED-PRECISION KERNELS (ARWEN_OCEAN_MIXED_PREC=1)
#    binary32 arithmetic, binary64 state, flux divergences and column integrals
# ============================================================================

_MIXED_SRC = r"""
extern "C" __global__ void eos_and_n2_f32(
    const double* __restrict__ theta,
    const double* __restrict__ salt,
    const double* __restrict__ rho_ref,
    const double* __restrict__ p_ref,
    const double* __restrict__ h,
    const unsigned char* __restrict__ tm,
    double* __restrict__ rhop_out,
    double* __restrict__ rt_out,
    double* __restrict__ rs_out,
    double* __restrict__ n2_out,
    int nz, int ny, int nx, double g_over_rho0)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    // Wright (1997), eos.py's coefficients (evaluated in binary64 internally to avoid rho - rho_ref cancellation)
    const double a0 = 7.057924e-4, a1 = 3.480336e-7, a2 = -1.112733e-7;
    const double b0 = 5.790749e8,  b1 = 3.516535e6,  b2 = -4.002714e4;
    const double b3 = 2.084372e2,  b4 = 5.944068e5,  b5 = -9.643486e3;
    const double c0 = 1.704853e5,  c1 = 7.904722e2,  c2 = -7.984422;
    const double c3 = 5.140652e-2, c4 = -2.302158e2, c5 = -3.079464;

    double th_p = 0.0, sa_p = 0.0, rt_p = 0.0, rs_p = 0.0, h_p = 0.0;
    for (int k = 0; k < nz; ++k) {
        long long idx = (long long)k * plane + col;
        double t = theta[idx];
        double s = salt[idx];
        double p = p_ref[k];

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

        unsigned char wet_k = tm[idx];
        rhop_out[idx] = wet_k ? (rho - rho_ref[k]) : 0.0;
        rt_out[idx] = rt;
        rs_out[idx] = rs;

        double hk = h[idx];
        if (k > 0) {
            long long prev = idx - plane;
            if (h_p > 0.0 && hk > 0.0) {
                double delta = 0.5 * (h_p + hk);
                n2_out[prev] = -g_over_rho0 * (0.5 * (rt_p + rt) * (th_p - t) + 0.5 * (rs_p + rs) * (sa_p - s)) / delta;
            } else {
                n2_out[prev] = 0.0;
            }
        }
        th_p = t; sa_p = s; rt_p = rt; rs_p = rs; h_p = hk;
    }
    n2_out[(long long)(nz - 1) * plane + col] = 0.0;
}

__device__ __forceinline__ float mc_lim_f32(float r) {
    float a = 2.0f * r;
    float b = 0.5f * (1.0f + r);
    float m = (a < b) ? a : b;
    if (m > 2.0f) m = 2.0f;
    return (m > 0.0f) ? m : 0.0f;
}

__device__ __forceinline__ float face_mc_flux_f32(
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
        float lim = mc_lim_f32(r);
        f = q_u + 0.5f * (1.0f - cfl) * lim * d;
    }
    return T * f;
}

extern "C" __global__ void advect_xy_unsplit_f32(
    const double* __restrict__ theta,
    const double* __restrict__ salt,
    const double* __restrict__ vol,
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
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long plane = (long long)ny * nx;
    long long total = (long long)nz * plane;
    if (gid >= total) return;

    int k = (int)(gid / plane);
    long long rem = gid - (long long)k * plane;
    int j = (int)(rem / nx);
    int i = (int)(rem - (long long)j * nx);
    long long kbase = (long long)k * plane;

    int im = (i == 0) ? (nx - 1) : (i - 1);
    int ip = (i == nx - 1) ? 0 : (i + 1);
    int ip2 = (ip == nx - 1) ? 0 : (ip + 1);

    float vc = tm[gid] ? (float)vol[gid] : 1.0e-30f;
    float th_c = (float)theta[gid];
    float sa_c = (float)salt[gid];

    if (um[gid]) {
        long long i_e  = kbase + (long long)j * nx + ip;
        long long i_w  = kbase + (long long)j * nx + im;
        long long i_e2 = kbase + (long long)j * nx + ip2;
        float ve = tm[i_e] ? (float)vol[i_e] : 1.0e-30f;
        int has_w = (um[i_w] != 0);
        int has_e = (um[i_e] != 0);
        float txf = (float)Tx[gid];
        fx_th[gid] = face_mc_flux_f32(th_c, (float)theta[i_e], (float)theta[i_w], (float)theta[i_e2], has_w, has_e, txf, vc, ve, dt);
        fx_sa[gid] = face_mc_flux_f32(sa_c, (float)salt[i_e],  (float)salt[i_w],  (float)salt[i_e2],  has_w, has_e, txf, vc, ve, dt);
    } else {
        fx_th[gid] = 0.0f;
        fx_sa[gid] = 0.0f;
    }

    if (vm[gid]) {
        float th_n, sa_n, vn;
        if (j + 1 < ny) {
            long long i_n = kbase + (long long)(j + 1) * nx + i;
            th_n = (float)theta[i_n]; sa_n = (float)salt[i_n];
            vn = tm[i_n] ? (float)vol[i_n] : 1.0e-30f;
        } else if (tripolar) {
            long long i_n = kbase + (long long)(ny - 1) * nx + (nx - 1 - i);
            th_n = (float)theta[i_n]; sa_n = (float)salt[i_n];
            vn = tm[i_n] ? (float)vol[i_n] : 1.0e-30f;
        } else {
            th_n = 0.0f; sa_n = 0.0f; vn = 1.0e-30f;
        }
        int has_s = (j > 0) && (vm[kbase + (long long)(j - 1) * nx + i] != 0);
        float th_s = (j > 0) ? (float)theta[kbase + (long long)(j - 1) * nx + i] : 0.0f;
        float sa_s = (j > 0) ? (float)salt[kbase + (long long)(j - 1) * nx + i]  : 0.0f;
        int has_n;
        float th_n2, sa_n2;
        if (j + 1 < ny) {
            has_n = (vm[kbase + (long long)(j + 1) * nx + i] != 0);
        } else if (tripolar) {
            has_n = (ny >= 2) && (vm[kbase + (long long)(ny - 2) * nx + (nx - 1 - i)] != 0);
        } else {
            has_n = 0;
        }
        if (j + 2 < ny) {
            long long i_n2 = kbase + (long long)(j + 2) * nx + i;
            th_n2 = (float)theta[i_n2]; sa_n2 = (float)salt[i_n2];
        } else if (tripolar) {
            int row_n2 = (j == ny - 2) ? (ny - 1) : ((ny >= 2) ? (ny - 2) : (ny - 1));
            long long i_n2 = kbase + (long long)row_n2 * nx + (nx - 1 - i);
            th_n2 = (float)theta[i_n2]; sa_n2 = (float)salt[i_n2];
        } else {
            th_n2 = 0.0f; sa_n2 = 0.0f;
        }
        float tyf = (float)Ty[gid];
        fy_th[gid] = face_mc_flux_f32(th_c, th_n, th_s, th_n2, has_s, has_n, tyf, vc, vn, dt);
        fy_sa[gid] = face_mc_flux_f32(sa_c, sa_n, sa_s, sa_n2, has_s, has_n, tyf, vc, vn, dt);
    } else {
        fy_th[gid] = 0.0f;
        fy_sa[gid] = 0.0f;
    }
}

extern "C" __global__ void advect_z_upd_unsplit_mixed_col(
    const double* __restrict__ theta,
    const double* __restrict__ salt,
    const double* __restrict__ vol,
    const double* __restrict__ Tx,
    const double* __restrict__ Ty,
    const double* __restrict__ Tz,
    const float* __restrict__ fx_th,
    const float* __restrict__ fx_sa,
    const float* __restrict__ fy_th,
    const float* __restrict__ fy_sa,
    const unsigned char* __restrict__ tm,
    double* __restrict__ th_out,
    double* __restrict__ sa_out,
    double* __restrict__ vo_out,
    int nz, int ny, int nx, double dt)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    int j = col / nx;
    int i = col - j * nx;
    int im = (i == 0) ? (nx - 1) : (i - 1);
    int w_col = j * nx + im;
    int s_col = (j > 0) ? ((j - 1) * nx + i) : -1;
    float dtf = (float)dt;

    float fz_th_above = 0.0f, fz_sa_above = 0.0f;
    double tz_above = 0.0;
    for (int k = 0; k < nz; ++k) {
        long long idx = (long long)k * plane + col;
        int wet_k = (tm[idx] != 0);
        int wet_dn = (k + 1 < nz) && (tm[idx + plane] != 0);
        double tz_cur = -Tz[idx];
        float fz_th = 0.0f, fz_sa = 0.0f;
        if (wet_k && wet_dn) {
            float v_k = (float)vol[idx], v_dn = (float)vol[idx + plane];
            int has_above = (k > 0) && (tm[idx - plane] != 0);
            int has_dn2 = (k + 2 < nz) && (tm[idx + 2 * plane] != 0);
            float th_up  = (k > 0) ? (float)theta[idx - plane] : 0.0f;
            float sa_up  = (k > 0) ? (float)salt[idx - plane]  : 0.0f;
            float th_dn2 = (k + 2 < nz) ? (float)theta[idx + 2 * plane] : 0.0f;
            float sa_dn2 = (k + 2 < nz) ? (float)salt[idx + 2 * plane]  : 0.0f;
            float tzf = (float)tz_cur;
            fz_th = face_mc_flux_f32((float)theta[idx], (float)theta[idx + plane], th_up, th_dn2, has_above, has_dn2, tzf, v_k, v_dn, dtf);
            fz_sa = face_mc_flux_f32((float)salt[idx],  (float)salt[idx + plane],  sa_up, sa_dn2, has_above, has_dn2, tzf, v_k, v_dn, dtf);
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
            double acc_th = ((double)fx_th[idx] - (double)fx_th[idx_w])
                          + ((double)fy_th[idx] - ((idx_s >= 0) ? (double)fy_th[idx_s] : 0.0))
                          + ((double)fz_th - (double)fz_th_above);
            double acc_sa = ((double)fx_sa[idx] - (double)fx_sa[idx_w])
                          + ((double)fy_sa[idx] - ((idx_s >= 0) ? (double)fy_sa[idx_s] : 0.0))
                          + ((double)fz_sa - (double)fz_sa_above);
            th_out[idx] = (theta[idx] * v0 - dt * acc_th) / vn_safe;
            sa_out[idx] = (salt[idx] * v0 - dt * acc_sa) / vn_safe;
            vo_out[idx] = vn;
        } else {
            th_out[idx] = 0.0;
            sa_out[idx] = 0.0;
            vo_out[idx] = 0.0;
        }
        fz_th_above = fz_th; fz_sa_above = fz_sa; tz_above = tz_cur;
    }
}

extern "C" __global__ void hdiff_flux_f32(
    const double* __restrict__ th, const double* __restrict__ sa,
    const float* __restrict__ dzu, const float* __restrict__ dzv,
    const double* __restrict__ su_n, const double* __restrict__ sv_n,
    const float* __restrict__ dyu, const float* __restrict__ dxu,
    const float* __restrict__ dxv, const float* __restrict__ dyv,
    const unsigned char* __restrict__ um, const unsigned char* __restrict__ vm,
    float* __restrict__ fx_th, float* __restrict__ fx_sa,
    float* __restrict__ fy_th, float* __restrict__ fy_sa,
    int nz, int ny, int nx, int tripolar, float kappa_h)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long ntot = (long long)nz * ny * nx;
    if (idx >= ntot) return;
    int plane = ny * nx;
    int k = (int)(idx / plane);
    int rem = (int)(idx - (long long)k * plane);
    int j = rem / nx;
    int i = rem - j * nx;
    long long base = (long long)k * plane;
    int ip = (i + 1 < nx) ? (i + 1) : 0;

    if (um[idx]) {
        long long ie = base + j * nx + ip;
        float coef = -kappa_h * (dzu[idx] * (float)su_n[rem]) * (dyu[rem] / dxu[rem]);
        fx_th[idx] = coef * ((float)th[ie] - (float)th[idx]);
        fx_sa[idx] = coef * ((float)sa[ie] - (float)sa[idx]);
    } else {
        fx_th[idx] = 0.0f; fx_sa[idx] = 0.0f;
    }
    if (vm[idx]) {
        long long in_ = (j + 1 < ny) ? (base + (j + 1) * nx + i)
                       : (tripolar ? (base + (ny - 1) * nx + (nx - 1 - i)) : idx);
        float coef = -kappa_h * (dzv[idx] * (float)sv_n[rem]) * (dxv[rem] / dyv[rem]);
        fy_th[idx] = coef * ((float)th[in_] - (float)th[idx]);
        fy_sa[idx] = coef * ((float)sa[in_] - (float)sa[idx]);
    } else {
        fy_th[idx] = 0.0f; fy_sa[idx] = 0.0f;
    }
}

extern "C" __global__ void hdiff_upd_f64(
    const double* __restrict__ th_in, const double* __restrict__ sa_in,
    const double* __restrict__ vol,
    const float* __restrict__ fx_th, const float* __restrict__ fx_sa,
    const float* __restrict__ fy_th, const float* __restrict__ fy_sa,
    const unsigned char* __restrict__ tm,
    double* __restrict__ th_out, double* __restrict__ sa_out,
    int nz, int ny, int nx, double dt)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long ntot = (long long)nz * ny * nx;
    if (idx >= ntot) return;
    if (!tm[idx]) { th_out[idx] = 0.0; sa_out[idx] = 0.0; return; }
    int plane = ny * nx;
    int k = (int)(idx / plane);
    int rem = (int)(idx - (long long)k * plane);
    int j = rem / nx;
    int i = rem - j * nx;
    int im = (i > 0) ? (i - 1) : (nx - 1);
    long long iw = (long long)k * plane + j * nx + im;
    long long is_ = (long long)k * plane + (j - 1) * nx + i;

    double v = vol[idx];
    double inv_v = 0.0;
    if (v > 0.0) { inv_v = (double)(1.0f / (float)v); inv_v *= (2.0 - v * inv_v); inv_v *= (2.0 - v * inv_v); }
    double dth = -dt * (((double)fx_th[idx] - (double)fx_th[iw]) + ((double)fy_th[idx] - (j > 0 ? (double)fy_th[is_] : 0.0)));
    double dsa = -dt * (((double)fx_sa[idx] - (double)fx_sa[iw]) + ((double)fy_sa[idx] - (j > 0 ? (double)fy_sa[is_] : 0.0)));
    th_out[idx] = (v * th_in[idx] + dth) * inv_v;
    sa_out[idx] = (v * sa_in[idx] + dsa) * inv_v;
}

extern "C" __global__ void tracer_vdiff_mixed_col(
    const double* __restrict__ q_in,
    const double* __restrict__ h_new,
    const double* __restrict__ h_old,
    const double* __restrict__ kappa,
    const double* __restrict__ w_flux,
    double* __restrict__ q_out,
    int nz, int ny, int nx, double dt)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (col >= plane) return;
    float dtf = (float)dt;
    float cp[128], x[128];
    double col_content_before = 0.0;
    double col_h_after = 0.0;
    int k_wet = 0;

    float upper = 0.0f, rhs_prev = 0.0f;
    float c_up = 0.0f;
    float w_up = 0.0f;
    for (int k = 0; k < nz; ++k) {
        long long idx = (long long)k * plane + col;
        double hn = h_new[idx];
        double ho = h_old[idx];
        double qv = q_in[idx];
        if (hn <= 0.0) {
            cp[k] = 0.0f; x[k] = 0.0f;
            q_out[idx] = 0.0;
            c_up = 0.0f; w_up = 0.0f;
            continue;
        }
        k_wet = k + 1;
        col_content_before += ho * qv;
        col_h_after += hn;

        float hnf = (float)hn;
        float hof = (float)ho;
        float c_dn = 0.0f;
        float w_dn = 0.0f;
        if (k + 1 < nz) {
            double h_below = h_new[idx + plane];
            if (h_below > 0.0) {
                float delta = 0.5f * (hnf + (float)h_below);
                c_dn = dtf * (float)kappa[idx] / delta;
                w_dn = dtf * (float)w_flux[idx];
            }
        }
        float a_k = -c_up - ((w_up < 0.0f) ? (-w_up) : 0.0f);
        float c_k = -c_dn - ((w_dn > 0.0f) ? w_dn : 0.0f);
        float b_k = hnf + c_up + c_dn + ((w_up > 0.0f) ? w_up : 0.0f) + ((w_dn < 0.0f) ? (-w_dn) : 0.0f);
        float d_k = hof * (float)qv;

        if (k == 0) {
            upper = c_k / b_k;
            rhs_prev = d_k / b_k;
        } else {
            float diag = b_k - a_k * upper;
            upper = c_k / diag;
            rhs_prev = (d_k - a_k * rhs_prev) / diag;
        }
        cp[k] = upper;
        x[k] = rhs_prev;
        c_up = c_dn;
        w_up = w_dn;
    }
    if (k_wet == 0) return;

    double col_content_after = 0.0;
    float sol = x[k_wet - 1];
    long long last_idx = (long long)(k_wet - 1) * plane + col;
    q_out[last_idx] = (double)sol;
    col_content_after += h_new[last_idx] * (double)sol;
    for (int k = k_wet - 2; k >= 0; --k) {
        sol = x[k] - cp[k] * sol;
        long long idx = (long long)k * plane + col;
        q_out[idx] = (double)sol;
        col_content_after += h_new[idx] * (double)sol;
    }
    if (col_h_after > 0.0) {
        double corr = (col_content_before - col_content_after) / col_h_after;
        for (int k = 0; k < k_wet; ++k) {
            long long idx = (long long)k * plane + col;
            q_out[idx] += corr;
        }
    }
}

"""


@lru_cache(maxsize=4)
def _visc_mod():
    import cupy as cp
    return cp.RawModule(code=_VISC_SRC, options=("-std=c++17",))


@lru_cache(maxsize=4)
def _ocean_mod():
    import cupy as cp
    return cp.RawModule(code=_OCEAN_FUSED_SRC, options=("-std=c++17",))


def _ice_source() -> str:
    """The sea-ice kernels with sea_ice_mevp.py's and grid.py's constants written in (so the kernels cannot
    carry other values than the array code they replace)."""
    from . import sea_ice_mevp as I
    from .grid import CP0 as _CP0, RHO0 as _RHO0

    if len(I.S_ICE_LAYERS) != 4:
        raise ValueError("the fused sea-ice thermodynamics are written for four ice layers")
    values = {"RHO_ICE": I.RHO_ICE, "RHO_SNOW": I.RHO_SNOW, "RHO_WATER": I.RHO_WATER, "RHO0": _RHO0,
              "CP0": _CP0, "CP_ICE": I.CP_ICE, "CP_WATER": I.CP_WATER, "L_FUSION": I.L_FUSION,
              "MU_SAL": I.MU_SAL, "K_ICE_0": I.K_ICE_0, "BETA_K": I.BETA_K, "K_SNOW": I.K_SNOW,
              "STEFAN_BOLTZ": I.STEFAN_BOLTZ, "S_ICE_MEAN": I.S_ICE_MEAN,
              **{f"S_LAY{i}": s for i, s in enumerate(I.S_ICE_LAYERS)}}
    src = _ICE_FUSED_SRC
    for name, value in values.items():
        src = src.replace(f"@{name}@", repr(float(value)))
    if "@" in src:
        raise ValueError("a sea-ice kernel constant was left unset")
    return src


@lru_cache(maxsize=4)
def _ice_mod():
    import cupy as cp
    return cp.RawModule(code=_ice_source(), options=("-std=c++17",))


@lru_cache(maxsize=4)
def _mixed_mod():
    import cupy as cp
    return cp.RawModule(code=_MIXED_SRC, options=("-std=c++17",))


def _c2_f32(cp, a, ny, nx):
    return cp.ascontiguousarray(cp.broadcast_to(a, (ny, nx)), dtype=cp.float32)


def _c2_f64(cp, a, ny, nx):
    return cp.ascontiguousarray(cp.broadcast_to(a, (ny, nx)), dtype=cp.float64)


def _u8(cp, a):
    if a.dtype == cp.uint8 and a.flags.c_contiguous:
        return a
    return cp.ascontiguousarray(a.astype(cp.uint8))


def ocean_viscosity_fused_cuda(model, u, v, um, vm, tm, do_lap: bool, do_bih: bool):
    cp = model.xp
    g32, p = model.g32, model.p
    nz, ny, nx = u.shape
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
            "tm": _u8(cp, tm),
            "um": _u8(cp, um),
            "vm": _u8(cp, vm),
        }
        model._fused_visc_cache = cache

    mod = _visc_mod()
    k1 = mod.get_function("visc_lap_and_bih_pass1")
    k_fold = mod.get_function("fold_v_3d_f32")
    k2 = mod.get_function("visc_bih_pass2")

    u_c = cp.ascontiguousarray(u, dtype=cp.float32)
    v_c = cp.ascontiguousarray(v, dtype=cp.float32)
    vu = cp.empty_like(u_c)
    vv = cp.empty_like(v_c)
    Lu = cp.empty_like(u_c) if do_bih else vu
    Lv = cp.empty_like(v_c) if do_bih else vv
    a4 = cp.empty_like(u_c) if do_bih else vu

    ntot = nz * ny * nx
    threads = 256
    blocks = (ntot + threads - 1) // threads
    trip_i = 1 if model.tripolar else 0
    do_smag = 1 if (do_lap and p.visc_smag > 0.0) else 0
    smag_c2 = np.float32((p.visc_smag / math.pi) ** 2)
    bih_c2 = np.float32(p.visc_biharmonic ** 2)
    bih_min = np.float32(p.visc_biharmonic_min)

    k1((blocks,), (threads,), (
        u_c, v_c, cache["tm"], cache["um"], cache["vm"],
        cache["dxt"], cache["dyt"], cache["dxu"], cache["dyu"],
        cache["dxv"], cache["dyv"], cache["dxq"], cache["dyq"],
        cache["ax"], cache["ay"], cache["vlim"], cache["bdel"], cache["blim"],
        vu, vv, Lu, Lv, a4,
        np.int32(nz), np.int32(ny), np.int32(nx), np.int32(trip_i),
        np.int32(1 if do_lap else 0), np.int32(do_smag), smag_c2,
        np.int32(1 if do_bih else 0), bih_c2, bih_min,
    ))
    half_blocks = (nz * ((nx + 1) // 2) + threads - 1) // threads
    if model.tripolar and do_lap:
        k_fold((half_blocks,), (threads,), (vv, np.int32(nz), np.int32(ny), np.int32(nx)))
    if do_bih:
        if model.tripolar:
            k_fold((half_blocks,), (threads,), (Lv, np.int32(nz), np.int32(ny), np.int32(nx)))
        k2((blocks,), (threads,), (
            Lu, Lv, a4, cache["tm"], cache["um"], cache["vm"],
            cache["dxt"], cache["dyt"], cache["dxu"], cache["dyu"],
            cache["dxv"], cache["dyv"], cache["dxq"], cache["dyq"],
            vu, vv, np.int32(nz), np.int32(ny), np.int32(nx), np.int32(trip_i),
            np.int32(1 if do_lap else 0),
        ))
        if model.tripolar:
            k_fold((half_blocks,), (threads,), (vv, np.int32(nz), np.int32(ny), np.int32(nx)))
    return vu, vv


def ocean_n2_cuda(theta, salt, r_t, r_s, h, cp):
    nz, ny, nx = theta.shape
    out = cp.empty_like(h)
    ker = _ocean_mod().get_function("ocean_n2_f64")
    ntot = nz * ny * nx
    threads = 256
    ker(((ntot + threads - 1) // threads,), (threads,), (
        cp.ascontiguousarray(theta), cp.ascontiguousarray(salt),
        cp.ascontiguousarray(r_t), cp.ascontiguousarray(r_s),
        cp.ascontiguousarray(h), out,
        np.int32(nz), np.int32(ny), np.int32(nx), np.float64(GRAVITY / RHO0),
    ))
    return out


def ocean_eos_n2_f32_cuda(theta, salt, rho_ref, p_ref, h, tm_u8, cp):
    nz, ny, nx = theta.shape
    rhop = cp.empty_like(theta)
    rt = cp.empty_like(theta)
    rs = cp.empty_like(theta)
    n2 = cp.empty_like(theta)
    ker = _mixed_mod().get_function("eos_and_n2_f32")
    plane = ny * nx
    threads = 256
    ker(((plane + threads - 1) // threads,), (threads,), (
        cp.ascontiguousarray(theta), cp.ascontiguousarray(salt),
        cp.ascontiguousarray(rho_ref.reshape(-1)), cp.ascontiguousarray(p_ref.reshape(-1)),
        cp.ascontiguousarray(h), tm_u8, rhop, rt, rs, n2,
        np.int32(nz), np.int32(ny), np.int32(nx), np.float64(GRAVITY / RHO0),
    ))
    return rhop, rt, rs, n2


def ocean_baroclinic_mom_cuda(model, st, rhop, s_old, kappa_m, vu_visc, vv_visc, n_ab: int):
    cp = model.xp
    g, g32, p = model.g, model.g32, model.p
    nz, ny, nx = rhop.shape
    cache = getattr(model, "_fused_bc_cache", None)
    if cache is None:
        cache = {
            "dzt": cp.ascontiguousarray(g["dzt"], dtype=cp.float64),
            "dzu": cp.ascontiguousarray(g["dzu"], dtype=cp.float32),
            "dzv": cp.ascontiguousarray(g["dzv"], dtype=cp.float32),
            "dxu64": _c2_f64(cp, g["dxu"], ny, nx),
            "dyv64": _c2_f64(cp, g["dyv"], ny, nx),
            "dxu32": _c2_f32(cp, g32["dxu"], ny, nx),
            "dyv32": _c2_f32(cp, g32["dyv"], ny, nx),
            "area_q": _c2_f32(cp, g32["area_q"], ny, nx),
            "f_q": _c2_f32(cp, g32["f_q"], ny, nx),
            "zc": cp.ascontiguousarray(model.zc, dtype=cp.float64),
            "dz_nom": cp.ascontiguousarray(g32["dz_nom"].reshape(-1), dtype=cp.float32),
            "tm": _u8(cp, g["tmask"]),
            "um": _u8(cp, g["umask"]),
            "vm": _u8(cp, g["vmask"]),
            "umb": _u8(cp, g["Hu"] > 0),
            "vmb": _u8(cp, g["Hv"] > 0),
        }
        model._fused_bc_cache = cache

    mod = _ocean_mod()
    k1 = mod.get_function("ocean_bc_pass1_col")
    k2 = mod.get_function("ocean_bc_pass2_aux")
    k3 = mod.get_function("ocean_bc_pass3_tend")
    k_fv = mod.get_function("ocean_bc_fold_v_fix")

    u_c = cp.ascontiguousarray(st["u"], dtype=cp.float32)
    v_c = cp.ascontiguousarray(st["v"], dtype=cp.float32)
    s_c = cp.ascontiguousarray(s_old, dtype=cp.float64)
    rhop_c = cp.ascontiguousarray(rhop, dtype=cp.float64)
    km_c = cp.ascontiguousarray(kappa_m, dtype=cp.float64)

    phi = cp.empty_like(rhop_c)
    ubar0 = cp.empty((ny, nx), dtype=cp.float32)
    vbar0 = cp.empty((ny, nx), dtype=cp.float32)
    Du = cp.empty((ny, nx), dtype=cp.float64)
    Dv = cp.empty((ny, nx), dtype=cp.float64)
    r_bu = cp.empty((ny, nx), dtype=cp.float32)
    r_bv = cp.empty((ny, nx), dtype=cp.float32)
    kbu = cp.empty((ny, nx), dtype=cp.int32)
    kbv = cp.empty((ny, nx), dtype=cp.int32)

    plane = ny * nx
    ntot = nz * plane
    threads = 256
    trip_i = 1 if model.tripolar else 0

    k1(((plane + threads - 1) // threads,), (threads,), (
        rhop_c, cache["dzt"], cache["dzu"], cache["dzv"], u_c, v_c,
        cp.ascontiguousarray(st["ubt"], dtype=cp.float64),
        cp.ascontiguousarray(st["vbt"], dtype=cp.float64),
        s_c, cache["um"], cache["vm"], cache["umb"], cache["vmb"],
        phi, ubar0, vbar0, Du, Dv, r_bu, r_bv, kbu, kbv,
        np.int32(nz), np.int32(ny), np.int32(nx), np.int32(trip_i),
        np.float64(GRAVITY / RHO0), np.float32(p.cd_bottom), np.float32(p.u_tide ** 2),
    ))

    hu = cp.empty_like(u_c)
    hv = cp.empty_like(v_c)
    qp = cp.empty_like(u_c)
    qr = cp.empty_like(u_c) if p.advection else qp
    Ut_bc = cp.empty_like(u_c)
    Vt_bc = cp.empty_like(v_c)
    K = cp.empty_like(u_c) if p.advection else qp

    k2(((ntot + threads - 1) // threads,), (threads,), (
        u_c, v_c, cache["dzu"], cache["dzv"], s_c,
        cache["dxu32"], cache["dyv32"], cache["area_q"], cache["f_q"],
        ubar0, vbar0, cache["um"], cache["vm"],
        hu, hv, qp, qr, Ut_bc, Vt_bc, K,
        np.int32(nz), np.int32(ny), np.int32(nx), np.int32(trip_i),
        np.int32(1 if p.advection else 0),
    ))

    Gu = cp.empty_like(u_c)
    Gv = cp.empty_like(v_c)
    us = cp.empty_like(u_c)
    vs = cp.empty_like(v_c)
    w_adv_u = cp.empty_like(u_c) if p.advection else None
    w_adv_v = cp.empty_like(v_c) if p.advection else None
    nu_u = cp.empty_like(u_c)
    nu_v = cp.empty_like(v_c)

    gu1 = cp.ascontiguousarray(st["gu1"], dtype=cp.float32) if n_ab >= 1 else u_c
    gu2 = cp.ascontiguousarray(st["gu2"], dtype=cp.float32) if n_ab >= 2 else u_c
    gv1 = cp.ascontiguousarray(st["gv1"], dtype=cp.float32) if n_ab >= 1 else v_c
    gv2 = cp.ascontiguousarray(st["gv2"], dtype=cp.float32) if n_ab >= 2 else v_c
    has_visc = 1 if (vu_visc is not None) else 0
    vu_arg = vu_visc if has_visc else u_c
    vv_arg = vv_visc if has_visc else v_c
    w_old_arg = cp.ascontiguousarray(st["w"], dtype=cp.float32) if p.advection else u_c
    wu_arg = w_adv_u if p.advection else u_c
    wv_arg = w_adv_v if p.advection else v_c

    k3(((ntot + threads - 1) // threads,), (threads,), (
        phi, rhop_c, cache["zc"], cache["dxu64"], cache["dyv64"],
        cache["dxu32"], cache["dyv32"], u_c, v_c, hu, hv, qp, qr, Ut_bc, Vt_bc, K,
        gu1, gu2, gv1, gv2, vu_arg, vv_arg, w_old_arg, km_c,
        cache["dz_nom"], kbu, kbv, cache["um"], cache["vm"],
        Gu, Gv, us, vs, wu_arg, wv_arg, nu_u, nu_v,
        np.int32(nz), np.int32(ny), np.int32(nx), np.int32(trip_i),
        np.int32(1 if p.advection else 0), np.int32(n_ab), np.int32(has_visc),
        np.float64(GRAVITY / RHO0), np.float32(p.dt), np.float32(p.bottom_sliver_frac),
    ))
    if model.tripolar:
        half_blocks = (nz * ((nx + 1) // 2) + threads - 1) // threads
        k_fv((half_blocks,), (threads,), (
            v_c, gv1, gv2, vv_arg, cache["vm"], Gv, vs,
            np.int32(nz), np.int32(ny), np.int32(nx), np.int32(n_ab),
            np.int32(has_visc), np.float32(p.dt),
        ))
    return Gu, Gv, us, vs, hu, hv, Du, Dv, r_bu, r_bv, w_adv_u, w_adv_v, nu_u, nu_v


def ocean_bt_recon_cuda(model, uss, vss, U, V, Um, Vm, s_old, s_new):
    cp = model.xp
    g = model.g
    nz, ny, nx = uss.shape
    cache = getattr(model, "_fused_recon_cache", None)
    if cache is None:
        cache = {
            "dzt": cp.ascontiguousarray(g["dzt"], dtype=cp.float64),
            "dzu": cp.ascontiguousarray(g["dzu"], dtype=cp.float32),
            "dzv": cp.ascontiguousarray(g["dzv"], dtype=cp.float32),
            "dyu": _c2_f64(cp, g["dyu"], ny, nx),
            "dxv": _c2_f64(cp, g["dxv"], ny, nx),
            "area": _c2_f64(cp, g["area"], ny, nx),
            "tm": _u8(cp, g["tmask"]),
            "um": _u8(cp, g["umask"]),
            "vm": _u8(cp, g["vmask"]),
            "umb": _u8(cp, g["Hu"] > 0),
            "vmb": _u8(cp, g["Hv"] > 0),
        }
        model._fused_recon_cache = cache

    mod = _ocean_mod()
    ker = mod.get_function("ocean_bt_recon_transports")
    k_fv32 = _visc_mod().get_function("fold_v_3d_f32")
    k_fv64 = mod.get_function("fold_v_3d_f64")

    u_new = cp.empty_like(uss)
    v_new = cp.empty_like(vss)
    Tx = cp.empty((nz, ny, nx), dtype=cp.float64)
    Ty = cp.empty((nz, ny, nx), dtype=cp.float64)
    vol0 = cp.empty((nz, ny, nx), dtype=cp.float64)
    h_new = cp.empty((nz, ny, nx), dtype=cp.float64)

    plane = ny * nx
    threads = 256
    trip_i = 1 if model.tripolar else 0
    ker(((plane + threads - 1) // threads,), (threads,), (
        cp.ascontiguousarray(uss, dtype=cp.float32),
        cp.ascontiguousarray(vss, dtype=cp.float32),
        cp.ascontiguousarray(U, dtype=cp.float64),
        cp.ascontiguousarray(V, dtype=cp.float64),
        cp.ascontiguousarray(Um, dtype=cp.float64),
        cp.ascontiguousarray(Vm, dtype=cp.float64),
        cp.ascontiguousarray(s_old, dtype=cp.float64),
        cp.ascontiguousarray(s_new, dtype=cp.float64),
        cache["dzt"], cache["dzu"], cache["dzv"],
        cache["dyu"], cache["dxv"], cache["area"],
        cache["tm"], cache["um"], cache["vm"], cache["umb"], cache["vmb"],
        u_new, v_new, Tx, Ty, vol0, h_new,
        np.int32(nz), np.int32(ny), np.int32(nx), np.int32(trip_i),
    ))
    if model.tripolar:
        half_blocks = (nz * ((nx + 1) // 2) + threads - 1) // threads
        k_fv32((half_blocks,), (threads,), (v_new, np.int32(nz), np.int32(ny), np.int32(nx)))
        k_fv64((half_blocks,), (threads,), (Ty, np.int32(nz), np.int32(ny), np.int32(nx)))
    return u_new, v_new, Tx, Ty, vol0, h_new


def ocean_pre_kpp_cuda(model, s_old, u, v, fast_exp_f32: bool):
    cp = model.xp
    g, p = model.g, model.p
    nz, ny, nx = u.shape
    cache = getattr(model, "_fused_prekpp_cache", None)
    if cache is None:
        cache = {
            "dzt": cp.ascontiguousarray(g["dzt"], dtype=cp.float64),
            "zc": cp.ascontiguousarray(model.zc, dtype=cp.float64),
            "zw": cp.ascontiguousarray(model.zw, dtype=cp.float64),
            "tm": _u8(cp, g["tmask"]),
        }
        model._fused_prekpp_cache = cache
    h = cp.empty((nz, ny, nx), dtype=cp.float64)
    depth_t = cp.empty((nz, ny, nx), dtype=cp.float64)
    depth_w = cp.empty((nz, ny, nx), dtype=cp.float64)
    sw_w = cp.empty((nz, ny, nx), dtype=cp.float64)
    uT = cp.empty((nz, ny, nx), dtype=cp.float32)
    vT = cp.empty((nz, ny, nx), dtype=cp.float32)
    ker = _ocean_mod().get_function("ocean_pre_kpp_kernel")
    ntot = nz * ny * nx
    threads = 256
    ker(((ntot + threads - 1) // threads,), (threads,), (
        cache["dzt"], cache["zc"], cache["zw"],
        cp.ascontiguousarray(s_old, dtype=cp.float64),
        cp.ascontiguousarray(u, dtype=cp.float32),
        cp.ascontiguousarray(v, dtype=cp.float32),
        cache["tm"], h, depth_t, depth_w, sw_w, uT, vT,
        np.int32(nz), np.int32(ny), np.int32(nx),
        np.float64(p.jerlov_r), np.float64(1.0 / p.jerlov_z1), np.float64(1.0 / p.jerlov_z2),
        np.int32(1 if fast_exp_f32 else 0),
    ))
    return h, depth_t, depth_w, sw_w, uT, vT


def ocean_tracer_surface_forcing_cuda(model, theta_a, salt_a, vol_a, s_old, q_sw, q_ns, sflux, nonlocal_arr, w_imp, fast_exp_f32: bool = False):
    cp = model.xp
    g, p = model.g, model.p
    nz, ny, nx = theta_a.shape
    cache = getattr(model, "_fused_sfc_cache", None)
    if cache is None:
        cache = {
            "zw": cp.ascontiguousarray(model.zw, dtype=cp.float64),
            "area": _c2_f64(cp, g["area"], ny, nx),
            "kmt": cp.ascontiguousarray(g["kmt"], dtype=cp.int32),
            "tm": _u8(cp, g["tmask"]),
        }
        model._fused_sfc_cache = cache

    theta_b = cp.empty_like(theta_a)
    salt_b = cp.empty_like(salt_a)
    hh = cp.empty_like(theta_a)
    hh_new = cp.empty_like(theta_a)

    ker = _ocean_mod().get_function("ocean_tracer_surface_forcing")
    plane = ny * nx
    threads = 256
    ker(((plane + threads - 1) // threads,), (threads,), (
        cp.ascontiguousarray(theta_a), cp.ascontiguousarray(salt_a),
        cp.ascontiguousarray(vol_a), cache["zw"],
        cp.ascontiguousarray(s_old), cache["area"],
        _c2_f64(cp, q_sw, ny, nx), _c2_f64(cp, q_ns, ny, nx),
        _c2_f64(cp, sflux, ny, nx),
        cp.ascontiguousarray(nonlocal_arr), cp.ascontiguousarray(w_imp),
        cache["kmt"], cache["tm"],
        theta_b, salt_b, hh, hh_new,
        np.int32(nz), np.int32(ny), np.int32(nx),
        np.float64(p.dt), np.float64(RHO0 * CP0),
        np.float64(p.jerlov_r), np.float64(1.0 / p.jerlov_z1), np.float64(1.0 / p.jerlov_z2),
        np.int32(1 if fast_exp_f32 else 0),
    ))
    return theta_b, salt_b, hh, hh_new


def ocean_advect_mixed_cuda(theta, salt, vol, Tx, Ty, Tz, um, vm, tm, tripolar: bool, dt: float, order: int, cp):
    del order  # unsplit 3-D advection is direction-order invariant
    nz, ny, nx = theta.shape
    mod = _mixed_mod()
    kxy = mod.get_function("advect_xy_unsplit_f32")
    kz  = mod.get_function("advect_z_upd_unsplit_mixed_col")
    k_fv32 = _visc_mod().get_function("fold_v_3d_f32")

    um8, vm8, tm8 = _u8(cp, um), _u8(cp, vm), _u8(cp, tm)
    ntot = nz * ny * nx
    plane = ny * nx
    threads = 256
    blocks = (ntot + threads - 1) // threads
    half_blocks = (nz * ((nx + 1) // 2) + threads - 1) // threads
    trip_i = 1 if tripolar else 0

    th_in = cp.ascontiguousarray(theta, dtype=cp.float64)
    sa_in = cp.ascontiguousarray(salt, dtype=cp.float64)
    vo_in = cp.ascontiguousarray(vol, dtype=cp.float64)
    fx_th = cp.empty((nz, ny, nx), dtype=cp.float32)
    fx_sa = cp.empty((nz, ny, nx), dtype=cp.float32)
    fy_th = cp.empty((nz, ny, nx), dtype=cp.float32)
    fy_sa = cp.empty((nz, ny, nx), dtype=cp.float32)
    th_out = cp.empty_like(th_in)
    sa_out = cp.empty_like(sa_in)
    vo_out = cp.empty_like(vo_in)

    kxy((blocks,), (threads,), (
        th_in, sa_in, vo_in, Tx, Ty, tm8, um8, vm8,
        fx_th, fx_sa, fy_th, fy_sa,
        np.int32(nz), np.int32(ny), np.int32(nx), np.int32(trip_i), np.float32(dt),
    ))
    if tripolar:
        k_fv32((half_blocks,), (threads,), (fy_th, np.int32(nz), np.int32(ny), np.int32(nx)))
        k_fv32((half_blocks,), (threads,), (fy_sa, np.int32(nz), np.int32(ny), np.int32(nx)))
    kz(((plane + threads - 1) // threads,), (threads,), (
        th_in, sa_in, vo_in, Tx, Ty, Tz,
        fx_th, fx_sa, fy_th, fy_sa, tm8,
        th_out, sa_out, vo_out, np.int32(nz), np.int32(ny), np.int32(nx), np.float64(dt),
    ))
    return th_out, sa_out, vo_out


def ocean_hdiff_mixed_cuda(model, theta_a, salt_a, vol_a, su_n, sv_n):
    cp = model.xp
    g, g32, p = model.g, model.g32, model.p
    nz, ny, nx = theta_a.shape
    mod = _mixed_mod()
    kf = mod.get_function("hdiff_flux_f32")
    ku = mod.get_function("hdiff_upd_f64")
    k_fv32 = _visc_mod().get_function("fold_v_3d_f32")

    ntot = nz * ny * nx
    threads = 256
    blocks = (ntot + threads - 1) // threads
    trip_i = 1 if model.tripolar else 0

    fx_th = cp.empty((nz, ny, nx), dtype=cp.float32)
    fx_sa = cp.empty((nz, ny, nx), dtype=cp.float32)
    fy_th = cp.empty((nz, ny, nx), dtype=cp.float32)
    fy_sa = cp.empty((nz, ny, nx), dtype=cp.float32)
    th_out = cp.empty_like(theta_a)
    sa_out = cp.empty_like(salt_a)

    kf((blocks,), (threads,), (
        cp.ascontiguousarray(theta_a), cp.ascontiguousarray(salt_a),
        cp.ascontiguousarray(g["dzu"], dtype=cp.float32),
        cp.ascontiguousarray(g["dzv"], dtype=cp.float32),
        cp.ascontiguousarray(su_n, dtype=cp.float64),
        cp.ascontiguousarray(sv_n, dtype=cp.float64),
        _c2_f32(cp, g32["dyu"], ny, nx), _c2_f32(cp, g32["dxu"], ny, nx),
        _c2_f32(cp, g32["dxv"], ny, nx), _c2_f32(cp, g32["dyv"], ny, nx),
        _u8(cp, g["umask"]), _u8(cp, g["vmask"]),
        fx_th, fx_sa, fy_th, fy_sa,
        np.int32(nz), np.int32(ny), np.int32(nx), np.int32(trip_i), np.float32(p.kappa_h),
    ))
    if model.tripolar:
        half_blocks = (nz * ((nx + 1) // 2) + threads - 1) // threads
        k_fv32((half_blocks,), (threads,), (fy_th, np.int32(nz), np.int32(ny), np.int32(nx)))
        k_fv32((half_blocks,), (threads,), (fy_sa, np.int32(nz), np.int32(ny), np.int32(nx)))
    ku((blocks,), (threads,), (
        cp.ascontiguousarray(theta_a), cp.ascontiguousarray(salt_a),
        cp.ascontiguousarray(vol_a), fx_th, fx_sa, fy_th, fy_sa, _u8(cp, g["tmask"]),
        th_out, sa_out, np.int32(nz), np.int32(ny), np.int32(nx), np.float64(p.dt),
    ))
    return th_out, sa_out


def tracer_vdiff_mixed_cuda(q_in, h_new, h_old, kappa, w_flux, dt: float, cp):
    nz, ny, nx = q_in.shape
    out = cp.empty_like(q_in)
    ker = _mixed_mod().get_function("tracer_vdiff_mixed_col")
    plane = ny * nx
    threads = 256
    ker(((plane + threads - 1) // threads,), (threads,), (
        cp.ascontiguousarray(q_in), cp.ascontiguousarray(h_new),
        cp.ascontiguousarray(h_old), cp.ascontiguousarray(kappa),
        cp.ascontiguousarray(w_flux), out,
        np.int32(nz), np.int32(ny), np.int32(nx), np.float64(dt),
    ))
    return out


def ice_advect_batch_cuda(ice_model, a, v, vs, ei, es, geometry):
    cp = ice_model.xp
    ny, nx = ice_model.ny, ice_model.nx
    nsub, dts_over_area, x_faces, y_faces = geometry
    Tx, pos_x, x_coeff, um_w, um_e = x_faces
    Ty, pos_y, y_coeff, vm_s, vm_n = y_faces
    g = ice_model.g

    nc, nl = a.shape[0], ei.shape[1]
    nplanes = 4 * nc + nc * nl
    buf_a = cp.empty((nplanes, ny, nx), dtype=cp.float64)
    buf_a[0:nc] = a
    buf_a[nc:2*nc] = v
    buf_a[2*nc:3*nc] = vs
    buf_a[3*nc:3*nc + nc*nl] = ei.reshape(nc * nl, ny, nx)
    buf_a[3*nc + nc*nl:] = es
    buf_b = cp.empty_like(buf_a)
    fx = cp.empty_like(buf_a)
    fy = cp.empty_like(buf_a)

    mod = _ice_mod()
    kf = mod.get_function("ice_advect_flux_xy")
    ku = mod.get_function("ice_advect_update")
    k_fv64 = _ocean_mod().get_function("fold_v_3d_f64")

    ntot = nplanes * ny * nx
    threads = 256
    blocks = (ntot + threads - 1) // threads
    half_blocks = (nplanes * ((nx + 1) // 2) + threads - 1) // threads
    trip_i = 1 if ice_model.tripolar else 0

    Tx_c = _c2_f64(cp, Tx, ny, nx)
    Ty_c = _c2_f64(cp, Ty, ny, nx)
    xc_c = _c2_f64(cp, x_coeff, ny, nx)
    yc_c = _c2_f64(cp, y_coeff, ny, nx)
    dts_c = _c2_f64(cp, dts_over_area, ny, nx)
    px8, py8 = _u8(cp, pos_x), _u8(cp, pos_y)
    um8, vm8 = _u8(cp, g["umask"][0]), _u8(cp, g["vmask"][0])
    umw8, ume8 = _u8(cp, um_w), _u8(cp, um_e)
    vms8, vmn8 = _u8(cp, vm_s), _u8(cp, vm_n)
    wet8 = _u8(cp, g["wet"])

    cur, nxt = buf_a, buf_b
    for _ in range(nsub):
        kf((blocks,), (threads,), (
            cur, Tx_c, Ty_c, xc_c, yc_c, px8, py8, um8, vm8, umw8, ume8, vms8, vmn8,
            fx, fy, np.int32(nplanes), np.int32(ny), np.int32(nx), np.int32(trip_i),
        ))
        if ice_model.tripolar:
            k_fv64((half_blocks,), (threads,), (fy, np.int32(nplanes), np.int32(ny), np.int32(nx)))
        ku((blocks,), (threads,), (
            cur, fx, fy, dts_c, wet8, nxt, np.int32(nplanes), np.int32(ny), np.int32(nx),
        ))
        cur, nxt = nxt, cur

    return (
        cur[0:nc].copy(),
        cur[nc:2*nc].copy(),
        cur[2*nc:3*nc].copy(),
        cur[3*nc:3*nc + nc*nl].reshape(nc, nl, ny, nx).copy(),
        cur[3*nc + nc*nl:].copy(),
    )


def ice_ridge_rebin_cuda(ice_model, a, v, vs, ei, es, tsf, ap, hp):
    cp, p = ice_model.xp, ice_model.p
    ny, nx = ice_model.ny, ice_model.nx
    a_out = cp.empty_like(a)
    v_out = cp.empty_like(v)
    vs_out = cp.empty_like(vs)
    ei_out = cp.empty_like(ei)
    es_out = cp.empty_like(es)
    tsf_out = cp.empty_like(tsf)
    ap_out = cp.empty_like(ap)
    hp_out = cp.empty_like(hp)
    # the cells over-full by more than 1e-12, counted on the card as _ridge_and_rebin counts them (no copy to
    # the host here: the step reads it back with its other sums)
    a_sum = cp.maximum(a, 0.0).sum(axis=0)
    n_cnt = (cp.maximum(a_sum - 1.0, 0.0) > 1.0e-12).sum(dtype=cp.int32).reshape(1)
    del a_sum

    ker = _ice_mod().get_function("ice_ridge_and_rebin_kernel")
    plane = ny * nx
    threads = 256
    b = p.cat_bounds_m
    ker(((plane + threads - 1) // threads,), (threads,), (
        cp.ascontiguousarray(a), cp.ascontiguousarray(v), cp.ascontiguousarray(vs),
        cp.ascontiguousarray(ei), cp.ascontiguousarray(es), cp.ascontiguousarray(tsf),
        cp.ascontiguousarray(ap), cp.ascontiguousarray(hp),
        a_out, v_out, vs_out, ei_out, es_out, tsf_out, ap_out, hp_out, n_cnt,
        np.int32(ny), np.int32(nx), np.int32(1 if p.ridging else 0),
        np.float64(p.ridge_mult), np.float64(p.h_frazil_new_m),
        np.float64(b[1]), np.float64(b[2]), np.float64(b[3]), np.float64(b[4]),
    ))
    return a_out, v_out, vs_out, ei_out, es_out, tsf_out, ap_out, hp_out, n_cnt


def ice_thermo_cuda(ice_model, a, v, vs, ei, es, tsf, ap, hp, *,
                    t_ocn_c, s_ocn, f_sw_down, f_lw_down, t_air_c, q_sens_lat_up,
                    snowfall_kg_m2_s, frazil_j_m2, u_rel, dt):
    cp, p = ice_model.xp, ice_model.p
    ny, nx = ice_model.ny, ice_model.nx
    a_io = cp.ascontiguousarray(a.copy())
    v_io = cp.ascontiguousarray(v.copy())
    vs_io = cp.ascontiguousarray(vs.copy())
    ei_io = cp.ascontiguousarray(ei.copy())
    es_io = cp.ascontiguousarray(es.copy())
    tsf_io = cp.ascontiguousarray(tsf.copy())
    ap_io = cp.ascontiguousarray(ap.copy())
    hp_io = cp.ascontiguousarray(hp.copy())

    q_ocn_delta = cp.empty((ny, nx), dtype=cp.float64)
    ice_vol_chg = cp.empty((ny, nx), dtype=cp.float64)
    fw_to_ocn = cp.empty((ny, nx), dtype=cp.float64)
    atm_energy_in = cp.empty((ny, nx), dtype=cp.float64)
    frazil_used = cp.empty((ny, nx), dtype=cp.float64)

    ker = _ice_mod().get_function("ice_thermo_kernel")
    plane = ny * nx
    threads = 256
    ker(((plane + threads - 1) // threads,), (threads,), (
        a_io, v_io, vs_io, ei_io, es_io, tsf_io, ap_io, hp_io,
        _c2_f64(cp, t_ocn_c, ny, nx), _c2_f64(cp, s_ocn, ny, nx),
        _c2_f64(cp, f_sw_down, ny, nx), _c2_f64(cp, f_lw_down, ny, nx),
        _c2_f64(cp, t_air_c, ny, nx), _c2_f64(cp, q_sens_lat_up, ny, nx),
        _c2_f64(cp, snowfall_kg_m2_s, ny, nx), _c2_f64(cp, frazil_j_m2, ny, nx),
        _c2_f64(cp, u_rel, ny, nx), _u8(cp, ice_model.g["wet"]),
        q_ocn_delta, ice_vol_chg, fw_to_ocn, atm_energy_in, frazil_used,
        np.int32(ny), np.int32(nx), np.float64(dt),
        np.float64(p.c_io), np.float64(p.ch_io), np.float64(p.ustar_io_min),
        np.float64(p.albedo_ice_cold), np.float64(p.albedo_ice_melt),
        np.float64(p.albedo_snow_cold), np.float64(p.albedo_snow_melt), np.float64(p.albedo_ocean),
        np.float64(p.m1_lat), np.float64(p.m2_lat), np.float64(p.floe_diam_m),
        np.float64(p.pond_drain_days), np.float64(p.h_frazil_new_m),
    ))
    return (
        a_io, v_io, vs_io, ei_io, es_io, tsf_io, ap_io, hp_io,
        q_ocn_delta, ice_vol_chg, fw_to_ocn, atm_energy_in, frazil_used,
    )
