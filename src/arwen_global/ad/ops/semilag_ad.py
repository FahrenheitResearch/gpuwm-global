# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Adjoints of the semi-Lagrangian kernels: departure-point iteration, interpolation and the
quasi-monotone limiter, differentiated through every departure iteration.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import cupy as cp
import numpy as np

from arwen_global.semilag._cuda import get_kernel as _get_unmod_kernel


# =============================================================================
# CUDA C++ Source: Deterministic 128-bit Fixed-Point Scatter + Exact TLM/Adjoint
# =============================================================================

_SEMILAG_AD_CUDA = r"""
#define SL_HALF_PI_D 1.57079632679489661923
#define SL_MAX_ITERS 32

template <typename T> struct sl_traits;

template <> struct sl_traits<float> {
    __device__ __forceinline__ static float floor_(float x) { return floorf(x); }
    __device__ __forceinline__ static float asin_(float x) { return asinf(x); }
    __device__ __forceinline__ static float atan2_(float y, float x) { return atan2f(y, x); }
    __device__ __forceinline__ static void sincos_(float x, float* s, float* c) { sincosf(x, s, c); }
    __device__ __forceinline__ static float rsqrt_(float x) { return rsqrtf(x); }
    __device__ __forceinline__ static float sqrt_(float x) { return sqrtf(x); }
    __device__ __forceinline__ static float abs_(float x) { return fabsf(x); }
    __device__ __forceinline__ static float big() { return 3.402823466e38f; }
};

template <> struct sl_traits<double> {
    __device__ __forceinline__ static double floor_(double x) { return floor(x); }
    __device__ __forceinline__ static double asin_(double x) { return asin(x); }
    __device__ __forceinline__ static double atan2_(double y, double x) { return atan2(y, x); }
    __device__ __forceinline__ static void sincos_(double x, double* s, double* c) { sincos(x, s, c); }
    __device__ __forceinline__ static double rsqrt_(double x) { return rsqrt(x); }
    __device__ __forceinline__ static double sqrt_(double x) { return sqrt(x); }
    __device__ __forceinline__ static double abs_(double x) { return fabs(x); }
    __device__ __forceinline__ static double big() { return 1.7976931348623157e308; }
};

/* -------------------------------------------------------------------------
 * Deterministic 128-bit Fixed-Point Atomic Accumulator (HI=20, LO=40 bits)
 *   - Integer atomicAdd mod 2^64 is strictly commutative and associative.
 *   - Resolution: 2^-60 * ref (~8.6e-19 * ref), finer than IEEE 754 float64.
 *   - Capacity: >16M overlapping writes per cell without lo overflow.
 *   - Exact zero preservation: val == 0.0 performs no write.
 * ------------------------------------------------------------------------- */
__device__ __forceinline__ void sl_atomic_add_det(
    unsigned long long* __restrict__ acc_hi,
    unsigned long long* __restrict__ acc_lo,
    long long idx, double val, double scale_hi)
{
    if (val == 0.0 || scale_hi == 0.0) return;
    const double scaled = val * scale_hi;
    const double fl = floor(scaled);
    const long long hi = (long long)fl;
    const double rem = scaled - fl;
    const unsigned long long lo = (unsigned long long)llrint(rem * 1099511627776.0); /* 2^40 */
    atomicAdd(acc_hi + idx, (unsigned long long)hi);
    atomicAdd(acc_lo + idx, lo);
}

template <typename T>
__device__ __forceinline__ void sl_det_finalize_body(
    const unsigned long long* __restrict__ acc_hi,
    const unsigned long long* __restrict__ acc_lo,
    T* __restrict__ out,
    const double* __restrict__ scale_dn_per_f,
    int F, long long n_per_f)
{
    const long long total = (long long)F * n_per_f;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    const int f = (int)(gid / n_per_f);
    const double sdn = scale_dn_per_f[f];
    if (sdn == 0.0) {
        out[gid] = (T)0;
        return;
    }
    const long long h = (long long)acc_hi[gid];
    const unsigned long long l = acc_lo[gid];
    const long long h_tot = h + (long long)(l >> 40);
    const unsigned long long l_rem = l & 0xFFFFFFFFFFULL;
    const double val = ((double)h_tot + (double)l_rem * 9.094947017729282379150390625e-13) * sdn;
    out[gid] = (T)val;
}

extern "C" __global__ void sl_det_finalize_f32(
    const unsigned long long* acc_hi, const unsigned long long* acc_lo,
    float* out, const double* scale_dn_per_f, int F, long long n_per_f)
{ sl_det_finalize_body<float>(acc_hi, acc_lo, out, scale_dn_per_f, F, n_per_f); }

extern "C" __global__ void sl_det_finalize_f64(
    const unsigned long long* acc_hi, const unsigned long long* acc_lo,
    double* out, const double* scale_dn_per_f, int F, long long n_per_f)
{ sl_det_finalize_body<double>(acc_hi, acc_lo, out, scale_dn_per_f, F, n_per_f); }

/* -------------------------------------------------------------------------
 * Exact Weight & Derivative Helpers (matching kernels.cu normalization)
 * ------------------------------------------------------------------------- */
template <typename T>
__device__ __forceinline__ T sl_latitude(T x, T y, T z)
{
    return sl_traits<T>::atan2_(z, sl_traits<T>::sqrt_(x * x + y * y));
}

template <typename T>
__device__ __forceinline__ int sl_bracket(
    T p, const T* __restrict__ lat_ext, const int* __restrict__ mlut,
    int nb, int nj, T lut_scale)
{
    int b = (int)((p + (T)SL_HALF_PI_D) * lut_scale);
    b = min(max(b, 0), nb - 1);
    int m0 = mlut[b];
    while (m0 > 1 && p < lat_ext[m0]) --m0;
    while (m0 < nj + 1 && p >= lat_ext[m0 + 1]) ++m0;
    return m0;
}

template <typename T>
__device__ __forceinline__ int sl_bracket6(
    T p, const T* __restrict__ lat_ext, const int* __restrict__ mlut,
    int nb, int nj, T lut_scale)
{
    int b = (int)((p + (T)SL_HALF_PI_D) * lut_scale);
    b = min(max(b, 0), nb - 1);
    int m0 = mlut[b];
    while (m0 > 2 && p < lat_ext[m0]) --m0;
    while (m0 < nj + 2 && p >= lat_ext[m0 + 1]) ++m0;
    return m0;
}

template <typename T>
__device__ __forceinline__ void sl_cubic_equispaced_d(T t, T* w, T* dw)
{
    const T a = t;
    const T b = t - (T)1;
    const T c = t - (T)2;
    const T d = t - (T)3;
    const T u0 = -b * c * d * (T)(1.0 / 6.0);
    const T u1 =  a * c * d * (T)0.5;
    const T u2 = -a * b * d * (T)0.5;
    const T u3 =  a * b * c * (T)(1.0 / 6.0);
    const T du0 = -(c * d + b * d + b * c) * (T)(1.0 / 6.0);
    const T du1 =  (c * d + a * d + a * c) * (T)0.5;
    const T du2 = -(b * d + a * d + a * b) * (T)0.5;
    const T du3 =  (b * c + a * c + a * b) * (T)(1.0 / 6.0);
    const T inv = (T)1 / (u0 + u1 + u2 + u3);
    w[0] = u0 * inv; w[1] = u1 * inv; w[2] = u2 * inv; w[3] = u3 * inv;
    const T dsum = du0 + du1 + du2 + du3;
    dw[0] = (du0 - w[0] * dsum) * inv;
    dw[1] = (du1 - w[1] * dsum) * inv;
    dw[2] = (du2 - w[2] * dsum) * inv;
    dw[3] = (du3 - w[3] * dsum) * inv;
}

template <typename T>
__device__ __forceinline__ void sl_quintic_equispaced_d(T t, T* w, T* dw)
{
    const T d[6] = { t, t - (T)1, t - (T)2, t - (T)3, t - (T)4, t - (T)5 };
    const T cc[6] = {
        -(T)(1.0 / 120.0), (T)(1.0 / 24.0), -(T)(1.0 / 12.0),
         (T)(1.0 / 12.0), -(T)(1.0 / 24.0),  (T)(1.0 / 120.0)
    };
    T u[6], du[6];
    T sum_u = (T)0, sum_du = (T)0;
#pragma unroll
    for (int m = 0; m < 6; ++m) {
        T p = (T)1;
        T dp = (T)0;
#pragma unroll
        for (int q = 0; q < 6; ++q) {
            if (q != m) {
                dp = dp * d[q] + p;
                p *= d[q];
            }
        }
        u[m] = cc[m] * p;
        du[m] = cc[m] * dp;
        sum_u += u[m];
        sum_du += du[m];
    }
    const T inv = (T)1 / sum_u;
#pragma unroll
    for (int m = 0; m < 6; ++m) {
        w[m] = u[m] * inv;
        dw[m] = (du[m] - w[m] * sum_du) * inv;
    }
}

template <typename T, int NH>
__device__ __forceinline__ void sl_meridional_weights_d(
    T p, int sst, const T* __restrict__ lat_ext,
    const T* __restrict__ mrden, T* w, T* dw)
{
    T d[NH];
#pragma unroll
    for (int m = 0; m < NH; ++m) d[m] = p - lat_ext[sst + m];
    const T* r = mrden + NH * sst;
    T u[NH], du[NH];
    T sum_u = (T)0, sum_du = (T)0;
#pragma unroll
    for (int m = 0; m < NH; ++m) {
        T prod = (T)1;
        T dprod = (T)0;
#pragma unroll
        for (int q = 0; q < NH; ++q) {
            if (q != m) {
                dprod = dprod * d[q] + prod;
                prod *= d[q];
            }
        }
        u[m] = r[m] * prod;
        du[m] = r[m] * dprod;
        sum_u += u[m];
        sum_du += du[m];
    }
    const T inv = (T)1 / sum_u;
#pragma unroll
    for (int m = 0; m < NH; ++m) {
        w[m] = u[m] * inv;
        dw[m] = (du[m] - w[m] * sum_du) * inv;
    }
}

/* =========================================================================
 * 1. sl_linear TLM & Adjoint
 * ========================================================================= */
template <typename T>
__device__ __forceinline__ void sl_linear_tlm_body(
    const T* __restrict__ src,
    const T* __restrict__ xis, const T* __restrict__ phi, const T* __restrict__ zk,
    const T* __restrict__ dsrc,
    const T* __restrict__ dxis, const T* __restrict__ dphi, const T* __restrict__ dzk,
    const T* __restrict__ lat_ext, const int* __restrict__ mlut,
    const int* __restrict__ rowoff, const int* __restrict__ rowshift,
    T* __restrict__ dout,
    int F, int nk, int nj, int ni, int nb, T lut_scale)
{
    const long long n = (long long)nk * (long long)nj * (long long)ni;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;

    const T p_raw = phi[gid];
    const T p = min(max(p_raw, -(T)SL_HALF_PI_D), (T)SL_HALF_PI_D);
    const bool p_in = (p_raw > -(T)SL_HALF_PI_D && p_raw < (T)SL_HALF_PI_D);
    const T dp = p_in ? dphi[gid] : (T)0;

    const T xk_raw = zk[gid];
    const T xk = min(max(xk_raw, (T)0), (T)(nk - 1));
    const bool k_strict_in = (xk_raw > (T)0 && xk_raw < (T)(nk - 1));
    const bool k_at_lo = (xk_raw == (T)0);
    const bool k_at_hi = (xk_raw == (T)(nk - 1));
    const T dxk = (k_strict_in || k_at_lo || k_at_hi) ? dzk[gid] : (T)0;

    const T xi = xis[gid];
    const T dxi = dxis[gid];

    const T fi = sl_traits<T>::floor_(xi);
    const T ax = xi - fi;
    const bool at_xi_knot = (ax == (T)0);
    int c0 = ((int)fi) % ni; if (c0 < 0) c0 += ni;
    int c1 = c0 + 1; if (c1 >= ni) c1 -= ni;
    int cm1 = c0 - 1; if (cm1 < 0) cm1 += ni;
    const int half = ni >> 1;
    int d0 = c0 + half; if (d0 >= ni) d0 -= ni;
    int d1 = c1 + half; if (d1 >= ni) d1 -= ni;
    int dm1 = cm1 + half; if (dm1 >= ni) dm1 -= ni;

    const int m0 = sl_bracket<T>(p, lat_ext, mlut, nb, nj, lut_scale);
    const T la = lat_ext[m0];
    const T lb = lat_ext[m0 + 1];
    const T inv_dl = (T)1 / (lb - la);
    const T ay_raw = (p - la) * inv_dl;
    const T ay = min(max(ay_raw, (T)0), (T)1);
    const bool ay_valid = (ay_raw >= (T)0 && ay_raw <= (T)1);
    const bool at_phi_knot = p_in && ay_valid && (p == la) && (m0 > 1);
    const T inv_dl_L = at_phi_knot ? ((T)1 / (la - lat_ext[m0 - 1])) : (T)0;

    const int r0 = rowoff[m0], s0 = rowshift[m0];
    const int r1 = rowoff[m0 + 1], s1 = rowshift[m0 + 1];
    const int i00 = r0 + (s0 ? d0 : c0), i01 = r0 + (s0 ? d1 : c1);
    const int i10 = r1 + (s1 ? d0 : c0), i11 = r1 + (s1 ? d1 : c1);
    const int i0m = r0 + (s0 ? dm1 : cm1), i1m = r1 + (s1 ? dm1 : cm1);
    const int rm1 = at_phi_knot ? rowoff[m0 - 1] : 0;
    const int sm1 = at_phi_knot ? rowshift[m0 - 1] : 0;
    const int im0 = rm1 + (sm1 ? d0 : c0), im1 = rm1 + (sm1 ? d1 : c1);

    const int kb = min(max((int)sl_traits<T>::floor_(xk), 0), nk - 2);
    const T az = xk - (T)kb;
    const bool at_zk_knot = k_strict_in && (az == (T)0) && (kb > 0);

    const long long plane = (long long)nj * (long long)ni;
    const long long o0 = (long long)kb * plane;
    const long long o1 = o0 + plane;
    const long long om = at_zk_knot ? (o0 - plane) : o0;
    const T bx = (T)1 - ax, by = (T)1 - ay, bz = (T)1 - az;

    for (int f = 0; f < F; ++f) {
        const T* s = src + (long long)f * n;
        const T* ds = dsrc + (long long)f * n;
        const T v000 = s[o0 + i00], v001 = s[o0 + i01];
        const T v010 = s[o0 + i10], v011 = s[o0 + i11];
        const T v100 = s[o1 + i00], v101 = s[o1 + i01];
        const T v110 = s[o1 + i10], v111 = s[o1 + i11];

        const T dv000 = ds[o0 + i00], dv001 = ds[o0 + i01];
        const T dv010 = ds[o0 + i10], dv011 = ds[o0 + i11];
        const T dv100 = ds[o1 + i00], dv101 = ds[o1 + i01];
        const T dv110 = ds[o1 + i10], dv111 = ds[o1 + i11];

        const T u00 = bx * v000 + ax * v001;
        const T u01 = bx * v010 + ax * v011;
        const T u10 = bx * v100 + ax * v101;
        const T u11 = bx * v110 + ax * v111;
        const T t0 = by * u00 + ay * u01;
        const T t1 = by * u10 + ay * u11;

        /* Linear-in-src part */
        const T ds_out = bz * (by * (bx * dv000 + ax * dv001) + ay * (bx * dv010 + ax * dv011))
                       + az * (by * (bx * dv100 + ax * dv101) + ay * (bx * dv110 + ax * dv111));

        /* Coordinate slopes (symmetric Clarke subgradient at exact knots) */
        T gx;
        if (at_xi_knot) {
            const T g0 = by * (T)0.5 * (v001 - s[o0 + i0m]) + ay * (T)0.5 * (v011 - s[o0 + i1m]);
            const T g1 = by * (T)0.5 * (v101 - s[o1 + i0m]) + ay * (T)0.5 * (v111 - s[o1 + i1m]);
            gx = bz * g0 + az * g1;
        } else {
            const T g0 = by * (v001 - v000) + ay * (v011 - v010);
            const T g1 = by * (v101 - v100) + ay * (v111 - v110);
            gx = bz * g0 + az * g1;
        }

        T gp = (T)0;
        if (ay_valid) {
            const T gp_R = (bz * (u01 - u00) + az * (u11 - u10)) * inv_dl;
            if (at_phi_knot) {
                const T um0 = bx * s[o0 + im0] + ax * s[o0 + im1];
                const T um1 = bx * s[o1 + im0] + ax * s[o1 + im1];
                const T gp_L = (bz * (u00 - um0) + az * (u10 - um1)) * inv_dl_L;
                gp = (T)0.5 * (gp_L + gp_R);
            } else {
                gp = gp_R;
            }
        }

        T gz;
        if (k_at_lo || k_at_hi) {
            gz = (T)0.5 * (t1 - t0);
        } else if (at_zk_knot) {
            const T tm = by * (bx * s[om + i00] + ax * s[om + i01])
                       + ay * (bx * s[om + i10] + ax * s[om + i11]);
            gz = (T)0.5 * (t1 - tm);
        } else {
            gz = t1 - t0;
        }

        dout[(long long)f * n + gid] = ds_out + gx * dxi + gp * dp + gz * dxk;
    }
}

template <typename T>
__device__ __forceinline__ void sl_linear_adj_body(
    const T* __restrict__ src,
    const T* __restrict__ xis, const T* __restrict__ phi, const T* __restrict__ zk,
    const T* __restrict__ out_bar,
    const T* __restrict__ lat_ext, const int* __restrict__ mlut,
    const int* __restrict__ rowoff, const int* __restrict__ rowshift,
    unsigned long long* __restrict__ src_hi,
    unsigned long long* __restrict__ src_lo,
    const double* __restrict__ scale_hi_per_f,
    T* __restrict__ xis_bar, T* __restrict__ phi_bar, T* __restrict__ zk_bar,
    int F, int nk, int nj, int ni, int nb, T lut_scale)
{
    const long long n = (long long)nk * (long long)nj * (long long)ni;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;

    const T p_raw = phi[gid];
    const T p = min(max(p_raw, -(T)SL_HALF_PI_D), (T)SL_HALF_PI_D);
    const bool p_in = (p_raw > -(T)SL_HALF_PI_D && p_raw < (T)SL_HALF_PI_D);

    const T xk_raw = zk[gid];
    const T xk = min(max(xk_raw, (T)0), (T)(nk - 1));
    const bool k_strict_in = (xk_raw > (T)0 && xk_raw < (T)(nk - 1));
    const bool k_at_lo = (xk_raw == (T)0);
    const bool k_at_hi = (xk_raw == (T)(nk - 1));
    const bool k_active = (k_strict_in || k_at_lo || k_at_hi);

    const T xi = xis[gid];
    const T fi = sl_traits<T>::floor_(xi);
    const T ax = xi - fi;
    const bool at_xi_knot = (ax == (T)0);
    int c0 = ((int)fi) % ni; if (c0 < 0) c0 += ni;
    int c1 = c0 + 1; if (c1 >= ni) c1 -= ni;
    int cm1 = c0 - 1; if (cm1 < 0) cm1 += ni;
    const int half = ni >> 1;
    int d0 = c0 + half; if (d0 >= ni) d0 -= ni;
    int d1 = c1 + half; if (d1 >= ni) d1 -= ni;
    int dm1 = cm1 + half; if (dm1 >= ni) dm1 -= ni;

    const int m0 = sl_bracket<T>(p, lat_ext, mlut, nb, nj, lut_scale);
    const T la = lat_ext[m0];
    const T lb = lat_ext[m0 + 1];
    const double inv_dl = 1.0 / ((double)lb - (double)la);
    const T ay_raw = (p - la) / (lb - la);
    const T ay = min(max(ay_raw, (T)0), (T)1);
    const bool ay_valid = (ay_raw >= (T)0 && ay_raw <= (T)1);
    const bool at_phi_knot = p_in && ay_valid && (p == la) && (m0 > 1);
    const double inv_dl_L = at_phi_knot ? (1.0 / ((double)la - (double)lat_ext[m0 - 1])) : 0.0;

    const int r0 = rowoff[m0], s0 = rowshift[m0];
    const int r1 = rowoff[m0 + 1], s1 = rowshift[m0 + 1];
    const int i00 = r0 + (s0 ? d0 : c0), i01 = r0 + (s0 ? d1 : c1);
    const int i10 = r1 + (s1 ? d0 : c0), i11 = r1 + (s1 ? d1 : c1);
    const int i0m = r0 + (s0 ? dm1 : cm1), i1m = r1 + (s1 ? dm1 : cm1);
    const int rm1 = at_phi_knot ? rowoff[m0 - 1] : 0;
    const int sm1 = at_phi_knot ? rowshift[m0 - 1] : 0;
    const int im0 = rm1 + (sm1 ? d0 : c0), im1 = rm1 + (sm1 ? d1 : c1);

    const int kb = min(max((int)sl_traits<T>::floor_(xk), 0), nk - 2);
    const T az = xk - (T)kb;
    const bool at_zk_knot = k_strict_in && (az == (T)0) && (kb > 0);

    const long long plane = (long long)nj * (long long)ni;
    const long long o0 = (long long)kb * plane;
    const long long o1 = o0 + plane;
    const long long om = at_zk_knot ? (o0 - plane) : o0;
    const double dax_d = (double)ax, day_d = (double)ay, daz_d = (double)az;
    const double dbx_d = 1.0 - dax_d, dby_d = 1.0 - day_d, dbz_d = 1.0 - daz_d;

    double xi_bar = 0.0, phi_b = 0.0, zk_b = 0.0;

    for (int f = 0; f < F; ++f) {
        const double ob = (double)out_bar[(long long)f * n + gid];
        if (ob == 0.0) continue;
        const long long base_f = (long long)f * n;
        const T* s = src + base_f;
        const double shi = scale_hi_per_f[f];

        const double v000 = (double)s[o0 + i00], v001 = (double)s[o0 + i01];
        const double v010 = (double)s[o0 + i10], v011 = (double)s[o0 + i11];
        const double v100 = (double)s[o1 + i00], v101 = (double)s[o1 + i01];
        const double v110 = (double)s[o1 + i10], v111 = (double)s[o1 + i11];

        const double u00 = dbx_d * v000 + dax_d * v001;
        const double u01 = dbx_d * v010 + dax_d * v011;
        const double u10 = dbx_d * v100 + dax_d * v101;
        const double u11 = dbx_d * v110 + dax_d * v111;
        const double t0 = dby_d * u00 + day_d * u01;
        const double t1 = dby_d * u10 + day_d * u11;

        double gx;
        if (at_xi_knot) {
            const double g0 = dby_d * 0.5 * (v001 - (double)s[o0 + i0m]) + day_d * 0.5 * (v011 - (double)s[o0 + i1m]);
            const double g1 = dby_d * 0.5 * (v101 - (double)s[o1 + i0m]) + day_d * 0.5 * (v111 - (double)s[o1 + i1m]);
            gx = dbz_d * g0 + daz_d * g1;
        } else {
            const double g0 = dby_d * (v001 - v000) + day_d * (v011 - v010);
            const double g1 = dby_d * (v101 - v100) + day_d * (v111 - v110);
            gx = dbz_d * g0 + daz_d * g1;
        }
        xi_bar += ob * gx;

        if (p_in && ay_valid) {
            const double gp_R = (dbz_d * (u01 - u00) + daz_d * (u11 - u10)) * inv_dl;
            if (at_phi_knot) {
                const double um0 = dbx_d * (double)s[o0 + im0] + dax_d * (double)s[o0 + im1];
                const double um1 = dbx_d * (double)s[o1 + im0] + dax_d * (double)s[o1 + im1];
                const double gp_L = (dbz_d * (u00 - um0) + daz_d * (u10 - um1)) * inv_dl_L;
                phi_b += ob * 0.5 * (gp_L + gp_R);
            } else {
                phi_b += ob * gp_R;
            }
        }

        if (k_active) {
            double gz;
            if (k_at_lo || k_at_hi) {
                gz = 0.5 * (t1 - t0);
            } else if (at_zk_knot) {
                const double tm = dby_d * (dbx_d * (double)s[om + i00] + dax_d * (double)s[om + i01])
                                + day_d * (dbx_d * (double)s[om + i10] + dax_d * (double)s[om + i11]);
                gz = 0.5 * (t1 - tm);
            } else {
                gz = t1 - t0;
            }
            zk_b += ob * gz;
        }

        const double dt0_b = ob * dbz_d;
        const double dt1_b = ob * daz_d;
        const double du00_b = dt0_b * dby_d;
        const double du01_b = dt0_b * day_d;
        const double du10_b = dt1_b * dby_d;
        const double du11_b = dt1_b * day_d;

        sl_atomic_add_det(src_hi, src_lo, base_f + o0 + i00, du00_b * dbx_d, shi);
        sl_atomic_add_det(src_hi, src_lo, base_f + o0 + i01, du00_b * dax_d, shi);
        sl_atomic_add_det(src_hi, src_lo, base_f + o0 + i10, du01_b * dbx_d, shi);
        sl_atomic_add_det(src_hi, src_lo, base_f + o0 + i11, du01_b * dax_d, shi);
        sl_atomic_add_det(src_hi, src_lo, base_f + o1 + i00, du10_b * dbx_d, shi);
        sl_atomic_add_det(src_hi, src_lo, base_f + o1 + i01, du10_b * dax_d, shi);
        sl_atomic_add_det(src_hi, src_lo, base_f + o1 + i10, du11_b * dbx_d, shi);
        sl_atomic_add_det(src_hi, src_lo, base_f + o1 + i11, du11_b * dax_d, shi);
    }

    xis_bar[gid] = (T)xi_bar;
    phi_bar[gid] = (T)phi_b;
    zk_bar[gid]  = (T)zk_b;
}

extern "C" __global__ void sl_linear_tlm_f32(
    const float* src, const float* xis, const float* phi, const float* zk,
    const float* dsrc, const float* dxis, const float* dphi, const float* dzk,
    const float* lat_ext, const int* mlut, const int* rowoff, const int* rowshift,
    float* dout, int F, int nk, int nj, int ni, int nb, float lut_scale)
{ sl_linear_tlm_body<float>(src, xis, phi, zk, dsrc, dxis, dphi, dzk,
    lat_ext, mlut, rowoff, rowshift, dout, F, nk, nj, ni, nb, lut_scale); }

extern "C" __global__ void sl_linear_tlm_f64(
    const double* src, const double* xis, const double* phi, const double* zk,
    const double* dsrc, const double* dxis, const double* dphi, const double* dzk,
    const double* lat_ext, const int* mlut, const int* rowoff, const int* rowshift,
    double* dout, int F, int nk, int nj, int ni, int nb, double lut_scale)
{ sl_linear_tlm_body<double>(src, xis, phi, zk, dsrc, dxis, dphi, dzk,
    lat_ext, mlut, rowoff, rowshift, dout, F, nk, nj, ni, nb, lut_scale); }

extern "C" __global__ void sl_linear_adj_f32(
    const float* src, const float* xis, const float* phi, const float* zk,
    const float* out_bar,
    const float* lat_ext, const int* mlut, const int* rowoff, const int* rowshift,
    unsigned long long* src_hi, unsigned long long* src_lo,
    const double* scale_hi_per_f,
    float* xis_bar, float* phi_bar, float* zk_bar,
    int F, int nk, int nj, int ni, int nb, float lut_scale)
{ sl_linear_adj_body<float>(src, xis, phi, zk, out_bar, lat_ext, mlut, rowoff, rowshift,
    src_hi, src_lo, scale_hi_per_f, xis_bar, phi_bar, zk_bar, F, nk, nj, ni, nb, lut_scale); }

extern "C" __global__ void sl_linear_adj_f64(
    const double* src, const double* xis, const double* phi, const double* zk,
    const double* out_bar,
    const double* lat_ext, const int* mlut, const int* rowoff, const int* rowshift,
    unsigned long long* src_hi, unsigned long long* src_lo,
    const double* scale_hi_per_f,
    double* xis_bar, double* phi_bar, double* zk_bar,
    int F, int nk, int nj, int ni, int nb, double lut_scale)
{ sl_linear_adj_body<double>(src, xis, phi, zk, out_bar, lat_ext, mlut, rowoff, rowshift,
    src_hi, src_lo, scale_hi_per_f, xis_bar, phi_bar, zk_bar, F, nk, nj, ni, nb, lut_scale); }

/* =========================================================================
 * 2. sl_gather (NH=4 or 6, QM=0 or 1, DEFICIT=0 or 1) TLM & Adjoint
 * ========================================================================= */
template <typename T, int QM, int DEFICIT, int NH>
__device__ __forceinline__ void sl_gather_tlm_body(
    const T* __restrict__ src,
    const T* __restrict__ xis, const T* __restrict__ phi, const T* __restrict__ zk,
    const T* __restrict__ dsrc,
    const T* __restrict__ dxis, const T* __restrict__ dphi, const T* __restrict__ dzk,
    const T* __restrict__ lat_ext, const T* __restrict__ mrden,
    const int* __restrict__ mlut, const int* __restrict__ rowoff,
    const int* __restrict__ rowshift,
    T* __restrict__ dout, T* __restrict__ ddev,
    int F, int nk, int nj, int ni, int nb, T lut_scale)
{
    const long long n = (long long)nk * (long long)nj * (long long)ni;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;

    const T p_raw = phi[gid];
    const T p = min(max(p_raw, -(T)SL_HALF_PI_D), (T)SL_HALF_PI_D);
    const T dp = (p_raw > -(T)SL_HALF_PI_D && p_raw < (T)SL_HALF_PI_D) ? dphi[gid] : (T)0;

    const T xk_raw = zk[gid];
    const T xk = min(max(xk_raw, (T)-0.5), (T)nk - (T)0.5);
    const T dxk = (xk_raw > (T)-0.5 && xk_raw < (T)nk - (T)0.5) ? dzk[gid] : (T)0;
    const bool outside = (xk < (T)0) || (xk > (T)(nk - 1));
    const int c_edge = (xk < (T)0) ? 0 : 3;
    const int c_next = (xk < (T)0) ? 1 : 2;

    const T xi = xis[gid];
    const T dxi = dxis[gid];

    const T fi = sl_traits<T>::floor_(xi);
    const int i0 = (int)fi - (NH / 2 - 1);
    T wx[NH], dwx[NH];
    if (NH == 6) sl_quintic_equispaced_d<T>(xi - (T)i0, wx, dwx);
    else         sl_cubic_equispaced_d<T>(xi - (T)i0, wx, dwx);
#pragma unroll
    for (int q = 0; q < NH; ++q) dwx[q] *= dxi;

    int a[NH], b[NH];
    a[0] = i0 % ni; if (a[0] < 0) a[0] += ni;
#pragma unroll
    for (int q = 1; q < NH; ++q) { a[q] = a[q - 1] + 1; if (a[q] >= ni) a[q] -= ni; }
    const int half = ni >> 1;
#pragma unroll
    for (int q = 0; q < NH; ++q) { b[q] = a[q] + half; if (b[q] >= ni) b[q] -= ni; }

    int sst;
    T wy[NH], dwy[NH];
    if (NH == 6) {
        const int m0 = sl_bracket6<T>(p, lat_ext, mlut, nb, nj, lut_scale);
        sst = m0 - 2;
        sl_meridional_weights_d<T, 6>(p, sst, lat_ext, mrden, wy, dwy);
    } else {
        const int m0 = sl_bracket<T>(p, lat_ext, mlut, nb, nj, lut_scale);
        sst = m0 - 1;
        sl_meridional_weights_d<T, 4>(p, sst, lat_ext, mrden, wy, dwy);
    }
#pragma unroll
    for (int m = 0; m < NH; ++m) dwy[m] *= dp;

    const int kb = min(max((int)sl_traits<T>::floor_(xk), 0), nk - 2);
    int k0 = kb - 1;
    k0 = min(max(k0, 0), nk - 4);
    const int kbox = kb - k0;
    T wz[4], dwz[4];
    sl_cubic_equispaced_d<T>(xk - (T)k0, wz, dwz);
#pragma unroll
    for (int c = 0; c < 4; ++c) dwz[c] *= dxk;

    int adr[NH * NH];
#pragma unroll
    for (int m = 0; m < NH; ++m) {
        const int ro = rowoff[sst + m];
        const int sh = rowshift[sst + m];
#pragma unroll
        for (int q = 0; q < NH; ++q) adr[NH * m + q] = ro + (sh ? b[q] : a[q]);
    }
    const int mid = NH / 2 - 1;

    const long long plane = (long long)nj * (long long)ni;
    const long long nsrc = (long long)nk * plane;
    const int cx = (xi - fi >= (T)0.5) ? mid + 1 : mid;
    const int cy = (p - lat_ext[sst + mid] >= lat_ext[sst + mid + 1] - p) ? mid + 1 : mid;
    const int kn = min(max((int)sl_traits<T>::floor_(xk + (T)0.5), 0), nk - 1);
    const long long centre = (long long)kn * plane + adr[NH * cy + cx];

    for (int f = 0; f < F; ++f) {
        const T* s = src + (long long)f * nsrc;
        const T* ds = dsrc + (long long)f * nsrc;
        const T base = s[centre];
        const T dbase = ds[centre];

        T acc = (T)0, dacc = (T)0;
        T lo = sl_traits<T>::big(), hi = -sl_traits<T>::big();
        T box_v[8], box_dv[8];
        int bidx = 0;
        T f_edge = (T)0, df_edge = (T)0;
        T f_next = (T)0, df_next = (T)0;

        for (int c = 0; c < 4; ++c) {
            const long long koff = (long long)(k0 + c) * plane;
            const T* sp = s + koff;
            const T* dsp = ds + koff;
            T rowsum = (T)0, drowsum = (T)0;
            for (int m = 0; m < NH; ++m) {
                T colsum = (T)0, dcolsum = (T)0;
#pragma unroll
                for (int q = 0; q < NH; ++q) {
                    const int ad = adr[NH * m + q];
                    const T raw_v = sp[ad];
                    const T raw_dv = dsp[ad];
                    if (QM && (c == kbox || c == kbox + 1)
                            && (m == mid || m == mid + 1)
                            && (q == mid || q == mid + 1)) {
                        lo = min(lo, raw_v);
                        hi = max(hi, raw_v);
                        box_v[bidx] = raw_v;
                        box_dv[bidx] = raw_dv;
                        ++bidx;
                    }
                    const T v = raw_v - base;
                    const T dv = raw_dv - dbase;
                    colsum += wx[q] * v;
                    dcolsum += dwx[q] * v + wx[q] * dv;
                }
                rowsum += wy[m] * colsum;
                drowsum += dwy[m] * colsum + wy[m] * dcolsum;
            }
            acc += wz[c] * rowsum;
            dacc += dwz[c] * rowsum + wz[c] * drowsum;
            if (c == c_edge) { f_edge = rowsum; df_edge = drowsum; }
            if (c == c_next) { f_next = rowsum; df_next = drowsum; }
        }

        if (!QM && outside) {
            const T f_face = f_edge + (T)0.5 * (f_edge - f_next);
            const T df_face = df_edge + (T)0.5 * (df_edge - df_next);
            const T blo = min(f_edge, f_face);
            const T bhi = max(f_edge, f_face);
            const T dblo = (f_edge <= f_face) ? df_edge : df_face;
            const T dbhi = (f_edge >= f_face) ? df_edge : df_face;
            if (acc < blo) {
                acc = blo; dacc = dblo;
            } else if (acc > bhi) {
                acc = bhi; dacc = dbhi;
            }
        }

        acc += base;
        dacc += dbase;

        T dkept = dacc;
        if (QM) {
            if (acc < lo) {
                T sum_d = (T)0; int cnt = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (box_v[j] == lo) { sum_d += box_dv[j]; ++cnt; }
                }
                dkept = (cnt > 0) ? (sum_d / (T)cnt) : (T)0;
            } else if (acc > hi) {
                T sum_d = (T)0; int cnt = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (box_v[j] == hi) { sum_d += box_dv[j]; ++cnt; }
                }
                dkept = (cnt > 0) ? (sum_d / (T)cnt) : (T)0;
            }
        }
        dout[(long long)f * n + gid] = dkept;
        if (DEFICIT) ddev[(long long)f * n + gid] = dacc - dkept;
    }
}

template <typename T, int QM, int DEFICIT, int NH>
__device__ __forceinline__ void sl_gather_adj_body(
    const T* __restrict__ src,
    const T* __restrict__ xis, const T* __restrict__ phi, const T* __restrict__ zk,
    const T* __restrict__ out_bar, const T* __restrict__ dev_bar,
    const T* __restrict__ lat_ext, const T* __restrict__ mrden,
    const int* __restrict__ mlut, const int* __restrict__ rowoff,
    const int* __restrict__ rowshift,
    unsigned long long* __restrict__ src_hi,
    unsigned long long* __restrict__ src_lo,
    const double* __restrict__ scale_hi_per_f,
    T* __restrict__ xis_bar, T* __restrict__ phi_bar, T* __restrict__ zk_bar,
    int F, int nk, int nj, int ni, int nb, T lut_scale)
{
    const long long n = (long long)nk * (long long)nj * (long long)ni;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;

    const T p_raw = phi[gid];
    const T p = min(max(p_raw, -(T)SL_HALF_PI_D), (T)SL_HALF_PI_D);
    const T dp_dphi = (p_raw > -(T)SL_HALF_PI_D && p_raw < (T)SL_HALF_PI_D) ? (T)1 : (T)0;

    const T xk_raw = zk[gid];
    const T xk = min(max(xk_raw, (T)-0.5), (T)nk - (T)0.5);
    const T dxk_dzk = (xk_raw > (T)-0.5 && xk_raw < (T)nk - (T)0.5) ? (T)1 : (T)0;
    const bool outside = (xk < (T)0) || (xk > (T)(nk - 1));
    const int c_edge = (xk < (T)0) ? 0 : 3;
    const int c_next = (xk < (T)0) ? 1 : 2;

    const T xi = xis[gid];
    const T fi = sl_traits<T>::floor_(xi);
    const int i0 = (int)fi - (NH / 2 - 1);
    T wx[NH], dwx[NH];
    if (NH == 6) sl_quintic_equispaced_d<T>(xi - (T)i0, wx, dwx);
    else         sl_cubic_equispaced_d<T>(xi - (T)i0, wx, dwx);

    int a[NH], b[NH];
    a[0] = i0 % ni; if (a[0] < 0) a[0] += ni;
#pragma unroll
    for (int q = 1; q < NH; ++q) { a[q] = a[q - 1] + 1; if (a[q] >= ni) a[q] -= ni; }
    const int half = ni >> 1;
#pragma unroll
    for (int q = 0; q < NH; ++q) { b[q] = a[q] + half; if (b[q] >= ni) b[q] -= ni; }

    int sst;
    T wy[NH], dwy[NH];
    if (NH == 6) {
        const int m0 = sl_bracket6<T>(p, lat_ext, mlut, nb, nj, lut_scale);
        sst = m0 - 2;
        sl_meridional_weights_d<T, 6>(p, sst, lat_ext, mrden, wy, dwy);
    } else {
        const int m0 = sl_bracket<T>(p, lat_ext, mlut, nb, nj, lut_scale);
        sst = m0 - 1;
        sl_meridional_weights_d<T, 4>(p, sst, lat_ext, mrden, wy, dwy);
    }

    const int kb = min(max((int)sl_traits<T>::floor_(xk), 0), nk - 2);
    int k0 = kb - 1;
    k0 = min(max(k0, 0), nk - 4);
    const int kbox = kb - k0;
    T wz[4], dwz[4];
    sl_cubic_equispaced_d<T>(xk - (T)k0, wz, dwz);

    int adr[NH * NH];
#pragma unroll
    for (int m = 0; m < NH; ++m) {
        const int ro = rowoff[sst + m];
        const int sh = rowshift[sst + m];
#pragma unroll
        for (int q = 0; q < NH; ++q) adr[NH * m + q] = ro + (sh ? b[q] : a[q]);
    }
    const int mid = NH / 2 - 1;

    const long long plane = (long long)nj * (long long)ni;
    const long long nsrc = (long long)nk * plane;
    const int cx = (xi - fi >= (T)0.5) ? mid + 1 : mid;
    const int cy = (p - lat_ext[sst + mid] >= lat_ext[sst + mid + 1] - p) ? mid + 1 : mid;
    const int kn = min(max((int)sl_traits<T>::floor_(xk + (T)0.5), 0), nk - 1);
    const long long centre = (long long)kn * plane + adr[NH * cy + cx];

    double wx_bar[NH];
    double wy_bar[NH];
    double wz_bar[4] = {0.0, 0.0, 0.0, 0.0};
#pragma unroll
    for (int q = 0; q < NH; ++q) { wx_bar[q] = 0.0; wy_bar[q] = 0.0; }

    for (int f = 0; f < F; ++f) {
        const double ob = (double)out_bar[(long long)f * n + gid];
        const double db = DEFICIT ? (double)dev_bar[(long long)f * n + gid] : 0.0;
        if (ob == 0.0 && db == 0.0) continue;

        const long long base_f = (long long)f * nsrc;
        const T* s = src + base_f;
        const double shi = scale_hi_per_f[f];
        const T base = s[centre];

        /* Pass 1: exact forward replay to evaluate clamps & box extrema */
        T acc_diff = (T)0;
        T lo = sl_traits<T>::big(), hi = -sl_traits<T>::big();
        T rowsum_arr[4];
        T f_edge = (T)0, f_next = (T)0;

        for (int c = 0; c < 4; ++c) {
            const T* sp = s + (long long)(k0 + c) * plane;
            T rowsum = (T)0;
            for (int m = 0; m < NH; ++m) {
                T colsum = (T)0;
#pragma unroll
                for (int q = 0; q < NH; ++q) {
                    const T raw_v = sp[adr[NH * m + q]];
                    if (QM && (c == kbox || c == kbox + 1)
                            && (m == mid || m == mid + 1)
                            && (q == mid || q == mid + 1)) {
                        lo = min(lo, raw_v);
                        hi = max(hi, raw_v);
                    }
                    colsum += wx[q] * (raw_v - base);
                }
                rowsum += wy[m] * colsum;
            }
            rowsum_arr[c] = rowsum;
            acc_diff += wz[c] * rowsum;
            if (c == c_edge) f_edge = rowsum;
            if (c == c_next) f_next = rowsum;
        }

        T acc_clipped = acc_diff;
        T blo = (T)0, bhi = (T)0, f_face = (T)0;
        if (!QM && outside) {
            f_face = f_edge + (T)0.5 * (f_edge - f_next);
            blo = min(f_edge, f_face);
            bhi = max(f_edge, f_face);
            acc_clipped = min(max(acc_diff, blo), bhi);
        }
        const T acc = acc_clipped + base;

        /* Reverse of DEFICIT and QM clip */
        const double kept_bar_tot = ob - db;
        double acc_bar = db;
        double lo_bar = 0.0, hi_bar = 0.0;
        if (QM) {
            if (acc < lo) {
                lo_bar = kept_bar_tot;
            } else if (acc > hi) {
                hi_bar = kept_bar_tot;
            } else {
                acc_bar += kept_bar_tot;
            }
        } else {
            acc_bar += kept_bar_tot;
        }

        /* Reverse of QM lo/hi box corners (symmetric tie splitting) */
        if (QM && (lo_bar != 0.0 || hi_bar != 0.0)) {
            int n_lo = 0, n_hi = 0;
            long long box_idx[8];
            T box_v[8];
            int bidx = 0;
            for (int dc = 0; dc < 2; ++dc) {
                const long long koff = (long long)(k0 + kbox + dc) * plane;
                for (int dm = 0; dm < 2; ++dm) {
                    const int m = mid + dm;
                    for (int dq = 0; dq < 2; ++dq) {
                        const int q = mid + dq;
                        const long long idx = koff + adr[NH * m + q];
                        const T raw_v = s[idx];
                        box_idx[bidx] = idx;
                        box_v[bidx] = raw_v;
                        if (raw_v == lo) ++n_lo;
                        if (raw_v == hi) ++n_hi;
                        ++bidx;
                    }
                }
            }
            if (lo_bar != 0.0 && n_lo > 0) {
                const double share = lo_bar / (double)n_lo;
                for (int j = 0; j < 8; ++j) {
                    if (box_v[j] == lo) sl_atomic_add_det(src_hi, src_lo, base_f + box_idx[j], share, shi);
                }
            }
            if (hi_bar != 0.0 && n_hi > 0) {
                const double share = hi_bar / (double)n_hi;
                for (int j = 0; j < 8; ++j) {
                    if (box_v[j] == hi) sl_atomic_add_det(src_hi, src_lo, base_f + box_idx[j], share, shi);
                }
            }
        }

        if (acc_bar == 0.0) continue;

        /* Reverse of acc = acc_clipped + base and optional outside boundary clip */
        double base_bar = acc_bar;
        double acc_diff_bar = acc_bar;
        double f_edge_bar = 0.0, f_next_bar = 0.0;
        if (!QM && outside) {
            if (acc_diff < blo) {
                acc_diff_bar = 0.0;
                if (f_edge <= f_face) {
                    f_edge_bar += acc_bar;
                } else {
                    f_edge_bar += 1.5 * acc_bar;
                    f_next_bar -= 0.5 * acc_bar;
                }
            } else if (acc_diff > bhi) {
                acc_diff_bar = 0.0;
                if (f_edge >= f_face) {
                    f_edge_bar += acc_bar;
                } else {
                    f_edge_bar += 1.5 * acc_bar;
                    f_next_bar -= 0.5 * acc_bar;
                }
            }
        }

        /* Pass 2: scatter into src_bar and accumulate weight adjoints */
        for (int c = 0; c < 4; ++c) {
            wz_bar[c] += acc_diff_bar * (double)rowsum_arr[c];
            double rbar = acc_diff_bar * (double)wz[c];
            if (!QM && outside) {
                if (c == c_edge) rbar += f_edge_bar;
                if (c == c_next) rbar += f_next_bar;
            }
            if (rbar == 0.0) continue;
            const long long koff = (long long)(k0 + c) * plane;
            const T* sp = s + koff;
            for (int m = 0; m < NH; ++m) {
                T colsum = (T)0;
                T vdiff[NH];
#pragma unroll
                for (int q = 0; q < NH; ++q) {
                    vdiff[q] = sp[adr[NH * m + q]] - base;
                    colsum += wx[q] * vdiff[q];
                }
                wy_bar[m] += rbar * (double)colsum;
                const double cbar = rbar * (double)wy[m];
#pragma unroll
                for (int q = 0; q < NH; ++q) {
                    wx_bar[q] += cbar * (double)vdiff[q];
                    const double vbar = cbar * (double)wx[q];
                    base_bar -= vbar;
                    sl_atomic_add_det(src_hi, src_lo, base_f + koff + adr[NH * m + q], vbar, shi);
                }
            }
        }
        sl_atomic_add_det(src_hi, src_lo, base_f + centre, base_bar, shi);
    }

    double xi_b = 0.0, p_b = 0.0, xk_b = 0.0;
#pragma unroll
    for (int q = 0; q < NH; ++q) xi_b += wx_bar[q] * (double)dwx[q];
#pragma unroll
    for (int m = 0; m < NH; ++m) p_b  += wy_bar[m] * (double)dwy[m];
#pragma unroll
    for (int c = 0; c < 4; ++c)  xk_b += wz_bar[c] * (double)dwz[c];

    xis_bar[gid] = (T)xi_b;
    phi_bar[gid] = (T)(p_b * (double)dp_dphi);
    zk_bar[gid]  = (T)(xk_b * (double)dxk_dzk);
}

#define SL_GATHER_TLM_ENTRY(NAME, T, QM, DEF, NH)                                \
extern "C" __global__ void NAME(                                                 \
    const T* src, const T* xis, const T* phi, const T* zk,                       \
    const T* dsrc, const T* dxis, const T* dphi, const T* dzk,                   \
    const T* lat_ext, const T* mrden, const int* mlut,                           \
    const int* rowoff, const int* rowshift, T* dout, T* ddev,                    \
    int F, int nk, int nj, int ni, int nb, T lut_scale)                          \
{ sl_gather_tlm_body<T, QM, DEF, NH>(src, xis, phi, zk, dsrc, dxis, dphi, dzk,   \
    lat_ext, mrden, mlut, rowoff, rowshift, dout, ddev,                          \
    F, nk, nj, ni, nb, lut_scale); }

#define SL_GATHER_ADJ_ENTRY(NAME, T, QM, DEF, NH)                                \
extern "C" __global__ void NAME(                                                 \
    const T* src, const T* xis, const T* phi, const T* zk,                       \
    const T* out_bar, const T* dev_bar,                                          \
    const T* lat_ext, const T* mrden, const int* mlut,                           \
    const int* rowoff, const int* rowshift,                                      \
    unsigned long long* src_hi, unsigned long long* src_lo,                      \
    const double* scale_hi_per_f,                                                \
    T* xis_bar, T* phi_bar, T* zk_bar,                                           \
    int F, int nk, int nj, int ni, int nb, T lut_scale)                          \
{ sl_gather_adj_body<T, QM, DEF, NH>(src, xis, phi, zk, out_bar, dev_bar,        \
    lat_ext, mrden, mlut, rowoff, rowshift, src_hi, src_lo, scale_hi_per_f,      \
    xis_bar, phi_bar, zk_bar, F, nk, nj, ni, nb, lut_scale); }

SL_GATHER_TLM_ENTRY(sl_gather_tlm_f32,     float,  0, 0, 4)
SL_GATHER_TLM_ENTRY(sl_gather_tlm_f64,     double, 0, 0, 4)
SL_GATHER_TLM_ENTRY(sl_gather_qm_tlm_f32,  float,  1, 0, 4)
SL_GATHER_TLM_ENTRY(sl_gather_qm_tlm_f64,  double, 1, 0, 4)
SL_GATHER_TLM_ENTRY(sl_gather_qmd_tlm_f32, float,  1, 1, 4)
SL_GATHER_TLM_ENTRY(sl_gather_qmd_tlm_f64, double, 1, 1, 4)
SL_GATHER_TLM_ENTRY(sl_gather5_tlm_f32,    float,  0, 0, 6)
SL_GATHER_TLM_ENTRY(sl_gather5_tlm_f64,    double, 0, 0, 6)
SL_GATHER_TLM_ENTRY(sl_gather5_qm_tlm_f32, float,  1, 0, 6)
SL_GATHER_TLM_ENTRY(sl_gather5_qm_tlm_f64, double, 1, 0, 6)

SL_GATHER_ADJ_ENTRY(sl_gather_adj_f32,     float,  0, 0, 4)
SL_GATHER_ADJ_ENTRY(sl_gather_adj_f64,     double, 0, 0, 4)
SL_GATHER_ADJ_ENTRY(sl_gather_qm_adj_f32,  float,  1, 0, 4)
SL_GATHER_ADJ_ENTRY(sl_gather_qm_adj_f64,  double, 1, 0, 4)
SL_GATHER_ADJ_ENTRY(sl_gather_qmd_adj_f32, float,  1, 1, 4)
SL_GATHER_ADJ_ENTRY(sl_gather_qmd_adj_f64, double, 1, 1, 4)
SL_GATHER_ADJ_ENTRY(sl_gather5_adj_f32,    float,  0, 0, 6)
SL_GATHER_ADJ_ENTRY(sl_gather5_adj_f64,    double, 0, 0, 6)
SL_GATHER_ADJ_ENTRY(sl_gather5_qm_adj_f32, float,  1, 0, 6)
SL_GATHER_ADJ_ENTRY(sl_gather5_qm_adj_f64, double, 1, 0, 6)

/* =========================================================================
 * 3. sl_departure TLM & Adjoint (exact unrolled through `iters` iterations)
 * ========================================================================= */
template <typename T>
__device__ __forceinline__ void sl_trilinear4_fwd_val(
    const T* __restrict__ f0, const T* __restrict__ f1,
    const T* __restrict__ f2, const T* __restrict__ f3,
    T lamd, T phid, T xkd,
    const T* __restrict__ lat_ext, const int* __restrict__ mlut,
    const int* __restrict__ rowoff, const int* __restrict__ rowshift,
    int nb, int nk, int nj, int ni, T inv_dlam, T lut_scale,
    T* out)
{
    const T p = min(max(phid, -(T)SL_HALF_PI_D), (T)SL_HALF_PI_D);
    const T xk = min(max(xkd, (T)0), (T)(nk - 1));
    const T xi = lamd * inv_dlam;
    const T fi = sl_traits<T>::floor_(xi);
    const T ax = xi - fi;
    int c0 = ((int)fi) % ni; if (c0 < 0) c0 += ni;
    int c1 = c0 + 1; if (c1 >= ni) c1 -= ni;
    const int half = ni >> 1;
    int d0 = c0 + half; if (d0 >= ni) d0 -= ni;
    int d1 = c1 + half; if (d1 >= ni) d1 -= ni;

    const int m0 = sl_bracket<T>(p, lat_ext, mlut, nb, nj, lut_scale);
    const T la = lat_ext[m0];
    const T lb = lat_ext[m0 + 1];
    const T ay = (p - la) / (lb - la);
    const int r0 = rowoff[m0], r1 = rowoff[m0 + 1];
    const int s0 = rowshift[m0], s1 = rowshift[m0 + 1];
    const int i00 = r0 + (s0 ? d0 : c0), i01 = r0 + (s0 ? d1 : c1);
    const int i10 = r1 + (s1 ? d0 : c0), i11 = r1 + (s1 ? d1 : c1);

    int k0 = (int)sl_traits<T>::floor_(xk);
    k0 = min(max(k0, 0), nk - 2);
    const T az = xk - (T)k0;

    const long long plane = (long long)nj * (long long)ni;
    const long long o0 = (long long)k0 * plane;
    const long long o1 = o0 + plane;
    const T bx = (T)1 - ax, by = (T)1 - ay, bz = (T)1 - az;

    const T* fs[4] = {f0, f1, f2, f3};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const T* s = fs[q];
        const T t0 = by * (bx * s[o0 + i00] + ax * s[o0 + i01])
                   + ay * (bx * s[o0 + i10] + ax * s[o0 + i11]);
        const T t1 = by * (bx * s[o1 + i00] + ax * s[o1 + i01])
                   + ay * (bx * s[o1 + i10] + ax * s[o1 + i11]);
        out[q] = bz * t0 + az * t1;
    }
}

template <typename T>
__device__ __forceinline__ void sl_trilinear4_tlm_step(
    const T* __restrict__ f0, const T* __restrict__ f1,
    const T* __restrict__ f2, const T* __restrict__ f3,
    const T* __restrict__ df0, const T* __restrict__ df1,
    const T* __restrict__ df2, const T* __restrict__ df3,
    T lamd, T phid, T xkd,
    T dlamd, T dphid, T dxkd,
    const T* __restrict__ lat_ext, const int* __restrict__ mlut,
    const int* __restrict__ rowoff, const int* __restrict__ rowshift,
    int nb, int nk, int nj, int ni, T inv_dlam, T lut_scale,
    T* out, T* dout)
{
    const T p = min(max(phid, -(T)SL_HALF_PI_D), (T)SL_HALF_PI_D);
    const T dp = (phid > -(T)SL_HALF_PI_D && phid < (T)SL_HALF_PI_D) ? dphid : (T)0;
    const T xk = min(max(xkd, (T)0), (T)(nk - 1));
    const T dxk = (xkd > (T)0 && xkd < (T)(nk - 1)) ? dxkd : (T)0;
    const T xi = lamd * inv_dlam;
    const T dxi = dlamd * inv_dlam;

    const T fi = sl_traits<T>::floor_(xi);
    const T ax = xi - fi;
    const T dax = dxi;
    int c0 = ((int)fi) % ni; if (c0 < 0) c0 += ni;
    int c1 = c0 + 1; if (c1 >= ni) c1 -= ni;
    const int half = ni >> 1;
    int d0 = c0 + half; if (d0 >= ni) d0 -= ni;
    int d1 = c1 + half; if (d1 >= ni) d1 -= ni;

    const int m0 = sl_bracket<T>(p, lat_ext, mlut, nb, nj, lut_scale);
    const T la = lat_ext[m0];
    const T lb = lat_ext[m0 + 1];
    const T inv_dl = (T)1 / (lb - la);
    const T ay = (p - la) * inv_dl;
    const T day = dp * inv_dl;

    const int r0 = rowoff[m0], r1 = rowoff[m0 + 1];
    const int s0 = rowshift[m0], s1 = rowshift[m0 + 1];
    const int i00 = r0 + (s0 ? d0 : c0), i01 = r0 + (s0 ? d1 : c1);
    const int i10 = r1 + (s1 ? d0 : c0), i11 = r1 + (s1 ? d1 : c1);

    int k0 = (int)sl_traits<T>::floor_(xk);
    k0 = min(max(k0, 0), nk - 2);
    const T az = xk - (T)k0;
    const T daz = dxk;

    const long long plane = (long long)nj * (long long)ni;
    const long long o0 = (long long)k0 * plane;
    const long long o1 = o0 + plane;
    const T bx = (T)1 - ax, by = (T)1 - ay, bz = (T)1 - az;

    const T* fs[4]  = {f0, f1, f2, f3};
    const T* dfs[4] = {df0, df1, df2, df3};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const T* s = fs[q];
        const T* ds = dfs[q];
        const T v000 = s[o0 + i00], v001 = s[o0 + i01];
        const T v010 = s[o0 + i10], v011 = s[o0 + i11];
        const T v100 = s[o1 + i00], v101 = s[o1 + i01];
        const T v110 = s[o1 + i10], v111 = s[o1 + i11];

        const T dv000 = ds[o0 + i00], dv001 = ds[o0 + i01];
        const T dv010 = ds[o0 + i10], dv011 = ds[o0 + i11];
        const T dv100 = ds[o1 + i00], dv101 = ds[o1 + i01];
        const T dv110 = ds[o1 + i10], dv111 = ds[o1 + i11];

        const T u00 = bx * v000 + ax * v001;
        const T u01 = bx * v010 + ax * v011;
        const T u10 = bx * v100 + ax * v101;
        const T u11 = bx * v110 + ax * v111;
        const T t0 = by * u00 + ay * u01;
        const T t1 = by * u10 + ay * u11;
        out[q] = bz * t0 + az * t1;

        const T du00 = bx * dv000 + ax * dv001 + dax * (v001 - v000);
        const T du01 = bx * dv010 + ax * dv011 + dax * (v011 - v010);
        const T du10 = bx * dv100 + ax * dv101 + dax * (v101 - v100);
        const T du11 = bx * dv110 + ax * dv111 + dax * (v111 - v110);
        const T dt0 = by * du00 + ay * du01 + day * (u01 - u00);
        const T dt1 = by * du10 + ay * du11 + day * (u11 - u10);
        dout[q] = bz * dt0 + az * dt1 + daz * (t1 - t0);
    }
}

template <typename T>
__device__ __forceinline__ void sl_trilinear4_adj_step(
    const T* __restrict__ f0, const T* __restrict__ f1,
    const T* __restrict__ f2, const T* __restrict__ f3,
    T lamd, T phid, T xkd,
    const double* w_bar,
    const T* __restrict__ lat_ext, const int* __restrict__ mlut,
    const int* __restrict__ rowoff, const int* __restrict__ rowshift,
    int nb, int nk, int nj, int ni, T inv_dlam, T lut_scale,
    unsigned long long* __restrict__ acc_hi,
    unsigned long long* __restrict__ acc_lo,
    const double* __restrict__ scale_hi_4,
    double& lamd_bar, double& phid_bar, double& xkd_bar)
{
    const T p = min(max(phid, -(T)SL_HALF_PI_D), (T)SL_HALF_PI_D);
    const double dp_dphid = (phid > -(T)SL_HALF_PI_D && phid < (T)SL_HALF_PI_D) ? 1.0 : 0.0;
    const T xk = min(max(xkd, (T)0), (T)(nk - 1));
    const double dxk_dxkd = (xkd > (T)0 && xkd < (T)(nk - 1)) ? 1.0 : 0.0;
    const T xi = lamd * inv_dlam;
    const T fi = sl_traits<T>::floor_(xi);
    const T ax = xi - fi;
    int c0 = ((int)fi) % ni; if (c0 < 0) c0 += ni;
    int c1 = c0 + 1; if (c1 >= ni) c1 -= ni;
    const int half = ni >> 1;
    int d0 = c0 + half; if (d0 >= ni) d0 -= ni;
    int d1 = c1 + half; if (d1 >= ni) d1 -= ni;

    const int m0 = sl_bracket<T>(p, lat_ext, mlut, nb, nj, lut_scale);
    const T la = lat_ext[m0];
    const T lb = lat_ext[m0 + 1];
    const double inv_dl = 1.0 / ((double)lb - (double)la);
    const T ay = (p - la) / (lb - la);

    const int r0 = rowoff[m0], r1 = rowoff[m0 + 1];
    const int s0 = rowshift[m0], s1 = rowshift[m0 + 1];
    const int i00 = r0 + (s0 ? d0 : c0), i01 = r0 + (s0 ? d1 : c1);
    const int i10 = r1 + (s1 ? d0 : c0), i11 = r1 + (s1 ? d1 : c1);

    int k0 = (int)sl_traits<T>::floor_(xk);
    k0 = min(max(k0, 0), nk - 2);
    const T az = xk - (T)k0;

    const long long plane = (long long)nj * (long long)ni;
    const long long n = (long long)nk * plane;
    const long long o0 = (long long)k0 * plane;
    const long long o1 = o0 + plane;
    const double dax_d = (double)ax, day_d = (double)ay, daz_d = (double)az;
    const double dbx_d = 1.0 - dax_d, dby_d = 1.0 - day_d, dbz_d = 1.0 - daz_d;

    const T* fs[4] = {f0, f1, f2, f3};
    double ax_bar = 0.0, ay_bar = 0.0, az_bar = 0.0;

#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const double wb = w_bar[q];
        if (wb == 0.0) continue;
        const T* s = fs[q];
        const long long base_q = (long long)q * n;
        const double shi = scale_hi_4[q];

        const double v000 = (double)s[o0 + i00], v001 = (double)s[o0 + i01];
        const double v010 = (double)s[o0 + i10], v011 = (double)s[o0 + i11];
        const double v100 = (double)s[o1 + i00], v101 = (double)s[o1 + i01];
        const double v110 = (double)s[o1 + i10], v111 = (double)s[o1 + i11];

        const double u00 = dbx_d * v000 + dax_d * v001;
        const double u01 = dbx_d * v010 + dax_d * v011;
        const double u10 = dbx_d * v100 + dax_d * v101;
        const double u11 = dbx_d * v110 + dax_d * v111;
        const double t0 = dby_d * u00 + day_d * u01;
        const double t1 = dby_d * u10 + day_d * u11;

        const double dt0_b = wb * dbz_d;
        const double dt1_b = wb * daz_d;
        az_bar += wb * (t1 - t0);

        const double du00_b = dt0_b * dby_d;
        const double du01_b = dt0_b * day_d;
        const double du10_b = dt1_b * dby_d;
        const double du11_b = dt1_b * day_d;
        ay_bar += dt0_b * (u01 - u00) + dt1_b * (u11 - u10);

        ax_bar += du00_b * (v001 - v000) + du01_b * (v011 - v010)
                + du10_b * (v101 - v100) + du11_b * (v111 - v110);

        sl_atomic_add_det(acc_hi, acc_lo, base_q + o0 + i00, du00_b * dbx_d, shi);
        sl_atomic_add_det(acc_hi, acc_lo, base_q + o0 + i01, du00_b * dax_d, shi);
        sl_atomic_add_det(acc_hi, acc_lo, base_q + o0 + i10, du01_b * dbx_d, shi);
        sl_atomic_add_det(acc_hi, acc_lo, base_q + o0 + i11, du01_b * dax_d, shi);
        sl_atomic_add_det(acc_hi, acc_lo, base_q + o1 + i00, du10_b * dbx_d, shi);
        sl_atomic_add_det(acc_hi, acc_lo, base_q + o1 + i01, du10_b * dax_d, shi);
        sl_atomic_add_det(acc_hi, acc_lo, base_q + o1 + i10, du11_b * dbx_d, shi);
        sl_atomic_add_det(acc_hi, acc_lo, base_q + o1 + i11, du11_b * dax_d, shi);
    }

    lamd_bar += ax_bar * (double)inv_dlam;
    phid_bar += ay_bar * inv_dl * dp_dphid;
    xkd_bar  += az_bar * dxk_dxkd;
}

template <typename T>
__device__ __forceinline__ void sl_departure_tlm_body(
    const T* __restrict__ vx, const T* __restrict__ vy,
    const T* __restrict__ vz, const T* __restrict__ sv,
    const T* __restrict__ vxe, const T* __restrict__ vye,
    const T* __restrict__ vze, const T* __restrict__ sve,
    const T* __restrict__ dvx, const T* __restrict__ dvy,
    const T* __restrict__ dvz, const T* __restrict__ dsv,
    const T* __restrict__ dvxe, const T* __restrict__ dvye,
    const T* __restrict__ dvze, const T* __restrict__ dsve,
    const T* __restrict__ lat_ext, const int* __restrict__ mlut,
    const int* __restrict__ rowoff, const int* __restrict__ rowshift,
    T* __restrict__ dxi_d, T* __restrict__ dphi_d, T* __restrict__ dzk_d,
    T* __restrict__ dmove_m, T* __restrict__ dmove_k,
    int iters, T dt, T radius, T dlam,
    int nb, int nk, int nj, int ni, T inv_dlam, T lut_scale)
{
    const long long n = (long long)nk * (long long)nj * (long long)ni;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    const long long plane = (long long)nj * (long long)ni;
    const int i = (int)(gid % ni);
    const int j = (int)((gid / ni) % nj);
    const int k = (int)(gid / plane);

    const T phia = lat_ext[j + 2];
    const T lama = (T)i * dlam;
    T sph, cph, sla, cla;
    sl_traits<T>::sincos_(phia, &sph, &cph);
    sl_traits<T>::sincos_(lama, &sla, &cla);
    const T ax = cph * cla, ay = cph * sla, az = sph;

    const T ex = vxe[gid], ey = vye[gid], ez = vze[gid], es = sve[gid];
    const T dex = dvxe[gid], dey = dvye[gid], dez = dvze[gid], des = dsve[gid];
    const T inv_r = (T)1 / radius;
    const T klo = (T)-0.5, khi = (T)nk - (T)0.5;

    /* Step 0: initial guess */
    const T ux0 = ax - dt * vx[gid] * inv_r;
    const T uy0 = ay - dt * vy[gid] * inv_r;
    const T uz0 = az - dt * vz[gid] * inv_r;
    const T dux0 = -dt * dvx[gid] * inv_r;
    const T duy0 = -dt * dvy[gid] * inv_r;
    const T duz0 = -dt * dvz[gid] * inv_r;
    T rn = sl_traits<T>::rsqrt_(ux0 * ux0 + uy0 * uy0 + uz0 * uz0);
    T qx = ux0 * rn, qy = uy0 * rn, qz = uz0 * rn;
    const T dot0 = qx * dux0 + qy * duy0 + qz * duz0;
    T dqx = rn * (dux0 - dot0 * qx);
    T dqy = rn * (duy0 - dot0 * qy);
    T dqz = rn * (duz0 - dot0 * qz);

    const T uk0 = (T)k - dt * sv[gid];
    const T duk0 = -dt * dsv[gid];
    T qk = min(max(uk0, klo), khi);
    T dqk = (uk0 > klo && uk0 < khi) ? duk0 : (T)0;

    T dlast_m = (T)0, dlast_k = (T)0;
    const T hdt = (T)0.5 * dt;

    for (int it = 0; it < iters; ++it) {
        const T rho2 = qx * qx + qy * qy;
        const T rho = sl_traits<T>::sqrt_(rho2);
        const T r2q = rho2 + qz * qz;
        const T lamd = sl_traits<T>::atan2_(qy, qx);
        const T phid = sl_traits<T>::atan2_(qz, rho);
        const T dlamd = (rho2 > (T)0) ? ((qx * dqy - qy * dqx) / rho2) : (T)0;
        const T drho = (rho > (T)0) ? ((qx * dqx + qy * dqy) / rho) : (T)0;
        const T dphid = (r2q > (T)0) ? ((rho * dqz - qz * drho) / r2q) : (T)0;

        T w[4], dw[4];
        sl_trilinear4_tlm_step<T>(
            vx, vy, vz, sv, dvx, dvy, dvz, dsv,
            lamd, phid, qk, dlamd, dphid, dqk,
            lat_ext, mlut, rowoff, rowshift, nb, nk, nj, ni,
            inv_dlam, lut_scale, w, dw);

        const T ux = ax - hdt * (ex + w[0]) * inv_r;
        const T uy = ay - hdt * (ey + w[1]) * inv_r;
        const T uz = az - hdt * (ez + w[2]) * inv_r;
        const T dux = -hdt * (dex + dw[0]) * inv_r;
        const T duy = -hdt * (dey + dw[1]) * inv_r;
        const T duz = -hdt * (dez + dw[2]) * inv_r;
        rn = sl_traits<T>::rsqrt_(ux * ux + uy * uy + uz * uz);
        const T px = ux * rn, py = uy * rn, pz = uz * rn;
        const T dotp = px * dux + py * duy + pz * duz;
        const T dpx = rn * (dux - dotp * px);
        const T dpy = rn * (duy - dotp * py);
        const T dpz = rn * (duz - dotp * pz);

        const T uk = (T)k - hdt * (es + w[3]);
        const T duk = -hdt * (des + dw[3]);
        const T pk = min(max(uk, klo), khi);
        const T dpk = (uk > klo && uk < khi) ? duk : (T)0;

        if (it == iters - 1) {
            const T cx = px - qx, cy = py - qy, cz = pz - qz;
            const T dcx = dpx - dqx, dcy = dpy - dqy, dcz = dpz - dqz;
            const T chord = sl_traits<T>::sqrt_(cx * cx + cy * cy + cz * cz);
            const T arg = (T)0.5 * chord;
            if (chord > (T)0 && arg < (T)1) {
                const T dchord = (cx * dcx + cy * dcy + cz * dcz) / chord;
                dlast_m = radius * dchord / sl_traits<T>::sqrt_((T)1 - arg * arg);
            } else {
                dlast_m = (T)0;
            }
            const T dk = pk - qk;
            const T ddk = dpk - dqk;
            dlast_k = (dk > (T)0) ? ddk : ((dk < (T)0) ? -ddk : (T)0);
        }

        qx = px; qy = py; qz = pz; qk = pk;
        dqx = dpx; dqy = dpy; dqz = dpz; dqk = dpk;
    }

    const T rho2 = qx * qx + qy * qy;
    const T rho = sl_traits<T>::sqrt_(rho2);
    const T r2q = rho2 + qz * qz;
    const T dlam_out = (rho2 > (T)0) ? ((qx * dqy - qy * dqx) / rho2) : (T)0;
    const T drho_out = (rho > (T)0) ? ((qx * dqx + qy * dqy) / rho) : (T)0;
    const T dphi_out = (r2q > (T)0) ? ((rho * dqz - qz * drho_out) / r2q) : (T)0;

    dxi_d[gid] = dlam_out * inv_dlam;
    dphi_d[gid] = dphi_out;
    dzk_d[gid] = dqk;
    dmove_m[gid] = dlast_m;
    dmove_k[gid] = dlast_k;
}

template <typename T>
__device__ __forceinline__ void sl_departure_adj_body(
    const T* __restrict__ vx, const T* __restrict__ vy,
    const T* __restrict__ vz, const T* __restrict__ sv,
    const T* __restrict__ vxe, const T* __restrict__ vye,
    const T* __restrict__ vze, const T* __restrict__ sve,
    const T* __restrict__ xi_d_bar, const T* __restrict__ phi_d_bar,
    const T* __restrict__ zk_d_bar, const T* __restrict__ move_m_bar,
    const T* __restrict__ move_k_bar,
    const T* __restrict__ lat_ext, const int* __restrict__ mlut,
    const int* __restrict__ rowoff, const int* __restrict__ rowshift,
    unsigned long long* __restrict__ acc_hi,
    unsigned long long* __restrict__ acc_lo,
    const double* __restrict__ scale_hi_4,
    T* __restrict__ vxe_bar, T* __restrict__ vye_bar,
    T* __restrict__ vze_bar, T* __restrict__ sve_bar,
    int iters, T dt, T radius, T dlam,
    int nb, int nk, int nj, int ni, T inv_dlam, T lut_scale)
{
    const long long n = (long long)nk * (long long)nj * (long long)ni;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;

    const double xib = (double)xi_d_bar[gid];
    const double phib = (double)phi_d_bar[gid];
    const double zkb = (double)zk_d_bar[gid];
    const double mmb = (double)move_m_bar[gid];
    const double mkb = (double)move_k_bar[gid];
    if (xib == 0.0 && phib == 0.0 && zkb == 0.0 && mmb == 0.0 && mkb == 0.0) {
        vxe_bar[gid] = (T)0;
        vye_bar[gid] = (T)0;
        vze_bar[gid] = (T)0;
        sve_bar[gid] = (T)0;
        return;
    }

    const long long plane = (long long)nj * (long long)ni;
    const int i = (int)(gid % ni);
    const int j = (int)((gid / ni) % nj);
    const int k = (int)(gid / plane);

    const T phia = lat_ext[j + 2];
    const T lama = (T)i * dlam;
    T sph, cph, sla, cla;
    sl_traits<T>::sincos_(phia, &sph, &cph);
    sl_traits<T>::sincos_(lama, &sla, &cla);
    const T ax = cph * cla, ay = cph * sla, az = sph;

    const T ex = vxe[gid], ey = vye[gid], ez = vze[gid], es = sve[gid];
    const T inv_r = (T)1 / radius;
    const T klo = (T)-0.5, khi = (T)nk - (T)0.5;
    const T hdt = (T)0.5 * dt;

    /* Forward trajectory tape (in registers / local memory) */
    T qx_s[SL_MAX_ITERS + 1], qy_s[SL_MAX_ITERS + 1], qz_s[SL_MAX_ITERS + 1], qk_s[SL_MAX_ITERS + 1];
    T rn_s[SL_MAX_ITERS + 1];
    unsigned char kfree_s[SL_MAX_ITERS + 1];

    /* Step 0 */
    {
        const T ux0 = ax - dt * vx[gid] * inv_r;
        const T uy0 = ay - dt * vy[gid] * inv_r;
        const T uz0 = az - dt * vz[gid] * inv_r;
        const T rn0 = sl_traits<T>::rsqrt_(ux0 * ux0 + uy0 * uy0 + uz0 * uz0);
        qx_s[0] = ux0 * rn0;
        qy_s[0] = uy0 * rn0;
        qz_s[0] = uz0 * rn0;
        rn_s[0] = rn0;
        const T uk0 = (T)k - dt * sv[gid];
        kfree_s[0] = (uk0 > klo && uk0 < khi) ? 1 : 0;
        qk_s[0] = min(max(uk0, klo), khi);
    }

    /* Iterations 0 .. iters-1 */
    for (int it = 0; it < iters; ++it) {
        const T qx = qx_s[it], qy = qy_s[it], qz = qz_s[it], qk = qk_s[it];
        const T lamd = sl_traits<T>::atan2_(qy, qx);
        const T phid = sl_latitude<T>(qx, qy, qz);
        T w[4];
        sl_trilinear4_fwd_val<T>(
            vx, vy, vz, sv, lamd, phid, qk,
            lat_ext, mlut, rowoff, rowshift, nb, nk, nj, ni,
            inv_dlam, lut_scale, w);
        const T ux = ax - hdt * (ex + w[0]) * inv_r;
        const T uy = ay - hdt * (ey + w[1]) * inv_r;
        const T uz = az - hdt * (ez + w[2]) * inv_r;
        const T rn = sl_traits<T>::rsqrt_(ux * ux + uy * uy + uz * uz);
        qx_s[it + 1] = ux * rn;
        qy_s[it + 1] = uy * rn;
        qz_s[it + 1] = uz * rn;
        rn_s[it + 1] = rn;
        const T uk = (T)k - hdt * (es + w[3]);
        kfree_s[it + 1] = (uk > klo && uk < khi) ? 1 : 0;
        qk_s[it + 1] = min(max(uk, klo), khi);
    }

    /* Reverse pass from outputs */
    double px_bar = 0.0, py_bar = 0.0, pz_bar = 0.0;
    double pk_bar = zkb;
    {
        const double qx = (double)qx_s[iters], qy = (double)qy_s[iters], qz = (double)qz_s[iters];
        const double rho2 = qx * qx + qy * qy;
        const double rho = sqrt(rho2);
        const double r2q = rho2 + qz * qz;
        const double lam_b = xib * (double)inv_dlam;
        if (rho2 > 0.0) {
            px_bar += lam_b * (-qy / rho2);
            py_bar += lam_b * ( qx / rho2);
        }
        if (r2q > 0.0) {
            pz_bar += phib * (rho / r2q);
            if (rho > 0.0) {
                const double rho_b = phib * (-qz / r2q);
                px_bar += rho_b * (qx / rho);
                py_bar += rho_b * (qy / rho);
            }
        }
    }

    double ex_bar = 0.0, ey_bar = 0.0, ez_bar = 0.0, es_bar = 0.0;
    const double hdt_d = (double)hdt;
    const double fac_h = -hdt_d * (double)inv_r;

    for (int it = iters - 1; it >= 0; --it) {
        double qx_bar_prev = 0.0, qy_bar_prev = 0.0, qz_bar_prev = 0.0, qk_bar_prev = 0.0;
        const double px = (double)qx_s[it + 1], py = (double)qy_s[it + 1], pz = (double)qz_s[it + 1];
        const double qx = (double)qx_s[it],     qy = (double)qy_s[it],     qz = (double)qz_s[it];

        if (it == iters - 1 && (mmb != 0.0 || mkb != 0.0)) {
            const double cx = px - qx, cy = py - qy, cz = pz - qz;
            const double chord = sqrt(cx * cx + cy * cy + cz * cz);
            const double arg = 0.5 * chord;
            if (mmb != 0.0 && chord > 0.0 && arg < 1.0) {
                const double g = mmb * (double)radius / (sqrt(1.0 - arg * arg) * chord);
                px_bar += g * cx; py_bar += g * cy; pz_bar += g * cz;
                qx_bar_prev -= g * cx; qy_bar_prev -= g * cy; qz_bar_prev -= g * cz;
            }
            if (mkb != 0.0) {
                const T dk = qk_s[it + 1] - qk_s[it];
                const double sg = (dk > (T)0) ? 1.0 : ((dk < (T)0) ? -1.0 : 0.0);
                pk_bar += mkb * sg;
                qk_bar_prev -= mkb * sg;
            }
        }

        const double uk_bar = kfree_s[it + 1] ? pk_bar : 0.0;
        es_bar += -hdt_d * uk_bar;
        double w_bar[4];
        w_bar[3] = -hdt_d * uk_bar;

        const double rn = (double)rn_s[it + 1];
        const double dot = px * px_bar + py * py_bar + pz * pz_bar;
        const double ux_bar = rn * (px_bar - dot * px);
        const double uy_bar = rn * (py_bar - dot * py);
        const double uz_bar = rn * (pz_bar - dot * pz);
        ex_bar += fac_h * ux_bar;
        ey_bar += fac_h * uy_bar;
        ez_bar += fac_h * uz_bar;
        w_bar[0] = fac_h * ux_bar;
        w_bar[1] = fac_h * uy_bar;
        w_bar[2] = fac_h * uz_bar;

        const T lamd = sl_traits<T>::atan2_(qy_s[it], qx_s[it]);
        const T phid = sl_latitude<T>(qx_s[it], qy_s[it], qz_s[it]);
        double lamd_bar = 0.0, phid_bar = 0.0;
        sl_trilinear4_adj_step<T>(
            vx, vy, vz, sv, lamd, phid, qk_s[it], w_bar,
            lat_ext, mlut, rowoff, rowshift, nb, nk, nj, ni,
            inv_dlam, lut_scale, acc_hi, acc_lo, scale_hi_4,
            lamd_bar, phid_bar, qk_bar_prev);

        const double rho2 = qx * qx + qy * qy;
        const double rho = sqrt(rho2);
        const double r2q = rho2 + qz * qz;
        if (rho2 > 0.0) {
            qx_bar_prev += lamd_bar * (-qy / rho2);
            qy_bar_prev += lamd_bar * ( qx / rho2);
        }
        if (r2q > 0.0) {
            qz_bar_prev += phid_bar * (rho / r2q);
            if (rho > 0.0) {
                const double rho_b = phid_bar * (-qz / r2q);
                qx_bar_prev += rho_b * (qx / rho);
                qy_bar_prev += rho_b * (qy / rho);
            }
        }

        px_bar = qx_bar_prev;
        py_bar = qy_bar_prev;
        pz_bar = qz_bar_prev;
        pk_bar = qk_bar_prev;
    }

    /* Reverse of Step 0 (initial guess) */
    {
        const double uk0_bar = kfree_s[0] ? pk_bar : 0.0;
        sl_atomic_add_det(acc_hi, acc_lo, 3LL * n + gid, -(double)dt * uk0_bar, scale_hi_4[3]);

        const double qx0 = (double)qx_s[0], qy0 = (double)qy_s[0], qz0 = (double)qz_s[0];
        const double rn0 = (double)rn_s[0];
        const double dot0 = qx0 * px_bar + qy0 * py_bar + qz0 * pz_bar;
        const double fac0 = -(double)dt * (double)inv_r;
        const double ux0_bar = rn0 * (px_bar - dot0 * qx0);
        const double uy0_bar = rn0 * (py_bar - dot0 * qy0);
        const double uz0_bar = rn0 * (pz_bar - dot0 * qz0);
        sl_atomic_add_det(acc_hi, acc_lo, 0LL * n + gid, fac0 * ux0_bar, scale_hi_4[0]);
        sl_atomic_add_det(acc_hi, acc_lo, 1LL * n + gid, fac0 * uy0_bar, scale_hi_4[1]);
        sl_atomic_add_det(acc_hi, acc_lo, 2LL * n + gid, fac0 * uz0_bar, scale_hi_4[2]);
    }

    vxe_bar[gid] = (T)ex_bar;
    vye_bar[gid] = (T)ey_bar;
    vze_bar[gid] = (T)ez_bar;
    sve_bar[gid] = (T)es_bar;
}

extern "C" __global__ void sl_departure_tlm_f32(
    const float* vx, const float* vy, const float* vz, const float* sv,
    const float* vxe, const float* vye, const float* vze, const float* sve,
    const float* dvx, const float* dvy, const float* dvz, const float* dsv,
    const float* dvxe, const float* dvye, const float* dvze, const float* dsve,
    const float* lat_ext, const int* mlut, const int* rowoff, const int* rowshift,
    float* dxi_d, float* dphi_d, float* dzk_d, float* dmove_m, float* dmove_k,
    int iters, float dt, float radius, float dlam,
    int nb, int nk, int nj, int ni, float inv_dlam, float lut_scale)
{ sl_departure_tlm_body<float>(vx, vy, vz, sv, vxe, vye, vze, sve,
    dvx, dvy, dvz, dsv, dvxe, dvye, dvze, dsve, lat_ext, mlut, rowoff, rowshift,
    dxi_d, dphi_d, dzk_d, dmove_m, dmove_k, iters, dt, radius, dlam,
    nb, nk, nj, ni, inv_dlam, lut_scale); }

extern "C" __global__ void sl_departure_tlm_f64(
    const double* vx, const double* vy, const double* vz, const double* sv,
    const double* vxe, const double* vye, const double* vze, const double* sve,
    const double* dvx, const double* dvy, const double* dvz, const double* dsv,
    const double* dvxe, const double* dvye, const double* dvze, const double* dsve,
    const double* lat_ext, const int* mlut, const int* rowoff, const int* rowshift,
    double* dxi_d, double* dphi_d, double* dzk_d, double* dmove_m, double* dmove_k,
    int iters, double dt, double radius, double dlam,
    int nb, int nk, int nj, int ni, double inv_dlam, double lut_scale)
{ sl_departure_tlm_body<double>(vx, vy, vz, sv, vxe, vye, vze, sve,
    dvx, dvy, dvz, dsv, dvxe, dvye, dvze, dsve, lat_ext, mlut, rowoff, rowshift,
    dxi_d, dphi_d, dzk_d, dmove_m, dmove_k, iters, dt, radius, dlam,
    nb, nk, nj, ni, inv_dlam, lut_scale); }

extern "C" __global__ void sl_departure_adj_f32(
    const float* vx, const float* vy, const float* vz, const float* sv,
    const float* vxe, const float* vye, const float* vze, const float* sve,
    const float* xi_d_bar, const float* phi_d_bar, const float* zk_d_bar,
    const float* move_m_bar, const float* move_k_bar,
    const float* lat_ext, const int* mlut, const int* rowoff, const int* rowshift,
    unsigned long long* acc_hi, unsigned long long* acc_lo,
    const double* scale_hi_4,
    float* vxe_bar, float* vye_bar, float* vze_bar, float* sve_bar,
    int iters, float dt, float radius, float dlam,
    int nb, int nk, int nj, int ni, float inv_dlam, float lut_scale)
{ sl_departure_adj_body<float>(vx, vy, vz, sv, vxe, vye, vze, sve,
    xi_d_bar, phi_d_bar, zk_d_bar, move_m_bar, move_k_bar,
    lat_ext, mlut, rowoff, rowshift, acc_hi, acc_lo, scale_hi_4,
    vxe_bar, vye_bar, vze_bar, sve_bar, iters, dt, radius, dlam,
    nb, nk, nj, ni, inv_dlam, lut_scale); }

extern "C" __global__ void sl_departure_adj_f64(
    const double* vx, const double* vy, const double* vz, const double* sv,
    const double* vxe, const double* vye, const double* vze, const double* sve,
    const double* xi_d_bar, const double* phi_d_bar, const double* zk_d_bar,
    const double* move_m_bar, const double* move_k_bar,
    const double* lat_ext, const int* mlut, const int* rowoff, const int* rowshift,
    unsigned long long* acc_hi, unsigned long long* acc_lo,
    const double* scale_hi_4,
    double* vxe_bar, double* vye_bar, double* vze_bar, double* sve_bar,
    int iters, double dt, double radius, double dlam,
    int nb, int nk, int nj, int ni, double inv_dlam, double lut_scale)
{ sl_departure_adj_body<double>(vx, vy, vz, sv, vxe, vye, vze, sve,
    xi_d_bar, phi_d_bar, zk_d_bar, move_m_bar, move_k_bar,
    lat_ext, mlut, rowoff, rowshift, acc_hi, acc_lo, scale_hi_4,
    vxe_bar, vye_bar, vze_bar, sve_bar, iters, dt, radius, dlam,
    nb, nk, nj, ni, inv_dlam, lut_scale); }
"""


@lru_cache(maxsize=1)
def _load_ad_module() -> cp.RawModule:
    mod = cp.RawModule(code=_SEMILAG_AD_CUDA, options=("-std=c++17",))
    mod.compile()
    return mod


@lru_cache(maxsize=None)
def _get_ad_kernel(name: str):
    return _load_ad_module().get_function(name)


def _dtype_suffix(dtype) -> str:
    dt = np.dtype(dtype)
    if dt == np.float32:
        return "f32"
    if dt == np.float64:
        return "f64"
    raise ValueError(f"Unsupported dtype {dt}; expected float32 or float64")


def _scalar_for(dtype, val: float):
    return np.float32(val) if np.dtype(dtype) == np.float32 else np.float64(val)


def _det_scales_from_refs(refs: list[float]) -> tuple[cp.ndarray, cp.ndarray]:
    """Compute exact power-of-2 (scale_hi, scale_dn) pairs for HI_BITS=20."""
    shi = np.zeros(len(refs), dtype=np.float64)
    sdn = np.zeros(len(refs), dtype=np.float64)
    for i, r in enumerate(refs):
        if r > 0.0 and math.isfinite(r):
            _, e = math.frexp(r)
            shi[i] = math.ldexp(1.0, 20 - e)
            sdn[i] = math.ldexp(1.0, e - 20)
    return cp.asarray(shi), cp.asarray(sdn)


def _finalize_det_scatter(
    acc_hi: cp.ndarray,
    acc_lo: cp.ndarray,
    scale_dn: cp.ndarray,
    shape: tuple[int, ...],
    dtype,
    F: int,
    n_per_f: int,
) -> cp.ndarray:
    out = cp.empty(shape, dtype=dtype)
    total = F * n_per_f
    threads = 256
    blocks = (total + threads - 1) // threads
    ker = _get_ad_kernel(f"sl_det_finalize_{_dtype_suffix(dtype)}")
    ker((blocks,), (threads,), (acc_hi, acc_lo, out, scale_dn, np.int32(F), np.int64(n_per_f)))
    return out


# =============================================================================
# 1. sl_linear Forward / TLM / Adjoint
# =============================================================================

def sl_linear_fwd(
    src: cp.ndarray, xis: cp.ndarray, phi: cp.ndarray, zk: cp.ndarray,
    lat_ext: cp.ndarray, mlut: cp.ndarray, rowoff: cp.ndarray, rowshift: cp.ndarray,
    *, nb: int, lut_scale: float,
) -> cp.ndarray:
    """Bit-identical forward pass invoking unmodified arwen_global sl_linear_{f32,f64}."""
    dtype = src.dtype
    F, nk, nj, ni = (int(s) for s in src.shape)
    out = cp.empty_like(src)
    n = nk * nj * ni
    threads = 256
    blocks = (n + threads - 1) // threads
    ker = _get_unmod_kernel(f"sl_linear_{_dtype_suffix(dtype)}")
    ker((blocks,), (threads,), (
        cp.ascontiguousarray(src), cp.ascontiguousarray(xis),
        cp.ascontiguousarray(phi), cp.ascontiguousarray(zk),
        cp.ascontiguousarray(lat_ext), cp.ascontiguousarray(mlut),
        cp.ascontiguousarray(rowoff), cp.ascontiguousarray(rowshift),
        out, np.int32(F), np.int32(nk), np.int32(nj), np.int32(ni),
        np.int32(nb), _scalar_for(dtype, lut_scale),
    ))
    return out


def sl_linear_tlm(
    src: cp.ndarray, xis: cp.ndarray, phi: cp.ndarray, zk: cp.ndarray,
    dsrc: cp.ndarray, dxis: cp.ndarray, dphi: cp.ndarray, dzk: cp.ndarray,
    lat_ext: cp.ndarray, mlut: cp.ndarray, rowoff: cp.ndarray, rowshift: cp.ndarray,
    *, nb: int, lut_scale: float,
) -> cp.ndarray:
    """Exact tangent-linear model for sl_linear_{f32,f64}."""
    dtype = src.dtype
    F, nk, nj, ni = (int(s) for s in src.shape)
    dout = cp.empty_like(src)
    n = nk * nj * ni
    threads = 256
    blocks = (n + threads - 1) // threads
    ker = _get_ad_kernel(f"sl_linear_tlm_{_dtype_suffix(dtype)}")
    ker((blocks,), (threads,), (
        cp.ascontiguousarray(src), cp.ascontiguousarray(xis),
        cp.ascontiguousarray(phi), cp.ascontiguousarray(zk),
        cp.ascontiguousarray(dsrc), cp.ascontiguousarray(dxis),
        cp.ascontiguousarray(dphi), cp.ascontiguousarray(dzk),
        cp.ascontiguousarray(lat_ext), cp.ascontiguousarray(mlut),
        cp.ascontiguousarray(rowoff), cp.ascontiguousarray(rowshift),
        dout, np.int32(F), np.int32(nk), np.int32(nj), np.int32(ni),
        np.int32(nb), _scalar_for(dtype, lut_scale),
    ))
    return dout


def sl_linear_adj(
    src: cp.ndarray, xis: cp.ndarray, phi: cp.ndarray, zk: cp.ndarray,
    out_bar: cp.ndarray,
    lat_ext: cp.ndarray, mlut: cp.ndarray, rowoff: cp.ndarray, rowshift: cp.ndarray,
    *, nb: int, lut_scale: float,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    """Exact bitwise-repeatable reverse-mode adjoint for sl_linear_{f32,f64}.

    Returns ``(src_bar, xis_bar, phi_bar, zk_bar)``.
    """
    dtype = src.dtype
    F, nk, nj, ni = (int(s) for s in src.shape)
    n = nk * nj * ni
    ob_c = cp.ascontiguousarray(out_bar)
    max_per_f = cp.asnumpy(cp.max(cp.abs(ob_c.reshape(F, n)), axis=1))
    if not np.any(max_per_f > 0.0):
        return (
            cp.zeros_like(src), cp.zeros_like(xis),
            cp.zeros_like(phi), cp.zeros_like(zk),
        )

    scale_hi, scale_dn = _det_scales_from_refs([float(v) for v in max_per_f])
    acc_hi = cp.zeros((F * n,), dtype=cp.uint64)
    acc_lo = cp.zeros((F * n,), dtype=cp.uint64)
    xis_bar = cp.empty_like(xis)
    phi_bar = cp.empty_like(phi)
    zk_bar = cp.empty_like(zk)

    threads = 256
    blocks = (n + threads - 1) // threads
    ker = _get_ad_kernel(f"sl_linear_adj_{_dtype_suffix(dtype)}")
    ker((blocks,), (threads,), (
        cp.ascontiguousarray(src), cp.ascontiguousarray(xis),
        cp.ascontiguousarray(phi), cp.ascontiguousarray(zk),
        ob_c,
        cp.ascontiguousarray(lat_ext), cp.ascontiguousarray(mlut),
        cp.ascontiguousarray(rowoff), cp.ascontiguousarray(rowshift),
        acc_hi, acc_lo, scale_hi,
        xis_bar, phi_bar, zk_bar,
        np.int32(F), np.int32(nk), np.int32(nj), np.int32(ni),
        np.int32(nb), _scalar_for(dtype, lut_scale),
    ))
    src_bar = _finalize_det_scatter(acc_hi, acc_lo, scale_dn, src.shape, dtype, F, n)
    return src_bar, xis_bar, phi_bar, zk_bar


# =============================================================================
# 2. sl_gather / sl_gather_qm / sl_gather_qmd / sl_gather5 / sl_gather5_qm
# =============================================================================

def _gather_stem(*, order: int, qm: bool, deficit: bool) -> str:
    if order == 6:
        if deficit:
            raise ValueError("deficit mode is only defined for order=4")
        return "sl_gather5_qm" if qm else "sl_gather5"
    if order == 4:
        if deficit:
            if not qm:
                raise ValueError("deficit mode requires qm=True")
            return "sl_gather_qmd"
        return "sl_gather_qm" if qm else "sl_gather"
    raise ValueError(f"Unsupported horizontal gather order {order}; expected 4 or 6")


def sl_gather_fwd(
    src: cp.ndarray, xis: cp.ndarray, phi: cp.ndarray, zk: cp.ndarray,
    lat_ext: cp.ndarray, mrden: cp.ndarray, mlut: cp.ndarray,
    rowoff: cp.ndarray, rowshift: cp.ndarray,
    *, nb: int, lut_scale: float,
    order: int = 4, qm: bool = False, deficit: bool = False,
) -> cp.ndarray | tuple[cp.ndarray, cp.ndarray]:
    """Bit-identical forward pass invoking unmodified arwen_global sl_gather* kernel."""
    dtype = src.dtype
    F, nk, nj, ni = (int(s) for s in src.shape)
    out = cp.empty_like(src)
    n = nk * nj * ni
    threads = 256
    blocks = (n + threads - 1) // threads
    stem = _gather_stem(order=order, qm=qm, deficit=deficit)
    ker = _get_unmod_kernel(f"{stem}_{_dtype_suffix(dtype)}")
    head = (
        cp.ascontiguousarray(src), cp.ascontiguousarray(xis),
        cp.ascontiguousarray(phi), cp.ascontiguousarray(zk),
        cp.ascontiguousarray(lat_ext), cp.ascontiguousarray(mrden),
        cp.ascontiguousarray(mlut), cp.ascontiguousarray(rowoff),
        cp.ascontiguousarray(rowshift), out,
    )
    tail = (
        np.int32(F), np.int32(nk), np.int32(nj), np.int32(ni),
        np.int32(nb), _scalar_for(dtype, lut_scale),
    )
    if deficit:
        dev = cp.empty_like(src)
        ker((blocks,), (threads,), (*head, dev, *tail))
        return out, dev
    ker((blocks,), (threads,), (*head, *tail))
    return out


def sl_gather_tlm(
    src: cp.ndarray, xis: cp.ndarray, phi: cp.ndarray, zk: cp.ndarray,
    dsrc: cp.ndarray, dxis: cp.ndarray, dphi: cp.ndarray, dzk: cp.ndarray,
    lat_ext: cp.ndarray, mrden: cp.ndarray, mlut: cp.ndarray,
    rowoff: cp.ndarray, rowshift: cp.ndarray,
    *, nb: int, lut_scale: float,
    order: int = 4, qm: bool = False, deficit: bool = False,
) -> cp.ndarray | tuple[cp.ndarray, cp.ndarray]:
    """Exact tangent-linear model for sl_gather* kernels."""
    dtype = src.dtype
    F, nk, nj, ni = (int(s) for s in src.shape)
    dout = cp.empty_like(src)
    ddev = cp.empty_like(src) if deficit else cp.empty((1,), dtype=dtype)
    n = nk * nj * ni
    threads = 256
    blocks = (n + threads - 1) // threads
    stem = _gather_stem(order=order, qm=qm, deficit=deficit)
    ker = _get_ad_kernel(f"{stem}_tlm_{_dtype_suffix(dtype)}")
    ker((blocks,), (threads,), (
        cp.ascontiguousarray(src), cp.ascontiguousarray(xis),
        cp.ascontiguousarray(phi), cp.ascontiguousarray(zk),
        cp.ascontiguousarray(dsrc), cp.ascontiguousarray(dxis),
        cp.ascontiguousarray(dphi), cp.ascontiguousarray(dzk),
        cp.ascontiguousarray(lat_ext), cp.ascontiguousarray(mrden),
        cp.ascontiguousarray(mlut), cp.ascontiguousarray(rowoff),
        cp.ascontiguousarray(rowshift), dout, ddev,
        np.int32(F), np.int32(nk), np.int32(nj), np.int32(ni),
        np.int32(nb), _scalar_for(dtype, lut_scale),
    ))
    return (dout, ddev) if deficit else dout


def sl_gather_adj(
    src: cp.ndarray, xis: cp.ndarray, phi: cp.ndarray, zk: cp.ndarray,
    out_bar: cp.ndarray,
    lat_ext: cp.ndarray, mrden: cp.ndarray, mlut: cp.ndarray,
    rowoff: cp.ndarray, rowshift: cp.ndarray,
    *, nb: int, lut_scale: float,
    order: int = 4, qm: bool = False, deficit: bool = False,
    dev_bar: cp.ndarray | None = None,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    """Exact bitwise-repeatable reverse-mode adjoint for sl_gather* kernels.

    Returns ``(src_bar, xis_bar, phi_bar, zk_bar)``.
    """
    dtype = src.dtype
    F, nk, nj, ni = (int(s) for s in src.shape)
    n = nk * nj * ni
    ob_c = cp.ascontiguousarray(out_bar)
    max_per_f = cp.asnumpy(cp.max(cp.abs(ob_c.reshape(F, n)), axis=1))
    if deficit and dev_bar is not None:
        db_c = cp.ascontiguousarray(dev_bar)
        max_dev = cp.asnumpy(cp.max(cp.abs(db_c.reshape(F, n)), axis=1))
        max_per_f = np.maximum(max_per_f, max_dev)
    else:
        db_c = cp.zeros((1,), dtype=dtype)
        if deficit:
            db_c = cp.zeros_like(ob_c)

    if not np.any(max_per_f > 0.0):
        return (
            cp.zeros_like(src), cp.zeros_like(xis),
            cp.zeros_like(phi), cp.zeros_like(zk),
        )

    scale_hi, scale_dn = _det_scales_from_refs([float(v) for v in max_per_f])
    acc_hi = cp.zeros((F * n,), dtype=cp.uint64)
    acc_lo = cp.zeros((F * n,), dtype=cp.uint64)
    xis_bar = cp.empty_like(xis)
    phi_bar = cp.empty_like(phi)
    zk_bar = cp.empty_like(zk)

    threads = 256
    blocks = (n + threads - 1) // threads
    stem = _gather_stem(order=order, qm=qm, deficit=deficit)
    ker = _get_ad_kernel(f"{stem}_adj_{_dtype_suffix(dtype)}")
    ker((blocks,), (threads,), (
        cp.ascontiguousarray(src), cp.ascontiguousarray(xis),
        cp.ascontiguousarray(phi), cp.ascontiguousarray(zk),
        ob_c, db_c,
        cp.ascontiguousarray(lat_ext), cp.ascontiguousarray(mrden),
        cp.ascontiguousarray(mlut), cp.ascontiguousarray(rowoff),
        cp.ascontiguousarray(rowshift),
        acc_hi, acc_lo, scale_hi,
        xis_bar, phi_bar, zk_bar,
        np.int32(F), np.int32(nk), np.int32(nj), np.int32(ni),
        np.int32(nb), _scalar_for(dtype, lut_scale),
    ))
    src_bar = _finalize_det_scatter(acc_hi, acc_lo, scale_dn, src.shape, dtype, F, n)
    return src_bar, xis_bar, phi_bar, zk_bar


# Named convenience wrappers for census kernels
def sl_gather5_fwd(src, xis, phi, zk, lat_ext, mrden, mlut, rowoff, rowshift, *, nb: int, lut_scale: float):
    return sl_gather_fwd(src, xis, phi, zk, lat_ext, mrden, mlut, rowoff, rowshift, nb=nb, lut_scale=lut_scale, order=6, qm=False)


def sl_gather5_tlm(src, xis, phi, zk, dsrc, dxis, dphi, dzk, lat_ext, mrden, mlut, rowoff, rowshift, *, nb: int, lut_scale: float):
    return sl_gather_tlm(src, xis, phi, zk, dsrc, dxis, dphi, dzk, lat_ext, mrden, mlut, rowoff, rowshift, nb=nb, lut_scale=lut_scale, order=6, qm=False)


def sl_gather5_adj(src, xis, phi, zk, out_bar, lat_ext, mrden, mlut, rowoff, rowshift, *, nb: int, lut_scale: float):
    return sl_gather_adj(src, xis, phi, zk, out_bar, lat_ext, mrden, mlut, rowoff, rowshift, nb=nb, lut_scale=lut_scale, order=6, qm=False)


def sl_gather_qm_fwd(src, xis, phi, zk, lat_ext, mrden, mlut, rowoff, rowshift, *, nb: int, lut_scale: float):
    return sl_gather_fwd(src, xis, phi, zk, lat_ext, mrden, mlut, rowoff, rowshift, nb=nb, lut_scale=lut_scale, order=4, qm=True)


def sl_gather_qm_tlm(src, xis, phi, zk, dsrc, dxis, dphi, dzk, lat_ext, mrden, mlut, rowoff, rowshift, *, nb: int, lut_scale: float):
    return sl_gather_tlm(src, xis, phi, zk, dsrc, dxis, dphi, dzk, lat_ext, mrden, mlut, rowoff, rowshift, nb=nb, lut_scale=lut_scale, order=4, qm=True)


def sl_gather_qm_adj(src, xis, phi, zk, out_bar, lat_ext, mrden, mlut, rowoff, rowshift, *, nb: int, lut_scale: float):
    return sl_gather_adj(src, xis, phi, zk, out_bar, lat_ext, mrden, mlut, rowoff, rowshift, nb=nb, lut_scale=lut_scale, order=4, qm=True)


# =============================================================================
# 3. sl_departure Forward / TLM / Adjoint
# =============================================================================

def sl_departure_fwd(
    vx: cp.ndarray, vy: cp.ndarray, vz: cp.ndarray, sv: cp.ndarray,
    vxe: cp.ndarray, vye: cp.ndarray, vze: cp.ndarray, sve: cp.ndarray,
    lat_ext: cp.ndarray, mlut: cp.ndarray, rowoff: cp.ndarray, rowshift: cp.ndarray,
    *, iters: int, dt: float, radius: float, dlam: float,
    nb: int, inv_dlam: float, lut_scale: float,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    """Bit-identical forward pass invoking unmodified arwen_global sl_departure_{f32,f64}."""
    dtype = vx.dtype
    nk, nj, ni = (int(s) for s in vx.shape)
    n = nk * nj * ni
    xi_d = cp.empty_like(vx)
    phi_d = cp.empty_like(vx)
    zk_d = cp.empty_like(vx)
    move_m = cp.empty_like(vx)
    move_k = cp.empty_like(vx)
    threads = 256
    blocks = (n + threads - 1) // threads
    ker = _get_unmod_kernel(f"sl_departure_{_dtype_suffix(dtype)}")
    ker((blocks,), (threads,), (
        cp.ascontiguousarray(vx), cp.ascontiguousarray(vy),
        cp.ascontiguousarray(vz), cp.ascontiguousarray(sv),
        cp.ascontiguousarray(vxe), cp.ascontiguousarray(vye),
        cp.ascontiguousarray(vze), cp.ascontiguousarray(sve),
        cp.ascontiguousarray(lat_ext), cp.ascontiguousarray(mlut),
        cp.ascontiguousarray(rowoff), cp.ascontiguousarray(rowshift),
        xi_d, phi_d, zk_d, move_m, move_k,
        np.int32(iters), _scalar_for(dtype, dt), _scalar_for(dtype, radius),
        _scalar_for(dtype, dlam), np.int32(nb), np.int32(nk), np.int32(nj),
        np.int32(ni), _scalar_for(dtype, inv_dlam), _scalar_for(dtype, lut_scale),
    ))
    return xi_d, phi_d, zk_d, move_m, move_k


def sl_departure_tlm(
    vx: cp.ndarray, vy: cp.ndarray, vz: cp.ndarray, sv: cp.ndarray,
    vxe: cp.ndarray, vye: cp.ndarray, vze: cp.ndarray, sve: cp.ndarray,
    dvx: cp.ndarray, dvy: cp.ndarray, dvz: cp.ndarray, dsv: cp.ndarray,
    dvxe: cp.ndarray, dvye: cp.ndarray, dvze: cp.ndarray, dsve: cp.ndarray,
    lat_ext: cp.ndarray, mlut: cp.ndarray, rowoff: cp.ndarray, rowshift: cp.ndarray,
    *, iters: int, dt: float, radius: float, dlam: float,
    nb: int, inv_dlam: float, lut_scale: float,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    """Exact tangent-linear model for sl_departure_{f32,f64}."""
    if iters > 32:
        raise ValueError(f"sl_departure_tlm supports iters <= 32, got {iters}")
    dtype = vx.dtype
    nk, nj, ni = (int(s) for s in vx.shape)
    n = nk * nj * ni
    dxi_d = cp.empty_like(vx)
    dphi_d = cp.empty_like(vx)
    dzk_d = cp.empty_like(vx)
    dmove_m = cp.empty_like(vx)
    dmove_k = cp.empty_like(vx)
    threads = 256
    blocks = (n + threads - 1) // threads
    ker = _get_ad_kernel(f"sl_departure_tlm_{_dtype_suffix(dtype)}")
    ker((blocks,), (threads,), (
        cp.ascontiguousarray(vx), cp.ascontiguousarray(vy),
        cp.ascontiguousarray(vz), cp.ascontiguousarray(sv),
        cp.ascontiguousarray(vxe), cp.ascontiguousarray(vye),
        cp.ascontiguousarray(vze), cp.ascontiguousarray(sve),
        cp.ascontiguousarray(dvx), cp.ascontiguousarray(dvy),
        cp.ascontiguousarray(dvz), cp.ascontiguousarray(dsv),
        cp.ascontiguousarray(dvxe), cp.ascontiguousarray(dvye),
        cp.ascontiguousarray(dvze), cp.ascontiguousarray(dsve),
        cp.ascontiguousarray(lat_ext), cp.ascontiguousarray(mlut),
        cp.ascontiguousarray(rowoff), cp.ascontiguousarray(rowshift),
        dxi_d, dphi_d, dzk_d, dmove_m, dmove_k,
        np.int32(iters), _scalar_for(dtype, dt), _scalar_for(dtype, radius),
        _scalar_for(dtype, dlam), np.int32(nb), np.int32(nk), np.int32(nj),
        np.int32(ni), _scalar_for(dtype, inv_dlam), _scalar_for(dtype, lut_scale),
    ))
    return dxi_d, dphi_d, dzk_d, dmove_m, dmove_k


def sl_departure_adj(
    vx: cp.ndarray, vy: cp.ndarray, vz: cp.ndarray, sv: cp.ndarray,
    vxe: cp.ndarray, vye: cp.ndarray, vze: cp.ndarray, sve: cp.ndarray,
    xi_d_bar: cp.ndarray, phi_d_bar: cp.ndarray, zk_d_bar: cp.ndarray,
    lat_ext: cp.ndarray, mlut: cp.ndarray, rowoff: cp.ndarray, rowshift: cp.ndarray,
    *, iters: int, dt: float, radius: float, dlam: float,
    nb: int, inv_dlam: float, lut_scale: float,
    move_m_bar: cp.ndarray | None = None,
    move_k_bar: cp.ndarray | None = None,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray,
           cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    """Exact bitwise-repeatable reverse-mode adjoint for sl_departure_{f32,f64}.

    Differentiates straight through all ``iters`` fixed-point iterations.
    Returns ``(vx_bar, vy_bar, vz_bar, sv_bar, vxe_bar, vye_bar, vze_bar, sve_bar)``.
    """
    if iters > 32:
        raise ValueError(f"sl_departure_adj supports iters <= 32, got {iters}")
    dtype = vx.dtype
    nk, nj, ni = (int(s) for s in vx.shape)
    n = nk * nj * ni

    xib = cp.ascontiguousarray(xi_d_bar)
    phib = cp.ascontiguousarray(phi_d_bar)
    zkb = cp.ascontiguousarray(zk_d_bar)
    mmb = cp.zeros_like(vx) if move_m_bar is None else cp.ascontiguousarray(move_m_bar)
    mkb = cp.zeros_like(vx) if move_k_bar is None else cp.ascontiguousarray(move_k_bar)

    m_xi = float(cp.max(cp.abs(xib)))
    m_phi = float(cp.max(cp.abs(phib)))
    m_zk = float(cp.max(cp.abs(zkb)))
    m_mm = float(cp.max(cp.abs(mmb))) if move_m_bar is not None else 0.0
    m_mk = float(cp.max(cp.abs(mkb))) if move_k_bar is not None else 0.0

    if max(m_xi, m_phi, m_zk, m_mm, m_mk) == 0.0:
        return tuple(cp.zeros_like(vx) for _ in range(8))

    m_h = max(m_xi * abs(inv_dlam), m_phi, m_mm * abs(radius))
    m_v = max(m_zk, m_mk)
    max_vxyz = max(float(cp.max(cp.abs(vx))), float(cp.max(cp.abs(vy))), float(cp.max(cp.abs(vz))), 1e-12)
    max_sv = max(float(cp.max(cp.abs(sv))), 1e-12)
    dt_over_r = abs(dt) / max(abs(radius), 1.0)
    ref_h = max(m_h * dt_over_r, m_v * abs(dt) * max_sv * (ni + nj) * dt_over_r, 1e-30)
    ref_v = max(m_v * abs(dt), m_h * dt_over_r * max_vxyz * abs(dt), 1e-30)

    scale_hi_4, scale_dn_4 = _det_scales_from_refs([ref_h, ref_h, ref_h, ref_v])
    acc_hi = cp.zeros((4 * n,), dtype=cp.uint64)
    acc_lo = cp.zeros((4 * n,), dtype=cp.uint64)

    vxe_bar = cp.empty_like(vx)
    vye_bar = cp.empty_like(vx)
    vze_bar = cp.empty_like(vx)
    sve_bar = cp.empty_like(vx)

    threads = 256
    blocks = (n + threads - 1) // threads
    ker = _get_ad_kernel(f"sl_departure_adj_{_dtype_suffix(dtype)}")
    ker((blocks,), (threads,), (
        cp.ascontiguousarray(vx), cp.ascontiguousarray(vy),
        cp.ascontiguousarray(vz), cp.ascontiguousarray(sv),
        cp.ascontiguousarray(vxe), cp.ascontiguousarray(vye),
        cp.ascontiguousarray(vze), cp.ascontiguousarray(sve),
        xib, phib, zkb, mmb, mkb,
        cp.ascontiguousarray(lat_ext), cp.ascontiguousarray(mlut),
        cp.ascontiguousarray(rowoff), cp.ascontiguousarray(rowshift),
        acc_hi, acc_lo, scale_hi_4,
        vxe_bar, vye_bar, vze_bar, sve_bar,
        np.int32(iters), _scalar_for(dtype, dt), _scalar_for(dtype, radius),
        _scalar_for(dtype, dlam), np.int32(nb), np.int32(nk), np.int32(nj),
        np.int32(ni), _scalar_for(dtype, inv_dlam), _scalar_for(dtype, lut_scale),
    ))
    v_stack_bar = _finalize_det_scatter(acc_hi, acc_lo, scale_dn_4, (4, nk, nj, ni), dtype, 4, n)
    return (
        v_stack_bar[0], v_stack_bar[1], v_stack_bar[2], v_stack_bar[3],
        vxe_bar, vye_bar, vze_bar, sve_bar,
    )


# =============================================================================
# Phase-4 Interpose Registry
# =============================================================================

SEMILAG_KERNEL_AD: dict[str, dict[str, Any]] = {
    "sl_departure_f32": {"fwd": sl_departure_fwd, "tlm": sl_departure_tlm, "adj": sl_departure_adj},
    "sl_departure_f64": {"fwd": sl_departure_fwd, "tlm": sl_departure_tlm, "adj": sl_departure_adj},
    "sl_gather5_f32": {"fwd": sl_gather5_fwd, "tlm": sl_gather5_tlm, "adj": sl_gather5_adj},
    "sl_gather5_f64": {"fwd": sl_gather5_fwd, "tlm": sl_gather5_tlm, "adj": sl_gather5_adj},
    "sl_gather_qm_f32": {"fwd": sl_gather_qm_fwd, "tlm": sl_gather_qm_tlm, "adj": sl_gather_qm_adj},
    "sl_gather_qm_f64": {"fwd": sl_gather_qm_fwd, "tlm": sl_gather_qm_tlm, "adj": sl_gather_qm_adj},
    "sl_linear_f32": {"fwd": sl_linear_fwd, "tlm": sl_linear_tlm, "adj": sl_linear_adj},
    "sl_linear_f64": {"fwd": sl_linear_fwd, "tlm": sl_linear_tlm, "adj": sl_linear_adj},
}
