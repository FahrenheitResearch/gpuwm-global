# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
# ======================================================================
# THIRD-PARTY NOTICE.  The derivative code in this file is written from
# this package's own RRTMGP kernels (core/kernels/rrtmgp_gas.cu,
# rrtmgp_cloud.cu, rrtmgp_rte.cu) and host driver (core/rrtmgp.py), which
# transcribe RTE+RRTMGP (earth-system-radiation/rte-rrtmgp).  The notice
# of that work therefore applies to the parts of this file derived from
# it, as it does to those forward files.  BSD 3-Clause:
#
#     Copyright (c) 2015-2025, Atmospheric and Environmental Research,
#       Regents of the University of Colorado,
#       Trustees of Columbia University in the City of New York.
#
# Clause 1 requires source redistributions to retain that notice, the
# conditions and the disclaimer; the full text is in
# licenses/LICENSE-RTE-RRTMGP-BSD-3-Clause.txt.
#
# The McICA subcolumn mask is not differentiated here: it is drawn by the
# engine's own core/kernels/rrtmgp_mcica.cu (AER's generator as WRF
# carries it, BSD 3-Clause under AER's own grant; see core/rrtmgp.py) and
# held at that draw; this file only applies the mask.
# ======================================================================
"""Adjoints of the nine RRTMGP radiation kernels the column suite launches.

Hand-written.  The McICA cloud mask is held at the forward draw; ``rrtmgp_validate_call`` has no
derivative (it only checks inputs).
"""
from __future__ import annotations

from functools import lru_cache
import cupy as cp
import numpy as np


# =============================================================================
# CUDA MODULE 1: bound_cloud_sizes, cam_ozone, interpolation_prepass,
#                gas_vmr_fill, cloud_optics, mcica fixed-mask optical props
# =============================================================================

_CUDA_COMPACT_SRC = r"""

template <typename T>
__device__ __forceinline__ T t_max(T a, T b) { return a > b ? a : b; }

template <typename T>
__device__ __forceinline__ T t_min(T a, T b) { return a < b ? a : b; }

template <typename T>
__device__ __forceinline__ T t_clip(T a, T lo, T hi) {
    return lo > hi ? hi : (a < lo ? lo : (a > hi ? hi : a));
}

template <typename T>
__device__ __forceinline__ T t_floor(T x);
template <> __device__ __forceinline__ float t_floor<float>(float x) { return floorf(x); }
template <> __device__ __forceinline__ double t_floor<double>(double x) { return floor(x); }

template <typename T>
__device__ __forceinline__ T t_trunc(T x);
template <> __device__ __forceinline__ float t_trunc<float>(float x) { return truncf(x); }
template <> __device__ __forceinline__ double t_trunc<double>(double x) { return trunc(x); }

template <typename T>
__device__ __forceinline__ T t_log(T x);
template <> __device__ __forceinline__ float t_log<float>(float x) { return logf(x); }
template <> __device__ __forceinline__ double t_log<double>(double x) { return log(x); }

// -----------------------------------------------------------------------------
// 1. arwen_bound_cloud_sizes (FWD / TLM / ADJ)
// -----------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void bound_cloud_sizes_fwd_impl(
    const T* __restrict__ clwp, const T* __restrict__ ciwp,
    const T* __restrict__ reliq, const T* __restrict__ dgice,
    T* __restrict__ clwp_o, T* __restrict__ ciwp_o,
    T* __restrict__ reliq_o, T* __restrict__ dgice_o,
    long long n, T liq_lwr, T liq_upr, T ice_lwr, T ice_upr) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const T lw = clwp[i], iw = ciwp[i], r = reliq[i], d = dgice[i];
    const bool la = (lw > (T)0) && (r > liq_upr);
    const bool ia = (iw > (T)0) && (d > ice_upr);
    clwp_o[i] = la ? lw * (liq_upr / t_max(r, liq_upr)) : lw;
    ciwp_o[i] = ia ? iw * (ice_upr / t_max(d, ice_upr)) : iw;
    reliq_o[i] = t_clip(r, liq_lwr, liq_upr);
    dgice_o[i] = t_clip(d, ice_lwr, ice_upr);
}

template <typename T>
__device__ __forceinline__ void bound_cloud_sizes_tlm_impl(
    const T* __restrict__ clwp, const T* __restrict__ ciwp,
    const T* __restrict__ reliq, const T* __restrict__ dgice,
    const T* __restrict__ d_clwp, const T* __restrict__ d_ciwp,
    const T* __restrict__ d_reliq, const T* __restrict__ d_dgice,
    T* __restrict__ d_clwp_o, T* __restrict__ d_ciwp_o,
    T* __restrict__ d_reliq_o, T* __restrict__ d_dgice_o,
    long long n, T liq_lwr, T liq_upr, T ice_lwr, T ice_upr) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const T lw = clwp[i], iw = ciwp[i], r = reliq[i], d = dgice[i];
    const T dlw = d_clwp[i], diw = d_ciwp[i], dr = d_reliq[i], dd = d_dgice[i];
    const bool la = (lw > (T)0) && (r > liq_upr);
    const bool ia = (iw > (T)0) && (d > ice_upr);
    if (la) {
        const T s = liq_upr / r;
        d_clwp_o[i] = dlw * s - (lw * s / r) * dr;
    } else {
        d_clwp_o[i] = dlw;
    }
    if (ia) {
        const T s = ice_upr / d;
        d_ciwp_o[i] = diw * s - (iw * s / d) * dd;
    } else {
        d_ciwp_o[i] = diw;
    }
    const bool r_in = (liq_lwr <= liq_upr) && (r >= liq_lwr) && (r <= liq_upr);
    const bool d_in = (ice_lwr <= ice_upr) && (d >= ice_lwr) && (d <= ice_upr);
    d_reliq_o[i] = r_in ? dr : (T)0;
    d_dgice_o[i] = d_in ? dd : (T)0;
}

template <typename T>
__device__ __forceinline__ void bound_cloud_sizes_adj_impl(
    const T* __restrict__ clwp, const T* __restrict__ ciwp,
    const T* __restrict__ reliq, const T* __restrict__ dgice,
    const T* __restrict__ b_clwp_o, const T* __restrict__ b_ciwp_o,
    const T* __restrict__ b_reliq_o, const T* __restrict__ b_dgice_o,
    T* __restrict__ b_clwp, T* __restrict__ b_ciwp,
    T* __restrict__ b_reliq, T* __restrict__ b_dgice,
    long long n, T liq_lwr, T liq_upr, T ice_lwr, T ice_upr) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const T lw = clwp[i], iw = ciwp[i], r = reliq[i], d = dgice[i];
    const T blwo = b_clwp_o[i], biwo = b_ciwp_o[i];
    const T bro = b_reliq_o[i], bdo = b_dgice_o[i];
    const bool la = (lw > (T)0) && (r > liq_upr);
    const bool ia = (iw > (T)0) && (d > ice_upr);
    T blw = (T)0, biw = (T)0, br = (T)0, bd = (T)0;
    if (la) {
        const T s = liq_upr / r;
        blw += blwo * s;
        br += blwo * (-lw * s / r);
    } else {
        blw += blwo;
    }
    if (ia) {
        const T s = ice_upr / d;
        biw += biwo * s;
        bd += biwo * (-iw * s / d);
    } else {
        biw += biwo;
    }
    const bool r_in = (liq_lwr <= liq_upr) && (r >= liq_lwr) && (r <= liq_upr);
    const bool d_in = (ice_lwr <= ice_upr) && (d >= ice_lwr) && (d <= ice_upr);
    if (r_in) br += bro;
    if (d_in) bd += bdo;
    b_clwp[i] = blw;
    b_ciwp[i] = biw;
    b_reliq[i] = br;
    b_dgice[i] = bd;
}

extern "C" __global__ void bcs_fwd_f64(
    const double* clwp, const double* ciwp, const double* reliq, const double* dgice,
    double* clwp_o, double* ciwp_o, double* reliq_o, double* dgice_o,
    long long n, double liq_lwr, double liq_upr, double ice_lwr, double ice_upr) {
    bound_cloud_sizes_fwd_impl<double>(clwp, ciwp, reliq, dgice, clwp_o, ciwp_o, reliq_o, dgice_o,
                                       n, liq_lwr, liq_upr, ice_lwr, ice_upr);
}
extern "C" __global__ void bcs_tlm_f32(
    const float* clwp, const float* ciwp, const float* reliq, const float* dgice,
    const float* d_clwp, const float* d_ciwp, const float* d_reliq, const float* d_dgice,
    float* d_clwp_o, float* d_ciwp_o, float* d_reliq_o, float* d_dgice_o,
    long long n, float liq_lwr, float liq_upr, float ice_lwr, float ice_upr) {
    bound_cloud_sizes_tlm_impl<float>(clwp, ciwp, reliq, dgice, d_clwp, d_ciwp, d_reliq, d_dgice,
                                      d_clwp_o, d_ciwp_o, d_reliq_o, d_dgice_o,
                                      n, liq_lwr, liq_upr, ice_lwr, ice_upr);
}
extern "C" __global__ void bcs_tlm_f64(
    const double* clwp, const double* ciwp, const double* reliq, const double* dgice,
    const double* d_clwp, const double* d_ciwp, const double* d_reliq, const double* d_dgice,
    double* d_clwp_o, double* d_ciwp_o, double* d_reliq_o, double* d_dgice_o,
    long long n, double liq_lwr, double liq_upr, double ice_lwr, double ice_upr) {
    bound_cloud_sizes_tlm_impl<double>(clwp, ciwp, reliq, dgice, d_clwp, d_ciwp, d_reliq, d_dgice,
                                       d_clwp_o, d_ciwp_o, d_reliq_o, d_dgice_o,
                                       n, liq_lwr, liq_upr, ice_lwr, ice_upr);
}
extern "C" __global__ void bcs_adj_f32(
    const float* clwp, const float* ciwp, const float* reliq, const float* dgice,
    const float* b_clwp_o, const float* b_ciwp_o, const float* b_reliq_o, const float* b_dgice_o,
    float* b_clwp, float* b_ciwp, float* b_reliq, float* b_dgice,
    long long n, float liq_lwr, float liq_upr, float ice_lwr, float ice_upr) {
    bound_cloud_sizes_adj_impl<float>(clwp, ciwp, reliq, dgice, b_clwp_o, b_ciwp_o, b_reliq_o, b_dgice_o,
                                      b_clwp, b_ciwp, b_reliq, b_dgice,
                                      n, liq_lwr, liq_upr, ice_lwr, ice_upr);
}
extern "C" __global__ void bcs_adj_f64(
    const double* clwp, const double* ciwp, const double* reliq, const double* dgice,
    const double* b_clwp_o, const double* b_ciwp_o, const double* b_reliq_o, const double* b_dgice_o,
    double* b_clwp, double* b_ciwp, double* b_reliq, double* b_dgice,
    long long n, double liq_lwr, double liq_upr, double ice_lwr, double ice_upr) {
    bound_cloud_sizes_adj_impl<double>(clwp, ciwp, reliq, dgice, b_clwp_o, b_ciwp_o, b_reliq_o, b_dgice_o,
                                       b_clwp, b_ciwp, b_reliq, b_dgice,
                                       n, liq_lwr, liq_upr, ice_lwr, ice_upr);
}

// -----------------------------------------------------------------------------
// 2. cam_ozone (FWD f64 / TLM / ADJ w.r.t. play)
// -----------------------------------------------------------------------------
template <typename TP>
__device__ __forceinline__ double cam_ozone_slope(
    double p, int c, int col0, const float* column_lat,
    const float* clat, int nclat, const double* plev, int nlev,
    const double* table) {
    const float y = column_lat[col0 + c];
    int k = 0;
    while (k < nclat - 2 && y > clat[k + 1]) ++k;
    const double a = ((double)y - (double)clat[k]) / ((double)clat[k + 1] - (double)clat[k]);
    double dv[2];
    for (int r = 0; r < 2; ++r) {
        const double* row = table + (long long)(k + r) * nlev;
        if (p <= plev[0]) {
            dv[r] = row[0] / plev[0];
        } else if (p > plev[nlev - 1]) {
            dv[r] = 0.0;
        } else {
            int j = 0;
            while (j < nlev - 2 && p > plev[j + 1]) ++j;
            dv[r] = (row[j + 1] - row[j]) / (plev[j + 1] - plev[j]);
        }
    }
    return dv[0] + a * (dv[1] - dv[0]);
}

extern "C" __global__ void cam_ozone_fwd_f64(
    const double* play, int ncol, int nlay, int col0, const float* column_lat,
    const float* clat, int nclat, const double* plev, int nlev,
    const double* table, double* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol * nlay) return;
    const int c = i / nlay;
    const double p = play[i];
    const float y = column_lat[col0 + c];
    int k = 0;
    while (k < nclat - 2 && y > clat[k + 1]) ++k;
    const double a = ((double)y - (double)clat[k]) / ((double)clat[k + 1] - (double)clat[k]);
    double v[2];
    for (int r = 0; r < 2; ++r) {
        const double* row = table + (long long)(k + r) * nlev;
        if (p <= plev[0]) {
            v[r] = row[0] * p / plev[0];
        } else if (p > plev[nlev - 1]) {
            v[r] = row[nlev - 1];
        } else {
            int j = 0;
            while (j < nlev - 2 && p > plev[j + 1]) ++j;
            double dpu = p - plev[j], dpl = plev[j + 1] - p;
            v[r] = (row[j] * dpl + row[j + 1] * dpu) / (dpl + dpu);
        }
    }
    out[i] = v[0] + a * (v[1] - v[0]);
}

extern "C" __global__ void cam_ozone_tlm_f32(
    const float* play, const float* d_play, int ncol, int nlay, int col0,
    const float* column_lat, const float* clat, int nclat,
    const double* plev, int nlev, const double* table, double* d_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol * nlay) return;
    const double sl = cam_ozone_slope<float>((double)play[i], i / nlay, col0, column_lat, clat, nclat, plev, nlev, table);
    d_out[i] = sl * (double)d_play[i];
}

extern "C" __global__ void cam_ozone_tlm_f64(
    const double* play, const double* d_play, int ncol, int nlay, int col0,
    const float* column_lat, const float* clat, int nclat,
    const double* plev, int nlev, const double* table, double* d_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol * nlay) return;
    const double sl = cam_ozone_slope<double>(play[i], i / nlay, col0, column_lat, clat, nclat, plev, nlev, table);
    d_out[i] = sl * d_play[i];
}

extern "C" __global__ void cam_ozone_adj_f32(
    const float* play, const double* b_out, int ncol, int nlay, int col0,
    const float* column_lat, const float* clat, int nclat,
    const double* plev, int nlev, const double* table, float* b_play) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol * nlay) return;
    const double sl = cam_ozone_slope<float>((double)play[i], i / nlay, col0, column_lat, clat, nclat, plev, nlev, table);
    b_play[i] = (float)(b_out[i] * sl);
}

extern "C" __global__ void cam_ozone_adj_f64(
    const double* play, const double* b_out, int ncol, int nlay, int col0,
    const float* column_lat, const float* clat, int nclat,
    const double* plev, int nlev, const double* table, double* b_play) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol * nlay) return;
    const double sl = cam_ozone_slope<double>(play[i], i / nlay, col0, column_lat, clat, nclat, plev, nlev, table);
    b_play[i] = b_out[i] * sl;
}

// -----------------------------------------------------------------------------
// 3. rrtmgp_interpolation_prepass (FWD f64 / TLM / ADJ)
// -----------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void interp_prepass_fwd_impl(
    const T* play, const T* tlay,
    const T* press_ref, const T* temp_ref, T press_ref_trop,
    int* iatm_out, int* jt_out, int* jp_out,
    T* ftemp_out, T* fpress_out,
    int ncell, int ntemp, int npres) {
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncell) return;
    const T p = play[cell];
    const T t = tlay[cell];
    const T dtemp = (temp_ref[ntemp - 1] - temp_ref[0]) / (T)(ntemp - 1);
    const T dpress = (t_log(press_ref[npres - 1]) - t_log(press_ref[0])) / (T)(npres - 1);
    const int iatm = p > press_ref_trop ? 0 : 1;
    int jt = (int)((t - (temp_ref[0] - dtemp)) / dtemp);
    jt = max(1, min(ntemp - 1, jt)) - 1;
    const T ftemp = (t - temp_ref[jt]) / dtemp;
    const T p_deepest = press_ref[0];
    const T p_lookup = p > p_deepest ? p_deepest : p;
    const T locpress = (T)1 + (t_log(p_lookup) - t_log(press_ref[0])) / dpress;
    int jp1 = (int)t_trunc(locpress);
    jp1 = max(1, min(npres - 1, jp1));
    iatm_out[cell] = iatm;
    jt_out[cell] = jt;
    jp_out[cell] = (jp1 - 1) + iatm;
    ftemp_out[cell] = ftemp;
    fpress_out[cell] = locpress - (T)jp1;
}

template <typename T>
__device__ __forceinline__ void interp_prepass_tlm_impl(
    const T* play, const T* d_play, const T* d_tlay,
    const T* press_ref, const T* temp_ref,
    T* d_ftemp, T* d_fpress,
    int ncell, int ntemp, int npres) {
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncell) return;
    const T p = play[cell];
    const T dtemp = (temp_ref[ntemp - 1] - temp_ref[0]) / (T)(ntemp - 1);
    const T dpress = (t_log(press_ref[npres - 1]) - t_log(press_ref[0])) / (T)(npres - 1);
    const T p_deepest = press_ref[0];
    d_ftemp[cell] = d_tlay[cell] / dtemp;
    d_fpress[cell] = (p > p_deepest) ? (T)0 : (d_play[cell] / (p * dpress));
}

template <typename T>
__device__ __forceinline__ void interp_prepass_adj_impl(
    const T* play, const T* b_ftemp, const T* b_fpress,
    const T* press_ref, const T* temp_ref,
    T* b_play, T* b_tlay,
    int ncell, int ntemp, int npres) {
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncell) return;
    const T p = play[cell];
    const T dtemp = (temp_ref[ntemp - 1] - temp_ref[0]) / (T)(ntemp - 1);
    const T dpress = (t_log(press_ref[npres - 1]) - t_log(press_ref[0])) / (T)(npres - 1);
    const T p_deepest = press_ref[0];
    b_tlay[cell] = b_ftemp[cell] / dtemp;
    b_play[cell] = (p > p_deepest) ? (T)0 : (b_fpress[cell] / (p * dpress));
}

extern "C" __global__ void interp_prepass_fwd_f64(
    const double* play, const double* tlay, const double* press_ref, const double* temp_ref,
    double press_ref_trop, int* iatm_out, int* jt_out, int* jp_out,
    double* ftemp_out, double* fpress_out, int ncell, int ntemp, int npres) {
    interp_prepass_fwd_impl<double>(play, tlay, press_ref, temp_ref, press_ref_trop,
                                    iatm_out, jt_out, jp_out, ftemp_out, fpress_out,
                                    ncell, ntemp, npres);
}
extern "C" __global__ void interp_prepass_tlm_f32(
    const float* play, const float* d_play, const float* d_tlay,
    const float* press_ref, const float* temp_ref,
    float* d_ftemp, float* d_fpress, int ncell, int ntemp, int npres) {
    interp_prepass_tlm_impl<float>(play, d_play, d_tlay, press_ref, temp_ref,
                                   d_ftemp, d_fpress, ncell, ntemp, npres);
}
extern "C" __global__ void interp_prepass_tlm_f64(
    const double* play, const double* d_play, const double* d_tlay,
    const double* press_ref, const double* temp_ref,
    double* d_ftemp, double* d_fpress, int ncell, int ntemp, int npres) {
    interp_prepass_tlm_impl<double>(play, d_play, d_tlay, press_ref, temp_ref,
                                    d_ftemp, d_fpress, ncell, ntemp, npres);
}
extern "C" __global__ void interp_prepass_adj_f32(
    const float* play, const float* b_ftemp, const float* b_fpress,
    const float* press_ref, const float* temp_ref,
    float* b_play, float* b_tlay, int ncell, int ntemp, int npres) {
    interp_prepass_adj_impl<float>(play, b_ftemp, b_fpress, press_ref, temp_ref,
                                   b_play, b_tlay, ncell, ntemp, npres);
}
extern "C" __global__ void interp_prepass_adj_f64(
    const double* play, const double* b_ftemp, const double* b_fpress,
    const double* press_ref, const double* temp_ref,
    double* b_play, double* b_tlay, int ncell, int ntemp, int npres) {
    interp_prepass_adj_impl<double>(play, b_ftemp, b_fpress, press_ref, temp_ref,
                                    b_play, b_tlay, ncell, ntemp, npres);
}

// -----------------------------------------------------------------------------
// 4. rrtmgp_gas_vmr_fill (FWD f64 / TLM / ADJ)
// -----------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void gas_vmr_fill_fwd_impl(
    const T* qv, const double* o3, const int* trace_index, const T* trace_value,
    T* vmr, T h2o_scale, int h2o_index, int o3_index,
    int ntrace, int ncells, int nslot) {
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    T* row = vmr + (long long)cell * nslot;
    for (int s = 0; s < nslot; ++s) row[s] = (T)0;
    if (h2o_index >= 0) row[h2o_index] = qv[cell] * h2o_scale;
    if (o3_index >= 0) row[o3_index] = (T)o3[cell];
    for (int t = 0; t < ntrace; ++t) row[trace_index[t]] = trace_value[t];
}

template <typename T>
__device__ __forceinline__ void gas_vmr_fill_tlm_impl(
    const T* d_qv, const double* d_o3, const int* trace_index,
    T* d_vmr, T h2o_scale, int h2o_index, int o3_index,
    int ntrace, int ncells, int nslot) {
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    T* row = d_vmr + (long long)cell * nslot;
    for (int s = 0; s < nslot; ++s) row[s] = (T)0;
    if (h2o_index >= 0) row[h2o_index] = d_qv[cell] * h2o_scale;
    if (o3_index >= 0) row[o3_index] = (T)d_o3[cell];
    for (int t = 0; t < ntrace; ++t) row[trace_index[t]] = (T)0;
}

template <typename T>
__device__ __forceinline__ void gas_vmr_fill_adj_impl(
    const T* b_vmr, const int* trace_index,
    T* b_qv, double* b_o3, T h2o_scale, int h2o_index, int o3_index,
    int ntrace, int ncells, int nslot) {
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    bool h2o_live = (h2o_index >= 0) && (o3_index != h2o_index);
    bool o3_live = (o3_index >= 0);
    for (int t = 0; t < ntrace; ++t) {
        const int ti = trace_index[t];
        if (ti == h2o_index) h2o_live = false;
        if (ti == o3_index) o3_live = false;
    }
    const T* row = b_vmr + (long long)cell * nslot;
    b_qv[cell] = h2o_live ? (row[h2o_index] * h2o_scale) : (T)0;
    b_o3[cell] = o3_live ? (double)row[o3_index] : 0.0;
}

extern "C" __global__ void gas_vmr_fill_fwd_f64(
    const double* qv, const double* o3, const int* trace_index, const double* trace_value,
    double* vmr, double h2o_scale, int h2o_index, int o3_index,
    int ntrace, int ncells, int nslot) {
    gas_vmr_fill_fwd_impl<double>(qv, o3, trace_index, trace_value, vmr, h2o_scale,
                                  h2o_index, o3_index, ntrace, ncells, nslot);
}
extern "C" __global__ void gas_vmr_fill_tlm_f32(
    const float* d_qv, const double* d_o3, const int* trace_index,
    float* d_vmr, float h2o_scale, int h2o_index, int o3_index,
    int ntrace, int ncells, int nslot) {
    gas_vmr_fill_tlm_impl<float>(d_qv, d_o3, trace_index, d_vmr, h2o_scale,
                                 h2o_index, o3_index, ntrace, ncells, nslot);
}
extern "C" __global__ void gas_vmr_fill_tlm_f64(
    const double* d_qv, const double* d_o3, const int* trace_index,
    double* d_vmr, double h2o_scale, int h2o_index, int o3_index,
    int ntrace, int ncells, int nslot) {
    gas_vmr_fill_tlm_impl<double>(d_qv, d_o3, trace_index, d_vmr, h2o_scale,
                                  h2o_index, o3_index, ntrace, ncells, nslot);
}
extern "C" __global__ void gas_vmr_fill_adj_f32(
    const float* b_vmr, const int* trace_index,
    float* b_qv, double* b_o3, float h2o_scale, int h2o_index, int o3_index,
    int ntrace, int ncells, int nslot) {
    gas_vmr_fill_adj_impl<float>(b_vmr, trace_index, b_qv, b_o3, h2o_scale,
                                 h2o_index, o3_index, ntrace, ncells, nslot);
}
extern "C" __global__ void gas_vmr_fill_adj_f64(
    const double* b_vmr, const int* trace_index,
    double* b_qv, double* b_o3, double h2o_scale, int h2o_index, int o3_index,
    int ntrace, int ncells, int nslot) {
    gas_vmr_fill_adj_impl<double>(b_vmr, trace_index, b_qv, b_o3, h2o_scale,
                                  h2o_index, o3_index, ntrace, ncells, nslot);
}

// -----------------------------------------------------------------------------
// 6. rrtmgp_cloud_optics (FWD f64 / TLM / ADJ -- zero atomics!)
// -----------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void interp_table_val_slope(
    const T* table, int size, int band, int nband, T fraction, T& val, T& slope) {
    const T lo = table[size * nband + band];
    const T hi = table[(size + 1) * nband + band];
    slope = hi - lo;
    val = lo + fraction * slope;
}

template <typename T>
__device__ __forceinline__ void interp_ice_val_slope(
    const T* table, int size, int band, int nband, int nrgh, T fraction, T& val, T& slope) {
    const int lo_idx = (size * nband + band) * nrgh + 1;
    const int hi_idx = ((size + 1) * nband + band) * nrgh + 1;
    const T lo = table[lo_idx];
    const T hi = table[hi_idx];
    slope = hi - lo;
    val = lo + fraction * slope;
}

template <typename T>
__device__ __forceinline__ void cloud_optics_fwd_impl(
    const T* clwp, const T* ciwp, const T* reliq, const T* dgice,
    const T* extliq, const T* ssaliq, const T* asyliq,
    const T* extice, const T* ssaice, const T* asyice,
    T* tau, T* ssa, T* asym,
    int ncell, int nband, int nliq, int nice, int nrgh,
    T liq_offset, T liq_step, T ice_offset, T ice_step) {
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncell * nband) return;
    const int cell = idx / nband;
    const int band = idx - cell * nband;
    const T eps = (T)1.1920928955078125e-7;
    T ltau = (T)0, lscatter = (T)0, lgscatter = (T)0;
    T itau = (T)0, iscatter = (T)0, igscatter = (T)0;
    if (clwp[cell] > (T)0) {
        const T pos = (reliq[cell] - liq_offset) / liq_step;
        const int isize = max(0, min((int)t_floor(pos), nliq - 2));
        const T frac = pos - (T)isize;
        T el, sl, gl, dmy;
        interp_table_val_slope(extliq, isize, band, nband, frac, el, dmy);
        interp_table_val_slope(ssaliq, isize, band, nband, frac, sl, dmy);
        interp_table_val_slope(asyliq, isize, band, nband, frac, gl, dmy);
        ltau = clwp[cell] * el;
        lscatter = ltau * sl;
        lgscatter = lscatter * gl;
    }
    if (ciwp[cell] > (T)0) {
        const T pos = (dgice[cell] - ice_offset) / ice_step;
        const int isize = max(0, min((int)t_floor(pos), nice - 2));
        const T frac = pos - (T)isize;
        T ei, si, gi, dmy;
        interp_ice_val_slope(extice, isize, band, nband, nrgh, frac, ei, dmy);
        interp_ice_val_slope(ssaice, isize, band, nband, nrgh, frac, si, dmy);
        interp_ice_val_slope(asyice, isize, band, nband, nrgh, frac, gi, dmy);
        itau = ciwp[cell] * ei;
        iscatter = itau * si;
        igscatter = iscatter * gi;
    }
    const T total = ltau + itau;
    const T scatter = lscatter + iscatter;
    tau[idx] = total;
    ssa[idx] = scatter / t_max(eps, total);
    asym[idx] = (lgscatter + igscatter) / t_max(eps, scatter);
}

template <typename T>
__device__ __forceinline__ void cloud_optics_tlm_impl(
    const T* clwp, const T* ciwp, const T* reliq, const T* dgice,
    const T* d_clwp, const T* d_ciwp, const T* d_reliq, const T* d_dgice,
    const T* extliq, const T* ssaliq, const T* asyliq,
    const T* extice, const T* ssaice, const T* asyice,
    T* d_tau, T* d_ssa, T* d_asym,
    int ncell, int nband, int nliq, int nice, int nrgh,
    T liq_offset, T liq_step, T ice_offset, T ice_step) {
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncell * nband) return;
    const int cell = idx / nband;
    const int band = idx - cell * nband;
    const T eps = (T)1.1920928955078125e-7;
    T ltau = (T)0, lscatter = (T)0, lgscatter = (T)0;
    T d_ltau = (T)0, d_lscatter = (T)0, d_lgscatter = (T)0;
    T itau = (T)0, iscatter = (T)0, igscatter = (T)0;
    T d_itau = (T)0, d_iscatter = (T)0, d_igscatter = (T)0;
    if (clwp[cell] > (T)0) {
        const T pos = (reliq[cell] - liq_offset) / liq_step;
        const int isize = max(0, min((int)t_floor(pos), nliq - 2));
        const T frac = pos - (T)isize;
        const T d_frac = d_reliq[cell] / liq_step;
        T el, del, sl, dsl, gl, dgl;
        interp_table_val_slope(extliq, isize, band, nband, frac, el, del);
        interp_table_val_slope(ssaliq, isize, band, nband, frac, sl, dsl);
        interp_table_val_slope(asyliq, isize, band, nband, frac, gl, dgl);
        const T c = clwp[cell], dc = d_clwp[cell];
        ltau = c * el;
        d_ltau = dc * el + c * del * d_frac;
        lscatter = ltau * sl;
        d_lscatter = d_ltau * sl + ltau * dsl * d_frac;
        lgscatter = lscatter * gl;
        d_lgscatter = d_lscatter * gl + lscatter * dgl * d_frac;
    }
    if (ciwp[cell] > (T)0) {
        const T pos = (dgice[cell] - ice_offset) / ice_step;
        const int isize = max(0, min((int)t_floor(pos), nice - 2));
        const T frac = pos - (T)isize;
        const T d_frac = d_dgice[cell] / ice_step;
        T ei, dei, si, dsi, gi, dgi;
        interp_ice_val_slope(extice, isize, band, nband, nrgh, frac, ei, dei);
        interp_ice_val_slope(ssaice, isize, band, nband, nrgh, frac, si, dsi);
        interp_ice_val_slope(asyice, isize, band, nband, nrgh, frac, gi, dgi);
        const T c = ciwp[cell], dc = d_ciwp[cell];
        itau = c * ei;
        d_itau = dc * ei + c * dei * d_frac;
        iscatter = itau * si;
        d_iscatter = d_itau * si + itau * dsi * d_frac;
        igscatter = iscatter * gi;
        d_igscatter = d_iscatter * gi + iscatter * dgi * d_frac;
    }
    const T total = ltau + itau;
    const T d_total = d_ltau + d_itau;
    const T scatter = lscatter + iscatter;
    const T d_scatter = d_lscatter + d_iscatter;
    const T gscatter = lgscatter + igscatter;
    const T d_gscatter = d_lgscatter + d_igscatter;
    d_tau[idx] = d_total;
    if (total > eps) {
        d_ssa[idx] = (d_scatter * total - scatter * d_total) / (total * total);
    } else {
        d_ssa[idx] = d_scatter / eps;
    }
    if (scatter > eps) {
        d_asym[idx] = (d_gscatter * scatter - gscatter * d_scatter) / (scatter * scatter);
    } else {
        d_asym[idx] = d_gscatter / eps;
    }
}

// One thread per cell, loops over band = 0..nband-1: ZERO ATOMICS, bitwise deterministic!
template <typename T>
__device__ __forceinline__ void cloud_optics_adj_impl(
    const T* clwp, const T* ciwp, const T* reliq, const T* dgice,
    const T* extliq, const T* ssaliq, const T* asyliq,
    const T* extice, const T* ssaice, const T* asyice,
    const T* b_tau, const T* b_ssa, const T* b_asym,
    T* b_clwp, T* b_ciwp, T* b_reliq, T* b_dgice,
    int ncell, int nband, int nliq, int nice, int nrgh,
    T liq_offset, T liq_step, T ice_offset, T ice_step) {
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncell) return;
    const T eps = (T)1.1920928955078125e-7;
    const T c_l = clwp[cell], c_i = ciwp[cell];
    const bool has_l = c_l > (T)0;
    const bool has_i = c_i > (T)0;
    int isize_l = 0, isize_i = 0;
    T frac_l = (T)0, frac_i = (T)0;
    if (has_l) {
        const T pos = (reliq[cell] - liq_offset) / liq_step;
        isize_l = max(0, min((int)t_floor(pos), nliq - 2));
        frac_l = pos - (T)isize_l;
    }
    if (has_i) {
        const T pos = (dgice[cell] - ice_offset) / ice_step;
        isize_i = max(0, min((int)t_floor(pos), nice - 2));
        frac_i = pos - (T)isize_i;
    }
    T b_cl = (T)0, b_ci = (T)0, b_fl = (T)0, b_fi = (T)0;
    const int base = cell * nband;
    for (int band = 0; band < nband; ++band) {
        T ltau = (T)0, lscatter = (T)0, lgscatter = (T)0;
        T itau = (T)0, iscatter = (T)0, igscatter = (T)0;
        T el = (T)0, del = (T)0, sl = (T)0, dsl = (T)0, gl = (T)0, dgl = (T)0;
        T ei = (T)0, dei = (T)0, si = (T)0, dsi = (T)0, gi = (T)0, dgi = (T)0;
        if (has_l) {
            interp_table_val_slope(extliq, isize_l, band, nband, frac_l, el, del);
            interp_table_val_slope(ssaliq, isize_l, band, nband, frac_l, sl, dsl);
            interp_table_val_slope(asyliq, isize_l, band, nband, frac_l, gl, dgl);
            ltau = c_l * el;
            lscatter = ltau * sl;
            lgscatter = lscatter * gl;
        }
        if (has_i) {
            interp_ice_val_slope(extice, isize_i, band, nband, nrgh, frac_i, ei, dei);
            interp_ice_val_slope(ssaice, isize_i, band, nband, nrgh, frac_i, si, dsi);
            interp_ice_val_slope(asyice, isize_i, band, nband, nrgh, frac_i, gi, dgi);
            itau = c_i * ei;
            iscatter = itau * si;
            igscatter = iscatter * gi;
        }
        const T total = ltau + itau;
        const T scatter = lscatter + iscatter;
        const T gscatter = lgscatter + igscatter;
        const int idx = base + band;
        const T bt = b_tau[idx], bs = b_ssa[idx], bg = b_asym[idx];

        T b_total = bt;
        T b_scatter = (T)0;
        T b_gscatter = (T)0;
        if (scatter > eps) {
            b_gscatter += bg / scatter;
            b_scatter += -bg * gscatter / (scatter * scatter);
        } else {
            b_gscatter += bg / eps;
        }
        if (total > eps) {
            b_scatter += bs / total;
            b_total += -bs * scatter / (total * total);
        } else {
            b_scatter += bs / eps;
        }
        if (has_l) {
            // lgscatter = lscatter * gl; lscatter = ltau * sl; ltau = c_l * el
            T b_lsc = b_scatter + b_gscatter * gl;
            b_fl += b_gscatter * lscatter * dgl;
            T b_lt = b_total + b_lsc * sl;
            b_fl += b_lsc * ltau * dsl;
            b_cl += b_lt * el;
            b_fl += b_lt * c_l * del;
        }
        if (has_i) {
            T b_isc = b_scatter + b_gscatter * gi;
            b_fi += b_gscatter * iscatter * dgi;
            T b_it = b_total + b_isc * si;
            b_fi += b_isc * itau * dsi;
            b_ci += b_it * ei;
            b_fi += b_it * c_i * dei;
        }
    }
    b_clwp[cell] = b_cl;
    b_ciwp[cell] = b_ci;
    b_reliq[cell] = b_fl / liq_step;
    b_dgice[cell] = b_fi / ice_step;
}

extern "C" __global__ void cloud_optics_fwd_f64(
    const double* clwp, const double* ciwp, const double* reliq, const double* dgice,
    const double* extliq, const double* ssaliq, const double* asyliq,
    const double* extice, const double* ssaice, const double* asyice,
    double* tau, double* ssa, double* asym,
    int ncell, int nband, int nliq, int nice, int nrgh,
    double liq_offset, double liq_step, double ice_offset, double ice_step) {
    cloud_optics_fwd_impl<double>(clwp, ciwp, reliq, dgice, extliq, ssaliq, asyliq,
                                  extice, ssaice, asyice, tau, ssa, asym,
                                  ncell, nband, nliq, nice, nrgh,
                                  liq_offset, liq_step, ice_offset, ice_step);
}
extern "C" __global__ void cloud_optics_tlm_f32(
    const float* clwp, const float* ciwp, const float* reliq, const float* dgice,
    const float* d_clwp, const float* d_ciwp, const float* d_reliq, const float* d_dgice,
    const float* extliq, const float* ssaliq, const float* asyliq,
    const float* extice, const float* ssaice, const float* asyice,
    float* d_tau, float* d_ssa, float* d_asym,
    int ncell, int nband, int nliq, int nice, int nrgh,
    float liq_offset, float liq_step, float ice_offset, float ice_step) {
    cloud_optics_tlm_impl<float>(clwp, ciwp, reliq, dgice, d_clwp, d_ciwp, d_reliq, d_dgice,
                                 extliq, ssaliq, asyliq, extice, ssaice, asyice,
                                 d_tau, d_ssa, d_asym, ncell, nband, nliq, nice, nrgh,
                                 liq_offset, liq_step, ice_offset, ice_step);
}
extern "C" __global__ void cloud_optics_tlm_f64(
    const double* clwp, const double* ciwp, const double* reliq, const double* dgice,
    const double* d_clwp, const double* d_ciwp, const double* d_reliq, const double* d_dgice,
    const double* extliq, const double* ssaliq, const double* asyliq,
    const double* extice, const double* ssaice, const double* asyice,
    double* d_tau, double* d_ssa, double* d_asym,
    int ncell, int nband, int nliq, int nice, int nrgh,
    double liq_offset, double liq_step, double ice_offset, double ice_step) {
    cloud_optics_tlm_impl<double>(clwp, ciwp, reliq, dgice, d_clwp, d_ciwp, d_reliq, d_dgice,
                                  extliq, ssaliq, asyliq, extice, ssaice, asyice,
                                  d_tau, d_ssa, d_asym, ncell, nband, nliq, nice, nrgh,
                                  liq_offset, liq_step, ice_offset, ice_step);
}
extern "C" __global__ void cloud_optics_adj_f32(
    const float* clwp, const float* ciwp, const float* reliq, const float* dgice,
    const float* extliq, const float* ssaliq, const float* asyliq,
    const float* extice, const float* ssaice, const float* asyice,
    const float* b_tau, const float* b_ssa, const float* b_asym,
    float* b_clwp, float* b_ciwp, float* b_reliq, float* b_dgice,
    int ncell, int nband, int nliq, int nice, int nrgh,
    float liq_offset, float liq_step, float ice_offset, float ice_step) {
    cloud_optics_adj_impl<float>(clwp, ciwp, reliq, dgice, extliq, ssaliq, asyliq,
                                 extice, ssaice, asyice, b_tau, b_ssa, b_asym,
                                 b_clwp, b_ciwp, b_reliq, b_dgice,
                                 ncell, nband, nliq, nice, nrgh,
                                 liq_offset, liq_step, ice_offset, ice_step);
}
extern "C" __global__ void cloud_optics_adj_f64(
    const double* clwp, const double* ciwp, const double* reliq, const double* dgice,
    const double* extliq, const double* ssaliq, const double* asyliq,
    const double* extice, const double* ssaice, const double* asyice,
    const double* b_tau, const double* b_ssa, const double* b_asym,
    double* b_clwp, double* b_ciwp, double* b_reliq, double* b_dgice,
    int ncell, int nband, int nliq, int nice, int nrgh,
    double liq_offset, double liq_step, double ice_offset, double ice_step) {
    cloud_optics_adj_impl<double>(clwp, ciwp, reliq, dgice, extliq, ssaliq, asyliq,
                                  extice, ssaice, asyice, b_tau, b_ssa, b_asym,
                                  b_clwp, b_ciwp, b_reliq, b_dgice,
                                  ncell, nband, nliq, nice, nrgh,
                                  liq_offset, liq_step, ice_offset, ice_step);
}

// -----------------------------------------------------------------------------
// 7. McICA fixed-mask optical property application (FWD / TLM / ADJ -- zero atomics!)
//    Given fixed binary mask(cell, gpt) from rrtmgp_mcica_maxran and gpoint_bands(gpt):
//    tau_sub(cell, gpt) = tau_cld(cell, band) * mask(cell, gpt)
//    ssa_sub(cell, gpt) = ssa_cld(cell, band) * mask(cell, gpt)
//    g_sub(cell, gpt)   = g_cld(cell, band)   * mask(cell, gpt)
// -----------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void mcica_apply_fwd_impl(
    const T* tau_cld, const T* ssa_cld, const T* g_cld,
    const int* gpoint_bands, const unsigned char* mask,
    T* tau_sub, T* ssa_sub, T* g_sub,
    long long n, int ngpt, int nband) {
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;
    const long long cell = idx / ngpt;
    const int gpt = (int)(idx - cell * ngpt);
    const long long bidx = cell * nband + gpoint_bands[gpt];
    const T m = (T)mask[idx];
    tau_sub[idx] = tau_cld[bidx] * m;
    ssa_sub[idx] = ssa_cld[bidx] * m;
    g_sub[idx] = g_cld[bidx] * m;
}

// One thread per cell, loops over gpt = 0..ngpt-1: ZERO ATOMICS!
template <typename T>
__device__ __forceinline__ void mcica_apply_adj_impl(
    const T* b_tau_sub, const T* b_ssa_sub, const T* b_g_sub,
    const int* gpoint_bands, const unsigned char* mask,
    T* b_tau_cld, T* b_ssa_cld, T* b_g_cld,
    int ncell, int ngpt, int nband) {
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncell) return;
    T bt[32], bs[32], bg[32];
    for (int b = 0; b < nband; ++b) {
        bt[b] = (T)0; bs[b] = (T)0; bg[b] = (T)0;
    }
    const long long base = (long long)cell * ngpt;
    for (int g = 0; g < ngpt; ++g) {
        const long long idx = base + g;
        if (mask[idx]) {
            const int b = gpoint_bands[g];
            bt[b] += b_tau_sub[idx];
            bs[b] += b_ssa_sub[idx];
            bg[b] += b_g_sub[idx];
        }
    }
    const long long bbase = (long long)cell * nband;
    for (int b = 0; b < nband; ++b) {
        b_tau_cld[bbase + b] = bt[b];
        b_ssa_cld[bbase + b] = bs[b];
        b_g_cld[bbase + b] = bg[b];
    }
}

extern "C" __global__ void mcica_apply_fwd_f32(
    const float* tau_cld, const float* ssa_cld, const float* g_cld,
    const int* gpoint_bands, const unsigned char* mask,
    float* tau_sub, float* ssa_sub, float* g_sub,
    long long n, int ngpt, int nband) {
    mcica_apply_fwd_impl<float>(tau_cld, ssa_cld, g_cld, gpoint_bands, mask,
                                tau_sub, ssa_sub, g_sub, n, ngpt, nband);
}
extern "C" __global__ void mcica_apply_fwd_f64(
    const double* tau_cld, const double* ssa_cld, const double* g_cld,
    const int* gpoint_bands, const unsigned char* mask,
    double* tau_sub, double* ssa_sub, double* g_sub,
    long long n, int ngpt, int nband) {
    mcica_apply_fwd_impl<double>(tau_cld, ssa_cld, g_cld, gpoint_bands, mask,
                                 tau_sub, ssa_sub, g_sub, n, ngpt, nband);
}
extern "C" __global__ void mcica_apply_adj_f32(
    const float* b_tau_sub, const float* b_ssa_sub, const float* b_g_sub,
    const int* gpoint_bands, const unsigned char* mask,
    float* b_tau_cld, float* b_ssa_cld, float* b_g_cld,
    int ncell, int ngpt, int nband) {
    mcica_apply_adj_impl<float>(b_tau_sub, b_ssa_sub, b_g_sub, gpoint_bands, mask,
                                b_tau_cld, b_ssa_cld, b_g_cld, ncell, ngpt, nband);
}
extern "C" __global__ void mcica_apply_adj_f64(
    const double* b_tau_sub, const double* b_ssa_sub, const double* b_g_sub,
    const int* gpoint_bands, const unsigned char* mask,
    double* b_tau_cld, double* b_ssa_cld, double* b_g_cld,
    int ncell, int ngpt, int nband) {
    mcica_apply_adj_impl<double>(b_tau_sub, b_ssa_sub, b_g_sub, gpoint_bands, mask,
                                 b_tau_cld, b_ssa_cld, b_g_cld, ncell, ngpt, nband);
}
"""


# =============================================================================
# CUDA MODULE 2: rrtmgp_gas_optics (FWD f64 / TLM / ADJ -- zero atomics!)
# =============================================================================

_CUDA_GAS_OPTICS_SRC = r"""

template <typename T> __device__ __forceinline__ T g_abs(T x);
template <> __device__ __forceinline__ float g_abs<float>(float x) { return fabsf(x); }
template <> __device__ __forceinline__ double g_abs<double>(double x) { return fabs(x); }

template <typename T> __device__ __forceinline__ T g_trunc(T x);
template <> __device__ __forceinline__ float g_trunc<float>(float x) { return truncf(x); }
template <> __device__ __forceinline__ double g_trunc<double>(double x) { return trunc(x); }

template <typename T> __device__ __forceinline__ T g_max(T a, T b) { return a > b ? a : b; }

__device__ __forceinline__ int km_idx(
    int jt, int je, int jp, int g, int neta, int npressk, int ngpt) {
    return (((jt * neta + je) * npressk + jp) * ngpt + g);
}
__device__ __forceinline__ int k2_idx(int jt, int je, int k, int neta, int nk) {
    return ((jt * neta + je) * nk + k);
}

// Assemble plev_bar(ncol, nlay+1) from signed dp_bar(ncol, nlay) with ZERO atomics!
template <typename T>
__device__ __forceinline__ void assemble_plev_bar_impl(
    const T* dp_signed_bar, T* plev_bar, int ncol, int nlay) {
    const int tid = blockDim.x * blockIdx.x + threadIdx.x;
    const int nlev = nlay + 1;
    if (tid >= ncol * nlev) return;
    const int col = tid / nlev;
    const int lev = tid - col * nlev;
    T acc = (T)0;
    if (lev > 0) acc += dp_signed_bar[col * nlay + (lev - 1)];
    if (lev < nlay) acc -= dp_signed_bar[col * nlay + lev];
    plev_bar[tid] = acc;
}

extern "C" __global__ void assemble_plev_bar_f32(
    const float* dp_signed_bar, float* plev_bar, int ncol, int nlay) {
    assemble_plev_bar_impl<float>(dp_signed_bar, plev_bar, ncol, nlay);
}
extern "C" __global__ void assemble_plev_bar_f64(
    const double* dp_signed_bar, double* plev_bar, int ncol, int nlay) {
    assemble_plev_bar_impl<double>(dp_signed_bar, plev_bar, ncol, nlay);
}

// FWD (FP64) -- one block per cell, blockDim.x = 64
template <typename T>
__device__ __forceinline__ void gas_optics_fwd_impl(
    const T* play, const T* plev, const T* tlay,
    const T* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const T* ftemp_meta, const T* fpress_meta,
    const T* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const T* kmajor,
    const T* kminor_lower, const T* kminor_upper,
    const int* minor_limits_lower, const int* minor_limits_upper,
    const unsigned char* density_lower, const unsigned char* density_upper,
    const unsigned char* complement_lower, const unsigned char* complement_upper,
    const int* idx_minor_lower, const int* idx_minor_upper,
    const int* idx_scaling_lower, const int* idx_scaling_upper,
    const int* kminor_start_lower, const int* kminor_start_upper,
    const int* minor_gpt_start_lower, const int* minor_gpt_list_lower,
    const int* minor_gpt_start_upper, const int* minor_gpt_list_upper,
    const T* rayleigh,
    T* tau, T* ssa,
    int ncol, int nlay, int ngas, int nflav, int ngpt,
    int ntemp, int npres, int neta,
    int nk_lower, int nk_upper, int idx_h2o, int is_sw,
    int nminor_lower, int nminor_upper) {
    const int cell = blockIdx.x;
    if (cell >= ncol * nlay) return;
    const int col = cell / nlay;
    const int lay = cell - col * nlay;
    extern __shared__ unsigned char smem_raw[];
    T* s_scaling = reinterpret_cast<T*>(smem_raw);

    const int npressk = npres + 1;
    const T avogad = (T)6.02214076e23;
    const T m_dry = (T)0.028964;
    const T m_h2o = (T)0.018016;
    const T grav = (T)9.80665;
    const T flt_min = (T)1.17549435e-38;

    const T p = play[cell];
    const T t = tlay[cell];
    const T h2o_vmr = vmr[cell * (ngas + 1) + idx_h2o];
    const T fact_dry = (T)1 / ((T)1 + h2o_vmr);
    const T m_air = (m_dry + m_h2o * h2o_vmr) * fact_dry;
    const T dp = g_abs(plev[col * (nlay + 1) + lay + 1] - plev[col * (nlay + 1) + lay]);
    const T col_dry = dp * avogad * fact_dry / ((T)10000 * m_air * grav);
    const int iatm = iatm_meta[cell];
    const int jt = jt_meta[cell];
    const int jp = jp_meta[cell];
    const T ftemp = ftemp_meta[cell];
    const T fpress = fpress_meta[cell];

    const int nk = iatm == 0 ? nk_lower : nk_upper;
    const T* kminor = iatm == 0 ? kminor_lower : kminor_upper;
    const int* limits = iatm == 0 ? minor_limits_lower : minor_limits_upper;
    const unsigned char* density = iatm == 0 ? density_lower : density_upper;
    const unsigned char* complement = iatm == 0 ? complement_lower : complement_upper;
    const int* idx_minor = iatm == 0 ? idx_minor_lower : idx_minor_upper;
    const int* idx_scaling = iatm == 0 ? idx_scaling_lower : idx_scaling_upper;
    const int* starts = iatm == 0 ? kminor_start_lower : kminor_start_upper;
    const int* mstart = iatm == 0 ? minor_gpt_start_lower : minor_gpt_start_upper;
    const int* mlist = iatm == 0 ? minor_gpt_list_lower : minor_gpt_list_upper;
    const int nminor = iatm == 0 ? nminor_lower : nminor_upper;

    for (int mm = threadIdx.x; mm < nminor; mm += blockDim.x) {
        const int im = idx_minor[mm];
        T scaling = (im == 0) ? col_dry : vmr[cell * (ngas + 1) + im] * col_dry;
        if (density[mm]) {
            scaling *= (T)0.01 * p / t;
            const int iscale = idx_scaling[mm];
            if (iscale > 0) {
                const T special = vmr[cell * (ngas + 1) + iscale] / ((T)1 + h2o_vmr);
                scaling *= complement[mm] ? ((T)1 - special) : special;
            }
        }
        s_scaling[mm] = scaling;
    }
    __syncthreads();

    for (int gpt = threadIdx.x; gpt < ngpt; gpt += blockDim.x) {
        const int iflav = gpoint_flavor[iatm * ngpt + gpt];
        const int gas1 = flavor[iflav * 2];
        const int gas2 = flavor[iflav * 2 + 1];
        int je[2];
        T fm[2][2];
        T cmix[2];
        T tau_abs = (T)0;
        for (int itemp = 0; itemp < 2; ++itemp) {
            const int jtr = jt + itemp;
            const T ref1 = vmr_ref[(iatm * (ngas + 1) + gas1) * ntemp + jtr];
            const T ref2 = vmr_ref[(iatm * (ngas + 1) + gas2) * ntemp + jtr];
            const T ratio = ref1 / ref2;
            const T col1 = (gas1 == 0) ? col_dry : vmr[cell * (ngas + 1) + gas1] * col_dry;
            const T col2 = (gas2 == 0) ? col_dry : vmr[cell * (ngas + 1) + gas2] * col_dry;
            cmix[itemp] = col1 + ratio * col2;
            const T eta = cmix[itemp] > (T)2 * flt_min ? col1 / cmix[itemp] : (T)0.5;
            const T loceta = eta * (T)(neta - 1);
            je[itemp] = min((int)loceta, neta - 2);
            const T feta = loceta - g_trunc(loceta);
            const T wt = itemp == 0 ? ((T)1 - ftemp) : ftemp;
            fm[0][itemp] = ((T)1 - feta) * wt;
            fm[1][itemp] = feta * wt;
            const T w00 = ((T)1 - fpress) * fm[0][itemp];
            const T w10 = ((T)1 - fpress) * fm[1][itemp];
            const T w01 = fpress * fm[0][itemp];
            const T w11 = fpress * fm[1][itemp];
            tau_abs += cmix[itemp] * (
                w00 * kmajor[km_idx(jtr, je[itemp],     jp,     gpt, neta, npressk, ngpt)]
              + w10 * kmajor[km_idx(jtr, je[itemp] + 1, jp,     gpt, neta, npressk, ngpt)]
              + w01 * kmajor[km_idx(jtr, je[itemp],     jp + 1, gpt, neta, npressk, ngpt)]
              + w11 * kmajor[km_idx(jtr, je[itemp] + 1, jp + 1, gpt, neta, npressk, ngpt)]);
        }
        const int q_end = mstart[gpt + 1];
        for (int q = mstart[gpt]; q < q_end; ++q) {
            const int m = mlist[q];
            const int gs = limits[m * 2];
            const T scaling = s_scaling[m];
            const int kk = starts[m] + (gpt - gs);
            const T kval =
                fm[0][0] * kminor[k2_idx(jt,     je[0],     kk, neta, nk)]
              + fm[1][0] * kminor[k2_idx(jt,     je[0] + 1, kk, neta, nk)]
              + fm[0][1] * kminor[k2_idx(jt + 1, je[1],     kk, neta, nk)]
              + fm[1][1] * kminor[k2_idx(jt + 1, je[1] + 1, kk, neta, nk)];
            tau_abs += scaling * kval;
        }
        const int out = cell * ngpt + gpt;
        if (is_sw) {
            const T* kr = rayleigh + iatm * ntemp * neta * ngpt;
            const T ray_k =
                fm[0][0] * kr[(jt     * neta + je[0])     * ngpt + gpt]
              + fm[1][0] * kr[(jt     * neta + je[0] + 1) * ngpt + gpt]
              + fm[0][1] * kr[((jt+1) * neta + je[1])     * ngpt + gpt]
              + fm[1][1] * kr[((jt+1) * neta + je[1] + 1) * ngpt + gpt];
            const T tau_ray = ray_k * col_dry * ((T)1 + h2o_vmr);
            const T total = tau_abs + tau_ray;
            tau[out] = total;
            ssa[out] = tau_ray / g_max((T)3 * flt_min, total);
        } else {
            tau[out] = tau_abs;
        }
    }
}

// TLM -- one block per cell, blockDim.x = 64
template <typename T>
__device__ __forceinline__ void gas_optics_tlm_impl(
    const T* play, const T* plev, const T* tlay,
    const T* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const T* ftemp_meta, const T* fpress_meta,
    const T* d_play, const T* d_plev, const T* d_tlay,
    const T* d_vmr, const T* d_ftemp_meta, const T* d_fpress_meta,
    const T* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const T* kmajor,
    const T* kminor_lower, const T* kminor_upper,
    const int* minor_limits_lower, const int* minor_limits_upper,
    const unsigned char* density_lower, const unsigned char* density_upper,
    const unsigned char* complement_lower, const unsigned char* complement_upper,
    const int* idx_minor_lower, const int* idx_minor_upper,
    const int* idx_scaling_lower, const int* idx_scaling_upper,
    const int* kminor_start_lower, const int* kminor_start_upper,
    const int* minor_gpt_start_lower, const int* minor_gpt_list_lower,
    const int* minor_gpt_start_upper, const int* minor_gpt_list_upper,
    const T* rayleigh,
    T* d_tau, T* d_ssa,
    int ncol, int nlay, int ngas, int nflav, int ngpt,
    int ntemp, int npres, int neta,
    int nk_lower, int nk_upper, int idx_h2o, int is_sw,
    int nminor_lower, int nminor_upper) {
    const int cell = blockIdx.x;
    if (cell >= ncol * nlay) return;
    const int col = cell / nlay;
    const int lay = cell - col * nlay;
    const int nminor_max = max(nminor_lower, nminor_upper);
    extern __shared__ unsigned char smem_raw[];
    T* s_scaling = reinterpret_cast<T*>(smem_raw);
    T* s_d_scaling = s_scaling + nminor_max;

    const int npressk = npres + 1;
    const T avogad = (T)6.02214076e23;
    const T m_dry = (T)0.028964;
    const T m_h2o = (T)0.018016;
    const T grav = (T)9.80665;
    const T flt_min = (T)1.17549435e-38;

    const T p = play[cell], dp_in = d_play[cell];
    const T t = tlay[cell], dt_in = d_tlay[cell];
    const T h2o_vmr = vmr[cell * (ngas + 1) + idx_h2o];
    const T d_h2o = d_vmr[cell * (ngas + 1) + idx_h2o];
    const T fact_dry = (T)1 / ((T)1 + h2o_vmr);
    const T d_fact_dry = -fact_dry * fact_dry * d_h2o;
    const T m_air = (m_dry + m_h2o * h2o_vmr) * fact_dry;
    const T d_m_air = (m_h2o * d_h2o) * fact_dry + (m_dry + m_h2o * h2o_vmr) * d_fact_dry;
    const T diff_p = plev[col * (nlay + 1) + lay + 1] - plev[col * (nlay + 1) + lay];
    const T d_diff_p = d_plev[col * (nlay + 1) + lay + 1] - d_plev[col * (nlay + 1) + lay];
    const T dp = g_abs(diff_p);
    const T d_dp = (diff_p >= (T)0 ? (T)1 : (T)-1) * d_diff_p;
    const T denom_c = (T)10000 * m_air * grav;
    const T col_dry = dp * avogad * fact_dry / denom_c;
    const T d_col_dry = (d_dp * avogad * fact_dry + dp * avogad * d_fact_dry) / denom_c
                      - col_dry * (d_m_air / m_air);

    const int iatm = iatm_meta[cell];
    const int jt = jt_meta[cell];
    const int jp = jp_meta[cell];
    const T ftemp = ftemp_meta[cell], d_ftemp = d_ftemp_meta[cell];
    const T fpress = fpress_meta[cell], d_fpress = d_fpress_meta[cell];

    const int nk = iatm == 0 ? nk_lower : nk_upper;
    const T* kminor = iatm == 0 ? kminor_lower : kminor_upper;
    const int* limits = iatm == 0 ? minor_limits_lower : minor_limits_upper;
    const unsigned char* density = iatm == 0 ? density_lower : density_upper;
    const unsigned char* complement = iatm == 0 ? complement_lower : complement_upper;
    const int* idx_minor = iatm == 0 ? idx_minor_lower : idx_minor_upper;
    const int* idx_scaling = iatm == 0 ? idx_scaling_lower : idx_scaling_upper;
    const int* starts = iatm == 0 ? kminor_start_lower : kminor_start_upper;
    const int* mstart = iatm == 0 ? minor_gpt_start_lower : minor_gpt_start_upper;
    const int* mlist = iatm == 0 ? minor_gpt_list_lower : minor_gpt_list_upper;
    const int nminor = iatm == 0 ? nminor_lower : nminor_upper;

    for (int mm = threadIdx.x; mm < nminor; mm += blockDim.x) {
        const int im = idx_minor[mm];
        T scaling, d_scaling;
        if (im == 0) {
            scaling = col_dry;
            d_scaling = d_col_dry;
        } else {
            const T vm = vmr[cell * (ngas + 1) + im];
            const T d_vm = d_vmr[cell * (ngas + 1) + im];
            scaling = vm * col_dry;
            d_scaling = d_vm * col_dry + vm * d_col_dry;
        }
        if (density[mm]) {
            const T rho = (T)0.01 * p / t;
            const T d_rho = (T)0.01 * (dp_in * t - p * dt_in) / (t * t);
            d_scaling = d_scaling * rho + scaling * d_rho;
            scaling = scaling * rho;
            const int iscale = idx_scaling[mm];
            if (iscale > 0) {
                const T vs = vmr[cell * (ngas + 1) + iscale];
                const T d_vs = d_vmr[cell * (ngas + 1) + iscale];
                const T special = vs * fact_dry;
                const T d_special = d_vs * fact_dry + vs * d_fact_dry;
                const T cf = complement[mm] ? ((T)1 - special) : special;
                const T d_cf = complement[mm] ? (-d_special) : d_special;
                d_scaling = d_scaling * cf + scaling * d_cf;
                scaling = scaling * cf;
            }
        }
        s_scaling[mm] = scaling;
        s_d_scaling[mm] = d_scaling;
    }
    __syncthreads();

    for (int gpt = threadIdx.x; gpt < ngpt; gpt += blockDim.x) {
        const int iflav = gpoint_flavor[iatm * ngpt + gpt];
        const int gas1 = flavor[iflav * 2];
        const int gas2 = flavor[iflav * 2 + 1];
        int je[2];
        T fm[2][2], d_fm[2][2];
        T tau_abs = (T)0, d_tau_abs = (T)0;
        for (int itemp = 0; itemp < 2; ++itemp) {
            const int jtr = jt + itemp;
            const T ref1 = vmr_ref[(iatm * (ngas + 1) + gas1) * ntemp + jtr];
            const T ref2 = vmr_ref[(iatm * (ngas + 1) + gas2) * ntemp + jtr];
            const T ratio = ref1 / ref2;
            const T col1 = (gas1 == 0) ? col_dry : vmr[cell * (ngas + 1) + gas1] * col_dry;
            const T d_col1 = (gas1 == 0) ? d_col_dry
                : (d_vmr[cell * (ngas + 1) + gas1] * col_dry + vmr[cell * (ngas + 1) + gas1] * d_col_dry);
            const T col2 = (gas2 == 0) ? col_dry : vmr[cell * (ngas + 1) + gas2] * col_dry;
            const T d_col2 = (gas2 == 0) ? d_col_dry
                : (d_vmr[cell * (ngas + 1) + gas2] * col_dry + vmr[cell * (ngas + 1) + gas2] * d_col_dry);
            const T cm = col1 + ratio * col2;
            const T d_cm = d_col1 + ratio * d_col2;
            T eta = (T)0.5, d_eta = (T)0;
            if (cm > (T)2 * flt_min) {
                eta = col1 / cm;
                d_eta = (d_col1 - eta * d_cm) / cm;
            }
            const T loceta = eta * (T)(neta - 1);
            je[itemp] = min((int)loceta, neta - 2);
            const T feta = loceta - g_trunc(loceta);
            const T d_feta = d_eta * (T)(neta - 1);
            const T wt = itemp == 0 ? ((T)1 - ftemp) : ftemp;
            const T d_wt = itemp == 0 ? (-d_ftemp) : d_ftemp;
            fm[0][itemp] = ((T)1 - feta) * wt;
            d_fm[0][itemp] = (-d_feta) * wt + ((T)1 - feta) * d_wt;
            fm[1][itemp] = feta * wt;
            d_fm[1][itemp] = d_feta * wt + feta * d_wt;

            const T K00 = kmajor[km_idx(jtr, je[itemp],     jp,     gpt, neta, npressk, ngpt)];
            const T K10 = kmajor[km_idx(jtr, je[itemp] + 1, jp,     gpt, neta, npressk, ngpt)];
            const T K01 = kmajor[km_idx(jtr, je[itemp],     jp + 1, gpt, neta, npressk, ngpt)];
            const T K11 = kmajor[km_idx(jtr, je[itemp] + 1, jp + 1, gpt, neta, npressk, ngpt)];
            const T p0 = fm[0][itemp] * K00 + fm[1][itemp] * K10;
            const T dp0 = d_fm[0][itemp] * K00 + d_fm[1][itemp] * K10;
            const T p1 = fm[0][itemp] * K01 + fm[1][itemp] * K11;
            const T dp1 = d_fm[0][itemp] * K01 + d_fm[1][itemp] * K11;
            const T km_val = ((T)1 - fpress) * p0 + fpress * p1;
            const T d_km_val = (-d_fpress) * p0 + ((T)1 - fpress) * dp0 + d_fpress * p1 + fpress * dp1;
            tau_abs += cm * km_val;
            d_tau_abs += d_cm * km_val + cm * d_km_val;
        }
        const int q_end = mstart[gpt + 1];
        for (int q = mstart[gpt]; q < q_end; ++q) {
            const int m = mlist[q];
            const int gs = limits[m * 2];
            const int kk = starts[m] + (gpt - gs);
            const T k00 = kminor[k2_idx(jt,     je[0],     kk, neta, nk)];
            const T k10 = kminor[k2_idx(jt,     je[0] + 1, kk, neta, nk)];
            const T k01 = kminor[k2_idx(jt + 1, je[1],     kk, neta, nk)];
            const T k11 = kminor[k2_idx(jt + 1, je[1] + 1, kk, neta, nk)];
            const T kval = fm[0][0] * k00 + fm[1][0] * k10 + fm[0][1] * k01 + fm[1][1] * k11;
            const T d_kval = d_fm[0][0] * k00 + d_fm[1][0] * k10 + d_fm[0][1] * k01 + d_fm[1][1] * k11;
            tau_abs += s_scaling[m] * kval;
            d_tau_abs += s_d_scaling[m] * kval + s_scaling[m] * d_kval;
        }
        const int out = cell * ngpt + gpt;
        if (is_sw) {
            const T* kr = rayleigh + iatm * ntemp * neta * ngpt;
            const T r00 = kr[(jt     * neta + je[0])     * ngpt + gpt];
            const T r10 = kr[(jt     * neta + je[0] + 1) * ngpt + gpt];
            const T r01 = kr[((jt+1) * neta + je[1])     * ngpt + gpt];
            const T r11 = kr[((jt+1) * neta + je[1] + 1) * ngpt + gpt];
            const T ray_k = fm[0][0] * r00 + fm[1][0] * r10 + fm[0][1] * r01 + fm[1][1] * r11;
            const T d_ray_k = d_fm[0][0] * r00 + d_fm[1][0] * r10 + d_fm[0][1] * r01 + d_fm[1][1] * r11;
            const T op_h2o = (T)1 + h2o_vmr;
            const T tau_ray = ray_k * col_dry * op_h2o;
            const T d_tau_ray = d_ray_k * col_dry * op_h2o + ray_k * d_col_dry * op_h2o + ray_k * col_dry * d_h2o;
            const T total = tau_abs + tau_ray;
            const T d_total = d_tau_abs + d_tau_ray;
            d_tau[out] = d_total;
            const T floor_v = (T)3 * flt_min;
            if (total > floor_v) {
                d_ssa[out] = (d_tau_ray * total - tau_ray * d_total) / (total * total);
            } else {
                d_ssa[out] = d_tau_ray / floor_v;
            }
        } else {
            d_tau[out] = d_tau_abs;
        }
    }
}

// ADJ -- one thread per cell, loops over gpt = 0..ngpt-1: ZERO ATOMICS, deterministic!
#define GAS_MAX_NMINOR 96
#define GAS_MAX_NSLOT 32

template <typename T>
__device__ __forceinline__ void gas_optics_adj_impl(
    const T* play, const T* plev, const T* tlay,
    const T* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const T* ftemp_meta, const T* fpress_meta,
    const T* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const T* kmajor,
    const T* kminor_lower, const T* kminor_upper,
    const int* minor_limits_lower, const int* minor_limits_upper,
    const unsigned char* density_lower, const unsigned char* density_upper,
    const unsigned char* complement_lower, const unsigned char* complement_upper,
    const int* idx_minor_lower, const int* idx_minor_upper,
    const int* idx_scaling_lower, const int* idx_scaling_upper,
    const int* kminor_start_lower, const int* kminor_start_upper,
    const int* minor_gpt_start_lower, const int* minor_gpt_list_lower,
    const int* minor_gpt_start_upper, const int* minor_gpt_list_upper,
    const T* rayleigh,
    const T* b_tau, const T* b_ssa,
    T* b_play, T* b_dp_signed, T* b_tlay, T* b_vmr,
    T* b_ftemp, T* b_fpress,
    int ncol, int nlay, int ngas, int nflav, int ngpt,
    int ntemp, int npres, int neta,
    int nk_lower, int nk_upper, int idx_h2o, int is_sw,
    int nminor_lower, int nminor_upper) {
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncol * nlay) return;
    const int col = cell / nlay;
    const int lay = cell - col * nlay;
    const int nslot = ngas + 1;
    const int npressk = npres + 1;
    const T avogad = (T)6.02214076e23;
    const T m_dry = (T)0.028964;
    const T m_h2o = (T)0.018016;
    const T grav = (T)9.80665;
    const T flt_min = (T)1.17549435e-38;

    const T p = play[cell];
    const T t = tlay[cell];
    const T* vmr_row = vmr + (long long)cell * nslot;
    const T h2o_vmr = vmr_row[idx_h2o];
    const T fact_dry = (T)1 / ((T)1 + h2o_vmr);
    const T m_air = (m_dry + m_h2o * h2o_vmr) * fact_dry;
    const T diff_p = plev[col * (nlay + 1) + lay + 1] - plev[col * (nlay + 1) + lay];
    const T dp = g_abs(diff_p);
    const T sgn_dp = diff_p >= (T)0 ? (T)1 : (T)-1;
    const T denom_c = (T)10000 * m_air * grav;
    const T col_dry = dp * avogad * fact_dry / denom_c;

    const int iatm = iatm_meta[cell];
    const int jt = jt_meta[cell];
    const int jp = jp_meta[cell];
    const T ftemp = ftemp_meta[cell];
    const T fpress = fpress_meta[cell];

    const int nk = iatm == 0 ? nk_lower : nk_upper;
    const T* kminor = iatm == 0 ? kminor_lower : kminor_upper;
    const int* limits = iatm == 0 ? minor_limits_lower : minor_limits_upper;
    const unsigned char* density = iatm == 0 ? density_lower : density_upper;
    const unsigned char* complement = iatm == 0 ? complement_lower : complement_upper;
    const int* idx_minor = iatm == 0 ? idx_minor_lower : idx_minor_upper;
    const int* idx_scaling = iatm == 0 ? idx_scaling_lower : idx_scaling_upper;
    const int* starts = iatm == 0 ? kminor_start_lower : kminor_start_upper;
    const int* mstart = iatm == 0 ? minor_gpt_start_lower : minor_gpt_start_upper;
    const int* mlist = iatm == 0 ? minor_gpt_list_lower : minor_gpt_list_upper;
    const int nminor = iatm == 0 ? nminor_lower : nminor_upper;

    T s_scaling[GAS_MAX_NMINOR];
    T s_scaling_bar[GAS_MAX_NMINOR];
    for (int mm = 0; mm < nminor; ++mm) {
        const int im = idx_minor[mm];
        T scaling = (im == 0) ? col_dry : vmr_row[im] * col_dry;
        if (density[mm]) {
            scaling *= (T)0.01 * p / t;
            const int iscale = idx_scaling[mm];
            if (iscale > 0) {
                const T special = vmr_row[iscale] * fact_dry;
                scaling *= complement[mm] ? ((T)1 - special) : special;
            }
        }
        s_scaling[mm] = scaling;
        s_scaling_bar[mm] = (T)0;
    }

    T vmr_bar_loc[GAS_MAX_NSLOT];
    for (int s = 0; s < nslot; ++s) vmr_bar_loc[s] = (T)0;
    T col_dry_bar = (T)0;
    T h2o_bar = (T)0;
    T ftemp_bar = (T)0;
    T fpress_bar = (T)0;

    const long long out_base = (long long)cell * ngpt;
    const T* kr = is_sw ? (rayleigh + iatm * ntemp * neta * ngpt) : nullptr;
    const T floor_v = (T)3 * flt_min;

    for (int gpt = 0; gpt < ngpt; ++gpt) {
        const long long out = out_base + gpt;
        const T bt = b_tau[out];
        const T bs = is_sw ? b_ssa[out] : (T)0;
        if (bt == (T)0 && bs == (T)0) continue;

        const int iflav = gpoint_flavor[iatm * ngpt + gpt];
        const int gas1 = flavor[iflav * 2];
        const int gas2 = flavor[iflav * 2 + 1];
        int je[2];
        T fm[2][2];
        T cmix[2], eta_arr[2], feta_arr[2], ratio_arr[2], km_val_arr[2];
        T K00_a[2], K10_a[2], K01_a[2], K11_a[2];
        T tau_abs = (T)0;

        for (int itemp = 0; itemp < 2; ++itemp) {
            const int jtr = jt + itemp;
            const T ref1 = vmr_ref[(iatm * nslot + gas1) * ntemp + jtr];
            const T ref2 = vmr_ref[(iatm * nslot + gas2) * ntemp + jtr];
            const T ratio = ref1 / ref2;
            ratio_arr[itemp] = ratio;
            const T col1 = (gas1 == 0) ? col_dry : vmr_row[gas1] * col_dry;
            const T col2 = (gas2 == 0) ? col_dry : vmr_row[gas2] * col_dry;
            cmix[itemp] = col1 + ratio * col2;
            const T eta = cmix[itemp] > (T)2 * flt_min ? col1 / cmix[itemp] : (T)0.5;
            eta_arr[itemp] = eta;
            const T loceta = eta * (T)(neta - 1);
            je[itemp] = min((int)loceta, neta - 2);
            const T feta = loceta - g_trunc(loceta);
            feta_arr[itemp] = feta;
            const T wt = itemp == 0 ? ((T)1 - ftemp) : ftemp;
            fm[0][itemp] = ((T)1 - feta) * wt;
            fm[1][itemp] = feta * wt;

            const T K00 = kmajor[km_idx(jtr, je[itemp],     jp,     gpt, neta, npressk, ngpt)];
            const T K10 = kmajor[km_idx(jtr, je[itemp] + 1, jp,     gpt, neta, npressk, ngpt)];
            const T K01 = kmajor[km_idx(jtr, je[itemp],     jp + 1, gpt, neta, npressk, ngpt)];
            const T K11 = kmajor[km_idx(jtr, je[itemp] + 1, jp + 1, gpt, neta, npressk, ngpt)];
            K00_a[itemp] = K00; K10_a[itemp] = K10; K01_a[itemp] = K01; K11_a[itemp] = K11;
            const T p0 = fm[0][itemp] * K00 + fm[1][itemp] * K10;
            const T p1 = fm[0][itemp] * K01 + fm[1][itemp] * K11;
            km_val_arr[itemp] = ((T)1 - fpress) * p0 + fpress * p1;
            tau_abs += cmix[itemp] * km_val_arr[itemp];
        }

        const int q_start = mstart[gpt];
        const int q_end = mstart[gpt + 1];
        if (is_sw) {
            for (int q = q_start; q < q_end; ++q) {
                const int m = mlist[q];
                const int kk = starts[m] + (gpt - limits[m * 2]);
                const T kval =
                    fm[0][0] * kminor[k2_idx(jt,     je[0],     kk, neta, nk)]
                  + fm[1][0] * kminor[k2_idx(jt,     je[0] + 1, kk, neta, nk)]
                  + fm[0][1] * kminor[k2_idx(jt + 1, je[1],     kk, neta, nk)]
                  + fm[1][1] * kminor[k2_idx(jt + 1, je[1] + 1, kk, neta, nk)];
                tau_abs += s_scaling[m] * kval;
            }
        }

        T fm_bar[2][2] = {{(T)0, (T)0}, {(T)0, (T)0}};
        T tau_abs_bar = (T)0;

        if (is_sw) {
            const T r00 = kr[(jt     * neta + je[0])     * ngpt + gpt];
            const T r10 = kr[(jt     * neta + je[0] + 1) * ngpt + gpt];
            const T r01 = kr[((jt+1) * neta + je[1])     * ngpt + gpt];
            const T r11 = kr[((jt+1) * neta + je[1] + 1) * ngpt + gpt];
            const T ray_k = fm[0][0] * r00 + fm[1][0] * r10 + fm[0][1] * r01 + fm[1][1] * r11;
            const T op_h2o = (T)1 + h2o_vmr;
            const T tau_ray = ray_k * col_dry * op_h2o;
            const T total = tau_abs + tau_ray;

            T tau_ray_bar = bt;
            tau_abs_bar = bt;
            if (total > floor_v) {
                tau_ray_bar += bs / total;
                const T b_tot = -bs * tau_ray / (total * total);
                tau_abs_bar += b_tot;
                tau_ray_bar += b_tot;
            } else {
                tau_ray_bar += bs / floor_v;
            }
            const T ray_k_bar = tau_ray_bar * col_dry * op_h2o;
            col_dry_bar += tau_ray_bar * ray_k * op_h2o;
            h2o_bar += tau_ray_bar * ray_k * col_dry;
            fm_bar[0][0] += ray_k_bar * r00;
            fm_bar[1][0] += ray_k_bar * r10;
            fm_bar[0][1] += ray_k_bar * r01;
            fm_bar[1][1] += ray_k_bar * r11;
        } else {
            tau_abs_bar = bt;
        }

        for (int q = q_start; q < q_end; ++q) {
            const int m = mlist[q];
            const int kk = starts[m] + (gpt - limits[m * 2]);
            const T k00 = kminor[k2_idx(jt,     je[0],     kk, neta, nk)];
            const T k10 = kminor[k2_idx(jt,     je[0] + 1, kk, neta, nk)];
            const T k01 = kminor[k2_idx(jt + 1, je[1],     kk, neta, nk)];
            const T k11 = kminor[k2_idx(jt + 1, je[1] + 1, kk, neta, nk)];
            const T kval = fm[0][0] * k00 + fm[1][0] * k10 + fm[0][1] * k01 + fm[1][1] * k11;
            s_scaling_bar[m] += tau_abs_bar * kval;
            const T kv_bar = tau_abs_bar * s_scaling[m];
            fm_bar[0][0] += kv_bar * k00;
            fm_bar[1][0] += kv_bar * k10;
            fm_bar[0][1] += kv_bar * k01;
            fm_bar[1][1] += kv_bar * k11;
        }

        for (int itemp = 0; itemp < 2; ++itemp) {
            const T K00 = K00_a[itemp], K10 = K10_a[itemp], K01 = K01_a[itemp], K11 = K11_a[itemp];
            const T p0 = fm[0][itemp] * K00 + fm[1][itemp] * K10;
            const T p1 = fm[0][itemp] * K01 + fm[1][itemp] * K11;
            T cm_bar = tau_abs_bar * km_val_arr[itemp];
            const T km_bar = tau_abs_bar * cmix[itemp];
            fpress_bar += km_bar * (p1 - p0);
            fm_bar[0][itemp] += km_bar * (((T)1 - fpress) * K00 + fpress * K01);
            fm_bar[1][itemp] += km_bar * (((T)1 - fpress) * K10 + fpress * K11);

            const T feta = feta_arr[itemp];
            const T wt = itemp == 0 ? ((T)1 - ftemp) : ftemp;
            const T feta_bar = (fm_bar[1][itemp] - fm_bar[0][itemp]) * wt;
            const T wt_bar = fm_bar[0][itemp] * ((T)1 - feta) + fm_bar[1][itemp] * feta;
            ftemp_bar += itemp == 0 ? (-wt_bar) : wt_bar;
            const T eta_bar = feta_bar * (T)(neta - 1);

            T col1_bar = (T)0;
            if (cmix[itemp] > (T)2 * flt_min) {
                col1_bar += eta_bar / cmix[itemp];
                cm_bar += eta_bar * (-eta_arr[itemp] / cmix[itemp]);
            }
            col1_bar += cm_bar;
            const T col2_bar = cm_bar * ratio_arr[itemp];
            if (gas1 == 0) {
                col_dry_bar += col1_bar;
            } else {
                vmr_bar_loc[gas1] += col1_bar * col_dry;
                col_dry_bar += col1_bar * vmr_row[gas1];
            }
            if (gas2 == 0) {
                col_dry_bar += col2_bar;
            } else {
                vmr_bar_loc[gas2] += col2_bar * col_dry;
                col_dry_bar += col2_bar * vmr_row[gas2];
            }
        }
    }

    T p_bar = (T)0, t_bar = (T)0;
    T fact_dry_bar = (T)0;
    for (int mm = 0; mm < nminor; ++mm) {
        T sb = s_scaling_bar[mm];
        if (sb == (T)0) continue;
        const int im = idx_minor[mm];
        const T s0 = (im == 0) ? col_dry : vmr_row[im] * col_dry;
        if (density[mm]) {
            const T rho = (T)0.01 * p / t;
            const T s1 = s0 * rho;
            const int iscale = idx_scaling[mm];
            T s1_bar;
            if (iscale > 0) {
                const T vs = vmr_row[iscale];
                const T special = vs * fact_dry;
                const T cf = complement[mm] ? ((T)1 - special) : special;
                s1_bar = sb * cf;
                const T cf_bar = sb * s1;
                const T sp_bar = complement[mm] ? (-cf_bar) : cf_bar;
                vmr_bar_loc[iscale] += sp_bar * fact_dry;
                fact_dry_bar += sp_bar * vs;
            } else {
                s1_bar = sb;
            }
            const T rho_bar = s1_bar * s0;
            p_bar += rho_bar * ((T)0.01 / t);
            t_bar += rho_bar * (-(T)0.01 * p / (t * t));
            sb = s1_bar * rho;
        }
        if (im == 0) {
            col_dry_bar += sb;
        } else {
            vmr_bar_loc[im] += sb * col_dry;
            col_dry_bar += sb * vmr_row[im];
        }
    }

    // Unwind col_dry = dp * avogad * fact_dry / (10000 * m_air * grav)
    const T dp_bar = col_dry_bar * (avogad * fact_dry / denom_c);
    fact_dry_bar += col_dry_bar * (dp * avogad / denom_c);
    const T m_air_bar = col_dry_bar * (-col_dry / m_air);
    fact_dry_bar += m_air_bar * (m_dry + m_h2o * h2o_vmr);
    h2o_bar += m_air_bar * (m_h2o * fact_dry);
    h2o_bar += fact_dry_bar * (-fact_dry * fact_dry);
    vmr_bar_loc[idx_h2o] += h2o_bar;

    b_play[cell] = p_bar;
    b_dp_signed[cell] = dp_bar * sgn_dp;
    b_tlay[cell] = t_bar;
    b_ftemp[cell] = ftemp_bar;
    b_fpress[cell] = fpress_bar;
    T* vmr_bar_row = b_vmr + (long long)cell * nslot;
    for (int s = 0; s < nslot; ++s) vmr_bar_row[s] = vmr_bar_loc[s];
}

extern "C" __global__ void gas_optics_fwd_f64(
    const double* play, const double* plev, const double* tlay,
    const double* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const double* ftemp_meta, const double* fpress_meta,
    const double* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const double* kmajor, const double* kminor_lower, const double* kminor_upper,
    const int* minor_limits_lower, const int* minor_limits_upper,
    const unsigned char* density_lower, const unsigned char* density_upper,
    const unsigned char* complement_lower, const unsigned char* complement_upper,
    const int* idx_minor_lower, const int* idx_minor_upper,
    const int* idx_scaling_lower, const int* idx_scaling_upper,
    const int* kminor_start_lower, const int* kminor_start_upper,
    const int* minor_gpt_start_lower, const int* minor_gpt_list_lower,
    const int* minor_gpt_start_upper, const int* minor_gpt_list_upper,
    const double* rayleigh, double* tau, double* ssa,
    int ncol, int nlay, int ngas, int nflav, int ngpt,
    int ntemp, int npres, int neta, int nk_lower, int nk_upper,
    int idx_h2o, int is_sw, int nminor_lower, int nminor_upper) {
    gas_optics_fwd_impl<double>(
        play, plev, tlay, vmr, iatm_meta, jt_meta, jp_meta, ftemp_meta, fpress_meta,
        vmr_ref, flavor, gpoint_flavor, kmajor, kminor_lower, kminor_upper,
        minor_limits_lower, minor_limits_upper, density_lower, density_upper,
        complement_lower, complement_upper, idx_minor_lower, idx_minor_upper,
        idx_scaling_lower, idx_scaling_upper, kminor_start_lower, kminor_start_upper,
        minor_gpt_start_lower, minor_gpt_list_lower, minor_gpt_start_upper, minor_gpt_list_upper,
        rayleigh, tau, ssa, ncol, nlay, ngas, nflav, ngpt, ntemp, npres, neta,
        nk_lower, nk_upper, idx_h2o, is_sw, nminor_lower, nminor_upper);
}

extern "C" __global__ void gas_optics_tlm_f32(
    const float* play, const float* plev, const float* tlay,
    const float* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const float* ftemp_meta, const float* fpress_meta,
    const float* d_play, const float* d_plev, const float* d_tlay,
    const float* d_vmr, const float* d_ftemp_meta, const float* d_fpress_meta,
    const float* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const float* kmajor, const float* kminor_lower, const float* kminor_upper,
    const int* minor_limits_lower, const int* minor_limits_upper,
    const unsigned char* density_lower, const unsigned char* density_upper,
    const unsigned char* complement_lower, const unsigned char* complement_upper,
    const int* idx_minor_lower, const int* idx_minor_upper,
    const int* idx_scaling_lower, const int* idx_scaling_upper,
    const int* kminor_start_lower, const int* kminor_start_upper,
    const int* minor_gpt_start_lower, const int* minor_gpt_list_lower,
    const int* minor_gpt_start_upper, const int* minor_gpt_list_upper,
    const float* rayleigh, float* d_tau, float* d_ssa,
    int ncol, int nlay, int ngas, int nflav, int ngpt,
    int ntemp, int npres, int neta, int nk_lower, int nk_upper,
    int idx_h2o, int is_sw, int nminor_lower, int nminor_upper) {
    gas_optics_tlm_impl<float>(
        play, plev, tlay, vmr, iatm_meta, jt_meta, jp_meta, ftemp_meta, fpress_meta,
        d_play, d_plev, d_tlay, d_vmr, d_ftemp_meta, d_fpress_meta,
        vmr_ref, flavor, gpoint_flavor, kmajor, kminor_lower, kminor_upper,
        minor_limits_lower, minor_limits_upper, density_lower, density_upper,
        complement_lower, complement_upper, idx_minor_lower, idx_minor_upper,
        idx_scaling_lower, idx_scaling_upper, kminor_start_lower, kminor_start_upper,
        minor_gpt_start_lower, minor_gpt_list_lower, minor_gpt_start_upper, minor_gpt_list_upper,
        rayleigh, d_tau, d_ssa, ncol, nlay, ngas, nflav, ngpt, ntemp, npres, neta,
        nk_lower, nk_upper, idx_h2o, is_sw, nminor_lower, nminor_upper);
}

extern "C" __global__ void gas_optics_tlm_f64(
    const double* play, const double* plev, const double* tlay,
    const double* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const double* ftemp_meta, const double* fpress_meta,
    const double* d_play, const double* d_plev, const double* d_tlay,
    const double* d_vmr, const double* d_ftemp_meta, const double* d_fpress_meta,
    const double* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const double* kmajor, const double* kminor_lower, const double* kminor_upper,
    const int* minor_limits_lower, const int* minor_limits_upper,
    const unsigned char* density_lower, const unsigned char* density_upper,
    const unsigned char* complement_lower, const unsigned char* complement_upper,
    const int* idx_minor_lower, const int* idx_minor_upper,
    const int* idx_scaling_lower, const int* idx_scaling_upper,
    const int* kminor_start_lower, const int* kminor_start_upper,
    const int* minor_gpt_start_lower, const int* minor_gpt_list_lower,
    const int* minor_gpt_start_upper, const int* minor_gpt_list_upper,
    const double* rayleigh, double* d_tau, double* d_ssa,
    int ncol, int nlay, int ngas, int nflav, int ngpt,
    int ntemp, int npres, int neta, int nk_lower, int nk_upper,
    int idx_h2o, int is_sw, int nminor_lower, int nminor_upper) {
    gas_optics_tlm_impl<double>(
        play, plev, tlay, vmr, iatm_meta, jt_meta, jp_meta, ftemp_meta, fpress_meta,
        d_play, d_plev, d_tlay, d_vmr, d_ftemp_meta, d_fpress_meta,
        vmr_ref, flavor, gpoint_flavor, kmajor, kminor_lower, kminor_upper,
        minor_limits_lower, minor_limits_upper, density_lower, density_upper,
        complement_lower, complement_upper, idx_minor_lower, idx_minor_upper,
        idx_scaling_lower, idx_scaling_upper, kminor_start_lower, kminor_start_upper,
        minor_gpt_start_lower, minor_gpt_list_lower, minor_gpt_start_upper, minor_gpt_list_upper,
        rayleigh, d_tau, d_ssa, ncol, nlay, ngas, nflav, ngpt, ntemp, npres, neta,
        nk_lower, nk_upper, idx_h2o, is_sw, nminor_lower, nminor_upper);
}

extern "C" __global__ void gas_optics_adj_f32(
    const float* play, const float* plev, const float* tlay,
    const float* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const float* ftemp_meta, const float* fpress_meta,
    const float* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const float* kmajor, const float* kminor_lower, const float* kminor_upper,
    const int* minor_limits_lower, const int* minor_limits_upper,
    const unsigned char* density_lower, const unsigned char* density_upper,
    const unsigned char* complement_lower, const unsigned char* complement_upper,
    const int* idx_minor_lower, const int* idx_minor_upper,
    const int* idx_scaling_lower, const int* idx_scaling_upper,
    const int* kminor_start_lower, const int* kminor_start_upper,
    const int* minor_gpt_start_lower, const int* minor_gpt_list_lower,
    const int* minor_gpt_start_upper, const int* minor_gpt_list_upper,
    const float* rayleigh, const float* b_tau, const float* b_ssa,
    float* b_play, float* b_dp_signed, float* b_tlay, float* b_vmr,
    float* b_ftemp, float* b_fpress,
    int ncol, int nlay, int ngas, int nflav, int ngpt,
    int ntemp, int npres, int neta, int nk_lower, int nk_upper,
    int idx_h2o, int is_sw, int nminor_lower, int nminor_upper) {
    gas_optics_adj_impl<float>(
        play, plev, tlay, vmr, iatm_meta, jt_meta, jp_meta, ftemp_meta, fpress_meta,
        vmr_ref, flavor, gpoint_flavor, kmajor, kminor_lower, kminor_upper,
        minor_limits_lower, minor_limits_upper, density_lower, density_upper,
        complement_lower, complement_upper, idx_minor_lower, idx_minor_upper,
        idx_scaling_lower, idx_scaling_upper, kminor_start_lower, kminor_start_upper,
        minor_gpt_start_lower, minor_gpt_list_lower, minor_gpt_start_upper, minor_gpt_list_upper,
        rayleigh, b_tau, b_ssa, b_play, b_dp_signed, b_tlay, b_vmr, b_ftemp, b_fpress,
        ncol, nlay, ngas, nflav, ngpt, ntemp, npres, neta,
        nk_lower, nk_upper, idx_h2o, is_sw, nminor_lower, nminor_upper);
}

extern "C" __global__ void gas_optics_adj_f64(
    const double* play, const double* plev, const double* tlay,
    const double* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const double* ftemp_meta, const double* fpress_meta,
    const double* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const double* kmajor, const double* kminor_lower, const double* kminor_upper,
    const int* minor_limits_lower, const int* minor_limits_upper,
    const unsigned char* density_lower, const unsigned char* density_upper,
    const unsigned char* complement_lower, const unsigned char* complement_upper,
    const int* idx_minor_lower, const int* idx_minor_upper,
    const int* idx_scaling_lower, const int* idx_scaling_upper,
    const int* kminor_start_lower, const int* kminor_start_upper,
    const int* minor_gpt_start_lower, const int* minor_gpt_list_lower,
    const int* minor_gpt_start_upper, const int* minor_gpt_list_upper,
    const double* rayleigh, const double* b_tau, const double* b_ssa,
    double* b_play, double* b_dp_signed, double* b_tlay, double* b_vmr,
    double* b_ftemp, double* b_fpress,
    int ncol, int nlay, int ngas, int nflav, int ngpt,
    int ntemp, int npres, int neta, int nk_lower, int nk_upper,
    int idx_h2o, int is_sw, int nminor_lower, int nminor_upper) {
    gas_optics_adj_impl<double>(
        play, plev, tlay, vmr, iatm_meta, jt_meta, jp_meta, ftemp_meta, fpress_meta,
        vmr_ref, flavor, gpoint_flavor, kmajor, kminor_lower, kminor_upper,
        minor_limits_lower, minor_limits_upper, density_lower, density_upper,
        complement_lower, complement_upper, idx_minor_lower, idx_minor_upper,
        idx_scaling_lower, idx_scaling_upper, kminor_start_lower, kminor_start_upper,
        minor_gpt_start_lower, minor_gpt_list_lower, minor_gpt_start_upper, minor_gpt_list_upper,
        rayleigh, b_tau, b_ssa, b_play, b_dp_signed, b_tlay, b_vmr, b_ftemp, b_fpress,
        ncol, nlay, ngas, nflav, ngpt, ntemp, npres, neta,
        nk_lower, nk_upper, idx_h2o, is_sw, nminor_lower, nminor_upper);
}
"""


# =============================================================================
# CUDA MODULE 3: rrtmgp_lw_noscat (FWD f64 / TLM / ADJ -- zero atomics!)
# =============================================================================

_CUDA_LW_SRC = r"""

#ifndef LW_MAX_LAYERS
#define LW_MAX_LAYERS 128
#endif

template <typename T> __device__ __forceinline__ T l_exp(T x);
template <> __device__ __forceinline__ float l_exp<float>(float x) { return expf(x); }
template <> __device__ __forceinline__ double l_exp<double>(double x) { return exp(x); }

template <typename T> __device__ __forceinline__ T l_sqrt(T x);
template <> __device__ __forceinline__ float l_sqrt<float>(float x) { return sqrtf(x); }
template <> __device__ __forceinline__ double l_sqrt<double>(double x) { return sqrt(x); }

template <typename T> __device__ __forceinline__ T l_trunc(T x);
template <> __device__ __forceinline__ float l_trunc<float>(float x) { return truncf(x); }
template <> __device__ __forceinline__ double l_trunc<double>(double x) { return trunc(x); }

__device__ __forceinline__ int pk_km_idx(
    int jt, int je, int jp, int g, int neta, int npressk, int ngpt) {
    return (((jt * neta + je) * npressk + jp) * ngpt + g);
}

template <typename T>
__device__ __forceinline__ void pk_interp_val_deriv(
    T t, int band, const T* table, int nplanck, int nband,
    T temp_min, T delta, T& val, T& dval_dt) {
    const T v = (t - temp_min) / delta;
    int idx = (int)l_trunc(v);
    idx = max(0, min(nplanck - 2, idx));
    const T frac = v - l_trunc(v);
    const T lo = table[idx * nband + band];
    const T diff = table[(idx + 1) * nband + band] - lo;
    val = lo + frac * diff;
    dval_dt = diff / delta;
}

template <typename T>
__device__ __forceinline__ T pk_fraction_fwd(
    int col, int lay, int gpt, int nlay, int ngas, int ngpt, int ntemp,
    int npres, int neta,
    const T* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const T* ftemp_meta, const T* fpress_meta,
    const T* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const T* planck_fraction) {
    const int npressk = npres + 1;
    const int cell = col * nlay + lay;
    const int iatm = iatm_meta[cell];
    const int iflav = gpoint_flavor[iatm * ngpt + gpt];
    const int gas1 = flavor[iflav * 2], gas2 = flavor[iflav * 2 + 1];
    const int jt = jt_meta[cell];
    const int jp = jp_meta[cell];
    const T ft = ftemp_meta[cell];
    const T fp = fpress_meta[cell];
    const T flt_min = (T)1.17549435e-38;
    T pf = (T)0;
    for (int itemp = 0; itemp < 2; ++itemp) {
        const int jtr = jt + itemp;
        const T ratio = vmr_ref[(iatm * (ngas + 1) + gas1) * ntemp + jtr]
                      / vmr_ref[(iatm * (ngas + 1) + gas2) * ntemp + jtr];
        const T a1 = gas1 == 0 ? (T)1 : vmr[cell * (ngas + 1) + gas1];
        const T a2 = gas2 == 0 ? (T)1 : vmr[cell * (ngas + 1) + gas2];
        const T mix = a1 + ratio * a2;
        const T eta = mix > (T)2 * flt_min ? (a1 / mix) : (T)0.5;
        const T loce = eta * (T)(neta - 1);
        const int je = min((int)loce, neta - 2);
        const T fe = loce - l_trunc(loce);
        const T wt = itemp == 0 ? ((T)1 - ft) : ft;
        const T omfp = (T)1 - fp, omfe = (T)1 - fe;
        const T p00 = planck_fraction[pk_km_idx(jtr, je,     jp,     gpt, neta, npressk, ngpt)];
        const T p10 = planck_fraction[pk_km_idx(jtr, je + 1, jp,     gpt, neta, npressk, ngpt)];
        const T p01 = planck_fraction[pk_km_idx(jtr, je,     jp + 1, gpt, neta, npressk, ngpt)];
        const T p11 = planck_fraction[pk_km_idx(jtr, je + 1, jp + 1, gpt, neta, npressk, ngpt)];
        pf += wt * (omfp * (omfe * p00 + fe * p10) + fp * (omfe * p01 + fe * p11));
    }
    return pf;
}

template <typename T>
__device__ __forceinline__ void pk_fraction_tlm(
    int col, int lay, int gpt, int nlay, int ngas, int ngpt, int ntemp,
    int npres, int neta,
    const T* vmr, const T* d_vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const T* ftemp_meta, const T* fpress_meta,
    const T* d_ftemp_meta, const T* d_fpress_meta,
    const T* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const T* planck_fraction, T& pf_out, T& d_pf_out) {
    const int npressk = npres + 1;
    const int cell = col * nlay + lay;
    const int iatm = iatm_meta[cell];
    const int iflav = gpoint_flavor[iatm * ngpt + gpt];
    const int gas1 = flavor[iflav * 2], gas2 = flavor[iflav * 2 + 1];
    const int jt = jt_meta[cell];
    const int jp = jp_meta[cell];
    const T ft = ftemp_meta[cell], d_ft = d_ftemp_meta[cell];
    const T fp = fpress_meta[cell], d_fp = d_fpress_meta[cell];
    const T flt_min = (T)1.17549435e-38;
    T pf = (T)0, d_pf = (T)0;
    for (int itemp = 0; itemp < 2; ++itemp) {
        const int jtr = jt + itemp;
        const T ratio = vmr_ref[(iatm * (ngas + 1) + gas1) * ntemp + jtr]
                      / vmr_ref[(iatm * (ngas + 1) + gas2) * ntemp + jtr];
        const T a1 = gas1 == 0 ? (T)1 : vmr[cell * (ngas + 1) + gas1];
        const T d_a1 = gas1 == 0 ? (T)0 : d_vmr[cell * (ngas + 1) + gas1];
        const T a2 = gas2 == 0 ? (T)1 : vmr[cell * (ngas + 1) + gas2];
        const T d_a2 = gas2 == 0 ? (T)0 : d_vmr[cell * (ngas + 1) + gas2];
        const T mix = a1 + ratio * a2;
        const T d_mix = d_a1 + ratio * d_a2;
        T eta = (T)0.5, d_eta = (T)0;
        if (mix > (T)2 * flt_min) {
            eta = a1 / mix;
            d_eta = (d_a1 - eta * d_mix) / mix;
        }
        const T loce = eta * (T)(neta - 1);
        const int je = min((int)loce, neta - 2);
        const T fe = loce - l_trunc(loce);
        const T d_fe = d_eta * (T)(neta - 1);
        const T wt = itemp == 0 ? ((T)1 - ft) : ft;
        const T d_wt = itemp == 0 ? (-d_ft) : d_ft;
        const T p00 = planck_fraction[pk_km_idx(jtr, je,     jp,     gpt, neta, npressk, ngpt)];
        const T p10 = planck_fraction[pk_km_idx(jtr, je + 1, jp,     gpt, neta, npressk, ngpt)];
        const T p01 = planck_fraction[pk_km_idx(jtr, je,     jp + 1, gpt, neta, npressk, ngpt)];
        const T p11 = planck_fraction[pk_km_idx(jtr, je + 1, jp + 1, gpt, neta, npressk, ngpt)];
        const T P0 = ((T)1 - fe) * p00 + fe * p10;
        const T d_P0 = d_fe * (p10 - p00);
        const T P1 = ((T)1 - fe) * p01 + fe * p11;
        const T d_P1 = d_fe * (p11 - p01);
        const T P = ((T)1 - fp) * P0 + fp * P1;
        const T d_P = d_fp * (P1 - P0) + ((T)1 - fp) * d_P0 + fp * d_P1;
        pf += wt * P;
        d_pf += d_wt * P + wt * d_P;
    }
    pf_out = pf;
    d_pf_out = d_pf;
}

template <typename T>
__device__ __forceinline__ void pk_fraction_adj(
    int col, int lay, int gpt, int nlay, int ngas, int ngpt, int ntemp,
    int npres, int neta,
    const T* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const T* ftemp_meta, const T* fpress_meta,
    const T* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const T* planck_fraction, T b_pf,
    int& gas1_out, T& b_v1_out, int& gas2_out, T& b_v2_out,
    T& b_ft_out, T& b_fp_out) {
    const int npressk = npres + 1;
    const int cell = col * nlay + lay;
    const int iatm = iatm_meta[cell];
    const int iflav = gpoint_flavor[iatm * ngpt + gpt];
    const int gas1 = flavor[iflav * 2], gas2 = flavor[iflav * 2 + 1];
    gas1_out = gas1;
    gas2_out = gas2;
    b_v1_out = (T)0; b_v2_out = (T)0; b_ft_out = (T)0; b_fp_out = (T)0;
    if (b_pf == (T)0) return;

    const int jt = jt_meta[cell];
    const int jp = jp_meta[cell];
    const T ft = ftemp_meta[cell];
    const T fp = fpress_meta[cell];
    const T flt_min = (T)1.17549435e-38;
    for (int itemp = 0; itemp < 2; ++itemp) {
        const int jtr = jt + itemp;
        const T ratio = vmr_ref[(iatm * (ngas + 1) + gas1) * ntemp + jtr]
                      / vmr_ref[(iatm * (ngas + 1) + gas2) * ntemp + jtr];
        const T a1 = gas1 == 0 ? (T)1 : vmr[cell * (ngas + 1) + gas1];
        const T a2 = gas2 == 0 ? (T)1 : vmr[cell * (ngas + 1) + gas2];
        const T mix = a1 + ratio * a2;
        const T eta = mix > (T)2 * flt_min ? (a1 / mix) : (T)0.5;
        const T loce = eta * (T)(neta - 1);
        const int je = min((int)loce, neta - 2);
        const T fe = loce - l_trunc(loce);
        const T wt = itemp == 0 ? ((T)1 - ft) : ft;
        const T p00 = planck_fraction[pk_km_idx(jtr, je,     jp,     gpt, neta, npressk, ngpt)];
        const T p10 = planck_fraction[pk_km_idx(jtr, je + 1, jp,     gpt, neta, npressk, ngpt)];
        const T p01 = planck_fraction[pk_km_idx(jtr, je,     jp + 1, gpt, neta, npressk, ngpt)];
        const T p11 = planck_fraction[pk_km_idx(jtr, je + 1, jp + 1, gpt, neta, npressk, ngpt)];
        const T P0 = ((T)1 - fe) * p00 + fe * p10;
        const T P1 = ((T)1 - fe) * p01 + fe * p11;
        const T P = ((T)1 - fp) * P0 + fp * P1;

        b_ft_out += b_pf * (itemp == 0 ? (-P) : P);
        b_fp_out += b_pf * wt * (P1 - P0);
        const T b_fe = b_pf * wt * (((T)1 - fp) * (p10 - p00) + fp * (p11 - p01));
        const T b_eta = b_fe * (T)(neta - 1);
        if (mix > (T)2 * flt_min) {
            if (gas1 != 0) b_v1_out += b_eta * (((T)1 - eta) / mix);
            if (gas2 != 0) b_v2_out += b_eta * (-eta * ratio / mix);
        }
    }
}

template <typename T>
__device__ __forceinline__ void lw_fold_emit(
    T* flux, int col, int nlev, int lev, T v, T scale,
    int gl, int gpt_tile, int gpt0, T* s_v) {
    __syncthreads();
    s_v[gl] = v;
    __syncthreads();
    if (gl == 0) {
        const int o = col * nlev + lev;
        T su = gpt0 == 0 ? (T)0 : flux[o];
        for (int g = 0; g < gpt_tile; ++g) su += scale * s_v[g];
        flux[o] = su;
    }
}

// LW FWD (FP64)
template <typename T>
__device__ __forceinline__ void lw_noscat_fwd_impl(
    const T* tau, const T* lay_source, const T* lev_source,
    const T* sfc_source, const T* sfc_emis,
    const T* incident_flux, T* part_up, T* part_dn,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int warp_fold,
    const T* fz_cld_tau, const T* fz_cld_ssa, const int* fz_gpt_bands,
    const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const T* pk_play, const T* pk_tlay, const T* pk_tlev, const T* pk_tsfc, const T* pk_vmr,
    const int* pk_iatm, const int* pk_jt, const int* pk_jp,
    const T* pk_ftemp, const T* pk_fpress,
    const T* pk_temp_ref, const T* pk_vmr_ref,
    const int* pk_flavor, const int* pk_gpoint_flavor,
    const int* pk_gpoint_bands, const T* pk_planck_fraction, const T* pk_totplnk,
    int pk_ngas, int pk_ntemp, int pk_npres, int pk_neta, int pk_nband, int pk_nplanck, int pk_on) {
    const int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (nlay > LW_MAX_LAYERS) return;
    const int col = tid / gpt_tile;
    const int gl = tid - col * gpt_tile;
    if (col >= ncol) return;
    const int gpt = gpt0 + gl;
    if (gpt >= ngpt) return;
    const int nlev = nlay + 1;
    const int top = top_at_1 ? 0 : nlay;
    const int sfc = top_at_1 ? nlay : 0;
    const T d = (T)1 / (T)0.6096748751f;
    const T pi = (T)3.14159265358979323846;
    const T tau_thresh = (T)0.018581361171917516; // sqrt(sqrt(2^-23))
    T trans[LW_MAX_LAYERS], src_up[LW_MAX_LAYERS];
    const int base = gl * nlev;
    extern __shared__ unsigned char smem_raw[];
    T* s_fold = reinterpret_cast<T*>(smem_raw);

    const int pk_band = pk_on ? pk_gpoint_bands[gpt] : 0;
    const T pk_dpl = pk_on ? ((pk_temp_ref[pk_ntemp - 1] - pk_temp_ref[0]) / (T)(pk_nplanck - 1)) : (T)1;
    const T pk_t0 = pk_on ? pk_temp_ref[0] : (T)0;
    T pfrac[LW_MAX_LAYERS];
    if (pk_on) {
        for (int L = 0; L < nlay; ++L) {
            pfrac[L] = pk_fraction_fwd(col, L, gpt, nlay, pk_ngas, ngpt, pk_ntemp, pk_npres, pk_neta,
                pk_vmr, pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress,
                pk_vmr_ref, pk_flavor, pk_gpoint_flavor, pk_planck_fraction);
        }
    }

    T dnv = incident_flux[col * ngpt + gpt] / pi;
    if (warp_fold) lw_fold_emit(part_dn, col, nlev, top, dnv, pi, gl, gpt_tile, gpt0, s_fold);
    else part_dn[(base + top) * ncol + col] = dnv;

    for (int j = 0; j < nlay; ++j) {
        const int lay = top_at_1 ? j : nlay - 1 - j;
        const int cell_lay = col * nlay + lay;
        const int cellg = cell_lay * ngpt + gpt;
        T tau_v = tau[cellg];
        if (fz_on) {
            const int fz_band = cell_lay * fz_nband + fz_gpt_bands[gpt];
            T fz_tc = fz_cld_tau[fz_band];
            if (fz_have_mask) fz_tc *= (T)fz_mask[cellg];
            tau_v += fz_tc * ((T)1 - fz_cld_ssa[fz_band]);
        }
        const T path = tau_v * d;
        const T tr = l_exp(-path);
        trans[lay] = tr;
        const T fact = path > tau_thresh
            ? (((T)1 - tr) / path - tr)
            : (path * ((T)0.5 + path * (-(T)1 / (T)3 + (T)0.125 * path)));
        T lays, lo, hi;
        if (pk_on) {
            T dmy;
            T blay, blo, bhi;
            pk_interp_val_deriv(pk_tlay[cell_lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, blay, dmy);
            pk_interp_val_deriv(pk_tlev[col * nlev + lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, blo, dmy);
            pk_interp_val_deriv(pk_tlev[col * nlev + lay + 1], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, bhi, dmy);
            const T pf_c = pfrac[lay];
            const T lo_pf = lay == 0 ? pf_c : l_sqrt(pfrac[lay - 1] * pf_c);
            const T hi_pf = lay + 1 == nlay ? pf_c : l_sqrt(pf_c * pfrac[lay + 1]);
            lays = pf_c * blay;
            lo = lo_pf * blo;
            hi = hi_pf * bhi;
        } else {
            lays = lay_source[cellg];
            lo = lev_source[(col * nlev + lay) * ngpt + gpt];
            hi = lev_source[(col * nlev + lay + 1) * ngpt + gpt];
        }
        const T omtr = (T)1 - tr;
        const T fact2 = fact + fact;
        const T inc = hi * omtr + fact2 * (lays - hi);
        const T dec = lo * omtr + fact2 * (lays - lo);
        src_up[lay] = top_at_1 ? dec : inc;
        dnv = tr * dnv + (top_at_1 ? inc : dec);
        const int dlev = top_at_1 ? lay + 1 : lay;
        if (warp_fold) lw_fold_emit(part_dn, col, nlev, dlev, dnv, pi, gl, gpt_tile, gpt0, s_fold);
        else part_dn[(base + dlev) * ncol + col] = dnv;
    }

    const int sg = col * ngpt + gpt;
    T pk_sfc;
    if (pk_on) {
        const int pk_sfc_lay = pk_play[col * nlay] < pk_play[col * nlay + nlay - 1] ? nlay - 1 : 0;
        T bsfc, dmy;
        pk_interp_val_deriv(pk_tsfc[col], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, bsfc, dmy);
        pk_sfc = pfrac[pk_sfc_lay] * bsfc;
    } else {
        pk_sfc = sfc_source[sg];
    }
    T upv = ((T)1 - sfc_emis[sg]) * dnv + sfc_emis[sg] * pk_sfc;
    if (warp_fold) lw_fold_emit(part_up, col, nlev, sfc, upv, pi, gl, gpt_tile, gpt0, s_fold);
    else part_up[(base + sfc) * ncol + col] = upv;

    for (int j = 0; j < nlay; ++j) {
        const int lay = top_at_1 ? nlay - 1 - j : j;
        upv = trans[lay] * upv + src_up[lay];
        const int ulev = top_at_1 ? lay : lay + 1;
        if (warp_fold) lw_fold_emit(part_up, col, nlev, ulev, upv, pi, gl, gpt_tile, gpt0, s_fold);
        else part_up[(base + ulev) * ncol + col] = upv;
    }
}

// LW TLM (FP32 & FP64)
template <typename T>
__device__ __forceinline__ void lw_noscat_tlm_impl(
    const T* tau, const T* lay_source, const T* lev_source,
    const T* sfc_source, const T* sfc_emis, const T* incident_flux,
    const T* d_tau, const T* d_lay_source, const T* d_lev_source,
    const T* d_sfc_source, const T* d_sfc_emis, const T* d_incident_flux,
    T* d_part_up, T* d_part_dn,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int warp_fold,
    const T* fz_cld_tau, const T* fz_cld_ssa,
    const T* d_fz_cld_tau, const T* d_fz_cld_ssa,
    const int* fz_gpt_bands, const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const T* pk_play, const T* pk_tlay, const T* pk_tlev, const T* pk_tsfc, const T* pk_vmr,
    const T* d_pk_tlay, const T* d_pk_tlev, const T* d_pk_tsfc, const T* d_pk_vmr,
    const int* pk_iatm, const int* pk_jt, const int* pk_jp,
    const T* pk_ftemp, const T* pk_fpress, const T* d_pk_ftemp, const T* d_pk_fpress,
    const T* pk_temp_ref, const T* pk_vmr_ref,
    const int* pk_flavor, const int* pk_gpoint_flavor,
    const int* pk_gpoint_bands, const T* pk_planck_fraction, const T* pk_totplnk,
    int pk_ngas, int pk_ntemp, int pk_npres, int pk_neta, int pk_nband, int pk_nplanck, int pk_on) {
    const int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (nlay > LW_MAX_LAYERS) return;
    const int col = tid / gpt_tile;
    const int gl = tid - col * gpt_tile;
    if (col >= ncol) return;
    const int gpt = gpt0 + gl;
    if (gpt >= ngpt) return;
    const int nlev = nlay + 1;
    const int top = top_at_1 ? 0 : nlay;
    const int sfc = top_at_1 ? nlay : 0;
    const T d = (T)1 / (T)0.6096748751f;
    const T pi = (T)3.14159265358979323846;
    const T tau_thresh = (T)0.018581361171917516;
    T trans[LW_MAX_LAYERS], d_trans[LW_MAX_LAYERS];
    T src_up[LW_MAX_LAYERS], d_src_up[LW_MAX_LAYERS];
    const int base = gl * nlev;
    extern __shared__ unsigned char smem_raw[];
    T* s_fold = reinterpret_cast<T*>(smem_raw);

    const int pk_band = pk_on ? pk_gpoint_bands[gpt] : 0;
    const T pk_dpl = pk_on ? ((pk_temp_ref[pk_ntemp - 1] - pk_temp_ref[0]) / (T)(pk_nplanck - 1)) : (T)1;
    const T pk_t0 = pk_on ? pk_temp_ref[0] : (T)0;
    T pfrac[LW_MAX_LAYERS], d_pfrac[LW_MAX_LAYERS];
    if (pk_on) {
        for (int L = 0; L < nlay; ++L) {
            pk_fraction_tlm(col, L, gpt, nlay, pk_ngas, ngpt, pk_ntemp, pk_npres, pk_neta,
                pk_vmr, d_pk_vmr, pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress,
                d_pk_ftemp, d_pk_fpress, pk_vmr_ref, pk_flavor, pk_gpoint_flavor,
                pk_planck_fraction, pfrac[L], d_pfrac[L]);
        }
    }

    T dnv = incident_flux[col * ngpt + gpt] / pi;
    T d_dnv = d_incident_flux[col * ngpt + gpt] / pi;
    if (warp_fold) lw_fold_emit(d_part_dn, col, nlev, top, d_dnv, pi, gl, gpt_tile, gpt0, s_fold);
    else d_part_dn[(base + top) * ncol + col] = d_dnv;

    for (int j = 0; j < nlay; ++j) {
        const int lay = top_at_1 ? j : nlay - 1 - j;
        const int cell_lay = col * nlay + lay;
        const int cellg = cell_lay * ngpt + gpt;
        T tau_v = tau[cellg];
        T d_tau_v = d_tau[cellg];
        if (fz_on) {
            const int fz_band = cell_lay * fz_nband + fz_gpt_bands[gpt];
            const T m = fz_have_mask ? (T)fz_mask[cellg] : (T)1;
            const T tc = fz_cld_tau[fz_band] * m;
            const T d_tc = d_fz_cld_tau[fz_band] * m;
            const T oms = (T)1 - fz_cld_ssa[fz_band];
            tau_v += tc * oms;
            d_tau_v += d_tc * oms - tc * d_fz_cld_ssa[fz_band];
        }
        const T path = tau_v * d;
        const T d_path = d_tau_v * d;
        const T tr = l_exp(-path);
        const T d_tr = -tr * d_path;
        trans[lay] = tr;
        d_trans[lay] = d_tr;
        T fact, d_fact;
        if (path > tau_thresh) {
            fact = ((T)1 - tr) / path - tr;
            d_fact = ((-d_tr) * path - ((T)1 - tr) * d_path) / (path * path) - d_tr;
        } else {
            fact = path * ((T)0.5 + path * (-(T)1 / (T)3 + (T)0.125 * path));
            d_fact = ((T)0.5 + path * (-(T)2 / (T)3 + (T)0.375 * path)) * d_path;
        }
        T lays, d_lays, lo, d_lo, hi, d_hi;
        if (pk_on) {
            T blay, dblay, blo, dblo, bhi, dbhi;
            pk_interp_val_deriv(pk_tlay[cell_lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, blay, dblay);
            pk_interp_val_deriv(pk_tlev[col * nlev + lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, blo, dblo);
            pk_interp_val_deriv(pk_tlev[col * nlev + lay + 1], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, bhi, dbhi);
            const T pf_c = pfrac[lay], d_pf_c = d_pfrac[lay];
            lays = pf_c * blay;
            d_lays = d_pf_c * blay + pf_c * dblay * d_pk_tlay[cell_lay];
            T lo_pf, d_lo_pf;
            if (lay == 0) {
                lo_pf = pf_c; d_lo_pf = d_pf_c;
            } else {
                const T prod = pfrac[lay - 1] * pf_c;
                lo_pf = l_sqrt(prod);
                d_lo_pf = lo_pf > (T)0 ? ((T)0.5 * (d_pfrac[lay - 1] * pf_c + pfrac[lay - 1] * d_pf_c) / lo_pf) : (T)0;
            }
            T hi_pf, d_hi_pf;
            if (lay + 1 == nlay) {
                hi_pf = pf_c; d_hi_pf = d_pf_c;
            } else {
                const T prod = pf_c * pfrac[lay + 1];
                hi_pf = l_sqrt(prod);
                d_hi_pf = hi_pf > (T)0 ? ((T)0.5 * (d_pf_c * pfrac[lay + 1] + pf_c * d_pfrac[lay + 1]) / hi_pf) : (T)0;
            }
            lo = lo_pf * blo;
            d_lo = d_lo_pf * blo + lo_pf * dblo * d_pk_tlev[col * nlev + lay];
            hi = hi_pf * bhi;
            d_hi = d_hi_pf * bhi + hi_pf * dbhi * d_pk_tlev[col * nlev + lay + 1];
        } else {
            lays = lay_source[cellg]; d_lays = d_lay_source[cellg];
            lo = lev_source[(col * nlev + lay) * ngpt + gpt];
            d_lo = d_lev_source[(col * nlev + lay) * ngpt + gpt];
            hi = lev_source[(col * nlev + lay + 1) * ngpt + gpt];
            d_hi = d_lev_source[(col * nlev + lay + 1) * ngpt + gpt];
        }
        const T omtr = (T)1 - tr;
        const T fact2 = (T)2 * fact;
        const T d_fact2 = (T)2 * d_fact;
        const T inc = hi * omtr + fact2 * (lays - hi);
        const T d_inc = d_hi * omtr - hi * d_tr + d_fact2 * (lays - hi) + fact2 * (d_lays - d_hi);
        const T dec = lo * omtr + fact2 * (lays - lo);
        const T d_dec = d_lo * omtr - lo * d_tr + d_fact2 * (lays - lo) + fact2 * (d_lays - d_lo);
        src_up[lay] = top_at_1 ? dec : inc;
        d_src_up[lay] = top_at_1 ? d_dec : d_inc;
        const T src_dn_v = top_at_1 ? inc : dec;
        const T d_src_dn_v = top_at_1 ? d_inc : d_dec;
        d_dnv = d_tr * dnv + tr * d_dnv + d_src_dn_v;
        dnv = tr * dnv + src_dn_v;
        const int dlev = top_at_1 ? lay + 1 : lay;
        if (warp_fold) lw_fold_emit(d_part_dn, col, nlev, dlev, d_dnv, pi, gl, gpt_tile, gpt0, s_fold);
        else d_part_dn[(base + dlev) * ncol + col] = d_dnv;
    }

    const int sg = col * ngpt + gpt;
    T pk_sfc, d_pk_sfc;
    if (pk_on) {
        const int pk_sfc_lay = pk_play[col * nlay] < pk_play[col * nlay + nlay - 1] ? nlay - 1 : 0;
        T bsfc, dbsfc;
        pk_interp_val_deriv(pk_tsfc[col], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, bsfc, dbsfc);
        pk_sfc = pfrac[pk_sfc_lay] * bsfc;
        d_pk_sfc = d_pfrac[pk_sfc_lay] * bsfc + pfrac[pk_sfc_lay] * dbsfc * d_pk_tsfc[col];
    } else {
        pk_sfc = sfc_source[sg]; d_pk_sfc = d_sfc_source[sg];
    }
    const T em = sfc_emis[sg], d_em = d_sfc_emis[sg];
    T upv = ((T)1 - em) * dnv + em * pk_sfc;
    T d_upv = (-d_em) * dnv + ((T)1 - em) * d_dnv + d_em * pk_sfc + em * d_pk_sfc;
    if (warp_fold) lw_fold_emit(d_part_up, col, nlev, sfc, d_upv, pi, gl, gpt_tile, gpt0, s_fold);
    else d_part_up[(base + sfc) * ncol + col] = d_upv;

    for (int j = 0; j < nlay; ++j) {
        const int lay = top_at_1 ? nlay - 1 - j : j;
        d_upv = d_trans[lay] * upv + trans[lay] * d_upv + d_src_up[lay];
        upv = trans[lay] * upv + src_up[lay];
        const int ulev = top_at_1 ? lay : lay + 1;
        if (warp_fold) lw_fold_emit(d_part_up, col, nlev, ulev, d_upv, pi, gl, gpt_tile, gpt0, s_fold);
        else d_part_up[(base + ulev) * ncol + col] = d_upv;
    }
}

// LW ADJ (FP32 & FP64) -- ONE BLOCK PER COLUMN (blockDim.x == gpt_tile), ZERO ATOMICS!
// Shared memory layout (in units of T / int):
//   s_val[gpt_tile * 3] (T), s_idx[gpt_tile * 2] (int)
template <typename T>
__device__ __forceinline__ void lw_noscat_adj_impl(
    const T* tau, const T* lay_source, const T* lev_source,
    const T* sfc_source, const T* sfc_emis, const T* incident_flux,
    const T* b_part_up, const T* b_part_dn,
    T* b_tau, T* b_lay_source, T* b_lev_source,
    T* b_sfc_source, T* b_sfc_emis, T* b_incident_flux,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int warp_fold,
    const T* fz_cld_tau, const T* fz_cld_ssa,
    T* b_fz_cld_tau, T* b_fz_cld_ssa,
    const int* fz_gpt_bands, const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const T* pk_play, const T* pk_tlay, const T* pk_tlev, const T* pk_tsfc, const T* pk_vmr,
    T* b_pk_tlay, T* b_pk_tlev, T* b_pk_tsfc, T* b_pk_vmr,
    const int* pk_iatm, const int* pk_jt, const int* pk_jp,
    const T* pk_ftemp, const T* pk_fpress, T* b_pk_ftemp, T* b_pk_fpress,
    const T* pk_temp_ref, const T* pk_vmr_ref,
    const int* pk_flavor, const int* pk_gpoint_flavor,
    const int* pk_gpoint_bands, const T* pk_planck_fraction, const T* pk_totplnk,
    int pk_ngas, int pk_ntemp, int pk_npres, int pk_neta, int pk_nband, int pk_nplanck, int pk_on,
    int accumulate) {
    // One block per column, blockDim.x == gpt_tile (all threads reach every __syncthreads!)
    if (nlay > LW_MAX_LAYERS) return;
    const int col = blockIdx.x;
    if (col >= ncol) return;
    const int gl = threadIdx.x;
    const int gpt = gpt0 + gl;
    const bool active = (gl < gpt_tile) && (gpt < ngpt);
    const int nlev = nlay + 1;
    const int top = top_at_1 ? 0 : nlay;
    const int sfc = top_at_1 ? nlay : 0;
    const T d = (T)1 / (T)0.6096748751f;
    const T pi = (T)3.14159265358979323846;
    const T tau_thresh = (T)0.018581361171917516;
    const int base = gl * nlev;

    extern __shared__ unsigned char smem_raw[];
    T* s_v0 = reinterpret_cast<T*>(smem_raw);
    T* s_v1 = s_v0 + gpt_tile;
    T* s_v2 = s_v1 + gpt_tile;
    int* s_i0 = reinterpret_cast<int*>(s_v2 + gpt_tile);
    int* s_i1 = s_i0 + gpt_tile;

    T trans[LW_MAX_LAYERS], src_up[LW_MAX_LAYERS], path_arr[LW_MAX_LAYERS], fact_arr[LW_MAX_LAYERS];
    T dn_arr[LW_MAX_LAYERS + 1], up_arr[LW_MAX_LAYERS + 1];
    T pfrac[LW_MAX_LAYERS], pfrac_bar[LW_MAX_LAYERS];
    T lays_arr[LW_MAX_LAYERS], lo_arr[LW_MAX_LAYERS], hi_arr[LW_MAX_LAYERS];
    T tlay_bar_loc[LW_MAX_LAYERS], tlev_bar_loc[LW_MAX_LAYERS + 1];
    T fz_tau_bar_loc[LW_MAX_LAYERS], fz_ssa_bar_loc[LW_MAX_LAYERS];

    const int pk_band = (pk_on && active) ? pk_gpoint_bands[gpt] : 0;
    const T pk_dpl = pk_on ? ((pk_temp_ref[pk_ntemp - 1] - pk_temp_ref[0]) / (T)(pk_nplanck - 1)) : (T)1;
    const T pk_t0 = pk_on ? pk_temp_ref[0] : (T)0;
    const int pk_sfc_lay = pk_on ? (pk_play[col * nlay] < pk_play[col * nlay + nlay - 1] ? nlay - 1 : 0) : 0;

    for (int L = 0; L < nlay; ++L) {
        pfrac_bar[L] = (T)0;
        tlay_bar_loc[L] = (T)0;
        tlev_bar_loc[L] = (T)0;
        fz_tau_bar_loc[L] = (T)0;
        fz_ssa_bar_loc[L] = (T)0;
    }
    tlev_bar_loc[nlay] = (T)0;
    T tsfc_bar_loc = (T)0;

    if (active) {
        if (pk_on) {
            for (int L = 0; L < nlay; ++L) {
                pfrac[L] = pk_fraction_fwd(col, L, gpt, nlay, pk_ngas, ngpt, pk_ntemp, pk_npres, pk_neta,
                    pk_vmr, pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress,
                    pk_vmr_ref, pk_flavor, pk_gpoint_flavor, pk_planck_fraction);
            }
        }
        // Forward sweep saving minimal states
        T dnv = incident_flux[col * ngpt + gpt] / pi;
        dn_arr[0] = dnv;
        for (int j = 0; j < nlay; ++j) {
            const int lay = top_at_1 ? j : nlay - 1 - j;
            const int cell_lay = col * nlay + lay;
            const int cellg = cell_lay * ngpt + gpt;
            T tau_v = tau[cellg];
            if (fz_on) {
                const int fz_band = cell_lay * fz_nband + fz_gpt_bands[gpt];
                T fz_tc = fz_cld_tau[fz_band];
                if (fz_have_mask) fz_tc *= (T)fz_mask[cellg];
                tau_v += fz_tc * ((T)1 - fz_cld_ssa[fz_band]);
            }
            const T path = tau_v * d;
            const T tr = l_exp(-path);
            path_arr[lay] = path;
            trans[lay] = tr;
            const T fact = path > tau_thresh
                ? (((T)1 - tr) / path - tr)
                : (path * ((T)0.5 + path * (-(T)1 / (T)3 + (T)0.125 * path)));
            fact_arr[lay] = fact;
            T lays, lo, hi;
            if (pk_on) {
                T dmy, blay, blo, bhi;
                pk_interp_val_deriv(pk_tlay[cell_lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, blay, dmy);
                pk_interp_val_deriv(pk_tlev[col * nlev + lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, blo, dmy);
                pk_interp_val_deriv(pk_tlev[col * nlev + lay + 1], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, bhi, dmy);
                const T pf_c = pfrac[lay];
                const T lo_pf = lay == 0 ? pf_c : l_sqrt(pfrac[lay - 1] * pf_c);
                const T hi_pf = lay + 1 == nlay ? pf_c : l_sqrt(pf_c * pfrac[lay + 1]);
                lays = pf_c * blay;
                lo = lo_pf * blo;
                hi = hi_pf * bhi;
            } else {
                lays = lay_source[cellg];
                lo = lev_source[(col * nlev + lay) * ngpt + gpt];
                hi = lev_source[(col * nlev + lay + 1) * ngpt + gpt];
            }
            lays_arr[lay] = lays; lo_arr[lay] = lo; hi_arr[lay] = hi;
            const T omtr = (T)1 - tr;
            const T fact2 = fact + fact;
            const T inc = hi * omtr + fact2 * (lays - hi);
            const T dec = lo * omtr + fact2 * (lays - lo);
            src_up[lay] = top_at_1 ? dec : inc;
            dnv = tr * dnv + (top_at_1 ? inc : dec);
            dn_arr[j + 1] = dnv;
        }
        const int sg = col * ngpt + gpt;
        T pk_sfc, bsfc = (T)0, dbsfc = (T)0;
        if (pk_on) {
            pk_interp_val_deriv(pk_tsfc[col], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, bsfc, dbsfc);
            pk_sfc = pfrac[pk_sfc_lay] * bsfc;
        } else {
            pk_sfc = sfc_source[sg];
        }
        const T em = sfc_emis[sg];
        T upv = ((T)1 - em) * dnv + em * pk_sfc;
        up_arr[0] = upv;
        for (int j = 0; j < nlay; ++j) {
            const int lay = top_at_1 ? nlay - 1 - j : j;
            upv = trans[lay] * upv + src_up[lay];
            up_arr[j + 1] = upv;
        }

        // Reverse upward sweep
        T trans_bar[LW_MAX_LAYERS], src_up_bar[LW_MAX_LAYERS];
        T upv_bar = (T)0;
        for (int j = nlay - 1; j >= 0; --j) {
            const int lay = top_at_1 ? nlay - 1 - j : j;
            const int ulev = top_at_1 ? lay : lay + 1;
            const T bu = warp_fold ? (pi * b_part_up[col * nlev + ulev]) : b_part_up[(base + ulev) * ncol + col];
            upv_bar += bu;
            trans_bar[lay] = upv_bar * up_arr[j];
            src_up_bar[lay] = upv_bar;
            upv_bar = upv_bar * trans[lay];
        }
        // Reverse surface emission
        const T bu_sfc = warp_fold ? (pi * b_part_up[col * nlev + sfc]) : b_part_up[(base + sfc) * ncol + col];
        upv_bar += bu_sfc;
        b_sfc_emis[sg] = upv_bar * (pk_sfc - dn_arr[nlay]);
        const T pk_sfc_bar = upv_bar * em;
        T dnv_bar = upv_bar * ((T)1 - em);
        if (pk_on) {
            pfrac_bar[pk_sfc_lay] += pk_sfc_bar * bsfc;
            tsfc_bar_loc = pk_sfc_bar * pfrac[pk_sfc_lay] * dbsfc;
        } else {
            b_sfc_source[sg] = pk_sfc_bar;
        }

        // Reverse downward sweep
        if (!pk_on) {
            for (int lev = 0; lev < nlev; ++lev) b_lev_source[(col * nlev + lev) * ngpt + gpt] = (T)0;
        }
        for (int j = nlay - 1; j >= 0; --j) {
            const int lay = top_at_1 ? j : nlay - 1 - j;
            const int cell_lay = col * nlay + lay;
            const int cellg = cell_lay * ngpt + gpt;
            const int dlev = top_at_1 ? lay + 1 : lay;
            const T bd = warp_fold ? (pi * b_part_dn[col * nlev + dlev]) : b_part_dn[(base + dlev) * ncol + col];
            dnv_bar += bd;
            T tr_bar = trans_bar[lay] + dnv_bar * dn_arr[j];
            const T src_dn_bar = dnv_bar;
            dnv_bar = dnv_bar * trans[lay];

            const T inc_bar = top_at_1 ? src_dn_bar : src_up_bar[lay];
            const T dec_bar = top_at_1 ? src_up_bar[lay] : src_dn_bar;
            const T tr = trans[lay];
            const T omtr = (T)1 - tr;
            const T fact = fact_arr[lay];
            const T fact2 = fact + fact;
            const T lays = lays_arr[lay], lo = lo_arr[lay], hi = hi_arr[lay];

            const T hi_bar = inc_bar * (omtr - fact2);
            const T lo_bar = dec_bar * (omtr - fact2);
            const T lays_bar = (inc_bar + dec_bar) * fact2;
            tr_bar -= (inc_bar * hi + dec_bar * lo);
            const T fact_bar = (T)2 * (inc_bar * (lays - hi) + dec_bar * (lays - lo));

            const T path = path_arr[lay];
            T path_bar;
            if (path > tau_thresh) {
                tr_bar += fact_bar * (-(T)1 / path - (T)1);
                path_bar = fact_bar * (-(omtr) / (path * path));
            } else {
                path_bar = fact_bar * ((T)0.5 + path * (-(T)2 / (T)3 + (T)0.375 * path));
            }
            path_bar += tr_bar * (-tr);
            const T tau_v_bar = path_bar * d;
            b_tau[cellg] = tau_v_bar;
            if (fz_on) {
                const int fz_band = cell_lay * fz_nband + fz_gpt_bands[gpt];
                const T m = fz_have_mask ? (T)fz_mask[cellg] : (T)1;
                fz_tau_bar_loc[lay] = tau_v_bar * m * ((T)1 - fz_cld_ssa[fz_band]);
                fz_ssa_bar_loc[lay] = -tau_v_bar * (fz_cld_tau[fz_band] * m);
            }
            if (pk_on) {
                T blay, dblay, blo, dblo, bhi, dbhi;
                pk_interp_val_deriv(pk_tlay[cell_lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, blay, dblay);
                pk_interp_val_deriv(pk_tlev[col * nlev + lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, blo, dblo);
                pk_interp_val_deriv(pk_tlev[col * nlev + lay + 1], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, bhi, dbhi);
                const T pf_c = pfrac[lay];
                pfrac_bar[lay] += lays_bar * blay;
                tlay_bar_loc[lay] = lays_bar * pf_c * dblay;

                const T lo_pf = lay == 0 ? pf_c : l_sqrt(pfrac[lay - 1] * pf_c);
                tlev_bar_loc[lay] += lo_bar * lo_pf * dblo;
                const T lo_pf_bar = lo_bar * blo;
                if (lay == 0) {
                    pfrac_bar[0] += lo_pf_bar;
                } else if (lo_pf > (T)0) {
                    const T h = (T)0.5 * lo_pf_bar / lo_pf;
                    pfrac_bar[lay - 1] += h * pf_c;
                    pfrac_bar[lay] += h * pfrac[lay - 1];
                }

                const T hi_pf = lay + 1 == nlay ? pf_c : l_sqrt(pf_c * pfrac[lay + 1]);
                tlev_bar_loc[lay + 1] += hi_bar * hi_pf * dbhi;
                const T hi_pf_bar = hi_bar * bhi;
                if (lay + 1 == nlay) {
                    pfrac_bar[nlay - 1] += hi_pf_bar;
                } else if (hi_pf > (T)0) {
                    const T h = (T)0.5 * hi_pf_bar / hi_pf;
                    pfrac_bar[lay] += h * pfrac[lay + 1];
                    pfrac_bar[lay + 1] += h * pf_c;
                }
            } else {
                b_lay_source[cellg] = lays_bar;
                b_lev_source[(col * nlev + lay) * ngpt + gpt] += lo_bar;
                b_lev_source[(col * nlev + lay + 1) * ngpt + gpt] += hi_bar;
            }
        }
        // Reverse top incident flux
        const T bd_top = warp_fold ? (pi * b_part_dn[col * nlev + top]) : b_part_dn[(base + top) * ncol + col];
        dnv_bar += bd_top;
        b_incident_flux[sg] = dnv_bar / pi;
    }

    // Deterministic block reductions across gl = 0..gpt_tile-1 (ZERO ATOMICS!)
    const int n_valid = min(gpt_tile, ngpt - gpt0);

    if (fz_on) {
        const int fz_b = active ? fz_gpt_bands[gpt] : 0;
        if (gl < gpt_tile) s_i0[gl] = fz_b;
        for (int lay = 0; lay < nlay; ++lay) {
            __syncthreads();
            if (gl < gpt_tile) {
                s_v0[gl] = active ? fz_tau_bar_loc[lay] : (T)0;
                s_v1[gl] = active ? fz_ssa_bar_loc[lay] : (T)0;
            }
            __syncthreads();
            if (gl == 0) {
                const int bbase = (col * nlay + lay) * fz_nband;
                if (!accumulate) {
                    for (int b = 0; b < fz_nband; ++b) {
                        b_fz_cld_tau[bbase + b] = (T)0;
                        b_fz_cld_ssa[bbase + b] = (T)0;
                    }
                }
                for (int g = 0; g < n_valid; ++g) {
                    const int b = s_i0[g];
                    b_fz_cld_tau[bbase + b] += s_v0[g];
                    b_fz_cld_ssa[bbase + b] += s_v1[g];
                }
            }
        }
    }

    if (pk_on) {
        // tsfc_bar[col]
        __syncthreads();
        if (gl < gpt_tile) s_v0[gl] = active ? tsfc_bar_loc : (T)0;
        __syncthreads();
        if (gl == 0) {
            T acc = accumulate ? b_pk_tsfc[col] : (T)0;
            for (int g = 0; g < n_valid; ++g) acc += s_v0[g];
            b_pk_tsfc[col] = acc;
        }
        // tlev_bar[col, lev]
        for (int lev = 0; lev < nlev; ++lev) {
            __syncthreads();
            if (gl < gpt_tile) s_v0[gl] = active ? tlev_bar_loc[lev] : (T)0;
            __syncthreads();
            if (gl == 0) {
                const int o = col * nlev + lev;
                T acc = accumulate ? b_pk_tlev[o] : (T)0;
                for (int g = 0; g < n_valid; ++g) acc += s_v0[g];
                b_pk_tlev[o] = acc;
            }
        }
        // Per-layer: tlay_bar, ftemp_bar, fpress_bar, vmr_bar
        const int nslot = pk_ngas + 1;
        for (int lay = 0; lay < nlay; ++lay) {
            int g1 = 0, g2 = 0;
            T bv1 = (T)0, bv2 = (T)0, bft = (T)0, bfp = (T)0;
            if (active) {
                pk_fraction_adj(col, lay, gpt, nlay, pk_ngas, ngpt, pk_ntemp, pk_npres, pk_neta,
                    pk_vmr, pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress,
                    pk_vmr_ref, pk_flavor, pk_gpoint_flavor, pk_planck_fraction,
                    pfrac_bar[lay], g1, bv1, g2, bv2, bft, bfp);
            }
            __syncthreads();
            if (gl < gpt_tile) {
                s_v0[gl] = active ? tlay_bar_loc[lay] : (T)0;
                s_v1[gl] = bft;
                s_v2[gl] = bfp;
            }
            __syncthreads();
            if (gl == 0) {
                const int cell = col * nlay + lay;
                T a0 = accumulate ? b_pk_tlay[cell] : (T)0;
                T a1 = accumulate ? b_pk_ftemp[cell] : (T)0;
                T a2 = accumulate ? b_pk_fpress[cell] : (T)0;
                for (int g = 0; g < n_valid; ++g) {
                    a0 += s_v0[g]; a1 += s_v1[g]; a2 += s_v2[g];
                }
                b_pk_tlay[cell] = a0;
                b_pk_ftemp[cell] = a1;
                b_pk_fpress[cell] = a2;
            }
            __syncthreads();
            if (gl < gpt_tile) {
                s_i0[gl] = g1; s_i1[gl] = g2;
                s_v0[gl] = bv1; s_v1[gl] = bv2;
            }
            __syncthreads();
            if (gl == 0) {
                const long long vbase = (long long)(col * nlay + lay) * nslot;
                if (!accumulate) {
                    for (int s = 0; s < nslot; ++s) b_pk_vmr[vbase + s] = (T)0;
                }
                for (int g = 0; g < n_valid; ++g) {
                    const int ig1 = s_i0[g], ig2 = s_i1[g];
                    if (ig1 > 0) b_pk_vmr[vbase + ig1] += s_v0[g];
                    if (ig2 > 0) b_pk_vmr[vbase + ig2] += s_v1[g];
                }
            }
        }
    }
}

extern "C" __global__ void lw_noscat_fwd_f64(
    const double* tau, const double* lay_source, const double* lev_source,
    const double* sfc_source, const double* sfc_emis, const double* incident_flux,
    double* part_up, double* part_dn,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int warp_fold,
    const double* fz_cld_tau, const double* fz_cld_ssa, const int* fz_gpt_bands,
    const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const double* pk_play, const double* pk_tlay, const double* pk_tlev, const double* pk_tsfc, const double* pk_vmr,
    const int* pk_iatm, const int* pk_jt, const int* pk_jp,
    const double* pk_ftemp, const double* pk_fpress,
    const double* pk_temp_ref, const double* pk_vmr_ref,
    const int* pk_flavor, const int* pk_gpoint_flavor,
    const int* pk_gpoint_bands, const double* pk_planck_fraction, const double* pk_totplnk,
    int pk_ngas, int pk_ntemp, int pk_npres, int pk_neta, int pk_nband, int pk_nplanck, int pk_on) {
    lw_noscat_fwd_impl<double>(
        tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux, part_up, part_dn,
        ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, warp_fold,
        fz_cld_tau, fz_cld_ssa, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on,
        pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr, pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress,
        pk_temp_ref, pk_vmr_ref, pk_flavor, pk_gpoint_flavor, pk_gpoint_bands, pk_planck_fraction, pk_totplnk,
        pk_ngas, pk_ntemp, pk_npres, pk_neta, pk_nband, pk_nplanck, pk_on);
}

extern "C" __global__ void lw_noscat_tlm_f32(
    const float* tau, const float* lay_source, const float* lev_source,
    const float* sfc_source, const float* sfc_emis, const float* incident_flux,
    const float* d_tau, const float* d_lay_source, const float* d_lev_source,
    const float* d_sfc_source, const float* d_sfc_emis, const float* d_incident_flux,
    float* d_part_up, float* d_part_dn,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int warp_fold,
    const float* fz_cld_tau, const float* fz_cld_ssa,
    const float* d_fz_cld_tau, const float* d_fz_cld_ssa,
    const int* fz_gpt_bands, const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const float* pk_play, const float* pk_tlay, const float* pk_tlev, const float* pk_tsfc, const float* pk_vmr,
    const float* d_pk_tlay, const float* d_pk_tlev, const float* d_pk_tsfc, const float* d_pk_vmr,
    const int* pk_iatm, const int* pk_jt, const int* pk_jp,
    const float* pk_ftemp, const float* pk_fpress, const float* d_pk_ftemp, const float* d_pk_fpress,
    const float* pk_temp_ref, const float* pk_vmr_ref,
    const int* pk_flavor, const int* pk_gpoint_flavor,
    const int* pk_gpoint_bands, const float* pk_planck_fraction, const float* pk_totplnk,
    int pk_ngas, int pk_ntemp, int pk_npres, int pk_neta, int pk_nband, int pk_nplanck, int pk_on) {
    lw_noscat_tlm_impl<float>(
        tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux,
        d_tau, d_lay_source, d_lev_source, d_sfc_source, d_sfc_emis, d_incident_flux,
        d_part_up, d_part_dn, ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, warp_fold,
        fz_cld_tau, fz_cld_ssa, d_fz_cld_tau, d_fz_cld_ssa, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on,
        pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr, d_pk_tlay, d_pk_tlev, d_pk_tsfc, d_pk_vmr,
        pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress, d_pk_ftemp, d_pk_fpress,
        pk_temp_ref, pk_vmr_ref, pk_flavor, pk_gpoint_flavor, pk_gpoint_bands, pk_planck_fraction, pk_totplnk,
        pk_ngas, pk_ntemp, pk_npres, pk_neta, pk_nband, pk_nplanck, pk_on);
}

extern "C" __global__ void lw_noscat_tlm_f64(
    const double* tau, const double* lay_source, const double* lev_source,
    const double* sfc_source, const double* sfc_emis, const double* incident_flux,
    const double* d_tau, const double* d_lay_source, const double* d_lev_source,
    const double* d_sfc_source, const double* d_sfc_emis, const double* d_incident_flux,
    double* d_part_up, double* d_part_dn,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int warp_fold,
    const double* fz_cld_tau, const double* fz_cld_ssa,
    const double* d_fz_cld_tau, const double* d_fz_cld_ssa,
    const int* fz_gpt_bands, const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const double* pk_play, const double* pk_tlay, const double* pk_tlev, const double* pk_tsfc, const double* pk_vmr,
    const double* d_pk_tlay, const double* d_pk_tlev, const double* d_pk_tsfc, const double* d_pk_vmr,
    const int* pk_iatm, const int* pk_jt, const int* pk_jp,
    const double* pk_ftemp, const double* pk_fpress, const double* d_pk_ftemp, const double* d_pk_fpress,
    const double* pk_temp_ref, const double* pk_vmr_ref,
    const int* pk_flavor, const int* pk_gpoint_flavor,
    const int* pk_gpoint_bands, const double* pk_planck_fraction, const double* pk_totplnk,
    int pk_ngas, int pk_ntemp, int pk_npres, int pk_neta, int pk_nband, int pk_nplanck, int pk_on) {
    lw_noscat_tlm_impl<double>(
        tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux,
        d_tau, d_lay_source, d_lev_source, d_sfc_source, d_sfc_emis, d_incident_flux,
        d_part_up, d_part_dn, ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, warp_fold,
        fz_cld_tau, fz_cld_ssa, d_fz_cld_tau, d_fz_cld_ssa, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on,
        pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr, d_pk_tlay, d_pk_tlev, d_pk_tsfc, d_pk_vmr,
        pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress, d_pk_ftemp, d_pk_fpress,
        pk_temp_ref, pk_vmr_ref, pk_flavor, pk_gpoint_flavor, pk_gpoint_bands, pk_planck_fraction, pk_totplnk,
        pk_ngas, pk_ntemp, pk_npres, pk_neta, pk_nband, pk_nplanck, pk_on);
}

extern "C" __global__ void lw_noscat_adj_f32(
    const float* tau, const float* lay_source, const float* lev_source,
    const float* sfc_source, const float* sfc_emis, const float* incident_flux,
    const float* b_part_up, const float* b_part_dn,
    float* b_tau, float* b_lay_source, float* b_lev_source,
    float* b_sfc_source, float* b_sfc_emis, float* b_incident_flux,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int warp_fold,
    const float* fz_cld_tau, const float* fz_cld_ssa,
    float* b_fz_cld_tau, float* b_fz_cld_ssa,
    const int* fz_gpt_bands, const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const float* pk_play, const float* pk_tlay, const float* pk_tlev, const float* pk_tsfc, const float* pk_vmr,
    float* b_pk_tlay, float* b_pk_tlev, float* b_pk_tsfc, float* b_pk_vmr,
    const int* pk_iatm, const int* pk_jt, const int* pk_jp,
    const float* pk_ftemp, const float* pk_fpress, float* b_pk_ftemp, float* b_pk_fpress,
    const float* pk_temp_ref, const float* pk_vmr_ref,
    const int* pk_flavor, const int* pk_gpoint_flavor,
    const int* pk_gpoint_bands, const float* pk_planck_fraction, const float* pk_totplnk,
    int pk_ngas, int pk_ntemp, int pk_npres, int pk_neta, int pk_nband, int pk_nplanck, int pk_on,
    int accumulate) {
    lw_noscat_adj_impl<float>(
        tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux,
        b_part_up, b_part_dn, b_tau, b_lay_source, b_lev_source, b_sfc_source, b_sfc_emis, b_incident_flux,
        ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, warp_fold,
        fz_cld_tau, fz_cld_ssa, b_fz_cld_tau, b_fz_cld_ssa, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on,
        pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr, b_pk_tlay, b_pk_tlev, b_pk_tsfc, b_pk_vmr,
        pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress, b_pk_ftemp, b_pk_fpress,
        pk_temp_ref, pk_vmr_ref, pk_flavor, pk_gpoint_flavor, pk_gpoint_bands, pk_planck_fraction, pk_totplnk,
        pk_ngas, pk_ntemp, pk_npres, pk_neta, pk_nband, pk_nplanck, pk_on, accumulate);
}

extern "C" __global__ void lw_noscat_adj_f64(
    const double* tau, const double* lay_source, const double* lev_source,
    const double* sfc_source, const double* sfc_emis, const double* incident_flux,
    const double* b_part_up, const double* b_part_dn,
    double* b_tau, double* b_lay_source, double* b_lev_source,
    double* b_sfc_source, double* b_sfc_emis, double* b_incident_flux,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int warp_fold,
    const double* fz_cld_tau, const double* fz_cld_ssa,
    double* b_fz_cld_tau, double* b_fz_cld_ssa,
    const int* fz_gpt_bands, const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const double* pk_play, const double* pk_tlay, const double* pk_tlev, const double* pk_tsfc, const double* pk_vmr,
    double* b_pk_tlay, double* b_pk_tlev, double* b_pk_tsfc, double* b_pk_vmr,
    const int* pk_iatm, const int* pk_jt, const int* pk_jp,
    const double* pk_ftemp, const double* pk_fpress, double* b_pk_ftemp, double* b_pk_fpress,
    const double* pk_temp_ref, const double* pk_vmr_ref,
    const int* pk_flavor, const int* pk_gpoint_flavor,
    const int* pk_gpoint_bands, const double* pk_planck_fraction, const double* pk_totplnk,
    int pk_ngas, int pk_ntemp, int pk_npres, int pk_neta, int pk_nband, int pk_nplanck, int pk_on,
    int accumulate) {
    lw_noscat_adj_impl<double>(
        tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux,
        b_part_up, b_part_dn, b_tau, b_lay_source, b_lev_source, b_sfc_source, b_sfc_emis, b_incident_flux,
        ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, warp_fold,
        fz_cld_tau, fz_cld_ssa, b_fz_cld_tau, b_fz_cld_ssa, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on,
        pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr, b_pk_tlay, b_pk_tlev, b_pk_tsfc, b_pk_vmr,
        pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress, b_pk_ftemp, b_pk_fpress,
        pk_temp_ref, pk_vmr_ref, pk_flavor, pk_gpoint_flavor, pk_gpoint_bands, pk_planck_fraction, pk_totplnk,
        pk_ngas, pk_ntemp, pk_npres, pk_neta, pk_nband, pk_nplanck, pk_on, accumulate);
}
"""


# =============================================================================
# CUDA MODULE 4: rrtmgp_sw_2stream (FWD f64 / TLM / ADJ -- zero atomics!)
# =============================================================================

_CUDA_SW_SRC = r"""

#ifndef SW_MAX_LAYERS
#define SW_MAX_LAYERS 128
#endif

template <typename T> __device__ __forceinline__ T s_exp(T x);
template <> __device__ __forceinline__ float s_exp<float>(float x) { return expf(x); }
template <> __device__ __forceinline__ double s_exp<double>(double x) { return exp(x); }

template <typename T> __device__ __forceinline__ T s_expm1(T x);
template <> __device__ __forceinline__ float s_expm1<float>(float x) { return expm1f(x); }
template <> __device__ __forceinline__ double s_expm1<double>(double x) { return expm1(x); }

template <typename T> __device__ __forceinline__ T s_sqrt(T x);
template <> __device__ __forceinline__ float s_sqrt<float>(float x) { return sqrtf(x); }
template <> __device__ __forceinline__ double s_sqrt<double>(double x) { return sqrt(x); }

template <typename T> __device__ __forceinline__ T s_abs(T x);
template <> __device__ __forceinline__ float s_abs<float>(float x) { return fabsf(x); }
template <> __device__ __forceinline__ double s_abs<double>(double x) { return fabs(x); }

template <typename T> __device__ __forceinline__ T s_max(T a, T b) { return a > b ? a : b; }
template <typename T> __device__ __forceinline__ T s_min(T a, T b) { return a < b ? a : b; }

template <typename T>
__device__ __forceinline__ void sw_fold_emit(
    T* flux, int col, int nlev, int lev, T v,
    int gl, int gpt_tile, int gpt0, T* s_v) {
    __syncthreads();
    s_v[gl] = v;
    __syncthreads();
    if (gl == 0) {
        const int o = col * nlev + lev;
        T su = gpt0 == 0 ? (T)0 : flux[o];
        for (int g = 0; g < gpt_tile; ++g) su += s_v[g];
        flux[o] = su;
    }
}

// Helper: compute (ts, ws, gs) from raw inputs for a layer (shared by FWD/TLM/ADJ)
template <typename T>
__device__ __forceinline__ void sw_eval_opt_fwd(
    int col, int lay, int gpt, int nlay, int ngpt, int zero_g,
    const T* tau, const T* ssa, const T* asym,
    const T* fz_cld_tau, const T* fz_cld_ssa, const T* fz_cld_asy,
    const int* fz_gpt_bands, const unsigned char* fz_mask,
    int fz_nband, int fz_have_mask, int fz_on,
    const T* fa_tau, const T* fa_ssa, const T* fa_asy, int fa_on,
    T& ts, T& ws, T& gs) {
    const int idx = (col * nlay + lay) * ngpt + gpt;
    const T fz_floor = (T)3 * (T)1.17549435e-38;
    if (fz_on && fa_on) {
        const int fz_band = (col * nlay + lay) * fz_nband + fz_gpt_bands[gpt];
        T fz_tc = fz_cld_tau[fz_band];
        if (fz_have_mask) fz_tc *= (T)fz_mask[idx];
        const T fz_wc = fz_cld_ssa[fz_band];
        const T fz_gc = fz_cld_asy[fz_band];
        const T fa_ta = fa_tau[fz_band];
        const T fa_wa = fa_ssa[fz_band];
        const T fa_ga = fa_asy[fz_band];
        const T total_tau = tau[idx] + fa_ta + fz_tc;
        const T gas_sc = tau[idx] * ssa[idx];
        const T aer_sc = fa_ta * fa_wa;
        const T cld_sc = fz_tc * fz_wc;
        const T scatter = gas_sc + aer_sc + cld_sc;
        const T total_ssa = scatter / s_max(fz_floor, total_tau);
        const T gscatter = aer_sc * fa_ga + cld_sc * fz_gc;
        const T total_g = gscatter / s_max(fz_floor, scatter);
        const T f = total_g * total_g;
        const T omwf = (T)1 - total_ssa * f;
        ts = total_tau * omwf;
        ws = (total_ssa - total_ssa * f) / s_max(fz_floor, omwf);
        gs = (total_g - f) / s_max(fz_floor, (T)1 - f);
    } else if (fz_on) {
        const int fz_band = (col * nlay + lay) * fz_nband + fz_gpt_bands[gpt];
        T fz_tc = fz_cld_tau[fz_band];
        if (fz_have_mask) fz_tc *= (T)fz_mask[idx];
        const T fz_wc = fz_cld_ssa[fz_band];
        const T fz_gc = fz_cld_asy[fz_band];
        const T total_tau = tau[idx] + fz_tc;
        const T gas_sc = tau[idx] * ssa[idx];
        const T cld_sc = fz_tc * fz_wc;
        const T scatter = gas_sc + cld_sc;
        const T total_ssa = scatter / s_max(fz_floor, total_tau);
        const T gscatter = cld_sc * fz_gc;
        const T total_g = gscatter / s_max(fz_floor, scatter);
        const T f = total_g * total_g;
        const T omwf = (T)1 - total_ssa * f;
        ts = total_tau * omwf;
        ws = (total_ssa - total_ssa * f) / s_max(fz_floor, omwf);
        gs = (total_g - f) / s_max(fz_floor, (T)1 - f);
    } else {
        ts = tau[idx];
        ws = ssa[idx];
        gs = zero_g ? (T)0 : asym[idx];
    }
}

// FWD (FP64)
template <typename T>
__device__ __forceinline__ void sw_2stream_fwd_impl(
    const T* tau, const T* ssa, const T* asym,
    const T* mu0, const T* sfc_alb_dir, const T* sfc_alb_dif, const T* inc_flux,
    T* part_up, T* part_dn, T* part_dir,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int zero_g, int warp_fold,
    const T* fz_cld_tau, const T* fz_cld_ssa, const T* fz_cld_asy,
    const int* fz_gpt_bands, const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const T* fa_tau, const T* fa_ssa, const T* fa_asy, int fa_on) {
    const int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (nlay > SW_MAX_LAYERS) return;
    const int col = tid / gpt_tile;
    const int gl = tid - col * gpt_tile;
    if (col >= ncol) return;
    const int gpt = gpt0 + gl;
    if (gpt >= ngpt) return;
    const int nlev = nlay + 1;
    const int top = top_at_1 ? 0 : nlay;
    const int top_lay = top_at_1 ? 0 : nlay - 1;
    const int sfc = top_at_1 ? nlay : 0;
    const int sfc_lay = top_at_1 ? nlay - 1 : 0;
    const T eps = (T)1.1920928955078125e-7;
    const T min_k = (T)2.220446049250313e-12;
    const T min_mu = (T)3.4526698300124393e-4;
    T rdif[SW_MAX_LAYERS], tdif[SW_MAX_LAYERS];
    T src_dn[SW_MAX_LAYERS], src_up[SW_MAX_LAYERS];
    T direct[SW_MAX_LAYERS + 1], albedo[SW_MAX_LAYERS + 1], source[SW_MAX_LAYERS + 1];
    const int spec = col * ngpt + gpt;
    const int base = gl * nlev;
    extern __shared__ unsigned char smem_raw[];
    T* s_fold = reinterpret_cast<T*>(smem_raw);

    direct[top] = inc_flux[spec] * mu0[col * nlay + top_lay];
    for (int j = 0; j < nlay; ++j) {
        const int lay = top_at_1 ? j : nlay - j - 1;
        const int ilev_in = top_at_1 ? lay : lay + 1;
        const int ilev_out = top_at_1 ? lay + 1 : lay;
        T ts, ws, gs;
        sw_eval_opt_fwd(col, lay, gpt, nlay, ngpt, zero_g, tau, ssa, asym,
            fz_cld_tau, fz_cld_ssa, fz_cld_asy, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on,
            fa_tau, fa_ssa, fa_asy, fa_on, ts, ws, gs);
        const T gamma1 = ((T)8 - ws * ((T)5 + (T)3 * gs)) * (T)0.25;
        const T gamma2 = (T)3 * ws * ((T)1 - gs) * (T)0.25;
        const T kval = s_sqrt(s_max((gamma1 - gamma2) * (gamma1 + gamma2), min_k));
        const T ex = s_exp(-ts * kval);
        const T em2 = s_expm1(-(T)2 * ts * kval);
        T rt = (T)1 / (kval * ((T)2 + em2) - gamma1 * em2);
        rdif[lay] = -rt * gamma2 * em2;
        tdif[lay] = rt * (T)2 * kval * ex;
        const T mu = s_max(min_mu, mu0[col * nlay + lay]);
        const T kmu = kval * mu;
        T dterm = (T)1 - kmu * kmu;
        if (s_abs(dterm) < eps) dterm = eps;
        rt = ws * rt / dterm;
        const T gamma3 = ((T)2 - (T)3 * mu * gs) * (T)0.25;
        const T gamma4 = (T)1 - gamma3;
        const T alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
        const T alpha2 = gamma1 * gamma3 + gamma2 * gamma4;
        const T kg3 = kval * gamma3, kg4 = kval * gamma4;
        const T tnoscat = s_exp(-ts / mu);
        const T one_minus_ekt = -s_expm1(-(kval + (T)1 / mu) * ts);
        T rdir = rt * ((T)2 * kval * (gamma3 - mu * alpha2) * one_minus_ekt
                     - ((T)1 + kmu) * (alpha2 - kg3) * em2);
        T tdir = rt * ((T)2 * kval * (gamma4 + mu * alpha1) * (ex - tnoscat)
                     + tnoscat * ((T)1 - kmu) * (alpha1 - kg4) * em2);
        rdir = s_max((T)0, s_min(rdir, (T)1 - tnoscat));
        tdir = s_max((T)0, s_min(tdir, (T)1 - tnoscat - rdir));
        src_up[lay] = rdir * direct[ilev_in];
        src_dn[lay] = tdir * direct[ilev_in];
        direct[ilev_out] = tnoscat * direct[ilev_in];
        if (mu0[col * nlay + lay] <= (T)0) src_up[lay] = src_dn[lay] = (T)0;
    }
    const T source_sfc = mu0[col * nlay + sfc_lay] > (T)0 ? direct[sfc] * sfc_alb_dir[spec] : (T)0;

    T dnv, upv;
    if (top_at_1) {
        albedo[nlay] = sfc_alb_dif[spec];
        source[nlay] = source_sfc;
        for (int lev = nlay - 1; lev >= 0; --lev) {
            const T dn_ = (T)1 / ((T)1 - rdif[lev] * albedo[lev + 1]);
            albedo[lev] = rdif[lev] + tdif[lev] * tdif[lev] * albedo[lev + 1] * dn_;
            source[lev] = src_up[lev] + tdif[lev] * dn_ * (source[lev + 1] + albedo[lev + 1] * src_dn[lev]);
        }
        dnv = (T)0;
        upv = dnv * albedo[0] + source[0];
        if (warp_fold) {
            sw_fold_emit(part_up, col, nlev, 0, upv, gl, gpt_tile, gpt0, s_fold);
            sw_fold_emit(part_dn, col, nlev, 0, dnv + direct[0], gl, gpt_tile, gpt0, s_fold);
            sw_fold_emit(part_dir, col, nlev, 0, direct[0], gl, gpt_tile, gpt0, s_fold);
        } else {
            part_up[base * ncol + col] = upv;
            part_dn[base * ncol + col] = dnv + direct[0];
            part_dir[base * ncol + col] = direct[0];
        }
        for (int lev = 1; lev < nlev; ++lev) {
            const int lay = lev - 1;
            const T dn_ = (T)1 / ((T)1 - rdif[lay] * albedo[lev]);
            dnv = (tdif[lay] * dnv + rdif[lay] * source[lev] + src_dn[lay]) * dn_;
            upv = dnv * albedo[lev] + source[lev];
            if (warp_fold) {
                sw_fold_emit(part_up, col, nlev, lev, upv, gl, gpt_tile, gpt0, s_fold);
                sw_fold_emit(part_dn, col, nlev, lev, dnv + direct[lev], gl, gpt_tile, gpt0, s_fold);
                sw_fold_emit(part_dir, col, nlev, lev, direct[lev], gl, gpt_tile, gpt0, s_fold);
            } else {
                part_up[(base + lev) * ncol + col] = upv;
                part_dn[(base + lev) * ncol + col] = dnv + direct[lev];
                part_dir[(base + lev) * ncol + col] = direct[lev];
            }
        }
    } else {
        albedo[0] = sfc_alb_dif[spec];
        source[0] = source_sfc;
        for (int lev = 0; lev < nlay; ++lev) {
            const T dn_ = (T)1 / ((T)1 - rdif[lev] * albedo[lev]);
            albedo[lev + 1] = rdif[lev] + tdif[lev] * tdif[lev] * albedo[lev] * dn_;
            source[lev + 1] = src_up[lev] + tdif[lev] * dn_ * (source[lev] + albedo[lev] * src_dn[lev]);
        }
        dnv = (T)0;
        upv = dnv * albedo[nlay] + source[nlay];
        if (warp_fold) {
            sw_fold_emit(part_up, col, nlev, nlay, upv, gl, gpt_tile, gpt0, s_fold);
            sw_fold_emit(part_dn, col, nlev, nlay, dnv + direct[nlay], gl, gpt_tile, gpt0, s_fold);
            sw_fold_emit(part_dir, col, nlev, nlay, direct[nlay], gl, gpt_tile, gpt0, s_fold);
        } else {
            part_up[(base + nlay) * ncol + col] = upv;
            part_dn[(base + nlay) * ncol + col] = dnv + direct[nlay];
            part_dir[(base + nlay) * ncol + col] = direct[nlay];
        }
        for (int lev = nlay - 1; lev >= 0; --lev) {
            const T dn_ = (T)1 / ((T)1 - rdif[lev] * albedo[lev]);
            dnv = (tdif[lev] * dnv + rdif[lev] * source[lev] + src_dn[lev]) * dn_;
            upv = dnv * albedo[lev] + source[lev];
            if (warp_fold) {
                sw_fold_emit(part_up, col, nlev, lev, upv, gl, gpt_tile, gpt0, s_fold);
                sw_fold_emit(part_dn, col, nlev, lev, dnv + direct[lev], gl, gpt_tile, gpt0, s_fold);
                sw_fold_emit(part_dir, col, nlev, lev, direct[lev], gl, gpt_tile, gpt0, s_fold);
            } else {
                part_up[(base + lev) * ncol + col] = upv;
                part_dn[(base + lev) * ncol + col] = dnv + direct[lev];
                part_dir[(base + lev) * ncol + col] = direct[lev];
            }
        }
    }
}

// TLM (FP32 & FP64)
template <typename T>
__device__ __forceinline__ void sw_2stream_tlm_impl(
    const T* tau, const T* ssa, const T* asym,
    const T* mu0, const T* sfc_alb_dir, const T* sfc_alb_dif, const T* inc_flux,
    const T* d_tau, const T* d_ssa, const T* d_asym,
    const T* d_mu0, const T* d_sfc_alb_dir, const T* d_sfc_alb_dif, const T* d_inc_flux,
    T* d_part_up, T* d_part_dn, T* d_part_dir,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int zero_g, int warp_fold,
    const T* fz_cld_tau, const T* fz_cld_ssa, const T* fz_cld_asy,
    const T* d_fz_cld_tau, const T* d_fz_cld_ssa, const T* d_fz_cld_asy,
    const int* fz_gpt_bands, const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const T* fa_tau, const T* fa_ssa, const T* fa_asy,
    const T* d_fa_tau, const T* d_fa_ssa, const T* d_fa_asy, int fa_on) {
    const int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (nlay > SW_MAX_LAYERS) return;
    const int col = tid / gpt_tile;
    const int gl = tid - col * gpt_tile;
    if (col >= ncol) return;
    const int gpt = gpt0 + gl;
    if (gpt >= ngpt) return;
    const int nlev = nlay + 1;
    const int top = top_at_1 ? 0 : nlay;
    const int top_lay = top_at_1 ? 0 : nlay - 1;
    const int sfc = top_at_1 ? nlay : 0;
    const int sfc_lay = top_at_1 ? nlay - 1 : 0;
    const T eps = (T)1.1920928955078125e-7;
    const T min_k = (T)2.220446049250313e-12;
    const T min_mu = (T)3.4526698300124393e-4;
    const T fz_floor = (T)3 * (T)1.17549435e-38;
    T rdif[SW_MAX_LAYERS], d_rdif[SW_MAX_LAYERS];
    T tdif[SW_MAX_LAYERS], d_tdif[SW_MAX_LAYERS];
    T src_dn[SW_MAX_LAYERS], d_src_dn[SW_MAX_LAYERS];
    T src_up[SW_MAX_LAYERS], d_src_up[SW_MAX_LAYERS];
    T direct[SW_MAX_LAYERS + 1], d_direct[SW_MAX_LAYERS + 1];
    T albedo[SW_MAX_LAYERS + 1], d_albedo[SW_MAX_LAYERS + 1];
    T source[SW_MAX_LAYERS + 1], d_source[SW_MAX_LAYERS + 1];
    const int spec = col * ngpt + gpt;
    const int base = gl * nlev;
    extern __shared__ unsigned char smem_raw[];
    T* s_fold = reinterpret_cast<T*>(smem_raw);

    direct[top] = inc_flux[spec] * mu0[col * nlay + top_lay];
    d_direct[top] = d_inc_flux[spec] * mu0[col * nlay + top_lay] + inc_flux[spec] * d_mu0[col * nlay + top_lay];

    for (int j = 0; j < nlay; ++j) {
        const int lay = top_at_1 ? j : nlay - j - 1;
        const int ilev_in = top_at_1 ? lay : lay + 1;
        const int ilev_out = top_at_1 ? lay + 1 : lay;
        const int idx = (col * nlay + lay) * ngpt + gpt;
        T ts, d_ts, ws, d_ws, gs, d_gs;
        if (fz_on) {
            const int fz_band = (col * nlay + lay) * fz_nband + fz_gpt_bands[gpt];
            const T m = fz_have_mask ? (T)fz_mask[idx] : (T)1;
            const T tc = fz_cld_tau[fz_band] * m, d_tc = d_fz_cld_tau[fz_band] * m;
            const T wc = fz_cld_ssa[fz_band], d_wc = d_fz_cld_ssa[fz_band];
            const T gc = fz_cld_asy[fz_band], d_gc = d_fz_cld_asy[fz_band];
            const T tg = tau[idx], d_tg = d_tau[idx];
            const T wg = ssa[idx], d_wg = d_ssa[idx];
            T total_tau, d_total_tau, scatter, d_scatter, gscatter, d_gscatter;
            const T gas_sc = tg * wg, d_gas_sc = d_tg * wg + tg * d_wg;
            const T cld_sc = tc * wc, d_cld_sc = d_tc * wc + tc * d_wc;
            if (fa_on) {
                const T ta = fa_tau[fz_band], d_ta = d_fa_tau[fz_band];
                const T wa = fa_ssa[fz_band], d_wa = d_fa_ssa[fz_band];
                const T ga = fa_asy[fz_band], d_ga = d_fa_asy[fz_band];
                const T aer_sc = ta * wa, d_aer_sc = d_ta * wa + ta * d_wa;
                total_tau = tg + ta + tc;
                d_total_tau = d_tg + d_ta + d_tc;
                scatter = gas_sc + aer_sc + cld_sc;
                d_scatter = d_gas_sc + d_aer_sc + d_cld_sc;
                gscatter = aer_sc * ga + cld_sc * gc;
                d_gscatter = d_aer_sc * ga + aer_sc * d_ga + d_cld_sc * gc + cld_sc * d_gc;
            } else {
                total_tau = tg + tc;
                d_total_tau = d_tg + d_tc;
                scatter = gas_sc + cld_sc;
                d_scatter = d_gas_sc + d_cld_sc;
                gscatter = cld_sc * gc;
                d_gscatter = d_cld_sc * gc + cld_sc * d_gc;
            }
            const T den_t = s_max(fz_floor, total_tau);
            const T total_ssa = scatter / den_t;
            const T d_total_ssa = total_tau > fz_floor
                ? ((d_scatter - total_ssa * d_total_tau) / total_tau) : (d_scatter / fz_floor);
            const T den_s = s_max(fz_floor, scatter);
            const T total_g = gscatter / den_s;
            const T d_total_g = scatter > fz_floor
                ? ((d_gscatter - total_g * d_scatter) / scatter) : (d_gscatter / fz_floor);
            const T f = total_g * total_g;
            const T d_f = (T)2 * total_g * d_total_g;
            const T wf = total_ssa * f;
            const T d_wf = d_total_ssa * f + total_ssa * d_f;
            const T omwf = (T)1 - wf;
            const T d_omwf = -d_wf;
            ts = total_tau * omwf;
            d_ts = d_total_tau * omwf + total_tau * d_omwf;
            const T den_w = s_max(fz_floor, omwf);
            ws = (total_ssa - wf) / den_w;
            d_ws = omwf > fz_floor
                ? (((d_total_ssa - d_wf) - ws * d_omwf) / omwf) : ((d_total_ssa - d_wf) / fz_floor);
            const T omf = (T)1 - f;
            const T den_g = s_max(fz_floor, omf);
            gs = (total_g - f) / den_g;
            d_gs = omf > fz_floor
                ? (((d_total_g - d_f) - gs * (-d_f)) / omf) : ((d_total_g - d_f) / fz_floor);
        } else {
            ts = tau[idx]; d_ts = d_tau[idx];
            ws = ssa[idx]; d_ws = d_ssa[idx];
            gs = zero_g ? (T)0 : asym[idx];
            d_gs = zero_g ? (T)0 : d_asym[idx];
        }

        const T gamma1 = ((T)8 - ws * ((T)5 + (T)3 * gs)) * (T)0.25;
        const T d_gamma1 = (-(d_ws * ((T)5 + (T)3 * gs) + ws * ((T)3 * d_gs))) * (T)0.25;
        const T gamma2 = (T)3 * ws * ((T)1 - gs) * (T)0.25;
        const T d_gamma2 = (T)0.75 * (d_ws * ((T)1 - gs) - ws * d_gs);
        const T k2_raw = (gamma1 - gamma2) * (gamma1 + gamma2);
        const T kval = s_sqrt(s_max(k2_raw, min_k));
        const T d_kval = k2_raw > min_k ? ((gamma1 * d_gamma1 - gamma2 * d_gamma2) / kval) : (T)0;
        const T ex = s_exp(-ts * kval);
        const T d_ex = -ex * (d_ts * kval + ts * d_kval);
        const T em2 = s_expm1(-(T)2 * ts * kval);
        const T d_em2 = ((T)1 + em2) * (-(T)2 * (d_ts * kval + ts * d_kval));
        const T denom_rt = kval * ((T)2 + em2) - gamma1 * em2;
        const T d_denom_rt = d_kval * ((T)2 + em2) + (kval - gamma1) * d_em2 - d_gamma1 * em2;
        const T rt0 = (T)1 / denom_rt;
        const T d_rt0 = -rt0 * rt0 * d_denom_rt;
        rdif[lay] = -rt0 * gamma2 * em2;
        d_rdif[lay] = -(d_rt0 * gamma2 * em2 + rt0 * d_gamma2 * em2 + rt0 * gamma2 * d_em2);
        tdif[lay] = rt0 * (T)2 * kval * ex;
        d_tdif[lay] = (T)2 * (d_rt0 * kval * ex + rt0 * d_kval * ex + rt0 * kval * d_ex);

        const T mu0_v = mu0[col * nlay + lay];
        const T mu = s_max(min_mu, mu0_v);
        const T d_mu = mu0_v > min_mu ? d_mu0[col * nlay + lay] : (T)0;
        const T kmu = kval * mu;
        const T d_kmu = d_kval * mu + kval * d_mu;
        const T dterm_raw = (T)1 - kmu * kmu;
        const T dterm = s_abs(dterm_raw) < eps ? eps : dterm_raw;
        const T d_dterm = s_abs(dterm_raw) < eps ? (T)0 : (-(T)2 * kmu * d_kmu);
        const T rt = ws * rt0 / dterm;
        const T d_rt = ((d_ws * rt0 + ws * d_rt0) - rt * d_dterm) / dterm;

        const T gamma3 = ((T)2 - (T)3 * mu * gs) * (T)0.25;
        const T d_gamma3 = -(T)0.75 * (d_mu * gs + mu * d_gs);
        const T gamma4 = (T)1 - gamma3;
        const T d_gamma4 = -d_gamma3;
        const T alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
        const T d_alpha1 = d_gamma1 * gamma4 + gamma1 * d_gamma4 + d_gamma2 * gamma3 + gamma2 * d_gamma3;
        const T alpha2 = gamma1 * gamma3 + gamma2 * gamma4;
        const T d_alpha2 = d_gamma1 * gamma3 + gamma1 * d_gamma3 + d_gamma2 * gamma4 + gamma2 * d_gamma4;
        const T kg3 = kval * gamma3, d_kg3 = d_kval * gamma3 + kval * d_gamma3;
        const T kg4 = kval * gamma4, d_kg4 = d_kval * gamma4 + kval * d_gamma4;
        const T tnoscat = s_exp(-ts / mu);
        const T d_tnoscat = tnoscat * (-d_ts / mu + ts * d_mu / (mu * mu));
        const T arg_ekt = -(kval + (T)1 / mu) * ts;
        const T d_arg_ekt = -(d_kval - d_mu / (mu * mu)) * ts - (kval + (T)1 / mu) * d_ts;
        const T omekt = -s_expm1(arg_ekt);
        const T d_omekt = -((T)1 - omekt) * d_arg_ekt;

        const T g3_ma2 = gamma3 - mu * alpha2;
        const T d_g3_ma2 = d_gamma3 - d_mu * alpha2 - mu * d_alpha2;
        const T A_r = (T)2 * kval * g3_ma2 * omekt - ((T)1 + kmu) * (alpha2 - kg3) * em2;
        const T d_A_r = (T)2 * (d_kval * g3_ma2 * omekt + kval * d_g3_ma2 * omekt + kval * g3_ma2 * d_omekt)
                      - (d_kmu * (alpha2 - kg3) * em2 + ((T)1 + kmu) * (d_alpha2 - d_kg3) * em2 + ((T)1 + kmu) * (alpha2 - kg3) * d_em2);
        const T rdir_raw = rt * A_r;
        const T d_rdir_raw = d_rt * A_r + rt * d_A_r;

        const T g4_ma1 = gamma4 + mu * alpha1;
        const T d_g4_ma1 = d_gamma4 + d_mu * alpha1 + mu * d_alpha1;
        const T A_t = (T)2 * kval * g4_ma1 * (ex - tnoscat) + tnoscat * ((T)1 - kmu) * (alpha1 - kg4) * em2;
        const T d_A_t = (T)2 * (d_kval * g4_ma1 * (ex - tnoscat) + kval * d_g4_ma1 * (ex - tnoscat) + kval * g4_ma1 * (d_ex - d_tnoscat))
                      + (d_tnoscat * ((T)1 - kmu) * (alpha1 - kg4) * em2
                       + tnoscat * (-d_kmu) * (alpha1 - kg4) * em2
                       + tnoscat * ((T)1 - kmu) * (d_alpha1 - d_kg4) * em2
                       + tnoscat * ((T)1 - kmu) * (alpha1 - kg4) * d_em2);
        const T tdir_raw = rt * A_t;
        const T d_tdir_raw = d_rt * A_t + rt * d_A_t;

        const T r_hi = (T)1 - tnoscat;
        const T r_min = s_min(rdir_raw, r_hi);
        const T d_r_min = rdir_raw <= r_hi ? d_rdir_raw : (-d_tnoscat);
        const T rdir = s_max((T)0, r_min);
        const T d_rdir = r_min > (T)0 ? d_r_min : (T)0;

        const T t_hi = (T)1 - tnoscat - rdir;
        const T t_min = s_min(tdir_raw, t_hi);
        const T d_t_min = tdir_raw <= t_hi ? d_tdir_raw : (-d_tnoscat - d_rdir);
        const T tdir = s_max((T)0, t_min);
        const T d_tdir = t_min > (T)0 ? d_t_min : (T)0;

        src_up[lay] = rdir * direct[ilev_in];
        d_src_up[lay] = d_rdir * direct[ilev_in] + rdir * d_direct[ilev_in];
        src_dn[lay] = tdir * direct[ilev_in];
        d_src_dn[lay] = d_tdir * direct[ilev_in] + tdir * d_direct[ilev_in];
        direct[ilev_out] = tnoscat * direct[ilev_in];
        d_direct[ilev_out] = d_tnoscat * direct[ilev_in] + tnoscat * d_direct[ilev_in];
        if (mu0_v <= (T)0) {
            src_up[lay] = (T)0; d_src_up[lay] = (T)0;
            src_dn[lay] = (T)0; d_src_dn[lay] = (T)0;
        }
    }
    const T source_sfc = mu0[col * nlay + sfc_lay] > (T)0 ? direct[sfc] * sfc_alb_dir[spec] : (T)0;
    const T d_source_sfc = mu0[col * nlay + sfc_lay] > (T)0
        ? (d_direct[sfc] * sfc_alb_dir[spec] + direct[sfc] * d_sfc_alb_dir[spec]) : (T)0;

    T dnv, d_dnv, upv, d_upv;
    if (top_at_1) {
        albedo[nlay] = sfc_alb_dif[spec]; d_albedo[nlay] = d_sfc_alb_dif[spec];
        source[nlay] = source_sfc; d_source[nlay] = d_source_sfc;
        for (int lev = nlay - 1; lev >= 0; --lev) {
            const T dn_ = (T)1 / ((T)1 - rdif[lev] * albedo[lev + 1]);
            const T d_dn_ = dn_ * dn_ * (d_rdif[lev] * albedo[lev + 1] + rdif[lev] * d_albedo[lev + 1]);
            albedo[lev] = rdif[lev] + tdif[lev] * tdif[lev] * albedo[lev + 1] * dn_;
            d_albedo[lev] = d_rdif[lev]
                + (T)2 * tdif[lev] * d_tdif[lev] * albedo[lev + 1] * dn_
                + tdif[lev] * tdif[lev] * (d_albedo[lev + 1] * dn_ + albedo[lev + 1] * d_dn_);
            const T S = source[lev + 1] + albedo[lev + 1] * src_dn[lev];
            const T d_S = d_source[lev + 1] + d_albedo[lev + 1] * src_dn[lev] + albedo[lev + 1] * d_src_dn[lev];
            source[lev] = src_up[lev] + tdif[lev] * dn_ * S;
            d_source[lev] = d_src_up[lev] + (d_tdif[lev] * dn_ + tdif[lev] * d_dn_) * S + tdif[lev] * dn_ * d_S;
        }
        dnv = (T)0; d_dnv = (T)0;
        upv = source[0]; d_upv = d_source[0];
        if (warp_fold) {
            sw_fold_emit(d_part_up, col, nlev, 0, d_upv, gl, gpt_tile, gpt0, s_fold);
            sw_fold_emit(d_part_dn, col, nlev, 0, d_dnv + d_direct[0], gl, gpt_tile, gpt0, s_fold);
            sw_fold_emit(d_part_dir, col, nlev, 0, d_direct[0], gl, gpt_tile, gpt0, s_fold);
        } else {
            d_part_up[base * ncol + col] = d_upv;
            d_part_dn[base * ncol + col] = d_dnv + d_direct[0];
            d_part_dir[base * ncol + col] = d_direct[0];
        }
        for (int lev = 1; lev < nlev; ++lev) {
            const int lay = lev - 1;
            const T dn_ = (T)1 / ((T)1 - rdif[lay] * albedo[lev]);
            const T d_dn_ = dn_ * dn_ * (d_rdif[lay] * albedo[lev] + rdif[lay] * d_albedo[lev]);
            const T num = tdif[lay] * dnv + rdif[lay] * source[lev] + src_dn[lay];
            const T d_num = d_tdif[lay] * dnv + tdif[lay] * d_dnv
                          + d_rdif[lay] * source[lev] + rdif[lay] * d_source[lev] + d_src_dn[lay];
            dnv = num * dn_;
            d_dnv = d_num * dn_ + num * d_dn_;
            upv = dnv * albedo[lev] + source[lev];
            d_upv = d_dnv * albedo[lev] + dnv * d_albedo[lev] + d_source[lev];
            if (warp_fold) {
                sw_fold_emit(d_part_up, col, nlev, lev, d_upv, gl, gpt_tile, gpt0, s_fold);
                sw_fold_emit(d_part_dn, col, nlev, lev, d_dnv + d_direct[lev], gl, gpt_tile, gpt0, s_fold);
                sw_fold_emit(d_part_dir, col, nlev, lev, d_direct[lev], gl, gpt_tile, gpt0, s_fold);
            } else {
                d_part_up[(base + lev) * ncol + col] = d_upv;
                d_part_dn[(base + lev) * ncol + col] = d_dnv + d_direct[lev];
                d_part_dir[(base + lev) * ncol + col] = d_direct[lev];
            }
        }
    } else {
        albedo[0] = sfc_alb_dif[spec]; d_albedo[0] = d_sfc_alb_dif[spec];
        source[0] = source_sfc; d_source[0] = d_source_sfc;
        for (int lev = 0; lev < nlay; ++lev) {
            const T dn_ = (T)1 / ((T)1 - rdif[lev] * albedo[lev]);
            const T d_dn_ = dn_ * dn_ * (d_rdif[lev] * albedo[lev] + rdif[lev] * d_albedo[lev]);
            albedo[lev + 1] = rdif[lev] + tdif[lev] * tdif[lev] * albedo[lev] * dn_;
            d_albedo[lev + 1] = d_rdif[lev]
                + (T)2 * tdif[lev] * d_tdif[lev] * albedo[lev] * dn_
                + tdif[lev] * tdif[lev] * (d_albedo[lev] * dn_ + albedo[lev] * d_dn_);
            const T S = source[lev] + albedo[lev] * src_dn[lev];
            const T d_S = d_source[lev] + d_albedo[lev] * src_dn[lev] + albedo[lev] * d_src_dn[lev];
            source[lev + 1] = src_up[lev] + tdif[lev] * dn_ * S;
            d_source[lev + 1] = d_src_up[lev] + (d_tdif[lev] * dn_ + tdif[lev] * d_dn_) * S + tdif[lev] * dn_ * d_S;
        }
        dnv = (T)0; d_dnv = (T)0;
        upv = source[nlay]; d_upv = d_source[nlay];
        if (warp_fold) {
            sw_fold_emit(d_part_up, col, nlev, nlay, d_upv, gl, gpt_tile, gpt0, s_fold);
            sw_fold_emit(d_part_dn, col, nlev, nlay, d_dnv + d_direct[nlay], gl, gpt_tile, gpt0, s_fold);
            sw_fold_emit(d_part_dir, col, nlev, nlay, d_direct[nlay], gl, gpt_tile, gpt0, s_fold);
        } else {
            d_part_up[(base + nlay) * ncol + col] = d_upv;
            d_part_dn[(base + nlay) * ncol + col] = d_dnv + d_direct[nlay];
            d_part_dir[(base + nlay) * ncol + col] = d_direct[nlay];
        }
        for (int lev = nlay - 1; lev >= 0; --lev) {
            const T dn_ = (T)1 / ((T)1 - rdif[lev] * albedo[lev]);
            const T d_dn_ = dn_ * dn_ * (d_rdif[lev] * albedo[lev] + rdif[lev] * d_albedo[lev]);
            const T num = tdif[lev] * dnv + rdif[lev] * source[lev] + src_dn[lev];
            const T d_num = d_tdif[lev] * dnv + tdif[lev] * d_dnv
                          + d_rdif[lev] * source[lev] + rdif[lev] * d_source[lev] + d_src_dn[lev];
            dnv = num * dn_;
            d_dnv = d_num * dn_ + num * d_dn_;
            upv = dnv * albedo[lev] + source[lev];
            d_upv = d_dnv * albedo[lev] + dnv * d_albedo[lev] + d_source[lev];
            if (warp_fold) {
                sw_fold_emit(d_part_up, col, nlev, lev, d_upv, gl, gpt_tile, gpt0, s_fold);
                sw_fold_emit(d_part_dn, col, nlev, lev, d_dnv + d_direct[lev], gl, gpt_tile, gpt0, s_fold);
                sw_fold_emit(d_part_dir, col, nlev, lev, d_direct[lev], gl, gpt_tile, gpt0, s_fold);
            } else {
                d_part_up[(base + lev) * ncol + col] = d_upv;
                d_part_dn[(base + lev) * ncol + col] = d_dnv + d_direct[lev];
                d_part_dir[(base + lev) * ncol + col] = d_direct[lev];
            }
        }
    }
}

// ADJ (FP32 & FP64) -- ONE BLOCK PER COLUMN (blockDim.x == gpt_tile), ZERO ATOMICS!
// Shared memory layout: s_v0..s_v6 (7 * gpt_tile * sizeof(T)) + s_i0 (gpt_tile * sizeof(int))
template <typename T>
__device__ __forceinline__ void sw_2stream_adj_impl(
    const T* tau, const T* ssa, const T* asym,
    const T* mu0, const T* sfc_alb_dir, const T* sfc_alb_dif, const T* inc_flux,
    const T* b_part_up, const T* b_part_dn, const T* b_part_dir,
    T* b_tau, T* b_ssa, T* b_asym,
    T* b_mu0, T* b_sfc_alb_dir, T* b_sfc_alb_dif, T* b_inc_flux,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int zero_g, int warp_fold,
    const T* fz_cld_tau, const T* fz_cld_ssa, const T* fz_cld_asy,
    T* b_fz_cld_tau, T* b_fz_cld_ssa, T* b_fz_cld_asy,
    const int* fz_gpt_bands, const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const T* fa_tau, const T* fa_ssa, const T* fa_asy,
    T* b_fa_tau, T* b_fa_ssa, T* b_fa_asy, int fa_on,
    int accumulate) {
    if (nlay > SW_MAX_LAYERS) return;
    const int col = blockIdx.x;
    if (col >= ncol) return;
    const int gl = threadIdx.x;
    const int gpt = gpt0 + gl;
    const bool active = (gl < gpt_tile) && (gpt < ngpt);
    const int nlev = nlay + 1;
    const int top = top_at_1 ? 0 : nlay;
    const int top_lay = top_at_1 ? 0 : nlay - 1;
    const int sfc = top_at_1 ? nlay : 0;
    const int sfc_lay = top_at_1 ? nlay - 1 : 0;
    const T eps = (T)1.1920928955078125e-7;
    const T min_k = (T)2.220446049250313e-12;
    const T min_mu = (T)3.4526698300124393e-4;
    const T fz_floor = (T)3 * (T)1.17549435e-38;
    const int spec = col * ngpt + gpt;
    const int base = gl * nlev;

    extern __shared__ unsigned char smem_raw[];
    T* s_v0 = reinterpret_cast<T*>(smem_raw);
    T* s_v1 = s_v0 + gpt_tile;
    T* s_v2 = s_v1 + gpt_tile;
    T* s_v3 = s_v2 + gpt_tile;
    T* s_v4 = s_v3 + gpt_tile;
    T* s_v5 = s_v4 + gpt_tile;
    T* s_v6 = s_v5 + gpt_tile;
    int* s_i0 = reinterpret_cast<int*>(s_v6 + gpt_tile);

    T rdif[SW_MAX_LAYERS], tdif[SW_MAX_LAYERS];
    T src_dn[SW_MAX_LAYERS], src_up[SW_MAX_LAYERS];
    T direct[SW_MAX_LAYERS + 1], albedo[SW_MAX_LAYERS + 1], source[SW_MAX_LAYERS + 1];
    T dnv_arr[SW_MAX_LAYERS + 1];

    T rdif_bar[SW_MAX_LAYERS], tdif_bar[SW_MAX_LAYERS];
    T src_dn_bar[SW_MAX_LAYERS], src_up_bar[SW_MAX_LAYERS];
    T direct_bar[SW_MAX_LAYERS + 1], albedo_bar[SW_MAX_LAYERS + 1], source_bar[SW_MAX_LAYERS + 1];

    for (int L = 0; L < nlay; ++L) {
        rdif_bar[L] = (T)0; tdif_bar[L] = (T)0;
        src_dn_bar[L] = (T)0; src_up_bar[L] = (T)0;
        direct_bar[L] = (T)0; albedo_bar[L] = (T)0; source_bar[L] = (T)0;
    }
    direct_bar[nlay] = (T)0; albedo_bar[nlay] = (T)0; source_bar[nlay] = (T)0;

    if (active) {
        // Forward pass
        direct[top] = inc_flux[spec] * mu0[col * nlay + top_lay];
        for (int j = 0; j < nlay; ++j) {
            const int lay = top_at_1 ? j : nlay - j - 1;
            const int ilev_in = top_at_1 ? lay : lay + 1;
            const int ilev_out = top_at_1 ? lay + 1 : lay;
            T ts, ws, gs;
            sw_eval_opt_fwd(col, lay, gpt, nlay, ngpt, zero_g, tau, ssa, asym,
                fz_cld_tau, fz_cld_ssa, fz_cld_asy, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on,
                fa_tau, fa_ssa, fa_asy, fa_on, ts, ws, gs);
            const T gamma1 = ((T)8 - ws * ((T)5 + (T)3 * gs)) * (T)0.25;
            const T gamma2 = (T)3 * ws * ((T)1 - gs) * (T)0.25;
            const T kval = s_sqrt(s_max((gamma1 - gamma2) * (gamma1 + gamma2), min_k));
            const T ex = s_exp(-ts * kval);
            const T em2 = s_expm1(-(T)2 * ts * kval);
            T rt = (T)1 / (kval * ((T)2 + em2) - gamma1 * em2);
            rdif[lay] = -rt * gamma2 * em2;
            tdif[lay] = rt * (T)2 * kval * ex;
            const T mu = s_max(min_mu, mu0[col * nlay + lay]);
            const T kmu = kval * mu;
            T dterm = (T)1 - kmu * kmu;
            if (s_abs(dterm) < eps) dterm = eps;
            rt = ws * rt / dterm;
            const T gamma3 = ((T)2 - (T)3 * mu * gs) * (T)0.25;
            const T gamma4 = (T)1 - gamma3;
            const T alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
            const T alpha2 = gamma1 * gamma3 + gamma2 * gamma4;
            const T kg3 = kval * gamma3, kg4 = kval * gamma4;
            const T tnoscat = s_exp(-ts / mu);
            const T omekt = -s_expm1(-(kval + (T)1 / mu) * ts);
            T rdir = rt * ((T)2 * kval * (gamma3 - mu * alpha2) * omekt
                         - ((T)1 + kmu) * (alpha2 - kg3) * em2);
            T tdir = rt * ((T)2 * kval * (gamma4 + mu * alpha1) * (ex - tnoscat)
                         + tnoscat * ((T)1 - kmu) * (alpha1 - kg4) * em2);
            rdir = s_max((T)0, s_min(rdir, (T)1 - tnoscat));
            tdir = s_max((T)0, s_min(tdir, (T)1 - tnoscat - rdir));
            src_up[lay] = rdir * direct[ilev_in];
            src_dn[lay] = tdir * direct[ilev_in];
            direct[ilev_out] = tnoscat * direct[ilev_in];
            if (mu0[col * nlay + lay] <= (T)0) src_up[lay] = src_dn[lay] = (T)0;
        }
        const T source_sfc = mu0[col * nlay + sfc_lay] > (T)0 ? direct[sfc] * sfc_alb_dir[spec] : (T)0;

        if (top_at_1) {
            albedo[nlay] = sfc_alb_dif[spec];
            source[nlay] = source_sfc;
            for (int lev = nlay - 1; lev >= 0; --lev) {
                const T dn_ = (T)1 / ((T)1 - rdif[lev] * albedo[lev + 1]);
                albedo[lev] = rdif[lev] + tdif[lev] * tdif[lev] * albedo[lev + 1] * dn_;
                source[lev] = src_up[lev] + tdif[lev] * dn_ * (source[lev + 1] + albedo[lev + 1] * src_dn[lev]);
            }
            dnv_arr[0] = (T)0;
            for (int lev = 1; lev < nlev; ++lev) {
                const int lay = lev - 1;
                const T dn_ = (T)1 / ((T)1 - rdif[lay] * albedo[lev]);
                dnv_arr[lev] = (tdif[lay] * dnv_arr[lev - 1] + rdif[lay] * source[lev] + src_dn[lay]) * dn_;
            }
            // Reverse flux back-substitution (lev = nlay down to 1, then 0)
            T dnv_bar = (T)0;
            for (int lev = nlay; lev >= 1; --lev) {
                const int lay = lev - 1;
                const T bu = warp_fold ? b_part_up[col * nlev + lev] : b_part_up[(base + lev) * ncol + col];
                const T bd = warp_fold ? b_part_dn[col * nlev + lev] : b_part_dn[(base + lev) * ncol + col];
                const T br = warp_fold ? b_part_dir[col * nlev + lev] : b_part_dir[(base + lev) * ncol + col];
                direct_bar[lev] += bd + br;
                dnv_bar += bd + bu * albedo[lev];
                albedo_bar[lev] += bu * dnv_arr[lev];
                source_bar[lev] += bu;

                const T dn_ = (T)1 / ((T)1 - rdif[lay] * albedo[lev]);
                const T num_bar = dnv_bar * dn_;
                const T q = dnv_bar * dnv_arr[lev] * dn_;
                rdif_bar[lay] += q * albedo[lev] + num_bar * source[lev];
                albedo_bar[lev] += q * rdif[lay];
                tdif_bar[lay] += num_bar * dnv_arr[lev - 1];
                source_bar[lev] += num_bar * rdif[lay];
                src_dn_bar[lay] += num_bar;
                dnv_bar = num_bar * tdif[lay];
            }
            {
                const T bu = warp_fold ? b_part_up[col * nlev] : b_part_up[base * ncol + col];
                const T bd = warp_fold ? b_part_dn[col * nlev] : b_part_dn[base * ncol + col];
                const T br = warp_fold ? b_part_dir[col * nlev] : b_part_dir[base * ncol + col];
                direct_bar[0] += bd + br;
                source_bar[0] += bu;
            }
            // Reverse adding/doubling (lev = 0..nlay-1)
            for (int lev = 0; lev < nlay; ++lev) {
                const T dn_ = (T)1 / ((T)1 - rdif[lev] * albedo[lev + 1]);
                const T ab = albedo_bar[lev];
                const T sb = source_bar[lev];
                const T S = source[lev + 1] + albedo[lev + 1] * src_dn[lev];
                src_up_bar[lev] += sb;
                tdif_bar[lev] += sb * dn_ * S;
                T dn__bar = sb * tdif[lev] * S;
                const T S_bar = sb * tdif[lev] * dn_;
                source_bar[lev + 1] += S_bar;
                albedo_bar[lev + 1] += S_bar * src_dn[lev];
                src_dn_bar[lev] += S_bar * albedo[lev + 1];

                rdif_bar[lev] += ab;
                tdif_bar[lev] += ab * ((T)2 * tdif[lev] * albedo[lev + 1] * dn_);
                albedo_bar[lev + 1] += ab * (tdif[lev] * tdif[lev] * dn_);
                dn__bar += ab * (tdif[lev] * tdif[lev] * albedo[lev + 1]);
                const T q = dn__bar * dn_ * dn_;
                rdif_bar[lev] += q * albedo[lev + 1];
                albedo_bar[lev + 1] += q * rdif[lev];
            }
            b_sfc_alb_dif[spec] = albedo_bar[nlay];
            const T source_sfc_bar = source_bar[nlay];
            if (mu0[col * nlay + sfc_lay] > (T)0) {
                direct_bar[sfc] += source_sfc_bar * sfc_alb_dir[spec];
                b_sfc_alb_dir[spec] = source_sfc_bar * direct[sfc];
            } else {
                b_sfc_alb_dir[spec] = (T)0;
            }
        } else {
            albedo[0] = sfc_alb_dif[spec];
            source[0] = source_sfc;
            for (int lev = 0; lev < nlay; ++lev) {
                const T dn_ = (T)1 / ((T)1 - rdif[lev] * albedo[lev]);
                albedo[lev + 1] = rdif[lev] + tdif[lev] * tdif[lev] * albedo[lev] * dn_;
                source[lev + 1] = src_up[lev] + tdif[lev] * dn_ * (source[lev] + albedo[lev] * src_dn[lev]);
            }
            dnv_arr[nlay] = (T)0;
            for (int lev = nlay - 1; lev >= 0; --lev) {
                const T dn_ = (T)1 / ((T)1 - rdif[lev] * albedo[lev]);
                dnv_arr[lev] = (tdif[lev] * dnv_arr[lev + 1] + rdif[lev] * source[lev] + src_dn[lev]) * dn_;
            }
            // Reverse flux back-substitution (lev = 0..nlay-1, then nlay)
            T dnv_bar = (T)0;
            for (int lev = 0; lev < nlay; ++lev) {
                const T bu = warp_fold ? b_part_up[col * nlev + lev] : b_part_up[(base + lev) * ncol + col];
                const T bd = warp_fold ? b_part_dn[col * nlev + lev] : b_part_dn[(base + lev) * ncol + col];
                const T br = warp_fold ? b_part_dir[col * nlev + lev] : b_part_dir[(base + lev) * ncol + col];
                direct_bar[lev] += bd + br;
                dnv_bar += bd + bu * albedo[lev];
                albedo_bar[lev] += bu * dnv_arr[lev];
                source_bar[lev] += bu;

                const T dn_ = (T)1 / ((T)1 - rdif[lev] * albedo[lev]);
                const T num_bar = dnv_bar * dn_;
                const T q = dnv_bar * dnv_arr[lev] * dn_;
                rdif_bar[lev] += q * albedo[lev] + num_bar * source[lev];
                albedo_bar[lev] += q * rdif[lev];
                tdif_bar[lev] += num_bar * dnv_arr[lev + 1];
                source_bar[lev] += num_bar * rdif[lev];
                src_dn_bar[lev] += num_bar;
                dnv_bar = num_bar * tdif[lev];
            }
            {
                const T bu = warp_fold ? b_part_up[col * nlev + nlay] : b_part_up[(base + nlay) * ncol + col];
                const T bd = warp_fold ? b_part_dn[col * nlev + nlay] : b_part_dn[(base + nlay) * ncol + col];
                const T br = warp_fold ? b_part_dir[col * nlev + nlay] : b_part_dir[(base + nlay) * ncol + col];
                direct_bar[nlay] += bd + br;
                source_bar[nlay] += bu;
            }
            // Reverse adding/doubling (lev = nlay-1 down to 0)
            for (int lev = nlay - 1; lev >= 0; --lev) {
                const T dn_ = (T)1 / ((T)1 - rdif[lev] * albedo[lev]);
                const T ab = albedo_bar[lev + 1];
                const T sb = source_bar[lev + 1];
                const T S = source[lev] + albedo[lev] * src_dn[lev];
                src_up_bar[lev] += sb;
                tdif_bar[lev] += sb * dn_ * S;
                T dn__bar = sb * tdif[lev] * S;
                const T S_bar = sb * tdif[lev] * dn_;
                source_bar[lev] += S_bar;
                albedo_bar[lev] += S_bar * src_dn[lev];
                src_dn_bar[lev] += S_bar * albedo[lev];

                rdif_bar[lev] += ab;
                tdif_bar[lev] += ab * ((T)2 * tdif[lev] * albedo[lev] * dn_);
                albedo_bar[lev] += ab * (tdif[lev] * tdif[lev] * dn_);
                dn__bar += ab * (tdif[lev] * tdif[lev] * albedo[lev]);
                const T q = dn__bar * dn_ * dn_;
                rdif_bar[lev] += q * albedo[lev];
                albedo_bar[lev] += q * rdif[lev];
            }
            b_sfc_alb_dif[spec] = albedo_bar[0];
            const T source_sfc_bar = source_bar[0];
            if (mu0[col * nlay + sfc_lay] > (T)0) {
                direct_bar[sfc] += source_sfc_bar * sfc_alb_dir[spec];
                b_sfc_alb_dir[spec] = source_sfc_bar * direct[sfc];
            } else {
                b_sfc_alb_dir[spec] = (T)0;
            }
        }
    }

    // Reverse layer loop (j = nlay-1 down to 0) WITH block-synchronized deterministic reductions!
    const int n_valid = min(gpt_tile, ngpt - gpt0);
    if (fz_on && gl < gpt_tile) {
        s_i0[gl] = active ? fz_gpt_bands[gpt] : 0;
    }

    for (int j = nlay - 1; j >= 0; --j) {
        const int lay = top_at_1 ? j : nlay - j - 1;
        const int ilev_in = top_at_1 ? lay : lay + 1;
        const int ilev_out = top_at_1 ? lay + 1 : lay;
        T b_mu0_loc = (T)0;
        T b_fz_t = (T)0, b_fz_w = (T)0, b_fz_g = (T)0;
        T b_fa_t = (T)0, b_fa_w = (T)0, b_fa_g = (T)0;

        if (active) {
            const int idx = (col * nlay + lay) * ngpt + gpt;
            T ts, ws, gs;
            sw_eval_opt_fwd(col, lay, gpt, nlay, ngpt, zero_g, tau, ssa, asym,
                fz_cld_tau, fz_cld_ssa, fz_cld_asy, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on,
                fa_tau, fa_ssa, fa_asy, fa_on, ts, ws, gs);

            const T gamma1 = ((T)8 - ws * ((T)5 + (T)3 * gs)) * (T)0.25;
            const T gamma2 = (T)3 * ws * ((T)1 - gs) * (T)0.25;
            const T k2_raw = (gamma1 - gamma2) * (gamma1 + gamma2);
            const T kval = s_sqrt(s_max(k2_raw, min_k));
            const T ex = s_exp(-ts * kval);
            const T em2 = s_expm1(-(T)2 * ts * kval);
            const T denom_rt = kval * ((T)2 + em2) - gamma1 * em2;
            const T rt0 = (T)1 / denom_rt;
            const T mu0_v = mu0[col * nlay + lay];
            const T mu = s_max(min_mu, mu0_v);
            const T kmu = kval * mu;
            const T dterm_raw = (T)1 - kmu * kmu;
            const T dterm = s_abs(dterm_raw) < eps ? eps : dterm_raw;
            const T rt = ws * rt0 / dterm;
            const T gamma3 = ((T)2 - (T)3 * mu * gs) * (T)0.25;
            const T gamma4 = (T)1 - gamma3;
            const T alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
            const T alpha2 = gamma1 * gamma3 + gamma2 * gamma4;
            const T kg3 = kval * gamma3, kg4 = kval * gamma4;
            const T tnoscat = s_exp(-ts / mu);
            const T omekt = -s_expm1(-(kval + (T)1 / mu) * ts);
            const T g3_ma2 = gamma3 - mu * alpha2;
            const T A_r = (T)2 * kval * g3_ma2 * omekt - ((T)1 + kmu) * (alpha2 - kg3) * em2;
            const T rdir_raw = rt * A_r;
            const T g4_ma1 = gamma4 + mu * alpha1;
            const T A_t = (T)2 * kval * g4_ma1 * (ex - tnoscat) + tnoscat * ((T)1 - kmu) * (alpha1 - kg4) * em2;
            const T tdir_raw = rt * A_t;

            const T r_hi = (T)1 - tnoscat;
            const T r_min = s_min(rdir_raw, r_hi);
            const T rdir = s_max((T)0, r_min);
            const T t_hi = (T)1 - tnoscat - rdir;
            const T t_min = s_min(tdir_raw, t_hi);
            const T tdir = s_max((T)0, t_min);

            T su_bar = mu0_v <= (T)0 ? (T)0 : src_up_bar[lay];
            T sd_bar = mu0_v <= (T)0 ? (T)0 : src_dn_bar[lay];
            const T dir_in = direct[ilev_in];
            const T db_out = direct_bar[ilev_out];

            T rdir_bar = su_bar * dir_in;
            T tdir_bar = sd_bar * dir_in;
            T tnoscat_bar = db_out * dir_in;
            direct_bar[ilev_in] += su_bar * rdir + sd_bar * tdir + db_out * tnoscat;

            // Unwind tdir clamp then rdir clamp
            T tdir_raw_bar = (T)0;
            if (t_min > (T)0) {
                if (tdir_raw <= t_hi) {
                    tdir_raw_bar = tdir_bar;
                } else {
                    tnoscat_bar -= tdir_bar;
                    rdir_bar -= tdir_bar;
                }
            }
            T rdir_raw_bar = (T)0;
            if (r_min > (T)0) {
                if (rdir_raw <= r_hi) {
                    rdir_raw_bar = rdir_bar;
                } else {
                    tnoscat_bar -= rdir_bar;
                }
            }

            T rt_bar = rdir_raw_bar * A_r + tdir_raw_bar * A_t;
            const T At_bar = tdir_raw_bar * rt;
            const T Ar_bar = rdir_raw_bar * rt;

            T kval_bar = (T)0, mu_bar = (T)0, ex_bar = (T)0, em2_bar = (T)0;
            T kmu_bar = (T)0, gamma1_bar = (T)0, gamma2_bar = (T)0, gamma3_bar = (T)0, gamma4_bar = (T)0;
            T alpha1_bar = (T)0, alpha2_bar = (T)0, kg3_bar = (T)0, kg4_bar = (T)0, omekt_bar = (T)0;

            // A_t reverse
            kval_bar += At_bar * (T)2 * g4_ma1 * (ex - tnoscat);
            const T g4_ma1_bar = At_bar * (T)2 * kval * (ex - tnoscat);
            gamma4_bar += g4_ma1_bar;
            mu_bar += g4_ma1_bar * alpha1;
            alpha1_bar += g4_ma1_bar * mu;
            const T ext_bar = At_bar * (T)2 * kval * g4_ma1;
            ex_bar += ext_bar;
            tnoscat_bar -= ext_bar;

            tnoscat_bar += At_bar * ((T)1 - kmu) * (alpha1 - kg4) * em2;
            kmu_bar -= At_bar * tnoscat * (alpha1 - kg4) * em2;
            const T a1_kg4_bar = At_bar * tnoscat * ((T)1 - kmu) * em2;
            alpha1_bar += a1_kg4_bar;
            kg4_bar -= a1_kg4_bar;
            em2_bar += At_bar * tnoscat * ((T)1 - kmu) * (alpha1 - kg4);

            // A_r reverse
            kval_bar += Ar_bar * (T)2 * g3_ma2 * omekt;
            const T g3_ma2_bar = Ar_bar * (T)2 * kval * omekt;
            gamma3_bar += g3_ma2_bar;
            mu_bar -= g3_ma2_bar * alpha2;
            alpha2_bar -= g3_ma2_bar * mu;
            omekt_bar += Ar_bar * (T)2 * kval * g3_ma2;

            kmu_bar -= Ar_bar * (alpha2 - kg3) * em2;
            const T a2_kg3_bar = -Ar_bar * ((T)1 + kmu) * em2;
            alpha2_bar += a2_kg3_bar;
            kg3_bar -= a2_kg3_bar;
            em2_bar -= Ar_bar * ((T)1 + kmu) * (alpha2 - kg3);

            // omekt & tnoscat reverse
            T ts_bar = (T)0, ws_bar = (T)0, gs_bar = (T)0;
            const T arg_ekt_bar = -omekt_bar * ((T)1 - omekt);
            kval_bar += arg_ekt_bar * (-ts);
            mu_bar += arg_ekt_bar * (ts / (mu * mu));
            ts_bar += arg_ekt_bar * (-(kval + (T)1 / mu));

            ts_bar += tnoscat_bar * (-tnoscat / mu);
            mu_bar += tnoscat_bar * (tnoscat * ts / (mu * mu));

            // kg3, kg4, alpha1, alpha2, gamma4, gamma3
            kval_bar += kg3_bar * gamma3 + kg4_bar * gamma4;
            gamma3_bar += kg3_bar * kval;
            gamma4_bar += kg4_bar * kval;

            gamma1_bar += alpha1_bar * gamma4 + alpha2_bar * gamma3;
            gamma2_bar += alpha1_bar * gamma3 + alpha2_bar * gamma4;
            gamma3_bar += alpha1_bar * gamma2 + alpha2_bar * gamma1;
            gamma4_bar += alpha1_bar * gamma1 + alpha2_bar * gamma2;

            gamma3_bar -= gamma4_bar;
            mu_bar += gamma3_bar * (-(T)0.75 * gs);
            gs_bar += gamma3_bar * (-(T)0.75 * mu);

            // rt, dterm, kmu, mu
            ws_bar += rt_bar * (rt0 / dterm);
            T rt0_bar = rt_bar * (ws / dterm);
            const T dterm_bar = -rt_bar * (rt / dterm);
            if (s_abs(dterm_raw) >= eps) kmu_bar += dterm_bar * (-(T)2 * kmu);
            kval_bar += kmu_bar * mu;
            mu_bar += kmu_bar * kval;
            if (mu0_v > min_mu) b_mu0_loc += mu_bar;

            // tdif, rdif, rt0, em2, ex, kval, gamma2, gamma1
            rt0_bar += tdif_bar[lay] * ((T)2 * kval * ex) + rdif_bar[lay] * (-gamma2 * em2);
            kval_bar += tdif_bar[lay] * ((T)2 * rt0 * ex);
            ex_bar += tdif_bar[lay] * ((T)2 * rt0 * kval);
            gamma2_bar += rdif_bar[lay] * (-rt0 * em2);
            em2_bar += rdif_bar[lay] * (-rt0 * gamma2);

            const T denom_bar = -rt0_bar * rt0 * rt0;
            kval_bar += denom_bar * ((T)2 + em2);
            em2_bar += denom_bar * (kval - gamma1);
            gamma1_bar += denom_bar * (-em2);

            const T arg2_bar = em2_bar * ((T)1 + em2);
            ts_bar += arg2_bar * (-(T)2 * kval);
            kval_bar += arg2_bar * (-(T)2 * ts);

            ts_bar += ex_bar * (-kval * ex);
            kval_bar += ex_bar * (-ts * ex);

            if (k2_raw > min_k) {
                const T k2_bar = kval_bar * ((T)0.5 / kval);
                gamma1_bar += k2_bar * ((T)2 * gamma1);
                gamma2_bar += k2_bar * (-(T)2 * gamma2);
            }

            ws_bar += gamma2_bar * ((T)0.75 * ((T)1 - gs));
            gs_bar += gamma2_bar * (-(T)0.75 * ws);
            ws_bar += gamma1_bar * (-(T)0.25 * ((T)5 + (T)3 * gs));
            gs_bar += gamma1_bar * (-(T)0.75 * ws);

            // Unwind delta-scaling + cloud/aerosol combination
            if (fz_on) {
                const int fz_band = (col * nlay + lay) * fz_nband + fz_gpt_bands[gpt];
                const T m = fz_have_mask ? (T)fz_mask[idx] : (T)1;
                const T tc = fz_cld_tau[fz_band] * m;
                const T wc = fz_cld_ssa[fz_band];
                const T gc = fz_cld_asy[fz_band];
                const T tg = tau[idx], wg = ssa[idx];
                const T gas_sc = tg * wg;
                const T cld_sc = tc * wc;
                T ta = (T)0, wa = (T)0, ga = (T)0, aer_sc = (T)0;
                T total_tau, scatter, gscatter;
                if (fa_on) {
                    ta = fa_tau[fz_band]; wa = fa_ssa[fz_band]; ga = fa_asy[fz_band];
                    aer_sc = ta * wa;
                    total_tau = tg + ta + tc;
                    scatter = gas_sc + aer_sc + cld_sc;
                    gscatter = aer_sc * ga + cld_sc * gc;
                } else {
                    total_tau = tg + tc;
                    scatter = gas_sc + cld_sc;
                    gscatter = cld_sc * gc;
                }
                const T den_t = s_max(fz_floor, total_tau);
                const T total_ssa = scatter / den_t;
                const T den_s = s_max(fz_floor, scatter);
                const T total_g = gscatter / den_s;
                const T f = total_g * total_g;
                const T wf = total_ssa * f;
                const T omwf = (T)1 - wf;
                const T omf = (T)1 - f;
                const T den_w = s_max(fz_floor, omwf);
                const T den_g = s_max(fz_floor, omf);

                // gs = (total_g - f) / max(floor, 1 - f)
                T total_g_bar = gs_bar / den_g;
                T f_bar = -gs_bar / den_g;
                if (omf > fz_floor) f_bar += gs_bar * (gs / omf);

                // ws = (total_ssa - wf) / max(floor, 1 - wf)
                T total_ssa_bar = ws_bar / den_w;
                T wf_bar = -ws_bar / den_w;
                if (omwf > fz_floor) wf_bar += ws_bar * (ws / omwf);

                // ts = total_tau * (1 - wf)
                T total_tau_bar = ts_bar * omwf;
                wf_bar -= ts_bar * total_tau;

                // wf = total_ssa * f; f = total_g^2
                total_ssa_bar += wf_bar * f;
                f_bar += wf_bar * total_ssa;
                total_g_bar += f_bar * ((T)2 * total_g);

                // total_g = gscatter / max(floor, scatter)
                const T gscatter_bar = total_g_bar / den_s;
                T scatter_bar = (scatter > fz_floor) ? (-total_g_bar * total_g / scatter) : (T)0;

                // total_ssa = scatter / max(floor, total_tau)
                scatter_bar += total_ssa_bar / den_t;
                if (total_tau > fz_floor) total_tau_bar -= total_ssa_bar * total_ssa / total_tau;

                // gscatter, scatter, total_tau -> gas, cloud, aerosol
                const T cld_sc_bar = scatter_bar + gscatter_bar * gc;
                b_fz_g = gscatter_bar * cld_sc;
                b_fz_w = cld_sc_bar * tc;
                const T tc_bar = total_tau_bar + cld_sc_bar * wc;
                b_fz_t = tc_bar * m;

                const T gas_sc_bar = scatter_bar;
                b_tau[idx] = total_tau_bar + gas_sc_bar * wg;
                b_ssa[idx] = gas_sc_bar * tg;

                if (fa_on) {
                    const T aer_sc_bar = scatter_bar + gscatter_bar * ga;
                    b_fa_g = gscatter_bar * aer_sc;
                    b_fa_w = aer_sc_bar * ta;
                    b_fa_t = total_tau_bar + aer_sc_bar * wa;
                }
            } else {
                b_tau[idx] = ts_bar;
                b_ssa[idx] = ws_bar;
                if (!zero_g) b_asym[idx] = gs_bar;
            }
        }

        // Deterministic block reduction for layer `lay` (ZERO ATOMICS!)
        __syncthreads();
        if (gl < gpt_tile) {
            s_v0[gl] = b_mu0_loc;
            if (fz_on) {
                s_v1[gl] = b_fz_t; s_v2[gl] = b_fz_w; s_v3[gl] = b_fz_g;
                if (fa_on) {
                    s_v4[gl] = b_fa_t; s_v5[gl] = b_fa_w; s_v6[gl] = b_fa_g;
                }
            }
        }
        __syncthreads();
        if (gl == 0) {
            const int cell = col * nlay + lay;
            T mu_acc = accumulate ? b_mu0[cell] : (T)0;
            for (int g = 0; g < n_valid; ++g) mu_acc += s_v0[g];
            b_mu0[cell] = mu_acc;

            if (fz_on) {
                const int bbase = cell * fz_nband;
                if (!accumulate) {
                    for (int b = 0; b < fz_nband; ++b) {
                        b_fz_cld_tau[bbase + b] = (T)0;
                        b_fz_cld_ssa[bbase + b] = (T)0;
                        b_fz_cld_asy[bbase + b] = (T)0;
                    }
                    if (fa_on) {
                        for (int b = 0; b < fz_nband; ++b) {
                            b_fa_tau[bbase + b] = (T)0;
                            b_fa_ssa[bbase + b] = (T)0;
                            b_fa_asy[bbase + b] = (T)0;
                        }
                    }
                }
                for (int g = 0; g < n_valid; ++g) {
                    const int b = s_i0[g];
                    b_fz_cld_tau[bbase + b] += s_v1[g];
                    b_fz_cld_ssa[bbase + b] += s_v2[g];
                    b_fz_cld_asy[bbase + b] += s_v3[g];
                    if (fa_on) {
                        b_fa_tau[bbase + b] += s_v4[g];
                        b_fa_ssa[bbase + b] += s_v5[g];
                        b_fa_asy[bbase + b] += s_v6[g];
                    }
                }
            }
        }
    }

    // Reverse top incident flux: direct[top] = inc_flux[spec] * mu0[col, top_lay]
    T b_mu0_top = (T)0;
    if (active) {
        b_inc_flux[spec] = direct_bar[top] * mu0[col * nlay + top_lay];
        b_mu0_top = direct_bar[top] * inc_flux[spec];
    }
    __syncthreads();
    if (gl < gpt_tile) s_v0[gl] = b_mu0_top;
    __syncthreads();
    if (gl == 0) {
        const int cell_top = col * nlay + top_lay;
        T mu_acc = b_mu0[cell_top];
        for (int g = 0; g < n_valid; ++g) mu_acc += s_v0[g];
        b_mu0[cell_top] = mu_acc;
    }
}

extern "C" __global__ void sw_2stream_fwd_f64(
    const double* tau, const double* ssa, const double* asym,
    const double* mu0, const double* sfc_alb_dir, const double* sfc_alb_dif, const double* inc_flux,
    double* part_up, double* part_dn, double* part_dir,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int zero_g, int warp_fold,
    const double* fz_cld_tau, const double* fz_cld_ssa, const double* fz_cld_asy,
    const int* fz_gpt_bands, const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const double* fa_tau, const double* fa_ssa, const double* fa_asy, int fa_on) {
    sw_2stream_fwd_impl<double>(
        tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux, part_up, part_dn, part_dir,
        ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, zero_g, warp_fold,
        fz_cld_tau, fz_cld_ssa, fz_cld_asy, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on,
        fa_tau, fa_ssa, fa_asy, fa_on);
}

extern "C" __global__ void sw_2stream_tlm_f32(
    const float* tau, const float* ssa, const float* asym,
    const float* mu0, const float* sfc_alb_dir, const float* sfc_alb_dif, const float* inc_flux,
    const float* d_tau, const float* d_ssa, const float* d_asym,
    const float* d_mu0, const float* d_sfc_alb_dir, const float* d_sfc_alb_dif, const float* d_inc_flux,
    float* d_part_up, float* d_part_dn, float* d_part_dir,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int zero_g, int warp_fold,
    const float* fz_cld_tau, const float* fz_cld_ssa, const float* fz_cld_asy,
    const float* d_fz_cld_tau, const float* d_fz_cld_ssa, const float* d_fz_cld_asy,
    const int* fz_gpt_bands, const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const float* fa_tau, const float* fa_ssa, const float* fa_asy,
    const float* d_fa_tau, const float* d_fa_ssa, const float* d_fa_asy, int fa_on) {
    sw_2stream_tlm_impl<float>(
        tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux,
        d_tau, d_ssa, d_asym, d_mu0, d_sfc_alb_dir, d_sfc_alb_dif, d_inc_flux,
        d_part_up, d_part_dn, d_part_dir,
        ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, zero_g, warp_fold,
        fz_cld_tau, fz_cld_ssa, fz_cld_asy, d_fz_cld_tau, d_fz_cld_ssa, d_fz_cld_asy,
        fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on,
        fa_tau, fa_ssa, fa_asy, d_fa_tau, d_fa_ssa, d_fa_asy, fa_on);
}

extern "C" __global__ void sw_2stream_tlm_f64(
    const double* tau, const double* ssa, const double* asym,
    const double* mu0, const double* sfc_alb_dir, const double* sfc_alb_dif, const double* inc_flux,
    const double* d_tau, const double* d_ssa, const double* d_asym,
    const double* d_mu0, const double* d_sfc_alb_dir, const double* d_sfc_alb_dif, const double* d_inc_flux,
    double* d_part_up, double* d_part_dn, double* d_part_dir,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int zero_g, int warp_fold,
    const double* fz_cld_tau, const double* fz_cld_ssa, const double* fz_cld_asy,
    const double* d_fz_cld_tau, const double* d_fz_cld_ssa, const double* d_fz_cld_asy,
    const int* fz_gpt_bands, const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const double* fa_tau, const double* fa_ssa, const double* fa_asy,
    const double* d_fa_tau, const double* d_fa_ssa, const double* d_fa_asy, int fa_on) {
    sw_2stream_tlm_impl<double>(
        tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux,
        d_tau, d_ssa, d_asym, d_mu0, d_sfc_alb_dir, d_sfc_alb_dif, d_inc_flux,
        d_part_up, d_part_dn, d_part_dir,
        ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, zero_g, warp_fold,
        fz_cld_tau, fz_cld_ssa, fz_cld_asy, d_fz_cld_tau, d_fz_cld_ssa, d_fz_cld_asy,
        fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on,
        fa_tau, fa_ssa, fa_asy, d_fa_tau, d_fa_ssa, d_fa_asy, fa_on);
}

extern "C" __global__ void sw_2stream_adj_f32(
    const float* tau, const float* ssa, const float* asym,
    const float* mu0, const float* sfc_alb_dir, const float* sfc_alb_dif, const float* inc_flux,
    const float* b_part_up, const float* b_part_dn, const float* b_part_dir,
    float* b_tau, float* b_ssa, float* b_asym,
    float* b_mu0, float* b_sfc_alb_dir, float* b_sfc_alb_dif, float* b_inc_flux,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int zero_g, int warp_fold,
    const float* fz_cld_tau, const float* fz_cld_ssa, const float* fz_cld_asy,
    float* b_fz_cld_tau, float* b_fz_cld_ssa, float* b_fz_cld_asy,
    const int* fz_gpt_bands, const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const float* fa_tau, const float* fa_ssa, const float* fa_asy,
    float* b_fa_tau, float* b_fa_ssa, float* b_fa_asy, int fa_on, int accumulate) {
    sw_2stream_adj_impl<float>(
        tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux,
        b_part_up, b_part_dn, b_part_dir, b_tau, b_ssa, b_asym,
        b_mu0, b_sfc_alb_dir, b_sfc_alb_dif, b_inc_flux,
        ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, zero_g, warp_fold,
        fz_cld_tau, fz_cld_ssa, fz_cld_asy, b_fz_cld_tau, b_fz_cld_ssa, b_fz_cld_asy,
        fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on,
        fa_tau, fa_ssa, fa_asy, b_fa_tau, b_fa_ssa, b_fa_asy, fa_on, accumulate);
}

extern "C" __global__ void sw_2stream_adj_f64(
    const double* tau, const double* ssa, const double* asym,
    const double* mu0, const double* sfc_alb_dir, const double* sfc_alb_dif, const double* inc_flux,
    const double* b_part_up, const double* b_part_dn, const double* b_part_dir,
    double* b_tau, double* b_ssa, double* b_asym,
    double* b_mu0, double* b_sfc_alb_dir, double* b_sfc_alb_dif, double* b_inc_flux,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1, int zero_g, int warp_fold,
    const double* fz_cld_tau, const double* fz_cld_ssa, const double* fz_cld_asy,
    double* b_fz_cld_tau, double* b_fz_cld_ssa, double* b_fz_cld_asy,
    const int* fz_gpt_bands, const unsigned char* fz_mask, int fz_nband, int fz_have_mask, int fz_on,
    const double* fa_tau, const double* fa_ssa, const double* fa_asy,
    double* b_fa_tau, double* b_fa_ssa, double* b_fa_asy, int fa_on, int accumulate) {
    sw_2stream_adj_impl<double>(
        tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux,
        b_part_up, b_part_dn, b_part_dir, b_tau, b_ssa, b_asym,
        b_mu0, b_sfc_alb_dir, b_sfc_alb_dif, b_inc_flux,
        ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, zero_g, warp_fold,
        fz_cld_tau, fz_cld_ssa, fz_cld_asy, b_fz_cld_tau, b_fz_cld_ssa, b_fz_cld_asy,
        fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on,
        fa_tau, fa_ssa, fa_asy, b_fa_tau, b_fa_ssa, b_fa_asy, fa_on, accumulate);
}
"""


# =============================================================================
# Module Caches
# =============================================================================

@lru_cache(maxsize=None)
def _mod_compact(dev_id: int):
    with cp.cuda.Device(dev_id):
        return cp.RawModule(code=_CUDA_COMPACT_SRC, options=("-std=c++17",))


@lru_cache(maxsize=None)
def _mod_gas(dev_id: int):
    with cp.cuda.Device(dev_id):
        return cp.RawModule(code=_CUDA_GAS_OPTICS_SRC, options=("-std=c++17",))


@lru_cache(maxsize=None)
def _mod_lw(dev_id: int):
    with cp.cuda.Device(dev_id):
        return cp.RawModule(code=_CUDA_LW_SRC, options=("-std=c++17",))


@lru_cache(maxsize=None)
def _mod_sw(dev_id: int):
    with cp.cuda.Device(dev_id):
        return cp.RawModule(code=_CUDA_SW_SRC, options=("-std=c++17",))


def _dev() -> int:
    return int(cp.cuda.Device().id)


def _as_c(a, dtype):
    return cp.ascontiguousarray(cp.asarray(a, dtype=dtype))


# =============================================================================
# 1. arwen_bound_cloud_sizes
# =============================================================================

def bound_cloud_sizes_fwd(
    clwp, ciwp, reliq, dgice, weight,
    liq_lwr: float, liq_upr: float, ice_lwr: float, ice_upr: float,
    *, fp64: bool = False,
):
    if not fp64:
        from arwen_global.core import rrtmgp as _r
        key = _r._cache_device_key(cp)
        kern = _r._BOUND_SIZES_KERNELS.get(key)
        if kern is None:
            # the engine's source and options; compiled here, never stored in the engine's cache
            kern = cp.RawKernel(_r._BOUND_SIZES_SOURCE, "arwen_bound_cloud_sizes",
                                options=("-fmad=false",))
        clwp = _as_c(clwp, cp.float32)
        ciwp = _as_c(ciwp, cp.float32)
        reliq = _as_c(reliq, cp.float32)
        dgice = _as_c(dgice, cp.float32)
        weight = _as_c(weight, cp.float32)
        ncol, nlay = clwp.shape
        clwp_o = cp.empty_like(clwp)
        ciwp_o = cp.empty_like(ciwp)
        reliq_o = cp.empty_like(reliq)
        dgice_o = cp.empty_like(dgice)
        la_o = cp.empty(clwp.shape, dtype=cp.bool_)
        ia_o = cp.empty(clwp.shape, dtype=cp.bool_)
        counts = cp.zeros((12,), dtype=cp.int64)
        null = np.uint64(0)
        threads = 128
        kern(((ncol + threads - 1) // threads,), (threads,), (
            clwp, ciwp, reliq, dgice, weight, null, null,
            clwp_o, ciwp_o, reliq_o, dgice_o, la_o, ia_o, null, null,
            counts, np.int64(ncol), np.int32(nlay),
            np.float32(liq_lwr), np.float32(liq_upr),
            np.float32(ice_lwr), np.float32(ice_upr), np.int32(0),
        ))
        return clwp_o, ciwp_o, reliq_o, dgice_o
    clwp = _as_c(clwp, cp.float64)
    ciwp = _as_c(ciwp, cp.float64)
    reliq = _as_c(reliq, cp.float64)
    dgice = _as_c(dgice, cp.float64)
    clwp_o = cp.empty_like(clwp)
    ciwp_o = cp.empty_like(ciwp)
    reliq_o = cp.empty_like(reliq)
    dgice_o = cp.empty_like(dgice)
    n = clwp.size
    threads = 256
    _mod_compact(_dev()).get_function("bcs_fwd_f64")(
        ((n + threads - 1) // threads,), (threads,), (
            clwp, ciwp, reliq, dgice, clwp_o, ciwp_o, reliq_o, dgice_o,
            np.int64(n), np.float64(liq_lwr), np.float64(liq_upr),
            np.float64(ice_lwr), np.float64(ice_upr),
        ))
    return clwp_o, ciwp_o, reliq_o, dgice_o


def bound_cloud_sizes_tlm(
    clwp, ciwp, reliq, dgice, d_clwp, d_ciwp, d_reliq, d_dgice,
    liq_lwr: float, liq_upr: float, ice_lwr: float, ice_upr: float,
    *, fp64: bool = False,
):
    dt = cp.float64 if fp64 else cp.float32
    sc = np.float64 if fp64 else np.float32
    fn = "bcs_tlm_f64" if fp64 else "bcs_tlm_f32"
    clwp, ciwp, reliq, dgice = (_as_c(x, dt) for x in (clwp, ciwp, reliq, dgice))
    d_clwp, d_ciwp, d_reliq, d_dgice = (_as_c(x, dt) for x in (d_clwp, d_ciwp, d_reliq, d_dgice))
    d_clwp_o = cp.empty_like(clwp)
    d_ciwp_o = cp.empty_like(ciwp)
    d_reliq_o = cp.empty_like(reliq)
    d_dgice_o = cp.empty_like(dgice)
    n = clwp.size
    threads = 256
    _mod_compact(_dev()).get_function(fn)(
        ((n + threads - 1) // threads,), (threads,), (
            clwp, ciwp, reliq, dgice, d_clwp, d_ciwp, d_reliq, d_dgice,
            d_clwp_o, d_ciwp_o, d_reliq_o, d_dgice_o,
            np.int64(n), sc(liq_lwr), sc(liq_upr), sc(ice_lwr), sc(ice_upr),
        ))
    return d_clwp_o, d_ciwp_o, d_reliq_o, d_dgice_o


def bound_cloud_sizes_adj(
    clwp, ciwp, reliq, dgice, b_clwp_o, b_ciwp_o, b_reliq_o, b_dgice_o,
    liq_lwr: float, liq_upr: float, ice_lwr: float, ice_upr: float,
    *, fp64: bool = False,
):
    dt = cp.float64 if fp64 else cp.float32
    sc = np.float64 if fp64 else np.float32
    fn = "bcs_adj_f64" if fp64 else "bcs_adj_f32"
    clwp, ciwp, reliq, dgice = (_as_c(x, dt) for x in (clwp, ciwp, reliq, dgice))
    b_clwp_o, b_ciwp_o, b_reliq_o, b_dgice_o = (_as_c(x, dt) for x in (b_clwp_o, b_ciwp_o, b_reliq_o, b_dgice_o))
    b_clwp = cp.empty_like(clwp)
    b_ciwp = cp.empty_like(ciwp)
    b_reliq = cp.empty_like(reliq)
    b_dgice = cp.empty_like(dgice)
    n = clwp.size
    threads = 256
    _mod_compact(_dev()).get_function(fn)(
        ((n + threads - 1) // threads,), (threads,), (
            clwp, ciwp, reliq, dgice, b_clwp_o, b_ciwp_o, b_reliq_o, b_dgice_o,
            b_clwp, b_ciwp, b_reliq, b_dgice,
            np.int64(n), sc(liq_lwr), sc(liq_upr), sc(ice_lwr), sc(ice_upr),
        ))
    return b_clwp, b_ciwp, b_reliq, b_dgice


# =============================================================================
# 2. cam_ozone
# =============================================================================

def cam_ozone_fwd(
    play, col0: int, column_lat, clat, plev, table, *, fp64: bool = False
):
    ncol, nlay = int(play.shape[0]), int(play.shape[1])
    out = cp.empty(ncol * nlay, dtype=cp.float64)
    threads = 256
    blocks = (ncol * nlay + threads - 1) // threads
    column_lat = _as_c(column_lat, cp.float32)
    clat = _as_c(clat, cp.float32)
    plev = _as_c(plev, cp.float64)
    table = _as_c(table, cp.float64)
    if not fp64:
        from arwen_global.core.rrtmgp import _cam_ozone_kernel
        play = _as_c(play, cp.float32)
        _cam_ozone_kernel()((blocks,), (threads,), (
            play, np.int32(ncol), np.int32(nlay), np.int32(col0),
            column_lat, clat, np.int32(clat.size), plev, np.int32(plev.size),
            table, out,
        ))
        return out
    play = _as_c(play, cp.float64)
    _mod_compact(_dev()).get_function("cam_ozone_fwd_f64")(
        (blocks,), (threads,), (
            play, np.int32(ncol), np.int32(nlay), np.int32(col0),
            column_lat, clat, np.int32(clat.size), plev, np.int32(plev.size),
            table, out,
        ))
    return out


def cam_ozone_tlm(
    play, d_play, col0: int, column_lat, clat, plev, table, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    fn = "cam_ozone_tlm_f64" if fp64 else "cam_ozone_tlm_f32"
    ncol, nlay = int(play.shape[0]), int(play.shape[1])
    d_out = cp.empty(ncol * nlay, dtype=cp.float64)
    threads = 256
    blocks = (ncol * nlay + threads - 1) // threads
    _mod_compact(_dev()).get_function(fn)(
        (blocks,), (threads,), (
            _as_c(play, dt), _as_c(d_play, dt), np.int32(ncol), np.int32(nlay), np.int32(col0),
            _as_c(column_lat, cp.float32), _as_c(clat, cp.float32), np.int32(clat.size),
            _as_c(plev, cp.float64), np.int32(plev.size), _as_c(table, cp.float64), d_out,
        ))
    return d_out


def cam_ozone_adj(
    play, b_out, col0: int, column_lat, clat, plev, table, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    fn = "cam_ozone_adj_f64" if fp64 else "cam_ozone_adj_f32"
    ncol, nlay = int(play.shape[0]), int(play.shape[1])
    b_play = cp.empty((ncol, nlay), dtype=dt)
    threads = 256
    blocks = (ncol * nlay + threads - 1) // threads
    _mod_compact(_dev()).get_function(fn)(
        (blocks,), (threads,), (
            _as_c(play, dt), _as_c(b_out, cp.float64), np.int32(ncol), np.int32(nlay), np.int32(col0),
            _as_c(column_lat, cp.float32), _as_c(clat, cp.float32), np.int32(clat.size),
            _as_c(plev, cp.float64), np.int32(plev.size), _as_c(table, cp.float64), b_play,
        ))
    return b_play


# =============================================================================
# 3. rrtmgp_interpolation_prepass
# =============================================================================

def interpolation_prepass_fwd(
    play, tlay, press_ref, temp_ref, press_ref_trop: float, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    sc = np.float64 if fp64 else np.float32
    play = _as_c(play, dt)
    tlay = _as_c(tlay, dt)
    press_ref = _as_c(press_ref, dt)
    temp_ref = _as_c(temp_ref, dt)
    iatm = cp.empty(play.shape, dtype=cp.int32)
    jt = cp.empty(play.shape, dtype=cp.int32)
    jp = cp.empty(play.shape, dtype=cp.int32)
    ftemp = cp.empty(play.shape, dtype=dt)
    fpress = cp.empty(play.shape, dtype=dt)
    n = play.size
    threads = 256
    blocks = (n + threads - 1) // threads
    if not fp64:
        from arwen_global.core.kernels import get_kernel
        get_kernel("rrtmgp_gas", "rrtmgp_interpolation_prepass")(
            (blocks,), (threads,), (
                play, tlay, press_ref, temp_ref, sc(press_ref_trop),
                iatm, jt, jp, ftemp, fpress,
                np.int32(n), np.int32(temp_ref.size), np.int32(press_ref.size),
            ))
    else:
        _mod_compact(_dev()).get_function("interp_prepass_fwd_f64")(
            (blocks,), (threads,), (
                play, tlay, press_ref, temp_ref, sc(press_ref_trop),
                iatm, jt, jp, ftemp, fpress,
                np.int32(n), np.int32(temp_ref.size), np.int32(press_ref.size),
            ))
    return iatm, jt, jp, ftemp, fpress


def interpolation_prepass_tlm(
    play, d_play, d_tlay, press_ref, temp_ref, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    fn = "interp_prepass_tlm_f64" if fp64 else "interp_prepass_tlm_f32"
    play = _as_c(play, dt)
    d_ftemp = cp.empty(play.shape, dtype=dt)
    d_fpress = cp.empty(play.shape, dtype=dt)
    n = play.size
    threads = 256
    _mod_compact(_dev()).get_function(fn)(
        ((n + threads - 1) // threads,), (threads,), (
            play, _as_c(d_play, dt), _as_c(d_tlay, dt),
            _as_c(press_ref, dt), _as_c(temp_ref, dt),
            d_ftemp, d_fpress,
            np.int32(n), np.int32(temp_ref.size), np.int32(press_ref.size),
        ))
    return d_ftemp, d_fpress


def interpolation_prepass_adj(
    play, b_ftemp, b_fpress, press_ref, temp_ref, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    fn = "interp_prepass_adj_f64" if fp64 else "interp_prepass_adj_f32"
    play = _as_c(play, dt)
    b_play = cp.empty(play.shape, dtype=dt)
    b_tlay = cp.empty(play.shape, dtype=dt)
    n = play.size
    threads = 256
    _mod_compact(_dev()).get_function(fn)(
        ((n + threads - 1) // threads,), (threads,), (
            play, _as_c(b_ftemp, dt), _as_c(b_fpress, dt),
            _as_c(press_ref, dt), _as_c(temp_ref, dt),
            b_play, b_tlay,
            np.int32(n), np.int32(temp_ref.size), np.int32(press_ref.size),
        ))
    return b_play, b_tlay


# =============================================================================
# 4. rrtmgp_gas_vmr_fill
# =============================================================================

def gas_vmr_fill_fwd(
    qv, o3, trace_index, trace_value, h2o_scale: float,
    h2o_index: int, o3_index: int, nslot: int, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    sc = np.float64 if fp64 else np.float32
    qv = _as_c(qv, dt)
    o3 = _as_c(o3, cp.float64)
    trace_index = _as_c(trace_index, cp.int32)
    trace_value = _as_c(trace_value, dt)
    vmr = cp.empty((*qv.shape, int(nslot)), dtype=dt)
    ncells = qv.size
    threads = 256
    blocks = (ncells + threads - 1) // threads
    if not fp64:
        from arwen_global.core.kernels import get_kernel
        get_kernel("rrtmgp_gas", "rrtmgp_gas_vmr_fill")(
            (blocks,), (threads,), (
                qv, o3, trace_index, trace_value, vmr,
                sc(h2o_scale), np.int32(h2o_index), np.int32(o3_index),
                np.int32(trace_index.size), np.int32(ncells), np.int32(nslot),
            ))
    else:
        _mod_compact(_dev()).get_function("gas_vmr_fill_fwd_f64")(
            (blocks,), (threads,), (
                qv, o3, trace_index, trace_value, vmr,
                sc(h2o_scale), np.int32(h2o_index), np.int32(o3_index),
                np.int32(trace_index.size), np.int32(ncells), np.int32(nslot),
            ))
    return vmr


def gas_vmr_fill_tlm(
    d_qv, d_o3, trace_index, h2o_scale: float,
    h2o_index: int, o3_index: int, nslot: int, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    sc = np.float64 if fp64 else np.float32
    fn = "gas_vmr_fill_tlm_f64" if fp64 else "gas_vmr_fill_tlm_f32"
    d_qv = _as_c(d_qv, dt)
    d_o3 = _as_c(d_o3, cp.float64)
    trace_index = _as_c(trace_index, cp.int32)
    d_vmr = cp.empty((*d_qv.shape, int(nslot)), dtype=dt)
    ncells = d_qv.size
    threads = 256
    _mod_compact(_dev()).get_function(fn)(
        ((ncells + threads - 1) // threads,), (threads,), (
            d_qv, d_o3, trace_index, d_vmr,
            sc(h2o_scale), np.int32(h2o_index), np.int32(o3_index),
            np.int32(trace_index.size), np.int32(ncells), np.int32(nslot),
        ))
    return d_vmr


def gas_vmr_fill_adj(
    b_vmr, trace_index, h2o_scale: float,
    h2o_index: int, o3_index: int, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    sc = np.float64 if fp64 else np.float32
    fn = "gas_vmr_fill_adj_f64" if fp64 else "gas_vmr_fill_adj_f32"
    b_vmr = _as_c(b_vmr, dt)
    trace_index = _as_c(trace_index, cp.int32)
    ncol, nlay, nslot = b_vmr.shape
    ncells = ncol * nlay
    b_qv = cp.empty((ncol, nlay), dtype=dt)
    b_o3 = cp.empty((ncells,), dtype=cp.float64)
    threads = 256
    _mod_compact(_dev()).get_function(fn)(
        ((ncells + threads - 1) // threads,), (threads,), (
            b_vmr, trace_index, b_qv, b_o3,
            sc(h2o_scale), np.int32(h2o_index), np.int32(o3_index),
            np.int32(trace_index.size), np.int32(ncells), np.int32(nslot),
        ))
    return b_qv, b_o3


# =============================================================================
# 5. rrtmgp_gas_optics
# =============================================================================

def gas_optics_fwd(
    play, plev, tlay, vmr, iatm, jt, jp, ftemp, fpress,
    table_args: tuple, scalars: tuple, *, fp64: bool = False
):
    """Run gas optics forward.
    table_args = (vmr_ref, flavor, gpoint_flavor, kmajor, kminor_lower, kminor_upper,
                  minor_limits_lower, minor_limits_upper, density_lower, density_upper,
                  complement_lower, complement_upper, idx_minor_lower, idx_minor_upper,
                  idx_scaling_lower, idx_scaling_upper, kminor_start_lower, kminor_start_upper,
                  minor_gpt_start_lower, minor_gpt_list_lower,
                  minor_gpt_start_upper, minor_gpt_list_upper, rayleigh)
    scalars = (ncol, nlay, ngas, nflav, ngpt, ntemp, npres, neta,
               nk_lower, nk_upper, idx_h2o, is_sw, nminor_lower, nminor_upper)
    """
    dt = cp.float64 if fp64 else cp.float32
    (ncol, nlay, ngas, nflav, ngpt, ntemp, npres, neta,
     nk_lower, nk_upper, idx_h2o, is_sw, nminor_lower, nminor_upper) = [int(x) for x in scalars]
    play, plev, tlay, vmr, ftemp, fpress = (_as_c(x, dt) for x in (play, plev, tlay, vmr, ftemp, fpress))
    iatm, jt, jp = (_as_c(x, cp.int32) for x in (iatm, jt, jp))
    targs = tuple(_as_c(x, dt) if x.dtype.kind == "f" else cp.ascontiguousarray(x) for x in table_args)
    tau = cp.empty((ncol, nlay, ngpt), dtype=dt)
    ssa = cp.empty((ncol, nlay, ngpt), dtype=dt) if is_sw else cp.empty((1,), dtype=dt)
    threads = min(64, ngpt)
    blocks = ncol * nlay
    itemsize = 8 if fp64 else 4
    shared = itemsize * max(nminor_lower, nminor_upper)
    i32_scalars = tuple(np.int32(x) for x in scalars)
    if not fp64:
        from arwen_global.core.kernels import get_kernel
        get_kernel("rrtmgp_gas", "rrtmgp_gas_optics")(
            (blocks,), (threads,), (
                play, plev, tlay, vmr, iatm, jt, jp, ftemp, fpress,
                *targs, tau, ssa, *i32_scalars,
            ), shared_mem=shared)
    else:
        _mod_gas(_dev()).get_function("gas_optics_fwd_f64")(
            (blocks,), (threads,), (
                play, plev, tlay, vmr, iatm, jt, jp, ftemp, fpress,
                *targs, tau, ssa, *i32_scalars,
            ), shared_mem=shared)
    return (tau, ssa) if is_sw else (tau,)


def gas_optics_tlm(
    play, plev, tlay, vmr, iatm, jt, jp, ftemp, fpress,
    d_play, d_plev, d_tlay, d_vmr, d_ftemp, d_fpress,
    table_args: tuple, scalars: tuple, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    fn = "gas_optics_tlm_f64" if fp64 else "gas_optics_tlm_f32"
    (ncol, nlay, ngas, nflav, ngpt, ntemp, npres, neta,
     nk_lower, nk_upper, idx_h2o, is_sw, nminor_lower, nminor_upper) = [int(x) for x in scalars]
    play, plev, tlay, vmr, ftemp, fpress = (_as_c(x, dt) for x in (play, plev, tlay, vmr, ftemp, fpress))
    d_play, d_plev, d_tlay, d_vmr, d_ftemp, d_fpress = (_as_c(x, dt) for x in (d_play, d_plev, d_tlay, d_vmr, d_ftemp, d_fpress))
    iatm, jt, jp = (_as_c(x, cp.int32) for x in (iatm, jt, jp))
    targs = tuple(_as_c(x, dt) if x.dtype.kind == "f" else cp.ascontiguousarray(x) for x in table_args)
    d_tau = cp.empty((ncol, nlay, ngpt), dtype=dt)
    d_ssa = cp.empty((ncol, nlay, ngpt), dtype=dt) if is_sw else cp.empty((1,), dtype=dt)
    threads = min(64, ngpt)
    blocks = ncol * nlay
    itemsize = 8 if fp64 else 4
    shared = 2 * itemsize * max(nminor_lower, nminor_upper)
    i32_scalars = tuple(np.int32(x) for x in scalars)
    _mod_gas(_dev()).get_function(fn)(
        (blocks,), (threads,), (
            play, plev, tlay, vmr, iatm, jt, jp, ftemp, fpress,
            d_play, d_plev, d_tlay, d_vmr, d_ftemp, d_fpress,
            *targs, d_tau, d_ssa, *i32_scalars,
        ), shared_mem=shared)
    return (d_tau, d_ssa) if is_sw else (d_tau,)


def gas_optics_adj(
    play, plev, tlay, vmr, iatm, jt, jp, ftemp, fpress,
    b_tau, b_ssa,
    table_args: tuple, scalars: tuple, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    fn = "gas_optics_adj_f64" if fp64 else "gas_optics_adj_f32"
    fn_plev = "assemble_plev_bar_f64" if fp64 else "assemble_plev_bar_f32"
    (ncol, nlay, ngas, nflav, ngpt, ntemp, npres, neta,
     nk_lower, nk_upper, idx_h2o, is_sw, nminor_lower, nminor_upper) = [int(x) for x in scalars]
    play, plev, tlay, vmr, ftemp, fpress = (_as_c(x, dt) for x in (play, plev, tlay, vmr, ftemp, fpress))
    iatm, jt, jp = (_as_c(x, cp.int32) for x in (iatm, jt, jp))
    targs = tuple(_as_c(x, dt) if x.dtype.kind == "f" else cp.ascontiguousarray(x) for x in table_args)
    b_tau = _as_c(b_tau, dt)
    b_ssa = _as_c(b_ssa, dt) if (is_sw and b_ssa is not None) else cp.empty((1,), dtype=dt)

    b_play = cp.empty((ncol, nlay), dtype=dt)
    b_dp_signed = cp.empty((ncol, nlay), dtype=dt)
    b_tlay = cp.empty((ncol, nlay), dtype=dt)
    b_vmr = cp.empty((ncol, nlay, ngas + 1), dtype=dt)
    b_ftemp = cp.empty((ncol, nlay), dtype=dt)
    b_fpress = cp.empty((ncol, nlay), dtype=dt)

    ncell = ncol * nlay
    threads = 128
    blocks = (ncell + threads - 1) // threads
    i32_scalars = tuple(np.int32(x) for x in scalars)
    _mod_gas(_dev()).get_function(fn)(
        (blocks,), (threads,), (
            play, plev, tlay, vmr, iatm, jt, jp, ftemp, fpress,
            *targs, b_tau, b_ssa,
            b_play, b_dp_signed, b_tlay, b_vmr, b_ftemp, b_fpress,
            *i32_scalars,
        ))
    b_plev = cp.empty((ncol, nlay + 1), dtype=dt)
    nlev_tot = ncol * (nlay + 1)
    _mod_gas(_dev()).get_function(fn_plev)(
        ((nlev_tot + 255) // 256,), (256,), (
            b_dp_signed, b_plev, np.int32(ncol), np.int32(nlay),
        ))
    return b_play, b_plev, b_tlay, b_vmr, b_ftemp, b_fpress


# =============================================================================
# 6. rrtmgp_cloud_optics
# =============================================================================

def cloud_optics_fwd(
    clwp, ciwp, reliq, dgice,
    extliq, ssaliq, asyliq, extice, ssaice, asyice,
    scalars: tuple, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    sc = np.float64 if fp64 else np.float32
    ncell, nband, nliq, nice, nrgh = [int(x) for x in scalars[:5]]
    liq_off, liq_step, ice_off, ice_step = [float(x) for x in scalars[5:]]
    clwp, ciwp, reliq, dgice = (_as_c(x, dt) for x in (clwp, ciwp, reliq, dgice))
    extliq, ssaliq, asyliq, extice, ssaice, asyice = (
        _as_c(x, dt) for x in (extliq, ssaliq, asyliq, extice, ssaice, asyice)
    )
    out_shape = (*clwp.shape, nband)
    tau = cp.empty(out_shape, dtype=dt)
    ssa = cp.empty(out_shape, dtype=dt)
    asym = cp.empty(out_shape, dtype=dt)
    n = ncell * nband
    threads = 256
    blocks = (n + threads - 1) // threads
    args = (
        clwp, ciwp, reliq, dgice, extliq, ssaliq, asyliq, extice, ssaice, asyice,
        tau, ssa, asym,
        np.int32(ncell), np.int32(nband), np.int32(nliq), np.int32(nice), np.int32(nrgh),
        sc(liq_off), sc(liq_step), sc(ice_off), sc(ice_step),
    )
    if not fp64:
        from arwen_global.core.kernels import get_kernel
        get_kernel("rrtmgp_cloud", "rrtmgp_cloud_optics")((blocks,), (threads,), args)
    else:
        _mod_compact(_dev()).get_function("cloud_optics_fwd_f64")((blocks,), (threads,), args)
    return tau, ssa, asym


def cloud_optics_tlm(
    clwp, ciwp, reliq, dgice, d_clwp, d_ciwp, d_reliq, d_dgice,
    extliq, ssaliq, asyliq, extice, ssaice, asyice,
    scalars: tuple, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    sc = np.float64 if fp64 else np.float32
    fn = "cloud_optics_tlm_f64" if fp64 else "cloud_optics_tlm_f32"
    ncell, nband, nliq, nice, nrgh = [int(x) for x in scalars[:5]]
    liq_off, liq_step, ice_off, ice_step = [float(x) for x in scalars[5:]]
    clwp, ciwp, reliq, dgice = (_as_c(x, dt) for x in (clwp, ciwp, reliq, dgice))
    d_clwp, d_ciwp, d_reliq, d_dgice = (_as_c(x, dt) for x in (d_clwp, d_ciwp, d_reliq, d_dgice))
    extliq, ssaliq, asyliq, extice, ssaice, asyice = (
        _as_c(x, dt) for x in (extliq, ssaliq, asyliq, extice, ssaice, asyice)
    )
    out_shape = (*clwp.shape, nband)
    d_tau = cp.empty(out_shape, dtype=dt)
    d_ssa = cp.empty(out_shape, dtype=dt)
    d_asym = cp.empty(out_shape, dtype=dt)
    n = ncell * nband
    threads = 256
    _mod_compact(_dev()).get_function(fn)(
        ((n + threads - 1) // threads,), (threads,), (
            clwp, ciwp, reliq, dgice, d_clwp, d_ciwp, d_reliq, d_dgice,
            extliq, ssaliq, asyliq, extice, ssaice, asyice,
            d_tau, d_ssa, d_asym,
            np.int32(ncell), np.int32(nband), np.int32(nliq), np.int32(nice), np.int32(nrgh),
            sc(liq_off), sc(liq_step), sc(ice_off), sc(ice_step),
        ))
    return d_tau, d_ssa, d_asym


def cloud_optics_adj(
    clwp, ciwp, reliq, dgice,
    extliq, ssaliq, asyliq, extice, ssaice, asyice,
    b_tau, b_ssa, b_asym,
    scalars: tuple, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    sc = np.float64 if fp64 else np.float32
    fn = "cloud_optics_adj_f64" if fp64 else "cloud_optics_adj_f32"
    ncell, nband, nliq, nice, nrgh = [int(x) for x in scalars[:5]]
    liq_off, liq_step, ice_off, ice_step = [float(x) for x in scalars[5:]]
    clwp, ciwp, reliq, dgice = (_as_c(x, dt) for x in (clwp, ciwp, reliq, dgice))
    extliq, ssaliq, asyliq, extice, ssaice, asyice = (
        _as_c(x, dt) for x in (extliq, ssaliq, asyliq, extice, ssaice, asyice)
    )
    b_tau, b_ssa, b_asym = (_as_c(x, dt) for x in (b_tau, b_ssa, b_asym))
    b_clwp = cp.empty_like(clwp)
    b_ciwp = cp.empty_like(ciwp)
    b_reliq = cp.empty_like(reliq)
    b_dgice = cp.empty_like(dgice)
    threads = 256
    _mod_compact(_dev()).get_function(fn)(
        ((ncell + threads - 1) // threads,), (threads,), (
            clwp, ciwp, reliq, dgice, extliq, ssaliq, asyliq, extice, ssaice, asyice,
            b_tau, b_ssa, b_asym, b_clwp, b_ciwp, b_reliq, b_dgice,
            np.int32(ncell), np.int32(nband), np.int32(nliq), np.int32(nice), np.int32(nrgh),
            sc(liq_off), sc(liq_step), sc(ice_off), sc(ice_step),
        ))
    return b_clwp, b_ciwp, b_reliq, b_dgice


# =============================================================================
# 7. rrtmgp_mcica_maxran (fixed-seed mask + exact optical-prop AD through mask)
# =============================================================================

def mcica_maxran_fwd(
    play, cldfra, jump_s1, jump_s2, jump_s3, jump_s4,
    ngpt: int, permuteseed: int
):
    from arwen_global.core.kernels import get_kernel
    play = _as_c(play, cp.float32)
    cldfra = _as_c(cldfra, cp.float32)
    ncol, nlay = int(play.shape[0]), int(play.shape[1])
    mask = cp.empty((ncol, nlay, int(ngpt)), dtype=cp.bool_)
    threads = min(int(ngpt), 1024)
    shared = int(nlay) * 8
    get_kernel("rrtmgp_mcica", "rrtmgp_mcica_maxran")(
        (ncol,), (threads,), (
            play, cldfra, mask,
            _as_c(jump_s1, cp.uint32), _as_c(jump_s2, cp.uint32),
            _as_c(jump_s3, cp.uint32), _as_c(jump_s4, cp.uint32),
            np.int32(ncol), np.int32(nlay), np.int32(ngpt), np.int32(permuteseed),
        ), shared_mem=shared)
    return mask


def mcica_apply_mask_fwd(
    tau_cld, ssa_cld, g_cld, gpoint_bands, mask, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    fn = "mcica_apply_fwd_f64" if fp64 else "mcica_apply_fwd_f32"
    tau_cld, ssa_cld, g_cld = (_as_c(x, dt) for x in (tau_cld, ssa_cld, g_cld))
    gpoint_bands = _as_c(gpoint_bands, cp.int32)
    mask = _as_c(mask, cp.bool_)
    ncol, nlay, nband = tau_cld.shape
    ngpt = int(mask.shape[2])
    tau_sub = cp.empty((ncol, nlay, ngpt), dtype=dt)
    ssa_sub = cp.empty((ncol, nlay, ngpt), dtype=dt)
    g_sub = cp.empty((ncol, nlay, ngpt), dtype=dt)
    n = ncol * nlay * ngpt
    threads = 256
    _mod_compact(_dev()).get_function(fn)(
        ((n + threads - 1) // threads,), (threads,), (
            tau_cld, ssa_cld, g_cld, gpoint_bands, mask,
            tau_sub, ssa_sub, g_sub,
            np.int64(n), np.int32(ngpt), np.int32(nband),
        ))
    return tau_sub, ssa_sub, g_sub


# Linear in (tau_cld, ssa_cld, g_cld) for fixed binary mask -> TLM == FWD!
mcica_apply_mask_tlm = mcica_apply_mask_fwd


def mcica_apply_mask_adj(
    b_tau_sub, b_ssa_sub, b_g_sub, gpoint_bands, mask, nband: int, *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    fn = "mcica_apply_adj_f64" if fp64 else "mcica_apply_adj_f32"
    b_tau_sub, b_ssa_sub, b_g_sub = (_as_c(x, dt) for x in (b_tau_sub, b_ssa_sub, b_g_sub))
    gpoint_bands = _as_c(gpoint_bands, cp.int32)
    mask = _as_c(mask, cp.bool_)
    ncol, nlay, ngpt = b_tau_sub.shape
    ncell = ncol * nlay
    b_tau_cld = cp.empty((ncol, nlay, int(nband)), dtype=dt)
    b_ssa_cld = cp.empty((ncol, nlay, int(nband)), dtype=dt)
    b_g_cld = cp.empty((ncol, nlay, int(nband)), dtype=dt)
    threads = 256
    _mod_compact(_dev()).get_function(fn)(
        ((ncell + threads - 1) // threads,), (threads,), (
            b_tau_sub, b_ssa_sub, b_g_sub, gpoint_bands, mask,
            b_tau_cld, b_ssa_cld, b_g_cld,
            np.int32(ncell), np.int32(ngpt), np.int32(nband),
        ))
    return b_tau_cld, b_ssa_cld, b_g_cld


# =============================================================================
# 8. rrtmgp_lw_noscat
# =============================================================================

def lw_noscat_fwd(
    tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux,
    part_up, part_dn,
    core_scalars: tuple,
    fz_args: tuple,
    pk_args: tuple,
    *, fp64: bool = False
):
    """Run one tile (gpt0, gpt_tile) of rrtmgp_lw_noscat forward.
    core_scalars = (ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, warp_fold)
    fz_args = (fz_cld_tau, fz_cld_ssa, fz_cld_asy, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on)
    pk_args = (pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr,
               pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress,
               pk_temp_ref, pk_vmr_ref, pk_flavor, pk_gpoint_flavor,
               pk_gpoint_bands, pk_planck_fraction, pk_totplnk,
               pk_ngas, pk_ntemp, pk_npres, pk_neta, pk_nband, pk_nplanck, pk_on)
    """
    dt = cp.float64 if fp64 else cp.float32
    ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, warp_fold = [int(x) for x in core_scalars]
    tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux = (
        _as_c(x, dt) for x in (tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux)
    )
    part_up = _as_c(part_up, dt)
    part_dn = _as_c(part_dn, dt)
    fz_cld_tau, fz_cld_ssa, fz_cld_asy, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on = fz_args
    fz_cld_tau = _as_c(fz_cld_tau, dt)
    fz_cld_ssa = _as_c(fz_cld_ssa, dt)
    fz_cld_asy = _as_c(fz_cld_asy, dt)
    fz_gpt_bands = _as_c(fz_gpt_bands, cp.int32)
    fz_mask = _as_c(fz_mask, cp.bool_)

    (pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr,
     pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress,
     pk_temp_ref, pk_vmr_ref, pk_flavor, pk_gpoint_flavor,
     pk_gpoint_bands, pk_planck_fraction, pk_totplnk,
     pk_ngas, pk_ntemp, pk_npres, pk_neta, pk_nband, pk_nplanck, pk_on) = pk_args

    pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr, pk_ftemp, pk_fpress = (
        _as_c(x, dt) for x in (pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr, pk_ftemp, pk_fpress)
    )
    pk_iatm, pk_jt, pk_jp = (_as_c(x, cp.int32) for x in (pk_iatm, pk_jt, pk_jp))
    pk_temp_ref, pk_vmr_ref, pk_planck_fraction, pk_totplnk = (
        _as_c(x, dt) for x in (pk_temp_ref, pk_vmr_ref, pk_planck_fraction, pk_totplnk)
    )
    pk_flavor, pk_gpoint_flavor, pk_gpoint_bands = (
        _as_c(x, cp.int32) for x in (pk_flavor, pk_gpoint_flavor, pk_gpoint_bands)
    )

    if warp_fold:
        blocks, threads = ncol, gpt_tile
        shared = gpt_tile * (8 if fp64 else 4)
    else:
        threads = 256
        blocks = (ncol * gpt_tile + threads - 1) // threads
        shared = 0

    if not fp64:
        from arwen_global.core.rrtmgp import _rte_kernel
        kern = _rte_kernel("rrtmgp_lw_noscat", nlay)
        kern((blocks,), (threads,), (
            tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux,
            part_up, part_dn,
            np.int32(ncol), np.int32(nlay), np.int32(ngpt),
            np.int32(gpt0), np.int32(gpt_tile), np.int32(top_at_1), np.int32(warp_fold),
            fz_cld_tau, fz_cld_ssa, fz_cld_asy, fz_gpt_bands, fz_mask,
            np.int32(fz_nband), np.int32(fz_have_mask), np.int32(fz_on),
            pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr,
            pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress,
            pk_temp_ref, pk_vmr_ref, pk_flavor, pk_gpoint_flavor,
            pk_gpoint_bands, pk_planck_fraction, pk_totplnk,
            np.int32(pk_ngas), np.int32(pk_ntemp), np.int32(pk_npres),
            np.int32(pk_neta), np.int32(pk_nband), np.int32(pk_nplanck), np.int32(pk_on),
        ), shared_mem=shared)
    else:
        _mod_lw(_dev()).get_function("lw_noscat_fwd_f64")((blocks,), (threads,), (
            tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux,
            part_up, part_dn,
            np.int32(ncol), np.int32(nlay), np.int32(ngpt),
            np.int32(gpt0), np.int32(gpt_tile), np.int32(top_at_1), np.int32(warp_fold),
            fz_cld_tau, fz_cld_ssa, fz_gpt_bands, fz_mask,
            np.int32(fz_nband), np.int32(fz_have_mask), np.int32(fz_on),
            pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr,
            pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress,
            pk_temp_ref, pk_vmr_ref, pk_flavor, pk_gpoint_flavor,
            pk_gpoint_bands, pk_planck_fraction, pk_totplnk,
            np.int32(pk_ngas), np.int32(pk_ntemp), np.int32(pk_npres),
            np.int32(pk_neta), np.int32(pk_nband), np.int32(pk_nplanck), np.int32(pk_on),
        ), shared_mem=shared)
    return part_up, part_dn


def lw_noscat_tlm(
    tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux,
    d_tau, d_lay_source, d_lev_source, d_sfc_source, d_sfc_emis, d_incident_flux,
    d_part_up, d_part_dn,
    core_scalars: tuple,
    fz_args: tuple, d_fz_cld_tau, d_fz_cld_ssa,
    pk_args: tuple, d_pk_tlay, d_pk_tlev, d_pk_tsfc, d_pk_vmr, d_pk_ftemp, d_pk_fpress,
    *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    fn = "lw_noscat_tlm_f64" if fp64 else "lw_noscat_tlm_f32"
    ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, warp_fold = [int(x) for x in core_scalars]
    tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux = (
        _as_c(x, dt) for x in (tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux)
    )
    d_tau, d_lay_source, d_lev_source, d_sfc_source, d_sfc_emis, d_incident_flux = (
        _as_c(x, dt) for x in (d_tau, d_lay_source, d_lev_source, d_sfc_source, d_sfc_emis, d_incident_flux)
    )
    d_part_up = _as_c(d_part_up, dt)
    d_part_dn = _as_c(d_part_dn, dt)
    fz_cld_tau, fz_cld_ssa, _, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on = fz_args
    fz_cld_tau, fz_cld_ssa, d_fz_cld_tau, d_fz_cld_ssa = (
        _as_c(x, dt) for x in (fz_cld_tau, fz_cld_ssa, d_fz_cld_tau, d_fz_cld_ssa)
    )
    fz_gpt_bands = _as_c(fz_gpt_bands, cp.int32)
    fz_mask = _as_c(fz_mask, cp.bool_)

    (pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr,
     pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress,
     pk_temp_ref, pk_vmr_ref, pk_flavor, pk_gpoint_flavor,
     pk_gpoint_bands, pk_planck_fraction, pk_totplnk,
     pk_ngas, pk_ntemp, pk_npres, pk_neta, pk_nband, pk_nplanck, pk_on) = pk_args

    pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr, pk_ftemp, pk_fpress = (
        _as_c(x, dt) for x in (pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr, pk_ftemp, pk_fpress)
    )
    d_pk_tlay, d_pk_tlev, d_pk_tsfc, d_pk_vmr, d_pk_ftemp, d_pk_fpress = (
        _as_c(x, dt) for x in (d_pk_tlay, d_pk_tlev, d_pk_tsfc, d_pk_vmr, d_pk_ftemp, d_pk_fpress)
    )
    pk_iatm, pk_jt, pk_jp = (_as_c(x, cp.int32) for x in (pk_iatm, pk_jt, pk_jp))
    pk_temp_ref, pk_vmr_ref, pk_planck_fraction, pk_totplnk = (
        _as_c(x, dt) for x in (pk_temp_ref, pk_vmr_ref, pk_planck_fraction, pk_totplnk)
    )
    pk_flavor, pk_gpoint_flavor, pk_gpoint_bands = (
        _as_c(x, cp.int32) for x in (pk_flavor, pk_gpoint_flavor, pk_gpoint_bands)
    )

    if warp_fold:
        blocks, threads = ncol, gpt_tile
        shared = gpt_tile * (8 if fp64 else 4)
    else:
        threads = 256
        blocks = (ncol * gpt_tile + threads - 1) // threads
        shared = 0

    _mod_lw(_dev()).get_function(fn)((blocks,), (threads,), (
        tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux,
        d_tau, d_lay_source, d_lev_source, d_sfc_source, d_sfc_emis, d_incident_flux,
        d_part_up, d_part_dn,
        np.int32(ncol), np.int32(nlay), np.int32(ngpt),
        np.int32(gpt0), np.int32(gpt_tile), np.int32(top_at_1), np.int32(warp_fold),
        fz_cld_tau, fz_cld_ssa, d_fz_cld_tau, d_fz_cld_ssa,
        fz_gpt_bands, fz_mask, np.int32(fz_nband), np.int32(fz_have_mask), np.int32(fz_on),
        pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr,
        d_pk_tlay, d_pk_tlev, d_pk_tsfc, d_pk_vmr,
        pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress, d_pk_ftemp, d_pk_fpress,
        pk_temp_ref, pk_vmr_ref, pk_flavor, pk_gpoint_flavor,
        pk_gpoint_bands, pk_planck_fraction, pk_totplnk,
        np.int32(pk_ngas), np.int32(pk_ntemp), np.int32(pk_npres),
        np.int32(pk_neta), np.int32(pk_nband), np.int32(pk_nplanck), np.int32(pk_on),
    ), shared_mem=shared)
    return d_part_up, d_part_dn


def lw_noscat_adj(
    tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux,
    b_part_up, b_part_dn,
    core_scalars: tuple,
    fz_args: tuple,
    pk_args: tuple,
    *, out_grads: dict | None = None, accumulate: bool = False, fp64: bool = False
) -> dict[str, cp.ndarray]:
    dt = cp.float64 if fp64 else cp.float32
    fn = "lw_noscat_adj_f64" if fp64 else "lw_noscat_adj_f32"
    ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, warp_fold = [int(x) for x in core_scalars]
    tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux = (
        _as_c(x, dt) for x in (tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux)
    )
    b_part_up = _as_c(b_part_up, dt)
    b_part_dn = _as_c(b_part_dn, dt)
    fz_cld_tau, fz_cld_ssa, _, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on = fz_args
    fz_cld_tau, fz_cld_ssa = _as_c(fz_cld_tau, dt), _as_c(fz_cld_ssa, dt)
    fz_gpt_bands = _as_c(fz_gpt_bands, cp.int32)
    fz_mask = _as_c(fz_mask, cp.bool_)

    (pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr,
     pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress,
     pk_temp_ref, pk_vmr_ref, pk_flavor, pk_gpoint_flavor,
     pk_gpoint_bands, pk_planck_fraction, pk_totplnk,
     pk_ngas, pk_ntemp, pk_npres, pk_neta, pk_nband, pk_nplanck, pk_on) = pk_args

    pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr, pk_ftemp, pk_fpress = (
        _as_c(x, dt) for x in (pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr, pk_ftemp, pk_fpress)
    )
    pk_iatm, pk_jt, pk_jp = (_as_c(x, cp.int32) for x in (pk_iatm, pk_jt, pk_jp))
    pk_temp_ref, pk_vmr_ref, pk_planck_fraction, pk_totplnk = (
        _as_c(x, dt) for x in (pk_temp_ref, pk_vmr_ref, pk_planck_fraction, pk_totplnk)
    )
    pk_flavor, pk_gpoint_flavor, pk_gpoint_bands = (
        _as_c(x, cp.int32) for x in (pk_flavor, pk_gpoint_flavor, pk_gpoint_bands)
    )

    if out_grads is None:
        g = {
            "tau": cp.zeros_like(tau),
            "sfc_emis": cp.zeros_like(sfc_emis),
            "incident_flux": cp.zeros_like(incident_flux),
        }
        if pk_on:
            g["lay_source"] = cp.empty((1,), dtype=dt)
            g["lev_source"] = cp.empty((1,), dtype=dt)
            g["sfc_source"] = cp.empty((1,), dtype=dt)
            g["pk_tlay"] = cp.zeros_like(pk_tlay)
            g["pk_tlev"] = cp.zeros_like(pk_tlev)
            g["pk_tsfc"] = cp.zeros_like(pk_tsfc)
            g["pk_vmr"] = cp.zeros_like(pk_vmr)
            g["pk_ftemp"] = cp.zeros_like(pk_ftemp)
            g["pk_fpress"] = cp.zeros_like(pk_fpress)
        else:
            g["lay_source"] = cp.zeros_like(lay_source)
            g["lev_source"] = cp.zeros_like(lev_source)
            g["sfc_source"] = cp.zeros_like(sfc_source)
            g["pk_tlay"] = cp.empty((1,), dtype=dt)
            g["pk_tlev"] = cp.empty((1,), dtype=dt)
            g["pk_tsfc"] = cp.empty((1,), dtype=dt)
            g["pk_vmr"] = cp.empty((1,), dtype=dt)
            g["pk_ftemp"] = cp.empty((1,), dtype=dt)
            g["pk_fpress"] = cp.empty((1,), dtype=dt)
        if fz_on:
            g["fz_cld_tau"] = cp.zeros_like(fz_cld_tau)
            g["fz_cld_ssa"] = cp.zeros_like(fz_cld_ssa)
        else:
            g["fz_cld_tau"] = cp.empty((1,), dtype=dt)
            g["fz_cld_ssa"] = cp.empty((1,), dtype=dt)
    else:
        g = out_grads

    itemsize = 8 if fp64 else 4
    shared = gpt_tile * (3 * itemsize + 2 * 4)
    _mod_lw(_dev()).get_function(fn)((ncol,), (gpt_tile,), (
        tau, lay_source, lev_source, sfc_source, sfc_emis, incident_flux,
        b_part_up, b_part_dn,
        g["tau"], g["lay_source"], g["lev_source"], g["sfc_source"], g["sfc_emis"], g["incident_flux"],
        np.int32(ncol), np.int32(nlay), np.int32(ngpt),
        np.int32(gpt0), np.int32(gpt_tile), np.int32(top_at_1), np.int32(warp_fold),
        fz_cld_tau, fz_cld_ssa, g["fz_cld_tau"], g["fz_cld_ssa"],
        fz_gpt_bands, fz_mask, np.int32(fz_nband), np.int32(fz_have_mask), np.int32(fz_on),
        pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr,
        g["pk_tlay"], g["pk_tlev"], g["pk_tsfc"], g["pk_vmr"],
        pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress, g["pk_ftemp"], g["pk_fpress"],
        pk_temp_ref, pk_vmr_ref, pk_flavor, pk_gpoint_flavor,
        pk_gpoint_bands, pk_planck_fraction, pk_totplnk,
        np.int32(pk_ngas), np.int32(pk_ntemp), np.int32(pk_npres),
        np.int32(pk_neta), np.int32(pk_nband), np.int32(pk_nplanck), np.int32(pk_on),
        np.int32(1 if accumulate else 0),
    ), shared_mem=shared)
    return g


# =============================================================================
# 9. rrtmgp_sw_2stream
# =============================================================================

def sw_2stream_fwd(
    tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux,
    part_up, part_dn, part_dir,
    core_scalars: tuple,
    fz_args: tuple,
    fa_args: tuple,
    *, fp64: bool = False
):
    """Run one tile (gpt0, gpt_tile) of rrtmgp_sw_2stream forward.
    core_scalars = (ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, zero_g, warp_fold)
    fz_args = (fz_cld_tau, fz_cld_ssa, fz_cld_asy, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on)
    fa_args = (fa_tau, fa_ssa, fa_asy, fa_on)
    """
    dt = cp.float64 if fp64 else cp.float32
    ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, zero_g, warp_fold = [int(x) for x in core_scalars]
    tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux = (
        _as_c(x, dt) for x in (tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux)
    )
    part_up, part_dn, part_dir = (_as_c(x, dt) for x in (part_up, part_dn, part_dir))
    fz_cld_tau, fz_cld_ssa, fz_cld_asy, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on = fz_args
    fz_cld_tau, fz_cld_ssa, fz_cld_asy = (_as_c(x, dt) for x in (fz_cld_tau, fz_cld_ssa, fz_cld_asy))
    fz_gpt_bands = _as_c(fz_gpt_bands, cp.int32)
    fz_mask = _as_c(fz_mask, cp.bool_)
    fa_tau, fa_ssa, fa_asy, fa_on = fa_args
    fa_tau, fa_ssa, fa_asy = (_as_c(x, dt) for x in (fa_tau, fa_ssa, fa_asy))

    if warp_fold:
        blocks, threads = ncol, gpt_tile
        shared = gpt_tile * (8 if fp64 else 4)
    else:
        threads = 256
        blocks = (ncol * gpt_tile + threads - 1) // threads
        shared = 0

    args = (
        tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux,
        part_up, part_dn, part_dir,
        np.int32(ncol), np.int32(nlay), np.int32(ngpt),
        np.int32(gpt0), np.int32(gpt_tile), np.int32(top_at_1),
        np.int32(zero_g), np.int32(warp_fold),
        fz_cld_tau, fz_cld_ssa, fz_cld_asy, fz_gpt_bands, fz_mask,
        np.int32(fz_nband), np.int32(fz_have_mask), np.int32(fz_on),
        fa_tau, fa_ssa, fa_asy, np.int32(fa_on),
    )
    if not fp64:
        from arwen_global.core.rrtmgp import _rte_kernel
        _rte_kernel("rrtmgp_sw_2stream", nlay)((blocks,), (threads,), args, shared_mem=shared)
    else:
        _mod_sw(_dev()).get_function("sw_2stream_fwd_f64")((blocks,), (threads,), args, shared_mem=shared)
    return part_up, part_dn, part_dir


def sw_2stream_tlm(
    tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux,
    d_tau, d_ssa, d_asym, d_mu0, d_sfc_alb_dir, d_sfc_alb_dif, d_inc_flux,
    d_part_up, d_part_dn, d_part_dir,
    core_scalars: tuple,
    fz_args: tuple, d_fz_cld_tau, d_fz_cld_ssa, d_fz_cld_asy,
    fa_args: tuple, d_fa_tau, d_fa_ssa, d_fa_asy,
    *, fp64: bool = False
):
    dt = cp.float64 if fp64 else cp.float32
    fn = "sw_2stream_tlm_f64" if fp64 else "sw_2stream_tlm_f32"
    ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, zero_g, warp_fold = [int(x) for x in core_scalars]
    tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux = (
        _as_c(x, dt) for x in (tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux)
    )
    d_tau, d_ssa, d_asym, d_mu0, d_sfc_alb_dir, d_sfc_alb_dif, d_inc_flux = (
        _as_c(x, dt) for x in (d_tau, d_ssa, d_asym, d_mu0, d_sfc_alb_dir, d_sfc_alb_dif, d_inc_flux)
    )
    d_part_up, d_part_dn, d_part_dir = (_as_c(x, dt) for x in (d_part_up, d_part_dn, d_part_dir))
    fz_cld_tau, fz_cld_ssa, fz_cld_asy, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on = fz_args
    fz_cld_tau, fz_cld_ssa, fz_cld_asy = (_as_c(x, dt) for x in (fz_cld_tau, fz_cld_ssa, fz_cld_asy))
    d_fz_cld_tau, d_fz_cld_ssa, d_fz_cld_asy = (_as_c(x, dt) for x in (d_fz_cld_tau, d_fz_cld_ssa, d_fz_cld_asy))
    fz_gpt_bands = _as_c(fz_gpt_bands, cp.int32)
    fz_mask = _as_c(fz_mask, cp.bool_)
    fa_tau, fa_ssa, fa_asy, fa_on = fa_args
    fa_tau, fa_ssa, fa_asy = (_as_c(x, dt) for x in (fa_tau, fa_ssa, fa_asy))
    d_fa_tau, d_fa_ssa, d_fa_asy = (_as_c(x, dt) for x in (d_fa_tau, d_fa_ssa, d_fa_asy))

    if warp_fold:
        blocks, threads = ncol, gpt_tile
        shared = gpt_tile * (8 if fp64 else 4)
    else:
        threads = 256
        blocks = (ncol * gpt_tile + threads - 1) // threads
        shared = 0

    _mod_sw(_dev()).get_function(fn)((blocks,), (threads,), (
        tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux,
        d_tau, d_ssa, d_asym, d_mu0, d_sfc_alb_dir, d_sfc_alb_dif, d_inc_flux,
        d_part_up, d_part_dn, d_part_dir,
        np.int32(ncol), np.int32(nlay), np.int32(ngpt),
        np.int32(gpt0), np.int32(gpt_tile), np.int32(top_at_1),
        np.int32(zero_g), np.int32(warp_fold),
        fz_cld_tau, fz_cld_ssa, fz_cld_asy, d_fz_cld_tau, d_fz_cld_ssa, d_fz_cld_asy,
        fz_gpt_bands, fz_mask, np.int32(fz_nband), np.int32(fz_have_mask), np.int32(fz_on),
        fa_tau, fa_ssa, fa_asy, d_fa_tau, d_fa_ssa, d_fa_asy, np.int32(fa_on),
    ), shared_mem=shared)
    return d_part_up, d_part_dn, d_part_dir


def sw_2stream_adj(
    tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux,
    b_part_up, b_part_dn, b_part_dir,
    core_scalars: tuple,
    fz_args: tuple,
    fa_args: tuple,
    *, out_grads: dict | None = None, accumulate: bool = False, fp64: bool = False
) -> dict[str, cp.ndarray]:
    dt = cp.float64 if fp64 else cp.float32
    fn = "sw_2stream_adj_f64" if fp64 else "sw_2stream_adj_f32"
    ncol, nlay, ngpt, gpt0, gpt_tile, top_at_1, zero_g, warp_fold = [int(x) for x in core_scalars]
    tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux = (
        _as_c(x, dt) for x in (tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux)
    )
    b_part_up, b_part_dn, b_part_dir = (_as_c(x, dt) for x in (b_part_up, b_part_dn, b_part_dir))
    fz_cld_tau, fz_cld_ssa, fz_cld_asy, fz_gpt_bands, fz_mask, fz_nband, fz_have_mask, fz_on = fz_args
    fz_cld_tau, fz_cld_ssa, fz_cld_asy = (_as_c(x, dt) for x in (fz_cld_tau, fz_cld_ssa, fz_cld_asy))
    fz_gpt_bands = _as_c(fz_gpt_bands, cp.int32)
    fz_mask = _as_c(fz_mask, cp.bool_)
    fa_tau, fa_ssa, fa_asy, fa_on = fa_args
    fa_tau, fa_ssa, fa_asy = (_as_c(x, dt) for x in (fa_tau, fa_ssa, fa_asy))

    if out_grads is None:
        g = {
            "tau": cp.zeros_like(tau),
            "ssa": cp.zeros_like(ssa),
            "asym": cp.zeros_like(asym) if (not fz_on and not zero_g) else cp.empty((1,), dtype=dt),
            "mu0": cp.zeros_like(mu0),
            "sfc_alb_dir": cp.zeros_like(sfc_alb_dir),
            "sfc_alb_dif": cp.zeros_like(sfc_alb_dif),
            "inc_flux": cp.zeros_like(inc_flux),
            "fz_cld_tau": cp.zeros_like(fz_cld_tau) if fz_on else cp.empty((1,), dtype=dt),
            "fz_cld_ssa": cp.zeros_like(fz_cld_ssa) if fz_on else cp.empty((1,), dtype=dt),
            "fz_cld_asy": cp.zeros_like(fz_cld_asy) if fz_on else cp.empty((1,), dtype=dt),
            "fa_tau": cp.zeros_like(fa_tau) if (fz_on and fa_on) else cp.empty((1,), dtype=dt),
            "fa_ssa": cp.zeros_like(fa_ssa) if (fz_on and fa_on) else cp.empty((1,), dtype=dt),
            "fa_asy": cp.zeros_like(fa_asy) if (fz_on and fa_on) else cp.empty((1,), dtype=dt),
        }
    else:
        g = out_grads

    itemsize = 8 if fp64 else 4
    shared = gpt_tile * (7 * itemsize + 4)
    _mod_sw(_dev()).get_function(fn)((ncol,), (gpt_tile,), (
        tau, ssa, asym, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux,
        b_part_up, b_part_dn, b_part_dir,
        g["tau"], g["ssa"], g["asym"], g["mu0"],
        g["sfc_alb_dir"], g["sfc_alb_dif"], g["inc_flux"],
        np.int32(ncol), np.int32(nlay), np.int32(ngpt),
        np.int32(gpt0), np.int32(gpt_tile), np.int32(top_at_1),
        np.int32(zero_g), np.int32(warp_fold),
        fz_cld_tau, fz_cld_ssa, fz_cld_asy,
        g["fz_cld_tau"], g["fz_cld_ssa"], g["fz_cld_asy"],
        fz_gpt_bands, fz_mask, np.int32(fz_nband), np.int32(fz_have_mask), np.int32(fz_on),
        fa_tau, fa_ssa, fa_asy,
        g["fa_tau"], g["fa_ssa"], g["fa_asy"], np.int32(fa_on),
        np.int32(1 if accumulate else 0),
    ), shared_mem=shared)
    return g
