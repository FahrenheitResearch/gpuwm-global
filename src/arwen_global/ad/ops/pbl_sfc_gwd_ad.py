# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Tangent-linear and adjoint of the surface layer (sfclay), YSU boundary layer, KIM orographic
drag and Scinocca non-orographic drag kernels.

These are hand transcriptions of the package's ``sfclay.cu``, ``ysu.cu`` and ``terrain_drag.cu``;
the sha256 of each transcribed file is pinned in ``arwen_global.ad.pins`` and a changed engine file
refuses the adjoint until the transcription is redone.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np

from arwen_global.core.kernels import get_kernel, _preamble
from arwen_global.core.physics_inventory import SFCLAY_OUTPUTS
from arwen_global.core import terrain_drag as _td_mod
from arwen_global.core.ysu import ysu_tile_columns
from arwen_global.core.physics_inventory import YSU_BLOCK, ysu_workspace_floats
from arwen_global.physics import nonorographic_gwd as _nogwd_mod

_AD_HEADER_PATH = Path(__file__).resolve().parent.parent / "ad_rev_gpu.cuh"

# Peak tape node usage recorded by the last adjoint call for each kernel.
LAST_TAPE_STATS: dict[str, dict[str, int]] = {}

# =============================================================================
# Shared AD CUDA Preamble (extends ad_rev_gpu.cuh)
# =============================================================================
_AD_COMMON_EXT = r"""
namespace ad {

__device__ __forceinline__ float ad_hypot_val(float a, float b) { return hypotf(a, b); }
__device__ __forceinline__ double ad_hypot_val(double a, double b) { return hypot(a, b); }

template <typename T>
__device__ __forceinline__ Dual<T> ad_hypot(const Dual<T>& a, const Dual<T>& b) {
    T v = ad_hypot_val(a.val, b.val);
    T d = (v > (T)0) ? ((a.val * a.d + b.val * b.d) / v) : (T)0;
    return Dual<T>(v, d);
}
template <typename T>
__device__ __forceinline__ RevVar<T> ad_hypot(const RevVar<T>& a, const RevVar<T>& b) {
    RevTape<T>* t = a.tape ? a.tape : b.tape;
    T v = ad_hypot_val(a.val, b.val);
    if (!t || v == (T)0 || (a.idx < 0 && b.idx < 0)) return RevVar<T>(v, -1, nullptr);
    return RevVar<T>(v, t->push_binary(a.idx, b.idx, a.val / v, b.val / v), t);
}
__device__ __forceinline__ float ad_hypot(float a, float b) { return hypotf(a, b); }
__device__ __forceinline__ double ad_hypot(double a, double b) { return hypot(a, b); }
__device__ __forceinline__ double ad_hypot(double a, float b) { return hypot(a, (double)b); }
__device__ __forceinline__ double ad_hypot(float a, double b) { return hypot((double)a, b); }
__device__ __forceinline__ double ad_fmax(double a, float b) { return fmax(a, (double)b); }
__device__ __forceinline__ double ad_fmax(float a, double b) { return fmax((double)a, b); }
__device__ __forceinline__ double ad_fmin(double a, float b) { return fmin(a, (double)b); }
__device__ __forceinline__ double ad_fmin(float a, double b) { return fmin((double)a, b); }
__device__ __forceinline__ double ad_pow(double a, float b) { return pow(a, (double)b); }
__device__ __forceinline__ double ad_pow(float a, double b) { return pow((double)a, b); }
__device__ __forceinline__ double ad_atan2(double a, float b) { return atan2(a, (double)b); }
__device__ __forceinline__ double ad_atan2(float a, double b) { return atan2((double)a, b); }
__device__ __forceinline__ double ad_copysign(double a, float b) { return copysign(a, (double)b); }
__device__ __forceinline__ double ad_copysign(float a, double b) { return copysign((double)a, b); }

template <typename T>
__device__ __forceinline__ int alloc_leaves(RevTape<T>& tape, int count) {
    if (count <= 0) return -1;
    int base = tape.top;
    for (int i = 0; i < count; ++i) {
        int id = tape.push_leaf();
        if (id < 0) return -1;
    }
    return base;
}

template <typename Real> struct ScalarOf;
template <> struct ScalarOf<float> { using type = float; };
template <> struct ScalarOf<double> { using type = double; };
template <typename T> struct ScalarOf<Dual<T>> { using type = T; };
template <typename T> struct ScalarOf<RevVar<T>> { using type = T; };

template <typename Real> struct ColReader;
template <> struct ColReader<double> {
    const double* ptr;
    __device__ __forceinline__ double get(size_t q, int /*k*/) const { return ptr[q]; }
};
template <> struct ColReader<float> {
    const float* ptr;
    __device__ __forceinline__ float get(size_t q, int /*k*/) const { return ptr[q]; }
};
template <typename T> struct ColReader<Dual<T>> {
    const T* val;
    const T* dot;
    __device__ __forceinline__ Dual<T> get(size_t q, int /*k*/) const {
        return Dual<T>(val[q], dot ? dot[q] : (T)0);
    }
};
template <typename T> struct ColReader<RevVar<T>> {
    const T* val;
    int base;
    RevTape<T>* tape;
    __device__ __forceinline__ RevVar<T> get(size_t q, int k) const {
        return RevVar<T>(val[q], (base >= 0) ? (base + k) : -1, tape);
    }
};

template <typename Real> struct OutWriter;
template <> struct OutWriter<double> {
    double* ptr;
    __device__ __forceinline__ void put(size_t q, double v) const {
        if (ptr) ptr[q] = v;
    }
};
template <> struct OutWriter<float> {
    float* ptr;
    __device__ __forceinline__ void put(size_t q, float v) const {
        if (ptr) ptr[q] = v;
    }
};
template <typename T> struct OutWriter<Dual<T>> {
    T* dptr;
    __device__ __forceinline__ void put(size_t q, const Dual<T>& v) const {
        if (dptr) dptr[q] = v.d;
    }
};
template <typename T> struct OutWriter<RevVar<T>> {
    const T* bar;
    RevTape<T>* tape;
    __device__ __forceinline__ void put(size_t q, const RevVar<T>& v) const {
        if (bar && v.idx >= 0) tape->seed_idx(v.idx, bar[q]);
    }
};

} // namespace ad

static_assert(sizeof(ad::TapeNode<float>) == 16, "TapeNode<float> size");
static_assert(sizeof(ad::TapeNode<double>) == 24, "TapeNode<double> size");
static_assert(sizeof(ad::RevVar<float>) == 16, "RevVar<float> size");
static_assert(sizeof(ad::RevVar<double>) == 24, "RevVar<double> size");
static_assert(sizeof(ad::Dual<float>) == 8, "Dual<float> size");
static_assert(sizeof(ad::Dual<double>) == 16, "Dual<double> size");
"""

_REDIRECT_BLOCK = r"""
#define AD_REDIRECT_MATH
#define sqrtf(x)         ad::ad_sqrt(x)
#define rsqrtf(x)        ad::ad_rsqrt(x)
#define cbrtf(x)         ad::ad_cbrt(x)
#define expf(x)          ad::ad_exp(x)
#define exp2f(x)         ad::ad_exp2(x)
#define expm1f(x)        ad::ad_expm1(x)
#define logf(x)          ad::ad_log(x)
#define log10f(x)        ad::ad_log10(x)
#define log2f(x)         ad::ad_log2(x)
#define log1pf(x)        ad::ad_log1p(x)
#define powf(x, y)       ad::ad_pow(x, y)
#define sinf(x)          ad::ad_sin(x)
#define cosf(x)          ad::ad_cos(x)
#define tanf(x)          ad::ad_tan(x)
#define asinf(x)         ad::ad_asin(x)
#define acosf(x)         ad::ad_acos(x)
#define atanf(x)         ad::ad_atan(x)
#define atan2f(y, x)     ad::ad_atan2(y, x)
#define sinhf(x)         ad::ad_sinh(x)
#define coshf(x)         ad::ad_cosh(x)
#define tanhf(x)         ad::ad_tanh(x)
#define erff(x)          ad::ad_erf(x)
#define erfcf(x)         ad::ad_erfc(x)
#define fabsf(x)         ad::ad_fabs(x)
#define fmaxf(x, y)      ad::ad_fmax(x, y)
#define fminf(x, y)      ad::ad_fmin(x, y)
#define floorf(x)        ad::ad_floor(x)
#define ceilf(x)         ad::ad_ceil(x)
#define truncf(x)        ad::ad_trunc(x)
#define roundf(x)        ad::ad_round(x)
#define fmaf(a, b, c)    ad::ad_fma(a, b, c)
#define copysignf(a, b)  ad::ad_copysign(a, b)
#define hypotf(a, b)     ad::ad_hypot(a, b)
#define gfk_pow(x, y)    ad::ad_pow(x, y)
#define gfk_exp(x)       ad::ad_exp(x)
#define gfk_log(x)       ad::ad_log(x)
"""


def _base_ad_header() -> str:
    # Include arwen_global constants (#define G, RD, RV, CP, ...) without typedef float real
    # plus ad_rev_gpu.cuh + our extensions + math redirect macros.
    pre_lines = [
        ln for ln in _preamble().splitlines()
        if not ln.strip().startswith("typedef ") and not ln.strip().startswith("#pragma once")
    ]
    ad_cuh = _AD_HEADER_PATH.read_text(encoding="utf-8")
    return "\n".join(pre_lines) + "\n" + ad_cuh + "\n" + _AD_COMMON_EXT + "\n" + _REDIRECT_BLOCK + "\n"


def _ptr_or_null(arr: cp.ndarray | None):
    return np.uint64(0) if arr is None else cp.ascontiguousarray(arr)


def _dtype_tag(dtype) -> tuple[str, int, int]:
    dt = np.dtype(dtype)
    if dt == np.float64:
        return "f64", 24, 8
    return "f32", 16, 4


# =============================================================================
# 1. SFCLAY_COLUMN (sfclay.cu)
# =============================================================================
SFCLAY_RO_INPUTS = (
    "u", "v", "t", "qv", "p", "dz8w", "psfc", "tsk",
    "pblh", "mavail", "xland", "lakemask", "vegfra",
)
SFCLAY_INOUT_INPUTS = ("znt", "ust", "mol", "hfx", "qfx", "qsfc", "zol")
SFCLAY_ACTIVE_INPUTS_ALL = (
    "u", "v", "t", "qv", "p", "dz8w", "psfc", "tsk",
    "pblh", "mavail", "vegfra",
    "znt", "ust", "mol", "hfx", "qfx", "qsfc", "zol",
)
SFCLAY_ALL_OUTPUTS = tuple(SFCLAY_OUTPUTS)  # 33 fields

_SFCLAY_AD_BODY = r"""
__device__ __forceinline__ double sf_f2d_raw(float x) {
    unsigned int ix = __float_as_uint(x);
    if (((ix >> 23) & 0xffu) == 0u) {
        double v = (double)(ix & 0x7fffffu) * 0x1p-149;
        return (ix & 0x80000000u) ? -v : v;
    }
    return (double)x;
}

template <typename Real>
__device__ __noinline__ Real sf_log_zratio_t(Real num, Real z0) {
    using T = typename ad::ScalarOf<Real>::type;
    if (ad::ad_isnan(num) || ad::ad_isnan(z0)) return num + z0;
    Real r = logf(num / z0);
    if (ad::ad_isfinite(r)) return r;
    double zd = (sizeof(T) == 4) ? sf_f2d_raw((float)ad::val_of(z0)) : (double)ad::val_of(z0);
    if (!(zd > 0.0)) zd = 1.1754943508222875e-38;
    return Real((T)(log((double)ad::val_of(num)) - log(zd)));
}

template <typename Real>
__device__ __noinline__ Real sf_psim_classic_full_t(Real z) {
    Real x = powf(1.0f - 16.0f * z, 0.25f);
    return 2.0f * logf(0.5f * (1.0f + x))
         + logf(0.5f * (1.0f + x * x)) - 2.0f * atanf(x)
         + 2.0f * atanf(1.0f);
}

template <typename Real>
__device__ __noinline__ Real sf_psih_classic_full_t(Real z) {
    Real y = sqrtf(1.0f - 16.0f * z);
    return 2.0f * logf(0.5f * (1.0f + y));
}

template <typename Real>
__device__ __noinline__ Real sf_classic_table_t(Real z, bool heat) {
    using T = typename ad::ScalarOf<Real>::type;
    Real x = fminf(fmaxf(-z, 0.0f), 9.9999f) * 100.0f;
    int n = (int)ad::val_of(x);
    Real r = x - (T)n;
    Real z0((T)(-0.01f * (T)n));
    Real z1((T)(-0.01f * (T)(n + 1)));
    Real f0 = heat ? sf_psih_classic_full_t(z0) : sf_psim_classic_full_t(z0);
    Real f1 = heat ? sf_psih_classic_full_t(z1) : sf_psim_classic_full_t(z1);
    return f0 + r * (f1 - f0);
}

template <typename Real>
__device__ __noinline__ Real sf_psim_stable_full_t(Real z) {
    return -6.1f * logf(z + powf(1.0f + powf(z, 2.5f), 1.0f / 2.5f));
}

template <typename Real>
__device__ __noinline__ Real sf_psih_stable_full_t(Real z) {
    return -5.3f * logf(z + powf(1.0f + powf(z, 1.1f), 1.0f / 1.1f));
}

template <typename Real>
__device__ __noinline__ Real sf_psim_unstable_full_t(Real z) {
    Real x = powf(1.0f - 16.0f * z, 0.25f);
    Real psimk = 2.0f * logf(0.5f * (1.0f + x))
               + logf(0.5f * (1.0f + x * x)) - 2.0f * atanf(x)
               + 2.0f * atanf(1.0f);
    Real ym = powf(1.0f - 10.0f * z, 0.33f);
    Real rt3 = Real(sqrtf(3.0f));
    Real psimc = 1.5f * logf((ym * ym + ym + 1.0f) / 3.0f)
                - rt3 * atanf((2.0f * ym + 1.0f) / rt3)
                + 4.0f * atanf(1.0f) / rt3;
    return (psimk + z * z * psimc) / (1.0f + z * z);
}

template <typename Real>
__device__ __noinline__ Real sf_psih_unstable_full_t(Real z) {
    Real y = sqrtf(1.0f - 16.0f * z);
    Real psihk = 2.0f * logf((1.0f + y) / 2.0f);
    Real yh = powf(1.0f - 34.0f * z, 0.33f);
    Real rt3 = Real(sqrtf(3.0f));
    Real psihc = 1.5f * logf((yh * yh + yh + 1.0f) / 3.0f)
                - rt3 * atanf((2.0f * yh + 1.0f) / rt3)
                + 4.0f * atanf(1.0f) / rt3;
    return (psihk + z * z * psihc) / (1.0f + z * z);
}

template <typename Real>
__device__ __noinline__ Real sf_rev_table_t(Real z, int which) {
    using T = typename ad::ScalarOf<Real>::type;
    bool unstable = which >= 2;
    z = unstable ? fminf(z, 0.0f) : fmaxf(z, 0.0f);
    Real x = (unstable ? -z : z) * 100.0f;
    int n = (int)ad::val_of(x);
    if (n + 1 >= 1000) {
        if (which == 0) return sf_psim_stable_full_t(z);
        if (which == 1) return sf_psih_stable_full_t(z);
        if (which == 2) return sf_psim_unstable_full_t(z);
        return sf_psih_unstable_full_t(z);
    }
    Real r = x - (T)n;
    T sign = unstable ? (T)(-1.0f) : (T)(1.0f);
    Real z0(sign * (T)0.01f * (T)n);
    Real z1(sign * (T)0.01f * (T)(n + 1));
    Real f0, f1;
    if (which == 0) { f0 = sf_psim_stable_full_t(z0); f1 = sf_psim_stable_full_t(z1); }
    else if (which == 1) { f0 = sf_psih_stable_full_t(z0); f1 = sf_psih_stable_full_t(z1); }
    else if (which == 2) { f0 = sf_psim_unstable_full_t(z0); f1 = sf_psim_unstable_full_t(z1); }
    else { f0 = sf_psih_unstable_full_t(z0); f1 = sf_psih_unstable_full_t(z1); }
    return f0 + r * (f1 - f0);
}

template <typename Real> __device__ __forceinline__ Real sf_psim_stable_t(Real z) { return sf_rev_table_t(z, 0); }
template <typename Real> __device__ __forceinline__ Real sf_psih_stable_t(Real z) { return sf_rev_table_t(z, 1); }
template <typename Real> __device__ __forceinline__ Real sf_psim_unstable_t(Real z) { return sf_rev_table_t(z, 2); }
template <typename Real> __device__ __forceinline__ Real sf_psih_unstable_t(Real z) { return sf_rev_table_t(z, 3); }

template <typename Real>
__device__ __noinline__ Real sf_zolri_residual_t(Real &zeta, Real ri, Real z, Real z0) {
    if (zeta * ri < 0.0f) zeta = Real(0.0f);
    Real zeta0 = zeta * z0 / z;
    Real zeta3 = zeta + zeta0;
    Real fm, fh;
    if (ri < 0.0f) {
        fm = sf_log_zratio_t(z + z0, z0) - (sf_psim_unstable_t(zeta3) - sf_psim_unstable_t(zeta0));
        fh = sf_log_zratio_t(z + z0, z0) - (sf_psih_unstable_t(zeta3) - sf_psih_unstable_t(zeta0));
    } else {
        fm = sf_log_zratio_t(z + z0, z0) - (sf_psim_stable_t(zeta3) - sf_psim_stable_t(zeta0));
        fh = sf_log_zratio_t(z + z0, z0) - (sf_psih_stable_t(zeta3) - sf_psih_stable_t(zeta0));
    }
    return zeta * fh / (fm * fm) - ri;
}

template <typename Real>
__device__ __noinline__ Real sf_zolri_t(Real ri, Real z, Real z0) {
    Real x1 = ri < 0.0f ? Real(-5.0f) : Real(0.0f);
    Real x2 = ri < 0.0f ? Real(0.0f) : Real(5.0f);
    Real fx1 = sf_zolri_residual_t(x1, ri, z, z0);
    Real fx2 = sf_zolri_residual_t(x2, ri, z, z0);
    Real result = fabsf(fx1) < fabsf(fx2) ? x1 : x2;
    int iter = 0;
    while (fabsf(x1 - x2) > 0.01f) {
        if (iter == 10 || fx1 == fx2) return result;
        if (fabsf(fx2) < fabsf(fx1)) {
            Real inv_df = 1.0f / (fx2 - fx1);
            x1 = x1 - (fx1 * inv_df) * (x2 - x1);
            fx1 = sf_zolri_residual_t(x1, ri, z, z0);
            result = x1;
        } else {
            Real inv_df = 1.0f / (fx2 - fx1);
            x2 = x2 - (fx2 * inv_df) * (x2 - x1);
            fx2 = sf_zolri_residual_t(x2, ri, z, z0);
            result = x2;
        }
        ++iter;
    }
    return result;
}

template <typename Real>
__device__ __noinline__ Real sf_rev_heat_psi_t(Real zol, Real za, Real rough, Real height) {
    Real zh = zol * (height + rough) / za;
    Real z0 = zol * rough / za;
    if (zol > 0.0f) return sf_psih_stable_t(zh) - sf_psih_stable_t(z0);
    if (zol < 0.0f) return sf_psih_unstable_t(zh) - sf_psih_unstable_t(z0);
    return Real(0.0f);
}

template <typename Real>
__device__ void sfclay_core(
    Real uu, Real vv, Real temp, Real qvx, Real press, Real dz8w_v,
    Real ps, Real ground_t, Real pblh_v, Real mavail_v,
    bool land, bool lake_zero, Real vegfra_v,
    Real z0, Real old_ust, Real old_mol, Real old_hfx, Real old_qfx,
    Real qs, Real old_zol,
    float dx, int option, int isfflx, int isftcflx, int iz0tlnd,
    Real out[33])
{
    using T = typename ad::ScalarOf<Real>::type;
    const T karman = (T)0.4f, ep1 = (T)(RV / RD - 1.0f), xka = (T)2.4e-5f;

    Real thgb = ground_t * powf((T)P0 / ps, (T)RCP);
    Real thx = temp * powf((T)P0 / press, (T)RCP);
    Real thvx = thx * (1.0f + ep1 * qvx);
    Real tv = temp * (1.0f + ep1 * qvx);
    Real cpm = (T)CP * (1.0f + 0.8f * qvx);
    Real es = (T)SVP1 * expf((T)SVP2 * (ground_t - (T)SVPT0) / (ground_t - (T)SVP3));
    if (!land && lake_zero) es *= (T)0.98f;
    if (!land || qs <= 0.0f) qs = (T)EP2 * es / (ps / 1000.0f - es);
    Real es_air = (T)SVP1 * expf((T)SVP2 * (temp - (T)SVPT0) / (temp - (T)SVP3));
    Real qgh = (T)EP2 * es_air / (press / 1000.0f - es_air);
    Real rho = ps / ((T)RD * tv);
    Real za = 0.5f * dz8w_v;
    Real gz1, gz2, gz10;
    if (option == 91) {
        gz1 = sf_log_zratio_t(za, z0);
        gz2 = sf_log_zratio_t(Real(2.0f), z0);
        gz10 = sf_log_zratio_t(Real(10.0f), z0);
    } else {
        gz1 = sf_log_zratio_t(za + z0, z0);
        gz2 = sf_log_zratio_t(Real(2.0f) + z0, z0);
        gz10 = sf_log_zratio_t(Real(10.0f) + z0, z0);
    }

    Real tskv = thgb * (1.0f + ep1 * qs);
    Real dthv = thvx - tskv;
    Real wspd0 = hypotf(uu, vv), vconv;
    if (land) {
        Real fluxc = fmaxf(old_hfx / rho / (T)CP + ep1 * tskv * old_qfx / rho, 0.0f);
        vconv = powf((T)G / ground_t * pblh_v * fluxc, 0.33f);
    } else {
        vconv = sqrtf(fmaxf(-dthv, 0.0f));
    }
    T vsgd_s = (T)(0.32f * powf(fmaxf(dx / 5000.0f - 1.0f, 0.0f), 0.33f));
    Real wspd = fmaxf(sqrtf(wspd0 * wspd0 + vconv * vconv + (vsgd_s * vsgd_s)), 0.1f);
    Real br = (T)G / thx * za * dthv / (wspd * wspd);
    if (old_mol < 0.0f) br = fminf(br, 0.0f);

    Real psim(0.0f), psih(0.0f), psim10(0.0f), psih10(0.0f);
    Real psim2(0.0f), psih2(0.0f), pq(0.0f), pq2(0.0f), pq10(0.0f);
    Real zol = old_zol, regime(0.0f), rmol(0.0f);
    if (option == 91) {
        if (br >= 0.2f) {
            regime = Real(1.0f);
            psim = fmaxf(-10.0f * gz1, -10.0f); psih = psim;
            psim10 = fmaxf(10.0f / za * psim, -10.0f); psih10 = psim10;
            psim2 = fmaxf(2.0f / za * psim, -10.0f); psih2 = psim2;
            Real za_over_l = old_ust < 0.01f ? br * gz1
                  : karman * (T)G / thx * za * old_mol / (old_ust * old_ust);
            rmol = fminf(za_over_l, 9.999f) / za;
        } else if (br > 0.0f) {
            regime = Real(2.0f);
            psim = fmaxf(-5.0f * br * gz1 / (1.1f - 5.0f * br), -10.0f);
            psih = psim;
            psim10 = fmaxf(10.0f / za * psim, -10.0f); psih10 = psim10;
            psim2 = fmaxf(2.0f / za * psim, -10.0f); psih2 = psim2;
            zol = br * gz1 / (1.00001f - 5.0f * br);
            if (zol > 0.5f) {
                zol = (1.89f * gz1 + 44.2f) * br * br
                    + (1.18f * gz1 - 1.37f) * br;
                zol = fminf(zol, 9.999f);
            }
            rmol = zol / za;
        } else if (br == 0.0f) {
            regime = Real(3.0f);
            zol = old_ust < 0.01f ? br * gz1
                  : karman * (T)G / thx * za * old_mol / (old_ust * old_ust);
            rmol = zol / za;
        } else {
            regime = Real(4.0f);
            zol = old_ust < 0.01f ? br * gz1
                  : karman * (T)G / thx * za * old_mol / (old_ust * old_ust);
            Real zol10 = fmaxf(fminf(10.0f / za * zol, 0.0f), -9.9999f);
            Real zol2 = fmaxf(fminf(2.0f / za * zol, 0.0f), -9.9999f);
            zol = fmaxf(fminf(zol, 0.0f), -9.9999f);
            psim = sf_classic_table_t(zol, false); psih = sf_classic_table_t(zol, true);
            psim10 = sf_classic_table_t(zol10, false); psih10 = sf_classic_table_t(zol10, true);
            psim2 = sf_classic_table_t(zol2, false); psih2 = sf_classic_table_t(zol2, true);
            psih = fminf(psih, 0.9f * gz1); psim = fminf(psim, 0.9f * gz1);
            psih2 = fminf(psih2, 0.9f * gz2);
            psim10 = fminf(psim10, 0.9f * gz10);
            psih10 = fminf(psih10, 0.9f * gz10);
            rmol = zol / za;
        }
    } else {
        zol = Real(0.0f);
        if (br > 0.0f) zol = sf_zolri_t(fminf(br, 250.0f), za, z0);
        else if (br < 0.0f)
            zol = old_ust < 0.001f ? br * gz1
                  : sf_zolri_t(fmaxf(br, -250.0f), za, z0);
        Real zz = zol * (za + z0) / za, z10 = zol * (10.0f + z0) / za;
        Real z2 = zol * (2.0f + z0) / za, zz0 = zol * z0 / za;
        Real scalar_z = land ? zol * 0.01f / za : zz0;
        if (br > 0.0f) {
            regime = Real(1.0f);
            psim = sf_psim_stable_t(zz) - sf_psim_stable_t(zz0);
            psih = sf_psih_stable_t(zz) - sf_psih_stable_t(zz0);
            psim10 = sf_psim_stable_t(z10) - sf_psim_stable_t(zz0);
            psih10 = sf_psih_stable_t(z10) - sf_psih_stable_t(zz0);
            psim2 = sf_psim_stable_t(z2) - sf_psim_stable_t(zz0);
            psih2 = sf_psih_stable_t(z2) - sf_psih_stable_t(zz0);
            pq = sf_psih_stable_t(zol) - sf_psih_stable_t(scalar_z);
            pq2 = sf_psih_stable_t(2.0f / za * zol) - sf_psih_stable_t(scalar_z);
            pq10 = sf_psih_stable_t(10.0f / za * zol) - sf_psih_stable_t(scalar_z);
        } else if (br == 0.0f) {
            regime = Real(3.0f); zol = Real(0.0f);
        } else {
            regime = Real(4.0f);
            psim = sf_psim_unstable_t(zz) - sf_psim_unstable_t(zz0);
            psih = sf_psih_unstable_t(zz) - sf_psih_unstable_t(zz0);
            psim10 = sf_psim_unstable_t(z10) - sf_psim_unstable_t(zz0);
            psih10 = sf_psih_unstable_t(z10) - sf_psih_unstable_t(zz0);
            psim2 = sf_psim_unstable_t(z2) - sf_psim_unstable_t(zz0);
            psih2 = sf_psih_unstable_t(z2) - sf_psih_unstable_t(zz0);
            pq = sf_psih_unstable_t(zol) - sf_psih_unstable_t(scalar_z);
            pq2 = sf_psih_unstable_t(2.0f / za * zol) - sf_psih_unstable_t(scalar_z);
            pq10 = sf_psih_unstable_t(10.0f / za * zol) - sf_psih_unstable_t(scalar_z);
            psih = fminf(psih, 0.9f * gz1); psim = fminf(psim, 0.9f * gz1);
            psih2 = fminf(psih2, 0.9f * gz2);
            psim10 = fminf(psim10, 0.9f * gz10);
            psih10 = fminf(psih10, 0.9f * gz10);
        }
        rmol = zol / za;
    }

    Real psix = gz1 - psim, psix10 = gz10 - psim10;
    Real psit = option == 91 ? fmaxf(gz1 - psih, 2.0f) : gz1 - psih;
    Real psit2 = gz2 - psih2;
    Real zl = land ? Real(0.01f) : z0;
    Real psiq = logf(karman * old_ust * za / xka + za / zl)
              - (option == 91 ? psih : pq);
    Real psiq2 = logf(karman * old_ust * 2.0f / xka + 2.0f / zl)
               - (option == 91 ? psih2 : pq2);
    Real psiq10 = logf(karman * old_ust * 10.0f / xka + 10.0f / zl)
                - (option == 91 ? psih10 : pq10);

    if (!land) {
        Real visc = (1.32f + 0.009f * (temp - 273.15f)) * 1.0e-5f;
        Real restar = old_ust * z0 / visc;
        Real z0t = fminf(fmaxf(5.5e-5f * powf(restar, -0.60f), 2.0e-9f), 1.0e-4f);
        if (option == 91) {
            psiq = fmaxf(logf((za + z0t) / z0t) - psih, 2.0f);
            psit = fmaxf(logf((za + z0t) / z0t) - psih, 2.0f);
            psiq2 = fmaxf(logf((2.0f + z0t) / z0t) - psih2, 2.0f);
            psit2 = fmaxf(logf((2.0f + z0t) / z0t) - psih2, 2.0f);
            psiq10 = fmaxf(logf((10.0f + z0t) / z0t) - psih10, 2.0f);
        } else {
            psih = sf_rev_heat_psi_t(zol, za, z0t, za);
            psih2 = sf_rev_heat_psi_t(zol, za, z0t, Real(2.0f));
            psih10 = sf_rev_heat_psi_t(zol, za, z0t, Real(10.0f));
            psit = logf((za + z0t) / z0t) - psih;
            psit2 = logf((2.0f + z0t) / z0t) - psih2;
            psiq = psit; psiq2 = psit2;
            psiq10 = logf((10.0f + z0t) / z0t) - psih10;
        }
    }

    if (isftcflx == 1 && !land) {
        Real z0q(1.0e-4f);
        if (option == 91) {
            psiq = logf(za / z0q) - psih;
            psiq2 = logf(2.0f / z0q) - psih2;
            psiq10 = logf(10.0f / z0q) - psih10;
        } else {
            psih = sf_rev_heat_psi_t(zol, za, z0q, za);
            psih2 = sf_rev_heat_psi_t(zol, za, z0q, Real(2.0f));
            psih10 = sf_rev_heat_psi_t(zol, za, z0q, Real(10.0f));
            psiq = logf((za + z0q) / z0q) - psih;
            psiq2 = logf((2.0f + z0q) / z0q) - psih2;
            psiq10 = logf((10.0f + z0q) / z0q) - psih10;
        }
        psit = psiq; psit2 = psiq2;
    } else if (isftcflx == 2 && !land) {
        Real visc = (1.32f + 0.009f * (temp - 273.15f)) * 1.0e-5f;
        Real restar = old_ust * z0 / visc;
        Real gz0t = 0.4f * (7.3f * powf(restar, 0.25f) * sqrtf(0.71f) - 5.0f);
        Real gz0q = 0.4f * (7.3f * powf(restar, 0.25f) * sqrtf(0.60f) - 5.0f);
        if (option == 91) {
            psit = gz1 - psih + gz0t; psiq = gz1 - psih + gz0q;
            psit2 = gz2 - psih2 + gz0t; psiq2 = gz2 - psih2 + gz0q;
            psiq10 = gz10 - psih + gz0q;
        } else {
            Real z0t = z0 / expf(gz0t), z0q = z0 / expf(gz0q);
            Real pht = sf_rev_heat_psi_t(zol, za, z0t, za);
            Real pht2 = sf_rev_heat_psi_t(zol, za, z0t, Real(2.0f));
            psit = logf((za + z0t) / z0t) - pht;
            psit2 = logf((2.0f + z0t) / z0t) - pht2;
            psih = sf_rev_heat_psi_t(zol, za, z0q, za);
            psih2 = sf_rev_heat_psi_t(zol, za, z0q, Real(2.0f));
            psih10 = sf_rev_heat_psi_t(zol, za, z0q, Real(10.0f));
            psiq = logf((za + z0q) / z0q) - psih;
            psiq2 = logf((2.0f + z0q) / z0q) - psih2;
            psiq10 = logf((10.0f + z0q) / z0q) - psih10;
        }
    }

    Real ck = (karman / psix10) * (karman / psiq10);
    Real cd = (karman / psix10) * (karman / psix10);
    Real cka = (karman / psix) * (karman / psiq);
    Real cda = (karman / psix) * (karman / psix);
    if (iz0tlnd >= 1 && land) {
        Real visc = (1.32f + 0.009f * (temp - 273.15f)) * 1.0e-5f;
        Real restar = old_ust * z0 / visc;
        Real czil;
        if (iz0tlnd == 1) czil = powf(10.0f, -0.40f * z0 / 0.07f);
        else if (iz0tlnd == 2) czil = Real(0.1f);
        else {
            Real bare = 1.0f - fminf(fmaxf(vegfra_v, 0.0f), 1.0f);
            czil = 0.8f * bare * bare;
            restar = old_ust * 0.01f / 1.5e-5f;
        }
        if (option == 91) {
            Real add = czil * karman * sqrtf(restar);
            if (iz0tlnd == 3) add = fminf(add, logf(z0 / 1.0e-6f));
            psit = psiq = gz1 - psih + add;
            psit2 = psiq2 = gz2 - psih2 + add;
        } else {
            Real z0t = z0 / expf(czil * karman * sqrtf(restar));
            if (iz0tlnd == 3) z0t = fmaxf(z0t, 1.0e-6f);
            psih = sf_rev_heat_psi_t(zol, za, z0t, za);
            psih2 = sf_rev_heat_psi_t(zol, za, z0t, Real(2.0f));
            psih10 = sf_rev_heat_psi_t(zol, za, z0t, Real(10.0f));
            psit = psiq = logf((za + z0t) / z0t) - psih;
            psit2 = psiq2 = logf((2.0f + z0t) / z0t) - psih2;
        }
    }

    Real new_ust = 0.5f * old_ust + 0.5f * karman * wspd / psix;
    Real u10 = uu * psix10 / psix, v10 = vv * psix10 / psix;
    Real th2 = thgb + (thx - thgb) * psit2 / psit;
    Real q2 = qs + (qvx - qs) * psiq2 / psiq;
    Real t2 = th2 * powf(ps / (T)P0, (T)RCP);
    if (land) new_ust = fmaxf(new_ust, option == 91 ? 0.1f : 0.001f);
    Real new_mol = karman * (thx - thgb) / psit;

    Real z0out = z0;
    if (isfflx && !land) {
        z0out = fminf(0.0185f * new_ust * new_ust / (T)G
                      + 0.11f * 1.5e-5f / new_ust, 2.85e-3f);
        if (isftcflx == 3) {
            Real u10n = fminf(new_ust / karman * logf(10.0f / z0), 19.0f);
            Real alpha = fmaxf(0.0017f * u10n - 0.005f, 0.0f);
            z0out = fminf(alpha * new_ust * new_ust / (T)G
                          + 0.11f * 1.5e-5f / fmaxf(new_ust, 0.01f), 2.85e-3f);
        } else if (isftcflx != 0) {
            Real zw = fminf(powf(new_ust / 1.06f, 0.3f), 1.0f);
            Real zn1 = 0.011f * new_ust * new_ust / (T)G + 1.59e-5f;
            Real zn2 = 10.0f * expf(-9.5f * powf(new_ust, -0.3333f))
                       + 0.11f * 1.5e-5f / fmaxf(new_ust, 0.01f);
            z0out = fminf(fmaxf((1.0f - zw) * zn1 + zw * zn2, 1.27e-7f), 2.85e-3f);
        }
    }

    Real flhc(0.0f), flqc(0.0f), new_hfx(0.0f), new_qfx(0.0f);
    Real lh(0.0f), chs(0.0f), chs2(0.0f), cqs2(0.0f);
    if (isfflx) {
        flqc = rho * mavail_v * new_ust * karman / psiq;
        if (fabsf(thx - thgb) > 1.0e-5f)
            flhc = cpm * rho * new_ust * new_mol / (thx - thgb);
        new_qfx = flqc * (qs - qvx); lh = (T)XLV * new_qfx;
        new_hfx = flhc * (thgb - thx);
        chs = new_ust * karman / psiq;
        cqs2 = new_ust * karman / psiq2;
        chs2 = new_ust * karman / psit2;
    }

    out[0]  = z0out;   out[1]  = new_ust; out[2]  = new_mol;
    out[3]  = new_hfx; out[4]  = new_qfx; out[5]  = qs;
    out[6]  = zol;     out[7]  = regime;  out[8]  = psim;
    out[9]  = psih;    out[10] = psix;    out[11] = psit;    out[12] = lh;
    out[13] = u10;     out[14] = v10;     out[15] = th2;     out[16] = t2;
    out[17] = q2;      out[18] = chs;     out[19] = chs2;    out[20] = cqs2;
    out[21] = flhc;    out[22] = flqc;    out[23] = qgh;     out[24] = rmol;
    out[25] = wspd;    out[26] = br;      out[27] = gz1;     out[28] = cpm;
    out[29] = ck;      out[30] = cka;     out[31] = cd;      out[32] = cda;
}

template <typename T>
__device__ void sfclay_fwd_impl(
    const T* const* in_ptrs, T* const* out_ptrs,
    float dx, int option, int isfflx, int isftcflx, int iz0tlnd, int col0, int count, int n)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int idx = col0 + local;
    if (idx >= n) return;
    // in_ptrs: 18 active + xland (18), lakemask (19)
    T out[33];
    bool land = in_ptrs[18][idx] < (T)1.5f;
    bool lake_zero = in_ptrs[19][idx] == (T)0.0f;
    sfclay_core<T>(
        in_ptrs[0][idx], in_ptrs[1][idx], in_ptrs[2][idx], in_ptrs[3][idx],
        in_ptrs[4][idx], in_ptrs[5][idx], in_ptrs[6][idx], in_ptrs[7][idx],
        in_ptrs[8][idx], in_ptrs[9][idx], land, lake_zero, in_ptrs[10][idx],
        in_ptrs[11][idx], in_ptrs[12][idx], in_ptrs[13][idx], in_ptrs[14][idx],
        in_ptrs[15][idx], in_ptrs[16][idx], in_ptrs[17][idx],
        dx, option, isfflx, isftcflx, iz0tlnd, out);
    for (int m = 0; m < 33; ++m) {
        if (out_ptrs[m]) out_ptrs[m][idx] = out[m];
    }
}

template <typename T>
__device__ void sfclay_tlm_impl(
    const T* const* in_ptrs, const T* const* din_ptrs, T* const* dout_ptrs,
    float dx, int option, int isfflx, int isftcflx, int iz0tlnd, int col0, int count, int n)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int idx = col0 + local;
    if (idx >= n) return;
    using Real = ad::Dual<T>;
    auto rd = [&](int k) -> Real {
        return Real(in_ptrs[k][idx], din_ptrs[k] ? din_ptrs[k][idx] : (T)0);
    };
    bool land = in_ptrs[18][idx] < (T)1.5f;
    bool lake_zero = in_ptrs[19][idx] == (T)0.0f;
    Real out[33];
    sfclay_core<Real>(
        rd(0), rd(1), rd(2), rd(3), rd(4), rd(5), rd(6), rd(7), rd(8), rd(9),
        land, lake_zero, rd(10), rd(11), rd(12), rd(13), rd(14), rd(15), rd(16), rd(17),
        dx, option, isfflx, isftcflx, iz0tlnd, out);
    for (int m = 0; m < 33; ++m) {
        if (dout_ptrs[m]) dout_ptrs[m][idx] = out[m].d;
    }
}

template <typename T>
__device__ void sfclay_adj_impl(
    const T* const* in_ptrs, const T* const* out_bar_ptrs, T* const* in_bar_ptrs,
    float dx, int option, int isfflx, int isftcflx, int iz0tlnd,
    int col0, int count, int n,
    ad::TapeNode<T>* base_nodes, T* base_adj, int max_nodes, int* ovf, int* max_used)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int idx = col0 + local;
    if (idx >= n) return;
    ad::RevTape<T> tape;
    tape.init(base_nodes, base_adj, max_nodes, (long long)local, ovf);
    using Real = ad::RevVar<T>;
    int leaves[18];
    Real inp[18];
    for (int k = 0; k < 18; ++k) {
        inp[k] = Real::input(tape, in_ptrs[k][idx]);
        leaves[k] = inp[k].idx;
    }
    bool land = in_ptrs[18][idx] < (T)1.5f;
    bool lake_zero = in_ptrs[19][idx] == (T)0.0f;
    Real out[33];
    sfclay_core<Real>(
        inp[0], inp[1], inp[2], inp[3], inp[4], inp[5], inp[6], inp[7], inp[8], inp[9],
        land, lake_zero, inp[10], inp[11], inp[12], inp[13], inp[14], inp[15], inp[16], inp[17],
        dx, option, isfflx, isftcflx, iz0tlnd, out);
    if (max_used) atomicMax(max_used, tape.top);
    tape.zero_adj();
    for (int m = 0; m < 33; ++m) {
        if (out_bar_ptrs[m] && out[m].idx >= 0) {
            tape.seed_idx(out[m].idx, out_bar_ptrs[m][idx]);
        }
    }
    tape.reverse();
    for (int k = 0; k < 18; ++k) {
        if (in_bar_ptrs[k]) in_bar_ptrs[k][idx] = tape.grad_idx(leaves[k]);
    }
}

extern "C" {
__global__ void sfclay_fwd_f64(
    const double* const* in_ptrs, double* const* out_ptrs,
    float dx, int option, int isfflx, int isftcflx, int iz0tlnd, int col0, int count, int n) {
    sfclay_fwd_impl<double>(in_ptrs, out_ptrs, dx, option, isfflx, isftcflx, iz0tlnd, col0, count, n);
}
__global__ void sfclay_tlm_f32(
    const float* const* in_ptrs, const float* const* din_ptrs, float* const* dout_ptrs,
    float dx, int option, int isfflx, int isftcflx, int iz0tlnd, int col0, int count, int n) {
    sfclay_tlm_impl<float>(in_ptrs, din_ptrs, dout_ptrs, dx, option, isfflx, isftcflx, iz0tlnd, col0, count, n);
}
__global__ void sfclay_tlm_f64(
    const double* const* in_ptrs, const double* const* din_ptrs, double* const* dout_ptrs,
    float dx, int option, int isfflx, int isftcflx, int iz0tlnd, int col0, int count, int n) {
    sfclay_tlm_impl<double>(in_ptrs, din_ptrs, dout_ptrs, dx, option, isfflx, isftcflx, iz0tlnd, col0, count, n);
}
__global__ void sfclay_adj_f32(
    const float* const* in_ptrs, const float* const* out_bar_ptrs, float* const* in_bar_ptrs,
    float dx, int option, int isfflx, int isftcflx, int iz0tlnd, int col0, int count, int n,
    void* base_nodes, float* base_adj, int max_nodes, int* ovf, int* max_used) {
    sfclay_adj_impl<float>(in_ptrs, out_bar_ptrs, in_bar_ptrs, dx, option, isfflx, isftcflx, iz0tlnd,
        col0, count, n, (ad::TapeNode<float>*)base_nodes, base_adj, max_nodes, ovf, max_used);
}
__global__ void sfclay_adj_f64(
    const double* const* in_ptrs, const double* const* out_bar_ptrs, double* const* in_bar_ptrs,
    float dx, int option, int isfflx, int isftcflx, int iz0tlnd, int col0, int count, int n,
    void* base_nodes, double* base_adj, int max_nodes, int* ovf, int* max_used) {
    sfclay_adj_impl<double>(in_ptrs, out_bar_ptrs, in_bar_ptrs, dx, option, isfflx, isftcflx, iz0tlnd,
        col0, count, n, (ad::TapeNode<double>*)base_nodes, base_adj, max_nodes, ovf, max_used);
}
}
"""


@lru_cache(maxsize=1)
def _sfclay_ad_module() -> cp.RawModule:
    src = _base_ad_header() + _SFCLAY_AD_BODY
    mod = cp.RawModule(code=src, options=("-std=c++17",))
    mod.compile()
    return mod


def _ptr_table(arrays: list[cp.ndarray | None]) -> cp.ndarray:
    ptrs = [0 if a is None else int(a.data.ptr) for a in arrays]
    return cp.asarray(np.array(ptrs, dtype=np.uint64))


def sfclay_column_fwd(inputs: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    """Exact unmodified arwen_global 0.4.0 sfclay_column forward pass (0 differing bits)."""
    shape = inputs["u"].shape
    n = int(np.prod(shape))
    outs = {}
    for name in SFCLAY_ALL_OUTPUTS:
        if name in SFCLAY_INOUT_INPUTS:
            outs[name] = cp.ascontiguousarray(inputs[name], dtype=cp.float32).copy()
        else:
            outs[name] = cp.empty(shape, dtype=cp.float32)
    ro = tuple(cp.ascontiguousarray(inputs[k], dtype=cp.float32) for k in SFCLAY_RO_INPUTS)
    out_tup = tuple(outs[k] for k in SFCLAY_ALL_OUTPUTS)
    ker = get_kernel("sfclay", "sfclay_column")
    tpb = 128
    blocks = (n + tpb - 1) // tpb
    ker(
        (blocks,), (tpb,),
        ro + out_tup + (
            np.float32(scalars["dx"]),
            np.int32(scalars["option"]),
            np.int32(scalars["isfflx"]),
            np.int32(scalars["isftcflx"]),
            np.int32(scalars["iz0tlnd"]),
            np.int32(n),
        ),
    )
    return outs


def _sfclay_ordered_inputs(inputs: dict[str, cp.ndarray], dtype) -> list[cp.ndarray]:
    order = list(SFCLAY_ACTIVE_INPUTS_ALL) + ["xland", "lakemask"]
    return [cp.ascontiguousarray(inputs[k], dtype=dtype) for k in order]


def sfclay_column_fwd_fp64(inputs: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    in_arrs = _sfclay_ordered_inputs(inputs, cp.float64)
    shape = in_arrs[0].shape
    n = int(np.prod(shape))
    outs = {k: cp.empty(shape, dtype=cp.float64) for k in SFCLAY_ALL_OUTPUTS}
    in_tbl = _ptr_table(in_arrs)
    out_tbl = _ptr_table([outs[k] for k in SFCLAY_ALL_OUTPUTS])
    ker = _sfclay_ad_module().get_function("sfclay_fwd_f64")
    tpb = 128
    blocks = (n + tpb - 1) // tpb
    ker(
        (blocks,), (tpb,),
        (in_tbl, out_tbl, np.float32(scalars["dx"]), np.int32(scalars["option"]),
         np.int32(scalars["isfflx"]), np.int32(scalars["isftcflx"]),
         np.int32(scalars["iz0tlnd"]), np.int32(0), np.int32(n), np.int32(n)),
    )
    return outs


def _as_f64(d: dict[str, cp.ndarray]) -> dict[str, cp.ndarray]:
    return {k: (v.astype(cp.float64) if (v is not None and getattr(v, "dtype", None) is not None
                                         and v.dtype.kind == "f") else v)
            for k, v in d.items()}


# The surface layer's derivative is carried in float64 whatever the inputs' type.  In float32 its
# tangent-linear and adjoint disagree in G2's dot product by 2.6e-5 to 3.0e-5 on the shipped case
# (above the 2e-5 tolerance), spread over every longitude band, while the float64 kernels on the same
# inputs agree to 5e-14: float32 rounding in the derivative arithmetic, not a wrong transpose.  The
# float32 tangent-linear's outputs were up to 5e-4 (relative L2) from the float64 ones (qfx, the latent
# heat flux, chs), so the float32 gradient was the less accurate one too.  Inputs are cast up, the
# derivative is linearised about them in float64, and the outputs come back in the inputs' type.
def sfclay_column_tlm(
    inputs: dict[str, cp.ndarray],
    d_inputs: dict[str, cp.ndarray],
    scalars: dict[str, Any],
) -> dict[str, cp.ndarray]:
    """Tangent-linear of sfclay_column, computed in float64 (outputs in the inputs' type)."""
    dtype = inputs["u"].dtype
    if dtype != cp.float64:
        out = _sfclay_column_tlm(_as_f64(inputs), _as_f64(d_inputs), scalars)
        return {k: v.astype(dtype) for k, v in out.items()}
    return _sfclay_column_tlm(inputs, d_inputs, scalars)


def _sfclay_column_tlm(
    inputs: dict[str, cp.ndarray],
    d_inputs: dict[str, cp.ndarray],
    scalars: dict[str, Any],
) -> dict[str, cp.ndarray]:
    dtype = inputs["u"].dtype
    tag, _, _ = _dtype_tag(dtype)
    in_arrs = _sfclay_ordered_inputs(inputs, dtype)
    din_arrs = [
        cp.ascontiguousarray(d_inputs[k], dtype=dtype) if (k in d_inputs and d_inputs[k] is not None) else None
        for k in SFCLAY_ACTIVE_INPUTS_ALL
    ]
    shape = in_arrs[0].shape
    n = int(np.prod(shape))
    douts = {k: cp.empty(shape, dtype=dtype) for k in SFCLAY_ALL_OUTPUTS}
    in_tbl = _ptr_table(in_arrs)
    din_tbl = _ptr_table(din_arrs)
    dout_tbl = _ptr_table([douts[k] for k in SFCLAY_ALL_OUTPUTS])
    ker = _sfclay_ad_module().get_function(f"sfclay_tlm_{tag}")
    tpb = 128
    blocks = (n + tpb - 1) // tpb
    ker(
        (blocks,), (tpb,),
        (in_tbl, din_tbl, dout_tbl, np.float32(scalars["dx"]), np.int32(scalars["option"]),
         np.int32(scalars["isfflx"]), np.int32(scalars["isftcflx"]),
         np.int32(scalars["iz0tlnd"]), np.int32(0), np.int32(n), np.int32(n)),
    )
    return douts


def sfclay_column_adj(
    inputs: dict[str, cp.ndarray],
    out_bars: dict[str, cp.ndarray],
    scalars: dict[str, Any],
    *,
    max_nodes: int = 4096,
    chunk_cols: int = 4096,
) -> dict[str, cp.ndarray]:
    """Adjoint of sfclay_column, computed in float64 (gradients in the inputs' type)."""
    dtype = inputs["u"].dtype
    if dtype != cp.float64:
        bars = _sfclay_column_adj(_as_f64(inputs), _as_f64(out_bars), scalars,
                                  max_nodes=max_nodes, chunk_cols=chunk_cols)
        return {k: v.astype(dtype) for k, v in bars.items()}
    return _sfclay_column_adj(inputs, out_bars, scalars, max_nodes=max_nodes, chunk_cols=chunk_cols)


def _sfclay_column_adj(
    inputs: dict[str, cp.ndarray],
    out_bars: dict[str, cp.ndarray],
    scalars: dict[str, Any],
    *,
    max_nodes: int = 4096,
    chunk_cols: int = 4096,
) -> dict[str, cp.ndarray]:
    dtype = inputs["u"].dtype
    tag, node_bytes, _ = _dtype_tag(dtype)
    in_arrs = _sfclay_ordered_inputs(inputs, dtype)
    shape = in_arrs[0].shape
    n = int(np.prod(shape))
    ob_arrs = [
        cp.ascontiguousarray(out_bars[k], dtype=dtype) if (k in out_bars and out_bars[k] is not None) else None
        for k in SFCLAY_ALL_OUTPUTS
    ]
    in_bars = {k: cp.zeros(shape, dtype=dtype) for k in SFCLAY_ACTIVE_INPUTS_ALL}
    in_tbl = _ptr_table(in_arrs)
    ob_tbl = _ptr_table(ob_arrs)
    ib_tbl = _ptr_table([in_bars[k] for k in SFCLAY_ACTIVE_INPUTS_ALL])

    chunk = min(chunk_cols, n)
    nodes_buf = cp.empty(chunk * max_nodes * node_bytes, dtype=cp.uint8)
    adj_buf = cp.empty(chunk * max_nodes, dtype=dtype)
    ovf = cp.zeros(1, dtype=cp.int32)
    max_used = cp.zeros(1, dtype=cp.int32)
    ker = _sfclay_ad_module().get_function(f"sfclay_adj_{tag}")
    tpb = 128
    for col0 in range(0, n, chunk):
        cnt = min(chunk, n - col0)
        blocks = (cnt + tpb - 1) // tpb
        ker(
            (blocks,), (tpb,),
            (in_tbl, ob_tbl, ib_tbl, np.float32(scalars["dx"]), np.int32(scalars["option"]),
             np.int32(scalars["isfflx"]), np.int32(scalars["isftcflx"]),
             np.int32(scalars["iz0tlnd"]), np.int32(col0), np.int32(cnt), np.int32(n),
             nodes_buf, adj_buf, np.int32(max_nodes), ovf, max_used),
        )
    ovf_val = int(ovf.get()[0])
    LAST_TAPE_STATS["sfclay_column"] = {"peak_nodes": int(max_used.get()[0]), "max_nodes": max_nodes, "ovf": ovf_val}
    assert ovf_val == 0, f"sfclay_column_adj tape overflow! ovf={ovf_val}, max_nodes={max_nodes}"
    return in_bars


# =============================================================================
# 2. YSU_COLUMN (ysu.cu)
# =============================================================================
YSU_3D_INPUTS = ("u", "v", "theta", "qv", "qc", "qi", "p", "exner", "dz", "rthraten")
YSU_PI_INPUT = "p_interface"
YSU_2D_ACTIVE_INPUTS = ("psfc", "znt", "ust", "hfx", "qfx", "wspd", "br", "psim", "psih", "u10", "v10")
YSU_ALL_ACTIVE_INPUTS = YSU_3D_INPUTS + (YSU_PI_INPUT,) + YSU_2D_ACTIVE_INPUTS
YSU_3D_OUTPUTS = ("du", "dv", "dtheta", "dqv", "dqc", "dqi", "exch_h", "exch_m")
YSU_2D_FLOAT_OUTPUTS = ("hpbl", "wstar", "delta", "topdown_radsum", "wstar3_2")
YSU_FLOAT_OUTPUTS = YSU_3D_OUTPUTS + YSU_2D_FLOAT_OUTPUTS
YSU_INT_OUTPUTS = ("kpbl", "cloudflg")

_YSU_AD_BODY = r"""
#define YSU_KMAX 128
#define YSUWS_SLOTS 18
#define YSUWS_LANES 32

template <typename Real>
struct YsuColT {
    Real* p;
    __device__ __forceinline__ Real& operator[](int k) const {
        return p[(size_t)k * (size_t)YSUWS_LANES];
    }
};

template <typename Real>
struct YsuColCT {
    const Real* p;
    __device__ __forceinline__ YsuColCT(const YsuColT<Real>& a) : p(a.p) {}
    __device__ __forceinline__ Real operator[](int k) const {
        return p[(size_t)k * (size_t)YSUWS_LANES];
    }
};

template <typename Real>
__device__ __forceinline__ YsuColT<Real> ysu_slot(Real* wsb, int slot, int wskp) {
    return YsuColT<Real>{wsb + (size_t)slot * (size_t)wskp * (size_t)YSUWS_LANES};
}

template <typename Real>
__device__ __forceinline__ Real ysu_min_t(const Real& a, const Real& b) {
    return ad::ad_isnan(a) ? a : (a < b ? a : b);
}
template <typename Real, typename S>
__device__ __forceinline__ Real ysu_min_t(const Real& a, S b) {
    return ad::ad_isnan(a) ? a : (a < b ? a : Real(b));
}
template <typename Real>
__device__ __forceinline__ Real ysu_max_t(const Real& a, const Real& b) {
    return ad::ad_isnan(a) ? a : (a > b ? a : b);
}
template <typename Real, typename S>
__device__ __forceinline__ Real ysu_max_t(const Real& a, S b) {
    return ad::ad_isnan(a) ? a : (a > b ? a : Real(b));
}
template <typename Real, typename S1, typename S2>
__device__ __forceinline__ Real ysu_clip_t(const Real& x, S1 lo, S2 hi) {
    return ysu_min_t(ysu_max_t(x, lo), hi);
}

template <typename Real>
__device__ __noinline__ void ysu_thomas_t(YsuColCT<Real> lower, YsuColCT<Real> diag,
                             YsuColCT<Real> upper, YsuColT<Real> rhs,
                             YsuColT<Real> gamma, int nz) {
    Real inv = 1.0f / diag[0];
    gamma[0] = upper[0] * inv;
    rhs[0] = rhs[0] * inv;
    for (int k = 1; k < nz - 1; ++k) {
        inv = 1.0f / (diag[k] - lower[k] * gamma[k - 1]);
        gamma[k] = upper[k] * inv;
        rhs[k] = (rhs[k] - lower[k] * rhs[k - 1]) * inv;
    }
    inv = 1.0f / (diag[nz - 1] - lower[nz - 1] * gamma[nz - 2]);
    rhs[nz - 1] = (rhs[nz - 1] - lower[nz - 1] * rhs[nz - 2]) * inv;
    for (int k = nz - 2; k >= 0; --k)
        rhs[k] = rhs[k] - gamma[k] * rhs[k + 1];
}

template <typename Real>
__device__ __noinline__ void ysu_diagnose_t(
    const ad::ColReader<Real>& r_u, const ad::ColReader<Real>& r_v,
    YsuColCT<Real> thv, YsuColCT<Real> za, Real thermal, Real br0,
    Real brcrit, int nz, int st, int col,
    Real* hpbl, int* kpbl, Real* brdn_out, Real* brup_out) {
    using T = typename ad::ScalarOf<Real>::type;
    Real brup = br0, brdn = brup;
    int kp = 1;
    bool crossed = false;
    for (int k = 1; k < nz; ++k) {
        if (!crossed) {
            brdn = brup;
            size_t q = (size_t)k * st + col;
            Real uk = r_u.get(q, k), vk = r_v.get(q, k);
            Real spdk2 = ysu_max_t(uk * uk + vk * vk, 1.0f);
            brup = (thv[k] - thermal) * ((T)G * za[k] / thv[0]) / spdk2;
            kp = k + 1;
            crossed = brup > brcrit;
        }
    }
    Real frac;
    if (brdn >= brcrit) frac = Real(0.0f);
    else if (brup <= brcrit) frac = Real(1.0f);
    else frac = (brcrit - brdn) / (brup - brdn);
    int kh = kp - 1;
    *hpbl = za[kh - 1] + frac * (za[kh] - za[kh - 1]);
    *kpbl = kp;
    *brdn_out = brdn;
    *brup_out = brup;
}

template <typename Real>
__device__ void ysu_core(
    const ad::ColReader<Real>& r_u, const ad::ColReader<Real>& r_v,
    const ad::ColReader<Real>& r_theta, const ad::ColReader<Real>& r_qv,
    const ad::ColReader<Real>& r_qc, const ad::ColReader<Real>& r_qi,
    const ad::ColReader<Real>& r_p, const ad::ColReader<Real>& r_pi,
    const ad::ColReader<Real>& r_exner, const ad::ColReader<Real>& r_dz,
    const ad::ColReader<Real>& r_rthraten,
    Real psfc_v, Real znt_v, Real us, Real hf, Real qf,
    Real wspd_v, Real br_v, Real psim_v, Real psih_v,
    bool is_water, Real u10_v, Real v10_v,
    const ad::OutWriter<Real>& w_du, const ad::OutWriter<Real>& w_dv,
    const ad::OutWriter<Real>& w_dtheta, const ad::OutWriter<Real>& w_dqv,
    const ad::OutWriter<Real>& w_dqc, const ad::OutWriter<Real>& w_dqi,
    const ad::OutWriter<Real>& w_exch_h, const ad::OutWriter<Real>& w_exch_m,
    const ad::OutWriter<Real>& w_hpbl, const ad::OutWriter<Real>& w_wstar,
    const ad::OutWriter<Real>& w_delta, const ad::OutWriter<Real>& w_radsum,
    const ad::OutWriter<Real>& w_wstar3_2,
    int* kpbl_out, int* cloudflg_out,
    float dt_f, int ysu_topdown_pblmix, int free_atmosphere_length,
    int nz, int st, int col, Real* wsb, int wskp)
{
    using T = typename ad::ScalarOf<Real>::type;
    YsuColT<Real> thv     = ysu_slot(wsb,  0, wskp);
    YsuColT<Real> thli    = ysu_slot(wsb,  1, wskp);
    YsuColT<Real> zq      = ysu_slot(wsb,  2, wskp);
    YsuColT<Real> za      = ysu_slot(wsb,  3, wskp);
    YsuColT<Real> dza     = ysu_slot(wsb,  4, wskp);
    YsuColT<Real> delp    = ysu_slot(wsb,  5, wskp);
    YsuColT<Real> xkzm    = ysu_slot(wsb,  6, wskp);
    YsuColT<Real> xkzh    = ysu_slot(wsb,  7, wskp);
    YsuColT<Real> xkzq    = ysu_slot(wsb,  8, wskp);
    YsuColT<Real> xkzml   = ysu_slot(wsb,  9, wskp);
    YsuColT<Real> xkzhl   = ysu_slot(wsb, 10, wskp);
    YsuColT<Real> zfacent = ysu_slot(wsb, 11, wskp);
    YsuColT<Real> entfac  = ysu_slot(wsb, 12, wskp);
    YsuColT<Real> lower   = ysu_slot(wsb, 13, wskp);
    YsuColT<Real> diag    = ysu_slot(wsb, 14, wskp);
    YsuColT<Real> upper   = ysu_slot(wsb, 15, wskp);
    YsuColT<Real> rhs     = ysu_slot(wsb, 16, wskp);
    YsuColT<Real> gamma   = ysu_slot(wsb, 17, wskp);

    if (us == 0.0f && hf == 0.0f && qf == 0.0f) {
        Real zero(0.0f);
        for (int k = 0; k < nz; ++k) {
            size_t q = (size_t)k * st + col;
            w_du.put(q, zero); w_dv.put(q, zero); w_dtheta.put(q, zero);
            w_dqv.put(q, zero); w_dqc.put(q, zero); w_dqi.put(q, zero);
            w_exch_h.put(q, zero); w_exch_m.put(q, zero);
        }
        w_hpbl.put((size_t)col, r_dz.get((size_t)col, 0));
        w_wstar.put((size_t)col, zero);
        w_delta.put((size_t)col, zero);
        w_radsum.put((size_t)col, zero);
        w_wstar3_2.put((size_t)col, zero);
        if (kpbl_out) kpbl_out[col] = 1;
        if (cloudflg_out) cloudflg_out[col] = 0;
        return;
    }

    const T xkzminm = (T)0.1f, xkzminh = (T)0.01f, xkzmax = (T)1000.0f;
    const T rimin = (T)(-100.0f), rlam = (T)30.0f, prmin = (T)0.25f, prmax = (T)4.0f;
    const T brcr_ub = (T)0.0f, brcr_sb = (T)0.25f, cori = (T)1.0e-4f;
    const T afac = (T)6.8f, bfac = (T)6.8f, phifac = (T)8.0f, sfcfrac = (T)0.1f;
    const T d1 = (T)0.02f, d2 = (T)0.05f, d3 = (T)0.001f;
    const T h2 = (T)0.666666666667f;
    const T zfmin = (T)1.0e-8f, aphi5 = (T)5.0f, aphi16 = (T)16.0f;
    const T tmin = (T)0.01f, gamcrt = (T)3.0f, gamcrq = (T)0.002f;
    const T karman = (T)0.4f, ep1 = (T)(RV / RD - 1.0f);
    const T dt2 = (T)(2.0f * dt_f), rdt = (T)1.0f / dt2;

    zq[0] = Real(0.0f);
    for (int k = 0; k < nz; ++k) {
        size_t q = (size_t)k * st + col;
        Real thk = r_theta.get(q, k);
        Real qvk = r_qv.get(q, k);
        Real qck = r_qc.get(q, k);
        Real qik = r_qi.get(q, k);
        Real exk = r_exner.get(q, k);
        thv[k] = thk * (1.0f + ep1 * qvk);
        thli[k] = (thk * exk - (T)XLV * qck / (T)CP - (T)2.834e6f * qik / (T)CP) / exk;
        zq[k + 1] = zq[k] + r_dz.get(q, k);
        delp[k] = r_pi.get((size_t)k * st + col, k) - r_pi.get((size_t)(k + 1) * st + col, k + 1);
    }
    for (int k = 0; k < nz; ++k) za[k] = 0.5f * (zq[k] + zq[k + 1]);
    dza[0] = za[0];
    for (int k = 1; k < nz; ++k) dza[k] = za[k] - za[k - 1];

    Real theta0 = r_theta.get((size_t)col, 0), qv0 = r_qv.get((size_t)col, 0);
    Real temp0 = theta0 * r_exner.get((size_t)col, 0);
    Real rho = psfc_v / ((T)RD * temp0 * (1.0f + ep1 * qv0));
    Real govrth = (T)G / theta0;
    Real u0 = r_u.get((size_t)col, 0), v0 = r_v.get((size_t)col, 0);
    Real wspd1 = sqrtf(u0 * u0 + v0 * v0) + 1.0e-9f;
    Real sflux = hf / rho / (T)CP + qf / rho * ep1 * theta0;
    Real thermal = thv[0], thermalli = thli[0];
    Real hpbl;
    int kpbl;
    Real brdn, brup;
    ysu_diagnose_t<Real>(r_u, r_v, thv, za, thermal, br_v, Real(brcr_ub), nz, st, col,
                         &hpbl, &kpbl, &brdn, &brup);
    if (hpbl < zq[1]) kpbl = 1;
    bool pblflg = kpbl > 1;
    bool sfcflg = br_v <= 0.0f;
    Real zol1 = ysu_max_t(br_v * psim_v * psim_v / psih_v, rimin);
    zol1 = sfcflg ? ysu_min_t(zol1, -zfmin) : ysu_max_t(zol1, zfmin);
    Real hol1 = zol1 * hpbl / za[0] * sfcfrac;
    Real phim, phih, wstar3, wstar;
    if (sfcflg) {
        phim = powf(1.0f - aphi16 * hol1, -0.25f);
        phih = powf(1.0f - aphi16 * hol1, -0.5f);
        wstar3 = govrth * ysu_max_t(sflux, 0.0f) * hpbl;
        wstar = cbrtf(ysu_max_t(wstar3, 0.0f));
    } else {
        phim = phih = 1.0f + aphi5 * hol1;
        wstar3 = wstar = Real(0.0f);
    }
    Real ust3 = us * us * us;
    Real wscale = cbrtf(ysu_max_t(ust3 + phifac * karman * wstar3 * 0.5f, 0.0f));
    wscale = ysu_min_t(wscale, us * aphi16);
    wscale = ysu_max_t(wscale, us / aphi5);
    Real hgamt(0.0f), hgamq(0.0f), hgamu(0.0f), hgamv(0.0f);
    if (sfcflg && sflux > 0.0f) {
        Real gamfac = bfac / rho / wscale;
        hgamt = ysu_min_t(gamfac * hf / (T)CP, gamcrt);
        hgamq = ysu_min_t(gamfac * qf, gamcrq);
        Real vpert = (hgamt + ep1 * theta0 * hgamq) / bfac * afac;
        thermal = thermal + ysu_max_t(vpert, 0.0f) * ysu_min_t(za[0] / (sfcfrac * hpbl), 1.0f);
        thermalli = thermalli + ysu_max_t(vpert, 0.0f) * ysu_min_t(za[0] / (sfcfrac * hpbl), 1.0f);
        hgamt = ysu_max_t(hgamt, 0.0f);
        hgamq = ysu_max_t(hgamq, 0.0f);
        Real cg = -15.9f * us * us / ysu_max_t(wspd_v, 1.0e-9f) * wstar3
                / ysu_max_t(wscale * wscale * wscale * wscale, 1.0e-20f);
        hgamu = cg * u0;
        hgamv = cg * v0;
        if (pblflg) {
            ysu_diagnose_t<Real>(r_u, r_v, thv, za, thermal, br_v, Real(brcr_ub), nz, st, col,
                                 &hpbl, &kpbl, &brdn, &brup);
        }
    } else pblflg = false;

    if (ysu_topdown_pblmix) {
        bool definebrup = false;
        int kpblold = kpbl;
        for (int fk = kpblold; fk <= nz - 1; ++fk) {
            int k = fk - 1;
            size_t q = (size_t)k * st + col;
            Real uk = r_u.get(q, k), vk = r_v.get(q, k);
            Real spdk2 = ysu_max_t(uk * uk + vk * vk, 1.0f);
            Real bruptmp = (thli[k] - thermalli) * ((T)G * za[k] / thli[0]) / spdk2;
            bool stable_li = bruptmp >= brcr_ub;
            if (definebrup) {
                kpbl = fk;
                brup = bruptmp;
                definebrup = false;
            }
            if (!stable_li) {
                brdn = bruptmp;
                definebrup = true;
                pblflg = true;
            }
        }
    }
    if (pblflg) {
        if (kpbl <= 1) {
            pblflg = false;
        } else {
            int kh = kpbl - 1;
            Real frac;
            if (brdn >= brcr_ub) frac = Real(0.0f);
            else if (brup <= brcr_ub) frac = Real(1.0f);
            else frac = (brcr_ub - brdn) / (brup - brdn);
            hpbl = za[kh - 1] + frac * (za[kh] - za[kh - 1]);
            if (hpbl < zq[1]) kpbl = 1;
            if (kpbl <= 1) pblflg = false;
        }
    }

    if (!sfcflg && hpbl < zq[1]) {
        Real brcrit(brcr_sb);
        if (is_water) {
            Real ross = ysu_max_t(hypotf(u10_v, v10_v), 1.0e-9f) / (cori * znt_v);
            brcrit = ysu_min_t(0.16f * powf(1.0e-7f * ross, -0.18f), 0.3f);
        }
        ysu_diagnose_t<Real>(r_u, r_v, thv, za, thermal, br_v, brcrit, nz, st, col,
                             &hpbl, &kpbl, &brdn, &brup);
        if (hpbl < zq[1]) kpbl = 1;
        if (kpbl <= 1) pblflg = false;
    }

    Real wm2(0.0f), we(0.0f), hfxpbl(0.0f), qfxpbl(0.0f);
    Real ufxpbl(0.0f), vfxpbl(0.0f), delta(0.0f);
    Real wstar3_2(0.0f), topdown_radsum(0.0f);
    bool cloudflg = false;
    if (pblflg) {
        int kt = kpbl - 2;
        Real wm3 = wstar3 + 5.0f * ust3;
        wm2 = powf(ysu_max_t(wm3, 0.0f), h2);
        Real bfxpbl = -0.15f * thv[0] / (T)G * wm3 / hpbl;
        Real dthv = ysu_max_t(thv[kt + 1] - thv[kt], tmin);
        we = ysu_max_t(bfxpbl / dthv, -sqrtf(wm2));
        size_t qkt = (size_t)kt * st + col;
        if (ysu_topdown_pblmix && kpbl < nz
                && r_qc.get(qkt, kt) + r_qi.get(qkt, kt) > 1.0e-5f) {
            cloudflg = true;
            Real ptop = r_pi.get((size_t)(kt + 1) * st + col, kt + 1);
            Real templ = thli[kt] * powf(ptop / 100000.0f, (T)RCP);
            Real rvls = 100.0f * 6.112f
                      * expf(17.67f * (templ - 273.16f) / (templ - 29.65f))
                      * ((T)EP2 / ptop);
            Real qsum = r_qv.get(qkt, kt) + r_qc.get(qkt, kt);
            Real temps = templ + (qsum - rvls)
                       / ((T)CP / (T)XLV + (T)EP2 * (T)XLV * rvls / ((T)RD * templ * templ));
            rvls = 100.0f * 6.112f
                 * expf(17.67f * (temps - 273.15f) / (temps - 29.65f))
                 * ((T)EP2 / ptop);
            Real rcldb = ysu_max_t(qsum - rvls, 0.0f);
            int kabove = kt + 2;
            size_t qab = (size_t)kabove * st + col;
            Real dthv_cloud = (thli[kabove]
                    + r_theta.get(qab, kabove) * ep1
                    * (r_qv.get(qab, kabove) + r_qc.get(qab, kabove)))
                    - (thli[kt] + r_theta.get(qkt, kt) * ep1 * qsum);
            dthv_cloud = ysu_max_t(dthv_cloud, 0.1f);
            Real tmp1 = (T)XLV / (T)CP * rcldb / (r_exner.get(qkt, kt) * dthv_cloud);
            Real ent_eff = 0.2f * 8.0f * tmp1 + 0.2f;
            for (int kk = 0; kk <= kt; ++kk) {
                size_t qkk = (size_t)kk * st + col;
                Real radflux = r_rthraten.get(qkk, kk) * r_exner.get(qkk, kk);
                radflux = radflux * ((T)CP / (T)G
                         * (r_pi.get((size_t)kk * st + col, kk)
                            - r_pi.get((size_t)(kk + 1) * st + col, kk + 1)));
                if (radflux < 0.0f) topdown_radsum = topdown_radsum + fabsf(radflux);
            }
            topdown_radsum = ysu_max_t(topdown_radsum, 0.0f);
            Real tk = r_theta.get(qkt, kt) * r_exner.get(qkt, kt);
            Real rho2 = r_p.get(qkt, kt) / ((T)RD * tk * (1.0f + ep1 * r_qv.get(qkt, kt)));

            Real bfx0 = ysu_max_t(sflux, 0.0f);
            wm3 = govrth * bfx0 * hpbl + 5.0f * ust3;
            wm2 = powf(wm3, h2);
            bfxpbl = -0.15f * thv[0] / (T)G * wm3 / hpbl;
            dthv = ysu_max_t(thv[kt + 1] - thv[kt], tmin);
            we = ysu_max_t(bfxpbl / dthv, -sqrtf(wm2));

            bfx0 = ysu_max_t(topdown_radsum / rho2 / (T)CP, 0.0f);
            Real wm3_top = (T)G / thv[kt] * bfx0 * hpbl;
            Real wm2_top = powf(wm3_top, h2);
            wm2 = wm2 + wm2_top;
            bfxpbl = -ent_eff * bfx0;
            dthv = ysu_max_t(thv[kt + 1] - thv[kt], 0.1f);
            we = we + ysu_max_t(bfxpbl / dthv, -sqrtf(wm2_top));
            wstar3_2 = (T)G / thv[kt] * bfx0 * hpbl;
            wscale = cbrtf(ust3 + phifac * karman * (wstar3 + wstar3_2) * 0.5f);
            wscale = ysu_min_t(wscale, us * aphi16);
            wscale = ysu_max_t(wscale, us / aphi5);
            Real gamfac = bfac / rho / wscale;
            hgamt = ysu_min_t(gamfac * hf / (T)CP, gamcrt);
            hgamq = ysu_min_t(gamfac * qf, gamcrq);
            gamfac = bfac / rho2 / wscale;
            Real hgamt2 = ysu_min_t(gamfac * topdown_radsum / (T)CP, gamcrt);
            hgamt = ysu_max_t(hgamt, 0.0f) + ysu_max_t(hgamt2, 0.0f);
            Real cg = -15.9f * us * us / ysu_max_t(wspd_v, 1.0e-9f)
                    * (wstar3 + wstar3_2)
                    / ysu_max_t(wscale * wscale * wscale * wscale, 1.0e-20f);
            hgamu = cg * u0;
            hgamv = cg * v0;
        }
        size_t qkt1 = (size_t)(kt + 1) * st + col;
        Real dth = ysu_max_t(r_theta.get(qkt1, kt + 1) - r_theta.get(qkt, kt), tmin);
        Real dqq = ysu_min_t(r_qv.get(qkt1, kt + 1) - r_qv.get(qkt, kt), 0.0f);
        hfxpbl = we * dth;
        qfxpbl = we * dqq;
        Real dux = r_u.get(qkt1, kt + 1) - r_u.get(qkt, kt);
        Real dvx = r_v.get(qkt1, kt + 1) - r_v.get(qkt, kt);
        if (dux > tmin) ufxpbl = ysu_max_t(we * dux, -us * us);
        else if (dux < -tmin) ufxpbl = ysu_min_t(we * dux, us * us);
        if (dvx > tmin) vfxpbl = ysu_max_t(we * dvx, -us * us);
        else if (dvx < -tmin) vfxpbl = ysu_min_t(we * dvx, us * us);
        Real delb = govrth * d3 * hpbl;
        delta = ysu_min_t(d1 * hpbl + d2 * wm2 / delb, 100.0f);
    }
    for (int k = 0; k < nz; ++k) {
        entfac[k] = Real(1.0e30f);
        if (pblflg && delta > 0.0f && k + 1 >= kpbl) {
            Real e = (zq[k + 1] - hpbl) / delta;
            entfac[k] = e * e;
        }
        xkzm[k] = xkzh[k] = xkzq[k] = Real(0.0f);
        if (k < nz - 1) {
            xkzm[k] = Real(xkzminm);
            xkzh[k] = xkzq[k] = Real(xkzminh);
        }
        xkzml[k] = xkzhl[k] = zfacent[k] = Real(0.0f);
    }

    for (int k = 0; k < nz; ++k) {
        if (k + 1 < kpbl) {
            Real zfac = ysu_clip_t(1.0f - (zq[k + 1] - za[0]) / (hpbl - za[0]), zfmin, 1.0f);
            zfacent[k] = powf(1.0f - zfac, 3.0f);
            Real wsk = cbrtf(ysu_max_t(ust3 + phifac * karman * wstar3 * (1.0f - zfac), 0.0f));
            Real wsk2 = cbrtf(ysu_max_t(phifac * karman * wstar3_2 * zfac, 0.0f));
            Real prfac(0.0f), prfac2(0.0f), prnumfac(0.0f);
            if (sfcflg) {
                prfac = Real(bfac * karman * sfcfrac);
                Real wsum = wstar3 + wstar3_2;
                prfac2 = 15.9f * wsum / ust3 / (1.0f + 4.0f * karman * wsum / ust3);
                if (!ad::ad_isfinite(prfac2)) {
                    double u3 = (double)ad::val_of(us) * (double)ad::val_of(us) * (double)ad::val_of(us);
                    double w = (double)ad::val_of(wstar3) + (double)ad::val_of(wstar3_2);
                    if (u3 > 0.0)
                        prfac2 = Real((T)(15.9 * w / u3 / (1.0 + 4.0 * (double)karman * w / u3)));
                    else
                        prfac2 = w > 0.0 ? Real((T)(15.9 / (4.0 * (double)karman))) : Real(0.0f);
                }
                Real zz = ysu_max_t(zq[k + 1] - sfcfrac * hpbl, 0.0f);
                prnumfac = -3.0f * zz * zz / (hpbl * hpbl);
            } else {
                prfac = prfac2 = prnumfac = Real(0.0f);
                wsk = ysu_max_t(us / (1.0f + aphi5 * zol1 * zq[k + 1] / za[0]), 0.001f);
            }
            Real prnum0 = ysu_clip_t(phih / phim + prfac, prmin, prmax);
            Real km = wsk * karman * zq[k + 1] * zfac * zfac
                    + wsk2 * karman * (hpbl - zq[k + 1]) * (1.0f - zfac) * (1.0f - zfac);
            if (k == kpbl - 2 && cloudflg && we < 0.0f) km = Real(0.0f);
            Real prnum = 1.0f + (prnum0 - 1.0f) * expf(prnumfac);
            Real kqq = km / prnum;
            prnum0 = prnum0 / (1.0f + prfac2 * karman * sfcfrac);
            prnum = 1.0f + (prnum0 - 1.0f) * expf(prnumfac);
            Real kh = km / prnum;
            xkzm[k] = ysu_min_t(km + xkzminm, xkzmax);
            xkzh[k] = ysu_min_t(kh + xkzminh, xkzmax);
            xkzq[k] = ysu_min_t(kqq + xkzminh, xkzmax);
        }
    }

    for (int k = 0; k < nz - 1; ++k) {
        if (k + 1 >= kpbl) {
            size_t q0i = (size_t)k * st + col, q1i = (size_t)(k + 1) * st + col;
            Real ud = r_u.get(q1i, k + 1) - r_u.get(q0i, k);
            Real vd = r_v.get(q1i, k + 1) - r_v.get(q0i, k);
            Real ss = (ud * ud + vd * vd) / (dza[k + 1] * dza[k + 1]) + 1.0e-9f;
            Real ri = ((T)G / (0.5f * (thv[k + 1] + thv[k])))
                    * (thv[k + 1] - thv[k]) / (ss * dza[k + 1]);
            if (r_qc.get(q0i, k) + r_qi.get(q0i, k) > 1.0e-5f
                && r_qc.get(q1i, k + 1) + r_qi.get(q1i, k + 1) > 1.0e-5f) {
                Real qmean = 0.5f * (r_qv.get(q0i, k) + r_qv.get(q1i, k + 1));
                Real tmean = 0.5f * (r_theta.get(q0i, k) * r_exner.get(q0i, k)
                                   + r_theta.get(q1i, k + 1) * r_exner.get(q1i, k + 1));
                Real alph = (T)XLV * qmean / (T)RD / tmean;
                Real chi = (T)XLV * (T)XLV * qmean / (T)CP / (T)RV / (tmean * tmean);
                ri = (1.0f + alph) * (ri - (T)G * (T)G / ss / tmean / (T)CP
                                      * ((chi - alph) / (1.0f + chi)));
            }
            Real zk = karman * zq[k + 1];
            Real rlamdz = ysu_min_t(ysu_max_t(0.1f * dza[k + 1], rlam), 300.0f);
            rlamdz = ysu_min_t(dza[k + 1], rlamdz);
            if (free_atmosphere_length == 1) rlamdz = ysu_min_t(dza[k + 1], rlam);
            Real rl = zk * rlamdz / (rlamdz + zk);
            Real dk = rl * rl * sqrtf(ss), km, kh;
            if (ri < 0.0f) {
                ri = ysu_max_t(ri, rimin);
                Real sri = sqrtf(-ri);
                km = dk * (1.0f + 8.0f * (-ri) / (1.0f + 1.746f * sri));
                kh = dk * (1.0f + 8.0f * (-ri) / (1.0f + 1.286f * sri));
            } else {
                kh = dk / ((1.0f + 5.0f * ri) * (1.0f + 5.0f * ri));
                km = kh * ysu_min_t(1.0f + 2.1f * ri, prmax);
            }
            xkzm[k] = ysu_min_t(km + xkzminm, xkzmax);
            xkzh[k] = ysu_min_t(kh + xkzminh, xkzmax);
            xkzml[k] = xkzm[k];
            xkzhl[k] = xkzh[k];
        }
    }
    for (int k = kpbl - 1; k < nz - 1; ++k) xkzq[k] = xkzh[k];

    // Heat matrix
    for (int k = 0; k < nz; ++k) lower[k] = diag[k] = upper[k] = rhs[k] = Real(0.0f);
    diag[0] = Real(1.0f);
    rhs[0] = theta0 - 300.0f + hf / ((T)CP / (T)G) / delp[0] * dt2;
    for (int k = 0; k < nz - 1; ++k) {
        size_t qk = (size_t)k * st + col, qk1 = (size_t)(k + 1) * st + col;
        Real dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
        Real dsig = r_p.get(qk, k) - r_p.get(qk1, k + 1);
        Real rdz = 1.0f / dza[k + 1];
        Real tem1 = dsig * xkzh[k] * rdz;
        if (pblflg && k + 1 < kpbl) {
            Real flux = tem1 * (-hgamt / hpbl - hfxpbl * zfacent[k] / xkzh[k]);
            rhs[k] = rhs[k] + dtodsd * flux;
            rhs[k + 1] = r_theta.get(qk1, k + 1) - 300.0f - dtodsu * flux;
        } else if (pblflg && k + 1 >= kpbl && entfac[k] < 4.6f) {
            Real knew = -we * dza[kpbl - 1] * expf(-entfac[k]);
            xkzh[k] = ysu_clip_t(sqrtf(ysu_max_t(knew * xkzhl[k], 0.0f)), xkzminh, xkzmax);
            rhs[k + 1] = r_theta.get(qk1, k + 1) - 300.0f;
        } else rhs[k + 1] = r_theta.get(qk1, k + 1) - 300.0f;
        Real dsdz2 = dsig * xkzh[k] * rdz * rdz;
        upper[k] = -dtodsd * dsdz2;
        lower[k + 1] = -dtodsu * dsdz2;
        diag[k] = diag[k] - upper[k];
        diag[k + 1] = 1.0f - lower[k + 1];
    }
    ysu_thomas_t<Real>(lower, diag, upper, rhs, gamma, nz);
    for (int k = 0; k < nz; ++k) {
        size_t q = (size_t)k * st + col;
        w_dtheta.put(q, (rhs[k] - r_theta.get(q, k) + 300.0f) * rdt);
    }

    // Vapor matrix (Kq) + qc + qi
    for (int k = 0; k < nz; ++k) lower[k] = diag[k] = upper[k] = rhs[k] = Real(0.0f);
    diag[0] = Real(1.0f);
    rhs[0] = qv0 + qf * (T)G / delp[0] * dt2;
    for (int k = 0; k < nz - 1; ++k) {
        size_t qk = (size_t)k * st + col, qk1 = (size_t)(k + 1) * st + col;
        Real dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
        Real dsig = r_p.get(qk, k) - r_p.get(qk1, k + 1);
        Real rdz = 1.0f / dza[k + 1];
        Real tem1 = dsig * xkzq[k] * rdz;
        if (pblflg && k + 1 < kpbl) {
            Real flux = tem1 * (-qfxpbl * zfacent[k] / xkzq[k]);
            rhs[k] = rhs[k] + dtodsd * flux;
            rhs[k + 1] = r_qv.get(qk1, k + 1) - dtodsu * flux;
        } else if (pblflg && k + 1 >= kpbl && entfac[k] < 4.6f) {
            Real knew = -we * dza[kpbl - 1] * expf(-entfac[k]);
            xkzq[k] = ysu_clip_t(sqrtf(ysu_max_t(knew * xkzhl[k], 0.0f)), xkzminh, xkzmax);
            rhs[k + 1] = r_qv.get(qk1, k + 1);
        } else rhs[k + 1] = r_qv.get(qk1, k + 1);
        Real dsdz2 = dsig * xkzq[k] * rdz * rdz;
        upper[k] = -dtodsd * dsdz2;
        lower[k + 1] = -dtodsu * dsdz2;
        diag[k] = diag[k] - upper[k];
        diag[k + 1] = 1.0f - lower[k + 1];
    }
    ysu_thomas_t<Real>(lower, diag, upper, rhs, gamma, nz);
    for (int k = 0; k < nz; ++k) {
        size_t q = (size_t)k * st + col;
        w_dqv.put(q, (rhs[k] - r_qv.get(q, k)) * rdt);
    }
    for (int k = 0; k < nz; ++k) rhs[k] = r_qc.get((size_t)k * st + col, k);
    ysu_thomas_t<Real>(lower, diag, upper, rhs, gamma, nz);
    for (int k = 0; k < nz; ++k) {
        size_t q = (size_t)k * st + col;
        w_dqc.put(q, (rhs[k] - r_qc.get(q, k)) * rdt);
    }
    for (int k = 0; k < nz; ++k) rhs[k] = r_qi.get((size_t)k * st + col, k);
    ysu_thomas_t<Real>(lower, diag, upper, rhs, gamma, nz);
    for (int k = 0; k < nz; ++k) {
        size_t q = (size_t)k * st + col;
        w_dqi.put(q, (rhs[k] - r_qi.get(q, k)) * rdt);
    }

    // Momentum matrix
    for (int k = 0; k < nz; ++k) lower[k] = diag[k] = upper[k] = rhs[k] = Real(0.0f);
    Real fric = us * us / wspd1 * rho * (T)G / delp[0] * dt2
              * (wspd1 / ysu_max_t(wspd_v, 1.0e-9f))
              * (wspd1 / ysu_max_t(wspd_v, 1.0e-9f));
    diag[0] = 1.0f + fric;
    rhs[0] = u0;
    for (int k = 0; k < nz - 1; ++k) {
        size_t qk = (size_t)k * st + col, qk1 = (size_t)(k + 1) * st + col;
        Real dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
        Real dsig = r_p.get(qk, k) - r_p.get(qk1, k + 1);
        Real rdz = 1.0f / dza[k + 1];
        Real tem1 = dsig * xkzm[k] * rdz;
        if (pblflg && k + 1 < kpbl) {
            Real flux = tem1 * (-hgamu / hpbl - ufxpbl * zfacent[k] / xkzm[k]);
            rhs[k] = rhs[k] + dtodsd * flux;
            rhs[k + 1] = r_u.get(qk1, k + 1) - dtodsu * flux;
        } else if (pblflg && k + 1 >= kpbl && entfac[k] < 4.6f) {
            xkzm[k] = ysu_clip_t(sqrtf(ysu_max_t(xkzh[k] * xkzml[k], 0.0f)), xkzminm, xkzmax);
            rhs[k + 1] = r_u.get(qk1, k + 1);
        } else rhs[k + 1] = r_u.get(qk1, k + 1);
        Real dsdz2 = dsig * xkzm[k] * rdz * rdz;
        upper[k] = -dtodsd * dsdz2;
        lower[k + 1] = -dtodsu * dsdz2;
        diag[k] = diag[k] - upper[k];
        diag[k + 1] = 1.0f - lower[k + 1];
    }
    ysu_thomas_t<Real>(lower, diag, upper, rhs, gamma, nz);
    for (int k = 0; k < nz; ++k) {
        size_t q = (size_t)k * st + col;
        w_du.put(q, (rhs[k] - r_u.get(q, k)) * rdt);
    }
    for (int k = 0; k < nz; ++k) rhs[k] = r_v.get((size_t)k * st + col, k);
    for (int k = 0; k < nz - 1; ++k) {
        if (pblflg && k + 1 < kpbl) {
            size_t qk = (size_t)k * st + col, qk1 = (size_t)(k + 1) * st + col;
            Real dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
            Real dsig = r_p.get(qk, k) - r_p.get(qk1, k + 1);
            Real rdz = 1.0f / dza[k + 1];
            Real tem1 = dsig * xkzm[k] * rdz;
            Real flux = tem1 * (-hgamv / hpbl - vfxpbl * zfacent[k] / xkzm[k]);
            rhs[k] = rhs[k] + dtodsd * flux;
            rhs[k + 1] = r_v.get(qk1, k + 1) - dtodsu * flux;
        }
    }
    ysu_thomas_t<Real>(lower, diag, upper, rhs, gamma, nz);
    for (int k = 0; k < nz; ++k) {
        size_t q = (size_t)k * st + col;
        w_dv.put(q, (rhs[k] - r_v.get(q, k)) * rdt);
    }

    w_exch_h.put((size_t)col, Real(0.0f));
    w_exch_m.put((size_t)col, Real(0.0f));
    for (int k = 1; k < nz; ++k) {
        size_t q = (size_t)k * st + col;
        w_exch_h.put(q, xkzh[k - 1]);
        w_exch_m.put(q, xkzm[k - 1]);
    }
    w_hpbl.put((size_t)col, hpbl);
    w_wstar.put((size_t)col, wstar);
    w_delta.put((size_t)col, delta);
    w_radsum.put((size_t)col, topdown_radsum);
    w_wstar3_2.put((size_t)col, wstar3_2);
    if (kpbl_out) kpbl_out[col] = kpbl;
    if (cloudflg_out) cloudflg_out[col] = cloudflg ? 1 : 0;
}

// in_ptrs layout (23):
//   0..9:  u, v, theta, qv, qc, qi, p, exner, dz, rthraten (3D nz)
//   10:    p_interface (3D nz+1)
//   11..21: psfc, znt, ust, hfx, qfx, wspd, br, psim, psih, u10, v10 (2D)
//   22:    xland (2D passive)
// out_ptrs layout (13 float):
//   0..7:  du, dv, dtheta, dqv, dqc, dqi, exch_h, exch_m (3D)
//   8..12: hpbl, wstar, delta, topdown_radsum, wstar3_2 (2D)

template <typename T>
__device__ void ysu_fwd_impl(
    const T* const* in_ptrs, T* const* out_ptrs,
    int* kpbl_out, int* cloudflg_out,
    float dt_f, int ysu_topdown_pblmix, int free_atmosphere_length,
    int nz, int st, int col0, int count, void* ws_raw, int wskp)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int col = col0 + local;
    if (col >= st || nz > YSU_KMAX) return;
    T* wsb = ((T*)ws_raw) + (size_t)blockIdx.x * (size_t)YSUWS_SLOTS * (size_t)wskp * (size_t)YSUWS_LANES + (size_t)threadIdx.x;
    auto mk_r = [&](int i) { return ad::ColReader<T>{in_ptrs[i]}; };
    auto mk_w = [&](int i) { return ad::OutWriter<T>{out_ptrs[i]}; };
    bool is_water = in_ptrs[22][col] >= (T)1.5f;
    ysu_core<T>(
        mk_r(0), mk_r(1), mk_r(2), mk_r(3), mk_r(4), mk_r(5), mk_r(6), mk_r(10), mk_r(7), mk_r(8), mk_r(9),
        in_ptrs[11][col], in_ptrs[12][col], in_ptrs[13][col], in_ptrs[14][col], in_ptrs[15][col],
        in_ptrs[16][col], in_ptrs[17][col], in_ptrs[18][col], in_ptrs[19][col],
        is_water, in_ptrs[20][col], in_ptrs[21][col],
        mk_w(0), mk_w(1), mk_w(2), mk_w(3), mk_w(4), mk_w(5), mk_w(6), mk_w(7),
        mk_w(8), mk_w(9), mk_w(10), mk_w(11), mk_w(12),
        kpbl_out, cloudflg_out, dt_f, ysu_topdown_pblmix, free_atmosphere_length,
        nz, st, col, wsb, wskp);
}

template <typename T>
__device__ void ysu_tlm_impl(
    const T* const* in_ptrs, const T* const* din_ptrs, T* const* dout_ptrs,
    float dt_f, int ysu_topdown_pblmix, int free_atmosphere_length,
    int nz, int st, int col0, int count, void* ws_raw, int wskp)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int col = col0 + local;
    if (col >= st || nz > YSU_KMAX) return;
    using Real = ad::Dual<T>;
    Real* wsb = ((Real*)ws_raw) + (size_t)blockIdx.x * (size_t)YSUWS_SLOTS * (size_t)wskp * (size_t)YSUWS_LANES + (size_t)threadIdx.x;
    auto mk_r = [&](int i) { return ad::ColReader<Real>{in_ptrs[i], din_ptrs[i]}; };
    auto mk_w = [&](int i) { return ad::OutWriter<Real>{dout_ptrs[i]}; };
    auto rd2 = [&](int i) { return Real(in_ptrs[i][col], din_ptrs[i] ? din_ptrs[i][col] : (T)0); };
    bool is_water = in_ptrs[22][col] >= (T)1.5f;
    ysu_core<Real>(
        mk_r(0), mk_r(1), mk_r(2), mk_r(3), mk_r(4), mk_r(5), mk_r(6), mk_r(10), mk_r(7), mk_r(8), mk_r(9),
        rd2(11), rd2(12), rd2(13), rd2(14), rd2(15), rd2(16), rd2(17), rd2(18), rd2(19),
        is_water, rd2(20), rd2(21),
        mk_w(0), mk_w(1), mk_w(2), mk_w(3), mk_w(4), mk_w(5), mk_w(6), mk_w(7),
        mk_w(8), mk_w(9), mk_w(10), mk_w(11), mk_w(12),
        nullptr, nullptr, dt_f, ysu_topdown_pblmix, free_atmosphere_length,
        nz, st, col, wsb, wskp);
}

template <typename T>
__device__ void ysu_adj_impl(
    const T* const* in_ptrs, const T* const* ob_ptrs, T* const* ib_ptrs,
    float dt_f, int ysu_topdown_pblmix, int free_atmosphere_length,
    int nz, int st, int col0, int count, void* ws_raw, int wskp,
    void* base_nodes, T* base_adj, int max_nodes, int* ovf, int* max_used)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int col = col0 + local;
    if (col >= st || nz > YSU_KMAX) return;
    using Real = ad::RevVar<T>;
    ad::RevTape<T> tape;
    tape.init((ad::TapeNode<T>*)base_nodes, base_adj, max_nodes, (long long)local, ovf);

    int base3d[10];
    for (int i = 0; i < 10; ++i) base3d[i] = ad::alloc_leaves(tape, nz);
    int base_pi = ad::alloc_leaves(tape, nz + 1);
    int base_2d = ad::alloc_leaves(tape, 11);

    Real* wsb = ((Real*)ws_raw) + (size_t)blockIdx.x * (size_t)YSUWS_SLOTS * (size_t)wskp * (size_t)YSUWS_LANES + (size_t)threadIdx.x;
    auto mk_r3 = [&](int i) { return ad::ColReader<Real>{in_ptrs[i], base3d[i], &tape}; };
    ad::ColReader<Real> r_pi{in_ptrs[10], base_pi, &tape};
    auto rd2 = [&](int i) { return Real(in_ptrs[11 + i][col], base_2d >= 0 ? (base_2d + i) : -1, &tape); };
    auto mk_w = [&](int i) { return ad::OutWriter<Real>{ob_ptrs[i], &tape}; };
    bool is_water = in_ptrs[22][col] >= (T)1.5f;

    ysu_core<Real>(
        mk_r3(0), mk_r3(1), mk_r3(2), mk_r3(3), mk_r3(4), mk_r3(5), mk_r3(6), r_pi, mk_r3(7), mk_r3(8), mk_r3(9),
        rd2(0), rd2(1), rd2(2), rd2(3), rd2(4), rd2(5), rd2(6), rd2(7), rd2(8),
        is_water, rd2(9), rd2(10),
        mk_w(0), mk_w(1), mk_w(2), mk_w(3), mk_w(4), mk_w(5), mk_w(6), mk_w(7),
        mk_w(8), mk_w(9), mk_w(10), mk_w(11), mk_w(12),
        nullptr, nullptr, dt_f, ysu_topdown_pblmix, free_atmosphere_length,
        nz, st, col, wsb, wskp);

    if (max_used) atomicMax(max_used, tape.top);
    tape.reverse();

    for (int i = 0; i < 10; ++i) {
        if (ib_ptrs[i]) {
            for (int k = 0; k < nz; ++k)
                ib_ptrs[i][(size_t)k * st + col] = tape.grad_idx(base3d[i] + k);
        }
    }
    if (ib_ptrs[10]) {
        for (int k = 0; k < nz + 1; ++k)
            ib_ptrs[10][(size_t)k * st + col] = tape.grad_idx(base_pi + k);
    }
    for (int i = 0; i < 11; ++i) {
        if (ib_ptrs[11 + i])
            ib_ptrs[11 + i][col] = tape.grad_idx(base_2d + i);
    }
}

extern "C" {
__global__ void ysu_fwd_f64(
    const double* const* in_ptrs, double* const* out_ptrs, int* kpbl_out, int* cloudflg_out,
    float dt_f, int topdown, int free_len, int nz, int st, int col0, int count, void* ws_raw, int wskp) {
    ysu_fwd_impl<double>(in_ptrs, out_ptrs, kpbl_out, cloudflg_out, dt_f, topdown, free_len, nz, st, col0, count, ws_raw, wskp);
}
__global__ void ysu_tlm_f32(
    const float* const* in_ptrs, const float* const* din_ptrs, float* const* dout_ptrs,
    float dt_f, int topdown, int free_len, int nz, int st, int col0, int count, void* ws_raw, int wskp) {
    ysu_tlm_impl<float>(in_ptrs, din_ptrs, dout_ptrs, dt_f, topdown, free_len, nz, st, col0, count, ws_raw, wskp);
}
__global__ void ysu_tlm_f64(
    const double* const* in_ptrs, const double* const* din_ptrs, double* const* dout_ptrs,
    float dt_f, int topdown, int free_len, int nz, int st, int col0, int count, void* ws_raw, int wskp) {
    ysu_tlm_impl<double>(in_ptrs, din_ptrs, dout_ptrs, dt_f, topdown, free_len, nz, st, col0, count, ws_raw, wskp);
}
__global__ void ysu_adj_f32(
    const float* const* in_ptrs, const float* const* ob_ptrs, float* const* ib_ptrs,
    float dt_f, int topdown, int free_len, int nz, int st, int col0, int count, void* ws_raw, int wskp,
    void* base_nodes, float* base_adj, int max_nodes, int* ovf, int* max_used) {
    ysu_adj_impl<float>(in_ptrs, ob_ptrs, ib_ptrs, dt_f, topdown, free_len, nz, st, col0, count, ws_raw, wskp,
        base_nodes, base_adj, max_nodes, ovf, max_used);
}
__global__ void ysu_adj_f64(
    const double* const* in_ptrs, const double* const* ob_ptrs, double* const* ib_ptrs,
    float dt_f, int topdown, int free_len, int nz, int st, int col0, int count, void* ws_raw, int wskp,
    void* base_nodes, double* base_adj, int max_nodes, int* ovf, int* max_used) {
    ysu_adj_impl<double>(in_ptrs, ob_ptrs, ib_ptrs, dt_f, topdown, free_len, nz, st, col0, count, ws_raw, wskp,
        base_nodes, base_adj, max_nodes, ovf, max_used);
}
}
"""


@lru_cache(maxsize=1)
def _ysu_ad_module() -> cp.RawModule:
    src = _base_ad_header() + _YSU_AD_BODY
    mod = cp.RawModule(code=src, options=("-std=c++17",))
    mod.compile()
    return mod


def ysu_column_fwd(inputs: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    """Exact unmodified arwen_global 0.4.0 ysu_column forward pass (0 differing bits)."""
    nz, ny, nx = inputs["theta"].shape
    ncol = ny * nx
    out = {name: cp.empty((nz, ny, nx), dtype=cp.float32) for name in YSU_3D_OUTPUTS}
    for name in YSU_2D_FLOAT_OUTPUTS:
        out[name] = cp.empty((ny, nx), dtype=cp.float32)
    out["kpbl"] = cp.empty((ny, nx), dtype=cp.int32)
    out["cloudflg"] = cp.empty((ny, nx), dtype=cp.int32)

    ker = get_kernel("ysu", "ysu_column")
    tile = ysu_tile_columns(ker, ncol)
    wskp = nz + 1
    ws = cp.empty(ysu_workspace_floats(nz, tile), dtype=cp.float32)
    f32 = lambda k: cp.ascontiguousarray(inputs[k], dtype=cp.float32)
    args_in = (
        f32("u"), f32("v"), f32("theta"), f32("qv"), f32("qc"), f32("qi"),
        f32("p"), f32("p_interface"), f32("exner"), f32("dz"), f32("rthraten"),
        f32("psfc"), f32("znt"), f32("ust"), f32("hfx"), f32("qfx"),
        f32("wspd"), f32("br"), f32("psim"), f32("psih"), f32("xland"),
        f32("u10"), f32("v10"),
    )
    try:
        for lo in range(0, ncol, tile):
            cnt = min(tile, ncol - lo)
            blocks = (cnt + YSU_BLOCK - 1) // YSU_BLOCK
            ker(
                (blocks,), (YSU_BLOCK,),
                args_in + (
                    out["du"], out["dv"], out["dtheta"], out["dqv"], out["dqc"], out["dqi"],
                    out["hpbl"], out["kpbl"], out["exch_h"], out["exch_m"],
                    out["wstar"], out["delta"], np.float32(scalars["dt"]),
                    out["topdown_radsum"], out["wstar3_2"], out["cloudflg"],
                    np.int32(scalars["ysu_topdown_pblmix"]),
                    np.int32(scalars["free_atmosphere_length"]),
                    np.int32(nz), np.int32(ny), np.int32(nx),
                    ws, np.int32(wskp), np.int32(lo),
                ),
            )
    finally:
        del ws
    return out


def _ysu_ordered_inputs(inputs: dict[str, cp.ndarray], dtype) -> list[cp.ndarray]:
    order = list(YSU_3D_INPUTS) + [YSU_PI_INPUT] + list(YSU_2D_ACTIVE_INPUTS) + ["xland"]
    return [cp.ascontiguousarray(inputs[k], dtype=dtype) for k in order]


def ysu_column_fwd_fp64(inputs: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    in_arrs = _ysu_ordered_inputs(inputs, cp.float64)
    nz, ny, nx = in_arrs[2].shape
    st = ny * nx
    wskp = nz + 1
    out = {k: cp.empty((nz, ny, nx), dtype=cp.float64) for k in YSU_3D_OUTPUTS}
    for k in YSU_2D_FLOAT_OUTPUTS:
        out[k] = cp.empty((ny, nx), dtype=cp.float64)
    out["kpbl"] = cp.empty((ny, nx), dtype=cp.int32)
    out["cloudflg"] = cp.empty((ny, nx), dtype=cp.int32)
    in_tbl = _ptr_table(in_arrs)
    out_tbl = _ptr_table([out[k] for k in YSU_FLOAT_OUTPUTS])
    chunk = min(2048, st)
    blocks_max = (chunk + 31) // 32
    ws = cp.empty(blocks_max * 18 * wskp * 32 * 8, dtype=cp.uint8)
    ker = _ysu_ad_module().get_function("ysu_fwd_f64")
    for col0 in range(0, st, chunk):
        cnt = min(chunk, st - col0)
        blocks = (cnt + 31) // 32
        ker(
            (blocks,), (32,),
            (in_tbl, out_tbl, out["kpbl"], out["cloudflg"],
             np.float32(scalars["dt"]), np.int32(scalars["ysu_topdown_pblmix"]),
             np.int32(scalars["free_atmosphere_length"]),
             np.int32(nz), np.int32(st), np.int32(col0), np.int32(cnt),
             ws, np.int32(wskp)),
        )
    return out


# The YSU boundary layer's derivative is carried in float64 whatever the inputs' type, as the surface
# layer's is.  On the T127 real start (GDAS 2026-11-08, G2's captured inputs and its own draw, seed 302)
# its float32 tangent-linear's dot product is 10 % from the float64 one's (-5.681e7 against -6.278e7),
# and the float32 tangent-linear and adjoint disagree by 6.6e-5 on sm_89 (rounding floor 3.3e-5; inputs
# captured on sm_120) and by 1.4e-6 on sm_120 (its own capture of that start), while the float64 pair
# agrees to 5e-15 on both: float32 rounding in the derivative arithmetic, not a wrong transpose.  Inputs are cast up, the derivative is
# linearised about them in float64, and the outputs come back in the inputs' type.
def ysu_column_tlm(
    inputs: dict[str, cp.ndarray],
    d_inputs: dict[str, cp.ndarray],
    scalars: dict[str, Any],
) -> dict[str, cp.ndarray]:
    """Tangent-linear of ysu_column, computed in float64 (outputs in the inputs' type)."""
    dtype = inputs["theta"].dtype
    if dtype != cp.float64:
        out = _ysu_column_tlm(_as_f64(inputs), _as_f64(d_inputs), scalars)
        return {k: v.astype(dtype) for k, v in out.items()}
    return _ysu_column_tlm(inputs, d_inputs, scalars)


def _ysu_column_tlm(
    inputs: dict[str, cp.ndarray],
    d_inputs: dict[str, cp.ndarray],
    scalars: dict[str, Any],
) -> dict[str, cp.ndarray]:
    dtype = inputs["theta"].dtype
    tag, _, _ = _dtype_tag(dtype)
    real_bytes = 16 if tag == "f64" else 8
    in_arrs = _ysu_ordered_inputs(inputs, dtype)
    din_arrs = [
        cp.ascontiguousarray(d_inputs[k], dtype=dtype) if (k in d_inputs and d_inputs[k] is not None) else None
        for k in YSU_ALL_ACTIVE_INPUTS
    ]
    nz, ny, nx = in_arrs[2].shape
    st = ny * nx
    wskp = nz + 1
    douts = {k: cp.empty((nz, ny, nx), dtype=dtype) for k in YSU_3D_OUTPUTS}
    for k in YSU_2D_FLOAT_OUTPUTS:
        douts[k] = cp.empty((ny, nx), dtype=dtype)
    in_tbl = _ptr_table(in_arrs)
    din_tbl = _ptr_table(din_arrs)
    dout_tbl = _ptr_table([douts[k] for k in YSU_FLOAT_OUTPUTS])
    chunk = min(2048, st)
    blocks_max = (chunk + 31) // 32
    ws = cp.empty(blocks_max * 18 * wskp * 32 * real_bytes, dtype=cp.uint8)
    ker = _ysu_ad_module().get_function(f"ysu_tlm_{tag}")
    for col0 in range(0, st, chunk):
        cnt = min(chunk, st - col0)
        blocks = (cnt + 31) // 32
        ker(
            (blocks,), (32,),
            (in_tbl, din_tbl, dout_tbl,
             np.float32(scalars["dt"]), np.int32(scalars["ysu_topdown_pblmix"]),
             np.int32(scalars["free_atmosphere_length"]),
             np.int32(nz), np.int32(st), np.int32(col0), np.int32(cnt),
             ws, np.int32(wskp)),
        )
    return douts


def ysu_column_adj(
    inputs: dict[str, cp.ndarray],
    out_bars: dict[str, cp.ndarray],
    scalars: dict[str, Any],
    *,
    max_nodes: int = 24576,
    chunk_cols: int = 1024,
) -> dict[str, cp.ndarray]:
    """Adjoint of ysu_column, computed in float64 (gradients in the inputs' type)."""
    dtype = inputs["theta"].dtype
    if dtype != cp.float64:
        bars = _ysu_column_adj(_as_f64(inputs), _as_f64(out_bars), scalars,
                               max_nodes=max_nodes, chunk_cols=chunk_cols)
        return {k: v.astype(dtype) for k, v in bars.items()}
    return _ysu_column_adj(inputs, out_bars, scalars, max_nodes=max_nodes, chunk_cols=chunk_cols)


def _ysu_column_adj(
    inputs: dict[str, cp.ndarray],
    out_bars: dict[str, cp.ndarray],
    scalars: dict[str, Any],
    *,
    max_nodes: int = 24576,
    chunk_cols: int = 1024,
) -> dict[str, cp.ndarray]:
    dtype = inputs["theta"].dtype
    tag, node_bytes, _ = _dtype_tag(dtype)
    rev_bytes = 24 if tag == "f64" else 16
    in_arrs = _ysu_ordered_inputs(inputs, dtype)
    nz, ny, nx = in_arrs[2].shape
    st = ny * nx
    wskp = nz + 1
    ob_arrs = [
        cp.ascontiguousarray(out_bars[k], dtype=dtype) if (k in out_bars and out_bars[k] is not None) else None
        for k in YSU_FLOAT_OUTPUTS
    ]
    in_bars: dict[str, cp.ndarray] = {}
    for k in YSU_3D_INPUTS:
        in_bars[k] = cp.zeros((nz, ny, nx), dtype=dtype)
    in_bars[YSU_PI_INPUT] = cp.zeros((nz + 1, ny, nx), dtype=dtype)
    for k in YSU_2D_ACTIVE_INPUTS:
        in_bars[k] = cp.zeros((ny, nx), dtype=dtype)

    in_tbl = _ptr_table(in_arrs)
    ob_tbl = _ptr_table(ob_arrs)
    ib_tbl = _ptr_table([in_bars[k] for k in YSU_ALL_ACTIVE_INPUTS])

    chunk = min(chunk_cols, st)
    blocks_max = (chunk + 31) // 32
    ws = cp.empty(blocks_max * 18 * wskp * 32 * rev_bytes, dtype=cp.uint8)
    nodes_buf = cp.empty(chunk * max_nodes * node_bytes, dtype=cp.uint8)
    adj_buf = cp.empty(chunk * max_nodes, dtype=dtype)
    ovf = cp.zeros(1, dtype=cp.int32)
    max_used = cp.zeros(1, dtype=cp.int32)
    ker = _ysu_ad_module().get_function(f"ysu_adj_{tag}")
    for col0 in range(0, st, chunk):
        cnt = min(chunk, st - col0)
        blocks = (cnt + 31) // 32
        adj_buf.fill(0)
        ker(
            (blocks,), (32,),
            (in_tbl, ob_tbl, ib_tbl,
             np.float32(scalars["dt"]), np.int32(scalars["ysu_topdown_pblmix"]),
             np.int32(scalars["free_atmosphere_length"]),
             np.int32(nz), np.int32(st), np.int32(col0), np.int32(cnt),
             ws, np.int32(wskp), nodes_buf, adj_buf, np.int32(max_nodes), ovf, max_used),
        )
    ovf_val = int(ovf.get()[0])
    LAST_TAPE_STATS["ysu_column"] = {"peak_nodes": int(max_used.get()[0]), "max_nodes": max_nodes, "ovf": ovf_val}
    assert ovf_val == 0, f"ysu_column_adj tape overflow! ovf={ovf_val}, max_nodes={max_nodes}"
    return in_bars


# =============================================================================
# 3. GWDO_COLUMN (terrain_drag.cu)
# =============================================================================
GWDO_3D_INPUTS = ("u", "v", "t", "qv", "p", "pi", "z", "du", "dv")
GWDO_PI_INPUT = "p_interface"
GWDO_2D_INPUTS = ("var", "oc1", "sina", "cosa")
GWDO_4D_INPUTS = ("oa4", "ol4")
GWDO_ALL_INPUTS = (
    "u", "v", "t", "qv", "p", "p_interface", "pi", "z",
    "var", "oc1", "oa4", "ol4", "sina", "cosa", "du", "dv",
)
GWDO_OUTPUTS = ("du", "dv")

_GWDO_AD_BODY = r"""
#define TD_KMAX 128

__constant__ unsigned int TD_ATANF_TAB_AD[19] = {
    0x3EED6338u, 0x3F490FDAu, 0x3F7B985Eu, 0x3FC90FDAu,
    0x31AC3769u, 0x33222168u, 0x33140FB4u, 0x33A22168u,
    0x3EAAAAABu, 0xBE4CCCCDu, 0x3E124925u, 0xBDE38E38u,
    0x3DBA2E6Eu, 0xBD9D8795u, 0x3D886B35u, 0xBD6EF16Bu,
    0x3D4BDA59u, 0xBD15A221u, 0x3C8569D7u,
};

__device__ float td_atanf_raw(float x) {
    unsigned int hx = __float_as_uint(x);
    unsigned int ix = hx & 0x7FFFFFFFu;
    int signed_hx = (int)hx;
    int id;
#define TD_ATAN_HI(i) __uint_as_float(TD_ATANF_TAB_AD[(i)])
#define TD_ATAN_LO(i) __uint_as_float(TD_ATANF_TAB_AD[4 + (i)])
#define TD_ATAN_T(i)  __uint_as_float(TD_ATANF_TAB_AD[8 + (i)])
    if (ix >= 0x4C000000u) {
        if (ix > 0x7F800000u) return x + x;
        if (signed_hx > 0) return TD_ATAN_HI(3) + TD_ATAN_LO(3);
        return -TD_ATAN_HI(3) - TD_ATAN_LO(3);
    }
    if (ix < 0x3EE00000u) {
        if (ix < 0x31000000u) return x;
        id = -1;
    } else {
        x = __uint_as_float(ix);
        if (ix < 0x3F980000u) {
            if (ix < 0x3F300000u) { id = 0; x = (2.0f * x - 1.0f) / (2.0f + x); }
            else { id = 1; x = (x - 1.0f) / (x + 1.0f); }
        } else if (ix < 0x401C0000u) { id = 2; x = (x - 1.5f) / (1.0f + 1.5f * x); }
        else { id = 3; x = -1.0f / x; }
    }
    float z = x * x;
    float w = z * z;
    float s1 = w * TD_ATAN_T(10);
    s1 = w * (TD_ATAN_T(8) + s1);
    s1 = w * (TD_ATAN_T(6) + s1);
    s1 = w * (TD_ATAN_T(4) + s1);
    s1 = w * (TD_ATAN_T(2) + s1);
    s1 = z * (TD_ATAN_T(0) + s1);
    float s2 = w * TD_ATAN_T(9);
    s2 = w * (TD_ATAN_T(7) + s2);
    s2 = w * (TD_ATAN_T(5) + s2);
    s2 = w * (TD_ATAN_T(3) + s2);
    s2 = w * (TD_ATAN_T(1) + s2);
    float s = s1 + s2;
    if (id < 0) return x - x * s;
    float r = TD_ATAN_HI(id) - ((x * s - TD_ATAN_LO(id)) - x);
    return (signed_hx < 0) ? -r : r;
#undef TD_ATAN_HI
#undef TD_ATAN_LO
#undef TD_ATAN_T
}

__device__ float td_atan2f_raw(float y, float x) {
    const float tiny = 1.0e-30f;
    const float pi_o_4 = __uint_as_float(0x3F490FDBu);
    const float pi_o_2 = __uint_as_float(0x3FC90FDBu);
    const float pi = __uint_as_float(0x40490FDBu);
    const float pi_lo = __uint_as_float(0xB3BBBD2Eu);
    int hx = __float_as_int(x), hy = __float_as_int(y);
    int ix = hx & 0x7FFFFFFF, iy = hy & 0x7FFFFFFF;
    if (ix > 0x7F800000 || iy > 0x7F800000) return x + y;
    if (hx == 0x3F800000) return td_atanf_raw(y);
    int m = ((hy >> 31) & 1) | ((hx >> 30) & 2);
    if (iy == 0) {
        if (m <= 1) return y;
        return (m == 2) ? pi + tiny : -pi - tiny;
    }
    if (ix == 0) return (hy < 0) ? -pi_o_2 - tiny : pi_o_2 + tiny;
    if (ix == 0x7F800000) {
        if (iy == 0x7F800000) {
            switch (m) {
            case 0: return pi_o_4 + tiny;
            case 1: return -pi_o_4 - tiny;
            case 2: return 3.0f * pi_o_4 + tiny;
            default: return -3.0f * pi_o_4 - tiny;
            }
        }
        switch (m) {
        case 0: return 0.0f;
        case 1: return -0.0f;
        case 2: return pi + tiny;
        default: return -pi - tiny;
        }
    }
    if (iy == 0x7F800000) return (hy < 0) ? -pi_o_2 - tiny : pi_o_2 + tiny;
    int k = (iy - ix) >> 23;
    float z;
    if (k > 60) z = pi_o_2 + 0.5f * pi_lo;
    else if (hx < 0 && k < -60) z = 0.0f;
    else z = td_atanf_raw(ad::ad_fabs(y / x));
    switch (m) {
    case 0: return z;
    case 1: return -z;
    case 2: return pi - (z - pi_lo);
    default: return (z - pi_lo) - pi;
    }
}

__device__ __forceinline__ int td_nint_raw(float x) { return (int)ad::ad_round(x); }

template <typename Real>
__device__ void gwdo_core(
    const ad::ColReader<Real>& r_u, const ad::ColReader<Real>& r_v,
    const ad::ColReader<Real>& r_t, const ad::ColReader<Real>& r_qv,
    const ad::ColReader<Real>& r_p, const ad::ColReader<Real>& r_pi_if,
    const ad::ColReader<Real>& r_ex, const ad::ColReader<Real>& r_z,
    Real varc, Real oc1_v,
    const ad::ColReader<Real>& r_oa4, const ad::ColReader<Real>& r_ol4,
    Real sa, Real ca,
    const ad::ColReader<Real>& r_du_in, const ad::ColReader<Real>& r_dv_in,
    const ad::OutWriter<Real>& w_du, const ad::OutWriter<Real>& w_dv,
    float dxmeter_f, float deltim_f, float g_f, float cp_f, float rd_f, float fv_f, float pi_f,
    int nz, int st, int col, Real* taup)
{
    using T = typename ad::ScalarOf<Real>::type;
    const T ric = (T)0.25f, dw2min = (T)1.0f, rimin = (T)(-100.0f), bnv2min = (T)1.0e-5f;
    const T efmin = (T)0.0f, efmax = (T)10.0f, gmax = (T)1.0f;
    const T veleps = (T)1.0f, frc = (T)1.0f, ce = (T)0.8f, cg = (T)0.5f;
    const int kpblmin = 2;
    const T frmax = (T)10.0f, olmin = (T)1.0e-5f, odmin = (T)0.1f, odmax = (T)10.0f;
    const T dxmeter = (T)dxmeter_f, deltim = (T)deltim_f, g_ = (T)g_f;
    const T cp_ = (T)cp_f, rd_ = (T)rd_f, fv_ = (T)fv_f, pi_ = (T)pi_f;
    const int kte = nz;
    const int mdir = 8;
    const int nwdir[8] = {6, 7, 5, 8, 2, 3, 1, 4};

    auto Q = [&](int k) -> size_t { return (size_t)(k - 1) * st + col; };
    auto U1 = [&](int k) -> Real { return r_u.get(Q(k), k - 1) * ca - r_v.get(Q(k), k - 1) * sa; };
    auto V1 = [&](int k) -> Real { return r_u.get(Q(k), k - 1) * sa + r_v.get(Q(k), k - 1) * ca; };
    auto VTJ = [&](int k) -> Real { return r_t.get(Q(k), k - 1) * (1.0f + fv_ * r_qv.get(Q(k), k - 1)); };
    auto VTK = [&](int k) -> Real { return VTJ(k) / r_ex.get(Q(k), k - 1); };
    auto RHO = [&](int k) -> Real { return ((T)1.0f / rd_) * r_p.get(Q(k), k - 1) / VTJ(k); };
    auto PRSI = [&](int k) -> Real { return r_pi_if.get((size_t)(k - 1) * st + col, k - 1); };
    auto PRSL = [&](int k) -> Real { return r_p.get(Q(k), k - 1); };
    auto DEL = [&](int k) -> Real { return PRSI(k) - PRSI(k + 1); };
    auto ZL = [&](int k) -> Real { return r_z.get(Q(k), k - 1); };

    const float fdir = (float)mdir / (2.0f * pi_f);
    T delx = dxmeter, dely = dxmeter;
    T dxy4[4], dxy4p[4];
    dxy4[0] = delx;
    dxy4[1] = dely;
    dxy4[2] = ad::ad_sqrt(delx * delx + dely * dely);
    dxy4[3] = dxy4[2];
    dxy4p[0] = dxy4[1];
    dxy4p[1] = dxy4[0];
    dxy4p[2] = dxy4[3];
    dxy4p[3] = dxy4[2];
    T cleff = dxmeter;

    Real zlowtop = 2.0f * varc;
    int klowtop = 0;
    if (zlowtop > 0.0f) {
        for (int k = 2; k <= kte; ++k) {
            if (ZL(k) - ZL(1) >= zlowtop) { klowtop = k + 1; break; }
        }
    }
    const int kpblmax = kte;
    int kbl = klowtop;
    kbl = max(min(kbl, kpblmax), kpblmin);
    Real delks = 1.0f / (PRSI(1) - PRSI(kbl));
    Real delks1 = 1.0f / (PRSL(1) - PRSL(kbl));
    Real ubar(0.0f), vbar(0.0f), rhobar(0.0f);
    for (int k = 1; k <= kpblmax; ++k) {
        if (k < kbl) {
            Real rcsks = DEL(k) * delks;
            Real rdelks = DEL(k) * delks;
            ubar = ubar + rcsks * U1(k);
            vbar = vbar + rcsks * V1(k);
            rhobar = rhobar + rdelks * RHO(k);
        }
    }

    Real oa, ol, olp, od;
    T dxy, dxyp;
    {
        Real oa4c[4], ol4c[4];
        for (int m = 0; m < 4; ++m) {
            oa4c[m] = r_oa4.get((size_t)m * st + col, m);
            ol4c[m] = r_ol4.get((size_t)m * st + col, m);
        }
        float wdir = td_atan2f_raw((float)ad::val_of(ubar), (float)ad::val_of(vbar)) + pi_f;
        int idir = td_nint_raw(fdir * wdir) % mdir + 1;
        int nwd = nwdir[idir - 1];
        int m = (nwd - 1) % 4;
        oa = (T)(1 - 2 * ((nwd - 1) / 4)) * oa4c[m];
        ol = ol4c[m];
        Real ol4p[4] = {ol4c[1], ol4c[0], ol4c[3], ol4c[2]};
        olp = ol4p[m];
        od = olp / fmaxf(ol, olmin);
        od = fminf(od, odmax);
        od = fmaxf(od, odmin);
        dxy = dxy4[m];
        dxyp = dxy4p[m];
    }

    // The layer's virtual-temperature and virtual-potential-temperature differences, formed without
    // rounding the ~280 K totals first: VTJ(k+1) - VTJ(k) = (t2 - t1) + fv (t2 q2 - t1 q1), and
    // VTK(k+1) - VTK(k) = dVTJ / ex2 + VTJ(k) (ex1 - ex2) / (ex1 ex2).  The same values as the
    // forward's differences in exact arithmetic.  Where a level saturates the drag's derivative is
    // ill-conditioned in these differences (T127 GDAS 2026-11-08, one column: 60-digit condition
    // number 1.7e5 with respect to the two temperatures, through the Richardson number's
    // g/cp + dVTJ/dz): differencing the rounded totals cost 4.9e-12 (float64) of that column's
    // derivative and put G2's two float64 sides 8.7e-12 apart against a rounding floor of 6.2e-15;
    // formed this way the column's float64 derivative is within 4e-14 of the 60-digit one.
    auto DVTJ = [&](int k) -> Real {   // VTJ(k+1) - VTJ(k)
        Real t1 = r_t.get(Q(k), k - 1), t2 = r_t.get(Q(k + 1), k);
        return (t2 - t1) + fv_ * (t2 * r_qv.get(Q(k + 1), k) - t1 * r_qv.get(Q(k), k - 1));
    };
    auto usqj_at = [&](int k) -> Real {
        Real ti = 2.0f / (r_t.get(Q(k), k - 1) + r_t.get(Q(k + 1), k));
        Real rdz = 1.0f / (ZL(k + 1) - ZL(k));
        Real tem1 = U1(k) - U1(k + 1);
        Real tem2 = V1(k) - V1(k + 1);
        Real dw2 = tem1 * tem1 + tem2 * tem2;
        Real shr2 = fmaxf(dw2, dw2min) * rdz * rdz;
        Real bvf2 = g_ * (g_ / cp_ + rdz * DVTJ(k)) * ti;
        return fmaxf(bvf2 / shr2, rimin);
    };
    auto bnv2_at = [&](int k) -> Real {
        if (k >= kte) return Real(0.0f);
        Real rdz = 1.0f / (ZL(k + 1) - ZL(k));
        Real e1 = r_ex.get(Q(k), k - 1), e2 = r_ex.get(Q(k + 1), k);
        Real dvtk = DVTJ(k) / e2 + VTJ(k) * (e1 - e2) / (e1 * e2);
        return 2.0f * g_ * rdz * dvtk / (VTK(k + 1) + VTK(k));
    };

    Real ulow = fmaxf(sqrtf(ubar * ubar + vbar * vbar), 1.0f);
    Real rulow = 1.0f / ulow;
    auto velco_at = [&](int k) -> Real {
        Real vc = 0.5f * ((U1(k) + U1(k + 1)) * ubar + (V1(k) + V1(k + 1)) * vbar);
        vc = vc * rulow;
        if (vc < veleps && vc > 0.0f) vc = Real(veleps);
        return vc;
    };

    bool ldrag = velco_at(1) <= 0.0f;
    for (int k = kpblmin; k <= kpblmax; ++k)
        if (k < kbl) ldrag = ldrag || (velco_at(k) <= 0.0f);
    Real wtkbj = (PRSL(1) - PRSL(2)) * delks1;
    Real bnv2_1 = wtkbj * bnv2_at(1);
    for (int k = kpblmin; k <= kpblmax; ++k) {
        if (k < kbl) {
            Real rdelks = (PRSL(k) - PRSL(k + 1)) * delks1;
            bnv2_1 = bnv2_1 + bnv2_at(k) * rdelks;
        }
    }
    ldrag = ldrag || (bnv2_1 <= 0.0f);
    ldrag = ldrag || (ulow == 1.0f);
    ldrag = ldrag || (varc <= 0.0f);

    Real bnv(0.0f), fr(0.0f), xn(0.0f), yn(0.0f);
    if (!ldrag) {
        bnv = sqrtf(bnv2_1);
        fr = bnv * rulow * varc * od;
        fr = fminf(fr, frmax);
        xn = ubar * rulow;
        yn = vbar * rulow;
    }
    Real taub(0.0f), coefm(0.0f);
    if (!ldrag) {
        Real efact = gfk_pow(oa + 2.0f, ce * fr / frc);
        efact = fminf(fmaxf(efact, efmin), efmax);
        coefm = gfk_pow(1.0f + ol, oa + 1.0f);
        Real xlinv = coefm / cleff;
        Real tem = fr * fr * oc1_v;
        Real gfobnv = gmax * tem / ((tem + cg) * bnv);
        taub = xlinv * rhobar * ulow * ulow * ulow * gfobnv * efact;
    } else {
        taub = Real(0.0f);
        xn = Real(0.0f);
        yn = Real(0.0f);
    }

    for (int k = 1; k <= kte + 1; ++k) taup[k - 1] = Real(0.0f);
    for (int k = 1; k <= kpblmax; ++k)
        if (k <= kbl) taup[k - 1] = taub;
    bool icrilv = false;
    Real brvf(0.0f);
    for (int k = kpblmin; k <= kte - 1; ++k) {
        int kp1 = k + 1;
        if (k >= kbl) {
            Real usqj = usqj_at(k);
            icrilv = icrilv || (usqj < ric) || (velco_at(k) <= 0.0f);
            brvf = fmaxf(bnv2_at(k), bnv2min);
            brvf = sqrtf(brvf);
        }
        if (k >= kbl && !ldrag) {
            if (!icrilv && taup[k - 1] > 0.0f) {
                Real velco = velco_at(k);
                Real usqj = usqj_at(k);
                Real temv = 1.0f / velco;
                Real tem1 = coefm / dxy * (RHO(kp1) + RHO(k)) * brvf * velco * 0.5f;
                Real hd = sqrtf(taup[k - 1] / tem1);
                Real fro = brvf * hd * temv;
                Real tem2 = sqrtf(usqj);
                Real tem = 1.0f + tem2 * fro;
                Real rim = usqj * (1.0f - fro) / (tem * tem);
                if (rim <= ric) {
                    if ((oa <= 0.0f) || (kp1 >= kpblmin)) {
                        Real temc = 2.0f + 1.0f / tem2;
                        hd = velco * (2.0f * sqrtf(temc) - temc) / brvf;
                        taup[kp1 - 1] = tem1 * hd * hd;
                    }
                } else {
                    taup[kp1 - 1] = taup[k - 1];
                }
            }
        }
    }

    if (!ldrag) {
        int kblk = 0;
        Real fbdpe(0.0f), fbdke(0.0f), zblk(0.0f);
        for (int k = kte; k >= kpblmin; --k) {
            if (kblk == 0 && k <= kbl) {
                fbdpe = fbdpe + bnv2_at(k) * (ZL(kbl) - ZL(k)) * DEL(k) / g_ / RHO(k);
                Real uk1 = U1(k), vk1 = V1(k);
                fbdke = 0.5f * (uk1 * uk1 + vk1 * vk1);
                if (fbdpe >= fbdke) {
                    kblk = k;
                    kblk = min(kblk, kbl);
                    zblk = ZL(kblk) - ZL(1);
                }
            }
        }
        if (kblk != 0) {
            Real fbdcd = fmaxf(2.0f - 1.0f / od, 0.0f);
            Real taufb = 0.5f * rhobar * coefm / (dxmeter * dxmeter) * fbdcd
                         * dxyp * olp * zblk * (ulow * ulow);
            Real tautem = taufb / (T)(kblk - 1);
            taup[0] = taup[0] + taufb;
            for (int k = 2; k <= kblk; ++k) {
                taufb = taufb - tautem;
                taup[k - 1] = taup[k - 1] + taufb;
            }
        }
    }

    auto taud_at = [&](int k) -> Real {
        return 1.0f * (taup[k] - taup[k - 1]) * g_ / DEL(k);
    };
    Real dtfac(1.0f);
    for (int k = 1; k <= kpblmax - 1; ++k) {
        if (k <= kbl) {
            Real td = taud_at(k);
            if (td != 0.0f)
                dtfac = fminf(dtfac, fabsf(velco_at(k) / (deltim * td)));
        }
    }

    for (int k = 1; k <= kte; ++k) {
        Real td = taud_at(k) * dtfac;
        Real dtaux = td * xn;
        Real dtauy = td * yn;
        size_t q = Q(k);
        w_du.put(q, r_du_in.get(q, k - 1) + dtaux * ca + dtauy * sa);
        w_dv.put(q, r_dv_in.get(q, k - 1) - dtaux * sa + dtauy * ca);
    }
}

// in_ptrs (16):
//  0:u, 1:v, 2:t, 3:qv, 4:p, 5:p_interface, 6:pi(exner), 7:z,
//  8:var, 9:oc1, 10:oa4, 11:ol4, 12:sina, 13:cosa, 14:du_in, 15:dv_in

template <typename T>
__device__ void gwdo_fwd_impl(
    const T* const* in_ptrs, T* du_out, T* dv_out,
    float dxmeter, float deltim, float g_, float cp_, float rd_, float fv_, float pi_,
    int nz, int st, int col0, int count, void* taup_ws)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int col = col0 + local;
    if (col >= st || nz > TD_KMAX) return;
    T* taup = ((T*)taup_ws) + (size_t)local * (size_t)(nz + 1);
    auto mk_r = [&](int i) { return ad::ColReader<T>{in_ptrs[i]}; };
    gwdo_core<T>(
        mk_r(0), mk_r(1), mk_r(2), mk_r(3), mk_r(4), mk_r(5), mk_r(6), mk_r(7),
        in_ptrs[8][col], in_ptrs[9][col], mk_r(10), mk_r(11),
        in_ptrs[12][col], in_ptrs[13][col], mk_r(14), mk_r(15),
        ad::OutWriter<T>{du_out}, ad::OutWriter<T>{dv_out},
        dxmeter, deltim, g_, cp_, rd_, fv_, pi_, nz, st, col, taup);
}

template <typename T>
__device__ void gwdo_tlm_impl(
    const T* const* in_ptrs, const T* const* din_ptrs, T* d_du_out, T* d_dv_out,
    float dxmeter, float deltim, float g_, float cp_, float rd_, float fv_, float pi_,
    int nz, int st, int col0, int count, void* taup_ws)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int col = col0 + local;
    if (col >= st || nz > TD_KMAX) return;
    using Real = ad::Dual<T>;
    Real* taup = ((Real*)taup_ws) + (size_t)local * (size_t)(nz + 1);
    auto mk_r = [&](int i) { return ad::ColReader<Real>{in_ptrs[i], din_ptrs[i]}; };
    auto rd2 = [&](int i) { return Real(in_ptrs[i][col], din_ptrs[i] ? din_ptrs[i][col] : (T)0); };
    gwdo_core<Real>(
        mk_r(0), mk_r(1), mk_r(2), mk_r(3), mk_r(4), mk_r(5), mk_r(6), mk_r(7),
        rd2(8), rd2(9), mk_r(10), mk_r(11), rd2(12), rd2(13), mk_r(14), mk_r(15),
        ad::OutWriter<Real>{d_du_out}, ad::OutWriter<Real>{d_dv_out},
        dxmeter, deltim, g_, cp_, rd_, fv_, pi_, nz, st, col, taup);
}

template <typename T>
__device__ void gwdo_adj_impl(
    const T* const* in_ptrs, const T* du_bar, const T* dv_bar, T* const* ib_ptrs,
    float dxmeter, float deltim, float g_, float cp_, float rd_, float fv_, float pi_,
    int nz, int st, int col0, int count, void* taup_ws,
    void* base_nodes, T* base_adj, int max_nodes, int* ovf, int* max_used)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int col = col0 + local;
    if (col >= st || nz > TD_KMAX) return;
    using Real = ad::RevVar<T>;
    ad::RevTape<T> tape;
    tape.init((ad::TapeNode<T>*)base_nodes, base_adj, max_nodes, (long long)local, ovf);

    int b_u = ad::alloc_leaves(tape, nz);
    int b_v = ad::alloc_leaves(tape, nz);
    int b_t = ad::alloc_leaves(tape, nz);
    int b_qv = ad::alloc_leaves(tape, nz);
    int b_p = ad::alloc_leaves(tape, nz);
    int b_pi = ad::alloc_leaves(tape, nz + 1);
    int b_ex = ad::alloc_leaves(tape, nz);
    int b_z = ad::alloc_leaves(tape, nz);
    int b_var = ad::alloc_leaves(tape, 1);
    int b_oc1 = ad::alloc_leaves(tape, 1);
    int b_oa4 = ad::alloc_leaves(tape, 4);
    int b_ol4 = ad::alloc_leaves(tape, 4);
    int b_sa = ad::alloc_leaves(tape, 1);
    int b_ca = ad::alloc_leaves(tape, 1);
    int b_du = ad::alloc_leaves(tape, nz);
    int b_dv = ad::alloc_leaves(tape, nz);

    Real* taup = ((Real*)taup_ws) + (size_t)local * (size_t)(nz + 1);
    auto mk_r = [&](int i, int b) { return ad::ColReader<Real>{in_ptrs[i], b, &tape}; };
    auto rd1 = [&](int i, int b) { return Real(in_ptrs[i][col], b, &tape); };

    gwdo_core<Real>(
        mk_r(0, b_u), mk_r(1, b_v), mk_r(2, b_t), mk_r(3, b_qv),
        mk_r(4, b_p), mk_r(5, b_pi), mk_r(6, b_ex), mk_r(7, b_z),
        rd1(8, b_var), rd1(9, b_oc1), mk_r(10, b_oa4), mk_r(11, b_ol4),
        rd1(12, b_sa), rd1(13, b_ca), mk_r(14, b_du), mk_r(15, b_dv),
        ad::OutWriter<Real>{du_bar, &tape}, ad::OutWriter<Real>{dv_bar, &tape},
        dxmeter, deltim, g_, cp_, rd_, fv_, pi_, nz, st, col, taup);

    if (max_used) atomicMax(max_used, tape.top);
    tape.reverse();

    int b3[9] = {b_u, b_v, b_t, b_qv, b_p, b_ex, b_z, b_du, b_dv};
    int i3[9] = {0, 1, 2, 3, 4, 6, 7, 14, 15};
    for (int j = 0; j < 9; ++j) {
        if (ib_ptrs[i3[j]]) {
            for (int k = 0; k < nz; ++k)
                ib_ptrs[i3[j]][(size_t)k * st + col] = tape.grad_idx(b3[j] + k);
        }
    }
    if (ib_ptrs[5]) {
        for (int k = 0; k < nz + 1; ++k)
            ib_ptrs[5][(size_t)k * st + col] = tape.grad_idx(b_pi + k);
    }
    if (ib_ptrs[8]) ib_ptrs[8][col] = tape.grad_idx(b_var);
    if (ib_ptrs[9]) ib_ptrs[9][col] = tape.grad_idx(b_oc1);
    if (ib_ptrs[10]) {
        for (int m = 0; m < 4; ++m) ib_ptrs[10][(size_t)m * st + col] = tape.grad_idx(b_oa4 + m);
    }
    if (ib_ptrs[11]) {
        for (int m = 0; m < 4; ++m) ib_ptrs[11][(size_t)m * st + col] = tape.grad_idx(b_ol4 + m);
    }
    if (ib_ptrs[12]) ib_ptrs[12][col] = tape.grad_idx(b_sa);
    if (ib_ptrs[13]) ib_ptrs[13][col] = tape.grad_idx(b_ca);
}

extern "C" {
__global__ void gwdo_fwd_f64(
    const double* const* in_ptrs, double* du_out, double* dv_out,
    float dxmeter, float deltim, float g_, float cp_, float rd_, float fv_, float pi_,
    int nz, int st, int col0, int count, void* taup_ws) {
    gwdo_fwd_impl<double>(in_ptrs, du_out, dv_out, dxmeter, deltim, g_, cp_, rd_, fv_, pi_, nz, st, col0, count, taup_ws);
}
__global__ void gwdo_tlm_f32(
    const float* const* in_ptrs, const float* const* din_ptrs, float* d_du_out, float* d_dv_out,
    float dxmeter, float deltim, float g_, float cp_, float rd_, float fv_, float pi_,
    int nz, int st, int col0, int count, void* taup_ws) {
    gwdo_tlm_impl<float>(in_ptrs, din_ptrs, d_du_out, d_dv_out, dxmeter, deltim, g_, cp_, rd_, fv_, pi_, nz, st, col0, count, taup_ws);
}
__global__ void gwdo_tlm_f64(
    const double* const* in_ptrs, const double* const* din_ptrs, double* d_du_out, double* d_dv_out,
    float dxmeter, float deltim, float g_, float cp_, float rd_, float fv_, float pi_,
    int nz, int st, int col0, int count, void* taup_ws) {
    gwdo_tlm_impl<double>(in_ptrs, din_ptrs, d_du_out, d_dv_out, dxmeter, deltim, g_, cp_, rd_, fv_, pi_, nz, st, col0, count, taup_ws);
}
__global__ void gwdo_adj_f32(
    const float* const* in_ptrs, const float* du_bar, const float* dv_bar, float* const* ib_ptrs,
    float dxmeter, float deltim, float g_, float cp_, float rd_, float fv_, float pi_,
    int nz, int st, int col0, int count, void* taup_ws,
    void* base_nodes, float* base_adj, int max_nodes, int* ovf, int* max_used) {
    gwdo_adj_impl<float>(in_ptrs, du_bar, dv_bar, ib_ptrs, dxmeter, deltim, g_, cp_, rd_, fv_, pi_,
        nz, st, col0, count, taup_ws, base_nodes, base_adj, max_nodes, ovf, max_used);
}
__global__ void gwdo_adj_f64(
    const double* const* in_ptrs, const double* du_bar, const double* dv_bar, double* const* ib_ptrs,
    float dxmeter, float deltim, float g_, float cp_, float rd_, float fv_, float pi_,
    int nz, int st, int col0, int count, void* taup_ws,
    void* base_nodes, double* base_adj, int max_nodes, int* ovf, int* max_used) {
    gwdo_adj_impl<double>(in_ptrs, du_bar, dv_bar, ib_ptrs, dxmeter, deltim, g_, cp_, rd_, fv_, pi_,
        nz, st, col0, count, taup_ws, base_nodes, base_adj, max_nodes, ovf, max_used);
}
}
"""


@lru_cache(maxsize=1)
def _gwdo_ad_module() -> cp.RawModule:
    src = _base_ad_header() + _GWDO_AD_BODY
    mod = cp.RawModule(code=src, options=("-std=c++17", "-fmad=false"))
    mod.compile()
    return mod


def gwdo_column_fwd(inputs: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    """Exact unmodified arwen_global 0.4.0 gwdo_column forward pass (0 differing bits)."""
    nz, ny, nx = inputs["du"].shape
    n = ny * nx
    du = cp.ascontiguousarray(inputs["du"], dtype=cp.float32).copy()
    dv = cp.ascontiguousarray(inputs["dv"], dtype=cp.float32).copy()
    f32 = lambda k: cp.ascontiguousarray(inputs[k], dtype=cp.float32)
    null = np.uintp(0)
    ker = _td_mod._kernel("gwdo_column")
    tpb = 128
    blocks = (n + tpb - 1) // tpb
    ker(
        (blocks,), (tpb,),
        (
            f32("u"), f32("v"), f32("t"), f32("qv"), f32("p"), f32("p_interface"),
            f32("pi"), f32("z"), f32("var"), f32("oc1"), f32("oa4"), f32("ol4"),
            f32("sina"), f32("cosa"), du, dv, null, null, null, null,
            np.float32(scalars["dxmeter"]), np.float32(scalars["deltim"]),
            np.float32(scalars["g_"]), np.float32(scalars["cp_"]),
            np.float32(scalars["rd_"]), np.float32(scalars["fv_"]),
            np.float32(scalars["pi_"]),
            np.int32(nz), np.int32(ny), np.int32(nx),
        ),
    )
    return {"du": du, "dv": dv}


def _gwdo_scalar_args(scalars: dict[str, Any]):
    return (
        np.float32(scalars["dxmeter"]), np.float32(scalars["deltim"]),
        np.float32(scalars["g_"]), np.float32(scalars["cp_"]),
        np.float32(scalars["rd_"]), np.float32(scalars["fv_"]),
        np.float32(scalars["pi_"]),
    )


def gwdo_column_fwd_fp64(inputs: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    in_arrs = [cp.ascontiguousarray(inputs[k], dtype=cp.float64) for k in GWDO_ALL_INPUTS]
    nz, ny, nx = in_arrs[0].shape
    st = ny * nx
    du_out = cp.empty((nz, ny, nx), dtype=cp.float64)
    dv_out = cp.empty((nz, ny, nx), dtype=cp.float64)
    in_tbl = _ptr_table(in_arrs)
    chunk = min(2048, st)
    taup_ws = cp.empty(chunk * (nz + 1) * 8, dtype=cp.uint8)
    ker = _gwdo_ad_module().get_function("gwdo_fwd_f64")
    tpb = 128
    for col0 in range(0, st, chunk):
        cnt = min(chunk, st - col0)
        blocks = (cnt + tpb - 1) // tpb
        ker(
            (blocks,), (tpb,),
            (in_tbl, du_out, dv_out) + _gwdo_scalar_args(scalars) + (
                np.int32(nz), np.int32(st), np.int32(col0), np.int32(cnt), taup_ws),
        )
    return {"du": du_out, "dv": dv_out}


# The KIM drag's derivative is carried in float64 whatever the inputs' type, as the surface layer's is.
# Where a level saturates it is ill-conditioned in the layer's temperatures (condition number 1.7e5 in
# the T127 column above), so float32 derivative arithmetic leaves eps32 x 1.7e5 = 2e-2 in that column:
# on the T127 real start G2's float32 sides missed by 4.9e-3 (sm_120) against a float32 rounding floor
# of 3.3e-6, and the float32 adjoint's value there differed between sm_120 and sm_89.  Inputs are cast
# up, the derivative is linearised about them in float64, and the outputs come back in the inputs' type.
def gwdo_column_tlm(
    inputs: dict[str, cp.ndarray],
    d_inputs: dict[str, cp.ndarray],
    scalars: dict[str, Any],
) -> dict[str, cp.ndarray]:
    """Tangent-linear of gwdo_column, computed in float64 (outputs in the inputs' type)."""
    dtype = inputs["u"].dtype
    if dtype != cp.float64:
        out = _gwdo_column_tlm(_as_f64(inputs), _as_f64(d_inputs), scalars)
        return {k: v.astype(dtype) for k, v in out.items()}
    return _gwdo_column_tlm(inputs, d_inputs, scalars)


def gwdo_column_adj(
    inputs: dict[str, cp.ndarray],
    out_bars: dict[str, cp.ndarray],
    scalars: dict[str, Any],
    *,
    max_nodes: int = 16384,
    chunk_cols: int = 2048,
) -> dict[str, cp.ndarray]:
    """Adjoint of gwdo_column, computed in float64 (gradients in the inputs' type)."""
    dtype = inputs["u"].dtype
    if dtype != cp.float64:
        bars = _gwdo_column_adj(_as_f64(inputs), _as_f64(out_bars), scalars,
                                max_nodes=max_nodes, chunk_cols=chunk_cols)
        return {k: v.astype(dtype) for k, v in bars.items()}
    return _gwdo_column_adj(inputs, out_bars, scalars, max_nodes=max_nodes, chunk_cols=chunk_cols)


def _gwdo_column_tlm(
    inputs: dict[str, cp.ndarray],
    d_inputs: dict[str, cp.ndarray],
    scalars: dict[str, Any],
) -> dict[str, cp.ndarray]:
    dtype = inputs["u"].dtype
    tag, _, _ = _dtype_tag(dtype)
    real_bytes = 16 if tag == "f64" else 8
    in_arrs = [cp.ascontiguousarray(inputs[k], dtype=dtype) for k in GWDO_ALL_INPUTS]
    din_arrs = [
        cp.ascontiguousarray(d_inputs[k], dtype=dtype) if (k in d_inputs and d_inputs[k] is not None) else None
        for k in GWDO_ALL_INPUTS
    ]
    nz, ny, nx = in_arrs[0].shape
    st = ny * nx
    d_du = cp.empty((nz, ny, nx), dtype=dtype)
    d_dv = cp.empty((nz, ny, nx), dtype=dtype)
    in_tbl = _ptr_table(in_arrs)
    din_tbl = _ptr_table(din_arrs)
    chunk = min(2048, st)
    taup_ws = cp.empty(chunk * (nz + 1) * real_bytes, dtype=cp.uint8)
    ker = _gwdo_ad_module().get_function(f"gwdo_tlm_{tag}")
    tpb = 128
    for col0 in range(0, st, chunk):
        cnt = min(chunk, st - col0)
        blocks = (cnt + tpb - 1) // tpb
        ker(
            (blocks,), (tpb,),
            (in_tbl, din_tbl, d_du, d_dv) + _gwdo_scalar_args(scalars) + (
                np.int32(nz), np.int32(st), np.int32(col0), np.int32(cnt), taup_ws),
        )
    return {"du": d_du, "dv": d_dv}


def _gwdo_column_adj(
    inputs: dict[str, cp.ndarray],
    out_bars: dict[str, cp.ndarray],
    scalars: dict[str, Any],
    *,
    max_nodes: int = 16384,
    chunk_cols: int = 2048,
) -> dict[str, cp.ndarray]:
    dtype = inputs["u"].dtype
    tag, node_bytes, _ = _dtype_tag(dtype)
    rev_bytes = 24 if tag == "f64" else 16
    in_arrs = [cp.ascontiguousarray(inputs[k], dtype=dtype) for k in GWDO_ALL_INPUTS]
    nz, ny, nx = in_arrs[0].shape
    st = ny * nx
    du_bar = _ptr_or_null(cp.ascontiguousarray(out_bars["du"], dtype=dtype) if out_bars.get("du") is not None else None)
    dv_bar = _ptr_or_null(cp.ascontiguousarray(out_bars["dv"], dtype=dtype) if out_bars.get("dv") is not None else None)
    in_bars = {k: cp.zeros_like(in_arrs[i]) for i, k in enumerate(GWDO_ALL_INPUTS)}
    in_tbl = _ptr_table(in_arrs)
    ib_tbl = _ptr_table([in_bars[k] for k in GWDO_ALL_INPUTS])

    chunk = min(chunk_cols, st)
    taup_ws = cp.empty(chunk * (nz + 1) * rev_bytes, dtype=cp.uint8)
    nodes_buf = cp.empty(chunk * max_nodes * node_bytes, dtype=cp.uint8)
    adj_buf = cp.empty(chunk * max_nodes, dtype=dtype)
    ovf = cp.zeros(1, dtype=cp.int32)
    max_used = cp.zeros(1, dtype=cp.int32)
    ker = _gwdo_ad_module().get_function(f"gwdo_adj_{tag}")
    tpb = 128
    for col0 in range(0, st, chunk):
        cnt = min(chunk, st - col0)
        blocks = (cnt + tpb - 1) // tpb
        adj_buf.fill(0)
        ker(
            (blocks,), (tpb,),
            (in_tbl, du_bar, dv_bar, ib_tbl) + _gwdo_scalar_args(scalars) + (
                np.int32(nz), np.int32(st), np.int32(col0), np.int32(cnt),
                taup_ws, nodes_buf, adj_buf, np.int32(max_nodes), ovf, max_used),
        )
    ovf_val = int(ovf.get()[0])
    LAST_TAPE_STATS["gwdo_column"] = {"peak_nodes": int(max_used.get()[0]), "max_nodes": max_nodes, "ovf": ovf_val}
    assert ovf_val == 0, f"gwdo_column_adj tape overflow! ovf={ovf_val}, max_nodes={max_nodes}"
    return in_bars


# =============================================================================
# 4. SCINOCCA_NOGWD_FP32_DIRECT (nonorographic_gwd.py)
# =============================================================================
NOGWD_ACTIVE_INPUTS = ("u", "v", "theta", "p_full", "exner", "dz", "du_out", "dv_out", "dth_out")
NOGWD_OUTPUTS = ("du_out", "dv_out", "dth_out")

_NOGWD_AD_BODY = r"""
#define NOGWD_NC 16
#define DEG2RAD_F 0.017453292519943295f

template <typename Real>
__device__ void nogwd_core(
    const ad::ColReader<Real>& r_u, const ad::ColReader<Real>& r_v,
    const ad::ColReader<Real>& r_theta, const ad::ColReader<Real>& r_pf,
    const ad::ColReader<Real>& r_exner, const ad::ColReader<Real>& r_dz,
    const ad::ColReader<Real>& r_du_in, const ad::ColReader<Real>& r_dv_in,
    const ad::ColReader<Real>& r_dth_in,
    const typename ad::ScalarOf<Real>::type* p_full_raw,
    const typename ad::ScalarOf<Real>::type* lat_deg,
    const typename ad::ScalarOf<Real>::type* c0_arr,
    const typename ad::ScalarOf<Real>::type* dc_arr,
    const typename ad::ScalarOf<Real>::type* w0_arr,
    float launch_pa_f,
    const ad::OutWriter<Real>& w_du, const ad::OutWriter<Real>& w_dv,
    const ad::OutWriter<Real>& w_dth,
    int nz, int nlat, int nlon, int lat_mode, int heat_booking,
    float launch_flux_pa_f, float sat_coeff_f, float max_tend_f,
    float rd_f, float cp_f, float grav_f,
    int col, Real* flux_flat)
{
    using T = typename ad::ScalarOf<Real>::type;
    int ncol = nlat * nlon;
    size_t stride = (size_t)ncol;
    T launch_pa = (T)launch_pa_f;
    T launch_flux_pa = (T)launch_flux_pa_f;
    T sat_coeff = (T)sat_coeff_f;
    T max_tend = (T)max_tend_f;
    T rd = (T)rd_f, cp = (T)cp_f, grav = (T)grav_f;

    int k_best = -1;
    for (int k = 0; k < nz; ++k) {
        if (p_full_raw[(size_t)k * stride + (size_t)col] >= launch_pa) k_best = k;
    }
    int k_launch = (k_best >= 0) ? k_best : ((nz / 4) > 1 ? (nz / 4) : 1);
    if (k_launch < 1) k_launch = 1;
    if (k_launch > nz - 3) k_launch = nz - 3;

    // Pass-through for k <= k_launch
    for (int k = 0; k <= k_launch; ++k) {
        size_t idx = (size_t)k * stride + (size_t)col;
        w_du.put(idx, r_du_in.get(idx, k));
        w_dv.put(idx, r_dv_in.get(idx, k));
        if (heat_booking) w_dth.put(idx, r_dth_in.get(idx, k));
    }

    T c0[NOGWD_NC], dc[NOGWD_NC], w0[NOGWD_NC];
    #pragma unroll
    for (int j = 0; j < NOGWD_NC; ++j) {
        c0[j] = c0_arr[j];
        dc[j] = dc_arr[j];
        w0[j] = w0_arr[j];
    }

    T tau_col = launch_flux_pa;
    if (lat_mode != 0 && lat_deg != nullptr) {
        T ldeg = (lat_mode == 1) ? lat_deg[col / nlon] : lat_deg[col];
        T lrad = ldeg * (T)DEG2RAD_F;
        T s2 = ad::ad_sin((T)2.0f * lrad);
        T t = lrad / (T)0.28f;
        T fac = (T)0.80f + (T)0.45f * (s2 * s2) + (T)0.25f * ad::ad_exp(-(t * t));
        tau_col *= fac;
    }

    size_t idx_l = (size_t)k_launch * stride + (size_t)col;
    Real u_l = r_u.get(idx_l, k_launch);
    Real v_l = r_v.get(idx_l, k_launch);
    Real u_launch[4] = { u_l, -u_l, v_l, -v_l };

    auto flux_at = [&](int a, int j) -> Real& { return flux_flat[a * NOGWD_NC + j]; };
    #pragma unroll
    for (int j = 0; j < NOGWD_NC; ++j) {
        Real f0(w0[j] * tau_col);
        flux_at(0, j) = f0;
        flux_at(1, j) = f0;
        flux_at(2, j) = f0;
        flux_at(3, j) = f0;
    }

    Real th_prev = r_theta.get(idx_l, k_launch);
    Real dz_prev = r_dz.get(idx_l, k_launch);
    size_t idx_curr = idx_l + stride;
    Real th_curr = r_theta.get(idx_curr, k_launch + 1);
    Real dz_curr = r_dz.get(idx_curr, k_launch + 1);

    for (int k = k_launch + 1; k < nz; ++k) {
        size_t idx = (size_t)k * stride + (size_t)col;
        Real uk = r_u.get(idx, k);
        Real vk = r_v.get(idx, k);
        Real pfk = r_pf.get(idx, k);
        Real exk = r_exner.get(idx, k);

        Real dth, dz_c;
        Real th_next = th_curr;
        Real dz_next = dz_curr;
        if (k < nz - 1) {
            th_next = r_theta.get(idx + stride, k + 1);
            dz_next = r_dz.get(idx + stride, k + 1);
            dth = th_next - th_prev;
            dz_c = dz_curr + 0.5f * (dz_next + dz_prev);
        } else {
            dth = th_curr - th_prev;
            dz_c = 0.5f * (dz_curr + dz_prev);
        }

        Real tk = th_curr * exk;
        Real rhok = pfk / (rd * fmaxf(tk, 100.0f));
        Real n2_sq = (grav / fmaxf(th_curr, 150.0f)) * (dth / fmaxf(dz_c, 10.0f));
        Real bvk = sqrtf(fmaxf(n2_sq, 2.5e-5f));
        Real fac_k = sat_coeff * rhok / bvk;

        Real u_az[4] = { uk, -uk, vk, -vk };
        Real tdep[4];

        for (int a = 0; a < 4; ++a) {
            Real du_l_a = u_launch[a] - u_az[a];
            Real sum_dep(0.0f);
            for (int j = 0; j < NOGWD_NC; ++j) {
                Real ch = du_l_a + c0[j];
                Real fj = flux_at(a, j);
                Real nf = (ch > 0.0f) ? fminf(fj, fac_k * ch) : Real(0.0f);
                sum_dep = sum_dep + (fj - nf) * dc[j];
                flux_at(a, j) = nf;
            }
            tdep[a] = sum_dep;
        }

        Real inv_mass = 1.0f / fmaxf(rhok * dz_curr, 1.0e-3f);
        Real du_k = (tdep[0] - tdep[1]) * inv_mass;
        Real dv_k = (tdep[2] - tdep[3]) * inv_mass;
        du_k = fminf(fmaxf(du_k, -max_tend), max_tend);
        dv_k = fminf(fmaxf(dv_k, -max_tend), max_tend);

        w_du.put(idx, r_du_in.get(idx, k) + du_k);
        w_dv.put(idx, r_dv_in.get(idx, k) + dv_k);

        if (heat_booking) {
            Real diss = fmaxf(Real(0.0f), -(uk * du_k + vk * dv_k));
            w_dth.put(idx, r_dth_in.get(idx, k) + diss / (cp * fmaxf(exk, 0.05f)));
        }

        th_prev = th_curr;
        dz_prev = dz_curr;
        th_curr = th_next;
        dz_curr = dz_next;
    }
}

// in_ptrs (9): 0:u, 1:v, 2:theta, 3:p_full, 4:exner, 5:dz, 6:du_in, 7:dv_in, 8:dth_in

template <typename T>
__device__ void nogwd_fwd_impl(
    const T* const* in_ptrs, const T* lat_deg, const T* c0_arr, const T* dc_arr, const T* w0_arr,
    float launch_pa, T* du_out, T* dv_out, T* dth_out,
    int nz, int nlat, int nlon, int lat_mode, int heat_booking,
    float launch_flux_pa, float sat_coeff, float max_tend, float rd, float cp, float grav,
    int col0, int count, void* flux_ws)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int col = col0 + local;
    if (col >= nlat * nlon) return;
    T* fbuf = ((T*)flux_ws) + (size_t)local * (4 * NOGWD_NC);
    auto mk_r = [&](int i) { return ad::ColReader<T>{in_ptrs[i]}; };
    nogwd_core<T>(
        mk_r(0), mk_r(1), mk_r(2), mk_r(3), mk_r(4), mk_r(5), mk_r(6), mk_r(7), mk_r(8),
        in_ptrs[3], lat_deg, c0_arr, dc_arr, w0_arr, launch_pa,
        ad::OutWriter<T>{du_out}, ad::OutWriter<T>{dv_out}, ad::OutWriter<T>{dth_out},
        nz, nlat, nlon, lat_mode, heat_booking, launch_flux_pa, sat_coeff, max_tend, rd, cp, grav,
        col, fbuf);
}

template <typename T>
__device__ void nogwd_tlm_impl(
    const T* const* in_ptrs, const T* const* din_ptrs,
    const T* lat_deg, const T* c0_arr, const T* dc_arr, const T* w0_arr,
    float launch_pa, T* d_du_out, T* d_dv_out, T* d_dth_out,
    int nz, int nlat, int nlon, int lat_mode, int heat_booking,
    float launch_flux_pa, float sat_coeff, float max_tend, float rd, float cp, float grav,
    int col0, int count, void* flux_ws)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int col = col0 + local;
    if (col >= nlat * nlon) return;
    using Real = ad::Dual<T>;
    Real* fbuf = ((Real*)flux_ws) + (size_t)local * (4 * NOGWD_NC);
    auto mk_r = [&](int i) { return ad::ColReader<Real>{in_ptrs[i], din_ptrs[i]}; };
    nogwd_core<Real>(
        mk_r(0), mk_r(1), mk_r(2), mk_r(3), mk_r(4), mk_r(5), mk_r(6), mk_r(7), mk_r(8),
        in_ptrs[3], lat_deg, c0_arr, dc_arr, w0_arr, launch_pa,
        ad::OutWriter<Real>{d_du_out}, ad::OutWriter<Real>{d_dv_out}, ad::OutWriter<Real>{d_dth_out},
        nz, nlat, nlon, lat_mode, heat_booking, launch_flux_pa, sat_coeff, max_tend, rd, cp, grav,
        col, fbuf);
}

template <typename T>
__device__ void nogwd_adj_impl(
    const T* const* in_ptrs, const T* du_bar, const T* dv_bar, const T* dth_bar, T* const* ib_ptrs,
    const T* lat_deg, const T* c0_arr, const T* dc_arr, const T* w0_arr,
    float launch_pa, int nz, int nlat, int nlon, int lat_mode, int heat_booking,
    float launch_flux_pa, float sat_coeff, float max_tend, float rd, float cp, float grav,
    int col0, int count, void* flux_ws,
    void* base_nodes, T* base_adj, int max_nodes, int* ovf, int* max_used)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int col = col0 + local;
    int ncol = nlat * nlon;
    if (col >= ncol) return;
    using Real = ad::RevVar<T>;
    ad::RevTape<T> tape;
    tape.init((ad::TapeNode<T>*)base_nodes, base_adj, max_nodes, (long long)local, ovf);

    int b[9];
    for (int i = 0; i < 9; ++i) b[i] = ad::alloc_leaves(tape, nz);
    Real* fbuf = ((Real*)flux_ws) + (size_t)local * (4 * NOGWD_NC);
    auto mk_r = [&](int i) { return ad::ColReader<Real>{in_ptrs[i], b[i], &tape}; };

    nogwd_core<Real>(
        mk_r(0), mk_r(1), mk_r(2), mk_r(3), mk_r(4), mk_r(5), mk_r(6), mk_r(7), mk_r(8),
        in_ptrs[3], lat_deg, c0_arr, dc_arr, w0_arr, launch_pa,
        ad::OutWriter<Real>{du_bar, &tape}, ad::OutWriter<Real>{dv_bar, &tape}, ad::OutWriter<Real>{dth_bar, &tape},
        nz, nlat, nlon, lat_mode, heat_booking, launch_flux_pa, sat_coeff, max_tend, rd, cp, grav,
        col, fbuf);

    if (max_used) atomicMax(max_used, tape.top);
    tape.reverse();

    size_t stride = (size_t)ncol;
    for (int i = 0; i < 9; ++i) {
        if (ib_ptrs[i]) {
            for (int k = 0; k < nz; ++k)
                ib_ptrs[i][(size_t)k * stride + (size_t)col] = tape.grad_idx(b[i] + k);
        }
    }
}

extern "C" {
__global__ void nogwd_fwd_f64(
    const double* const* in_ptrs, const double* lat_deg, const double* c0, const double* dc, const double* w0,
    float launch_pa, double* du_out, double* dv_out, double* dth_out,
    int nz, int nlat, int nlon, int lat_mode, int heat_booking,
    float launch_flux_pa, float sat_coeff, float max_tend, float rd, float cp, float grav,
    int col0, int count, void* flux_ws) {
    nogwd_fwd_impl<double>(in_ptrs, lat_deg, c0, dc, w0, launch_pa, du_out, dv_out, dth_out,
        nz, nlat, nlon, lat_mode, heat_booking, launch_flux_pa, sat_coeff, max_tend, rd, cp, grav, col0, count, flux_ws);
}
__global__ void nogwd_tlm_f32(
    const float* const* in_ptrs, const float* const* din_ptrs,
    const float* lat_deg, const float* c0, const float* dc, const float* w0,
    float launch_pa, float* d_du, float* d_dv, float* d_dth,
    int nz, int nlat, int nlon, int lat_mode, int heat_booking,
    float launch_flux_pa, float sat_coeff, float max_tend, float rd, float cp, float grav,
    int col0, int count, void* flux_ws) {
    nogwd_tlm_impl<float>(in_ptrs, din_ptrs, lat_deg, c0, dc, w0, launch_pa, d_du, d_dv, d_dth,
        nz, nlat, nlon, lat_mode, heat_booking, launch_flux_pa, sat_coeff, max_tend, rd, cp, grav, col0, count, flux_ws);
}
__global__ void nogwd_tlm_f64(
    const double* const* in_ptrs, const double* const* din_ptrs,
    const double* lat_deg, const double* c0, const double* dc, const double* w0,
    float launch_pa, double* d_du, double* d_dv, double* d_dth,
    int nz, int nlat, int nlon, int lat_mode, int heat_booking,
    float launch_flux_pa, float sat_coeff, float max_tend, float rd, float cp, float grav,
    int col0, int count, void* flux_ws) {
    nogwd_tlm_impl<double>(in_ptrs, din_ptrs, lat_deg, c0, dc, w0, launch_pa, d_du, d_dv, d_dth,
        nz, nlat, nlon, lat_mode, heat_booking, launch_flux_pa, sat_coeff, max_tend, rd, cp, grav, col0, count, flux_ws);
}
__global__ void nogwd_adj_f32(
    const float* const* in_ptrs, const float* du_bar, const float* dv_bar, const float* dth_bar, float* const* ib_ptrs,
    const float* lat_deg, const float* c0, const float* dc, const float* w0,
    float launch_pa, int nz, int nlat, int nlon, int lat_mode, int heat_booking,
    float launch_flux_pa, float sat_coeff, float max_tend, float rd, float cp, float grav,
    int col0, int count, void* flux_ws,
    void* base_nodes, float* base_adj, int max_nodes, int* ovf, int* max_used) {
    nogwd_adj_impl<float>(in_ptrs, du_bar, dv_bar, dth_bar, ib_ptrs, lat_deg, c0, dc, w0, launch_pa,
        nz, nlat, nlon, lat_mode, heat_booking, launch_flux_pa, sat_coeff, max_tend, rd, cp, grav,
        col0, count, flux_ws, base_nodes, base_adj, max_nodes, ovf, max_used);
}
__global__ void nogwd_adj_f64(
    const double* const* in_ptrs, const double* du_bar, const double* dv_bar, const double* dth_bar, double* const* ib_ptrs,
    const double* lat_deg, const double* c0, const double* dc, const double* w0,
    float launch_pa, int nz, int nlat, int nlon, int lat_mode, int heat_booking,
    float launch_flux_pa, float sat_coeff, float max_tend, float rd, float cp, float grav,
    int col0, int count, void* flux_ws,
    void* base_nodes, double* base_adj, int max_nodes, int* ovf, int* max_used) {
    nogwd_adj_impl<double>(in_ptrs, du_bar, dv_bar, dth_bar, ib_ptrs, lat_deg, c0, dc, w0, launch_pa,
        nz, nlat, nlon, lat_mode, heat_booking, launch_flux_pa, sat_coeff, max_tend, rd, cp, grav,
        col0, count, flux_ws, base_nodes, base_adj, max_nodes, ovf, max_used);
}
}
"""


@lru_cache(maxsize=1)
def _nogwd_ad_module() -> cp.RawModule:
    src = _base_ad_header() + _NOGWD_AD_BODY
    mod = cp.RawModule(code=src, options=("-std=c++17",))
    mod.compile()
    return mod


def scinocca_nogwd_fwd(inputs: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    """Exact unmodified arwen_global 0.4.0 scinocca_nogwd_fp32_direct forward pass (0 differing bits)."""
    nz, nlat, nlon = inputs["u"].shape
    ncol = nlat * nlon
    k_run, c0_d, dc_d, w0_d = _nogwd_mod._get_cuda_bundle()
    c0_arr = cp.ascontiguousarray(inputs.get("c0_arr", c0_d), dtype=cp.float32)
    dc_arr = cp.ascontiguousarray(inputs.get("dc_arr", dc_d), dtype=cp.float32)
    w0_arr = cp.ascontiguousarray(inputs.get("w0_arr", w0_d), dtype=cp.float32)
    du_out = cp.ascontiguousarray(inputs["du_out"], dtype=cp.float32).copy()
    dv_out = cp.ascontiguousarray(inputs["dv_out"], dtype=cp.float32).copy()
    heat = int(scalars["heat_booking"])
    dth_out = cp.ascontiguousarray(inputs["dth_out"], dtype=cp.float32).copy() if heat else np.uint64(0)
    lat_mode = int(scalars["lat_mode"])
    lat_arr = cp.ascontiguousarray(inputs["lat_deg"], dtype=cp.float32) if lat_mode != 0 else np.uint64(0)
    f32 = lambda k: cp.ascontiguousarray(inputs[k], dtype=cp.float32)
    tpb = 128
    blocks = (ncol + tpb - 1) // tpb
    k_run(
        (blocks,), (tpb,),
        (
            f32("u"), f32("v"), f32("theta"), f32("p_full"), f32("exner"), f32("dz"),
            lat_arr, c0_arr, dc_arr, w0_arr, np.float32(scalars["launch_pa"]),
            du_out, dv_out, dth_out,
            np.int32(nz), np.int32(nlat), np.int32(nlon),
            np.int32(lat_mode), np.int32(heat),
            np.float32(scalars["launch_flux_pa"]), np.float32(scalars["sat_coeff"]),
            np.float32(scalars["max_tend"]), np.float32(scalars["rd"]),
            np.float32(scalars["cp"]), np.float32(scalars["grav"]),
        ),
    )
    res = {"du_out": du_out, "dv_out": dv_out}
    if heat:
        res["dth_out"] = dth_out
    return res


def _nogwd_aux(inputs: dict[str, cp.ndarray], scalars: dict[str, Any], dtype):
    _, c0_d, dc_d, w0_d = _nogwd_mod._get_cuda_bundle()
    c0_arr = cp.ascontiguousarray(inputs.get("c0_arr", c0_d), dtype=dtype)
    dc_arr = cp.ascontiguousarray(inputs.get("dc_arr", dc_d), dtype=dtype)
    w0_arr = cp.ascontiguousarray(inputs.get("w0_arr", w0_d), dtype=dtype)
    lat_mode = int(scalars["lat_mode"])
    lat_arr = cp.ascontiguousarray(inputs["lat_deg"], dtype=dtype) if lat_mode != 0 else np.uint64(0)
    return lat_arr, c0_arr, dc_arr, w0_arr


def scinocca_nogwd_fwd_fp64(inputs: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    in_arrs = [cp.ascontiguousarray(inputs[k], dtype=cp.float64) for k in NOGWD_ACTIVE_INPUTS]
    nz, nlat, nlon = in_arrs[0].shape
    ncol = nlat * nlon
    lat_arr, c0_arr, dc_arr, w0_arr = _nogwd_aux(inputs, scalars, cp.float64)
    du_out = cp.empty((nz, nlat, nlon), dtype=cp.float64)
    dv_out = cp.empty((nz, nlat, nlon), dtype=cp.float64)
    heat = int(scalars["heat_booking"])
    dth_out = cp.empty((nz, nlat, nlon), dtype=cp.float64) if heat else np.uint64(0)
    in_tbl = _ptr_table(in_arrs)
    chunk = min(2048, ncol)
    flux_ws = cp.empty(chunk * 64 * 8, dtype=cp.uint8)
    ker = _nogwd_ad_module().get_function("nogwd_fwd_f64")
    tpb = 128
    for col0 in range(0, ncol, chunk):
        cnt = min(chunk, ncol - col0)
        blocks = (cnt + tpb - 1) // tpb
        ker(
            (blocks,), (tpb,),
            (in_tbl, lat_arr, c0_arr, dc_arr, w0_arr, np.float32(scalars["launch_pa"]),
             du_out, dv_out, dth_out,
             np.int32(nz), np.int32(nlat), np.int32(nlon),
             np.int32(scalars["lat_mode"]), np.int32(heat),
             np.float32(scalars["launch_flux_pa"]), np.float32(scalars["sat_coeff"]),
             np.float32(scalars["max_tend"]), np.float32(scalars["rd"]),
             np.float32(scalars["cp"]), np.float32(scalars["grav"]),
             np.int32(col0), np.int32(cnt), flux_ws),
        )
    res = {"du_out": du_out, "dv_out": dv_out}
    if heat:
        res["dth_out"] = dth_out
    return res


def scinocca_nogwd_tlm(
    inputs: dict[str, cp.ndarray],
    d_inputs: dict[str, cp.ndarray],
    scalars: dict[str, Any],
) -> dict[str, cp.ndarray]:
    dtype = inputs["u"].dtype
    tag, _, _ = _dtype_tag(dtype)
    real_bytes = 16 if tag == "f64" else 8
    in_arrs = [cp.ascontiguousarray(inputs[k], dtype=dtype) for k in NOGWD_ACTIVE_INPUTS]
    din_arrs = [
        cp.ascontiguousarray(d_inputs[k], dtype=dtype) if (k in d_inputs and d_inputs[k] is not None) else None
        for k in NOGWD_ACTIVE_INPUTS
    ]
    nz, nlat, nlon = in_arrs[0].shape
    ncol = nlat * nlon
    lat_arr, c0_arr, dc_arr, w0_arr = _nogwd_aux(inputs, scalars, dtype)
    d_du = cp.empty((nz, nlat, nlon), dtype=dtype)
    d_dv = cp.empty((nz, nlat, nlon), dtype=dtype)
    heat = int(scalars["heat_booking"])
    d_dth = cp.empty((nz, nlat, nlon), dtype=dtype) if heat else np.uint64(0)
    in_tbl = _ptr_table(in_arrs)
    din_tbl = _ptr_table(din_arrs)
    chunk = min(2048, ncol)
    flux_ws = cp.empty(chunk * 64 * real_bytes, dtype=cp.uint8)
    ker = _nogwd_ad_module().get_function(f"nogwd_tlm_{tag}")
    tpb = 128
    for col0 in range(0, ncol, chunk):
        cnt = min(chunk, ncol - col0)
        blocks = (cnt + tpb - 1) // tpb
        ker(
            (blocks,), (tpb,),
            (in_tbl, din_tbl, lat_arr, c0_arr, dc_arr, w0_arr, np.float32(scalars["launch_pa"]),
             d_du, d_dv, d_dth,
             np.int32(nz), np.int32(nlat), np.int32(nlon),
             np.int32(scalars["lat_mode"]), np.int32(heat),
             np.float32(scalars["launch_flux_pa"]), np.float32(scalars["sat_coeff"]),
             np.float32(scalars["max_tend"]), np.float32(scalars["rd"]),
             np.float32(scalars["cp"]), np.float32(scalars["grav"]),
             np.int32(col0), np.int32(cnt), flux_ws),
        )
    res = {"du_out": d_du, "dv_out": d_dv}
    if heat:
        res["dth_out"] = d_dth
    return res


def scinocca_nogwd_adj(
    inputs: dict[str, cp.ndarray],
    out_bars: dict[str, cp.ndarray],
    scalars: dict[str, Any],
    *,
    max_nodes: int = 24576,
    chunk_cols: int = 1024,
) -> dict[str, cp.ndarray]:
    dtype = inputs["u"].dtype
    tag, node_bytes, _ = _dtype_tag(dtype)
    rev_bytes = 24 if tag == "f64" else 16
    in_arrs = [cp.ascontiguousarray(inputs[k], dtype=dtype) for k in NOGWD_ACTIVE_INPUTS]
    nz, nlat, nlon = in_arrs[0].shape
    ncol = nlat * nlon
    lat_arr, c0_arr, dc_arr, w0_arr = _nogwd_aux(inputs, scalars, dtype)
    heat = int(scalars["heat_booking"])
    du_bar = _ptr_or_null(cp.ascontiguousarray(out_bars["du_out"], dtype=dtype) if out_bars.get("du_out") is not None else None)
    dv_bar = _ptr_or_null(cp.ascontiguousarray(out_bars["dv_out"], dtype=dtype) if out_bars.get("dv_out") is not None else None)
    dth_bar = _ptr_or_null(cp.ascontiguousarray(out_bars["dth_out"], dtype=dtype) if (heat and out_bars.get("dth_out") is not None) else None)
    in_bars = {k: cp.zeros((nz, nlat, nlon), dtype=dtype) for k in NOGWD_ACTIVE_INPUTS}
    in_tbl = _ptr_table(in_arrs)
    ib_tbl = _ptr_table([in_bars[k] for k in NOGWD_ACTIVE_INPUTS])

    chunk = min(chunk_cols, ncol)
    flux_ws = cp.empty(chunk * 64 * rev_bytes, dtype=cp.uint8)
    nodes_buf = cp.empty(chunk * max_nodes * node_bytes, dtype=cp.uint8)
    adj_buf = cp.empty(chunk * max_nodes, dtype=dtype)
    ovf = cp.zeros(1, dtype=cp.int32)
    max_used = cp.zeros(1, dtype=cp.int32)
    ker = _nogwd_ad_module().get_function(f"nogwd_adj_{tag}")
    tpb = 128
    for col0 in range(0, ncol, chunk):
        cnt = min(chunk, ncol - col0)
        blocks = (cnt + tpb - 1) // tpb
        adj_buf.fill(0)
        ker(
            (blocks,), (tpb,),
            (in_tbl, du_bar, dv_bar, dth_bar, ib_tbl,
             lat_arr, c0_arr, dc_arr, w0_arr, np.float32(scalars["launch_pa"]),
             np.int32(nz), np.int32(nlat), np.int32(nlon),
             np.int32(scalars["lat_mode"]), np.int32(heat),
             np.float32(scalars["launch_flux_pa"]), np.float32(scalars["sat_coeff"]),
             np.float32(scalars["max_tend"]), np.float32(scalars["rd"]),
             np.float32(scalars["cp"]), np.float32(scalars["grav"]),
             np.int32(col0), np.int32(cnt), flux_ws,
             nodes_buf, adj_buf, np.int32(max_nodes), ovf, max_used),
        )
    ovf_val = int(ovf.get()[0])
    LAST_TAPE_STATS["scinocca_nogwd_fp32_direct"] = {"peak_nodes": int(max_used.get()[0]), "max_nodes": max_nodes, "ovf": ovf_val}
    assert ovf_val == 0, f"scinocca_nogwd_adj tape overflow! ovf={ovf_val}, max_nodes={max_nodes}"
    return in_bars


# Registry for Phase 4 live-interpose integration
KERNEL_AD_REGISTRY = {
    "sfclay_column": {
        "fwd": sfclay_column_fwd,
        "tlm": sfclay_column_tlm,
        "adj": sfclay_column_adj,
        "fwd_fp64": sfclay_column_fwd_fp64,
    },
    "ysu_column": {
        "fwd": ysu_column_fwd,
        "tlm": ysu_column_tlm,
        "adj": ysu_column_adj,
        "fwd_fp64": ysu_column_fwd_fp64,
    },
    "gwdo_column": {
        "fwd": gwdo_column_fwd,
        "tlm": gwdo_column_tlm,
        "adj": gwdo_column_adj,
        "fwd_fp64": gwdo_column_fwd_fp64,
    },
    "scinocca_nogwd_fp32_direct": {
        "fwd": scinocca_nogwd_fwd,
        "tlm": scinocca_nogwd_tlm,
        "adj": scinocca_nogwd_adj,
        "fwd_fp64": scinocca_nogwd_fwd_fp64,
    },
}
