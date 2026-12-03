// Exact Non-FMA FP32 Primal + IEEE FP64 Tangent/Adjoint Operations for Noah-MP Radiation
// Eliminates catastrophic FP32 derivative cancellation inside d_twostream while preserving
// 0 differing forward bits against unmodified noahmp_radiation.cu.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tempo325_ad_core.cuh"

namespace nmp_d64 {

using tempo_ad::ADual;
using tempo_ad::ARev;
using tempo_ad::ARevTape;
using tempo_ad::AD_NONE;
using tempo_ad::AD_LEAF_TAG;
using tempo_ad::enable_if;
using tempo_ad::is_arith;
using tempo_ad::rev_unary;
using tempo_ad::rev_binary;

// --- Exact non-FMA FP32 primal + FP64 derivative arithmetic ---

template <typename A, typename B, typename = typename enable_if<is_arith<A>::value && is_arith<B>::value>::type>
__device__ __forceinline__ float ad_fadd(A a, B b) { return __fadd_rn((float)a, (float)b); }
__device__ __forceinline__ ADual ad_fadd(const ADual& a, const ADual& b) { return ADual(__fadd_rn(a.v, b.v), a.d + b.d); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual ad_fadd(const ADual& a, U b) { return ADual(__fadd_rn(a.v, (float)b), a.d); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual ad_fadd(U a, const ADual& b) { return ADual(__fadd_rn((float)a, b.v), b.d); }
__device__ __forceinline__ ARev ad_fadd(const ARev& a, const ARev& b) { return rev_binary(a, b, __fadd_rn(a.v, b.v), 1.0, 1.0); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev ad_fadd(const ARev& a, U b) { return rev_unary(a, __fadd_rn(a.v, (float)b), 1.0); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev ad_fadd(U a, const ARev& b) { return rev_unary(b, __fadd_rn((float)a, b.v), 1.0); }

template <typename A, typename B, typename = typename enable_if<is_arith<A>::value && is_arith<B>::value>::type>
__device__ __forceinline__ float ad_fsub(A a, B b) { return __fsub_rn((float)a, (float)b); }
__device__ __forceinline__ ADual ad_fsub(const ADual& a, const ADual& b) { return ADual(__fsub_rn(a.v, b.v), a.d - b.d); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual ad_fsub(const ADual& a, U b) { return ADual(__fsub_rn(a.v, (float)b), a.d); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual ad_fsub(U a, const ADual& b) { return ADual(__fsub_rn((float)a, b.v), -b.d); }
__device__ __forceinline__ ARev ad_fsub(const ARev& a, const ARev& b) { return rev_binary(a, b, __fsub_rn(a.v, b.v), 1.0, -1.0); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev ad_fsub(const ARev& a, U b) { return rev_unary(a, __fsub_rn(a.v, (float)b), 1.0); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev ad_fsub(U a, const ARev& b) { return rev_unary(b, __fsub_rn((float)a, b.v), -1.0); }

template <typename A, typename B, typename = typename enable_if<is_arith<A>::value && is_arith<B>::value>::type>
__device__ __forceinline__ float ad_fmul(A a, B b) { return __fmul_rn((float)a, (float)b); }
__device__ __forceinline__ ADual ad_fmul(const ADual& a, const ADual& b) {
    return ADual(__fmul_rn(a.v, b.v), a.d * (double)b.v + (double)a.v * b.d);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual ad_fmul(const ADual& a, U b) { float tb = (float)b; return ADual(__fmul_rn(a.v, tb), a.d * (double)tb); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual ad_fmul(U a, const ADual& b) { float ta = (float)a; return ADual(__fmul_rn(ta, b.v), (double)ta * b.d); }
__device__ __forceinline__ ARev ad_fmul(const ARev& a, const ARev& b) { return rev_binary(a, b, __fmul_rn(a.v, b.v), (double)b.v, (double)a.v); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev ad_fmul(const ARev& a, U b) { float tb = (float)b; return rev_unary(a, __fmul_rn(a.v, tb), (double)tb); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev ad_fmul(U a, const ARev& b) { float ta = (float)a; return rev_unary(b, __fmul_rn(ta, b.v), (double)ta); }

template <typename A, typename B, typename = typename enable_if<is_arith<A>::value && is_arith<B>::value>::type>
__device__ __forceinline__ float ad_fdiv(A a, B b) { return __fdiv_rn((float)a, (float)b); }
__device__ __forceinline__ ADual ad_fdiv(const ADual& a, const ADual& b) {
    float q = __fdiv_rn(a.v, b.v);
    double inv_b = 1.0 / (double)b.v;
    return ADual(q, inv_b * a.d + (-(double)q * inv_b) * b.d);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual ad_fdiv(const ADual& a, U b) {
    float tb = (float)b;
    return ADual(__fdiv_rn(a.v, tb), a.d * (1.0 / (double)tb));
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual ad_fdiv(U a, const ADual& b) {
    float ta = (float)a;
    float q = __fdiv_rn(ta, b.v);
    double inv_b = 1.0 / (double)b.v;
    return ADual(q, (-(double)q * inv_b) * b.d);
}
__device__ __forceinline__ ARev ad_fdiv(const ARev& a, const ARev& b) {
    float q = __fdiv_rn(a.v, b.v);
    double inv_b = 1.0 / (double)b.v;
    return rev_binary(a, b, q, inv_b, -(double)q * inv_b);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev ad_fdiv(const ARev& a, U b) {
    float tb = (float)b;
    return rev_unary(a, __fdiv_rn(a.v, tb), 1.0 / (double)tb);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev ad_fdiv(U a, const ARev& b) {
    float ta = (float)a;
    float q = __fdiv_rn(ta, b.v);
    double inv_b = 1.0 / (double)b.v;
    return rev_unary(b, q, -(double)q * inv_b);
}

template <typename A, typename = typename enable_if<is_arith<A>::value>::type>
__device__ __forceinline__ float ad_fsqrt(A a) { return __fsqrt_rn((float)a); }
__device__ __forceinline__ ADual ad_fsqrt(const ADual& a) {
    float v = __fsqrt_rn(a.v);
    double w = (v > 0.0f) ? (0.5 / (double)v) : 0.0;
    return ADual(v, w * a.d);
}
__device__ __forceinline__ ARev ad_fsqrt(const ARev& a) {
    float v = __fsqrt_rn(a.v);
    double w = (v > 0.0f) ? (0.5 / (double)v) : 0.0;
    return rev_unary(a, v, w);
}

#define NMP_D64_MINMAX(NAME, EXPR) \
template <typename A, typename B, typename = typename enable_if<is_arith<A>::value && is_arith<B>::value>::type> \
__device__ __forceinline__ float NAME(A a_, B b_) { float a = (float)a_, b = (float)b_; return (EXPR); } \
__device__ __forceinline__ ADual NAME(const ADual& a, const ADual& b) { return (EXPR); } \
template <typename U, typename = typename enable_if<is_arith<U>::value>::type> \
__device__ __forceinline__ ADual NAME(const ADual& a, U b_) { ADual b((float)b_); return (EXPR); } \
template <typename U, typename = typename enable_if<is_arith<U>::value>::type> \
__device__ __forceinline__ ADual NAME(U a_, const ADual& b) { ADual a((float)a_); return (EXPR); } \
__device__ __forceinline__ ARev NAME(const ARev& a, const ARev& b) { return (EXPR); } \
template <typename U, typename = typename enable_if<is_arith<U>::value>::type> \
__device__ __forceinline__ ARev NAME(const ARev& a, U b_) { ARev b((float)b_); return (EXPR); } \
template <typename U, typename = typename enable_if<is_arith<U>::value>::type> \
__device__ __forceinline__ ARev NAME(U a_, const ARev& b) { ARev a((float)a_); return (EXPR); }

NMP_D64_MINMAX(ad_min_b_lt_a, (b < a) ? b : a)
NMP_D64_MINMAX(ad_max_b_gt_a, (b > a) ? b : a)
#undef NMP_D64_MINMAX

__device__ __forceinline__ float ad_f_sign(float a, float b) {
    return __uint_as_float((__float_as_uint(a) & 0x7FFFFFFFu) | (__float_as_uint(b) & 0x80000000u));
}
__device__ __forceinline__ ADual ad_f_sign(const ADual& a, const ADual& b) {
    unsigned int ua = __float_as_uint(a.v);
    unsigned int sb = __float_as_uint(b.v) & 0x80000000u;
    float v = __uint_as_float((ua & 0x7FFFFFFFu) | sb);
    double s = (a.v == 0.0f) ? 0.0 : (((ua & 0x80000000u) == sb) ? 1.0 : -1.0);
    return ADual(v, s * a.d);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual ad_f_sign(const ADual& a, U b) { return ad_f_sign(a, ADual((float)b)); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual ad_f_sign(U a, const ADual& b) { return ADual(ad_f_sign((float)a, b.v), 0.0); }
__device__ __forceinline__ ARev ad_f_sign(const ARev& a, const ARev& b) {
    unsigned int ua = __float_as_uint(a.v);
    unsigned int sb = __float_as_uint(b.v) & 0x80000000u;
    float v = __uint_as_float((ua & 0x7FFFFFFFu) | sb);
    double s = (a.v == 0.0f) ? 0.0 : (((ua & 0x80000000u) == sb) ? 1.0 : -1.0);
    return rev_unary(a, v, s);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev ad_f_sign(const ARev& a, U b) { return ad_f_sign(a, ARev((float)b)); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev ad_f_sign(U a, const ARev& b) { return ARev(ad_f_sign((float)a, b.v)); }

__device__ __forceinline__ float ad_fabs(float x) { return ::fabsf(x); }
__device__ __forceinline__ ADual ad_fabs(const ADual& x) {
    float v = ::fabsf(x.v);
    double w = (x.v > 0.0f) ? 1.0 : ((x.v < 0.0f) ? -1.0 : 0.0);
    return ADual(v, w * x.d);
}
__device__ __forceinline__ ARev ad_fabs(const ARev& x) {
    float v = ::fabsf(x.v);
    double w = (x.v > 0.0f) ? 1.0 : ((x.v < 0.0f) ? -1.0 : 0.0);
    return rev_unary(x, v, w);
}

} // namespace nmp_d64

__device__ __forceinline__ tempo_ad::ADual fabsf(const tempo_ad::ADual& x) { return nmp_d64::ad_fabs(x); }
__device__ __forceinline__ tempo_ad::ARev  fabsf(const tempo_ad::ARev& x)  { return nmp_d64::ad_fabs(x); }

#define NMP_D64_WRAP_EXP(FN) \
__device__ __forceinline__ float FN(float x) { return ::FN(x); } \
__device__ __forceinline__ tempo_ad::ADual FN(const tempo_ad::ADual& x) { \
    float v = ::FN(x.v); \
    double w = ::isfinite(v) ? (double)v : 0.0; \
    return tempo_ad::ADual(v, w * x.d); \
} \
__device__ __forceinline__ tempo_ad::ARev FN(const tempo_ad::ARev& x) { \
    float v = ::FN(x.v); \
    double w = ::isfinite(v) ? (double)v : 0.0; \
    return tempo_ad::rev_unary(x, v, w); \
}

#define NMP_D64_WRAP_LOG(FN) \
__device__ __forceinline__ float FN(float x) { return ::FN(x); } \
__device__ __forceinline__ tempo_ad::ADual FN(const tempo_ad::ADual& x) { \
    float v = ::FN(x.v); \
    double w = (x.v > 0.0f) ? (1.0 / (double)x.v) : 0.0; \
    if (!::isfinite(w)) w = 0.0; \
    return tempo_ad::ADual(v, w * x.d); \
} \
__device__ __forceinline__ tempo_ad::ARev FN(const tempo_ad::ARev& x) { \
    float v = ::FN(x.v); \
    double w = (x.v > 0.0f) ? (1.0 / (double)x.v) : 0.0; \
    if (!::isfinite(w)) w = 0.0; \
    return tempo_ad::rev_unary(x, v, w); \
}

#define NMP_D64_WRAP_POW(FN) \
__device__ __forceinline__ float FN(float a, float b) { return ::FN(a, b); } \
__device__ __forceinline__ tempo_ad::ADual FN(const tempo_ad::ADual& a, const tempo_ad::ADual& b) { \
    float v = ::FN(a.v, b.v); \
    double da = 0.0, db = 0.0; \
    if (b.v != 0.0f) { \
        if (a.v != 0.0f) { da = (double)b.v * (double)v / (double)a.v; if (!::isfinite(da)) da = 0.0; } \
        else if (b.v == 1.0f) { da = 1.0; } \
    } \
    if (a.v > 0.0f && v != 0.0f) { db = (double)v * ::log((double)a.v); if (!::isfinite(db)) db = 0.0; } \
    return tempo_ad::ADual(v, da * a.d + db * b.d); \
} \
template <typename U, typename = typename tempo_ad::enable_if<tempo_ad::is_arith<U>::value>::type> \
__device__ __forceinline__ tempo_ad::ADual FN(const tempo_ad::ADual& a, U b_) { \
    float tb = (float)b_; float v = ::FN(a.v, tb); \
    double da = 0.0; \
    if (tb != 0.0f) { \
        if (a.v != 0.0f) { da = (double)tb * (double)v / (double)a.v; if (!::isfinite(da)) da = 0.0; } \
        else if (tb == 1.0f) { da = 1.0; } \
    } \
    return tempo_ad::ADual(v, da * a.d); \
} \
template <typename U, typename = typename tempo_ad::enable_if<tempo_ad::is_arith<U>::value>::type> \
__device__ __forceinline__ tempo_ad::ADual FN(U a_, const tempo_ad::ADual& b) { \
    float ta = (float)a_; float v = ::FN(ta, b.v); \
    double db = (ta > 0.0f && v != 0.0f) ? ((double)v * ::log((double)ta)) : 0.0; \
    if (!::isfinite(db)) db = 0.0; \
    return tempo_ad::ADual(v, db * b.d); \
} \
__device__ __forceinline__ tempo_ad::ARev FN(const tempo_ad::ARev& a, const tempo_ad::ARev& b) { \
    float v = ::FN(a.v, b.v); \
    double da = 0.0, db = 0.0; \
    if (b.v != 0.0f) { \
        if (a.v != 0.0f) { da = (double)b.v * (double)v / (double)a.v; if (!::isfinite(da)) da = 0.0; } \
        else if (b.v == 1.0f) { da = 1.0; } \
    } \
    if (a.v > 0.0f && v != 0.0f) { db = (double)v * ::log((double)a.v); if (!::isfinite(db)) db = 0.0; } \
    return tempo_ad::rev_binary(a, b, v, da, db); \
} \
template <typename U, typename = typename tempo_ad::enable_if<tempo_ad::is_arith<U>::value>::type> \
__device__ __forceinline__ tempo_ad::ARev FN(const tempo_ad::ARev& a, U b_) { \
    float tb = (float)b_; float v = ::FN(a.v, tb); \
    double da = 0.0; \
    if (tb != 0.0f) { \
        if (a.v != 0.0f) { da = (double)tb * (double)v / (double)a.v; if (!::isfinite(da)) da = 0.0; } \
        else if (tb == 1.0f) { da = 1.0; } \
    } \
    return tempo_ad::rev_unary(a, v, da); \
} \
template <typename U, typename = typename tempo_ad::enable_if<tempo_ad::is_arith<U>::value>::type> \
__device__ __forceinline__ tempo_ad::ARev FN(U a_, const tempo_ad::ARev& b) { \
    float ta = (float)a_; float v = ::FN(ta, b.v); \
    double db = (ta > 0.0f && v != 0.0f) ? ((double)v * ::log((double)ta)) : 0.0; \
    if (!::isfinite(db)) db = 0.0; \
    return tempo_ad::rev_unary(b, v, db); \
}
