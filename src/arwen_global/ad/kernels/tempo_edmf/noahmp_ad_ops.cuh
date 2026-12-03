// Noah-MP Exact Non-FMA FP32 & Libm AD Operations Header (derived from gpuwm Noah-MP kernels).
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ad_dual_rev.cuh"

namespace nmp_ad {

using ad::Dual;
using ad::RevVar;
using ad::enable_if;
using ad::is_arith;
using ad::rev_unary;
using ad::rev_binary;

// ---------------------------------------------------------------------------
// Exact non-FMA FP32 arithmetic (__fadd_rn / __fsub_rn / __fmul_rn / __fdiv_rn / __fsqrt_rn)
// Guarantees 0 differing forward bits against unmodified Noah-MP CUDA kernels.
// ---------------------------------------------------------------------------

// --- ad_fadd ---
template <typename A, typename B, typename = typename enable_if<is_arith<A>::value && is_arith<B>::value>::type>
__device__ __forceinline__ float ad_fadd(A a, B b) {
    return __fadd_rn(static_cast<float>(a), static_cast<float>(b));
}
__device__ __forceinline__ Dual<float> ad_fadd(const Dual<float>& a, const Dual<float>& b) {
    return Dual<float>(__fadd_rn(a.v, b.v), a.d + b.d);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<float> ad_fadd(const Dual<float>& a, U b) {
    return Dual<float>(__fadd_rn(a.v, static_cast<float>(b)), a.d);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<float> ad_fadd(U a, const Dual<float>& b) {
    return Dual<float>(__fadd_rn(static_cast<float>(a), b.v), b.d);
}
__device__ __forceinline__ RevVar<float> ad_fadd(const RevVar<float>& a, const RevVar<float>& b) {
    return rev_binary(a, b, __fadd_rn(a.v, b.v), 1.0f, 1.0f);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<float> ad_fadd(const RevVar<float>& a, U b) {
    return rev_unary(a, __fadd_rn(a.v, static_cast<float>(b)), 1.0f);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<float> ad_fadd(U a, const RevVar<float>& b) {
    return rev_unary(b, __fadd_rn(static_cast<float>(a), b.v), 1.0f);
}

// --- ad_fsub ---
template <typename A, typename B, typename = typename enable_if<is_arith<A>::value && is_arith<B>::value>::type>
__device__ __forceinline__ float ad_fsub(A a, B b) {
    return __fsub_rn(static_cast<float>(a), static_cast<float>(b));
}
__device__ __forceinline__ Dual<float> ad_fsub(const Dual<float>& a, const Dual<float>& b) {
    return Dual<float>(__fsub_rn(a.v, b.v), a.d - b.d);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<float> ad_fsub(const Dual<float>& a, U b) {
    return Dual<float>(__fsub_rn(a.v, static_cast<float>(b)), a.d);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<float> ad_fsub(U a, const Dual<float>& b) {
    return Dual<float>(__fsub_rn(static_cast<float>(a), b.v), -b.d);
}
__device__ __forceinline__ RevVar<float> ad_fsub(const RevVar<float>& a, const RevVar<float>& b) {
    return rev_binary(a, b, __fsub_rn(a.v, b.v), 1.0f, -1.0f);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<float> ad_fsub(const RevVar<float>& a, U b) {
    return rev_unary(a, __fsub_rn(a.v, static_cast<float>(b)), 1.0f);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<float> ad_fsub(U a, const RevVar<float>& b) {
    return rev_unary(b, __fsub_rn(static_cast<float>(a), b.v), -1.0f);
}

// --- ad_fmul ---
template <typename A, typename B, typename = typename enable_if<is_arith<A>::value && is_arith<B>::value>::type>
__device__ __forceinline__ float ad_fmul(A a, B b) {
    return __fmul_rn(static_cast<float>(a), static_cast<float>(b));
}
__device__ __forceinline__ Dual<float> ad_fmul(const Dual<float>& a, const Dual<float>& b) {
    return Dual<float>(__fmul_rn(a.v, b.v), a.d * b.v + a.v * b.d);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<float> ad_fmul(const Dual<float>& a, U b) {
    float tb = static_cast<float>(b);
    return Dual<float>(__fmul_rn(a.v, tb), a.d * tb);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<float> ad_fmul(U a, const Dual<float>& b) {
    float ta = static_cast<float>(a);
    return Dual<float>(__fmul_rn(ta, b.v), ta * b.d);
}
__device__ __forceinline__ RevVar<float> ad_fmul(const RevVar<float>& a, const RevVar<float>& b) {
    return rev_binary(a, b, __fmul_rn(a.v, b.v), b.v, a.v);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<float> ad_fmul(const RevVar<float>& a, U b) {
    float tb = static_cast<float>(b);
    return rev_unary(a, __fmul_rn(a.v, tb), tb);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<float> ad_fmul(U a, const RevVar<float>& b) {
    float ta = static_cast<float>(a);
    return rev_unary(b, __fmul_rn(ta, b.v), ta);
}

// --- ad_fdiv ---
template <typename A, typename B, typename = typename enable_if<is_arith<A>::value && is_arith<B>::value>::type>
__device__ __forceinline__ float ad_fdiv(A a, B b) {
    return __fdiv_rn(static_cast<float>(a), static_cast<float>(b));
}
__device__ __forceinline__ Dual<float> ad_fdiv(const Dual<float>& a, const Dual<float>& b) {
    float q = __fdiv_rn(a.v, b.v);
    return Dual<float>(q, (a.d - q * b.d) / b.v);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<float> ad_fdiv(const Dual<float>& a, U b) {
    float tb = static_cast<float>(b);
    return Dual<float>(__fdiv_rn(a.v, tb), a.d / tb);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<float> ad_fdiv(U a, const Dual<float>& b) {
    float ta = static_cast<float>(a);
    float q = __fdiv_rn(ta, b.v);
    return Dual<float>(q, (-q * b.d) / b.v);
}
__device__ __forceinline__ RevVar<float> ad_fdiv(const RevVar<float>& a, const RevVar<float>& b) {
    float q = __fdiv_rn(a.v, b.v);
    float inv_b = 1.0f / b.v;
    return rev_binary(a, b, q, inv_b, -q * inv_b);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<float> ad_fdiv(const RevVar<float>& a, U b) {
    float tb = static_cast<float>(b);
    return rev_unary(a, __fdiv_rn(a.v, tb), 1.0f / tb);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<float> ad_fdiv(U a, const RevVar<float>& b) {
    float ta = static_cast<float>(a);
    float q = __fdiv_rn(ta, b.v);
    return rev_unary(b, q, -q / b.v);
}

// --- ad_fsqrt ---
template <typename A, typename = typename enable_if<is_arith<A>::value>::type>
__device__ __forceinline__ float ad_fsqrt(A a) {
    return __fsqrt_rn(static_cast<float>(a));
}
__device__ __forceinline__ Dual<float> ad_fsqrt(const Dual<float>& a) {
    float v = __fsqrt_rn(a.v);
    float d = (v > 0.0f) ? (0.5f / v) * a.d : 0.0f;
    return Dual<float>(v, d);
}
__device__ __forceinline__ RevVar<float> ad_fsqrt(const RevVar<float>& a) {
    float v = __fsqrt_rn(a.v);
    float w = (v > 0.0f) ? (0.5f / v) : 0.0f;
    return rev_unary(a, v, w);
}

// ---------------------------------------------------------------------------
// Exact tie-breaking min/max/abs/neg/sign helpers matching Noah-MP CUDA files
// ---------------------------------------------------------------------------
#define NMP_DEF_MINMAX(NAME, EXPR) \
template <typename A, typename B, typename = typename enable_if<is_arith<A>::value && is_arith<B>::value>::type> \
__device__ __forceinline__ float NAME(A a_, B b_) { float a = (float)a_, b = (float)b_; return (EXPR); } \
__device__ __forceinline__ Dual<float> NAME(const Dual<float>& a, const Dual<float>& b) { return (EXPR); } \
template <typename U, typename = typename enable_if<is_arith<U>::value>::type> \
__device__ __forceinline__ Dual<float> NAME(const Dual<float>& a, U b_) { Dual<float> b((float)b_); return (EXPR); } \
template <typename U, typename = typename enable_if<is_arith<U>::value>::type> \
__device__ __forceinline__ Dual<float> NAME(U a_, const Dual<float>& b) { Dual<float> a((float)a_); return (EXPR); } \
__device__ __forceinline__ RevVar<float> NAME(const RevVar<float>& a, const RevVar<float>& b) { return (EXPR); } \
template <typename U, typename = typename enable_if<is_arith<U>::value>::type> \
__device__ __forceinline__ RevVar<float> NAME(const RevVar<float>& a, U b_) { RevVar<float> b((float)b_); return (EXPR); } \
template <typename U, typename = typename enable_if<is_arith<U>::value>::type> \
__device__ __forceinline__ RevVar<float> NAME(U a_, const RevVar<float>& b) { RevVar<float> a((float)a_); return (EXPR); }

NMP_DEF_MINMAX(ad_min_lt,     (a < b) ? a : b)
NMP_DEF_MINMAX(ad_max_gt,     (a > b) ? a : b)
NMP_DEF_MINMAX(ad_min_b_lt_a, (b < a) ? b : a)
NMP_DEF_MINMAX(ad_max_b_gt_a, (b > a) ? b : a)
#undef NMP_DEF_MINMAX

// ad_f_abs: exact bit-clear sign bit (matches fabsf / __float_as_uint & 0x7FFFFFFFu)
__device__ __forceinline__ float ad_f_abs(float x) {
    return __uint_as_float(__float_as_uint(x) & 0x7FFFFFFFu);
}
__device__ __forceinline__ Dual<float> ad_f_abs(const Dual<float>& x) {
    float v = __uint_as_float(__float_as_uint(x.v) & 0x7FFFFFFFu);
    float d = (x.v > 0.0f) ? x.d : ((x.v < 0.0f) ? -x.d : 0.0f);
    return Dual<float>(v, d);
}
__device__ __forceinline__ RevVar<float> ad_f_abs(const RevVar<float>& x) {
    float v = __uint_as_float(__float_as_uint(x.v) & 0x7FFFFFFFu);
    float w = (x.v > 0.0f) ? 1.0f : ((x.v < 0.0f) ? -1.0f : 0.0f);
    return rev_unary(x, v, w);
}

// ad_f_neg: exact sign-bit flip
__device__ __forceinline__ float ad_f_neg(float x) {
    return __uint_as_float(__float_as_uint(x) ^ 0x80000000u);
}
__device__ __forceinline__ Dual<float> ad_f_neg(const Dual<float>& x) {
    return Dual<float>(__uint_as_float(__float_as_uint(x.v) ^ 0x80000000u), -x.d);
}
__device__ __forceinline__ RevVar<float> ad_f_neg(const RevVar<float>& x) {
    return rev_unary(x, __uint_as_float(__float_as_uint(x.v) ^ 0x80000000u), -1.0f);
}

// ad_f_sign: exact Fortran SIGN(a, b) bit splice
__device__ __forceinline__ float ad_f_sign(float a, float b) {
    unsigned int ua = __float_as_uint(a) & 0x7FFFFFFFu;
    unsigned int sb = __float_as_uint(b) & 0x80000000u;
    return __uint_as_float(ua | sb);
}
__device__ __forceinline__ Dual<float> ad_f_sign(const Dual<float>& a, const Dual<float>& b) {
    unsigned int ua = __float_as_uint(a.v);
    unsigned int sb = __float_as_uint(b.v) & 0x80000000u;
    float v = __uint_as_float((ua & 0x7FFFFFFFu) | sb);
    float s = (a.v == 0.0f) ? 0.0f : (((ua & 0x80000000u) == sb) ? 1.0f : -1.0f);
    return Dual<float>(v, s * a.d);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<float> ad_f_sign(const Dual<float>& a, U b) {
    return ad_f_sign(a, Dual<float>(static_cast<float>(b)));
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<float> ad_f_sign(U a, const Dual<float>& b) {
    return Dual<float>(ad_f_sign(static_cast<float>(a), b.v), 0.0f);
}
__device__ __forceinline__ RevVar<float> ad_f_sign(const RevVar<float>& a, const RevVar<float>& b) {
    unsigned int ua = __float_as_uint(a.v);
    unsigned int sb = __float_as_uint(b.v) & 0x80000000u;
    float v = __uint_as_float((ua & 0x7FFFFFFFu) | sb);
    float s = (a.v == 0.0f) ? 0.0f : (((ua & 0x80000000u) == sb) ? 1.0f : -1.0f);
    return rev_unary(a, v, s);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<float> ad_f_sign(const RevVar<float>& a, U b) {
    return ad_f_sign(a, RevVar<float>(static_cast<float>(b)));
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<float> ad_f_sign(U a, const RevVar<float>& b) {
    return RevVar<float>(ad_f_sign(static_cast<float>(a), b.v));
}


// --- ad_fmodf (exact primal ::fmodf, exact piecewise linear derivative) ---
template <typename A, typename B, typename = typename enable_if<is_arith<A>::value && is_arith<B>::value>::type>
__device__ __forceinline__ float ad_fmodf(A a, B b) {
    return ::fmodf(static_cast<float>(a), static_cast<float>(b));
}
__device__ __forceinline__ Dual<float> ad_fmodf(const Dual<float>& a, const Dual<float>& b) {
    float v = ::fmodf(a.v, b.v);
    float q = (b.v != 0.0f) ? ::truncf(a.v / b.v) : 0.0f;
    return Dual<float>(v, a.d - q * b.d);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<float> ad_fmodf(const Dual<float>& a, U b_) {
    float b = static_cast<float>(b_);
    return Dual<float>(::fmodf(a.v, b), a.d);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<float> ad_fmodf(U a_, const Dual<float>& b) {
    float a = static_cast<float>(a_);
    float v = ::fmodf(a, b.v);
    float q = (b.v != 0.0f) ? ::truncf(a / b.v) : 0.0f;
    return Dual<float>(v, -q * b.d);
}
__device__ __forceinline__ RevVar<float> ad_fmodf(const RevVar<float>& a, const RevVar<float>& b) {
    float v = ::fmodf(a.v, b.v);
    float q = (b.v != 0.0f) ? ::truncf(a.v / b.v) : 0.0f;
    return rev_binary(a, b, v, 1.0f, -q);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<float> ad_fmodf(const RevVar<float>& a, U b_) {
    float b = static_cast<float>(b_);
    return rev_unary(a, ::fmodf(a.v, b), 1.0f);
}
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<float> ad_fmodf(U a_, const RevVar<float>& b) {
    float a = static_cast<float>(a_);
    float v = ::fmodf(a, b.v);
    float q = (b.v != 0.0f) ? ::truncf(a / b.v) : 0.0f;
    return rev_unary(b, v, -q);
}


// --- ad_float2int_rz (piecewise-constant integer truncation) ---
__device__ __forceinline__ int ad_float2int_rz(float x) { return __float2int_rz(x); }
__device__ __forceinline__ int ad_float2int_rz(const Dual<float>& x) { return __float2int_rz(x.v); }
__device__ __forceinline__ int ad_float2int_rz(const RevVar<float>& x) { return __float2int_rz(x.v); }

} // namespace nmp_ad

// ---------------------------------------------------------------------------
// 1-node exact AD wrapper macros for unmodified global FP32 glibc libm routines
// Calls unmodified ::FN(...) for primal -> guaranteed 0 diff bits!
// ---------------------------------------------------------------------------

#define NMP_WRAP_EXP(FN) \
__device__ __forceinline__ float FN(float x) { return ::FN(x); } \
__device__ __forceinline__ ad::Dual<float> FN(const ad::Dual<float>& x) { \
    float v = ::FN(x.v); \
    float w = ::isfinite(v) ? v : 0.0f; \
    return ad::Dual<float>(v, w * x.d); \
} \
__device__ __forceinline__ ad::RevVar<float> FN(const ad::RevVar<float>& x) { \
    float v = ::FN(x.v); \
    float w = ::isfinite(v) ? v : 0.0f; \
    return ad::rev_unary(x, v, w); \
}

#define NMP_WRAP_LOG(FN) \
__device__ __forceinline__ float FN(float x) { return ::FN(x); } \
__device__ __forceinline__ ad::Dual<float> FN(const ad::Dual<float>& x) { \
    float v = ::FN(x.v); \
    float w = (x.v > 0.0f) ? (1.0f / x.v) : 0.0f; \
    if (!::isfinite(w)) w = 0.0f; \
    return ad::Dual<float>(v, w * x.d); \
} \
__device__ __forceinline__ ad::RevVar<float> FN(const ad::RevVar<float>& x) { \
    float v = ::FN(x.v); \
    float w = (x.v > 0.0f) ? (1.0f / x.v) : 0.0f; \
    if (!::isfinite(w)) w = 0.0f; \
    return ad::rev_unary(x, v, w); \
}

#define NMP_WRAP_LOG10(FN) \
__device__ __forceinline__ float FN(float x) { return ::FN(x); } \
__device__ __forceinline__ ad::Dual<float> FN(const ad::Dual<float>& x) { \
    float v = ::FN(x.v); \
    float w = (x.v > 0.0f) ? (1.0f / (x.v * 2.302585092994045684f)) : 0.0f; \
    if (!::isfinite(w)) w = 0.0f; \
    return ad::Dual<float>(v, w * x.d); \
} \
__device__ __forceinline__ ad::RevVar<float> FN(const ad::RevVar<float>& x) { \
    float v = ::FN(x.v); \
    float w = (x.v > 0.0f) ? (1.0f / (x.v * 2.302585092994045684f)) : 0.0f; \
    if (!::isfinite(w)) w = 0.0f; \
    return ad::rev_unary(x, v, w); \
}

#define NMP_WRAP_ATAN(FN) \
__device__ __forceinline__ float FN(float x) { return ::FN(x); } \
__device__ __forceinline__ ad::Dual<float> FN(const ad::Dual<float>& x) { \
    float v = ::FN(x.v); \
    float w = 1.0f / (1.0f + x.v * x.v); \
    return ad::Dual<float>(v, w * x.d); \
} \
__device__ __forceinline__ ad::RevVar<float> FN(const ad::RevVar<float>& x) { \
    float v = ::FN(x.v); \
    float w = 1.0f / (1.0f + x.v * x.v); \
    return ad::rev_unary(x, v, w); \
}

#define NMP_WRAP_TANH(FN) \
__device__ __forceinline__ float FN(float x) { return ::FN(x); } \
__device__ __forceinline__ ad::Dual<float> FN(const ad::Dual<float>& x) { \
    float v = ::FN(x.v); \
    float w = ::isfinite(x.v) ? (1.0f - v * v) : 0.0f; \
    return ad::Dual<float>(v, w * x.d); \
} \
__device__ __forceinline__ ad::RevVar<float> FN(const ad::RevVar<float>& x) { \
    float v = ::FN(x.v); \
    float w = ::isfinite(x.v) ? (1.0f - v * v) : 0.0f; \
    return ad::rev_unary(x, v, w); \
}

#define NMP_WRAP_POW(FN) \
__device__ __forceinline__ float FN(float a, float b) { return ::FN(a, b); } \
__device__ __forceinline__ ad::Dual<float> FN(const ad::Dual<float>& a, const ad::Dual<float>& b) { \
    float v = ::FN(a.v, b.v); \
    float da = 0.0f; \
    if (b.v != 0.0f) { \
        if (a.v != 0.0f) { da = b.v * v / a.v; if (!::isfinite(da)) da = 0.0f; } \
        else if (b.v == 1.0f) { da = 1.0f; } \
    } \
    float db = (a.v > 0.0f && v != 0.0f) ? (v * ::logf(a.v)) : 0.0f; \
    if (!::isfinite(db)) db = 0.0f; \
    return ad::Dual<float>(v, da * a.d + db * b.d); \
} \
template <typename U, typename = typename ad::enable_if<ad::is_arith<U>::value>::type> \
__device__ __forceinline__ ad::Dual<float> FN(const ad::Dual<float>& a, U b_) { \
    float tb = static_cast<float>(b_); \
    float v = ::FN(a.v, tb); \
    float da = 0.0f; \
    if (tb != 0.0f) { \
        if (a.v != 0.0f) { da = tb * v / a.v; if (!::isfinite(da)) da = 0.0f; } \
        else if (tb == 1.0f) { da = 1.0f; } \
    } \
    return ad::Dual<float>(v, da * a.d); \
} \
template <typename U, typename = typename ad::enable_if<ad::is_arith<U>::value>::type> \
__device__ __forceinline__ ad::Dual<float> FN(U a_, const ad::Dual<float>& b) { \
    float ta = static_cast<float>(a_); \
    float v = ::FN(ta, b.v); \
    float db = (ta > 0.0f && v != 0.0f) ? (v * ::logf(ta)) : 0.0f; \
    if (!::isfinite(db)) db = 0.0f; \
    return ad::Dual<float>(v, db * b.d); \
} \
__device__ __forceinline__ ad::RevVar<float> FN(const ad::RevVar<float>& a, const ad::RevVar<float>& b) { \
    float v = ::FN(a.v, b.v); \
    float da = 0.0f; \
    if (b.v != 0.0f) { \
        if (a.v != 0.0f) { da = b.v * v / a.v; if (!::isfinite(da)) da = 0.0f; } \
        else if (b.v == 1.0f) { da = 1.0f; } \
    } \
    float db = (a.v > 0.0f && v != 0.0f) ? (v * ::logf(a.v)) : 0.0f; \
    if (!::isfinite(db)) db = 0.0f; \
    return ad::rev_binary(a, b, v, da, db); \
} \
template <typename U, typename = typename ad::enable_if<ad::is_arith<U>::value>::type> \
__device__ __forceinline__ ad::RevVar<float> FN(const ad::RevVar<float>& a, U b_) { \
    float tb = static_cast<float>(b_); \
    float v = ::FN(a.v, tb); \
    float da = 0.0f; \
    if (tb != 0.0f) { \
        if (a.v != 0.0f) { da = tb * v / a.v; if (!::isfinite(da)) da = 0.0f; } \
        else if (tb == 1.0f) { da = 1.0f; } \
    } \
    return ad::rev_unary(a, v, da); \
} \
template <typename U, typename = typename ad::enable_if<ad::is_arith<U>::value>::type> \
__device__ __forceinline__ ad::RevVar<float> FN(U a_, const ad::RevVar<float>& b) { \
    float ta = static_cast<float>(a_); \
    float v = ::FN(ta, b.v); \
    float db = (ta > 0.0f && v != 0.0f) ? (v * ::logf(ta)) : 0.0f; \
    if (!::isfinite(db)) db = 0.0f; \
    return ad::rev_unary(b, v, db); \
}
