#pragma once
// Bit-exact rounded-intrinsic & custom-libm AD overloads for gpuwm/gpuwm-hex kernels.
// SPDX-License-Identifier: Apache-2.0

#include "ad_dual_rev.cuh"

namespace ad_be {

using ad::Dual;
using ad::RevVar;
using ad::RevTape;
using ad::RevNode;
using ad::RevSweepGuard;
using ad::ad_val;
using ad::rev_unary;
using ad::rev_binary;
using ad::enable_if;
using ad::is_arith;

// ---- Rounded FP32 arithmetic (__fadd_rn / __fsub_rn / __fmul_rn / __fdiv_rn / __fsqrt_rn) ----
__device__ __forceinline__ float fadd(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float fsub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float fmul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float fdiv(float a, float b) { return __fdiv_rn(a, b); }
__device__ __forceinline__ float fsqrt(float a) { return __fsqrt_rn(a); }

// Dual<float>
__device__ __forceinline__ Dual<float> fadd(const Dual<float>& a, const Dual<float>& b) {
    return Dual<float>(__fadd_rn(a.v, b.v), a.d + b.d);
}
__device__ __forceinline__ Dual<float> fadd(const Dual<float>& a, float b) {
    return Dual<float>(__fadd_rn(a.v, b), a.d);
}
__device__ __forceinline__ Dual<float> fadd(float a, const Dual<float>& b) {
    return Dual<float>(__fadd_rn(a, b.v), b.d);
}

__device__ __forceinline__ Dual<float> fsub(const Dual<float>& a, const Dual<float>& b) {
    return Dual<float>(__fsub_rn(a.v, b.v), a.d - b.d);
}
__device__ __forceinline__ Dual<float> fsub(const Dual<float>& a, float b) {
    return Dual<float>(__fsub_rn(a.v, b), a.d);
}
__device__ __forceinline__ Dual<float> fsub(float a, const Dual<float>& b) {
    return Dual<float>(__fsub_rn(a, b.v), -b.d);
}

__device__ __forceinline__ Dual<float> fmul(const Dual<float>& a, const Dual<float>& b) {
    return Dual<float>(__fmul_rn(a.v, b.v), a.d * b.v + a.v * b.d);
}
__device__ __forceinline__ Dual<float> fmul(const Dual<float>& a, float b) {
    return Dual<float>(__fmul_rn(a.v, b), a.d * b);
}
__device__ __forceinline__ Dual<float> fmul(float a, const Dual<float>& b) {
    return Dual<float>(__fmul_rn(a, b.v), a * b.d);
}

__device__ __forceinline__ Dual<float> fdiv(const Dual<float>& a, const Dual<float>& b) {
    float v = __fdiv_rn(a.v, b.v);
    float invb = 1.0f / b.v;
    return Dual<float>(v, (a.d - v * b.d) * invb);
}
__device__ __forceinline__ Dual<float> fdiv(const Dual<float>& a, float b) {
    return Dual<float>(__fdiv_rn(a.v, b), a.d / b);
}
__device__ __forceinline__ Dual<float> fdiv(float a, const Dual<float>& b) {
    float v = __fdiv_rn(a, b.v);
    return Dual<float>(v, -v * b.d / b.v);
}

__device__ __forceinline__ Dual<float> fsqrt(const Dual<float>& x) {
    float v = __fsqrt_rn(x.v);
    float d = (v > 0.0f) ? (0.5f * x.d / v) : 0.0f;
    return Dual<float>(v, d);
}

// RevVar<float>
__device__ __forceinline__ RevVar<float> fadd(const RevVar<float>& a, const RevVar<float>& b) {
    return rev_binary(a, b, __fadd_rn(a.v, b.v), 1.0f, 1.0f);
}
__device__ __forceinline__ RevVar<float> fadd(const RevVar<float>& a, float b) {
    return rev_unary(a, __fadd_rn(a.v, b), 1.0f);
}
__device__ __forceinline__ RevVar<float> fadd(float a, const RevVar<float>& b) {
    return rev_unary(b, __fadd_rn(a, b.v), 1.0f);
}

__device__ __forceinline__ RevVar<float> fsub(const RevVar<float>& a, const RevVar<float>& b) {
    return rev_binary(a, b, __fsub_rn(a.v, b.v), 1.0f, -1.0f);
}
__device__ __forceinline__ RevVar<float> fsub(const RevVar<float>& a, float b) {
    return rev_unary(a, __fsub_rn(a.v, b), 1.0f);
}
__device__ __forceinline__ RevVar<float> fsub(float a, const RevVar<float>& b) {
    return rev_unary(b, __fsub_rn(a, b.v), -1.0f);
}

__device__ __forceinline__ RevVar<float> fmul(const RevVar<float>& a, const RevVar<float>& b) {
    return rev_binary(a, b, __fmul_rn(a.v, b.v), b.v, a.v);
}
__device__ __forceinline__ RevVar<float> fmul(const RevVar<float>& a, float b) {
    return rev_unary(a, __fmul_rn(a.v, b), b);
}
__device__ __forceinline__ RevVar<float> fmul(float a, const RevVar<float>& b) {
    return rev_unary(b, __fmul_rn(a, b.v), a);
}

__device__ __forceinline__ RevVar<float> fdiv(const RevVar<float>& a, const RevVar<float>& b) {
    float v = __fdiv_rn(a.v, b.v);
    float invb = 1.0f / b.v;
    return rev_binary(a, b, v, invb, -v * invb);
}
__device__ __forceinline__ RevVar<float> fdiv(const RevVar<float>& a, float b) {
    return rev_unary(a, __fdiv_rn(a.v, b), 1.0f / b);
}
__device__ __forceinline__ RevVar<float> fdiv(float a, const RevVar<float>& b) {
    float v = __fdiv_rn(a, b.v);
    return rev_unary(b, v, -v / b.v);
}

__device__ __forceinline__ RevVar<float> fsqrt(const RevVar<float>& x) {
    float v = __fsqrt_rn(x.v);
    float w = (v > 0.0f) ? (0.5f / v) : 0.0f;
    return rev_unary(x, v, w);
}

// ---- fmaxf / fminf / fabsf / copysignf ----
__device__ __forceinline__ float ad_fmaxf(float a, float b) { return ::fmaxf(a, b); }
__device__ __forceinline__ float ad_fminf(float a, float b) { return ::fminf(a, b); }
__device__ __forceinline__ float ad_fabsf(float a) { return ::fabsf(a); }

template <typename A, typename B>
__device__ __forceinline__ auto ad_fmaxf(const A& a, const B& b) -> decltype(ad::fmax(a, b)) { return ad::fmax(a, b); }
template <typename A, typename B>
__device__ __forceinline__ auto ad_fminf(const A& a, const B& b) -> decltype(ad::fmin(a, b)) { return ad::fmin(a, b); }
template <typename A>
__device__ __forceinline__ auto ad_fabsf(const A& a) -> decltype(ad::fabs(a)) { return ad::fabs(a); }

__device__ __forceinline__ float ad_copysignf(float a, float b) { return ::copysignf(a, b); }
__device__ __forceinline__ Dual<float> ad_copysignf(float a, const Dual<float>& b) {
    return Dual<float>(::copysignf(a, b.v), 0.0f);
}
__device__ __forceinline__ RevVar<float> ad_copysignf(float a, const RevVar<float>& b) {
    return RevVar<float>(::copysignf(a, b.v));
}
__device__ __forceinline__ Dual<float> ad_copysignf(const Dual<float>& a, const Dual<float>& b) {
    float s = (::signbit(a.v) == ::signbit(b.v)) ? 1.0f : -1.0f;
    return Dual<float>(::copysignf(a.v, b.v), s * a.d);
}
__device__ __forceinline__ RevVar<float> ad_copysignf(const RevVar<float>& a, const RevVar<float>& b) {
    float s = (::signbit(a.v) == ::signbit(b.v)) ? 1.0f : -1.0f;
    return rev_unary(a, ::copysignf(a.v, b.v), s);
}

#ifdef AD_HAS_GFK_MATH
__device__ __forceinline__ float ad_gfk_exp(float x) { return ::gfk_exp(x); }
__device__ __forceinline__ Dual<float> ad_gfk_exp(const Dual<float>& x) {
    float v = ::gfk_exp(x.v);
    return Dual<float>(v, v * x.d);
}
__device__ __forceinline__ RevVar<float> ad_gfk_exp(const RevVar<float>& x) {
    float v = ::gfk_exp(x.v);
    return rev_unary(x, v, v);
}

__device__ __forceinline__ float ad_gfk_log(float x) { return ::gfk_log(x); }
__device__ __forceinline__ Dual<float> ad_gfk_log(const Dual<float>& x) {
    float v = ::gfk_log(x.v);
    float d = (x.v > 0.0f) ? (x.d / x.v) : 0.0f;
    return Dual<float>(v, d);
}
__device__ __forceinline__ RevVar<float> ad_gfk_log(const RevVar<float>& x) {
    float v = ::gfk_log(x.v);
    float w = (x.v > 0.0f) ? (1.0f / x.v) : 0.0f;
    return rev_unary(x, v, w);
}

__device__ __forceinline__ float ad_gfk_pow(float a, float b) { return ::gfk_pow(a, b); }
__device__ __forceinline__ Dual<float> ad_gfk_pow(const Dual<float>& a, const Dual<float>& b) {
    float v = ::gfk_pow(a.v, b.v);
    float da = 0.0f;
    if (b.v != 0.0f) {
        if (a.v != 0.0f) da = b.v * v / a.v;
        else if (b.v == 1.0f) da = 1.0f;
    }
    float db = (a.v > 0.0f) ? (v * ::gfk_log(a.v)) : 0.0f;
    return Dual<float>(v, da * a.d + db * b.d);
}
__device__ __forceinline__ Dual<float> ad_gfk_pow(const Dual<float>& a, float b) {
    float v = ::gfk_pow(a.v, b);
    float da = 0.0f;
    if (b != 0.0f) {
        if (a.v != 0.0f) da = b * v / a.v;
        else if (b == 1.0f) da = 1.0f;
    }
    return Dual<float>(v, da * a.d);
}
__device__ __forceinline__ Dual<float> ad_gfk_pow(float a, const Dual<float>& b) {
    float v = ::gfk_pow(a, b.v);
    float db = (a > 0.0f) ? (v * ::gfk_log(a)) : 0.0f;
    return Dual<float>(v, db * b.d);
}
__device__ __forceinline__ RevVar<float> ad_gfk_pow(const RevVar<float>& a, const RevVar<float>& b) {
    float v = ::gfk_pow(a.v, b.v);
    float da = 0.0f;
    if (b.v != 0.0f) {
        if (a.v != 0.0f) da = b.v * v / a.v;
        else if (b.v == 1.0f) da = 1.0f;
    }
    float db = (a.v > 0.0f) ? (v * ::gfk_log(a.v)) : 0.0f;
    return rev_binary(a, b, v, da, db);
}
__device__ __forceinline__ RevVar<float> ad_gfk_pow(const RevVar<float>& a, float b) {
    float v = ::gfk_pow(a.v, b);
    float da = 0.0f;
    if (b != 0.0f) {
        if (a.v != 0.0f) da = b * v / a.v;
        else if (b == 1.0f) da = 1.0f;
    }
    return rev_unary(a, v, da);
}
__device__ __forceinline__ RevVar<float> ad_gfk_pow(float a, const RevVar<float>& b) {
    float v = ::gfk_pow(a, b.v);
    float db = (a > 0.0f) ? (v * ::gfk_log(a)) : 0.0f;
    return rev_unary(b, v, db);
}
#endif

#ifdef AD_HAS_GLIBC_TRIG
__device__ __forceinline__ float ad_glibc_sinf(float x) { return ::glibc_sinf(x); }
__device__ __forceinline__ Dual<float> ad_glibc_sinf(const Dual<float>& x) {
    return Dual<float>(::glibc_sinf(x.v), ::glibc_cosf(x.v) * x.d);
}
__device__ __forceinline__ RevVar<float> ad_glibc_sinf(const RevVar<float>& x) {
    return rev_unary(x, ::glibc_sinf(x.v), ::glibc_cosf(x.v));
}

__device__ __forceinline__ float ad_glibc_cosf(float x) { return ::glibc_cosf(x); }
__device__ __forceinline__ Dual<float> ad_glibc_cosf(const Dual<float>& x) {
    return Dual<float>(::glibc_cosf(x.v), -::glibc_sinf(x.v) * x.d);
}
__device__ __forceinline__ RevVar<float> ad_glibc_cosf(const RevVar<float>& x) {
    return rev_unary(x, ::glibc_cosf(x.v), -::glibc_sinf(x.v));
}
#endif

} // namespace ad_be
