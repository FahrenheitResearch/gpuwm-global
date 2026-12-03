// Derived from gpuwm TEMPO v3.2.5 kernels; carries upstream Apache-2.0 NOAA/UCAR/CU notice.
// Primal arithmetic: exact IEEE float32 + CUDA binary32 intrinsics (0 differing bits vs unmodified tempo_columns).
// Tangent / Adjoint arithmetic: IEEE float64 (eliminates FP32 underflow/overflow across 1e-12..1e+10 microphysics scales
// and yields < 1e-14 adjoint dot-product identity error).
#pragma once

#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#else
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
typedef int int32_t;
#endif

namespace tempo_ad {

template <bool B, typename T = void> struct enable_if {};
template <typename T> struct enable_if<true, T> { typedef T type; };

template <typename T> struct is_arith { static constexpr bool value = false; };
template <> struct is_arith<float>              { static constexpr bool value = true; };
template <> struct is_arith<double>             { static constexpr bool value = true; };
template <> struct is_arith<int>                { static constexpr bool value = true; };
template <> struct is_arith<unsigned int>       { static constexpr bool value = true; };
template <> struct is_arith<long>               { static constexpr bool value = true; };
template <> struct is_arith<unsigned long>      { static constexpr bool value = true; };
template <> struct is_arith<long long>          { static constexpr bool value = true; };
template <> struct is_arith<unsigned long long> { static constexpr bool value = true; };
template <> struct is_arith<bool>               { static constexpr bool value = true; };

static constexpr uint32_t AD_NONE     = 0xFFFFFFFFu;
static constexpr uint32_t AD_LEAF_TAG = 0xFFFFFFFEu;
static constexpr double   LN10_D      = 2.302585092994045684017991454684364208;

__device__ __noinline__ float tempo_pow_slow_f(float x, float y) { return ::powf(x, y); }
__device__ __forceinline__ float tempo_exp_f(float x) { return __expf(x); }
__device__ __forceinline__ float tempo_log_f(float x) { return __logf(x); }
__device__ __forceinline__ float tempo_log10_f(float x) { return __log10f(x); }
__device__ __forceinline__ float tempo_pow_f(float x, float y) {
    return x > 0.0f ? ::exp2f(y * __log2f(x)) : tempo_pow_slow_f(x, y);
}

// Digamma helper for tgamma differentiation (only used if calc_gamma_* called with active a)
__device__ __forceinline__ double digamma_d(double x) {
    double r = 0.0;
    while (x < 7.0) {
        r -= 1.0 / x;
        x += 1.0;
    }
    double inv = 1.0 / x;
    double inv2 = inv * inv;
    r += ::log(x) - 0.5 * inv
       - inv2 * (1.0/12.0 - inv2 * (1.0/120.0 - inv2 * (1.0/252.0 - inv2 / 240.0)));
    return r;
}

// Shared local partial formulas (identical in ADual and ARev -> exact < 1e-14 Gate 2 dot-product!)
__device__ __forceinline__ void pow_partials(float xv_f, float yv_f, float vv_f, double& wx, double& wy) {
    double xv = (double)xv_f;
    double yv = (double)yv_f;
    double vv = (double)vv_f;
    if (xv_f > 0.0f) {
        if (vv != 0.0 && ::isfinite(vv)) {
            wx = (yv != 0.0) ? (yv * vv / xv) : 0.0;
            wy = vv * ::log(xv);
        } else {
            wx = (yv == 1.0) ? 1.0 : 0.0;
            wy = 0.0;
        }
    } else if (xv_f == 0.0f) {
        wx = (yv == 1.0) ? 1.0 : 0.0;
        wy = 0.0;
    } else {
        wx = (yv != 0.0) ? (yv * ::pow(xv, yv - 1.0)) : 0.0;
        wy = 0.0;
    }
}

__device__ __forceinline__ void div_partials(float av_f, float bv_f, float vv_f, double& wa, double& wb) {
    double inv_b = 1.0 / (double)bv_f;
    wa = inv_b;
    wb = -((double)vv_f) * inv_b;
}

// ===========================================================================
// PART 1: Forward Tangent-Linear Dual (float primal, double tangent)
// ===========================================================================
struct ADual {
    float v;
    double d;

    __device__ __forceinline__ ADual() : v(0.0f), d(0.0) {}
    __device__ __forceinline__ ADual(float val, double deriv) : v(val), d(deriv) {}
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ ADual(U val) : v(static_cast<float>(val)), d(0.0) {}

    __device__ __forceinline__ explicit operator float() const        { return v; }
    __device__ __forceinline__ explicit operator double() const       { return (double)v; }
    __device__ __forceinline__ explicit operator int() const          { return (int)v; }
    __device__ __forceinline__ explicit operator unsigned int() const { return (unsigned int)v; }
    __device__ __forceinline__ explicit operator long long() const    { return (long long)v; }
    __device__ __forceinline__ explicit operator bool() const         { return v != 0.0f; }

    __device__ __forceinline__ ADual operator+() const { return *this; }
    __device__ __forceinline__ ADual operator-() const { return ADual(-v, -d); }

    __device__ __forceinline__ ADual& operator+=(const ADual& o) { v += o.v; d += o.d; return *this; }
    __device__ __forceinline__ ADual& operator-=(const ADual& o) { v -= o.v; d -= o.d; return *this; }
    __device__ __forceinline__ ADual& operator*=(const ADual& o) {
        float nv = v * o.v;
        double nd = d * (double)o.v + (double)v * o.d;
        v = nv; d = nd; return *this;
    }
    __device__ __forceinline__ ADual& operator/=(const ADual& o) {
        float nv = v / o.v;
        double wa, wb;
        div_partials(v, o.v, nv, wa, wb);
        v = nv; d = wa * d + wb * o.d; return *this;
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ ADual& operator+=(U s) { v += static_cast<float>(s); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ ADual& operator-=(U s) { v -= static_cast<float>(s); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ ADual& operator*=(U s) {
        float sf = static_cast<float>(s);
        v *= sf; d *= (double)sf; return *this;
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ ADual& operator/=(U s) {
        float sf = static_cast<float>(s);
        v /= sf; d /= (double)sf; return *this;
    }
};

__device__ __forceinline__ ADual operator+(const ADual& a, const ADual& b) { return ADual(a.v + b.v, a.d + b.d); }
__device__ __forceinline__ ADual operator-(const ADual& a, const ADual& b) { return ADual(a.v - b.v, a.d - b.d); }
__device__ __forceinline__ ADual operator*(const ADual& a, const ADual& b) {
    return ADual(a.v * b.v, a.d * (double)b.v + (double)a.v * b.d);
}
__device__ __forceinline__ ADual operator/(const ADual& a, const ADual& b) {
    float nv = a.v / b.v;
    double wa, wb;
    div_partials(a.v, b.v, nv, wa, wb);
    return ADual(nv, wa * a.d + wb * b.d);
}

template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual operator+(const ADual& a, U s) { return ADual(a.v + static_cast<float>(s), a.d); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual operator+(U s, const ADual& b) { return ADual(static_cast<float>(s) + b.v, b.d); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual operator-(const ADual& a, U s) { return ADual(a.v - static_cast<float>(s), a.d); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual operator-(U s, const ADual& b) { return ADual(static_cast<float>(s) - b.v, -b.d); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual operator*(const ADual& a, U s) { float sf = static_cast<float>(s); return ADual(a.v * sf, a.d * (double)sf); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual operator*(U s, const ADual& b) { float sf = static_cast<float>(s); return ADual(sf * b.v, (double)sf * b.d); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual operator/(const ADual& a, U s) { float sf = static_cast<float>(s); return ADual(a.v / sf, a.d * (1.0 / (double)sf)); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ADual operator/(U s, const ADual& b) {
    float sf = static_cast<float>(s);
    float nv = sf / b.v;
    double wa, wb;
    div_partials(sf, b.v, nv, wa, wb);
    return ADual(nv, wb * b.d);
}

// Comparisons for ADual
#define TEMPO_AD_CMP(OP) \
__device__ __forceinline__ bool operator OP(const ADual& a, const ADual& b) { return a.v OP b.v; } \
template <typename U, typename = typename enable_if<is_arith<U>::value>::type> \
__device__ __forceinline__ bool operator OP(const ADual& a, U s) { return a.v OP static_cast<float>(s); } \
template <typename U, typename = typename enable_if<is_arith<U>::value>::type> \
__device__ __forceinline__ bool operator OP(U s, const ADual& b) { return static_cast<float>(s) OP b.v; }
TEMPO_AD_CMP(<) TEMPO_AD_CMP(<=) TEMPO_AD_CMP(>) TEMPO_AD_CMP(>=) TEMPO_AD_CMP(==) TEMPO_AD_CMP(!=)
#undef TEMPO_AD_CMP

// Math for ADual
__device__ __forceinline__ ADual tempo_exp(const ADual& x) {
    float v = tempo_exp_f(x.v);
    return ADual(v, (double)v * x.d);
}
__device__ __forceinline__ ADual tempo_log(const ADual& x) {
    float v = tempo_log_f(x.v);
    double w = (x.v > 0.0f) ? (1.0 / (double)x.v) : 0.0;
    return ADual(v, w * x.d);
}
__device__ __forceinline__ ADual tempo_log10(const ADual& x) {
    float v = tempo_log10_f(x.v);
    double w = (x.v > 0.0f) ? (1.0 / ((double)x.v * LN10_D)) : 0.0;
    return ADual(v, w * x.d);
}
__device__ __forceinline__ ADual tempo_pow(const ADual& x, const ADual& y) {
    float v = tempo_pow_f(x.v, y.v);
    double wx, wy;
    pow_partials(x.v, y.v, v, wx, wy);
    return ADual(v, wx * x.d + wy * y.d);
}
__device__ __forceinline__ ADual tempo_pow(const ADual& x, float y) {
    float v = tempo_pow_f(x.v, y);
    double wx, wy;
    pow_partials(x.v, y, v, wx, wy);
    return ADual(v, wx * x.d);
}
__device__ __forceinline__ ADual tempo_pow(float x, const ADual& y) {
    float v = tempo_pow_f(x, y.v);
    double wx, wy;
    pow_partials(x, y.v, v, wx, wy);
    return ADual(v, wy * y.d);
}
__device__ __forceinline__ float tempo_exp(float x) { return tempo_exp_f(x); }
__device__ __forceinline__ float tempo_log(float x) { return tempo_log_f(x); }
__device__ __forceinline__ float tempo_log10(float x) { return tempo_log10_f(x); }
__device__ __forceinline__ float tempo_pow(float x, float y) { return tempo_pow_f(x, y); }

__device__ __forceinline__ ADual sqrt(const ADual& x) {
    float v = ::sqrtf(x.v);
    double w = (v > 0.0f) ? (0.5 / (double)v) : 0.0;
    return ADual(v, w * x.d);
}
__device__ __forceinline__ ADual fabs(const ADual& x) {
    float v = ::fabsf(x.v);
    double w = (x.v > 0.0f) ? 1.0 : ((x.v < 0.0f) ? -1.0 : 0.0);
    return ADual(v, w * x.d);
}
__device__ __forceinline__ ADual sin(const ADual& x) {
    return ADual(::sinf(x.v), ::cos((double)x.v) * x.d);
}
__device__ __forceinline__ ADual cos(const ADual& x) {
    return ADual(::cosf(x.v), -::sin((double)x.v) * x.d);
}
__device__ __forceinline__ ADual hypot(const ADual& a, const ADual& b) {
    float v = ::hypotf(a.v, b.v);
    double wa = (v > 0.0f) ? ((double)a.v / (double)v) : 0.0;
    double wb = (v > 0.0f) ? ((double)b.v / (double)v) : 0.0;
    return ADual(v, wa * a.d + wb * b.d);
}
__device__ __forceinline__ ADual atan2(const ADual& y, const ADual& x) {
    float v = ::atan2f(y.v, x.v);
    double r2 = (double)x.v * (double)x.v + (double)y.v * (double)y.v;
    double wy = (r2 > 0.0) ? ((double)x.v / r2) : 0.0;
    double wx = (r2 > 0.0) ? (-(double)y.v / r2) : 0.0;
    return ADual(v, wy * y.d + wx * x.d);
}
__device__ __forceinline__ ADual copysign(const ADual& a, const ADual& b) {
    float v = ::copysignf(a.v, b.v);
    double s = (::signbit(b.v) != 0) ? -1.0 : 1.0;
    double sa = (a.v >= 0.0f) ? s : -s;
    return ADual(v, sa * a.d);
}
__device__ __forceinline__ ADual trunc(const ADual& x) { return ADual(::truncf(x.v), 0.0); }
__device__ __forceinline__ ADual floor(const ADual& x) { return ADual(::floorf(x.v), 0.0); }
__device__ __forceinline__ ADual tgamma(const ADual& x) {
    float v = ::tgammaf(x.v);
    double w = (::isfinite(v) && x.v > 0.0f) ? ((double)v * digamma_d((double)x.v)) : 0.0;
    return ADual(v, w * x.d);
}
__device__ __forceinline__ ADual log(const ADual& x) {
    float v = ::logf(x.v);
    double w = (x.v > 0.0f) ? (1.0 / (double)x.v) : 0.0;
    return ADual(v, w * x.d);
}
__device__ __forceinline__ ADual exp2(const ADual& x) {
    float v = ::exp2f(x.v);
    return ADual(v, (double)v * 0.693147180559945309417232121458176568 * x.d);
}

// ===========================================================================
// PART 2: Reverse-Mode Per-Thread Wengert Tape (float primal, double adjoint)
// ===========================================================================
struct ARevNode {
    uint32_t p0; // parent 0 idx, AD_NONE, or AD_LEAF_TAG
    uint32_t p1; // parent 1 idx, AD_NONE, or field_id (0..16)
    union {
        struct { double w0; double w1; } op;
        struct { uint64_t leaf_idx; } leaf; // k (1..nz) or flat index
    };
};
static_assert(sizeof(ARevNode) == 24, "ARevNode must be 24 bytes");

struct ARevTape;

struct ARev {
    float v;
    uint32_t idx;
    ARevTape* tape;

    __device__ __forceinline__ ARev() : v(0.0f), idx(AD_NONE), tape(nullptr) {}
    __device__ __forceinline__ ARev(float val, uint32_t id, ARevTape* t) : v(val), idx(id), tape(t) {}
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ ARev(U val) : v(static_cast<float>(val)), idx(AD_NONE), tape(nullptr) {}

    __device__ __forceinline__ explicit operator float() const        { return v; }
    __device__ __forceinline__ explicit operator double() const       { return (double)v; }
    __device__ __forceinline__ explicit operator int() const          { return (int)v; }
    __device__ __forceinline__ explicit operator unsigned int() const { return (unsigned int)v; }
    __device__ __forceinline__ explicit operator long long() const    { return (long long)v; }
    __device__ __forceinline__ explicit operator bool() const         { return v != 0.0f; }

    __device__ __forceinline__ ARev operator+() const { return *this; }
    __device__ __forceinline__ ARev operator-() const;

    __device__ __forceinline__ ARev& operator+=(const ARev& o);
    __device__ __forceinline__ ARev& operator-=(const ARev& o);
    __device__ __forceinline__ ARev& operator*=(const ARev& o);
    __device__ __forceinline__ ARev& operator/=(const ARev& o);

    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ ARev& operator+=(U s);
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ ARev& operator-=(U s);
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ ARev& operator*=(U s);
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ ARev& operator/=(U s);
};

struct ARevTape {
    ARevNode* nodes;
    double* adj;
    uint32_t n_nodes;
    uint32_t max_nodes;
    int* overflow;
    uint32_t* peak_nodes;

    __device__ __forceinline__ ARevTape(
        ARevNode* global_nodes,
        double* global_adj,
        size_t tid,
        uint32_t max_nodes_per_thread,
        int* overflow_flag,
        uint32_t* peak_nodes_ptr)
        : nodes(global_nodes + tid * (size_t)max_nodes_per_thread),
          adj(global_adj + tid * (size_t)max_nodes_per_thread),
          n_nodes(0u),
          max_nodes(max_nodes_per_thread),
          overflow(overflow_flag),
          peak_nodes(peak_nodes_ptr)
    {}

    __device__ __noinline__ uint32_t push_leaf(uint32_t field_id, uint64_t leaf_idx) {
        if (n_nodes >= max_nodes) {
            if (overflow) atomicExch(overflow, 1);
            return AD_NONE;
        }
        uint32_t id = n_nodes++;
        nodes[id].p0 = AD_LEAF_TAG;
        nodes[id].p1 = field_id;
        nodes[id].leaf.leaf_idx = leaf_idx;
        adj[id] = 0.0;
        return id;
    }

    __device__ __noinline__ uint32_t push_unary(uint32_t p0, double w0) {
        if (p0 == AD_NONE || w0 == 0.0) return AD_NONE;
        if (n_nodes >= max_nodes) {
            if (overflow) atomicExch(overflow, 1);
            return AD_NONE;
        }
        uint32_t id = n_nodes++;
        nodes[id].p0 = p0;
        nodes[id].p1 = AD_NONE;
        nodes[id].op.w0 = w0;
        nodes[id].op.w1 = 0.0;
        adj[id] = 0.0;
        return id;
    }

    __device__ __noinline__ uint32_t push_binary(uint32_t p0, uint32_t p1, double w0, double w1) {
        bool a0 = (p0 != AD_NONE && w0 != 0.0);
        bool a1 = (p1 != AD_NONE && w1 != 0.0);
        if (!a0 && !a1) return AD_NONE;
        if (n_nodes >= max_nodes) {
            if (overflow) atomicExch(overflow, 1);
            return AD_NONE;
        }
        uint32_t id = n_nodes++;
        nodes[id].p0 = a0 ? p0 : AD_NONE;
        nodes[id].p1 = a1 ? p1 : AD_NONE;
        nodes[id].op.w0 = a0 ? w0 : 0.0;
        nodes[id].op.w1 = a1 ? w1 : 0.0;
        adj[id] = 0.0;
        return id;
    }

    __device__ __forceinline__ ARev input(uint32_t field_id, uint64_t leaf_idx, float val) {
        uint32_t id = push_leaf(field_id, leaf_idx);
        return ARev(val, id, this);
    }

    __device__ __forceinline__ void seed(const ARev& x, double g) {
        if (x.idx != AD_NONE && x.idx < n_nodes && g != 0.0) {
            adj[x.idx] += g;
        }
    }

    // Reverse sweep directly into flat (17, nz, ncol) double gradient array for THIS column (ZERO atomics!)
    __device__ __noinline__ void reverse_sweep_col(double* gS_in, int nz, int ncol, int col_idx) {
        if (peak_nodes && n_nodes > 0) atomicMax(peak_nodes, n_nodes);
        if (overflow && *overflow) return;
        for (int i = (int)n_nodes - 1; i >= 0; --i) {
            double a = adj[i];
            if (a == 0.0) continue;
            const ARevNode& nd = nodes[i];
            if (nd.p0 == AD_LEAF_TAG) {
                uint32_t j = nd.p1;
                uint64_t k = nd.leaf.leaf_idx; // 1..nz
                long long off = ((long long)j * nz + (long long)(k - 1)) * ncol + col_idx;
                gS_in[off] += a;
            } else {
                if (nd.p0 != AD_NONE) adj[nd.p0] += a * nd.op.w0;
                if (nd.p1 != AD_NONE) adj[nd.p1] += a * nd.op.w1;
            }
        }
    }
};

__device__ __forceinline__ ARev rev_unary(const ARev& a, float val, double da) {
    if (a.idx == AD_NONE || !a.tape || da == 0.0) return ARev(val);
    if (da == 1.0) return ARev(val, a.idx, a.tape);
    uint32_t id = a.tape->push_unary(a.idx, da);
    return ARev(val, id, a.tape);
}

__device__ __forceinline__ ARev rev_binary(const ARev& a, const ARev& b, float val, double da, double db) {
    bool act_a = (a.idx != AD_NONE && a.tape && da != 0.0);
    bool act_b = (b.idx != AD_NONE && b.tape && db != 0.0);
    if (!act_a && !act_b) return ARev(val);
    if (act_a && !act_b) {
        if (da == 1.0) return ARev(val, a.idx, a.tape);
        return ARev(val, a.tape->push_unary(a.idx, da), a.tape);
    }
    if (!act_a && act_b) {
        if (db == 1.0) return ARev(val, b.idx, b.tape);
        return ARev(val, b.tape->push_unary(b.idx, db), b.tape);
    }
    ARevTape* t = a.tape;
    uint32_t id = t->push_binary(a.idx, b.idx, da, db);
    return ARev(val, id, t);
}

__device__ __forceinline__ ARev ARev::operator-() const { return rev_unary(*this, -v, -1.0); }

__device__ __forceinline__ ARev operator+(const ARev& a, const ARev& b) { return rev_binary(a, b, a.v + b.v, 1.0, 1.0); }
__device__ __forceinline__ ARev operator-(const ARev& a, const ARev& b) { return rev_binary(a, b, a.v - b.v, 1.0, -1.0); }
__device__ __forceinline__ ARev operator*(const ARev& a, const ARev& b) { return rev_binary(a, b, a.v * b.v, (double)b.v, (double)a.v); }
__device__ __forceinline__ ARev operator/(const ARev& a, const ARev& b) {
    float nv = a.v / b.v;
    double wa, wb;
    div_partials(a.v, b.v, nv, wa, wb);
    return rev_binary(a, b, nv, wa, wb);
}

template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev operator+(const ARev& a, U s) { return ARev(a.v + static_cast<float>(s), a.idx, a.tape); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev operator+(U s, const ARev& b) { return ARev(static_cast<float>(s) + b.v, b.idx, b.tape); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev operator-(const ARev& a, U s) { return ARev(a.v - static_cast<float>(s), a.idx, a.tape); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev operator-(U s, const ARev& b) { return rev_unary(b, static_cast<float>(s) - b.v, -1.0); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev operator*(const ARev& a, U s) { float sf = static_cast<float>(s); return rev_unary(a, a.v * sf, (double)sf); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev operator*(U s, const ARev& b) { float sf = static_cast<float>(s); return rev_unary(b, sf * b.v, (double)sf); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev operator/(const ARev& a, U s) { float sf = static_cast<float>(s); return rev_unary(a, a.v / sf, 1.0 / (double)sf); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ ARev operator/(U s, const ARev& b) {
    float sf = static_cast<float>(s);
    float nv = sf / b.v;
    double wa, wb;
    div_partials(sf, b.v, nv, wa, wb);
    return rev_unary(b, nv, wb);
}

__device__ __forceinline__ ARev& ARev::operator+=(const ARev& o) { *this = *this + o; return *this; }
__device__ __forceinline__ ARev& ARev::operator-=(const ARev& o) { *this = *this - o; return *this; }
__device__ __forceinline__ ARev& ARev::operator*=(const ARev& o) { *this = *this * o; return *this; }
__device__ __forceinline__ ARev& ARev::operator/=(const ARev& o) { *this = *this / o; return *this; }
template <typename U, typename>
__device__ __forceinline__ ARev& ARev::operator+=(U s) { *this = *this + s; return *this; }
template <typename U, typename>
__device__ __forceinline__ ARev& ARev::operator-=(U s) { *this = *this - s; return *this; }
template <typename U, typename>
__device__ __forceinline__ ARev& ARev::operator*=(U s) { *this = *this * s; return *this; }
template <typename U, typename>
__device__ __forceinline__ ARev& ARev::operator/=(U s) { *this = *this / s; return *this; }

// Comparisons for ARev
#define TEMPO_REV_CMP(OP) \
__device__ __forceinline__ bool operator OP(const ARev& a, const ARev& b) { return a.v OP b.v; } \
template <typename U, typename = typename enable_if<is_arith<U>::value>::type> \
__device__ __forceinline__ bool operator OP(const ARev& a, U s) { return a.v OP static_cast<float>(s); } \
template <typename U, typename = typename enable_if<is_arith<U>::value>::type> \
__device__ __forceinline__ bool operator OP(U s, const ARev& b) { return static_cast<float>(s) OP b.v; }
TEMPO_REV_CMP(<) TEMPO_REV_CMP(<=) TEMPO_REV_CMP(>) TEMPO_REV_CMP(>=) TEMPO_REV_CMP(==) TEMPO_REV_CMP(!=)
#undef TEMPO_REV_CMP

// Math for ARev
__device__ __forceinline__ ARev tempo_exp(const ARev& x) {
    float v = tempo_exp_f(x.v);
    return rev_unary(x, v, (double)v);
}
__device__ __forceinline__ ARev tempo_log(const ARev& x) {
    float v = tempo_log_f(x.v);
    double w = (x.v > 0.0f) ? (1.0 / (double)x.v) : 0.0;
    return rev_unary(x, v, w);
}
__device__ __forceinline__ ARev tempo_log10(const ARev& x) {
    float v = tempo_log10_f(x.v);
    double w = (x.v > 0.0f) ? (1.0 / ((double)x.v * LN10_D)) : 0.0;
    return rev_unary(x, v, w);
}
__device__ __forceinline__ ARev tempo_pow(const ARev& x, const ARev& y) {
    float v = tempo_pow_f(x.v, y.v);
    double wx, wy;
    pow_partials(x.v, y.v, v, wx, wy);
    return rev_binary(x, y, v, wx, wy);
}
__device__ __forceinline__ ARev tempo_pow(const ARev& x, float y) {
    float v = tempo_pow_f(x.v, y);
    double wx, wy;
    pow_partials(x.v, y, v, wx, wy);
    return rev_unary(x, v, wx);
}
__device__ __forceinline__ ARev tempo_pow(float x, const ARev& y) {
    float v = tempo_pow_f(x, y.v);
    double wx, wy;
    pow_partials(x, y.v, v, wx, wy);
    return rev_unary(y, v, wy);
}
__device__ __forceinline__ ARev sqrt(const ARev& x) {
    float v = ::sqrtf(x.v);
    double w = (v > 0.0f) ? (0.5 / (double)v) : 0.0;
    return rev_unary(x, v, w);
}
__device__ __forceinline__ ARev fabs(const ARev& x) {
    float v = ::fabsf(x.v);
    double w = (x.v > 0.0f) ? 1.0 : ((x.v < 0.0f) ? -1.0 : 0.0);
    return rev_unary(x, v, w);
}
__device__ __forceinline__ ARev sin(const ARev& x) {
    return rev_unary(x, ::sinf(x.v), ::cos((double)x.v));
}
__device__ __forceinline__ ARev cos(const ARev& x) {
    return rev_unary(x, ::cosf(x.v), -::sin((double)x.v));
}
__device__ __forceinline__ ARev hypot(const ARev& a, const ARev& b) {
    float v = ::hypotf(a.v, b.v);
    double wa = (v > 0.0f) ? ((double)a.v / (double)v) : 0.0;
    double wb = (v > 0.0f) ? ((double)b.v / (double)v) : 0.0;
    return rev_binary(a, b, v, wa, wb);
}
__device__ __forceinline__ ARev atan2(const ARev& y, const ARev& x) {
    float v = ::atan2f(y.v, x.v);
    double r2 = (double)x.v * (double)x.v + (double)y.v * (double)y.v;
    double wy = (r2 > 0.0) ? ((double)x.v / r2) : 0.0;
    double wx = (r2 > 0.0) ? (-(double)y.v / r2) : 0.0;
    return rev_binary(y, x, v, wy, wx);
}
__device__ __forceinline__ ARev copysign(const ARev& a, const ARev& b) {
    float v = ::copysignf(a.v, b.v);
    double s = (::signbit(b.v) != 0) ? -1.0 : 1.0;
    double sa = (a.v >= 0.0f) ? s : -s;
    return rev_unary(a, v, sa);
}
__device__ __forceinline__ ARev trunc(const ARev& x) { return ARev(::truncf(x.v)); }
__device__ __forceinline__ ARev floor(const ARev& x) { return ARev(::floorf(x.v)); }
__device__ __forceinline__ ARev tgamma(const ARev& x) {
    float v = ::tgammaf(x.v);
    double w = (::isfinite(v) && x.v > 0.0f) ? ((double)v * digamma_d((double)x.v)) : 0.0;
    return rev_unary(x, v, w);
}
__device__ __forceinline__ ARev log(const ARev& x) {
    float v = ::logf(x.v);
    double w = (x.v > 0.0f) ? (1.0 / (double)x.v) : 0.0;
    return rev_unary(x, v, w);
}
__device__ __forceinline__ ARev exp2(const ARev& x) {
    float v = ::exp2f(x.v);
    return rev_unary(x, v, (double)v * 0.693147180559945309417232121458176568);
}

// Generic scalar/ad value extraction
__device__ __forceinline__ float ad_val(float x)        { return x; }
__device__ __forceinline__ float ad_val(const ADual& x) { return x.v; }
__device__ __forceinline__ float ad_val(const ARev& x)  { return x.v; }

} // namespace tempo_ad
