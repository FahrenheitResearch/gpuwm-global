// SPDX-License-Identifier: Apache-2.0
// Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
// Forward-mode duals (Dual<T>) and a per-thread reverse-mode tape (RevVar<T>) for CUDA C++ compiled
// by NVRTC: the operator-overloading header the adjoint's derivative kernels are built with.
#pragma once

#ifndef AD_REV_GPU_CUH
#define AD_REV_GPU_CUH

// Helper traits for scalar math in both float and double (NVRTC-safe)
namespace ad {

template <typename T>
struct Math;

template <>
struct Math<float> {
    __device__ __forceinline__ static float sqrt_(float x) { return sqrtf(x); }
    __device__ __forceinline__ static float rsqrt_(float x) { return rsqrtf(x); }
    __device__ __forceinline__ static float cbrt_(float x) { return cbrtf(x); }
    __device__ __forceinline__ static float exp_(float x) { return expf(x); }
    __device__ __forceinline__ static float exp2_(float x) { return exp2f(x); }
    __device__ __forceinline__ static float expm1_(float x) { return expm1f(x); }
    __device__ __forceinline__ static float log_(float x) { return logf(x); }
    __device__ __forceinline__ static float log10_(float x) { return log10f(x); }
    __device__ __forceinline__ static float log2_(float x) { return log2f(x); }
    __device__ __forceinline__ static float log1p_(float x) { return log1pf(x); }
    __device__ __forceinline__ static float pow_(float x, float y) { return powf(x, y); }
    __device__ __forceinline__ static float sin_(float x) { return sinf(x); }
    __device__ __forceinline__ static float cos_(float x) { return cosf(x); }
    __device__ __forceinline__ static float tan_(float x) { return tanf(x); }
    __device__ __forceinline__ static float asin_(float x) { return asinf(x); }
    __device__ __forceinline__ static float acos_(float x) { return acosf(x); }
    __device__ __forceinline__ static float atan_(float x) { return atanf(x); }
    __device__ __forceinline__ static float atan2_(float y, float x) { return atan2f(y, x); }
    __device__ __forceinline__ static float sinh_(float x) { return sinhf(x); }
    __device__ __forceinline__ static float cosh_(float x) { return coshf(x); }
    __device__ __forceinline__ static float tanh_(float x) { return tanhf(x); }
    __device__ __forceinline__ static float erf_(float x) { return erff(x); }
    __device__ __forceinline__ static float erfc_(float x) { return erfcf(x); }
    __device__ __forceinline__ static float abs_(float x) { return fabsf(x); }
    __device__ __forceinline__ static float floor_(float x) { return floorf(x); }
    __device__ __forceinline__ static float ceil_(float x) { return ceilf(x); }
    __device__ __forceinline__ static float trunc_(float x) { return truncf(x); }
    __device__ __forceinline__ static float round_(float x) { return roundf(x); }
    __device__ __forceinline__ static float copysign_(float x, float y) { return copysignf(x, y); }
    __device__ __forceinline__ static float fma_(float a, float b, float c) { return fmaf(a, b, c); }
    __device__ __forceinline__ static float ln2() { return 0.6931471805599453f; }
    __device__ __forceinline__ static float ln10() { return 2.302585092994046f; }
    __device__ __forceinline__ static float inv_sqrt_pi_2() { return 1.1283791670955126f; }
};

template <>
struct Math<double> {
    __device__ __forceinline__ static double sqrt_(double x) { return sqrt(x); }
    __device__ __forceinline__ static double rsqrt_(double x) { return rsqrt(x); }
    __device__ __forceinline__ static double cbrt_(double x) { return cbrt(x); }
    __device__ __forceinline__ static double exp_(double x) { return exp(x); }
    __device__ __forceinline__ static double exp2_(double x) { return exp2(x); }
    __device__ __forceinline__ static double expm1_(double x) { return expm1(x); }
    __device__ __forceinline__ static double log_(double x) { return log(x); }
    __device__ __forceinline__ static double log10_(double x) { return log10(x); }
    __device__ __forceinline__ static double log2_(double x) { return log2(x); }
    __device__ __forceinline__ static double log1p_(double x) { return log1p(x); }
    __device__ __forceinline__ static double pow_(double x, double y) { return pow(x, y); }
    __device__ __forceinline__ static double sin_(double x) { return sin(x); }
    __device__ __forceinline__ static double cos_(double x) { return cos(x); }
    __device__ __forceinline__ static double tan_(double x) { return tan(x); }
    __device__ __forceinline__ static double asin_(double x) { return asin(x); }
    __device__ __forceinline__ static double acos_(double x) { return acos(x); }
    __device__ __forceinline__ static double atan_(double x) { return atan(x); }
    __device__ __forceinline__ static double atan2_(double y, double x) { return atan2(y, x); }
    __device__ __forceinline__ static double sinh_(double x) { return sinh(x); }
    __device__ __forceinline__ static double cosh_(double x) { return cosh(x); }
    __device__ __forceinline__ static double tanh_(double x) { return tanh(x); }
    __device__ __forceinline__ static double erf_(double x) { return erf(x); }
    __device__ __forceinline__ static double erfc_(double x) { return erfc(x); }
    __device__ __forceinline__ static double abs_(double x) { return fabs(x); }
    __device__ __forceinline__ static double floor_(double x) { return floor(x); }
    __device__ __forceinline__ static double ceil_(double x) { return ceil(x); }
    __device__ __forceinline__ static double trunc_(double x) { return trunc(x); }
    __device__ __forceinline__ static double round_(double x) { return round(x); }
    __device__ __forceinline__ static double copysign_(double x, double y) { return copysign(x, y); }
    __device__ __forceinline__ static double fma_(double a, double b, double c) { return fma(a, b, c); }
    __device__ __forceinline__ static double ln2() { return 0.693147180559945309417; }
    __device__ __forceinline__ static double ln10() { return 2.302585092994045684018; }
    __device__ __forceinline__ static double inv_sqrt_pi_2() { return 1.128379167095512573896; }
};

// ============================================================================
// 1. Forward-Mode Dual<T>
// ============================================================================
template <typename T>
struct Dual {
    T val;
    T d;

    __device__ __forceinline__ Dual() : val((T)0), d((T)0) {}
    __device__ __forceinline__ Dual(T v) : val(v), d((T)0) {}
    __device__ __forceinline__ Dual(T v, T dv) : val(v), d(dv) {}
    template <typename U>
    __device__ __forceinline__ Dual(U v) : val((T)v), d((T)0) {}

    explicit operator float() const = delete;
    explicit operator double() const = delete;

    __device__ __forceinline__ Dual operator-() const { return Dual(-val, -d); }
    __device__ __forceinline__ Dual operator+() const { return *this; }

    __device__ __forceinline__ Dual& operator+=(const Dual& o) { val += o.val; d += o.d; return *this; }
    __device__ __forceinline__ Dual& operator-=(const Dual& o) { val -= o.val; d -= o.d; return *this; }
    __device__ __forceinline__ Dual& operator*=(const Dual& o) { d = d * o.val + val * o.d; val *= o.val; return *this; }
    __device__ __forceinline__ Dual& operator/=(const Dual& o) { d = (d * o.val - val * o.d) / (o.val * o.val); val /= o.val; return *this; }

    __device__ __forceinline__ Dual& operator+=(T s) { val += s; return *this; }
    __device__ __forceinline__ Dual& operator-=(T s) { val -= s; return *this; }
    __device__ __forceinline__ Dual& operator*=(T s) { val *= s; d *= s; return *this; }
    __device__ __forceinline__ Dual& operator/=(T s) { val /= s; d /= s; return *this; }
};

template <typename T> __device__ __forceinline__ T val_of(const Dual<T>& x) { return x.val; }
__device__ __forceinline__ float val_of(float x) { return x; }
__device__ __forceinline__ double val_of(double x) { return x; }
__device__ __forceinline__ int val_of(int x) { return x; }

template <typename T> __device__ __forceinline__ Dual<T> operator+(const Dual<T>& a, const Dual<T>& b) { return Dual<T>(a.val + b.val, a.d + b.d); }
template <typename T> __device__ __forceinline__ Dual<T> operator-(const Dual<T>& a, const Dual<T>& b) { return Dual<T>(a.val - b.val, a.d - b.d); }
template <typename T> __device__ __forceinline__ Dual<T> operator*(const Dual<T>& a, const Dual<T>& b) { return Dual<T>(a.val * b.val, a.d * b.val + a.val * b.d); }
template <typename T> __device__ __forceinline__ Dual<T> operator/(const Dual<T>& a, const Dual<T>& b) { return Dual<T>(a.val / b.val, (a.d * b.val - a.val * b.d) / (b.val * b.val)); }

#define AD_DUAL_SCALAR_OPS(S) \
template <typename T> __device__ __forceinline__ Dual<T> operator+(const Dual<T>& a, S b) { return Dual<T>(a.val + (T)b, a.d); } \
template <typename T> __device__ __forceinline__ Dual<T> operator+(S a, const Dual<T>& b) { return Dual<T>((T)a + b.val, b.d); } \
template <typename T> __device__ __forceinline__ Dual<T> operator-(const Dual<T>& a, S b) { return Dual<T>(a.val - (T)b, a.d); } \
template <typename T> __device__ __forceinline__ Dual<T> operator-(S a, const Dual<T>& b) { return Dual<T>((T)a - b.val, -b.d); } \
template <typename T> __device__ __forceinline__ Dual<T> operator*(const Dual<T>& a, S b) { return Dual<T>(a.val * (T)b, a.d * (T)b); } \
template <typename T> __device__ __forceinline__ Dual<T> operator*(S a, const Dual<T>& b) { return Dual<T>((T)a * b.val, (T)a * b.d); } \
template <typename T> __device__ __forceinline__ Dual<T> operator/(const Dual<T>& a, S b) { return Dual<T>(a.val / (T)b, a.d / (T)b); } \
template <typename T> __device__ __forceinline__ Dual<T> operator/(S a, const Dual<T>& b) { T iv = (T)1 / b.val; return Dual<T>((T)a * iv, -(T)a * b.d * iv * iv); } \
template <typename T> __device__ __forceinline__ bool operator<(const Dual<T>& a, S b) { return a.val < (T)b; } \
template <typename T> __device__ __forceinline__ bool operator<(S a, const Dual<T>& b) { return (T)a < b.val; } \
template <typename T> __device__ __forceinline__ bool operator<=(const Dual<T>& a, S b) { return a.val <= (T)b; } \
template <typename T> __device__ __forceinline__ bool operator<=(S a, const Dual<T>& b) { return (T)a <= b.val; } \
template <typename T> __device__ __forceinline__ bool operator>(const Dual<T>& a, S b) { return a.val > (T)b; } \
template <typename T> __device__ __forceinline__ bool operator>(S a, const Dual<T>& b) { return (T)a > b.val; } \
template <typename T> __device__ __forceinline__ bool operator>=(const Dual<T>& a, S b) { return a.val >= (T)b; } \
template <typename T> __device__ __forceinline__ bool operator>=(S a, const Dual<T>& b) { return (T)a >= b.val; } \
template <typename T> __device__ __forceinline__ bool operator==(const Dual<T>& a, S b) { return a.val == (T)b; } \
template <typename T> __device__ __forceinline__ bool operator==(S a, const Dual<T>& b) { return (T)a == b.val; } \
template <typename T> __device__ __forceinline__ bool operator!=(const Dual<T>& a, S b) { return a.val != (T)b; } \
template <typename T> __device__ __forceinline__ bool operator!=(S a, const Dual<T>& b) { return (T)a != b.val; }

AD_DUAL_SCALAR_OPS(float)
AD_DUAL_SCALAR_OPS(double)
AD_DUAL_SCALAR_OPS(int)

template <typename T> __device__ __forceinline__ bool operator<(const Dual<T>& a, const Dual<T>& b) { return a.val < b.val; }
template <typename T> __device__ __forceinline__ bool operator<=(const Dual<T>& a, const Dual<T>& b) { return a.val <= b.val; }
template <typename T> __device__ __forceinline__ bool operator>(const Dual<T>& a, const Dual<T>& b) { return a.val > b.val; }
template <typename T> __device__ __forceinline__ bool operator>=(const Dual<T>& a, const Dual<T>& b) { return a.val >= b.val; }
template <typename T> __device__ __forceinline__ bool operator==(const Dual<T>& a, const Dual<T>& b) { return a.val == b.val; }
template <typename T> __device__ __forceinline__ bool operator!=(const Dual<T>& a, const Dual<T>& b) { return a.val != b.val; }

// ============================================================================
// 2. Per-Thread GPU Reverse-Mode Wengert Tape (RevTape<T> + RevVar<T>)
// ============================================================================
template <typename T>
struct TapeNode {
    int a;
    int b;
    T da;
    T db;
};

template <typename T>
struct RevTape {
    TapeNode<T>* nodes;
    T* adj;
    int top;
    int cap;
    int* overflow_flag;

    __device__ __forceinline__ void init(
        TapeNode<T>* base_nodes, T* base_adj, int max_nodes, long long tid, int* ovf)
    {
        nodes = base_nodes + tid * (long long)max_nodes;
        adj = base_adj + tid * (long long)max_nodes;
        top = 0;
        cap = max_nodes;
        overflow_flag = ovf;
    }

    __device__ __forceinline__ int push_leaf() {
        if (top >= cap) {
            if (overflow_flag) atomicAdd(overflow_flag, 1);
            return -1;
        }
        int id = top++;
        nodes[id].a = -1;
        nodes[id].b = -1;
        nodes[id].da = (T)0;
        nodes[id].db = (T)0;
        return id;
    }

    __device__ __forceinline__ int push_unary(int a, T da) {
        if (a < 0 || da == (T)0) return -1;
        if (top >= cap) {
            if (overflow_flag) atomicAdd(overflow_flag, 1);
            return -1;
        }
        int id = top++;
        nodes[id].a = a;
        nodes[id].b = -1;
        nodes[id].da = da;
        nodes[id].db = (T)0;
        return id;
    }

    __device__ __forceinline__ int push_binary(int a, int b, T da, T db) {
        if (a < 0 && b < 0) return -1;
        if (top >= cap) {
            if (overflow_flag) atomicAdd(overflow_flag, 1);
            return -1;
        }
        int id = top++;
        nodes[id].a = a;
        nodes[id].b = b;
        nodes[id].da = da;
        nodes[id].db = db;
        return id;
    }

    __device__ __forceinline__ void zero_adj() {
        for (int i = 0; i < top; ++i) adj[i] = (T)0;
    }

    __device__ __forceinline__ void seed_idx(int idx, T g) {
        if (idx >= 0 && idx < top) adj[idx] += g;
    }

    __device__ __forceinline__ void reverse() {
        for (int i = top - 1; i >= 0; --i) {
            T g = adj[i];
            if (g == (T)0) continue;
            const TapeNode<T>& nd = nodes[i];
            if (nd.a >= 0) adj[nd.a] += g * nd.da;
            if (nd.b >= 0) adj[nd.b] += g * nd.db;
        }
    }

    __device__ __forceinline__ T grad_idx(int idx) const {
        return (idx >= 0 && idx < top) ? adj[idx] : (T)0;
    }
};

template <typename T>
struct RevVar {
    T val;
    int idx;
    RevTape<T>* tape;

    __device__ __forceinline__ RevVar() : val((T)0), idx(-1), tape(nullptr) {}
    __device__ __forceinline__ RevVar(T v) : val(v), idx(-1), tape(nullptr) {}
    __device__ __forceinline__ RevVar(T v, int i, RevTape<T>* t) : val(v), idx(i), tape(t) {}
    template <typename U>
    __device__ __forceinline__ RevVar(U v) : val((T)v), idx(-1), tape(nullptr) {}

    __device__ __forceinline__ static RevVar input(RevTape<T>& t, T v) {
        int id = t.push_leaf();
        return RevVar(v, id, &t);
    }

    explicit operator float() const = delete;
    explicit operator double() const = delete;

    __device__ __forceinline__ RevVar operator+() const { return *this; }
    __device__ __forceinline__ RevVar operator-() const {
        if (idx < 0 || !tape) return RevVar(-val, -1, nullptr);
        return RevVar(-val, tape->push_unary(idx, (T)-1), tape);
    }

    __device__ __forceinline__ RevVar& operator+=(const RevVar& o) { *this = *this + o; return *this; }
    __device__ __forceinline__ RevVar& operator-=(const RevVar& o) { *this = *this - o; return *this; }
    __device__ __forceinline__ RevVar& operator*=(const RevVar& o) { *this = *this * o; return *this; }
    __device__ __forceinline__ RevVar& operator/=(const RevVar& o) { *this = *this / o; return *this; }

    template <typename S> __device__ __forceinline__ RevVar& operator+=(S s) { *this = *this + (T)s; return *this; }
    template <typename S> __device__ __forceinline__ RevVar& operator-=(S s) { *this = *this - (T)s; return *this; }
    template <typename S> __device__ __forceinline__ RevVar& operator*=(S s) { *this = *this * (T)s; return *this; }
    template <typename S> __device__ __forceinline__ RevVar& operator/=(S s) { *this = *this / (T)s; return *this; }
};

template <typename T> __device__ __forceinline__ T val_of(const RevVar<T>& x) { return x.val; }

template <typename T>
__device__ __forceinline__ RevVar<T> operator+(const RevVar<T>& a, const RevVar<T>& b) {
    RevTape<T>* t = a.tape ? a.tape : b.tape;
    T v = a.val + b.val;
    if (!t || (a.idx < 0 && b.idx < 0)) return RevVar<T>(v, -1, nullptr);
    return RevVar<T>(v, t->push_binary(a.idx, b.idx, (T)1, (T)1), t);
}

template <typename T>
__device__ __forceinline__ RevVar<T> operator-(const RevVar<T>& a, const RevVar<T>& b) {
    RevTape<T>* t = a.tape ? a.tape : b.tape;
    T v = a.val - b.val;
    if (!t || (a.idx < 0 && b.idx < 0)) return RevVar<T>(v, -1, nullptr);
    return RevVar<T>(v, t->push_binary(a.idx, b.idx, (T)1, (T)-1), t);
}

template <typename T>
__device__ __forceinline__ RevVar<T> operator*(const RevVar<T>& a, const RevVar<T>& b) {
    RevTape<T>* t = a.tape ? a.tape : b.tape;
    T v = a.val * b.val;
    if (!t || (a.idx < 0 && b.idx < 0)) return RevVar<T>(v, -1, nullptr);
    return RevVar<T>(v, t->push_binary(a.idx, b.idx, b.val, a.val), t);
}

template <typename T>
__device__ __forceinline__ RevVar<T> operator/(const RevVar<T>& a, const RevVar<T>& b) {
    RevTape<T>* t = a.tape ? a.tape : b.tape;
    T inv_b = (T)1 / b.val;
    T v = a.val / b.val;
    if (!t || (a.idx < 0 && b.idx < 0)) return RevVar<T>(v, -1, nullptr);
    return RevVar<T>(v, t->push_binary(a.idx, b.idx, inv_b, -v * inv_b), t);
}

#define AD_REV_SCALAR_OPS(S) \
template <typename T> __device__ __forceinline__ RevVar<T> operator+(const RevVar<T>& a, S b) { \
    if (a.idx < 0 || !a.tape) return RevVar<T>(a.val + (T)b, -1, nullptr); \
    return RevVar<T>(a.val + (T)b, a.tape->push_unary(a.idx, (T)1), a.tape); \
} \
template <typename T> __device__ __forceinline__ RevVar<T> operator+(S a, const RevVar<T>& b) { \
    if (b.idx < 0 || !b.tape) return RevVar<T>((T)a + b.val, -1, nullptr); \
    return RevVar<T>((T)a + b.val, b.tape->push_unary(b.idx, (T)1), b.tape); \
} \
template <typename T> __device__ __forceinline__ RevVar<T> operator-(const RevVar<T>& a, S b) { \
    if (a.idx < 0 || !a.tape) return RevVar<T>(a.val - (T)b, -1, nullptr); \
    return RevVar<T>(a.val - (T)b, a.tape->push_unary(a.idx, (T)1), a.tape); \
} \
template <typename T> __device__ __forceinline__ RevVar<T> operator-(S a, const RevVar<T>& b) { \
    if (b.idx < 0 || !b.tape) return RevVar<T>((T)a - b.val, -1, nullptr); \
    return RevVar<T>((T)a - b.val, b.tape->push_unary(b.idx, (T)-1), b.tape); \
} \
template <typename T> __device__ __forceinline__ RevVar<T> operator*(const RevVar<T>& a, S b) { \
    T sb = (T)b; \
    if (a.idx < 0 || !a.tape) return RevVar<T>(a.val * sb, -1, nullptr); \
    return RevVar<T>(a.val * sb, a.tape->push_unary(a.idx, sb), a.tape); \
} \
template <typename T> __device__ __forceinline__ RevVar<T> operator*(S a, const RevVar<T>& b) { \
    T sa = (T)a; \
    if (b.idx < 0 || !b.tape) return RevVar<T>(sa * b.val, -1, nullptr); \
    return RevVar<T>(sa * b.val, b.tape->push_unary(b.idx, sa), b.tape); \
} \
template <typename T> __device__ __forceinline__ RevVar<T> operator/(const RevVar<T>& a, S b) { \
    T sb = (T)b; \
    if (a.idx < 0 || !a.tape) return RevVar<T>(a.val / sb, -1, nullptr); \
    return RevVar<T>(a.val / sb, a.tape->push_unary(a.idx, (T)1 / sb), a.tape); \
} \
template <typename T> __device__ __forceinline__ RevVar<T> operator/(S a, const RevVar<T>& b) { \
    T sa = (T)a; T v = sa / b.val; \
    if (b.idx < 0 || !b.tape) return RevVar<T>(v, -1, nullptr); \
    return RevVar<T>(v, b.tape->push_unary(b.idx, -v / b.val), b.tape); \
} \
template <typename T> __device__ __forceinline__ bool operator<(const RevVar<T>& a, S b) { return a.val < (T)b; } \
template <typename T> __device__ __forceinline__ bool operator<(S a, const RevVar<T>& b) { return (T)a < b.val; } \
template <typename T> __device__ __forceinline__ bool operator<=(const RevVar<T>& a, S b) { return a.val <= (T)b; } \
template <typename T> __device__ __forceinline__ bool operator<=(S a, const RevVar<T>& b) { return (T)a <= b.val; } \
template <typename T> __device__ __forceinline__ bool operator>(const RevVar<T>& a, S b) { return a.val > (T)b; } \
template <typename T> __device__ __forceinline__ bool operator>(S a, const RevVar<T>& b) { return (T)a > b.val; } \
template <typename T> __device__ __forceinline__ bool operator>=(const RevVar<T>& a, S b) { return a.val >= (T)b; } \
template <typename T> __device__ __forceinline__ bool operator>=(S a, const RevVar<T>& b) { return (T)a >= b.val; } \
template <typename T> __device__ __forceinline__ bool operator==(const RevVar<T>& a, S b) { return a.val == (T)b; } \
template <typename T> __device__ __forceinline__ bool operator==(S a, const RevVar<T>& b) { return (T)a == b.val; } \
template <typename T> __device__ __forceinline__ bool operator!=(const RevVar<T>& a, S b) { return a.val != (T)b; } \
template <typename T> __device__ __forceinline__ bool operator!=(S a, const RevVar<T>& b) { return (T)a != b.val; }

AD_REV_SCALAR_OPS(float)
AD_REV_SCALAR_OPS(double)
AD_REV_SCALAR_OPS(int)

template <typename T> __device__ __forceinline__ bool operator<(const RevVar<T>& a, const RevVar<T>& b) { return a.val < b.val; }
template <typename T> __device__ __forceinline__ bool operator<=(const RevVar<T>& a, const RevVar<T>& b) { return a.val <= b.val; }
template <typename T> __device__ __forceinline__ bool operator>(const RevVar<T>& a, const RevVar<T>& b) { return a.val > b.val; }
template <typename T> __device__ __forceinline__ bool operator>=(const RevVar<T>& a, const RevVar<T>& b) { return a.val >= b.val; }
template <typename T> __device__ __forceinline__ bool operator==(const RevVar<T>& a, const RevVar<T>& b) { return a.val == b.val; }
template <typename T> __device__ __forceinline__ bool operator!=(const RevVar<T>& a, const RevVar<T>& b) { return a.val != b.val; }

// ============================================================================
// 3. Elementary Math Overloads (Dual<T> and RevVar<T>)
// ============================================================================
#define AD_UNARY_OP(NAME, VAL_EXPR, DERIV_EXPR) \
template <typename T> __device__ __forceinline__ Dual<T> NAME(const Dual<T>& x) { \
    T xv = x.val; T v = (VAL_EXPR); T dv = (DERIV_EXPR); \
    return Dual<T>(v, x.d * dv); \
} \
template <typename T> __device__ __forceinline__ RevVar<T> NAME(const RevVar<T>& x) { \
    T xv = x.val; T v = (VAL_EXPR); \
    if (x.idx < 0 || !x.tape) return RevVar<T>(v, -1, nullptr); \
    T dv = (DERIV_EXPR); \
    return RevVar<T>(v, x.tape->push_unary(x.idx, dv), x.tape); \
}

AD_UNARY_OP(ad_sqrt,  Math<T>::sqrt_(xv),  (xv > (T)0) ? ((T)0.5 / v) : (T)0)
AD_UNARY_OP(ad_rsqrt, Math<T>::rsqrt_(xv), (xv > (T)0) ? ((T)-0.5 * v * v * v) : (T)0)
AD_UNARY_OP(ad_cbrt,  Math<T>::cbrt_(xv),  (xv != (T)0) ? ((T)1 / ((T)3 * v * v)) : (T)0)
AD_UNARY_OP(ad_exp,   Math<T>::exp_(xv),   v)
AD_UNARY_OP(ad_exp2,  Math<T>::exp2_(xv),  v * Math<T>::ln2())
AD_UNARY_OP(ad_expm1, Math<T>::expm1_(xv), Math<T>::exp_(xv))
AD_UNARY_OP(ad_log,   Math<T>::log_(xv),   (T)1 / xv)
AD_UNARY_OP(ad_log10, Math<T>::log10_(xv), (T)1 / (xv * Math<T>::ln10()))
AD_UNARY_OP(ad_log2,  Math<T>::log2_(xv),  (T)1 / (xv * Math<T>::ln2()))
AD_UNARY_OP(ad_log1p, Math<T>::log1p_(xv), (T)1 / ((T)1 + xv))
AD_UNARY_OP(ad_sin,   Math<T>::sin_(xv),   Math<T>::cos_(xv))
AD_UNARY_OP(ad_cos,   Math<T>::cos_(xv),   -Math<T>::sin_(xv))
AD_UNARY_OP(ad_tan,   Math<T>::tan_(xv),   (T)1 + v * v)
AD_UNARY_OP(ad_asin,  Math<T>::asin_(xv),  (T)1 / Math<T>::sqrt_((T)1 - xv * xv))
AD_UNARY_OP(ad_acos,  Math<T>::acos_(xv),  (T)-1 / Math<T>::sqrt_((T)1 - xv * xv))
AD_UNARY_OP(ad_atan,  Math<T>::atan_(xv),  (T)1 / ((T)1 + xv * xv))
AD_UNARY_OP(ad_sinh,  Math<T>::sinh_(xv),  Math<T>::cosh_(xv))
AD_UNARY_OP(ad_cosh,  Math<T>::cosh_(xv),  Math<T>::sinh_(xv))
AD_UNARY_OP(ad_tanh,  Math<T>::tanh_(xv),  (T)1 - v * v)
AD_UNARY_OP(ad_erf,   Math<T>::erf_(xv),   Math<T>::inv_sqrt_pi_2() * Math<T>::exp_(-xv * xv))
AD_UNARY_OP(ad_erfc,  Math<T>::erfc_(xv),  -Math<T>::inv_sqrt_pi_2() * Math<T>::exp_(-xv * xv))
AD_UNARY_OP(ad_fabs,  Math<T>::abs_(xv),   (xv > (T)0) ? (T)1 : ((xv < (T)0) ? (T)-1 : (T)0))

// Zero-derivative piecewise-constant ops
template <typename T> __device__ __forceinline__ Dual<T> ad_floor(const Dual<T>& x) { return Dual<T>(Math<T>::floor_(x.val), (T)0); }
template <typename T> __device__ __forceinline__ RevVar<T> ad_floor(const RevVar<T>& x) { return RevVar<T>(Math<T>::floor_(x.val), -1, nullptr); }
template <typename T> __device__ __forceinline__ Dual<T> ad_ceil(const Dual<T>& x) { return Dual<T>(Math<T>::ceil_(x.val), (T)0); }
template <typename T> __device__ __forceinline__ RevVar<T> ad_ceil(const RevVar<T>& x) { return RevVar<T>(Math<T>::ceil_(x.val), -1, nullptr); }
template <typename T> __device__ __forceinline__ Dual<T> ad_trunc(const Dual<T>& x) { return Dual<T>(Math<T>::trunc_(x.val), (T)0); }
template <typename T> __device__ __forceinline__ RevVar<T> ad_trunc(const RevVar<T>& x) { return RevVar<T>(Math<T>::trunc_(x.val), -1, nullptr); }
template <typename T> __device__ __forceinline__ Dual<T> ad_round(const Dual<T>& x) { return Dual<T>(Math<T>::round_(x.val), (T)0); }
template <typename T> __device__ __forceinline__ RevVar<T> ad_round(const RevVar<T>& x) { return RevVar<T>(Math<T>::round_(x.val), -1, nullptr); }

// pow(x, y): safe at x == 0 or y == 0
template <typename T>
__device__ __forceinline__ Dual<T> ad_pow(const Dual<T>& x, const Dual<T>& y) {
    T v = Math<T>::pow_(x.val, y.val);
    T dx = (y.val == (T)0 || x.val == (T)0) ? (T)0 : y.val * Math<T>::pow_(x.val, y.val - (T)1);
    T dy = (x.val > (T)0) ? (v * Math<T>::log_(x.val)) : (T)0;
    return Dual<T>(v, x.d * dx + y.d * dy);
}
template <typename T, typename S>
__device__ __forceinline__ Dual<T> ad_pow(const Dual<T>& x, S ys) {
    T y = (T)ys;
    T v = Math<T>::pow_(x.val, y);
    T dx = (y == (T)0 || x.val == (T)0) ? (T)0 : y * Math<T>::pow_(x.val, y - (T)1);
    return Dual<T>(v, x.d * dx);
}
template <typename T, typename S>
__device__ __forceinline__ Dual<T> ad_pow(S xs, const Dual<T>& y) {
    T x = (T)xs;
    T v = Math<T>::pow_(x, y.val);
    T dy = (x > (T)0) ? (v * Math<T>::log_(x)) : (T)0;
    return Dual<T>(v, y.d * dy);
}

template <typename T>
__device__ __forceinline__ RevVar<T> ad_pow(const RevVar<T>& x, const RevVar<T>& y) {
    RevTape<T>* t = x.tape ? x.tape : y.tape;
    T v = Math<T>::pow_(x.val, y.val);
    if (!t || (x.idx < 0 && y.idx < 0)) return RevVar<T>(v, -1, nullptr);
    T dx = (x.idx >= 0 && y.val != (T)0 && x.val != (T)0) ? y.val * Math<T>::pow_(x.val, y.val - (T)1) : (T)0;
    T dy = (y.idx >= 0 && x.val > (T)0) ? (v * Math<T>::log_(x.val)) : (T)0;
    return RevVar<T>(v, t->push_binary(x.idx, y.idx, dx, dy), t);
}
template <typename T, typename S>
__device__ __forceinline__ RevVar<T> ad_pow(const RevVar<T>& x, S ys) {
    T y = (T)ys;
    T v = Math<T>::pow_(x.val, y);
    if (x.idx < 0 || !x.tape) return RevVar<T>(v, -1, nullptr);
    T dx = (y == (T)0 || x.val == (T)0) ? (T)0 : y * Math<T>::pow_(x.val, y - (T)1);
    return RevVar<T>(v, x.tape->push_unary(x.idx, dx), x.tape);
}
template <typename T, typename S>
__device__ __forceinline__ RevVar<T> ad_pow(S xs, const RevVar<T>& y) {
    T x = (T)xs;
    T v = Math<T>::pow_(x, y.val);
    if (y.idx < 0 || !y.tape) return RevVar<T>(v, -1, nullptr);
    T dy = (x > (T)0) ? (v * Math<T>::log_(x)) : (T)0;
    return RevVar<T>(v, y.tape->push_unary(y.idx, dy), y.tape);
}

// atan2(y, x)
template <typename T>
__device__ __forceinline__ Dual<T> ad_atan2(const Dual<T>& y, const Dual<T>& x) {
    T r2 = x.val * x.val + y.val * y.val;
    T v = Math<T>::atan2_(y.val, x.val);
    if (r2 == (T)0) return Dual<T>(v, (T)0);
    return Dual<T>(v, (x.val * y.d - y.val * x.d) / r2);
}
template <typename T>
__device__ __forceinline__ RevVar<T> ad_atan2(const RevVar<T>& y, const RevVar<T>& x) {
    RevTape<T>* t = y.tape ? y.tape : x.tape;
    T v = Math<T>::atan2_(y.val, x.val);
    T r2 = x.val * x.val + y.val * y.val;
    if (!t || r2 == (T)0 || (y.idx < 0 && x.idx < 0)) return RevVar<T>(v, -1, nullptr);
    return RevVar<T>(v, t->push_binary(y.idx, x.idx, x.val / r2, -y.val / r2), t);
}

// fmax / fmin (tie-breaking consistent with CUDA fmax/fmin: choose a when a >= b)
template <typename T> __device__ __forceinline__ Dual<T> ad_fmax(const Dual<T>& a, const Dual<T>& b) { return (a.val >= b.val) ? a : b; }
template <typename T, typename S> __device__ __forceinline__ Dual<T> ad_fmax(const Dual<T>& a, S b) { return (a.val >= (T)b) ? a : Dual<T>((T)b); }
template <typename T, typename S> __device__ __forceinline__ Dual<T> ad_fmax(S a, const Dual<T>& b) { return ((T)a >= b.val) ? Dual<T>((T)a) : b; }

template <typename T> __device__ __forceinline__ Dual<T> ad_fmin(const Dual<T>& a, const Dual<T>& b) { return (a.val <= b.val) ? a : b; }
template <typename T, typename S> __device__ __forceinline__ Dual<T> ad_fmin(const Dual<T>& a, S b) { return (a.val <= (T)b) ? a : Dual<T>((T)b); }
template <typename T, typename S> __device__ __forceinline__ Dual<T> ad_fmin(S a, const Dual<T>& b) { return ((T)a <= b.val) ? Dual<T>((T)a) : b; }

template <typename T> __device__ __forceinline__ RevVar<T> ad_fmax(const RevVar<T>& a, const RevVar<T>& b) { return (a.val >= b.val) ? a : b; }
template <typename T, typename S> __device__ __forceinline__ RevVar<T> ad_fmax(const RevVar<T>& a, S b) { return (a.val >= (T)b) ? a : RevVar<T>((T)b); }
template <typename T, typename S> __device__ __forceinline__ RevVar<T> ad_fmax(S a, const RevVar<T>& b) { return ((T)a >= b.val) ? RevVar<T>((T)a) : b; }

template <typename T> __device__ __forceinline__ RevVar<T> ad_fmin(const RevVar<T>& a, const RevVar<T>& b) { return (a.val <= b.val) ? a : b; }
template <typename T, typename S> __device__ __forceinline__ RevVar<T> ad_fmin(const RevVar<T>& a, S b) { return (a.val <= (T)b) ? a : RevVar<T>((T)b); }
template <typename T, typename S> __device__ __forceinline__ RevVar<T> ad_fmin(S a, const RevVar<T>& b) { return ((T)a <= b.val) ? RevVar<T>((T)a) : b; }

template <typename T> __device__ __forceinline__ Dual<T> ad_fma(const Dual<T>& a, const Dual<T>& b, const Dual<T>& c) { return a * b + c; }
template <typename T> __device__ __forceinline__ RevVar<T> ad_fma(const RevVar<T>& a, const RevVar<T>& b, const RevVar<T>& c) { return a * b + c; }

template <typename T> __device__ __forceinline__ Dual<T> ad_copysign(const Dual<T>& a, const Dual<T>& b) {
    T s = (b.val < (T)0) ? (T)-1 : (T)1;
    return ad_fabs(a) * s;
}
template <typename T> __device__ __forceinline__ RevVar<T> ad_copysign(const RevVar<T>& a, const RevVar<T>& b) {
    T s = (b.val < (T)0) ? (T)-1 : (T)1;
    return ad_fabs(a) * s;
}

// Scalar pass-throughs so unqualified calls work for both plain scalars and Dual/RevVar
__device__ __forceinline__ float ad_sqrt(float x) { return sqrtf(x); }
__device__ __forceinline__ double ad_sqrt(double x) { return sqrt(x); }
__device__ __forceinline__ float ad_rsqrt(float x) { return rsqrtf(x); }
__device__ __forceinline__ double ad_rsqrt(double x) { return rsqrt(x); }
__device__ __forceinline__ float ad_cbrt(float x) { return cbrtf(x); }
__device__ __forceinline__ double ad_cbrt(double x) { return cbrt(x); }
__device__ __forceinline__ float ad_exp(float x) { return expf(x); }
__device__ __forceinline__ double ad_exp(double x) { return exp(x); }
__device__ __forceinline__ float ad_exp2(float x) { return exp2f(x); }
__device__ __forceinline__ double ad_exp2(double x) { return exp2(x); }
__device__ __forceinline__ float ad_expm1(float x) { return expm1f(x); }
__device__ __forceinline__ double ad_expm1(double x) { return expm1(x); }
__device__ __forceinline__ float ad_log(float x) { return logf(x); }
__device__ __forceinline__ double ad_log(double x) { return log(x); }
__device__ __forceinline__ float ad_log10(float x) { return log10f(x); }
__device__ __forceinline__ double ad_log10(double x) { return log10(x); }
__device__ __forceinline__ float ad_log2(float x) { return log2f(x); }
__device__ __forceinline__ double ad_log2(double x) { return log2(x); }
__device__ __forceinline__ float ad_log1p(float x) { return log1pf(x); }
__device__ __forceinline__ double ad_log1p(double x) { return log1p(x); }
__device__ __forceinline__ float ad_pow(float x, float y) { return powf(x, y); }
__device__ __forceinline__ double ad_pow(double x, double y) { return pow(x, y); }
__device__ __forceinline__ float ad_sin(float x) { return sinf(x); }
__device__ __forceinline__ double ad_sin(double x) { return sin(x); }
__device__ __forceinline__ float ad_cos(float x) { return cosf(x); }
__device__ __forceinline__ double ad_cos(double x) { return cos(x); }
__device__ __forceinline__ float ad_tan(float x) { return tanf(x); }
__device__ __forceinline__ double ad_tan(double x) { return tan(x); }
__device__ __forceinline__ float ad_asin(float x) { return asinf(x); }
__device__ __forceinline__ double ad_asin(double x) { return asin(x); }
__device__ __forceinline__ float ad_acos(float x) { return acosf(x); }
__device__ __forceinline__ double ad_acos(double x) { return acos(x); }
__device__ __forceinline__ float ad_atan(float x) { return atanf(x); }
__device__ __forceinline__ double ad_atan(double x) { return atan(x); }
__device__ __forceinline__ float ad_atan2(float y, float x) { return atan2f(y, x); }
__device__ __forceinline__ double ad_atan2(double y, double x) { return atan2(y, x); }
__device__ __forceinline__ float ad_sinh(float x) { return sinhf(x); }
__device__ __forceinline__ double ad_sinh(double x) { return sinh(x); }
__device__ __forceinline__ float ad_cosh(float x) { return coshf(x); }
__device__ __forceinline__ double ad_cosh(double x) { return cosh(x); }
__device__ __forceinline__ float ad_tanh(float x) { return tanhf(x); }
__device__ __forceinline__ double ad_tanh(double x) { return tanh(x); }
__device__ __forceinline__ float ad_erf(float x) { return erff(x); }
__device__ __forceinline__ double ad_erf(double x) { return erf(x); }
__device__ __forceinline__ float ad_erfc(float x) { return erfcf(x); }
__device__ __forceinline__ double ad_erfc(double x) { return erfc(x); }
__device__ __forceinline__ float ad_fabs(float x) { return fabsf(x); }
__device__ __forceinline__ double ad_fabs(double x) { return fabs(x); }
__device__ __forceinline__ float ad_fmax(float a, float b) { return fmaxf(a, b); }
__device__ __forceinline__ double ad_fmax(double a, double b) { return fmax(a, b); }
__device__ __forceinline__ float ad_fmin(float a, float b) { return fminf(a, b); }
__device__ __forceinline__ double ad_fmin(double a, double b) { return fmin(a, b); }
__device__ __forceinline__ float ad_floor(float x) { return floorf(x); }
__device__ __forceinline__ double ad_floor(double x) { return floor(x); }
__device__ __forceinline__ float ad_ceil(float x) { return ceilf(x); }
__device__ __forceinline__ double ad_ceil(double x) { return ceil(x); }
__device__ __forceinline__ float ad_trunc(float x) { return truncf(x); }
__device__ __forceinline__ double ad_trunc(double x) { return trunc(x); }
__device__ __forceinline__ float ad_round(float x) { return roundf(x); }
__device__ __forceinline__ double ad_round(double x) { return round(x); }
__device__ __forceinline__ float ad_fma(float a, float b, float c) { return fmaf(a, b, c); }
__device__ __forceinline__ double ad_fma(double a, double b, double c) { return fma(a, b, c); }
__device__ __forceinline__ float ad_copysign(float a, float b) { return copysignf(a, b); }
__device__ __forceinline__ double ad_copysign(double a, double b) { return copysign(a, b); }

template <typename T> __device__ __forceinline__ bool ad_isnan(const Dual<T>& x) { return isnan(x.val); }
template <typename T> __device__ __forceinline__ bool ad_isnan(const RevVar<T>& x) { return isnan(x.val); }
__device__ __forceinline__ bool ad_isnan(float x) { return isnan(x); }
__device__ __forceinline__ bool ad_isnan(double x) { return isnan(x); }

template <typename T> __device__ __forceinline__ bool ad_isfinite(const Dual<T>& x) { return isfinite(x.val); }
template <typename T> __device__ __forceinline__ bool ad_isfinite(const RevVar<T>& x) { return isfinite(x.val); }
__device__ __forceinline__ bool ad_isfinite(float x) { return isfinite(x); }
__device__ __forceinline__ bool ad_isfinite(double x) { return isfinite(x); }

} // namespace ad

// Optional macro redirection block (define AD_REDIRECT_MATH before including kernel body)
#ifdef AD_REDIRECT_MATH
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
// glibc_flt32.cuh wrappers used by ntiedtke.cu & terrain_drag.cu:
#define glibc_expf(x)    ad::ad_exp(x)
#define glibc_logf(x)    ad::ad_log(x)
#define glibc_powf(x, y) ad::ad_pow(x, y)
#define gf_expf(x)       ad::ad_exp(x)
#define gf_logf(x)       ad::ad_log(x)
#define gf_powf(x, y)    ad::ad_pow(x, y)
#endif

#endif // AD_REV_GPU_CUH
