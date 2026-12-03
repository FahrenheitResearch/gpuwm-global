# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Self-contained NVRTC operator-overloading AD for GSL orographic drag (``gwdo_gsl_column``).

Differentiates the installed gpuwm engine's ``gwdo_gsl_column`` (its own terrain_drag.cu) source
via the shipped ``ad_dual_rev.cuh`` header (``ad::Dual<T>`` / ``ad::RevVar<T>``) for both
float32 and float64:
  - Unmodified forward (``gwdo_gsl_fwd``): calls ``gpuwm.core.terrain_drag.launch_gwdo_gsl`` (0 B diff)
  - FP64 forward (``gwdo_gsl_fwd_fp64``): double-precision evaluation for T2 Taylor slope-2
  - Tangent-linear (``gwdo_gsl_tlm``): ``Dual<float>`` / ``Dual<double>`` exact JVP
  - Reverse-mode adjoint (``gwdo_gsl_adj``): ``RevVar<float>`` / ``RevVar<double>`` exact VJP

Compiles cleanly via pure CuPy NVRTC (zero ``nvcc`` or external packages required).
"""
from __future__ import annotations

import pathlib
import re
from functools import lru_cache
from typing import Any

import cupy as cp
import numpy as np

from gpuwm.core import kernels as _gwk
from gpuwm.core import terrain_drag as _td

from ._tempo_edmf_compile import compile_cuda_module, gpuwm_kernels_dir

GSL_IN_KEYS = (
    "u", "v", "t", "qv", "p", "p_interface", "pi", "z", "dz",
    "var", "oc1", "oa4", "ol4", "varss", "oc1ss", "oa4ss", "ol4ss",
    "hpbl", "du", "dv",
)

GSL_ACTIVE_KEYS = (
    "u", "v", "t", "qv", "p", "p_interface", "pi", "z", "dz", "hpbl", "du", "dv",
)


def _extract_gwdo_gsl_body() -> str:
    td_path = pathlib.Path(_gwk.__file__).resolve().parent / "terrain_drag.cu"
    text = td_path.read_text(encoding="utf-8")
    m = re.search(r"void\s+gwdo_gsl_column\s*\([^)]*\)\s*\{", text, flags=re.DOTALL)
    if not m:
        raise RuntimeError("Could not locate gwdo_gsl_column in terrain_drag.cu")
    start = m.end()
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start : i - 1]


def _transform_body_to_template(body: str) -> str:
    body = re.sub(
        r"int\s+col\s*=\s*blockIdx\.x\s*\*\s*blockDim\.x\s*\+\s*threadIdx\.x;\s*"
        r"int\s+st\s*=\s*ny\s*\*\s*nx;\s*"
        r"if\s*\(col\s*>=\s*st\s*\|\|\s*nz\s*>\s*TD_KMAX\)\s*return;",
        "",
        body,
        count=1,
    )
    body = re.sub(
        r"const\s+real\s+rstoch\s*=\s*rstoch_pattern\s*!=\s*nullptr\s*\?\s*rstoch_pattern\[col\]\s*:\s*0\.0f;",
        "const Real rstoch = Real((T)0.0);",
        body,
    )
    body = re.sub(
        r"if\s*\(dtau\s*!=\s*nullptr\)\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}",
        "",
        body,
        flags=re.DOTALL,
    )
    body = re.sub(
        r"if\s*\(dsfc\s*!=\s*nullptr\)\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}",
        "",
        body,
        flags=re.DOTALL,
    )
    body = body.replace(
        "du[q] = du[q] + dudt * ca + dvdt * sa;",
        "out_du.put(q, du_r.get(q, k - 1) + dudt * ca + dvdt * sa);",
    )
    body = body.replace(
        "dv[q] = dv[q] - dudt * sa + dvdt * ca;",
        "out_dv.put(q, dv_r.get(q, k - 1) - dudt * sa + dvdt * ca);",
    )
    body = body.replace("#define U1(k) (u[Q(k)] * ca - v[Q(k)] * sa)", "#define U1(k) (u_r.get(Q(k), (k)-1) * ca - v_r.get(Q(k), (k)-1) * sa)")
    body = body.replace("#define V1(k) (u[Q(k)] * sa + v[Q(k)] * ca)", "#define V1(k) (u_r.get(Q(k), (k)-1) * sa + v_r.get(Q(k), (k)-1) * ca)")
    body = body.replace("#define VTJ(k) (t[Q(k)] * (1.0f + fv * qv[Q(k)]))", "#define VTJ(k) (t_r.get(Q(k), (k)-1) * ((T)1.0 + fv * qv_r.get(Q(k), (k)-1)))")
    body = body.replace("#define RO(k) (1.0f / rd * p[Q(k)] / VTJ(k))", "#define RO(k) ((T)1.0 / rd * p_r.get(Q(k), (k)-1) / VTJ(k))")
    body = body.replace("#define VTK(k) (VTJ(k) / pi[Q(k)])", "#define VTK(k) (VTJ(k) / pi_r.get(Q(k), (k)-1))")
    body = body.replace("#define PRSI(k) (p_interface[(size_t)((k) - 1) * st + col])", "#define PRSI(k) (pi_int_r.get((size_t)((k) - 1) * st + col, (k)-1))")
    body = body.replace("#define PRSL(k) (p[Q(k)])", "#define PRSL(k) (p_r.get(Q(k), (k)-1))")
    body = body.replace("#define ZL(k) (z[Q(k)])", "#define ZL(k) (z_r.get(Q(k), (k)-1))")

    body = re.sub(r"\b(dz|t|pi|qv)\[Q\(([^)]+)\)\]", r"\1_r.get(Q(\2), (\2)-1)", body)
    body = body.replace("dz[q]", "dz_r.get(q, k - 1)")
    body = body.replace("var[col]", "var_v")
    body = body.replace("varss[col]", "varss_v")
    body = body.replace("oc1[col]", "oc1_v")
    body = body.replace("oc1ss[col]", "oc1ss_v")
    body = body.replace("hpbl[col]", "hpbl_v")
    body = body.replace("oa4[(size_t)m * st + col]", "oa4_r.get((size_t)m * st + col, m)")
    body = body.replace("ol4[(size_t)m * st + col]", "ol4_r.get((size_t)m * st + col, m)")
    body = body.replace("oa4ss[(size_t)m * st + col]", "oa4ss_r.get((size_t)m * st + col, m)")
    body = body.replace("ol4ss[(size_t)m * st + col]", "ol4ss_r.get((size_t)m * st + col, m)")
    body = body.replace("cosa[col]", "Real(cosa[col])")
    body = body.replace("sina[col]", "Real(sina[col])")

    body = re.sub(r"\breal\b", "Real", body)
    body = body.replace("(Real)mdir", "Real((T)mdir)")
    body = body.replace("(Real)(1 - 2 * ((nwd - 1) / 4))", "Real((T)(1 - 2 * ((nwd - 1) / 4)))")
    body = body.replace("(Real)(kblk - kts)", "Real((T)(kblk - kts))")
    body = body.replace(
        "Real dus[4] = {0.0f, 0.0f, 0.0f, 0.0f}, dvs[4] = {0.0f, 0.0f, 0.0f, 0.0f};",
        "Real dus[4] = {Real((T)0), Real((T)0), Real((T)0), Real((T)0)}, dvs[4] = {Real((T)0), Real((T)0), Real((T)0), Real((T)0)};",
    )
    body = body.replace("td_max(", "gsl_ad_fmax(")
    body = body.replace("td_min(", "gsl_ad_fmin(")
    body = body.replace("gfk_pow(", "gsl_ad_pow(")
    body = body.replace("gfk_exp(", "gsl_ad_exp(")
    body = body.replace("glibc_sinf(", "gsl_ad_sin(")
    body = body.replace("sqrtf(", "gsl_ad_sqrt(")
    body = body.replace("fabsf(", "gsl_ad_fabs(")
    body = body.replace(
        "Real wdir = td_atan2f(ubar, vbar) + pi_c;",
        "T wdir = atan2(ad::ad_val(ubar), ad::ad_val(vbar)) + ad::ad_val(pi_c);",
    )
    body = body.replace("td_nint(fdir * wdir)", "gsl_ad_nint(ad::ad_val(fdir) * wdir)")
    body = body.replace("if (s != 0.0f)", "if (ad::ad_val(s) != (T)0.0)")
    body = re.sub(r"([?:])\s*0\.0f\b", r"\1 Real((T)0.0)", body)
    body = re.sub(r"([?:])\s*1\.0f\b", r"\1 Real((T)1.0)", body)
    return body


def _build_cuda_source() -> str:
    body = _transform_body_to_template(_extract_gwdo_gsl_body())
    kdir = gpuwm_kernels_dir()
    glibc32 = (kdir / "glibc_flt32.cuh").read_text(encoding="utf-8")
    glibc_trig = (kdir / "glibc_trig_flt32.cuh").read_text(encoding="utf-8")
    return (
        '#include "ad_dual_rev.cuh"\n'
        + glibc32
        + "\n"
        + glibc_trig
        + "\n"
        + r"""
#define TD_KMAX 64

namespace gsl_ad {

template <typename Real> struct ScalarOf { using type = Real; };
template <typename T> struct ScalarOf<ad::Dual<T>> { using type = T; };
template <typename T> struct ScalarOf<ad::RevVar<T>> { using type = T; };

// Column reader & output writer adapters built on ad::Dual<T> and ad::RevVar<T>
template <typename Real> struct ColReader;
template <> struct ColReader<float>  { const float* v;  __device__ __forceinline__ float  get(size_t q, int) const { return v[q]; } };
template <> struct ColReader<double> { const double* v; __device__ __forceinline__ double get(size_t q, int) const { return v[q]; } };
template <typename T> struct ColReader<ad::Dual<T>> {
    const T* v; const T* d;
    __device__ __forceinline__ ad::Dual<T> get(size_t q, int) const {
        return ad::Dual<T>(v[q], d ? d[q] : (T)0);
    }
};
template <typename T> struct ColReader<ad::RevVar<T>> {
    const T* v; ad::RevTape<T>* tape; int arr_id;
    __device__ __forceinline__ ad::RevVar<T> get(size_t q, int) const {
        return tape->input((uint32_t)arr_id, (uint64_t)q, v[q]);
    }
};

template <typename Real> struct OutWriter;
template <> struct OutWriter<float>  { float* v;  __device__ __forceinline__ void put(size_t q, float x) const { if (v) v[q] = x; } };
template <> struct OutWriter<double> { double* v; __device__ __forceinline__ void put(size_t q, double x) const { if (v) v[q] = x; } };
template <typename T> struct OutWriter<ad::Dual<T>> {
    T* dptr;
    __device__ __forceinline__ void put(size_t q, const ad::Dual<T>& x) const { if (dptr) dptr[q] = x.d; }
};
template <typename T> struct OutWriter<ad::RevVar<T>> {
    const T* bar; ad::RevTape<T>* tape;
    __device__ __forceinline__ void put(size_t q, const ad::RevVar<T>& x) const {
        if (bar && x.idx != ad::AD_NONE) tape->seed(x.idx, bar[q]);
    }
};

__device__ __forceinline__ int gsl_ad_nint(float x)  { return (x >= 0.0f) ? (int)(x + 0.5f) : (int)(x - 0.5f); }
__device__ __forceinline__ int gsl_ad_nint(double x) { return (x >= 0.0)  ? (int)(x + 0.5)  : (int)(x - 0.5); }

// Identical primal & derivative math helpers across scalar, Dual<T>, and RevVar<T>
__device__ __forceinline__ float  gsl_ad_sqrt(float x)  { return ::sqrtf(x); }
__device__ __forceinline__ double gsl_ad_sqrt(double x) { return ::sqrt(x); }
template <typename T> __device__ __forceinline__ ad::Dual<T>   gsl_ad_sqrt(const ad::Dual<T>& x)   { return ad::sqrt(x); }
template <typename T> __device__ __forceinline__ ad::RevVar<T> gsl_ad_sqrt(const ad::RevVar<T>& x) { return ad::sqrt(x); }

__device__ __forceinline__ float  gsl_ad_exp(float x)  { return ::gfk_exp(x); }
__device__ __forceinline__ double gsl_ad_exp(double x) { return ::exp(x); }
template <typename T> __device__ __forceinline__ ad::Dual<T>   gsl_ad_exp(const ad::Dual<T>& x)   { return ad::exp(x); }
template <typename T> __device__ __forceinline__ ad::RevVar<T> gsl_ad_exp(const ad::RevVar<T>& x) { return ad::exp(x); }

__device__ __forceinline__ float  gsl_ad_sin(float x)  { return ::glibc_sinf(x); }
__device__ __forceinline__ double gsl_ad_sin(double x) { return ::sin(x); }
template <typename T> __device__ __forceinline__ ad::Dual<T>   gsl_ad_sin(const ad::Dual<T>& x)   { return ad::sin(x); }
template <typename T> __device__ __forceinline__ ad::RevVar<T> gsl_ad_sin(const ad::RevVar<T>& x) { return ad::sin(x); }

__device__ __forceinline__ float  gsl_ad_fabs(float x)  { return ::fabsf(x); }
__device__ __forceinline__ double gsl_ad_fabs(double x) { return ::fabs(x); }
template <typename T> __device__ __forceinline__ ad::Dual<T>   gsl_ad_fabs(const ad::Dual<T>& x)   { return ad::fabs(x); }
template <typename T> __device__ __forceinline__ ad::RevVar<T> gsl_ad_fabs(const ad::RevVar<T>& x) { return ad::fabs(x); }

__device__ __forceinline__ float  gsl_ad_pow(float x, float y)   { return ::gfk_pow(x, y); }
__device__ __forceinline__ double gsl_ad_pow(double x, double y) { return ::pow(x, y); }
__device__ __forceinline__ double gsl_ad_pow(double x, float y)  { return ::pow(x, (double)y); }
__device__ __forceinline__ double gsl_ad_pow(float x, double y)  { return ::pow((double)x, y); }
template <typename A, typename B>
__device__ __forceinline__ auto gsl_ad_pow(const A& a, const B& b) -> decltype(ad::pow(a, b)) {
    return ad::pow(a, b);
}

__device__ __forceinline__ float  gsl_ad_fmax(float a, float b)   { return (a >= b) ? a : b; }
__device__ __forceinline__ double gsl_ad_fmax(double a, double b) { return (a >= b) ? a : b; }
__device__ __forceinline__ double gsl_ad_fmax(double a, float b)  { return (a >= (double)b) ? a : (double)b; }
__device__ __forceinline__ double gsl_ad_fmax(float a, double b)  { return ((double)a >= b) ? (double)a : b; }
template <typename T> __device__ __forceinline__ ad::Dual<T> gsl_ad_fmax(const ad::Dual<T>& a, const ad::Dual<T>& b) { return (a.v >= b.v) ? a : b; }
template <typename T, typename U, typename = typename ad::enable_if<ad::is_arith<U>::value>::type>
__device__ __forceinline__ ad::Dual<T> gsl_ad_fmax(const ad::Dual<T>& a, U b) { return (a.v >= (T)b) ? a : ad::Dual<T>((T)b); }
template <typename T, typename U, typename = typename ad::enable_if<ad::is_arith<U>::value>::type>
__device__ __forceinline__ ad::Dual<T> gsl_ad_fmax(U a, const ad::Dual<T>& b) { return ((T)a >= b.v) ? ad::Dual<T>((T)a) : b; }
template <typename T> __device__ __forceinline__ ad::RevVar<T> gsl_ad_fmax(const ad::RevVar<T>& a, const ad::RevVar<T>& b) { return (a.v >= b.v) ? a : b; }
template <typename T, typename U, typename = typename ad::enable_if<ad::is_arith<U>::value>::type>
__device__ __forceinline__ ad::RevVar<T> gsl_ad_fmax(const ad::RevVar<T>& a, U b) { return (a.v >= (T)b) ? a : ad::RevVar<T>((T)b); }
template <typename T, typename U, typename = typename ad::enable_if<ad::is_arith<U>::value>::type>
__device__ __forceinline__ ad::RevVar<T> gsl_ad_fmax(U a, const ad::RevVar<T>& b) { return ((T)a >= b.v) ? ad::RevVar<T>((T)a) : b; }

__device__ __forceinline__ float  gsl_ad_fmin(float a, float b)   { return (a <= b) ? a : b; }
__device__ __forceinline__ double gsl_ad_fmin(double a, double b) { return (a <= b) ? a : b; }
__device__ __forceinline__ double gsl_ad_fmin(double a, float b)  { return (a <= (double)b) ? a : (double)b; }
__device__ __forceinline__ double gsl_ad_fmin(float a, double b)  { return ((double)a <= b) ? (double)a : b; }
template <typename T> __device__ __forceinline__ ad::Dual<T> gsl_ad_fmin(const ad::Dual<T>& a, const ad::Dual<T>& b) { return (a.v <= b.v) ? a : b; }
template <typename T, typename U, typename = typename ad::enable_if<ad::is_arith<U>::value>::type>
__device__ __forceinline__ ad::Dual<T> gsl_ad_fmin(const ad::Dual<T>& a, U b) { return (a.v <= (T)b) ? a : ad::Dual<T>((T)b); }
template <typename T, typename U, typename = typename ad::enable_if<ad::is_arith<U>::value>::type>
__device__ __forceinline__ ad::Dual<T> gsl_ad_fmin(U a, const ad::Dual<T>& b) { return ((T)a <= b.v) ? ad::Dual<T>((T)a) : b; }
template <typename T> __device__ __forceinline__ ad::RevVar<T> gsl_ad_fmin(const ad::RevVar<T>& a, const ad::RevVar<T>& b) { return (a.v <= b.v) ? a : b; }
template <typename T, typename U, typename = typename ad::enable_if<ad::is_arith<U>::value>::type>
__device__ __forceinline__ ad::RevVar<T> gsl_ad_fmin(const ad::RevVar<T>& a, U b) { return (a.v <= (T)b) ? a : ad::RevVar<T>((T)b); }
template <typename T, typename U, typename = typename ad::enable_if<ad::is_arith<U>::value>::type>
__device__ __forceinline__ ad::RevVar<T> gsl_ad_fmin(U a, const ad::RevVar<T>& b) { return ((T)a <= b.v) ? ad::RevVar<T>((T)a) : b; }

template <typename Real>
__device__ void gwdo_gsl_core(
    ColReader<Real> u_r, ColReader<Real> v_r, ColReader<Real> t_r,
    ColReader<Real> qv_r, ColReader<Real> p_r, ColReader<Real> pi_int_r,
    ColReader<Real> pi_r, ColReader<Real> z_r, ColReader<Real> dz_r,
    Real var_v, Real oc1_v, ColReader<Real> oa4_r, ColReader<Real> ol4_r,
    Real varss_v, Real oc1ss_v, ColReader<Real> oa4ss_r, ColReader<Real> ol4ss_r,
    Real hpbl_v, ColReader<Real> du_r, ColReader<Real> dv_r,
    const typename ScalarOf<Real>::type* sina,
    const typename ScalarOf<Real>::type* cosa,
    const typename ScalarOf<Real>::type* xland,
    const typename ScalarOf<Real>::type* br,
    const int* kpbl,
    OutWriter<Real> out_du, OutWriter<Real> out_dv,
    Real dxmeter, Real deltim, Real g, Real cp, Real rd, Real fv, Real pi_c,
    int kpblmax, int nz, int ny, int nx, int col, int st)
{
    using T = typename ScalarOf<Real>::type;
""" + body + r"""
}

template <typename T>
__device__ void gwdo_gsl_fwd_impl(
    const T* const* in_ptrs, const T* sina, const T* cosa, const T* xland, const T* br, const int* kpbl,
    T* du_out, T* dv_out,
    T dxmeter, T deltim, T g, T cp, T rd, T fv, T pi_c,
    int kpblmax, int nz, int ny, int nx, int col0, int count)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int col = col0 + local;
    int st = ny * nx;
    if (col >= st || nz > TD_KMAX) return;
    auto mk = [&](int i) { return ColReader<T>{in_ptrs[i]}; };
    gwdo_gsl_core<T>(
        mk(0), mk(1), mk(2), mk(3), mk(4), mk(5), mk(6), mk(7), mk(8),
        in_ptrs[9][col], in_ptrs[10][col], mk(11), mk(12),
        in_ptrs[13][col], in_ptrs[14][col], mk(15), mk(16),
        in_ptrs[17][col], mk(18), mk(19),
        sina, cosa, xland, br, kpbl,
        OutWriter<T>{du_out}, OutWriter<T>{dv_out},
        dxmeter, deltim, g, cp, rd, fv, pi_c, kpblmax, nz, ny, nx, col, st);
}

template <typename T>
__device__ void gwdo_gsl_tlm_impl(
    const T* const* in_ptrs, const T* const* din_ptrs,
    const T* sina, const T* cosa, const T* xland, const T* br, const int* kpbl,
    T* d_du_out, T* d_dv_out,
    T dxmeter, T deltim, T g, T cp, T rd, T fv, T pi_c,
    int kpblmax, int nz, int ny, int nx, int col0, int count)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int col = col0 + local;
    int st = ny * nx;
    if (col >= st || nz > TD_KMAX) return;
    using Real = ad::Dual<T>;
    auto mk = [&](int i) { return ColReader<Real>{in_ptrs[i], din_ptrs[i]}; };
    auto rd1 = [&](int i) { return Real(in_ptrs[i][col], din_ptrs[i] ? din_ptrs[i][col] : (T)0); };
    gwdo_gsl_core<Real>(
        mk(0), mk(1), mk(2), mk(3), mk(4), mk(5), mk(6), mk(7), mk(8),
        rd1(9), rd1(10), mk(11), mk(12),
        rd1(13), rd1(14), mk(15), mk(16),
        rd1(17), mk(18), mk(19),
        sina, cosa, xland, br, kpbl,
        OutWriter<Real>{d_du_out}, OutWriter<Real>{d_dv_out},
        Real(dxmeter), Real(deltim), Real(g), Real(cp), Real(rd), Real(fv), Real(pi_c),
        kpblmax, nz, ny, nx, col, st);
}

template <typename T>
__device__ void gwdo_gsl_adj_impl(
    const T* const* in_ptrs, const T* du_bar, const T* dv_bar, T* const* ib_ptrs,
    const T* sina, const T* cosa, const T* xland, const T* br, const int* kpbl,
    T dxmeter, T deltim, T g, T cp, T rd, T fv, T pi_c,
    int kpblmax, int nz, int ny, int nx, int col0, int count,
    ad::RevNode<T>* base_nodes, T* base_adj, size_t max_threads, uint32_t max_nodes,
    int* ovf, uint32_t* peak)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int col = col0 + local;
    int st = ny * nx;
    if (col >= st || nz > TD_KMAX) return;
    using Real = ad::RevVar<T>;
    ad::RevTape<T> tape(base_nodes, base_adj, (size_t)local, max_threads, max_nodes, ovf, nullptr, peak);
    T* g_in[20];
    for (int i = 0; i < 20; ++i) g_in[i] = ib_ptrs[i];
    ad::RevSweepGuard<T> guard{&tape, g_in, false, false};

    auto mk = [&](int i) { return ColReader<Real>{in_ptrs[i], &tape, i}; };
    auto rd1 = [&](int i) { return tape.input((uint32_t)i, (uint64_t)col, in_ptrs[i][col]); };

    gwdo_gsl_core<Real>(
        mk(0), mk(1), mk(2), mk(3), mk(4), mk(5), mk(6), mk(7), mk(8),
        rd1(9), rd1(10), mk(11), mk(12),
        rd1(13), rd1(14), mk(15), mk(16),
        rd1(17), mk(18), mk(19),
        sina, cosa, xland, br, kpbl,
        OutWriter<Real>{du_bar, &tape}, OutWriter<Real>{dv_bar, &tape},
        Real(dxmeter), Real(deltim), Real(g), Real(cp), Real(rd), Real(fv), Real(pi_c),
        kpblmax, nz, ny, nx, col, st);
}

} // namespace gsl_ad

extern "C" {
__global__ void gwdo_gsl_fwd_f32(
    const float* const* in_ptrs, const float* sina, const float* cosa, const float* xland, const float* br, const int* kpbl,
    float* du_out, float* dv_out,
    float dxmeter, float deltim, float g, float cp, float rd, float fv, float pi_c,
    int kpblmax, int nz, int ny, int nx, int col0, int count) {
    gsl_ad::gwdo_gsl_fwd_impl<float>(in_ptrs, sina, cosa, xland, br, kpbl, du_out, dv_out,
        dxmeter, deltim, g, cp, rd, fv, pi_c, kpblmax, nz, ny, nx, col0, count);
}
__global__ void gwdo_gsl_fwd_f64(
    const double* const* in_ptrs, const double* sina, const double* cosa, const double* xland, const double* br, const int* kpbl,
    double* du_out, double* dv_out,
    double dxmeter, double deltim, double g, double cp, double rd, double fv, double pi_c,
    int kpblmax, int nz, int ny, int nx, int col0, int count) {
    gsl_ad::gwdo_gsl_fwd_impl<double>(in_ptrs, sina, cosa, xland, br, kpbl, du_out, dv_out,
        dxmeter, deltim, g, cp, rd, fv, pi_c, kpblmax, nz, ny, nx, col0, count);
}
__global__ void gwdo_gsl_tlm_f32(
    const float* const* in_ptrs, const float* const* din_ptrs,
    const float* sina, const float* cosa, const float* xland, const float* br, const int* kpbl,
    float* d_du_out, float* d_dv_out,
    float dxmeter, float deltim, float g, float cp, float rd, float fv, float pi_c,
    int kpblmax, int nz, int ny, int nx, int col0, int count) {
    gsl_ad::gwdo_gsl_tlm_impl<float>(in_ptrs, din_ptrs, sina, cosa, xland, br, kpbl, d_du_out, d_dv_out,
        dxmeter, deltim, g, cp, rd, fv, pi_c, kpblmax, nz, ny, nx, col0, count);
}
__global__ void gwdo_gsl_tlm_f64(
    const double* const* in_ptrs, const double* const* din_ptrs,
    const double* sina, const double* cosa, const double* xland, const double* br, const int* kpbl,
    double* d_du_out, double* d_dv_out,
    double dxmeter, double deltim, double g, double cp, double rd, double fv, double pi_c,
    int kpblmax, int nz, int ny, int nx, int col0, int count) {
    gsl_ad::gwdo_gsl_tlm_impl<double>(in_ptrs, din_ptrs, sina, cosa, xland, br, kpbl, d_du_out, d_dv_out,
        dxmeter, deltim, g, cp, rd, fv, pi_c, kpblmax, nz, ny, nx, col0, count);
}
__global__ void gwdo_gsl_adj_f32(
    const float* const* in_ptrs, const float* du_bar, const float* dv_bar, float* const* ib_ptrs,
    const float* sina, const float* cosa, const float* xland, const float* br, const int* kpbl,
    float dxmeter, float deltim, float g, float cp, float rd, float fv, float pi_c,
    int kpblmax, int nz, int ny, int nx, int col0, int count,
    ad::RevNode<float>* base_nodes, float* base_adj, size_t max_threads, uint32_t max_nodes,
    int* ovf, uint32_t* peak) {
    gsl_ad::gwdo_gsl_adj_impl<float>(in_ptrs, du_bar, dv_bar, ib_ptrs, sina, cosa, xland, br, kpbl,
        dxmeter, deltim, g, cp, rd, fv, pi_c, kpblmax, nz, ny, nx, col0, count,
        base_nodes, base_adj, max_threads, max_nodes, ovf, peak);
}
__global__ void gwdo_gsl_adj_f64(
    const double* const* in_ptrs, const double* du_bar, const double* dv_bar, double* const* ib_ptrs,
    const double* sina, const double* cosa, const double* xland, const double* br, const int* kpbl,
    double dxmeter, double deltim, double g, double cp, double rd, double fv, double pi_c,
    int kpblmax, int nz, int ny, int nx, int col0, int count,
    ad::RevNode<double>* base_nodes, double* base_adj, size_t max_threads, uint32_t max_nodes,
    int* ovf, uint32_t* peak) {
    gsl_ad::gwdo_gsl_adj_impl<double>(in_ptrs, du_bar, dv_bar, ib_ptrs, sina, cosa, xland, br, kpbl,
        dxmeter, deltim, g, cp, rd, fv, pi_c, kpblmax, nz, ny, nx, col0, count,
        base_nodes, base_adj, max_threads, max_nodes, ovf, peak);
}
}
"""
    )


@lru_cache(maxsize=1)
def _gsl_ad_module() -> cp.RawModule:
    return compile_cuda_module(
        "gwdo_gsl_ad",
        _build_cuda_source(),
        subdir="gsl",
        extra_flags=(),
        prefer_nvcc=False,
    )


def _ptr_table(arrs: list[cp.ndarray | None]) -> cp.ndarray:
    ptrs = [0 if a is None else int(a.data.ptr) for a in arrs]
    return cp.asarray(np.asarray(ptrs, dtype=np.uint64))


def _scalar_args(scalars: dict[str, Any], dtype):
    c = np.float64 if dtype == cp.float64 else np.float32
    return (
        c(scalars["dx"]), c(scalars["dt"]),
        c(float(_td._G)), c(float(_td._CP)), c(float(_td._R_D)),
        c(float(_td._EP_1)), c(float(_td._PI)),
        np.int32(scalars["kpblmax"]),
    )


def gwdo_gsl_fwd(inputs: dict[str, cp.ndarray], aux: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    du = cp.ascontiguousarray(inputs["du"], dtype=cp.float32).copy()
    dv = cp.ascontiguousarray(inputs["dv"], dtype=cp.float32).copy()
    atmo = {
        "u": inputs["u"], "v": inputs["v"], "temperature": inputs["t"], "qv": inputs["qv"],
        "pressure": inputs["p"], "p_interface": inputs["p_interface"],
        "exner": inputs["pi"], "z": inputs["z"], "dz": inputs["dz"],
    }
    ls = {"var": inputs["var"], "con": inputs["oc1"], "oa": [inputs["oa4"][m] for m in range(4)], "ol": [inputs["ol4"][m] for m in range(4)]}
    ss = {"var": inputs["varss"], "con": inputs["oc1ss"], "oa": [inputs["oa4ss"][m] for m in range(4)], "ol": [inputs["ol4ss"][m] for m in range(4)]}
    _td.launch_gwdo_gsl(
        atmo, du, dv, ls=ls, ss=ss,
        sina=aux["sina"], cosa=aux["cosa"], xland=aux["xland"],
        br=aux["br"], pblh=inputs["hpbl"], kpbl=aux["kpbl"],
        kpblmax=int(scalars["kpblmax"]), dx=float(scalars["dx"]), dt=float(scalars["dt"]),
    )
    return {"du": du, "dv": dv}


def gwdo_gsl_fwd_ad_fp32(inputs: dict[str, cp.ndarray], aux: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    mod = _gsl_ad_module()
    fn = mod.get_function("gwdo_gsl_fwd_f32")
    in_arrs = [cp.ascontiguousarray(inputs[k], dtype=cp.float32) for k in GSL_IN_KEYS]
    nz, ny, nx = in_arrs[0].shape
    st = ny * nx
    du_out = cp.empty((nz, ny, nx), dtype=cp.float32)
    dv_out = cp.empty((nz, ny, nx), dtype=cp.float32)
    in_ptrs = _ptr_table(in_arrs)
    sina = cp.ascontiguousarray(aux["sina"], dtype=cp.float32)
    cosa = cp.ascontiguousarray(aux["cosa"], dtype=cp.float32)
    xland = cp.ascontiguousarray(aux["xland"], dtype=cp.float32)
    br = cp.ascontiguousarray(aux["br"], dtype=cp.float32)
    kpbl = cp.ascontiguousarray(aux["kpbl"], dtype=cp.int32)
    sc = _scalar_args(scalars, cp.float32)
    fn(((st + 127) // 128,), (128,), (
        in_ptrs, sina, cosa, xland, br, kpbl, du_out, dv_out,
        *sc, np.int32(nz), np.int32(ny), np.int32(nx), np.int32(0), np.int32(st),
    ))
    return {"du": du_out, "dv": dv_out}


def gwdo_gsl_fwd_fp64(inputs: dict[str, cp.ndarray], aux: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    mod = _gsl_ad_module()
    fn = mod.get_function("gwdo_gsl_fwd_f64")
    in_arrs = [cp.ascontiguousarray(inputs[k], dtype=cp.float64) for k in GSL_IN_KEYS]
    nz, ny, nx = in_arrs[0].shape
    st = ny * nx
    du_out = cp.empty((nz, ny, nx), dtype=cp.float64)
    dv_out = cp.empty((nz, ny, nx), dtype=cp.float64)
    in_ptrs = _ptr_table(in_arrs)
    sina = cp.ascontiguousarray(aux["sina"], dtype=cp.float64)
    cosa = cp.ascontiguousarray(aux["cosa"], dtype=cp.float64)
    xland = cp.ascontiguousarray(aux["xland"], dtype=cp.float64)
    br = cp.ascontiguousarray(aux["br"], dtype=cp.float64)
    kpbl = cp.ascontiguousarray(aux["kpbl"], dtype=cp.int32)
    sc = _scalar_args(scalars, cp.float64)
    fn(((st + 127) // 128,), (128,), (
        in_ptrs, sina, cosa, xland, br, kpbl, du_out, dv_out,
        *sc, np.int32(nz), np.int32(ny), np.int32(nx), np.int32(0), np.int32(st),
    ))
    return {"du": du_out, "dv": dv_out}


def gwdo_gsl_tlm(
    inputs: dict[str, cp.ndarray],
    d_inputs: dict[str, cp.ndarray],
    aux: dict[str, cp.ndarray],
    scalars: dict[str, Any],
    *,
    dtype=cp.float32,
) -> dict[str, cp.ndarray]:
    mod = _gsl_ad_module()
    fn = mod.get_function("gwdo_gsl_tlm_f64" if dtype == cp.float64 else "gwdo_gsl_tlm_f32")
    in_arrs = [cp.ascontiguousarray(inputs[k], dtype=dtype) for k in GSL_IN_KEYS]
    din_arrs = [
        cp.ascontiguousarray(d_inputs[k], dtype=dtype) if (k in d_inputs and d_inputs[k] is not None) else None
        for k in GSL_IN_KEYS
    ]
    nz, ny, nx = in_arrs[0].shape
    st = ny * nx
    d_du = cp.zeros((nz, ny, nx), dtype=dtype)
    d_dv = cp.zeros((nz, ny, nx), dtype=dtype)
    in_ptrs = _ptr_table(in_arrs)
    din_ptrs = _ptr_table(din_arrs)
    sina = cp.ascontiguousarray(aux["sina"], dtype=dtype)
    cosa = cp.ascontiguousarray(aux["cosa"], dtype=dtype)
    xland = cp.ascontiguousarray(aux["xland"], dtype=dtype)
    br = cp.ascontiguousarray(aux["br"], dtype=dtype)
    kpbl = cp.ascontiguousarray(aux["kpbl"], dtype=cp.int32)
    sc = _scalar_args(scalars, dtype)
    fn(((st + 127) // 128,), (128,), (
        in_ptrs, din_ptrs, sina, cosa, xland, br, kpbl, d_du, d_dv,
        *sc, np.int32(nz), np.int32(ny), np.int32(nx), np.int32(0), np.int32(st),
    ))
    return {"du": d_du, "dv": d_dv}


def gwdo_gsl_adj(
    inputs: dict[str, cp.ndarray],
    out_bar: dict[str, cp.ndarray],
    aux: dict[str, cp.ndarray],
    scalars: dict[str, Any],
    *,
    dtype=cp.float32,
    chunk_cols: int = 8192,
    max_nodes: int = 12288,
) -> dict[str, cp.ndarray]:
    mod = _gsl_ad_module()
    fn = mod.get_function("gwdo_gsl_adj_f64" if dtype == cp.float64 else "gwdo_gsl_adj_f32")
    in_arrs = [cp.ascontiguousarray(inputs[k], dtype=dtype) for k in GSL_IN_KEYS]
    nz, ny, nx = in_arrs[0].shape
    st = ny * nx
    du_bar = cp.ascontiguousarray(out_bar["du"], dtype=dtype)
    dv_bar = cp.ascontiguousarray(out_bar["dv"], dtype=dtype)
    ib_arrs = [cp.zeros(a.shape, dtype=dtype) for a in in_arrs]
    in_ptrs = _ptr_table(in_arrs)
    ib_ptrs = _ptr_table(ib_arrs)
    sina = cp.ascontiguousarray(aux["sina"], dtype=dtype)
    cosa = cp.ascontiguousarray(aux["cosa"], dtype=dtype)
    xland = cp.ascontiguousarray(aux["xland"], dtype=dtype)
    br = cp.ascontiguousarray(aux["br"], dtype=dtype)
    kpbl = cp.ascontiguousarray(aux["kpbl"], dtype=cp.int32)
    sc = _scalar_args(scalars, dtype)

    node_bytes = 24 if dtype == cp.float64 else 16
    ch = min(int(chunk_cols), st)
    cur_max = int(max_nodes)
    while True:
        nodes = cp.empty(ch * cur_max * node_bytes, dtype=cp.uint8)
        adj = cp.empty(ch * cur_max, dtype=dtype)
        ovf = cp.zeros(1, dtype=cp.int32)
        peak = cp.zeros(1, dtype=cp.uint32)
        for a in ib_arrs:
            a.fill(0)
        for col0 in range(0, st, ch):
            cnt = min(ch, st - col0)
            fn(((cnt + 127) // 128,), (128,), (
                in_ptrs, du_bar, dv_bar, ib_ptrs,
                sina, cosa, xland, br, kpbl,
                *sc, np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(col0), np.int32(cnt),
                nodes, adj, np.uint64(ch), np.uint32(cur_max), ovf, peak,
            ))
        if int(ovf.item()) == 0:
            return dict(zip(GSL_IN_KEYS, ib_arrs))
        if cur_max >= 65536:
            raise RuntimeError(f"gwdo_gsl_adj tape overflow at max_nodes={cur_max} (peak={int(peak.item())})")
        cur_max *= 2
