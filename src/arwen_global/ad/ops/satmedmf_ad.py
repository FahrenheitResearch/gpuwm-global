# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Tangent-linear and reverse-mode adjoint kernels for SA-TKE-EDMF (FP64).

Differentiates ``satmedmf_exner`` and ``satmedmf_column`` directly from the
installed ``gpuwm/core/kernels/satmedmf.cu`` and ``satmedmf_column.cuh`` using
the shipped ``ad_dual_rev.cuh`` header.  Zero external packages or compiled
tape libraries are required.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import cupy as cp
import numpy as np

from ._tempo_edmf_compile import compile_cuda_module, gpuwm_kernels_dir

# =============================================================================
# 1. satmedmf_exner (FP64)
# =============================================================================
_SATMEDMF_EXNER_AD_BODY = r"""
#include <math.h>
#include "ad_dual_rev.cuh"

namespace sm_exner_ad {
constexpr double sm_rd = gfs_physcons::con_rd;
constexpr double sm_cp = gfs_physcons::con_cp;
} // namespace sm_exner_ad

extern "C" __global__ void satmedmf_exner_tl(
    const double* p, const double* d_p,
    const double* pi, const double* d_pi,
    double* exner, double* d_exner,
    double* psk, double* d_psk,
    int nc, int km)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const double kappa = __ddiv_rn(sm_exner_ad::sm_rd, sm_exner_ad::sm_cp);
    const double inv_p0 = 1.0 / 100000.0;
    if (i < nc * km) {
        double q = __ddiv_rn(p[i], 100000.0);
        double v = glibc_pow(q, kappa);
        if (exner) exner[i] = v;
        if (d_exner) {
            double dp = d_p ? d_p[i] : 0.0;
            double dq = dp * inv_p0;
            double dv = (q != 0.0) ? ((kappa * v / q) * dq) : 0.0;
            d_exner[i] = dv;
        }
    }
    if (i < nc) {
        double q = __ddiv_rn(pi[i], 100000.0);
        double v = glibc_pow(q, kappa);
        if (psk) psk[i] = v;
        if (d_psk) {
            double dpi = d_pi ? d_pi[i] : 0.0;
            double dq = dpi * inv_p0;
            double dv = (q != 0.0) ? ((kappa * v / q) * dq) : 0.0;
            d_psk[i] = dv;
        }
    }
}

extern "C" __global__ void satmedmf_exner_ad(
    const double* p, double* g_p,
    const double* pi, double* g_pi,
    double* exner, const double* gy_exner,
    double* psk, const double* gy_psk,
    int nc, int km)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const double kappa = __ddiv_rn(sm_exner_ad::sm_rd, sm_exner_ad::sm_cp);
    const double inv_p0 = 1.0 / 100000.0;
    if (i < nc * km) {
        double q = __ddiv_rn(p[i], 100000.0);
        double v = glibc_pow(q, kappa);
        if (exner) exner[i] = v;
        if (g_p) {
            double gy = gy_exner ? gy_exner[i] : 0.0;
            double gp = (gy != 0.0 && q != 0.0) ? ((kappa * v / q) * inv_p0 * gy) : 0.0;
            g_p[i] += gp;
        }
    }
    if (i < nc) {
        double q = __ddiv_rn(pi[i], 100000.0);
        double v = glibc_pow(q, kappa);
        if (psk) psk[i] = v;
        if (g_pi) {
            double gy = gy_psk ? gy_psk[i] : 0.0;
            double gpi = (gy != 0.0 && q != 0.0) ? ((kappa * v / q) * inv_p0 * gy) : 0.0;
            g_pi[i] += gpi;
        }
    }
}
"""


@lru_cache(maxsize=1)
def _load_satmedmf_exner_mod() -> cp.RawModule:
    kdir = gpuwm_kernels_dir()
    hdr = "\n".join([
        (kdir / "glibc_flt32.cuh").read_text(encoding="utf-8"),
        (kdir / "glibc_flt64.cuh").read_text(encoding="utf-8"),
        (kdir / "gfs_physcons.cuh").read_text(encoding="utf-8"),
    ])
    return compile_cuda_module(
        "satmedmf_exner_ad",
        hdr + "\n" + _SATMEDMF_EXNER_AD_BODY,
        subdir="satmedmf",
        extra_flags=("--fmad=false",),
        prefer_nvcc=True,
    )


def _ensure_f(arr: cp.ndarray) -> cp.ndarray:
    if arr.ndim > 1 and not arr.flags.f_contiguous:
        return cp.asfortranarray(arr)
    return arr


def _extract_dict(inputs):
    if isinstance(inputs, dict):
        return inputs
    return {i: v for i, v in enumerate(inputs)}


def satmedmf_exner_fwd(inputs, meta=None):
    from gpuwm.core.kernels import load_module

    d = _extract_dict(inputs)
    p = _ensure_f(d[0])
    pi = _ensure_f(d[1])
    nc, km = p.shape
    exner = cp.empty((nc, km), dtype=cp.float64, order="F")
    psk = cp.empty((nc,), dtype=cp.float64)
    fn = load_module("satmedmf").get_function("satmedmf_exner")
    blocks = (nc * km + 255) // 256
    fn((blocks,), (256,), (p, pi, exner, psk, np.int32(nc), np.int32(km)))
    return {2: exner, 3: psk}


def satmedmf_exner_ad_fwd(inputs, meta=None):
    d = _extract_dict(inputs)
    p = _ensure_f(d[0])
    pi = _ensure_f(d[1])
    nc, km = p.shape
    exner = cp.empty((nc, km), dtype=cp.float64, order="F")
    psk = cp.empty((nc,), dtype=cp.float64)
    fn = _load_satmedmf_exner_mod().get_function("satmedmf_exner_tl")
    blocks = (nc * km + 255) // 256
    fn((blocks,), (256,), (p, np.uint64(0), pi, np.uint64(0), exner, np.uint64(0), psk, np.uint64(0), np.int32(nc), np.int32(km)))
    return {2: exner, 3: psk}


def satmedmf_exner_jvp(inputs, tangents, meta=None):
    d = _extract_dict(inputs)
    t = _extract_dict(tangents)
    p = _ensure_f(d[0])
    pi = _ensure_f(d[1])
    dp = _ensure_f(t[0]) if 0 in t else cp.zeros_like(p, order="F")
    dpi = _ensure_f(t[1]) if 1 in t else cp.zeros_like(pi, order="F")
    nc, km = p.shape
    exner = cp.empty((nc, km), dtype=cp.float64, order="F")
    d_exner = cp.empty((nc, km), dtype=cp.float64, order="F")
    psk = cp.empty((nc,), dtype=cp.float64)
    d_psk = cp.empty((nc,), dtype=cp.float64)
    fn = _load_satmedmf_exner_mod().get_function("satmedmf_exner_tl")
    blocks = (nc * km + 255) // 256
    fn((blocks,), (256,), (p, dp, pi, dpi, exner, d_exner, psk, d_psk, np.int32(nc), np.int32(km)))
    return {2: d_exner, 3: d_psk}


def satmedmf_exner_bwd(inputs, cotangents, meta=None):
    d = _extract_dict(inputs)
    g = _extract_dict(cotangents)
    p = _ensure_f(d[0])
    pi = _ensure_f(d[1])
    gy_exner = _ensure_f(g[2]) if 2 in g else cp.zeros_like(p, order="F")
    gy_psk = g[3] if 3 in g else cp.zeros((p.shape[0],), dtype=cp.float64)
    nc, km = p.shape
    g_p = cp.zeros((nc, km), dtype=cp.float64, order="F")
    g_pi = cp.zeros(pi.shape, dtype=cp.float64, order="F")
    fn = _load_satmedmf_exner_mod().get_function("satmedmf_exner_ad")
    blocks = (nc * km + 255) // 256
    fn((blocks,), (256,), (p, g_p, pi, g_pi, np.uint64(0), gy_exner, np.uint64(0), gy_psk, np.int32(nc), np.int32(km)))
    return {0: g_p, 1: g_pi}


# =============================================================================
# 2. satmedmf_column (FP64)
# =============================================================================
_SATMEDMF_COL_COMMON_PREFIX = r"""
#ifndef __CUDACC_RTC__
#include <math.h>
#endif
#include "ad_dual_rev.cuh"
"""

_SATMEDMF_COL_TL_VOCAB = r"""
namespace sm_tl {
using ad_t = ad::Dual<double>;

constexpr double sm_g     = gfs_physcons::con_g;
constexpr double sm_rd    = gfs_physcons::con_rd;
constexpr double sm_cp    = gfs_physcons::con_cp;
constexpr double sm_rv    = gfs_physcons::con_rv;
constexpr double sm_hvap  = gfs_physcons::con_hvap;
constexpr double sm_hfus  = gfs_physcons::con_hfus;
constexpr double sm_eps   = gfs_physcons::con_eps;
constexpr double sm_epsm1 = gfs_physcons::con_epsm1;
constexpr double sm_fvirt = gfs_physcons::con_fvirt;

__device__ __forceinline__ ad_t sm_add(const ad_t& a, const ad_t& b) {
    return ad_t(__dadd_rn(a.v, b.v), a.d + b.d);
}
__device__ __forceinline__ ad_t sm_sub(const ad_t& a, const ad_t& b) {
    return ad_t(__dsub_rn(a.v, b.v), a.d - b.d);
}
__device__ __forceinline__ ad_t sm_mul(const ad_t& a, const ad_t& b) {
    return ad_t(__dmul_rn(a.v, b.v), a.d * b.v + a.v * b.d);
}
__device__ __forceinline__ ad_t sm_div(const ad_t& a, const ad_t& b) {
    double q = __ddiv_rn(a.v, b.v);
    double inv_b = 1.0 / b.v;
    return ad_t(q, a.d * inv_b + (-q * inv_b) * b.d);
}
__device__ __forceinline__ ad_t sm_sqrt(const ad_t& a) {
    double v = __dsqrt_rn(a.v);
    double w = (v > 0.0) ? (0.5 / v) : 0.0;
    return ad_t(v, w * a.d);
}
__device__ __forceinline__ ad_t sm_exp(const ad_t& a) {
    double v = glibc_exp(a.v);
    return ad_t(v, v * a.d);
}
__device__ __forceinline__ ad_t sm_log(const ad_t& a) {
    double v = glibc_log(a.v);
    double w = (a.v > 0.0) ? (1.0 / a.v) : 0.0;
    return ad_t(v, w * a.d);
}
__device__ __forceinline__ ad_t sm_pow(const ad_t& a, const ad_t& b) {
    double v = glibc_pow(a.v, b.v);
    double da = 0.0;
    if (b.v != 0.0) {
        if (a.v != 0.0) da = b.v * v / a.v;
        else if (b.v == 1.0) da = 1.0;
    }
    double db = (b.d != 0.0 && a.v > 0.0) ? (v * glibc_log(a.v)) : 0.0;
    return ad_t(v, da * a.d + db * b.d);
}
__device__ __forceinline__ ad_t sm_abs(const ad_t& a) {
    double v = fabs(a.v);
    double w = (a.v > 0.0) ? 1.0 : ((a.v < 0.0) ? -1.0 : 0.0);
    return ad_t(v, w * a.d);
}
template<class T, class A, class B>
__device__ __forceinline__ T sm_max(const A& a, const B& b) {
    T ta(a); T tb(b);
    return (ta > tb || ta != ta) ? ta : tb;
}
template<class T, class A, class B>
__device__ __forceinline__ T sm_min(const A& a, const B& b) {
    T ta(a); T tb(b);
    return (ta < tb || ta != ta) ? ta : tb;
}
template<class T>
__device__ __forceinline__ T sm_powi(T x, int m) {
    unsigned int n = m < 0 ? (unsigned)(-m) : (unsigned)m;
    T y = (n & 1u) ? x : T(1.0);
    while (n >>= 1) {
        x = sm_mul(x, x);
        if (n & 1u) y = sm_mul(y, x);
    }
    return m < 0 ? sm_div(T(1.0), y) : y;
}
__device__ __forceinline__ ad_t sm_fpvs(const ad_t& t, const double* table) {
    ad_t xj = sm_min<ad_t>(sm_max<ad_t>(sm_add(ad_t(-8999.0), sm_mul(ad_t(50.0), t)), ad_t(1.0)), ad_t(7501.0));
    double xj_clamped = (xj.v < 7500.0 || xj.v != xj.v) ? xj.v : 7500.0;
    int jx = (int)xj_clamped;
    double tlo = table[jx - 1];
    double thi = table[jx];
    return sm_add(ad_t(tlo), sm_mul(sm_sub(xj, ad_t((double)jx)), ad_t(__dsub_rn(thi, tlo))));
}
struct SMWorkspace {
    ad_t* base; const double* table; int offset = 0, capacity, highwater = 0;
    __device__ SMWorkspace(ad_t* p, const double* t, int n) : base(p), table(t), capacity(n) {}
    template<class T> __device__ T* alloc(int n) {
        T* p = (T*)(base + offset); offset += n;
        if (offset > highwater) highwater = offset;
        for (int i = 0; i < n; ++i) p[i] = T();
        return p;
    }
};
struct SMFrame {
    SMWorkspace& ws; int mark;
    __device__ SMFrame(SMWorkspace& w) : ws(w), mark(w.offset) {}
    __device__ ~SMFrame() { ws.offset = mark; }
};
template<class T> struct SMView {
    T* p; int n1, n2, n3, l1, l2, l3;
    __device__ SMView(T* q, int a, int b = 1, int c = 1, int x = 1, int y = 1, int z = 1)
        : p(q), n1(a), n2(b), n3(c), l1(x), l2(y), l3(z) {}
    __device__ __forceinline__ T& operator()(int i, int j = 1, int k = 1) {
        return p[(i - l1) + n1 * ((j - l2) + n2 * (k - l3))];
    }
};
"""

_SATMEDMF_COL_TL_ENTRY = r"""
__device__ void sm_run_column_tl(
    int column, int nc, int km, int ntrac, double dt,
    const double* input, const double* d_input,
    double* output, double* d_output,
    int* output_kpbl, ad_t* scratch, const double* table, int* highwater)
{
    int capacity = (220 + 16 * ntrac) * km + 4096;
    SMWorkspace ws(scratch, table, capacity);
    int offset = 0;
    auto load = [&](int off) -> ad_t {
        size_t idx = (size_t)off * (size_t)nc + (size_t)column;
        return ad_t(input[idx], d_input ? d_input[idx] : 0.0);
    };
    ad_t* u1    = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) u1[j] = load(offset + j); offset += km;
    ad_t* v1    = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) v1[j] = load(offset + j); offset += km;
    ad_t* t1    = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) t1[j] = load(offset + j); offset += km;
    ad_t* q1    = ws.alloc<ad_t>(ntrac*km);  for (int j = 0; j < ntrac*km; ++j) q1[j] = load(offset + j); offset += ntrac * km;
    ad_t* swh   = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) swh[j] = load(offset + j); offset += km;
    ad_t* hlw   = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) hlw[j] = load(offset + j); offset += km;
    ad_t* prsi  = ws.alloc<ad_t>(km+1);      for (int j = 0; j < km+1; ++j) prsi[j] = load(offset + j); offset += km + 1;
    ad_t* prsl  = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) prsl[j] = load(offset + j); offset += km;
    ad_t* prslk = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) prslk[j] = load(offset + j); offset += km;
    ad_t* phii  = ws.alloc<ad_t>(km+1);      for (int j = 0; j < km+1; ++j) phii[j] = load(offset + j); offset += km + 1;
    ad_t* phil  = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) phil[j] = load(offset + j); offset += km;
    ad_t* psk    = ws.alloc<ad_t>(1); psk[0]    = load(offset + 0);
    ad_t* rbsoil = ws.alloc<ad_t>(1); rbsoil[0] = load(offset + 1);
    ad_t* zorl   = ws.alloc<ad_t>(1); zorl[0]   = load(offset + 2);
    ad_t* tsea   = ws.alloc<ad_t>(1); tsea[0]   = load(offset + 3);
    ad_t* heat   = ws.alloc<ad_t>(1); heat[0]   = load(offset + 4);
    ad_t* evap   = ws.alloc<ad_t>(1); evap[0]   = load(offset + 5);
    ad_t* stress = ws.alloc<ad_t>(1); stress[0] = load(offset + 6);
    ad_t* spd1   = ws.alloc<ad_t>(1); spd1[0]   = load(offset + 7);
    ad_t* u10m   = ws.alloc<ad_t>(1); u10m[0]   = load(offset + 8);
    ad_t* v10m   = ws.alloc<ad_t>(1); v10m[0]   = load(offset + 9);
    ad_t* fm     = ws.alloc<ad_t>(1); fm[0]     = load(offset + 10);
    ad_t* fh     = ws.alloc<ad_t>(1); fh[0]     = load(offset + 11);
    ad_t* xmu    = ws.alloc<ad_t>(1); xmu[0]    = load(offset + 12);
    ad_t* garea  = ws.alloc<ad_t>(1); garea[0]  = load(offset + 13);
    ad_t* zvfun  = ws.alloc<ad_t>(1); zvfun[0]  = load(offset + 14);
    ad_t* sigmaf = ws.alloc<ad_t>(1); sigmaf[0] = load(offset + 15);
    offset += 16;

    ad_t* du    = ws.alloc<ad_t>(km);
    ad_t* dv    = ws.alloc<ad_t>(km);
    ad_t* tdt   = ws.alloc<ad_t>(km);
    ad_t* rtg   = ws.alloc<ad_t>(ntrac*km);
    ad_t* hpbl  = ws.alloc<ad_t>(1);
    ad_t* dkt   = ws.alloc<ad_t>(km);
    ad_t* dku   = ws.alloc<ad_t>(km);
    ad_t* del   = ws.alloc<ad_t>(km);
    ad_t* usfco = ws.alloc<ad_t>(1);
    ad_t* vsfco = ws.alloc<ad_t>(1);
    ad_t* dusfc = ws.alloc<ad_t>(1);
    ad_t* dvsfc = ws.alloc<ad_t>(1);
    ad_t* dtsfc = ws.alloc<ad_t>(1);
    ad_t* dqsfc = ws.alloc<ad_t>(1);
    int*  kpbl  = ws.alloc<int>(1);
    int*  kinver= ws.alloc<int>(1);
    int*  dtidx = ws.alloc<int>(100 + ntrac);
    ad_t* dtend = ws.alloc<ad_t>(ntrac*km);
    kinver[0] = km;
    for (int j = 0; j < km; ++j) del[j] = sm_sub(prsi[j], prsi[j + 1]);
    char errmsg[1]; int errflg = 0;

    sm_satmedmfvdifq_run(
        1, km, ntrac, 2, 3, 4, ntrac,
        ad_t(sm_g), ad_t(sm_rd), ad_t(sm_cp), ad_t(sm_rv), ad_t(sm_hvap), ad_t(sm_hfus),
        ad_t(sm_fvirt), ad_t(sm_eps), ad_t(sm_epsm1),
        dv, du, tdt, rtg, u1, v1, t1, q1, usfco, vsfco, 0, swh, hlw,
        xmu, garea, zvfun, sigmaf, psk, rbsoil, zorl, u10m, v10m, fm, fh,
        tsea, heat, evap, stress, spd1, kpbl, prsi, del, prsl, prslk, phii, phil,
        ad_t(dt), false, dusfc, dvsfc, dtsfc, dqsfc, hpbl, dkt, dku, kinver,
        ad_t(1.), ad_t(0.01), ad_t(0.2), ad_t(1.), ad_t(0.13), ad_t(0.13),
        ad_t(300.), ad_t(300.), 1, 0, 1, dtend, dtidx, 1, 2, 3, 1,
        false, false, errmsg, errflg, ws);

    auto store = [&](int off, const ad_t& x) {
        size_t idx = (size_t)off * (size_t)nc + (size_t)column;
        if (output)   output[idx]   = x.v;
        if (d_output) d_output[idx] = x.d;
    };
    offset = 0;
    for (int j = 0; j < km; ++j) store(offset + j, du[j]); offset += km;
    for (int j = 0; j < km; ++j) store(offset + j, dv[j]); offset += km;
    for (int j = 0; j < km; ++j) store(offset + j, tdt[j]); offset += km;
    for (int j = 0; j < ntrac * km; ++j) store(offset + j, rtg[j]); offset += ntrac * km;
    store(offset, hpbl[0]); offset += 1;
    for (int j = 0; j < km; ++j) store(offset + j, dkt[j]); offset += km;
    for (int j = 0; j < km; ++j) store(offset + j, dku[j]); offset += km;
    store(offset++, dusfc[0]);
    store(offset++, dvsfc[0]);
    store(offset++, dtsfc[0]);
    store(offset++, dqsfc[0]);
    if (output_kpbl) output_kpbl[column] = kpbl[0];
    if (highwater)   highwater[column]   = ws.highwater;
}
} // namespace sm_tl

extern "C" __global__ void satmedmf_column_tl(
    int nc, int col_offset, int tile_nc, int km, int ntrac, double dt,
    const double* input, const double* d_input,
    double* output, double* d_output,
    int* kpbl, sm_tl::ad_t* scratch, const double* table, int* highwater)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= tile_nc) return;
    int c = col_offset + tid;
    size_t cap = (size_t)((220 + 16 * ntrac) * km + 4096);
    sm_tl::sm_run_column_tl(
        c, nc, km, ntrac, dt, input, d_input, output, d_output,
        kpbl, scratch + cap * (size_t)tid, table, highwater);
}
"""

_SATMEDMF_COL_AD_VOCAB = r"""
namespace sm_ad {
using ad_t = ad::RevVar<double>;

constexpr double sm_g     = gfs_physcons::con_g;
constexpr double sm_rd    = gfs_physcons::con_rd;
constexpr double sm_cp    = gfs_physcons::con_cp;
constexpr double sm_rv    = gfs_physcons::con_rv;
constexpr double sm_hvap  = gfs_physcons::con_hvap;
constexpr double sm_hfus  = gfs_physcons::con_hfus;
constexpr double sm_eps   = gfs_physcons::con_eps;
constexpr double sm_epsm1 = gfs_physcons::con_epsm1;
constexpr double sm_fvirt = gfs_physcons::con_fvirt;

__device__ __forceinline__ ad_t sm_add(const ad_t& a, const ad_t& b) {
    return ad::rev_binary(a, b, __dadd_rn(a.v, b.v), 1.0, 1.0);
}
__device__ __forceinline__ ad_t sm_sub(const ad_t& a, const ad_t& b) {
    return ad::rev_binary(a, b, __dsub_rn(a.v, b.v), 1.0, -1.0);
}
__device__ __forceinline__ ad_t sm_mul(const ad_t& a, const ad_t& b) {
    return ad::rev_binary(a, b, __dmul_rn(a.v, b.v), b.v, a.v);
}
__device__ __forceinline__ ad_t sm_div(const ad_t& a, const ad_t& b) {
    double q = __ddiv_rn(a.v, b.v);
    double inv_b = 1.0 / b.v;
    return ad::rev_binary(a, b, q, inv_b, -q * inv_b);
}
__device__ __forceinline__ ad_t sm_sqrt(const ad_t& a) {
    double v = __dsqrt_rn(a.v);
    double w = (v > 0.0) ? (0.5 / v) : 0.0;
    return ad::rev_unary(a, v, w);
}
__device__ __forceinline__ ad_t sm_exp(const ad_t& a) {
    double v = glibc_exp(a.v);
    return ad::rev_unary(a, v, v);
}
__device__ __forceinline__ ad_t sm_log(const ad_t& a) {
    double v = glibc_log(a.v);
    double w = (a.v > 0.0) ? (1.0 / a.v) : 0.0;
    return ad::rev_unary(a, v, w);
}
__device__ __forceinline__ ad_t sm_pow(const ad_t& a, const ad_t& b) {
    double v = glibc_pow(a.v, b.v);
    double da = 0.0;
    if (b.v != 0.0) {
        if (a.v != 0.0) da = b.v * v / a.v;
        else if (b.v == 1.0) da = 1.0;
    }
    double db = (b.idx != ad::AD_NONE && a.v > 0.0) ? (v * glibc_log(a.v)) : 0.0;
    return ad::rev_binary(a, b, v, da, db);
}
__device__ __forceinline__ ad_t sm_abs(const ad_t& a) {
    double v = fabs(a.v);
    double w = (a.v > 0.0) ? 1.0 : ((a.v < 0.0) ? -1.0 : 0.0);
    return ad::rev_unary(a, v, w);
}
template<class T, class A, class B>
__device__ __forceinline__ T sm_max(const A& a, const B& b) {
    T ta(a); T tb(b);
    return (ta > tb || ta != ta) ? ta : tb;
}
template<class T, class A, class B>
__device__ __forceinline__ T sm_min(const A& a, const B& b) {
    T ta(a); T tb(b);
    return (ta < tb || ta != ta) ? ta : tb;
}
template<class T>
__device__ __forceinline__ T sm_powi(T x, int m) {
    unsigned int n = m < 0 ? (unsigned)(-m) : (unsigned)m;
    T y = (n & 1u) ? x : T(1.0);
    while (n >>= 1) {
        x = sm_mul(x, x);
        if (n & 1u) y = sm_mul(y, x);
    }
    return m < 0 ? sm_div(T(1.0), y) : y;
}
__device__ __forceinline__ ad_t sm_fpvs(const ad_t& t, const double* table) {
    ad_t xj = sm_min<ad_t>(sm_max<ad_t>(sm_add(ad_t(-8999.0), sm_mul(ad_t(50.0), t)), ad_t(1.0)), ad_t(7501.0));
    double xj_clamped = (xj.v < 7500.0 || xj.v != xj.v) ? xj.v : 7500.0;
    int jx = (int)xj_clamped;
    double tlo = table[jx - 1];
    double thi = table[jx];
    return sm_add(ad_t(tlo), sm_mul(sm_sub(xj, ad_t((double)jx)), ad_t(__dsub_rn(thi, tlo))));
}
struct SMWorkspace {
    ad_t* base; const double* table; int offset = 0, capacity, highwater = 0;
    __device__ SMWorkspace(ad_t* p, const double* t, int n) : base(p), table(t), capacity(n) {}
    template<class T> __device__ T* alloc(int n) {
        T* p = (T*)(base + offset); offset += n;
        if (offset > highwater) highwater = offset;
        for (int i = 0; i < n; ++i) p[i] = T();
        return p;
    }
};
struct SMFrame {
    SMWorkspace& ws; int mark;
    __device__ SMFrame(SMWorkspace& w) : ws(w), mark(w.offset) {}
    __device__ ~SMFrame() { ws.offset = mark; }
};
template<class T> struct SMView {
    T* p; int n1, n2, n3, l1, l2, l3;
    __device__ SMView(T* q, int a, int b = 1, int c = 1, int x = 1, int y = 1, int z = 1)
        : p(q), n1(a), n2(b), n3(c), l1(x), l2(y), l3(z) {}
    __device__ __forceinline__ T& operator()(int i, int j = 1, int k = 1) {
        return p[(i - l1) + n1 * ((j - l2) + n2 * (k - l3))];
    }
};
"""

_SATMEDMF_COL_AD_ENTRY = r"""
__device__ void sm_run_column_ad(
    int column, int nc, int km, int ntrac, double dt,
    const double* input, double* output, const double* gy_output,
    int* output_kpbl, ad_t* scratch, const double* table, int* highwater,
    ad::RevTape<double>& tape)
{
    int capacity = (220 + 16 * ntrac) * km + 4096;
    SMWorkspace ws(scratch, table, capacity);
    int offset = 0;
    auto load = [&](int off) -> ad_t {
        uint64_t idx = (uint64_t)off * (uint64_t)nc + (uint64_t)column;
        return tape.input(0u, idx, input[idx]);
    };
    ad_t* u1    = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) u1[j] = load(offset + j); offset += km;
    ad_t* v1    = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) v1[j] = load(offset + j); offset += km;
    ad_t* t1    = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) t1[j] = load(offset + j); offset += km;
    ad_t* q1    = ws.alloc<ad_t>(ntrac*km);  for (int j = 0; j < ntrac*km; ++j) q1[j] = load(offset + j); offset += ntrac * km;
    ad_t* swh   = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) swh[j] = load(offset + j); offset += km;
    ad_t* hlw   = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) hlw[j] = load(offset + j); offset += km;
    ad_t* prsi  = ws.alloc<ad_t>(km+1);      for (int j = 0; j < km+1; ++j) prsi[j] = load(offset + j); offset += km + 1;
    ad_t* prsl  = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) prsl[j] = load(offset + j); offset += km;
    ad_t* prslk = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) prslk[j] = load(offset + j); offset += km;
    ad_t* phii  = ws.alloc<ad_t>(km+1);      for (int j = 0; j < km+1; ++j) phii[j] = load(offset + j); offset += km + 1;
    ad_t* phil  = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) phil[j] = load(offset + j); offset += km;
    ad_t* psk    = ws.alloc<ad_t>(1); psk[0]    = load(offset + 0);
    ad_t* rbsoil = ws.alloc<ad_t>(1); rbsoil[0] = load(offset + 1);
    ad_t* zorl   = ws.alloc<ad_t>(1); zorl[0]   = load(offset + 2);
    ad_t* tsea   = ws.alloc<ad_t>(1); tsea[0]   = load(offset + 3);
    ad_t* heat   = ws.alloc<ad_t>(1); heat[0]   = load(offset + 4);
    ad_t* evap   = ws.alloc<ad_t>(1); evap[0]   = load(offset + 5);
    ad_t* stress = ws.alloc<ad_t>(1); stress[0] = load(offset + 6);
    ad_t* spd1   = ws.alloc<ad_t>(1); spd1[0]   = load(offset + 7);
    ad_t* u10m   = ws.alloc<ad_t>(1); u10m[0]   = load(offset + 8);
    ad_t* v10m   = ws.alloc<ad_t>(1); v10m[0]   = load(offset + 9);
    ad_t* fm     = ws.alloc<ad_t>(1); fm[0]     = load(offset + 10);
    ad_t* fh     = ws.alloc<ad_t>(1); fh[0]     = load(offset + 11);
    ad_t* xmu    = ws.alloc<ad_t>(1); xmu[0]    = load(offset + 12);
    ad_t* garea  = ws.alloc<ad_t>(1); garea[0]  = load(offset + 13);
    ad_t* zvfun  = ws.alloc<ad_t>(1); zvfun[0]  = load(offset + 14);
    ad_t* sigmaf = ws.alloc<ad_t>(1); sigmaf[0] = load(offset + 15);
    offset += 16;

    ad_t* du    = ws.alloc<ad_t>(km);
    ad_t* dv    = ws.alloc<ad_t>(km);
    ad_t* tdt   = ws.alloc<ad_t>(km);
    ad_t* rtg   = ws.alloc<ad_t>(ntrac*km);
    ad_t* hpbl  = ws.alloc<ad_t>(1);
    ad_t* dkt   = ws.alloc<ad_t>(km);
    ad_t* dku   = ws.alloc<ad_t>(km);
    ad_t* del   = ws.alloc<ad_t>(km);
    ad_t* usfco = ws.alloc<ad_t>(1);
    ad_t* vsfco = ws.alloc<ad_t>(1);
    ad_t* dusfc = ws.alloc<ad_t>(1);
    ad_t* dvsfc = ws.alloc<ad_t>(1);
    ad_t* dtsfc = ws.alloc<ad_t>(1);
    ad_t* dqsfc = ws.alloc<ad_t>(1);
    int*  kpbl  = ws.alloc<int>(1);
    int*  kinver= ws.alloc<int>(1);
    int*  dtidx = ws.alloc<int>(100 + ntrac);
    ad_t* dtend = ws.alloc<ad_t>(ntrac*km);
    kinver[0] = km;
    for (int j = 0; j < km; ++j) del[j] = sm_sub(prsi[j], prsi[j + 1]);
    char errmsg[1]; int errflg = 0;

    sm_satmedmfvdifq_run(
        1, km, ntrac, 2, 3, 4, ntrac,
        ad_t(sm_g), ad_t(sm_rd), ad_t(sm_cp), ad_t(sm_rv), ad_t(sm_hvap), ad_t(sm_hfus),
        ad_t(sm_fvirt), ad_t(sm_eps), ad_t(sm_epsm1),
        dv, du, tdt, rtg, u1, v1, t1, q1, usfco, vsfco, 0, swh, hlw,
        xmu, garea, zvfun, sigmaf, psk, rbsoil, zorl, u10m, v10m, fm, fh,
        tsea, heat, evap, stress, spd1, kpbl, prsi, del, prsl, prslk, phii, phil,
        ad_t(dt), false, dusfc, dvsfc, dtsfc, dqsfc, hpbl, dkt, dku, kinver,
        ad_t(1.), ad_t(0.01), ad_t(0.2), ad_t(1.), ad_t(0.13), ad_t(0.13),
        ad_t(300.), ad_t(300.), 1, 0, 1, dtend, dtidx, 1, 2, 3, 1,
        false, false, errmsg, errflg, ws);

    auto store = [&](int off, const ad_t& x) {
        size_t idx = (size_t)off * (size_t)nc + (size_t)column;
        if (output) output[idx] = x.v;
        if (gy_output && x.idx != ad::AD_NONE) tape.seed(x.idx, gy_output[idx]);
    };
    offset = 0;
    for (int j = 0; j < km; ++j) store(offset + j, du[j]); offset += km;
    for (int j = 0; j < km; ++j) store(offset + j, dv[j]); offset += km;
    for (int j = 0; j < km; ++j) store(offset + j, tdt[j]); offset += km;
    for (int j = 0; j < ntrac * km; ++j) store(offset + j, rtg[j]); offset += ntrac * km;
    store(offset, hpbl[0]); offset += 1;
    for (int j = 0; j < km; ++j) store(offset + j, dkt[j]); offset += km;
    for (int j = 0; j < km; ++j) store(offset + j, dku[j]); offset += km;
    store(offset++, dusfc[0]);
    store(offset++, dvsfc[0]);
    store(offset++, dtsfc[0]);
    store(offset++, dqsfc[0]);
    if (output_kpbl) output_kpbl[column] = kpbl[0];
    if (highwater)   highwater[column]   = ws.highwater;
}
} // namespace sm_ad

extern "C" __global__ void satmedmf_column_ad(
    int nc, int col_offset, int tile_nc, int km, int ntrac, double dt,
    const double* input, double* g_input,
    double* output, const double* gy_output,
    int* kpbl, sm_ad::ad_t* scratch, const double* table, int* highwater,
    ad::RevNode<double>* _ad_tape_nodes,
    double* _ad_tape_adj,
    size_t _ad_tape_max_threads,
    uint32_t _ad_tape_max_nodes,
    int* _ad_tape_overflow,
    int _ad_use_atomic,
    uint32_t* _ad_thread_n_nodes,
    uint32_t* _ad_peak_nodes)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= tile_nc) return;
    int c = col_offset + tid;
    ad::RevTape<double> _ad_tape(
        _ad_tape_nodes, _ad_tape_adj, (size_t)tid, _ad_tape_max_threads,
        _ad_tape_max_nodes, _ad_tape_overflow, _ad_thread_n_nodes, _ad_peak_nodes);
    double* _ad_grad_inputs[1] = { g_input };
    ad::RevSweepGuard<double> _ad_guard{ &_ad_tape, _ad_grad_inputs, _ad_use_atomic == 1, _ad_use_atomic == 2 };
    size_t cap = (size_t)((220 + 16 * ntrac) * km + 4096);
    sm_ad::sm_run_column_ad(
        c, nc, km, ntrac, dt, input, output, gy_output,
        kpbl, scratch + cap * (size_t)tid, table, highwater, _ad_tape);
}
"""


def _transform_satmedmf_column_cuh() -> str:
    raw = (gpuwm_kernels_dir() / "satmedmf_column.cuh").read_text(encoding="utf-8")
    return re.sub(r"\bdouble\b", "ad_t", raw)


@lru_cache(maxsize=1)
def _satmedmf_common_headers() -> str:
    kdir = gpuwm_kernels_dir()
    return "\n".join([
        _SATMEDMF_COL_COMMON_PREFIX,
        (kdir / "glibc_flt32.cuh").read_text(encoding="utf-8"),
        (kdir / "glibc_flt64.cuh").read_text(encoding="utf-8"),
        (kdir / "gfs_physcons.cuh").read_text(encoding="utf-8"),
    ])


@lru_cache(maxsize=1)
def _load_satmedmf_column_tl_mod() -> cp.RawModule:
    src = "\n".join([
        _satmedmf_common_headers(),
        _SATMEDMF_COL_TL_VOCAB,
        _transform_satmedmf_column_cuh(),
        _SATMEDMF_COL_TL_ENTRY,
    ])
    return compile_cuda_module(
        "satmedmf_column_tl", src, subdir="satmedmf", extra_flags=("--fmad=false",), prefer_nvcc=True
    )


@lru_cache(maxsize=1)
def _load_satmedmf_column_ad_mod() -> cp.RawModule:
    src = "\n".join([
        _satmedmf_common_headers(),
        _SATMEDMF_COL_AD_VOCAB,
        _transform_satmedmf_column_cuh(),
        _SATMEDMF_COL_AD_ENTRY,
    ])
    return compile_cuda_module(
        "satmedmf_column_ad", src, subdir="satmedmf", extra_flags=("--fmad=false",), prefer_nvcc=True
    )


def _satmedmf_col_params(d, meta=None):
    inp = _ensure_f(d[4])
    nc = int(inp.shape[0])
    if meta is not None:
        km = int(meta["arg_specs"][1]["value"])
        ntrac = int(meta["arg_specs"][2]["value"])
        dt = float(meta["arg_specs"][3]["value"])
    else:
        km = int(d[1]) if 1 in d else 40
        ntrac = int(d[2]) if 2 in d else 5
        dt = float(d[3]) if 3 in d else 150.0
    table = d[8]
    return inp, nc, km, ntrac, dt, table


LAST_SATMEDMF_STATS: dict[str, Any] = {
    "peak_nodes": 0, "tape_overflow": 0, "tile_size": 1024, "max_nodes": 49152,
}


def satmedmf_column_fwd(inputs, meta=None):
    from gpuwm.core.kernels import load_module

    d = _extract_dict(inputs)
    inp, nc, km, ntrac, dt, table = _satmedmf_col_params(d, meta)
    out_cols = (5 + ntrac) * km + 5
    capacity = (220 + 16 * ntrac) * km + 4096
    out = cp.empty((nc, out_cols), dtype=cp.float64, order="F")
    kpbl = cp.empty((nc,), dtype=cp.int32)
    scratch = cp.empty((nc, capacity), dtype=cp.float64)
    highwater = cp.empty((nc,), dtype=cp.int32)
    fn = load_module("satmedmf").get_function("satmedmf_column")
    fn(((nc + 31) // 32,), (32,), (
        np.int32(nc), np.int32(km), np.int32(ntrac), np.float64(dt),
        inp, out, kpbl, scratch, table, highwater,
    ))
    return {5: out, 6: kpbl, 9: highwater}


def satmedmf_column_ad_fwd(inputs, meta=None, tile_size: int = 1024):
    d = _extract_dict(inputs)
    inp, nc, km, ntrac, dt, table = _satmedmf_col_params(d, meta)
    out_cols = (5 + ntrac) * km + 5
    capacity = (220 + 16 * ntrac) * km + 4096
    out = cp.empty((nc, out_cols), dtype=cp.float64, order="F")
    kpbl = cp.empty((nc,), dtype=cp.int32)
    highwater = cp.empty((nc,), dtype=cp.int32)
    scratch = cp.empty((min(tile_size, nc) * capacity * 16,), dtype=cp.uint8)
    fn = _load_satmedmf_column_tl_mod().get_function("satmedmf_column_tl")
    for c0 in range(0, nc, tile_size):
        tnc = min(tile_size, nc - c0)
        fn(((tnc + 31) // 32,), (32,), (
            np.int32(nc), np.int32(c0), np.int32(tnc), np.int32(km), np.int32(ntrac), np.float64(dt),
            inp, np.uint64(0), out, np.uint64(0), kpbl, scratch, table, highwater,
        ))
    return {5: out, 6: kpbl, 9: highwater}


def satmedmf_column_jvp(inputs, tangents, meta=None, tile_size: int = 1024):
    d = _extract_dict(inputs)
    t = _extract_dict(tangents)
    inp, nc, km, ntrac, dt, table = _satmedmf_col_params(d, meta)
    d_inp = _ensure_f(t[4]) if 4 in t else cp.zeros_like(inp, order="F")
    out_cols = (5 + ntrac) * km + 5
    capacity = (220 + 16 * ntrac) * km + 4096
    out = cp.empty((nc, out_cols), dtype=cp.float64, order="F")
    d_out = cp.empty((nc, out_cols), dtype=cp.float64, order="F")
    scratch = cp.empty((min(tile_size, nc) * capacity * 16,), dtype=cp.uint8)
    fn = _load_satmedmf_column_tl_mod().get_function("satmedmf_column_tl")
    for c0 in range(0, nc, tile_size):
        tnc = min(tile_size, nc - c0)
        fn(((tnc + 31) // 32,), (32,), (
            np.int32(nc), np.int32(c0), np.int32(tnc), np.int32(km), np.int32(ntrac), np.float64(dt),
            inp, d_inp, out, d_out, np.uint64(0), scratch, table, np.uint64(0),
        ))
    return {5: d_out}


def satmedmf_column_bwd(inputs, cotangents, meta=None, tile_size: int = 1024, max_nodes: int = 49152):
    d = _extract_dict(inputs)
    g = _extract_dict(cotangents)
    inp, nc, km, ntrac, dt, table = _satmedmf_col_params(d, meta)
    out_cols = (5 + ntrac) * km + 5
    gy_out = _ensure_f(g[5]) if 5 in g else cp.zeros((nc, out_cols), dtype=cp.float64, order="F")
    capacity = (220 + 16 * ntrac) * km + 4096
    fn = _load_satmedmf_column_ad_mod().get_function("satmedmf_column_ad")

    cur_max_nodes = max_nodes
    cur_tile = min(tile_size, nc)
    while True:
        g_inp = cp.zeros(inp.shape, dtype=cp.float64, order="F")
        scratch = cp.empty((cur_tile * capacity * 24,), dtype=cp.uint8)
        tape_nodes = cp.empty((cur_tile * cur_max_nodes * 24,), dtype=cp.uint8)
        tape_adj = cp.empty((cur_tile * cur_max_nodes,), dtype=cp.float64)
        overflow = cp.zeros((1,), dtype=cp.int32)
        peak_nodes = cp.zeros((1,), dtype=cp.uint32)

        for c0 in range(0, nc, cur_tile):
            tnc = min(cur_tile, nc - c0)
            fn(((tnc + 31) // 32,), (32,), (
                np.int32(nc), np.int32(c0), np.int32(tnc), np.int32(km), np.int32(ntrac), np.float64(dt),
                inp, g_inp, np.uint64(0), gy_out,
                np.uint64(0), scratch, table, np.uint64(0),
                tape_nodes, tape_adj, np.uint64(tnc), np.uint32(cur_max_nodes),
                overflow, np.int32(0), np.uint64(0), peak_nodes,
            ))
        ov = int(overflow.get()[0])
        pk = int(peak_nodes.get()[0])
        if ov == 0:
            LAST_SATMEDMF_STATS.update({
                "peak_nodes": pk, "tape_overflow": 0,
                "tile_size": cur_tile, "max_nodes": cur_max_nodes,
            })
            del scratch, tape_nodes, tape_adj
            return {4: g_inp}
        del scratch, tape_nodes, tape_adj, g_inp
        cp.get_default_memory_pool().free_all_blocks()
        cur_max_nodes *= 2
        if cur_max_nodes > 262144:
            raise RuntimeError(f"satmedmf_column_ad tape overflow! peak={pk}")
        cur_tile = max(64, cur_tile // 2)


def _satmedmf_pack_concat(d_dict: dict[str, cp.ndarray], order: tuple[str, ...], i0: int, i1: int) -> cp.ndarray:
    nc = i1 - i0
    return cp.asfortranarray(
        cp.concatenate([cp.asfortranarray(d_dict[k][i0:i1], dtype=cp.float64).reshape(nc, -1, order="F") for k in order], axis=1)
    )


def _satmedmf_unpack_concat(packed: cp.ndarray, order: tuple[str, ...], shapes_in: dict[str, tuple]) -> dict[str, cp.ndarray]:
    nc = packed.shape[0]
    out = {}
    off = 0
    for k in order:
        sh = shapes_in[k]
        sz = int(np.prod(sh[1:])) if len(sh) > 1 else 1
        out[k] = cp.asfortranarray(packed[:, off : off + sz].reshape((nc, *sh[1:]), order="F"))
        off += sz
    return out


def _satmedmf_out_pack(d_out: dict[str, cp.ndarray], i0: int, i1: int, nz: int, nt: int) -> cp.ndarray:
    nc = i1 - i0
    tdt_arr = d_out.get("tdt", d_out.get("dtdt"))
    norm = dict(d_out)
    if tdt_arr is not None:
        norm["tdt"] = tdt_arr
    shapes = {
        "du": (nc, nz), "dv": (nc, nz), "tdt": (nc, nz), "rtg": (nc, nz, nt),
        "hpbl": (nc,), "dkt": (nc, nz), "dku": (nc, nz), "sflux": (nc, 4),
    }
    parts = []
    for k, sh in shapes.items():
        if k in norm and norm[k] is not None:
            parts.append(cp.asfortranarray(norm[k][i0:i1], dtype=cp.float64).reshape(nc, -1, order="F"))
        else:
            sz = int(np.prod(sh[1:])) if len(sh) > 1 else 1
            parts.append(cp.zeros((nc, sz), dtype=cp.float64, order="F"))
    return cp.asfortranarray(cp.concatenate(parts, axis=1))


def _satmedmf_out_unpack(packed_out: cp.ndarray, nz: int, nt: int) -> dict[str, cp.ndarray]:
    nc = packed_out.shape[0]
    shapes = {
        "du": (nc, nz), "dv": (nc, nz), "tdt": (nc, nz), "rtg": (nc, nz, nt),
        "hpbl": (nc,), "dkt": (nc, nz), "dku": (nc, nz), "sflux": (nc, 4),
    }
    out = {}
    off = 0
    for k, sh in shapes.items():
        sz = int(np.prod(sh[1:])) if len(sh) > 1 else 1
        out[k] = cp.asfortranarray(packed_out[:, off : off + sz].reshape(sh, order="F"))
        off += sz
    out["dtdt"] = out["tdt"]
    return out


def satmedmf_column_tlm(
    edmf_inputs: dict[str, cp.ndarray],
    d_inputs: dict[str, cp.ndarray],
    *,
    dt: float,
    chunk: int = 32768,
    tile_size: int = 1024,
) -> dict[str, cp.ndarray]:
    """High-level dict-based FP64 tangent-linear of ``satmedmf_column``."""
    from gpuwm.core import satmedmf as _sm

    order = tuple(_sm._INPUTS)
    table = _sm._table()
    n, nz = edmf_inputs["u"].shape
    nt = int(edmf_inputs["q"].shape[2])
    d_full = {
        k: (cp.asfortranarray(d_inputs[k], dtype=cp.float64) if (k in d_inputs and d_inputs[k] is not None) else cp.zeros_like(edmf_inputs[k], dtype=cp.float64, order="F"))
        for k in order
    }
    out_acc: dict[str, cp.ndarray] | None = None
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        p_in = _satmedmf_pack_concat(edmf_inputs, order, i0, i1)
        p_din = _satmedmf_pack_concat(d_full, order, i0, i1)
        meta_sm = {"arg_specs": [
            {"idx": 0, "value": i1 - i0}, {"idx": 1, "value": nz},
            {"idx": 2, "value": nt}, {"idx": 3, "value": float(dt)},
        ]}
        p_dout = satmedmf_column_jvp({4: p_in, 8: table}, {4: p_din}, meta=meta_sm, tile_size=tile_size)[5]
        part = _satmedmf_out_unpack(p_dout, nz, nt)
        if out_acc is None:
            out_acc = {k: cp.empty((n,) + v.shape[1:], dtype=cp.float64, order="F") for k, v in part.items() if k != "tdt"}
        for k in out_acc:
            out_acc[k][i0:i1] = part[k]
    return out_acc or {}


def satmedmf_column_adj(
    edmf_inputs: dict[str, cp.ndarray],
    out_bar: dict[str, cp.ndarray],
    *,
    dt: float,
    chunk: int = 32768,
    tile_size: int = 1024,
) -> dict[str, cp.ndarray]:
    """High-level dict-based FP64 reverse-mode adjoint of ``satmedmf_column``."""
    from gpuwm.core import satmedmf as _sm

    order = tuple(_sm._INPUTS)
    table = _sm._table()
    n, nz = edmf_inputs["u"].shape
    nt = int(edmf_inputs["q"].shape[2])
    shapes_in = {k: edmf_inputs[k].shape for k in order}
    g_in = {k: cp.zeros(shapes_in[k], dtype=cp.float64, order="F") for k in order}
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        p_in = _satmedmf_pack_concat(edmf_inputs, order, i0, i1)
        p_go = _satmedmf_out_pack(out_bar, i0, i1, nz, nt)
        meta_sm = {"arg_specs": [
            {"idx": 0, "value": i1 - i0}, {"idx": 1, "value": nz},
            {"idx": 2, "value": nt}, {"idx": 3, "value": float(dt)},
        ]}
        g_pin = satmedmf_column_bwd({4: p_in, 8: table}, {5: p_go}, meta=meta_sm, tile_size=tile_size)[4]
        unp = _satmedmf_unpack_concat(g_pin, order, shapes_in)
        for k in order:
            g_in[k][i0:i1] = unp[k]
    return g_in
