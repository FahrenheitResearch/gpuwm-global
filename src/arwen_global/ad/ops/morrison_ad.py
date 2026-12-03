# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Tangent-linear and adjoint of the Morrison microphysics kernels.

The derivative source is generated from the package's own ``core/kernels/morrison.cu`` (see
``arwen_global.ad.generated``) and compiled through NVRTC with ``ad_rev_gpu.cuh``.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

import cupy as cp
import numpy as np

from gpuwm.core.constants import CUDA_DEFINES
from arwen_global.core.kernels import get_kernel, get_kernel_int_defines
import arwen_global.core.kernels as _arwen_kernels

_AD_COMMON_DIR = Path(__file__).resolve().parent.parent
_AD_REV_HEADER_PATH = _AD_COMMON_DIR / "ad_rev_gpu.cuh"
_MORRISON_CU_PATH = Path(_arwen_kernels.__file__).parent / "morrison.cu"
_COMMON_CUH_PATH = Path(_arwen_kernels.__file__).parent / "common.cuh"

_DROPLET_PLANE_TIER = (("MORR_DROPLET_PLANE", 1),)
_CELL_TPB = 64
_COLUMN_TPB = 32

# ============================================================================
# AD extensions for Morrison (tgamma/digamma, __f*_rn, mixed ops)
# ============================================================================
_MORRISON_AD_EXTRA_CUH = r"""
namespace ad {

// Mixed (double, float) scalar overloads so scalar double instantiation of
// float-suffixed kernel source compiles cleanly under AD_REDIRECT_MATH.
__device__ __forceinline__ double ad_fmax(double a, float b) { return fmax(a, (double)b); }
__device__ __forceinline__ double ad_fmax(float a, double b) { return fmax((double)a, b); }
__device__ __forceinline__ double ad_fmin(double a, float b) { return fmin(a, (double)b); }
__device__ __forceinline__ double ad_fmin(float a, double b) { return fmin((double)a, b); }
__device__ __forceinline__ double ad_pow(double a, float b)  { return pow(a, (double)b); }
__device__ __forceinline__ double ad_pow(float a, double b)  { return pow((double)a, b); }

// Exact digamma psi(x) = d/dx ln(Gamma(x)) for x > 0
// Accurate to full IEEE-754 FP64 precision (< 1e-15 relative error).
template <typename T>
__device__ __forceinline__ T ad_digamma_scalar(T x) {
    T res = (T)0;
    while (x < (T)10) {
        res -= (T)1 / x;
        x += (T)1;
    }
    T inv = (T)1 / x;
    T inv2 = inv * inv;
    res += Math<T>::log_(x) - (T)0.5 * inv
         - inv2 * ( (T)(1.0 / 12.0)
         + inv2 * ( (T)(-1.0 / 120.0)
         + inv2 * ( (T)(1.0 / 252.0)
         + inv2 * ( (T)(-1.0 / 240.0)
         + inv2 * ( (T)(1.0 / 132.0)
         + inv2 * ( (T)(-691.0 / 32760.0)
         + inv2 * ( (T)(1.0 / 12.0) )))))));
    return res;
}

__device__ __forceinline__ float ad_tgamma_scalar(float x) { return tgammaf(x); }
__device__ __forceinline__ double ad_tgamma_scalar(double x) { return tgamma(x); }

__device__ __forceinline__ float ad_tgamma(float x) { return tgammaf(x); }
__device__ __forceinline__ double ad_tgamma(double x) { return tgamma(x); }

template <typename T>
__device__ __forceinline__ Dual<T> ad_tgamma(const Dual<T>& x) {
    T v = ad_tgamma_scalar(x.val);
    T dv = v * ad_digamma_scalar(x.val);
    return Dual<T>(v, x.d * dv);
}

template <typename T>
__device__ __forceinline__ RevVar<T> ad_tgamma(const RevVar<T>& x) {
    T v = ad_tgamma_scalar(x.val);
    if (x.idx < 0 || !x.tape) return RevVar<T>(v, -1, nullptr);
    T dv = v * ad_digamma_scalar(x.val);
    return RevVar<T>(v, x.tape->push_unary(x.idx, dv), x.tape);
}

// Explicit IEEE rounding intrinsics used in morr_polysvp
template <typename A, typename B>
__device__ __forceinline__ auto ad_fadd_rn(A a, B b) { return a + b; }
template <typename A, typename B>
__device__ __forceinline__ auto ad_fsub_rn(A a, B b) { return a - b; }
template <typename A, typename B>
__device__ __forceinline__ auto ad_fmul_rn(A a, B b) { return a * b; }
template <typename A, typename B>
__device__ __forceinline__ auto ad_fdiv_rn(A a, B b) { return a / b; }

} // namespace ad

#define tgammaf(x)       ad::ad_tgamma(x)
#define isfinite(x)      ad::ad_isfinite(x)
#define __fadd_rn(a, b)  ad::ad_fadd_rn((a), (b))
#define __fsub_rn(a, b)  ad::ad_fsub_rn((a), (b))
#define __fmul_rn(a, b)  ad::ad_fmul_rn((a), (b))
#define __fdiv_rn(a, b)  ad::ad_fdiv_rn((a), (b))
"""


def _extract_morrison_sections() -> tuple[str, str, str, str, str]:
    """Read literal morrison.cu and partition it into reusable device sections.

    Returns:
      (defines_block, core_helpers, sed_helpers, process_body, finalize_body)
    """
    src = _MORRISON_CU_PATH.read_text(encoding="utf-8")

    # 1. Defines block: up to `struct MorrMoments`
    idx_moments = src.index("struct MorrMoments")
    defines_block = src[:idx_moments]

    # 2. Core helpers: `struct MorrMoments` through end of `morr_process_level`
    idx_sed_nstep = src.index("__device__ int morr_sediment_nstep(")
    core_helpers = src[idx_moments:idx_sed_nstep]

    # 3. Sedimentation helpers: `morr_sediment_nstep` through end of `morr_sediment_pair`
    idx_proc_kern = src.index('extern "C" __global__\nvoid morrison_process_levels(')
    sed_helpers = src[idx_sed_nstep:idx_proc_kern]

    # 4. Process kernel: convert __global__ morrison_process_levels -> __device__ morrison_process_one
    idx_sed_impl = src.index("template <int KMAX>\n__device__ __forceinline__\nvoid morrison_sediment_impl(")
    proc_src = src[idx_proc_kern:idx_sed_impl]

    # 5. Finalize kernel: convert __global__ morrison_finalize_levels -> __device__ morrison_finalize_one
    idx_fin_kern = src.index('extern "C" __global__\nvoid morrison_finalize_levels(')
    fin_src = src[idx_fin_kern:]

    return defines_block, core_helpers, sed_helpers, proc_src, fin_src


def _adapt_helpers_for_ad(code: str) -> str:
    """Adapt explicit wide `double` locals/casts in overflow fallbacks to `real`
    so `real = Dual<T>` or `RevVar<T>` compiles cleanly and preserves derivatives.
    """
    # Replace `(double)` C-casts with empty (preserving operand AD type)
    out = code.replace("(double)", "")
    # Replace standalone `double` type keyword with `real`
    out = re.sub(r"\bdouble\b", "real", out)
    # Redirect double-precision math calls inside the overflow fallback blocks
    out = re.sub(r"(?<!\w)exp\(", "expf(", out)
    out = re.sub(r"(?<!\w)pow\(", "powf(", out)
    out = re.sub(r"(?<!\w)fmin\(", "fminf(", out)
    # Casts `(real)` on an already-`real` expression are redundant; keep them valid
    return out


def _kernel_to_single_cell_device(kern_src: str, orig_name: str, new_name: str) -> str:
    """Convert a 1-thread-per-cell __global__ kernel into a __device__ helper
    operating at `idx = 0` on caller-supplied single-element `real*` pointers.
    """
    out = kern_src.replace('extern "C" __global__', "__device__ __forceinline__")
    out = out.replace(f"void {orig_name}(", f"void {new_name}(")
    out = out.replace(
        "size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    if (idx >= (size_t)ncell) return;",
        "size_t idx = 0;\n    (void)ncell;",
    )
    return out


def _cuda_defines_block() -> str:
    lines = [f"#define {k} {float(v)!r}f" for k, v in CUDA_DEFINES.items()]
    lines.append("#define I3(k, j, i, ny, nx)  ((size_t)(k) * (ny) * (nx) + (size_t)(j) * (nx) + (i))")
    lines.append("#define IDX3(k, j, i)  I3(k, j, i, ny, nx)")
    return "\n".join(lines) + "\n"


def _build_ad_module_source(scalar_ctype: str, droplet_plane: bool) -> str:
    """Assemble the complete NVRTC C++17 source for Morrison TLM + ADJ + FP64-FWD."""
    ad_rev_hdr = _AD_REV_HEADER_PATH.read_text(encoding="utf-8")
    # Make Dual<T> division overflow/underflow-safe across full FP32 exponent range
    # (e.g. ll*ll*tgammaf(pg+4) ~ 7.5e23 in morr_terminal_velocity where b.val*b.val > FLT_MAX).
    ad_rev_hdr = ad_rev_hdr.replace(
        "__device__ __forceinline__ Dual& operator/=(const Dual& o) { d = (d * o.val - val * o.d) / (o.val * o.val); val /= o.val; return *this; }",
        "__device__ __forceinline__ Dual& operator/=(const Dual& o) { T v = val / o.val; d = (d - v * o.d) / o.val; val = v; return *this; }",
    )
    ad_rev_hdr = ad_rev_hdr.replace(
        "template <typename T> __device__ __forceinline__ Dual<T> operator/(const Dual<T>& a, const Dual<T>& b) { return Dual<T>(a.val / b.val, (a.d * b.val - a.val * b.d) / (b.val * b.val)); }",
        "template <typename T> __device__ __forceinline__ Dual<T> operator/(const Dual<T>& a, const Dual<T>& b) { T v = a.val / b.val; return Dual<T>(v, (a.d - v * b.d) / b.val); }",
    )
    ad_rev_hdr = ad_rev_hdr.replace(
        "template <typename T> __device__ __forceinline__ Dual<T> operator/(S a, const Dual<T>& b) { T iv = (T)1 / b.val; return Dual<T>((T)a * iv, -(T)a * b.d * iv * iv); }",
        "template <typename T> __device__ __forceinline__ Dual<T> operator/(S a, const Dual<T>& b) { T v = (T)a / b.val; return Dual<T>(v, -(v / b.val) * b.d); }",
    )
    defines_block, core_helpers, sed_helpers, proc_src, fin_src = _extract_morrison_sections()

    core_ad = _adapt_helpers_for_ad(core_helpers)
    proc_one = _kernel_to_single_cell_device(proc_src, "morrison_process_levels", "morrison_process_one")
    fin_one = _kernel_to_single_cell_device(fin_src, "morrison_finalize_levels", "morrison_finalize_one")

    # Separate morr_sediment_nstep (scalar-only) and morr_sediment_pair (AD + scalar)
    idx_pair = sed_helpers.index("template <int KMAX>\n__device__ __forceinline__ real morr_sediment_pair(")
    sed_pair_only = sed_helpers[idx_pair:]

    dp_macro = "#define MORR_DROPLET_PLANE 1\n" if droplet_plane else ""
    dp_param_decl = ", const SCALAR_T* __restrict__ nc_plane, int ncol" if droplet_plane else ""
    dp_tlm_param_decl = (
        ", const SCALAR_T* __restrict__ nc_plane, const SCALAR_T* __restrict__ d_nc_plane, int ncol"
        if droplet_plane else ""
    )
    dp_adj_param_decl = (
        ", const SCALAR_T* __restrict__ nc_plane, SCALAR_T* __restrict__ b_nc_plane, int ncol"
        if droplet_plane else ""
    )

    dp_fwd_arg = ", &ncp_v, 1" if droplet_plane else ""
    dp_fwd_load = "real ncp_v = nc_plane[cell % (size_t)ncol];" if droplet_plane else ""
    dp_tlm_load = (
        "real ncp_v(nc_plane[cell % (size_t)ncol], d_nc_plane ? d_nc_plane[cell % (size_t)ncol] : (SCALAR_T)0);"
        if droplet_plane else ""
    )
    dp_adj_load = (
        "real ncp_v = ad::RevVar<SCALAR_T>::input(tape, nc_plane[cell % (size_t)ncol]);\n"
        "    int id_ncp = ncp_v.idx;"
        if droplet_plane else ""
    )
    dp_adj_store = (
        "if (b_nc_plane) atomicAdd(&b_nc_plane[cell % (size_t)ncol], tape.grad_idx(id_ncp));"
        if droplet_plane else ""
    )

    wrappers = f"""
// ============================================================================
// Typedef-parameterized namespaces instantiated from literal morrison.cu
// ============================================================================
using SCALAR_T = {scalar_ctype};

namespace morr_scalar {{
typedef SCALAR_T real;
{core_ad}
{sed_helpers}
{proc_one}
{fin_one}
}} // namespace morr_scalar

namespace morr_dual {{
typedef ad::Dual<SCALAR_T> real;
{core_ad}
{sed_pair_only}
{proc_one}
{fin_one}
}} // namespace morr_dual

namespace morr_rev {{
typedef ad::RevVar<SCALAR_T> real;
{core_ad}
{sed_pair_only}
{proc_one}
{fin_one}
}} // namespace morr_rev

// ============================================================================
// 1. morrison_process_levels: SCALAR FWD, TLM (Dual), ADJ (RevTape, chunked)
// ============================================================================
extern "C" __global__
void morrison_process_levels_fwd_typed(
    SCALAR_T* __restrict__ theta, SCALAR_T* __restrict__ qv,
    SCALAR_T* __restrict__ qc, SCALAR_T* __restrict__ qr,
    SCALAR_T* __restrict__ qi, SCALAR_T* __restrict__ qs,
    SCALAR_T* __restrict__ qg, SCALAR_T* __restrict__ nc,
    SCALAR_T* __restrict__ nr, SCALAR_T* __restrict__ ni,
    SCALAR_T* __restrict__ ns, SCALAR_T* __restrict__ ng,
    const SCALAR_T* __restrict__ qrcuten,
    const SCALAR_T* __restrict__ qscuten,
    const SCALAR_T* __restrict__ qicuten,
    SCALAR_T* __restrict__ rho_in,
    const SCALAR_T* __restrict__ pii,
    const SCALAR_T* __restrict__ pressure,
    SCALAR_T* __restrict__ ice_to_snow_scratch,
    SCALAR_T* __restrict__ pgam_rho,
    SCALAR_T* __restrict__ acn,
    SCALAR_T* __restrict__ effc,
    SCALAR_T* __restrict__ effi,
    SCALAR_T* __restrict__ effs,
    SCALAR_T morr_ag, SCALAR_T morr_bg, SCALAR_T morr_rhog,
    SCALAR_T dt, int has_cu_tendencies, int ncell
    {dp_param_decl})
{{
    size_t cell = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= (size_t)ncell) return;
    using real = SCALAR_T;
    real th = theta[cell], qvk = qv[cell], qck = qc[cell], qrk = qr[cell];
    real qik = qi[cell], qsk = qs[cell], qgk = qg[cell];
    real nck = nc[cell], nrk = nr[cell], nik = ni[cell], nsk = ns[cell], ngk = ng[cell];
    real qrcu = has_cu_tendencies ? qrcuten[cell] : (real)0;
    real qscu = has_cu_tendencies ? qscuten[cell] : (real)0;
    real qicu = has_cu_tendencies ? qicuten[cell] : (real)0;
    real rho_v = (real)0, piik = pii[cell], pres = pressure[cell];
    real i2s_v = (real)0, pgam_v = (real)0, acn_v = (real)0;
    real effc_v = (real)0, effi_v = (real)0, effs_v = (real)0;
    {dp_fwd_load}
    morr_scalar::morrison_process_one(
        &th, &qvk, &qck, &qrk, &qik, &qsk, &qgk,
        &nck, &nrk, &nik, &nsk, &ngk,
        &qrcu, &qscu, &qicu, &rho_v, &piik, &pres,
        &i2s_v, &pgam_v, &acn_v, &effc_v, &effi_v, &effs_v,
        morr_ag, morr_bg, morr_rhog, dt, has_cu_tendencies, 1 {dp_fwd_arg});
    theta[cell] = th; qv[cell] = qvk; qc[cell] = qck; qr[cell] = qrk;
    qi[cell] = qik; qs[cell] = qsk; qg[cell] = qgk;
    nc[cell] = nck; nr[cell] = nrk; ni[cell] = nik; ns[cell] = nsk; ng[cell] = ngk;
    rho_in[cell] = rho_v; ice_to_snow_scratch[cell] = i2s_v;
    pgam_rho[cell] = pgam_v; acn[cell] = acn_v;
    effc[cell] = effc_v; effi[cell] = effi_v; effs[cell] = effs_v;
}}

extern "C" __global__
void morrison_process_levels_tlm(
    const SCALAR_T* __restrict__ theta, const SCALAR_T* __restrict__ qv,
    const SCALAR_T* __restrict__ qc, const SCALAR_T* __restrict__ qr,
    const SCALAR_T* __restrict__ qi, const SCALAR_T* __restrict__ qs,
    const SCALAR_T* __restrict__ qg, const SCALAR_T* __restrict__ nc,
    const SCALAR_T* __restrict__ nr, const SCALAR_T* __restrict__ ni,
    const SCALAR_T* __restrict__ ns, const SCALAR_T* __restrict__ ng,
    const SCALAR_T* __restrict__ qrcuten,
    const SCALAR_T* __restrict__ qscuten,
    const SCALAR_T* __restrict__ qicuten,
    const SCALAR_T* __restrict__ pii,
    const SCALAR_T* __restrict__ pressure,
    // tangent inputs (17)
    const SCALAR_T* __restrict__ d_theta, const SCALAR_T* __restrict__ d_qv,
    const SCALAR_T* __restrict__ d_qc, const SCALAR_T* __restrict__ d_qr,
    const SCALAR_T* __restrict__ d_qi, const SCALAR_T* __restrict__ d_qs,
    const SCALAR_T* __restrict__ d_qg, const SCALAR_T* __restrict__ d_nc,
    const SCALAR_T* __restrict__ d_nr, const SCALAR_T* __restrict__ d_ni,
    const SCALAR_T* __restrict__ d_ns, const SCALAR_T* __restrict__ d_ng,
    const SCALAR_T* __restrict__ d_qrcuten,
    const SCALAR_T* __restrict__ d_qscuten,
    const SCALAR_T* __restrict__ d_qicuten,
    const SCALAR_T* __restrict__ d_pii,
    const SCALAR_T* __restrict__ d_pressure,
    // tangent outputs (18)
    SCALAR_T* __restrict__ dy_theta, SCALAR_T* __restrict__ dy_qv,
    SCALAR_T* __restrict__ dy_qc, SCALAR_T* __restrict__ dy_qr,
    SCALAR_T* __restrict__ dy_qi, SCALAR_T* __restrict__ dy_qs,
    SCALAR_T* __restrict__ dy_qg, SCALAR_T* __restrict__ dy_nc,
    SCALAR_T* __restrict__ dy_nr, SCALAR_T* __restrict__ dy_ni,
    SCALAR_T* __restrict__ dy_ns, SCALAR_T* __restrict__ dy_ng,
    SCALAR_T* __restrict__ dy_rho_in, SCALAR_T* __restrict__ dy_pgam_rho,
    SCALAR_T* __restrict__ dy_acn, SCALAR_T* __restrict__ dy_effc,
    SCALAR_T* __restrict__ dy_effi, SCALAR_T* __restrict__ dy_effs,
    SCALAR_T morr_ag, SCALAR_T morr_bg, SCALAR_T morr_rhog,
    SCALAR_T dt, int has_cu_tendencies, int ncell
    {dp_tlm_param_decl})
{{
    size_t cell = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= (size_t)ncell) return;
    using real = ad::Dual<SCALAR_T>;
    real th(theta[cell], d_theta[cell]);
    real qvk(qv[cell], d_qv[cell]);
    real qck(qc[cell], d_qc[cell]);
    real qrk(qr[cell], d_qr[cell]);
    real qik(qi[cell], d_qi[cell]);
    real qsk(qs[cell], d_qs[cell]);
    real qgk(qg[cell], d_qg[cell]);
    real nck(nc[cell], d_nc[cell]);
    real nrk(nr[cell], d_nr[cell]);
    real nik(ni[cell], d_ni[cell]);
    real nsk(ns[cell], d_ns[cell]);
    real ngk(ng[cell], d_ng[cell]);
    real qrcu = has_cu_tendencies ? real(qrcuten[cell], d_qrcuten[cell]) : real((SCALAR_T)0);
    real qscu = has_cu_tendencies ? real(qscuten[cell], d_qscuten[cell]) : real((SCALAR_T)0);
    real qicu = has_cu_tendencies ? real(qicuten[cell], d_qicuten[cell]) : real((SCALAR_T)0);
    real rho_v((SCALAR_T)0);
    real piik(pii[cell], d_pii[cell]);
    real pres(pressure[cell], d_pressure[cell]);
    real i2s_v((SCALAR_T)0), pgam_v((SCALAR_T)0), acn_v((SCALAR_T)0);
    real effc_v((SCALAR_T)0), effi_v((SCALAR_T)0), effs_v((SCALAR_T)0);
    {dp_tlm_load}
    morr_dual::morrison_process_one(
        &th, &qvk, &qck, &qrk, &qik, &qsk, &qgk,
        &nck, &nrk, &nik, &nsk, &ngk,
        &qrcu, &qscu, &qicu, &rho_v, &piik, &pres,
        &i2s_v, &pgam_v, &acn_v, &effc_v, &effi_v, &effs_v,
        real(morr_ag), real(morr_bg), real(morr_rhog), real(dt),
        has_cu_tendencies, 1 {dp_fwd_arg});
    dy_theta[cell] = th.d; dy_qv[cell] = qvk.d; dy_qc[cell] = qck.d; dy_qr[cell] = qrk.d;
    dy_qi[cell] = qik.d; dy_qs[cell] = qsk.d; dy_qg[cell] = qgk.d;
    dy_nc[cell] = nck.d; dy_nr[cell] = nrk.d; dy_ni[cell] = nik.d;
    dy_ns[cell] = nsk.d; dy_ng[cell] = ngk.d;
    dy_rho_in[cell] = rho_v.d; dy_pgam_rho[cell] = pgam_v.d; dy_acn[cell] = acn_v.d;
    dy_effc[cell] = effc_v.d; dy_effi[cell] = effi_v.d; dy_effs[cell] = effs_v.d;
}}

extern "C" __global__
void morrison_process_levels_adj_chunk(
    const SCALAR_T* __restrict__ theta, const SCALAR_T* __restrict__ qv,
    const SCALAR_T* __restrict__ qc, const SCALAR_T* __restrict__ qr,
    const SCALAR_T* __restrict__ qi, const SCALAR_T* __restrict__ qs,
    const SCALAR_T* __restrict__ qg, const SCALAR_T* __restrict__ nc,
    const SCALAR_T* __restrict__ nr, const SCALAR_T* __restrict__ ni,
    const SCALAR_T* __restrict__ ns, const SCALAR_T* __restrict__ ng,
    const SCALAR_T* __restrict__ qrcuten,
    const SCALAR_T* __restrict__ qscuten,
    const SCALAR_T* __restrict__ qicuten,
    const SCALAR_T* __restrict__ pii,
    const SCALAR_T* __restrict__ pressure,
    // output adjoints (18)
    const SCALAR_T* __restrict__ by_theta, const SCALAR_T* __restrict__ by_qv,
    const SCALAR_T* __restrict__ by_qc, const SCALAR_T* __restrict__ by_qr,
    const SCALAR_T* __restrict__ by_qi, const SCALAR_T* __restrict__ by_qs,
    const SCALAR_T* __restrict__ by_qg, const SCALAR_T* __restrict__ by_nc,
    const SCALAR_T* __restrict__ by_nr, const SCALAR_T* __restrict__ by_ni,
    const SCALAR_T* __restrict__ by_ns, const SCALAR_T* __restrict__ by_ng,
    const SCALAR_T* __restrict__ by_rho_in, const SCALAR_T* __restrict__ by_pgam_rho,
    const SCALAR_T* __restrict__ by_acn, const SCALAR_T* __restrict__ by_effc,
    const SCALAR_T* __restrict__ by_effi, const SCALAR_T* __restrict__ by_effs,
    // input adjoints out (17)
    SCALAR_T* __restrict__ bx_theta, SCALAR_T* __restrict__ bx_qv,
    SCALAR_T* __restrict__ bx_qc, SCALAR_T* __restrict__ bx_qr,
    SCALAR_T* __restrict__ bx_qi, SCALAR_T* __restrict__ bx_qs,
    SCALAR_T* __restrict__ bx_qg, SCALAR_T* __restrict__ bx_nc,
    SCALAR_T* __restrict__ bx_nr, SCALAR_T* __restrict__ bx_ni,
    SCALAR_T* __restrict__ bx_ns, SCALAR_T* __restrict__ bx_ng,
    SCALAR_T* __restrict__ bx_qrcuten,
    SCALAR_T* __restrict__ bx_qscuten,
    SCALAR_T* __restrict__ bx_qicuten,
    SCALAR_T* __restrict__ bx_pii,
    SCALAR_T* __restrict__ bx_pressure,
    // tape buffers
    ad::TapeNode<SCALAR_T>* __restrict__ tape_nodes,
    SCALAR_T* __restrict__ tape_adj,
    int max_nodes, int* __restrict__ ovf, int* __restrict__ max_top_out,
    SCALAR_T morr_ag, SCALAR_T morr_bg, SCALAR_T morr_rhog,
    SCALAR_T dt, int has_cu_tendencies,
    int cell_start, int chunk_len, int ncell
    {dp_adj_param_decl})
{{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= chunk_len) return;
    size_t cell = (size_t)(cell_start + tid);
    if (cell >= (size_t)ncell) return;

    ad::RevTape<SCALAR_T> tape;
    tape.init(tape_nodes, tape_adj, max_nodes, (long long)tid, ovf);

    using real = ad::RevVar<SCALAR_T>;
    real th  = real::input(tape, theta[cell]);   int id_th  = th.idx;
    real qvk = real::input(tape, qv[cell]);      int id_qv  = qvk.idx;
    real qck = real::input(tape, qc[cell]);      int id_qc  = qck.idx;
    real qrk = real::input(tape, qr[cell]);      int id_qr  = qrk.idx;
    real qik = real::input(tape, qi[cell]);      int id_qi  = qik.idx;
    real qsk = real::input(tape, qs[cell]);      int id_qs  = qsk.idx;
    real qgk = real::input(tape, qg[cell]);      int id_qg  = qgk.idx;
    real nck = real::input(tape, nc[cell]);      int id_nc  = nck.idx;
    real nrk = real::input(tape, nr[cell]);      int id_nr  = nrk.idx;
    real nik = real::input(tape, ni[cell]);      int id_ni  = nik.idx;
    real nsk = real::input(tape, ns[cell]);      int id_ns  = nsk.idx;
    real ngk = real::input(tape, ng[cell]);      int id_ng  = ngk.idx;
    real qrcu((SCALAR_T)0), qscu((SCALAR_T)0), qicu((SCALAR_T)0);
    int id_qrcu = -1, id_qscu = -1, id_qicu = -1;
    if (has_cu_tendencies) {{
        qrcu = real::input(tape, qrcuten[cell]); id_qrcu = qrcu.idx;
        qscu = real::input(tape, qscuten[cell]); id_qscu = qscu.idx;
        qicu = real::input(tape, qicuten[cell]); id_qicu = qicu.idx;
    }}
    real piik = real::input(tape, pii[cell]);      int id_pii  = piik.idx;
    real pres = real::input(tape, pressure[cell]); int id_pres = pres.idx;
    real rho_v((SCALAR_T)0), i2s_v((SCALAR_T)0), pgam_v((SCALAR_T)0), acn_v((SCALAR_T)0);
    real effc_v((SCALAR_T)0), effi_v((SCALAR_T)0), effs_v((SCALAR_T)0);
    {dp_adj_load}

    morr_rev::morrison_process_one(
        &th, &qvk, &qck, &qrk, &qik, &qsk, &qgk,
        &nck, &nrk, &nik, &nsk, &ngk,
        &qrcu, &qscu, &qicu, &rho_v, &piik, &pres,
        &i2s_v, &pgam_v, &acn_v, &effc_v, &effi_v, &effs_v,
        real(morr_ag), real(morr_bg), real(morr_rhog), real(dt),
        has_cu_tendencies, 1 {dp_fwd_arg});

    if (max_top_out) atomicMax(max_top_out, tape.top);

    tape.zero_adj();
    tape.seed_idx(th.idx,     by_theta[cell]);
    tape.seed_idx(qvk.idx,    by_qv[cell]);
    tape.seed_idx(qck.idx,    by_qc[cell]);
    tape.seed_idx(qrk.idx,    by_qr[cell]);
    tape.seed_idx(qik.idx,    by_qi[cell]);
    tape.seed_idx(qsk.idx,    by_qs[cell]);
    tape.seed_idx(qgk.idx,    by_qg[cell]);
    tape.seed_idx(nck.idx,    by_nc[cell]);
    tape.seed_idx(nrk.idx,    by_nr[cell]);
    tape.seed_idx(nik.idx,    by_ni[cell]);
    tape.seed_idx(nsk.idx,    by_ns[cell]);
    tape.seed_idx(ngk.idx,    by_ng[cell]);
    tape.seed_idx(rho_v.idx,  by_rho_in[cell]);
    tape.seed_idx(pgam_v.idx, by_pgam_rho[cell]);
    tape.seed_idx(acn_v.idx,  by_acn[cell]);
    tape.seed_idx(effc_v.idx, by_effc[cell]);
    tape.seed_idx(effi_v.idx, by_effi[cell]);
    tape.seed_idx(effs_v.idx, by_effs[cell]);
    tape.reverse();

    bx_theta[cell] = tape.grad_idx(id_th);
    bx_qv[cell]    = tape.grad_idx(id_qv);
    bx_qc[cell]    = tape.grad_idx(id_qc);
    bx_qr[cell]    = tape.grad_idx(id_qr);
    bx_qi[cell]    = tape.grad_idx(id_qi);
    bx_qs[cell]    = tape.grad_idx(id_qs);
    bx_qg[cell]    = tape.grad_idx(id_qg);
    bx_nc[cell]    = tape.grad_idx(id_nc);
    bx_nr[cell]    = tape.grad_idx(id_nr);
    bx_ni[cell]    = tape.grad_idx(id_ni);
    bx_ns[cell]    = tape.grad_idx(id_ns);
    bx_ng[cell]    = tape.grad_idx(id_ng);
    if (bx_qrcuten) bx_qrcuten[cell] = has_cu_tendencies ? tape.grad_idx(id_qrcu) : (SCALAR_T)0;
    if (bx_qscuten) bx_qscuten[cell] = has_cu_tendencies ? tape.grad_idx(id_qscu) : (SCALAR_T)0;
    if (bx_qicuten) bx_qicuten[cell] = has_cu_tendencies ? tape.grad_idx(id_qicu) : (SCALAR_T)0;
    bx_pii[cell]      = tape.grad_idx(id_pii);
    bx_pressure[cell] = tape.grad_idx(id_pres);
    {dp_adj_store}
}}

// ============================================================================
// 2. morrison_sediment_{{64,256}}: nstep query, SCALAR FWD, TLM, ADJ
// ============================================================================
extern "C" __global__
void morrison_sediment_max_nstep(
    const SCALAR_T* __restrict__ qc, const SCALAR_T* __restrict__ qr,
    const SCALAR_T* __restrict__ qi, const SCALAR_T* __restrict__ qs,
    const SCALAR_T* __restrict__ qg, const SCALAR_T* __restrict__ nc,
    const SCALAR_T* __restrict__ nr, const SCALAR_T* __restrict__ ni,
    const SCALAR_T* __restrict__ ns, const SCALAR_T* __restrict__ ng,
    const SCALAR_T* __restrict__ cloud_nc, const SCALAR_T* __restrict__ pgam_rho,
    const SCALAR_T* __restrict__ acn, const SCALAR_T* __restrict__ rho_in,
    const SCALAR_T* __restrict__ dz,
    SCALAR_T dt, SCALAR_T morr_ag, SCALAR_T morr_bg, SCALAR_T morr_rhog,
    int nz, int ny, int nx, int* __restrict__ max_nstep_out)
{{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ny * nx) return;
    int j = col / nx;
    int i = col - j * nx;
    int nstep = morr_scalar::morr_sediment_nstep(
        qc, qr, qi, qs, qg, nc, nr, ni, ns, ng,
        cloud_nc, pgam_rho, acn, rho_in, dz,
        j, i, nz, ny, nx, dt, morr_ag, morr_bg, morr_rhog);
    atomicMax(max_nstep_out, nstep);
}}

template <int KMAX>
__device__ __forceinline__
void morrison_sediment_fwd_typed_impl(
    SCALAR_T* __restrict__ qc, SCALAR_T* __restrict__ qr,
    SCALAR_T* __restrict__ qi, SCALAR_T* __restrict__ qs,
    SCALAR_T* __restrict__ qg, SCALAR_T* __restrict__ nc,
    SCALAR_T* __restrict__ nr, SCALAR_T* __restrict__ ni,
    SCALAR_T* __restrict__ ns, SCALAR_T* __restrict__ ng,
    const SCALAR_T* __restrict__ cloud_nc, const SCALAR_T* __restrict__ pgam_rho,
    const SCALAR_T* __restrict__ acn, const SCALAR_T* __restrict__ pressure,
    const SCALAR_T* __restrict__ rho_in, const SCALAR_T* __restrict__ dz,
    SCALAR_T* __restrict__ rainnc, SCALAR_T* __restrict__ rainncv,
    SCALAR_T* __restrict__ snownc, SCALAR_T* __restrict__ snowncv,
    SCALAR_T* __restrict__ graupelnc, SCALAR_T* __restrict__ graupelncv,
    SCALAR_T* __restrict__ sr,
    SCALAR_T dt, SCALAR_T morr_ag, SCALAR_T morr_bg, SCALAR_T morr_rhog,
    int nz, int ny, int nx)
{{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ny * nx) return;
    int j = col / nx;
    int i = col - j * nx;
    int nstep = morr_scalar::morr_sediment_nstep(
        qc, qr, qi, qs, qg, nc, nr, ni, ns, ng,
        cloud_nc, pgam_rho, acn, rho_in, dz,
        j, i, nz, ny, nx, dt, morr_ag, morr_bg, morr_rhog);
    SCALAR_T out_c = morr_scalar::morr_sediment_pair<KMAX>(
        qc, nc, cloud_nc, pgam_rho, acn, pressure, rho_in, dz,
        j, i, nz, ny, nx, 0, dt, nstep, morr_ag, morr_bg, morr_rhog);
    SCALAR_T out_r = morr_scalar::morr_sediment_pair<KMAX>(
        qr, nr, nullptr, pgam_rho, acn, pressure, rho_in, dz,
        j, i, nz, ny, nx, 1, dt, nstep, morr_ag, morr_bg, morr_rhog);
    SCALAR_T out_i = morr_scalar::morr_sediment_pair<KMAX>(
        qi, ni, nullptr, pgam_rho, acn, pressure, rho_in, dz,
        j, i, nz, ny, nx, 2, dt, nstep, morr_ag, morr_bg, morr_rhog);
    SCALAR_T out_s = morr_scalar::morr_sediment_pair<KMAX>(
        qs, ns, nullptr, pgam_rho, acn, pressure, rho_in, dz,
        j, i, nz, ny, nx, 3, dt, nstep, morr_ag, morr_bg, morr_rhog);
    SCALAR_T out_g = morr_scalar::morr_sediment_pair<KMAX>(
        qg, ng, nullptr, pgam_rho, acn, pressure, rho_in, dz,
        j, i, nz, ny, nx, 4, dt, nstep, morr_ag, morr_bg, morr_rhog);
    size_t sidx = (size_t)j * nx + i;
    SCALAR_T total = out_c + out_r + out_i + out_s + out_g;
    SCALAR_T snow = out_i + out_s;
    rainncv[sidx] = total;
    snowncv[sidx] = snow;
    graupelncv[sidx] = out_g;
    rainnc[sidx] += total;
    snownc[sidx] += snow;
    graupelnc[sidx] += out_g;
    sr[sidx] = (snow + out_g) / (total + (SCALAR_T)1.0e-12f);
}}

template <int KMAX>
__device__ __forceinline__
void morrison_sediment_tlm_impl(
    const SCALAR_T* __restrict__ qc, const SCALAR_T* __restrict__ qr,
    const SCALAR_T* __restrict__ qi, const SCALAR_T* __restrict__ qs,
    const SCALAR_T* __restrict__ qg, const SCALAR_T* __restrict__ nc,
    const SCALAR_T* __restrict__ nr, const SCALAR_T* __restrict__ ni,
    const SCALAR_T* __restrict__ ns, const SCALAR_T* __restrict__ ng,
    const SCALAR_T* __restrict__ cloud_nc, const SCALAR_T* __restrict__ pgam_rho,
    const SCALAR_T* __restrict__ acn, const SCALAR_T* __restrict__ pressure,
    const SCALAR_T* __restrict__ rho_in, const SCALAR_T* __restrict__ dz,
    const SCALAR_T* __restrict__ rainnc, const SCALAR_T* __restrict__ snownc,
    const SCALAR_T* __restrict__ graupelnc,
    // tangent inputs (19)
    const SCALAR_T* __restrict__ d_qc, const SCALAR_T* __restrict__ d_qr,
    const SCALAR_T* __restrict__ d_qi, const SCALAR_T* __restrict__ d_qs,
    const SCALAR_T* __restrict__ d_qg, const SCALAR_T* __restrict__ d_nc,
    const SCALAR_T* __restrict__ d_nr, const SCALAR_T* __restrict__ d_ni,
    const SCALAR_T* __restrict__ d_ns, const SCALAR_T* __restrict__ d_ng,
    const SCALAR_T* __restrict__ d_cloud_nc, const SCALAR_T* __restrict__ d_pgam_rho,
    const SCALAR_T* __restrict__ d_acn, const SCALAR_T* __restrict__ d_pressure,
    const SCALAR_T* __restrict__ d_rho_in, const SCALAR_T* __restrict__ d_dz,
    const SCALAR_T* __restrict__ d_rainnc, const SCALAR_T* __restrict__ d_snownc,
    const SCALAR_T* __restrict__ d_graupelnc,
    // tangent outputs (17)
    SCALAR_T* __restrict__ dy_qc, SCALAR_T* __restrict__ dy_qr,
    SCALAR_T* __restrict__ dy_qi, SCALAR_T* __restrict__ dy_qs,
    SCALAR_T* __restrict__ dy_qg, SCALAR_T* __restrict__ dy_nc,
    SCALAR_T* __restrict__ dy_nr, SCALAR_T* __restrict__ dy_ni,
    SCALAR_T* __restrict__ dy_ns, SCALAR_T* __restrict__ dy_ng,
    SCALAR_T* __restrict__ dy_rainnc, SCALAR_T* __restrict__ dy_rainncv,
    SCALAR_T* __restrict__ dy_snownc, SCALAR_T* __restrict__ dy_snowncv,
    SCALAR_T* __restrict__ dy_graupelnc, SCALAR_T* __restrict__ dy_graupelncv,
    SCALAR_T* __restrict__ dy_sr,
    SCALAR_T dt, SCALAR_T morr_ag, SCALAR_T morr_bg, SCALAR_T morr_rhog,
    int nz, int ny, int nx)
{{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ny * nx) return;
    int j = col / nx;
    int i = col - j * nx;
    int nstep = morr_scalar::morr_sediment_nstep(
        qc, qr, qi, qs, qg, nc, nr, ni, ns, ng,
        cloud_nc, pgam_rho, acn, rho_in, dz,
        j, i, nz, ny, nx, dt, morr_ag, morr_bg, morr_rhog);

    using real = ad::Dual<SCALAR_T>;
    real pgam_c[KMAX], acn_c[KMAX], pres_c[KMAX], rho_c[KMAX], dz_c[KMAX], cld_nc_c[KMAX];
    for (int k = 0; k < nz; ++k) {{
        size_t idx = IDX3(k, j, i);
        pgam_c[k]   = real(pgam_rho[idx], d_pgam_rho[idx]);
        acn_c[k]    = real(acn[idx], d_acn[idx]);
        pres_c[k]   = real(pressure[idx], d_pressure[idx]);
        rho_c[k]    = real(rho_in[idx], d_rho_in[idx]);
        dz_c[k]     = real(dz[idx], d_dz[idx]);
        cld_nc_c[k] = real(cloud_nc[idx], d_cloud_nc[idx]);
    }}

    const SCALAR_T* mass_in[5]   = {{qc, qr, qi, qs, qg}};
    const SCALAR_T* d_mass_in[5] = {{d_qc, d_qr, d_qi, d_qs, d_qg}};
    const SCALAR_T* num_in[5]    = {{nc, nr, ni, ns, ng}};
    const SCALAR_T* d_num_in[5]  = {{d_nc, d_nr, d_ni, d_ns, d_ng}};
    SCALAR_T* dy_mass_out[5]     = {{dy_qc, dy_qr, dy_qi, dy_qs, dy_qg}};
    SCALAR_T* dy_num_out[5]      = {{dy_nc, dy_nr, dy_ni, dy_ns, dy_ng}};

    real outs[5];
    real mass_c[KMAX], num_c[KMAX];
    for (int kind = 0; kind < 5; ++kind) {{
        for (int k = 0; k < nz; ++k) {{
            size_t idx = IDX3(k, j, i);
            mass_c[k] = real(mass_in[kind][idx], d_mass_in[kind][idx]);
            num_c[k]  = real(num_in[kind][idx],  d_num_in[kind][idx]);
        }}
        outs[kind] = morr_dual::morr_sediment_pair<KMAX>(
            mass_c, num_c, (kind == 0 ? cld_nc_c : nullptr),
            pgam_c, acn_c, pres_c, rho_c, dz_c,
            0, 0, nz, 1, 1, kind, real(dt), nstep,
            real(morr_ag), real(morr_bg), real(morr_rhog));
        for (int k = 0; k < nz; ++k) {{
            size_t idx = IDX3(k, j, i);
            dy_mass_out[kind][idx] = mass_c[k].d;
            dy_num_out[kind][idx]  = num_c[k].d;
        }}
    }}

    size_t sidx = (size_t)j * nx + i;
    real total = outs[0] + outs[1] + outs[2] + outs[3] + outs[4];
    real snow = outs[2] + outs[3];
    real out_g = outs[4];
    real rnc(rainnc[sidx], d_rainnc[sidx]);
    real snc(snownc[sidx], d_snownc[sidx]);
    real gnc(graupelnc[sidx], d_graupelnc[sidx]);
    real sr_v = (snow + out_g) / (total + (SCALAR_T)1.0e-12f);

    dy_rainncv[sidx]    = total.d;
    dy_snowncv[sidx]    = snow.d;
    dy_graupelncv[sidx] = out_g.d;
    dy_rainnc[sidx]     = (rnc + total).d;
    dy_snownc[sidx]     = (snc + snow).d;
    dy_graupelnc[sidx]  = (gnc + out_g).d;
    dy_sr[sidx]         = sr_v.d;
}}

template <int KMAX>
__device__ __forceinline__
void morrison_sediment_adj_chunk_impl(
    const SCALAR_T* __restrict__ qc, const SCALAR_T* __restrict__ qr,
    const SCALAR_T* __restrict__ qi, const SCALAR_T* __restrict__ qs,
    const SCALAR_T* __restrict__ qg, const SCALAR_T* __restrict__ nc,
    const SCALAR_T* __restrict__ nr, const SCALAR_T* __restrict__ ni,
    const SCALAR_T* __restrict__ ns, const SCALAR_T* __restrict__ ng,
    const SCALAR_T* __restrict__ cloud_nc, const SCALAR_T* __restrict__ pgam_rho,
    const SCALAR_T* __restrict__ acn, const SCALAR_T* __restrict__ pressure,
    const SCALAR_T* __restrict__ rho_in, const SCALAR_T* __restrict__ dz,
    // output adjoints (17)
    const SCALAR_T* __restrict__ by_qc, const SCALAR_T* __restrict__ by_qr,
    const SCALAR_T* __restrict__ by_qi, const SCALAR_T* __restrict__ by_qs,
    const SCALAR_T* __restrict__ by_qg, const SCALAR_T* __restrict__ by_nc,
    const SCALAR_T* __restrict__ by_nr, const SCALAR_T* __restrict__ by_ni,
    const SCALAR_T* __restrict__ by_ns, const SCALAR_T* __restrict__ by_ng,
    const SCALAR_T* __restrict__ by_rainnc, const SCALAR_T* __restrict__ by_rainncv,
    const SCALAR_T* __restrict__ by_snownc, const SCALAR_T* __restrict__ by_snowncv,
    const SCALAR_T* __restrict__ by_graupelnc, const SCALAR_T* __restrict__ by_graupelncv,
    const SCALAR_T* __restrict__ by_sr,
    // input adjoints out (19)
    SCALAR_T* __restrict__ bx_qc, SCALAR_T* __restrict__ bx_qr,
    SCALAR_T* __restrict__ bx_qi, SCALAR_T* __restrict__ bx_qs,
    SCALAR_T* __restrict__ bx_qg, SCALAR_T* __restrict__ bx_nc,
    SCALAR_T* __restrict__ bx_nr, SCALAR_T* __restrict__ bx_ni,
    SCALAR_T* __restrict__ bx_ns, SCALAR_T* __restrict__ bx_ng,
    SCALAR_T* __restrict__ bx_cloud_nc, SCALAR_T* __restrict__ bx_pgam_rho,
    SCALAR_T* __restrict__ bx_acn, SCALAR_T* __restrict__ bx_pressure,
    SCALAR_T* __restrict__ bx_rho_in, SCALAR_T* __restrict__ bx_dz,
    SCALAR_T* __restrict__ bx_rainnc, SCALAR_T* __restrict__ bx_snownc,
    SCALAR_T* __restrict__ bx_graupelnc,
    // tape buffers
    ad::TapeNode<SCALAR_T>* __restrict__ tape_nodes,
    SCALAR_T* __restrict__ tape_adj,
    int max_nodes, int* __restrict__ ovf, int* __restrict__ max_top_out,
    SCALAR_T dt, SCALAR_T morr_ag, SCALAR_T morr_bg, SCALAR_T morr_rhog,
    int nz, int ny, int nx, int col_start, int chunk_cols)
{{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= chunk_cols) return;
    int col = col_start + tid;
    if (col >= ny * nx) return;
    int j = col / nx;
    int i = col - j * nx;

    int nstep = morr_scalar::morr_sediment_nstep(
        qc, qr, qi, qs, qg, nc, nr, ni, ns, ng,
        cloud_nc, pgam_rho, acn, rho_in, dz,
        j, i, nz, ny, nx, dt, morr_ag, morr_bg, morr_rhog);

    // 1. Cheap scalar pass on local column arrays to obtain primal out_0..out_4
    //    (needed solely for exact derivative of sr = (snow + out_g)/(total + 1e-12)).
    SCALAR_T pgam_s[KMAX], acn_s[KMAX], pres_s[KMAX], rho_s[KMAX], dz_s[KMAX], cld_s[KMAX];
    for (int k = 0; k < nz; ++k) {{
        size_t idx = IDX3(k, j, i);
        pgam_s[k] = pgam_rho[idx];
        acn_s[k]  = acn[idx];
        pres_s[k] = pressure[idx];
        rho_s[k]  = rho_in[idx];
        dz_s[k]   = dz[idx];
        cld_s[k]  = cloud_nc[idx];
        bx_pgam_rho[idx] = (SCALAR_T)0;
        bx_acn[idx]      = (SCALAR_T)0;
        bx_pressure[idx] = (SCALAR_T)0;
        bx_rho_in[idx]   = (SCALAR_T)0;
        bx_dz[idx]       = (SCALAR_T)0;
    }}

    const SCALAR_T* mass_in[5] = {{qc, qr, qi, qs, qg}};
    const SCALAR_T* num_in[5]  = {{nc, nr, ni, ns, ng}};
    const SCALAR_T* by_mass[5] = {{by_qc, by_qr, by_qi, by_qs, by_qg}};
    const SCALAR_T* by_num[5]  = {{by_nc, by_nr, by_ni, by_ns, by_ng}};
    SCALAR_T* bx_mass[5]       = {{bx_qc, bx_qr, bx_qi, bx_qs, bx_qg}};
    SCALAR_T* bx_num[5]        = {{bx_nc, bx_nr, bx_ni, bx_ns, bx_ng}};

    SCALAR_T out_val[5];
    {{
        SCALAR_T ms[KMAX], ns_arr[KMAX];
        for (int kind = 0; kind < 5; ++kind) {{
            for (int k = 0; k < nz; ++k) {{
                size_t idx = IDX3(k, j, i);
                ms[k]     = mass_in[kind][idx];
                ns_arr[k] = num_in[kind][idx];
            }}
            out_val[kind] = morr_scalar::morr_sediment_pair<KMAX>(
                ms, ns_arr, (kind == 0 ? cld_s : nullptr),
                pgam_s, acn_s, pres_s, rho_s, dz_s,
                0, 0, nz, 1, 1, kind, dt, nstep, morr_ag, morr_bg, morr_rhog);
        }}
    }}

    // Adjoint of surface precipitation combination (lines 1209-1217)
    size_t sidx = (size_t)j * nx + i;
    SCALAR_T total = out_val[0] + out_val[1] + out_val[2] + out_val[3] + out_val[4];
    SCALAR_T frozen = out_val[2] + out_val[3] + out_val[4];
    SCALAR_T denom = total + (SCALAR_T)1.0e-12f;
    SCALAR_T sr_b = by_sr[sidx];
    SCALAR_T dsr_dfrozen = sr_b / denom;
    SCALAR_T dsr_dtotal  = -sr_b * frozen / (denom * denom);

    SCALAR_T total_b = by_rainncv[sidx] + by_rainnc[sidx] + dsr_dtotal;
    SCALAR_T snow_b  = by_snowncv[sidx] + by_snownc[sidx] + dsr_dfrozen;
    SCALAR_T out_b[5];
    out_b[0] = total_b;
    out_b[1] = total_b;
    out_b[2] = total_b + snow_b;
    out_b[3] = total_b + snow_b;
    out_b[4] = total_b + by_graupelncv[sidx] + by_graupelnc[sidx] + dsr_dfrozen;

    bx_rainnc[sidx]    = by_rainnc[sidx];
    bx_snownc[sidx]    = by_snownc[sidx];
    bx_graupelnc[sidx] = by_graupelnc[sidx];

    // 2. Per-species reverse sweep reusing the SAME per-thread RevTape (5x VRAM savings)
    ad::RevTape<SCALAR_T> tape;
    tape.init(tape_nodes, tape_adj, max_nodes, (long long)tid, ovf);

    using real = ad::RevVar<SCALAR_T>;
    real mass_c[KMAX], num_c[KMAX], cld_c[KMAX];
    real pgam_c[KMAX], acn_c[KMAX], pres_c[KMAX], rho_c[KMAX], dz_c[KMAX];
    int id_m[KMAX], id_n[KMAX], id_cld[KMAX];
    int id_pgam[KMAX], id_acn[KMAX], id_rho[KMAX], id_dz[KMAX];

    for (int kind = 0; kind < 5; ++kind) {{
        tape.top = 0;
        for (int k = 0; k < nz; ++k) {{
            size_t idx = IDX3(k, j, i);
            mass_c[k] = real::input(tape, mass_in[kind][idx]); id_m[k]    = mass_c[k].idx;
            num_c[k]  = real::input(tape, num_in[kind][idx]);  id_n[k]    = num_c[k].idx;
            pgam_c[k] = real::input(tape, pgam_s[k]);          id_pgam[k] = pgam_c[k].idx;
            acn_c[k]  = real::input(tape, acn_s[k]);           id_acn[k]  = acn_c[k].idx;
            pres_c[k] = real(pres_s[k]);
            rho_c[k]  = real::input(tape, rho_s[k]);           id_rho[k]  = rho_c[k].idx;
            dz_c[k]   = real::input(tape, dz_s[k]);            id_dz[k]   = dz_c[k].idx;
            if (kind == 0) {{
                cld_c[k]  = real::input(tape, cld_s[k]);       id_cld[k]  = cld_c[k].idx;
            }}
        }}
        real out_r = morr_rev::morr_sediment_pair<KMAX>(
            mass_c, num_c, (kind == 0 ? cld_c : nullptr),
            pgam_c, acn_c, pres_c, rho_c, dz_c,
            0, 0, nz, 1, 1, kind, real(dt), nstep,
            real(morr_ag), real(morr_bg), real(morr_rhog));

        if (max_top_out) atomicMax(max_top_out, tape.top);

        tape.zero_adj();
        tape.seed_idx(out_r.idx, out_b[kind]);
        for (int k = 0; k < nz; ++k) {{
            size_t idx = IDX3(k, j, i);
            tape.seed_idx(mass_c[k].idx, by_mass[kind][idx]);
            tape.seed_idx(num_c[k].idx,  by_num[kind][idx]);
        }}
        tape.reverse();

        for (int k = 0; k < nz; ++k) {{
            size_t idx = IDX3(k, j, i);
            bx_mass[kind][idx]  = tape.grad_idx(id_m[k]);
            bx_num[kind][idx]   = tape.grad_idx(id_n[k]);
            if (kind == 0) bx_cloud_nc[idx] = tape.grad_idx(id_cld[k]);
            bx_pgam_rho[idx] += tape.grad_idx(id_pgam[k]);
            bx_acn[idx]      += tape.grad_idx(id_acn[k]);
            bx_rho_in[idx]   += tape.grad_idx(id_rho[k]);
            bx_dz[idx]       += tape.grad_idx(id_dz[k]);
        }}
    }}
}}

#define SED_FWD_PARAMS \
    SCALAR_T* __restrict__ qc, SCALAR_T* __restrict__ qr, \
    SCALAR_T* __restrict__ qi, SCALAR_T* __restrict__ qs, \
    SCALAR_T* __restrict__ qg, SCALAR_T* __restrict__ nc, \
    SCALAR_T* __restrict__ nr, SCALAR_T* __restrict__ ni, \
    SCALAR_T* __restrict__ ns, SCALAR_T* __restrict__ ng, \
    const SCALAR_T* __restrict__ cloud_nc, const SCALAR_T* __restrict__ pgam_rho, \
    const SCALAR_T* __restrict__ acn, const SCALAR_T* __restrict__ pressure, \
    const SCALAR_T* __restrict__ rho_in, const SCALAR_T* __restrict__ dz, \
    SCALAR_T* __restrict__ rainnc, SCALAR_T* __restrict__ rainncv, \
    SCALAR_T* __restrict__ snownc, SCALAR_T* __restrict__ snowncv, \
    SCALAR_T* __restrict__ graupelnc, SCALAR_T* __restrict__ graupelncv, \
    SCALAR_T* __restrict__ sr, \
    SCALAR_T dt, SCALAR_T morr_ag, SCALAR_T morr_bg, SCALAR_T morr_rhog, \
    int nz, int ny, int nx

#define SED_FWD_ARGS \
    qc, qr, qi, qs, qg, nc, nr, ni, ns, ng, cloud_nc, pgam_rho, acn, \
    pressure, rho_in, dz, rainnc, rainncv, snownc, snowncv, \
    graupelnc, graupelncv, sr, dt, morr_ag, morr_bg, morr_rhog, nz, ny, nx

extern "C" __global__ void morrison_sediment_64_fwd_typed(SED_FWD_PARAMS) {{
    morrison_sediment_fwd_typed_impl<MORR_KMAX_SHALLOW>(SED_FWD_ARGS);
}}
extern "C" __global__ void morrison_sediment_256_fwd_typed(SED_FWD_PARAMS) {{
    morrison_sediment_fwd_typed_impl<MORR_KMAX_GENERIC>(SED_FWD_ARGS);
}}

#define SED_TLM_PARAMS \
    const SCALAR_T* __restrict__ qc, const SCALAR_T* __restrict__ qr, \
    const SCALAR_T* __restrict__ qi, const SCALAR_T* __restrict__ qs, \
    const SCALAR_T* __restrict__ qg, const SCALAR_T* __restrict__ nc, \
    const SCALAR_T* __restrict__ nr, const SCALAR_T* __restrict__ ni, \
    const SCALAR_T* __restrict__ ns, const SCALAR_T* __restrict__ ng, \
    const SCALAR_T* __restrict__ cloud_nc, const SCALAR_T* __restrict__ pgam_rho, \
    const SCALAR_T* __restrict__ acn, const SCALAR_T* __restrict__ pressure, \
    const SCALAR_T* __restrict__ rho_in, const SCALAR_T* __restrict__ dz, \
    const SCALAR_T* __restrict__ rainnc, const SCALAR_T* __restrict__ snownc, \
    const SCALAR_T* __restrict__ graupelnc, \
    const SCALAR_T* __restrict__ d_qc, const SCALAR_T* __restrict__ d_qr, \
    const SCALAR_T* __restrict__ d_qi, const SCALAR_T* __restrict__ d_qs, \
    const SCALAR_T* __restrict__ d_qg, const SCALAR_T* __restrict__ d_nc, \
    const SCALAR_T* __restrict__ d_nr, const SCALAR_T* __restrict__ d_ni, \
    const SCALAR_T* __restrict__ d_ns, const SCALAR_T* __restrict__ d_ng, \
    const SCALAR_T* __restrict__ d_cloud_nc, const SCALAR_T* __restrict__ d_pgam_rho, \
    const SCALAR_T* __restrict__ d_acn, const SCALAR_T* __restrict__ d_pressure, \
    const SCALAR_T* __restrict__ d_rho_in, const SCALAR_T* __restrict__ d_dz, \
    const SCALAR_T* __restrict__ d_rainnc, const SCALAR_T* __restrict__ d_snownc, \
    const SCALAR_T* __restrict__ d_graupelnc, \
    SCALAR_T* __restrict__ dy_qc, SCALAR_T* __restrict__ dy_qr, \
    SCALAR_T* __restrict__ dy_qi, SCALAR_T* __restrict__ dy_qs, \
    SCALAR_T* __restrict__ dy_qg, SCALAR_T* __restrict__ dy_nc, \
    SCALAR_T* __restrict__ dy_nr, SCALAR_T* __restrict__ dy_ni, \
    SCALAR_T* __restrict__ dy_ns, SCALAR_T* __restrict__ dy_ng, \
    SCALAR_T* __restrict__ dy_rainnc, SCALAR_T* __restrict__ dy_rainncv, \
    SCALAR_T* __restrict__ dy_snownc, SCALAR_T* __restrict__ dy_snowncv, \
    SCALAR_T* __restrict__ dy_graupelnc, SCALAR_T* __restrict__ dy_graupelncv, \
    SCALAR_T* __restrict__ dy_sr, \
    SCALAR_T dt, SCALAR_T morr_ag, SCALAR_T morr_bg, SCALAR_T morr_rhog, \
    int nz, int ny, int nx

#define SED_TLM_ARGS \
    qc, qr, qi, qs, qg, nc, nr, ni, ns, ng, cloud_nc, pgam_rho, acn, \
    pressure, rho_in, dz, rainnc, snownc, graupelnc, \
    d_qc, d_qr, d_qi, d_qs, d_qg, d_nc, d_nr, d_ni, d_ns, d_ng, \
    d_cloud_nc, d_pgam_rho, d_acn, d_pressure, d_rho_in, d_dz, \
    d_rainnc, d_snownc, d_graupelnc, \
    dy_qc, dy_qr, dy_qi, dy_qs, dy_qg, dy_nc, dy_nr, dy_ni, dy_ns, dy_ng, \
    dy_rainnc, dy_rainncv, dy_snownc, dy_snowncv, \
    dy_graupelnc, dy_graupelncv, dy_sr, \
    dt, morr_ag, morr_bg, morr_rhog, nz, ny, nx

extern "C" __global__ void morrison_sediment_64_tlm(SED_TLM_PARAMS) {{
    morrison_sediment_tlm_impl<MORR_KMAX_SHALLOW>(SED_TLM_ARGS);
}}
extern "C" __global__ void morrison_sediment_256_tlm(SED_TLM_PARAMS) {{
    morrison_sediment_tlm_impl<MORR_KMAX_GENERIC>(SED_TLM_ARGS);
}}

#define SED_ADJ_PARAMS \
    const SCALAR_T* __restrict__ qc, const SCALAR_T* __restrict__ qr, \
    const SCALAR_T* __restrict__ qi, const SCALAR_T* __restrict__ qs, \
    const SCALAR_T* __restrict__ qg, const SCALAR_T* __restrict__ nc, \
    const SCALAR_T* __restrict__ nr, const SCALAR_T* __restrict__ ni, \
    const SCALAR_T* __restrict__ ns, const SCALAR_T* __restrict__ ng, \
    const SCALAR_T* __restrict__ cloud_nc, const SCALAR_T* __restrict__ pgam_rho, \
    const SCALAR_T* __restrict__ acn, const SCALAR_T* __restrict__ pressure, \
    const SCALAR_T* __restrict__ rho_in, const SCALAR_T* __restrict__ dz, \
    const SCALAR_T* __restrict__ by_qc, const SCALAR_T* __restrict__ by_qr, \
    const SCALAR_T* __restrict__ by_qi, const SCALAR_T* __restrict__ by_qs, \
    const SCALAR_T* __restrict__ by_qg, const SCALAR_T* __restrict__ by_nc, \
    const SCALAR_T* __restrict__ by_nr, const SCALAR_T* __restrict__ by_ni, \
    const SCALAR_T* __restrict__ by_ns, const SCALAR_T* __restrict__ by_ng, \
    const SCALAR_T* __restrict__ by_rainnc, const SCALAR_T* __restrict__ by_rainncv, \
    const SCALAR_T* __restrict__ by_snownc, const SCALAR_T* __restrict__ by_snowncv, \
    const SCALAR_T* __restrict__ by_graupelnc, const SCALAR_T* __restrict__ by_graupelncv, \
    const SCALAR_T* __restrict__ by_sr, \
    SCALAR_T* __restrict__ bx_qc, SCALAR_T* __restrict__ bx_qr, \
    SCALAR_T* __restrict__ bx_qi, SCALAR_T* __restrict__ bx_qs, \
    SCALAR_T* __restrict__ bx_qg, SCALAR_T* __restrict__ bx_nc, \
    SCALAR_T* __restrict__ bx_nr, SCALAR_T* __restrict__ bx_ni, \
    SCALAR_T* __restrict__ bx_ns, SCALAR_T* __restrict__ bx_ng, \
    SCALAR_T* __restrict__ bx_cloud_nc, SCALAR_T* __restrict__ bx_pgam_rho, \
    SCALAR_T* __restrict__ bx_acn, SCALAR_T* __restrict__ bx_pressure, \
    SCALAR_T* __restrict__ bx_rho_in, SCALAR_T* __restrict__ bx_dz, \
    SCALAR_T* __restrict__ bx_rainnc, SCALAR_T* __restrict__ bx_snownc, \
    SCALAR_T* __restrict__ bx_graupelnc, \
    ad::TapeNode<SCALAR_T>* __restrict__ tape_nodes, \
    SCALAR_T* __restrict__ tape_adj, \
    int max_nodes, int* __restrict__ ovf, int* __restrict__ max_top_out, \
    SCALAR_T dt, SCALAR_T morr_ag, SCALAR_T morr_bg, SCALAR_T morr_rhog, \
    int nz, int ny, int nx, int col_start, int chunk_cols

#define SED_ADJ_ARGS \
    qc, qr, qi, qs, qg, nc, nr, ni, ns, ng, cloud_nc, pgam_rho, acn, \
    pressure, rho_in, dz, \
    by_qc, by_qr, by_qi, by_qs, by_qg, by_nc, by_nr, by_ni, by_ns, by_ng, \
    by_rainnc, by_rainncv, by_snownc, by_snowncv, \
    by_graupelnc, by_graupelncv, by_sr, \
    bx_qc, bx_qr, bx_qi, bx_qs, bx_qg, bx_nc, bx_nr, bx_ni, bx_ns, bx_ng, \
    bx_cloud_nc, bx_pgam_rho, bx_acn, bx_pressure, bx_rho_in, bx_dz, \
    bx_rainnc, bx_snownc, bx_graupelnc, \
    tape_nodes, tape_adj, max_nodes, ovf, max_top_out, \
    dt, morr_ag, morr_bg, morr_rhog, nz, ny, nx, col_start, chunk_cols

extern "C" __global__ void morrison_sediment_64_adj_chunk(SED_ADJ_PARAMS) {{
    morrison_sediment_adj_chunk_impl<MORR_KMAX_SHALLOW>(SED_ADJ_ARGS);
}}
extern "C" __global__ void morrison_sediment_256_adj_chunk(SED_ADJ_PARAMS) {{
    morrison_sediment_adj_chunk_impl<MORR_KMAX_GENERIC>(SED_ADJ_ARGS);
}}

// ============================================================================
// 3. morrison_finalize_levels: SCALAR FWD, TLM (Dual), ADJ (RevTape, chunked)
// ============================================================================
extern "C" __global__
void morrison_finalize_levels_fwd_typed(
    SCALAR_T* __restrict__ theta, SCALAR_T* __restrict__ qv,
    SCALAR_T* __restrict__ qc, SCALAR_T* __restrict__ qr,
    SCALAR_T* __restrict__ qi, SCALAR_T* __restrict__ qs,
    SCALAR_T* __restrict__ qg, SCALAR_T* __restrict__ nc,
    SCALAR_T* __restrict__ nr, SCALAR_T* __restrict__ ni,
    SCALAR_T* __restrict__ ns, SCALAR_T* __restrict__ ng,
    const SCALAR_T* __restrict__ rho_in,
    const SCALAR_T* __restrict__ pii,
    const SCALAR_T* __restrict__ pressure,
    const SCALAR_T* __restrict__ ice_to_snow_scratch,
    SCALAR_T* __restrict__ effc,
    SCALAR_T* __restrict__ effi,
    SCALAR_T* __restrict__ effs,
    SCALAR_T* __restrict__ effr,
    SCALAR_T morr_rhog, int ncell
    {dp_param_decl})
{{
    size_t cell = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= (size_t)ncell) return;
    using real = SCALAR_T;
    real th = theta[cell], qvk = qv[cell], qck = qc[cell], qrk = qr[cell];
    real qik = qi[cell], qsk = qs[cell], qgk = qg[cell];
    real nck = nc[cell], nrk = nr[cell], nik = ni[cell], nsk = ns[cell], ngk = ng[cell];
    real rho_v = rho_in[cell], piik = pii[cell], pres = pressure[cell];
    real i2s_v = ice_to_snow_scratch[cell];
    real effc_v = effc[cell], effi_v = effi[cell], effs_v = (real)0, effr_v = (real)0;
    {dp_fwd_load}
    morr_scalar::morrison_finalize_one(
        &th, &qvk, &qck, &qrk, &qik, &qsk, &qgk,
        &nck, &nrk, &nik, &nsk, &ngk,
        &rho_v, &piik, &pres, &i2s_v,
        &effc_v, &effi_v, &effs_v, &effr_v,
        morr_rhog, 1 {dp_fwd_arg});
    theta[cell] = th; qv[cell] = qvk; qc[cell] = qck; qr[cell] = qrk;
    qi[cell] = qik; qs[cell] = qsk; qg[cell] = qgk;
    nc[cell] = nck; nr[cell] = nrk; ni[cell] = nik; ns[cell] = nsk; ng[cell] = ngk;
    effc[cell] = effc_v; effi[cell] = effi_v; effs[cell] = effs_v; effr[cell] = effr_v;
}}

extern "C" __global__
void morrison_finalize_levels_tlm(
    const SCALAR_T* __restrict__ theta, const SCALAR_T* __restrict__ qv,
    const SCALAR_T* __restrict__ qc, const SCALAR_T* __restrict__ qr,
    const SCALAR_T* __restrict__ qi, const SCALAR_T* __restrict__ qs,
    const SCALAR_T* __restrict__ qg, const SCALAR_T* __restrict__ nc,
    const SCALAR_T* __restrict__ nr, const SCALAR_T* __restrict__ ni,
    const SCALAR_T* __restrict__ ns, const SCALAR_T* __restrict__ ng,
    const SCALAR_T* __restrict__ rho_in,
    const SCALAR_T* __restrict__ pii,
    const SCALAR_T* __restrict__ pressure,
    const SCALAR_T* __restrict__ ice_to_snow_scratch,
    const SCALAR_T* __restrict__ effc_in,
    const SCALAR_T* __restrict__ effi_in,
    // tangent inputs (17)
    const SCALAR_T* __restrict__ d_theta, const SCALAR_T* __restrict__ d_qv,
    const SCALAR_T* __restrict__ d_qc, const SCALAR_T* __restrict__ d_qr,
    const SCALAR_T* __restrict__ d_qi, const SCALAR_T* __restrict__ d_qs,
    const SCALAR_T* __restrict__ d_qg, const SCALAR_T* __restrict__ d_nc,
    const SCALAR_T* __restrict__ d_nr, const SCALAR_T* __restrict__ d_ni,
    const SCALAR_T* __restrict__ d_ns, const SCALAR_T* __restrict__ d_ng,
    const SCALAR_T* __restrict__ d_rho_in,
    const SCALAR_T* __restrict__ d_pii,
    const SCALAR_T* __restrict__ d_pressure,
    const SCALAR_T* __restrict__ d_effc_in,
    const SCALAR_T* __restrict__ d_effi_in,
    // tangent outputs (16)
    SCALAR_T* __restrict__ dy_theta, SCALAR_T* __restrict__ dy_qv,
    SCALAR_T* __restrict__ dy_qc, SCALAR_T* __restrict__ dy_qr,
    SCALAR_T* __restrict__ dy_qi, SCALAR_T* __restrict__ dy_qs,
    SCALAR_T* __restrict__ dy_qg, SCALAR_T* __restrict__ dy_nc,
    SCALAR_T* __restrict__ dy_nr, SCALAR_T* __restrict__ dy_ni,
    SCALAR_T* __restrict__ dy_ns, SCALAR_T* __restrict__ dy_ng,
    SCALAR_T* __restrict__ dy_effc, SCALAR_T* __restrict__ dy_effi,
    SCALAR_T* __restrict__ dy_effs, SCALAR_T* __restrict__ dy_effr,
    SCALAR_T morr_rhog, int ncell
    {dp_tlm_param_decl})
{{
    size_t cell = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= (size_t)ncell) return;
    using real = ad::Dual<SCALAR_T>;
    real th(theta[cell], d_theta[cell]);
    real qvk(qv[cell], d_qv[cell]);
    real qck(qc[cell], d_qc[cell]);
    real qrk(qr[cell], d_qr[cell]);
    real qik(qi[cell], d_qi[cell]);
    real qsk(qs[cell], d_qs[cell]);
    real qgk(qg[cell], d_qg[cell]);
    real nck(nc[cell], d_nc[cell]);
    real nrk(nr[cell], d_nr[cell]);
    real nik(ni[cell], d_ni[cell]);
    real nsk(ns[cell], d_ns[cell]);
    real ngk(ng[cell], d_ng[cell]);
    real rho_v(rho_in[cell], d_rho_in[cell]);
    real piik(pii[cell], d_pii[cell]);
    real pres(pressure[cell], d_pressure[cell]);
    real i2s_v(ice_to_snow_scratch[cell]);
    real effc_v(effc_in[cell], d_effc_in[cell]);
    real effi_v(effi_in[cell], d_effi_in[cell]);
    real effs_v((SCALAR_T)0), effr_v((SCALAR_T)0);
    {dp_tlm_load}
    morr_dual::morrison_finalize_one(
        &th, &qvk, &qck, &qrk, &qik, &qsk, &qgk,
        &nck, &nrk, &nik, &nsk, &ngk,
        &rho_v, &piik, &pres, &i2s_v,
        &effc_v, &effi_v, &effs_v, &effr_v,
        real(morr_rhog), 1 {dp_fwd_arg});
    dy_theta[cell] = th.d; dy_qv[cell] = qvk.d; dy_qc[cell] = qck.d; dy_qr[cell] = qrk.d;
    dy_qi[cell] = qik.d; dy_qs[cell] = qsk.d; dy_qg[cell] = qgk.d;
    dy_nc[cell] = nck.d; dy_nr[cell] = nrk.d; dy_ni[cell] = nik.d;
    dy_ns[cell] = nsk.d; dy_ng[cell] = ngk.d;
    dy_effc[cell] = effc_v.d; dy_effi[cell] = effi_v.d;
    dy_effs[cell] = effs_v.d; dy_effr[cell] = effr_v.d;
}}

extern "C" __global__
void morrison_finalize_levels_adj_chunk(
    const SCALAR_T* __restrict__ theta, const SCALAR_T* __restrict__ qv,
    const SCALAR_T* __restrict__ qc, const SCALAR_T* __restrict__ qr,
    const SCALAR_T* __restrict__ qi, const SCALAR_T* __restrict__ qs,
    const SCALAR_T* __restrict__ qg, const SCALAR_T* __restrict__ nc,
    const SCALAR_T* __restrict__ nr, const SCALAR_T* __restrict__ ni,
    const SCALAR_T* __restrict__ ns, const SCALAR_T* __restrict__ ng,
    const SCALAR_T* __restrict__ rho_in,
    const SCALAR_T* __restrict__ pii,
    const SCALAR_T* __restrict__ pressure,
    const SCALAR_T* __restrict__ ice_to_snow_scratch,
    const SCALAR_T* __restrict__ effc_in,
    const SCALAR_T* __restrict__ effi_in,
    // output adjoints (16)
    const SCALAR_T* __restrict__ by_theta, const SCALAR_T* __restrict__ by_qv,
    const SCALAR_T* __restrict__ by_qc, const SCALAR_T* __restrict__ by_qr,
    const SCALAR_T* __restrict__ by_qi, const SCALAR_T* __restrict__ by_qs,
    const SCALAR_T* __restrict__ by_qg, const SCALAR_T* __restrict__ by_nc,
    const SCALAR_T* __restrict__ by_nr, const SCALAR_T* __restrict__ by_ni,
    const SCALAR_T* __restrict__ by_ns, const SCALAR_T* __restrict__ by_ng,
    const SCALAR_T* __restrict__ by_effc, const SCALAR_T* __restrict__ by_effi,
    const SCALAR_T* __restrict__ by_effs, const SCALAR_T* __restrict__ by_effr,
    // input adjoints out (17)
    SCALAR_T* __restrict__ bx_theta, SCALAR_T* __restrict__ bx_qv,
    SCALAR_T* __restrict__ bx_qc, SCALAR_T* __restrict__ bx_qr,
    SCALAR_T* __restrict__ bx_qi, SCALAR_T* __restrict__ bx_qs,
    SCALAR_T* __restrict__ bx_qg, SCALAR_T* __restrict__ bx_nc,
    SCALAR_T* __restrict__ bx_nr, SCALAR_T* __restrict__ bx_ni,
    SCALAR_T* __restrict__ bx_ns, SCALAR_T* __restrict__ bx_ng,
    SCALAR_T* __restrict__ bx_rho_in,
    SCALAR_T* __restrict__ bx_pii,
    SCALAR_T* __restrict__ bx_pressure,
    SCALAR_T* __restrict__ bx_effc_in,
    SCALAR_T* __restrict__ bx_effi_in,
    // tape buffers
    ad::TapeNode<SCALAR_T>* __restrict__ tape_nodes,
    SCALAR_T* __restrict__ tape_adj,
    int max_nodes, int* __restrict__ ovf, int* __restrict__ max_top_out,
    SCALAR_T morr_rhog, int cell_start, int chunk_len, int ncell
    {dp_adj_param_decl})
{{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= chunk_len) return;
    size_t cell = (size_t)(cell_start + tid);
    if (cell >= (size_t)ncell) return;

    ad::RevTape<SCALAR_T> tape;
    tape.init(tape_nodes, tape_adj, max_nodes, (long long)tid, ovf);

    using real = ad::RevVar<SCALAR_T>;
    real th     = real::input(tape, theta[cell]);    int id_th     = th.idx;
    real qvk    = real::input(tape, qv[cell]);       int id_qv     = qvk.idx;
    real qck    = real::input(tape, qc[cell]);       int id_qc     = qck.idx;
    real qrk    = real::input(tape, qr[cell]);       int id_qr     = qrk.idx;
    real qik    = real::input(tape, qi[cell]);       int id_qi     = qik.idx;
    real qsk    = real::input(tape, qs[cell]);       int id_qs     = qsk.idx;
    real qgk    = real::input(tape, qg[cell]);       int id_qg     = qgk.idx;
    real nck    = real::input(tape, nc[cell]);       int id_nc     = nck.idx;
    real nrk    = real::input(tape, nr[cell]);       int id_nr     = nrk.idx;
    real nik    = real::input(tape, ni[cell]);       int id_ni     = nik.idx;
    real nsk    = real::input(tape, ns[cell]);       int id_ns     = nsk.idx;
    real ngk    = real::input(tape, ng[cell]);       int id_ng     = ngk.idx;
    real rho_v  = real::input(tape, rho_in[cell]);   int id_rho    = rho_v.idx;
    real piik   = real::input(tape, pii[cell]);      int id_pii    = piik.idx;
    real pres   = real::input(tape, pressure[cell]); int id_pres   = pres.idx;
    real i2s_v(ice_to_snow_scratch[cell]);
    real effc_v = real::input(tape, effc_in[cell]);  int id_effc_i = effc_v.idx;
    real effi_v = real::input(tape, effi_in[cell]);  int id_effi_i = effi_v.idx;
    real effs_v((SCALAR_T)0), effr_v((SCALAR_T)0);
    {dp_adj_load}

    morr_rev::morrison_finalize_one(
        &th, &qvk, &qck, &qrk, &qik, &qsk, &qgk,
        &nck, &nrk, &nik, &nsk, &ngk,
        &rho_v, &piik, &pres, &i2s_v,
        &effc_v, &effi_v, &effs_v, &effr_v,
        real(morr_rhog), 1 {dp_fwd_arg});

    if (max_top_out) atomicMax(max_top_out, tape.top);

    tape.zero_adj();
    tape.seed_idx(th.idx,     by_theta[cell]);
    tape.seed_idx(qvk.idx,    by_qv[cell]);
    tape.seed_idx(qck.idx,    by_qc[cell]);
    tape.seed_idx(qrk.idx,    by_qr[cell]);
    tape.seed_idx(qik.idx,    by_qi[cell]);
    tape.seed_idx(qsk.idx,    by_qs[cell]);
    tape.seed_idx(qgk.idx,    by_qg[cell]);
    tape.seed_idx(nck.idx,    by_nc[cell]);
    tape.seed_idx(nrk.idx,    by_nr[cell]);
    tape.seed_idx(nik.idx,    by_ni[cell]);
    tape.seed_idx(nsk.idx,    by_ns[cell]);
    tape.seed_idx(ngk.idx,    by_ng[cell]);
    tape.seed_idx(effc_v.idx, by_effc[cell]);
    tape.seed_idx(effi_v.idx, by_effi[cell]);
    tape.seed_idx(effs_v.idx, by_effs[cell]);
    tape.seed_idx(effr_v.idx, by_effr[cell]);
    tape.reverse();

    bx_theta[cell]    = tape.grad_idx(id_th);
    bx_qv[cell]       = tape.grad_idx(id_qv);
    bx_qc[cell]       = tape.grad_idx(id_qc);
    bx_qr[cell]       = tape.grad_idx(id_qr);
    bx_qi[cell]       = tape.grad_idx(id_qi);
    bx_qs[cell]       = tape.grad_idx(id_qs);
    bx_qg[cell]       = tape.grad_idx(id_qg);
    bx_nc[cell]       = tape.grad_idx(id_nc);
    bx_nr[cell]       = tape.grad_idx(id_nr);
    bx_ni[cell]       = tape.grad_idx(id_ni);
    bx_ns[cell]       = tape.grad_idx(id_ns);
    bx_ng[cell]       = tape.grad_idx(id_ng);
    bx_rho_in[cell]   = tape.grad_idx(id_rho);
    bx_pii[cell]      = tape.grad_idx(id_pii);
    bx_pressure[cell] = tape.grad_idx(id_pres);
    bx_effc_in[cell]  = tape.grad_idx(id_effc_i);
    bx_effi_in[cell]  = tape.grad_idx(id_effi_i);
    {dp_adj_store}
}}
"""

    return (
        "#define AD_REDIRECT_MATH 1\n"
        + ad_rev_hdr + "\n"
        + _MORRISON_AD_EXTRA_CUH + "\n"
        + _cuda_defines_block()
        + dp_macro
        + defines_block + "\n"
        + wrappers
    )


@lru_cache(maxsize=8)
def _get_ad_module(dtype_str: str = "float32", droplet_plane: bool = False) -> cp.RawModule:
    scalar_ctype = "double" if dtype_str == "float64" else "float"
    from .. import generated
    src = generated.source("morrison", f"{dtype_str}-droplet{int(bool(droplet_plane))}")
    mod = cp.RawModule(code=src, options=("-std=c++17",))
    mod.compile()
    return mod


def _dtype_info(arr: cp.ndarray):
    if arr.dtype == cp.float64:
        return "float64", np.float64, 24, 8
    return "float32", np.float32, 16, 4


def _alloc_tape(n_threads: int, max_nodes: int, node_bytes: int, adj_dtype):
    nodes = cp.empty(n_threads * max_nodes * node_bytes, dtype=cp.uint8)
    adj = cp.empty(n_threads * max_nodes, dtype=adj_dtype)
    ovf = cp.zeros(1, dtype=cp.int32)
    max_top = cp.zeros(1, dtype=cp.int32)
    return nodes, adj, ovf, max_top


def _as_contig(arr: cp.ndarray, dtype) -> cp.ndarray:
    a = cp.asarray(arr, dtype=dtype)
    return a if a.flags.c_contiguous else cp.ascontiguousarray(a)


# ============================================================================
# Public API 1: morrison_process_levels
# ============================================================================
PROCESS_INPUT_KEYS = (
    "theta", "qv", "qc", "qr", "qi", "qs", "qg",
    "nc", "nr", "ni", "ns", "ng",
    "qrcuten", "qscuten", "qicuten",
    "pii", "pressure",
)
PROCESS_OUTPUT_KEYS = (
    "theta", "qv", "qc", "qr", "qi", "qs", "qg",
    "nc", "nr", "ni", "ns", "ng",
    "rho_in", "pgam_rho", "acn", "effc", "effi", "effs",
)
PROCESS_ALL_OUTPUT_KEYS = PROCESS_OUTPUT_KEYS + ("ice_to_snow_scratch",)


def morrison_process_levels_fwd(
    theta, qv, qc, qr, qi, qs, qg,
    nc, nr, ni, ns, ng,
    qrcuten, qscuten, qicuten,
    rho_in, pii, pressure,
    ice_to_snow_scratch, pgam_rho, acn,
    effc, effi, effs,
    morr_ag: float, morr_bg: float, morr_rhog: float,
    dt: float, has_cu_tendencies: int, ncell: int,
    *, nc_plane=None, ncol: int | None = None,
) -> None:
    """In-place forward launch calling the the engine's own morrison.cu kernel
    (or typed FP64 forward if inputs are float64)."""
    if theta.dtype == cp.float64:
        dp = nc_plane is not None
        mod = _get_ad_module("float64", dp)
        fn = mod.get_function("morrison_process_levels_fwd_typed")
        grid = ((int(ncell) + _CELL_TPB - 1) // _CELL_TPB,)
        args = (
            theta, qv, qc, qr, qi, qs, qg, nc, nr, ni, ns, ng,
            qrcuten, qscuten, qicuten, rho_in, pii, pressure,
            ice_to_snow_scratch, pgam_rho, acn, effc, effi, effs,
            np.float64(morr_ag), np.float64(morr_bg), np.float64(morr_rhog),
            np.float64(dt), np.int32(has_cu_tendencies), np.int32(ncell),
        )
        if dp:
            args = args + (nc_plane, np.int32(ncol))
        fn(grid, (_CELL_TPB,), args)
        return

    grid = ((int(ncell) + _CELL_TPB - 1) // _CELL_TPB,)
    args = (
        theta, qv, qc, qr, qi, qs, qg, nc, nr, ni, ns, ng,
        qrcuten, qscuten, qicuten, rho_in, pii, pressure,
        ice_to_snow_scratch, pgam_rho, acn, effc, effi, effs,
        np.float32(morr_ag), np.float32(morr_bg), np.float32(morr_rhog),
        np.float32(dt), np.int32(has_cu_tendencies), np.int32(ncell),
    )
    if nc_plane is None:
        kern = get_kernel("morrison", "morrison_process_levels")
        kern(grid, (_CELL_TPB,), args)
    else:
        kern = get_kernel_int_defines("morrison", "morrison_process_levels", _DROPLET_PLANE_TIER)
        kern(grid, (_CELL_TPB,), args + (nc_plane, np.int32(ncol)))


#: THE BREAKAGE THIS PREVENTS.  In a cell with almost no rain the rain slope's derivative is enormous
#: (lambda ~ (nr / qr)^(1/3), so d lambda / d qr = -lambda / (3 qr)), and the terms built on powers of the
#: slope leave float32's range for a rain change that is large against the cell's own rain.  On the T127
#: real start (GDAS 2026-11-08, 12 steps in) G2's float32 dot test of process_levels was NaN: its direction
#: moves rain by 1.2e-4 kg/kg everywhere, and two cells near the surface (254 and 258 K, rain 1.1e-14 and
#: 1.5e-14 kg/kg) went non-finite in seven outputs from the rain change alone; with a direction of each
#: cell's own size, and in the float32 adjoint with random output weights, no cell did.  A float32
#: request therefore runs process_levels' derivative in float64 about the float32 inputs and hands back
#: float32, as the surface layer's does: it costs 0.33 s against 0.23 s a call at T127 L40 (RTX 4090)
#: and 0.4 GiB more of the card pool, and the range question does not arise.
def _f64(d: dict) -> dict:
    return {k: (v.astype(cp.float64) if isinstance(v, cp.ndarray) and v.dtype == cp.float32 else v)
            for k, v in d.items()}


def morrison_process_levels_tlm(
    inputs: dict[str, cp.ndarray],
    tangents: dict[str, cp.ndarray],
    **kw,
) -> dict[str, cp.ndarray]:
    """Tangent-linear of morrison_process_levels; float32 inputs are differentiated in float64
    (outputs in the inputs' type)."""
    dtype = inputs["theta"].dtype
    if dtype != cp.float64:
        kw = {k: (v.astype(cp.float64) if isinstance(v, cp.ndarray) and v.dtype == cp.float32 else v)
              for k, v in kw.items()}
        out = _morrison_process_levels_tlm(_f64(inputs), _f64(tangents), **kw)
        return {k: v.astype(dtype) for k, v in out.items()}
    return _morrison_process_levels_tlm(inputs, tangents, **kw)


def _morrison_process_levels_tlm(
    inputs: dict[str, cp.ndarray],
    tangents: dict[str, cp.ndarray],
    *,
    morr_ag: float, morr_bg: float, morr_rhog: float,
    dt: float, has_cu_tendencies: int = 0,
    nc_plane=None, d_nc_plane=None, ncol: int | None = None,
) -> dict[str, cp.ndarray]:
    """Exact GPU forward-mode tangent-linear operator (Dual<T>) for morrison_process_levels."""
    th = inputs["theta"]
    dtype_str, s_type, _, _ = _dtype_info(th)
    dp = nc_plane is not None
    mod = _get_ad_module(dtype_str, dp)
    fn = mod.get_function("morrison_process_levels_tlm")
    ncell = int(th.size)
    shape = th.shape
    zeros_like_th = cp.zeros(shape, dtype=th.dtype)

    in_arrs = [_as_contig(inputs.get(k, zeros_like_th), th.dtype) for k in PROCESS_INPUT_KEYS]
    d_arrs = [_as_contig(tangents.get(k, zeros_like_th), th.dtype) for k in PROCESS_INPUT_KEYS]
    dy_out = {k: cp.empty(shape, dtype=th.dtype) for k in PROCESS_OUTPUT_KEYS}

    grid = ((ncell + _CELL_TPB - 1) // _CELL_TPB,)
    args = (
        *in_arrs, *d_arrs, *(dy_out[k] for k in PROCESS_OUTPUT_KEYS),
        s_type(morr_ag), s_type(morr_bg), s_type(morr_rhog),
        s_type(dt), np.int32(has_cu_tendencies), np.int32(ncell),
    )
    if dp:
        d_ncp = _as_contig(d_nc_plane, th.dtype) if d_nc_plane is not None else cp.zeros_like(nc_plane)
        args = args + (_as_contig(nc_plane, th.dtype), d_ncp, np.int32(ncol))
    fn(grid, (_CELL_TPB,), args)
    return dy_out


def morrison_process_levels_adj(
    inputs: dict[str, cp.ndarray],
    out_bar: dict[str, cp.ndarray],
    **kw,
):
    """Adjoint of morrison_process_levels; float32 inputs are differentiated in float64 (gradients in
    the inputs' type; see the note above :func:`morrison_process_levels_tlm`)."""
    dtype = inputs["theta"].dtype
    if dtype != cp.float64:
        kw = {k: (v.astype(cp.float64) if isinstance(v, cp.ndarray) and v.dtype == cp.float32 else v)
              for k, v in kw.items()}
        res = _morrison_process_levels_adj(_f64(inputs), _f64(out_bar), **kw)
        bx, stats = res if kw.get("return_stats") else (res, None)
        bx = {k: v.astype(dtype) for k, v in bx.items()}
        return (bx, stats) if kw.get("return_stats") else bx
    return _morrison_process_levels_adj(inputs, out_bar, **kw)


def _morrison_process_levels_adj(
    inputs: dict[str, cp.ndarray],
    out_bar: dict[str, cp.ndarray],
    *,
    morr_ag: float, morr_bg: float, morr_rhog: float,
    dt: float, has_cu_tendencies: int = 0,
    nc_plane=None, ncol: int | None = None,
    chunk_size: int = 8192,
    max_nodes: int = 2048,
    return_stats: bool = False,
):
    """Exact chunked GPU reverse-mode adjoint (RevTape<T>) for morrison_process_levels.

    Peak tape VRAM at default (chunk_size=8192, max_nodes=2048):
      FP32: ~335 MB | FP64: ~536 MB.
    """
    th = inputs["theta"]
    dtype_str, s_type, node_bytes, _ = _dtype_info(th)
    dp = nc_plane is not None
    mod = _get_ad_module(dtype_str, dp)
    fn = mod.get_function("morrison_process_levels_adj_chunk")
    ncell = int(th.size)
    shape = th.shape
    zeros_like_th = cp.zeros(shape, dtype=th.dtype)

    in_arrs = [_as_contig(inputs.get(k, zeros_like_th), th.dtype) for k in PROCESS_INPUT_KEYS]
    by_arrs = [_as_contig(out_bar.get(k, zeros_like_th), th.dtype) for k in PROCESS_OUTPUT_KEYS]
    bx_out = {k: cp.empty(shape, dtype=th.dtype) for k in PROCESS_INPUT_KEYS}
    b_nc_plane = cp.zeros_like(nc_plane) if dp else None

    eff_chunk = min(int(chunk_size), ncell)
    nodes, adj, ovf, max_top = _alloc_tape(eff_chunk, max_nodes, node_bytes, th.dtype)

    for start in range(0, ncell, eff_chunk):
        clen = min(eff_chunk, ncell - start)
        grid = ((clen + _CELL_TPB - 1) // _CELL_TPB,)
        args = (
            *in_arrs, *by_arrs, *(bx_out[k] for k in PROCESS_INPUT_KEYS),
            nodes, adj, np.int32(max_nodes), ovf, max_top,
            s_type(morr_ag), s_type(morr_bg), s_type(morr_rhog),
            s_type(dt), np.int32(has_cu_tendencies),
            np.int32(start), np.int32(clen), np.int32(ncell),
        )
        if dp:
            args = args + (_as_contig(nc_plane, th.dtype), b_nc_plane, np.int32(ncol))
        fn(grid, (_CELL_TPB,), args)

    ovf_val = int(ovf.get()[0])
    max_top_val = int(max_top.get()[0])
    if ovf_val != 0:
        raise RuntimeError(
            f"morrison_process_levels_adj tape overflow: ovf={ovf_val}, "
            f"max_nodes={max_nodes}. Increase max_nodes."
        )
    if dp:
        bx_out["nc_plane"] = b_nc_plane
    if return_stats:
        return bx_out, {"ovf": ovf_val, "max_top": max_top_val, "max_nodes": max_nodes}
    return bx_out


# ============================================================================
# Public API 2: morrison_sediment_64 / morrison_sediment_256
# ============================================================================
SEDIMENT_INPUT_KEYS = (
    "qc", "qr", "qi", "qs", "qg",
    "nc", "nr", "ni", "ns", "ng",
    "cloud_nc", "pgam_rho", "acn", "pressure", "rho_in", "dz",
    "rainnc", "snownc", "graupelnc",
)
SEDIMENT_OUTPUT_KEYS = (
    "qc", "qr", "qi", "qs", "qg",
    "nc", "nr", "ni", "ns", "ng",
    "rainnc", "rainncv", "snownc", "snowncv", "graupelnc", "graupelncv", "sr",
)


def _sediment_fwd_impl(
    kmax_tag: str,
    qc, qr, qi, qs, qg, nc, nr, ni, ns, ng,
    cloud_nc, pgam_rho, acn, pressure, rho_in, dz,
    rainnc, rainncv, snownc, snowncv, graupelnc, graupelncv, sr,
    dt: float, morr_ag: float, morr_bg: float, morr_rhog: float,
    nz: int, ny: int, nx: int,
) -> None:
    ncol = int(ny) * int(nx)
    grid = ((ncol + _COLUMN_TPB - 1) // _COLUMN_TPB,)
    if qc.dtype == cp.float64:
        mod = _get_ad_module("float64", False)
        fn = mod.get_function(f"morrison_sediment_{kmax_tag}_fwd_typed")
        fn(grid, (_COLUMN_TPB,), (
            qc, qr, qi, qs, qg, nc, nr, ni, ns, ng,
            cloud_nc, pgam_rho, acn, pressure, rho_in, dz,
            rainnc, rainncv, snownc, snowncv, graupelnc, graupelncv, sr,
            np.float64(dt), np.float64(morr_ag), np.float64(morr_bg), np.float64(morr_rhog),
            np.int32(nz), np.int32(ny), np.int32(nx),
        ))
        return
    kern = get_kernel("morrison", f"morrison_sediment_{kmax_tag}")
    kern(grid, (_COLUMN_TPB,), (
        qc, qr, qi, qs, qg, nc, nr, ni, ns, ng,
        cloud_nc, pgam_rho, acn, pressure, rho_in, dz,
        rainnc, rainncv, snownc, snowncv, graupelnc, graupelncv, sr,
        np.float32(dt), np.float32(morr_ag), np.float32(morr_bg), np.float32(morr_rhog),
        np.int32(nz), np.int32(ny), np.int32(nx),
    ))


def morrison_sediment_64_fwd(*args, **kwargs) -> None:
    """In-place forward launch calling the engine's own morrison_sediment_64."""
    return _sediment_fwd_impl("64", *args, **kwargs)


def morrison_sediment_256_fwd(*args, **kwargs) -> None:
    """In-place forward launch calling the engine's own morrison_sediment_256."""
    return _sediment_fwd_impl("256", *args, **kwargs)


def _sediment_tlm_impl(
    kmax_tag: str,
    inputs: dict[str, cp.ndarray],
    tangents: dict[str, cp.ndarray],
    *,
    dt: float, morr_ag: float, morr_bg: float, morr_rhog: float,
) -> dict[str, cp.ndarray]:
    qc = inputs["qc"]
    nz, ny, nx = qc.shape
    dtype_str, s_type, _, _ = _dtype_info(qc)
    mod = _get_ad_module(dtype_str, False)
    fn = mod.get_function(f"morrison_sediment_{kmax_tag}_tlm")

    z3 = cp.zeros((nz, ny, nx), dtype=qc.dtype)
    z2 = cp.zeros((ny, nx), dtype=qc.dtype)

    def _get(d, k):
        if k in d:
            return _as_contig(d[k], qc.dtype)
        return z2 if k in ("rainnc", "snownc", "graupelnc") else z3

    in_arrs = [_get(inputs, k) for k in SEDIMENT_INPUT_KEYS]
    d_arrs = [_get(tangents, k) for k in SEDIMENT_INPUT_KEYS]
    dy_out = {
        k: cp.empty((ny, nx) if k in ("rainnc", "rainncv", "snownc", "snowncv",
                                      "graupelnc", "graupelncv", "sr")
                    else (nz, ny, nx), dtype=qc.dtype)
        for k in SEDIMENT_OUTPUT_KEYS
    }
    ncol = ny * nx
    grid = ((ncol + _COLUMN_TPB - 1) // _COLUMN_TPB,)
    fn(grid, (_COLUMN_TPB,), (
        *in_arrs, *d_arrs, *(dy_out[k] for k in SEDIMENT_OUTPUT_KEYS),
        s_type(dt), s_type(morr_ag), s_type(morr_bg), s_type(morr_rhog),
        np.int32(nz), np.int32(ny), np.int32(nx),
    ))
    return dy_out


def morrison_sediment_64_tlm(inputs, tangents, **kwargs):
    return _sediment_tlm_impl("64", inputs, tangents, **kwargs)


def morrison_sediment_256_tlm(inputs, tangents, **kwargs):
    return _sediment_tlm_impl("256", inputs, tangents, **kwargs)


def _sediment_adj_impl(
    kmax_tag: str,
    inputs: dict[str, cp.ndarray],
    out_bar: dict[str, cp.ndarray],
    *,
    dt: float, morr_ag: float, morr_bg: float, morr_rhog: float,
    max_tape_bytes: int = 512 * 1024 * 1024,
    return_stats: bool = False,
):
    qc = inputs["qc"]
    nz, ny, nx = qc.shape
    ncol = ny * nx
    dtype_str, s_type, node_bytes, adj_bytes = _dtype_info(qc)
    mod = _get_ad_module(dtype_str, False)
    fn_nstep = mod.get_function("morrison_sediment_max_nstep")
    fn_adj = mod.get_function(f"morrison_sediment_{kmax_tag}_adj_chunk")

    z3 = cp.zeros((nz, ny, nx), dtype=qc.dtype)
    z2 = cp.zeros((ny, nx), dtype=qc.dtype)

    in_3d_keys = SEDIMENT_INPUT_KEYS[:16]
    in_3d = [_as_contig(inputs.get(k, z3), qc.dtype) for k in in_3d_keys]

    # Query exact max nstep across columns so tape sizing is exact & overflow-free
    max_nstep_dev = cp.ones(1, dtype=cp.int32)
    grid_all = ((ncol + _COLUMN_TPB - 1) // _COLUMN_TPB,)
    fn_nstep(grid_all, (_COLUMN_TPB,), (
        in_3d[0], in_3d[1], in_3d[2], in_3d[3], in_3d[4],
        in_3d[5], in_3d[6], in_3d[7], in_3d[8], in_3d[9],
        in_3d[10], in_3d[11], in_3d[12], in_3d[14], in_3d[15],
        s_type(dt), s_type(morr_ag), s_type(morr_bg), s_type(morr_rhog),
        np.int32(nz), np.int32(ny), np.int32(nx), max_nstep_dev,
    ))
    max_nstep = int(max_nstep_dev.get()[0])

    # Conservative upper bound per single species:
    # ~45 nodes/level for leaves + terminal velocities + finalization,
    # plus ~14 nodes/level/substep for flux update.
    max_nodes = max(2048, nz * (64 + 16 * max_nstep))
    bytes_per_col = max_nodes * (node_bytes + adj_bytes)
    chunk_cols = max(32, min(ncol, max_tape_bytes // bytes_per_col))

    by_arrs = [
        _as_contig(
            out_bar.get(k, z2 if k in ("rainnc", "rainncv", "snownc", "snowncv",
                                       "graupelnc", "graupelncv", "sr") else z3),
            qc.dtype,
        )
        for k in SEDIMENT_OUTPUT_KEYS
    ]
    bx_out = {
        k: cp.empty((ny, nx) if k in ("rainnc", "snownc", "graupelnc") else (nz, ny, nx),
                    dtype=qc.dtype)
        for k in SEDIMENT_INPUT_KEYS
    }

    nodes, adj, ovf, max_top = _alloc_tape(chunk_cols, max_nodes, node_bytes, qc.dtype)
    for col_start in range(0, ncol, chunk_cols):
        ccols = min(chunk_cols, ncol - col_start)
        grid = ((ccols + _COLUMN_TPB - 1) // _COLUMN_TPB,)
        fn_adj(grid, (_COLUMN_TPB,), (
            *in_3d, *by_arrs, *(bx_out[k] for k in SEDIMENT_INPUT_KEYS),
            nodes, adj, np.int32(max_nodes), ovf, max_top,
            s_type(dt), s_type(morr_ag), s_type(morr_bg), s_type(morr_rhog),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(col_start), np.int32(ccols),
        ))

    ovf_val = int(ovf.get()[0])
    max_top_val = int(max_top.get()[0])
    if ovf_val != 0:
        raise RuntimeError(
            f"morrison_sediment_{kmax_tag}_adj tape overflow: ovf={ovf_val}, "
            f"max_nodes={max_nodes}, max_nstep={max_nstep}"
        )
    if return_stats:
        return bx_out, {
            "ovf": ovf_val, "max_top": max_top_val, "max_nodes": max_nodes,
            "max_nstep": max_nstep, "chunk_cols": chunk_cols,
        }
    return bx_out


def morrison_sediment_64_adj(inputs, out_bar, **kwargs):
    return _sediment_adj_impl("64", inputs, out_bar, **kwargs)


def morrison_sediment_256_adj(inputs, out_bar, **kwargs):
    return _sediment_adj_impl("256", inputs, out_bar, **kwargs)


# ============================================================================
# Public API 3: morrison_finalize_levels
# ============================================================================
FINALIZE_INPUT_KEYS = (
    "theta", "qv", "qc", "qr", "qi", "qs", "qg",
    "nc", "nr", "ni", "ns", "ng",
    "rho_in", "pii", "pressure",
    "effc", "effi",
)
FINALIZE_OUTPUT_KEYS = (
    "theta", "qv", "qc", "qr", "qi", "qs", "qg",
    "nc", "nr", "ni", "ns", "ng",
    "effc", "effi", "effs", "effr",
)


def morrison_finalize_levels_fwd(
    theta, qv, qc, qr, qi, qs, qg,
    nc, nr, ni, ns, ng,
    rho_in, pii, pressure, ice_to_snow_scratch,
    effc, effi, effs, effr,
    morr_rhog: float, ncell: int,
    *, nc_plane=None, ncol: int | None = None,
) -> None:
    """In-place forward launch calling the engine's own morrison_finalize_levels."""
    grid = ((int(ncell) + _CELL_TPB - 1) // _CELL_TPB,)
    if theta.dtype == cp.float64:
        dp = nc_plane is not None
        mod = _get_ad_module("float64", dp)
        fn = mod.get_function("morrison_finalize_levels_fwd_typed")
        args = (
            theta, qv, qc, qr, qi, qs, qg, nc, nr, ni, ns, ng,
            rho_in, pii, pressure, ice_to_snow_scratch,
            effc, effi, effs, effr,
            np.float64(morr_rhog), np.int32(ncell),
        )
        if dp:
            args = args + (nc_plane, np.int32(ncol))
        fn(grid, (_CELL_TPB,), args)
        return

    args = (
        theta, qv, qc, qr, qi, qs, qg, nc, nr, ni, ns, ng,
        rho_in, pii, pressure, ice_to_snow_scratch,
        effc, effi, effs, effr,
        np.float32(morr_rhog), np.int32(ncell),
    )
    if nc_plane is None:
        kern = get_kernel("morrison", "morrison_finalize_levels")
        kern(grid, (_CELL_TPB,), args)
    else:
        kern = get_kernel_int_defines("morrison", "morrison_finalize_levels", _DROPLET_PLANE_TIER)
        kern(grid, (_CELL_TPB,), args + (nc_plane, np.int32(ncol)))


#: finalize_levels' derivative is carried in float64 for a float32 request too, as process_levels' is.
#: On the T127 real start (GDAS 2026-11-08; G2's captured inputs, its own draw, seed 503) its float32
#: tangent-linear's dot product was 1.3e-3 from the float64 one's on sm_89 while the float32 adjoint's
#: was 7.9e-5 from it, so the float32 pair missed G2's bar by 1.4e-3 against a rounding floor of 2.2e-4;
#: the float64 pair agrees to 3.6e-16, and on sm_120 the float32 pair agreed to 3.8e-7.  Inputs are cast
#: up, the derivative is linearised about them in float64, and the outputs come back in the inputs' type.
def morrison_finalize_levels_tlm(
    inputs: dict[str, cp.ndarray],
    tangents: dict[str, cp.ndarray],
    **kw,
) -> dict[str, cp.ndarray]:
    """Tangent-linear of morrison_finalize_levels; float32 inputs are differentiated in float64
    (outputs in the inputs' type)."""
    dtype = inputs["theta"].dtype
    if dtype != cp.float64:
        kw = {k: (v.astype(cp.float64) if isinstance(v, cp.ndarray) and v.dtype == cp.float32 else v)
              for k, v in kw.items()}
        out = _morrison_finalize_levels_tlm(_f64(inputs), _f64(tangents), **kw)
        return {k: v.astype(dtype) for k, v in out.items()}
    return _morrison_finalize_levels_tlm(inputs, tangents, **kw)


def _morrison_finalize_levels_tlm(
    inputs: dict[str, cp.ndarray],
    tangents: dict[str, cp.ndarray],
    *,
    morr_rhog: float,
    nc_plane=None, d_nc_plane=None, ncol: int | None = None,
) -> dict[str, cp.ndarray]:
    """Exact GPU forward-mode tangent-linear operator (Dual<T>) for morrison_finalize_levels."""
    th = inputs["theta"]
    dtype_str, s_type, _, _ = _dtype_info(th)
    dp = nc_plane is not None
    mod = _get_ad_module(dtype_str, dp)
    fn = mod.get_function("morrison_finalize_levels_tlm")
    ncell = int(th.size)
    shape = th.shape
    zeros_like_th = cp.zeros(shape, dtype=th.dtype)

    in_15 = [_as_contig(inputs.get(k, zeros_like_th), th.dtype) for k in FINALIZE_INPUT_KEYS[:15]]
    i2s = _as_contig(inputs["ice_to_snow_scratch"], th.dtype)
    effc_i = _as_contig(inputs["effc"], th.dtype)
    effi_i = _as_contig(inputs["effi"], th.dtype)
    d_arrs = [_as_contig(tangents.get(k, zeros_like_th), th.dtype) for k in FINALIZE_INPUT_KEYS]
    dy_out = {k: cp.empty(shape, dtype=th.dtype) for k in FINALIZE_OUTPUT_KEYS}

    grid = ((ncell + _CELL_TPB - 1) // _CELL_TPB,)
    args = (
        *in_15, i2s, effc_i, effi_i,
        *d_arrs, *(dy_out[k] for k in FINALIZE_OUTPUT_KEYS),
        s_type(morr_rhog), np.int32(ncell),
    )
    if dp:
        d_ncp = _as_contig(d_nc_plane, th.dtype) if d_nc_plane is not None else cp.zeros_like(nc_plane)
        args = args + (_as_contig(nc_plane, th.dtype), d_ncp, np.int32(ncol))
    fn(grid, (_CELL_TPB,), args)
    return dy_out


def morrison_finalize_levels_adj(
    inputs: dict[str, cp.ndarray],
    out_bar: dict[str, cp.ndarray],
    **kw,
):
    """Adjoint of morrison_finalize_levels; float32 inputs are differentiated in float64 (gradients in
    the inputs' type; see the note above :func:`morrison_finalize_levels_tlm`)."""
    dtype = inputs["theta"].dtype
    if dtype != cp.float64:
        kw = {k: (v.astype(cp.float64) if isinstance(v, cp.ndarray) and v.dtype == cp.float32 else v)
              for k, v in kw.items()}
        res = _morrison_finalize_levels_adj(_f64(inputs), _f64(out_bar), **kw)
        bx, stats = res if kw.get("return_stats") else (res, None)
        bx = {k: v.astype(dtype) for k, v in bx.items()}
        return (bx, stats) if kw.get("return_stats") else bx
    return _morrison_finalize_levels_adj(inputs, out_bar, **kw)


def _morrison_finalize_levels_adj(
    inputs: dict[str, cp.ndarray],
    out_bar: dict[str, cp.ndarray],
    *,
    morr_rhog: float,
    nc_plane=None, ncol: int | None = None,
    chunk_size: int = 16384,
    max_nodes: int = 1024,
    return_stats: bool = False,
):
    """Exact chunked GPU reverse-mode adjoint (RevTape<T>) for morrison_finalize_levels."""
    th = inputs["theta"]
    dtype_str, s_type, node_bytes, _ = _dtype_info(th)
    dp = nc_plane is not None
    mod = _get_ad_module(dtype_str, dp)
    fn = mod.get_function("morrison_finalize_levels_adj_chunk")
    ncell = int(th.size)
    shape = th.shape
    zeros_like_th = cp.zeros(shape, dtype=th.dtype)

    in_15 = [_as_contig(inputs.get(k, zeros_like_th), th.dtype) for k in FINALIZE_INPUT_KEYS[:15]]
    i2s = _as_contig(inputs["ice_to_snow_scratch"], th.dtype)
    effc_i = _as_contig(inputs["effc"], th.dtype)
    effi_i = _as_contig(inputs["effi"], th.dtype)
    by_arrs = [_as_contig(out_bar.get(k, zeros_like_th), th.dtype) for k in FINALIZE_OUTPUT_KEYS]
    bx_out = {k: cp.empty(shape, dtype=th.dtype) for k in FINALIZE_INPUT_KEYS}
    b_nc_plane = cp.zeros_like(nc_plane) if dp else None

    eff_chunk = min(int(chunk_size), ncell)
    nodes, adj, ovf, max_top = _alloc_tape(eff_chunk, max_nodes, node_bytes, th.dtype)

    for start in range(0, ncell, eff_chunk):
        clen = min(eff_chunk, ncell - start)
        grid = ((clen + _CELL_TPB - 1) // _CELL_TPB,)
        args = (
            *in_15, i2s, effc_i, effi_i,
            *by_arrs, *(bx_out[k] for k in FINALIZE_INPUT_KEYS),
            nodes, adj, np.int32(max_nodes), ovf, max_top,
            s_type(morr_rhog), np.int32(start), np.int32(clen), np.int32(ncell),
        )
        if dp:
            args = args + (_as_contig(nc_plane, th.dtype), b_nc_plane, np.int32(ncol))
        fn(grid, (_CELL_TPB,), args)

    ovf_val = int(ovf.get()[0])
    max_top_val = int(max_top.get()[0])
    if ovf_val != 0:
        raise RuntimeError(
            f"morrison_finalize_levels_adj tape overflow: ovf={ovf_val}, "
            f"max_nodes={max_nodes}. Increase max_nodes."
        )
    if dp:
        bx_out["nc_plane"] = b_nc_plane
    if return_stats:
        return bx_out, {"ovf": ovf_val, "max_top": max_top_val, "max_nodes": max_nodes}
    return bx_out


# ============================================================================
# Live-interpose positional-signature wrappers matching morrison.cu kernels
# ============================================================================
def morrison_process_levels_adjoint(
    theta, qv, qc, qr, qi, qs, qg,
    nc, nr, ni, ns, ng,
    qrcuten, qscuten, qicuten,
    rho_in, pii, pressure,
    ice_to_snow_scratch, pgam_rho, acn,
    effc, effi, effs,
    morr_ag, morr_bg, morr_rhog, dt, has_cu_tendencies, ncell,
    out_bar: dict[str, cp.ndarray],
    *, nc_plane=None, ncol: int | None = None,
):
    """Phase-4 live-interpose adapter accepting exact morrison_process_levels args."""
    inputs = {
        "theta": theta, "qv": qv, "qc": qc, "qr": qr, "qi": qi, "qs": qs, "qg": qg,
        "nc": nc, "nr": nr, "ni": ni, "ns": ns, "ng": ng,
        "qrcuten": qrcuten, "qscuten": qscuten, "qicuten": qicuten,
        "pii": pii, "pressure": pressure,
    }
    return morrison_process_levels_adj(
        inputs, out_bar,
        morr_ag=float(morr_ag), morr_bg=float(morr_bg), morr_rhog=float(morr_rhog),
        dt=float(dt), has_cu_tendencies=int(has_cu_tendencies),
        nc_plane=nc_plane, ncol=ncol,
    )


def morrison_sediment_64_adjoint(
    qc, qr, qi, qs, qg, nc, nr, ni, ns, ng,
    cloud_nc, pgam_rho, acn, pressure, rho_in, dz,
    rainnc, rainncv, snownc, snowncv, graupelnc, graupelncv, sr,
    dt, morr_ag, morr_bg, morr_rhog, nz, ny, nx,
    out_bar: dict[str, cp.ndarray],
):
    """Phase-4 live-interpose adapter accepting exact morrison_sediment_64 args."""
    inputs = {
        "qc": qc, "qr": qr, "qi": qi, "qs": qs, "qg": qg,
        "nc": nc, "nr": nr, "ni": ni, "ns": ns, "ng": ng,
        "cloud_nc": cloud_nc, "pgam_rho": pgam_rho, "acn": acn,
        "pressure": pressure, "rho_in": rho_in, "dz": dz,
        "rainnc": rainnc, "snownc": snownc, "graupelnc": graupelnc,
    }
    return morrison_sediment_64_adj(
        inputs, out_bar,
        dt=float(dt), morr_ag=float(morr_ag), morr_bg=float(morr_bg), morr_rhog=float(morr_rhog),
    )


def morrison_sediment_256_adjoint(
    qc, qr, qi, qs, qg, nc, nr, ni, ns, ng,
    cloud_nc, pgam_rho, acn, pressure, rho_in, dz,
    rainnc, rainncv, snownc, snowncv, graupelnc, graupelncv, sr,
    dt, morr_ag, morr_bg, morr_rhog, nz, ny, nx,
    out_bar: dict[str, cp.ndarray],
):
    """Phase-4 live-interpose adapter accepting exact morrison_sediment_256 args."""
    inputs = {
        "qc": qc, "qr": qr, "qi": qi, "qs": qs, "qg": qg,
        "nc": nc, "nr": nr, "ni": ni, "ns": ns, "ng": ng,
        "cloud_nc": cloud_nc, "pgam_rho": pgam_rho, "acn": acn,
        "pressure": pressure, "rho_in": rho_in, "dz": dz,
        "rainnc": rainnc, "snownc": snownc, "graupelnc": graupelnc,
    }
    return morrison_sediment_256_adj(
        inputs, out_bar,
        dt=float(dt), morr_ag=float(morr_ag), morr_bg=float(morr_bg), morr_rhog=float(morr_rhog),
    )


def morrison_finalize_levels_adjoint(
    theta, qv, qc, qr, qi, qs, qg,
    nc, nr, ni, ns, ng,
    rho_in, pii, pressure, ice_to_snow_scratch,
    effc, effi, effs, effr,
    morr_rhog, ncell,
    out_bar: dict[str, cp.ndarray],
    *, nc_plane=None, ncol: int | None = None,
):
    """Phase-4 live-interpose adapter accepting exact morrison_finalize_levels args."""
    inputs = {
        "theta": theta, "qv": qv, "qc": qc, "qr": qr, "qi": qi, "qs": qs, "qg": qg,
        "nc": nc, "nr": nr, "ni": ni, "ns": ns, "ng": ng,
        "rho_in": rho_in, "pii": pii, "pressure": pressure,
        "ice_to_snow_scratch": ice_to_snow_scratch,
        "effc": effc, "effi": effi,
    }
    return morrison_finalize_levels_adj(
        inputs, out_bar,
        morr_rhog=float(morr_rhog),
        nc_plane=nc_plane, ncol=ncol,
    )
