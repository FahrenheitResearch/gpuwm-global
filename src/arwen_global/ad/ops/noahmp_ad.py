# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Self-contained reverse-mode & tangent-linear AD registry for Noah-MP CUDA kernels.

Differentiates every active Noah-MP kernel directly from the installed CUDA sources
(``gpuwm/core/kernels/noahmp_*.cu``) using the shipped headers in
``arwen_global/ad/kernels/tempo_edmf/`` (``ad_dual_rev.cuh``, ``noahmp_ad_ops.cuh``,
and ``noahmp_rad_d64.cuh``).

``noahmp_radiation_batch_night_age`` uses exact non-FMA float32 primal arithmetic with
IEEE float64 tangents/adjoints (``noahmp_rad_d64.cuh``) to eliminate float32 derivative
cancellation inside ``d_twostream`` while maintaining 0 differing forward bits.

Zero external packages or compiled tape libraries are required; compiles via pure NVRTC.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import cupy as cp
import numpy as np

from gpuwm.core import noahmp_vegeflux_gpu as _vege_gpu
from gpuwm.core.kernels import _preamble, get_kernel
from gpuwm.core.noahmp_kernel_sources import KERNEL_DIR, compile_runtime_unit

from ._tempo_edmf_compile import compile_cuda_module

OPS_HEADER = "noahmp_ad_ops.cuh"
RAD_D64_HEADER = "noahmp_rad_d64.cuh"

_TAPE_CACHE: dict[str, Any] = {}


def _get_tape_buffers(max_threads: int, max_nodes: int, *, deriv_fp64: bool = False):
    key = "d64" if deriv_fp64 else "f32"
    node_bytes = 24 if deriv_fp64 else 16
    adj_dtype = cp.float64 if deriv_fp64 else cp.float32
    need_nodes_bytes = int(max_threads) * int(max_nodes) * node_bytes
    need_adj_elems = int(max_threads) * int(max_nodes)
    if _TAPE_CACHE.get(f"{key}_nodes_bytes", 0) < need_nodes_bytes:
        _TAPE_CACHE.pop(f"{key}_nodes", None)  # let the smaller buffer go before the larger one is made
        _TAPE_CACHE[f"{key}_nodes"] = cp.empty(need_nodes_bytes, dtype=cp.uint8)
        _TAPE_CACHE[f"{key}_nodes_bytes"] = need_nodes_bytes
    if _TAPE_CACHE.get(f"{key}_adj_elems", 0) < need_adj_elems:
        _TAPE_CACHE.pop(f"{key}_adj", None)
        _TAPE_CACHE[f"{key}_adj"] = cp.empty(need_adj_elems, dtype=adj_dtype)
        _TAPE_CACHE[f"{key}_adj_elems"] = need_adj_elems
    if "overflow" not in _TAPE_CACHE:
        _TAPE_CACHE["overflow"] = cp.zeros(1, dtype=cp.int32)
        _TAPE_CACHE["peak"] = cp.zeros(1, dtype=cp.uint32)
    _TAPE_CACHE["overflow"].fill(0)
    _TAPE_CACHE["peak"].fill(0)
    return _TAPE_CACHE[f"{key}_nodes"], _TAPE_CACHE[f"{key}_adj"], _TAPE_CACHE["overflow"], _TAPE_CACHE["peak"]


def clear_tape_cache() -> None:
    """Release reusable Noah-MP GPU tape scratch buffers."""
    _TAPE_CACHE.clear()
    cp.get_default_memory_pool().free_all_blocks()


_TOKEN_RE = re.compile(
    r'(/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')',
    re.S,
)


def _transform_code_only(src: str, fn) -> str:
    out = []
    pos = 0
    for m in _TOKEN_RE.finditer(src):
        if m.start() > pos:
            out.append(fn(src[pos:m.start()]))
        out.append(m.group(0))
        pos = m.end()
    if pos < len(src):
        out.append(fn(src[pos:]))
    return "".join(out)


def _lift_float_types(
    src: str,
    *,
    lift_real: bool = True,
    replace_intrinsics: bool = False,
    protect_const_float_params: tuple[str, ...] = (),
) -> str:
    placeholders = {}

    def _protect(code: str) -> str:
        for idx, pat in enumerate(protect_const_float_params):
            tag = f"__NMP_PROTECT_{idx}__"
            placeholders[tag] = pat
            code = code.replace(pat, tag)
        return code

    def _xform(code: str) -> str:
        code = _protect(code)
        if replace_intrinsics:
            code = re.sub(r"\b__fadd_rn\b", "nmp_ad::ad_fadd", code)
            code = re.sub(r"\b__fsub_rn\b", "nmp_ad::ad_fsub", code)
            code = re.sub(r"\b__fmul_rn\b", "nmp_ad::ad_fmul", code)
            code = re.sub(r"\b__fdiv_rn\b", "nmp_ad::ad_fdiv", code)
            code = re.sub(r"\b__fsqrt_rn\b", "nmp_ad::ad_fsqrt", code)
            code = re.sub(r"\bfmodf\b", "nmp_ad::ad_fmodf", code)
            code = re.sub(r"\b__float2int_rz\b", "nmp_ad::ad_float2int_rz", code)
        code = re.sub(r"\bfloat\b", "ad_t", code)
        if lift_real:
            code = re.sub(r"\breal\b", "ad_t", code)
        for tag, orig in placeholders.items():
            code = code.replace(tag, orig)
        return code

    return _transform_code_only(src, _xform)


def _extract_function(src: str, func_name: str) -> str:
    pat = re.compile(
        r'(?:extern\s+"C"\s+)?(?:__global__|__device__)(?:\s+__forceinline__)?\s+[A-Za-z_][\w\s\*]*?\b'
        + re.escape(func_name) + r"\s*\(",
        re.M,
    )
    m = pat.search(src)
    if not m:
        raise ValueError(f"Could not find function {func_name!r}")
    start = m.start()
    i = m.end() - 1
    pdepth = 0
    while i < len(src):
        ch = src[i]
        if ch == "(":
            pdepth += 1
        elif ch == ")":
            pdepth -= 1
            if pdepth == 0:
                break
        i += 1
    bstart = src.find("{", i)
    if bstart < 0:
        raise ValueError(f"No body brace for {func_name!r}")
    depth = 0
    j = bstart
    in_line_c = False
    in_blk_c = False
    while j < len(src):
        if in_line_c:
            if src[j] == "\n":
                in_line_c = False
            j += 1
            continue
        if in_blk_c:
            if src[j : j + 2] == "*/":
                in_blk_c = False
                j += 2
                continue
            j += 1
            continue
        if src[j : j + 2] == "//":
            in_line_c = True
            j += 2
            continue
        if src[j : j + 2] == "/*":
            in_blk_c = True
            j += 2
            continue
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                return src[start : j + 1]
        j += 1
    raise ValueError(f"Unbalanced braces in {func_name!r}")


def _global_to_device_single_col(func_src: str, orig_name: str, new_name: str, idx_var: str) -> str:
    s = re.sub(r'extern\s+"C"\s+__global__', "__device__", func_src, count=1)
    s = re.sub(r"\b" + re.escape(orig_name) + r"\b", new_name, s, count=1)
    s = re.sub(
        r"\b(?:const\s+)?int\s+" + re.escape(idx_var) + r"\s*=\s*blockIdx\.x\s*\*\s*blockDim\.x\s*\+\s*threadIdx\.x\s*;",
        f"const int {idx_var} = 0;",
        s,
        count=1,
    )
    return s


def _compile_cu(stem: str, code: str, options: tuple[str, ...] = ("--ftz=false", "--fmad=false")) -> cp.RawModule:
    # As the engine compiles its Noah-MP units (gpuwm.core.noahmp_kernel_sources: direct NVRTC, --ftz=false):
    # subnormals kept, so the recorded primal is the engine's in every cell; no contraction, so a kernel's tangent
    # and reverse evaluate one primal.
    return compile_cuda_module(stem, code, subdir="noahmp", extra_flags=options,
                               no_contraction=True, keep_subnormals="--ftz=false" in options)


# ===========================================================================
# 1. LIBM SLAB KERNELS: nmp_slab_expf, nmp_slab_powf, nmp_slab_tanhf
# ===========================================================================
@lru_cache(maxsize=1)
def _build_libm_slab_mod() -> cp.RawModule:
    leaves_src = (KERNEL_DIR / "noahmp_leaves.cu").read_text(encoding="utf-8")
    energy_src = (KERNEL_DIR / "noahmp_energy.cu").read_text(encoding="utf-8")
    leaves_libm = leaves_src[: leaves_src.index('\nextern "C" __global__')]
    energy_libm = energy_src[: energy_src.index('\nextern "C" __global__')]

    wrapper = r'''
extern "C" __global__
void nmp_slab_expf_tl(const float *x, const float *dx, float *o, float *do_out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    float y = r_exp(x[tid]);
    if (o) o[tid] = y;
    float w = ::isfinite(y) ? y : 0.0f;
    if (do_out) do_out[tid] = w * dx[tid];
}

extern "C" __global__
void nmp_slab_expf_ad(const float *x, float *gx, float *o, const float *go, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    float y = r_exp(x[tid]);
    if (o) o[tid] = y;
    float w = ::isfinite(y) ? y : 0.0f;
    gx[tid] = w * go[tid];
}

extern "C" __global__
void nmp_slab_powf_tl(const float *x, const float *dx,
                      const float *y, const float *dy,
                      float *o, float *do_out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    float xv = x[tid], yv = y[tid];
    float v = r_pow(xv, yv);
    if (o) o[tid] = v;
    float da = 0.0f;
    if (yv != 0.0f) {
        if (xv != 0.0f) { da = yv * v / xv; if (!::isfinite(da)) da = 0.0f; }
        else if (yv == 1.0f) { da = 1.0f; }
    }
    float db = (xv > 0.0f && v != 0.0f) ? (v * ::logf(xv)) : 0.0f;
    if (!::isfinite(db)) db = 0.0f;
    if (do_out) do_out[tid] = da * dx[tid] + db * dy[tid];
}

extern "C" __global__
void nmp_slab_powf_ad(const float *x, float *gx,
                      const float *y, float *gy,
                      float *o, const float *go, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    float xv = x[tid], yv = y[tid];
    float v = r_pow(xv, yv);
    if (o) o[tid] = v;
    float g = go[tid];
    float da = 0.0f;
    if (yv != 0.0f) {
        if (xv != 0.0f) { da = yv * v / xv; if (!::isfinite(da)) da = 0.0f; }
        else if (yv == 1.0f) { da = 1.0f; }
    }
    float db = (xv > 0.0f && v != 0.0f) ? (v * ::logf(xv)) : 0.0f;
    if (!::isfinite(db)) db = 0.0f;
    gx[tid] = da * g;
    gy[tid] = db * g;
}

extern "C" __global__
void nmp_slab_tanhf_tl(const float *x, const float *dx, float *o, float *do_out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    float xv = x[tid];
    float y = nmpe_tanhf(xv);
    if (o) o[tid] = y;
    float w = ::isfinite(xv) ? (1.0f - y * y) : 0.0f;
    if (do_out) do_out[tid] = w * dx[tid];
}

extern "C" __global__
void nmp_slab_tanhf_ad(const float *x, float *gx, float *o, const float *go, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    float xv = x[tid];
    float y = nmpe_tanhf(xv);
    if (o) o[tid] = y;
    float w = ::isfinite(xv) ? (1.0f - y * y) : 0.0f;
    gx[tid] = w * go[tid];
}
'''
    code = _preamble() + "\n" + leaves_libm + "\n" + energy_libm + "\n" + wrapper
    return _compile_cu("noahmp_libm_slab_ad", code)


# ===========================================================================
# 2. NOAHMP_SFLX: k_sflx_error, k_sflx_marshal
# ===========================================================================
@lru_cache(maxsize=2)
def _build_sflx_mod(mode: str) -> cp.RawModule:
    src = (KERNEL_DIR / "noahmp_sflx.cu").read_text(encoding="utf-8")
    err_fn = _global_to_device_single_col(_extract_function(src, "k_sflx_error"), "k_sflx_error", "d_sflx_error", "c")
    mar_fn = _global_to_device_single_col(_extract_function(src, "k_sflx_marshal"), "k_sflx_marshal", "d_sflx_marshal", "c")
    lines = src.splitlines()
    macro_block = "\n".join(
        ln for ln in lines[67:148]
        if ln.strip().startswith("#define")
        and not any(ln.strip().startswith(f"#define {m}") for m in ("FADD", "FSUB", "FMUL", "FDIV"))
    )

    is_tl = (mode == "tl")
    ad_t = "ad::Dual<float>" if is_tl else "ad::RevVar<float>"
    body = _lift_float_types(err_fn + "\n\n" + mar_fn, lift_real=False)

    if is_tl:
        wrappers = r'''
extern "C" __global__ void k_sflx_error_tl(
    const float *v_sc, const float *d_sc,
    const float *v_smc, const float *d_smc,
    const float *v_dzsnso, const float *d_dzsnso,
    const int *ist, const int *calc,
    float *v_out, float *d_out,
    int *status, int ncase)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncase) return;
    using ad_t = ad::Dual<float>;
    ad::DualInPtr<float> sc{v_sc, d_sc}, smc{v_smc, d_smc}, dzsnso{v_dzsnso, d_dzsnso};
    ad::DualOutPtr<float> out{v_out, d_out};
    ad_t s_loc[NSC], m_loc[NSOIL], d_loc[NSOIL], o_loc[NOUT];
    for (int k = 0; k < NSC; ++k) s_loc[k] = sc[(size_t)c * NSC + k];
    for (int k = 0; k < NSOIL; ++k) { m_loc[k] = smc[(size_t)c * NSOIL + k]; d_loc[k] = dzsnso[(size_t)c * NSOIL + k]; }
    int st = 0;
    nmp_body::d_sflx_error(s_loc, m_loc, d_loc, ist + c, calc + c, o_loc, &st, 1);
    if (status) status[c] = st;
    for (int k = 0; k < NOUT; ++k) out[(size_t)c * NOUT + k] = o_loc[k];
}

extern "C" __global__ void k_sflx_marshal_tl(
    const float *v_zsnso, const float *d_zsnso,
    const float *v_stc, const float *d_stc,
    const float *v_smc, const float *d_smc,
    const float *v_zsoil, const float *d_zsoil,
    const float *v_canliq, const float *d_canliq,
    const float *v_canice, const float *d_canice,
    const float *v_sneqv, const float *d_sneqv,
    const float *v_wa, const float *d_wa,
    const int *isnow, const int *nroot, const int *ist,
    float *v_dzsnso, float *d_dzsnso,
    float *v_troot, float *d_troot,
    float *v_beg_wb, float *d_beg_wb,
    int ncol)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    using ad_t = ad::Dual<float>;
    ad::DualInPtr<float> zsnso{v_zsnso, d_zsnso}, stc{v_stc, d_stc}, smc{v_smc, d_smc}, zsoil{v_zsoil, d_zsoil};
    ad::DualInPtr<float> canliq{v_canliq, d_canliq}, canice{v_canice, d_canice}, sneqv{v_sneqv, d_sneqv}, wa{v_wa, d_wa};
    ad::DualOutPtr<float> dzsnso{v_dzsnso, d_dzsnso}, troot{v_troot, d_troot}, beg_wb{v_beg_wb, d_beg_wb};
    ad_t zs_l[NFULL], tc_l[NFULL], m_l[NSOIL], zl_l[NSOIL], cl_l[1], ci_l[1], sq_l[1], wa_l[1];
    ad_t dz_l[NFULL], tr_l[1], wb_l[1];
    for (int k = 0; k < NFULL; ++k) { zs_l[k] = zsnso[(size_t)c * NFULL + k]; tc_l[k] = stc[(size_t)c * NFULL + k]; }
    for (int k = 0; k < NSOIL; ++k) { m_l[k] = smc[(size_t)c * NSOIL + k]; zl_l[k] = zsoil[(size_t)c * NSOIL + k]; }
    cl_l[0] = canliq[c]; ci_l[0] = canice[c]; sq_l[0] = sneqv[c]; wa_l[0] = wa[c];
    nmp_body::d_sflx_marshal(zs_l, tc_l, m_l, zl_l, cl_l, ci_l, sq_l, wa_l,
                             isnow + c, nroot + c, ist + c, dz_l, tr_l, wb_l, 1);
    for (int k = 0; k < NFULL; ++k) dzsnso[(size_t)c * NFULL + k] = dz_l[k];
    troot[c] = tr_l[0];
    beg_wb[c] = wb_l[0];
}
'''
    else:
        wrappers = r'''
extern "C" __global__ void k_sflx_error_ad(
    const float *v_sc, float *g_sc,
    const float *v_smc, float *g_smc,
    const float *v_dzsnso, float *g_dzsnso,
    const int *ist, const int *calc,
    float *v_out, const float *gy_out,
    int *status, int ncase,
    ad::RevNode<float>* _ad_nodes, float* _ad_adj, size_t _ad_max_threads, uint32_t _ad_max_nodes,
    int* _ad_overflow, int _ad_use_atomic, uint32_t* _ad_thread_nn, uint32_t* _ad_peak,
    int _ad_col0, int _ad_col1)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncase) return;
    using ad_t = ad::RevVar<float>;
    if (ad::ad_flat_tid() < (size_t)_ad_col0 || ad::ad_flat_tid() >= (size_t)_ad_col1) return;
    ad::RevTape<float> _tape(_ad_nodes, _ad_adj, ad::ad_flat_tid() - (size_t)_ad_col0, _ad_max_threads, _ad_max_nodes, _ad_overflow, _ad_thread_nn, _ad_peak);
    float* _g_in[3] = {g_sc, g_smc, g_dzsnso};
    ad::RevSweepGuard<float> _guard{&_tape, _g_in, _ad_use_atomic == 1, _ad_use_atomic == 2};
    ad::RevInPtr<float> sc{v_sc, &_tape, 0, 0}, smc{v_smc, &_tape, 1, 0}, dzsnso{v_dzsnso, &_tape, 2, 0};
    ad::RevOutPtr<float> out{v_out, gy_out, &_tape};
    ad_t s_loc[NSC], m_loc[NSOIL], d_loc[NSOIL], o_loc[NOUT];
    for (int k = 0; k < NSC; ++k) s_loc[k] = sc[(size_t)c * NSC + k];
    for (int k = 0; k < NSOIL; ++k) { m_loc[k] = smc[(size_t)c * NSOIL + k]; d_loc[k] = dzsnso[(size_t)c * NSOIL + k]; }
    int st = 0;
    nmp_body::d_sflx_error(s_loc, m_loc, d_loc, ist + c, calc + c, o_loc, &st, 1);
    if (status) status[c] = st;
    for (int k = 0; k < NOUT; ++k) out[(size_t)c * NOUT + k] = o_loc[k];
}

extern "C" __global__ void k_sflx_marshal_ad(
    const float *v_zsnso, float *g_zsnso,
    const float *v_stc, float *g_stc,
    const float *v_smc, float *g_smc,
    const float *v_zsoil, float *g_zsoil,
    const float *v_canliq, float *g_canliq,
    const float *v_canice, float *g_canice,
    const float *v_sneqv, float *g_sneqv,
    const float *v_wa, float *g_wa,
    const int *isnow, const int *nroot, const int *ist,
    float *v_dzsnso, const float *gy_dzsnso,
    float *v_troot, const float *gy_troot,
    float *v_beg_wb, const float *gy_beg_wb,
    int ncol,
    ad::RevNode<float>* _ad_nodes, float* _ad_adj, size_t _ad_max_threads, uint32_t _ad_max_nodes,
    int* _ad_overflow, int _ad_use_atomic, uint32_t* _ad_thread_nn, uint32_t* _ad_peak,
    int _ad_col0, int _ad_col1)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    using ad_t = ad::RevVar<float>;
    if (ad::ad_flat_tid() < (size_t)_ad_col0 || ad::ad_flat_tid() >= (size_t)_ad_col1) return;
    ad::RevTape<float> _tape(_ad_nodes, _ad_adj, ad::ad_flat_tid() - (size_t)_ad_col0, _ad_max_threads, _ad_max_nodes, _ad_overflow, _ad_thread_nn, _ad_peak);
    float* _g_in[8] = {g_zsnso, g_stc, g_smc, g_zsoil, g_canliq, g_canice, g_sneqv, g_wa};
    ad::RevSweepGuard<float> _guard{&_tape, _g_in, _ad_use_atomic == 1, _ad_use_atomic == 2};
    ad::RevInPtr<float> zsnso{v_zsnso, &_tape, 0, 0}, stc{v_stc, &_tape, 1, 0}, smc{v_smc, &_tape, 2, 0}, zsoil{v_zsoil, &_tape, 3, 0};
    ad::RevInPtr<float> canliq{v_canliq, &_tape, 4, 0}, canice{v_canice, &_tape, 5, 0}, sneqv{v_sneqv, &_tape, 6, 0}, wa{v_wa, &_tape, 7, 0};
    ad::RevOutPtr<float> dzsnso{v_dzsnso, gy_dzsnso, &_tape}, troot{v_troot, gy_troot, &_tape}, beg_wb{v_beg_wb, gy_beg_wb, &_tape};
    ad_t zs_l[NFULL], tc_l[NFULL], m_l[NSOIL], zl_l[NSOIL], cl_l[1], ci_l[1], sq_l[1], wa_l[1];
    ad_t dz_l[NFULL], tr_l[1], wb_l[1];
    for (int k = 0; k < NFULL; ++k) { zs_l[k] = zsnso[(size_t)c * NFULL + k]; tc_l[k] = stc[(size_t)c * NFULL + k]; }
    for (int k = 0; k < NSOIL; ++k) { m_l[k] = smc[(size_t)c * NSOIL + k]; zl_l[k] = zsoil[(size_t)c * NSOIL + k]; }
    cl_l[0] = canliq[c]; ci_l[0] = canice[c]; sq_l[0] = sneqv[c]; wa_l[0] = wa[c];
    nmp_body::d_sflx_marshal(zs_l, tc_l, m_l, zl_l, cl_l, ci_l, sq_l, wa_l,
                             isnow + c, nroot + c, ist + c, dz_l, tr_l, wb_l, 1);
    for (int k = 0; k < NFULL; ++k) dzsnso[(size_t)c * NFULL + k] = dz_l[k];
    troot[c] = tr_l[0];
    beg_wb[c] = wb_l[0];
}
'''
    code = f'''#include "{OPS_HEADER}"
{macro_block}
namespace nmp_body {{
using namespace ad;
using ad_t = {ad_t};
#define FADD(a, b) nmp_ad::ad_fadd((a), (b))
#define FSUB(a, b) nmp_ad::ad_fsub((a), (b))
#define FMUL(a, b) nmp_ad::ad_fmul((a), (b))
#define FDIV(a, b) nmp_ad::ad_fdiv((a), (b))
#define f_abs(x)   nmp_ad::ad_f_abs((x))
{body}
#undef FADD
#undef FSUB
#undef FMUL
#undef FDIV
#undef f_abs
}}
{wrappers}
'''
    return _compile_cu(f"noahmp_sflx_{mode}", code)


# ===========================================================================
# 3. NOAHMP_VEGPRECIP: noahmp_phenology, noahmp_precip_heat
# ===========================================================================
@lru_cache(maxsize=2)
def _build_vegprecip_mod(mode: str) -> cp.RawModule:
    src = (KERNEL_DIR / "noahmp_vegprecip.cu").read_text(encoding="utf-8")
    libm_part = src[: src.index("__device__ __forceinline__ float vp_fmax")]
    phen_fn = _global_to_device_single_col(_extract_function(src, "noahmp_phenology"), "noahmp_phenology", "d_phenology", "c")
    prec_fn = _global_to_device_single_col(_extract_function(src, "noahmp_precip_heat"), "noahmp_precip_heat", "d_precip_heat", "c")
    body = _lift_float_types(
        "#define VP_CWAT_PER_1000 4188.0f\n#define VP_CICE_PER_1000 2094.0f\n#define VP_TFRZ 273.16f\n"
        + phen_fn + "\n\n" + prec_fn,
        lift_real=False,
        replace_intrinsics=True,
    )
    is_tl = (mode == "tl")
    ad_t = "ad::Dual<float>" if is_tl else "ad::RevVar<float>"

    if is_tl:
        wrappers = r'''
extern "C" __global__ void noahmp_phenology_tl(
    int n,
    const int *vegtyp, const int *yearlen, const int *iswater, const int *isbarren, const int *isice, const int *urban_flag,
    const float *v_snowh, const float *d_snowh,
    const float *v_tv, const float *d_tv,
    const float *v_lat, const float *d_lat,
    const float *v_julian, const float *d_julian,
    const float *v_hvt, const float *d_hvt,
    const float *v_hvb, const float *d_hvb,
    const float *v_tmin, const float *d_tmin,
    const float *v_laim, const float *d_laim,
    const float *v_saim, const float *d_saim,
    float *v_lai, float *d_lai,
    float *v_sai, float *d_sai,
    float *v_elai, float *d_elai,
    float *v_esai, float *d_esai,
    float *v_igs, float *d_igs,
    float *v_fb, float *d_fb)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    using ad_t = ad::Dual<float>;
    ad_t snowh_l[1] = {ad::DualInPtr<float>{v_snowh, d_snowh}[c]};
    ad_t tv_l[1]    = {ad::DualInPtr<float>{v_tv, d_tv}[c]};
    ad_t lat_l[1]   = {ad::DualInPtr<float>{v_lat, d_lat}[c]};
    ad_t jul_l[1]   = {ad::DualInPtr<float>{v_julian, d_julian}[c]};
    ad_t hvt_l[1]   = {ad::DualInPtr<float>{v_hvt, d_hvt}[c]};
    ad_t hvb_l[1]   = {ad::DualInPtr<float>{v_hvb, d_hvb}[c]};
    ad_t tmin_l[1]  = {ad::DualInPtr<float>{v_tmin, d_tmin}[c]};
    ad_t laim_l[12], saim_l[12];
    ad::DualInPtr<float> laim_p{v_laim, d_laim}, saim_p{v_saim, d_saim};
    for (int k = 0; k < 12; ++k) { laim_l[k] = laim_p[(size_t)c * 12 + k]; saim_l[k] = saim_p[(size_t)c * 12 + k]; }
    ad_t lai_l[1], sai_l[1], elai_l[1], esai_l[1], igs_l[1], fb_l[1];
    nmp_body::d_phenology(1, vegtyp+c, yearlen+c, iswater+c, isbarren+c, isice+c, urban_flag+c,
                          snowh_l, tv_l, lat_l, jul_l, hvt_l, hvb_l, tmin_l, laim_l, saim_l,
                          lai_l, sai_l, elai_l, esai_l, igs_l, fb_l);
    ad::DualOutPtr<float>{v_lai, d_lai}[c]   = lai_l[0];
    ad::DualOutPtr<float>{v_sai, d_sai}[c]   = sai_l[0];
    ad::DualOutPtr<float>{v_elai, d_elai}[c] = elai_l[0];
    ad::DualOutPtr<float>{v_esai, d_esai}[c] = esai_l[0];
    ad::DualOutPtr<float>{v_igs, d_igs}[c]   = igs_l[0];
    ad::DualOutPtr<float>{v_fb, d_fb}[c]     = fb_l[0];
}

extern "C" __global__ void noahmp_precip_heat_tl(
    int n, const int *ist_a,
    const float *v_0, const float *d_0, const float *v_1, const float *d_1,
    const float *v_2, const float *d_2, const float *v_3, const float *d_3,
    const float *v_4, const float *d_4, const float *v_5, const float *d_5,
    const float *v_6, const float *d_6, const float *v_7, const float *d_7,
    const float *v_8, const float *d_8, const float *v_9, const float *d_9,
    const float *v_10, const float *d_10, const float *v_11, const float *d_11,
    const float *v_12, const float *d_12, const float *v_13, const float *d_13,
    const float *v_14, const float *d_14, const float *v_15, const float *d_15,
    float *vo_0, float *do_0, float *vo_1, float *do_1,
    float *vo_2, float *do_2, float *vo_3, float *do_3,
    float *vo_4, float *do_4, float *vo_5, float *do_5,
    float *vo_6, float *do_6, float *vo_7, float *do_7,
    float *vo_8, float *do_8, float *vo_9, float *do_9,
    float *vo_10, float *do_10, float *vo_11, float *do_11,
    float *vo_12, float *do_12, float *vo_13, float *do_13,
    float *vo_14, float *do_14, float *vo_15, float *do_15)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    using ad_t = ad::Dual<float>;
    ad_t in_l[16][1], out_l[16][1];
    in_l[0][0]  = ad::DualInPtr<float>{v_0, d_0}[c];   in_l[1][0]  = ad::DualInPtr<float>{v_1, d_1}[c];
    in_l[2][0]  = ad::DualInPtr<float>{v_2, d_2}[c];   in_l[3][0]  = ad::DualInPtr<float>{v_3, d_3}[c];
    in_l[4][0]  = ad::DualInPtr<float>{v_4, d_4}[c];   in_l[5][0]  = ad::DualInPtr<float>{v_5, d_5}[c];
    in_l[6][0]  = ad::DualInPtr<float>{v_6, d_6}[c];   in_l[7][0]  = ad::DualInPtr<float>{v_7, d_7}[c];
    in_l[8][0]  = ad::DualInPtr<float>{v_8, d_8}[c];   in_l[9][0]  = ad::DualInPtr<float>{v_9, d_9}[c];
    in_l[10][0] = ad::DualInPtr<float>{v_10, d_10}[c]; in_l[11][0] = ad::DualInPtr<float>{v_11, d_11}[c];
    in_l[12][0] = ad::DualInPtr<float>{v_12, d_12}[c]; in_l[13][0] = ad::DualInPtr<float>{v_13, d_13}[c];
    in_l[14][0] = ad::DualInPtr<float>{v_14, d_14}[c]; in_l[15][0] = ad::DualInPtr<float>{v_15, d_15}[c];
    nmp_body::d_precip_heat(1, ist_a+c,
        in_l[0], in_l[1], in_l[2], in_l[3], in_l[4], in_l[5], in_l[6], in_l[7],
        in_l[8], in_l[9], in_l[10], in_l[11], in_l[12], in_l[13], in_l[14], in_l[15],
        out_l[0], out_l[1], out_l[2], out_l[3], out_l[4], out_l[5], out_l[6], out_l[7],
        out_l[8], out_l[9], out_l[10], out_l[11], out_l[12], out_l[13], out_l[14], out_l[15]);
    ad::DualOutPtr<float>{vo_0, do_0}[c]   = out_l[0][0];  ad::DualOutPtr<float>{vo_1, do_1}[c]   = out_l[1][0];
    ad::DualOutPtr<float>{vo_2, do_2}[c]   = out_l[2][0];  ad::DualOutPtr<float>{vo_3, do_3}[c]   = out_l[3][0];
    ad::DualOutPtr<float>{vo_4, do_4}[c]   = out_l[4][0];  ad::DualOutPtr<float>{vo_5, do_5}[c]   = out_l[5][0];
    ad::DualOutPtr<float>{vo_6, do_6}[c]   = out_l[6][0];  ad::DualOutPtr<float>{vo_7, do_7}[c]   = out_l[7][0];
    ad::DualOutPtr<float>{vo_8, do_8}[c]   = out_l[8][0];  ad::DualOutPtr<float>{vo_9, do_9}[c]   = out_l[9][0];
    ad::DualOutPtr<float>{vo_10, do_10}[c] = out_l[10][0]; ad::DualOutPtr<float>{vo_11, do_11}[c] = out_l[11][0];
    ad::DualOutPtr<float>{vo_12, do_12}[c] = out_l[12][0]; ad::DualOutPtr<float>{vo_13, do_13}[c] = out_l[13][0];
    ad::DualOutPtr<float>{vo_14, do_14}[c] = out_l[14][0]; ad::DualOutPtr<float>{vo_15, do_15}[c] = out_l[15][0];
}
'''
    else:
        wrappers = r'''
extern "C" __global__ void noahmp_phenology_ad(
    int n,
    const int *vegtyp, const int *yearlen, const int *iswater, const int *isbarren, const int *isice, const int *urban_flag,
    const float *v_snowh, float *g_snowh,
    const float *v_tv, float *g_tv,
    const float *v_lat, float *g_lat,
    const float *v_julian, float *g_julian,
    const float *v_hvt, float *g_hvt,
    const float *v_hvb, float *g_hvb,
    const float *v_tmin, float *g_tmin,
    const float *v_laim, float *g_laim,
    const float *v_saim, float *g_saim,
    float *v_lai, const float *gy_lai,
    float *v_sai, const float *gy_sai,
    float *v_elai, const float *gy_elai,
    float *v_esai, const float *gy_esai,
    float *v_igs, const float *gy_igs,
    float *v_fb, const float *gy_fb,
    ad::RevNode<float>* _ad_nodes, float* _ad_adj, size_t _ad_max_threads, uint32_t _ad_max_nodes,
    int* _ad_overflow, int _ad_use_atomic, uint32_t* _ad_thread_nn, uint32_t* _ad_peak,
    int _ad_col0, int _ad_col1)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    using ad_t = ad::RevVar<float>;
    if (ad::ad_flat_tid() < (size_t)_ad_col0 || ad::ad_flat_tid() >= (size_t)_ad_col1) return;
    ad::RevTape<float> _tape(_ad_nodes, _ad_adj, ad::ad_flat_tid() - (size_t)_ad_col0, _ad_max_threads, _ad_max_nodes, _ad_overflow, _ad_thread_nn, _ad_peak);
    float* _g_in[9] = {g_snowh, g_tv, g_lat, g_julian, g_hvt, g_hvb, g_tmin, g_laim, g_saim};
    ad::RevSweepGuard<float> _guard{&_tape, _g_in, _ad_use_atomic == 1, _ad_use_atomic == 2};
    ad_t snowh_l[1] = {ad::RevInPtr<float>{v_snowh, &_tape, 0, 0}[c]};
    ad_t tv_l[1]    = {ad::RevInPtr<float>{v_tv, &_tape, 1, 0}[c]};
    ad_t lat_l[1]   = {ad::RevInPtr<float>{v_lat, &_tape, 2, 0}[c]};
    ad_t jul_l[1]   = {ad::RevInPtr<float>{v_julian, &_tape, 3, 0}[c]};
    ad_t hvt_l[1]   = {ad::RevInPtr<float>{v_hvt, &_tape, 4, 0}[c]};
    ad_t hvb_l[1]   = {ad::RevInPtr<float>{v_hvb, &_tape, 5, 0}[c]};
    ad_t tmin_l[1]  = {ad::RevInPtr<float>{v_tmin, &_tape, 6, 0}[c]};
    ad_t laim_l[12], saim_l[12];
    ad::RevInPtr<float> laim_p{v_laim, &_tape, 7, 0}, saim_p{v_saim, &_tape, 8, 0};
    for (int k = 0; k < 12; ++k) { laim_l[k] = laim_p[(size_t)c * 12 + k]; saim_l[k] = saim_p[(size_t)c * 12 + k]; }
    ad_t lai_l[1], sai_l[1], elai_l[1], esai_l[1], igs_l[1], fb_l[1];
    nmp_body::d_phenology(1, vegtyp+c, yearlen+c, iswater+c, isbarren+c, isice+c, urban_flag+c,
                          snowh_l, tv_l, lat_l, jul_l, hvt_l, hvb_l, tmin_l, laim_l, saim_l,
                          lai_l, sai_l, elai_l, esai_l, igs_l, fb_l);
    ad::RevOutPtr<float>{v_lai, gy_lai, &_tape}[c]   = lai_l[0];
    ad::RevOutPtr<float>{v_sai, gy_sai, &_tape}[c]   = sai_l[0];
    ad::RevOutPtr<float>{v_elai, gy_elai, &_tape}[c] = elai_l[0];
    ad::RevOutPtr<float>{v_esai, gy_esai, &_tape}[c] = esai_l[0];
    ad::RevOutPtr<float>{v_igs, gy_igs, &_tape}[c]   = igs_l[0];
    ad::RevOutPtr<float>{v_fb, gy_fb, &_tape}[c]     = fb_l[0];
}

extern "C" __global__ void noahmp_precip_heat_ad(
    int n, const int *ist_a,
    const float *v_0, float *g_0, const float *v_1, float *g_1,
    const float *v_2, float *g_2, const float *v_3, float *g_3,
    const float *v_4, float *g_4, const float *v_5, float *g_5,
    const float *v_6, float *g_6, const float *v_7, float *g_7,
    const float *v_8, float *g_8, const float *v_9, float *g_9,
    const float *v_10, float *g_10, const float *v_11, float *g_11,
    const float *v_12, float *g_12, const float *v_13, float *g_13,
    const float *v_14, float *g_14, const float *v_15, float *g_15,
    float *vo_0, const float *gy_0, float *vo_1, const float *gy_1,
    float *vo_2, const float *gy_2, float *vo_3, const float *gy_3,
    float *vo_4, const float *gy_4, float *vo_5, const float *gy_5,
    float *vo_6, const float *gy_6, float *vo_7, const float *gy_7,
    float *vo_8, const float *gy_8, float *vo_9, const float *gy_9,
    float *vo_10, const float *gy_10, float *vo_11, const float *gy_11,
    float *vo_12, const float *gy_12, float *vo_13, const float *gy_13,
    float *vo_14, const float *gy_14, float *vo_15, const float *gy_15,
    ad::RevNode<float>* _ad_nodes, float* _ad_adj, size_t _ad_max_threads, uint32_t _ad_max_nodes,
    int* _ad_overflow, int _ad_use_atomic, uint32_t* _ad_thread_nn, uint32_t* _ad_peak,
    int _ad_col0, int _ad_col1)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    using ad_t = ad::RevVar<float>;
    if (ad::ad_flat_tid() < (size_t)_ad_col0 || ad::ad_flat_tid() >= (size_t)_ad_col1) return;
    ad::RevTape<float> _tape(_ad_nodes, _ad_adj, ad::ad_flat_tid() - (size_t)_ad_col0, _ad_max_threads, _ad_max_nodes, _ad_overflow, _ad_thread_nn, _ad_peak);
    float* _g_in[16] = {g_0,g_1,g_2,g_3,g_4,g_5,g_6,g_7,g_8,g_9,g_10,g_11,g_12,g_13,g_14,g_15};
    ad::RevSweepGuard<float> _guard{&_tape, _g_in, _ad_use_atomic == 1, _ad_use_atomic == 2};
    ad_t in_l[16][1], out_l[16][1];
    in_l[0][0]  = ad::RevInPtr<float>{v_0, &_tape, 0, 0}[c];   in_l[1][0]  = ad::RevInPtr<float>{v_1, &_tape, 1, 0}[c];
    in_l[2][0]  = ad::RevInPtr<float>{v_2, &_tape, 2, 0}[c];   in_l[3][0]  = ad::RevInPtr<float>{v_3, &_tape, 3, 0}[c];
    in_l[4][0]  = ad::RevInPtr<float>{v_4, &_tape, 4, 0}[c];   in_l[5][0]  = ad::RevInPtr<float>{v_5, &_tape, 5, 0}[c];
    in_l[6][0]  = ad::RevInPtr<float>{v_6, &_tape, 6, 0}[c];   in_l[7][0]  = ad::RevInPtr<float>{v_7, &_tape, 7, 0}[c];
    in_l[8][0]  = ad::RevInPtr<float>{v_8, &_tape, 8, 0}[c];   in_l[9][0]  = ad::RevInPtr<float>{v_9, &_tape, 9, 0}[c];
    in_l[10][0] = ad::RevInPtr<float>{v_10, &_tape, 10, 0}[c]; in_l[11][0] = ad::RevInPtr<float>{v_11, &_tape, 11, 0}[c];
    in_l[12][0] = ad::RevInPtr<float>{v_12, &_tape, 12, 0}[c]; in_l[13][0] = ad::RevInPtr<float>{v_13, &_tape, 13, 0}[c];
    in_l[14][0] = ad::RevInPtr<float>{v_14, &_tape, 14, 0}[c]; in_l[15][0] = ad::RevInPtr<float>{v_15, &_tape, 15, 0}[c];
    nmp_body::d_precip_heat(1, ist_a+c,
        in_l[0], in_l[1], in_l[2], in_l[3], in_l[4], in_l[5], in_l[6], in_l[7],
        in_l[8], in_l[9], in_l[10], in_l[11], in_l[12], in_l[13], in_l[14], in_l[15],
        out_l[0], out_l[1], out_l[2], out_l[3], out_l[4], out_l[5], out_l[6], out_l[7],
        out_l[8], out_l[9], out_l[10], out_l[11], out_l[12], out_l[13], out_l[14], out_l[15]);
    ad::RevOutPtr<float>{vo_0, gy_0, &_tape}[c]   = out_l[0][0];  ad::RevOutPtr<float>{vo_1, gy_1, &_tape}[c]   = out_l[1][0];
    ad::RevOutPtr<float>{vo_2, gy_2, &_tape}[c]   = out_l[2][0];  ad::RevOutPtr<float>{vo_3, gy_3, &_tape}[c]   = out_l[3][0];
    ad::RevOutPtr<float>{vo_4, gy_4, &_tape}[c]   = out_l[4][0];  ad::RevOutPtr<float>{vo_5, gy_5, &_tape}[c]   = out_l[5][0];
    ad::RevOutPtr<float>{vo_6, gy_6, &_tape}[c]   = out_l[6][0];  ad::RevOutPtr<float>{vo_7, gy_7, &_tape}[c]   = out_l[7][0];
    ad::RevOutPtr<float>{vo_8, gy_8, &_tape}[c]   = out_l[8][0];  ad::RevOutPtr<float>{vo_9, gy_9, &_tape}[c]   = out_l[9][0];
    ad::RevOutPtr<float>{vo_10, gy_10, &_tape}[c] = out_l[10][0]; ad::RevOutPtr<float>{vo_11, gy_11, &_tape}[c] = out_l[11][0];
    ad::RevOutPtr<float>{vo_12, gy_12, &_tape}[c] = out_l[12][0]; ad::RevOutPtr<float>{vo_13, gy_13, &_tape}[c] = out_l[13][0];
    ad::RevOutPtr<float>{vo_14, gy_14, &_tape}[c] = out_l[14][0]; ad::RevOutPtr<float>{vo_15, gy_15, &_tape}[c] = out_l[15][0];
}
'''
    code = f'''#include "{OPS_HEADER}"
{libm_part}
namespace nmp_body {{
using namespace ad;
using ad_t = {ad_t};
NMP_WRAP_EXP(vp_glibc_expf)
NMP_WRAP_POW(vp_glibc_powf)
#define vp_fmax(a, b) nmp_ad::ad_max_gt((a), (b))
#define vp_fmin(a, b) nmp_ad::ad_min_lt((a), (b))
{body}
#undef vp_fmax
#undef vp_fmin
}}
{wrappers}
'''
    return _compile_cu(f"noahmp_vegprecip_{mode}", code)


# ===========================================================================
# 4. NOAHMP_LEAVES + NOAHMP_THERMAL (4 kernels in one composed module)
# ===========================================================================
@lru_cache(maxsize=2)
def _build_leaves_thermal_mod(mode: str) -> cp.RawModule:
    leaves_src = (KERNEL_DIR / "noahmp_leaves.cu").read_text(encoding="utf-8")
    thermal_src = (KERNEL_DIR / "noahmp_thermal.cu").read_text(encoding="utf-8")
    leaves_libm = leaves_src[: leaves_src.index("#define NMP_TFRZ")]

    atm_fn = _global_to_device_single_col(_extract_function(leaves_src, "noahmp_leaf_atm"), "noahmp_leaf_atm", "d_leaf_atm", "idx")
    csnow_fn = _extract_function(leaves_src, "noahmp_csnow_core")
    tdfcnd_fn = _extract_function(leaves_src, "noahmp_tdfcnd_core")
    thermo_fn = _global_to_device_single_col(_extract_function(leaves_src, "noahmp_leaf_thermoprop"), "noahmp_leaf_thermoprop", "d_leaf_thermoprop", "idx")

    hrt_fn = _extract_function(thermal_src, "noahmp_hrt_core")
    rosr_fn = _extract_function(thermal_src, "noahmp_rosr12_core")
    hstep_fn = _extract_function(thermal_src, "noahmp_hstep_core")
    tsnosoi_core = _extract_function(thermal_src, "noahmp_tsnosoi_core")
    tsnosoi_fn = _global_to_device_single_col(_extract_function(thermal_src, "noahmp_thermal_tsnosoi"), "noahmp_thermal_tsnosoi", "d_thermal_tsnosoi", "idx")
    phase_core = _extract_function(thermal_src, "noahmp_phasechange_core")
    phase_fn = _global_to_device_single_col(_extract_function(thermal_src, "noahmp_thermal_phasechange"), "noahmp_thermal_phasechange", "d_thermal_phasechange", "idx")

    consts = r'''
#define NMP_TFRZ   273.16f
#define NMP_CWAT   4.188e06f
#define NMP_CICE   2.094e06f
#define NMP_CPAIR  1004.64f
#define NMP_TKWAT  0.6f
#define NMP_TKICE  2.2f
#define NMP_RAIR   287.04f
#define NMP_DENH2O 1000.0f
#define NMP_DENICE 917.0f
#define NMP_HFUS   0.3336e06f
#define NMP_GRAV   9.80616f
#define NMP_NSNOW 3
#define NMP_NSOIL 4
#define NMP_NLAY  7
#define NMP_OFF   2
'''
    body = _lift_float_types(
        "\n\n".join([atm_fn, csnow_fn, tdfcnd_fn, thermo_fn, hrt_fn, rosr_fn, hstep_fn, tsnosoi_core, tsnosoi_fn, phase_core, phase_fn]),
        lift_real=True,
    )
    is_tl = (mode == "tl")
    ad_t = "ad::Dual<float>" if is_tl else "ad::RevVar<float>"

    def _slab_wrapper(kname: str, dname: str, nin: int, nix: int, nout: int) -> str:
        if is_tl:
            return f'''
extern "C" __global__ void {kname}_tl(
    const float *v_xs, const float *d_xs, const int *ixs,
    float *v_ys, float *d_ys, int ncase)
{{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ncase) return;
    using ad_t = ad::Dual<float>;
    ad::DualInPtr<float> xs{{v_xs, d_xs}};
    ad::DualOutPtr<float> ys{{v_ys, d_ys}};
    ad_t x_loc[{nin}], y_loc[{nout}];
    for (int k = 0; k < {nin}; ++k) x_loc[k] = xs[(size_t)idx * {nin} + k];
    nmp_body::{dname}(x_loc, ixs + (size_t)idx * {nix}, y_loc, 1);
    for (int k = 0; k < {nout}; ++k) ys[(size_t)idx * {nout} + k] = y_loc[k];
}}
'''
        return f'''
extern "C" __global__ void {kname}_ad(
    const float *v_xs, float *g_xs, const int *ixs,
    float *v_ys, const float *gy_ys, int ncase,
    ad::RevNode<float>* _ad_nodes, float* _ad_adj, size_t _ad_max_threads, uint32_t _ad_max_nodes,
    int* _ad_overflow, int _ad_use_atomic, uint32_t* _ad_thread_nn, uint32_t* _ad_peak,
    int _ad_col0, int _ad_col1)
{{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ncase) return;
    using ad_t = ad::RevVar<float>;
    if (ad::ad_flat_tid() < (size_t)_ad_col0 || ad::ad_flat_tid() >= (size_t)_ad_col1) return;
    ad::RevTape<float> _tape(_ad_nodes, _ad_adj, ad::ad_flat_tid() - (size_t)_ad_col0, _ad_max_threads, _ad_max_nodes, _ad_overflow, _ad_thread_nn, _ad_peak);
    float* _g_in[1] = {{g_xs}};
    ad::RevSweepGuard<float> _guard{{&_tape, _g_in, _ad_use_atomic == 1, _ad_use_atomic == 2}};
    ad::RevInPtr<float> xs{{v_xs, &_tape, 0, 0}};
    ad::RevOutPtr<float> ys{{v_ys, gy_ys, &_tape}};
    ad_t x_loc[{nin}], y_loc[{nout}];
    for (int k = 0; k < {nin}; ++k) x_loc[k] = xs[(size_t)idx * {nin} + k];
    nmp_body::{dname}(x_loc, ixs + (size_t)idx * {nix}, y_loc, 1);
    for (int k = 0; k < {nout}; ++k) ys[(size_t)idx * {nout} + k] = y_loc[k];
}}
'''

    wrappers = (
        _slab_wrapper("noahmp_leaf_atm", "d_leaf_atm", 11, 1, 17)
        + _slab_wrapper("noahmp_leaf_thermoprop", "d_leaf_thermoprop", 44, 4, 30)
        + _slab_wrapper("noahmp_thermal_tsnosoi", "d_thermal_tsnosoi", 42, 5, 8)
        + _slab_wrapper("noahmp_thermal_phasechange", "d_thermal_phasechange", 57, 4, 32)
    )
    code = f'''{_preamble()}
#include "{OPS_HEADER}"
{leaves_libm}
#undef AD
#undef SU
#undef MU
#undef DV
{consts}
namespace nmp_body {{
using namespace ad;
using ad_t = {ad_t};
#define AD(a, b) nmp_ad::ad_fadd((a), (b))
#define SU(a, b) nmp_ad::ad_fsub((a), (b))
#define MU(a, b) nmp_ad::ad_fmul((a), (b))
#define DV(a, b) nmp_ad::ad_fdiv((a), (b))
NMP_WRAP_EXP(r_exp)
NMP_WRAP_LOG(r_log)
NMP_WRAP_LOG10(r_log10)
NMP_WRAP_POW(r_pow)
{body}
#undef AD
#undef SU
#undef MU
#undef DV
}}
{wrappers}
'''
    return _compile_cu(f"noahmp_leaves_thermal_{mode}", code)


@lru_cache(maxsize=2)
def _build_leaf_atm_d64_mod(mode: str) -> cp.RawModule:
    """FP32 primal + FP64 derivative build for ``noahmp_leaf_atm``.

    Eliminates FP32 cancellation in ``fp = (qprecc + qprecl) / (10*qprecc + qprecl)``
    at tiny precipitation rates while keeping 0 differing forward bits.
    """
    leaves_src = (KERNEL_DIR / "noahmp_leaves.cu").read_text(encoding="utf-8")
    leaves_libm = leaves_src[: leaves_src.index("#define NMP_TFRZ")]
    atm_fn = _global_to_device_single_col(_extract_function(leaves_src, "noahmp_leaf_atm"), "noahmp_leaf_atm", "d_leaf_atm", "idx")
    body = _lift_float_types(atm_fn, lift_real=True)
    is_tl = (mode == "tl")
    ad_t = "tempo_ad::ADual" if is_tl else "tempo_ad::ARev"

    if is_tl:
        wrapper = r'''
extern "C" __global__ void noahmp_leaf_atm_tl(
    const float *v_xs, const double *d_xs, const int *ixs,
    float *v_ys, double *d_ys, int ncase)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ncase) return;
    using ad_t = tempo_ad::ADual;
    ad_t x_loc[11], y_loc[17];
    size_t bx = (size_t)idx * 11;
    for (int k = 0; k < 11; ++k) x_loc[k] = ad_t(v_xs[bx + k], d_xs ? d_xs[bx + k] : 0.0);
    nmp_body::d_leaf_atm(x_loc, ixs + (size_t)idx, y_loc, 1);
    size_t by = (size_t)idx * 17;
    for (int k = 0; k < 17; ++k) {
        if (v_ys) v_ys[by + k] = y_loc[k].v;
        if (d_ys) d_ys[by + k] = y_loc[k].d;
    }
}
'''
    else:
        wrapper = r'''
extern "C" __global__ void noahmp_leaf_atm_ad(
    const float *v_xs, double *g_xs, const int *ixs,
    float *v_ys, const double *gy_ys, int ncase,
    tempo_ad::ARevNode* _ad_nodes, double* _ad_adj, size_t _ad_max_threads, uint32_t _ad_max_nodes,
    int* _ad_overflow, int _ad_use_atomic, uint32_t* _ad_thread_nn, uint32_t* _ad_peak,
    int _ad_col0, int _ad_col1)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ncase) return;
    using ad_t = tempo_ad::ARev;
    if ((size_t)idx < (size_t)_ad_col0 || (size_t)idx >= (size_t)_ad_col1) return;
    tempo_ad::ARevTape _tape(_ad_nodes, _ad_adj, (size_t)idx - (size_t)_ad_col0, _ad_max_nodes, _ad_overflow, _ad_peak);
    ad_t x_loc[11], y_loc[17];
    size_t bx = (size_t)idx * 11;
    for (int k = 0; k < 11; ++k) x_loc[k] = _tape.input(0u, (uint64_t)(bx + k), v_xs[bx + k]);
    nmp_body::d_leaf_atm(x_loc, ixs + (size_t)idx, y_loc, 1);
    size_t by = (size_t)idx * 17;
    for (int k = 0; k < 17; ++k) {
        if (v_ys) v_ys[by + k] = y_loc[k].v;
        if (gy_ys) _tape.seed(y_loc[k], gy_ys[by + k]);
    }
    if (_ad_peak && _tape.n_nodes > 0) atomicMax(_ad_peak, _tape.n_nodes);
    if (_ad_overflow && *_ad_overflow) return;
    for (int j = (int)_tape.n_nodes - 1; j >= 0; --j) {
        double a = _tape.adj[j];
        if (a == 0.0) continue;
        const tempo_ad::ARevNode& nd = _tape.nodes[j];
        if (nd.p0 == tempo_ad::AD_LEAF_TAG) {
            if (g_xs) g_xs[nd.leaf.leaf_idx] += a;
        } else {
            if (nd.p0 != tempo_ad::AD_NONE) _tape.adj[nd.p0] += a * nd.op.w0;
            if (nd.p1 != tempo_ad::AD_NONE) _tape.adj[nd.p1] += a * nd.op.w1;
        }
    }
}
'''
    code = f'''{_preamble()}
#include "{RAD_D64_HEADER}"
{leaves_libm}
#undef AD
#undef SU
#undef MU
#undef DV
#define NMP_TFRZ   273.16f
#define NMP_CPAIR  1004.64f
#define NMP_RAIR   287.04f
namespace nmp_body {{
using namespace tempo_ad;
using ad_t = {ad_t};
#define AD(a, b) nmp_d64::ad_fadd((a), (b))
#define SU(a, b) nmp_d64::ad_fsub((a), (b))
#define MU(a, b) nmp_d64::ad_fmul((a), (b))
#define DV(a, b) nmp_d64::ad_fdiv((a), (b))
#define fminf(a, b) nmp_d64::ad_min_b_lt_a((a), (b))
NMP_D64_WRAP_EXP(r_exp)
NMP_D64_WRAP_LOG(r_log)
NMP_D64_WRAP_POW(r_pow)
{body}
#undef AD
#undef SU
#undef MU
#undef DV
#undef fminf
}}
{wrapper}
'''
    return _compile_cu(f"noahmp_leaf_atm_d64_{mode}", code)


# ===========================================================================
# 5. NOAHMP_RADIATION: noahmp_radiation_batch_night_age
#    Exact non-FMA FP32 primal + IEEE FP64 tangents/adjoints (noahmp_rad_d64.cuh)
# ===========================================================================
@lru_cache(maxsize=2)
def _build_radiation_mod(mode: str) -> cp.RawModule:
    src = (KERNEL_DIR / "noahmp_radiation.cu").read_text(encoding="utf-8")
    libm_part = src[: src.index("__device__ void d_snow_age")]
    helpers = "\n\n".join(
        _extract_function(src, fn)
        for fn in ("d_snow_age", "d_snowalb_class", "d_groundalb", "d_surrad", "d_twostream", "d_albedo", "d_radiation")
    )
    body = _lift_float_types(helpers, lift_real=False)
    is_tl = (mode == "tl")
    ad_t = "tempo_ad::ADual" if is_tl else "tempo_ad::ARev"

    if is_tl:
        wrapper = r'''
extern "C" __global__ void noahmp_radiation_batch_night_age_tl(
    const float *v_in, const double *d_in, const int *ist,
    float *v_out, double *d_out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    using ad_t = tempo_ad::ADual;
    ad_t p_loc[56], o_loc[19];
    size_t base_in = (size_t)i * 56;
    for (int k = 0; k < 56; ++k) {
        p_loc[k] = ad_t(v_in[base_in + k], d_in ? d_in[base_in + k] : 0.0);
    }
    nmp_body::d_radiation(p_loc, ist[i], o_loc, true);
    size_t base_out = (size_t)i * 19;
    for (int k = 0; k < 19; ++k) {
        if (v_out) v_out[base_out + k] = o_loc[k].v;
        if (d_out) d_out[base_out + k] = o_loc[k].d;
    }
}
'''
    else:
        wrapper = r'''
extern "C" __global__ void noahmp_radiation_batch_night_age_ad(
    const float *v_in, double *g_in, const int *ist,
    float *v_out, const double *gy_out, int n,
    tempo_ad::ARevNode* _ad_nodes, double* _ad_adj, size_t _ad_max_threads, uint32_t _ad_max_nodes,
    int* _ad_overflow, int _ad_use_atomic, uint32_t* _ad_thread_nn, uint32_t* _ad_peak,
    int _ad_col0, int _ad_col1)
{
    int local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int i = _ad_col0 + local_tid;
    if (i >= _ad_col1 || i >= n) return;
    using ad_t = tempo_ad::ARev;
    size_t tid = (size_t)local_tid;
    tempo_ad::ARevTape _tape(_ad_nodes, _ad_adj, tid, _ad_max_nodes, _ad_overflow, _ad_peak);
    ad_t p_loc[56], o_loc[19];
    size_t base_in = (size_t)i * 56;
    for (int k = 0; k < 56; ++k) {
        p_loc[k] = _tape.input(0u, (uint64_t)(base_in + k), v_in[base_in + k]);
    }
    nmp_body::d_radiation(p_loc, ist[i], o_loc, true);
    size_t base_out = (size_t)i * 19;
    for (int k = 0; k < 19; ++k) {
        if (v_out) v_out[base_out + k] = o_loc[k].v;
        if (gy_out) _tape.seed(o_loc[k], gy_out[base_out + k]);
    }
    if (_ad_peak && _tape.n_nodes > 0) atomicMax(_ad_peak, _tape.n_nodes);
    if (_ad_overflow && *_ad_overflow) return;
    for (int j = (int)_tape.n_nodes - 1; j >= 0; --j) {
        double a = _tape.adj[j];
        if (a == 0.0) continue;
        const tempo_ad::ARevNode& nd = _tape.nodes[j];
        if (nd.p0 == tempo_ad::AD_LEAF_TAG) {
            if (g_in) g_in[nd.leaf.leaf_idx] += a;
        } else {
            if (nd.p0 != tempo_ad::AD_NONE) _tape.adj[nd.p0] += a * nd.op.w0;
            if (nd.p1 != tempo_ad::AD_NONE) _tape.adj[nd.p1] += a * nd.op.w1;
        }
    }
}
'''
    code = f'''#include "{RAD_D64_HEADER}"
{libm_part}
#undef FADD
#undef FSUB
#undef FMUL
#undef FDIV
#undef FSQRT
namespace nmp_body {{
using namespace tempo_ad;
using ad_t = {ad_t};
#define FADD(a, b) nmp_d64::ad_fadd((a), (b))
#define FSUB(a, b) nmp_d64::ad_fsub((a), (b))
#define FMUL(a, b) nmp_d64::ad_fmul((a), (b))
#define FDIV(a, b) nmp_d64::ad_fdiv((a), (b))
#define FSQRT(a)   nmp_d64::ad_fsqrt((a))
#define f_max(a, b)  nmp_d64::ad_max_b_gt_a((a), (b))
#define f_min(a, b)  nmp_d64::ad_min_b_lt_a((a), (b))
#define f_sign(a, b) nmp_d64::ad_f_sign((a), (b))
NMP_D64_WRAP_EXP(glibc_expf)
NMP_D64_WRAP_LOG(glibc_logf)
NMP_D64_WRAP_POW(glibc_powf)
{body}
#undef FADD
#undef FSUB
#undef FMUL
#undef FDIV
#undef FSQRT
#undef f_max
#undef f_min
#undef f_sign
}}
{wrapper}
'''
    return _compile_cu(f"noahmp_radiation_d64_{mode}", code)


# ===========================================================================
# 6. NOAHMP_VEGEFLUX: k_vegeflux_masked
# ===========================================================================
@lru_cache(maxsize=2)
def _build_vegeflux_mod(mode: str) -> cp.RawModule:
    src = (KERNEL_DIR / "noahmp_vegeflux.cu").read_text(encoding="utf-8")
    split_marker = "__device__ __forceinline__ float esat_horner"
    libm_part = src[: src.index(split_marker)]
    phys_end = src.index('extern "C" __global__')
    phys_raw = src[src.index(split_marker) : phys_end]
    p34 = (
        "__device__ __forceinline__ ad_t p3f(ad_t x) { return FM(x, FM(x, x)); }\n"
        "__device__ __forceinline__ ad_t p4f(ad_t x) { ad_t t = FM(x, x); return FM(t, t); }\n"
    )
    body = _lift_float_types(
        phys_raw,
        lift_real=False,
        protect_const_float_params=("const float *c",),
    )
    is_tl = (mode == "tl")
    ad_t = "ad::Dual<float>" if is_tl else "ad::RevVar<float>"

    if is_tl:
        wrapper = r'''
extern "C" __global__ void k_vegeflux_masked_tl(
    const float *v_in, const float *d_in,
    const float *v_pin, const float *d_pin,
    const int *isnow,
    const float *v_dzsnso, const float *d_dzsnso,
    const float *v_stc, const float *d_stc,
    const float *v_df, const float *d_df,
    float *v_out, float *d_out,
    int n, const unsigned char *active)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    using ad_t = ad::Dual<float>;
    ad::DualOutPtr<float> out{v_out, d_out};
    if (!active[i]) {
        for (int j = 0; j < 30; ++j) out[(size_t)i * 30 + j] = ad_t(0.0f);
        return;
    }
    ad::DualInPtr<float> in{v_in, d_in}, pin{v_pin, d_pin}, dzsnso{v_dzsnso, d_dzsnso}, stc{v_stc, d_stc}, df{v_df, d_df};
    ad_t in_l[50], pin_l[14], dz_l[7], stc_l[7], df_l[7], out_l[30];
    for (int k = 0; k < 50; ++k) in_l[k] = in[(size_t)i * 50 + k];
    for (int k = 0; k < 14; ++k) pin_l[k] = pin[(size_t)i * 14 + k];
    for (int k = 0; k < 7; ++k) {
        dz_l[k]  = dzsnso[(size_t)i * 7 + k];
        stc_l[k] = stc[(size_t)i * 7 + k];
        df_l[k]  = df[(size_t)i * 7 + k];
    }
    nmp_body::dev_vege_flux(in_l, pin_l, isnow[i], dz_l, stc_l, df_l, out_l);
    for (int j = 0; j < 30; ++j) out[(size_t)i * 30 + j] = out_l[j];
}
'''
    else:
        wrapper = r'''
extern "C" __global__ void k_vegeflux_masked_ad(
    const float *v_in, float *g_in,
    const float *v_pin, float *g_pin,
    const int *isnow,
    const float *v_dzsnso, float *g_dzsnso,
    const float *v_stc, float *g_stc,
    const float *v_df, float *g_df,
    float *v_out, const float *gy_out,
    int n, const unsigned char *active,
    ad::RevNode<float>* _ad_nodes, float* _ad_adj, size_t _ad_max_threads, uint32_t _ad_max_nodes,
    int* _ad_overflow, int _ad_use_atomic, uint32_t* _ad_thread_nn, uint32_t* _ad_peak,
    int _ad_col0, int _ad_col1)
{
    int local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int i = _ad_col0 + local_tid;
    if (i >= _ad_col1 || i >= n) return;
    using ad_t = ad::RevVar<float>;
    ad::RevTape<float> _tape(_ad_nodes, _ad_adj, (size_t)local_tid, _ad_max_threads, _ad_max_nodes, _ad_overflow, _ad_thread_nn, _ad_peak);
    float* _g_in[5] = {g_in, g_pin, g_dzsnso, g_stc, g_df};
    ad::RevSweepGuard<float> _guard{&_tape, _g_in, _ad_use_atomic == 1, _ad_use_atomic == 2};
    ad::RevOutPtr<float> out{v_out, gy_out, &_tape};
    if (!active[i]) {
        for (int j = 0; j < 30; ++j) out[(size_t)i * 30 + j] = ad_t(0.0f);
        return;
    }
    ad::RevInPtr<float> in{v_in, &_tape, 0, 0}, pin{v_pin, &_tape, 1, 0};
    ad::RevInPtr<float> dzsnso{v_dzsnso, &_tape, 2, 0}, stc{v_stc, &_tape, 3, 0}, df{v_df, &_tape, 4, 0};
    ad_t in_l[50], pin_l[14], dz_l[7], stc_l[7], df_l[7], out_l[30];
    for (int k = 0; k < 50; ++k) in_l[k] = in[(size_t)i * 50 + k];
    for (int k = 0; k < 14; ++k) pin_l[k] = pin[(size_t)i * 14 + k];
    for (int k = 0; k < 7; ++k) {
        dz_l[k]  = dzsnso[(size_t)i * 7 + k];
        stc_l[k] = stc[(size_t)i * 7 + k];
        df_l[k]  = df[(size_t)i * 7 + k];
    }
    nmp_body::dev_vege_flux(in_l, pin_l, isnow[i], dz_l, stc_l, df_l, out_l);
    for (int j = 0; j < 30; ++j) out[(size_t)i * 30 + j] = out_l[j];
}
'''
    libm_part_clean = libm_part.replace("typedef unsigned int uint32_t;", "// uint32_t from ad_dual_rev.cuh")
    libm_part_clean = libm_part_clean.replace("typedef int int32_t;", "// int32_t from ad_dual_rev.cuh")
    code = f'''#include "{OPS_HEADER}"
{libm_part_clean}
#undef FA
#undef FS
#undef FM
#undef FD
#undef FSQ
namespace nmp_body {{
using namespace ad;
using ad_t = {ad_t};
#define FA(a, b) nmp_ad::ad_fadd((a), (b))
#define FS(a, b) nmp_ad::ad_fsub((a), (b))
#define FM(a, b) nmp_ad::ad_fmul((a), (b))
#define FD(a, b) nmp_ad::ad_fdiv((a), (b))
#define FSQ(a)   nmp_ad::ad_fsqrt((a))
#define fmnf(a, b) nmp_ad::ad_min_lt((a), (b))
#define fmxf(a, b) nmp_ad::ad_max_gt((a), (b))
NMP_WRAP_EXP(glibc_expf)
NMP_WRAP_LOG(glibc_logf)
NMP_WRAP_POW(glibc_powf)
NMP_WRAP_ATAN(glibc_atanf)
{p34}
{body}
#undef FA
#undef FS
#undef FM
#undef FD
#undef FSQ
#undef fmnf
#undef fmxf
}}
{wrapper}
'''
    mod = _compile_cu(f"noahmp_vegeflux_{mode}", code)
    for cname, cval in _vege_gpu._constant_tables().items():
        _vege_gpu._copy_constant(mod, cname, cval)
    return mod


# ===========================================================================
# 7. NOAHMP_BAREFLUX: noahmp_bare_flux_masked
#    Exact non-FMA FP32 primal + IEEE FP64 derivatives + MELT_RESET_ESAT
# ===========================================================================
@lru_cache(maxsize=2)
def _build_bareflux_mod(mode: str) -> cp.RawModule:
    src = (KERNEL_DIR / "noahmp_bareflux.cu").read_text(encoding="utf-8")
    split_marker = "__device__ __forceinline__ float powi3"
    libm_part = src[: src.index(split_marker)]
    phys_end = src.index('extern "C" __global__ void noahmp_bare_flux')
    phys_raw = src[src.index(split_marker) : phys_end]
    body = _lift_float_types(phys_raw, lift_real=False)
    is_tl = (mode == "tl")
    ad_t = "tempo_ad::ADual" if is_tl else "tempo_ad::ARev"

    if is_tl:
        wrapper = r'''
extern "C" __global__ void noahmp_bare_flux_masked_tl(
    const float *v_in, const double *d_in, const int *ii,
    float *v_out, double *d_out, int n, const unsigned char *active)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    using ad_t = tempo_ad::ADual;
    size_t bo = (size_t)i * 13;
    if (!active[i]) {
        for (int k = 0; k < 13; ++k) {
            if (v_out) v_out[bo + k] = 0.0f;
            if (d_out) d_out[bo + k] = 0.0;
        }
        return;
    }
    ad_t p_loc[53], o_loc[13];
    size_t bi = (size_t)i * 53;
    for (int k = 0; k < 53; ++k) p_loc[k] = ad_t(v_in[bi + k], d_in ? d_in[bi + k] : 0.0);
    nmp_body::d_bare_flux(p_loc, ii + (size_t)i * 5, o_loc);
    for (int k = 0; k < 13; ++k) {
        if (v_out) v_out[bo + k] = o_loc[k].v;
        if (d_out) d_out[bo + k] = o_loc[k].d;
    }
}
'''
    else:
        wrapper = r'''
extern "C" __global__ void noahmp_bare_flux_masked_ad(
    const float *v_in, double *g_in, const int *ii,
    float *v_out, const double *gy_out, int n, const unsigned char *active,
    tempo_ad::ARevNode* _ad_nodes, double* _ad_adj, size_t _ad_max_threads, uint32_t _ad_max_nodes,
    int* _ad_overflow, int _ad_use_atomic, uint32_t* _ad_thread_nn, uint32_t* _ad_peak,
    int _ad_col0, int _ad_col1)
{
    int local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int i = _ad_col0 + local_tid;
    if (i >= _ad_col1 || i >= n) return;
    using ad_t = tempo_ad::ARev;
    size_t bo = (size_t)i * 13;
    if (!active[i]) {
        for (int k = 0; k < 13; ++k) {
            if (v_out) v_out[bo + k] = 0.0f;
        }
        return;
    }
    tempo_ad::ARevTape _tape(_ad_nodes, _ad_adj, (size_t)local_tid, _ad_max_nodes, _ad_overflow, _ad_peak);
    ad_t p_loc[53], o_loc[13];
    size_t bi = (size_t)i * 53;
    for (int k = 0; k < 53; ++k) p_loc[k] = _tape.input(0u, (uint64_t)(bi + k), v_in[bi + k]);
    nmp_body::d_bare_flux(p_loc, ii + (size_t)i * 5, o_loc);
    for (int k = 0; k < 13; ++k) {
        if (v_out) v_out[bo + k] = o_loc[k].v;
        if (gy_out) _tape.seed(o_loc[k], gy_out[bo + k]);
    }
    if (_ad_peak && _tape.n_nodes > 0) atomicMax(_ad_peak, _tape.n_nodes);
    if (_ad_overflow && *_ad_overflow) return;
    for (int j = (int)_tape.n_nodes - 1; j >= 0; --j) {
        double a = _tape.adj[j];
        if (a == 0.0) continue;
        const tempo_ad::ARevNode& nd = _tape.nodes[j];
        if (nd.p0 == tempo_ad::AD_LEAF_TAG) {
            if (g_in) g_in[nd.leaf.leaf_idx] += a;
        } else {
            if (nd.p0 != tempo_ad::AD_NONE) _tape.adj[nd.p0] += a * nd.op.w0;
            if (nd.p1 != tempo_ad::AD_NONE) _tape.adj[nd.p1] += a * nd.op.w1;
        }
    }
}
'''
    atan_wrap = r'''
__device__ __forceinline__ float glibc_atanf(float x) { return ::glibc_atanf(x); }
__device__ __forceinline__ tempo_ad::ADual glibc_atanf(const tempo_ad::ADual& x) {
    float v = ::glibc_atanf(x.v);
    double w = 1.0 / (1.0 + (double)x.v * (double)x.v);
    return tempo_ad::ADual(v, w * x.d);
}
__device__ __forceinline__ tempo_ad::ARev glibc_atanf(const tempo_ad::ARev& x) {
    float v = ::glibc_atanf(x.v);
    double w = 1.0 / (1.0 + (double)x.v * (double)x.v);
    return tempo_ad::rev_unary(x, v, w);
}
template <typename A, typename B, typename = typename tempo_ad::enable_if<tempo_ad::is_arith<A>::value && tempo_ad::is_arith<B>::value>::type>
__device__ __forceinline__ float bf_min(A a_, B b_) { float a = (float)a_, b = (float)b_; return (a < b) ? a : b; }
__device__ __forceinline__ tempo_ad::ADual bf_min(const tempo_ad::ADual& a, const tempo_ad::ADual& b) { return (a < b) ? a : b; }
__device__ __forceinline__ tempo_ad::ARev bf_min(const tempo_ad::ARev& a, const tempo_ad::ARev& b) { return (a < b) ? a : b; }
template <typename A, typename B, typename = typename tempo_ad::enable_if<tempo_ad::is_arith<A>::value && tempo_ad::is_arith<B>::value>::type>
__device__ __forceinline__ float bf_max(A a_, B b_) { float a = (float)a_, b = (float)b_; return (a > b) ? a : b; }
__device__ __forceinline__ tempo_ad::ADual bf_max(const tempo_ad::ADual& a, const tempo_ad::ADual& b) { return (a > b) ? a : b; }
__device__ __forceinline__ tempo_ad::ARev bf_max(const tempo_ad::ARev& a, const tempo_ad::ARev& b) { return (a > b) ? a : b; }
'''
    code = f'''#include "{RAD_D64_HEADER}"
{libm_part}
#undef FADD
#undef FSUB
#undef FMUL
#undef FDIV
#undef FSQRT
namespace nmp_body {{
using namespace tempo_ad;
using ad_t = {ad_t};
#define FADD(a, b) nmp_d64::ad_fadd((a), (b))
#define FSUB(a, b) nmp_d64::ad_fsub((a), (b))
#define FMUL(a, b) nmp_d64::ad_fmul((a), (b))
#define FDIV(a, b) nmp_d64::ad_fdiv((a), (b))
#define FSQRT(a)   nmp_d64::ad_fsqrt((a))
#define f_min(a, b) bf_min((a), (b))
#define f_max(a, b) bf_max((a), (b))
NMP_D64_WRAP_LOG(glibc_logf)
NMP_D64_WRAP_POW(glibc_powf)
{atan_wrap}
{body}
#undef FADD
#undef FSUB
#undef FMUL
#undef FDIV
#undef FSQRT
#undef f_min
#undef f_max
}}
{wrapper}
'''
    return _compile_cu(f"noahmp_bareflux_d64_{mode}", code, options=("--ftz=false",))


# ===========================================================================
# 8. NOAHMP_WATER: k_water
# ===========================================================================
@lru_cache(maxsize=2)
def _build_water_mod(mode: str) -> cp.RawModule:
    src = (KERNEL_DIR / "noahmp_water.cu").read_text(encoding="utf-8")
    split_marker = "__device__ void d_wdfcnd1"
    libm_part = src[: src.index(split_marker)]
    phys_end = src.index('extern "C" __global__ void k_water(')
    phys_raw = src[src.index(split_marker) : phys_end]
    body = _lift_float_types(phys_raw, lift_real=False)
    is_tl = (mode == "tl")
    ad_t = "ad::Dual<float>" if is_tl else "ad::RevVar<float>"

    if is_tl:
        wrapper = r'''
extern "C" __global__ void k_water_tl(
    const float *v_par, const float *d_par,
    const float *v_fin, const float *d_fin,
    const int *iin,
    float *v_fout, float *d_fout,
    int *iout, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    using ad_t = ad::Dual<float>;
    ad::DualInPtr<float> par{v_par, d_par}, fin{v_fin, d_fin};
    ad::DualOutPtr<float> fout{v_fout, d_fout};
    ad_t p_l[26], x_l[76], q_l[74];
    for (int k = 0; k < 26; ++k) p_l[k] = par[(size_t)tid * 26 + k];
    for (int k = 0; k < 76; ++k) x_l[k] = fin[(size_t)tid * 76 + k];
    for (int k = 0; k < 74; ++k) q_l[k] = ad_t(0.0f);
    const int *ip = iin + (size_t)tid * 9;
    nmp_body::Col col;
    nmp_body::col_load(&col, x_l, ip[0]);
    ad_t smc[4], acc_etrani[4];
    for (int k = 0; k < 4; ++k) {
        smc[k] = x_l[W_SMC + k];
        acc_etrani[k] = x_l[W_ACC_ETRANI + k];
    }
    nmp_body::d_water(p_l, ip[1], ip[2], ip[3], &col, smc, ip + 6, x_l + W_FICEOLD,
                      x_l + W_ZSOIL, x_l + W_BTRANI,
                      x_l[W_DT], x_l[W_FCEV], x_l[W_FCTR], x_l[W_ELAI], x_l[W_ESAI], x_l[W_FVEG],
                      x_l[W_BDFALL], ip[4], ip[5], x_l[W_SFCTMP], x_l[W_QVAP], x_l[W_QDEW],
                      x_l[W_QSNOW], x_l[W_QRAIN], x_l[W_SNOWHIN], x_l[W_PONDING],
                      x_l[W_CANLIQ], x_l[W_CANICE], x_l[W_TV], x_l[W_WSLAKE],
                      x_l[W_ACC_QINSUR], x_l[W_ACC_QSEVA], acc_etrani, q_l);
    int io_val = 0;
    nmp_body::col_store(&col, q_l, &io_val);
    if (iout) iout[tid] = io_val;
    for (int k = 0; k < 74; ++k) fout[(size_t)tid * 74 + k] = q_l[k];
}
'''
    else:
        wrapper = r'''
extern "C" __global__ void k_water_ad(
    const float *v_par, float *g_par,
    const float *v_fin, float *g_fin,
    const int *iin,
    float *v_fout, const float *gy_fout,
    int *iout, int n,
    ad::RevNode<float>* _ad_nodes, float* _ad_adj, size_t _ad_max_threads, uint32_t _ad_max_nodes,
    int* _ad_overflow, int _ad_use_atomic, uint32_t* _ad_thread_nn, uint32_t* _ad_peak,
    int _ad_col0, int _ad_col1)
{
    int local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = _ad_col0 + local_tid;
    if (tid >= _ad_col1 || tid >= n) return;
    using ad_t = ad::RevVar<float>;
    ad::RevTape<float> _tape(_ad_nodes, _ad_adj, (size_t)local_tid, _ad_max_threads, _ad_max_nodes, _ad_overflow, _ad_thread_nn, _ad_peak);
    float* _g_in[2] = {g_par, g_fin};
    ad::RevSweepGuard<float> _guard{&_tape, _g_in, _ad_use_atomic == 1, _ad_use_atomic == 2};
    ad::RevInPtr<float> par{v_par, &_tape, 0, 0}, fin{v_fin, &_tape, 1, 0};
    ad::RevOutPtr<float> fout{v_fout, gy_fout, &_tape};
    ad_t p_l[26], x_l[76], q_l[74];
    for (int k = 0; k < 26; ++k) p_l[k] = par[(size_t)tid * 26 + k];
    for (int k = 0; k < 76; ++k) x_l[k] = fin[(size_t)tid * 76 + k];
    for (int k = 0; k < 74; ++k) q_l[k] = ad_t(0.0f);
    const int *ip = iin + (size_t)tid * 9;
    nmp_body::Col col;
    nmp_body::col_load(&col, x_l, ip[0]);
    ad_t smc[4], acc_etrani[4];
    for (int k = 0; k < 4; ++k) {
        smc[k] = x_l[W_SMC + k];
        acc_etrani[k] = x_l[W_ACC_ETRANI + k];
    }
    nmp_body::d_water(p_l, ip[1], ip[2], ip[3], &col, smc, ip + 6, x_l + W_FICEOLD,
                      x_l + W_ZSOIL, x_l + W_BTRANI,
                      x_l[W_DT], x_l[W_FCEV], x_l[W_FCTR], x_l[W_ELAI], x_l[W_ESAI], x_l[W_FVEG],
                      x_l[W_BDFALL], ip[4], ip[5], x_l[W_SFCTMP], x_l[W_QVAP], x_l[W_QDEW],
                      x_l[W_QSNOW], x_l[W_QRAIN], x_l[W_SNOWHIN], x_l[W_PONDING],
                      x_l[W_CANLIQ], x_l[W_CANICE], x_l[W_TV], x_l[W_WSLAKE],
                      x_l[W_ACC_QINSUR], x_l[W_ACC_QSEVA], acc_etrani, q_l);
    int io_val = 0;
    nmp_body::col_store(&col, q_l, &io_val);
    if (iout) iout[tid] = io_val;
    for (int k = 0; k < 74; ++k) fout[(size_t)tid * 74 + k] = q_l[k];
}
'''
    code = f'''#include "{OPS_HEADER}"
{libm_part}
#undef FADD
#undef FSUB
#undef FMUL
#undef FDIV
namespace nmp_body {{
using namespace ad;
using ad_t = {ad_t};
#define FADD(a, b) nmp_ad::ad_fadd((a), (b))
#define FSUB(a, b) nmp_ad::ad_fsub((a), (b))
#define FMUL(a, b) nmp_ad::ad_fmul((a), (b))
#define FDIV(a, b) nmp_ad::ad_fdiv((a), (b))
#define f_max(a, b) nmp_ad::ad_max_b_gt_a((a), (b))
#define f_min(a, b) nmp_ad::ad_min_b_lt_a((a), (b))
#define f_abs(a)    nmp_ad::ad_f_abs((a))
#define f_neg(a)    nmp_ad::ad_f_neg((a))
NMP_WRAP_EXP(glibc_expf)
NMP_WRAP_POW(glibc_powf)
{body}
#undef FADD
#undef FSUB
#undef FMUL
#undef FDIV
#undef f_max
#undef f_min
#undef f_abs
#undef f_neg
}}
{wrapper}
'''
    return _compile_cu(f"noahmp_water_{mode}", code)


# ===========================================================================
# Unmodified Kernel Loaders & Runners
# ===========================================================================
@lru_cache(maxsize=None)
def _get_unmod_kernel(kname: str):
    if kname in ("nmp_slab_expf", "nmp_slab_powf", "nmp_slab_tanhf"):
        return compile_runtime_unit("noahmp_libm_slab", module_key="nmp_unmod_libm").get_function(kname)
    if kname == "noahmp_leaf_atm":
        return get_kernel("noahmp_leaves", kname)
    if kname in ("noahmp_leaf_thermoprop", "noahmp_thermal_tsnosoi", "noahmp_thermal_phasechange"):
        return compile_runtime_unit("noahmp_thermal", module_key="nmp_unmod_thermal").get_function(kname)
    if kname in ("noahmp_phenology", "noahmp_precip_heat"):
        return get_kernel("noahmp_vegprecip", kname)
    if kname == "noahmp_radiation_batch_night_age":
        return get_kernel("noahmp_radiation", kname)
    if kname == "k_vegeflux_masked":
        return _vege_gpu._module(False, selected_options=False, atan_profile="glibc_2_39").get_function(kname)
    if kname == "noahmp_bare_flux_masked":
        return compile_runtime_unit("noahmp_bareflux", module_key="nmp_unmod_bare", selected_options=True).get_function(kname)
    if kname == "k_water":
        return get_kernel("noahmp_water", kname)
    if kname in ("k_sflx_marshal", "k_sflx_error"):
        return get_kernel("noahmp_sflx", kname)
    if kname == "noahmp_glacier_driver_resident":
        return compile_runtime_unit("noahmp_glacier", module_key="nmp_unmod_glacier", selected_options=True).get_function(kname)
    raise KeyError(f"Unknown noahmp kernel: {kname}")


def _scalar_val(spec: dict):
    dt = spec.get("dtype", "int32")
    if dt in ("int", "int32", "int64", "uint32", "uint64", "bool", "bool_"):
        cls = getattr(np, dt, np.int32) if dt != "int" else np.int32
        return cls(spec["value"])
    cls = getattr(np, dt, np.float32) if dt != "float" else np.float32
    return cls(spec["value"])


#: the most card memory one reverse launch's per-thread tapes take (bytes), and at most half of what the card has
#: free. At T127 on a 16 GB card a whole-grid tape (4,294,967,296 bytes) did not fit beside the window's tape.
TAPE_WINDOW_BYTES = 1 << 30


def _thread_window(total_threads: int, max_nodes: int, deriv_fp64: bool, block_x: int) -> int:
    """Threads per reverse launch: all of them when their tapes fit the budget, else a multiple of the block."""
    node_bytes = (24 if deriv_fp64 else 16) + (8 if deriv_fp64 else 4)
    from .tempo_ad import _card_free_bytes
    budget = min(TAPE_WINDOW_BYTES, _card_free_bytes() // 2)
    fit = max(1, budget // max(1, int(max_nodes) * node_bytes))
    if fit >= total_threads:
        return int(total_threads)
    return max(int(block_x), (fit // int(block_x)) * int(block_x))


def _grid_threads(meta: dict) -> int:
    return int(np.prod(meta["grid"])) * int(np.prod(meta["block"]))


def _make_unmod_runner(kname: str):
    def _run(in_dev: dict[int, cp.ndarray], meta: dict) -> dict[int, cp.ndarray]:
        fn = _get_unmod_kernel(kname)
        args = [
            in_dev[sp["idx"]] if sp["kind"] == "ndarray" else _scalar_val(sp)
            for sp in meta["arg_specs"]
        ]
        fn(tuple(meta["grid"]), tuple(meta["block"]), tuple(args))
        return in_dev
    return _run


def _make_tape_runners(
    kname: str,
    mod_builder,
    active_in: list[int],
    active_out: list[int],
    init_max_nodes: int = 4096,
    stats_box: dict | None = None,
    *,
    deriv_fp64: bool = False,
    tiled: bool = False,
    chunk_cols: int = 4096,
):
    in_set = set(active_in)
    out_set = set(active_out)
    d_dtype = cp.float64 if deriv_fp64 else cp.float32

    def _build_args(in_dev, meta, mode, aux_in=None, aux_out=None):
        args = []
        out_v = {}
        out_d = {}
        grads = {}
        for sp in meta["arg_specs"]:
            idx = sp["idx"]
            if sp["kind"] != "ndarray":
                args.append(_scalar_val(sp))
                continue
            if idx in in_set:
                arr = in_dev[idx]
                args.append(arr)
                if mode == "tl":
                    if aux_in is not None and idx in aux_in:
                        args.append(cp.ascontiguousarray(aux_in[idx], dtype=d_dtype))
                    else:
                        args.append(cp.zeros(arr.shape, dtype=d_dtype))
                else:
                    g = cp.zeros(arr.shape, dtype=d_dtype)
                    grads[idx] = g
                    args.append(g)
            elif idx in out_set:
                arr = in_dev[idx]
                vo = cp.empty_like(arr)
                out_v[idx] = vo
                args.append(vo)
                if mode == "tl":
                    do = cp.zeros(arr.shape, dtype=d_dtype)
                    out_d[idx] = do
                    args.append(do)
                else:
                    args.append(cp.ascontiguousarray(aux_out[idx], dtype=d_dtype))
            else:
                args.append(in_dev[idx])
        return args, out_v, out_d, grads

    def run_fwd_ad(in_dev: dict[int, cp.ndarray], meta: dict) -> dict[int, cp.ndarray]:
        fn = mod_builder("tl").get_function(f"{kname}_tl")
        args, out_v, _, _ = _build_args(in_dev, meta, "tl")
        fn(tuple(meta["grid"]), tuple(meta["block"]), tuple(args))
        res = dict(in_dev)
        res.update(out_v)
        return res

    def run_jvp(in_dev: dict[int, cp.ndarray], dx_dev: dict[int, cp.ndarray], meta: dict) -> dict[int, cp.ndarray]:
        fn = mod_builder("tl").get_function(f"{kname}_tl")
        args, _, out_d, _ = _build_args(in_dev, meta, "tl", aux_in=dx_dev)
        fn(tuple(meta["grid"]), tuple(meta["block"]), tuple(args))
        return out_d

    def run_bwd(in_dev: dict[int, cp.ndarray], dy_dev: dict[int, cp.ndarray], meta: dict) -> dict[int, cp.ndarray]:
        fn = mod_builder("ad").get_function(f"{kname}_ad")
        total_threads = _grid_threads(meta)
        block_x = int(meta["block"][0])
        max_nodes = init_max_nodes
        while True:
            if tiled:
                chunk_n = min(int(chunk_cols), total_threads)
                chunk_threads = ((chunk_n + block_x - 1) // block_x) * block_x
                nodes, adj, overflow, peak = _get_tape_buffers(chunk_threads, max_nodes, deriv_fp64=deriv_fp64)
                base_args, _, _, grads = _build_args(in_dev, meta, "ad", aux_out=dy_dev)
                ov = 0
                pk = 0
                for col0 in range(0, total_threads, chunk_n):
                    col1 = min(total_threads, col0 + chunk_n)
                    cgrid = ((col1 - col0 + block_x - 1) // block_x,)
                    overflow.fill(0)
                    args = list(base_args)
                    args.extend([
                        nodes,
                        adj,
                        np.uint64(chunk_threads),
                        np.uint32(max_nodes),
                        overflow,
                        np.int32(0),
                        np.uint64(0),
                        peak,
                        np.int32(col0),
                        np.int32(col1),
                    ])
                    fn(cgrid, (block_x,), tuple(args))
                    ov = int(overflow.item())
                    pk = max(pk, int(peak.item()))
                    if ov != 0:
                        break
            else:
                # The whole grid runs in each launch; a thread outside [col0, col1) returns at once, so the tape
                # holds one window of threads. Each thread writes only its own words (no atomics), so the window
                # changes memory, never a word.
                window = _thread_window(total_threads, max_nodes, deriv_fp64, block_x)
                nodes, adj, overflow, peak = _get_tape_buffers(window, max_nodes, deriv_fp64=deriv_fp64)
                base_args, _, _, grads = _build_args(in_dev, meta, "ad", aux_out=dy_dev)
                ov = 0
                pk = 0
                for col0 in range(0, total_threads, window):
                    col1 = min(total_threads, col0 + window)
                    overflow.fill(0)
                    args = list(base_args)
                    args.extend([
                        nodes,
                        adj,
                        np.uint64(window),
                        np.uint32(max_nodes),
                        overflow,
                        np.int32(0),
                        np.uint64(0),
                        peak,
                        np.int32(col0),
                        np.int32(col1),
                    ])
                    fn(tuple(meta["grid"]), tuple(meta["block"]), tuple(args))
                    ov = int(overflow.item())
                    pk = max(pk, int(peak.item()))
                    if ov != 0:
                        break
            if ov == 0:
                if stats_box is not None:
                    stats_box["peak_nodes"] = max(stats_box.get("peak_nodes", 0), pk)
                    stats_box["tape_overflow"] = 0
                    stats_box["max_nodes"] = max_nodes
                return grads
            if max_nodes >= 131072:
                raise RuntimeError(f"Tape overflow in {kname}_ad even at max_nodes={max_nodes} (peak={pk})")
            max_nodes *= 2

    return run_fwd_ad, run_jvp, run_bwd


def _make_libm_runners(kname: str, active_in: list[int], active_out: list[int], stats_box: dict):
    def run_fwd_ad(in_dev, meta):
        fn = _build_libm_slab_mod().get_function(f"{kname}_tl")
        n = _scalar_val(meta["arg_specs"][-1])
        out = cp.empty_like(in_dev[active_out[0]])
        if kname == "nmp_slab_powf":
            z0 = cp.zeros_like(in_dev[0])
            z1 = cp.zeros_like(in_dev[1])
            fn(tuple(meta["grid"]), tuple(meta["block"]), (in_dev[0], z0, in_dev[1], z1, out, np.uint64(0), n))
        else:
            z0 = cp.zeros_like(in_dev[0])
            fn(tuple(meta["grid"]), tuple(meta["block"]), (in_dev[0], z0, out, np.uint64(0), n))
        res = dict(in_dev)
        res[active_out[0]] = out
        return res

    def run_jvp(in_dev, dx_dev, meta):
        fn = _build_libm_slab_mod().get_function(f"{kname}_tl")
        n = _scalar_val(meta["arg_specs"][-1])
        dout = cp.empty_like(in_dev[active_out[0]])
        if kname == "nmp_slab_powf":
            fn(tuple(meta["grid"]), tuple(meta["block"]), (in_dev[0], dx_dev[0], in_dev[1], dx_dev[1], np.uint64(0), dout, n))
        else:
            fn(tuple(meta["grid"]), tuple(meta["block"]), (in_dev[0], dx_dev[0], np.uint64(0), dout, n))
        return {active_out[0]: dout}

    def run_bwd(in_dev, dy_dev, meta):
        fn = _build_libm_slab_mod().get_function(f"{kname}_ad")
        n = _scalar_val(meta["arg_specs"][-1])
        stats_box["peak_nodes"] = 0
        stats_box["tape_overflow"] = 0
        stats_box["max_nodes"] = 0
        if kname == "nmp_slab_powf":
            gx = cp.empty_like(in_dev[0])
            gy = cp.empty_like(in_dev[1])
            fn(tuple(meta["grid"]), tuple(meta["block"]), (in_dev[0], gx, in_dev[1], gy, np.uint64(0), dy_dev[2], n))
            return {0: gx, 1: gy}
        gx = cp.empty_like(in_dev[0])
        fn(tuple(meta["grid"]), tuple(meta["block"]), (in_dev[0], gx, np.uint64(0), dy_dev[1], n))
        return {0: gx}

    return run_fwd_ad, run_jvp, run_bwd


def _make_glacier_runners(active_in: list[int], active_out: list[int], stats_box: dict):
    inout_set = set(active_in) & set(active_out)

    def _assert_inactive(in_dev):
        active_mask = in_dev[83]
        if bool(cp.any(active_mask).item()):
            raise NotImplementedError("Active glacier cells detected in Noah-MP (frozen columns are handled separately).")

    def run_fwd_ad(in_dev, meta):
        _assert_inactive(in_dev)
        if 129 in in_dev:
            in_dev[129].fill(0)
        return in_dev

    def run_jvp(in_dev, dx_dev, meta):
        _assert_inactive(in_dev)
        return {oi: (dx_dev[oi].copy() if oi in inout_set else cp.zeros_like(in_dev[oi])) for oi in active_out}

    def run_bwd(in_dev, dy_dev, meta):
        _assert_inactive(in_dev)
        stats_box["peak_nodes"] = 0
        stats_box["tape_overflow"] = 0
        stats_box["max_nodes"] = 0
        return {ii: (dy_dev[ii].copy() if ii in inout_set else cp.zeros_like(in_dev[ii])) for ii in active_in}

    return run_fwd_ad, run_jvp, run_bwd


_TILED_KERNELS = frozenset({
    "noahmp_radiation_batch_night_age",
    "k_vegeflux_masked",
    "noahmp_bare_flux_masked",
    "k_water",
})

_KERNEL_SPECS = [
    ("nmp_slab_expf", "libm", [0], [1], 0, False),
    ("nmp_slab_powf", "libm", [0, 1], [2], 0, False),
    ("nmp_slab_tanhf", "libm", [0], [1], 0, False),
    ("noahmp_leaf_atm", _build_leaf_atm_d64_mod, [0], [2], 1024, True),
    ("noahmp_leaf_thermoprop", _build_leaves_thermal_mod, [0], [2], 2048, False),
    ("noahmp_phenology", _build_vegprecip_mod, [7, 8, 9, 10, 11, 12, 13, 14, 15], [16, 17, 18, 19, 20, 21], 1024, False),
    ("noahmp_precip_heat", _build_vegprecip_mod, list(range(2, 18)), list(range(18, 34)), 1024, False),
    ("noahmp_radiation_batch_night_age", _build_radiation_mod, [0], [2], 4096, True),
    ("k_vegeflux_masked", _build_vegeflux_mod, [0, 1, 3, 4, 5], [6], 16384, False),
    ("noahmp_bare_flux_masked", _build_bareflux_mod, [0], [2], 8192, True),
    ("noahmp_thermal_tsnosoi", _build_leaves_thermal_mod, [0], [2], 2048, False),
    ("noahmp_thermal_phasechange", _build_leaves_thermal_mod, [0], [2], 4096, False),
    ("k_water", _build_water_mod, [0, 1], [3], 16384, False),
    ("k_sflx_marshal", _build_sflx_mod, [0, 1, 2, 3, 4, 5, 6, 7], [11, 12, 13], 1024, False),
    ("k_sflx_error", _build_sflx_mod, [0, 1, 2], [5], 1024, False),
    ("noahmp_glacier_driver_resident", "glacier", [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 18], [18, 28, 29, 30, 31], 0, False),
]

AD_REGISTRY: dict[str, dict[str, Any]] = {}

for _name, _builder, _ain, _aout, _mn, _d64 in _KERNEL_SPECS:
    _stats: dict[str, Any] = {"peak_nodes": 0, "tape_overflow": 0, "max_nodes": _mn}
    if _builder == "libm":
        _fwd_ad, _jvp, _bwd = _make_libm_runners(_name, _ain, _aout, _stats)
    elif _builder == "glacier":
        _fwd_ad, _jvp, _bwd = _make_glacier_runners(_ain, _aout, _stats)
    else:
        _fwd_ad, _jvp, _bwd = _make_tape_runners(
            _name, _builder, _ain, _aout, _mn, _stats, deriv_fp64=_d64, tiled=(_name in _TILED_KERNELS)
        )
    AD_REGISTRY[_name] = {
        "family": "noahmp",
        "kernel": _name,
        "precision": "fp32_deriv_fp64" if _d64 else "fp32",
        "deriv_fp64": _d64,
        "active_in_indices": list(_ain),
        "active_out_indices": list(_aout),
        "fwd_unmod": _make_unmod_runner(_name),
        "fwd_ad": _fwd_ad,
        "jvp": _jvp,
        "bwd": _bwd,
        "last_stats": _stats,
    }
