# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Tangent-linear and reverse-mode adjoint kernels for GFS SAS deep convection
and NSCV shallow convection.

Generates and compiles AD sources directly from the installed ``gpuwm`` kernels
(``gfs_sas.cu`` and ``shcu_nscv.cu``) using the shipped ``ad_dual_rev.cuh`` and
``ad_bitexact_math.cuh`` headers.  Zero external packages (no ``hexcore``, no
external tape library) are required.

Note on SAS forward bit-identity: ``SD::operator+,-,*,/`` use the exact IEEE
``__dadd_rn``, ``__dsub_rn``, ``__dmul_rn``, and ``__ddiv_rn`` intrinsics from
``gfs_sas.cu`` so recorded AD/TL forward outputs match the engine kernel with
0 bytes differing.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import cupy as cp
import numpy as np

from ._tempo_edmf_compile import compile_cuda_module, gpuwm_kernels_dir

LAST_PEAK_NODES: dict[str, int] = {}

# Workspace slots per column, as the installed engine's kernels lay them out. The derivative kernels are
# built from those same sources, so their buffers must be sized from the engine too: gpuwm 3.0.8 added
# the convective cloud slots (GFS SAS 54 -> 56, NSCV 22 -> 23), and buffers sized from the old counts left
# the last threads of every tile writing past their workspace (NaN gradients out of SAS and NSCV).


def sas_slots() -> int:
    """``gpuwm.core.sas.SAS_SLOTS``: the engine's GFS SAS workspace slots per column (sas.cu ``S_COUNT``)."""
    from gpuwm.core import sas as _sas
    return int(_sas.SAS_SLOTS)


def nscv_slots() -> int:
    """``gpuwm.core.shcu_nscv.NSCV_SLOTS``: the engine's NSCV workspace slots (shcu_nscv.cu ``NSCV_SLOTS``)."""
    from gpuwm.core import shcu_nscv as _nscv
    return int(_nscv.NSCV_SLOTS)


def _sas_is_strict() -> bool:
    from gpuwm.core import kernels as gwk
    return "--fmad=false" in gwk.module_options("gfs_sas")


def _sas_compile_flags() -> tuple[str, ...]:
    return ("--fmad=false", "--ftz=false") if _sas_is_strict() else ()
_SAS_F32_INS = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
_SAS_F32_OUTS = [30, 31, 32, 33, 34, 35]
_SAS_CHAIN_STAGES = [
    ("sas_prepare_fields", True),
    ("sas_prepare_columns", False),
    ("sas_deep_prepare", True),
    ("sas_column", False),
    ("sas_finish", True),
]
_SAS_CHAIN_ACTIVE_INS = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
_SAS_CHAIN_ACTIVE_OUTS = [30, 31, 32, 33, 34, 35]
_SAS_STAGE_SPECS: dict[str, dict[str, Any]] = {
    "sas_prepare_fields": {
        "ws_writes": True,
        "active_in_indices": [8, 9, 10, 11, 12, 13, 14, 15, 17, 18],
        "active_out_indices": [1],
    },
    "sas_prepare_columns": {
        "ws_writes": True,
        "active_in_indices": [1, 18, 19],
        "active_out_indices": [1],
    },
    "sas_deep_prepare": {
        "ws_writes": True,
        "active_in_indices": [1],
        "active_out_indices": [1],
    },
    "sas_column": {
        "ws_writes": True,
        "active_in_indices": [1, 19],
        "active_out_indices": [1, 34, 35],
    },
    "sas_finish": {
        "ws_writes": False,
        "active_in_indices": [1, 8, 9, 10, 11, 16],
        "active_out_indices": [30, 31, 32, 33],
    },
}

_NSCV_FLAGS = ("--fmad=false", "--ftz=false")
_NSCV_ACTIVE_INS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16]
_NSCV_ACTIVE_OUTS = [17, 18, 19, 20, 21, 22, 23]

_SAS_BUF: dict[str, Any] = {}
_NSCV_BUF: dict[str, Any] = {}


def clear_tape_buffers() -> None:
    _SAS_BUF.clear()
    _NSCV_BUF.clear()
    cp.get_default_memory_pool().free_all_blocks()


def _parse_scalars(meta: dict[str, Any]) -> dict[int, Any]:
    sc = {}
    for sp in meta["arg_specs"]:
        if sp["kind"] == "scalar":
            dt = sp.get("dtype", "int32")
            cls = getattr(np, dt, np.int32) if dt != "int" else np.int32
            if dt == "float":
                cls = np.float32
            sc[sp["idx"]] = cls(sp["value"])
    return sc


def _reconstruct_args_with_null(meta: dict[str, Any], in_dev: dict[int, cp.ndarray]) -> tuple[Any, ...]:
    args = []
    for sp in meta["arg_specs"]:
        idx, kind = sp["idx"], sp["kind"]
        if kind == "ndarray":
            args.append(in_dev[idx])
        elif kind == "scalar":
            dt = sp.get("dtype", "int32")
            cls = getattr(np, dt, np.int32) if dt != "int" else np.int32
            if dt == "float":
                cls = np.float32
            args.append(cls(sp["value"]))
        elif kind == "NoneType":
            args.append(np.uint64(0))
        else:
            raise ValueError(f"Unsupported arg spec at {idx}: {sp}")
    return tuple(args)


# =============================================================================
# 1. Source generation for shcu_nscv (gpuwm.core.kernels shcu_nscv.cu only)
# =============================================================================
def _transform_float_decls(body: str, ad_type: str = "AD_T") -> str:
    out_lines = []
    for line in body.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*"):
            out_lines.append(line)
            continue
        new_line = re.sub(
            r"(^|[;{\s])(const\s+)?float(\s+[A-Za-z_])",
            lambda m: f"{m.group(1)}{m.group(2) or ''}{ad_type}{m.group(3)}",
            line,
        )
        out_lines.append(new_line)
    return "\n".join(out_lines)


#: The opening of the engine's output-only block that writes NSCV's convective cloud water and cover
#: for the radiation (gpuwm 3.0.8, ``launch_shcu_nscv(convective_cloud=True)``). It changes no
#: tendency, so the derivative kernels leave it out (their column has no ``cnvw_out``/``cnvc_out``).
_NSCV_CLOUD_BLOCK = "if (cnvw_out && cnvc_out) {"


def _drop_braced_block(text: str, opening: str) -> str:
    """``text`` without the block that starts at ``opening`` and ends at its matching brace."""
    start = text.find(opening)
    if start < 0:
        return text
    depth = 0
    for i in range(start + len(opening) - 1, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[:start] + text[i + 1:]
    raise ValueError(f"unbalanced braces after {opening!r} in the engine's shcu_nscv.cu")


def _build_shcu_nscv_source() -> str:
    from gpuwm.core import kernels as gwk

    src = gwk.module_source("shcu_nscv")
    idx_const = src.index("struct NscvConst {")
    prefix = src[:idx_const]
    rest = src[idx_const:]

    prefix = prefix.replace("#define NADD(a, b) __fadd_rn((a), (b))", "#define NADD(a, b) ad_be::fadd((a), (b))")
    prefix = prefix.replace("#define NSUB(a, b) __fsub_rn((a), (b))", "#define NSUB(a, b) ad_be::fsub((a), (b))")
    prefix = prefix.replace("#define NMUL(a, b) __fmul_rn((a), (b))", "#define NMUL(a, b) ad_be::fmul((a), (b))")
    prefix = prefix.replace("#define NDIV(a, b) __fdiv_rn((a), (b))", "#define NDIV(a, b) ad_be::fdiv((a), (b))")

    idx_kern = rest.index('extern "C" __global__ void shcu_nscv_column(')
    helpers = rest[:idx_kern]
    kern_text = rest[idx_kern:]

    helpers = helpers.replace(
        "__device__ __forceinline__ float nscv_fpvs_arm(float tr, float x_a,\n                                               float x_b, float psat) {",
        "template <typename AD_T>\n__device__ __forceinline__ AD_T nscv_fpvs_arm(AD_T tr, float x_a,\n                                               float x_b, float psat) {",
        1,
    )
    helpers = helpers.replace(
        "__device__ float nscv_fpvs(float t, const NscvConst& c) {",
        "template <typename AD_T>\n__device__ AD_T nscv_fpvs(AD_T t, const NscvConst& c) {",
        1,
    )
    helpers = helpers.replace(
        "__device__ __forceinline__ float nscv_qes(float t, float pp,\n                                          const NscvConst& c) {",
        "template <typename AD_T>\n__device__ __forceinline__ AD_T nscv_qes(AD_T t, AD_T pp,\n                                          const NscvConst& c) {",
        1,
    )
    idx_fpvs = helpers.index("template <typename AD_T>\n__device__ AD_T nscv_fpvs(")
    h_pre = helpers[:idx_fpvs]
    h_pre = h_pre.replace("gfk_pow(", "ad_be::ad_gfk_pow(").replace("gfk_exp(", "ad_be::ad_gfk_exp(")
    h_post = _transform_float_decls(helpers[idx_fpvs:], "AD_T")
    for old, new in (
        ("gfk_pow(", "ad_be::ad_gfk_pow("),
        ("gfk_exp(", "ad_be::ad_gfk_exp("),
        ("fmaxf(", "ad_be::ad_fmaxf("),
    ):
        h_post = h_post.replace(old, new)
    h_post = h_post.replace("tr = NDIV(c.ttp, 180.0f);", "tr = AD_T(NDIV(c.ttp, 180.0f));")
    h_post = h_post.replace("tr = NDIV(c.ttp, 330.0f);", "tr = AD_T(NDIV(c.ttp, 330.0f));")
    helpers = h_pre + h_post

    body_start = kern_text.index("{") + 1
    body_end = kern_text.rindex("}")
    body = kern_text[body_start:body_end]
    body = _drop_braced_block(body, _NSCV_CLOUD_BLOCK)

    body = body.replace("float* ws = workspace", "AD_T* ws = workspace", 1)
    body = _transform_float_decls(body, "AD_T")
    body = body.replace(
        "const int icps = IN(raincv, 1) > 1.e-30f ? 1 : 0;",
        "const int icps = raincv[col] > 1.e-30f ? 1 : 0;",
        1,
    )
    body = body.replace(
        "#define IN(a, k) (a)[(size_t)((k) - 1) * (size_t)ncol + (size_t)col]",
        "#define IN(a, k) AD_T((a)[(size_t)((k) - 1) * (size_t)ncol + (size_t)col])",
        1,
    )
    body = body.replace(
        "const AD_T hfx_c = hfx[col], qfx_c = qfx[col], hpbl_c = hpbl[col];",
        "const AD_T hfx_c = AD_T(hfx[col]), qfx_c = AD_T(qfx[col]); const float hpbl_c = hpbl[col];",
        1,
    )
    for arr in ("t3d", "qv3d", "u3d", "v3d", "qi3d", "qc3d", "pi3d"):
        body = re.sub(rf"\b{arr}\[at\]", f"AD_T({arr}[at])", body)

    for old, new in (
        ("__fsqrt_rn(", "ad_be::fsqrt("),
        ("gfk_pow(", "ad_be::ad_gfk_pow("),
        ("gfk_exp(", "ad_be::ad_gfk_exp("),
        ("fmaxf(", "ad_be::ad_fmaxf("),
        ("fminf(", "ad_be::ad_fminf("),
        ("fabsf(", "ad_be::ad_fabsf("),
        ("isfinite(", "ad::isfinite("),
    ):
        body = body.replace(old, new)

    body = body.replace(": 0.0f;", ": AD_T(0.0f);")
    body = body.replace("rthshten[at] = 0.0f; rqvshten[at] = 0.0f;", "rthshten[at] = AD_T(0.0f); rqvshten[at] = AD_T(0.0f);")
    body = body.replace("rushten[at] = 0.0f; rvshten[at] = 0.0f;", "rushten[at] = AD_T(0.0f); rvshten[at] = AD_T(0.0f);")
    body = body.replace("rqishten[at] = 0.0f; rqcshten[at] = 0.0f;", "rqishten[at] = AD_T(0.0f); rqcshten[at] = AD_T(0.0f);")
    body = body.replace(
        "if (entered) {\n        hbot[col] = (float)kbot;\n        htop[col] = (float)ktop;\n    }",
        "if (entered) {\n        if (hbot) hbot[col] = (float)kbot;\n        if (htop) htop[col] = (float)ktop;\n    } else {\n        if (hbot && hbot_in) hbot[col] = hbot_in[col];\n        if (htop && htop_in) htop[col] = htop_in[col];\n    }",
        1,
    )
    body = body.replace(
        "pratesh[col] = NDIV(NMUL(rain, 1000.0f), dt);\n",
        "const AD_T _pratesh_val = NDIV(NMUL(rain, 1000.0f), dt);\n    pratesh[col] = _pratesh_val;\n",
        1,
    )
    body = body.replace("ad::isfinite(pratesh[col])", "ad::isfinite(_pratesh_val)", 1)

    nadd_idx = prefix.index("#define NADD")
    return f'''// Derived from gpuwm/core/kernels/shcu_nscv.cu; carries its upstream notice.
#define AD_HAS_GFK_MATH
{prefix[:nadd_idx]}
#include "ad_bitexact_math.cuh"
{prefix[nadd_idx:]}
{helpers}

template <typename AD_T, typename InPtr, typename OutPtr>
__device__ void shcu_nscv_column_impl(
        InPtr t3d, InPtr qv3d, InPtr qc3d, InPtr qi3d,
        InPtr p3d, InPtr p3di, InPtr pi3d, InPtr rho3d,
        InPtr u3d, InPtr v3d, InPtr dz8w, InPtr w,
        const float* raincv, const float* xland,
        const float* hpbl, InPtr hfx, InPtr qfx,
        OutPtr rthshten, OutPtr rqvshten,
        OutPtr rqcshten, OutPtr rqishten,
        OutPtr rushten, OutPtr rvshten,
        OutPtr pratesh,
        const float* hbot_in, float* hbot,
        const float* htop_in, float* htop,
        int* status, AD_T* workspace,
        float dt, float pgcon, int ncloud, int f_qc, int f_qi,
        float cp, float cliq, float cpv, float g, float xlv, float r_d,
        float r_v, float ep_1, float cice, float xls, float psat,
        int nz, int ncol, int col0)
{{{body}
}}

extern "C" __global__ void shcu_nscv_column_tl(
        const float* v_t3d, const float* d_t3d,
        const float* v_qv3d, const float* d_qv3d,
        const float* v_qc3d, const float* d_qc3d,
        const float* v_qi3d, const float* d_qi3d,
        const float* v_p3d, const float* d_p3d,
        const float* v_p3di, const float* d_p3di,
        const float* v_pi3d, const float* d_pi3d,
        const float* v_rho3d, const float* d_rho3d,
        const float* v_u3d, const float* d_u3d,
        const float* v_v3d, const float* d_v3d,
        const float* v_dz8w, const float* d_dz8w,
        const float* v_w, const float* d_w,
        const float* raincv, const float* xland, const float* hpbl,
        const float* v_hfx, const float* d_hfx,
        const float* v_qfx, const float* d_qfx,
        float* v_rthshten, float* d_rthshten,
        float* v_rqvshten, float* d_rqvshten,
        float* v_rqcshten, float* d_rqcshten,
        float* v_rqishten, float* d_rqishten,
        float* v_rushten, float* d_rushten,
        float* v_rvshten, float* d_rvshten,
        float* v_pratesh, float* d_pratesh,
        const float* hbot_in, float* hbot,
        const float* htop_in, float* htop,
        int* status, ad::Dual<float>* workspace,
        float dt, float pgcon, int ncloud, int f_qc, int f_qi,
        float cp, float cliq, float cpv, float g, float xlv, float r_d,
        float r_v, float ep_1, float cice, float xls, float psat,
        int nz, int ncol, int col0)
{{
    shcu_nscv_column_impl<ad::Dual<float>>(
        ad::DualInPtr<float>{{v_t3d, d_t3d}}, ad::DualInPtr<float>{{v_qv3d, d_qv3d}},
        ad::DualInPtr<float>{{v_qc3d, d_qc3d}}, ad::DualInPtr<float>{{v_qi3d, d_qi3d}},
        ad::DualInPtr<float>{{v_p3d, d_p3d}}, ad::DualInPtr<float>{{v_p3di, d_p3di}},
        ad::DualInPtr<float>{{v_pi3d, d_pi3d}}, ad::DualInPtr<float>{{v_rho3d, d_rho3d}},
        ad::DualInPtr<float>{{v_u3d, d_u3d}}, ad::DualInPtr<float>{{v_v3d, d_v3d}},
        ad::DualInPtr<float>{{v_dz8w, d_dz8w}}, ad::DualInPtr<float>{{v_w, d_w}},
        raincv, xland, hpbl,
        ad::DualInPtr<float>{{v_hfx, d_hfx}}, ad::DualInPtr<float>{{v_qfx, d_qfx}},
        ad::DualOutPtr<float>{{v_rthshten, d_rthshten}}, ad::DualOutPtr<float>{{v_rqvshten, d_rqvshten}},
        ad::DualOutPtr<float>{{v_rqcshten, d_rqcshten}}, ad::DualOutPtr<float>{{v_rqishten, d_rqishten}},
        ad::DualOutPtr<float>{{v_rushten, d_rushten}}, ad::DualOutPtr<float>{{v_rvshten, d_rvshten}},
        ad::DualOutPtr<float>{{v_pratesh, d_pratesh}},
        hbot_in, hbot, htop_in, htop, status, workspace,
        dt, pgcon, ncloud, f_qc, f_qi, cp, cliq, cpv, g, xlv, r_d, r_v, ep_1, cice, xls, psat,
        nz, ncol, col0);
}}

extern "C" __global__ void shcu_nscv_column_ad(
        const float* v_t3d, float* g_t3d,
        const float* v_qv3d, float* g_qv3d,
        const float* v_qc3d, float* g_qc3d,
        const float* v_qi3d, float* g_qi3d,
        const float* v_p3d, float* g_p3d,
        const float* v_p3di, float* g_p3di,
        const float* v_pi3d, float* g_pi3d,
        const float* v_rho3d, float* g_rho3d,
        const float* v_u3d, float* g_u3d,
        const float* v_v3d, float* g_v3d,
        const float* v_dz8w, float* g_dz8w,
        const float* v_w, float* g_w,
        const float* raincv, const float* xland, const float* hpbl,
        const float* v_hfx, float* g_hfx,
        const float* v_qfx, float* g_qfx,
        float* v_rthshten, const float* gy_rthshten,
        float* v_rqvshten, const float* gy_rqvshten,
        float* v_rqcshten, const float* gy_rqcshten,
        float* v_rqishten, const float* gy_rqishten,
        float* v_rushten, const float* gy_rushten,
        float* v_rvshten, const float* gy_rvshten,
        float* v_pratesh, const float* gy_pratesh,
        const float* hbot_in, float* hbot,
        const float* htop_in, float* htop,
        int* status, ad::RevVar<float>* workspace,
        float dt, float pgcon, int ncloud, int f_qc, int f_qi,
        float cp, float cliq, float cpv, float g, float xlv, float r_d,
        float r_v, float ep_1, float cice, float xls, float psat,
        int nz, int ncol, int col0,
        ad::RevNode<float>* _ad_tape_nodes,
        float* _ad_tape_adj,
        size_t _ad_tape_max_threads,
        uint32_t _ad_tape_max_nodes,
        int* _ad_tape_overflow,
        int _ad_use_atomic,
        uint32_t* _ad_thread_n_nodes,
        uint32_t* _ad_peak_nodes)
{{
    const size_t _tid = (size_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (col0 + (int)_tid >= ncol) return;
    ad::RevTape<float> _tape(_ad_tape_nodes, _ad_tape_adj, _tid, _ad_tape_max_threads,
                             _ad_tape_max_nodes, _ad_tape_overflow, _ad_thread_n_nodes, _ad_peak_nodes);
    float* _grad_ptrs[14] = {{
        g_t3d, g_qv3d, g_qc3d, g_qi3d, g_p3d, g_p3di, g_pi3d, g_rho3d,
        g_u3d, g_v3d, g_dz8w, g_w, g_hfx, g_qfx
    }};
    ad::RevSweepGuard<float> _guard{{&_tape, _grad_ptrs, _ad_use_atomic == 1, _ad_use_atomic == 2}};
    shcu_nscv_column_impl<ad::RevVar<float>>(
        ad::RevInPtr<float>{{v_t3d, &_tape, 0u, 0u}}, ad::RevInPtr<float>{{v_qv3d, &_tape, 1u, 0u}},
        ad::RevInPtr<float>{{v_qc3d, &_tape, 2u, 0u}}, ad::RevInPtr<float>{{v_qi3d, &_tape, 3u, 0u}},
        ad::RevInPtr<float>{{v_p3d, &_tape, 4u, 0u}}, ad::RevInPtr<float>{{v_p3di, &_tape, 5u, 0u}},
        ad::RevInPtr<float>{{v_pi3d, &_tape, 6u, 0u}}, ad::RevInPtr<float>{{v_rho3d, &_tape, 7u, 0u}},
        ad::RevInPtr<float>{{v_u3d, &_tape, 8u, 0u}}, ad::RevInPtr<float>{{v_v3d, &_tape, 9u, 0u}},
        ad::RevInPtr<float>{{v_dz8w, &_tape, 10u, 0u}}, ad::RevInPtr<float>{{v_w, &_tape, 11u, 0u}},
        raincv, xland, hpbl,
        ad::RevInPtr<float>{{v_hfx, &_tape, 12u, 0u}}, ad::RevInPtr<float>{{v_qfx, &_tape, 13u, 0u}},
        ad::RevOutPtr<float>{{v_rthshten, gy_rthshten, &_tape}}, ad::RevOutPtr<float>{{v_rqvshten, gy_rqvshten, &_tape}},
        ad::RevOutPtr<float>{{v_rqcshten, gy_rqcshten, &_tape}}, ad::RevOutPtr<float>{{v_rqishten, gy_rqishten, &_tape}},
        ad::RevOutPtr<float>{{v_rushten, gy_rushten, &_tape}}, ad::RevOutPtr<float>{{v_rvshten, gy_rvshten, &_tape}},
        ad::RevOutPtr<float>{{v_pratesh, gy_pratesh, &_tape}},
        hbot_in, hbot, htop_in, htop, status, workspace,
        dt, pgcon, ncloud, f_qc, f_qi, cp, cliq, cpv, g, xlv, r_d, r_v, ep_1, cice, xls, psat,
        nz, ncol, col0);
}}
'''


@lru_cache(maxsize=1)
def _nscv_ad_module() -> cp.RawModule:
    return compile_cuda_module(
        "shcu_nscv_ad",
        _build_shcu_nscv_source(),
        subdir="sas_nscv",
        extra_flags=_NSCV_FLAGS,
        # the engine compiles NSCV unflushed (gpuwm.core.kernels _NO_FTZ_MODULES); no contraction, so the tangent
        # and the reverse evaluate one primal
        no_contraction=True,
        keep_subnormals=True,
    )


def _nscv_tape_buffers(nz: int, tile_cols: int = 1024, max_nodes: int = 16384):
    key = (nz, tile_cols, max_nodes)
    if _NSCV_BUF.get("key") != key:
        _NSCV_BUF.clear()
        _NSCV_BUF["key"] = key
        blocks = (tile_cols + 127) // 128
        ws_tile_elems = blocks * (128 // 32) * nscv_slots() * nz * 32
        _NSCV_BUF["ws_ad"] = cp.empty(ws_tile_elems * 4, dtype=cp.float32)
        _NSCV_BUF["nodes"] = cp.empty((tile_cols, max_nodes, 4), dtype=cp.uint32)
        _NSCV_BUF["adj"] = cp.empty((tile_cols, max_nodes), dtype=cp.float32)
        _NSCV_BUF["overflow"] = cp.zeros(1, dtype=cp.int32)
        _NSCV_BUF["peak"] = cp.zeros(1, dtype=cp.uint32)
    return _NSCV_BUF


def shcu_nscv_fwd_unmod(in_dev: dict[int, cp.ndarray], meta: dict[str, Any]) -> dict[int, cp.ndarray]:
    from gpuwm.core import kernels as gwk

    fn = gwk.get_kernel("shcu_nscv", "shcu_nscv_column")
    # every argument of the captured launch (gpuwm 3.0.8's kernel takes two convective-cloud pointers after
    # the 47 earlier engines passed: a launch of 47 left them unset)
    args = _reconstruct_args_with_null(meta, in_dev)
    fn(tuple(meta["grid"]), tuple(meta["block"]), tuple(args))
    return {oi: in_dev[oi] for oi in _NSCV_ACTIVE_OUTS}


def shcu_nscv_jvp(in_dev: dict[int, cp.ndarray], dx_dev: dict[int, cp.ndarray], meta: dict[str, Any]) -> dict[int, cp.ndarray]:
    ad_mod = _nscv_ad_module()
    sc = _parse_scalars(meta)
    nz = int(sc[44])
    ncol = int(sc[45])
    tile_cols = 1024
    blocks = (tile_cols + 127) // 128
    ws_tile_elems = blocks * (128 // 32) * nscv_slots() * nz * 32
    ws_tl = cp.empty(ws_tile_elems * 2, dtype=cp.float32)
    v_outs = {oi: cp.empty_like(in_dev[oi]) for oi in _NSCV_ACTIVE_OUTS}
    d_outs = {oi: cp.zeros_like(in_dev[oi]) for oi in _NSCV_ACTIVE_OUTS}
    hbot = cp.empty_like(in_dev[24])
    htop = cp.empty_like(in_dev[25])
    status = cp.zeros_like(in_dev[26])
    dx_full = {i: dx_dev.get(i, cp.zeros_like(in_dev[i])) for i in _NSCV_ACTIVE_INS}
    fn = ad_mod.get_function("shcu_nscv_column_tl")
    for col0 in range(0, ncol, tile_cols):
        span = min(tile_cols, ncol - col0)
        args = []
        for i in range(12):
            args.extend([in_dev[i], dx_full[i]])
        args.extend([in_dev[12], in_dev[13], in_dev[14]])
        for i in (15, 16):
            args.extend([in_dev[i], dx_full[i]])
        for oi in _NSCV_ACTIVE_OUTS:
            args.extend([v_outs[oi], d_outs[oi]])
        args.extend([in_dev[24], hbot, in_dev[25], htop, status, ws_tl])
        args.extend([sc[i] for i in range(28, 46)])
        args.append(np.int32(col0))
        fn(((span + 127) // 128,), (128,), tuple(args))
    return d_outs


def _shcu_nscv_ad_core(
    in_dev: dict[int, cp.ndarray],
    dy_dev: dict[int, cp.ndarray] | None,
    meta: dict[str, Any],
    want_primal: bool,
) -> tuple[dict[int, cp.ndarray], dict[int, cp.ndarray]]:
    ad_mod = _nscv_ad_module()
    sc = _parse_scalars(meta)
    nz = int(sc[44])
    ncol = int(sc[45])
    tile_cols, max_nodes = 1024, 16384
    buf = _nscv_tape_buffers(nz, tile_cols, max_nodes)
    grads = {ii: cp.zeros_like(in_dev[ii]) for ii in _NSCV_ACTIVE_INS}
    v_outs = {oi: (cp.empty_like(in_dev[oi]) if want_primal else np.uint64(0)) for oi in _NSCV_ACTIVE_OUTS}
    gy_outs = {oi: (dy_dev[oi] if (dy_dev is not None and oi in dy_dev) else cp.zeros_like(in_dev[oi])) for oi in _NSCV_ACTIVE_OUTS}
    hbot = cp.empty_like(in_dev[24]) if want_primal else np.uint64(0)
    htop = cp.empty_like(in_dev[25]) if want_primal else np.uint64(0)
    status = cp.zeros_like(in_dev[26])
    buf["overflow"].fill(0)
    buf["peak"].fill(0)
    fn = ad_mod.get_function("shcu_nscv_column_ad")
    for col0 in range(0, ncol, tile_cols):
        span = min(tile_cols, ncol - col0)
        args = []
        for i in range(12):
            args.extend([in_dev[i], grads[i]])
        args.extend([in_dev[12], in_dev[13], in_dev[14]])
        for i in (15, 16):
            args.extend([in_dev[i], grads[i]])
        for oi in _NSCV_ACTIVE_OUTS:
            args.extend([v_outs[oi], gy_outs[oi]])
        args.extend([in_dev[24], hbot, in_dev[25], htop, status, buf["ws_ad"]])
        args.extend([sc[i] for i in range(28, 46)])
        args.append(np.int32(col0))
        args.extend([
            buf["nodes"], buf["adj"], np.uint64(tile_cols), np.uint32(max_nodes),
            buf["overflow"], np.int32(0), np.uint64(0), buf["peak"],
        ])
        fn(((span + 127) // 128,), (128,), tuple(args))
    cp.cuda.Stream.null.synchronize()
    ov = int(buf["overflow"][0].item())
    pk = int(buf["peak"][0].item())
    LAST_PEAK_NODES["shcu_nscv_column"] = pk
    if ov != 0:
        raise RuntimeError(f"shcu_nscv_column RevTape overflow! peak={pk} >= max_nodes={max_nodes}")
    _NSCV_BUF.clear()
    cp.get_default_memory_pool().free_all_blocks()
    return (v_outs if want_primal else {}), grads


def shcu_nscv_fwd_ad(in_dev: dict[int, cp.ndarray], meta: dict[str, Any]) -> dict[int, cp.ndarray]:
    return _shcu_nscv_ad_core(in_dev, None, meta, want_primal=True)[0]


def shcu_nscv_bwd(in_dev: dict[int, cp.ndarray], dy_dev: dict[int, cp.ndarray], meta: dict[str, Any]) -> dict[int, cp.ndarray]:
    return _shcu_nscv_ad_core(in_dev, dy_dev, meta, want_primal=False)[1]


# =============================================================================
# 2. Source generation for GFS SAS (all 5 active stages, 0 B primal parity!)
# =============================================================================
def _extract_section(src: str, start_marker: str, end_marker: str) -> str:
    i0 = src.index(start_marker)
    i1 = src.index(end_marker, i0)
    return src[i0:i1]


def _extract_sas_kernel_body(src: str, kname: str) -> str:
    sig = f'extern "C" __global__ void {kname}(SAS_COLUMN_ARGS)'
    i0 = src.index(sig)
    b0 = src.index("{", i0) + 1
    depth = 1
    pos = b0
    while depth > 0:
        if src[pos] == "{":
            depth += 1
        elif src[pos] == "}":
            depth -= 1
        pos += 1
    return src[b0 : pos - 1]


def _build_gfs_sas_source() -> str:
    from gpuwm.core import kernels as gwk

    src = gwk.module_source("gfs_sas")
    consts = _extract_section(src, "#define SL(x)", "// fpvsx (:814):")
    lookups = _extract_section(src, "// ---- table lookups", "// ---- column views")
    enum_and_phys = _extract_section(src, "enum {", "__device__ __forceinline__ Ws ws_for(")
    lookups = lookups.replace(".v;", ".val();").replace(".v)", ".val())")
    enum_and_phys = enum_and_phys.replace(".v;", ".val();").replace(".v)", ".val())").replace(".v +", ".val() +")
    phys_body = consts + "\n" + lookups + "\n" + enum_and_phys

    # Transform all 5 stage bodies
    b_pf = _extract_sas_kernel_body(src, "sas_prepare_fields")
    lvl_body = b_pf[b_pf.index("prsl(k) ="):b_pf.index("#undef LV")]
    lvl_body = lvl_body.replace(
        "prsl(k) = wid(__fmul_rn(LV(pcps, k), .001f));",
        "prsl(k) = wid_fmul_c(rd_f32(p_pcps, (long long)(k - 1) * stride + g), .001f);",
    ).replace(
        "dot(k) = -(wid(5.0e-4f) * grav * wid(LV(rho3d, k))\n                   * wid(__fadd_rn(LV(w3d, k), LV(w3d, k + 1))));",
        "dot(k) = -(wid(5.0e-4f) * grav * rd_f32(p_rho3d, (long long)(k - 1) * stride + g)\n                   * wid_fadd(rd_f32(p_w3d, (long long)(k - 1) * stride + g), rd_f32(p_w3d, (long long)(k) * stride + g)));",
    ).replace(
        "del(k) = prsl(k) * grav / rd * wid(LV(dz8w, k)) / wid(LV(t3d, k));",
        "del(k) = prsl(k) * grav / rd * rd_f32(p_dz8w, (long long)(k - 1) * stride + g) / rd_f32(p_t3d, (long long)(k - 1) * stride + g);",
    ).replace(
        "u1(k) = wid(LV(u3d, k));", "u1(k) = rd_f32(p_u3d, (long long)(k - 1) * stride + g);"
    ).replace(
        "v1(k) = wid(LV(v3d, k));", "v1(k) = rd_f32(p_v3d, (long long)(k - 1) * stride + g);"
    ).replace(
        "const float qv = LV(qv3d, k), qi = LV(qi3d, k), qc = LV(qc3d, k);",
        "const SD qv = rd_f32(p_qv3d, (long long)(k - 1) * stride + g);\n        const SD qi = rd_f32(p_qi3d, (long long)(k - 1) * stride + g);\n        const SD qc = rd_f32(p_qc3d, (long long)(k - 1) * stride + g);",
    ).replace(
        "q1(k) = wid(__fdiv_rn(qv, __fadd_rn(1.0f, qv)));", "q1(k) = wid_q_to_spec(qv);"
    ).replace(
        "t1(k) = wid(LV(t3d, k));", "t1(k) = rd_f32(p_t3d, (long long)(k - 1) * stride + g);"
    ).replace(
        "ql1(k) = wid(__fdiv_rn(qi, __fadd_rn(1.0f, qi)));", "ql1(k) = wid_q_to_spec(qi);"
    ).replace(
        "ql2(k) = wid(__fdiv_rn(qc, __fadd_rn(1.0f, qc)));", "ql2(k) = wid_q_to_spec(qc);"
    )
    k_pf = f"""
    V del = w.slot(S_DEL), prsl = w.slot(S_PRSL), dot = w.slot(S_DOT),
      q1 = w.slot(S_Q1), t1 = w.slot(S_T1), u1 = w.slot(S_U1), v1 = w.slot(S_V1),
      ql1 = w.slot(S_QL1), ql2 = w.slot(S_QL2), prslk = w.slot(S_PRSLK);
    const SD grav = C_G, rd = C_RD, rovcp = c_rocp();
    for (int k = 1; k <= km; ++k) {{
        {lvl_body}
    }}
"""

    b_pc = _extract_sas_kernel_body(src, "sas_prepare_columns")
    k_pc = b_pc[b_pc.index("V phil ="):b_pc.index("#undef LV")].replace(
        "z = z + wid(LV(dz8w, k - 1));",
        "z = z + rd_f32(p_dz8w, (long long)(k - 2) * stride + g);",
    ).replace(
        "wid(__fmul_rn(LV(p8w, 1), .001f))",
        "wid_fmul_c(rd_f32(p_p8w, g), .001f)",
    )

    b_dp = _extract_sas_kernel_body(src, "sas_deep_prepare")
    b_dp = b_dp[b_dp.index("const int kmax ="):b_dp.index("#undef LV")].replace(".v;", ".val();")
    i_loop = b_dp.index("const SD z = phil(k) / grav;")
    k_dp = f"""
    V del = w.slot(S_DEL), prsl = w.slot(S_PRSL), dot = w.slot(S_DOT),
      q1 = w.slot(S_Q1), t1 = w.slot(S_T1), u1 = w.slot(S_U1), v1 = w.slot(S_V1),
      ql1 = w.slot(S_QL1), ql2 = w.slot(S_QL2), prslk = w.slot(S_PRSLK);
    {b_dp[:i_loop]}
    for (int k = 1; k <= km; ++k) {{
        {b_dp[i_loop:]}
    }}
"""

    b_col = _extract_sas_kernel_body(src, "sas_column")
    k_col = b_col[b_col.index("V del ="):b_col.index("#undef LV")].replace(
        "const SD ps = wid(__fmul_rn(LV(p8w, 1), .001f));",
        "const SD ps = wid_fmul_c(rd_f32(p_p8w, g), .001f);",
    ).replace(
        "const float raincv1 = nar(o.rn * SD(1000.0) / SD((double)stepcu));\n"
        "    const float pratec1 = nar(o.rn * SD(1000.0) / wid(__fmul_rn((float)stepcu, dt)));",
        "const SD _raincv_sd = o.rn * SD(1000.0) / SD((double)stepcu);\n"
        "    const SD _pratec_sd = o.rn * SD(1000.0) / wid(__fmul_rn((float)stepcu, dt));",
    ).replace(
        "raincv[g] = __fadd_rn(raincv1, 0.0f);\n    pratec[g] = __fadd_rn(pratec1, 0.0f);",
        "wr_f32(p_raincv, g, _raincv_sd, true);\n    wr_f32(p_pratec, g, _pratec_sd, true);",
    ).replace("hbot[g] = (float)o.kbot;", "if (hbot) hbot[g] = (float)o.kbot;").replace(
        "htop[g] = (float)o.ktop;", "if (htop) htop[g] = (float)o.ktop;"
    ).replace("o.cldwrk.v", "o.cldwrk.val()")

    k_fin = """
    V q1 = w.slot(S_Q1), t1 = w.slot(S_T1), ql1 = w.slot(S_QL1), ql2 = w.slot(S_QL2);
    const SD delt = wid(__fmul_rn(dt, (float)stepcu));
    const SD rdelt = SD(1.0) / delt;
    for (int k = 1; k <= km; ++k) {
        const long long at = (long long)(k - 1) * stride + g;
        wr_f32(p_rthcuten, at, (t1(k) - rd_f32(p_t3d, at)) / rd_f32(p_pi3d, at) * rdelt, false);
        wr_f32(p_rqvcuten, at, (q1(k) / (SD(1.0) - q1(k)) - rd_f32(p_qv3d, at)) * rdelt, false);
        if (has_qc)
            wr_f32(p_rqccuten, at, (ql2(k) / (SD(1.0) - ql2(k)) - rd_f32(p_qc3d, at)) * rdelt, false);
        if (has_qi)
            wr_f32(p_rqicuten, at, (ql1(k) / (SD(1.0) - ql1(k)) - rd_f32(p_qi3d, at)) * rdelt, false);
    }
"""

    k_bodies = {
        "sas_prepare_fields": k_pf,
        "sas_prepare_columns": k_pc,
        "sas_deep_prepare": k_dp,
        "sas_column": k_col,
        "sas_finish": k_fin,
    }

    def _ns_block(mode: str) -> str:
        if mode == "tl":
            ns = "sas_tl"
            # Exact IEEE rounded double primals (__dadd_rn, __dsub_rn, __dmul_rn, __ddiv_rn)
            # matching gfs_sas.cu -> 0 B differing forward!
            sd_def = """
using ad_t = ad::Dual<double>;
struct SD {
    ad_t d;
    __device__ __forceinline__ SD() : d(0.0, 0.0) {}
    __device__ __forceinline__ SD(double x) : d(x, 0.0) {}
    __device__ __forceinline__ SD(ad_t x) : d(x) {}
    __device__ __forceinline__ double val() const { return d.v; }
};
#if SAS_STRICT
__device__ __forceinline__ SD operator+(SD a, SD b) { return SD(ad_t(__dadd_rn(a.d.v, b.d.v), a.d.d + b.d.d)); }
__device__ __forceinline__ SD operator-(SD a, SD b) { return SD(ad_t(__dsub_rn(a.d.v, b.d.v), a.d.d - b.d.d)); }
__device__ __forceinline__ SD operator*(SD a, SD b) { return SD(ad_t(__dmul_rn(a.d.v, b.d.v), a.d.d * b.d.v + a.d.v * b.d.d)); }
__device__ __forceinline__ SD operator/(SD a, SD b) {
    const double q = __ddiv_rn(a.d.v, b.d.v);
    const double inv = 1.0 / b.d.v;
    return SD(ad_t(q, (a.d.d - q * b.d.d) * inv));
}
#else
__device__ __forceinline__ SD operator+(SD a, SD b) { return SD(ad_t(a.d.v + b.d.v, a.d.d + b.d.d)); }
__device__ __forceinline__ SD operator-(SD a, SD b) { return SD(ad_t(a.d.v - b.d.v, a.d.d - b.d.d)); }
__device__ __forceinline__ SD operator*(SD a, SD b) { return SD(ad_t(a.d.v * b.d.v, a.d.d * b.d.v + a.d.v * b.d.d)); }
__device__ __forceinline__ SD operator/(SD a, SD b) {
    const double inv = 1.0 / b.d.v;
    const double q = ::isfinite(inv) ? (a.d.v * inv) : (a.d.v / b.d.v);
    return SD(ad_t(q, (a.d.d - q * b.d.d) * inv));
}
#endif
__device__ __forceinline__ SD operator-(SD a) { return SD(-a.d); }
__device__ __forceinline__ bool operator<(SD a, SD b) { return a.d.v < b.d.v; }
__device__ __forceinline__ bool operator>(SD a, SD b) { return a.d.v > b.d.v; }
__device__ __forceinline__ bool operator<=(SD a, SD b) { return a.d.v <= b.d.v; }
__device__ __forceinline__ bool operator>=(SD a, SD b) { return a.d.v >= b.d.v; }
__device__ __forceinline__ bool operator==(SD a, SD b) { return a.d.v == b.d.v; }
__device__ __forceinline__ SD smax(SD a, SD b) { return (a.d.v > b.d.v || a.d.v != a.d.v) ? a : b; }
__device__ __forceinline__ SD smin(SD a, SD b) { return (a.d.v < b.d.v || a.d.v != a.d.v) ? a : b; }
__device__ __forceinline__ SD sabs(SD a) { return SD(ad::fabs(a.d)); }
__device__ __forceinline__ SD ssqrt(SD a) {
    const double v = __dsqrt_rn(a.d.v);
    return SD(ad_t(v, (v > 0.0) ? (0.5 / v) * a.d.d : 0.0));
}
__device__ __forceinline__ SD sexp(SD a) {
#if SAS_STRICT
    const double v = ::glibc_exp(a.d.v);
#else
    const double v = ::exp(a.d.v);
#endif
    return SD(ad_t(v, v * a.d.d));
}
__device__ __forceinline__ SD spow(SD a, SD b) {
#if SAS_STRICT
    const double v = ::glibc_pow(a.d.v, b.d.v);
#else
    const double v = ::pow(a.d.v, b.d.v);
#endif
    const double da = (a.d.v != 0.0) ? (b.d.v * v / a.d.v) : 0.0;
    const double db = (a.d.v > 0.0 && v != 0.0) ? (v * ::log(a.d.v)) : 0.0;
    return SD(ad_t(v, da * a.d.d + db * b.d.d));
}
__device__ __forceinline__ SD sq(SD a) { return a * a; }
__device__ __forceinline__ SD cube(SD a) { return (a * a) * a; }
__device__ __forceinline__ SD wid(float x) { return SD((double)x); }
__device__ __forceinline__ float nar(SD x) { return __double2float_rn(x.d.v); }
__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }

struct F32In { const float* v; const float* d; };
struct F32Out { float* v; float* d; };
__device__ __forceinline__ SD rd_f32(F32In p, long long i) {
    return SD(ad_t((double)p.v[i], p.d ? (double)p.d[i] : 0.0));
}
__device__ __forceinline__ void wr_f32(F32Out p, long long i, SD x, bool add_zero) {
    float vf = __double2float_rn(x.d.v);
    if (add_zero) vf = __fadd_rn(vf, 0.0f);
    if (p.v) p.v[i] = vf;
    if (p.d) p.d[i] = __double2float_rn(x.d.d);
}
__device__ __forceinline__ SD wid_fmul_c(SD x, float c) {
    float xf = (float)x.d.v;
    return SD(ad_t((double)__fmul_rn(xf, c), x.d.d * (double)c));
}
__device__ __forceinline__ SD wid_fadd(SD a, SD b) {
    float af = (float)a.d.v, bf = (float)b.d.v;
    return SD(ad_t((double)__fadd_rn(af, bf), a.d.d + b.d.d));
}
__device__ __forceinline__ SD wid_q_to_spec(SD q) {
    float qf = (float)q.d.v;
    double vf = (double)__fdiv_rn(qf, __fadd_rn(1.0f, qf));
    double denom = 1.0 + (double)qf;
    return SD(ad_t(vf, q.d.d / (denom * denom)));
}

struct VRef {
    double* vp;
    double* dp;
    __device__ __forceinline__ operator SD() const { return SD(ad_t(*vp, *dp)); }
    __device__ __forceinline__ SD operator=(SD x) const { *vp = x.d.v; *dp = x.d.d; return x; }
    __device__ __forceinline__ SD operator=(const VRef& o) const { SD x = o; *vp = x.d.v; *dp = x.d.d; return x; }
    __device__ __forceinline__ double val() const { return *vp; }
};
__device__ __forceinline__ SD operator+(VRef a, SD b) { return SD(a) + b; }
__device__ __forceinline__ SD operator+(SD a, VRef b) { return a + SD(b); }
__device__ __forceinline__ SD operator+(VRef a, VRef b) { return SD(a) + SD(b); }
__device__ __forceinline__ SD operator-(VRef a, SD b) { return SD(a) - b; }
__device__ __forceinline__ SD operator-(SD a, VRef b) { return a - SD(b); }
__device__ __forceinline__ SD operator-(VRef a, VRef b) { return SD(a) - SD(b); }
__device__ __forceinline__ SD operator*(VRef a, SD b) { return SD(a) * b; }
__device__ __forceinline__ SD operator*(SD a, VRef b) { return a * SD(b); }
__device__ __forceinline__ SD operator*(VRef a, VRef b) { return SD(a) * SD(b); }
__device__ __forceinline__ SD operator/(VRef a, SD b) { return SD(a) / b; }
__device__ __forceinline__ SD operator/(SD a, VRef b) { return a / SD(b); }
__device__ __forceinline__ SD operator/(VRef a, VRef b) { return SD(a) / SD(b); }
__device__ __forceinline__ SD operator-(VRef a) { return -SD(a); }
__device__ __forceinline__ bool operator<(VRef a, SD b) { return SD(a) < b; }
__device__ __forceinline__ bool operator<(SD a, VRef b) { return a < SD(b); }
__device__ __forceinline__ bool operator<(VRef a, VRef b) { return SD(a) < SD(b); }
__device__ __forceinline__ bool operator>(VRef a, SD b) { return SD(a) > b; }
__device__ __forceinline__ bool operator>(SD a, VRef b) { return a > SD(b); }
__device__ __forceinline__ bool operator>(VRef a, VRef b) { return SD(a) > SD(b); }
__device__ __forceinline__ bool operator<=(VRef a, SD b) { return SD(a) <= b; }
__device__ __forceinline__ bool operator<=(SD a, VRef b) { return a <= SD(b); }
__device__ __forceinline__ bool operator<=(VRef a, VRef b) { return SD(a) <= SD(b); }
__device__ __forceinline__ bool operator>=(VRef a, SD b) { return SD(a) >= b; }
__device__ __forceinline__ bool operator>=(SD a, VRef b) { return a >= SD(b); }
__device__ __forceinline__ bool operator>=(VRef a, VRef b) { return SD(a) >= SD(b); }
__device__ __forceinline__ bool operator==(VRef a, SD b) { return SD(a) == b; }
__device__ __forceinline__ bool operator==(SD a, VRef b) { return a == SD(b); }
__device__ __forceinline__ bool operator==(VRef a, VRef b) { return SD(a) == SD(b); }

struct V {
    double* vp;
    double* dp;
    int s;
    __device__ __forceinline__ VRef operator()(int k) const {
        long long off = (long long)(k - 1) * s;
        return VRef{vp + off, dp + off};
    }
};
struct Ws {
    double* vbase;
    double* dbase;
    int kw;
    int stride;
    __device__ __forceinline__ V slot(int s) const {
        long long off = (long long)s * kw * stride;
        return V{vbase + off, dbase + off, stride};
    }
};
"""
        else:
            ns = "sas_ad"
            sd_def = """
using ad_t = ad::RevVar<double>;
static constexpr uint32_t AD_UNINIT = 0xFFFFFFFEu;
struct SD {
    ad_t d;
    __device__ __forceinline__ SD() : d() {}
    __device__ __forceinline__ SD(double x) : d(x) {}
    __device__ __forceinline__ SD(ad_t x) : d(x) {}
    __device__ __forceinline__ double val() const { return d.v; }
};
#if SAS_STRICT
__device__ __forceinline__ SD operator+(SD a, SD b) { return SD(ad::rev_binary(a.d, b.d, __dadd_rn(a.d.v, b.d.v), 1.0, 1.0)); }
__device__ __forceinline__ SD operator-(SD a, SD b) { return SD(ad::rev_binary(a.d, b.d, __dsub_rn(a.d.v, b.d.v), 1.0, -1.0)); }
__device__ __forceinline__ SD operator*(SD a, SD b) { return SD(ad::rev_binary(a.d, b.d, __dmul_rn(a.d.v, b.d.v), b.d.v, a.d.v)); }
__device__ __forceinline__ SD operator/(SD a, SD b) {
    const double q = __ddiv_rn(a.d.v, b.d.v);
    const double inv = 1.0 / b.d.v;
    return SD(ad::rev_binary(a.d, b.d, q, inv, -q * inv));
}
#else
__device__ __forceinline__ SD operator+(SD a, SD b) { return SD(ad::rev_binary(a.d, b.d, a.d.v + b.d.v, 1.0, 1.0)); }
__device__ __forceinline__ SD operator-(SD a, SD b) { return SD(ad::rev_binary(a.d, b.d, a.d.v - b.d.v, 1.0, -1.0)); }
__device__ __forceinline__ SD operator*(SD a, SD b) { return SD(ad::rev_binary(a.d, b.d, a.d.v * b.d.v, b.d.v, a.d.v)); }
__device__ __forceinline__ SD operator/(SD a, SD b) {
    const double inv = 1.0 / b.d.v;
    const double q = ::isfinite(inv) ? (a.d.v * inv) : (a.d.v / b.d.v);
    return SD(ad::rev_binary(a.d, b.d, q, inv, -q * inv));
}
#endif
__device__ __forceinline__ SD operator-(SD a) { return SD(-a.d); }
__device__ __forceinline__ bool operator<(SD a, SD b) { return a.d.v < b.d.v; }
__device__ __forceinline__ bool operator>(SD a, SD b) { return a.d.v > b.d.v; }
__device__ __forceinline__ bool operator<=(SD a, SD b) { return a.d.v <= b.d.v; }
__device__ __forceinline__ bool operator>=(SD a, SD b) { return a.d.v >= b.d.v; }
__device__ __forceinline__ bool operator==(SD a, SD b) { return a.d.v == b.d.v; }
__device__ __forceinline__ SD smax(SD a, SD b) { return (a.d.v > b.d.v || a.d.v != a.d.v) ? a : b; }
__device__ __forceinline__ SD smin(SD a, SD b) { return (a.d.v < b.d.v || a.d.v != a.d.v) ? a : b; }
__device__ __forceinline__ SD sabs(SD a) { return SD(ad::fabs(a.d)); }
__device__ __forceinline__ SD ssqrt(SD a) {
    const double v = __dsqrt_rn(a.d.v);
    return SD(ad::rev_unary(a.d, v, (v > 0.0) ? (0.5 / v) : 0.0));
}
__device__ __forceinline__ SD sexp(SD a) {
#if SAS_STRICT
    const double v = ::glibc_exp(a.d.v);
#else
    const double v = ::exp(a.d.v);
#endif
    return SD(ad::rev_unary(a.d, v, v));
}
__device__ __forceinline__ SD spow(SD a, SD b) {
#if SAS_STRICT
    const double v = ::glibc_pow(a.d.v, b.d.v);
#else
    const double v = ::pow(a.d.v, b.d.v);
#endif
    const double da = (a.d.v != 0.0) ? (b.d.v * v / a.d.v) : 0.0;
    const double db = (a.d.v > 0.0 && v != 0.0) ? (v * ::log(a.d.v)) : 0.0;
    return SD(ad::rev_binary(a.d, b.d, v, da, db));
}
__device__ __forceinline__ SD sq(SD a) { return a * a; }
__device__ __forceinline__ SD cube(SD a) { return (a * a) * a; }
__device__ __forceinline__ SD wid(float x) { return SD((double)x); }
__device__ __forceinline__ float nar(SD x) { return __double2float_rn(x.d.v); }
__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }

struct F32In { const float* v; ad::RevTape<double>* tape; uint32_t arr_id; };
struct F32Out { float* v; const float* gy; ad::RevTape<double>* tape; };
__device__ __forceinline__ SD rd_f32(F32In p, long long i) {
    return SD(p.tape->input(p.arr_id, (uint64_t)i, (double)p.v[i]));
}
__device__ __forceinline__ void wr_f32(F32Out p, long long i, SD x, bool add_zero) {
    float vf = __double2float_rn(x.d.v);
    if (add_zero) vf = __fadd_rn(vf, 0.0f);
    if (p.v) p.v[i] = vf;
    if (p.gy && x.d.idx != ad::AD_NONE) p.tape->seed(x.d.idx, (double)p.gy[i]);
}
__device__ __forceinline__ SD wid_fmul_c(SD x, float c) {
    float xf = (float)x.d.v;
    return SD(ad::rev_unary(x.d, (double)__fmul_rn(xf, c), (double)c));
}
__device__ __forceinline__ SD wid_fadd(SD a, SD b) {
    float af = (float)a.d.v, bf = (float)b.d.v;
    return SD(ad::rev_binary(a.d, b.d, (double)__fadd_rn(af, bf), 1.0, 1.0));
}
__device__ __forceinline__ SD wid_q_to_spec(SD q) {
    float qf = (float)q.d.v;
    double vf = (double)__fdiv_rn(qf, __fadd_rn(1.0f, qf));
    double denom = 1.0 + (double)qf;
    return SD(ad::rev_unary(q.d, vf, 1.0 / (denom * denom)));
}

struct VRef {
    const double* ws_in;
    double* ws_val;
    uint32_t* ws_idx;
    long long g_off;
    long long l_off;
    ad::RevTape<double>* tape;
    __device__ __forceinline__ operator SD() const {
        uint32_t id = ws_idx[l_off];
        if (id == AD_UNINIT) {
            double val = ws_in[g_off];
            id = tape->push_leaf(0u, (uint64_t)g_off);
            ws_val[l_off] = val;
            ws_idx[l_off] = id;
            return SD(ad_t(val, id, tape));
        }
        return SD(ad_t(ws_val[l_off], id, tape));
    }
    __device__ __forceinline__ SD operator=(SD x) const {
        ws_val[l_off] = x.d.v;
        ws_idx[l_off] = x.d.idx;
        return x;
    }
    __device__ __forceinline__ SD operator=(const VRef& o) const {
        SD x = o;
        ws_val[l_off] = x.d.v;
        ws_idx[l_off] = x.d.idx;
        return x;
    }
    __device__ __forceinline__ double val() const {
        uint32_t id = ws_idx[l_off];
        return (id == AD_UNINIT) ? ws_in[g_off] : ws_val[l_off];
    }
};
__device__ __forceinline__ SD operator+(VRef a, SD b) { return SD(a) + b; }
__device__ __forceinline__ SD operator+(SD a, VRef b) { return a + SD(b); }
__device__ __forceinline__ SD operator+(VRef a, VRef b) { return SD(a) + SD(b); }
__device__ __forceinline__ SD operator-(VRef a, SD b) { return SD(a) - b; }
__device__ __forceinline__ SD operator-(SD a, VRef b) { return a - SD(b); }
__device__ __forceinline__ SD operator-(VRef a, VRef b) { return SD(a) - SD(b); }
__device__ __forceinline__ SD operator*(VRef a, SD b) { return SD(a) * b; }
__device__ __forceinline__ SD operator*(SD a, VRef b) { return a * SD(b); }
__device__ __forceinline__ SD operator*(VRef a, VRef b) { return SD(a) * SD(b); }
__device__ __forceinline__ SD operator/(VRef a, SD b) { return SD(a) / b; }
__device__ __forceinline__ SD operator/(SD a, VRef b) { return a / SD(b); }
__device__ __forceinline__ SD operator/(VRef a, VRef b) { return SD(a) / SD(b); }
__device__ __forceinline__ SD operator-(VRef a) { return -SD(a); }
__device__ __forceinline__ bool operator<(VRef a, SD b) { return SD(a) < b; }
__device__ __forceinline__ bool operator<(SD a, VRef b) { return a < SD(b); }
__device__ __forceinline__ bool operator<(VRef a, VRef b) { return SD(a) < SD(b); }
__device__ __forceinline__ bool operator>(VRef a, SD b) { return SD(a) > b; }
__device__ __forceinline__ bool operator>(SD a, VRef b) { return a > SD(b); }
__device__ __forceinline__ bool operator>(VRef a, VRef b) { return SD(a) > SD(b); }
__device__ __forceinline__ bool operator<=(VRef a, SD b) { return SD(a) <= b; }
__device__ __forceinline__ bool operator<=(SD a, VRef b) { return a <= SD(b); }
__device__ __forceinline__ bool operator<=(VRef a, VRef b) { return SD(a) <= SD(b); }
__device__ __forceinline__ bool operator>=(VRef a, SD b) { return SD(a) >= b; }
__device__ __forceinline__ bool operator>=(SD a, VRef b) { return a >= SD(b); }
__device__ __forceinline__ bool operator>=(VRef a, VRef b) { return SD(a) >= SD(b); }
__device__ __forceinline__ bool operator==(VRef a, SD b) { return SD(a) == b; }
__device__ __forceinline__ bool operator==(SD a, VRef b) { return a == SD(b); }
__device__ __forceinline__ bool operator==(VRef a, VRef b) { return SD(a) == SD(b); }

struct Ws {
    const double* ws_in;
    double* ws_val;
    uint32_t* ws_idx;
    int kw;
    int ncol;
    int col;
    int tile_cols;
    int tid;
    ad::RevTape<double>* tape;
    __device__ __forceinline__ struct V slot(int s) const;
};
struct V {
    const Ws* w;
    int s_slot;
    __device__ __forceinline__ VRef operator()(int k) const {
        long long sk = (long long)s_slot * w->kw + (k - 1);
        return VRef{w->ws_in, w->ws_val, w->ws_idx, sk * w->ncol + w->col, sk * w->tile_cols + w->tid, w->tape};
    }
};
__device__ __forceinline__ V Ws::slot(int s) const {
    return V{this, s};
}
"""
        return f"""
namespace {ns} {{
{sd_def}
{phys_body}

__device__ void impl_prepare_fields(
    const Ws& w, int km, long long stride, long long g,
    F32In p_t3d, F32In p_qv3d, F32In p_qc3d, F32In p_qi3d,
    F32In p_u3d, F32In p_v3d, F32In p_w3d, F32In p_pcps,
    F32In p_rho3d, F32In p_dz8w)
{{{k_bodies['sas_prepare_fields']}}}

__device__ void impl_prepare_columns(
    const Ws& w, int km, long long stride, long long g,
    F32In p_dz8w, F32In p_p8w)
{{{k_bodies['sas_prepare_columns']}}}

__device__ void impl_deep_prepare(
    const double* tb, const Ws& w, int km)
{{{k_bodies['sas_deep_prepare']}}}

__device__ void impl_column(
    const double* tb, const Ws& w, int km, long long stride, long long g,
    F32In p_p8w, const float* xland,
    float dt, int stepcu, float pgconf, int shalconv,
    F32Out p_raincv, F32Out p_pratec,
    float* hbot, float* htop,
    int* kbot_out, int* ktop_out, int* kcnv_out, double* cldwrk_out)
{{{k_bodies['sas_column']}}}

__device__ void impl_finish(
    const Ws& w, int km, long long stride, long long g,
    F32In p_t3d, F32In p_qv3d, F32In p_qc3d, F32In p_qi3d, F32In p_pi3d,
    float dt, int stepcu, int has_qc, int has_qi,
    F32Out p_rthcuten, F32Out p_rqvcuten, F32Out p_rqccuten, F32Out p_rqicuten)
{{{k_bodies['sas_finish']}}}
}} // namespace {ns}
"""

    entrypoints = r"""
#define SAS_TL_ARGS \
    const double* tb, \
    const double* ws_vin, const double* ws_din, double* ws_vout, double* ws_dout, \
    int kw, int ncol, int col0, long long stride, int nz, const int* kmcol, \
    const float* v_t3d, const float* d_t3d, const float* v_qv3d, const float* d_qv3d, \
    const float* v_qc3d, const float* d_qc3d, const float* v_qi3d, const float* d_qi3d, \
    const float* v_u3d, const float* d_u3d, const float* v_v3d, const float* d_v3d, \
    const float* v_w3d, const float* d_w3d, const float* v_pcps, const float* d_pcps, \
    const float* v_pi3d, const float* d_pi3d, const float* v_rho3d, const float* d_rho3d, \
    const float* v_dz8w, const float* d_dz8w, const float* v_p8w, const float* d_p8w, \
    const float* xland, const float* dtcol, const int* stepcucol, const float* pgconcol, \
    float dt_all, int stepcu_all, float pgcon_all, int shalconv, int has_qc, int has_qi, \
    float* v_rthcuten, float* d_rthcuten, float* v_rqvcuten, float* d_rqvcuten, \
    float* v_rqccuten, float* d_rqccuten, float* v_rqicuten, float* d_rqicuten, \
    float* v_raincv, float* d_raincv, float* v_pratec, float* d_pratec, \
    float* hbot, float* htop, int* kbot_out, int* ktop_out, int* kcnv_out, double* cldwrk_out, \
    int tile_col0

#define SAS_AD_ARGS \
    const double* tb, \
    const double* ws_vin, double* ws_vout, const double* ws_gy, double* ws_gx, \
    double* ws_slot_val, uint32_t* ws_slot_idx, \
    int kw, int ncol, int col0, long long stride, int nz, const int* kmcol, \
    const float* v_t3d, double* g_t3d, const float* v_qv3d, double* g_qv3d, \
    const float* v_qc3d, double* g_qc3d, const float* v_qi3d, double* g_qi3d, \
    const float* v_u3d, double* g_u3d, const float* v_v3d, double* g_v3d, \
    const float* v_w3d, double* g_w3d, const float* v_pcps, double* g_pcps, \
    const float* v_pi3d, double* g_pi3d, const float* v_rho3d, double* g_rho3d, \
    const float* v_dz8w, double* g_dz8w, const float* v_p8w, double* g_p8w, \
    const float* xland, const float* dtcol, const int* stepcucol, const float* pgconcol, \
    float dt_all, int stepcu_all, float pgcon_all, int shalconv, int has_qc, int has_qi, \
    float* v_rthcuten, const float* gy_rthcuten, float* v_rqvcuten, const float* gy_rqvcuten, \
    float* v_rqccuten, const float* gy_rqccuten, float* v_rqicuten, const float* gy_rqicuten, \
    float* v_raincv, const float* gy_raincv, float* v_pratec, const float* gy_pratec, \
    float* hbot, float* htop, int* kbot_out, int* ktop_out, int* kcnv_out, double* cldwrk_out, \
    int tile_col0, int tile_cols, int ws_writes, \
    ad::RevNode<double>* _ad_tape_nodes, double* _ad_tape_adj, \
    size_t _ad_tape_max_threads, uint32_t _ad_tape_max_nodes, \
    int* _ad_tape_overflow, int _ad_use_atomic, uint32_t* _ad_thread_n_nodes, uint32_t* _ad_peak_nodes

__device__ __forceinline__ void sas_tl_copy_ws_col(
    const double* ws_vin, const double* ws_din, double* ws_vout, double* ws_dout,
    int kw, int ncol, int col)
{
    if (!ws_vout && !ws_dout) return;
    const long long n_slots = (long long)sas_tl::S_COUNT * kw;
    for (long long sk = 0; sk < n_slots; ++sk) {
        long long off = sk * ncol + col;
        if (ws_vout && ws_vin) ws_vout[off] = ws_vin[off];
        if (ws_dout) ws_dout[off] = ws_din ? ws_din[off] : 0.0;
    }
}

__device__ __forceinline__ void sas_ad_init_ws_col(uint32_t* ws_slot_idx, int kw, int tile_cols, int tid) {
    const long long n_slots = (long long)sas_ad::S_COUNT * kw;
    for (long long sk = 0; sk < n_slots; ++sk) {
        ws_slot_idx[sk * tile_cols + tid] = sas_ad::AD_UNINIT;
    }
}

__device__ __forceinline__ void sas_ad_finalize_ws_col(
    const double* ws_vin, double* ws_vout, const double* ws_gy, double* ws_gx,
    const double* ws_slot_val, const uint32_t* ws_slot_idx,
    int kw, int ncol, int col, int tile_cols, int tid, int ws_writes,
    ad::RevTape<double>& tape)
{
    if (!ws_writes) return;
    const long long n_slots = (long long)sas_ad::S_COUNT * kw;
    for (long long sk = 0; sk < n_slots; ++sk) {
        long long l_off = sk * tile_cols + tid;
        long long g_off = sk * ncol + col;
        uint32_t id = ws_slot_idx[l_off];
        if (id != sas_ad::AD_UNINIT) {
            if (ws_vout) ws_vout[g_off] = ws_slot_val[l_off];
            if (ws_gy) tape.seed(id, ws_gy[g_off]);
        } else {
            if (ws_vout && ws_vin) ws_vout[g_off] = ws_vin[g_off];
            if (ws_gy && ws_gx) ws_gx[g_off] += ws_gy[g_off];
        }
    }
}

#define DEFINE_SAS_STAGE_KERNELS(STAGE_NAME, CALL_TL, CALL_AD) \
extern "C" __global__ void STAGE_NAME##_tl(SAS_TL_ARGS) { \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x; \
    const int col = tile_col0 + tid; \
    if (col >= ncol) return; \
    const long long g = (long long)col0 + col; \
    const int km = kmcol ? kmcol[g] : nz; \
    const float dt = dtcol ? dtcol[g] : dt_all; \
    const int stepcu = stepcucol ? stepcucol[g] : stepcu_all; \
    const float pgconf = pgconcol ? pgconcol[g] : pgcon_all; \
    if (ws_vout != ws_vin) sas_tl_copy_ws_col(ws_vin, ws_din, ws_vout, ws_dout, kw, ncol, col); \
    sas_tl::Ws w{ws_vout ? (ws_vout + col) : (const_cast<double*>(ws_vin) + col), \
                 ws_dout ? (ws_dout + col) : (const_cast<double*>(ws_din) + col), kw, ncol}; \
    sas_tl::F32In p_t3d{v_t3d, d_t3d}, p_qv3d{v_qv3d, d_qv3d}, p_qc3d{v_qc3d, d_qc3d}, p_qi3d{v_qi3d, d_qi3d}; \
    sas_tl::F32In p_u3d{v_u3d, d_u3d}, p_v3d{v_v3d, d_v3d}, p_w3d{v_w3d, d_w3d}, p_pcps{v_pcps, d_pcps}; \
    sas_tl::F32In p_pi3d{v_pi3d, d_pi3d}, p_rho3d{v_rho3d, d_rho3d}, p_dz8w{v_dz8w, d_dz8w}, p_p8w{v_p8w, d_p8w}; \
    sas_tl::F32Out p_rthcuten{v_rthcuten, d_rthcuten}, p_rqvcuten{v_rqvcuten, d_rqvcuten}; \
    sas_tl::F32Out p_rqccuten{v_rqccuten, d_rqccuten}, p_rqicuten{v_rqicuten, d_rqicuten}; \
    sas_tl::F32Out p_raincv{v_raincv, d_raincv}, p_pratec{v_pratec, d_pratec}; \
    CALL_TL; \
} \
extern "C" __global__ void STAGE_NAME##_ad(SAS_AD_ARGS) { \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x; \
    const int col = tile_col0 + tid; \
    if (col >= ncol) return; \
    const long long g = (long long)col0 + col; \
    const int km = kmcol ? kmcol[g] : nz; \
    const float dt = dtcol ? dtcol[g] : dt_all; \
    const int stepcu = stepcucol ? stepcucol[g] : stepcu_all; \
    const float pgconf = pgconcol ? pgconcol[g] : pgcon_all; \
    ad::RevTape<double> _tape(_ad_tape_nodes, _ad_tape_adj, (size_t)tid, _ad_tape_max_threads, \
                              _ad_tape_max_nodes, _ad_tape_overflow, _ad_thread_n_nodes, _ad_peak_nodes); \
    double* _grad_ptrs[13] = {ws_gx, g_t3d, g_qv3d, g_qc3d, g_qi3d, g_u3d, g_v3d, g_w3d, g_pcps, g_pi3d, g_rho3d, g_dz8w, g_p8w}; \
    ad::RevSweepGuard<double> _guard{&_tape, _grad_ptrs, _ad_use_atomic == 1, _ad_use_atomic == 2}; \
    sas_ad_init_ws_col(ws_slot_idx, kw, tile_cols, tid); \
    sas_ad::Ws w{ws_vin, ws_slot_val, ws_slot_idx, kw, ncol, col, tile_cols, tid, &_tape}; \
    sas_ad::F32In p_t3d{v_t3d, &_tape, 1u}, p_qv3d{v_qv3d, &_tape, 2u}, p_qc3d{v_qc3d, &_tape, 3u}, p_qi3d{v_qi3d, &_tape, 4u}; \
    sas_ad::F32In p_u3d{v_u3d, &_tape, 5u}, p_v3d{v_v3d, &_tape, 6u}, p_w3d{v_w3d, &_tape, 7u}, p_pcps{v_pcps, &_tape, 8u}; \
    sas_ad::F32In p_pi3d{v_pi3d, &_tape, 9u}, p_rho3d{v_rho3d, &_tape, 10u}, p_dz8w{v_dz8w, &_tape, 11u}, p_p8w{v_p8w, &_tape, 12u}; \
    sas_ad::F32Out p_rthcuten{v_rthcuten, gy_rthcuten, &_tape}, p_rqvcuten{v_rqvcuten, gy_rqvcuten, &_tape}; \
    sas_ad::F32Out p_rqccuten{v_rqccuten, gy_rqccuten, &_tape}, p_rqicuten{v_rqicuten, gy_rqicuten, &_tape}; \
    sas_ad::F32Out p_raincv{v_raincv, gy_raincv, &_tape}, p_pratec{v_pratec, gy_pratec, &_tape}; \
    CALL_AD; \
    sas_ad_finalize_ws_col(ws_vin, ws_vout, ws_gy, ws_gx, ws_slot_val, ws_slot_idx, kw, ncol, col, tile_cols, tid, ws_writes, _tape); \
}

DEFINE_SAS_STAGE_KERNELS(
    sas_prepare_fields,
    sas_tl::impl_prepare_fields(w, km, stride, g, p_t3d, p_qv3d, p_qc3d, p_qi3d, p_u3d, p_v3d, p_w3d, p_pcps, p_rho3d, p_dz8w),
    sas_ad::impl_prepare_fields(w, km, stride, g, p_t3d, p_qv3d, p_qc3d, p_qi3d, p_u3d, p_v3d, p_w3d, p_pcps, p_rho3d, p_dz8w))

DEFINE_SAS_STAGE_KERNELS(
    sas_prepare_columns,
    sas_tl::impl_prepare_columns(w, km, stride, g, p_dz8w, p_p8w),
    sas_ad::impl_prepare_columns(w, km, stride, g, p_dz8w, p_p8w))

DEFINE_SAS_STAGE_KERNELS(
    sas_deep_prepare,
    sas_tl::impl_deep_prepare(tb, w, km),
    sas_ad::impl_deep_prepare(tb, w, km))

DEFINE_SAS_STAGE_KERNELS(
    sas_column,
    sas_tl::impl_column(tb, w, km, stride, g, p_p8w, xland, dt, stepcu, pgconf, shalconv, p_raincv, p_pratec, hbot, htop, kbot_out, ktop_out, kcnv_out, cldwrk_out),
    sas_ad::impl_column(tb, w, km, stride, g, p_p8w, xland, dt, stepcu, pgconf, shalconv, p_raincv, p_pratec, hbot, htop, kbot_out, ktop_out, kcnv_out, cldwrk_out))

DEFINE_SAS_STAGE_KERNELS(
    sas_finish,
    sas_tl::impl_finish(w, km, stride, g, p_t3d, p_qv3d, p_qc3d, p_qi3d, p_pi3d, dt, stepcu, has_qc, has_qi, p_rthcuten, p_rqvcuten, p_rqccuten, p_rqicuten),
    sas_ad::impl_finish(w, km, stride, g, p_t3d, p_qv3d, p_qc3d, p_qi3d, p_pi3d, dt, stepcu, has_qc, has_qi, p_rthcuten, p_rqvcuten, p_rqccuten, p_rqicuten))
"""
    strict = int(_sas_is_strict())
    glibc64 = (gpuwm_kernels_dir() / "glibc_flt64.cuh").read_text(encoding="utf-8") if strict else ""
    return (
        "// Derived from gpuwm/core/kernels/gfs_sas.cu; carries its upstream notice.\n"
        f"#define SAS_STRICT {strict}\n"
        # gpuwm 3.0.8's gfs_sas.cu spells kind_phys sas_real (binary32 only under its opt-in
        # gfs_sas_precision = "single", SAS_FAST_F32); the derivative is of the default binary64 column
        "#define SAS_FAST_F32 0\n"
        "typedef double sas_real;\n"
        '#include "ad_dual_rev.cuh"\n'
        + glibc64
        + "\n"
        + _ns_block("tl")
        + "\n"
        + _ns_block("ad")
        + "\n"
        + entrypoints
        + "\n"
    )


@lru_cache(maxsize=1)
def _sas_ad_module() -> cp.RawModule:
    return compile_cuda_module(
        "gfs_sas_ad",
        _build_gfs_sas_source(),
        subdir="sas_nscv",
        extra_flags=_sas_compile_flags(),
        prefer_nvcc=True,
    )


def _sas_modules():
    from gpuwm.core import kernels as gwk

    return gwk.load_module("gfs_sas"), _sas_ad_module()


def _sas_tape_buffers(kw: int = 46, tile_cols: int = 512, max_nodes: int = 32768):
    key = (kw, tile_cols, max_nodes)
    if _SAS_BUF.get("key") != key:
        _SAS_BUF.clear()
        _SAS_BUF["key"] = key
        _SAS_BUF["nodes"] = cp.empty((tile_cols, max_nodes, 6), dtype=cp.uint32)
        _SAS_BUF["adj"] = cp.empty((tile_cols, max_nodes), dtype=cp.float64)
        _SAS_BUF["ws_val"] = cp.empty((sas_slots() * kw, tile_cols), dtype=cp.float64)
        _SAS_BUF["ws_idx"] = cp.empty((sas_slots() * kw, tile_cols), dtype=cp.uint32)
        _SAS_BUF["overflow"] = cp.zeros(1, dtype=cp.int32)
        _SAS_BUF["peak"] = cp.zeros(1, dtype=cp.uint32)
    return _SAS_BUF


def _make_sas_stage_fns(stage_name: str):
    spec = _SAS_STAGE_SPECS[stage_name]
    ws_writes = spec["ws_writes"]
    active_ins = spec["active_in_indices"]
    active_outs = spec["active_out_indices"]

    def fwd_unmod(in_dev: dict[int, cp.ndarray], meta: dict[str, Any]) -> dict[int, cp.ndarray]:
        u_mod, _ = _sas_modules()
        u_mod.get_function(stage_name)(tuple(meta["grid"]), tuple(meta["block"]), _reconstruct_args_with_null(meta, in_dev))
        return {oi: in_dev[oi] for oi in active_outs}

    def jvp(in_dev: dict[int, cp.ndarray], dx_dev: dict[int, cp.ndarray], meta: dict[str, Any]) -> dict[int, cp.ndarray]:
        _, ad_mod = _sas_modules()
        sc = _parse_scalars(meta)
        ncol = int(sc[3])
        ws_vout = in_dev[1].copy() if ws_writes else in_dev[1]
        ws_din = dx_dev.get(1, cp.zeros_like(in_dev[1]))
        ws_dout = ws_din.copy() if ws_writes else ws_din
        v_outs = {oi: cp.empty_like(in_dev[oi]) for oi in _SAS_F32_OUTS}
        d_outs = {oi: cp.zeros_like(in_dev[oi]) for oi in _SAS_F32_OUTS}
        args = [in_dev[0], in_dev[1], ws_din, ws_vout, ws_dout, sc[2], sc[3], sc[4], sc[5], sc[6], np.uint64(0)]
        for ii in _SAS_F32_INS:
            args.extend([in_dev[ii], dx_dev.get(ii, cp.zeros_like(in_dev[ii]))])
        args.extend([in_dev[20], np.uint64(0), np.uint64(0), np.uint64(0), sc[24], sc[25], sc[26], sc[27], sc[28], sc[29]])
        for oi in _SAS_F32_OUTS:
            args.extend([v_outs[oi], d_outs[oi]])
        args.extend([cp.empty_like(in_dev[36]), cp.empty_like(in_dev[37]), np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0), np.int32(0)])
        ad_mod.get_function(f"{stage_name}_tl")(((ncol + 127) // 128,), (128,), tuple(args))
        res_d = {1: ws_dout, **d_outs}
        return {oi: res_d[oi] for oi in active_outs}

    def _ad_core(
        in_dev: dict[int, cp.ndarray],
        dy_dev: dict[int, cp.ndarray] | None,
        meta: dict[str, Any],
        want_primal: bool,
    ) -> tuple[dict[int, cp.ndarray], dict[int, cp.ndarray]]:
        _, ad_mod = _sas_modules()
        sc = _parse_scalars(meta)
        kw = int(sc[2])
        ncol = int(sc[3])
        tile_cols, max_nodes = 512, 32768
        buf = _sas_tape_buffers(kw, tile_cols, max_nodes)
        ws_gx = cp.zeros_like(in_dev[1], dtype=cp.float64)
        ws_vout = in_dev[1].copy() if (want_primal and ws_writes) else np.uint64(0)
        ws_gy = dy_dev[1] if (dy_dev is not None and 1 in dy_dev) else np.uint64(0)
        g_f64 = {ii: cp.zeros(in_dev[ii].shape, dtype=cp.float64) for ii in _SAS_F32_INS}
        v_outs = {oi: (in_dev[oi].copy() if (want_primal and oi in active_outs) else np.uint64(0)) for oi in _SAS_F32_OUTS}
        gy_outs = {oi: (dy_dev[oi] if (dy_dev is not None and oi in dy_dev) else np.uint64(0)) for oi in _SAS_F32_OUTS}
        hbot = cp.empty_like(in_dev[36]) if want_primal else np.uint64(0)
        htop = cp.empty_like(in_dev[37]) if want_primal else np.uint64(0)
        buf["overflow"].fill(0)
        buf["peak"].fill(0)
        fn = ad_mod.get_function(f"{stage_name}_ad")
        for tcol0 in range(0, ncol, tile_cols):
            span = min(tile_cols, ncol - tcol0)
            args = [
                in_dev[0], in_dev[1], ws_vout, ws_gy, ws_gx,
                buf["ws_val"], buf["ws_idx"],
                sc[2], sc[3], sc[4], sc[5], sc[6], np.uint64(0),
            ]
            for ii in _SAS_F32_INS:
                args.extend([in_dev[ii], g_f64[ii]])
            args.extend([in_dev[20], np.uint64(0), np.uint64(0), np.uint64(0), sc[24], sc[25], sc[26], sc[27], sc[28], sc[29]])
            for oi in _SAS_F32_OUTS:
                args.extend([v_outs[oi], gy_outs[oi]])
            args.extend([
                hbot, htop, np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0),
                np.int32(tcol0), np.int32(tile_cols), np.int32(1 if ws_writes else 0),
                buf["nodes"], buf["adj"], np.uint64(tile_cols), np.uint32(max_nodes),
                buf["overflow"], np.int32(0), np.uint64(0), buf["peak"],
            ])
            fn(((span + 127) // 128,), (128,), tuple(args))
        cp.cuda.Stream.null.synchronize()
        ov = int(buf["overflow"][0].item())
        pk = int(buf["peak"][0].item())
        LAST_PEAK_NODES[stage_name] = pk
        if ov != 0:
            raise RuntimeError(f"{stage_name} RevTape overflow! peak={pk} >= max_nodes={max_nodes}")
        res_v = {1: ws_vout, **v_outs}
        grads = {ii: (ws_gx if ii == 1 else g_f64[ii].astype(cp.float32)) for ii in active_ins}
        _SAS_BUF.clear()
        cp.get_default_memory_pool().free_all_blocks()
        return ({oi: res_v[oi] for oi in active_outs} if want_primal else {}), grads

    def fwd_ad(in_dev: dict[int, cp.ndarray], meta: dict[str, Any]) -> dict[int, cp.ndarray]:
        return _ad_core(in_dev, None, meta, want_primal=True)[0]

    def bwd(in_dev: dict[int, cp.ndarray], dy_dev: dict[int, cp.ndarray], meta: dict[str, Any]) -> dict[int, cp.ndarray]:
        return _ad_core(in_dev, dy_dev, meta, want_primal=False)[1]

    return fwd_unmod, fwd_ad, jvp, bwd


def _build_sas_stages():
    out = {}
    for st_name in _SAS_STAGE_SPECS:
        fu, fa, jv, bw = _make_sas_stage_fns(st_name)
        out[st_name] = {"fwd_unmod": fu, "fwd_ad": fa, "jvp": jv, "bwd": bw}
    return out


_SAS_STAGES = _build_sas_stages()


def gfs_sas_chain_fwd_unmod(in_dev: dict[int, cp.ndarray], meta: dict[str, Any]) -> dict[int, cp.ndarray]:
    u_mod, _ = _sas_modules()
    sc = _parse_scalars(meta)
    ncol = int(sc[3])
    nz = int(sc[6])
    g2d = ((ncol + 127) // 128, nz)
    g1d = ((ncol + 127) // 128,)
    state = {k: v.copy() for k, v in in_dev.items()}
    for st_name, is_2d in _SAS_CHAIN_STAGES:
        u_mod.get_function(st_name)(g2d if is_2d else g1d, (128,), _reconstruct_args_with_null(meta, state))
    return {oi: state[oi] for oi in _SAS_CHAIN_ACTIVE_OUTS}


def gfs_sas_chain_fwd_ad(in_dev: dict[int, cp.ndarray], meta: dict[str, Any]) -> dict[int, cp.ndarray]:
    state = {k: v.copy() for k, v in in_dev.items()}
    for st_name, _ in _SAS_CHAIN_STAGES:
        outs = _SAS_STAGES[st_name]["fwd_ad"](state, meta)
        for k, v in outs.items():
            state[k] = v
    return {oi: state[oi] for oi in _SAS_CHAIN_ACTIVE_OUTS}


def gfs_sas_chain_jvp(in_dev: dict[int, cp.ndarray], dx_dev: dict[int, cp.ndarray], meta: dict[str, Any]) -> dict[int, cp.ndarray]:
    _, ad_mod = _sas_modules()
    sc = _parse_scalars(meta)
    ncol = int(sc[3])
    g1d = ((ncol + 127) // 128,)
    ws_v = in_dev[1].copy()
    ws_d = cp.zeros_like(ws_v)
    v_outs = {oi: cp.empty_like(in_dev[oi]) for oi in _SAS_F32_OUTS}
    d_outs = {oi: cp.zeros_like(in_dev[oi]) for oi in _SAS_F32_OUTS}
    hbot = cp.empty_like(in_dev[36])
    htop = cp.empty_like(in_dev[37])
    for st_name, _ in _SAS_CHAIN_STAGES:
        ws_writes = _SAS_STAGE_SPECS[st_name]["ws_writes"]
        ws_v_next = ws_v.copy() if ws_writes else ws_v
        ws_d_next = ws_d.copy() if ws_writes else ws_d
        args = [in_dev[0], ws_v, ws_d, ws_v_next, ws_d_next, sc[2], sc[3], sc[4], sc[5], sc[6], np.uint64(0)]
        for ii in _SAS_F32_INS:
            args.extend([in_dev[ii], dx_dev.get(ii, cp.zeros_like(in_dev[ii]))])
        args.extend([in_dev[20], np.uint64(0), np.uint64(0), np.uint64(0), sc[24], sc[25], sc[26], sc[27], sc[28], sc[29]])
        for oi in _SAS_F32_OUTS:
            args.extend([v_outs[oi], d_outs[oi]])
        args.extend([hbot, htop, np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0), np.int32(0)])
        ad_mod.get_function(f"{st_name}_tl")(g1d, (128,), tuple(args))
        ws_v, ws_d = ws_v_next, ws_d_next
    return {oi: d_outs[oi] for oi in _SAS_CHAIN_ACTIVE_OUTS}


def gfs_sas_chain_bwd(
    in_dev: dict[int, cp.ndarray],
    dy_dev: dict[int, cp.ndarray],
    meta: dict[str, Any],
) -> dict[int, cp.ndarray]:
    u_mod, _ = _sas_modules()
    sc = _parse_scalars(meta)
    ncol = int(sc[3])
    nz = int(sc[6])
    g2d = ((ncol + 127) // 128, nz)
    g1d = ((ncol + 127) // 128,)

    state = {k: v.copy() for k, v in in_dev.items()}
    ws_snaps: list[cp.ndarray] = []
    for st_name, is_2d in _SAS_CHAIN_STAGES:
        ws_snaps.append(state[1].copy())
        if st_name != "sas_finish":
            u_mod.get_function(st_name)(g2d if is_2d else g1d, (128,), _reconstruct_args_with_null(meta, state))

    total_grads = {ii: cp.zeros(in_dev[ii].shape, dtype=cp.float64) for ii in _SAS_CHAIN_ACTIVE_INS}
    g_ws: cp.ndarray | None = None
    peak_max = 0

    for idx in range(len(_SAS_CHAIN_STAGES) - 1, -1, -1):
        st_name, _ = _SAS_CHAIN_STAGES[idx]
        st_in = dict(in_dev)
        st_in[1] = ws_snaps[idx]
        st_dy: dict[int, cp.ndarray] = {}
        if st_name == "sas_finish":
            for oi in (30, 31, 32, 33):
                if oi in dy_dev:
                    st_dy[oi] = dy_dev[oi]
        elif st_name == "sas_column":
            if g_ws is not None:
                st_dy[1] = g_ws
            for oi in (34, 35):
                if oi in dy_dev:
                    st_dy[oi] = dy_dev[oi]
        else:
            if g_ws is not None:
                st_dy[1] = g_ws
        st_grads = _SAS_STAGES[st_name]["bwd"](st_in, st_dy, meta)
        peak_max = max(peak_max, LAST_PEAK_NODES.get(st_name, 0))
        g_ws = st_grads.get(1, None)
        for ii, g in st_grads.items():
            if ii != 1 and ii in total_grads:
                total_grads[ii] += g.astype(cp.float64)

    LAST_PEAK_NODES["gfs_sas_chain"] = peak_max
    return {ii: total_grads[ii].astype(cp.float32) for ii in _SAS_CHAIN_ACTIVE_INS}


# =============================================================================
# 3. High-Level Named-Dict Wrappers for GFS SAS & NSCV (0 B Engine Parity)
# =============================================================================
def _args_to_meta(grid, block, args):
    in_dev = {}
    specs = []
    for i, a in enumerate(args):
        if isinstance(a, cp.ndarray):
            in_dev[i] = a.copy()
            specs.append({"idx": i, "kind": "ndarray", "dtype": str(a.dtype), "shape": list(a.shape)})
        elif a is None or (isinstance(a, (np.uint64, np.uintp)) and int(a) == 0):
            specs.append({"idx": i, "kind": "NoneType"})
        elif isinstance(a, (np.generic, int, float, bool)):
            specs.append({"idx": i, "kind": "scalar", "dtype": type(a).__name__, "value": a.item() if hasattr(a, "item") else a})
        else:
            specs.append({"idx": i, "kind": "other"})
    return in_dev, {"grid": list(grid), "block": list(block), "arg_specs": specs}


_SAS_NAME_TO_IDX = {
    "t": 8, "qv": 9, "qc": 10, "qi": 11, "u": 12, "v": 13,
    "w": 14, "p": 15, "pi": 16, "rho": 17, "dz": 18, "p8w": 19,
}
_SAS_OUT_TO_IDX = {
    "rthcuten": 30, "rqvcuten": 31, "rqccuten": 32, "rqicuten": 33, "raincv": 34,
}


#: the most columns one tile of the SAS derivative's capture holds (gpuwm 3.0.7's engine tile)
AD_SAS_TILE_COLUMNS = 16384
#: on a card of less than SMALL_CARD_BYTES the tile is SMALL_CARD_SAS_TILE_COLUMNS: at T127 on a 16 GB card
#: (one band) the reverse of a 16,384-column tile asked for 300,941,312 bytes with 14.9 of 15.2 GB allocated
SMALL_CARD_BYTES = 20 * 2 ** 30
SMALL_CARD_SAS_TILE_COLUMNS = 4096


def _ad_sas_tile_columns() -> int:
    """Columns per tile of the SAS derivative's capture: columns are independent, so the width changes memory,
    never a word."""
    _free, total = cp.cuda.runtime.memGetInfo()
    limit = int(cp.get_default_memory_pool().get_limit())
    card = min(int(total), limit) if limit > 0 else int(total)
    return SMALL_CARD_SAS_TILE_COLUMNS if card < SMALL_CARD_BYTES else AD_SAS_TILE_COLUMNS


def _capture_sas_tiles(inputs: dict[str, cp.ndarray], scalars: dict[str, Any]):
    from gpuwm.core import kernels as gwk
    from gpuwm.core import sas as sas_mod

    nz, nlat, nlon = inputs["t"].shape
    ncol = nlat * nlon
    # The derivative's capture tiles at most AD_SAS_TILE_COLUMNS columns: each tile keeps its inputs and the SAS
    # workspace for its reverse, and the derivative's workspace per column is 2 to 3 times the engine's. gpuwm 3.0.8
    # raised the engine's cap from 16,384 to 65,536 columns (columns are independent: the width changes memory,
    # never a word), and at T127 the suite's reverse then needed more than 29 GB at SAS.
    tile_sz = min(int(sas_mod.SAS_TILE_COLUMNS), _ad_sas_tile_columns())
    xland_flat = cp.ascontiguousarray(inputs["xland"], dtype=cp.float32).reshape(ncol)

    # radiation_convective_cloud = "samf": the engine's GfsSas also writes the updraft's convective cloud
    # water and cover for the radiation (output only; no other output moves a word)
    cloud = bool(scalars.get("convective_cloud", False))
    outs = {
        "rthcuten": cp.empty((nz, ncol), dtype=cp.float32),
        "rqvcuten": cp.empty((nz, ncol), dtype=cp.float32),
        "rqccuten": cp.empty((nz, ncol), dtype=cp.float32),
        "rqicuten": cp.empty((nz, ncol), dtype=cp.float32),
        "raincv": cp.empty((ncol,), dtype=cp.float32),
        "hbot": cp.empty((ncol,), dtype=cp.float32),
        "htop": cp.empty((ncol,), dtype=cp.float32),
    }
    if cloud:
        outs["cnvw"] = cp.empty((nz, ncol), dtype=cp.float32)
        outs["cnvc"] = cp.empty((nz, ncol), dtype=cp.float32)
    tiles = []
    orig_lm = gwk.load_module
    for c0 in range(0, ncol, tile_sz):
        c1 = min(ncol, c0 + tile_sz)
        cap_t: dict[str, Any] = {}

        class _Proxy:
            def __init__(self, m):
                self._m = m

            def get_function(self, nm):
                fn = self._m.get_function(nm)
                if nm == "sas_prepare_fields":
                    def _wrap(g, b, a, **kw):
                        if not cap_t:
                            in_d, meta = _args_to_meta(g, b, a)
                            for oi in _SAS_CHAIN_ACTIVE_OUTS:
                                in_d[oi] = cp.zeros_like(in_d[oi])
                            cap_t["data"] = (in_d, meta)
                        return fn(g, b, a, **kw)
                    return _wrap
                return fn

            def __getattr__(self, x):
                return getattr(self._m, x)

        gwk.load_module = lambda nm, *a, **kw: _Proxy(orig_lm(nm, *a, **kw))
        try:
            def _lev(k, rows=nz):
                return cp.ascontiguousarray(inputs[k].reshape(rows, ncol)[:, c0:c1], dtype=cp.float32)

            out_t, _ = sas_mod.run_columns(
                t3d=_lev("t"), qv=_lev("qv"), qc=_lev("qc"), qi=_lev("qi"),
                u=_lev("u"), v=_lev("v"), w=_lev("w", nz + 1), pcps=_lev("p"),
                pi=_lev("pi"), rho=_lev("rho"), dz8w=_lev("dz"), p8w=_lev("p8w", nz + 1),
                xland=cp.ascontiguousarray(xland_flat[c0:c1], dtype=cp.float32),
                dt=float(scalars["dt"]), stepcu=1, pgcon=float(scalars["pgcon"]),
                has_qc=True, has_qi=True, shalconv=int(scalars["shalconv"]),
                workspace=None, **({"convective_cloud": True} if cloud else {}),
            )
        finally:
            gwk.load_module = orig_lm
        for k in ("rthcuten", "rqvcuten", "rqccuten", "rqicuten", *(("cnvw", "cnvc") if cloud else ())):
            outs[k][:, c0:c1] = out_t[k]
        for k in ("raincv", "hbot", "htop"):
            outs[k][c0:c1] = out_t[k]
        tiles.append((cap_t["data"][0], cap_t["data"][1], c0, c1))

    res = {
        k: (outs[k].reshape(nz, nlat, nlon) if outs[k].ndim == 2 else outs[k].reshape(nlat, nlon))
        for k in outs
    }
    return res, tiles


def sas_chain_fwd(inputs: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    res, _ = _capture_sas_tiles(inputs, scalars)
    return res


def sas_chain_tlm(
    inputs: dict[str, cp.ndarray],
    d_inputs: dict[str, cp.ndarray],
    scalars: dict[str, Any],
    *,
    return_primal: bool = False,
):
    _, tiles = _capture_sas_tiles(inputs, scalars)
    nz, nlat, nlon = inputs["t"].shape
    ncol = nlat * nlon
    d_outs = {
        k: cp.zeros((nz, ncol) if k != "raincv" else (ncol,), dtype=cp.float32)
        for k in _SAS_OUT_TO_IDX
    }
    v_outs = (
        {k: cp.zeros((nz, ncol) if k != "raincv" else (ncol,), dtype=cp.float32) for k in _SAS_OUT_TO_IDX}
        if return_primal else None
    )
    for in_d, meta, c0, c1 in tiles:
        dx_t = {}
        for name, ii in _SAS_NAME_TO_IDX.items():
            if name in d_inputs and d_inputs[name] is not None:
                rows = nz + 1 if name in ("w", "p8w") else nz
                dx_t[ii] = cp.ascontiguousarray(d_inputs[name].reshape(rows, ncol)[:, c0:c1], dtype=cp.float32)
        dt_res = gfs_sas_chain_jvp(in_d, dx_t, meta)
        for name, oi in _SAS_OUT_TO_IDX.items():
            if name == "raincv":
                d_outs[name][c0:c1] = dt_res[oi]
            else:
                d_outs[name][:, c0:c1] = dt_res[oi]
        if return_primal:
            pr_res = gfs_sas_chain_fwd_ad(in_d, meta)
            for name, oi in _SAS_OUT_TO_IDX.items():
                if name == "raincv":
                    v_outs[name][c0:c1] = pr_res[oi]
                else:
                    v_outs[name][:, c0:c1] = pr_res[oi]

    d_shaped = {
        k: (v.reshape(nz, nlat, nlon) if v.ndim == 2 else v.reshape(nlat, nlon))
        for k, v in d_outs.items()
    }
    if return_primal:
        v_shaped = {
            k: (v.reshape(nz, nlat, nlon) if v.ndim == 2 else v.reshape(nlat, nlon))
            for k, v in v_outs.items()
        }
        return v_shaped, d_shaped
    return d_shaped


def sas_chain_adj(
    inputs: dict[str, cp.ndarray],
    out_bar: dict[str, cp.ndarray],
    scalars: dict[str, Any],
) -> dict[str, cp.ndarray]:
    _, tiles = _capture_sas_tiles(inputs, scalars)
    nz, nlat, nlon = inputs["t"].shape
    ncol = nlat * nlon
    g_in = {name: cp.zeros(inputs[name].shape, dtype=cp.float32) for name in _SAS_NAME_TO_IDX}
    for in_d, meta, c0, c1 in tiles:
        dy_t: dict[int, cp.ndarray] = {}
        for name, oi in _SAS_OUT_TO_IDX.items():
            if name in out_bar and out_bar[name] is not None:
                if name == "raincv":
                    dy_t[oi] = cp.ascontiguousarray(out_bar[name].reshape(ncol)[c0:c1], dtype=cp.float32)
                else:
                    dy_t[oi] = cp.ascontiguousarray(out_bar[name].reshape(nz, ncol)[:, c0:c1], dtype=cp.float32)
            else:
                dy_t[oi] = cp.zeros((c1 - c0,) if name == "raincv" else (nz, c1 - c0), dtype=cp.float32)
        dy_t[35] = cp.zeros((c1 - c0,), dtype=cp.float32)
        gt = gfs_sas_chain_bwd(in_d, dy_t, meta)
        for name, ii in _SAS_NAME_TO_IDX.items():
            if ii in gt:
                rows = nz + 1 if name in ("w", "p8w") else nz
                g_in[name].reshape(rows, ncol)[:, c0:c1] = gt[ii]
    return g_in


_NSCV_NAME_TO_IDX = {
    "t": 0, "qv": 1, "qc": 2, "qi": 3, "p": 4, "p8w": 5, "pi": 6, "rho": 7,
    "u": 8, "v": 9, "dz8w": 10, "w": 11, "hfx": 15, "qfx": 16,
}
_NSCV_OUT_TO_IDX = {
    "rthshten": 17, "rqvshten": 18, "rqcshten": 19, "rqishten": 20, "rushten": 21, "rvshten": 22,
}


def _capture_nscv(inputs: dict[str, cp.ndarray], scalars: dict[str, Any]):
    from gpuwm.core import kernels as gwk
    from gpuwm.core import shcu_nscv as nscv_mod

    tiles = []
    orig_gk = gwk.get_kernel

    def _wrap_gk(mn, kn, *a, **kw):
        fn = orig_gk(mn, kn, *a, **kw)
        if kn == "shcu_nscv_column":
            def _call(g, b, args, **k2):
                if not tiles:
                    tiles.append(_args_to_meta(g, b, args))
                return fn(g, b, args, **k2)
            return _call
        return fn

    gwk.get_kernel = _wrap_gk
    hbot_in = inputs["hbot"].copy()
    htop_in = inputs["htop"].copy()
    try:
        out_sh = nscv_mod.launch_shcu_nscv(
            t=inputs["t"], qv=inputs["qv"], qc=inputs["qc"], qi=inputs["qi"],
            p=inputs["p"], p8w=inputs["p8w"], pi=inputs["pi"], rho=inputs["rho"],
            u=inputs["u"], v=inputs["v"], dz8w=inputs["dz8w"], w=inputs["w"],
            raincv=inputs["raincv"], xland=inputs["xland"], hpbl=inputs["hpbl"],
            hfx=inputs["hfx"], qfx=inputs["qfx"], hbot=hbot_in, htop=htop_in,
            dt=float(scalars["dt"]), mp_physics=int(scalars.get("mp_physics", 8)),
            pgcon=float(scalars.get("pgcon", 0.55)), f_qc=True, f_qi=True,
            **({"convective_cloud": True} if scalars.get("convective_cloud") else {}),
        )
    finally:
        gwk.get_kernel = orig_gk
    out_sh = dict(out_sh)
    out_sh["hbot"] = hbot_in
    out_sh["htop"] = htop_in
    return out_sh, tiles[0]


def nscv_fwd(inputs: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    out_sh, _ = _capture_nscv(inputs, scalars)
    return out_sh


def nscv_tlm(inputs: dict[str, cp.ndarray], d_inputs: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    _, (in_d, meta) = _capture_nscv(inputs, scalars)
    dx_d = {
        ii: cp.ascontiguousarray(d_inputs[name], dtype=cp.float32)
        for name, ii in _NSCV_NAME_TO_IDX.items()
        if name in d_inputs and d_inputs[name] is not None
    }
    dout = shcu_nscv_jvp(in_d, dx_d, meta)
    return {name: dout[oi] for name, oi in _NSCV_OUT_TO_IDX.items()}


def nscv_adj(inputs: dict[str, cp.ndarray], out_bar: dict[str, cp.ndarray], scalars: dict[str, Any]) -> dict[str, cp.ndarray]:
    _, (in_d, meta) = _capture_nscv(inputs, scalars)
    _, nlat, nlon = inputs["t"].shape
    dy_d = {
        oi: cp.ascontiguousarray(out_bar[name], dtype=cp.float32)
        for name, oi in _NSCV_OUT_TO_IDX.items()
        if name in out_bar and out_bar[name] is not None
    }
    dy_d[23] = cp.zeros((nlat, nlon), dtype=cp.float32)
    gt = shcu_nscv_bwd(in_d, dy_d, meta)
    return {name: gt[ii] for name, ii in _NSCV_NAME_TO_IDX.items() if ii in gt}
