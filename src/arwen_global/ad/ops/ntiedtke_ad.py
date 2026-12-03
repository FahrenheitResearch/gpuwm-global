# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Tangent-linear and adjoint of the 20 New Tiedtke cumulus kernels.

The derivative source is generated from the package's own ``core/kernels/ntiedtke.cu`` (see
``arwen_global.ad.generated``).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np

# ---------------------------------------------------------------------------
# Paths to unmodified sources and shared AD header
# ---------------------------------------------------------------------------
import arwen_global as _ag_pkg
_ARWEN_KERNELS_DIR = Path(_ag_pkg.__file__).resolve().parent / "core" / "kernels"
_NTIEDTKE_CU_PATH = _ARWEN_KERNELS_DIR / "ntiedtke.cu"
_GLIBC_CUH_PATH = _ARWEN_KERNELS_DIR / "glibc_flt32.cuh"
_AD_REV_CUH_PATH = Path(__file__).resolve().parent.parent / "ad_rev_gpu.cuh"

# All 20 New Tiedtke kernels in the live T42 L40 full-physics census (plus midlevel)
NTIEDTKE_CENSUS_KERNELS: tuple[str, ...] = (
    "ntiedtke_prep",
    "ntiedtke_convert",
    "ntiedtke_cuinin",
    "ntiedtke_cutypen",
    "ntiedtke_mfub",
    "ntiedtke_cuascn",
    "ntiedtke_cloud_depth",
    "ntiedtke_cudlfsn",
    "ntiedtke_cuddrafn",
    "ntiedtke_closure",
    "ntiedtke_updraft_scale",
    "ntiedtke_cuflxn",
    "ntiedtke_adjust",
    "ntiedtke_cudtdqn",
    "ntiedtke_momentum_profile",
    "ntiedtke_momentum_rescale",
    "ntiedtke_cududvn",
    "ntiedtke_ke_dissipation",
    "ntiedtke_post_conversion",
    "ntiedtke_post_run",
)

NTIEDTKE_ALL_KERNELS: tuple[str, ...] = NTIEDTKE_CENSUS_KERNELS + ("ntiedtke_midlevel",)

# Trailing geometry/order args present on every ntiedtke kernel
_GEOM_TAIL_NAMES = frozenset(
    {"expect_tpb", "expect_nblocks", "geom_report", "order_report", "ticket"}
)


@dataclass(frozen=True)
class KernelParam:
    idx: int
    name: str
    kind: str  # 'ro_f', 'rw_f', 'ro_i', 'rw_i', 'scalar_f', 'scalar_i'
    is_geom_tail: bool


@dataclass(frozen=True)
class KernelSpec:
    name: str
    params: tuple[KernelParam, ...]
    stage_macro: str
    body: str
    # Indices into params
    float_arrays: tuple[KernelParam, ...]
    rw_float_arrays: tuple[KernelParam, ...]
    int_arrays: tuple[KernelParam, ...]
    rw_int_arrays: tuple[KernelParam, ...]
    core_scalars: tuple[KernelParam, ...]
    ncol_param_idx: int


# ---------------------------------------------------------------------------
# Source parsing & C++ templating
# ---------------------------------------------------------------------------
def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _find_matching_delim(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    in_line_comment = False
    in_block_comment = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if c == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if c == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if c == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if c == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched '{open_ch}' at offset {open_idx}")


def _find_matching_brace(src: str, open_idx: int) -> int:
    return _find_matching_delim(src, open_idx, "{", "}")


def _find_matching_paren(src: str, open_idx: int) -> int:
    return _find_matching_delim(src, open_idx, "(", ")")


def _parse_params(param_str: str) -> tuple[KernelParam, ...]:
    clean = _strip_comments(param_str)
    parts = [p.strip() for p in clean.split(",") if p.strip()]
    out: list[KernelParam] = []
    for idx, p in enumerate(parts):
        p_norm = re.sub(r"\s+", " ", p)
        is_const = bool(re.search(r"\bconst\b", p_norm))
        is_ptr = "*" in p_norm
        is_float = bool(re.search(r"\bfloat\b", p_norm))
        is_int = bool(re.search(r"\bint\b", p_norm))
        m_name = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", p_norm)
        if not m_name:
            raise ValueError(f"Cannot parse parameter name from: {p!r}")
        name = m_name.group(1)
        if is_ptr:
            if is_float:
                kind = "ro_f" if is_const else "rw_f"
            elif is_int:
                kind = "ro_i" if is_const else "rw_i"
            else:
                raise ValueError(f"Unexpected pointer param: {p!r}")
        else:
            if is_float:
                kind = "scalar_f"
            elif is_int:
                kind = "scalar_i"
            else:
                raise ValueError(f"Unexpected scalar param: {p!r}")
        out.append(
            KernelParam(
                idx=idx,
                name=name,
                kind=kind,
                is_geom_tail=(name in _GEOM_TAIL_NAMES),
            )
        )
    return tuple(out)


def _replace_code_tokens(code: str, fn) -> str:
    """Apply `fn` only to code segments outside comments and string literals."""
    pattern = re.compile(r'(/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*")', re.S)
    parts = pattern.split(code)
    for idx in range(0, len(parts), 2):
        parts[idx] = fn(parts[idx])
    return "".join(parts)


def _transform_body_to_real(body: str) -> str:
    def _sub(seg: str) -> str:
        # 1. Explicit float->int cast on slimsk[i] = (int)fabsf(__fadd_rn(xland[i], -2.0f));
        seg = re.sub(
            r"\(\s*int\s*\)\s*fabsf\s*\(\s*__fadd_rn\s*\(\s*xland\s*\[\s*i\s*\]\s*,\s*-2\.0f\s*\)\s*\)",
            "(int)ad::val_of(fabsf(__fadd_rn(xland[i], -2.0f)))",
            seg,
        )
        # 2. Explicit int->float cast (float)stepcu -> (Scalar)stepcu
        seg = re.sub(r"\(\s*float\s*\)", "(Scalar)", seg)
        # 3. NtConst declaration & nt_init call
        seg = re.sub(r"\bconst\s+NtConst\s+c\s*=\s*nt_init\s*\(", "const NtConstT<Scalar> c = nt_init<Scalar>(", seg)
        seg = re.sub(r"\bNtConst\b", "NtConstT<Scalar>", seg)
        # 4. Replace remaining `float` keyword with `Real`
        seg = re.sub(r"\bfloat\b", "Real", seg)
        return seg

    return _replace_code_tokens(body, _sub)


def _parse_ntiedtke_source() -> tuple[str, dict[str, KernelSpec]]:
    src = _NTIEDTKE_CU_PATH.read_text(encoding="utf-8")

    # Locate all extern "C" __global__ void ntiedtke_* definitions (comment-safe paren matching)
    kernel_hdr_pat = re.compile(
        r'extern\s+"C"\s+__global__\s+void\s+(ntiedtke_\w+)\s*\(',
        re.S,
    )
    matches = list(kernel_hdr_pat.finditer(src))
    if not matches:
        raise RuntimeError("No ntiedtke kernels found in ntiedtke.cu")

    specs: dict[str, KernelSpec] = {}
    kernel_spans: list[tuple[int, int]] = []
    for m in matches:
        kname = m.group(1)
        open_paren = m.end() - 1
        close_paren = _find_matching_paren(src, open_paren)
        params = _parse_params(src[open_paren + 1 : close_paren])
        open_brace = src.find("{", close_paren)
        if open_brace < 0:
            raise ValueError(f"Missing '{{' for kernel {kname}")
        close_brace = _find_matching_brace(src, open_brace)
        kernel_spans.append((m.start(), close_brace + 1))

        raw_body = src[open_brace + 1 : close_brace]
        m_stage = re.search(r"nt_geometry_ok\s*\([^,]+,[^,]+,\s*(NT_STAGE_\w+)", raw_body)
        stage_macro = m_stage.group(1) if m_stage else "0"

        # Strip thread index calculation and geometry/ticket prelude from body
        body = raw_body
        body = re.sub(
            r"const\s+int\s+i\s*=\s*blockIdx\.x\s*\*\s*blockDim\.x\s*\+\s*threadIdx\.x\s*;\s*"
            r"if\s*\(\s*i\s*>=\s*ncol\s*\)\s*return\s*;\s*"
            r"if\s*\(\s*!\s*nt_geometry_ok\s*\([^)]*\)\s*\)\s*return\s*;\s*"
            r"nt_stage_ticket\s*\([^)]*\)\s*;",
            "",
            body,
            count=1,
            flags=re.S,
        )

        ncol_idx = -1
        for p in params:
            if p.name == "ncol":
                ncol_idx = p.idx
                break
        if ncol_idx < 0:
            raise ValueError(f"Kernel {kname} missing ncol parameter")

        specs[kname] = KernelSpec(
            name=kname,
            params=params,
            stage_macro=stage_macro,
            body=body,
            float_arrays=tuple(p for p in params if p.kind in ("ro_f", "rw_f")),
            rw_float_arrays=tuple(p for p in params if p.kind == "rw_f"),
            int_arrays=tuple(p for p in params if p.kind in ("ro_i", "rw_i") and not p.is_geom_tail),
            rw_int_arrays=tuple(p for p in params if p.kind == "rw_i" and not p.is_geom_tail),
            core_scalars=tuple(p for p in params if p.kind in ("scalar_f", "scalar_i") and not p.is_geom_tail),
            ncol_param_idx=ncol_idx,
        )

    # Extract everything OUTSIDE the __global__ kernels (defines, structs, __device__ helpers)
    non_kernel_chunks: list[str] = []
    pos = 0
    for s, e in kernel_spans:
        non_kernel_chunks.append(src[pos:s])
        pos = e
    non_kernel_chunks.append(src[pos:])
    helpers_raw = "".join(non_kernel_chunks)

    # Transform helpers_raw:
    # 1. Remove nt_geometry_ok and nt_stage_ticket (re-emitted cleanly before math macros)
    def _remove_fn(text: str, fname: str) -> str:
        m = re.search(rf"__device__\s+__forceinline__\s+\w+\s+{fname}\s*\([^)]*\)\s*\{{", text, re.S)
        if not m:
            return text
        end = _find_matching_brace(text, m.end() - 1)
        return text[: m.start()] + text[end + 1 :]

    helpers_raw = _remove_fn(helpers_raw, "nt_geometry_ok")
    helpers_raw = _remove_fn(helpers_raw, "nt_stage_ticket")

    # 2. Template struct NtConst -> template <typename Scalar> struct NtConstT
    m_st = re.search(r"struct\s+NtConst\s*\{", helpers_raw)
    assert m_st is not None
    st_end = _find_matching_brace(helpers_raw, m_st.end() - 1)
    st_block = helpers_raw[m_st.start() : st_end + 1]
    st_templated = "template <typename Scalar>\n" + re.sub(
        r"\bstruct\s+NtConst\b", "struct NtConstT", st_block
    )
    st_templated = re.sub(r"\bfloat\b", "Scalar", st_templated)
    helpers_raw = helpers_raw[: m_st.start()] + st_templated + helpers_raw[st_end + 1 :]

    # 3. Template each remaining __device__ __forceinline__ helper function (comment-safe paren matching)
    dev_pat = re.compile(
        r"(__device__\s+__forceinline__\s+)([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
        re.S,
    )
    out_parts: list[str] = []
    cur = 0
    for m in dev_pat.finditer(helpers_raw):
        if m.start() < cur:
            continue
        out_parts.append(helpers_raw[cur : m.start()])
        qual, ret_t, fname = m.group(1), m.group(2), m.group(3)
        open_p = m.end() - 1
        close_p = _find_matching_paren(helpers_raw, open_p)
        pstr = helpers_raw[open_p + 1 : close_p]
        open_b = helpers_raw.find("{", close_p)
        close_b = _find_matching_brace(helpers_raw, open_b)
        body_raw = helpers_raw[open_b + 1 : close_b]

        if fname == "nt_init":
            sig = (
                "template <typename Scalar>\n"
                f"{qual}NtConstT<Scalar> nt_init("
                + re.sub(r"\bfloat\b", "Scalar", pstr)
                + ") {"
            )
            body_t = _replace_code_tokens(
                body_raw,
                lambda s: re.sub(r"\bfloat\b", "Scalar", re.sub(r"\bNtConst\b", "NtConstT<Scalar>", s)),
            )
            out_parts.append(sig + body_t + "}")
        else:
            uses_const = "NtConst" in pstr
            if uses_const:
                tpl_hdr = "template <typename Real, typename Scalar>\n"
            else:
                tpl_hdr = "template <typename Real>\n"
            ret_new = "Real" if ret_t == "float" else ret_t
            # In nt_ascent_step, `float entr_factor` is a constant scalar parameter
            pstr_new = pstr
            if fname == "nt_ascent_step":
                pstr_new = re.sub(r"\bfloat\s+entr_factor\b", "Scalar entr_factor", pstr_new)
            pstr_new = re.sub(r"\bconst\s+NtConst\b", "const NtConstT<Scalar>", pstr_new)
            pstr_new = re.sub(r"\bfloat\b", "Real", pstr_new)
            body_t = _transform_body_to_real(body_raw)
            out_parts.append(f"{tpl_hdr}{qual}{ret_new} {fname}({pstr_new}) {{" + body_t + "}")
        cur = close_b + 1
    out_parts.append(helpers_raw[cur:])
    helpers_templated = "".join(out_parts)

    return helpers_templated, specs


# ---------------------------------------------------------------------------
# Exact AD math adapter header (preserves 0-ULP FP32 primal + exact FP32/FP64 AD)
# ---------------------------------------------------------------------------
_NT_AD_PREAMBLE = r"""
namespace nt_ad {

// ============================================================================
// Mixed-Precision Exact AD Types: FP32 bit-exact primal + FP64 tangent/adjoint
// Guarantees 0 differing forward bits vs unmodified ntiedtke.cu AND eliminates
// FP32 derivative rounding/cancellation drift across 40-level cumulus loops.
// ============================================================================
struct DualMix {
    float val;
    double d;

    __device__ __forceinline__ DualMix() : val(0.0f), d(0.0) {}
    __device__ __forceinline__ DualMix(float v) : val(v), d(0.0) {}
    __device__ __forceinline__ DualMix(float v, double dv) : val(v), d(dv) {}
    template <typename U>
    __device__ __forceinline__ DualMix(U v) : val((float)v), d(0.0) {}

    explicit operator float() const = delete;
    explicit operator double() const = delete;

    __device__ __forceinline__ DualMix operator-() const { return DualMix(-val, -d); }
    __device__ __forceinline__ DualMix operator+() const { return *this; }
};

struct RevVarMix {
    float val;
    int idx;
    ad::RevTape<double>* tape;

    __device__ __forceinline__ RevVarMix() : val(0.0f), idx(-1), tape(nullptr) {}
    __device__ __forceinline__ RevVarMix(float v) : val(v), idx(-1), tape(nullptr) {}
    __device__ __forceinline__ RevVarMix(float v, int i, ad::RevTape<double>* t) : val(v), idx(i), tape(t) {}
    template <typename U>
    __device__ __forceinline__ RevVarMix(U v) : val((float)v), idx(-1), tape(nullptr) {}

    __device__ __forceinline__ static RevVarMix input(ad::RevTape<double>& t, float v) {
        return RevVarMix(v, t.push_leaf(), &t);
    }

    explicit operator float() const = delete;
    explicit operator double() const = delete;

    __device__ __forceinline__ RevVarMix operator+() const { return *this; }
    __device__ __forceinline__ RevVarMix operator-() const {
        if (idx < 0 || !tape) return RevVarMix(-val, -1, nullptr);
        return RevVarMix(-val, tape->push_unary(idx, -1.0), tape);
    }
};

// Comparisons & standard arithmetic operators for DualMix / RevVarMix
__device__ __forceinline__ DualMix operator+(const DualMix& a, const DualMix& b) { return DualMix(__fadd_rn(a.val, b.val), a.d + b.d); }
__device__ __forceinline__ DualMix operator-(const DualMix& a, const DualMix& b) { return DualMix(__fadd_rn(a.val, -b.val), a.d - b.d); }
__device__ __forceinline__ DualMix operator*(const DualMix& a, const DualMix& b) { return DualMix(__fmul_rn(a.val, b.val), a.d * (double)b.val + (double)a.val * b.d); }
__device__ __forceinline__ DualMix operator/(const DualMix& a, const DualMix& b) {
    float v = __fdiv_rn(a.val, b.val);
    double inv_b = 1.0 / (double)b.val;
    return DualMix(v, a.d * inv_b + b.d * (-(double)v * inv_b));
}

__device__ __forceinline__ RevVarMix operator+(const RevVarMix& a, const RevVarMix& b) {
    ad::RevTape<double>* t = a.tape ? a.tape : b.tape;
    float v = __fadd_rn(a.val, b.val);
    if (!t || (a.idx < 0 && b.idx < 0)) return RevVarMix(v, -1, nullptr);
    return RevVarMix(v, t->push_binary(a.idx, b.idx, 1.0, 1.0), t);
}
__device__ __forceinline__ RevVarMix operator-(const RevVarMix& a, const RevVarMix& b) {
    ad::RevTape<double>* t = a.tape ? a.tape : b.tape;
    float v = __fadd_rn(a.val, -b.val);
    if (!t || (a.idx < 0 && b.idx < 0)) return RevVarMix(v, -1, nullptr);
    return RevVarMix(v, t->push_binary(a.idx, b.idx, 1.0, -1.0), t);
}
__device__ __forceinline__ RevVarMix operator*(const RevVarMix& a, const RevVarMix& b) {
    ad::RevTape<double>* t = a.tape ? a.tape : b.tape;
    float v = __fmul_rn(a.val, b.val);
    if (!t || (a.idx < 0 && b.idx < 0)) return RevVarMix(v, -1, nullptr);
    return RevVarMix(v, t->push_binary(a.idx, b.idx, (double)b.val, (double)a.val), t);
}
__device__ __forceinline__ RevVarMix operator/(const RevVarMix& a, const RevVarMix& b) {
    ad::RevTape<double>* t = a.tape ? a.tape : b.tape;
    float v = __fdiv_rn(a.val, b.val);
    if (!t || (a.idx < 0 && b.idx < 0)) return RevVarMix(v, -1, nullptr);
    double inv_b = 1.0 / (double)b.val;
    return RevVarMix(v, t->push_binary(a.idx, b.idx, inv_b, -(double)v * inv_b), t);
}

#define NT_MIX_CMP_OPS(CLS) \
__device__ __forceinline__ bool operator<(const CLS& a, const CLS& b) { return a.val < b.val; } \
__device__ __forceinline__ bool operator<=(const CLS& a, const CLS& b) { return a.val <= b.val; } \
__device__ __forceinline__ bool operator>(const CLS& a, const CLS& b) { return a.val > b.val; } \
__device__ __forceinline__ bool operator>=(const CLS& a, const CLS& b) { return a.val >= b.val; } \
__device__ __forceinline__ bool operator==(const CLS& a, const CLS& b) { return a.val == b.val; } \
__device__ __forceinline__ bool operator!=(const CLS& a, const CLS& b) { return a.val != b.val; }

#define NT_MIX_SCALAR_CMP(CLS, S) \
__device__ __forceinline__ bool operator<(const CLS& a, S b) { return a.val < (float)b; } \
__device__ __forceinline__ bool operator<(S a, const CLS& b) { return (float)a < b.val; } \
__device__ __forceinline__ bool operator<=(const CLS& a, S b) { return a.val <= (float)b; } \
__device__ __forceinline__ bool operator<=(S a, const CLS& b) { return (float)a <= b.val; } \
__device__ __forceinline__ bool operator>(const CLS& a, S b) { return a.val > (float)b; } \
__device__ __forceinline__ bool operator>(S a, const CLS& b) { return (float)a > b.val; } \
__device__ __forceinline__ bool operator>=(const CLS& a, S b) { return a.val >= (float)b; } \
__device__ __forceinline__ bool operator>=(S a, const CLS& b) { return (float)a >= b.val; } \
__device__ __forceinline__ bool operator==(const CLS& a, S b) { return a.val == (float)b; } \
__device__ __forceinline__ bool operator==(S a, const CLS& b) { return (float)a == b.val; } \
__device__ __forceinline__ bool operator!=(const CLS& a, S b) { return a.val != (float)b; } \
__device__ __forceinline__ bool operator!=(S a, const CLS& b) { return (float)a != b.val; }

NT_MIX_CMP_OPS(DualMix)
NT_MIX_CMP_OPS(RevVarMix)
NT_MIX_SCALAR_CMP(DualMix, float)
NT_MIX_SCALAR_CMP(DualMix, double)
NT_MIX_SCALAR_CMP(DualMix, int)
NT_MIX_SCALAR_CMP(RevVarMix, float)
NT_MIX_SCALAR_CMP(RevVarMix, double)
NT_MIX_SCALAR_CMP(RevVarMix, int)

template <typename T>
struct ScalarOf { using type = T; };
template <typename T>
struct ScalarOf<ad::Dual<T>> { using type = T; };
template <typename T>
struct ScalarOf<ad::RevVar<T>> { using type = T; };
template <>
struct ScalarOf<DualMix> { using type = float; };
template <>
struct ScalarOf<RevVarMix> { using type = float; };

template <typename T>
struct ScalarOps;

template <>
struct ScalarOps<float> {
    __device__ __forceinline__ static float add(float a, float b) { return __fadd_rn(a, b); }
    __device__ __forceinline__ static float mul(float a, float b) { return __fmul_rn(a, b); }
    __device__ __forceinline__ static float div(float a, float b) { return __fdiv_rn(a, b); }
    __device__ __forceinline__ static float sqrt_(float a) { return __fsqrt_rn(a); }
    __device__ __forceinline__ static float exp_(float a) { return gfk_exp(a); }
    __device__ __forceinline__ static float log_(float a) { return gfk_log(a); }
    __device__ __forceinline__ static float pow_(float a, float b) { return gfk_pow(a, b); }
    __device__ __forceinline__ static float abs_(float a) { return fabsf(a); }
};

template <>
struct ScalarOps<double> {
    // The forward pins every add, multiply and divide (__fadd_rn/__fmul_rn/__fdiv_rn: never fused), so the
    // float64 instantiation pins them too.  Plain `a * b` and `a + b` let NVRTC fuse a multiply into the
    // next add, differently on sm_89 and sm_120; where the forward cancels exactly (New Tiedtke's downdraft
    // below its last level: pmfd(k-1) + pmfdde(k) = 0, then times 1/cmfcmin = 1e10) a fused rounding
    // survives as a value and the float64 dot test missed by 2e-8 on an RTX 4090.
    __device__ __forceinline__ static double add(double a, double b) { return __dadd_rn(a, b); }
    __device__ __forceinline__ static double mul(double a, double b) { return __dmul_rn(a, b); }
    __device__ __forceinline__ static double div(double a, double b) { return __ddiv_rn(a, b); }
    __device__ __forceinline__ static double sqrt_(double a) { return sqrt(a); }
    __device__ __forceinline__ static double exp_(double a) { return exp(a); }
    __device__ __forceinline__ static double log_(double a) { return log(a); }
    __device__ __forceinline__ static double pow_(double a, double b) { return pow(a, b); }
    __device__ __forceinline__ static double abs_(double a) { return fabs(a); }
};

// Plain scalar overloads
__device__ __forceinline__ float  nt_add(float a, float b)   { return __fadd_rn(a, b); }
__device__ __forceinline__ double nt_add(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ double nt_add(double a, float b)  { return __dadd_rn(a, (double)b); }
__device__ __forceinline__ double nt_add(float a, double b)  { return __dadd_rn((double)a, b); }

__device__ __forceinline__ float  nt_mul(float a, float b)   { return __fmul_rn(a, b); }
__device__ __forceinline__ double nt_mul(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ double nt_mul(double a, float b)  { return __dmul_rn(a, (double)b); }
__device__ __forceinline__ double nt_mul(float a, double b)  { return __dmul_rn((double)a, b); }

__device__ __forceinline__ float  nt_div(float a, float b)   { return __fdiv_rn(a, b); }
__device__ __forceinline__ double nt_div(double a, double b) { return __ddiv_rn(a, b); }
__device__ __forceinline__ double nt_div(double a, float b)  { return __ddiv_rn(a, (double)b); }
__device__ __forceinline__ double nt_div(float a, double b)  { return __ddiv_rn((double)a, b); }

__device__ __forceinline__ float  nt_sqrt(float a)  { return __fsqrt_rn(a); }
__device__ __forceinline__ double nt_sqrt(double a) { return sqrt(a); }
__device__ __forceinline__ float  nt_exp(float a)   { return gfk_exp(a); }
__device__ __forceinline__ double nt_exp(double a)  { return exp(a); }
__device__ __forceinline__ float  nt_log(float a)   { return gfk_log(a); }
__device__ __forceinline__ double nt_log(double a)  { return log(a); }
__device__ __forceinline__ float  nt_pow(float a, float b)   { return gfk_pow(a, b); }
__device__ __forceinline__ double nt_pow(double a, double b) { return pow(a, b); }
__device__ __forceinline__ double nt_pow(double a, float b)  { return pow(a, (double)b); }
__device__ __forceinline__ double nt_pow(float a, double b)  { return pow((double)a, b); }
__device__ __forceinline__ float  nt_fabs(float a)  { return fabsf(a); }
__device__ __forceinline__ double nt_fabs(double a) { return fabs(a); }
__device__ __forceinline__ float  nt_fmax(float a, float b)   { return fmaxf(a, b); }
__device__ __forceinline__ double nt_fmax(double a, double b) { return fmax(a, b); }
__device__ __forceinline__ double nt_fmax(double a, float b)  { return fmax(a, (double)b); }
__device__ __forceinline__ double nt_fmax(float a, double b)  { return fmax((double)a, b); }
__device__ __forceinline__ float  nt_fmin(float a, float b)   { return fminf(a, b); }
__device__ __forceinline__ double nt_fmin(double a, double b) { return fmin(a, b); }
__device__ __forceinline__ double nt_fmin(double a, float b)  { return fmin(a, (double)b); }
__device__ __forceinline__ double nt_fmin(float a, double b)  { return fmin((double)a, b); }

// --- Dual<T> overloads ---
template <typename T>
__device__ __forceinline__ ad::Dual<T> nt_add(const ad::Dual<T>& a, const ad::Dual<T>& b) {
    return ad::Dual<T>(ScalarOps<T>::add(a.val, b.val), a.d + b.d);
}
template <typename T, typename S>
__device__ __forceinline__ ad::Dual<T> nt_add(const ad::Dual<T>& a, S b) {
    return ad::Dual<T>(ScalarOps<T>::add(a.val, (T)b), a.d);
}
template <typename T, typename S>
__device__ __forceinline__ ad::Dual<T> nt_add(S a, const ad::Dual<T>& b) {
    return ad::Dual<T>(ScalarOps<T>::add((T)a, b.val), b.d);
}

template <typename T>
__device__ __forceinline__ ad::Dual<T> nt_mul(const ad::Dual<T>& a, const ad::Dual<T>& b) {
    return ad::Dual<T>(ScalarOps<T>::mul(a.val, b.val), a.d * b.val + a.val * b.d);
}
template <typename T, typename S>
__device__ __forceinline__ ad::Dual<T> nt_mul(const ad::Dual<T>& a, S b) {
    T sb = (T)b;
    return ad::Dual<T>(ScalarOps<T>::mul(a.val, sb), a.d * sb);
}
template <typename T, typename S>
__device__ __forceinline__ ad::Dual<T> nt_mul(S a, const ad::Dual<T>& b) {
    T sa = (T)a;
    return ad::Dual<T>(ScalarOps<T>::mul(sa, b.val), sa * b.d);
}

template <typename T>
__device__ __forceinline__ ad::Dual<T> nt_div(const ad::Dual<T>& a, const ad::Dual<T>& b) {
    T v = ScalarOps<T>::div(a.val, b.val);
    T inv_b = (T)1 / b.val;
    return ad::Dual<T>(v, a.d * inv_b + b.d * (-v * inv_b));
}
template <typename T, typename S>
__device__ __forceinline__ ad::Dual<T> nt_div(const ad::Dual<T>& a, S b) {
    T sb = (T)b;
    return ad::Dual<T>(ScalarOps<T>::div(a.val, sb), a.d * ((T)1 / sb));
}
template <typename T, typename S>
__device__ __forceinline__ ad::Dual<T> nt_div(S a, const ad::Dual<T>& b) {
    T sa = (T)a;
    T v = ScalarOps<T>::div(sa, b.val);
    return ad::Dual<T>(v, b.d * (-v / b.val));
}

template <typename T>
__device__ __forceinline__ ad::Dual<T> nt_sqrt(const ad::Dual<T>& x) {
    T v = ScalarOps<T>::sqrt_(x.val);
    T dv = (x.val > (T)0) ? ((T)0.5 / v) : (T)0;
    return ad::Dual<T>(v, x.d * dv);
}
template <typename T>
__device__ __forceinline__ ad::Dual<T> nt_exp(const ad::Dual<T>& x) {
    T v = ScalarOps<T>::exp_(x.val);
    return ad::Dual<T>(v, x.d * v);
}
template <typename T>
__device__ __forceinline__ ad::Dual<T> nt_log(const ad::Dual<T>& x) {
    T v = ScalarOps<T>::log_(x.val);
    return ad::Dual<T>(v, x.d * ((T)1 / x.val));
}
template <typename T>
__device__ __forceinline__ ad::Dual<T> nt_pow(const ad::Dual<T>& x, const ad::Dual<T>& y) {
    T v = ScalarOps<T>::pow_(x.val, y.val);
    T dx = (x.val > (T)0 && y.val != (T)0) ? (y.val * v / x.val) : (T)0;
    T dy = (x.val > (T)0) ? (v * ScalarOps<T>::log_(x.val)) : (T)0;
    return ad::Dual<T>(v, x.d * dx + y.d * dy);
}
template <typename T, typename S>
__device__ __forceinline__ ad::Dual<T> nt_pow(const ad::Dual<T>& x, S ys) {
    T y = (T)ys;
    T v = ScalarOps<T>::pow_(x.val, y);
    T dx = (x.val > (T)0 && y != (T)0) ? (y * v / x.val) : (T)0;
    return ad::Dual<T>(v, x.d * dx);
}
template <typename T, typename S>
__device__ __forceinline__ ad::Dual<T> nt_pow(S xs, const ad::Dual<T>& y) {
    T x = (T)xs;
    T v = ScalarOps<T>::pow_(x, y.val);
    T dy = (x > (T)0) ? (v * ScalarOps<T>::log_(x)) : (T)0;
    return ad::Dual<T>(v, y.d * dy);
}
template <typename T>
__device__ __forceinline__ ad::Dual<T> nt_fabs(const ad::Dual<T>& x) {
    T v = ScalarOps<T>::abs_(x.val);
    T dv = (x.val > (T)0) ? (T)1 : ((x.val < (T)0) ? (T)-1 : (T)0);
    return ad::Dual<T>(v, x.d * dv);
}

// IEEE-754 signed-zero-exact fmax / fmin pickers
template <typename T>
__device__ __forceinline__ bool _pick_max_a(T a, T b) {
    if (a > b) return true;
    if (b > a) return false;
    return !(signbit(a) && !signbit(b));
}
template <typename T>
__device__ __forceinline__ bool _pick_min_a(T a, T b) {
    if (a < b) return true;
    if (b < a) return false;
    return !(!signbit(a) && signbit(b));
}

template <typename T>
__device__ __forceinline__ ad::Dual<T> nt_fmax(const ad::Dual<T>& a, const ad::Dual<T>& b) {
    return _pick_max_a(a.val, b.val) ? a : b;
}
template <typename T, typename S>
__device__ __forceinline__ ad::Dual<T> nt_fmax(const ad::Dual<T>& a, S bs) {
    T b = (T)bs;
    return _pick_max_a(a.val, b) ? a : ad::Dual<T>(b);
}
template <typename T, typename S>
__device__ __forceinline__ ad::Dual<T> nt_fmax(S as, const ad::Dual<T>& b) {
    T a = (T)as;
    return _pick_max_a(a, b.val) ? ad::Dual<T>(a) : b;
}
template <typename T>
__device__ __forceinline__ ad::Dual<T> nt_fmin(const ad::Dual<T>& a, const ad::Dual<T>& b) {
    return _pick_min_a(a.val, b.val) ? a : b;
}
template <typename T, typename S>
__device__ __forceinline__ ad::Dual<T> nt_fmin(const ad::Dual<T>& a, S bs) {
    T b = (T)bs;
    return _pick_min_a(a.val, b) ? a : ad::Dual<T>(b);
}
template <typename T, typename S>
__device__ __forceinline__ ad::Dual<T> nt_fmin(S as, const ad::Dual<T>& b) {
    T a = (T)as;
    return _pick_min_a(a, b.val) ? ad::Dual<T>(a) : b;
}

// --- RevVar<T> overloads ---
template <typename T>
__device__ __forceinline__ ad::RevVar<T> nt_add(const ad::RevVar<T>& a, const ad::RevVar<T>& b) {
    ad::RevTape<T>* t = a.tape ? a.tape : b.tape;
    T v = ScalarOps<T>::add(a.val, b.val);
    if (!t || (a.idx < 0 && b.idx < 0)) return ad::RevVar<T>(v, -1, nullptr);
    return ad::RevVar<T>(v, t->push_binary(a.idx, b.idx, (T)1, (T)1), t);
}
template <typename T, typename S>
__device__ __forceinline__ ad::RevVar<T> nt_add(const ad::RevVar<T>& a, S b) {
    T v = ScalarOps<T>::add(a.val, (T)b);
    if (a.idx < 0 || !a.tape) return ad::RevVar<T>(v, -1, nullptr);
    return ad::RevVar<T>(v, a.tape->push_unary(a.idx, (T)1), a.tape);
}
template <typename T, typename S>
__device__ __forceinline__ ad::RevVar<T> nt_add(S a, const ad::RevVar<T>& b) {
    T v = ScalarOps<T>::add((T)a, b.val);
    if (b.idx < 0 || !b.tape) return ad::RevVar<T>(v, -1, nullptr);
    return ad::RevVar<T>(v, b.tape->push_unary(b.idx, (T)1), b.tape);
}

template <typename T>
__device__ __forceinline__ ad::RevVar<T> nt_mul(const ad::RevVar<T>& a, const ad::RevVar<T>& b) {
    ad::RevTape<T>* t = a.tape ? a.tape : b.tape;
    T v = ScalarOps<T>::mul(a.val, b.val);
    if (!t || (a.idx < 0 && b.idx < 0)) return ad::RevVar<T>(v, -1, nullptr);
    return ad::RevVar<T>(v, t->push_binary(a.idx, b.idx, b.val, a.val), t);
}
template <typename T, typename S>
__device__ __forceinline__ ad::RevVar<T> nt_mul(const ad::RevVar<T>& a, S b) {
    T sb = (T)b;
    T v = ScalarOps<T>::mul(a.val, sb);
    if (a.idx < 0 || !a.tape) return ad::RevVar<T>(v, -1, nullptr);
    return ad::RevVar<T>(v, a.tape->push_unary(a.idx, sb), a.tape);
}
template <typename T, typename S>
__device__ __forceinline__ ad::RevVar<T> nt_mul(S a, const ad::RevVar<T>& b) {
    T sa = (T)a;
    T v = ScalarOps<T>::mul(sa, b.val);
    if (b.idx < 0 || !b.tape) return ad::RevVar<T>(v, -1, nullptr);
    return ad::RevVar<T>(v, b.tape->push_unary(b.idx, sa), b.tape);
}

template <typename T>
__device__ __forceinline__ ad::RevVar<T> nt_div(const ad::RevVar<T>& a, const ad::RevVar<T>& b) {
    ad::RevTape<T>* t = a.tape ? a.tape : b.tape;
    T v = ScalarOps<T>::div(a.val, b.val);
    if (!t || (a.idx < 0 && b.idx < 0)) return ad::RevVar<T>(v, -1, nullptr);
    T inv_b = (T)1 / b.val;
    return ad::RevVar<T>(v, t->push_binary(a.idx, b.idx, inv_b, -v * inv_b), t);
}
template <typename T, typename S>
__device__ __forceinline__ ad::RevVar<T> nt_div(const ad::RevVar<T>& a, S b) {
    T sb = (T)b;
    T v = ScalarOps<T>::div(a.val, sb);
    if (a.idx < 0 || !a.tape) return ad::RevVar<T>(v, -1, nullptr);
    return ad::RevVar<T>(v, a.tape->push_unary(a.idx, (T)1 / sb), a.tape);
}
template <typename T, typename S>
__device__ __forceinline__ ad::RevVar<T> nt_div(S a, const ad::RevVar<T>& b) {
    T sa = (T)a;
    T v = ScalarOps<T>::div(sa, b.val);
    if (b.idx < 0 || !b.tape) return ad::RevVar<T>(v, -1, nullptr);
    return ad::RevVar<T>(v, b.tape->push_unary(b.idx, -v / b.val), b.tape);
}

template <typename T>
__device__ __forceinline__ ad::RevVar<T> nt_sqrt(const ad::RevVar<T>& x) {
    T v = ScalarOps<T>::sqrt_(x.val);
    if (x.idx < 0 || !x.tape) return ad::RevVar<T>(v, -1, nullptr);
    T dv = (x.val > (T)0) ? ((T)0.5 / v) : (T)0;
    return ad::RevVar<T>(v, x.tape->push_unary(x.idx, dv), x.tape);
}
template <typename T>
__device__ __forceinline__ ad::RevVar<T> nt_exp(const ad::RevVar<T>& x) {
    T v = ScalarOps<T>::exp_(x.val);
    if (x.idx < 0 || !x.tape) return ad::RevVar<T>(v, -1, nullptr);
    return ad::RevVar<T>(v, x.tape->push_unary(x.idx, v), x.tape);
}
template <typename T>
__device__ __forceinline__ ad::RevVar<T> nt_log(const ad::RevVar<T>& x) {
    T v = ScalarOps<T>::log_(x.val);
    if (x.idx < 0 || !x.tape) return ad::RevVar<T>(v, -1, nullptr);
    return ad::RevVar<T>(v, x.tape->push_unary(x.idx, (T)1 / x.val), x.tape);
}
template <typename T>
__device__ __forceinline__ ad::RevVar<T> nt_pow(const ad::RevVar<T>& x, const ad::RevVar<T>& y) {
    ad::RevTape<T>* t = x.tape ? x.tape : y.tape;
    T v = ScalarOps<T>::pow_(x.val, y.val);
    if (!t || (x.idx < 0 && y.idx < 0)) return ad::RevVar<T>(v, -1, nullptr);
    T dx = (x.idx >= 0 && x.val > (T)0 && y.val != (T)0) ? (y.val * v / x.val) : (T)0;
    T dy = (y.idx >= 0 && x.val > (T)0) ? (v * ScalarOps<T>::log_(x.val)) : (T)0;
    return ad::RevVar<T>(v, t->push_binary(x.idx, y.idx, dx, dy), t);
}
template <typename T, typename S>
__device__ __forceinline__ ad::RevVar<T> nt_pow(const ad::RevVar<T>& x, S ys) {
    T y = (T)ys;
    T v = ScalarOps<T>::pow_(x.val, y);
    if (x.idx < 0 || !x.tape) return ad::RevVar<T>(v, -1, nullptr);
    T dx = (x.val > (T)0 && y != (T)0) ? (y * v / x.val) : (T)0;
    return ad::RevVar<T>(v, x.tape->push_unary(x.idx, dx), x.tape);
}
template <typename T, typename S>
__device__ __forceinline__ ad::RevVar<T> nt_pow(S xs, const ad::RevVar<T>& y) {
    T x = (T)xs;
    T v = ScalarOps<T>::pow_(x, y.val);
    if (y.idx < 0 || !y.tape) return ad::RevVar<T>(v, -1, nullptr);
    T dy = (x > (T)0) ? (v * ScalarOps<T>::log_(x)) : (T)0;
    return ad::RevVar<T>(v, y.tape->push_unary(y.idx, dy), y.tape);
}
template <typename T>
__device__ __forceinline__ ad::RevVar<T> nt_fabs(const ad::RevVar<T>& x) {
    T v = ScalarOps<T>::abs_(x.val);
    if (x.idx < 0 || !x.tape) return ad::RevVar<T>(v, -1, nullptr);
    T dv = (x.val > (T)0) ? (T)1 : ((x.val < (T)0) ? (T)-1 : (T)0);
    return ad::RevVar<T>(v, x.tape->push_unary(x.idx, dv), x.tape);
}

template <typename T>
__device__ __forceinline__ ad::RevVar<T> nt_fmax(const ad::RevVar<T>& a, const ad::RevVar<T>& b) {
    return _pick_max_a(a.val, b.val) ? a : b;
}
template <typename T, typename S>
__device__ __forceinline__ ad::RevVar<T> nt_fmax(const ad::RevVar<T>& a, S bs) {
    T b = (T)bs;
    return _pick_max_a(a.val, b) ? a : ad::RevVar<T>(b);
}
template <typename T, typename S>
__device__ __forceinline__ ad::RevVar<T> nt_fmax(S as, const ad::RevVar<T>& b) {
    T a = (T)as;
    return _pick_max_a(a, b.val) ? ad::RevVar<T>(a) : b;
}
template <typename T>
__device__ __forceinline__ ad::RevVar<T> nt_fmin(const ad::RevVar<T>& a, const ad::RevVar<T>& b) {
    return _pick_min_a(a.val, b.val) ? a : b;
}
template <typename T, typename S>
__device__ __forceinline__ ad::RevVar<T> nt_fmin(const ad::RevVar<T>& a, S bs) {
    T b = (T)bs;
    return _pick_min_a(a.val, b) ? a : ad::RevVar<T>(b);
}
template <typename T, typename S>
__device__ __forceinline__ ad::RevVar<T> nt_fmin(S as, const ad::RevVar<T>& b) {
    T a = (T)as;
    return _pick_min_a(a, b.val) ? ad::RevVar<T>(a) : b;
}

// --- DualMix (FP32 primal + FP64 tangent) overloads ---
__device__ __forceinline__ DualMix nt_add(const DualMix& a, const DualMix& b) { return DualMix(__fadd_rn(a.val, b.val), a.d + b.d); }
template <typename S> __device__ __forceinline__ DualMix nt_add(const DualMix& a, S b) { return DualMix(__fadd_rn(a.val, (float)b), a.d); }
template <typename S> __device__ __forceinline__ DualMix nt_add(S a, const DualMix& b) { return DualMix(__fadd_rn((float)a, b.val), b.d); }

__device__ __forceinline__ DualMix nt_mul(const DualMix& a, const DualMix& b) { return DualMix(__fmul_rn(a.val, b.val), a.d * (double)b.val + (double)a.val * b.d); }
template <typename S> __device__ __forceinline__ DualMix nt_mul(const DualMix& a, S b) { float sb = (float)b; return DualMix(__fmul_rn(a.val, sb), a.d * (double)sb); }
template <typename S> __device__ __forceinline__ DualMix nt_mul(S a, const DualMix& b) { float sa = (float)a; return DualMix(__fmul_rn(sa, b.val), (double)sa * b.d); }

__device__ __forceinline__ DualMix nt_div(const DualMix& a, const DualMix& b) {
    float v = __fdiv_rn(a.val, b.val);
    double inv_b = 1.0 / (double)b.val;
    return DualMix(v, a.d * inv_b + b.d * (-(double)v * inv_b));
}
template <typename S> __device__ __forceinline__ DualMix nt_div(const DualMix& a, S b) { float sb = (float)b; return DualMix(__fdiv_rn(a.val, sb), a.d / (double)sb); }
template <typename S> __device__ __forceinline__ DualMix nt_div(S a, const DualMix& b) { float sa = (float)a; float v = __fdiv_rn(sa, b.val); return DualMix(v, b.d * (-(double)v / (double)b.val)); }

__device__ __forceinline__ DualMix nt_sqrt(const DualMix& x) { float v = __fsqrt_rn(x.val); double dv = (x.val > 0.0f) ? (0.5 / (double)v) : 0.0; return DualMix(v, x.d * dv); }
__device__ __forceinline__ DualMix nt_exp(const DualMix& x) { float v = gfk_exp(x.val); return DualMix(v, x.d * (double)v); }
__device__ __forceinline__ DualMix nt_log(const DualMix& x) { float v = gfk_log(x.val); return DualMix(v, x.d / (double)x.val); }
__device__ __forceinline__ DualMix nt_pow(const DualMix& x, const DualMix& y) {
    float v = gfk_pow(x.val, y.val);
    double dx = (x.val > 0.0f && y.val != 0.0f) ? ((double)y.val * (double)v / (double)x.val) : 0.0;
    double dy = (x.val > 0.0f) ? ((double)v * log((double)x.val)) : 0.0;
    return DualMix(v, x.d * dx + y.d * dy);
}
template <typename S> __device__ __forceinline__ DualMix nt_pow(const DualMix& x, S ys) {
    float y = (float)ys; float v = gfk_pow(x.val, y);
    double dx = (x.val > 0.0f && y != 0.0f) ? ((double)y * (double)v / (double)x.val) : 0.0;
    return DualMix(v, x.d * dx);
}
template <typename S> __device__ __forceinline__ DualMix nt_pow(S xs, const DualMix& y) {
    float x = (float)xs; float v = gfk_pow(x, y.val);
    double dy = (x > 0.0f) ? ((double)v * log((double)x)) : 0.0;
    return DualMix(v, y.d * dy);
}
__device__ __forceinline__ DualMix nt_fabs(const DualMix& x) {
    float v = fabsf(x.val);
    double dv = (x.val > 0.0f) ? 1.0 : ((x.val < 0.0f) ? -1.0 : 0.0);
    return DualMix(v, x.d * dv);
}
__device__ __forceinline__ DualMix nt_fmax(const DualMix& a, const DualMix& b) { return _pick_max_a(a.val, b.val) ? a : b; }
template <typename S> __device__ __forceinline__ DualMix nt_fmax(const DualMix& a, S bs) { float b = (float)bs; return _pick_max_a(a.val, b) ? a : DualMix(b); }
template <typename S> __device__ __forceinline__ DualMix nt_fmax(S as, const DualMix& b) { float a = (float)as; return _pick_max_a(a, b.val) ? DualMix(a) : b; }
__device__ __forceinline__ DualMix nt_fmin(const DualMix& a, const DualMix& b) { return _pick_min_a(a.val, b.val) ? a : b; }
template <typename S> __device__ __forceinline__ DualMix nt_fmin(const DualMix& a, S bs) { float b = (float)bs; return _pick_min_a(a.val, b) ? a : DualMix(b); }
template <typename S> __device__ __forceinline__ DualMix nt_fmin(S as, const DualMix& b) { float a = (float)as; return _pick_min_a(a, b.val) ? DualMix(a) : b; }

// --- RevVarMix (FP32 primal + FP64 tape/adjoint) overloads ---
__device__ __forceinline__ RevVarMix nt_add(const RevVarMix& a, const RevVarMix& b) {
    ad::RevTape<double>* t = a.tape ? a.tape : b.tape;
    float v = __fadd_rn(a.val, b.val);
    if (!t || (a.idx < 0 && b.idx < 0)) return RevVarMix(v, -1, nullptr);
    return RevVarMix(v, t->push_binary(a.idx, b.idx, 1.0, 1.0), t);
}
template <typename S> __device__ __forceinline__ RevVarMix nt_add(const RevVarMix& a, S b) {
    float v = __fadd_rn(a.val, (float)b);
    if (a.idx < 0 || !a.tape) return RevVarMix(v, -1, nullptr);
    return RevVarMix(v, a.tape->push_unary(a.idx, 1.0), a.tape);
}
template <typename S> __device__ __forceinline__ RevVarMix nt_add(S a, const RevVarMix& b) {
    float v = __fadd_rn((float)a, b.val);
    if (b.idx < 0 || !b.tape) return RevVarMix(v, -1, nullptr);
    return RevVarMix(v, b.tape->push_unary(b.idx, 1.0), b.tape);
}

__device__ __forceinline__ RevVarMix nt_mul(const RevVarMix& a, const RevVarMix& b) {
    ad::RevTape<double>* t = a.tape ? a.tape : b.tape;
    float v = __fmul_rn(a.val, b.val);
    if (!t || (a.idx < 0 && b.idx < 0)) return RevVarMix(v, -1, nullptr);
    return RevVarMix(v, t->push_binary(a.idx, b.idx, (double)b.val, (double)a.val), t);
}
template <typename S> __device__ __forceinline__ RevVarMix nt_mul(const RevVarMix& a, S b) {
    float sb = (float)b; float v = __fmul_rn(a.val, sb);
    if (a.idx < 0 || !a.tape) return RevVarMix(v, -1, nullptr);
    return RevVarMix(v, a.tape->push_unary(a.idx, (double)sb), a.tape);
}
template <typename S> __device__ __forceinline__ RevVarMix nt_mul(S a, const RevVarMix& b) {
    float sa = (float)a; float v = __fmul_rn(sa, b.val);
    if (b.idx < 0 || !b.tape) return RevVarMix(v, -1, nullptr);
    return RevVarMix(v, b.tape->push_unary(b.idx, (double)sa), b.tape);
}

__device__ __forceinline__ RevVarMix nt_div(const RevVarMix& a, const RevVarMix& b) {
    ad::RevTape<double>* t = a.tape ? a.tape : b.tape;
    float v = __fdiv_rn(a.val, b.val);
    if (!t || (a.idx < 0 && b.idx < 0)) return RevVarMix(v, -1, nullptr);
    double inv_b = 1.0 / (double)b.val;
    return RevVarMix(v, t->push_binary(a.idx, b.idx, inv_b, -(double)v * inv_b), t);
}
template <typename S> __device__ __forceinline__ RevVarMix nt_div(const RevVarMix& a, S b) {
    float sb = (float)b; float v = __fdiv_rn(a.val, sb);
    if (a.idx < 0 || !a.tape) return RevVarMix(v, -1, nullptr);
    return RevVarMix(v, a.tape->push_unary(a.idx, 1.0 / (double)sb), a.tape);
}
template <typename S> __device__ __forceinline__ RevVarMix nt_div(S a, const RevVarMix& b) {
    float sa = (float)a; float v = __fdiv_rn(sa, b.val);
    if (b.idx < 0 || !b.tape) return RevVarMix(v, -1, nullptr);
    return RevVarMix(v, b.tape->push_unary(b.idx, -(double)v / (double)b.val), b.tape);
}

__device__ __forceinline__ RevVarMix nt_sqrt(const RevVarMix& x) {
    float v = __fsqrt_rn(x.val);
    if (x.idx < 0 || !x.tape) return RevVarMix(v, -1, nullptr);
    double dv = (x.val > 0.0f) ? (0.5 / (double)v) : 0.0;
    return RevVarMix(v, x.tape->push_unary(x.idx, dv), x.tape);
}
__device__ __forceinline__ RevVarMix nt_exp(const RevVarMix& x) {
    float v = gfk_exp(x.val);
    if (x.idx < 0 || !x.tape) return RevVarMix(v, -1, nullptr);
    return RevVarMix(v, x.tape->push_unary(x.idx, (double)v), x.tape);
}
__device__ __forceinline__ RevVarMix nt_log(const RevVarMix& x) {
    float v = gfk_log(x.val);
    if (x.idx < 0 || !x.tape) return RevVarMix(v, -1, nullptr);
    return RevVarMix(v, x.tape->push_unary(x.idx, 1.0 / (double)x.val), x.tape);
}
__device__ __forceinline__ RevVarMix nt_pow(const RevVarMix& x, const RevVarMix& y) {
    ad::RevTape<double>* t = x.tape ? x.tape : y.tape;
    float v = gfk_pow(x.val, y.val);
    if (!t || (x.idx < 0 && y.idx < 0)) return RevVarMix(v, -1, nullptr);
    double dx = (x.idx >= 0 && x.val > 0.0f && y.val != 0.0f) ? ((double)y.val * (double)v / (double)x.val) : 0.0;
    double dy = (y.idx >= 0 && x.val > 0.0f) ? ((double)v * log((double)x.val)) : 0.0;
    return RevVarMix(v, t->push_binary(x.idx, y.idx, dx, dy), t);
}
template <typename S> __device__ __forceinline__ RevVarMix nt_pow(const RevVarMix& x, S ys) {
    float y = (float)ys; float v = gfk_pow(x.val, y);
    if (x.idx < 0 || !x.tape) return RevVarMix(v, -1, nullptr);
    double dx = (x.val > 0.0f && y != 0.0f) ? ((double)y * (double)v / (double)x.val) : 0.0;
    return RevVarMix(v, x.tape->push_unary(x.idx, dx), x.tape);
}
template <typename S> __device__ __forceinline__ RevVarMix nt_pow(S xs, const RevVarMix& y) {
    float x = (float)xs; float v = gfk_pow(x, y.val);
    if (y.idx < 0 || !y.tape) return RevVarMix(v, -1, nullptr);
    double dy = (x > 0.0f) ? ((double)v * log((double)x)) : 0.0;
    return RevVarMix(v, y.tape->push_unary(y.idx, dy), y.tape);
}
__device__ __forceinline__ RevVarMix nt_fabs(const RevVarMix& x) {
    float v = fabsf(x.val);
    if (x.idx < 0 || !x.tape) return RevVarMix(v, -1, nullptr);
    double dv = (x.val > 0.0f) ? 1.0 : ((x.val < 0.0f) ? -1.0 : 0.0);
    return RevVarMix(v, x.tape->push_unary(x.idx, dv), x.tape);
}
__device__ __forceinline__ RevVarMix nt_fmax(const RevVarMix& a, const RevVarMix& b) { return _pick_max_a(a.val, b.val) ? a : b; }
template <typename S> __device__ __forceinline__ RevVarMix nt_fmax(const RevVarMix& a, S bs) { float b = (float)bs; return _pick_max_a(a.val, b) ? a : RevVarMix(b); }
template <typename S> __device__ __forceinline__ RevVarMix nt_fmax(S as, const RevVarMix& b) { float a = (float)as; return _pick_max_a(a, b.val) ? RevVarMix(a) : b; }
__device__ __forceinline__ RevVarMix nt_fmin(const RevVarMix& a, const RevVarMix& b) { return _pick_min_a(a.val, b.val) ? a : b; }
template <typename S> __device__ __forceinline__ RevVarMix nt_fmin(const RevVarMix& a, S bs) { float b = (float)bs; return _pick_min_a(a.val, b) ? a : RevVarMix(b); }
template <typename S> __device__ __forceinline__ RevVarMix nt_fmin(S as, const RevVarMix& b) { float a = (float)as; return _pick_min_a(a, b.val) ? RevVarMix(a) : b; }

} // namespace nt_ad

namespace ad {
__device__ __forceinline__ float val_of(const nt_ad::DualMix& x) { return x.val; }
__device__ __forceinline__ float val_of(const nt_ad::RevVarMix& x) { return x.val; }
} // namespace ad

__device__ __forceinline__ bool nt_geometry_ok(
        int expect_tpb, int expect_nblocks, int stage_id,
        int *__restrict__ geom_report) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        geom_report[stage_id] = (int)((gridDim.x << 16) | (blockDim.x & 0xffff));
    }
    return (int)blockDim.x == expect_tpb && (int)gridDim.x == expect_nblocks;
}

__device__ __forceinline__ void nt_stage_ticket(
        int stage, int *__restrict__ order_report,
        int *__restrict__ ticket) {
    if (blockIdx.x == 0 && threadIdx.x == 0)
        order_report[stage] = atomicAdd(ticket, 1);
}

#define __fadd_rn(a, b) nt_ad::nt_add((a), (b))
#define __fmul_rn(a, b) nt_ad::nt_mul((a), (b))
#define __fdiv_rn(a, b) nt_ad::nt_div((a), (b))
#define __fsqrt_rn(a)   nt_ad::nt_sqrt((a))
#define sqrtf(a)        nt_ad::nt_sqrt((a))
#define fmaxf(a, b)     nt_ad::nt_fmax((a), (b))
#define fminf(a, b)     nt_ad::nt_fmin((a), (b))
#define fabsf(a)        nt_ad::nt_fabs((a))
#define gfk_exp(a)      nt_ad::nt_exp((a))
#define gfk_log(a)      nt_ad::nt_log((a))
#define gfk_pow(a, b)   nt_ad::nt_pow((a), (b))
"""


def _emit_kernel_impl(spec: KernelSpec) -> str:
    """Emit `template <typename Real> __device__ __forceinline__ void <name>_impl(...)`."""
    p_decls = ["int i"]
    for p in spec.params:
        if p.is_geom_tail:
            continue
        if p.kind == "ro_f":
            p_decls.append(f"const Real *__restrict__ {p.name}")
        elif p.kind == "rw_f":
            p_decls.append(f"Real *__restrict__ {p.name}")
        elif p.kind == "ro_i":
            p_decls.append(f"const int *__restrict__ {p.name}")
        elif p.kind == "rw_i":
            p_decls.append(f"int *__restrict__ {p.name}")
        elif p.kind == "scalar_f":
            p_decls.append(f"typename nt_ad::ScalarOf<Real>::type {p.name}")
        elif p.kind == "scalar_i":
            p_decls.append(f"int {p.name}")

    body_t = _transform_body_to_real(spec.body)
    return (
        "#ifndef NTC\n"
        "#define NTC(a, k) (a)[(size_t)(k) * (size_t)ncol + (size_t)i]\n"
        "#endif\n"
        "#ifndef NTM\n"
        "#define NTM(a, k) (a)[(size_t)(k) * (size_t)ncol + (size_t)i]\n"
        "#endif\n"
        "#ifndef NTK\n"
        "#define NTK(a, k) (a)[(size_t)(k) * (size_t)ncol + (size_t)i]\n"
        "#endif\n"
        f"template <typename Real>\n"
        f"__device__ __forceinline__ void {spec.name}_impl(\n    "
        + ",\n    ".join(p_decls)
        + ") {\n"
        + "    using Scalar = typename nt_ad::ScalarOf<Real>::type;\n"
        + body_t
        + "\n}\n"
        + "#undef NTC\n#undef NTM\n#undef NTK\n"
    )


def _emit_kernel_wrappers(spec: KernelSpec, scalar_c: str, suffix: str) -> str:
    """Emit extern "C" __global__ wrappers for fwd, tlm, and adj for scalar type `scalar_c`.

    For ``f32``, TLM and Adjoint use mixed-precision ``DualMix`` / ``RevVarMix``
    (bit-exact FP32 primal + FP64 derivative accumulation) so FP32 primal has
    0 differing bits vs unmodified ``ntiedtke.cu`` while FP32 dot-product error
    stays ~1e-7 even under deep-loop compounding and cancellation.
    """
    name = spec.name
    use_mix = (scalar_c == "float")
    dual_t = "nt_ad::DualMix" if use_mix else f"ad::Dual<{scalar_c}>"
    rev_t = "nt_ad::RevVarMix" if use_mix else f"ad::RevVar<{scalar_c}>"
    tape_scalar_c = "double" if use_mix else scalar_c
    # ------------------------------------------------------------------
    # 1. Forward wrapper (full grid, matching original signature + geom tail)
    # ------------------------------------------------------------------
    fwd_params = []
    fwd_call_args = ["i"]
    for p in spec.params:
        if p.kind == "ro_f":
            fwd_params.append(f"const {scalar_c} *__restrict__ {p.name}")
        elif p.kind == "rw_f":
            fwd_params.append(f"{scalar_c} *__restrict__ {p.name}")
        elif p.kind == "ro_i":
            fwd_params.append(f"const int *__restrict__ {p.name}")
        elif p.kind == "rw_i":
            fwd_params.append(f"int *__restrict__ {p.name}")
        elif p.kind == "scalar_f":
            fwd_params.append(f"{scalar_c} {p.name}")
        elif p.kind == "scalar_i":
            fwd_params.append(f"int {p.name}")
        if not p.is_geom_tail:
            fwd_call_args.append(p.name)

    fwd_code = (
        f'extern "C" __global__ void {name}_fwd_{suffix}(\n    '
        + ",\n    ".join(fwd_params)
        + ") {\n"
        + "    const int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
        + "    if (i >= ncol) return;\n"
        + f"    if (!nt_geometry_ok(expect_tpb, expect_nblocks, {spec.stage_macro}, geom_report)) return;\n"
        + f"    nt_stage_ticket({spec.stage_macro}, order_report, ticket);\n"
        + f"    {name}_impl<{scalar_c}>(" + ", ".join(fwd_call_args) + ");\n"
        + "}\n"
    )

    # ------------------------------------------------------------------
    # 2. TLM (Dual<T>) wrapper: chunked over columns [col_offset, col_offset + chunk_ncol)
    # ------------------------------------------------------------------
    tlm_params = []
    # Array inputs + tangent inputs + per-col element count S
    for p in spec.float_arrays:
        tlm_params.append(f"const {scalar_c} *__restrict__ in_{p.name}")
        tlm_params.append(f"const {scalar_c} *__restrict__ din_{p.name}")
        tlm_params.append(f"int sz_{p.name}")
    # Mutable float outputs + tangent outputs
    for p in spec.rw_float_arrays:
        tlm_params.append(f"{scalar_c} *__restrict__ out_{p.name}")
        tlm_params.append(f"{scalar_c} *__restrict__ dout_{p.name}")
    # Int arrays
    for p in spec.int_arrays:
        tlm_params.append(f"const int *__restrict__ in_{p.name}")
        tlm_params.append(f"int sz_{p.name}")
    # Core scalars
    for p in spec.core_scalars:
        if p.kind == "scalar_f":
            tlm_params.append(f"{scalar_c} {p.name}")
        else:
            tlm_params.append(f"int {p.name}")
    # Chunk & workspace pointers
    tlm_params.extend([
        "int col_offset",
        "int chunk_ncol",
        f"{dual_t} *__restrict__ work_real",
        "int *__restrict__ work_int",
    ])

    tlm_lines = [
        f'extern "C" __global__ void {name}_tlm_{suffix}(',
        "    " + ",\n    ".join(tlm_params) + ") {",
        "    const int ci = blockIdx.x * blockDim.x + threadIdx.x;",
        "    if (ci >= chunk_ncol) return;",
        "    const int col = col_offset + ci;",
        f"    using Real = {dual_t};",
        "    size_t r_off = 0;",
    ]
    for p in spec.float_arrays:
        tlm_lines.append(f"    Real *buf_{p.name} = work_real + r_off;")
        tlm_lines.append(f"    r_off += (size_t)sz_{p.name} * (size_t)chunk_ncol;")
        tlm_lines.append(f"    for (int k = 0; k < sz_{p.name}; ++k) {{")
        tlm_lines.append(
            f"        const size_t gidx = (size_t)k * (size_t)ncol + (size_t)col;"
        )
        tlm_lines.append(
            f"        buf_{p.name}[(size_t)k * (size_t)chunk_ncol + (size_t)ci] = "
            f"Real(in_{p.name}[gidx], ({tape_scalar_c})din_{p.name}[gidx]);"
        )
        tlm_lines.append("    }")
    tlm_lines.append("    size_t i_off = 0;")
    for p in spec.int_arrays:
        tlm_lines.append(f"    int *ibuf_{p.name} = work_int + i_off;")
        tlm_lines.append(f"    i_off += (size_t)sz_{p.name} * (size_t)chunk_ncol;")
        tlm_lines.append(f"    for (int k = 0; k < sz_{p.name}; ++k) {{")
        tlm_lines.append(
            f"        ibuf_{p.name}[(size_t)k * (size_t)chunk_ncol + (size_t)ci] = "
            f"in_{p.name}[(size_t)k * (size_t)ncol + (size_t)col];"
        )
        tlm_lines.append("    }")

    tlm_call_args = ["ci"]
    for p in spec.params:
        if p.is_geom_tail:
            continue
        if p.kind in ("ro_f", "rw_f"):
            tlm_call_args.append(f"buf_{p.name}")
        elif p.kind in ("ro_i", "rw_i"):
            tlm_call_args.append(f"ibuf_{p.name}")
        elif p.name == "ncol":
            tlm_call_args.append("chunk_ncol")
        else:
            tlm_call_args.append(p.name)
    tlm_lines.append(f"    {name}_impl<Real>(" + ", ".join(tlm_call_args) + ");")

    for p in spec.rw_float_arrays:
        tlm_lines.append(f"    for (int k = 0; k < sz_{p.name}; ++k) {{")
        tlm_lines.append(
            f"        const size_t gidx = (size_t)k * (size_t)ncol + (size_t)col;"
        )
        tlm_lines.append(
            f"        const Real rv = buf_{p.name}[(size_t)k * (size_t)chunk_ncol + (size_t)ci];"
        )
        tlm_lines.append(f"        if (out_{p.name}) out_{p.name}[gidx] = rv.val;")
        tlm_lines.append(f"        dout_{p.name}[gidx] = ({scalar_c})rv.d;")
        tlm_lines.append("    }")
    tlm_lines.append("}\n")
    tlm_code = "\n".join(tlm_lines)

    # ------------------------------------------------------------------
    # 3. Adjoint (RevVar<T> / RevVarMix) wrapper: chunked with per-thread RevTape
    # ------------------------------------------------------------------
    adj_params = []
    for p in spec.float_arrays:
        adj_params.append(f"const {scalar_c} *__restrict__ in_{p.name}")
        adj_params.append(f"{scalar_c} *__restrict__ in_bar_{p.name}")
        adj_params.append(f"int sz_{p.name}")
    for p in spec.rw_float_arrays:
        adj_params.append(f"const {scalar_c} *__restrict__ out_bar_{p.name}")
        adj_params.append(f"{scalar_c} *__restrict__ out_val_{p.name}")
    for p in spec.int_arrays:
        adj_params.append(f"const int *__restrict__ in_{p.name}")
        adj_params.append(f"int sz_{p.name}")
    for p in spec.core_scalars:
        if p.kind == "scalar_f":
            adj_params.append(f"{scalar_c} {p.name}")
        else:
            adj_params.append(f"int {p.name}")
    adj_params.extend([
        "int col_offset",
        "int chunk_ncol",
        f"{rev_t} *__restrict__ work_real",
        "int *__restrict__ work_int",
        f"ad::TapeNode<{tape_scalar_c}> *__restrict__ tape_nodes",
        f"{tape_scalar_c} *__restrict__ tape_adj",
        "int max_nodes",
        "int *__restrict__ ovf_flag",
        "int *__restrict__ max_top_out",
    ])

    adj_lines = [
        f'extern "C" __global__ void {name}_adj_{suffix}(',
        "    " + ",\n    ".join(adj_params) + ") {",
        "    const int ci = blockIdx.x * blockDim.x + threadIdx.x;",
        "    if (ci >= chunk_ncol) return;",
        "    const int col = col_offset + ci;",
        f"    using Real = {rev_t};",
        f"    ad::RevTape<{tape_scalar_c}> tape;",
        "    tape.init(tape_nodes, tape_adj, max_nodes, (long long)ci, ovf_flag);",
        "    size_t r_off = 0;",
    ]
    for p in spec.float_arrays:
        adj_lines.append(f"    Real *buf_{p.name} = work_real + r_off;")
        adj_lines.append(f"    r_off += (size_t)sz_{p.name} * (size_t)chunk_ncol;")
        adj_lines.append(f"    const int base_{p.name} = tape.top;")
        adj_lines.append(f"    for (int k = 0; k < sz_{p.name}; ++k) {{")
        adj_lines.append(
            f"        const size_t gidx = (size_t)k * (size_t)ncol + (size_t)col;"
        )
        adj_lines.append(
            f"        buf_{p.name}[(size_t)k * (size_t)chunk_ncol + (size_t)ci] = "
            f"Real::input(tape, in_{p.name}[gidx]);"
        )
        adj_lines.append("    }")
    adj_lines.append("    size_t i_off = 0;")
    for p in spec.int_arrays:
        adj_lines.append(f"    int *ibuf_{p.name} = work_int + i_off;")
        adj_lines.append(f"    i_off += (size_t)sz_{p.name} * (size_t)chunk_ncol;")
        adj_lines.append(f"    for (int k = 0; k < sz_{p.name}; ++k) {{")
        adj_lines.append(
            f"        ibuf_{p.name}[(size_t)k * (size_t)chunk_ncol + (size_t)ci] = "
            f"in_{p.name}[(size_t)k * (size_t)ncol + (size_t)col];"
        )
        adj_lines.append("    }")

    adj_call_args = ["ci"]
    for p in spec.params:
        if p.is_geom_tail:
            continue
        if p.kind in ("ro_f", "rw_f"):
            adj_call_args.append(f"buf_{p.name}")
        elif p.kind in ("ro_i", "rw_i"):
            adj_call_args.append(f"ibuf_{p.name}")
        elif p.name == "ncol":
            adj_call_args.append("chunk_ncol")
        else:
            adj_call_args.append(p.name)
    adj_lines.append(f"    {name}_impl<Real>(" + ", ".join(adj_call_args) + ");")
    adj_lines.append("    if (max_top_out) atomicMax(max_top_out, tape.top);")
    adj_lines.append("    tape.zero_adj();")

    for p in spec.rw_float_arrays:
        adj_lines.append(f"    for (int k = 0; k < sz_{p.name}; ++k) {{")
        adj_lines.append(
            f"        const size_t gidx = (size_t)k * (size_t)ncol + (size_t)col;"
        )
        adj_lines.append(
            f"        const Real rv = buf_{p.name}[(size_t)k * (size_t)chunk_ncol + (size_t)ci];"
        )
        adj_lines.append(f"        if (out_val_{p.name}) out_val_{p.name}[gidx] = rv.val;")
        adj_lines.append(
            f"        if (out_bar_{p.name}) tape.seed_idx(rv.idx, ({tape_scalar_c})out_bar_{p.name}[gidx]);"
        )
        adj_lines.append("    }")

    adj_lines.append("    tape.reverse();")
    for p in spec.float_arrays:
        adj_lines.append(f"    if (in_bar_{p.name}) {{")
        adj_lines.append(f"        for (int k = 0; k < sz_{p.name}; ++k) {{")
        adj_lines.append(
            f"            in_bar_{p.name}[(size_t)k * (size_t)ncol + (size_t)col] = "
            f"({scalar_c})tape.grad_idx(base_{p.name} + k);"
        )
        adj_lines.append("        }")
        adj_lines.append("    }")
    adj_lines.append("}\n")
    adj_code = "\n".join(adj_lines)

    return fwd_code + "\n" + tlm_code + "\n" + adj_code


# ---------------------------------------------------------------------------
# Lazy per-kernel compilation cache
# ---------------------------------------------------------------------------
_HELPERS_CACHE: str | None = None
_SPECS_CACHE: dict[str, KernelSpec] | None = None
_MODULE_CACHE: dict[str, cp.RawModule] = {}
_COMMON_PREFIX_CACHE: str | None = None


def get_kernel_specs() -> dict[str, KernelSpec]:
    global _HELPERS_CACHE, _SPECS_CACHE
    if _SPECS_CACHE is None:
        _HELPERS_CACHE, _SPECS_CACHE = _parse_ntiedtke_source()
    return _SPECS_CACHE


def _get_common_prefix() -> str:
    global _COMMON_PREFIX_CACHE
    if _COMMON_PREFIX_CACHE is None:
        get_kernel_specs()
        glibc_src = _GLIBC_CUH_PATH.read_text(encoding="utf-8")
        ad_hdr_src = _AD_REV_CUH_PATH.read_text(encoding="utf-8")
        # Remove `#pragma once` for inline concatenation
        ad_hdr_src = ad_hdr_src.replace("#pragma once", "")
        _COMMON_PREFIX_CACHE = (
            "// Auto-generated AD wrapper for New Tiedtke\n"
            + glibc_src
            + "\n"
            + ad_hdr_src
            + "\n"
            + _NT_AD_PREAMBLE
            + "\n"
            + (_HELPERS_CACHE or "")
            + "\n"
        )
    return _COMMON_PREFIX_CACHE


def get_kernel_source(kernel_name: str) -> str:
    specs = get_kernel_specs()
    if kernel_name not in specs:
        raise KeyError(f"Unknown ntiedtke kernel: {kernel_name}")
    spec = specs[kernel_name]
    return (
        _get_common_prefix()
        + _emit_kernel_impl(spec)
        + "\n"
        + _emit_kernel_wrappers(spec, "float", "f32")
        + "\n"
        + _emit_kernel_wrappers(spec, "double", "f64")
    )


def get_kernel_module(kernel_name: str) -> cp.RawModule:
    mod = _MODULE_CACHE.get(kernel_name)
    if mod is None:
        from .. import generated
        src = generated.source("ntiedtke", kernel_name)
        mod = cp.RawModule(
            code=src,
            options=("--std=c++17",),
            backend="nvrtc",
        )
        # Force compilation immediately so errors surface deterministically
        mod.get_function(f"{kernel_name}_adj_f32")
        _MODULE_CACHE[kernel_name] = mod
    return mod


# ---------------------------------------------------------------------------
# Default per-kernel tape capacities & chunk sizes (all < 2 GB VRAM)
# ---------------------------------------------------------------------------
_DEFAULT_MAX_NODES: dict[str, int] = {
    "ntiedtke_cutypen": 65536,
    "ntiedtke_cuascn": 32768,
    "ntiedtke_closure": 16384,
    "ntiedtke_cuflxn": 16384,
    "ntiedtke_cuinin": 16384,
    "ntiedtke_cuddrafn": 16384,
    "ntiedtke_cudlfsn": 16384,
    "ntiedtke_adjust": 16384,
}


def _default_tape_cfg(kernel_name: str, precision: str) -> tuple[int, int]:
    max_nodes = _DEFAULT_MAX_NODES.get(kernel_name, 8192)
    # Both f32 (RevVarMix -> RevTape<double>) and f64 use 32 B/node; keep <= ~1.1 GB
    bytes_per_node = 32
    budget_bytes = 1_100_000_000
    chunk_ncol = min(1024, max(64, budget_bytes // (max_nodes * bytes_per_node)))
    chunk_ncol = max(64, (chunk_ncol // 64) * 64)
    return chunk_ncol, max_nodes


# ---------------------------------------------------------------------------
# Public Kernel AD Execution API
# ---------------------------------------------------------------------------
def _elem_per_col(arr: cp.ndarray, ncol: int) -> int:
    if arr.size % ncol != 0:
        raise ValueError(f"Array size {arr.size} (shape {arr.shape}) not divisible by ncol={ncol}")
    return arr.size // ncol


def _cast_scalar(val: Any, kind: str, precision: str):
    if kind == "scalar_i":
        return np.int32(int(val))
    if precision == "float64":
        return np.float64(float(val))
    return np.float32(float(val))


def ntiedtke_fwd(
    kernel_name: str,
    inputs: dict[str, cp.ndarray],
    scalars: dict[str, Any],
    *,
    precision: str = "float32",
    grid: tuple[int, ...] | None = None,
    block: tuple[int, ...] | None = None,
    geom_tail: tuple[int, int, cp.ndarray, cp.ndarray, cp.ndarray] | None = None,
) -> dict[str, cp.ndarray]:
    """Run templated forward pass of `kernel_name` in FP32 or FP64.

    Returns a dict of all mutable outputs (both float and int, plus geom tail if passed).
    Does NOT mutate caller's input arrays.
    """
    spec = get_kernel_specs()[kernel_name]
    mod = get_kernel_module(kernel_name)
    suffix = "f64" if precision == "float64" else "f32"
    fdtype = cp.float64 if precision == "float64" else cp.float32
    fn = mod.get_function(f"{kernel_name}_fwd_{suffix}")

    ncol = int(scalars["ncol"])
    if block is None:
        block = (128,)
    if grid is None:
        grid = ((ncol + block[0] - 1) // block[0],)

    if geom_tail is not None:
        expect_tpb, expect_nblocks, geom_rep, order_rep, ticket = geom_tail
        geom_rep = geom_rep.copy()
        order_rep = order_rep.copy()
        ticket = ticket.copy()
    else:
        expect_tpb = int(scalars.get("expect_tpb", block[0]))
        expect_nblocks = int(scalars.get("expect_nblocks", grid[0]))
        geom_rep = inputs["geom_report"].copy() if "geom_report" in inputs else cp.full(21, -1, dtype=cp.int32)
        order_rep = inputs["order_report"].copy() if "order_report" in inputs else cp.full(21, -1, dtype=cp.int32)
        ticket = inputs["ticket"].copy() if "ticket" in inputs else cp.zeros(1, dtype=cp.int32)

    launch_args = []
    outputs: dict[str, cp.ndarray] = {}
    for p in spec.params:
        if p.name == "expect_tpb":
            launch_args.append(np.int32(expect_tpb))
        elif p.name == "expect_nblocks":
            launch_args.append(np.int32(expect_nblocks))
        elif p.name == "geom_report":
            launch_args.append(geom_rep)
            outputs[p.name] = geom_rep
        elif p.name == "order_report":
            launch_args.append(order_rep)
            outputs[p.name] = order_rep
        elif p.name == "ticket":
            launch_args.append(ticket)
            outputs[p.name] = ticket
        elif p.kind == "ro_f":
            arr = cp.ascontiguousarray(inputs[p.name].astype(fdtype, copy=False))
            launch_args.append(arr)
        elif p.kind == "rw_f":
            arr = cp.ascontiguousarray(inputs[p.name].astype(fdtype, copy=True))
            launch_args.append(arr)
            outputs[p.name] = arr
        elif p.kind == "ro_i":
            arr = cp.ascontiguousarray(inputs[p.name].astype(cp.int32, copy=False))
            launch_args.append(arr)
        elif p.kind == "rw_i":
            arr = cp.ascontiguousarray(inputs[p.name].astype(cp.int32, copy=True))
            launch_args.append(arr)
            outputs[p.name] = arr
        else:
            launch_args.append(_cast_scalar(scalars[p.name], p.kind, precision))

    fn(grid, block, tuple(launch_args))
    return outputs


def ntiedtke_tlm(
    kernel_name: str,
    inputs: dict[str, cp.ndarray],
    d_inputs: dict[str, cp.ndarray],
    scalars: dict[str, Any],
    *,
    precision: str = "float32",
    chunk_ncol: int = 1024,
    return_primal: bool = False,
) -> dict[str, cp.ndarray] | tuple[dict[str, cp.ndarray], dict[str, cp.ndarray]]:
    """Run exact GPU Forward-Mode Tangent Linear Model (Dual<T>) for `kernel_name`."""
    spec = get_kernel_specs()[kernel_name]
    mod = get_kernel_module(kernel_name)
    suffix = "f64" if precision == "float64" else "f32"
    fdtype = cp.float64 if precision == "float64" else cp.float32
    fn = mod.get_function(f"{kernel_name}_tlm_{suffix}")

    ncol = int(scalars["ncol"])
    chunk_ncol = min(chunk_ncol, ncol)
    tpb = 128

    in_f: dict[str, cp.ndarray] = {}
    din_f: dict[str, cp.ndarray] = {}
    sz_f: dict[str, int] = {}
    total_f_per_col = 0
    for p in spec.float_arrays:
        arr = cp.ascontiguousarray(inputs[p.name].astype(fdtype, copy=False))
        in_f[p.name] = arr
        d_arr = d_inputs.get(p.name)
        if d_arr is None:
            din_f[p.name] = cp.zeros_like(arr)
        else:
            din_f[p.name] = cp.ascontiguousarray(d_arr.astype(fdtype, copy=False))
        s = _elem_per_col(arr, ncol)
        sz_f[p.name] = s
        total_f_per_col += s

    in_i: dict[str, cp.ndarray] = {}
    sz_i: dict[str, int] = {}
    total_i_per_col = 0
    for p in spec.int_arrays:
        arr = cp.ascontiguousarray(inputs[p.name].astype(cp.int32, copy=False))
        in_i[p.name] = arr
        s = _elem_per_col(arr, ncol)
        sz_i[p.name] = s
        total_i_per_col += s

    out_f: dict[str, cp.ndarray] = {}
    dout_f: dict[str, cp.ndarray] = {}
    for p in spec.rw_float_arrays:
        if return_primal:
            out_f[p.name] = cp.empty_like(in_f[p.name])
        dout_f[p.name] = cp.empty_like(in_f[p.name])

    # sizeof(DualMix) = 16 B (float + 4B pad + double); sizeof(Dual<double>) = 16 B
    dual_bytes = 16
    work_real = cp.empty(max(1, total_f_per_col * chunk_ncol * dual_bytes), dtype=cp.uint8)
    work_int = cp.empty(max(1, total_i_per_col * chunk_ncol), dtype=cp.int32)

    scalar_args = [_cast_scalar(scalars[p.name], p.kind, precision) for p in spec.core_scalars]

    for lo in range(0, ncol, chunk_ncol):
        cur_n = min(chunk_ncol, ncol - lo)
        grid = ((cur_n + tpb - 1) // tpb,)
        launch_args = []
        for p in spec.float_arrays:
            launch_args.extend([in_f[p.name], din_f[p.name], np.int32(sz_f[p.name])])
        for p in spec.rw_float_arrays:
            launch_args.extend([
                out_f[p.name] if return_primal else np.uint64(0),
                dout_f[p.name],
            ])
        for p in spec.int_arrays:
            launch_args.extend([in_i[p.name], np.int32(sz_i[p.name])])
        launch_args.extend(scalar_args)
        launch_args.extend([np.int32(lo), np.int32(cur_n), work_real, work_int])
        fn(grid, (tpb,), tuple(launch_args))

    if return_primal:
        return out_f, dout_f
    return dout_f


def ntiedtke_adj(
    kernel_name: str,
    inputs: dict[str, cp.ndarray],
    out_bars: dict[str, cp.ndarray],
    scalars: dict[str, Any],
    *,
    precision: str = "float32",
    chunk_ncol: int | None = None,
    max_nodes: int | None = None,
    return_stats: bool = False,
    return_primal: bool = False,
) -> dict[str, cp.ndarray] | tuple[Any, ...]:
    """Run exact GPU Reverse-Mode Adjoint (RevVar<T> + RevTape<T>) for `kernel_name`.

    Guarantees ``ovf == 0`` (automatically retries with larger tape capacity and
    smaller column chunk if needed, keeping VRAM < 2 GB).
    """
    spec = get_kernel_specs()[kernel_name]
    mod = get_kernel_module(kernel_name)
    suffix = "f64" if precision == "float64" else "f32"
    fdtype = cp.float64 if precision == "float64" else cp.float32
    fn = mod.get_function(f"{kernel_name}_adj_{suffix}")

    ncol = int(scalars["ncol"])
    def_chunk, def_nodes = _default_tape_cfg(kernel_name, precision)
    cur_chunk = min(ncol, chunk_ncol if chunk_ncol is not None else def_chunk)
    cur_max_nodes = max_nodes if max_nodes is not None else def_nodes
    tpb = 128

    in_f: dict[str, cp.ndarray] = {}
    sz_f: dict[str, int] = {}
    total_f_per_col = 0
    for p in spec.float_arrays:
        arr = cp.ascontiguousarray(inputs[p.name].astype(fdtype, copy=False))
        in_f[p.name] = arr
        s = _elem_per_col(arr, ncol)
        sz_f[p.name] = s
        total_f_per_col += s

    in_i: dict[str, cp.ndarray] = {}
    sz_i: dict[str, int] = {}
    total_i_per_col = 0
    for p in spec.int_arrays:
        arr = cp.ascontiguousarray(inputs[p.name].astype(cp.int32, copy=False))
        in_i[p.name] = arr
        s = _elem_per_col(arr, ncol)
        sz_i[p.name] = s
        total_i_per_col += s

    ob_f: dict[str, cp.ndarray | None] = {}
    for p in spec.rw_float_arrays:
        ob = out_bars.get(p.name)
        ob_f[p.name] = cp.ascontiguousarray(ob.astype(fdtype, copy=False)) if ob is not None else None

    scalar_args = [_cast_scalar(scalars[p.name], p.kind, precision) for p in spec.core_scalars]

    # sizeof(RevVar<double>) = 24 B; sizeof(RevVarMix) = 16 B (4+4+8)
    revvar_bytes = 24 if precision == "float64" else 16
    # Both f32 (RevVarMix) and f64 use RevTape<double>: TapeNode<double>=24 B, adj=8 B
    node_bytes = 24
    adj_bytes = 8

    for attempt in range(4):
        in_bars = {p.name: cp.zeros_like(in_f[p.name]) for p in spec.float_arrays}
        out_vals = {p.name: cp.empty_like(in_f[p.name]) for p in spec.rw_float_arrays} if return_primal else {}

        work_real = cp.empty(max(1, total_f_per_col * cur_chunk * revvar_bytes), dtype=cp.uint8)
        work_int = cp.empty(max(1, total_i_per_col * cur_chunk), dtype=cp.int32)
        tape_nodes = cp.empty(cur_chunk * cur_max_nodes * node_bytes, dtype=cp.uint8)
        tape_adj = cp.empty(cur_chunk * cur_max_nodes * adj_bytes, dtype=cp.uint8)
        ovf_flag = cp.zeros(1, dtype=cp.int32)
        max_top_out = cp.zeros(1, dtype=cp.int32)

        for lo in range(0, ncol, cur_chunk):
            cur_n = min(cur_chunk, ncol - lo)
            grid = ((cur_n + tpb - 1) // tpb,)
            launch_args = []
            for p in spec.float_arrays:
                launch_args.extend([in_f[p.name], in_bars[p.name], np.int32(sz_f[p.name])])
            for p in spec.rw_float_arrays:
                launch_args.extend([
                    ob_f[p.name] if ob_f[p.name] is not None else np.uint64(0),
                    out_vals[p.name] if return_primal else np.uint64(0),
                ])
            for p in spec.int_arrays:
                launch_args.extend([in_i[p.name], np.int32(sz_i[p.name])])
            launch_args.extend(scalar_args)
            launch_args.extend([
                np.int32(lo),
                np.int32(cur_n),
                work_real,
                work_int,
                tape_nodes,
                tape_adj,
                np.int32(cur_max_nodes),
                ovf_flag,
                max_top_out,
            ])
            fn(grid, (tpb,), tuple(launch_args))

        ovf = int(ovf_flag.get()[0])
        max_top = int(max_top_out.get()[0])
        if ovf == 0:
            stats = {
                "ovf": ovf,
                "max_top": max_top,
                "max_nodes": cur_max_nodes,
                "chunk_ncol": cur_chunk,
            }
            if return_primal and return_stats:
                return in_bars, out_vals, stats
            if return_primal:
                return in_bars, out_vals
            if return_stats:
                return in_bars, stats
            return in_bars

        # Free buffers and retry with 2x tape capacity, 0.5x chunk to keep VRAM capped
        del work_real, work_int, tape_nodes, tape_adj
        cp.get_default_memory_pool().free_all_blocks()
        cur_max_nodes *= 2
        cur_chunk = max(32, cur_chunk // 2)

    raise RuntimeError(
        f"RevTape overflow in {kernel_name} ({precision}) even at max_nodes={cur_max_nodes} (ovf={ovf})"
    )


# ---------------------------------------------------------------------------
# Phase 4 Live-Interpose Positional-Args Adapter (handles pointer aliasing!)
# ---------------------------------------------------------------------------
def ntiedtke_kernel_adj_by_args(
    kernel_name: str,
    raw_args: tuple[Any, ...],
    out_bars_by_idx: dict[int, cp.ndarray],
    *,
    precision: str = "float32",
) -> dict[int, cp.ndarray]:
    """Phase 4 live-interpose adapter.

    Takes the exact positional ``raw_args`` tuple passed to ``ntiedtke.cu::<kernel_name>``
    and a mapping ``{arg_idx: y_bar}`` for mutated float arrays, and returns
    ``{arg_idx: x_bar}`` for all float input arguments. If multiple positional
    arguments alias the same GPU buffer (e.g. ``qcf``/``pqc`` in
    ``ntiedtke_post_conversion``), gradients are summed per distinct pointer and
    placed on the first aliased index.
    """
    spec = get_kernel_specs()[kernel_name]
    inputs: dict[str, cp.ndarray] = {}
    scalars: dict[str, Any] = {}
    out_bars: dict[str, cp.ndarray] = {}
    for p in spec.params:
        if p.is_geom_tail:
            continue
        val = raw_args[p.idx]
        if p.kind in ("ro_f", "rw_f", "ro_i", "rw_i"):
            inputs[p.name] = val
            if p.kind == "rw_f" and p.idx in out_bars_by_idx:
                out_bars[p.name] = out_bars_by_idx[p.idx]
        else:
            scalars[p.name] = val

    in_bars_by_name = ntiedtke_adj(kernel_name, inputs, out_bars, scalars, precision=precision)

    # Map back to positional indices, accumulating any aliased device pointers
    ptr_to_first_idx: dict[int, int] = {}
    result: dict[int, cp.ndarray] = {}
    for p in spec.float_arrays:
        arr = raw_args[p.idx]
        ptr = int(arr.data.ptr)
        grad = in_bars_by_name[p.name]
        if ptr in ptr_to_first_idx:
            first = ptr_to_first_idx[ptr]
            result[first] = result[first] + grad
        else:
            ptr_to_first_idx[ptr] = p.idx
            result[p.idx] = grad
    return result


# ---------------------------------------------------------------------------
# Per-kernel named convenience wrappers for ALL 20 census kernels (+ midlevel)
# ---------------------------------------------------------------------------
def _make_kernel_fns(kname: str):
    def _fwd(inputs, scalars, **kw):
        return ntiedtke_fwd(kname, inputs, scalars, **kw)

    def _tlm(inputs, d_inputs, scalars, **kw):
        return ntiedtke_tlm(kname, inputs, d_inputs, scalars, **kw)

    def _adj(inputs, out_bars, scalars, **kw):
        return ntiedtke_adj(kname, inputs, out_bars, scalars, **kw)

    _fwd.__name__ = f"{kname}_fwd"
    _tlm.__name__ = f"{kname}_tlm"
    _adj.__name__ = f"{kname}_adj"
    return _fwd, _tlm, _adj


for _kname in NTIEDTKE_ALL_KERNELS:
    _f, _t, _a = _make_kernel_fns(_kname)
    globals()[f"{_kname}_fwd"] = _f
    globals()[f"{_kname}_tlm"] = _t
    globals()[f"{_kname}_adj"] = _a


__all__ = [
    "NTIEDTKE_CENSUS_KERNELS",
    "NTIEDTKE_ALL_KERNELS",
    "KernelParam",
    "KernelSpec",
    "get_kernel_specs",
    "get_kernel_source",
    "get_kernel_module",
    "ntiedtke_fwd",
    "ntiedtke_tlm",
    "ntiedtke_adj",
    "ntiedtke_kernel_adj_by_args",
] + [
    f"{k}_{s}" for k in NTIEDTKE_ALL_KERNELS for s in ("fwd", "tlm", "adj")
]
