# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Tangent-linear and adjoint of the Noah land-surface kernel ``noah_column``.

The derivative source is generated from the package's own ``core/kernels/noah.cu`` (see
``arwen_global.ad.generated``).  Lookup tables, the land mask and the ice mask are held.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np

from arwen_global.core.kernels import get_kernel
from arwen_global.core.noah import _F2D, _F3D
from gpuwm.core.constants import CUDA_DEFINES

# Exact field order matching noah_column kernel arguments [2..55]
F2D_FIELDS: tuple[str, ...] = tuple(_F2D)
F3D_FIELDS: tuple[str, ...] = tuple(_F3D)
ALL_FLOAT_FIELDS: tuple[str, ...] = F2D_FIELDS + F3D_FIELDS  # 54 float fields
NUM_F2D = len(F2D_FIELDS)  # 50
NUM_F3D = len(F3D_FIELDS)  # 4
NUM_FLOAT_FIELDS = len(ALL_FLOAT_FIELDS)  # 54

# The 33 non-const (output / inout) float arrays in noah.cu
OUT_FLOAT_FIELDS: tuple[str, ...] = (
    "chs2",
    "tsk", "hfx", "qfx", "lh", "grdflx", "qsfc",
    "canwat", "snow", "snowc", "snowh",
    "albedo", "albbck", "emiss", "znt", "z0", "snotime", "lai",
    "smstav", "smstot",
    "sfcrunoff", "udrunoff", "acsnow", "acsnom", "snopcx", "potevp",
    "noahres", "reslin", "chklowq",
    "smois", "tslb", "sh2o", "smcrel",
)
OUT_FIELD_INDICES: tuple[int, ...] = tuple(
    ALL_FLOAT_FIELDS.index(name) for name in OUT_FLOAT_FIELDS
)
OUT_FIELD_SET: frozenset[str] = frozenset(OUT_FLOAT_FIELDS)

IN_ONLY_FLOAT_FIELDS: tuple[str, ...] = tuple(
    name for name in ALL_FLOAT_FIELDS if name not in OUT_FIELD_SET
)

# Fields whose derivative is non-trivial / smooth (all float fields except
# discrete land/ice masks xland, xice and unused dz8w1)
CONTINUOUS_FLOAT_FIELDS: tuple[str, ...] = tuple(
    name for name in ALL_FLOAT_FIELDS if name not in ("xland", "xice", "dz8w1")
)

import arwen_global as _ag_pkg
_NOAH_CU_PATH = Path(_ag_pkg.__file__).resolve().parent / "core" / "kernels" / "noah.cu"
_AD_HEADER_PATH = Path(__file__).resolve().parent.parent / "ad_rev_gpu.cuh"

_TPB = 64


@dataclass(frozen=True)
class NoahConfig:
    """Scalar launch configuration for ``noah_column`` (args 61..76)."""
    dt: float
    lucats: int
    slcats: int
    isurban: int
    isice: int
    xice_threshold: float
    itimestep: int
    frpcpn: int
    usemonalb: int
    rdlai2d: int
    opt_thcnd: int
    snow_age_refresh: int
    snow_age_swemx: float
    snow_albedo_rule: int
    ny: int
    nx: int

    @classmethod
    def from_meta(cls, meta: dict[str, Any]) -> "NoahConfig":
        a = meta["args"]
        return cls(
            dt=float(a[61]["value"]),
            lucats=int(a[62]["value"]),
            slcats=int(a[63]["value"]),
            isurban=int(a[64]["value"]),
            isice=int(a[65]["value"]),
            xice_threshold=float(a[66]["value"]),
            itimestep=int(a[67]["value"]),
            frpcpn=int(a[68]["value"]),
            usemonalb=int(a[69]["value"]),
            rdlai2d=int(a[70]["value"]),
            opt_thcnd=int(a[71]["value"]),
            snow_age_refresh=int(a[72]["value"]),
            snow_age_swemx=float(a[73]["value"]),
            snow_albedo_rule=int(a[74]["value"]),
            ny=int(a[75]["value"]),
            nx=int(a[76]["value"]),
        )


@dataclass(frozen=True)
class NoahStaticData:
    """Non-differentiated integer index maps and constant parameter tables."""
    ivgtyp: cp.ndarray   # (ny, nx) int32
    isltyp: cp.ndarray   # (ny, nx) int32
    ebal: cp.ndarray     # (ny, nx) int32
    vegtbl: cp.ndarray   # (lucats * 15,) float32
    soiltbl: cp.ndarray  # (slcats * 10,) float32
    genp: cp.ndarray     # (16,) float32
    dzs: cp.ndarray      # (4,) float32


def _extract_verbatim_noah_parts() -> tuple[str, str]:
    """Read the engine's own noah.cu and split into helpers + kernel body.

    Applies only minimal syntactic adaptations so the exact physics body
    compiles cleanly for ``real`` in ``{double, Dual<float>, Dual<double>,
    RevVar<float>, RevVar<double>}``.
    """
    src = _NOAH_CU_PATH.read_text(encoding="utf-8")
    marker = 'extern "C" __global__'
    pos = src.index(marker)
    helpers_src = src[:pos]
    kernel_src = src[pos:]

    brace_open = kernel_src.index("{")
    brace_close = kernel_src.rindex("}")
    body = kernel_src[brace_open + 1 : brace_close]

    # 1. Replace grid-stride indexing with thread-local single-column indexing
    old_idx = (
        "    int col = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    if (col >= ny * nx) return;\n"
        "    size_t idx = (size_t)col;\n"
        "    size_t plane = (size_t)ny * nx;"
    )
    new_idx = (
        "    size_t idx = 0;\n"
        "    size_t plane = 1;"
    )
    assert body.count(old_idx) == 1, "Expected exact thread-index block in noah.cu"
    body = body.replace(old_idx, new_idx, 1)

    # 2. Constant lookup table pointers stay Scalar* (not differentiated)
    old_tbl = (
        "    const real* sv = soiltbl + (size_t)(soiltyp - 1) * NSOILC;\n"
        "    const real* vv = vegtbl + (size_t)(vegtyp - 1) * NVEGC;"
    )
    new_tbl = (
        "    const Scalar* sv = soiltbl + (size_t)(soiltyp - 1) * NSOILC;\n"
        "    const Scalar* vv = vegtbl + (size_t)(vegtyp - 1) * NVEGC;"
    )
    assert body.count(old_tbl) == 1, "Expected exact table-pointer block in noah.cu"
    body = body.replace(old_tbl, new_tbl, 1)

    # 3. Replace explicit FP64 residual casts with active `real` type
    assert body.count("double reslin;") == 1
    assert body.count("double t1d = (double)t1;") == 1
    body = body.replace("double reslin;", "real reslin;", 1)
    body = body.replace("double t1d = (double)t1;", "real t1d = t1;", 1)
    body = body.replace("(double)", "")
    body = body.replace("noahres_a[idx] = (real)(", "noahres_a[idx] = (")
    body = body.replace("reslin_a[idx] = (real)reslin;", "reslin_a[idx] = reslin;")

    # Sanity: no remaining raw `double` tokens in body
    assert "double" not in body, "Unexpected `double` remaining in noah.cu body"
    return helpers_src, body


def _build_body_signature() -> str:
    """Parameter list of noah_column_body matching noah.cu exact arg names."""
    params = [
        "const int* ivgtyp",
        "const int* isltyp",
    ]
    for name in F2D_FIELDS:
        if name in OUT_FIELD_SET:
            params.append(f"real* {name}_a")
        else:
            params.append(f"const real* {name}_a")
    for name in F3D_FIELDS:
        params.append(f"real* {name}_a")
    params += [
        "int* ebal_a",
        "const Scalar* __restrict__ vegtbl",
        "const Scalar* __restrict__ soiltbl",
        "const Scalar* __restrict__ genp",
        "const Scalar* __restrict__ dzs",
        "Scalar dt", "int lucats", "int slcats", "int isurban",
        "int isice", "Scalar xice_threshold", "int itimestep", "int frpcpn",
        "int usemonalb", "int rdlai2d", "int opt_thcnd",
        "int snow_age_refresh", "Scalar snow_age_swemx",
        "int snow_albedo_rule",
        "int ny", "int nx",
    ]
    return ",\n    ".join(params)


def _build_body_call_args() -> str:
    """Arguments passing thread-local buffers v2d[50] & v3d[4][4] into noah_column_body."""
    args = ["&ivg", "&isl"]
    for i in range(NUM_F2D):
        args.append(f"&v2d[{i}]")
    for j in range(NUM_F3D):
        args.append(f"v3d[{j}]")
    args += [
        "&eb",
        "vegtbl", "soiltbl", "genp", "dzs",
        "dt", "lucats", "slcats", "isurban",
        "isice", "xice_threshold", "itimestep", "frpcpn",
        "usemonalb", "rdlai2d", "opt_thcnd",
        "snow_age_refresh", "snow_age_swemx",
        "snow_albedo_rule",
        "ny", "nx",
    ]
    return ", ".join(args)


def _cuda_defines_header() -> str:
    return "\n".join(f"#define {k} {float(v)!r}f" for k, v in CUDA_DEFINES.items()) + "\n"


def _build_ad_module_source(mode: str, scalar_t: str) -> str:
    """Assemble CUDA source for ``mode`` in {'fwd', 'tlm', 'adj'} and ``scalar_t`` in {'float', 'double'}."""
    ad_hdr = _AD_HEADER_PATH.read_text(encoding="utf-8")
    # Keep tape push helpers out-of-line (pure scalar args -> zero struct-ABI issues,
    # eliminates NVRTC/PTXAS CFG blowup on large kernels like 1,579-line noah.cu)
    ad_hdr = ad_hdr.replace(
        "__device__ __forceinline__ int push_leaf()",
        "__device__ __noinline__ int push_leaf()",
    ).replace(
        "__device__ __forceinline__ int push_unary(",
        "__device__ __noinline__ int push_unary(",
    ).replace(
        "__device__ __forceinline__ int push_binary(",
        "__device__ __noinline__ int push_binary(",
    )
    helpers_src, body_src = _extract_verbatim_noah_parts()

    if mode == "fwd":
        real_typedef = f"using real = {scalar_t};"
    elif mode == "tlm":
        real_typedef = f"using real = ad::Dual<{scalar_t}>;"
    elif mode == "adj":
        real_typedef = f"using real = ad::RevVar<{scalar_t}>;"
    else:
        raise ValueError(f"Unknown mode: {mode}")

    extra_scalar_overloads = """
namespace ad {
__device__ __forceinline__ double ad_fmax(double a, float b) { return fmax(a, (double)b); }
__device__ __forceinline__ double ad_fmax(float a, double b) { return fmax((double)a, b); }
__device__ __forceinline__ double ad_fmin(double a, float b) { return fmin(a, (double)b); }
__device__ __forceinline__ double ad_fmin(float a, double b) { return fmin((double)a, b); }
__device__ __forceinline__ double ad_pow(double a, float b)  { return pow(a, (double)b); }
__device__ __forceinline__ double ad_pow(float a, double b)  { return pow((double)a, b); }
}
"""

    body_sig = _build_body_signature()
    body_call = _build_body_call_args()
    out_idx_init = ", ".join(str(i) for i in OUT_FIELD_INDICES)

    preamble = (
        _cuda_defines_header()
        + ad_hdr
        + "\n"
        + extra_scalar_overloads
        + "\n#define AD_REDIRECT_MATH\n"
        + "#define sqrtf(x)         ad::ad_sqrt(x)\n"
        + "#define rsqrtf(x)        ad::ad_rsqrt(x)\n"
        + "#define cbrtf(x)         ad::ad_cbrt(x)\n"
        + "#define expf(x)          ad::ad_exp(x)\n"
        + "#define exp2f(x)         ad::ad_exp2(x)\n"
        + "#define expm1f(x)        ad::ad_expm1(x)\n"
        + "#define logf(x)          ad::ad_log(x)\n"
        + "#define log10f(x)        ad::ad_log10(x)\n"
        + "#define log2f(x)         ad::ad_log2(x)\n"
        + "#define log1pf(x)        ad::ad_log1p(x)\n"
        + "#define powf(x, y)       ad::ad_pow(x, y)\n"
        + "#define sinf(x)          ad::ad_sin(x)\n"
        + "#define cosf(x)          ad::ad_cos(x)\n"
        + "#define tanf(x)          ad::ad_tan(x)\n"
        + "#define asinf(x)         ad::ad_asin(x)\n"
        + "#define acosf(x)         ad::ad_acos(x)\n"
        + "#define atanf(x)         ad::ad_atan(x)\n"
        + "#define atan2f(y, x)     ad::ad_atan2(y, x)\n"
        + "#define sinhf(x)         ad::ad_sinh(x)\n"
        + "#define coshf(x)         ad::ad_cosh(x)\n"
        + "#define tanhf(x)         ad::ad_tanh(x)\n"
        + "#define erff(x)          ad::ad_erf(x)\n"
        + "#define erfcf(x)         ad::ad_erfc(x)\n"
        + "#define fabsf(x)         ad::ad_fabs(x)\n"
        + "#define fmaxf(x, y)      ad::ad_fmax(x, y)\n"
        + "#define fminf(x, y)      ad::ad_fmin(x, y)\n"
        + "#define floorf(x)        ad::ad_floor(x)\n"
        + "#define ceilf(x)         ad::ad_ceil(x)\n"
        + "#define truncf(x)        ad::ad_trunc(x)\n"
        + "#define roundf(x)        ad::ad_round(x)\n"
        + "#define fmaf(a, b, c)    ad::ad_fma(a, b, c)\n"
        + "#define copysignf(a, b)  ad::ad_copysign(a, b)\n"
        + f"using Scalar = {scalar_t};\n"
        + real_typedef + "\n"
        + helpers_src + "\n"
        + f"__device__ static void noah_column_body(\n    {body_sig})\n{{\n"
        + body_src
        + "\n}\n\n"
        + f"__device__ static constexpr int kOutIdx[{len(OUT_FIELD_INDICES)}] = {{ {out_idx_init} }};\n"
    )

    if mode == "fwd":
        entry = f"""
extern "C" __global__ void noah_column_fwd_{scalar_t}(
    const int* __restrict__ ivgtyp,
    const int* __restrict__ isltyp,
    const unsigned long long* __restrict__ in_ptrs,
    const unsigned long long* __restrict__ out_ptrs,
    int* __restrict__ ebal_out,
    const Scalar* __restrict__ vegtbl,
    const Scalar* __restrict__ soiltbl,
    const Scalar* __restrict__ genp,
    const Scalar* __restrict__ dzs,
    Scalar dt, int lucats, int slcats, int isurban,
    int isice, Scalar xice_threshold, int itimestep, int frpcpn,
    int usemonalb, int rdlai2d, int opt_thcnd,
    int snow_age_refresh, Scalar snow_age_swemx,
    int snow_albedo_rule,
    int ny, int nx)
{{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    size_t plane = (size_t)ny * (size_t)nx;
    if ((size_t)col >= plane) return;
    size_t idx = (size_t)col;

    int ivg = ivgtyp[idx];
    int isl = isltyp[idx];
    int eb = ebal_out ? ebal_out[idx] : 0;

    real v2d[{NUM_F2D}];
    real v3d[{NUM_F3D}][NSOIL];
    for (int f = 0; f < {NUM_F2D}; ++f) {{
        const Scalar* p = reinterpret_cast<const Scalar*>(in_ptrs[f]);
        v2d[f] = p ? p[idx] : (Scalar)0;
    }}
    for (int f = 0; f < {NUM_F3D}; ++f) {{
        const Scalar* p = reinterpret_cast<const Scalar*>(in_ptrs[{NUM_F2D} + f]);
        for (int k = 0; k < NSOIL; ++k) {{
            v3d[f][k] = p ? p[(size_t)k * plane + idx] : (Scalar)0;
        }}
    }}

    noah_column_body({body_call});

    if (ebal_out) ebal_out[idx] = eb;
    for (int oi = 0; oi < {len(OUT_FIELD_INDICES)}; ++oi) {{
        int f = kOutIdx[oi];
        Scalar* op = reinterpret_cast<Scalar*>(out_ptrs[oi]);
        if (!op) continue;
        if (f < {NUM_F2D}) {{
            op[idx] = v2d[f];
        }} else {{
            int f3 = f - {NUM_F2D};
            for (int k = 0; k < NSOIL; ++k) {{
                op[(size_t)k * plane + idx] = v3d[f3][k];
            }}
        }}
    }}
}}
"""
    elif mode == "tlm":
        entry = f"""
extern "C" __global__ void noah_column_tlm_{scalar_t}(
    const int* __restrict__ ivgtyp,
    const int* __restrict__ isltyp,
    const unsigned long long* __restrict__ in_ptrs,
    const unsigned long long* __restrict__ din_ptrs,
    const unsigned long long* __restrict__ dout_ptrs,
    const int* __restrict__ ebal_in,
    const Scalar* __restrict__ vegtbl,
    const Scalar* __restrict__ soiltbl,
    const Scalar* __restrict__ genp,
    const Scalar* __restrict__ dzs,
    Scalar dt, int lucats, int slcats, int isurban,
    int isice, Scalar xice_threshold, int itimestep, int frpcpn,
    int usemonalb, int rdlai2d, int opt_thcnd,
    int snow_age_refresh, Scalar snow_age_swemx,
    int snow_albedo_rule,
    int ny, int nx)
{{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    size_t plane = (size_t)ny * (size_t)nx;
    if ((size_t)col >= plane) return;
    size_t idx = (size_t)col;

    int ivg = ivgtyp[idx];
    int isl = isltyp[idx];
    int eb = ebal_in ? ebal_in[idx] : 0;

    real v2d[{NUM_F2D}];
    real v3d[{NUM_F3D}][NSOIL];
    for (int f = 0; f < {NUM_F2D}; ++f) {{
        const Scalar* p = reinterpret_cast<const Scalar*>(in_ptrs[f]);
        const Scalar* dp = reinterpret_cast<const Scalar*>(din_ptrs[f]);
        Scalar val = p ? p[idx] : (Scalar)0;
        Scalar dval = dp ? dp[idx] : (Scalar)0;
        v2d[f] = real(val, dval);
    }}
    for (int f = 0; f < {NUM_F3D}; ++f) {{
        const Scalar* p = reinterpret_cast<const Scalar*>(in_ptrs[{NUM_F2D} + f]);
        const Scalar* dp = reinterpret_cast<const Scalar*>(din_ptrs[{NUM_F2D} + f]);
        for (int k = 0; k < NSOIL; ++k) {{
            size_t off = (size_t)k * plane + idx;
            Scalar val = p ? p[off] : (Scalar)0;
            Scalar dval = dp ? dp[off] : (Scalar)0;
            v3d[f][k] = real(val, dval);
        }}
    }}

    noah_column_body({body_call});

    for (int oi = 0; oi < {len(OUT_FIELD_INDICES)}; ++oi) {{
        int f = kOutIdx[oi];
        Scalar* op = reinterpret_cast<Scalar*>(dout_ptrs[oi]);
        if (!op) continue;
        if (f < {NUM_F2D}) {{
            op[idx] = v2d[f].d;
        }} else {{
            int f3 = f - {NUM_F2D};
            for (int k = 0; k < NSOIL; ++k) {{
                op[(size_t)k * plane + idx] = v3d[f3][k].d;
            }}
        }}
    }}
}}
"""
    else:  # adj
        entry = f"""
extern "C" __global__ void noah_column_adj_{scalar_t}(
    const int* __restrict__ ivgtyp,
    const int* __restrict__ isltyp,
    const unsigned long long* __restrict__ in_ptrs,
    const unsigned long long* __restrict__ out_bar_ptrs,
    const unsigned long long* __restrict__ in_bar_ptrs,
    const int* __restrict__ ebal_in,
    const Scalar* __restrict__ vegtbl,
    const Scalar* __restrict__ soiltbl,
    const Scalar* __restrict__ genp,
    const Scalar* __restrict__ dzs,
    Scalar dt, int lucats, int slcats, int isurban,
    int isice, Scalar xice_threshold, int itimestep, int frpcpn,
    int usemonalb, int rdlai2d, int opt_thcnd,
    int snow_age_refresh, Scalar snow_age_swemx,
    int snow_albedo_rule,
    int ny, int nx,
    int col_start, int col_count,
    ad::TapeNode<Scalar>* __restrict__ base_nodes,
    Scalar* __restrict__ base_adj,
    int max_nodes,
    int* __restrict__ ovf_flag,
    int* __restrict__ max_top_out)
{{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= col_count) return;
    int col = col_start + tid;
    size_t plane = (size_t)ny * (size_t)nx;
    if ((size_t)col >= plane) return;
    size_t idx = (size_t)col;

    ad::RevTape<Scalar> tape;
    tape.init(base_nodes, base_adj, max_nodes, (long long)tid, ovf_flag);

    int ivg = ivgtyp[idx];
    int isl = isltyp[idx];
    int eb = ebal_in ? ebal_in[idx] : 0;

    real v2d[{NUM_F2D}];
    int in_idx_2d[{NUM_F2D}];
    real v3d[{NUM_F3D}][NSOIL];
    int in_idx_3d[{NUM_F3D}][NSOIL];

    for (int f = 0; f < {NUM_F2D}; ++f) {{
        const Scalar* p = reinterpret_cast<const Scalar*>(in_ptrs[f]);
        Scalar val = p ? p[idx] : (Scalar)0;
        if (in_bar_ptrs[f] != 0ULL) {{
            v2d[f] = real::input(tape, val);
            in_idx_2d[f] = v2d[f].idx;
        }} else {{
            v2d[f] = real(val);
            in_idx_2d[f] = -1;
        }}
    }}
    for (int f = 0; f < {NUM_F3D}; ++f) {{
        const Scalar* p = reinterpret_cast<const Scalar*>(in_ptrs[{NUM_F2D} + f]);
        bool active = (in_bar_ptrs[{NUM_F2D} + f] != 0ULL);
        for (int k = 0; k < NSOIL; ++k) {{
            size_t off = (size_t)k * plane + idx;
            Scalar val = p ? p[off] : (Scalar)0;
            if (active) {{
                v3d[f][k] = real::input(tape, val);
                in_idx_3d[f][k] = v3d[f][k].idx;
            }} else {{
                v3d[f][k] = real(val);
                in_idx_3d[f][k] = -1;
            }}
        }}
    }}

    noah_column_body({body_call});

    if (max_top_out) atomicMax(max_top_out, tape.top);

    tape.zero_adj();
    for (int oi = 0; oi < {len(OUT_FIELD_INDICES)}; ++oi) {{
        const Scalar* bp = reinterpret_cast<const Scalar*>(out_bar_ptrs[oi]);
        if (!bp) continue;
        int f = kOutIdx[oi];
        if (f < {NUM_F2D}) {{
            tape.seed_idx(v2d[f].idx, bp[idx]);
        }} else {{
            int f3 = f - {NUM_F2D};
            for (int k = 0; k < NSOIL; ++k) {{
                tape.seed_idx(v3d[f3][k].idx, bp[(size_t)k * plane + idx]);
            }}
        }}
    }}

    tape.reverse();

    for (int f = 0; f < {NUM_F2D}; ++f) {{
        Scalar* gp = reinterpret_cast<Scalar*>(in_bar_ptrs[f]);
        if (gp) gp[idx] = tape.grad_idx(in_idx_2d[f]);
    }}
    for (int f = 0; f < {NUM_F3D}; ++f) {{
        Scalar* gp = reinterpret_cast<Scalar*>(in_bar_ptrs[{NUM_F2D} + f]);
        if (!gp) continue;
        for (int k = 0; k < NSOIL; ++k) {{
            gp[(size_t)k * plane + idx] = tape.grad_idx(in_idx_3d[f][k]);
        }}
    }}
}}
"""
    return preamble + entry


#: the CUDA per-thread stack the derivative kernels' __noinline__ RevVar<double> helpers need
_NOAH_STACK_BYTES = 32768


@contextmanager
def _noah_stack():
    """The per-thread stack the Noah derivative kernels need, for their launches only.

    THE BREAKAGE THIS PREVENTS.  The limit used to be raised once and left there.  The driver keeps
    that stack for every resident thread of the card (32 KB each: about 4.5 GB on an RTX 4090, more
    on an RTX 5090), outside CuPy's pool, for the rest of the process, so every adjoint process
    held several GB of card it did not use (a T42 lease with a 6.5 GB pool measured 11.4 GB).  The
    limit is now raised around the launches and put back after them.
    """
    lim = cp.cuda.runtime.cudaLimitStackSize
    try:
        cur = int(cp.cuda.runtime.deviceGetLimit(lim))
    except Exception:  # pragma: no cover - no limit query on this runtime
        yield
        return
    if cur >= _NOAH_STACK_BYTES:
        yield
        return
    try:
        cp.cuda.runtime.deviceSetLimit(lim, _NOAH_STACK_BYTES)
    except cp.cuda.runtime.CUDARuntimeError:
        # the stack needs free card memory, and CuPy's pool may be holding it as cached blocks
        # (T127 on a 16 GB RTX 5070 Ti: the second gradient of a process stopped here)
        cp.get_default_memory_pool().free_all_blocks()
        cp.cuda.runtime.deviceSetLimit(lim, _NOAH_STACK_BYTES)
    try:
        yield
    finally:
        cp.cuda.Stream.null.synchronize()     # the launches finish before their stack goes
        cp.cuda.runtime.deviceSetLimit(lim, cur)


def _launch_wide(kern, grid, block, args) -> None:
    """Launch a Noah derivative kernel with the stack it needs (:func:`_noah_stack`)."""
    with _noah_stack():
        kern(grid, block, args)


@lru_cache(maxsize=None)
def _get_ad_kernel(mode: str, scalar_t: str):
    from .. import generated
    src = generated.source("noah", f"{mode}-{scalar_t}")
    mod = cp.RawModule(code=src, options=("-std=c++17",))
    mod.compile()
    return mod.get_function(f"noah_column_{mode}_{scalar_t}")


def _ptr_table(arrays: list[cp.ndarray | None]) -> cp.ndarray:
    ptrs = [0 if a is None else int(a.data.ptr) for a in arrays]
    return cp.asarray(np.array(ptrs, dtype=np.uint64))


def _ensure_contig(arr: cp.ndarray | None, dtype) -> cp.ndarray | None:
    if arr is None:
        return None
    if arr.dtype != dtype:
        arr = arr.astype(dtype)
    return cp.ascontiguousarray(arr)


def _cast_tables(static: NoahStaticData, dtype) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    return (
        _ensure_contig(static.vegtbl, dtype),
        _ensure_contig(static.soiltbl, dtype),
        _ensure_contig(static.genp, dtype),
        _ensure_contig(static.dzs, dtype),
    )


def _infer_dtype(inputs: dict[str, cp.ndarray], dtype=None):
    if dtype is not None:
        return np.dtype(dtype)
    for k in ALL_FLOAT_FIELDS:
        if k in inputs and inputs[k] is not None:
            return np.dtype(inputs[k].dtype)
    return np.dtype(np.float32)


def noah_column_fwd(
    inputs: dict[str, cp.ndarray],
    *,
    static: NoahStaticData,
    cfg: NoahConfig,
    return_ebal: bool = False,
) -> dict[str, cp.ndarray]:
    """Run literal UNMODIFIED ``noah_column`` CUDA kernel (FP32) without mutating ``inputs``.

    Returns dict of all 33 ``OUT_FLOAT_FIELDS`` (plus ``"ebal"`` if ``return_ebal=True``).
    Guarantees 0 differing forward bits (Gate 1).
    """
    kern = get_kernel("noah", "noah_column")
    work: dict[str, cp.ndarray] = {}
    for name in ALL_FLOAT_FIELDS:
        arr = _ensure_contig(inputs[name], np.float32)
        work[name] = arr.copy() if name in OUT_FIELD_SET else arr
    ebal = cp.ascontiguousarray(static.ebal, dtype=cp.int32).copy()

    args = [
        cp.ascontiguousarray(static.ivgtyp, dtype=cp.int32),
        cp.ascontiguousarray(static.isltyp, dtype=cp.int32),
    ]
    for name in F2D_FIELDS:
        args.append(work[name])
    for name in F3D_FIELDS:
        args.append(work[name])
    args.append(ebal)
    vegtbl, soiltbl, genp, dzs = _cast_tables(static, np.float32)
    args += [
        vegtbl, soiltbl, genp, dzs,
        np.float32(cfg.dt), np.int32(cfg.lucats), np.int32(cfg.slcats),
        np.int32(cfg.isurban), np.int32(cfg.isice), np.float32(cfg.xice_threshold),
        np.int32(cfg.itimestep), np.int32(cfg.frpcpn), np.int32(cfg.usemonalb),
        np.int32(cfg.rdlai2d), np.int32(cfg.opt_thcnd),
        np.int32(cfg.snow_age_refresh), np.float32(cfg.snow_age_swemx),
        np.int32(cfg.snow_albedo_rule),
        np.int32(cfg.ny), np.int32(cfg.nx),
    ]
    blocks = (cfg.ny * cfg.nx + _TPB - 1) // _TPB
    kern((blocks,), (_TPB,), tuple(args))

    out = {name: work[name] for name in OUT_FLOAT_FIELDS}
    if return_ebal:
        out["ebal"] = ebal
    return out


def noah_column_fwd_fp64(
    inputs: dict[str, cp.ndarray],
    *,
    static: NoahStaticData,
    cfg: NoahConfig,
) -> dict[str, cp.ndarray]:
    """Run exact verbatim ``noah_column`` in FP64 (for FP64 FD reference)."""
    kern = _get_ad_kernel("fwd", "double")
    ny, nx = cfg.ny, cfg.nx
    in_arrs = [_ensure_contig(inputs[k], np.float64) for k in ALL_FLOAT_FIELDS]
    out_dict: dict[str, cp.ndarray] = {}
    out_arrs = []
    for name in OUT_FLOAT_FIELDS:
        shape = (4, ny, nx) if name in F3D_FIELDS else (ny, nx)
        a = cp.empty(shape, dtype=cp.float64)
        out_dict[name] = a
        out_arrs.append(a)
    ebal_out = cp.ascontiguousarray(static.ebal, dtype=cp.int32).copy()
    vegtbl, soiltbl, genp, dzs = _cast_tables(static, np.float64)

    blocks = (ny * nx + _TPB - 1) // _TPB
    _launch_wide(kern, (blocks,), (_TPB,), (
        cp.ascontiguousarray(static.ivgtyp, dtype=cp.int32),
        cp.ascontiguousarray(static.isltyp, dtype=cp.int32),
        _ptr_table(in_arrs),
        _ptr_table(out_arrs),
        ebal_out,
        vegtbl, soiltbl, genp, dzs,
        np.float64(cfg.dt), np.int32(cfg.lucats), np.int32(cfg.slcats),
        np.int32(cfg.isurban), np.int32(cfg.isice), np.float64(cfg.xice_threshold),
        np.int32(cfg.itimestep), np.int32(cfg.frpcpn), np.int32(cfg.usemonalb),
        np.int32(cfg.rdlai2d), np.int32(cfg.opt_thcnd),
        np.int32(cfg.snow_age_refresh), np.float64(cfg.snow_age_swemx),
        np.int32(cfg.snow_albedo_rule),
        np.int32(ny), np.int32(nx),
    ))
    return out_dict


def noah_column_tlm(
    inputs: dict[str, cp.ndarray],
    tangents: dict[str, cp.ndarray],
    *,
    static: NoahStaticData,
    cfg: NoahConfig,
    dtype=None,
) -> dict[str, cp.ndarray]:
    """Forward-mode Tangent Linear Model (``ad::Dual<T>``) of ``noah_column``."""
    dt_np = _infer_dtype(inputs, dtype)
    scalar_t = "double" if dt_np == np.float64 else "float"
    scalar_ctor = np.float64 if scalar_t == "double" else np.float32
    kern = _get_ad_kernel("tlm", scalar_t)
    ny, nx = cfg.ny, cfg.nx

    in_arrs = [_ensure_contig(inputs[k], dt_np) for k in ALL_FLOAT_FIELDS]
    din_arrs = [_ensure_contig(tangents.get(k), dt_np) for k in ALL_FLOAT_FIELDS]
    dout_dict: dict[str, cp.ndarray] = {}
    dout_arrs = []
    for name in OUT_FLOAT_FIELDS:
        shape = (4, ny, nx) if name in F3D_FIELDS else (ny, nx)
        a = cp.empty(shape, dtype=dt_np)
        dout_dict[name] = a
        dout_arrs.append(a)

    vegtbl, soiltbl, genp, dzs = _cast_tables(static, dt_np)
    blocks = (ny * nx + _TPB - 1) // _TPB
    _launch_wide(kern, (blocks,), (_TPB,), (
        cp.ascontiguousarray(static.ivgtyp, dtype=cp.int32),
        cp.ascontiguousarray(static.isltyp, dtype=cp.int32),
        _ptr_table(in_arrs),
        _ptr_table(din_arrs),
        _ptr_table(dout_arrs),
        cp.ascontiguousarray(static.ebal, dtype=cp.int32),
        vegtbl, soiltbl, genp, dzs,
        scalar_ctor(cfg.dt), np.int32(cfg.lucats), np.int32(cfg.slcats),
        np.int32(cfg.isurban), np.int32(cfg.isice), scalar_ctor(cfg.xice_threshold),
        np.int32(cfg.itimestep), np.int32(cfg.frpcpn), np.int32(cfg.usemonalb),
        np.int32(cfg.rdlai2d), np.int32(cfg.opt_thcnd),
        np.int32(cfg.snow_age_refresh), scalar_ctor(cfg.snow_age_swemx),
        np.int32(cfg.snow_albedo_rule),
        np.int32(ny), np.int32(nx),
    ))
    return dout_dict


def noah_column_adj(
    inputs: dict[str, cp.ndarray],
    out_bars: dict[str, cp.ndarray],
    *,
    static: NoahStaticData,
    cfg: NoahConfig,
    active_inputs: list[str] | tuple[str, ...] | None = None,
    dtype=None,
    max_nodes: int = 8192,
    chunk_cols: int = 2048,
    return_stats: bool = False,
) -> dict[str, cp.ndarray] | tuple[dict[str, cp.ndarray], dict[str, int]]:
    """Reverse-mode Adjoint (``ad::RevVar<T>``) of ``noah_column``.

    Chunks columns in batches of ``chunk_cols`` to keep VRAM well under 1 GB
    and asserts ``ovf == 0`` (zero tape overflows).
    """
    dt_np = _infer_dtype(inputs, dtype)
    scalar_t = "double" if dt_np == np.float64 else "float"
    scalar_ctor = np.float64 if scalar_t == "double" else np.float32
    kern = _get_ad_kernel("adj", scalar_t)
    ny, nx = cfg.ny, cfg.nx
    total_cols = ny * nx

    req_inputs = set(ALL_FLOAT_FIELDS if active_inputs is None else active_inputs)
    in_arrs = [_ensure_contig(inputs[k], dt_np) for k in ALL_FLOAT_FIELDS]
    out_bar_arrs = [_ensure_contig(out_bars.get(k), dt_np) for k in OUT_FLOAT_FIELDS]

    in_bar_dict: dict[str, cp.ndarray] = {}
    in_bar_arrs: list[cp.ndarray | None] = []
    for name in ALL_FLOAT_FIELDS:
        if name in req_inputs:
            shape = (4, ny, nx) if name in F3D_FIELDS else (ny, nx)
            g = cp.zeros(shape, dtype=dt_np)
            in_bar_dict[name] = g
            in_bar_arrs.append(g)
        else:
            in_bar_arrs.append(None)

    in_ptrs = _ptr_table(in_arrs)
    out_bar_ptrs = _ptr_table(out_bar_arrs)
    in_bar_ptrs = _ptr_table(in_bar_arrs)
    vegtbl, soiltbl, genp, dzs = _cast_tables(static, dt_np)
    ivg_d = cp.ascontiguousarray(static.ivgtyp, dtype=cp.int32)
    isl_d = cp.ascontiguousarray(static.isltyp, dtype=cp.int32)
    ebal_d = cp.ascontiguousarray(static.ebal, dtype=cp.int32)

    batch = min(int(chunk_cols), total_cols)
    # sizeof(TapeNode<float>) = 16, sizeof(TapeNode<double>) = 24
    node_bytes = 24 if scalar_t == "double" else 16
    tape_nodes = cp.empty(batch * max_nodes * node_bytes, dtype=cp.uint8)
    tape_adj = cp.empty(batch * max_nodes, dtype=dt_np)
    ovf_flag = cp.zeros(1, dtype=cp.int32)
    max_top_dev = cp.zeros(1, dtype=cp.int32)

    for col_start in range(0, total_cols, batch):
        col_count = min(batch, total_cols - col_start)
        blocks = (col_count + _TPB - 1) // _TPB
        _launch_wide(kern, (blocks,), (_TPB,), (
            ivg_d, isl_d,
            in_ptrs, out_bar_ptrs, in_bar_ptrs,
            ebal_d,
            vegtbl, soiltbl, genp, dzs,
            scalar_ctor(cfg.dt), np.int32(cfg.lucats), np.int32(cfg.slcats),
            np.int32(cfg.isurban), np.int32(cfg.isice), scalar_ctor(cfg.xice_threshold),
            np.int32(cfg.itimestep), np.int32(cfg.frpcpn), np.int32(cfg.usemonalb),
            np.int32(cfg.rdlai2d), np.int32(cfg.opt_thcnd),
            np.int32(cfg.snow_age_refresh), scalar_ctor(cfg.snow_age_swemx),
            np.int32(cfg.snow_albedo_rule),
            np.int32(ny), np.int32(nx),
            np.int32(col_start), np.int32(col_count),
            tape_nodes, tape_adj, np.int32(max_nodes),
            ovf_flag, max_top_dev,
        ))

    ovf = int(ovf_flag.get()[0])
    max_top = int(max_top_dev.get()[0])
    if ovf != 0:
        raise RuntimeError(
            f"noah_column_adj tape overflow! ovf={ovf}, max_nodes={max_nodes}, max_top={max_top}. "
            "Increase max_nodes."
        )
    if return_stats:
        return in_bar_dict, {"ovf": ovf, "max_top": max_top, "max_nodes": max_nodes}
    return in_bar_dict


def load_captured_noah(
    npz_path: str | Path = "captures/kernel_noah_column.npz",
    meta_path: str | Path = "captures/kernel_noah_column.meta.json",
) -> tuple[dict[str, cp.ndarray], NoahStaticData, NoahConfig, dict[str, cp.ndarray]]:
    """Load real captured T42 L40 inputs, static tables, config, and recorded outputs."""
    import json

    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    cfg = NoahConfig.from_meta(meta)
    d = np.load(npz_path)

    static = NoahStaticData(
        ivgtyp=cp.asarray(d["in_0"], dtype=cp.int32),
        isltyp=cp.asarray(d["in_1"], dtype=cp.int32),
        ebal=cp.asarray(d["in_56"], dtype=cp.int32),
        vegtbl=cp.asarray(d["in_57"], dtype=cp.float32),
        soiltbl=cp.asarray(d["in_58"], dtype=cp.float32),
        genp=cp.asarray(d["in_59"], dtype=cp.float32),
        dzs=cp.asarray(d["in_60"], dtype=cp.float32),
    )

    inputs: dict[str, cp.ndarray] = {}
    for i, name in enumerate(ALL_FLOAT_FIELDS):
        inputs[name] = cp.asarray(d[f"in_{i + 2}"], dtype=cp.float32)

    captured_outputs: dict[str, cp.ndarray] = {}
    for i, name in enumerate(ALL_FLOAT_FIELDS):
        out_key = f"out_{i + 2}"
        if out_key in d.files:
            captured_outputs[name] = cp.asarray(d[out_key], dtype=cp.float32)
    return inputs, static, cfg, captured_outputs


def unpack_raw_launch_args(
    args: tuple,
) -> tuple[dict[str, cp.ndarray], NoahStaticData, NoahConfig]:
    """Unpack the exact 77-argument tuple of ``noah_column`` for Phase 4 live-interpose."""
    assert len(args) == 77, f"Expected 77 noah_column args, got {len(args)}"
    inputs = {name: args[i + 2] for i, name in enumerate(ALL_FLOAT_FIELDS)}
    static = NoahStaticData(
        ivgtyp=args[0],
        isltyp=args[1],
        ebal=args[56],
        vegtbl=args[57],
        soiltbl=args[58],
        genp=args[59],
        dzs=args[60],
    )
    cfg = NoahConfig(
        dt=float(args[61]),
        lucats=int(args[62]),
        slcats=int(args[63]),
        isurban=int(args[64]),
        isice=int(args[65]),
        xice_threshold=float(args[66]),
        itimestep=int(args[67]),
        frpcpn=int(args[68]),
        usemonalb=int(args[69]),
        rdlai2d=int(args[70]),
        opt_thcnd=int(args[71]),
        snow_age_refresh=int(args[72]),
        snow_age_swemx=float(args[73]),
        snow_albedo_rule=int(args[74]),
        ny=int(args[75]),
        nx=int(args[76]),
    )
    return inputs, static, cfg
