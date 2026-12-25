from __future__ import annotations
import re
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from gpuwm.core.constants import CUDA_DEFINES

_KDIR = Path(__file__).parent

# Every read of a .cu/.cuh in this directory is UTF-8, named explicitly.
#
# These sources are the input to nvrtc AND to the pinned hash the kernel
# manifest records (certify/kernel_manifest.py::record_module digests exactly
# the string module_source returns).  Path.read_text() with no encoding
# decodes with the host's locale, which is cp1252 on a stock Windows box, and
# cp1252 does not fail on a UTF-8 em dash -- it silently turns the three bytes
# into three characters.  acoustic.cu, advection.cu and coriolis_map.cu all
# carry U+2014 in comments, so the same checkout produced two different
# source_sha256 values depending on the host, with nothing raising to say so.
# The Thompson translation units happen to be pure ASCII today, which is luck,
# not a property anyone is maintaining.
_ENCODING = "utf-8"

# Explicit, closed allow-list of modules that receive an extra device header
# prepended between the preamble and their own source.  There is no #include
# path under cupy.RawModule, so this is how the six aerosol-aware Thompson
# (mp_physics=28) translation units share one set of __device__ helpers.
#
# The mechanism is deliberately inert for everything else: a module absent
# from this dict contributes the empty string and therefore assembles a
# BYTE-IDENTICAL source to what it assembled before this hook existed.  That
# is what keeps gpuwm/core/kernels/thompson.cu's compiled source string -- and
# so its PTX, register allocation and FP contraction -- unchanged by
# construction rather than by measurement.  tests/test_kernel_loader_inert.py
# proves it for every .cu file in this directory.
#
# This table must stay a literal name -> filenames mapping.  Do not give it
# filesystem probing, globbing, or any implicit fallback.
_EXTRA_HEADERS: dict[str, tuple[str, ...]] = {
    "thompson_aerosol_probe": ("thompson_aerosol_common.cuh",),
    "thompson_aerosol_state": ("thompson_aerosol_common.cuh",),
    "thompson_aerosol_sat": ("thompson_aerosol_common.cuh",),
    "thompson_aerosol_cold": ("thompson_aerosol_common.cuh",),
    "thompson_aerosol_warm": ("thompson_aerosol_common.cuh",),
    "thompson_aerosol_sed": ("thompson_aerosol_common.cuh",),
    # The LW solver derives the Planck sources itself instead of loading
    # what rrtmgp_planck_sources wrote; the helpers it needs live in a
    # header whose every FP op is pinned (HOWTO 13.6j).  rrtmgp_gas is
    # deliberately NOT listed -- it keeps its own helpers verbatim so its
    # assembled source and PTX stay byte-identical.
    "rrtmgp_rte": ("rrtmgp_planck_common.cuh",),
    # glibc 2.39's own float32 expf/logf/powf words, which every kernel
    # graded bitwise against a gfortran oracle must call instead of CUDA's
    # builtins.  gf.cu owned the only copy until New Tiedtke (cu_physics=16)
    # needed the same three functions; the alternative was a THIRD
    # transcription beside gf's gfk_* and noahmp_leaves.cu's r_log/r_exp/
    # r_pow.  Listing gf here costs it the by-construction inertness the
    # unlisted modules keep, so it is bought with a measurement instead:
    # the lift leaves all seven gf entry points at byte-identical
    # local_size_bytes/num_regs/const_size_bytes, and the gf parity suites
    # still grade at max_ulp 0.  See glibc_flt32.cuh's header.
    "gf": ("glibc_flt32.cuh",),
    # New Tiedtke: scale_fac reads log(dxref/dx), and glibc's logf is not
    # CUDA's.  Prep stage only so far; cumastrn will add exp and pow.
    "ntiedtke": ("glibc_flt32.cuh",),
}

#: Read-only view for tests and freeze receipts.
EXTRA_HEADERS = MappingProxyType(_EXTRA_HEADERS)


def _preamble() -> str:
    lines = [f"#define {k} {float(v)!r}f" for k, v in CUDA_DEFINES.items()]
    lines.append((_KDIR / "common.cuh").read_text(encoding=_ENCODING))
    return "\n".join(lines) + "\n"


def _extra_header_text(name: str) -> str:
    """Return the allow-listed headers for ``name``, or ``''`` for any other.

    The empty-string return for an unlisted module is the whole point: it
    makes the assembled source byte-identical to the pre-hook string.
    """
    return "".join((_KDIR / header).read_text(encoding=_ENCODING)
                   for header in _EXTRA_HEADERS.get(name, ()))


def module_source(name: str) -> str:
    """The exact source string :func:`load_module` hands to nvrtc."""
    return (_preamble() + _extra_header_text(name)
            + (_KDIR / f"{name}.cu").read_text(encoding=_ENCODING))


#: The compile options of a physics module under the experimental
#: ``ARWEN_GLOBAL_TURBO_PHYSICS`` part (arwen_global.turbo): the sources'
#: ``#ifdef ARWEN_GLOBAL_TURBO_PHYSICS`` branches (native binary32 in place
#: of the glibc-exact float32 routines and of four binary64 spots), and
#: :func:`_turbo_source` for the rest.  On by default since 0.5.4; with
#: ``ARWEN_GLOBAL_TURBO_PHYSICS=0`` the modules are compiled with the options
#: below, unchanged.
#:
#: NOT --use_fast_math.  Its intrinsic transcendentals (``__expf``,
#: ``__powf`` and the rest standing in for the library calls) shut Noah's
#: evaporation down: an afternoon hour over tropical land ended 8.6 K
#: warmer in the skin on average (14.5 K at most) with 276 W/m2 less latent
#: heat, and a T255 forecast's land surface ran warm and dry (+0.43 K skin,
#: +0.14 K 2 m temperature, -10 % convective rain over land at hour 6).
#: Its flush-to-zero, division and square-root options alone moved nothing.
TURBO_PHYSICS_OPTIONS = ("-std=c++17", "-DARWEN_GLOBAL_TURBO_PHYSICS=1")


#: Binary64 spots of three sources that have no ``#ifdef`` of their own, and their binary32 form in the part's build.
#: The files stay as they are: the adjoint's derivatives were generated from them and are refused when one changes.
_GF_WIDE = """        dhdt[k] = gfk_d2f_rn(
            DADD(DMUL(DMUL(GFS_CP_D, (double)rthblten[k]),
                      (double)pi_a[k]),
                 DMUL(GFS_XLV_D, (double)rqvblten[k])));
        omeg[k] = gfk_d2f_rn(
            DMUL(DMUL(-GFS_G_D, (double)rho[k]), (double)w[k]));
"""
_GF_NARROW = """        dhdt[k] = FADD(FMUL(FMUL((float)GFS_CP_D, rthblten[k]), pi_a[k]),
                       FMUL((float)GFS_XLV_D, rqvblten[k]));
        omeg[k] = FMUL(FMUL((float)-GFS_G_D, rho[k]), w[k]);
"""


def _turbo_source(name: str, source: str) -> str:
    """``source`` as the ``ARWEN_GLOBAL_TURBO_PHYSICS`` build compiles it."""
    if name == "noah":
        # the surface energy balance's residual, a diagnostic
        source, found = re.subn(r"\breslin = \(\(double\)[^;]*;", lambda m: m.group(0).replace("(double)", "(float)"), source)
        expected = 3
    elif name == "gf":
        found, expected = source.count(_GF_WIDE), 1
        source = source.replace(_GF_WIDE, _GF_NARROW)
    elif name == "rrtmgp_gas":
        # the ozone column rrtmgp.py hands over in binary32 under the part
        wide = "const double* __restrict__ o3,"
        found, expected = source.count(wide), 1
        source = source.replace(wide, "const float* __restrict__ o3,")
    else:
        return source
    if found != expected:
        raise RuntimeError(f"{name}.cu changed: {found} of its {expected} binary64 spots were found")
    return source


def _turbo_physics() -> bool:
    from ...turbo import enabled

    return enabled("physics")


def load_module(name: str):
    """The compiled module ``name``: the default build, or the experimental
    turbo build when ``ARWEN_GLOBAL_TURBO_PHYSICS`` is on (each cached)."""
    if _turbo_physics():
        return _load_module_turbo(name)
    return _load_module_default(name)


@lru_cache(maxsize=None)
def _load_module_default(name: str):
    import cupy as cp
    src = module_source(name)
    mod = cp.RawModule(code=src, options=("-std=c++17",), name_expressions=None)
    mod.compile()
    from gpuwm.certify.kernel_manifest import record_module
    record_module(f"{MODULE_KEY_ROOT}:{name}",
                  source=src, options=("-std=c++17",), module=mod)
    return mod


@lru_cache(maxsize=None)
def _load_module_turbo(name: str):
    import cupy as cp
    src = _turbo_source(name, module_source(name))
    mod = cp.RawModule(code=src, options=TURBO_PHYSICS_OPTIONS,
                       name_expressions=None)
    mod.compile()
    from gpuwm.certify.kernel_manifest import record_module
    record_module(f"{MODULE_KEY_ROOT}:{name}+turbo",
                  source=src, options=TURBO_PHYSICS_OPTIONS, module=mod)
    return mod


def _clear_load_module() -> None:
    _load_module_default.cache_clear()
    _load_module_turbo.cache_clear()


load_module.cache_clear = _clear_load_module
load_module.cache_info = _load_module_default.cache_info


def _int_defines_source(name: str, defines: tuple[tuple[str, int], ...]):
    """Validate an integer tier and assemble its source: ``(src, tier)``."""
    normalized = tuple((str(key), int(value)) for key, value in defines)
    if normalized != defines:
        raise TypeError("kernel integer defines must be canonical (str, int) pairs")
    for key, value in normalized:
        if re.fullmatch(r"[A-Z][A-Z0-9_]*", key) is None:
            raise ValueError(f"invalid CUDA preprocessor identifier {key!r}")
        if isinstance(value, bool) or value < 1:
            raise ValueError(
                f"CUDA integer define {key} must be a positive integer")
    prefix = "\n".join(f"#define {key} {value}" for key, value in normalized)
    src = module_source_int_defines(name, normalized, prefix=prefix)
    tier = ",".join(f"{key}={value}" for key, value in normalized)
    return src, tier


def load_module_int_defines(
        name: str, defines: tuple[tuple[str, int], ...]):
    """Compile one kernel source with a small, identity-bound integer tier.

    This keeps compile-time local-array bounds specialized without enlarging
    the common kernel.  Only uppercase C-preprocessor identifiers and positive
    integer values are accepted; callers cannot inject arbitrary source text.
    The experimental turbo build when ``ARWEN_GLOBAL_TURBO_PHYSICS`` is on.
    """
    if _turbo_physics():
        return _load_module_int_defines_turbo(name, defines)
    return _load_module_int_defines_default(name, defines)


@lru_cache(maxsize=None)
def _load_module_int_defines_default(
        name: str, defines: tuple[tuple[str, int], ...]):
    import cupy as cp

    src, tier = _int_defines_source(name, defines)
    mod = cp.RawModule(code=src, options=("-std=c++17",),
                       name_expressions=None)
    mod.compile()
    from gpuwm.certify.kernel_manifest import record_module
    record_module(f"{MODULE_KEY_ROOT}:{name}[{tier}]",
                  source=src, options=("-std=c++17",), module=mod)
    return mod


@lru_cache(maxsize=None)
def _load_module_int_defines_turbo(
        name: str, defines: tuple[tuple[str, int], ...]):
    import cupy as cp

    src, tier = _int_defines_source(name, defines)
    src = _turbo_source(name, src)
    mod = cp.RawModule(code=src, options=TURBO_PHYSICS_OPTIONS,
                       name_expressions=None)
    mod.compile()
    from gpuwm.certify.kernel_manifest import record_module
    record_module(f"{MODULE_KEY_ROOT}:{name}[{tier}]+turbo",
                  source=src, options=TURBO_PHYSICS_OPTIONS, module=mod)
    return mod


def _clear_load_module_int_defines() -> None:
    _load_module_int_defines_default.cache_clear()
    _load_module_int_defines_turbo.cache_clear()


load_module_int_defines.cache_clear = _clear_load_module_int_defines
load_module_int_defines.cache_info = _load_module_int_defines_default.cache_info


#: Manifest namespace for the translation units the loaders above compile.
#: Declared below them because the FTZ receipt pins their RawModule lines.
MODULE_KEY_ROOT = "gpuwm.core.kernels"


def module_source_int_defines(
        name: str, defines: tuple[tuple[str, int], ...],
        *, prefix: str | None = None) -> str:
    """The exact source :func:`load_module_int_defines` hands to nvrtc.

    The allow-listed header, when present, goes immediately after the
    preamble, exactly as in :func:`module_source`; for every module absent
    from ``_EXTRA_HEADERS`` the inserted text is empty and the string is
    byte-identical to the pre-hook assembly.
    """
    if prefix is None:
        prefix = "\n".join(f"#define {key} {value}" for key, value in defines)
    return (_preamble() + _extra_header_text(name) + prefix + "\n"
            + (_KDIR / f"{name}.cu").read_text(encoding=_ENCODING))


from ..launch_observer import observe as _observe  # noqa: E402


@lru_cache(maxsize=None)
def _get_kernel_keyed(name: str, func: str, turbo: bool):
    loader = _load_module_turbo if turbo else _load_module_default
    return loader(name).get_function(func)


def _get_kernel_cached(name: str, func: str):
    """The cached handle of the build in effect (default or turbo)."""
    return _get_kernel_keyed(name, func, _turbo_physics())


_get_kernel_cached.cache_clear = _get_kernel_keyed.cache_clear
_get_kernel_cached.cache_info = _get_kernel_keyed.cache_info


@lru_cache(maxsize=None)
def _get_kernel_int_defines_keyed(
        name: str, func: str, defines: tuple[tuple[str, int], ...],
        turbo: bool):
    loader = (_load_module_int_defines_turbo if turbo
              else _load_module_int_defines_default)
    return loader(name, defines).get_function(func)


def _get_kernel_int_defines_cached(
        name: str, func: str, defines: tuple[tuple[str, int], ...]):
    """The cached handle of the build in effect (default or turbo)."""
    return _get_kernel_int_defines_keyed(name, func, defines, _turbo_physics())


_get_kernel_int_defines_cached.cache_clear = _get_kernel_int_defines_keyed.cache_clear
_get_kernel_int_defines_cached.cache_info = _get_kernel_int_defines_keyed.cache_info


def get_kernel(name: str, func: str):
    """Return one stable CuPy function wrapper per raw-kernel symbol.

    With the launch-observer slot empty (the default) this is the cached
    handle itself; see :mod:`arwen_global.core.launch_observer`.
    """
    return _observe(name, func, _get_kernel_cached(name, func))


def get_kernel_int_defines(
        name: str, func: str, defines: tuple[tuple[str, int], ...]):
    """Return a cached kernel compiled with validated integer definitions."""
    return _observe(name, func, _get_kernel_int_defines_cached(name, func, defines))


get_kernel.cache_clear = _get_kernel_cached.cache_clear
get_kernel.cache_info = _get_kernel_cached.cache_info
get_kernel_int_defines.cache_clear = _get_kernel_int_defines_cached.cache_clear
get_kernel_int_defines.cache_info = _get_kernel_int_defines_cached.cache_info
