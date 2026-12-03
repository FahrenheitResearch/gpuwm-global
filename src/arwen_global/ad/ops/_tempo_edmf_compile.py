# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Self-contained CUDA AD compilation helpers for the tempo_edmf physics suite.

All AD CUDA headers ship inside ``arwen_global/ad/kernels/tempo_edmf/``; zero external
packages or compiled tape libraries are required.  Every module compiles through NVRTC at the
engine's compile boundary (:func:`compile_cuda_module`).
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import tempfile

import cupy as cp

TEMPO_EDMF_KERNELS_DIR = pathlib.Path(__file__).resolve().parent.parent / "kernels" / "tempo_edmf"


def tempo_edmf_include_dir() -> pathlib.Path:
    """Directory containing the shipped AD headers (``ad_dual_rev.cuh``, etc.)."""
    if not (TEMPO_EDMF_KERNELS_DIR / "ad_dual_rev.cuh").is_file():
        raise FileNotFoundError(
            f"missing shipped AD header {TEMPO_EDMF_KERNELS_DIR / 'ad_dual_rev.cuh'}"
        )
    return TEMPO_EDMF_KERNELS_DIR


def gpuwm_kernels_dir() -> pathlib.Path:
    """Directory containing the installed ``gpuwm.core.kernels`` CUDA sources."""
    import gpuwm.core.kernels as gwk

    return pathlib.Path(gwk.__file__).resolve().parent


def cache_dir(subdir: str) -> pathlib.Path:
    """Writable per-user cache directory for compiled tempo_edmf AD cubins."""
    base = os.environ.get("ARWEN_GLOBAL_AD_CACHE", "").strip()
    if base:
        root = pathlib.Path(base)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        if xdg:
            root = pathlib.Path(xdg) / "arwen_global_ad"
        else:
            root = pathlib.Path(tempfile.gettempdir()) / "arwen_global_ad_cache"
    d = root / subdir
    d.mkdir(parents=True, exist_ok=True)
    return d


def gpu_arch() -> str:
    return f"sm_{cp.cuda.Device().compute_capability}"


#: gpuwm.numerics keeps a module's ``--fmad=false`` in fast numerics only when the module carries this marker (the
#: engine's own derivative modules do: gpuwm/ad/regional/families). Without it the compile boundary drops the
#: request in a default (fast) process and NVRTC contracts multiply-adds in each module on its own, so a tangent
#: (ADual) and its reverse (ARev) -- two modules of different code -- evaluate different float32 primals and
#: linearise about them: their dot test then misses wherever a column sits near one of the scheme's branches
#: (TEMPO's at T42: 9.0e-4 against the float64 rule).
AD_NO_CONTRACTION = "-DGPUWM_AD_NO_CONTRACTION=1"


def compile_cuda_module(
    stem: str,
    source: str,
    *,
    subdir: str = "tempo_edmf",
    extra_flags: tuple[str, ...] = ("--fmad=false",),
    extra_includes: tuple[pathlib.Path, ...] = (),
    prefer_nvcc: bool = False,
    no_contraction: bool = False,
    keep_subnormals: bool = False,
):
    """Compile CUDA C++ AD source through NVRTC, at the engine's compile boundary.

    ``no_contraction``: no multiply-add contraction in either numerics mode (:data:`AD_NO_CONTRACTION`), for a
    family whose tangent and reverse are two modules of different code that must evaluate one primal.  Without it
    the module takes the boundary's choice, as the engine unit it is matched against does (in fast numerics a
    ``--fmad=false`` request is dropped).  ``keep_subnormals``: ``--ftz=false`` honoured, as the engine's land and
    shallow-convection units are compiled (``cp.RawModule`` appends ``-ftz=true`` after any caller option, and
    the last one wins); otherwise subnormals flush, as every ``cp.RawModule`` unit does.

    ``prefer_nvcc`` is accepted and has no effect: an ``nvcc`` binary bypassed the boundary (its cubins kept
    ``--fmad=false`` in fast numerics and kept subnormals), so the same release computed another derivative on a
    machine that had one.
    """
    del prefer_nvcc
    inc_dirs = (tempo_edmf_include_dir(), *extra_includes)
    nvrtc_opts: list[str] = ["-std=c++17"]
    for fl in extra_flags:
        if fl in ("--fmad=false", "-fmad=false"):
            nvrtc_opts.append("--fmad=false")
        elif fl in ("--fmad=true", "-fmad=true"):
            nvrtc_opts.append("--fmad=true")
        elif fl in ("--ftz=false", "-ftz=false"):
            nvrtc_opts.append("--ftz=false")
        elif fl in ("--ftz=true", "-ftz=true"):
            nvrtc_opts.append("--ftz=true")
        elif fl.startswith("-D"):
            nvrtc_opts.append(fl)
    if no_contraction:
        nvrtc_opts = [o for o in nvrtc_opts if o != "--fmad=true"]
        nvrtc_opts += [o for o in ("--fmad=false", AD_NO_CONTRACTION) if o not in nvrtc_opts]
    for d in inc_dirs:
        nvrtc_opts.append(f"-I{d}")
    if keep_subnormals:
        opts = tuple(o for o in nvrtc_opts if not o.startswith("--ftz")) + ("--ftz=false",)
        return _compile_keeping_subnormals(stem, source, opts, subdir, inc_dirs)
    mod = cp.RawModule(code=source, options=tuple(nvrtc_opts))
    mod.compile()
    return mod


class _DirectModule:
    """A module loaded from a direct NVRTC image: the ``get_function`` / ``get_global`` of ``cp.RawModule``."""

    def __init__(self, module):
        self.module = module

    def get_function(self, name):
        return self.module.get_function(name)

    def get_global(self, name):
        pointer = self.module.get_global_var(name)
        return cp.cuda.MemoryPointer(cp.cuda.UnownedMemory(pointer, 0, self.module), 0)


def _compile_keeping_subnormals(stem, source, options, subdir, inc_dirs):
    """NVRTC without the ``-ftz=true`` that ``cp.RawModule`` appends after any caller option (the last one wins),
    cached on disk by source, headers, options, architecture and NVRTC version."""
    from cupy.cuda import compiler, nvrtc

    arch = str(cp.cuda.Device().compute_capability)
    h = hashlib.sha256()
    h.update(f"{arch}|{nvrtc.getVersion()}|".encode("utf-8"))
    h.update("\n".join(options).encode("utf-8"))
    h.update(source.encode("utf-8"))
    for inc in inc_dirs:
        for hdr in sorted(inc.glob("*.cuh")):
            h.update(hdr.name.encode("utf-8"))
            h.update(hdr.read_bytes())
    path = cache_dir(subdir) / f"{stem}_sm{arch}_{h.hexdigest()[:16]}.img"
    if path.is_file():
        image = path.read_bytes()
    else:
        res = compiler.compile_using_nvrtc(source, options, arch, f"{stem}.cu")
        image = res[0] if isinstance(res, tuple) else res
        if isinstance(image, str):
            image = image.encode("utf-8")
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(image)
        os.replace(tmp, path)
    module = cp.cuda.function.Module()
    module.load(image)
    return _DirectModule(module)
