# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Tangent-linear and reverse-mode adjoint kernels for TEMPO v3.2.5 microphysics.

Uses the shipped float32-primal / float64-derivative CUDA kernels under
``arwen_global/ad/kernels/tempo_edmf/`` (``tempo325_tl.cu``, ``tempo325_ad.cu``).
Zero external packages or compiled tape libraries are required.
"""
from __future__ import annotations

from typing import Any

import cupy as cp
import numpy as np

from gpuwm.core.tempo_runtime import (
    COLUMN_DIAGS,
    STATE_FIELDS,
    SURFACE_DIAGS,
    TempoConfig,
    TempoRuntime,
    UPDATED_FIELDS,
)
from gpuwm.tempo_assets import ensure_tempo_tables

from ._tempo_edmf_compile import TEMPO_EDMF_KERNELS_DIR, compile_cuda_module

NFLD = 17
TEMPO_NZ_MAX = 45
TEMPO_NZP = TEMPO_NZ_MAX + 3
TEMPO_TILE = 32
UPDATED_WHICH = np.array([STATE_FIELDS.index(n) for n in UPDATED_FIELDS], dtype=np.int32)

MAX_TAPE_VRAM_BYTES = 6 * (1024 ** 3)
#: the derivative's TempoRuntime column workspace at most (the engine's default is 4 GiB). Columns are independent,
#: so the batch changes memory, never a word; at T127 on a 16 GB card the 4 GiB workspace did not fit beside the
#: window's forward (an allocation of 2,748,874,752 bytes refused at 14.4 GB allocated).
AD_TEMPO_WORK_BYTES = 1 << 30
DEFAULT_BATCH_AD = 1024
DEFAULT_MAX_NODES = 220_000

LAST_TEMPO_STATS: dict[str, Any] = {}
_CACHE: dict[str, Any] = {}


def clear_ad_buffers() -> None:
    """Release cached TEMPO AD tape scratch buffers to keep VRAM bounded."""
    for k in [kk for kk in list(_CACHE.keys()) if isinstance(kk, tuple) and kk[0] in ("ad", "tl", "un_work")]:
        del _CACHE[k]
    cp.get_default_memory_pool().free_all_blocks()


def _tempo_compile_flags() -> tuple[str, ...]:
    return (
        "--fmad=false",
        f"-DTEMPO_NZ_MAX={TEMPO_NZ_MAX}",
        "-DTEMPO_GEN=325",
        "-DTEMPO_FAST_FLOAT=1",
    )


#: The engine's TEMPO v3.2.5 sources that ``tempo325_tl.cu`` / ``tempo325_ad.cu`` were written from
#: (gpuwm 3.0.8: its closed collection limiters, the sedimentation cap and the absent arrays of flags
#: that are off), by sha256.  The derivative kernels are copies, not generated at run time, so an
#: engine whose TEMPO changed would be differentiated with another scheme's derivative; the adjoint
#: refuses that, naming the file.
TEMPO_ENGINE_PINS = {
    "tempo_column.cuh": "9eb6d429fda71a82bfaff2d5b625bbc4c13c19e1dd6cd43ff55f3ebc6ad6735c",
    "tempo_common.cuh": "aec028c87632271e2bc78d99157e33b7bc321154ad8c6de06e90f07aee20190a",
    "tempo_processes.cuh": "2659ebd9a4a4d9ee55edbcb157a2441e8a8efc10e3e77682388bfcbc38755a63",
    "tempo_cloud_ml.cuh": "c75d39049836b1709d178d149b5ff6d60de6f51d9e41f0b1635401598573656a",
    "tempo_diags.cuh": "01c9f43693cd3ed1b6c8c915d096ec1d478888f4c809065a61609e708a15c264",
}


def check_tempo_engine_pins() -> None:
    """Refuse the TEMPO derivative when the installed engine's TEMPO v3.2.5 sources differ from the pins."""
    import hashlib
    from pathlib import Path

    from gpuwm.core.tempo_runtime import kernel_dir

    from ..transcribed import StaleTranscription

    base = Path(kernel_dir("v3.2.5"))
    bad = sorted(name for name, want in TEMPO_ENGINE_PINS.items()
                 if hashlib.sha256((base / name).read_bytes()).hexdigest() != want)
    if bad:
        raise StaleTranscription(f"the TEMPO derivative (ad/kernels/tempo_edmf/tempo325_*.cu) was written from other "
                                 f"versions of the engine's {', '.join(bad)}; the tempo_edmf adjoint is refused until "
                                 "it is written again from the installed TEMPO")


def _get_modules() -> tuple[cp.RawModule, cp.RawModule, cp.RawModule]:
    if "mods" not in _CACHE:
        from gpuwm.core.tempo_fast import kernel_source
        from gpuwm.core.tempo_runtime import kernel_dir

        check_tempo_engine_pins()

        flags = _tempo_compile_flags()
        unmod_src = kernel_source(kernel_dir("v3.2.5"))
        tl_src = (TEMPO_EDMF_KERNELS_DIR / "tempo325_tl.cu").read_text(encoding="utf-8")
        ad_src = (TEMPO_EDMF_KERNELS_DIR / "tempo325_ad.cu").read_text(encoding="utf-8")

        # no contraction: the tangent (ADual) and the reverse (ARev) are two modules of different code, and the
        # unmodified column beside them is the reverse's forward reference
        mod_un = compile_cuda_module("tempo325_unmod", unmod_src, subdir="tempo325", extra_flags=flags,
                                     no_contraction=True)
        mod_tl = compile_cuda_module("tempo325_tl", tl_src, subdir="tempo325", extra_flags=flags, no_contraction=True)
        mod_ad = compile_cuda_module("tempo325_ad", ad_src, subdir="tempo325", extra_flags=flags, no_contraction=True)

        s_tl = cp.zeros(2, dtype=cp.int64)
        mod_tl.get_function("tempo_columns_tl_sizes")((1,), (1,), (s_tl,))
        s_ad = cp.zeros(3, dtype=cp.int64)
        mod_ad.get_function("tempo_columns_ad_sizes")((1,), (1,), (s_ad,))
        s_un = cp.zeros(4, dtype=cp.int64)
        mod_un.get_function("tempo_sizes")((1,), (1,), (s_un,))
        _CACHE["mods"] = (mod_un, mod_tl, mod_ad)
        _CACHE["sizes"] = {
            "tl_work": int(s_tl[0].item()),
            "tl_col": int(s_tl[1].item()),
            "ad_work": int(s_ad[0].item()),
            "ad_col": int(s_ad[1].item()),
            "ad_node": int(s_ad[2].item()),
            "un_work_per_col": int(s_un[0].item()),
            "un_col_per_col": int(s_un[1].item()),
        }
    return _CACHE["mods"]


def get_default_runtime() -> TempoRuntime:
    if "rt" not in _CACHE:
        _CACHE["rt"] = TempoRuntime(
            table_dir=ensure_tempo_tables(), hailaware=False, nz_max=TEMPO_NZ_MAX, fmad=True, version="v3.2.5",
            max_work_bytes=AD_TEMPO_WORK_BYTES,
        )
    return _CACHE["rt"]


def suite_tempo_config() -> TempoConfig:
    """Exact TempoConfig used by ``arwen_global.physics.native_runtime._tempo_microphysics_kernel``."""
    return TempoConfig(
        aerosolaware=False,
        hailaware=False,
        cloud_condensation=True,
        refl10cm=False,
        re_cloud=True,
        re_ice=True,
        re_snow=True,
        max_hail_diameter=False,
    )


def build_tempo_ctx(
    dt: float = 150.0,
    cfg: TempoConfig | None = None,
    first_call_main: int = 1,
    rt: TempoRuntime | None = None,
) -> np.ndarray:
    """Build exact TEMPO v3.2.5 TempoCtx structured scalar matching ``native_runtime``."""
    check_tempo_engine_pins()   # the context is the pinned engine's (its limiter flag included)
    if rt is None:
        rt = get_default_runtime()
    if cfg is None:
        cfg = suite_tempo_config()
    ctx = np.zeros(1, dtype=rt.ctx_dtype)
    ctx["global_dt"] = dt
    ctx["global_inverse_dt"] = 1.0 / dt
    ctx["aerosolaware_flag"] = int(cfg.aerosolaware)
    ctx["hailaware_flag"] = int(cfg.hailaware)
    ctx["semi_sedi_flag"] = int(cfg.semi_sedi)
    ctx["refl10cm_from_melting_flag"] = int(cfg.refl10cm_from_melting)
    ctx["cloud_condensation_flag"] = int(cfg.cloud_condensation)
    ctx["refl10cm_flag"] = int(cfg.refl10cm)
    ctx["re_cloud_flag"] = int(cfg.re_cloud)
    ctx["re_ice_flag"] = int(cfg.re_ice)
    ctx["re_snow_flag"] = int(cfg.re_snow)
    ctx["max_hail_diameter_flag"] = int(cfg.max_hail_diameter)
    ctx["first_call_main"] = int(first_call_main)
    ctx["hailhyperaware_flag"] = int(cfg.hailaware and cfg.hailhyperaware)
    ctx["diagnostic_aerosols_flag"] = 0
    ctx["rain_snow_closed_flag"] = rain_snow_closed_flag(cfg)
    return ctx


#: TempoCtx ``rain_snow_closed_flag`` per limiter, as the pinned ``tempo_column.cuh`` reads it (0 upstream, 1 the
#: closed collection limiters, 2 closed plus the re-closure pass); a change of its meaning moves that file's pin.
RAIN_SNOW_CLOSED_FLAG = {"upstream": 0, "closed": 1, "closed-reclosure": 2}


def rain_snow_closed_flag(cfg: TempoConfig) -> int:
    """The engine's TempoCtx ``rain_snow_closed_flag`` for ``cfg``: the limiter its ``TempoRuntime.step`` runs
    (``tempo_rain_snow_limiter``; unnamed, "closed" in fast numerics and "upstream" in strict)."""
    from gpuwm.core.tempo_runtime import rain_snow_limiter

    return RAIN_SNOW_CLOSED_FLAG[rain_snow_limiter(getattr(cfg, "rain_snow_limiter", None))]


def ntiles_for(ncol: int) -> int:
    return (ncol + TEMPO_TILE - 1) // TEMPO_TILE


def coltile_as_f32_4d(S: cp.ndarray, ncol: int) -> cp.ndarray:
    nt = ntiles_for(ncol)
    return cp.ascontiguousarray(S).view(cp.float32).reshape(nt, NFLD, TEMPO_NZP, TEMPO_TILE)


def make_ptr_table(arrays: list[cp.ndarray | None]) -> cp.ndarray:
    ptrs = [int(a.data.ptr) if a is not None else 0 for a in arrays]
    return cp.asarray(ptrs, dtype=cp.uint64)


def _get_tl_buffers(batch: int) -> tuple[cp.ndarray, cp.ndarray]:
    _get_modules()
    sz = _CACHE["sizes"]
    key = ("tl", batch)
    if key not in _CACHE:
        _CACHE[key] = (
            cp.zeros(batch * sz["tl_work"], dtype=cp.uint8),
            cp.zeros(batch * sz["tl_col"], dtype=cp.uint8),
        )
    return _CACHE[key]


def tape_budget_bytes() -> int:
    """The reverse's per-thread tapes take at most MAX_TAPE_VRAM_BYTES, and at most half of what the card has
    free (the device's free memory plus the pool's free blocks). Columns are independent, so the batch width
    changes memory, never a word. At T127 on one latitude band the suite's tape holds about 27 GB of a 32 GB
    card when TEMPO's reverse runs, and a fixed 6 GiB of TEMPO tapes ran it out of memory."""
    return int(min(MAX_TAPE_VRAM_BYTES, _card_free_bytes() // 2))


def _card_free_bytes() -> int:
    """What this process may still allocate: the device's free memory and the pool's free blocks, within the
    pool's limit when one is set (``CUPY_GPU_MEMORY_LIMIT`` or ``set_limit``)."""
    pool = cp.get_default_memory_pool()
    free, _total = cp.cuda.runtime.memGetInfo()
    avail = int(free) + int(pool.free_bytes())
    limit = int(pool.get_limit())
    if limit > 0:
        avail = min(avail, limit - int(pool.used_bytes()))
    return max(0, avail)


def _get_ad_buffers(
    batch: int, max_nodes: int
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    _get_modules()
    sz = _CACHE["sizes"]
    key = ("ad", batch, max_nodes)
    if key not in _CACHE:
        for k in [kk for kk in list(_CACHE.keys()) if isinstance(kk, tuple) and kk[0] == "ad"]:
            del _CACHE[k]
        cp.get_default_memory_pool().free_all_blocks()
        _CACHE[key] = (
            cp.zeros(batch * sz["ad_work"], dtype=cp.uint8),
            cp.zeros(batch * sz["ad_col"], dtype=cp.uint8),
            cp.empty(batch * max_nodes * sz["ad_node"], dtype=cp.uint8),
            cp.empty(batch * max_nodes, dtype=cp.float64),
            cp.zeros(1, dtype=cp.int32),
            cp.zeros(1, dtype=cp.uint32),
        )
    return _CACHE[key]


def _unmod_chunk_cols(ncol: int) -> int:
    """Columns per block of the unmodified TEMPO column kernel that the reverse re-runs: all of them when their
    workspace fits half the card's free memory, else whole tiles that do (at T127 on a 16 GB card the whole grid's
    2,748,874,752-byte workspace did not fit beside the window's tape)."""
    _get_modules()
    per_col = int(_CACHE["sizes"]["un_work_per_col"])
    fit = (_card_free_bytes() // 2) // max(per_col, 1)
    if fit >= ntiles_for(ncol) * TEMPO_TILE:
        return int(ncol)
    return max(TEMPO_TILE, (fit // TEMPO_TILE) * TEMPO_TILE)


def _get_unmod_work(ncol: int) -> cp.ndarray:
    _get_modules()
    sz = _CACHE["sizes"]
    nt = ntiles_for(ncol)
    nbytes = nt * TEMPO_TILE * sz["un_work_per_col"]
    w = cp.zeros(nbytes, dtype=cp.uint8)
    return w


def _extract_work_diags_unmod(W_unmod: cp.ndarray, nz: int, ncol: int) -> tuple[cp.ndarray, cp.ndarray]:
    mod_un, _, _ = _get_modules()
    nt = ntiles_for(ncol)
    S_zero = cp.zeros((nt, NFLD, TEMPO_NZP, TEMPO_TILE), dtype=cp.float32)
    pii_ones = cp.ones((nz, 1, ncol), dtype=cp.float32)
    which_empty = cp.zeros((1,), dtype=cp.int32)
    ptrs_empty = cp.zeros((1,), dtype=cp.uint64)
    sfc = cp.zeros((8, ncol), dtype=cp.float64)
    cd = cp.zeros((4, nz, ncol), dtype=cp.float64)
    grid = ((ncol + 63) // 64,)
    mod_un.get_function("tempo_unpack_adapter")(
        grid, (64,),
        (
            ptrs_empty, which_empty, np.int32(0),
            pii_ones, np.uint64(0), np.float64(60.0),
            np.int32(nz), np.int32(ncol), np.int32(0), np.int32(ncol),
            S_zero, W_unmod, sfc, cd,
        ),
    )
    return sfc, cd


# =============================================================================
# 1. tempo_pack_adapter
# =============================================================================
def tempo_pack_adapter_live_fwd(
    fields_17: list[cp.ndarray],
    pii: cp.ndarray,
    emission: cp.ndarray | None,
    dt: float,
    nz: int,
    nt: int,
    c0: int,
    n: int,
    use_ad_kernel: bool = False,
) -> cp.ndarray:
    mod_un, mod_tl, _ = _get_modules()
    f_arrs = [cp.ascontiguousarray(a, dtype=cp.float32) for a in fields_17]
    ptrs = make_ptr_table(f_arrs)
    pii_c = cp.ascontiguousarray(pii, dtype=cp.float32)
    em_arg = cp.ascontiguousarray(emission, dtype=cp.float32) if emission is not None else np.uint64(0)
    S_out = cp.zeros((ntiles_for(n), NFLD, TEMPO_NZP, TEMPO_TILE), dtype=cp.float32)
    grid = ((n + 63) // 64,)
    if not use_ad_kernel:
        mod_un.get_function("tempo_pack_adapter")(
            grid, (64,),
            (ptrs, pii_c, em_arg, np.float64(dt), np.int32(nz), np.int32(nt), np.int32(c0), np.int32(n), S_out),
        )
    else:
        mod_tl.get_function("tempo_pack_adapter_tl")(
            grid, (64,),
            (
                ptrs, np.uint64(0), pii_c, np.uint64(0), em_arg, np.uint64(0),
                np.float64(dt), np.int32(nz), np.int32(nt), np.int32(c0), np.int32(n),
                S_out, np.uint64(0),
            ),
        )
    return S_out


def tempo_pack_adapter_live_jvp(
    fields_17: list[cp.ndarray],
    dfields_17: list[cp.ndarray | None],
    pii: cp.ndarray,
    dpii: cp.ndarray | None,
    emission: cp.ndarray | None,
    demission: cp.ndarray | None,
    dt: float,
    nz: int,
    nt: int,
    c0: int,
    n: int,
) -> tuple[cp.ndarray, cp.ndarray]:
    _, mod_tl, _ = _get_modules()
    f_arrs = [cp.ascontiguousarray(a, dtype=cp.float32) for a in fields_17]
    df_arrs = [cp.ascontiguousarray(a, dtype=cp.float64) if a is not None else None for a in dfields_17]
    ptrs = make_ptr_table(f_arrs)
    dptrs = make_ptr_table(df_arrs)
    pii_c = cp.ascontiguousarray(pii, dtype=cp.float32)
    dpii_arg = cp.ascontiguousarray(dpii, dtype=cp.float64) if dpii is not None else np.uint64(0)
    em_arg = cp.ascontiguousarray(emission, dtype=cp.float32) if emission is not None else np.uint64(0)
    dem_arg = cp.ascontiguousarray(demission, dtype=cp.float64) if demission is not None else np.uint64(0)
    S_out = cp.zeros((ntiles_for(n), NFLD, TEMPO_NZP, TEMPO_TILE), dtype=cp.float32)
    dS_flat = cp.zeros((NFLD, nz, n), dtype=cp.float64)
    grid = ((n + 63) // 64,)
    mod_tl.get_function("tempo_pack_adapter_tl")(
        grid, (64,),
        (
            ptrs, dptrs, pii_c, dpii_arg, em_arg, dem_arg,
            np.float64(dt), np.int32(nz), np.int32(nt), np.int32(c0), np.int32(n),
            S_out, dS_flat,
        ),
    )
    return S_out, dS_flat


def tempo_pack_adapter_live_bwd(
    fields_17: list[cp.ndarray],
    pii: cp.ndarray,
    emission: cp.ndarray | None,
    dt: float,
    nz: int,
    nt: int,
    c0: int,
    n: int,
    gS_flat: cp.ndarray,
) -> tuple[list[cp.ndarray], cp.ndarray, cp.ndarray | None]:
    _, _, mod_ad = _get_modules()
    f_arrs = [cp.ascontiguousarray(a, dtype=cp.float32) for a in fields_17]
    gf_arrs = [cp.zeros(a.shape, dtype=cp.float64) for a in f_arrs]
    ptrs = make_ptr_table(f_arrs)
    gptrs = make_ptr_table(gf_arrs)
    pii_c = cp.ascontiguousarray(pii, dtype=cp.float32)
    gpii = cp.zeros(pii_c.shape, dtype=cp.float64)
    if emission is not None:
        em_arg = cp.ascontiguousarray(emission, dtype=cp.float32)
        gem = cp.zeros(em_arg.shape, dtype=cp.float64)
        gem_arg = gem
    else:
        em_arg = np.uint64(0)
        gem = None
        gem_arg = np.uint64(0)
    gS_c = cp.ascontiguousarray(gS_flat, dtype=cp.float64)
    grid = ((n + 63) // 64,)
    mod_ad.get_function("tempo_pack_adapter_ad")(
        grid, (64,),
        (
            ptrs, gptrs, pii_c, gpii, em_arg, gem_arg,
            np.float64(dt), np.int32(nz), np.int32(nt), np.int32(c0), np.int32(n),
            gS_c,
        ),
    )
    return gf_arrs, gpii, gem


# =============================================================================
# 2. tempo_columns
# =============================================================================
def tempo_columns_live_fwd(
    S_in: cp.ndarray,
    blob: cp.ndarray | None = None,
    ctx: np.ndarray | None = None,
    ncol: int = 2562,
    nz: int = 40,
    first_global_col: int = 0,
    qc_bl: cp.ndarray | None = None,
    fraction_bl: cp.ndarray | None = None,
    nt: int | None = None,
    use_ad_kernel: bool = False,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    mod_un, mod_tl, _ = _get_modules()
    rt = get_default_runtime()
    if blob is None:
        blob = rt.blob
    if ctx is None:
        ctx = build_tempo_ctx(rt=rt)
    if nt is None:
        nt = ncol
    S_in_4d = coltile_as_f32_4d(S_in, ncol)
    qc_arg = cp.ascontiguousarray(qc_bl, dtype=cp.float32) if qc_bl is not None else np.uint64(0)
    fr_arg = cp.ascontiguousarray(fraction_bl, dtype=cp.float32) if fraction_bl is not None else np.uint64(0)

    if not use_ad_kernel:
        S_out = S_in_4d.copy()
        chunk = _unmod_chunk_cols(ncol)
        if chunk >= ncol:
            W_un = _get_unmod_work(ncol)
            grid = ((ncol + 63) // 64,)
            mod_un.get_function("tempo_columns")(
                grid, (64,),
                (
                    blob, ctx, np.int32(ncol), np.int32(nz), np.int32(first_global_col),
                    S_out, W_un, qc_arg, fr_arg, np.int32(nt),
                ),
            )
            sfc, cd = _extract_work_diags_unmod(W_un, nz, ncol)
            del W_un
            return S_out, sfc, cd
        # Column blocks of whole tiles, as the engine's TempoRuntime batches them (n columns from column c0 of the
        # nt): each block's workspace only. Columns are independent, so the blocks change memory, never a word.
        sfc = cp.zeros((8, ncol), dtype=cp.float64)
        cd = cp.zeros((4, nz, ncol), dtype=cp.float64)
        for c0 in range(0, ncol, chunk):
            bn = min(chunk, ncol - c0)
            t0, t1 = c0 // TEMPO_TILE, -(-(c0 + bn) // TEMPO_TILE)
            S_blk = S_out[t0:t1]
            W_un = _get_unmod_work(bn)
            mod_un.get_function("tempo_columns")(
                ((bn + 63) // 64,), (64,),
                (
                    blob, ctx, np.int32(bn), np.int32(nz), np.int32(first_global_col + c0),
                    S_blk, W_un, qc_arg, fr_arg, np.int32(nt),
                ),
            )
            s_b, c_b = _extract_work_diags_unmod(W_un, nz, bn)
            sfc[:, c0:c0 + bn] = s_b
            cd[:, :, c0:c0 + bn] = c_b
            del W_un
        return S_out, sfc, cd
    else:
        batch = min(DEFAULT_BATCH_AD, ncol)
        work_tl, col_tl = _get_tl_buffers(batch)
        S_out = S_in_4d.copy()
        sfc = cp.zeros((8, ncol), dtype=cp.float64)
        cd = cp.zeros((4, nz, ncol), dtype=cp.float64)
        k_tl = mod_tl.get_function("tempo_columns_tl")
        for col0 in range(0, ncol, batch):
            bn = min(batch, ncol - col0)
            work_tl.fill(0)
            col_tl.fill(0)
            k_tl(
                ((bn + 63) // 64,), (64,),
                (
                    blob, ctx, np.int32(ncol), np.int32(nz), np.int32(col0), np.int32(bn),
                    S_in_4d, S_out, np.uint64(0), np.uint64(0),
                    sfc, np.uint64(0), cd, np.uint64(0),
                    work_tl, col_tl, qc_arg, fr_arg, np.int32(nt),
                ),
            )
        return S_out, sfc, cd


def tempo_columns_live_jvp(
    S_in: cp.ndarray,
    dS_flat: cp.ndarray,
    blob: cp.ndarray | None = None,
    ctx: np.ndarray | None = None,
    ncol: int = 2562,
    nz: int = 40,
    qc_bl: cp.ndarray | None = None,
    fraction_bl: cp.ndarray | None = None,
    nt: int | None = None,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    _, mod_tl, _ = _get_modules()
    rt = get_default_runtime()
    if blob is None:
        blob = rt.blob
    if ctx is None:
        ctx = build_tempo_ctx(rt=rt)
    if nt is None:
        nt = ncol
    S_in_4d = coltile_as_f32_4d(S_in, ncol)
    dS_in_c = cp.ascontiguousarray(dS_flat, dtype=cp.float64)
    qc_arg = cp.ascontiguousarray(qc_bl, dtype=cp.float32) if qc_bl is not None else np.uint64(0)
    fr_arg = cp.ascontiguousarray(fraction_bl, dtype=cp.float32) if fraction_bl is not None else np.uint64(0)

    batch = min(DEFAULT_BATCH_AD, ncol)
    work_tl, col_tl = _get_tl_buffers(batch)
    S_out = S_in_4d.copy()
    dS_out = cp.zeros((NFLD, nz, ncol), dtype=cp.float64)
    sfc_out = cp.zeros((8, ncol), dtype=cp.float64)
    d_sfc_out = cp.zeros((8, ncol), dtype=cp.float64)
    cd_out = cp.zeros((4, nz, ncol), dtype=cp.float64)
    d_cd_out = cp.zeros((4, nz, ncol), dtype=cp.float64)
    k_tl = mod_tl.get_function("tempo_columns_tl")
    for col0 in range(0, ncol, batch):
        bn = min(batch, ncol - col0)
        work_tl.fill(0)
        col_tl.fill(0)
        k_tl(
            ((bn + 63) // 64,), (64,),
            (
                blob, ctx, np.int32(ncol), np.int32(nz), np.int32(col0), np.int32(bn),
                S_in_4d, S_out, dS_in_c, dS_out,
                sfc_out, d_sfc_out, cd_out, d_cd_out,
                work_tl, col_tl, qc_arg, fr_arg, np.int32(nt),
            ),
        )
    return S_out, dS_out, sfc_out, d_sfc_out, cd_out, d_cd_out


def tempo_columns_live_bwd(
    S_in: cp.ndarray,
    gS_flat: cp.ndarray | None,
    g_sfc_out: cp.ndarray | None = None,
    g_cd_out: cp.ndarray | None = None,
    blob: cp.ndarray | None = None,
    ctx: np.ndarray | None = None,
    ncol: int = 2562,
    nz: int = 40,
    qc_bl: cp.ndarray | None = None,
    fraction_bl: cp.ndarray | None = None,
    nt: int | None = None,
) -> tuple[cp.ndarray, dict[str, Any]]:
    _, _, mod_ad = _get_modules()
    rt = get_default_runtime()
    if blob is None:
        blob = rt.blob
    if ctx is None:
        ctx = build_tempo_ctx(rt=rt)
    if nt is None:
        nt = ncol
    S_in_4d = coltile_as_f32_4d(S_in, ncol)
    gS_arg = cp.ascontiguousarray(gS_flat, dtype=cp.float64) if gS_flat is not None else np.uint64(0)
    gsfc_arg = cp.ascontiguousarray(g_sfc_out, dtype=cp.float64).reshape(8, ncol) if g_sfc_out is not None else np.uint64(0)
    gcd_arg = cp.ascontiguousarray(g_cd_out, dtype=cp.float64).reshape(4, nz, ncol) if g_cd_out is not None else np.uint64(0)
    qc_arg = cp.ascontiguousarray(qc_bl, dtype=cp.float32) if qc_bl is not None else np.uint64(0)
    fr_arg = cp.ascontiguousarray(fraction_bl, dtype=cp.float32) if fraction_bl is not None else np.uint64(0)

    gS_in = cp.zeros((NFLD, nz, ncol), dtype=cp.float64)
    k_ad = mod_ad.get_function("tempo_columns_ad")
    sz = _CACHE["sizes"]

    max_nodes = DEFAULT_MAX_NODES
    pk = 0
    for _attempt in range(4):
        bytes_per_col = sz["ad_work"] + sz["ad_col"] + max_nodes * (sz["ad_node"] + 8)
        batch = max(32, min(ncol, tape_budget_bytes() // max(bytes_per_col, 1)))
        batch = (batch // 32) * 32 if batch >= 32 else batch
        work_ad, col_ad, nodes_buf, adj_buf, overflow, peak_nodes = _get_ad_buffers(batch, max_nodes)
        overflow.fill(0)
        peak_nodes.fill(0)
        gS_in.fill(0)
        for col0 in range(0, ncol, batch):
            bn = min(batch, ncol - col0)
            work_ad.fill(0)
            col_ad.fill(0)
            k_ad(
                ((bn + 63) // 64,), (64,),
                (
                    blob, ctx, np.int32(ncol), np.int32(nz), np.int32(col0), np.int32(bn),
                    S_in_4d, np.uint64(0),
                    gS_arg, gsfc_arg, gcd_arg, gS_in,
                    np.uint64(0), np.uint64(0),
                    work_ad, col_ad, nodes_buf, adj_buf,
                    np.uint32(max_nodes), overflow, peak_nodes,
                    qc_arg, fr_arg, np.int32(nt),
                ),
            )
            if int(overflow[0].item()) != 0:
                break
        cp.cuda.Stream.null.synchronize()
        ov = int(overflow[0].item())
        pk = int(peak_nodes[0].item())
        if ov == 0:
            stats = {
                "overflow": ov,
                "peak_nodes": pk,
                "max_nodes": max_nodes,
                "batch_ad": batch,
            }
            LAST_TEMPO_STATS.update(stats)
            clear_ad_buffers()
            return gS_in, stats
        clear_ad_buffers()
        max_nodes *= 2
    raise RuntimeError(f"tempo_columns_ad tape overflow! last peak={pk} max_nodes={max_nodes}")


# =============================================================================
# 3. tempo_unpack_adapter
# =============================================================================
def tempo_unpack_adapter_live_jvp(
    which: cp.ndarray,
    pii: cp.ndarray,
    dpii: cp.ndarray | None,
    emission: cp.ndarray | None,
    demission: cp.ndarray | None,
    dt: float,
    nz: int,
    nt: int,
    c0: int,
    n: int,
    S_in: cp.ndarray,
    dS_in_flat: cp.ndarray | None,
    sfc_in: cp.ndarray | None = None,
    d_sfc_in: cp.ndarray | None = None,
    cd_in: cp.ndarray | None = None,
    d_cd_in: cp.ndarray | None = None,
) -> tuple[list[cp.ndarray], cp.ndarray, cp.ndarray, cp.ndarray]:
    _, mod_tl, _ = _get_modules()
    which_c = cp.ascontiguousarray(which, dtype=cp.int32)
    nw = int(which_c.size)
    pii_c = cp.ascontiguousarray(pii, dtype=cp.float32)
    dpii_arg = cp.ascontiguousarray(dpii, dtype=cp.float64) if dpii is not None else np.uint64(0)
    em_arg = cp.ascontiguousarray(emission, dtype=cp.float32) if emission is not None else np.uint64(0)
    dem_arg = cp.ascontiguousarray(demission, dtype=cp.float64) if demission is not None else np.uint64(0)
    S_in_4d = coltile_as_f32_4d(S_in, n)
    dS_in_arg = cp.ascontiguousarray(dS_in_flat, dtype=cp.float64) if dS_in_flat is not None else np.uint64(0)
    S_out = cp.zeros_like(S_in_4d)
    dS_out = cp.zeros((NFLD, nz, n), dtype=cp.float64)
    df_outs = [cp.zeros((nz, 1, nt), dtype=cp.float64) for _ in range(nw)]
    dptrs = make_ptr_table(df_outs)
    sfc_out = cp.zeros((8, 1, nt), dtype=cp.float64)
    d_sfc_out = cp.zeros((8, 1, nt), dtype=cp.float64)
    cd_out = cp.zeros((4, nz, 1, nt), dtype=cp.float64)
    d_cd_out = cp.zeros((4, nz, 1, nt), dtype=cp.float64)
    sfc_in_arg = cp.ascontiguousarray(sfc_in, dtype=cp.float64) if sfc_in is not None else np.uint64(0)
    dsfc_in_arg = cp.ascontiguousarray(d_sfc_in, dtype=cp.float64) if d_sfc_in is not None else np.uint64(0)
    cd_in_arg = cp.ascontiguousarray(cd_in, dtype=cp.float64) if cd_in is not None else np.uint64(0)
    dcd_in_arg = cp.ascontiguousarray(d_cd_in, dtype=cp.float64) if d_cd_in is not None else np.uint64(0)
    grid = ((n + 63) // 64,)
    mod_tl.get_function("tempo_unpack_adapter_tl")(
        grid, (64,),
        (
            np.uint64(0), dptrs, which_c, np.int32(nw),
            pii_c, dpii_arg, em_arg, dem_arg,
            np.float64(dt), np.int32(nz), np.int32(nt), np.int32(c0), np.int32(n),
            S_in_4d, dS_in_arg, S_out, dS_out,
            sfc_in_arg, dsfc_in_arg, cd_in_arg, dcd_in_arg,
            sfc_out, d_sfc_out, cd_out, d_cd_out,
        ),
    )
    return df_outs, dS_out, d_sfc_out, d_cd_out


def tempo_unpack_adapter_live_bwd(
    which: cp.ndarray,
    pii: cp.ndarray,
    emission: cp.ndarray | None,
    dt: float,
    nz: int,
    nt: int,
    c0: int,
    n: int,
    S_in: cp.ndarray,
    gf_outs: list[cp.ndarray | None] | None,
    gS_out_flat: cp.ndarray | None = None,
    g_sfc_out: cp.ndarray | None = None,
    g_cd_out: cp.ndarray | None = None,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray | None, cp.ndarray, cp.ndarray]:
    _, _, mod_ad = _get_modules()
    which_c = cp.ascontiguousarray(which, dtype=cp.int32)
    nw = int(which_c.size)
    pii_c = cp.ascontiguousarray(pii, dtype=cp.float32)
    gpii = cp.zeros(pii_c.shape, dtype=cp.float64)
    if emission is not None:
        em_arg = cp.ascontiguousarray(emission, dtype=cp.float32)
        gem = cp.zeros(em_arg.shape, dtype=cp.float64)
        gem_arg = gem
    else:
        em_arg = np.uint64(0)
        gem = None
        gem_arg = np.uint64(0)
    S_in_4d = coltile_as_f32_4d(S_in, n)
    if gf_outs is not None:
        gf_c = [cp.ascontiguousarray(a, dtype=cp.float64) if a is not None else None for a in gf_outs]
        gf_ptrs = make_ptr_table(gf_c)
    else:
        gf_ptrs = np.uint64(0)
    gS_out_arg = cp.ascontiguousarray(gS_out_flat, dtype=cp.float64) if gS_out_flat is not None else np.uint64(0)
    gS_in = cp.zeros((NFLD, nz, n), dtype=cp.float64)
    g_sfc_in = cp.zeros((8, n), dtype=cp.float64)
    g_cd_in = cp.zeros((4, nz, n), dtype=cp.float64)
    gsfc_arg = cp.ascontiguousarray(g_sfc_out, dtype=cp.float64) if g_sfc_out is not None else np.uint64(0)
    gcd_arg = cp.ascontiguousarray(g_cd_out, dtype=cp.float64) if g_cd_out is not None else np.uint64(0)
    grid = ((n + 63) // 64,)
    mod_ad.get_function("tempo_unpack_adapter_ad")(
        grid, (64,),
        (
            gf_ptrs, which_c, np.int32(nw),
            pii_c, gpii, em_arg, gem_arg,
            np.float64(dt), np.int32(nz), np.int32(nt), np.int32(c0), np.int32(n),
            S_in_4d, gS_out_arg, gS_in,
            gsfc_arg, gcd_arg, g_sfc_in, g_cd_in,
        ),
    )
    return gS_in, gpii, gem, g_sfc_in, g_cd_in


# =============================================================================
# 4. High-Level Composed Step TLM / ADJ
# =============================================================================
def tempo_step_tlm(
    fields_in: dict[str, cp.ndarray],
    exner: cp.ndarray,
    d_fields: dict[str, cp.ndarray],
    d_exner: cp.ndarray,
    dt_s: float,
    *,
    rt: TempoRuntime | None = None,
    ctx: np.ndarray | None = None,
) -> tuple[dict[str, cp.ndarray], dict[str, cp.ndarray], dict[str, cp.ndarray]]:
    """High-level FP64 tangent-linear of a full TEMPO v3.2.5 microphysics step."""
    if rt is None:
        rt = get_default_runtime()
    if ctx is None:
        ctx = build_tempo_ctx(dt=float(dt_s), rt=rt)
    nz, nlat, nlon = fields_in["t"].shape
    ncol = nlat * nlon
    zeros3 = cp.zeros((nz, nlat, nlon), dtype=cp.float32)
    f17 = [cp.ascontiguousarray(fields_in.get(k, zeros3).reshape(nz, 1, ncol), dtype=cp.float32) for k in STATE_FIELDS]
    df17 = [
        cp.ascontiguousarray(d_fields[k].reshape(nz, 1, ncol), dtype=cp.float64) if (k in d_fields and d_fields[k] is not None) else None
        for k in STATE_FIELDS
    ]
    pii = cp.ascontiguousarray(exner.reshape(nz, 1, ncol), dtype=cp.float32)
    dpii = cp.ascontiguousarray(d_exner.reshape(nz, 1, ncol), dtype=cp.float64) if d_exner is not None else None

    S_in, dS_in = tempo_pack_adapter_live_jvp(f17, df17, pii, dpii, None, None, float(dt_s), nz, ncol, 0, ncol)
    S_out, dS_out, sfc_out, dsfc, cd_out, dcd = tempo_columns_live_jvp(
        S_in, dS_in, blob=rt.blob, ctx=ctx, ncol=ncol, nz=nz
    )
    which = cp.asarray(np.arange(len(STATE_FIELDS), dtype=np.int32))
    df_out, _, dsfc_u, dcd_u = tempo_unpack_adapter_live_jvp(
        which, pii, dpii, None, None, float(dt_s), nz, ncol, 0, ncol,
        S_out, dS_out, sfc_out, dsfc, cd_out, dcd,
    )
    out_st = {
        k: df_out[idx].reshape(nz, nlat, nlon)
        for idx, k in enumerate(STATE_FIELDS)
        if k in UPDATED_FIELDS
    }
    sfc_map = {nm: dsfc_u[i].reshape(nlat, nlon) for i, nm in enumerate(SURFACE_DIAGS)}
    col_map = {nm: dcd_u[i].reshape(nz, nlat, nlon) for i, nm in enumerate(COLUMN_DIAGS)}
    return out_st, sfc_map, col_map


def tempo_step_adj(
    fields_in: dict[str, cp.ndarray],
    exner: cp.ndarray,
    state_b: dict[str, cp.ndarray],
    sfc_b: dict[str, cp.ndarray],
    col_b: dict[str, cp.ndarray],
    dt_s: float,
    *,
    rt: TempoRuntime | None = None,
    ctx: np.ndarray | None = None,
) -> dict[str, cp.ndarray]:
    """High-level FP64 reverse-mode adjoint of a full TEMPO v3.2.5 microphysics step."""
    if rt is None:
        rt = get_default_runtime()
    if ctx is None:
        ctx = build_tempo_ctx(dt=float(dt_s), rt=rt)
    nz, nlat, nlon = fields_in["t"].shape
    ncol = nlat * nlon
    zeros3 = cp.zeros((nz, nlat, nlon), dtype=cp.float32)
    f17 = [cp.ascontiguousarray(fields_in.get(k, zeros3).reshape(nz, 1, ncol), dtype=cp.float32) for k in STATE_FIELDS]
    pii = cp.ascontiguousarray(exner.reshape(nz, 1, ncol), dtype=cp.float32)

    S_in = tempo_pack_adapter_live_fwd(f17, pii, None, float(dt_s), nz, ncol, 0, ncol, use_ad_kernel=False)
    S_out, _, _ = tempo_columns_live_fwd(S_in, blob=rt.blob, ctx=ctx, ncol=ncol, nz=nz, use_ad_kernel=False)

    which = cp.asarray(np.arange(len(STATE_FIELDS), dtype=np.int32))
    gf_list = [
        cp.ascontiguousarray(state_b[k].reshape(nz, 1, ncol), dtype=cp.float64) if (k in state_b and state_b[k] is not None) else None
        for k in STATE_FIELDS
    ]
    g_sfc = cp.zeros((len(SURFACE_DIAGS), ncol), dtype=cp.float64)
    for i, nm in enumerate(SURFACE_DIAGS):
        if nm in sfc_b and sfc_b[nm] is not None:
            g_sfc[i] = sfc_b[nm].astype(cp.float64).reshape(ncol)
    g_cd = cp.zeros((len(COLUMN_DIAGS), nz, ncol), dtype=cp.float64)
    for i, nm in enumerate(COLUMN_DIAGS):
        if nm in col_b and col_b[nm] is not None:
            g_cd[i] = col_b[nm].astype(cp.float64).reshape(nz, ncol)

    gS_out, g_pii_u, _, g_sfc_u, g_cd_u = tempo_unpack_adapter_live_bwd(
        which, pii, None, float(dt_s), nz, ncol, 0, ncol, S_out, gf_list, None, g_sfc, g_cd,
    )
    gS_in, _ = tempo_columns_live_bwd(S_in, gS_out, g_sfc_u, g_cd_u, blob=rt.blob, ctx=ctx, ncol=ncol, nz=nz)
    gf_in, g_pii_p, _ = tempo_pack_adapter_live_bwd(f17, pii, None, float(dt_s), nz, ncol, 0, ncol, gS_in)

    # float64, as the kernels compute them: the tape takes each into its own gradient dtype (a float32 copy here
    # rounded the float64 door's TEMPO gradient to float32)
    grads = {
        k: cp.ascontiguousarray(gf_in[idx].reshape(nz, nlat, nlon), dtype=cp.float64)
        for idx, k in enumerate(STATE_FIELDS)
    }
    grads["exner"] = cp.ascontiguousarray((g_pii_u + g_pii_p).reshape(nz, nlat, nlon), dtype=cp.float64)
    return grads
