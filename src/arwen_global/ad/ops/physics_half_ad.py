# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""One physics half step, recorded for the adjoint.

The forward is the engine's own kernels, reached through the launch observer in
``arwen_global.core.launch_observer``; the reverse is the derivative kernels of each scheme.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import cupy as cp
import numpy as np

from .absorber_ad import absorber_step as _absorber_step
from ..autograd import (
    RecordingTape,
    Var,
    v_clip,
    v_concatenate,
    v_div,
    v_exp,
    v_log,
    v_maximum,
    v_minimum,
    v_pow,
    v_sqrt,
    v_stack,
    v_sum,
    v_cos,
    v_mean,
    v_set_slice,
    v_where,
)
from . import dynamics_glue_ad as dg
from . import frozen_surface_ad as fsad
from . import morrison_ad as mad
from . import noah_ad as nad
from . import ntiedtke_ad as ntad
from . import pbl_sfc_gwd_ad as psgad
from . import rad_cloud_ad as _rcad
from . import rrtmgp_ad as rad
from .. import _spill
from .. import options as _reg

from arwen_global.constants import (
    CONDENSATE_SPECIES,
    DRY_AIR_CP,
    DRY_AIR_GAS_CONSTANT,
    GRAVITY_M_S2,
    GRID_TRACERS,
    KAPPA,
    NUMBER_MOMENTS,
    REFERENCE_PRESSURE_PA,
    STEFAN_BOLTZMANN,
    WATER_SPECIES,
)
from arwen_global.core import kernels as _core_kernels
from arwen_global.core import launch_observer as _launch_observer
from arwen_global.core import morrison as _core_morrison
from arwen_global.core import noah as _core_noah
from arwen_global.core import ntiedtke as _core_ntiedtke
from arwen_global.core import rrtmgp as _core_rrtmgp
from arwen_global.core import sfclay as _core_sfclay
from arwen_global.core import terrain_drag as _core_td
from arwen_global.core import ysu as _core_ysu
from arwen_global.physics import frozen_surface as _frozen_sfc
from arwen_global.physics import nonorographic_gwd as _phys_nogwd
from arwen_global.physics.native_batch import NativeColumnBatch
from arwen_global.physics.native_state import (
    CUMULUS_DYNAMICS_QV_LANE,
    CUMULUS_DYNAMICS_THETA_LANE,
    CUMULUS_EXIT_QV,
    CUMULUS_EXIT_THETA,
    CUMULUS_EXIT_TIME_KEY,
    NOAH_SNOW_AGE,
    PersistentNativeState,
    RADIATION_ACCUMULATORS,
)
from arwen_global.physics.native_runtime import NOAH_HELD_FLUX_FIELDS
from arwen_global.physics.orographic_drag import column_atmosphere
from arwen_global.state import (
    ArwenGlobalState,
    MoistHybridState,
    PhysicsState,
    SURFACE_ARRAY_NAMES,
    SurfaceState,
)
from arwen_global.water import (
    OCEAN_EXCHANGE_NAME,
    OPEN_WATER_EVAPORATION_BLOCK_S,
    OPEN_WATER_EVAPORATION_NAME,
    SOIL_LAYER_THICKNESS_M,
    exchange_columns,
)

# Surface fields differentiated across physics & multi-step windows
DIFF_SURFACE_FIELDS = (
    "temperature_k",
    "water_kg_m2",
    "soil_temperature_k",
    "soil_water_fraction",
    "roughness_m",
    "albedo",
    "emissivity",
)



def _cast_dict_f64(d: dict[str, cp.ndarray]) -> dict[str, cp.ndarray]:
    return {
        k: (v.astype(cp.float64, copy=False) if (isinstance(v, cp.ndarray) and v.dtype.kind == "f") else v)
        for k, v in d.items()
    }

def _ensure_runtime(model):
    """The adapter's physics runtime, made the way the adapter makes it on its first step.

    A window that starts before the model has taken a step (no spin-up) finds no runtime yet.
    """
    adapter = model.physics.adapter
    if adapter._runtime is None:
        from arwen_global.physics.native_runtime import NativePhysicsRuntime

        adapter._runtime = NativePhysicsRuntime(adapter.options, modules=adapter._modules)
    return adapter._runtime


def _column_water_var(batch_vars: dict[str, Var], dry_in: Var, dp_rev: Var) -> Var:
    """Exact differentiable counterpart of NativeColumnBatch.atmospheric_water_kg_m2 (FP64)."""
    tot = batch_vars["qv"].astype(cp.float64)
    for sp in ("qc", "qr", "qi", "qs", "qg"):
        tot = tot + batch_vars[sp].astype(cp.float64)
    return v_sum(tot * dry_in.astype(cp.float64) * dp_rev.astype(cp.float64) / np.float64(GRAVITY_M_S2), axis=0)


def _priced_land_stores_var(sfc: dict[str, Var], phys: dict[str, Var], land_frac: cp.ndarray) -> Var:
    """Exact differentiable counterpart of NativePhysicsRuntime._priced_land_stores."""
    lf = land_frac
    dzs = cp.asarray(SOIL_LAYER_THICKNESS_M, dtype=cp.float32)[:, None, None]
    soil_water = v_sum(sfc["soil_water_fraction"] * dzs * np.float32(1000.0) * lf[None], axis=0)
    total = soil_water + v_maximum(phys["noah_canwat"], np.float32(0.0))
    total = total + v_maximum(phys["noah_snow"], np.float32(0.0))
    return total


def _suite_water_column_var(
    batch_vars: dict[str, Var], dry_in: Var, sfc: dict[str, Var], phys: dict[str, Var], land_frac: cp.ndarray
) -> Var:
    """Exact differentiable counterpart of ArwenCudaColumnSuite._water_column."""
    atm_col = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
    total = atm_col + sfc["water_kg_m2"]
    dzs = cp.asarray(SOIL_LAYER_THICKNESS_M, dtype=cp.float32)[:, None, None]
    total = total + v_sum(sfc["soil_water_fraction"] * dzs * np.float32(1000.0) * land_frac[None], axis=0)
    for name in ("noah_canwat", "noah_snow"):
        if name in phys:
            total = total + v_maximum(phys[name], np.float32(0.0))
    if "water_outflow_kg_m2" in phys:
        total = total + phys["water_outflow_kg_m2"]
    if OCEAN_EXCHANGE_NAME in phys:
        total = total + phys[OCEAN_EXCHANGE_NAME]
    return total


def _screen_level_step_ad(
    batch_vars: dict[str, Var], sfc: dict[str, Var], phys: dict[str, Var], xland: cp.ndarray, meta: dict
) -> None:
    """Exact differentiable counterpart of NativePhysicsRuntime._screen_level_step."""
    if meta.get("last_land_time_s") is None:
        return
    if not all(k in phys for k in ("t2", "th2", "q2", "cqs2", "qsfc", "hfx", "qfx")):
        return
    from gpuwm.core import constants as c
    one = np.float32(1.0)
    land = xland < np.float32(1.5)
    tsk = sfc["temperature_k"]
    psfc = batch_vars["p_half"][0]
    hfx = phys["hfx"]
    qfx = phys["qfx"]
    rho = psfc / (np.float32(c.RD) * tsk)
    cqs2 = phys["cqs2"]
    active = cqs2.val >= np.float32(1.0e-5)
    safe = v_where(active, cqs2, one)
    t2 = v_where(active, tsk - hfx / (rho * np.float32(c.CP) * safe), tsk)
    q_mix = v_where(active, phys["qsfc"] - qfx / (rho * safe), phys["qsfc"])
    representable = q_mix.val > np.float32(0.0)
    qv_lowest = batch_vars["qv"][0]
    q2 = v_where(representable, q_mix / (one + q_mix), qv_lowest / (one + qv_lowest))
    th2 = t2 * v_pow(np.float32(c.P0) / psfc, np.float32(c.RCP))
    phys["t2"] = v_where(land, t2.astype(cp.float32), phys["t2"])
    phys["th2"] = v_where(land, th2.astype(cp.float32), phys["th2"])
    phys["q2"] = v_where(land, q2.astype(cp.float32), phys["q2"])


def _priced_runoff_var(phys: dict[str, Var], land_frac: cp.ndarray) -> Var:
    lf = land_frac
    return (
        v_maximum(phys["noah_sfcrunoff"], np.float32(0.0)) * lf
        + v_maximum(phys["noah_udrunoff"], np.float32(0.0)) * lf
    )


def _build_native_batch_snapshot(
    model,
    batch_vars: dict[str, Var],
    dry_in: Var,
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    bundle_template: ArwenGlobalState,
    meta: dict,
    dt_s: float,
    time_s: float,
) -> tuple[NativeColumnBatch, PersistentNativeState]:
    """Construct concrete unmodified NativeColumnBatch + PersistentNativeState from current Var.val."""
    t = model.transform
    lat_deg = cp.asarray(np.rad2deg(t.grid.lat_rad)[:, None] * np.ones((1, t.grid.nlon)), dtype=cp.float32)
    lon_deg = cp.asarray(np.ones((t.grid.nlat, 1)) * np.rad2deg(t.grid.lon_rad)[None, :], dtype=cp.float32)
    terrain_m = cp.ascontiguousarray((model.surface_geopotential / GRAVITY_M_S2).astype(cp.float32))

    arrays = {
        "latitude_deg": lat_deg,
        "longitude_deg": lon_deg,
        "terrain_height_m": terrain_m,
    }
    for k, v in batch_vars.items():
        arrays[k] = cp.ascontiguousarray(v.val.copy(), dtype=cp.float32)

    sfc_kwargs = {}
    for member in SURFACE_ARRAY_NAMES:
        if member in sfc_vars:
            sfc_kwargs[member] = sfc_vars[member].val.copy()
        else:
            sfc_kwargs[member] = getattr(bundle_template.surface, member).copy()
    sfc_obj = SurfaceState(**sfc_kwargs)

    ps_arrays = {k: v.val.copy() for k, v in phys_vars.items()}
    ps_obj = PhysicsState(
        schema=bundle_template.physics_state.schema,
        arrays=ps_arrays,
        metadata=copy.deepcopy(meta),
    )
    batch = NativeColumnBatch(
        xp=cp,
        arrays=arrays,
        surface=sfc_obj,
        physics_state=ps_obj,
        time_s=float(time_s),
        dt_s=float(dt_s),
        band=None,
        model_top_pa=float(batch_vars["p_half"].val[-1, 0, 0]),
        dry_fraction=cp.ascontiguousarray(dry_in.val, dtype=cp.float32),
    )
    persistent = PersistentNativeState(batch, _ensure_runtime(model).options)
    return batch, persistent


# ---------------------------------------------------------------------------
# P1: RRTMGP Radiation Live-Interpose + Exact Reverse Chain
# ---------------------------------------------------------------------------
def _interface_temperatures_adj(play: cp.ndarray, plev: cp.ndarray, tlay: cp.ndarray, tlev_bar: cp.ndarray):
    """Exact reverse-mode of core/rrtmgp.py::_interface_temperatures."""
    play_b = cp.zeros_like(play)
    plev_b = cp.zeros_like(plev)
    tlay_b = cp.zeros_like(tlay)

    # Bottom boundary: tlev[:, 0] = tlay[:, 0] + (plev[:, 0] - play[:, 0]) * (tlay[:, 1] - tlay[:, 0]) / (play[:, 1] - play[:, 0])
    g0 = tlev_bar[:, 0]
    dp0 = play[:, 1] - play[:, 0]
    dt0 = tlay[:, 1] - tlay[:, 0]
    f0 = (plev[:, 0] - play[:, 0]) / dp0
    tlay_b[:, 0] += g0 * (np.float32(1.0) - f0)
    tlay_b[:, 1] += g0 * f0
    plev_b[:, 0] += g0 * (dt0 / dp0)
    play_b[:, 0] += g0 * dt0 * (plev[:, 0] - play[:, 1]) / (dp0 * dp0)
    play_b[:, 1] += -g0 * (plev[:, 0] - play[:, 0]) * dt0 / (dp0 * dp0)

    # Top boundary: tlev[:, -1] = tlay[:, -1] + (plev[:, -1] - play[:, -1]) * (tlay[:, -1] - tlay[:, -2]) / (play[:, -1] - play[:, -2])
    gn = tlev_bar[:, -1]
    dpn = play[:, -1] - play[:, -2]
    dtn = tlay[:, -1] - tlay[:, -2]
    fn = (plev[:, -1] - play[:, -1]) / dpn
    tlay_b[:, -1] += gn * (np.float32(1.0) + fn)
    tlay_b[:, -2] += -gn * fn
    plev_b[:, -1] += gn * (dtn / dpn)
    play_b[:, -1] += gn * dtn * (play[:, -2] - plev[:, -1]) / (dpn * dpn)
    play_b[:, -2] += gn * (plev[:, -1] - play[:, -1]) * dtn / (dpn * dpn)

    # Interior: tlev[:, 1:-1] = num / den
    # num = p0 * t0 * (pm - p1) + p1 * t1 * (p0 - pm)
    # den = pm * (p0 - p1)
    gi = tlev_bar[:, 1:-1]
    p0 = play[:, :-1]
    p1 = play[:, 1:]
    t0 = tlay[:, :-1]
    t1 = tlay[:, 1:]
    pm = plev[:, 1:-1]
    den = pm * (p0 - p1)
    num = p0 * t0 * (pm - p1) + p1 * t1 * (p0 - pm)
    val = num / den
    inv_d = gi / den
    d_den = -val * inv_d

    tlay_b[:, :-1] += inv_d * p0 * (pm - p1)
    tlay_b[:, 1:] += inv_d * p1 * (p0 - pm)
    play_b[:, :-1] += inv_d * (t0 * (pm - p1) + p1 * t1) + d_den * pm
    play_b[:, 1:] += inv_d * (-p0 * t0 + t1 * (p0 - pm)) - d_den * pm
    plev_b[:, 1:-1] += inv_d * (p0 * t0 - p1 * t1) + d_den * (p0 - p1)
    return play_b, plev_b, tlay_b


def _cal_cldfra1_var(qv: Var, qc: Var, qi: Var, qs: Var, tlay: Var, play: Var) -> Var:
    """Differentiable Xu-Randall (1996) cal_cldfra1 matching core/rrtmgp.py (Morrison branch)."""
    DTYPE = np.float32
    qcld = qc + qi + qs
    # Saturation over water & ice (Murray 1966)
    esw = DTYPE(611.2) * v_exp(DTYPE(17.67) * (tlay - DTYPE(273.15)) / v_maximum(tlay - DTYPE(29.65), DTYPE(1.0)))
    esi = DTYPE(611.2) * v_exp(DTYPE(21.8745584) * (tlay - DTYPE(273.15)) / v_maximum(tlay - DTYPE(7.66), DTYPE(1.0)))
    qsw = DTYPE(0.622) * esw / v_maximum(play - DTYPE(0.378) * esw, DTYPE(1.0))
    qsi = DTYPE(0.622) * esi / v_maximum(play - DTYPE(0.378) * esi, DTYPE(1.0))
    has_cld = qcld.val > DTYPE(1.0e-12)
    ice_w = v_where(has_cld, (qi + qs) / v_maximum(qcld, DTYPE(1.0e-20)), DTYPE(0.0))
    qs_blend = v_where(tlay.val < DTYPE(273.15), (DTYPE(1.0) - ice_w) * qsw + ice_w * qsi, qsw)
    rh = v_clip(qv / v_maximum(qs_blend, DTYPE(1.0e-20)), DTYPE(0.0), DTYPE(1.0))
    # Xu-Randall: arg = max(-6.9, -100 * (qcld / ((1 - rh)*qs_blend)^0.49)^0.25)
    denom = v_pow(v_maximum((DTYPE(1.0) - rh) * qs_blend, DTYPE(1.0e-20)), DTYPE(0.49))
    ratio = v_maximum(qcld, DTYPE(1.0e-20)) / denom
    arg = v_maximum(DTYPE(-6.9), DTYPE(-100.0) * v_pow(ratio, DTYPE(0.25)))
    raw = v_pow(v_maximum(rh, DTYPE(1.0e-20)), DTYPE(0.25)) * (DTYPE(1.0) - v_exp(arg))
    cldfra = v_where(has_cld, v_where(rh.val >= DTYPE(1.0), DTYPE(1.0), v_clip(raw, DTYPE(0.0), DTYPE(1.0))), DTYPE(0.0))
    return v_where(cldfra.val < DTYPE(0.01), DTYPE(0.0), cldfra)


class _RadiationLaunchProxy:
    """An RRTMGP kernel handle that hands each launch's arguments to ``capture`` after the launch.

    THE BREAKAGE THIS PREVENTS.  core/rrtmgp.py keeps a dict keyed on the kernel object it launched
    (``_RTE_FRAME_BYTES``, the RTE kernels' local frame), so a handle given out while the adjoint
    watched stays in that dict for the life of the process.  A proxy defined inside the recording
    held that call's whole host capture through its closure: 22.5 GB at T127 L40 per radiation
    call, never freed, so a 72-step window reached 84 GB of host memory and was killed.  This proxy
    hashes and compares as the kernel it wraps (so the engine's dict finds the kernel's own entry),
    and :meth:`disarm` drops the capture when the radiation call ends.
    """

    __slots__ = ("_name", "_real_k", "_capture")

    def __init__(self, name, real_k, capture):
        self._name = name
        self._real_k = real_k
        self._capture = capture

    def __getattr__(self, item):
        if item in _RadiationLaunchProxy.__slots__:
            raise AttributeError(item)
        return getattr(self._real_k, item)

    def __hash__(self):
        return hash(self._real_k)

    def __eq__(self, other):
        other_k = other._real_k if isinstance(other, _RadiationLaunchProxy) else other
        return self._real_k is other_k

    def disarm(self) -> None:
        self._capture = None

    def __call__(self, grid, block, args, **kw):
        res = self._real_k(grid, block, args, **kw)
        capture = self._capture
        if capture is not None:
            capture(self._name, args)
        return res


def _radiation_step_ad(
    tape: RecordingTape,
    runtime,
    batch_vars: dict[str, Var],
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    batch_snap: NativeColumnBatch,
    persistent_snap: PersistentNativeState,
    cfg,
    dt_s: float,
    time_s: float,
    ad_precision: str = 'float32',
) -> tuple[bool, dict]:
    """P1: Run the engine's own RRTMGP radiation + record exact 9-kernel reverse chain on the operation tape."""
    bucket = runtime._bucket(time_s, runtime.options.radiation_interval_s)
    due = bucket != int(persistent_snap.metadata["last_radiation_bucket"])
    nz, ny, nx = batch_vars["theta"].shape
    ncol = ny * nx

    if due:
        # Capture every RRTMGP kernel launch inside the engine's own runtime._radiation_step call.
        # Each argument of 64 KB or more is kept in host memory as it stands right after its launch,
        # once per content: the engine reuses its per-chunk scratch and workspace buffers from one
        # column chunk to the next (core/rrtmgp.py _chunk_scratch, _workspace_output), so a buffer read
        # at the end of the call holds the LAST chunk's values.  With more columns than one chunk
        # (T127: 73,728 against radiation_column_chunk 12,500) every other chunk's reverse then ran
        # about another chunk's state.  A buffer whose bytes did not change (the tables) is kept once.
        events_host: list[tuple[str, tuple, Any]] = []
        _rad_host_bufs: dict = {}
        _rad_latest: dict = {}
        # host memory, or files under GPUWM_GLOBAL_AD_SPILL_DIR (ad/_spill.py)
        _rad_store = _spill.HostStore("radiation") if not tape.forward_only else None

        def _fingerprint(x):
            u = cp.ascontiguousarray(x)
            u = u.view(cp.uint32) if (u.nbytes % 4 == 0 and u.dtype.itemsize % 4 == 0) else u.view(cp.uint8)
            mixed = u * u.dtype.type(2654435761 if u.dtype == cp.uint32 else 157)
            return (int(cp.sum(u, dtype=cp.uint64)), int(cp.sum(mixed, dtype=cp.uint64)))

        def _to_host_tok(x):
            if isinstance(x, cp.ndarray) and x.nbytes >= 65536:
                key = (int(x.data.ptr), x.shape, x.strides, str(x.dtype))
                fp = _fingerprint(x)
                cur = _rad_latest.get(key)
                if cur is None or cur[1] != fp:
                    ver = 0 if cur is None else cur[0] + 1
                    _rad_host_bufs[(key, ver)] = _rad_store.put(x)
                    _rad_latest[key] = (ver, fp)
                return ("_RAD_H_", (key, _rad_latest[key][0]))
            return x

        def _record_launch(name, args):
            saved = tuple(_to_host_tok(a) for a in args)
            extra = _to_host_tok(args[2].copy()) if name == "rrtmgp_mcica_maxran" else None
            events_host.append((name, saved, extra))

        proxies: list[_RadiationLaunchProxy] = []

        def _radiation_observer(mod_name, ker_name, k):
            # every RRTMGP translation unit, the ozone kernel and the cloud-size bound
            if mod_name.startswith("rrtmgp"):
                p = _RadiationLaunchProxy(ker_name, k, _record_launch)
                proxies.append(p)
                return p
            return k

        try:
            if tape.forward_only:    # never reversed from this tape: nothing to capture
                runtime._radiation_step(batch_snap, persistent_snap, cfg)
            else:
                with _launch_observer.attached(_radiation_observer):
                    runtime._radiation_step(batch_snap, persistent_snap, cfg)
        finally:
            # the engine may keep a handle it was given (core/rrtmgp.py keys its RTE frame cache on
            # the kernel object): a kept proxy must not keep this call's capture alive
            for p in proxies:
                p.disarm()
            proxies.clear()

        out_rthlw = tape.var(persistent_snap.arrays["rad_rthratenlw"].copy(), requires_grad=True, name="rad_rthratenlw")
        out_rthsw = tape.var(persistent_snap.arrays["rad_rthratensw"].copy(), requires_grad=True, name="rad_rthratensw")
        out_swdn = tape.var(persistent_snap.arrays["swdown"].copy(), requires_grad=True, name="swdown")
        out_glw = tape.var(persistent_snap.arrays["glw"].copy(), requires_grad=True, name="glw")
        out_lwupb = tape.var(persistent_snap.arrays["lwupb"].copy(), requires_grad=True, name="lwupb")
        out_gsw = tape.var(persistent_snap.arrays["gsw"].copy(), requires_grad=True, name="gsw")
        out_olr = tape.var(persistent_snap.arrays["olr"].copy(), requires_grad=True, name="olr")
        out_swupt = tape.var(persistent_snap.arrays["swupt"].copy(), requires_grad=True, name="swupt")
        out_swdnt = tape.var(persistent_snap.arrays["swdnt"].copy(), requires_grad=True, name="swdnt")

        # Keep pre-radiation input Vars for backward
        v_p_full = batch_vars["p_full"]
        v_p_half = batch_vars["p_half"]
        v_temp = batch_vars["temperature"]
        v_exner = batch_vars["exner"]
        v_qv = batch_vars["qv"]
        v_qc = batch_vars["qc"]
        v_qi = batch_vars["qi"]
        v_qs = batch_vars["qs"]
        v_nc = batch_vars["nc"]
        v_ni = batch_vars["ni"]
        v_ns = batch_vars["ns"]
        v_tsk = sfc_vars["temperature_k"]
        v_alb = sfc_vars["albedo"]
        v_emis = sfc_vars["emissivity"]
        v_effc = phys_vars["effc"]
        v_noah_snow = phys_vars.get("noah_snow")
        v_effi = phys_vars["effi"]
        v_effs = phys_vars["effs"]
        has_mp_radii = int(persistent_snap.metadata.get("microphysics_updates", 0)) > 0

        # Snapshot pre-radiation model arrays to host RAM for reverse (saves ~1 GB VRAM at T255)
        p_full_0_h = cp.asnumpy(v_p_full.val)
        p_half_0_h = cp.asnumpy(v_p_half.val)
        temp_0_h = cp.asnumpy(v_temp.val)
        exner_0_h = cp.asnumpy(v_exner.val)
        qv_0_h = cp.asnumpy(v_qv.val)
        qc_0_h = cp.asnumpy(v_qc.val)
        qi_0_h = cp.asnumpy(v_qi.val)
        qs_0_h = cp.asnumpy(v_qs.val)
        coszen_flat_h = cp.asnumpy(persistent_snap.arrays["coszen"].reshape(ncol))

        def _bwd_rrtmgp():
            rthlw_b = out_rthlw.zero_grad()
            rthsw_b = out_rthsw.zero_grad()
            swdn_b = out_swdn.zero_grad()
            glw_b = out_glw.zero_grad()
            lwupb_b = out_lwupb.zero_grad()
            gsw_b = out_gsw.zero_grad()
            olr_b = out_olr.zero_grad()
            swupt_b = out_swupt.zero_grad()
            swdnt_b = out_swdnt.zero_grad()

            if all(float(cp.max(cp.abs(x))) == 0.0 for x in (
                rthlw_b, rthsw_b, swdn_b, glw_b, lwupb_b, gsw_b, olr_b, swupt_b, swdnt_b
            )):
                return

            p_full_0 = cp.asarray(p_full_0_h)
            p_half_0 = cp.asarray(p_half_0_h)
            temp_0 = cp.asarray(temp_0_h)
            exner_0 = cp.asarray(exner_0_h)
            qv_0 = cp.asarray(qv_0_h)
            qc_0 = cp.asarray(qc_0_h)
            qi_0 = cp.asarray(qi_0_h)
            qs_0 = cp.asarray(qs_0_h)

            # 1. Reverse _fluxes_to_radiation -> per-column (ncol, nz+1) lw/sw flux bars
            plev_col = cp.ascontiguousarray(p_half_0.reshape(nz + 1, ncol).T)
            exner_col = cp.ascontiguousarray(exner_0.reshape(nz, ncol).T)
            dp_col = cp.abs(plev_col[:, 1:] - plev_col[:, :-1])
            scale = np.float32(GRAVITY_M_S2 / DRY_AIR_CP)

            _rdt = cp.float64 if ad_precision == 'float64' else cp.float32
            lw_up_bar_all = cp.zeros((ncol, nz + 1), dtype=_rdt)
            lw_dn_bar_all = cp.zeros((ncol, nz + 1), dtype=_rdt)
            sw_up_bar_all = cp.zeros((ncol, nz + 1), dtype=_rdt)
            sw_dn_bar_all = cp.zeros((ncol, nz + 1), dtype=_rdt)

            # Surface & TOA flux terms
            lw_dn_bar_all[:, 0] += glw_b.reshape(ncol)
            lw_up_bar_all[:, 0] += lwupb_b.reshape(ncol)
            lw_up_bar_all[:, -1] += olr_b.reshape(ncol)
            sw_dn_bar_all[:, 0] += swdn_b.reshape(ncol) + gsw_b.reshape(ncol)
            sw_up_bar_all[:, 0] -= gsw_b.reshape(ncol)
            sw_up_bar_all[:, -1] += swupt_b.reshape(ncol)
            sw_dn_bar_all[:, -1] += swdnt_b.reshape(ncol)

            # Heating rate terms: heating = scale * ((dn-up)[:,1:] - (dn-up)[:,:-1]) / dp / exner
            lw_h_b = cp.ascontiguousarray(rthlw_b.reshape(nz, ncol).T)
            sw_h_b = cp.ascontiguousarray(rthsw_b.reshape(nz, ncol).T)
            dp_bar_col = cp.zeros((ncol, nz), dtype=_rdt)
            exner_bar_col = cp.zeros((ncol, nz), dtype=_rdt)

            # Note: need forward fluxes from the last lw_noscat/sw_2stream events to get exact dp_bar and exner_bar,
            # OR simply use rthraten = (scale * conv / dp / exner) -> d/d(dp) = -rthraten/dp, d/d(exner) = -rthraten/exner!
            lw_h_fwd = cp.ascontiguousarray(out_rthlw.val.reshape(nz, ncol).T)
            sw_h_fwd = cp.ascontiguousarray(out_rthsw.val.reshape(nz, ncol).T)
            dp_bar_col -= (lw_h_b * lw_h_fwd + sw_h_b * sw_h_fwd) / dp_col
            exner_bar_col -= (lw_h_b * lw_h_fwd + sw_h_b * sw_h_fwd) / exner_col

            for h_b, up_b, dn_b in ((lw_h_b, lw_up_bar_all, lw_dn_bar_all), (sw_h_b, sw_up_bar_all, sw_dn_bar_all)):
                conv_b = h_b * scale / (dp_col * exner_col)
                dn_b[:, 1:] += conv_b
                dn_b[:, :-1] -= conv_b
                up_b[:, 1:] -= conv_b
                up_b[:, :-1] += conv_b

            # 2. Group captured RRTMGP events into chunks (LW chunks and SW chunks)
            # In core/rrtmgp.py, for each chunk:
            #   LW chunk: bound_cloud_sizes -> cam_ozone -> interpolation_prepass -> gas_vmr_fill -> gas_optics(is_sw=0) -> cloud_optics -> mcica_maxran -> N x lw_noscat
            #   SW chunk: bound_cloud_sizes -> cam_ozone -> interpolation_prepass -> gas_vmr_fill -> gas_optics(is_sw=1) -> cloud_optics -> mcica_maxran -> N x sw_2stream
            # Accumulate model-level gradients across all chunks!
            play_m_bar = cp.zeros((ncol, nz), dtype=_rdt)
            plev_m_bar = cp.zeros((ncol, nz + 1), dtype=_rdt)
            tlay_m_bar = cp.zeros((ncol, nz), dtype=_rdt)
            qv_m_bar = cp.zeros((ncol, nz), dtype=_rdt)
            qc_m_bar = cp.zeros((ncol, nz), dtype=_rdt)
            qi_m_bar = cp.zeros((ncol, nz), dtype=_rdt)
            qs_m_bar = cp.zeros((ncol, nz), dtype=_rdt)
            reliq_m_bar = cp.zeros((ncol, nz), dtype=_rdt)
            tsfc_bar = cp.zeros((ncol,), dtype=_rdt)
            emis_bar = cp.zeros((ncol,), dtype=_rdt)
            alb_bar = cp.zeros((ncol,), dtype=_rdt)

            # Parse events into blocks delimited by gas_optics / lw_noscat / sw_2stream
            i_ev = 0
            n_ev = len(events_host)
            # Track column offset per domain (LW runs all columns in chunks; SW runs sunlit columns in chunks)
            lw_col_cursor = 0
            sw_daylight_idx = None
            sw_col_cursor = 0

            # Recover sunlit mask for SW chunks from coszen
            coszen_flat = cp.asarray(coszen_flat_h)
            sw_daylight_idx = cp.nonzero(coszen_flat > np.float32(0.0))[0]

            # Host-held RRTMGP buffers come back to the card one block (column chunk) at a time
            _rad_gpu_bufs: dict = {}
            def _from_host_tok(x):
                if isinstance(x, tuple) and len(x) == 2 and x[0] == "_RAD_H_":
                    a = _rad_gpu_bufs.get(x[1])
                    if a is None:
                        a = _spill.to_card(_rad_host_bufs[x[1]])
                        _rad_gpu_bufs[x[1]] = a
                    return a
                return x
            # Build per-block chunks from events
            cur_block = {"rte": []}
            blocks = []
            bcs_list = []
            for ename, eargs, eextra in events_host:
                if ename == "rrtmgp_validate_call":
                    continue
                if ename == "arwen_bound_cloud_sizes":
                    bcs_list.append(tuple(_from_host_tok(a) for a in eargs))
                    continue
                if ename in ("rrtmgp_lw_noscat", "rrtmgp_sw_2stream"):
                    cur_block["rte_kind"] = ename
                    cur_block["rte"].append(eargs)
                else:
                    if cur_block["rte"]:
                        blocks.append(cur_block)
                        cur_block = {"rte": []}
                    cur_block[ename] = (eargs, eextra)
            if cur_block["rte"]:
                blocks.append(cur_block)

            bcs_full = None
            if bcs_list:
                bcs_full = (
                    cp.concatenate([a[0] for a in bcs_list], axis=0),
                    cp.concatenate([a[1] for a in bcs_list], axis=0),
                    cp.concatenate([a[2] for a in bcs_list], axis=0),
                    cp.concatenate([a[3] for a in bcs_list], axis=0),
                    float(bcs_list[0][18]), float(bcs_list[0][19]),
                    float(bcs_list[0][20]), float(bcs_list[0][21]),
                )

            _rad_gpu_bufs.clear()

            def _reverse_block(blk_tok):
                # One column chunk's reverse.  Its card arrays (the chunk's captured arguments and its
                # g-point bars) are freed when it returns: as a loop body they stayed bound until the
                # next chunk had loaded its own, so two chunks were on the card at once (T127 L40 with
                # 12,500-column chunks ran out of a 15 GB share of the card in this reverse).
                nonlocal lw_col_cursor, sw_col_cursor
                # The RTE tiles' arguments come to the card one tile at a time, and each leaves it after
                # the last tile that reads it (a 2,048-column tile's sources and optical depths are
                # 0.1 GB apiece with 256 g-points; a chunk has dozens of tiles).
                rte_tok = blk_tok["rte"]
                last_use = {}
                for ti, r in enumerate(rte_tok):
                    for a in r:
                        if isinstance(a, tuple) and len(a) == 2 and a[0] == "_RAD_H_":
                            last_use[a[1]] = ti

                def _tile_done(ti):
                    for key in [key for key, t in last_use.items() if t == ti]:
                        _rad_gpu_bufs.pop(key, None)

                blk = {k: (v if k in ("rte_kind", "rte") else
                           (tuple(_from_host_tok(a) for a in v[0]), _from_host_tok(v[1])))
                       for k, v in blk_tok.items()}
                for key in list(_rad_gpu_bufs):    # read outside the tiles too: kept for the block
                    last_use.pop(key, None)
                rte_kind = blk["rte_kind"]
                go_args = blk["rrtmgp_gas_optics"][0]
                is_sw = 1 if rte_kind == "rrtmgp_sw_2stream" else 0
                c_width = int(go_args[34])
                nlay_rad = int(go_args[35])

                if is_sw == 0:
                    col_idx = slice(lw_col_cursor, lw_col_cursor + c_width)
                    lw_col_cursor += c_width
                    up_b_pad = cp.zeros((c_width, nlay_rad + 1), dtype=_rdt)
                    dn_b_pad = cp.zeros((c_width, nlay_rad + 1), dtype=_rdt)
                    up_b_pad[:, :nz + 1] = lw_up_bar_all[col_idx]
                    dn_b_pad[:, :nz + 1] = lw_dn_bar_all[col_idx]
                else:
                    col_idx = sw_daylight_idx[sw_col_cursor:sw_col_cursor + c_width]
                    sw_col_cursor += c_width
                    up_b_pad = cp.zeros((c_width, nlay_rad + 1), dtype=_rdt)
                    dn_b_pad = cp.zeros((c_width, nlay_rad + 1), dtype=_rdt)
                    up_b_pad[:, :nz + 1] = sw_up_bar_all[col_idx]
                    dn_b_pad[:, :nz + 1] = sw_dn_bar_all[col_idx]

                # Reverse RTE tiles
                play_p = go_args[0]
                plev_p = go_args[1]
                tlay_p = go_args[2]
                vmr_p = go_args[3]
                iatm_p, jt_p, jp_p, ftemp_p, fpress_p = go_args[4:9]
                go_tables = go_args[9:32]
                go_scalars = tuple(int(x) for x in go_args[34:48])

                play_pb = cp.zeros(play_p.shape, dtype=_rdt)
                plev_pb = cp.zeros(plev_p.shape, dtype=_rdt)
                tlay_pb = cp.zeros(tlay_p.shape, dtype=_rdt)
                tlev_pb = cp.zeros((c_width, nlay_rad + 1), dtype=_rdt)
                vmr_pb = cp.zeros(vmr_p.shape, dtype=_rdt)
                ftemp_pb = cp.zeros(ftemp_p.shape, dtype=_rdt)
                fpress_pb = cp.zeros(fpress_p.shape, dtype=_rdt)

                co_args = blk["rrtmgp_cloud_optics"][0] if "rrtmgp_cloud_optics" in blk else None
                cld_tau_b = cp.zeros(co_args[10].shape, dtype=_rdt) if co_args is not None else None
                cld_ssa_b = cp.zeros(co_args[11].shape, dtype=_rdt) if co_args is not None else None
                cld_asy_b = cp.zeros(co_args[12].shape, dtype=_rdt) if co_args is not None else None

                if is_sw == 0:
                    tau_gas_b = cp.zeros(go_args[32].shape, dtype=_rdt)
                    sub_c0 = 0
                    prev_rncol = 0
                    first_tile = True
                    for ti, rargs_tok in enumerate(rte_tok):
                        rargs = tuple(_from_host_tok(a) for a in rargs_tok)
                        # rrtmgp_lw_noscat args (47 args)
                        (tau_r, lay_s, lev_s, sfc_s, sfc_em, inc_f, _fup, _fdn,
                         r_ncol, r_nlay, r_ngpt, r_gpt0, r_tile, r_top, r_wf,
                         fz_t, fz_s, fz_g, fz_gb, fz_mk, fz_nb, fz_on, fz_hm,
                         pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr,
                         pk_iatm, pk_jt, pk_jp, pk_ft, pk_fp,
                         pk_tref, pk_vref, pk_flav, pk_gpflav, pk_gpband,
                         pk_pf, pk_tp,
                         pk_nt, pk_nf, pk_nb, pk_ns, pk_na, pk_npt, pk_on) = rargs
                        rn = int(r_ncol)
                        if int(r_gpt0) == 0:
                            if not first_tile:
                                sub_c0 += prev_rncol
                            first_tile = False
                            prev_rncol = rn
                        sub_sl = slice(sub_c0, sub_c0 + rn)
                        sub_col_idx = slice(col_idx.start + sub_c0, col_idx.start + sub_c0 + rn)
                        fz_tup = (fz_t, fz_s, fz_g, fz_gb, fz_mk, int(fz_nb), int(fz_on), int(fz_hm))
                        pk_tup = (
                            pk_play, pk_tlay, pk_tlev, pk_tsfc, pk_vmr,
                            pk_iatm, pk_jt, pk_jp, pk_ft, pk_fp,
                            pk_tref, pk_vref, pk_flav, pk_gpflav, pk_gpband, pk_pf, pk_tp,
                            int(pk_nt), int(pk_nf), int(pk_nb), int(pk_ns), int(pk_na), int(pk_npt), int(pk_on),
                        )
                        out_lw_adj = rad.lw_noscat_adj(
                            tau_r, lay_s, lev_s, sfc_s, sfc_em, inc_f,
                            up_b_pad[sub_sl], dn_b_pad[sub_sl],
                            (rn, int(r_nlay), int(r_ngpt), int(r_gpt0), int(r_tile), int(r_top), int(r_wf)),
                            fz_tup, pk_tup, fp64=(ad_precision == 'float64'),
                        )
                        tau_gas_b[sub_sl] += out_lw_adj["tau"]
                        if "sfc_emis" in out_lw_adj:
                            emis_bar[sub_col_idx] += cp.sum(out_lw_adj["sfc_emis"], axis=1)
                        if int(fz_on) and cld_tau_b is not None:
                            cld_tau_b[sub_sl] += out_lw_adj["fz_cld_tau"]
                            cld_ssa_b[sub_sl] += out_lw_adj["fz_cld_ssa"]
                        if int(pk_on):
                            tlay_pb[sub_sl] += out_lw_adj["pk_tlay"]
                            tlev_pb[sub_sl] += out_lw_adj["pk_tlev"]
                            tsfc_bar[sub_col_idx] += out_lw_adj["pk_tsfc"]
                            vmr_pb[sub_sl] += out_lw_adj["pk_vmr"]
                            ftemp_pb[sub_sl] += out_lw_adj["pk_ftemp"]
                            fpress_pb[sub_sl] += out_lw_adj["pk_fpress"]
                        rargs = tau_r = lay_s = lev_s = sfc_s = sfc_em = inc_f = _fup = _fdn = None
                        fz_t = fz_s = fz_g = fz_gb = fz_mk = fz_tup = pk_tup = out_lw_adj = None
                        pk_play = pk_tlay = pk_tlev = pk_tsfc = pk_vmr = pk_iatm = pk_jt = pk_jp = None
                        pk_ft = pk_fp = pk_tref = pk_vref = pk_flav = pk_gpflav = pk_gpband = pk_pf = pk_tp = None
                        _tile_done(ti)

                    b_play_g, b_plev_g, b_tlay_g, b_vmr_g, b_ftemp_g, b_fpress_g = rad.gas_optics_adj(
                        play_p, plev_p, tlay_p, vmr_p, iatm_p, jt_p, jp_p, ftemp_p, fpress_p,
                        tau_gas_b, None, go_tables, go_scalars, fp64=(ad_precision == 'float64'),
                    )
                else:
                    tau_gas_b = cp.zeros(go_args[32].shape, dtype=_rdt)
                    ssa_gas_b = cp.zeros(go_args[33].shape, dtype=_rdt)
                    sub_c0 = 0
                    prev_rncol = 0
                    first_tile = True
                    for ti, rargs_tok in enumerate(rte_tok):
                        rargs = tuple(_from_host_tok(a) for a in rargs_tok)
                        # rrtmgp_sw_2stream args: 18 core + 8 fz (+ optional 4 fa)
                        (tau_r, ssa_r, g_r, mu0_r, alb_d, alb_f, inc_r, _fup, _fdn, _fdir,
                         r_ncol, r_nlay, r_ngpt, r_gpt0, r_tile, r_top, r_zg, r_wf,
                         fz_t, fz_s, fz_g, fz_gb, fz_mk, fz_nb, fz_on, fz_hm) = rargs[:26]
                        rn = int(r_ncol)
                        if int(r_gpt0) == 0:
                            if not first_tile:
                                sub_c0 += prev_rncol
                            first_tile = False
                            prev_rncol = rn
                        sub_sl = slice(sub_c0, sub_c0 + rn)
                        sub_col_idx = col_idx[sub_sl]
                        fz_tup = (fz_t, fz_s, fz_g, fz_gb, fz_mk, int(fz_nb), int(fz_on), int(fz_hm))
                        if len(rargs) >= 30:
                            fa_t, fa_s, fa_g, fa_on = rargs[26:30]
                            fa_tup = (fa_t, fa_s, fa_g, int(fa_on))
                        else:
                            z1 = cp.zeros((1,), dtype=cp.float32)
                            fa_tup = (z1, z1, z1, 0)
                        b_dir_zero = cp.zeros((rn, nlay_rad + 1), dtype=_rdt)
                        out_sw_adj = rad.sw_2stream_adj(
                            tau_r, ssa_r, g_r, mu0_r, alb_d, alb_f, inc_r,
                            up_b_pad[sub_sl], dn_b_pad[sub_sl], b_dir_zero,
                            (rn, int(r_nlay), int(r_ngpt), int(r_gpt0), int(r_tile), int(r_top), int(r_zg), int(r_wf)),
                            fz_tup, fa_tup, fp64=(ad_precision == 'float64'),
                        )
                        tau_gas_b[sub_sl] += out_sw_adj["tau"]
                        ssa_gas_b[sub_sl] += out_sw_adj["ssa"]
                        if "sfc_alb_dir" in out_sw_adj:
                            alb_bar[sub_col_idx] += cp.sum(out_sw_adj["sfc_alb_dir"], axis=1)
                        if "sfc_alb_dif" in out_sw_adj:
                            alb_bar[sub_col_idx] += cp.sum(out_sw_adj["sfc_alb_dif"], axis=1)
                        if int(fz_on) and cld_tau_b is not None:
                            cld_tau_b[sub_sl] += out_sw_adj["fz_cld_tau"]
                            cld_ssa_b[sub_sl] += out_sw_adj["fz_cld_ssa"]
                            cld_asy_b[sub_sl] += out_sw_adj["fz_cld_asy"]
                        rargs = tau_r = ssa_r = g_r = mu0_r = alb_d = alb_f = inc_r = _fup = _fdn = _fdir = None
                        fz_t = fz_s = fz_g = fz_gb = fz_mk = fz_tup = fa_tup = out_sw_adj = b_dir_zero = None
                        fa_t = fa_s = fa_g = None
                        _tile_done(ti)

                    b_play_g, b_plev_g, b_tlay_g, b_vmr_g, b_ftemp_g, b_fpress_g = rad.gas_optics_adj(
                        play_p, plev_p, tlay_p, vmr_p, iatm_p, jt_p, jp_p, ftemp_p, fpress_p,
                        tau_gas_b, ssa_gas_b, go_tables, go_scalars, fp64=(ad_precision == 'float64'),
                    )

                play_pb += b_play_g
                plev_pb += b_plev_g
                tlay_pb += b_tlay_g
                vmr_pb += b_vmr_g
                ftemp_pb += b_ftemp_g
                fpress_pb += b_fpress_g

                # Reverse interpolation_prepass
                if "rrtmgp_interpolation_prepass" in blk:
                    ip_a = blk["rrtmgp_interpolation_prepass"][0]
                    b_play_ip, b_tlay_ip = rad.interpolation_prepass_adj(
                        ip_a[0], ftemp_pb, fpress_pb, ip_a[2], ip_a[3], fp64=(ad_precision == 'float64'),
                    )
                    play_pb += b_play_ip
                    tlay_pb += b_tlay_ip

                # Reverse gas_vmr_fill & cam_ozone
                qv_pb = cp.zeros((c_width, nlay_rad), dtype=_rdt)
                if "rrtmgp_gas_vmr_fill" in blk:
                    vf_a = blk["rrtmgp_gas_vmr_fill"][0]
                    b_qv_vf, b_o3_vf = rad.gas_vmr_fill_adj(
                        vmr_pb, vf_a[2], float(vf_a[5]), int(vf_a[6]), int(vf_a[7]), fp64=(ad_precision == 'float64'),
                    )
                    qv_pb += b_qv_vf
                    if "cam_ozone" in blk:
                        o3_a = blk["cam_ozone"][0]
                        b_play_o3 = rad.cam_ozone_adj(
                            o3_a[0], b_o3_vf, int(o3_a[3]), o3_a[4], o3_a[5], o3_a[7], o3_a[9],
                            fp64=(ad_precision == 'float64'),
                        )
                        play_pb += b_play_o3

                # Reverse cloud_optics & bound_cloud_sizes
                if co_args is not None and cld_tau_b is not None:
                    if _reg.current().cloud_fraction == "held":
                        # option (off by default): no cloud-optics derivative in partial-cloud layers
                        cf_c = _core_rrtmgp.cal_cldfra1(
                            cp.ascontiguousarray(qv_0.reshape(nz, ncol).T[col_idx]),
                            cp.ascontiguousarray(qc_0.reshape(nz, ncol).T[col_idx]),
                            cp.ascontiguousarray(qi_0.reshape(nz, ncol).T[col_idx]),
                            cp.ascontiguousarray(qs_0.reshape(nz, ncol).T[col_idx]),
                            cp.ascontiguousarray(temp_0.reshape(nz, ncol).T[col_idx]),
                            cp.ascontiguousarray(p_full_0.reshape(nz, ncol).T[col_idx]))
                        w_cld = _reg.cloud_edge_weight(cf_c).astype(cld_tau_b.dtype)
                        for _b in (cld_tau_b, cld_ssa_b, cld_asy_b):
                            _b[:, :nz, :] *= w_cld[:, :, None]
                            if nlay_rad > nz:
                                _b[:, nz:, :] = 0
                    co_scalars = (
                        int(co_args[13]), int(co_args[14]), int(co_args[15]),
                        int(co_args[16]), int(co_args[17]),
                        float(co_args[18]), float(co_args[19]),
                        float(co_args[20]), float(co_args[21]),
                    )
                    clwp_pb, ciwp_pb, reliq_pb, dgice_pb = rad.cloud_optics_adj(
                        co_args[0], co_args[1], co_args[2], co_args[3],
                        *co_args[4:10],
                        cld_tau_b, cld_ssa_b, cld_asy_b, co_scalars, fp64=(ad_precision == 'float64'),
                    )
                    if bcs_full is not None:
                        clwp_m_b, ciwp_m_b, reliq_m_b, dgice_m_b = rad.bound_cloud_sizes_adj(
                            bcs_full[0][col_idx], bcs_full[1][col_idx], bcs_full[2][col_idx], bcs_full[3][col_idx],
                            clwp_pb[:, :nz], ciwp_pb[:, :nz], reliq_pb[:, :nz], dgice_pb[:, :nz],
                            bcs_full[4], bcs_full[5], bcs_full[6], bcs_full[7],
                            fp64=(ad_precision == 'float64'),
                        )
                    else:
                        clwp_m_b = clwp_pb[:, :nz]
                        ciwp_m_b = ciwp_pb[:, :nz]
                        reliq_m_b = reliq_pb[:, :nz]
                    # the liquid radius the cloud optics read (Morrison's effc, or WRF's relcalc radius)
                    reliq_m_bar[col_idx] += reliq_m_b

                    # Reverse hydrometeor_paths (clwp = qc * dp * (1000/g) / incloud; ciwp = (qi+qs) * dp * (1000/g) / incloud)
                    # Note: cal_cldfra1 uses model qc, qi, qs, qv, tlay, play
                    qc_c = cp.ascontiguousarray(qc_0.reshape(nz, ncol).T[col_idx])
                    qi_c = cp.ascontiguousarray(qi_0.reshape(nz, ncol).T[col_idx])
                    qs_c = cp.ascontiguousarray(qs_0.reshape(nz, ncol).T[col_idx])
                    qv_c = cp.ascontiguousarray(qv_0.reshape(nz, ncol).T[col_idx])
                    t_c = cp.ascontiguousarray(temp_0.reshape(nz, ncol).T[col_idx])
                    p_c = cp.ascontiguousarray(p_full_0.reshape(nz, ncol).T[col_idx])
                    dp_c = dp_col[col_idx]
                    cldfra_c = _core_rrtmgp.cal_cldfra1(qv_c, qc_c, qi_c, qs_c, t_c, p_c)
                    incloud_c = cp.maximum(np.float32(0.01), cldfra_c)
                    mp_fac = np.float32(1000.0 / 9.80665) * dp_c / incloud_c
                    qc_m_bar[col_idx] += clwp_m_b * mp_fac
                    qi_m_bar[col_idx] += ciwp_m_b * mp_fac
                    qs_m_bar[col_idx] += ciwp_m_b * mp_fac
                    dp_bar_col[col_idx] += (clwp_m_b * qc_c + ciwp_m_b * (qi_c + qs_c)) * np.float32(1000.0 / 9.80665) / incloud_c
                    # the paths are per unit cloud fraction: their derivative through the
                    # Xu-Randall fraction (cal_cldfra1) where the fraction is above its 0.01 floor
                    if _reg.current().cloud_fraction != "held":
                        incloud_b = -(clwp_m_b * qc_c + ciwp_m_b * (qi_c + qs_c)) * mp_fac / incloud_c
                        cldfra_b = cp.where(cldfra_c > np.float32(0.01), incloud_b, _rdt(0.0))
                        b_qv_cf, b_qc_cf, b_qi_cf, b_qs_cf, b_t_cf, b_p_cf = _rcad.cal_cldfra1_adj(
                            qv_c, qc_c, qi_c, qs_c, t_c, p_c, cldfra_b, out_dtype=_rdt)
                        qv_m_bar[col_idx] += b_qv_cf
                        qc_m_bar[col_idx] += b_qc_cf
                        qi_m_bar[col_idx] += b_qi_cf
                        qs_m_bar[col_idx] += b_qs_cf
                        tlay_m_bar[col_idx] += b_t_cf
                        play_m_bar[col_idx] += b_p_cf

                # Reverse _extend_above_model_profile:
                # Above-model layers shift climatology by tlev[:, nz], so all upper tlay_pb and tlev_pb add to tlev_pb[:, nz]!
                if nlay_rad > nz:
                    tlev_pb[:, nz] += cp.sum(tlay_pb[:, nz:], axis=1) + cp.sum(tlev_pb[:, nz + 1:], axis=1)
                    # Top-layer qv is copied into upper layers in LW/SW extension
                    qv_pb[:, nz - 1] += cp.sum(qv_pb[:, nz:], axis=1)

                # Reverse _interface_temperatures on model layers [:nz]
                play_c = cp.ascontiguousarray(p_full_0.reshape(nz, ncol).T[col_idx])
                plev_c = cp.ascontiguousarray(p_half_0.reshape(nz + 1, ncol).T[col_idx])
                tlay_c = cp.ascontiguousarray(temp_0.reshape(nz, ncol).T[col_idx])
                # Cold floor [120, 160) K
                tlev_c = _core_rrtmgp._interface_temperatures(play_c, plev_c, tlay_c)
                tlev_unfloored_b = cp.where((tlev_c >= 120.0) & (tlev_c < 160.0), np.float32(0.0), tlev_pb[:, :nz + 1])
                tlay_unfloored_b = cp.where((tlay_c >= 120.0) & (tlay_c < 160.0), np.float32(0.0), tlay_pb[:, :nz])
                pb_it, plb_it, tb_it = _interface_temperatures_adj(play_c, plev_c, tlay_c, tlev_unfloored_b)

                play_m_bar[col_idx] += play_pb[:, :nz] + pb_it
                plev_m_bar[col_idx] += plev_pb[:, :nz + 1] + plb_it
                tlay_m_bar[col_idx] += tlay_unfloored_b + tb_it
                qv_m_bar[col_idx] += qv_pb[:, :nz]

            for blk_tok in blocks:
                if "rrtmgp_gas_optics" not in blk_tok:
                    continue
                _rad_gpu_bufs.clear()     # the block before is done: its buffers leave the card
                _reverse_block(blk_tok)
            _rad_gpu_bufs.clear()
            _rad_host_bufs.clear()     # reversed once: the capture (and its spill files) can go
            _rad_store.close()

            # Add dp_bar_col (dp = plev[:, :-1] - plev[:, 1:] since bottom-up p_half decreases with k!)
            plev_m_bar[:, :-1] += dp_bar_col
            plev_m_bar[:, 1:] -= dp_bar_col

            # the liquid radius back to what it was made from
            reliq_grid = cp.ascontiguousarray(reliq_m_bar.T).reshape(nz, ny, nx)
            if runtime.options.radiation_liquid_radius != "scheme":
                ice_rc = batch_snap.surface.sea_ice_fraction
                if ice_rc is None:
                    ice_rc = cp.zeros((ny, nx), dtype=cp.float32)
                b_t_rc, b_snow_rc = _rcad.wrf_relcalc_adj(
                    temp_0, np.float32(2.0) - runtime._xland(batch_snap), ice_rc,
                    persistent_snap.arrays["noah_snow"], reliq_grid, out_dtype=_rdt)
                v_temp.acc_grad(b_t_rc)
                if v_noah_snow is not None:
                    v_noah_snow.acc_grad(b_snow_rc)
            elif v_effc is not None:
                v_effc.acc_grad(reliq_grid)

            # Scatter column bars back to (nz, ny, nx) / (ny, nx)
            v_p_full.acc_grad(cp.ascontiguousarray(play_m_bar.T).reshape(nz, ny, nx))
            v_p_half.acc_grad(cp.ascontiguousarray(plev_m_bar.T).reshape(nz + 1, ny, nx))
            v_temp.acc_grad(cp.ascontiguousarray(tlay_m_bar.T).reshape(nz, ny, nx))
            v_exner.acc_grad(cp.ascontiguousarray(exner_bar_col.T).reshape(nz, ny, nx))
            v_qv.acc_grad(cp.ascontiguousarray(qv_m_bar.T).reshape(nz, ny, nx))
            v_qc.acc_grad(cp.ascontiguousarray(qc_m_bar.T).reshape(nz, ny, nx))
            v_qi.acc_grad(cp.ascontiguousarray(qi_m_bar.T).reshape(nz, ny, nx))
            v_qs.acc_grad(cp.ascontiguousarray(qs_m_bar.T).reshape(nz, ny, nx))
            v_tsk.acc_grad(tsfc_bar.reshape(ny, nx))
            v_emis.acc_grad(emis_bar.reshape(ny, nx))
            v_alb.acc_grad(alb_bar.reshape(ny, nx))

        tape.record("rrtmgp_radiation", _bwd_rrtmgp, out_vars=(out_rthlw, out_rthsw, out_swdn, out_glw, out_lwupb, out_gsw, out_olr, out_swupt, out_swdnt))
        phys_vars["rad_rthratenlw"] = out_rthlw
        phys_vars["rad_rthratensw"] = out_rthsw
        phys_vars["swdown"] = out_swdn
        phys_vars["glw"] = out_glw
        phys_vars["lwupb"] = out_lwupb
        phys_vars["gsw"] = out_gsw
        phys_vars["olr"] = out_olr
        phys_vars["swupt"] = out_swupt
        phys_vars["swdnt"] = out_swdnt
        for acc_k, plane_k in RADIATION_ACCUMULATORS.items():
            if acc_k in phys_vars and plane_k in phys_vars:
                phys_vars[acc_k] = phys_vars[acc_k] + np.float32(dt_s) * phys_vars[plane_k]
            elif acc_k in phys_vars and plane_k == "swupb":
                phys_vars[acc_k] = phys_vars[acc_k] + np.float32(dt_s) * (phys_vars["swdown"] - phys_vars["gsw"])
        if "coszen" in persistent_snap.arrays:
            phys_vars["coszen"] = Var(persistent_snap.arrays["coszen"].copy())
        if "cldfra_total" in persistent_snap.arrays:
            phys_vars["cldfra_total"] = Var(persistent_snap.arrays["cldfra_total"].copy())
    else:
        # Held radiation planes still accumulate time integrals
        for acc_k, plane_k in RADIATION_ACCUMULATORS.items():
            if acc_k in phys_vars and plane_k in phys_vars:
                phys_vars[acc_k] = phys_vars[acc_k] + np.float32(dt_s) * phys_vars[plane_k]
            elif acc_k in phys_vars and plane_k == "swupb":
                phys_vars[acc_k] = phys_vars[acc_k] + np.float32(dt_s) * (phys_vars["swdown"] - phys_vars["gsw"])

    # Apply radiative heating (exact Var ops!)
    heating = phys_vars["rad_rthratenlw"] + phys_vars["rad_rthratensw"]
    batch_vars["theta"] = batch_vars["theta"] + np.float32(dt_s) * heating
    batch_vars["temperature"] = batch_vars["theta"] * batch_vars["exner"]
    return due, dict(persistent_snap.metadata)


# ---------------------------------------------------------------------------
# P2: Surface Layer (sfclay_column)
# ---------------------------------------------------------------------------
def _sfclay_step_ad(
    tape: RecordingTape,
    runtime,
    batch_vars: dict[str, Var],
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    dz: Var,
    xland: cp.ndarray,
    lakemask: cp.ndarray,
    vegfra: cp.ndarray,
    v_mavail: Var,
    v_tsk: Var,
    frozen: cp.ndarray,
    bundle_template: ArwenGlobalState,
    meta: dict,
    ad_precision: str = 'float32',
) -> None:
    water = xland >= np.float32(1.5)
    mavail = cp.ascontiguousarray(v_mavail.val, dtype=cp.float32)

    v_u0 = batch_vars["u"][0]
    v_v0 = batch_vars["v"][0]
    v_t0 = batch_vars["temperature"][0]
    v_q0 = batch_vars["qv"][0]
    v_p0 = batch_vars["p_full"][0]
    v_dz0 = dz[0]
    v_psfc = batch_vars["p_half"][0]
    v_pblh = phys_vars["pblh"]
    v_znt = sfc_vars["roughness_m"]
    v_ust = phys_vars["ust"]
    v_mol = phys_vars["mol"]
    v_hfx = phys_vars["hfx"]
    v_qfx = phys_vars["qfx"]
    v_qsfc = phys_vars["qsfc"]
    v_zol = phys_vars["zol"]

    inputs_val = {
        "u": v_u0.val.copy(), "v": v_v0.val.copy(), "t": v_t0.val.copy(), "qv": v_q0.val.copy(),
        "p": v_p0.val.copy(), "dz8w": v_dz0.val.copy(), "psfc": v_psfc.val.copy(),
        "tsk": cp.ascontiguousarray(v_tsk.val, dtype=cp.float32).copy(),
        "pblh": v_pblh.val.copy(), "mavail": mavail, "vegfra": vegfra,
        "znt": v_znt.val.copy(), "ust": v_ust.val.copy(), "mol": v_mol.val.copy(),
        "hfx": v_hfx.val.copy(), "qfx": v_qfx.val.copy(), "qsfc": v_qsfc.val.copy(), "zol": v_zol.val.copy(),
        "xland": xland, "lakemask": lakemask,
    }
    scalars = {
        "dx": float(runtime.options.dx_m),
        "option": int(runtime.options.sfclay_option),
        "isfflx": 1,
        "isftcflx": 3 if getattr(runtime.options, "sfclay_ocean_roughness", "charnock") == "coare35" else 0,
        "iz0tlnd": int(getattr(runtime.options, "sfclay_iz0tlnd", 0)),
    }
    outs_val = psgad.sfclay_column_fwd(inputs_val, scalars)

    sfclay_out_keys = (
        "znt", "ust", "mol", "hfx", "qfx", "qsfc", "zol", "wspd",
        "br", "fm", "fh", "u10", "v10", "chs", "chs2", "cqs2", "qgh",
        "t2", "th2", "q2",
    )
    out_vars = {k: tape.var(outs_val[k].copy(), requires_grad=True, name=f"sf_{k}") for k in sfclay_out_keys}

    in_var_map = {
        "u": v_u0, "v": v_v0, "t": v_t0, "qv": v_q0, "p": v_p0, "dz8w": v_dz0,
        "psfc": v_psfc, "tsk": v_tsk, "pblh": v_pblh, "mavail": v_mavail,
        "znt": v_znt, "ust": v_ust, "mol": v_mol, "hfx": v_hfx, "qfx": v_qfx,
        "qsfc": v_qsfc, "zol": v_zol,
    }

    def _bwd_sfclay():
        ob = {k: out_vars[k].grad for k in sfclay_out_keys if out_vars[k].grad is not None}
        if not ob:
            return
        if ad_precision == 'float64':
            in_bars = psgad.sfclay_column_adj(_cast_dict_f64(inputs_val), _cast_dict_f64(ob), scalars)
        else:
            in_bars = psgad.sfclay_column_adj(inputs_val, ob, scalars)
        for k, var_obj in in_var_map.items():
            if k in in_bars:
                var_obj.acc_grad(in_bars[k])

    tape.record("sfclay_column", _bwd_sfclay)

    for k in ("znt", "ust", "mol", "hfx", "qfx", "qsfc", "zol", "wspd",
              "br", "fm", "fh", "u10", "v10", "chs", "chs2", "cqs2", "qgh", "t2", "th2"):
        phys_vars[k] = out_vars[k]

    def _lead_tile():
        # the open water of a partial pack as its own surface-layer tile (_lead_tile_step)
        shape = v_u0.shape
        l_vars = {
            "u": v_u0, "v": v_v0, "t": v_t0, "qv": v_q0, "p": v_p0, "dz8w": v_dz0, "psfc": v_psfc,
            "pblh": phys_vars["pblh"], "znt": phys_vars["lead_znt"], "ust": phys_vars["lead_ust"],
            "mol": phys_vars["lead_mol"], "hfx": phys_vars["lead_hfx"], "qfx": phys_vars["lead_qfx"],
            "qsfc": phys_vars["lead_qsfc"], "zol": phys_vars["lead_zol"],
        }
        l_val = {
            **{k: v.val.copy() for k, v in l_vars.items()},
            "tsk": cp.full(shape, np.float32(_frozen_sfc.SEA_ICE_BOTTOM_K), dtype=cp.float32),
            "mavail": cp.ones(shape, dtype=cp.float32),
            "vegfra": vegfra,
            "xland": cp.full(shape, np.float32(2.0), dtype=cp.float32),
            "lakemask": lakemask,
        }
        l_outs = psgad.sfclay_column_fwd(l_val, scalars)
        l_keys = ("znt", "ust", "mol", "zol", "qsfc", "hfx", "qfx", "chs2", "cqs2")
        l_out_vars = {k: tape.var(l_outs[k].copy(), requires_grad=True, name=f"sf_lead_{k}") for k in l_keys}

        def _bwd_lead():
            ob = {k: l_out_vars[k].grad for k in l_keys if l_out_vars[k].grad is not None}
            if not ob:
                return
            if ad_precision == 'float64':
                ib = psgad.sfclay_column_adj(_cast_dict_f64(l_val), _cast_dict_f64(ob), scalars)
            else:
                ib = psgad.sfclay_column_adj(l_val, ob, scalars)
            for k, var_obj in l_vars.items():
                if k in ib:
                    var_obj.acc_grad(ib[k])

        tape.record("sfclay_lead_tile", _bwd_lead)
        return l_out_vars

    fsad.after_sfclay(runtime, batch_vars, phys_vars, bundle_template, meta, frozen, _lead_tile)
    # q2 is converted to specific humidity: q2 / (1 + q2)
    phys_vars["q2"] = out_vars["q2"] / (np.float32(1.0) + out_vars["q2"])
    # Water columns carry sfclay's znt in surface.roughness_m; land keeps Noah's
    sfc_vars["roughness_m"] = v_where(water, out_vars["znt"], sfc_vars["roughness_m"])


# ---------------------------------------------------------------------------
# P3: Noah LSM (noah_column)
# ---------------------------------------------------------------------------
def _noah_step_ad(
    tape: RecordingTape,
    runtime,
    batch_vars: dict[str, Var],
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    dz: Var,
    xland: cp.ndarray,
    bundle_template: ArwenGlobalState,
    meta: dict,
    time_s: float,
    frozen: cp.ndarray,
    seaice: cp.ndarray,
    lake: cp.ndarray,
    ad_precision: str = 'float32',
) -> tuple[bool, dict]:
    land = xland < np.float32(1.5)
    bucket = runtime._bucket(time_s, runtime.options.land_surface_interval_s)
    due = bucket != int(meta["last_land_bucket"])
    if not due:
        if meta.get("last_land_time_s") is not None:
            for name in NOAH_HELD_FLUX_FIELDS:
                phys_vars[name] = v_where(land, phys_vars["noah_" + name], phys_vars[name])
        return False, meta

    previous = meta.get("last_land_time_s")
    elapsed = runtime.options.land_surface_interval_s
    if previous is not None:
        measured = float(time_s) - float(previous)
        if measured > 0.0:
            elapsed = measured

    land_frac = bundle_template.surface.land_fraction
    stores_before = _priced_land_stores_var(sfc_vars, phys_vars, land_frac)
    runoff_before = _priced_runoff_var(phys_vars, land_frac)

    # Build Noah input Vars (exact expressions from native_runtime._noah_fields)
    v_psfc = batch_vars["p_half"][0]
    v_sfcprs = np.float32(0.5) * (batch_vars["p_half"][0] + batch_vars["p_half"][1])
    v_sfctmp = batch_vars["temperature"][0]
    v_qv1 = batch_vars["qv"][0]
    v_dz8w1 = dz[0]
    v_rainbl = phys_vars["land_rainbl"]
    v_sr = (phys_vars["land_snowbl"] + phys_vars["land_graupelbl"]) / v_maximum(v_rainbl, np.float32(1.0e-12))

    # Build real snapshot batch & persistent to invoke the engine's own runtime._land_step while capturing 77 raw args!
    batch_snap, pers_snap = _build_native_batch_snapshot(
        runtime._model_ref, batch_vars, Var(cp.ones_like(batch_vars["qv"].val)),
        sfc_vars, phys_vars, bundle_template, meta, elapsed, time_s,
    )
    captured_noah = {}

    def _noah_observer(mod_name, ker_name, k):
        if mod_name == "noah" and ker_name == "noah_column":
            def _call(grid, block, args, **kw):
                in_dict, static_d, cfg_d = nad.unpack_raw_launch_args(args)
                captured_noah["inputs"] = {nm: a.copy() for nm, a in in_dict.items()}
                captured_noah["static"] = static_d
                captured_noah["cfg"] = cfg_d
                res = k(grid, block, args, **kw)
                captured_noah["outputs"] = {nm: args[i + 2].copy() for i, nm in enumerate(nad.ALL_FLOAT_FIELDS)}
                return res
            return _call
        return k

    with _launch_observer.attached(_noah_observer):
        runtime._land_step(batch_snap, pers_snap)
    if "outputs" not in captured_noah:
        raise RuntimeError("the land step did not launch noah_column through the kernel loader; "
                           "the Noah adjoint cannot record it")

    noah_outs_val = captured_noah["outputs"]
    noah_in_val = captured_noah["inputs"]
    noah_static = captured_noah["static"]
    noah_cfg = captured_noah["cfg"]

    # Map Noah float inputs to our Var nodes!
    noah_in_vars: dict[str, Var] = {
        "psfc": v_psfc, "sfcprs": v_sfcprs, "sfctmp": v_sfctmp, "qv1": v_qv1,
        "qgh": phys_vars["qgh"], "dz8w1": v_dz8w1, "glw": phys_vars["glw"], "swdown": phys_vars["swdown"],
        "rainbl": v_rainbl, "sr": v_sr,
        "chs": phys_vars["chs"], "cqs2": phys_vars["cqs2"], "chs2": phys_vars["chs2"], "rib": phys_vars["br"],
        "embck": sfc_vars["emissivity"],
        "tsk": sfc_vars["temperature_k"], "hfx": phys_vars["hfx"], "qfx": phys_vars["qfx"],
        "lh": phys_vars["noah_lh"], "grdflx": phys_vars["noah_grdflx"], "qsfc": phys_vars["qsfc"],
        "canwat": phys_vars["noah_canwat"], "snow": phys_vars["noah_snow"],
        "snowc": phys_vars["noah_snowc"], "snowh": phys_vars["noah_snowh"],
        "albedo": sfc_vars["albedo"], "emiss": sfc_vars["emissivity"],
        "znt": sfc_vars["roughness_m"], "z0": sfc_vars["roughness_m"],
        "sfcrunoff": phys_vars["noah_sfcrunoff"], "udrunoff": phys_vars["noah_udrunoff"],
        "smois": phys_vars["noah_smois"], "tslb": phys_vars["noah_tslb"],
        "sh2o": phys_vars["noah_sh2o"], "smcrel": phys_vars["noah_smcrel"],
    }
    # the carried snow age, read and written back by the kernel when snow_ageing is on
    use_snow_age = bool(getattr(runtime.options, "snow_ageing", False)) and (NOAH_SNOW_AGE in phys_vars)
    if use_snow_age:
        noah_in_vars["snotime"] = phys_vars[NOAH_SNOW_AGE]
    noah_out_keys = (
        "tsk", "albedo", "emiss", "znt", "tslb", "smois", "sh2o", "smcrel",
        "hfx", "qfx", "qsfc", "lh", "grdflx", "canwat", "snow", "snowc", "snowh",
        "sfcrunoff", "udrunoff",
    ) + (("snotime",) if use_snow_age else ())
    out_vars = {k: tape.var(noah_outs_val[k].copy(), requires_grad=True, name=f"noah_{k}") for k in noah_out_keys}

    def _bwd_noah():
        ob = {k: out_vars[k].grad for k in noah_out_keys if out_vars[k].grad is not None}
        if not ob:
            return
        if ad_precision == 'float64':
            in_bars = nad.noah_column_adj(
                _cast_dict_f64(noah_in_val), _cast_dict_f64(ob), static=noah_static, cfg=noah_cfg,
                active_inputs=list(noah_in_vars.keys()), dtype=np.float64,
            )
        else:
            in_bars = nad.noah_column_adj(
                noah_in_val, ob, static=noah_static, cfg=noah_cfg,
                active_inputs=list(noah_in_vars.keys()),
            )
        for k, v_obj in noah_in_vars.items():
            if k in in_bars:
                v_obj.acc_grad(in_bars[k])

    tape.record("noah_column", _bwd_noah)

    # Restore skipped columns on 3D soil arrays WITHOUT mutating out_vars captured by _bwd_noah!
    # the columns the kernel skipped, as the runtime masks them (open water, sea ice, land ice)
    skipped = (xland >= np.float32(1.5)) | frozen
    final_out = dict(out_vars)
    for nm in ("smois", "tslb", "smcrel", "sh2o"):
        final_out[nm] = v_where(skipped[None], phys_vars["noah_" + nm], out_vars[nm])

    sfc_vars["temperature_k"] = final_out["tsk"]
    sfc_vars["albedo"] = final_out["albedo"]
    sfc_vars["emissivity"] = final_out["emiss"]
    sfc_vars["roughness_m"] = final_out["znt"]
    sfc_vars["soil_temperature_k"] = final_out["tslb"]
    sfc_vars["soil_water_fraction"] = final_out["smois"]
    phys_vars["znt"] = v_where(~skipped, final_out["znt"], phys_vars["znt"])

    for pkey, nkey in (
        ("hfx", "hfx"), ("qfx", "qfx"), ("qsfc", "qsfc"),
        ("noah_hfx", "hfx"), ("noah_qfx", "qfx"), ("noah_qsfc", "qsfc"),
        ("noah_lh", "lh"), ("noah_grdflx", "grdflx"),
        ("noah_canwat", "canwat"), ("noah_snow", "snow"),
        ("noah_snowc", "snowc"), ("noah_snowh", "snowh"),
        ("noah_smois", "smois"), ("noah_tslb", "tslb"),
        ("noah_sh2o", "sh2o"), ("noah_smcrel", "smcrel"),
        ("noah_sfcrunoff", "sfcrunoff"), ("noah_udrunoff", "udrunoff"),
    ):
        phys_vars[pkey] = final_out[nkey]
    if use_snow_age:
        phys_vars[NOAH_SNOW_AGE] = final_out["snotime"]

    # Book Noah store & runoff changes against surface reservoir water_kg_m2
    stores_after = _priced_land_stores_var(sfc_vars, phys_vars, land_frac)
    runoff_after = _priced_runoff_var(phys_vars, land_frac)
    delta_stores = stores_after - stores_before
    delta_runoff = runoff_after - runoff_before
    sfc_vars["water_kg_m2"] = sfc_vars["water_kg_m2"] - (delta_stores + delta_runoff).astype(sfc_vars["water_kg_m2"].val.dtype)
    if "water_outflow_kg_m2" in phys_vars:
        phys_vars["water_outflow_kg_m2"] = phys_vars["water_outflow_kg_m2"] + delta_runoff
    # Reset land_rainbl/snowbl/graupelbl to 0 after Noah consumes them
    z2d = cp.zeros(sfc_vars["temperature_k"].shape, dtype=cp.float32)
    phys_vars["land_rainbl"] = Var(z2d.copy())
    phys_vars["land_snowbl"] = Var(z2d.copy())
    phys_vars["land_graupelbl"] = Var(z2d.copy())

    # sea ice and land ice (the four-node column), then the inland lakes
    fsad.frozen_surface_step(runtime, batch_vars, sfc_vars, phys_vars, bundle_template, pers_snap, elapsed,
                             frozen, seaice)
    fsad.lake_surface_step(runtime, sfc_vars, phys_vars, bundle_template, elapsed, lake)

    return True, dict(pers_snap.metadata)


# ---------------------------------------------------------------------------
# P4: YSU PBL + KIM-GWDO + Scinocca Non-Orographic GWD
# ---------------------------------------------------------------------------
def _pbl_gwd_step_ad(
    tape: RecordingTape,
    runtime,
    batch_vars: dict[str, Var],
    dry_in: Var,
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    dz: Var,
    xland: cp.ndarray,
    dt_s: float,
    ad_precision: str = 'float32',
) -> dict[str, Any]:
    nz, ny, nx = batch_vars["theta"].shape
    rthraten = phys_vars["rad_rthratenlw"] + phys_vars["rad_rthratensw"]
    v_psfc = batch_vars["p_half"][0]

    # 4a. YSU PBL
    ysu_in_vars = {
        "u": batch_vars["u"], "v": batch_vars["v"], "theta": batch_vars["theta"],
        "qv": batch_vars["qv"], "qc": batch_vars["qc"], "qi": batch_vars["qi"],
        "p": batch_vars["p_full"], "p_interface": batch_vars["p_half"],
        "exner": batch_vars["exner"], "dz": dz, "rthraten": rthraten,
        "psfc": v_psfc, "znt": phys_vars["znt"], "ust": phys_vars["ust"],
        "hfx": phys_vars["hfx"], "qfx": phys_vars["qfx"], "wspd": phys_vars["wspd"],
        "br": phys_vars["br"], "psim": phys_vars["fm"], "psih": phys_vars["fh"],
        "u10": phys_vars["u10"], "v10": phys_vars["v10"],
    }
    ysu_in_val = {k: v.val.copy() for k, v in ysu_in_vars.items()}
    ysu_in_val["xland"] = xland
    length_flag = 0 if getattr(runtime.options, "ysu_free_atmosphere_mixing_length", "wrf-layer") in ("wrf", "wrf-layer") else 1
    ysu_scalars = {
        "dt": float(dt_s),
        "ysu_topdown_pblmix": int(runtime.options.ysu_topdown_pblmix),
        "free_atmosphere_length": int(length_flag),
    }
    ysu_outs_val = psgad.ysu_column_fwd(ysu_in_val, ysu_scalars)
    ysu_keys = ("du", "dv", "dtheta", "dqv", "dqc", "dqi", "hpbl")
    ysu_out_vars = {k: tape.var(ysu_outs_val[k].copy(), requires_grad=True, name=f"ysu_{k}") for k in ysu_keys}

    def _bwd_ysu():
        ob = {k: ysu_out_vars[k].grad for k in ysu_keys if ysu_out_vars[k].grad is not None}
        if not ob:
            return
        if ad_precision == 'float64':
            in_bars = psgad.ysu_column_adj(_cast_dict_f64(ysu_in_val), _cast_dict_f64(ob), ysu_scalars)
        else:
            in_bars = psgad.ysu_column_adj(ysu_in_val, ob, ysu_scalars)
        for k, v_obj in ysu_in_vars.items():
            if k in in_bars:
                v_obj.acc_grad(in_bars[k])

    tape.record("ysu_column", _bwd_ysu)

    _r = _reg.current()
    if _r.pbl_top_width > 0.0:   # option (off by default): YSU's derivative damped near the boundary-layer top
        w_ysu = _reg.ysu_pbl_top_weight(ysu_outs_val["kpbl"], nz, _r.pbl_top_width)
        ysu_out_vars = {**ysu_out_vars,
                        **{k: _reg.scale_derivative(tape, ysu_out_vars[k], w_ysu)
                           for k in ("du", "dv", "dtheta", "dqv", "dqc", "dqi")},
                        "hpbl": _reg.scale_derivative(tape, ysu_out_vars["hpbl"],
                                                      np.float32(1.0 / (1.0 + _r.pbl_top_width)))}
    du = ysu_out_vars["du"]
    dv = ysu_out_vars["dv"]
    dtheta = ysu_out_vars["dtheta"]
    dqv = ysu_out_vars["dqv"]
    dqc = ysu_out_vars["dqc"]
    dqi = ysu_out_vars["dqi"]
    kpbl_int = ysu_outs_val["kpbl"].copy()

    # 4b. KIM-GWDO Orographic Drag (adds into du, dv)
    if runtime.options.orographic_drag_enabled and runtime.orographic_statistics is not None:
        sso = runtime.orographic_statistics.band(None, cp, (ny, nx))
        # z = 0.5 * (zi[:-1] + zi[1:]) where zi = [0, cumsum(dz)]
        z_zero64 = cp.zeros((1, ny, nx), dtype=cp.float64)
        zi_up = v_concatenate([z_zero64, dg.v_cumsum(dz.astype(cp.float64), axis=0)], axis=0).astype(cp.float32)
        z_mid = np.float32(0.5) * (zi_up[:-1] + zi_up[1:])
        oa4 = cp.ascontiguousarray(cp.stack([sso["OA1"], sso["OA2"], sso["OA3"], sso["OA4"]]))
        ol4 = cp.ascontiguousarray(cp.stack([sso["OL1"], sso["OL2"], sso["OL3"], sso["OL4"]]))
        sina = cp.zeros((ny, nx), dtype=cp.float32)
        cosa = cp.ones((ny, nx), dtype=cp.float32)

        gwdo_in_vars = {
            "u": batch_vars["u"], "v": batch_vars["v"], "t": batch_vars["theta"] * batch_vars["exner"],
            "qv": batch_vars["qv"], "p": batch_vars["p_full"], "p_interface": batch_vars["p_half"],
            "pi": batch_vars["exner"], "z": z_mid, "du": du, "dv": dv,
        }
        gwdo_in_val = {
            **{k: v.val.copy() for k, v in gwdo_in_vars.items()},
            "var": sso["VAR"], "oc1": sso["CON"], "oa4": oa4, "ol4": ol4, "sina": sina, "cosa": cosa,
        }
        gwdo_scalars = {"dxmeter": float(runtime.options.dx_m), "deltim": float(dt_s), "g_": float(_core_td._G), "cp_": float(_core_td._CP), "rd_": float(_core_td._R_D), "fv_": float(_core_td._EP_1), "pi_": float(_core_td._PI)}
        gwdo_outs_val = psgad.gwdo_column_fwd(gwdo_in_val, gwdo_scalars)
        du_g = tape.var(gwdo_outs_val["du"].copy(), requires_grad=True, name="gwdo_du")
        dv_g = tape.var(gwdo_outs_val["dv"].copy(), requires_grad=True, name="gwdo_dv")

        def _bwd_gwdo():
            if du_g.grad is None and dv_g.grad is None:
                return
            ob = {"du": du_g.zero_grad(), "dv": dv_g.zero_grad()}
            if ad_precision == 'float64':
                in_bars = psgad.gwdo_column_adj(_cast_dict_f64(gwdo_in_val), _cast_dict_f64(ob), gwdo_scalars)
            else:
                in_bars = psgad.gwdo_column_adj(gwdo_in_val, ob, gwdo_scalars)
            for k, v_obj in gwdo_in_vars.items():
                if k in in_bars:
                    v_obj.acc_grad(in_bars[k])

        tape.record("gwdo_column", _bwd_gwdo)
        du, dv = du_g, dv_g

    # 4c. Scinocca Non-Orographic GWD (adds into du, dv, and optionally dtheta)
    if getattr(runtime.options, "nonorographic_gwd_enabled", False):
        _, c0_a, dc_a, w0_a = _phys_nogwd._get_cuda_bundle()
        heat_booking = 1 if bool(runtime.options.nogwd_heat_booking) else 0
        lat_prof = getattr(runtime.options, "nogwd_lat_profile", "ifs")
        if lat_prof == "uniform":
            lat_mode = 0
            lat_deg = cp.zeros((ny,), dtype=cp.float32)
        else:
            lat_deg = cp.asarray(np.rad2deg(runtime._model_ref.transform.grid.lat_rad), dtype=cp.float32)
            lat_mode = 1
        nogwd_in_vars = {
            "u": batch_vars["u"], "v": batch_vars["v"], "theta": batch_vars["theta"],
            "p_full": batch_vars["p_full"], "exner": batch_vars["exner"], "dz": dz,
            "du_out": du, "dv_out": dv, "dth_out": dtheta,
        }
        nogwd_in_val = {
            **{k: v.val.copy() for k, v in nogwd_in_vars.items()},
            "lat_deg": lat_deg, "c0_arr": c0_a, "dc_arr": dc_a, "w0_arr": w0_a,
        }
        nogwd_scalars = {
            "launch_pa": float(runtime.options.nogwd_launch_pa),
            "lat_mode": int(lat_mode),
            "heat_booking": int(heat_booking),
            "launch_flux_pa": float(runtime.options.nogwd_launch_flux_pa),
            "sat_coeff": float(0.08 * float(runtime.options.nogwd_cstar) * _phys_nogwd.NOGWD_OMEGA_STAR_S_INV),
            "max_tend": float(_phys_nogwd.NOGWD_MAX_TENDENCY_M_S2),
            "rd": float(DRY_AIR_GAS_CONSTANT),
            "cp": float(DRY_AIR_CP),
            "grav": float(GRAVITY_M_S2),
        }
        nogwd_outs_val = psgad.scinocca_nogwd_fwd(nogwd_in_val, nogwd_scalars)
        du_n = tape.var(nogwd_outs_val["du_out"].copy(), requires_grad=True, name="nogwd_du")
        dv_n = tape.var(nogwd_outs_val["dv_out"].copy(), requires_grad=True, name="nogwd_dv")
        dth_n = tape.var(nogwd_outs_val["dth_out"].copy(), requires_grad=True, name="nogwd_dth") if heat_booking else dtheta

        def _bwd_nogwd():
            if du_n.grad is None and dv_n.grad is None and (not heat_booking or dth_n.grad is None):
                return
            ob = {"du_out": du_n.zero_grad(), "dv_out": dv_n.zero_grad()}
            if heat_booking:
                ob["dth_out"] = dth_n.zero_grad()
            if ad_precision == 'float64':
                in_bars = psgad.scinocca_nogwd_adj(_cast_dict_f64(nogwd_in_val), _cast_dict_f64(ob), nogwd_scalars)
            else:
                in_bars = psgad.scinocca_nogwd_adj(nogwd_in_val, ob, nogwd_scalars)
            for k, v_obj in nogwd_in_vars.items():
                if k in in_bars:
                    v_obj.acc_grad(in_bars[k])

        tape.record("scinocca_nogwd", _bwd_nogwd)
        du, dv, dtheta = du_n, dv_n, dth_n

    # Integrate PBL+GWD tendencies & book column water against surface reservoir
    col_before = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
    step = np.float32(dt_s)
    batch_vars["u"] = batch_vars["u"] + step * du
    batch_vars["v"] = batch_vars["v"] + step * dv
    batch_vars["theta"] = batch_vars["theta"] + step * dtheta
    batch_vars["qv"] = batch_vars["qv"] + step * dqv
    batch_vars["qc"] = batch_vars["qc"] + step * dqc
    batch_vars["qi"] = batch_vars["qi"] + step * dqi
    col_after = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
    sfc_vars["water_kg_m2"] = sfc_vars["water_kg_m2"] + (col_before - col_after).astype(sfc_vars["water_kg_m2"].val.dtype)
    phys_vars["pblh"] = ysu_out_vars["hpbl"]
    return {"dtheta": dtheta, "dqv": dqv, "kpbl": kpbl_int}


# ---------------------------------------------------------------------------
# P5: New Tiedtke Cumulus Convection (ALL 20 ntiedtke_* kernels live-interpose!)
# ---------------------------------------------------------------------------
def _nt_place(a: cp.ndarray):
    """Where a New Tiedtke kernel argument lives: ``(root pointer, root size, element offset, shape)``.

    The workspace hands a stage either a whole level array or the view one halo row in
    (``NtWorkspace.bind`` base 1 or 0), so two stages can reach the same memory through views that
    start at different addresses; the reverse keys its gradients by the allocation, not the view.
    A view that is not contiguous is keyed by its own address.
    """
    root = a
    while isinstance(getattr(root, "base", None), cp.ndarray):
        root = root.base
    if a.flags.c_contiguous and root.flags.c_contiguous and root.dtype == a.dtype:
        off = (int(a.data.ptr) - int(root.data.ptr)) // a.itemsize
        return (int(root.data.ptr), int(root.size), int(off), tuple(a.shape))
    return (int(a.data.ptr), int(a.size), 0, tuple(a.shape))


def _nt_level_row(place, width: int) -> int:
    """The row of a kernel argument's view that holds level 0 as the adapter copies it.

    The adapter copies each level input into, and each output out of, ``NtWorkspace.bind(name, 0)``:
    rows ``HALO_BELOW`` to ``HALO_BELOW + nz - 1`` of the (nz + 2, width) allocation.  A 0-based stage
    (prep, convert, cuinin) is handed that view, so level 0 is its row 0; a 1-based stage (post_run,
    which writes the six tendencies and reads exner) is handed the whole allocation, so level 0 is its
    row 1.  Seeding the outputs at row 0 of post_run's view put every level's gradient one level down
    (and lost the top one); so did reading exner's gradient there.
    """
    _ptr, _size, off, _shape = place
    return int(_core_ntiedtke.NtWorkspace.HALO_BELOW) - int(off) // int(width)


class _NtGrads:
    """Gradients of the New Tiedtke arrays of one chunk, one flat buffer per allocation."""

    def __init__(self, dtype):
        self.dtype = dtype
        self.buf: dict[int, cp.ndarray] = {}

    @staticmethod
    def _n(shape) -> int:
        n = 1
        for d in shape:
            n *= int(d)
        return n

    def add(self, place, g) -> None:
        ptr, size, off, shape = place
        b = self.buf.get(ptr)
        if b is None:
            b = cp.zeros(size, dtype=self.dtype)
            self.buf[ptr] = b
        n = self._n(shape)
        b[off:off + n] += cp.asarray(g).reshape(-1).astype(self.dtype, copy=False)

    def pop(self, place):
        ptr, _size, off, shape = place
        b = self.buf.get(ptr)
        if b is None:
            return None
        n = self._n(shape)
        out = b[off:off + n].copy().reshape(shape)
        b[off:off + n] = 0
        return out


def _cumulus_step_ad(
    tape: RecordingTape,
    runtime,
    batch_vars: dict[str, Var],
    dry_in: Var,
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    dz: Var,
    xland: cp.ndarray,
    pbl_out: dict[str, Any],
    dt_s: float,
    ad_precision: str = 'float32',
) -> None:
    if runtime.options.cumulus_scheme != "ntiedtke":
        return
    nz, ny, nx = batch_vars["theta"].shape
    ncol = ny * nx

    # Compute exact differentiable New Tiedtke inputs
    rho_full = batch_vars["p_full"] / (np.float32(DRY_AIR_GAS_CONSTANT) * batch_vars["virtual_temperature"])
    rho_half = v_concatenate([
        rho_full[0:1],
        np.float32(0.5) * (rho_full[:-1] + rho_full[1:]),
        rho_full[-1:],
    ], axis=0)
    w_half = -batch_vars["omega_half"] / v_maximum(rho_half * np.float32(GRAVITY_M_S2), np.float32(1.0e-12))
    rthraten = phys_vars["rad_rthratenlw"] + phys_vars["rad_rthratensw"]
    thften = (phys_vars[CUMULUS_DYNAMICS_THETA_LANE] + rthraten + pbl_out["dtheta"]) * batch_vars["exner"]
    qvften = phys_vars[CUMULUS_DYNAMICS_QV_LANE] + pbl_out["dqv"]

    # Ensure cumulus object initialized
    if runtime._cumulus is None:
        # As NativePhysicsRuntime builds it on its first cumulus call (the scheme reads its
        # adjustment, entrainment and downdraft factors from the run's options when it runs).
        from arwen_global.physics.native_runtime import CUMULUS_SCHEME_MODULES

        module_name, class_name = CUMULUS_SCHEME_MODULES[runtime.options.cumulus_scheme]
        runtime._cumulus = getattr(runtime._module(module_name), class_name)(
            column_chunk=runtime.options.cumulus_column_chunk)

    # Build concrete flat inputs matching core/ntiedtke.py::__call__
    v_temp = batch_vars["temperature"]
    v_qv = batch_vars["qv"]
    v_qc = batch_vars["qc"]
    v_qi = batch_vars["qi"]
    v_u = batch_vars["u"]
    v_v = batch_vars["v"]
    v_p = batch_vars["p_full"]
    v_exner = batch_vars["exner"]
    v_p8w = batch_vars["p_half"]
    v_hfx = phys_vars["hfx"]
    v_qfx = phys_vars["qfx"]

    xland_bin = cp.ascontiguousarray(cp.where(xland >= np.float32(1.5), np.float32(2.0), np.float32(1.0)))
    # Build dx_col via runtime._cumulus_dx_column
    lat_deg = cp.asarray(np.rad2deg(runtime._model_ref.transform.grid.lat_rad)[:, None] * np.ones((1, nx)), dtype=cp.float32)
    dummy_batch = SimpleNamespace(xp=cp, arrays={"latitude_deg": lat_deg}, surface_shape=(ny, nx), shape=(nz, ny, nx))
    dx_col_2d = runtime._cumulus_dx_column(dummy_batch)

    atm_in = {
        "u": v_u.val.copy(), "v": v_v.val.copy(), "temperature": v_temp.val.copy(),
        "qv": v_qv.val.copy(), "qc": v_qc.val.copy(), "qi": v_qi.val.copy(),
        "pressure": v_p.val.copy(), "exner": v_exner.val.copy(),
        "rho": rho_full.val.copy(), "dz": dz.val.copy(), "p_interface": v_p8w.val.copy(),
    }
    fields_in = {"hfx": v_hfx.val.copy(), "qfx": v_qfx.val.copy(), "xland": xland_bin, "kpbl": pbl_out["kpbl"], "pblh": phys_vars["pblh"].val.copy()}
    state_in = SimpleNamespace(p=atm_in["pressure"], w=w_half.val.copy(), ht=cp.zeros((ny, nx), dtype=cp.float32), qi=atm_in["qi"], omega_half=batch_vars["omega_half"].val)
    driver_in = SimpleNamespace(
        rthratenlw=phys_vars["rad_rthratenlw"].val.copy(),
        rthratensw=phys_vars["rad_rthratensw"].val.copy(),
        gf_rthblten=pbl_out["dtheta"].val.copy(),
        gf_rqvblten=pbl_out["dqv"].val.copy(),
        gf_rthdynten=phys_vars[CUMULUS_DYNAMICS_THETA_LANE].val.copy(),
        gf_rqvdynten=phys_vars[CUMULUS_DYNAMICS_QV_LANE].val.copy(),
        gf_dx_column=dx_col_2d,
    )
    # the engine's own call config: New Tiedtke reads its adjustment-time, entrainment, trigger and
    # downdraft factors from it (core/ntiedtke.py), and a reduced namespace fell back to 1.0 for
    # each, so the recorded step differed from the engine's wherever convection ran (the T127
    # real start: 794 columns at the first half step, with ntiedtke_adjustment_time_factor = 0.35)
    cfg_in = runtime._model_ref.physics.adapter._native_cfg(dt_s)
    runtime._cumulus.bind_driver(driver_in)

    # Intercept EVERY ONE of the 20 unmodified ntiedtke_* kernels per chunk via NtStages.launch!
    nt_events: list[tuple[str, tuple, tuple[int | None, ...], set[int]]] = []

    def _ntiedtke_observer(mod_name, ker_name, fn):
        if mod_name != "ntiedtke":
            return fn
        spec = ntad.get_kernel_specs()[ker_name]
        rw_f_idxs = {p.idx for p in spec.params if p.kind == "rw_f"}

        def _call(grid, block, full_args, **kw):
            full_args = tuple(full_args)
            metas = tuple(_nt_place(a) if isinstance(a, cp.ndarray) else None for a in full_args)
            # inputs copied to host memory so multi-step windows keep the card free
            snap_args = tuple(cp.asnumpy(a) if isinstance(a, cp.ndarray) else a for a in full_args)
            res = fn(grid, block, full_args, **kw)
            nt_events.append((ker_name, snap_args, metas, rw_f_idxs))
            return res
        return _call

    # The pipeline's two snapshots are array copies made in Python between the launches
    # (core/ntiedtke.py NtPipeline.snapshot_forcing: zqq = pqte, ztt = ptte; snapshot_momentum:
    # ztenu = pvom, ztenv = pvol).  The post-conversion subtracts the snapshot to keep only the
    # convective increment, so the reverse must carry the snapshot's gradient back to its source.
    _snap_forcing = _core_ntiedtke.NtPipeline.snapshot_forcing
    _snap_momentum = _core_ntiedtke.NtPipeline.snapshot_momentum

    def _rec_forcing(pipe):
        for dst, src in (("zqq", "pqte"), ("ztt", "ptte")):
            nt_events.append(("__copy__", None,
                              (_nt_place(pipe.w.bind(dst, 1)), _nt_place(pipe.w.bind(src, 1))), None))
        return _snap_forcing(pipe)

    def _rec_momentum(pipe):
        for dst, src in (("ztenu", "pvom"), ("ztenv", "pvol")):
            nt_events.append(("__copy__", None,
                              (_nt_place(pipe.w.bind(dst, 1)), _nt_place(pipe.w.bind(src, 1))), None))
        return _snap_momentum(pipe)

    if not tape.forward_only:    # a forward-only tape is never reversed: nothing to capture
        _core_ntiedtke.NtPipeline.snapshot_forcing = _rec_forcing
        _core_ntiedtke.NtPipeline.snapshot_momentum = _rec_momentum
    try:
        if tape.forward_only:
            res_cu = runtime._cumulus(atmosphere=atm_in, fields=fields_in, state=state_in, cfg=cfg_in)
        else:
            with _launch_observer.attached(_ntiedtke_observer):
                res_cu = runtime._cumulus(atmosphere=atm_in, fields=fields_in, state=state_in, cfg=cfg_in)
    finally:
        _core_ntiedtke.NtPipeline.snapshot_forcing = _snap_forcing
        _core_ntiedtke.NtPipeline.snapshot_momentum = _snap_momentum

    # Wrap New Tiedtke outputs as Vars
    out_rth = tape.var(res_cu.rthcuten.copy(), requires_grad=True, name="cu_rth")
    out_rqv = tape.var(res_cu.rqvcuten.copy(), requires_grad=True, name="cu_rqv")
    out_rqc = tape.var(res_cu.rqccuten.copy(), requires_grad=True, name="cu_rqc")
    out_rqi = tape.var(res_cu.rqicuten.copy(), requires_grad=True, name="cu_rqi")
    out_ru = tape.var(res_cu.rucuten.copy(), requires_grad=True, name="cu_ru")
    out_rv = tape.var(res_cu.rvcuten.copy(), requires_grad=True, name="cu_rv")

    # Note: ntiedtke runs in chunks of column_chunk (8192 at T42 -> 2 chunks: 8192 + 258)!
    # Each chunk starts with ntiedtke_prep and ends with ntiedtke_post_run!
    chunk_sz = int(runtime.options.cumulus_column_chunk)

    def _bwd_ntiedtke():
        if all(x.grad is None for x in (out_rth, out_rqv, out_rqc, out_rqi, out_ru, out_rv)):
            return
        # Split nt_events into chunks (each chunk starts with ntiedtke_prep)
        chunks = []
        cur = []
        for ev in nt_events:
            if ev[0] == "ntiedtke_prep" and cur:
                chunks.append(cur)
                cur = []
            cur.append(ev)
        if cur:
            chunks.append(cur)

        # Accumulate input grads across chunks in flat (nz, ncol) / (nz+1, ncol) / (ncol,) layout
        _ndt = cp.float64 if ad_precision == 'float64' else cp.float32
        g_t3d = cp.zeros((nz, ncol), dtype=_ndt)
        g_qv3d = cp.zeros((nz, ncol), dtype=_ndt)
        g_qc3d = cp.zeros((nz, ncol), dtype=_ndt)
        g_qi3d = cp.zeros((nz, ncol), dtype=_ndt)
        g_u3d = cp.zeros((nz, ncol), dtype=_ndt)
        g_v3d = cp.zeros((nz, ncol), dtype=_ndt)
        g_pcps = cp.zeros((nz, ncol), dtype=_ndt)
        g_dz8w = cp.zeros((nz, ncol), dtype=_ndt)
        g_rho3d = cp.zeros((nz, ncol), dtype=_ndt)
        g_exner = cp.zeros((nz, ncol), dtype=_ndt)
        g_qvften = cp.zeros((nz, ncol), dtype=_ndt)
        g_thften = cp.zeros((nz, ncol), dtype=_ndt)
        g_p8w = cp.zeros((nz + 1, ncol), dtype=_ndt)
        g_w = cp.zeros((nz + 1, ncol), dtype=_ndt)
        g_hfx = cp.zeros((ncol,), dtype=_ndt)
        g_qfx = cp.zeros((ncol,), dtype=_ndt)

        col_off = 0
        for ch_evs in chunks:
            # Find chunk width from prep's last geometric args or post_run output shape
            post_ev = ch_evs[-1]
            # Real columns in this chunk (last chunk may be padded)
            c_pad = int(post_ev[1][22])
            # The forward's chunk is min(its SM-derived tile, cumulus_column_chunk)
            # (core.ntiedtke), and c_pad is that width: where the tile is the
            # smaller (an H200's SM count at T127), chunk_sz alone overstated it.
            c_real = min(c_pad, chunk_sz, ncol - col_off)

            # Seed output gradients on post_run's output pointers!
            # Check post_run spec parameter names to seed exact buffers by pointer
            post_spec = ntad.get_kernel_specs()[post_ev[0]]
            grads = _NtGrads(_ndt)
            out_map = {
                "rthcuten": out_rth.zero_grad().reshape(nz, ncol),
                "rqvcuten": out_rqv.zero_grad().reshape(nz, ncol),
                "rqccuten": out_rqc.zero_grad().reshape(nz, ncol),
                "rqicuten": out_rqi.zero_grad().reshape(nz, ncol),
                "rucuten": out_ru.zero_grad().reshape(nz, ncol),
                "rvcuten": out_rv.zero_grad().reshape(nz, ncol),
            }
            for p in post_spec.params:
                if p.name in out_map:
                    ref_arr = post_ev[1][p.idx]
                    buf = cp.zeros(ref_arr.shape, dtype=(_ndt if ref_arr.dtype.kind == 'f' else ref_arr.dtype))
                    buf_2d = buf.reshape(-1, c_pad)
                    r0 = _nt_level_row(post_ev[2][p.idx], c_pad)
                    buf_2d[r0:r0 + nz, :c_real] = out_map[p.name][:, col_off:col_off + c_real]
                    grads.add(post_ev[2][p.idx], buf)

            # Walk all 20 kernels (and the two snapshot copies) of this chunk in strict LIFO order
            for kname, snap_args, metas, rw_f_idxs in reversed(ch_evs):
                if kname == "__copy__":
                    dst_meta, src_meta = metas
                    g_dst = grads.pop(dst_meta)
                    if g_dst is not None:
                        grads.add(src_meta, g_dst)
                    continue
                out_bars_idx = {}
                for idx in rw_f_idxs:
                    g_out = grads.pop(metas[idx])
                    if g_out is not None:
                        out_bars_idx[idx] = g_out
                if not out_bars_idx:
                    continue
                if ad_precision == "float64":
                    dev_snap = tuple(cp.asarray(a, dtype=cp.float64) if (isinstance(a, np.ndarray) and a.dtype.kind == "f") else (cp.asarray(a) if isinstance(a, np.ndarray) else a) for a in snap_args)
                    in_bars_idx = ntad.ntiedtke_kernel_adj_by_args(kname, dev_snap, out_bars_idx, precision="float64")
                else:
                    dev_snap = tuple(cp.asarray(a) if isinstance(a, np.ndarray) else a for a in snap_args)
                    in_bars_idx = ntad.ntiedtke_kernel_adj_by_args(kname, dev_snap, out_bars_idx, precision="float32")
                del dev_snap
                for idx, g_arr in in_bars_idx.items():
                    grads.add(metas[idx], g_arr)

            # The input gradients: what is left on the flat inputs' arrays
            in_accum_map = {
                "t3d": g_t3d, "qv3d": g_qv3d, "qc3d": g_qc3d, "qi3d": g_qi3d,
                "u3d": g_u3d, "v3d": g_v3d, "pcps": g_pcps, "dz8w": g_dz8w,
                "rho3d": g_rho3d, "exner": g_exner, "qvften": g_qvften, "thften": g_thften,
                "p8w": g_p8w, "w": g_w, "hfx": g_hfx, "qfx": g_qfx,
            }
            # Also check convert/cudtdqn/cududvn inputs that read directly from flat inputs
            for ev in ch_evs:
                if ev[0] == "__copy__":
                    continue
                ev_spec = ntad.get_kernel_specs()[ev[0]]
                for p in ev_spec.params:
                    if p.name in in_accum_map and p.kind == "ro_f":
                        g_arr = grads.pop(ev[2][p.idx])
                        if g_arr is not None:
                            dst = in_accum_map[p.name]
                            if dst.ndim == 2:
                                r0 = _nt_level_row(ev[2][p.idx], c_pad)
                                dst[:, col_off:col_off + c_real] += (
                                    g_arr.reshape(-1, c_pad)[r0:r0 + dst.shape[0], :c_real])
                            else:
                                dst[col_off:col_off + c_real] += g_arr.reshape(-1)[:c_real]
            col_off += c_real

        v_temp.acc_grad(g_t3d.reshape(nz, ny, nx))
        v_qv.acc_grad(g_qv3d.reshape(nz, ny, nx))
        v_qc.acc_grad(g_qc3d.reshape(nz, ny, nx))
        v_qi.acc_grad(g_qi3d.reshape(nz, ny, nx))
        v_u.acc_grad(g_u3d.reshape(nz, ny, nx))
        v_v.acc_grad(g_v3d.reshape(nz, ny, nx))
        v_p.acc_grad(g_pcps.reshape(nz, ny, nx))
        dz.acc_grad(g_dz8w.reshape(nz, ny, nx))
        rho_full.acc_grad(g_rho3d.reshape(nz, ny, nx))
        v_exner.acc_grad(g_exner.reshape(nz, ny, nx))
        qvften.acc_grad(g_qvften.reshape(nz, ny, nx))
        thften.acc_grad(g_thften.reshape(nz, ny, nx))
        v_p8w.acc_grad(g_p8w.reshape(nz + 1, ny, nx))
        w_half.acc_grad(g_w.reshape(nz + 1, ny, nx))
        v_hfx.acc_grad(g_hfx.reshape(ny, nx))
        v_qfx.acc_grad(g_qfx.reshape(ny, nx))

    tape.record("ntiedtke_20kernels", _bwd_ntiedtke)
    _r = _reg.current()
    if _r.convection_trigger_width > 0.0:   # option (off by default): marginal columns lose their tangent
        w_conv = _reg.ntiedtke_trigger_weight(out_rth.val, out_rqv.val, dt_s, _r.convection_trigger_width)
        out_rth, out_rqv, out_rqc, out_rqi, out_ru, out_rv = (
            _reg.scale_derivative(tape, v, w_conv) for v in (out_rth, out_rqv, out_rqc, out_rqi, out_ru, out_rv))

    # Apply cumulus rates & book rain (matches native_runtime._apply_cumulus_result)
    col_before = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
    step = np.float32(dt_s)
    batch_vars["theta"] = batch_vars["theta"] + step * out_rth
    batch_vars["qv"] = batch_vars["qv"] + step * out_rqv
    batch_vars["qc"] = batch_vars["qc"] + step * out_rqc
    batch_vars["qi"] = batch_vars["qi"] + step * out_rqi
    batch_vars["temperature"] = batch_vars["theta"] * batch_vars["exner"]
    col_after = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
    removed = col_before - col_after
    sfc_vars["water_kg_m2"] = sfc_vars["water_kg_m2"] + removed.astype(sfc_vars["water_kg_m2"].val.dtype)
    # Exact rain_model matching native_runtime._apply_cumulus_result (lines 2170-2174, 2286)
    rain_model = None
    for _r in (out_rqv, out_rqc, out_rqi):
        _inc = step * _r
        _taken = -v_sum(_inc.astype(cp.float64) * dry_in.astype(cp.float64) * batch_vars["dp"].astype(cp.float64) / np.float64(GRAVITY_M_S2), axis=0)
        rain_model = _taken if rain_model is None else (rain_model + _taken)
    rain_pos = v_maximum(rain_model, np.float64(0.0)).astype(cp.float32)
    phys_vars["land_rainbl"] = phys_vars["land_rainbl"] + rain_pos
    if "rainc" in phys_vars:
        phys_vars["rainc"] = phys_vars["rainc"] + rain_pos
    batch_vars["u"] = batch_vars["u"] + step * out_ru
    batch_vars["v"] = batch_vars["v"] + step * out_rv


# ---------------------------------------------------------------------------
# P6: Morrison 2-Moment Microphysics (3 kernels live-interpose!)
# ---------------------------------------------------------------------------
def _morrison_step_ad(
    tape: RecordingTape,
    runtime,
    batch_vars: dict[str, Var],
    dry_in: Var,
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    dz: Var,
    bundle_template: ArwenGlobalState,
    dt_s: float,
    ad_precision: str = 'float32',
) -> None:
    col_before = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
    shape = batch_vars["theta"].shape

    # Snapshot inputs to unmodified launch_morrison
    in_keys = ("theta", "qv", "qc", "qr", "qi", "qs", "qg", "nc", "nr", "ni", "ns", "ng")
    bufs = {k: batch_vars[k].val.copy() for k in in_keys}
    exner_v = batch_vars["exner"].val.copy()
    p_v = batch_vars["p_full"].val.copy()
    dz_v = dz.val.copy()
    rho_buf = cp.empty(shape, dtype=cp.float32)
    i2s_buf = cp.empty(shape, dtype=cp.float32)
    rainnc = phys_vars["rainnc"].val.copy()
    rainncv = phys_vars["rainncv"].val.copy()
    snownc = phys_vars["snownc"].val.copy()
    snowncv = phys_vars["snowncv"].val.copy()
    graupelnc = phys_vars["graupelnc"].val.copy()
    graupelncv = phys_vars["graupelncv"].val.copy()
    sr = phys_vars["sr"].val.copy()
    effc = phys_vars["effc"].val.copy()
    effr = phys_vars["effr"].val.copy()
    effi = phys_vars["effi"].val.copy()
    effs = phys_vars["effs"].val.copy()

    # Intercept the 3 Morrison kernel launches to capture exact pre-stage args for exact 3-stage reverse!
    morr_events: list[tuple[str, tuple]] = []

    def _morrison_observer(mod_name, ker_name, k):
        if mod_name == "morrison" and not tape.forward_only:   # forward only: never reversed, nothing kept
            def _call(grid, block, args, **kw):
                snap = tuple(cp.asnumpy(a) if isinstance(a, cp.ndarray) else a for a in args)
                res = k(grid, block, args, **kw)
                morr_events.append((ker_name, snap))
                return res
            return _call
        return k

    # Build exact droplet_number_m3 plane (land/ocean aerosol climatology) matching native_runtime._microphysics_kernel!
    _drop_batch = SimpleNamespace(xp=cp, surface=bundle_template.surface, surface_shape=shape[1:], shape=shape)
    droplet_plane = runtime._droplet_number_plane(_drop_batch)
    droplet_kw = {} if droplet_plane is None else {"droplet_number_m3": droplet_plane}
    with _launch_observer.attached(_morrison_observer):
        _core_morrison.launch_morrison(
            bufs["theta"], bufs["qv"], bufs["qc"], bufs["qr"], bufs["qi"], bufs["qs"], bufs["qg"],
            bufs["nc"], bufs["nr"], bufs["ni"], bufs["ns"], bufs["ng"],
            rho_buf, exner_v, p_v, dz_v,
            rainnc, rainncv, snownc, snowncv, graupelnc, graupelncv, sr, float(dt_s),
            effc=effc, effr=effr, effi=effi, effs=effs,
            morr_rimed_ice=int(runtime.options.morr_rimed_ice),
            **droplet_kw,
            _rhoa_scratch=rho_buf,
            _ice_to_snow_scratch=i2s_buf,
        )

    # Keep upstream Var references
    in_vars = {k: batch_vars[k] for k in in_keys}
    v_exner = batch_vars["exner"]
    v_p = batch_vars["p_full"]
    v_rainnc = phys_vars["rainnc"]
    v_snownc = phys_vars["snownc"]
    v_graupelnc = phys_vars["graupelnc"]

    # Output Vars
    out_atm = {k: tape.var(bufs[k].copy(), requires_grad=True, name=f"morr_{k}") for k in in_keys}
    out_phys = {
        "rainnc": tape.var(rainnc.copy(), requires_grad=True, name="morr_rainnc"),
        "rainncv": tape.var(rainncv.copy(), requires_grad=True, name="morr_rainncv"),
        "snownc": tape.var(snownc.copy(), requires_grad=True, name="morr_snownc"),
        "snowncv": tape.var(snowncv.copy(), requires_grad=True, name="morr_snowncv"),
        "graupelnc": tape.var(graupelnc.copy(), requires_grad=True, name="morr_graupelnc"),
        "graupelncv": tape.var(graupelncv.copy(), requires_grad=True, name="morr_graupelncv"),
        "sr": tape.var(sr.copy(), requires_grad=True, name="morr_sr"),
        "effc": tape.var(effc.copy(), requires_grad=True, name="morr_effc"),
        "effr": tape.var(effr.copy(), requires_grad=True, name="morr_effr"),
        "effi": tape.var(effi.copy(), requires_grad=True, name="morr_effi"),
        "effs": tape.var(effs.copy(), requires_grad=True, name="morr_effs"),
    }

    def _bwd_morrison():
        # Stage 3 reverse: morrison_finalize_levels_adjoint
        ob3 = {k: out_atm[k].zero_grad() for k in in_keys}
        for ek in ("effc", "effi", "effs", "effr"):
            if out_phys[ek].grad is not None:
                ob3[ek] = out_phys[ek].grad
        if all(float(cp.max(cp.abs(v))) == 0.0 for v in ob3.values()) and all(
            out_phys[k].grad is None for k in ("rainnc", "rainncv", "snownc", "snowncv", "graupelnc", "graupelncv", "sr")
        ):
            return

        proc_name, _pa = morr_events[0]
        sed_name, _sa = morr_events[1]
        fin_name, _fa = morr_events[2]
        if ad_precision == 'float64':
            _to_dev = lambda tup: tuple(cp.asarray(a, dtype=cp.float64) if (isinstance(a, np.ndarray) and a.dtype.kind == 'f') else (cp.asarray(a) if isinstance(a, np.ndarray) else a) for a in tup)
            ob3 = _cast_dict_f64(ob3)
        else:
            _to_dev = lambda tup: tuple(cp.asarray(a) if isinstance(a, np.ndarray) else a for a in tup)
        proc_args, sed_args, fin_args = _to_dev(_pa), _to_dev(_sa), _to_dev(_fa)

        g3 = mad.morrison_finalize_levels_adjoint(*fin_args[:22], out_bar=ob3, nc_plane=(fin_args[22] if len(fin_args) > 22 else None), ncol=(int(fin_args[23]) if len(fin_args) > 23 else None))

        # Stage 2 reverse: morrison_sediment_{64,256}_adjoint
        sed_species = ("qc", "qr", "qi", "qs", "qg", "nc", "nr", "ni", "ns", "ng")
        ob2 = {k: g3[k] for k in sed_species if k in g3}
        for pk in ("rainnc", "rainncv", "snownc", "snowncv", "graupelnc", "graupelncv", "sr"):
            if out_phys[pk].grad is not None:
                ob2[pk] = out_phys[pk].grad
        sed_fn = mad.morrison_sediment_64_adjoint if sed_name == "morrison_sediment_64" else mad.morrison_sediment_256_adjoint
        g2 = sed_fn(*sed_args, out_bar=ob2)

        # Stage 1 reverse: morrison_process_levels_adjoint
        # Remember shared intermediates between process_levels, sediment, and finalize:
        #   rho_in (g2["rho_in"] + g3["rho_in"]), pgam_rho (g2["pgam_rho"]), acn (g2["acn"]),
        #   ice_to_snow_scratch (g3["ice_to_snow_scratch"]),
        #   effc (g3["effc"]), effi (g3["effi"]), effs=cloud_nc (g2["cloud_nc"])
        ob1 = {
            "theta": g3["theta"],
            "qv": g3["qv"],
            "qc": g2["qc"], "qr": g2["qr"], "qi": g2["qi"], "qs": g2["qs"], "qg": g2["qg"],
            "nc": g2["nc"], "nr": g2["nr"], "ni": g2["ni"], "ns": g2["ns"], "ng": g2["ng"],
            "rho_in": g2["rho_in"] + g3["rho_in"],
            "ice_to_snow_scratch": g3.get("ice_to_snow_scratch", cp.zeros_like(g3["theta"])),
            "pgam_rho": g2["pgam_rho"],
            "acn": g2["acn"],
            "effc": g3["effc"],
            "effi": g3["effi"],
            "effs": g2["cloud_nc"],
        }
        g1 = mad.morrison_process_levels_adjoint(*proc_args[:30], out_bar=ob1, nc_plane=(proc_args[30] if len(proc_args) > 30 else None), ncol=(int(proc_args[31]) if len(proc_args) > 31 else None))

        # Accumulate total gradients onto inputs!
        for k in in_keys:
            in_vars[k].acc_grad(g1[k])
        v_exner.acc_grad(g1["pii"] + g3["pii"])
        v_p.acc_grad(g1["pressure"] + g2["pressure"] + g3["pressure"])
        dz.acc_grad(g2["dz"])
        if "rainnc" in g2:
            v_rainnc.acc_grad(g2["rainnc"])
        if "snownc" in g2:
            v_snownc.acc_grad(g2["snownc"])
        if "graupelnc" in g2:
            v_graupelnc.acc_grad(g2["graupelnc"])

    tape.record("morrison_3stages", _bwd_morrison)

    _r = _reg.current()
    if _r.freeze_width_k > 0.0 or _r.microphysics_threshold > 0.0:
        # option (off by default): the Morrison tendencies' derivative weighted near freezing and near
        # the condensate threshold; the input's identity is kept
        w_morr = _reg.morrison_tendency_weight(
            batch_vars["theta"].val * batch_vars["exner"].val, batch_vars["qc"].val, batch_vars["qr"].val,
            batch_vars["qi"].val, batch_vars["qs"].val, batch_vars["qg"].val,
            _r.freeze_width_k, _r.microphysics_threshold)
        w_col = cp.max(w_morr, axis=0)
        # droplet number is reset to a prescribed plane, not advanced by a tendency: left as it is
        out_atm = {k: (_reg.scale_tendency_derivative(tape, in_vars[k], out_atm[k], w_morr) if k != "nc"
                       else out_atm[k]) for k in in_keys}
        out_phys = dict(out_phys)
        for _pk in ("rainncv", "snowncv", "graupelncv", "sr"):
            out_phys[_pk] = _reg.scale_derivative(tape, out_phys[_pk], w_col)
        for _pk in ("rainnc", "snownc", "graupelnc"):
            out_phys[_pk] = _reg.scale_tendency_derivative(tape, phys_vars[_pk], out_phys[_pk], w_col)

    for k in in_keys:
        batch_vars[k] = out_atm[k]
    for k, v in out_phys.items():
        phys_vars[k] = v

    # Book Morrison precipitation & reservoir water credit (matches native_runtime._book_microphysics)
    col_after = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
    sfc_vars["water_kg_m2"] = sfc_vars["water_kg_m2"] + (col_before - col_after).astype(sfc_vars["water_kg_m2"].val.dtype)
    _m_tot = v_maximum(out_phys["rainncv"], np.float32(0.0))
    _m_snow = v_minimum(v_maximum(out_phys["snowncv"], np.float32(0.0)), _m_tot)
    _m_graup = v_minimum(v_maximum(out_phys["graupelncv"], np.float32(0.0)), _m_tot - _m_snow)
    phys_vars["land_rainbl"] = phys_vars["land_rainbl"] + _m_tot
    phys_vars["land_snowbl"] = phys_vars["land_snowbl"] + _m_snow
    phys_vars["land_graupelbl"] = phys_vars["land_graupelbl"] + _m_graup
    batch_vars["temperature"] = batch_vars["theta"] * batch_vars["exner"]


# ---------------------------------------------------------------------------
# Full Physics Half-Step Orchestrator (P0 -> P1 -> P2 -> P3 -> P4 -> P5 -> P6 -> P7)
# ---------------------------------------------------------------------------
def physics_half_step_ad(
    tape: RecordingTape,
    model,
    atm_vars: dict[str, Var],
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    bundle_template: ArwenGlobalState,
    meta: dict,
    dt_s: float,
    time_s: float,
    *,
    ad_precision: str = 'float32',
) -> tuple[dict[str, Var], dict[str, Var], dict[str, Var], dict]:
    """Differentiable counterpart of MoistHybridModel._apply_physics_half(bundle, dt_s)."""
    t = model.transform
    dtype = t.backend.float_dtype
    runtime = _ensure_runtime(model)
    runtime._model_ref = model  # helper reference for grid metadata
    nlev = int(model.nlev)

    # ---- P0: Exchange Inbound ----
    u, v = dg.t_wind_from_vordiv(tape, model.vector, atm_vars["vorticity"], atm_vars["divergence"])
    stacked = v_concatenate([atm_vars["theta"], atm_vars["qv"]], axis=0)
    grid = dg.t_inverse(tape, t, stacked)
    theta_g = grid[:nlev]
    qv_raw = grid[nlev:]
    lnps_g = dg.t_inverse(tape, t, atm_vars["log_surface_pressure"])
    ps = v_exp(lnps_g)
    pb = dg.vertical_pressure_ad(model.vertical, ps, t.backend)
    exner = (pb["p_full"] / dtype(REFERENCE_PRESSURE_PA)) ** dtype(KAPPA)
    temp = theta_g * exner
    cond = atm_vars["qc"] + atm_vars["qr"] + atm_vars["qi"] + atm_vars["qs"] + atm_vars["qg"]
    tv = temp * (dtype(1.0) + dtype(0.61) * qv_raw - cond)
    qv_filled = dg.fill_column_holes_ad(tape, qv_raw, pb["dp"])

    _dm, ps_t, mass_flux = dg.mass_flux_and_omega_ad(tape, model, pb["dp"], u, v)
    dlnps_e, dlnps_n = dg.t_gradient(tape, t, atm_vars["log_surface_pressure"])
    omega_dpdt = dg.pressure_velocity_ad(model.vertical, mass_flux, ps_t, ps, u, v, dlnps_e, dlnps_n, t.backend)

    # Top-down -> bottom-up flip ([::-1]) and specific humidity -> dry mixing ratio
    def _rev(v_obj: Var) -> Var:
        out_r = v_obj[::-1]
        if not out_r.val.flags.c_contiguous:
            out_r.val = cp.ascontiguousarray(out_r.val)
        return out_r

    qv_rev_q = _rev(qv_filled)
    dry_in = np.float32(1.0) - qv_rev_q
    batch_vars: dict[str, Var] = {
        "p_half": _rev(pb["p_half"]),
        "p_full": _rev(pb["p_full"]),
        "dp": _rev(pb["dp"]),
        "exner": _rev(exner),
        "temperature": _rev(temp),
        "theta": _rev(theta_g),
        "virtual_temperature": _rev(tv),
        "u": _rev(u),
        "v": _rev(v),
        "omega_half": _rev(omega_dpdt),
        "qv": qv_rev_q / dry_in,
        "qc": _rev(v_maximum(atm_vars["qc"], dtype(0.0))) / dry_in,
        "qr": _rev(v_maximum(atm_vars["qr"], dtype(0.0))) / dry_in,
        "qi": _rev(v_maximum(atm_vars["qi"], dtype(0.0))) / dry_in,
        "qs": _rev(v_maximum(atm_vars["qs"], dtype(0.0))) / dry_in,
        "qg": _rev(v_maximum(atm_vars["qg"], dtype(0.0))) / dry_in,
        "nc": _rev(v_maximum(atm_vars["nc"], dtype(0.0))),
        "nr": _rev(v_maximum(atm_vars["nr"], dtype(0.0))),
        "ni": _rev(v_maximum(atm_vars["ni"], dtype(0.0))),
        "ns": _rev(v_maximum(atm_vars["ns"], dtype(0.0))),
        "ng": _rev(v_maximum(atm_vars["ng"], dtype(0.0))),
    }
    dz = (
        (np.float32(DRY_AIR_GAS_CONSTANT) * batch_vars["virtual_temperature"])
        / np.float32(GRAVITY_M_S2)
        * v_log(batch_vars["p_half"][:-1] / batch_vars["p_half"][1:])
    )

    sfc = dict(sfc_vars)
    phys = dict(phys_vars)
    meta_cur = copy.deepcopy(meta)

    # Ensure persistent native state is initialized on cold start (step 0 -> step 1 first half)
    batch_snap, pers_snap = _build_native_batch_snapshot(
        model, batch_vars, dry_in, sfc, phys, bundle_template, meta_cur, dt_s, time_s
    )
    for k, arr in pers_snap.arrays.items():
        if k not in phys:
            phys[k] = tape.var(arr.copy(), requires_grad=True, name=f"init_{k}")
    meta_cur = copy.deepcopy(pers_snap.metadata)

    # Measure dynamics forcing lanes for cumulus (if elapsed > 0)
    held_time = meta_cur.get(CUMULUS_EXIT_TIME_KEY)
    if runtime.options.cumulus_enabled and held_time is not None:
        elapsed_cu = float(time_s) - float(held_time)
        if elapsed_cu > 0.0:
            inv_el = np.float32(1.0 / elapsed_cu)
            phys[CUMULUS_DYNAMICS_THETA_LANE] = (batch_vars["theta"] - phys[CUMULUS_EXIT_THETA]) * inv_el
            phys[CUMULUS_DYNAMICS_QV_LANE] = (batch_vars["qv"] - phys[CUMULUS_EXIT_QV]) * inv_el

    xland = cp.ascontiguousarray(runtime._xland(batch_snap), dtype=cp.float32)
    vegfra = cp.ascontiguousarray(bundle_template.surface.vegetation_fraction, dtype=cp.float32)
    land_frac = bundle_template.surface.land_fraction
    reservoir_before = sfc["water_kg_m2"] if OCEAN_EXCHANGE_NAME in phys else None
    before_water = _suite_water_column_var(batch_vars, dry_in, sfc, phys, land_frac)

    # ---- P1: RRTMGP Radiation ----
    rad_cfg = model.physics.adapter._native_cfg(dt_s)
    _rad_due, meta_cur = _radiation_step_ad(
        tape, runtime, batch_vars, sfc, phys, batch_snap, pers_snap, rad_cfg, dt_s, time_s, ad_precision=ad_precision
    )

    # ---- P2: Surface Layer (sfclay_column; the ice tile, the leads of a partial pack, the lakes' mask) ----
    frozen, seaice, lake = fsad.surface_masks(runtime, batch_snap, pers_snap, bundle_template)
    lakemask = cp.ascontiguousarray(lake.astype(cp.float32))
    v_mavail, v_tsk = fsad.sfclay_inputs(runtime, pers_snap, sfc, xland, frozen, seaice)
    _sfclay_step_ad(tape, runtime, batch_vars, sfc, phys, dz, xland, lakemask, vegfra, v_mavail, v_tsk,
                    frozen, bundle_template, meta_cur, ad_precision=ad_precision)

    # ---- P3: Noah LSM (noah_column), then the frozen-surface column and the lakes ----
    _land_due, meta_cur = _noah_step_ad(
        tape, runtime, batch_vars, sfc, phys, dz, xland, bundle_template, meta_cur, time_s,
        frozen, seaice, lake, ad_precision=ad_precision
    )
    fsad.screen_level_step(runtime, batch_vars, sfc, phys, bundle_template, xland, meta_cur, frozen, seaice)

    # ---- P4: YSU PBL + KIM-GWDO + Scinocca Non-Orographic GWD ----
    pbl_out = _pbl_gwd_step_ad(tape, runtime, batch_vars, dry_in, sfc, phys, dz, xland, dt_s, ad_precision=ad_precision)

    # ---- P5: New Tiedtke Cumulus Convection (ALL 20 kernels) ----
    _cumulus_step_ad(tape, runtime, batch_vars, dry_in, sfc, phys, dz, xland, pbl_out, dt_s, ad_precision=ad_precision)

    # ---- P6: Morrison 2-Moment Microphysics (ALL 3 kernels) ----
    _morrison_step_ad(tape, runtime, batch_vars, dry_in, sfc, phys, dz, bundle_template, dt_s, ad_precision=ad_precision)

    # Hold cumulus exit state
    if runtime.options.cumulus_enabled:
        phys[CUMULUS_EXIT_THETA] = batch_vars["theta"]
        phys[CUMULUS_EXIT_QV] = batch_vars["qv"]
        meta_cur[CUMULUS_EXIT_TIME_KEY] = float(time_s)
    meta_cur["native_calls"] = int(meta_cur.get("native_calls", 0)) + 1
    meta_cur["microphysics_updates"] = int(meta_cur.get("microphysics_updates", 0)) + 1
    if runtime.options.cumulus_enabled:
        meta_cur["cumulus_updates"] = int(meta_cur.get("cumulus_updates", 0)) + 1

    # ---- P6b: Native Suite Validation Clip + Local Water Closure + Open-Water Exchange (native_suite.py:708,807-841) ----
    for _sp_clip in (*WATER_SPECIES, *NUMBER_MOMENTS):
        batch_vars[_sp_clip] = v_maximum(batch_vars[_sp_clip], np.float32(0.0))
    after_water = _suite_water_column_var(batch_vars, dry_in, sfc, phys, land_frac)
    water_residual = after_water - before_water
    sfc["water_kg_m2"] = sfc["water_kg_m2"] - water_residual.astype(sfc["water_kg_m2"].val.dtype)
    if reservoir_before is not None and OCEAN_EXCHANGE_NAME in phys:
        _ocean_mask = exchange_columns(land_frac, cp)
        _res_dtype = sfc["water_kg_m2"].val.dtype
        _acct_dtype = phys[OCEAN_EXCHANGE_NAME].val.dtype
        _moved = v_where(_ocean_mask, sfc["water_kg_m2"] - reservoir_before, _res_dtype.type(0.0)).astype(_res_dtype)
        phys[OCEAN_EXCHANGE_NAME] = (phys[OCEAN_EXCHANGE_NAME] + _moved.astype(_acct_dtype)).astype(_acct_dtype)
        sfc["water_kg_m2"] = v_where(_ocean_mask, reservoir_before, sfc["water_kg_m2"]).astype(_res_dtype)
        _ev_block = int(np.floor(float(time_s) / OPEN_WATER_EVAPORATION_BLOCK_S))
        _ev_held = meta_cur.get("open_water_evaporation_block")
        if OPEN_WATER_EVAPORATION_NAME not in phys:
            phys[OPEN_WATER_EVAPORATION_NAME] = Var(cp.zeros(sfc["water_kg_m2"].shape, dtype=cp.float64))
        _ev_plane = phys[OPEN_WATER_EVAPORATION_NAME]
        if _ev_held is not None and _ev_block != int(_ev_held):
            meta_cur["open_water_evaporation_last_day_max_kg_m2"] = float(cp.max(cp.where(_ocean_mask, _ev_plane.val, 0.0)))
            _ev_plane = Var(cp.zeros_like(_ev_plane.val))
        meta_cur["open_water_evaporation_block"] = _ev_block
        phys[OPEN_WATER_EVAPORATION_NAME] = _ev_plane + v_where(_ocean_mask, phys["qfx"].astype(cp.float64) * np.float64(dt_s), np.float64(0.0))
    sfc["water_kg_m2"] = v_maximum(sfc["water_kg_m2"], sfc["water_kg_m2"].val.dtype.type(0.0))

    # ---- P7: Top-of-Model Wave Absorber (_top_sponge + _sponge_heating) & Outbound Exchange ----
    u_raw_top = _rev(batch_vars["u"])
    v_raw_top = _rev(batch_vars["v"])
    th_out = _rev(batch_vars["theta"])
    qv_out = _rev(batch_vars["qv"] * dry_in)

    if model.sponge_base_pa > 0.0:
        p_full_top = _rev(batch_vars["p_full"])
        p_half_top = _rev(batch_vars["p_half"])
        u_out, v_out, th_out = _absorber_step(model, u_raw_top, v_raw_top, th_out, p_full_top, p_half_top,
                                              dt_s, dtype)
    else:
        u_out, v_out = u_raw_top, v_raw_top

    vor_out, div_out = dg.t_vordiv_from_wind(tape, model.vector, u_out, v_out)
    an_out = dg.t_forward(tape, t, v_concatenate([th_out, qv_out], axis=0))

    out_atm: dict[str, Var] = {
        "vorticity": vor_out,
        "divergence": div_out,
        "theta": an_out[:nlev],
        "log_surface_pressure": atm_vars["log_surface_pressure"],
        "qv": an_out[nlev:],
    }
    for sp in ("qc", "qr", "qi", "qs", "qg"):
        out_atm[sp] = v_maximum(_rev(batch_vars[sp] * dry_in), dtype(0.0))
    for nm in NUMBER_MOMENTS:
        out_atm[nm] = v_maximum(_rev(batch_vars[nm]), dtype(0.0))

    return out_atm, sfc, phys, meta_cur
