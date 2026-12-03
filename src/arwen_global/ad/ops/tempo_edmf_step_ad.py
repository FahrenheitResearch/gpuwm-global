# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Complete differentiable physics half-step for the ``tempo_edmf`` suite.

Matches ``NativePhysicsRuntime`` bit-for-bit on forward (0 differing bytes) across:
  P0: Inbound exchange & bottom-up flip
  P1: RRTMGP radiation (Thompson cloud optics, full 9-kernel chain)
  P2: Revised MM5 surface layer (``sfclay_column`` FP64-internal AD + frozen/lead-tile updates)
  P3: Noah-MP land surface (all active CUDA kernels + slab helpers + CuPy glue via
      ``noahmp_bridge``, plus differentiable frozen-surface and inland-lake steps)
  P4: SA-TKE-EDMF FP64 boundary layer + GSL orographic drag (WRF gwd_opt = 3)
  P5: GFS SAS deep convection (0 B recorded forward) + NSCV shallow convection
  P6: TEMPO v3.2.5 microphysics (``aerosolaware=False, hailaware=False``) + differentiable
      ``tempo_water_closure = "trim"`` + effective radii (``effc/effi/effs``)
  P6b + P7: Native suite validation clip, local water closure, open-water exchange,
            top-of-model wave absorber, and outbound exchange.

Large saved 3D snapshots are stored in host RAM during forward and materialized one scheme
at a time during reverse so T127 fits under 20 GB VRAM and T255 fits under 48 GB VRAM.
"""
from __future__ import annotations

import copy
from typing import Any

import cupy as cp
import numpy as np

from .absorber_ad import absorber_step as _absorber_step
from ..autograd import (
    RecordingTape,
    Var,
    v_clip,
    v_concatenate,
    v_cos,
    v_exp,
    v_log,
    v_maximum,
    v_mean,
    v_minimum,
    v_pow,
    v_set_slice,
    v_sqrt,
    v_sum,
    v_where,
)
from . import dynamics_glue_ad as dg
from . import gwdo_gsl_ad as gsl_ad
from . import noahmp_bridge as nmp_bridge
from . import pbl_sfc_gwd_ad as psgad
from . import real_surface_ad as rsurf
from . import sas_nscv_ad as conv_ad
from . import satmedmf_ad as edmf_ad
from . import tempo_ad as tmp_ad
from .physics_half_ad import (
    _build_native_batch_snapshot,
    _column_water_var,
    _ensure_runtime,
    _priced_land_stores_var,
    _priced_runoff_var,
    _radiation_step_ad,
    _suite_water_column_var,
)
from arwen_global.constants import (
    DRY_AIR_CP,
    DRY_AIR_GAS_CONSTANT,
    GRAVITY_M_S2,
    KAPPA,
    NUMBER_MOMENTS,
    REFERENCE_PRESSURE_PA,
    WATER_SPECIES,
)
from arwen_global.physics import native_runtime as _native_runtime
from arwen_global.physics.native_runtime import (
    CONVECTIVE_RAIN_ACCUMULATOR,
    NOAH_HELD_FLUX_FIELDS,
    TEMPO_CREATED_WATER_TOLERANCE_ABSOLUTE_KG_M2,
    TEMPO_CREATED_WATER_TOLERANCE_RELATIVE,
)
from arwen_global.physics.native_state import (
    CUMULUS_DYNAMICS_QV_LANE,
    CUMULUS_DYNAMICS_THETA_LANE,
    CUMULUS_EXIT_QV,
    CUMULUS_EXIT_THETA,
    CUMULUS_EXIT_TIME_KEY,
)
from arwen_global.state import ArwenGlobalState
from arwen_global.water import (
    OCEAN_EXCHANGE_NAME,
    OPEN_WATER_EVAPORATION_BLOCK_S,
    OPEN_WATER_EVAPORATION_NAME,
    SOIL_LAYER_THICKNESS_M,
    exchange_columns,
)


def _to_host_dict(d: dict[str, cp.ndarray]) -> dict[str, np.ndarray]:
    return {k: cp.asnumpy(v) for k, v in d.items()}


def _to_gpu_dict(d: dict[str, np.ndarray], *, dtype=None) -> dict[str, cp.ndarray]:
    if dtype is None:
        return {k: cp.asarray(v) for k, v in d.items()}
    return {
        k: (cp.asarray(v, dtype=dtype) if np.issubdtype(v.dtype, np.floating) else cp.asarray(v))
        for k, v in d.items()
    }


def _sfclay_call_ad(
    tape: RecordingTape,
    runtime,
    u1: Var,
    v1: Var,
    t1: Var,
    q1: Var,
    p1: Var,
    dz1: Var,
    psfc: Var,
    v_tsk: Var,
    v_znt: Var,
    v_pblh: Var,
    v_mavail: Var,
    xland: cp.ndarray,
    v_qsfc: Var,
    v_zol: Var,
    v_ust: Var,
    v_mol: Var,
    v_hfx: Var,
    v_qfx: Var,
    lakemask: cp.ndarray,
    vegfra: cp.ndarray,
    *,
    tag: str = "sfclay",
    ad_precision: str = "float32",
) -> dict[str, Var]:
    """Differentiable single ``sfclay_column`` call (FP64-internal AD, host-offloaded snapshots)."""
    in_vars = {
        "u": u1, "v": v1, "t": t1, "qv": q1, "p": p1, "dz8w": dz1, "psfc": psfc,
        "tsk": v_tsk, "znt": v_znt, "pblh": v_pblh, "mavail": v_mavail,
        "qsfc": v_qsfc, "zol": v_zol, "ust": v_ust, "mol": v_mol,
        "hfx": v_hfx, "qfx": v_qfx,
    }
    in_raw = {k: cp.ascontiguousarray(v.val, dtype=cp.float32) for k, v in in_vars.items()}
    in_raw["xland"] = cp.ascontiguousarray(xland, dtype=cp.float32)
    in_raw["lakemask"] = cp.ascontiguousarray(lakemask, dtype=cp.float32)
    in_raw["vegfra"] = cp.ascontiguousarray(vegfra, dtype=cp.float32)
    sc = {
        "dx": float(runtime.options.dx_m),
        "isfflx": 1,
        "isftcflx": 3 if runtime.options.sfclay_ocean_roughness == "coare35" else 0,
        "iz0tlnd": int(runtime.options.sfclay_iz0tlnd),
        "option": int(runtime.options.sfclay_option),
    }
    fwd_out = psgad.sfclay_column_fwd(in_raw, sc)
    out_keys = (
        "znt", "ust", "mol", "hfx", "qfx", "qsfc", "zol", "wspd", "br",
        "fm", "fh", "u10", "v10", "chs", "chs2", "cqs2", "qgh", "t2", "th2", "q2",
    )
    out_vars = {k: tape.var(fwd_out[k].copy(), requires_grad=True, name=f"{tag}_{k}") for k in out_keys}
    in_host = _to_host_dict(in_raw)

    def _bwd():
        ob = {k: out_vars[k].zero_grad() for k in out_keys}
        if all(float(cp.max(cp.abs(x))) == 0.0 for x in ob.values()):
            return
        if ad_precision == "float64":
            in_g = _to_gpu_dict(in_host, dtype=cp.float64)
            ob_g = {k: v.astype(cp.float64, copy=False) for k, v in ob.items()}
        else:
            in_g = _to_gpu_dict(in_host)
            ob_g = ob
        g_in = psgad.sfclay_column_adj(in_g, ob_g, sc)
        for k, v in in_vars.items():
            if k in g_in:
                v.acc_grad(g_in[k])

    tape.record(f"{tag}_column", _bwd, out_vars=tuple(out_vars.values()))
    return out_vars


def _sfclay_step_tempo_edmf_ad(
    tape: RecordingTape,
    runtime,
    batch_vars: dict[str, Var],
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    dz: Var,
    batch_snap,
    pers_snap,
    bundle_template: ArwenGlobalState,
    xland: cp.ndarray,
    vegfra: cp.ndarray,
    meta: dict[str, Any],
    *,
    ad_precision: str = "float32",
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """P2: Surface layer with frozen/sea-ice/lake handling and partial-pack lead tile."""
    v_mavail, v_tsk, lakemask, frozen, seaice, lake = rsurf.prepare_sfclay_inputs(
        runtime, batch_snap, pers_snap, sfc_vars, bundle_template, xland
    )
    water = xland >= np.float32(1.5)
    out_vars = _sfclay_call_ad(
        tape, runtime,
        batch_vars["u"][0], batch_vars["v"][0], batch_vars["temperature"][0], batch_vars["qv"][0],
        batch_vars["p_full"][0], dz[0], batch_vars["p_half"][0],
        v_tsk, sfc_vars["roughness_m"], phys_vars["pblh"], v_mavail, xland,
        phys_vars["qsfc"], phys_vars["zol"], phys_vars["ust"], phys_vars["mol"],
        phys_vars["hfx"], phys_vars["qfx"], lakemask, vegfra,
        tag="sfclay", ad_precision=ad_precision,
    )
    for k in ("znt", "ust", "mol", "hfx", "qfx", "qsfc", "zol", "wspd", "br",
              "fm", "fh", "u10", "v10", "chs", "chs2", "cqs2", "qgh"):
        phys_vars[k] = out_vars[k]

    def _lead_sfclay():
        from arwen_global.physics import frozen_surface as _fs
        shape = sfc_vars["temperature_k"].shape
        tsk_lead = Var(cp.full(shape, np.float32(_fs.SEA_ICE_BOTTOM_K), dtype=cp.float32))
        mavail_lead = Var(cp.ones(shape, dtype=cp.float32))
        xland_lead = cp.full(shape, np.float32(2.0), dtype=cp.float32)
        return _sfclay_call_ad(
            tape, runtime,
            batch_vars["u"][0], batch_vars["v"][0], batch_vars["temperature"][0], batch_vars["qv"][0],
            batch_vars["p_full"][0], dz[0], batch_vars["p_half"][0],
            tsk_lead, phys_vars["lead_znt"], phys_vars["pblh"], mavail_lead, xland_lead,
            phys_vars["lead_qsfc"], phys_vars["lead_zol"], phys_vars["lead_ust"], phys_vars["lead_mol"],
            phys_vars["lead_hfx"], phys_vars["lead_qfx"], lakemask, vegfra,
            tag="sfclay_lead", ad_precision=ad_precision,
        )

    rsurf.post_sfclay_updates(runtime, batch_vars, phys_vars, bundle_template, meta, frozen, _lead_sfclay)
    sfc_vars["roughness_m"] = v_where(water, out_vars["znt"], sfc_vars["roughness_m"])
    phys_vars["t2"] = out_vars["t2"]
    phys_vars["th2"] = out_vars["th2"]
    phys_vars["q2"] = out_vars["q2"] / (np.float32(1.0) + out_vars["q2"])
    return frozen, seaice, lake


def _land_rain_split(rainbl: Var, deep: Var, shallow: Var) -> tuple[Var, Var, Var]:
    """Noah-MP's three liquid rain inputs from the land's accumulated rain, as native_runtime splits them:
    convective = clip(deep, 0, rain), shallow = clip(shallow, 0, rain - convective), non-convective =
    max(rain - convective - shallow, 0), each word the engine's.

    The derivative follows the total. Noah-MP reads only their sum (and its residual against the total), so the
    remainder carries ``rain - convective - shallow``'s derivative wherever it is not negative, its tie at 0
    included. With the clip's and the maximum's own tie rules (a tie goes to the clipped value and away from the
    maximum's constant) a column whose rain is all convective -- remainder exactly 0, the common case -- gave the
    total's derivative to the shallow rain and none to the total (measured on a T42 start: Noah-MP's land skin
    and sensible heat against the total 1/90 and 1/300 of their finite differences, and the same amounts against
    the shallow rain, whose finite differences are 0)."""
    f0 = np.float32(0.0)
    conv = v_clip(deep, f0, rainbl)
    shal = v_clip(shallow, f0, rainbl - conv)
    rest = rainbl - conv - shal
    value = v_maximum(rest, f0).val
    carrier = v_where(rest.val >= f0, rest, f0)
    # the engine's words (where a -0.0 remainder is +0.0 there, the carrier takes that word), with the carrier's
    # derivative
    same = cp.ascontiguousarray(value).view(cp.uint32) == cp.ascontiguousarray(carrier.val).view(cp.uint32)
    nonconv = v_where(same, carrier, carrier + (value - carrier.val))
    return conv, shal, nonconv


def _noahmp_land_step_ad(
    tape: RecordingTape,
    runtime,
    batch_vars: dict[str, Var],
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    dz: Var,
    batch_snap,
    pers_snap,
    bundle_template: ArwenGlobalState,
    xland: cp.ndarray,
    frozen: cp.ndarray,
    seaice: cp.ndarray,
    lake: cp.ndarray,
    meta: dict[str, Any],
    time_s: float,
) -> tuple[bool, dict[str, Any]]:
    """P3: Full differentiable Noah-MP LSM + frozen-surface + lake-surface step."""
    from gpuwm.core import noahmp_runtime as nmp

    bucket = runtime._bucket(time_s, runtime.options.land_surface_interval_s)
    due = bucket != int(meta["last_land_bucket"])
    if not due:
        if meta.get("last_land_time_s") is not None:
            land = xland < np.float32(1.5)
            for name in NOAH_HELD_FLUX_FIELDS:
                phys_vars[name] = v_where(land, phys_vars["noah_" + name], phys_vars[name])
        return False, meta

    prev = meta.get("last_land_time_s")
    elapsed = runtime.options.land_surface_interval_s
    if prev is not None:
        measured = float(time_s) - float(prev)
        if measured > 0.0:
            elapsed = measured

    if getattr(runtime, "_noahmp_params", None) is None:
        convention = runtime._statics_convention(pers_snap)
        runtime._noahmp_params = nmp.NoahmpRuntimeParameters(
            dataset_identifier=convention.landuse_dataset,
            dveg=4, opt_run=3, opt_crop=0, opt_irr=0, opt_tdrn=0, opt_soil=1,
        )
    if getattr(runtime, "_noahmp_geometry", None) is None:
        lat_h = cp.asnumpy(batch_snap.arrays["latitude_deg"])
        lon_h = cp.asnumpy(batch_snap.arrays["longitude_deg"])
        runtime._noahmp_geometry = nmp.NoahmpSolarGeometry(
            runtime.options.start_time, lat_h, lon_h,
        )

    s = sfc_vars["temperature_k"].shape
    skipped = (xland >= np.float32(1.5)) | frozen
    active = ~skipped
    xland_nmp = cp.ascontiguousarray(cp.where(skipped, np.float32(2.0), np.float32(1.0)), dtype=cp.float32)

    rainbl = phys_vars["land_rainbl"]
    snowbl = phys_vars["land_snowbl"]
    grplbl = phys_vars["land_graupelbl"]
    sr = (snowbl + grplbl) / v_maximum(rainbl, np.float32(1.0e-12))
    raincv_land, rainshv_land, rainncv_land = _land_rain_split(
        rainbl, phys_vars["noahmp_rain_deep"], phys_vars["noahmp_rain_shallow"])

    zero_v = lambda nm: Var(cp.zeros(s, dtype=cp.float32), name=nm)

    # Differentiable fields passed into noahmp_lsm_step
    field_vars: dict[str, Var] = {
        "psfc": batch_vars["p_half"][0],
        "chs2": phys_vars["chs2"],
        "cqs2": phys_vars["cqs2"],
        "t2": zero_v("nmp_t2"),
        "q2": zero_v("nmp_q2"),
        "th2": zero_v("nmp_th2"),
        "swdown": phys_vars["swdown"],
        "glw": phys_vars["glw"],
        "rainbl": rainbl,
        "sr": sr,
        "qsfc": phys_vars["qsfc"],
        "snow": phys_vars["noah_snow"],
        "snowh": phys_vars["noah_snowh"],
        "canwat": phys_vars["noah_canwat"],
        "tsk": sfc_vars["temperature_k"],
        "hfx": phys_vars["hfx"],
        "qfx": phys_vars["qfx"],
        "lh": phys_vars["noah_lh"],
        "grdflx": phys_vars["noah_grdflx"],
        "albedo": sfc_vars["albedo"],
        "snowc": phys_vars["noah_snowc"],
        "emiss": sfc_vars["emissivity"],
        "z0": sfc_vars["roughness_m"],
        "znt": sfc_vars["roughness_m"],
        "smstav": zero_v("nmp_smstav"),
        "smstot": zero_v("nmp_smstot"),
        "sfcrunoff": phys_vars["noah_sfcrunoff"],
        "udrunoff": phys_vars["noah_udrunoff"],
        "acsnow": zero_v("nmp_acsnow"),
        "acsnom": zero_v("nmp_acsnom"),
        "tslb": phys_vars["noah_tslb"],
        "smois": phys_vars["noah_smois"],
        "sh2o": phys_vars["noah_sh2o"],
        "raincv": raincv_land,
        "rainncv": rainncv_land,
        "rainshv": rainshv_land,
        "snowncv": snowbl,
        "graupelncv": grplbl,
        "hailncv": zero_v("nmp_hailncv"),
    }
    for name in nmp.NOAHMP_STATE_2D:
        field_vars[name] = phys_vars["noahmp_" + name]
    for name in nmp.NOAHMP_STATE_SNOW_3D:
        field_vars[name] = phys_vars["noahmp_" + name]
    for name in nmp.NOAHMP_STATE_SNOWSOIL_3D:
        field_vars[name] = phys_vars["noahmp_" + name]
    for name in nmp.NOAHMP_DIAGNOSTICS_2D:
        key = "noahmp_" + name
        field_vars[name] = phys_vars[key] if key in phys_vars else zero_v(f"nmp_diag_{name}")

    # Static / integer fields passed into noahmp_lsm_step
    surf_static = bundle_template.surface
    ivgtyp = cp.maximum(runtime._category(cp, surf_static.landuse_category), cp.int32(1))
    isltyp = cp.maximum(runtime._category(cp, surf_static.soil_category_top), cp.int32(1))
    static_fields: dict[str, cp.ndarray] = {
        "xland": xland_nmp,
        "xice": cp.ascontiguousarray(surf_static.sea_ice_fraction, dtype=cp.float32),
        "ivgtyp": cp.ascontiguousarray(ivgtyp, dtype=cp.int32),
        "isltyp": cp.ascontiguousarray(isltyp, dtype=cp.int32),
        "shdmax": cp.ascontiguousarray(np.float32(100.0) * surf_static.vegetation_fraction_max, dtype=cp.float32),
        "vegfra": cp.ascontiguousarray(np.float32(100.0) * surf_static.vegetation_fraction, dtype=cp.float32),
        "tmn": cp.ascontiguousarray(surf_static.deep_soil_temperature_k, dtype=cp.float32),
        "lai": cp.ascontiguousarray(surf_static.leaf_area_index, dtype=cp.float32),
    }
    for name in nmp.NOAHMP_STATE_INT_2D:
        static_fields[name] = cp.ascontiguousarray(phys_vars["noahmp_" + name].val, dtype=cp.int32)

    # Save pre-step Vars for skipped columns and water-closure booking
    preserved_3d = {
        "smois": phys_vars["noah_smois"],
        "tslb": phys_vars["noah_tslb"],
        "sh2o": phys_vars["noah_sh2o"],
    }
    preserved_2d = {
        "tsk": sfc_vars["temperature_k"],
        "albedo": sfc_vars["albedo"],
        "emiss": sfc_vars["emissivity"],
        "znt": sfc_vars["roughness_m"],
        "hfx": phys_vars["hfx"],
        "qfx": phys_vars["qfx"],
        "qsfc": phys_vars["qsfc"],
        "lh": phys_vars["noah_lh"],
        "grdflx": phys_vars["noah_grdflx"],
        "canwat": phys_vars["noah_canwat"],
        "snow": phys_vars["noah_snow"],
        "snowh": phys_vars["noah_snowh"],
        "snowc": phys_vars["noah_snowc"],
        "sfcrunoff": phys_vars["noah_sfcrunoff"],
        "udrunoff": phys_vars["noah_udrunoff"],
        "wslakexy": phys_vars["noahmp_wslakexy"],
    }

    land_frac = surf_static.land_fraction
    stores_before = _priced_land_stores_var(sfc_vars, phys_vars, land_frac)
    runoff_before = _priced_runoff_var(phys_vars, land_frac)

    atmo_vars = {
        "temperature": batch_vars["temperature"],
        "qv": batch_vars["qv"],
        "u": batch_vars["u"],
        "v": batch_vars["v"],
        "dz": dz,
        "p_interface": batch_vars["p_half"],
    }
    precip_vars = {
        "raincv": raincv_land,
        "rainncv": rainncv_land,
        "rainshv": rainshv_land,
        "snowncv": snowbl,
        "graupelncv": grplbl,
        "hailncv": field_vars["hailncv"],
    }

    output_keys = tuple(dict.fromkeys([
        "tsk", "albedo", "emiss", "znt", "hfx", "qfx", "qsfc", "lh", "grdflx",
        "canwat", "snow", "snowh", "snowc", "sfcrunoff", "udrunoff",
        "tslb", "smois", "sh2o", "t2", "q2", "th2",
        *nmp.NOAHMP_STATE_2D,
        *nmp.NOAHMP_STATE_SNOW_3D,
        *nmp.NOAHMP_STATE_SNOWSOIL_3D,
        *[nm for nm in nmp.NOAHMP_DIAGNOSTICS_2D if ("noahmp_" + nm) in phys_vars],
    ]))

    cosz = runtime._noahmp_geometry.cosz(float(time_s))
    nmp_out, _kcounts = nmp_bridge.run_noahmp_lsm_step_ad(
        tape,
        field_vars=field_vars,
        static_fields=static_fields,
        atmo_vars=atmo_vars,
        precip_vars=precip_vars,
        params=runtime._noahmp_params,
        geometry=runtime._noahmp_geometry,
        coszen=cosz,
        dt=float(elapsed),
        dx=float(runtime.options.dx_m),
        dzs=SOIL_LAYER_THICKNESS_M,
        itimestep=int(meta["native_calls"]) + 1,
        elapsed_seconds=float(time_s),
        output_keys=output_keys,
    )

    # Restore skipped columns (water, sea ice, frozen land ice) cleanly on Vars
    nmp_out = dict(nmp_out)
    for nm, held in preserved_3d.items():
        nmp_out[nm] = v_where(skipped[None], held, nmp_out[nm])
    for nm, held in preserved_2d.items():
        nmp_out[nm] = v_where(skipped, held, nmp_out[nm])

    # Write back surface state & held fluxes (matches native_runtime._noahmp_land_step:1461-1479)
    sfc_vars["temperature_k"] = v_where(active, nmp_out["tsk"], sfc_vars["temperature_k"])
    sfc_vars["albedo"] = v_where(active, nmp_out["albedo"], sfc_vars["albedo"])
    sfc_vars["emissivity"] = v_where(active, nmp_out["emiss"], sfc_vars["emissivity"])
    sfc_vars["roughness_m"] = v_where(active, nmp_out["znt"], sfc_vars["roughness_m"])
    sfc_vars["soil_temperature_k"] = nmp_out["tslb"]
    sfc_vars["soil_water_fraction"] = nmp_out["smois"]

    phys_vars["znt"] = v_where(active, nmp_out["znt"], phys_vars["znt"])
    for pname, key in (
        ("hfx", "hfx"), ("qfx", "qfx"), ("qsfc", "qsfc"),
        ("noah_hfx", "hfx"), ("noah_qfx", "qfx"), ("noah_qsfc", "qsfc"),
        ("noah_lh", "lh"), ("noah_grdflx", "grdflx"),
    ):
        phys_vars[pname] = v_where(active, nmp_out[key], phys_vars[pname])
    for pname, key in (
        ("noah_canwat", "canwat"), ("noah_snow", "snow"), ("noah_snowh", "snowh"),
        ("noah_snowc", "snowc"), ("noah_sfcrunoff", "sfcrunoff"), ("noah_udrunoff", "udrunoff"),
        ("noah_tslb", "tslb"), ("noah_smois", "smois"), ("noah_sh2o", "sh2o"),
    ):
        phys_vars[pname] = nmp_out[key]
    for name in ("t2", "q2", "th2"):
        if name in phys_vars:
            phys_vars[name] = v_where(active, nmp_out[name], phys_vars[name])
    for name in nmp.NOAHMP_STATE_2D:
        phys_vars["noahmp_" + name] = nmp_out[name]
    for name in nmp.NOAHMP_STATE_SNOW_3D:
        phys_vars["noahmp_" + name] = nmp_out[name]
    for name in nmp.NOAHMP_STATE_SNOWSOIL_3D:
        phys_vars["noahmp_" + name] = nmp_out[name]
    for name in nmp.NOAHMP_DIAGNOSTICS_2D:
        key = "noahmp_" + name
        if key in phys_vars:
            phys_vars[key] = nmp_out[name]
    # Note: integer 2D Noah-MP state (e.g. isnowxy) may have been updated in-place by noahmp_lsm_step
    for name in nmp.NOAHMP_STATE_INT_2D:
        phys_vars["noahmp_" + name] = Var(static_fields[name].copy())

    # Exact water-closure booking
    runoff_delta = _priced_runoff_var(phys_vars, land_frac) - runoff_before
    sfc_vars["water_kg_m2"] = sfc_vars["water_kg_m2"] - (
        (_priced_land_stores_var(sfc_vars, phys_vars, land_frac) - stores_before) + runoff_delta
    ).astype(sfc_vars["water_kg_m2"].val.dtype)
    phys_vars["water_outflow_kg_m2"] = phys_vars["water_outflow_kg_m2"] + runoff_delta.astype(
        phys_vars["water_outflow_kg_m2"].val.dtype
    )

    zero_f32 = lambda: Var(cp.zeros(s, dtype=cp.float32))
    phys_vars["land_rainbl"] = zero_f32()
    phys_vars["land_snowbl"] = zero_f32()
    phys_vars["land_graupelbl"] = zero_f32()
    phys_vars["noahmp_rain_deep"] = zero_f32()
    phys_vars["noahmp_rain_shallow"] = zero_f32()

    rsurf.frozen_surface_step_ad(runtime, batch_vars, sfc_vars, phys_vars, bundle_template, pers_snap, elapsed, frozen, seaice)
    if bool(cp.any(frozen).item()):
        meta["frozen_surface_calls"] = int(meta.get("frozen_surface_calls", 0)) + 1
    rsurf.lake_surface_step_ad(runtime, sfc_vars, phys_vars, bundle_template, elapsed, lake)
    if bool(cp.any(lake).item()):
        meta["lake_surface_calls"] = int(meta.get("lake_surface_calls", 0)) + 1

    meta["last_land_bucket"] = bucket
    meta["last_land_time_s"] = float(time_s)
    return True, meta


def _satmedmf_gsl_step_ad(
    tape: RecordingTape,
    runtime,
    batch_vars: dict[str, Var],
    dry_in: Var,
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    dz: Var,
    bundle_template: ArwenGlobalState,
    xland: cp.ndarray,
    dt_s: float,
    meta: dict[str, Any],
    *,
    ad_precision: str = "float32",
) -> dict[str, Any]:
    """P4: SA-TKE-EDMF FP64 PBL + GSL Orographic Drag (gwd_opt=3) with host-offloaded snapshots."""
    import gpuwm.core.satmedmf as _satmedmf

    nz, nlat, nlon = batch_vars["u"].shape
    n = nlat * nlon
    if "tke_edmf" not in phys_vars or tuple(phys_vars["tke_edmf"].shape) != (nz, nlat, nlon):
        phys_vars["tke_edmf"] = Var(cp.full((nz, nlat, nlon), np.float32(0.01), dtype=cp.float32))

    # Build SA-TKE-EDMF FP64 inputs differentiably via Vars (matches native_runtime._satmedmf_pbl)
    def _col(v: Var) -> Var:
        return v.astype(cp.float64).reshape(nz, n).T

    def _surf(v: Var) -> Var:
        return v.astype(cp.float64).reshape(n)

    rv = _col(batch_vars["qv"])
    denom = np.float64(1.0) + rv
    q0 = rv / denom
    q1 = _col(batch_vars["qc"]) / denom
    q2 = _col(batch_vars["qr"]) / denom
    q3 = _col(batch_vars["qi"]) / denom
    q4 = v_maximum(_col(phys_vars["tke_edmf"]), np.float64(1.0e-6))

    p = _col(batch_vars["p_full"])
    pi = batch_vars["p_half"].astype(cp.float64).reshape(nz + 1, n).T
    exner = _col(batch_vars["exner"])
    psk = v_pow(pi[:, 0] / np.float64(100000.0), np.float64(DRY_AIR_GAS_CONSTANT / DRY_AIR_CP))

    # Cumsum along axis=1 for zi/zm (differentiable!)
    dz64 = _col(dz)
    zi_v = cp.zeros((n, nz + 1), dtype=cp.float64, order="F")
    zi_v[:, 1:] = cp.cumsum(dz64.val, axis=1)
    zi_var = tape.var(zi_v, requires_grad=True, name="edmf_zi")

    def _bwd_zi():
        if zi_var.grad is not None:
            g_zi = zi_var.grad[:, 1:]
            # Reverse of cumsum along axis=1 is flipped cumsum
            g_dz = cp.cumsum(g_zi[:, ::-1], axis=1)[:, ::-1]
            dz64.acc_grad(g_dz)

    tape.record("edmf_zi_cumsum", _bwd_zi, out_vars=(zi_var,))
    zm_var = np.float64(0.5) * (zi_var[:, :-1] + zi_var[:, 1:])

    t_k = _col(batch_vars["theta"]) * exner
    rho0 = p[:, 0] / (np.float64(DRY_AIR_GAS_CONSTANT) * v_maximum(t_k[:, 0], np.float64(100.0)))
    rough = _surf(phys_vars["znt"])
    green_arr = cp.asarray(bundle_template.surface.vegetation_fraction, dtype=cp.float64).reshape(n) * 0.01
    rough_frac = v_clip((rough - np.float64(0.1)) / np.float64(0.9), np.float64(0.0), np.float64(1.0))
    zvfun_raw = v_sqrt(rough_frac * cp.maximum(green_arr, 0.1))
    is_land_n = cp.asarray(xland, dtype=cp.float64).reshape(n) < 1.5
    zvfun = v_where(is_land_n, zvfun_raw, np.float64(0.0))

    u_col = _col(batch_vars["u"])
    v_col = _col(batch_vars["v"])
    swh_col = _col(phys_vars["rad_rthratensw"]) * exner
    hlw_col = _col(phys_vars["rad_rthratenlw"]) * exner
    phii_col = zi_var * np.float64(GRAVITY_M_S2)
    phil_col = zm_var * np.float64(GRAVITY_M_S2)

    sfc_cols = [
        psk,
        _surf(phys_vars["br"]),
        np.float64(100.0) * rough,
        _surf(sfc_vars["temperature_k"]),
        _surf(phys_vars["hfx"]) / (rho0 * np.float64(1004.6)),
        _surf(phys_vars["qfx"]) / rho0,
        _surf(phys_vars["ust"]) * _surf(phys_vars["ust"]),
        _surf(phys_vars["wspd"]),
        _surf(phys_vars["u10"]),
        _surf(phys_vars["v10"]),
        _surf(phys_vars["fm"]),
        _surf(phys_vars["fh"]),
        Var(cp.ones(n, dtype=cp.float64)),
        Var(cp.full(n, float(runtime.options.dx_m) ** 2, dtype=cp.float64)),
        zvfun,
        Var(green_arr),
    ]
    sfc_mat = cp.empty((n, 16), dtype=cp.float64, order="F")
    for j, sv in enumerate(sfc_cols):
        sfc_mat[:, j] = sv.val
    sfc_var = tape.var(sfc_mat, requires_grad=True, name="edmf_sfc")

    def _bwd_sfc_pack():
        if sfc_var.grad is not None:
            for j, sv in enumerate(sfc_cols):
                if sv.requires_grad:
                    sv.acc_grad(sfc_var.grad[:, j])

    tape.record("edmf_sfc_pack", _bwd_sfc_pack, out_vars=(sfc_var,))

    q_mat = cp.empty((n, nz, 5), dtype=cp.float64, order="F")
    for j, qv_c in enumerate((q0, q1, q2, q3, q4)):
        q_mat[:, :, j] = qv_c.val
    q_var = tape.var(q_mat, requires_grad=True, name="edmf_q")

    def _bwd_q_pack():
        if q_var.grad is not None:
            for j, qv_c in enumerate((q0, q1, q2, q3, q4)):
                qv_c.acc_grad(q_var.grad[:, :, j])

    tape.record("edmf_q_pack", _bwd_q_pack, out_vars=(q_var,))

    edmf_inputs = {
        "u": cp.asfortranarray(u_col.val),
        "v": cp.asfortranarray(v_col.val),
        "t": cp.asfortranarray(t_k.val),
        "q": q_mat,
        "swh": cp.asfortranarray(swh_col.val),
        "hlw": cp.asfortranarray(hlw_col.val),
        "prsi": cp.asfortranarray(pi.val),
        "prsl": cp.asfortranarray(p.val),
        "prslk": cp.asfortranarray(exner.val),
        "phii": cp.asfortranarray(phii_col.val),
        "phil": cp.asfortranarray(phil_col.val),
        "sfc": sfc_mat,
    }
    chunk = 32768
    if n <= chunk:
        raw = _satmedmf.run_device(edmf_inputs, dt=float(dt_s))
    else:
        raw = None
        for i0 in range(0, n, chunk):
            i1 = min(n, i0 + chunk)
            sub = {k: cp.asfortranarray(v[i0:i1]) for k, v in edmf_inputs.items()}
            part = _satmedmf.run_device(sub, dt=float(dt_s))
            if raw is None:
                raw = {k: cp.empty((n,) + v.shape[1:], dtype=v.dtype, order="F") for k, v in part.items()}
            for k, v in part.items():
                raw[k][i0:i1] = v
    # gpuwm 3.0.8's SA-TKE-EDMF keeps its launch workspace between calls, sized at a quarter of the card memory
    # free at its first call; the derivative reads only the outputs copied below. Give it back, as native_runtime
    # does after the forecast's call (T127, one band: the stage held 5.1 GiB of the half's pool with it).
    _native_runtime.release_engine_workspace(_satmedmf)

    # Wrap raw outputs (du, dv, tdt, rtg, hpbl) with satmedmf_ad reverse!
    v_du_r = tape.var(raw["du"].copy(), requires_grad=True, name="edmf_du")
    v_dv_r = tape.var(raw["dv"].copy(), requires_grad=True, name="edmf_dv")
    v_dt_r = tape.var(raw["tdt"].copy(), requires_grad=True, name="edmf_tdt")
    v_rtg_r = tape.var(raw["rtg"].copy(), requires_grad=True, name="edmf_rtg")
    v_hpbl_r = tape.var(raw["hpbl"].copy(), requires_grad=True, name="edmf_hpbl")

    edmf_in_vars = {
        "u": u_col, "v": v_col, "t": t_k, "q": q_var,
        "swh": swh_col, "hlw": hlw_col, "prsi": pi, "prsl": p,
        "prslk": exner, "phii": phii_col, "phil": phil_col, "sfc": sfc_var,
    }
    # Host-offload SA-TKE-EDMF FP64 input arrays (saves ~1.2 GB VRAM at T255!)
    edmf_in_host = {k: cp.asnumpy(v) for k, v in edmf_inputs.items()}

    def _bwd_edmf():
        out_b = {
            "du": v_du_r.zero_grad().astype(cp.float64, copy=False),
            "dv": v_dv_r.zero_grad().astype(cp.float64, copy=False),
            "tdt": v_dt_r.zero_grad().astype(cp.float64, copy=False),
            "rtg": v_rtg_r.zero_grad().astype(cp.float64, copy=False),
            "hpbl": v_hpbl_r.zero_grad().astype(cp.float64, copy=False),
        }
        if all(float(cp.max(cp.abs(x))) == 0.0 for x in out_b.values()):
            return
        in_g = {k: cp.asfortranarray(cp.asarray(v)) for k, v in edmf_in_host.items()}
        grads_e = edmf_ad.satmedmf_column_adj(in_g, out_b, dt=float(dt_s))
        for k, v in edmf_in_vars.items():
            if k in grads_e:
                v.acc_grad(grads_e[k])
        del in_g, grads_e
        cp.get_default_memory_pool().free_all_blocks()

    tape.record("satmedmf_column", _bwd_edmf, out_vars=(v_du_r, v_dv_r, v_dt_r, v_rtg_r, v_hpbl_r))

    # Differentiable recover_physics_rates (matches gpuwm.core.satmedmf.recover_physics_rates bit-for-bit!)
    inv_dt = np.float64(1.0 / float(dt_s))
    du_3d = v_du_r.T.reshape(nz, nlat, nlon).astype(cp.float32)
    dv_3d = v_dv_r.T.reshape(nz, nlat, nlon).astype(cp.float32)
    dtheta_3d = (v_dt_r / exner).T.reshape(nz, nlat, nlon).astype(cp.float32)

    q_after = q_var + np.float64(dt_s) * v_rtg_r
    qv_after = v_clip(q_after[:, :, 0], np.float64(0.0), np.float64(0.99))
    dry_after = np.float64(1.0) - qv_after
    rv_after = qv_after / dry_after
    dqv_3d = ((rv_after - q_var[:, :, 0] / (np.float64(1.0) - q_var[:, :, 0])) * inv_dt).T.reshape(nz, nlat, nlon).astype(cp.float32)
    dqc_3d = ((v_maximum(q_after[:, :, 1], np.float64(0.0)) / dry_after - q_var[:, :, 1] / (np.float64(1.0) - q_var[:, :, 0])) * inv_dt).T.reshape(nz, nlat, nlon).astype(cp.float32)
    dqi_3d = ((v_maximum(q_after[:, :, 3], np.float64(0.0)) / dry_after - q_var[:, :, 3] / (np.float64(1.0) - q_var[:, :, 0])) * inv_dt).T.reshape(nz, nlat, nlon).astype(cp.float32)
    dtke_3d = v_rtg_r[:, :, 4].T.reshape(nz, nlat, nlon).astype(cp.float32)

    # Exact forward override from gpuwm.core.satmedmf.recover_physics_rates for 0 B parity
    rates_exact = _satmedmf.recover_physics_rates(edmf_inputs, raw, (nz, nlat, nlon), float(dt_s))
    du_3d.val = cp.ascontiguousarray(rates_exact["du"], dtype=cp.float32)
    dv_3d.val = cp.ascontiguousarray(rates_exact["dv"], dtype=cp.float32)
    dtheta_3d.val = cp.ascontiguousarray(rates_exact["dtheta"], dtype=cp.float32)
    dqv_3d.val = cp.ascontiguousarray(rates_exact["dqv"], dtype=cp.float32)
    dqc_3d.val = cp.ascontiguousarray(rates_exact["dqc"], dtype=cp.float32)
    dqi_3d.val = cp.ascontiguousarray(rates_exact["dqi"], dtype=cp.float32)
    dtke_3d.val = cp.ascontiguousarray(rates_exact["dtke_edmf"], dtype=cp.float32)

    phys_vars["tke_edmf"] = v_clip(
        phys_vars["tke_edmf"] + np.float32(dt_s) * dtke_3d,
        np.float32(1.0e-6),
        np.float32(50.0),
    )
    hpbl_2d = v_hpbl_r.reshape(nlat, nlon).astype(cp.float32)
    hpbl_2d.val = cp.ascontiguousarray(raw["hpbl"].reshape(nlat, nlon), dtype=cp.float32)
    kpbl_satmedmf = cp.ascontiguousarray(raw["kpbl"].reshape(nlat, nlon), dtype=cp.int32)

    # ---- GSL Orographic Drag (gwd_opt = 3) ----
    if runtime.options.orographic_drag_enabled and runtime.options.orographic_drag == "gsl":
        from arwen_global.physics.orographic_drag import (
            _derive_gsl_small_scale,
            stamp_identity,
        )
        from gpuwm.core.terrain_drag import gsl_kpblmax

        stamp_identity(meta, runtime.orographic_statistics)
        # Build layer-center height z (nz, nlat, nlon) from float64 cumsum of dz, matching terrain_drag._column_inputs!
        depth64 = dz.val.astype(cp.float64)
        z_int = cp.ascontiguousarray(
            cp.concatenate(
                [cp.zeros((1, nlat, nlon), dtype=cp.float64), cp.cumsum(depth64, axis=0)],
                axis=0,
            ).astype(cp.float32)
        )
        z_mid = cp.ascontiguousarray(cp.float32(0.5) * (z_int[:-1] + z_int[1:]))
        z_var = tape.var(z_mid, requires_grad=True, name="gsl_z_mid")

        def _bwd_z():
            if z_var.grad is not None:
                gz = z_var.grad
                g_dz = cp.cumsum(gz[::-1], axis=0)[::-1] - cp.float32(0.5) * gz
                dz.acc_grad(g_dz)

        tape.record("gsl_z_mid_cumsum", _bwd_z, out_vars=(z_var,))

        planes = runtime.orographic_statistics.band(None, cp, (nlat, nlon))
        ls_d = {
            "var": planes["VARLS"] if "VARLS" in planes else planes["VAR"],
            "con": planes["CONLS"] if "CONLS" in planes else planes["CON"],
            "oa": [planes[f"OA{m}LS"] if f"OA{m}LS" in planes else planes[f"OA{m}"] for m in range(1, 5)],
            "ol": [planes[f"OL{m}LS"] if f"OL{m}LS" in planes else planes[f"OL{m}"] for m in range(1, 5)],
        }
        ss_d = _derive_gsl_small_scale(planes, cp)
        oa4_ls = cp.ascontiguousarray(cp.stack(ls_d["oa"], axis=0), dtype=cp.float32)
        ol4_ls = cp.ascontiguousarray(cp.stack(ls_d["ol"], axis=0), dtype=cp.float32)
        oa4_ss = cp.ascontiguousarray(cp.stack(ss_d["oa"], axis=0), dtype=cp.float32)
        ol4_ss = cp.ascontiguousarray(cp.stack(ss_d["ol"], axis=0), dtype=cp.float32)
        kpbl_gsl = cp.ascontiguousarray(kpbl_satmedmf, dtype=cp.int32)
        p_half_v = batch_vars["p_half"].val
        p_full_v = batch_vars["p_full"].val
        p_sfc = float(cp.mean(p_half_v[0]))
        p_top = float(cp.mean(p_half_v[-1]))
        denom_p = max(p_sfc - p_top, 1.0)
        znu = [(float(cp.mean(p_full_v[k])) - p_top) / denom_p for k in range(nz)]
        kpblmax = int(gsl_kpblmax(znu))

        gsl_in_vars = {
            "u": batch_vars["u"], "v": batch_vars["v"], "t": batch_vars["temperature"],
            "qv": batch_vars["qv"], "p": batch_vars["p_full"], "p_interface": batch_vars["p_half"],
            "pi": batch_vars["exner"], "z": z_var, "dz": dz, "hpbl": hpbl_2d,
            "du": du_3d, "dv": dv_3d,
        }
        gsl_in_raw = {k: cp.ascontiguousarray(v.val, dtype=cp.float32) for k, v in gsl_in_vars.items()}
        gsl_in_raw.update({
            "var": ls_d["var"], "oc1": ls_d["con"], "oa4": oa4_ls, "ol4": ol4_ls,
            "varss": ss_d["var"], "oc1ss": ss_d["con"], "oa4ss": oa4_ss, "ol4ss": ol4_ss,
        })
        gsl_aux = {
            "sina": cp.zeros((nlat, nlon), dtype=cp.float32),
            "cosa": cp.ones((nlat, nlon), dtype=cp.float32),
            "xland": cp.ascontiguousarray(xland, dtype=cp.float32),
            "br": cp.ascontiguousarray(phys_vars["br"].val, dtype=cp.float32),
            "kpbl": kpbl_gsl,
        }
        gsl_sc = {"dx": float(runtime.options.dx_m), "dt": float(dt_s), "kpblmax": kpblmax}
        gsl_out = gsl_ad.gwdo_gsl_fwd(gsl_in_raw, gsl_aux, gsl_sc)
        du_out = tape.var(gsl_out["du"].copy(), requires_grad=True, name="gsl_du")
        dv_out = tape.var(gsl_out["dv"].copy(), requires_grad=True, name="gsl_dv")
        gsl_in_host = _to_host_dict(gsl_in_raw)
        gsl_aux_host = _to_host_dict(gsl_aux)

        def _bwd_gsl():
            ob = {"du": du_out.zero_grad(), "dv": dv_out.zero_grad()}
            if float(cp.max(cp.abs(ob["du"]))) == 0.0 and float(cp.max(cp.abs(ob["dv"]))) == 0.0:
                return
            dt_ad = cp.float64 if ad_precision == "float64" else cp.float32
            in_g = _to_gpu_dict(gsl_in_host, dtype=dt_ad)
            aux_g = _to_gpu_dict(gsl_aux_host, dtype=dt_ad)
            ob_g = {k: v.astype(dt_ad, copy=False) for k, v in ob.items()}
            g_in = gsl_ad.gwdo_gsl_adj(in_g, ob_g, aux_g, gsl_sc, dtype=dt_ad)
            for k, v in gsl_in_vars.items():
                if k in g_in:
                    v.acc_grad(g_in[k])

        tape.record("gwdo_gsl_column", _bwd_gsl, out_vars=(du_out, dv_out))
        du_3d, dv_3d = du_out, dv_out

    # Apply PBL + GSL tendencies & book reservoir water credit
    step = np.float32(dt_s)
    col_before = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
    batch_vars["u"] = batch_vars["u"] + step * du_3d
    batch_vars["v"] = batch_vars["v"] + step * dv_3d
    batch_vars["theta"] = batch_vars["theta"] + step * dtheta_3d
    batch_vars["qv"] = batch_vars["qv"] + step * dqv_3d
    batch_vars["qc"] = batch_vars["qc"] + step * dqc_3d
    batch_vars["qi"] = batch_vars["qi"] + step * dqi_3d
    col_after = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
    sfc_vars["water_kg_m2"] = sfc_vars["water_kg_m2"] + (col_before - col_after).astype(sfc_vars["water_kg_m2"].val.dtype)
    phys_vars["pblh"] = hpbl_2d

    return {
        "dtheta": dtheta_3d,
        "dqv": dqv_3d,
        "hpbl": hpbl_2d,
        "satmedmf_kpbl": kpbl_satmedmf,
    }


def _gfs_sas_nscv_step_ad(
    tape: RecordingTape,
    runtime,
    batch_vars: dict[str, Var],
    dry_in: Var,
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    dz: Var,
    xland: cp.ndarray,
    dt_s: float,
    cfg,
) -> None:
    """P5: GFS SAS deep convection (0 B forward) + NSCV shallow convection."""
    nz, ny, nx = batch_vars["u"].shape
    p_full = batch_vars["p_full"]
    p_half = batch_vars["p_half"]
    rho_full = p_full / (np.float32(DRY_AIR_GAS_CONSTANT) * batch_vars["virtual_temperature"])
    omega = batch_vars["omega_half"]

    rho_half = v_concatenate(
        [rho_full[0:1], np.float32(0.5) * (rho_full[:-1] + rho_full[1:]), rho_full[-1:]],
        axis=0,
    )
    w_half = -omega / v_maximum(rho_half * np.float32(GRAVITY_M_S2), np.float32(1.0e-12))
    xland_bin = cp.ascontiguousarray(cp.where(xland >= np.float32(1.5), np.float32(2.0), np.float32(1.0)), dtype=cp.float32)

    height_v = cp.cumsum(dz.val, axis=0) - np.float32(0.5) * dz.val
    kpbl_cu = cp.ascontiguousarray(cp.maximum(cp.sum(height_v < phys_vars["pblh"].val[None], axis=0), 1), dtype=cp.int32)

    # ---- Deep convection: GFS SAS (5-stage AD, 0 B forward) ----
    # Matches gpuwm.core.sas.GfsSas: passes current temperature/qv (entry is None for gfs_sas)
    sas_in_vars = {
        "u": batch_vars["u"], "v": batch_vars["v"], "t": batch_vars["temperature"],
        "qv": batch_vars["qv"], "qc": batch_vars["qc"], "qi": batch_vars["qi"],
        "p": p_full, "p8w": p_half, "pi": batch_vars["exner"],
        "rho": rho_full, "dz": dz, "w": w_half, "hpbl": phys_vars["pblh"],
    }
    sas_raw = {k: cp.ascontiguousarray(v.val, dtype=cp.float32) for k, v in sas_in_vars.items()}
    sas_raw["xland"] = xland_bin
    sas_raw["kpbl"] = kpbl_cu
    sas_raw["hbot"] = cp.ascontiguousarray(phys_vars["sas_hbot"].val, dtype=cp.float32)
    sas_raw["htop"] = cp.ascontiguousarray(phys_vars["sas_htop"].val, dtype=cp.float32)
    # radiation_convective_cloud = "samf": the convection's cloud water and cover for the radiation, written
    # into the physics planes as the engine writes them (native_runtime: the deep cloud replaces the planes,
    # the shallow one adds its water and joins its cover). Output only: the radiation reads them at its next
    # call, so a window that crosses one records the engine's radiation. They carry no derivative.
    samf = getattr(runtime.options, "radiation_convective_cloud", "none") == "samf"
    sas_sc = {
        "dt": float(dt_s),
        "pgcon": float(runtime.options.sas_pgcon),
        "shalconv": int(runtime.options.sas_shalconv),
        "mp_physics": int(getattr(cfg, "mp_physics", 8)),
        "convective_cloud": samf,
    }
    sas_fwd = conv_ad.sas_chain_fwd(sas_raw, sas_sc)
    sas_out_keys = ("rthcuten", "rqvcuten", "rqccuten", "rqicuten", "raincv")
    sas_out_vars = {k: tape.var(sas_fwd[k].copy(), requires_grad=True, name=f"sas_{k}") for k in sas_out_keys}
    phys_vars["sas_hbot"] = Var(sas_fwd["hbot"].copy())
    phys_vars["sas_htop"] = Var(sas_fwd["htop"].copy())
    if samf:
        phys_vars["cnv_cloud_water"] = Var(cp.ascontiguousarray(sas_fwd["cnvw"], dtype=cp.float32).copy())
        phys_vars["cnv_cloud_cover"] = Var(cp.ascontiguousarray(sas_fwd["cnvc"], dtype=cp.float32).copy())
    sas_in_host = _to_host_dict(sas_raw)

    def _bwd_sas():
        ob = {k: sas_out_vars[k].zero_grad() for k in sas_out_keys}
        if all(float(cp.max(cp.abs(x))) == 0.0 for x in ob.values()):
            return
        in_g = _to_gpu_dict(sas_in_host)
        g_in = conv_ad.sas_chain_adj(in_g, ob, sas_sc)
        for k, v in sas_in_vars.items():
            if k in g_in:
                v.acc_grad(g_in[k])
        del in_g, g_in
        conv_ad.clear_tape_buffers()

    tape.record("gfs_sas_chain", _bwd_sas, out_vars=tuple(sas_out_vars.values()))

    # Apply SAS tendencies + exact water booking (matches native_runtime._apply_cumulus_result)
    step = np.float32(dt_s)
    col_before = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
    dp_inv_g = dry_in.astype(cp.float64) * batch_vars["dp"].astype(cp.float64) / np.float64(GRAVITY_M_S2)
    batch_vars["theta"] = batch_vars["theta"] + step * sas_out_vars["rthcuten"]
    rain_model = None
    for rate_k, dst_k in (("rqvcuten", "qv"), ("rqccuten", "qc"), ("rqicuten", "qi")):
        inc = step * sas_out_vars[rate_k]
        batch_vars[dst_k] = batch_vars[dst_k] + inc
        taken = -v_sum(inc.astype(cp.float64) * dp_inv_g, axis=0)
        rain_model = taken if rain_model is None else (rain_model + taken)
    batch_vars["temperature"] = batch_vars["theta"] * batch_vars["exner"]
    col_after = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
    removed = col_before - col_after
    sfc_vars["water_kg_m2"] = sfc_vars["water_kg_m2"] + removed.astype(sfc_vars["water_kg_m2"].val.dtype)

    landed = v_maximum(rain_model, np.float64(0.0)).astype(cp.float32)
    phys_vars[CONVECTIVE_RAIN_ACCUMULATOR] = phys_vars[CONVECTIVE_RAIN_ACCUMULATOR] + landed
    phys_vars["land_rainbl"] = phys_vars["land_rainbl"] + landed
    if "noahmp_rain_deep" in phys_vars:
        phys_vars["noahmp_rain_deep"] = phys_vars["noahmp_rain_deep"] + landed

    # ---- Shallow convection: NSCV (shcu_physics = 4) ----
    if getattr(runtime.options, "shallow_cumulus", "none") == "nscv":
        nscv_in_vars = {
            "t": batch_vars["temperature"], "qv": batch_vars["qv"],
            "qc": batch_vars["qc"], "qi": batch_vars["qi"],
            "p": p_full, "p8w": p_half, "pi": batch_vars["exner"],
            "rho": rho_full, "u": batch_vars["u"], "v": batch_vars["v"],
            "dz8w": dz, "w": w_half, "raincv": sas_out_vars["raincv"],
            "hpbl": phys_vars["pblh"], "hfx": phys_vars["hfx"], "qfx": phys_vars["qfx"],
        }
        nscv_raw = {k: cp.ascontiguousarray(v.val, dtype=cp.float32) for k, v in nscv_in_vars.items()}
        nscv_raw["xland"] = xland_bin
        nscv_raw["hbot"] = cp.ascontiguousarray(phys_vars["sas_hbot"].val, dtype=cp.float32)
        nscv_raw["htop"] = cp.ascontiguousarray(phys_vars["sas_htop"].val, dtype=cp.float32)
        nscv_sc = {
            "dt": float(dt_s),
            "mp_physics": int(getattr(cfg, "mp_physics", 8)),
            "pgcon": float(runtime.options.sas_pgcon),
            "convective_cloud": samf,
        }
        nscv_fwd = conv_ad.nscv_fwd(nscv_raw, nscv_sc)
        if samf:
            f1 = np.float32(1.0)
            water = phys_vars["cnv_cloud_water"].val + cp.asarray(nscv_fwd["cnvw"], dtype=cp.float32)
            cover = f1 - (f1 - phys_vars["cnv_cloud_cover"].val) * (f1 - cp.asarray(nscv_fwd["cnvc"], dtype=cp.float32))
            phys_vars["cnv_cloud_water"] = Var(cp.ascontiguousarray(water, dtype=cp.float32))
            phys_vars["cnv_cloud_cover"] = Var(cp.ascontiguousarray(cover, dtype=cp.float32))
        if "hbot" in nscv_fwd:
            phys_vars["sas_hbot"] = Var(nscv_fwd["hbot"].copy())
        if "htop" in nscv_fwd:
            phys_vars["sas_htop"] = Var(nscv_fwd["htop"].copy())
        nscv_out_keys = ("rthshten", "rqvshten", "rqcshten", "rqishten", "rushten", "rvshten")
        nscv_out_vars = {k: tape.var(nscv_fwd[k].copy(), requires_grad=True, name=f"nscv_{k}") for k in nscv_out_keys}
        nscv_in_host = _to_host_dict(nscv_raw)

        def _bwd_nscv():
            ob = {k: nscv_out_vars[k].zero_grad() for k in nscv_out_keys}
            if all(float(cp.max(cp.abs(x))) == 0.0 for x in ob.values()):
                return
            in_g = _to_gpu_dict(nscv_in_host)
            g_in = conv_ad.nscv_adj(in_g, ob, nscv_sc)
            for k, v in nscv_in_vars.items():
                if k in g_in:
                    v.acc_grad(g_in[k])
            del in_g, g_in
            conv_ad.clear_tape_buffers()

        tape.record("shcu_nscv_column", _bwd_nscv, out_vars=tuple(nscv_out_vars.values()))

        col_before_sh = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
        batch_vars["theta"] = batch_vars["theta"] + step * nscv_out_vars["rthshten"]
        batch_vars["qv"] = batch_vars["qv"] + step * nscv_out_vars["rqvshten"]
        batch_vars["qc"] = batch_vars["qc"] + step * nscv_out_vars["rqcshten"]
        batch_vars["qi"] = batch_vars["qi"] + step * nscv_out_vars["rqishten"]
        batch_vars["temperature"] = batch_vars["theta"] * batch_vars["exner"]
        col_after_sh = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
        removed_sh = col_before_sh - col_after_sh
        sfc_vars["water_kg_m2"] = sfc_vars["water_kg_m2"] + removed_sh.astype(sfc_vars["water_kg_m2"].val.dtype)
        batch_vars["u"] = batch_vars["u"] + step * nscv_out_vars["rushten"]
        batch_vars["v"] = batch_vars["v"] + step * nscv_out_vars["rvshten"]
        applied_sh = v_maximum(removed_sh.astype(cp.float32), np.float32(0.0))
        phys_vars[CONVECTIVE_RAIN_ACCUMULATOR] = phys_vars[CONVECTIVE_RAIN_ACCUMULATOR] + applied_sh
        phys_vars["land_rainbl"] = phys_vars["land_rainbl"] + applied_sh
        if "noahmp_rain_shallow" in phys_vars:
            phys_vars["noahmp_rain_shallow"] = phys_vars["noahmp_rain_shallow"] + applied_sh


def _release_tempo_workspace(rt) -> None:
    """Drop a TempoRuntime's cached column workspace (``_work`` / ``_cols``, rebuilt by its next call)."""
    if getattr(rt, "_work", None) is not None:
        rt._work = None
        rt._cols = None
        cp.get_default_memory_pool().free_all_blocks()


def _tempo_microphysics_step_ad(
    tape: RecordingTape,
    runtime,
    batch_vars: dict[str, Var],
    dry_in: Var,
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    dz: Var,
    dt_s: float,
) -> None:
    """P6: TEMPO v3.2.5 microphysics + differentiable ``tempo_water_closure = 'trim'``."""
    nz, ny, nx = batch_vars["theta"].shape
    shape = (nz, ny, nx)
    trim = getattr(runtime.options, "tempo_water_closure", "none") == "trim"
    col_before = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
    if trim:
        water_in = col_before
        qs_in = batch_vars["qs"]
        qg_in = batch_vars["qg"]

    rt_t = tmp_ad.get_default_runtime()
    cfg_t = tmp_ad.suite_tempo_config()
    ctx = tmp_ad.build_tempo_ctx(dt=float(dt_s), cfg=cfg_t, rt=rt_t)
    state_keys = ("theta", "p_full", "dz", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "nc", "ng")
    tempo_name_map = {
        "theta": "t", "p_full": "p", "dz": "dz",
        "qv": "qv", "qc": "qc", "qr": "qr", "qi": "qi", "qs": "qs", "qg": "qg",
        "ni": "ni", "nr": "nr", "nc": "nc", "ng": "ng",
    }
    in_vars = {k: (dz if k == "dz" else batch_vars[k]) for k in state_keys}
    in_vars["exner"] = batch_vars["exner"]

    zeros = cp.zeros(shape, dtype=cp.float32)
    fields_raw = {
        tempo_name_map[k]: cp.ascontiguousarray(in_vars[k].val, dtype=cp.float32).copy()
        for k in state_keys
    }
    fields_raw["w"] = zeros
    fields_raw["nwfa"] = zeros
    fields_raw["nifa"] = zeros
    fields_raw["qb"] = zeros
    exner_raw = cp.ascontiguousarray(batch_vars["exner"].val, dtype=cp.float32)

    # Host-offload pre-TEMPO state snapshot for backward
    in_host = {k: cp.asnumpy(fields_raw[tempo_name_map[k]]) for k in state_keys}
    exner_host = cp.asnumpy(exner_raw)

    # Exact unmodified forward via TempoRuntime.step (0 B diff!)
    diag = rt_t.step(fields_raw, float(dt_s), cfg_t, exner=exner_raw)
    # The runtime keeps its column workspace (up to its 4 GiB max_work_bytes) for the next call; the derivative's
    # runtime is called once a half, and the reverse that follows would hold it to the end (T127, one band: the
    # TEMPO stage held 5.0 GiB of the half's card pool). Let it go; the next call allocates it again, same words.
    _release_tempo_workspace(rt_t)

    out_state_keys = ("theta", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "nc", "ng")
    out_vars = {
        k: tape.var(fields_raw[tempo_name_map[k]].copy(), requires_grad=True, name=f"tempo_{k}")
        for k in out_state_keys
    }
    sfc_d = diag["surface"]
    col_d = diag["column"]
    v_rain = tape.var(cp.asarray(sfc_d["rain_precip"], dtype=cp.float32).copy(), requires_grad=True, name="tempo_rain")
    v_ice = tape.var(cp.asarray(sfc_d["ice_liquid_equiv_precip"], dtype=cp.float32).copy(), requires_grad=True, name="tempo_ice")
    v_snow = tape.var(cp.asarray(sfc_d["snow_liquid_equiv_precip"], dtype=cp.float32).copy(), requires_grad=True, name="tempo_snow")
    v_graup = tape.var(cp.asarray(sfc_d["graupel_liquid_equiv_precip"], dtype=cp.float32).copy(), requires_grad=True, name="tempo_graup")
    v_re_c = tape.var(cp.asarray(col_d["re_cloud"], dtype=cp.float32).copy(), requires_grad=True, name="tempo_re_cloud")
    v_re_i = tape.var(cp.asarray(col_d["re_ice"], dtype=cp.float32).copy(), requires_grad=True, name="tempo_re_ice")
    v_re_s = tape.var(cp.asarray(col_d["re_snow"], dtype=cp.float32).copy(), requires_grad=True, name="tempo_re_snow")

    def _bwd_tempo():
        state_b = {tempo_name_map[k]: out_vars[k].zero_grad() for k in out_state_keys}
        sfc_b = {
            "rain_precip": v_rain.zero_grad(),
            "ice_liquid_equiv_precip": v_ice.zero_grad(),
            "snow_liquid_equiv_precip": v_snow.zero_grad(),
            "graupel_liquid_equiv_precip": v_graup.zero_grad(),
        }
        col_b = {
            "re_cloud": v_re_c.zero_grad(),
            "re_ice": v_re_i.zero_grad(),
            "re_snow": v_re_s.zero_grad(),
        }
        if (
            all(float(cp.max(cp.abs(x))) == 0.0 for x in state_b.values())
            and all(float(cp.max(cp.abs(x))) == 0.0 for x in sfc_b.values())
            and all(float(cp.max(cp.abs(x))) == 0.0 for x in col_b.values())
        ):
            return
        z_g = cp.zeros(shape, dtype=cp.float32)
        in_g = {tempo_name_map[k]: cp.asarray(in_host[k]) for k in state_keys}
        in_g["w"] = z_g; in_g["nwfa"] = z_g; in_g["nifa"] = z_g; in_g["qb"] = z_g
        ex_g = cp.asarray(exner_host)
        grads_t = tmp_ad.tempo_step_adj(in_g, ex_g, state_b, sfc_b, col_b, float(dt_s), rt=rt_t, ctx=ctx)
        for k in state_keys:
            tk = tempo_name_map[k]
            if tk in grads_t:
                in_vars[k].acc_grad(grads_t[tk])
        if "exner" in grads_t:
            batch_vars["exner"].acc_grad(grads_t["exner"])
        del in_g, ex_g, grads_t
        tmp_ad.clear_ad_buffers()

    tape.record(
        "tempo_v325_step",
        _bwd_tempo,
        out_vars=(*out_vars.values(), v_rain, v_ice, v_snow, v_graup, v_re_c, v_re_i, v_re_s),
    )

    for k in out_state_keys:
        batch_vars[k] = out_vars[k]
    for sp in ("qv", "qc", "qr", "qi", "qs", "qg"):
        batch_vars[sp] = v_maximum(batch_vars[sp], np.float32(0.0))

    total = v_rain + v_ice + v_snow + v_graup

    # Differentiable _trim_created_water (matches native_runtime._trim_created_water bit-for-bit!)
    if trim:
        precip = total.astype(cp.float64)
        created = _column_water_var(batch_vars, dry_in, batch_vars["dp"]) + precip - water_in
        excess = created - np.float64(TEMPO_CREATED_WATER_TOLERANCE_RELATIVE) * precip
        gains_qs = v_maximum(batch_vars["qs"] - qs_in, np.float32(0.0))
        gains_qg = v_maximum(batch_vars["qg"] - qg_in, np.float32(0.0))
        dp_inv_g = dry_in.astype(cp.float64) * batch_vars["dp"].astype(cp.float64) / np.float64(GRAVITY_M_S2)
        gain = v_sum(gains_qs.astype(cp.float64) * dp_inv_g, axis=0) + v_sum(gains_qg.astype(cp.float64) * dp_inv_g, axis=0)
        fix = (excess.val > np.float64(TEMPO_CREATED_WATER_TOLERANCE_ABSOLUTE_KG_M2)) & (gain.val > 0.0)
        removed_t = v_where(fix, v_minimum(excess, gain), np.float64(0.0))
        safe_gain = v_where(fix, gain, np.float64(1.0))
        keep = v_where(fix, np.float64(1.0) - removed_t / safe_gain, np.float64(1.0)).astype(cp.float32)[None]
        for nm, f_in, g_f in (("qs", qs_in, gains_qs), ("qg", qg_in, gains_qg)):
            field = batch_vars[nm]
            trimmed = f_in + keep * g_f + v_minimum(field - f_in, np.float32(0.0))
            batch_vars[nm] = v_where(fix[None] & (g_f.val > np.float32(0.0)), trimmed, field)

    phys_vars["rainncv"] = total
    phys_vars["snowncv"] = v_snow + v_ice
    phys_vars["graupelncv"] = v_graup
    phys_vars["rainnc"] = phys_vars["rainnc"] + total
    phys_vars["snownc"] = phys_vars["snownc"] + (v_snow + v_ice)
    phys_vars["graupelnc"] = phys_vars["graupelnc"] + v_graup
    phys_vars["sr"] = (v_snow + v_ice + v_graup) / (total + np.float32(1.0e-12))
    phys_vars["effc"] = v_clip(v_re_c * np.float32(1.0e6), np.float32(1.0), np.float32(90.0))
    phys_vars["effi"] = v_clip(v_re_i * np.float32(1.0e6), np.float32(5.0), np.float32(500.0))
    phys_vars["effs"] = v_clip(v_re_s * np.float32(1.0e6), np.float32(10.0), np.float32(2000.0))

    # _book_microphysics
    col_after = _column_water_var(batch_vars, dry_in, batch_vars["dp"])
    sfc_vars["water_kg_m2"] = sfc_vars["water_kg_m2"] + (col_before - col_after).astype(sfc_vars["water_kg_m2"].val.dtype)
    m_tot = v_maximum(phys_vars["rainncv"], np.float32(0.0))
    m_snow = v_minimum(v_maximum(phys_vars["snowncv"], np.float32(0.0)), m_tot)
    m_graup = v_minimum(v_maximum(phys_vars["graupelncv"], np.float32(0.0)), m_tot - m_snow)
    phys_vars["land_rainbl"] = phys_vars["land_rainbl"] + m_tot
    phys_vars["land_snowbl"] = phys_vars["land_snowbl"] + m_snow
    phys_vars["land_graupelbl"] = phys_vars["land_graupelbl"] + m_graup
    batch_vars["temperature"] = batch_vars["theta"] * batch_vars["exner"]


#: grid points (nlev * nlat * nlon) from which the physics half moves the values its later stages do not read to
#: host memory between stages (full_step_ad.MID_STEP_OFFLOAD_POINTS: T127 L40 is 3.93 M, T42 L40 0.33 M stays)
STAGE_OFFLOAD_POINTS = 2_000_000


def _stage_offload(model) -> bool:
    g = model.transform.grid
    return int(model.nlev) * int(g.nlat) * int(g.nlon) >= STAGE_OFFLOAD_POINTS


def _offload_between_stages(tape: RecordingTape, on: bool, *live) -> None:
    """After a stage: every variable on the tape that the later stages do not hold (``live``: dicts of variables or
    variables) keeps its value in host memory until its reverse reads it back, byte for byte. Measured on the T127
    start (one latitude band, one recorded half): the half's card pool in the reverse 21.3 GiB resident, 16.5 GiB
    with this."""
    if not on:
        return
    keep = []
    for x in live:
        if isinstance(x, Var):
            keep.append(x)
        elif isinstance(x, dict):
            keep.extend(v for v in x.values() if isinstance(v, Var))
    if tape.forward_only:
        # a forward-only tape (the checkpointed window's advance) records no reverse, so nothing reads the values
        # the later stages do not hold: the tape lets go of them
        ids = {id(v) for v in keep}
        tape._vars[:] = [v for v in tape._vars if id(v) in ids]
    else:
        tape.offload_inactive_vals(keep_vars=keep)
    cp.get_default_memory_pool().free_all_blocks()


def tempo_edmf_physics_half_step_ad(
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
    ad_precision: str = "float32",
) -> tuple[dict[str, Var], dict[str, Var], dict[str, Var], dict]:
    """Complete differentiable physics half-step for ``suite = 'tempo_edmf'``."""
    t = model.transform
    dtype = t.backend.float_dtype
    runtime = _ensure_runtime(model)
    runtime._model_ref = model
    nlev = int(model.nlev)
    offload = _stage_offload(model)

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

    batch_snap, pers_snap = _build_native_batch_snapshot(
        model, batch_vars, dry_in, sfc, phys, bundle_template, meta_cur, dt_s, time_s
    )
    for k, arr in pers_snap.arrays.items():
        if k not in phys:
            phys[k] = tape.var(arr.copy(), requires_grad=True, name=f"init_{k}")
    meta_cur = copy.deepcopy(pers_snap.metadata)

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
    meta_cur["radiation_accumulated_s"] = float(meta_cur.get("radiation_accumulated_s", 0.0)) + float(dt_s)
    _offload_between_stages(tape, offload, batch_vars, sfc, phys, dz, dry_in, before_water, reservoir_before)

    # ---- P2: Surface Layer (sfclay + frozen/lead-tile) ----
    frozen, seaice, lake = _sfclay_step_tempo_edmf_ad(
        tape, runtime, batch_vars, sfc, phys, dz, batch_snap, pers_snap,
        bundle_template, xland, vegfra, meta_cur, ad_precision=ad_precision,
    )

    # ---- P3: Noah-MP Land Surface + Frozen/Lake Surface ----
    _land_due, meta_cur = _noahmp_land_step_ad(
        tape, runtime, batch_vars, sfc, phys, dz, batch_snap, pers_snap,
        bundle_template, xland, frozen, seaice, lake, meta_cur, time_s,
    )
    _offload_between_stages(tape, offload, batch_vars, sfc, phys, dz, dry_in, before_water, reservoir_before)

    # ---- P4: SA-TKE-EDMF FP64 PBL + GSL Orographic Drag ----
    _pbl_out = _satmedmf_gsl_step_ad(
        tape, runtime, batch_vars, dry_in, sfc, phys, dz, bundle_template,
        xland, dt_s, meta_cur, ad_precision=ad_precision,
    )
    _offload_between_stages(tape, offload, batch_vars, sfc, phys, dz, dry_in, before_water, reservoir_before)

    # ---- P5: GFS SAS Deep Cumulus + NSCV Shallow Cumulus ----
    _gfs_sas_nscv_step_ad(
        tape, runtime, batch_vars, dry_in, sfc, phys, dz, xland, dt_s, rad_cfg,
    )
    _offload_between_stages(tape, offload, batch_vars, sfc, phys, dz, dry_in, before_water, reservoir_before)

    # ---- P6: TEMPO v3.2.5 Microphysics + Trim Water Closure ----
    _tempo_microphysics_step_ad(
        tape, runtime, batch_vars, dry_in, sfc, phys, dz, dt_s,
    )
    _offload_between_stages(tape, offload, batch_vars, sfc, phys, dz, dry_in, before_water, reservoir_before)

    # Hold cumulus exit state & metadata updates
    if runtime.options.cumulus_enabled:
        phys[CUMULUS_EXIT_THETA] = batch_vars["theta"]
        phys[CUMULUS_EXIT_QV] = batch_vars["qv"]
        meta_cur[CUMULUS_EXIT_TIME_KEY] = float(time_s)
    meta_cur["native_calls"] = int(meta_cur.get("native_calls", 0)) + 1
    meta_cur["microphysics_updates"] = int(meta_cur.get("microphysics_updates", 0)) + 1
    if runtime.options.cumulus_enabled:
        meta_cur["cumulus_updates"] = int(meta_cur.get("cumulus_updates", 0)) + 1

    # ---- P6b: Native Suite Validation Clip + Local Water Closure + Open-Water Exchange ----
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
        phys[OPEN_WATER_EVAPORATION_NAME] = _ev_plane + v_where(
            _ocean_mask, phys["qfx"].astype(cp.float64) * np.float64(dt_s), np.float64(0.0)
        )
    sfc["water_kg_m2"] = v_maximum(sfc["water_kg_m2"], sfc["water_kg_m2"].val.dtype.type(0.0))

    # ---- P7: Top-of-Model Wave Absorber & Outbound Exchange ----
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
