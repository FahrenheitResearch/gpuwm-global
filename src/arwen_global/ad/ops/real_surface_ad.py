# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Differentiable real-Earth surface helpers for ArWen Global.

Provides exact differentiable counterparts of the real-Earth surface paths in
``arwen_global.physics.native_runtime`` and ``arwen_global.physics.frozen_surface``:
  1. Frozen/sea-ice/lake column masking and ``sfclay`` input preparation
  2. Post-``sfclay`` ice-flux hold, partial sea-ice open-water lead tile
     compositing, and PBL surface stress plane update
  3. Implicit 4-node frozen-surface heat conduction column
  4. Explicit inland-lake surface energy budget
  5. Screen-level SFCDIAGS with frozen/sea-ice and partial-lead compositing

All primal values match unmodified ``arwen_global.physics.native_runtime`` bit-for-bit.
"""
from __future__ import annotations

from typing import Any, Callable

import cupy as cp
import numpy as np

from ..autograd import (
    Var,
    v_exp,
    v_maximum,
    v_minimum,
    v_pow,
    v_sqrt,
    v_stack,
    v_where,
)
from arwen_global.constants import (
    DRY_AIR_GAS_CONSTANT,
    LATENT_HEAT_VAPORIZATION,
    STEFAN_BOLTZMANN,
)
from arwen_global.physics import frozen_surface
from arwen_global.physics.native_runtime import LAKE_FREEZING_K
from arwen_global.physics.native_state import SURFACE_STRESS_PLANE
from arwen_global.statics import frozen_water_columns


def prepare_sfclay_inputs(
    runtime,
    batch_snap,
    pers_snap,
    sfc_vars: dict[str, Var],
    bundle_template,
    xland: cp.ndarray,
) -> tuple[Var, Var, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    """Build differentiable ``mavail``, ``tsk`` and static masks matching ``_surface_layer_step``."""
    water = xland >= np.float32(1.5)
    v_mavail = v_where(water, np.float32(1.0), sfc_vars["soil_water_fraction"][0].astype(cp.float32))
    frozen = runtime._frozen_columns(batch_snap, pers_snap)
    lake = runtime._lake_columns(batch_snap)
    lakemask = cp.ascontiguousarray(lake.astype(cp.float32))
    v_tsk = sfc_vars["temperature_k"].astype(cp.float32)
    if runtime._frozen_count:
        ice_mavail = np.float32(runtime._ice_moisture_availability(pers_snap))
        v_mavail = v_where(frozen, ice_mavail, v_mavail)
        seaice = frozen & frozen_water_columns(bundle_template.surface.sea_ice_fraction, cp)
        v_tsk = v_where(seaice, sfc_vars["soil_temperature_k"][0].astype(cp.float32), v_tsk)
    else:
        seaice = cp.zeros_like(frozen)
    return v_mavail, v_tsk, lakemask, frozen, seaice, lake


def post_sfclay_updates(
    runtime,
    batch_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    bundle_template,
    meta: dict[str, Any],
    frozen: cp.ndarray,
    lead_sfclay_fn: Callable[[], dict[str, Var]],
) -> None:
    """Apply frozen ice-flux hold, partial-pack lead tile composite, and surface stress update."""
    if runtime._frozen_count:
        phys_vars["ice_hfx"] = v_where(frozen, phys_vars["hfx"], phys_vars["ice_hfx"])
        phys_vars["ice_qfx"] = v_where(frozen, phys_vars["qfx"], phys_vars["ice_qfx"])

    if runtime._partial_count:
        partial = runtime._partial
        lead_outs = lead_sfclay_fn()
        for name in ("znt", "ust", "mol", "zol", "qsfc", "hfx", "qfx", "chs2", "cqs2"):
            phys_vars["lead_" + name] = v_where(
                partial, lead_outs[name].astype(cp.float32), phys_vars["lead_" + name]
            )
        open_water = cp.where(
            partial,
            np.float32(1.0) - cp.clip(
                cp.asarray(bundle_template.surface.sea_ice_fraction, dtype=cp.float32),
                np.float32(0.0),
                np.float32(1.0),
            ),
            np.float32(0.0),
        )
        ice = np.float32(1.0) - open_water
        phys_vars["hfx"] = v_where(
            partial, ice * phys_vars["hfx"] + open_water * phys_vars["lead_hfx"], phys_vars["hfx"]
        )
        phys_vars["qfx"] = v_where(
            partial, ice * phys_vars["qfx"] + open_water * phys_vars["lead_qfx"], phys_vars["qfx"]
        )
        phys_vars["ust"] = v_where(
            partial,
            v_sqrt(
                ice * phys_vars["ust"] * phys_vars["ust"]
                + open_water * phys_vars["lead_ust"] * phys_vars["lead_ust"]
            ),
            phys_vars["ust"],
        )
        meta["lead_tile_calls"] = int(meta.get("lead_tile_calls", 0)) + 1

    if SURFACE_STRESS_PLANE in phys_vars:
        u1 = batch_vars["u"][0].astype(cp.float32)
        v1 = batch_vars["v"][0].astype(cp.float32)
        t1 = batch_vars["temperature"][0].astype(cp.float32)
        q1 = batch_vars["qv"][0].astype(cp.float32)
        ps = batch_vars["p_half"][0].astype(cp.float32)
        ep1 = np.float32(1.0 / (DRY_AIR_GAS_CONSTANT / 461.5) - 1.0)
        rho = ps / (np.float32(DRY_AIR_GAS_CONSTANT) * t1 * (np.float32(1.0) + ep1 * q1))
        ratio = v_sqrt(u1 * u1 + v1 * v1) / v_maximum(phys_vars["wspd"], np.float32(1.0e-9))
        phys_vars[SURFACE_STRESS_PLANE] = rho * phys_vars["ust"] * phys_vars["ust"] * ratio * ratio


def _sat_q_over_ice(tsk: Var, psfc: Var) -> Var:
    t = tsk.astype(cp.float32)
    p = psfc.astype(cp.float32)
    celsius = t - np.float32(273.15)
    es = np.float32(frozen_surface._BUCK_ICE_A) * v_exp(
        np.float32(frozen_surface._BUCK_ICE_B) * celsius / (celsius + np.float32(frozen_surface._BUCK_ICE_C))
    )
    es = v_minimum(es, np.float32(0.9) * p)
    eps = np.float32(frozen_surface.EPSILON)
    return (eps * es / (p - (np.float32(1.0) - eps) * es)).astype(cp.float32)


def _sat_slope_over_ice(tsk: Var, psfc: Var) -> Var:
    t = tsk.astype(cp.float32)
    p = psfc.astype(cp.float32)
    celsius = t - np.float32(273.15)
    b = np.float32(frozen_surface._BUCK_ICE_B)
    c = np.float32(frozen_surface._BUCK_ICE_C)
    es = np.float32(frozen_surface._BUCK_ICE_A) * v_exp(b * celsius / (celsius + c))
    capped = es.val > (np.float32(0.9) * p.val)
    des = es * b * c / ((celsius + c) * (celsius + c))
    eps = np.float32(frozen_surface.EPSILON)
    denom = p - (np.float32(1.0) - eps) * es
    dq = eps * p * des / (denom * denom)
    return v_where(capped, np.float32(0.0), dq).astype(cp.float32)


def frozen_surface_step_ad(
    runtime,
    batch_vars: dict[str, Var],
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    bundle_template,
    pers_snap,
    elapsed: float,
    frozen: cp.ndarray,
    seaice: cp.ndarray,
) -> None:
    """Exact differentiable counterpart of ``NativePhysicsRuntime._frozen_surface_step``."""
    if not runtime._frozen_count:
        return
    from gpuwm.core import constants as c

    surface_static = bundle_template.surface
    layers = sfc_vars["soil_temperature_k"].astype(cp.float32)
    dz = cp.where(
        seaice[None],
        frozen_surface.sea_ice_layer_thickness(
            surface_static.sea_ice_thickness_m, phys_vars["noah_snowh"].val, cp
        ),
        frozen_surface.land_ice_layer_thickness(sfc_vars["temperature_k"].val, cp),
    )
    bottom = cp.where(
        seaice,
        np.float32(frozen_surface.SEA_ICE_BOTTOM_K),
        cp.asarray(surface_static.deep_soil_temperature_k, dtype=cp.float32),
    )
    firn = np.float32(
        (frozen_surface.LAND_ICE_BOTTOM_DEPTH_M - sum(frozen_surface.LAND_ICE_LAYER_THICKNESS_M))
        / frozen_surface.ICE_CONDUCTIVITY_W_M_K
    )
    extra = cp.where(seaice, np.float32(0.0), firn)

    ice_albedo = cp.where(
        seaice,
        np.float32(frozen_surface.SEA_ICE_ALBEDO),
        cp.where(
            phys_vars["noah_snow"].val >= np.float32(frozen_surface.SNOW_COVERED_KG_M2),
            cp.asarray(surface_static.snow_albedo, dtype=cp.float32),
            cp.asarray(surface_static.background_albedo, dtype=cp.float32),
        ),
    )
    ice_emissivity = v_where(
        seaice,
        np.float32(frozen_surface.SEA_ICE_EMISSIVITY),
        sfc_vars["emissivity"].astype(cp.float32),
    )

    psfc = batch_vars["p_half"][0].astype(cp.float32)
    t0 = layers[0]
    skin_seen = t0
    rho = psfc / (np.float32(c.RD) * skin_seen)
    exner = v_pow(np.float32(c.P0) / psfc, np.float32(c.RCP))
    chs = phys_vars["chs"].astype(cp.float32)
    ice_mavail = np.float32(runtime._ice_moisture_availability(pers_snap))
    exchange_heat = rho * np.float32(c.CP) * chs * exner
    exchange_moisture = rho * ice_mavail * chs

    conductivity, volumetric = frozen_surface.column_properties(dz, phys_vars["noah_snowh"].val, cp)
    inv_dt = np.float32(1.0 / float(elapsed))
    capacity = (volumetric * dz) * inv_dt
    half = np.float32(0.5) * dz / conductivity
    g = [
        np.float32(1.0) / (half[0] + half[1]),
        np.float32(1.0) / (half[1] + half[2]),
        np.float32(1.0) / (half[2] + half[3]),
    ]
    g_bottom = np.float32(1.0) / (half[3] + extra)

    sigma = np.float32(frozen_surface.STEFAN_BOLTZMANN_W_M2_K4)
    ls = np.float32(frozen_surface.LATENT_HEAT_SUBLIMATION_J_KG)
    t0_3 = t0 * t0 * t0
    slope = np.float32(4.0) * ice_emissivity * sigma * t0_3

    hfx_in = phys_vars["ice_hfx"].astype(cp.float32)
    qfx_in = phys_vars["ice_qfx"].astype(cp.float32)
    hfx = hfx_in + exchange_heat * (t0 - skin_seen)
    qfx = qfx_in + exchange_moisture * (_sat_q_over_ice(t0, psfc) - _sat_q_over_ice(skin_seen, psfc))
    coupling = exchange_heat + ls * exchange_moisture * _sat_slope_over_ice(t0, psfc)

    net = (
        phys_vars["swdown"].astype(cp.float32) * (np.float32(1.0) - ice_albedo)
        + ice_emissivity * phys_vars["glw"].astype(cp.float32)
        - ice_emissivity * sigma * t0_3 * t0
        - hfx
        - ls * qfx
    )

    a_tri = [None, -g[0], -g[1], -g[2]]
    b_tri = [
        capacity[0] + slope + coupling + g[0],
        capacity[1] + g[0] + g[1],
        capacity[2] + g[1] + g[2],
        capacity[3] + g[2] + g_bottom,
    ]
    c_tri = [-g[0], -g[1], -g[2], None]
    d_tri = [
        capacity[0] * t0 + net + (slope + coupling) * t0,
        capacity[1] * layers[1],
        capacity[2] * layers[2],
        capacity[3] * layers[3] + g_bottom * bottom,
    ]

    cp_arr: list[Any] = [None] * frozen_surface.COLUMN_NODES
    dp_arr: list[Any] = [None] * frozen_surface.COLUMN_NODES
    cp_arr[0] = c_tri[0] / b_tri[0]
    dp_arr[0] = d_tri[0] / b_tri[0]
    for k in range(1, frozen_surface.COLUMN_NODES):
        denom = b_tri[k] - a_tri[k] * cp_arr[k - 1]
        cp_arr[k] = (c_tri[k] / denom) if c_tri[k] is not None else None
        dp_arr[k] = (d_tri[k] - a_tri[k] * dp_arr[k - 1]) / denom
    out_nodes: list[Any] = [None] * frozen_surface.COLUMN_NODES
    out_nodes[-1] = dp_arr[-1]
    for k in range(frozen_surface.COLUMN_NODES - 2, -1, -1):
        out_nodes[k] = dp_arr[k] - cp_arr[k] * out_nodes[k + 1]
    column = v_minimum(v_stack(out_nodes, axis=0), np.float32(frozen_surface.MELT_POINT_K)).astype(cp.float32)

    sfc_vars["soil_temperature_k"] = v_where(frozen[None], column, sfc_vars["soil_temperature_k"])
    phys_vars["noah_tslb"] = v_where(frozen[None], column, phys_vars["noah_tslb"])

    f_ice = cp.clip(cp.asarray(surface_static.sea_ice_fraction, dtype=cp.float32), np.float32(0.0), np.float32(1.0))
    blended_skin = (
        f_ice * column[0] + (np.float32(1.0) - f_ice) * np.float32(frozen_surface.SEA_ICE_BOTTOM_K)
    ).astype(cp.float32)
    skin = v_where(seaice, blended_skin, column[0])
    sfc_vars["temperature_k"] = v_where(frozen, skin, sfc_vars["temperature_k"])

    comp_alb = (
        f_ice * ice_albedo + (np.float32(1.0) - f_ice) * np.float32(frozen_surface.OPEN_WATER_ALBEDO)
    ).astype(cp.float32)
    alb_new = cp.where(seaice, comp_alb, ice_albedo)
    comp_emis = (
        f_ice * ice_emissivity + (np.float32(1.0) - f_ice) * np.float32(frozen_surface.OPEN_WATER_EMISSIVITY)
    ).astype(cp.float32)
    emis_new = v_where(seaice, comp_emis, ice_emissivity)
    sfc_vars["albedo"] = v_where(frozen, alb_new, sfc_vars["albedo"])
    sfc_vars["emissivity"] = v_where(frozen, emis_new, sfc_vars["emissivity"])

    qsat = _sat_q_over_ice(column[0], psfc)
    phys_vars["qsfc"] = v_where(frozen, qsat, phys_vars["qsfc"])
    phys_vars["noah_qsfc"] = v_where(frozen, qsat, phys_vars["noah_qsfc"])


def lake_surface_step_ad(
    runtime,
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    bundle_template,
    elapsed: float,
    lake: cp.ndarray,
) -> None:
    """Exact differentiable counterpart of ``NativePhysicsRuntime._lake_surface_step``."""
    if not runtime._lake_count:
        return
    skin = sfc_vars["temperature_k"].astype(cp.float32)
    emissivity = sfc_vars["emissivity"].astype(cp.float32)
    albedo = sfc_vars["albedo"].astype(cp.float32)
    net = (
        phys_vars["swdown"].astype(cp.float32) * (np.float32(1.0) - albedo)
        + emissivity * phys_vars["glw"].astype(cp.float32)
        - emissivity * np.float32(STEFAN_BOLTZMANN) * v_pow(skin, np.float32(4.0))
        - phys_vars["hfx"].astype(cp.float32)
        - np.float32(LATENT_HEAT_VAPORIZATION) * phys_vars["qfx"].astype(cp.float32)
    )
    capacity = cp.asarray(bundle_template.surface.heat_capacity_j_m2_k, dtype=cp.float32)
    stepped = skin + np.float32(elapsed) * net / capacity
    stepped = v_maximum(stepped, v_minimum(skin, np.float32(LAKE_FREEZING_K)))
    sfc_vars["temperature_k"] = v_where(lake, stepped, sfc_vars["temperature_k"])


def screen_level_step_ad(
    runtime,
    batch_vars: dict[str, Var],
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    bundle_template,
    xland: cp.ndarray,
    meta: dict[str, Any],
    frozen: cp.ndarray,
    seaice: cp.ndarray,
) -> None:
    """Exact differentiable counterpart of ``NativePhysicsRuntime._screen_level_step``."""
    if meta.get("last_land_time_s") is None:
        return
    if runtime.options.land_surface == "noahmp":
        return
    if not all(k in phys_vars for k in ("t2", "th2", "q2", "cqs2", "qsfc", "hfx", "qfx")):
        return
    from gpuwm.core import constants as c

    one = np.float32(1.0)
    land = xland < np.float32(1.5)
    tsk = sfc_vars["temperature_k"]
    psfc = batch_vars["p_half"][0]
    hfx = phys_vars["hfx"]
    qfx = phys_vars["qfx"]
    if runtime._frozen_count:
        tsk = v_where(seaice, sfc_vars["soil_temperature_k"][0].astype(cp.float32), tsk)
        hfx = v_where(frozen, phys_vars["ice_hfx"], hfx)
        qfx = v_where(frozen, phys_vars["ice_qfx"], qfx)
    rho = psfc / (np.float32(c.RD) * tsk)
    cqs2 = phys_vars["cqs2"]
    active = cqs2.val >= np.float32(1.0e-5)
    safe = v_where(active, cqs2, one)
    t2 = v_where(active, tsk - hfx / (rho * np.float32(c.CP) * safe), tsk)
    q_mix = v_where(active, phys_vars["qsfc"] - qfx / (rho * safe), phys_vars["qsfc"])
    if runtime._partial_count:
        partial = runtime._partial
        fraction = cp.clip(
            cp.asarray(bundle_template.surface.sea_ice_fraction, dtype=cp.float32),
            np.float32(0.0),
            np.float32(1.0),
        )
        water_k = np.float32(frozen_surface.SEA_ICE_BOTTOM_K)
        rho_lead = psfc / (np.float32(c.RD) * water_k)
        lead_cqs2 = phys_vars["lead_cqs2"]
        lead_active = lead_cqs2.val >= np.float32(1.0e-5)
        lead_safe = v_where(lead_active, lead_cqs2, one)
        t2_lead = v_where(
            lead_active,
            water_k - phys_vars["lead_hfx"] / (rho_lead * np.float32(c.CP) * lead_safe),
            water_k,
        )
        q_lead = v_where(
            lead_active,
            phys_vars["lead_qsfc"] - phys_vars["lead_qfx"] / (rho_lead * lead_safe),
            phys_vars["lead_qsfc"],
        )
        t2 = v_where(partial, fraction * t2 + (one - fraction) * t2_lead, t2)
        q_mix = v_where(partial, fraction * q_mix + (one - fraction) * q_lead, q_mix)
    representable = q_mix.val > np.float32(0.0)
    qv_lowest = batch_vars["qv"][0]
    q2 = v_where(representable, q_mix / (one + q_mix), qv_lowest / (one + qv_lowest))
    th2 = t2 * v_pow(np.float32(c.P0) / psfc, np.float32(c.RCP))
    phys_vars["t2"] = v_where(land, t2.astype(cp.float32), phys_vars["t2"])
    phys_vars["th2"] = v_where(land, th2.astype(cp.float32), phys_vars["th2"])
    phys_vars["q2"] = v_where(land, q2.astype(cp.float32), phys_vars["q2"])
