# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""The real-Earth surface paths of the physics half step, recorded for the adjoint.

Each function here repeats one piece of ``arwen_global.physics.native_runtime`` in the operations of
``arwen_global.ad.autograd``, in the engine's order of floating-point operations, so the recorded
forward is the engine's (G1) and its derivative is taken on the tape:

- the surface layer's inputs on sea-ice and land-ice columns (the ice class's moisture
  availability, the ice's own skin on sea ice) and the inland-lake mask (``_surface_layer_step``);
- the ice tile's fluxes, the open-water lead tile of a partial pack and the area composite of the
  two (``_surface_layer_step``, ``_lead_tile_step``), and the surface stress plane;
- the implicit four-node heat-conduction column of sea ice and land ice
  (``_frozen_surface_step``, ``frozen_surface.column_step``): the skin and layer temperatures and
  the surface-layer fluxes are differentiated, the fluxes' implicit coupling included;
- the inland-lake skin's energy budget (``_lake_surface_step``);
- the 2 m diagnostics with the ice tile and the leads (``_screen_level_step``).

Held over the window, as parameters (documented in ``docs/adjoint.md``): the analysed sea-ice
fraction and thickness, which columns are frozen, partial or lake, the snow depth that sets the
column's media and node thicknesses, and the ice's albedo.  The derivative is the derivative of the
step with those held, which is the step the engine takes: none of them changes inside it.
"""
from __future__ import annotations

from typing import Callable

import cupy as cp
import numpy as np

from ..autograd import Var, v_exp, v_maximum, v_minimum, v_pow, v_sqrt, v_stack, v_where
from arwen_global.constants import DRY_AIR_GAS_CONSTANT, LATENT_HEAT_VAPORIZATION, STEFAN_BOLTZMANN
from arwen_global.physics import frozen_surface as fs
from arwen_global.physics.native_runtime import LAKE_FREEZING_K
from arwen_global.physics.native_state import SURFACE_STRESS_PLANE
from arwen_global.statics import frozen_water_columns

F32 = np.float32


def surface_masks(runtime, batch_snap, pers_snap, bundle_template):
    """``(frozen, seaice, lake)`` boolean planes, the runtime's own (fixed for the run)."""
    frozen = runtime._frozen_columns(batch_snap, pers_snap)
    lake = runtime._lake_columns(batch_snap)
    if runtime._frozen_count:
        seaice = frozen & frozen_water_columns(bundle_template.surface.sea_ice_fraction, cp)
    else:
        seaice = cp.zeros_like(frozen)
    return frozen, seaice, lake


def sfclay_inputs(runtime, pers_snap, sfc_vars: dict, xland, frozen, seaice):
    """The surface layer's moisture availability and skin, as ``_surface_layer_step`` builds them."""
    water = xland >= F32(1.5)
    v_mavail = v_where(water, F32(1.0), sfc_vars["soil_water_fraction"][0].astype(cp.float32))
    v_tsk = sfc_vars["temperature_k"]
    if runtime._frozen_count:
        v_mavail = v_where(frozen, F32(runtime._ice_moisture_availability(pers_snap)), v_mavail)
        v_tsk = v_where(seaice, sfc_vars["soil_temperature_k"][0].astype(cp.float32),
                        v_tsk.astype(cp.float32))
    return v_mavail, v_tsk


def after_sfclay(runtime, batch_vars: dict, phys_vars: dict, bundle_template, meta: dict, frozen,
                 lead_tile: Callable[[], dict]) -> None:
    """The ice tile's fluxes, the lead tile's composite and the surface stress plane."""
    if runtime._frozen_count:
        phys_vars["ice_hfx"] = v_where(frozen, phys_vars["hfx"], phys_vars["ice_hfx"])
        phys_vars["ice_qfx"] = v_where(frozen, phys_vars["qfx"], phys_vars["ice_qfx"])
    if runtime._partial_count:
        partial = runtime._partial
        lead = lead_tile()
        for name in ("znt", "ust", "mol", "zol", "qsfc", "hfx", "qfx", "chs2", "cqs2"):
            phys_vars["lead_" + name] = v_where(partial, lead[name].astype(cp.float32),
                                                phys_vars["lead_" + name])
        open_water = cp.where(
            partial,
            F32(1.0) - cp.clip(cp.asarray(bundle_template.surface.sea_ice_fraction, dtype=cp.float32),
                               F32(0.0), F32(1.0)),
            F32(0.0))
        ice = F32(1.0) - open_water
        phys_vars["hfx"] = v_where(partial, ice * phys_vars["hfx"] + open_water * phys_vars["lead_hfx"],
                                   phys_vars["hfx"])
        phys_vars["qfx"] = v_where(partial, ice * phys_vars["qfx"] + open_water * phys_vars["lead_qfx"],
                                   phys_vars["qfx"])
        phys_vars["ust"] = v_where(
            partial,
            v_sqrt(ice * phys_vars["ust"] * phys_vars["ust"]
                   + open_water * phys_vars["lead_ust"] * phys_vars["lead_ust"]),
            phys_vars["ust"])
        meta["lead_tile_calls"] = int(meta.get("lead_tile_calls", 0)) + 1
    if SURFACE_STRESS_PLANE in phys_vars:
        u1 = batch_vars["u"][0].astype(cp.float32)
        v1 = batch_vars["v"][0].astype(cp.float32)
        t1 = batch_vars["temperature"][0].astype(cp.float32)
        q1 = batch_vars["qv"][0].astype(cp.float32)
        ps = batch_vars["p_half"][0].astype(cp.float32)
        ep1 = F32(1.0 / (DRY_AIR_GAS_CONSTANT / 461.5) - 1.0)
        rho = ps / (F32(DRY_AIR_GAS_CONSTANT) * t1 * (F32(1.0) + ep1 * q1))
        ratio = v_sqrt(u1 * u1 + v1 * v1) / v_maximum(phys_vars["wspd"], F32(1.0e-9))
        phys_vars[SURFACE_STRESS_PLANE] = rho * phys_vars["ust"] * phys_vars["ust"] * ratio * ratio


def _qsat_ice(t, p):
    """``frozen_surface.saturation_specific_humidity_over_ice`` on the tape."""
    celsius = t - F32(273.15)
    es = F32(fs._BUCK_ICE_A) * v_exp(F32(fs._BUCK_ICE_B) * celsius / (celsius + F32(fs._BUCK_ICE_C)))
    es = v_minimum(es, F32(0.9) * p)
    eps = F32(fs.EPSILON)
    return (eps * es / (p - (F32(1.0) - eps) * es)).astype(cp.float32)


def _qsat_slope_ice(t, p):
    """``frozen_surface.saturation_slope_over_ice`` on the tape (its own derivative included)."""
    celsius = t - F32(273.15)
    b, c = F32(fs._BUCK_ICE_B), F32(fs._BUCK_ICE_C)
    es = F32(fs._BUCK_ICE_A) * v_exp(b * celsius / (celsius + c))
    capped = es.val > F32(0.9) * (p.val if isinstance(p, Var) else p)
    des = es * b * c / ((celsius + c) * (celsius + c))
    eps = F32(fs.EPSILON)
    denominator = p - (F32(1.0) - eps) * es
    dq = eps * p * des / (denominator * denominator)
    return v_where(capped, F32(0.0), dq).astype(cp.float32)


def frozen_surface_step(runtime, batch_vars: dict, sfc_vars: dict, phys_vars: dict, bundle_template,
                        pers_snap, elapsed: float, frozen, seaice) -> None:
    """``NativePhysicsRuntime._frozen_surface_step`` (``frozen_surface.column_step``) on the tape."""
    if not runtime._frozen_count:
        return
    from gpuwm.core import constants as c

    surface = bundle_template.surface
    snowh = phys_vars["noah_snowh"].val
    layers = sfc_vars["soil_temperature_k"].astype(cp.float32)
    # held over the window: the media and node thicknesses (sea-ice thickness, snow depth)
    dz = cp.where(seaice[None], fs.sea_ice_layer_thickness(surface.sea_ice_thickness_m, snowh, cp),
                  fs.land_ice_layer_thickness(sfc_vars["temperature_k"].val, cp))
    bottom = cp.where(seaice, F32(fs.SEA_ICE_BOTTOM_K),
                      cp.asarray(surface.deep_soil_temperature_k, dtype=cp.float32))
    firn = F32((fs.LAND_ICE_BOTTOM_DEPTH_M - sum(fs.LAND_ICE_LAYER_THICKNESS_M)) / fs.ICE_CONDUCTIVITY_W_M_K)
    extra = cp.where(seaice, F32(0.0), firn)
    # held: the ice's albedo (a class value, switched by the snow cover)
    ice_albedo = cp.where(
        seaice, F32(fs.SEA_ICE_ALBEDO),
        cp.where(phys_vars["noah_snow"].val >= F32(fs.SNOW_COVERED_KG_M2),
                 cp.asarray(surface.snow_albedo, dtype=cp.float32),
                 cp.asarray(surface.background_albedo, dtype=cp.float32)))
    ice_emissivity = v_where(seaice, F32(fs.SEA_ICE_EMISSIVITY), sfc_vars["emissivity"].astype(cp.float32))

    psfc = batch_vars["p_half"][0].astype(cp.float32)
    t0 = layers[0]
    skin_seen = t0
    rho = psfc / (F32(c.RD) * skin_seen)
    exner = v_pow(F32(c.P0) / psfc, F32(c.RCP))
    chs = phys_vars["chs"].astype(cp.float32)
    exchange_heat = rho * F32(c.CP) * chs * exner
    exchange_moisture = rho * F32(runtime._ice_moisture_availability(pers_snap)) * chs

    conductivity, volumetric = fs.column_properties(dz, snowh, cp)
    capacity = (volumetric * dz) * F32(1.0 / float(elapsed))
    half = F32(0.5) * dz / conductivity
    g = [F32(1.0) / (half[0] + half[1]), F32(1.0) / (half[1] + half[2]), F32(1.0) / (half[2] + half[3])]
    g_bottom = F32(1.0) / (half[3] + extra)

    eps = ice_emissivity
    sigma = F32(fs.STEFAN_BOLTZMANN_W_M2_K4)
    ls = F32(fs.LATENT_HEAT_SUBLIMATION_J_KG)
    t0_3 = t0 * t0 * t0
    slope = F32(4.0) * eps * sigma * t0_3
    hfx = phys_vars["ice_hfx"].astype(cp.float32) + exchange_heat * (t0 - skin_seen)
    coupling = exchange_heat
    qfx = phys_vars["ice_qfx"].astype(cp.float32) + exchange_moisture * (
        _qsat_ice(t0, psfc) - _qsat_ice(skin_seen, psfc))
    coupling = coupling + ls * exchange_moisture * _qsat_slope_ice(t0, psfc)
    net = (phys_vars["swdown"].astype(cp.float32) * (F32(1.0) - ice_albedo)
           + eps * phys_vars["glw"].astype(cp.float32)
           - eps * sigma * t0_3 * t0
           - hfx
           - ls * qfx)
    a = [None, -g[0], -g[1], -g[2]]
    b = [capacity[0] + slope + coupling + g[0], capacity[1] + g[0] + g[1],
         capacity[2] + g[1] + g[2], capacity[3] + g[2] + g_bottom]
    cc = [-g[0], -g[1], -g[2], None]
    d = [capacity[0] * t0 + net + (slope + coupling) * t0, capacity[1] * layers[1],
         capacity[2] * layers[2], capacity[3] * layers[3] + g_bottom * bottom]
    n = fs.COLUMN_NODES
    cpr = [None] * n
    dpr = [None] * n
    cpr[0] = cc[0] / b[0]
    dpr[0] = d[0] / b[0]
    for k in range(1, n):
        denom = b[k] - a[k] * cpr[k - 1]
        cpr[k] = (cc[k] / denom) if cc[k] is not None else None
        dpr[k] = (d[k] - a[k] * dpr[k - 1]) / denom
    out = [None] * n
    out[-1] = dpr[-1]
    for k in range(n - 2, -1, -1):
        out[k] = dpr[k] - cpr[k] * out[k + 1]
    column = v_minimum(v_stack(out, axis=0), F32(fs.MELT_POINT_K)).astype(cp.float32)

    sfc_vars["soil_temperature_k"] = v_where(frozen[None], column, sfc_vars["soil_temperature_k"])
    phys_vars["noah_tslb"] = v_where(frozen[None], column, phys_vars["noah_tslb"])
    f_ice = cp.clip(cp.asarray(surface.sea_ice_fraction, dtype=cp.float32), F32(0.0), F32(1.0))
    skin = v_where(seaice, (f_ice * column[0] + (F32(1.0) - f_ice) * F32(fs.SEA_ICE_BOTTOM_K)).astype(cp.float32),
                   column[0])
    sfc_vars["temperature_k"] = v_where(frozen, skin, sfc_vars["temperature_k"])
    albedo = cp.where(seaice, (f_ice * ice_albedo + (F32(1.0) - f_ice) * F32(fs.OPEN_WATER_ALBEDO)).astype(cp.float32),
                      ice_albedo)
    emissivity = v_where(seaice, (f_ice * ice_emissivity
                                  + (F32(1.0) - f_ice) * F32(fs.OPEN_WATER_EMISSIVITY)).astype(cp.float32),
                         ice_emissivity)
    sfc_vars["albedo"] = v_where(frozen, albedo, sfc_vars["albedo"])
    sfc_vars["emissivity"] = v_where(frozen, emissivity, sfc_vars["emissivity"])
    qsat = _qsat_ice(column[0], batch_vars["p_half"][0])
    phys_vars["qsfc"] = v_where(frozen, qsat, phys_vars["qsfc"])
    phys_vars["noah_qsfc"] = v_where(frozen, qsat, phys_vars["noah_qsfc"])


def lake_surface_step(runtime, sfc_vars: dict, phys_vars: dict, bundle_template, elapsed: float, lake) -> None:
    """``NativePhysicsRuntime._lake_surface_step`` on the tape."""
    if not runtime._lake_count:
        return
    skin = sfc_vars["temperature_k"].astype(cp.float32)
    emissivity = sfc_vars["emissivity"].astype(cp.float32)
    albedo = sfc_vars["albedo"].astype(cp.float32)
    net = (phys_vars["swdown"] * (F32(1.0) - albedo)
           + emissivity * phys_vars["glw"]
           - emissivity * F32(STEFAN_BOLTZMANN) * v_pow(skin, 4)
           - phys_vars["hfx"]
           - F32(LATENT_HEAT_VAPORIZATION) * phys_vars["qfx"])
    capacity = cp.asarray(bundle_template.surface.heat_capacity_j_m2_k, dtype=cp.float32)
    stepped = skin + F32(elapsed) * net / capacity
    stepped = v_maximum(stepped, v_minimum(skin, F32(LAKE_FREEZING_K)))
    sfc_vars["temperature_k"] = v_where(lake, stepped, sfc_vars["temperature_k"])


def screen_level_step(runtime, batch_vars: dict, sfc_vars: dict, phys_vars: dict, bundle_template, xland,
                      meta: dict, frozen, seaice) -> None:
    """``NativePhysicsRuntime._screen_level_step`` (WRF's SFCDIAGS) on the tape."""
    if meta.get("last_land_time_s") is None:
        return
    if not all(k in phys_vars for k in ("t2", "th2", "q2", "cqs2", "qsfc", "hfx", "qfx")):
        return
    from gpuwm.core import constants as c

    one = F32(1.0)
    land = xland < F32(1.5)
    tsk = sfc_vars["temperature_k"]
    psfc = batch_vars["p_half"][0]
    hfx, qfx = phys_vars["hfx"], phys_vars["qfx"]
    if runtime._frozen_count:
        tsk = v_where(seaice, sfc_vars["soil_temperature_k"][0].astype(cp.float32), tsk)
        hfx = v_where(frozen, phys_vars["ice_hfx"], hfx)
        qfx = v_where(frozen, phys_vars["ice_qfx"], qfx)
    rho = psfc / (F32(c.RD) * tsk)
    cqs2 = phys_vars["cqs2"]
    active = cqs2.val >= F32(1.0e-5)
    safe = v_where(active, cqs2, one)
    t2 = v_where(active, tsk - hfx / (rho * F32(c.CP) * safe), tsk)
    q_mix = v_where(active, phys_vars["qsfc"] - qfx / (rho * safe), phys_vars["qsfc"])
    if runtime._partial_count:
        partial = runtime._partial
        fraction = cp.clip(cp.asarray(bundle_template.surface.sea_ice_fraction, dtype=cp.float32),
                           F32(0.0), F32(1.0))
        water_k = F32(fs.SEA_ICE_BOTTOM_K)
        rho_lead = psfc / (F32(c.RD) * water_k)
        lead_active = phys_vars["lead_cqs2"].val >= F32(1.0e-5)
        lead_safe = v_where(lead_active, phys_vars["lead_cqs2"], one)
        t2_lead = v_where(lead_active,
                          water_k - phys_vars["lead_hfx"] / (rho_lead * F32(c.CP) * lead_safe), water_k)
        q_lead = v_where(lead_active, phys_vars["lead_qsfc"] - phys_vars["lead_qfx"] / (rho_lead * lead_safe),
                         phys_vars["lead_qsfc"])
        t2 = v_where(partial, fraction * t2 + (one - fraction) * t2_lead, t2)
        q_mix = v_where(partial, fraction * q_mix + (one - fraction) * q_lead, q_mix)
    representable = q_mix.val > F32(0.0)
    qv_lowest = batch_vars["qv"][0]
    q2 = v_where(representable, q_mix / (one + q_mix), qv_lowest / (one + qv_lowest))
    th2 = t2 * v_pow(F32(c.P0) / psfc, F32(c.RCP))
    phys_vars["t2"] = v_where(land, t2.astype(cp.float32), phys_vars["t2"])
    phys_vars["th2"] = v_where(land, th2.astype(cp.float32), phys_vars["th2"])
    phys_vars["q2"] = v_where(land, q2.astype(cp.float32), phys_vars["q2"])
