# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Tangent-linear and adjoint of the radiation's cloud fraction and liquid radius.

``cal_cldfra1`` (``arwen_global.core.rrtmgp``, the Morrison arm, qc + qi + qs) sets the in-cloud
water paths the cloud optics read; ``wrf_relcalc`` (``arwen_global.physics.cloud_radiation_options``)
is the liquid radius under ``radiation_liquid_radius = "wrf_relcalc"``.  The intermediates are
taken in float64; the land mask and sea-ice fraction are held.
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from arwen_global.physics.cloud_radiation_options import (
    RELCALC_RLIQ_ICE_UM,
    RELCALC_RLIQ_LAND_UM,
    RELCALC_RLIQ_OCEAN_UM,
    RELCALC_TMELT_K,
)


def _cldfra1_forward_intermediates(qv, qc, qi, qs, tlay, play):
    """Exact forward quantities (in FP64 for exact TLM/ADJ consistency)."""
    qv64 = qv.astype(cp.float64, copy=False)
    qc64 = qc.astype(cp.float64, copy=False)
    qi64 = qi.astype(cp.float64, copy=False)
    qs64 = qs.astype(cp.float64, copy=False)
    t64 = tlay.astype(cp.float64, copy=False)
    p64 = play.astype(cp.float64, copy=False)

    qcldmin = 1.0e-12
    svpt0 = 273.15
    c_es = 1000.0 * 0.61078
    ep2 = 287.0 / 461.6

    tc = t64 - svpt0
    dw = t64 - 35.86
    di = t64 - 7.66
    esw = c_es * cp.exp(17.2693882 * tc / dw)
    esi = c_es * cp.exp(21.8745584 * tc / di)
    desw_dt = esw * (17.2693882 * (svpt0 - 35.86) / (dw * dw))
    desi_dt = esi * (21.8745584 * (svpt0 - 7.66) / (di * di))

    pm_w = p64 - esw
    pm_i = p64 - esi
    qvsw = ep2 * esw / pm_w
    qvsi = ep2 * esi / pm_i
    dqvsw_dt = ep2 * p64 / (pm_w * pm_w) * desw_dt
    dqvsw_dp = -ep2 * esw / (pm_w * pm_w)
    dqvsi_dt = ep2 * p64 / (pm_i * pm_i) * desi_dt
    dqvsi_dp = -ep2 * esi / (pm_i * pm_i)

    qcld = qi64 + qc64 + qs64
    has_cld = qcld >= qcldmin
    qcld_safe = cp.where(has_cld, qcld, 1.0)
    qice = qi64 + qs64
    weight = cp.where(has_cld, qice / qcld_safe, 0.0)
    # d(weight)/d(qc) = -qice / qcld^2, d(weight)/d(qi or qs) = qc / qcld^2
    dw_dqc = cp.where(has_cld, -qice / (qcld_safe * qcld_safe), 0.0)
    dw_dqis = cp.where(has_cld, qc64 / (qcld_safe * qcld_safe), 0.0)

    qvs_w = (1.0 - weight) * qvsw + weight * qvsi
    rhum = qv64 / qvs_w
    subsat_raw = qvs_w - qv64
    subsat_active = subsat_raw > 1.0e-10
    subsat = cp.where(subsat_active, subsat_raw, 1.0e-10)

    subsat_p49 = cp.power(subsat, 0.49)
    arg_raw = -100.0 * qcld / subsat_p49
    arg_active = arg_raw > -6.9
    arg = cp.where(arg_active, arg_raw, -6.9)
    exp_arg = cp.exp(arg)

    rh_active = rhum > 1.0e-10
    rh_safe = cp.where(rh_active, rhum, 1.0e-10)
    rh_p25 = cp.power(rh_safe, 0.25)
    frac_raw = rh_p25 * (1.0 - exp_arg)

    # Output is active only where has_cld & (rhum < 1.0) & (frac_raw >= 0.01)
    out_active = has_cld & (rhum < 1.0) & (frac_raw >= 0.01)
    cldfra = cp.where(has_cld, cp.where(rhum >= 1.0, 1.0, cp.where(frac_raw >= 0.01, frac_raw, 0.0)), 0.0)

    return (
        cldfra, out_active,
        qv64, qcld, weight, qvsw, qvsi,
        dqvsw_dt, dqvsw_dp, dqvsi_dt, dqvsi_dp,
        dw_dqc, dw_dqis,
        qvs_w, rhum, subsat, subsat_active, subsat_p49,
        arg_raw, arg_active, exp_arg,
        rh_active, rh_safe, rh_p25,
    )


def cal_cldfra1_tlm(qv, qc, qi, qs, tlay, play, d_qv, d_qc, d_qi, d_qs, d_tlay, d_play, *, out_dtype=cp.float32):
    """Exact tangent-linear derivative of `cal_cldfra1` (Morrison f_qc=f_qi=f_qs=True)."""
    (
        cldfra, out_active,
        qv64, qcld, weight, qvsw, qvsi,
        dqvsw_dt, dqvsw_dp, dqvsi_dt, dqvsi_dp,
        dw_dqc, dw_dqis,
        qvs_w, rhum, subsat, subsat_active, subsat_p49,
        arg_raw, arg_active, exp_arg,
        rh_active, rh_safe, rh_p25,
    ) = _cldfra1_forward_intermediates(qv, qc, qi, qs, tlay, play)

    dqv = d_qv.astype(cp.float64, copy=False)
    dqc = d_qc.astype(cp.float64, copy=False)
    dqi = d_qi.astype(cp.float64, copy=False)
    dqs = d_qs.astype(cp.float64, copy=False)
    dt = d_tlay.astype(cp.float64, copy=False)
    dp = d_play.astype(cp.float64, copy=False)

    dqvsw = dqvsw_dt * dt + dqvsw_dp * dp
    dqvsi = dqvsi_dt * dt + dqvsi_dp * dp
    dqcld = dqc + dqi + dqs
    dweight = dw_dqc * dqc + dw_dqis * (dqi + dqs)
    dqvs_w = (1.0 - weight) * dqvsw + weight * dqvsi + (qvsi - qvsw) * dweight

    drhum = (dqv * qvs_w - qv64 * dqvs_w) / (qvs_w * qvs_w)
    dsubsat = cp.where(subsat_active, dqvs_w - dqv, 0.0)
    darg_raw = -100.0 * (dqcld / subsat_p49 - 0.49 * qcld * dsubsat / (subsat_p49 * subsat))
    darg = cp.where(arg_active, darg_raw, 0.0)

    drh_p25 = cp.where(rh_active, 0.25 * (rh_p25 / rh_safe) * drhum, 0.0)
    dfrac = drh_p25 * (1.0 - exp_arg) - rh_p25 * exp_arg * darg
    d_out = cp.where(out_active, dfrac, 0.0)
    return cldfra.astype(out_dtype), d_out.astype(out_dtype)


def cal_cldfra1_adj(qv, qc, qi, qs, tlay, play, b_cldfra, *, out_dtype=cp.float32):
    """Exact reverse-mode adjoint of `cal_cldfra1` (Morrison f_qc=f_qi=f_qs=True)."""
    (
        _cldfra, out_active,
        qv64, qcld, weight, qvsw, qvsi,
        dqvsw_dt, dqvsw_dp, dqvsi_dt, dqvsi_dp,
        dw_dqc, dw_dqis,
        qvs_w, rhum, subsat, subsat_active, subsat_p49,
        arg_raw, arg_active, exp_arg,
        rh_active, rh_safe, rh_p25,
    ) = _cldfra1_forward_intermediates(qv, qc, qi, qs, tlay, play)

    g = cp.where(out_active, b_cldfra.astype(cp.float64, copy=False), 0.0)
    g_rh_p25 = g * (1.0 - exp_arg)
    g_arg = cp.where(arg_active, -g * rh_p25 * exp_arg, 0.0)
    g_rhum = cp.where(rh_active, g_rh_p25 * 0.25 * (rh_p25 / rh_safe), 0.0)

    g_qcld = g_arg * (-100.0 / subsat_p49)
    g_subsat = cp.where(subsat_active, g_arg * (49.0 * qcld / (subsat_p49 * subsat)), 0.0)

    g_qv = g_rhum / qvs_w - g_subsat
    g_qvs_w = -g_rhum * qv64 / (qvs_w * qvs_w) + g_subsat

    g_qvsw = g_qvs_w * (1.0 - weight)
    g_qvsi = g_qvs_w * weight
    g_weight = g_qvs_w * (qvsi - qvsw)

    g_qc = g_qcld + g_weight * dw_dqc
    g_qis = g_qcld + g_weight * dw_dqis
    g_t = g_qvsw * dqvsw_dt + g_qvsi * dqvsi_dt
    g_p = g_qvsw * dqvsw_dp + g_qvsi * dqvsi_dp

    return (
        g_qv.astype(out_dtype),
        g_qc.astype(out_dtype),
        g_qis.astype(out_dtype),
        g_qis.astype(out_dtype),
        g_t.astype(out_dtype),
        g_p.astype(out_dtype),
    )


def wrf_relcalc_tlm(temp, landm, icefrac, snow_kg_m2, d_temp, d_snow, *, out_dtype=cp.float32):
    """Exact TLM of `arwen_global.physics.cloud_radiation_options.wrf_relcalc` (returns d_rel in microns)."""
    rl = float(RELCALC_RLIQ_LAND_UM)
    ro = float(RELCALC_RLIQ_OCEAN_UM)
    ri = float(RELCALC_RLIQ_ICE_UM)
    tm = float(RELCALC_TMELT_K)

    t = temp.astype(cp.float64, copy=False)
    dt = d_temp.astype(cp.float64, copy=False)
    snow = snow_kg_m2.astype(cp.float64, copy=False)
    dsnow = d_snow.astype(cp.float64, copy=False)
    land = landm.astype(cp.float64, copy=False)
    ice = icefrac.astype(cp.float64, copy=False)

    # Step 1: temp ramp
    u1 = (tm - t) * 0.05
    w1 = cp.clip(u1, 0.0, 1.0)
    dw1 = cp.where((u1 > 0.0) & (u1 < 1.0), -0.05 * dt, 0.0)
    rel1 = rl + (ro - rl) * w1
    drel1 = (ro - rl) * dw1

    # Step 2: snow ramp
    u2 = snow * 0.01  # snow * 0.001 * 10.0
    w2 = cp.clip(u2, 0.0, 1.0)[None]
    dw2 = cp.where((u2 > 0.0) & (u2 < 1.0), 0.01 * dsnow, 0.0)[None]
    drel2 = drel1 * (1.0 - w2) + (ro - rel1) * dw2

    # Step 3: land ramp (constant landm)
    w3 = cp.clip(1.0 - land, 0.0, 1.0)[None]
    drel3 = drel2 * (1.0 - w3)

    # Step 4: ice ramp (constant icefrac)
    w4 = cp.clip(ice, 0.0, 1.0)[None]
    drel4 = drel3 * (1.0 - w4)
    return drel4.astype(out_dtype)


def wrf_relcalc_adj(temp, landm, icefrac, snow_kg_m2, b_rel, *, out_dtype=cp.float32):
    """Exact reverse-mode adjoint of `wrf_relcalc` returning (b_temp, b_snow)."""
    rl = float(RELCALC_RLIQ_LAND_UM)
    ro = float(RELCALC_RLIQ_OCEAN_UM)
    tm = float(RELCALC_TMELT_K)

    t = temp.astype(cp.float64, copy=False)
    snow = snow_kg_m2.astype(cp.float64, copy=False)
    land = landm.astype(cp.float64, copy=False)
    ice = icefrac.astype(cp.float64, copy=False)

    u1 = (tm - t) * 0.05
    w1 = cp.clip(u1, 0.0, 1.0)
    rel1 = rl + (ro - rl) * w1

    u2 = snow * 0.01
    w2 = cp.clip(u2, 0.0, 1.0)[None]
    w3 = cp.clip(1.0 - land, 0.0, 1.0)[None]
    w4 = cp.clip(ice, 0.0, 1.0)[None]

    g = b_rel.astype(cp.float64, copy=False)
    g = g * (1.0 - w4)
    g = g * (1.0 - w3)
    g_w2 = cp.sum(g * (ro - rel1), axis=0)
    g_snow = cp.where((u2 > 0.0) & (u2 < 1.0), 0.01 * g_w2, 0.0)
    g_rel1 = g * (1.0 - w2)
    g_temp = cp.where((u1 > 0.0) & (u1 < 1.0), -0.05 * (ro - rl) * g_rel1, 0.0)
    return g_temp.astype(out_dtype), g_snow.astype(out_dtype)
