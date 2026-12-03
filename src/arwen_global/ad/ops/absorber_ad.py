"""The top absorber's recorded step: one copy for both adjoint steps.

``ad/ops/physics_half_ad.py`` (the default suite) and ``ad/ops/tempo_edmf_step_ad.py`` record the forecast's
eddy absorber and its heat booking (``dynamics.MoistHybridModel._top_sponge`` and ``_sponge_heating``) on the
same operations; they call this so the two cannot drift, and so the step can be checked on its own
(tests/test_arwen_global_top_absorber_gpu.py: its gradient against central differences, both ramps).
The ramp is ``dynamics.absorber_ramp``, the forecast's own function.
"""
from __future__ import annotations

import numpy as np

from arwen_global.constants import DRY_AIR_CP, KAPPA, REFERENCE_PRESSURE_PA
from arwen_global.dynamics import absorber_ramp

from ..autograd import v_clip, v_cos, v_exp, v_log, v_maximum, v_mean, v_pow, v_set_slice, v_where


def absorber_step(model, u_raw_top, v_raw_top, th_out, p_full_top, p_half_top, dt_s, dtype):
    """``(u_out, v_out, th_out)``: the absorber on the grid winds and its heat on theta, recorded."""
    ring_p = v_mean(p_full_top, axis=-1, keepdims=True)
    ring_lid = v_mean(p_half_top[0], axis=-1, keepdims=True)
    in_sponge = ring_p.val < model.sponge_base_pa
    # dynamics.absorber_ramp, the forecast's own copy, on the recorded operations.
    ramp = absorber_ramp(
        ring_p, ring_lid, model.sponge_base_pa, getattr(model, "sponge_absorber_ramp", "pressure"),
        log=v_log, maximum=v_maximum, clip=v_clip, const=dtype)
    c_ramp = v_cos(dtype(0.5 * np.pi) * ramp)
    rate = (c_ramp * c_ramp) / dtype(model.sponge_lid_relaxation_time_s)
    decay = v_exp(dtype(-float(dt_s)) * rate)
    u_mean = v_mean(u_raw_top, axis=-1, keepdims=True)
    v_mean_r = v_mean(v_raw_top, axis=-1, keepdims=True)
    if model.sponge_mean_drag_base_pa > 0.0:
        in_drag = ring_p.val < model.sponge_mean_drag_base_pa
        dr_ramp = v_clip(
            (ring_p - ring_lid) / v_maximum(dtype(model.sponge_mean_drag_base_pa) - ring_lid, dtype(1.0e-3)),
            dtype(0.0), dtype(1.0),
        )
        cd_ramp = v_cos(dtype(0.5 * np.pi) * dr_ramp)
        drag = v_exp(dtype(-float(dt_s)) * (cd_ramp * cd_ramp) / dtype(model.sponge_mean_drag_time_s))
        u_target = v_where(in_drag, u_mean * drag, u_mean)
        v_target = v_where(in_drag, v_mean_r * drag, v_mean_r)
    else:
        u_target, v_target = u_mean, v_mean_r
    u_out = v_where(in_sponge, u_target + (u_raw_top - u_mean) * decay, u_raw_top + (u_target - u_mean))
    v_out = v_where(in_sponge, v_target + (v_raw_top - v_mean_r) * decay, v_raw_top + (v_target - v_mean_r))
    if model.sponge_heat_booking:
        sp_levs = model._sponge_levels()
        if sp_levs > 0:
            removed_ke = dtype(0.5) * (
                (u_raw_top[:sp_levs] * u_raw_top[:sp_levs] + v_raw_top[:sp_levs] * v_raw_top[:sp_levs])
                - (u_out[:sp_levs] * u_out[:sp_levs] + v_out[:sp_levs] * v_out[:sp_levs])
            )
            ex_top = v_pow(p_full_top[:sp_levs] / dtype(REFERENCE_PRESSURE_PA), dtype(KAPPA))
            sp_heat = (removed_ke / (dtype(DRY_AIR_CP) * ex_top)).astype(dtype)
            th_out = v_set_slice(th_out, slice(0, sp_levs), th_out[:sp_levs] + sp_heat)
    return u_out, v_out, th_out
