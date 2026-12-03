# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""The semi-Lagrangian semi-implicit dynamics step, recorded for the adjoint.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cupy as cp
import numpy as np

from ..autograd import (
    RecordingTape,
    Var,
    v_add,
    v_concatenate,
    v_exp,
    v_log,
    v_maximum,
    v_minimum,
    v_pow,
    v_stack,
    v_sum,
    v_where,
)
from . import dynamics_glue_ad as dg
from . import semilag_ad as slad
from arwen_global.constants import (
    CONDENSATE_SPECIES,
    GRID_TRACERS,
    KAPPA,
    REFERENCE_PRESSURE_PA,
)
from arwen_global.lnps_reference import LNPS_REFERENCE
from arwen_global.semilag.options import HORIZONTAL_ORDER, RESIDUAL_DEPARTURE_FORMS
from arwen_global.semilag.step import grid_tables, reference_profile, theta_analysis_offsets
from arwen_global.semilag.tracers import (
    BERMEJO_CONDE_BETA,
    BERMEJO_CONDE_PASSES,
    area_weights,
)


@dataclass
class AdTrajectoryHistory:
    """Differentiable SETTLS previous-step history carried across multi-step windows."""
    u_prev: Var
    v_prev: Var
    s_prev: Var
    n_u: Var
    n_v: Var
    n_theta: Var
    n_lnps: Var


def _t_sl_departure(
    tape: RecordingTape,
    vx: Var, vy: Var, vz: Var, sv: Var,
    vxe: Var, vye: Var, vze: Var, sve: Var,
    tables, *, iters: int, dt: float, ad_precision: str = 'float32',
) -> tuple[Var, Var, Var]:
    xi_v, phi_v, zk_v, _mm, _mk = slad.sl_departure_fwd(
        vx.val, vy.val, vz.val, sv.val,
        vxe.val, vye.val, vze.val, sve.val,
        tables.lat_ext, tables.mlut, tables.rowoff, tables.rowshift,
        iters=iters, dt=dt, radius=tables.radius_m, dlam=tables.dlam,
        nb=tables.lookup_bins, inv_dlam=tables.inv_dlam, lut_scale=tables.lut_scale,
    )
    xi_out = tape.var(xi_v, requires_grad=True, name="sl_xi")
    phi_out = tape.var(phi_v, requires_grad=True, name="sl_phi")
    zk_out = tape.var(zk_v, requires_grad=True, name="sl_zk")

    def _bwd():
        if xi_out.grad is None and phi_out.grad is None and zk_out.grad is None:
            return
        _dt = cp.float64 if ad_precision == 'float64' else cp.float32
        g_vx, g_vy, g_vz, g_sv, g_vxe, g_vye, g_vze, g_sve = slad.sl_departure_adj(
            vx.val.astype(_dt, copy=False), vy.val.astype(_dt, copy=False), vz.val.astype(_dt, copy=False), sv.val.astype(_dt, copy=False),
            vxe.val.astype(_dt, copy=False), vye.val.astype(_dt, copy=False), vze.val.astype(_dt, copy=False), sve.val.astype(_dt, copy=False),
            xi_out.zero_grad().astype(_dt, copy=False), phi_out.zero_grad().astype(_dt, copy=False), zk_out.zero_grad().astype(_dt, copy=False),
            tables.lat_ext.astype(_dt, copy=False), tables.mlut, tables.rowoff, tables.rowshift,
            iters=iters, dt=dt, radius=tables.radius_m, dlam=tables.dlam,
            nb=tables.lookup_bins, inv_dlam=tables.inv_dlam, lut_scale=tables.lut_scale,
        )
        vx.acc_grad(g_vx); vy.acc_grad(g_vy); vz.acc_grad(g_vz); sv.acc_grad(g_sv)
        vxe.acc_grad(g_vxe); vye.acc_grad(g_vye); vze.acc_grad(g_vze); sve.acc_grad(g_sve)

    tape.record("sl_departure_f32", _bwd, out_vars=(xi_out, phi_out, zk_out))
    return xi_out, phi_out, zk_out


def _t_sl_gather(
    tape: RecordingTape,
    fields: list[Var],
    xi: Var, phi: Var, zk: Var,
    tables, *, order: int, qm: bool, ad_precision: str = 'float32',
) -> list[Var]:
    src_stack = v_stack(fields, axis=0)
    if order == 6:
        lat_ext, mrden, mlut, rowoff, rowshift = (
            tables.lat_ext6, tables.mrden6, tables.mlut6, tables.rowoff6, tables.rowshift6
        )
    else:
        lat_ext, mrden, mlut, rowoff, rowshift = (
            tables.lat_ext, tables.mrden, tables.mlut, tables.rowoff, tables.rowshift
        )
    out_v = slad.sl_gather_fwd(
        src_stack.val, xi.val, phi.val, zk.val,
        lat_ext, mrden, mlut, rowoff, rowshift,
        nb=tables.lookup_bins, lut_scale=tables.lut_scale, order=order, qm=qm,
    )
    out_var = tape.var(out_v, requires_grad=True, name=f"sl_gather_o{order}_q{int(qm)}")

    def _bwd():
        if out_var.grad is None:
            return
        _dt = cp.float64 if ad_precision == 'float64' else cp.float32
        sb, xb, pb, zb = slad.sl_gather_adj(
            src_stack.val.astype(_dt, copy=False), xi.val.astype(_dt, copy=False), phi.val.astype(_dt, copy=False), zk.val.astype(_dt, copy=False),
            out_var.grad.astype(_dt, copy=False),
            lat_ext.astype(_dt, copy=False), mrden.astype(_dt, copy=False), mlut, rowoff, rowshift,
            nb=tables.lookup_bins, lut_scale=tables.lut_scale, order=order, qm=qm,
        )
        src_stack.acc_grad(sb)
        xi.acc_grad(xb)
        phi.acc_grad(pb)
        zk.acc_grad(zb)

    tape.record(f"sl_gather_o{order}_q{int(qm)}", _bwd, out_vars=(out_var,))
    return [out_var[i] for i in range(len(fields))]


def _t_sl_linear(
    tape: RecordingTape,
    fields: list[Var],
    xi: Var, phi: Var, zk: Var,
    tables, *, ad_precision: str = 'float32',
) -> list[Var]:
    src_stack = v_stack(fields, axis=0)
    out_v = slad.sl_linear_fwd(
        src_stack.val, xi.val, phi.val, zk.val,
        tables.lat_ext, tables.mlut, tables.rowoff, tables.rowshift,
        nb=tables.lookup_bins, lut_scale=tables.lut_scale,
    )
    out_var = tape.var(out_v, requires_grad=True, name="sl_linear")

    def _bwd():
        if out_var.grad is None:
            return
        _dt = cp.float64 if ad_precision == 'float64' else cp.float32
        sb, xb, pb, zb = slad.sl_linear_adj(
            src_stack.val.astype(_dt, copy=False), xi.val.astype(_dt, copy=False), phi.val.astype(_dt, copy=False), zk.val.astype(_dt, copy=False),
            out_var.grad.astype(_dt, copy=False),
            tables.lat_ext.astype(_dt, copy=False), tables.mlut, tables.rowoff, tables.rowshift,
            nb=tables.lookup_bins, lut_scale=tables.lut_scale,
        )
        src_stack.acc_grad(sb)
        xi.acc_grad(xb)
        phi.acc_grad(pb)
        zk.acc_grad(zb)

    tape.record("sl_linear_f32", _bwd, out_vars=(out_var,))
    return [out_var[i] for i in range(len(fields))]


def _t_gather_surface(
    tape: RecordingTape, field2d: Var, xi: Var, phi: Var, tables, *, order: int, qm: bool, ad_precision: str = 'float32'
) -> Var:
    dtype = tables.dtype
    nlev, nlat, nlon = xi.shape
    xi_s = v_stack([xi[nlev - 1]] * 4, axis=0)
    phi_s = v_stack([phi[nlev - 1]] * 4, axis=0)
    zk_s = Var(cp.ascontiguousarray(cp.broadcast_to(cp.arange(4, dtype=dtype)[:, None, None], (4, nlat, nlon))))
    tiled = v_stack([field2d] * 4, axis=0)
    return _t_sl_gather(tape, [tiled], xi_s, phi_s, zk_s, tables, order=order, qm=qm, ad_precision=ad_precision)[0][1]


def _t_transport_to_arrival_exact_fwd(
    tape: RecordingTape, vx: Var, vy: Var, vz: Var, xi: Var, phi: Var, tables
) -> tuple[Var, Var]:
    """Use dg.transport_to_arrival_ad (exact analytic reverse) while overriding forward .val
    with the the engine's own arwen_global fused kernel for 0 differing forward bits."""
    from arwen_global.semilag.vectors import transport_to_arrival
    from arwen_global.semilag.interpolate import Stencil
    u_ad, v_ad = dg.transport_to_arrival_ad(vx, vy, vz, xi, phi, tables)
    st = Stencil(xi=xi.val, phi=phi.val, level=cp.zeros_like(xi.val), tables=tables)
    u_exact, v_exact = transport_to_arrival(vx.val, vy.val, vz.val, st, tables)
    u_ad.val = u_exact
    v_ad.val = v_exact
    return u_ad, v_ad


def _bermejo_conde_loop(value: Var, low: Var, delta: Var, dp: Var, cell: cp.ndarray) -> tuple[Var, Var | None]:
    dtype = value.val.dtype
    d_val = float(delta.val)
    sign = dtype.type(1.0 if d_val > 0.0 else -1.0)
    room = v_maximum(sign * (low - value), dtype.type(0.0))
    weight = room if BERMEJO_CONDE_BETA == 1.0 else (room ** dtype.type(BERMEJO_CONDE_BETA))
    remaining = v_where(delta.val >= 0.0, delta, -delta) if isinstance(delta, Var) else Var(cp.asarray(abs(d_val), dtype=dtype))
    capacity = v_sum(weight * dp * cell)
    closing = None
    for idx in range(BERMEJO_CONDE_PASSES):
        if float(capacity.val) <= 0.0 or float(remaining.val) <= 0.0:
            break
        step = v_minimum((remaining / capacity) * weight, room)
        moved = v_sum(step * dp * cell)
        value = value + sign * step
        room = room - step
        weight = v_where(room.val > 0.0, weight, dtype.type(0.0))
        if idx + 1 < BERMEJO_CONDE_PASSES:
            capacity = v_sum(weight * dp * cell)
        else:
            closing = v_sum(value * dp * cell)
        remaining = remaining - moved
    return value, closing


def _bermejo_conde_ad(value: Var, low: Var, delta: Var, dp: Var, cell: cp.ndarray) -> tuple[Var, Var | None]:
    """Memory-checkpointed Bermejo-Conde tracer fixer (exact same forward & reverse, <0.5 GB VRAM at T255)."""
    tape = value.tape or low.tape or delta.tape or dp.tape
    # Run forward unrecorded (zero intermediate 3D Vars retained on outer tape!)
    val_out_v, closing_out_v = _bermejo_conde_loop(
        Var(value.val), Var(low.val), Var(delta.val), Var(dp.val), cell
    )
    if tape is None:
        return val_out_v, closing_out_v

    val_out = tape.var(val_out_v.val, requires_grad=True, name="bc_val")
    closing_out = tape.var(closing_out_v.val, requires_grad=True, name="bc_closing") if closing_out_v is not None else None
    out_vars = (val_out, closing_out) if closing_out is not None else (val_out,)

    def _bwd_bc():
        g_val = val_out.grad
        g_cls = closing_out.grad if closing_out is not None else None
        if g_val is None and g_cls is None:
            return
        mini = RecordingTape(grad_fp64=tape.grad_fp64)
        try:
            mv = mini.var(value.val, requires_grad=value.requires_grad)
            ml = mini.var(low.val, requires_grad=low.requires_grad)
            md = mini.var(delta.val, requires_grad=delta.requires_grad)
            mdp = mini.var(dp.val, requires_grad=dp.requires_grad)
            m_val, m_cls = _bermejo_conde_loop(mv, ml, md, mdp, cell)
            seeds_v, seeds_g = [], []
            if g_val is not None:
                seeds_v.append(m_val); seeds_g.append(g_val)
            if g_cls is not None and m_cls is not None:
                seeds_v.append(m_cls); seeds_g.append(g_cls)
            mini.backward(seeds_v, seeds_g)
            if mv.grad is not None: value.acc_grad(mv.grad)
            if ml.grad is not None: low.acc_grad(ml.grad)
            if md.grad is not None: delta.acc_grad(md.grad)
            if mdp.grad is not None: dp.acc_grad(mdp.grad)
        finally:
            mini.close()

    tape.record("bermejo_conde_ckpt", _bwd_bc, out_vars=out_vars)
    return val_out, closing_out


def fix_tracer_mass_ad(
    tape: RecordingTape,
    advected: dict[str, Var],
    before: dict[str, Var],
    dp_before: Var,
    dp_after: Var,
    xi: Var, phi: Var, zk: Var,
    transform, tables,
    *, scheme: str = "bermejo_conde", ad_precision: str = 'float32',
) -> dict[str, Var]:
    dtype = transform.backend.float_dtype
    cell = area_weights(transform)
    fixed: dict[str, Var] = {}
    for name in GRID_TRACERS:
        source = before[name]
        value = v_maximum(advected[name], dtype(0.0))
        target = v_sum(source * dp_before * cell)
        after = v_sum(value * dp_after * cell)
        delta = target - after
        if scheme == "none" or float(delta.val) == 0.0:
            fixed[name] = value
            continue
        closing = None
        if scheme == "bermejo_conde":
            low = _t_sl_linear(tape, [source], xi, phi, zk, tables, ad_precision=ad_precision)[0]
            value, closing = _bermejo_conde_ad(value, low, delta, dp_after, cell)
        weight = v_sum(value * dp_after * cell) if closing is None else closing
        if float(weight.val) == 0.0:
            fixed[name] = value
            continue
        rest = target - weight
        factor = rest / weight
        fixed[name] = value * (dtype(1.0) + factor)
    return fixed


def _build_grid_vars(tape: RecordingTape, model, atm: dict[str, Var]) -> dict[str, Var]:
    t = model.transform
    dtype = t.backend.float_dtype
    u, v = dg.t_wind_from_vordiv(tape, model.vector, atm["vorticity"], atm["divergence"])
    nlev = int(model.nlev)
    if getattr(model, "skip_unread_planes", False):
        spec_list = [atm["theta"], atm["qv"]]
    else:
        spec_list = [atm["theta"], atm["qv"], atm["vorticity"], atm["divergence"]]
    limit = max(1, int(getattr(model, "spectral_chunk", 6)))
    if len(spec_list) <= limit:
        stacked = v_concatenate(spec_list, axis=0)
        grid = dg.t_inverse(tape, t, stacked)
    else:
        pieces = [
            dg.t_inverse(tape, t, v_concatenate(spec_list[s0 : s0 + limit], axis=0))
            for s0 in range(0, len(spec_list), limit)
        ]
        grid = v_concatenate(pieces, axis=0)
    theta = grid[:nlev]
    qv = grid[nlev : 2 * nlev]
    lnps_grid = dg.t_inverse(tape, t, atm["log_surface_pressure"])
    ps = v_exp(lnps_grid)
    lnps_anom_spec = _lnps_anomaly_coeffs_ad(tape, t, atm["log_surface_pressure"])
    lnps_anom_grid = dg.t_inverse(tape, t, lnps_anom_spec)
    pb = dg.vertical_pressure_ad(model.vertical, ps, t.backend)
    exner = (pb["p_full"] / dtype(REFERENCE_PRESSURE_PA)) ** dtype(KAPPA)
    temp = theta * exner
    cond = atm["qc"] + atm["qr"] + atm["qi"] + atm["qs"] + atm["qg"]
    tv = temp * (dtype(1.0) + dtype(0.61) * qv - cond)
    geop = dg.hydrostatic_geopotential_ad(
        model.vertical, tv, model.surface_geopotential, pb["p_half"], pb["p_full"], pb["ln_ratio"]
    )
    return {
        "u": u, "v": v, "theta": theta, "qv": qv,
        "ps": ps, "p_half": pb["p_half"], "p_full": pb["p_full"],
        "dp": pb["dp"], "ln_ratio": pb["ln_ratio"],
        "temperature": temp, "virtual_temperature": tv, "geopotential": geop,
        "logps_anomaly": lnps_anom_grid,
    }


def _lnps_anomaly_coeffs_ad(tape: RecordingTape, transform, lnps_spec: Var) -> Var:
    """Exact differentiable counterpart of lnps_anomaly_coefficients (subtract c00 before inverse)."""
    dtype = transform.backend.float_dtype
    c00 = dtype(LNPS_REFERENCE * math.sqrt(4.0 * math.pi))
    val = lnps_spec.val.copy()
    val[0, 0] -= c00
    if not lnps_spec.requires_grad:
        return Var(val)
    out = tape.var(val, requires_grad=True)
    def _bwd():
        if out.grad is not None:
            lnps_spec.acc_grad(out.grad)
    tape.record("lnps_anomaly_coeffs", _bwd)
    return out


def _lnps_from_anomaly_ad(tape: RecordingTape, transform, anomaly_spec: Var) -> Var:
    dtype = transform.backend.float_dtype
    c00 = dtype(LNPS_REFERENCE * math.sqrt(4.0 * math.pi))
    val = anomaly_spec.val.copy()
    val[0, 0] += c00
    if not anomaly_spec.requires_grad:
        return Var(val)
    out = tape.var(val, requires_grad=True)
    def _bwd():
        if out.grad is not None:
            anomaly_spec.acc_grad(out.grad)
    tape.record("lnps_from_anomaly", _bwd)
    return out


def semilag_dynamics_step_ad(
    tape: RecordingTape,
    model,
    atm: dict[str, Var],
    dt_s: float,
    previous: AdTrajectoryHistory | None = None,
    *,
    ad_precision: str = 'float32',
) -> tuple[dict[str, Var], AdTrajectoryHistory]:
    """Complete differentiable semilag_step + diffusion + mass_fixer."""
    t = model.transform
    dtype = t.backend.float_dtype
    tables = grid_tables(model)
    ref = reference_profile(model)
    opts = model.semilag
    alpha = float(model.semi_implicit.off_centring_weight)
    dt = float(dt_s)
    order = int(HORIZONTAL_ORDER[opts.horizontal_interpolation])
    departure_form = opts.extrapolation == "settls_departure"
    departure_residual = bool(opts.extrapolation in RESIDUAL_DEPARTURE_FORMS and previous is not None)
    startup = previous is None

    g = _build_grid_vars(tape, model, atm)
    _div_mass, ps_t, omega_half = dg.mass_flux_and_omega_ad(tape, model, g["dp"], g["u"], g["v"])

    # Trajectory
    level_rate = dg.level_rate_from_mass_flux_ad(omega_half, g["p_full"])
    vx, vy, vz = dg.cartesian_wind_ad(g["u"], g["v"], tables)
    if startup or opts.extrapolation == "none":
        ex_x, ex_y, ex_z, ex_s = vx, vy, vz, level_rate
    else:
        ex_u = dtype(2.0) * g["u"] - previous.u_prev
        ex_v = dtype(2.0) * g["v"] - previous.v_prev
        ex_x, ex_y, ex_z = dg.cartesian_wind_ad(ex_u, ex_v, tables)
        ex_s = dtype(2.0) * level_rate - previous.s_prev
        if bool(opts.level_rate_limiter):
            flipped = (level_rate.val * previous.s_prev.val) < 0.0
            ex_s = v_where(flipped, level_rate, ex_s)

    if departure_form and not startup and opts.extrapolation != "none":
        dep_w = (ex_x, ex_y, ex_z, ex_s)
        arr_w = (vx, vy, vz, level_rate)
    else:
        dep_w = (vx, vy, vz, level_rate)
        arr_w = (ex_x, ex_y, ex_z, ex_s)

    xi, phi, zk = _t_sl_departure(
        tape, *dep_w, *arr_w, tables, iters=int(opts.trajectory_iterations), dt=dt, ad_precision=ad_precision
    )

    # Advective & linear tendencies
    tend = dg.advective_tendencies_ad(tape, model, atm, g, ps_t, ref)
    n_u = tend["a_u"] - tend["l_u"]
    n_v = tend["a_v"] - tend["l_v"]
    n_theta = -tend["l_theta"]
    n_lnps = tend["a_lnps"] - tend["l_lnps"]
    half = dtype(0.5 * dt)
    lead = dtype((1.0 - alpha) * dt)

    if departure_residual and not startup:
        bundle_u = g["u"] + lead * tend["l_u"] + half * (dtype(2.0) * n_u - previous.n_u)
        bundle_v = g["v"] + lead * tend["l_v"] + half * (dtype(2.0) * n_v - previous.n_v)
        bundle_theta = g["theta"] + lead * tend["l_theta"] + half * (dtype(2.0) * n_theta - previous.n_theta)
        bundle_lnps = g["logps_anomaly"] + lead * tend["l_lnps"] + half * (dtype(2.0) * n_lnps - previous.n_lnps)
    else:
        bundle_u = g["u"] + lead * tend["l_u"] + half * n_u
        bundle_v = g["v"] + lead * tend["l_v"] + half * n_v
        bundle_theta = g["theta"] + lead * tend["l_theta"] + half * n_theta
        bundle_lnps = g["logps_anomaly"] + lead * tend["l_lnps"] + half * n_lnps

    bx, by, bz = dg.cartesian_wind_ad(bundle_u, bundle_v, tables)

    # Gather dynamics bundles
    qm_dyn = bool(opts.quasi_monotone_dynamics)
    dep_x, dep_y, dep_z, dep_theta = _t_sl_gather(
        tape, [bx, by, bz, bundle_theta], xi, phi, zk, tables, order=order, qm=qm_dyn, ad_precision=ad_precision
    )

    # Gather qv + 10 grid tracers (chunked as in gather_batch, batch=8)
    species_in = [g["qv"]] + [atm[name] for name in GRID_TRACERS]
    qm_tr = bool(opts.quasi_monotone)
    species_out = []
    batch_sz = int(opts.gather_batch)
    for s0 in range(0, len(species_in), batch_sz):
        species_out.extend(
            _t_sl_gather(tape, species_in[s0:s0 + batch_sz], xi, phi, zk, tables, order=4, qm=qm_tr, ad_precision=ad_precision)
        )
    dep_qv = species_out[0]
    advected_tracers = dict(zip(GRID_TRACERS, species_out[1:]))

    dep_lnps = _t_gather_surface(tape, bundle_lnps, xi, phi, tables, order=order, qm=qm_dyn, ad_precision=ad_precision)

    arr_u, arr_v = _t_transport_to_arrival_exact_fwd(tape, dep_x, dep_y, dep_z, xi, phi, tables)

    # Assemble arrival residuals
    if startup or departure_residual:
        arr_u = arr_u + half * n_u
        arr_v = arr_v + half * n_v
        dep_theta = dep_theta + half * n_theta
        dep_lnps = dep_lnps + half * n_lnps
    else:
        arr_u = arr_u + half * (dtype(2.0) * n_u - previous.n_u)
        arr_v = arr_v + half * (dtype(2.0) * n_v - previous.n_v)
        dep_theta = dep_theta + half * (dtype(2.0) * n_theta - previous.n_theta)
        dep_lnps = dep_lnps + half * (dtype(2.0) * n_lnps - previous.n_lnps)

    trial_vor, trial_div = dg.t_vordiv_from_wind(tape, model.vector, arr_u, arr_v)
    theta_grid_off, theta_coeff_off = theta_analysis_offsets(model, ref)
    stacked_an = v_concatenate([dep_theta - theta_grid_off, dep_qv], axis=0)
    limit = max(1, int(getattr(model, "spectral_chunk", 6)))
    if stacked_an.val.shape[0] <= limit:
        analysed = dg.t_project(tape, t, dg.t_forward(tape, t, stacked_an))
    else:
        pieces = [
            dg.t_project(tape, t, dg.t_forward(tape, t, stacked_an[s0 : s0 + limit]))
            for s0 in range(0, stacked_an.val.shape[0], limit)
        ]
        analysed = v_concatenate(pieces, axis=0)
    nlev = int(model.nlev)

    # Restore theta (0, 0) offset
    th_spec_val = analysed.val[:nlev].copy()
    th_spec_val[:, 0, 0] += theta_coeff_off
    th_spec = tape.var(th_spec_val, requires_grad=True)
    def _bwd_th_off():
        if th_spec.grad is not None:
            g_an = cp.zeros_like(analysed.val)
            g_an[:nlev] = th_spec.grad
            analysed.acc_grad(g_an)
    tape.record("restore_theta_offsets", _bwd_th_off)
    qv_spec = analysed[nlev:]

    lnps_anom_spec = dg.t_project(tape, t, dg.t_forward(tape, t, dep_lnps))
    trial_lnps = _lnps_from_anomaly_ad(tape, t, lnps_anom_spec)

    # Semi-implicit Helmholtz solve
    adv_div, adv_th, adv_lnps = dg.t_semi_implicit_solve_shifted(
        tape, model.semi_implicit, trial_div, th_spec, trial_lnps, t, model.vertical, alpha * dt
    )

    # Tracer mass fixer
    ps_after = v_exp(dg.t_inverse(tape, t, adv_lnps))
    dp_after = dg.vertical_pressure_ad(model.vertical, ps_after, t.backend)["dp"]
    before_tr = {name: atm[name] for name in GRID_TRACERS}
    fixed_tracers = fix_tracer_mass_ad(
        tape, advected_tracers, before_tr, g["dp"], dp_after, xi, phi, zk,
        t, tables, scheme=opts.tracer_fixer, ad_precision=ad_precision,
    )

    out_atm: dict[str, Var] = {
        "vorticity": trial_vor,
        "divergence": adv_div,
        "theta": adv_th,
        "log_surface_pressure": adv_lnps,
        "qv": qv_spec,
        **fixed_tracers,
    }

    # Spectral horizontal diffusion
    if model.diffusion is not None:
        out_atm["vorticity"] = dg.t_diffusion_apply(tape, model.diffusion, out_atm["vorticity"], t, dt, background=model.diffusion.background_acts_on("vorticity"))
        out_atm["divergence"] = dg.t_diffusion_apply(tape, model.diffusion, out_atm["divergence"], t, dt, strength=model.divergence_diffusion_strength, background=model.diffusion.background_acts_on("divergence"))
        out_atm["theta"] = dg.t_diffusion_apply(tape, model.diffusion, out_atm["theta"], t, dt, background=model.diffusion.background_acts_on("theta"))
        if model.pressure_diffusion_strength > 0.0:
            out_atm["log_surface_pressure"] = dg.t_diffusion_apply(tape, model.diffusion, out_atm["log_surface_pressure"], t, dt, strength=model.pressure_diffusion_strength, background=model.diffusion.background_acts_on("log_surface_pressure"))
        out_atm["qv"] = dg.t_diffusion_apply(tape, model.diffusion, out_atm["qv"], t, dt, strength=model.water_diffusion_strength, background=model.diffusion.background_acts_on("qv"))

    new_hist = AdTrajectoryHistory(
        u_prev=g["u"], v_prev=g["v"], s_prev=level_rate,
        n_u=n_u, n_v=n_v, n_theta=n_theta, n_lnps=n_lnps,
    )
    return out_atm, new_hist
