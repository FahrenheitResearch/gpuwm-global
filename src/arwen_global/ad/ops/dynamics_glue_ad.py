# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Adjoints of the dynamics glue of one step: spectral transforms, the semi-implicit solve,
diffusion, positivity repair and the mass fixer.
"""
from __future__ import annotations

import math
from typing import Any

import cupy as cp
import numpy as np

from ..autograd import (
    RecordingTape,
    Var,
    _unwrap,
    v_add,
    v_clip,
    v_concatenate,
    v_cos,
    v_cumsum,
    v_div,
    v_exp,
    v_log,
    v_maximum,
    v_minimum,
    v_mul,
    v_pow,
    v_set_slice,
    v_sin,
    v_sqrt,
    v_stack,
    v_sub,
    v_sum,
    v_where,
)
from . import spectral_ad as sad
from arwen_global.constants import (
    CONDENSATE_SPECIES,
    DRY_AIR_GAS_CONSTANT,
    GRAVITY_M_S2,
    GRID_TRACERS,
    KAPPA,
    REFERENCE_PRESSURE_PA,
)
from arwen_global.core.column_borrow import borrow_from_neighbours
from arwen_global.lnps_reference import LNPS_REFERENCE, lnps_from_anomaly_coefficients
from arwen_global.semilag.step import theta_analysis_offsets
from arwen_global.semilag.trajectory import _geometry as _sl_geometry
from arwen_global.semilag.vectors import _arrival_trigonometry
from arwen_global.water import (
    OCEAN_EXCHANGE_NAME,
    SOIL_LAYER_THICKNESS_M,
    exchange_columns,
)


# ---------------------------------------------------------------------------
# 1. Spectral & Linear-Op Var Wrappers (Phase 2)
# ---------------------------------------------------------------------------
def t_forward(tape: RecordingTape, transform, field: Var) -> Var:
    res = transform.forward(field.val)
    if not field.requires_grad:
        return Var(res)
    out = tape.var(res, requires_grad=True)
    def _bwd():
        if out.grad is not None:
            field.acc_grad(sad.forward_adj(transform, out.grad))
    tape.record("transform.forward", _bwd)
    return out


def t_inverse(tape: RecordingTape, transform, coeff: Var) -> Var:
    res = transform.inverse(coeff.val)
    if not coeff.requires_grad:
        return Var(res)
    out = tape.var(res, requires_grad=True)
    def _bwd():
        if out.grad is not None:
            coeff.acc_grad(sad.inverse_adj(transform, out.grad))
    tape.record("transform.inverse", _bwd)
    return out


def t_project(tape: RecordingTape, transform, coeff: Var) -> Var:
    res = transform.project(coeff.val)
    if not coeff.requires_grad:
        return Var(res)
    out = tape.var(res, requires_grad=True)
    def _bwd():
        if out.grad is not None:
            coeff.acc_grad(sad.project_adj(transform, out.grad))
    tape.record("transform.project", _bwd)
    return out


def t_gradient(tape: RecordingTape, transform, coeff: Var) -> tuple[Var, Var]:
    east_v, north_v = transform.gradient(coeff.val)
    if not coeff.requires_grad:
        return Var(east_v), Var(north_v)
    e_out = tape.var(east_v, requires_grad=True)
    n_out = tape.var(north_v, requires_grad=True)
    def _bwd():
        if e_out.grad is None and n_out.grad is None:
            return
        eb = e_out.zero_grad()
        nb = n_out.zero_grad()
        coeff.acc_grad(sad.gradient_adj(transform, eb, nb))
    tape.record("transform.gradient", _bwd)
    return e_out, n_out


def t_wind_from_vordiv(tape: RecordingTape, vec_op, vor: Var, div: Var) -> tuple[Var, Var]:
    u_v, v_v = vec_op.wind_from_vordiv(vor.val, div.val)
    if not (vor.requires_grad or div.requires_grad):
        return Var(u_v), Var(v_v)
    u_out = tape.var(u_v, requires_grad=True)
    v_out = tape.var(v_v, requires_grad=True)
    def _bwd():
        if u_out.grad is None and v_out.grad is None:
            return
        zb, db = sad.wind_from_vordiv_adj(vec_op, u_out.zero_grad(), v_out.zero_grad())
        if vor.requires_grad:
            vor.acc_grad(zb)
        if div.requires_grad:
            div.acc_grad(db)
    tape.record("vector.wind_from_vordiv", _bwd)
    return u_out, v_out


def t_vordiv_from_wind(tape: RecordingTape, vec_op, u: Var, v: Var) -> tuple[Var, Var]:
    vor_v, div_v = vec_op.vordiv_from_wind(u.val, v.val)
    if not (u.requires_grad or v.requires_grad):
        return Var(vor_v), Var(div_v)
    vor_out = tape.var(vor_v, requires_grad=True)
    div_out = tape.var(div_v, requires_grad=True)
    def _bwd():
        if vor_out.grad is None and div_out.grad is None:
            return
        ub, vb = sad.vordiv_from_wind_adj(vec_op, vor_out.zero_grad(), div_out.zero_grad())
        if u.requires_grad:
            u.acc_grad(ub)
        if v.requires_grad:
            v.acc_grad(vb)
    tape.record("vector.vordiv_from_wind", _bwd)
    return vor_out, div_out


def t_divergence_from_wind(tape: RecordingTape, vec_op, u: Var, v: Var) -> Var:
    """Differentiable version of divergence_from_fourier(fourier_waist(stack([u, v])))."""
    t = vec_op.transform
    waist = t.fourier_waist(cp.stack([u.val, v.val], axis=0))
    div_v = vec_op.divergence_from_fourier(waist)
    if not (u.requires_grad or v.requires_grad):
        return Var(div_v)
    div_out = tape.var(div_v, requires_grad=True)
    def _bwd():
        if div_out.grad is None:
            return
        zb = cp.zeros_like(div_out.grad)
        ub, vb = sad.vordiv_from_wind_adj(vec_op, zb, div_out.grad)
        if u.requires_grad:
            u.acc_grad(ub)
        if v.requires_grad:
            v.acc_grad(vb)
    tape.record("vector.divergence_from_wind", _bwd)
    return div_out


def t_diffusion_apply(tape: RecordingTape, diffusion, coeff: Var, transform, dt_s: float, *, strength: float = 1.0, background: bool = True) -> Var:
    res = diffusion.apply(coeff.val, transform, dt_s, strength=strength, background=background)
    if not coeff.requires_grad:
        return Var(res)
    out = tape.var(res, requires_grad=True)
    def _bwd():
        if out.grad is not None:
            coeff.acc_grad(sad.diffusion_adj(diffusion, out.grad, transform, dt_s, strength=strength, background=background))
    tape.record("diffusion.apply", _bwd)
    return out


def t_semi_implicit_solve_shifted(
    tape: RecordingTape, si, div: Var, theta: Var, lnps: Var, transform, vertical, tau_s: float
) -> tuple[Var, Var, Var]:
    from arwen_global.state import MoistHybridState
    zeros_tr = cp.zeros((vertical.nlev, *transform.grid.shape), dtype=transform.backend.float_dtype)
    dummy = MoistHybridState(
        vorticity=div.val, divergence=div.val, theta=theta.val, log_surface_pressure=lnps.val, qv=theta.val,
        qc=zeros_tr, qr=zeros_tr, qi=zeros_tr, qs=zeros_tr, qg=zeros_tr,
        nc=zeros_tr, nr=zeros_tr, ni=zeros_tr, ns=zeros_tr, ng=zeros_tr,
    )
    solved = si.solve_shifted(dummy, transform, vertical, tau_s)
    if not (div.requires_grad or theta.requires_grad or lnps.requires_grad):
        return Var(solved.divergence), Var(solved.theta), Var(solved.log_surface_pressure)
    d_out = tape.var(solved.divergence, requires_grad=True)
    th_out = tape.var(solved.theta, requires_grad=True)
    lp_out = tape.var(solved.log_surface_pressure, requires_grad=True)
    def _bwd():
        if d_out.grad is None and th_out.grad is None and lp_out.grad is None:
            return
        db, thb, lpb = sad.semi_implicit_solve_shifted_adj(
            si, d_out.zero_grad(), th_out.zero_grad(), lp_out.zero_grad(), transform, vertical, tau_s
        )
        if div.requires_grad:
            div.acc_grad(db)
        if theta.requires_grad:
            theta.acc_grad(thb)
        if lnps.requires_grad:
            lnps.acc_grad(lpb)
    tape.record("semi_implicit.solve_shifted", _bwd)
    return d_out, th_out, lp_out


def t_borrow_from_neighbours(tape: RecordingTape, mass: Var) -> tuple[Var, Var]:
    m_in = mass.val.copy()
    m_out_val = mass.val.copy()
    moved_val = borrow_from_neighbours(cp, m_out_val)
    if not mass.requires_grad:
        return Var(m_out_val), Var(moved_val)
    m_out = tape.var(m_out_val, requires_grad=True)
    mv_out = tape.var(moved_val, requires_grad=True)
    def _bwd():
        if m_out.grad is None and mv_out.grad is None:
            return
        mb = sad.borrow_from_neighbours_adj(m_in, m_out.zero_grad(), mv_out.zero_grad())
        mass.acc_grad(mb)
    tape.record("core.borrow_from_neighbours", _bwd)
    return m_out, mv_out


def t_einsum_ij_jnm(tape: RecordingTape, mat: cp.ndarray, x: Var) -> Var:
    res = cp.einsum("ij,jnm->inm", mat, x.val)
    if not x.requires_grad:
        return Var(res)
    out = tape.var(res, requires_grad=True)
    def _bwd():
        if out.grad is not None:
            x.acc_grad(cp.einsum("ij,inm->jnm", mat, out.grad))
    tape.record("einsum_ij_jnm", _bwd)
    return out


# ---------------------------------------------------------------------------
# 2. Vertical Pressure, Hydrostatic Geopotential, Continuity & Pressure Velocity
# ---------------------------------------------------------------------------
def vertical_pressure_ad(vertical, ps: Var, backend) -> dict[str, Var]:
    a, b = vertical.device_arrays(backend)
    p_half = a[:, None, None] + b[:, None, None] * ps[None]
    dp = p_half[1:] - p_half[:-1]
    p_full = v_sqrt(p_half[:-1] * p_half[1:])
    ln_ratio = v_log(p_half[1:] / p_half[:-1])
    return {"p_half": p_half, "p_full": p_full, "dp": dp, "ln_ratio": ln_ratio}


def hydrostatic_geopotential_ad(
    vertical, tv: Var, surface_geopotential: cp.ndarray, p_half: Var, p_full: Var, ln_ratio: Var,
    *, gas_constant: float = DRY_AIR_GAS_CONSTANT,
) -> Var:
    dtype = tv.val.dtype
    R = dtype.type(gas_constant)
    ln_full = v_log(p_full)
    grad_mid = (tv[2:] - tv[:-2]) / (ln_full[2:] - ln_full[:-2])
    grad_top = ((tv[1] - tv[0]) / (ln_full[1] - ln_full[0]))[None]
    grad_bot = ((tv[-1] - tv[-2]) / (ln_full[-1] - ln_full[-2]))[None]
    gradient = v_concatenate([grad_top, grad_mid, grad_bot], axis=0)
    half = dtype.type(0.5) * ln_ratio
    half_thick = R * (tv * half + gradient * (half * half * dtype.type(0.5)))

    # Exact match to dynamics.py::_hydrostatic_geopotential (lines 772-794)
    thickness = R * tv * ln_ratio
    below = v_cumsum(thickness[1:][::-1], axis=0)[::-1]
    lower_phi = v_concatenate([below, cp.zeros_like(thickness.val[:1])], axis=0) + surface_geopotential
    return lower_phi + half_thick


def mass_flux_and_omega_ad(tape: RecordingTape, model, dp: Var, u: Var, v: Var) -> tuple[Var, Var, Var]:
    t = model.transform
    backend = t.backend
    div_spec = t_divergence_from_wind(tape, model.vector, dp * u, dp * v)
    div_mass = t_inverse(tape, t, div_spec)
    ps_t = -v_sum(div_mass, axis=0)
    delta_b = backend.asarray(model.vertical.delta_b, dtype=backend.float_dtype)
    dp_t = delta_b[:, None, None] * ps_t[None]
    # omega[0] = 0, omega[1:-1] = -cumsum(dp_t + div_mass, axis=0)[:-1], omega[-1] = 0
    cs = -v_cumsum(dp_t + div_mass, axis=0)
    z_plane = cp.zeros((1, *div_mass.shape[-2:]), dtype=backend.float_dtype)
    omega_half = v_concatenate([z_plane, cs[:-1], z_plane], axis=0)
    return div_mass, ps_t, omega_half


def pressure_velocity_ad(vertical, mass_flux_half: Var, ps_t: Var, ps: Var, u: Var, v: Var, dlnps_east: Var, dlnps_north: Var, backend) -> Var:
    b = backend.asarray(vertical.b_half, dtype=backend.float_dtype)
    adv = u * dlnps_east[None] + v * dlnps_north[None]
    half_top = adv[0:1]
    half_mid = backend.float_dtype(0.5) * (adv[:-1] + adv[1:])
    half_bot = adv[-1:]
    half = v_concatenate([half_top, half_mid, half_bot], axis=0)
    return (half * ps[None] + ps_t[None]) * b[:, None, None] + mass_flux_half


def level_rate_from_mass_flux_ad(omega_half: Var, p_full: Var) -> Var:
    dtype = p_full.val.dtype
    nlev = int(p_full.shape[0])
    distance = p_full[1:] - p_full[:-1]
    s_interior = omega_half[1:nlev] / distance
    z_plane = cp.zeros((1, *p_full.shape[-2:]), dtype=dtype)
    s_half = v_concatenate([z_plane, s_interior, z_plane], axis=0)
    return dtype.type(0.5) * (s_half[:nlev] + s_half[1:nlev + 1])


# ---------------------------------------------------------------------------
# 3. Semi-Lagrangian Vector & Tendency Glue
# ---------------------------------------------------------------------------
def cartesian_wind_ad(u: Var, v: Var, tables) -> tuple[Var, Var, Var]:
    nlev = int(u.shape[0])
    sph, cph, sla, cla = _sl_geometry(tables, nlev, xp=tables.xp, dtype=tables.dtype)
    vx = -u * sla - v * sph * cla
    vy = u * cla - v * sph * sla
    vz = v * cph + cp.zeros_like(u.val)
    return vx, vy, vz


def transport_to_arrival_ad(vx: Var, vy: Var, vz: Var, xi: Var, phi: Var, tables) -> tuple[Var, Var]:
    dtype = np.dtype(tables.dtype)
    sph, cph, sla, cla = _arrival_trigonometry(tables, xp=tables.xp, dtype=dtype)
    lam = xi * dtype.type(tables.dlam)
    sd, cd = v_sin(lam), v_cos(lam)
    spd, cpd = v_sin(phi), v_cos(phi)
    px, py, pz = cpd * cd, cpd * sd, spd
    qx, qy, qz = cph * cla, cph * sla, sph
    dot = px * qx + py * qy + pz * qz
    den = v_maximum(dtype.type(1.0) + dot, dtype.type(1.0e-6))
    sx, sy, sz = px + qx, py + qy, pz + qz
    sv = (sx * vx + sy * vy + sz * vz) / den
    pv = dtype.type(2.0) * (px * vx + py * vy + pz * vz)
    wx = vx - sv * sx + pv * qx
    wy = vy - sv * sy + pv * qy
    wz = vz - sv * sz + pv * qz
    u = -wx * sla + wy * cla
    v = -wx * sph * cla - wy * sph * sla + wz * cph
    return u, v


def advective_tendencies_ad(tape: RecordingTape, model, atm_vars: dict[str, Var], g_vars: dict[str, Var], ps_t: Var, reference) -> dict[str, Var]:
    t = model.transform
    backend = t.backend
    operator = reference.operator
    b_matrix, c_matrix, _structure = operator.device_matrices(backend)
    weight = backend.float_dtype(model.semi_implicit.divergence_weight)

    x_spec = v_concatenate([atm_vars["theta"], atm_vars["log_surface_pressure"][None]], axis=0)
    phi_l = t_project(tape, t, t_einsum_ij_jnm(tape, b_matrix, x_spec) * weight)
    x_t = t_project(tape, t, t_einsum_ij_jnm(tape, c_matrix, atm_vars["divergence"]) * weight)
    x_t_grid = t_inverse(tape, t, x_t)
    l_theta = x_t_grid[:-1]
    l_lnps = x_t_grid[-1]

    geop_spec = t_project(tape, t, t_forward(tape, t, g_vars["geopotential"]))
    east, north = t_gradient(tape, t, v_stack([geop_spec, phi_l], axis=0))
    l_u = -east[1]
    l_v = -north[1]
    grad_phi_east = east[0]
    grad_phi_north = north[0]

    grad_lnps_east, grad_lnps_north = t_gradient(tape, t, atm_vars["log_surface_pressure"])
    b_upper = model._b_upper[:, None, None]
    b_lower = model._b_lower[:, None, None]
    p_half = g_vars["p_half"]
    factor = backend.float_dtype(0.5) * (b_upper / p_half[:-1] + b_lower / p_half[1:]) * g_vars["ps"][None]
    force = backend.float_dtype(model.gas_constant) * g_vars["virtual_temperature"] * factor

    a_u = model.coriolis * g_vars["v"] - grad_phi_east - force * grad_lnps_east
    a_v = -model.coriolis * g_vars["u"] - grad_phi_north - force * grad_lnps_north
    a_lnps = ps_t / g_vars["ps"] + g_vars["u"][-1] * grad_lnps_east + g_vars["v"][-1] * grad_lnps_north
    return {
        "a_u": a_u, "a_v": a_v, "a_lnps": a_lnps,
        "l_u": l_u, "l_v": l_v, "l_theta": l_theta, "l_lnps": l_lnps,
    }


# ---------------------------------------------------------------------------
# 4. Positivity Repair, Mass Fixer, Total Water Fixer
# ---------------------------------------------------------------------------
def fill_column_holes_ad(tape: RecordingTape, q: Var, dp: Var) -> Var:
    dtype = q.val.dtype
    weighted = q * dp
    mass, _moved = t_borrow_from_neighbours(tape, weighted)
    touched = mass.val != weighted.val
    safe_dp = v_where(touched, dp, dtype.type(1.0))
    q_local = v_where(touched, mass / safe_dp, q)
    remaining = v_sum(v_minimum(mass, dtype.type(0.0)), axis=0)
    positive = v_sum(v_maximum(mass, dtype.type(0.0)), axis=0)
    fillable = (positive.val > 0.0) & (positive.val + remaining.val > 0.0)
    safe_pos = v_where(fillable, positive, dtype.type(1.0))
    scale = v_where(fillable, (positive + remaining) / safe_pos, dtype.type(1.0))
    return v_maximum(q_local, dtype.type(0.0)) * scale[None]


def global_mean_ad(grid, field: Var) -> Var:
    """Exact differentiable counterpart of GaussianGrid.global_mean(field) in float64."""
    w_lat = cp.asarray(grid.quadrature_weights / 2.0, dtype=cp.float64)
    zonal = v_sum(field.astype(cp.float64), axis=-1) / np.float64(grid.nlon)
    return v_sum(zonal * w_lat, axis=-1)


def repair_positivity_ad(tape: RecordingTape, model, atm_vars: dict[str, Var]) -> tuple[dict[str, Var], Var]:
    """Exact differentiable positivity repair matching dynamics._repair_positivity."""
    out = dict(atm_vars)
    dtype = model.transform.backend.float_dtype
    for name in GRID_TRACERS:
        out[name] = v_maximum(out[name], dtype(0.0))
    if not model.positivity_repair:
        return out, Var(cp.asarray(0.0, dtype=cp.float64))
    t = model.transform
    ps = v_exp(t_inverse(tape, t, out["log_surface_pressure"]))
    p_blk = vertical_pressure_ad(model.vertical, ps, t.backend)
    qv_grid = t_inverse(tape, t, out["qv"])
    filled = fill_column_holes_ad(tape, qv_grid, p_blk["dp"])
    out["qv"] = t_project(tape, t, t_forward(tape, t, filled))
    # Compute global-mean atmospheric water (used if mass_fixer_target == 'dry')
    cond = out["qc"] + out["qr"] + out["qi"] + out["qs"] + out["qg"]
    col_water = v_sum((filled + cond).astype(cp.float64) * p_blk["dp"].astype(cp.float64) / np.float64(GRAVITY_M_S2), axis=0)
    atm_water_mean = global_mean_ad(t.grid, col_water)
    return out, atm_water_mean


def fix_mass_ad(tape: RecordingTape, model, atm_vars: dict[str, Var], water_kg_m2: Var | None = None) -> dict[str, Var]:
    """Exact differentiable mass fixer matching dynamics._fix_mass."""
    if not model.mass_fixer:
        return dict(atm_vars)
    t = model.transform
    dtype = t.backend.float_dtype
    logps = t_inverse(tape, t, atm_vars["log_surface_pressure"])
    ps64 = v_exp(logps.astype(cp.float64))
    current = global_mean_ad(t.grid, ps64)
    target = np.float64(model._target_mass_pa)
    if model.mass_fixer_target != "dry":
        correction = v_log(target / current)
    elif water_kg_m2 is not None:
        correction = v_log((target + np.float64(GRAVITY_M_S2) * water_kg_m2) / current)
    else:
        raise NotImplementedError("dry mass fixer without water_kg_m2")
    # add_grid_constant adds correction * sqrt(4*pi) to (0, 0) spectral mode
    c00_delta = (correction * np.float64(math.sqrt(4.0 * math.pi))).astype(dtype)
    lp = atm_vars["log_surface_pressure"]
    # Add real scalar c00_delta to lp[0, 0]
    new_lp_val = lp.val.copy()
    new_lp_val[0, 0] += c00_delta.val
    if lp.requires_grad or c00_delta.requires_grad:
        new_lp = tape.var(new_lp_val, requires_grad=True)
        def _bwd():
            if new_lp.grad is None:
                return
            if lp.requires_grad:
                lp.acc_grad(new_lp.grad)
            if c00_delta.requires_grad:
                c00_delta.acc_grad(new_lp.grad[0, 0].real)
        tape.record("add_grid_constant", _bwd)
    else:
        new_lp = Var(new_lp_val)
    out = dict(atm_vars)
    out["log_surface_pressure"] = new_lp
    return out
