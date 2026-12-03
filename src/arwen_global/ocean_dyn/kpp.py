"""The K-profile parameterisation (Large, McWilliams and Doney 1994,
Rev. Geophys. 32, 363; "LMD94") with its interior scheme.

* Boundary-layer depth h: the shallowest depth at which the bulk Richardson
  number Ri_b(d) = (B_r - B(d)) d / (|V_r - V(d)|^2 + V_t^2(d)) reaches
  Ri_c = 0.3, interpolated between level centres; the reference is the top
  cell; V_t^2 the unresolved-shear term (LMD94 eq. 23, C_v = 1.6,
  beta_T = -0.2); in stabilising forcing h is limited by the Ekman depth
  0.7 u*/f and the Monin-Obukhov length.
* Inside h: K_x(sigma) = h w_x(sigma) G(sigma), the turbulent velocity
  scales w_m, w_s from the stability functions phi_m, phi_s (LMD94 B1-B2),
  sigma capped at epsilon = 0.1 in unstable forcing, and G a cubic with
  G(0) = 0, G'(0) = 1 matched in value to the interior diffusivity at h
  (the derivative match is dropped, a common simplification, stated).
* Non-local flux of heat and salt in unstable forcing: C_s G0(sigma) times
  the surface flux, C_s = C* kappa (c_s kappa epsilon)^(1/3) and
  G0 = sigma (1 - sigma)^2.
* Interior: shear mixing nu = nu0 (1 - (Ri/Ri0)^2)^3 (Ri0 = 0.7, nu0 =
  5e-3 m2 s-1), convection 0.1 m2 s-1 where N^2 < 0, background
  diffusivity 1e-5 m2 s-1 (1e-6 within 2 deg of the equator) and viscosity
  1e-4 m2 s-1.

Stage 2 (opt-in, ``mixing_stage2=True``, experimental; written from the
papers named here, not from any model's source):
* **Langmuir turbulence** (Van Roekel et al. 2012, JGR 117; Li et al. 2016,
  Ocean Modelling 103, 145-160): enhancement factor
  E(La_t) = sqrt(1 + (3.1 La_t)^-2 + (5.4 La_t)^-4) multiplying KPP turbulent
  velocity scale w_s and unresolved shear V_t^2 (damped smoothly under sea ice).
* **Internal-tide abyssal mixing** (St. Laurent, Simmons & Jayne 2002, GRL 29,
  2106): bottom-intensified kappa_tide = Gamma * q * E(x, y) * F(z) / (rho0 N^2)
  from subgrid topographic roughness h_rough^2 with vertical structure
  F(z) = exp(-(H - z)/zeta) / (zeta (1 - exp(-H/zeta))), integral(F dz) = 1.
* **Double diffusion** (LMD94 Sec. 4.1, Eqs. 31-33): salt fingering
  (1 < R_rho < R_rho0 = 2.55, mixes salt faster than heat) and diffusive
  convection (0 < R_rho < 1, Arctic halocline, mixes heat faster than salt),
  returning distinct scalar diffusivities ``kappa_t`` and ``kappa_s``.
"""
from __future__ import annotations

from .grid import GRAVITY, RHO0

VK = 0.4
RIC = 0.3
EPS = 0.1
CV = 1.6
BETA_T = -0.2
ZETA_M, A_M, C_M = -0.2, 1.26, 8.38
ZETA_S, A_S, C_S = -1.0, -28.86, 98.96
CSTAR = 10.0
NU0 = 5.0e-3
RI0 = 0.7
KAPPA_CONV = 0.1
KAPPA_BG = 1.0e-5
KAPPA_BG_EQ = 1.0e-6
NU_BG = 1.0e-4
USTAR_MIN = 1.0e-5
#: C_s = C* kappa (c_s kappa eps)^(1/3) (LMD94 eq. 20).
CS_NONLOCAL = CSTAR * VK * (C_S * VK * EPS) ** (1.0 / 3.0)
#: V_t^2 prefactor: C_v sqrt(-beta_T) / (Ri_c kappa^2) (c_s eps)^(-1/2).
VT_COEFF = CV * (-BETA_T) ** 0.5 / (RIC * VK * VK) * (C_S * EPS) ** -0.5

# Stage-2 CVMix constants
#: St. Laurent et al. (2002) mixing efficiency Gamma, local dissipation q, decay scale zeta.
TIDE_GAMMA = 0.2
TIDE_Q_LOCAL = 1.0 / 3.0
TIDE_DECAY_M = 500.0
TIDE_K_H = 1.0 / 12500.0       # topographic horizontal wavenumber scale (m-1)
TIDE_U_RMS = 0.05              # barotropic tidal velocity scale (m s-1)
TIDE_KAPPA_MAX = 5.0e-3        # m2 s-1 cap
#: LMD94 / CVMix double diffusion constants.
DD_R_RHO0 = 2.55               # salt-fingering cutoff (CVMix/Danabasoglu et al. 2006)
DD_NU_F = 1.0e-4               # m2 s-1 max salt-fingering diffusivity
DD_NU_MOL = 1.5e-6             # m2 s-1 molecular viscosity for diffusive convection
#: Langmuir turbulence enhancement cap.
LANGMUIR_ENH_MAX = 4.0


def _cbrt(x, xp):
    return xp.sign(x) * xp.abs(x) ** (1.0 / 3.0)


def velocity_scales(sigma_h, ustar, bflux, xp):
    """``(w_m, w_s)`` at depth sigma*h (m) for friction velocity ``ustar``
    and surface buoyancy input ``bflux`` (m2 s-3, > 0 stabilising)."""
    u3 = ustar ** 3
    # zeta = d / L = d kappa B / u*^3, written so u* -> 0 stays finite.
    kb = VK * sigma_h * bflux
    us = xp.maximum(ustar, USTAR_MIN)
    zeta = kb / (us ** 3)
    stable = zeta >= 0.0
    ws_stable = VK * ustar / (1.0 + 5.0 * xp.where(stable, zeta, 0.0))
    ws_mid = VK * ustar * xp.sqrt(xp.maximum(1.0 - 16.0 * zeta, 1.0))
    ws_conv = VK * _cbrt(A_S * u3 - C_S * kb, xp)
    w_s = xp.where(stable, ws_stable, xp.where(zeta > ZETA_S, ws_mid, ws_conv))
    wm_mid = VK * ustar * xp.maximum(1.0 - 16.0 * zeta, 1.0) ** 0.25
    wm_conv = VK * _cbrt(A_M * u3 - C_M * kb, xp)
    w_m = xp.where(stable, ws_stable, xp.where(zeta > ZETA_M, wm_mid, wm_conv))
    return xp.maximum(w_m, 1.0e-10), xp.maximum(w_s, 1.0e-10)


def langmuir_enhancement(ustar, u_stokes=None, ice_frac=None, xp=None):
    """Van Roekel et al. (2012) / Li et al. (2016) Langmuir enhancement factor E(La_t).

    ``E(La_t) = sqrt(1 + (3.1 La_t)^-2 + (5.4 La_t)^-4)`` where
    ``La_t = sqrt(u* / u_s)``.  When ``u_stokes`` is omitted, uses the
    fully-developed Pierson-Moskowitz sea-state scaling ``u_s = 11.1 u*``
    (giving open-ocean ``La_t ~ 0.30``, ``E ~ 1.31``), damped linearly by
    ``(1 - ice_frac)`` under sea ice so ``E -> 1.0`` under 100% pack ice.
    """
    us = xp.maximum(ustar, USTAR_MIN)
    if u_stokes is None:
        # Fully-developed wind-wave scaling: u_s ~ 0.016 U_10, u* ~ sqrt(rho_a/rho_w C_d) U_10 ~ 1.44e-3 U_10
        # => u_s / u* ~ 11.1 => La_t = sqrt(u* / u_s) ~ 0.30
        stokes = 11.1 * ustar
    else:
        stokes = xp.maximum(u_stokes, 0.0)
    if ice_frac is not None:
        stokes = stokes * xp.clip(1.0 - ice_frac, 0.0, 1.0)
    has_waves = (stokes > 1.0e-8) & (ustar > USTAR_MIN)
    la_t = xp.where(has_waves, xp.sqrt(us / xp.maximum(stokes, 1.0e-12)), 1.0e6)
    la_safe = xp.maximum(la_t, 0.12)
    enh = xp.sqrt(1.0 + (3.1 * la_safe) ** -2 + (5.4 * la_safe) ** -4)
    enh = xp.where(has_waves, xp.minimum(enh, LANGMUIR_ENH_MAX), 1.0)
    return enh


def internal_tide_mixing(n2, depth_w, H_col, h_rough_m, wet_t, xp):
    """St. Laurent, Simmons & Jayne (2002, GRL 29, 2106) abyssal internal-tide mixing.

    ``kappa_tide(z) = Gamma * q * E(x, y) * F(z) / (rho0 * max(N^2, 1e-8))``
    with bottom-intensified vertical structure
    ``F(z) = exp(-(H - z)/zeta) / (zeta (1 - exp(-H/zeta)))`` (normalised so
    ``int_0^H F(z) dz = 1``) and energy flux
    ``E(x, y) = 0.5 * rho0 * N_b * k_h * h_rough^2 * u_tide^2``.
    """
    # Bottom stratification N_b from deepest stratified interface per column
    n2_pos = xp.maximum(xp.where(wet_t, n2, 0.0), 0.0)
    n_b = xp.sqrt(xp.maximum(n2_pos.max(axis=0), 1.0e-7))  # conservative floor 3e-4 s-1
    h_r = xp.maximum(h_rough_m, 0.0)
    # Energy conversion rate E(x, y) (W m-2)
    E_xy = 0.5 * RHO0 * n_b * TIDE_K_H * (h_r * h_r) * (TIDE_U_RMS * TIDE_U_RMS)
    H_safe = xp.maximum(H_col, 1.0)
    denom = TIDE_DECAY_M * xp.maximum(1.0 - xp.exp(-H_safe / TIDE_DECAY_M), 1.0e-12)
    dist_bot = xp.maximum(H_col[None] - depth_w, 0.0)
    F_z = xp.exp(-dist_bot / TIDE_DECAY_M) / denom[None]
    n2_safe = xp.maximum(n2, 1.0e-8)
    kappa_tide = (TIDE_GAMMA * TIDE_Q_LOCAL * E_xy[None] * F_z) / (RHO0 * n2_safe)
    kappa_tide = xp.where(wet_t & (h_r[None] > 0.0), xp.clip(kappa_tide, 0.0, TIDE_KAPPA_MAX), 0.0)
    return kappa_tide


def double_diffusion(theta, salt, drho_dt, drho_ds, h, xp):
    """LMD94 Section 4.1 (Eqs. 31-33) double-diffusive scalar diffusivities
    ``(kappa_dd_t, kappa_dd_s)`` at interfaces below each level.

    * Salt fingering (dT/dz > 0, dS/dz > 0, 1 < R_rho < R_rho0):
      kappa_dd_s = nu_f * (1 - ((R_rho - 1)/(R_rho0 - 1))^2)^3, kappa_dd_t = 0.7 kappa_dd_s.
    * Diffusive convection (dT/dz < 0, dS/dz < 0, 0 < R_rho < 1, e.g. Arctic halocline):
      kappa_dd_t = nu_mol * 0.909 * exp(4.6 exp(-0.54 (R_rho^-1 - 1))),
      kappa_dd_s = kappa_dd_t * (0.15 R_rho if R_rho < 0.5 else (1.85 - 0.85/R_rho) R_rho).
    """
    below_h = xp.zeros_like(h)
    below_h[:-1] = h[1:]
    ok = (h > 0.0) & (below_h > 0.0)
    # Note: z increases downward, so dT/dz_up = (T[k] - T[k+1]) / delta has the sign of dT/d(height)
    dT = xp.zeros_like(theta)
    dS = xp.zeros_like(salt)
    dT[:-1] = theta[:-1] - theta[1:]
    dS[:-1] = salt[:-1] - salt[1:]

    alpha = -0.5 * (drho_dt + xp.concatenate([drho_dt[1:], drho_dt[-1:]])) / RHO0
    beta = 0.5 * (drho_ds + xp.concatenate([drho_ds[1:], drho_ds[-1:]])) / RHO0
    alpha = xp.maximum(alpha, 1.0e-7)
    beta = xp.maximum(beta, 1.0e-7)

    a_dT = alpha * dT
    b_dS = beta * dS

    # Salt fingering: warm, salty above cold, fresh (dT > 0, dS > 0, statically stable => a_dT > b_dS > 0)
    sf_cond = ok & (dT > 0.0) & (dS > 0.0) & (a_dT > b_dS)
    r_sf = xp.where(sf_cond, a_dT / xp.maximum(b_dS, 1.0e-30), DD_R_RHO0 + 1.0)
    sf_active = sf_cond & (r_sf > 1.0) & (r_sf < DD_R_RHO0)
    sf_frac = xp.clip((r_sf - 1.0) / (DD_R_RHO0 - 1.0), 0.0, 1.0)
    k_sf_s = xp.where(sf_active, DD_NU_F * (1.0 - sf_frac * sf_frac) ** 3, 0.0)
    k_sf_t = 0.7 * k_sf_s

    # Diffusive convection: cold, fresh above warm, salty (dT < 0, dS < 0, statically stable => b_dS < a_dT < 0)
    dc_cond = ok & (dT < 0.0) & (dS < 0.0) & (b_dS < a_dT)
    # R_rho = (alpha dT) / (beta dS) in (0, 1)
    r_dc = xp.where(dc_cond, a_dT / xp.minimum(b_dS, -1.0e-30), 0.0)
    dc_active = dc_cond & (r_dc > 1.0e-4) & (r_dc < 1.0)
    r_inv = xp.where(dc_active, 1.0 / xp.maximum(r_dc, 1.0e-4), 1.0e4)
    k_dc_t = xp.where(
        dc_active,
        DD_NU_MOL * 0.909 * xp.exp(4.6 * xp.exp(-0.54 * (r_inv - 1.0))),
        0.0,
    )
    fac_s = xp.where(r_dc < 0.5, 0.15 * r_dc, (1.85 - 0.85 * r_inv) * r_dc)
    k_dc_s = xp.where(dc_active, k_dc_t * xp.maximum(fac_s, 0.0), 0.0)

    return k_sf_t + k_dc_t, k_sf_s + k_dc_s


def interior(n2, shear2, lat_abs, xp):
    """``(kappa, nu)`` at interfaces from N^2 and |dV/dz|^2."""
    ri = n2 / xp.maximum(shear2, 1.0e-14)
    frac = xp.clip(ri / RI0, 0.0, 1.0)
    nu_sh = NU0 * (1.0 - frac * frac) ** 3
    nu_sh = xp.where(ri <= 0.0, NU0, nu_sh)
    bg = xp.where(lat_abs < 2.0, KAPPA_BG_EQ, KAPPA_BG)
    conv = n2 < 0.0
    kappa = bg + nu_sh + xp.where(conv, KAPPA_CONV, 0.0)
    nu = NU_BG + nu_sh + xp.where(conv, KAPPA_CONV, 0.0)
    return kappa, nu


def kpp(*, theta, salt, uT, vT, h, depth_t, depth_w, n2, drho_dt, drho_ds, ustar,
        q_ns, q_sw, salt_flux, sw_frac_w, f_abs, lat_abs, wet, xp,
        mixing_stage2: bool = False, u_stokes=None, ice_frac=None,
        H_col=None, h_rough_m=None):
    """The KPP diffusivities.

    When ``mixing_stage2=False`` (default), executes the EXACT Stage-1 LMD94
    arithmetic (0 B bit-for-bit identical!).  When ``mixing_stage2=True``,
    enables Stage-2 CVMix / MOM6 upgrades:
    * Langmuir turbulence enhancement E(La_t) on w_s and V_t^2;
    * St. Laurent et al. (2002) bottom-intensified internal-tide abyssal mixing;
    * LMD94 double diffusion (salt fingering & diffusive convection) with
      distinct ``kappa_t`` (temperature) and ``kappa_s`` (salinity) diffusivities.
    """
    from .grid import CP0

    g = GRAVITY
    nz = theta.shape[0]
    uT = xp.asarray(uT, dtype=xp.float64)
    vT = xp.asarray(vT, dtype=xp.float64)
    # Buoyancy relative to the top cell, at each level's pressure:
    # B_r - B_k = g / rho0 (rho_k - rho(theta_r, S_r)) ~ (g/rho0)
    # (d rho/dT (theta_r - theta_k) ... ) with the local derivatives.
    dB = -(g / RHO0) * (drho_dt * (theta[0:1] - theta) + drho_ds * (salt[0:1] - salt))
    dV2 = (uT[0:1] - uT) ** 2 + (vT[0:1] - vT) ** 2
    alpha_top = -drho_dt[0] / RHO0
    beta_top = drho_ds[0] / RHO0
    b_ns = g * (alpha_top * q_ns / (RHO0 * CP0) - beta_top * salt_flux)
    b_sw = g * alpha_top * q_sw / (RHO0 * CP0)
    # SW absorbed above each centre (linear between interfaces).
    frac_above_w = 1.0 - sw_frac_w
    frac_top_w = xp.concatenate([xp.zeros_like(frac_above_w[:1]), frac_above_w[:-1]])
    absorbed_t = 0.5 * (frac_top_w + frac_above_w)
    bflux_t = b_ns + b_sw * absorbed_t
    _, ws_t = velocity_scales(EPS * depth_t, ustar, bflux_t, xp)
    if mixing_stage2:
        enh = langmuir_enhancement(ustar, u_stokes=u_stokes, ice_frac=ice_frac, xp=xp)
        ws_t = ws_t * enh[None]
    n_t = xp.sqrt(xp.maximum(0.5 * (n2 + xp.concatenate([n2[:1], n2[:-1]])), 0.0))
    vt2 = VT_COEFF * depth_t * n_t * ws_t
    rib = dB * depth_t / xp.maximum(dV2 + vt2, 1.0e-14)
    wet_t = h > 0.0
    rib = xp.where(wet_t, rib, 1.0e9)
    rib[0] = 0.0
    over = rib > RIC
    kmt = wet_t.sum(axis=0)
    first = xp.argmax(over, axis=0)
    found = over.any(axis=0)
    kk = xp.clip(first, 1, nz - 1)
    take = lambda a, idx: xp.take_along_axis(a, idx[None], axis=0)[0]
    r1 = take(rib, kk)
    r0 = take(rib, kk - 1)
    d1 = take(depth_t, kk)
    d0 = take(depth_t, kk - 1)
    t = xp.clip((RIC - r0) / xp.where(r1 - r0 > 0, r1 - r0, 1.0), 0.0, 1.0)
    hbl = d0 + t * (d1 - d0)
    bottom = take(depth_w, xp.clip(kmt - 1, 0, nz - 1))
    hbl = xp.where(found, hbl, bottom)
    # Stable limits.
    bfl = b_ns + b_sw * (1.0 - take(sw_frac_w, xp.clip(first, 0, nz - 1)))
    us = xp.maximum(ustar, USTAR_MIN)
    ekman = 0.7 * us / xp.maximum(f_abs, 1.0e-10)
    mo = us ** 3 / (VK * xp.maximum(bfl, 1.0e-30))
    hbl = xp.where(bfl > 0.0, xp.minimum(hbl, xp.minimum(ekman, mo)), hbl)
    hbl = xp.clip(hbl, xp.minimum(depth_t[0], bottom), bottom)
    hbl = xp.where(wet, xp.maximum(hbl, 1.0e-3), 1.0)
    # Interior mixing.
    kap_i, nu_i = interior(n2, _shear2(uT, vT, h, xp), lat_abs, xp)
    if mixing_stage2:
        kap_t_i = kap_i
        kap_s_i = kap_i
        if h_rough_m is not None:
            H_use = bottom if H_col is None else H_col
            kap_tide = internal_tide_mixing(n2, depth_w, H_use, h_rough_m, wet_t, xp)
            kap_t_i = kap_t_i + kap_tide
            kap_s_i = kap_s_i + kap_tide
            nu_i = nu_i + kap_tide
        k_dd_t, k_dd_s = double_diffusion(theta, salt, drho_dt, drho_ds, h, xp)
        kap_t_i = kap_t_i + k_dd_t
        kap_s_i = kap_s_i + k_dd_s
    sigma = depth_w / hbl[None]
    inside = (sigma < 1.0) & wet_t
    unstable = bfl < 0.0
    sig_ws = xp.where(unstable[None], xp.minimum(sigma, EPS), sigma) * hbl[None]
    wm, ws = velocity_scales(sig_ws, ustar[None], bfl[None], xp)
    wm1, ws1 = velocity_scales(xp.where(unstable, EPS, 1.0) * hbl, ustar, bfl, xp)
    if mixing_stage2:
        ws = ws * enh[None]
        ws1 = ws1 * enh
    # Interior values at h (interface just below or at h).
    kh = xp.clip(xp.argmax(depth_w >= hbl[None], axis=0), 0, nz - 1)

    def shape(g1, s):
        a2 = -2.0 + 3.0 * g1
        a3 = 1.0 - 2.0 * g1
        return s * (1.0 + s * (a2[None] + a3[None] * s))

    s = xp.clip(sigma, 0.0, 1.0)
    nu_h = take(nu_i, kh)
    g1_mom = xp.clip(nu_h / (hbl * wm1), 0.0, 1.0)
    # Inside h the boundary-layer profile, never below the interior value
    # (convection inside the layer keeps its 0.1 m2 s-1).
    k_m = xp.where(inside, xp.maximum(hbl[None] * wm * shape(g1_mom, s), nu_i), nu_i)
    nonlocal_ = xp.where(inside & unstable[None], CS_NONLOCAL * s * (1.0 - s) ** 2, 0.0)
    below = xp.zeros_like(h)
    below[:-1] = h[1:]
    iface = wet_t & (below > 0.0)

    if not mixing_stage2:
        kap_h = take(kap_i, kh)
        g1_heat = xp.clip(kap_h / (hbl * ws1), 0.0, 1.0)
        k_s = xp.where(inside, xp.maximum(hbl[None] * ws * shape(g1_heat, s), kap_i), kap_i)
        return {"kappa_s": xp.where(iface, k_s, 0.0), "kappa_m": xp.where(iface, k_m, 0.0),
                "nonlocal": xp.where(iface, nonlocal_, 0.0), "hbl": xp.where(wet, hbl, 0.0)}

    kap_th = take(kap_t_i, kh)
    kap_sh = take(kap_s_i, kh)
    g1_t = xp.clip(kap_th / (hbl * ws1), 0.0, 1.0)
    g1_s = xp.clip(kap_sh / (hbl * ws1), 0.0, 1.0)
    k_t = xp.where(inside, xp.maximum(hbl[None] * ws * shape(g1_t, s), kap_t_i), kap_t_i)
    k_s = xp.where(inside, xp.maximum(hbl[None] * ws * shape(g1_s, s), kap_s_i), kap_s_i)
    return {
        "kappa_t": xp.where(iface, k_t, 0.0),
        "kappa_s": xp.where(iface, k_s, 0.0),
        "kappa_m": xp.where(iface, k_m, 0.0),
        "nonlocal": xp.where(iface, nonlocal_, 0.0),
        "hbl": xp.where(wet, hbl, 0.0),
    }


def _shear2(uT, vT, h, xp):
    below = xp.zeros_like(h)
    below[:-1] = h[1:]
    delta = 0.5 * (h + below)
    du = xp.zeros_like(uT)
    dv = xp.zeros_like(vT)
    du[:-1] = uT[:-1] - uT[1:]
    dv[:-1] = vT[:-1] - vT[1:]
    return (du * du + dv * dv) / xp.maximum(delta, 1.0e-3) ** 2


__all__ = [
    "CS_NONLOCAL",
    "double_diffusion",
    "interior",
    "internal_tide_mixing",
    "kpp",
    "langmuir_enhancement",
    "velocity_scales",
]
