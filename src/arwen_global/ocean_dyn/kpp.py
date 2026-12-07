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

from functools import lru_cache

import numpy as np

from .grid import CP0, GRAVITY, RHO0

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


def _use_cuda_kpp(xp, default: bool = False) -> bool:
    """The fused KPP column kernel under the fast switch (``default``: the caller's own when the switch is
    unset, True from the tripolar ocean's fused step); refused by name under strict numerics when set to 1,
    whoever calls (fast_switches.py)."""
    from .fast_switches import fast_cuda_on, refuse_under_strict

    if xp.__name__ == "cupy" and fast_cuda_on(default=default):
        refuse_under_strict()
        return True
    return False


@lru_cache(maxsize=4)
def _kpp_kernel(u_is_f32: bool, compute_f32: bool = False, io_f32: bool = False):
    import cupy as cp

    utype = "float" if u_is_f32 else "double"
    auxt = "float" if io_f32 else "double"
    code = f"""
    __device__ __forceinline__ double _cbrt_signed(double x) {{
        double ax = fabs(x);
        double r = pow(ax, 1.0 / 3.0);
        return (x > 0.0) ? r : ((x < 0.0) ? -r : 0.0);
    }}

    __device__ __forceinline__ void _vel_scales(
        double sigma_h, double ustar, double bflux, double* wm_out, double* ws_out
    ) {{
        const double VK = 0.4;
        const double USTAR_MIN = 1.0e-5;
        const double ZETA_M = -0.2, A_M = 1.26, C_M = 8.38;
        const double ZETA_S = -1.0, A_S = -28.86, C_S = 98.96;

        double u3 = ustar * ustar * ustar;
        double kb = VK * sigma_h * bflux;
        double us = (ustar > USTAR_MIN) ? ustar : USTAR_MIN;
        double zeta = kb / (us * us * us);
        int stable = (zeta >= 0.0);
        double ws_stable = VK * ustar / (1.0 + 5.0 * (stable ? zeta : 0.0));
        double m16 = 1.0 - 16.0 * zeta;
        double m16_c = (m16 > 1.0) ? m16 : 1.0;

        double ws;
        if (stable) {{
            ws = ws_stable;
        }} else if (zeta > ZETA_S) {{
            ws = VK * ustar * sqrt(m16_c);
        }} else {{
            ws = VK * _cbrt_signed(A_S * u3 - C_S * kb);
        }}

        double wm;
        if (stable) {{
            wm = ws_stable;
        }} else if (zeta > ZETA_M) {{
            wm = VK * ustar * pow(m16_c, 0.25);
        }} else {{
            wm = VK * _cbrt_signed(A_M * u3 - C_M * kb);
        }}

        *wm_out = (wm > 1.0e-10) ? wm : 1.0e-10;
        *ws_out = (ws > 1.0e-10) ? ws : 1.0e-10;
    }}

    __device__ __forceinline__ void _interior_level(
        int k, int nz, long long col, long long ncols,
        const double* __restrict__ theta,
        const double* __restrict__ salt,
        const {utype}* __restrict__ uT,
        const {utype}* __restrict__ vT,
        const double* __restrict__ h,
        const {auxt}* __restrict__ depth_w,
        const {auxt}* __restrict__ n2,
        const {auxt}* __restrict__ drho_dt,
        const {auxt}* __restrict__ drho_ds,
        double lat_abs, int mixing_stage2, int has_rough,
        double E_xy, double H_use, double tide_denom, double h_r,
        double* kap_t_out, double* kap_s_out, double* nu_out
    ) {{
        const double RHO0 = {RHO0!r};
        const double NU0 = 5.0e-3;
        const double RI0 = 0.7;
        const double KAPPA_CONV = 0.1;
        const double KAPPA_BG = 1.0e-5;
        const double KAPPA_BG_EQ = 1.0e-6;
        const double NU_BG = 1.0e-4;
        const double TIDE_GAMMA = 0.2;
        const double TIDE_Q_LOCAL = 1.0 / 3.0;
        const double TIDE_DECAY_M = 500.0;
        const double TIDE_KAPPA_MAX = 5.0e-3;
        const double DD_R_RHO0 = 2.55;
        const double DD_NU_F = 1.0e-4;
        const double DD_NU_MOL = 1.5e-6;

        long long idx = (long long)k * ncols + col;
        double hk = h[idx];
        double h_below = (k + 1 < nz) ? h[idx + ncols] : 0.0;
        double delta = 0.5 * (hk + h_below);
        double d_safe = (delta > 1.0e-3) ? delta : 1.0e-3;
        double du = (k + 1 < nz) ? ((double)uT[idx] - (double)uT[idx + ncols]) : 0.0;
        double dv = (k + 1 < nz) ? ((double)vT[idx] - (double)vT[idx + ncols]) : 0.0;
        double shear2 = (du * du + dv * dv) / (d_safe * d_safe);
        double sh_safe = (shear2 > 1.0e-14) ? shear2 : 1.0e-14;

        double n2k = n2[idx];
        double ri = n2k / sh_safe;
        double frac = ri / RI0;
        if (frac < 0.0) frac = 0.0;
        if (frac > 1.0) frac = 1.0;
        double one_m = 1.0 - frac * frac;
        double nu_sh = (ri <= 0.0) ? NU0 : (NU0 * one_m * one_m * one_m);
        double bg = (lat_abs < 2.0) ? KAPPA_BG_EQ : KAPPA_BG;
        double conv = (n2k < 0.0) ? KAPPA_CONV : 0.0;
        double kap_t = bg + nu_sh + conv;
        double kap_s = kap_t;
        double nu = NU_BG + nu_sh + conv;

        if (mixing_stage2) {{
            int wet_k = (hk > 0.0);
            if (has_rough && wet_k && h_r > 0.0) {{
                double dist_bot = H_use - depth_w[idx];
                if (dist_bot < 0.0) dist_bot = 0.0;
                double F_z = exp(-dist_bot / TIDE_DECAY_M) / tide_denom;
                double n2_safe = (n2k > 1.0e-8) ? n2k : 1.0e-8;
                double kt = (TIDE_GAMMA * TIDE_Q_LOCAL * E_xy * F_z) / (RHO0 * n2_safe);
                if (kt < 0.0) kt = 0.0;
                if (kt > TIDE_KAPPA_MAX) kt = TIDE_KAPPA_MAX;
                kap_t += kt;
                kap_s += kt;
                nu += kt;
            }}
            // LMD94 double diffusion
            int ok = wet_k && (h_below > 0.0);
            if (ok) {{
                double dT = theta[idx] - theta[idx + ncols];
                double dS = salt[idx] - salt[idx + ncols];
                double rt_dn = drho_dt[idx + ncols];
                double rs_dn = drho_ds[idx + ncols];
                double alpha = -0.5 * (drho_dt[idx] + rt_dn) / RHO0;
                double beta = 0.5 * (drho_ds[idx] + rs_dn) / RHO0;
                if (alpha < 1.0e-7) alpha = 1.0e-7;
                if (beta < 1.0e-7) beta = 1.0e-7;
                double a_dT = alpha * dT;
                double b_dS = beta * dS;
                double k_dd_t = 0.0, k_dd_s = 0.0;
                if (dT > 0.0 && dS > 0.0 && a_dT > b_dS) {{
                    double denom_s = (b_dS > 1.0e-30) ? b_dS : 1.0e-30;
                    double r_sf = a_dT / denom_s;
                    if (r_sf > 1.0 && r_sf < DD_R_RHO0) {{
                        double sff = (r_sf - 1.0) / (DD_R_RHO0 - 1.0);
                        if (sff < 0.0) sff = 0.0;
                        if (sff > 1.0) sff = 1.0;
                        double om = 1.0 - sff * sff;
                        k_dd_s = DD_NU_F * om * om * om;
                        k_dd_t = 0.7 * k_dd_s;
                    }}
                }} else if (dT < 0.0 && dS < 0.0 && b_dS < a_dT) {{
                    double denom_s = (b_dS < -1.0e-30) ? b_dS : -1.0e-30;
                    double r_dc = a_dT / denom_s;
                    if (r_dc > 1.0e-4 && r_dc < 1.0) {{
                        double r_inv = 1.0 / r_dc;
                        k_dd_t = DD_NU_MOL * 0.909 * exp(4.6 * exp(-0.54 * (r_inv - 1.0)));
                        double fac_s = (r_dc < 0.5) ? (0.15 * r_dc) : ((1.85 - 0.85 * r_inv) * r_dc);
                        if (fac_s < 0.0) fac_s = 0.0;
                        k_dd_s = k_dd_t * fac_s;
                    }}
                }}
                kap_t += k_dd_t;
                kap_s += k_dd_s;
            }}
        }}
        *kap_t_out = kap_t;
        *kap_s_out = kap_s;
        *nu_out = nu;
    }}

    extern "C" __global__ void kpp_fused_col(
        const double* __restrict__ theta,
        const double* __restrict__ salt,
        const {utype}* __restrict__ uT,
        const {utype}* __restrict__ vT,
        const double* __restrict__ h,
        const {auxt}* __restrict__ depth_t,
        const {auxt}* __restrict__ depth_w,
        const {auxt}* __restrict__ n2,
        const {auxt}* __restrict__ drho_dt,
        const {auxt}* __restrict__ drho_ds,
        const double* __restrict__ ustar_arr,
        const double* __restrict__ q_ns_arr,
        const double* __restrict__ q_sw_arr,
        const double* __restrict__ salt_flux_arr,
        const {auxt}* __restrict__ sw_frac_w,
        const double* __restrict__ f_abs_arr,
        const double* __restrict__ lat_abs_arr,
        const unsigned char* __restrict__ wet_arr,
        const double* __restrict__ u_stokes_arr,
        const double* __restrict__ ice_frac_arr,
        const double* __restrict__ H_col_arr,
        const double* __restrict__ h_rough_arr,
        {auxt}* __restrict__ out_kappa_t,
        {auxt}* __restrict__ out_kappa_s,
        {auxt}* __restrict__ out_kappa_m,
        {auxt}* __restrict__ out_nonlocal,
        double* __restrict__ out_hbl,
        int nz, long long ncols,
        int mixing_stage2, int has_stokes, int has_ice, int has_Hcol, int has_rough, int pre_zeroed
    ) {{
        long long col = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (col >= ncols) return;

        const double G = {GRAVITY!r};
        const double RHO0 = {RHO0!r};
        const double CP0 = {CP0!r};
        const double VK = 0.4;
        const double RIC = 0.3;
        const double EPS = 0.1;
        const double USTAR_MIN = 1.0e-5;
        const double CS_NONLOCAL = {CS_NONLOCAL!r};
        const double VT_COEFF = {VT_COEFF!r};
        const double TIDE_DECAY_M = 500.0;
        const double TIDE_K_H = {TIDE_K_H!r};
        const double TIDE_U_RMS = {TIDE_U_RMS!r};
        const double LANGMUIR_ENH_MAX = {LANGMUIR_ENH_MAX!r};

        // a dry column writes zeros and leaves (the same values as the loops below give it)
        int wet = wet_arr[col] != 0;
        if (!wet) {{
            if (!pre_zeroed) {{
                for (int k = 0; k < nz; ++k) {{
                    long long idx = (long long)k * ncols + col;
                    if (mixing_stage2) out_kappa_t[idx] = 0.0;
                    out_kappa_s[idx] = 0.0;
                    out_kappa_m[idx] = 0.0;
                    out_nonlocal[idx] = 0.0;
                }}
            }}
            out_hbl[col] = 0.0;
            return;
        }}
        double ustar = ustar_arr[col];
        double q_ns = q_ns_arr[col];
        double q_sw = q_sw_arr[col];
        double sflux = salt_flux_arr[col];
        double f_abs = f_abs_arr[col];
        double lat_abs = lat_abs_arr[col];

        double th0 = theta[col];
        double sa0 = salt[col];
        double u0 = (double)uT[col];
        double v0 = (double)vT[col];
        double alpha_top = -drho_dt[col] / RHO0;
        double beta_top = drho_ds[col] / RHO0;
        double b_ns = G * (alpha_top * q_ns / (RHO0 * CP0) - beta_top * sflux);
        double b_sw = G * alpha_top * q_sw / (RHO0 * CP0);

        double enh = 1.0;
        if (mixing_stage2) {{
            double us = (ustar > USTAR_MIN) ? ustar : USTAR_MIN;
            double stokes = has_stokes ? ((u_stokes_arr[col] > 0.0) ? u_stokes_arr[col] : 0.0) : (11.1 * ustar);
            if (has_ice) {{
                double ic = 1.0 - ice_frac_arr[col];
                if (ic < 0.0) ic = 0.0;
                if (ic > 1.0) ic = 1.0;
                stokes *= ic;
            }}
            if (stokes > 1.0e-8 && ustar > USTAR_MIN) {{
                double la = sqrt(us / ((stokes > 1.0e-12) ? stokes : 1.0e-12));
                if (la < 0.12) la = 0.12;
                double a1 = 3.1 * la;
                double a2 = 5.4 * la;
                double a2sq = a2 * a2;
                double e_val = sqrt(1.0 + 1.0 / (a1 * a1) + 1.0 / (a2sq * a2sq));
                enh = (e_val < LANGMUIR_ENH_MAX) ? e_val : LANGMUIR_ENH_MAX;
            }}
        }}

        // Pass 1: scan column for kmt, first Ri_b > RIC crossing, and max positive N^2
        int kmt = 0;
        int found = 0;
        int first = 0;
        double r0 = 0.0, r1 = 0.0, d0 = 0.0, d1 = 0.0;
        double prev_rib = 0.0;
        double prev_dt = depth_t[col];
        double prev_frac_above = 0.0;
        double prev_n2 = n2[col];
        double n2_max = 0.0;

        for (int k = 0; k < nz; ++k) {{
            long long idx = (long long)k * ncols + col;
            double hk = h[idx];
            int wet_k = (hk > 0.0);
            if (!wet_k) {{
                // Seafloor reached: wet cells are contiguous [0..kmt-1].
                if (!found && k >= 1) {{
                    found = 1;
                    first = k;
                    r0 = prev_rib;
                    r1 = 1.0e9;
                    d0 = prev_dt;
                    d1 = depth_t[idx];
                }}
                break;
            }}
            kmt += 1;
            double n2k = n2[idx];
            if (n2k > n2_max) n2_max = n2k;

            if (!found) {{
                double frac_above = 1.0 - sw_frac_w[idx];
                double frac_top = (k == 0) ? 0.0 : prev_frac_above;
                double absorbed = 0.5 * (frac_top + frac_above);
                double bflux_t = b_ns + b_sw * absorbed;
                double dtk = depth_t[idx];

                double wm_tmp, ws_t;
                _vel_scales(EPS * dtk, ustar, bflux_t, &wm_tmp, &ws_t);
                if (mixing_stage2) ws_t *= enh;

                double n2_up = (k == 0) ? n2k : prev_n2;
                double n2_avg = 0.5 * (n2k + n2_up);
                double n_t = (n2_avg > 0.0) ? sqrt(n2_avg) : 0.0;
                double vt2 = VT_COEFF * dtk * n_t * ws_t;

                double dB = -(G / RHO0) * (drho_dt[idx] * (th0 - theta[idx]) + drho_ds[idx] * (sa0 - salt[idx]));
                double du = u0 - (double)uT[idx];
                double dv = v0 - (double)vT[idx];
                double dV2 = du * du + dv * dv;
                double den = dV2 + vt2;
                if (den < 1.0e-14) den = 1.0e-14;
                double rib = (k == 0) ? 0.0 : (dB * dtk / den);

                if (rib > RIC) {{
                    found = 1;
                    first = k;
                    if (k >= 1) {{
                        r0 = prev_rib;
                        r1 = rib;
                        d0 = prev_dt;
                        d1 = dtk;
                    }}
                }}
                if (k == 1 && !found) {{
                    r0 = prev_rib; r1 = rib; d0 = prev_dt; d1 = dtk;
                }}
                prev_rib = rib;
                prev_dt = dtk;
                prev_frac_above = frac_above;
                prev_n2 = n2k;
            }}
        }}

        int kb = kmt - 1;
        if (kb < 0) kb = 0;
        if (kb >= nz) kb = nz - 1;
        double bottom = depth_w[(long long)kb * ncols + col];

        double hbl;
        if (found) {{
            double dr = r1 - r0;
            double t_interp = (RIC - r0) / ((dr > 0.0) ? dr : 1.0);
            if (t_interp < 0.0) t_interp = 0.0;
            if (t_interp > 1.0) t_interp = 1.0;
            hbl = d0 + t_interp * (d1 - d0);
        }} else {{
            hbl = bottom;
        }}

        int first_c = first;
        if (first_c < 0) first_c = 0;
        if (first_c >= nz) first_c = nz - 1;
        double bfl = b_ns + b_sw * (1.0 - sw_frac_w[(long long)first_c * ncols + col]);
        double us = (ustar > USTAR_MIN) ? ustar : USTAR_MIN;
        double f_safe = (f_abs > 1.0e-10) ? f_abs : 1.0e-10;
        double ekman = 0.7 * us / f_safe;
        double bfl_safe = (bfl > 1.0e-30) ? bfl : 1.0e-30;
        double mo = (us * us * us) / (VK * bfl_safe);
        if (bfl > 0.0) {{
            double lim = (ekman < mo) ? ekman : mo;
            if (lim < hbl) hbl = lim;
        }}
        double dt0 = depth_t[col];
        double lo_hbl = (dt0 < bottom) ? dt0 : bottom;
        if (hbl < lo_hbl) hbl = lo_hbl;
        if (hbl > bottom) hbl = bottom;
        hbl = wet ? ((hbl > 1.0e-3) ? hbl : 1.0e-3) : 1.0;

        // First k where depth_w[k] >= hbl (matches xp.argmax)
        int kh = 0;
        for (int k = 0; k < nz; ++k) {{
            if (depth_w[(long long)k * ncols + col] >= hbl) {{
                kh = k;
                break;
            }}
        }}

        int unstable = (bfl < 0.0);
        double wm1, ws1;
        _vel_scales((unstable ? EPS : 1.0) * hbl, ustar, bfl, &wm1, &ws1);
        if (mixing_stage2) ws1 *= enh;

        // Precompute column-constant St. Laurent tide scalars
        double E_xy = 0.0, H_use = bottom, tide_denom = 1.0, h_r = 0.0;
        if (mixing_stage2 && has_rough) {{
            double n2_b = (n2_max > 1.0e-7) ? n2_max : 1.0e-7;
            double n_b = sqrt(n2_b);
            h_r = h_rough_arr[col];
            if (h_r < 0.0) h_r = 0.0;
            E_xy = 0.5 * RHO0 * n_b * TIDE_K_H * (h_r * h_r) * (TIDE_U_RMS * TIDE_U_RMS);
            H_use = has_Hcol ? H_col_arr[col] : bottom;
            double H_safe = (H_use > 1.0) ? H_use : 1.0;
            double one_m_e = 1.0 - exp(-H_safe / TIDE_DECAY_M);
            if (one_m_e < 1.0e-12) one_m_e = 1.0e-12;
            tide_denom = TIDE_DECAY_M * one_m_e;
        }}

        double kap_th, kap_sh, nu_h;
        _interior_level(
            kh, nz, col, ncols, theta, salt, uT, vT, h, depth_w, n2, drho_dt, drho_ds,
            lat_abs, mixing_stage2, has_rough, E_xy, H_use, tide_denom, h_r,
            &kap_th, &kap_sh, &nu_h
        );

        double g1_mom = nu_h / (hbl * wm1);
        if (g1_mom < 0.0) g1_mom = 0.0;
        if (g1_mom > 1.0) g1_mom = 1.0;
        double a2_m = -2.0 + 3.0 * g1_mom;
        double a3_m = 1.0 - 2.0 * g1_mom;

        double g1_t = kap_th / (hbl * ws1);
        if (g1_t < 0.0) g1_t = 0.0;
        if (g1_t > 1.0) g1_t = 1.0;
        double a2_t = -2.0 + 3.0 * g1_t;
        double a3_t = 1.0 - 2.0 * g1_t;

        double g1_s = kap_sh / (hbl * ws1);
        if (g1_s < 0.0) g1_s = 0.0;
        if (g1_s > 1.0) g1_s = 1.0;
        double a2_s = -2.0 + 3.0 * g1_s;
        double a3_s = 1.0 - 2.0 * g1_s;

        // Pass 2: emit diffusivities and nonlocal flux per wet interface [0..kmt-2]
        int n_iface = (kmt > 0) ? (kmt - 1) : 0;
        int k_end = pre_zeroed ? n_iface : nz;
        for (int k = 0; k < k_end; ++k) {{
            long long idx = (long long)k * ncols + col;
            if (k >= n_iface) {{
                if (mixing_stage2) out_kappa_t[idx] = 0.0;
                out_kappa_s[idx] = 0.0;
                out_kappa_m[idx] = 0.0;
                out_nonlocal[idx] = 0.0;
                continue;
            }}
            int wet_k = 1;
            double kt_i, ks_i, nu_i;
            _interior_level(
                k, nz, col, ncols, theta, salt, uT, vT, h, depth_w, n2, drho_dt, drho_ds,
                lat_abs, mixing_stage2, has_rough, E_xy, H_use, tide_denom, h_r,
                &kt_i, &ks_i, &nu_i
            );
            double sigma = depth_w[idx] / hbl;
            int inside = (sigma < 1.0) && wet_k;
            double km_val = nu_i;
            double kt_val = kt_i;
            double ks_val = ks_i;
            double nl_val = 0.0;
            if (inside) {{
                double s = (sigma < 0.0) ? 0.0 : ((sigma > 1.0) ? 1.0 : sigma);
                double sig_eff = (unstable && sigma > EPS) ? EPS : sigma;
                double wm, ws;
                _vel_scales(sig_eff * hbl, ustar, bfl, &wm, &ws);
                if (mixing_stage2) ws *= enh;

                double sh_m = s * (1.0 + s * (a2_m + a3_m * s));
                double km_bl = hbl * wm * sh_m;
                if (km_bl > km_val) km_val = km_bl;

                double sh_s = s * (1.0 + s * (a2_s + a3_s * s));
                double ks_bl = hbl * ws * sh_s;
                if (ks_bl > ks_val) ks_val = ks_bl;

                if (mixing_stage2) {{
                    double sh_t = s * (1.0 + s * (a2_t + a3_t * s));
                    double kt_bl = hbl * ws * sh_t;
                    if (kt_bl > kt_val) kt_val = kt_bl;
                }}
                if (unstable) {{
                    double om_s = 1.0 - s;
                    nl_val = CS_NONLOCAL * s * om_s * om_s;
                }}
            }}
            if (mixing_stage2) out_kappa_t[idx] = kt_val;
            out_kappa_s[idx] = ks_val;
            out_kappa_m[idx] = km_val;
            out_nonlocal[idx] = nl_val;
        }}
        out_hbl[col] = wet ? hbl : 0.0;
    }}
    """
    if compute_f32:
        # ARWEN_OCEAN_MIXED_PREC=1: the same kernel with its internal arithmetic in binary32 (the outputs keep
        # their types; with binary32 inputs from the workspace they are binary32 too)
        import re as _re
        # Split into device helpers + kernel signature + kernel body
        idx_k = code.index('extern "C" __global__')
        idx_b = code.index('{', idx_k)
        helpers = code[:idx_k]
        sig = code[idx_k:idx_b]
        body = code[idx_b:]

        def _to_f32(txt: str) -> str:
            txt = _re.sub(r'(?<!const )\bdouble\b', 'float', txt)
            txt = txt.replace('pow(ax, 1.0 / 3.0)', 'cbrtf(ax)')
            txt = _re.sub(r'\bpow\(', 'powf(', txt)
            txt = _re.sub(r'\bsqrt\(', 'sqrtf(', txt)
            txt = _re.sub(r'\bexp\(', 'expf(', txt)
            txt = _re.sub(r'\bfabs\(', 'fabsf(', txt)
            txt = _re.sub(r'\bfmax\(', 'fmaxf(', txt)
            txt = _re.sub(r'\bfmin\(', 'fminf(', txt)
            txt = _re.sub(r'(?<![A-Za-z0-9_])(\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![fFlL0-9A-Za-z_])', r'\1f', txt)
            return txt

        code = _to_f32(helpers) + sig + _to_f32(body)
        return cp.RawKernel(code, "kpp_fused_col", options=("-std=c++17", "--use_fast_math"))
    return cp.RawKernel(code, "kpp_fused_col", options=("--fmad=false",))


def _kpp_cuda(*, theta, salt, uT, vT, h, depth_t, depth_w, n2, drho_dt, drho_ds, ustar,
              q_ns, q_sw, salt_flux, sw_frac_w, f_abs, lat_abs, wet, xp,
              mixing_stage2: bool = False, u_stokes=None, ice_frac=None,
              H_col=None, h_rough_m=None, _out_ws=None, _compute_f32: bool = False):
    shape3 = np.broadcast_shapes(
        theta.shape, salt.shape, uT.shape, vT.shape, h.shape,
        depth_t.shape, depth_w.shape, n2.shape, drho_dt.shape, drho_ds.shape, sw_frac_w.shape,
    )
    nz = shape3[0]
    col_shape = shape3[1:]
    ncols = int(np.prod(col_shape)) if col_shape else 1
    u_is_f32 = (uT.dtype == np.float32 and vT.dtype == np.float32)
    utype = xp.float32 if u_is_f32 else xp.float64
    compute_f32 = bool(_compute_f32)
    io_f32 = bool(
        compute_f32
        and depth_t.dtype == np.float32
        and depth_w.dtype == np.float32
        and n2.dtype == np.float32
        and drho_dt.dtype == np.float32
        and drho_ds.dtype == np.float32
        and sw_frac_w.dtype == np.float32
    )
    aux_dt = xp.float32 if io_f32 else xp.float64

    def _c3(a, dt=xp.float64):
        if isinstance(a, xp.ndarray) and a.dtype == dt and a.shape == shape3 and a.flags.c_contiguous:
            return a
        arr = xp.asarray(a, dtype=dt)
        if arr.shape != shape3:
            arr = xp.broadcast_to(arr, shape3)
        return xp.ascontiguousarray(arr)

    def _c2(a):
        if isinstance(a, xp.ndarray) and a.dtype == xp.float64 and a.shape == col_shape and a.flags.c_contiguous:
            return a
        arr = xp.asarray(a, dtype=xp.float64)
        if arr.shape != col_shape:
            arr = xp.broadcast_to(arr, col_shape)
        return xp.ascontiguousarray(arr)

    th_c = _c3(theta)
    sa_c = _c3(salt)
    u_c = _c3(uT, utype)
    v_c = _c3(vT, utype)
    h_c = _c3(h)
    dt_c = _c3(depth_t, aux_dt)
    dw_c = _c3(depth_w, aux_dt)
    n2_c = _c3(n2, aux_dt)
    rt_c = _c3(drho_dt, aux_dt)
    rs_c = _c3(drho_ds, aux_dt)
    sw_c = _c3(sw_frac_w, aux_dt)

    us_c = _c2(ustar)
    qns_c = _c2(q_ns)
    qsw_c = _c2(q_sw)
    sf_c = _c2(salt_flux)
    fa_c = _c2(f_abs)
    la_c = _c2(lat_abs)
    wet_u8 = xp.ascontiguousarray(xp.broadcast_to(xp.asarray(wet), col_shape).astype(xp.uint8))

    dummy = xp.empty(1, dtype=xp.float64, order="C")
    dummy_aux = xp.empty(1, dtype=aux_dt, order="C")
    stokes_c = _c2(u_stokes) if u_stokes is not None else dummy
    ice_c = _c2(ice_frac) if ice_frac is not None else dummy
    hcol_c = _c2(H_col) if H_col is not None else dummy
    rough_c = _c2(h_rough_m) if h_rough_m is not None else dummy

    # The kernel leaves dry columns, the levels below the floor and each column's bottom interface unwritten
    # only on the workspace's own buffers, which are kept zero there; fresh outputs are written whole.
    pre_zeroed = (_out_ws is not None and _out_ws.kappa_s.shape == shape3 and _out_ws.kappa_s.dtype == aux_dt)
    if pre_zeroed:
        out_ks = _out_ws.kappa_s
        out_km = _out_ws.kappa_m
        out_nl = _out_ws.nonlocal_arr
        out_kt = _out_ws.kappa_t if mixing_stage2 else dummy_aux
        out_hbl = _out_ws.hbl
    else:
        out_ks = xp.empty(shape3, dtype=aux_dt, order="C")
        out_km = xp.empty(shape3, dtype=aux_dt, order="C")
        out_nl = xp.empty(shape3, dtype=aux_dt, order="C")
        out_kt = xp.empty(shape3, dtype=aux_dt, order="C") if mixing_stage2 else dummy_aux
        out_hbl = xp.empty(col_shape, dtype=xp.float64, order="C")

    if ncols > 0:
        kern = _kpp_kernel(u_is_f32, compute_f32, io_f32)
        threads = 256
        blocks = (ncols + threads - 1) // threads
        kern(
            (blocks,), (threads,),
            (th_c, sa_c, u_c, v_c, h_c, dt_c, dw_c, n2_c, rt_c, rs_c,
             us_c, qns_c, qsw_c, sf_c, sw_c, fa_c, la_c, wet_u8,
             stokes_c, ice_c, hcol_c, rough_c,
             out_kt, out_ks, out_km, out_nl, out_hbl,
             np.int32(nz), np.int64(ncols),
             np.int32(bool(mixing_stage2)),
             np.int32(u_stokes is not None),
             np.int32(ice_frac is not None),
             np.int32(H_col is not None),
             np.int32(h_rough_m is not None),
             np.int32(pre_zeroed)),
        )
    if mixing_stage2:
        return {"kappa_t": out_kt, "kappa_s": out_ks, "kappa_m": out_km,
                "nonlocal": out_nl, "hbl": out_hbl}
    return {"kappa_s": out_ks, "kappa_m": out_km, "nonlocal": out_nl, "hbl": out_hbl}


def kpp(*, theta, salt, uT, vT, h, depth_t, depth_w, n2, drho_dt, drho_ds, ustar,
        q_ns, q_sw, salt_flux, sw_frac_w, f_abs, lat_abs, wet, xp,
        mixing_stage2: bool = False, u_stokes=None, ice_frac=None,
        H_col=None, h_rough_m=None, _allow_cuda_fused: bool = True, _out_ws=None,
        _compute_f32: bool = False, _fused_default: bool = False):
    """The KPP diffusivities.

    When ``mixing_stage2=False`` (default), executes the EXACT Stage-1 LMD94
    arithmetic (0 B bit-for-bit identical!).  When ``mixing_stage2=True``,
    enables Stage-2 CVMix / MOM6 upgrades:
    * Langmuir turbulence enhancement E(La_t) on w_s and V_t^2;
    * St. Laurent et al. (2002) bottom-intensified internal-tide abyssal mixing;
    * LMD94 double diffusion (salt fingering & diffusive convection) with
      distinct ``kappa_t`` (temperature) and ``kappa_s`` (salinity) diffusivities.
    """
    if _allow_cuda_fused and _use_cuda_kpp(xp, _fused_default):
        return _kpp_cuda(
            theta=theta, salt=salt, uT=uT, vT=vT, h=h, depth_t=depth_t, depth_w=depth_w,
            n2=n2, drho_dt=drho_dt, drho_ds=drho_ds, ustar=ustar, q_ns=q_ns, q_sw=q_sw,
            salt_flux=salt_flux, sw_frac_w=sw_frac_w, f_abs=f_abs, lat_abs=lat_abs,
            wet=wet, xp=xp, mixing_stage2=mixing_stage2, u_stokes=u_stokes,
            ice_frac=ice_frac, H_col=H_col, h_rough_m=h_rough_m, _out_ws=_out_ws, _compute_f32=_compute_f32,
        )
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


kpp._cuda_fused_column = True

__all__ = [
    "CS_NONLOCAL",
    "double_diffusion",
    "interior",
    "internal_tide_mixing",
    "kpp",
    "langmuir_enhancement",
    "velocity_scales",
]
