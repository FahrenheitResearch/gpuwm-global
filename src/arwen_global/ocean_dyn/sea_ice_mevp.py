"""Dynamic multi-category mEVP sea-ice model (CICE6-class) on the Arakawa C-grid
with exact tripolar Murray (1996) north-fold support and 4-layer Bitz-Lipscomb
(1999) thermodynamics.

Components (all written from first principles from the cited papers; 100%
Apache-2.0 clean, dual NumPy/CuPy with an optional fused CUDA mEVP kernel):

1. **5 thickness categories** (default bounds 0, 0.6, 1.4, 2.4, 3.6, inf m),
   each carrying fractional area a_n, ice volume v_n, snow volume v_sn,
   4-layer Bitz-Lipscomb internal ice enthalpy E_{n,l}, snow enthalpy E_sn,
   surface temperature T_sf, and melt-pond area/depth (a_p, h_p).
2. **Modified Elastic-Viscous-Plastic (mEVP) dynamics** on the Arakawa C-grid
   (Hunke & Dukowicz 1997, JPO 27, 1849; Bouillon et al. 2013, Ocean Modelling
   71, 2-12):
   * Elliptical yield curve (eccentricity e = 2), Hibler (1979) ice strength
     P = P* h exp(-C (1 - A)), replacement pressure P_r.
   * Subcycled stress tensor (sigma_11, sigma_22 at T; sigma_12 at q) and
     velocity (u_i at U, v_i at V) with air-ice stress, semi-implicit quadratic
     ice-ocean drag, Coriolis, sea-surface height tilt, and exact tripolar
     north-fold halo exchange on every subcycle.
3. **Flux-limited MC advection across the tripolar Arctic** (Sweby 1984) of all
   5 categories' area, volume, snow volume, and 4-layer enthalpies, preserving
   monotonicity and exact FP64 global mass & enthalpy conservation.
4. **Mechanical ridging & category rebinning** (Thorndike et al. 1975;
   Lipscomb et al. 2007): converts converging thin ice into thicker categories
   while capping total concentration sum(a_n) <= 1 and conserving total ice
   volume, snow volume, and total enthalpy identically.
5. **Bitz-Lipscomb (1999) 4-layer thermodynamics** (JGR 104, 15669):
   * Brine-pocket salinity profile S_l = (1, 3, 5, 7) psu with exact
     temperature-dependent heat capacity and closed-form quadratic enthalpy
     inversion T(q, S).
   * Surface albedo + melt-pond parameterization (bare ice, snow, melt ponds).
   * Implicit 4-layer vertical heat conduction (Thomas tridiagonal solve),
     top melt, basal growth/melt, Maykut & Perovich (1987) lateral melt,
     frazil accretion into Category 0, and exact coupled ocean-ice heat,
     freshwater, and salt exchange ledgers.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import threading

import numpy as np

from .column import thomas
from .fast_switches import fast_cuda_on, mixed_prec_on, refuse_under_strict
from .grid import CP0, GRAVITY, RHO0
from .tripolar import (
    nj2_t,
    nj_t,
    nj_u_scalar,
    nj_u_vec,
    nj_v_scalar,
    nj_v_vec,
    project_q_fold,
    project_v_fold,
    u_fold_indices,
)

# Physical constants (Bitz & Lipscomb 1999; CICE6 standard values)
RHO_ICE = 917.0          # kg m-3
RHO_SNOW = 330.0         # kg m-3
RHO_WATER = 1026.0       # kg m-3 (seawater density for buoyancy/melt)
CP_ICE = 2106.0          # J kg-1 K-1
CP_WATER = 4218.0        # J kg-1 K-1
L_FUSION = 3.34e5        # J kg-1 (latent heat of fusion of pure ice)
MU_SAL = 0.054           # deg C / psu (liquidus slope T_m = -mu S)
K_ICE_0 = 2.03           # W m-1 K-1 (pure ice thermal conductivity)
BETA_K = 0.13            # W m-1 psu-1 (Untersteiner 1964 brine conductivity)
K_SNOW = 0.30            # W m-1 K-1 (snow thermal conductivity)
STEFAN_BOLTZ = 5.670374419e-8

# Category and layer defaults
NCAT = 5
NLAY = 4
CAT_BOUNDS_M = (0.0, 0.6, 1.4, 2.4, 3.6, float("inf"))
S_ICE_LAYERS = (1.0, 3.0, 5.0, 7.0)  # psu, top to bottom (mean 4.0 psu)
S_ICE_MEAN = sum(S_ICE_LAYERS) / len(S_ICE_LAYERS)

ICE_BOOKS = (
    "steps",
    "energy0_j",
    "energy_sources_j",
    "volume0_m3",
    "volume_sources_m3",
    "snow_vol0_m3",
    "snow_sources_m3",
    "salt0_psum3",
    "salt_sources_psum3",
    "ocean_heat_exchanged_j",
    "ridging_events",
)


@dataclass(frozen=True)
class SeaIceMEVPParams:
    dt: float = 3600.0
    ncat: int = NCAT
    nlay: int = NLAY
    cat_bounds_m: tuple[float, ...] = CAT_BOUNDS_M
    # mEVP rheology (Hunke & Dukowicz 1997; Bouillon et al. 2013)
    p_star: float = 27500.0          # N m-2 (ice compressive strength)
    c_strength: float = 20.0         # concentration decay constant
    eccentricity: float = 2.0        # elliptical yield curve aspect ratio e
    delta_min: float = 2.0e-9        # s-1 (strain-rate floor)
    n_subcycles: int = 120           # mEVP pseudo-time subcycles
    alpha_evp: float = 500.0         # mEVP stress damping parameter
    beta_evp: float = 500.0          # mEVP velocity damping parameter
    c_io: float = 5.5e-3             # ice-ocean quadratic drag coefficient
    ch_io: float = 0.006             # ice-ocean basal heat transfer Stanton number
    ustar_io_min: float = 0.002      # m s-1
    min_ice_mass: float = 1.0        # kg m-2 below which ice velocity is damped
    # Ridging (Thorndike et al. 1975 / Lipscomb et al. 2007)
    g_star: float = 0.15             # participating thin-ice fraction
    ridge_mult: float = 3.0          # thickness magnification on ridging
    # Thermodynamics & melt ponds
    h_frazil_new_m: float = 0.30     # new frazil ice thickness in Category 0
    floe_diam_m: float = 300.0       # lateral melt floe diameter (Maykut & Perovich 1987)
    m1_lat: float = 1.6e-6           # m s-1 K^-m2
    m2_lat: float = 1.36
    albedo_ice_cold: float = 0.78
    albedo_ice_melt: float = 0.70
    albedo_snow_cold: float = 0.85
    albedo_snow_melt: float = 0.75
    albedo_ocean: float = 0.06
    pond_drain_days: float = 10.0
    dynamics: bool = True
    advection: bool = True
    ridging: bool = True
    thermodynamics: bool = True
    use_cuda_kernel: bool = True

    def identity(self) -> dict:
        return asdict(self)


# -- Bitz-Lipscomb (1999) exact enthalpy <-> temperature ---------------------

def ice_melting_temp(sal_psu):
    """Brine liquidus melting temperature T_m(S) = -mu S (deg C)."""
    return -MU_SAL * sal_psu


def ice_specific_enthalpy(temp_c, sal_psu, xp=np):
    """Bitz & Lipscomb (1999) Eq. (2) specific enthalpy q_i(T, S) (J m-3, < 0).

    Referenced to liquid seawater at 0 deg C.  ``temp_c`` is clamped below
    T_m(S) - 1e-6 to avoid division by zero when S == 0.
    """
    sal = xp.asarray(sal_psu, dtype=xp.float64)
    tm = ice_melting_temp(sal)
    t = xp.minimum(xp.asarray(temp_c, dtype=xp.float64), tm - 1.0e-6)
    ratio = xp.where(sal > 0.0, tm / t, 0.0)
    return RHO_ICE * (CP_ICE * (t - tm) - L_FUSION * (1.0 - ratio) - CP_WATER * tm)


def ice_temp_from_enthalpy(q_j_m3, sal_psu, xp=np):
    """Exact closed-form quadratic inversion T(q_i, S) (deg C) of Bitz-Lipscomb Eq. (2)."""
    sal = xp.asarray(sal_psu, dtype=xp.float64)
    tm = ice_melting_temp(sal)
    q_melt = -RHO_ICE * CP_WATER * tm  # maximum solid-ice enthalpy at T = T_m
    q = xp.minimum(xp.asarray(q_j_m3, dtype=xp.float64), q_melt)
    A = CP_ICE
    B = -(q / RHO_ICE + (CP_ICE + CP_WATER) * tm + L_FUSION)
    C = L_FUSION * tm
    disc = xp.maximum(B * B - 4.0 * A * C, 0.0)
    t = (-B - xp.sqrt(disc)) / (2.0 * A)
    return xp.minimum(t, tm)


def snow_specific_enthalpy(temp_c, xp=np):
    """Snow specific enthalpy q_s(T) = rho_s (c_i T - L_0) (J m-3, < 0)."""
    t = xp.minimum(xp.asarray(temp_c, dtype=xp.float64), 0.0)
    return RHO_SNOW * (CP_ICE * t - L_FUSION)


def snow_temp_from_enthalpy(q_j_m3, xp=np):
    """Invert q_s(T) to snow temperature (deg C <= 0)."""
    t = (xp.asarray(q_j_m3, dtype=xp.float64) / RHO_SNOW + L_FUSION) / CP_ICE
    return xp.minimum(t, 0.0)


def surface_albedo(t_sf_c, h_ice, h_snow, a_pond, h_pond, p: SeaIceMEVPParams, xp=np):
    """Multi-surface sea-ice albedo with snow cover and melt-pond parameterization."""
    melting = t_sf_c >= -0.05
    a_ice = xp.where(melting, p.albedo_ice_melt, p.albedo_ice_cold)
    # Thin-ice albedo ramp below 0.5 m toward open ocean albedo
    thin = xp.clip(h_ice / 0.5, 0.0, 1.0)
    a_ice = p.albedo_ocean + (a_ice - p.albedo_ocean) * xp.sqrt(thin)
    a_snow = xp.where(melting, p.albedo_snow_melt, p.albedo_snow_cold)
    f_snow = h_snow / (h_snow + 0.02)
    a_pond_val = 0.27 + 0.15 * xp.exp(-xp.maximum(h_pond, 0.0) / 0.20)
    ap = xp.clip(a_pond, 0.0, 1.0 - f_snow)
    return f_snow * a_snow + ap * a_pond_val + xp.maximum(1.0 - f_snow - ap, 0.0) * a_ice


# -- Optional fused CUDA RawKernel for mEVP subcycles (GPU fast path) --------

_MEVP_STRESS_SRC = r'''
extern "C" __global__
void mevp_stress_step(
    const double* __restrict__ u,
    const double* __restrict__ v,
    const double* __restrict__ P,
    const double* __restrict__ dxt,
    const double* __restrict__ dyt,
    const double* __restrict__ dxq,
    const double* __restrict__ dyq,
    const unsigned char* __restrict__ wet,
    const unsigned char* __restrict__ qmask,
    double* __restrict__ s1,
    double* __restrict__ s2,
    double* __restrict__ s12,
    int ny, int nx, int tripolar,
    double inv_e2, double delta_min2, double delta_min, double inv_alpha
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int total = ny * nx;
    if (idx >= total) return;
    int j = idx / nx;
    int i = idx - j * nx;
    int im = (i == 0) ? (nx - 1) : (i - 1);
    int ip = (i == nx - 1) ? 0 : (i + 1);

    // Strain rates e11, e22 at T(j, i)
    if (wet[idx]) {
        double Pi = P[idx];
        // no ice strength (P == 0): zeta = eta = Pr = 0, so the update below is the stresses' relaxation
        // alone; it is taken without the strain rates, the same arithmetic as the full update (a zero of
        // either sign comes out +0 there, as it does here)
        if (Pi == 0.0) {
            s1[idx] = (s1[idx] != 0.0) ? (s1[idx] - inv_alpha * s1[idx]) : 0.0;
            s2[idx] = (s2[idx] != 0.0) ? (s2[idx] - inv_alpha * s2[idx]) : 0.0;
        } else {
        double e11 = (u[idx] - u[j * nx + im]) / dxt[idx];
        double v_s = (j > 0) ? v[(j - 1) * nx + i] : 0.0;
        double e22 = (v[idx] - v_s) / dyt[idx];
        double div = e11 + e22;
        double shear_t = e11 - e22;

        // Average e12^2 from surrounding 4 q-points (computed inline from u, v)
        // For efficiency, use s12's previous step? No: compute exact e12 at q(j,i)!
        // We compute e12 at the 4 corners around T(j,i): (j,i), (j,im), (j-1,i), (j-1,im)
        double e12_sq_sum = 0.0;
        for (int dj = -1; dj <= 0; ++dj) {
            int jq = j + dj;
            if (jq < 0) continue;
            for (int di = -1; di <= 0; ++di) {
                int iq = (i + di + nx) % nx;
                int qidx = jq * nx + iq;
                if (qmask[qidx]) {
                    int iqp = (iq == nx - 1) ? 0 : (iq + 1);
                    double u_n;
                    if (jq < ny - 1) {
                        u_n = u[(jq + 1) * nx + iq];
                    } else if (tripolar) {
                        int ipart = (nx - 2 - iq + nx) % nx;
                        u_n = -u[(ny - 1) * nx + ipart];
                    } else {
                        u_n = 0.0;
                    }
                    double dudy = (u_n - u[qidx]) / dyq[qidx];
                    double dvdx = (v[jq * nx + iqp] - v[qidx]) / dxq[qidx];
                    double e12c = 0.5 * (dudy + dvdx);
                    e12_sq_sum += e12c * e12c;
                }
            }
        }
        double e12_sq = 0.25 * e12_sq_sum;
        double delta = sqrt(div * div + inv_e2 * (shear_t * shear_t + 4.0 * e12_sq) + delta_min2);
        double zeta = Pi / (2.0 * delta);
        double eta = zeta * inv_e2;
        double Pr = Pi * delta / (delta + delta_min);

        s1[idx] += inv_alpha * (2.0 * zeta * div - Pr - s1[idx]);
        s2[idx] += inv_alpha * (2.0 * eta * shear_t - s2[idx]);
        }
    } else {
        s1[idx] = 0.0;
        s2[idx] = 0.0;
    }

    // Shear stress s12 at q(j, i)
    if (qmask[idx]) {
        // no ice strength at the corner (P == 0 in its wet T-cells): eta_q = 0, so the update below is the
        // stress's relaxation alone; it is taken without the strain rate, the same arithmetic as the full
        // update (2 eta_q e12 = 0 for any finite e12)
        double P_sum = 0.0;
        int cnt = 0;
        int jn = (j < ny - 1) ? (j + 1) : (ny - 1);
        int i_nw = (j < ny - 1) ? i : (nx - 1 - i);
        int i_ne = (j < ny - 1) ? ip : (nx - 1 - ip);
        int t_idx[4] = { j * nx + i, j * nx + ip, jn * nx + i_nw, jn * nx + i_ne };
        for (int k = 0; k < 4; ++k) {
            if (j == ny - 1 && !tripolar && k >= 2) continue;
            if (wet[t_idx[k]]) {
                P_sum += P[t_idx[k]];
                cnt += 1;
            }
        }
        if (P_sum == 0.0) {
            s12[idx] = (s12[idx] != 0.0) ? (s12[idx] - inv_alpha * s12[idx]) : 0.0;
        } else {
            double u_n;
            if (j < ny - 1) {
                u_n = u[(j + 1) * nx + i];
            } else if (tripolar) {
                int ipart = (nx - 2 - i + nx) % nx;
                u_n = -u[(ny - 1) * nx + ipart];
            } else {
                u_n = 0.0;
            }
            double e12 = 0.5 * ((u_n - u[idx]) / dyq[idx] + (v[j * nx + ip] - v[idx]) / dxq[idx]);
            double Pq = (cnt > 0) ? (P_sum / cnt) : 0.0;
            double delta_q = sqrt(inv_e2 * 4.0 * e12 * e12 + delta_min2);
            double eta_q = (Pq / (2.0 * delta_q)) * inv_e2;
            s12[idx] += inv_alpha * (2.0 * eta_q * e12 - s12[idx]);
        }
    } else {
        s12[idx] = 0.0;
    }
}
'''

_MEVP_VEL_SRC = r'''
extern "C" __global__
void mevp_vel_step(
    const double* __restrict__ u_in,
    const double* __restrict__ v_in,
    const double* __restrict__ u_n,
    const double* __restrict__ v_n,
    const double* __restrict__ u_o,
    const double* __restrict__ v_o,
    const double* __restrict__ s1,
    const double* __restrict__ s2,
    const double* __restrict__ s12,
    const double* __restrict__ mass_u,
    const double* __restrict__ mass_v,
    const double* __restrict__ fu,
    const double* __restrict__ fv,
    const double* __restrict__ rhs_u,
    const double* __restrict__ rhs_v,
    const double* __restrict__ dxu,
    const double* __restrict__ dyu,
    const double* __restrict__ dxv,
    const double* __restrict__ dyv,
    const unsigned char* __restrict__ umask,
    const unsigned char* __restrict__ vmask,
    double* __restrict__ u_out,
    double* __restrict__ v_out,
    int ny, int nx, int tripolar,
    double dt, double beta_evp, double rho_c_io, double min_mass
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int total = ny * nx;
    if (idx >= total) return;
    int j = idx / nx;
    int i = idx - j * nx;
    int im = (i == 0) ? (nx - 1) : (i - 1);
    int ip = (i == nx - 1) ? 0 : (i + 1);

    // Update U(j, i)
    if (umask[idx] && mass_u[idx] > min_mass) {
        double m = mass_u[idx];
        double s11_w = 0.5 * (s1[idx] + s2[idx]);
        double s11_e = 0.5 * (s1[j * nx + ip] + s2[j * nx + ip]);
        double s12_s = (j > 0) ? s12[(j - 1) * nx + i] : 0.0;
        double div_sx = (s11_e - s11_w) / dxu[idx] + (s12[idx] - s12_s) / dyu[idx];

        // v interpolated to U(j, i)
        double v00 = v_in[idx];
        double v01 = v_in[j * nx + ip];
        double v10 = (j > 0) ? v_in[(j - 1) * nx + i] : 0.0;
        double v11 = (j > 0) ? v_in[(j - 1) * nx + ip] : 0.0;
        double v_at_u = 0.25 * (v00 + v01 + v10 + v11);
        double vo_at_u = 0.25 * (v_o[idx] + v_o[j * nx + ip]
                                 + ((j > 0) ? (v_o[(j - 1) * nx + i] + v_o[(j - 1) * nx + ip]) : 0.0));
        double du = u_o[idx] - u_in[idx];
        double dv = vo_at_u - v_at_u;
        double Cw = rho_c_io * sqrt(du * du + dv * dv + 1.0e-8);

        double bm_dt = beta_evp * m / dt;
        double m_dt = m / dt;
        double num = bm_dt * u_in[idx] + m_dt * u_n[idx] + Cw * u_o[idx]
                     + m * fu[idx] * v_at_u + rhs_u[idx] + div_sx;
        u_out[idx] = num / (bm_dt + m_dt + Cw);
    } else {
        u_out[idx] = 0.0;
    }

    // Update V(j, i)
    if (vmask[idx] && mass_v[idx] > min_mass) {
        double m = mass_v[idx];
        double s22_s = 0.5 * (s1[idx] - s2[idx]);
        double s22_n;
        if (j < ny - 1) {
            int jn_idx = (j + 1) * nx + i;
            s22_n = 0.5 * (s1[jn_idx] - s2[jn_idx]);
        } else if (tripolar) {
            int jn_idx = (ny - 1) * nx + (nx - 1 - i);
            s22_n = 0.5 * (s1[jn_idx] - s2[jn_idx]);
        } else {
            s22_n = s22_s;
        }
        double div_sy = (s12[idx] - s12[j * nx + im]) / dxv[idx] + (s22_n - s22_s) / dyv[idx];

        // u interpolated to V(j, i)
        double u_sw = u_in[j * nx + im];
        double u_se = u_in[idx];
        double u_nw, u_ne;
        double uo_nw, uo_ne;
        if (j < ny - 1) {
            u_nw = u_in[(j + 1) * nx + im];
            u_ne = u_in[(j + 1) * nx + i];
            uo_nw = u_o[(j + 1) * nx + im];
            uo_ne = u_o[(j + 1) * nx + i];
        } else if (tripolar) {
            int pm = (nx - 2 - im + nx) % nx;
            int pi = (nx - 2 - i + nx) % nx;
            u_nw = -u_in[(ny - 1) * nx + pm];
            u_ne = -u_in[(ny - 1) * nx + pi];
            uo_nw = -u_o[(ny - 1) * nx + pm];
            uo_ne = -u_o[(ny - 1) * nx + pi];
        } else {
            u_nw = 0.0; u_ne = 0.0; uo_nw = 0.0; uo_ne = 0.0;
        }
        double u_at_v = 0.25 * (u_sw + u_se + u_nw + u_ne);
        double uo_at_v = 0.25 * (u_o[j * nx + im] + u_o[idx] + uo_nw + uo_ne);
        double du = uo_at_v - u_at_v;
        double dv = v_o[idx] - v_in[idx];
        double Cw = rho_c_io * sqrt(du * du + dv * dv + 1.0e-8);

        double bm_dt = beta_evp * m / dt;
        double m_dt = m / dt;
        double num = bm_dt * v_in[idx] + m_dt * v_n[idx] + Cw * v_o[idx]
                     - m * fv[idx] * u_at_v + rhs_v[idx] + div_sy;
        v_out[idx] = num / (bm_dt + m_dt + Cw);
    } else {
        v_out[idx] = 0.0;
    }
}
'''

_MEVP_FOLD_V_SRC = r'''
extern "C" __global__
void mevp_fold_v_q(double* __restrict__ v, double* __restrict__ s12, int ny, int nx) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= nx) return;
    int base = (ny - 1) * nx;
    int ip = nx - 1 - i;
    if (i < ip) {
        double a = 0.5 * (v[base + i] - v[base + ip]);
        v[base + i] = a;
        v[base + ip] = -a;
    }
    int iq = (nx - 2 - i + nx) % nx;
    if (i < iq) {
        double qm = 0.5 * (s12[base + i] + s12[base + iq]);
        s12[base + i] = qm;
        s12[base + iq] = qm;
    }
}
'''


class SeaIceMEVP:
    """5-category Bitz-Lipscomb + C-grid mEVP dynamic sea-ice model."""

    def __init__(self, grid, params: SeaIceMEVPParams | None = None, xp=np):
        self.grid = grid
        self.p = params or SeaIceMEVPParams()
        self.xp = xp
        self.tripolar = bool(getattr(grid, "tripolar", False))
        self.g = grid.on(xp)
        self.ny, self.nx = grid.ny, grid.nx
        self.u_partner = u_fold_indices(self.nx, xp) if self.tripolar else None
        self.sal_layers = xp.asarray(S_ICE_LAYERS[: self.p.nlay], dtype=xp.float64)
        self._kernels = None
        self._kernels_f32 = None
        #: GPUWM_OCEAN_FAST_CUDA (on by default on a tripolar grid, =0 and strict numerics take the earlier
        #: kernels; fast_switches.py): the mEVP subcycles of
        #: the CUDA path are captured once per stream and parameter set and replayed as one CUDA graph (the
        #: same kernels in the same order on the same inputs, so the same bytes; ``mevp_graph_used`` counts
        #: the replays), and the advection, ridging and rebinning and thermodynamics of the five categories
        #: run as fused kernels (_fused_step_kernels.py).  With ARWEN_OCEAN_MIXED_PREC=1 as well the replayed
        #: subcycles are binary32.
        self.fast_cuda = xp.__name__ == "cupy" and fast_cuda_on(default=self.tripolar)
        self.mixed_prec = self.fast_cuda and mixed_prec_on()
        if self.fast_cuda:
            refuse_under_strict()
        self._mevp_graphs = {}
        self._mevp_graph_lock = threading.Lock()
        self.mevp_graph_used = 0
        if xp.__name__ == "cupy" and self.p.use_cuda_kernel:
            self._compile_cuda(xp)

    def _compile_cuda(self, cp):
        self._kernels = (
            cp.RawKernel(_MEVP_STRESS_SRC, "mevp_stress_step"),
            cp.RawKernel(_MEVP_VEL_SRC, "mevp_vel_step"),
            cp.RawKernel(_MEVP_FOLD_V_SRC, "mevp_fold_v_q"),
        )

    def _get_kernels_f32(self, cp):
        """The three mEVP kernels in binary32 (ARWEN_OCEAN_MIXED_PREC=1), built from the same sources."""
        if self._kernels_f32 is None:
            import re as _re
            def _f32_src(src: str) -> str:
                out = _re.sub(r'\bdouble\b', 'float', src)
                out = _re.sub(r'\bsqrt\(', 'sqrtf(', out)
                out = _re.sub(r'\bfabs\(', 'fabsf(', out)
                out = _re.sub(r'\bfmax\(', 'fmaxf(', out)
                out = _re.sub(r'\bfmin\(', 'fminf(', out)
                out = _re.sub(r'(?<![A-Za-z0-9_])(\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![fFlL0-9A-Za-z_])', r'\1f', out)
                return out
            self._kernels_f32 = (
                cp.RawKernel(_f32_src(_MEVP_STRESS_SRC), "mevp_stress_step"),
                cp.RawKernel(_f32_src(_MEVP_VEL_SRC), "mevp_vel_step"),
                cp.RawKernel(_f32_src(_MEVP_FOLD_V_SRC), "mevp_fold_v_q"),
            )
        return self._kernels_f32

    def _mevp_graph_solve(self, cp, static, P, mass_u, mass_v, rhs_u, rhs_v, u_o, v_o, u_n, v_n,
                          s1, s2, s12, consts):
        """The CUDA path's subcycle loop as one captured graph (opt-in).  Returns None, and the caller runs the
        loop, when the capture is refused by the driver (a stream that cannot capture)."""
        p = self.p
        ny, nx = self.ny, self.nx
        inv_e2, dmin2, dmin, inv_alpha, rho_cio = consts
        use_f32 = self.mixed_prec
        dt_dtype = cp.float32 if use_f32 else cp.float64
        cast_s = np.float32 if use_f32 else float
        key = (int(cp.cuda.Device().id), int(cp.cuda.get_current_stream().ptr), int(p.n_subcycles),
               float(p.dt), float(p.beta_evp), float(rho_cio), float(p.min_ice_mass), inv_e2, dmin2, dmin,
               inv_alpha, use_f32)
        with self._mevp_graph_lock:
            entry = self._mevp_graphs.get(key)
        if entry is None:
            dxt, dyt, dxu, dyu, dxv, dyv, dxq, dyq, fu, fv, wet, um, vm, qmask = static
            st = {name: cp.ascontiguousarray(a, dtype=dt_dtype) for name, a in (
                ("dxt", dxt), ("dyt", dyt), ("dxu", dxu), ("dyu", dyu), ("dxv", dxv), ("dyv", dyv),
                ("dxq", dxq), ("dyq", dyq), ("fu", fu), ("fv", fv))}
            st.update(wet_u8=cp.ascontiguousarray(wet.astype(cp.uint8)),
                      um_u8=cp.ascontiguousarray(um.astype(cp.uint8)),
                      vm_u8=cp.ascontiguousarray(vm.astype(cp.uint8)),
                      qm_u8=cp.ascontiguousarray(qmask.astype(cp.uint8)))
            ws = {name: cp.empty((ny, nx), dtype=dt_dtype)
                  for name in ("P", "mu", "mv", "ru", "rv", "uo", "vo", "u_n", "v_n", "u_a", "v_a", "u_b", "v_b",
                               "s1", "s2", "s12")}
            k_stress, k_vel, k_fold = self._get_kernels_f32(cp) if use_f32 else self._kernels
            threads = 256
            blocks = (ny * nx + threads - 1) // threads
            blocks_x = (nx + threads - 1) // threads
            trip_i = 1 if self.tripolar else 0
            cp.cuda.get_current_stream().synchronize()
            cap = cp.cuda.Stream(non_blocking=True)
            graph, capturing = None, False
            try:
                with cap:
                    cap.begin_capture()
                    capturing = True
                    u_cur, u_nxt, v_cur, v_nxt = ws["u_a"], ws["u_b"], ws["v_a"], ws["v_b"]
                    for _ in range(int(p.n_subcycles)):
                        k_stress((blocks,), (threads,),
                                 (u_cur, v_cur, ws["P"], st["dxt"], st["dyt"], st["dxq"], st["dyq"], st["wet_u8"],
                                  st["qm_u8"], ws["s1"], ws["s2"], ws["s12"], ny, nx, trip_i,
                                  cast_s(inv_e2), cast_s(dmin2), cast_s(dmin), cast_s(inv_alpha)))
                        if self.tripolar:
                            k_fold((blocks_x,), (threads,), (v_cur, ws["s12"], ny, nx))
                        k_vel((blocks,), (threads,),
                              (u_cur, v_cur, ws["u_n"], ws["v_n"], ws["uo"], ws["vo"], ws["s1"], ws["s2"],
                               ws["s12"], ws["mu"], ws["mv"], st["fu"], st["fv"], ws["ru"], ws["rv"], st["dxu"],
                               st["dyu"], st["dxv"], st["dyv"], st["um_u8"], st["vm_u8"], u_nxt, v_nxt, ny, nx,
                               trip_i, cast_s(p.dt), cast_s(p.beta_evp), cast_s(rho_cio), cast_s(p.min_ice_mass)))
                        if self.tripolar:
                            k_fold((blocks_x,), (threads,), (v_nxt, ws["s12"], ny, nx))
                        u_cur, u_nxt = u_nxt, u_cur
                        v_cur, v_nxt = v_nxt, v_cur
                    graph = cap.end_capture()
                    capturing = False
            except cp.cuda.runtime.CUDARuntimeError:
                graph = None
            finally:
                if capturing:
                    try:
                        cap.end_capture()
                    except Exception:
                        pass
            if graph is None:
                return None
            entry = {"ws": ws, "st": st, "graph": graph, "lock": threading.Lock(),
                     "final_b": int(p.n_subcycles) % 2 == 1}
            with self._mevp_graph_lock:
                if len(self._mevp_graphs) >= 8:
                    self._mevp_graphs.clear()
                self._mevp_graphs[key] = entry
        ws = entry["ws"]
        with entry["lock"]:
            for name, a in (("P", P), ("mu", mass_u), ("mv", mass_v), ("ru", rhs_u), ("rv", rhs_v), ("uo", u_o),
                            ("vo", v_o), ("u_n", u_n), ("v_n", v_n), ("u_a", u_n), ("v_a", v_n), ("s1", s1),
                            ("s2", s2), ("s12", s12)):
                cp.copyto(ws[name], a.astype(dt_dtype, copy=False) if use_f32 else a)
            entry["graph"].launch(cp.cuda.get_current_stream())
            b = entry["final_b"]
            if use_f32:
                out = ((ws["u_b"] if b else ws["u_a"]).astype(cp.float64, copy=True),
                       (ws["v_b"] if b else ws["v_a"]).astype(cp.float64, copy=True),
                       ws["s1"].astype(cp.float64, copy=True),
                       ws["s2"].astype(cp.float64, copy=True),
                       ws["s12"].astype(cp.float64, copy=True))
            else:
                out = (ws["u_b"] if b else ws["u_a"]).copy(), (ws["v_b"] if b else ws["v_a"]).copy(), \
                    ws["s1"].copy(), ws["s2"].copy(), ws["s12"].copy()
        self.mevp_graph_used += 1
        return out

    # -- grid shifts (automatically tripolar-aware!) --------------------------
    def _ex(self, a):
        return self.xp.roll(a, -1, axis=-1)

    def _wx(self, a):
        return self.xp.roll(a, 1, axis=-1)

    def _sj(self, a):
        out = self.xp.zeros_like(a)
        out[..., 1:, :] = a[..., :-1, :]
        return out

    def _nj_t(self, a):
        if self.tripolar:
            return nj_t(a, self.xp)
        out = self.xp.zeros_like(a)
        out[..., :-1, :] = a[..., 1:, :]
        return out

    def _nj2_t(self, a):
        if self.tripolar:
            return nj2_t(a, self.xp)
        out = self.xp.zeros_like(a)
        if a.shape[-2] >= 3:
            out[..., :-2, :] = a[..., 2:, :]
        return out

    def _nj_u_vec(self, a):
        if self.tripolar:
            return nj_u_vec(a, self.u_partner, self.xp)
        out = self.xp.zeros_like(a)
        out[..., :-1, :] = a[..., 1:, :]
        return out

    def _nj_u_scalar(self, a):
        if self.tripolar:
            return nj_u_scalar(a, self.u_partner, self.xp)
        out = self.xp.zeros_like(a)
        out[..., :-1, :] = a[..., 1:, :]
        return out

    def _nj_v_scalar(self, a):
        if self.tripolar:
            return nj_v_scalar(a, self.xp)
        out = self.xp.zeros_like(a)
        out[..., :-1, :] = a[..., 1:, :]
        return out

    # -- state creation & conservation accounting -----------------------------
    def new_state(
        self,
        a_cat=None,
        v_cat=None,
        vs_cat=None,
        t_ice_c: float = -5.0,
        t_snow_c: float = -8.0,
        u_ice=None,
        v_ice=None,
    ) -> dict:
        """Create a 5-category sea-ice state dict on ``self.xp``."""
        xp = self.xp
        nc, nl, ny, nx = self.p.ncat, self.p.nlay, self.ny, self.nx
        wet = self.g["wet"]
        a = xp.zeros((nc, ny, nx), dtype=xp.float64) if a_cat is None else xp.where(
            wet[None], xp.asarray(a_cat, dtype=xp.float64), 0.0)
        v = xp.zeros((nc, ny, nx), dtype=xp.float64) if v_cat is None else xp.where(
            wet[None], xp.asarray(v_cat, dtype=xp.float64), 0.0)
        vs = xp.zeros((nc, ny, nx), dtype=xp.float64) if vs_cat is None else xp.where(
            wet[None], xp.asarray(vs_cat, dtype=xp.float64), 0.0)

        # Initialize 4-layer Bitz-Lipscomb ice enthalpies and snow enthalpies
        e_ice = xp.zeros((nc, nl, ny, nx), dtype=xp.float64)
        for l in range(nl):
            ql = ice_specific_enthalpy(t_ice_c, float(S_ICE_LAYERS[l]), xp)
            e_ice[:, l] = (v / nl) * ql
        q_sn = snow_specific_enthalpy(t_snow_c, xp)
        e_snow = vs * q_sn
        t_sf = xp.where(a > 0.0, float(t_ice_c), 0.0)
        a_pond = xp.zeros((nc, ny, nx), dtype=xp.float64)
        h_pond = xp.zeros((nc, ny, nx), dtype=xp.float64)

        ui = xp.zeros((ny, nx), dtype=xp.float64) if u_ice is None else xp.asarray(u_ice, dtype=xp.float64)
        vi = xp.zeros((ny, nx), dtype=xp.float64) if v_ice is None else xp.asarray(v_ice, dtype=xp.float64)
        if self.tripolar:
            vi = project_v_fold(vi, xp)

        st = {
            "a_cat": a,
            "v_cat": v,
            "vs_cat": vs,
            "e_ice": e_ice,
            "e_snow": e_snow,
            "t_sf": t_sf,
            "a_pond": a_pond,
            "h_pond": h_pond,
            "u_ice": ui,
            "v_ice": vi,
            "sig1": xp.zeros((ny, nx), dtype=xp.float64),
            "sig2": xp.zeros((ny, nx), dtype=xp.float64),
            "sig12": xp.zeros((ny, nx), dtype=xp.float64),
            "ice_books": xp.zeros(len(ICE_BOOKS), dtype=xp.float64),
        }
        e0, v0, vs0, s0 = self.contents(st)
        b = np.zeros(len(ICE_BOOKS), dtype=np.float64)
        b[ICE_BOOKS.index("energy0_j")] = e0
        b[ICE_BOOKS.index("volume0_m3")] = v0
        b[ICE_BOOKS.index("snow_vol0_m3")] = vs0
        b[ICE_BOOKS.index("salt0_psum3")] = s0
        st["ice_books"] = xp.asarray(b)
        return st

    def contents(self, st: dict) -> tuple[float, float, float, float]:
        """Return ``(total_energy_J, total_ice_vol_m3, total_snow_vol_m3, total_salt_psum3)``."""
        xp = self.xp
        area = self.g["area"] * self.g["wet"]
        e_cell = st["e_ice"].sum(axis=(0, 1)) + st["e_snow"].sum(axis=0)
        v_cell = st["v_cat"].sum(axis=0)
        vs_cell = st["vs_cat"].sum(axis=0)
        e_tot = float((e_cell * area).sum())
        v_tot = float((v_cell * area).sum())
        vs_tot = float((vs_cell * area).sum())
        s_tot = v_tot * (RHO_ICE / RHO0) * S_ICE_MEAN
        return e_tot, v_tot, vs_tot, s_tot

    def diagnostics(self, st: dict) -> dict:
        """Aggregate ice concentration, thickness, snow, albedo, and conservation residuals."""
        xp = self.xp
        a_tot = st["a_cat"].sum(axis=0)
        v_tot = st["v_cat"].sum(axis=0)
        vs_tot = st["vs_cat"].sum(axis=0)
        area = self.g["area"] * self.g["wet"]
        e_tot, v_m3, vs_m3, s_tot = self.contents(st)
        b = st["ice_books"].get() if hasattr(st["ice_books"], "get") else np.asarray(st["ice_books"])
        ii = ICE_BOOKS.index
        scale_e = max(abs(e_tot), abs(b[ii("energy0_j")]), abs(b[ii("energy_sources_j")]), 1.0)
        scale_v = max(abs(v_m3), abs(b[ii("volume0_m3")]), abs(b[ii("volume_sources_m3")]), 1.0)
        return {
            "ice_extent_m2": float(((a_tot >= 0.15) * area).sum()),
            "ice_area_m2": float((a_tot * area).sum()),
            "ice_volume_m3": v_m3,
            "snow_volume_m3": vs_m3,
            "max_concentration": float(a_tot.max()),
            "max_thickness_m": float((v_tot / xp.maximum(a_tot, 1.0e-6)).max()) if v_m3 > 0 else 0.0,
            "max_speed_m_s": float(max(float(xp.abs(st["u_ice"]).max()), float(xp.abs(st["v_ice"]).max()))),
            "cat_volumes_m3": [float((st["v_cat"][n] * area).sum()) for n in range(self.p.ncat)],
            "energy_residual_rel": (e_tot - b[ii("energy0_j")] - b[ii("energy_sources_j")]) / scale_e,
            "volume_residual_rel": (v_m3 - b[ii("volume0_m3")] - b[ii("volume_sources_m3")]) / scale_v,
            "ridging_events": float(b[ii("ridging_events")]),
        }

    # -- 1. mEVP Dynamical Momentum Solver -----------------------------------
    def _solve_mevp(self, st, taux_air, tauy_air, u_ocn, v_ocn, eta):
        """Solve mEVP sea-ice momentum on the Arakawa C-grid (with exact tripolar north fold)."""
        xp, p, g = self.xp, self.p, self.g
        ny, nx = self.ny, self.nx
        wet = g["wet"]
        um = g["umask"][0]
        vm = g["vmask"][0]
        qmask = um & self._nj_u_scalar(um) & vm & self._ex(vm)

        a_tot = xp.clip(st["a_cat"].sum(axis=0), 0.0, 1.0)
        h_ice = st["v_cat"].sum(axis=0)
        h_snow = st["vs_cat"].sum(axis=0)
        mass_t = xp.where(wet, RHO_ICE * h_ice + RHO_SNOW * h_snow, 0.0)
        # Hibler (1979) ice strength P = P* h exp(-C(1 - A))
        P = xp.where(wet & (h_ice > 0.0), p.p_star * h_ice * xp.exp(-p.c_strength * (1.0 - a_tot)), 0.0)

        # Face masses & forcing terms
        mass_u = xp.where(um, 0.5 * (mass_t + self._ex(mass_t)), 0.0)
        mass_v = xp.where(vm, 0.5 * (mass_t + self._nj_t(mass_t)), 0.0)
        a_u = xp.where(um, 0.5 * (a_tot + self._ex(a_tot)), 0.0)
        a_v = xp.where(vm, 0.5 * (a_tot + self._nj_t(a_tot)), 0.0)

        # Broadcast 1D metrics (ny, 1) -> (ny, nx) if non-tripolar
        def _2d(arr):
            return xp.broadcast_to(arr, (ny, nx)).astype(xp.float64, copy=False)

        dxt, dyt = _2d(g["dxt"]), _2d(g["dyt"])
        dxu, dyu = _2d(g["dxu"]), _2d(g["dyu"])
        dxv, dyv = _2d(g["dxv"]), _2d(g["dyv"])
        dxq, dyq = _2d(g["dxq"]), _2d(g["dyq"])
        fu, fv = _2d(g["f_u"]), _2d(g["f_v"])

        # Air-ice stress (scaled by ice concentration) + sea-surface tilt
        taux_u = 0.5 * (taux_air + self._ex(taux_air))
        tauy_v = 0.5 * (tauy_air + self._nj_t(tauy_air))
        if self.tripolar:
            # On the north fold row, tauy_v must be anti-symmetric along the fold normal!
            # Since tauy_air is already rotated into local (+i, +j), at j=ny-1 local +j
            # opposes partner's +j, so average with -partner:
            tauy_v = tauy_v.copy()
            tauy_v[-1, :] = 0.5 * (tauy_air[-1, :] - tauy_air[-1, ::-1])
        tilt_u = -mass_u * GRAVITY * (self._ex(eta) - eta) / dxu
        tilt_v = -mass_v * GRAVITY * (self._nj_t(eta) - eta) / dyv
        rhs_u = xp.where(um, a_u * taux_u + tilt_u, 0.0)
        rhs_v = xp.where(vm, a_v * tauy_v + tilt_v, 0.0)
        if self.tripolar:
            rhs_v = project_v_fold(rhs_v, xp)

        u_n = st["u_ice"].astype(xp.float64, copy=True)
        v_n = st["v_ice"].astype(xp.float64, copy=True)
        u_o = xp.asarray(u_ocn, dtype=xp.float64)
        v_o = xp.asarray(v_ocn, dtype=xp.float64)
        s1 = st["sig1"].astype(xp.float64, copy=True)
        s2 = st["sig2"].astype(xp.float64, copy=True)
        s12 = st["sig12"].astype(xp.float64, copy=True)

        inv_e2 = 1.0 / (p.eccentricity ** 2)
        dmin = float(p.delta_min)
        dmin2 = dmin * dmin
        inv_alpha = 1.0 / float(p.alpha_evp)
        rho_cio = float(RHO0 * p.c_io)

        # Fast GPU path: fused CUDA C++ RawKernel (zero Python overhead inside 120 subcycles!)
        if (self._kernels is not None and xp.__name__ == "cupy"
                and self.fast_cuda):
            got = self._mevp_graph_solve(
                xp, (dxt, dyt, dxu, dyu, dxv, dyv, dxq, dyq, fu, fv, wet, um, vm, qmask),
                P, mass_u, mass_v, rhs_u, rhs_v, u_o, v_o, u_n, v_n, s1, s2, s12,
                (inv_e2, dmin2, dmin, inv_alpha, rho_cio))
            if got is not None:
                return got
        if self._kernels is not None and xp.__name__ == "cupy":
            k_stress, k_vel, k_fold = self._kernels
            dxt_c = xp.ascontiguousarray(dxt)
            dyt_c = xp.ascontiguousarray(dyt)
            dxu_c = xp.ascontiguousarray(dxu)
            dyu_c = xp.ascontiguousarray(dyu)
            dxv_c = xp.ascontiguousarray(dxv)
            dyv_c = xp.ascontiguousarray(dyv)
            dxq_c = xp.ascontiguousarray(dxq)
            dyq_c = xp.ascontiguousarray(dyq)
            fu_c = xp.ascontiguousarray(fu)
            fv_c = xp.ascontiguousarray(fv)
            wet_u8 = xp.ascontiguousarray(wet.astype(xp.uint8))
            um_u8 = xp.ascontiguousarray(um.astype(xp.uint8))
            vm_u8 = xp.ascontiguousarray(vm.astype(xp.uint8))
            qm_u8 = xp.ascontiguousarray(qmask.astype(xp.uint8))
            P_c = xp.ascontiguousarray(P)
            mu_c = xp.ascontiguousarray(mass_u)
            mv_c = xp.ascontiguousarray(mass_v)
            ru_c = xp.ascontiguousarray(rhs_u)
            rv_c = xp.ascontiguousarray(rhs_v)
            uo_c = xp.ascontiguousarray(u_o)
            vo_c = xp.ascontiguousarray(v_o)
            u_cur = xp.ascontiguousarray(u_n.copy())
            v_cur = xp.ascontiguousarray(v_n.copy())
            u_nxt = xp.empty_like(u_cur)
            v_nxt = xp.empty_like(v_cur)
            s1_c = xp.ascontiguousarray(s1)
            s2_c = xp.ascontiguousarray(s2)
            s12_c = xp.ascontiguousarray(s12)

            threads = 256
            blocks = (ny * nx + threads - 1) // threads
            blocks_x = (nx + threads - 1) // threads
            trip_i = 1 if self.tripolar else 0

            for _ in range(p.n_subcycles):
                k_stress(
                    (blocks,), (threads,),
                    (u_cur, v_cur, P_c, dxt_c, dyt_c, dxq_c, dyq_c, wet_u8, qm_u8,
                     s1_c, s2_c, s12_c, ny, nx, trip_i, inv_e2, dmin2, dmin, inv_alpha),
                )
                if self.tripolar:
                    k_fold((blocks_x,), (threads,), (v_cur, s12_c, ny, nx))
                k_vel(
                    (blocks,), (threads,),
                    (u_cur, v_cur, u_n, v_n, uo_c, vo_c, s1_c, s2_c, s12_c,
                     mu_c, mv_c, fu_c, fv_c, ru_c, rv_c, dxu_c, dyu_c, dxv_c, dyv_c,
                     um_u8, vm_u8, u_nxt, v_nxt, ny, nx, trip_i,
                     float(p.dt), float(p.beta_evp), rho_cio, float(p.min_ice_mass)),
                )
                if self.tripolar:
                    k_fold((blocks_x,), (threads,), (v_nxt, s12_c, ny, nx))
                u_cur, u_nxt = u_nxt, u_cur
                v_cur, v_nxt = v_nxt, v_cur
            return u_cur, v_cur, s1_c, s2_c, s12_c

        # Reference vectorized xp path (CPU & GPU fallback, exact same equations)
        u_cur = u_n.copy()
        v_cur = v_n.copy()
        # Precompute P at q-points (mean of surrounding wet T-cells)
        P_n = self._nj_t(P)
        wet_n = self._nj_t(wet).astype(xp.float64)
        w_f = wet.astype(xp.float64)
        cnt_q = w_f + self._ex(w_f) + wet_n + self._ex(wet_n)
        P_q = xp.where(cnt_q > 0, (P + self._ex(P) + P_n + self._ex(P_n)) / xp.maximum(cnt_q, 1.0), 0.0)
        vo_at_u = 0.25 * (v_o + self._ex(v_o) + self._sj(v_o) + self._ex(self._sj(v_o)))
        uo_n = self._nj_u_vec(u_o)
        uo_at_v = 0.25 * (self._wx(u_o) + u_o + self._wx(uo_n) + uo_n)

        active_u = um & (mass_u > p.min_ice_mass)
        active_v = vm & (mass_v > p.min_ice_mass)
        bm_u = p.beta_evp * mass_u / p.dt
        m_u = mass_u / p.dt
        bm_v = p.beta_evp * mass_v / p.dt
        m_v = mass_v / p.dt

        for _ in range(p.n_subcycles):
            e11 = (u_cur - self._wx(u_cur)) / dxt
            e22 = (v_cur - self._sj(v_cur)) / dyt
            e12 = xp.where(
                qmask,
                0.5 * ((self._nj_u_vec(u_cur) - u_cur) / dyq + (self._ex(v_cur) - v_cur) / dxq),
                0.0,
            )
            e12_sq_t = 0.25 * (e12 * e12 + self._wx(e12 * e12) + self._sj(e12 * e12) + self._wx(self._sj(e12 * e12)))
            div = e11 + e22
            sh_t = e11 - e22
            delta = xp.sqrt(div * div + inv_e2 * (sh_t * sh_t + 4.0 * e12_sq_t) + dmin2)
            zeta = P / (2.0 * delta)
            eta_v = zeta * inv_e2
            Pr = P * delta / (delta + dmin)
            s1 = xp.where(wet, s1 + inv_alpha * (2.0 * zeta * div - Pr - s1), 0.0)
            s2 = xp.where(wet, s2 + inv_alpha * (2.0 * eta_v * sh_t - s2), 0.0)
            delta_q = xp.sqrt(inv_e2 * 4.0 * e12 * e12 + dmin2)
            eta_q = (P_q / (2.0 * delta_q)) * inv_e2
            s12 = xp.where(qmask, s12 + inv_alpha * (2.0 * eta_q * e12 - s12), 0.0)
            if self.tripolar:
                s12 = project_q_fold(s12, self.u_partner, xp)

            s11 = 0.5 * (s1 + s2)
            s22 = 0.5 * (s1 - s2)
            div_sx = (self._ex(s11) - s11) / dxu + (s12 - self._sj(s12)) / dyu
            div_sy = (s12 - self._wx(s12)) / dxv + (self._nj_t(s22) - s22) / dyv

            v_at_u = 0.25 * (v_cur + self._ex(v_cur) + self._sj(v_cur) + self._ex(self._sj(v_cur)))
            Cw_u = rho_cio * xp.sqrt((u_o - u_cur) ** 2 + (vo_at_u - v_at_u) ** 2 + 1.0e-8)
            u_new = xp.where(
                active_u,
                (bm_u * u_cur + m_u * u_n + Cw_u * u_o + mass_u * fu * v_at_u + rhs_u + div_sx)
                / (bm_u + m_u + Cw_u),
                0.0,
            )

            u_n_vec = self._nj_u_vec(u_cur)
            u_at_v = 0.25 * (self._wx(u_cur) + u_cur + self._wx(u_n_vec) + u_n_vec)
            Cw_v = rho_cio * xp.sqrt((uo_at_v - u_at_v) ** 2 + (v_o - v_cur) ** 2 + 1.0e-8)
            v_new = xp.where(
                active_v,
                (bm_v * v_cur + m_v * v_n + Cw_v * v_o - mass_v * fv * u_at_v + rhs_v + div_sy)
                / (bm_v + m_v + Cw_v),
                0.0,
            )
            if self.tripolar:
                v_new = project_v_fold(v_new, xp)
            u_cur, v_cur = u_new, v_new

        return u_cur, v_cur, s1, s2, s12

    # -- 2. Conservative Flux-Limited Tripolar Advection ---------------------
    @staticmethod
    def _mc(r, xp):
        return xp.maximum(0.0, xp.minimum(xp.minimum(2.0 * r, 0.5 * (1.0 + r)), 2.0))

    def _advection_geometry(self, u_ice, v_ice, dt):
        """Velocity- and grid-only terms shared by all transported ice fields."""
        xp, g = self.xp, self.g
        um = g["umask"][0]
        vm = g["vmask"][0]
        area = g["area"]
        dyu = g["dyu"]
        dxv = g["dxv"]

        # Face volume-per-unit-height fluxes (m^2 s-1)
        Tx = xp.where(um, u_ice * dyu, 0.0)
        Ty = xp.where(vm, v_ice * dxv, 0.0)
        if self.tripolar:
            Ty = project_v_fold(Ty, xp)

        # Sub-step if the ice CFL > 0.45, counted from every face's OUTgoing transport (east, west, north,
        # south): a cell must not export more than it holds (with the east and north faces alone a cell draining
        # through all four went negative).  A non-finite CFL stops here, by name.
        outflow = (xp.maximum(Tx, 0.0) + xp.maximum(-self._wx(Tx), 0.0)
                   + xp.maximum(Ty, 0.0) + xp.maximum(-self._sj(Ty), 0.0))
        cfl = float(xp.max(xp.where(g["wet"], outflow * dt / xp.maximum(area, 1.0), 0.0)))
        if not math.isfinite(cfl):
            raise ValueError(f"sea-ice advection: non-finite ice CFL ({cfl})")
        nsub = max(1, int(math.ceil(cfl / 0.45)))
        dts = dt / nsub
        pos_x, pos_y = Tx >= 0.0, Ty >= 0.0
        area_x = xp.where(pos_x, area, self._ex(area))
        area_y = xp.where(pos_y, area, self._nj_t(area))
        cx = xp.minimum(xp.abs(Tx) * dts / xp.maximum(area_x, 1.0), 1.0)
        cy = xp.minimum(xp.abs(Ty) * dts / xp.maximum(area_y, 1.0), 1.0)
        x_faces = (Tx, pos_x, 0.5 * (1.0 - cx), self._wx(um), self._ex(um))
        y_faces = (Ty, pos_y, 0.5 * (1.0 - cy), self._sj(vm), self._nj_v_scalar(vm))
        return nsub, dts / area, x_faces, y_faces

    def _advect_2d(self, q, u_ice, v_ice, dt, *, geometry=None):
        """Conservative flux-limited (MC) 2D advection of scalar density ``q`` (..., ny, nx)
        by ice velocity (u_ice, v_ice) across the tripolar grid; leading category/layer
        dimensions broadcast.  ``geometry`` is ``_advection_geometry(u_ice, v_ice, dt)``,
        computed once and shared by every field moved with the same velocity and step.

        Flux conservation: sum(area * q_new) == sum(area * q) to FP64 rounding.
        """
        xp, g = self.xp, self.g
        if geometry is None:
            geometry = self._advection_geometry(u_ice, v_ice, dt)
        nsub, dts_over_area, x_faces, y_faces = geometry
        Tx, pos_x, x_coeff, um_w, um_e = x_faces
        Ty, pos_y, y_coeff, vm_s, vm_n = y_faces
        wet, um, vm = g["wet"], g["umask"][0], g["vmask"][0]
        ex, wx, nj, sj, nj2 = self._ex, self._wx, self._nj_t, self._sj, self._nj2_t

        out = q
        for _ in range(nsub):
            # X-fluxes
            qR = ex(out)
            up = xp.where(pos_x, out, qR)
            dn = xp.where(pos_x, qR, out)
            uu = xp.where(pos_x, xp.where(um_w, wx(out), out), xp.where(um_e, ex(qR), qR))
            dd = dn - up
            nz = xp.abs(dd) > 0.0
            r = (up - uu) / xp.where(nz, dd, 1.0)
            face_x = up + x_coeff * xp.where(nz, self._mc(r, xp), 0.0) * dd
            fx = xp.where(um, Tx * face_x, 0.0)

            # Y-fluxes (exact tripolar fold stencil including nj2!)
            qN = nj(out)
            up = xp.where(pos_y, out, qN)
            dn = xp.where(pos_y, qN, out)
            uu = xp.where(pos_y, xp.where(vm_s, sj(out), out), xp.where(vm_n, nj2(out), qN))
            dd = dn - up
            nz = xp.abs(dd) > 0.0
            r = (up - uu) / xp.where(nz, dd, 1.0)
            face_y = up + y_coeff * xp.where(nz, self._mc(r, xp), 0.0) * dd
            fy = xp.where(vm, Ty * face_y, 0.0)
            if self.tripolar:
                fy = project_v_fold(fy, xp)

            out = xp.where(wet, out - dts_over_area * (fx - wx(fx) + fy - sj(fy)), 0.0)
        return out

    # -- 3. Mechanical Ridging & Category Rebinning --------------------------
    def _ridge_and_rebin(self, a_cat, v_cat, vs_cat, e_ice, e_snow, a_pond, h_pond, *, t_sf=None):
        """Mechanical ridging (Thorndike et al. 1975 / Lipscomb et al. 2007)
        followed by exact category thickness rebinning.

        Guarantees sum(a_cat) <= 1 everywhere while conserving total ice volume,
        snow volume, ice enthalpy, and snow enthalpy to FP64 machine precision!
        """
        xp, p = self.xp, self.p
        nc = p.ncat
        a = xp.maximum(a_cat, 0.0)
        v = xp.maximum(v_cat, 0.0)
        vs = xp.maximum(vs_cat, 0.0)
        ei = e_ice.copy()
        es = e_snow.copy()
        tsf = xp.zeros_like(a) if t_sf is None else t_sf.copy()
        ap = a_pond.copy()
        hp = h_pond.copy()

        # Mechanical ridging wherever total ice area exceeds 1.0
        a_sum = a.sum(axis=0)
        excess = xp.maximum(a_sum - 1.0, 0.0)
        n_ridged = int((excess > 1.0e-12).sum())
        if p.ridging and n_ridged > 0:
            # Transfer thin-category area/volume/enthalpy into thicker categories
            # (Thorndike et al. 1975 / Lipscomb et al. 2007): ridged thickness
            # h_ridge = 0.5 * (h_n + 2 sqrt(H* h_n)) with H* = 25 m (bounded
            # magnification k_eff in [ridge_mult, 8.0]), so 0.4 m thin ice forms
            # realistic 2-3 m pressure ridges while conserving volume & enthalpy!
            rem = excess.copy()
            for n in range(nc - 1):
                h_n = xp.where(a[n] > 1.0e-12, v[n] / xp.maximum(a[n], 1.0e-12), 0.5)
                h_ridge = 0.5 * (h_n + 2.0 * xp.sqrt(25.0 * xp.maximum(h_n, 0.05)))
                k_ridge = xp.clip(h_ridge / xp.maximum(h_n, 0.05), float(p.ridge_mult), 8.0)
                max_close = a[n] * (1.0 - 1.0 / k_ridge)
                close = xp.minimum(rem, max_close)
                da_src = close / (1.0 - 1.0 / k_ridge)
                frac = xp.where(a[n] > 1.0e-15, xp.clip(da_src / xp.maximum(a[n], 1.0e-15), 0.0, 1.0), 0.0)
                # Move fraction `frac` of category n into destination category (n+2 or thickest)
                dst = min(n + 2, nc - 1)
                a_dst_old, da_dst = a[dst], da_src / k_ridge
                a_dst_new = a_dst_old + da_dst
                # (only where ice was moved: elsewhere the value is kept bit for bit)
                tsf[dst] = xp.where((da_dst > 0.0) & (a_dst_new > 1.0e-15),
                                    (tsf[dst] * a_dst_old + tsf[n] * da_dst) / xp.maximum(a_dst_new, 1.0e-15),
                                    tsf[dst])
                dv = frac * v[n]
                dvs = frac * vs[n]
                dei = frac[None] * ei[n]
                des = frac * es[n]
                a[n] = a[n] - da_src
                v[n] = v[n] - dv
                vs[n] = vs[n] - dvs
                ei[n] = ei[n] - dei
                es[n] = es[n] - des

                a[dst] = a[dst] + da_src / k_ridge
                v[dst] = v[dst] + dv
                vs[dst] = vs[dst] + dvs
                ei[dst] = ei[dst] + dei
                es[dst] = es[dst] + des
                rem = xp.maximum(rem - close, 0.0)
            # If thickest category alone still exceeds 1.0, compress its area to 1.0
            # (thickest category has unbounded upper thickness, so volume & enthalpy stay exact!)
            a_sum2 = a.sum(axis=0)
            over = a_sum2 > 1.0
            a[-1] = xp.where(over, xp.maximum(a[-1] - (a_sum2 - 1.0), 0.0), a[-1])

        # Contents with no area: the rebinning below keeps a category only where it has both
        # area and volume (has = a > 0 & v > 0), so ice volume, snow and enthalpy held with no
        # area left the books.  Three routes make them: frazil under a full cover with no
        # Category 0 ice, a category's area advected to zero or below (its area and volume move
        # separately), the thickest category compressed to zero above.  They join the categories
        # of the cell that have ice, shared by area; a cell with none forms new ice
        # h_frazil_new_m thick in Category 0.  Every cell without such contents is untouched.
        kept = (a > 0.0) & (v > 0.0)
        stray = ~kept & ((v > 0.0) | (vs > 0.0) | (es != 0.0) | (ei != 0.0).any(axis=1))
        cell = stray.any(axis=0)
        sv = xp.where(stray, v, 0.0).sum(axis=0)
        svs = xp.where(stray, vs, 0.0).sum(axis=0)
        sei = xp.where(stray[:, None], ei, 0.0).sum(axis=0)
        ses = xp.where(stray, es, 0.0).sum(axis=0)
        a_kept = xp.where(kept, a, 0.0)
        den = a_kept.sum(axis=0)
        lone = cell & (den <= 0.0) & (sv > 0.0)
        share = a_kept / xp.where(den > 0.0, den, 1.0)
        share[0] = xp.where(lone, 1.0, share[0])
        a[0] = xp.where(lone, xp.minimum(sv / p.h_frazil_new_m, 1.0), a[0])
        v = xp.where(cell, xp.where(stray, 0.0, v) + sv * share, v)
        vs = xp.where(cell, xp.where(stray, 0.0, vs) + svs * share, vs)
        es = xp.where(cell, xp.where(stray, 0.0, es) + ses * share, es)
        ei = xp.where(cell[None, None], xp.where(stray[:, None], 0.0, ei) + sei[None] * share[:, None], ei)

        # Category thickness rebinning: move any category whose mean thickness h = v/a
        # has crossed into another thickness bin, conserving a, v, vs, ei, es identically.
        bounds = p.cat_bounds_m
        a_new = xp.zeros_like(a)
        v_new = xp.zeros_like(v)
        vs_new = xp.zeros_like(vs)
        ei_new = xp.zeros_like(ei)
        es_new = xp.zeros_like(es)
        tsf_new = xp.zeros_like(tsf)
        tsf_one = xp.zeros_like(tsf)
        n_in = xp.zeros(a.shape, dtype=xp.int32)
        ap_new = xp.zeros_like(ap)
        hp_new = xp.zeros_like(hp)

        for n in range(nc):
            has = (a[n] > 0.0) & (v[n] > 0.0)
            h_n = xp.where(has, v[n] / xp.maximum(a[n], 1.0e-30), 0.0)
            for m in range(nc):
                lo, hi = bounds[m], bounds[m + 1]
                if m == 0:
                    in_bin = has & (h_n < hi)
                elif m == nc - 1:
                    in_bin = has & (h_n >= lo)
                else:
                    in_bin = has & (h_n >= lo) & (h_n < hi)
                a_new[m] = a_new[m] + xp.where(in_bin, a[n], 0.0)
                v_new[m] = v_new[m] + xp.where(in_bin, v[n], 0.0)
                vs_new[m] = vs_new[m] + xp.where(in_bin, vs[n], 0.0)
                ei_new[m] = ei_new[m] + xp.where(in_bin[None], ei[n], 0.0)
                es_new[m] = es_new[m] + xp.where(in_bin, es[n], 0.0)
                tsf_new[m] = tsf_new[m] + xp.where(in_bin, tsf[n] * a[n], 0.0)
                tsf_one[m] = xp.where(in_bin, tsf[n], tsf_one[m])
                n_in[m] = n_in[m] + in_bin
                ap_new[m] = ap_new[m] + xp.where(in_bin, ap[n] * a[n], 0.0)
                hp_new[m] = hp_new[m] + xp.where(in_bin, hp[n] * a[n], 0.0)

        ap_new = xp.where(a_new > 1.0e-15, ap_new / xp.maximum(a_new, 1.0e-15), 0.0)
        hp_new = xp.where(a_new > 1.0e-15, hp_new / xp.maximum(a_new, 1.0e-15), 0.0)
        if t_sf is None:
            return a_new, v_new, vs_new, ei_new, es_new, ap_new, hp_new, n_ridged
        # a bin that took one category keeps that category's value bit for bit; a bin that took several takes
        # their area-weighted mean; an emptied bin has none
        tsf_new = xp.where(n_in == 1, tsf_one,
                           xp.where(a_new > 1.0e-15, tsf_new / xp.maximum(a_new, 1.0e-15), 0.0))
        return a_new, v_new, vs_new, ei_new, es_new, tsf_new, ap_new, hp_new, n_ridged

    # -- 4. 5-Category 4-Layer Bitz-Lipscomb Thermodynamics ------------------
    def _thermodynamics(
        self, a_cat, v_cat, vs_cat, e_ice, e_snow, t_sf, a_pond, h_pond,
        *, t_ocn_c, s_ocn, f_sw_down, f_lw_down, t_air_c, q_sens_lat_up,
        snowfall_kg_m2_s, frazil_j_m2, u_rel, dt,
    ):
        """Advance 5-category 4-layer Bitz-Lipscomb thermodynamics with melt ponds,
        snow cover, top/basal/lateral melt, and frazil accretion.

        Returns updated category arrays PLUS exact ocean coupling terms:
        ``q_ocn_delta_j_m2`` (J m-2 into ocean, negative = heat taken from ocean),
        ``ice_vol_change_m`` (m net ice volume change, > 0 = freezing -> brine rejection),
        ``fw_to_ocn_kg_m2`` (kg m-2 freshwater into ocean from melting/snowmelt),
        ``atm_energy_in_j_m2`` (exact atmospheric + snowfall energy entering ice).
        """
        xp, p, g = self.xp, self.p, self.g
        nc, nl = p.ncat, p.nlay
        wet = g["wet"]
        t_freeze = ice_melting_temp(s_ocn)
        ustar_io = xp.maximum(math.sqrt(p.c_io) * u_rel, p.ustar_io_min)
        # Ocean-to-ice basal heat flux potential (W m-2 per m2 of ice, >= 0)
        f_bot_pot = xp.where(wet, RHO0 * CP0 * p.ch_io * ustar_io * xp.maximum(t_ocn_c - t_freeze, 0.0), 0.0)

        a = a_cat.copy()
        v = v_cat.copy()
        vs = vs_cat.copy()
        ei = e_ice.copy()
        es = e_snow.copy()
        tsf = t_sf.copy()
        ap = a_pond.copy()
        hp = h_pond.copy()

        q_ocn_delta = xp.zeros((self.ny, self.nx), dtype=xp.float64)
        atm_energy_in = xp.zeros((self.ny, self.nx), dtype=xp.float64)
        snow_dep_kg_m2 = xp.zeros((self.ny, self.nx), dtype=xp.float64)
        v_before = v.sum(axis=0)
        vs_before = vs.sum(axis=0)

        for n in range(nc):
            has = wet & (a[n] > 1.0e-12) & (v[n] > 1.0e-12)
            a_safe = xp.where(has, a[n], 1.0)
            h_i = xp.where(has, v[n] / a_safe, 0.0)
            h_s = xp.where(has, vs[n] / a_safe, 0.0)

            # Snowfall deposition onto ice-covered fraction a[n]
            dhs_fall = xp.where(has, xp.maximum(snowfall_kg_m2_s, 0.0) * dt / RHO_SNOW, 0.0)
            t_fall = xp.minimum(xp.where(has, t_air_c, 0.0), 0.0)
            q_fall = snow_specific_enthalpy(t_fall, xp)
            dvs_fall = xp.where(has, a[n] * dhs_fall, 0.0)
            vs[n] = vs[n] + dvs_fall
            snow_dep_kg_m2 = snow_dep_kg_m2 + RHO_SNOW * dvs_fall
            e_snow_fall = xp.where(has, dvs_fall * q_fall, 0.0)
            es[n] = es[n] + e_snow_fall
            atm_energy_in = atm_energy_in + e_snow_fall
            h_s = xp.where(has, vs[n] / a_safe, 0.0)

            # Layer temperatures from Bitz-Lipscomb enthalpy
            dz_i = xp.maximum(h_i / nl, 1.0e-6)
            t_lay = xp.zeros((nl, self.ny, self.nx), dtype=xp.float64)
            q_lay = xp.zeros((nl, self.ny, self.nx), dtype=xp.float64)
            for l in range(nl):
                q_lay[l] = xp.where(has, ei[n, l] / xp.maximum(v[n] / nl, 1.0e-15), 0.0)
                t_lay[l] = xp.where(has, ice_temp_from_enthalpy(q_lay[l], float(S_ICE_LAYERS[l]), xp), t_freeze)

            # Surface albedo with snow + melt ponds
            alb = surface_albedo(tsf[n], h_i, h_s, ap[n], hp[n], p, xp)
            # Net surface radiative + turbulent heat flux into ice (W m-2 per m2 ice, positive down)
            t_sf_k = xp.clip(tsf[n], -60.0, 0.0) + 273.15
            f_surf = f_sw_down * (1.0 - alb) + 0.98 * (f_lw_down - STEFAN_BOLTZ * t_sf_k ** 4) - q_sens_lat_up
            # Conductive heat flux through ice+snow column (4-layer implicit Thomas solve)
            # Thermal conductivity per layer (Untersteiner 1964)
            k_lay = xp.empty_like(t_lay)
            c_eff = xp.empty_like(t_lay)
            for l in range(nl):
                s_l = float(S_ICE_LAYERS[l])
                tm_l = ice_melting_temp(s_l)
                tl_neg = xp.minimum(t_lay[l], -0.1)
                k_lay[l] = xp.maximum(K_ICE_0 + BETA_K * s_l / tl_neg, 0.5)
                c_eff[l] = RHO_ICE * (CP_ICE + L_FUSION * (-tm_l) / (tl_neg * tl_neg))

            # Effective surface conductance including snow resistance
            r_top = h_s / K_SNOW + 0.5 * dz_i / k_lay[0]
            g_top = xp.where(has, 1.0 / xp.maximum(r_top, 1.0e-4), 0.0)
            g_bot = xp.where(has, k_lay[-1] / xp.maximum(0.5 * dz_i, 1.0e-4), 0.0)

            # Solve for equilibrium surface temperature (capped at 0 C) and top-melt surplus
            # Linearized emission derivative d(eps sigma T^4)/dT
            df_dt = 4.0 * 0.98 * STEFAN_BOLTZ * (t_sf_k ** 3)
            t_sf_new = (t_lay[0] * g_top + f_surf + df_dt * tsf[n]) / xp.maximum(g_top + df_dt, 1.0e-6)
            t_sf_melt = xp.where(h_s > 1.0e-6, 0.0, ice_melting_temp(float(S_ICE_LAYERS[0])))
            at_melt = has & (t_sf_new > t_sf_melt)
            t_sf_new = xp.where(has, xp.minimum(t_sf_new, t_sf_melt), 0.0)
            f_cond_top = g_top * (t_sf_new - t_lay[0])  # positive downward into ice
            # Top-melt energy surplus (W m-2 per m2 ice, >= 0)
            f_surf_at_new = f_surf - df_dt * (t_sf_new - tsf[n])
            f_top_melt = xp.where(at_melt, xp.maximum(f_surf_at_new - f_cond_top, 0.0), 0.0)
            tsf[n] = t_sf_new

            # Exact energy entering column from atmosphere: f_cond_top + f_top_melt (per m2 ice)
            e_atm_n = xp.where(has, a[n] * dt * (f_cond_top + f_top_melt), 0.0)
            atm_energy_in = atm_energy_in + e_atm_n

            # Implicit 4-layer tridiagonal heat conduction (conserves internal heat + boundary fluxes!)
            # Interface conductances between layer l and l+1:
            g_int = xp.zeros((nl, self.ny, self.nx), dtype=xp.float64)
            for l in range(nl - 1):
                g_int[l] = 2.0 * k_lay[l] * k_lay[l + 1] / xp.maximum(dz_i * (k_lay[l] + k_lay[l + 1]), 1.0e-6)

            a_tri = xp.zeros((nl, self.ny, self.nx), dtype=xp.float64)
            b_tri = xp.ones((nl, self.ny, self.nx), dtype=xp.float64)
            c_tri = xp.zeros((nl, self.ny, self.nx), dtype=xp.float64)
            d_tri = t_lay.copy()
            cap = c_eff * dz_i[None]  # J m-2 K-1
            for l in range(nl):
                g_up = g_int[l - 1] if l > 0 else xp.zeros_like(h_i)
                g_dn = g_int[l] if l < nl - 1 else g_bot
                a_tri[l] = xp.where(has, -dt * g_up, 0.0)
                c_tri[l] = xp.where(has, -dt * (g_int[l] if l < nl - 1 else 0.0), 0.0)
                b_tri[l] = xp.where(has, cap[l] + dt * (g_up + g_dn), 1.0)
                rhs_l = cap[l] * t_lay[l]
                if l == 0:
                    rhs_l = rhs_l + dt * f_cond_top
                if l == nl - 1:
                    rhs_l = rhs_l + dt * g_bot * t_freeze
                d_tri[l] = xp.where(has, rhs_l, t_freeze)

            t_new = thomas(a_tri, b_tri, c_tri, d_tri, xp)
            # Conductive flux into base from ocean freezing boundary (positive upward into ice):
            f_cond_bot = xp.where(has, g_bot * (t_freeze - t_new[-1]), 0.0)
            # Update internal enthalpies EXACTLY via conservative flux divergence so energy
            # matches f_cond_top + f_cond_bot to machine precision!
            e_excess_int = xp.zeros_like(h_i)
            for l in range(nl):
                flux_top_l = f_cond_top if l == 0 else g_int[l - 1] * (t_new[l - 1] - t_new[l])
                flux_bot_l = f_cond_bot if l == nl - 1 else -g_int[l] * (t_new[l] - t_new[l + 1])
                ei[n, l] = xp.where(has, ei[n, l] + a[n] * dt * (flux_top_l + flux_bot_l), ei[n, l])
                # Cap layer enthalpy at melting point; any excess drives internal/top melt!
                tm_l = ice_melting_temp(float(S_ICE_LAYERS[l]))
                q_max_l = -RHO_ICE * CP_WATER * tm_l
                e_max_l = (v[n] / nl) * q_max_l
                excess_l = xp.where(has, xp.maximum(ei[n, l] - e_max_l, 0.0), 0.0)
                ei[n, l] = ei[n, l] - excess_l
                e_excess_int = e_excess_int + excess_l

            # Top melt: melt snow first, then upper ice layers; meltwater feeds melt ponds!
            e_melt_top = xp.where(has, a[n] * dt * f_top_melt, 0.0) + e_excess_int  # >= 0 J m-2
            # Snow melt
            e_snow_needed = -es[n]  # >= 0 J m-2 to melt all snow
            e_used_snow = xp.minimum(e_melt_top, e_snow_needed)
            frac_sm = xp.where(e_snow_needed > 0.0, e_used_snow / xp.maximum(e_snow_needed, 1.0e-30), 0.0)
            dvs_melt = frac_sm * vs[n]
            vs[n] = vs[n] - dvs_melt
            es[n] = es[n] + e_used_snow
            e_melt_rem = e_melt_top - e_used_snow

            # Basal energy balance (BEFORE lateral melt so a[n]*dt*f_cond_bot cancels identically!):
            e_bot_ocn = xp.where(has, a[n] * dt * f_bot_pot, 0.0)
            q_ocn_delta = q_ocn_delta - e_bot_ocn  # ocean loses e_bot_ocn
            e_cond_bot = xp.where(has, a[n] * dt * f_cond_bot, 0.0)
            e_bot_net = e_bot_ocn - e_cond_bot
            e_total_melt = e_melt_rem + xp.maximum(e_bot_net, 0.0)   # >= 0 melts ice
            e_total_grow = xp.maximum(-e_bot_net, 0.0)               # >= 0 grows basal ice

            # Basal freezing: newly accreted ice cannot be saltier than the seawater it froze from
            # (on open ocean S >= 14 psu this equals S_ICE_LAYERS[-1] identically; in brackish coastal
            # seas S < 14 psu it prevents t_freeze > T_m(S_bot) from collapsing -q_new_bot to 1 J/m3).
            s_bot_eff = xp.minimum(float(S_ICE_LAYERS[-1]), 0.5 * xp.maximum(s_ocn, 0.0))
            q_new_bot = ice_specific_enthalpy(t_freeze, s_bot_eff, xp)  # < 0
            dv_grow = xp.where(has, e_total_grow / xp.maximum(-q_new_bot, 1.0), 0.0)
            v[n] = v[n] + dv_grow
            ei[n, -1] = ei[n, -1] - e_total_grow

            # Melting of ice layers (from total enthalpy pool; exact conservation!)
            e_ice_pool = -ei[n].sum(axis=0)  # >= 0 energy required to melt all ice in cat n
            # warm saline ice at its liquidus has a pool <= 0: it melts whole, the melt energy goes to the ocean
            pos_pool = has & (e_ice_pool > 0.0)
            warm_melt = has & (e_ice_pool <= 0.0) & (e_total_melt > 0.0)
            e_melt_used = xp.where(pos_pool, xp.minimum(e_total_melt, e_ice_pool), 0.0)
            e_surplus = xp.where(pos_pool, e_total_melt - e_melt_used, xp.where(warm_melt, e_total_melt, 0.0))
            frac_im = xp.where(pos_pool, e_melt_used / xp.maximum(e_ice_pool, 1.0e-30), 0.0)
            dv_melt = xp.where(pos_pool, frac_im * v[n], xp.where(warm_melt, v[n], 0.0))
            v[n] = xp.where(warm_melt, 0.0, xp.maximum(v[n] - dv_melt, 0.0))
            ei[n] = xp.where(pos_pool[None], ei[n] * (1.0 - frac_im)[None], ei[n])
            gone = has & ((v[n] <= 0.0) | warm_melt)
            # Release any leftover snow or sub-machine-precision ice enthalpy to ocean (exact 0-loss conservation!)
            e_rem = xp.where(gone, es[n] + ei[n].sum(axis=0), 0.0)
            q_ocn_delta = q_ocn_delta + e_surplus + e_rem
            a[n] = xp.where(gone, 0.0, a[n])
            v[n] = xp.where(gone, 0.0, v[n])
            vs[n] = xp.where(gone, 0.0, vs[n])
            ei[n] = xp.where(gone[None], 0.0, ei[n])
            es[n] = xp.where(gone, 0.0, es[n])
            tsf[n] = xp.where(gone, 0.0, tsf[n])

            # Lateral melt (Maykut & Perovich 1987): w_lat = m1 * (T_ocn - T_f)^m2
            alive = has & ~gone
            dt_ocn = xp.maximum(t_ocn_c - t_freeze, 0.0)
            w_lat = p.m1_lat * (dt_ocn ** p.m2_lat)
            r_side = xp.where(alive, xp.clip((math.pi / p.floe_diam_m) * w_lat * dt, 0.0, 0.5), 0.0)
            e_lat_ice = -r_side * ei[n].sum(axis=0)
            e_lat_snow = -r_side * es[n]
            e_lat_tot = xp.where(alive, e_lat_ice + e_lat_snow, 0.0)
            q_ocn_delta = q_ocn_delta - e_lat_tot
            a[n] = xp.where(alive, a[n] * (1.0 - r_side), a[n])
            v[n] = xp.where(alive, v[n] * (1.0 - r_side), v[n])
            vs[n] = xp.where(alive, vs[n] * (1.0 - r_side), vs[n])
            ei[n] = xp.where(alive[None], ei[n] * (1.0 - r_side)[None], ei[n])
            es[n] = xp.where(alive, es[n] * (1.0 - r_side), es[n])

            # Update melt-pond depth & fraction from top meltwater + drainage
            melt_water_m = xp.where(has & ~gone, (dvs_melt * (RHO_SNOW / RHO_WATER) + dv_melt * (RHO_ICE / RHO_WATER)) / a_safe, 0.0)
            drain = math.exp(-dt / (p.pond_drain_days * 86400.0))
            hp[n] = xp.where(has & ~gone, xp.clip((hp[n] + 0.5 * melt_water_m) * drain, 0.0, 0.8 * xp.maximum(v[n] / a_safe, 0.0)), 0.0)
            ap[n] = xp.where(has & ~gone, xp.clip(0.5 * hp[n] / 0.25, 0.0, 0.6), 0.0)

        # Frazil accretion from ocean supercooling (frazil_j_m2 >= 0 J m-2) into Category 0!
        frazil = xp.where(wet, xp.maximum(frazil_j_m2, 0.0), 0.0)
        s_frazil_eff = xp.minimum(float(S_ICE_MEAN), 0.5 * xp.maximum(s_ocn, 0.0))
        q_frazil = ice_specific_enthalpy(t_freeze, s_frazil_eff, xp)  # < 0 J m-3
        dv_frazil = frazil / xp.maximum(-q_frazil, 1.0)
        # (under a full cover with no Category 0 ice there is no area for the frazil to form
        # on: Category 0 holds it with none, and the rebinning gives it to the ice there)
        da_frazil = xp.minimum(dv_frazil / p.h_frazil_new_m, xp.maximum(1.0 - a.sum(axis=0), 0.0))
        a[0] = a[0] + da_frazil
        v[0] = v[0] + dv_frazil
        for l in range(nl):
            ei[0, l] = ei[0, l] - frazil / nl
        tsf[0] = xp.where(dv_frazil > 0.0, xp.where(tsf[0] == 0.0, t_freeze, tsf[0]), tsf[0])
        # Ocean already warmed itself by +frazil; credit ice energy source with -frazil!
        # (Exact exchange: ocean +frazil, ice -frazil => net coupled energy change = 0!)

        v_after = v.sum(axis=0)
        vs_after = vs.sum(axis=0)
        ice_vol_change = v_after - v_before
        snow_vol_change = vs_after - vs_before
        # Freshwater into the ocean (kg m-2): -rho_i dV_i - rho_s dV_s + the snow that fell on the ice this step
        # (the mass laid down above, on the area it fell on: the post-melt area under- or over-counted it)
        fw_to_ocn = -(RHO_ICE * ice_vol_change + RHO_SNOW * snow_vol_change) + snow_dep_kg_m2

        return (
            a, v, vs, ei, es, tsf, ap, hp,
            q_ocn_delta, ice_vol_change, fw_to_ocn, atm_energy_in, frazil,
        )

    # -- Full Coupled Sea-Ice Step -------------------------------------------
    def step(self, st: dict, fc: dict) -> tuple[dict, dict]:
        """Advance dynamic 5-category mEVP sea ice by ``dt`` seconds.

        ``fc`` keys (all optional, default to quiescent freezing state):
        * ``taux_air``, ``tauy_air``: air-ice stress (N m-2) in local grid (+i, +j)
        * ``u_ocn``, ``v_ocn``: top-layer ocean velocity at U, V points (m s-1)
        * ``eta``: ocean sea-surface height (m)
        * ``t_ocn_c``, ``s_ocn``: top-layer ocean temperature (C) and salinity (psu)
        * ``f_sw_down``, ``f_lw_down``, ``q_sens_lat_up``: surface fluxes (W m-2)
        * ``t_air_c``: near-surface air temperature (C)
        * ``snowfall_kg_m2_s``: snowfall rate (kg m-2 s-1)
        * ``frazil_j_m2``: ocean frazil heat potential from supercooling (J m-2 >= 0)

        Returns ``(new_state, coupling_diag)`` where ``coupling_diag`` provides
        exact fluxes back to the ocean (``q_ocn_delta_j_m2``, ``ice_vol_change_m``,
        ``ice_fraction``, ``tau_io_x``, ``tau_io_y``, ``albedo_mean``).
        """
        xp, p, g = self.xp, self.p, self.g
        ny, nx = self.ny, self.nx
        dt = p.dt
        zero2 = xp.zeros((ny, nx), dtype=xp.float64)

        # forcing over dry cells never reaches the ice (a NaN over land made the books NaN): each field is
        # taken on wet cells (u, v points on their own masks) and a fixed value elsewhere
        wet2, um0, vm0 = g["wet"], g["umask"][0], g["vmask"][0]

        def _fc2(key, default, mask, fill):
            if key not in fc:
                return xp.full((ny, nx), default, dtype=xp.float64) if default != 0.0 else zero2
            arr = xp.broadcast_to(xp.asarray(fc[key], dtype=xp.float64), (ny, nx))
            return xp.where(mask, arr, fill)

        taux_air = _fc2("taux_air", 0.0, wet2, 0.0)
        tauy_air = _fc2("tauy_air", 0.0, wet2, 0.0)
        u_ocn = _fc2("u_ocn", 0.0, um0, 0.0)
        v_ocn = _fc2("v_ocn", 0.0, vm0, 0.0)
        eta = _fc2("eta", 0.0, wet2, 0.0)
        t_ocn_c = _fc2("t_ocn_c", -1.8, wet2, -1.8)
        s_ocn = _fc2("s_ocn", 34.0, wet2, 34.0)
        f_sw_down = _fc2("f_sw_down", 0.0, wet2, 0.0)
        f_lw_down = _fc2("f_lw_down", 220.0, wet2, 0.0)
        t_air_c = _fc2("t_air_c", -10.0, wet2, 0.0)
        q_sl = _fc2("q_sens_lat_up", 0.0, wet2, 0.0)
        snowfall = _fc2("snowfall_kg_m2_s", 0.0, wet2, 0.0)
        frazil = _fc2("frazil_j_m2", 0.0, wet2, 0.0)

        # 1. mEVP Dynamics
        if p.dynamics:
            u_ice, v_ice, sig1, sig2, sig12 = self._solve_mevp(
                st, taux_air, tauy_air, u_ocn, v_ocn, eta
            )
        else:
            u_ice, v_ice = st["u_ice"], st["v_ice"]
            sig1, sig2, sig12 = st["sig1"], st["sig2"], st["sig12"]

        a, v, vs = st["a_cat"], st["v_cat"], st["vs_cat"]
        ei, es = st["e_ice"], st["e_snow"]
        tsf, ap, hp = st["t_sf"], st["a_pond"], st["h_pond"]

        use_fast_ice = self.fast_cuda and p.ncat == 5 and p.nlay == 4
        if use_fast_ice:
            from ._fused_step_kernels import ice_advect_batch_cuda, ice_ridge_rebin_cuda, ice_thermo_cuda

        # 2. Flux-limited tripolar advection of all 5 categories + 4-layer enthalpies
        if p.advection and p.dynamics:
            geometry = self._advection_geometry(u_ice, v_ice, dt)
            if use_fast_ice:
                a, v, vs, ei, es = ice_advect_batch_cuda(self, a, v, vs, ei, es, geometry)
            else:
                a, v, vs, ei, es = (
                    self._advect_2d(q, u_ice, v_ice, dt, geometry=geometry)
                    for q in (a, v, vs, ei, es)
                )

        # 3. Mechanical ridging & category rebinning (caps sum(a) <= 1, exact conservation)
        if use_fast_ice:
            a, v, vs, ei, es, tsf, ap, hp, n_ridged_dev = ice_ridge_rebin_cuda(
                self, a, v, vs, ei, es, tsf, ap, hp
            )
            n_ridged = 0
        else:
            a, v, vs, ei, es, tsf, ap, hp, n_ridged = self._ridge_and_rebin(
                a, v, vs, ei, es, ap, hp, t_sf=tsf
            )
            n_ridged_dev = None

        # 4. 5-category 4-layer Bitz-Lipscomb thermodynamics
        if p.thermodynamics:
            u_rel_t = xp.sqrt(
                (0.5 * ((u_ocn - u_ice) + self._wx(u_ocn - u_ice))) ** 2
                + (0.5 * ((v_ocn - v_ice) + self._sj(v_ocn - v_ice))) ** 2
            )
            if use_fast_ice:
                (
                    a, v, vs, ei, es, tsf, ap, hp,
                    q_ocn_delta, ice_vol_change, fw_to_ocn, atm_energy_in, frazil_used,
                ) = ice_thermo_cuda(
                    self, a, v, vs, ei, es, tsf, ap, hp,
                    t_ocn_c=t_ocn_c, s_ocn=s_ocn, f_sw_down=f_sw_down,
                    f_lw_down=f_lw_down, t_air_c=t_air_c, q_sens_lat_up=q_sl,
                    snowfall_kg_m2_s=snowfall, frazil_j_m2=frazil, u_rel=u_rel_t, dt=dt,
                )
                a, v, vs, ei, es, tsf, ap, hp, n_ridged_dev2 = ice_ridge_rebin_cuda(
                    self, a, v, vs, ei, es, tsf, ap, hp
                )
                n_ridged_dev = n_ridged_dev + n_ridged_dev2
            else:
                (
                    a, v, vs, ei, es, tsf, ap, hp,
                    q_ocn_delta, ice_vol_change, fw_to_ocn, atm_energy_in, frazil_used,
                ) = self._thermodynamics(
                    a, v, vs, ei, es, tsf, ap, hp,
                    t_ocn_c=t_ocn_c, s_ocn=s_ocn, f_sw_down=f_sw_down,
                    f_lw_down=f_lw_down, t_air_c=t_air_c, q_sens_lat_up=q_sl,
                    snowfall_kg_m2_s=snowfall, frazil_j_m2=frazil, u_rel=u_rel_t, dt=dt,
                )
                # Rebin after thermodynamic thickness changes
                a, v, vs, ei, es, tsf, ap, hp, n_ridged2 = self._ridge_and_rebin(
                    a, v, vs, ei, es, ap, hp, t_sf=tsf
                )
                n_ridged += n_ridged2
        else:
            q_ocn_delta = zero2
            ice_vol_change = zero2
            fw_to_ocn = zero2
            atm_energy_in = zero2
            frazil_used = zero2

        # Ice-ocean drag stress imparted to ocean (positive in direction of ice motion relative to ocean)
        a_tot = xp.clip(a.sum(axis=0), 0.0, 1.0)
        du_t = 0.5 * ((u_ice - u_ocn) + self._wx(u_ice - u_ocn))
        dv_t = 0.5 * ((v_ice - v_ocn) + self._sj(v_ice - v_ocn))
        spd_rel = xp.sqrt(du_t * du_t + dv_t * dv_t)
        tau_io_x = a_tot * RHO0 * p.c_io * spd_rel * du_t
        tau_io_y = a_tot * RHO0 * p.c_io * spd_rel * dv_t

        # Exact books update
        area = g["area"] * g["wet"]
        bn = st["ice_books"].copy()
        ii = ICE_BOOKS.index
        # Energy entering ice = atm_energy_in - q_ocn_delta - frazil_used
        # Check sign: when ocean gives +E to melt ice, q_ocn_delta = -E, so -q_ocn_delta = +E into ice!
        # When frazil forms, ocean warms by +frazil, ice enthalpy drops by -frazil!
        if use_fast_ice:
            # the four sums in one copy to the host
            scalars = xp.stack([
                ((atm_energy_in - q_ocn_delta - frazil_used) * area).sum(),
                (ice_vol_change * area).sum(),
                ((q_ocn_delta + frazil_used) * area).sum(),
                n_ridged_dev[0].astype(xp.float64),
            ]).get()
            de_src, dv_src, ocn_hx, n_ridged_f = (float(scalars[0]), float(scalars[1]), float(scalars[2]), float(scalars[3]))
        else:
            de_src = float(((atm_energy_in - q_ocn_delta - frazil_used) * area).sum())
            dv_src = float((ice_vol_change * area).sum())
            ocn_hx = float(((q_ocn_delta + frazil_used) * area).sum())
            n_ridged_f = float(n_ridged)
        bn[ii("steps")] = bn[ii("steps")] + 1.0
        bn[ii("energy_sources_j")] = bn[ii("energy_sources_j")] + de_src
        bn[ii("volume_sources_m3")] = bn[ii("volume_sources_m3")] + dv_src
        bn[ii("salt_sources_psum3")] = bn[ii("salt_sources_psum3")] + dv_src * (RHO_ICE / RHO0) * S_ICE_MEAN
        bn[ii("ocean_heat_exchanged_j")] = bn[ii("ocean_heat_exchanged_j")] + ocn_hx
        bn[ii("ridging_events")] = bn[ii("ridging_events")] + n_ridged_f

        new_st = {
            "a_cat": a, "v_cat": v, "vs_cat": vs, "e_ice": ei, "e_snow": es,
            "t_sf": tsf, "a_pond": ap, "h_pond": hp,
            "u_ice": u_ice, "v_ice": v_ice, "sig1": sig1, "sig2": sig2, "sig12": sig12,
            "ice_books": bn,
        }
        diag = {
            "ice_fraction": a_tot,
            "ice_volume_m": v.sum(axis=0),
            "snow_volume_m": vs.sum(axis=0),
            "q_ocn_delta_j_m2": q_ocn_delta,
            "ice_vol_change_m": ice_vol_change,
            "fw_to_ocn_kg_m2": fw_to_ocn,
            "tau_io_x": tau_io_x,
            "tau_io_y": tau_io_y,
            "ridging_events": n_ridged,
        }
        return new_st, diag


__all__ = [
    "CAT_BOUNDS_M",
    "CP_ICE",
    "CP_WATER",
    "ICE_BOOKS",
    "L_FUSION",
    "MU_SAL",
    "NCAT",
    "NLAY",
    "RHO_ICE",
    "RHO_SNOW",
    "S_ICE_LAYERS",
    "S_ICE_MEAN",
    "SeaIceMEVP",
    "SeaIceMEVPParams",
    "ice_melting_temp",
    "ice_specific_enthalpy",
    "ice_temp_from_enthalpy",
    "snow_specific_enthalpy",
    "snow_temp_from_enthalpy",
    "surface_albedo",
]
