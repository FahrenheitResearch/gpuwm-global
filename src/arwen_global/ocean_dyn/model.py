"""One ocean step (design 6): density, baroclinic momentum (AB3), the
split-explicit barotropic mode, KPP, GM, tracers, books.

The state is a plain dict of arrays (names in :data:`STATE_ARRAYS`), so the
coupler can keep it in the physics state and a checkpoint carries it bit
for bit.  Momentum is float32 (u, v and their AB3 history); temperature,
salinity, the free surface, the barotropic transports and every volume,
transport and tracer update are float64, so heat, salt and volume close to
float64 rounding whatever the momentum precision.

Step order, one ocean step of ``dt`` (3600 s):

1. density from the Wright EOS at the nominal level pressure; rho' against
   the fixed reference profile; hydrostatic phi'.
2. KPP and the interior mixing from the state at n.
3. baroclinic tendencies: vector-invariant momentum (Sadourny
   energy-conserving Coriolis-vorticity on the C grid, kinetic-energy
   gradient, centred vertical advection), the z* pressure gradient
   (-grad phi' - g rho'/rho0 grad z), AB3 (Euler, AB2 for the first two
   steps); Laplacian viscosity (max of Munk, Smagorinsky and a floor,
   anisotropic within 10 deg of the equator) forward in time; implicit
   vertical viscosity with the surface stress, ice-ocean drag and
   quadratic bottom drag, a bottom face thinner than half its level
   coupled to the face above (``bottom_sliver_frac``).
4. barotropic substeps (forward-backward, eta first, alternating Coriolis
   order, a 0.2 forward extrapolation of the new eta in the pressure
   gradient for damping); the free surface steps with the mean of the
   substep transports, the baroclinic velocities take the final
   transport's depth mean.
5. GM (Ferrari et al. 2010 boundary-value problem per column, kappa 800).
6. tracers: dimensionally split flux-limited (Lax-Wendroff with the MC
   limiter, Sweby 1984) advection with intermediate volumes, horizontal
   diffusion 200 m2 s-1, surface heat and salt with two-band shortwave
   (Jerlov IB: R 0.67, 1.0 m, 17 m) and KPP's non-local flux, implicit
   vertical diffusion, the northern sponge, SSS restoring, frazil.

Opt-in upgrades (experimental, all off by default; with them off every
operation, dtype and order of evaluation is the stage-1 one): the tripolar
north fold (Murray 1996) when the grid is a ``TripolarOceanGrid``,
``mixing_stage2`` (kpp.py), ``visc_biharmonic`` (Griffies and Hallberg
2000 biharmonic Smagorinsky viscosity) and ``sea_ice = "mevp_5cat"``
(sea_ice_mevp.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math
import os

import numpy as np

from . import eos
from .column import by_rows, implicit_diffusion, thomas
from .fast_switches import fast_cuda_on, mixed_prec_on, refuse_under_strict
from .grid import CP0, GRAVITY, RHO0
from .kpp import kpp as kpp_scheme
from .tripolar import (
    nj2_t as tp_nj2_t,
    nj_t as tp_nj_t,
    nj_u_scalar as tp_nj_us,
    nj_u_vec as tp_nj_uv,
    nj_v_scalar as tp_nj_vs,
    project_q_fold as tp_proj_q,
    project_v_fold as tp_proj_v,
    u_fold_indices,
)

#: Prognostic arrays and their dtypes.
STATE_DTYPES = {
    "theta": "float64", "salt": "float64",
    "u": "float32", "v": "float32",
    "gu1": "float32", "gu2": "float32", "gv1": "float32", "gv2": "float32",
    "w": "float32",
    "eta": "float64", "ubt": "float64", "vbt": "float64",
    "hbl": "float32", "rho_ref": "float64", "books": "float64",
}
STATE_ARRAYS = tuple(STATE_DTYPES)
#: Books vector layout.
BOOKS = ("steps", "heat_content0_j", "heat_sources_j", "salt_content0", "salt_sources",
         "volume0_m3", "frazil_j", "sponge_heat_j", "restoring_heat_j", "sss_salt",
         "salt_flux_removed", "remap_residual_heat_j", "ab_steps", "sponge_salt", "spare2", "spare3")
FREEZING_C = -1.8  # 271.35 K, the slab's and the ice code's freezing point
#: OceanModel.step takes fc "ice_u" / "ice_v" (the moving sea ice's velocity at the U and V points) and applies the
#: ice-ocean drag implicitly in the vertical momentum solve; couplers that hand those over leave the ice stress out
#: of taux/tauy (gpuwm-global 0.5.1).
ICE_DRAG_IMPLICIT = True
#: Above this Courant number the vertical tracer transport through an
#: interface is advected implicitly (upwind) for the excess.
VERTICAL_COURANT_MAX = 0.5
KELVIN = 273.15


@dataclass(frozen=True)
class OceanParams:
    dt: float = 3600.0
    gm_kappa: float = 800.0
    gm_slope_max: float = 0.01
    kappa_h: float = 200.0
    visc_a_min: float = 500.0
    visc_a_y_equatorial: float = 2.0e3
    visc_smag: float = 2.0
    cd_bottom: float = 1.0e-3
    u_tide: float = 0.05
    c_io: float = 5.5e-3
    ch_io: float = 0.006
    ustar_io_min: float = 0.002
    bebt: float = 0.2
    sss_piston_m_per_day: float | None = 50.0 / 300.0
    sst_restoring_days: float | None = None
    sponge_lat0: float = 60.0
    sponge_lat1: float = 65.0
    sponge_days: float = 30.0
    jerlov_r: float = 0.67
    jerlov_z1: float = 1.0
    jerlov_z2: float = 17.0
    s_ref: float = 35.0
    s_ice: float = 4.0
    rho_ice: float = 917.0
    gm: bool = True
    kpp: bool = True
    advection: bool = True   # momentum advection (off for linear tests)
    viscosity: bool = True
    tracer_advection: bool = True
    surface_fluxes: bool = True
    sponge: bool = True
    substeps: int | None = None
    # -- GFSv17 Stage-2 opt-in upgrades (all default OFF for 0 B Stage-1 parity) --
    grid: str = "regular_1deg"       # "regular_1deg" | "tripolar_025" | "tripolar_050"
    sea_ice: str = "none"            # "none" | "mevp_5cat"
    mixing_stage2: bool = False      # Langmuir + St. Laurent internal tides + LMD94 double diff
    visc_biharmonic: float = 0.0     # Griffies & Hallberg (2000) biharmonic Smagorinsky C4 (e.g. 0.06)
    visc_biharmonic_min: float = 0.0 # Biharmonic floor A4_min (m^4 s^-1, e.g. 1e9 at 1/4 deg)
    # A bottom U or V face thinner than this fraction of its level moves with the face above it
    # (OceanModel._bottom_sliver_coupling); 0 turns the coupling off.
    bottom_sliver_frac: float = 0.5

    def identity(self) -> dict:
        d = asdict(self)
        # Keep Stage-1 identity dict byte-for-byte identical when GFSv17 switches are off!
        if (
            self.grid == "regular_1deg"
            and self.sea_ice == "none"
            and not self.mixing_stage2
            and self.visc_biharmonic == 0.0
            and self.visc_biharmonic_min == 0.0
        ):
            for k in ("grid", "sea_ice", "mixing_stage2", "visc_biharmonic", "visc_biharmonic_min"):
                d.pop(k, None)
        return d


def _f32(x):
    return np.float32(x)


def fast_switch_on(default: bool = False) -> bool:
    """The fused ocean and sea-ice kernels and CUDA graphs (fast_switches.py): ``GPUWM_OCEAN_FAST_CUDA=1``,
    ``ARWEN_OCEAN_MIXED_PREC=1`` or ``ARWEN_GLOBAL_TURBO=1``; unset, ``default`` (a tripolar grid's: on)
    unless strict numerics; ``GPUWM_OCEAN_FAST_CUDA=0``: the earlier array kernels."""
    return fast_cuda_on(default=default)


class OceanModel:
    def __init__(self, grid, params: OceanParams | None = None, xp=np, targets=None):
        self.grid = grid
        self.p = params or OceanParams()
        self.xp = xp
        self.tripolar = bool(getattr(grid, "tripolar", False))
        g = grid.on(xp)
        self.g = g
        # float32 copies of the float64 metrics (2-D and 1-D: no 3-D array is read from here)
        self.g32 = {k: (v.astype(xp.float32) if getattr(v, "dtype", None) is not None
                        and v.dtype == xp.float64 and v.ndim < 3 else v) for k, v in g.items()}
        self.u_partner = g["u_partner"] if self.tripolar else None
        self.nsub = int(self.p.substeps or grid.substeps)
        #: Tripolar barotropic substeps on a card run as fused FP64 kernels
        #: (barotropic_cuda.py, byte for byte the array loop in ``step`` in
        #: fast and strict numerics).
        #: ``ARWEN_OCEAN_BAROTROPIC_CUDA=0`` selects the array loop, the named
        #: referee the kernels are held to.
        self.barotropic_cuda = os.environ.get("ARWEN_OCEAN_BAROTROPIC_CUDA", "1").strip() != "0"
        #: Row blocks for the column work on a card (memory only: every
        #: column's arithmetic is the same at any block count).  Under the fast switch, on a card whose
        #: memory holds 64 float64 3-D arrays of the grid in three quarters of it (the fused step's
        #: workspace and state at their peak, with room to spare: the 1 degree x 75 grid on any card of
        #: 16 GB, the quarter degree on a 96 GB card), the columns run in one block and nothing is parked
        #: in host memory (the workspace route needs the mixing arrays on the card).
        #: The fused step is the tripolar grid's default on a card (fast_switches.py); a regular grid takes it
        #: only when the switch is set to 1.
        self._fast_default = self.tripolar
        _high_vram = False
        if xp is not np and xp.__name__ == "cupy" and fast_switch_on(self._fast_default):
            _free_b, _tot_b = xp.cuda.runtime.memGetInfo()
            _high_vram = 64 * 8 * grid.nz * grid.ny * grid.nx <= 0.75 * _tot_b
        if xp is np or _high_vram:
            self.chunks = 1
        else:
            self.chunks = 16 if grid.nx >= 1000 else 8
        #: On a card, a tripolar grid's KPP diffusivities and non-local profile (three 3-D
        #: float64 arrays) wait in pinned host memory from the momentum step to the
        #: tracers' vertical step, and the new thicknesses and the implicit vertical
        #: transport through the advection, the peak of the step (memory only: the same
        #: bytes come back).  ``ARWEN_OCEAN_SPILL_MIX=0`` keeps them on the card.
        _spill_env = os.environ.get("ARWEN_OCEAN_SPILL_MIX", "").strip()
        self.spill_mix = (self.tripolar and xp is not np
                          and (_spill_env != "0" if _spill_env else not _high_vram))
        self._spill_bufs = {}
        self.targets = targets  # dict with optional sponge / sss targets (callables)
        nz = grid.nz
        self.p_ref = xp.asarray(RHO0 * GRAVITY * grid.z_t_nom).reshape(nz, 1, 1)
        zc = np.cumsum(grid.dzt, axis=0) - 0.5 * grid.dzt
        self.zc = xp.asarray(np.where(grid.tmask, zc, 0.0))
        # depth of the interface below each level, actual-static.
        self.zw = xp.asarray(np.where(grid.tmask, np.cumsum(grid.dzt, axis=0), 0.0))
        self._viscosity_static()
        if self.tripolar:
            self.lat_abs2 = xp.asarray(np.abs(grid.lat_t2).copy())
            self.f_abs2 = xp.asarray(np.abs(grid.f_t).copy())
            # No 65 N sponge wall on a global tripolar grid reaching 90 N!
            self.sponge_rate = xp.zeros((grid.ny, 1), dtype=xp.float64)
            self.sponge_rows = np.zeros(0, dtype=np.int64)
        else:
            lat_abs = np.abs(grid.lat_t)
            self.lat_abs2 = xp.asarray(np.broadcast_to(lat_abs[:, None], (grid.ny, grid.nx)).copy())
            self.f_abs2 = xp.asarray(np.abs(np.broadcast_to(grid.f_t, (grid.ny, grid.nx))).copy())
            lam = np.zeros(grid.ny)
            if self.p.sponge:
                frac = np.clip((grid.lat_t - self.p.sponge_lat0)
                               / (self.p.sponge_lat1 - self.p.sponge_lat0), 0.0, 1.0)
                lam = frac / (self.p.sponge_days * 86400.0)
            self.sponge_rate = xp.asarray(lam[:, None])
            self.sponge_rows = np.nonzero(lam > 0)[0]
        self.sea_ice_model = None
        if self.p.sea_ice == "mevp_5cat":
            from .sea_ice_mevp import SeaIceMEVP, SeaIceMEVPParams
            self.sea_ice_model = SeaIceMEVP(grid, SeaIceMEVPParams(dt=self.p.dt), xp=xp)
        #: The fused step (``GPUWM_OCEAN_FAST_CUDA``; on by default on a tripolar grid, ``=0`` and strict
        #: numerics take the earlier kernels): fused CUDA kernels for the equation of state, GM, the
        #: vertical continuity, the tracer advection and horizontal diffusion, and a CUDA-graph capture of
        #: the barotropic subcycles.  Off, nothing of it is imported or built and every array of the step is
        #: the referee's (the code below the ``if self._bt_runner is not None`` branches).  A regular grid
        #: with every Stage-2 knob off keeps the referee even when it is on.
        self._stage1_default = (
            not self.tripolar
            and not self.p.mixing_stage2
            and self.p.visc_biharmonic == 0.0
            and self.p.visc_biharmonic_min == 0.0
            and self.p.sea_ice == "none"
        )
        self._bt_runner = None
        #: ``ARWEN_OCEAN_MIXED_PREC=1`` (with the fast switch): the binary32 parts of the fused step
        #: (fast_switches.py); the barotropic subcycles stay binary64.
        self.mixed_prec = False
        if xp.__name__ == "cupy" and fast_switch_on(self._fast_default):
            # on every grid: a regular (stage 1) grid takes the fused KPP and vertical-diffusion column
            # kernels under the switch too (kpp.py, column.py)
            refuse_under_strict()
        if xp.__name__ == "cupy" and not self._stage1_default and fast_switch_on(self._fast_default):
            from ._cuda_kernels import BarotropicGraphRunner
            self._bt_runner = BarotropicGraphRunner(
                grid, self.g, self.tripolar, float(self.p.dt), self.nsub, float(self.p.bebt), xp
            )
            self.mixed_prec = mixed_prec_on()

    # -- shifts (x periodic; y walls) ----------------------------------------
    # -- shifts (x periodic; y walls OR exact tripolar north fold) ------------
    def ex(self, a):
        return self.xp.roll(a, -1, axis=-1)

    def wx(self, a):
        return self.xp.roll(a, 1, axis=-1)

    def nj(self, a):
        if self.tripolar:
            return tp_nj_t(a, self.xp)
        out = self.xp.zeros_like(a)
        out[..., :-1, :] = a[..., 1:, :]
        return out

    def nj2(self, a):
        if self.tripolar:
            return tp_nj2_t(a, self.xp)
        return self.nj(self.nj(a))

    def nj_us(self, a):
        if self.tripolar:
            return tp_nj_us(a, self.u_partner, self.xp)
        out = self.xp.zeros_like(a)
        out[..., :-1, :] = a[..., 1:, :]
        return out

    def nj_uv(self, a):
        if self.tripolar:
            return tp_nj_uv(a, self.u_partner, self.xp)
        out = self.xp.zeros_like(a)
        out[..., :-1, :] = a[..., 1:, :]
        return out

    def nj_vs(self, a):
        if self.tripolar:
            return tp_nj_vs(a, self.xp)
        out = self.xp.zeros_like(a)
        out[..., :-1, :] = a[..., 1:, :]
        return out

    def sj(self, a):
        out = self.xp.zeros_like(a)
        out[..., 1:, :] = a[..., :-1, :]
        return out

    def _fold_v(self, v):
        if self.tripolar:
            return tp_proj_v(v, self.xp)
        return v

    def _fold_q(self, q):
        if self.tripolar:
            return tp_proj_q(q, self.u_partner, self.xp)
        return q

    # -- static pieces -------------------------------------------------------
    def _viscosity_static(self):
        grid, p, xp = self.grid, self.p, self.xp
        if self.tripolar:
            dx = grid.dxt
            dy = grid.dyt
            beta = np.abs(grid.beta_t)
            lat_abs = np.abs(grid.lat_t2)
            munk = beta * dx ** 3
            ax = np.maximum(munk, p.visc_a_min)
            ay = np.where(lat_abs < 10.0, p.visc_a_y_equatorial,
                          np.where(lat_abs < 20.0,
                                   p.visc_a_y_equatorial + (ax - p.visc_a_y_equatorial)
                                   * (lat_abs - 10.0) / 10.0, ax))
            ay = np.maximum(ay, p.visc_a_min)
            lim = 0.3 / (p.dt * (1.0 / dx ** 2 + 1.0 / dy ** 2))
            self.visc_lim = xp.asarray(lim).astype(xp.float32)
            self.ax_static = xp.asarray(np.minimum(ax, lim)).astype(xp.float32)
            self.ay_static = xp.asarray(np.minimum(ay, lim)).astype(xp.float32)
            # Biharmonic stability ceiling: A4 dt (1/dx^2 + 1/dy^2)^2 <= 0.025
            bih_lim = 0.025 / (p.dt * (1.0 / dx ** 2 + 1.0 / dy ** 2) ** 2)
            self.bih_lim = xp.asarray(bih_lim).astype(xp.float32)
            delta2 = 2.0 * dx * dx * dy * dy / (dx * dx + dy * dy)
            self.bih_delta4 = xp.asarray(delta2 * delta2).astype(xp.float32)
        else:
            dx = grid.dxt[:, 0]
            dy = grid.dyt[:, 0]
            beta = np.abs(grid.beta_t[:, 0])
            munk = beta * dx ** 3
            ax = np.maximum(munk, p.visc_a_min)
            ay = np.where(np.abs(grid.lat_t) < 10.0, p.visc_a_y_equatorial,
                          np.where(np.abs(grid.lat_t) < 20.0,
                                   p.visc_a_y_equatorial + (ax - p.visc_a_y_equatorial)
                                   * (np.abs(grid.lat_t) - 10.0) / 10.0, ax))
            ay = np.maximum(ay, p.visc_a_min)
            # Forward-Euler stability: A dt (1/dx^2 + 1/dy^2) <= 0.3.
            lim = 0.3 / (p.dt * (1.0 / dx ** 2 + 1.0 / dy ** 2))
            self.visc_lim = xp.asarray(lim[:, None]).astype(xp.float32)
            self.ax_static = xp.asarray(np.minimum(ax, lim)[:, None]).astype(xp.float32)
            self.ay_static = xp.asarray(np.minimum(ay, lim)[:, None]).astype(xp.float32)
            if p.visc_biharmonic > 0.0 or p.visc_biharmonic_min > 0.0:
                bih_lim = 0.025 / (p.dt * (1.0 / dx ** 2 + 1.0 / dy ** 2) ** 2)
                self.bih_lim = xp.asarray(bih_lim[:, None]).astype(xp.float32)
                delta2 = 2.0 * dx * dx * dy * dy / (dx * dx + dy * dy)
                self.bih_delta4 = xp.asarray((delta2 * delta2)[:, None]).astype(xp.float32)

    # -- state ---------------------------------------------------------------
    def new_state(self, theta_c, salt, u=None, v=None, eta=None, rho_ref=None) -> dict:
        """A state at rest (or with the given velocities and free surface)
        from temperature (deg C) and salinity, (nz, ny, nx)."""
        xp, grid = self.xp, self.grid
        g = self.g
        tm = g["tmask"]
        theta = xp.where(tm, xp.asarray(theta_c, dtype=xp.float64), 0.0)
        salt = xp.where(tm, xp.asarray(salt, dtype=xp.float64), 0.0)
        shape3 = (grid.nz, grid.ny, grid.nx)
        zeros32 = xp.zeros(shape3, dtype=xp.float32)
        uu = zeros32.copy() if u is None else xp.where(g["umask"], xp.asarray(u, xp.float32), 0)
        vv = zeros32.copy() if v is None else xp.where(g["vmask"], xp.asarray(v, xp.float32), 0)
        if self.tripolar and v is not None:
            vv = self._fold_v(vv).astype(xp.float32)
        ee = xp.zeros((grid.ny, grid.nx)) if eta is None else xp.where(g["wet"], xp.asarray(eta, xp.float64), 0.0)
        if rho_ref is None:
            rho = eos.density(theta, salt, self.p_ref)
            vol = g["dzt"] * g["area"]
            w = vol.sum(axis=(1, 2))
            rho_ref = (xp.where(tm, rho, 0.0) * vol).sum(axis=(1, 2)) / xp.where(w > 0, w, 1.0)
            # Levels below every column take the deepest defined value.
            r = xp.asnumpy(rho_ref) if hasattr(xp, "asnumpy") else np.asarray(rho_ref)
            wn = xp.asnumpy(w) if hasattr(xp, "asnumpy") else np.asarray(w)
            last = r[wn > 0][-1] if (wn > 0).any() else RHO0
            r = np.where(wn > 0, r, last)
            rho_ref = xp.asarray(r)
        s = 1.0 + ee / xp.where(g["wet"], g["H"], 1.0)
        su = 0.5 * (s + self.ex(s))
        sv = 0.5 * (s + self.nj(s))
        hu = g["dzu"].astype(xp.float64) * su[None]
        hv = g["dzv"].astype(xp.float64) * sv[None]
        state = {
            "theta": theta, "salt": salt, "u": uu, "v": vv,
            "gu1": zeros32.copy(), "gu2": zeros32.copy(), "gv1": zeros32.copy(), "gv2": zeros32.copy(),
            "w": zeros32.copy(), "eta": ee,
            "ubt": (hu * uu).sum(axis=0), "vbt": self._fold_v((hv * vv).sum(axis=0)),
            "hbl": xp.zeros((grid.ny, grid.nx), dtype=xp.float32),
            "rho_ref": xp.asarray(rho_ref, dtype=xp.float64),
            "books": xp.zeros(len(BOOKS), dtype=xp.float64),
        }
        heat, salt_c, vol = self.contents(state)
        b = np.zeros(len(BOOKS))
        b[BOOKS.index("heat_content0_j")] = heat
        b[BOOKS.index("salt_content0")] = salt_c
        b[BOOKS.index("volume0_m3")] = vol
        state["books"] = xp.asarray(b)
        return state

    def contents(self, state):
        xp, g = self.xp, self.g
        s = 1.0 + state["eta"] / xp.where(g["wet"], g["H"], 1.0)
        vol = g["dzt"] * s[None] * g["area"]
        heat = float((vol * state["theta"]).sum()) * RHO0 * CP0
        salt = float((vol * state["salt"]).sum())
        return heat, salt, float(vol.sum())

    # -- pieces --------------------------------------------------------------
    def _density(self, theta, salt, rho_ref):
        if self._bt_runner is not None:
            from ._cuda_kernels import eos_density_derivatives_cuda
            rho, r_t, r_s = eos_density_derivatives_cuda(theta, salt, self.p_ref, self.xp)
        else:
            rho, r_t, r_s = eos.density_derivatives(theta, salt, self.p_ref)
        tm = self.g["tmask"]
        rhop = self.xp.where(tm, rho - rho_ref.reshape(-1, 1, 1), 0.0)
        return rhop, r_t, r_s

    def _n2(self, theta, salt, r_t, r_s, h):
        """N^2 at the interface below each level (0 where no level below)."""
        xp = self.xp
        below_h = xp.zeros_like(h)
        below_h[:-1] = h[1:]
        delta = 0.5 * (h + below_h)
        dth = xp.zeros_like(theta)
        ds = xp.zeros_like(salt)
        dth[:-1] = theta[:-1] - theta[1:]
        ds[:-1] = salt[:-1] - salt[1:]
        rt = r_t.copy()
        rs = r_s.copy()
        rt[:-1] = 0.5 * (r_t[:-1] + r_t[1:])
        rs[:-1] = 0.5 * (r_s[:-1] + r_s[1:])
        ok = (h > 0) & (below_h > 0)
        n2 = -(GRAVITY / RHO0) * (rt * dth + rs * ds) / xp.where(ok, delta, 1.0)
        return xp.where(ok, n2, 0.0)

    def _sw_fraction(self, depth):
        p, xp = self.p, self.xp
        return p.jerlov_r * xp.exp(-depth / p.jerlov_z1) + (1.0 - p.jerlov_r) * xp.exp(-depth / p.jerlov_z2)

    # -- the step ------------------------------------------------------------
    def step(self, st: dict, fc: dict, consume: bool = False) -> tuple[dict, dict]:
        """One step.  ``fc`` (ocean grid, (ny, nx) float64, time means over
        the step): ``taux``, ``tauy`` (N m-2 at T points, the air stress
        on the open part), ``ice`` (fraction), ``q_ns``, ``q_sw`` (W m-2
        into the ocean), ``fw`` (kg m-2 s-1 into the ocean, P - E - ...),
        ``ice_growth_m`` (ice volume gained over the step, m), optional
        ``sst_target_c``.  Returns the new state and the step's
        diagnostics (frazil plane, F_bot potential, books increments).

        ``consume``: the caller gives ``st`` up (it keeps only the new state), so
        each old array is dropped from ``st`` at its last use (memory only: the
        arithmetic is the same)."""
        xp, g, g32, p = self.xp, self.g, self.g32, self.p
        dt = p.dt
        f32 = xp.float32
        ex, wx, nj, sj = self.ex, self.wx, self.nj, self.sj
        nj_us, nj_uv = self.nj_us, self.nj_uv
        nz = self.grid.nz
        theta, salt = st["theta"], st["salt"]
        u, v = st["u"], st["v"]
        eta = st["eta"]
        wet = g["wet"]
        tm, um, vm = g["tmask"], g["umask"], g["vmask"]
        Hs = xp.where(wet, g["H"], 1.0)
        s = xp.where(wet, 1.0 + eta / Hs, 1.0)
        # Under the fast switch (fast_switches.py): fused kernels in place of the array code below.  The
        # persistent workspace (_fused_workspace.py) takes a grid of at most NZ_MAX levels without GM and
        # without the host-parked mixing arrays; any other fast step runs the fused kernels of
        # _fused_step_kernels.py on fresh arrays.
        use_mixed = self._bt_runner is not None and self.mixed_prec
        use_ws = self._bt_runner is not None and not (p.gm and p.gm_kappa > 0) and not self.spill_mix
        _fws = None
        if use_ws:
            from ._fused_workspace import NZ_MAX
            use_ws = nz <= NZ_MAX
        if use_ws:
            from ._fused_workspace import (
                get_ocean_ws, ocean_pre_kpp_mixed_f32_cuda,
                ocean_eos_n2_out_f32_cuda, ocean_eos_n2_f64_cuda,
            )
            _fws = get_ocean_ws(self, nz, self.grid.ny, self.grid.nx, use_mixed)
            if use_mixed:
                h, _pre_depth_t, _pre_depth_w, _pre_sw_w, _pre_uT, _pre_vT = ocean_pre_kpp_mixed_f32_cuda(
                    self, s, u, v, _fws
                )
                rhop, r_t, r_s, _n2_pre = ocean_eos_n2_out_f32_cuda(
                    self, theta, salt, st["rho_ref"], _fws
                )
            else:
                from ._fused_step_kernels import ocean_pre_kpp_cuda
                h, _pre_depth_t, _pre_depth_w, _pre_sw_w, _pre_uT, _pre_vT = ocean_pre_kpp_cuda(self, s, u, v, False)
                rhop, r_t, r_s, _n2_pre = ocean_eos_n2_f64_cuda(
                    self, theta, salt, st["rho_ref"], h, _fws
                )
        elif self._bt_runner is not None:
            from ._fused_step_kernels import ocean_pre_kpp_cuda
            h, _pre_depth_t, _pre_depth_w, _pre_sw_w, _pre_uT, _pre_vT = ocean_pre_kpp_cuda(self, s, u, v, use_mixed)
            if use_mixed:
                from ._fused_step_kernels import ocean_eos_n2_f32_cuda, _u8
                _tm8 = getattr(self, "_fused_tm8", None)
                if _tm8 is None:
                    _tm8 = _u8(xp, tm)
                    self._fused_tm8 = _tm8
                rhop, r_t, r_s, _n2_pre = ocean_eos_n2_f32_cuda(theta, salt, st["rho_ref"], self.p_ref, h, _tm8, xp)
            else:
                rhop, r_t, r_s = self._density(theta, salt, st["rho_ref"])
                _n2_pre = None
        else:
            h = g["dzt"] * s[None]
            _pre_depth_t = _pre_depth_w = _pre_sw_w = _pre_uT = _pre_vT = None
            rhop, r_t, r_s = self._density(theta, salt, st["rho_ref"])
            _n2_pre = None
        # The baroclinic pressure gradient is taken on the resting levels (s = 1,
        # eta = 0): its eta-dependent part is a fraction rho'/rho0 of the fast
        # gravity-wave force, and evaluated explicitly at n with a 3600 s step
        # (omega dt ~ 45) it grew a barotropic mode (eta to 29 m in 2.5 days of
        # the GODAS spin-up before this).  The free surface acts through the
        # barotropic -g D grad(eta) alone; the error is O(eta / H).
        # 2. forcing at T, surface stress magnitude, KPP
        # Forcing over dry cells never reaches the ocean: each field is taken on wet cells only (a NaN over
        # land spread into the wet velocities, salinity and books through the stencils and the global mean).
        zero2 = xp.zeros_like(eta)

        def _fc_wet(key):
            return xp.where(wet, xp.asarray(fc[key]), 0.0) if key in fc else zero2

        taux = _fc_wet("taux")
        tauy = _fc_wet("tauy")
        ice = xp.where(wet, xp.clip(fc["ice"], 0.0, 1.0), 0.0) if "ice" in fc else xp.clip(zero2, 0.0, 1.0)
        q_ns = _fc_wet("q_ns") if p.surface_fluxes else zero2
        q_sw = _fc_wet("q_sw") if p.surface_fluxes else zero2
        fw = _fc_wet("fw") if p.surface_fluxes else zero2
        if _pre_uT is not None:
            uT, vT = _pre_uT, _pre_vT
        else:
            uT = 0.5 * (u + wx(u))
            vT = 0.5 * (v + sj(v))
        u1 = xp.sqrt(uT[0].astype(xp.float64) ** 2 + vT[0].astype(xp.float64) ** 2)
        tau_io = RHO0 * p.c_io * ice * u1 * u1
        # Moving sea ice's drag on the ocean, taken implicitly (fc "ice_u", "ice_v": the ice velocity at the U and V
        # points, m s-1; the caller then leaves the ice-ocean stress out of taux/tauy).  THE BREAKAGE IT PREVENTS: the
        # stress handed over in taux/tauy is computed from the ocean velocity before the step and acts on the 2 m top
        # layer explicitly; past a relative speed of about h_top / (c_io dt) (0.5 m s-1 at a quarter degree, 720 s)
        # the top layer overshoots the ice and the overshoot grows each step (1.65 m s-1 under ice moving at 1 m s-1
        # after one 720 s step, tests/test_ocean_dyn_ice_drag_implicit.py).  The drag coefficient
        # r = c_io a |u_ice - u_ocean| (m s-1) is taken from the start of the step; the velocity it acts on is the new one.
        ice_vel = p.sea_ice != "none" and "ice_u" in fc and "ice_v" in fc
        if ice_vel:
            iu = xp.where(g["umask"][0], xp.asarray(fc["ice_u"], dtype=xp.float64), 0.0)
            iv = xp.where(g["vmask"][0], xp.asarray(fc["ice_v"], dtype=xp.float64), 0.0)
            du0 = iu - u[0].astype(xp.float64)
            dv0 = iv - v[0].astype(xp.float64)
            s_rel = xp.sqrt((0.5 * (du0 + wx(du0))) ** 2 + (0.5 * (dv0 + sj(dv0))) ** 2)
            ice_drag_t = xp.where(wet, p.c_io * ice * s_rel, 0.0)
            tau_io = RHO0 * ice_drag_t * s_rel
            del du0, dv0, s_rel
        ustar = xp.sqrt((xp.sqrt(taux ** 2 + tauy ** 2) + tau_io) / RHO0)
        # salt flux (virtual), global mean removed
        sflux = -p.s_ref * fw / RHO0
        if p.surface_fluxes and "salt_flux" in fc:  # a given salt flux (psu m s-1)
            sflux = sflux + xp.where(wet, xp.asarray(fc["salt_flux"]), 0.0)
        sflux = sflux + (p.s_ref - p.s_ice) * (p.rho_ice / RHO0) * xp.where(
            wet, xp.asarray(fc.get("ice_growth_m", zero2)), 0.0) / dt
        area2 = g["area"] * wet
        # (a grid with no wet cell has no mean to remove: 0, not 0/0)
        area2_sum = area2.sum()
        mean_s = xp.where(area2_sum > 0.0, (sflux * area2).sum() / xp.where(area2_sum > 0.0, area2_sum, 1.0), 0.0)
        sflux = xp.where(wet, sflux - mean_s, 0.0)
        if _pre_depth_t is not None:
            depth_t, depth_w, sw_w = _pre_depth_t, _pre_depth_w, _pre_sw_w
            _pre_depth_t = _pre_depth_w = _pre_sw_w = _pre_uT = _pre_vT = None
        else:
            depth_w = self.zw * s[None]
            depth_t = self.zc * s[None]
            sw_w = xp.where(tm, self._sw_fraction(depth_w), 0.0)
        if _n2_pre is not None:
            n2 = _n2_pre
        elif self._bt_runner is not None:
            from ._fused_step_kernels import ocean_n2_cuda
            n2 = ocean_n2_cuda(theta, salt, r_t, r_s, h, xp)
        else:
            n2 = self._n2(theta, salt, r_t, r_s, h)
        if p.kpp:
            if p.mixing_stage2:
                kpp_extra = dict(
                    mixing_stage2=True,
                    u_stokes=fc.get("u_stokes", None),
                    ice_frac=ice,
                    H_col=g["H"],
                    h_rough_m=g.get("h_rough_m", None),
                )
            else:
                kpp_extra = {}
            if self._bt_runner is not None:
                kpp_extra["_allow_cuda_fused"] = True
                kpp_extra["_fused_default"] = True
                kpp_extra["_compute_f32"] = use_mixed
                if _fws is not None:
                    kpp_extra["_out_ws"] = _fws
            mix = by_rows(kpp_scheme, self.chunks, self.grid.ny, xp,
                          theta=theta, salt=salt, uT=uT, vT=vT, h=h, depth_t=depth_t, depth_w=depth_w,
                          n2=n2, drho_dt=r_t, drho_ds=r_s, ustar=ustar, q_ns=q_ns, q_sw=q_sw,
                          salt_flux=sflux, sw_frac_w=sw_w, f_abs=self.f_abs2,
                          lat_abs=self.lat_abs2, wet=wet, xp=xp, **kpp_extra)
        else:
            from .kpp import interior

            below = xp.zeros_like(h)
            below[:-1] = h[1:]
            iface = tm & (below > 0)
            ks, km = interior(n2, xp.zeros_like(n2), self.lat_abs2, xp)
            mix = {"kappa_s": xp.where(iface, ks, 0.0), "kappa_m": xp.where(iface, km, 0.0),
                   "nonlocal": xp.zeros_like(h), "hbl": zero2}
        # (the card's transient memory is what bounds T383: every large
        # temporary is dropped at its last use)
        # sw_w is taken again, from the same depths, for the surface heat
        del depth_t, depth_w, uT, vT, sw_w
        # the faces' thicknesses and the hydrostatic pressure are taken after KPP, whose
        # call is the step's peak on a card (the same arithmetic; they were taken first)
        if self._bt_runner is not None and not (p.gm and p.gm_kappa > 0):
            from ._fused_step_kernels import ocean_viscosity_fused_cuda, ocean_baroclinic_mom_cuda
            n_ab = int(round(float(st["books"][BOOKS.index("ab_steps")])))
            do_lap = bool(p.viscosity)
            do_bih = bool(p.visc_biharmonic > 0.0 or p.visc_biharmonic_min > 0.0)
            if do_lap or do_bih:
                if _fws is not None:
                    from ._fused_workspace import ocean_viscosity_v2_cuda
                    vu_visc, vv_visc = ocean_viscosity_v2_cuda(self, u, v, um, vm, tm, do_lap, do_bih, _fws)
                else:
                    vu_visc, vv_visc = ocean_viscosity_fused_cuda(self, u, v, um, vm, tm, do_lap, do_bih)
            else:
                vu_visc, vv_visc = None, None
            # the momentum is binary32 in every route (as in the array code); the mixed step shares these kernels
            Gu, Gv, us, vs, hu, hv, Du, Dv, r_bu, r_bv, w_adv_u, w_adv_v, nu_u, nu_v = ocean_baroclinic_mom_cuda(
                self, st, rhop, s, mix["kappa_m"], vu_visc, vv_visc, n_ab
            )
            del vu_visc, vv_visc
            if consume:
                st.pop("w", None)
                st.pop("gu2", None)
                st.pop("gv2", None)
            taux_u = (0.5 * (taux + ex(taux))).astype(f32)
            if self.tripolar:
                tauy_v_64 = 0.5 * (tauy + nj(tauy))
                tauy_v_64 = tauy_v_64.copy()
                tauy_v_64[-1, :] = 0.5 * (tauy[-1, :] - tauy[-1, ::-1])
                tauy_v = tauy_v_64.astype(f32)
            else:
                tauy_v = (0.5 * (tauy + nj(tauy))).astype(f32)
            ice_u = (0.5 * (ice + ex(ice))).astype(f32)
            ice_v = (0.5 * (ice + nj(ice))).astype(f32)
            r_iu = f32(p.c_io) * ice_u * xp.abs(u[0])
            r_iv = f32(p.c_io) * ice_v * xp.abs(v[0])
            if p.sea_ice != "none" and ice_vel:
                r_iu = xp.where(um[0], f32(0.5) * (ice_drag_t + ex(ice_drag_t)).astype(f32), f32(0.0))
                r_iv = xp.where(vm[0], f32(0.5) * (ice_drag_t + nj(ice_drag_t)).astype(f32), f32(0.0))
                taux_u = taux_u + (f32(RHO0) * r_iu * iu.astype(f32))
                tauy_v = tauy_v + (f32(RHO0) * r_iv * iv.astype(f32))
                del ice_drag_t, iu, iv
            elif p.sea_ice != "none":
                r_iu = xp.zeros_like(r_iu)
                r_iv = xp.zeros_like(r_iv)
            ny = self.grid.ny
            if _fws is not None:
                from ._fused_workspace import ocean_mom_vdiff_pair_and_G_cuda
                uss, vss, GU, GV = ocean_mom_vdiff_pair_and_G_cuda(
                    self, us, vs, u, v, hu, hv, nu_u, nu_v, w_adv_u, w_adv_v,
                    taux_u / f32(RHO0), tauy_v / f32(RHO0), r_bu, r_bv, r_iu, r_iv, _fws
                )
            else:
                uss = by_rows(implicit_diffusion, self.chunks, ny, xp, us, hu, nu_u, f32(dt), xp,
                              top_flux=taux_u / f32(RHO0), bottom_drag=r_bu, top_drag=r_iu,
                              w_adv=w_adv_u, _fused_default=self._bt_runner is not None)
                vss = by_rows(implicit_diffusion, self.chunks, ny, xp, vs, hv, nu_v, f32(dt), xp,
                              top_flux=tauy_v / f32(RHO0), bottom_drag=r_bv, top_drag=r_iv,
                              w_adv=w_adv_v, _fused_default=self._bt_runner is not None)
                if self.tripolar:
                    vss = self._fold_v(vss).astype(f32)
                GU = (hu * (uss - u)).sum(axis=0, dtype=xp.float64) / dt
                GV = (hv * (vss - v)).sum(axis=0, dtype=xp.float64) / dt
            del us, vs, nu_u, nu_v, hu, hv, w_adv_u, w_adv_v
            _fast_bc_used = True
        else:
            _fast_bc_used = False
            su = 0.5 * (s + ex(s))
            sv = 0.5 * (s + nj(s))
            hu64 = g["dzu"].astype(xp.float64) * su[None]
            hv64 = g["dzv"].astype(xp.float64) * sv[None]
            hu = hu64.astype(f32)
            hv = hv64.astype(f32)
            hu_safe = xp.where(um, hu, f32(1.0))
            hv_safe = xp.where(vm, hv, f32(1.0))
            rh = rhop * g["dzt"]
            phi = (GRAVITY / RHO0) * (xp.cumsum(rh, axis=0) - 0.5 * rh)
            zc = -self.zc

            # 3. baroclinic tendencies (float32)
            pgf_u = -((ex(phi) - phi) + (GRAVITY / RHO0) * 0.5 * (rhop + ex(rhop)) * (ex(zc) - zc)) / g["dxu"]
            Gu = xp.where(um, pgf_u, 0.0).astype(f32)
            del pgf_u
            pgf_v = -((nj(phi) - phi) + (GRAVITY / RHO0) * 0.5 * (rhop + nj(rhop)) * (nj(zc) - zc)) / g["dyv"]
            Gv = xp.where(vm, pgf_v, 0.0).astype(f32)
            del pgf_v, phi, zc, rh
            dxu, dyu, dxv, dyv = g32["dxu"], g32["dyu"], g32["dxv"], g32["dyv"]
            dxt, dyt = g32["dxt"], g32["dyt"]
            # The planetary part of the Coriolis term acts on the BAROCLINIC
            # velocity only: the barotropic flow's Coriolis term is the
            # substeps' (alternating, neutral).  Extrapolating the barotropic
            # part with AB3 and subtracting it at n leaves (dt/2) f^2 U, which
            # grows barotropic inertial motion (e-folding ~22 h at 35N:
            # measured as the slump-test blow-up before this split).
            qmask = um & nj_us(um) & vm & ex(vm)
            umb0 = g["Hu"] > 0
            vmb0 = g["Hv"] > 0
            ubar0 = ((st["ubt"] / xp.where(umb0, hu64.sum(axis=0), 1.0))).astype(f32)
            vbar0 = ((st["vbt"] / xp.where(vmb0, hv64.sum(axis=0), 1.0))).astype(f32)
            # Sadourny's energy-conserving form: q = (f + zeta) / h_q at the
            # corners, u_t = avg_y(q avg_x(V h)), v_t = -avg_x(q avg_y(U h)).
            # Dividing by the U-face thickness instead is not energy-conserving
            # where face thicknesses differ (partial cells, steps) and made
            # energy there (measured: a rest state grew 4x a day at a shelf
            # step near 59.5N 6W before this form).
            nface = (um.astype(f32) + nj_us(um).astype(f32) + vm.astype(f32) + ex(vm).astype(f32))
            h_q = (hu + nj_us(hu) + hv + ex(hv)) / xp.maximum(nface, f32(1.0))
            inv_hq = xp.where(nface > 0, f32(1.0) / xp.maximum(h_q, f32(1.0e-3)), f32(0.0))
            del nface, h_q
            Vt = xp.where(vm, (v - vbar0[None]) * hv, f32(0.0))
            Ut = xp.where(um, (u - ubar0[None]) * hu, f32(0.0))
            q = g32["f_q"] * inv_hq
            cor_u = f32(0.5) * (q * f32(0.5) * (Vt + ex(Vt)) + sj(q) * f32(0.5) * (sj(Vt) + ex(sj(Vt))))
            if self.tripolar:
                Ut_n = nj_uv(Ut)
                cor_v = -f32(0.5) * (q * f32(0.5) * (Ut + Ut_n) + wx(q) * f32(0.5) * (wx(Ut) + wx(Ut_n)))
                del Ut_n
            else:
                cor_v = -f32(0.5) * (q * f32(0.5) * (Ut + nj(Ut)) + wx(q) * f32(0.5) * (wx(Ut) + nj(wx(Ut))))
            Gu = Gu + xp.where(um, cor_u, f32(0.0))
            Gv = Gv + xp.where(vm, cor_v, f32(0.0))
            del cor_u, cor_v, Vt, Ut, q
            if p.advection:
                # relative vorticity of the full flow, the same form
                if self.tripolar:
                    zeta = xp.where(qmask, (dyv * (ex(v) - v) - (nj_uv(u * dxu) - u * dxu)) / g32["area_q"],
                                    f32(0.0))
                    zeta = self._fold_q(zeta).astype(f32)
                else:
                    zeta = xp.where(qmask, (dyv * (ex(v) - v) - (nj(u * dxu) - u * dxu)) / g32["area_q"],
                                    f32(0.0))
                q = zeta * inv_hq
                del zeta
                Vt = v * hv
                Ut = u * hu
                cor_u = f32(0.5) * (q * f32(0.5) * (Vt + ex(Vt)) + sj(q) * f32(0.5) * (sj(Vt) + ex(sj(Vt))))
                if self.tripolar:
                    Ut_n = nj_uv(Ut)
                    cor_v = -f32(0.5) * (q * f32(0.5) * (Ut + Ut_n) + wx(q) * f32(0.5) * (wx(Ut) + wx(Ut_n)))
                    del Ut_n
                else:
                    cor_v = -f32(0.5) * (q * f32(0.5) * (Ut + nj(Ut)) + wx(q) * f32(0.5) * (wx(Ut) + nj(wx(Ut))))
                Gu = Gu + xp.where(um, cor_u, f32(0.0))
                Gv = Gv + xp.where(vm, cor_v, f32(0.0))
                del cor_u, cor_v, Vt, Ut, q
            del inv_hq
            if p.advection:
                K = f32(0.25) * (u * u + wx(u * u) + v * v + sj(v * v))
                Gu = Gu - xp.where(um, (ex(K) - K) / dxu, f32(0.0))
                Gv = Gv - xp.where(vm, (nj(K) - K) / dyv, f32(0.0))
                del K
            # Vertical advection of momentum is implicit upwind, inside the
            # vertical viscosity solve (centred and explicit it was unstable
            # where strong flow crosses steep topography: w dt / h reaches
            # several there).  w at the U and V level centres:
            if self.tripolar:
                Gv = self._fold_v(Gv).astype(f32)
            w_adv_u = w_adv_v = None
            if p.advection:
                w = st["w"]
                for comp, (mask, wface) in (("u", (um, f32(0.5) * (w + ex(w)))),
                                            ("v", (vm, f32(0.5) * (w + nj(w))))):
                    wbot = wface * xp.concatenate([mask[1:], xp.zeros_like(mask[:1])]).astype(f32)
                    wtop = xp.concatenate([xp.zeros_like(wbot[:1]), wbot[:-1]])
                    wc = xp.where(mask, f32(0.5) * (wbot + wtop), f32(0.0))
                    if comp == "u":
                        w_adv_u = wc
                    else:
                        w_adv_v = wc
                del wbot, wtop, wface, wc, w
                if consume:
                    st.pop("w", None)
            n_ab = int(round(float(st["books"][BOOKS.index("ab_steps")])))
            if n_ab <= 0:
                Au, Av = Gu, Gv
            elif n_ab == 1:
                Au = f32(1.5) * Gu - f32(0.5) * st["gu1"]
                Av = f32(1.5) * Gv - f32(0.5) * st["gv1"]
            else:
                Au = (f32(23.0) * Gu - f32(16.0) * st["gu1"] + f32(5.0) * st["gu2"]) / f32(12.0)
                Av = (f32(23.0) * Gv - f32(16.0) * st["gv1"] + f32(5.0) * st["gv2"]) / f32(12.0)
            if consume:
                st.pop("gu2", None)
                st.pop("gv2", None)
            if p.viscosity:
                vu, vv = self._viscosity(u, v, um, vm, tm, qmask)
                Au = Au + vu
                Av = Av + vv
            if p.visc_biharmonic > 0.0 or p.visc_biharmonic_min > 0.0:
                bu, bv = self._biharmonic_viscosity(u, v, um, vm, tm, qmask)
                Au = Au + bu
                Av = Av + bv
                del bu, bv
            us = xp.where(um, u + f32(dt) * Au, f32(0.0))
            vs = xp.where(vm, v + f32(dt) * Av, f32(0.0))
            if self.tripolar:
                vs = self._fold_v(vs).astype(f32)
            # implicit vertical viscosity, surface stress, drags
            nu_t = mix["kappa_m"].astype(f32)
            nu_u = f32(0.5) * (nu_t + ex(nu_t))
            nu_v = f32(0.5) * (nu_t + nj(nu_t))
            if p.bottom_sliver_frac > 0.0:
                nu_u = self._bottom_sliver_coupling(nu_u, hu, um)
                nu_v = self._bottom_sliver_coupling(nu_v, hv, vm)
            taux_u = (0.5 * (taux + ex(taux))).astype(f32)
            if self.tripolar:
                tauy_v_64 = 0.5 * (tauy + nj(tauy))
                tauy_v_64 = tauy_v_64.copy()
                tauy_v_64[-1, :] = 0.5 * (tauy[-1, :] - tauy[-1, ::-1])
                tauy_v = tauy_v_64.astype(f32)
            else:
                tauy_v = (0.5 * (tauy + nj(tauy))).astype(f32)
            ice_u = (0.5 * (ice + ex(ice))).astype(f32)
            ice_v = (0.5 * (ice + nj(ice))).astype(f32)
            kb_u = xp.clip(um.sum(axis=0) - 1, 0, nz - 1)
            kb_v = xp.clip(vm.sum(axis=0) - 1, 0, nz - 1)
            ub = xp.take_along_axis(u, kb_u[None], axis=0)[0]
            vb = xp.take_along_axis(v, kb_v[None], axis=0)[0]
            r_bu = f32(p.cd_bottom) * xp.sqrt(ub * ub + f32(p.u_tide ** 2))
            r_bv = f32(p.cd_bottom) * xp.sqrt(vb * vb + f32(p.u_tide ** 2))
            r_iu = f32(p.c_io) * ice_u * xp.abs(u[0])
            r_iv = f32(p.c_io) * ice_v * xp.abs(v[0])
            if p.sea_ice != "none" and ice_vel:
                # the moving ice's drag, implicit: flux r (u_ice - u_new) = r u_ice (explicit) - r u_new (implicit)
                r_iu = xp.where(um[0], f32(0.5) * (ice_drag_t + ex(ice_drag_t)).astype(f32), f32(0.0))
                r_iv = xp.where(vm[0], f32(0.5) * (ice_drag_t + nj(ice_drag_t)).astype(f32), f32(0.0))
                taux_u = taux_u + (f32(RHO0) * r_iu * iu.astype(f32))
                tauy_v = tauy_v + (f32(RHO0) * r_iv * iv.astype(f32))
                del ice_drag_t, iu, iv
            elif p.sea_ice != "none":
                # The moving mEVP ice's stress on the ocean (relative to the ice) arrives in
                # taux/tauy; the drag of motionless ice would count the ice-ocean drag twice.
                r_iu = xp.zeros_like(r_iu)
                r_iv = xp.zeros_like(r_iv)
            ny = self.grid.ny
            uss = by_rows(implicit_diffusion, self.chunks, ny, xp, us, hu, nu_u, f32(dt), xp,
                          top_flux=taux_u / f32(RHO0), bottom_drag=r_bu, top_drag=r_iu,
                          w_adv=w_adv_u, _fused_default=self._bt_runner is not None)
            vss = by_rows(implicit_diffusion, self.chunks, ny, xp, vs, hv, nu_v, f32(dt), xp,
                          top_flux=tauy_v / f32(RHO0), bottom_drag=r_bv, top_drag=r_iv,
                          w_adv=w_adv_v, _fused_default=self._bt_runner is not None)
            if self.tripolar:
                vss = self._fold_v(vss).astype(f32)
            del us, vs, nu_t, nu_u, nu_v, Au, Av, hu, hv, hu_safe, hv_safe, w_adv_u, w_adv_v
        mix.pop("kappa_m", None)
        if p.viscosity and not _fast_bc_used:
            del vu, vv
        if self.spill_mix:
            mix = self._spill(mix)

        # 4. barotropic mode (float64)
        if not _fast_bc_used:
            Du = hu64.sum(axis=0)
            Dv = hv64.sum(axis=0)
        U0, V0 = st["ubt"], st["vbt"]
        umb = g["Hu"] > 0
        vmb = g["Hv"] > 0

        # Energy-conserving barotropic Coriolis (the same Sadourny form as
        # the baroclinic one): q = f / D_q at corners, D_q the mean depth of
        # the wet faces around the corner; dU/dt = D_u avg_y(q avg_x(V)).
        nf = (umb.astype(xp.float64) + nj_us(umb).astype(xp.float64) + vmb.astype(xp.float64)
              + ex(vmb).astype(xp.float64))
        Dq = (Du + nj_us(Du) + Dv + ex(Dv)) / xp.maximum(nf, 1.0)
        q_bt = xp.where(nf > 0, g["f_q"] / xp.maximum(Dq, 1.0e-3), 0.0)
        del nf, Dq

        def vbar(V):
            return 0.5 * (q_bt * 0.5 * (V + ex(V)) + sj(q_bt) * 0.5 * (sj(V) + ex(sj(V)))) * Du

        if self.tripolar:
            def ubar(U):
                U_n = nj_uv(U)
                return 0.5 * (q_bt * 0.5 * (U + U_n) + wx(q_bt) * 0.5 * (wx(U) + wx(U_n))) * Dv
        else:
            def ubar(U):
                return 0.5 * (q_bt * 0.5 * (U + nj(U)) + wx(q_bt) * 0.5 * (wx(U) + nj(wx(U)))) * Dv

        # (the baroclinic tendencies carry no planetary Coriolis term of the
        # barotropic flow, so nothing is subtracted here)
        if not _fast_bc_used:
            GU = ((hu64 * uss).sum(axis=0) - (hu64 * u).sum(axis=0)) / dt
            GV = ((hv64 * vss).sum(axis=0) - (hv64 * v).sum(axis=0)) / dt
        if consume:  # the old velocities' last use
            del u, v
            st.pop("u", None)
            st.pop("v", None)
        GU = xp.where(umb, GU, 0.0)
        GV = xp.where(vmb, GV, 0.0)
        if self.tripolar:
            GV = self._fold_v(GV)
        if getattr(self, "keep_debug", False):
            self.debug = {"GU": GU, "GV": GV, "U0": U0, "V0": V0, "Du": Du, "Dv": Dv}
        M = self.nsub
        dtb = dt / M
        area, dxv64, dyu64 = g["area"], g["dxv"], g["dyu"]
        fast_mode = None
        if self._bt_runner is not None:
            fast_mode = self._bt_runner.run(
                U0, V0, eta, Du, Dv, q_bt, GU, GV, M=M, dt=dt, bebt=p.bebt,
            )
        elif self.tripolar and self.barotropic_cuda and xp.__name__ == "cupy":
            # Fused FP64 substep kernels, the same bits as the loop below
            # (tests/test_arwen_global_ocean_barotropic_cuda.py).
            from .barotropic_cuda import barotropic_subcycle
            fast_mode = barotropic_subcycle(xp, g, eta, U0, V0, Du, Dv, GU, GV, q_bt,
                                            umb, vmb, M, dtb, p.bebt, GRAVITY)
        if fast_mode is not None:
            U, V, Usum, Vsum = fast_mode
        else:
            U, V = U0, V0
            Usum = xp.zeros_like(U0)
            Vsum = xp.zeros_like(V0)
            em = eta
            for m in range(M):
                Usum = Usum + U
                Vsum = Vsum + V
                Uf = U * dyu64
                Vf = V * dxv64
                div = (Uf - wx(Uf) + Vf - sj(Vf)) / area
                en = xp.where(wet, em - dtb * div, 0.0)
                ep = en + p.bebt * (en - em)
                if m % 2 == 0:
                    U = xp.where(umb, U + dtb * (-GRAVITY * Du * (ex(ep) - ep) / g["dxu"]
                                                 + vbar(V) + GU), 0.0)
                    V = xp.where(vmb, V + dtb * (-GRAVITY * Dv * (nj(ep) - ep) / g["dyv"]
                                                 - ubar(U) + GV), 0.0)
                    if self.tripolar:
                        V = self._fold_v(V)
                else:
                    V = xp.where(vmb, V + dtb * (-GRAVITY * Dv * (nj(ep) - ep) / g["dyv"]
                                                 - ubar(U) + GV), 0.0)
                    if self.tripolar:
                        V = self._fold_v(V)
                    U = xp.where(umb, U + dtb * (-GRAVITY * Du * (ex(ep) - ep) / g["dxu"]
                                                 + vbar(V) + GU), 0.0)
                em = en
        Um = Usum / M
        Vm = Vsum / M
        if self.tripolar:
            Vm = self._fold_v(Vm)
        Uf = Um * dyu64
        Vf = Vm * dxv64
        div = (Uf - wx(Uf) + Vf - sj(Vf)) / area
        eta_new = xp.where(wet, eta - dt * div, 0.0)
        s_new = xp.where(wet, 1.0 + eta_new / Hs, 1.0)
        su_n = 0.5 * (s_new + ex(s_new))
        sv_n = 0.5 * (s_new + nj(s_new))
        if _fast_bc_used:
            if _fws is not None:
                from ._fused_workspace import ocean_bt_recon_v2_cuda
                u_new, v_new, Tx, Ty, vol0, h_new = ocean_bt_recon_v2_cuda(self, uss, vss, U, V, Um, Vm, s, s_new, _fws)
            else:
                from ._fused_step_kernels import ocean_bt_recon_cuda
                u_new, v_new, Tx, Ty, vol0, h_new = ocean_bt_recon_cuda(self, uss, vss, U, V, Um, Vm, s, s_new)
            del uss, vss, rhop, r_t, r_s, n2
        else:
            hu_n = g["dzu"].astype(xp.float64) * su_n[None]
            hv_n = g["dzv"].astype(xp.float64) * sv_n[None]
            Du_n = xp.where(umb, hu_n.sum(axis=0), 1.0)
            Dv_n = xp.where(vmb, hv_n.sum(axis=0), 1.0)
            corr_u = (U - (hu_n * uss).sum(axis=0)) / Du_n
            corr_v = (V - (hv_n * vss).sum(axis=0)) / Dv_n
            u_new = xp.where(um, uss + corr_u.astype(f32)[None], f32(0.0))
            v_new = xp.where(vm, vss + corr_v.astype(f32)[None], f32(0.0))
            if self.tripolar:
                v_new = self._fold_v(v_new).astype(f32)
            del uss, vss, hu_n, hv_n

            # tracer transports consistent with <U>
            Du_s = xp.where(umb, Du, 1.0)
            Dv_s = xp.where(vmb, Dv, 1.0)
            un64 = u_new.astype(xp.float64)
            vn64 = v_new.astype(xp.float64)
            ubar_n = (hu64 * un64).sum(axis=0) / Du_s
            vbar_n = (hv64 * vn64).sum(axis=0) / Dv_s
            uh = xp.where(um, hu64 * (un64 - ubar_n[None]) + hu64 * (Um / Du_s)[None], 0.0)
            vh = xp.where(vm, hv64 * (vn64 - vbar_n[None]) + hv64 * (Vm / Dv_s)[None], 0.0)
            if self.tripolar:
                vh = self._fold_v(vh)
            del un64, vn64

            # 5. GM
            if p.gm and p.gm_kappa > 0:
                uh = uh + self._gm(rhop, r_t, r_s, theta, salt, n2, hu64, um, "x")
                vh = vh + self._gm(rhop, r_t, r_s, theta, salt, n2, hv64, vm, "y")
                if self.tripolar:
                    vh = self._fold_v(vh)
            del rhop, r_t, r_s, n2, hu64, hv64

            # 6. tracers
            h_new = g["dzt"] * s_new[None]
            vol0 = h * area
            Tx = uh * dyu64
            del uh
            Ty = vh * dxv64
            if self.tripolar:
                Ty = self._fold_v(Ty)
            del vh
        vol_n = None
        if _fws is not None and use_mixed:
            from ._fused_workspace import vertical_continuity_mixed_cuda
            w_store, w_imp, Tz, vol_res = vertical_continuity_mixed_cuda(
                self, Tx, Ty, h, h_new, dt, VERTICAL_COURANT_MAX, p.tracer_advection, _fws
            )
            # the new volumes now: the mixed step's advection reuses h_new's array for its own volumes
            vol_n = h_new * area
            # the residual goes out in the step's diagnostics: the caller's copy, not the workspace's buffer
            # that the next step overwrites
            vol_res = vol_res.copy()
            # not taken by the column kernel on this route (nothing in the package reads it; the array and
            # binary64 fused routes set it)
            self.last_vertical_courant_max = None
            if not consume:
                # w_store is the workspace's: a state the caller keeps must not change under it next step
                w_store = w_store.copy()
            del h
        elif self._bt_runner is not None:
            from ._cuda_kernels import vertical_continuity_cuda
            w_store, w_imp, Tz, vol_res, self.last_vertical_courant_max = vertical_continuity_cuda(
                Tx, Ty, h, h_new, area, tm, dt, VERTICAL_COURANT_MAX, p.tracer_advection, xp
            )
            del h
        else:
            divh = (Tx - wx(Tx) + Ty - sj(Ty)) / area
            dh = (h_new - h) / dt
            # W at the bottom interface of each level, upward, from the floor up.
            wb = xp.zeros_like(h)
            acc = xp.zeros_like(eta)
            for k in range(nz - 1, -1, -1):
                wb[k] = acc
                acc = xp.where(tm[k], acc - divh[k] - dh[k], 0.0)
            w_store = wb.astype(f32)
            # Adaptive implicit vertical advection: up to a Courant number of
            # VERTICAL_COURANT_MAX through an interface the transport is
            # advected explicitly (flux-limited, below); the excess is implicit
            # upwind in the vertical solve, so steep topography under strong
            # flow (w dt / h of several) stays stable.  After Shchepetkin
            # (2015), in the simplest split.
            vol_res = acc
            h_below = xp.concatenate([h_new[1:], xp.zeros_like(h_new[:1])])
            thin = xp.minimum(h_new, h_below)
            cour = xp.abs(wb) * dt / xp.maximum(thin, 1.0e-6)
            frac = xp.where(cour > VERTICAL_COURANT_MAX, VERTICAL_COURANT_MAX / xp.maximum(cour, 1e-30), 1.0)
            w_imp = wb * (1.0 - frac)
            Tz = wb * frac * area
            self.last_vertical_courant_max = cour.max()
            if not p.tracer_advection:
                w_imp = xp.zeros_like(w_imp)
            del divh, dh, wb, h, h_below, thin, frac, cour
        if p.tracer_advection:
            order = int(round(float(st["books"][0]))) % 2
            # the start volume goes in a holder, so _advect drops it once it has its masked copies
            held = [vol0]
            del vol0
            if self.spill_mix:  # h_new and w_imp wait in pinned host memory through the advection
                parked = self._spill({"h_new": h_new, "w_imp": w_imp})
                del h_new, w_imp
            if use_mixed and _fws is not None:
                from ._fused_workspace import ocean_advect_mixed_v2_cuda
                _v0 = held.pop()
                theta_a, salt_a, vol_a = ocean_advect_mixed_v2_cuda(self, theta, salt, _v0, Tx, Ty, Tz, order, _fws)
                del _v0
            elif use_mixed:
                from ._fused_step_kernels import ocean_advect_mixed_cuda
                _v0 = held.pop()
                theta_a, salt_a, vol_a = ocean_advect_mixed_cuda(theta, salt, _v0, Tx, Ty, Tz, um, vm, tm, self.tripolar, dt, order, xp)
                del _v0
            else:
                theta_a, salt_a, vol_a = self._advect(theta, salt, held, Tx, Ty, Tz, um, vm, tm, order)
            if self.spill_mix:
                parked = self._unspill(parked)
                h_new, w_imp = parked["h_new"], parked["w_imp"]
                del parked
        else:
            theta_a, salt_a, vol_a = theta, salt, vol0
            del vol0
        del Tx, Ty, Tz
        if vol_n is None:
            vol_n = h_new * area
        vol_a = xp.where(tm, vol_a, 1.0)
        # horizontal diffusion
        if p.kappa_h > 0:
            if use_mixed and _fws is not None:
                from ._fused_workspace import ocean_hdiff_mixed_v2_cuda
                theta_a, salt_a = ocean_hdiff_mixed_v2_cuda(self, theta_a, salt_a, vol_a, su_n, sv_n, _fws)
            elif use_mixed:
                from ._fused_step_kernels import ocean_hdiff_mixed_cuda
                theta_a, salt_a = ocean_hdiff_mixed_cuda(self, theta_a, salt_a, vol_a, su_n, sv_n)
            elif self._bt_runner is not None:
                from ._cuda_kernels import ocean_hdiff_cuda
                theta_a, salt_a = ocean_hdiff_cuda(
                    theta_a, salt_a, vol_a, g["dzu"], g["dzv"], su_n, sv_n,
                    dyu64, g["dxu"], dxv64, g["dyv"], um, vm, tm,
                    self.tripolar, float(p.kappa_h), float(dt), xp,
                )
            else:
                hu_n = g["dzu"].astype(xp.float64) * su_n[None]
                hv_n = g["dzv"].astype(xp.float64) * sv_n[None]
                heat_th = theta_a * vol_a
                heat_s = salt_a * vol_a
                for name in ("theta", "salt"):
                    q = theta_a if name == "theta" else salt_a
                    fxd = -p.kappa_h * (hu_n * dyu64) * (ex(q) - q) / g["dxu"]
                    fxd = xp.where(um, fxd, 0.0)
                    fyd = -p.kappa_h * (hv_n * dxv64) * (nj(q) - q) / g["dyv"]
                    fyd = xp.where(vm, fyd, 0.0)
                    if self.tripolar:
                        fyd = self._fold_v(fyd)
                    d = -dt * (fxd - wx(fxd) + fyd - sj(fyd))
                    if name == "theta":
                        heat_th = heat_th + d
                    else:
                        heat_s = heat_s + d
                theta_a = xp.where(tm, heat_th / vol_a, 0.0)
                salt_a = xp.where(tm, heat_s / vol_a, 0.0)
                del heat_th, heat_s, fxd, fyd, d, q, hu_n, hv_n
        rc = RHO0 * CP0
        if self.spill_mix:  # the non-local profile back now, the diffusivities at their solve
            mix["nonlocal"] = xp.asarray(mix["nonlocal"])
        _fused_sfc_vd = False
        if _fws is not None:
            nl = mix.pop("nonlocal")
            kap_t = mix.get("kappa_t", mix["kappa_s"])
            if use_mixed:
                from ._fused_workspace import ocean_tracer_sfc_and_vdiff_pair_mixed_cuda
                _reuse_th = theta if (consume and theta is not theta_a and theta.dtype == xp.float64) else None
                _reuse_sa = salt if (consume and salt is not salt_a and salt.dtype == xp.float64) else None
                theta_c, salt_c, hh_new = ocean_tracer_sfc_and_vdiff_pair_mixed_cuda(
                    self, theta_a, salt_a, vol_a, s, q_sw, q_ns, sflux,
                    nl, w_imp, kap_t, mix["kappa_s"], _fws, out_th=_reuse_th, out_sa=_reuse_sa,
                )
            else:
                from ._fused_workspace import ocean_tracer_sfc_and_vdiff_pair_f64_cuda
                _reuse_th = theta if (consume and theta is not theta_a and theta.dtype == xp.float64) else None
                _reuse_sa = salt if (consume and salt is not salt_a and salt.dtype == xp.float64) else None
                theta_c, salt_c, hh_new = ocean_tracer_sfc_and_vdiff_pair_f64_cuda(
                    self, theta_a, salt_a, vol_a, s, q_sw, q_ns, sflux,
                    nl, w_imp, kap_t, mix["kappa_s"], _fws, out_th=_reuse_th, out_sa=_reuse_sa,
                )
            del vol_a, theta_a, salt_a, nl, w_imp
            _fused_sfc_vd = True
        elif self._bt_runner is not None:
            from ._fused_step_kernels import ocean_tracer_surface_forcing_cuda
            nl = mix.pop("nonlocal")
            theta_b, salt_b, hh, hh_new = ocean_tracer_surface_forcing_cuda(
                self, theta_a, salt_a, vol_a, s, q_sw, q_ns, sflux, nl, w_imp, fast_exp_f32=use_mixed
            )
            del vol_a, theta_a, salt_a, nl
            if self.spill_mix:
                mix = self._unspill(mix)
        else:
            hh = xp.where(tm, vol_a / area, 0.0)
            del vol_a
            sw_w = xp.where(tm, self._sw_fraction(self.zw * s[None]), 0.0)
            top_w = xp.concatenate([xp.ones_like(sw_w[:1]), sw_w[:-1]])
            kmt = g["kmt"]
            is_bottom = (xp.arange(nz).reshape(-1, 1, 1) == (kmt - 1)[None]) & tm
            sw_bot = xp.where(is_bottom, 0.0, sw_w)
            sw_cell = xp.where(tm, top_w - sw_bot, 0.0)
            del sw_w, top_w, is_bottom, sw_bot
            src = q_sw[None] * sw_cell
            del sw_cell
            src[0] = src[0] + q_ns
            nl = mix.pop("nonlocal")
            nl_up = xp.concatenate([xp.zeros_like(nl[:1]), nl[:-1]])
            src = src + q_ns[None] * (nl_up - nl)
            heat = hh * theta_a + dt * src / rc
            del src, theta_a
            ssrc = sflux[None] * (nl_up - nl)
            del nl, nl_up
            ssrc[0] = ssrc[0] + sflux
            sal = hh * salt_a + dt * ssrc
            del ssrc, salt_a
            hsafe = xp.where(tm, hh, 1.0)
            theta_b = xp.where(tm, heat / hsafe, 0.0)
            del heat
            salt_b = xp.where(tm, sal / hsafe, 0.0)
            del sal, hsafe
            if self.spill_mix:
                mix = self._unspill(mix)
            w_imp_top = xp.concatenate([xp.zeros_like(w_imp[:1]), w_imp[:-1]])
            hh_new = xp.where(tm, hh + dt * (w_imp - w_imp_top), 0.0)
            del w_imp_top
        if not _fused_sfc_vd:
            kap_t = mix.get("kappa_t", mix["kappa_s"])
            if use_mixed:
                from ._fused_step_kernels import tracer_vdiff_mixed_cuda
                theta_c = tracer_vdiff_mixed_cuda(theta_b, hh_new, hh, kap_t, w_imp, dt, xp)
                del theta_b
                salt_c = tracer_vdiff_mixed_cuda(salt_b, hh_new, hh, mix["kappa_s"], w_imp, dt, xp)
                del salt_b, w_imp
            else:
                theta_c = by_rows(implicit_diffusion, self.chunks, ny, xp, theta_b, hh_new, kap_t,
                                  dt, xp, w_flux=w_imp, h_old=hh, _fused_default=self._bt_runner is not None)
                del theta_b
                salt_c = by_rows(implicit_diffusion, self.chunks, ny, xp, salt_b, hh_new, mix["kappa_s"],
                                 dt, xp, w_flux=w_imp, h_old=hh, _fused_default=self._bt_runner is not None)
                del salt_b, w_imp
        hh = hh_new
        del hh_new
        # sponge, SSS restoring, SST restoring
        sponge_heat = 0.0
        restoring_heat = 0.0
        restoring_flux = None
        sss_salt = 0.0
        sponge_salt = 0.0
        tg = self.targets or {}
        if p.sponge and self.sponge_rows.size and "sponge" in tg:
            t_star, s_star = tg["sponge"](fc.get("time_s", 0.0))
            rows = slice(int(self.sponge_rows[0]), int(self.sponge_rows[-1]) + 1)
            lam = dt * self.sponge_rate[rows]
            th_r = theta_c[:, rows]
            sa_r = salt_c[:, rows]
            th_new = (th_r + lam * t_star) / (1.0 + lam)
            sa_new = (sa_r + lam * s_star) / (1.0 + lam)
            mk = tm[:, rows]
            th_new = xp.where(mk, th_new, 0.0)
            sa_new = xp.where(mk, sa_new, 0.0)
            vr = vol_n[:, rows]
            sponge_heat = float(((th_new - th_r) * vr).sum()) * rc
            sponge_salt = float(((sa_new - sa_r) * vr).sum())
            theta_c = theta_c.copy()
            salt_c = salt_c.copy()
            theta_c[:, rows] = th_new
            salt_c[:, rows] = sa_new
        if p.sss_piston_m_per_day and "sss" in tg:
            s_star = tg["sss"](fc.get("time_s", 0.0))
            rate = p.sss_piston_m_per_day / 86400.0
            h1 = xp.where(wet, hh[0], 1.0)
            new = xp.where(wet, (salt_c[0] + dt * rate / h1 * s_star) / (1.0 + dt * rate / h1), 0.0)
            sss_salt = float(((new - salt_c[0]) * vol_n[0]).sum())
            salt_c = salt_c.copy()
            salt_c[0] = new
        if p.sst_restoring_days and "sst_target_c" in fc:
            lam = dt / (p.sst_restoring_days * 86400.0)
            t_star = fc["sst_target_c"]
            # a cell with no target (NaN: beyond the source's rows) is not restored
            known = wet & xp.isfinite(t_star)
            new = xp.where(known, (theta_c[0] + lam * t_star) / (1.0 + lam), xp.where(wet, theta_c[0], 0.0))
            restoring_heat = float(((new - theta_c[0]) * vol_n[0]).sum()) * rc
            # the restoring's heat into each column over the step, W m-2 (a diagnostic: where it is
            # large, the forcing's flux is wrong there)
            restoring_flux = xp.where(wet, (new - theta_c[0]) * vol_n[0] * rc
                                      / (xp.where(wet, g["area"], 1.0) * dt), 0.0)
            theta_c = theta_c.copy()
            theta_c[0] = new
        # frazil
        cold = wet & (theta_c[0] < FREEZING_C)
        frazil = xp.where(cold, rc * hh[0] * (FREEZING_C - theta_c[0]), 0.0)
        if self._bt_runner is not None:
            # theta_c and salt_c are newly allocated outputs of implicit_diffusion / tracer_vdiff_mixed_cuda,
            # already 0 on dry cells: level 0 is updated in place (no copy of the 3-D array)
            theta_c[0] = xp.where(cold, FREEZING_C, theta_c[0])
        else:
            theta_c = theta_c.copy()
            theta_c[0] = xp.where(cold, FREEZING_C, theta_c[0])
        # F_bot potential (W per m2 of ice): rho0 cp c_h u*_io (theta_1 - T_f)
        ustar_io = xp.maximum(math.sqrt(p.c_io) * u1, p.ustar_io_min)
        f_bot = xp.where(wet, rc * p.ch_io * ustar_io * xp.maximum(theta_c[0] - FREEZING_C, 0.0), 0.0)

        # books
        b = st["books"]
        bn = b.copy()
        ii = BOOKS.index
        if self._bt_runner is not None:
            _bvals = xp.stack([
                ((q_ns + q_sw) * area2).sum(),
                (frazil * area2).sum(),
                (sflux * area2).sum(),
                mean_s,
                area2_sum,
            ]).get()
            surface_heat = float(_bvals[0]) * dt
            frazil_j = float(_bvals[1])
            sflux_sum = float(_bvals[2]) * dt
            salt_rm = float(_bvals[3]) * float(_bvals[4]) * dt
        else:
            surface_heat = float(((q_ns + q_sw) * area2).sum()) * dt
            frazil_j = float((frazil * area2).sum())
            sflux_sum = float((sflux * area2).sum()) * dt
            salt_rm = float(mean_s) * float(area2.sum()) * dt
        bn[ii("steps")] = b[ii("steps")] + 1
        bn[ii("ab_steps")] = b[ii("ab_steps")] + 1
        bn[ii("heat_sources_j")] = b[ii("heat_sources_j")] + surface_heat + frazil_j + sponge_heat + restoring_heat
        bn[ii("frazil_j")] = b[ii("frazil_j")] + frazil_j
        bn[ii("sponge_heat_j")] = b[ii("sponge_heat_j")] + sponge_heat
        bn[ii("restoring_heat_j")] = b[ii("restoring_heat_j")] + restoring_heat
        bn[ii("salt_sources")] = (b[ii("salt_sources")] + sflux_sum + sss_salt
                                  + sponge_salt)
        bn[ii("sponge_salt")] = b[ii("sponge_salt")] + sponge_salt
        bn[ii("sss_salt")] = b[ii("sss_salt")] + sss_salt
        bn[ii("salt_flux_removed")] = b[ii("salt_flux_removed")] + salt_rm
        new = {
            "theta": (theta_c if self._bt_runner is not None else xp.where(tm, theta_c, 0.0)),
            "salt": (salt_c if self._bt_runner is not None else xp.where(tm, salt_c, 0.0)),
            "u": u_new, "v": v_new, "gu1": Gu, "gu2": st["gu1"], "gv1": Gv, "gv2": st["gv1"],
            "w": w_store, "eta": eta_new, "ubt": U, "vbt": V,
            "hbl": mix["hbl"].astype(f32), "rho_ref": st["rho_ref"], "books": bn,
        }
        diag = {"frazil_j_m2": frazil, "f_bot_w_m2": f_bot, "volume_residual": vol_res}
        if restoring_flux is not None:
            diag["sst_restoring_w_m2"] = restoring_flux
        return new, diag

    def _spill(self, mix: dict) -> dict:
        """The 3-D arrays of ``mix`` copied to pinned host buffers (kept for the
        next step); the card's copies are dropped."""
        out = {}
        for k, a in mix.items():
            if a.ndim < 3:
                out[k] = a
                continue
            buf = self._spill_bufs.get(k)
            if buf is None or buf.shape != a.shape or buf.dtype != a.dtype:
                from cupyx import empty_pinned

                buf = self._spill_bufs[k] = empty_pinned(a.shape, dtype=a.dtype)
            a.get(out=buf)
            out[k] = buf
        return out

    def _unspill(self, mix: dict) -> dict:
        return {k: (self.xp.asarray(a) if isinstance(a, np.ndarray) else a) for k, a in mix.items()}

    def _bottom_sliver_coupling(self, nu, h, mask):
        """Vertical viscosity (interfaces, (nz, ny, nx)) with every bottom
        sliver joined to the face above it.

        A partial bottom cell makes the bottom U or V face as thin as the
        thinner of its two cells, down to 20 % of the level (66 m at 3,300 m).
        Such a sliver is a few tens of metres of water at the foot of a
        330 m level: inside the turbulent bottom boundary layer, which
        couples it to the water above within hours, yet the interior
        viscosity (about 1e-4 m2 s-1) gives it a coupling time of years, and
        on a step of the sea floor no face of the other direction meets it
        at its level, so no Coriolis force restrains it either.  It then runs
        on its own along the step, driven by whatever along-step pressure
        gradient and Coriolis force of the cross-step flow do not balance,
        until its own drag (per unit mass 1/h times larger) stops it.  On
        the 1 degree grid from a GODAS start that ran 0.54 m/s westward at
        3,278 m on the 66 m face at 55.5S 304.5E (the foot of the North
        Scotia Ridge, under an eastward ACC) while the level above moved at
        0.16 m/s, and below 2,000 m every face over 0.3 m/s was such a
        sliver; deep current meters in Drake Passage (cDrake, 50 m above
        the bottom, four years) give means of at most about 0.15 m/s.

        Here a bottom face thinner than ``bottom_sliver_frac`` of its level
        gets, at the interface above it, at least the viscosity that
        couples it to that face at a rate of 1/dt (A = dt nu / delta equal
        to its thickness); the implicit solve then carries one velocity
        through the pair within a few steps.  Momentum is conserved (it is
        a diffusion); faces of half a level or more are not touched."""
        xp = self.xp
        f32 = xp.float32
        nz = self.grid.nz
        kb = xp.clip(mask.sum(axis=0) - 1, 0, nz - 1)
        ka = xp.clip(kb - 1, 0, nz - 1)
        hb = xp.take_along_axis(h, kb[None], axis=0)[0]
        ha = xp.take_along_axis(h, ka[None], axis=0)[0]
        dzb = self.g32["dz_nom"][kb]
        sliver = (kb >= 1) & (ha > 0) & (hb > 0) & (hb < f32(self.p.bottom_sliver_frac) * dzb)
        want = (hb * f32(0.5) * (ha + hb) / f32(self.p.dt)).astype(f32)
        at = (xp.arange(nz).reshape(-1, 1, 1) == ka[None]) & sliver[None]
        return xp.where(at, xp.maximum(nu, want[None]), nu).astype(f32)

    # -- viscosity -------------------------------------------------------------
    def _viscosity(self, u, v, um, vm, tm, qmask):
        xp, g32, p = self.xp, self.g32, self.p
        f32 = xp.float32
        ex, wx, nj, sj = self.ex, self.wx, self.nj, self.sj
        nj_uv = self.nj_uv
        dxt, dyt, dxu, dyu, dxv, dyv = (g32[k] for k in ("dxt", "dyt", "dxu", "dyu", "dxv", "dyv"))
        ax = self.ax_static
        ay = self.ay_static
        if p.visc_smag > 0:
            dT = (u - wx(u)) / dxt - (v - sj(v)) / dyt
            if self.tripolar:
                dS = xp.where(qmask, (nj_uv(u) - u) / g32["dyq"] + (ex(v) - v) / g32["dxq"], f32(0.0))
            else:
                dS = xp.where(qmask, (nj(u) - u) / dyv + (ex(v) - v) / dxv, f32(0.0))
            dS2 = f32(0.25) * (dS * dS + wx(dS * dS) + sj(dS * dS) + wx(sj(dS * dS)))
            amag = f32((p.visc_smag / math.pi) ** 2) * dxt * dyt * xp.sqrt(dT * dT + dS2)
            # Smagorinsky acts on the zonal stress only and at most a third of
            # the forward-Euler limit: at the full limit and in both directions
            # it fed a two-step oscillation of a 30 m shelf cell at the Amazon
            # mouth (the GODAS spin-up blew up on day 10), and in y it would
            # override the 2e3 m2 s-1 the equatorial waves need.
            amag = xp.minimum(amag, f32(1.0 / 3.0) * self.visc_lim)
            axT = xp.maximum(ax, amag)
            ayT = xp.broadcast_to(ay, u.shape)
        else:
            axT = xp.broadcast_to(ax, u.shape)
            ayT = xp.broadcast_to(ay, u.shape)
        axq = f32(0.25) * (axT + ex(axT) + nj(axT) + nj(ex(axT)))
        ayq = f32(0.25) * (ayT + ex(ayT) + nj(ayT) + nj(ex(ayT)))
        fx = xp.where(tm, axT * (u - wx(u)) / dxt, f32(0.0))
        if self.tripolar:
            fy = xp.where(um & self.nj_us(um), ayq * (nj_uv(u) - u) / g32["dyq"], f32(0.0))
            vu = (ex(fx) - fx) / dxu + (fy - sj(fy)) / dyu
            gx = xp.where(vm & ex(vm), axq * (ex(v) - v) / g32["dxq"], f32(0.0))
            gy = xp.where(tm, ayT * (v - sj(v)) / dyt, f32(0.0))
            vv = (gx - wx(gx)) / dxv + (nj(gy) - gy) / dyv
            return xp.where(um, vu, f32(0.0)), self._fold_v(xp.where(vm, vv, f32(0.0))).astype(f32)
        fy = xp.where(um & nj(um), ayq * (nj(u) - u) / dyv, f32(0.0))
        vu = (ex(fx) - fx) / dxu + (fy - sj(fy)) / dyu
        gx = xp.where(vm & ex(vm), axq * (ex(v) - v) / dxv, f32(0.0))
        gy = xp.where(tm, ayT * (v - sj(v)) / dyt, f32(0.0))
        vv = (gx - wx(gx)) / dxv + (nj(gy) - gy) / dyv
        return xp.where(um, vu, f32(0.0)), xp.where(vm, vv, f32(0.0))

    def _biharmonic_viscosity(self, u, v, um, vm, tm, qmask):
        """Griffies & Hallberg (2000) biharmonic Smagorinsky horizontal viscosity:
        ``-nabla . (A_4 nabla (nabla^2 u))`` with exact tripolar north-fold parity.

        Essential at eddy-permitting 1/4-deg (Gulf Stream / Kuroshio / Agulhas)
        to dissipate grid-scale enstrophy without damping mesoscale eddies.
        """
        xp, g32, p = self.xp, self.g32, self.p
        f32 = xp.float32
        ex, wx, nj, sj = self.ex, self.wx, self.nj, self.sj
        nj_us, nj_uv = self.nj_us, self.nj_uv
        dxt, dyt, dxu, dyu, dxv, dyv = (g32[k] for k in ("dxt", "dyt", "dxu", "dyu", "dxv", "dyv"))
        dxq = g32["dxq"] if self.tripolar else dxv
        dyq = g32["dyq"] if self.tripolar else dyv

        # Deformation rate D = sqrt(D_T^2 + D_S^2) at T-points
        dT = (u - wx(u)) / dxt - (v - sj(v)) / dyt
        dS = xp.where(qmask, (nj_uv(u) - u) / dyq + (ex(v) - v) / dxq, f32(0.0))
        dS2 = f32(0.25) * (dS * dS + wx(dS * dS) + sj(dS * dS) + wx(sj(dS * dS)))
        D = xp.sqrt(dT * dT + dS2)
        del dT, dS, dS2
        a4 = xp.maximum(f32(p.visc_biharmonic_min), f32(p.visc_biharmonic ** 2) * self.bih_delta4 * D)
        a4 = xp.minimum(a4, self.bih_lim)
        del D

        # Pass 1: vector Laplacian (Lu, Lv) = nabla^2 (u, v)
        fx1 = xp.where(tm, (u - wx(u)) / dxt, f32(0.0))
        fy1 = xp.where(um & nj_us(um), (nj_uv(u) - u) / dyq, f32(0.0))
        Lu = xp.where(um, (ex(fx1) - fx1) / dxu + (fy1 - sj(fy1)) / dyu, f32(0.0))
        del fx1, fy1

        gx1 = xp.where(vm & ex(vm), (ex(v) - v) / dxq, f32(0.0))
        gy1 = xp.where(tm, (v - sj(v)) / dyt, f32(0.0))
        Lv = xp.where(vm, (gx1 - wx(gx1)) / dxv + (nj(gy1) - gy1) / dyv, f32(0.0))
        if self.tripolar:
            Lv = self._fold_v(Lv).astype(f32)
        del gx1, gy1

        # Pass 2: -nabla . (A_4 nabla (Lu, Lv))
        a4q = f32(0.25) * (a4 + ex(a4) + nj(a4) + nj(ex(a4)))
        fx2 = xp.where(tm, a4 * (Lu - wx(Lu)) / dxt, f32(0.0))
        fy2 = xp.where(um & nj_us(um), a4q * (nj_uv(Lu) - Lu) / dyq, f32(0.0))
        bu = -xp.where(um, (ex(fx2) - fx2) / dxu + (fy2 - sj(fy2)) / dyu, f32(0.0))
        del fx2, fy2, Lu

        gx2 = xp.where(vm & ex(vm), a4q * (ex(Lv) - Lv) / dxq, f32(0.0))
        gy2 = xp.where(tm, a4 * (Lv - sj(Lv)) / dyt, f32(0.0))
        bv = -xp.where(vm, (gx2 - wx(gx2)) / dxv + (nj(gy2) - gy2) / dyv, f32(0.0))
        if self.tripolar:
            bv = self._fold_v(bv).astype(f32)
        del gx2, gy2, Lv, a4, a4q
        return bu, bv

    # -- GM --------------------------------------------------------------------
    def _gm(self, rhop, r_t, r_s, theta, salt, n2, hf, fmask, direction):
        """Eddy-induced transport per unit width through each face level
        (m2 s-1), Ferrari et al. (2010): (c^2 d_zz - N^2) psi = kappa (g/rho0)
        d_x rho on interfaces, psi = 0 at the surface and the floor."""
        # A parameterisation: worked in float32 (memory), psi widened to
        # float64 before it is differenced, so each column's eddy transport
        # sums to zero exactly (differences of float32 values are exact in
        # float64 and their running sums telescope).
        xp, p, g = self.xp, self.p, self.g
        f32 = xp.float32
        if self._bt_runner is not None:
            from ._cuda_kernels import gm_cuda
            dist = self.g32["dxu"] if direction == "x" else self.g32["dyv"]
            return gm_cuda(
                r_t, r_s, theta, salt, n2, hf, fmask, dist, direction,
                self.tripolar, float(p.gm_kappa), float(p.gm_slope_max), xp,
            )
        if direction == "x":
            nb = self.ex
            dist = g["dxu"].astype(f32)
        else:
            nb = self.nj
            dist = g["dyv"].astype(f32)
        # locally referenced horizontal density gradient at levels
        rt = (0.5 * (r_t + nb(r_t))).astype(f32)
        drho = rt * (nb(theta) - theta).astype(f32)
        del rt
        rs = (0.5 * (r_s + nb(r_s))).astype(f32)
        drho = drho + rs * (nb(salt) - salt).astype(f32)
        del rs
        drho = xp.where(fmask, drho / dist, f32(0.0))
        # at interfaces (below level k), defined where level k+1 is wet at the face
        fb = xp.concatenate([fmask[1:], xp.zeros_like(fmask[:1])])
        rhs = xp.where(fb, f32(0.5 * p.gm_kappa * GRAVITY / RHO0)
                       * (drho + xp.concatenate([drho[1:], drho[-1:]])), f32(0.0))
        del drho
        n2f = xp.where(fb, xp.maximum(0.5 * (n2 + nb(n2)), 0.0).astype(f32), f32(0.0))
        hf32 = hf.astype(f32)
        hb = xp.concatenate([hf32[1:], xp.zeros_like(hf32[:1])])
        ds = xp.where(fb, f32(0.5) * (hf32 + hb), f32(1.0))
        c = xp.clip((xp.sqrt(n2f) * xp.where(fb, ds, f32(0.0))).sum(axis=0) / f32(math.pi),
                    f32(0.1), f32(3.0))
        c2 = (c * c)[None]
        a = xp.where(fb, c2 / (xp.where(fmask, hf32, f32(1.0)) * ds), f32(0.0))
        del hf32
        cc = xp.where(fb, c2 / (xp.where(fb, hb, f32(1.0)) * ds), f32(0.0))
        del hb, ds
        b = xp.where(fb, -a - cc - n2f, f32(1.0))
        del n2f
        a[0] = 0.0
        psi = by_rows(thomas, self.chunks, self.grid.ny, xp, a, b, cc, rhs, xp)
        del a, b, cc, rhs
        lim = f32(p.gm_kappa * p.gm_slope_max)
        psi = xp.where(fb, xp.clip(psi, -lim, lim), f32(0.0)).astype(xp.float64)
        psi_top = xp.concatenate([xp.zeros_like(psi[:1]), psi[:-1]])
        return xp.where(fmask, psi_top - psi, 0.0)

    # -- advection -------------------------------------------------------------
    @staticmethod
    def _mc(r, xp):
        f = r.dtype.type
        return xp.maximum(f(0.0), xp.minimum(xp.minimum(f(2.0) * r, f(0.5) * (f(1.0) + r)), f(2.0)))

    def _face_flux(self, q, T, vol, nb, nb2, pb, fmask, fmask_prev, fmask_next, dt, fold_y=False):
        xp = self.xp
        f32 = xp.float32
        pos = T >= 0.0
        qR = nb(q)
        up = xp.where(pos, q, qR)
        dn = xp.where(pos, qR, q)
        uu = xp.where(pos, xp.where(fmask_prev, pb(q), q), xp.where(fmask_next, nb2(q), qR))
        del qR
        dd = dn - up
        del dn
        nz_ = xp.abs(dd) > 0
        r = ((up - uu) / xp.where(nz_, dd, 1.0)).astype(f32)
        del uu
        vup = xp.where(pos, vol, nb(vol))
        c = xp.minimum((xp.abs(T) * dt / xp.maximum(vup, 1.0e-30)).astype(f32), f32(1.0))
        del vup, pos
        lim = xp.where(nz_, self._mc(r, xp), f32(0.0))
        del r
        corr = (f32(0.5) * (f32(1.0) - c) * lim).astype(xp.float64)
        del c, lim
        face = up + corr * dd
        del up, corr, dd
        flx = xp.where(fmask, T * face, 0.0)
        if fold_y and self.tripolar:
            flx = self._fold_v(flx)
        return flx

    def _advect(self, theta, salt, vol, Tx, Ty, Tz, um, vm, tm, order):
        xp = self.xp
        dt = self.p.dt
        if self._bt_runner is not None:
            from ._cuda_kernels import ocean_advect_cuda
            if isinstance(vol, list):  # a holder (step): its volume is dropped here
                vol = vol.pop()
            return ocean_advect_cuda(theta, salt, vol, Tx, Ty, Tz, um, vm, tm, self.tripolar, float(dt), xp)
        ex, wx, nj, sj = self.ex, self.wx, self.nj, self.sj

        def up_k(a):
            return xp.concatenate([a[1:], xp.zeros_like(a[:1])])

        def down_k(a):
            return xp.concatenate([xp.zeros_like(a[:1]), a[:-1]])

        tm_below = up_k(tm)
        face_z = tm & tm_below
        # Unsplit: every face flux from the start-of-step field and volume,
        # one update.  (Dimensional splitting with intermediate volumes was
        # the first form: in a strait cell where strong horizontal
        # convergence is balanced by vertical outflow the x sweep alone can
        # drain the cell, and the GODAS spin-up went non-finite on day 3.)
        # The new volume is h_new * area to rounding, never an intermediate.
            # interface below level k; _face_flux takes T > 0 toward the
            # level below, so the upward transport enters negated.
        if self.tripolar:
            sweeps = (
                (Tx, wx, (ex, lambda a: ex(ex(a)), wx, um, wx(um), ex(um)), False),
                (Ty, sj, (nj, self.nj2, sj, vm, sj(vm), self.nj_vs(vm)), True),
                (-Tz, down_k, (up_k, lambda a: up_k(up_k(a)), down_k, face_z, down_k(face_z),
                               up_k(face_z)), False),
            )
        else:
            sweeps = (
                (Tx, wx, (ex, lambda a: ex(ex(a)), wx, um, wx(um), ex(um)), False),
                (Ty, sj, (nj, lambda a: nj(nj(a)), sj, vm, sj(vm), nj(vm)), False),
                (-Tz, down_k, (up_k, lambda a: up_k(up_k(a)), down_k, face_z, down_k(face_z),
                               up_k(face_z)), False),
            )
        if isinstance(vol, list):  # a holder (step): its volume is dropped here
            vol = vol.pop()
        v = xp.where(tm, vol, 0.0)
        vsafe = xp.where(tm, vol, 1.0e-30)
        del vol
        dv = xp.zeros_like(v)
        for T, back, _, _ in sweeps:
            dv = dv + (T - back(T))
        v_new = v - dt * dv
        del dv
        vol_out = xp.where(tm, v_new, 0.0)
        safe = xp.where(tm, v_new, 1.0)
        del v_new
        out = []
        for q in (theta, salt):
            acc = xp.zeros_like(q)
            for T, back, args, fold_y in sweeps:
                f = self._face_flux(q, T, vsafe, *args, dt, fold_y=fold_y)
                acc = acc + (f - back(f))
                del f
            out.append(xp.where(tm, (q * v - dt * acc) / safe, 0.0))
            del acc
        return out[0], out[1], vol_out


def vertical_modes(grid, n2_profile, nmodes=2):
    """Phase speeds of the first baroclinic modes on the grid's own levels for
    an N^2 profile at the interfaces (flat bottom, rigid lid): the
    eigenproblem d/dz (1/N^2 dp/dz) = -p / c^2 in finite differences."""
    dz = np.diff(grid.z_edges_m)
    nz = dz.size
    n2 = np.asarray(n2_profile, dtype=np.float64)[: nz - 1]
    dzi = 0.5 * (dz[:-1] + dz[1:])
    A = np.zeros((nz, nz))
    for k in range(nz):
        if k > 0:
            c_up = 1.0 / (n2[k - 1] * dzi[k - 1] * dz[k])
            A[k, k - 1] += c_up
            A[k, k] -= c_up
        if k < nz - 1:
            c_dn = 1.0 / (n2[k] * dzi[k] * dz[k])
            A[k, k + 1] += c_dn
            A[k, k] -= c_dn
    lam = np.sort(np.linalg.eigvals(A).real)[::-1]
    lam = lam[lam < -1e-14]
    return [float(1.0 / math.sqrt(-x)) for x in lam[:nmodes]]


__all__ = ["BOOKS", "FREEZING_C", "ICE_DRAG_IMPLICIT", "KELVIN", "OceanModel", "OceanParams", "STATE_ARRAYS",
           "STATE_DTYPES", "vertical_modes"]
