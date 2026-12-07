# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The atmosphere side of ``[ocean] mode = "coupled_ocean"``: ArWen Global drives the
gpuwm-ocean ocean and sea-ice model through that package's coupling interface
(``gpuwm_ocean.coupling``, interface version 1, revision 2 or later).

Experimental, off by default. This module holds no ocean: it gathers the atmosphere's own
surface fields every step, hands their means over each coupling window to
``OceanCoupler.step`` (one call per ocean step, ``coupled_interval_s / coupled_dt_ocn_s``
calls a window), and writes the ocean's SST, ice concentration and ice thickness back onto
the atmosphere's ocean columns. The ocean state rides in the run's physics namespace as
named float64 arrays (``ocean_coupled_state__<group>__<name>``), so checkpoints and restarts
carry it.

What the atmosphere hands over, on its own Gaussian cells:

- imports (air state over the window): 2 m temperature and humidity (``t2``, ``q2``), 10 m
  wind (``u10``, ``v10``), surface pressure (from the spectral log surface pressure),
  RRTMGP downward shortwave and longwave at the surface (``swdown``, ``glw``) and
  precipitation (``rainnc + rainc`` increments);
- open-water fluxes (per unit area of open water, from the atmosphere's own surface layer and
  radiation over its ocean columns): net shortwave, net non-solar heat (net longwave minus
  ``hfx`` minus ``L_v qfx``), wind stress (``pbl_surface_stress_n_m2`` along the 10 m wind),
  precipitation minus evaporation plus land runoff (``water_outflow_kg_m2`` increments,
  routed to the nearest ocean columns), and the upward sensible and latent heat. Over leads
  under the atmosphere's ice cover, the leads' fluxes (``lead_hfx``, ``lead_qfx``) are used.

River water (``[ocean] coupled_ocean_rivers``): "routed" (the default) is the land runoff above,
with the ocean's own river table off (``runoff=False``, so a case built with ``gpuwm-ocean init
--runoff`` does not turn it on by itself); "table" (experimental, opt-in) is the case's river
table, its date moved to each window's midpoint, with the routed land outflow not handed over
(booked as ``land_outflow_not_routed_kg`` beside ``rivers_kg``) so no water is counted twice.

The ocean's ice model always computes its own surface energy balance from the imports.

Conservation, measured each coupling window and kept in the receipt (``books``): the
interface's remap closes heat, freshwater and salt both ways to float64 rounding (the
package's statement); what the atmosphere computed over its own ocean columns and what the
ocean applied over its own open water differ by the two models' land-sea masks and ice
covers, and that difference is reported, not hidden.
"""
from __future__ import annotations

from datetime import timedelta
import hashlib
import math
import re
from pathlib import Path
import time as _time

import numpy as np

from ..ocean_coupler import LEAD_ALBEDO, LEAD_EMISSIVITY, _host, _module_of, _put_array, _resident
from ..ocean_slab import LATENT_HEAT_VAPORIZATION_J_KG, open_water_flux
from .package import ocean_package

PREFIX = "ocean_coupled_"
STATE_PREFIX = PREFIX + "state__"
METADATA_KEY = "ocean_coupled"
PBL_STRESS = "pbl_surface_stress_n_m2"
OUTFLOW = "water_outflow_kg_m2"
AIR_DENSITY = 1.225
RHO_ICE = 917.0
RHO_SNOW = 330.0
#: an air cell is the ocean's (its SST and ice are written) whenever it is an ocean column of
#: the atmosphere that the ocean grid touches at all (``owned`` below; 0.4.x's candidate
#: required half the cell covered and held the start SST on the rest)
#: the ocean step limit: a Courant number of STEP_COURANT for a current of STEP_SPEED_M_S
#: (the fastest top-level current in two 15-day coupled runs on the 1 degree ocean was 2.6 m/s)
#: across the grid's narrowest wet cell. With an 1,800 s step the 0.25 degree ocean blew up
#: within 6 hours on its first wet row under the closed 85 N cap (2.5 km cells, 2.7 m/s at 3 h:
#: Courant 1.95); at 300 s it ran 5 days.
STEP_COURANT = 0.5
STEP_SPEED_M_S = 2.5
#: a top-level ocean temperature outside these (C) is a blown-up ocean, not weather
SST_MIN_C = -5.0
SST_MAX_C = 45.0

ACCUMULATORS = (
    "acc_q_sw_open", "acc_q_ns_open", "acc_sh_open", "acc_lh_open", "acc_taux_open",
    "acc_tauy_open", "acc_fw_open", "acc_runoff_kg_m2", "acc_open_weight",
    "acc_q_sfc_ice", "acc_dq_dt_ice", "acc_tsfc_ref_ice", "acc_sublim_ice",
    "acc_rain_ice", "acc_snow_ice", "acc_sh_ice", "acc_lh_ice", "acc_alb_ice",
    "acc_taux_ice", "acc_tauy_ice", "acc_ice_weight",
    "acc_T_atm", "acc_q_atm", "acc_u_atm", "acc_v_atm", "acc_p_atm", "acc_swdn", "acc_lwdn",
    "acc_precip",
)
HELD = ("sst_atm", "ice_frac_atm", "ice_thick_atm", "prev_precip", "prev_outflow")
#: under ``coupled_ocean_rivers = "table"`` only: the routed land outflow the window did not hand
#: over (kg/m2 of each receiving column), so its integral is booked beside the rivers'
NOT_ROUTED = "acc_outflow_not_routed_kg_m2"
#: the case's river table (``gpuwm-ocean init --runoff``)
RIVER_TABLE = "runoff.npz"


def river_kwargs(model_cls, rivers: str, case_dir) -> dict:
    """The river keyword for ``CoupledOceanIce.real``. "routed" (the default): the ocean's own
    rivers off (``runoff=False``), so a case built with ``--runoff`` does not turn them on by
    itself and the land outflow is not counted twice; a gpuwm-ocean without river runoff takes
    no keyword and has none. "table": the case's ``runoff.npz``, refused by name when the
    installed gpuwm-ocean has no river runoff."""
    import inspect

    try:
        takes = "runoff" in inspect.signature(model_cls.__init__).parameters
    except (TypeError, ValueError):
        takes = False
    if rivers == "table":
        if not takes:
            raise ValueError(
                '[ocean] coupled_ocean_rivers = "table" needs a gpuwm-ocean with river runoff '
                "(CoupledOceanIce(runoff=...), gpuwm-ocean 0.1.0 or later); the installed one has "
                'none; upgrade it with: pip install "gpuwm-global[ocean]"')
        return {"runoff": str(Path(case_dir) / RIVER_TABLE)}
    if rivers != "routed":
        raise ValueError(f'[ocean] coupled_ocean_rivers must be "routed" or "table"; got {rivers!r}')
    return {"runoff": False} if takes else {}
TAPE_PREFIX = PREFIX + "tape_"

#: The most mean ice thickness (m) the coupled ocean hands the atmosphere and its tapes: the
#: cap the analysis start puts on its own sea ice (surface_seeding.MAX_SEA_ICE_THICKNESS_M).
#: THE BREAKAGE THIS PREVENTS: gpuwm-ocean's air-side thickness is the remapped ice volume over
#: the remapped concentration wherever the concentration is above 1e-3, and its thin-ice
#: cells hold volume with almost no area (1 degree grid, 72 h: 176 cells at 1e-3 to 1e-2
#: concentration up to 11.1 m; the ice per cell area there grew 0.021, 0.028, 0.035 m over
#: the three days, so the ratio has no bound of its own).  The ice physics reads the
#: thickness clipped to 0.1 to 5 m (frozen_surface), so only the written products saw it.
#: Under the cap nothing changes (the 72 h run's largest is 11.09 m).
ICE_THICK_CAP_M = 50.0
#: tape name -> (interface field, physics array)
TAPE_FIELDS = {
    "SST": "sst_k", "SSH": "ssh_m", "UOCE": "u_m_s", "VOCE": "v_m_s", "HBL": "hbl_m",
    "ICECONC": "ice_conc", "ICETHICK": "ice_thick_m",
}
_TAPE_FROM_FIELDS = {"sst_k": "sst", "ssh_m": "ssh", "u_m_s": "u", "v_m_s": "v", "hbl_m": "hbl",
                     "ice_conc": "ice_frac", "ice_thick_m": "ice_thick"}
TAPE_FIELD_ATTRS = {
    "SST": {"units": "K", "description": "sea surface temperature: the coupled ocean's (gpuwm-ocean) "
            "top-level temperature on the ocean columns, the skin temperature elsewhere"},
    "SSH": {"units": "m", "description": "the coupled ocean's sea surface height (0 off its columns)"},
    "UOCE": {"units": "m s-1", "description": "the coupled ocean's top-level eastward current (0 off its columns)"},
    "VOCE": {"units": "m s-1", "description": "the coupled ocean's top-level northward current (0 off its columns)"},
    "HBL": {"units": "m", "description": "the coupled ocean's K-profile boundary-layer depth (0 off its columns)"},
    "ICECONC": {"units": "1", "description": "the coupled sea ice's concentration on the ocean's columns, "
                "the atmosphere's own sea-ice fraction elsewhere"},
    "ICETHICK": {"units": "m", "description": "the coupled sea ice's mean thickness where there is ice on the "
                 "ocean's columns, the atmosphere's own sea-ice thickness elsewhere"},
}


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tape_fields(arrays: dict, skin_k=None, sea_ice_fraction=None, sea_ice_thickness_m=None) -> dict[str, np.ndarray]:
    """The coupled ocean's tape planes from a checkpoint's arrays (``physics__`` names or the
    namespace's own). Off the ocean's columns (land, lakes, the closed polar cap, seas the
    ocean grid drops) SST is the skin and ICECONC / ICETHICK the atmosphere's own surface
    ice, when those planes are given, so a picture or a regional parent sees no 0 there."""
    out = {}
    for tape, name in TAPE_FIELDS.items():
        for key in (f"physics__{TAPE_PREFIX}{name}", f"{TAPE_PREFIX}{name}"):
            if key in arrays:
                out[tape] = np.asarray(_host(arrays[key]), dtype=np.float64)
                break
    if "SST" not in out:
        return out
    owned = out["SST"] > 0.0
    for tape, plane in (("SST", skin_k), ("ICECONC", sea_ice_fraction), ("ICETHICK", sea_ice_thickness_m)):
        if tape in out and plane is not None:
            out[tape] = np.where(owned, out[tape], np.asarray(_host(plane), dtype=np.float64))
    return out


def _write_whole(xp, target, value) -> None:
    """Write ``value`` over the whole of a surface or namespace plane.

    A plane the card holds is written in place, as it always was. A plane the host tier
    holds (``--host-spill``: the surface and physics slices) has no item assignment: its
    slot is replaced through the tier (``SpilledArray.store``), cast and broadcast to the
    slot's own dtype and shape first, which is what the in-place write did implicitly.
    The cost is one whole-plane device-to-host copy per write, on the tier's outbound
    stream, at each coupling window (not each step)."""
    from ..spill import spilled

    if spilled(target):
        target.store(xp.ascontiguousarray(
            xp.broadcast_to(xp.asarray(value, dtype=target.dtype), target.shape)))
    else:
        target[...] = value


def state_array_name(flat_name: str) -> str:
    """The physics-namespace name of one of gpuwm-ocean's named state arrays."""
    return STATE_PREFIX + flat_name.replace("/", "__")


class CoupledOceanIceProvider:
    """SurfaceBoundary provider: ArWen Global's atmosphere drives gpuwm-ocean."""

    kind = "coupled_ocean"

    def __init__(self, options, grid, *, start_time, cold_surface: dict,
                 physics_mode: str = "arwen-native", case_dir=None,
                 coupling_interval_s: float | None = None, dt_ocn_s: float | None = None) -> None:
        from ..statics import lake_columns
        from ..surface_series import _utc

        self.C, self.ocean_version = ocean_package()
        self.options = options
        self.start = _utc(start_time)
        self.physics_mode = str(physics_mode)
        self.coupling_s = float(coupling_interval_s if coupling_interval_s is not None
                                else options.coupled_interval_s)
        self.dt_ocn_s = float(dt_ocn_s if dt_ocn_s is not None else options.coupled_dt_ocn_s)
        ratio = self.coupling_s / self.dt_ocn_s
        if not (self.dt_ocn_s > 0.0 and ratio >= 1.0 and abs(ratio - round(ratio)) <= 1.0e-9):
            raise ValueError(
                f'[ocean] mode = "coupled_ocean": coupled_interval_s = {self.coupling_s:g} s is not '
                f"a whole number of ocean steps of coupled_dt_ocn_s = {self.dt_ocn_s:g} s")
        self.ocean_steps = int(round(ratio))

        cdir = Path(case_dir or options.coupled_case).expanduser().resolve()
        for name in ("grid.bin", "start.npz"):
            if not (cdir / name).is_file():
                raise FileNotFoundError(
                    f"the coupled ocean case {cdir} has no {name}; build one with "
                    "`gpuwm-ocean fetch` and `gpuwm-ocean init --date YYYY-MM-DD --res 1 --out DIR`")
        self.case_dir = cdir
        self.case_date = _case_date(cdir)
        if self.case_date != self.start.date().isoformat():
            raise ValueError(
                f'[ocean] mode = "coupled_ocean": the ocean case {cdir} starts on {self.case_date} '
                f"and the atmosphere on {self.start.date().isoformat()}; build a case for the "
                "atmosphere's start day (`gpuwm-ocean init --date YYYY-MM-DD`)")
        self.grid_sha256 = _sha256(cdir / "grid.bin")
        self.start_sha256 = _sha256(cdir / "start.npz")

        lat = np.asarray(grid.latitude_deg, dtype=np.float64)
        lon = np.asarray(grid.longitude_deg, dtype=np.float64)
        self.latitude_deg, self.longitude_deg = lat, lon
        self.shape = (int(lat.size), int(lon.size))
        f = {k: np.asarray(v, dtype=np.float64) for k, v in cold_surface.items()}
        self.cold = f
        land = f["land_fraction"].astype(np.float32)
        lake = f["lake_fraction"].astype(np.float32)
        ice0 = f["sea_ice_fraction"].astype(np.float32)
        lake0 = np.asarray(lake_columns(land, lake, np, sea_ice_fraction=ice0))
        lake_any = np.asarray(lake_columns(land, lake, np))
        self.ocean = (land <= np.float32(0.5)) & ~lake_any & ~lake0

        from gpuwm_ocean import grid as OG
        from gpuwm_ocean.model import CoupledOceanIce

        self.rivers = str(getattr(options, "coupled_ocean_rivers", "routed") or "routed")
        self.river_table_sha256 = None
        if self.rivers == "table":
            self.river_table_sha256 = _sha256(cdir / RIVER_TABLE) if (cdir / RIVER_TABLE).is_file() else None
        try:
            self.model = CoupledOceanIce.real(cdir, dt=self.dt_ocn_s,
                                              **river_kwargs(CoupledOceanIce, self.rivers, cdir))
        except ValueError as exc:
            # gpuwm-ocean refuses a step over its grid's limit itself (the same rule as below,
            # the polar filter's width included); say it in this run's own key and name the
            # step that fits the window.
            limit = re.search(r"step limit of ([0-9.]+) s", str(exc))
            if limit is None:
                raise
            top = float(limit.group(1))
            fits = [self.coupling_s / n for n in range(1, 1 + int(self.coupling_s))
                    if self.coupling_s / n <= top and float(self.coupling_s / n).is_integer()]
            hint = f"; coupled_dt_ocn_s = {fits[0]:g} fits this window" if fits else ""
            raise ValueError(
                f'[ocean] mode = "coupled_ocean": coupled_dt_ocn_s = {self.dt_ocn_s:g} s is over '
                f"this ocean grid's step limit of {top:.0f} s (gpuwm-ocean: {exc}){hint}") from exc
        self.rivers_table = self.rivers == "table"
        if self.rivers_table and not getattr(self.model, "runoff_on", False):
            raise ValueError(
                f'[ocean] coupled_ocean_rivers = "table": the coupled ocean case {cdir} put no river '
                "into the ocean (its runoff.npz places none on this grid)")
        self.dx_min_m = _wet_dx_min(self.model)
        # where gpuwm-ocean's high-latitude polar filter acts, the step limit is taken across its
        # width instead of the narrowest wet cell (gpuwm-ocean's own step_limit: the larger of the
        # two); where it does not act, the narrowest wet cell's side, dx or dy
        passes = int(getattr(self.model, "polar_filter_passes", 0))
        width = float(getattr(self.model, "polar_filter_dx_m", 0.0))
        self.dx_eff_min_m = max(self.dx_min_m, width) if passes > 0 else self.dx_min_m
        self.dt_ocn_max_s = STEP_COURANT * self.dx_eff_min_m / STEP_SPEED_M_S
        if self.dt_ocn_s > self.dt_ocn_max_s:
            fits = [self.coupling_s / n for n in range(1, 1 + int(self.coupling_s))
                    if self.coupling_s / n <= self.dt_ocn_max_s and float(self.coupling_s / n).is_integer()]
            hint = f"; coupled_dt_ocn_s = {fits[0]:g} fits this window" if fits else ""
            raise ValueError(
                f'[ocean] mode = "coupled_ocean": coupled_dt_ocn_s = {self.dt_ocn_s:g} s is over this '
                f"ocean grid's step limit of {self.dt_ocn_max_s:.0f} s (a Courant number of "
                f"{STEP_COURANT:g} for a {STEP_SPEED_M_S:g} m/s current across its narrowest wet "
                f"cell, {self.dx_min_m:.0f} m, or the polar filter's width where the filter acts, "
                f"{self.dx_eff_min_m:.0f} m){hint}")
        weights = np.asarray(grid.quadrature_weights, dtype=np.float64)
        dlon = 2.0 * math.pi / float(self.shape[1])
        self.area_a = (OG.R_EARTH ** 2 * dlon * weights)[:, None] * np.ones((1, self.shape[1]))
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        cells = self.C.air_cells(la, lo, self.area_a,
                                 name=f"arwen-global-gaussian-{self.shape[0]}x{self.shape[1]}")
        self.cpl = self.C.OceanCoupler(self.model, cells)
        cp = self.model.cp
        wet = cp.asnumpy(self.cpl.wet_area_m2).reshape(self.shape)
        self.coverage = np.clip(wet / self.area_a, 0.0, 1.0)
        self.owned = self.ocean & (wet > 0.0)
        self.wet_air = wet > 0.0
        # Air cells the ocean grid touches that are not the atmosphere's ocean columns take the
        # open-water fluxes of the nearest owned column (the atmosphere has none of its own there).
        dst = np.nonzero((self.wet_air & ~self.owned).ravel())[0]
        src = np.nonzero(self.owned.ravel())[0]
        self.fill_dst = dst.astype(np.int64)
        self.fill_src = np.zeros(0, dtype=np.int64)
        if dst.size and src.size:
            from scipy.spatial import cKDTree

            xyz = _unit_vectors(la.ravel(), lo.ravel())
            _, near = cKDTree(xyz[src]).query(xyz[dst])
            self.fill_src = src[np.asarray(near)].astype(np.int64)
        self.ice_record_s = self.coupling_s
        self._route_land_to_ocean = None
        self._device: dict = {}
        self._state = None
        self._ostate = None
        self.books: list[dict] = []
        self.stats: dict[str, object] = {
            "owned_columns": int(self.owned.sum()),
            "static_sst_ocean_overlap_columns": int((self.ocean & self.wet_air & ~self.owned).sum()),
            "wet_air_columns": int(self.wet_air.sum()),
            "filled_from_nearest_owned": int(self.fill_dst.size),
            "owned_area_m2": float((self.area_a * self.owned).sum()),
            "ocean_wet_area_m2": float(cp.sum(self.cpl.ocean_area_m2 * self.model.geo["mask_t"])),
            "couplings": 0,
            "ocean_steps": 0,
            "ocean_seconds": 0.0,
        }

    # -- helpers --------------------------------------------------------------------
    def _on(self, xp, name: str, value: np.ndarray):
        key = (xp.__name__, name)
        if key not in self._device:
            self._device[key] = xp.asarray(value)
        return self._device[key]

    def _build_runoff_routing(self):
        if self._route_land_to_ocean is None:
            from scipy.spatial import cKDTree

            la, lo = np.meshgrid(self.latitude_deg, self.longitude_deg, indexing="ij")
            own_idx = np.nonzero(self.owned.ravel())[0]
            land_idx = np.nonzero((~self.owned).ravel())[0]
            k = min(64, int(own_idx.size))
            xyz = _unit_vectors(la.ravel(), lo.ravel())
            _, near = cKDTree(xyz[own_idx]).query(xyz[land_idx], k=k)
            near = np.asarray(near).reshape(land_idx.size, k)
            self._route_land_to_ocean = (land_idx.astype(np.int64), own_idx[near].astype(np.int64))
        return self._route_land_to_ocean

    def _route_runoff(self, outflow_kg_m2, xp):
        """Land water outflow (kg/m2 over the step) shared equally by mass among the 64
        nearest owned ocean columns; returned as kg/m2 of each receiving column. One
        row-per-thread sum on the card a step, in a fixed order, so a run repeats and restarts
        byte for byte (a library sparse product's default algorithm need not: measured, a
        restart at 27 h then differed in the runoff alone). The routing rows are built once."""
        from scipy import sparse as sp

        key = (xp.__name__, "runoff_rows")
        if key not in self._device:
            land_idx, ocn_idx = self._build_runoff_routing()
            n, k = int(self.area_a.size), int(ocn_idx.shape[1])
            area = self.area_a.ravel()
            rows = ocn_idx.ravel()
            cols = np.repeat(land_idx, k)
            vals = area[cols] / (float(k) * area[rows])
            m = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))  # duplicates summed, host, once
            m.sort_indices()
            self._device[key] = (m if xp.__name__ != "cupy" else
                                 (xp.asarray(m.indptr.astype(np.int64)), xp.asarray(m.indices.astype(np.int64)),
                                  xp.asarray(m.data.astype(np.float64)), n))
        mass = xp.maximum(xp.asarray(outflow_kg_m2, dtype=xp.float64).ravel(), 0.0)
        if xp.__name__ != "cupy":
            return (self._device[key] @ mass).reshape(self.shape)
        indptr, indices, data, n = self._device[key]
        out = xp.zeros(n, dtype=xp.float64)
        threads = 256
        _route_kernel(xp)(((n + threads - 1) // threads,), (threads,),
                          (indptr, indices, data, mass, out, np.int64(n)))
        return out.reshape(self.shape)

    def _land_outflow(self, physics, plane, xp):
        """This step's land outflow routed to the nearest owned ocean columns (kg/m2 of each
        receiving column), as the ocean takes it. Under ``coupled_ocean_rivers = "table"`` the
        ocean's own river table brings the rivers, so the routed water is added up in
        :data:`NOT_ROUTED` (booked per window as ``land_outflow_not_routed_kg``) and nothing of
        it is handed over: the same water is not counted twice."""
        outflow_now = plane(OUTFLOW)
        outflow_inc = xp.maximum(outflow_now - plane(PREFIX + "prev_outflow"), 0.0)
        runoff_inc = self._route_runoff(outflow_inc, xp)
        _put_array(physics, PREFIX + "prev_outflow", outflow_now)
        if not getattr(self, "rivers_table", False):
            return runoff_inc
        owned = self._on(xp, "owned", self.owned)
        _put_array(physics, PREFIX + NOT_ROUTED, plane(PREFIX + NOT_ROUTED) + xp.where(owned, runoff_inc, 0.0))
        return xp.zeros(self.shape, dtype=xp.float64)

    def _set_river_date(self, t: float, window_s: float):
        """The ocean's river date for the window ending at ``t``: its midpoint (gpuwm-ocean
        holds each month's flow at mid-month, linear between). "table" only; returns it."""
        when = self.start + timedelta(seconds=float(t) - 0.5 * float(window_s))
        self.model.set_date(when)
        return when

    def _precip_total(self, state, xp):
        arrays = state.physics_state.arrays
        total = xp.zeros(self.shape, dtype=xp.float64)
        for name in ("rainnc", "rainc"):
            if name in arrays:
                total = total + xp.asarray(_resident(xp, arrays[name]), dtype=xp.float64)
        return total

    def _surface_pressure_pa(self, state, xp, model=None):
        if model is not None and hasattr(model, "transform") and hasattr(state, "atmosphere"):
            lnps_spec = getattr(state.atmosphere, "log_surface_pressure", None)
            if lnps_spec is not None:
                lnps = xp.asarray(model.transform.inverse(lnps_spec), dtype=xp.float64)
                if lnps.shape == self.shape:
                    return xp.exp(lnps)
        arrays = state.physics_state.arrays
        if "psfc" in arrays:
            return xp.asarray(_resident(xp, arrays["psfc"]), dtype=xp.float64)
        raise ValueError('[ocean] mode = "coupled_ocean": no surface pressure (the spectral log '
                         "surface pressure or a psfc plane) to hand the ocean")

    def _surface_planes(self, fields, xp) -> dict:
        """sst_atm, ice_frac_atm, ice_thick_atm and the tape planes from ``cpl.fields``."""
        owned = self._on(xp, "owned", self.owned)
        out = {}

        def on_air(v):
            return xp.where(owned, xp.asarray(v, dtype=xp.float64).reshape(self.shape), 0.0)

        out[PREFIX + "sst_atm"] = on_air(fields["sst"])
        out[PREFIX + "ice_frac_atm"] = xp.clip(on_air(fields["ice_frac"]), 0.0, 1.0)
        out[PREFIX + "ice_thick_atm"] = xp.clip(on_air(fields["ice_thick"]), 0.0, ICE_THICK_CAP_M)
        for tape, key in _TAPE_FROM_FIELDS.items():
            plane = on_air(fields[key])
            if key == "ice_thick":
                plane = xp.minimum(plane, ICE_THICK_CAP_M)
            out[TAPE_PREFIX + tape] = plane.astype(xp.float32)
        return out

    def _ocean_state(self, physics, xp):
        """The ocean state: the cached one while the physics namespace still holds its arrays
        (the same objects), else read back from the namespace (a restart)."""
        names = self._flat_names()
        if self._ostate is not None:
            flat = self.C.flat_state(self._ostate)
            if all(physics.arrays.get(state_array_name(n)) is flat[n] for n in names):
                return self._ostate
        arrays = {n: _resident(xp, physics.arrays[state_array_name(n)]) for n in names}
        self._ostate = self.C.state_from_flat(self.model, arrays)
        return self._ostate

    def _write_state(self, physics, ostate) -> None:
        for name, arr in self.C.flat_state(ostate).items():
            _put_array(physics, state_array_name(name), arr)
        self._ostate = ostate

    def _sync_ice_surface(self, state, ostate, fields_out, xp) -> None:
        """Align the atmosphere's 4-node sea-ice column and snow depth with gpuwm-ocean
        without touching Noah's water-conserving snow mass (noah_snow)."""
        if not hasattr(state.surface, "soil_temperature_k"):
            return
        from ..physics.frozen_surface import blended_surface_temperature
        from ..statics import SEA_ICE_THRESHOLD

        owned = self._on(xp, "owned", self.owned)
        arrays = state.physics_state.arrays
        ice_sfc = self.cpl.ice_surface_fields(ostate)
        ice_frac_new = xp.clip(xp.asarray(fields_out["ice_frac"], dtype=xp.float64).reshape(self.shape), 0.0, 1.0)
        sync_ice = owned & (ice_frac_new >= float(SEA_ICE_THRESHOLD))
        tsfc_i = xp.asarray(ice_sfc["tsfc_ice"], dtype=xp.float32).reshape(self.shape)
        t_layers_i = xp.asarray(ice_sfc["T_ice_k"], dtype=xp.float32).reshape((-1,) + self.shape)
        snow_d_i = xp.asarray(ice_sfc["snow_depth"], dtype=xp.float32).reshape(self.shape)
        col_cur = xp.asarray(_resident(xp, state.surface.soil_temperature_k), dtype=xp.float32)
        col_new = col_cur.copy()
        col_new[0] = xp.where(sync_ice, tsfc_i, col_cur[0])
        for lk in range(1, min(int(col_new.shape[0]), int(t_layers_i.shape[0]) + 1)):
            col_new[lk] = xp.where(sync_ice, t_layers_i[lk - 1], col_cur[lk])
        _write_whole(xp, state.surface.soil_temperature_k, col_new)
        if "noah_tslb" in arrays:
            _write_whole(xp, arrays["noah_tslb"], col_new)
        if "noah_snowh" in arrays:
            _write_whole(xp, arrays["noah_snowh"],
                         xp.where(sync_ice, snow_d_i, _resident(xp, arrays["noah_snowh"])))
        blended_skin = blended_surface_temperature(col_new[0], ice_frac_new.astype(xp.float32), xp)
        _write_whole(xp, state.surface.temperature_k,
                     xp.where(sync_ice, blended_skin, _resident(xp, state.surface.temperature_k)))

    # -- cold start and restart -----------------------------------------------------------
    def _flat_names(self) -> list[str]:
        if getattr(self, "_names", None) is None:
            self._names = list(self.C.flat_state(
                self._ostate if self._ostate is not None else self.model.initial_state()))
        return self._names

    def _accumulators(self) -> tuple[str, ...]:
        return ACCUMULATORS + ((NOT_ROUTED,) if getattr(self, "rivers_table", False) else ())

    def state_names(self) -> tuple[str, ...]:
        return (tuple(state_array_name(n) for n in self._flat_names())
                + tuple(PREFIX + k for k in self._accumulators() + HELD)
                + tuple(TAPE_PREFIX + k for k in TAPE_FIELDS.values()))

    def initial_arrays(self, cold_surface: dict) -> dict:
        cp = self.model.cp
        ostate = self.model.initial_state()
        out = {state_array_name(n): a for n, a in self.C.flat_state(ostate).items()}
        for name in self._accumulators() + HELD:
            out[PREFIX + name] = cp.zeros(self.shape, dtype=cp.float64)
        out.update(self._surface_planes(self.cpl.fields(ostate), cp))
        # The native physics writes the YSU surface momentum sink into this plane when it is
        # present; the coupler reads it as the open-water stress.
        out[PBL_STRESS] = cp.zeros(self.shape, dtype=cp.float32)
        self._ostate = ostate
        return out

    def initialize(self, state) -> None:
        from ..ocean_rules import cold_surface_planes

        xp = _module_of(state.surface.temperature_k)
        if xp.__name__ != "cupy":
            raise ValueError('[ocean] mode = "coupled_ocean" runs on a card (backend = "cupy")')
        for name, val in self.initial_arrays(cold_surface_planes(state.surface)).items():
            _put_array(state.physics_state, name, xp.asarray(val))
        arrays = state.physics_state.arrays
        _put_array(state.physics_state, PREFIX + "prev_precip", self._precip_total(state, xp))
        if OUTFLOW in arrays:
            _put_array(state.physics_state, PREFIX + "prev_outflow",
                       xp.asarray(_resident(xp, arrays[OUTFLOW]), dtype=xp.float64))
        state.physics_state.metadata[METADATA_KEY] = {
            "last_update_s": float(state.time_s), "last_couple_s": float(state.time_s),
            "acc_s": 0.0, "couplings": 0,
            # the running totals named here were read at the start: a plane the physics
            # writes only after its first step is seeded there instead, so its whole
            # accumulated value is never handed over as one step's increment
            "seeded": sorted(n for n in (OUTFLOW, "rainnc", "rainc") if n in arrays),
        }
        self._sync_ice_surface(state, self._ostate, self.cpl.fields(self._ostate), xp)
        self._state = state

    def check_state(self, state, label: str) -> None:
        missing = [n for n in self.state_names() if n not in state.physics_state.arrays]
        if missing or METADATA_KEY not in state.physics_state.metadata:
            raise ValueError(f"{label} carries no coupled-ocean state "
                             f"({', '.join(missing[:4]) or METADATA_KEY} missing)")
        if PBL_STRESS not in state.physics_state.arrays:
            xp = _module_of(state.surface.temperature_k)
            _put_array(state.physics_state, PBL_STRESS, xp.zeros(self.shape, dtype=xp.float32))
        self._ostate = None
        self._state = state

    # -- the SurfaceBoundary provider contract ------------------------------------------------
    def record_index(self, t: float) -> int:
        return int(math.floor((float(t) + 1.0e-6) / max(self.ice_record_s, 1.0)))

    def record_valid(self, k: int):
        return self.start + timedelta(seconds=float(k) * self.ice_record_s)

    def record_sst_host(self, k: int) -> np.ndarray:
        cold = np.asarray(self.cold["temperature_k"], dtype=np.float64)
        if self._state is None:
            return cold
        sst = np.asarray(_host(self._state.physics_state.arrays[PREFIX + "sst_atm"]), dtype=np.float64)
        return np.where(self.owned, sst, cold)

    def sst_at(self, t: float, xp, dtype):
        if self._state is None:
            return None, None
        sst = xp.asarray(_resident(xp, self._state.physics_state.arrays[PREFIX + "sst_atm"]), dtype=dtype)
        return sst, self._on(xp, "owned", self.owned)

    def ice_record(self, k: int, xp, surface, get):
        """The coupled ice for record ``k``; ``(None, None, None)`` for a record this run already
        wrote before the checkpoint it restarted from (the surface carries it). Without this a
        restart off a record boundary applied the coupled ice of the restart's own time, which
        the straight run never did."""
        if self._state is None:
            return None, None, None
        meta = self._state.physics_state.metadata.get(METADATA_KEY, {})
        if meta.get("ice_record") is not None and int(meta["ice_record"]) == int(k):
            self.stats["ice_records_already_written"] = int(self.stats.get("ice_records_already_written", 0)) + 1
            return None, None, None
        self._state.physics_state.metadata[METADATA_KEY] = {**meta, "ice_record": int(k)}
        arrays = self._state.physics_state.arrays
        frac = xp.clip(xp.asarray(_resident(xp, arrays[PREFIX + "ice_frac_atm"]), dtype=xp.float32), 0.0, 1.0)
        thick = xp.maximum(xp.asarray(_resident(xp, arrays[PREFIX + "ice_thick_atm"]), dtype=xp.float32), 0.0)
        return frac, thick, self._on(xp, "owned", self.owned)

    def last_info(self, t: float) -> dict:
        return {"mode": "coupled_ocean", "time_s": float(t), "couplings": int(self.stats["couplings"])}

    # -- the atmosphere's fields, every step -----------------------------------------------
    #: without these the ocean's surface heat budget would be made of zeros: refused by name
    REQUIRED_PLANES = ("swdown", "glw", "hfx", "qfx")
    #: without these the air state handed over is a constant; said once and kept in the receipt
    AIR_PLANES = (("t2", "t2m"), ("q2", "q2m"), ("u10",), ("v10",), ("rainnc", "rainc"))

    def _check_planes(self, arrays) -> None:
        missing = [n for n in self.REQUIRED_PLANES if n not in arrays]
        if missing:
            raise ValueError(
                f'[ocean] mode = "coupled_ocean": this run\'s physics writes no {", ".join(missing)}, '
                "the surface fluxes the ocean is driven by (run it with the arwen-native physics)")
        absent = ["/".join(alts) for alts in self.AIR_PLANES if not any(a in arrays for a in alts)]
        self.stats["planes_missing"] = absent
        if absent:
            raise ValueError(
                f'[ocean] mode = "coupled_ocean": this run\'s physics writes no {", ".join(absent)}, '
                "the air state the ocean's sea ice is driven by (run it with the arwen-native physics)")

    def advance(self, state, *, model=None) -> None:
        """Accumulate the atmosphere's surface fields every step; couple when a window ends."""
        from ..physics.frozen_surface import (
            LATENT_HEAT_SUBLIMATION_J_KG,
            SEA_ICE_ALBEDO,
            SEA_ICE_BOTTOM_K,
            SEA_ICE_EMISSIVITY,
            STEFAN_BOLTZMANN_W_M2_K4,
        )
        from ..statics import SEA_ICE_THRESHOLD

        self._state = state
        physics = state.physics_state
        meta = dict(physics.metadata[METADATA_KEY])
        t = float(state.time_s)
        dt = t - float(meta["last_update_s"])
        if dt <= 0.0:
            return
        xp = _module_of(state.surface.temperature_k)
        arrays = physics.arrays
        surface = state.surface
        owned = self._on(xp, "owned", self.owned)
        if "planes_missing" not in self.stats:
            self._check_planes(arrays)

        def plane(name: str, default: float = 0.0):
            if name in arrays:
                return xp.asarray(_resident(xp, arrays[name]), dtype=xp.float64)
            return xp.full(self.shape, default, dtype=xp.float64)

        def sfc(name: str):
            return xp.asarray(_resident(xp, getattr(surface, name)), dtype=xp.float64)

        cover = xp.clip(sfc("sea_ice_fraction"), 0.0, 1.0)
        frozen = cover >= float(SEA_ICE_THRESHOLD)
        open_w = xp.where(owned, 1.0 - cover, 0.0)
        swdown, glw = plane("swdown"), plane("glw")
        albedo, emiss, skin = sfc("albedo"), sfc("emissivity"), sfc("temperature_k")
        hfx, qfx = plane("hfx"), plane("qfx")
        f_water = open_water_flux(swdown=swdown, albedo=albedo, glw=glw, emissivity=emiss,
                                  skin_k=skin, hfx=hfx, qfx=qfx, xp=xp)
        sw_water = swdown * (1.0 - albedo)
        if "lead_hfx" in arrays and "lead_qfx" in arrays:
            lead_hfx, lead_qfx = plane("lead_hfx"), plane("lead_qfx")
            f_lead = open_water_flux(
                swdown=swdown, albedo=xp.full_like(swdown, LEAD_ALBEDO), glw=glw,
                emissivity=xp.full_like(swdown, LEAD_EMISSIVITY),
                skin_k=xp.full_like(swdown, SEA_ICE_BOTTOM_K), hfx=lead_hfx, qfx=lead_qfx, xp=xp)
            f_open = xp.where(frozen, f_lead, f_water)
            sw_open = xp.where(frozen, swdown * (1.0 - LEAD_ALBEDO), sw_water)
            sh_open = xp.where(frozen, lead_hfx, hfx)
            evap_open = xp.where(frozen, lead_qfx, qfx)
        else:
            f_open, sw_open, sh_open, evap_open = f_water, sw_water, hfx, qfx
        ns_open = f_open - sw_open
        lh_open = LATENT_HEAT_VAPORIZATION_J_KG * evap_open

        u10, v10 = plane("u10"), plane("v10")
        speed = xp.maximum(xp.sqrt(u10 * u10 + v10 * v10), 1.0e-3)
        if PBL_STRESS in arrays:
            stress = plane(PBL_STRESS)
        else:
            ust = plane("ust")
            stress = AIR_DENSITY * ust * ust
        seeded = set(meta.get("seeded", (OUTFLOW, "rainnc", "rainc")))
        precip_now = self._precip_total(state, xp)
        late = [n for n in ("rainnc", "rainc", OUTFLOW) if n in arrays and n not in seeded]
        if late:
            # first sight of a running total after the start: this step adds nothing from it
            if any(n in ("rainnc", "rainc") for n in late):
                _put_array(physics, PREFIX + "prev_precip", precip_now)
            if OUTFLOW in late:
                _put_array(physics, PREFIX + "prev_outflow", plane(OUTFLOW))
            meta["seeded"] = sorted(seeded | set(late))
        precip_inc = xp.maximum(precip_now - plane(PREFIX + "prev_precip"), 0.0)
        fw_open = precip_inc / dt - evap_open
        runoff_inc = xp.zeros(self.shape, dtype=xp.float64)
        if OUTFLOW in arrays:
            runoff_inc = self._land_outflow(physics, plane, xp)
        t_air = plane("t2", 273.15) if "t2" in arrays else plane("t2m", 273.15)
        q_air = xp.maximum(plane("q2", 1.0e-3) if "q2" in arrays else plane("q2m", 1.0e-3), 1.0e-6)
        p_air = self._surface_pressure_pa(state, xp, model=model)

        # Atmosphere's own ice-tile surface energy & water balance (interface revision 2):
        # On frozen columns (cover >= SEA_ICE_THRESHOLD), take the ice tile's own radiation,
        # sensible heat, sublimation and skin sensitivity dq/dT (> 0 = d(loss)/dT_s); on
        # marginal ice (0 < cover < threshold) where the atmosphere runs a single water tile,
        # pass that column's own water flux so open + ice fluxes equal the column's flux.
        ice_w = xp.where(owned, cover, 0.0)
        if hasattr(surface, "soil_temperature_k"):
            # the top layer of the staged column: a parked soil column (the host tier's
            # surface slice) is staged whole and cut on the card, never subscripted
            tsfc_frz = xp.clip(xp.asarray(_resident(xp, surface.soil_temperature_k)[0], dtype=xp.float64), 180.0, 273.15)
        else:
            tsfc_frz = xp.clip(skin, 180.0, 273.15)
        sh_frz = plane("ice_hfx") if "ice_hfx" in arrays else hfx
        sub_frz = plane("ice_qfx") if "ice_qfx" in arrays else qfx
        lh_frz = LATENT_HEAT_SUBLIMATION_J_KG * sub_frz
        q_sfc_frz = (swdown * (1.0 - SEA_ICE_ALBEDO)
                     + SEA_ICE_EMISSIVITY * (glw - STEFAN_BOLTZMANN_W_M2_K4 * (tsfc_frz ** 4))
                     - sh_frz - lh_frz)
        dq_rad_frz = 4.0 * SEA_ICE_EMISSIVITY * STEFAN_BOLTZMANN_W_M2_K4 * (tsfc_frz ** 3)
        if "chs" in arrays:
            chs = xp.maximum(plane("chs"), 0.0)
            rho_i = p_air / (287.05 * tsfc_frz)
            exner_i = xp.power(100000.0 / xp.maximum(p_air, 1000.0), 287.05 / 1004.5)
            dsh_dt = rho_i * 1004.5 * chs * exner_i
            tc_i = tsfc_frz - 273.15
            es_i = 611.15 * xp.exp(22.452 * tc_i / (tc_i + 272.55))
            des_dt = es_i * (22.452 * 272.55) / ((tc_i + 272.55) ** 2)
            denom_q = xp.maximum(p_air - 0.378 * es_i, 100.0)
            dqsat_dt = 0.622 * p_air * des_dt / (denom_q * denom_q)
            dlh_dt = LATENT_HEAT_SUBLIMATION_J_KG * rho_i * chs * dqsat_dt
            dq_dt_frz = dq_rad_frz + dsh_dt + dlh_dt
        else:
            dq_dt_frz = dq_rad_frz
        q_sfc_ice = xp.where(frozen, q_sfc_frz, f_water)
        dq_dt_ice = xp.where(frozen, dq_dt_frz, 0.0)
        tsfc_ref_ice = xp.where(frozen, tsfc_frz, xp.minimum(skin, 273.15))
        sh_ice = xp.where(frozen, sh_frz, hfx)
        sublim_ice = xp.where(frozen, sub_frz, qfx)
        lh_ice = xp.where(frozen, lh_frz, LATENT_HEAT_VAPORIZATION_J_KG * qfx)
        alb_ice = xp.where(frozen, xp.full_like(swdown, SEA_ICE_ALBEDO), albedo)
        precip_rate = precip_inc / dt
        is_snow = t_air < 273.15
        snow_ice = xp.where(is_snow, precip_rate, 0.0)
        rain_ice = xp.where(is_snow, 0.0, precip_rate)
        taux_sfc = stress * u10 / speed
        tauy_sfc = stress * v10 / speed

        w_dt = open_w * dt
        wi_dt = ice_w * dt
        updates = {
            "acc_q_sw_open": w_dt * sw_open, "acc_q_ns_open": w_dt * ns_open,
            "acc_sh_open": w_dt * sh_open, "acc_lh_open": w_dt * lh_open,
            "acc_taux_open": w_dt * taux_sfc, "acc_tauy_open": w_dt * tauy_sfc,
            "acc_fw_open": w_dt * fw_open, "acc_runoff_kg_m2": xp.where(owned, runoff_inc, 0.0),
            "acc_open_weight": w_dt,
            "acc_q_sfc_ice": wi_dt * q_sfc_ice, "acc_dq_dt_ice": wi_dt * dq_dt_ice,
            "acc_tsfc_ref_ice": wi_dt * tsfc_ref_ice, "acc_sublim_ice": wi_dt * sublim_ice,
            "acc_rain_ice": wi_dt * rain_ice, "acc_snow_ice": wi_dt * snow_ice,
            "acc_sh_ice": wi_dt * sh_ice, "acc_lh_ice": wi_dt * lh_ice,
            "acc_alb_ice": wi_dt * alb_ice, "acc_taux_ice": wi_dt * taux_sfc,
            "acc_tauy_ice": wi_dt * tauy_sfc, "acc_ice_weight": wi_dt,
            "acc_T_atm": dt * t_air, "acc_q_atm": dt * q_air, "acc_u_atm": dt * u10,
            "acc_v_atm": dt * v10, "acc_p_atm": dt * p_air, "acc_swdn": dt * swdown,
            "acc_lwdn": dt * glw, "acc_precip": precip_inc,
        }
        for name, inc in updates.items():
            _put_array(physics, PREFIX + name, plane(PREFIX + name) + inc)
        _put_array(physics, PREFIX + "prev_precip", precip_now)
        meta["last_update_s"] = t
        meta["acc_s"] = float(meta["acc_s"]) + dt
        physics.metadata[METADATA_KEY] = meta
        last_c = float(meta["last_couple_s"])
        if math.floor((t + 1.0e-6) / self.coupling_s) > math.floor((last_c + 1.0e-6) / self.coupling_s):
            self._couple(state, xp, t)

    # -- one coupling window -------------------------------------------------------------
    def _couple(self, state, xp, t: float) -> None:
        t0 = _time.perf_counter()
        physics = state.physics_state
        arrays = physics.arrays
        meta = dict(physics.metadata[METADATA_KEY])
        acc_s = float(meta["acc_s"])
        cpl, model = self.cpl, self.model

        def acc(name: str):
            return xp.asarray(_resident(xp, arrays[PREFIX + name]), dtype=xp.float64)

        weight = acc("acc_open_weight")
        has = weight > 0.0
        safe = xp.where(has, weight, 1.0)

        def per_open(name: str):
            return xp.where(has, acc(name) / safe, 0.0).reshape(-1)

        open_water = {
            "q_sw_net": per_open("acc_q_sw_open"), "q_ns_net": per_open("acc_q_ns_open"),
            "sh_up": per_open("acc_sh_open"), "lh_up": per_open("acc_lh_open"),
            "tau_x": per_open("acc_taux_open"), "tau_y": per_open("acc_tauy_open"),
            "fw_net": per_open("acc_fw_open") + xp.where(has, acc("acc_runoff_kg_m2") / safe, 0.0).reshape(-1),
        }
        runoff_kept = float(xp.sum(xp.where(has, acc("acc_runoff_kg_m2"), 0.0) * self._on(xp, "area_a", self.area_a)))
        runoff_all = float(xp.sum(acc("acc_runoff_kg_m2") * self._on(xp, "area_a", self.area_a)))
        if self.fill_dst.size:
            dst = self._on(xp, "fill_dst", self.fill_dst)
            src = self._on(xp, "fill_src", self.fill_src)
            for k, v in open_water.items():
                v[dst] = v[src]
        imports = {
            "T_atm": acc("acc_T_atm") / acc_s, "q_atm": acc("acc_q_atm") / acc_s,
            "u_atm": acc("acc_u_atm") / acc_s, "v_atm": acc("acc_v_atm") / acc_s,
            "p_atm": acc("acc_p_atm") / acc_s, "swdn_atm": acc("acc_swdn") / acc_s,
            "lwdn_atm": acc("acc_lwdn") / acc_s, "precip_atm": acc("acc_precip") / acc_s,
        }
        imports = {k: v.reshape(-1) for k, v in imports.items()}

        ice_weight = acc("acc_ice_weight")
        has_ice = ice_weight > 0.0
        safe_ice = xp.where(has_ice, ice_weight, 1.0)
        has_ice_1d = has_ice.reshape(-1)

        def per_ice(name: str, fallback):
            v = xp.where(has_ice, acc(name) / safe_ice, 0.0).reshape(-1)
            return xp.where(has_ice_1d, v, fallback)

        heat_ow = open_water["q_sw_net"] + open_water["q_ns_net"]
        is_snow_imp = imports["T_atm"] < 273.15
        over_ice = {
            "q_sfc_net": per_ice("acc_q_sfc_ice", heat_ow),
            "dq_dt": per_ice("acc_dq_dt_ice", 0.0),
            "tsfc_ref": per_ice("acc_tsfc_ref_ice", 271.35),
            "sublim": per_ice("acc_sublim_ice", open_water["lh_up"] / LATENT_HEAT_VAPORIZATION_J_KG),
            "rain": per_ice("acc_rain_ice", xp.where(is_snow_imp, 0.0, imports["precip_atm"])),
            "snow": per_ice("acc_snow_ice", xp.where(is_snow_imp, imports["precip_atm"], 0.0)),
            "sh_up": per_ice("acc_sh_ice", open_water["sh_up"]),
            "lh_up": per_ice("acc_lh_ice", open_water["lh_up"]),
            "albedo": per_ice("acc_alb_ice", 0.65),
            "tau_x": per_ice("acc_taux_ice", open_water["tau_x"]),
            "tau_y": per_ice("acc_tauy_ice", open_water["tau_y"]),
        }
        if self.fill_dst.size:
            dst = self._on(xp, "fill_dst", self.fill_dst)
            src = self._on(xp, "fill_src", self.fill_src)
            for k, v in over_ice.items():
                v[dst] = v[src]

        ostate = self._ocean_state(physics, xp)
        before = _zstar_contents(model, ostate)
        m_ice_0 = cpl.integral_ocean(RHO_ICE * ostate["ice"]["ice_vol"] + RHO_SNOW * ostate["ice"]["snow_vol"])
        ice0 = xp.clip(ostate["ice"]["ice_conc"], 0.0, 1.0)
        area_a = self._on(xp, "area_a", self.area_a)
        owned = self._on(xp, "owned", self.owned)
        ocn_wet_area = float(self.stats["ocean_wet_area_m2"])
        # what the atmosphere computed over its own ocean columns (per cell area), and what the
        # ocean applies over its own open water and sea ice, for the window
        wet_a = self._on(xp, "wet_a", self.coverage * self.area_a)
        h_atm = float(xp.sum(xp.where(owned, (acc("acc_q_sw_open") + acc("acc_q_ns_open")) / acc_s, 0.0) * area_a))
        h_atm_wet = float(xp.sum(xp.where(owned, (acc("acc_q_sw_open") + acc("acc_q_ns_open")) / acc_s, 0.0) * wet_a))
        w_atm = float(xp.sum(xp.where(owned, (acc("acc_fw_open") + acc("acc_runoff_kg_m2")) / acc_s, 0.0) * area_a))
        h_ice_atm = float(xp.sum(xp.where(owned, acc("acc_q_sfc_ice") / acc_s, 0.0) * area_a))
        h_ice_atm_wet = float(xp.sum(xp.where(owned, acc("acc_q_sfc_ice") / acc_s, 0.0) * wet_a))
        h_ocn = cpl.integral_ocean((1.0 - ice0) * cpl.to_ocean(heat_ow))
        w_ocn = cpl.integral_ocean((1.0 - ice0) * cpl.to_ocean(open_water["fw_net"]))
        # the interface's remap, air to ocean, on what was handed over
        a2o = {}
        for name, fld in (("heat", heat_ow), ("freshwater", open_water["fw_net"]),
                          ("over_ice_heat", over_ice["q_sfc_net"])):
            a = cpl.integral_air(fld)
            b = cpl.integral_ocean(cpl.to_ocean(fld))
            a2o[name] = abs(a - b) / max(cpl.integral_air(xp.abs(fld)), 1.0e-300)

        snow_o = cpl.to_ocean(over_ice["snow"])
        rain_o = cpl.to_ocean(over_ice["rain"])
        sublim_o = cpl.to_ocean(over_ice["sublim"])
        net_ice_water_rate_o = snow_o + rain_o - sublim_o

        q_sfc_ice_o = cpl.to_ocean(over_ice["q_sfc_net"])
        heat_in = salt_in = fw_in = 0.0
        h_ice_ocn_j = 0.0
        h_ice_prescribed_j = 0.0
        ice_fw_to_ocn_kg = 0.0
        ice_atm_net_kg = 0.0
        o2a = {"heat": 0.0, "freshwater": 0.0, "salt": 0.0}
        rivers = None
        if self.rivers_table:
            from gpuwm_ocean import grid as OG

            when = self._set_river_date(t, acc_s)
            river_area = model.runoff_field * model.geo["area_t"]
            rivers = {"date": when.isoformat(), "m3_s": float(xp.sum(river_area)), "heat_j": 0.0,
                      "volume_0": _ocean_volume(model, ostate)}
        for _ in range(self.ocean_steps):
            if rivers is not None:
                # the river water enters at the top level's temperature (gpuwm-ocean: no salt, at
                # the step's SST); booked at the top temperature the step starts from
                rivers["heat_j"] += (OG.RHO0 * OG.CP0 * float(xp.sum(river_area * ostate["ocean"]["T"][0]))
                                     * self.dt_ocn_s)
            ostate, ex = cpl.step(ostate, imports, open_water, over_ice)
            heat_in += cpl.integral_air(ex["q_heat_ocean"]) * self.dt_ocn_s
            fw_in += cpl.integral_air(ex["fw_ocean"]) * self.dt_ocn_s
            salt_in += cpl.integral_air(ex["salt_ocean"]) * self.dt_ocn_s
            oc = cpl.last_ocean_fields
            a_th = oc.get("ice_conc_thermo", xp.clip(ostate["ice"]["ice_conc"], 0.0, 1.0))
            h_ice_ocn_j += cpl.integral_ocean(a_th * oc["q_sfc_ice"]) * self.dt_ocn_s
            h_ice_prescribed_j += cpl.integral_ocean(a_th * q_sfc_ice_o) * self.dt_ocn_s
            if "fw_io" in oc:
                ice_fw_to_ocn_kg += cpl.integral_ocean(oc["fw_io"]) * self.dt_ocn_s
            ice_atm_net_kg += cpl.integral_ocean(a_th * net_ice_water_rate_o) * self.dt_ocn_s
            for name, key in (("heat", "q_heat_ocean"), ("freshwater", "fw_ocean"), ("salt", "salt_ocean")):
                a = cpl.integral_ocean(oc[key])
                b = cpl.integral_air(ex[key])
                scale = max(cpl.integral_ocean(xp.abs(oc[key])), 1.0e-300)
                o2a[name] = max(o2a[name], abs(a - b) / scale)
        after = _zstar_contents(model, ostate)
        m_ice_1 = cpl.integral_ocean(RHO_ICE * ostate["ice"]["ice_vol"] + RHO_SNOW * ostate["ice"]["snow_vol"])
        h_ice_ocn = h_ice_ocn_j / acc_s
        h_ice_prescribed = h_ice_prescribed_j / acc_s
        dm_ice = m_ice_1 - m_ice_0
        if not after["finite"]:
            raise FloatingPointError(
                f'[ocean] mode = "coupled_ocean": the ocean went non-finite in the window ending at '
                f"{t:.0f} s ({_first_bad(model, ostate)}); nothing was handed to the atmosphere")
        top = ostate["ocean"]["T"][0]
        wet = model.geo["mask_t"] > 0.0
        hot = float(xp.max(xp.where(wet, top, -100.0)))
        cold = float(xp.min(xp.where(wet, top, 100.0)))
        if hot > SST_MAX_C or cold < SST_MIN_C:
            raise FloatingPointError(
                f'[ocean] mode = "coupled_ocean": the ocean\'s top-level temperature reached '
                f"{hot if hot > SST_MAX_C else cold:.1f} C in the window ending at {t:.0f} s "
                f"({_first_bad(model, ostate, top=top)}; allowed {SST_MIN_C:g} to {SST_MAX_C:g} C); "
                "nothing was handed to the atmosphere")
        self._write_state(physics, ostate)
        fields_out = cpl.fields(ostate)
        for name, val in self._surface_planes(fields_out, xp).items():
            _put_array(physics, name, val)
        self._sync_ice_surface(state, ostate, fields_out, xp)
        not_routed_kg = None
        if rivers is not None:
            not_routed_kg = float(xp.sum(acc(NOT_ROUTED) * area_a))
        zero = xp.zeros(self.shape, dtype=xp.float64)
        for name in self._accumulators():
            _put_array(physics, PREFIX + name, zero)

        d_heat = after["heat_J"] - before["heat_J"]
        d_salt = after["salt_psu_m3"] - before["salt_psu_m3"]
        book = {
            "time_s": float(t), "window_s": acc_s, "ocean_steps": self.ocean_steps,
            "interface_air_to_ocean_rel": a2o, "interface_ocean_to_air_rel": o2a,
            "open_water_heat_atm_w": h_atm, "open_water_heat_ocean_w": h_ocn,
            "open_water_heat_atm_wet_w": h_atm_wet,
            "open_water_heat_mismatch_w_m2": (h_atm - h_ocn) / max(ocn_wet_area, 1.0),
            "open_water_heat_mismatch_wet_w_m2": (h_atm_wet - h_ocn) / max(ocn_wet_area, 1.0),
            "open_water_heat_mismatch_rel": abs(h_atm - h_ocn) / max(abs(h_atm), abs(h_ocn), 1.0e-300),
            "open_water_fw_atm_kg_s": w_atm, "open_water_fw_ocean_kg_s": w_ocn,
            "open_water_fw_mismatch_rel": abs(w_atm - w_ocn) / max(abs(w_atm), abs(w_ocn), 1.0e-300),
            "over_ice_heat_atm_w": h_ice_atm, "over_ice_heat_prescribed_ocean_w": h_ice_prescribed,
            "over_ice_heat_ocean_w": h_ice_ocn,
            "over_ice_heat_skin_shift_w_m2": (h_ice_prescribed - h_ice_ocn) / max(ocn_wet_area, 1.0),
            "over_ice_heat_atm_wet_w": h_ice_atm_wet,
            "over_ice_heat_mismatch_w_m2": (h_ice_atm - h_ice_ocn) / max(ocn_wet_area, 1.0),
            "over_ice_heat_mismatch_wet_w_m2": (h_ice_atm_wet - h_ice_ocn) / max(ocn_wet_area, 1.0),
            "ice_water_change_kg": dm_ice,
            "ice_water_ocean_exchange_kg": ice_fw_to_ocn_kg,
            "ice_water_atm_net_kg": ice_atm_net_kg,
            "ice_water_closure_rel": abs((dm_ice + ice_fw_to_ocn_kg) - ice_atm_net_kg) / max(abs(ice_atm_net_kg), abs(dm_ice), 1.0),
            "runoff_kg": runoff_all, "runoff_on_ice_covered_columns_kg": runoff_all - runoff_kept,
            "ocean_heat_change_j": d_heat, "ocean_heat_in_j": heat_in,
            "ocean_heat_closure_rel": abs(d_heat - heat_in) / max(abs(heat_in), abs(d_heat), 1.0e-300),
            "ocean_salt_change_psu_m3": d_salt, "ocean_salt_in_psu_m3": salt_in,
            "ocean_freshwater_in_kg": fw_in,
            "finite": bool(after["finite"]),
        }
        if rivers is not None:
            book.update(self._river_book(rivers, model, ostate, not_routed_kg, fw_in, d_heat, heat_in))
        self.books.append(book)
        self.stats["couplings"] = int(self.stats["couplings"]) + 1
        self.stats["ocean_steps"] = int(self.stats["ocean_steps"]) + self.ocean_steps
        self.stats["ocean_seconds"] = float(self.stats["ocean_seconds"]) + (_time.perf_counter() - t0)
        for key, val in (("max_interface_air_to_ocean_rel", max(a2o.values())),
                         ("max_interface_ocean_to_air_rel", max(o2a.values())),
                         ("max_open_water_heat_mismatch_rel", book["open_water_heat_mismatch_rel"]),
                         ("max_open_water_fw_mismatch_rel", book["open_water_fw_mismatch_rel"])):
            self.stats[key] = max(float(self.stats.get(key, 0.0)), float(val))
        meta.update(last_couple_s=float(t), acc_s=0.0, couplings=int(meta["couplings"]) + 1)
        physics.metadata[METADATA_KEY] = meta

    def _river_book(self, rivers: dict, model, ostate, not_routed_kg: float, fw_in: float,
                    d_heat: float, heat_in: float) -> dict:
        """The window's river lines (``coupled_ocean_rivers = "table"`` only): the ocean's
        rivers (volume, mass, heat), the routed land outflow left out, and the ocean's volume
        change against the surface fresh water plus the rivers."""
        from gpuwm_ocean import grid as OG

        window_s = self.ocean_steps * self.dt_ocn_s
        rivers_m3 = rivers["m3_s"] * window_s
        d_vol = _ocean_volume(model, ostate) - rivers["volume_0"]
        vol_in = fw_in / OG.RHO0 + rivers_m3
        heat_in_all = heat_in + rivers["heat_j"]
        for key, val in (("rivers_kg", OG.RHO0 * rivers_m3), ("land_outflow_not_routed_kg", not_routed_kg)):
            self.stats[key] = float(self.stats.get(key, 0.0)) + float(val)
        return {
            "rivers": "table", "rivers_date": rivers["date"], "rivers_m3_s": rivers["m3_s"],
            "rivers_m3": rivers_m3, "rivers_kg": OG.RHO0 * rivers_m3, "rivers_heat_j": rivers["heat_j"],
            "land_outflow_not_routed_kg": not_routed_kg,
            "ocean_volume_change_m3": d_vol, "ocean_volume_in_m3": vol_in,
            "ocean_volume_residual_m3": d_vol - vol_in,
            "ocean_heat_in_with_rivers_j": heat_in_all,
            "ocean_heat_closure_with_rivers_rel": abs(d_heat - heat_in_all) / max(abs(heat_in_all), abs(d_heat), 1.0e-300),
        }

    # -- identity and receipts ---------------------------------------------------------------
    def identity_block(self) -> dict:
        block = {
            "ocean_mode": "coupled_ocean",
            "ocean_package": f"gpuwm-ocean {self.ocean_version}",
            "ocean_interface": [int(self.C.INTERFACE_VERSION), int(self.C.INTERFACE_REVISION)],
            "ocean_grid_sha256": self.grid_sha256,
            "ocean_start_sha256": self.start_sha256,
            "coupling_interval_s": self.coupling_s,
            "dt_ocn_s": self.dt_ocn_s,
            "ocean_case_date": self.case_date,
        }
        # the default ("routed") joins nothing, so every coupled identity written before the key
        # (and every checkpoint it restarts) stays as it was
        if self.rivers != "routed":
            block["rivers"] = self.rivers
            block["river_table_sha256"] = self.river_table_sha256
        return block

    def receipt(self) -> dict:
        return {
            "provider": "coupled_ocean",
            **self.identity_block(),
            "rivers": self.rivers,
            "rivers_from": ("the case's river table (gpuwm-ocean runoff); the atmosphere's routed land "
                            "outflow is not handed over" if self.rivers_table else
                            "the atmosphere's land outflow routed to the 64 nearest ocean columns; the "
                            "ocean's own river table is off"),
            "ocean_case": str(self.case_dir),
            "ocean_config": self.model.config(),
            "dt_ocn_limit_s": self.dt_ocn_max_s,
            "narrowest_wet_cell_m": self.dx_min_m,
            "effective_dx_min_m": self.dx_eff_min_m,
            "polar_filter_passes": int(getattr(self.model, "polar_filter_passes", 0)),
            "stats": dict(self.stats),
            "books": list(self.books),
        }

    def diagnostics(self, state) -> dict:
        from gpuwm_ocean.model import budgets

        ostate = self._ocean_state(state.physics_state, self.model.cp)
        b = budgets(self.model, ostate)
        cp = self.model.cp
        f = self.cpl.fields(ostate)
        wet = self.cpl.wet_area_m2
        lat = cp.asarray(np.repeat(self.latitude_deg, self.shape[1]))
        ext = f["ice_frac"] >= 0.15
        return {
            "sst_mean_c": float(b["sst_mean_C"]),
            "max_speed_m_s": float(b["max_speed_m_s"]),
            "nh_ice_extent_mkm2": float(cp.sum(wet * (ext & (lat > 0.0))) / 1.0e12),
            "sh_ice_extent_mkm2": float(cp.sum(wet * (ext & (lat < 0.0))) / 1.0e12),
            "ice_volume_km3": float(b["ice_volume_m3"]) / 1.0e9,
            "finite": bool(b["finite"]),
            "couplings": int(self.stats["couplings"]),
        }


def _ocean_volume(model, state) -> float:
    """The ocean's volume above its rest depth, sum of eta x cell area over wet cells (m3)."""
    cp, g = model.cp, model.geo
    return float(cp.sum(state["ocean"]["eta"] * g["area_t"] * g["mask_t"]))


def _zstar_contents(model, state) -> dict:
    """The ocean's heat (J, from 0 C) and salt (psu m3) on its own z* levels, layer thickness
    (H + eta) dz_frac, and whether every state array is finite. (gpuwm-ocean's ``budgets``
    holds the thickness at H, which leaves out the free surface's volume; its tracer step
    carries that divergence, so only the z* contents can close against the surface fluxes.)"""
    from gpuwm_ocean import grid as OG
    from gpuwm_ocean.model import state_arrays

    cp, g = model.cp, model.geo
    oc = state["ocean"]
    col = (g["H"] + oc["eta"]) * g["area_t"] * g["mask_t"]
    vol = col[None] * g["dz_frac"][:, None, None]
    return {"heat_J": float(cp.sum(vol * oc["T"]) * OG.RHO0 * OG.CP0),
            "salt_psu_m3": float(cp.sum(vol * oc["S"])),
            "finite": bool(all(bool(cp.isfinite(a).all()) for _g, _k, a in state_arrays(state)))}


_ROUTE_SRC = r"""
extern "C" __global__ void ocean_coupled_route_rows(
    const long long* __restrict__ indptr, const long long* __restrict__ indices,
    const double* __restrict__ data, const double* __restrict__ x, double* __restrict__ y,
    const long long n)
{
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    double s = 0.0;
    for (long long p = indptr[r]; p < indptr[r + 1]; ++p) {
        s = __fma_rn(data[p], x[indices[p]], s);
    }
    y[r] = s;
}
"""
_ROUTE_KERNEL = None


def _route_kernel(cp):
    global _ROUTE_KERNEL
    if _ROUTE_KERNEL is None:
        _ROUTE_KERNEL = cp.RawKernel(_ROUTE_SRC, "ocean_coupled_route_rows")
    return _ROUTE_KERNEL


def _case_date(cdir: Path) -> str:
    import json

    path = cdir / "case.json"
    if not path.is_file():
        raise FileNotFoundError(f"the coupled ocean case {cdir} has no case.json (its start date); "
                                "build one with `gpuwm-ocean init --date YYYY-MM-DD`")
    date = json.loads(path.read_text(encoding="utf-8")).get("date")
    if not date:
        raise ValueError(f"the coupled ocean case {cdir} records no start date in case.json")
    return str(date)[:10]


def _wet_dx_min(model) -> float:
    cp, g = model.cp, model.geo
    wet = cp.asarray(g["mask_t"]) > 0.0

    def on_t(v):
        v = cp.asarray(v, dtype=cp.float64)
        if v.ndim == 1 and v.size == wet.shape[0]:
            v = v[:, None]  # per row
        return cp.broadcast_to(v, wet.shape)

    return float(cp.min(cp.where(wet, cp.minimum(on_t(g["dx_t"]), on_t(g["dy_t"])), cp.inf)))


def _first_bad(model, state, top=None) -> str:
    """Where the ocean first went wrong: the array and its grid place."""
    cp, g = model.cp, model.geo
    from gpuwm_ocean.model import state_arrays

    def place(j, i):
        try:  # the row's latitude from its Coriolis parameter (the ocean's geometry has no lat)
            f = np.asarray(_host(g["f_cor"]), dtype=np.float64)
            f = f.ravel()[j] if f.ndim == 1 else f[j, i]
            la = math.degrees(math.asin(max(-1.0, min(1.0, f / (2.0 * 7.2921e-5)))))
            return f"row {j}, column {i} (latitude {la:.2f})"
        except Exception:  # noqa: BLE001
            return f"row {j}, column {i}"

    if top is not None:
        bad = cp.where(cp.asarray(g["mask_t"]) > 0.0, cp.abs(top - 15.0), 0.0)
        j, i = (int(v) for v in np.unravel_index(int(cp.argmax(bad)), bad.shape))
        return f"top-level temperature at {place(j, i)}"
    for grp, key, arr in state_arrays(state):
        ok = cp.isfinite(arr)
        if not bool(ok.all()):
            idx = [int(v) for v in np.unravel_index(int(cp.argmin(ok.ravel())), arr.shape)]
            where = place(idx[-2], idx[-1]) if arr.ndim >= 2 else f"index {idx}"
            return f"{grp}/{key} first non-finite at {where}"
    return "no array named"


def _unit_vectors(lat_deg, lon_deg) -> np.ndarray:
    la, lo = np.deg2rad(np.asarray(lat_deg, dtype=np.float64)), np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)
