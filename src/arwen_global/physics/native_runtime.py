"""Existing-Arwen CUDA scheme calls for the Level-5 native global adapter."""
from __future__ import annotations

from datetime import timedelta
import importlib
import math
from types import SimpleNamespace

import numpy as np

from .. import corrections
from ..profile import profiler_of
from ..constants import (
    CONVECTIVE_RAIN_ACCUMULATOR,
    DRY_AIR_CP,
    DRY_AIR_GAS_CONSTANT,
    EARTH_RADIUS_M,
    GRAVITY_M_S2,
    LATENT_HEAT_VAPORIZATION,
    NUMBER_MOMENTS,
    STEFAN_BOLTZMANN,
    WATER_SPECIES,
)
from ..statics import (
    SURFACE_STATICS_METADATA_KEY, CategoryConvention, frozen_water_columns,
    lake_columns, xland_plane,
)
from ..water import SOIL_LAYER_THICKNESS_M
from . import frozen_surface
from . import pbl_budget
from .native_state import (
    CUMULUS_DYNAMICS_QV_LANE, CUMULUS_DYNAMICS_THETA_LANE, CUMULUS_EXIT_QV,
    CUMULUS_EXIT_THETA, CUMULUS_EXIT_TIME_KEY, NOAH_SNOW_AGE,
    PersistentNativeState, RADIATION_ACCUMULATORS, SURFACE_STRESS_PLANE,
)
from . import provenance
from .surface_diagnostics import SOURCE_METADATA_KEY


# The cumulus scheme's per-level rates, in the units arwen_global.core.gf returns
# them (WRF's RTHCUTEN/RQVCUTEN/RQCCUTEN/RQICUTEN: theta K/s and dry mixing
# ratio kg/kg/s) and the batch field each one integrates into.
CUMULUS_RATE_FIELDS = (
    ("rthcuten", "theta"), ("rqvcuten", "qv"),
    ("rqccuten", "qc"), ("rqicuten", "qi"),
)
REQUIRED_CUMULUS_RATES = ("rthcuten", "rqvcuten")
# The cumulus rain guard: the applied rates' rain on the model's mass and
# the measured column loss are the same water, apart from the float32
# rounding of the updated species: at most 2^-24 of each level's new value,
# so 2^-24 of the water of either sign in the column, which is the column's
# net water while no species is below zero.  Refused beyond four times that
# (_apply_cumulus_result).
CUMULUS_RAIN_CLOSURE_RELATIVE = 4.0 * 2.0 ** -24

#: tempo_water_closure = "trim": a TEMPO call's created water (its column
#: water after, plus the precipitation it reports, less its column water
#: before, all in kg/m2) is taken back where it exceeds RELATIVE times the
#: reported precipitation plus ABSOLUTE.  The relative part is the kernel's
#: own pricing gap: TEMPO prices its fallout on its moist density times dz,
#: the model on the layer's dry mass (native_batch docstring), so the two
#: disagree by about q_v of the precipitation (2 to 3 percent in the tropics);
#: a call that creates no water stays untouched byte for byte.  MEASURED 26
#: Nov 2026 on the column that stopped the T127 GDAS 2026-11-20 00Z run: 21,
#: 42 and 101 kg/m2 created in single calls carrying 7.5, 5.1 and 5.5 kg/m2
#: of precipitation.
TEMPO_CREATED_WATER_TOLERANCE_RELATIVE = 0.05
TEMPO_CREATED_WATER_TOLERANCE_ABSOLUTE_KG_M2 = 0.01
# Module and class of each cumulus option's scheme callable; all share the
# GrellFreitas seam's interface (constructor column_chunk=, bind_driver,
# __call__(atmosphere=, fields=, state=, cfg=)).
CUMULUS_SCHEME_MODULES = {
    "gf": ("arwen_global.core.gf", "GrellFreitas"),
    "own": ("arwen_global.physics.arwen_massflux", "ArwenMassFluxV1"),
    "ntiedtke": ("arwen_global.core.ntiedtke", "NewTiedtke"),
    "gfs_sas": ("gpuwm.core.sas", "GfsSas"),
}
# Convective momentum tendencies (WRF's RUCUTEN/RVCUTEN, m/s/s on the
# A-grid wind) and the batch field each integrates into, applied once,
# below the four rates above and with the same integration.  New Tiedtke
# produces the pair (cu_ntiedtke.F90 lmfdudv is a PARAMETER, so its
# momentum update is not optional) and arwen-massflux-v1 transports u
# and v with its plume; Grell-Freitas as adapted produces none (gpuwm.
# core.gf deviation 2: its dudt/dvdt are not coupled).  A result carrying
# one and not the other is refused, never half-applied.
CUMULUS_MOMENTUM_FIELDS = (("rucuten", "u"), ("rvcuten", "v"))
#: Point-levels SA-TKE-EDMF (satmedmf_fp64) packs, launches and unpacks at a
#: time (NativePhysicsRuntime._satmedmf_pbl): 32,768 columns at 40 levels,
#: the column chunk the whole-grid form handed the engine, and the same
#: bytes at any level count.  Speed and memory only: no word depends on it.
SATMEDMF_CHUNK_POINT_LEVELS = 32_768 * 40


# Fields SFClayResult computes that the land surface consumes.  chs/chs2/cqs2
# are the exchange coefficients Noah's surface balance is defined against and
# qgh the ground saturation humidity; substituting them decouples Noah from the
# surface layer that is supposed to drive it.
REQUIRED_SFCLAY_FIELDS = (
    "znt", "ust", "mol", "hfx", "qfx", "qsfc", "zol", "wspd",
    "br", "fm", "fh", "u10", "v10", "chs", "chs2", "cqs2", "qgh",
)
# SFClayResult carries no PBL height; YSU supplies it when it runs.
OPTIONAL_SFCLAY_FIELDS = ("pblh",)
# Screen-level diagnostics sfclay computes (WRF's T2/TH2/Q2): persisted so
# the render tape exports a 2 m value rather than the lowest full level
# (audit 2026-09-01, task 1b).  Kept when present: a surface layer without
# them breaks nothing in the step, and the export then falls back to the
# similarity diagnostic and labels the tape so.
DIAGNOSTIC_SFCLAY_FIELDS = ("t2", "th2", "q2")
# Water columns carry the surface layer's own T2/TH2/Q2; land columns
# carry WRF's SFCDIAGS after Noah (_screen_level_step), so the label the
# export stamps on a tape names both writers.
NATIVE_SURFACE_DIAGNOSTICS_SOURCE = "native-surface-layer-water+sfcdiags-land"
# Surface fluxes the land surface owns on the columns it integrates.  WRF's
# surface_driver runs sfclay then the LSM every step and the LSM overwrites
# HFX/QFX/QSFC before the PBL reads them, so sfclay's bulk land fluxes never
# reach the PBL.  The bridge persists Noah's values (noah_hfx/noah_qfx/
# noah_qsfc) and restores them onto land columns on every call where Noah
# is not due (audit 2026-09-01 NB-2).
NOAH_HELD_FLUX_FIELDS = ("hfx", "qfx", "qsfc")


#: The floor of an inland lake's skin under its energy budget
#: (NativePhysicsRuntime._lake_surface_step): freshwater freezing.
LAKE_FREEZING_K = 273.15


def release_engine_workspace(module) -> int:
    """Give back the launch workspace an engine scheme keeps per card, if it keeps one.

    THE BREAKAGE THIS PREVENTS.  gpuwm 3.0.8's SA-TKE-EDMF and NSCV keep their
    launch workspace on the card between calls (``_get_workspace``; gpuwm
    3.0.7 freed it after each call), the SA-TKE-EDMF one sized at a quarter of
    the memory free at its first call.  Nothing in the forecast's own
    out-of-memory retry can give that block back, so every other allocation
    of the step runs in what is left.  The ``tempo_edmf`` suite's T255 L40
    day on a whole 16 GB card then stopped out of memory after step 0, the
    card refusing 377,487,360 bytes with 64 MiB free while the pool held
    14.96 GiB (14.64 GiB in use; 12.98 GiB measured on the 3.0.7 lifetime),
    MEASURED 28 Nov 2026.  Dropping the reference after the call returns the
    block to the memory pool, where the next launch or any other array reuses
    it; the workspace is scratch the kernel fills and reads within one call,
    so no output word changes.  Returns the bytes given back (0 when the
    engine keeps none).
    """
    release = getattr(module, "release_workspace", None)
    return int(release()) if callable(release) else 0


class _BandCache:
    """What the runtime builds once from the rows it is handed and keeps
    for the run: one of these per band (:attr:`NativePhysicsRuntime._bands`)."""

    __slots__ = ("radiation", "frozen", "frozen_count", "partial",
                 "partial_count", "lake", "lake_count", "dx_column",
                 "statics_checked", "noahmp_geometry")

    def __init__(self) -> None:
        self.radiation = None
        self.frozen = None
        self.frozen_count = None
        self.partial = None
        self.partial_count = None
        self.lake = None
        self.lake_count = None
        self.dx_column = None
        self.statics_checked = False
        # Noah-MP's solar geometry (gpuwm.core.noahmp_runtime.
        # NoahmpSolarGeometry): the latitude and longitude planes of the
        # rows it was built from, which is the rows of ONE band.  Held on
        # the runtime before 0.5.0's band fix, so every band of a banded
        # run read the first band's latitudes and cosine of the zenith.
        self.noahmp_geometry = None


class NativePhysicsRuntime:
    """Runs RRTMGP -> SFCLAY -> Noah -> YSU -> cumulus -> Morrison on a copied batch.

    WRF's order (radiation, surface layer, land surface, PBL, cumulus,
    microphysics); the cumulus slot is Grell-Freitas by default, New
    Tiedtke with ``cumulus="ntiedtke"``, arwen-massflux-v1 with
    ``cumulus="own"`` and empty with ``cumulus="none"``.
    """

    # In-situ component capture slot (arwen_global.insitu.capture):
    # marked after every scheme call in run().  Read-only by contract.
    observer = None
    # Step profiler slot (arwen_global.profile): every scheme call
    # in run() is one named section.  None is the no-op.
    profiler = None
    # The whole grid's sub-grid orography (physics.orographic_drag.
    # OrographicStatistics), forwarded by the suite; read only under
    # orographic_drag = "kim-gwdo", which refuses by name without it.
    orographic_statistics = None
    # A world's sun (arwen_global.world.sun.WorldSun), set by the run door
    # (arwen_global.world.radiation.attach_sun) before the first step.  None
    # is the model's own sun and the radiation it always built.
    world_sun = None

    def __init__(self, options, *, modules: dict[str, object] | None = None):
        self.options = options
        self.modules = dict(modules or {})
        # THE PER-GRID STATE IS PER BAND.  The suite runs a latitude band
        # at a time (dynamics.apply_physics), and everything the runtime
        # builds once from the grid it is handed -- the radiation driver
        # with its solar geometry, the frozen-column and partial-pack
        # masks and their counts, the cumulus grid spacing, the statics
        # check, Noah-MP's solar geometry -- is a function of WHICH rows it
        # was handed.  Keyed on
        # the batch's band (None for a whole-grid batch), so a band reads
        # the state built from its own rows and a whole-grid batch reads
        # what it always read.  The attributes below are properties over
        # the current band's cache, so every scheme step reads them as it
        # always did.
        self._bands: dict[tuple[int, int] | None, _BandCache] = {}
        self._band_key: tuple[int, int] | None = None
        self._noah_params = None
        self._cumulus = None
        self._cumulus_diagnostics = {}
        # tempo_water_closure = "trim": this call's readings (None otherwise).
        self._tempo_trim = None
        # Per-column readings the scheme holds beside its result (the GF
        # seam's deep exit code); read by the storm reader's tendency trace.
        # Of the LAST band run.
        self._cumulus_column_diagnostics = {}
        # The LANDUSE.TBL moisture availability of the ice class, fixed for
        # the run and built on first use (a table value, not a grid one).
        self._ice_mavail = None
        # The radiation's size-bounding path sums per column of the last
        # call, as (ny, nx) planes keyed by rrtmgp.SIZE_BOUNDING_SUM_NAMES,
        # or None when the radiation was not due.  The suite hands them
        # back as result planes so the record is assembled over the globe.
        self.last_radiation_bounding_columns = None
        # Per-call readings shared between the steps of ONE run() (see
        # _dz, _water_before/_water_after): set and cleared by run(), keyed
        # on the batch they were read from, and never held between calls.
        self._in_call = False
        self._call_dz = None
        self._held_water = None
        self._offered_water = None

    @property
    def _band(self) -> "_BandCache":
        cache = self._bands.get(self._band_key)
        if cache is None:
            cache = self._bands[self._band_key] = _BandCache()
        return cache

    @property
    def _radiation(self):
        return self._band.radiation

    @_radiation.setter
    def _radiation(self, value) -> None:
        self._band.radiation = value

    @property
    def _frozen(self):
        return self._band.frozen

    @_frozen.setter
    def _frozen(self, value) -> None:
        self._band.frozen = value

    @property
    def _frozen_count(self):
        return self._band.frozen_count

    @_frozen_count.setter
    def _frozen_count(self, value) -> None:
        self._band.frozen_count = value

    @property
    def _partial(self):
        return self._band.partial

    @_partial.setter
    def _partial(self, value) -> None:
        self._band.partial = value

    @property
    def _partial_count(self):
        return self._band.partial_count

    @_partial_count.setter
    def _partial_count(self, value) -> None:
        self._band.partial_count = value

    @property
    def _lake(self):
        return self._band.lake

    @_lake.setter
    def _lake(self, value) -> None:
        self._band.lake = value

    @property
    def _lake_count(self):
        return self._band.lake_count

    @_lake_count.setter
    def _lake_count(self, value) -> None:
        self._band.lake_count = value

    @property
    def _dx_column(self):
        return self._band.dx_column

    @_dx_column.setter
    def _dx_column(self, value) -> None:
        self._band.dx_column = value

    @property
    def _noahmp_geometry(self):
        return self._band.noahmp_geometry

    @_noahmp_geometry.setter
    def _noahmp_geometry(self, value) -> None:
        self._band.noahmp_geometry = value

    @property
    def _statics_checked(self) -> bool:
        return self._band.statics_checked

    @_statics_checked.setter
    def _statics_checked(self, value: bool) -> None:
        self._band.statics_checked = bool(value)

    def _observe(self, name, batch) -> None:
        if self.observer is not None:
            fields = {key: batch.arrays[key] for key in ("theta", "qv", "u", "v")}
            if batch.band is None:
                self.observer.mark(name, fields, batch.xp)
            else:
                self.observer.mark(name, fields, batch.xp, band=batch.band)

    def _module(self, name: str):
        """The physics module for ``name``, recorded as it is resolved.

        Recorded rather than inferred.  Both copies of several of these
        modules exist in one process -- the carried ones this model calls and
        the engine's, which the engine's own regional drivers import -- so
        which one integrated is a fact about this run, not about a version
        number.  `provenance.note` reads the module that was actually
        returned, including one a caller substituted through ``modules``.
        """

        if name in self.modules:
            return provenance.note(self.modules[name])
        return provenance.note(importlib.import_module(name))

    @staticmethod
    def _bucket(time_s: float, interval_s: float) -> int:
        return int(math.floor((float(time_s) + 1.0e-9) / float(interval_s)))

    def _dz(self, batch):
        """The layer thicknesses of ``batch``, formed once per call.

        They are a function of the batch's virtual temperature and
        half-level pressures, which no step of a call writes (the exchange
        hands both in and every scheme reads them), and every kernel that
        receives them reads them as const (sfclay.cu ``dz8w``, noah,
        ysu.cu ``dz``, gf, morrison.cu ``dz``).  Built five times a call
        before, the same bits each time (a log volume per pass, 0.30 ms
        at T255 on an RTX 5070 Ti, measured 2026-11-12); now held for the
        call by :meth:`run` and released when it returns.
        """
        held = self._call_dz
        if held is not None and held[0] is batch:
            return held[1]
        dz = self._layer_thickness(batch)
        if self._in_call:
            self._call_dz = (batch, dz)
        return dz

    def _water_before(self, batch, *, reuse: bool = True):
        """Column water before a booking: the reading the previous booking
        took after itself (or the suite's ledger took before the call),
        when nothing that writes the water species ran in between, else a
        fresh one.  The held reading is consumed either way."""
        held, self._held_water = self._held_water, None
        if reuse and held is not None and held[0] is batch:
            return held[1]
        return batch.atmospheric_water_kg_m2()

    def _water_after(self, batch, *, hand_on: bool = True):
        """Column water after a booking, held for the next booking's
        before (see :meth:`run` for which hand-ons are made)."""
        after = batch.atmospheric_water_kg_m2()
        self._held_water = (batch, after) if (hand_on and self._in_call) else None
        return after

    @staticmethod
    def _layer_thickness(batch):
        xp = batch.xp
        tv = batch.arrays["virtual_temperature"]
        p_half = batch.arrays["p_half"]
        return xp.ascontiguousarray(
            DRY_AIR_GAS_CONSTANT * tv / GRAVITY_M_S2
            * xp.log(p_half[:-1] / p_half[1:])
        )

    def _radiation_step(self, batch, persistent, cfg):
        xp = batch.xp
        bucket = self._bucket(batch.time_s, self.options.radiation_interval_s)
        due = bucket != int(persistent.metadata["last_radiation_bucket"])
        if due:
            module = self._module("arwen_global.core.rrtmgp")
            if self._radiation is None:
                # One driver per band: its solar geometry is the band's
                # rows.  The k-distribution and cloud tables behind it are
                # loaded once per process and uploaded once per card
                # (rrtmgp.load_gas_tables, GasTables.to_device), so a
                # second band's driver costs its geometry planes and the
                # trace-gas read, not a second set of tables.
                radiation_class, world_sun = module.RRTMGPRadiation, {}
                if corrections.enabled("sun"):
                    from ..sun import almanac_radiation_class
                    radiation_class = almanac_radiation_class(radiation_class)
                if self.world_sun is not None:
                    # Another world's sun: the same radiation with its two
                    # sun methods overridden (arwen_global.world.radiation).
                    from ..world.radiation import world_radiation_class
                    radiation_class = world_radiation_class(radiation_class)
                    world_sun = {"world_sun": self.world_sun}
                grid = self._radiation_grid(batch)
                self._radiation = radiation_class(
                    start_time=self.options.start_time,
                    latitude_deg=grid.sub(batch.arrays["latitude_deg"]),
                    longitude_deg=grid.sub(batch.arrays["longitude_deg"]),
                    column_chunk=self.options.radiation_column_chunk,
                    validation_mode=self.options.radiation_validation_mode,
                    trace_gas_overrides=self.options.greenhouse_gas_overrides(),
                    column_size_bounding=True,
                    ozone_climatology=self.options.ozone,
                    **self._cloud_inhomogeneity_kwargs(),
                    **self._aerosol_kwargs(),
                    **self._cloud_fraction_kwargs(),
                    **world_sun,
                )
            if self.options.ghg_year == "valid":
                # [radiation] ghg_year = "valid": the gases of THIS call's
                # valid year, the instant the driver dates its ozone and
                # solar geometry by (start + the state's elapsed seconds).
                # A function of that instant alone, so a restarted run's
                # fresh driver re-selects exactly what the straight run's
                # did, and inside one year it hands RRTMGP the start-year
                # values the constructor already holds.
                valid = self.options.start_time + timedelta(
                    seconds=float(batch.time_s))
                self._radiation.select_trace_gases(
                    valid, self.options.greenhouse_gas_overrides(valid))
            qc_rad = batch.arrays["qc"]
            qi_rad = batch.arrays["qi"]
            if (self.options.microphysics == "tempo"
                    and float(getattr(self.options, "tempo_subgrid_cloud_s", 0.0)) > 0.0):
                if "tempo_subgrid_qc" in persistent.arrays:
                    qc_rad = qc_rad + persistent.arrays["tempo_subgrid_qc"]
                if "tempo_subgrid_qi" in persistent.arrays:
                    qi_rad = qi_rad + persistent.arrays["tempo_subgrid_qi"]
            atmosphere = {
                "pressure": batch.arrays["p_full"],
                "p_interface": batch.arrays["p_half"],
                "temperature": batch.arrays["temperature"],
                "exner": batch.arrays["exner"],
                "qv": batch.arrays["qv"],
                "qc": qc_rad,
                "qi": qi_rad,
            }
            fields = {
                "tsk": batch.surface.temperature_k,
                "emiss": batch.surface.emissivity,
                "albedo": batch.surface.albedo,
            }
            if self.options.radiation_convective_cloud == "samf":
                # The convection's own cloud, for this radiation call only
                # (core.cldfra3.add_convective_cloud); the model's water is
                # not touched.
                atmosphere["cnvw"] = persistent.arrays["cnv_cloud_water"]
                atmosphere["cnvc"] = persistent.arrays["cnv_cloud_cover"]
            if self.options.radiation_cloud_fraction == "thompson2016":
                # WRF's icloud = 3 reads the layer thickness (dz8w) and the
                # land/water flag (XLAND: sea ice is land, as in WRF); only
                # then are they handed in, so the default call is unchanged.
                atmosphere["dz"] = self._dz(batch)
                fields["xland"] = self._xland(batch)
            grid = self._radiation_grid(batch)
            if grid.reduced:
                # radiation_stride_lat / _lon (physics.radiation_grid): the
                # call solves the reduced grid's columns and its planes come
                # back to the model grid.
                from .radiation_grid import full_grid_result

                reduced_result = self._radiation(
                    atmosphere={k: grid.sub(v) for k, v in atmosphere.items()},
                    fields={k: grid.sub(v) for k, v in fields.items()},
                    state=grid.sub_state(
                        self._radiation_state(batch, persistent)),
                    cfg=cfg,
                )
                result = full_grid_result(
                    grid, reduced_result,
                    coszen_full=self._radiation_grid_coszen(batch, cfg),
                    albedo=fields["albedo"], emissivity=fields["emiss"],
                    skin_temperature=fields["tsk"],
                    stefan_boltzmann=STEFAN_BOLTZMANN)
            else:
                result = self._radiation(
                    atmosphere=atmosphere,
                    fields=fields,
                    state=self._radiation_state(batch, persistent),
                    cfg=cfg,
                )
            persistent.arrays["rad_rthratenlw"][...] = result.rthratenlw
            persistent.arrays["rad_rthratensw"][...] = result.rthratensw
            for name in ("swdown", "glw", "olr", "gsw", "coszen",
                         "swupt", "swdnt", "lwupb", "cldfra_total"):
                value = getattr(result, name, None)
                if value is not None:
                    persistent.arrays[name][...] = value
            if getattr(result, "lwupb", None) is not None:
                persistent.metadata["lwupb_source"] = "scheme"
            else:
                # A scheme without a surface upward longwave plane: the
                # grey-body formula on the skin temperature and broadband
                # emissivity, with the reflected downward part, is the
                # surface's own emission and is labelled as such.
                emissivity = batch.surface.emissivity
                persistent.arrays["lwupb"][...] = (
                    emissivity * xp.float32(STEFAN_BOLTZMANN)
                    * batch.surface.temperature_k ** 4
                    + (xp.float32(1.0) - emissivity) * persistent.arrays["glw"]
                )
                persistent.metadata["lwupb_source"] = "surface_emission_formula"
            # The record's path sums per column, as planes of this batch's
            # rows: the suite hands them back unreduced and the record's
            # fractions are formed once over the assembled globe
            # (native_suite.ArwenCudaColumnSuite.finish).  The per-batch
            # record written into the metadata below carries THIS batch's
            # counts, which add across bands exactly, and this batch's
            # fractions, which the finish replaces.
            columns = getattr(self._radiation, "last_size_bounding_columns", None)
            if isinstance(columns, dict):
                ny, nx = batch.surface_shape
                self.last_radiation_bounding_columns = {
                    name: (grid.nearest(value) if grid.reduced else
                           xp.ascontiguousarray(
                               xp.asarray(value).reshape(ny, nx)))
                    for name, value in columns.items()
                }
            bounding = getattr(self._radiation, "last_size_bounding", None)
            if isinstance(bounding, dict):
                persistent.metadata["radiation_size_bounding_last"] = dict(bounding)
                running = persistent.metadata.get("radiation_size_bounding_sum")
                persistent.metadata["radiation_size_bounding_sum"] = {
                    key: (0 if running is None else running.get(key, 0)) + value
                    for key, value in bounding.items()
                }
            persistent.metadata["radiation_calls"] = int(
                persistent.metadata.get("radiation_calls", 0)
            ) + 1
            persistent.metadata["last_radiation_bucket"] = bucket
        between = self.options.radiation_between
        if between != "hold":
            # The shortwave planes at the current sun, before the heating
            # is applied and the integrals advance, so every reader of the
            # planes and the accumulators see what this call applied
            # (physics.radiation_between).
            from . import radiation_between

            with profiler_of(self).section("radiation_between"):
                radiation_between.apply(
                    batch, persistent, mode=between,
                    start_time=self.options.start_time, due=due,
                    world_sun=self.world_sun)
        heating = persistent.arrays["rad_rthratenlw"] + persistent.arrays[
            "rad_rthratensw"
        ]
        batch.arrays["theta"] += xp.float32(batch.dt_s) * heating
        batch.arrays["temperature"] = xp.ascontiguousarray(
            batch.arrays["theta"] * batch.arrays["exner"]
        )
        self._accumulate_radiation(batch, persistent)
        return due

    def _radiation_grid(self, batch):
        """The grid this band's radiation call solves on: the model grid
        (default) or the reduced one of radiation_stride_lat / _lon
        (physics.radiation_grid), built once per band."""
        from .radiation_grid import FULL_GRID, ReducedRadiationGrid

        sy = int(getattr(self.options, "radiation_stride_lat", 1))
        sx = int(getattr(self.options, "radiation_stride_lon", 1))
        if (sy, sx) == (1, 1):
            return FULL_GRID
        if self.world_sun is not None:
            raise ValueError(
                "a reduced radiation grid is built for Earth's sun only")
        cache = self.__dict__.setdefault("_radiation_grids", {})
        ny, nx = batch.surface_shape
        key = (self._band_key, ny, nx)
        grid = cache.get(key)
        if grid is None:
            grid = cache[key] = ReducedRadiationGrid(batch.xp, ny, nx, sy, sx)
        return grid

    def _radiation_grid_coszen(self, batch, cfg):
        """The model grid's cosine of the solar zenith angle at the reduced
        call's own sun: the driver's statements (its ``_cosine_zenith`` at
        the interval midpoint, the same float32 latitude and longitude)
        evaluated on every model column."""
        from types import SimpleNamespace

        from arwen_global.core.physics import (
            _model_clock_dt, _physics_interval_seconds)

        xp = batch.xp
        radt_minutes = cfg.radt if cfg.radt > 0.0 else cfg.radt_minutes
        radt_seconds = _physics_interval_seconds(
            radt_minutes, _model_clock_dt(cfg))
        valid_time = self.options.start_time + timedelta(
            seconds=float(batch.time_s))
        geometry = SimpleNamespace(
            latitude_deg=xp.ascontiguousarray(xp.asarray(
                batch.arrays["latitude_deg"], dtype=xp.float32)),
            longitude_deg=xp.ascontiguousarray(xp.asarray(
                batch.arrays["longitude_deg"], dtype=xp.float32)))
        return type(self._radiation)._cosine_zenith(
            geometry, valid_time, hour_offset_seconds=0.5 * radt_seconds)

    def _cloud_inhomogeneity_kwargs(self) -> dict:
        """The driver keyword for radiation_cloud_inhomogeneity: nothing
        under "none", so the driver is built as it always was."""
        from .cloud_radiation_options import CLOUD_INHOMOGENEITY_FACTORS

        factor = CLOUD_INHOMOGENEITY_FACTORS[
            self.options.radiation_cloud_inhomogeneity]
        return {} if factor is None else {"cloud_path_scale": float(factor)}

    def _cloud_fraction_kwargs(self) -> dict:
        """The driver keywords for radiation_cloud_fraction: nothing under
        "xu-randall", so the driver is built as it always was.  Under
        "thompson2016" the grid length is WRF's own (module_radiation_driver.F
        :1056, SQRT(dx*dx + dy*dy) in km) with dx = dy = dx_m."""
        if self.options.radiation_cloud_fraction == "xu-randall":
            return {}
        from arwen_global.core.cldfra3 import gridkm_from_dx

        return {"cloud_fraction_scheme": self.options.radiation_cloud_fraction,
                "cloud_fraction_gridkm": gridkm_from_dx(self.options.dx_m)}

    def _aerosol_kwargs(self) -> dict:
        """The driver keyword for radiation_aerosol: nothing under "none",
        so the driver is built as it always was."""
        value = getattr(self.options, "radiation_aerosol", "none")
        return {} if value == "none" else {"aerosol_climatology": value}

    def _radiation_state(self, batch, persistent):
        """The state the radiation reads.  Under radiation_liquid_radius
        "wrf_relcalc" its effc is WRF's relcalc radius for Morrison cloud
        (cloud_radiation_options.wrf_relcalc on the layer temperatures,
        landm = 2 - xland on this runtime's own xland, the analysed sea-ice
        fraction and Noah's snow water equivalent); the persistent effc
        that Morrison writes is not touched.  As before the option, the
        driver reads the scheme radii only once Morrison has run, so the
        first call of a cold start still sizes its cloud from the moments.
        """
        state = persistent.fake_radiation_state()
        if (
            self.options.microphysics == "tempo"
            and float(getattr(self.options, "tempo_subgrid_cloud_s", 0.0)) > 0.0
        ):
            if "tempo_subgrid_qc" in persistent.arrays:
                state.qc = state.qc + persistent.arrays["tempo_subgrid_qc"]
            if "tempo_subgrid_qi" in persistent.arrays:
                state.qi = state.qi + persistent.arrays["tempo_subgrid_qi"]
        if self.options.radiation_liquid_radius == "scheme":
            return state
        from .cloud_radiation_options import wrf_relcalc

        xp = batch.xp
        ice = batch.surface.sea_ice_fraction
        if ice is None:
            ice = xp.zeros(batch.surface_shape, dtype=xp.float32)
        # relcalc never returns Morrison's 25 um no-mass sentinel (its range
        # is 8 to 14 um), so every liquid cell radiates the relcalc radius.
        state.effc = wrf_relcalc(
            batch.arrays["temperature"],
            xp.float32(2.0) - self._xland(batch),
            ice,
            persistent.arrays["noah_snow"],
            xp=xp,
        )
        return state

    @staticmethod
    def _accumulate_radiation(batch, persistent) -> None:
        """Advance the radiation time integrals by this call's slab.

        The held planes are what the model applies until the next
        radiation bucket, so integrating them over every call's ``dt_s``
        gives the exact time-mean flux between two checkpoints.  Upward
        surface shortwave is swdown minus gsw (GSW is the absorbed part).
        """
        xp = batch.xp
        dt = xp.float32(batch.dt_s)
        arrays = persistent.arrays
        planes = {
            "swdown": arrays["swdown"],
            "swupb": arrays["swdown"] - arrays["gsw"],
            "glw": arrays["glw"],
            "lwupb": arrays["lwupb"],
            "swupt": arrays["swupt"],
            "swdnt": arrays["swdnt"],
            "olr": arrays["olr"],
            "cldfra_total": arrays["cldfra_total"],
        }
        for accumulator, plane in RADIATION_ACCUMULATORS.items():
            arrays[accumulator] += dt * planes[plane]
        persistent.metadata["radiation_accumulated_s"] = float(
            persistent.metadata.get("radiation_accumulated_s", 0.0)
        ) + float(batch.dt_s)

    @staticmethod
    def _xland(batch):
        """WRF land/water flag (1 land, 2 water) from the land fraction and
        the analysed sea ice (statics.xland_plane: 1 + (1 - land_fraction),
        exactly 1 on every sea-ice column).

        One construction for every kernel call and mask in the runtime, so
        the columns sfclay treats as water, the columns Noah skips as water
        (noah.cu:984, xland >= 1.5) and the columns whose state the bridge
        holds across calls are bit-for-bit the same set, and the sea-ice
        columns are land to sfclay, YSU and the cumulus scheme while Noah
        skips them as ice (noah.cu:985) and the frozen-surface step
        integrates their skin.  The static fields are seeded with the same
        rule (statics.water_columns), so the water category sits on exactly
        these columns and the land and ice classes on the rest;
        _verify_statics refuses a state where it does not.
        """
        xp = batch.xp
        return xp.ascontiguousarray(
            xland_plane(batch.surface.land_fraction, batch.surface.sea_ice_fraction, xp)
        )

    def _frozen_columns(self, batch, persistent):
        """The columns Noah skips as frozen (sea ice by the kernel's
        threshold, land ice by category), fixed for the run."""
        if self._frozen is None:
            xp = batch.xp
            self._frozen = frozen_surface.frozen_columns(
                self._xland(batch), batch.surface.sea_ice_fraction,
                batch.surface.landuse_category, self.options.land_ice_category, xp,
            )
            self._frozen_count = int(xp.count_nonzero(self._frozen))
            fraction = xp.asarray(batch.surface.sea_ice_fraction, dtype=xp.float32)
            self._partial = self._frozen & frozen_water_columns(fraction, xp) & (fraction < xp.float32(1.0))
            self._partial_count = int(xp.count_nonzero(self._partial))
        return self._frozen

    def _lake_columns(self, batch):
        """The open-water columns that are inland lakes (statics.
        lake_columns on the surface state's planes), fixed for the run."""
        if self._lake is None:
            xp = batch.xp
            self._lake = xp.ascontiguousarray(lake_columns(
                batch.surface.land_fraction, batch.surface.lake_fraction, xp,
                sea_ice_fraction=batch.surface.sea_ice_fraction,
            ))
            self._lake_count = int(xp.count_nonzero(self._lake))
        return self._lake

    def _ice_moisture_availability(self, persistent) -> float:
        """LANDUSE.TBL's SLMO for the ice class of the state's convention
        (0.95 for the MODIS snow-and-ice row): what WRF's landuse_init
        hands sfclay on every sea-ice and land-ice column."""
        if self._ice_mavail is None:
            import arwen_global.core.landuse as landuse_module

            load_landuse_table = provenance.note(landuse_module).load_landuse_table

            convention = self._statics_convention(persistent)
            table = load_landuse_table(convention.landuse_dataset)
            rows = table.values[:, convention.ice_category - 1, 1]
            if not all(float(value) == float(rows[0]) for value in rows):
                raise ValueError(
                    f"LANDUSE.TBL {convention.landuse_dataset} gives the ice "
                    f"class {convention.ice_category} a moisture availability "
                    "that changes with season; the frozen-surface columns "
                    "are handed one value for the run"
                )
            self._ice_mavail = float(rows[0])
        return self._ice_mavail

    def _surface_layer_step(self, batch, persistent):
        module = self._module("arwen_global.core.sfclay")
        xp = batch.xp
        dz = self._dz(batch)
        f = persistent.arrays
        xland = self._xland(batch)
        water = xland >= xp.float32(1.5)
        # MAVAIL is WRF's surface moisture availability: LANDUSE.TBL SLMO,
        # 1.0 for every water category, and the regional driver hands its
        # open-water sfclay call ones (core/physics.py).  The kernel scales
        # the water-branch qfx by it linearly (sfclay.cu:494,497) with
        # nothing compensating, and Noah never integrates or rewrites a
        # water column's soil, so handing sfclay the top-layer volumetric
        # soil moisture on water columns ran the ocean -- the model's only
        # moisture source there -- at the 0.25 fill for the whole run
        # (np_sfclay authority, tropical column: LH 33.82 vs 135.28 W/m2,
        # ratio exactly 0.25; audit 2026-09-01 NB-1).  Land keeps the
        # soil-derived value, which is what its slab-style bulk flux means.
        mavail = xp.ascontiguousarray(
            xp.where(
                water, xp.float32(1.0),
                xp.asarray(batch.surface.soil_water_fraction[0], dtype=xp.float32),
            )
        )
        # Sea ice and land ice are land to sfclay (xland 1) but Noah never
        # writes their soil, so the top-layer moisture there is the source
        # fill; WRF hands these columns LANDUSE.TBL's value for the ice
        # class instead (landuse_init MAVAIL), and so does this.
        frozen = self._frozen_columns(batch, persistent)
        # The skin the surface layer exchanges with.  On a sea-ice column
        # it is the ice's own skin (the column's top node), not the
        # fraction-weighted blend the state carries for the radiation and
        # the 2 m diagnostic: the ice tile's fluxes are the ice's, with the
        # ice's own stability, and the open water of a partial pack runs as
        # its own tile below.  Land ice carries the column's skin already.
        tsk = batch.surface.temperature_k
        if self._frozen_count:
            mavail = xp.ascontiguousarray(xp.where(
                frozen, xp.float32(self._ice_moisture_availability(persistent)), mavail
            ))
            seaice = frozen & frozen_water_columns(batch.surface.sea_ice_fraction, xp)
            tsk = xp.ascontiguousarray(xp.where(
                seaice, xp.asarray(batch.surface.soil_temperature_k[0], dtype=xp.float32),
                xp.asarray(tsk, dtype=xp.float32),
            ))
        vegfra = xp.ascontiguousarray(
            xp.asarray(batch.surface.vegetation_fraction, dtype=xp.float32)
        )
        # WRF's LAKEMASK (module_sf_sfclay.F:459, sf_sfclayrev.F90:283):
        # the 0.98 sea-salt reduction of the saturation vapour pressure is
        # for open water that is not a lake.  The inland lakes are the
        # columns statics.lake_columns names (the same set the lake step
        # integrates); every other column keeps 0.
        lakemask = xp.ascontiguousarray(
            self._lake_columns(batch).astype(xp.float32))
        result = module.sfclay(
            batch.arrays["u"][0], batch.arrays["v"][0],
            batch.arrays["temperature"][0], batch.arrays["qv"][0],
            batch.arrays["p_full"][0], dz[0], batch.arrays["p_half"][0],
            tsk, batch.surface.roughness_m,
            f["pblh"], mavail, xland,
            option=self.options.sfclay_option,
            qsfc=f["qsfc"], zol=f["zol"], ust=f["ust"], mol=f["mol"],
            hfx=f["hfx"], qfx=f["qfx"],
            lakemask=lakemask,
            dx=self.options.dx_m,
            isftcflx=3 if self.options.sfclay_ocean_roughness == "coare35" else 0,
            iz0tlnd=self.options.sfclay_iz0tlnd,
            # The statics' vegetation fraction (0..1), read by the kernel
            # only under sfclay_iz0tlnd = 3.
            vegfra=vegfra,
        )
        missing = [
            name for name in REQUIRED_SFCLAY_FIELDS if not hasattr(result, name)
        ]
        if missing:
            raise ValueError(
                "surface-layer result is missing "
                f"{', '.join(missing)}; Noah's surface energy and moisture "
                "balance would have to be driven with substituted exchange "
                "coefficients instead of the ones sfclay computed"
            )
        for name in REQUIRED_SFCLAY_FIELDS:
            f[name][...] = getattr(result, name)
        if self._frozen_count:
            # The ice tile's fluxes, kept for the frozen column whatever
            # the atmosphere receives on a partial pack.  ON THE FROZEN
            # COLUMNS ONLY: a tile that does not exist on a column writes
            # nothing there.  Written whole, these planes held the
            # surface layer's fluxes on every column of whatever batch
            # happened to carry a frozen one, so a band without one kept
            # its seed where the resident run wrote a value nothing reads
            # (MEASURED 2026-09-07, the ten-step T255 gate: ice_hfx and
            # ice_qfx differed between one band and eight on exactly those
            # columns), and the checkpoint depended on the band count.
            f["ice_hfx"][...] = xp.where(frozen, f["hfx"], f["ice_hfx"])
            f["ice_qfx"][...] = xp.where(frozen, f["qfx"], f["ice_qfx"])
        if self._partial_count:
            self._lead_tile_step(batch, persistent, module, dz, lakemask, vegfra)
        if SURFACE_STRESS_PLANE in f:
            # YSU's own momentum sink (ysu.cu:252 rho, :687-689 fric):
            # rho u*^2 (|V1|/wspd)^2 from this call's u* and wspd and the
            # lowest level's wind, temperature and humidity, so a coupled
            # ocean takes exactly what the atmosphere's PBL removes (the
            # gust terms in wspd remove less than rho u*^2).
            u1 = xp.asarray(batch.arrays["u"][0], dtype=xp.float32)
            v1 = xp.asarray(batch.arrays["v"][0], dtype=xp.float32)
            t1 = xp.asarray(batch.arrays["temperature"][0], dtype=xp.float32)
            q1 = xp.asarray(batch.arrays["qv"][0], dtype=xp.float32)
            ps = xp.asarray(batch.arrays["p_half"][0], dtype=xp.float32)
            ep1 = xp.float32(1.0 / (DRY_AIR_GAS_CONSTANT / 461.5) - 1.0)
            rho = ps / (xp.float32(DRY_AIR_GAS_CONSTANT) * t1 * (xp.float32(1.0) + ep1 * q1))
            ratio = xp.sqrt(u1 * u1 + v1 * v1) / xp.maximum(f["wspd"], xp.float32(1.0e-9))
            f[SURFACE_STRESS_PLANE][...] = rho * f["ust"] * f["ust"] * ratio * ratio
        # znt is WRF inout: over water the kernel returns the Charnock
        # roughness of this call's friction velocity (sfclay.cu:479-480,
        # :504) and the next call starts from it.  The bridge stored that
        # output only in the persistent 'znt' YSU reads, while the next
        # sfclay input was surface.roughness_m, which only Noah writes and
        # only on the land columns it integrates -- so every ocean call
        # restarted from the 1e-4 m initial value.  Measured against the
        # converged authority: ust 0.78 vs 1.00 m/s at 25 m/s, surface
        # stress 13-33% low from 10 to 20 m/s over the whole ocean (audit
        # 2026-09-01 NB-4).  Water columns now carry sfclay's znt in the
        # surface state; land keeps Noah's.
        batch.surface.roughness_m[...] = xp.where(
            water, xp.asarray(result.znt, dtype=xp.float32),
            batch.surface.roughness_m,
        )
        for name in OPTIONAL_SFCLAY_FIELDS:
            if hasattr(result, name):
                f[name][...] = getattr(result, name)
        if all(hasattr(result, name) for name in DIAGNOSTIC_SFCLAY_FIELDS):
            for name in DIAGNOSTIC_SFCLAY_FIELDS:
                value = getattr(result, name)
                if name == "q2":
                    # The kernel's Q2 is a dry mixing ratio like every
                    # humidity it touches; the physics state carries the
                    # model's specific humidity, so the diagnostic converts
                    # on its way out exactly as the species do (native_batch;
                    # audit 2026-09-01 NB-3).  The render tape converts back
                    # to WRF's mixing ratio (wrfout_export.tape_water_fields).
                    value = value / (1.0 + value)
                f[name][...] = value
            persistent.metadata[SOURCE_METADATA_KEY] = NATIVE_SURFACE_DIAGNOSTICS_SOURCE
        else:
            for name in DIAGNOSTIC_SFCLAY_FIELDS:
                persistent.arrays.pop(name, None)
            persistent.metadata.pop(SOURCE_METADATA_KEY, None)
        return result

    @staticmethod
    def _category(xp, value):
        """A one-based category plane, int32, from its float carrier."""
        return xp.ascontiguousarray(xp.asarray(xp.rint(value), dtype=xp.int32))

    @staticmethod
    def _statics_convention(persistent) -> CategoryConvention:
        """The convention the surface state's categories index, from the
        row the cold start / migration / checkpoint carries in the physics
        metadata; a state without one is refused, because the categories
        would then index whatever section the tables happened to load."""
        row = persistent.metadata.get(SURFACE_STATICS_METADATA_KEY)
        if row is None:
            raise ValueError(
                "the surface state carries static land-use and soil "
                f"categories but no physics_state.metadata[{SURFACE_STATICS_METADATA_KEY!r}] "
                "row naming the VEGPARM/SOILPARM sections they index, so "
                "Noah cannot check them against the tables it loads; a "
                "state cold-started, migrated or checkpointed by "
                "arwen_global.statics carries that row -- cold-start "
                "this configuration again or migrate the checkpoint"
            )
        try:
            return CategoryConvention.from_metadata(row)
        except ValueError as exc:
            raise ValueError(f"surface statics convention is malformed: {exc}") from exc

    def _verify_statics(self, batch, persistent, params, convention) -> None:
        """Refuse a surface state Noah would misread.

        The kernel indexes VEGPARM with ``vegtyp - 1`` and SOILPARM with
        ``soiltyp - 1`` without a bounds check (noah.cu:1072-1073), skips
        ``vegtyp == isice`` (noah.cu:992) and treats ``isurban`` specially
        (noah.cu:1122): a category from another dataset, out of range, or
        an isice/isurban option from another dataset silently runs a
        column with another class's parameters.  A land column carrying
        the water category would be integrated with VEGPARM's water row
        and a water column carrying a land class would be skipped while
        sfclay runs it as land; both are refused by name.  The categories
        are static, so this runs once per runtime.
        """
        xp = batch.xp
        surface = batch.surface
        if (str(params.lutype) != convention.landuse_dataset
                or str(params.sltype) != convention.soil_dataset):
            raise ValueError(
                "the surface state's categories index the "
                f"{convention.landuse_dataset}/{convention.soil_dataset} "
                f"table sections but Noah loaded {params.lutype}/"
                f"{params.sltype}; the statics and the tables must name "
                "the same land-use and soil datasets"
            )
        for name, actual, expected in (
            ("land_ice_category", self.options.land_ice_category, convention.ice_category),
            ("urban_category", self.options.urban_category, convention.urban_category),
        ):
            if int(actual) != int(expected):
                raise ValueError(
                    f"native adapter option {name}={actual} is not the "
                    f"{convention.landuse_dataset} value {expected} the "
                    "surface state's categories were built with; Noah "
                    "would skip or urbanise the wrong class"
                )
        water = self._xland(batch) >= xp.float32(1.5)
        ivgtyp = self._category(xp, surface.landuse_category)
        isltyp = self._category(xp, surface.soil_category_top)
        is_water_class = ivgtyp == int(convention.water_category)
        land_with_water_class = int(xp.count_nonzero(~water & is_water_class))
        water_with_land_class = int(xp.count_nonzero(water & ~is_water_class))
        if land_with_water_class or water_with_land_class:
            raise ValueError(
                "the surface state's land/water split disagrees with its "
                f"land-use categories: {land_with_water_class} land column(s) "
                f"(land_fraction > 0.5) carry the water category "
                f"{convention.water_category} and {water_with_land_class} "
                "water column(s) carry a land class; Noah decides by "
                "xland = 1 + (1 - land_fraction) >= 1.5 and would integrate "
                "the former with VEGPARM's water row and skip the latter "
                "while sfclay runs them as land -- rebuild the statics "
                "(gpuwm-global statics <config>) or "
                "cold-start the state again"
            )
        land = ~water
        veg_bad = int(xp.count_nonzero(
            land & ((ivgtyp < 1) | (ivgtyp > int(params.lucats)))
        ))
        soil_bad = int(xp.count_nonzero(
            land & ((isltyp < 1) | (isltyp > int(params.slcats)))
        ))
        if veg_bad or soil_bad:
            raise ValueError(
                f"{veg_bad} land column(s) carry a land-use category outside "
                f"VEGPARM {params.lutype} 1..{params.lucats} and {soil_bad} a "
                f"soil category outside SOILPARM {params.sltype} 1..{params.slcats}; "
                "the kernel indexes its tables with the category and has no "
                "bounds check"
            )

    def _noah_fields(self, batch, persistent):
        xp = batch.xp
        noah = self._module("arwen_global.core.noah")
        f = persistent.arrays
        s = batch.surface_shape
        dz = self._dz(batch)
        surface = batch.surface
        xland = self._xland(batch)
        # The static surface fields travel in the surface state (real
        # WPS_GEOG statics, or the declared synthetic planet), seeded once
        # by arwen_global.statics; the runtime reads, never invents.
        dev = {
            "ivgtyp": self._category(xp, surface.landuse_category),
            "isltyp": self._category(xp, surface.soil_category_top),
        }
        inputs = {
            "psfc": batch.arrays["p_half"][0],
            "sfcprs": 0.5 * (batch.arrays["p_half"][0] + batch.arrays["p_half"][1]),
            "sfctmp": batch.arrays["temperature"][0],
            "qv1": batch.arrays["qv"][0], "qgh": f["qgh"],
            "dz8w1": dz[0], "glw": f["glw"], "swdown": f["swdown"],
            # land_rainbl is already the total precipitation (Morrison writes
            # rainncv as the total and snowncv/graupelncv as parts of it), and
            # sr is the frozen fraction of that total.
            "rainbl": f["land_rainbl"],
            "sr": (f["land_snowbl"] + f["land_graupelbl"])
            / xp.maximum(f["land_rainbl"], xp.float32(1.0e-12)),
            "chs": f["chs"], "cqs2": f["cqs2"], "chs2": f["chs2"],
            "rib": f["br"],
            # Percent, as VEGFRA/SHDMIN/SHDMAX are in WRF (noah.cu:1010-1014
            # divides by 100).
            "vegfra": 100.0 * surface.vegetation_fraction,
            "shdmin": 100.0 * surface.vegetation_fraction_min,
            "shdmax": 100.0 * surface.vegetation_fraction_max,
            "tmn": surface.deep_soil_temperature_k, "xland": xland,
            # The analysed sea-ice fraction (surface_seeding): the kernel
            # skips every column at or above its threshold as sea ice
            # (noah.cu:985) and the frozen-surface step integrates the skin.
            "xice": surface.sea_ice_fraction,
            "snoalb": surface.snow_albedo, "embck": surface.emissivity,
            "tsk": surface.temperature_k, "hfx": f["hfx"],
            "qfx": f["qfx"], "lh": f["noah_lh"],
            "grdflx": f["noah_grdflx"], "qsfc": f["qsfc"],
            "canwat": f["noah_canwat"], "snow": f["noah_snow"],
            "snowc": f["noah_snowc"], "snowh": f["noah_snowh"],
            "albedo": surface.albedo,
            "albbck": surface.background_albedo,
            "emiss": surface.emissivity,
            "znt": surface.roughness_m, "z0": surface.roughness_m.copy(),
            # The carried snow age: the kernel reads it, ages or zeroes it
            # in ALCALC and writes it back (noah.cu:1049, 1522), and the
            # write-back below keeps it for the next call.
            # With snow_ageing off it is rebuilt as zeros on every call, the
            # arithmetic of 0.1.5 and earlier, and nothing is written back.
            "snotime": (
                f[NOAH_SNOW_AGE] if self.options.snow_ageing
                else xp.zeros(s, dtype=xp.float32)
            ),
            "lai": surface.leaf_area_index,
            "smstav": xp.zeros(s, dtype=xp.float32),
            "smstot": xp.zeros(s, dtype=xp.float32),
            "sfcrunoff": f["noah_sfcrunoff"], "udrunoff": f["noah_udrunoff"],
            "acsnow": xp.zeros(s, dtype=xp.float32),
            "acsnom": xp.zeros(s, dtype=xp.float32),
            "snopcx": xp.zeros(s, dtype=xp.float32),
            "potevp": xp.zeros(s, dtype=xp.float32),
            "noahres": xp.zeros(s, dtype=xp.float32),
            "reslin": xp.zeros(s, dtype=xp.float32),
            "chklowq": xp.zeros(s, dtype=xp.float32),
        }
        for name in noah._F2D:
            value = inputs.get(name)
            if value is None:
                value = xp.zeros(s, dtype=xp.float32)
            dev[name] = xp.ascontiguousarray(xp.asarray(value, dtype=xp.float32))
        dev.update(
            smois=f["noah_smois"], tslb=f["noah_tslb"],
            sh2o=f["noah_sh2o"], smcrel=f["noah_smcrel"],
            ebal=xp.zeros(s, dtype=xp.int32),
        )
        return noah, dev

    def _priced_land_stores(self, batch, persistent):
        """HELD land-store water priced exactly as both water ledgers price it.

        Mirrors native_suite._water_column / water.py: soil is water per
        unit land area and takes land_fraction; canwat and snow count at
        full weight.  The runoff accumulators are priced separately by
        _priced_runoff_stores because their increments are booked exits,
        not held water.  The ledgers and these bookings must stay at
        matching weights or the closure sees the difference as created or
        destroyed water.
        """
        xp = batch.xp
        f = persistent.arrays
        lf = batch.surface.land_fraction
        total = (
            batch.surface.soil_water_fraction
            * xp.asarray(SOIL_LAYER_THICKNESS_M, dtype=xp.float32)[:, None, None]
            * xp.float32(1000.0)
            * lf[None]
        ).sum(axis=0)
        total = total + xp.maximum(f["noah_canwat"], 0.0)
        total = total + xp.maximum(f["noah_snow"], 0.0)
        return total

    def _priced_runoff_stores(self, batch, persistent):
        """Runoff-accumulator water at ledger pricing (per unit land area).

        The kernel's sfcrunoff/udrunoff are monotone accumulators of water
        that has left the column system for the rivers; the pricing here is
        the v3 ledger's exactly (max(store, 0) * land_fraction), but the
        increment between two calls is now booked to the cumulative outflow
        account instead of being counted as held water.
        """
        xp = batch.xp
        f = persistent.arrays
        lf = batch.surface.land_fraction
        return (
            xp.maximum(f["noah_sfcrunoff"], 0.0) * lf
            + xp.maximum(f["noah_udrunoff"], 0.0) * lf
        )

    def _hold_land_fluxes(self, batch, persistent):
        """Land columns keep the land surface's fluxes across non-due calls.

        The surface layer overwrites the persistent hfx/qfx/qsfc on EVERY
        call, and YSU reads them.  With land_surface_interval_s = dt (the
        shipping T255 setting) the dycore's Strang halves put two physics
        calls in every land bucket -- time_s t and t+dt, the second half
        of step n and the first half of step n+1 share a time_s -- so Noah
        was due on only one of them and YSU's land columns received
        sfclay's own bulk-aerodynamic fluxes on the other: 3 of 8 calls in
        the four-step reproduction, asymptotically 1 in 2, bypassing Noah's
        surface energy balance for half of all PBL forcing on land (audit
        2026-09-01 NB-2).  WRF's surface_driver overwrites HFX/QFX/QSFC with
        the LSM's before the PBL sees them, every step; the bridge holds
        the same rule at physics-call granularity.  Water columns keep
        sfclay's fluxes, which are their only source.  Running Noah on
        every call instead would integrate the soil twice per model second
        on the shared-time_s pairs (or with an elapsed of zero), so the
        held-flux form is the one that matches WRF's cadence.
        """
        if persistent.metadata.get("last_land_time_s") is None:
            return  # Noah has never run; there is nothing to hold yet.
        xp = batch.xp
        f = persistent.arrays
        land = self._xland(batch) < xp.float32(1.5)
        for name in NOAH_HELD_FLUX_FIELDS:
            f[name][...] = xp.where(land, f["noah_" + name], f[name])

    def _snow_age_refresh_kwargs(self) -> dict:
        """The launch keywords of the snow-age reset rule.  WRF's rule (the
        default) passes none, so the call is the one every earlier release
        made (and a launcher that predates the keyword still takes it)."""
        rule = getattr(self.options, "snow_age_refresh", "any")
        out = {} if rule == "any" else {"snow_age_refresh": rule}
        fresh = getattr(self.options, "snow_fresh_albedo", "livneh")
        if fresh != "livneh":
            out["snow_fresh_albedo"] = fresh
        if getattr(self.options, "snow_thaw_albedo", False):
            out["snow_thaw_albedo"] = True
        return out

    def _land_step(self, batch, persistent):
        bucket = self._bucket(batch.time_s, self.options.land_surface_interval_s)
        due = bucket != int(persistent.metadata["last_land_bucket"])
        if not due:
            self._hold_land_fluxes(batch, persistent)
            return False
        # The soil must integrate the time that actually elapsed since the last
        # due call, not the configured interval: the dycore Strang-splits
        # physics, so the gap between two due land calls is the model time
        # step, which need not equal land_surface_interval_s.
        previous = persistent.metadata.get("last_land_time_s")
        elapsed = self.options.land_surface_interval_s
        if previous is not None:
            measured = float(batch.time_s) - float(previous)
            if measured > 0.0:
                elapsed = measured
        if self.options.land_surface == "noahmp":
            return self._noahmp_land_step(batch, persistent, elapsed, bucket)
        noah, dev = self._noah_fields(batch, persistent)
        if self._noah_params is None:
            # The table sections are the ones the surface state's
            # categories were built against, never a default that happens
            # to agree.
            convention = self._statics_convention(persistent)
            self._noah_params = noah.pack_params(noah.load_tables(
                mminlu=convention.landuse_dataset,
                mminsl=convention.soil_dataset,
            ))
        if not self._statics_checked:
            self._verify_statics(
                batch, persistent, self._noah_params,
                self._statics_convention(persistent),
            )
            self._statics_checked = True
        xp = batch.xp
        # The kernel skips every xland >= 1.5 column before SFLX (open water;
        # noah.cu:984), but its first call also writes the WRF driver's
        # diagnostic fill into exactly those columns first (noah.cu:956-964,
        # module_sf_noahdrv.F:749-788 convention): smois = 1, tslb = 273.16,
        # smcrel = 1.  That fill is a constant stamped on columns the scheme
        # never integrates, not water that arrived from anywhere; if it
        # reaches surface.soil_water_fraction, the suite's closure prices it
        # at (1 - smois) * 2 m * 1000 kg/m3 * land_fraction of created water
        # per column, which on coastal columns (land_fraction in (0, 0.5])
        # out-prices the 500 kg/m2 surface reservoir and kills step 0 with
        # "native physics water closure exceeds the explicit surface
        # reservoir".  The T255 analysis-init device run raised exactly that
        # on its first physics call (a fractional coastline band exists on
        # every analysis-regridded land mask); the CPU reproduction of the
        # call (T21, idealized init) measured the worst-column booking at
        # +717.9 kg/m2.  Never-integrated
        # columns therefore carry their soil state across the call
        # unchanged.  The mask repeats _noah_fields' xland construction
        # bit-for-bit so it selects exactly the columns the kernel skipped:
        # open water (noah.cu:984), sea ice (noah.cu:985, whose first-call
        # fill stamps smois = smcrel = 1 and every call sh2o = 1) and land
        # ice (noah.cu:992).
        skipped = (self._xland(batch) >= xp.float32(1.5)) | self._frozen_columns(
            batch, persistent
        )
        # Held whatever the mask reads: where no column was skipped the
        # restore below writes each array's own values back, so the result
        # is the same, and the mask is no longer read on the host (a device
        # synchronisation every land call; a global grid always has open
        # water, so the copies were always taken anyway).
        preserved = {
            name: dev[name].copy() for name in ("smois", "tslb", "smcrel", "sh2o")
        }
        stores_before = self._priced_land_stores(batch, persistent)
        runoff_before = self._priced_runoff_stores(batch, persistent)
        noah.launch_noah(
            dev, self._noah_params, elapsed,
            SOIL_LAYER_THICKNESS_M,
            isurban=self.options.urban_category,
            isice=self.options.land_ice_category,
            frpcpn=True,
            usemonalb=self.options.use_monthly_albedo,
            rdlai2d=self.options.read_lai_2d,
            opt_thcnd=self.options.noah_thermal_conductivity_option,
            itimestep=int(persistent.metadata["native_calls"]) + 1,
            **self._snow_age_refresh_kwargs(),
        )
        if preserved is not None:
            # The kernel wrote dev's soil arrays in place (they are the
            # persistent noah_* buffers), so the skipped columns are restored
            # there before anything downstream reads them.
            for name, held in preserved.items():
                dev[name][...] = xp.where(skipped[None], held, dev[name])
        batch.surface.temperature_k[...] = dev["tsk"]
        batch.surface.albedo[...] = dev["albedo"]
        batch.surface.emissivity[...] = dev["emiss"]
        batch.surface.roughness_m[...] = dev["znt"]
        batch.surface.soil_temperature_k[...] = dev["tslb"]
        batch.surface.soil_water_fraction[...] = dev["smois"]
        # WRF's surface_driver runs the LSM after sfclay and the PBL
        # driver reads ZNT afterwards, so on a land column YSU sees the
        # roughness Noah just set (VEGPARM Z0MIN/Z0MAX by green fraction,
        # snow-buried; noah.cu:1511) on the same step.  The persistent
        # 'znt' YSU reads was sfclay's output, which on land is its input,
        # the surface state's roughness BEFORE this call: the statics'
        # LANDUSE.TBL value on the first due call and Noah's previous one
        # after.  Water keeps sfclay's Charnock value.
        persistent.arrays["znt"][...] = xp.where(
            ~skipped, dev["znt"], persistent.arrays["znt"]
        )
        for name, key in (
            ("hfx", "hfx"), ("qfx", "qfx"), ("qsfc", "qsfc"),
            ("noah_hfx", "hfx"), ("noah_qfx", "qfx"), ("noah_qsfc", "qsfc"),
            ("noah_lh", "lh"), ("noah_grdflx", "grdflx"),
            ("noah_canwat", "canwat"), ("noah_snow", "snow"),
            ("noah_snowc", "snowc"), ("noah_snowh", "snowh"),
            (NOAH_SNOW_AGE, "snotime"),
            ("noah_smois", "smois"), ("noah_tslb", "tslb"),
            ("noah_sh2o", "sh2o"), ("noah_smcrel", "smcrel"),
            ("noah_sfcrunoff", "sfcrunoff"), ("noah_udrunoff", "udrunoff"),
        ):
            if name == NOAH_SNOW_AGE and not self.options.snow_ageing:
                continue
            persistent.arrays[name][...] = dev[key]
        # Every kg/m2 Noah moved into its stores this call is water the
        # surface reservoir already holds: _microphysics_step credits the
        # full precipitation total to the reservoir AND queues the same
        # water in land_rainbl, and the write-backs above put the consumed
        # rainbl into canwat/snow/smois/sfcrunoff/udrunoff while the
        # reservoir kept its copy.  Without this debit the closure measured
        # that duplicate as the repair, and both T255 six-hour
        # qualification receipts failed the
        # physics_water_repair_max_step_kg_m2 gate at 1.0943603515625 kg/m2
        # (one land-interval convective burst) against 5e-4 (2026-08-31).
        # Debiting the priced store delta also settles Noah's own
        # evaporation and dew (store losses/gains matched by the qfx flux
        # the PBL books below), so the reservoir clears every land-store
        # move at ledger pricing instead of the closure repairing it.
        #
        # The runoff part of the debit is an EXIT, not a move to a held
        # store: the reservoir pays it out of the precipitation credit and
        # the cumulative outflow account records it, so the closure ledger
        # (held + outflow) stays exact while the monotone kernel
        # accumulators stop sequestering held water inside the pinned
        # conservation total (they squeezed the global atmosphere+reservoir
        # mean through the fixer target by every kg they grew, forever).
        runoff_delta = (
            self._priced_runoff_stores(batch, persistent) - runoff_before
        )
        batch.surface.water_kg_m2 -= (
            self._priced_land_stores(batch, persistent) - stores_before
        ) + runoff_delta
        persistent.arrays["water_outflow_kg_m2"] += runoff_delta
        persistent.arrays["land_rainbl"].fill(0.0)
        persistent.arrays["land_snowbl"].fill(0.0)
        persistent.arrays["land_graupelbl"].fill(0.0)
        self._frozen_surface_step(batch, persistent, elapsed)
        self._lake_surface_step(batch, persistent, elapsed)
        persistent.metadata["last_land_bucket"] = bucket
        persistent.metadata["last_land_time_s"] = float(batch.time_s)
        return True

    def _noahmp_land_step(self, batch, persistent, elapsed: float, bucket: int) -> bool:
        """Run Noah-MP (gpuwm.core.noahmp_runtime) on land columns, keeping water/ice/lake untouched."""
        from gpuwm.core import noahmp_runtime as nmp

        xp = batch.xp
        f = persistent.arrays
        s = batch.surface_shape
        dz = self._dz(batch)
        surface = batch.surface
        xland = self._xland(batch)

        if getattr(self, "_noahmp_params", None) is None:
            convention = self._statics_convention(persistent)
            self._noahmp_params = nmp.NoahmpRuntimeParameters(
                dataset_identifier=convention.landuse_dataset,
                dveg=4, opt_run=3, opt_crop=0, opt_irr=0, opt_tdrn=0, opt_soil=1,
            )
        if getattr(self, "_noahmp_geometry", None) is None:
            lat = batch.arrays["latitude_deg"]
            lon = batch.arrays["longitude_deg"]
            lat_h = xp.asnumpy(lat) if hasattr(xp, "asnumpy") else np.asarray(lat)
            lon_h = xp.asnumpy(lon) if hasattr(xp, "asnumpy") else np.asarray(lon)
            self._noahmp_geometry = nmp.NoahmpSolarGeometry(
                self.options.start_time, lat_h, lon_h,
            )

        # Preserve water, sea-ice, and land-ice columns handled by arwen_global's frozen/lake steps
        # (matches _land_step's exact skipped mask for Noah). Marking skipped columns as xland=2.0
        # ensures Noah-MP skips them cleanly before SFLX/GLACIER dispatch.
        skipped = (xland >= xp.float32(1.5)) | self._frozen_columns(batch, persistent)
        xland_nmp = xp.ascontiguousarray(
            xp.where(skipped, xp.float32(2.0), xp.float32(1.0)), dtype=xp.float32
        )

        # Build Noah-MP fields dictionary referencing persistent buffers in place
        zero2d = lambda: xp.zeros(s, dtype=xp.float32)
        rainbl = xp.ascontiguousarray(f["land_rainbl"], dtype=xp.float32)
        snowbl = xp.ascontiguousarray(f["land_snowbl"], dtype=xp.float32)
        grplbl = xp.ascontiguousarray(f["land_graupelbl"], dtype=xp.float32)
        sr = (snowbl + grplbl) / xp.maximum(rainbl, xp.float32(1.0e-12))
        raincv_land = xp.ascontiguousarray(
            xp.clip(f["noahmp_rain_deep"], xp.float32(0.0), rainbl), dtype=xp.float32)
        rainshv_land = xp.ascontiguousarray(
            xp.clip(f["noahmp_rain_shallow"], xp.float32(0.0), rainbl - raincv_land),
            dtype=xp.float32)
        fields = {
            "xland": xland_nmp,
            "xice": xp.ascontiguousarray(surface.sea_ice_fraction, dtype=xp.float32),
            "ivgtyp": xp.ascontiguousarray(self._category(xp, surface.landuse_category), dtype=xp.int32),
            "isltyp": xp.ascontiguousarray(self._category(xp, surface.soil_category_top), dtype=xp.int32),
            "shdmax": xp.ascontiguousarray(xp.float32(100.0) * surface.vegetation_fraction_max, dtype=xp.float32),
            "vegfra": xp.ascontiguousarray(xp.float32(100.0) * surface.vegetation_fraction, dtype=xp.float32),
            "tmn": xp.ascontiguousarray(surface.deep_soil_temperature_k, dtype=xp.float32),
            "psfc": xp.ascontiguousarray(batch.arrays["p_half"][0], dtype=xp.float32),
            "chs2": xp.ascontiguousarray(f["chs2"], dtype=xp.float32),
            "cqs2": xp.ascontiguousarray(f["cqs2"], dtype=xp.float32),
            "t2": zero2d(),
            "q2": zero2d(),
            "th2": zero2d(),
            "swdown": xp.ascontiguousarray(f["swdown"], dtype=xp.float32),
            "glw": xp.ascontiguousarray(f["glw"], dtype=xp.float32),
            "rainbl": rainbl,
            "sr": xp.ascontiguousarray(sr, dtype=xp.float32),
            "qsfc": xp.ascontiguousarray(f["qsfc"], dtype=xp.float32),
            "lai": xp.ascontiguousarray(surface.leaf_area_index, dtype=xp.float32),
            "snow": f["noah_snow"],
            "snowh": f["noah_snowh"],
            "canwat": f["noah_canwat"],
            "tsk": xp.ascontiguousarray(surface.temperature_k, dtype=xp.float32),
            "hfx": xp.ascontiguousarray(f["hfx"], dtype=xp.float32),
            "qfx": xp.ascontiguousarray(f["qfx"], dtype=xp.float32),
            "lh": xp.ascontiguousarray(f["noah_lh"], dtype=xp.float32),
            "grdflx": xp.ascontiguousarray(f["noah_grdflx"], dtype=xp.float32),
            "albedo": xp.ascontiguousarray(surface.albedo, dtype=xp.float32),
            "snowc": f["noah_snowc"],
            "emiss": xp.ascontiguousarray(surface.emissivity, dtype=xp.float32),
            "z0": xp.ascontiguousarray(surface.roughness_m, dtype=xp.float32),
            "znt": xp.ascontiguousarray(surface.roughness_m, dtype=xp.float32),
            "smstav": zero2d(),
            "smstot": zero2d(),
            "sfcrunoff": f["noah_sfcrunoff"],
            "udrunoff": f["noah_udrunoff"],
            "acsnow": zero2d(),
            "acsnom": zero2d(),
            "tslb": f["noah_tslb"],
            "smois": f["noah_smois"],
            "sh2o": f["noah_sh2o"],
            # rainbl split as WRF's driver reads it: the deep scheme's rain
            # (RAINCV), the shallow scheme's (RAINSHV), and the microphysics
            # total (RAINNCV, of which snowncv/graupelncv are the frozen
            # parts).  The three sum to rainbl, so PRCPOTHR stays zero.
            "raincv": raincv_land,
            "rainncv": xp.ascontiguousarray(
                xp.maximum(rainbl - raincv_land - rainshv_land, xp.float32(0.0)),
                dtype=xp.float32),
            "rainshv": rainshv_land,
            "snowncv": snowbl.copy(),
            "graupelncv": grplbl.copy(),
            "hailncv": zero2d(),
        }
        for name in nmp.NOAHMP_STATE_2D:
            fields[name] = f["noahmp_" + name]
        for name in nmp.NOAHMP_STATE_INT_2D:
            fields[name] = f["noahmp_" + name]
        for name in nmp.NOAHMP_STATE_SNOW_3D:
            fields[name] = f["noahmp_" + name]
        for name in nmp.NOAHMP_STATE_SNOWSOIL_3D:
            fields[name] = f["noahmp_" + name]
        for name in nmp.NOAHMP_DIAGNOSTICS_2D:
            key = "noahmp_" + name
            fields[name] = f[key] if key in f else zero2d()

        # Preserve pre-step values on skipped columns
        preserved_3d = {
            name: fields[name].copy() for name in ("smois", "tslb", "sh2o")
        }
        preserved_2d = {
            name: fields[name].copy()
            for name in (
                "tsk", "albedo", "emiss", "znt", "hfx", "qfx", "qsfc",
                "lh", "grdflx", "canwat", "snow", "snowh", "snowc",
                "sfcrunoff", "udrunoff", "wslakexy",
            )
        }

        # Ensure soil category isltyp >= 1 everywhere for cold_start validation
        fields["isltyp"] = xp.maximum(fields["isltyp"], xp.int32(1))
        fields["ivgtyp"] = xp.maximum(fields["ivgtyp"], xp.int32(1))

        stores_before = self._priced_land_stores(batch, persistent)
        runoff_before = self._priced_runoff_stores(batch, persistent)

        if not persistent.metadata.get("noahmp_cold_started", False):
            # Run NOAHMP_INIT + SNOW_INIT once; book any one-time smcmax clamp into
            # water_outflow_kg_m2 so surface.water_kg_m2 stays clean and total_water_column is exact.
            nmp.noahmp_cold_start(
                fields, params=self._noahmp_params, dzs=SOIL_LAYER_THICKNESS_M,
            )
            for name, held in preserved_3d.items():
                fields[name][...] = xp.where(skipped[None], held, fields[name])
            for name in ("tsk", "canwat", "snow", "snowh", "wslakexy"):
                fields[name][...] = xp.where(skipped, preserved_2d[name], fields[name])
            surface.soil_water_fraction[...] = fields["smois"]
            stores_post_init = self._priced_land_stores(batch, persistent)
            f["water_outflow_kg_m2"] += (stores_before - stores_post_init)
            stores_before = stores_post_init
            persistent.metadata["noahmp_cold_started"] = True

        atmo = {
            "temperature": batch.arrays["temperature"],
            "qv": batch.arrays["qv"],
            "u": batch.arrays["u"],
            "v": batch.arrays["v"],
            "dz": dz,
            "p_interface": batch.arrays["p_half"],
        }
        precip = nmp.SurfacePrecipitationForcing(
            rain_convective=fields["raincv"],
            rain_nonconvective=fields["rainncv"],
            rain_shallow_convective=fields["rainshv"],
            snow_nonconvective=fields["snowncv"],
            graupel_nonconvective=fields["graupelncv"],
            hail_nonconvective=fields["hailncv"],
        )
        cosz = self._noahmp_geometry.cosz(float(batch.time_s))
        nmp.noahmp_lsm_step(
            fields, atmo,
            params=self._noahmp_params,
            geometry=self._noahmp_geometry,
            precipitation=precip,
            coszen=cosz,
            dt=float(elapsed),
            dx=float(self.options.dx_m),
            dzs=SOIL_LAYER_THICKNESS_M,
            itimestep=int(persistent.metadata["native_calls"]) + 1,
            elapsed_seconds=float(batch.time_s),
            dveg=4, opt_run=3, opt_crop=0, opt_irr=0, opt_tdrn=0, opt_soil=1,
        )

        # Restore skipped columns (water, sea ice, frozen land ice) so only active land moved
        for name, held in preserved_3d.items():
            fields[name][...] = xp.where(skipped[None], held, fields[name])
        for name, held in preserved_2d.items():
            fields[name][...] = xp.where(skipped, held, fields[name])

        # Write back surface state & held Noah/Noah-MP fluxes
        active = ~skipped
        surface.temperature_k[...] = xp.where(active, fields["tsk"], surface.temperature_k)
        surface.albedo[...] = xp.where(active, fields["albedo"], surface.albedo)
        surface.emissivity[...] = xp.where(active, fields["emiss"], surface.emissivity)
        surface.roughness_m[...] = xp.where(active, fields["znt"], surface.roughness_m)
        surface.soil_temperature_k[...] = fields["tslb"]
        surface.soil_water_fraction[...] = fields["smois"]
        f["znt"][...] = xp.where(active, fields["znt"], f["znt"])
        for name, key in (
            ("hfx", "hfx"), ("qfx", "qfx"), ("qsfc", "qsfc"),
            ("noah_hfx", "hfx"), ("noah_qfx", "qfx"), ("noah_qsfc", "qsfc"),
            ("noah_lh", "lh"), ("noah_grdflx", "grdflx"),
        ):
            f[name][...] = xp.where(active, fields[key], f[name])
        # Noah-MP owns land 2m diagnostics (_noahmp_post_lsm_diagnostics)
        for name in ("t2", "q2", "th2"):
            if name in f:
                f[name][...] = xp.where(active, fields[name], f[name])

        # Exact water-closure booking (mirrors Noah's ledger booking verbatim)
        runoff_delta = self._priced_runoff_stores(batch, persistent) - runoff_before
        batch.surface.water_kg_m2 -= (
            self._priced_land_stores(batch, persistent) - stores_before
        ) + runoff_delta
        f["water_outflow_kg_m2"] += runoff_delta
        f["land_rainbl"].fill(0.0)
        f["land_snowbl"].fill(0.0)
        f["land_graupelbl"].fill(0.0)
        f["noahmp_rain_deep"].fill(0.0)
        f["noahmp_rain_shallow"].fill(0.0)
        self._frozen_surface_step(batch, persistent, elapsed)
        self._lake_surface_step(batch, persistent, elapsed)
        persistent.metadata["last_land_bucket"] = bucket
        persistent.metadata["last_land_time_s"] = float(batch.time_s)
        return True

    def _lead_tile_step(self, batch, persistent, module, dz, lakemask, vegfra) -> None:
        """The open water of a partial pack as its own surface-layer tile.

        A cell whose analysed sea-ice fraction lies between one half and
        one is ice to Noah and the frozen column and open water for the
        rest of its area, 15 to 20 K warmer than a winter pack's air.  One
        column at the blended skin gives the whole cell one stability: the
        merged tip's Antarctic marginal pack sent the air 10 W/m2 where the
        reference's tiled composite sent 27, and with the ice column
        charged its own flux the same single column sent 40.  The leads
        run here as WRF's water surface layer would (xland 2, moisture
        availability one, the skin at the freezing point of sea water, the
        Charnock roughness and the friction velocity, Monin-Obukhov scale,
        saturation humidity and fluxes of this tile carried across calls in
        their own persistent planes), and the fluxes the atmosphere
        receives on a partial cell are the area composite of the two
        tiles, the friction velocity the stress-weighted composite; the
        ice tile keeps every other diagnostic (it is the larger tile by
        the threshold rule).  Cells outside the partial pack are untouched.
        """
        xp = batch.xp
        f = persistent.arrays
        partial = self._partial
        shape = batch.surface_shape
        lead = module.sfclay(
            batch.arrays["u"][0], batch.arrays["v"][0],
            batch.arrays["temperature"][0], batch.arrays["qv"][0],
            batch.arrays["p_full"][0], dz[0], batch.arrays["p_half"][0],
            xp.full(shape, xp.float32(frozen_surface.SEA_ICE_BOTTOM_K), dtype=xp.float32),
            f["lead_znt"], f["pblh"],
            xp.ones(shape, dtype=xp.float32),
            xp.full(shape, xp.float32(2.0), dtype=xp.float32),
            option=self.options.sfclay_option,
            qsfc=f["lead_qsfc"], zol=f["lead_zol"], ust=f["lead_ust"], mol=f["lead_mol"],
            hfx=f["lead_hfx"], qfx=f["lead_qfx"],
            lakemask=lakemask, dx=self.options.dx_m,
            iz0tlnd=self.options.sfclay_iz0tlnd, vegfra=vegfra,
            isftcflx=3 if self.options.sfclay_ocean_roughness == "coare35" else 0,
        )
        # The lead tile's own state and the composite it makes are written
        # ON THE PARTIAL COLUMNS ONLY: a tile that does not exist on a
        # column writes nothing there.  The kernel runs on the whole batch
        # (column-local, so the partial columns' values are the same
        # whichever batch carries them), and outside the pack its output
        # was a value nothing reads -- but it was written, and an
        # identity composite (1 x hfx + 0 x lead, sqrt(ust^2)) is not the
        # identity in floating point.  MEASURED 2026-09-07, the ten-step
        # T255 gate: the nine lead planes differed between one band and
        # eight on exactly the columns outside the pack.
        for name in ("znt", "ust", "mol", "zol", "qsfc", "hfx", "qfx", "chs2", "cqs2"):
            f["lead_" + name][...] = xp.where(
                partial, xp.asarray(getattr(lead, name), dtype=xp.float32),
                f["lead_" + name])
        open_water = xp.where(
            partial,
            xp.float32(1.0) - xp.clip(
                xp.asarray(batch.surface.sea_ice_fraction, dtype=xp.float32),
                xp.float32(0.0), xp.float32(1.0)),
            xp.float32(0.0),
        )
        ice = xp.float32(1.0) - open_water
        f["hfx"][...] = xp.where(partial, ice * f["hfx"] + open_water * f["lead_hfx"], f["hfx"])
        f["qfx"][...] = xp.where(partial, ice * f["qfx"] + open_water * f["lead_qfx"], f["qfx"])
        f["ust"][...] = xp.where(
            partial,
            xp.sqrt(ice * f["ust"] * f["ust"] + open_water * f["lead_ust"] * f["lead_ust"]),
            f["ust"])
        persistent.metadata["lead_tile_calls"] = int(persistent.metadata.get("lead_tile_calls", 0)) + 1

    def _screen_level_step(self, batch, persistent) -> bool:
        """WRF's SFCDIAGS on the land columns, after the land surface.

        The surface layer diagnoses T2/TH2/Q2 from the skin as it stood
        BEFORE the land surface integrates it, by its own bulk profile
        (sfclay.cu th2 = thgb + (thx - thgb) psit2 / psit).  WRF never
        publishes that value on a Noah column: surface_driver calls
        SFCDIAGS after the LSM and before the PBL (module_surface_driver.F:
        2983-3000; module_sf_sfcdiags.F:45-72) and overwrites the three
        fields from the LSM's own skin and fluxes,

            rho = PSFC / (R_d TSK)
            T2  = TSK  - HFX / (rho c_p CHS2)     (TSK if CHS2 < 1e-5)
            Q2  = QSFC - QFX / (rho CQS2)         (QSFC if CQS2 < 1e-5)
            TH2 = T2 (P0 / PSFC)^(R_d/c_p)

        with CHS2 = CQS2 on every ordinary land column Noah integrated
        (module_sf_noahdrv.F:1275).  The regional driver carries the same
        transcription (arwen_global.core.physics PhysicsDriver._refresh_surface_
        diagnostics); the bridge published the surface layer's value
        instead, a 2 m temperature no WRF configuration produces, which
        sat +2.70 K above SFCDIAGS's over CONUS land at 18Z on the T255
        control (area mean of 4,769 cells, rmse 2.91 K; -0.64 K at night),
        the same arrays read both ways.

        Runs on every call once Noah has integrated at least once: on the
        calls where Noah is not due the held Noah fluxes and the held skin
        are the ones YSU is about to read (_hold_land_fluxes), so the
        published 2 m value describes the same surface the PBL is forced
        with.  Two documented divergences.  The regional driver's: a Q2
        the flux inversion drives out of the physical range (downward
        moisture flux over very cold snow; WRF's own remedy is commented
        out at module_sf_noahdrv.F:1276-1282) publishes the lowest level's
        vapor instead of a negative mixing ratio, and only there.  And the
        water columns: WRF's surface_driver calls SFCDIAGS on the whole
        tile, water included (module_surface_driver.F:2994-2998, with the
        surface layer's own CHS2 there), where this bridge keeps the surface
        layer's T2/TH2/Q2.  The two forms differ by the cpm/cp factor in
        the flux and the theta-to-temperature conversion of the skin:
        measured on the T255 control at 18Z, +0.009 K mean and 0.033 K rmse
        over water; the largest differences (2.5 K, 238 cells of 195,153)
        sit on high-altitude lake cells whose skin the cold start holds at
        the analysis water temperature, a statics matter.  The kernel-side
        mixing ratios are converted to the model's specific humidity on the
        way out exactly as the surface layer's q2 is.
        """
        if persistent.metadata.get("last_land_time_s") is None:
            return False   # Noah has never integrated; the skin is the analysis's.
        if self.options.land_surface == "noahmp":
            return True    # Noah-MP post-LSM diagnostics already own land t2/q2/th2.
        f = persistent.arrays
        if not all(name in f for name in DIAGNOSTIC_SFCLAY_FIELDS):
            return False   # a surface layer without screen fields leaves none behind
        from gpuwm.core import constants as c

        xp = batch.xp
        one = xp.float32(1.0)
        land = self._xland(batch) < xp.float32(1.5)
        tsk = batch.surface.temperature_k
        psfc = batch.arrays["p_half"][0]
        hfx, qfx = f["hfx"], f["qfx"]
        if self._frozen_count:
            # The ice tile's own skin and fluxes on sea ice (the state's
            # skin is the blend the radiation sees); the leads' 2 m values
            # are composited in below on a partial pack.
            frozen = self._frozen_columns(batch, persistent)
            seaice = frozen & frozen_water_columns(batch.surface.sea_ice_fraction, xp)
            tsk = xp.where(seaice, xp.asarray(batch.surface.soil_temperature_k[0], dtype=xp.float32), tsk)
            hfx = xp.where(frozen, f["ice_hfx"], hfx)
            qfx = xp.where(frozen, f["ice_qfx"], qfx)
        rho = psfc / (xp.float32(c.RD) * tsk)
        cqs2 = f["cqs2"]
        active = cqs2 >= xp.float32(1.0e-5)
        safe = xp.where(active, cqs2, one)
        t2 = xp.where(
            active, tsk - hfx / (rho * xp.float32(c.CP) * safe), tsk
        )
        q_mix = xp.where(active, f["qsfc"] - qfx / (rho * safe), f["qsfc"])
        if self._partial_count:
            partial = self._partial
            fraction = xp.clip(xp.asarray(batch.surface.sea_ice_fraction, dtype=xp.float32),
                               xp.float32(0.0), xp.float32(1.0))
            water_k = xp.float32(frozen_surface.SEA_ICE_BOTTOM_K)
            rho_lead = psfc / (xp.float32(c.RD) * water_k)
            lead_active = f["lead_cqs2"] >= xp.float32(1.0e-5)
            lead_safe = xp.where(lead_active, f["lead_cqs2"], one)
            t2_lead = xp.where(
                lead_active, water_k - f["lead_hfx"] / (rho_lead * xp.float32(c.CP) * lead_safe), water_k
            )
            q_lead = xp.where(lead_active, f["lead_qsfc"] - f["lead_qfx"] / (rho_lead * lead_safe), f["lead_qsfc"])
            t2 = xp.where(partial, fraction * t2 + (one - fraction) * t2_lead, t2)
            q_mix = xp.where(partial, fraction * q_mix + (one - fraction) * q_lead, q_mix)
        representable = q_mix > xp.float32(0.0)
        # batch.arrays["qv"] is the kernel-side mixing ratio (native_batch);
        # both branches leave here as the model's specific humidity.
        qv_lowest = batch.arrays["qv"][0]
        q2 = xp.where(
            representable, q_mix / (one + q_mix), qv_lowest / (one + qv_lowest)
        )
        th2 = t2 * xp.power(xp.float32(c.P0) / psfc, xp.float32(c.RCP))
        f["t2"][...] = xp.where(land, xp.asarray(t2, dtype=xp.float32), f["t2"])
        f["th2"][...] = xp.where(land, xp.asarray(th2, dtype=xp.float32), f["th2"])
        f["q2"][...] = xp.where(land, xp.asarray(q2, dtype=xp.float32), f["q2"])
        return True

    def _frozen_surface_step(self, batch, persistent, elapsed) -> None:
        """Heat conduction column of the columns Noah skipped as frozen.

        Sea ice and land ice (frozen_surface.py) get one implicit step of
        the four-node column that lives in their soil-temperature layers,
        on the land cadence: the radiation planes the suite holds, the
        surface layer's fluxes of this call corrected to the ice skin's
        own by the surface layer's exchange coefficient (rho c_p C_h and
        rho m C_h from this call's chs, implicit in the new skin; the
        open water of a partial pack keeps what it exchanged with the
        air), conduction through the snow and the ice under it (each
        node takes the medium at its depth) to the freezing point of sea
        water at the analysed ice bottom or to the deep-soil climatology
        at 8 m through firn, capped at the melting point.  The skin the
        surface state carries is the column's top node, blended with open
        water at the freezing point by the analysed fraction on sea ice,
        and the albedo and emissivity the radiation sees are WRF's
        fractional blend of the sea-ice values (0.65, 0.98) with open
        water (0.08, 0.98); the column itself absorbs with the ice's own.
        The surface layer's saturation humidity on those columns is
        refreshed to the value over ice at the blended skin, in both the
        live and the held copy the land columns hand YSU.  A run without
        frozen columns never enters the arithmetic.
        """
        if not self._frozen_count:
            return
        xp = batch.xp
        f = persistent.arrays
        surface = batch.surface
        frozen = self._frozen_columns(batch, persistent)
        seaice = frozen & frozen_water_columns(surface.sea_ice_fraction, xp)
        layers = xp.asarray(surface.soil_temperature_k, dtype=xp.float32)
        dz = xp.where(
            seaice[None],
            frozen_surface.sea_ice_layer_thickness(
                surface.sea_ice_thickness_m, f["noah_snowh"], xp
            ),
            frozen_surface.land_ice_layer_thickness(surface.temperature_k, xp),
        )
        bottom = xp.where(
            seaice, xp.float32(frozen_surface.SEA_ICE_BOTTOM_K),
            xp.asarray(surface.deep_soil_temperature_k, dtype=xp.float32),
        )
        firn = xp.float32(
            (frozen_surface.LAND_ICE_BOTTOM_DEPTH_M - sum(frozen_surface.LAND_ICE_LAYER_THICKNESS_M))
            / frozen_surface.ICE_CONDUCTIVITY_W_M_K
        )
        extra = xp.where(seaice, xp.float32(0.0), firn)
        # The ice's own optical surface: WRF's sea-ice albedo and the
        # emissivity SFLX_SEAICE sets on the pack; on a land-ice column the
        # statics' maximum snow albedo when snow-covered, else its class
        # value, with the class emissivity.
        ice_albedo = xp.where(
            seaice, xp.float32(frozen_surface.SEA_ICE_ALBEDO),
            xp.where(
                f["noah_snow"] >= xp.float32(frozen_surface.SNOW_COVERED_KG_M2),
                xp.asarray(surface.snow_albedo, dtype=xp.float32),
                xp.asarray(surface.background_albedo, dtype=xp.float32),
            ),
        )
        ice_emissivity = xp.where(
            seaice, xp.float32(frozen_surface.SEA_ICE_EMISSIVITY),
            xp.asarray(surface.emissivity, dtype=xp.float32),
        )
        # The surface layer evaluated this call's ice-tile fluxes at the
        # column's own skin (the state's skin is the blend, for the
        # radiation and the 2 m diagnostic); its exchange coefficient is
        # the slope that makes the step's own change of the skin implicit.
        from gpuwm.core import constants as c

        psfc = batch.arrays["p_half"][0]
        skin_seen = xp.asarray(layers[0], dtype=xp.float32)
        rho = xp.asarray(psfc, dtype=xp.float32) / (xp.float32(c.RD) * skin_seen)
        exner = xp.power(xp.float32(c.P0) / xp.asarray(psfc, dtype=xp.float32), xp.float32(c.RCP))
        chs = xp.asarray(f["chs"], dtype=xp.float32)
        exchange_heat = rho * xp.float32(c.CP) * chs * exner
        ice_heat = f["ice_hfx"]
        if corrections.enabled("ice_lake_heat"):
            # The surface layer's flux is one of potential temperature; the ice loses the energy the air gains.
            energy = pbl_budget.surface_exner(xp, psfc)
            exchange_heat, ice_heat = exchange_heat * energy, ice_heat * energy
        exchange_moisture = rho * xp.float32(self._ice_moisture_availability(persistent)) * chs
        column = frozen_surface.column_step(
            layers=layers, dz=dz, snow_depth_m=f["noah_snowh"], bottom_k=bottom,
            bottom_extra_resistance=extra, swdown=f["swdown"], albedo=ice_albedo,
            glw=f["glw"], emissivity=ice_emissivity, hfx=ice_heat, qfx=f["ice_qfx"],
            dt_s=elapsed, xp=xp,
            exchange_heat_w_m2_k=exchange_heat, exchange_moisture_kg_m2_s=exchange_moisture,
            skin_reference_k=skin_seen, psfc_pa=psfc,
        )
        surface.soil_temperature_k[...] = xp.where(frozen[None], column, surface.soil_temperature_k)
        f["noah_tslb"][...] = xp.where(frozen[None], column, f["noah_tslb"])
        skin = xp.where(
            seaice,
            frozen_surface.blended_surface_temperature(column[0], surface.sea_ice_fraction, xp),
            column[0],
        )
        surface.temperature_k[...] = xp.where(frozen, skin, surface.temperature_k)
        # What the radiation sees: on a partial pack WRF's fractional blend
        # of the ice surface with open water; elsewhere the ice's own.
        albedo = xp.where(
            seaice, frozen_surface.composite_albedo(ice_albedo, surface.sea_ice_fraction, xp),
            ice_albedo,
        )
        emissivity = xp.where(
            seaice, frozen_surface.composite_emissivity(ice_emissivity, surface.sea_ice_fraction, xp),
            ice_emissivity,
        )
        surface.albedo[...] = xp.where(frozen, albedo, surface.albedo)
        surface.emissivity[...] = xp.where(frozen, emissivity, surface.emissivity)
        # The ice tile's saturation humidity at its own skin (the leads
        # carry theirs in the lead tile's plane).
        qsat = frozen_surface.saturation_specific_humidity_over_ice(
            column[0], batch.arrays["p_half"][0], xp
        )
        for name in ("qsfc", "noah_qsfc"):
            f[name][...] = xp.where(frozen, qsat, f[name])
        persistent.metadata["frozen_surface_calls"] = int(
            persistent.metadata.get("frozen_surface_calls", 0)
        ) + 1

    def _lake_surface_step(self, batch, persistent, elapsed) -> None:
        """The skin of an inland lake follows its own surface energy budget.

        Open water has no ocean or lake model: Noah skips it and the surface
        layer reads its skin as the water temperature.  On the ocean the
        skin is held at the analysis SST for the run, the usual
        medium-range choice for a sea surface the analysis observes.  An
        inland lake (statics.lake_columns, WRF's LAKEMASK rule) is not that
        surface: the analysis's lake temperature is weakly observed, and
        held, a lake the analysis carries too warm evaporates at that rate
        for the whole forecast.  GDAS carried Lake Tana (11.9 N, 37.5 E) at
        304.8 to 305.1 K at all eight cycles of 2026-09-29 and 2026-09-30,
        9.2 K above the 2 m air over it; held for a 240 h T255 forecast,
        the column evaporated about 22 kg/m2 a day (published estimates of
        the lake's open-water evaporation are about 4 to 5 mm a day) and
        pulled its surface reservoir toward the refusal "native physics
        water closure exceeds the explicit surface reservoir", about 23
        days out.

        So a lake column integrates its skin on the land cadence from the
        energy it exchanges, with the heat capacity the state already
        carries for water (4e7 J/m2/K, a 10 m mixed layer, blended with the
        column's land share as everywhere else): the shortwave the water
        absorbs (``swdown`` and the surface albedo the radiation saw, as
        Noah and the frozen-surface step take it), the downward longwave
        it absorbs less its own emission, and this call's surface-layer
        sensible and latent fluxes (``hfx``, and ``qfx`` times the latent
        heat of vaporization: the evaporation the PBL books against the
        surface reservoir).  The step is explicit: the skin's flux
        sensitivity is of order 100 W/m2/K, which over a 2e7 J/m2/K
        capacity and a 300 s land interval moves the skin by 0.0015 of its
        own departure per step.  A lake is not cooled below freshwater
        freezing (273.15 K) by this step: there is no lake ice here, and a
        lake the analysis covers with ice is a frozen column, not this
        one.  Nothing else changes: the surface layer reads the new skin
        as the lake's water temperature on the next call, and the ocean,
        land and frozen columns are untouched.
        """
        lake = self._lake_columns(batch)
        if not self._lake_count:
            return
        xp = batch.xp
        f = persistent.arrays
        surface = batch.surface
        skin = xp.asarray(surface.temperature_k, dtype=xp.float32)
        emissivity = xp.asarray(surface.emissivity, dtype=xp.float32)
        albedo = xp.asarray(surface.albedo, dtype=xp.float32)
        heat = f["hfx"]
        if corrections.enabled("ice_lake_heat"):
            heat = heat * pbl_budget.surface_exner(xp, batch.arrays["p_half"][0])
        net = (
            f["swdown"] * (xp.float32(1.0) - albedo)
            + emissivity * f["glw"]
            - emissivity * xp.float32(STEFAN_BOLTZMANN) * skin ** 4
            - heat
            - xp.float32(LATENT_HEAT_VAPORIZATION) * f["qfx"]
        )
        capacity = xp.asarray(surface.heat_capacity_j_m2_k, dtype=xp.float32)
        stepped = skin + xp.float32(elapsed) * net / capacity
        stepped = xp.maximum(
            stepped, xp.minimum(skin, xp.float32(LAKE_FREEZING_K))
        )
        surface.temperature_k[...] = xp.where(lake, stepped, surface.temperature_k)
        persistent.metadata["lake_surface_calls"] = int(
            persistent.metadata.get("lake_surface_calls", 0)
        ) + 1

    def _scheme_heat_flux(self, batch, persistent, *, diffuses_temperature: bool):
        """The heat flux the boundary-layer scheme gets, of its own kind (pbl_budget)."""
        flux = persistent.arrays["hfx"]
        if not corrections.enabled("land_heat"):
            return flux
        xp = batch.xp
        if persistent.metadata.get("last_land_time_s") is None:
            land_model = xp.zeros(flux.shape, dtype=bool)  # the land model has not run: every flux is the surface layer's
        else:
            land_model = (self._xland(batch) < xp.float32(1.5)) & ~self._frozen_columns(batch, persistent)
        return pbl_budget.heat_flux(
            xp, flux, surface_pressure_pa=batch.arrays["p_half"][0], land_model=land_model,
            diffuses_temperature=diffuses_temperature)

    def _satmedmf_pbl(self, batch, persistent, dz, hfx):
        """Run GFS SA-TKE-EDMF PBL on device columns (fast FP32 GPU port by default)."""
        xp = batch.xp
        f = persistent.arrays
        qfx = f["qfx"]
        if corrections.enabled("edmf_air_density"):
            # Both forms divide by p / (R_d T) and lay the flux into a layer of dp / g: the air's own density has T_v.
            moist = batch.arrays["virtual_temperature"][0] / batch.arrays["temperature"][0]
            hfx, qfx = hfx * moist, qfx * moist
        nz, nlat, nlon = batch.shape
        if "tke_edmf" not in f or tuple(f["tke_edmf"].shape) != (nz, nlat, nlon):
            f["tke_edmf"] = xp.full((nz, nlat, nlon), xp.float32(0.01), dtype=xp.float32)
        use_fp32 = (
            self.options.pbl in {"satmedmf", "satmedmf_fp32"}
            and batch.arrays["u"].dtype == xp.float32
            and xp.__name__ == "cupy"
        )
        if use_fp32:
            from arwen_global.physics.satmedmf_fp32 import run_satmedmf_fp32
            out, tke_new = run_satmedmf_fp32(
                batch.arrays["u"], batch.arrays["v"], batch.arrays["theta"],
                batch.arrays["qv"], batch.arrays["qc"], batch.arrays["qr"], batch.arrays["qi"],
                batch.arrays["p_full"], batch.arrays["p_half"], batch.arrays["exner"], dz,
                f["rad_rthratensw"], f["rad_rthratenlw"], f["tke_edmf"],
                f["znt"], batch.surface.vegetation_fraction, self._xland(batch),
                f["br"], batch.surface.temperature_k, hfx, qfx,
                f["ust"], f["wspd"], f["u10"], f["v10"], f["fm"], f["fh"],
                dx_m=float(self.options.dx_m),
                dt_s=float(batch.dt_s),
                tridi_fp64=True,
            )
            f["tke_edmf"] = tke_new
            return out
        import gpuwm.core.satmedmf as satmedmf
        n = nlat * nlon
        dt = float(batch.dt_s)
        # PACKED, LAUNCHED AND UNPACKED ONE COLUMN CHUNK AT A TIME.  The
        # engine's column takes float64 column-major inputs and returns
        # float64 outputs, and until 2026-11-28 the whole grid was converted
        # and its outputs allocated before the engine chunked anything (the
        # twelve inputs with q's five tracers, their temporaries, the ten
        # outputs and the rate recovery's), for arithmetic that is column by
        # column.  MEASURED 2026-11-28, the GDAS 2026-11-20 00Z tempo_edmf
        # days at 6 h, one band: the pool's live peak fell from 6,645,695,488
        # to 6,240,379,904 bytes at T127 L40 (RTX 4090) and from
        # 14,270,379,520 to 12,406,361,600 at T255 L40 (RTX 5070 Ti, 2.576
        # to 2.279 s a step), every checkpoint array byte-identical.  Every word below is
        # an elementwise function of its own column, or (zi) a scan along
        # that column alone, and the engine's columns are independent
        # (gpuwm.core.satmedmf: its launch width already follows the card),
        # so a chunk computes exactly the words the whole grid did.  The
        # chunk holds SATMEDMF_CHUNK_POINT_LEVELS point-levels whatever nlev
        # is: 32,768 columns at 40 levels, the width the whole-grid form
        # handed the engine.
        chunk = max(1, SATMEDMF_CHUNK_POINT_LEVELS // nz)
        tke = f["tke_edmf"].reshape(nz, n)
        flat = lambda a, rows=nz: a.reshape(rows, n)
        names = ("u", "v", "theta", "qv", "qc", "qr", "qi", "p_full", "exner")
        levelled = {name: flat(batch.arrays[name]) for name in names}
        levelled["dz"] = flat(dz)
        levelled["sw"] = flat(f["rad_rthratensw"])
        levelled["lw"] = flat(f["rad_rthratenlw"])
        p_half = flat(batch.arrays["p_half"], nz + 1)
        planes = {
            "znt": f["znt"], "vegfra": batch.surface.vegetation_fraction,
            "xland": self._xland(batch), "br": f["br"],
            "tsk": batch.surface.temperature_k, "hfx": hfx,
            "qfx": qfx, "ust": f["ust"], "wspd": f["wspd"],
            "u10": f["u10"], "v10": f["v10"], "fm": f["fm"], "fh": f["fh"],
        }
        planes = {name: plane.reshape(n) for name, plane in planes.items()}
        rates = {
            name: xp.empty((nz, nlat, nlon), dtype=xp.float32)
            for name in ("du", "dv", "dtheta", "dqv", "dqc", "dqi")
        }
        tke_new = xp.empty((nz, nlat, nlon), dtype=xp.float32)
        hpbl = xp.empty(n, dtype=xp.float32)
        kpbl = xp.empty(n, dtype=xp.int32)
        for i0 in range(0, n, chunk):
            i1 = min(n, i0 + chunk)
            nc = i1 - i0
            col = lambda a: xp.asfortranarray(xp.asarray(a[:, i0:i1], dtype=xp.float64).T)
            surf = lambda name: xp.asarray(planes[name][i0:i1], dtype=xp.float64)
            rv = col(levelled["qv"])
            denom = 1.0 + rv
            q = xp.empty((nc, nz, 5), dtype=xp.float64, order="F")
            q[:, :, 0] = rv / denom
            del rv
            q[:, :, 1] = col(levelled["qc"]) / denom
            q[:, :, 2] = col(levelled["qr"]) / denom
            q[:, :, 3] = col(levelled["qi"]) / denom
            del denom
            q[:, :, 4] = xp.maximum(col(tke), 1.0e-6)
            p = col(levelled["p_full"])
            pi = col(p_half)
            exner = col(levelled["exner"])
            psk = (pi[:, 0] / 100000.0) ** (DRY_AIR_GAS_CONSTANT / DRY_AIR_CP)
            zi = xp.zeros((nc, nz + 1), dtype=xp.float64, order="F")
            zi[:, 1:] = xp.cumsum(col(levelled["dz"]), axis=1)
            zm = 0.5 * (zi[:, :-1] + zi[:, 1:])
            t_k = col(levelled["theta"]) * exner
            rho0 = p[:, 0] / (DRY_AIR_GAS_CONSTANT * xp.maximum(t_k[:, 0], 100.0))
            rough = surf("znt")
            green = surf("vegfra") * 0.01
            rough_fraction = xp.clip((rough - 0.1) / 0.9, 0.0, 1.0)
            zvfun = xp.sqrt(rough_fraction * xp.maximum(green, 0.1))
            zvfun = xp.where(surf("xland") < 1.5, zvfun, 0.0)
            sfc = xp.empty((nc, 16), dtype=xp.float64, order="F")
            sfc[:, 0] = psk
            sfc[:, 1] = surf("br")
            sfc[:, 2] = 100.0 * rough
            sfc[:, 3] = surf("tsk")
            sfc[:, 4] = surf("hfx") / (rho0 * 1004.6)
            sfc[:, 5] = surf("qfx") / rho0
            sfc[:, 6] = surf("ust") ** 2
            sfc[:, 7] = surf("wspd")
            sfc[:, 8] = surf("u10")
            sfc[:, 9] = surf("v10")
            sfc[:, 10] = surf("fm")
            sfc[:, 11] = surf("fh")
            sfc[:, 12] = 1.0
            sfc[:, 13] = float(self.options.dx_m) ** 2
            sfc[:, 14] = zvfun
            sfc[:, 15] = green
            inputs = {
                "u": col(levelled["u"]),
                "v": col(levelled["v"]),
                "t": t_k,
                "q": q,
                "swh": col(levelled["sw"]) * exner,
                "hlw": col(levelled["lw"]) * exner,
                "prsi": pi,
                "prsl": p,
                "prslk": exner,
                "phii": zi * GRAVITY_M_S2,
                "phil": zm * GRAVITY_M_S2,
                "sfc": sfc,
            }
            del zi, zm
            raw = satmedmf.run_device(inputs, dt=dt)
            part = satmedmf.recover_physics_rates(inputs, raw, (nz, nc), dt)
            del inputs
            for name, rate in rates.items():
                flat(rate)[:, i0:i1] = part[name]
            flat(tke_new)[:, i0:i1] = xp.clip(
                tke[:, i0:i1] + xp.float32(dt) * part["dtke_edmf"],
                xp.float32(1.0e-6), xp.float32(50.0),
            )
            hpbl[i0:i1] = raw["hpbl"]
            kpbl[i0:i1] = raw["kpbl"]
            del raw, part
        # gpuwm 3.0.8 holds the launch workspace between calls; given back here, as the
        # candidate does for every engine member of the suite (release_engine_workspace).
        release_engine_workspace(satmedmf)
        f["tke_edmf"] = tke_new
        return {
            **rates,
            "hpbl": hpbl.reshape(nlat, nlon),
            # The scheme's own PBL-top level, for the GSL drag only.  It is
            # NOT "kpbl": the cumulus inputs read "kpbl" when a PBL scheme
            # returns it and rebuild it from pblh otherwise, and 0.4.0's
            # satmedmf_fp64 + Grell-Freitas / New Tiedtke runs rebuild it, so
            # under that name this plane would have moved their arithmetic.
            "satmedmf_kpbl": kpbl.reshape(nlat, nlon),
        }

    def _pbl_step(self, batch, persistent):
        f = persistent.arrays
        dz = self._dz(batch)
        edmf = self.options.pbl in {"satmedmf", "satmedmf_fp32", "satmedmf_fp64"}
        hfx = self._scheme_heat_flux(batch, persistent, diffuses_temperature=edmf)
        if edmf:
            out = self._satmedmf_pbl(batch, persistent, dz, hfx)
        else:
            module = self._module("arwen_global.core.ysu")
            out = module.launch_ysu(
                batch.arrays["u"], batch.arrays["v"], batch.arrays["theta"],
                batch.arrays["qv"], batch.arrays["qc"], batch.arrays["qi"],
                batch.arrays["p_full"], batch.arrays["p_half"],
                batch.arrays["exner"], dz,
                rthraten=f["rad_rthratenlw"] + f["rad_rthratensw"],
                psfc=batch.arrays["p_half"][0], znt=f["znt"], ust=f["ust"],
                hfx=hfx, qfx=f["qfx"], wspd=f["wspd"], br=f["br"],
                psim=f["fm"], psih=f["fh"],
                xland=self._xland(batch),
                u10=f["u10"], v10=f["v10"], dt=batch.dt_s,
                ysu_topdown_pblmix=self.options.ysu_topdown_pblmix,
                free_atmosphere_mixing_length=(
                    self.options.ysu_free_atmosphere_mixing_length),
            )
        if corrections.enabled("pbl_water"):
            pbl_budget.column_water_rates(
                batch.xp, batch.arrays, out, batch.dry_fraction, batch.dt_s, contents=edmf)
        if self.options.orographic_drag_enabled:
            # WRF's PBL driver adds gwd_opt's drag to RUBLTEN/RVBLTEN after
            # the PBL scheme, from the same column state the PBL scheme read
            # (module_pbl_driver.F:2129-2185), so it is added here, before
            # either rate is applied.
            if self.options.orographic_drag == "gsl":
                from .orographic_drag import apply_gsl_orographic_drag
                from gpuwm.core.terrain_drag import launch_gwdo_gsl
                with profiler_of(self).section("orographic_drag"):
                    apply_gsl_orographic_drag(
                        self.orographic_statistics, batch, out,
                        launch=launch_gwdo_gsl,
                        dz=dz, dx_m=self.options.dx_m,
                        metadata=persistent.metadata,
                        xland=self._xland(batch),
                        br=f["br"],
                        pblh=out.get("hpbl", f["pblh"]),
                    )
            else:
                from .orographic_drag import apply_orographic_drag

                with profiler_of(self).section("orographic_drag"):
                    apply_orographic_drag(
                        self.orographic_statistics, batch, out,
                        launch=self._module(
                            "arwen_global.core.terrain_drag").launch_gwdo,
                        dz=dz, dx_m=self.options.dx_m,
                        metadata=persistent.metadata)
        if self.options.nonorographic_gwd_enabled:
            from .nonorographic_gwd import apply_nonorographic_gwd

            with profiler_of(self).section("nonorographic_gwd"):
                apply_nonorographic_gwd(
                    batch, out, dz=dz,
                    launch_flux_pa=self.options.nogwd_launch_flux_pa,
                    launch_pa=self.options.nogwd_launch_pa,
                    cstar_scale=self.options.nogwd_cstar,
                    heat_booking=self.options.nogwd_heat_booking,
                    lat_profile=self.options.nogwd_lat_profile,
                    latitude_deg=batch.arrays.get("latitude_deg"),
                    metadata=persistent.metadata)
        step = batch.xp.float32(batch.dt_s)
        column_before = self._water_before(batch)
        track_subgrid = (
            self.options.microphysics == "tempo"
            and float(getattr(self.options, "tempo_subgrid_cloud_s", 0.0)) > 0.0
        )
        if track_subgrid:
            xp = batch.xp
            self._tempo_detr_qc = xp.maximum(step * out["dqc"], xp.float32(0.0))
            self._tempo_detr_qi = xp.maximum(step * out["dqi"], xp.float32(0.0))
        else:
            self._tempo_detr_qc = None
            self._tempo_detr_qi = None
        for target, source in (
            ("u", "du"), ("v", "dv"), ("theta", "dtheta"),
            ("qv", "dqv"), ("qc", "dqc"), ("qi", "dqi"),
        ):
            batch.arrays[target] += step * out[source]
        # YSU's vapor bottom boundary injects the surface moisture flux into
        # the column (ysu.cu:617: rhs[0] = qv0 + qf*G/delp[0]*dt2); its
        # interior mixing conserves column water, so the applied tendencies'
        # column integral is the water that crossed the surface.  Booking it
        # against the reservoir pairs the atmosphere's gain with a surface
        # debit (and dew, qfx < 0, with a credit).  Unbooked, this flux was
        # the residual floor beneath the precipitation double-entry: measured
        # 1.5869e-3 kg/m2 per 30 s half-call at 125 W/m2 latent -- above the
        # physics_water_repair_max_step_kg_m2 limit of 5e-4 on essentially
        # every moist column (2026-08-31).  The amount is the column change
        # MEASURED in the model's metric (native_batch
        # atmospheric_water_kg_m2), not the kernel's tendency integral in
        # mixing-ratio units: the two differ by O(q) and only the measured
        # one is what the dycore's ledger will see (audit 2026-09-01 NB-3).
        self._credit_reservoir(
            batch, column_before - self._water_after(batch)
        )
        for target, source in (
            ("pblh", "hpbl"), ("u10", "u10"), ("v10", "v10"),
        ):
            if source in out:
                f[target][...] = out[source]
        return out

    @staticmethod
    def _credit_reservoir(batch, amount_kg_m2):
        """Move ``amount_kg_m2`` (float64 plane) into the surface reservoir."""
        reservoir = batch.surface.water_kg_m2
        reservoir += batch.xp.asarray(amount_kg_m2, dtype=reservoir.dtype)

    def _cumulus_inputs(self, batch, persistent, entry, pbl_out):
        """The column state arwen_global.core.gf reads, in the regional driver's shape.

        The kernel takes exactly what WRF's cu_gf_driver takes: the current
        column (``t``/``q``), the forcing it is about to receive from the
        other tendencies (RTHRATEN and RTHBLTEN/RQVBLTEN, from which it
        forms the forced state tn = t + dt*(rad + pbl)*pi), the vertical
        velocity, terrain height, the PBL top index, surface fluxes and
        the land flag.  This runtime applies tendencies sequentially, so
        the batch at this point already holds t + dt*(rad + pbl); handing
        the kernel the ENTRY state plus the two held rates reproduces
        WRF's construction exactly (tn equals the batch's current state)
        and the rates it returns are then integrated into that current
        state, which is the same end state WRF's simultaneous application
        reaches.  The advective lanes (RTHFTEN/RQVFTEN) are the dynamics'
        own theta and vapor tendencies over the last dynamics interval,
        measured by this runtime between its calls
        (_measure_dynamics_forcing) and held in the persistent namespace:
        WRF hands GF the RK stage-1 advective tendencies of the current
        step and MPAS-A its own; here the lane lags the dynamics by one
        interval (the previous step's), the same first-order reading.

        ``entry`` None (arwen-massflux-v1) hands the CURRENT column: that
        scheme triggers on the column as forced, and reads the same two
        rate lanes for its quasi-equilibrium closure.  The fields also
        carry the held PBL depth (``pblh``) and the state the exchange's
        omega (``omega_half``), which GF's seam ignores.
        """
        xp = batch.xp
        f = persistent.arrays
        scheme = self.options.cumulus_scheme
        omega = batch.arrays.get("omega_half")
        if omega is None:
            raise ValueError(
                f"cumulus={scheme!r} needs the exchange's omega_half_pa_s: the "
                "Grell-Freitas closure integrates omega directly (gf.cu "
                "omeg = -g rho w feeds the Brown vertical-velocity ensemble "
                "members and the moisture-convergence term mconv), New "
                "Tiedtke's trigger and closure read the resolved w "
                "(ntiedtke.cu cutypen and the CAPE adjustment) and "
                "arwen-massflux-v1's moisture-convergence closure integrates "
                "it too, so an exchange without it would run every column at "
                "w = 0 and silently remove those terms; "
                "dynamics._physics_exchange_with_closure supplies the field, "
                "or set cumulus='none'"
            )
        if entry is None:
            entry = {
                "temperature": batch.arrays["temperature"],
                "qv": batch.arrays["qv"],
            }
        p_full = batch.arrays["p_full"]
        p_half = batch.arrays["p_half"]
        dz = self._dz(batch)
        rho_full = xp.ascontiguousarray(
            p_full / (xp.float32(DRY_AIR_GAS_CONSTANT) * batch.arrays["virtual_temperature"])
        )
        # w on the half levels; arwen_global.core.gf averages the staggered field
        # to full levels and the kernel forms omeg = -g rho w back from it.
        rho_half = xp.empty_like(omega)
        rho_half[0] = rho_full[0]
        rho_half[-1] = rho_full[-1]
        rho_half[1:-1] = xp.float32(0.5) * (rho_full[:-1] + rho_full[1:])
        w_half = xp.ascontiguousarray(
            -omega / xp.maximum(rho_half * xp.float32(GRAVITY_M_S2), xp.float32(1.0e-12))
        )
        kpbl = pbl_out.get("kpbl")
        if kpbl is None:
            # YSU's own one-based index of the level holding the PBL top
            # (ysu.cu) when the launcher returns it; otherwise the same
            # definition rebuilt from the held pblh: the highest full level
            # whose height above ground lies below it, never below 1.
            height = xp.cumsum(dz, axis=0) - xp.float32(0.5) * dz
            kpbl = xp.maximum(
                xp.sum(height < f["pblh"][None], axis=0), 1
            )
        kpbl = xp.ascontiguousarray(xp.asarray(kpbl, dtype=xp.int32))
        atmosphere = {
            "u": batch.arrays["u"], "v": batch.arrays["v"],
            "temperature": entry["temperature"], "qv": entry["qv"],
            # Cloud condensate: New Tiedtke reads it (its cuinin plume
            # starts from the resolved qc/qi) and arwen-massflux-v1
            # entrains and loads it; Grell-Freitas does not read these
            # two keys.
            "qc": batch.arrays["qc"], "qi": batch.arrays["qi"],
            "pressure": p_full, "exner": batch.arrays["exner"],
            "rho": rho_full, "dz": dz, "p_interface": p_half,
        }
        # gf.cu decides land/water by xland > 1.5 (kernel line 2258); the
        # flag is binarised on the bridge's own >= 1.5 water threshold so
        # the columns GF treats as water are exactly the ones sfclay ran
        # its water branch on and Noah skipped (the _xland contract).
        xland = xp.ascontiguousarray(
            xp.where(
                self._xland(batch) >= xp.float32(1.5),
                xp.float32(2.0), xp.float32(1.0),
            )
        )
        fields = {
            "hfx": f["hfx"], "qfx": f["qfx"], "xland": xland, "kpbl": kpbl,
            "pblh": f["pblh"],
        }
        if "sas_hbot" in f:
            fields["sas_hbot"] = f["sas_hbot"]
            fields["sas_htop"] = f["sas_htop"]
        state = SimpleNamespace(
            p=p_full, w=w_half, ht=batch.arrays["terrain_height_m"],
            qi=batch.arrays["qi"], omega_half=omega,
        )
        driver = SimpleNamespace(
            rthratenlw=f["rad_rthratenlw"], rthratensw=f["rad_rthratensw"],
            gf_rthblten=xp.ascontiguousarray(pbl_out["dtheta"]),
            gf_rqvblten=xp.ascontiguousarray(pbl_out["dqv"]),
            gf_rthdynten=f[CUMULUS_DYNAMICS_THETA_LANE],
            gf_rqvdynten=f[CUMULUS_DYNAMICS_QV_LANE],
            # THE ONE PLACE THE TWO SCHEMES ARE FED DIFFERENTLY.  Both
            # adapters read the same optional per-column lane; the
            # Grell-Freitas slot keeps the scalar dx_m option (its measured
            # baselines and its bit-identity anchor were recorded with
            # it) and the New Tiedtke slot is handed each column's own
            # Gaussian spacing (_cumulus_dx_column).  New Tiedtke's deep
            # closure is scale-aware through scale_fac = f(log(dxref/dx))
            # (ntiedtke.cu nt_scale_factors reads dx[i] per column): on a
            # Gaussian grid the zonal spacing at 60 deg latitude is half
            # the equatorial value, so a scalar would hand a polar column
            # the equator's adjustment time.
            gf_dx_column=(
                self._cumulus_dx_column(batch) if scheme == "ntiedtke" else None
            ),
        )
        return atmosphere, fields, state, driver

    def _cumulus_dx_column(self, batch):
        """Each column's grid spacing sqrt(dx * dy), float32 (ny, nx).

        Built once per runtime from the batch's latitude plane (the grid
        never moves): dx is the zonal spacing R cos(lat) 2 pi / nlon of
        the column's ring, dy the ring's meridional extent -- half the
        distance to each neighbouring ring, and for the two polar rings
        the half-distance to the neighbour plus the reach to the pole.
        The geometric mean is what a scheme that asks for one grid
        length per column should see on an anisotropic cell.  A plane
        whose rows are not latitude rings, or a ring of zero zonal
        extent, is refused by name: the scale factors take log(dxref/dx)
        and a zero spacing would feed them an infinity.
        """
        if self._dx_column is not None:
            return self._dx_column
        xp = batch.xp
        lat = xp.asarray(batch.arrays["latitude_deg"], dtype=xp.float64)
        ny, nx = lat.shape
        rows = lat[:, :1]
        if ny < 2 or not bool(xp.all(xp.abs(lat - rows) < 1.0e-6)):
            raise ValueError(
                "the cumulus per-column spacing is defined on latitude "
                "rings (every column of a row at one latitude, rows "
                "ordered along the first axis) and the batch's latitude "
                "plane is not laid out that way; the native suite's grid "
                "is the Gaussian grid, so this is a malformed exchange"
            )
        lat_rad = xp.deg2rad(rows[:, 0])
        if bool(xp.any(xp.cos(lat_rad) < 1.0e-6)):
            raise ValueError(
                "a latitude ring of the exchange sits at a pole "
                "(|latitude| = 90 deg), where the zonal grid spacing is "
                "zero; the cumulus scale factors take log(dxref/dx) and "
                "would read an infinity there -- a Gaussian grid never "
                "carries a polar ring, so this is a malformed exchange"
            )
        gap = xp.abs(lat_rad[1:] - lat_rad[:-1])
        extent = xp.empty(ny, dtype=xp.float64)
        extent[1:-1] = 0.5 * (gap[:-1] + gap[1:])
        extent[0] = 0.5 * gap[0] + (0.5 * math.pi - float(abs(lat_rad[0])))
        extent[-1] = 0.5 * gap[-1] + (0.5 * math.pi - float(abs(lat_rad[-1])))
        dy = EARTH_RADIUS_M * extent
        dx = EARTH_RADIUS_M * xp.cos(lat_rad) * (2.0 * math.pi / nx)
        spacing = xp.sqrt(dx * dy)
        if not bool(xp.all(spacing > 0.0)):
            raise ValueError(
                "a latitude ring of the exchange has zero grid spacing "
                "(two rows at one latitude); the cumulus scale factors "
                "take log(dxref/dx) and would read an infinity there"
            )
        self._dx_column = xp.ascontiguousarray(
            xp.broadcast_to(spacing[:, None], (ny, nx)).astype(xp.float32)
        )
        return self._dx_column

    def _measure_dynamics_forcing(self, batch, persistent):
        """The dynamics' theta and vapor tendencies since the previous call.

        The runner splits every step as physics (half dt), dynamics (dt),
        physics (half dt), so the state this call enters differs from the
        state the previous call left by exactly what the dynamics (the
        spectral step, the diffusion, the mass fixer and the tracer
        transport) did in between, and the two calls of one step are the
        two sides of one dynamics interval.  When the batch's time_s has
        advanced past the held exit the lanes are (entry - exit) over the
        elapsed time, per level and column; when it has not (the first
        half of a step follows the second half of the previous one at the
        same time_s, with only the positivity repair and the water fixer
        between them) nothing ran that the cumulus schemes should read as
        advection and the lanes of the last interval stand.  The exit
        state and its time_s live in the persistent namespace beside the
        lanes, so a restart measures the same lane the continuous run
        did whatever the call cadence; before any exit is held (a cold
        start) the zero lanes stand.
        """
        held_time = persistent.metadata.get(CUMULUS_EXIT_TIME_KEY)
        if held_time is None:
            return
        elapsed = float(batch.time_s) - float(held_time)
        if elapsed <= 0.0:
            return
        xp = batch.xp
        f = persistent.arrays
        inverse = xp.float32(1.0 / elapsed)
        for lane, name, held in (
            (CUMULUS_DYNAMICS_THETA_LANE, "theta", CUMULUS_EXIT_THETA),
            (CUMULUS_DYNAMICS_QV_LANE, "qv", CUMULUS_EXIT_QV),
        ):
            xp.subtract(batch.arrays[name], f[held], out=f[lane])
            f[lane] *= inverse

    def _hold_exit_state(self, batch, persistent):
        """Keep this call's final theta and vapor with its time_s."""
        f = persistent.arrays
        f[CUMULUS_EXIT_THETA][...] = batch.arrays["theta"]
        f[CUMULUS_EXIT_QV][...] = batch.arrays["qv"]
        persistent.metadata[CUMULUS_EXIT_TIME_KEY] = float(batch.time_s)

    def _cumulus_step(self, batch, persistent, cfg, entry, pbl_out):
        """One cumulus call: rates into the column, rain into the books.

        Grell-Freitas (``cumulus="gf"``), New Tiedtke
        (``cumulus="ntiedtke"``) and arwen-massflux-v1 (``cumulus="own"``)
        share this step: the same column state and forcing lanes go in
        (_cumulus_inputs), the same four rates are integrated the same
        way, the same rain reaches the same accumulators.  New Tiedtke
        and arwen-massflux-v1 additionally return convective momentum
        tendencies, applied once to the A-grid wind on the lane the PBL
        step already uses for YSU's du/dv; Grell-Freitas returns none and
        a result carrying half a pair is refused.  No scheme keeps a held
        state between calls (no NCA hold: RAINCV is a per-call increment
        consumed once), so the checkpointed cumulus state is the
        accumulator and the call count below.

        Water: the reservoir is credited with the column water the call
        removed, MEASURED in the model's metric exactly as the Morrison
        and YSU bookings are (audit 2026-09-01 NB-3), so the suite's
        closure sees the atmosphere and the reservoir move together.  The
        rain that reaches the surface is ONE number: the water the
        scheme's applied rates took out of the column, priced on the
        model's mass (kg/m2 this call), refused unless it equals the
        measured loss to the float32 rounding of the update.  It feeds both
        the physics-state RAINC the render tape exports and the land
        bucket Noah is forced with (WRF RAINBL = RAINCV + RAINNCV,
        module_surface_driver.F:1566), so the land receives exactly the
        water the atmosphere lost and the maps draw it; the scheme's own
        RAINCV, priced on the kernel's mass, is a diagnostic of the call
        (``cumulus_rain_reported_kg_m2``).  RAINNC stays the microphysics
        accumulators alone, WRF's own split.  Momentum rates, when the
        scheme carries them, integrate into u and v like the others.
        """
        if self.options.cumulus_scheme is None:
            if getattr(self.options, "shallow_cumulus", "none") == "nscv":
                self._nscv_shallow_step(batch, persistent, cfg, deep_raincv=None)
                return True
            return False
        result = self._cumulus_result(batch, persistent, cfg, entry, pbl_out)
        self._apply_cumulus_result(
            batch, persistent, result, reuse_water=entry is not None
        )
        if getattr(self.options, "shallow_cumulus", "none") == "nscv":
            deep_raincv = getattr(result, "rainc", None)
            self._nscv_shallow_step(batch, persistent, cfg, deep_raincv=deep_raincv)
        return True

    def _nscv_shallow_step(self, batch, persistent, cfg, *, deep_raincv) -> None:
        """Run NSCV shallow convection (gpuwm.core.shcu_nscv, shcu_physics=4) with exact water booking."""
        import gpuwm.core.shcu_nscv as shcu_nscv
        from gpuwm.core.shcu_nscv import launch_shcu_nscv
        xp = batch.xp
        f = persistent.arrays
        dz = self._dz(batch)
        p_full = batch.arrays["p_full"]
        p_half = batch.arrays["p_half"]
        rho_full = xp.ascontiguousarray(
            p_full / (xp.float32(DRY_AIR_GAS_CONSTANT) * batch.arrays["virtual_temperature"])
        )
        omega = batch.arrays["omega_half"]
        rho_half = xp.empty_like(omega)
        rho_half[0] = rho_full[0]
        rho_half[-1] = rho_full[-1]
        rho_half[1:-1] = xp.float32(0.5) * (rho_full[:-1] + rho_full[1:])
        w_half = xp.ascontiguousarray(
            -omega / xp.maximum(rho_half * xp.float32(GRAVITY_M_S2), xp.float32(1.0e-12))
        )
        xland = xp.ascontiguousarray(
            xp.where(self._xland(batch) >= xp.float32(1.5), xp.float32(2.0), xp.float32(1.0))
        )
        raincv = (
            xp.ascontiguousarray(xp.asarray(deep_raincv, dtype=xp.float32))
            if deep_raincv is not None
            else xp.zeros(batch.surface_shape, dtype=xp.float32)
        )
        out = launch_shcu_nscv(
            t=batch.arrays["temperature"], qv=batch.arrays["qv"],
            qc=batch.arrays["qc"], qi=batch.arrays["qi"],
            p=p_full, p8w=p_half, pi=batch.arrays["exner"], rho=rho_full,
            u=batch.arrays["u"], v=batch.arrays["v"], dz8w=dz, w=w_half,
            raincv=raincv, xland=xland, hpbl=f["pblh"],
            hfx=f["hfx"], qfx=f["qfx"],
            hbot=f["sas_hbot"], htop=f["sas_htop"],
            dt=float(batch.dt_s), mp_physics=int(getattr(cfg, "mp_physics", 8)),
            pgcon=float(self.options.sas_pgcon), f_qc=True, f_qi=True,
            **({"convective_cloud": True}
               if self.options.radiation_convective_cloud == "samf" else {}),
        )
        release_engine_workspace(shcu_nscv)
        if self.options.radiation_convective_cloud == "samf":
            # The shallow convection's own cloud joins the deep one's for the
            # radiation (NOAA SAMF's samfshalcnv form; output only): water
            # adds, cover joins as an independent part of the layer.
            if "cnvw" not in out:
                raise RuntimeError(
                    "radiation_convective_cloud = 'samf' needs the engine's "
                    "NSCV to diagnose its convective cloud (gpuwm.core."
                    "shcu_nscv launch_shcu_nscv(convective_cloud=True)); the "
                    "installed engine does not. Install gpuwm>=3.0.8 or set "
                    "radiation_convective_cloud = 'none'")
            water = f["cnv_cloud_water"]
            cover = f["cnv_cloud_cover"]
            water += xp.asarray(out["cnvw"], dtype=xp.float32)
            cover[...] = xp.float32(1.0) - (xp.float32(1.0) - cover) * (
                xp.float32(1.0) - xp.asarray(out["cnvc"], dtype=xp.float32))
        step = xp.float32(batch.dt_s)
        column_before = self._water_before(batch)
        batch.arrays["theta"] += step * xp.asarray(out["rthshten"], dtype=xp.float32)
        for src, dst in (("rqvshten", "qv"), ("rqcshten", "qc"), ("rqishten", "qi")):
            rate = out.get(src)
            if rate is not None:
                inc = step * xp.asarray(rate, dtype=xp.float32)
                if dst == "qc" and getattr(self, "_tempo_detr_qc", None) is not None:
                    self._tempo_detr_qc = self._tempo_detr_qc + xp.maximum(inc, xp.float32(0.0))
                elif dst == "qi" and getattr(self, "_tempo_detr_qi", None) is not None:
                    self._tempo_detr_qi = self._tempo_detr_qi + xp.maximum(inc, xp.float32(0.0))
                batch.arrays[dst] += inc
        batch.arrays["temperature"] = xp.ascontiguousarray(
            batch.arrays["theta"] * batch.arrays["exner"]
        )
        column_after = self._water_after(batch)
        removed = column_before - column_after
        self._credit_reservoir(batch, removed)
        for src, dst in (("rushten", "u"), ("rvshten", "v")):
            rate = out.get(src)
            if rate is not None:
                batch.arrays[dst] += step * xp.asarray(rate, dtype=xp.float32)
        applied_rain = xp.maximum(xp.asarray(removed, dtype=xp.float32), xp.float32(0.0))
        f[CONVECTIVE_RAIN_ACCUMULATOR] += applied_rain
        f["land_rainbl"] += applied_rain
        if "noahmp_rain_shallow" in f:
            f["noahmp_rain_shallow"] += applied_rain

    def _cumulus_result(self, batch, persistent, cfg, entry, pbl_out):
        """The scheme's output for this call, applied to nothing yet.

        THE SCHEME-OUTPUT SEAM.  Everything the cumulus scheme decides is
        in the object returned here (its four rates, the momentum pair
        when it carries one, its RAINCV and its own diagnostics); what
        the runtime does with them -- the integration into the column,
        the reservoir credit measured in the model's metric, the rain cap
        and the accumulators -- is :meth:`_apply_cumulus_result`.  The
        default path calls the two in sequence, which is the arithmetic
        it always ran; the scheme transplant (:mod:`arwen_global.transplant`)
        records this object in one run and hands it to another run's
        application in place of that run's own.
        """
        scheme = self.options.cumulus_scheme
        if self._cumulus is None:
            # cumulus_column_chunk bounds every scheme's per-pass column
            # packing (arwen_global.core.gf GF_COLUMN_CHUNK; arwen_global.core.ntiedtke
            # caps its SM-derived tile with it), so one option sizes the
            # cumulus workspace whichever scheme fills the slot and the
            # device peak the receipt measures at the allocator holds it.
            module_name, class_name = CUMULUS_SCHEME_MODULES[scheme]
            module = self._module(module_name)
            extra = {}
            if scheme == "gf":
                extra["updraft_only_when_downdraft_dry"] = (
                    self.options.gf_updraft_only_when_downdraft_dry
                )
                extra["resolved_convergence_closure"] = (
                    self.options.gf_resolved_convergence_closure
                )
                if self.options.gf_shallow_buoyancy_from_cloud_base:
                    extra["shallow_buoyancy_from_cloud_base"] = True
                if self.options.gf_shallow_blqe_to_cloud_base:
                    extra["shallow_blqe_to_cloud_base"] = True
                if self.options.gf_shallow_depth_min_m:
                    extra["shallow_depth_min_m"] = self.options.gf_shallow_depth_min_m
                if self.options.gf_momentum_transport:
                    extra["momentum_transport"] = True
                if self.options.gf_deep_experiment:
                    extra["deep_experiment"] = int(self.options.gf_deep_experiment)
                if self.options.gf_deep_physics:
                    extra["deep_physics"] = int(self.options.gf_deep_physics)
            if scheme == "gfs_sas":
                self._cumulus = getattr(module, class_name)()
            else:
                self._cumulus = getattr(module, class_name)(
                    column_chunk=self.options.cumulus_column_chunk, **extra
                )
        atmosphere, fields, state, driver = self._cumulus_inputs(
            batch, persistent, entry, pbl_out
        )
        self._cumulus.bind_driver(driver)
        convective_cloud = self.options.radiation_convective_cloud == "samf"
        if convective_cloud:
            self._cumulus.convective_cloud = True
        result = self._cumulus(
            atmosphere=atmosphere, fields=fields, state=state, cfg=cfg
        )
        if convective_cloud:
            cloud = getattr(self._cumulus, "last_convective_cloud", None)
            if cloud is None:
                raise RuntimeError(
                    "radiation_convective_cloud = 'samf' needs the engine's "
                    "GfsSas to diagnose its convective cloud (gpuwm.core.sas "
                    "GfsSas.convective_cloud); the installed engine does not. "
                    "Install gpuwm>=3.0.8 or set radiation_convective_cloud = 'none'")
            persistent.arrays["cnv_cloud_water"][...] = cloud["cnvw"]
            persistent.arrays["cnv_cloud_cover"][...] = cloud["cnvc"]
        return result

    def _apply_cumulus_result(
        self, batch, persistent, result, *, reuse_water: bool = False
    ):
        """Integrate one cumulus result into ``batch`` and book its rain.

        ``reuse_water`` lets the column-water reading before the rates take
        the PBL step's after-reading (true only under Grell-Freitas, whose
        seam does not touch the batch's water arrays; see below)."""
        xp = batch.xp
        f = persistent.arrays
        shape = batch.shape
        for name in REQUIRED_CUMULUS_RATES:
            if getattr(result, name, None) is None:
                raise ValueError(
                    f"cumulus result is missing {name}; the column would "
                    "receive convective rain with no heating or drying"
                )
        step = xp.float32(batch.dt_s)
        # The PBL step's after-reading is this before-reading only under
        # Grell-Freitas, whose seam is handed copies of the entry
        # temperature and vapor and does not read (or write) qc and qi;
        # the other schemes are handed the batch's own water arrays, so
        # their before is read fresh.
        column_before = self._water_before(batch, reuse=reuse_water)
        # The scheme's rain on the model's mass: minus the column integral
        # of its applied water increments, each priced r d_in dp / g as the
        # ledger prices the species (native_batch docstring).  This is the
        # kernel output converted consistently: the increments are the
        # numbers that moved the water, taken in the float32 the update
        # adds, so the integral and the measured change below differ only
        # by the float32 rounding of the updated species.
        rain_model = None
        per_moist_mass = self.options.cumulus_scheme == "gf" and corrections.enabled("gf_water")
        for name, target in CUMULUS_RATE_FIELDS:
            rate = getattr(result, name, None)
            if rate is None:
                continue
            if tuple(rate.shape) != shape:
                raise ValueError(
                    f"cumulus {name} shape {tuple(rate.shape)} != {shape}"
                )
            increment = step * xp.asarray(rate, dtype=xp.float32)
            if per_moist_mass and target in WATER_SPECIES:
                # sum(dr dp / g) is what the scheme's heating was formed with: laid on the dry mass the column holds.
                increment /= xp.asarray(batch.dry_fraction, dtype=xp.float32)
            if target == "qc" and getattr(self, "_tempo_detr_qc", None) is not None:
                self._tempo_detr_qc = self._tempo_detr_qc + xp.maximum(increment, xp.float32(0.0))
            elif target == "qi" and getattr(self, "_tempo_detr_qi", None) is not None:
                self._tempo_detr_qi = self._tempo_detr_qi + xp.maximum(increment, xp.float32(0.0))
            batch.arrays[target] += increment
            if target in WATER_SPECIES:
                taken = -batch.column_integral_kg_m2(increment)
                rain_model = taken if rain_model is None else rain_model + taken
            del increment
        batch.arrays["temperature"] = xp.ascontiguousarray(
            batch.arrays["theta"] * batch.arrays["exner"]
        )
        # What the scheme's applied rates took out of the column, MEASURED
        # in the model's metric: the reservoir is credited with it.
        column_after = self._water_after(batch)
        removed = column_before - column_after
        self._credit_reservoir(batch, removed)
        # The guard: the rates' rain and the measured loss are the same
        # water, so they agree to the float32 rounding of the update, at
        # most 2^-24 of each updated species per level, so 2^-24 of the
        # column's water (of either sign: see the second look below);
        # refused beyond 4 times that.  A disagreement is
        # water moved by a route the rates do not carry (a scheme writing
        # the batch's arrays itself), which no rain number may paper over.
        if rain_model is None:
            rain_model = xp.zeros(batch.surface_shape, dtype=xp.float64)
        closure = xp.abs(rain_model - removed)
        closure_excess = closure - CUMULUS_RAIN_CLOSURE_RELATIVE * xp.abs(column_after)
        closure_readings = xp.stack([
            xp.max(closure), xp.max(closure_excess),
            xp.mean(closure, dtype=xp.float64)])
        closure_readings = np.asarray(
            xp.asnumpy(closure_readings) if hasattr(xp, "asnumpy")
            else closure_readings)
        if bool(closure_readings[1] > 0.0):
            # The bound above is taken on the column's NET water, which is
            # the water the update rounds only while every species is of
            # one sign.  Where a species sits below zero at some levels
            # once the rates are applied (seen under New Tiedtke on
            # starts far from balance), the net cancels
            # and the rounding does not: measured at T42 L40 from a GDAS
            # start with white noise in theta (10 % of each level's
            # spectral rms per coefficient), columns of -1.5 kg/m2 of
            # vapour against +1.6 of cloud ice left a bound up to 21
            # times below the rounding of their own update, and the step
            # was refused for a disagreement that was the rounding, to
            # 3e-14 kg/m2 (2026-11-26).  So before refusing,
            # the bound is taken on the water of either sign.  It is the
            # same number in every column the first reading admits, so
            # nothing a run did before changes, and it runs only here.
            absolute_excess = xp.max(
                closure
                - CUMULUS_RAIN_CLOSURE_RELATIVE * batch.absolute_water_kg_m2())
            if bool(absolute_excess > 0.0):
                raise FloatingPointError(
                    "cumulus rain from the applied rates disagrees with the "
                    f"measured column loss by {float(closure_readings[0]):.3e} "
                    "kg/m2, beyond the float32 rounding of the update"
                )
        momentum = {
            name: getattr(result, name, None) for name, _ in CUMULUS_MOMENTUM_FIELDS
        }
        present = [name for name, rate in momentum.items() if rate is not None]
        if len(present) == 1:
            raise ValueError(
                f"cumulus result carries {present[0]} without its partner; "
                "WRF's convective momentum is a pair (cu_ntiedtke.F90 "
                "lmfdudv guards both) and applying half of it would leave "
                "the wind with a one-component acceleration that no scheme "
                "computed"
            )
        for name, target in CUMULUS_MOMENTUM_FIELDS:
            rate = momentum[name]
            if rate is None:
                continue
            if tuple(rate.shape) != shape:
                raise ValueError(
                    f"cumulus {name} shape {tuple(rate.shape)} != {shape}"
                )
            # The same integration the PBL step applies to YSU's du/dv.
            batch.arrays[target] += step * xp.asarray(rate, dtype=xp.float32)
        rainc = getattr(result, "rainc", None)
        if rainc is not None:
            if tuple(rainc.shape) != batch.surface_shape:
                raise ValueError(
                    f"cumulus rainc shape {tuple(rainc.shape)} != {batch.surface_shape}"
                )
            increment = xp.maximum(xp.asarray(rainc, dtype=xp.float32), 0.0)
            # The rain that reached the surface is the water the scheme's
            # applied rates took out of the column, priced on the model's
            # mass (``rain_model`` above, held to the measured loss by the
            # guard), and it is ONE number for the land bucket and for
            # RAINC.  The scheme's own RAINCV is a diagnostic of the call
            # (``cumulus_rain_reported_kg_m2``): its pricing is the
            # kernel's, not the model's.
            #
            # WHY NOT THE SCHEME'S RAINCV.  Until fix/water-divisor the
            # rain was RAINCV capped at the measured loss (installed for
            # GP-1, audit
            # 2026-10-05): Grell-Freitas's deep arm added the downdraft
            # evaporation the detrained water could not supply to the rain
            # instead of subtracting it (WRF module_cu_gf_deep.F:3348), so
            # it reported 1.27 times the removed water over the 84 raining
            # columns of the WRF v4.6.1 oracle fixture, and 1.77 times over
            # the globe and 2.28 times over land in the first day of the
            # T255 GDAS 2026-09-30 12Z forecast.  That sign is fixed in
            # core/kernels/gf.cu, and the cap no longer stands in for it:
            # MEASURED 2026-10-05 on the fixed kernel the same day withholds
            # 2.9 percent of the reported rain globally and 1.9 percent over
            # land.  About half of that was the bridge, not the kernel: the
            # outbound conversion divided by the post-kernel 1 + r_v, so
            # the vapour GF condensed read back as about q_v times itself
            # of new water and the measured removal came out short (fixed
            # in fix/water-divisor, native_batch docstring).  MEASURED
            # 2026-11-15, T255 GDAS 2026-09-01 00Z 24 h at the shipped
            # defaults, 16 sampled half-calls: withheld/reported 2.83 ->
            # 1.56 percent, reported/removed 1.0291 -> 1.0159.  What it
            # withholds now is the kernel's own metric and is not water:
            # gf.cu prices its rain as sum dr dp / g, the moist layer mass
            # taken as dry air, where the column lost sum dr d_in dp / g,
            # so its rain exceeds the water that left by about the
            # condensing levels' q_v (plus the 0.35 percent of its cup
            # pressures against the model interfaces,
            # test_arwen_global_gf_rain_budget_cuda).  So the rain is now
            # priced from the rates themselves on the model's mass and the
            # cap is gone: nothing is withheld beyond round-off, and the
            # guard above refuses anything more.  MEASURED the same T255
            # day: rain beyond the measured loss 0.0006 percent of the
            # reported rain, landed/removed 1.0000003.
            # Before the GP-1 fix:  Forced with the reported number, Noah's stores
            # gained water that never left the atmosphere and the surface
            # reservoir paid for it (a Texas column lost 143 kg/m2 of
            # reservoir in one 72 h event).  Drawn with it, the maps showed
            # convective rain that never left the air (660 kg/m2 against
            # 288 removed on a Colombian column over 240 h), and the water
            # budget's E = net + P read the same excess as evaporation.
            # What the scheme reported differently is kept as this call's
            # diagnostic, never as rain.  A column the rates moistened on
            # net receives no rain (the reservoir pays, as booked above).
            landed = xp.maximum(rain_model, 0.0).astype(xp.float32)
            f[CONVECTIVE_RAIN_ACCUMULATOR] += landed
            f["land_rainbl"] += landed
            if "noahmp_rain_deep" in f:
                f["noahmp_rain_deep"] += landed
            # The four means cross to the host in one read (four
            # synchronisations a call before); the same float64 means.
            books = xp.stack([
                xp.mean(increment, dtype=xp.float64),
                xp.mean(landed, dtype=xp.float64),
                xp.mean(xp.maximum(landed - xp.maximum(removed, 0.0), 0.0),
                        dtype=xp.float64),
                xp.mean(removed, dtype=xp.float64),
            ])
            books = np.asarray(
                xp.asnumpy(books) if hasattr(xp, "asnumpy") else books)
            rain_books = {
                "rain_reported_kg_m2": float(books[0]),
                "rain_kg_m2": float(books[1]),
                # The rain beyond the measured loss: round-off only.
                "rain_withheld_kg_m2": float(books[2]),
                "water_removed_kg_m2": float(books[3]),
                # Mean |rates' rain - measured loss| (the guard holds the
                # largest to round-off); a column mean, merged as one.
                "rain_closure_kg_m2": float(closure_readings[2]),
            }
        else:
            rain_books = {}
        persistent.metadata["cumulus_updates"] = int(
            persistent.metadata["cumulus_updates"]
        ) + 1
        # The scheme's own grid-mean readings, and the call's rain books
        # (flat column means of this batch, kg/m2 this call; merged across
        # bands by column count as every cumulus_ reading is).
        self._cumulus_diagnostics = {
            **dict(getattr(result, "diagnostics", None) or {}), **rain_books,
        }
        self._cumulus_column_diagnostics = dict(
            getattr(self._cumulus, "last_column_diagnostics", None) or {}
        )

    def _droplet_number_plane(self, batch):
        """Morrison's fixed droplet number per column in m-3, or None.

        None under morrison_droplet_number="fixed": the launcher then runs
        the WRF kernels with their single NDCNST and nothing here is read.
        Under "land_ocean" (a declared departure from WRF) a column takes
        the land value where the model calls it land, xland below 1.5 on
        the ice-free :func:`xland_plane` (land_fraction above one half, the
        split every other scheme in this runtime uses), and the ocean value
        everywhere else.  Sea ice takes the ocean value: the air over a
        pack is marine air, and the prescriptions this follows key on the
        land mask alone (MPAS-Thompson's landmask, CCPP-Thompson's
        ``lsm == 1``), which carries no ice.  Lakes follow land_fraction.
        """
        if self.options.morrison_droplet_number == "fixed":
            return None
        xp = batch.xp
        land = xland_plane(batch.surface.land_fraction, None, xp) < xp.float32(1.5)
        plane = xp.where(
            land,
            xp.float32(float(self.options.morrison_droplet_number_land_cm3) * 1.0e6),
            xp.float32(float(self.options.morrison_droplet_number_ocean_cm3) * 1.0e6),
        )
        return xp.ascontiguousarray(
            plane.astype(xp.float32).reshape(batch.surface_shape)
        )

    def _microphysics_step(self, batch, persistent):
        column_before = self._water_before(batch)
        self._microphysics_kernel(batch, persistent)
        self._book_microphysics(batch, persistent, column_before)

    def _tempo_area_after_call(self) -> None:
        """Hand TEMPO's column work area back after a call, or hold it."""

        # THE COLUMN WORK AREA: HANDED BACK ON A ONE-BAND RUN, HELD ONCE
        # PER RUN ON A BANDED ONE (more than one band seen by this runtime;
        # the step runs its one band as the band of every row).  The
        # engine's runtime keeps the area its first batch allocated
        # (gpuwm.core.tempo_runtime TempoRuntime.
        # _buffers: up to max_work_bytes, 4 GiB, zeroed once); it is the
        # column kernel's scratch, rebuilt zeroed when absent, and no word
        # depends on what it held.  Handed back after a whole-grid call it
        # stops sitting under the radiation's and the boundary layer's
        # peaks: MEASURED 2026-11-28, the GDAS 2026-11-20 00Z tempo_edmf
        # days at 6 h, one band, every checkpoint array byte-identical held
        # and handed back, the pool's live peak fell from 6,240,379,904 to
        # 4,786,991,616 bytes at T127 L40 and from 12,406,361,600 to
        # 9,940,865,024 at T255 L40.  ON A BANDED RUN IT IS HELD, because
        # every band's call asks for it whole again and the pool splits the
        # space it leaves between calls.  THE BREAKAGE, MEASURED 2026-11-28
        # (T383 L127 tempo_edmf, the door's eight-band plan, a 32 GB sm_120
        # card): the area is 3,949,448,576 bytes at 127 levels (39,136
        # columns of 100,916 bytes, the same at every band count), and after
        # step 12 the request for it was refused with 2.76 GiB free while
        # the pool held 27.35 GiB, 15.30 GiB of it in use.
        self._band  # registers this batch's band
        if sum(1 for key in self._bands if key is not None) <= 1:
            for name in ("_work", "_cols"):
                if getattr(self._tempo_rt, name, None) is not None:
                    setattr(self._tempo_rt, name, None)

    def _tempo_microphysics_kernel(self, batch, persistent):
        """Run gpuwm 3.0.3 NCAR TEMPO v3.2.5 microphysics in place."""
        from gpuwm.core.tempo_runtime import TempoConfig, TempoRuntime
        xp = batch.xp
        f = persistent.arrays
        shape = batch.shape
        nz = shape[0]
        if getattr(self, "_tempo_rt", None) is None or self._tempo_nz_max < nz:
            self._tempo_nz_max = int(nz)
            from gpuwm.tempo_assets import ensure_tempo_tables
            self._tempo_rt = TempoRuntime(
                table_dir=ensure_tempo_tables(), hailaware=False, nz_max=self._tempo_nz_max,
                fmad=True, version="v3.2.5"
            )
            self._tempo_rt.threads_per_block = 128
            self._tempo_cfg = TempoConfig(
                aerosolaware=False, hailaware=False, cloud_condensation=True,
                refl10cm=False, re_cloud=True, re_ice=True, re_snow=True,
                max_hail_diameter=False,
            )
        dz = xp.ascontiguousarray(self._dz(batch), dtype=xp.float32)
        zeros = xp.zeros(shape, dtype=xp.float32)
        trim = getattr(self.options, "tempo_water_closure", "none") == "trim"
        subgrid_tau = float(getattr(self.options, "tempo_subgrid_cloud_s", 0.0))
        if subgrid_tau > 0.0:
            qc_pre_mp = batch.arrays["qc"].copy()
            qi_pre_mp = batch.arrays["qi"].copy()
        if trim:
            water_in = batch.atmospheric_water_kg_m2()
            frozen_in = {name: batch.arrays[name].copy() for name in ("qs", "qg")}
        # Ensure all TEMPO state fields are C-contiguous float32 views/arrays
        fields = {
            "t": batch.arrays["theta"],
            "p": batch.arrays["p_full"],
            "w": zeros,
            "dz": dz,
            "qv": batch.arrays["qv"],
            "qc": batch.arrays["qc"],
            "qr": batch.arrays["qr"],
            "qi": batch.arrays["qi"],
            "qs": batch.arrays["qs"],
            "qg": batch.arrays["qg"],
            "ni": batch.arrays["ni"],
            "nr": batch.arrays["nr"],
            "nc": batch.arrays["nc"],
            "nwfa": zeros,
            "nifa": zeros,
            "ng": batch.arrays["ng"],
            "qb": zeros,
        }
        # TEMPO's is_first_step (v3.2.5: every column of itimestep 1) is
        # this call's, not this object's: the runtime object clears its own
        # flag after its first launch, which under latitude bands is the
        # first BAND, so the other bands of the run's first call were
        # handed "not the first step".  The namespace's call count is the
        # same on every band of a call.  (Inert under this suite's TEMPO
        # configuration, aerosol- and hail-aware off: the flag gates only
        # their initialisations.)
        self._tempo_rt.first_call = int(persistent.metadata["native_calls"]) == 0
        diag = self._tempo_rt.step(
            fields, float(batch.dt_s), self._tempo_cfg, exner=batch.arrays["exner"]
        )
        self._tempo_area_after_call()
        # Guard against tiny (-1e-6) fp32 sublimation undershoots before _book_microphysics & _validate_result
        for _sp in ("qv", "qc", "qr", "qi", "qs", "qg"):
            xp.maximum(batch.arrays[_sp], xp.float32(0.0), out=batch.arrays[_sp])
        sfc = diag["surface"]
        col = diag["column"]
        rain = xp.asarray(sfc["rain_precip"], dtype=xp.float32)
        ice = xp.asarray(sfc["ice_liquid_equiv_precip"], dtype=xp.float32)
        snow = xp.asarray(sfc["snow_liquid_equiv_precip"], dtype=xp.float32)
        graupel = xp.asarray(sfc["graupel_liquid_equiv_precip"], dtype=xp.float32)
        total = rain + ice + snow + graupel
        if trim:
            self._trim_created_water(batch, water_in, frozen_in, total)
        f["rainncv"][...] = total
        f["snowncv"][...] = snow + ice
        f["graupelncv"][...] = graupel
        f["rainnc"] += total
        f["snownc"] += (snow + ice)
        f["graupelnc"] += graupel
        f["sr"][...] = (snow + ice + graupel) / (total + xp.float32(1.0e-12))
        f["effc"][...] = xp.clip(xp.asarray(col["re_cloud"], dtype=xp.float32) * xp.float32(1.0e6), xp.float32(1.0), xp.float32(90.0))
        f["effi"][...] = xp.clip(xp.asarray(col["re_ice"], dtype=xp.float32) * xp.float32(1.0e6), xp.float32(5.0), xp.float32(500.0))
        f["effs"][...] = xp.clip(xp.asarray(col["re_snow"], dtype=xp.float32) * xp.float32(1.0e6), xp.float32(10.0), xp.float32(2000.0))
        if subgrid_tau > 0.0 and "tempo_subgrid_qc" in f:
            detr_qc = getattr(self, "_tempo_detr_qc", None)
            detr_qi = getattr(self, "_tempo_detr_qi", None)
            decay = xp.float32(math.exp(-float(batch.dt_s) / subgrid_tau))
            if detr_qc is not None:
                evap_qc = xp.minimum(detr_qc, xp.maximum(qc_pre_mp - batch.arrays["qc"], xp.float32(0.0)))
                f["tempo_subgrid_qc"][...] = xp.where(
                    batch.arrays["qc"] > xp.float32(1.0e-7),
                    xp.float32(0.0),
                    decay * f["tempo_subgrid_qc"] + evap_qc,
                )
            else:
                f["tempo_subgrid_qc"][...] = decay * f["tempo_subgrid_qc"]
            if detr_qi is not None:
                evap_qi = xp.minimum(detr_qi, xp.maximum(qi_pre_mp - batch.arrays["qi"], xp.float32(0.0)))
                f["tempo_subgrid_qi"][...] = xp.where(
                    batch.arrays["qi"] > xp.float32(1.0e-7),
                    xp.float32(0.0),
                    decay * f["tempo_subgrid_qi"] + evap_qi,
                )
            else:
                f["tempo_subgrid_qi"][...] = decay * f["tempo_subgrid_qi"]
            # TEMPO 1-moment gamma liquid effective radius (nt_c_l = 1e8 m-3, nu_c = 4):
            # re_c = 0.5*(3+4) / (pi/6 * 1000 * 210 * 1e8)^(1/3) * (rho*qc)^(1/3) = 157.4e-6 * (rho*qc)^(1/3) m.
            sub_cmask = (batch.arrays["qc"] <= xp.float32(1.0e-12)) & (f["tempo_subgrid_qc"] > xp.float32(1.0e-12))
            rho_air = batch.arrays["p_full"] / (xp.float32(DRY_AIR_GAS_CONSTANT) * batch.arrays["temperature"])
            rc_sub = xp.maximum(rho_air * f["tempo_subgrid_qc"], xp.float32(1.0e-12))
            re_sub = xp.clip(xp.float32(157.4) * xp.cbrt(rc_sub), xp.float32(2.51), xp.float32(50.0))
            f["effc"][...] = xp.where(sub_cmask, re_sub, f["effc"])
            sub_imask = (batch.arrays["qi"] <= xp.float32(1.0e-12)) & (f["tempo_subgrid_qi"] > xp.float32(1.0e-12))
            f["effi"][...] = xp.where(sub_imask, xp.float32(30.0), f["effi"])
            self._tempo_detr_qc = None
            self._tempo_detr_qi = None

    def _trim_created_water(self, batch, water_in, frozen_in, total):
        """Take the water a TEMPO call created back out of its snow and
        graupel gains (tempo_water_closure = "trim"; native_options says
        which upstream lines create it).

        Per column: created = water after + reported precipitation - water
        before.  Where it exceeds TEMPO_CREATED_WATER_TOLERANCE_* the excess
        over the relative pricing gap is removed from the call's positive
        snow and graupel increments, scaled by one factor per column, at most
        all of them.  Every other column, and every other species, keeps the
        kernel's bytes.  The heat the kernel released freezing that water is
        left in place (an energy departure of at most L_f times the removed
        water, booked by the suite's energy reading as any change is)."""
        xp = batch.xp
        precip = xp.asarray(total, dtype=xp.float64)
        created = batch.atmospheric_water_kg_m2() + precip - water_in
        excess = created - TEMPO_CREATED_WATER_TOLERANCE_RELATIVE * precip
        gains = {
            name: xp.maximum(batch.arrays[name] - frozen_in[name], xp.float32(0.0))
            for name in ("qs", "qg")
        }
        gain = (batch.column_integral_kg_m2(gains["qs"])
                + batch.column_integral_kg_m2(gains["qg"]))
        fix = (excess > TEMPO_CREATED_WATER_TOLERANCE_ABSOLUTE_KG_M2) & (gain > 0.0)
        removed = xp.where(fix, xp.minimum(excess, gain), 0.0)
        keep = xp.where(fix, 1.0 - removed / xp.where(fix, gain, 1.0), 1.0)
        keep = keep.astype(xp.float32)[None]
        for name in ("qs", "qg"):
            field = batch.arrays[name]
            trimmed = frozen_in[name] + keep * gains[name] + xp.minimum(
                field - frozen_in[name], xp.float32(0.0))
            field[...] = xp.where(fix[None] & (gains[name] > 0.0), trimmed, field)
        readings = xp.stack([xp.max(removed), xp.sum(fix, dtype=xp.float64)])
        readings = np.asarray(
            xp.asnumpy(readings) if hasattr(xp, "asnumpy") else readings)
        self._tempo_trim = {
            "maximum_tempo_water_trimmed_kg_m2": float(readings[0]),
            "tempo_water_trimmed_columns": int(readings[1]),
        }

    def _microphysics_kernel(self, batch, persistent):
        """The Morrison launch alone: the batch's theta, water species and
        number concentrations, and the namespace's per-call precipitation
        (``*ncv``), accumulators (``*nc``), ``sr`` and effective radii,
        updated in place.  The scheme-output seam of the microphysics slot
        (:mod:`arwen_global.transplant`); the books are
        :meth:`_book_microphysics`."""
        if self.options.microphysics == "tempo":
            self._tempo_microphysics_kernel(batch, persistent)
            return
        module = self._module("arwen_global.core.morrison")
        xp = batch.xp
        f = persistent.arrays
        shape = batch.shape
        dz = self._dz(batch)
        rho = xp.empty(shape, dtype=xp.float32)
        # The keyword travels only under the departure, so the call WRF's
        # single droplet number makes is the call it always made.
        droplet_plane = self._droplet_number_plane(batch)
        droplet = ({} if droplet_plane is None
                   else {"droplet_number_m3": droplet_plane})
        module.launch_morrison(
            batch.arrays["theta"], batch.arrays["qv"], batch.arrays["qc"],
            batch.arrays["qr"], batch.arrays["qi"], batch.arrays["qs"],
            batch.arrays["qg"], batch.arrays["nc"], batch.arrays["nr"],
            batch.arrays["ni"], batch.arrays["ns"], batch.arrays["ng"],
            rho, batch.arrays["exner"], batch.arrays["p_full"], dz,
            f["rainnc"], f["rainncv"], f["snownc"], f["snowncv"],
            f["graupelnc"], f["graupelncv"], f["sr"], batch.dt_s,
            effc=f["effc"], effr=f["effr"], effi=f["effi"], effs=f["effs"],
            morr_rimed_ice=self.options.morr_rimed_ice,
            **droplet,
            _rhoa_scratch=rho,
            _ice_to_snow_scratch=xp.empty(shape, dtype=xp.float32),
        )

    def _book_microphysics(self, batch, persistent, column_before):
        """The books of one Morrison call: reservoir, buckets, counter."""
        xp = batch.xp
        f = persistent.arrays
        # Morrison follows WRF: rainncv is the TOTAL precipitation reaching the
        # ground and snowncv/graupelncv are the frozen parts of that total.
        # The Arwen Global surface accumulators are disjoint species buckets,
        # so the liquid bucket takes the remainder.  The reservoir is
        # credited with the water that LEFT the atmosphere as measured in
        # the model's metric (specific humidity times dp/g), which is what
        # the dycore's ledger will see: the kernel's own kg/m2 total is
        # formed from its mixing ratios and rho*dz and differs from that by
        # O(q) -- 1-2% of a burst, above the repair gate on a 1 kg/m2 event
        # -- so it is not the closure (audit 2026-09-01 NB-3), and the
        # accumulators and the land buckets Noah is forced with take the
        # kernel's species in the metric's amount (``rain_mass``).  Column
        # interior conversions conserve mixing-ratio water, and the metric
        # prices r_x at the batch's INBOUND dry fraction (native_batch
        # docstring), so they conserve this reading too and fallout is the
        # only change measured here.  (Until fix/water-divisor the metric
        # divided by the post-kernel 1 + r_v, under which condensation
        # itself read as about q_v times the condensate of new water, and
        # this sentence was false.)
        total = xp.maximum(f["rainncv"], 0.0)
        snow = xp.minimum(xp.maximum(f["snowncv"], 0.0), total)
        graupel = xp.minimum(xp.maximum(f["graupelncv"], 0.0), total - snow)
        # The suite clips the water species after the call
        # (native_suite._validate_result), so this reading is not handed on.
        lost = column_before - self._water_after(batch, hand_on=False)
        self._credit_reservoir(batch, lost)
        if corrections.enabled("rain_mass"):
            # The rain on the maps and into the land is the water the column lost, in the model's own mass.
            share = pbl_budget.fallen_share(xp, lost, total)
            total, snow, graupel = total * share, snow * share, graupel * share
        liquid = total - snow - graupel
        batch.surface.accumulated_rain_kg_m2 += liquid
        batch.surface.accumulated_snow_kg_m2 += snow
        batch.surface.accumulated_graupel_kg_m2 += graupel
        f["land_rainbl"] += total
        f["land_snowbl"] += snow
        f["land_graupelbl"] += graupel
        persistent.metadata["microphysics_updates"] = int(
            persistent.metadata["microphysics_updates"]
        ) + 1
        batch.arrays["temperature"] = xp.ascontiguousarray(
            batch.arrays["theta"] * batch.arrays["exner"]
        )

    def offer_atmospheric_water(self, batch, reading) -> None:
        """Hand the next :meth:`run` on ``batch`` the caller's
        ``batch.atmospheric_water_kg_m2()`` of the batch as it will be
        handed in (the suite's ledger reads it before the call).  Taken by
        that run only, and only for that batch."""
        self._offered_water = (batch, reading)

    def run(self, batch, cfg, persistent=None):
        """Run the suite on ``batch``; ``persistent`` is the namespace to
        work on (freshly built from the batch when not supplied, which is
        exactly what a supplied one must be).

        A reading offered with :meth:`offer_atmospheric_water` for this
        batch is the PBL booking's before-reading: nothing before the PBL
        step writes a water species (radiation writes theta, the surface
        layer, land and lake steps write the surface and the namespace, and
        every kernel among them reads the species as const).  Within the call the PBL
        booking's after-reading is the cumulus booking's before under
        Grell-Freitas, and the cumulus booking's after is the
        microphysics' before (only the wind and the rain books are written
        between them): three of the eight column-water integrals of a call
        were readings of a state already read, and are now taken once.
        The layer thicknesses are formed once per call (:meth:`_dz`).
        Same operands, same functions, same bits.
        """
        offered, self._offered_water = self._offered_water, None
        self._in_call = True
        self._tempo_trim = None
        self._call_dz = None
        self._held_water = (
            offered if offered is not None and offered[0] is batch else None)
        del offered
        try:
            return self._run(batch, cfg, persistent)
        finally:
            self._in_call = False
            self._call_dz = None
            self._held_water = None

    def _run(self, batch, cfg, persistent):
        batch.validate()
        prof = profiler_of(self)
        # Every per-grid cache below reads the state built from THIS
        # batch's rows (the _BandCache of its band).
        self._band_key = batch.band
        self.last_radiation_bounding_columns = None
        if persistent is None:
            persistent = PersistentNativeState(batch, self.options)
        if self.options.cumulus_enabled:
            self._measure_dynamics_forcing(batch, persistent)
        self._observe("start", batch)
        # Grell-Freitas reads the column as it stood BEFORE this call's
        # radiation and PBL forcing (WRF's t/q), with those two rates
        # handed to it as forcing lanes (_cumulus_inputs); arwen-massflux-v1
        # reads the forced column (entry None).
        entry = None
        if self.options.uses_grell_freitas:
            entry = {
                "temperature": batch.arrays["temperature"].copy(),
                "qv": batch.arrays["qv"].copy(),
            }
        with prof.section("rrtmgp"):
            radiation_due = self._radiation_step(batch, persistent, cfg)
        self._observe("rrtmgp", batch)
        with prof.section("sfclay"):
            self._surface_layer_step(batch, persistent)
        self._observe("sfclay", batch)
        with prof.section("noah"):
            land_due = self._land_step(batch, persistent)
        with prof.section("sfcdiags"):
            self._screen_level_step(batch, persistent)
        self._observe("noah", batch)
        with prof.section("ysu"):
            pbl_out = self._pbl_step(batch, persistent)
        self._observe("ysu", batch)
        # Of the PBL rates only the theta and vapor lanes (and the PBL-top
        # index) feed the cumulus scheme; the applied wind and condensate
        # rates are dead once integrated (memory only: four volumes, 0.76
        # GiB at T533 float32, otherwise held through cumulus and
        # microphysics).
        for name in ("du", "dv", "dqc", "dqi"):
            pbl_out.pop(name, None)
        with prof.section("cumulus"):
            cumulus_active = self._cumulus_step(
                batch, persistent, cfg, entry, pbl_out
            )
        del entry, pbl_out
        self._observe(
            self.options.cumulus_component if cumulus_active else "gf", batch
        )
        with prof.section("morrison"):
            self._microphysics_step(batch, persistent)
        self._observe("morrison", batch)
        if self.options.cumulus_enabled:
            self._hold_exit_state(batch, persistent)
        persistent.metadata["native_calls"] = int(
            persistent.metadata["native_calls"]
        ) + 1
        return persistent, {
            "radiation_due": bool(radiation_due),
            "land_surface_due": bool(land_due),
            "cumulus_active": bool(cumulus_active),
            "native_call_count": int(persistent.metadata["native_calls"]),
            # Sea-ice and land-ice columns whose skin the frozen-surface
            # step integrates in place of the unported WRF schemes.
            "frozen_surface_columns": int(self._frozen_count or 0),
            # Inland lake columns whose skin follows their own surface
            # energy budget (_lake_surface_step).
            "lake_surface_columns": int(self._lake_count or 0),
            # The scheme's own grid-mean readings of this call (arwen-
            # massflux-v1: branch fractions, base mass flux, rain, CAPE);
            # the GF seam carries none.
            **{
                f"cumulus_{name}": float(value)
                for name, value in self._cumulus_diagnostics.items()
            },
            # tempo_water_closure = "trim" only: the call's largest column
            # trim and how many columns it trimmed (absent otherwise).
            **(self._tempo_trim or {}),
        }


__all__ = ["NativePhysicsRuntime"]
