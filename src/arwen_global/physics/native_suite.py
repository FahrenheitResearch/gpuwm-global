"""Transactional built-in adapter for existing Arwen CUDA column physics."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..constants import (
    DRY_AIR_CP,
    GRAVITY_M_S2,
    NUMBER_MOMENTS,
    STEFAN_BOLTZMANN,
    WATER_SPECIES,
)
from ..state import PhysicsState
from ..water import (
    OCEAN_EXCHANGE_NAME,
    OPEN_WATER_EVAPORATION_BLOCK_S,
    OPEN_WATER_EVAPORATION_NAME,
    SOIL_LAYER_THICKNESS_M,
    book_open_water_exchange,
    exchange_columns,
)
from .banding import (
    COLUMN_MEAN, COUNT, MAX, SAME, SKIP, finish_alone, merge_band_metadata,
    merge_band_scalars, to_host,
)
from .exchange import PhysicsExchange, PhysicsResult
from .native_batch import NativeColumnBatch
from .native_options import NativePhysicsOptions
from .native_runtime import NativePhysicsRuntime
from .native_state import PersistentNativeState
from ..profile import profiler_of


def _planes_to_host(values) -> list:
    """``to_host`` of every plane, device planes of one dtype and shape
    stacked and read back in ONE transfer (each ``to_host`` of a device
    plane was its own synchronisation).  Same host arrays, same bytes."""
    out: list = [None] * len(values)
    groups: dict[tuple, list[int]] = {}
    for index, value in enumerate(values):
        # Only C-contiguous planes stack: their host copy has the layout
        # (and so the numpy summation order) the single read gave them.
        if (type(value).__module__.split(".", 1)[0] == "cupy"
                and value.flags.c_contiguous):
            groups.setdefault((str(value.dtype), tuple(value.shape)), []).append(index)
        else:
            out[index] = to_host(value)
    for indices in groups.values():
        if len(indices) == 1:
            out[indices[0]] = to_host(values[indices[0]])
            continue
        import cupy

        stacked = cupy.stack([values[index] for index in indices]).get()
        for position, index in enumerate(indices):
            out[index] = stacked[position]
    return out


# WRF's physics order: radiation, surface layer, land surface, PBL, cumulus,
# microphysics.  Grell-Freitas is the sixth native component (default on);
# cumulus="ntiedtke" puts New Tiedtke in the same slot, cumulus="own" puts
# arwen-massflux-v1 there, and cumulus="none" drops the slot from the
# order a suite reports.
NATIVE_COMPONENT_ORDER = ("rrtmgp", "sfclay", "noah", "ysu", "gf", "morrison")
CUMULUS_SLOT = NATIVE_COMPONENT_ORDER.index("gf")


def native_component_order(options: NativePhysicsOptions) -> tuple[str, ...]:
    """The components this options set actually runs, in call order."""
    component = options.cumulus_component
    order = list(NATIVE_COMPONENT_ORDER)
    if getattr(options, "land_surface", "noah") != "noah":
        order[2] = str(options.land_surface)
    if getattr(options, "pbl", "ysu") != "ysu":
        order[3] = str(options.pbl)
    if getattr(options, "microphysics", "morrison") != "morrison":
        order[5] = str(options.microphysics)
    if component is None:
        del order[CUMULUS_SLOT]
    else:
        order[CUMULUS_SLOT] = component
        if getattr(options, "shallow_cumulus", "none") != "none":
            order.insert(CUMULUS_SLOT + 1, str(options.shallow_cumulus))
    return tuple(order)


class ArwenCudaColumnSuite:
    """Copy-run-validate-return adapter; caller state is never mutated in place."""

    # In-situ component capture slot, forwarded to the lazily built runtime.
    observer = None
    # Step profiler slot (arwen_global.profile), forwarded the same
    # way; None is the no-op.
    profiler = None
    # The sub-grid orography the orographic drag reads (physics.
    # orographic_drag.OrographicStatistics), set by the run door when
    # orographic_drag is on and forwarded the same way.
    orographic_statistics = None

    #: How each of a call's scalar readings is formed from the bands'
    #: (physics.banding).  A reading not named here is the same on every
    #: band and is refused by name when it is not.  The grid means a
    #: scheme reports of its own call (arwen-massflux-v1's branch
    #: fractions, mass flux, rain and CAPE) are merged as a column-count
    #: weighted mean of the bands' means, which is not the whole grid's
    #: mean bit for bit: they are the readings of a selectable scheme,
    #: they enter no checkpoint, and the merge is stated here.
    DIAGNOSTIC_MERGE = {
        "frozen_surface_columns": COUNT,
        "lake_surface_columns": COUNT,
        "maximum_native_water_residual_kg_m2": MAX,
        "native_water_residual_exceeds_tolerance": MAX,
        "maximum_native_energy_change_j_m2": MAX,
        "native_energy_change_exceeds_advisory": MAX,
        "maximum_local_water_repair_kg_m2": MAX,
        "stratospheric_floor_points": COUNT,
        # The open-water runaway watch (water.OPEN_WATER_EVAPORATION_NAME):
        # the largest column of the band's rows, so the globe's is the max.
        "maximum_open_water_evaporation_day_kg_m2": MAX,
        "maximum_open_water_evaporation_last_day_kg_m2": MAX,
        "open_water_evaporation_exceeds_ceiling": MAX,
        # tempo_water_closure = "trim" (native_runtime._trim_created_water).
        "maximum_tempo_water_trimmed_kg_m2": MAX,
        "tempo_water_trimmed_columns": COUNT,
    }
    #: Namespace metadata keys that are NOT the same on every band: the
    #: three call counters a band without the columns they count does not
    #: bump (a band with no frozen column, no partial pack, no lake), and the
    #: radiation size-bounding record, which ``finish`` assembles from the
    #: bands' counts and the whole-grid path-sum planes.
    METADATA_MERGE = {
        "frozen_surface_calls": MAX,
        "lead_tile_calls": MAX,
        "lake_surface_calls": MAX,
        "open_water_evaporation_last_day_max_kg_m2": MAX,
        "radiation_size_bounding_last": SKIP,
        "radiation_size_bounding_sum": SKIP,
    }
    #: The record's six fractions, each ``part / whole`` of two of the
    #: ten path sums (arwen_global.core.rrtmgp SIZE_BOUNDING_SUM_NAMES), in the
    #: one-call form's expressions.
    _SIZE_BOUNDING_FRACTIONS = {
        "liquid_above_path_fraction": ("liquid_carried", "total_liquid"),
        "ice_above_path_fraction": ("ice_carried", "total_ice"),
        "liquid_above_radiative_fraction": (
            "liquid_carried_radiative", "liquid_radiative"),
        "ice_above_radiative_fraction": ("ice_carried_radiative", "ice_radiative"),
        "liquid_sentinel_radiative_fraction": (
            "liquid_sentinel_radiative", "liquid_radiative"),
        "ice_sentinel_radiative_fraction": (
            "ice_sentinel_radiative", "ice_radiative"),
    }
    _SIZE_BOUNDING_PLANE = "radiation_size_bounding__"
    _FLOOR_PLANE = "stratospheric_floor_heating_j_m2"
    #: cos(latitude) of every column, beside the floor's heating plane, so
    #: its grid mean is an AREA mean: a flat mean over the Gaussian grid's
    #: rows weighs a polar column, where the floor acts, as much as an
    #: equatorial one.
    _FLOOR_WEIGHT_PLANE = "stratospheric_floor_area_weight"

    def __init__(
        self,
        options: dict[str, object] | NativePhysicsOptions,
        *,
        array_module=None,
        modules: dict[str, object] | None = None,
    ):
        self.options = (
            options
            if isinstance(options, NativePhysicsOptions)
            else NativePhysicsOptions.from_mapping(dict(options))
        )
        self._xp = array_module
        self._modules = modules
        self._runtime = None

    @property
    def identity(self) -> dict[str, object]:
        return {
            "mode": "arwen-native",
            "adapter": "arwen-cuda-column-suite-v1",
            "admission_status": "device-pending",
            "component_order": list(native_component_order(self.options)),
            "options": self.options.identity,
        }

    def _array_module(self):
        if self._xp is not None:
            return self._xp
        from gpuwm.local_gpu import NO_LOCAL_GPU_ENV, no_local_gpu

        if no_local_gpu():
            raise RuntimeError(
                f"arwen-cuda-column-suite-v1 refused: {NO_LOCAL_GPU_ENV} is "
                "set, so this process may not open the local CUDA device; run "
                "the native suite on a node where the variable is unset."
            )
        try:
            import cupy as cp
        except Exception as exc:
            raise RuntimeError(
                "arwen-cuda-column-suite-v1 requires a working CuPy CUDA runtime"
            ) from exc
        # A CuPy import alone is not device evidence, but this early operation
        # provides a useful immediate refusal on a mismatched/no-device wheel.
        try:
            cp.cuda.runtime.getDevice()
        except Exception as exc:
            raise RuntimeError("CuPy imported but no usable CUDA device is available") from exc
        self._xp = cp
        return cp

    @staticmethod
    def _host(xp, value):
        return np.asarray(xp.asnumpy(value) if hasattr(xp, "asnumpy") else value)

    def _native_cfg(self, dt_s: float):
        return SimpleNamespace(
            # Read by the radiation's cloud optics (core.rrtmgp
            # cloud_optics_scheme) and by the engine's SAS and NSCV (their
            # cloud species, the same for 8 and 10).  8, the Thompson
            # family's optics, only where tempo_cloud_optics asks for it:
            # handed to every TEMPO run it moved 0.4.0's TEMPO route from its
            # first radiation call under an unchanged config hash.
            mp_physics=(8 if (self.options.microphysics == "tempo"
                              and self.options.tempo_cloud_optics == "thompson")
                        else 10),
            bl_pbl_physics=1,
            icloud_bl=0,
            wrf_rrtmg_compatibility=self.options.wrf_rrtmg_compatibility,
            dt=float(dt_s),
            clock_dt=float(dt_s),
            radt=self.options.radiation_interval_s / 60.0,
            radt_minutes=self.options.radiation_interval_s / 60.0,
            ysu_topdown_pblmix=self.options.ysu_topdown_pblmix,
            ysu_free_atmosphere_mixing_length=(
                self.options.ysu_free_atmosphere_mixing_length),
            # The cumulus schemes read these exactly as the regional
            # RunConfig carries them (arwen_global.core.gf: cfg.dx, cfg.ishallow,
            # cfg.clos_choice; arwen_global.core.ntiedtke: cfg.dx and
            # cfg.ntiedtke_tiedtke_closure; both the model-clock dt above).
            # The scalar dx is the options' grid spacing (Grell-Freitas
            # reads it; New Tiedtke is handed the per-column Gaussian
            # spacing by the runtime instead); clos_choice 0 is the
            # 16-member ensemble, the only oracle-covered closure.
            cu_physics={"gf": 3, "ntiedtke": 16, "gfs_sas": 94}.get(self.options.cumulus_scheme, 0),
            cudt_minutes=0.0,
            sas_pgcon=float(self.options.sas_pgcon),
            shalconv=int(self.options.sas_shalconv),
            dx=float(self.options.dx_m),
            dy=float(self.options.dx_m),
            ishallow=int(self.options.gf_ishallow),
            clos_choice=0,
            ntiedtke_tiedtke_closure=bool(self.options.ntiedtke_tiedtke_closure),
            ntiedtke_momentum_transport=bool(self.options.ntiedtke_momentum_transport),
            ntiedtke_adjustment_time_factor=float(
                self.options.ntiedtke_adjustment_time_factor),
            ntiedtke_entrainment_factor=float(
                self.options.ntiedtke_entrainment_factor),
            ntiedtke_downdraft_factor=float(
                self.options.ntiedtke_downdraft_factor),
            ntiedtke_trigger_entrainment_factor=(
                None if self.options.ntiedtke_trigger_entrainment_factor is None
                else float(self.options.ntiedtke_trigger_entrainment_factor)),
        )

    def _water_column(self, batch, persistent: PersistentNativeState | None = None,
                      *, atmosphere=None):
        xp = batch.xp
        # The batch holds kernel-side dry mixing ratios; the ledger prices
        # the atmosphere in the model's specific-humidity metric so before
        # and after compare like with like AND like what the dycore's own
        # water ledger sees on the returned fields (native_batch docstring;
        # audit 2026-09-01 NB-3).  ``atmosphere`` is that reading when the
        # caller already took it on this batch as it stands.
        if atmosphere is None:
            atmosphere = batch.atmospheric_water_kg_m2()
        total = atmosphere + batch.surface.water_kg_m2
        total += (
            batch.surface.soil_water_fraction
            * xp.asarray(SOIL_LAYER_THICKNESS_M, dtype=xp.float32)[:, None, None]
            * xp.float32(1000.0)
            * batch.surface.land_fraction[None]
        ).sum(axis=0)
        arrays = (
            batch.physics_state.arrays
            if persistent is None else persistent.arrays
        )
        for name in ("noah_canwat", "noah_snow"):
            if name in arrays:
                total += xp.maximum(arrays[name], 0.0)
        # This ledger is the CONSERVATION total, held water plus booked
        # exits, so the closure equation carries the outflow term: dW_atm +
        # dW_reservoir + dW_soil + dW_canopy + dW_snow + dW_outflow = 0 per
        # call.  Noah's runoff accumulators themselves are counted at zero:
        # SSTEP clips saturated soil into udrunoff and infiltration excess
        # lands in sfcrunoff (noah.cu:563-579, 1543-1544), nothing in the
        # column ever reads them back, and the land step books each priced
        # increment (max(store, 0) * land_fraction, the v3 weights) to the
        # cumulative outflow account at the moment it debits the reservoir
        # for the exit.  Counting the stores as held water -- the v3 ledger,
        # installed when leaving them out entirely priced the first land
        # call on saturated ice-sheet columns as a 1072.0001220703125 kg/m2
        # repair against the 5e-4 gate (2026-08-31) -- kept every call
        # closed but sequestered a monotone-growing store inside the pinned
        # conservation total, squeezing the global atmosphere+reservoir mean
        # through the fixer target by every kg the accumulators grew.
        # water.py total_water_column counts the same account; the two
        # ledgers must stay at matching terms or the global water fixer
        # sees whatever this closure stops seeing.
        if "water_outflow_kg_m2" in arrays:
            total += arrays["water_outflow_kg_m2"]
        # The open-water exchange account is the other booked exit, on the
        # same terms (water.OCEAN_EXCHANGE_NAMES; present when the run books
        # it).  Nothing inside the runtime writes it, so it reads the same
        # before and after the runtime and the residual below is the one
        # the finite-reservoir ledger measured.
        if OCEAN_EXCHANGE_NAME in arrays:
            total += arrays[OCEAN_EXCHANGE_NAME]
        return total

    def _open_water_evaporation(self, batch, persistent, dt_s) -> dict:
        """The runaway watch on open water (water.OPEN_WATER_EVAPORATION_NAME).

        Adds this call's evaporation, the surface moisture flux the PBL
        applied (``qfx``, kg/m2/s, dew negative) times the call's dt, to
        each open-water column's sum for the current 24 h block of model
        time from the start; when a call opens a new block, the finished
        block's largest column is kept in the namespace metadata and the
        plane starts again from zero.  A column whose sum passes the
        ceiling (``open_water_evaporation_ceiling_kg_m2_day``) refuses the
        run by name unless ``open_water_evaporation_refusal`` is false.
        The readings are the largest column so far in this block, the
        largest of the last finished block, and whether either is above the
        ceiling; each is the band's own rows, so the globe's is their
        maximum.
        """
        xp = batch.xp
        arrays = persistent.arrays
        metadata = persistent.metadata
        block = int(np.floor(float(batch.time_s) / OPEN_WATER_EVAPORATION_BLOCK_S))
        held = metadata.get("open_water_evaporation_block")
        plane = arrays.get(OPEN_WATER_EVAPORATION_NAME)
        if plane is None:
            plane = xp.zeros(tuple(batch.surface.water_kg_m2.shape), dtype=xp.float64)
        water = exchange_columns(batch.surface.land_fraction, xp)
        last = float(metadata.get("open_water_evaporation_last_day_max_kg_m2", 0.0))
        if held is not None and block != int(held):
            last = float(self._host(xp, xp.max(xp.where(water, plane, 0.0))))
            metadata["open_water_evaporation_last_day_max_kg_m2"] = last
            plane = xp.zeros_like(plane)
        metadata["open_water_evaporation_block"] = block
        flux = xp.asarray(arrays["qfx"], dtype=xp.float64)
        plane = plane + xp.where(water, flux * float(dt_s), 0.0)
        arrays[OPEN_WATER_EVAPORATION_NAME] = plane
        watched = xp.where(water, plane, 0.0)
        running = float(self._host(xp, xp.max(watched)))
        ceiling = float(self.options.open_water_evaporation_ceiling_kg_m2_day)
        if running > ceiling and bool(self.options.open_water_evaporation_refusal):
            raise FloatingPointError(
                "an open-water column evaporated more than the runaway "
                f"ceiling: {self._watched_column(batch, watched, running)} "
                f"carries {running:.6g} kg/m2 in the 24 h block of model time "
                f"that began at {block * OPEN_WATER_EVAPORATION_BLOCK_S:.0f} s, "
                f"above open_water_evaporation_ceiling_kg_m2_day = {ceiling:g} "
                "(the open-water exchange account has no finite reservoir to "
                "run out of, so this watch is the refusal in its place; "
                "open_water_evaporation_refusal = false reports without "
                "refusing)"
            )
        return {
            "maximum_open_water_evaporation_day_kg_m2": running,
            "maximum_open_water_evaporation_last_day_kg_m2": last,
            "open_water_evaporation_exceeds_ceiling": float(
                max(running, last) > ceiling),
        }

    def _watched_column(self, batch, watched, value) -> str:
        """Where the watch's largest column sits, for the refusal."""
        xp = batch.xp
        flat = int(self._host(xp, xp.argmax(watched.reshape(-1))))
        row, column = divmod(flat, int(watched.shape[-1]))
        where = f"column {column} of row {row} of this band"
        lat = batch.arrays.get("latitude_deg")
        lon = batch.arrays.get("longitude_deg")
        if lat is not None and lon is not None:
            where += (
                f" ({float(self._host(xp, lat.reshape(-1)[flat])):.2f} deg latitude, "
                f"{float(self._host(xp, lon.reshape(-1)[flat])):.2f} deg longitude)")
        return where

    def _energy_column(self, batch):
        xp = batch.xp
        atmosphere = (
            DRY_AIR_CP * batch.arrays["temperature"]
            * batch.arrays["dp"] / GRAVITY_M_S2
        ).sum(axis=0)
        surface = (
            batch.surface.heat_capacity_j_m2_k
            * batch.surface.temperature_k
        )
        return atmosphere + surface

    def _radiation_diagnostics(self, surface, arrays, metadata):
        """Grid-mean radiation readings under the reference suite's names.

        Diagnostics only; nothing here feeds back into the physics.  The
        harness radiation instrument reads ``mean_outgoing_longwave_w_m2``
        from the result contract, so the names match the reference suite's
        exactly.  ``olr`` is the held RRTMGP top-of-atmosphere upward
        longwave plane, persisted between radiation buckets, so the reading
        is defined on every call, not only on calls where radiation was
        due.  Net surface radiation mirrors the reference formula: absorbed
        shortwave (``gsw`` is sw_down - sw_up at the surface) plus absorbed
        downward longwave minus the surface's own emission.

        Read over the WHOLE surface and namespace, after the bands of a
        call have all been written into them (:meth:`finish`): every
        reading is a flat mean over the globe's plane, which is the same
        plane whatever the band count.
        """

        return self._radiation_readings(
            _planes_to_host(self._radiation_planes(surface, arrays)), metadata)

    #: The plane-derived radiation readings, in the order the readings
    #: dict carries them.
    _RADIATION_PLANE_READINGS = (
        "mean_outgoing_longwave_w_m2",
        "mean_net_surface_radiation_w_m2",
        "mean_toa_upward_shortwave_w_m2",
        "mean_toa_downward_shortwave_w_m2",
        "mean_surface_upward_longwave_w_m2",
        "mean_total_cloud_cover",
    )

    @staticmethod
    def _radiation_planes(surface, arrays) -> list:
        return [
            arrays["olr"], arrays["gsw"], arrays["glw"], surface.emissivity,
            surface.temperature_k, arrays["swupt"], arrays["swdnt"],
            arrays["lwupb"], arrays["cldfra_total"],
        ]

    @staticmethod
    def _radiation_readings(host_planes, metadata) -> dict:
        """The readings from the nine planes' host copies (in
        :meth:`_radiation_planes` order), exactly as the immediate read
        formed them."""
        hosted = iter(host_planes)

        def plane():
            return np.asarray(next(hosted), dtype=np.float64)

        olr = plane()
        gsw = plane()
        glw = plane()
        emissivity = plane()
        skin = plane()
        net_surface = (
            gsw + emissivity * glw
            - emissivity * STEFAN_BOLTZMANN * skin**4
        )
        readings = {
            "mean_outgoing_longwave_w_m2": float(np.mean(olr)),
            "mean_net_surface_radiation_w_m2": float(np.mean(net_surface)),
            # The held budget carriers and the coupling's size bounding
            # (native_state, native_runtime _radiation_step): grid means
            # of the persisted planes, the call count and the last
            # radiation call's bounding record flattened under its field
            # names, so the run's diagnostics say how often the cloud
            # optics ran outside its tables.
            "mean_toa_upward_shortwave_w_m2": float(np.mean(plane())),
            "mean_toa_downward_shortwave_w_m2": float(np.mean(plane())),
            "mean_surface_upward_longwave_w_m2": float(np.mean(plane())),
            "mean_total_cloud_cover": float(np.mean(plane())),
            "radiation_calls": float(metadata.get("radiation_calls", 0)),
        }
        bounding = metadata.get("radiation_size_bounding_last")
        if isinstance(bounding, dict):
            readings.update({
                f"radiation_size_bounding_{key}": float(value)
                for key, value in bounding.items()
            })
        return readings

    # -- readings whose host arithmetic is deferred -------------------------
    #
    # MEASURED 2026-11-16 (T383, RTX PRO 6000, nsys, steps 7-30): the card
    # sat idle 64 ms a step after the call's plane reads, while the host
    # copied the planes and walked them in numpy -- 6.5 % of the step.  The
    # model's step (MoistHybridModel.step) sets ``defer_host_readings`` for
    # its own calls: ``finish`` then snapshots the planes on the device,
    # starts their copy into pinned host memory on the stream and returns
    # the diagnostics with those readings' keys in place and their values
    # pending; ``resolve_pending_readings`` (called by the step where the
    # host would otherwise wait on the card, and always before it returns)
    # waits for the copy and does the same numpy arithmetic on the same
    # bytes, filling the same dict.  Same numbers; every other caller of
    # ``finish`` takes the immediate path.

    defer_host_readings = False

    def _pending_readings(self):
        pending = getattr(self, "_pending_host_readings", None)
        if pending is None:
            pending = []
            self._pending_host_readings = pending
        return pending

    def resolve_pending_readings(self) -> None:
        pending = self._pending_readings()
        while pending:
            pending.pop(0)()

    @staticmethod
    def _start_host_copy(values):
        """Snapshot ``values`` (device planes) on the device, one stack
        per dtype and shape, and start their copies into pinned host
        memory on the current stream; returns ``fetch()`` giving each
        plane's C-ordered host copy (the layout ``to_host`` gives it),
        waiting for the copies.  None when a value is not a cupy array
        (the caller then reads them at once)."""
        if not values or any(
                type(value).__module__.split(".", 1)[0] != "cupy"
                for value in values):
            return None
        import cupy
        import cupyx

        groups: dict[tuple, list[int]] = {}
        for index, value in enumerate(values):
            groups.setdefault((str(value.dtype), tuple(value.shape)), []).append(index)
        copies = []
        for indices in groups.values():
            stacked = cupy.stack([values[index] for index in indices])
            host = cupyx.empty_pinned(stacked.shape, dtype=stacked.dtype)
            stacked.get(out=host, blocking=False)
            # ``stacked`` is kept with its copy so its device memory
            # outlives the transfer (the stream orders any reuse after it
            # anyway).
            copies.append((indices, stacked, host))
        done = cupy.cuda.Event(block=False, disable_timing=True)
        done.record()

        def fetch():
            done.synchronize()
            out = [None] * len(values)
            for indices, _stacked, host in copies:
                for position, index in enumerate(indices):
                    out[index] = host[position]
            return out

        return fetch

    def _defer_radiation_readings(self, diagnostics, surface, arrays, metadata):
        """Put the radiation readings' keys into ``diagnostics`` in their
        order and queue their values (note above); False when the planes
        cannot be deferred, so the caller reads them at once."""
        fetch = self._start_host_copy(self._radiation_planes(surface, arrays))
        if fetch is None:
            return False
        bounding = metadata.get("radiation_size_bounding_last")
        bounding_metadata = {
            "radiation_calls": metadata.get("radiation_calls", 0),
            "radiation_size_bounding_last":
                dict(bounding) if isinstance(bounding, dict) else bounding,
        }
        placeholder = self._radiation_readings_shape(bounding_metadata)
        for key, value in placeholder.items():
            diagnostics[key] = value

        def resolve():
            diagnostics.update(
                self._radiation_readings(fetch(), bounding_metadata))

        self._pending_readings().append(resolve)
        return True

    def _radiation_readings_shape(self, metadata) -> dict:
        """The readings dict's keys in order, the metadata-derived values
        filled and the plane-derived ones None until resolved."""
        shape = {name: None for name in self._RADIATION_PLANE_READINGS}
        shape["radiation_calls"] = float(metadata.get("radiation_calls", 0))
        bounding = metadata.get("radiation_size_bounding_last")
        if isinstance(bounding, dict):
            shape.update({
                f"radiation_size_bounding_{key}": float(value)
                for key, value in bounding.items()
            })
        return shape

    def _size_bounding_record(self, band_metadata, planes, metadata_in):
        """The radiation size-bounding record of a call whose radiation
        ran, assembled over the globe.

        The counts are exact integers and add across the bands as they
        are.  The six fractions are ratios of whole-grid path sums, so
        they are formed once here from the per-column sums the radiation
        handed back (rrtmgp.size_bounding_column_sums), assembled into the
        globe's planes by the caller: the plane's flat sum is the same
        number whatever the band count.  This two-stage sum (layers per
        column, then the plane) is not the one-call flat sum over every
        cell bit for bit, which is the one seam this form has against the
        record the pre-banded tree wrote; the record enters the
        checkpoint's metadata, not its arrays.
        """
        records = [m.get("radiation_size_bounding_last") for m in band_metadata]
        if not all(isinstance(r, dict) for r in records):
            return None, metadata_in.get("radiation_size_bounding_sum")
        last: dict[str, object] = {}
        for name in records[0]:
            if name.endswith("fraction"):
                continue
            last[name] = int(sum(int(r[name]) for r in records))
        names: list[str] = []
        for part, whole in self._SIZE_BOUNDING_FRACTIONS.values():
            for name in (part, whole):
                if name in names:
                    continue
                if planes.get(self._SIZE_BOUNDING_PLANE + name) is None:
                    raise ValueError(
                        f"the radiation ran and no {name!r} path-sum plane "
                        "came back with the bands; the size-bounding record "
                        "cannot be formed over the globe without it"
                    )
                names.append(name)
        # The path-sum planes come to the host in one transfer per dtype
        # and shape (one synchronisation each before); the same host
        # arrays and the same numpy sums.
        hosted = _planes_to_host(
            [planes[self._SIZE_BOUNDING_PLANE + name] for name in names])
        sums = {
            name: np.float32(np.sum(
                np.asarray(value, dtype=np.float32), dtype=np.float32))
            for name, value in zip(names, hosted)
        }
        for name, (part, whole) in self._SIZE_BOUNDING_FRACTIONS.items():
            if float(sums[whole]) > 0.0:
                value = sums[part] / np.maximum(sums[whole], np.float32(1.0e-30))
            else:
                value = np.float32(0.0)
            last[name] = float(value)
        running = metadata_in.get("radiation_size_bounding_sum")
        total = {
            key: (0 if running is None else running.get(key, 0)) + value
            for key, value in last.items()
        }
        return last, total

    def _stratospheric_floor_pull(self, batch, dt_s: float) -> float:
        """One-sided pull toward the stratospheric floor, in theta.

        Same scaffold as reference.py _stratospheric_floor_pull.  Off by
        default since 2026-10-05: the top-sag death it was installed for
        does not reproduce in a 240 h floor-off run on this tree (the
        measurement is on the options), so it runs only in an arm that
        turns it on, at the 5 hPa reach.  Points above
        stratospheric_floor_pa colder than the floor
        gain max(floor - T, 0) * dt / tau per call; nothing is ever cooled,
        nothing at or above the floor is touched.  The added enthalpy is
        measured and returned as the column plane (J/m2 this call, one
        value per column) so every run carries its own bill in the
        receipts: the grid mean is taken once over the whole plane in
        :meth:`finish`.  None with the floor off.
        """
        floor_k = float(self.options.stratospheric_floor_k)
        if floor_k <= 0.0:
            return None
        xp = batch.xp
        theta = batch.arrays["theta"]
        exner = batch.arrays["exner"]
        cold = xp.maximum(floor_k - theta * exner, 0.0)
        pull = xp.where(
            batch.arrays["p_full"] < float(self.options.stratospheric_floor_pa),
            cold * (float(dt_s) / float(self.options.stratospheric_relaxation_time_s)),
            xp.float32(0.0),
        )
        batch.arrays["theta"] = xp.ascontiguousarray(theta + pull / exner)
        # Keep the runtime's temperature = theta * exner invariant, so the
        # energy advisory measures the floor's enthalpy like any other term.
        batch.arrays["temperature"] = xp.ascontiguousarray(
            batch.arrays["theta"] * exner
        )
        heating = (
            pull * batch.arrays["dp"] * (DRY_AIR_CP / GRAVITY_M_S2)
        ).sum(axis=0)
        points = int(self._host(xp, (pull > 0.0).sum()))
        return heating, points

    def _validate_result(self, batch):
        xp = batch.xp
        prognostics = ("u", "v", "theta", *WATER_SPECIES, *NUMBER_MOMENTS)
        bounded = (*WATER_SPECIES, *NUMBER_MOMENTS)
        surface = batch.surface.arrays()
        # Every reduction runs where the arrays live and the scalars cross
        # to the host in ONE read: the finiteness flags of the thirteen
        # prognostic volumes and the surface fields, and the minima of
        # the eleven bounded volumes.  Reducing the minima on the host
        # copied every volume back first (eleven volumes, 47 MB each at
        # T255, 611 MB per physics call), measured as the largest
        # device-to-host traffic of the step, and the per-array reads
        # were twenty-four synchronisations per call (profile
        # 2026-09-04).  Same values (a minimum and an all-finite flag are
        # exact in either place), same checks in the same order.
        #
        # On the card the fourteen volumes are read in ONE launch
        # (batched_reductions.validate_and_clip): each volume once, the
        # finiteness flag, the bounded minima and the clip at zero in the
        # same pass, the clip written in place where it changes a word.
        # The readings are exact in any order and the clip is the function
        # ``xp.maximum`` evaluates, so the checks read the same numbers and
        # the volumes hold the same bits; the clip of a call that is then
        # refused lands on a batch the refusal discards.
        volumes = [batch.arrays[name] for name in prognostics]
        clipped_in_place = self._result_check_in_place(xp, volumes)
        if clipped_in_place:
            from ..batched_reductions import validate_and_clip

            nonfinite, clip_minima = validate_and_clip(
                xp, volumes, [name in bounded for name in prognostics])
            finite = [nonfinite == 0]
            if surface:
                finite.append(xp.stack([xp.all(xp.isfinite(value))
                                        for value in surface.values()]))
            minima = [clip_minima[[prognostics.index(name) for name in bounded]]]
            readings = self._host(xp, xp.concatenate([
                xp.concatenate(finite).astype(xp.float64),
                xp.concatenate(minima).astype(xp.float64),
            ]))
            nfinite = len(prognostics) + len(surface)
        else:
            finite = [xp.all(xp.isfinite(batch.arrays[name])) for name in prognostics]
            finite += [xp.all(xp.isfinite(value)) for value in surface.values()]
            minima = [xp.min(batch.arrays[name]) for name in bounded]
            readings = self._host(xp, xp.concatenate([
                xp.stack(finite).astype(xp.float64),
                xp.stack(minima).astype(xp.float64),
            ]))
            nfinite = len(finite)
        del volumes
        finite_host = readings[:nfinite] != 0.0
        minima_host = dict(zip(bounded, readings[nfinite:]))
        for index, name in enumerate(prognostics):
            if not bool(finite_host[index]):
                raise FloatingPointError(
                    f"native physics produced non-finite {name}: {self._non_finite_column(batch, name)}"
                )
            if name in bounded:
                minimum = float(minima_host[name])
                tolerance = -1.0e-7 if name in WATER_SPECIES else -1.0e-2
                if minimum < tolerance:
                    raise FloatingPointError(
                        f"native physics produced negative {name}: {minimum:.9g}"
                    )
                if not clipped_in_place:
                    batch.arrays[name] = xp.maximum(batch.arrays[name], 0.0)
        for index, name in enumerate(surface):
            if not bool(finite_host[len(prognostics) + index]):
                raise FloatingPointError(
                    f"native physics produced non-finite surface field {name}"
                )

    @staticmethod
    def _result_check_in_place(xp, volumes) -> bool:
        """Whether :meth:`_validate_result` reads and clips ``volumes`` in
        one launch (batched_reductions.validate_and_clip): CuPy, float32,
        C-contiguous, one shape, no two volumes the same memory.  Otherwise
        each volume is read and clipped by its own array expressions."""
        return (
            getattr(xp, "__name__", "") == "cupy"
            and all(np.dtype(value.dtype) == np.float32
                    and bool(value.flags.c_contiguous)
                    and tuple(value.shape) == tuple(volumes[0].shape)
                    for value in volumes)
            and len({int(value.data.ptr) for value in volumes}) == len(volumes)
        )

    def _non_finite_column(self, batch, name: str) -> str:
        """Where a non-finite prognostic sits, for the refusal's message (the
        failure path only: a state that dies in the physics of one member of
        a cycle left nothing on disk that said which column, so the death was
        not reproducible).  The count of non-finite values and columns, the
        first such column (index, latitude, longitude, the levels affected)
        and the finite range of the same volume in that column."""
        try:
            xp = batch.xp
            arr = batch.arrays[name]
            bad = ~xp.isfinite(arr)
            total = int(self._host(xp, bad.sum()))
            if arr.ndim < 2:
                return f"{total} non-finite values"
            # (nlev, ...) whatever the trailing layout: one column per trailing index.
            arr = arr.reshape(arr.shape[0], -1)
            bad = bad.reshape(bad.shape[0], -1)
            bad_cols = bad.any(axis=0)
            ncols = int(self._host(xp, bad_cols.sum()))
            col = int(self._host(xp, xp.argmax(bad_cols)))
            levels = np.nonzero(np.asarray(self._host(xp, bad[:, col])))[0]
            where = ""
            lat = batch.arrays.get("latitude_deg")
            lon = batch.arrays.get("longitude_deg")
            if lat is not None and lon is not None:
                where = (f", {float(self._host(xp, lat.reshape(-1)[col])):.2f} deg latitude "
                         f"{float(self._host(xp, lon.reshape(-1)[col])):.2f} deg longitude")
            column = np.asarray(self._host(xp, arr[:, col]), dtype=np.float64)
            finite = column[np.isfinite(column)]
            span = (f"; the finite levels of that column read {finite.min():.6g} to {finite.max():.6g}"
                    if finite.size else "; no level of that column is finite")
            ps = ""
            p_half = batch.arrays.get("p_half")
            if p_half is not None:
                ps = f"; surface pressure there {float(self._host(xp, p_half.reshape(p_half.shape[0], -1)[-1, col])):.1f} Pa"
            return (f"{total} values in {ncols} of {int(arr.shape[1])} columns, the first at column {col}{where}, "
                    f"levels {levels.min()} to {levels.max()} of {int(arr.shape[0])}{span}{ps}")
        except Exception as exc:  # noqa: BLE001 - the diagnosis must never hide the refusal
            return f"(the column could not be named: {type(exc).__name__}: {exc})"

    def step(self, exchange: PhysicsExchange) -> PhysicsResult:
        prof = profiler_of(self)
        exchange.validate()
        xp = self._array_module()
        if self._runtime is None:
            # An option run in the engine (Noah-MP, SAS, NSCV, the GSL drag,
            # ...) is refused by name on an engine that lacks it, before any
            # state is allocated (physics_suites.ENGINE_REQUIREMENTS).
            from .physics_suites import refuse_missing_engine

            refuse_missing_engine(self.options)
        with prof.section("batch_in"):
            batch = NativeColumnBatch.from_exchange(exchange, xp)
        # All subsequent writes are to this copy and to a copied PhysicsState.
        # ONE persistent copy per call: the runtime works on the same
        # object the before-water ledger read, which is the untouched
        # initialisation the runtime would have rebuilt from the same
        # batch (same seeds, same arrays), so the reading is the same and
        # a second whole namespace (1.5 GiB at T533 with 40 levels) no
        # longer sits beside the working one through the call.
        with prof.section("ledger_before"):
            persistent = PersistentNativeState(
                batch, self.options,
                consume=bool(getattr(self, "consume_input_namespace", False)))
            # The atmosphere's column water is read once here and handed to
            # the runtime, whose PBL booking reads the same unchanged state
            # (NativePhysicsRuntime.run).
            atmosphere_water = batch.atmospheric_water_kg_m2()
            before_water = self._water_column(
                batch, persistent, atmosphere=atmosphere_water)
            before_energy = self._energy_column(batch)
            # The reservoir as the call received it, for the open-water
            # exchange account (one plane; only when the namespace books it).
            reservoir_before = (
                batch.surface.water_kg_m2.copy()
                if OCEAN_EXCHANGE_NAME in persistent.arrays else None
            )
        if self._runtime is None:
            self._runtime = NativePhysicsRuntime(
                self.options, modules=self._modules
            )
        self._runtime.observer = self.observer
        self._runtime.profiler = self.profiler
        self._runtime.orographic_statistics = self.orographic_statistics
        self._runtime.offer_atmospheric_water(batch, atmosphere_water)
        del atmosphere_water
        persistent, schedule = self._runtime.run(
            batch, self._native_cfg(exchange.dt_s), persistent=persistent
        )
        with prof.section("validate"):
            self._validate_result(batch)
        closure = prof.section("ledger_after")
        closure.__enter__()
        floor = self._stratospheric_floor_pull(batch, exchange.dt_s)
        floor_heating, floor_points = (None, 0) if floor is None else floor
        floor_weight = None
        if floor_heating is not None:
            floor_weight = xp.cos(xp.deg2rad(
                batch.arrays["latitude_deg"].astype(xp.float64)))
        after_water = self._water_column(batch, persistent)
        water_residual = after_water - before_water
        # The closure's three readings (the largest residual, the overdraft
        # test, the largest energy change) are reduced where the planes
        # live and cross to the host in ONE read, where they were three
        # synchronisations and two whole planes copied back.  A maximum of
        # absolute values and an any() are exact wherever they run, so the
        # numbers are the same; the overdraft is still refused before the
        # call returns, with the same message.  The clip below runs before
        # the refusal now, on a batch the refusal then discards.
        residual_peak = xp.max(xp.abs(water_residual))
        # Close only the measured local accounting residual.  This is explicit
        # and finite; it is not a silent atmospheric clip or an infinite store.
        batch.surface.water_kg_m2 -= xp.asarray(
            water_residual, dtype=batch.surface.water_kg_m2.dtype
        )
        if reservoir_before is not None:
            # Open water is not a finite store: everything the call moved
            # through the reservoir on an ocean, lake or sea-ice column (the
            # runtime's flux and fallout bookings and the closure above) is
            # handed to the signed exchange account and the reservoir there
            # keeps the value it entered with, so the refusal below can
            # only fire on land.  Same closed column, same atmosphere.
            book_open_water_exchange(
                batch.surface, persistent.arrays, reservoir_before, xp
            )
            del reservoir_before
            evaporation_watch = self._open_water_evaporation(
                batch, persistent, exchange.dt_s)
        else:
            evaporation_watch = {}
        overdraft = xp.any(batch.surface.water_kg_m2 < -1.0e-7)
        batch.surface.water_kg_m2 = xp.maximum(
            batch.surface.water_kg_m2, 0.0
        )
        after_energy = self._energy_column(batch)
        energy_change = after_energy - before_energy
        readings = self._host(xp, xp.stack([
            xp.asarray(residual_peak, dtype=xp.float64),
            xp.asarray(overdraft, dtype=xp.float64),
            xp.asarray(xp.max(xp.abs(energy_change)), dtype=xp.float64),
        ]))
        if bool(readings[1] != 0.0):
            raise FloatingPointError(
                "native physics water closure exceeds the explicit surface reservoir"
            )
        maximum_water_residual = float(readings[0])
        maximum_energy_change = float(readings[2])
        del before_water, after_water, water_residual, before_energy
        del after_energy, energy_change
        closure.__exit__(None, None, None)
        out = prof.section("batch_out")
        out.__enter__()
        # Nothing below reads the batch's diagnostic volumes (the radiation
        # readings come from the persistent planes and the surface), so
        # they are released before the prognostics are copied back out and
        # the prognostics themselves are released one by one as they go:
        # memory only, the end of a physics call otherwise held the whole
        # batch beside its whole return (4.2 + 2.7 GiB at T533 float32).
        for name in (
            "p_full", "dp", "exner", "temperature", "virtual_temperature",
            "p_half", "omega_half", "terrain_height_m", "latitude_deg",
            "longitude_deg",
        ):
            batch.arrays.pop(name, None)
        prognostics = batch.global_prognostics(consume=True)
        # The readings that are a flat reduction over the globe's plane
        # (the radiation means, the floor's grid-mean heating, the
        # size-bounding fractions) are NOT formed here, on this batch's
        # rows: the planes go back unreduced and :meth:`finish` reduces
        # each once over the assembled globe.
        planes: dict[str, object] = {}
        if floor_heating is not None:
            planes[self._FLOOR_PLANE] = floor_heating
            planes[self._FLOOR_WEIGHT_PLANE] = floor_weight
        bounding_columns = self._runtime.last_radiation_bounding_columns
        if bounding_columns is not None:
            for name, plane in bounding_columns.items():
                planes[self._SIZE_BOUNDING_PLANE + name] = plane
        diagnostics = {
            **schedule,
            "maximum_native_water_residual_kg_m2": maximum_water_residual,
            "native_water_residual_exceeds_tolerance": float(
                maximum_water_residual > self.options.water_fix_tolerance_kg_m2
            ),
            "maximum_native_energy_change_j_m2": maximum_energy_change,
            "native_energy_change_exceeds_advisory": float(
                maximum_energy_change > self.options.energy_change_advisory_j_m2
            ),
            "maximum_local_water_repair_kg_m2": maximum_water_residual,
            # How many grid points the floor warmed this call (zero with
            # it off): with the heating, the floor's bill on every call.
            "stratospheric_floor_points": float(floor_points),
        }
        if floor_heating is None:
            diagnostics["mean_stratospheric_floor_heating_j_m2"] = 0.0
        diagnostics.update(evaporation_watch)
        out.__exit__(None, None, None)
        result = PhysicsResult(
            **prognostics,
            surface=batch.surface.copy(),
            physics_state=persistent.export(),
            diagnostics=diagnostics,
            adapter_receipt=self.identity,
            planes=planes,
        )
        if exchange.band is None:
            # The whole grid, handed over by a harness or a test rather
            # than by the model's band loop: the one result is the call.
            return finish_alone(self, exchange, result)
        return result

    def finish(self, band_diagnostics, band_metadata, planes, surface,
               physics_state, *, metadata_in, columns=None, dt_s=None):
        """The call's diagnostics and namespace metadata from its bands'.

        ``band_diagnostics`` and ``band_metadata`` are each band's
        ``PhysicsResult.diagnostics`` and ``.physics_state.metadata`` in
        band order; ``planes`` the globe's assembled planes under the names
        the bands returned them; ``surface`` and ``physics_state`` the
        whole surface and namespace the bands were written into;
        ``metadata_in`` the namespace metadata the call started from.
        One band is the whole grid and takes the same path.
        """
        rules = dict(self.DIAGNOSTIC_MERGE)
        for values in band_diagnostics:
            for name in values:
                if name.startswith("cumulus_") and name != "cumulus_active":
                    rules.setdefault(name, COLUMN_MEAN)
        diagnostics = merge_band_scalars(
            band_diagnostics, rules, columns=columns,
            what="native physics diagnostic")
        metadata = merge_band_metadata(band_metadata, self.METADATA_MERGE)
        if bool(diagnostics.get("radiation_due", False)):
            last, total = self._size_bounding_record(
                band_metadata, planes, metadata_in)
        else:
            last = metadata_in.get("radiation_size_bounding_last")
            total = metadata_in.get("radiation_size_bounding_sum")
        metadata["radiation_size_bounding_last"] = (
            None if last is None else dict(last))
        metadata["radiation_size_bounding_sum"] = (
            None if total is None else dict(total))
        defer = bool(self.defer_host_readings)
        if not (defer and self._defer_radiation_readings(
                diagnostics, surface, physics_state.arrays, metadata)):
            diagnostics.update(self._radiation_diagnostics(
                surface, physics_state.arrays, metadata))
        heating = planes.get(self._FLOOR_PLANE)
        if heating is not None:
            # The area mean over the whole globe, J/m2 this call.
            # (Both planes in one transfer when they share a layout.)
            pair = [planes[self._FLOOR_WEIGHT_PLANE], heating]

            def floor_mean(host_pair):
                weight = np.asarray(host_pair[0], dtype=np.float64)
                return float(
                    (np.asarray(host_pair[1], dtype=np.float64) * weight).sum()
                    / weight.sum())

            name = "mean_stratospheric_floor_heating_j_m2"
            fetch = self._start_host_copy(pair) if defer else None
            if fetch is None:
                diagnostics[name] = floor_mean(_planes_to_host(pair))
            else:
                diagnostics[name] = None

                def resolve(fetch=fetch, name=name):
                    diagnostics[name] = floor_mean(fetch())

                self._pending_readings().append(resolve)
        if self.observer is not None and hasattr(self.observer, "close_call"):
            self.observer.close_call(
                self._xp if self._xp is not None else self._array_module())
        return diagnostics, metadata


__all__ = [
    "ArwenCudaColumnSuite", "CUMULUS_SLOT", "NATIVE_COMPONENT_ORDER",
    "native_component_order",
]
