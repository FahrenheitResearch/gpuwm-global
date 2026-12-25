"""Real-analysis initial state for Arwen Global.

Builds the moist hybrid cold start from a decoded global analysis, replacing
nothing about the model: the return contract is identical to
``analytic_initial_state`` plus a provenance document for the run receipt.

The decode is the engine's, reached through
:mod:`arwen_global.mapped_source_compat` rather than by calling
``gpuwm.mapped_source.decode_mapped_source`` here.  That module is where the
two published-engine differences that stop a real-analysis run are
translated -- where the frame stream's scratch is placed, and the one mapping
rule a published validator narrowed -- and it records both in a receipt block
this function carries into the provenance under ``decode``.  A run therefore
states how it was obtained instead of leaving a reader to infer it from a
version number.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

from arwen_global.spectral.orography_filter import filter_orography_coefficients
from arwen_global.spectral.vector import VorticityDivergenceOperator

from .corrections import enabled
from .constants import GRAVITY_M_S2, KAPPA, REFERENCE_PRESSURE_PA
from .state import ArwenGlobalState, MoistHybridState, PhysicsState, SurfaceState
from .surface_seeding import (
    SEEDED_ANALYSIS_FIELDS, land_ice_initial_skin_node,
    sea_ice_initial_soil_temperature, seed_surface_from_analysis,
)
from .lnps_reference import LNPS_REFERENCE, lnps_from_anomaly_coefficients

DRY_AIR_GAS_CONSTANT = 287.0
#: The surface groups a secondary analysis of the same valid time may
#: supply when the primary product lacks any field of the group.  A group
#: is taken WHOLE from one source: the seeding reads sea-ice concentration
#: with its thickness and snow water with its depth as pairs (a density
#: check settles the snow unit by value), and a pair read half from each
#: product would be checked against itself.  Nothing atmospheric is ever
#: filled: temperature, humidity, wind, surface pressure and terrain are
#: the analysis, and a product lacking one is not an initial state.
FILL_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("soil", ("soil_temperature", "volumetric_soil_moisture")),
    ("snow", ("snow_water_equivalent", "snow_depth")),
    ("sea_ice", ("sea_ice_fraction", "sea_ice_thickness")),
)
_ATMOSPHERIC_FIELDS = (
    "air_temperature", "specific_humidity", "eastward_wind",
    "northward_wind", "surface_pressure", "terrain_height",
)
_REQUIRED_FIELDS = (
    "air_temperature",
    "specific_humidity",
    "eastward_wind",
    "northward_wind",
    "surface_pressure",
    "terrain_height",
    "skin_temperature",
    "land_fraction",
    "soil_temperature",
    "volumetric_soil_moisture",
    # The cold-start surface seeding (surface_seeding.py): sea ice and
    # snow are read from the analysis, never zero-filled.
    *SEEDED_ANALYSIS_FIELDS,
)
#: Noah's snow store, depth and cover flag in the physics namespace
#: (native_state.PersistentNativeState seeds its own from these when the
#: cold state carries them), from the seeded planes of the same name.
_NOAH_SNOW_ARRAYS = (
    ("noah_snow", "snow_water_kg_m2"),
    ("noah_snowh", "snow_depth_m"),
    ("noah_snowc", "snow_cover"),
)


#: This package's own copy of the source mappings the model names.
#:
#: A source is metadata by rule, so a mapping belongs in the ENGINE's
#: authority table and that is where this resolver looks first.  It is not
#: where a published engine has them: gpuwm 2.7.0's `gpuwm/authorities/`
#: carries none of the six this model reads, so every shipped GDAS
#: experiment refused at its first door with `found 0 (none)`, and the ATMS
#: columns, the radiation reference cover and both surface-energy products
#: had no mapping document to read (the flux ladder reads its one as a
#: selector table rather than decoding through it, and needs it just as
#: much).  Waiting for the engine to take the rows
#: is not a shipping state, so the bytes ride here too, unchanged, and
#: retire themselves: the day the engine publishes a row, the engine's copy
#: is the one that answers and this one is never opened.
PACKAGE_AUTHORITIES_DIR = Path(__file__).resolve().parent / "data" / "authorities"

#: Mappings this package WRITES, as opposed to the engine rows it carries
#: above.  The ERA5 global analysis (`era5_analysis`) is decoded through a
#: NetCDF mapping no engine tree has, and its decode is completed here, so
#: it cannot be a byte copy of an engine row and the re-cut, which rewrites
#: ``data/authorities`` from the engine tree, must not own it.  It answers
#: after the engine's table like the carried copies do, and with them: a
#: spec matching a file in both package directories is refused as ambiguous.
PACKAGE_OWN_MAPPINGS_DIR = Path(__file__).resolve().parent / "data" / "package-mappings"


class MappingResolution(NamedTuple):
    """One resolved mapping file, and which table answered for it."""

    #: The file to hand the decoder.
    path: Path
    #: ``"engine"``, ``"package"`` or ``"path"`` (the caller named a file).
    origin: str
    #: The engine's copy, when its table carries this mapping.
    engine_path: Path | None
    #: This package's copy, when it carries this mapping.
    package_path: Path | None


class MappingTablesDisagree(ValueError):
    """Both authority tables carry one spec, with different bytes.

    Its own class rather than a message to match, because
    ``gpuwm-global doctor`` prints a different row for it than for a spec
    NEITHER table answers, and telling a reader "no authority table answers
    it" when both answered and disagreed sends them looking for a missing
    file instead of a moved one.  A ``ValueError`` still, so every caller
    that refuses on the resolver's word keeps refusing.
    """


def _engine_authorities_dir() -> Path:
    """The engine's ``authorities`` directory, resolved through the engine.

    It used to be reached as ``Path(__file__).parent.parent / "authorities"``,
    which was true only while this package lived inside ``gpuwm/``.  From a
    distribution of its own that expression names ``site-packages/authorities``
    and matches nothing, so every bare source id fails to resolve and a run
    dies before it allocates.  Asking ``gpuwm`` where it is keeps the source
    table in one place, which is what a bare id is for.
    """
    import gpuwm

    return Path(gpuwm.__file__).resolve().parent / "authorities"


def _engine_authorities_table_label() -> str:
    try:
        return str(_engine_authorities_dir())
    except Exception as failure:  # pragma: no cover - a broken engine install
        return f"unavailable: {failure}"


def _authority_matches(directory: Path, spec: str) -> list[Path]:
    """Every mapping in ``directory`` a spec names, by file name or by id.

    Two spellings reach the callers and both are answered here, so that
    nobody answers one of them by hand.  A FILE NAME names one file
    exactly; a BARE ID is the family prefix a config carries and is
    globbed.  The suite once answered the id form by dropping its last
    segment, which turned ``gdas-global`` into ``gdas`` -- a family that
    matches three different products -- and reported a mapping present
    that nobody had asked for.
    """

    try:
        if not directory.is_dir():
            return []
    except OSError:  # pragma: no cover - an unreadable site-packages
        return []
    # BOTH QUESTIONS, IN THIS ORDER, FOR EITHER SPELLING.  The authority
    # tables hold two shapes of name: a file whose name ends at the id
    # (`rw-wps-gfs-pgrb2-0p25-cloud-cover.mapping.json`) and a file the
    # family glob finds (`rw-wps-gdas-global-analysis-grib2.mapping.json`
    # answers `gdas-global`).  Asking only one of the two reports a gap on a
    # table that carries the row: the glob alone misses the first shape,
    # because `rw-wps-rw-wps-gfs-pgrb2-0p25-cloud-cover-*` matches nothing,
    # and the file name alone misses the second.  Both spellings therefore
    # reach the same file, which is what lets `gpuwm-global doctor` and the
    # source registry label every row with its id while the readers that
    # open one by name -- `radiation_scorecard.REFERENCE_MAPPING`,
    # `microwave.columns.MAPPING_NAME` -- keep resolving, and it is why the
    # registry can publish the file name as an ALIAS of the id.
    stem = (spec[:-len(".mapping.json")] if spec.endswith(".mapping.json")
            else spec)
    named = directory / f"{stem}.mapping.json"
    if named.is_file():
        return [named]
    return sorted(directory.glob(f"rw-wps-{stem}-*.mapping.json"))


def _digest(path: Path) -> str:
    """The sha256 of one mapping file, as the run receipts record it."""

    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_analysis_mapping_row(spec: str) -> MappingResolution:
    """Resolve a mapping spec, saying which authority table answered.

    THE ORDER IS THE RULE, and it is why this package carrying a copy does
    not fork the source table.  THE ENGINE IS ASKED FIRST, every time, for
    every spec: the engine publishes the source table, adding a source is
    metadata rather than code, and the day a published engine carries one
    of these rows its copy is the one every command opens.  This package's
    copy answers only what the engine's table does not have, and
    ``gpuwm-global doctor`` prints which of the two answered each row.

    THE BREAKAGE THIS PREVENTS.  Two copies of one source mapping on one
    machine decide between them what a forecast was initialized from while
    every receipt records the same file name.  So when BOTH tables carry a
    spec and the bytes differ, this refuses by name rather than picking a
    winner: the engine's row has moved past the one this model was graded
    with, and continuing would grade a run against a source table nobody
    looked at.  Identical bytes are not a conflict -- that is the row
    having landed, and the engine's copy is returned.

    A spec that NAMES A PATH wins outright and comes back as
    ``origin="path"``, resolved to an absolute path so the receipt names a
    file a second machine can open: a caller who typed a path meant that
    file, and `./name` in a receipt names none.  Naming a
    path means a directory part, an absolute path, or the explicit ``./``
    spelling; a BARE mapping file name is not one, it is one of the two keys
    the authority tables answer, and it falls through to them whether or not
    a file of that name happens to sit in the working directory.

    THE BREAKAGE THAT DISTINCTION PREVENTS.  Four of the specs this package
    names in its own source are bare file names -- the ATMS columns, the
    radiation scorecard's reference cover, and the two doctor rows that
    print them.  While any existing file of that name won on the working
    directory alone, ``gpuwm-global microwave columns`` run from a directory
    a fetch had populated could decode through a document neither authority
    table publishes; the receipt would record a bare relative name, and the
    both-tables-differ refusal below could not fire, because only one table
    was ever asked.
    """

    candidate = Path(spec)
    named_a_path = (
        len(candidate.parts) > 1
        or candidate.is_absolute()
        or spec.startswith(("./", "../"))
        or (os.name == "nt" and spec.startswith((".\\", "..\\")))
    )
    if named_a_path:
        if candidate.exists():
            # RESOLVED, not as typed.  This path goes into the run receipt
            # beside the mapping digest, and `./name` recorded as `name` is
            # a receipt a second machine cannot follow: it names whatever
            # file of that name sits in whatever directory the reader
            # happens to be in.  The caller still gets the file they typed.
            return MappingResolution(candidate.resolve(), "path", None, None)
        # A spec that named a path named a file, and the file is not there.
        raise FileNotFoundError(f"analysis mapping {candidate} does not exist")

    try:
        engine_matches = _authority_matches(_engine_authorities_dir(), spec)
    except Exception:
        # The engine failing to import is a separate finding with its own
        # sentence (`gpuwm-global doctor`); it must not turn into "this
        # mapping does not exist".
        engine_matches = []
    package_matches = (_authority_matches(PACKAGE_AUTHORITIES_DIR, spec)
                       + _authority_matches(PACKAGE_OWN_MAPPINGS_DIR, spec))

    for matches, where in ((engine_matches, "the engine's authority table"),
                           (package_matches, "this package's carried copies")):
        if len(matches) > 1:
            names = ", ".join(path.name for path in matches)
            raise ValueError(
                f"analysis mapping id {spec!r} must match exactly one "
                f"authority mapping, found {len(matches)} ({names}) in "
                f"{where}; pass an explicit mapping path instead"
            )

    engine_path = engine_matches[0] if engine_matches else None
    package_path = package_matches[0] if package_matches else None
    if engine_path is None and package_path is None:
        raise ValueError(
            f"analysis mapping id {spec!r} must match exactly one authority "
            f"mapping, found 0 (none) in the engine's authority table "
            f"({_engine_authorities_table_label()}) or in this package's "
            f"carried copies ({PACKAGE_AUTHORITIES_DIR}); pass an explicit "
            "mapping path instead"
        )
    if engine_path is None:
        return MappingResolution(package_path, "package", None, package_path)
    if package_path is not None and (engine_path.read_bytes()
                                     != package_path.read_bytes()):
        # NAMED WITH DIGESTS, not just "they differ": the reader's next
        # question is whether the engine's row is one they have seen, and
        # a refusal that cannot be compared to a receipt is a dead end.
        raise MappingTablesDisagree(
            f"analysis mapping {spec!r} is carried twice with different "
            f"bytes: the engine's {engine_path} "
            f"(sha256 {_digest(engine_path)}) and this package's "
            f"{package_path} (sha256 {_digest(package_path)}).\n"
            "The engine publishes the source table and its row wins, but a "
            "row that has MOVED means a run decoded through it is not the "
            "run this model was graded against, and picking a winner "
            "silently is how that goes unnoticed.\n"
            "Install a gpuwm whose row matches, or name the mapping file "
            "you mean by path.")
    return MappingResolution(engine_path, "engine", engine_path, package_path)


def resolve_analysis_mapping(spec: str) -> Path:
    """Resolve a mapping spec to a mapping JSON path.

    A spec that names a path wins, and is refused by name when that path is
    not there.  Otherwise the spec is a bare source id or a bare mapping
    file name, answered by :func:`resolve_analysis_mapping_row`:
    the engine's authority table first, this package's carried copies
    second, so that adding a source stays declarative metadata rather than
    code and an engine that has taken the row is the one that answers.
    """

    return resolve_analysis_mapping_row(spec).path


class _FilledField:
    """One plane (or stack) of the composite frame with the name of the
    product it came from."""

    __slots__ = ("values", "source")

    def __init__(self, values, source: str):
        self.values = values
        self.source = source


class CompositeFrame:
    """The primary analysis frame with the surface groups it lacks taken
    from a secondary frame of the same valid time (``fill_frame``).

    Carries the primary's grid, levels, times and digests; ``fields``
    maps every name to an object with ``.values`` and ``.source``
    (``"primary"`` or ``"fill"``); ``fill`` is the receipt block naming
    every group's source and the reason.
    """

    def __init__(self, primary, fields: dict, fill: dict):
        self.latitude = primary.latitude
        self.longitude = primary.longitude
        self.vertical_kind = getattr(primary, "vertical_kind", "pressure")
        self.vertical_values = primary.vertical_values
        self.fields = fields
        self.fill = fill
        for name in ("mapping_sha256", "input_sha256", "source_cycle", "valid_time"):
            setattr(self, name, getattr(primary, name, None))
        # What the snow product says of its own pack travels with the snow
        # group: when the primary's snow is used, its bare sea ice
        # (era5_analysis.Era5Frame: ERA5 carries no snow on its sea-ice
        # points) stays true of the composite, so the seeding does not lay
        # the primary's land snow onto the ice.  Snow taken from the fill
        # states nothing and is read as GDAS is; a frame that does not say
        # (GDAS) adds nothing.
        if fill.get("groups", {}).get("snow", {}).get("source") == "primary":
            if hasattr(primary, "snow_on_sea_ice"):
                self.snow_on_sea_ice = primary.snow_on_sea_ice


class _TargetGrid:
    __slots__ = ("latitude_deg", "longitude_deg")

    def __init__(self, latitude_deg, longitude_deg):
        self.latitude_deg = latitude_deg
        self.longitude_deg = longitude_deg


def _onto_primary_grid(values: np.ndarray, source_lat, source_lon,
                       target_lat, target_lon) -> np.ndarray:
    """A secondary product's plane (or stack) on the primary product's
    grid.  Identical grids (the two 0.25-degree products differ only in
    latitude order and the longitude origin) are re-indexed exactly, mask
    included; otherwise the plane is bilinearly regridded with the weights
    renormalised over the finite corners, so a masked source point (a snow
    bitmap over water) stays masked where no finite corner reaches and
    never bleeds a NaN into a land column."""
    field = np.asarray(values, dtype=np.float64)
    slat = np.asarray(source_lat, dtype=np.float64)
    slon = np.asarray(source_lon, dtype=np.float64)
    tlat = np.asarray(target_lat, dtype=np.float64)
    tlon = np.asarray(target_lon, dtype=np.float64)
    same_lat = slat.size == tlat.size and (
        np.allclose(slat, tlat, atol=1.0e-9)
        or np.allclose(slat[::-1], tlat, atol=1.0e-9)
    )
    if same_lat and slon.size == tlon.size:
        # The longitude ring may start anywhere; find the source column
        # under the target's first column and require the rest to line up.
        offsets = np.mod(slon - tlon[0] + 180.0, 360.0) - 180.0
        shift = int(np.argmin(np.abs(offsets)))
        rolled = np.roll(slon, -shift)
        same_lon = abs(offsets[shift]) < 1.0e-9 and np.allclose(
            np.mod(rolled - tlon + 180.0, 360.0) - 180.0, 0.0, atol=1.0e-9
        )
    else:
        same_lon = False
    if same_lat and same_lon:
        if not np.allclose(slat, tlat, atol=1.0e-9):
            field = field[..., ::-1, :]
        if shift:
            field = np.roll(field, -shift, axis=-1)
        return field
    regrid = _global_regridder(slat, slon, _TargetGrid(tlat, tlon))
    finite = np.isfinite(field)
    weight = regrid(finite.astype(np.float64))
    total = regrid(np.where(finite, field, 0.0))
    out = np.full(total.shape, np.nan)
    np.divide(total, weight, out=out, where=weight > 1.0e-9)
    return out


#: How far (in source cells) a filled plane's bitmap is grown over the
#: primary product's land where the two land masks disagree: eight passes
#: of a 3 x 3 neighbourhood, two degrees on the 0.25-degree products.  A
#: primary-land point still masked beyond that reach lies inside water the
#: second product draws for more than two degrees around (the IFS calls
#: 98 such cells land on 2026-09-01 00Z where the GDAS snow bitmap is
#: water: inland lakes and shelf edges); it starts snow-free and the
#: receipt counts and locates it (``assumed_snow_free_points``).
COASTAL_FILL_PASSES = 8

#: The open-water skin's search reach, in analysis cells: a run water
#: column whose bilinear stencil holds none of the analysis's own water
#: points reads the analysis water values grown outward over its land this
#: many passes at most (the reach doubles from one pass until the stencil
#: is filled).  At 0.25 degrees, 512 passes cross any continent, so the
#: cap is a guarantee that the search ends, not a reach anything needs:
#: the GDAS 2026-09-30 12Z analysis on the T255 grid searched 220 columns
#: (Antarctic ice-shelf water the analysis calls land) and reached all of
#: them in 7 passes.
OPEN_WATER_SKIN_SEARCH_PASSES = 512


def open_water_skin_temperature(skin_src, land_src, regrid, open_water, *,
                                latitude_deg=None, longitude_deg=None):
    """The skin temperature of the run's open-water columns, from the
    analysis's OWN water points only.

    An open-water column starts from this skin and the ocean holds it for
    the whole run (no ocean model: Noah skips it, the surface layer reads
    it as the sea surface temperature; an inland lake's skin then follows
    its own surface energy budget, native_runtime._lake_surface_step), so
    that skin must be a water temperature.  The plain bilinear regrid of the analysis skin is not
    one wherever the run's land fraction calls a column water and the
    analysis calls a point of its stencil land: the stencil mixes in a
    land skin, at the analysis hour.  On the GDAS 2026-09-30 12Z analysis
    the north basin of Lake Turkana (4.45 N, 36.09 E, land fraction
    0.485) started at 321.1 K, the 15:00 desert ground around the lake,
    where the one analysis water point in its stencil read 300.8 K; held
    for the run, a 48 C saturated lake under the Turkana jet evaporated
    1.2e-3 kg/m2/s (about 3000 W/m2 latent) day and night, and the column
    drained its 500 kg/m2 surface reservoir by hour 117 ("native physics
    water closure exceeds the explicit surface reservoir").

    The rule is metgrid's masked interpolation of SST over the analysis
    land-sea mask (WPS METGRID.TBL, masked=land with search): the bilinear
    weights renormalised over the stencil's analysis water points
    (``land_src < 0.5``); a column whose stencil holds none reads the
    analysis water values grown outward over the analysis land
    (:func:`_grow_over_primary_land`, the 3 x 3 finite-neighbour mean)
    until its stencil is filled.  Land and sea-ice columns keep the plain
    regrid (Noah and the frozen-surface step integrate their skins from
    the first call).  ``open_water`` is the run's open-water plane
    (:func:`arwen_global.statics.water_columns`); ``latitude_deg`` and
    ``longitude_deg`` (the target grid's axes) only locate the record's
    largest changes.

    Returns ``(skin, record)``: the open-water skin plane (equal to the
    plain regrid everywhere else) and the provenance record that counts
    and locates what the rule changed.
    """
    skin_src = np.asarray(skin_src, dtype=np.float64)
    water_src = np.asarray(land_src, dtype=np.float64) < 0.5
    plain = regrid(skin_src)
    open_water = np.asarray(open_water, dtype=bool)
    weight = regrid(water_src.astype(np.float64))
    total = regrid(np.where(water_src, skin_src, 0.0))
    has_water = weight > 0.0
    skin = np.where(
        open_water & has_water, total / np.where(has_water, weight, 1.0), plain
    )
    need = open_water & ~has_water
    searched = int(np.count_nonzero(need))
    passes = 0
    if searched and water_src.any():
        grown = np.where(water_src, skin_src, np.nan)
        step = 1
        while True:
            grown, _filled, _left = _grow_over_primary_land(grown, ~water_src, step)
            passes += step
            values = regrid(grown)
            reached = need & np.isfinite(values)
            skin = np.where(reached, values, skin)
            need = need & ~reached
            if not need.any() or passes >= OPEN_WATER_SKIN_SEARCH_PASSES:
                break
            step = min(step * 2, OPEN_WATER_SKIN_SEARCH_PASSES - passes)
    unreached = int(np.count_nonzero(need))
    change = np.where(open_water, skin - plain, 0.0)
    order = np.argsort(np.abs(change), axis=None)[::-1][:5]
    rows, columns = np.unravel_index(order, change.shape)
    record = {
        "rule": (
            "open-water columns take the analysis skin over the analysis's "
            "own water points only: bilinear weights renormalised over the "
            "stencil's water points (land_fraction < 0.5 in the analysis), "
            "and a stencil with none reads the water values grown outward "
            "over the analysis land by the 3 x 3 finite-neighbour mean; "
            "land and sea-ice columns keep the plain bilinear regrid"
        ),
        "open_water_columns": int(np.count_nonzero(open_water)),
        "stencil_with_analysis_land": int(np.count_nonzero(
            open_water & has_water & (weight < 1.0 - 1.0e-12))),
        "searched_columns": searched,
        "search_passes": int(passes),
        "unreached_columns_kept_plain_regrid": unreached,
        "changed_by_more_than_1_k": int(np.count_nonzero(np.abs(change) > 1.0)),
        "largest_cooling_k": float(-min(0.0, float(change.min()))),
        "largest_warming_k": float(max(0.0, float(change.max()))),
        "largest_changes": [
            {"latitude_deg": None if latitude_deg is None else float(np.asarray(latitude_deg)[j]),
             "longitude_deg": None if longitude_deg is None else float(np.asarray(longitude_deg)[i]),
             "row": int(j), "column": int(i),
             "plain_regrid_k": float(plain[j, i]), "open_water_k": float(skin[j, i])}
            for j, i in zip(rows, columns) if change[j, i] != 0.0
        ],
    }
    return skin, record


def _unit_vectors(latitude_deg, longitude_deg):
    lat, lon = np.broadcast_arrays(
        np.deg2rad(np.asarray(latitude_deg, dtype=np.float64)),
        np.deg2rad(np.asarray(longitude_deg, dtype=np.float64)))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                     np.sin(lat)], axis=-1)


def land_only_regrid(values_src, land_src, regrid, target_land, *,
                     source_latitude_deg, source_longitude_deg,
                     target_latitude_deg, target_longitude_deg):
    """A land field (soil temperature, soil water, the land skin) on the
    run's land columns from the analysis's OWN land points only.

    WPS reads these over the analysis land-sea mask (METGRID.TBL.ARW:
    ST*/SM* masked=water, interp_mask=LANDSEA(0); SKINTEMP masked=both):
    the bilinear weights renormalised over the stencil's land points,
    ``regrid(where(land, v, 0)) / regrid(land)`` with ``land`` the source
    points of ``land_src >= 0.5`` where the value is finite (GDAS TSOIL is
    finite over sea ice, so the bitmap alone is not the land).  A target
    land column whose stencil holds no analysis land reads the nearest
    analysis land point (great-circle distance), metgrid's search for a
    point with no valid source in reach.  ``values_src`` is one plane or a
    layer stack on the source axes; ``target_land`` (the run's land
    columns) is one plane on the target axes.

    Returns ``(plane, weight, searched, unreached)``: the land-only value
    on the target land columns that have one and NaN everywhere else; the
    regridded land weight; the target land columns that had no analysis
    land in their stencil; and those of them the search could not fill (a
    layer with no analysis land at all).
    """
    values = np.asarray(values_src, dtype=np.float64)
    land = (np.asarray(land_src, dtype=np.float64) >= 0.5) & np.isfinite(values)
    weight = regrid(land.astype(np.float64))
    target = np.broadcast_to(np.asarray(target_land, dtype=bool), weight.shape)
    total = regrid(np.where(land, values, 0.0))
    has_land = weight > 0.0
    plane = np.where(target & has_land,
                     total / np.where(has_land, weight, 1.0), np.nan)
    need = target & ~has_land
    searched = need.copy()
    if need.any():
        source_lat = np.asarray(source_latitude_deg, dtype=np.float64)
        source_lon = np.asarray(source_longitude_deg, dtype=np.float64)
        source_xyz = _unit_vectors(source_lat[:, None], source_lon[None, :])
        target_xyz = _unit_vectors(
            np.asarray(target_latitude_deg, dtype=np.float64)[:, None],
            np.asarray(target_longitude_deg, dtype=np.float64)[None, :])
        stack = values.reshape((-1,) + values.shape[-2:])
        land_stack = land.reshape(stack.shape)
        need_stack = need.reshape((-1,) + need.shape[-2:])
        plane_stack = plane.reshape(need_stack.shape)
        for layer in range(stack.shape[0]):
            rows, cols = np.nonzero(need_stack[layer])
            points = land_stack[layer]
            if rows.size == 0 or not points.any():
                continue
            candidates = source_xyz[points]
            candidate_values = stack[layer][points]
            for start in range(0, rows.size, 32):
                chunk = target_xyz[rows[start:start + 32], cols[start:start + 32]]
                nearest = np.argmax(chunk @ candidates.T, axis=1)
                plane_stack[layer, rows[start:start + 32], cols[start:start + 32]] = (
                    candidate_values[nearest])
                need_stack[layer, rows[start:start + 32], cols[start:start + 32]] = False
        plane = plane_stack.reshape(plane.shape)
        need = need_stack.reshape(need.shape)
    return plane, weight, searched, need


def _grow_over_primary_land(values: np.ndarray, land: np.ndarray, passes: int):
    """A plane carrying a bitmap (NaN over the second product's water)
    completed over the PRIMARY product's land: every masked point the
    primary calls land takes the mean of its finite 3 x 3 neighbours,
    repeated ``passes`` times so a coast that the two land masks draw a
    few cells apart reads the nearest values of the same plane.  Points
    the primary calls water keep their mask (the seeding reads it as no
    snow on open water).  Returns ``(plane, filled_count, unfilled_count)``
    where ``unfilled`` counts masked primary-land points still out of
    reach."""
    plane = np.array(values, dtype=np.float64, copy=True)
    want = land & ~np.isfinite(plane)
    filled = 0
    for _pass in range(passes):
        if not want.any():
            break
        finite = np.isfinite(plane)
        weight = np.zeros_like(plane)
        total = np.zeros_like(plane)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                shifted = np.roll(np.roll(plane, dy, axis=-2), dx, axis=-1)
                mask = np.roll(np.roll(finite, dy, axis=-2), dx, axis=-1)
                if dy:
                    # Latitude does not wrap; the rolled-in row is not a neighbour.
                    edge = 0 if dy > 0 else -1
                    mask[..., edge, :] = False
                total += np.where(mask, shifted, 0.0)
                weight += mask
        reach = want & (weight > 0)
        plane = np.where(reach, total / np.maximum(weight, 1.0), plane)
        filled += int(np.count_nonzero(reach))
        want = want & ~reach
    return plane, filled, int(np.count_nonzero(want))


def fill_frame(primary, secondary, *, primary_label: str, fill_label: str):
    """The primary frame completed from the secondary where a surface
    group is missing (``FILL_GROUPS``); refuses by name when an
    atmospheric field is missing, when the two products are not valid at
    the same instant, or when the secondary lacks a field it is asked for.
    A group of which the primary carries only part is taken whole from the
    secondary and the unused primary field is named in the receipt."""
    missing_atmosphere = [
        name for name in _ATMOSPHERIC_FIELDS if name not in primary.fields
    ]
    if missing_atmosphere:
        raise ValueError(
            f"primary analysis ({primary_label}) lacks "
            f"{', '.join(missing_atmosphere)}; only the surface groups "
            f"{', '.join(group for group, _ in FILL_GROUPS)} may be filled "
            "from a secondary analysis, the atmosphere is the analysis itself"
        )
    primary_time = getattr(primary, "valid_time", None)
    fill_time = getattr(secondary, "valid_time", None)
    if primary_time is None or fill_time is None or str(primary_time) != str(fill_time):
        raise ValueError(
            f"analysis fill valid time {fill_time} ({fill_label}) is not the "
            f"primary analysis valid time {primary_time} ({primary_label}); "
            "a surface group from another hour would seed ice, snow or soil "
            "of a different day under this atmosphere"
        )
    fields = {
        name: _FilledField(field.values, "primary")
        for name, field in primary.fields.items()
    }
    groups: dict[str, dict[str, object]] = {}
    for group, names in FILL_GROUPS:
        present = [name for name in names if name in primary.fields]
        absent = [name for name in names if name not in primary.fields]
        if not absent:
            groups[group] = {"source": "primary", "fields": list(names)}
            continue
        lacking = [name for name in names if name not in secondary.fields]
        if lacking:
            raise ValueError(
                f"primary analysis ({primary_label}) lacks {', '.join(absent)} "
                f"and the fill analysis ({fill_label}) lacks "
                f"{', '.join(lacking)}; the {group} group is read whole from "
                "one product and neither carries it"
            )
        coastal: dict[str, int] = {}
        assumed: dict[str, dict] = {}
        for name in names:
            plane = _onto_primary_grid(
                secondary.fields[name].values, secondary.latitude,
                secondary.longitude, primary.latitude, primary.longitude,
            )
            if not np.isfinite(plane).all() and "land_fraction" in primary.fields:
                # The second product's bitmap is drawn on ITS land mask;
                # where the primary calls land and the second water, the
                # plane is grown from its finite neighbours (the seeding
                # would otherwise refuse the coast as "masked on land").
                land = np.asarray(primary.fields["land_fraction"].values, dtype=np.float64) >= 0.5
                if plane.ndim == 3:
                    land = np.broadcast_to(land[None], plane.shape)
                plane, filled, unfilled = _grow_over_primary_land(
                    plane, land, COASTAL_FILL_PASSES
                )
                coastal[name] = filled
                if unfilled:
                    # Primary land inside the second product's water for
                    # more than the reach: no value exists in either
                    # product.  The plane starts at zero there (no snow,
                    # no water equivalent), counted and located in the
                    # receipt rather than refused, since 98 cells of lake
                    # and shelf edge are not a reason to refuse a planet.
                    still = land & ~np.isfinite(plane)
                    where = np.argwhere(still.reshape(-1, *still.shape[-2:])[0])
                    lat_axis = np.asarray(primary.latitude, dtype=np.float64)
                    lon_axis = np.asarray(primary.longitude, dtype=np.float64)
                    assumed.setdefault(name, {
                        "points": int(unfilled),
                        "value": 0.0,
                        "latitude_range_deg": [
                            float(lat_axis[where[:, 0]].min()),
                            float(lat_axis[where[:, 0]].max()),
                        ] if where.size else None,
                        "northern_points": int(np.count_nonzero(lat_axis[where[:, 0]] > 0.0)) if where.size else 0,
                        "longitude_range_deg": [
                            float(lon_axis[where[:, 1]].min()),
                            float(lon_axis[where[:, 1]].max()),
                        ] if where.size else None,
                    })
                    plane = np.where(still, 0.0, plane)
            fields[name] = _FilledField(plane, "fill")
        reason = f"primary product carries no {', '.join(absent)}"
        if present:
            reason += (
                f"; its {', '.join(present)} not used, the group is read "
                "whole from one product"
            )
        groups[group] = {"source": "fill", "fields": list(names), "reason": reason}
        if coastal:
            groups[group]["coastal_filled_points"] = coastal
            groups[group]["coastal_fill"] = (
                "masked points the primary land mask calls land took the "
                "mean of their finite 3 x 3 neighbours over "
                f"{COASTAL_FILL_PASSES} passes; points the primary calls "
                "water keep the bitmap"
            )
        if assumed:
            groups[group]["assumed_snow_free_points"] = assumed
            groups[group]["assumed_snow_free"] = (
                "primary land inside the second product's water beyond "
                f"{COASTAL_FILL_PASSES} cells of any value in either "
                "product starts at zero (no snow); counted and located here"
            )
    same_grid = (
        np.size(secondary.latitude) == np.size(primary.latitude)
        and np.size(secondary.longitude) == np.size(primary.longitude)
    )
    fill = {
        "primary": primary_label,
        "fill": fill_label,
        "fill_mapping_sha256": getattr(secondary, "mapping_sha256", None),
        "fill_input_sha256": getattr(secondary, "input_sha256", None),
        "fill_valid_time": None if fill_time is None else str(fill_time),
        "fill_grid": {
            "nlat": int(np.size(secondary.latitude)),
            "nlon": int(np.size(secondary.longitude)),
            "onto_primary": (
                "re-indexed" if same_grid
                else "bilinear, weights renormalised over finite corners"
            ),
        },
        "groups": groups,
        "field_sources": {name: field.source for name, field in fields.items()},
    }
    return CompositeFrame(primary, fields, fill)


def floor_soil_water(soil_moisture, soil_category_top, landuse_category,
                     ice_category: int, land_fraction, *, drysmc=None):
    """Volumetric soil water inside Noah's domain on every land column.

    A land column whose analysed soil water is zero or negative has no
    water for Noah's frozen-soil relation (``noah_frh2o`` divides by
    ``smc - swl``), and the first land call returns non-finite fluxes
    that the surface layer carries into the wind (the IFS open-data
    product writes 0.0 over the Antarctic ice sheet, 3,688 cells at 0.25
    degrees, where the GDAS analysis writes 1.0).  Such a column takes
    WRF's glacial-ice convention, saturated (1.0), when the statics put
    the land-ice class on it, and its soil class's dry limit ``smcdry``
    from the Noah soil table otherwise.  Every other value is untouched,
    bit for bit; a water column is untouched.  Returns ``(soil_moisture,
    record)`` with the counts."""
    if drysmc is None:
        from arwen_global.core.noah import load_tables

        drysmc = np.asarray(load_tables().drysmc, dtype=np.float64)
    moisture = np.asarray(soil_moisture, dtype=np.float64)
    land = np.asarray(land_fraction, dtype=np.float64) >= 0.5
    category = np.rint(np.asarray(soil_category_top, dtype=np.float64)).astype(np.int64)
    dry = drysmc[np.clip(category - 1, 0, drysmc.size - 1)]
    ice = np.rint(np.asarray(landuse_category, dtype=np.float64)).astype(np.int64) == int(ice_category)
    empty = (moisture <= 0.0) & land[None]
    on_ice = empty & ice[None]
    on_soil = empty & ~ice[None]
    if not empty.any():
        return soil_moisture, {
            "rule": "no land column carried zero or negative soil water; nothing changed",
            "land_ice_cells_set_saturated": 0, "soil_cells_set_to_smcdry": 0,
        }
    out = np.where(on_ice, 1.0, np.where(on_soil, np.broadcast_to(dry[None], moisture.shape), moisture))
    return out, {
        "rule": (
            "a land column with zero or negative analysed soil water takes "
            "1.0 on the land-ice class (WRF's glacial convention, the value "
            "the GDAS analysis carries there) and its soil class's smcdry "
            "from the Noah soil table elsewhere; every other column is "
            "untouched"
        ),
        "land_ice_cells_set_saturated": int(on_ice.sum()),
        "soil_cells_set_to_smcdry": int(on_soil.sum()),
    }


def _global_regridder(latitude: np.ndarray, longitude: np.ndarray, grid):
    """Periodic bilinear interpolation from a regular global lat-lon grid
    onto the transform's Gaussian grid.

    The refusals live here, ahead of any data: a grid that is not regular,
    not a full longitude ring, or does not reach both poles cannot initialize
    the global model, and each says which.  The interpolation itself runs in
    the Rust cold-start door (:mod:`arwen_global.coldstart_bridge`),
    byte-identical to the NumPy expression it replaced, which survives only
    as the test oracle."""
    from . import coldstart_bridge

    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)
    if lat.size < 2 or lon.size < 2:
        raise ValueError("analysis grid must be two-dimensional")
    ascending = lat[::-1] if lat[0] > lat[-1] else lat
    dlat = np.diff(ascending)
    dlon = np.diff(lon)
    if np.max(np.abs(dlat - dlat[0])) > 1.0e-6 or np.max(np.abs(dlon - dlon[0])) > 1.0e-6:
        raise ValueError("analysis grid must be regular in latitude and longitude")
    span = float(dlon[0]) * lon.size
    if abs(span - 360.0) > 1.0e-3:
        raise ValueError(
            f"analysis longitude ring covers {span:.4f} degrees, not the "
            "globe; a regional subset cannot initialize the global model"
        )
    target_lat = np.asarray(grid.latitude_deg, dtype=np.float64)
    target_lon = np.asarray(grid.longitude_deg, dtype=np.float64)
    if target_lat[0] < ascending[0] - 1.0e-9 or target_lat[-1] > ascending[-1] + 1.0e-9:
        raise ValueError(
            "analysis latitudes do not cover the Gaussian grid; the source "
            "must reach both poles"
        )
    # Bind the door now, so a missing library refuses before any field is
    # read rather than after the first one.
    coldstart_bridge.load()

    def regrid(values: np.ndarray) -> np.ndarray:
        return coldstart_bridge.regrid(values, lat, lon, target_lat, target_lon)

    return regrid


def _to_model_levels(values, ln_source, ln_target, *, extrapolate_below=False):
    """Linear-in-ln(p) interpolation from source pressure levels to model
    full levels.  Above the top source level the value is held; below the
    bottom the value is held unless ``extrapolate_below`` continues the
    bottom layer's ln(p) gradient (temperature's lapse continuation).

    Runs in the Rust cold-start door (:mod:`arwen_global.coldstart_bridge`),
    byte-identical to the NumPy searchsorted/take_along_axis form it
    replaced, which survives only as the test oracle."""
    from . import coldstart_bridge

    return coldstart_bridge.remap(
        values, np.asarray(ln_source, dtype=np.float64), ln_target,
        extrapolate_below=extrapolate_below)


#: How the remap fills model levels above the analysis top (GI-4, audit
#: 2026-10-05).  The receipt carries these sentences verbatim.
TEMPERATURE_ABOVE_ANALYSIS_TOP = (
    "analysis-top temperature plus the ICAO standard atmosphere's change "
    "from the analysis top pressure to the level's pressure (the column's "
    "departure from the standard atmosphere at the analysis top is carried "
    "unchanged up to the lid)"
)
OTHERS_ABOVE_ANALYSIS_TOP = "held at the analysis top value"


def analysis_to_model_levels(fields, levels_pa, p_full):
    """Remap isobaric analysis fields onto model full levels.

    ``fields`` maps a field name to its ``(nlevel, ...)`` source stack on
    ascending ``levels_pa`` (top first); ``p_full`` is the model's full
    level pressure ``(nlev, ...)``.  Returns ``(remapped, record)``.

    Between the analysis levels every field is linear in ln p.  Below the
    bottom level temperature continues the bottom layer's ln p gradient and
    the rest are held.  Above the analysis TOP, temperature is the analysis
    top value plus the ICAO standard atmosphere's change between the top
    pressure and the level (:data:`TEMPERATURE_ABOVE_ANALYSIS_TOP`); the
    rest are held.  Holding temperature too was the defect GI-4 named: the
    IFS open-data product tops at 10 hPa and the default lid is 1 hPa, so
    every level above 10 hPa took the 10 hPa temperature, 20 to 40 K colder
    than the stratopause.  Carrying the top's departure keeps a cold winter
    pole cold and a warm summer pole warm while the column rises through
    the stratospheric warming the analysis does not reach.
    """
    from .vertical import standard_atmosphere_temperature_k

    levels = np.asarray(levels_pa, dtype=np.float64)
    ln_source = np.log(levels)
    # The log is taken in the model's own pressure dtype, as the remap
    # always took it: a float32 run's levels interpolate on float32 ln p,
    # so a column with nothing above the analysis top keeps the bits it
    # had before the extension existed.  Only the standard-atmosphere rise
    # is formed in float64.
    p_full = np.asarray(p_full)
    ln_target = np.log(p_full)
    p_full_64 = p_full.astype(np.float64)
    top = float(levels[0])
    above = p_full_64 < top
    remapped = {}
    for name, values in fields.items():
        is_temperature = name == "air_temperature"
        out = _to_model_levels(
            np.asarray(values, dtype=np.float64), ln_source, ln_target,
            extrapolate_below=is_temperature,
        )
        if is_temperature and above.any():
            rise = (
                standard_atmosphere_temperature_k(p_full_64)
                - standard_atmosphere_temperature_k(top)
            )
            out = np.where(above, out + rise, out)
        remapped[name] = out
    levels_above = int(np.count_nonzero(
        np.any(above.reshape(above.shape[0], -1), axis=1)
    ))
    record = {
        "analysis_top_pa": top,
        "model_full_levels_above_analysis_top": levels_above,
        "model_top_full_level_min_pa": float(np.min(p_full[0])),
        "temperature_above_top": TEMPERATURE_ABOVE_ANALYSIS_TOP,
        "humidity_and_wind_above_top": OTHERS_ABOVE_ANALYSIS_TOP,
    }
    return remapped, record


#: Depths of GRIB "soil level" indices (code table 4.5 type 151), which a
#: message does not carry: the producer defines them.  Keyed by the
#: mapping document's ``name``; each entry lists the interface depths (m)
#: of soil levels 0, 1, 2, ..., so the layer between levels a and b spans
#: ``interfaces[a]`` to ``interfaces[b]``.  Adding a source is a row in this
#: data file, not code.
SOIL_LEVEL_DEPTHS_FILE = "soil-level-depths.json"
#: GRIB code table 4.5: depth below land surface in metres.
_GRIB_DEPTH_BELOW_LAND_M = 106
#: GRIB code table 4.5: soil level (a producer-defined index).
_GRIB_SOIL_LEVEL_INDEX = 151


def noah_soil_layer_bounds_m():
    """Noah's four layer bounds (m): 0-0.1, 0.1-0.4, 0.4-1.0, 1.0-2.0."""
    from .core.noah import SOIL_LAYER_THICKNESS_M

    edges = np.concatenate([[0.0], np.cumsum(SOIL_LAYER_THICKNESS_M)])
    return tuple((float(edges[k]), float(edges[k + 1]))
                 for k in range(len(SOIL_LAYER_THICKNESS_M)))


def soil_layer_bounds_m(mapping_path, field_name="soil_temperature"):
    """The depth bounds (m) of each source soil layer ``field_name`` decodes
    to, in the mapping's selector order.

    A depth-below-land selector (type 106) states its depths.  A soil-level
    index selector (type 151) takes them from :data:`SOIL_LEVEL_DEPTHS_FILE`
    under the mapping's name.  Refuses a soil selector of any other level
    type, or a level-index mapping the depth table does not carry, because
    the layers would otherwise be handed to Noah by position, the defect
    GI-7 (audit 2026-10-05) named: an IFS 0-7 cm layer read as Noah's
    0-10 cm one and the 100-289 cm layer as the 100-200 cm one.
    """
    import json

    document = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
    selectors = document["fields"][field_name]["selectors"]
    bounds = []
    table = None

    def depth_row():
        from importlib.resources import files

        rows = json.loads(
            files("arwen_global").joinpath("data", SOIL_LEVEL_DEPTHS_FILE)
            .read_text(encoding="utf-8")
        )["interfaces_m"]
        if document["name"] not in rows:
            raise ValueError(
                f"{Path(mapping_path).name} names {field_name} layers that "
                "state no depth (a soil level index, or a NetCDF variable) "
                f"and {SOIL_LEVEL_DEPTHS_FILE} carries no "
                f"depths for {document['name']!r}; add its row so the "
                "layers reach Noah at their depths instead of by position"
            )
        return rows[document["name"]]

    if document.get("format") == "netcdf":
        # A NetCDF selector is a variable name and states no depth; the
        # stack's layers are the selectors in order, and their interface
        # depths are the depth table's row for this mapping (the ERA5
        # bridge's ST000007 ... ST100289 are 0-7, 7-28, 28-100, 100-289 cm).
        table = depth_row()
        if len(table) != len(selectors) + 1:
            raise ValueError(
                f"{Path(mapping_path).name} stacks {len(selectors)} "
                f"{field_name} layers and {SOIL_LEVEL_DEPTHS_FILE} gives "
                f"{len(table)} interfaces for {document['name']!r}; the "
                "layers could not be placed at their depths"
            )
        return tuple((float(table[k]), float(table[k + 1]))
                     for k in range(len(selectors)))
    for index, selector in enumerate(selectors):
        kind = selector.get("level_type")
        second = selector.get("second_level_type", kind)
        if kind != second:
            raise ValueError(
                f"{Path(mapping_path).name} {field_name} selector {index} mixes "
                f"level types {kind} and {second}; its layer has no depth, "
                "so it would reach Noah by position instead of at its depth"
            )
        top, bottom = selector["level_value"], selector["second_level_value"]
        if kind == _GRIB_DEPTH_BELOW_LAND_M:
            bounds.append((float(top), float(bottom)))
        elif kind == _GRIB_SOIL_LEVEL_INDEX:
            if table is None:
                table = depth_row()
            bounds.append((float(table[int(top)]), float(table[int(bottom)])))
        else:
            raise ValueError(
                f"{Path(mapping_path).name} {field_name} selector {index} has "
                f"level type {kind}, which carries no soil depth, so it "
                "would reach Noah by position instead of at its depth"
            )
    return tuple(bounds)


SOIL_LAYER_REMAP_RULE = (
    "each model soil layer is the depth-overlap mean of the source layers; "
    "a model layer reaching below the deepest source layer (or above the "
    "shallowest) takes that layer's value over the uncovered depth"
)


def remap_soil_layers(stack, source_bounds, target_bounds):
    """Remap a ``(nsource, ...)`` soil stack onto ``target_bounds`` by depth.

    Each target layer is the overlap-weighted mean of the source layers,
    which keeps the column's volumetric water and its depth-mean
    temperature over the covered depth.  Identical bounds return the stack
    unchanged, bit for bit.  Returns ``(stack, record)``.
    """
    stack = np.asarray(stack)
    source = np.asarray(source_bounds, dtype=np.float64)
    target = np.asarray(target_bounds, dtype=np.float64)
    record = {
        "source_bounds_m": [[float(v) for v in b] for b in source],
        "model_bounds_m": [[float(v) for v in b] for b in target],
        "rule": SOIL_LAYER_REMAP_RULE,
    }
    if source.shape == target.shape and np.array_equal(source, target):
        record["remapped"] = False
        return np.ascontiguousarray(stack), record
    order = np.argsort(source[:, 0], kind="stable")
    source = source[order]
    stack = stack[order]
    reach = source.copy()
    reach[0, 0] = min(reach[0, 0], target[0, 0])
    reach[-1, 1] = max(reach[-1, 1], target[-1, 1])
    overlap = np.clip(
        np.minimum(target[:, None, 1], reach[None, :, 1])
        - np.maximum(target[:, None, 0], reach[None, :, 0]),
        0.0, None,
    )
    weights = overlap / overlap.sum(axis=1, keepdims=True)
    out = np.tensordot(weights, stack, axes=(1, 0))
    record["remapped"] = True
    record["weights"] = [[float(v) for v in row] for row in weights]
    return np.ascontiguousarray(out), record


#: What a decoded isobaric frame's levels are multiplied by to read in Pa,
#: by the unit its mapping declares under ``coordinates.vertical.units``.
VERTICAL_PRESSURE_SCALE_TO_PA = {"Pa": 1.0, "hPa": 100.0}
#: The deepest analysis level, in Pa, below which a frame is refused: every
#: global analysis this model reads reaches 1000 hPa, and a ladder that
#: stops above 500 hPa is a unit error, not an analysis.
DEEPEST_ANALYSIS_LEVEL_FLOOR_PA = 50000.0


def analysis_levels_pa(levels, mapping_path):
    """The frame's isobaric levels in Pa, by the unit its mapping declares.

    The engine's decoder returns the levels in the unit the source file
    states: Pa from a GDAS GRIB2 message, hPa from the ERA5 NetCDF.  The cold
    start used to take them as Pa unread, and an hPa ladder (1 ... 1000) then
    put every model level below a "1000 Pa" bottom level: a wrong initial
    state with no refusal.  So the mapping's declared unit decides, any other
    unit is refused, and a ladder whose deepest level still reads above
    500 hPa is refused as a unit error.  Returns ``(levels_pa, unit)``.
    """
    import json

    document = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
    units = (document.get("coordinates", {}).get("vertical", {}) or {}).get("units")
    if units not in VERTICAL_PRESSURE_SCALE_TO_PA:
        raise ValueError(
            f"{Path(mapping_path).name} declares its pressure levels in "
            f"{units!r}; the cold start reads "
            f"{' or '.join(sorted(VERTICAL_PRESSURE_SCALE_TO_PA))} and will "
            "not guess a scale"
        )
    levels_pa = np.asarray(levels, dtype=np.float64) * VERTICAL_PRESSURE_SCALE_TO_PA[units]
    if levels_pa[-1] < DEEPEST_ANALYSIS_LEVEL_FLOOR_PA:
        raise ValueError(
            f"the analysis's deepest level reads as {levels_pa[-1]:g} Pa with "
            f"the {units} {Path(mapping_path).name} declares; a global "
            "analysis reaches 1000 hPa, so the levels are not in that unit"
        )
    return levels_pa, units


def surface_virtual_temperature(temperature_src, humidity_src, ln_source, ps_src):
    """Virtual temperature of the air AT the source surface pressure.

    ``temperature_src``/``humidity_src`` are (nlevel, ...) isobaric fields
    on ascending ``ln_source``; the result is their value interpolated in
    ln p to ``ps_src`` (temperature continues the bottom layer's lapse
    below the lowest source level, humidity is held), times
    ``1 + 0.608 q``.  This is the temperature the hypsometric surface
    pressure reduction integrates over: the layer between the source
    surface and the model surface.  The bottom SOURCE level (1000 hPa)
    is not that air over high terrain - it is the analysis's own
    below-ground extrapolation, +14.9 K mean and +35.5 K max against the
    surface-interpolated value over the 1569 T63 columns with ps below
    800 hPa on the 2026-08-30 18Z GDAS frame, which put the reduced ps
    1781 Pa low on the Tibetan column and the initial Z500 -11.2 m mean
    over |terrain change| > 500 m columns (audit 2026-09-01 VTW-3).
    """
    ln_ps = np.log(np.asarray(ps_src, dtype=np.float64))[None]
    temperature = _to_model_levels(
        temperature_src, ln_source, ln_ps, extrapolate_below=True
    )[0]
    humidity = np.clip(_to_model_levels(humidity_src, ln_source, ln_ps)[0], 0.0, None)
    return temperature * (1.0 + 0.608 * humidity)


def move_surface_pressure(ps_src, phi_difference, temperature_src, humidity_src, ln_source):
    """The analysis's surface pressure on ground ``phi_difference`` (J/kg) lower than its own.

    Hydrostatic: phi_difference = R int Tv dlnp from ln ps_src to ln ps.  The
    integral is the analysis's own profile, by Simpson's rule over the layer
    and iterated on the unknown end, so the column above keeps its heights:
    the model fills those levels from the same profile.  Until 0.5.4 the
    whole layer took the temperature at the analysis's surface
    (``ARWEN_GLOBAL_FIX_START_PRESSURE=0`` and strict numerics still do).
    That is the warm end of a layer that is cut away and the cold end of one
    that is added, so the pressure came out too high both ways, by the square
    of the difference: 35 Pa at 500 m and 1.4 hPa at 1000 m.  On the GDAS
    start of 2026-09-01 00Z at T255 the 500 hPa surface stood 4.8 m too high
    over the 487 columns whose ground is 500 to 1000 m below the analysis's
    and 16 m (27.8 at worst) over the 22 beyond that.
    """
    surface = surface_virtual_temperature(temperature_src, humidity_src, ln_source, ps_src)
    ps = ps_src * np.exp(phi_difference / (DRY_AIR_GAS_CONSTANT * surface))
    if not enabled("start_pressure"):
        return ps
    for _ in range(4):
        middle, end = (surface_virtual_temperature(temperature_src, humidity_src, ln_source, at)
                       for at in (np.sqrt(ps_src * ps), ps))
        mean = (surface + 4.0 * middle + end) / 6.0
        ps = ps_src * np.exp(phi_difference / (DRY_AIR_GAS_CONSTANT * mean))
    return ps


#: The module and function the world hook calls (package 1.1 owns them;
#: later packages extend the dispatch inside, never this hook).  Contract:
#: ``edit_frame(frame, world, *, levels_pa, grid) -> (frame, record)``.
#: ``frame`` is the decoded analysis frame exactly as this function reads it
#: (``.fields[name].values`` on the source grid, ``.latitude``,
#: ``.longitude``, ``.vertical_values``, ``.valid_time`` ...); ``levels_pa``
#: its isobaric levels in Pa, ascending top to bottom; ``grid`` the model's
#: Gaussian grid.  It returns a frame of the same shape and interface with
#: the world's edits applied (terrain_height, surface_pressure and the
#: fields under removed or added terrain, skin, soil, snow, sea) and a
#: JSON-safe record of what it did, which rides in the provenance.
WORLD_FRAME_EDITOR = ("arwen_global.world.frame_edits", "edit_frame")


def edit_frame_for_world(frame, world, *, levels_pa, grid):
    """The terrain hook: ``(frame, provenance)`` for a world that is not
    Earth's.  A world that keeps Earth's terrain leaves the frame to the
    hooks after this one (the sea and the zonal-mean start, package 2.2)
    and says so; a world that moves the terrain is handed to the frame
    editor, and a build without one refuses by name rather than starting
    the world from Earth's mountains under its label."""
    from importlib import import_module

    provenance: dict[str, object] = {"record": world.record()}
    if not world.changes_terrain:
        provenance["frame_edit"] = (
            "none: this world keeps Earth's terrain, so the analysis "
            "frame's terrain and the air above it are as decoded")
        return frame, provenance
    reason = "its terrain"
    module_name, function_name = WORLD_FRAME_EDITOR
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name not in (module_name, None):
            raise
        raise ValueError(
            f"world {world.label!r} changes {reason}, which is built by "
            f"editing the analysis frame, and this build carries no frame "
            f"editor ({module_name}); refused rather than starting the world "
            "from Earth's frame under its label"
        ) from exc
    edited, record = getattr(module, function_name)(
        frame, world, levels_pa=np.asarray(levels_pa, dtype=np.float64),
        grid=grid)
    missing = [name for name in _REQUIRED_FIELDS if name not in edited.fields]
    if missing:
        raise ValueError(
            f"the world frame editor returned a frame without "
            f"{', '.join(missing)}; the cold start reads every one of them")
    provenance["frame_edit"] = record
    return edited, provenance


def analysis_initial_state(cfg, transform, frame=None, statics=None,
                           scratch_destination=None):
    """Return ``(state, surface_geopotential, provenance)`` from a real
    global analysis.  ``frame`` is injectable for unit gates; by default the
    configured GRIB decodes through the Rust mapped-source engine.
    ``statics`` is the ``(fields, provenance)`` pair of a real static cache
    (injectable the same way); by default a real-statics config loads its
    cache for this truncation and refuses with the remedy when it is
    missing.  ``scratch_destination`` is the output directory of the run
    this state starts: the engine stages the decoded frame stream (several
    GB of f64 at full level count) beside it instead of in the system
    temp, which on a tmpfs ``/tmp`` with a user quota killed the decode
    with "Disk quota exceeded (os error 122)"."""
    from .statics import (
        SURFACE_STATICS_METADATA_KEY, SYNTHETIC_CONVENTION, load_statics, real_convention, real_provenance,
        resolve_surface_statics, surface_statics_metadata,
        synthetic_provenance, synthetic_surface_statics,
    )

    mapping_path = resolve_analysis_mapping(cfg.analysis_mapping)
    if cfg.statics.source == "real" and statics is None:
        # Before the GRIB decode: a missing cache is a door refusal, not
        # something found after minutes of decoding.
        from .statics import cache_paths

        statics = load_statics(cfg.statics, transform.grid)
        statics_path = cache_paths(cfg.statics, transform.grid)[0]
    else:
        statics_path = None
    decode_receipts: list[dict] = []
    era5_completion = None
    if frame is None:
        from .mapped_source_compat import decode_through_engine

        grib = Path(cfg.analysis_grib)
        if not grib.exists():
            # Names the fetch that writes exactly this file (0.3.0 said only
            # "does not exist", and the shipped 6 h day read a cycle no page
            # fetched).
            from .analysis_fetch import missing_analysis_remedy

            options = getattr(cfg, "native_adapter_options", None) or {}
            stated = (options.get("start_time_utc")
                      if isinstance(options, dict) else None)
            raise FileNotFoundError(missing_analysis_remedy(grib, stated))
        # The scratch is the run directory's, not the system temp's: the
        # decoder stages several GB of float64 frames and a quota-limited
        # tmpfs killed that with "Disk quota exceeded (os error 122)".  The
        # seam module places it whichever way the installed engine spells
        # it and records which one in the receipt, so the placement is a
        # printed fact rather than a version to look up.
        decoded = decode_through_engine(
            mapping_path, [grib], scratch_destination=scratch_destination)
        frames = decoded.frames
        decode_receipts.append(decoded.receipt)
        if len(frames) != 1:
            raise ValueError(
                f"analysis initialization needs exactly one valid time, "
                f"decoded {len(frames)}"
            )
        frame = frames[0]
        # ERA5 decodes through the engine like any mapping and then lacks
        # what GDAS carries (soil masked over water, ice with no holes, ice
        # thickness, snow depth): era5_analysis completes it by stated rules
        # and the receipt carries them.
        from .era5_analysis import complete_era5_frame, is_era5_mapping

        if is_era5_mapping(mapping_path):
            frame, era5_completion = complete_era5_frame(frame, grib)
    fill_mapping_path = None
    if getattr(cfg, "analysis_fill_grib", None):
        # A second product of the same hour supplies the surface groups
        # the primary lacks (FILL_GROUPS); decoded through its own mapping,
        # composed before any field is read, every source in the receipt.
        from .mapped_source_compat import decode_through_engine

        fill_mapping_path = resolve_analysis_mapping(cfg.analysis_fill_mapping)
        fill_grib = Path(cfg.analysis_fill_grib)
        if not fill_grib.exists():
            raise FileNotFoundError(
                f"analysis fill GRIB {fill_grib} does not exist"
            )
        decoded_fill = decode_through_engine(
            fill_mapping_path, [fill_grib],
            scratch_destination=scratch_destination)
        fill_frames = decoded_fill.frames
        decode_receipts.append(decoded_fill.receipt)
        if len(fill_frames) != 1:
            raise ValueError(
                "analysis fill needs exactly one valid time, decoded "
                f"{len(fill_frames)}"
            )
        frame = fill_frame(
            frame, fill_frames[0],
            primary_label=mapping_path.name, fill_label=fill_mapping_path.name,
        )
    # THE WORLD HOOKS (other worlds, plan section 4.3).  The frame is built
    # or edited before any field of it is read below, and nothing below
    # knows a world exists.  Earth (no [world] table, or an all-Earth one)
    # runs no world code at all, so its cold state is the one before worlds
    # existed.  In order: an invented world's frame (2.6), the statement and
    # preflight (1.6), the terrain edit (1.1), the zonal-mean start and the
    # sea-ice rule (2.2); the sea temperature acts on the open-water skin.
    world = getattr(cfg, "world", None)
    if world is not None and world.is_invented:
        # An invented world has no analysis of its own: Earth's zonal-mean
        # air is raised onto its terrain and its surface built by stated
        # rules (arwen_global.world.frame), and the result is read below
        # exactly as a decoded analysis is.  No world code runs for Earth.
        from .world.folder import world_map_for
        from .world.frame import invented_world_frame

        # The folder as load_config resolved it beside the config.
        frame = invented_world_frame(
            world, frame,
            world_map_for(world, transform,
                          folder=getattr(cfg.statics, "world_folder", None)),
            levels_pa=analysis_levels_pa(
                np.asarray(frame.vertical_values, dtype=np.float64), mapping_path)[0],
            soil_layer_bounds_m=soil_layer_bounds_m(
                fill_mapping_path
                if getattr(frame.fields.get("soil_temperature"), "source", "primary") == "fill"
                and fill_mapping_path is not None else mapping_path,
                "soil_temperature"),
        )

    missing = [name for name in _REQUIRED_FIELDS if name not in frame.fields]
    if missing:
        raise ValueError(
            f"analysis frame lacks required fields: {', '.join(missing)}"
        )
    if getattr(frame, "vertical_kind", "pressure") != "pressure":
        raise ValueError(
            f"analysis vertical kind {frame.vertical_kind!r} is not "
            "'pressure'; only isobaric analyses are supported"
        )
    levels = np.asarray(frame.vertical_values, dtype=np.float64)
    if levels.ndim != 1 or levels.size < 5 or np.any(np.diff(levels) <= 0.0):
        raise ValueError("analysis pressure levels must be ascending top-to-bottom")
    levels, vertical_units = analysis_levels_pa(levels, mapping_path)

    world_statement = None
    world_provenance = None
    world_sea_frame_record = None
    if world is not None and not world.is_earth:
        # Before any field is read for the cold start, and before the frame
        # edit: a world the model cannot carry is refused here by name
        # (worlds package 1.6), and its statement joins the provenance.
        from .world.statement import describe_config

        world_statement = describe_config(cfg, frame=frame, levels_pa=levels)
        world_statement.report.raise_if_refused()
        # The terrain edit and the pressure mover (package 1.1) ...
        frame, world_provenance = edit_frame_for_world(
            frame, world, levels_pa=levels, grid=transform.grid)
        # ... then the zonal-mean start where a world has no Earth land,
        # then its sea-ice rule (package 2.2), on the edited frame.
        from .world.start import world_start_frame

        frame, world_sea_frame_record = world_start_frame(world, frame)

    grid = transform.grid
    regrid = _global_regridder(frame.latitude, frame.longitude, grid)

    def field(name: str) -> np.ndarray:
        return regrid(frame.fields[name].values)

    temperature_src = field("air_temperature")
    humidity_src = np.clip(field("specific_humidity"), 0.0, None)
    u_src = field("eastward_wind")
    v_src = field("northward_wind")
    ps_src = field("surface_pressure")
    terrain_src = field("terrain_height")
    for name, values in (
        ("air_temperature", temperature_src),
        ("specific_humidity", humidity_src),
        ("eastward_wind", u_src),
        ("northward_wind", v_src),
        ("surface_pressure", ps_src),
        ("terrain_height", terrain_src),
    ):
        bad = int(np.size(values) - np.count_nonzero(np.isfinite(values)))
        if bad:
            raise ValueError(
                f"analysis field {name} carries {bad} non-finite values "
                "after regridding; a masked or partial-coverage source "
                "cannot initialize the global model"
            )

    # The model's terrain is the spectrally resolved version of the analysis
    # orography; surface pressure moves hypsometrically onto it so the lowest
    # layers stay hydrostatically consistent with the smoothed mountains.
    # The move integrates over the analysis's own column between the two
    # grounds (move_surface_pressure).
    phi_src = GRAVITY_M_S2 * terrain_src
    # [initial] orography_filter_half_degree (experimental, 0 = off): an
    # isotropic spectral filter on the resolved terrain, half amplitude at
    # degree n0, degree 0 kept (spectral.orography_filter).  The filtered
    # terrain is the one the surface pressure moves onto and the statics
    # carry; off returns the coefficients untouched.
    orography_n0 = float(getattr(cfg, "orography_filter_half_degree", 0.0) or 0.0)
    # [initial] terrain_sampling = "area_mean" (experimental): the transform
    # reads the cell area mean of the source terrain instead of its bilinear
    # sample.  phi_src stays the bilinear terrain, the one the bilinear
    # surface pressure belongs to, so the hypsometric move below starts from
    # the right surface.  The default "bilinear" runs the lines as before.
    sampling = getattr(cfg, "terrain_sampling", "bilinear")
    area_terrain = None
    if sampling == "area_mean" or getattr(cfg, "orography_filter_drag_variance", False):
        from .terrain_area_mean import area_mean

        area_terrain = area_mean(np.asarray(frame.fields["terrain_height"].values),
                                 frame.latitude, frame.longitude, grid, terrain_src)
    phi_transform = (GRAVITY_M_S2 * area_terrain if sampling == "area_mean" else phi_src)
    phi_spec = filter_orography_coefficients(
        transform.forward(phi_transform), transform, orography_n0)
    phi_model = transform.backend.to_numpy(transform.inverse(phi_spec))
    ln_source = np.log(levels)
    ps_model = move_surface_pressure(
        ps_src, phi_src - phi_model, temperature_src, humidity_src, ln_source)

    pressure = cfg.vertical.pressure(ps_model, transform.backend)
    p_full = transform.backend.to_numpy(pressure["p_full"])

    # Above the analysis top temperature follows the standard atmosphere's
    # shape from the analysed top value (GI-4); the receipt names how many
    # model levels that covers.
    remapped, analysis_top = analysis_to_model_levels(
        {
            "air_temperature": temperature_src,
            "specific_humidity": humidity_src,
            "eastward_wind": u_src,
            "northward_wind": v_src,
        },
        levels, p_full,
    )
    temperature = remapped["air_temperature"]
    humidity = np.clip(remapped["specific_humidity"], 0.0, None)
    u = remapped["eastward_wind"]
    v = remapped["northward_wind"]

    exner = (p_full / REFERENCE_PRESSURE_PA) ** KAPPA
    theta = temperature / exner

    b = transform.backend
    vector = VorticityDivergenceOperator(transform)
    vorticity, divergence = vector.vordiv_from_wind(
        b.asarray(u, dtype=b.float_dtype), b.asarray(v, dtype=b.float_dtype)
    )
    zeros_grid = np.zeros_like(humidity)
    atmosphere = MoistHybridState(
        vorticity=vorticity,
        divergence=divergence,
        theta=transform.forward(theta),
        # About ln(p_ref), so the float32 analysis never rounds at 11.5
        # (arwen_global.lnps_reference).
        log_surface_pressure=lnps_from_anomaly_coefficients(
            transform, transform.forward(np.log(ps_model) - LNPS_REFERENCE)),
        # The model's convention is SPECIFIC humidity (GDAS SPFH, kg per kg
        # of moist air), stored as analysed; the native bridge converts to
        # the kernels' dry mixing ratio at its own boundary
        # (physics/native_batch.py) and back, so nothing here re-labels
        # the field (audit 2026-09-01 NB-3).
        qv=transform.forward(humidity),
        # The pgrb2 mapping carries no condensate or number analyses; the
        # model starts condensate-free and lets physics build cloud, which
        # the provenance records as a stated limit of this initialization.
        # These are grid tracers: exact zeros on the Gaussian grid.
        **{
            name: b.asarray(zeros_grid, dtype=b.float_dtype)
            for name in ("qc", "qr", "qi", "qs", "qg", "nc", "nr", "ni", "ns", "ng")
        },
    )

    land_fraction = np.clip(field("land_fraction"), 0.0, 1.0)
    skin_temperature = field("skin_temperature")
    soil_temperature_src = np.asarray(frame.fields["soil_temperature"].values)
    soil_moisture_src = np.asarray(frame.fields["volumetric_soil_moisture"].values)
    if soil_temperature_src.ndim != 3 or soil_moisture_src.ndim != 3:
        raise ValueError("analysis soil fields must carry a layer dimension")
    # The run's land columns, on the split the statics will hold the land
    # fraction to (the crate's land mask for real statics, the regridded
    # analysis mask for the synthetic planet), so the seeding's open-water
    # test below and the land-only reads here name the same columns.
    if cfg.statics.source == "real":
        seeding_land_fraction = np.asarray(statics[0]["LANDMASK"], dtype=np.float64)
    else:
        seeding_land_fraction = land_fraction
    target_land = seeding_land_fraction >= 0.5
    # GRIB soil fields are masked over water.  The plain fill (skin over
    # water, 0.25 soil water) stays on the water columns, where Noah never
    # integrates the soil; a LAND column reads the analysis's own land
    # points only (land_only_regrid, metgrid's masked=water), so a coastal
    # column's soil is not blended with the sea surface temperature.
    skin_src = np.asarray(frame.fields["skin_temperature"].values)
    land_src = frame.fields["land_fraction"].values
    soil_temperature = regrid(np.where(
        np.isfinite(soil_temperature_src), soil_temperature_src, skin_src[None]
    ))
    soil_moisture = regrid(np.where(
        np.isfinite(soil_moisture_src), soil_moisture_src, 0.25
    ))
    coastal_record = {
        "rule": (
            "land columns take soil temperature, soil water and skin "
            "temperature over the analysis's own land points only "
            "(land_fraction >= 0.5 and finite): bilinear weights "
            "renormalised over the stencil's land points, and a stencil "
            "with none reads the nearest analysis land point; water "
            "columns keep the plain fill"
        ),
        "land_columns": int(np.count_nonzero(target_land)),
    }
    for name, plain, source in (
            ("soil_temperature", soil_temperature, soil_temperature_src),
            ("volumetric_soil_moisture", soil_moisture, soil_moisture_src),
            ("skin_temperature", skin_temperature, skin_src)):
        land_value, weight, searched, unreached = land_only_regrid(
            source, land_src, regrid, target_land,
            source_latitude_deg=frame.latitude, source_longitude_deg=frame.longitude,
            target_latitude_deg=grid.latitude_deg, target_longitude_deg=grid.longitude_deg)
        use = np.isfinite(land_value)
        fixed = np.where(use, land_value, plain)
        change = np.where(use, fixed - plain, 0.0)
        coastal_record[name] = {
            "stencil_with_analysis_water": int(np.count_nonzero(
                use & (weight < 1.0 - 1.0e-12) & ~searched)),
            "searched": int(np.count_nonzero(searched)),
            "unreached_kept_plain_fill": int(np.count_nonzero(unreached)),
            "largest_decrease": float(-min(0.0, float(change.min()))),
            "largest_increase": float(max(0.0, float(change.max()))),
        }
        if name == "soil_temperature":
            soil_temperature = fixed
        elif name == "volumetric_soil_moisture":
            soil_moisture = fixed
        else:
            skin_temperature = fixed
    soil_moisture = np.clip(soil_moisture, 0.0, 1.0)

    # The source's soil layers reach Noah by DEPTH, not by position (GI-7):
    # each Noah layer is the depth-overlap mean of the source layers, the
    # source bounds read from the mapping that supplied the soil group.
    soil_field = frame.fields["soil_temperature"]
    soil_mapping_path = (
        fill_mapping_path
        if getattr(soil_field, "source", "primary") == "fill"
        and fill_mapping_path is not None
        else mapping_path
    )
    soil_layers = {}
    for name, stack in (("soil_temperature", soil_temperature),
                        ("volumetric_soil_moisture", soil_moisture)):
        bounds = soil_layer_bounds_m(soil_mapping_path, name)
        if len(bounds) != stack.shape[0]:
            raise ValueError(
                f"{name} decoded {stack.shape[0]} layers but "
                f"{Path(soil_mapping_path).name} declares {len(bounds)}; the "
                "layers could not be placed at their depths"
            )
        remapped, soil_layers[name] = remap_soil_layers(
            stack, bounds, noah_soil_layer_bounds_m())
        if name == "soil_temperature":
            soil_temperature = remapped
        else:
            soil_moisture = remapped

    # Sea ice and snow, from the analysis (surface_seeding: unit trap
    # closed by value, bitmap read as no snow on open water only, every
    # missing field refused by name).  The statics rulebook below puts
    # the ice class on the frozen columns and the snow-covered albedo on
    # the snowy land; Noah's store starts from the seeded snow.
    # seeding_land_fraction (above): the crate's land mask is the split the
    # resolved land fraction is held to (statics.consistent_land_fraction),
    # so the seeding's open-water test names the same columns the runtime
    # will.
    seeded =seed_surface_from_analysis(
        frame, regrid, target_land_fraction=seeding_land_fraction,
        # ERA5 has no snow on its sea-ice points (era5_analysis.Era5Frame
        # says so); every other frame is read as GDAS is.
        snow_on_sea_ice=getattr(frame, "snow_on_sea_ice", True),
        snow_density_floor=getattr(cfg, "analysis_snow_density", "analysis") == "wrf-floor",
    )
    # The frozen columns' heat conduction column (physics/frozen_surface)
    # lives in the four soil-temperature layers.  A sea-ice column starts
    # linear from the analysed skin to the freezing point at the ice
    # bottom, before the statics derive their deep-soil temperature from
    # the bottom layer; a land-ice column's skin node is set once the
    # statics have named the ice class (below).
    soil_temperature = sea_ice_initial_soil_temperature(
        soil_temperature, skin_temperature, seeded.sea_ice_fraction,
        seeded.sea_ice_thickness_m, seeded.snow_depth_m,
    )

    # The static surface fields.  Real: the WPS_GEOG build resolved at the
    # analysis valid time, whose land fraction (the MODIS water and lake
    # fractions) replaces the analysis's bilinear 0/1 LAND regrid so the
    # categories, the mask and Noah's water test agree by construction.
    # Synthetic: the declared constant planet on the analysis land mask.
    if cfg.statics.source == "real":
        valid_time = getattr(frame, "valid_time", None)
        if valid_time is None:
            raise ValueError(
                "real statics resolve monthly climatologies at the analysis "
                "valid time and this frame carries none"
            )
        static_fields, cache_provenance = statics
        resolved, detail = resolve_surface_statics(
            static_fields, cache_provenance, valid_time=valid_time,
            latitude_deg=grid.latitude_deg,
            terrain_height_m=phi_model / GRAVITY_M_S2,
            soil_temperature_k=soil_temperature,
            skin_temperature_k=skin_temperature,
            sea_ice_fraction=seeded.sea_ice_fraction,
            snow_water_kg_m2=seeded.snow_water_kg_m2,
        )
        land_fraction = resolved.pop("land_fraction")
        statics_provenance = real_provenance(
            cfg.statics, statics_path, cache_provenance, detail
        )
        statics_provenance["land_fraction_source"] = "static-water-fraction"
        statics_metadata = surface_statics_metadata(
            "real", real_convention(cache_provenance)
        )
    else:
        resolved = synthetic_surface_statics(
            land_fraction, soil_temperature,
            sea_ice_fraction=seeded.sea_ice_fraction,
        )
        # The regridded analysis mask, held on the side of one half its
        # water columns' categories name (statics.consistent_land_fraction).
        land_fraction = resolved.pop("land_fraction")
        statics_provenance = synthetic_provenance(cfg.statics)
        statics_provenance["land_fraction_source"] = "analysis-land-regrid"
        statics_metadata = surface_statics_metadata("synthetic", SYNTHETIC_CONVENTION)

    # Soil water inside Noah's domain on every land column (floor_soil_water):
    # the real statics name the soil and land-ice classes; the synthetic
    # planet's single class is left as declared.
    soil_water_floor = None
    if cfg.statics.source == "real":
        soil_moisture, soil_water_floor = floor_soil_water(
            soil_moisture, resolved["soil_category_top"],
            resolved["landuse_category"],
            statics_metadata[SURFACE_STATICS_METADATA_KEY]["ice_category"],
            land_fraction,
        )

    # A land-ice column keeps the analysed soil temperatures under a skin
    # node at the analysed skin, capped at melting.
    soil_temperature = land_ice_initial_skin_node(
        soil_temperature, skin_temperature, seeded.sea_ice_fraction,
        resolved["landuse_category"],
        statics_metadata[SURFACE_STATICS_METADATA_KEY]["ice_category"],
    )

    # The open-water skin is a water temperature the ocean holds for the
    # run (open_water_skin_temperature): the analysis's own water points,
    # never a land skin its stencil mixed in.  The columns are the runtime's own
    # open-water test on the planes in the state's precision.
    from .statics import water_columns

    surface_dtype = np.dtype(b.float_dtype)
    run_open_water = water_columns(
        np.asarray(land_fraction, dtype=surface_dtype),
        sea_ice_fraction=np.asarray(seeded.sea_ice_fraction, dtype=surface_dtype),
    )
    open_water_skin, open_water_skin_record = open_water_skin_temperature(
        frame.fields["skin_temperature"].values,
        frame.fields["land_fraction"].values,
        regrid,
        run_open_water,
        latitude_deg=grid.latitude_deg, longitude_deg=grid.longitude_deg,
    )
    # Every other column starts from the cold start's own skin: the plain
    # regrid on sea ice, the analysis's land points only on land.
    open_water_skin = np.where(run_open_water, open_water_skin, skin_temperature)
    # Worlds (package 2.2): the world's sea temperature on the open-water
    # sea columns (inland lakes keep their own skin), after the cold start
    # has formed the analysis's own.  No world code runs on Earth or on a
    # world that takes the analysis's sea.
    world_sea_record = None
    if world is not None and not world.is_earth and world.sea.temperature != "analysis":
        from .statics import lake_columns
        from .world.sea import analysis_open_water_columns, world_open_water_skin

        lakes = lake_columns(
            np.asarray(land_fraction, dtype=surface_dtype),
            np.asarray(resolved["lake_fraction"], dtype=surface_dtype),
            sea_ice_fraction=np.asarray(seeded.sea_ice_fraction, dtype=surface_dtype),
        ) if "lake_fraction" in resolved else np.zeros(grid.shape, dtype=bool)
        open_water_skin, world_sea_record = world_open_water_skin(
            world.sea, open_water_skin,
            open_water=run_open_water,
            analysis_open_water=analysis_open_water_columns(
                frame.fields["land_fraction"].values, regrid, run_open_water) & ~lakes,
            latitude_deg=grid.latitude_deg,
            sea_columns=run_open_water & ~lakes,
        )

    surface = SurfaceState(
        temperature_k=b.asarray(open_water_skin, dtype=b.float_dtype),
        water_kg_m2=b.xp.full(
            grid.shape, float(cfg.surface_water_kg_m2), dtype=b.float_dtype
        ),
        land_fraction=b.asarray(land_fraction, dtype=b.float_dtype),
        # Ocean keeps a mixed-layer-scale capacity; land gets a ~5 cm soil
        # skin (2e5 J/m2/K).  The former 2e7 land value was five metres of
        # water equivalent: deserts held their skin temperature like an
        # ocean, so a tropical cyclone moving inland never lost its warm
        # surface - measured 992.6 hPa over the Sonoran desert at f021
        # where GFS's forecast for the same valid time bottomed at 1008.5.
        heat_capacity_j_m2_k=b.asarray(
            4.0e7 * (1.0 - land_fraction) + 2.0e5 * land_fraction,
            dtype=b.float_dtype,
        ),
        soil_temperature_k=b.asarray(soil_temperature, dtype=b.float_dtype),
        soil_water_fraction=b.asarray(soil_moisture, dtype=b.float_dtype),
        accumulated_rain_kg_m2=b.xp.zeros(grid.shape, dtype=b.float_dtype),
        accumulated_snow_kg_m2=b.xp.zeros(grid.shape, dtype=b.float_dtype),
        accumulated_graupel_kg_m2=b.xp.zeros(grid.shape, dtype=b.float_dtype),
        sea_ice_fraction=b.asarray(seeded.sea_ice_fraction, dtype=b.float_dtype),
        sea_ice_thickness_m=b.asarray(seeded.sea_ice_thickness_m, dtype=b.float_dtype),
        **{name: b.asarray(value, dtype=b.float_dtype)
           for name, value in resolved.items()},
    )
    # Noah's snow store, depth and cover start from the analysis: the
    # persistent native state takes an array already in the namespace
    # over its zero fill, and the water target the fixer holds is formed
    # from this cold state, so the seeded snow is inside the conservation
    # total from step zero rather than appearing as created water on the
    # first land call.
    planes = seeded.planes()
    physics_arrays = {
        name: b.asarray(planes[source], dtype=b.float_dtype)
        for name, source in _NOAH_SNOW_ARRAYS
    }

    def _json_safe(value):
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, (list, tuple)):
            return [_json_safe(item) for item in value]
        if hasattr(value, "items"):
            return {str(key): _json_safe(item) for key, item in value.items()}
        return str(value)

    provenance = {
        "mode": "analysis",
        "mapping": str(mapping_path),
        "mapping_sha256": _json_safe(getattr(frame, "mapping_sha256", None)),
        "input_sha256": _json_safe(getattr(frame, "input_sha256", None)),
        "source_cycle": None if getattr(frame, "source_cycle", None) is None
        else str(frame.source_cycle),
        "valid_time": None if getattr(frame, "valid_time", None) is None
        else str(frame.valid_time),
        "analysis_levels": int(levels.size),
        "analysis_vertical_units": vertical_units,
        "analysis_top": _json_safe(analysis_top),
        "surface_pressure_adjustment_pa": {
            "max": float(np.max(ps_model - ps_src)),
            "min": float(np.min(ps_model - ps_src)),
        },
        "surface_pressure_reduction": (
            "hydrostatic-through-the-source-virtual-temperature-profile" if enabled("start_pressure") else
            "hypsometric-virtual-temperature-interpolated-in-ln-p-to-"
            "source-surface-pressure"
        ),
        "wind_balance": "none-analysis-winds-taken-as-analysed",
        "condensate": "not-ingested-model-starts-condensate-free",
        "statics": _json_safe(statics_provenance),
        "surface_seeding": _json_safe(seeded.provenance),
        # Every required field's product: the primary mapping's name, or
        # the fill's where a surface group came from the second product.
        "field_sources": {
            name: (
                mapping_path.name
                if getattr(frame.fields[name], "source", "primary") == "primary"
                else (fill_mapping_path.name if fill_mapping_path else "fill")
            )
            for name in _REQUIRED_FIELDS
        },
        # How each decode was obtained: where its scratch went, whether
        # the engine's mapping validator had to be adapted, and which
        # engine version answered.  A run that says nothing about this
        # leaves a reader to infer it from a version number.
        "decode": _json_safe(decode_receipts) or None,
        "fill": _json_safe(getattr(frame, "fill", None)),
        "soil_water_floor": _json_safe(soil_water_floor),
        "open_water_skin": _json_safe(open_water_skin_record),
        "coastal_land_surface": _json_safe(coastal_record),
        "soil_layers": _json_safe(soil_layers),
        "era5_completion": _json_safe(era5_completion),
    }
    if orography_n0 > 0.0:
        # Only a filtered start carries it: an unfiltered provenance has
        # the key set it had before the option existed.
        provenance["orography_filter"] = {
            "half_degree": orography_n0,
            "factor": "exp(-ln2*(n(n+1)/(n0(n0+1)))^2), degree 0 kept",
        }
    if sampling == "area_mean":
        provenance["terrain_sampling"] = (
            "area_mean: cos-latitude mean of the source points in each Gaussian cell "
            "(arwen_global.terrain_area_mean), then the transform")
    if getattr(cfg, "orography_filter_drag_variance", False):
        # Not JSON: the runner takes it out before the provenance is written
        # and adds it to the drag's VAR (runner.add_unresolved_terrain_variance).
        provenance["_unresolved_terrain_variance_m2"] = (
            area_terrain - np.asarray(phi_model, dtype=np.float64) / GRAVITY_M_S2) ** 2
    if world_provenance is not None:
        # Absent for Earth: an Earth provenance has the key set it had
        # before worlds existed.
        provenance["world"] = _json_safe(world_provenance)
        # Package 2.2's block: only a world's receipt carries it.
        provenance["world_sea"] = _json_safe({
            "frame": world_sea_frame_record,
            "open_water": world_sea_record,
        })
    if world_statement is not None:
        # Package 1.6: only for a world; Earth's provenance keeps its keys.
        provenance["world_statement"] = {
            "sha256": world_statement.sha256, **world_statement.record()}
    if (world is not None and world.is_invented
            and getattr(frame, "world_frame", None) is not None):
        # Package 2.6: every rule and number the invented-world frame was
        # built by.
        provenance["world_frame"] = _json_safe(frame.world_frame)
    return (
        ArwenGlobalState(
            atmosphere, surface,
            PhysicsState(arrays=physics_arrays, metadata=statics_metadata),
        ),
        b.asarray(phi_model, dtype=b.float_dtype),
        provenance,
    )


__all__ = [
    "COASTAL_FILL_PASSES",
    "OPEN_WATER_SKIN_SEARCH_PASSES",
    "open_water_skin_temperature",
    "FILL_GROUPS",
    "CompositeFrame",
    "analysis_initial_state",
    "analysis_levels_pa",
    "analysis_to_model_levels",
    "noah_soil_layer_bounds_m",
    "remap_soil_layers",
    "soil_layer_bounds_m",
    "fill_frame",
    "floor_soil_water",
    "MappingResolution",
    "PACKAGE_AUTHORITIES_DIR",
    "PACKAGE_OWN_MAPPINGS_DIR",
    "resolve_analysis_mapping",
    "resolve_analysis_mapping_row",
    "move_surface_pressure",
    "surface_virtual_temperature",
    "WORLD_FRAME_EDITOR",
    "edit_frame_for_world",
]
