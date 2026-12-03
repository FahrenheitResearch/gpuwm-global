"""Named physics suites of the native column suite: a table, not a code path.

A suite is a NAME FOR A ROW OF NATIVE OPTIONS.  ``suite = "<name>"`` in a
config's ``[physics] native_adapter_options`` (or in the mapping handed to
:meth:`NativePhysicsOptions.from_mapping`) fills in the row's members, and
every member then runs through the same shared path a config that spelled the
members one by one would run through: the same runtime, the same water and
energy books, the same identity rules.  A new suite is a new row here and
nothing else.

THE RULES A ROW KEEPS, and the breakage each one prevents:

* A config may restate a member at the row's value, never at another value.
  ``suite = "tempo_edmf"`` with ``pbl = "ysu"`` is refused by name: a receipt
  that says one suite and ran another is a receipt nobody can read.
* The members join the identity exactly as spelled-out members would, and the
  ``suite`` key itself joins only when it is set.  With no suite every config
  hash and checkpoint of 0.4.0 keeps its bytes (``tests/
  test_arwen_global_physics_suites.py`` pins all of them).
* Each member that is reached in the engine (``gpuwm``) names the module and
  the symbols it calls (:data:`ENGINE_REQUIREMENTS`).  The suite refuses to
  start, by name, on an engine that lacks one (:func:`engine_gaps`), before
  any state is allocated: an engine without the symbol would otherwise stop
  with an ``AttributeError`` from deep inside the first physics call.

EXPERIMENTAL means: off by default, no default changed, and no forecast
skill claimed.  What each row contains and what has been measured of it is on
its page (``docs/arwen-global-tempo-edmf.md`` for ``tempo_edmf``).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

__all__ = [
    "PhysicsSuite", "PHYSICS_SUITES", "ENGINE_REQUIREMENTS",
    "resolve_suite", "suite_members", "engine_requirements", "engine_gaps",
    "refuse_missing_engine",
]


@dataclass(frozen=True)
class PhysicsSuite:
    """One row: a suite name, its status and the native options it sets."""

    name: str
    #: "experimental" for every row today: off by default, no skill claimed.
    status: str
    #: The native options the row sets, by option name.
    members: Mapping[str, object]
    #: One line a reader can check against the members.
    summary: str
    #: The page that says what the row contains and what was measured.
    page: str
    notes: tuple[str, ...] = field(default=())
    #: The suite's device bytes beyond the default column suite the door's
    #: memory fit was measured on, in float32 arrays per grid point and level
    #: (arwen_global.sizing prices nlev x points x 4 bytes of each, held
    #: whole at every band count).  Taken from the suite's measured peaks.
    device_arrays_per_level: float = 0.0
    #: The suite's device bytes that do not scale with the grid: workspaces
    #: its engine bounds by bytes rather than by columns or levels (priced
    #: whole beside device_arrays_per_level).  Taken from the same peaks.
    device_fixed_bytes: int = 0


#: The rows.  ``tempo_edmf`` is the name the hex engine's suite of the same
#: composition carries too (gpuwm-hex ``--physics-suite=tempo_edmf``), so the
#: two engines spell one choice one way.
PHYSICS_SUITES: Mapping[str, PhysicsSuite] = MappingProxyType({
    "tempo_edmf": PhysicsSuite(
        name="tempo_edmf",
        status="experimental",
        members=MappingProxyType({
            "radiation": "rrtmgp",
            "surface_layer": "sfclay",
            "sfclay_option": 1,
            "land_surface": "noahmp",
            "pbl": "satmedmf_fp64",
            "orographic_drag": "gsl",
            "nonorographic_gwd": "none",
            "cumulus": "gfs_sas",
            "sas_pgcon": 0.55,
            "sas_shalconv": 0,
            "shallow_cumulus": "nscv",
            "microphysics": "tempo",
            "tempo_cloud_optics": "thompson",
            "tempo_water_closure": "trim",
            "radiation_cloud_fraction": "thompson2016",
            "radiation_convective_cloud": "samf",
        }),
        summary=(
            "RRTMGP radiation, the revised MM5 surface layer (sfclay_option 1), "
            "the engine's Noah-MP land model, the SA-TKE-EDMF boundary layer in "
            "double precision with the GSL orographic drag (WRF gwd_opt 3), SAS "
            "deep convection (WRF cu_physics 94, its own shallow branch off), "
            "the NSCV shallow convection (WRF shcu_physics 4) and TEMPO v3.2.5 "
            "microphysics, radiated with the Thompson family's cloud optics "
            "and its cloud fraction (WRF icloud 3, Thompson et al. 2016)"),
        page="docs/arwen-global-tempo-edmf.md",
        notes=(
            "the GSL drag's small-scale statistics are a stand-in: the statics "
            "build the 10-arcminute set only, and the small-scale variance is "
            "taken as 0.35 times its variance (physics.orographic_drag."
            "GSL_SMALL_SCALE_VARIANCE_STANDIN)",
        ),
        # MEASURED 28 Nov 2026, front door, GDAS 2026-11-20 00Z, one band,
        # nothing parked, after the adapter's SA-TKE-EDMF columns were packed
        # per chunk and TEMPO's work area handed back after each call: the
        # pool's live peak against the figure the door holds for the default
        # suite's plan of the same shape (a completed run's row, sizing.
        # COMPLETED_PLAN_PEAKS):
        #   T255 L40   9,940,865,024 - 7,191,547,904  = 2,749,317,120 (RTX 5070 Ti)
        #   T255 L127 19,654,412,800 - 16,591,554,560 = 3,062,858,240 (RTX 5090)
        # 87 more levels on 294,912 points add 313,541,120 bytes: 3.055
        # float32 arrays per point and level, and the rest, 2.605e9 bytes, does
        # not scale with the grid: the engine bounds its two largest
        # workspaces by bytes (TEMPO's column work area, max_work_bytes 4 GiB;
        # SA-TKE-EDMF's launch workspace, a quarter of the free memory between
        # 0.5 and 4 GiB).  Rounded up, 3.06 arrays and 2,605,000,000 bytes
        # price both T255 shapes within 0.6 MB above what they measured, T383
        # L127 at four bands with every slice parked 8.6 percent above
        # (23,081,519,616 measured beside the default suite's 21,421,576,192,
        # RTX 5090), and T127 L40 55 percent above (4,786,991,616 measured;
        # the door prices that shape's default suite from the model, 4.77e9,
        # where its day measured 2,716,840,960; RTX 4090).  The row before
        # this one, 143 arrays and no fixed part from the 26 Nov T255 L40
        # peak of 12.98 GiB, priced T255 L127 at 21.4 GB of suite alone.
        device_arrays_per_level=3.06,
        device_fixed_bytes=2_605_000_000,
    ),
})


#: Option value -> the engine module and the symbols the native runtime calls
#: in it, for every member that is reached in ``gpuwm`` rather than carried in
#: this package.  The symbols are present in gpuwm 3.0.5 through 3.0.8; the
#: suite's own engine files moved in 3.0.8 (the convective cloud, the
#: SA-TKE-EDMF workspace, TEMPO's closed limiters), and it is measured there
#: (docs/arwen-global-tempo-edmf.md, "What it needs from gpuwm").
ENGINE_REQUIREMENTS: Mapping[tuple[str, str], tuple[str, tuple[str, ...]]] = MappingProxyType({
    ("land_surface", "noahmp"): ("gpuwm.core.noahmp_runtime", (
        "NoahmpRuntimeParameters", "NoahmpSolarGeometry",
        "SurfacePrecipitationForcing", "noahmp_cold_start", "noahmp_lsm_step",
        "NOAHMP_STATE_2D", "NOAHMP_STATE_INT_2D", "NOAHMP_STATE_SNOW_3D",
        "NOAHMP_STATE_SNOWSOIL_3D", "NOAHMP_DIAGNOSTICS_2D")),
    ("pbl", "satmedmf_fp64"): ("gpuwm.core.satmedmf", (
        "run_device", "recover_physics_rates")),
    ("orographic_drag", "gsl"): ("gpuwm.core.terrain_drag", (
        "launch_gwdo_gsl", "gsl_kpblmax")),
    ("cumulus", "gfs_sas"): ("gpuwm.core.sas", ("GfsSas",)),
    ("shallow_cumulus", "nscv"): ("gpuwm.core.shcu_nscv", ("launch_shcu_nscv",)),
    ("microphysics", "tempo"): ("gpuwm.core.tempo_runtime", (
        "TempoRuntime", "TempoConfig")),
})

#: This package's engine pin, said in every refusal.  The suite's convective
#: cloud for the radiation and its SA-TKE-EDMF launch on a 16 GB card at T255
#: need gpuwm 3.0.8 (measured on it).
ENGINE_PIN = "gpuwm>=3.0.8,<3.1"


def resolve_suite(name: object) -> PhysicsSuite:
    """The row called ``name`` (case-insensitive), or a refusal naming the rows."""
    key = str(name).strip().lower()
    row = PHYSICS_SUITES.get(key)
    if row is None:
        raise ValueError(
            f"unknown physics suite {name!r}; the suites are: "
            + ", ".join(sorted(PHYSICS_SUITES))
            + " (or leave suite out for the default physics)")
    return row


def suite_members(raw: Mapping[str, object]) -> dict[str, object]:
    """``raw`` with its suite's members filled in, or ``raw`` unchanged when it
    names no suite.  A member spelled at another value is refused by name."""
    merged = dict(raw)
    name = merged.get("suite")
    if name is None:
        return merged
    row = resolve_suite(name)
    merged["suite"] = row.name
    clashes = []
    for option, value in row.members.items():
        if option in merged and not _same(merged[option], value):
            clashes.append(f"{option} = {merged[option]!r} (the suite sets {value!r})")
        merged[option] = value
    if clashes:
        raise ValueError(
            f"suite = {row.name!r} sets its members itself, and this config "
            "states " + "; ".join(clashes)
            + ": drop those options, or drop the suite and spell the physics "
            "option by option")
    return merged


def _same(left: object, right: object) -> bool:
    if isinstance(right, str):
        return str(left).strip().lower() == right
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    try:
        return float(left) == float(right)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def engine_requirements(options) -> list[tuple[str, str, str, tuple[str, ...]]]:
    """(option, value, module, symbols) for every member these options run in
    the engine."""
    out = []
    for (option, value), (module, symbols) in ENGINE_REQUIREMENTS.items():
        if str(getattr(options, option, None)).lower() == value:
            out.append((option, value, module, symbols))
    return out


def engine_gaps(options, *, importer=None) -> list[str]:
    """One sentence per engine module or symbol these options need and the
    installed engine does not carry.  Empty when nothing is missing."""
    import importlib

    load = importer or importlib.import_module
    gaps = []
    for option, value, module_name, symbols in engine_requirements(options):
        try:
            module = load(module_name)
        except ImportError as exc:
            gaps.append(f"{option} = {value!r} needs {module_name}, which the "
                        f"installed engine cannot import ({type(exc).__name__}: {exc})")
            continue
        missing = [name for name in symbols if not hasattr(module, name)]
        if missing:
            gaps.append(f"{option} = {value!r} needs {module_name}."
                        + f", {module_name}.".join(missing)
                        + ", which the installed engine does not carry")
    return gaps


def refuse_missing_engine(options, *, importer=None) -> None:
    """Raise, naming every gap, when the engine cannot run these options."""
    gaps = engine_gaps(options, importer=importer)
    if not gaps:
        return
    try:
        from importlib.metadata import version

        found = version("gpuwm")
    except Exception:  # noqa: BLE001 - the version is only named in the message
        found = "unknown"
    label = (f"suite {options.suite!r}" if getattr(options, "suite", None)
             else "these native options")
    raise RuntimeError(
        f"{label} cannot run on the installed engine (gpuwm {found}): "
        + "; ".join(gaps) + f". Install {ENGINE_PIN}.")
