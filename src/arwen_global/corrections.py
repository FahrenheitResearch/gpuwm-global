"""The defects of the reference schemes and of this model's own joints that a plain run no longer has.

Each row of :data:`CORRECTIONS` is on in every run and off in three cases: its variable set to ``0`` (the arithmetic
before the correction), strict numerics (``GPUWM_NUMERICS=strict`` or ``GPUWM_WRF_EXACT=1``: the carried schemes word for
word), and an adjoint door (:func:`arwen_global.turbo.select_earlier_path`: the derivatives are of the earlier step).
What each one moves, and by how much, is in ``docs/ARWEN_GLOBAL.md`` ("Corrections").
"""
from __future__ import annotations

import os

#: name -> (variable, what a run has with it).
CORRECTIONS: dict[str, tuple[str, str]] = {
    "sun": (
        "ARWEN_GLOBAL_FIX_SUN",
        "the Astronomical Almanac's sun and 1361 W/m2 at one astronomical unit, for WRF radconst's circular orbit from a "
        "fixed 22 March and 1370 W/m2 (arwen_global.sun)",
    ),
    "off_centring": (
        "ARWEN_GLOBAL_FIX_OFF_CENTRING",
        "the semi-Lagrangian step weighs the residual at the two ends of the path as it weighs the linear terms "
        "(arwen_global.semilag.step.ResidualWeights), so a steady flow stays steady",
    ),
    "start_pressure": (
        "ARWEN_GLOBAL_FIX_START_PRESSURE",
        "the analysis's surface pressure is moved onto the model's ground through the analysis's own temperature profile "
        "(arwen_global.analysis_initial.move_surface_pressure), so the column above keeps its heights",
    ),
    "land_heat": (
        "ARWEN_GLOBAL_FIX_LAND_HEAT",
        "the boundary-layer scheme gets the surface heat flux in its own kind, an energy flux or a flux of potential "
        "temperature (arwen_global.physics.pbl_budget), so high ground gives the air all of its heat",
    ),
    "pbl_water": (
        "ARWEN_GLOBAL_FIX_PBL_WATER",
        "the boundary layer's water is added over the dry mass the column's water is counted with "
        "(arwen_global.physics.pbl_budget), so the air gains what the surface evaporates",
    ),
    "ice_lake_heat": (
        "ARWEN_GLOBAL_FIX_ICE_LAKE_HEAT",
        "sea ice, land ice and lakes lose the energy the air gains, not the surface layer's flux of potential "
        "temperature (arwen_global.physics.pbl_budget)",
    ),
    "edmf_air_density": (
        "ARWEN_GLOBAL_FIX_EDMF_AIR_DENSITY",
        "the SA-TKE-EDMF boundary layer turns the surface's heat and evaporation into kinematic fluxes with the density "
        "of moist air, the one its layers weigh by",
    ),
    "rain_mass": (
        "ARWEN_GLOBAL_FIX_RAIN_MASS",
        "the microphysics' rain, snow and graupel on the maps and into the land are the water the column lost, "
        "not the kernel's sum over layers weighed as dry air at the moist pressure",
    ),
    "gf_water": (
        "ARWEN_GLOBAL_FIX_GF_WATER",
        "the Grell-Freitas convection takes from the column the water its heating condensed: its rates are per unit of "
        "air and are laid on the dry part of it",
    ),
}


def enabled(name: str) -> bool:
    """Whether the correction ``name`` runs in this process now."""
    from . import turbo

    variable = CORRECTIONS[name][0]
    raw = os.environ.get(variable, "").strip()
    if raw not in ("", "0", "1"):
        raise ValueError(f"{variable} takes 1 or 0, got {raw!r}")
    if turbo._strict():
        if raw == "1":
            raise ValueError(f"{variable}=1 asks strict numerics to change the carried schemes' words; unset one of them")
        return False
    return raw != "0" and not turbo._EARLIER_PATH


def receipt() -> dict[str, bool]:
    return {name: enabled(name) for name in CORRECTIONS}
