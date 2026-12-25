"""The joint between the surface, the boundary layer and the column: what the ground gives up, the air gains.

THE HEAT FLUX COMES IN TWO KINDS.  The land model (Noah, Noah-MP) returns
its sensible heat flux H as energy, the W/m2 its own surface balance closes
with.  The surface layer, which is the source over sea, lake, sea ice and
land ice, forms rho c_p C_h times a difference of potential temperature
(module_sf_sfclay.F): H / pi_s, with pi_s = (p_s / 1000 hPa)**(R / c_p).
YSU diffuses potential temperature and takes H / (rho c_p) as its flux, so it
needs the second kind; the SA-TKE-EDMF scheme diffuses temperature and needs
the first.  WRF hands each scheme whatever the plane holds.  Under YSU a land
column therefore warmed by pi_s H: 4.4 percent of the heat was lost at
855 hPa, 9 at 765 hPa and 17 at 565 hPa.  :func:`heat_flux` hands each scheme
its own kind (the correction ``land_heat``).

THE WATER GOES IN BY THE MOIST MASS AND IS COUNTED BY THE DRY.  A layer holds
``d dp / g`` of dry air (``NativeColumnBatch.dry_fraction``), and that is what
the column's water is counted with.  YSU conserves the sum of its mixing
ratios times ``dp``, so of an evaporation E the column gained d E, 0.5 to 1.3
percent less.  SA-TKE-EDMF solves for contents s = r / (1 + r_v), and its
increments came back through s / (1 - s).  :func:`column_water_rates` returns
the rates whose dry-mass sum is the water the scheme moved (the correction
``pbl_water``).

THE ICE AND THE LAKES PAY IN ENERGY.  Their skins lost the surface layer's
H / pi_s where the air gained H: 12 percent more than the air took at 680 hPa
on the Antarctic plateau, 6 at Lake Tana (:func:`surface_exner`, the
correction ``ice_lake_heat``).

THE RAIN IS THE WATER THE COLUMN LOST.  The microphysics kernels total their
rain as mixing ratio times rho dz with rho = p / (R_d T): a layer of
(1 + 0.608 q) dp / g, where the column holds (1 - q) dp / g of dry air.  The
rain on the maps and into the land was that much more than the air gave up
(:func:`fallen_share`, the correction ``rain_mass``).

CONVECTION DRIES BY THE WATER ITS HEATING CONDENSED.  Grell-Freitas balances
c_p dT against L dr over one mass, dp / g, and its rain with it; laid on the
dry mass under the column's mixing ratios its drying was (1 - q) of that, and
the column kept the heat of vapour it still held.  Its vapour and cloud come
back over the dry mass, as the boundary layer's do (the correction
``gf_water``).  The microphysics needs none of this: its heat capacity,
c_p (1 + 0.887 r), is the moist air's.
"""
from __future__ import annotations

from ..constants import KAPPA, REFERENCE_PRESSURE_PA


def surface_exner(xp, surface_pressure_pa):
    """pi_s = (p_s / 1000 hPa)**(R / c_p), float32: energy flux over the surface layer's flux."""
    ratio = xp.asarray(surface_pressure_pa, dtype=xp.float32) / xp.float32(REFERENCE_PRESSURE_PA)
    return xp.power(ratio, xp.float32(KAPPA))


def heat_flux(xp, flux, *, surface_pressure_pa, land_model, diffuses_temperature: bool):
    """The surface heat flux of the kind the scheme takes; ``land_model`` marks the columns whose flux is energy."""
    exner = surface_exner(xp, surface_pressure_pa)
    if diffuses_temperature:
        return xp.where(land_model, flux, flux * exner)
    return xp.where(land_model, flux / exner, flux)


def column_water_rates(xp, held, rates, dry_fraction, dt, *, contents: bool) -> None:
    """Rewrite ``dqv``, ``dqc``, ``dqi`` so that sum(d dr dp / g) is the water the scheme moved.

    ``held`` are the mixing ratios the scheme read.  Cloud never ends below
    zero for the division: a layer the scheme empties is emptied, no more,
    and the vapour there pays the difference (at most 2 percent of that cloud).
    """
    one, dt = xp.float32(1.0), xp.float32(dt)
    dry = xp.asarray(dry_fraction, dtype=xp.float32)
    vapour, vapour_rate = held["qv"], rates["dqv"]
    if contents:
        # r1/(1 + v1) - r0/(1 + v0) with v1 = v0 + dt dv, written without the difference of two near-equal numbers.
        scale = one / ((one + vapour) * (one + vapour + dt * vapour_rate) * dry)
    owed = xp.float32(0.0)
    for name in ("qc", "qi", "qv"):
        rate, now = rates["d" + name], held[name]
        if not contents:
            new = rate / dry
        elif name == "qv":
            new = rate * scale
        else:
            new = (rate * (one + vapour) - now * vapour_rate) * scale
        if name == "qv":
            rates["dqv"] = new - owed
        else:
            rates["d" + name] = kept = xp.maximum(new, xp.minimum(rate, -now / dt))
            owed = owed + (kept - new)


#: Rain in one call (kg/m2) under which float32's steps in the column's water hide the ratio: 0.06 mm a day.
_LEAST_RAIN_KG_M2 = 1.0e-4


def fallen_share(xp, lost_kg_m2, reported_kg_m2):
    """Water the column lost over the rain the microphysics kernel reports.

    One where it hardly rains, and where the two are more than a tenth apart: that is no matter of the layers' weight.
    """
    reported = xp.asarray(reported_kg_m2, dtype=xp.float32)
    ratio = xp.asarray(lost_kg_m2, dtype=xp.float32) / xp.maximum(reported, xp.float32(_LEAST_RAIN_KG_M2))
    kin = (reported > xp.float32(_LEAST_RAIN_KG_M2)) & (xp.abs(ratio - xp.float32(1.0)) < xp.float32(0.1))
    return xp.where(kin, ratio, xp.float32(1.0))
