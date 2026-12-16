# SPDX-License-Identifier: Apache-2.0
"""Every switch ``ARWEN_GLOBAL_TURBO=1`` turns on, listed here and nowhere
else.

The switch is named and read in :mod:`arwen_global.turbo` (``UMBRELLA``,
``switch_on``); the atmosphere's parts and the dynamic ocean's switches both
take that reading.  :data:`MEMBERS` is what it turns on, by variable, with the
part of the model each belongs to.  ``docs/ARWEN_GLOBAL.md`` ("The fast
profile") carries the same list as a table, and
``tests/test_arwen_global_fast_profile.py`` holds the two to each other both
ways: a member added here and not documented, or documented and not here,
fails.
"""
from __future__ import annotations

from dataclasses import dataclass

from .turbo import PARTS


@dataclass(frozen=True)
class Member:
    variable: str
    component: str
    what: str


def _atmosphere_members() -> tuple[Member, ...]:
    return tuple(Member(variable, "atmosphere", what) for variable, what in PARTS.values())


#: The dynamic ocean's two switches (``ocean_dyn/fast_switches.py``).  The
#: names are spelled here rather than imported so this module stays light;
#: the test checks them against that module's constants.
OCEAN_MEMBERS: tuple[Member, ...] = (
    Member("GPUWM_OCEAN_FAST_CUDA", "ocean",
           "the tripolar ocean and its 5-category sea ice through fused binary64 kernels "
           "(the default on a tripolar grid on a card since 0.5.2; =0 takes the earlier kernels)"),
    Member("ARWEN_OCEAN_MIXED_PREC", "ocean",
           "the fused ocean step with its auxiliaries, fluxes, KPP, momentum and the sea ice's "
           "mEVP subcycles in binary32; the prognostic state, the barotropic subcycles and every "
           "flux divergence stay binary64"),
)

#: Every switch ``ARWEN_GLOBAL_TURBO=1`` turns on, the atmosphere's first.
MEMBERS: tuple[Member, ...] = _atmosphere_members() + OCEAN_MEMBERS


def member_variables() -> tuple[str, ...]:
    return tuple(member.variable for member in MEMBERS)


__all__ = ["MEMBERS", "Member", "OCEAN_MEMBERS", "member_variables"]
