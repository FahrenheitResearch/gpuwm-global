# SPDX-License-Identifier: Apache-2.0
"""The dynamic ocean's fast switches and strict numerics' refusal of them.

* ``GPUWM_OCEAN_FAST_CUDA``: the tripolar ocean step and the 5-category sea ice through fused binary64 CUDA
  kernels and CUDA graphs on a card.  **On by default on a tripolar grid** (unset); ``=0`` keeps the earlier
  array kernels, and strict numerics (below) take the earlier kernels by themselves.  A regular (stage 1) grid
  takes its fused KPP and vertical-diffusion column kernels only when the switch is set to ``1``.  The kernels
  sum in other orders than the array code, so the values differ from the earlier kernels' at rounding level
  and grow apart over a run as any two orderings do.
* ``ARWEN_OCEAN_MIXED_PREC=1`` (experimental, off by default): the fused step above (set alone it turns it on,
  whatever ``GPUWM_OCEAN_FAST_CUDA`` says) with the equation of state
  and N^2, KPP, the momentum tendencies and their vertical solve, the tracer advection and horizontal
  diffusion fluxes, the tracers' vertical solve and the sea ice's mEVP subcycles in binary32.  The prognostic state, the barotropic subcycles
  and every flux divergence that changes heat, salt or volume stay binary64, so the books close as before; the
  values move further than rounding (docs/ARWEN_GLOBAL_DYNAMIC_OCEAN.md has the measured difference).
* ``ARWEN_GLOBAL_TURBO=1``: the package's one switch for its fast parts (read in arwen_global/turbo.py, its
  members listed in arwen_global/fast_profile.py); in the dynamic ocean it turns on both switches above.  A
  switch that is set is on at ``1`` and off at any other value.  ``ARWEN_GLOBAL_TURBO=0`` gives the
  atmosphere its 0.5.2 default step and leaves this ocean on its own default, which was 0.5.2's too;
  ``GPUWM_OCEAN_FAST_CUDA=0`` takes the ocean's earlier kernels.

With ``GPUWM_OCEAN_FAST_CUDA=0`` (or strict numerics) and neither of the other two set, nothing of it is
imported or built and the step is the earlier kernels', byte for byte.  Under the engine's strict numerics
(``GPUWM_NUMERICS=strict`` or ``GPUWM_WRF_EXACT=1``) the unset fast switch means the earlier kernels, and a
switch set to ``1`` is refused by name on every grid (a regular stage 1 grid takes the fused KPP and column
kernels under it too): a proof run must not take values from kernels that are not the referee's.
"""
from __future__ import annotations

import os

from ..turbo import UMBRELLA, switch_on

FAST_CUDA = "GPUWM_OCEAN_FAST_CUDA"
MIXED_PREC = "ARWEN_OCEAN_MIXED_PREC"


class OceanSwitchRefusal(ValueError):
    """An experimental ocean switch was set where it may not run."""


def _value(name: str, environ=None):
    """The switch's value, stripped, or None when it is unset or empty."""
    v = (environ if environ is not None else os.environ).get(name)
    v = None if v is None else v.strip()
    return v or None


def _on(name: str, environ=None) -> bool:
    return switch_on(name, environ)


def umbrella_on(environ=None) -> bool:
    """``ARWEN_GLOBAL_TURBO=1``: both ocean switches at once (the umbrella and its reading are the package's,
    arwen_global/turbo.py)."""
    return _on(UMBRELLA, environ)


def mixed_prec_on(environ=None) -> bool:
    """``ARWEN_OCEAN_MIXED_PREC=1`` or the umbrella."""
    return _on(MIXED_PREC, environ) or umbrella_on(environ)


def fast_cuda_on(environ=None, *, default: bool = False) -> bool:
    """The fused step.  The mixed-precision switch or the umbrella turn it on (they run on it: a binary32
    switch never goes unheard on the array code); else ``GPUWM_OCEAN_FAST_CUDA=1`` turns it on and any other
    value (``0``) off; unset, ``default`` decides (the tripolar ocean and its sea ice pass True), except under
    strict numerics, which take the earlier kernels."""
    env = environ if environ is not None else os.environ
    if mixed_prec_on(env):
        return True
    v = _value(FAST_CUDA, env)
    if v is not None:
        return v == "1"
    return bool(default) and not strict_numerics(env)


def set_switches(environ=None) -> list[str]:
    """The experimental ocean switches set in ``environ``, by name."""
    return [name for name in (FAST_CUDA, MIXED_PREC, UMBRELLA) if _on(name, environ)]


def strict_numerics(environ=None) -> bool:
    """The engine's strict numerics, read from the environment as gpuwm/numerics.py reads it
    (``GPUWM_WRF_EXACT=1``, or ``GPUWM_NUMERICS=strict``).  Read here rather than imported, so the package's
    measured engine boundary (tools/measure_boundary.py) does not grow; tests/test_ocean_dyn_fast_switches.py
    holds the two readings together."""
    env = environ if environ is not None else os.environ
    if env.get("GPUWM_WRF_EXACT", "0") == "1":
        return True
    return (env.get("GPUWM_NUMERICS") or "fast").strip().lower() == "strict"


def refuse_under_strict(environ=None) -> None:
    """THE BREAKAGE THIS PREVENTS: a strict-numerics run (a proof run against the referee) taking its ocean
    from the fused or binary32 kernels without a word."""
    names = set_switches(environ)
    if names and strict_numerics(environ):
        raise OceanSwitchRefusal(
            f"{', '.join(n + '=1' for n in names)} is refused under strict numerics: the fused ocean kernels "
            "are not the referee's arithmetic; unset it for a strict run")


__all__ = ["FAST_CUDA", "MIXED_PREC", "UMBRELLA", "OceanSwitchRefusal", "fast_cuda_on", "mixed_prec_on",
           "refuse_under_strict", "set_switches", "strict_numerics", "umbrella_on"]
