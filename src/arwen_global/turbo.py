"""The atmosphere's experimental fast parts: switches, off by default.

Each part below trades the default arithmetic for a faster form whose
values differ from the default at rounding level or a little beyond, so
none of them is on unless asked for.  With none of these variables set
the run is the default run, word for word.

``ARWEN_GLOBAL_TURBO=1`` turns every part on (and the dynamic ocean's fast
switches, which read the umbrella from here); ``ARWEN_GLOBAL_TURBO_<PART>=1``
turns on one.  A switch is on when set to ``1`` and off for any other value.  The words, what each part does and what it moves are in
``docs/ARWEN_GLOBAL.md`` ("Experimental fast parts").

Strict numerics (``GPUWM_NUMERICS=strict``, or ``GPUWM_WRF_EXACT=1``) is the
package's proof mode and refuses every part by name: a run asked to be
word-for-word cannot also be asked to change its words.

The variables are read when a part is reached, so a process that sets one
mid-run gets it from the next call on; the kernel caches key on the
setting, so a switched module is compiled once per setting.
"""
from __future__ import annotations

import os

UMBRELLA = "ARWEN_GLOBAL_TURBO"

#: Each part's own variable and one line of what it does.
PARTS: dict[str, tuple[str, str]] = {
    "physics": (
        "ARWEN_GLOBAL_TURBO_PHYSICS",
        "the carried physics kernels in native binary32 (hardware expf/logf/"
        "powf in place of the glibc-exact float32 routines, the surface "
        "layer's log ratio, Noah's energy residuals and the McICA generator "
        "in binary32 where they were binary64, the RTE g-point fold by warp "
        "shuffle)",
    ),
    "spectral": (
        "ARWEN_GLOBAL_TURBO_SPECTRAL",
        "the Legendre contraction as one GEMM per order over the real and "
        "imaginary parts together, against the whole dense table held once",
    ),
    "tracer_fixer": (
        "ARWEN_GLOBAL_TURBO_TRACER_FIXER",
        "the semi-Lagrangian tracer mass fixer in four batched kernels",
    ),
    "positivity": (
        "ARWEN_GLOBAL_TURBO_POSITIVITY",
        "the vapour hole filler and the water readings in one kernel each, "
        "no re-projection of the vapour when the step left none negative, "
        "and the model-top pressure averaged on the card",
    ),
    "sponge": (
        "ARWEN_GLOBAL_TURBO_SPONGE",
        "the dry sponge synthesizes and analyzes its own top levels only",
    ),
    "lipschitz": (
        "ARWEN_GLOBAL_TURBO_LIPSCHITZ",
        "the trajectory fold gate's derivatives and norms in one kernel",
    ),
    "skip_checks": (
        "ARWEN_GLOBAL_TURBO_SKIP_CHECKS",
        "the native physics bridge skips its per-call self-checks (the "
        "caller-mutation fingerprints and the repeated value checks the "
        "suite has already made); the forecast is the same, a defect in "
        "the adapter is no longer caught at the call",
    ),
}


class TurboRefused(ValueError):
    """A fast part asked for under strict numerics."""


def switch_on(name: str, environ=None) -> bool:
    """The package's one reading of an experimental fast switch (these
    parts, the umbrella and the dynamic ocean's switches): on when set to
    ``1``, off for any other value or when unset."""
    return (os.environ if environ is None else environ).get(name, "").strip() == "1"


def umbrella_on(environ=None) -> bool:
    """``ARWEN_GLOBAL_TURBO=1``: every experimental fast part of the package,
    the atmosphere's here and the dynamic ocean's (ocean_dyn/fast_switches.py)."""
    return switch_on(UMBRELLA, environ)


def _on(name: str) -> bool:
    return switch_on(name)


def requested(part: str) -> bool:
    """Whether ``part`` is asked for, by its own variable or the umbrella
    (no strict-numerics check; :func:`enabled` is the one callers use)."""
    try:
        variable = PARTS[part][0]
    except KeyError:
        raise KeyError(f"no turbo part {part!r}; the parts are {', '.join(PARTS)}") from None
    return _on(UMBRELLA) or _on(variable)


def requested_parts() -> tuple[str, ...]:
    """Every part asked for, in :data:`PARTS` order."""
    return tuple(part for part in PARTS if requested(part))


def _strict() -> bool:
    try:
        from gpuwm import numerics
    except ImportError:  # pragma: no cover - gpuwm is a hard dependency
        return False
    return numerics.mode() == "strict"


def asked_variables() -> list[str]:
    """The variables that asked for a part, as set: the umbrella first,
    then each part's own (empty when no part is asked for)."""
    named = [UMBRELLA] if _on(UMBRELLA) else []
    named += [PARTS[part][0] for part in PARTS if _on(PARTS[part][0])]
    return named


def refuse_under_strict() -> None:
    """Raise :class:`TurboRefused` naming every requested part when the
    process runs strict numerics; nothing when no part is requested."""
    parts = requested_parts()
    if parts and _strict():
        names = ", ".join(asked_variables())
        raise TurboRefused(
            f"{names} asked for under strict numerics (GPUWM_NUMERICS=strict "
            "or GPUWM_WRF_EXACT=1): the experimental fast parts change the "
            "forecast's words and strict numerics is the word-for-word proof "
            "mode; unset them or run fast numerics"
        )


def enabled(part: str) -> bool:
    """Whether ``part`` runs: requested, and refused by name under strict
    numerics rather than run."""
    if not requested(part):
        return False
    refuse_under_strict()
    return True


def receipt() -> dict[str, object]:
    """The receipt's record of the parts in effect (empty when none)."""
    parts = requested_parts()
    return {
        "parts": list(parts),
        "umbrella": _on(UMBRELLA),
        "variables": {PARTS[part][0]: _on(PARTS[part][0]) for part in parts},
    }


def console_line() -> str | None:
    """The one console line a run under a fast part prints before its first
    step, or None when no part is asked for (a default run prints nothing
    new): how many parts, that they are experimental, and the variables."""
    parts = requested_parts()
    if not parts:
        return None
    noun = "part" if len(parts) == 1 else "parts"
    return (f"turbo: {len(parts)} experimental fast {noun} on "
            f"({', '.join(parts)}; set by {', '.join(asked_variables())}); "
            "the forecast's values differ from the default run's")


def checkpoint_record() -> dict[str, object] | None:
    """What a checkpoint written under a part records of it (its metadata's
    ``turbo`` entry), or None when no part is asked for: a default
    checkpoint carries no entry, so its bytes are the ones it was."""
    parts = requested_parts()
    if not parts:
        return None
    return {"parts": list(parts), "variables": asked_variables()}


def derivative_refusal(door: str) -> str | None:
    """Why ``door`` (an adjoint, tangent-linear or gradient-check door)
    refuses to run, or None when no part is asked for.  Every part changes
    the forward step the derivatives are taken of, and the hand-written and
    generated derivatives are of the default step, so a gradient (and a
    gradient check) under a part would be of a step that does not run."""
    if not requested_parts():
        return None
    return (
        f"{', '.join(asked_variables())} set: the experimental fast parts "
        "change the forward step, and the derivatives are of the default "
        f"step, so {door} under them would not be the derivative of the run; "
        "unset them for the adjoint doors"
    )


__all__ = [
    "PARTS",
    "UMBRELLA",
    "TurboRefused",
    "asked_variables",
    "checkpoint_record",
    "console_line",
    "derivative_refusal",
    "enabled",
    "receipt",
    "refuse_under_strict",
    "requested",
    "requested_parts",
    "switch_on",
    "umbrella_on",
]
