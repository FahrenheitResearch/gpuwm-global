"""The atmosphere's fast parts, all of them on by default.

Each part below trades the earlier arithmetic for a faster form whose
values differ from it at rounding level or a little beyond.

THE DEFAULT (:data:`DEFAULT_PARTS`): every part runs in a fast-numerics run
with nothing set (``PHYSICS``, ``POSITIVITY``, ``SPONGE`` and ``LIPSCHITZ``
since 0.5.3, all seven since 0.5.4).  The earlier arithmetic of each stays
behind its switch: ``ARWEN_GLOBAL_TURBO=0`` takes it for all, and the part's
own variable set to ``0`` (``ARWEN_GLOBAL_TURBO_PHYSICS=0``) for that part;
strict numerics takes it for all without being asked; and so does every
adjoint door, for the rest of its process (:func:`select_earlier_path`),
because the derivatives are of the earlier step.  With all on the earlier
path the run is 0.5.2's default run, word for word.

TWO PARTS HOLD CARD MEMORY (:data:`CARD_MEMORY_PARTS`): ``SPECTRAL`` its dense
tables and ``TRACER_FIXER`` every species' room and weight at once.  The run
door gives them to a run only where the card holds them with the plan it would
take without them; elsewhere the part takes its earlier path
(:func:`step_back`), one console line says why, and the run is never refused,
banded or spilled for a part nobody asked for
(``sizing.settle_card_memory_parts``).

``ARWEN_GLOBAL_TURBO=1`` asks for every part by name (and for the dynamic
ocean's fast switches, which read the umbrella from here), the two above
whatever they hold; ``ARWEN_GLOBAL_TURBO_<PART>=1`` asks for one.

THE ONE READING of a switch, here and in the dynamic ocean: on when set to
``1``, off when set to anything else, the default when unset or empty.  The
words, what each part does and what it moves are in ``docs/ARWEN_GLOBAL.md``
("Fast parts").

Strict numerics (``GPUWM_NUMERICS=strict``, or ``GPUWM_WRF_EXACT=1``) is the
package's proof mode and refuses by name every part ASKED for with ``1``: a
run asked to be word-for-word cannot also be asked to change its words.  A
default part nobody asked for is not refused there; strict numerics runs its
earlier path.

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


#: The parts a default fast-numerics run takes (see the module text): all of
#: them.  Against observations over the T255 L40 GFS 2024-05-21 00Z 48 h case,
#: on two card types, none measured a loss outside the spread of
#: same-precision rounding perturbations of the same case.
DEFAULT_PARTS: tuple[str, ...] = tuple(PARTS)

#: The default parts that hold card memory the earlier path does not.
CARD_MEMORY_PARTS: tuple[str, ...] = ("spectral", "tracer_fixer")

#: Default parts this run takes the earlier path for, and why
#: (:func:`step_back`, set by the run door for :data:`CARD_MEMORY_PARTS`).
_STEPPED_BACK: dict[str, str] = {}

#: Set by :func:`select_earlier_path` (an adjoint door): the default parts
#: take their earlier path for the rest of the process.
_EARLIER_PATH = False


class TurboRefused(ValueError):
    """A fast part asked for under strict numerics."""


def switch_on(name: str, environ=None) -> bool:
    """The package's one reading of a fast switch (these parts, the umbrella
    and the dynamic ocean's switches): on when set to ``1`` and for no other
    value.  :func:`switch_off` tells a switch set off from one not set."""
    return (os.environ if environ is None else environ).get(name, "").strip() == "1"


def umbrella_on(environ=None) -> bool:
    """``ARWEN_GLOBAL_TURBO=1``: every fast part of the package, the
    atmosphere's here and the dynamic ocean's (ocean_dyn/fast_switches.py)."""
    return switch_on(UMBRELLA, environ)


def _on(name: str) -> bool:
    return switch_on(name)


def switch_off(name: str, environ=None) -> bool:
    """The other side of :func:`switch_on`: the switch is set, and to
    something other than ``1``.  Unset (or empty) is neither on nor off: a
    default part then runs."""
    value = (os.environ if environ is None else environ).get(name, "").strip()
    return value not in {"", "1"}


def _off(name: str) -> bool:
    return switch_off(name)


def requested(part: str) -> bool:
    """Whether ``part`` is ASKED for with ``1``, by its own variable or the
    umbrella (no strict-numerics check; :func:`enabled` is the one callers
    use).  A default part nobody asked for is not requested: it runs by
    default (:func:`by_default`)."""
    try:
        variable = PARTS[part][0]
    except KeyError:
        raise KeyError(f"no turbo part {part!r}; the parts are {', '.join(PARTS)}") from None
    return _on(UMBRELLA) or _on(variable)


def by_default(part: str) -> bool:
    """Whether the default part ``part`` runs without being asked: not set
    to ``0`` by its variable or the umbrella, not under strict numerics, and
    not in a process an adjoint door has opened."""
    if part not in PARTS:
        raise KeyError(f"no turbo part {part!r}; the parts are {', '.join(PARTS)}")
    if part not in DEFAULT_PARTS or _EARLIER_PATH or part in _STEPPED_BACK:
        return False
    if _off(PARTS[part][0]) or _off(UMBRELLA):
        return False
    return not _strict()


def default_parts_in_effect() -> tuple[str, ...]:
    """The default parts this run takes without being asked."""
    return tuple(part for part in DEFAULT_PARTS if not requested(part) and by_default(part))


def earlier_path_parts() -> tuple[str, ...]:
    """The default parts this run takes the earlier path for (set to ``0``,
    strict numerics, or an adjoint door)."""
    return tuple(part for part in DEFAULT_PARTS if not requested(part) and not by_default(part))


def step_back(part: str, reason: str | None) -> None:
    """The run door's decision for a default part that holds card memory:
    with a ``reason`` the part takes its earlier path from here on, with
    None it runs again.  A part asked for with ``1`` runs whatever is
    recorded here."""
    if part not in PARTS:
        raise KeyError(f"no turbo part {part!r}; the parts are {', '.join(PARTS)}")
    if reason is None:
        _STEPPED_BACK.pop(part, None)
    else:
        _STEPPED_BACK[part] = str(reason)


def stepped_back() -> dict[str, str]:
    """The default parts the run door took back, and why, for a run that
    would otherwise take them."""
    return {} if _EARLIER_PATH or _strict() else {
        part: why for part, why in _STEPPED_BACK.items()
        if not requested(part) and not _off(PARTS[part][0]) and not _off(UMBRELLA)}


def select_earlier_path() -> None:
    """Every default part takes its earlier path from here on in this
    process: called by the adjoint doors, whose derivatives are of the
    earlier step.  A part asked for with ``1`` is refused there instead
    (:func:`derivative_refusal`)."""
    global _EARLIER_PATH
    _EARLIER_PATH = True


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
            "or GPUWM_WRF_EXACT=1): the fast parts change the "
            "forecast's words and strict numerics is the word-for-word proof "
            "mode; unset them or run fast numerics"
        )


def enabled(part: str) -> bool:
    """Whether ``part`` runs: asked for (and refused by name under strict
    numerics rather than run), or a default part that runs by default."""
    if requested(part):
        refuse_under_strict()
        return True
    return by_default(part)


def receipt() -> dict[str, object]:
    """The receipt's record of the parts: those asked for, the default
    parts in effect, and the default parts on their earlier path."""
    parts = requested_parts()
    return {
        "parts": list(parts),
        "umbrella": _on(UMBRELLA),
        "variables": {PARTS[part][0]: _on(PARTS[part][0]) for part in parts},
        "default_parts": list(default_parts_in_effect()),
        "earlier_path": list(earlier_path_parts()),
        "stepped_back": stepped_back(),
    }


def console_line() -> str | None:
    """The one console line about the fast parts a run prints before its
    first step: the parts asked for by name, or a default part on its earlier
    path because the card does not hold it, and why.  None for a run that
    takes every part with nothing set."""
    parts = requested_parts()
    if parts:
        noun = "part" if len(parts) == 1 else "parts"
        return (f"turbo: {len(parts)} fast {noun} asked for by name "
                f"({', '.join(parts)}; set by {', '.join(asked_variables())})")
    back = stepped_back()
    if back:
        return "turbo: " + "; ".join(
            f"{part} takes its earlier path: {why}" for part, why in back.items())
    return None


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
    generated derivatives are of the earlier step, so a gradient (and a
    gradient check) under a part asked for would be of a step that does not
    run.  The default parts nobody asked for are not refused: the door takes
    their earlier path (:func:`select_earlier_path`)."""
    if not requested_parts():
        return None
    return (
        f"{', '.join(asked_variables())} set: the fast parts "
        "change the forward step, and the derivatives are of the earlier "
        f"step, so {door} under them would not be the derivative of the run; "
        "unset them for the adjoint doors"
    )


__all__ = [
    "CARD_MEMORY_PARTS",
    "DEFAULT_PARTS",
    "PARTS",
    "UMBRELLA",
    "TurboRefused",
    "asked_variables",
    "by_default",
    "checkpoint_record",
    "console_line",
    "default_parts_in_effect",
    "derivative_refusal",
    "earlier_path_parts",
    "enabled",
    "receipt",
    "refuse_under_strict",
    "requested",
    "requested_parts",
    "select_earlier_path",
    "step_back",
    "stepped_back",
    "switch_off",
    "switch_on",
    "umbrella_on",
]
