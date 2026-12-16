# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""The clean forward process of the adjoint checks.

Run as ``python -I -m arwen_global.ad._fd_worker SPEC.json``.  It builds the engine from the same
config, advances the same spin-up, and evaluates the engine's own ``model.step`` (the earlier path of the
default fast parts, as the adjoint door that started it) for:

- the forecast hashes after the window, as a window (history cleared) and as the forecast continued
  from the spin-up with its history (the G1 references),
- J(x) and J(x +/- e dx) for every direction and size (the G3 finite differences; for the white
  response and, when the spec names ``weights_large``, the large-scale response), with the number
  of columns whose physics switched branch between the start and the perturbed start (a physics
  plane that is zero in one and not in the other, or an integer plane that differs, at any level).
  A size whose perturbed start the engine refuses (Noah-MP's budget checks) is recorded as refused,
  with the engine's message, and has no finite difference.

It never imports the derivative code: the process records which ``arwen_global.ad`` modules were
loaded, and the parent refuses the result if any other than this worker and its state helpers is.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _switched_columns(a, b) -> int:
    """Columns where a physics plane changes branch between two states of the same step."""
    import cupy as cp

    mask = None
    for k, va in a.physics_state.arrays.items():
        vb = b.physics_state.arrays.get(k)
        if vb is None or va.shape != vb.shape or va.ndim < 2:
            continue
        if va.dtype.kind in "iub":
            d = va != vb
        else:
            d = (va == 0) != (vb == 0)
        d = d.reshape(-1, *va.shape[-2:]).any(axis=0) if va.ndim > 2 else d
        mask = d if mask is None else (mask | d)
    return 0 if mask is None else int(cp.count_nonzero(mask))


#: the engine's refusals of a state (not failures of the run): Noah-MP's budget checks (WRF's wrf_error_fatal in
#: ERROR), matched by class name so the worker imports no further engine module
REFUSALS = ("NoahmpBalanceError",)


def _refused(exc: BaseException) -> bool:
    return any(c.__name__ in REFUSALS for c in type(exc).__mro__)


def main(spec_path: str) -> int:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    # The adjoint door that started this process took the earlier path of the default fast parts
    # (turbo.select_earlier_path, in its own process; a part asked for by name was refused there), so
    # the reference forward and the finite differences here are of that same earlier step.
    from ..turbo import select_earlier_path
    select_earlier_path()
    from . import _state as S

    cfg, model, st0 = S.build(spec["config"], int(spec["spinup"]), keep_history=True)
    n = int(spec["steps"])
    dt = float(cfg.dt_s)
    out = {"start_hash": S.hash_state(st0)}
    # the forecast continued from the spin-up with the model's own history (the G1 reference for a
    # model the adjoint ran on), before anything clears that history
    out["contiguous_hash"] = S.hash_state(S.run_contiguous(model, st0, dt, n))
    y = S.run_engine(model, st0, dt, n)
    y2 = S.run_engine(model, st0, dt, n)
    out["forecast_hash"] = S.hash_state(y)
    out["engine_repeat_identical"] = out["forecast_hash"] == S.hash_state(y2)
    S.save_arrays(Path(spec["forecast_out"]), S.state_dict(y))
    w = S.load_arrays(Path(spec["weights"]))
    out["J0"] = S.objective(S.state_dict(y), w)
    # a second response on the same runs (large-scale weights), if asked
    wl = S.load_arrays(Path(spec["weights_large"])) if spec.get("weights_large") else None
    if wl is not None:
        out["J0_large"] = S.objective(S.state_dict(y), wl)
    groups = {}
    for name, dpath in spec.get("directions", {}).items():
        dx = S.load_arrays(Path(dpath))
        rows = []
        for e in spec["sizes"]:
            try:
                yp = S.run_engine(model, S.perturb(st0, dx, +e), dt, n)
                ym = S.run_engine(model, S.perturb(st0, dx, -e), dt, n)
            except Exception as exc:  # noqa: BLE001 - only the engine's refusals are kept; anything else re-raises
                if not _refused(exc):
                    raise
                # the engine refuses the perturbed start (Noah-MP's water, energy or shortwave budget check,
                # WRF's wrf_error_fatal): this size has no finite difference, and the judge leaves it out by name
                rows.append({"size": e, "refused": f"{type(exc).__name__}: {str(exc)[:300]}"})
                continue
            dp, dm = S.state_dict(yp), S.state_dict(ym)
            row = {"size": e, "J_plus": S.objective(dp, w), "J_minus": S.objective(dm, w),
                   "switched_columns": max(_switched_columns(y, yp), _switched_columns(y, ym))}
            if wl is not None:
                row["J_plus_large"] = S.objective(dp, wl)
                row["J_minus_large"] = S.objective(dm, wl)
            rows.append(row)
        groups[name] = rows
    out["groups"] = groups
    out["ad_modules_loaded"] = sorted(m for m in sys.modules if m.startswith("arwen_global.ad"))
    S.write_json(Path(spec["out"]), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
