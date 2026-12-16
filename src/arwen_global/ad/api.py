# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""The adjoint's front door: :class:`Adjoint`, :func:`sensitivity` and :func:`adjoint_test`.

``Adjoint(model, cfg).gradient(state, steps, cotangents)`` returns the window's forward output and the
gradient of ``sum_k <cotangent_k, output_k>`` with respect to the start state.

``sensitivity(config, steps, response)`` is the gradient of one scalar response (the mean of a
field over a latitude/longitude box after the window).

``adjoint_test(config, steps)`` runs the four checks of the adjoint on that config and writes a
receipt:

G1  the forecast with this code loaded and the adjoint run equals, byte for byte, the forecast of
    a separate process that never loads it, both continued from the spin-up with the model's own
    history and as a window; the forward the adjoint records equals it too;
G2  tangent-linear against adjoint dot products of each derivative kernel, on the inputs that
    kernel was launched with in this run;
G3  finite differences of the engine's own ``model.step`` (in the clean process) against the
    adjoint's directional derivative, at nine sizes over four decades, classified by
    ``gpuwm.ad.gates.taylor_test`` (Taylor pass, first-order agreement, not judgeable, fail);
G4  two adjoint runs give the same bytes, and a zero cotangent gives exactly zero.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import _state as S
from . import options as _options

SIZES = (1.0, 0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 3e-4, 1e-4)

#: the size of a unit direction in each field (additive) or as a fraction of the field (multiplicative)
_ADD = {"atm_vorticity": 1e-5, "atm_divergence": 1e-6, "atm_theta": 1.0, "atm_log_surface_pressure": 1e-3,
        "sfc_temperature_k": 1.0, "sfc_soil_temperature_k": 1.0, "sfc_albedo": 0.01, "sfc_emissivity": 0.005}
_MUL = {"atm_qv": 0.1, "atm_qc": 0.1, "atm_qr": 0.1, "atm_qi": 0.1, "atm_qs": 0.1, "atm_qg": 0.1,
        "atm_nc": 0.1, "atm_nr": 0.1, "atm_ni": 0.1, "atm_ns": 0.1, "atm_ng": 0.1,
        "sfc_soil_water_fraction": 0.02, "sfc_water_kg_m2": 0.02, "sfc_roughness_m": 0.02}
GROUPS = {
    "whole-state": ["atm_vorticity", "atm_divergence", "atm_theta", "atm_log_surface_pressure",
                    "sfc_temperature_k", "sfc_soil_temperature_k", "atm_qv", "atm_qc", "atm_qr", "atm_qi",
                    "atm_qs", "atm_qg", "sfc_soil_water_fraction", "sfc_water_kg_m2"],
    "dynamics": ["atm_vorticity", "atm_divergence", "atm_theta", "atm_log_surface_pressure"],
    "moisture": ["atm_qv", "atm_qc", "atm_qr", "atm_qi", "atm_qs", "atm_qg"],
    "surface": ["sfc_temperature_k", "sfc_soil_temperature_k", "sfc_soil_water_fraction", "sfc_water_kg_m2"],
}
#: the same groups with large-scale directions: the random field keeps total wavenumbers n <= 10 only
#: (white directions are mostly grid-scale noise, which the step's diffusion and switches answer
#: least smoothly)
LARGE_SCALE_N = 10
LARGE_GROUPS = {f"{k} (n<={LARGE_SCALE_N})": v for k, v in GROUPS.items()}
#: per-field directions, for --per-field
#: (every differentiated input field, so each one is classified on its own)
FIELD_GROUPS = {k: [k] for k in ("sfc_temperature_k", "sfc_soil_temperature_k", "sfc_soil_water_fraction",
                                 "sfc_water_kg_m2", "sfc_roughness_m", "sfc_albedo", "sfc_emissivity",
                                 "atm_theta", "atm_vorticity", "atm_divergence", "atm_log_surface_pressure",
                                 "atm_qv", "atm_qc", "atm_qr", "atm_qi", "atm_qs", "atm_qg",
                                 # Morrison's number moments: differentiated inputs like the masses
                                 "atm_nc", "atm_nr", "atm_ni", "atm_ns", "atm_ng")}
#: the same per-field directions at large scale (n <= LARGE_SCALE_N), for --per-field
LARGE_FIELD_GROUPS = {f"{k} (n<={LARGE_SCALE_N})": [k] for k in FIELD_GROUPS}
OBJ_KEYS = ("atm_vorticity", "atm_divergence", "atm_theta", "atm_log_surface_pressure", "atm_qv", "atm_qc",
            "atm_qr", "atm_qi", "atm_qs", "atm_qg", "sfc_temperature_k", "sfc_soil_temperature_k",
            "sfc_soil_water_fraction", "sfc_water_kg_m2")


#: What of the whole-model gradient is refused in this release, in the words the refusal prints.
WHOLE_MODEL_GRADIENT_REFUSED = (
    "the whole-model gradient is refused in gpuwm-global 0.5.0 and 0.5.1 for windows of more than one step and "
    "for cotangents on cloud water or rain (atm_qc, atm_qr); both are planned for a later release. Longer windows: the "
    "checkpointed reverse runs them in the card memory of one step and bounded host memory (or files, "
    "GPUWM_GLOBAL_AD_SPILL_DIR), but the gradient leaves the engine's as the window grows: on the shipped T42 "
    "case a large-scale surface response agrees to 1 % up to 48 steps and is 28 times too large at 72, the "
    "excess entering through New Tiedtke's derivative with respect to its moisture forcing (the convection "
    "trigger); at T127 L40 over 6 h the float32 gradient is not finite. Cloud water and rain: the New Tiedtke "
    "defect that made their derivative with respect to the wind wrong at every size is fixed, but it is right "
    "only for very small changes (finite differences reach it at sizes of 1e-3 and below on the shipped case; "
    "convection's trigger and YSU's low-shear branch switch above that), and cloud water fails the first-order "
    "rule. One step with any other cotangent is open, experimental; its finite-difference check (adjoint-test "
    "G3) is in docs/adjoint.md")
#: the outputs whose derivative is right only for very small changes of the wind
REFUSED_COTANGENTS = ("atm_qc", "atm_qr")

#: The tempo_edmf suite's gradient door, refused until its one-step theta and moisture rows hold at an
#: operational shape.
TEMPO_EDMF_GRADIENT_REFUSED = (
    "the whole-model gradient on suite = 'tempo_edmf' is refused in this build: on a real T127 start (one latitude "
    "band) the physics half's derivative agrees with the engine's finite differences in every column whose forward "
    "is smooth (theta and moisture 0.997 to 1.007 by latitude band), but those columns carry about 15 % of the "
    "theta gradient. The rest is in columns where SAS's trigger or the boundary layer's top switches at every "
    "perturbation size (27,000 to 56,000 of 73,728), where no finite difference can judge it, so the one-step theta "
    "and moisture rows cannot meet the first-order rule. adjoint-test still runs its derivatives (at T127 the "
    "one-step gradient fits a 16 GB card); docs/adjoint.md")


def _is_tempo_edmf_model(model) -> bool:
    opts = getattr(getattr(getattr(model, "physics", None), "adapter", None), "options", None)
    if opts is None:
        return False
    return (getattr(opts, "land_surface", None) == "noahmp" or getattr(opts, "pbl", None) == "satmedmf_fp64"
            or getattr(opts, "microphysics", None) == "tempo")


class WholeModelGradientRefused(S.Unsupported):
    """The whole-model gradient door, refused by name (:data:`WHOLE_MODEL_GRADIENT_REFUSED`)."""


class TurboRefusedForDerivatives(S.Unsupported):
    """An adjoint door asked for under an experimental fast part (arwen_global.turbo), refused by name."""


def _refuse_turbo(door: str) -> None:
    """Refuse ``door`` when a fast part is asked for: the parts change the forward step and the derivatives are
    of the earlier one, so the gradient (and a gradient check of it) would not be the run's.  With none asked
    for, the default parts take their earlier path in this process from here on (turbo.select_earlier_path)."""
    from ..turbo import derivative_refusal, select_earlier_path

    reason = derivative_refusal(door)
    if reason is not None:
        raise TurboRefusedForDerivatives(reason)
    select_earlier_path()


def _needs_core():
    _refuse_turbo("the adjoint")
    try:
        from gpuwm.ad import gates  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the installed engine
        raise RuntimeError("the adjoint needs gpuwm 3.0.8 or later (the gpuwm.ad module); "
                           "`pip install -U 'gpuwm[gpu-cu13]'`") from exc


def _check_transcriptions() -> None:
    from .transcribed import check
    check()


class Adjoint:
    """The adjoint of the engine's full-physics step for one model.

    ``model`` is a built engine model (``arwen_global.runner.build_model_and_cold_state``) whose
    config is in the supported suite.  ``cfg`` is that model's config: the window steps at its
    ``dt_s``.  Without ``cfg``, every :meth:`gradient` call must say ``dt_s``.
    """

    def __init__(self, model, cfg=None, *, allow_frozen: bool = False, regularisation=None):
        _refuse_turbo("the adjoint")
        if cfg is not None:
            S.check_supported(cfg)
        _check_transcriptions()
        if regularisation is not None and not isinstance(regularisation, _options.Regularisation):
            raise TypeError("regularisation must be an arwen_global.ad.Regularisation or None")
        #: experimental derivative-only options (arwen_global.ad.options); the defaults change nothing
        self.regularisation = regularisation or _options.Regularisation()
        self.model = model
        #: the time step of the window: the config's (the engine model does not carry it)
        self.dt_s = float(cfg.dt_s) if cfg is not None else None
        #: a diagnostic only: run on a start with frozen columns, where the recorded step is not
        #: the engine's (the frozen-surface path has no adjoint), to measure how far it is
        self.allow_frozen = bool(allow_frozen)

    def gradient(self, state, steps: int, cotangents: dict, *, dt_s: float | None = None,
                 precision: str = "float64", checkpoint: str | None = "segments",
                 use_history: bool = False):
        """``(outputs, gradients, stats)`` of ``J = sum_k <cotangents[k], output[k]>`` over one step.

        Experimental.  Refused (:data:`WHOLE_MODEL_GRADIENT_REFUSED`) for ``steps`` other than 1 and
        for a cotangent on :data:`REFUSED_COTANGENTS`.  The derivative kernels run in float64 about the
        float32 trajectory by default: on the T127 real start 51 of their 52 dot tests hold in float64
        (KIM drag 1.22e-12 against 1e-12) against 48 in float32, and the one-step finite-difference
        ratios are the same in both to four digits.  ``precision="float32"`` is the faster option
        (26 s against 68 s for one T127 step on an RTX PRO 6000).

        ``checkpoint="segments"`` (default) recomputes the window from states kept between segments, so
        card memory does not grow with the window; ``checkpoint=None`` keeps the whole tape (the same
        gradient, byte for byte).  ``use_history=True`` starts the window from the model's own
        semi-Lagrangian second time level, as a forecast continued on ``model`` does.
        """
        _check_gradient_request(steps, cotangents, precision)
        if _is_tempo_edmf_model(self.model):
            raise WholeModelGradientRefused(TEMPO_EDMF_GRADIENT_REFUSED)
        return self._window_gradient(state, steps, cotangents, dt_s=dt_s, precision=precision,
                                     checkpoint=checkpoint, use_history=use_history)

    def _window_gradient(self, state, steps: int, cotangents: dict, *, dt_s: float | None = None,
                         precision: str = "float32", checkpoint: str | None = "segments",
                         stride: int | None = None, use_history: bool = False):
        """The window the checks of :func:`adjoint_test` run (G1, G3, G4); not a public door.

        ``(outputs, gradients, stats)`` of ``J = sum_k <cotangents[k], output[k]>`` over ``steps`` steps.

        Keys are ``atm_<field>`` (spectral coefficients) and ``sfc_<field>`` (grid fields).
        ``precision="float64"`` runs the derivative kernels in float64 about the same float32
        trajectory (a diagnostic of rounding in the adjoint; the forward stays float32).

        ``checkpoint="segments"`` (the default) keeps the state between the step's three segments in
        host memory and records one segment at a time in the reverse sweep, so card memory does not
        grow with the window; ``checkpoint=None`` keeps the whole window's tape (the reference the
        checkpointed gradient is checked against, byte for byte).

        The window starts as the engine starts a run: the semi-Lagrangian core carries no second
        time level into its first step.  The model's own second time level is put back when the
        call returns, so a forecast continued on ``model`` afterwards is the one it would have made.

        ``use_history=True`` starts the window from ``model.trajectory_held()`` (the second time level a
        continued forecast on ``model`` steps from) instead of none.
        """
        from .ops.full_step_ad import full_physics_window_ad

        model = self.model
        if not self.allow_frozen:
            S.check_state_supported(model, state)
        dt = window_dt(dt_s, self.dt_s)
        with S.trajectory_put_back(model) as held:
            initial = held if use_history else None
            model.set_trajectory_state(initial)
            with _options.use(self.regularisation):
                out, grads, stats = full_physics_window_ad(model, S.clone_state(state), dt, int(steps),
                                                           cotangents, ad_precision=precision,
                                                           checkpoint=checkpoint, stride=stride,
                                                           initial_trajectory=initial)
        return out, grads, stats


def _check_gradient_request(steps: int, cotangents, precision: str = "float64") -> None:
    if precision not in ("float32", "float64"):
        raise ValueError(f"precision = {precision!r}: float32 or float64")
    if int(steps) != 1:
        raise WholeModelGradientRefused(f"steps = {int(steps)}: " + WHOLE_MODEL_GRADIENT_REFUSED)
    bad = sorted(k for k in cotangents if k in REFUSED_COTANGENTS)
    if bad:
        raise WholeModelGradientRefused(f"cotangent on {', '.join(bad)}: " + WHOLE_MODEL_GRADIENT_REFUSED)


def window_dt(dt_s: float | None, cfg_dt_s: float | None) -> float:
    """The window's time step: ``dt_s`` if given, else the config's; refused if neither is known."""
    if dt_s is not None:
        return float(dt_s)
    if cfg_dt_s is not None:
        return float(cfg_dt_s)
    raise ValueError("the window's time step is not known: build the adjoint with the model's config "
                     "(Adjoint(model, cfg)) or pass dt_s=")


def _response_weights(model, state_like: dict, response: str):
    """Cotangent of the mean of FIELD over a box: 'sfc_temperature_k' or 'sfc_temperature_k:lat0,lat1,lon0,lon1'."""
    import cupy as cp

    field, _, box = response.partition(":")
    if not field.startswith("sfc_"):
        raise S.Unsupported(f"response {field!r}: responses are surface fields "
                            f"({', '.join('sfc_' + k for k in S.DIFF_SURFACE_FIELDS)})")
    if field not in state_like:
        raise S.Unsupported(f"response {field!r} is not a differentiated field")
    grid = model.transform.grid
    lat = cp.asarray(np.degrees(np.asarray(grid.lat_rad, dtype=np.float64)))[:, None]
    lon = cp.asarray(np.degrees(np.asarray(grid.lon_rad, dtype=np.float64)) % 360.0)[None, :]
    ref = state_like[field]
    shape2 = ref.shape[-2:]
    mask = cp.ones(shape2, dtype=cp.float64)
    if box:
        lat0, lat1, lon0, lon1 = (float(v) for v in box.split(","))
        lon0, lon1 = lon0 % 360.0, lon1 % 360.0
        inlon = (lon >= lon0) & (lon <= lon1) if lon0 <= lon1 else (lon >= lon0) | (lon <= lon1)
        mask = ((lat >= lat0) & (lat <= lat1) & inlon).astype(cp.float64)
    area = cp.cos(cp.radians(lat)) * cp.ones(shape2)
    wts = mask * area
    total = float(wts.sum())
    if total <= 0:
        raise S.Unsupported(f"response box {box!r} holds no grid column")
    w2 = (wts / total).astype(ref.dtype)
    if ref.ndim == 3:  # a layered field: the top layer
        w = cp.zeros_like(ref)
        w[0] = w2
    else:
        w = w2
    return {field: w}


def sensitivity(config, steps: int, response: str, *, spinup: int = 1, out: str | Path | None = None,
                precision: str = "float64", regularisation=None) -> dict:
    """The gradient of one response with respect to the start state; written to ``out`` (.npz) if given.

    ``regularisation``: an :class:`arwen_global.ad.Regularisation` (experimental derivative-only
    options; None is the derivative of the engine's step).

    Experimental; one step only (:data:`WHOLE_MODEL_GRADIENT_REFUSED`, checked before anything is built).
    """
    _check_gradient_request(steps, {}, precision)
    return _sensitivity_window(config, steps, response, spinup=spinup, out=out, precision=precision,
                               regularisation=regularisation)


def _sensitivity_window(config, steps: int, response: str, *, spinup: int = 1, out: str | Path | None = None,
                        precision: str = "float32", regularisation=None) -> dict:
    """The body of :func:`sensitivity`."""
    _needs_core()
    cfg, model, st0 = S.build(config, spinup)
    S.check_supported(cfg)
    if _is_tempo_edmf_model(model):
        raise WholeModelGradientRefused(TEMPO_EDMF_GRADIENT_REFUSED)
    adj = Adjoint(model, cfg, regularisation=regularisation)
    w = _response_weights(model, S.state_dict(st0), response)
    t0 = time.perf_counter()
    outv, grads, stats = adj._window_gradient(st0, steps, w, dt_s=cfg.dt_s, precision=precision)
    seconds = time.perf_counter() - t0
    import cupy as cp
    value = S.objective(outv, w)
    result = {"config": str(config), "steps": int(steps), "spinup": int(spinup), "response": response,
              "response_value": value, "seconds": seconds, "regularisation": adj.regularisation.as_dict(),
              "gradient_norms": {k: float(cp.sqrt(cp.sum(cp.abs(v).astype(cp.float64) ** 2))) for k, v in grads.items()},
              "versions": versions()}
    if out is not None:
        S.save_arrays(Path(out), grads)
        Path(str(out) + ".json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    result["gradients"] = grads
    return result


def versions() -> dict:
    from importlib.metadata import version
    out = {"python": sys.version.split()[0]}
    for d in ("gpuwm-global", "gpuwm", "cupy-cuda13x", "cupy-cuda12x", "numpy"):
        try:
            out[d] = version(d)
        except Exception:
            out[d] = None
    try:
        import cupy as cp
        p = cp.cuda.runtime.getDeviceProperties(0)
        n = p["name"]
        out["gpu"] = n.decode() if isinstance(n, bytes) else str(n)
        out["cuda_runtime"] = cp.cuda.runtime.runtimeGetVersion()
        out["cuda_driver"] = cp.cuda.runtime.driverGetVersion()
    except Exception:  # pragma: no cover
        pass
    return out


def _weights(model, st, seed: int, *, large_scale: bool = False) -> dict:
    """Random weights on every output field, scaled by the field's spread.

    White by default.  ``large_scale``: each field's weights are a random grid field with total
    wavenumbers n <= LARGE_SCALE_N only (a smooth response, like the mean of a field over a region,
    which is what ``sensitivity`` asks); a spectral output's weights are that field's coefficients.
    """
    import cupy as cp
    t = model.transform
    rng = cp.random.default_rng(seed)
    d = S.state_dict(st)
    w = {}
    for k in OBJ_KEYS:
        v = d[k]
        if cp.iscomplexobj(v):
            g = t.inverse(v)
            sc = float(cp.std(g))
            if large_scale:
                smooth = _large_scale(model, rng.standard_normal(g.shape).astype(g.real.dtype))
                c = t.forward(smooth)
            else:
                c = (rng.standard_normal(v.shape) + 1j * rng.standard_normal(v.shape)).astype(v.dtype)
            w[k] = (t.project(c) / max(sc, 1e-12)).astype(v.dtype)
        else:
            sc = float(cp.std(v))
            noise = rng.standard_normal(v.shape).astype(v.dtype)
            if large_scale:
                noise = _large_scale(model, noise)
            w[k] = (noise / max(sc, 1e-6)).astype(v.dtype)
    return w


def _large_scale(model, noise):
    """``noise`` with every total wavenumber above LARGE_SCALE_N removed, rescaled to unit spread."""
    import cupy as cp
    t = model.transform
    c = t.forward(noise)
    c[..., LARGE_SCALE_N + 1:, :] = 0
    smooth = t.inverse(t.project(c)).astype(noise.dtype)
    return smooth / smooth.dtype.type(max(float(cp.std(smooth)), 1e-30))


def _direction(model, st, keys, seed: int, *, large_scale: bool = False) -> dict:
    """A random direction over ``keys`` (not chosen by its angle with the gradient).

    White (grid-scale) by default; ``large_scale`` keeps total wavenumbers n <= LARGE_SCALE_N only.
    Moisture, soil water, surface water and roughness are perturbed in proportion to their own
    value, so a field that is zero everywhere gives an empty direction.
    """
    import cupy as cp
    t = model.transform
    rng = cp.random.default_rng(seed)
    d0 = S.state_dict(st)
    dx = {}
    for k in keys:
        v = d0[k]
        grid = t.inverse(v) if cp.iscomplexobj(v) else v
        noise = rng.standard_normal(grid.shape).astype(grid.real.dtype)
        if large_scale:
            noise = _large_scale(model, noise)
        noise = noise * grid * grid.dtype.type(_MUL[k]) if k in _MUL else noise * grid.dtype.type(_ADD[k])
        dx[k] = t.project(t.forward(noise)).astype(v.dtype) if cp.iscomplexobj(v) else noise.astype(v.dtype)
    return dx


def _empty(dx: dict) -> bool:
    import cupy as cp
    return all(not bool(cp.any(v != 0)) for v in dx.values())


def _run_clean(spec: dict, workdir: Path) -> dict:
    spec_path = workdir / "fd_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    env = dict(os.environ)
    proc = subprocess.run([sys.executable, "-I", "-m", "arwen_global.ad._fd_worker", str(spec_path)],
                          cwd=os.getcwd(), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"the clean forward process failed (exit {proc.returncode}):\n{proc.stderr[-4000:]}")
    res = json.loads(Path(spec["out"]).read_text(encoding="utf-8"))
    extra = [m for m in res["ad_modules_loaded"]
             if m not in ("arwen_global.ad", "arwen_global.ad._fd_worker", "arwen_global.ad._state")]
    if extra:
        raise RuntimeError(f"the clean forward process loaded derivative code: {extra}")
    return res


def _bytes_differing(a, b) -> int:
    import cupy as cp
    return int(cp.count_nonzero(a.view(cp.uint8) != b.view(cp.uint8)))


def _judge_g3(groups: dict, empty: list, dirs: dict, g: dict, st0, clean: dict, floor, suffix: str = "") -> dict:
    """G3 for one response: each direction's finite differences of the engine (the clean process's
    ``J_plus``/``J_minus`` rows, or ``J_plus_large``/``J_minus_large``) against the adjoint's
    directional derivative, classified by ``gpuwm.ad.gates.taylor_test``."""
    from gpuwm.ad import gates
    j0 = clean["J0" + suffix]
    g3 = {}
    base = S.state_dict(st0)
    for gname, keys in groups.items():
        if gname in empty:
            g3[gname] = {"keys": keys, "outcome": "empty", "passed": False,
                         "reason": "every field in this direction is zero in the start state, so a direction "
                                   "proportional to it is zero: nothing was tested"}
            continue
        dx = S.load_arrays(Path(dirs[gname]))
        d = sum(S.rdot(g[k], dx[k]) for k in keys)
        rows_all = clean["groups"][gname]
        # a size whose perturbed start the engine refused has no finite difference: it is left out by name
        refused = [{"size": r["size"], "reason": r["refused"]} for r in rows_all if "refused" in r]
        rows = [r for r in rows_all if "refused" not in r]
        sizes = [r["size"] for r in rows]
        dp, dc = [], []
        for e in sizes:   # the derivative along the steps the float32 inputs really took
            xp = S.state_dict(S.perturb(st0, dx, +e))
            xm = S.state_dict(S.perturb(st0, dx, -e))
            dp.append(sum(S.rdot(g[k], xp[k] - base[k]) for k in keys) / e)
            dc.append(sum(S.rdot(g[k], xp[k] - xm[k]) for k in keys) / (2 * e))
        jp = [r["J_plus" + suffix] for r in rows]
        jm = [r["J_minus" + suffix] for r in rows]
        if d == 0.0 and all(a == j0 and b == j0 for a, b in zip(jp, jm)):
            # the output does not depend on this input (Morrison resets droplet number to a
            # prescribed plane): the adjoint's zero and the engine's unchanged J agree exactly
            g3[gname] = {"keys": keys, "outcome": "zero-both-sides", "passed": True, "directional_derivative": 0.0,
                         "reason": "the adjoint gives exactly zero and J is unchanged at every size",
                         "switched_columns": [r.get("switched_columns") for r in rows]}
            continue
        if refused and (len(sizes) < 8 or not sizes or max(sizes) / min(sizes) < 1e4 * (1 - 1e-9)):
            # the first-order rule needs 8 sizes over 4 decades; the engine's refusals left too few
            g3[gname] = {"keys": keys, "outcome": "not-judgeable", "passed": False, "refused_sizes": refused,
                         "directional_derivative": d, "sizes_run": sizes,
                         "reason": "the engine refused the perturbed start at "
                                   + ", ".join(f"{r['size']:g}" for r in refused)
                                   + "; the sizes left do not make the 8 sizes over 4 decades G3 reads"}
            continue
        res = gates.taylor_test(j0, jp, jm, sizes, d, floor=floor, plus_derivatives=dp, central_derivatives=dc)
        g3[gname] = {"keys": keys, **res.as_dict(), "switched_columns": [r.get("switched_columns") for r in rows]}
        if refused:
            g3[gname]["refused_sizes"] = refused
    return g3


def adjoint_test(config, steps: int = 1, *, spinup: int = 1, per_field: bool = False, kernels: bool = True,
                 workdir: str | Path | None = None, receipt: str | Path | None = None, seed: int = 0,
                 regularisation=None, compare_stored: bool = False, stride: int | None = None) -> dict:
    """Run G1 to G4 on ``config`` over a window of ``steps`` steps; return (and write) the receipt.

    The window's gradient is the checkpointed one (``checkpoint="segments"``).  G3 is run for two
    responses on the same engine runs: random white weights on every output (``G3``) and random
    large-scale weights, total wavenumbers n <= 10 (``G3_large_response``, a smooth response like the
    regional means ``sensitivity`` takes).  ``compare_stored`` also runs the window with its whole
    tape kept and compares the two gradients and outputs byte for byte (``checkpoint``).

    With ``regularisation`` (experimental derivative-only options) every adjoint here runs with them;
    G1, G2 and G4 are judged as without them, the options' own tape operations get a dot test
    (``G2_options``), and G3 is reported but not judged: the derivative of a smoothed step is not the
    engine's.
    """
    _needs_core()
    import cupy as cp
    from gpuwm.ad import gates

    tmp = tempfile.TemporaryDirectory(prefix="gpuwm-global-adjoint-") if workdir is None else None
    wd = Path(tmp.name if tmp is not None else workdir)
    wd.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    cfg, model, st0 = S.build(config, spinup, keep_history=True)
    S.check_supported(cfg)
    adj = Adjoint(model, cfg, regularisation=regularisation)
    reg = adj.regularisation
    n = int(steps)
    dt = float(cfg.dt_s)
    rec = {"config": str(config), "steps": n, "spinup": int(spinup), "dt_s": dt,
           "grid": f"T{cfg.truncation} L{len(cfg.a_half_pa) - 1}", "precision": cfg.precision,
           "sizes": list(SIZES), "versions": versions(), "start_hash": S.hash_state(st0),
           "regularisation": reg.as_dict(), "regularisation_active": reg.active}

    # ---- the adjoint, twice, and with a zero cotangent (G4) ----
    w = _weights(model, st0, 1000 + n + seed)
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    t0 = time.perf_counter()
    outv, g, stats = adj._window_gradient(st0, n, w, dt_s=dt, stride=stride)
    rec["tape"] = stats.as_dict()
    rec["tape"]["seconds"] = time.perf_counter() - t0
    _, g2, _ = adj._window_gradient(st0, n, w, dt_s=dt, stride=stride)
    zero = {k: cp.zeros_like(v) for k, v in w.items()}
    _, gz, _ = adj._window_gradient(st0, n, zero, dt_s=dt, stride=stride)
    rep = {k: gates.repeatable(g[k], g2[k]) for k in g}
    zz = gates.zero_in_zero_out(*gz.values())
    rec["G4"] = {"bytes_differing": sum(r["bytes_differing"] or 0 for r in rep.values()),
                 "zero_in_nonzero_words": zz["nonzero_words"],
                 "holds": all(r["holds"] for r in rep.values()) and zz["holds"]}
    del g2, gz
    rec["nonfinite_gradient_words"] = {k: int(cp.count_nonzero(~cp.isfinite(v))) for k, v in g.items()
                                       if int(cp.count_nonzero(~cp.isfinite(v)))}

    # ---- checkpointed against the stored tape, byte for byte (where the stored tape fits) ----
    if compare_stored:
        pool.free_all_blocks()
        t0 = time.perf_counter()
        out_s, g_s, st_s = adj._window_gradient(st0, n, w, dt_s=dt, checkpoint=None)
        rec["checkpoint"] = {
            "stored_seconds": time.perf_counter() - t0, "stored_tape": st_s.as_dict(),
            "output_bytes_differing": {k: _bytes_differing(outv[k], out_s[k]) for k in out_s},
            "gradient_bytes_differing": {k: _bytes_differing(g[k], g_s[k]) for k in g_s}}
        rec["checkpoint"]["identical"] = (not any(rec["checkpoint"]["output_bytes_differing"].values())
                                          and not any(rec["checkpoint"]["gradient_bytes_differing"].values()))
        del out_s, g_s
        pool.free_all_blocks()

    # ---- the large-scale response's gradient (G3_large_response) ----
    wl = _weights(model, st0, 2000 + n + seed, large_scale=True)
    _, gl, _ = adj._window_gradient(st0, n, wl, dt_s=dt, stride=stride)
    rec["nonfinite_gradient_words_large_response"] = {k: int(cp.count_nonzero(~cp.isfinite(v)))
                                                       for k, v in gl.items()
                                                       if int(cp.count_nonzero(~cp.isfinite(v)))}

    # ---- the forecast after the adjoint ran, in this process: continued with the model's own
    # history (which the adjoint must have put back), then as a window ----
    contiguous_here = S.hash_state(S.run_contiguous(model, st0, dt, n))
    y_here = S.run_engine(model, st0, dt, n)
    here_hash = S.hash_state(y_here)

    # ---- directions and the clean process (G1 reference, G3 finite differences) ----
    groups = dict(GROUPS)
    groups.update(LARGE_GROUPS)
    if per_field:
        groups.update(FIELD_GROUPS)
        groups.update(LARGE_FIELD_GROUPS)
    large = set(LARGE_GROUPS) | set(LARGE_FIELD_GROUPS)
    dirs, empty = {}, []
    for gi, (gname, keys) in enumerate(groups.items()):
        dx = _direction(model, st0, keys, 77 + 10 * n + gi + seed, large_scale=gname in large)
        if _empty(dx):   # every field in it is zero in the start state: nothing to test
            empty.append(gname)
            continue
        p = wd / f"dir_{gi}.npz"
        S.save_arrays(p, dx)
        dirs[gname] = str(p)
    S.save_arrays(wd / "weights.npz", w)
    S.save_arrays(wd / "weights_large.npz", wl)
    cp.get_default_memory_pool().free_all_blocks()
    clean = _run_clean({"config": str(Path(config).resolve()) if Path(str(config)).exists() else str(config),
                        "spinup": int(spinup), "steps": n, "weights": str(wd / "weights.npz"),
                        "weights_large": str(wd / "weights_large.npz"),
                        "directions": dirs, "sizes": list(SIZES), "out": str(wd / "fd_out.json"),
                        "forecast_out": str(wd / "fd_forecast.npz")}, wd)
    start_same = clean["start_hash"] == rec["start_hash"]
    differing_here = sorted(k for k in clean["forecast_hash"] if clean["forecast_hash"][k] != here_hash.get(k))
    differing_contiguous = sorted(k for k in clean["contiguous_hash"]
                                  if clean["contiguous_hash"][k] != contiguous_here.get(k))
    ref = S.load_arrays(wd / "fd_forecast.npz")
    rec_fwd = {}
    for k, a in ref.items():
        if k in outv:
            b = outv[k]
            rec_fwd[k] = int(cp.count_nonzero(a.view(cp.uint8) != b.view(cp.uint8)))
    rec["G1"] = {"start_state_identical": start_same,
                 "engine_repeat_identical": clean["engine_repeat_identical"],
                 "arrays_compared": len(clean["forecast_hash"]),
                 "arrays_differing_after_adjoint_ran": differing_here,
                 "arrays_differing_in_the_continued_forecast": differing_contiguous,
                 "recorded_forward_bytes_differing": rec_fwd,
                 "holds": (start_same and not differing_here and not differing_contiguous
                           and not any(rec_fwd.values()))}

    # ---- G3, for the white response and the large-scale response ----
    floor = gates.noise_floor(cp.concatenate([cp.ravel(cp.abs(w[k] * ref[k])).astype(cp.float64)
                                              for k in w]), np.float32)
    g3 = _judge_g3(groups, empty, dirs, g, st0, clean, floor)
    floor_l = gates.noise_floor(cp.concatenate([cp.ravel(cp.abs(wl[k] * ref[k])).astype(cp.float64)
                                                for k in wl]), np.float32)
    rec["G3_large_response"] = _judge_g3(groups, empty, dirs, gl, st0, clean, floor_l, suffix="_large")
    rec["G3"] = g3
    rec["surface_columns"] = S.surface_columns(model, st0)

    if receipt is not None:   # G1, G3 and G4 are kept if G2 cannot finish (it needs the most card memory)
        S.write_json(Path(receipt), {**rec, "G2": "not finished"})

    # ---- G2 ----
    if kernels:
        from .kernel_dot import run_kernel_dot_tests
        capture: dict = {}
        rec["G2"] = run_kernel_dot_tests(model, st0, dt, capture=capture)
        rec["G2_capture"] = capture
    if reg.active:
        rec["G2_options"] = options_dot_tests(model)
    rec["seconds"] = time.perf_counter() - t_start
    rec["verdict"] = {
        "G1": rec["G1"]["holds"], "G4": rec["G4"]["holds"],
        "G2": None if not kernels else all(r.get("pass") for fam in rec["G2"].values() for r in fam),
        "G3": {k: v["outcome"] for k, v in g3.items()},
        "G3_large_response": {k: v["outcome"] for k, v in rec["G3_large_response"].items()},
        "G3_judged": not reg.active,
        "finite": not rec["nonfinite_gradient_words"] and not rec["nonfinite_gradient_words_large_response"],
    }
    if compare_stored:
        rec["verdict"]["checkpoint_equals_stored"] = rec["checkpoint"]["identical"]
    if reg.active:
        rec["verdict"]["G2_options"] = all(r["holds"] for r in rec["G2_options"].values())
    if receipt is not None:
        S.write_json(Path(receipt), rec)
    if tmp is not None:
        tmp.cleanup()
    return rec


def options_dot_tests(model, seed: int = 5) -> dict:
    """The dot test of each derivative-only option's tape operation, on the window's grid shapes.

    Each option is a weight W fixed by the forward, applied in the reverse sweep through one of two
    tape operations (``options.scale_derivative``: dy = W dx; ``options.scale_tendency_derivative``:
    dr = dx + W (dy - dx)). Here each operation is recorded on a tape of its own with weights of the
    shapes the step uses, and <TL t, w> is compared with <t, AD w> (float64, 1e-12 relative), so a
    wrong broadcast, axis or transpose of an option fails here by name.
    """
    import cupy as cp
    from gpuwm.ad import gates
    from .autograd import RecordingTape
    rng = cp.random.default_rng(seed)
    nz = int(model.vertical.nlev)
    ny, nx = (int(v) for v in model.transform.grid.shape[-2:])
    three, col = (nz, ny, nx), (1, ny, nx)
    out = {}

    def run(name, weight, shape, tendency):
        tape = RecordingTape(grad_fp64=True)
        x = tape.var(rng.standard_normal(shape), name="x")
        y = tape.var(rng.standard_normal(shape), name="y") if tendency else None
        if tendency:
            r = _options.scale_tendency_derivative(tape, x, y, weight)
        else:
            r = _options.scale_derivative(tape, x, weight)
        tx = rng.standard_normal(shape)
        ty = rng.standard_normal(shape) if tendency else None
        wr = rng.standard_normal(shape)
        tl = (tx + weight * (ty - tx)) if tendency else weight * tx       # the weighted tangent-linear
        lhs = float(cp.sum(tl * wr))
        tape.backward([r], [wr])
        rhs = float(cp.sum(tx * x.zero_grad())) + (float(cp.sum(ty * y.zero_grad())) if tendency else 0.0)
        res = dict(gates.dot_test(lhs, rhs, "float64"))
        out[name] = {**{k: (v if isinstance(v, (bool, int, float, str, type(None))) else str(v))
                        for k, v in res.items()}, "shape": list(shape)}

    kpbl = rng.integers(1, max(2, nz // 2), size=(ny, nx))
    run("pbl_top_width", _options.ysu_pbl_top_weight(kpbl, nz, 1.0), three, False)
    run("convection_trigger_width",
        _options.ntiedtke_trigger_weight(rng.standard_normal(three) * 1e-3, rng.standard_normal(three) * 1e-7,
                                         600.0, 1.0), three, False)
    q = [cp.abs(rng.standard_normal(three)) * 1e-5 for _ in range(5)]
    wm = _options.morrison_tendency_weight(260.0 + 20.0 * rng.standard_normal(three), *q, 1.0, 1e-5)
    run("freeze_width_k/microphysics_threshold (state)", wm, three, True)
    run("freeze_width_k/microphysics_threshold (rates)", cp.max(wm, axis=0)[None], col, False)
    run("cloud_fraction=held", _options.cloud_edge_weight(rng.random(three)), three, False)
    return out
