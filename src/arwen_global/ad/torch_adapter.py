# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""ArWen Global for gpuwm's PyTorch front (``gpuwm.ad.torch``): experimental, opt-in.

Registered by an entry point (group ``gpuwm.ad.torch_engines``, name ``arwen-global``), so

    from gpuwm.ad.torch import EngineModel
    model = EngineModel.from_case("arwen-global", "t127", inputs=("sfc_soil_temperature_k",),
                                  outputs=("sfc_temperature_k",), steps=1)

drives a window of ArWen Global steps with ``torch.autograd``: the forward is the engine's own
``model.step``, the backward is this package's adjoint, :class:`arwen_global.ad.Adjoint`, unchanged.
Nothing here is imported unless the front asks for the ``arwen-global`` engine, and nothing here
imports PyTorch (the front does).

Fields.  The atmosphere's spectral fields (vorticity, divergence, theta, log surface pressure, water
vapour) are complex coefficients; the front takes real tensors, so each is given as a real view of
shape ``(..., 2)`` (real part, imaginary part) over the engine's own array.  The adjoint's inner
product on them is the real one, ``sum(re*re' + im*im')``, so the gradient of such a view is the
adjoint's complex gradient seen the same way: the bytes are the adjoint's, widened to float64.  The
grid tracers and the surface fields are real already.

What is refused, by name:

- everything :class:`arwen_global.ad.Adjoint` refuses (docs/adjoint.md): a physics option outside the
  differentiated suites, the float64 engine mode, an integrator other than ``sl_si``, a start that has
  not been through an engine step, and the ``tempo_edmf`` suite's gradient door.  Starts with sea
  ice, land ice and lakes are taken (since 0.5.0), with ice cover, thickness and snow depth held;
- what the package's own gradient door refuses, with its own words
  (:data:`arwen_global.ad.api.WHOLE_MODEL_GRADIENT_REFUSED`): a window of more than one step, and a
  loss on cloud water or rain (``atm_qc``, ``atm_qr``).  The front refuses them before the adjoint
  records anything; every other output and every differentiated input is taken, as by the package's door;
- ``slots``: the adjoint checkpoints its one-step window by segment itself; the front's schedule
  does not apply.

The seeds enter the adjoint in the engine's own types (float32, complex64), so the front's
linearity check uses the float32 tolerance (``adjoint_precision="float32"``); the derivative kernels
themselves run in float64 about the float32 trajectory (the package's default).
"""
from __future__ import annotations

import os
from pathlib import Path

__all__ = ["adapter", "Window", "window", "CASES", "OUTPUTS_TAKEN", "OUTPUTS_REFUSED_WHY"]

#: built-in cases: name -> (config, engine steps from the cold start to the window start).  ``t127`` is the
#: shipped T42 L40 adjoint case at T127 (the same analytic planet, no frozen columns), made by
#: :func:`t127_config_text`; it is not a shipped experiment of its own.
CASES = {
    "t42": ("arwen_global_adjoint_t42_l40", 1),
    "t127": ("arwen_global_adjoint_t127_l40", 1),
}
#: T127 at dealias 1.5 quadrature is 384 x 192: 2*pi*6371.22 km / 384 = 104.2 km at the equator
T127_DX_M = 104200.0

#: the outputs a loss may not read: the package's own gradient door refuses them
#: (``arwen_global.ad.api.REFUSED_COTANGENTS``, kept equal by a test; spelled here so that importing this
#: module imports neither CuPy nor the adjoint)
OUTPUTS_REFUSED = ("atm_qc", "atm_qr")
#: the window lengths the package's gradient door takes
STEPS_TAKEN = (1,)
OUTPUTS_REFUSED_WHY = (
    "the package's own gradient door refuses a loss on {field} (arwen_global.ad.api.REFUSED_COTANGENTS): "
    "the derivative of cloud water and rain is right only for very small changes, and cloud water fails "
    "the first-order rule (docs/adjoint.md). Every other output is taken over one step")


class Unsupported(ValueError):
    """A request the ArWen Global adjoint, or the front's use of it, does not cover, named."""


class Window:
    """The built engine model and its config: what the front carries as ``cfg``."""

    def __init__(self, model, cfg):
        self.model, self.cfg = model, cfg
        self.dt_s = float(cfg.dt_s)

    def __repr__(self):
        return f"Window(T{self.cfg.truncation}, dt {self.dt_s:g} s)"


def window(model, cfg) -> Window:
    """Wrap a model built by ``arwen_global.runner.build_model_and_cold_state(cfg)`` for the front:
    ``EngineModel("arwen-global", state, window(model, cfg), ...)``."""
    return Window(model, cfg)


def output_allowed(name: str) -> bool:
    return name not in OUTPUTS_REFUSED


def steps_refused_why(steps: int) -> str:
    from .api import WHOLE_MODEL_GRADIENT_REFUSED
    return f"steps = {int(steps)}: " + WHOLE_MODEL_GRADIENT_REFUSED


def fields() -> tuple[str, ...]:
    from . import _state as S
    return (*(f"atm_{k}" for k in S.atm_fields()), *(f"sfc_{k}" for k in S.DIFF_SURFACE_FIELDS))


def _array(state, name: str):
    if name.startswith("atm_"):
        return getattr(state.atmosphere, name[4:])
    if name.startswith("sfc_"):
        return getattr(state.surface, name[4:])
    raise KeyError(name)


def _real_view(a):
    """``a`` itself if real; a complex array as a float view of shape (..., 2) over its memory."""
    import cupy as cp
    if not cp.iscomplexobj(a):
        return a
    if not a.flags.c_contiguous:
        raise ValueError("a spectral field is not C-contiguous: no real view of it exists")
    return a.view(a.real.dtype).reshape(*a.shape, 2)


def _complex_of(view, like):
    """A real (..., 2) array back as complex of ``like``'s type (a copy)."""
    import cupy as cp
    v = cp.ascontiguousarray(view.astype(like.real.dtype, copy=False))
    return v.view(like.dtype).reshape(like.shape)


def t127_config_text() -> str:
    """The shipped T42 L40 adjoint case with ``truncation = 127`` and ``dx_m`` at the T127 spacing."""
    from arwen_global.configs_dir import resolve_config
    text = Path(resolve_config("arwen_global_adjoint_t42_l40")).read_text(encoding="utf-8")
    edits = (('name = "arwen-global-adjoint-t42-l40"', 'name = "arwen-global-adjoint-t127-l40"'),
             ("truncation = 42\n", "truncation = 127\n"), ("dx_m = 312800.0", f"dx_m = {T127_DX_M}"))
    for old, new in edits:
        if text.count(old) != 1:
            raise RuntimeError(f"the T42 L40 adjoint case changed: {old!r} is not in it once; update t127_config_text")
        text = text.replace(old, new)
    return text


def config_path(name: str, folder: str | os.PathLike | None = None) -> Path:
    """The config file of a case: the shipped file, or the T127 text written to ``folder`` (a temp folder)."""
    from arwen_global.configs_dir import resolve_config
    if name == "arwen_global_adjoint_t127_l40":
        import tempfile
        d = Path(folder) if folder is not None else Path(tempfile.mkdtemp(prefix="arwen-global-t127-"))
        p = d / f"{name}.toml"
        p.write_text(t127_config_text(), encoding="utf-8")
        return p
    return Path(resolve_config(name))


def adapter():
    from gpuwm.ad.torch.registry import EngineAdapter

    from . import _state as S

    def prepare():
        from .api import _needs_core
        _needs_core()

    def check(state, win):
        if not isinstance(win, Window):
            raise Unsupported("the arwen-global engine takes arwen_global.ad.torch_adapter.window(model, cfg) "
                              f"as its configuration, not {type(win).__name__}")
        S.check_supported(win.cfg)
        S.check_state_supported(win.model, state)

    def get_field(state, name):
        return _real_view(_array(state, name))

    def put_field(state, name, values):
        """Write ``values`` into field ``name`` of ``state`` as the adjoint's input treats it.

        The land model's soil state follows the surface soil fields (``noah_tslb``, ``noah_smois``,
        and liquid soil water ``noah_sh2o`` where the soil is unfrozen), exactly as
        :func:`arwen_global.ad._state.perturb` and the adjoint's input do.
        """
        import cupy as cp
        dst = _array(state, name)
        view = _real_view(dst)
        if tuple(values.shape) != tuple(view.shape):
            raise ValueError(f"{name}: shape {tuple(values.shape)} given, the engine holds {tuple(view.shape)}")
        arrays = state.physics_state.arrays
        unfrozen = None
        if name == "sfc_soil_water_fraction" and "noah_sh2o" in arrays:
            unfrozen = arrays["noah_sh2o"] == dst
        # in place: the engine's buffer stays the one the engine made
        view[...] = values.astype(view.dtype, copy=False)
        if name == "sfc_soil_temperature_k" and "noah_tslb" in arrays:
            arrays["noah_tslb"] = dst.copy()
        if name == "sfc_soil_water_fraction":
            if "noah_smois" in arrays:
                arrays["noah_smois"] = dst.copy()
            if unfrozen is not None:
                arrays["noah_sh2o"] = cp.where(unfrozen, dst, arrays["noah_sh2o"])

    def advance(state, win, steps):
        """The engine's own ``model.step``; the window starts as the adjoint's does, with the
        semi-Lagrangian core carrying no second time level into its first step."""
        model = win.model
        model.set_trajectory_state(None)
        cur = state
        for _ in range(int(steps)):
            cur, _meta = model.step(cur, win.dt_s)
        return cur

    def gradient(state, win, steps, seeds, slots=None):
        if slots is not None:
            raise Unsupported(f"slots={slots}: the ArWen Global adjoint checkpoints its one-step window by "
                              "segment itself (docs/adjoint.md); the front's schedule does not apply. Leave "
                              "slots unset")
        if int(steps) not in STEPS_TAKEN:
            raise Unsupported(steps_refused_why(steps))
        import cupy as cp
        from .api import Adjoint

        bad = sorted(k for k, v in seeds.items() if not output_allowed(k) and bool(cp.any(v != 0)))
        if bad:
            raise Unsupported("a loss on " + ", ".join(bad) + ": " + OUTPUTS_REFUSED_WHY.format(field=", ".join(bad)))
        cot = {}
        for k, v in seeds.items():
            if not output_allowed(k):
                continue
            like = _array(state, k)
            cot[k] = _complex_of(v, like) if cp.iscomplexobj(like) else v.astype(like.dtype)
        _out, grads, _stats = Adjoint(win.model, win.cfg).gradient(state, int(steps), cot, dt_s=win.dt_s)
        out = {}
        for k, g in grads.items():
            if cp.iscomplexobj(g):
                out[k] = cp.ascontiguousarray(g.astype(cp.complex128)).view(cp.float64).reshape(*g.shape, 2)
            else:
                out[k] = g.astype(cp.float64)
        return out

    def build_case(name):
        if name not in CASES:
            raise Unsupported(f"no arwen-global case {name!r} (cases: {', '.join(CASES)})")
        prepare()
        conf, spinup = CASES[name]
        cfg, model, state = S.build(str(config_path(conf)), spinup)
        return state, Window(model, cfg)

    import dataclasses
    # the front's check: this adjoint's derivative kernels run in float32 (its linearity tolerance follows), and
    # a tenth of a field's spread is too far for spectral log surface pressure (the engine refuses the run), so
    # the front's own finite differences perturb the skin and soil temperatures
    extra = {"adjoint_precision": "float32", "fd_fields": ("sfc_temperature_k", "sfc_soil_temperature_k")}
    known = {f.name for f in dataclasses.fields(EngineAdapter)}
    return EngineAdapter(
        name="arwen-global", fields=fields(), prepare=prepare, check=check, copy_state=S.clone_state,
        get_field=get_field, put_field=put_field, advance=advance, gradient=gradient, build_case=build_case,
        cases=tuple(CASES), precision="float32",
        note="ArWen Global, one-step windows of the default suite (docs/adjoint.md); spectral fields as "
             "(..., 2) real views; losses on every output but atm_qc and atm_qr; float32 forward",
        **{k: v for k, v in extra.items() if k in known})
