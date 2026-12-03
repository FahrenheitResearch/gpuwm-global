# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""State helpers shared by the adjoint door and its clean forward worker.

Nothing here imports the derivative code, so the worker that evaluates the released forward for the
finite differences never loads it.
"""
from __future__ import annotations

import copy
import hashlib
import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

#: surface fields the adjoint differentiates (inputs and outputs)
DIFF_SURFACE_FIELDS = ("temperature_k", "water_kg_m2", "soil_temperature_k", "soil_water_fraction",
                       "roughness_m", "albedo", "emissivity")
_SFC_COPY = ("temperature_k", "albedo", "emissivity", "roughness_m", "water_kg_m2", "soil_temperature_k",
             "soil_water_fraction", "accumulated_rain_kg_m2", "accumulated_snow_kg_m2",
             "accumulated_graupel_kg_m2")

#: the default physics suite the adjoint covers (option -> value)
SUITE = {
    "radiation": "rrtmgp",
    "surface_layer": "sfclay",
    "land_surface": "noah",
    "pbl": "ysu",
    "microphysics": "morrison",
    "orographic_drag": "kim-gwdo",
    "cumulus": "ntiedtke",
    "nonorographic_gwd": "scinocca",
}
#: options that may also be off on the default suite
OPTIONAL = {"orographic_drag": ("none", None)}
#: options outside the suite's members that put a scheme with no derivative into the step: each
#: must be absent or at the value that leaves the step alone (option -> those values)
MUST_BE_OFF = {"shallow_cumulus": ("none", None), "suite": (None,)}

#: the deepest column the tempo_edmf derivative kernels are compiled for: TEMPO's derivative at
#: TEMPO_NZ_MAX = 45 (ops/tempo_ad.py), the GSL drag's at TD_KMAX = 64 (ops/gwdo_gsl_ad.py)
TEMPO_EDMF_ADJOINT_MAX_LEVELS = 45

#: the tempo_edmf physics suite the adjoint also covers
TEMPO_EDMF_SUITE = {
    "radiation": "rrtmgp",
    "surface_layer": "sfclay",
    "sfclay_option": 1,
    "land_surface": "noahmp",
    "pbl": "satmedmf_fp64",
    "orographic_drag": "gsl",
    "nonorographic_gwd": "none",
    "cumulus": "gfs_sas",
    "shallow_cumulus": "nscv",
    "microphysics": "tempo",
}


class Unsupported(ValueError):
    """A configuration the adjoint does not cover, named."""


def is_tempo_edmf_options(opts: dict) -> bool:
    """Return True when ``opts`` selects the differentiated ``tempo_edmf`` suite."""
    suite_name = str(opts.get("suite") or "").strip().lower()
    if suite_name == "tempo_edmf":
        return True
    return (
        opts.get("land_surface") == "noahmp"
        and opts.get("pbl") == "satmedmf_fp64"
        and opts.get("microphysics") == "tempo"
    )


def atm_fields() -> tuple[str, ...]:
    from arwen_global.constants import GRID_TRACERS
    return ("vorticity", "divergence", "theta", "log_surface_pressure", "qv", *GRID_TRACERS)


def check_supported(cfg) -> None:
    """Refuse, naming the option, any configuration outside the differentiated suites."""
    if cfg.precision != "float32":
        raise Unsupported(f"precision = {cfg.precision!r}: the adjoint differentiates the engine's float32 "
                          "mode only (its float64 mode is not differentiated)")
    integ = cfg.integrator
    if integ != "sl_si":
        raise Unsupported(f"integrator = {integ!r}: only the semi-Lagrangian semi-implicit step is differentiated")
    if cfg.physics_mode != "arwen-native":
        raise Unsupported(f"physics mode {cfg.physics_mode!r} is not differentiated")
    opts = dict(cfg.native_adapter_options or {})
    suite_raw = opts.get("suite")
    if suite_raw not in (None, ""):
        suite_name = str(suite_raw).strip().lower()
        if suite_name != "tempo_edmf":
            raise Unsupported(f"suite = {suite_raw!r}: the adjoint covers the default suite and suite = 'tempo_edmf' only")
        from arwen_global.physics.physics_suites import resolve_suite
        resolved = dict(resolve_suite(suite_name).members)
        for k, v in opts.items():
            if k == "suite":
                continue
            if k in resolved and resolved[k] != v:
                raise Unsupported(f"suite = 'tempo_edmf' with {k} = {v!r}: conflicts with tempo_edmf member {k} = {resolved[k]!r}")
            resolved[k] = v
        opts = resolved

    if is_tempo_edmf_options(opts):
        nlev = int(cfg.vertical.nlev)
        if nlev > TEMPO_EDMF_ADJOINT_MAX_LEVELS:
            raise Unsupported(
                f"{nlev} levels: the tempo_edmf adjoint holds at most {TEMPO_EDMF_ADJOINT_MAX_LEVELS}. "
                "Its TEMPO derivative is compiled at TEMPO_NZ_MAX = 45 (ops/tempo_ad.py) and its GSL drag "
                "derivative at TD_KMAX = 64 (ops/gwdo_gsl_ad.py), whose kernels return without writing for a "
                "deeper column, so the gradient would be silently wrong; the forward tempo_edmf suite runs "
                "at this level count")
        for key, want in TEMPO_EDMF_SUITE.items():
            got = opts.get(key)
            if key == "sfclay_option" and got is None:
                got = 1
            if key == "orographic_drag" and got in ("none", None):
                continue
            if key == "shallow_cumulus" and str(got or "none").lower() in ("nscv", "none"):
                continue
            if got != want:
                raise Unsupported(f"{key} = {got!r}: the tempo_edmf adjoint covers {key} = {want!r} only")
        return

    for key, want in SUITE.items():
        got = opts.get(key)
        allowed = (want, *OPTIONAL.get(key, ()))
        if got not in allowed:
            raise Unsupported(f"{key} = {got!r}: the adjoint covers {key} = {want!r} only "
                              f"(suite: {', '.join(f'{k}={v}' for k, v in SUITE.items())})")
    for key, off in MUST_BE_OFF.items():
        got = opts.get(key)
        if (got.lower() if isinstance(got, str) else got) not in off:
            raise Unsupported(f"{key} = {got!r}: the adjoint has no derivative of it; leave {key} out "
                              f"(suite: {', '.join(f'{k}={v}' for k, v in SUITE.items())})")


def frozen_columns(model, state) -> int:
    """How many columns the engine treats as frozen (sea ice at or above half cover, or land ice)."""
    import cupy as cp
    from arwen_global.physics.frozen_surface import frozen_columns as _frozen
    from arwen_global.statics import xland_plane

    options = model.physics.adapter.options
    sfc = state.surface
    xl = xland_plane(sfc.land_fraction, sfc.sea_ice_fraction, cp)
    mask = _frozen(xl, sfc.sea_ice_fraction, sfc.landuse_category, options.land_ice_category, cp)
    return int(cp.count_nonzero(mask))


#: the land model's soil state, which the engine's first step creates from the surface soil fields
NOAH_SOIL_ARRAYS = ("noah_tslb", "noah_smois", "noah_sh2o")


def surface_columns(model, state) -> dict:
    """How many columns of each real-Earth surface the window's step integrates.

    Sea ice (at or above half cover) and land ice take the frozen-surface column; a partial pack
    (half to full cover) also runs its open-water leads as their own surface-layer tile; inland
    lakes integrate their own skin.  All four have a recorded derivative
    (``ops.frozen_surface_ad``), with ice cover, ice thickness and snow depth held over the window.
    """
    import cupy as cp
    from arwen_global.physics.frozen_surface import frozen_columns as _frozen
    from arwen_global.statics import frozen_water_columns, lake_columns, xland_plane

    options = model.physics.adapter.options
    sfc = state.surface
    xl = xland_plane(sfc.land_fraction, sfc.sea_ice_fraction, cp)
    frozen = _frozen(xl, sfc.sea_ice_fraction, sfc.landuse_category, options.land_ice_category, cp)
    fraction = cp.asarray(sfc.sea_ice_fraction, dtype=cp.float32)
    seaice = frozen & frozen_water_columns(fraction, cp)
    partial = seaice & (fraction < cp.float32(1.0))
    lake = lake_columns(sfc.land_fraction, sfc.lake_fraction, cp, sea_ice_fraction=sfc.sea_ice_fraction)
    return {"sea_ice": int(cp.count_nonzero(seaice)), "land_ice": int(cp.count_nonzero(frozen & ~seaice)),
            "partial_pack": int(cp.count_nonzero(partial)), "lake": int(cp.count_nonzero(lake)),
            "columns": int(frozen.size)}


def check_state_supported(model, state) -> None:
    """Refuse a start the adjoint does not differentiate correctly, naming why.

    A state that has not been through an engine step: its physics state lacks the land model's
    soil arrays, which the engine's first step creates from the surface soil fields outside
    anything the adjoint records.  From such a start the soil gradients come out wrong (zero
    for soil temperature on the shipped case), so it is refused; one engine step first is enough.

    Sea-ice, land-ice and lake columns are differentiated (since 0.5.0; ``surface_columns``).
    """
    missing = [k for k in NOAH_SOIL_ARRAYS if k not in state.physics_state.arrays]
    if missing:
        raise Unsupported(f"the start state has not been through an engine step (its physics state has no "
                          f"{', '.join(missing)}); the engine's first step builds them outside what the adjoint "
                          "records, so the soil gradients would be wrong. Start from a stepped state "
                          "(--spinup 1 or more)")
    options = model.physics.adapter.options
    if options.land_surface == "noahmp":
        if not state.physics_state.metadata.get("noahmp_cold_started", False):
            raise Unsupported("the tempo_edmf start state has not been through a Noah-MP cold start "
                              "(noahmp_cold_started is False); run --spinup 1 or more first")


def build(config, spinup: int = 0, *, keep_history: bool = False):
    """The released engine's model and start state from a config, advanced ``spinup`` engine steps.

    With ``keep_history`` the model keeps the semi-Lagrangian second time level of the spin-up's
    last step, as a running forecast does; otherwise it is cleared.
    """
    from arwen_global.config import load_config
    from arwen_global.runner import build_model_and_cold_state

    from arwen_global.configs_dir import resolve_config

    cfg = load_config(resolve_config(config))
    model, state = build_model_and_cold_state(cfg)
    if spinup:
        state = run_engine(model, state, cfg.dt_s, int(spinup))
        if not keep_history:
            model.set_trajectory_state(None)
    return cfg, model, state


def run_contiguous(model, st0, dt: float, n: int):
    """``n`` engine steps from a copy of ``st0`` with the model's history as it stands (a continued forecast)."""
    cur = clone_state(st0)
    for _ in range(int(n)):
        cur, _meta = model.step(cur, dt)
    return cur


def clone_state(st):
    from arwen_global.state import ArwenGlobalState, PhysicsState

    atm = replace(st.atmosphere, **{k: getattr(st.atmosphere, k).copy() for k in atm_fields()})
    sfc = copy.copy(st.surface)
    for k in _SFC_COPY:
        if getattr(sfc, k, None) is not None:
            setattr(sfc, k, getattr(sfc, k).copy())
    ps = PhysicsState(arrays={k: v.copy() for k, v in st.physics_state.arrays.items()},
                      metadata=copy.deepcopy(st.physics_state.metadata))
    return ArwenGlobalState(atm, sfc, ps)


def state_dict(st) -> dict:
    d = {f"atm_{k}": getattr(st.atmosphere, k).copy() for k in atm_fields()}
    for k in DIFF_SURFACE_FIELDS:
        d[f"sfc_{k}"] = getattr(st.surface, k).copy()
    return d


def perturb(st, dx: dict, eps: float):
    """x + eps * dx on the differentiated fields.

    The Noah soil state is the surface soil state (``noah_tslb``/``noah_smois`` follow
    ``soil_temperature_k``/``soil_water_fraction``), and liquid soil water (``noah_sh2o``) follows
    total soil water where the two are equal (unfrozen soil), as the adjoint's input treats them
    (``ops.full_step_ad``).  Moving total soil water alone would turn the increment into soil ice.
    """
    import cupy as cp

    st2 = clone_state(st)
    old_sw = st.surface.soil_water_fraction
    unfrozen = None
    if "noah_sh2o" in st.physics_state.arrays and old_sw is not None:
        unfrozen = st.physics_state.arrays["noah_sh2o"] == old_sw
    upd = {}
    for k in atm_fields():
        if f"atm_{k}" in dx:
            a = getattr(st2.atmosphere, k)
            upd[k] = a + (a.real.dtype.type(eps) * dx[f"atm_{k}"]).astype(a.dtype)
    if upd:
        st2 = replace(st2, atmosphere=replace(st2.atmosphere, **upd))
    for k in DIFF_SURFACE_FIELDS:
        if f"sfc_{k}" in dx:
            a = getattr(st2.surface, k)
            setattr(st2.surface, k, a + (a.dtype.type(eps) * dx[f"sfc_{k}"]).astype(a.dtype))
            arrays = st2.physics_state.arrays
            if k == "soil_temperature_k" and "noah_tslb" in arrays:
                arrays["noah_tslb"] = getattr(st2.surface, k).copy()
            if k == "soil_temperature_k" and "noahmp_stc" in arrays:
                arrays["noahmp_stc"][3:] = getattr(st2.surface, k).copy()
            if k == "soil_water_fraction" and "noah_smois" in arrays:
                arrays["noah_smois"] = getattr(st2.surface, k).copy()
            if k == "soil_water_fraction" and unfrozen is not None:
                arrays["noah_sh2o"] = cp.where(unfrozen, getattr(st2.surface, k), arrays["noah_sh2o"])
    return st2


@contextmanager
def trajectory_put_back(model):
    """Put the model's semi-Lagrangian second time level back as it was when the block ends.

    The adjoint's window and its G2 capture start with the history cleared, as the engine starts a
    run; a model the caller goes on forecasting with must not lose its own history to them (on the
    shipped case that changed 60 of 128 state arrays one step later).
    """
    held = model.trajectory_held()
    try:
        yield held
    finally:
        model.set_trajectory_state(held)


def run_engine(model, st0, dt: float, n: int):
    """The engine's own ``model.step``, ``n`` times, from a copy of ``st0``."""
    model.set_trajectory_state(None)
    cur = clone_state(st0)
    for _ in range(int(n)):
        cur, _meta = model.step(cur, dt)
    return cur


def rdot(a, b) -> float:
    import cupy as cp
    if cp.iscomplexobj(a) or cp.iscomplexobj(b):
        return float(cp.sum(a.real.astype(cp.float64) * b.real.astype(cp.float64)
                            + a.imag.astype(cp.float64) * b.imag.astype(cp.float64)))
    return float(cp.sum(a.astype(cp.float64) * b.astype(cp.float64)))


def objective(values: dict, weights: dict) -> float:
    return sum(rdot(weights[k], values[k]) for k in weights)


def hash_state(st) -> dict[str, str]:
    import cupy as cp
    out = {k: hashlib.sha256(cp.asnumpy(v).tobytes()).hexdigest() for k, v in state_dict(st).items()}
    for k, v in sorted(st.physics_state.arrays.items()):
        out[f"phys_{k}"] = hashlib.sha256(cp.asnumpy(v).tobytes()).hexdigest()
    return out


def save_arrays(path: Path, arrays: dict) -> None:
    import cupy as cp
    np.savez(path, **{k: cp.asnumpy(v) for k, v in arrays.items()})


def load_arrays(path: Path) -> dict:
    import cupy as cp
    with np.load(path) as f:
        return {k: cp.asarray(f[k]) for k in f.files}


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
