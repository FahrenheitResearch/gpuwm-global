# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""One full-physics step and an n-step window, recorded on the operation tape and reversed.

The step is the engine's Strang split: physics half step, positivity repair, semi-Lagrangian
semi-implicit dynamics with diffusion and the mass fixer, physics half step, positivity repair,
total water fixer.

Supports both the default suite (Noah/YSU/KIM-GWDO/Scinocca/New Tiedtke/Morrison) and
``suite = 'tempo_edmf'`` (Noah-MP/SA-TKE-EDMF FP64/GSL/GFS SAS/NSCV/TEMPO v3.2.5),
optional initial semi-Lagrangian trajectory history (``initial_trajectory``), intra-step
host offloading for large grids (T127/T255), and per-step checkpointed reverse
(``checkpointed=True``) so multi-step windows (e.g. 6 h / 72 steps at T127) fit on one card.
"""
from __future__ import annotations

import copy
import dataclasses
import time
from dataclasses import replace

import cupy as cp
import numpy as np

from .. import autograd as _ag
from ..autograd import (
    RecordingTape,
    TapeStats,
    Var,
    v_concatenate,
    v_exp,
    v_maximum,
    v_sum,
    v_where,
)
from .. import _spill
from . import dynamics_glue_ad as dg
from .physics_half_ad import (
    DIFF_SURFACE_FIELDS,
    _priced_land_stores_var,
    physics_half_step_ad,
)
from .semilag_step_ad import AdTrajectoryHistory, semilag_dynamics_step_ad
from arwen_global.constants import GRAVITY_M_S2, GRID_TRACERS
from arwen_global.semilag.state import TRAJECTORY_FIELDS, TrajectoryState
from arwen_global.state import ArwenGlobalState, PhysicsState, SURFACE_ARRAY_NAMES, SurfaceState
from arwen_global.water import OCEAN_EXCHANGE_NAME, exchange_columns

ATM_FIELDS = ("vorticity", "divergence", "theta", "log_surface_pressure", "qv", *GRID_TRACERS)

#: Threshold (nlev * nlat * nlon) above which mid-step host offloading activates automatically
#: (e.g., T127 L40 = 3.93M, T255 L40 = 20.97M; T42 L40 = 0.33M stays resident).
MID_STEP_OFFLOAD_POINTS = 2_000_000


def _is_tempo_edmf_model(model) -> bool:
    opts = getattr(getattr(getattr(model, "physics", None), "adapter", None), "options", None)
    if opts is None:
        return False
    return (
        getattr(opts, "land_surface", None) == "noahmp"
        or getattr(opts, "pbl", None) == "satmedmf_fp64"
        or getattr(opts, "microphysics", None) == "tempo"
    )


def _physics_half_dispatch(
    tape: RecordingTape,
    model,
    atm_vars: dict[str, Var],
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    bundle_template: ArwenGlobalState,
    meta: dict,
    dt_s: float,
    time_s: float,
    *,
    ad_precision: str = "float32",
):
    if _is_tempo_edmf_model(model):
        from .tempo_edmf_step_ad import tempo_edmf_physics_half_step_ad

        return tempo_edmf_physics_half_step_ad(
            tape, model, atm_vars, sfc_vars, phys_vars, bundle_template, meta, dt_s, time_s,
            ad_precision=ad_precision,
        )
    return physics_half_step_ad(
        tape, model, atm_vars, sfc_vars, phys_vars, bundle_template, meta, dt_s, time_s,
        ad_precision=ad_precision,
    )


def _collect_keep_vars(*objs) -> list[Var]:
    keep: list[Var] = []

    def _walk(obj):
        if isinstance(obj, Var):
            keep.append(obj)
        elif isinstance(obj, dict):
            for vv in obj.values():
                _walk(vv)
        elif isinstance(obj, (list, tuple)):
            for vv in obj:
                _walk(vv)
        elif hasattr(obj, "__dict__"):
            for vv in vars(obj).values():
                _walk(vv)

    for o in objs:
        _walk(o)
    return keep


def _traj_state_to_ad_history(
    tape: RecordingTape,
    traj: TrajectoryState | None,
    *,
    requires_grad: bool = False,
) -> AdTrajectoryHistory | None:
    if traj is None:
        return None
    return AdTrajectoryHistory(
        **{
            name: tape.var(cp.asarray(getattr(traj, name)).copy(), requires_grad=requires_grad, name=f"hist_{name}")
            for name in TRAJECTORY_FIELDS
        }
    )


def _ad_history_to_traj_state(hist: AdTrajectoryHistory | None) -> TrajectoryState | None:
    if hist is None:
        return None
    return TrajectoryState(**{name: getattr(hist, name).val.copy() for name in TRAJECTORY_FIELDS})


def fix_total_water_ad(
    tape: RecordingTape,
    model,
    atm_vars: dict[str, Var],
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    bundle_template: ArwenGlobalState,
) -> tuple[dict[str, Var], dict[str, Var]]:
    """Exact differentiable counterpart of MoistHybridModel._fix_total_water."""
    if not model.water_fixer:
        return dict(sfc_vars), dict(phys_vars)
    t = model.transform
    ps = v_exp(dg.t_inverse(tape, t, atm_vars["log_surface_pressure"]))
    dp = dg.vertical_pressure_ad(model.vertical, ps, t.backend)["dp"]
    qv_g = dg.t_inverse(tape, t, atm_vars["qv"])
    tot_q = qv_g + atm_vars["qc"] + atm_vars["qr"] + atm_vars["qi"] + atm_vars["qs"] + atm_vars["qg"]
    from arwen_global.water import SOIL_LAYER_THICKNESS_M
    atm_col = v_sum(tot_q * dp / np.float32(GRAVITY_M_S2), axis=0)
    lf = bundle_template.surface.land_fraction
    dzs = cp.asarray(SOIL_LAYER_THICKNESS_M, dtype=sfc_vars["soil_water_fraction"].val.dtype)[:, None, None]
    soil_col = v_sum(v_maximum(sfc_vars["soil_water_fraction"], np.float32(0.0)) * dzs * np.float32(1000.0) * lf[None], axis=0)
    native_col = None
    for _nk in ("noah_canwat", "noah_snow"):
        if _nk in phys_vars:
            _term = v_maximum(phys_vars[_nk], np.float32(0.0))
            native_col = _term if native_col is None else (native_col + _term)
    total_col = atm_col + sfc_vars["water_kg_m2"] + soil_col
    if native_col is not None:
        total_col = total_col + native_col
    if "water_outflow_kg_m2" in phys_vars:
        total_col = total_col + phys_vars["water_outflow_kg_m2"]
    if OCEAN_EXCHANGE_NAME in phys_vars:
        total_col = total_col + phys_vars[OCEAN_EXCHANGE_NAME]

    current = dg.global_mean_ad(t.grid, total_col)
    correction = np.float64(model._target_total_water_kg_m2) - current

    sfc_out = dict(sfc_vars)
    phys_out = dict(phys_vars)
    held = sfc_out["water_kg_m2"]
    if OCEAN_EXCHANGE_NAME not in phys_out:
        water = v_maximum(held + correction.astype(held.val.dtype), held.val.dtype.type(0.0))
        sfc_out["water_kg_m2"] = water
    else:
        ocean = exchange_columns(bundle_template.surface.land_fraction, cp)
        water = v_where(ocean, held, held + correction.astype(held.val.dtype))
        sfc_out["water_kg_m2"] = v_maximum(water, held.val.dtype.type(0.0))
        acct = phys_out[OCEAN_EXCHANGE_NAME]
        phys_out[OCEAN_EXCHANGE_NAME] = v_where(ocean, acct + correction.astype(acct.val.dtype), acct)
    return sfc_out, phys_out


def full_physics_step_ad(
    tape: RecordingTape,
    model,
    atm_vars: dict[str, Var],
    sfc_vars: dict[str, Var],
    phys_vars: dict[str, Var],
    bundle_template: ArwenGlobalState,
    meta: dict,
    dt_s: float,
    time_s: float,
    traj_hist: AdTrajectoryHistory | None = None,
    *,
    ad_precision: str = "float32",
    offload_mid_step: bool | None = None,
) -> tuple[dict[str, Var], dict[str, Var], dict[str, Var], dict, AdTrajectoryHistory]:
    """Complete differentiable Strang-split full-physics step of ArWen Global."""
    half = 0.5 * float(dt_s)
    if offload_mid_step is None:
        g = model.transform.grid
        offload_mid_step = (int(model.nlev) * int(g.nlat) * int(g.nlon)) >= MID_STEP_OFFLOAD_POINTS

    # 1. First physics half (dt/2) at time_s
    atm1, sfc1, phys1, meta1 = _physics_half_dispatch(
        tape, model, atm_vars, sfc_vars, phys_vars, bundle_template, meta, half, time_s, ad_precision=ad_precision
    )

    # 2. First positivity repair
    atm1_rep, atm_water1 = dg.repair_positivity_ad(tape, model, atm1)

    if offload_mid_step:
        tape.offload_inactive_vals(keep_vars=_collect_keep_vars(atm1_rep, atm_water1, sfc1, phys1, traj_hist))
        cp.get_default_memory_pool().free_all_blocks()

    # 3. Semi-Lagrangian + Semi-Implicit Dynamics + Diffusion + Mass Fixer
    atm_dyn, new_hist = semilag_dynamics_step_ad(tape, model, atm1_rep, dt_s, previous=traj_hist, ad_precision=ad_precision)
    dry_water = atm_water1 if model.mass_fixer_target == "dry" else None
    atm_mass = dg.fix_mass_ad(tape, model, atm_dyn, water_kg_m2=dry_water)

    if offload_mid_step:
        tape.offload_inactive_vals(keep_vars=_collect_keep_vars(atm_mass, sfc1, phys1, new_hist))
        cp.get_default_memory_pool().free_all_blocks()

    next_time_s = float(time_s) + float(dt_s)

    # 4. Second physics half (dt/2) at next_time_s
    atm2, sfc2, phys2, meta2 = _physics_half_dispatch(
        tape, model, atm_mass, sfc1, phys1, bundle_template, meta1, half, next_time_s, ad_precision=ad_precision
    )

    # 5. Second positivity repair
    atm2_rep, _ = dg.repair_positivity_ad(tape, model, atm2)

    # 6. Total water fixer
    sfc_final, phys_final = fix_total_water_ad(tape, model, atm2_rep, sfc2, phys2, bundle_template)

    if offload_mid_step:
        tape.offload_inactive_vals(keep_vars=_collect_keep_vars(atm2_rep, sfc_final, phys_final, new_hist))
        cp.get_default_memory_pool().free_all_blocks()

    return atm2_rep, sfc_final, phys_final, meta2, new_hist


def _window_targets(model, state0) -> None:
    model.ensure_exchange_account(state0)
    if model._target_mass_pa is None:
        model.initialize_mass_target(state0.atmosphere)
    if model.water_fixer and model._target_total_water_kg_m2 is None:
        model.initialize_water_target(state0)


def _bind_initial_soil_vars(
    sfc_in: dict[str, Var],
    phys_in: dict[str, Var],
    state0: ArwenGlobalState,
) -> None:
    """Link initial Noah/Noah-MP soil arrays to ``sfc_in`` so surface soil gradients flow cleanly."""
    if "noah_tslb" in phys_in:
        phys_in["noah_tslb"] = sfc_in["soil_temperature_k"]
    if "noahmp_stc" in phys_in:
        phys_in["noahmp_stc"] = v_concatenate([phys_in["noahmp_stc"][:3], sfc_in["soil_temperature_k"]], axis=0)
    if "noah_smois" in phys_in:
        phys_in["noah_smois"] = sfc_in["soil_water_fraction"]
    if "noah_sh2o" in phys_in:
        _unfrozen = (state0.physics_state.arrays["noah_sh2o"] == state0.surface.soil_water_fraction)
        phys_in["noah_sh2o"] = v_where(_unfrozen, sfc_in["soil_water_fraction"], phys_in["noah_sh2o"])




def full_physics_window_ad(
    model,
    state0: ArwenGlobalState,
    dt_s: float,
    nsteps: int,
    out_cotangents: dict[str, cp.ndarray],
    *,
    ad_precision: str = 'float32',
    checkpoint: str | None = None,
    stride: int | None = None,
    initial_trajectory: TrajectoryState | None = None,
) -> tuple[dict[str, cp.ndarray], dict[str, cp.ndarray], object]:
    """Run forward + reverse over an N-step full-physics window on the operation tape.

    ``checkpoint=None`` keeps the whole window's tape (every step's recorded operations at once).
    ``checkpoint="segments"`` keeps only the state between the step's three segments (physics half,
    dynamics, physics half) and records one segment at a time in the reverse sweep
    (:func:`checkpointed_window_ad`): card memory is one segment's tape, whatever the window's length.

    ``initial_trajectory`` (a ``TrajectoryState``) starts the semi-Lagrangian core from that second
    time level, as a continued forecast does; None starts it as the engine starts a run.

    The default suite and ``suite = "tempo_edmf"`` run through the same window
    (``_physics_half_dispatch``).

    Returns (out_vals, in_grads, op_tape_stats).
    """
    if checkpoint is not None:
        if checkpoint != "segments":
            raise ValueError(f"checkpoint = {checkpoint!r}: None (the stored tape) or 'segments'")
        return checkpointed_window_ad(model, state0, dt_s, nsteps, out_cotangents, ad_precision=ad_precision,
                                      stride=stride, initial_trajectory=initial_trajectory)
    _window_targets(model, state0)

    tape = RecordingTape(grad_fp64=(ad_precision == 'float64'))
    carry0, atm_in, sfc_in = _initial_carry(tape, state0, initial_trajectory=initial_trajectory)

    atm_cur = dict(carry0["atm"])
    sfc_cur = dict(carry0["sfc"])
    phys_cur = dict(carry0["phys"])
    meta_cur = carry0["meta"]
    time_cur = carry0["time"]
    hist = carry0["hist"]

    cp.cuda.Stream.null.synchronize()
    _t_fwd0 = time.perf_counter()
    for _step in range(int(nsteps)):
        atm_cur, sfc_cur, phys_cur, meta_cur, hist = full_physics_step_ad(
            tape, model, atm_cur, sfc_cur, phys_cur, state0, meta_cur, dt_s, time_cur,
            traj_hist=hist, ad_precision=ad_precision,
        )
        time_cur += float(dt_s)
        if int(nsteps) > 1:
            tape.offload_inactive_vals(keep_vars=_collect_keep_vars(atm_cur, sfc_cur, phys_cur, hist))
            cp.get_default_memory_pool().free_all_blocks()

    out_vars_map = {
        **{f"atm_{k}": atm_cur[k] for k in ATM_FIELDS},
        **{f"sfc_{k}": sfc_cur[k] for k in DIFF_SURFACE_FIELDS},
    }
    out_vals = {k: v.val.copy() for k, v in out_vars_map.items()}

    seed_vars = [out_vars_map[k] for k in out_cotangents if k in out_vars_map]
    seed_grads = [out_cotangents[k] for k in out_cotangents if k in out_vars_map]
    pre_stats = tape.stats()
    recorded_ops = int(pre_stats.n_ops)
    cp.cuda.Stream.null.synchronize()
    _f_rec_ms = (time.perf_counter() - _t_fwd0) * 1000.0
    _t_bwd0 = time.perf_counter()
    tape.backward(seed_vars, seed_grads)
    cp.cuda.Stream.null.synchronize()
    _b_ms = (time.perf_counter() - _t_bwd0) * 1000.0

    in_grads = {
        **{f"atm_{k}": atm_in[k].zero_grad().copy() for k in ATM_FIELDS},
        **{f"sfc_{k}": sfc_in[k].zero_grad().copy() for k in DIFF_SURFACE_FIELDS},
    }
    stats = tape.stats()
    stats.n_ops = recorded_ops
    stats.f_rec_ms = _f_rec_ms
    stats.b_ms = _b_ms
    tape.close()
    return out_vals, in_grads, stats


# ---------------------------------------------------------------------------------------------------
# The checkpointed window: the state between segments is kept, each segment is recorded again in the
# reverse sweep and reversed at once.
# ---------------------------------------------------------------------------------------------------

def _initial_carry(tape: RecordingTape, state0: ArwenGlobalState, *, initial_trajectory=None):
    """The window's inputs on ``tape`` and the carry the first step starts from.

    The land model's soil state is the surface soil state (``noah_tslb``/``noah_smois`` are the same
    variables as ``soil_temperature_k``/``soil_water_fraction``; liquid soil water follows total soil
    water where the two are equal), as ``_state.perturb`` moves them.
    """
    atm_in = {k: tape.var(getattr(state0.atmosphere, k).copy(), name=f"in_atm_{k}") for k in ATM_FIELDS}
    sfc_in = {k: tape.var(getattr(state0.surface, k).copy(), name=f"in_sfc_{k}") for k in DIFF_SURFACE_FIELDS}
    # integer planes (Noah-MP's snow-layer count) are carried, not differentiated
    phys_in = {k: tape.var(v.copy(), requires_grad=(v.dtype.kind in ("f", "c")), name=f"in_phys_{k}")
               for k, v in state0.physics_state.arrays.items()}
    _bind_initial_soil_vars(sfc_in, phys_in, state0)
    carry = {"atm": dict(atm_in), "sfc": dict(sfc_in), "phys": dict(phys_in),
             "meta": copy.deepcopy(state0.physics_state.metadata),
             "hist": _traj_state_to_ad_history(tape, initial_trajectory, requires_grad=False),
             "time": float(state0.atmosphere.time_s), "water1": None}
    return carry, atm_in, sfc_in


def _seg_physics_first(tape, model, c, state0, dt_s, ad_precision):
    """Physics half step at the step's start time, then the positivity repair."""
    half = 0.5 * float(dt_s)
    atm1, sfc1, phys1, meta1 = _physics_half_dispatch(
        tape, model, c["atm"], c["sfc"], c["phys"], state0, c["meta"], half, c["time"], ad_precision=ad_precision)
    atm1_rep, atm_water1 = dg.repair_positivity_ad(tape, model, atm1)
    return {"atm": atm1_rep, "sfc": sfc1, "phys": phys1, "meta": meta1, "hist": c["hist"], "time": c["time"],
            "water1": atm_water1 if model.mass_fixer_target == "dry" else None}


def _seg_dynamics(tape, model, c, state0, dt_s, ad_precision):
    """Semi-Lagrangian semi-implicit dynamics with diffusion, then the mass fixer."""
    atm_dyn, new_hist = semilag_dynamics_step_ad(tape, model, c["atm"], dt_s, previous=c["hist"],
                                                 ad_precision=ad_precision)
    atm_mass = dg.fix_mass_ad(tape, model, atm_dyn, water_kg_m2=c["water1"])
    return {"atm": atm_mass, "sfc": c["sfc"], "phys": c["phys"], "meta": c["meta"], "hist": new_hist,
            "time": float(c["time"]) + float(dt_s), "water1": None}


def _seg_physics_second(tape, model, c, state0, dt_s, ad_precision):
    """Physics half step at the step's end time, the positivity repair and the total water fixer."""
    half = 0.5 * float(dt_s)
    atm2, sfc2, phys2, meta2 = _physics_half_dispatch(
        tape, model, c["atm"], c["sfc"], c["phys"], state0, c["meta"], half, c["time"], ad_precision=ad_precision)
    atm2_rep, _ = dg.repair_positivity_ad(tape, model, atm2)
    sfc_final, phys_final = fix_total_water_ad(tape, model, atm2_rep, sfc2, phys2, state0)
    return {"atm": atm2_rep, "sfc": sfc_final, "phys": phys_final, "meta": meta2, "hist": c["hist"],
            "time": c["time"], "water1": None}


#: one step of :func:`full_physics_step_ad`, in the same order of operations, as three segments
STEP_SEGMENTS = (_seg_physics_first, _seg_dynamics, _seg_physics_second)
_CARRY_DICTS = ("atm", "sfc", "phys")


def _carry_leaves(c: dict) -> list:
    """``(key, leaf)`` for every array the carry holds (a variable, or a plain CuPy array)."""
    out = []
    for d in _CARRY_DICTS:
        for k, v in c[d].items():
            out.append(((d, k), v))
    if c["hist"] is not None:
        for f in dataclasses.fields(c["hist"]):
            out.append((("hist", f.name), getattr(c["hist"], f.name)))
    if c["water1"] is not None:
        out.append((("water1",), c["water1"]))
    return out


def _carry_groups(c: dict) -> list:
    """The carry's leaves grouped by object: ``[(keys, leaf)]`` (one variable may sit under several keys)."""
    groups: dict[int, list] = {}
    order = []
    for key, leaf in _carry_leaves(c):
        i = id(leaf)
        if i not in groups:
            groups[i] = [[], leaf]
            order.append(i)
        groups[i][0].append(key)
    return [(tuple(groups[i][0]), groups[i][1]) for i in order]


class _Checkpoint:
    """The carry between two segments, held in host memory (or in files under the spill folder,
    ``ad/_spill.py``): values, which keys share one variable, and which leaves are differentiated."""

    __slots__ = ("order", "groups", "meta", "time", "has_hist", "nbytes", "_store")

    def __init__(self, c: dict):
        self.order = {d: list(c[d].keys()) for d in _CARRY_DICTS}
        self.groups = []
        self.nbytes = 0
        self._store = _spill.HostStore("checkpoint")
        for keys, leaf in _carry_groups(c):
            if isinstance(leaf, Var):
                kind = "grad" if leaf.requires_grad else "var"
                host = self._store.put(leaf.val)
            elif isinstance(leaf, cp.ndarray):
                kind, host = "array", self._store.put(leaf)
            else:
                raise TypeError(f"the carry holds {type(leaf).__name__} under {keys}: not an array")
            self.nbytes += int(host.nbytes)
            self.groups.append((keys, kind, host))
        self.meta = copy.deepcopy(c["meta"])
        self.time = c["time"]
        self.has_hist = c["hist"] is not None

    def keys(self) -> list:
        return [keys for keys, _kind, _host in self.groups]

    def restore(self, tape: RecordingTape):
        """The carry as variables on ``tape`` (aliases kept), and ``[(keys, variable)]`` of its groups."""
        leaves = {}
        groups = []
        for keys, kind, host in self.groups:
            arr = _spill.to_card(host)
            if kind == "grad":
                obj = tape.var(arr, name="ck_" + "_".join(str(x) for x in keys[0]))
            elif kind == "var":
                obj = Var(arr)
            else:
                obj = arr
            groups.append((keys, obj))
            for key in keys:
                leaves[key] = obj
        c = {d: {k: leaves[(d, k)] for k in self.order[d]} for d in _CARRY_DICTS}
        c["hist"] = (AdTrajectoryHistory(**{f.name: leaves[("hist", f.name)]
                                             for f in dataclasses.fields(AdTrajectoryHistory)})
                     if self.has_hist else None)
        c["water1"] = leaves.get(("water1",))
        c["meta"] = copy.deepcopy(self.meta)
        c["time"] = self.time
        return c, groups


class WindowStats(TapeStats):
    """The tape's numbers over a checkpointed window: operations recorded in the reverse sweep, the
    largest one-segment snapshot store, the segments run forward only to make checkpoints, the
    checkpoints held at once and their host bytes, the card memory pool's peak seen between segments,
    and the process's peak resident host memory (since it started)."""

    __slots__ = ("checkpoint", "segments", "stride", "segments_recorded", "segments_advanced",
                 "checkpoints_held_max", "checkpoint_host_bytes_max", "pool_peak_bytes", "host_rss_peak_bytes")
    _ALL = TapeStats.__slots__ + __slots__

    def __init__(self):
        for name in self._ALL:
            setattr(self, name, 0)

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name in self._ALL}


def checkpointed_window_ad(model, state0: ArwenGlobalState, dt_s: float, nsteps: int,
                           out_cotangents: dict[str, cp.ndarray], *, ad_precision: str = "float32",
                           stride: int | None = None, initial_trajectory=None):
    """The window's forward output and gradient, with recompute from checkpoints.

    The window is ``3 * nsteps`` segments (``STEP_SEGMENTS``).  A first forward sweep keeps the carry
    at every ``stride``-th segment boundary in host memory (default ``ceil(sqrt(segments))``), and every
    carry of the last block.  The reverse sweep takes the blocks last to first: it recomputes the
    carries inside the block from the block's checkpoint, then records each segment again from its carry
    and reverses it at once, handing the gradient of the segment's inputs to the segment before.

    Each segment starts from the bytes it starts from in the stored window, with the same variables
    shared between keys, so the forward it records is the stored window's and every gradient
    accumulates in the same order.  Card memory is one segment's tape and the gradient of one carry;
    host memory is about ``2 * sqrt(segments)`` carries.
    """
    fp64 = ad_precision == "float64"
    _window_targets(model, state0)
    nseg = len(STEP_SEGMENTS) * int(nsteps)
    if nseg < 1:
        raise ValueError("a window has at least one step")
    k = int(stride) if stride else max(1, int(np.ceil(np.sqrt(nseg))))
    pool = cp.get_default_memory_pool()
    stats = WindowStats()
    stats.checkpoint, stats.segments, stats.stride = "segments", nseg, k
    stats.segments_recorded = 0
    stats.segments_advanced = 0
    stats.pool_peak_bytes = 0
    held: dict[int, _Checkpoint] = {}   # j -> the carry into segment j (j >= 1)

    def note_held():
        stats.checkpoints_held_max = max(stats.checkpoints_held_max, len(held))
        stats.checkpoint_host_bytes_max = max(stats.checkpoint_host_bytes_max,
                                              sum(c.nbytes for c in held.values()))

    def record(j: int, tape: RecordingTape):
        """Segment ``j`` recorded on ``tape``: ``(input groups, carry_out, window inputs)``."""
        if j == 0:
            c_in, atm_in, sfc_in = _initial_carry(tape, state0, initial_trajectory=initial_trajectory)
            groups_in, ins = None, (atm_in, sfc_in)
        else:
            c_in, groups_in = held[j].restore(tape)
            ins = None
        seg = STEP_SEGMENTS[j % len(STEP_SEGMENTS)]
        c_out = seg(tape, model, c_in, state0, dt_s, ad_precision)
        stats.segments_recorded += 1
        return groups_in, c_out, ins

    def advance(j: int) -> None:
        """Run segment ``j`` on a forward-only tape of its own and keep the carry it hands on
        (checkpoint j + 1).  Forward only: the values are the recording tape's, but no reverse rule,
        snapshot or kernel capture is kept (a radiation call's capture is 22.5 GB of host memory at
        T127 L40, and the advance never reverses it)."""
        tape = RecordingTape(grad_fp64=fp64, forward_only=True)
        _g, c_out, _ins = record(j, tape)
        stats.segments_recorded -= 1
        stats.segments_advanced += 1
        held[j + 1] = _Checkpoint(c_out)
        del _g, c_out, _ins
        tape.close()
        stats.pool_peak_bytes = max(stats.pool_peak_bytes, pool.total_bytes())
        pool.free_all_blocks()
        note_held()

    blocks = [(b, min(b + k, nseg)) for b in range(0, nseg, k)]
    last_start = blocks[-1][0]
    cp.cuda.Stream.null.synchronize()
    t_rec = 0.0
    t_bwd = 0.0
    t0 = time.perf_counter()
    # the first sweep keeps the carries at block starts and every carry of the last block
    for j in range(nseg - 1):
        advance(j)
        if j >= 1 and j % k != 0 and j < last_start:
            held.pop(j, None)
    cp.cuda.Stream.null.synchronize()
    t_rec += time.perf_counter() - t0

    grads: dict = {}        # gradient of the carry handed back: first key of each group -> array
    out_vals: dict = {}
    in_grads: dict = {}
    for b0, b1 in reversed(blocks):
        t0 = time.perf_counter()
        for j in range(b0, b1 - 1):      # the carries inside this block
            if (j + 1) not in held:
                advance(j)
        cp.cuda.Stream.null.synchronize()
        t_rec += time.perf_counter() - t0
        for j in range(b1 - 1, b0 - 1, -1):
            t0 = time.perf_counter()
            tape = RecordingTape(grad_fp64=fp64)
            groups_in, c_out, ins = record(j, tape)
            stats.n_ops += int(tape.stats().n_ops)
            if j == nseg - 1:
                final = {**{f"atm_{f}": c_out["atm"][f] for f in ATM_FIELDS},
                         **{f"sfc_{f}": c_out["sfc"][f] for f in DIFF_SURFACE_FIELDS}}
                out_vals = {key: v.val.copy() for key, v in final.items()}
                seed_vars = [final[key] for key in out_cotangents if key in final]
                seed_grads = [out_cotangents[key] for key in out_cotangents if key in final]
                del final
            else:
                groups_out = _carry_groups(c_out)
                got = [keys for keys, _ in groups_out]
                if got != held[j + 1].keys():
                    raise RuntimeError(f"segment {j}, recorded again, handed on a different carry than in the "
                                       "forward sweep")
                seed_vars, seed_grads = [], []
                for keys, obj in groups_out:
                    g = grads.get(keys[0])
                    if g is not None and isinstance(obj, Var) and obj.requires_grad:
                        seed_vars.append(obj)
                        seed_grads.append(g)
                del groups_out
            cp.cuda.Stream.null.synchronize()
            t_rec += time.perf_counter() - t0
            t0 = time.perf_counter()
            tape.backward(seed_vars, seed_grads)
            cp.cuda.Stream.null.synchronize()
            t_bwd += time.perf_counter() - t0
            if _ag.CHECK_FINITE and _ag.FIRST_NONFINITE is not None:
                _dump_nonfinite_segment(j, held.get(j), seed_vars, seed_grads, groups_in, c_out)
            st = tape.stats()
            stats.peak_vram_bytes = max(stats.peak_vram_bytes, int(st.peak_vram_bytes))
            stats.n_snapshots_vram += int(st.n_snapshots_vram)
            stats.pool_peak_bytes = max(stats.pool_peak_bytes, pool.total_bytes())
            if j == 0:
                atm_in, sfc_in = ins
                in_grads = {**{f"atm_{f}": atm_in[f].zero_grad().copy() for f in ATM_FIELDS},
                            **{f"sfc_{f}": sfc_in[f].zero_grad().copy() for f in DIFF_SURFACE_FIELDS}}
                grads = {}
            else:
                grads = {keys[0]: (obj.grad if isinstance(obj, Var) and obj.requires_grad else None)
                         for keys, obj in groups_in}
                if _ag.CHECK_FINITE:    # the diagnostic also shows how the handed-back gradient grows
                    big = max(((float(cp.max(cp.abs(g))), k) for k, g in grads.items() if g is not None),
                              default=(0.0, None))
                    print(f"[check-finite] segment {j} ({STEP_SEGMENTS[j % len(STEP_SEGMENTS)].__name__}): "
                          f"largest gradient handed back {big[0]:.3e} on {big[1]}", flush=True)
            del seed_vars, seed_grads, c_out, groups_in, ins
            tape.close()
            held.pop(j + 1, None)    # segment j + 1 is reversed and segment j checked against its carry
            pool.free_all_blocks()
    stats.f_rec_ms = t_rec * 1000.0
    stats.b_ms = t_bwd * 1000.0
    stats.host_rss_peak_bytes = _host_rss_peak_bytes()
    return out_vals, in_grads, stats


def _dump_nonfinite_segment(j, ck, seed_vars, seed_grads, groups_in, c_out) -> None:
    """Diagnostic (GPUWM_GLOBAL_AD_CHECK_FINITE): stop at the first segment whose reverse handed on a
    non-finite gradient, naming it; with GPUWM_GLOBAL_AD_CHECK_DUMP set to a folder, write there the
    segment's input carry and the gradients seeded into it, so the segment alone can be replayed."""
    import os
    import pickle

    info = dict(_ag.FIRST_NONFINITE)
    info["segment"] = int(j)
    info["segment_kind"] = STEP_SEGMENTS[j % len(STEP_SEGMENTS)].__name__
    d = os.environ.get("GPUWM_GLOBAL_AD_CHECK_DUMP", "").strip()
    if d:
        os.makedirs(d, exist_ok=True)
        seed_ids = {id(v): g for v, g in zip(seed_vars, seed_grads)}
        seeds = {}
        for keys, obj in _carry_groups(c_out):
            g = seed_ids.get(id(obj))
            if g is not None:
                seeds[keys[0]] = cp.asnumpy(g)
        if not seeds:      # the last segment: the seeds are the window's output cotangents
            seeds = {("out", i): cp.asnumpy(g) for i, g in enumerate(seed_grads)}
        rec = {"info": info, "seeds": seeds}
        if ck is not None:
            rec["carry"] = {"order": ck.order, "meta": ck.meta, "time": ck.time, "has_hist": ck.has_hist,
                            "groups": [(keys, kind, _spill.to_card(h).get()) for keys, kind, h in ck.groups]}
        with open(os.path.join(d, f"segment-{j}.pkl"), "wb") as f:
            pickle.dump(rec, f, protocol=4)
        info["dump"] = os.path.join(d, f"segment-{j}.pkl")
    raise FloatingPointError(f"non-finite gradient in the reverse of segment {j} ({info['segment_kind']}): "
                             f"first from {info['operation']!r} into {info['variable']!r} ({info['words']} words); {info}")


def _host_rss_peak_bytes() -> int:
    """The process's peak resident host memory so far (0 where the platform does not say)."""
    try:
        import resource
        import sys
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return peak if sys.platform == "darwin" else peak * 1024
    except Exception:  # pragma: no cover - no resource module (Windows)
        return 0
