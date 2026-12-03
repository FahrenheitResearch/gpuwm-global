# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""G2: tangent-linear against adjoint dot products of each derivative kernel.

For the semi-Lagrangian, surface-layer, YSU, drag, Noah, Morrison and RRTMGP derivatives the
inputs are the ones each kernel was launched with during one adjoint step of the caller's model
(captured by wrapping this package's own derivative entry points for the length of that step), so
the test runs on model-evolved states, not made-up ones.  That step is the first one at or after
the caller's start that calls radiation (:func:`capture_start`), so the RRTMGP derivatives are
among them.  The New Tiedtke derivatives are tested on 512 made-up convective columns (deep,
shallow and mid-level soundings) on the start's own pressure levels, not on captured columns.
The spectral operators are tested on random fields.
Both sides of every dot product must be non-zero (|lhs|, |rhs| > 1e-20): a test that touched
nothing fails.

Tolerances: relative error 2e-5 in float32 and 1e-12 in float64.  The float64 variants are the
derivative kernels compiled in double, linearised about the same inputs.  A float64 bar is raised
above 1e-12 only to the dot products' own rounding floor, computed in the same run on the same
directions (:func:`_floor64`): eps64 * sum |terms| / |<.,.>|.  On the shipped T42 case the
shortwave two-stream's G2 draw cancels to 1 part in 2.4e5 (sum |terms| 1.0e9 against a dot product
of 4152), so its floor is 5.4e-11 while it misses by 3.3e-12, the size of the kernels' own measured
rounding noise; 1e-12 there was below what float64 can resolve, not a defect of the transpose.
The float32 rows follow the same rule with float32's epsilon (bar max(2e-5, eps32 * sum |terms| /
|<.,.>|)).  A floor can only excuse rounding, never judge: a row whose floor exceeds FLOOR_CAP (100)
times its base bar is judged again on the same directions in the self-dot form, yb = A dx
(:func:`_well_conditioned`), and must pass both.
"""
from __future__ import annotations

import copy
import inspect
from typing import Any

import cupy as cp
import numpy as np

from .ops import spectral_ad as sad
from .ops import semilag_ad as slad
from .ops import pbl_sfc_gwd_ad as psgad
from .ops import noah_ad as nad
from .ops import morrison_ad as mad
from .ops import rrtmgp_ad as rad
from .ops import ntiedtke_ad as ntad

TOL32 = 2e-5
TOL64 = 1e-12
EPS64 = float(np.finfo(np.float64).eps)
EPS32 = float(np.finfo(np.float32).eps)


_DOT64 = None


def _dot64(a: cp.ndarray, b: cp.ndarray) -> float:
    """<a, b>: each product formed in float64 and summed in float64, as ``cp.sum(a.astype(float64) *
    b.astype(float64))`` does, without its two whole-array float64 copies and product array (the
    radiation's g-point arrays are about 1 GB each in float64 at T42; those copies ran G2 out of a
    6.5 GB share of the card)."""
    global _DOT64
    if _DOT64 is None:
        _DOT64 = cp.ReductionKernel("T x, U y", "float64 z", "(double)x * (double)y", "a + b", "z = a", "0",
                                    "arwen_ad_dot64")
    return float(_DOT64(a.ravel(), b.ravel()))


_ABSDOT64 = None


def _absdot64(a: cp.ndarray, b: cp.ndarray) -> float:
    """sum |a_i b_i|, each product in float64 (the size of the terms a dot product cancels)."""
    global _ABSDOT64
    if _ABSDOT64 is None:
        _ABSDOT64 = cp.ReductionKernel("T x, U y", "float64 z", "fabs((double)x * (double)y)", "a + b", "z = a",
                                       "0", "arwen_ad_absdot64")
    return float(_ABSDOT64(a.ravel(), b.ravel()))


def _floor64(lhs: float, rhs: float, terms: float) -> float:
    """A float64 dot test's own rounding floor: eps64 * sum |terms| / max(|lhs|, |rhs|).

    ``terms`` is the larger of the two sides' sums of absolute products.  Each output of a kernel
    and each product is rounded at its own size, so a difference of the two sides below one unit
    of the summed term sizes is what float64 cannot resolve; it is not evidence against the
    transpose.  It is a measured floor, not a worst-case bound: near ill-conditioned cells a single
    output carries up to 5e-10 relative error, so one column's two sides can differ by a few hundred
    units of that column's own sum |terms|; over thousands of columns of either sign the whole dot
    product stays well inside it.  Measured (27-28 Nov 2026, RTX 4090, shipped T42 case, shortwave
    two-stream on G2's captured inputs, six draws): the misses are 0.004 to 0.1 of this floor; the
    kernels' own rounding noise (each linear map run on 3x its input, divided by 3) is the size of
    the miss; and on the four columns that carry the most mismatch both float64 sides agree with a
    60-digit reference of the same derivative to 1.5e-13 of the column's sum |terms|, neither side
    biased, so the transpose is right.
    """
    return _floor(lhs, rhs, terms, EPS64)


def _floor(lhs: float, rhs: float, terms: float, eps: float) -> float:
    """eps * sum |terms| / max(|lhs|, |rhs|) for the precision whose machine epsilon is ``eps``
    (:func:`_floor64` for float64; EPS32 for the float32 kernels, whose outputs are rounded at
    float32's own size before the dot products sum them in float64)."""
    den = max(abs(lhs), abs(rhs))
    return eps * float(terms) / den if den > 0 else float("inf")


def _absdot_real(a, b) -> float:
    """sum |terms| of :func:`spectral_ad.real_dot`: |Re a Re b| + |Im a Im b| for complex arrays."""
    if cp.iscomplexobj(a) or cp.iscomplexobj(b):
        a, b = cp.asarray(a), cp.asarray(b)
        return _absdot64(cp.ascontiguousarray(a.real), cp.ascontiguousarray(b.real)) + \
            _absdot64(cp.ascontiguousarray(a.imag), cp.ascontiguousarray(b.imag))
    return _absdot64(a, b)


def _dot_dict(a: dict[str, cp.ndarray], b: dict[str, cp.ndarray]) -> float:
    tot = 0.0
    for k in a:
        if k in b and a[k] is not None and b[k] is not None:
            tot += _dot64(a[k], b[k])
    return tot


def _absdot_dict(a: dict[str, cp.ndarray], b: dict[str, cp.ndarray]) -> float:
    return sum(_absdot64(a[k], b[k]) for k in a if k in b and a[k] is not None and b[k] is not None)


def _check_dot(lhs: float, rhs: float, tol: float, terms: float | None = None,
               eps: float = EPS64) -> dict[str, Any]:
    """``terms``: the larger side's sum |terms|; the bar is then max(tol, eps * terms / |dot|)
    (:func:`_floor`), ``eps`` the machine epsilon of the kernels' precision (EPS64, or EPS32 for the
    float32 kernels)."""
    nonzero = (abs(lhs) > 1e-20) and (abs(rhs) > 1e-20)
    floor = _floor(lhs, rhs, terms, eps) if (terms is not None and nonzero) else None
    tol_used = max(tol, floor) if floor is not None and np.isfinite(floor) else tol
    if nonzero:
        rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
        ok = bool(np.isfinite(rel) and rel < tol_used)
    else:
        rel = float("inf")
        ok = False
    return {
        "lhs": float(lhs),
        "rhs": float(rhs),
        "rel_err": float(rel) if np.isfinite(rel) else None,
        "nonzero_signal": nonzero,
        "tol": float(tol_used),
        **({"tol_base": float(tol), "rounding_floor": float(floor), "sum_abs_terms": float(terms)}
           if floor is not None else {}),
        "pass": ok,
    }


#: A row's random draw judges a transpose only while its rounding floor stays within FLOOR_CAP times
#: the base bar (2e-3 in float32, 1e-10 in float64): above that its own draw cancels so far that a
#: wrong adjoint could pass inside the floor (the T127 spectral-diffusion draw cancelled to 1 part in
#: 1.4e7, floor 1.6).  Such a row is judged again in the self-dot form (:func:`_well_conditioned`).
FLOOR_CAP = 100.0

#: Row name -> f(dx, xb) -> xb applied to the adjoint's output of that row, both precisions.  Empty
#: in the shipped door; G2's own fault checks fill it to show a row can fail (a sign, a dropped term).
ADJ_FAULTS: dict[str, Any] = {}


def _unit_rms(a):
    """``a`` scaled to unit root-mean-square (zeros stay zeros), in float32 as G2's weights are."""
    if a is None:
        return None
    r = float(np.sqrt(_dot64(a, a) / max(a.size, 1)))
    return (a / np.float32(r)).astype(cp.float32) if r > 0 else cp.zeros(a.shape, dtype=cp.float32)


def _coarse(r) -> bool:
    return r is not None and r.get("rounding_floor") is not None and r["rounding_floor"] > FLOOR_CAP * r["tol_base"]


def _well_conditioned(name: str, res32, res64, redo) -> dict[str, Any]:
    """The row's verdict, judged again in the self-dot form where the random draw cannot judge it.

    If either precision's rounding floor exceeds FLOOR_CAP times its base bar, ``redo()`` runs the
    same directions dx with output weights yb = A dx (each output field scaled to unit rms): then
    <A dx, yb> is a sum of terms of one sign and cannot cancel, while <dx, A^T yb> still needs the
    transpose to be right.  The row passes only if the first draw passes by its floor rule and the
    self-dot draw passes too; the first draw's numbers stay in the receipt (``first_draw``).
    """
    first_ok = bool(res32["pass"] and (res64 is None or res64["pass"]))
    if not (_coarse(res32) or _coarse(res64)):
        return {"fp32": res32, "fp64": res64, "pass": first_ok, "form": "random"}
    s32, s64 = redo()
    return {"fp32": s32, "fp64": s64,
            "pass": bool(first_ok and s32["pass"] and (s64 is None or s64["pass"])),
            "form": "self", "first_draw": {"fp32": res32, "fp64": res64},
            "first_draw_floor": max(r["rounding_floor"] for r in (res32, res64) if _coarse(r)),
            "self_dot_floor_within_cap": not (_coarse(s32) or _coarse(s64))}


def _gate2_dict_kernel(
    name: str,
    inputs: dict[str, cp.ndarray],
    active_in: list[str],
    active_out: list[str],
    tlm_fn,
    adj_fn,
    *,
    fp64_tlm_fn=None,
    fp64_adj_fn=None,
    seed: int = 12345,
    tol32: float = TOL32,
    tol64: float = TOL64,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    dx32: dict[str, cp.ndarray] = {}
    for k in active_in:
        if k not in inputs or inputs[k] is None:
            continue
        arr = inputs[k]
        sc = max(float(cp.mean(cp.abs(arr))), 1e-4)
        dx32[k] = cp.asarray((rng.standard_normal(arr.shape) * sc).astype(np.float32))

    dy32 = tlm_fn(inputs, dx32)
    yb32: dict[str, cp.ndarray] = {}
    for k in active_out:
        if k in dy32 and dy32[k] is not None:
            yb32[k] = cp.asarray(rng.standard_normal(dy32[k].shape).astype(np.float32))
    fault = ADJ_FAULTS.get(name)

    def _pair(yb32, dy32):
        """Both precisions' dot tests of one (dx, yb) pair (dy32 = the float32 tangent of dx32)."""
        xb32 = adj_fn(inputs, yb32)
        if fault is not None:
            xb32 = fault(dx32, xb32)
        res32 = _check_dot(_dot_dict(dy32, yb32), _dot_dict(dx32, xb32), tol32,
                           max(_absdot_dict(dy32, yb32), _absdot_dict(dx32, xb32)), EPS32)
        del xb32
        res64 = None
        if fp64_tlm_fn is not None and fp64_adj_fn is not None:
            in64 = {k: (v.astype(cp.float64) if (v is not None and v.dtype.kind == "f") else v)
                    for k, v in inputs.items()}
            dx64 = {k: v.astype(cp.float64) for k, v in dx32.items()}
            yb64 = {k: v.astype(cp.float64) for k, v in yb32.items()}
            dy64 = fp64_tlm_fn(in64, dx64)
            xb64 = fp64_adj_fn(in64, yb64)
            if fault is not None:
                xb64 = fault(dx64, xb64)
            terms = max(_absdot_dict(dy64, yb64), _absdot_dict(dx64, xb64))
            res64 = _check_dot(_dot_dict(dy64, yb64), _dot_dict(dx64, xb64), tol64, terms)
        return res32, res64

    res32, res64 = _pair(yb32, dy32)
    out = _well_conditioned(name, res32, res64,
                            lambda: _pair({k: _unit_rms(v) for k, v in dy32.items() if k in yb32}, dy32))
    passed = out["pass"]
    print(
        f"[Gate2 {'PASS' if passed else 'FAIL'}] {name:34s} | "
        f"fp32={out['fp32']['rel_err']} (lhs={out['fp32']['lhs']:.3e}) | "
        f"fp64={out['fp64']['rel_err'] if out['fp64'] else None}"
        + (f" | self-dot (first draw's floor {out['first_draw_floor']:.2e})" if out.get("form") == "self" else ""),
        flush=True,
    )
    return {"name": name, **out}


def test_spectral_family(model, dt_s: float) -> list[dict[str, Any]]:
    print("--- Family 1: Spectral Linear Operators (10 operators) ---", flush=True)
    rng = np.random.default_rng(101)
    t = model.transform
    vec = model.vector
    nlev = int(model.nlev)
    nlat, nlon = int(t.grid.nlat), int(t.grid.nlon)
    lmax, mmax = int(t.truncation), int(t.truncation)
    spec_shape = (nlev, lmax + 1, mmax + 1)
    grid_shape = (nlev, nlat, nlon)
    lnps_shape = (lmax + 1, mmax + 1)

    def _r_grid():
        return cp.asarray(rng.standard_normal(grid_shape).astype(np.float32))

    def _r_spec(shp=spec_shape):
        c = cp.asarray((rng.standard_normal(shp) + 1j * rng.standard_normal(shp)).astype(np.complex64))
        return t.project(c)

    def _unit(a):
        r = float(np.sqrt(sad.real_dot(a, a) / max(a.size, 1)))
        return a / np.float32(r) if r > 0 else a * 0

    def _lin_check(name, fwd, adj, x, yb, tol=TOL32):
        label = f"spectral::{name}"
        fault = ADJ_FAULTS.get(label)
        y = fwd(x)

        def _one(yb):
            xb = adj(yb)
            if fault is not None:
                xb = fault(x, xb)
            pairs_l = list(zip(y, yb)) if isinstance(y, tuple) else [(y, yb)]
            pairs_r = list(zip(x, xb)) if isinstance(x, tuple) else [(x, xb)]
            lhs = sum(sad.real_dot(a, b) for a, b in pairs_l)
            rhs = sum(sad.real_dot(a, b) for a, b in pairs_r)
            terms = max(sum(_absdot_real(a, b) for a, b in pairs_l), sum(_absdot_real(a, b) for a, b in pairs_r))
            return _check_dot(lhs, rhs, tol, terms, EPS32)

        r = _one(yb)
        out = _well_conditioned(label, r, None, lambda: (
            _one(tuple(_unit(a) for a in y) if isinstance(y, tuple) else _unit(y)), None))
        print(f"[Gate2 {'PASS' if out['pass'] else 'FAIL'}] {label:34s} | fp32={out['fp32']['rel_err']} "
              f"(lhs={out['fp32']['lhs']:.3e})"
              + (f" | self-dot (first draw's floor {out['first_draw_floor']:.2e})" if out["form"] == "self" else ""),
              flush=True)
        return {"name": label, **out}

    dt = float(dt_s)
    tau = float(model.semi_implicit.off_centring_weight) * dt
    results = [
        _lin_check("forward", t.forward, lambda yb: sad.forward_adj(t, yb), _r_grid(), _r_spec()),
        _lin_check("inverse", t.inverse, lambda yb: sad.inverse_adj(t, yb), _r_spec(), _r_grid()),
        _lin_check("project", t.project, lambda yb: sad.project_adj(t, yb), _r_spec(), _r_spec()),
        _lin_check("gradient", t.gradient, lambda yb: sad.gradient_adj(t, yb[0], yb[1]), _r_spec(), (_r_grid(), _r_grid())),
        _lin_check("laplacian", t.laplacian, lambda yb: sad.laplacian_adj(t, yb), _r_spec(), _r_spec()),
        _lin_check("inverse_laplacian", t.inverse_laplacian, lambda yb: sad.inverse_laplacian_adj(t, yb), _r_spec(), _r_spec()),
        _lin_check("wind_from_vordiv", lambda x: vec.wind_from_vordiv(x[0], x[1]), lambda yb: sad.wind_from_vordiv_adj(vec, yb[0], yb[1]), (_r_spec(), _r_spec()), (_r_grid(), _r_grid())),
        _lin_check("vordiv_from_wind", lambda x: vec.vordiv_from_wind(x[0], x[1]), lambda yb: sad.vordiv_from_wind_adj(vec, yb[0], yb[1]), (_r_grid(), _r_grid()), (_r_spec(), _r_spec())),
        _lin_check("diffusion", lambda x: model.diffusion.apply(x, t, dt), lambda yb: sad.diffusion_adj(model.diffusion, yb, t, dt), _r_spec(), _r_spec()),
    ]
    from arwen_global.state import MoistHybridState
    d0, th0, lp0 = _r_spec(), _r_spec(), _r_spec(lnps_shape)
    zero_tr = {k: cp.zeros(grid_shape, dtype=cp.float32) for k in ("qc", "qr", "qi", "qs", "qg", "nc", "nr", "ni", "ns", "ng")}

    def _si_fwd(x):
        st = MoistHybridState(
            vorticity=cp.zeros_like(x[0]), divergence=x[0], theta=x[1],
            log_surface_pressure=x[2], qv=cp.zeros_like(x[0]),
            time_s=0.0, step=0, **zero_tr,
        )
        out = model.semi_implicit.solve_shifted(st, t, model.vertical, tau)
        return (out.divergence, out.theta, out.log_surface_pressure)

    results.append(
        _lin_check(
            "semi_implicit_solve_shifted",
            _si_fwd,
            lambda yb: sad.semi_implicit_solve_shifted_adj(model.semi_implicit, yb[0], yb[1], yb[2], t, model.vertical, tau),
            (d0, th0, lp0),
            (_r_spec(), _r_spec(), _r_spec(lnps_shape)),
        )
    )
    return results


class _OnHost:
    """A captured CuPy array held in host memory."""

    __slots__ = ("a",)

    def __init__(self, a: np.ndarray):
        self.a = a


def _to_host(x):
    if isinstance(x, cp.ndarray):
        return _OnHost(cp.asnumpy(x))
    if isinstance(x, list):
        return [_to_host(a) for a in x]
    if isinstance(x, tuple):
        return tuple(_to_host(a) for a in x)
    if isinstance(x, dict):
        return {k: _to_host(v) for k, v in x.items()}
    return x


def _to_card(x):
    if isinstance(x, _OnHost):
        return cp.asarray(x.a)
    if isinstance(x, list):
        return [_to_card(a) for a in x]
    if isinstance(x, tuple):
        return tuple(_to_card(a) for a in x)
    if isinstance(x, dict):
        return {k: _to_card(v) for k, v in x.items()}
    return x


class _HostCapture(dict):
    """The captured kernel inputs, kept in host memory; each read hands back fresh card copies.

    At T127 the inputs of every derivative kernel held on the card at once (the radiation's gas
    optics among them) took 24 GB, and the dot tests that followed ran out of a 32 GB card; now the
    card holds only the inputs of the kernel under test.
    """

    def __setitem__(self, key, value):
        super().__setitem__(key, _to_host(value))

    def __getitem__(self, key):
        return _to_card(super().__getitem__(key))


def _free_card() -> None:
    cp.get_default_memory_pool().free_all_blocks()


def test_live_physics_and_semilag(model, state0, dt_s: float) -> dict[str, list[dict[str, Any]]]:
    captured: dict[str, Any] = _HostCapture()

    orig_dep = slad.sl_departure_fwd
    orig_gath = slad.sl_gather_fwd
    orig_lin = slad.sl_linear_fwd

    def _cap_dep(*args, **kwargs):
        if "sl_departure" not in captured:
            captured["sl_departure"] = ([a.copy() if hasattr(a, "copy") else a for a in args], dict(kwargs))
        return orig_dep(*args, **kwargs)

    def _cap_gath(*args, **kwargs):
        key = "sl_gather_qm" if kwargs.get("qm", False) else "sl_gather5"
        if key not in captured:
            captured[key] = ([a.copy() if hasattr(a, "copy") else a for a in args], dict(kwargs))
        return orig_gath(*args, **kwargs)

    def _cap_lin(*args, **kwargs):
        if "sl_linear" not in captured:
            captured["sl_linear"] = ([a.copy() if hasattr(a, "copy") else a for a in args], dict(kwargs))
        return orig_lin(*args, **kwargs)

    orig_sfc = psgad.sfclay_column_fwd
    orig_ysu = psgad.ysu_column_fwd
    orig_gwdo = psgad.gwdo_column_fwd
    orig_nogwd = psgad.scinocca_nogwd_fwd

    def _cap_psg(name, fn):
        def _wrap(inp, sc):
            if name not in captured:
                captured[name] = ({k: v.copy() for k, v in inp.items()}, dict(sc))
            return fn(inp, sc)
        return _wrap

    orig_noah_adj = nad.noah_column_adj

    def _cap_noah_adj(inp, ob, *, static, cfg, **kw):
        if "noah" not in captured:
            captured["noah"] = (
                {k: v.copy() if hasattr(v, "copy") else v for k, v in inp.items()},
                static, cfg, list(kw.get("active_inputs", [])),
            )
        return orig_noah_adj(inp, ob, static=static, cfg=cfg, **kw)

    orig_mp_adj = mad.morrison_process_levels_adj
    orig_ms_adj = mad.morrison_sediment_64_adj
    orig_mf_adj = mad.morrison_finalize_levels_adj

    def _cap_morr_dict(name, fn):
        def _wrap(inp, ob, **kw):
            if name not in captured:
                captured[name] = (
                    {k: v.copy() if hasattr(v, "copy") else v for k, v in inp.items()},
                    {k: (v.copy() if hasattr(v, "copy") else v) for k, v in kw.items() if k != "return_stats"},
                )
            return fn(inp, ob, **kw)
        return _wrap

    rrtmgp_hooks = [
        "bound_cloud_sizes_adj", "cam_ozone_adj", "interpolation_prepass_adj",
        "gas_vmr_fill_adj", "gas_optics_adj", "cloud_optics_adj",
        "lw_noscat_adj", "sw_2stream_adj",
    ]
    orig_rad = {nm: getattr(rad, nm) for nm in rrtmgp_hooks}

    def _deep_copy_arg(x):
        if hasattr(x, "copy"):
            return x.copy()
        if isinstance(x, tuple):
            return tuple(_deep_copy_arg(a) for a in x)
        return x

    def _cap_rad(name, fn):
        def _wrap(*args, **kw):
            tag = name
            if name == "gas_optics_adj":
                # scalars[-1] or is_sw: distinguish LW vs SW by b_ssa is None (LW) vs not None (SW)
                ba = inspect.signature(fn).bind(*args, **kw)
                ba.apply_defaults()
                tag = "gas_optics_sw" if ba.arguments.get("b_ssa") is not None else "gas_optics_lw"
            elif name == "cloud_optics_adj":
                tag = "cloud_optics_sw" if "cloud_optics_lw" in captured else "cloud_optics_lw"
            if tag not in captured:
                captured[tag] = (
                    [_deep_copy_arg(a) for a in args],
                    {k: _deep_copy_arg(v) for k, v in kw.items()},
                )
            return fn(*args, **kw)
        return _wrap

    slad.sl_departure_fwd = _cap_dep
    slad.sl_gather_fwd = _cap_gath
    slad.sl_linear_fwd = _cap_lin
    psgad.sfclay_column_fwd = _cap_psg("sfclay", orig_sfc)
    psgad.ysu_column_fwd = _cap_psg("ysu", orig_ysu)
    psgad.gwdo_column_fwd = _cap_psg("gwdo", orig_gwdo)
    psgad.scinocca_nogwd_fwd = _cap_psg("nogwd", orig_nogwd)
    nad.noah_column_adj = _cap_noah_adj
    mad.morrison_process_levels_adj = _cap_morr_dict("morr_proc", orig_mp_adj)
    mad.morrison_sediment_64_adj = _cap_morr_dict("morr_sed", orig_ms_adj)
    mad.morrison_finalize_levels_adj = _cap_morr_dict("morr_fin", orig_mf_adj)
    for nm in rrtmgp_hooks:
        setattr(rad, nm, _cap_rad(nm, orig_rad[nm]))

    try:
        from .ops.full_step_ad import full_physics_window_ad
        model.set_trajectory_state(None)
        cot = {
            "atm_theta": cp.ones_like(state0.atmosphere.theta),
            "atm_vorticity": cp.ones_like(state0.atmosphere.vorticity),
            "atm_divergence": cp.ones_like(state0.atmosphere.divergence),
            "atm_qv": cp.ones_like(state0.atmosphere.qv),
            "atm_qc": cp.ones_like(state0.atmosphere.qc),
            "atm_qr": cp.ones_like(state0.atmosphere.qr),
            "sfc_temperature_k": cp.ones_like(state0.surface.temperature_k),
            "sfc_soil_temperature_k": cp.ones_like(state0.surface.soil_temperature_k),
        }
        # checkpointed: the capture sees each segment's kernel inputs (the same bytes as the stored
        # window's) and holds one segment's tape at a time, so G2 fits the cards the gradient fits
        full_physics_window_ad(model, copy.deepcopy(state0), float(dt_s), 1, cot, checkpoint="segments")
    finally:
        slad.sl_departure_fwd = orig_dep
        slad.sl_gather_fwd = orig_gath
        slad.sl_linear_fwd = orig_lin
        psgad.sfclay_column_fwd = orig_sfc
        psgad.ysu_column_fwd = orig_ysu
        psgad.gwdo_column_fwd = orig_gwdo
        psgad.scinocca_nogwd_fwd = orig_nogwd
        nad.noah_column_adj = orig_noah_adj
        mad.morrison_process_levels_adj = orig_mp_adj
        mad.morrison_sediment_64_adj = orig_ms_adj
        mad.morrison_finalize_levels_adj = orig_mf_adj
        for nm in rrtmgp_hooks:
            setattr(rad, nm, orig_rad[nm])

    print(f"Captured live kernel inputs: {sorted(captured.keys())}", flush=True)
    out: dict[str, list[dict[str, Any]]] = {}

    # Family 2: Semi-Lagrangian
    _free_card()
    print("--- Family 2: Semi-Lagrangian Kernels (FP32 & FP64) ---", flush=True)
    sl_res = []
    if "sl_departure" in captured:
        args, kw = captured["sl_departure"]
        vx, vy, vz, sv, vxe, vye, vze, sve, lat_ext, mlut, rowoff, rowshift = args[:12]
        inp = {"vx": vx, "vy": vy, "vz": vz, "sv": sv, "vxe": vxe, "vye": vye, "vze": vze, "sve": sve}

        def _dep_tlm(d, dx):
            dxi, dphi, dzk, _, _ = slad.sl_departure_tlm(
                d["vx"], d["vy"], d["vz"], d["sv"], d["vxe"], d["vye"], d["vze"], d["sve"],
                dx["vx"], dx["vy"], dx["vz"], dx["sv"], dx["vxe"], dx["vye"], dx["vze"], dx["sve"],
                lat_ext.astype(d["vx"].dtype), mlut, rowoff, rowshift, **kw,
            )
            return {"xi": dxi, "phi": dphi, "zk": dzk}

        def _dep_adj(d, yb):
            g = slad.sl_departure_adj(
                d["vx"], d["vy"], d["vz"], d["sv"], d["vxe"], d["vye"], d["vze"], d["sve"],
                yb["xi"], yb["phi"], yb["zk"],
                lat_ext.astype(d["vx"].dtype), mlut, rowoff, rowshift, **kw,
            )
            return dict(zip(("vx", "vy", "vz", "sv", "vxe", "vye", "vze", "sve"), g))

        sl_res.append(_gate2_dict_kernel(
            "semilag::sl_departure", inp, list(inp.keys()), ["xi", "phi", "zk"],
            _dep_tlm, _dep_adj, fp64_tlm_fn=_dep_tlm, fp64_adj_fn=_dep_adj, seed=201,
        ))
    for gkey in ("sl_gather5", "sl_gather_qm"):
        if gkey in captured:
            args, kw = captured[gkey]
            src, xis, phi, zk, lat_ext, mrden, mlut, rowoff, rowshift = args[:9]
            inp = {"src": src, "xis": xis, "phi": phi, "zk": zk}

            def _gtlm(d, dx, _le=lat_ext, _mr=mrden, _ml=mlut, _ro=rowoff, _rs=rowshift, _kw=kw):
                dt = d["src"].dtype
                return {"out": slad.sl_gather_tlm(
                    d["src"], d["xis"], d["phi"], d["zk"], dx["src"], dx["xis"], dx["phi"], dx["zk"],
                    _le.astype(dt), _mr.astype(dt), _ml, _ro, _rs, **_kw,
                )}

            def _gadj(d, yb, _le=lat_ext, _mr=mrden, _ml=mlut, _ro=rowoff, _rs=rowshift, _kw=kw):
                dt = d["src"].dtype
                sb, xb, pb, zb = slad.sl_gather_adj(
                    d["src"], d["xis"], d["phi"], d["zk"], yb["out"],
                    _le.astype(dt), _mr.astype(dt), _ml, _ro, _rs, **_kw,
                )
                return {"src": sb, "xis": xb, "phi": pb, "zk": zb}

            sl_res.append(_gate2_dict_kernel(
                f"semilag::{gkey}", inp, ["src", "xis", "phi", "zk"], ["out"],
                _gtlm, _gadj, fp64_tlm_fn=_gtlm, fp64_adj_fn=_gadj, seed=202,
            ))
    if "sl_linear" in captured:
        args, kw = captured["sl_linear"]
        src, xis, phi, zk, lat_ext, mlut, rowoff, rowshift = args[:8]
        inp = {"src": src, "xis": xis, "phi": phi, "zk": zk}

        def _ltlm(d, dx):
            dt = d["src"].dtype
            return {"out": slad.sl_linear_tlm(
                d["src"], d["xis"], d["phi"], d["zk"], dx["src"], dx["xis"], dx["phi"], dx["zk"],
                lat_ext.astype(dt), mlut, rowoff, rowshift, **kw,
            )}

        def _ladj(d, yb):
            dt = d["src"].dtype
            sb, xb, pb, zb = slad.sl_linear_adj(
                d["src"], d["xis"], d["phi"], d["zk"], yb["out"],
                lat_ext.astype(dt), mlut, rowoff, rowshift, **kw,
            )
            return {"src": sb, "xis": xb, "phi": pb, "zk": zb}

        sl_res.append(_gate2_dict_kernel(
            "semilag::sl_linear", inp, ["src", "xis", "phi", "zk"], ["out"],
            _ltlm, _ladj, fp64_tlm_fn=_ltlm, fp64_adj_fn=_ladj, seed=203,
        ))
    out["semilag"] = sl_res

    # Family 3: PBL / SFCLAY / GWDO / Scinocca
    _free_card()
    print("--- Family 3: PBL / SFCLAY / KIM-GWDO / Scinocca (FP32 & FP64) ---", flush=True)
    psg_res = []
    if "sfclay" in captured:
        inp, sc = captured["sfclay"]
        psg_res.append(_gate2_dict_kernel(
            "pbl_sfc_gwd::sfclay_column", inp, list(psgad.SFCLAY_ACTIVE_INPUTS_ALL),
            ["znt", "ust", "mol", "hfx", "qfx", "qsfc", "zol", "wspd", "br", "fm", "fh", "u10", "v10", "chs", "chs2", "cqs2", "qgh", "t2", "th2", "q2"],
            lambda d, dx: psgad.sfclay_column_tlm(d, dx, sc),
            lambda d, yb: psgad.sfclay_column_adj(d, yb, sc),
            fp64_tlm_fn=lambda d, dx: psgad.sfclay_column_tlm(d, dx, sc),
            fp64_adj_fn=lambda d, yb: psgad.sfclay_column_adj(d, yb, sc),
            seed=301,
        ))
    if "ysu" in captured:
        inp, sc = captured["ysu"]
        psg_res.append(_gate2_dict_kernel(
            "pbl_sfc_gwd::ysu_column", inp, list(psgad.YSU_ALL_ACTIVE_INPUTS),
            list(psgad.YSU_FLOAT_OUTPUTS),
            lambda d, dx: psgad.ysu_column_tlm(d, dx, sc),
            lambda d, yb: psgad.ysu_column_adj(d, yb, sc),
            fp64_tlm_fn=lambda d, dx: psgad.ysu_column_tlm(d, dx, sc),
            fp64_adj_fn=lambda d, yb: psgad.ysu_column_adj(d, yb, sc),
            seed=302,
        ))
    if "gwdo" in captured:
        inp, sc = captured["gwdo"]
        psg_res.append(_gate2_dict_kernel(
            "pbl_sfc_gwd::gwdo_column", inp, list(psgad.GWDO_ALL_INPUTS),
            ["du", "dv"],
            lambda d, dx: psgad.gwdo_column_tlm(d, dx, sc),
            lambda d, yb: psgad.gwdo_column_adj(d, yb, sc),
            fp64_tlm_fn=lambda d, dx: psgad.gwdo_column_tlm(d, dx, sc),
            fp64_adj_fn=lambda d, yb: psgad.gwdo_column_adj(d, yb, sc),
            seed=303,
        ))
    if "nogwd" in captured:
        inp, sc = captured["nogwd"]
        psg_res.append(_gate2_dict_kernel(
            "pbl_sfc_gwd::scinocca_nogwd", inp, list(psgad.NOGWD_ACTIVE_INPUTS),
            ["du_out", "dv_out", "dth_out"],
            lambda d, dx: psgad.scinocca_nogwd_tlm(d, dx, sc),
            lambda d, yb: psgad.scinocca_nogwd_adj(d, yb, sc),
            fp64_tlm_fn=lambda d, dx: psgad.scinocca_nogwd_tlm(d, dx, sc),
            fp64_adj_fn=lambda d, yb: psgad.scinocca_nogwd_adj(d, yb, sc),
            seed=304,
        ))
    out["pbl_sfc_gwd"] = psg_res

    # Family 4: Noah LSM
    _free_card()
    print("--- Family 4: Noah Land Surface Model (FP32 & FP64) ---", flush=True)
    noah_res = []
    if "noah" in captured:
        inp, static, cfg, act_in = captured["noah"]
        noah_res.append(_gate2_dict_kernel(
            "noah::noah_column", inp, act_in, list(nad.OUT_FLOAT_FIELDS),
            lambda d, dx: nad.noah_column_tlm(d, dx, static=static, cfg=cfg, dtype=np.float32),
            lambda d, yb: nad.noah_column_adj(d, yb, static=static, cfg=cfg, active_inputs=act_in, dtype=np.float32),
            fp64_tlm_fn=lambda d, dx: nad.noah_column_tlm(d, dx, static=static, cfg=cfg, dtype=np.float64),
            fp64_adj_fn=lambda d, yb: nad.noah_column_adj(d, yb, static=static, cfg=cfg, active_inputs=act_in, dtype=np.float64),
            seed=401,
        ))
    out["noah"] = noah_res

    # Family 5: Morrison Microphysics
    _free_card()
    print("--- Family 5: Morrison 2-Moment Microphysics (FP32 & FP64) ---", flush=True)
    morr_res = []
    for tag, label, tlm_fn, adj_fn, seed in [
        ("morr_proc", "morrison::process_levels", mad.morrison_process_levels_tlm, mad.morrison_process_levels_adj, 501),
        ("morr_sed", "morrison::sediment_64", mad.morrison_sediment_64_tlm, mad.morrison_sediment_64_adj, 502),
        ("morr_fin", "morrison::finalize_levels", mad.morrison_finalize_levels_tlm, mad.morrison_finalize_levels_adj, 503),
    ]:
        if tag in captured:
            inp, kw = captured[tag]
            act_in = [k for k, v in inp.items() if hasattr(v, "dtype") and v.dtype.kind == "f"]
            probe_dx = {k: cp.zeros_like(inp[k]) for k in act_in}
            probe_out = tlm_fn(inp, probe_dx, **kw)
            act_out = [k for k, v in probe_out.items() if v is not None and hasattr(v, "dtype") and v.dtype.kind == "f"]
            morr_res.append(_gate2_dict_kernel(
                label, inp, act_in, act_out,
                lambda d, dx, _f=tlm_fn, _kw=kw: _f(d, dx, **_kw),
                lambda d, yb, _f=adj_fn, _kw=kw: _f(d, yb, **_kw),
                fp64_tlm_fn=lambda d, dx, _f=tlm_fn, _kw=kw: _f(d, dx, **_kw),
                fp64_adj_fn=lambda d, yb, _f=adj_fn, _kw=kw: _f(d, yb, **_kw),
                seed=seed,
            ))
    out["morrison"] = morr_res

    # Family 6: RRTMGP Radiation (ALL 8 Kernels!)
    _free_card()
    print("--- Family 6: RTE+RRTMGP Radiation (All 8 Kernels, FP32 & FP64) ---", flush=True)
    out["rrtmgp"] = _test_rrtmgp_captured(captured)

    # Family 7: New Tiedtke (ALL 20 Kernels!)
    _free_card()
    print("--- Family 7: New Tiedtke Cumulus Convection (All 20 Kernels, FP32 & FP64) ---", flush=True)
    out["ntiedtke"] = _test_ntiedtke_live(model, state0)

    return out


def _test_rrtmgp_captured(captured: dict[str, Any]) -> list[dict[str, Any]]:
    rng = np.random.default_rng(601)
    res: list[dict[str, Any]] = []

    def _r_like(arr):
        sc = max(float(cp.mean(cp.abs(arr))), 1e-4)
        return cp.asarray((rng.standard_normal(arr.shape) * sc).astype(np.float32))

    def _run_pair(label, x_list, tlm_call, adj_call, tol32=TOL32, tol64=TOL64):
        name = f"rrtmgp::{label}"
        fault = ADJ_FAULTS.get(name)
        dx32 = [_r_like(a) for a in x_list]
        dx_host = [cp.asnumpy(a) for a in dx32]   # for a self-dot draw on the same directions

        def _both(dx32, yb32, dy32):
            """Both precisions' dot tests of one (dx, yb) pair; the card arrays are dropped as it goes."""
            xb32 = list(adj_call(yb32, False))
            if fault is not None:
                xb32 = fault(dx32, xb32)
            lhs32 = sum(_dot64(a, b) for a, b in zip(dy32, yb32) if a is not None and b is not None)
            rhs32 = sum(_dot64(a, b) for a, b in zip(dx32, xb32) if a is not None and b is not None)
            s32 = max(sum(_absdot64(a, b) for a, b in zip(dy32, yb32) if a is not None and b is not None),
                      sum(_absdot64(a, b) for a, b in zip(dx32, xb32) if a is not None and b is not None))
            r32 = _check_dot(lhs32, rhs32, tol32, s32, EPS32)
            del dy32[:], xb32
            _free_card()

            dx64 = [a.astype(cp.float64) for a in dx32]
            yb64 = [a.astype(cp.float64) if a is not None else None for a in yb32]
            del dx32[:], yb32[:]
            dy64 = list(tlm_call(dx64, True))
            lhs64 = sum(_dot64(a, b) for a, b in zip(dy64, yb64) if a is not None and b is not None)
            s_l = sum(_absdot64(a, b) for a, b in zip(dy64, yb64) if a is not None and b is not None)
            del dy64
            xb64 = list(adj_call(yb64, True))
            if fault is not None:
                xb64 = fault(dx64, xb64)
            rhs64 = sum(_dot64(a, b) for a, b in zip(dx64, xb64) if a is not None and b is not None)
            s_r = sum(_absdot64(a, b) for a, b in zip(dx64, xb64) if a is not None and b is not None)
            del dx64, yb64, xb64
            _free_card()
            return r32, _check_dot(lhs64, rhs64, tol64, max(s_l, s_r))

        dy32 = list(tlm_call(dx32, False))
        yb32 = [cp.asarray(rng.standard_normal(a.shape).astype(np.float32)) if a is not None else None for a in dy32]
        r32, r64 = _both(dx32, yb32, dy32)
        del dx32, yb32, dy32

        def _self():
            dx = [cp.asarray(a) for a in dx_host]
            dy = list(tlm_call(dx, False))
            return _both(dx, [_unit_rms(a) for a in dy], dy)

        out = _well_conditioned(name, r32, r64, _self)
        print(f"[Gate2 {'PASS' if out['pass'] else 'FAIL'}] {name:34s} | fp32={out['fp32']['rel_err']} "
              f"(lhs={out['fp32']['lhs']:.3e}) | fp64={out['fp64']['rel_err']}"
              + (f" | self-dot (first draw's floor {out['first_draw_floor']:.2e})" if out["form"] == "self" else ""),
              flush=True)
        res.append({"name": name, **out})

    def _bind(fn, args, kw):
        ba = inspect.signature(fn).bind(*args, **kw)
        ba.apply_defaults()
        return dict(ba.arguments)

    # 1. bound_cloud_sizes
    if "bound_cloud_sizes_adj" in captured:
        b = _bind(rad.bound_cloud_sizes_adj, *captured["bound_cloud_sizes_adj"])
        xs = [b["clwp"], b["ciwp"], b["reliq"], b["dgice"]]
        _run_pair(
            "bound_cloud_sizes", xs,
            lambda dx, f64: rad.bound_cloud_sizes_tlm(b["clwp"], b["ciwp"], b["reliq"], b["dgice"], dx[0], dx[1], dx[2], dx[3], b["liq_lwr"], b["liq_upr"], b["ice_lwr"], b["ice_upr"], fp64=f64),
            lambda yb, f64: rad.bound_cloud_sizes_adj(b["clwp"], b["ciwp"], b["reliq"], b["dgice"], yb[0], yb[1], yb[2], yb[3], b["liq_lwr"], b["liq_upr"], b["ice_lwr"], b["ice_upr"], fp64=f64),
        )

    # 2. cam_ozone
    if "cam_ozone_adj" in captured:
        b = _bind(rad.cam_ozone_adj, *captured["cam_ozone_adj"])
        _run_pair(
            "cam_ozone", [b["play"]],
            lambda dx, f64: [rad.cam_ozone_tlm(b["play"], dx[0], b["col0"], b["column_lat"], b["clat"], b["plev"], b["table"], fp64=f64)],
            lambda yb, f64: [rad.cam_ozone_adj(b["play"], yb[0], b["col0"], b["column_lat"], b["clat"], b["plev"], b["table"], fp64=f64)],
        )

    # 3. interpolation_prepass
    if "interpolation_prepass_adj" in captured:
        b = _bind(rad.interpolation_prepass_adj, *captured["interpolation_prepass_adj"])
        _run_pair(
            "interpolation_prepass", [b["play"], cp.ones_like(b["play"]) * np.float32(250.0)],
            lambda dx, f64: rad.interpolation_prepass_tlm(b["play"], dx[0], dx[1], b["press_ref"], b["temp_ref"], fp64=f64),
            lambda yb, f64: rad.interpolation_prepass_adj(b["play"], yb[0], yb[1], b["press_ref"], b["temp_ref"], fp64=f64),
        )

    # 4. gas_vmr_fill
    if "gas_vmr_fill_adj" in captured:
        b = _bind(rad.gas_vmr_fill_adj, *captured["gas_vmr_fill_adj"])
        ncol_lay = b["b_vmr"].shape[1:]
        nslot = int(b["b_vmr"].shape[0])
        dummy = cp.ones(ncol_lay, dtype=cp.float32)
        _run_pair(
            "gas_vmr_fill", [dummy, dummy],
            lambda dx, f64: [rad.gas_vmr_fill_tlm(dx[0], dx[1], b["trace_index"], b["h2o_scale"], b["h2o_index"], b["o3_index"], nslot, fp64=f64)],
            lambda yb, f64: rad.gas_vmr_fill_adj(yb[0], b["trace_index"], b["h2o_scale"], b["h2o_index"], b["o3_index"], fp64=f64),
        )

    # 5. gas_optics (LW & SW)
    for tag in ("gas_optics_lw", "gas_optics_sw"):
        if tag in captured:
            b = _bind(rad.gas_optics_adj, *captured[tag])
            xs = [b["play"], b["plev"], b["tlay"], b["vmr"], b["ftemp"], b["fpress"]]
            _run_pair(
                tag, xs,
                lambda dx, f64, _b=b: rad.gas_optics_tlm(_b["play"], _b["plev"], _b["tlay"], _b["vmr"], _b["iatm"], _b["jt"], _b["jp"], _b["ftemp"], _b["fpress"], dx[0], dx[1], dx[2], dx[3], dx[4], dx[5], _b["table_args"], _b["scalars"], fp64=f64),
                lambda yb, f64, _b=b: rad.gas_optics_adj(_b["play"], _b["plev"], _b["tlay"], _b["vmr"], _b["iatm"], _b["jt"], _b["jp"], _b["ftemp"], _b["fpress"], yb[0], (yb[1] if len(yb) > 1 else None), _b["table_args"], _b["scalars"], fp64=f64),
            )

    # 6. cloud_optics (LW & SW)
    for tag in ("cloud_optics_lw", "cloud_optics_sw"):
        if tag in captured:
            b = _bind(rad.cloud_optics_adj, *captured[tag])
            xs = [b["clwp"], b["ciwp"], b["reliq"], b["dgice"]]
            _run_pair(
                tag, xs,
                lambda dx, f64, _b=b: rad.cloud_optics_tlm(_b["clwp"], _b["ciwp"], _b["reliq"], _b["dgice"], dx[0], dx[1], dx[2], dx[3], _b["extliq"], _b["ssaliq"], _b["asyliq"], _b["extice"], _b["ssaice"], _b["asyice"], _b["scalars"], fp64=f64),
                lambda yb, f64, _b=b: rad.cloud_optics_adj(_b["clwp"], _b["ciwp"], _b["reliq"], _b["dgice"], _b["extliq"], _b["ssaliq"], _b["asyliq"], _b["extice"], _b["ssaice"], _b["asyice"], yb[0], yb[1], yb[2], _b["scalars"], fp64=f64),
            )

    # 7. lw_noscat
    if "lw_noscat_adj" in captured:
        b = _bind(rad.lw_noscat_adj, *captured["lw_noscat_adj"])
        fz = b["fz_args"]
        pk = b["pk_args"]
        # Active live inputs: tau, sfc_emis, fz_cld_tau, fz_cld_ssa, pk_tlay, pk_tlev, pk_tsfc, pk_vmr, pk_ftemp, pk_fpress
        z_or = lambda arr, dt: (cp.zeros(arr.shape, dtype=dt) if arr is not None else None)
        xs = [b["tau"], b["sfc_emis"]]
        has_fz = (fz is not None and len(fz) >= 2 and fz[0] is not None)
        has_pk = (pk is not None and len(pk) >= 10 and pk[1] is not None and int(pk[-1]) != 0)
        if has_fz:
            xs.extend([fz[0], fz[1]])
        if has_pk:
            xs.extend([pk[1], pk[2], pk[3], pk[4], pk[8], pk[9]])

        def _lw_tlm(dx, f64):
            dt = cp.float64 if f64 else cp.float32
            idx = 2
            d_fz0 = dx[idx] if has_fz else None
            d_fz1 = dx[idx + 1] if has_fz else None
            if has_fz:
                idx += 2
            d_pk = dx[idx : idx + 6] if has_pk else [None] * 6
            d_pu = cp.zeros(b["b_part_up"].shape, dtype=dt)
            d_pd = cp.zeros(b["b_part_dn"].shape, dtype=dt)
            rad.lw_noscat_tlm(
                b["tau"], b["lay_source"], b["lev_source"], b["sfc_source"], b["sfc_emis"], b["incident_flux"],
                dx[0], z_or(b["lay_source"], dt), z_or(b["lev_source"], dt), z_or(b["sfc_source"], dt), dx[1], z_or(b["incident_flux"], dt),
                d_pu, d_pd, b["core_scalars"], fz, d_fz0, d_fz1, pk,
                d_pk[0], d_pk[1], d_pk[2], d_pk[3], d_pk[4], d_pk[5], fp64=f64,
            )
            return [d_pu, d_pd]

        def _lw_adj(yb, f64):
            g = rad.lw_noscat_adj(
                b["tau"], b["lay_source"], b["lev_source"], b["sfc_source"], b["sfc_emis"], b["incident_flux"],
                yb[0], yb[1], b["core_scalars"], fz, pk, fp64=f64,
            )
            out_g = [g["tau"], g["sfc_emis"]]
            if has_fz:
                out_g.extend([g["fz_cld_tau"], g["fz_cld_ssa"]])
            if has_pk:
                out_g.extend([g["pk_tlay"], g["pk_tlev"], g["pk_tsfc"], g["pk_vmr"], g["pk_ftemp"], g["pk_fpress"]])
            return out_g

        _run_pair("lw_noscat", xs, _lw_tlm, _lw_adj)

    # 8. sw_2stream
    if "sw_2stream_adj" in captured:
        b = _bind(rad.sw_2stream_adj, *captured["sw_2stream_adj"])
        fz = b["fz_args"]
        fa = b["fa_args"]
        z_or = lambda arr, dt: (cp.zeros(arr.shape, dtype=dt) if arr is not None else None)
        xs = [b["tau"], b["ssa"], b["sfc_alb_dir"], b["sfc_alb_dif"]]
        has_fz = (fz is not None and len(fz) >= 3 and fz[0] is not None)
        if has_fz:
            xs.extend([fz[0], fz[1], fz[2]])

        def _sw_tlm(dx, f64):
            dt = cp.float64 if f64 else cp.float32
            d_fz = dx[4:7] if has_fz else [None, None, None]
            d_fa = [z_or(fa[i], dt) if (fa is not None and len(fa) > i) else None for i in range(3)]
            d_pu = cp.zeros(b["b_part_up"].shape, dtype=dt)
            d_pd = cp.zeros(b["b_part_dn"].shape, dtype=dt)
            d_pr = cp.zeros(b["b_part_dir"].shape, dtype=dt)
            rad.sw_2stream_tlm(
                b["tau"], b["ssa"], b["asym"], b["mu0"], b["sfc_alb_dir"], b["sfc_alb_dif"], b["inc_flux"],
                dx[0], dx[1], z_or(b["asym"], dt), z_or(b["mu0"], dt), dx[2], dx[3], z_or(b["inc_flux"], dt),
                d_pu, d_pd, d_pr, b["core_scalars"], fz, d_fz[0], d_fz[1], d_fz[2],
                fa, d_fa[0], d_fa[1], d_fa[2], fp64=f64,
            )
            return [d_pu, d_pd, d_pr]

        def _sw_adj(yb, f64):
            g = rad.sw_2stream_adj(
                b["tau"], b["ssa"], b["asym"], b["mu0"], b["sfc_alb_dir"], b["sfc_alb_dif"], b["inc_flux"],
                yb[0], yb[1], yb[2], b["core_scalars"], fz, fa, fp64=f64,
            )
            out_g = [g["tau"], g["ssa"], g["sfc_alb_dir"], g["sfc_alb_dif"]]
            if has_fz:
                out_g.extend([g["fz_cld_tau"], g["fz_cld_ssa"], g["fz_cld_asy"]])
            return out_g

        _run_pair("sw_2stream", xs, _sw_tlm, _sw_adj)

    return res


def _test_ntiedtke_live(model, state0) -> list[dict[str, Any]]:
    from arwen_global.core.ntiedtke import NtPipeline

    ncol = 512
    nz = int(model.nlev)
    lnps_g = model.transform.inverse(state0.atmosphere.log_surface_pressure)
    ps_g = cp.exp(lnps_g)
    from .ops import dynamics_glue_ad as _dg
    from .autograd import Var as _Var
    _pb = _dg.vertical_pressure_ad(model.vertical, _Var(ps_g), model.transform.backend)
    p_half, p_full = _pb["p_half"].val, _pb["p_full"].val
    p_full_bu = cp.asnumpy(p_full[::-1].reshape(nz, -1))[:, :ncol].astype(np.float32)
    p_half_bu = cp.asnumpy(p_half[::-1].reshape(nz + 1, -1))[:, :ncol].astype(np.float32)
    pr = np.clip(p_full_bu / 100000.0, 1e-4, 1.05).astype(np.float32)

    t_deep = np.maximum(200.0, 303.0 * (pr ** 0.25))
    inv_ramp = np.clip((84000.0 - p_full_bu) / 12000.0, 0.0, 1.0)
    t_shal = np.maximum(205.0, 301.0 * (pr ** 0.25) + 9.5 * inv_ramp)
    t_mid = np.where(p_full_bu > 62000.0, 275.0 + 0.0002 * (p_full_bu - 62000.0), np.maximum(200.0, 294.0 * (pr ** 0.27)))

    t3d = np.zeros((nz, ncol), dtype=np.float32)
    t3d[:, :200] = t_deep[:, :200]
    t3d[:, 200:350] = t_shal[:, 200:350]
    t3d[:, 350:460] = t_mid[:, 350:460]
    t3d[:, 460:] = np.maximum(205.0, 290.0 * (pr[:, 460:] ** 0.28))

    qv3d = np.zeros((nz, ncol), dtype=np.float32)
    qv3d[:, :200] = np.where(p_full_bu[:, :200] > 88000.0, 0.020, 0.008 * (pr[:, :200] ** 2.2))
    qv3d[:, 200:350] = np.where(p_full_bu[:, 200:350] > 85000.0, 0.0185, 0.002 * (pr[:, 200:350] ** 2.0))
    qv3d[:, 350:460] = np.where((p_full_bu[:, 350:460] < 62000.0) & (p_full_bu[:, 350:460] > 42000.0), 0.0078 * (pr[:, 350:460] / 0.55), 0.0005)
    qv3d[:, 460:] = 0.006 * (pr[:, 460:] ** 2.5)

    qc3d = np.full((nz, ncol), 1e-5, dtype=np.float32)
    qi3d = np.full((nz, ncol), 5e-6, dtype=np.float32)
    u3d = (5.0 + 25.0 * (1.0 - pr)).astype(np.float32)
    v3d = (-3.0 + 12.0 * (1.0 - pr)).astype(np.float32)
    rho3d = (p_full_bu / (287.04 * t3d * (1.0 + 0.61 * qv3d))).astype(np.float32)
    dz8w = ((p_half_bu[:-1] - p_half_bu[1:]) / (9.80665 * rho3d)).astype(np.float32)
    w = np.zeros((nz + 1, ncol), dtype=np.float32)
    w[1:nz, :200] = 0.2
    w[1:nz, 350:460] = 0.5
    qvften = np.zeros((nz, ncol), dtype=np.float32)
    qvften[:, :460] = 5.0e-8
    thften = np.zeros((nz, ncol), dtype=np.float32)
    thften[:, :460] = -5.0e-5
    xland = np.ones((ncol,), dtype=np.float32)
    hfx = np.zeros((ncol,), dtype=np.float32)
    hfx[:200] = 220.0
    hfx[200:350] = 180.0
    hfx[350:460] = -10.0
    qfx = np.zeros((ncol,), dtype=np.float32)
    qfx[:200] = 1.5e-4
    qfx[200:350] = 1.2e-4
    qfx[350:460] = -1.0e-6
    dx = np.full((ncol,), 312800.0, dtype=np.float32)
    exner = (pr ** (287.04 / 1004.5)).astype(np.float32)

    p = NtPipeline(ncol=ncol, nz=nz, dt=150.0, stepcu=1, itimestep=2)
    arr_3d = {
        "t3d": t3d, "qv3d": qv3d, "qc3d": qc3d, "qi3d": qi3d,
        "u3d": u3d, "v3d": v3d, "pcps": p_full_bu, "dz8w": dz8w,
        "rho3d": rho3d, "qvften": qvften, "thften": thften, "exner": exner,
    }
    for nm, arr in arr_3d.items():
        p.w.bind(nm, 0)[:nz, :ncol] = cp.asarray(arr)
    for nm, arr in (("p8w", p_half_bu), ("w", w)):
        p.w.bind(nm, 0)[: nz + 1, :ncol] = cp.asarray(arr)
    for nm, arr in (("xland", xland), ("hfx", hfx), ("qfx", qfx), ("dx", dx)):
        p.w.bind(nm, 1)[:ncol] = cp.asarray(arr)

    specs = ntad.get_kernel_specs()
    snaps: dict[str, dict] = {}
    orig_launch = p.stages.launch

    def _recording_launch(kernel_name: str, args: tuple):
        if kernel_name in specs and kernel_name not in snaps:
            spec = specs[kernel_name]
            full_args = tuple(args) + p.stages._tail()
            in_arrs: dict[str, cp.ndarray] = {}
            sc: dict[str, Any] = {}
            for prm in spec.params:
                val = full_args[prm.idx]
                if prm.kind in ("ro_f", "rw_f", "ro_i", "rw_i"):
                    in_arrs[prm.name] = val.copy()
                else:
                    sc[prm.name] = int(val) if prm.kind == "scalar_i" else float(val)
            snaps[kernel_name] = {"inputs": in_arrs, "scalars": sc}
        return orig_launch(kernel_name, args)

    p.stages.launch = _recording_launch
    p.run_chunk()

    print(
        f"Captured {len(snaps)}/20 live New Tiedtke kernels "
        f"(ldcum={int((cp.asnumpy(p.w.bind('ldcum', 1)) == 1).sum())}, "
        f"deep={int((cp.asnumpy(p.w.bind('ktype', 1)) == 1).sum())}, "
        f"shal={int((cp.asnumpy(p.w.bind('ktype', 1)) == 2).sum())}, "
        f"mid={int((cp.asnumpy(p.w.bind('ktype', 1)) == 3).sum())}, "
        f"ddraf={int((cp.asnumpy(p.w.bind('lddraf', 1)) == 1).sum())})",
        flush=True,
    )
    results = []
    for kname, spec in specs.items():
        if kname not in snaps:
            continue  # not invoked by gpuwm-global 0.4.0 NtPipeline.run_chunk()
        snap = snaps[kname]
        inp = snap["inputs"]
        sc = snap["scalars"]
        act_in = [prm.name for prm in spec.params if prm.kind in ("ro_f", "rw_f")]
        act_out = [prm.name for prm in spec.params if prm.kind == "rw_f"]
        r = _gate2_dict_kernel(
            f"ntiedtke::{kname}", inp, act_in, act_out,
            lambda d, dx, _kn=kname, _sc=sc: ntad.ntiedtke_tlm(_kn, d, dx, _sc, precision="float32"),
            lambda d, yb, _kn=kname, _sc=sc: ntad.ntiedtke_adj(_kn, d, yb, _sc, precision="float32"),
            fp64_tlm_fn=lambda d, dx, _kn=kname, _sc=sc: ntad.ntiedtke_tlm(_kn, d, dx, _sc, precision="float64"),
            fp64_adj_fn=lambda d, yb, _kn=kname, _sc=sc: ntad.ntiedtke_adj(_kn, d, yb, _sc, precision="float64"),
            seed=700 + len(results),
        )
        results.append(r)
    return results


def _radiation_bucket(state):
    return state.physics_state.metadata.get("last_radiation_bucket")


def capture_start(model, state0, dt_s: float):
    """The start whose one-step window calls radiation: ``state0`` or the first engine state after it.

    The radiation derivatives (RRTMGP, ten of the 51) are launched only in a step that calls
    radiation, which on the shipped case is one step in six; a capture from a step that does not
    would leave them out of G2.  ``state0`` is advanced on a copy by the engine's own ``model.step``
    until its next step calls radiation (seen as the step changing the physics state's
    ``last_radiation_bucket``).  Returns ``(start, engine_steps_taken, window_calls_radiation)``.
    """
    import math

    from . import _state as S

    interval = float(model.physics.adapter.options.radiation_interval_s)
    limit = int(math.ceil(interval / float(dt_s))) + 1
    with S.trajectory_put_back(model):
        model.set_trajectory_state(None)
        cur = S.clone_state(state0)
        for k in range(limit):
            nxt, _meta = model.step(S.clone_state(cur), float(dt_s))
            if _radiation_bucket(nxt) != _radiation_bucket(cur):
                return cur, k, True
            cur = nxt
    return state0, 0, False


def run_kernel_dot_tests(model, state0, dt_s: float, *, with_radiation: bool = True,
                         capture: dict | None = None) -> dict[str, list[dict[str, Any]]]:
    """Every family's dot tests on inputs captured from one adjoint step.

    The step is taken from ``state0``, or, with ``with_radiation`` (the default), from the first
    engine state at or after it whose step calls radiation (:func:`capture_start`).  ``dt_s`` is
    the model's time step.  If ``capture`` is a dict, it is filled with where the capture started.
    The model's semi-Lagrangian history is put back when this returns.
    """
    from . import _state as S
    from .ops.full_step_ad import _is_tempo_edmf_model

    with S.trajectory_put_back(model):
        if with_radiation:
            start, advanced, rad = capture_start(model, state0, dt_s)
        else:
            start, advanced, rad = state0, 0, None
        if capture is not None:
            capture.update({"engine_steps_after_start": advanced, "window_calls_radiation": rad,
                            "start_time_s": float(start.atmosphere.time_s), "dt_s": float(dt_s)})
        report: dict[str, list[dict[str, Any]]] = {"spectral": test_spectral_family(model, dt_s)}
        if _is_tempo_edmf_model(model):
            from .ops.tempo_edmf_dot import run_tempo_edmf_kernel_dot_tests
            report.update(run_tempo_edmf_kernel_dot_tests(model, start, dt_s))
        else:
            report.update(test_live_physics_and_semilag(model, start, dt_s))
    return report
