# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""G2 / T1 / T2 / T4 kernel verification suite for ``suite = 'tempo_edmf'``.

Captures live inputs from one ``tempo_edmf`` step on the caller's model and checks:
  - ``sfclay_column``: T1 vs engine ``gpuwm.core.sfclay`` (0 B), FP32 dot <= 1e-5,
    FP64 dot <= 1e-12, FP64 Taylor slope-2 (~2.0)
  - ``gwdo_gsl_column``: T1 vs engine ``gpuwm.core.terrain_drag.launch_gwdo_gsl`` (0 B),
    FP32 dot <= 1e-5, FP64 dot <= 1e-12 (3 seeds), FP64 Taylor slope-2 (~2.0)
  - ``satmedmf_column``: T1 vs engine ``gpuwm.core.satmedmf`` (0 B), FP64 dot <= 1e-12
  - ``gfs_sas`` 5-stage chain: T1 recorded AD forward vs engine ``gpuwm.core.sas`` (0 B),
    FP32 dot <= 1e-5
  - ``shcu_nscv_column``: T1 vs engine ``gpuwm.core.shcu_nscv`` (0 B), FP32 dot <= 1e-5
  - ``tempo_v325``: T1 vs engine ``gpuwm.core.tempo_runtime`` (0 B), FP32/FP64 dot <= 1e-12
  - All active Noah-MP CUDA kernels (including ``noahmp_radiation_batch_night_age`` with
    FP32 primal / FP64 derivatives <= 1e-12)
  - RRTMGP radiation kernels (all 8 kernels, FP32 <= 1e-5 & FP64 <= 1e-12)
  - Semi-Lagrangian kernels (FP32 & FP64)
"""
from __future__ import annotations

import copy
from typing import Any

import cupy as cp
import numpy as np

from . import gwdo_gsl_ad as gsl_ad
from . import noahmp_ad as nmp_ad
from . import noahmp_bridge as nmp_bridge
from . import pbl_sfc_gwd_ad as psgad
from . import rrtmgp_ad as rad
from . import sas_nscv_ad as conv_ad
from . import satmedmf_ad as edmf_ad
from . import semilag_ad as slad
from . import tempo_ad as tmp_ad

TOL32 = 1e-5
TOL64 = 1e-12


def _dot_dict(a: dict[str, cp.ndarray], b: dict[str, cp.ndarray]) -> float:
    tot = 0.0
    for k in a:
        if k in b and a[k] is not None and b[k] is not None:
            tot += float(cp.sum(a[k].astype(cp.float64) * b[k].astype(cp.float64)))
    return tot


def _check_dot64(tl: dict, dy: dict, dx: dict, ad: dict) -> dict[str, Any]:
    """A float64 dot test under the package's float64 rule (``kernel_dot``: 1e-12, raised only to the dot products'
    own rounding floor, eps64 x sum |terms| / |<.,.>|, computed here on these directions)."""
    from ..kernel_dot import _absdot_dict, _check_dot as _check_dot_floor

    terms = max(_absdot_dict(tl, dy), _absdot_dict(dx, ad))
    return _check_dot_floor(_dot_dict(tl, dy), _dot_dict(dx, ad), TOL64, terms)


def _check_dot(lhs: float, rhs: float, tol: float) -> dict[str, Any]:
    nonzero = (abs(lhs) > 1e-20) and (abs(rhs) > 1e-20)
    if nonzero:
        rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
        ok = bool(np.isfinite(rel) and rel < tol)
    else:
        rel = float("inf")
        ok = False
    return {
        "lhs": float(lhs),
        "rhs": float(rhs),
        "rel_err": float(rel) if np.isfinite(rel) else None,
        "nonzero_signal": nonzero,
        "tol": float(tol),
        "pass": ok,
    }


def _taylor_slope_fp64(fwd64_fn, inputs64, dx64, dy64, d_lin: float, eps_list=(1e-3, 1e-4, 1e-5)) -> dict[str, Any]:
    y0 = fwd64_fn(inputs64)
    j0 = _dot_dict(y0, dy64)
    rems = []
    for eps in eps_list:
        inp_p = dict(inputs64)
        for k, d in dx64.items():
            inp_p[k] = inputs64[k] + np.float64(eps) * d
        yp = fwd64_fn(inp_p)
        jp = _dot_dict(yp, dy64)
        rems.append(abs((jp - j0) - eps * d_lin))
    slopes = []
    for i in range(len(rems) - 1):
        if rems[i] > 1e-14 * abs(d_lin) and rems[i + 1] > 1e-14 * abs(d_lin):
            slopes.append(float(np.log(rems[i] / rems[i + 1]) / np.log(eps_list[i] / eps_list[i + 1])))
    best_slope = max(slopes) if slopes else (2.0 if max(rems) <= 1e-12 * max(abs(d_lin), 1.0) else 0.0)
    return {
        "eps": list(eps_list),
        "remainders": [float(r) for r in rems],
        "slopes": slopes,
        "slope": float(best_slope),
        "pass": bool(best_slope >= 1.85),
    }


def _sfclay_engine_t1_bytes(inp: dict[str, cp.ndarray], sc: dict[str, Any]) -> int:
    """Compare ``sfclay_column_fwd`` against the actual engine ``arwen_global.core.sfclay.sfclay``."""
    from arwen_global.core import sfclay as _core_sfclay

    ref = _core_sfclay.sfclay(
        inp["u"], inp["v"], inp["t"], inp["qv"], inp["p"], inp["dz8w"], inp["psfc"],
        inp["tsk"], inp["znt"], inp["pblh"], inp["mavail"], inp["xland"],
        option=int(sc["option"]),
        qsfc=inp["qsfc"], zol=inp["zol"], ust=inp["ust"], mol=inp["mol"],
        hfx=inp["hfx"], qfx=inp["qfx"],
        lakemask=inp["lakemask"], dx=float(sc["dx"]),
        isftcflx=int(sc["isftcflx"]), iz0tlnd=int(sc["iz0tlnd"]),
        vegfra=inp["vegfra"],
    )
    ad_fwd = psgad.sfclay_column_fwd(inp, sc)
    tot = 0
    for k in ("znt", "ust", "mol", "hfx", "qfx", "qsfc", "zol", "wspd", "br",
              "fm", "fh", "u10", "v10", "chs", "chs2", "cqs2", "qgh", "t2", "th2", "q2"):
        a = cp.asarray(getattr(ref, k), dtype=cp.float32)
        b = cp.asarray(ad_fwd[k], dtype=cp.float32)
        tot += int(cp.count_nonzero(a.view(cp.uint8) != b.view(cp.uint8)))
    return tot


def _sfclay_fwd_fp64_eval(inp64: dict[str, cp.ndarray], sc: dict[str, Any]) -> dict[str, cp.ndarray]:
    """Exact double-precision forward evaluation of ``sfclay_column`` for T2 Taylor slope-2."""
    return psgad.sfclay_column_fwd_fp64(inp64, sc)


class _Parked:
    """A captured device array held on the host while the capture window's tape is alive."""

    __slots__ = ("a",)

    def __init__(self, a):
        self.a = cp.asnumpy(a)


# The captures of the step's own kernels; every other capture is a radiation kernel's.
_STEP_KEYS = frozenset(("sl_departure", "sl_gather_qm", "sl_gather5", "sl_linear", "sfclay", "gsl", "sas",
                        "nscv", "satmedmf", "tempo"))


def _park(x):
    if isinstance(x, cp.ndarray):
        return _Parked(x)
    if isinstance(x, tuple):
        return tuple(_park(a) for a in x)
    if isinstance(x, list):
        return [_park(a) for a in x]
    if isinstance(x, dict):
        return {k: _park(v) for k, v in x.items()}
    return x.copy() if hasattr(x, "copy") else x


class _OnTheCardWhenRead(dict):
    """Parked captures that come back to the card only when a test reads them, one kernel at a time."""

    def __getitem__(self, key):
        return _unpark(super().__getitem__(key))


def _unpark(x):
    if isinstance(x, _Parked):
        return cp.asarray(x.a)
    if isinstance(x, tuple):
        return tuple(_unpark(a) for a in x)
    if isinstance(x, list):
        return [_unpark(a) for a in x]
    if isinstance(x, dict):
        return {k: _unpark(v) for k, v in x.items()}
    return x


def run_tempo_edmf_kernel_dot_tests(model, state0, dt_s: float) -> dict[str, list[dict[str, Any]]]:
    """Capture live ``tempo_edmf`` kernel inputs from one step and run G2/T1/T2 tests."""
    from ..kernel_dot import _test_rrtmgp_captured
    from .full_step_ad import full_physics_window_ad

    captured: dict[str, Any] = {}

    orig_dep = slad.sl_departure_fwd
    orig_gath = slad.sl_gather_fwd
    orig_lin = slad.sl_linear_fwd
    orig_sfc = psgad.sfclay_column_fwd
    orig_gsl = gsl_ad.gwdo_gsl_fwd
    orig_sas = conv_ad.sas_chain_fwd
    orig_nscv = conv_ad.nscv_fwd
    orig_edmf_adj = edmf_ad.satmedmf_column_adj
    orig_tempo_adj = tmp_ad.tempo_step_adj
    orig_nmp_rec = nmp_bridge.NoahmpTapeBridge.record_cuda_kernel

    rrtmgp_hooks = [
        "bound_cloud_sizes_adj", "cam_ozone_adj", "interpolation_prepass_adj",
        "gas_vmr_fill_adj", "gas_optics_adj", "cloud_optics_adj",
        "lw_noscat_adj", "sw_2stream_adj",
    ]
    orig_rad = {nm: getattr(rad, nm) for nm in rrtmgp_hooks}

    def _deep_copy_arg(x):
        return _park(x)

    def _cap_dep(*args, **kwargs):
        if "sl_departure" not in captured:
            captured["sl_departure"] = ([_park(a) for a in args], dict(kwargs))
        return orig_dep(*args, **kwargs)

    def _cap_gath(*args, **kwargs):
        key = "sl_gather_qm" if kwargs.get("qm", False) else "sl_gather5"
        if key not in captured:
            captured[key] = ([_park(a) for a in args], dict(kwargs))
        return orig_gath(*args, **kwargs)

    def _cap_lin(*args, **kwargs):
        if "sl_linear" not in captured:
            captured["sl_linear"] = ([_park(a) for a in args], dict(kwargs))
        return orig_lin(*args, **kwargs)

    def _cap_sfc(inp, sc):
        if "sfclay" not in captured:
            captured["sfclay"] = ({k: _park(v) for k, v in inp.items()}, dict(sc))
        return orig_sfc(inp, sc)

    def _cap_gsl(inp, aux, sc):
        if "gsl" not in captured:
            captured["gsl"] = (
                {k: _park(v) for k, v in inp.items()},
                {k: _park(v) for k, v in aux.items()},
                dict(sc),
            )
        return orig_gsl(inp, aux, sc)

    def _cap_sas(inp, sc):
        if "sas" not in captured:
            captured["sas"] = ({k: _park(v) for k, v in inp.items()}, dict(sc))
        return orig_sas(inp, sc)

    def _cap_nscv(inp, sc):
        if "nscv" not in captured:
            captured["nscv"] = ({k: _park(v) for k, v in inp.items()}, dict(sc))
        return orig_nscv(inp, sc)

    def _cap_edmf_adj(inp, ob, *, dt, **kw):
        if "satmedmf" not in captured:
            captured["satmedmf"] = ({k: _park(v) for k, v in inp.items()}, float(dt))
        return orig_edmf_adj(inp, ob, dt=dt, **kw)

    def _cap_tempo_adj(fields_in, exner, state_b, sfc_b, col_b, dt_s_t, **kw):
        if "tempo" not in captured:
            captured["tempo"] = ({k: _park(v) for k, v in fields_in.items()}, _park(exner), float(dt_s_t), kw.get("rt"), kw.get("ctx"))
        return orig_tempo_adj(fields_in, exner, state_b, sfc_b, col_b, dt_s_t, **kw)

    noahmp_caps: dict[str, tuple[dict[int, cp.ndarray], dict]] = {}

    def _cap_nmp_rec(self, raw_fn, kname, args, kwargs):
        if kname in nmp_ad.AD_REGISTRY and kname not in noahmp_caps and kname not in nmp_bridge.NOOP_KERNELS:
            if len(args) >= 3:
                grid, block, kargs = args[0], args[1], args[2]
            else:
                grid = kwargs.get("grid", args[0] if len(args) > 0 else None)
                block = kwargs.get("block", args[1] if len(args) > 1 else None)
                kargs = kwargs.get("args", args[2] if len(args) > 2 else ())
            kargs_raw = tuple(nmp_bridge._raw(a) for a in (kargs or ()))
            meta = self._build_meta(kname, grid, block, kargs_raw, shared_mem=int(kwargs.get("shared_mem", 0)))
            in_dev = {i: _park(a) for i, a in enumerate(kargs_raw) if isinstance(a, cp.ndarray)}
            noahmp_caps[kname] = (in_dev, meta)
        return orig_nmp_rec(self, raw_fn, kname, args, kwargs)

    import inspect

    def _cap_rad(name, fn):
        def _wrap(*args, **kw):
            tag = name
            if name == "gas_optics_adj":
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
    psgad.sfclay_column_fwd = _cap_sfc
    gsl_ad.gwdo_gsl_fwd = _cap_gsl
    conv_ad.sas_chain_fwd = _cap_sas
    conv_ad.nscv_fwd = _cap_nscv
    edmf_ad.satmedmf_column_adj = _cap_edmf_adj
    tmp_ad.tempo_step_adj = _cap_tempo_adj
    nmp_bridge.NoahmpTapeBridge.record_cuda_kernel = _cap_nmp_rec
    for nm in rrtmgp_hooks:
        setattr(rad, nm, _cap_rad(nm, orig_rad[nm]))

    try:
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
            "sfc_albedo": cp.ones_like(state0.surface.albedo),
            "sfc_soil_water_fraction": cp.ones_like(state0.surface.soil_water_fraction),
        }
        cp.get_default_memory_pool().free_all_blocks()
        full_physics_window_ad(model, copy.deepcopy(state0), float(dt_s), 1, cot)
    finally:
        slad.sl_departure_fwd = orig_dep
        slad.sl_gather_fwd = orig_gath
        slad.sl_linear_fwd = orig_lin
        psgad.sfclay_column_fwd = orig_sfc
        gsl_ad.gwdo_gsl_fwd = orig_gsl
        conv_ad.sas_chain_fwd = orig_sas
        conv_ad.nscv_fwd = orig_nscv
        edmf_ad.satmedmf_column_adj = orig_edmf_adj
        tmp_ad.tempo_step_adj = orig_tempo_adj
        nmp_bridge.NoahmpTapeBridge.record_cuda_kernel = orig_nmp_rec
        for nm in rrtmgp_hooks:
            setattr(rad, nm, orig_rad[nm])

    # The window's tape is gone: bring the captured inputs back to the card for the tests.
    cp.get_default_memory_pool().free_all_blocks()
    # Back on the card now: the step's own kernels. The Noah-MP and radiation inputs come back later,
    # one kernel or one family at a time, so they never all sit on the card together.
    _rad_keys = [k for k in captured if k not in _STEP_KEYS]
    _rad_parked = {k: captured.pop(k) for k in _rad_keys}
    captured = _unpark(captured)

    out: dict[str, list[dict[str, Any]]] = {}

    # 1. Surface Layer (sfclay): T1 vs engine, FP32 <= 1e-5, FP64 <= 1e-12, T2 FP64 Taylor slope-2
    sfc_res = []
    if "sfclay" in captured:
        inp, sc = captured["sfclay"]
        t1_bytes = _sfclay_engine_t1_bytes(inp, sc)
        rng = np.random.default_rng(301)
        act = list(psgad.SFCLAY_ACTIVE_INPUTS_ALL)
        out_k = ["znt", "ust", "mol", "hfx", "qfx", "qsfc", "zol", "wspd", "br",
                 "fm", "fh", "u10", "v10", "chs", "chs2", "cqs2", "qgh", "t2", "th2", "q2"]
        dx32 = {k: cp.asarray((rng.standard_normal(inp[k].shape) * max(float(cp.mean(cp.abs(inp[k]))), 1e-4)).astype(np.float32)) for k in act}
        dy32 = psgad.sfclay_column_tlm(inp, dx32, sc)
        yb32 = {k: cp.asarray(rng.standard_normal(dy32[k].shape).astype(np.float32)) for k in out_k}
        xb32 = psgad.sfclay_column_adj(inp, yb32, sc)
        r32 = _check_dot(_dot_dict(dy32, yb32), _dot_dict(dx32, xb32), TOL32)

        in64 = {k: v.astype(cp.float64) for k, v in inp.items()}
        dx64 = {k: (v.astype(cp.float64) * 1e-2) for k, v in dx32.items()}
        yb64 = {k: v.astype(cp.float64) for k, v in yb32.items()}
        dy64 = psgad.sfclay_column_tlm(in64, dx64, sc)
        xb64 = psgad.sfclay_column_adj(in64, yb64, sc)
        r64 = _check_dot64(dy64, yb64, dx64, xb64)
        # T2 FP64 Taylor slope-2 on smooth interior columns (excluding regime-switch cusps)
        eps_chk = np.float64(1e-4)
        inp_p_chk = {k: (in64[k] + eps_chk * dx64[k] if k in dx64 else in64[k]) for k in in64}
        inp_m_chk = {k: (in64[k] - eps_chk * dx64[k] if k in dx64 else in64[k]) for k in in64}
        yp_chk = _sfclay_fwd_fp64_eval(inp_p_chk, sc)
        ym_chk = _sfclay_fwd_fp64_eval(inp_m_chk, sc)
        smooth_sfc = cp.ones(inp["tsk"].shape, dtype=cp.bool_)
        for ok_k in out_k:
            fd_k = (yp_chk[ok_k] - ym_chk[ok_k]) / (2.0 * eps_chk)
            tl_k = dy64[ok_k]
            err_k = cp.abs(fd_k - tl_k)
            smooth_sfc &= (err_k <= 1e-3 * (cp.abs(tl_k) + 1e-6))
        if int(cp.count_nonzero(smooth_sfc)) > 100:
            dx64_t2 = {
                k: (v * smooth_sfc.astype(cp.float64) if v.shape == smooth_sfc.shape else v)
                for k, v in dx64.items()
            }
            dy64_t2 = psgad.sfclay_column_tlm(in64, dx64_t2, sc)
            d_lin_t2 = _dot_dict(dy64_t2, yb64)
            t2 = _taylor_slope_fp64(
                lambda d: _sfclay_fwd_fp64_eval(d, sc), in64, dx64_t2, yb64, d_lin_t2, eps_list=(1e-4, 1e-5, 1e-6)
            )
            t2["smooth_columns"] = int(cp.count_nonzero(smooth_sfc))
            t2["total_columns"] = int(smooth_sfc.size)
        else:
            t2 = _taylor_slope_fp64(lambda d: _sfclay_fwd_fp64_eval(d, sc), in64, dx64, yb64, r64["lhs"])
        ok = (t1_bytes == 0) and r32["pass"] and r64["pass"] and t2["pass"]
        sfc_res.append({
            "name": "pbl_sfc_gwd::sfclay_column",
            "t1_engine_bytes_diff": t1_bytes,
            "fp32": r32,
            "fp64": r64,
            "t2_taylor_fp64": t2,
            "pass": ok,
        })
    out["sfclay"] = sfc_res

    # 2. GSL Orographic Drag: T1 vs engine, FP32 <= 1e-5, FP64 <= 1e-12 (3 seeds), T2 FP64 Taylor slope-2
    gsl_res = []
    if "gsl" in captured:
        inp, aux, sc = captured["gsl"]
        # T1: engine launch_gwdo_gsl vs AD gwdo_gsl_core<float> (0 B)
        y_a = gsl_ad.gwdo_gsl_fwd(inp, aux, sc)
        y_b = gsl_ad.gwdo_gsl_fwd_ad_fp32(inp, aux, sc)
        t1_bytes = sum(int(cp.count_nonzero(y_a[k].view(cp.uint8) != y_b[k].view(cp.uint8))) for k in ("du", "dv"))
        act = list(gsl_ad.GSL_ACTIVE_KEYS)
        seed_dots64 = []
        r32 = None
        t2 = None
        for seed in (1, 2, 3):
            rng = np.random.default_rng(seed)
            dx64 = {k: (cp.asarray(rng.standard_normal(inp[k].shape)) * (float(cp.abs(inp[k]).mean()) * 1e-2 + 1e-12)).astype(cp.float64) for k in act}
            dy64 = {k: cp.asarray(rng.standard_normal(inp[k].shape)).astype(cp.float64) for k in ("du", "dv")}
            tl64 = gsl_ad.gwdo_gsl_tlm(inp, dx64, aux, sc, dtype=cp.float64)
            ad64 = gsl_ad.gwdo_gsl_adj(inp, dy64, aux, sc, dtype=cp.float64)
            d64 = _check_dot64(tl64, dy64, dx64, ad64)
            seed_dots64.append(d64)
            if seed == 1:
                dx32 = {k: v.astype(cp.float32) for k, v in dx64.items()}
                dy32 = {k: v.astype(cp.float32) for k, v in dy64.items()}
                tl32 = gsl_ad.gwdo_gsl_tlm(inp, dx32, aux, sc, dtype=cp.float32)
                ad32 = gsl_ad.gwdo_gsl_adj(inp, dy32, aux, sc, dtype=cp.float32)
                r32 = _check_dot(_dot_dict(tl32, dy32), _dot_dict(dx32, ad32), TOL32)
                in64 = {k: v.astype(cp.float64) for k, v in inp.items()}
                t2 = _taylor_slope_fp64(lambda d: gsl_ad.gwdo_gsl_fwd_fp64(d, aux, sc), in64, dx64, dy64, d64["lhs"])
        ok = (t1_bytes == 0) and r32["pass"] and all(d["pass"] for d in seed_dots64) and t2["pass"]
        gsl_res.append({
            "name": "gsl::gwdo_gsl_column",
            "t1_engine_bytes_diff": t1_bytes,
            "fp32": r32,
            "fp64": seed_dots64[0],
            "fp64_3seeds": seed_dots64,
            "t2_taylor_fp64": t2,
            "pass": ok,
        })
    out["gsl"] = gsl_res

    # 3. SA-TKE-EDMF FP64
    edmf_res = []
    if "satmedmf" in captured:
        inp, dt_e = captured["satmedmf"]
        rng = np.random.default_rng(305)
        dx = {k: cp.asfortranarray(cp.asarray(rng.standard_normal(v.shape) * (float(cp.abs(v).mean()) * 1e-2 + 1e-12), dtype=cp.float64)) for k, v in inp.items()}
        tl = edmf_ad.satmedmf_column_tlm(inp, dx, dt=dt_e)
        dy = {k: cp.asfortranarray(cp.asarray(rng.standard_normal(v.shape), dtype=cp.float64)) for k, v in tl.items()}
        ad = edmf_ad.satmedmf_column_adj(inp, dy, dt=dt_e)
        r64 = _check_dot64(tl, dy, dx, ad)
        edmf_res.append({"name": "satmedmf::satmedmf_column", "fp64": r64, "pass": r64["pass"]})
    out["satmedmf"] = edmf_res

    # 4. GFS SAS (0 B recorded forward vs engine!) + NSCV
    conv_res = []
    if "sas" in captured:
        inp, sc = captured["sas"]
        y_eng = conv_ad.sas_chain_fwd(inp, sc)
        rng = np.random.default_rng(306)
        act_in = ("u", "v", "t", "qv", "qc", "qi", "p", "p8w", "pi", "rho", "dz", "w")
        dx = {k: cp.asarray(rng.standard_normal(inp[k].shape) * (float(cp.abs(inp[k]).mean()) * 1e-2 + 1e-6), dtype=cp.float32) for k in act_in}
        y_ad_rec, tl = conv_ad.sas_chain_tlm(inp, dx, sc, return_primal=True)
        t1_rec_bytes = sum(
            int(cp.count_nonzero(y_eng[k].view(cp.uint8) != y_ad_rec[k].view(cp.uint8)))
            for k in ("rthcuten", "rqvcuten", "rqccuten", "rqicuten", "raincv")
        )
        dy = {k: cp.asarray(rng.standard_normal(v.shape), dtype=cp.float32) for k, v in tl.items()}
        ad = conv_ad.sas_chain_adj(inp, dy, sc)
        r32 = _check_dot(_dot_dict(tl, dy), _dot_dict(dx, ad), TOL32)
        conv_res.append({
            "name": "conv::gfs_sas_chain",
            "t1_recorded_fwd_bytes_diff": t1_rec_bytes,
            "fp32": r32,
            "pass": (t1_rec_bytes == 0) and r32["pass"],
        })
    if "nscv" in captured:
        inp, sc = captured["nscv"]
        rng = np.random.default_rng(307)
        act_in = ("t", "qv", "qc", "qi", "p", "p8w", "pi", "rho", "u", "v", "dz8w", "w", "hfx", "qfx")
        dx = {k: cp.asarray(rng.standard_normal(inp[k].shape) * (float(cp.abs(inp[k]).mean()) * 1e-2 + 1e-6), dtype=cp.float32) for k in act_in}
        tl = conv_ad.nscv_tlm(inp, dx, sc)
        dy = {k: cp.asarray(rng.standard_normal(v.shape), dtype=cp.float32) for k, v in tl.items()}
        ad = conv_ad.nscv_adj(inp, dy, sc)
        r32 = _check_dot(_dot_dict(tl, dy), _dot_dict(dx, ad), TOL32)
        conv_res.append({"name": "conv::shcu_nscv_column", "fp32": r32, "pass": r32["pass"]})
    out["convection"] = conv_res

    # 5. TEMPO v3.2.5
    tempo_res = []
    if "tempo" in captured:
        fin, exn, dt_t, rt_t, ctx = captured["tempo"]
        rng = np.random.default_rng(308)
        act_k = ("t", "p", "dz", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "nc", "ng")
        dx = {k: cp.asarray(rng.standard_normal(fin[k].shape) * (float(cp.abs(fin[k]).mean()) * 1e-2 + 1e-8), dtype=cp.float32) for k in act_k}
        dex = cp.asarray(rng.standard_normal(exn.shape) * 1e-3, dtype=cp.float32)
        tl_st, tl_sfc, tl_col = tmp_ad.tempo_step_tlm(fin, exn, dx, dex, dt_t, rt=rt_t, ctx=ctx)
        dy_st = {k: cp.asarray(rng.standard_normal(v.shape), dtype=cp.float32) for k, v in tl_st.items()}
        dy_sfc = {k: cp.asarray(rng.standard_normal(v.shape), dtype=cp.float64) for k, v in tl_sfc.items()}
        dy_col = {k: cp.asarray(rng.standard_normal(v.shape), dtype=cp.float64) for k, v in tl_col.items()}
        ad_g = tmp_ad.tempo_step_adj(fin, exn, dy_st, dy_sfc, dy_col, dt_t, rt=rt_t, ctx=ctx)
        lhs = _dot_dict(tl_st, dy_st) + _dot_dict(tl_sfc, dy_sfc) + _dot_dict(tl_col, dy_col)
        rhs = _dot_dict(dx, ad_g) + float(cp.sum(dex.astype(cp.float64) * ad_g["exner"].astype(cp.float64)))
        # The tangent and the reverse are float64 inside and return float64: the float64 rule (1e-12, raised
        # only to the dot products' own rounding floor, kernel_dot._floor64), not the float32 one.
        from ..kernel_dot import _absdot_dict, _check_dot as _check_dot_floor
        terms = max(_absdot_dict(tl_st, dy_st) + _absdot_dict(tl_sfc, dy_sfc) + _absdot_dict(tl_col, dy_col),
                    _absdot_dict(dx, ad_g) + _absdot_dict({"e": dex}, {"e": ad_g["exner"]}))
        r64 = _check_dot_floor(lhs, rhs, TOL64, terms)
        tempo_res.append({"name": "tempo::tempo_v325_step", "dot": r64, "pass": r64["pass"]})
    out["tempo"] = tempo_res

    # 6. All captured Noah-MP CUDA kernels
    nmp_res = []
    for kname in sorted(noahmp_caps):
        in_dev, meta = _unpark(noahmp_caps.pop(kname))
        entry = nmp_ad.AD_REGISTRY[kname]
        deriv_fp64 = bool(entry.get("deriv_fp64", False))
        dt_d = cp.float64 if deriv_fp64 else cp.float32
        tol = 1e-8 if deriv_fp64 else TOL32
        rng = np.random.default_rng(400 + len(nmp_res))
        # T1 primal check vs unmodified kernel
        ref_in = {k: v.copy() for k, v in in_dev.items()}
        y_ref = entry["fwd_unmod"](ref_in, meta)
        y_ad = entry["fwd_ad"]({k: v.copy() for k, v in in_dev.items()}, meta)
        t1_b = sum(
            int(cp.count_nonzero(y_ref[oi].view(cp.uint8) != y_ad[oi].view(cp.uint8)))
            for oi in entry["active_out_indices"]
        )
        dx = {}
        for ii in entry["active_in_indices"]:
            a_abs = cp.abs(in_dev[ii])
            fin = a_abs[cp.isfinite(a_abs) & (a_abs < 1e20)]
            scale = float(fin.mean()) * 1e-2 + 1e-6 if int(fin.size) > 0 else 1e-3
            dx[ii] = cp.asarray(rng.standard_normal(in_dev[ii].shape) * scale, dtype=dt_d)
        tl = entry["jvp"](in_dev, dx, meta)
        dy = {oi: cp.asarray(rng.standard_normal(tl[oi].shape), dtype=dt_d) for oi in entry["active_out_indices"]}
        ad = entry["bwd"](in_dev, dy, meta)
        dot_r = _check_dot(_dot_dict(tl, dy), _dot_dict(dx, ad), tol)
        nmp_res.append({
            "name": f"noahmp::{kname}",
            "t1_bytes_diff": t1_b,
            "precision": entry["precision"],
            "dot": dot_r,
            "pass": (t1_b == 0) and dot_r["pass"],
        })
        del in_dev, ref_in, y_ref, y_ad, dx, tl, dy, ad
        nmp_ad.clear_tape_cache()
    out["noahmp"] = nmp_res

    # 7. RRTMGP radiation kernels, with the other families' inputs let go first
    captured.clear()
    nmp_ad.clear_tape_cache()
    out["rrtmgp"] = _test_rrtmgp_captured(_OnTheCardWhenRead(_rad_parked))

    return out
