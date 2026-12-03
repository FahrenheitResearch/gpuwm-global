"""The tempo_edmf adjoint's derivatives follow the engine they ship with (gpuwm 3.0.8).

TEMPO: gpuwm 3.0.8 closes TEMPO's depletion limiters (the rain-snow and rain-ice collections are scaled whole, a
sedimentation substep moves at most what a level holds, the lowest level's outflow always reaches the ground) and
passes the arrays of a flag that is off as absent.  The derivative kernels (``ad/kernels/tempo_edmf/tempo325_*.cu``)
are written copies of the engine's TEMPO, so they carry the same scheme, read the engine's per-call context
(``TempoCtx``) member for member, and are pinned to the 3.0.8 sources by sha256.  The card half of these checks
is ``test_ad_tempo_edmf_followups_gpu.py``.
"""
from __future__ import annotations

import re
import types
from pathlib import Path

import pytest

import arwen_global

KERNELS = Path(arwen_global.__file__).resolve().parent / "ad" / "kernels" / "tempo_edmf"


def _engine_tempo():
    tr = pytest.importorskip("gpuwm.core.tempo_runtime")
    if not hasattr(tr, "rain_snow_limiter"):
        pytest.skip("the installed engine's TEMPO predates gpuwm 3.0.8 (no closed collection limiters)")
    return tr


def test_the_tempo_derivative_is_pinned_to_the_installed_engines_tempo():
    _engine_tempo()
    from arwen_global.ad.ops import tempo_ad

    tempo_ad.check_tempo_engine_pins()


def test_the_derivatives_tempo_context_is_the_engines_member_for_member():
    """The kernels take ``TempoCtx`` by value: a member the engine's context has and the derivative's struct
    lacks shifts nothing visible, but the derivative never reads it (3.0.8's limiter flag was such a member)."""
    tr = _engine_tempo()
    text = (KERNELS / "tempo325_common_ad.cuh").read_text(encoding="utf-8")
    body = re.search(r"struct TempoCtx \{(.*?)\};", text, re.S).group(1)
    members = re.findall(r"^\s*(float|int)\s+(\w+);", body, re.M)
    engine = tr.ctx_dtype("v3.2.5", True)
    assert [n for _, n in members] == list(engine.names)
    assert [{"float": "<f4", "int": "<i4"}[t] for t, _ in members] == [engine[n].str for n in engine.names]


def test_the_derivatives_context_runs_the_limiter_the_engines_step_runs(monkeypatch):
    tr = _engine_tempo()
    from arwen_global.ad.ops import tempo_ad

    rt = types.SimpleNamespace(ctx_dtype=tr.ctx_dtype("v3.2.5", True))
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    cfg = tempo_ad.suite_tempo_config()
    ctx = tempo_ad.build_tempo_ctx(dt=150.0, cfg=cfg, rt=rt)
    assert int(ctx["rain_snow_closed_flag"][0]) == tr._CLOSED_FLAG[tr.rain_snow_limiter(cfg.rain_snow_limiter)] == 1
    for name, flag in (("upstream", 0), ("closed-reclosure", 2)):
        ctx = tempo_ad.build_tempo_ctx(dt=150.0, cfg=types.SimpleNamespace(**{**vars(cfg), "rain_snow_limiter": name}),
                                       rt=rt)
        assert int(ctx["rain_snow_closed_flag"][0]) == flag


def test_the_derivative_body_carries_the_engines_closed_limiter_lines():
    """Each 3.0.8 line of the closed limiters, as the binary32 transform writes it, is in the derivative body
    (a scheme change the copy missed would differentiate the old scheme)."""
    body = (KERNELS / "tempo325_body_ad.cuh").read_text(encoding="utf-8")
    for line in ("rcs_scale = tempo_cap_scale(rcs_scale, T.prr_rcs[k], -rr[k] * C.global_inverse_dt);",
                 "sed_r[k] = tmin(sed_r[k], xr[k] * dz1d[k] * (float)steps * C.global_inverse_dt);",
                 "if (C.rain_snow_closed_flag || xr[1] > PS(low_limit_mass_for_precip)) {",
                 "if (C.rain_snow_closed_flag) W.rain_precip = W.rain_precip + W.cloud_precip;",
                 "tempo_scale_rain_ice(T, k, ratio);", "tempo_scale_rain_snow(T, k, ratio);",
                 "if ((C.rain_snow_closed_flag ? qpi[k] < 0.0f : qpi[k] > 0.0f) || qmi[k] < 0.0f) {",
                 "semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f;"):
        assert line in body, line
    for name in ("tempo325_tl.cu", "tempo325_ad.cu"):
        src = (KERNELS / name).read_text(encoding="utf-8")
        assert src.count("c.aerosolaware_flag ?") == 3 and src.count("c.hailaware_flag ?") == 2, name
