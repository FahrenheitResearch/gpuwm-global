"""The adjoint (arwen_global.ad) on a host with no card.

THE BREAKAGES THESE PREVENT.
- An engine kernel edited without its derivative: the committed generated
  derivatives and the hand transcriptions are pinned to the sha256 of the
  engine files they come from, so the edit fails here, not as a wrong
  gradient in a user's run.
- A forecast that loads derivative code: the CLI and the forecast doors must
  not import it, and the launch-observer slot must be empty by default.
- The engine's internal names the adjoint reads disappearing in a refactor.
- A door that accepts a physics suite it does not differentiate.

This module must not spell a CuPy import: the suite's collection hook marks a
module that does as a device module, and `-m "not gpu"` (every CPU tier)
would then skip all of it.  The two checks that need CuPy importable (the
derivative regeneration and the operation tape) are in
tests/test_ad_generated.py.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

import arwen_global

PKG = Path(arwen_global.__file__).resolve().parent


def test_the_observer_slot_is_empty_and_restored():
    from arwen_global.core import launch_observer as lo

    assert lo.current() is None
    handle = object()
    assert lo.observe("noah", "noah_column", handle) is handle
    seen = []

    def watcher(module, func, h):
        seen.append((module, func))
        return ("wrapped", h)

    with pytest.raises(RuntimeError):
        with lo.attached(watcher):
            assert lo.observe("morrison", "k", handle) == ("wrapped", handle)
            raise RuntimeError("inside")
    assert lo.current() is None
    assert seen == [("morrison", "k")]
    with pytest.raises(TypeError):
        with lo.attached("not callable"):
            pass


def test_every_loader_consults_the_slot():
    kernels = (PKG / "core" / "kernels" / "__init__.py").read_text(encoding="utf-8")
    assert "return _observe(name, func, _get_kernel_cached(name, func))" in kernels
    assert "return _observe(name, func, _get_kernel_int_defines_cached(name, func, defines))" in kernels
    rrtmgp = (PKG / "core" / "rrtmgp.py").read_text(encoding="utf-8")
    assert '_observe_launch("rrtmgp_bound_cloud_sizes", "arwen_bound_cloud_sizes", kernel)' in rrtmgp
    assert '_observe_launch("rrtmgp_cam_ozone", "cam_ozone",' in rrtmgp
    nt = (PKG / "core" / "ntiedtke.py").read_text(encoding="utf-8")
    assert 'fn = _observe_launch("ntiedtke", kernel_name, fn)' in nt


def test_the_kernel_getters_keep_their_cache_handles():
    from arwen_global.core import kernels

    for fn in (kernels.get_kernel, kernels.get_kernel_int_defines):
        assert callable(fn.cache_clear) and callable(fn.cache_info)


def test_the_cli_and_forecast_doors_do_not_load_derivative_code():
    code = ("import sys\nfrom arwen_global.cli import build_parser\nbuild_parser()\n"
            "import arwen_global.runner, arwen_global.dynamics\n"
            "bad = [m for m in sys.modules if m.startswith('arwen_global.ad.') and m not in "
            "('arwen_global.ad.cli',)]\nprint(bad)\nraise SystemExit(1 if bad else 0)\n")
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_the_doors_are_on_the_parser():
    from arwen_global.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["adjoint-test", "--config", "arwen_global_adjoint_t42_l40", "--steps", "6"])
    assert args.command == "adjoint-test" and args.steps == 6 and args.config.name.endswith(".toml")
    args = parser.parse_args(["sensitivity", "--config", "arwen_global_adjoint_t42_l40", "--steps", "6",
                              "--response", "sfc_temperature_k:-35,-20,115,150", "--out", "g.npz"])
    assert args.response.startswith("sfc_temperature_k")


def test_the_transcriptions_match_the_engine_files_they_were_written_from():
    from arwen_global.ad import transcribed

    assert transcribed.changed() == {}


def test_a_changed_engine_file_refuses_the_transcribed_adjoint(monkeypatch):
    from arwen_global.ad import transcribed

    monkeypatch.setitem(transcribed.PINS, "core/kernels/ysu.cu", "0" * 64)
    with pytest.raises(transcribed.StaleTranscription, match="core/kernels/ysu.cu"):
        transcribed.check()


def _generated_headers():
    gen = PKG / "ad" / "kernels" / "generated"
    files = sorted(gen.glob("*.cu"))
    assert len(files) == 30, [f.name for f in files]   # 4 Morrison, 5 Noah, 21 New Tiedtke
    for f in files:
        head = f.read_text(encoding="utf-8").splitlines()[:8]
        pins = [ln[3:].split(" ") for ln in head if ln.startswith(("// forward ", "// header "))]
        yield f, pins


def test_the_committed_derivatives_name_the_engine_files_they_were_generated_from():
    for f, pins in _generated_headers():
        assert pins, f.name
        for _kind, rel, _sha, digest in pins:
            path = PKG / rel
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, (f.name, rel)


def test_the_engine_names_the_adjoint_reads_still_exist():
    names = ["_bucket", "_land_step", "_radiation_step", "_droplet_number_plane", "_xland", "_cumulus",
             "_cumulus_dx_column", "_b_lower", "_b_upper", "_sponge_levels", "_target_mass_pa",
             "_target_total_water_kg_m2", "_analysis", "_basis", "_batched_contract", "_contraction_scope",
             "_coslat", "_derivative_basis", "_laplacian_eigen", "_zonal_wavenumber", "_rotation_weight",
             "_shear_weight", "_wave_operator", "_interface_temperatures", "_BOUND_SIZES_KERNELS",
             "_BOUND_SIZES_SOURCE", "_cache_device_key", "_modules", "_module", "_native_cfg", "_runtime",
             "_frozen_columns", "_lake_columns", "_ice_moisture_availability",
             "_frozen_count", "_partial_count", "_partial", "_lake_count",
             "snapshot_forcing", "snapshot_momentum",
             "_CP", "_EP_1", "_G", "_PI", "_R_D"]
    text = "\n".join(p.read_text(encoding="utf-8") for p in PKG.rglob("*.py")
                     if "ad" not in p.relative_to(PKG).parts[:1])
    missing = [n for n in names
               if not re.search(rf"(def {re.escape(n)}\b|self\.{re.escape(n)}\s*[:=]|^\s*{re.escape(n)}\s*[:=])",
                                text, flags=re.M)]
    assert missing == []


def test_a_suite_outside_the_differentiated_one_is_refused_by_name():
    from arwen_global.ad._state import Unsupported, check_supported
    from arwen_global.config import load_config
    from arwen_global.configs_dir import resolve_config

    check_supported(load_config(resolve_config("arwen_global_adjoint_t42_l40")))
    other = load_config(resolve_config("arwen_global_gdas_t63_native_sl_si_24h"))
    with pytest.raises(Unsupported, match="orographic_drag|cumulus|nonorographic_gwd"):
        check_supported(other)


@pytest.mark.parametrize("key, value", [("shallow_cumulus", "nscv"), ("shallow_cumulus", "NSCV"),
                                        ("suite", "tempo_edmf")])
def test_a_scheme_added_to_the_differentiated_suite_is_refused_by_name(key, value):
    """The adjoint's suite with the NSCV shallow convection (or a named suite) on top of it would be
    recorded without that scheme: every member the check names is at its covered value."""
    import dataclasses

    from arwen_global.ad._state import Unsupported, check_supported
    from arwen_global.config import load_config
    from arwen_global.configs_dir import resolve_config

    from dataclasses import replace

    base = load_config(resolve_config("arwen_global_adjoint_t42_l40"))
    options = dict(base.native_adapter_options)
    # Shallow cumulus on the default suite is still refused by name.
    with pytest.raises(Unsupported, match="shallow_cumulus = 'nscv'"):
        check_supported(replace(base, native_adapter_options={**options, "shallow_cumulus": "nscv"}))
    # Unknown named suites are refused by name.
    with pytest.raises(Unsupported, match="suite = 'unknown_suite'"):
        check_supported(replace(base, native_adapter_options={**options, "suite": "unknown_suite"}))
    # Conflicting member overrides on suite = 'tempo_edmf' are refused by name.
    with pytest.raises(Unsupported, match="conflicts with tempo_edmf"):
        check_supported(replace(base, native_adapter_options={**options, "suite": "tempo_edmf"}))
    # The tempo_edmf suite config itself is admitted now that its adjoint ships.
    suite = load_config(resolve_config("arwen_global_gdas_t127_tempo_edmf_24h"))
    check_supported(suite)


class _Model:
    """Only what Adjoint.gradient touches on the model: the semi-Lagrangian history slot."""

    def __init__(self, held):
        self._trajectory = held

    def trajectory_held(self):
        return self._trajectory

    def set_trajectory_state(self, trajectory):
        self._trajectory = trajectory


def _fake_window(monkeypatch, seen, *, fail=False):
    import sys
    import types

    from arwen_global.ad import _state as S

    def window(model, state, dt_s, steps, cotangents, *, ad_precision="float32", initial_trajectory=None, **_kw):
        seen.append({"dt_s": dt_s, "history_at_start": model.trajectory_held(),
                     "initial_trajectory": initial_trajectory})
        model.set_trajectory_state("the window's own second time level")
        if fail:
            raise RuntimeError("inside the window")
        return {}, {}, None

    fake = types.ModuleType("arwen_global.ad.ops.full_step_ad")
    fake.full_physics_window_ad = window
    monkeypatch.setitem(sys.modules, "arwen_global.ad.ops.full_step_ad", fake)
    monkeypatch.setattr(S, "clone_state", lambda st: st)
    monkeypatch.setattr(S, "check_supported", lambda cfg: None)


def test_the_window_steps_at_the_configs_dt_and_puts_the_models_history_back(monkeypatch):
    """A2 and A3 of the check of 25 Nov 2026: the documented call Adjoint(model, cfg).gradient(...)
    differentiated a 300 s step whatever the config said (the engine model carries no dt_s), and it
    cleared the history of a model the caller went on forecasting with (60 of 128 arrays differed
    one step later on the shipped case)."""
    import types

    from arwen_global.ad.api import Adjoint

    seen = []
    _fake_window(monkeypatch, seen)
    history = object()
    model = _Model(history)
    adj = Adjoint(model, types.SimpleNamespace(dt_s=600.0), allow_frozen=True)
    adj._window_gradient("state", 1, {})
    assert seen[-1] == {"dt_s": 600.0, "history_at_start": None,      # the window starts as a run starts
                        "initial_trajectory": None}
    assert model.trajectory_held() is history
    adj._window_gradient("state", 1, {}, dt_s=450.0)
    assert seen[-1]["dt_s"] == 450.0 and model.trajectory_held() is history
    # use_history: the window starts from the model's own second time level, which is put back after
    adj._window_gradient("state", 1, {}, dt_s=450.0, use_history=True)
    assert seen[-1]["initial_trajectory"] is history and seen[-1]["history_at_start"] is history
    assert model.trajectory_held() is history


def test_without_a_config_the_window_needs_its_dt_and_a_failed_window_still_puts_the_history_back(monkeypatch):
    from arwen_global.ad.api import Adjoint

    seen = []
    _fake_window(monkeypatch, seen)
    history = object()
    model = _Model(history)
    with pytest.raises(ValueError, match="time step is not known"):
        Adjoint(model, allow_frozen=True)._window_gradient("state", 1, {})
    assert seen == [] and model.trajectory_held() is history
    _fake_window(monkeypatch, seen, fail=True)
    with pytest.raises(RuntimeError, match="inside the window"):
        Adjoint(model, allow_frozen=True)._window_gradient("state", 1, {}, dt_s=300.0)
    assert model.trajectory_held() is history


def test_the_whole_model_gradient_opens_for_one_step_and_refuses_its_failing_part_by_name(monkeypatch):
    """26 Nov 2026: on GDAS 2026-11-08 at T127 L40 adjoint-test holds G1 and G4 and no G3 direction fails,
    so one step opens.  A cotangent on cloud water or rain (whose derivative with respect to the wind is
    right only for very small changes, after the New Tiedtke fix) and a window of more than one step (no
    real-start check yet) are refused by name before any window runs."""
    import types

    from arwen_global.ad import _state as S
    from arwen_global.ad.api import Adjoint, WholeModelGradientRefused, sensitivity

    seen = []
    _fake_window(monkeypatch, seen)
    adj = Adjoint(_Model(object()), types.SimpleNamespace(dt_s=600.0), allow_frozen=True)
    for steps, cot in ((6, {}), (1, {"atm_qc": None}), (1, {"atm_qr": None, "sfc_temperature_k": None})):
        with pytest.raises(WholeModelGradientRefused, match="whole-model gradient is refused"):
            adj.gradient("state", steps, cot)
    with pytest.raises(S.Unsupported, match="adjoint-test G3"):
        sensitivity("arwen_global_adjoint_t42_l40", 6, "sfc_temperature_k")
    assert seen == []          # refused before any window ran
    adj.gradient("state", 1, {"sfc_temperature_k": None})
    assert len(seen) == 1 and seen[0]["dt_s"] == 600.0


def test_the_sensitivity_door_refuses_with_its_reason_and_exit_2(capsys, tmp_path):
    import argparse

    from arwen_global.ad import cli

    parser = argparse.ArgumentParser()
    cli.add_sensitivity_arguments(parser)
    args = parser.parse_args(["--config", "arwen_global_adjoint_t42_l40", "--steps", "6", "--spinup", "36",
                              "--response", "sfc_temperature_k", "--out", str(tmp_path / "sens.npz")])
    rc = cli.sensitivity_main(args)
    err = capsys.readouterr().err
    assert rc == 2 and "is refused in gpuwm-global 0.5.0 and 0.5.1" in err, err
    assert not (tmp_path / "sens.npz").exists()


def test_the_tempo_edmf_gradient_door_is_refused_by_name_until_checked(monkeypatch):
    """The tempo_edmf derivatives are folded (adjoint-test runs them) but their door stays shut until the
    checks have run on a real T127 start: a gradient call on a tempo_edmf model is refused before any
    window runs."""
    import types

    from arwen_global.ad.api import Adjoint, WholeModelGradientRefused

    seen = []
    _fake_window(monkeypatch, seen)
    model = _Model(object())
    model.physics = types.SimpleNamespace(adapter=types.SimpleNamespace(options=types.SimpleNamespace(
        land_surface="noahmp", pbl="satmedmf_fp64", microphysics="tempo")))
    adj = Adjoint(model, types.SimpleNamespace(dt_s=300.0), allow_frozen=True)
    with pytest.raises(WholeModelGradientRefused, match="tempo_edmf"):
        adj.gradient("state", 1, {"sfc_temperature_k": None})
    assert seen == []
