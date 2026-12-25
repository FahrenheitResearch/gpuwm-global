"""The fast parts' switches: every part on unless set to 0, a part asked for
refused by name under strict numerics, the default parts on their earlier path
under strict numerics and behind an adjoint door, the two parts that hold card
memory given only to a run whose card holds them, and the receipt saying which
ran.

THE BREAKAGE THESE PREVENT.  A plain run must not leave a fast part off; a
default part must never run in the strict proof mode (whose whole claim is
the earlier words) or under an adjoint door (whose derivatives are of the
earlier step); a part set to 0 must take the earlier path; and a run must say
which parts it used where its numbers are read.  The parts' own effects are
measured on the card (test_arwen_global_turbo_cuda.py) and on a T255 run
(CHANGELOG 0.5.3).
"""
from __future__ import annotations

import pytest

from arwen_global import turbo


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for variable in (turbo.UMBRELLA, *(v for v, _ in turbo.PARTS.values())):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(turbo, "_EARLIER_PATH", False)
    monkeypatch.setattr(turbo, "_STEPPED_BACK", {})


def _strict(monkeypatch, strict: bool):
    from gpuwm import numerics

    monkeypatch.setattr(numerics, "mode", lambda: "strict" if strict else "fast")


def test_every_part_runs_with_nothing_set(monkeypatch):
    _strict(monkeypatch, False)
    assert turbo.DEFAULT_PARTS == tuple(turbo.PARTS)
    assert turbo.requested_parts() == ()
    assert tuple(p for p in turbo.PARTS if turbo.enabled(p)) == turbo.DEFAULT_PARTS
    assert turbo.default_parts_in_effect() == turbo.DEFAULT_PARTS
    assert turbo.earlier_path_parts() == ()
    turbo.refuse_under_strict()


@pytest.mark.parametrize("part", list(turbo.PARTS))
def test_a_default_part_set_to_0_takes_its_earlier_path(monkeypatch, part):
    _strict(monkeypatch, False)
    monkeypatch.setenv(turbo.PARTS[part][0], "0")
    assert not turbo.enabled(part)
    assert turbo.earlier_path_parts() == (part,)
    others = tuple(p for p in turbo.DEFAULT_PARTS if p != part)
    assert turbo.default_parts_in_effect() == others


def test_the_umbrella_at_0_takes_every_earlier_path(monkeypatch):
    _strict(monkeypatch, False)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO", "0")
    assert not any(turbo.enabled(part) for part in turbo.PARTS)
    assert turbo.earlier_path_parts() == turbo.DEFAULT_PARTS
    # A part asked for by its own variable still runs.
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_PHYSICS", "1")
    assert turbo.enabled("physics") and not turbo.enabled("positivity")


def test_strict_numerics_takes_every_earlier_path_unasked(monkeypatch):
    _strict(monkeypatch, True)
    turbo.refuse_under_strict()
    assert not any(turbo.enabled(part) for part in turbo.PARTS)
    assert turbo.earlier_path_parts() == turbo.DEFAULT_PARTS


def test_an_adjoint_door_takes_every_earlier_path_for_its_process(monkeypatch):
    from arwen_global.ad import api

    _strict(monkeypatch, False)
    assert turbo.enabled("physics")
    api._refuse_turbo("the adjoint")
    assert not any(turbo.enabled(part) for part in turbo.PARTS)
    assert turbo.earlier_path_parts() == turbo.DEFAULT_PARTS


def test_the_umbrella_turns_on_every_part_and_a_part_turns_on_itself(monkeypatch):
    _strict(monkeypatch, False)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO", "1")
    assert turbo.requested_parts() == tuple(turbo.PARTS)
    monkeypatch.delenv("ARWEN_GLOBAL_TURBO")
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_SPECTRAL", "1")
    assert turbo.requested_parts() == ("spectral",)
    assert turbo.enabled("spectral")
    record = turbo.receipt()
    assert record["parts"] == ["spectral"] and not record["umbrella"]
    assert record["variables"] == {"ARWEN_GLOBAL_TURBO_SPECTRAL": True}
    assert record["default_parts"] == [p for p in turbo.PARTS if p != "spectral"]
    assert record["earlier_path"] == []


@pytest.mark.parametrize("value", ["yes", "true", "on", "0", "2", ""])
def test_a_switch_is_on_only_when_set_to_1(monkeypatch, value):
    _strict(monkeypatch, False)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO", value)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_PHYSICS", value)
    assert turbo.requested_parts() == ()
    assert turbo.receipt()["parts"] == [] and not turbo.receipt()["umbrella"]
    # Set to anything else it is off, so the default parts take their earlier
    # path; empty is not set, so they run.
    assert turbo.default_parts_in_effect() == (() if value else turbo.DEFAULT_PARTS)


def test_every_part_has_its_own_documented_variable(repo_root):
    names = [variable for variable, _what in turbo.PARTS.values()]
    assert len(set(names)) == len(names)
    assert all(name.startswith("ARWEN_GLOBAL_TURBO_") for name in names)
    text = (repo_root / "docs" / "ARWEN_GLOBAL.md").read_text(encoding="utf-8")
    assert "ARWEN_GLOBAL_TURBO=1" in text
    for name in names:
        assert name in text, name


@pytest.mark.parametrize("variable", ["ARWEN_GLOBAL_TURBO",
                                      "ARWEN_GLOBAL_TURBO_PHYSICS"])
def test_strict_numerics_refuses_a_part_by_name(monkeypatch, variable):
    _strict(monkeypatch, True)
    monkeypatch.setenv(variable, "1")
    with pytest.raises(turbo.TurboRefused, match=variable):
        turbo.refuse_under_strict()
    with pytest.raises(turbo.TurboRefused, match="strict numerics"):
        turbo.enabled("physics")


def test_strict_numerics_with_nothing_asked_runs(monkeypatch):
    _strict(monkeypatch, True)
    turbo.refuse_under_strict()
    assert not turbo.enabled("physics")


def test_an_unknown_part_is_named():
    with pytest.raises(KeyError, match="no turbo part"):
        turbo.requested("warp_drive")


def test_the_run_refuses_a_part_under_strict_before_the_first_device_byte(
        monkeypatch, tmp_path):
    """runner.run reads the refusal before it places the rank or prices
    the run; nothing it is handed is read first."""
    from arwen_global import runner

    _strict(monkeypatch, True)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO", "1")
    monkeypatch.setattr(runner, "place_rank_for", lambda cfg: None)
    with pytest.raises(turbo.TurboRefused, match="ARWEN_GLOBAL_TURBO"):
        runner.run(object(), tmp_path)


def _smoke_run(tmp_path, name):
    """The moist T3 smoke (host backend) through runner.run: its result,
    receipt and last checkpoint's metadata."""
    import json
    from pathlib import Path

    from arwen_global.checkpoint import read_checkpoint
    from arwen_global.config import load_config
    from arwen_global.configs_dir import config_root
    from arwen_global import runner

    cfg = load_config(str(config_root() / "arwen_global_moist_smoke.toml"))
    result = runner.run(cfg, tmp_path / name)
    receipt = json.loads(Path(result["receipt_path"]).read_text(encoding="utf-8"))
    checkpoints = sorted((tmp_path / name).glob("arwen_global_step*.npz"))
    assert checkpoints
    metadata, _arrays = read_checkpoint(checkpoints[-1], expected_config_hash=cfg.config_hash)
    return cfg, result, receipt, checkpoints, metadata


def test_a_default_run_carries_no_turbo_mark_and_a_turbo_run_carries_one(
        monkeypatch, tmp_path):
    """Every receipt's ``turbo`` row says which parts ran: those asked for,
    the default parts in effect and those on their earlier path.  The
    checkpoints' ``turbo`` mark is written by a run that asked for a part
    and by no other, so a default run's checkpoint metadata is the one
    0.5.1 wrote.  A checkpoint a turbo run wrote reads back (a restart from
    it is allowed) and says so."""
    from arwen_global.checkpoint import read_checkpoint

    _strict(monkeypatch, False)
    cfg, result, receipt, plain, metadata = _smoke_run(tmp_path, "default")
    assert result["status"] == "pass"
    assert result["turbo"] == receipt["turbo"] == {
        "parts": [], "umbrella": False, "variables": {},
        "default_parts": list(turbo.DEFAULT_PARTS), "earlier_path": [], "stepped_back": {}}
    assert "turbo" not in metadata
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_LIPSCHITZ", "1")
    _cfg, result, receipt, marked, metadata = _smoke_run(tmp_path, "turbo")
    assert result["turbo"] == receipt["turbo"] == {
        "parts": ["lipschitz"], "umbrella": False,
        "variables": {"ARWEN_GLOBAL_TURBO_LIPSCHITZ": True},
        "default_parts": [p for p in turbo.PARTS if p != "lipschitz"],
        "earlier_path": [], "stepped_back": {}}
    assert metadata["turbo"] == {"parts": ["lipschitz"],
                                 "variables": ["ARWEN_GLOBAL_TURBO_LIPSCHITZ"]}
    # The host backend reaches no part, so the arrays are the default run's;
    # only the metadata carries the mark.
    monkeypatch.delenv("ARWEN_GLOBAL_TURBO_LIPSCHITZ")
    for a, b in zip(plain, marked):
        meta_a, arrays_a = read_checkpoint(a, expected_config_hash=cfg.config_hash)
        meta_b, arrays_b = read_checkpoint(b, expected_config_hash=cfg.config_hash)
        assert meta_b.pop("turbo")["parts"] == ["lipschitz"]
        assert meta_a["arrays"] == meta_b["arrays"]
        assert meta_a["self_sha256"] != meta_b["self_sha256"]


def test_a_checkpoint_with_a_malformed_turbo_mark_is_refused(monkeypatch, tmp_path):
    import hashlib
    import json

    import numpy as np

    from arwen_global.checkpoint import read_checkpoint

    _strict(monkeypatch, False)
    _cfg, _result, _receipt, checkpoints, _metadata = _smoke_run(tmp_path, "default")
    path = checkpoints[-1]
    with np.load(path, allow_pickle=False) as archive:
        values = {name: np.array(archive[name], copy=True) for name in archive.files}
    metadata = json.loads(str(values["__metadata__"].item()))
    metadata.pop("self_sha256")
    metadata["turbo"] = "physics"
    canonical = json.dumps(metadata, sort_keys=True, separators=(",", ":"),
                           allow_nan=False).encode()
    metadata["self_sha256"] = hashlib.sha256(canonical).hexdigest()
    values["__metadata__"] = np.asarray(json.dumps(metadata, sort_keys=True))
    with path.open("wb") as stream:
        np.savez_compressed(stream, **values)
    with pytest.raises(ValueError, match="turbo entry"):
        read_checkpoint(path)


@pytest.mark.parametrize("variable", ["ARWEN_GLOBAL_TURBO", "ARWEN_GLOBAL_TURBO_SPECTRAL"])
def test_the_adjoint_doors_refuse_a_part_by_name(monkeypatch, variable):
    """Every part changes the forward step and the derivatives are of the
    default step: the gradient door, the adjoint-test door and the
    sensitivity door refuse before they build anything."""
    import types

    from arwen_global.ad import api

    _strict(monkeypatch, False)
    monkeypatch.setenv(variable, "1")
    with pytest.raises(api.TurboRefusedForDerivatives, match=variable):
        api.Adjoint(types.SimpleNamespace(), types.SimpleNamespace(dt_s=600.0))
    built = []
    monkeypatch.setattr(api.S, "build", lambda *a, **k: built.append(a))
    with pytest.raises(api.TurboRefusedForDerivatives, match=variable):
        api.adjoint_test("arwen_global_adjoint_t42_l40", 1)
    with pytest.raises(api.TurboRefusedForDerivatives, match=variable):
        api._sensitivity_window("arwen_global_adjoint_t42_l40", 1, "sfc_temperature_k")
    assert built == []
    monkeypatch.delenv(variable)
    assert turbo.derivative_refusal("the adjoint") is None


class _Card:
    """``plan_run_memory`` for a card of ``free`` bytes: the forecast takes
    one band and nothing parked while its price fits, two bands above it."""

    def __init__(self, sizing, forecast: int):
        self.sizing, self.forecast, self.asked = sizing, forecast, []

    def __call__(self, cfg, free_bytes, estimate=None, census=None):
        from types import SimpleNamespace

        need = self.forecast + self.sizing.turbo_spectral_dense_bytes(255, 384, 4) \
            + (500 if turbo.by_default("tracer_fixer") else 0)
        self.asked.append(need)
        fits = need <= free_bytes
        return SimpleNamespace(fits=True, bands=1 if fits else 2, spill_slices=())


def _settle(monkeypatch, free, forecast=1000):
    from types import SimpleNamespace

    from arwen_global import sizing

    monkeypatch.setattr(sizing, "plan_run_memory", _Card(sizing, forecast))
    return sizing.settle_card_memory_parts(
        object(), free, SimpleNamespace(backend="cupy")), sizing


def test_a_card_with_room_holds_the_parts_that_need_it(monkeypatch):
    _strict(monkeypatch, False)
    back, sizing = _settle(monkeypatch, 10 ** 12)
    assert back == {} and turbo.console_line() is None
    assert turbo.enabled("spectral") and turbo.enabled("tracer_fixer")
    assert sizing.turbo_spectral_dense_bytes(255, 384, 4) == 5 * 256 * 256 * 384 * 4


def test_a_part_the_card_does_not_hold_steps_back_with_one_line_and_no_new_plan(monkeypatch):
    """The run keeps the band count it had without the part."""
    _strict(monkeypatch, False)
    tables = 5 * 256 * 256 * 384 * 4
    back, sizing = _settle(monkeypatch, 1000 + tables - 1)
    assert list(back) == ["spectral"]
    assert not turbo.enabled("spectral") and turbo.enabled("tracer_fixer")
    assert sizing.turbo_spectral_dense_bytes(255, 384, 4) == 0
    line = turbo.console_line()
    assert line.count("\n") == 0 and "spectral takes its earlier path" in line
    assert turbo.receipt()["stepped_back"] == back
    # The next run on a roomier card has it again.
    assert _settle(monkeypatch, 10 ** 12)[0] == {}


def test_an_unread_card_holds_neither_and_a_part_asked_for_by_name_is_not_weighed(monkeypatch):
    _strict(monkeypatch, False)
    assert set(_settle(monkeypatch, None)[0]) == set(turbo.CARD_MEMORY_PARTS)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO", "1")
    assert _settle(monkeypatch, 1)[0] == {}
    assert turbo.enabled("spectral") and turbo.enabled("tracer_fixer")


def test_the_native_build_holds_no_binary64_word(repo_root):
    """The physics part's text of the spots 0.5.3 left in binary64: Noah's
    residual, Grell-Freitas' two forcing lines, the ozone interpolation and
    the drag's own build."""
    import re

    from arwen_global.core import kernels

    def built(name):
        return kernels._turbo_source(name, kernels.module_source(name))

    assert len(re.findall(r"reslin = \(\(float\)[^;]*;", built("noah"))) == 3
    assert not re.search(r"reslin = \([^;]*\(double\)", built("noah"), re.S)
    gf = built("gf")
    native = gf[gf.index("// dhdt and omeg"):]
    native = native[:native.index("K_TMIN")]
    assert "dhdt[k]" in native and "omeg[k]" in native
    assert "(double)" not in native and "DMUL" not in native
    assert "const double* __restrict__ o3," not in built("rrtmgp_gas")
    # the files are the ones the adjoint's derivatives were generated from
    assert "const double* __restrict__ o3," in kernels.module_source("rrtmgp_gas")
    from arwen_global.core import rrtmgp, terrain_drag

    assert "double" not in rrtmgp._CAM_OZONE_SOURCE.replace("double", "float")
    assert rrtmgp._ozone_dtype() is __import__("numpy").float32
    assert "-DARWEN_GLOBAL_TURBO_PHYSICS=1" in terrain_drag.module_options()
