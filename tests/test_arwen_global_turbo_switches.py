"""The experimental fast parts' switches: off unless asked, refused by name
under strict numerics, recorded in the receipt only when on.

THE BREAKAGE THESE PREVENT.  A part that moves the forecast's words must
never run in a default run (the default is word for word what it was) and
must never run in the strict proof mode (whose whole claim is words), and a
run that used one must say so where its numbers are read.  The parts' own
effects are measured on the card (test_arwen_global_turbo_cuda.py) and on a
T255 run (CHANGELOG 0.5.2).
"""
from __future__ import annotations

import pytest

from arwen_global import turbo


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for variable in (turbo.UMBRELLA, *(v for v, _ in turbo.PARTS.values())):
        monkeypatch.delenv(variable, raising=False)


def _strict(monkeypatch, strict: bool):
    from gpuwm import numerics

    monkeypatch.setattr(numerics, "mode", lambda: "strict" if strict else "fast")


def test_nothing_is_on_by_default(monkeypatch):
    _strict(monkeypatch, False)
    assert turbo.requested_parts() == ()
    assert not any(turbo.enabled(part) for part in turbo.PARTS)
    turbo.refuse_under_strict()


def test_the_umbrella_turns_on_every_part_and_a_part_turns_on_itself(monkeypatch):
    _strict(monkeypatch, False)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO", "1")
    assert turbo.requested_parts() == tuple(turbo.PARTS)
    monkeypatch.delenv("ARWEN_GLOBAL_TURBO")
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_SPECTRAL", "1")
    assert turbo.requested_parts() == ("spectral",)
    assert turbo.enabled("spectral") and not turbo.enabled("physics")
    record = turbo.receipt()
    assert record["parts"] == ["spectral"] and not record["umbrella"]
    assert record["variables"] == {"ARWEN_GLOBAL_TURBO_SPECTRAL": True}


@pytest.mark.parametrize("value", ["yes", "true", "on", "0", "2", ""])
def test_a_switch_is_on_only_when_set_to_1(monkeypatch, value):
    _strict(monkeypatch, False)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO", value)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_PHYSICS", value)
    assert turbo.requested_parts() == ()
    assert turbo.receipt()["parts"] == [] and not turbo.receipt()["umbrella"]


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


def test_a_default_run_carries_no_turbo_row_or_mark_and_a_turbo_run_carries_both(
        monkeypatch, tmp_path):
    """The receipt's ``turbo`` row and the checkpoints' ``turbo`` mark are
    written by a run that asked for a part and by no other: a default run's
    receipt and checkpoints are the ones 0.5.1 wrote.  A checkpoint a turbo
    run wrote reads back (a restart from it is allowed) and says so."""
    from arwen_global.checkpoint import read_checkpoint

    _strict(monkeypatch, False)
    cfg, result, receipt, plain, metadata = _smoke_run(tmp_path, "default")
    assert result["status"] == "pass"
    assert "turbo" not in result and "turbo" not in receipt
    assert "turbo" not in metadata
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_LIPSCHITZ", "1")
    _cfg, result, receipt, marked, metadata = _smoke_run(tmp_path, "turbo")
    assert result["turbo"] == receipt["turbo"] == {
        "parts": ["lipschitz"], "umbrella": False,
        "variables": {"ARWEN_GLOBAL_TURBO_LIPSCHITZ": True}}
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
