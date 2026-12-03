"""The atmosphere speed fold (IMEX operator reuse, the first Legendre band
read in place, retained Legendre bands as an experimental opt-in, and the
periodic transport sweep's integer indexing): each is the same arithmetic
as before, and these tests hold it to the same bits."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from arwen_global.config import load_config
from arwen_global.configs_dir import config_root as _shipped_configs
from arwen_global.imex import IMEX_SSP3, imex_step
from arwen_global.runner import build_model_and_cold_state
from arwen_global.spectral.transform import BandedLegendreTable, SphericalHarmonicTransform

CONFIG = Path(_shipped_configs()) / "arwen_global_moist_smoke.toml"
IMEX = IMEX_SSP3.name


def _imex_model():
    cfg = dataclasses.replace(load_config(CONFIG), integrator=IMEX)
    return cfg, *build_model_and_cold_state(cfg)


def test_paired_rhs_returns_the_rhs_and_the_operator_it_subtracted():
    cfg, model, state = _imex_model()
    explicit, linear = model._rhs_with_linear(state.atmosphere)
    again = model.rhs(state.atmosphere)
    operator = model.semi_implicit.linear_tendencies(
        state.atmosphere, model.transform, model.vertical)
    for a, b in zip(explicit.fields(), again.fields()):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    for name in ("divergence", "theta", "log_surface_pressure"):
        x, y = getattr(linear, name), getattr(operator, name)
        if x is None or y is None:
            assert x is None and y is None, name
            continue
        assert np.array_equal(np.asarray(x), np.asarray(y)), name


def test_imex_step_with_the_paired_rhs_is_the_step_without_it():
    cfg, model, state = _imex_model()
    plain, plain_metrics = imex_step(
        state.atmosphere, cfg.dt_s, model.rhs, model.semi_implicit,
        model.transform, model.vertical, IMEX_SSP3,
    )
    paired, paired_metrics = imex_step(
        state.atmosphere, cfg.dt_s, model.rhs, model.semi_implicit,
        model.transform, model.vertical, IMEX_SSP3,
        paired_rhs=model._rhs_with_linear,
    )
    for a, b in zip(plain.fields(), paired.fields()):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert plain_metrics == paired_metrics


def test_the_model_step_pairs_its_own_rhs_and_not_a_replaced_one(monkeypatch):
    import arwen_global.dynamics as dynamics_module

    seen = []
    real = dynamics_module.imex_step

    def spy(*args, **kwargs):
        seen.append(kwargs.get("paired_rhs"))
        return real(*args, **kwargs)

    monkeypatch.setattr(dynamics_module, "imex_step", spy)
    cfg, model, state = _imex_model()
    paired_state, _ = model.step(state, cfg.dt_s)
    assert seen[-1] is not None
    cfg2, model2, state2 = _imex_model()
    original = model2.rhs
    model2.rhs = lambda stage: original(stage)
    plain_state, _ = model2.step(state2, cfg2.dt_s)
    assert seen[-1] is None
    for a, b in zip(paired_state.atmosphere.fields(), plain_state.atmosphere.fields()):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_retained_expansions_are_the_scratch_expansions():
    transform = SphericalHarmonicTransform.create(21, legendre_band=8)
    for table in (transform._basis, transform._analysis, transform._derivative_basis):
        expected = [(m0, m1, np.array(dense)) for m0, m1, dense in table.expanded()]
        copy = BandedLegendreTable(table.xp, table.dtype, table.truncation,
                                   table.nlat, table.layout, table.band)
        for m0, m1, block in table.blocks:
            copy.append(m0, m1, block)
        copy.retain_expansions()
        got = list(copy.expanded())
        assert [(m0, m1) for m0, m1, _ in got] == [(m0, m1) for m0, m1, _ in expected]
        for (_, _, a), (_, _, b) in zip(expected, got):
            assert np.array_equal(a, b)
        # Read twice: the retained buffers are not consumed or rewritten.
        for (_, _, a), (_, _, b) in zip(expected, copy.expanded()):
            assert np.array_equal(a, b)
        assert copy.scratch_nbytes <= BandedLegendreTable.retained_elements(
            table.truncation, table.nlat) * np.dtype(table.dtype).itemsize


def test_retain_is_refused_by_name_where_it_has_nothing_to_keep():
    with pytest.raises(ValueError, match="requires backend='cupy'"):
        SphericalHarmonicTransform.create(21, retain_legendre_bands=True)


def _with_memory(tmp_path, base: Path, extra: str) -> Path:
    text = base.read_text(encoding="utf-8")
    if "[memory]" in text:
        text = text.replace("[memory]", "[memory]\n" + extra, 1)
    else:
        text = text + "\n[memory]\n" + extra + "\n"
    path = tmp_path / "cfg.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_switch_is_off_by_default_and_out_of_the_identity(tmp_path):
    base = Path(_shipped_configs()) / "arwen_global_gdas_t127_native_sl_si_24h.toml"
    shipped = load_config(base)
    assert shipped.retain_legendre_bands is False
    on = load_config(_with_memory(tmp_path, base, "retain_legendre_bands = true"))
    assert on.retain_legendre_bands is True
    assert on.config_hash == shipped.config_hash


def test_the_switch_is_refused_on_numpy_and_with_streaming(tmp_path):
    base = Path(_shipped_configs()) / "arwen_global_gdas_t127_native_sl_si_24h.toml"
    text = base.read_text(encoding="utf-8").replace('backend = "cupy"', 'backend = "numpy"', 1)
    numpy_base = tmp_path / "numpy.toml"
    numpy_base.write_text(text, encoding="utf-8")
    sub = tmp_path / "a"
    sub.mkdir()
    with pytest.raises(ValueError, match="requires backend='cupy'"):
        load_config(_with_memory(sub, numpy_base, "retain_legendre_bands = true"))
    sub = tmp_path / "b"
    sub.mkdir()
    with pytest.raises(ValueError, match="cannot be combined with"):
        load_config(_with_memory(
            sub, base, "retain_legendre_bands = true\nstreaming = true"))


def test_the_run_door_takes_the_switch():
    import argparse

    from arwen_global.cli import _memory_lever_overrides

    assert "retain_legendre_bands" not in _memory_lever_overrides(
        argparse.Namespace(retain_legendre_bands=None))
    assert _memory_lever_overrides(
        argparse.Namespace(retain_legendre_bands="on"))["retain_legendre_bands"] is True


def test_the_sizer_prices_the_retained_bands():
    from arwen_global.sizing import legendre_runtime_bytes

    shipped = legendre_runtime_bytes(533, 801, 4)
    retained = legendre_runtime_bytes(533, 801, 4, retain=True)
    t1 = 534
    assert retained > shipped
    # Three tables, each a whole dense (T+1)**2 x nlat in place of a
    # one-band scratch.
    assert retained - shipped == 3 * 4 * (t1 * t1 * 801 - 32 * t1 * 801)

