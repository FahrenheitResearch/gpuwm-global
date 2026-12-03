"""The tempo_edmf suite's landing fixes, each held by the check that found it.

* A restart of a Noah-MP run handed the integer planes (ISNOW, PGS) back in the
  run's float type, and the first land call refused ("glacier driver requires
  contiguous resident f32 planes and i32 ISNOW"): the namespace brings them
  back int32.
* Noah-MP was forced with all rain as microphysics rain (RAINCV = RAINSHV = 0),
  so its convective branch never saw the deep or shallow scheme's rain: the
  land buckets now carry the two convective parts apart, as WRF's driver reads
  them (module_sf_noahmpdrv.F:776-786).
* The door's memory sizer priced the suite as the default suite (4.44 against
  6.13 GiB measured at T127, 6.70 against 12.98 at T255), so a 12.5 GiB pool
  admitted a T255 run that then ran out: the suite's row prices its own bytes.

CPU only; the Noah-MP engine is a stand-in recording what it is handed.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import ModuleType, SimpleNamespace
import sys

import numpy as np
import pytest

from arwen_global.checkpoint import read_checkpoint, state_from_checkpoint, write_checkpoint
from arwen_global.config import load_config
from arwen_global.configs_dir import config_root
from arwen_global.physics.native_batch import NativeColumnBatch
from arwen_global.physics.native_options import NativePhysicsOptions
from arwen_global.physics.native_state import PersistentNativeState
from arwen_global.physics.physics_suites import PHYSICS_SUITES
from arwen_global.runner import build_model_and_cold_state
from arwen_global.sizing import estimate_global_memory, plan_run_memory

from test_arwen_global_level5_native import _options

SMOKE = str(config_root() / "arwen_global_moist_smoke.toml")
INT_PLANES = ("isnowxy", "pgsxy")


def _exchange():
    cfg = load_config(SMOKE)
    model, state = build_model_and_cold_state(cfg)
    return cfg, model, state


def _batch(model, state):
    return NativeColumnBatch.from_exchange(model._physics_exchange(state, 5.0), np)


def _noahmp_options():
    return NativePhysicsOptions.from_mapping({**_options(), "land_surface": "noahmp"})


def test_a_restart_hands_the_noahmp_integer_planes_back_int32(tmp_path):
    nmp = pytest.importorskip("gpuwm.core.noahmp_runtime")
    assert set(INT_PLANES) <= set(nmp.NOAHMP_STATE_INT_2D)
    cfg, model, state = _exchange()
    shape = state.surface.land_fraction.shape
    arrays = state.physics_state.arrays
    for k, name in enumerate(nmp.NOAHMP_STATE_INT_2D):
        arrays["noahmp_" + name] = np.full(shape, -2 - k, np.int32)
    backend = model.transform.backend
    path = write_checkpoint(
        tmp_path / "step.npz", state, config_hash=cfg.config_hash,
        to_numpy=backend.to_numpy, semi_implicit_scheme=cfg.semi_implicit_scheme,
        integrator=cfg.integrator)
    metadata, stored = read_checkpoint(
        path, expected_config_hash=cfg.config_hash,
        semi_implicit_scheme=cfg.semi_implicit_scheme, integrator=cfg.integrator)
    assert stored["physics__noahmp_isnowxy"].dtype == np.int32
    back = state_from_checkpoint(metadata, stored, backend)
    # The reader keeps integer physics planes integers (the checkpoint fix
    # this release carries, tests/test_arwen_global_grid_tracers.py); before it,
    # every physics array came back in the run's float type, and the
    # namespace below re-cast them.  Either way the namespace holds int32.
    assert back.physics_state.arrays["noahmp_isnowxy"].dtype == np.int32
    persistent = PersistentNativeState(_batch(model, back), _noahmp_options())
    for k, name in enumerate(nmp.NOAHMP_STATE_INT_2D):
        plane = persistent.arrays["noahmp_" + name]
        assert plane.dtype == np.int32 and plane.flags.c_contiguous, name
        assert np.all(plane == -2 - k), name


def test_a_fresh_noahmp_namespace_carries_int32_planes_and_the_convective_buckets():
    nmp = pytest.importorskip("gpuwm.core.noahmp_runtime")
    cfg, model, state = _exchange()
    persistent = PersistentNativeState(_batch(model, state), _noahmp_options())
    for name in nmp.NOAHMP_STATE_INT_2D:
        assert persistent.arrays["noahmp_" + name].dtype == np.int32
    for name in ("noahmp_rain_deep", "noahmp_rain_shallow"):
        assert persistent.arrays[name].dtype == np.float32
        assert not np.any(persistent.arrays[name])


def test_the_default_namespace_has_no_noahmp_buckets():
    cfg, model, state = _exchange()
    options = NativePhysicsOptions.from_mapping(_options())
    persistent = PersistentNativeState(_batch(model, state), options)
    assert not [name for name in persistent.arrays if name.startswith("noahmp_")]


# -- the rain Noah-MP is forced with -------------------------------------------


def _fake_noahmp(seen):
    real = pytest.importorskip("gpuwm.core.noahmp_runtime")
    module = ModuleType("gpuwm.core.noahmp_runtime")

    @dataclass
    class SurfacePrecipitationForcing:
        rain_convective: object
        rain_nonconvective: object
        rain_shallow_convective: object
        snow_nonconvective: object
        graupel_nonconvective: object
        hail_nonconvective: object

    class Geometry:
        def __init__(self, *args):
            pass

        def cosz(self, t):
            return 0.0

    def cold_start(fields, **kwargs):
        pass

    def lsm_step(fields, atmo, *, precipitation, **kwargs):
        seen.append({
            "rainbl": np.array(fields["rainbl"], copy=True),
            "raincv": np.array(precipitation.rain_convective, copy=True),
            "rainshv": np.array(precipitation.rain_shallow_convective, copy=True),
            "rainncv": np.array(precipitation.rain_nonconvective, copy=True),
            "snowncv": np.array(precipitation.snow_nonconvective, copy=True),
        })

    module.NoahmpRuntimeParameters = lambda **kwargs: SimpleNamespace(**kwargs)
    module.NoahmpSolarGeometry = Geometry
    module.SurfacePrecipitationForcing = SurfacePrecipitationForcing
    module.noahmp_cold_start = cold_start
    module.noahmp_lsm_step = lsm_step
    for name in ("NOAHMP_STATE_2D", "NOAHMP_STATE_INT_2D", "NOAHMP_STATE_SNOW_3D",
                 "NOAHMP_STATE_SNOWSOIL_3D", "NOAHMP_DIAGNOSTICS_2D"):
        setattr(module, name, getattr(real, name))
    return module


def test_noahmp_is_forced_with_the_deep_and_shallow_rain_apart(monkeypatch):
    from test_arwen_global_level5_native import _fake_modules
    from arwen_global.physics.native_suite import ArwenCudaColumnSuite

    import gpuwm.core

    seen = []
    fake = _fake_noahmp(seen)
    # ``from gpuwm.core import noahmp_runtime`` reads the package attribute
    # once the real module has been imported, so both are replaced.
    monkeypatch.setitem(sys.modules, "gpuwm.core.noahmp_runtime", fake)
    monkeypatch.setattr(gpuwm.core, "noahmp_runtime", fake, raising=False)
    cfg, model, state = _exchange()
    exchange = model._physics_exchange(state, 5.0)
    suite = ArwenCudaColumnSuite(
        {**_options(), "land_surface": "noahmp"}, array_module=np,
        modules=_fake_modules())
    first = suite.step(exchange)
    arrays = first.physics_state.arrays
    shape = arrays["land_rainbl"].shape
    # Rain since the last land call: 3 kg/m2 in all, 1 of it the deep
    # scheme's and 0.5 the shallow scheme's, 0.4 of the rest frozen.
    arrays["land_rainbl"] = np.full(shape, 3.0, np.float32)
    arrays["land_snowbl"] = np.full(shape, 0.4, np.float32)
    arrays["noahmp_rain_deep"] = np.full(shape, 1.0, np.float32)
    arrays["noahmp_rain_shallow"] = np.full(shape, 0.5, np.float32)
    later = replace(exchange, time_s=float(exchange.time_s) + 10.0,
                    surface=first.surface, physics_state=first.physics_state)
    second = suite.step(later)
    call = seen[-1]
    land = np.asarray(later.surface.land_fraction) >= 0.5
    assert land.any()
    assert np.allclose(call["raincv"][land], 1.0)
    assert np.allclose(call["rainshv"][land], 0.5)
    assert np.allclose(call["rainncv"][land], 1.5)
    assert np.allclose(call["snowncv"][land], 0.4)
    # The three parts are the whole bucket, so WRF's PRCPOTHR is zero.
    total = call["raincv"] + call["rainshv"] + call["rainncv"]
    assert np.allclose(total, call["rainbl"])
    # Each bucket is consumed by the call that read it.
    for name in ("noahmp_rain_deep", "noahmp_rain_shallow", "land_rainbl"):
        assert not np.any(second.physics_state.arrays[name]), name


# -- the door's memory sizer -----------------------------------------------------


@pytest.mark.parametrize("suite_day, plain_day, measured, tight", [
    # MEASURED pool live peak of the suite's day at one band with nothing
    # parked (GDAS 2026-11-20 00Z, 6 h at L40 and 2 h at L127, 28 Nov 2026),
    # and whether the shape is one the row was solved through.
    ("arwen_global_gdas_t127_tempo_edmf_24h", "arwen_global_gdas_t127_native_sl_si_24h",
     4_786_991_616, False),
    ("arwen_global_gdas_t255_tempo_edmf_24h", "arwen_global_gdas_t255_native_sl_si_24h",
     9_940_865_024, True),
    ("arwen_global_gdas_t255_l127_tempo_edmf_24h", "arwen_global_gdas_t255_l127_24h",
     19_654_412_800, True)])
def test_the_sizer_prices_the_suite_at_its_measured_peak(suite_day, plain_day, measured, tight):
    suite = load_config(str(config_root() / f"{suite_day}.toml"))
    plain = load_config(str(config_root() / f"{plain_day}.toml"))
    with_suite = estimate_global_memory(suite)
    without = estimate_global_memory(plain)
    assert without.physics_suite_bytes == 0
    assert with_suite.physics_suite_bytes > 0
    assert (with_suite.device_peak_bytes - without.device_peak_bytes
            == with_suite.physics_suite_bytes)
    # The plan's live figure carries the term beside what the door holds
    # for the default suite's plan, covers the measured peak, and on the
    # shapes the row was solved through sits within a megabyte of it.
    plan = plan_run_memory(suite, free_bytes=96 * 2**30)
    base = plan_run_memory(plain, free_bytes=96 * 2**30)
    assert plan.bands == base.bands == 1 and plan.spill_slices == base.spill_slices == ()
    assert plan.live_peak_bytes - base.live_peak_bytes == with_suite.physics_suite_bytes
    assert plan.live_peak_bytes >= measured
    if tight:
        assert plan.live_peak_bytes - measured < 2**20
    assert plan.card_bytes >= measured
    assert any(row[0] == "physics suite" for row in with_suite.itemization())


def test_every_suite_row_prices_its_device_bytes():
    for row in PHYSICS_SUITES.values():
        assert row.device_arrays_per_level > 0, row.name
        assert row.device_fixed_bytes >= 0, row.name


# -- water a TEMPO call creates ---------------------------------------------------


class _Column:
    """Two columns of two levels, each level one unit of dry mass, so a
    column's water is the sum of its species and an increment's price is its
    sum."""

    xp = np

    def __init__(self, **species):
        self.arrays = {name: np.asarray(v, np.float32).reshape(2, 1, 2)
                       for name, v in species.items()}

    def atmospheric_water_kg_m2(self):
        return sum(a.astype(np.float64) for a in self.arrays.values()).sum(axis=0)

    def column_integral_kg_m2(self, increment):
        return np.asarray(increment, np.float64).sum(axis=0)


def _trim(batch, water_in, frozen_in, total):
    from arwen_global.physics.native_runtime import NativePhysicsRuntime

    holder = SimpleNamespace()
    NativePhysicsRuntime._trim_created_water(holder, batch, water_in, frozen_in, total)
    return holder._tempo_trim


def test_created_water_is_taken_back_from_the_frozen_gains_only_where_it_was_created():
    from arwen_global.physics.native_runtime import (
        TEMPO_CREATED_WATER_TOLERANCE_RELATIVE as rel)

    # Column 0 conserves (rain 2 -> snow 2, nothing falls).  Column 1 loses
    # its 1 of rain, gains 5 of snow and 1 of graupel and drops 1: 6 created.
    before = _Column(qv=[[1, 1], [1, 1]], qr=[[1, 1], [1, 0]],
                     qs=[[0, 0], [0, 0]], qg=[[0, 0], [0, 0]])
    water_in = before.atmospheric_water_kg_m2()
    frozen_in = {name: before.arrays[name].copy() for name in ("qs", "qg")}
    after = _Column(qv=[[1, 1], [1, 1]], qr=[[0, 0], [0, 0]],
                    qs=[[1, 3], [1, 2]], qg=[[0, 1], [0, 0]])
    total = np.array([[0.0, 1.0]], np.float32)
    untouched = {name: a.copy() for name, a in after.arrays.items()}
    readings = _trim(after, water_in, frozen_in, total)
    created = 6.0
    assert readings["tempo_water_trimmed_columns"] == 1
    assert readings["maximum_tempo_water_trimmed_kg_m2"] == pytest.approx(created - rel * 1.0)
    # The conserving column keeps the kernel's bytes; rain and vapour do too.
    for name, value in untouched.items():
        assert np.array_equal(after.arrays[name][:, :, 0], value[:, :, 0]), name
    for name in ("qv", "qr"):
        assert np.array_equal(after.arrays[name], untouched[name]), name
    # The trimmed column now creates only the pricing gap.
    left = after.atmospheric_water_kg_m2() + total - water_in
    assert left[0, 1] == pytest.approx(rel * 1.0, abs=1e-6)
    assert left[0, 0] == pytest.approx(0.0, abs=1e-6)
    # One factor for the column's snow and graupel gains.
    gains = {name: after.arrays[name][:, 0, 1] - frozen_in[name][:, 0, 1] for name in ("qs", "qg")}
    full = {name: untouched[name][:, 0, 1] - frozen_in[name][:, 0, 1] for name in ("qs", "qg")}
    ratio = gains["qs"].sum() / full["qs"].sum()
    assert gains["qg"].sum() / full["qg"].sum() == pytest.approx(ratio, rel=1e-6)


def test_a_call_that_creates_no_water_is_not_trimmed():
    before = _Column(qr=[[1, 1], [1, 1]], qs=[[0, 0], [0, 0]], qg=[[0, 0], [0, 0]])
    water_in = before.atmospheric_water_kg_m2()
    frozen_in = {name: before.arrays[name].copy() for name in ("qs", "qg")}
    after = _Column(qr=[[0, 0.5], [0, 0.5]], qs=[[1, 0.0], [0.9, 0.0]], qg=[[0, 0], [0, 0]])
    total = np.array([[0.1, 1.0]], np.float32)
    untouched = {name: a.copy() for name, a in after.arrays.items()}
    readings = _trim(after, water_in, frozen_in, total)
    assert readings["tempo_water_trimmed_columns"] == 0
    for name, value in untouched.items():
        assert np.array_equal(after.arrays[name], value), name


def test_the_closure_is_the_suites_and_off_for_0_4_0s_tempo_route():
    plain = NativePhysicsOptions.from_mapping({**_options(), "microphysics": "tempo"})
    assert plain.tempo_water_closure == "none"
    assert "tempo_water_closure" not in plain.identity
    assert "tempo_water_closure" not in plain.normalized
    suite = NativePhysicsOptions.from_mapping({**_options(), "suite": "tempo_edmf"})
    assert suite.tempo_water_closure == "trim"
    assert suite.identity["tempo_water_closure"] == "trim"
    with pytest.raises(ValueError, match="tempo_water_closure"):
        NativePhysicsOptions.from_mapping({**_options(), "tempo_water_closure": "fix"})
