# SPDX-License-Identifier: Apache-2.0
"""The dynamic ocean's fast switches (ocean_dyn/fast_switches.py), on the CPU.

What each test prevents:
* a switch read differently in different modules (the umbrella turning on one part and not another; the
  binary32 switch set alone and silently ignored);
* strict numerics running a fused or binary32 ocean without a word, or refusing a run with no switch set;
* the fused sea-ice kernels carrying other constants than the array code (the thermodynamics kernel as first
  delivered had its own, different values; tests/test_ocean_dyn_fused_kernels.py holds the kernels to the
  array code on a card).
"""
from __future__ import annotations

import pytest

from arwen_global.ocean_dyn import fast_switches as F


@pytest.mark.parametrize("env,fast,mixed", [
    ({}, False, False),
    ({"GPUWM_OCEAN_FAST_CUDA": "1"}, True, False),
    ({"GPUWM_OCEAN_FAST_CUDA": "0"}, False, False),
    ({"ARWEN_OCEAN_MIXED_PREC": "1"}, True, True),
    ({"GPUWM_OCEAN_FAST_CUDA": "1", "ARWEN_OCEAN_MIXED_PREC": "1"}, True, True),
    ({"ARWEN_GLOBAL_TURBO": "1"}, True, True),
    ({"ARWEN_GLOBAL_TURBO": "yes"}, False, False),
])
def test_the_switches_and_the_umbrella(env, fast, mixed):
    assert F.fast_cuda_on(env) is fast
    assert F.mixed_prec_on(env) is mixed
    assert set(F.set_switches(env)) == {k for k, v in env.items() if v == "1"}


@pytest.mark.parametrize("env,fast", [
    ({}, True),                                                 # the tripolar default
    ({"GPUWM_OCEAN_FAST_CUDA": ""}, True),                      # empty is unset
    ({"GPUWM_OCEAN_FAST_CUDA": "0"}, False),                    # the earlier kernels
    ({"GPUWM_OCEAN_FAST_CUDA": " 0 "}, False),
    ({"GPUWM_OCEAN_FAST_CUDA": "1"}, True),
    ({"GPUWM_NUMERICS": "strict"}, False),                      # strict numerics: the earlier kernels
    ({"GPUWM_WRF_EXACT": "1"}, False),
    ({"GPUWM_OCEAN_FAST_CUDA": "0", "ARWEN_OCEAN_MIXED_PREC": "1"}, True),  # mixed runs on the fused step
    ({"GPUWM_OCEAN_FAST_CUDA": "0", "ARWEN_GLOBAL_TURBO": "1"}, True),
])
def test_the_fused_step_is_on_by_default_where_the_caller_says_so(env, fast):
    """THE BREAKAGE THIS PREVENTS: the default read differently by the readers (the tripolar ocean and its sea
    ice pass default=True; a regular grid and a direct caller of the column kernels keep False), =0 not
    restoring the earlier kernels, or strict numerics taking the fused kernels with nothing set."""
    assert F.fast_cuda_on(env, default=True) is fast
    if not any(env.get(k, "").strip() == "1" for k in (F.FAST_CUDA, F.MIXED_PREC, F.UMBRELLA)):
        assert F.fast_cuda_on(env) is False
    if not (F.strict_numerics(env) and F.set_switches(env)):
        F.refuse_under_strict(env)  # an unset switch is never refused


def test_strict_numerics_refuse_every_switch_by_name(monkeypatch):
    monkeypatch.setattr(F, "strict_numerics", lambda environ=None: True)
    for name in (F.FAST_CUDA, F.MIXED_PREC, F.UMBRELLA):
        with pytest.raises(F.OceanSwitchRefusal, match=name):
            F.refuse_under_strict({name: "1"})
    F.refuse_under_strict({})  # nothing set: nothing refused


def test_fast_numerics_refuse_nothing(monkeypatch):
    monkeypatch.setattr(F, "strict_numerics", lambda environ=None: False)
    F.refuse_under_strict({F.UMBRELLA: "1"})


@pytest.mark.parametrize("env,strict", [
    ({}, False),
    ({"GPUWM_NUMERICS": "fast"}, False),
    ({"GPUWM_NUMERICS": " Strict "}, True),
    ({"GPUWM_WRF_EXACT": "1"}, True),
    ({"GPUWM_WRF_EXACT": "1", "GPUWM_NUMERICS": "fast"}, True),
])
def test_strict_numerics_is_read_as_the_engine_reads_it(env, strict):
    assert F.strict_numerics(env) is strict
    assert bool(F.set_switches({**env, F.UMBRELLA: "1"})) is True
    if strict:
        with pytest.raises(F.OceanSwitchRefusal, match=F.UMBRELLA):
            F.refuse_under_strict({**env, F.UMBRELLA: "1"})


def test_the_reading_is_the_engines():
    """THE BREAKAGE THIS PREVENTS: the switches read strict numerics from the environment (the engine boundary
    does not grow for it); if the engine changes how it reads its mode, this says so."""
    import os

    from gpuwm import numerics

    assert F.strict_numerics() is numerics.is_strict()
    assert numerics.ENV == "GPUWM_NUMERICS"
    assert F.strict_numerics(dict(os.environ, GPUWM_NUMERICS="strict"))


@pytest.mark.parametrize("env,strict", [
    ({}, False),
    ({"GPUWM_NUMERICS": "strict"}, True),
    ({"GPUWM_WRF_EXACT": "1"}, True),
])
def test_the_reading_is_the_engines_in_a_process_started_strict(env, strict):
    """The same, in a process whose environment asks for strict numerics from its start (as a strict run's
    does), not only in the test's own fast environment."""
    import os
    import subprocess
    import sys

    code = ("from gpuwm import numerics\n"
            "from arwen_global.ocean_dyn import fast_switches as F\n"
            "print(int(F.strict_numerics()), int(numerics.is_strict()))\n")
    child = {k: v for k, v in os.environ.items() if k not in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT")}
    child.update(env)
    out = subprocess.run([sys.executable, "-c", code], env=child, capture_output=True, text=True, check=True)
    assert out.stdout.split()[-2:] == [str(int(strict))] * 2, out.stdout


def test_the_ice_kernels_take_the_array_codes_constants():
    from arwen_global.ocean_dyn import sea_ice_mevp as I
    from arwen_global.ocean_dyn._fused_step_kernels import _ice_source
    from arwen_global.ocean_dyn.grid import CP0, RHO0

    src = _ice_source()
    assert "@" not in src
    for name, value in (("RHO_WATER", I.RHO_WATER), ("CP_WATER", I.CP_WATER), ("RHO_ICE", I.RHO_ICE),
                        ("L_FUSION", I.L_FUSION), ("RHO0_", RHO0), ("CP0_", CP0)):
        assert f"{name} = {float(value)!r}" in src, name
    layers = ", ".join(repr(float(s)) for s in I.S_ICE_LAYERS)
    assert f"S_LAY[4] = {{{layers}}}" in src


def test_the_umbrella_is_the_packages_one_definition_read_one_way():
    """Two definitions of ARWEN_GLOBAL_TURBO read two ways would turn on the atmosphere's parts and not the
    ocean's (or the reverse) for one value."""
    from arwen_global import turbo

    import inspect

    assert F.UMBRELLA == turbo.UMBRELLA and "UMBRELLA = " not in inspect.getsource(F)
    for value in ("1", " 1 ", "yes", "true", "on", "0", ""):
        env = {turbo.UMBRELLA: value}
        assert F.umbrella_on(env) is turbo.umbrella_on(env) is (value.strip() == "1")
        assert F.mixed_prec_on(env) is turbo.umbrella_on(env)
