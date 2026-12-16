"""The experimental physics build (ARWEN_GLOBAL_TURBO_PHYSICS) is its own
compile with its own options and cache entry, chosen per call; the default
build's options are unchanged."""
from __future__ import annotations

from arwen_global import turbo


def _clean(monkeypatch):
    monkeypatch.delenv(turbo.UMBRELLA, raising=False)
    for variable, _what in turbo.PARTS.values():
        monkeypatch.setenv(variable, "0")
    monkeypatch.setattr(turbo, "_EARLIER_PATH", False)


def test_the_turbo_physics_build_has_its_own_options_and_cache(monkeypatch):
    from gpuwm import numerics

    from arwen_global.core import kernels

    _clean(monkeypatch)

    # The source branches only: --use_fast_math's intrinsics shut Noah's
    # evaporation down (test_arwen_global_turbo_physics_cuda.py holds the
    # land surface to the default's words under the part).
    assert kernels.TURBO_PHYSICS_OPTIONS == (
        "-std=c++17", "-DARWEN_GLOBAL_TURBO_PHYSICS=1")
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    calls = []
    monkeypatch.setattr(kernels, "_load_module_default",
                        lambda name: calls.append(("default", name)))
    monkeypatch.setattr(kernels, "_load_module_turbo",
                        lambda name: calls.append(("turbo", name)))
    kernels.load_module("sfclay")
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_PHYSICS", "1")
    kernels.load_module("sfclay")
    assert calls == [("default", "sfclay"), ("turbo", "sfclay")]
    # Since 0.5.3 the binary32 build is the default: with nothing set the
    # run takes it, strict numerics and the adjoint doors take the earlier one.
    monkeypatch.delenv("ARWEN_GLOBAL_TURBO_PHYSICS")
    calls.clear()
    kernels.load_module("sfclay")
    monkeypatch.setattr(numerics, "mode", lambda: "strict")
    kernels.load_module("sfclay")
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    turbo.select_earlier_path()
    kernels.load_module("sfclay")
    assert calls == [("turbo", "sfclay"), ("default", "sfclay"), ("default", "sfclay")]
