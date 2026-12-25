"""The named physics suites (arwen_global.physics.physics_suites), on the host.

Three things are held here, each with the breakage it prevents:

* RESOLUTION.  ``suite = "tempo_edmf"`` fills in exactly its row's members,
  round-trips through the normalized options, joins the identity, and a
  member restated at another value is refused by name.  Without the refusal a
  config could say one suite and run another.
* THE DEFAULT IS UNTOUCHED.  Every config 0.4.0 shipped keeps its 0.4.0
  config hash, pinned in ``tests/data/config_hashes_0_4_0.json`` (written by
  ``tools/pin_config_hashes.py`` from the PyPI gpuwm-global 0.4.0 wheel,
  sha256 f05238994635cfac..., with gpuwm 3.0.6), and none of the new option
  keys enters their identity.  A new option that leaked into the identity of
  a config that does not use it would move every checkpoint's restart
  admission; this catches it with no card.
* THE ENGINE.  Every member the engine supplies names its module and symbols,
  and an engine that lacks one is refused by name before any state is
  allocated, instead of an AttributeError inside the first physics call.

The forecast through the door is ``tests/test_arwen_global_tempo_edmf_gpu.py``.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from arwen_global.config import load_config
from arwen_global.configs_dir import config_root, list_configs
from arwen_global.constants import NATIVE_PHYSICS_ACKNOWLEDGEMENT
from arwen_global.physics.native_options import NativePhysicsOptions
from conftest import as_0_4_0_absorber, as_0_5_3_day
from arwen_global.physics.native_suite import (
    NATIVE_COMPONENT_ORDER, native_component_order,
)
from arwen_global.physics.physics_suites import (
    ENGINE_REQUIREMENTS, PHYSICS_SUITES, engine_gaps, engine_requirements,
    refuse_missing_engine, resolve_suite,
)

PINNED = json.loads((Path(__file__).parent / "data" / "config_hashes_0_4_0.json")
                    .read_text(encoding="utf-8"))
#: The option keys this change adds; none may enter a 0.4.0 config's identity.
NEW_KEYS = {"suite", "shallow_cumulus", "sas_pgcon", "sas_shalconv", "tempo_cloud_optics",
            "tempo_water_closure", "radiation_cloud_fraction",
            "tempo_subgrid_cloud_s", "radiation_convective_cloud"}
SUITE_DAYS = ("arwen_global_gdas_t127_tempo_edmf_24h",
              "arwen_global_gdas_t255_tempo_edmf_24h")
TEMPO_EDMF_ORDER = ("rrtmgp", "sfclay", "noahmp", "satmedmf_fp64", "gfs-sas",
                    "nscv", "tempo")


def _options(**extra) -> NativePhysicsOptions:
    return NativePhysicsOptions.from_mapping(
        {"acknowledgement": NATIVE_PHYSICS_ACKNOWLEDGEMENT,
         "start_time_utc": "2026-09-01T00:00:00Z", **extra})


# --- resolution -------------------------------------------------------------

def test_the_suite_fills_in_exactly_its_members():
    row = resolve_suite("tempo_edmf")
    assert row.status == "experimental"
    options = _options(suite="tempo_edmf")
    assert options.suite == "tempo_edmf"
    for name, value in row.members.items():
        assert getattr(options, name) == value, name
    assert native_component_order(options) == TEMPO_EDMF_ORDER


def test_the_name_is_case_blind_and_stored_in_one_spelling():
    assert _options(suite="TEMPO_EDMF").suite == "tempo_edmf"


def test_the_normalized_options_rebuild_the_suite_exactly():
    options = _options(suite="tempo_edmf", dx_m=104200.0)
    again = NativePhysicsOptions.from_mapping(dict(options.normalized))
    assert again == options
    assert again.identity == options.identity


def test_the_suite_and_its_members_join_the_identity():
    identity = _options(suite="tempo_edmf").identity
    assert identity["suite"] == "tempo_edmf"
    for name in ("land_surface", "pbl", "cumulus", "shallow_cumulus",
                 "orographic_drag", "microphysics", "sas_pgcon", "sas_shalconv"):
        assert identity[name] == PHYSICS_SUITES["tempo_edmf"].members[name], name


def test_an_unknown_suite_is_refused_naming_the_suites():
    with pytest.raises(ValueError, match=r"unknown physics suite 'no_such'.*tempo_edmf"):
        _options(suite="no_such")


def test_a_member_restated_at_its_own_value_is_admitted():
    assert _options(suite="tempo_edmf", pbl="satmedmf_fp64", sas_pgcon=0.55).pbl == "satmedmf_fp64"


@pytest.mark.parametrize("name,value", [
    ("pbl", "ysu"), ("land_surface", "noah"), ("cumulus", "gf"),
    ("microphysics", "morrison"), ("orographic_drag", "kim-gwdo"),
    ("shallow_cumulus", "none"), ("sas_pgcon", 0.7),
    ("tempo_cloud_optics", "morrison"), ("radiation_cloud_fraction", "xu-randall"),
])
def test_a_member_restated_at_another_value_is_refused_by_name(name, value):
    with pytest.raises(ValueError, match=rf"suite = 'tempo_edmf' sets its members.*{name} = "):
        _options(suite="tempo_edmf", **{name: value})


def test_options_built_directly_are_held_to_the_same_rule():
    good = _options(suite="tempo_edmf")
    with pytest.raises(ValueError, match="pbl = 'ysu'"):
        replace(good, pbl="ysu").validate()


def test_the_shipped_suite_days_resolve_by_bare_name_and_carry_the_suite():
    for name in SUITE_DAYS:
        assert name in list_configs()
        text = (config_root() / f"{name}.toml").read_text(encoding="utf-8")
        assert "EXPERIMENTAL" in text and 'suite = "tempo_edmf"' in text
        cfg = load_config(config_root() / f"{name}.toml")
        options = NativePhysicsOptions.from_mapping(dict(cfg.native_adapter_options))
        assert options.suite == "tempo_edmf"
        assert native_component_order(options) == TEMPO_EDMF_ORDER
        assert cfg.config_identity["native_adapter_options"]["suite"] == "tempo_edmf"


def test_each_suite_day_differs_from_its_default_day_only_in_the_physics():
    for suite_day, default_day in zip(SUITE_DAYS, (
            "arwen_global_gdas_t127_native_sl_si_24h",
            "arwen_global_gdas_t255_native_sl_si_24h")):
        a = load_config(config_root() / f"{suite_day}.toml").config_identity
        # the default days as 0.5.3 shipped them: 0.5.4's cloud options and terrain filter are theirs alone
        b = as_0_5_3_day(load_config(config_root() / f"{default_day}.toml")).config_identity
        differ = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        assert set(differ) <= {"name", "native_adapter_options"}, differ


# --- the default is untouched -----------------------------------------------

def test_the_pins_were_taken_from_the_released_package():
    assert PINNED["gpuwm_global"] == "0.4.0"
    assert len(PINNED["config_hash"]) == 63


@pytest.mark.parametrize("name", sorted(PINNED["config_hash"]))
def test_every_0_4_0_config_keeps_its_0_4_0_hash(name):
    pinned = PINNED["config_hash"][name]
    try:
        cfg = load_config(config_root() / f"{name}.toml")
    except Exception as exc:  # noqa: BLE001 - it refused in 0.4.0 too
        assert pinned == f"refused: {type(exc).__name__}", (name, exc)
        return
    # 0.5.0's one default change, the top absorber (a defect fix): the shipped hash moves unless the
    # config names its own absorber, and the 0.4.0 hash comes back with the 0.4.0 absorber restated.
    old = as_0_4_0_absorber(cfg)
    assert (cfg.config_hash != pinned) == (old is not cfg), name
    assert old.config_hash == pinned, name
    identity = old.config_identity.get("native_adapter_options") or {}
    assert not (NEW_KEYS & set(identity)), name
    assert sorted(identity) == PINNED["native_options_identity_keys"].get(name, []), name


def test_the_default_options_report_the_0_4_0_component_order():
    options = _options()
    assert options.suite is None and options.shallow_cumulus == "none"
    assert native_component_order(options) == NATIVE_COMPONENT_ORDER
    assert not NEW_KEYS & set(options.identity)
    assert not NEW_KEYS & set(options.normalized)


@pytest.mark.parametrize("cumulus", ["gf", "ntiedtke", "own", "none", "gfs_sas"])
def test_tempo_without_the_suite_radiates_as_0_4_0_did(cumulus):
    """0.4.0's TEMPO route hands the radiation mp_physics 10 (Morrison-family
    cloud optics).  The delivered patch handed every TEMPO run 8, which moved
    0.4.0's TEMPO forecasts from their first radiation call under an unchanged
    config hash; only tempo_cloud_optics = "thompson" (the suite's) gives 8."""
    from arwen_global.physics.native_suite import ArwenCudaColumnSuite

    tempo = _options(microphysics="tempo", cumulus=cumulus)
    assert ArwenCudaColumnSuite(tempo)._native_cfg(300.0).mp_physics == 10
    assert "tempo_cloud_optics" not in tempo.identity
    assert "tempo_cloud_optics" not in tempo.normalized
    thompson = _options(microphysics="tempo", cumulus=cumulus, tempo_cloud_optics="thompson")
    assert ArwenCudaColumnSuite(thompson)._native_cfg(300.0).mp_physics == 8
    assert thompson.identity["tempo_cloud_optics"] == "thompson"
    morrison = _options(cumulus=cumulus, tempo_cloud_optics="thompson")
    assert ArwenCudaColumnSuite(morrison)._native_cfg(300.0).mp_physics == 10
    assert "tempo_cloud_optics" not in morrison.identity


def test_the_suite_radiates_with_the_thompson_family_optics():
    from arwen_global.physics.native_suite import ArwenCudaColumnSuite

    assert ArwenCudaColumnSuite(_options(suite="tempo_edmf"))._native_cfg(300.0).mp_physics == 8


def test_the_default_options_reach_no_engine_scheme():
    """The default suite runs carried physics only: the engine check reaches
    no engine module for it, so it cannot change what a default run imports."""
    assert engine_requirements(_options()) == []
    calls = []
    refuse_missing_engine(_options(), importer=lambda name: calls.append(name))
    assert calls == []


# --- the engine ---------------------------------------------------------------

def test_every_engine_member_of_the_suite_names_its_module_and_symbols():
    options = _options(suite="tempo_edmf")
    reached = {(o, v) for o, v, _, _ in engine_requirements(options)}
    assert reached == {
        ("land_surface", "noahmp"), ("pbl", "satmedmf_fp64"),
        ("orographic_drag", "gsl"), ("cumulus", "gfs_sas"),
        ("shallow_cumulus", "nscv"), ("microphysics", "tempo"),
    }
    for (_, _), (module, symbols) in ENGINE_REQUIREMENTS.items():
        assert module.startswith("gpuwm.core.") and symbols


def test_an_engine_without_a_symbol_is_refused_naming_it():
    options = _options(suite="tempo_edmf")

    def importer(name):
        if name == "gpuwm.core.shcu_nscv":
            raise ImportError("no module")
        if name == "gpuwm.core.sas":
            return SimpleNamespace()
        module, symbols = next(v for v in ENGINE_REQUIREMENTS.values() if v[0] == name)
        return SimpleNamespace(**{s: object() for s in symbols})

    gaps = engine_gaps(options, importer=importer)
    assert any("gpuwm.core.sas.GfsSas" in gap for gap in gaps), gaps
    assert any("gpuwm.core.shcu_nscv" in gap and "cannot import" in gap for gap in gaps), gaps
    with pytest.raises(RuntimeError, match=r"suite 'tempo_edmf' cannot run.*gpuwm>=3\.0\.8,<3\.2"):
        refuse_missing_engine(options, importer=importer)


def test_the_gsl_small_scale_stand_in_is_named():
    import numpy as np

    from arwen_global.physics.orographic_drag import (
        GSL_SMALL_SCALE_VARIANCE_STANDIN, _derive_gsl_small_scale,
    )
    planes = {"VAR": np.full((2, 3), 100.0, np.float32), "CON": np.ones((2, 3), np.float32)}
    for m in range(1, 5):
        planes[f"OA{m}"] = np.zeros((2, 3), np.float32)
        planes[f"OL{m}"] = np.zeros((2, 3), np.float32)
    ss = _derive_gsl_small_scale(planes, np)
    assert GSL_SMALL_SCALE_VARIANCE_STANDIN == 0.35
    assert np.allclose(ss["var"], 35.0)
    assert any("stand-in" in note for note in PHYSICS_SUITES["tempo_edmf"].notes)
