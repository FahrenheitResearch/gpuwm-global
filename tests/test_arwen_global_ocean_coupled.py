"""The coupled ocean ([ocean] mode = "coupled_ocean"; experimental, off by default).

ArWen Global carries only the atmosphere's side; the ocean is the gpuwm-ocean package,
reached through its coupling interface.  On the CPU:

* coupling off: no payload gains a coupled key and every shipped config hash is the one
  0.4.0 wrote (tests/data/coupled_ocean_config_hashes_0_4_0.json, computed with the PyPI
  0.4.0 wheel's own parser);
* the switch: one documented flag on the run door, none on the doors that would ignore it;
  the parser refuses the coupled keys without the mode;
* refused by name when gpuwm-ocean is absent or too old, when the case folder is not a
  gpuwm-ocean case, and when the window is not whole ocean steps;
* the tape labels of the dynamic ocean are 0.4.0's; the coupled ocean's own when it runs;
* one ocean: no ocean kernel or model under arwen_global.

The card half is tests/test_arwen_global_ocean_coupled_cuda.py.
"""
from __future__ import annotations

from conftest import as_0_4_0_absorber
import json
from pathlib import Path
import sys
import types

import numpy as np

import pytest

from arwen_global.boundary_options import OceanOptions, parse_ocean

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "arwen_global"


def _fake_ocean(monkeypatch, *, version=1, revision=2):
    """A stand-in gpuwm_ocean.coupling exposing only the interface constants."""
    pkg = types.ModuleType("gpuwm_ocean")
    pkg.__path__ = []
    coupling = types.ModuleType("gpuwm_ocean.coupling")
    coupling.INTERFACE_VERSION = version
    if revision is not None:
        coupling.INTERFACE_REVISION = revision
    pkg.coupling = coupling
    monkeypatch.setitem(sys.modules, "gpuwm_ocean", pkg)
    monkeypatch.setitem(sys.modules, "gpuwm_ocean.coupling", coupling)


def _case(tmp_path, *, start=True):
    case = tmp_path / "case"
    case.mkdir()
    (case / "grid.bin").write_bytes(b"RGRD0001 test grid")
    (case / "case.json").write_text('{"date": "2026-11-08", "res_deg": 5.0}')
    if start:
        (case / "start.npz").write_bytes(b"test start")
    return case


def _parse(tmp_path, table):
    return parse_ocean(dict(table), None, source_dir=tmp_path, surface_series=None,
                       duration_s=86400.0, initial_mode="analysis", statics_source="real")


# -- coupling off ----------------------------------------------------------------------------

def test_no_payload_gains_a_coupled_key():
    assert OceanOptions().identity is None
    for mode in ("anomaly", "climatology", "slab"):
        payload = OceanOptions(declared=True, implicit=False, mode=mode).identity
        assert not any(key.startswith("coupled_") for key in payload), mode
        assert OceanOptions(declared=True, implicit=False, mode=mode).coupled_receipt() == {}


def test_every_shipped_config_hash_is_the_one_0_4_0_wrote():
    from arwen_global.config import load_config
    from arwen_global.configs_dir import config_root

    pinned = json.loads((Path(__file__).parent / "data" / "coupled_ocean_config_hashes_0_4_0.json")
                        .read_text())
    # 63 TOML files ship; four are not ArWen Global run configs (the native-physics bridge
    # example and three spectral-core smokes) and load under neither parser
    assert len(pinned) == 59
    for name, digest in pinned.items():
        # 0.5.0's top absorber (a defect fix) moved every config that names none; restated, 0.4.0's hash.
        assert as_0_4_0_absorber(load_config(config_root() / name)).config_hash == digest, name


def test_one_switch_on_the_run_door_only():
    from arwen_global.cli import build_parser

    parser = build_parser()
    sub = next(a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction")
    run_flags = {s for a in sub.choices["run"]._actions for s in a.option_strings}
    assert "--coupled-ocean" in run_flags
    # no other door takes it: a flag a door parses and never reads is a switch that does nothing
    for door, door_parser in sub.choices.items():
        if door != "run":
            flags = {s for a in door_parser._actions for s in a.option_strings}
            assert "--coupled-ocean" not in flags, door
    assert "ocean-coupled" not in sub.choices
    help_text = next(a.help for a in sub.choices["run"]._actions if "--coupled-ocean" in a.option_strings)
    assert "experimental" in help_text and "off by default" in help_text


def test_the_parser_refuses_coupled_keys_without_the_mode(tmp_path):
    with pytest.raises(ValueError, match='read only under \\[ocean\\] mode = "coupled_ocean"'):
        _parse(tmp_path, {"mode": "anomaly", "coupled_case": "x"})


def test_the_sea_ice_record_interval_is_refused_with_the_coupled_ocean(tmp_path, monkeypatch):
    """The coupled ice comes back at every coupling window; a record interval would not be read."""
    _fake_ocean(monkeypatch)
    case = _case(tmp_path)
    with pytest.raises(ValueError, match="record_interval_hours is not read under"):
        parse_ocean({"mode": "coupled_ocean", "coupled_case": str(case)}, {"record_interval_hours": 6.0},
                    source_dir=tmp_path, surface_series=None, duration_s=86400.0,
                    initial_mode="analysis", statics_source="real")
    opts = parse_ocean({"mode": "coupled_ocean", "coupled_case": str(case)}, {"mode": "match"},
                       source_dir=tmp_path, surface_series=None, duration_s=86400.0,
                       initial_mode="analysis", statics_source="real")
    assert opts.coupled_ocean


# -- refusals by name ------------------------------------------------------------------------

def test_refused_by_name_without_gpuwm_ocean(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "gpuwm_ocean", None)
    case = _case(tmp_path)
    from arwen_global.ocean_coupled.package import DISTRIBUTION

    assert DISTRIBUTION == "recast-woof-ocean"  # the [ocean] extra's distribution (pyproject.toml)
    with pytest.raises(ValueError, match=DISTRIBUTION + r'.*pip install "gpuwm-global\[ocean\]"'):
        _parse(tmp_path, {"mode": "coupled_ocean", "coupled_case": str(case)})
    from arwen_global.boundary_options import with_coupled_ocean

    with pytest.raises(ValueError, match=DISTRIBUTION):
        with_coupled_ocean(OceanOptions(), case)


@pytest.mark.parametrize("version,revision", [(1, None), (1, 0), (1, 1), (2, 2)])
def test_refused_by_name_when_gpuwm_ocean_is_too_old(tmp_path, monkeypatch, version, revision):
    _fake_ocean(monkeypatch, version=version, revision=revision)
    with pytest.raises(ValueError, match="interface version 1 at revision 2"):
        _parse(tmp_path, {"mode": "coupled_ocean", "coupled_case": str(_case(tmp_path))})


def test_the_case_must_be_a_gpuwm_ocean_case(tmp_path, monkeypatch):
    _fake_ocean(monkeypatch)
    with pytest.raises(FileNotFoundError, match="start.npz.*gpuwm-ocean init"):
        _parse(tmp_path, {"mode": "coupled_ocean", "coupled_case": str(_case(tmp_path, start=False))})
    with pytest.raises(ValueError, match="needs coupled_case"):
        _parse(tmp_path, {"mode": "coupled_ocean"})


def test_the_window_is_whole_ocean_steps(tmp_path, monkeypatch):
    _fake_ocean(monkeypatch)
    case = _case(tmp_path)
    with pytest.raises(ValueError, match="whole number of ocean steps"):
        _parse(tmp_path, {"mode": "coupled_ocean", "coupled_case": str(case),
                          "coupled_interval_s": 1800.0, "coupled_dt_ocn_s": 700.0})
    opts = _parse(tmp_path, {"mode": "coupled_ocean", "coupled_case": str(case)})
    assert opts.coupled_interval_s == 1800.0 and opts.coupled_dt_ocn_s == 900.0
    ident = opts.identity
    assert ident["coupled_grid_sha256"] and ident["coupled_start_sha256"]
    assert "coupled_case" not in ident  # the case is named by hash, never by path


# -- the tape --------------------------------------------------------------------------------

def test_dynamic_tape_labels_are_0_4_0s_and_coupled_have_their_own():
    from arwen_global.ocean_coupled.coupler import TAPE_FIELD_ATTRS as COUPLED
    from arwen_global.ocean_coupler import TAPE_FIELD_ATTRS as SLAB
    from arwen_global.ocean_dyn.coupler import TAPE_FIELD_ATTRS as DYNAMIC
    from arwen_global.wrfout_export import _ocean_tape_attrs

    assert _ocean_tape_attrs(("SST", "HML", "ARWEN_QFLUX")) == SLAB
    dyn = _ocean_tape_attrs(("SST", "HML", "ARWEN_QFLUX", "SSH", "UOCE", "VOCE", "HBL", "D20", "OHC300"))
    assert dyn == {**SLAB, **DYNAMIC}
    cpl = _ocean_tape_attrs(("SST", "SSH", "UOCE", "VOCE", "HBL", "ICECONC", "ICETHICK"))
    assert cpl == {**SLAB, **COUPLED}
    assert cpl["SSH"]["description"] != dyn["SSH"]["description"]


def test_one_ocean_none_carried_here():
    """The ocean, its kernels and derivatives are gpuwm-ocean's: a second copy here would
    drift from the one that is checked and released."""
    here = PKG / "ocean_coupled"
    assert sorted(p.name for p in here.iterdir() if p.suffix == ".py") == [
        "__init__.py", "coupler.py", "package.py"]
    assert not list(here.rglob("*.cu")) and not list(here.rglob("*.cuh"))


def test_coupled_tape_planes_off_the_oceans_columns_are_the_atmospheres_own():
    """Off the ocean's columns (land, the closed polar cap) SST is the skin and ICECONC /
    ICETHICK the atmosphere's own sea ice: the engine's pictures saw 0 K and no Arctic ice there."""
    from arwen_global.ocean_coupled.coupler import tape_fields

    sst = np.array([[0.0, 271.5], [280.0, 0.0]])
    arrays = {"physics__ocean_coupled_tape_sst_k": sst,
              "physics__ocean_coupled_tape_ice_conc": np.array([[0.0, 0.9], [0.0, 0.0]]),
              "physics__ocean_coupled_tape_ice_thick_m": np.array([[0.0, 1.4], [0.0, 0.0]])}
    skin = np.array([[250.0, 260.0], [270.0, 300.0]])
    ice = np.array([[0.95, 0.5], [0.0, 0.0]])
    thick = np.array([[2.0, 1.0], [0.0, 0.0]])
    out = tape_fields(arrays, skin, ice, thick)
    np.testing.assert_array_equal(out["SST"], [[250.0, 271.5], [280.0, 300.0]])
    np.testing.assert_array_equal(out["ICECONC"], [[0.95, 0.9], [0.0, 0.0]])
    np.testing.assert_array_equal(out["ICETHICK"], [[2.0, 1.4], [0.0, 0.0]])
