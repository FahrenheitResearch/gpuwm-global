"""The experimental tempo_edmf suite through the front door, on a card, at T127.

The shipped day ``arwen_global_gdas_t127_tempo_edmf_24h`` is run the way a
user runs it, ``gpuwm-global run CONFIG``, for its first half hour (six
300 s steps, ``--until-s 1800``), from a real GDAS analysis at the shape it
ships at (T127 L40, 384 x 192).  The test checks that the run passes its own
gates, that its receipt names the suite and the components that ran, that
the engine's Noah-MP state was allocated, that the SAS and NSCV cloud-base
planes exist, and that nothing in the checkpoint is non-finite.

What it needs, named so a skip says what is missing:

* ``ARWEN_GLOBAL_TEST_ANALYSIS``: a GDAS ``pgrb2.0p25.f000`` file (any
  cycle; the run follows its valid time);
* and either ``ARWEN_GLOBAL_TEST_STATICS_DIR``, a statics cache directory
  that holds this grid's land-surface and orographic caches, or
  ``ARWEN_GLOBAL_TEST_GEOG_ROOT``, a WPS_GEOG archive to build them from
  into the test's own folder.

A toy planet cannot stand in: the GSL drag needs the sub-grid orography and
Noah-MP the land categories, which only real statics carry.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cupy")

from arwen_global import cli  # noqa: E402
from arwen_global.configs_dir import config_root  # noqa: E402
from arwen_global.physics.native_options import NativePhysicsOptions  # noqa: E402
from arwen_global.physics.native_suite import native_component_order  # noqa: E402
from arwen_global.physics.physics_suites import PHYSICS_SUITES  # noqa: E402

pytestmark = pytest.mark.gpu

DAY = "arwen_global_gdas_t127_tempo_edmf_24h"
ORDER = ["rrtmgp", "sfclay", "noahmp", "satmedmf_fp64", "gfs-sas", "nscv", "tempo"]


def _inputs():
    analysis = os.environ.get("ARWEN_GLOBAL_TEST_ANALYSIS", "").strip()
    statics = os.environ.get("ARWEN_GLOBAL_TEST_STATICS_DIR", "").strip()
    geog = os.environ.get("ARWEN_GLOBAL_TEST_GEOG_ROOT", "").strip()
    if not analysis or not Path(analysis).is_file():
        pytest.skip("set ARWEN_GLOBAL_TEST_ANALYSIS to a GDAS pgrb2.0p25.f000 file")
    if not (statics and Path(statics).is_dir()) and not (geog and Path(geog).is_dir()):
        pytest.skip("set ARWEN_GLOBAL_TEST_STATICS_DIR (a T127 statics cache) or "
                    "ARWEN_GLOBAL_TEST_GEOG_ROOT (a WPS_GEOG archive)")
    return Path(analysis), (Path(statics) if statics else None), (Path(geog) if geog else None)


def _config(tmp_path: Path, analysis: Path, cache_dir: Path, geog: Path | None) -> Path:
    text = (config_root() / f"{DAY}.toml").read_text(encoding="utf-8")
    old = 'analysis_grib = "cases/baseline-2026090100/gdas.t00z.pgrb2.0p25.f000"'
    assert old in text
    text = text.replace(old, f"analysis_grib = {json.dumps(analysis.as_posix())}")
    # The run follows the analysis' own valid time.
    text = text.replace('start_time_utc = "2026-09-01T00:00:00Z", ', "")
    table = f"\n[statics]\ncache_dir = {json.dumps(cache_dir.as_posix())}\n"
    if geog is not None:
        table += f"geog_root = {json.dumps(geog.as_posix())}\n"
    path = tmp_path / f"{DAY}.toml"
    path.write_text(text + table, encoding="utf-8")
    return path


def _metadata(arrays: dict) -> dict:
    raw = arrays["__metadata__"]
    text = (str(raw.item()) if raw.dtype.kind in "US"
            else bytes(np.ascontiguousarray(raw)).decode("utf-8"))
    return json.loads(text)


def test_the_t127_suite_day_runs_its_first_half_hour_through_the_door(tmp_path):
    analysis, statics, geog = _inputs()
    cache_dir = statics if statics is not None else tmp_path / "statics"
    config = _config(tmp_path, analysis, cache_dir, geog)
    if statics is None:
        cache_dir.mkdir()
        assert cli.main(["statics", str(config)]) == 0
        assert cli.main(["statics", str(config), "--orographic"]) == 0
    outdir = tmp_path / "run"
    assert cli.main(["run", str(config), "--outdir", str(outdir), "--until-s", "1800"]) == 0
    receipt = json.loads((outdir / "arwen-global-receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "pass", receipt.get("error_message")
    # The receipt carries the options' identity, which leaves out an option
    # at the value every earlier checkpoint ran (nonorographic_gwd = "none");
    # rebuilt, it is the suite's whole row.
    options = receipt["physics_identity"]["options"]
    assert options["suite"] == "tempo_edmf"
    rebuilt = NativePhysicsOptions.from_mapping(dict(options))
    for name, value in PHYSICS_SUITES["tempo_edmf"].members.items():
        assert getattr(rebuilt, name) == value, name
    assert list(native_component_order(rebuilt)) == ORDER
    # The SAS class is resolved through the runtime's module table, which the
    # receipt records with its origin and hash.
    assert receipt["physics_modules"]["gpuwm.core.sas"]["origin"] == "engine"
    gates = {name: gate for name, gate in receipt["gates"].items()
             if isinstance(gate, dict) and "passed" in gate}
    assert gates and all(gate["passed"] for gate in gates.values()), gates

    last = sorted(outdir.glob("arwen_global_step*.npz"))[-1]
    with np.load(last, allow_pickle=False) as archive:
        arrays = {key: np.array(archive[key]) for key in archive.files}
    noahmp = [k for k in arrays if re.search(r"noahmp_", k)]
    assert noahmp, sorted(arrays)[:40]
    assert any("sas_hbot" in k for k in arrays) and any("sas_htop" in k for k in arrays)
    for key, value in arrays.items():
        if key != "__metadata__" and value.dtype.kind in "fc":
            assert np.isfinite(value).all(), key
    assert _metadata(arrays)  # the checkpoint carries its physics metadata
