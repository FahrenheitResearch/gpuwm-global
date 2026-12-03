# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The tripolar start's RTOFS source row (experimental, opt-in): RTOFS as converted by gpuwm-ocean
enters the start where GODAS does, with gpuwm-ocean's water rule; GODAS stays the default."""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pytest

pytest.importorskip("gpuwm_ocean")


def _converted(tmp_path, ny=8, nx=16):
    from gpuwm_ocean.data import rtofs as R

    d = tmp_path / "20261120" / "rtofs" / R.OUT
    d.mkdir(parents=True)
    ze = np.array([0.0, 5.0, 10.0, 50.0])
    nb = ze.size - 1
    area = np.full((ny, nx), 1.0e9)
    vol = area[None] * np.diff(ze)[:, None, None] * np.ones((nb, ny, nx))
    vol[:, :, 0] = 0.0          # a land column
    vol[2, 3, 5] = 0.0          # a column whose water ends above the deepest bin
    T = np.broadcast_to(np.array([20.0, 15.0, 4.0])[:, None, None], vol.shape).astype(np.float32).copy()
    S = np.full(vol.shape, 35.0, dtype=np.float32)
    T[vol == 0] = np.nan
    S[vol == 0] = np.nan
    ssh = np.where(vol[0] > 0, 0.25, np.nan).astype(np.float32)
    wet = (vol[0] > 0).astype(np.float32)
    for k, v in {"vol": vol, "T": T, "S": S, "u": np.zeros_like(T), "v": np.zeros_like(T), "zedges": ze,
                 "ssh": ssh, "ice_conc": np.zeros((ny, nx), np.float32),
                 "ice_thick": np.zeros((ny, nx), np.float32), "wet": wet, "area": area * wet}.items():
        np.save(d / f"{k}.npy", v)
    (d / "meta.json").write_text(json.dumps({"format": R.FORMAT}))
    return tmp_path / "20261120"


def test_the_rtofs_row_takes_rtofs_water_by_gpuwm_oceans_rule(tmp_path):
    from arwen_global.ocean_dyn.tripolar_case import rtofs_source

    src = rtofs_source(_converted(tmp_path))
    assert src["name"] == "RTOFS"
    pot, salt = src["acc"]["POT"], src["acc"]["SALTY"]
    assert pot.shape == (3, 8, 16)
    np.testing.assert_allclose(src["z"], [2.5, 7.5, 30.0])
    np.testing.assert_allclose(src["lat"], -90.0 + 22.5 * (np.arange(8) + 0.5))
    np.testing.assert_allclose(src["lon"], 22.5 * (np.arange(16) + 0.5))
    assert np.isnan(pot[:, :, 0]).all() and np.isnan(salt[:, :, 0]).all()     # land is no water
    assert np.isnan(pot[2, 3, 5]) and pot[1, 3, 5] == 15.0                      # bin with no water
    assert np.isnan(src["acc"]["SSHG"][:, 0]).all() and src["acc"]["SSHG"][0, 1] == pytest.approx(0.25)
    assert "rtofs" in src["prov"] and src["prov"]["rtofs"]["files"]


def test_the_rtofs_start_needs_its_folder_and_godas_stays_the_default(tmp_path):
    from arwen_global.ocean_dyn import tripolar_case as tc

    with pytest.raises(SystemExit, match="--rtofs-dir"):
        tc.build_init(object(), valid=datetime(2026, 11, 20), woa_dir=tmp_path, out_path=tmp_path / "x",
                      source="rtofs")
    with pytest.raises(SystemExit, match="unknown tripolar start source"):
        tc.build_init(object(), valid=datetime(2026, 11, 20), woa_dir=tmp_path, out_path=tmp_path / "x",
                      source="hycom")
    import inspect

    assert inspect.signature(tc.build_init).parameters["source"].default == "godas"


def test_rtofs_is_refused_on_the_stage1_grid(tmp_path):
    from arwen_global.ocean_dyn.init import build_init

    class Grid:
        tripolar = False

    with pytest.raises(SystemExit, match="tripolar-grid start only"):
        build_init(Grid(), valid=datetime(2026, 11, 20), godas_dir=tmp_path, woa_dir=tmp_path,
                   out_path=tmp_path / "x", source="rtofs")


def test_the_cli_default_start_is_godas():
    import argparse

    from arwen_global.ocean_dyn.cli import add_arguments

    p = argparse.ArgumentParser()
    add_arguments(p)
    a = p.parse_args(["build-init", "--grid", "g", "--valid", "2026112000", "--woa-dir", "w", "--out", "o"])
    assert a.start == "godas" and a.rtofs_dir is None
