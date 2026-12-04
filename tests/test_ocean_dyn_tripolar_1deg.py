"""``gpuwm-global ocean build-grid --kind tripolar_1deg`` (experimental).

THE BREAKAGE THIS PREVENTS: the 1 degree tripolar grid (360 x 270 x 75), the only tripolar ocean that fits beside a
60 km atmosphere on a 32 GB card, had no command: every coupled hex run used one built by a lane's own Python, which a
user cannot rebuild.  The kind must give that grid, and must not move the quarter-degree one.

The byte comparison against the lane's grid needs ETOPO 2022 60 s (bed and surface) and the lane's file: set
ARWEN_TEST_ETOPO_DIR and ARWEN_TEST_TRIPOLAR1_GRID; without them only the command's wiring is checked.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest


def test_the_kind_is_a_choice_and_names_the_1_degree_counts():
    import argparse

    from arwen_global.ocean_dyn import cli, tripolar

    p = argparse.ArgumentParser()
    cli.add_arguments(p)
    a = p.parse_args(["build-grid", "--etopo-bed", "b.nc", "--out", "g.npz", "--kind", "tripolar_1deg"])
    assert a.kind == "tripolar_1deg"
    assert tripolar.TRIPOLAR_1DEG == {"nx": 360, "ny_south": 31, "ny_merc": 172, "ny_bipolar": 67}
    # the quarter-degree kind is unchanged: its counts stay the module defaults
    assert (tripolar.GFSV17_NX, tripolar.GFSV17_NY_SOUTH, tripolar.GFSV17_NY_MERC, tripolar.GFSV17_NY_BIPOLAR) == \
        (1440, 124, 690, 266)


def test_the_command_builds_the_lanes_grid_byte_for_byte(tmp_path):
    etopo, ref = os.environ.get("ARWEN_TEST_ETOPO_DIR"), os.environ.get("ARWEN_TEST_TRIPOLAR1_GRID")
    if not etopo or not ref:
        pytest.skip("ARWEN_TEST_ETOPO_DIR and ARWEN_TEST_TRIPOLAR1_GRID not set")
    import argparse

    from arwen_global.ocean_dyn import cli

    p = argparse.ArgumentParser()
    cli.add_arguments(p)
    out = tmp_path / "grid-tripolar1.npz"
    a = p.parse_args(["build-grid", "--etopo-bed", str(Path(etopo) / "ETOPO_2022_v1_60s_N90W180_bed.nc"),
                      "--etopo-surface", str(Path(etopo) / "ETOPO_2022_v1_60s_N90W180_surface.nc"),
                      "--out", str(out), "--kind", "tripolar_1deg"])
    assert cli.main(a) == 0
    got, want = np.load(out), np.load(ref)
    assert sorted(got.files) == sorted(want.files)
    differ = [k for k in want.files if want[k].tobytes() != got[k].tobytes() or want[k].shape != got[k].shape]
    assert differ == [], differ
