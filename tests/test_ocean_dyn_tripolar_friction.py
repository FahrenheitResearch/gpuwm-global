# SPDX-License-Identifier: Apache-2.0
"""The 1 degree tripolar grid's GFSv17-class lateral friction (driver.gfsv17_settings).

THE BREAKAGE THIS PREVENTS: the 1 degree tripolar grid ran the quarter degree's lateral friction alone
(biharmonic Smagorinsky, a 50 m2 s-1 Laplacian floor, no Laplacian Smagorinsky).  Nothing damped the flow the
momentum advection drove through a corner of the Canadian Arctic Archipelago's channels at the grid's 30 km
cells, and from day 10 of the 1 degree run from 2026-10-15 a surface jet grew near 76N 275-278E (Jones Sound)
to 3.5 m s-1 by day 13 and 6.6 m s-1 by day 18, in every numerics, in 0.5.1 as published and with the sea ice
off.  With the Laplacian Smagorinsky of the package's 1 degree configuration (visc_smag 2.0) the same 30 days
stay under 1.4 m s-1 everywhere.  The quarter degree keeps its own settings, and the ocean-only run and both
coupled doors take the same values."""
from __future__ import annotations

from types import SimpleNamespace

from arwen_global.ocean_dyn import driver
from arwen_global.ocean_dyn.exchange import coupled_params
from arwen_global.ocean_dyn.model import OceanParams
from arwen_global.ocean_dyn.tripolar import idealized_tripolar


def test_the_quarter_degree_keeps_its_settings():
    assert driver.gfsv17_settings(SimpleNamespace(nx=1440)) == driver.GFSV17_PARAMS
    assert driver.GFSV17_PARAMS["visc_smag"] == 0.0


def test_the_1_degree_run_and_the_coupled_ocean_take_the_laplacian_smagorinsky():
    g = idealized_tripolar(nx=360, ny_south=2, ny_merc=4, ny_bipolar=4, nz=2, depth_m=500.0)
    p = driver.gfsv17_params(g, "mevp_5cat")
    assert p.visc_smag == OceanParams().visc_smag == 2.0
    assert coupled_params(g, 900.0).visc_smag == 2.0
    # everything else is the GFSv17 class's
    for k, v in driver.GFSV17_PARAMS.items():
        if k != "visc_smag":
            assert getattr(p, k) == v, k
