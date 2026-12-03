"""The dynamic ocean on the card with the host tier holding the persistent state.

``--host-spill on`` parks the physics namespace -- the dynamic ocean's SST plane among it --
in pinned host memory, and every reader reaches a parked plane through ``spill.resident``.
The coupling hour handed the parked SST plane straight to the card's ``where`` when it set
the slab temperature on the ocean's columns, which the card refuses (a numpy run reads the
host copy and never shows it; MEASURED on the card: ``TypeError: Unsupported type
<class 'arwen_global.spill.SpilledArray'>``).  The T3 reference smoke under the dynamic
ocean, on the cupy backend, with the tier on (and the coupling hour handed its planes
parked, as a native run's namespace is) and off: every checkpoint array and the physics
metadata equal byte for byte.  Its own module because the suite marks every test of a module that
opens a device (tests/conftest.py); the fixtures are test_arwen_global_ocean_dynamic.py's.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib

import pytest

from arwen_global.boundary_options import OceanOptions, SeaIceOptions
from arwen_global.ocean_dyn.model import OceanParams


@pytest.mark.gpu
def test_a_dynamic_card_run_with_the_host_tier_on_is_the_run_with_it_off(tmp_path, monkeypatch):
    pytest.importorskip("cupy")
    import test_arwen_global_ocean_coupling as slabtest
    from test_arwen_global_ocean_dynamic import _dynamic_files

    from arwen_global import ocean_qflux
    from arwen_global.config import load_config
    from arwen_global.ocean_dyn import coupler
    from arwen_global.ocean_dyn.grid import sha256_of
    from arwen_global.runner import run

    monkeypatch.setattr(coupler, "params_from_options",
                        lambda options: OceanParams(dt=20.0, substeps=4))
    start = datetime(2026, 1, 16, 11, 59, 20, tzinfo=timezone.utc)
    base = load_config(slabtest.SMOKE)
    grid, sst, ice = slabtest._smoke_climatology(tmp_path, base.truncation, base.dealias_factor)
    clim = slabtest._climatology(tmp_path, grid, sst=sst, ice=ice)
    qpath = tmp_path / "q.npz"
    qpath.write_bytes(b"test q-flux")
    qsha = hashlib.sha256(b"test q-flux").hexdigest()
    shape = (int(grid.nlat), int(grid.nlon))
    monkeypatch.setattr(ocean_qflux, "load_qflux",
                        lambda path: slabtest.FakeQFlux(shape, flux=-20.0, sha256=qsha))
    grid_path, init_path = _dynamic_files(tmp_path)
    options = OceanOptions(
        declared=True, implicit=False, mode="dynamic", climatology=str(clim.path),
        climatology_sha256=clim.sha256, slab_qflux=str(qpath), slab_qflux_sha256=qsha,
        slab_depth=10.0, slab_relaxation_days=None, anomaly_reference="start",
        anomaly_truncation=None, dynamic_grid=str(grid_path),
        dynamic_grid_sha256=sha256_of(grid_path), dynamic_initial=str(init_path),
        dynamic_initial_sha256=sha256_of(init_path),
        sea_ice=SeaIceOptions(mode="match", record_interval_hours=1.0, new_ice_thickness_m=0.5))
    cfg = replace(slabtest._smoke(tmp_path, monkeypatch, start, options, "float32"), backend="cupy")
    import cupy as cp

    from arwen_global.spill import HostTier, spilled

    # The T3 smoke's reference physics does not hand its namespace back through the tier, so
    # the coupling hour would never see a parked plane here.  In a native run the tier holds
    # the whole namespace after every physics call; the coupling hour is given exactly that:
    # its own planes parked (a copy, so the bytes are the resident run's).
    park = {"on": False}
    tier = HostTier(cp)
    seen = []
    real_couple = coupler.DynamicOceanProvider._couple

    def couple(self, state, xp, t):
        arrays = state.physics_state.arrays
        if park["on"]:
            for name in [n for n in arrays if n.startswith(coupler.PREFIX) or n == coupler.SLAB_TEMPERATURE]:
                if arrays[name] is not None and not spilled(arrays[name]):
                    arrays[name] = tier.park(f"physics__{name}", arrays[name])
        seen.append(spilled(arrays.get(coupler.PREFIX + "sst_atm")))
        return real_couple(self, state, xp, t)

    monkeypatch.setattr(coupler.DynamicOceanProvider, "_couple", couple)
    off, on = tmp_path / "off", tmp_path / "on"
    run(replace(cfg, host_spill="off"), off)
    assert seen and not any(seen)
    seen.clear()
    park["on"] = True
    result = run(replace(cfg, host_spill="on"), on)
    assert seen and all(seen), seen
    assert result["host_spill"]["enabled"] and result["host_spill"]["parked_arrays"] > 0, result["host_spill"]
    meta, _arrays = slabtest._same_checkpoints(off / "arwen_global_step00000008.npz",
                                               on / "arwen_global_step00000008.npz")
    # advances at t = 10 .. 70 s: couplings at 20, 40 and 60 s
    assert meta["physics_metadata"][coupler.METADATA_KEY]["couplings"] == 3
