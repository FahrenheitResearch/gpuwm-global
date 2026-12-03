"""Noah-MP under latitude bands reads its own band's solar geometry.

The native runtime builds Noah-MP's solar geometry (the latitude and
longitude planes it reads XLAT and COSZIN from) once, from the rows of the
batch it is first handed.  Under latitude bands that is the FIRST band, and
until 0.5.0's band fix the geometry was held on the runtime rather than in
the per-band cache, so every other band ran its land on the first band's
latitudes and cosine of the zenith: a banded run's land surface was not the
resident run's (measured on the T127 ``tempo_edmf`` day, 1 band against 8,
usable/band-invariance.md).

BAND-NMP-1 drives the whole shipped step with the native suite on the numpy
backend (the PHYS-1 harness of test_arwen_global_physics_bands.py) under
``land_surface = "noahmp"``, with the engine's Noah-MP module replaced by a
column-local double whose land step writes a function of each column's own
latitude and zenith cosine into the skin, and requires every array of the
advanced bundle, byte for byte, at 2, 4 and 8 bands.  It fails on the
candidate before the fix (every band after the first takes the first band's
latitudes).  BAND-NMP-2 holds the cache itself: one geometry per band, each
built from that band's own rows.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from arwen_global.configs_dir import config_root as _shipped_configs
from arwen_global.config import load_config
from arwen_global.physics.native_suite import ArwenCudaColumnSuite
from arwen_global.runner import build_model_and_cold_state
from test_arwen_global_level5_native import _options
from test_arwen_global_physics_bands import _band_fakes, _inventory

CONFIG = str(_shipped_configs() / "arwen_global_t21_baroclinic_ten_day.toml")


def _fake_noahmp(seen: list):
    """A column-local Noah-MP double: its land step warms each column's skin
    by a function of that column's latitude (XLAT) and zenith cosine, the two
    planes the geometry carries, so a band handed another band's geometry
    writes another band's numbers."""
    fake = ModuleType("gpuwm.core.noahmp_runtime")
    fake.NOAHMP_STATE_2D = ("wslakexy",)
    fake.NOAHMP_STATE_INT_2D = ()
    fake.NOAHMP_STATE_SNOW_3D = ()
    fake.NOAHMP_STATE_SNOWSOIL_3D = ()
    fake.NOAHMP_DIAGNOSTICS_2D = ()

    class NoahmpRuntimeParameters:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class NoahmpSolarGeometry:
        def __init__(self, start_time, latitude_deg, longitude_deg):
            self.start_time = start_time
            self.latitude_deg = np.ascontiguousarray(latitude_deg, dtype=np.float32)
            self.longitude_deg = np.ascontiguousarray(longitude_deg, dtype=np.float32)

        def cosz(self, time_s):
            hour = np.float32(2.0 * np.pi * float(time_s) / 86400.0)
            return np.cos(np.deg2rad(self.latitude_deg)) * np.cos(
                np.deg2rad(self.longitude_deg) + hour)

    def noahmp_cold_start(fields, *, params, dzs):
        return None

    def noahmp_lsm_step(fields, atmo, *, params, geometry, precipitation, coszen,
                        dt, **kwargs):
        land = int(np.count_nonzero(np.asarray(fields["xland"]) < 1.5))
        seen.append((geometry.latitude_deg.shape, land))
        lat = np.asarray(geometry.latitude_deg, dtype=np.float32)
        warm = np.float32(1.0e-3) * lat + np.float32(1.0e-2) * np.asarray(coszen, np.float32)
        fields["tsk"][...] = fields["tsk"] + warm.astype(fields["tsk"].dtype)
        fields["hfx"][...] = fields["hfx"] + warm.astype(fields["hfx"].dtype)

    fake.NoahmpRuntimeParameters = NoahmpRuntimeParameters
    fake.NoahmpSolarGeometry = NoahmpSolarGeometry
    fake.SurfacePrecipitationForcing = lambda **kwargs: SimpleNamespace(**kwargs)
    fake.noahmp_cold_start = noahmp_cold_start
    fake.noahmp_lsm_step = noahmp_lsm_step
    return fake


@pytest.fixture
def noahmp(monkeypatch):
    seen: list = []
    fake = _fake_noahmp(seen)
    monkeypatch.setitem(sys.modules, "gpuwm.core.noahmp_runtime", fake)
    core = sys.modules.get("gpuwm.core")
    if core is not None:
        monkeypatch.setattr(core, "noahmp_runtime", fake, raising=False)
    return seen


def _stepped(bands: int, steps: int = 2):
    cfg = replace(load_config(CONFIG), latitude_bands=bands, host_spill="off")
    model, state = build_model_and_cold_state(cfg)
    options = {**_options(), "land_surface": "noahmp"}
    model.physics = ArwenCudaColumnSuite(options, array_module=np, modules=_band_fakes())
    assert model.pipeline.bands == bands
    # The engine's NOAHMP_INIT is not part of the double: the cold start's
    # one-time store booking would price this float64 T21 state's soil
    # against its float32 copy, which the real init clamps and the double
    # does not.  The land step under test runs on every due call either way.
    state.physics_state.metadata["noahmp_cold_started"] = True
    for _ in range(steps):
        state, _metrics = model.step(state, cfg.dt_s)
    return model, state


#: T21's 33 rows: three bands are three equal bands of 11 rows, where the
#: first band's geometry fits every other band and the defect is silent
#: (as at T127 and T255 with 8 bands); 2, 4 and 8 give unequal bands, where
#: it was a shape error.
@pytest.mark.parametrize("bands", [2, 3, 4, 8])
def test_band_nmp_1_noahmp_banded_is_noahmp_resident(noahmp, bands):
    resident_model, resident = _stepped(1)
    calls_resident = len(noahmp)
    banded_model, banded = _stepped(bands)
    # The double ran, on land, in every band of every due call.
    assert calls_resident > 0 and all(land > 0 for _, land in noahmp[:calls_resident])
    assert len(noahmp) - calls_resident == bands * calls_resident
    a = _inventory(resident_model, resident)
    b = _inventory(banded_model, banded)
    assert sorted(a) == sorted(b)
    differing = [name for name in a if a[name] != b[name]]
    assert differing == [], f"bands={bands}: {differing}"


def test_band_nmp_2_one_geometry_per_band_from_its_own_rows(noahmp):
    model, _state = _stepped(4, steps=1)
    runtime = model.physics._runtime
    nlat = model.transform.grid.nlat
    latitude = np.asarray(model.transform.grid.latitude_deg, dtype=np.float32)
    keys = sorted(k for k in runtime._bands if k is not None)
    assert keys == [(s.start, s.stop) for s in model.pipeline.slices()]
    geometries = {key: runtime._bands[key].noahmp_geometry for key in keys}
    assert len({id(g) for g in geometries.values()}) == len(keys)
    for (start, stop), geometry in geometries.items():
        assert geometry.latitude_deg.shape[0] == stop - start
        np.testing.assert_array_equal(geometry.latitude_deg[:, 0], latitude[start:stop])
    assert sum(g.latitude_deg.shape[0] for g in geometries.values()) == nlat
