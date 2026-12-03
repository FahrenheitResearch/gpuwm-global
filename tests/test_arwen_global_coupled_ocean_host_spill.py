"""The coupled ocean on a state the host tier holds (``--host-spill``).

When a run runs short of card memory the door's fallback parks the surface reservoirs
and the native physics namespace in pinned host memory (``spill.HostTier``), and every
reader reaches a parked plane through ``spill.resident`` and every writer through
``SpilledArray.store``.  The coupled ocean's atmosphere side read one parked plane by
subscript and wrote four in place, so a T127 ``tempo_edmf`` run coupled to the 0.25 degree
ocean on a 16 GB card stopped on its first step after the fallback with ``TypeError:
'SpilledArray' object is not subscriptable`` (the sea-ice skin, ``soil_temperature_k[0]``,
read every step), and the first coupling window would have stopped on ``does not support
item assignment`` (the sea-ice column, skin and snow depth written back each window).

These run the coupler's own step and its sea-ice write-back on the numpy backend twice,
once on resident planes and once on the same planes parked in a host tier, and require
the same bytes; and on resident planes they require the writes to stay in place, as the
shipped run does (no tier exists in a run that parks nothing, so no SpilledArray does).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from arwen_global.ocean_coupled import coupler as C
from arwen_global.spill import HostTier, spilled

NLAT, NLON, NSOIL, NICE = 6, 8, 4, 3

SURFACE = ("temperature_k", "sea_ice_fraction", "albedo", "emissivity", "soil_temperature_k")
AIR = ("swdown", "glw", "hfx", "qfx", "t2", "q2", "u10", "v10", "rainnc", "psfc")


def _planes(seed: int = 7) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)

    def plane(lo, hi, shape=(NLAT, NLON)):
        return rng.uniform(lo, hi, shape).astype(np.float32)

    ice = plane(0.0, 1.0)
    ice[:, : NLON // 2] = 0.0  # open water on half the columns, ice on the rest
    surface = {
        "temperature_k": plane(255.0, 300.0),
        "sea_ice_fraction": ice,
        "albedo": plane(0.06, 0.7),
        "emissivity": plane(0.95, 0.99),
        "soil_temperature_k": plane(250.0, 275.0, (NSOIL, NLAT, NLON)),
    }
    arrays = {
        "swdown": plane(0.0, 900.0), "glw": plane(200.0, 420.0),
        "hfx": plane(-50.0, 200.0), "qfx": plane(0.0, 1.0e-4),
        "t2": plane(250.0, 300.0), "q2": plane(1.0e-4, 2.0e-2),
        "u10": plane(-15.0, 15.0), "v10": plane(-15.0, 15.0),
        "rainnc": plane(0.0, 5.0), "psfc": plane(9.5e4, 1.03e5),
        "noah_tslb": plane(250.0, 275.0, (NSOIL, NLAT, NLON)),
        "noah_snowh": plane(0.0, 0.3),
    }
    return surface, arrays


def _state(*, parked: bool, seed: int = 7):
    surface, arrays = _planes(seed)
    tier = None
    if parked:
        tier = HostTier(np)
        surface = {k: tier.park(f"surface__{k}", v) for k, v in surface.items()}
        arrays = tier.hold("physics", arrays)
    meta = {C.METADATA_KEY: {"last_update_s": 0.0, "last_couple_s": 0.0, "acc_s": 0.0,
                             "couplings": 0, "seeded": ["rainnc"]}}
    state = SimpleNamespace(
        surface=SimpleNamespace(**surface),
        physics_state=SimpleNamespace(arrays=arrays, metadata=meta),
        time_s=300.0,
    )
    return state, tier


def _provider(monkeypatch):
    # The coupler picks the card's module for a parked plane when cupy imports; these run
    # the numpy backend, whose tier stages host copies.
    monkeypatch.setattr(C, "_module_of", lambda value: np)
    rng = np.random.default_rng(3)
    p = object.__new__(C.CoupledOceanIceProvider)
    p.shape = (NLAT, NLON)
    p.owned = rng.uniform(size=(NLAT, NLON)) > 0.25
    p._device = {}
    p.stats = {"planes_missing": []}
    p.coupling_s = 1.0e12  # accumulate only: no window ends in these steps
    ice = SimpleNamespace(
        tsfc_ice=rng.uniform(240.0, 271.0, NLAT * NLON),
        T_ice_k=rng.uniform(245.0, 271.0, (NICE, NLAT * NLON)),
        snow_depth=rng.uniform(0.0, 0.4, NLAT * NLON),
    )
    p.cpl = SimpleNamespace(ice_surface_fields=lambda ostate: vars(ice))
    return p


def _host_copy(state) -> dict:
    out = {f"surface__{k}": np.array(np.asarray(getattr(state.surface, k)), copy=True)
           for k in SURFACE}
    for k, v in state.physics_state.arrays.items():
        out[f"physics__{k}"] = np.array(np.asarray(v), copy=True)
    return out


def _same_bytes(a: dict, b: dict) -> list[str]:
    assert set(a) == set(b)
    return sorted(k for k in a if a[k].dtype != b[k].dtype or a[k].shape != b[k].shape
                  or a[k].tobytes() != b[k].tobytes())


def test_the_step_accumulation_reads_a_parked_soil_column(monkeypatch):
    """Every step reads the sea-ice skin (the soil column's top layer): a parked column is
    staged and cut on the card, and the accumulators are the resident run's bytes."""
    provider = _provider(monkeypatch)
    resident_state, _ = _state(parked=False)
    parked_state, tier = _state(parked=True)
    assert spilled(parked_state.surface.soil_temperature_k)
    for t in (300.0, 600.0, 900.0):
        resident_state.time_s = parked_state.time_s = t
        provider.advance(resident_state)
        provider.advance(parked_state)
    differing = _same_bytes(_host_copy(resident_state), _host_copy(parked_state))
    assert not differing, differing
    # the parked planes stayed parked, and were read through the tier
    for name in SURFACE:
        assert spilled(getattr(parked_state.surface, name)), name
    assert tier.stage_calls > 0


def test_the_sea_ice_write_back_replaces_parked_slots_through_the_tier(monkeypatch):
    """Each coupling window writes the ocean's ice back onto the atmosphere's sea-ice
    column, skin and Noah's layers and snow depth: a parked plane is replaced through the
    tier (its slot, its version moved) with the resident run's bytes."""
    provider = _provider(monkeypatch)
    rng = np.random.default_rng(11)
    fields_out = {"ice_frac": rng.uniform(0.0, 1.0, NLAT * NLON)}
    resident_state, _ = _state(parked=False)
    parked_state, _tier = _state(parked=True)
    handles = {k: getattr(parked_state.surface, k) for k in ("soil_temperature_k", "temperature_k")}
    handles.update({k: parked_state.physics_state.arrays[k] for k in ("noah_tslb", "noah_snowh")})
    versions = {k: h.version for k, h in handles.items()}
    before = _host_copy(resident_state)

    provider._sync_ice_surface(resident_state, None, fields_out, np)
    provider._sync_ice_surface(parked_state, None, fields_out, np)

    after = _host_copy(resident_state)
    assert _same_bytes(before, after), "the write-back changed nothing: the test proves nothing"
    differing = _same_bytes(after, _host_copy(parked_state))
    assert not differing, differing
    for name, handle in handles.items():
        now = (getattr(parked_state.surface, name, None)
               if name in SURFACE else parked_state.physics_state.arrays[name])
        assert now is handle and spilled(now), name
        assert handle.version == versions[name] + 1, name


def test_resident_planes_are_written_in_place_as_before(monkeypatch):
    """With nothing parked (every run whose plan parks nothing has no tier at all) the
    write-back is the in-place write it always was: the same array objects, new values."""
    provider = _provider(monkeypatch)
    rng = np.random.default_rng(11)
    fields_out = {"ice_frac": rng.uniform(0.0, 1.0, NLAT * NLON)}
    state, _ = _state(parked=False)
    objects = {k: getattr(state.surface, k) for k in ("soil_temperature_k", "temperature_k")}
    objects.update({k: state.physics_state.arrays[k] for k in ("noah_tslb", "noah_snowh")})
    provider._sync_ice_surface(state, None, fields_out, np)
    for name, obj in objects.items():
        now = getattr(state.surface, name) if name in SURFACE else state.physics_state.arrays[name]
        assert now is obj, name
        assert not spilled(now), name


def test_a_run_that_parks_nothing_makes_no_tier(monkeypatch):
    """``runner`` gives a model its host tier only when the plan parks a slice: with
    ``host_spill = "off"`` nothing is parked and no SpilledArray exists to reach the
    coupler, so the default run's arithmetic is the expression it was."""
    from arwen_global import runner, spill

    made = []
    real_init = spill.SpilledArray.__init__

    def counting_init(self, *a, **k):
        made.append(a[0] if a else k.get("name"))
        real_init(self, *a, **k)

    monkeypatch.setattr(spill.SpilledArray, "__init__", counting_init)
    model = SimpleNamespace(host_tier=None)
    bundle = object()
    cfg = SimpleNamespace(host_spill="off")
    assert runner.attach_host_tier(cfg, model, bundle) is bundle
    assert model.host_tier is None and not made
