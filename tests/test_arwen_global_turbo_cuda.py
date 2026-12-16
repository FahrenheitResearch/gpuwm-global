"""The experimental fast parts against the default forms they stand beside.

Each part (arwen_global.turbo) computes what the default computes with
another summation order, contraction or precision, so it is held to the
default within a stated tolerance on an operational-size operand, never to
its bits; the default itself is pinned elsewhere.  The tolerances are the
float32 rounding of the quantity, not a forecast-skill bar.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.local_gpu import NO_LOCAL_GPU_ENV, no_local_gpu

from arwen_global import positivity_cuda, turbo


@pytest.fixture(scope="module")
def cupy():
    module = pytest.importorskip("cupy")
    if no_local_gpu():
        pytest.skip(f"{NO_LOCAL_GPU_ENV} is set: no device")
    try:
        module.zeros(1)
    except Exception as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"no usable CUDA device: {exc}")
    return module


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    # The reference is every part's earlier path (the four default parts at
    # 0); a test turns its part on with 1.
    monkeypatch.delenv(turbo.UMBRELLA, raising=False)
    for variable, _what in turbo.PARTS.values():
        monkeypatch.setenv(variable, "0")
    monkeypatch.setattr(turbo, "_EARLIER_PATH", False)


def _relative(a, b):
    """Largest difference over the largest magnitude (real or complex,
    host or device)."""
    a = a.get() if hasattr(a, "get") else np.asarray(a)
    b = b.get() if hasattr(b, "get") else np.asarray(b)
    a = a.astype(np.complex128 if np.iscomplexobj(a) else np.float64)
    b = b.astype(np.complex128 if np.iscomplexobj(b) else np.float64)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-30))


def test_the_turbo_spectral_contraction_is_the_default_at_float32_rounding(
        cupy, monkeypatch):
    from arwen_global.spectral.transform import SphericalHarmonicTransform

    transform = SphericalHarmonicTransform.create(
        255, backend="cupy", precision="float32")
    rng = np.random.default_rng(1)
    shape = (6, 40, transform.grid.nlat, transform.grid.nlon)
    field = cupy.asarray(np.cumsum(rng.standard_normal(shape), axis=-1)
                         .astype(np.float32))
    default_coeff = transform.forward(field)
    default_grid = transform.inverse(default_coeff)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_SPECTRAL", "1")
    turbo_coeff = transform.forward(field)
    turbo_grid = transform.inverse(default_coeff)
    assert _relative(turbo_coeff, default_coeff) < 1e-5
    assert _relative(turbo_grid, default_grid) < 1e-5
    # The m = 0 column comes back real, as the default's join stores it.
    assert float(cupy.max(cupy.abs(turbo_coeff[..., :, 0].imag))) == 0.0


def test_the_turbo_spectral_contraction_refuses_a_table_split_by_order(cupy, monkeypatch):
    from arwen_global.spectral.transform import BandedLegendreTable, SphericalHarmonicTransform

    transform = SphericalHarmonicTransform.create(63, backend="cupy", precision="float32")
    field = cupy.ones((2, transform.grid.nlat, transform.grid.nlon), dtype=cupy.float32)
    monkeypatch.setattr(BandedLegendreTable, "orders_held", property(lambda self: 32))
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_SPECTRAL", "1")
    with pytest.raises(turbo.TurboRefused, match="holds 32 of the 64 orders"):
        transform.forward(field)


def _band_filler(cupy):
    from arwen_global.dynamics import MoistHybridModel

    class _Recorder:
        def __init__(self):
            self.calls = []

        def add_band(self, *args):
            self.calls.append(args)

    fake = SimpleNamespace(
        transform=SimpleNamespace(backend=SimpleNamespace(xp=cupy)),
        _borrow_from_neighbours=MoistHybridModel._borrow_from_neighbours,
    )
    fake._fill_column_holes_band_turbo = (
        lambda *a: MoistHybridModel._fill_column_holes_band_turbo(fake, *a))

    def fill(q, dp):
        accumulators = {name: _Recorder() for name in (
            "created", "unfillable", "neighbour", "rescale", "levels")}
        filled = MoistHybridModel._fill_column_holes_band(
            fake, q, dp, accumulators, slice(0, q.shape[1]))
        return filled, accumulators
    return fill


def test_the_turbo_hole_filler_is_the_default_filler(cupy, monkeypatch):
    rng = np.random.default_rng(3)
    shape = (40, 384, 768)
    q = rng.uniform(0.0, 1e-2, shape).astype(np.float32)
    q[:6] *= 1e-4
    # Spectral ringing: negative lobes in a fifth of the upper columns.
    q[:6] -= rng.uniform(0.0, 2e-6, (6, 384, 768)).astype(np.float32) * (
        rng.uniform(size=(1, 384, 768)) < 0.2)
    dp = rng.uniform(200.0, 3000.0, shape).astype(np.float32)
    q_d, dp_d = cupy.asarray(q), cupy.asarray(dp)
    fill = _band_filler(cupy)
    want, want_acc = fill(q_d, dp_d)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_POSITIVITY", "1")
    got, got_acc = fill(q_d, dp_d)
    got, want = cupy.asnumpy(got), cupy.asnumpy(want)
    assert float(got.min()) >= 0.0
    assert _relative(got, want) < 1e-5
    # Each column's water is the default's, to float32 summation.
    column_got = (got.astype(np.float64) * dp).sum(axis=0)
    column_want = (want.astype(np.float64) * dp).sum(axis=0)
    assert _relative(column_got, column_want) < 1e-5
    for name in ("created", "unfillable", "neighbour"):
        (_rows, a), = got_acc[name].calls
        (_rows, b), = want_acc[name].calls
        assert _relative(cupy.asnumpy(a), cupy.asnumpy(b)) < 1e-4, name


def test_the_turbo_level_water_rows_are_the_default_rows(cupy):
    rng = np.random.default_rng(5)
    shape = (40, 384, 768)
    arrays = [cupy.asarray(rng.uniform(0.0, 1e-3, shape).astype(np.float32))
              for _ in range(6)]
    dp = cupy.asarray(rng.uniform(200.0, 3000.0, shape).astype(np.float32))
    got = positivity_cuda.level_water_mass_rows(cupy, arrays[0], arrays[1:], dp)
    condensate = sum(arrays[1:])
    want = cupy.mean(cupy.stack([arrays[0], condensate]) * dp, axis=-1)
    assert got.shape == want.shape
    assert _relative(cupy.asnumpy(got), cupy.asnumpy(want)) < 1e-5


@pytest.mark.parametrize("scheme", ["bermejo_conde", "mass_proportional", "none"])
def test_the_turbo_tracer_fixer_closes_the_mass_the_default_closes(
        cupy, monkeypatch, scheme):
    from arwen_global.semilag.interpolate import Stencil, gather_batch, zero_stencil
    from arwen_global.semilag.tables import SphericalGridTables
    from arwen_global.semilag.tracers import area_weights, fix_mass
    from arwen_global.spectral.transform import SphericalHarmonicTransform

    transform = SphericalHarmonicTransform.create(
        127, backend="cupy", precision="float32")
    tables = SphericalGridTables.create(transform.grid, xp=cupy, dtype=np.float32)
    nlev = 40
    zero = zero_stencil(tables, nlev, xp=cupy, dtype=np.float32)
    dphi = float(tables.lat_ext_host[3] - tables.lat_ext_host[2])
    stencil = Stencil(xi=zero.xi + 0.37, phi=zero.phi + 0.21 * dphi,
                      level=cupy.clip(zero.level + 0.3, 0.0, nlev - 1.0),
                      tables=tables)
    rng = np.random.default_rng(11)
    shape = (nlev, transform.grid.nlat, transform.grid.nlon)
    before = {}
    for name, scale in (("qc", 1e-4), ("qr", 1e-5), ("qi", 1e-6)):
        blob = np.maximum(np.cumsum(rng.standard_normal(shape), axis=2), 0.0)
        before[name] = cupy.asarray((blob * scale).astype(np.float32))
    advected = dict(zip(before, gather_batch(list(before.values()), stencil)))
    dp = cupy.asarray(rng.uniform(200.0, 3000.0, shape).astype(np.float32))
    dp_after = dp * cupy.float32(1.0001)
    kwargs = dict(scheme=scheme, stencil=stencil)
    want, want_marks = fix_mass(dict(advected), before, dp, dp_after, transform, **kwargs)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_TRACER_FIXER", "1")
    got, got_marks = fix_mass(dict(advected), before, dp, dp_after, transform, **kwargs)
    assert set(got_marks) == set(want_marks)
    cell = area_weights(transform)
    for name in before:
        target = float(cupy.sum(before[name].astype(cupy.float64) * dp * cell))
        closed = float(cupy.sum(got[name].astype(cupy.float64) * dp_after * cell))
        assert float(cupy.min(got[name])) >= 0.0
        if scheme != "none":
            assert abs(closed - target) <= 1e-5 * target, name
        assert _relative(cupy.asnumpy(got[name]), cupy.asnumpy(want[name])) < 1e-4, name


def test_the_turbo_fold_gate_reads_the_default_readings(cupy, monkeypatch):
    from arwen_global.semilag.tables import SphericalGridTables
    from arwen_global.semilag.trajectory import CartesianWind, cartesian_wind, lipschitz
    from arwen_global.spectral.grid import GaussianGrid

    grid = GaussianGrid.create(255)
    tables = SphericalGridTables.create(grid, xp=cupy, dtype=np.float32)
    rng = np.random.default_rng(13)
    shape = (40, grid.nlat, grid.nlon)
    u = cupy.asarray((np.cumsum(rng.standard_normal(shape), axis=2) * 2.0).astype(np.float32))
    v = cupy.asarray((np.cumsum(rng.standard_normal(shape), axis=1) * 2.0).astype(np.float32))
    vx, vy, vz = cartesian_wind(u, v, tables)
    rate = cupy.asarray((rng.standard_normal(shape) * 1e-4).astype(np.float32))
    wind = CartesianWind(cupy.ascontiguousarray(vx), cupy.ascontiguousarray(vy),
                         cupy.ascontiguousarray(vz), rate)
    shifted = CartesianWind(wind.vx * 1.01, wind.vy * 0.99, wind.vz, rate * 1.02)
    for extrapolated in (None, shifted):
        want = lipschitz(wind, tables, 300.0, extrapolated=extrapolated)
        monkeypatch.setenv("ARWEN_GLOBAL_TURBO_LIPSCHITZ", "1")
        got = lipschitz(wind, tables, 300.0, extrapolated=extrapolated)
        monkeypatch.setenv("ARWEN_GLOBAL_TURBO_LIPSCHITZ", "0")
        for field in ("jacobian_spectral_s", "jacobian_frobenius_s",
                      "jacobian_horizontal_s", "jacobian_vertical_s",
                      "jacobian_balanced_s", "fold_determinant_arrival",
                      "fold_determinant_departure"):
            a, b = getattr(got, field), getattr(want, field)
            assert a == pytest.approx(b, rel=1e-4, abs=1e-9), field


def test_the_turbo_top_sponge_moves_only_the_sponge_levels(cupy, monkeypatch, config_root):
    from arwen_global.config import load_config
    from arwen_global.runner import build_model_and_cold_state

    cfg = load_config(config_root / "arwen_global_jw06_t85_sl_si.toml")
    model, state = build_model_and_cold_state(cfg)
    top = model._sponge_levels()
    assert 0 < top < model.nlev
    want, _ = model._sponge_only_physics_pass(state, 300.0)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_SPONGE", "1")
    got, _ = model._sponge_only_physics_pass(state, 300.0)
    for index in (0, 1, 2):
        a = cupy.asnumpy(got.atmosphere.fields()[index])
        b = cupy.asnumpy(want.atmosphere.fields()[index])
        c = cupy.asnumpy(state.atmosphere.fields()[index])
        if index < 2:
            # Below the sponge the field is the state's own, word for word.
            np.testing.assert_array_equal(a[top:], c[top:])
        # Level by level in the sponge, the two passes agree to float32
        # rounding of the field or to a twentieth of what the absorber
        # itself changed AT THAT LEVEL (the default round-trips these
        # levels through a GEMM of another shape; JW06's initial
        # divergence is all rounding).
        # A float32 round trip through the transform: a few units of
        # epsilon of the field's largest value in the sponge levels.
        noise = 4e-6 * float(np.max(np.abs(b[:top])))
        moved = [float(np.max(np.abs(b[k] - c[k]))) for k in range(top)]
        for k in range(top):
            difference = float(np.max(np.abs(a[k] - b[k])))
            assert difference <= max(noise, 0.05 * moved[k]), (
                index, k, difference, moved[k], noise)
        # Every level the absorber moved beyond rounding, the fast pass
        # moved too: a pass that stopped a level short leaves that level
        # as the state had it.
        for k in range(top):
            if moved[k] > 100.0 * noise:
                assert float(np.max(np.abs(a[k] - c[k]))) >= 0.5 * moved[k], (index, k)
    # The default pass moved nothing below the sponge levels beyond its
    # round trip, so the levels the fast pass leaves alone are levels the
    # absorber does not touch (vorticity and divergence, on the vorticity's
    # scale: the same units, and the divergence is all rounding here).
    spread = float(np.max(np.abs(cupy.asnumpy(state.atmosphere.fields()[0]))))
    for index in (0, 1):
        b = cupy.asnumpy(want.atmosphere.fields()[index])
        c = cupy.asnumpy(state.atmosphere.fields()[index])
        assert float(np.max(np.abs(b[top:] - c[top:]))) <= 1e-5 * spread, index


def test_every_physics_module_compiles_in_the_turbo_build(cupy, monkeypatch):
    from arwen_global.core import kernels

    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_PHYSICS", "1")
    names = sorted(path.stem for path in kernels._KDIR.glob("*.cu"))
    built = []
    for name in names:
        if name in ("terrain_drag",):
            continue   # compiled by its own loader (core/terrain_drag.py)
        try:
            kernels.load_module(name)
        except Exception as exc:   # pragma: no cover - names the module
            pytest.fail(f"{name} does not compile in the turbo build: {exc}")
        built.append(name)
    assert "gf" in built and "sfclay" in built and "rrtmgp_rte" in built


def test_the_bridge_skips_its_self_checks_only_when_asked(monkeypatch):
    from arwen_global.physics import arwen_bridge

    class _Result:
        pass

    class _Adapter:
        consume_input_namespace = False

        def step(self, exchange):
            return _Result()

    monkeypatch.setattr(arwen_bridge, "PhysicsResult", _Result)
    bridge = object.__new__(arwen_bridge.NativeArwenPhysicsBridge)
    bridge.adapter = _Adapter()
    bridge.adapter_name = "test"
    bridge.consume_input_namespace = False

    def _refused(*_a, **_k):
        raise AssertionError("a self-check ran")

    exchange = SimpleNamespace(validate=_refused)
    monkeypatch.setattr(bridge, "_caller_fingerprints", _refused, raising=False)
    with pytest.raises(AssertionError, match="a self-check ran"):
        bridge.step(exchange)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_SKIP_CHECKS", "1")
    assert isinstance(bridge.step(exchange), _Result)
