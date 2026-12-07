"""The default step's one-launch forms against the forms they replaced.

Each of these changed HOW a number is computed and not WHICH number: a
batch of semi-Lagrangian gathers reads its fields where they lie instead of
from a stacked copy, the Cartesian wind is one launch instead of six array
passes, the tracer floor and the native suite's result check read many
arrays in one launch, and the grid trigonometry is built once.  The bar is
bit identity on the operational shape (T255, forty levels), checked here
against the previous expression evaluated beside it; the forecast-level
proof is a T255 run's checkpoints, byte for byte (CHANGELOG 0.5.2).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from gpuwm.local_gpu import NO_LOCAL_GPU_ENV, no_local_gpu

from arwen_global import batched_reductions
from arwen_global.semilag.interpolate import (
    Stencil,
    gather_batch,
    gather_linear_batch,
)
from arwen_global.semilag.tables import SphericalGridTables
from arwen_global.semilag.trajectory import cartesian_wind
from arwen_global.spectral.grid import GaussianGrid
from types import SimpleNamespace

#: The operational shape: T255 at dealias 1.5 is 384 x 768, forty levels.
TRUNCATION = 255
NLEV = 40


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


@pytest.fixture(scope="module")
def grid():
    return GaussianGrid.create(TRUNCATION)


def _coords(cupy, grid, dtype, seed):
    """Departure points as a step makes them: within three cells of the
    arrival point zonally and meridionally, within a level vertically,
    and past the lid and the ground at the ends."""
    rng = np.random.default_rng(seed)
    shape = (NLEV, grid.nlat, grid.nlon)
    lat = np.asarray(grid.lat_rad, dtype=np.float64)[None, :, None]
    dphi = math.pi / grid.nlat
    xi = (np.arange(grid.nlon)[None, None, :]
          + rng.uniform(-3.0, 3.0, shape))
    phi = np.clip(lat + rng.uniform(-3.0, 3.0, shape) * dphi,
                  -math.pi / 2, math.pi / 2)
    level = (np.arange(NLEV)[:, None, None] + rng.uniform(-0.9, 0.9, shape))
    return {
        "xi": cupy.asarray(xi.astype(dtype)),
        "phi": cupy.asarray(phi.astype(dtype)),
        "level": cupy.asarray(level.astype(dtype)),
    }


def _fields(cupy, grid, dtype, count, seed):
    rng = np.random.default_rng(seed)
    shape = (NLEV, grid.nlat, grid.nlon)
    out = []
    for index in range(count):
        smooth = np.cumsum(rng.standard_normal(shape), axis=2) * 0.1
        if index % 2:
            smooth = np.maximum(smooth, 0.0)   # a field with a floor
        out.append(cupy.asarray(smooth.astype(dtype)))
    return out


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("monotone, order, deficit", [
    (False, 4, False), (True, 4, False), (True, 4, True),
    (False, 6, False), (True, 6, False),
])
def test_a_batch_read_where_its_fields_lie_returns_the_stacked_bits(
        cupy, grid, dtype, monotone, order, deficit):
    tables = SphericalGridTables.create(grid, xp=cupy, dtype=dtype)
    stencil = Stencil(tables=tables, **_coords(cupy, grid, dtype, seed=order))
    fields = _fields(cupy, grid, dtype, 3, seed=17)
    # A strided field takes the same route through its contiguous copy.
    fields.append(cupy.asfortranarray(fields[0]))
    batched = gather_batch(fields, stencil, monotone=monotone, batch=8,
                           order=order, deficit=deficit)
    single = [gather_batch([field], stencil, monotone=monotone, batch=1,
                           order=order, deficit=deficit)[0]
              for field in fields]
    for got, want in zip(batched, single):
        got = got if deficit else (got,)
        want = want if deficit else (want,)
        for a, b in zip(got, want):
            assert a.dtype == b.dtype and a.shape == b.shape
            assert bool(cupy.all(a.view(cupy.uint8) == b.view(cupy.uint8)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_trilinear_batch_read_where_its_fields_lie_returns_the_stacked_bits(
        cupy, grid, dtype):
    tables = SphericalGridTables.create(grid, xp=cupy, dtype=dtype)
    stencil = Stencil(tables=tables, **_coords(cupy, grid, dtype, seed=3))
    fields = _fields(cupy, grid, dtype, 3, seed=5)
    batched = gather_linear_batch(fields, stencil, batch=8)
    single = [gather_linear_batch([field], stencil, batch=1)[0] for field in fields]
    for a, b in zip(batched, single):
        assert bool(cupy.all(a.view(cupy.uint8) == b.view(cupy.uint8)))


def test_a_batch_field_of_another_shape_or_dtype_is_refused_before_its_address_is_read(
        cupy, grid):
    """The pointer route reads each field through its raw address, so a
    field of another shape or dtype would be read out of bounds where the
    stacked copy raised.  Both entry points refuse such a field by its
    index before any launch (interpolate.gather_batch, gather_linear_batch)."""
    tables = SphericalGridTables.create(grid, xp=cupy, dtype=np.float32)
    stencil = Stencil(tables=tables, **_coords(cupy, grid, np.float32, seed=4))
    fields = _fields(cupy, grid, np.float32, 3, seed=6)
    short = fields[:2] + [fields[2][:-1]]
    wide = fields[:2] + [fields[2].astype(np.float64)]
    for gather in (lambda f: gather_batch(f, stencil, batch=8),
                   lambda f: gather_linear_batch(f, stencil, batch=8)):
        with pytest.raises(ValueError, match="field 2 is .* where the stencil"):
            gather(short)
        with pytest.raises(ValueError, match="field 2 is float64 where the grid"):
            gather(wide)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_one_launch_cartesian_wind_is_the_array_expression(cupy, grid, dtype):
    tables = SphericalGridTables.create(grid, xp=cupy, dtype=dtype)
    rng = np.random.default_rng(2)
    shape = (NLEV, grid.nlat, grid.nlon)
    u = cupy.asarray((rng.standard_normal(shape) * 30.0).astype(dtype))
    v = cupy.asarray((rng.standard_normal(shape) * 20.0).astype(dtype))
    # Zeros of both signs: the array form's "+ zeros_like(u)" turns a -0.0
    # product into +0.0 and the kernel has to as well.
    v[0, :, :8] = 0.0
    v[1, :, :8] = -0.0
    u[2, :, :8] = -0.0
    vx, vy, vz = cartesian_wind(u, v, tables)
    lat = cupy.asarray(tables.lat_ext_host[2:grid.nlat + 2], dtype=dtype)
    lon = cupy.asarray(np.arange(grid.nlon) * tables.dlam, dtype=dtype)
    sph, cph = cupy.sin(lat)[None, :, None], cupy.cos(lat)[None, :, None]
    sla, cla = cupy.sin(lon)[None, None, :], cupy.cos(lon)[None, None, :]
    want = (-u * sla - v * sph * cla, u * cla - v * sph * sla,
            v * cph + cupy.zeros_like(u))
    for a, b in zip((vx, vy, vz), want):
        assert bool(cupy.all(a.view(cupy.uint8) == b.view(cupy.uint8)))
    # A band reads the whole grid's trigonometry at its own rows.
    rows = slice(100, 140)
    bx, _by, _bz = cartesian_wind(u[:, rows], v[:, rows], tables, rows=rows)
    assert bool(cupy.all(bx.view(cupy.uint8) == vx[:, rows].view(cupy.uint8)))


def test_the_grid_trigonometry_is_built_once_with_the_same_bits(cupy, grid):
    import dataclasses

    tables = SphericalGridTables.create(grid, xp=cupy, dtype=np.float32)
    first = tables.trigonometry()
    assert tables.trigonometry() is first
    lat = cupy.asarray(tables.lat_ext_host[2:grid.nlat + 2], dtype=np.float32)
    lon = cupy.asarray(np.arange(grid.nlon) * tables.dlam, dtype=np.float32)
    for got, want in zip(first, (cupy.sin(lat), cupy.cos(lat),
                                 cupy.sin(lon), cupy.cos(lon))):
        assert bool(cupy.all(got.view(cupy.uint8) == want.view(cupy.uint8)))
    # Another dtype is its own entry; a replaced table starts empty.
    assert tables.trigonometry(dtype=np.float64)[0].dtype == np.float64
    assert dataclasses.replace(tables)._trigonometry == {}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_every_tracers_extrema_in_one_launch_are_the_per_array_ones(cupy, grid, dtype):
    arrays = _fields(cupy, grid, dtype, 10, seed=9)
    arrays[3][5, 6, 7] = np.nan          # xp.min/xp.max of it are NaN
    arrays[4][...] = -0.0
    arrays[5][0, 0, 0] = -np.inf
    # Every value negative: the maximum is below zero, never the start value.
    arrays[6][...] = -cupy.abs(arrays[6]) - dtype(1.0)
    assert batched_reductions.applies(cupy, arrays)
    low, high = batched_reductions.batch_minmax(cupy, arrays)
    want_low = cupy.stack([cupy.min(a) for a in arrays])
    want_high = cupy.stack([cupy.max(a) for a in arrays])
    assert float(want_high[6]) < 0.0
    for got, want in ((low, want_low), (high, want_high)):
        got, want = cupy.asnumpy(got), cupy.asnumpy(want)
        # Word for word, the signed zeros and the NaN included.
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        np.testing.assert_array_equal(got[~np.isnan(got)].view(np.uint8),
                                      want[~np.isnan(want)].view(np.uint8))


def test_the_result_check_and_clip_in_one_launch_are_the_per_array_ones(cupy, grid):
    rng = np.random.default_rng(4)
    shape = (NLEV, grid.nlat, grid.nlon)
    base = [cupy.asarray((rng.standard_normal(shape) * 1e-4).astype(np.float32))
            for _ in range(5)]
    base[1][0, :, :4] = -0.0
    base[2][...] = cupy.abs(base[2])
    clip = [False, True, True, True, False]
    arrays = [a.copy() for a in base]
    nonfinite, minima = batched_reductions.validate_and_clip(cupy, arrays, clip)
    assert cupy.asnumpy(nonfinite).tolist() == [0, 0, 0, 0, 0]
    for index, (a, b, c) in enumerate(zip(arrays, base, clip)):
        if c:
            want = cupy.maximum(b, 0.0)
            assert bool(cupy.all(a.view(cupy.uint8) == want.view(cupy.uint8)))
            assert float(minima[index]) == float(cupy.min(b))
        else:
            assert bool(cupy.all(a.view(cupy.uint8) == b.view(cupy.uint8)))
    bad = [a.copy() for a in base]
    bad[3][1, 2, 3] = np.inf
    bad[0][0, 0, 0] = np.nan
    nonfinite, _minima = batched_reductions.validate_and_clip(cupy, bad, clip)
    assert cupy.asnumpy(nonfinite).tolist() == [1, 0, 0, 1, 0]


# ---------------------------------------------------------------------------
# The two callers' wiring: the native suite's result check and the grid
# tracer floor, each on its one-launch route against its per-array route at
# the operational shape, word for word, refusals included.  The forecast
# identity runs cannot stand in for these: on the T255 day no bounded
# volume and no grid tracer goes below zero, so neither the clip's write nor
# the floor's negative branch is reached there.

from arwen_global.constants import GRID_TRACERS, NUMBER_MOMENTS, WATER_SPECIES  # noqa: E402

_PROGNOSTICS = ("u", "v", "theta", *WATER_SPECIES, *NUMBER_MOMENTS)
_BOUNDED = (*WATER_SPECIES, *NUMBER_MOMENTS)


@pytest.fixture(scope="module")
def result_volumes(cupy, grid):
    """One native result at T255 L40: the fourteen prognostic
    volumes (winds, theta, six water species, five number moments) and two
    surface planes, with a small negative inside each bounded species'
    tolerance (a distinct one per species) and a -0.0."""
    rng = np.random.default_rng(31)
    shape = (NLEV, grid.nlat, grid.nlon)
    volumes = {}
    for index, name in enumerate(_PROGNOSTICS):
        if name in ("u", "v"):
            host = rng.standard_normal(shape) * 20.0
        elif name == "theta":
            host = 250.0 + 60.0 * rng.random(shape)
        else:
            scale = 1.0e-3 if name in WATER_SPECIES else 1.0e6
            host = np.maximum(rng.standard_normal(shape), 0.0) * scale
            # Inside the refusal's tolerance (-1e-7 water, -1e-2 numbers).
            tiny = -1.0e-7 if name in WATER_SPECIES else -1.0e-2
            host[3, 5 + index, 7:9] = tiny * (1 + index) / 20.0
            host[0, 0, 0] = -0.0
        volumes[name] = cupy.asarray(host.astype(np.float32))
    surface = {
        "tsk": cupy.asarray((280.0 + 20.0 * rng.random(shape[1:])).astype(np.float32)),
        "hfx": cupy.asarray((50.0 * rng.standard_normal(shape[1:])).astype(np.float32)),
    }
    return volumes, surface


def _check_result(cupy, monkeypatch, volumes, surface, *, in_place, edit=None):
    """``(arrays after the check, refusal text or None)`` of
    ``ArwenCudaColumnSuite._validate_result`` on fresh copies of the
    volumes, on the one-launch route or the per-array route."""
    from arwen_global.physics.native_suite import ArwenCudaColumnSuite

    arrays = {name: value.copy() for name, value in volumes.items()}
    planes = {name: value.copy() for name, value in surface.items()}
    if edit is not None:
        edit(arrays, planes)
    batch = SimpleNamespace(xp=cupy, arrays=arrays,
                            surface=SimpleNamespace(arrays=lambda: planes))
    suite = object.__new__(ArwenCudaColumnSuite)
    route = ArwenCudaColumnSuite._result_check_in_place(
        cupy, [arrays[name] for name in _PROGNOSTICS])
    # The production batch takes the one-launch route; the reference is the
    # same call with that route turned off.
    assert route
    if not in_place:
        monkeypatch.setattr(ArwenCudaColumnSuite, "_result_check_in_place",
                            staticmethod(lambda xp, volumes: False))
    try:
        suite._validate_result(batch)
        refusal = None
    except FloatingPointError as exc:
        refusal = str(exc)
    finally:
        monkeypatch.undo()
    return batch.arrays, refusal


def test_the_result_check_reads_and_clips_as_the_per_array_route(
        cupy, monkeypatch, result_volumes):
    volumes, surface = result_volumes
    one, refused_one = _check_result(cupy, monkeypatch, volumes, surface, in_place=True)
    each, refused_each = _check_result(cupy, monkeypatch, volumes, surface, in_place=False)
    assert refused_one is None and refused_each is None
    for name in _PROGNOSTICS:
        a, b = one[name], each[name]
        assert a.shape == b.shape and a.dtype == b.dtype, name
        assert bool(cupy.all(a.view(cupy.uint8) == b.view(cupy.uint8))), name
        if name in _BOUNDED:
            # The small negatives were clipped (bits of xp.maximum, -0.0 kept).
            assert float(cupy.min(a)) == 0.0, name
            assert float(cupy.min(volumes[name])) < 0.0, name
        else:
            assert bool(cupy.all(a.view(cupy.uint8) == volumes[name].view(cupy.uint8))), name


@pytest.mark.parametrize("species", _BOUNDED)
def test_the_result_check_refuses_a_negative_beyond_tolerance_by_its_species(
        cupy, monkeypatch, result_volumes, species):
    volumes, surface = result_volumes
    limit = 1.0e-7 if species in WATER_SPECIES else 1.0e-2
    value = -limit * (3.0 + _BOUNDED.index(species))

    def edit(arrays, _planes):
        arrays[species][7, 11, 13] = np.float32(value)

    _a, one = _check_result(cupy, monkeypatch, volumes, surface, in_place=True, edit=edit)
    _b, each = _check_result(cupy, monkeypatch, volumes, surface, in_place=False, edit=edit)
    assert one == each
    assert one == f"native physics produced negative {species}: {np.float32(value):.9g}"


@pytest.mark.parametrize("where, name, bad", [
    ("volume", "theta", np.nan), ("volume", "qr", np.inf),
    ("volume", "nc", -np.inf), ("surface", "hfx", np.nan),
])
def test_the_result_check_refuses_a_non_finite_value_by_its_name(
        cupy, monkeypatch, result_volumes, where, name, bad):
    volumes, surface = result_volumes

    def edit(arrays, planes):
        (arrays if where == "volume" else planes)[name][(2, 3, 4) if where == "volume" else (3, 4)] = bad

    _a, one = _check_result(cupy, monkeypatch, volumes, surface, in_place=True, edit=edit)
    _b, each = _check_result(cupy, monkeypatch, volumes, surface, in_place=False, edit=edit)
    assert one == each and one is not None
    if where == "volume":
        assert one.startswith(f"native physics produced non-finite {name}: "), one
    else:
        assert one == f"native physics produced non-finite surface field {name}"


def _floor_model(cupy):
    """The attributes MoistHybridModel's tracer floor reads, on one card."""
    return SimpleNamespace(
        transform=SimpleNamespace(backend=SimpleNamespace(
            xp=cupy, to_numpy=cupy.asnumpy, float_dtype=np.float32)),
        pipeline=SimpleNamespace(exchange=None),
    )


@pytest.fixture(scope="module")
def grid_tracers(cupy, grid):
    """The ten grid tracers at T255 L40, each with a small negative inside
    the floor's roundoff (64 eps of its own maximum), distinct per tracer;
    two tracers have none."""
    rng = np.random.default_rng(37)
    shape = (NLEV, grid.nlat, grid.nlon)
    out = {}
    for index, name in enumerate(GRID_TRACERS):
        scale = 1.0e-3 if name not in NUMBER_MOMENTS else 1.0e6
        host = np.maximum(rng.standard_normal(shape), 0.0) * scale
        if index not in (2, 7):
            host[5, 9 + index, 3:6] = -scale * 1.0e-7 * (1 + index) / 10.0
        out[name] = cupy.asarray(host.astype(np.float32))
    return out


def _route(monkeypatch, one_launch: bool):
    if not one_launch:
        monkeypatch.setattr(batched_reductions, "applies",
                            lambda *args, **kwargs: False)


def _floor(cupy, monkeypatch, tracers, *, one_launch, edit=None):
    from arwen_global.dynamics import MoistHybridModel

    values = {name: value.copy() for name, value in tracers.items()}
    if edit is not None:
        edit(values)
    assert batched_reductions.applies(cupy, list(values.values()))
    _route(monkeypatch, one_launch)
    try:
        return MoistHybridModel._floor_grid_tracers(_floor_model(cupy), values), None
    except FloatingPointError as exc:
        return None, str(exc)
    finally:
        monkeypatch.undo()


def test_the_grid_tracer_floor_reads_and_floors_as_the_per_array_route(
        cupy, monkeypatch, grid_tracers):
    (one, largest_one), refused_one = _floor(cupy, monkeypatch, grid_tracers, one_launch=True)
    (each, largest_each), refused_each = _floor(cupy, monkeypatch, grid_tracers, one_launch=False)
    assert refused_one is None and refused_each is None
    assert largest_one == largest_each > 0.0
    for index, name in enumerate(GRID_TRACERS):
        a, b = one[name], each[name]
        assert bool(cupy.all(a.view(cupy.uint8) == b.view(cupy.uint8))), name
        if index in (2, 7):
            # A tracer with nothing below zero is handed back as it is.
            assert a is grid_tracers[name] or bool(cupy.all(a == grid_tracers[name])), name
        else:
            assert float(cupy.min(grid_tracers[name])) < 0.0 <= float(cupy.min(a)), name


@pytest.mark.parametrize("name", ["qr", "ni"])
def test_the_grid_tracer_floor_refuses_beyond_roundoff_as_the_per_array_route(
        cupy, monkeypatch, grid_tracers, name):
    def edit(values):
        top = float(cupy.max(values[name]))
        values[name][9, 20, 30] = np.float32(-top * 1.0e-4)

    _none, one = _floor(cupy, monkeypatch, grid_tracers, one_launch=True, edit=edit)
    _none, each = _floor(cupy, monkeypatch, grid_tracers, one_launch=False, edit=edit)
    assert one is not None and one == each
    assert one.startswith(f"grid tracer {name} is negative beyond roundoff (min "), one


def test_the_band_floor_reads_and_floors_as_the_per_array_route(
        cupy, monkeypatch, grid_tracers):
    from arwen_global.bands import AssociativeAccumulator
    from arwen_global.dynamics import MoistHybridModel

    def run(one_launch):
        values = {name: value.copy() for name, value in grid_tracers.items()}
        minima = {name: AssociativeAccumulator(cupy, "min", name=f"min_{name}")
                  for name in values}
        maxima = {name: AssociativeAccumulator(cupy, "max", name=f"max_{name}")
                  for name in values}
        _route(monkeypatch, one_launch)
        try:
            out = MoistHybridModel._floor_tracer_bands(
                _floor_model(cupy), values, minima, maxima, what="test")
        finally:
            monkeypatch.undo()
        lows = cupy.asnumpy(cupy.stack([minima[name].total() for name in values]))
        highs = cupy.asnumpy(cupy.stack([maxima[name].total() for name in values]))
        return out, lows, highs

    one, lows_one, highs_one = run(True)
    each, lows_each, highs_each = run(False)
    np.testing.assert_array_equal(lows_one.view(np.uint8), lows_each.view(np.uint8))
    np.testing.assert_array_equal(highs_one.view(np.uint8), highs_each.view(np.uint8))
    assert np.all(lows_one[[i for i in range(len(GRID_TRACERS)) if i not in (2, 7)]] < 0.0)
    assert np.all(highs_one > 0.0)
    for name in GRID_TRACERS:
        assert bool(cupy.all(one[name].view(cupy.uint8) == each[name].view(cupy.uint8))), name
        assert float(cupy.min(one[name])) >= 0.0, name
