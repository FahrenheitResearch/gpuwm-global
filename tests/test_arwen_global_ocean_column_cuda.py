"""The dynamic ocean's column solver on the card: one CUDA thread per column.

``ocean_dyn.column.thomas`` on the cupy backend runs one kernel thread per vertical column,
in the original level order, with no multiply-add contraction, IEEE division and no
flush-to-zero.  Each CuPy ufunc of the level-by-level form it replaces rounded once; so does
each operation of the kernel.  These tests hold the kernel to the level-by-level form byte
for byte: both precisions, 1 to 75 levels, contiguous and strided inputs (the row blocks
``by_rows`` hands it), identity rows below the sea floor, and through ``implicit_diffusion``
with the flux-form vertical advection the tracers use.  ``by_rows`` no longer splits a small
solve into row blocks on the card; the joined result is the split one byte for byte.
Its own module because the suite marks every test of a module that opens a device
(tests/conftest.py).
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from arwen_global.ocean_dyn import column  # noqa: E402

pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True, scope="module")
def _the_runs_compile_boundary():
    """The compile boundary a forecast runs under: gpuwm's numerics hook, which in the default fast mode
    drops ``--fmad=false`` from every compile.  Under it the first form of this kernel (plain operators)
    contracted multiply-adds and differed from the ufuncs; the round-to-nearest intrinsics do not."""
    from cupy.cuda import compiler
    from gpuwm import numerics

    numerics.install(compiler)
    column._thomas_cuda.cache_clear()
    assert numerics.receipt()["compiler_hook_installed"]
    yield
    column._thomas_cuda.cache_clear()


def _thomas_by_levels(a, b, c, d, xp):
    """The level-by-level form as it was before the kernel (one ufunc per operation)."""
    n = b.shape[0]
    cpr = xp.empty_like(b)
    dp = xp.empty_like(d)
    cpr[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for k in range(1, n):
        m = b[k] - a[k] * cpr[k - 1]
        cpr[k] = c[k] / m
        dp[k] = (d[k] - a[k] * dp[k - 1]) / m
    x = xp.empty_like(d)
    x[n - 1] = dp[n - 1]
    for k in range(n - 2, -1, -1):
        x[k] = dp[k] - cpr[k] * x[k + 1]
    return x


def _system(rng, nz, ny, nx, dtype, floor=True):
    a = rng.normal(size=(nz, ny, nx)).astype(dtype)
    c = rng.normal(size=(nz, ny, nx)).astype(dtype)
    d = rng.normal(scale=10.0, size=(nz, ny, nx)).astype(dtype)
    b = (np.abs(a) + np.abs(c) + dtype(1.5) + rng.random(size=(nz, ny, nx)).astype(dtype))
    if floor and nz > 1:
        # Below a random sea floor: the identity row (a = c = 0, b = 1), as implicit_diffusion builds it.
        depth = rng.integers(1, nz + 1, size=(ny, nx))
        dry = np.arange(nz)[:, None, None] >= depth[None]
        a[dry] = 0.0
        c[dry] = 0.0
        b[dry] = 1.0
    return [cp.asarray(v) for v in (a, b, c, d)]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nz", [1, 2, 18, 50, 75])
@pytest.mark.parametrize("layout", ["contiguous", "row-block", "reversed"])
def test_the_column_kernel_is_the_level_by_level_solve_byte_for_byte(dtype, nz, layout):
    rng = np.random.default_rng(1000 * nz + (0 if dtype is np.float32 else 1))
    a, b, c, d = _system(rng, nz, 40, 72, dtype)
    if layout == "row-block":
        a, b, c, d = (v[..., 7:29, :] for v in (a, b, c, d))
    elif layout == "reversed":
        a, b, c, d = (v[:, ::-1, ::-2] for v in (a, b, c, d))
    got = column.thomas(a, b, c, d, cp)
    want = _thomas_by_levels(a, b, c, d, cp)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert cp.asnumpy(got).tobytes() == cp.asnumpy(want).tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_subnormal_products_round_as_the_ufuncs_do(dtype):
    rng = np.random.default_rng(29)
    tiny = np.finfo(dtype).tiny
    a, b, c, d = _system(rng, 18, 16, 32, dtype)
    scale = cp.asarray(np.full((18, 16, 32), tiny * 4, dtype=dtype))
    d = d * scale                       # right-hand sides near and under the smallest normal
    a = a * cp.asarray(dtype(1e-3))
    got = column.thomas(a, b, c, d, cp)
    want = _thomas_by_levels(a, b, c, d, cp)
    assert cp.asnumpy(got).tobytes() == cp.asnumpy(want).tobytes()


def test_mixed_precision_inputs_keep_the_level_by_level_route():
    rng = np.random.default_rng(7)
    a, b, c, d = _system(rng, 18, 12, 20, np.float32)
    d64 = d.astype(cp.float64)
    got = column.thomas(a, b, c, d64, cp)
    want = _thomas_by_levels(a, b, c, d64, cp)
    assert got.dtype == want.dtype
    assert cp.asnumpy(got).tobytes() == cp.asnumpy(want).tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_implicit_diffusion_with_flux_form_advection_is_unchanged(dtype, monkeypatch):
    rng = np.random.default_rng(11)
    nz, ny, nx = 50, 30, 48
    depth = rng.integers(0, nz + 1, size=(ny, nx))
    wet = np.arange(nz)[:, None, None] < depth[None]
    h_old = np.where(wet, rng.uniform(5.0, 250.0, size=(nz, ny, nx)), 0.0).astype(dtype)
    w_flux = np.where(wet, rng.normal(scale=1e-4, size=(nz, ny, nx)), 0.0).astype(dtype)
    kappa = np.where(wet, rng.uniform(1e-5, 1e-1, size=(nz, ny, nx)), 0.0).astype(dtype)
    phi = np.where(wet, rng.normal(10.0, 5.0, size=(nz, ny, nx)), 0.0).astype(dtype)
    top = rng.normal(scale=1e-4, size=(ny, nx)).astype(dtype)
    drag = rng.uniform(0.0, 1e-3, size=(ny, nx)).astype(dtype)
    args = [cp.asarray(v) for v in (phi, h_old, kappa)]
    kw = dict(top_flux=cp.asarray(top), bottom_drag=cp.asarray(drag), h_old=cp.asarray(h_old),
              w_flux=cp.asarray(w_flux))
    dt = dtype(900.0)
    got = column.implicit_diffusion(*args, dt, cp, **kw)
    monkeypatch.setattr(column, "thomas", _thomas_by_levels)
    want = column.implicit_diffusion(*args, dt, cp, **kw)
    assert cp.asnumpy(got).tobytes() == cp.asnumpy(want).tobytes()


def test_by_rows_joins_a_small_card_solve_to_the_split_one_byte_for_byte():
    rng = np.random.default_rng(3)
    a, b, c, d = _system(rng, 18, 56, 96, np.float64)   # 96,768 elements: under the split threshold
    whole = column.by_rows(column.thomas, 8, 56, cp, a, b, c, d, cp)
    parts = [column.thomas(*(v[..., j0:j1, :] for v in (a, b, c, d)), cp)
             for j0, j1 in zip([round(56 * i / 8) for i in range(8)], [round(56 * i / 8) for i in range(1, 9)])]
    split = cp.concatenate(parts, axis=-2)
    assert cp.asnumpy(whole).tobytes() == cp.asnumpy(split).tobytes()
