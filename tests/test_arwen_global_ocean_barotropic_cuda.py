"""The tripolar barotropic substeps as fused FP64 kernels (ocean_dyn/barotropic_cuda.py).

On a card, a tripolar ocean runs its split-explicit barotropic substeps as four kernels
(free surface, U, V, the north-fold projection of V) instead of the array loop in
``OceanModel.step``.  They must give the loop's bits: the same substep order (U first on
even substeps, V first on odd), the same rounding of every product and quotient (no fused
multiply-add, IEEE division, no flush to zero), the north fold's sign flip and the signed
zeros of the masked faces.  ``ARWEN_OCEAN_BAROTROPIC_CUDA=0`` selects the loop.

gpuwm is imported first, as every forecast process imports it: its compile boundary drops
``--fmad=false`` in the default fast numerics (gpuwm/numerics.py).  The kernels as first
delivered relied on that option and parted from the loop by an ulp there (measured on a
32 GB sm_120 card); these tests fail on them.

Its own module because the suite marks every test of a module that opens a device
(tests/conftest.py).
"""
from __future__ import annotations

import gpuwm  # noqa: F401  (arms the engine's compile boundary, as a forecast process does)
import numpy as np
import pytest

from arwen_global.ocean_dyn.grid import GRAVITY
from arwen_global.ocean_dyn.model import STATE_ARRAYS, OceanModel, OceanParams
from arwen_global.ocean_dyn.tripolar import idealized_tripolar, nj_t, nj_u_vec, project_v_fold, u_fold_indices


def _stencil(cp, g, eta, u0, v0, du, dv, gu, gv, q, um, vm, nsub, dt, bebt):
    """The array loop of OceanModel.step, written on the tripolar shift operators."""
    nx = eta.shape[-1]
    ex = lambda x: cp.roll(x, -1, axis=-1)
    wx = lambda x: cp.roll(x, 1, axis=-1)
    sj = lambda x: cp.concatenate((cp.zeros_like(x[:1]), x[:-1]))

    def vbar(v):
        return 0.5 * (q * 0.5 * (v + ex(v)) + sj(q) * 0.5 * (sj(v) + ex(sj(v)))) * du

    def ubar(u):
        north = nj_u_vec(u, u_fold_indices(nx, cp), cp)
        return 0.5 * (q * 0.5 * (u + north) + wx(q) * 0.5 * (wx(u) + wx(north))) * dv

    u, v, em = u0, v0, eta
    us, vs = cp.zeros_like(u), cp.zeros_like(v)
    for n in range(nsub):
        us, vs = us + u, vs + v
        uf, vf = u * g["dyu"], v * g["dxv"]
        div = (uf - wx(uf) + vf - sj(vf)) / g["area"]
        en = cp.where(g["wet"], em - dt * div, 0.0)
        ep = en + bebt * (en - em)
        if n % 2 == 0:
            u = cp.where(um, u + dt * (-GRAVITY * du * (ex(ep) - ep) / g["dxu"] + vbar(v) + gu), 0.0)
        v = cp.where(vm, v + dt * (-GRAVITY * dv * (nj_t(ep, cp) - ep) / g["dyv"] - ubar(u) + gv), 0.0)
        v = project_v_fold(v, cp)
        if n % 2:
            u = cp.where(um, u + dt * (-GRAVITY * du * (ex(ep) - ep) / g["dxu"] + vbar(v) + gu), 0.0)
        em = en
    return u, v, us, vs


@pytest.mark.gpu
@pytest.mark.parametrize("ny,nx", [(3, 5), (13, 16)])
@pytest.mark.parametrize("nsub", [1, 2, 5, 58])
def test_the_kernels_are_the_stencil_byte_for_byte_and_leave_their_inputs(ny, nx, nsub):
    cp = pytest.importorskip("cupy")
    from arwen_global.ocean_dyn.barotropic_cuda import barotropic_subcycle

    rng = np.random.default_rng(99 + ny * nx)
    shape = (ny, nx)
    draw = lambda: cp.asarray(rng.normal(size=shape))
    pos = lambda: 1.0 + cp.abs(draw())
    mask = lambda: cp.asarray(rng.random(shape) > 0.2)
    wet, um, vm = mask(), mask(), mask()
    g = dict(wet=wet, area=pos(), dyu=pos(), dxv=pos(), dxu=pos(), dyv=pos())
    eta, u0, v0, du, dv, gu, gv, q = draw(), draw(), draw(), pos(), pos(), draw(), draw(), draw()
    u0[:, ::5] = -0.0  # signed zeros on open faces
    v0[:, ::3] = 0.0
    inputs = (eta, u0, v0, du, dv, gu, gv, q, um, vm)
    before = [cp.asnumpy(x).tobytes() for x in inputs]
    dt, bebt = 0.07, 0.2
    got = barotropic_subcycle(cp, g, eta, u0, v0, du, dv, gu, gv, q, um, vm, nsub, dt, bebt, GRAVITY)
    assert got is not None
    want = _stencil(cp, g, eta, u0, v0, du, dv, gu, gv, q, um, vm, nsub, dt, bebt)
    for name, a, b in zip(("U", "V", "sum U", "sum V"), got, want):
        assert cp.asnumpy(a).tobytes() == cp.asnumpy(b).tobytes(), name
    assert [cp.asnumpy(x).tobytes() for x in inputs] == before


@pytest.mark.gpu
def test_a_layout_the_kernels_do_not_take_returns_none():
    cp = pytest.importorskip("cupy")
    from arwen_global.ocean_dyn.barotropic_cuda import barotropic_subcycle

    shape = (4, 6)
    f64 = lambda: cp.ones(shape)
    b = lambda: cp.ones(shape, dtype=bool)
    g = dict(wet=b(), area=f64(), dyu=f64(), dxv=f64(), dxu=f64(), dyv=f64())
    eta32 = cp.ones(shape, dtype=cp.float32)
    assert barotropic_subcycle(cp, g, eta32, f64(), f64(), f64(), f64(), f64(), f64(), f64(),
                               b(), b(), 2, 1.0, 0.2, GRAVITY) is None


def _run(cp, use_kernels, steps=10):
    g = idealized_tripolar(nx=48, ny_south=4, ny_merc=12, ny_bipolar=10, nz=6, depth_m=2000.0)
    p = OceanParams(dt=1800.0, gm=True, kpp=True, mixing_stage2=True, sponge=False,
                    sss_piston_m_per_day=None, visc_biharmonic=0.05, grid="tripolar_025")
    m = OceanModel(g, p, cp)
    m.barotropic_cuda = use_kernels
    z = g.z_t_nom[:, None, None]
    T = 2.0 + 18.0 * np.exp(-z / 300.0) + np.zeros((g.nz, g.ny, g.nx))
    S = np.full_like(T, 34.8)
    st = m.new_state(cp.asarray(T), cp.asarray(S))
    rng = np.random.default_rng(5)
    shape = (g.ny, g.nx)
    for _ in range(steps):
        fc = {
            "q_ns": rng.normal(-10, 100, shape),
            "q_sw": np.clip(rng.normal(120, 60, shape), 0, None),
            "fw": rng.normal(0, 3e-5, shape),
            "taux": rng.normal(0, 0.06, shape),
            "tauy": rng.normal(0, 0.06, shape),
        }
        st, _ = m.step(st, {k: cp.asarray(v) for k, v in fc.items()})
    return m, st


@pytest.mark.gpu
def test_a_tripolar_card_run_with_the_kernels_is_the_run_with_the_array_loop(monkeypatch):
    cp = pytest.importorskip("cupy")
    from arwen_global.ocean_dyn import barotropic_cuda

    # the earlier path's kernels (GPUWM_OCEAN_FAST_CUDA=0; the fused step, the tripolar default, replaces them
    # with its own graph-captured runner)
    monkeypatch.setenv("GPUWM_OCEAN_FAST_CUDA", "0")
    calls = []
    real = barotropic_cuda.barotropic_subcycle

    def counted(*args, **kwargs):
        out = real(*args, **kwargs)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(barotropic_cuda, "barotropic_subcycle", counted)
    m_loop, loop = _run(cp, False)
    assert calls == []
    m_fast, fast = _run(cp, True)
    assert calls == [True] * 10  # every step took the kernels
    assert m_fast.nsub == m_loop.nsub > 1
    for name in STATE_ARRAYS:
        a, b = cp.asnumpy(fast[name]), cp.asnumpy(loop[name])
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), name


@pytest.mark.gpu
def test_the_switch_word_selects_the_array_loop(monkeypatch):
    cp = pytest.importorskip("cupy")
    g = idealized_tripolar(nx=48, ny_south=4, ny_merc=12, ny_bipolar=10, nz=4, depth_m=1000.0)
    monkeypatch.setenv("ARWEN_OCEAN_BAROTROPIC_CUDA", "0")
    assert OceanModel(g, OceanParams(grid="tripolar_025"), cp).barotropic_cuda is False
    monkeypatch.delenv("ARWEN_OCEAN_BAROTROPIC_CUDA")
    assert OceanModel(g, OceanParams(grid="tripolar_025"), cp).barotropic_cuda is True
