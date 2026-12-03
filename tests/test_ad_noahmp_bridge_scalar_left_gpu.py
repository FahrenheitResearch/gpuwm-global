"""The Noah-MP bridge traces arithmetic with a numpy scalar on the left.

Noah-MP's slab glue spells its constants on the left (``z_ml = half * dz1``, ``q_ml = qv / (one + qv)``,
``co2air = co2_fraction * p_ml``). Numpy hands such a product to the array's ufunc protocol, not to __rmul__, and
CuPy evaluated it untraced: on a T42 start the land skin and sensible heat had no derivative at all in the lowest
layer's thickness (finite differences -0.06 and -0.6 against the response) and a short one in pressure.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _grad(fn):
    cp = pytest.importorskip("cupy")
    from arwen_global.ad.ops import noahmp_bridge as nb
    br = nb.NoahmpTapeBridge()
    br.active = True
    base = cp.arange(1, 7, dtype=cp.float32).reshape(2, 3) * np.float32(1.5)
    br.pin(base)
    with nb._trace_cupy_glue(br):
        y = fn(base.view(nb.TracedArray))
    yr = nb._raw(y)
    br.pin(yr)
    br.add_grad(yr, cp.ones(yr.shape))
    br.reverse_all()
    g = br.take_and_zero_grad(base)
    br.close()
    return None if g is None else cp.asnumpy(g), cp.asnumpy(base)


@pytest.mark.parametrize("name, fn, want", [
    ("0.5f * x", lambda x: np.float32(0.5) * x, lambda b: np.full(b.shape, 0.5)),
    ("1f + x[0]", lambda x: np.float32(1.0) + x[0], lambda b: np.r_[np.ones(3), np.zeros(3)].reshape(2, 3)),
    ("2f - x[1]", lambda x: np.float32(2.0) - x[1], lambda b: np.r_[np.zeros(3), -np.ones(3)].reshape(2, 3)),
    ("x[0] / (1f + x[0])", lambda x: x[0] / (np.float32(1.0) + x[0]),
     lambda b: np.r_[1.0 / (1.0 + b[0]) ** 2, np.zeros(3)].reshape(2, 3)),
    ("0.3f * ((x[1] + x[0]) * 0.5f)", lambda x: np.float32(0.3) * ((x[1] + x[0]) * np.float32(0.5)),
     lambda b: np.full(b.shape, 0.15)),
    ("2f / x", lambda x: np.float32(2.0) / x, lambda b: -2.0 / b ** 2),
    ("x * 0.5f (unchanged)", lambda x: x * np.float32(0.5), lambda b: np.full(b.shape, 0.5)),
])
def test_a_scalar_on_the_left_carries_the_derivative(name, fn, want):
    g, b = _grad(fn)
    assert g is not None, name
    np.testing.assert_allclose(g, want(b.astype(np.float64)), rtol=1e-6, err_msg=name)


def test_a_masked_quotient_with_a_zero_divisor_has_a_finite_derivative():
    """Noah-MP's ice fraction snice / (snice + snliq) in an empty snow layer is 0 / 0, kept out by cp.where; its
    zero cotangent gave the inputs NaN (the land skin's reverse against snow water was NaN on a T42 start)."""
    cp = pytest.importorskip("cupy")
    m = cp.asarray([[1.0, 0.0, 2.0], [0.0, 3.0, 1.0]], dtype=cp.float32)

    def fn(x):
        q = x / (x * m)               # 1 / m where m != 0; 0 / 0 where the layer is empty
        return cp.where(m != 0, q, np.float32(0.0)) + x

    with np.errstate(all="ignore"):
        g, b = _grad(fn)
    assert g is not None and np.all(np.isfinite(g))
    np.testing.assert_allclose(g, np.ones(b.shape), atol=1e-6)
