"""The default step's fewer-pass forms that a host without a card can check.

The semi-Lagrangian gathers read a batch of fields where they lie through a
pointer-array twin of every whole-grid entry point, and the native batch
takes the terrain height's half-layer integral from the bottom levels only.
Both give the default's words (the gathers' bits are checked on a card in
test_arwen_global_fast_default_cuda.py; a T255 run's checkpoints are byte
for byte those of 0.5.1).
"""
from __future__ import annotations

import numpy as np
import pytest

from arwen_global.semilag.interpolate import _entry_point, _ptrs_entry_point
from arwen_global.vertical import HybridCoordinate


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("limiter, deficit, order", [
    ("none", False, 4), ("quasi_monotone", False, 4),
    ("quasi_monotone", True, 4), ("none", False, 6),
    ("quasi_monotone", False, 6),
])
def test_every_whole_grid_gather_has_its_pointer_twin(dtype, limiter, deficit, order):
    from arwen_global.semilag._cuda import module_source

    name = _ptrs_entry_point(_entry_point(np.dtype(dtype), limiter, deficit, order))
    assert f'extern "C" __global__ void {name}(' in module_source()
    linear = _ptrs_entry_point(f"sl_linear_{'f32' if dtype == 'float32' else 'f64'}")
    assert f'extern "C" __global__ void {linear}(' in module_source()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_terrain_half_layer_from_the_bottom_levels_is_the_columns(dtype):
    """native_batch takes the bottom half-layer integral from the bottom
    two full levels and three interfaces: the same words as the whole
    column's last level."""
    rng = np.random.default_rng(8)
    nlev, ncol = 40, 500
    p_half = np.cumsum(rng.uniform(50.0, 4000.0, (nlev + 1, ncol)), axis=0)
    p_half = (p_half + 100.0).astype(dtype)
    p_full = np.sqrt(p_half[:-1] * p_half[1:]).astype(dtype)
    tv = rng.uniform(190.0, 310.0, (nlev, ncol)).astype(dtype)
    whole = HybridCoordinate.half_layer_thickness(
        tv, p_full, np.log(p_half[1:] / p_half[:-1]), np)
    tv_b, p_full_b, p_half_b = tv[-2:], p_full[-2:], p_half[-3:]
    bottom = HybridCoordinate.half_layer_thickness(
        tv_b, p_full_b, np.log(p_half_b[1:] / p_half_b[:-1]), np)
    assert bottom.dtype == whole.dtype
    np.testing.assert_array_equal(bottom[-1].view(np.uint8), whole[-1].view(np.uint8))
