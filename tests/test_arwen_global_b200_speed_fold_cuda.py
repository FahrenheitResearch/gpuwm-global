"""Card half of test_arwen_global_b200_speed_fold.py: the first Legendre band read in
place and the retained bands return the bits the scratch expansion returned on the card."""
from __future__ import annotations

import numpy as np
import pytest

from arwen_global.spectral.transform import BandedLegendreTable, SphericalHarmonicTransform


@pytest.mark.gpu
def test_first_band_read_in_place_and_retained_bands_are_the_same_bits_on_the_card():
    cupy = pytest.importorskip("cupy")
    rng = np.random.default_rng(7)
    plain = SphericalHarmonicTransform.create(
        85, backend="cupy", precision="float32")
    kept = SphericalHarmonicTransform.create(
        85, backend="cupy", precision="float32", retain_legendre_bands=True)
    for lead in ((), (1,), (2,), (40,)):
        field = rng.standard_normal((*lead, plain.grid.nlat, plain.grid.nlon))
        grid = cupy.asarray(field, dtype=cupy.float32)
        a = plain.forward(grid)
        b = kept.forward(grid)
        assert cupy.array_equal(a, b), lead
        assert cupy.array_equal(plain.inverse(a), kept.inverse(b)), lead
        ga = plain.gradient(a)
        gb = kept.gradient(b)
        for x, y in zip(ga, gb):
            assert cupy.array_equal(x, y), lead


@pytest.mark.gpu
def test_the_first_band_read_in_place_is_the_scratch_expansion_on_the_card():
    """The first band handed to the GEMM as its own packed block returns
    the bits the scratch copy of it returned: a table whose first block
    is a non-contiguous copy of the same values takes the scratch path."""
    cupy = pytest.importorskip("cupy")
    rng = np.random.default_rng(11)
    t = SphericalHarmonicTransform.create(85, backend="cupy", precision="float32")
    for name in ("_analysis", "_basis"):
        table = getattr(t, name)
        old = BandedLegendreTable(table.xp, table.dtype, table.truncation,
                                  table.nlat, table.layout, table.band)
        for m0, m1, block in table.blocks:
            old.append(m0, m1, cupy.asfortranarray(block) if m0 == 0 else block)
        assert not old.blocks[0][2].flags.c_contiguous
        k = t.grid.nlat if table.layout == "jn" else t.truncation + 1
        for lead in ((1,), (2,), (40,)):
            values = (rng.standard_normal((*lead, k, t.truncation + 1))
                      + 1j * rng.standard_normal((*lead, k, t.truncation + 1)))
            values = cupy.asarray(values, dtype=cupy.complex64)
            a = t._batched_contract(values.copy(), table)
            b = t._batched_contract(values.copy(), old)
            assert cupy.array_equal(a, b), (name, lead)
