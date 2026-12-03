"""The shared ice-advection geometry on a card: the bytes of the per-field form (see the CPU file)."""
from __future__ import annotations

import pytest

from test_arwen_global_ice_advection_geometry import _check

cp = pytest.importorskip("cupy")


def test_shared_ice_advection_geometry_same_bytes_gpu():
    _check(cp)
