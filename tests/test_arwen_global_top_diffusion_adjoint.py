"""The adjoint of the scale-selective top diffusion reads the same operator and is its own transpose.

Every adjoint operator in arwen_global.ad.ops imports CuPy when it loads, so this check needs CuPy (a [gpu-*]
extra) even though its arithmetic runs on the host.  It lives in its own file because tests/conftest.py marks a
whole file that reaches CuPy as a card file: the operator's CPU checks stay in test_arwen_global_top_diffusion.py
and keep running on an install without CuPy, and this one is skipped by name there.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cupy")

from arwen_global.ad.ops import spectral_ad as sad  # noqa: E402
from arwen_global.spectral.diffusion import ExponentialHyperdiffusion  # noqa: E402
from arwen_global.spectral.transform import SphericalHarmonicTransform  # noqa: E402


def test_the_adjoint_reads_the_same_operator_and_it_is_its_own_transpose():
    t = SphericalHarmonicTransform.create(21)
    top = ExponentialHyperdiffusion(order=16, e_folding_time_s_at_truncation=720.0, top_order=16,
                                    top_e_folding_time_s_at_truncation=72.0, top_level_weights=(1.0, 0.5, 0.0))
    rng = np.random.default_rng(5)
    x = t.project(rng.standard_normal((3, 22, 22)) + 1j * rng.standard_normal((3, 22, 22)))
    y = t.project(rng.standard_normal((3, 22, 22)) + 1j * rng.standard_normal((3, 22, 22)))
    lhs = np.vdot(y, top.apply(x, t, 300.0)).real
    rhs = np.vdot(sad.diffusion_adj(top, y, t, 300.0), x).real
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), 1.0)
