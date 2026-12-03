"""Isotropic spectral filter for the model orography (experimental).

``[initial] orography_filter_half_degree = n0`` multiplies the spectral
coefficients of the analysis surface geopotential by

    factor(n) = exp(-ln 2 * (n (n + 1) / (n0 (n0 + 1)))**2),   factor(0) = 1

before the model terrain is synthesized: half amplitude at total degree
n0, close to one well below it, falling fast above it, and the global mean
(degree 0) kept.  The coefficients are laid out [n, m] and the filtered
field is projected back onto the triangular truncation, as
``ExponentialHyperdiffusion.apply`` does.  ``n0 = 0`` is off and returns
the coefficients untouched.

:func:`default_orography_half_degree` of a truncation is the n0 that
leaves one tenth of the amplitude at the truncation, the Sardeshmukh-Hoskins
(1984) choice for this filter; a run states it to take the ringing of the
sharp cut off (0.5.0, opt-in).  Cut sharply at the truncation, the 0.25
degree analysis terrain rings: at T255 its coefficients still carry about a
third of their n = 100 amplitude at n = 255, and the cut put a
sign-changing ripple of 10 m RMS and up to 36 m on the open east Pacific
600-1200 km off the Andes (GDAS 2026-11-20 00Z), which the model's
convection turned into a lattice of rain cells.  Filtering it costs northern
500 hPa height and Andes rain (CHANGELOG 0.5.0), so no shipped day below
T533 states it.
"""
from __future__ import annotations

import math

import numpy as np

from .transform import SphericalHarmonicTransform


def orography_filter_factor(truncation: int, half_degree: float) -> np.ndarray:
    """The float64 factor for degrees ``0..truncation`` at half degree ``n0``.

    Pure NumPy, so it is testable without a device.  ``half_degree`` must
    be finite and positive; the config layer bounds it by the truncation.
    """
    n0 = float(half_degree)
    if not math.isfinite(n0) or n0 <= 0.0:
        raise ValueError(
            "orography filter half degree must be finite and positive "
            f"(got {half_degree!r}); 0 means off and builds no factor"
        )
    truncation = int(truncation)
    if truncation < 0:
        raise ValueError("truncation must be >= 0")
    degree = np.arange(truncation + 1, dtype=np.float64)
    ratio = degree * (degree + 1.0) / (n0 * (n0 + 1.0))
    factor = np.exp(-math.log(2.0) * ratio ** 2)
    factor[0] = 1.0
    return factor


#: The factor at the truncation that default_orography_half_degree leaves.
DEFAULT_FACTOR_AT_TRUNCATION = 0.1


def default_orography_half_degree(truncation: int) -> float:
    """The half degree that takes the sharp cut's ringing off, for a run to
    state: the n0 whose factor at ``truncation`` is
    :data:`DEFAULT_FACTOR_AT_TRUNCATION`.

    factor(N) = 0.1 means (N(N+1) / (n0(n0+1)))^2 = log2(10), so
    n0(n0+1) = N(N+1) / sqrt(log2 10): n0 = 188.75 at T255, 0.74 of the
    truncation at every size.
    """
    truncation = int(truncation)
    if truncation < 1:
        raise ValueError("truncation must be >= 1")
    target = truncation * (truncation + 1.0) / math.sqrt(
        math.log(1.0 / DEFAULT_FACTOR_AT_TRUNCATION) / math.log(2.0))
    return 0.5 * (math.sqrt(1.0 + 4.0 * target) - 1.0)


def filter_orography_coefficients(coeff, transform: SphericalHarmonicTransform,
                                  half_degree: float):
    """``coeff`` ([n, m] on ``transform``) with the orography filter applied.

    ``half_degree == 0`` returns ``coeff`` itself, unchanged, so the off
    path is the shipped arithmetic bit for bit.
    """
    if float(half_degree) == 0.0:
        return coeff
    xp = transform.backend.xp
    factor = orography_filter_factor(transform.truncation, half_degree)
    return transform.project(
        coeff * xp.asarray(factor, dtype=transform.backend.float_dtype)[:, None])
