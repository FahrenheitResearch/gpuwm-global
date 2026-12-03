"""Exact exponential hyperdiffusion in total spherical wavenumber."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .transform import SphericalHarmonicTransform

#: The spelling of [diffusion] background_fields.
BACKGROUND_FIELDS = ("all", "momentum")
#: The spectral fields "momentum" names.
MOMENTUM_FIELDS = ("vorticity", "divergence")


@dataclass(frozen=True)
class ExponentialHyperdiffusion:
    """exp(-(dt/tau) (n(n+1)/N(N+1))^order) per total degree n.

    ``background_order`` > 0 adds a second, lower-order term of the same
    form with its own e-folding time at the truncation, the way the
    operational spectral models drain the mesoscale band: IFS on its
    linear grid applies del^4 (order 2) at tau = 6 dt at the truncation
    (IFS Cy49r1 Part III, eq. 2.60), the spectral GFS an implicit del^8
    (order 4), FV3 GFS a sixth-order (order 3) divergence damping.  The
    order-16 drain alone bites only above about 0.85 N, so the band
    between it and the resolved cascade has no sink.  ``background_order``
    0 (the default) is exactly the single-term operator.
    """

    order: int = 4
    e_folding_time_s_at_truncation: float = 21_600.0
    preserve_degree: int = 1
    background_order: int = 0
    background_e_folding_time_s_at_truncation: float = 0.0
    #: "all": the background term acts on every diffused field, as the drain
    #: does.  "momentum": on vorticity and divergence only, the way FV3
    #: damps divergence and vorticity; temperature and moisture keep the drain
    #: alone, so the term does not diffuse them along the terrain-following
    #: model surfaces (IFS corrects its temperature diffusion to pressure
    #: surfaces for that reason, Part III below eq. 2.59).
    background_fields: str = "all"
    #: The top diffusion (``[diffusion] top_base_pa``, off by default): a third
    #: term of the same form, exp(-(dt/top_tau) w_k (n(n+1)/N(N+1))^top_order),
    #: on every LEVELLED field (vorticity, divergence, theta, vapour; the
    #: surface pressure has no level and keeps the drain alone).  ``w_k`` is the
    #: weight of model level k (top first), 1 at the lid and 0 at and below the
    #: base (``top_level_weights``, built by the runner from the level table with
    #: the eddy absorber's ln p cos^2 ramp).  It is scale-selective where the
    #: absorber is not: the absorber relaxes every eddy toward the zonal mean,
    #: this drains only the degrees next to the truncation.  An empty weight
    #: tuple (the default) is exactly the operator without it.
    top_order: int = 0
    top_e_folding_time_s_at_truncation: float = 0.0
    top_level_weights: tuple = ()

    def __post_init__(self) -> None:
        if self.background_fields not in BACKGROUND_FIELDS:
            raise ValueError(f"background_fields must be one of {BACKGROUND_FIELDS}")
        if self.order < 1:
            raise ValueError("hyperdiffusion order must be >= 1")
        if not math.isfinite(self.e_folding_time_s_at_truncation) or self.e_folding_time_s_at_truncation <= 0:
            raise ValueError("e-folding time must be finite and positive")
        if self.preserve_degree < 0:
            raise ValueError("preserve_degree must be >= 0")
        if self.background_order < 0:
            raise ValueError("background_order must be >= 0 (0 is off)")
        if self.background_order > 0:
            tau = self.background_e_folding_time_s_at_truncation
            if not math.isfinite(tau) or tau <= 0:
                raise ValueError("background e-folding time must be finite and positive when the term is on")
        if self.top_level_weights:
            tau = self.top_e_folding_time_s_at_truncation
            if self.top_order < 1 or not math.isfinite(tau) or tau <= 0:
                raise ValueError("the top diffusion needs top_order >= 1 and a finite positive e-folding time")
            if not all(0.0 <= float(w) <= 1.0 for w in self.top_level_weights):
                raise ValueError("top_level_weights must lie in [0, 1]")

    @property
    def top_on(self) -> bool:
        return bool(self.top_level_weights) and any(float(w) > 0.0 for w in self.top_level_weights)

    def background_acts_on(self, field_name: str) -> bool:
        """Whether the background term acts on the named spectral field."""
        if self.background_order == 0:
            return False
        return self.background_fields == "all" or field_name in MOMENTUM_FIELDS

    def _exponent(self, truncation: int, dt_s: float, background: bool):
        n = np.arange(truncation + 1, dtype=np.float64)
        lam = n * (n + 1.0)
        top = max(1.0, lam[-1])
        exponent = -(float(dt_s) / self.e_folding_time_s_at_truncation) * (lam / top) ** self.order
        if self.background_order > 0 and background:
            exponent = exponent - (
                float(dt_s) / self.background_e_folding_time_s_at_truncation
            ) * (lam / top) ** self.background_order
        return exponent, lam / top

    def factors(self, transform: SphericalHarmonicTransform, dt_s: float, *, background: bool = True):
        xp = transform.backend.xp
        exponent, _ = self._exponent(transform.truncation, dt_s, background)
        factor = np.exp(exponent)
        factor[: self.preserve_degree + 1] = 1.0
        return xp.asarray(factor, dtype=transform.backend.float_dtype)

    def level_factors(self, transform: SphericalHarmonicTransform, dt_s: float, *, background: bool = True):
        """``(nlev, T+1)``: the drain (and background term) with the top
        diffusion added level by level, ``top_level_weights`` long."""
        xp = transform.backend.xp
        exponent, ratio = self._exponent(transform.truncation, dt_s, background)
        weights = np.asarray(self.top_level_weights, dtype=np.float64)
        top_term = (float(dt_s) / self.top_e_folding_time_s_at_truncation) * ratio ** self.top_order
        factor = np.exp(exponent[None, :] - weights[:, None] * top_term[None, :])
        factor[:, : self.preserve_degree + 1] = 1.0
        return xp.asarray(factor, dtype=transform.backend.float_dtype)

    def apply(self, coeff, transform: SphericalHarmonicTransform, dt_s: float, *, strength: float = 1.0,
              background: bool = True):
        if strength < 0 or not math.isfinite(strength):
            raise ValueError("diffusion strength must be finite and nonnegative")
        if self.top_on and getattr(coeff, "ndim", 0) == 3:
            if coeff.shape[0] != len(self.top_level_weights):
                raise ValueError(
                    f"the top diffusion has {len(self.top_level_weights)} level weights; "
                    f"the field has {coeff.shape[0]} levels"
                )
            factor = self.level_factors(transform, dt_s, background=background) ** float(strength)
            return transform.project(coeff * factor[:, :, None])
        factor = self.factors(transform, dt_s, background=background) ** float(strength)
        return transform.project(coeff * factor[:, None])
