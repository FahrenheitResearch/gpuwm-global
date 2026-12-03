# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Optional changes to the adjoint's derivative (experimental; every one off by default).

With the defaults (``Regularisation()``) the adjoint is the derivative of the engine's step as
docs/adjoint.md describes it, and nothing here changes a number. Each option changes the derivative
the adjoint computes, never the forward: the engine's own kernels run the steps that are recorded,
byte for byte as with nothing attached. Each one is a weight W fixed by the recorded forward state
and applied to a tangent in the reverse sweep, so the adjoint stays the transpose of the
correspondingly weighted tangent-linear.

``cloud_fraction`` ("live" default, or "held")
    "held" is an approximation: the derivative of radiation through the cloud optics is set to zero
    in every layer whose cloud fraction is below 0.999 (partial cloud, where the McICA subcolumns of
    a finite change flip), and kept in overcast layers and in the clear-sky terms (gases, Planck,
    surface). The sensitivity of radiation to cloud fraction, and to partial cloud's water and ice,
    is omitted.
``pbl_top_width`` (model levels, default 0.0, off)
    The YSU tendencies' derivative is multiplied by 1 - exp(-0.5 ((k - (kpbl - 1)) / w)^2), which
    damps it within about w levels of the boundary-layer top (a step the forward takes discretely),
    and the boundary-layer height's derivative by 1 / (1 + w).
``convection_trigger_width`` (K per half step, default 0.0, off)
    The New Tiedtke tendencies' derivative in each column is multiplied by E^2 / (E^2 + w^2), E the
    column's largest convective heating per half step (K, moisture counted as latent heat), so
    columns at the edge of triggering lose their tangent and strong convection keeps it.
``freeze_width_k`` (K, default 0.0, off) and ``microphysics_threshold`` (kg/kg, default 0.0, off)
    The Morrison tendencies' derivative (output minus input; the input's own identity is kept) is
    multiplied by 1 - exp(-0.5 ((T - 273.15) / w_T)^2) and by q^2 / (q^2 + w_q^2), q the total
    condensate, and the precipitation rates' derivative by the column's largest of those weights.

Python::

    from arwen_global.ad import Adjoint, Regularisation
    Adjoint(model, cfg, regularisation=Regularisation(cloud_fraction="held"))

Command line: ``--cloud-fraction held``, ``--pbl-top-width W``, ``--convection-trigger-width W``,
``--freeze-width-k W`` and ``--microphysics-threshold W`` on ``gpuwm-global adjoint-test`` and
``gpuwm-global sensitivity``.
"""
from __future__ import annotations

import contextlib
import dataclasses
import math

__all__ = ["Regularisation", "CLOUD_FRACTION_MODES", "current", "use", "ysu_pbl_top_weight",
           "ntiedtke_trigger_weight", "morrison_tendency_weight", "cloud_edge_weight"]

CLOUD_FRACTION_MODES = ("live", "held")
_WIDTHS = ("pbl_top_width", "convection_trigger_width", "freeze_width_k", "microphysics_threshold")


@dataclasses.dataclass(frozen=True)
class Regularisation:
    """Derivative-only options of the adjoint; the defaults are the derivative of the engine's step."""

    cloud_fraction: str = "live"
    pbl_top_width: float = 0.0
    convection_trigger_width: float = 0.0
    freeze_width_k: float = 0.0
    microphysics_threshold: float = 0.0

    def __post_init__(self):
        if self.cloud_fraction not in CLOUD_FRACTION_MODES:
            raise ValueError(f"cloud_fraction must be one of {CLOUD_FRACTION_MODES}, not {self.cloud_fraction!r}")
        for name in _WIDTHS:
            w = float(getattr(self, name))
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"{name} must be a finite number >= 0 (0 is off), not {w!r}")
            object.__setattr__(self, name, w)

    @property
    def active(self) -> bool:
        return self.cloud_fraction != "live" or any(getattr(self, n) > 0.0 for n in _WIDTHS)

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


_DEFAULT = Regularisation()
_CURRENT = [_DEFAULT]


def current() -> Regularisation:
    """The options the recorder reads while a window is recorded."""
    return _CURRENT[0]


@contextlib.contextmanager
def use(reg: Regularisation | None):
    """Put ``reg`` (None: the defaults) in force for the body; the previous options come back after."""
    prev = _CURRENT[0]
    _CURRENT[0] = reg if reg is not None else _DEFAULT
    try:
        yield _CURRENT[0]
    finally:
        _CURRENT[0] = prev


# --------------------------------------------------------------------------- the weights
def ysu_pbl_top_weight(kpbl, nz: int, width_levels: float):
    """(nz, ny, nx) weight 1 - exp(-0.5 ((k - (kpbl - 1)) / w)^2); None when the option is off."""
    if width_levels <= 0.0:
        return None
    import cupy as cp
    import numpy as np
    k_idx = cp.arange(nz, dtype=cp.float32)[:, None, None]
    k_top = (kpbl.astype(cp.float32) - np.float32(1.0))[None, :, :]
    dist = (k_idx - k_top) / np.float32(width_levels)
    return (np.float32(1.0) - cp.exp(np.float32(-0.5) * dist * dist)).astype(cp.float32, copy=False)


def ntiedtke_trigger_weight(rthcuten, rqvcuten, dt_s: float, width_k: float):
    """(1, ny, nx) weight E^2 / (E^2 + w^2) from the recorded convective rates; None when off."""
    if width_k <= 0.0:
        return None
    import cupy as cp
    import numpy as np
    dth = cp.abs(rthcuten.astype(cp.float32)) * np.float32(dt_s)
    dqv = cp.abs(rqvcuten.astype(cp.float32)) * np.float32(2500.0 * dt_s)
    e = cp.max(dth + dqv, axis=0, keepdims=True)
    e2 = e * e
    return (e2 / (e2 + np.float32(width_k * width_k))).astype(cp.float32, copy=False)


def morrison_tendency_weight(temp_k, qc, qr, qi, qs, qg, freeze_width_k: float, threshold: float):
    """(nz, ny, nx) weight on the Morrison tendencies' derivative; None when both options are off."""
    if freeze_width_k <= 0.0 and threshold <= 0.0:
        return None
    import cupy as cp
    import numpy as np
    w = cp.ones(temp_k.shape, dtype=cp.float32)
    if freeze_width_k > 0.0:
        d = (temp_k.astype(cp.float32) - np.float32(273.15)) / np.float32(freeze_width_k)
        w = w * (np.float32(1.0) - cp.exp(np.float32(-0.5) * d * d))
    if threshold > 0.0:
        z = np.float32(0.0)
        q = (cp.maximum(qc, z) + cp.maximum(qr, z) + cp.maximum(qi, z) + cp.maximum(qs, z)
             + cp.maximum(qg, z)).astype(cp.float32)
        q2 = q * q
        w = w * (q2 / (q2 + np.float32(threshold * threshold)))
    return w.astype(cp.float32, copy=False)


def cloud_edge_weight(cldfra):
    """1 in overcast layers (cloud fraction >= 0.999), 0 elsewhere: the "held" cloud optics weight."""
    import cupy as cp
    import numpy as np
    return cp.where(cldfra >= np.float32(0.999), np.float32(1.0), np.float32(0.0)).astype(cp.float32)


# --------------------------------------------------------------------------- the tape operations
def scale_derivative(tape, x, weight):
    """A new variable equal to ``x`` whose derivative is ``weight`` times x's (the forward is untouched).

    The tangent-linear is dy = W dx and the adjoint dx_bar += W y_bar: each other's transpose for a
    weight W fixed by the recorded forward.
    """
    from .autograd import Var
    if weight is None or tape is None or not isinstance(x, Var) or not x.requires_grad:
        return x
    out = tape.var(x.val, requires_grad=True, name=f"reg_{x.name}")
    w = weight

    def _bwd():
        if out.grad is not None:
            x.acc_grad(out.grad * w)

    tape.record("reg_scale_derivative", _bwd, out_vars=(out,))
    return out


def scale_tendency_derivative(tape, x_in, y_out, weight):
    """A new variable equal to ``y_out`` whose derivative is dx + W (dy - dx): the tendency's derivative
    weighted, the input's identity kept. Adjoint: x_bar += (1 - W) r_bar, y_bar += W r_bar."""
    from .autograd import Var
    has_x = isinstance(x_in, Var) and x_in.requires_grad
    has_y = isinstance(y_out, Var) and y_out.requires_grad
    if weight is None or tape is None or not (has_x or has_y):
        return y_out
    out = tape.var(y_out.val, requires_grad=True, name=f"regt_{y_out.name}")
    w = weight

    def _bwd():
        if out.grad is None:
            return
        g = out.grad
        one = g.dtype.type(1.0)
        if has_x:
            x_in.acc_grad(g * (one - w))
        if has_y:
            y_out.acc_grad(g * w)

    tape.record("reg_scale_tendency_derivative", _bwd, out_vars=(out,))
    return out
