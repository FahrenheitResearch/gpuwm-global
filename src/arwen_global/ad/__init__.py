# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Tangent-linear and adjoint of the ArWen Global full-physics step (experimental).

Nothing here is loaded by a forecast: the forecast doors never import this package, and the engine
consults only an empty launch-observer slot (``arwen_global.core.launch_observer``).

Doors:

- ``gpuwm-global adjoint-test --config C --steps N`` (Python: :func:`adjoint_test`)
- ``gpuwm-global sensitivity --config C --steps N --response FIELD[:lat0,lat1,lon0,lon1]``
  (Python: :func:`sensitivity`)
- :class:`Adjoint` for a gradient of any weighted sum of the window's outputs.

Experimental derivative-only options, every one off by default (:class:`Regularisation`,
``arwen_global.ad.options``): cloud optics held in partial cloud (an approximation that omits the
sensitivity of radiation to cloud fraction), and smoothing widths for the YSU boundary-layer top, the
New Tiedtke trigger and the Morrison freezing line and condensate threshold. None of them changes the
forecast that is recorded.

What is differentiated, held and refused, and the scope of each check: ``docs/adjoint.md``.
The derivative code is imported only when one of these is used.
"""
from __future__ import annotations

__all__ = ["Adjoint", "adjoint_test", "sensitivity", "Regularisation"]


def __getattr__(name):
    if name == "Regularisation":
        from .options import Regularisation
        return Regularisation
    if name in __all__:
        from . import api
        return getattr(api, name)
    raise AttributeError(name)
