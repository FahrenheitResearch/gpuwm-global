# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The ocean this mode couples to is the gpuwm-ocean package (distribution recast-woof-ocean,
import gpuwm_ocean), through its coupling interface.

ArWen Global carries no ocean of its own for ``[ocean] mode = "coupled_ocean"``: the ocean and
sea-ice model, its kernels, its derivatives, its real-Earth case builder and its remap are
gpuwm-ocean's, installed with ``pip install "gpuwm-global[ocean]"``. This module finds that
package and refuses by name when it is absent or older than the interface this mode calls.
"""
from __future__ import annotations

#: The distribution, the interface version this mode is written against, and the smallest
#: interface revision inside it (revision 1: ``OceanCoupler.fields``, ``flat_state``,
#: ``state_from_flat``; revision 2: ``OVER_ICE``, ``over_ice`` argument to ``step``,
#: ``ice_surface_fields``).
DISTRIBUTION = "recast-woof-ocean"
INTERFACE_VERSION = 1
INTERFACE_REVISION = 2
INSTALL = 'pip install "gpuwm-global[ocean]"'


class OceanPackageMissing(RuntimeError):
    """The coupled ocean was asked for and gpuwm-ocean cannot serve it."""


def ocean_package():
    """``(gpuwm_ocean.coupling module, installed version)``, or OceanPackageMissing naming
    what is wrong and what to install."""
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            installed = version(DISTRIBUTION)
        except PackageNotFoundError:
            installed = None
        from gpuwm_ocean import coupling
    except ImportError as exc:
        raise OceanPackageMissing(
            f'[ocean] mode = "coupled_ocean" couples to the {DISTRIBUTION} package, which is not '
            f"installed ({exc}); install it with: {INSTALL}") from exc
    got_v = getattr(coupling, "INTERFACE_VERSION", None)
    got_r = getattr(coupling, "INTERFACE_REVISION", 0)
    if got_v != INTERFACE_VERSION or got_r < INTERFACE_REVISION:
        raise OceanPackageMissing(
            f'[ocean] mode = "coupled_ocean" needs {DISTRIBUTION} coupling interface version '
            f"{INTERFACE_VERSION} at revision {INTERFACE_REVISION} or later; the installed "
            f"{DISTRIBUTION} {installed or '(version unknown)'} has version {got_v} revision "
            f"{got_r}; upgrade it with: {INSTALL}")
    return coupling, installed
