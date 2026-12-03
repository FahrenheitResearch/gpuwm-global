# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Experimental, off by default: ArWen Global's atmosphere coupled to the gpuwm-ocean ocean and
sea-ice model (``[ocean] mode = "coupled_ocean"``, ``gpuwm-global run --coupled-ocean CASE``).

ArWen Global carries only the atmosphere's side here (:mod:`.coupler`); the ocean is the
gpuwm-ocean package (``pip install "gpuwm-global[ocean]"``), reached through its coupling
interface. Nothing here is imported unless the mode is asked for. docs/ARWEN_GLOBAL_COUPLED_OCEAN.md.
"""
from __future__ import annotations

from .package import OceanPackageMissing, ocean_package

__all__ = ["OceanPackageMissing", "ocean_package"]
