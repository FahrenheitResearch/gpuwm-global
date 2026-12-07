# SPDX-License-Identifier: Apache-2.0
"""The coupled ocean's ice thickness at the hand-off to the atmosphere and its tapes is capped.

THE BREAKAGE THIS PREVENTS: gpuwm-ocean's air-side mean ice thickness is the remapped ice volume
over the remapped concentration wherever the concentration is above 1e-3.  Its thin-ice cells hold
volume with almost no area (the 72 h T255 + 1 degree run of the 0.5.2 walk: 11.1 m at 0.0012
concentration on its tape, and on the ocean grid 3,430 m at 1e-6 to 1e-3), and the ratio has no
bound of its own, so a tape or wrfout ICEDEPTH could carry any thickness.  The hand-off now caps it
at the analysis start's own cap (50 m); under the cap the planes are what they were, bit for bit.
On the CPU: the hand-off itself on a stand-in coupler."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from arwen_global.ocean_coupled import coupler as C


def _surface_planes_of(host, fields):
    return C.CoupledOceanIceProvider._surface_planes(host, fields, np)


def test_the_hand_off_caps_the_thickness_and_leaves_the_rest_alone():
    thick = np.array([0.0, 0.85, 3.02, 11.093461, 49.99, 3430.0, 6.22e293])
    conc = np.array([0.0, 0.9, 0.95, 0.0011743358, 0.002, 0.0011, 0.0015])
    out = _surface_planes_of(SimpleNamespace(shape=(1, thick.size), owned=np.ones((1, thick.size), bool),
                                             _on=lambda xp, name, value: value),
                             {"sst": np.full(thick.size, 271.0), "ice_frac": conc, "ice_thick": thick,
                              "ssh": np.zeros(thick.size), "u": np.zeros(thick.size),
                              "v": np.zeros(thick.size), "hbl": np.zeros(thick.size)})
    atm = out[C.PREFIX + "ice_thick_atm"].ravel()
    tape = out[C.TAPE_PREFIX + "ice_thick_m"].ravel()
    assert C.ICE_THICK_CAP_M == 50.0
    assert np.array_equal(atm[:5], thick[:5]), "under the cap the hand-off is the field, bit for bit"
    assert np.array_equal(tape[:5], thick[:5].astype(np.float32))
    assert atm[5:].tolist() == [50.0, 50.0] and tape[5:].tolist() == [50.0, 50.0]
    assert np.isfinite(atm).all() and np.isfinite(tape).all()
    assert np.array_equal(out[C.TAPE_PREFIX + "ice_conc"].ravel(), conc.astype(np.float32))
