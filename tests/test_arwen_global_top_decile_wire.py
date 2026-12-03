"""The spectral top-decile wire trips on growth a level holds, not on a burst passing through it.

THE BREAKAGE THIS PREVENTS.  On the T255 L127 tempo_edmf day (GDAS 2026-11-20 00Z) the wire fired at step 80 at
level 10 (0.63 hPa), 2.21 against 2.1, on a burst of near-truncation vorticity over Tibet that moved down one level
per sample and fell back at the next, the band ending the day below its start.  Draining the band three times
harder left the wire firing at 2.44: the single-sample ratio read how bursty the band's source is, so the warning
said "pile-up" on a day with none and could not be cleared by any damping.  These replay that day's own samples
through the live wire (it fired there on the tree before, 74f90fa) and keep a held growth tripping.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arwen_global.insitu.tripwires import THRESHOLDS, TripwireSet

SAMPLES = json.loads((Path(__file__).parent / "data" / "l127_tempo_edmf_top_decile_samples.json")
                     .read_text(encoding="utf-8"))


def _replay(samples):
    wires = TripwireSet(precision="float32", maximum_cfl=0.75)
    trips = []
    for s in samples:
        trips += wires.evaluate_spectra({"kind": "spectra", "time_s": 300.0 * s["step"], **s})
    return trips


def _old_rule(samples, threshold=2.1, window=6):
    """The wire before: one sample's ratio to the trailing mean, max over levels."""
    history, worst = [], (0.0, None, None)
    for s in samples:
        band = [r + d for r, d in zip(s["rot_top_decile_by_level"], s["div_top_decile_by_level"])]
        if len(history) >= 2:
            for level, value in enumerate(band):
                trailing = sum(h[level] for h in history) / len(history)
                if trailing > 0 and value / trailing > worst[0]:
                    worst = (value / trailing, s["step"], level)
        history = (history + [band])[-window:]
    return worst


@pytest.mark.parametrize("arm", ["shipped", "band_drained"])
def test_the_l127_tempo_edmf_burst_fired_the_old_wire_and_does_not_fire_the_held_one(arm):
    ratio, step, level = _old_rule(SAMPLES[arm])
    assert ratio > THRESHOLDS["spectral_top_decile_growth"][1]
    assert (step, level) in {(80, 10), (70, 9)}
    assert _replay(SAMPLES[arm]) == []


def test_a_level_that_holds_its_growth_still_trips():
    """The shipped day's samples with level 10's rotational band times 2.5 at step 80 and growing 30 % a sample
    after it: a burst that stays and grows trips at the sample after its onset, at that level."""
    samples = json.loads(json.dumps(SAMPLES["shipped"]))
    for s in samples:
        if s["step"] >= 80:
            s["rot_top_decile_by_level"][10] *= 2.5 * 1.3 ** ((s["step"] - 80) // 10)
    trips = _replay(samples)
    assert trips and trips[0]["tripwire"] == "spectral_top_decile_growth"
    assert trips[0]["term"] == "top_decile_kinetic_energy_level_10" and trips[0]["step"] == 90
