"""The adjoint's derivative-only options on a host with no card.

THE BREAKAGES THESE PREVENT.
- An option on by default would change every gradient a user asks for without saying so.
- A negative or non-finite width would run a derivative nobody defined; the doors refuse it in one line.
- An option that reached the forecast: every one acts in the physics half step's recording only, after
  the engine's own kernels ran, through the two tape operations of arwen_global.ad.options.

Like tests/test_ad_cpu.py, this module must not spell a CuPy import (the CPU tiers would skip it).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import arwen_global
from arwen_global.ad import options
from arwen_global.ad.options import Regularisation

PKG = Path(arwen_global.__file__).resolve().parent


def test_every_option_is_off_by_default():
    r = Regularisation()
    assert r.as_dict() == {"cloud_fraction": "live", "pbl_top_width": 0.0, "convection_trigger_width": 0.0,
                           "freeze_width_k": 0.0, "microphysics_threshold": 0.0}
    assert not r.active and options.current() == r


@pytest.mark.parametrize("kw", [{"pbl_top_width": -1.0}, {"convection_trigger_width": float("nan")},
                                {"freeze_width_k": float("inf")}, {"microphysics_threshold": -1e-5},
                                {"cloud_fraction": "frozen"}])
def test_bad_values_are_refused_by_name(kw):
    with pytest.raises(ValueError, match=next(iter(kw))):
        Regularisation(**kw)


def test_use_puts_options_in_force_and_restores_them():
    on = Regularisation(cloud_fraction="held", pbl_top_width=1.0)
    with options.use(on):
        assert options.current() is on
    assert not options.current().active


def test_each_option_acts_only_in_the_recording_of_the_physics_half_step():
    src = (PKG / "ad" / "ops" / "physics_half_ad.py").read_text(encoding="utf-8")
    for needle in ('_reg.current().cloud_fraction == "held"', "_r.pbl_top_width > 0.0",
                   "_r.convection_trigger_width > 0.0", "_r.freeze_width_k > 0.0 or _r.microphysics_threshold > 0.0"):
        assert src.count(needle) == 1, needle
    # each weighting comes after the scheme's own kernels ran and its reverse was recorded
    for record, needle in (('tape.record("ysu_column", _bwd_ysu)', "_r.pbl_top_width > 0.0"),
                           ('tape.record("ntiedtke_20kernels", _bwd_ntiedtke)', "_r.convection_trigger_width > 0.0"),
                           ('tape.record("morrison_3stages", _bwd_morrison)', "_r.freeze_width_k > 0.0")):
        assert src.index(record) < src.index(needle), needle


def test_the_doors_refuse_a_negative_width_in_one_line():
    for door, extra in (("adjoint-test", []), ("sensitivity", ["--response", "sfc_temperature_k", "--out", "g.npz"])):
        proc = subprocess.run([sys.executable, "-m", "arwen_global", door, "--config", "arwen_global_adjoint_t42_l40",
                               "--steps", "1", *extra, "--pbl-top-width", "-1"], capture_output=True, text=True)
        assert proc.returncode == 2, (door, proc.stdout, proc.stderr)
        assert "pbl_top_width must be a finite number >= 0" in proc.stderr
        assert "Traceback" not in proc.stderr


def test_the_doors_list_the_options_as_experimental():
    from arwen_global.cli import build_parser
    parser = build_parser()
    args = parser.parse_args(["adjoint-test", "--config", "arwen_global_adjoint_t42_l40", "--cloud-fraction", "held",
                              "--pbl-top-width", "1", "--freeze-width-k", "1", "--microphysics-threshold", "1e-5",
                              "--convection-trigger-width", "0.5"])
    assert (args.cloud_fraction, args.pbl_top_width, args.freeze_width_k) == ("held", 1.0, 1.0)
    args = parser.parse_args(["sensitivity", "--config", "arwen_global_adjoint_t42_l40", "--steps", "1",
                              "--response", "sfc_temperature_k", "--out", "g.npz"])
    assert args.cloud_fraction == "live" and args.pbl_top_width == 0.0
