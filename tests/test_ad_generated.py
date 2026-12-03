"""The adjoint's committed derivative kernels and its operation tape (needs CuPy importable).

THE BREAKAGES THESE PREVENT.
- A committed derivative under arwen_global/ad/kernels/generated/ that is no
  longer what the generator makes from the package's own kernels (a hand edit,
  or a generator change without a regeneration): regenerating must give the
  committed bytes.  `python -m arwen_global.ad.generated --write` regenerates.
- An operation tape that reverses out of order, or that accepts a snapshot it
  does not hold.

The generator and the tape import CuPy at module scope, so the suite's
collection hook marks this module as a device module: it runs in the GPU tier
(CuPy installed, a card asked for), not under `-m "not gpu"`.
"""
from __future__ import annotations

import pytest


def test_regenerating_the_derivatives_gives_the_committed_bytes():
    pytest.importorskip("cupy")
    from arwen_global.ad import generated

    assert generated.check_all() == []


def test_the_operation_tape_runs_last_in_first_out_and_restores_snapshots():
    pytest.importorskip("cupy")
    np = pytest.importorskip("numpy")
    from arwen_global.ad.autograd import OperationTape, TapeError

    tape = OperationTape()
    order = []
    a = np.arange(4.0)
    sid = tape.snapshot_before_write(a)
    tape.record_op("first", lambda: order.append(("first", a.copy())), (sid,))
    a[:] = -1.0
    tape.record_op("second", lambda: order.append(("second", a.copy())), ())
    tape.reverse_all()
    assert [n for n, _ in order] == ["second", "first"]
    assert order[0][1].tolist() == [-1.0] * 4 and order[1][1].tolist() == [0.0, 1.0, 2.0, 3.0]
    with pytest.raises(TapeError):
        tape.record_op("bad", lambda: None, (99,))
    tape.close()
    with pytest.raises(TapeError):
        tape.record_op("closed", lambda: None)


def test_g2s_float64_bar_rises_only_to_the_dot_products_own_rounding_floor():
    """28 Nov 2026: G2's shortwave two-stream draw on the shipped case cancels to 1 part in 2.4e5, so float64
    cannot resolve its two sides below 5.4e-11; it missed 1e-12 by rounding (3.3e-12, the kernels' own measured
    noise), not by a wrong transpose.  The bar is max(1e-12, eps64 * sum|terms| / |dot|): without the terms it stays
    1e-12, and a miss above the floor still fails."""
    from arwen_global.ad import kernel_dot as kd

    plain = kd._check_dot(4151.876209823851, 4151.876209810347, kd.TOL64)
    assert not plain["pass"] and plain["tol"] == kd.TOL64 and "rounding_floor" not in plain
    floored = kd._check_dot(4151.876209823851, 4151.876209810347, kd.TOL64, 1.0e9)
    assert floored["pass"] and abs(floored["rounding_floor"] - kd.EPS64 * 1.0e9 / 4151.876209823851) < 1e-20
    assert not kd._check_dot(4151.0, 4152.0, kd.TOL64, 1.0e9)["pass"]
    # a dot product that does not cancel keeps the 1e-12 bar
    assert kd._check_dot(1.0, 1.0 + 2e-12, kd.TOL64, 1.0)["tol"] == kd.TOL64


def test_g2s_float32_bar_rises_only_to_the_float32_rounding_floor():
    """28 Nov 2026: on the T127 real start G2's spectral-diffusion draw (seed 101) cancels to 1 part in 1.4e7
    (dot -0.0299 against sum|terms| 4.06e5; replayed on the CPU to every printed digit), so float32 cannot resolve
    its two sides below eps32 * 4.06e5 / 0.0299 = 1.6; it missed 2e-5 by 1.9e-4, rounding of an operator that is
    exactly self-adjoint (a real factor per degree), not a wrong transpose.  The float32 bar is max(2e-5,
    eps32 * sum|terms| / |dot|), the float64 rule with float32's epsilon; a miss above that floor still fails."""
    from arwen_global.ad import kernel_dot as kd

    lhs, rhs, terms = -0.029933647791949625, -0.0299394412102032, 4.0626e5
    assert not kd._check_dot(lhs, rhs, kd.TOL32)["pass"]
    floored = kd._check_dot(lhs, rhs, kd.TOL32, terms, kd.EPS32)
    assert floored["pass"] and abs(floored["rounding_floor"] - kd.EPS32 * terms / abs(rhs)) < 1e-12
    assert floored["sum_abs_terms"] == terms
    # float32's epsilon, not float64's: the same terms with eps64 leave the bar at 2e-5
    assert not kd._check_dot(lhs, rhs, kd.TOL32, terms)["pass"]
    # a float32 dot product that does not cancel keeps the 2e-5 bar, and a miss above the floor fails
    assert kd._check_dot(241.0377, 241.0377 * (1 + 1e-6), kd.TOL32, 1.0e4, kd.EPS32)["tol"] == kd.TOL32
    assert not kd._check_dot(-121.27, -121.87, kd.TOL32, 1.0e3, kd.EPS32)["pass"]


def test_g2s_row_whose_draw_cancels_past_the_cap_is_judged_again_in_the_self_dot_form():
    """A floor of 1.6 cannot fail any transpose.  A row whose floor exceeds FLOOR_CAP x its base bar is judged
    again with yb = A dx (one sign, no cancellation); it passes only if both the first draw (by its floor) and the
    self-dot draw pass, and the first draw's numbers stay in the receipt.  A row within the cap is not redrawn."""
    from arwen_global.ad import kernel_dot as kd

    coarse = kd._check_dot(-0.029933647791949625, -0.0299394412102032, kd.TOL32, 4.0626e5, kd.EPS32)
    good = kd._check_dot(1000.0, 1000.0 * (1 + 1e-7), kd.TOL32, 1000.0, kd.EPS32)
    wrong = kd._check_dot(1000.0, 1007.0, kd.TOL32, 1000.0, kd.EPS32)   # a dropped 0.7 % term
    assert coarse["pass"] and kd._coarse(coarse) and not kd._coarse(good)
    r = kd._well_conditioned("t", coarse, None, lambda: (good, None))
    assert r["pass"] and r["form"] == "self" and r["first_draw"]["fp32"] is coarse and r["self_dot_floor_within_cap"]
    assert abs(r["first_draw_floor"] - coarse["rounding_floor"]) < 1e-12
    assert not kd._well_conditioned("t", coarse, None, lambda: (wrong, None))["pass"]

    def never():
        raise AssertionError("a row within the cap is not redrawn")

    r = kd._well_conditioned("t", good, None, never)
    assert r["pass"] and r["form"] == "random"
    # the float64 side alone can trigger it (cap 1e-10 there)
    c64 = kd._check_dot(1.0, 1.0 + 1e-10, kd.TOL64, 1.0e7)
    assert kd._coarse(c64) and kd._well_conditioned("t", good, c64, lambda: (good, good))["form"] == "self"
