"""The adjoint's absorber ramp against the forecast's, on a card, word for word.

THE BREAKAGE THIS PREVENTS: an adjoint that differentiates another absorber than the one the forecast
runs.  Both adjoint steps (ad/ops/physics_half_ad.py, ad/ops/tempo_edmf_step_ad.py) call
dynamics.absorber_ramp on their recorded operations with the forecast's dtype; here the recorded
operations and the forecast's array module give the same float32 words on a column of ring pressures,
for the ln p ramp (the default since 0.5.0) and the pressure ramp.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from conftest import requires_gpu  # noqa: E402

COLUMN_PA = np.array([101.3, 120.0, 170.0, 240.0, 330.0, 460.0, 499.9, 640.0, 900.0, 1500.0, 3000.0, 5000.0, 8000.0],
                     dtype=np.float32)


@requires_gpu
@pytest.mark.parametrize("kind,base", [("log_pressure", 500.0), ("pressure", 5000.0), ("log_pressure", 30.0)])
def test_the_adjoint_ramp_is_the_forecasts_word_for_word(kind, base):
    from arwen_global.ad.autograd import RecordingTape, v_clip, v_log, v_maximum
    from arwen_global.dynamics import absorber_ramp

    ring_p = cp.asarray(COLUMN_PA[:, None, None])
    ring_lid = cp.asarray(np.array([[100.0]], dtype=np.float32))
    forward = absorber_ramp(ring_p, ring_lid, base, kind, log=cp.log, maximum=cp.maximum, clip=cp.clip)
    tape = RecordingTape()
    p_var = tape.var(ring_p.copy(), requires_grad=True)
    lid_var = tape.var(ring_lid.copy(), requires_grad=True)
    recorded = absorber_ramp(p_var, lid_var, base, kind, log=v_log, maximum=v_maximum, clip=v_clip,
                             const=np.float32)
    got = recorded.val
    assert got.dtype == forward.dtype == cp.float32
    assert cp.asnumpy(got).tobytes() == cp.asnumpy(forward).tobytes()


def _absorber_model(kind, base):
    from types import SimpleNamespace

    model = SimpleNamespace(sponge_base_pa=base, sponge_lid_relaxation_time_s=900.0, sponge_absorber_ramp=kind,
                            sponge_mean_drag_base_pa=500.0, sponge_mean_drag_time_s=432_000.0,
                            sponge_heat_booking=True)
    return model


@requires_gpu
@pytest.mark.parametrize("kind,base", [("log_pressure", 500.0), ("pressure", 5000.0)])
def test_the_recorded_absorber_step_is_its_own_derivative(kind, base):
    """The adjoint's absorber step alone (ad/ops/absorber_ad.py, which both adjoint steps call): the gradient
    of a random functional of its outputs, dotted with a random direction, against the central difference of
    the same step along that direction, in float64.  Winds, theta and the pressures that set the ramp all
    carry the direction, so the ramp's own derivative is in it."""
    from arwen_global.ad.autograd import RecordingTape, v_sum
    from arwen_global.ad.ops.absorber_ad import absorber_step

    rng = np.random.default_rng(7)
    nlev, nlat, nlon = 6, 3, 16
    lid = 100.0
    p_full0 = np.array([130.0, 210.0, 330.0, 560.0, 1200.0, 6000.0])[:, None, None] * (
        1.0 + 0.01 * rng.standard_normal((nlev, nlat, nlon)))
    p_half0 = np.concatenate([np.full((1, nlat, nlon), lid), 0.5 * (p_full0[:-1] + p_full0[1:]),
                              np.full((1, nlat, nlon), 9000.0)])
    x0 = {"u": 20.0 + 8.0 * rng.standard_normal((nlev, nlat, nlon)),
          "v": 5.0 * rng.standard_normal((nlev, nlat, nlon)),
          "th": 300.0 + 30.0 * rng.standard_normal((nlev, nlat, nlon)),
          "pf": p_full0, "ph": p_half0}
    w = {k: rng.standard_normal(x0["u"].shape) for k in ("u", "v", "th")}
    d = {k: rng.standard_normal(a.shape) * (1.0 if k in ("u", "v", "th") else 0.5) for k, a in x0.items()}
    model = _absorber_model(kind, base)
    model._sponge_levels = lambda: int(np.count_nonzero(p_full0.mean(axis=(1, 2)) < base))

    def functional(x, record=False):
        tape = RecordingTape()
        v = {k: tape.var(cp.asarray(a), requires_grad=record) for k, a in x.items()}
        u_out, v_out, th_out = absorber_step(model, v["u"], v["v"], v["th"], v["pf"], v["ph"], 300.0, np.float64)
        j = (v_sum(u_out * cp.asarray(w["u"])) + v_sum(v_out * cp.asarray(w["v"]))
             + v_sum(th_out * cp.asarray(w["th"])))
        value = float(j.val)  # read before the reverse sweep, which releases the recorded values
        if record:
            tape.backward([j], [cp.asarray(1.0)])
            return value, {k: (np.zeros_like(x[k]) if v[k].grad is None else cp.asnumpy(v[k].grad))
                           for k in x}
        return value, None

    _, grad = functional(x0, record=True)
    adjoint = sum(float(np.sum(grad[k] * d[k])) for k in x0)
    for eps in (1.0e-4, 1.0e-5):
        jp, _ = functional({k: a + eps * d[k] for k, a in x0.items()})
        jm, _ = functional({k: a - eps * d[k] for k, a in x0.items()})
        central = (jp - jm) / (2.0 * eps)
        assert abs(central - adjoint) <= 1.0e-6 * max(1.0, abs(adjoint)), (kind, eps, central, adjoint)
