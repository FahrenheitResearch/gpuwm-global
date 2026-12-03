"""The dynamic ocean's bottom slivers: a partial bottom face thinner than half its level moves with the
face above it (OceanModel._bottom_sliver_coupling, OceanParams.bottom_sliver_frac).

On the 1 degree grid from a GODAS start, such slivers carried the deepest fast currents left after the
deep-trench fix: 0.54 m/s westward at 3,278 m on the 66 m face at 55.5S 304.5E (Drake Passage, the foot of
the North Scotia Ridge) while the face above moved at 0.16 m/s; below 2,000 m every face over 0.3 m/s was a
sliver.  These checks are the mechanism on a small ocean, in seconds on a CPU."""
from __future__ import annotations

import numpy as np

from arwen_global.ocean_dyn.grid import idealized
from arwen_global.ocean_dyn.model import OceanModel, OceanParams


def _channel(depth_m):
    # three rows on the equator (f nearly 0), eight periodic columns, three levels of 100 m
    return idealized(lat_edges_deg=np.array([-1.5, -0.5, 0.5, 1.5]), lon_edges_deg=np.arange(0.0, 9.0),
                     z_edges_m=np.array([0.0, 100.0, 200.0, 300.0]),
                     depth_m=np.full((3, 8), float(depth_m)))


def _run(g, params, hours=6):
    m = OceanModel(g, params, np)
    z = g.z_t_nom[:, None, None]
    T = 2.0 + 20.0 * np.exp(-z / 100.0) + np.zeros((g.nz, g.ny, g.nx))   # stable: interior viscosity 1e-4
    S = np.full_like(T, 35.0)
    u = np.zeros_like(T)
    u[2] = 0.5                                                           # only the bottom face moves
    st = m.new_state(T, S, u=u)
    for _ in range(hours):
        st, _ = m.step(st, {})
    return st


_QUIET = dict(advection=False, viscosity=False, kpp=False, gm=False, surface_fluxes=False, sponge=False,
              sss_piston_m_per_day=None)


def test_a_bottom_sliver_moves_with_the_face_above():
    g = _channel(240.0)                      # the bottom cell is 40 m of a 100 m level
    assert float(g.dzu[2, 1, 0]) == 40.0
    st = _run(g, OceanParams(**_QUIET))
    # the pair carries one velocity within hours (left alone, the next test, the sliver keeps most of its
    # speed: interior viscosity 1e-4 m2 s-1 couples 40 m to 100 m in about a year)
    assert abs(float(st["u"][2, 1, 3] - st["u"][1, 1, 3])) < 0.02
    # and the column keeps its momentum (a diffusion), less the bottom drag
    h = g.dzu[:, 1, 3].astype(float)
    assert 0.8 * 0.5 * 40.0 < float((h * st["u"][:, 1, 3]).sum()) <= 0.5 * 40.0


def test_the_sliver_coupling_switches_off_and_left_alone_the_sliver_runs_on():
    g = _channel(240.0)
    st = _run(g, OceanParams(**_QUIET, bottom_sliver_frac=0.0))
    assert float(st["u"][2, 1, 3] - st["u"][1, 1, 3]) > 0.3


def test_a_bottom_face_of_half_a_level_or_more_is_left_alone():
    g = _channel(270.0)                      # the bottom cell is 70 m of a 100 m level
    a = _run(g, OceanParams(**_QUIET, bottom_sliver_frac=0.0))
    b = _run(g, OceanParams(**_QUIET))
    for name in ("u", "v", "theta", "salt", "eta", "ubt", "vbt"):
        assert np.array_equal(a[name], b[name]), name


def test_a_checkpoint_written_before_the_sliver_fix_is_refused_by_name():
    import pytest

    from arwen_global.ocean_rules import IDENTITY_KEY, check_restart_identity

    now = {"ocean_mode": "dynamic", "ocean_parameters": OceanParams().identity()}
    assert now["ocean_parameters"]["bottom_sliver_frac"] == 0.5
    before = {"ocean_mode": "dynamic",
              "ocean_parameters": {k: v for k, v in now["ocean_parameters"].items()
                                   if k != "bottom_sliver_frac"}}
    with pytest.raises(ValueError, match="before 0.5.0's bottom-sliver fix"):
        check_restart_identity(now, {IDENTITY_KEY: before}, "checkpoint")
    check_restart_identity(now, {IDENTITY_KEY: dict(now)}, "checkpoint")
    other = {**now, "ocean_parameters": {**now["ocean_parameters"], "bottom_sliver_frac": 0.0}}
    with pytest.raises(ValueError, match="another ocean boundary"):
        check_restart_identity(now, {IDENTITY_KEY: other}, "checkpoint")
