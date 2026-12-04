# SPDX-License-Identifier: Apache-2.0
"""Moving sea ice's drag on the ocean, taken implicitly in the ocean's vertical momentum solve (gpuwm-global 0.5.1).

THE BREAKAGE: the ice-ocean stress handed to the ocean in taux/tauy is computed from the ocean velocity before the
step and acts on the 2 m top layer explicitly.  Past a relative speed of about h_top / (c_io dt) (about 0.5 m s-1 at a
quarter degree with a 720 s step) the top layer overshoots the ice and the overshoot grows each step (1.65 m s-1
under ice moving at 1 m s-1 after one 720 s step, against 0.62 m s-1 with the drag taken implicitly).
"""
from __future__ import annotations

import numpy as np

from arwen_global.ocean_dyn import model as M
from arwen_global.ocean_dyn.model import OceanModel, OceanParams, RHO0
from arwen_global.ocean_dyn.tripolar import idealized_tripolar, level_edges_gfsv17


def _setup(dt=720.0):
    z = level_edges_gfsv17(nlev=75, bottom_m=1000.0)
    z = z[z <= 1000.0 + 1e-9]
    g = idealized_tripolar(nx=16, ny_south=4, ny_merc=6, ny_bipolar=4, nz=len(z) - 1, depth_m=1000.0, z_edges_m=z)
    p = OceanParams(dt=dt, gm=False, kpp=True, sponge=False, sss_piston_m_per_day=None, sea_ice="mevp_5cat",
                    substeps=g.barotropic_substeps(dt))
    om = OceanModel(g, p, np)
    nz, ny, nx = len(z) - 1, g.ny, g.nx
    zc = 0.5 * (z[1:] + z[:-1])
    T = np.broadcast_to((-1.0 + 3.0 * (1.0 - np.exp(-zc / 20.0)))[:, None, None], (nz, ny, nx)).copy()
    S = np.broadcast_to((33.0 + 1.5 * (1.0 - np.exp(-zc / 10.0)))[:, None, None], (nz, ny, nx)).copy()
    return g, p, om, om.new_state(T, S), float(z[1] - z[0])


def _top_u(st, g):
    um = np.asarray(g.on(np)["umask"][0])
    return float(np.max(np.where(um, st["u"][0], 0.0)))


def test_the_model_declares_implicit_ice_drag():
    assert getattr(M, "ICE_DRAG_IMPLICIT", False) is True


def test_moving_ice_drags_the_top_layer_without_overshooting_it():
    g, p, om, st, h_top = _setup()
    ny, nx = g.ny, g.nx
    u_ice = 1.0
    k = 2.0 * p.c_io * u_ice * p.dt / h_top
    assert k > 2.0, f"the case must sit past the explicit limit (k = {k:.2f})"
    zero = np.zeros((ny, nx))
    ice = np.where(g.wet, 1.0, 0.0)
    fc = {"q_ns": zero, "q_sw": zero, "fw": zero, "taux": zero, "tauy": zero, "ice": ice,
          "ice_u": np.full((ny, nx), u_ice), "ice_v": zero}
    st1, _ = om.step(st, fc)
    u1 = _top_u(st1, g)
    assert 0.05 * u_ice < u1 < u_ice, f"top layer {u1:.3f} m s-1 under ice moving at {u_ice} m s-1"
    # the explicit stress the 0.5.0 couplers hand over (rho0 c_io a |du| du with the ocean at rest) overshoots
    tau = np.where(g.wet, RHO0 * p.c_io * u_ice * u_ice, 0.0)
    st_e, _ = om.step(st, {"q_ns": zero, "q_sw": zero, "fw": zero, "taux": tau, "tauy": zero, "ice": ice})
    assert _top_u(st_e, g) > u1


def test_ice_moving_with_the_ocean_exerts_no_drag():
    g, p, om, st, _ = _setup()
    ny, nx = g.ny, g.nx
    zero = np.zeros((ny, nx))
    ice = np.where(g.wet, 1.0, 0.0)
    base = {"q_ns": zero, "q_sw": zero, "fw": zero, "taux": zero, "tauy": zero, "ice": ice}
    a, _ = om.step(st, dict(base, ice_u=zero, ice_v=zero))
    b, _ = om.step(st, base)
    for k in ("u", "v", "theta", "salt", "eta"):
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))


def _one_step_top_speeds(u_ice=1.0):
    g, p, om, st, _ = _setup()
    ny, nx = g.ny, g.nx
    zero = np.zeros((ny, nx))
    ice = np.where(g.wet, 1.0, 0.0)
    base = {"q_ns": zero, "q_sw": zero, "fw": zero, "tauy": zero, "ice": ice}
    st_i, _ = om.step(st, dict(base, taux=zero, ice_u=np.full((ny, nx), u_ice), ice_v=zero))
    tau = np.where(g.wet, RHO0 * p.c_io * u_ice * u_ice, 0.0)
    st_e, _ = om.step(st, dict(base, taux=tau))
    return _top_u(st_e, g), _top_u(st_i, g)


def test_the_changelog_states_what_this_case_measures_and_no_more():
    """The 0.5.1 entry for this fix states the one-step speeds this case measures, and nothing it does not show.

    THE BREAKAGE IT PREVENTS: the entry once named a 91 h quarter-degree coupled blow-up as what the explicit drag
    caused.  No run has shown that: the fixed run at that shape had not been made when the entry was written, and no
    run has isolated the drag as the cause.  A user reading the entry would take the coupled blow-up as cured.  When a run at that shape ends clean with the fix, the sentence may come
    back with that run cited, and this list loses its entries.
    """
    from pathlib import Path

    changelog = Path(__file__).resolve().parents[1] / "CHANGELOG.md"
    if not changelog.is_file():
        import pytest

        pytest.skip("run from a source tree: CHANGELOG.md is not beside the tests")
    text = changelog.read_text(encoding="utf-8")
    entry = text.split("## 0.5.1", 1)[1].split("\n## ", 1)[0]
    para = next(b for b in entry.split("\n- ") if b.startswith("Moving sea ice drags the ocean implicitly"))
    para = " ".join(para.split())
    for unshown in ("91 h", "90.6 h", "1,383", "2.4e7", "went unstable", "blew up", "blow-up"):
        assert unshown not in para, f"the entry claims {unshown!r}, which no run with the fix has shown"
    u_e, u_i = _one_step_top_speeds()
    assert f"{u_e:.2f} m/s under ice moving at 1 m/s" in para, (u_e, para)
    assert f"top layer reaches {u_i:.2f} m/s" in para, (u_i, para)
    source = Path(M.__file__).read_text(encoding="utf-8")
    for unshown in ("at 91 h", "1,383 psu", "2.4e7 C"):
        assert unshown not in source, f"ocean_dyn/model.py cites {unshown!r} as the drag's breakage"
