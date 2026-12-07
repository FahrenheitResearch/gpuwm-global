# SPDX-License-Identifier: Apache-2.0
"""The fused ocean and sea-ice kernels of the fast switch (_fused_step_kernels.py, _fused_workspace.py;
GPUWM_OCEAN_FAST_CUDA, the tripolar default on a card, =0 the earlier array kernels; ARWEN_OCEAN_MIXED_PREC=1 /
ARWEN_GLOBAL_TURBO=1, off by default), each against the array code it replaces.

What each test prevents:
* the sea ice's fused advection, ridging and rebinning, or thermodynamics parting from SeaIceMEVP's own methods
  on the same inputs (the thermodynamics kernel as first written carried other constants than
  sea_ice_mevp.py: seawater density 1000 for 1026, its heat capacity 4186 for 4218, layer salinities
  1.5/3.5/5/6 for 1/3/5/7, the ocean's rho0 cp0 1025 x 3996 for 1035 x 3992; the surface temperature it gave
  was 0.26 C off on a 1 degree polar start, and the thermodynamics test below fails on it);
* the fused binary64 step on the persistent workspace (a tripolar grid without GM, the GFSv17-class route)
  breaking the books, the north fold or finiteness, or parting from the array step beyond rounding (the
  viscosity as first written parted on the fold row, below);
* the mixed-precision step breaking the books or the fold, or leaving finiteness (as first written its
  advection reused the new thicknesses' array for its volumes before the SST restoring booked its heat from
  them: the heat book was off by a factor 1.7e5 after a day of the 1 degree month, the state unharmed);
* a grid deeper than the workspace's column arrays reaching them (a write past their end);
* the fused step off the workspace (more than 80 levels, GM, or the mixing arrays parked in host memory: the
  quarter degree on a card under about 80 GB) parting from the array step beyond rounding;
* a binary32 kernel of the mixed step parting from its binary64 counterpart on the same fields by more than
  binary32 rounding (each is run beside its counterpart inside real mixed steps, on both routes);
* the fused sea ice's books (energy, volume, the ocean heat exchanged) parting from what its steps did, and
  its rebinning dropping or moving contents that have no area (0.5.0's stray-contents repair);
* strict numerics letting a regular (stage 1) grid take the fused KPP or column kernels;
* the KPP kernel leaving values unwritten when its outputs are not the workspace's zeroed buffers.
"""
from __future__ import annotations

import gpuwm  # noqa: F401  (arms the engine's compile boundary, as a forecast process does)
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # pragma: no cover
    pytest.skip("no CUDA device", allow_module_level=True)

from arwen_global.ocean_dyn import model as M
from arwen_global.ocean_dyn import sea_ice_mevp as I
from arwen_global.ocean_dyn.tripolar import idealized_tripolar

SWITCHES = ("GPUWM_OCEAN_FAST_CUDA", "ARWEN_OCEAN_MIXED_PREC", "ARWEN_GLOBAL_TURBO")


def _clear(monkeypatch):
    """Every switch unset but the fast one at 0: the earlier array kernels, the referee the fused ones are held
    to (unset, the fused step is the tripolar default)."""
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GPUWM_OCEAN_FAST_CUDA", "0")


def _ice_case(monkeypatch):
    """A polar ice cover after three default steps, and the forcing of a cold, snowy day with frazil."""
    _clear(monkeypatch)
    g = idealized_tripolar(nx=64, ny_south=6, ny_merc=14, ny_bipolar=10, nz=4, depth_m=1500.0)
    ice = I.SeaIceMEVP(g, I.SeaIceMEVPParams(dt=900.0, n_subcycles=60, use_cuda_kernel=True), xp=cp)
    ny, nx = g.ny, g.nx
    lat2 = np.asarray(g.lat_t2)
    wet = np.asarray(g.wet, dtype=bool)
    polar = wet & (np.abs(lat2) > 60.0)
    a = np.zeros((5, ny, nx))
    v = np.zeros_like(a)
    a[1] = np.where(polar, 0.3, 0.0)
    a[2] = np.where(polar, 0.5, 0.0)
    a[4] = np.where(polar & (lat2 > 75.0), 0.15, 0.0)
    v[1], v[2], v[4] = a[1] * 0.8, a[2] * 1.6, a[4] * 4.0
    st = ice.new_state(a_cat=a, v_cat=v, vs_cat=0.1 * a, t_ice_c=-5.0, t_snow_c=-8.0)
    W = lambda x: cp.asarray(np.where(wet, x, 0.0))
    fc = {"taux_air": W(0.08), "tauy_air": W(-0.05), "f_sw_down": W(60.0), "f_lw_down": W(230.0),
          "t_air_c": W(-12.0), "q_sens_lat_up": W(10.0), "snowfall_kg_m2_s": W(1e-6),
          "t_ocn_c": W(np.where(lat2 > 0, -1.7, -0.5)), "s_ocn": W(34.0)}
    for _ in range(3):
        st, _ = ice.step(st, fc)
    frazil = W(np.where(np.abs(lat2) > 55.0, 2.0e5, 0.0))
    return ice, st, fc, frazil


def _close(ref, new, rel, name, floors=None):
    """Each output within ``rel`` of its reference's largest magnitude; ``floors`` gives, by output index, the
    smallest scale an output is judged on (an energy that is identically zero in the reference is judged on the
    step's energy scale, so rounding does not fail it)."""
    for i, (x, y) in enumerate(zip(ref, new)):
        x = cp.asnumpy(cp.asarray(x)).astype(np.float64)
        y = cp.asnumpy(cp.asarray(y)).astype(np.float64)
        scale = max(float(np.abs(x).max()), (floors or {}).get(i, 1e-300))
        assert np.isfinite(y).all(), (name, i)
        assert float(np.abs(x - y).max()) <= rel * scale, (name, i, float(np.abs(x - y).max()) / scale)


def test_ice_advection_of_every_category_and_layer_is_the_array_advection(monkeypatch):
    from arwen_global.ocean_dyn._fused_step_kernels import ice_advect_batch_cuda

    ice, st, _, _ = _ice_case(monkeypatch)
    u, v = st["u_ice"], st["v_ice"]
    geom = ice._advection_geometry(u, v, 900.0)
    fields = (st["a_cat"], st["v_cat"], st["vs_cat"], st["e_ice"], st["e_snow"])
    ref = [ice._advect_2d(q, u, v, 900.0, geometry=geom) for q in fields]
    _close(ref, ice_advect_batch_cuda(ice, *fields, geom), 1e-13, "advection")


def test_ice_ridging_and_rebinning_are_the_array_methods(monkeypatch):
    from arwen_global.ocean_dyn._fused_step_kernels import ice_ridge_rebin_cuda

    ice, st, _, _ = _ice_case(monkeypatch)
    args = (st["a_cat"], st["v_cat"], st["vs_cat"], st["e_ice"], st["e_snow"])
    # no cell over-full: the rebinning alone, byte for byte
    ref = ice._ridge_and_rebin(*args, st["a_pond"], st["h_pond"], t_sf=st["t_sf"])
    new = ice_ridge_rebin_cuda(ice, *args, st["t_sf"], st["a_pond"], st["h_pond"])
    assert int(ref[8]) == 0 == int(cp.asnumpy(new[8])[0])
    for i in range(8):
        assert cp.asnumpy(ref[i]).tobytes() == cp.asnumpy(new[i]).tobytes(), i
    # over-full cells, some by less than 1e-12 (ridged too once any cell is over by more): the same cells
    # ridged, the values to rounding (the kernel's products may fuse with their sums)
    a = st["a_cat"].copy()
    a[2] = a[2] * 1.6
    a[3, :, ::3] = cp.where(a.sum(axis=0)[:, ::3] > 0.0, 1.0 + 4.0e-13 - (a.sum(axis=0)[:, ::3] - a[3, :, ::3]),
                            a[3, :, ::3])
    args = (a,) + args[1:]
    ref = ice._ridge_and_rebin(*args, st["a_pond"], st["h_pond"], t_sf=st["t_sf"])
    new = ice_ridge_rebin_cuda(ice, *args, st["t_sf"], st["a_pond"], st["h_pond"])
    assert int(ref[8]) > 0 and int(cp.asnumpy(new[8])[0]) == int(ref[8])
    _close(ref[:8], new[:8], 1e-13, "ridging")
    assert float(cp.asnumpy(new[0]).sum(axis=0).max()) <= 1.0 + 1e-15


def test_ice_thermodynamics_are_the_array_thermodynamics(monkeypatch):
    from arwen_global.ocean_dyn._fused_step_kernels import ice_thermo_cuda

    ice, st, fc, frazil = _ice_case(monkeypatch)
    kw = dict(t_ocn_c=fc["t_ocn_c"], s_ocn=fc["s_ocn"], f_sw_down=fc["f_sw_down"], f_lw_down=fc["f_lw_down"],
              t_air_c=fc["t_air_c"], q_sens_lat_up=fc["q_sens_lat_up"], snowfall_kg_m2_s=fc["snowfall_kg_m2_s"],
              frazil_j_m2=frazil, u_rel=cp.full_like(frazil, 0.1), dt=900.0)
    args = (st["a_cat"], st["v_cat"], st["vs_cat"], st["e_ice"], st["e_snow"], st["t_sf"], st["a_pond"],
            st["h_pond"])
    ref = ice._thermodynamics(*args, **kw)
    new = ice_thermo_cuda(ice, *args, **kw)
    # q_ocn_delta, atm_energy_in and frazil_used (J m-2) on the scale of the ice enthalpy they move
    e_scale = float(cp.abs(cp.asarray(st["e_ice"])).max())
    _close(ref, new, 1e-11, "thermodynamics", floors={8: e_scale, 11: e_scale, 12: e_scale})


def test_ice_thermodynamics_in_brackish_water_are_the_array_thermodynamics(monkeypatch):
    """Basal growth and frazil under seawater fresher than the new ice's salinity (Ob Bay, 5.6 psu, at its own
    freezing point): the fused kernel bounds the new ice's salinity as SeaIceMEVP does.  Without the bound the
    enthalpy of the new ice collapsed to the 1 J m-3 floor and one step grew kilometres of ice in a coastal cell."""
    from arwen_global.ocean_dyn._fused_step_kernels import ice_thermo_cuda

    ice, st, fc, frazil = _ice_case(monkeypatch)
    wet = cp.asarray(ice.g["wet"]).astype(bool)
    nx = int(frazil.shape[1])
    s = cp.broadcast_to(cp.asarray(np.linspace(0.5, 34.0, nx)), frazil.shape)
    s_ocn = cp.where(wet, s, 0.0)
    t_ocn = cp.where(wet, -0.054 * s, 0.0)
    kw = dict(t_ocn_c=t_ocn, s_ocn=s_ocn, f_sw_down=fc["f_sw_down"], f_lw_down=fc["f_lw_down"],
              t_air_c=fc["t_air_c"], q_sens_lat_up=fc["q_sens_lat_up"], snowfall_kg_m2_s=fc["snowfall_kg_m2_s"],
              frazil_j_m2=frazil, u_rel=cp.full_like(frazil, 0.1), dt=900.0)
    args = (st["a_cat"], st["v_cat"], st["vs_cat"], st["e_ice"], st["e_snow"], st["t_sf"], st["a_pond"],
            st["h_pond"])
    v_before = float(cp.asnumpy(st["v_cat"].sum(axis=0)).max())
    ref = ice._thermodynamics(*args, **kw)
    new = ice_thermo_cuda(ice, *args, **kw)
    # q_ocn_delta, atm_energy_in and frazil_used (J m-2) on the scale of the ice enthalpy they move
    e_scale = float(cp.abs(cp.asarray(st["e_ice"])).max())
    _close(ref, new, 1e-11, "brackish thermodynamics", floors={8: e_scale, 11: e_scale, 12: e_scale})
    v_after = float(cp.asnumpy(cp.asarray(new[1]).sum(axis=0)).max())
    assert v_after < v_before + 0.5, (v_before, v_after)


def _gfsv17_like(nz=8):
    g = idealized_tripolar(nx=48, ny_south=6, ny_merc=12, ny_bipolar=8, nz=nz, depth_m=2500.0)
    # the SST restoring on, as the tripolar ocean-only run has it (its heat is booked from the new volumes)
    p = M.OceanParams(dt=900.0, gm=False, sponge=False, sss_piston_m_per_day=None, mixing_stage2=True,
                      visc_a_min=50.0, visc_smag=0.0, visc_biharmonic=0.06, visc_biharmonic_min=1.0e9,
                      sst_restoring_days=1.0, grid="tripolar_025")
    return g, p


def _ocean_run(monkeypatch, env, steps=6, nz=8, spill="0"):
    _clear(monkeypatch)
    # "0": the mixing arrays on the card, the workspace route; "1": parked in host memory, the fused kernels
    # on fresh arrays (the route of the quarter degree on a card under about 80 GB)
    monkeypatch.setenv("ARWEN_OCEAN_SPILL_MIX", spill)
    for k, val in env.items():
        monkeypatch.setenv(k, val)
    g, p = _gfsv17_like(nz)
    m = M.OceanModel(g, p, cp)
    lat2 = np.asarray(g.lat_t2)
    z = np.asarray(g.z_t_nom)[:, None, None]
    sst = np.clip(27.0 * np.cos(np.deg2rad(lat2)) ** 2 - 1.0, -1.8, 30.0)
    T = np.maximum(2.0 + (sst[None] - 2.0) * np.exp(-z / 400.0), -1.8)
    S = 34.6 + 0.5 * np.cos(np.deg2rad(lat2))[None] * np.exp(-z / 300.0)
    st = m.new_state(cp.asarray(T), cp.asarray(S))
    wet = np.asarray(g.wet)
    fc = {"taux": cp.asarray(np.where(wet, 0.1 * np.cos(np.deg2rad(2 * lat2)), 0.0)),
          "tauy": cp.asarray(np.where(wet, 0.02, 0.0)),
          "q_ns": cp.asarray(np.where(wet, -60.0 + 30.0 * np.cos(np.deg2rad(lat2)), 0.0)),
          "q_sw": cp.asarray(np.where(wet, 150.0 * np.cos(np.deg2rad(lat2)) ** 2, 0.0)),
          "fw": cp.asarray(np.where(wet, 1e-5, 0.0)),
          "sst_target_c": cp.asarray(np.where(wet, sst + 0.5, np.nan))}
    for _ in range(steps):
        st, _ = m.step(st, fc)
    heat, salt, vol = m.contents(st)
    b = cp.asnumpy(st["books"])
    ii = M.BOOKS.index
    books = (abs(heat - b[ii("heat_content0_j")] - b[ii("heat_sources_j")]) / abs(heat),
             abs(salt - b[ii("salt_content0")] - b[ii("salt_sources")]) / abs(salt),
             abs(vol - b[ii("volume0_m3")]) / abs(vol))
    return {k: cp.asnumpy(x) for k, x in st.items()}, books, m


def _fold_and_books(state, books):
    for k, x in state.items():
        assert np.isfinite(x).all(), k
    assert max(books) < 1e-14, books
    v = state["v"][0, -1, :]
    assert float(np.abs(v + v[::-1]).max()) == 0.0


def _at_rounding(ref, new, label):
    # the tracers to binary64 rounding grown over six steps; the free surface and the currents to the binary32
    # momentum's rounding
    for k, tol in (("theta", 1e-8), ("salt", 1e-8), ("eta", 1e-5), ("u", 1e-5), ("v", 1e-5)):
        scale = max(float(np.abs(ref[k]).max()), 1e-6)
        rel = float(np.abs(new[k].astype(np.float64) - ref[k]).max()) / scale
        print(f"{label} against the array step after six steps: {k} {rel:.3e}")
        assert rel < tol, (k, rel)


def test_the_workspace_step_keeps_the_books_and_the_fold_and_stays_at_rounding(monkeypatch):
    ref, books_ref, m_ref = _ocean_run(monkeypatch, {})
    new, books_new, m_new = _ocean_run(monkeypatch, {"GPUWM_OCEAN_FAST_CUDA": "1"})
    assert m_ref._bt_runner is None and m_new._bt_runner is not None
    assert getattr(m_new, "_fused_ws", None) is not None and not m_new._fused_ws.mixed
    _fold_and_books(new, books_new)
    # As first written the fused viscosity took its north-fold corner averages in the other order of the two
    # shifts (ex of nj where the array code takes nj of ex), so the fold row's viscosity was 20 % off: u 1.3e-3
    # and eta 1.5e-4 off after six steps here, measured
    _at_rounding(ref, new, "workspace step")


def test_the_fused_step_off_the_workspace_keeps_the_books_and_stays_at_rounding(monkeypatch):
    """The route the switch takes where the workspace does not: the mixing arrays parked in host memory (the
    quarter degree on a card under about 80 GB), more than 80 levels, or GM.  Its own pre-KPP, N^2 and
    surface-forcing kernels (_fused_step_kernels.py) against the array step, six steps."""
    ref, _, m_ref = _ocean_run(monkeypatch, {}, spill="1")
    new, books_new, m_new = _ocean_run(monkeypatch, {"GPUWM_OCEAN_FAST_CUDA": "1"}, spill="1")
    assert m_ref._bt_runner is None and m_new._bt_runner is not None
    assert m_new.spill_mix and getattr(m_new, "_fused_ws", None) is None
    _fold_and_books(new, books_new)
    _at_rounding(ref, new, "fused step off the workspace")


def test_the_mixed_step_keeps_the_books_and_the_fold(monkeypatch):
    ref, _, _ = _ocean_run(monkeypatch, {})
    new, books, m = _ocean_run(monkeypatch, {"GPUWM_OCEAN_FAST_CUDA": "1", "ARWEN_OCEAN_MIXED_PREC": "1"})
    assert m.mixed_prec and m._fused_ws.mixed
    _fold_and_books(new, books)
    # the mixed step moves values further than rounding, not further than this on this start
    scale = float(np.abs(ref["theta"]).max())
    assert float(np.abs(new["theta"] - ref["theta"]).max()) / scale < 1e-2


def test_the_umbrella_runs_the_mixed_step(monkeypatch):
    _, books, m = _ocean_run(monkeypatch, {"ARWEN_GLOBAL_TURBO": "1"}, steps=2)
    assert m._bt_runner is not None and m.mixed_prec and m._fused_ws.mixed
    assert max(books) < 1e-14


def test_a_grid_deeper_than_the_workspace_columns_runs_without_them(monkeypatch):
    from arwen_global.ocean_dyn._fused_workspace import NZ_MAX

    new, books, m = _ocean_run(monkeypatch, {"GPUWM_OCEAN_FAST_CUDA": "1"}, steps=2, nz=NZ_MAX + 4)
    assert m._bt_runner is not None and getattr(m, "_fused_ws", None) is None
    _fold_and_books(new, books)


def test_strict_numerics_refuse_the_switches_by_name(monkeypatch):
    from arwen_global.ocean_dyn import fast_switches as F

    monkeypatch.setattr(F, "strict_numerics", lambda environ=None: True)
    g, p = _gfsv17_like()
    for name in SWITCHES:
        _clear(monkeypatch)
        monkeypatch.setenv(name, "1")
        with pytest.raises(F.OceanSwitchRefusal, match=name):
            M.OceanModel(g, p, cp)
        with pytest.raises(F.OceanSwitchRefusal, match=name):
            I.SeaIceMEVP(g, I.SeaIceMEVPParams(dt=900.0), xp=cp)
    _clear(monkeypatch)
    assert M.OceanModel(g, p, cp)._bt_runner is None  # at 0: nothing to refuse
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    # unset under strict numerics: the earlier kernels, taken by themselves, nothing refused
    assert M.OceanModel(g, p, cp)._bt_runner is None
    assert not I.SeaIceMEVP(g, I.SeaIceMEVPParams(dt=900.0), xp=cp).fast_cuda


def test_strict_numerics_refuse_the_switches_on_a_regular_grid(monkeypatch):
    """A regular (stage 1) grid keeps the array step under the switch, but its KPP and vertical diffusion take
    the fused column kernels: strict numerics refuse the switch there too (in 0.5.2 as first written the
    refusal sat on the tripolar branch only, and a strict stage 1 run took the fused KPP kernel)."""
    from arwen_global.ocean_dyn import fast_switches as F
    from arwen_global.ocean_dyn.column import _use_cuda_column
    from arwen_global.ocean_dyn.grid import idealized
    from arwen_global.ocean_dyn.kpp import kpp

    g = idealized(lat_edges_deg=np.linspace(-60, 60, 25), lon_edges_deg=np.linspace(0, 360, 49),
                  z_edges_m=np.array([0, 10, 25, 50, 100, 200, 400, 800, 1500.0]),
                  depth_m=np.full((24, 48), 1500.0))
    p = M.OceanParams(dt=1800.0)
    _clear(monkeypatch)
    m = M.OceanModel(g, p, cp)
    assert m._stage1_default and m._bt_runner is None
    monkeypatch.setattr(F, "strict_numerics", lambda environ=None: True)
    for name in SWITCHES:
        _clear(monkeypatch)
        monkeypatch.setenv(name, "1")
        with pytest.raises(F.OceanSwitchRefusal, match=name):
            M.OceanModel(g, p, cp)
        # and the column kernels themselves, whoever calls them
        with pytest.raises(F.OceanSwitchRefusal, match=name):
            kpp(**_kpp_columns())
        with pytest.raises(F.OceanSwitchRefusal, match=name):
            _use_cuda_column(cp)
    _clear(monkeypatch)
    assert M.OceanModel(g, p, cp)._stage1_default  # unset: nothing to refuse


def _kpp_columns(nz=24, ny=10, nx=14, seed=3):
    """Columns of every depth from dry to full, stable and convecting, under wind and buoyancy forcing."""
    rng = np.random.default_rng(seed)
    kmt = rng.integers(0, nz + 1, size=(ny, nx))
    kmt[0, :3] = 0
    kmt[1, :3] = nz
    k = np.arange(nz)[:, None, None]
    wet3 = k < kmt[None]
    dz = np.where(wet3, 4.0 * 1.25 ** k, 0.0)
    depth_w = np.cumsum(dz, axis=0) * wet3
    depth_t = (depth_w - 0.5 * dz) * wet3
    theta = np.where(wet3, 20.0 * np.exp(-depth_t / 150.0) + rng.normal(scale=0.3, size=dz.shape), 0.0)
    salt = np.where(wet3, 34.5 + 0.002 * depth_t ** 0.5 + rng.normal(scale=0.02, size=dz.shape), 0.0)
    n2 = np.where(wet3, rng.normal(loc=1.0e-5, scale=2.0e-5, size=dz.shape), 0.0)
    f = lambda a, dt=cp.float64: cp.asarray(a, dtype=dt)
    return dict(theta=f(theta), salt=f(salt), uT=f(np.where(wet3, rng.normal(scale=0.2, size=dz.shape), 0.0), cp.float32),
                vT=f(np.where(wet3, rng.normal(scale=0.2, size=dz.shape), 0.0), cp.float32), h=f(dz),
                depth_t=f(depth_t), depth_w=f(depth_w), n2=f(n2),
                drho_dt=f(np.where(wet3, -0.2, 0.0)), drho_ds=f(np.where(wet3, 0.78, 0.0)),
                ustar=f(0.002 + 0.02 * rng.random((ny, nx))), q_ns=f(rng.normal(scale=150.0, size=(ny, nx))),
                q_sw=f(200.0 * rng.random((ny, nx))), salt_flux=f(rng.normal(scale=1e-6, size=(ny, nx))),
                sw_frac_w=f(np.where(wet3, 0.67 * np.exp(-depth_w) + 0.33 * np.exp(-depth_w / 17.0), 0.0)),
                f_abs=f(1.0e-4 * (0.2 + rng.random((ny, nx)))), lat_abs=f(80.0 * rng.random((ny, nx))),
                wet=cp.asarray(kmt > 0), xp=cp)


@pytest.mark.parametrize("stage2", [False, True])
def test_the_kpp_column_kernel_is_the_array_kpp(monkeypatch, stage2):
    """The KPP column kernel (its dry-column exit, its stop at the sea floor and its search that ends at the
    boundary layer) against the array KPP on the same columns."""
    from arwen_global.ocean_dyn.kpp import kpp

    _clear(monkeypatch)
    cols = _kpp_columns()
    extra = dict(mixing_stage2=True, ice_frac=cp.zeros_like(cols["ustar"]),
                 H_col=cp.asarray(cp.asnumpy(cols["h"]).sum(axis=0))) if stage2 else {}
    ref = kpp(**cols, **extra, _allow_cuda_fused=False)
    monkeypatch.setenv("GPUWM_OCEAN_FAST_CUDA", "1")
    new = kpp(**cols, **extra)
    assert set(new) == set(ref)
    for k in ref:
        x, y = cp.asnumpy(ref[k]), cp.asnumpy(new[k])
        assert np.isfinite(y).all(), k
        scale = max(float(np.abs(x).max()), 1e-30)
        assert float(np.abs(x - y).max()) <= 1e-9 * scale, (k, float(np.abs(x - y).max()) / scale)


def test_the_fused_viscosity_is_the_array_viscosity_on_every_row(monkeypatch):
    """The Laplacian plus biharmonic viscosity of one fused pass against _viscosity + _biharmonic_viscosity on
    random currents (the north fold's antisymmetry kept), the fold row included (its corner averages)."""
    from arwen_global.ocean_dyn._fused_step_kernels import ocean_viscosity_fused_cuda

    _clear(monkeypatch)
    g, p = _gfsv17_like()
    m = M.OceanModel(g, p, cp)
    rng = np.random.default_rng(17)
    gd = m.g
    um, vm, tm = gd["umask"], gd["vmask"], gd["tmask"]
    u = cp.where(um, cp.asarray(rng.normal(scale=0.2, size=um.shape), dtype=cp.float32), cp.float32(0.0))
    v = m._fold_v(cp.where(vm, cp.asarray(rng.normal(scale=0.2, size=vm.shape), dtype=cp.float32),
                           cp.float32(0.0))).astype(cp.float32)
    qmask = um & m.nj_us(um) & vm & m.ex(vm)
    lu, lv = m._viscosity(u, v, um, vm, tm, qmask)
    bu, bv = m._biharmonic_viscosity(u, v, um, vm, tm, qmask)
    fu, fv = ocean_viscosity_fused_cuda(m, u, v, um, vm, tm, True, True)
    for name, ref, new in (("u", lu + bu, fu), ("v", lv + bv, fv)):
        ref, new = cp.asnumpy(ref).astype(np.float64), cp.asnumpy(new).astype(np.float64)
        d = np.abs(ref - new)
        scale = float(np.abs(ref).max())
        assert float(d[:, -1, :].max()) <= 1e-5 * scale, (name, "fold row", float(d[:, -1, :].max()) / scale)
        assert float(d.max()) <= 1e-5 * scale, (name, float(d.max()) / scale)


def test_the_kpp_kernel_writes_every_value_when_its_outputs_are_not_the_workspaces(monkeypatch):
    """The KPP kernel leaves dry columns, the levels below the floor and each column's bottom interface to
    the workspace's zeroed buffers.  Where a workspace is passed but does not fit (another shape or dtype) the
    outputs are fresh arrays, and the kernel must write them whole (it was told they were pre-zeroed)."""
    from types import SimpleNamespace

    from arwen_global.ocean_dyn.kpp import kpp

    _clear(monkeypatch)
    cols = _kpp_columns()
    ref = kpp(**cols, _allow_cuda_fused=False)
    monkeypatch.setenv("GPUWM_OCEAN_FAST_CUDA", "1")
    tiny = cp.zeros((1, 1, 1), dtype=cp.float64)
    ws = SimpleNamespace(kappa_s=tiny, kappa_m=tiny, nonlocal_arr=tiny, kappa_t=tiny, hbl=tiny[0])
    shape3, shape2 = cols["h"].shape, cols["h"].shape[1:]
    # the fresh outputs come from the memory pool: leave NaN in the blocks they will be given
    poison = [cp.full(shape3, cp.nan) for _ in range(6)] + [cp.full(shape2, cp.nan) for _ in range(2)]
    del poison
    new = kpp(**cols, _out_ws=ws)
    assert set(new) == set(ref)
    for k in ref:
        x, y = cp.asnumpy(ref[k]), cp.asnumpy(new[k])
        assert np.isfinite(y).all(), k
        scale = max(float(np.abs(x).max()), 1e-30)
        assert float(np.abs(x - y).max()) <= 1e-9 * scale, (k, float(np.abs(x - y).max()) / scale)


def _ice_with(monkeypatch, env, ice0):
    _clear(monkeypatch)
    for k, val in env.items():
        monkeypatch.setenv(k, val)
    return I.SeaIceMEVP(ice0.grid, ice0.p, xp=cp)


def test_the_fused_ice_steps_keep_their_books_as_the_array_steps_do(monkeypatch):
    """Whole fused sea-ice steps (advection, ridging and rebinning, thermodynamics, with frazil) book the
    energy, volume and ocean heat they exchanged: the books close on the fused state, and each book is the
    array steps' to rounding."""
    ice0, st0, fc, frazil = _ice_case(monkeypatch)
    fc = dict(fc, frazil_j_m2=frazil)
    out = {}
    for name, env in (("array", {}), ("fused", {"GPUWM_OCEAN_FAST_CUDA": "1"})):
        ice = _ice_with(monkeypatch, env, ice0)
        assert ice.fast_cuda is (name == "fused")
        st = {k: (x.copy() if hasattr(x, "copy") else x) for k, x in st0.items()}
        for _ in range(4):
            st, _ = ice.step(st, fc)
        d = ice.diagnostics(st)
        assert abs(d["energy_residual_rel"]) < 1e-13, (name, d["energy_residual_rel"])
        assert abs(d["volume_residual_rel"]) < 1e-13, (name, d["volume_residual_rel"])
        out[name] = cp.asnumpy(st["ice_books"])
    ii = I.ICE_BOOKS.index
    assert out["fused"][ii("ridging_events")] == out["array"][ii("ridging_events")]
    for book in ("energy_sources_j", "volume_sources_m3", "salt_sources_psum3", "ocean_heat_exchanged_j"):
        x, y = out["array"][ii(book)], out["fused"][ii(book)]
        assert abs(x) > 0.0, book
        assert abs(y - x) <= 1e-9 * abs(x), (book, x, y)


def test_the_fused_rebinning_keeps_contents_that_have_no_area(monkeypatch):
    """0.5.0's stray-contents repair in the fused kernel: a category with volume, snow and enthalpy but no
    area joins the ice of its cell by area, one compressed to no area by ridging likewise, and a cell with
    no ice area forms new ice (tests/test_gfsv17_ocean_seaice.py has the array method's case; here the
    same columns in three wet cells, the kernel against the array method)."""
    from arwen_global.ocean_dyn._fused_step_kernels import ice_ridge_rebin_cuda

    ice, st, _, _ = _ice_case(monkeypatch)
    ny, nx = ice.ny, ice.nx
    cells = np.argwhere(np.asarray(cp.asnumpy(ice.g["wet"]), dtype=bool))[[0, 7, 21]]
    a = np.zeros((5, ny, nx))
    v = np.zeros_like(a)
    cols_a = ([0.0, 0.03, 0.97, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 1.0e-3], [0.0] * 5)
    cols_v = ([0.0, 0.02, 1.50, 0.0, 8.2e-5], [0.0, 0.0, 1.50, 0.0, 6.0e-3], [0.0, 0.0, 0.0, 0.05, 0.0])
    for (j, i), ca, cv in zip(cells, cols_a, cols_v):
        a[:, j, i], v[:, j, i] = ca, cv
    vs = 0.1 * v
    ei = -3.0e8 * np.repeat(v[:, None] / 4, 4, axis=1)
    es = -1.0e8 * vs
    args = [cp.asarray(x) for x in (a, v, vs, ei, es)]
    ap, hp = cp.zeros_like(st["a_pond"]), cp.zeros_like(st["h_pond"])
    tsf = st["t_sf"].copy()
    ref = ice._ridge_and_rebin(*args, ap, hp, t_sf=tsf)
    new = ice_ridge_rebin_cuda(ice, *args, tsf, ap, hp)
    assert int(ref[8]) > 0 and int(cp.asnumpy(new[8])[0]) == int(ref[8])
    _close(ref[:8], new[:8], 1e-13, "stray contents")
    a1, v1, vs1, ei1, es1 = (cp.asnumpy(x) for x in new[:5])
    for x0, x1 in ((v, v1), (vs, vs1), (es, es1)):
        np.testing.assert_allclose(x1.sum(axis=0), x0.sum(axis=0), rtol=1e-14, atol=0)
    np.testing.assert_allclose(ei1.sum(axis=(0, 1)), ei.sum(axis=(0, 1)), rtol=1e-14, atol=0)
    assert not ((v1 > 0.0) & (a1 <= 0.0)).any()
    assert a1.sum(axis=0).max() <= 1.0 + 1e-12
    j, i = cells[2]
    assert a1[:, j, i].sum() > 0.0


def test_the_mixed_sea_ice_runs_its_mevp_subcycles_in_binary32(monkeypatch):
    """ARWEN_OCEAN_MIXED_PREC=1: the replayed mEVP subcycles are binary32 (not silently binary64), and the ice
    velocity after a step is the binary64 graph's to binary32 rounding grown over the subcycles."""
    ice0, st0, fc, _ = _ice_case(monkeypatch)
    out = {}
    for name, env in (("f64", {"GPUWM_OCEAN_FAST_CUDA": "1"}), ("f32", {"ARWEN_OCEAN_MIXED_PREC": "1"})):
        ice = _ice_with(monkeypatch, env, ice0)
        st = {k: (x.copy() if hasattr(x, "copy") else x) for k, x in st0.items()}
        st, _ = ice.step(st, fc)
        assert ice.mevp_graph_used > 0, name
        dtypes = {e["ws"]["u_a"].dtype for e in ice._mevp_graphs.values()}
        assert dtypes == {np.dtype(np.float32 if name == "f32" else np.float64)}, (name, dtypes)
        out[name] = (cp.asnumpy(st["u_ice"]), cp.asnumpy(st["v_ice"]))
    for k in range(2):
        x, y = out["f64"][k], out["f32"][k]
        scale = float(np.abs(x).max())
        rel = float(np.abs(x - y).max()) / scale
        print(f"mixed mEVP against the binary64 graph, {'uv'[k]}_ice: {rel:.3e}")
        assert scale > 0.0 and rel < 1e-3, (k, rel)


# -- the mixed step's binary32 kernels, each beside its binary64 counterpart on the same fields --------------

def _err(ref, new, base=None, wet=None):
    """The largest difference over the largest value of ``ref``, or, given ``base``, over the largest change
    ``ref`` made to it (a tracer update is judged on its increment); on the ``wet`` cells only when given (the
    array code's equation of state also evaluates dry cells, which the workspace leaves alone)."""
    ref = cp.asarray(ref, dtype=cp.float64)
    new = cp.asarray(new, dtype=cp.float64)
    if wet is not None:
        ref, new = cp.where(wet, ref, 0.0), cp.where(wet, new, 0.0)
    assert bool(cp.isfinite(new).all())
    scale = float(cp.abs(ref - cp.asarray(base, dtype=cp.float64)).max()) if base is not None else \
        float(cp.abs(ref).max())
    return float(cp.abs(new - ref).max()) / max(scale, 1e-300)


def _shadow_mixed_kernels(monkeypatch, errs):
    """Wrap each binary32 kernel of the mixed step so that it runs beside its binary64 counterpart on copies of
    the same inputs; the step goes on with the binary32 kernel's outputs.  ``errs[name]`` collects the worst
    relative difference of each output over the run."""
    from arwen_global.ocean_dyn import _cuda_kernels as CK
    from arwen_global.ocean_dyn import _fused_step_kernels as FK
    from arwen_global.ocean_dyn import _fused_workspace as FW
    from arwen_global.ocean_dyn.column import implicit_diffusion

    held = {}

    def note(name, value):
        errs[name] = max(errs.get(name, 0.0), value)

    def cp_(x):
        return x.copy() if hasattr(x, "copy") else x

    # -- the workspace route
    orig_pre_ws = FW.ocean_pre_kpp_mixed_f32_cuda

    def pre_ws(model, s_old, u, v, ws):
        held["m"] = model
        ref = FK.ocean_pre_kpp_cuda(model, cp_(s_old), cp_(u), cp_(v), False)
        out = orig_pre_ws(model, s_old, u, v, ws)
        for nm, r, o in zip(("h", "depth_t", "depth_w", "sw_w", "uT", "vT"), ref, out):
            note(f"pre_kpp_mixed_f32.{nm}", _err(r, o))
        return out

    orig_eos_ws = FW.ocean_eos_n2_out_f32_cuda

    def eos_ws(model, theta, salt, rho_ref, ws):
        h = ws.h.copy()
        rhop, r_t, r_s = model._density(cp_(theta), cp_(salt), cp_(rho_ref))
        n2 = model._n2(theta, salt, r_t, r_s, h)
        out = orig_eos_ws(model, theta, salt, rho_ref, ws)
        for nm, r, o in zip(("rhop", "r_t", "r_s", "n2"), (rhop, r_t, r_s, n2), out):
            note(f"eos_n2_out_f32.{nm}", _err(r, o, wet=model.g["tmask"]))
        return out

    orig_vc_ws = FW.vertical_continuity_mixed_cuda

    def vc_ws(model, Tx, Ty, h, h_new, dt, cmax, do_adv, ws):
        g = model.g
        ref = CK.vertical_continuity_cuda(cp_(Tx), cp_(Ty), cp_(h), cp_(h_new), g["area"], g["tmask"], dt, cmax,
                                          do_adv, cp)
        out = orig_vc_ws(model, Tx, Ty, h, h_new, dt, cmax, do_adv, ws)
        for nm, r, o in zip(("w_store", "w_imp", "Tz"), ref[:3], out[:3]):
            note(f"vertical_continuity_mixed.{nm}", _err(r, o))
        return out

    orig_adv_ws = FW.ocean_advect_mixed_v2_cuda

    def adv_ws(model, theta, salt, vol, Tx, Ty, Tz, order, ws):
        th0, sa0 = cp_(theta), cp_(salt)
        g = model.g
        ref = model._advect(th0, sa0, [cp_(vol)], cp_(Tx), cp_(Ty), cp_(Tz), g["umask"], g["vmask"], g["tmask"], order)
        out = orig_adv_ws(model, theta, salt, vol, Tx, Ty, Tz, order, ws)
        note("advect_mixed_smem.theta", _err(ref[0], out[0], th0))
        note("advect_mixed_smem.salt", _err(ref[1], out[1], sa0))
        note("advect_mixed_smem.vol", _err(ref[2], out[2]))
        return out

    orig_hd_ws = FW.ocean_hdiff_mixed_v2_cuda

    def _hdiff_ref(model, theta_a, salt_a, vol_a, su_n, sv_n):
        g, p = model.g, model.p
        return CK.ocean_hdiff_cuda(theta_a, salt_a, vol_a, g["dzu"], g["dzv"], su_n, sv_n, g["dyu"], g["dxu"],
                                   g["dxv"], g["dyv"], g["umask"], g["vmask"], g["tmask"], model.tripolar,
                                   float(p.kappa_h), float(p.dt), cp)

    def hd_ws(model, theta_a, salt_a, vol_a, su_n, sv_n, ws):
        th0, sa0 = cp_(theta_a), cp_(salt_a)
        ref = _hdiff_ref(model, th0, sa0, cp_(vol_a), cp_(su_n), cp_(sv_n))
        out = orig_hd_ws(model, theta_a, salt_a, vol_a, su_n, sv_n, ws)
        note("hdiff_mixed_smem.theta", _err(ref[0], out[0], th0))
        note("hdiff_mixed_smem.salt", _err(ref[1], out[1], sa0))
        return out

    orig_sv_ws = FW.ocean_tracer_sfc_and_vdiff_pair_mixed_cuda

    def sv_ws(model, theta_a, salt_a, vol_a, s_old, q_sw, q_ns, sflux, nonlocal_arr, w_imp, kappa_t, kappa_s, ws,
              out_th=None, out_sa=None):
        ins = [cp_(x) for x in (theta_a, salt_a, vol_a, s_old, q_sw, q_ns, sflux, nonlocal_arr, w_imp, kappa_t,
                                 kappa_s)]
        ws64 = held.get("ws64")
        if ws64 is None:
            ws64 = held["ws64"] = FW.OceanWorkspace(cp, ws.nz, ws.ny, ws.nx, False)
        ref_th, ref_sa, ref_h = FW.ocean_tracer_sfc_and_vdiff_pair_f64_cuda(model, *ins, ws64)
        ref_h = ref_h.copy()
        out = orig_sv_ws(model, theta_a, salt_a, vol_a, s_old, q_sw, q_ns, sflux, nonlocal_arr, w_imp, kappa_t,
                         kappa_s, ws, out_th=out_th, out_sa=out_sa)
        note("tracer_sfc_and_vdiff_mixed.theta", _err(ref_th, out[0], ins[0]))
        note("tracer_sfc_and_vdiff_mixed.salt", _err(ref_sa, out[1], ins[1]))
        note("tracer_sfc_and_vdiff_mixed.h_new", _err(ref_h, out[2]))
        return out

    # -- off the workspace
    orig_pre = FK.ocean_pre_kpp_cuda

    def pre(model, s_old, u, v, fast_exp_f32):
        held["m"] = model
        if not fast_exp_f32:
            return orig_pre(model, s_old, u, v, False)
        ref = orig_pre(model, cp_(s_old), cp_(u), cp_(v), False)
        out = orig_pre(model, s_old, u, v, True)
        for nm, r, o in zip(("h", "depth_t", "depth_w", "sw_w", "uT", "vT"), ref, out):
            note(f"pre_kpp_f32_exp.{nm}", _err(r, o))
        return out

    orig_eos = FK.ocean_eos_n2_f32_cuda

    def eos(theta, salt, rho_ref, p_ref, h, tm8, cp_mod):
        model = held["m"]
        rhop, r_t, r_s = model._density(cp_(theta), cp_(salt), cp_(rho_ref))
        n2 = model._n2(theta, salt, r_t, r_s, cp_(h))
        out = orig_eos(theta, salt, rho_ref, p_ref, h, tm8, cp_mod)
        for nm, r, o in zip(("rhop", "r_t", "r_s", "n2"), (rhop, r_t, r_s, n2), out):
            note(f"eos_n2_f32.{nm}", _err(r, o, wet=model.g["tmask"]))
        return out

    orig_adv = FK.ocean_advect_mixed_cuda

    def adv(theta, salt, vol, Tx, Ty, Tz, um, vm, tm, tripolar, dt, order, cp_mod):
        th0, sa0 = cp_(theta), cp_(salt)
        ref = held["m"]._advect(th0, sa0, [cp_(vol)], cp_(Tx), cp_(Ty), cp_(Tz), um, vm, tm, order)
        out = orig_adv(theta, salt, vol, Tx, Ty, Tz, um, vm, tm, tripolar, dt, order, cp_mod)
        note("advect_mixed.theta", _err(ref[0], out[0], th0))
        note("advect_mixed.salt", _err(ref[1], out[1], sa0))
        note("advect_mixed.vol", _err(ref[2], out[2]))
        return out

    orig_hd = FK.ocean_hdiff_mixed_cuda

    def hd(model, theta_a, salt_a, vol_a, su_n, sv_n):
        th0, sa0 = cp_(theta_a), cp_(salt_a)
        ref = _hdiff_ref(model, th0, sa0, cp_(vol_a), cp_(su_n), cp_(sv_n))
        out = orig_hd(model, theta_a, salt_a, vol_a, su_n, sv_n)
        note("hdiff_mixed.theta", _err(ref[0], out[0], th0))
        note("hdiff_mixed.salt", _err(ref[1], out[1], sa0))
        return out

    orig_sf = FK.ocean_tracer_surface_forcing_cuda

    def sf(model, theta_a, salt_a, vol_a, s_old, q_sw, q_ns, sflux, nonlocal_arr, w_imp, fast_exp_f32=False):
        if not fast_exp_f32:
            return orig_sf(model, theta_a, salt_a, vol_a, s_old, q_sw, q_ns, sflux, nonlocal_arr, w_imp)
        ins = [cp_(x) for x in (theta_a, salt_a, vol_a, s_old, q_sw, q_ns, sflux, nonlocal_arr, w_imp)]
        ref = orig_sf(model, *ins, fast_exp_f32=False)
        out = orig_sf(model, theta_a, salt_a, vol_a, s_old, q_sw, q_ns, sflux, nonlocal_arr, w_imp, fast_exp_f32=True)
        note("tracer_surface_forcing_f32_exp.theta", _err(ref[0], out[0], ins[0]))
        note("tracer_surface_forcing_f32_exp.salt", _err(ref[1], out[1], ins[1]))
        return out

    orig_vd = FK.tracer_vdiff_mixed_cuda

    def vd(q_in, h_new, h_old, kappa, w_flux, dt, cp_mod):
        q0 = cp_(q_in)
        ref = implicit_diffusion(q0, cp_(h_new), cp.asarray(kappa, dtype=cp.float64), dt, cp,
                                 w_flux=cp.asarray(w_flux, dtype=cp.float64), h_old=cp_(h_old))
        out = orig_vd(q_in, h_new, h_old, kappa, w_flux, dt, cp_mod)
        # the step solves theta, then salt
        held["vd"] = 1 - held.get("vd", 1)
        note(f"tracer_vdiff_mixed.{('theta', 'salt')[held['vd']]}", _err(ref, out, q0))
        return out

    for mod, name, fn in ((FW, "ocean_pre_kpp_mixed_f32_cuda", pre_ws), (FW, "ocean_eos_n2_out_f32_cuda", eos_ws),
                          (FW, "vertical_continuity_mixed_cuda", vc_ws), (FW, "ocean_advect_mixed_v2_cuda", adv_ws),
                          (FW, "ocean_hdiff_mixed_v2_cuda", hd_ws),
                          (FW, "ocean_tracer_sfc_and_vdiff_pair_mixed_cuda", sv_ws),
                          (FK, "ocean_pre_kpp_cuda", pre), (FK, "ocean_eos_n2_f32_cuda", eos),
                          (FK, "ocean_advect_mixed_cuda", adv), (FK, "ocean_hdiff_mixed_cuda", hd),
                          (FK, "ocean_tracer_surface_forcing_cuda", sf), (FK, "tracer_vdiff_mixed_cuda", vd)):
        monkeypatch.setattr(mod, name, fn)


#: The worst relative difference each binary32 kernel may show against its binary64 counterpart over the run
#: (a tracer update judged on its increment: salinity's increments are small beside its value, so its binary32
#: rounding weighs a hundred times more there than temperature's).  The bounds sit about ten times above the
#: figures measured on a 32 GB sm_120 and a 24 GB sm_89 card (printed by the test) and below what a halved
#: limiter, a flipped non-local term or N^2 scaled by 1/1.001 gives.
MIXED_TOLERANCE = {
    "pre_kpp_mixed_f32.h": 1e-15, "pre_kpp_f32_exp.h": 1e-15,
    "pre_kpp_mixed_f32": 2e-6, "pre_kpp_f32_exp": 2e-6,
    "eos_n2_out_f32": 2e-6, "eos_n2_f32": 1e-12,
    "vertical_continuity_mixed": 1e-6,
    "advect_mixed_smem.theta": 2e-5, "advect_mixed.theta": 2e-5,
    "advect_mixed_smem.salt": 5e-3, "advect_mixed.salt": 5e-3,
    "advect_mixed_smem.vol": 1e-15, "advect_mixed.vol": 1e-15,
    "hdiff_mixed_smem.theta": 1e-4, "hdiff_mixed.theta": 1e-4,
    "hdiff_mixed_smem.salt": 2e-2, "hdiff_mixed.salt": 2e-2,
    "tracer_sfc_and_vdiff_mixed.theta": 1e-3, "tracer_sfc_and_vdiff_mixed.salt": 3e-2,
    "tracer_sfc_and_vdiff_mixed.h_new": 1e-14,
    "tracer_surface_forcing_f32_exp": 1e-6,
    "tracer_vdiff_mixed.theta": 1e-3, "tracer_vdiff_mixed.salt": 3e-2,
}

MIXED_KERNELS = {
    "0": ("pre_kpp_mixed_f32", "eos_n2_out_f32", "vertical_continuity_mixed", "advect_mixed_smem",
          "hdiff_mixed_smem", "tracer_sfc_and_vdiff_mixed"),
    "1": ("pre_kpp_f32_exp", "eos_n2_f32", "advect_mixed", "hdiff_mixed", "tracer_surface_forcing_f32_exp",
          "tracer_vdiff_mixed"),
}


@pytest.mark.parametrize("spill", ["0", "1"], ids=["workspace", "off-workspace"])
def test_each_binary32_kernel_of_the_mixed_step_is_its_binary64_counterpart_to_binary32_rounding(monkeypatch, spill):
    errs = {}
    _shadow_mixed_kernels(monkeypatch, errs)
    new, books, m = _ocean_run(monkeypatch, {"ARWEN_OCEAN_MIXED_PREC": "1"}, steps=4, spill=spill)
    assert m.mixed_prec and (getattr(m, "_fused_ws", None) is not None) is (spill == "0")
    _fold_and_books(new, books)
    for name in sorted(errs):
        print(f"mixed kernel against binary64 ({'workspace' if spill == '0' else 'off the workspace'}): "
              f"{name} {errs[name]:.3e}")
    for kernel in MIXED_KERNELS[spill]:
        got = [k for k in errs if k.split(".")[0] == kernel]
        assert got, f"{kernel} was not run"
        for k in got:
            tol = MIXED_TOLERANCE[k] if k in MIXED_TOLERANCE else MIXED_TOLERANCE[kernel]
            assert errs[k] <= tol, (k, errs[k], tol)


def test_mixed_eos_avoids_cancellation_and_advection_is_unsplit(monkeypatch):
    """Fail-first regression test for the 0.25-degree mixed-precision SSH dipole and deep-basin shift:
    (1) ocean_eos_n2_out_f32 and eos_and_n2_f32 evaluate Wright (1997) in binary64 internally before
        subtracting rho_ref (preventing ~1e-3 kg/m^3 float32 cancellation in rhop);
    (2) ocean_advect_mixed_v2_cuda and ocean_advect_mixed_cuda match unsplit OceanModel._advect to
        binary32 rounding on a sharp 2-D front (not directionally split)."""
    from arwen_global.ocean_dyn._fused_step_kernels import ocean_advect_mixed_cuda, ocean_eos_n2_f32_cuda, _u8
    from arwen_global.ocean_dyn._fused_workspace import (
        OceanWorkspace, ocean_advect_mixed_v2_cuda, ocean_eos_n2_out_f32_cuda,
    )

    _clear(monkeypatch)
    monkeypatch.setenv("ARWEN_OCEAN_MIXED_PREC", "1")
    grid, params = _gfsv17_like(12)
    m = M.OceanModel(grid, params, cp)
    lat2 = np.asarray(grid.lat_t2)
    z = np.asarray(grid.z_t_nom)[:, None, None]
    sst = np.clip(27.0 * np.cos(np.deg2rad(lat2)) ** 2 - 1.0, -1.8, 30.0)
    T = np.maximum(2.0 + (sst[None] - 2.0) * np.exp(-z / 400.0), -1.8)
    S = 34.6 + 0.5 * np.cos(np.deg2rad(lat2))[None] * np.exp(-z / 300.0)
    st0 = m.new_state(cp.asarray(T), cp.asarray(S))
    g = m.g
    nz, ny, nx = g["tmask"].shape
    ws = OceanWorkspace(cp, nz, ny, nx, True)
    ws.h[...] = g["dzt"]

    # (1) EOS cancellation check: deep/polar rho ~ 1030..1050 kg/m^3 with small |rho - rho_ref|
    rhop_ref, rt_ref, rs_ref = m._density(st0["theta"], st0["salt"], st0["rho_ref"])
    n2_ref = m._n2(st0["theta"], st0["salt"], rt_ref, rs_ref, ws.h)
    rhop_ws, rt_ws, rs_ws, n2_ws = ocean_eos_n2_out_f32_cuda(m, st0["theta"], st0["salt"], st0["rho_ref"], ws)
    tm8 = _u8(cp, g["tmask"])
    rhop_nw, rt_nw, rs_nw, n2_nw = ocean_eos_n2_f32_cuda(
        st0["theta"], st0["salt"], st0["rho_ref"], m.p_ref, ws.h, tm8, cp
    )
    err_rhop_ws = _err(rhop_ref, rhop_ws, wet=g["tmask"])
    err_n2_ws = _err(n2_ref, n2_ws, wet=g["tmask"])
    err_rhop_nw = _err(rhop_ref, rhop_nw, wet=g["tmask"])
    print(f"mixed EOS cancellation check: rhop_ws={err_rhop_ws:.3e} n2_ws={err_n2_ws:.3e} rhop_nw={err_rhop_nw:.3e}")
    assert err_rhop_ws < 1e-5, f"EOS workspace rhop cancellation: {err_rhop_ws:.3e}"
    assert err_n2_ws < 1e-5, f"EOS workspace n2 error: {err_n2_ws:.3e}"
    assert err_rhop_nw < 1e-12, f"EOS non-workspace rhop error: {err_rhop_nw:.3e}"

    # (2) Unsplit 3-D advection check on a sharp diagonal front with strong simultaneous Tx and Ty (CFL ~ 0.25)
    vol0 = cp.where(g["tmask"], g["dzt"] * g["area"][None], 0.0)
    jj, ii = cp.meshgrid(cp.arange(ny), cp.arange(nx), indexing="ij")
    front = 1.0 / (1.0 + cp.exp(-0.8 * ((jj - ny // 2) + 0.5 * (ii - nx // 2))))
    th_f = cp.where(g["tmask"], 2.0 + 10.0 * front[None], 0.0)
    sa_f = cp.where(g["tmask"], 33.0 + 2.0 * front[None], 0.0)
    dt = float(m.p.dt)
    Tx = cp.where(g["umask"], 0.20 * vol0 / dt, 0.0)
    Ty = cp.where(g["vmask"], 0.20 * vol0 / dt, 0.0)
    if m.tripolar:
        Ty = m._fold_v(Ty)
    Tz = cp.zeros_like(vol0)

    ref_th, ref_sa, ref_v = m._advect(th_f, sa_f, [vol0.copy()], Tx, Ty, Tz, g["umask"], g["vmask"], g["tmask"], 0)
    ws_th, ws_sa, ws_v = ocean_advect_mixed_v2_cuda(m, th_f, sa_f, vol0, Tx, Ty, Tz, 0, ws)
    nw_th, nw_sa, nw_v = ocean_advect_mixed_cuda(
        th_f, sa_f, vol0, Tx, Ty, Tz, g["umask"], g["vmask"], g["tmask"], m.tripolar, dt, 0, cp
    )
    err_ws_th = _err(ref_th, ws_th, th_f, wet=g["tmask"])
    err_nw_th = _err(ref_th, nw_th, th_f, wet=g["tmask"])
    err_ws_v = _err(ref_v, ws_v, wet=g["tmask"])
    print(f"mixed unsplit advection check: ws_th={err_ws_th:.3e} nw_th={err_nw_th:.3e} ws_v={err_ws_v:.3e}")
    assert err_ws_th < 1e-4, f"Workspace mixed advection diverges from unsplit reference: {err_ws_th:.3e}"
    assert err_nw_th < 1e-4, f"Off-workspace mixed advection diverges from unsplit reference: {err_nw_th:.3e}"
    assert err_ws_v < 1e-14, f"Volume update mismatch: {err_ws_v:.3e}"
