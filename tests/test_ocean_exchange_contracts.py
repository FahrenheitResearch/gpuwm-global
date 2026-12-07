# SPDX-License-Identifier: Apache-2.0
"""Contracts for arwen_global.ocean_dyn.exchange: 3D tangent-vector tripolar rotation,
conservative coastal runoff routing, gross-flux conservation books, and mEVP sea-ice restart."""
from __future__ import annotations

import numpy as np
import pytest

from arwen_global.ocean_dyn import exchange as X
from arwen_global.ocean_dyn.tripolar import idealized_tripolar, rotate_geo_to_grid, rotate_grid_to_geo


@pytest.fixture(scope="module")
def tripolar_grid():
    return idealized_tripolar(nx=72, ny_south=6, ny_merc=26, ny_bipolar=14, nz=4, pole_island_deg=6.0)


@pytest.fixture(scope="module")
def global_mesh():
    # Quasi-uniform Fibonacci sphere so the North Pole and >65N are densely sampled
    n = 2500
    i = np.arange(n, dtype=np.float64)
    phi = np.arccos(1.0 - 2.0 * (i + 0.5) / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    lat = 90.0 - np.degrees(phi)
    lon = (np.degrees(theta) % 360.0) - 180.0
    gen = X.unit_xyz(lat, lon)
    return lat, lon, gen


def test_tripolar_wind_stress_rotation_exact_north_of_65n(tripolar_grid, global_mesh):
    """Wind stress remapped from MPAS geographic (east, north) into Murray tripolar (+i, +j)
    matches exact 3D tangent-vector projection and rotation; raw unrotated copy or wrong angle sign fails."""
    lat_a, lon_a, gen_a = global_mesh
    sea = np.ones(lat_a.size, dtype=bool)
    w = X.build_weights(tripolar_grid, gen_a, sea, ns=4)
    ex = X.Exchange(w, np, grid=tripolar_grid, atm_lat_deg=lat_a, atm_lon_deg=lon_a)

    # Smooth global 3D tangent vector field: solid-body flow along +X_ecef projected onto sphere tangent
    # This is well-defined and non-zero RIGHT ACROSS the geographic North Pole!
    ea, na = X.geo_tangent_basis(lat_a, lon_a)
    v3_ref = np.array([0.8, -0.6, 0.0], dtype=np.float64)
    u_east_a = ea @ v3_ref
    v_north_a = na @ v3_ref

    tx_grid, ty_grid = ex.to_ocean_vector(u_east_a, v_north_a, to_grid=True)

    # Exact reference on wet ocean T-points
    eo, no = X.geo_tangent_basis(tripolar_grid.lat_t2, tripolar_grid.lon_t2)
    u_geo_ref = eo @ v3_ref
    v_geo_ref = no @ v3_ref
    tx_ref, ty_ref = rotate_geo_to_grid(u_geo_ref, v_geo_ref, tripolar_grid.cos_rot, tripolar_grid.sin_rot)

    arctic_wet = tripolar_grid.wet & (tripolar_grid.lat_t2 > 68.0)
    assert arctic_wet.sum() > 20
    # Accurate in the rotated tripolar bipolar cap
    err = np.hypot(tx_grid - tx_ref, ty_grid - ty_ref)[arctic_wet]
    assert np.median(err) < 0.03 and np.max(err) < 0.15, (np.median(err), np.max(err))

    # Mutation 1: unrotated raw geographic (u_east, v_north) FAILS badly north of 65N
    err_unrot = np.hypot(u_geo_ref - tx_ref, v_geo_ref - ty_ref)[arctic_wet]
    assert np.max(err_unrot) > 0.5, "unrotated stress must differ strongly in bipolar cap"

    # Mutation 2: flipped rotation angle sign (-sin_rot) FAILS badly north of 65N
    tx_flip, ty_flip = rotate_geo_to_grid(u_geo_ref, v_geo_ref, tripolar_grid.cos_rot, -tripolar_grid.sin_rot)
    err_flip = np.hypot(tx_flip - tx_ref, ty_flip - ty_ref)[arctic_wet]
    assert np.max(err_flip) > 0.5, "flipped rotation sign must fail in bipolar cap"

    # Round-trip ocean (+i, +j) -> atmosphere geographic (east, north)
    u_back, v_back = ex.to_atmosphere_vector(
        np.where(tripolar_grid.wet, tx_ref, 0.0),
        np.where(tripolar_grid.wet, ty_ref, 0.0),
        from_grid=True,
    )
    arctic_atm = w.owned & (lat_a > 68.0) & (lat_a < 85.0)
    rt_err = np.hypot(u_back - u_east_a, v_back - v_north_a)[arctic_atm]
    assert np.median(rt_err) < 0.05


def test_conservative_runoff_routing_conserves_global_mass(tripolar_grid, global_mesh):
    """Land runoff routed to nearest owned coastal sea cells conserves total mass to rounding."""
    lat_a, lon_a, gen_a = global_mesh
    sea = ~((lon_a > 10.0) & (lon_a < 60.0) & (lat_a > -20.0) & (lat_a < 50.0))
    # cells of unequal area, as a variable mesh has (equal areas let a routing without the area ratio pass)
    rng = np.random.default_rng(19)
    area_a = (4.0 * np.pi * (6371000.0 ** 2) / lat_a.size) * rng.uniform(0.25, 4.0, lat_a.size)
    w = X.build_weights(tripolar_grid, gen_a, sea, ns=3)
    ex = X.Exchange(w, np, atm_area_m2=area_a, grid=tripolar_grid, atm_lat_deg=lat_a, atm_lon_deg=lon_a)

    runoff = np.where(~w.owned, rng.uniform(0.0, 2.0e-3, lat_a.size), 999.0)  # ocean values ignored
    routed = ex.route_runoff(runoff)

    assert np.all(routed[~w.owned] == 0.0)
    assert np.all(routed >= 0.0)
    land_mass = float((np.where(~w.owned, runoff, 0.0) * area_a).sum())
    sea_mass = float((routed * area_a).sum())
    assert land_mass > 0.0
    assert abs(sea_mass - land_mass) / land_mass < 1.0e-14


def test_gross_flux_conservation_books_survive_diurnal_zero_crossing_and_catch_leak(tripolar_grid, global_mesh):
    """When global net heat crosses zero diurnally (daytime +SW balances nighttime -NS), gross_rel
    stays ~1e-16 (passing BOOKS_REL_TOL), while any injected loss fails immediately."""
    lat_a, lon_a, gen_a = global_mesh
    sea = np.ones(lat_a.size, dtype=bool)
    area_a = np.full(lat_a.size, 4.0 * np.pi * (6371000.0 ** 2) / lat_a.size, dtype=np.float64)
    w = X.build_weights(tripolar_grid, gen_a, sea, ns=3)
    ex = X.Exchange(w, np, atm_area_m2=area_a)

    # Construct exact zero-net global heat flux (positive on eastern hemisphere, negative on western)
    owned = w.owned
    pos = owned & (lon_a >= 0.0)
    neg = owned & (lon_a < 0.0)
    q_sw = np.where(pos, 400.0, 0.0)
    sum_pos = float((q_sw * area_a * owned).sum())
    sum_neg_area = float((area_a * neg).sum())
    q_ns = np.where(neg, -sum_pos / sum_neg_area, 0.0)
    fw = np.where(pos, 1.0e-4, -1.0e-4 * float((area_a * pos).sum()) / sum_neg_area)
    dt = 900.0

    fc = {
        "q_sw": ex.to_ocean(q_sw, spread=True),
        "q_ns": ex.to_ocean(q_ns, spread=True),
        "fw": ex.to_ocean(fw, spread=True),
    }
    book = X.coupling_books(
        ex,
        heat_atm_j_m2=(q_sw + q_ns) * dt,
        water_atm_kg_m2=fw * dt,
        fc=fc,
        window_s=dt,
        own_area=True,
        heat_gross_j_m2=(np.abs(q_sw) + np.abs(q_ns)) * dt,
        water_gross_kg_m2=np.abs(fw) * dt,
    )
    # Net heat is ~0 (diurnal zero-crossing!), so legacy heat_rel explodes, while heat_gross_rel <= 1e-14!
    assert abs(book["heat_atm_j"]) < 1.0e-6 * book["heat_gross_j"]
    assert book["heat_gross_rel"] <= X.BOOKS_REL_TOL
    assert book["water_gross_rel"] <= X.BOOKS_REL_TOL

    # Inject a 0.01% heat loss -> gross gate MUST catch it!
    fc_leak_h = dict(fc, q_sw=fc["q_sw"] * 0.9999)
    book_lh = X.coupling_books(
        ex,
        heat_atm_j_m2=(q_sw + q_ns) * dt,
        water_atm_kg_m2=fw * dt,
        fc=fc_leak_h,
        window_s=dt,
        own_area=True,
        heat_gross_j_m2=(np.abs(q_sw) + np.abs(q_ns)) * dt,
        water_gross_kg_m2=np.abs(fw) * dt,
    )
    assert book_lh["heat_gross_rel"] > 1.0e-6 > X.BOOKS_REL_TOL

    # Inject a freshwater loss -> gross gate MUST catch it!
    fc_leak_w = dict(fc, fw=fc["fw"] - 1.0e-7)
    book_lw = X.coupling_books(
        ex,
        heat_atm_j_m2=(q_sw + q_ns) * dt,
        water_atm_kg_m2=fw * dt,
        fc=fc_leak_w,
        window_s=dt,
        own_area=True,
        heat_gross_j_m2=(np.abs(q_sw) + np.abs(q_ns)) * dt,
        water_gross_kg_m2=np.abs(fw) * dt,
    )
    assert book_lw["water_gross_rel"] > 1.0e-6 > X.BOOKS_REL_TOL



def test_ocean_stepper_mevp_restart_is_bit_exact(tripolar_grid, tmp_path):
    """OceanStepper with 5-category mEVP sea ice reproduces an uninterrupted run bit-for-bit across restart
    (including carried_frazil_j_m2 and all sea-ice categories)."""
    import json

    gpath = tmp_path / "tri.npz"
    tripolar_grid.write(gpath)
    ipath = tmp_path / "init.npz"
    shape3 = (tripolar_grid.nz, tripolar_grid.ny, tripolar_grid.nx)
    theta = np.where(tripolar_grid.tmask, np.where(tripolar_grid.lat_t2[None] > 60.0, -1.75, 10.0), 0.0)
    salt = np.where(tripolar_grid.tmask, 34.0, 0.0)
    np.savez(
        ipath,
        schema=np.asarray("gpuwm.arwen-global-ocean-init/v1"),
        valid_utc=np.asarray("2026-12-04T00:00:00Z"),
        provenance_json=np.asarray(json.dumps({"grid_sha256": tripolar_grid.sha256})),
        theta=theta.astype(np.float64),
        salt=salt.astype(np.float64),
        u=np.zeros(shape3, dtype=np.float32),
        v=np.zeros(shape3, dtype=np.float32),
        eta=np.zeros((tripolar_grid.ny, tripolar_grid.nx), dtype=np.float64),
    )
    ice0 = np.where(tripolar_grid.wet & (tripolar_grid.lat_t2 > 68.0), 0.7, 0.0)
    fc = {
        "q_sw": np.zeros((tripolar_grid.ny, tripolar_grid.nx), dtype=np.float64),
        "q_ns": np.where(tripolar_grid.wet, -120.0, 0.0),
        "taux": np.where(tripolar_grid.wet, 0.08, 0.0),
        "tauy": np.where(tripolar_grid.wet, -0.04, 0.0),
        "fw": np.where(tripolar_grid.wet, 1.0e-5, 0.0),
        "ice": ice0,
        "f_sw_down": np.zeros_like(ice0),
        "f_lw_down": np.where(tripolar_grid.wet, 200.0, 0.0),
        "t_air_c": np.where(tripolar_grid.wet, -15.0, 0.0),
        "q_sens_lat_up": np.where(tripolar_grid.wet, 20.0, 0.0),
    }

    # Uninterrupted 4 steps
    cont = X.OceanStepper(gpath, ipath, dt_s=900.0, xp=np, sea_ice="mevp")
    assert cont.ice_model is not None, "mEVP sea_ice_model must be active when sea_ice='mevp'"
    assert cont.params.sea_ice == "mevp_5cat"
    cont.start(ice_conc=ice0)
    assert cont.ice_state is not None, "mEVP ice_state must be initialized"
    assert "ice__a_cat" in cont.flat_state(), "mEVP flat_state must include ice__a_cat"
    assert "ice__carried_frazil_j_m2" in cont.flat_state(), "mEVP flat_state must include frazil"
    fields0 = cont.sea_ice_fields()
    assert fields0 is not None and float(fields0["ice_conc"].max()) > 0.1
    for k in range(4):
        cont.step({**fc, "time_s": (k + 0.5) * 900.0})

    # Split 2 + 2 with checkpoint serialize/restore
    seg1 = X.OceanStepper(gpath, ipath, dt_s=900.0, xp=np, sea_ice="mevp")
    seg1.start(ice_conc=ice0)
    for k in range(2):
        seg1.step({**fc, "time_s": (k + 0.5) * 900.0})
    ckpt = {k: np.array(v, copy=True) for k, v in seg1.flat_state().items()}

    seg2 = X.OceanStepper(gpath, ipath, dt_s=900.0, xp=np, sea_ice="mevp")
    seg2.restore(ckpt)
    for k in range(2, 4):
        seg2.step({**fc, "time_s": (k + 0.5) * 900.0})

    a, b = cont.flat_state(), seg2.flat_state()
    assert set(a) == set(b)
    for k in sorted(a):
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]), err_msg=f"mismatch in {k}")


@pytest.mark.parametrize("s_brackish", [5.57, 2.0])
def test_mevp_brackish_water_basal_and_frazil_growth_bounded(tripolar_grid, s_brackish):
    """Brackish coastal seawater (e.g., S = 5.57 psu < S_ICE_LAYERS[-1] = 7.0 psu) must not collapse
    -q_new_bot to 1 J/m3 and grow kilometers of ice in one step; below the frazil's own salinity
    (S_ICE_MEAN = 4 psu, a river mouth at 2 psu) the frazil must not either."""
    from arwen_global.ocean_dyn.sea_ice_mevp import SeaIceMEVP, SeaIceMEVPParams

    ice = SeaIceMEVP(tripolar_grid, SeaIceMEVPParams(dt=900.0, dynamics=False, advection=False), xp=np)
    wet = np.asarray(tripolar_grid.wet, dtype=bool)
    a0 = np.zeros((5, tripolar_grid.ny, tripolar_grid.nx), dtype=np.float64)
    v0 = np.zeros_like(a0)
    a0[2] = np.where(wet, 0.8, 0.0)
    v0[2] = np.where(wet, 1.2, 0.0)
    st = ice.new_state(a_cat=a0, v_cat=v0, t_ice_c=-10.0)
    fc = {
        "t_ocn_c": np.where(wet, -0.054 * s_brackish - 0.01, 0.0),
        "s_ocn": np.where(wet, s_brackish, 34.0),
        "f_sw_down": np.zeros((tripolar_grid.ny, tripolar_grid.nx)),
        "f_lw_down": np.where(wet, 180.0, 0.0),
        "t_air_c": np.where(wet, -15.0, 0.0),
        "q_sens_lat_up": np.zeros((tripolar_grid.ny, tripolar_grid.nx)),
        "frazil_j_m2": np.where(wet, 1.0e5, 0.0),
    }
    _, dg = ice.step(st, fc)
    ivc = np.asarray(dg["ice_vol_change_m"])
    assert np.isfinite(ivc).all()
    assert float(np.max(np.abs(ivc[wet]))) < 0.05, f"unphysical brackish ice growth: {float(np.max(np.abs(ivc[wet])))} m"


def test_the_geographic_tangent_basis_is_orthonormal_tangent_and_points_east_and_north():
    """East and north at every point are unit vectors in the sphere's tangent plane, at right angles, east
    along the rotation and north toward the pole.  A wrong sign or component in either moves every remapped
    stress and current wherever the atmosphere's and the ocean's cells are not at the same place."""
    lat = np.array([-89.0, -60.0, -10.0, 0.0, 33.0, 65.0, 80.0, 89.5])
    lon = np.array([0.0, 45.0, 120.0, 200.0, 275.0, 300.0, -170.0, 10.0])
    east, north = X.geo_tangent_basis(lat, lon)
    r = X.unit_xyz(lat, lon)
    dot = lambda a, b: np.einsum("...i,...i->...", a, b)
    np.testing.assert_allclose(dot(east, east), 1.0, atol=1e-14)
    np.testing.assert_allclose(dot(north, north), 1.0, atol=1e-14)
    np.testing.assert_allclose(dot(east, north), 0.0, atol=1e-14)
    np.testing.assert_allclose(dot(east, r), 0.0, atol=1e-14)
    np.testing.assert_allclose(dot(north, r), 0.0, atol=1e-14)
    z = np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(east, np.cross(z, r) / np.linalg.norm(np.cross(z, r), axis=-1)[:, None], atol=1e-14)
    np.testing.assert_allclose(north, np.cross(r, east), atol=1e-14)


def test_the_sea_ice_heat_reaches_the_ocean_with_its_sign_and_closes_the_books(tripolar_grid, global_mesh,
                                                                                tmp_path):
    """One coupled window with the 5-category sea ice: the ocean's surface heat, less the heat the sea ice
    exchanged with it, is what the atmosphere handed over.  A sign error in the ice's heat to the ocean, or
    leaving it out of the books, parts them by twice or once the ice's heat."""
    import json

    lat_a, lon_a, gen_a = global_mesh
    sea = np.ones(lat_a.size, dtype=bool)
    area_a = np.full(lat_a.size, 4.0 * np.pi * (6371000.0 ** 2) / lat_a.size, dtype=np.float64)
    w = X.build_weights(tripolar_grid, gen_a, sea, ns=3)
    ex = X.Exchange(w, np, atm_area_m2=area_a)

    gpath = tmp_path / "tri.npz"
    tripolar_grid.write(gpath)
    ipath = tmp_path / "init.npz"
    shape3 = (tripolar_grid.nz, tripolar_grid.ny, tripolar_grid.nx)
    theta = np.where(tripolar_grid.tmask, np.where(tripolar_grid.lat_t2[None] > 60.0, -1.2, 10.0), 0.0)
    np.savez(
        ipath,
        schema=np.asarray("gpuwm.arwen-global-ocean-init/v1"),
        valid_utc=np.asarray("2026-12-04T00:00:00Z"),
        provenance_json=np.asarray(json.dumps({"grid_sha256": tripolar_grid.sha256})),
        theta=theta.astype(np.float64),
        salt=np.where(tripolar_grid.tmask, 34.0, 0.0).astype(np.float64),
        u=np.zeros(shape3, dtype=np.float32),
        v=np.zeros(shape3, dtype=np.float32),
        eta=np.zeros((tripolar_grid.ny, tripolar_grid.nx), dtype=np.float64),
    )
    dt = 900.0
    q_ns_a = np.where(lat_a > 60.0, -150.0, 40.0)
    fw_a = np.full(lat_a.size, 1.0e-6)
    wet = tripolar_grid.wet
    ice0 = np.where(wet & (tripolar_grid.lat_t2 > 68.0), 0.7, 0.0)
    fc = {
        "q_sw": np.zeros((tripolar_grid.ny, tripolar_grid.nx), dtype=np.float64),
        "q_ns": ex.to_ocean(q_ns_a, spread=True),
        "fw": ex.to_ocean(fw_a, spread=True),
        "taux": np.where(wet, 0.08, 0.0),
        "tauy": np.where(wet, -0.04, 0.0),
        "ice": ice0,
        "f_sw_down": np.zeros_like(ice0),
        "f_lw_down": np.where(wet, 200.0, 0.0),
        "t_air_c": np.where(wet, -15.0, 0.0),
        "q_sens_lat_up": np.where(wet, 20.0, 0.0),
    }
    st = X.OceanStepper(gpath, ipath, dt_s=dt, xp=np, sea_ice="mevp")
    st.start(ice_conc=ice0)
    b0 = np.array(st.state["books"], copy=True)
    st.step({**fc, "time_s": 0.5 * dt})
    b1 = np.array(st.state["books"], copy=True)
    ice_j = st.last_ice_heat_to_ocean_j
    book = X.coupling_books(ex, heat_atm_j_m2=q_ns_a * dt, water_atm_kg_m2=fw_a * dt, fc=fc, window_s=dt,
                            own_area=True, ocean_books_before=b0, ocean_books_after=b1, ice_heat_to_ocean_j=ice_j)
    assert abs(ice_j) > 1.0e-3 * abs(book["heat_atm_j"]), (ice_j, book["heat_atm_j"])
    assert book["ocean_surface_vs_atm_gross_rel"] <= X.BOOKS_REL_TOL, book

