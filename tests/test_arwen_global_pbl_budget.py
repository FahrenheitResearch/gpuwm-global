"""What the ground gives up, the air gains: the joints of arwen_global.physics.pbl_budget.

The runtime's own boundary-layer step runs on a real batch, with YSU's surface statements in numpy where there is no
card and with the shipped YSU kernel where there is one, and the column's energy and water are read back in the
model's own measures: sum(c_p dtheta dp / g), which times the ground's exner function is the energy the surface
statement hands over, and sum(d dr dp / g).
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from arwen_global.physics.native_batch import NativeColumnBatch
from arwen_global.physics.native_suite import ArwenCudaColumnSuite

from test_arwen_global_level5_native import _exchange, _fake_modules, _options

G, CP, R = 9.80616, 1004.0, 287.0
H, E = 250.0, 1.2e-4  # W/m2 and kg/m2/s: an afternoon


@pytest.fixture(autouse=True)
def _a_forecast_process(monkeypatch):
    """An adjoint test earlier in the session leaves the earlier path selected for its process."""
    from arwen_global import turbo

    monkeypatch.setattr(turbo, "_EARLIER_PATH", False)


def _surface_statements(u, v, theta, qv, qc, qi, p, p_half, exner, dz, *, hfx, qfx, dt, **_):
    """ysu.cu's bottom boundary (rhs[0] of theta and of vapour), and cloud mixed out of the lowest layer."""
    out = {name: np.zeros_like(theta) for name in ("du", "dv", "dtheta", "dqv", "dqc", "dqi")}
    dp = p_half[:-1] - p_half[1:]
    out["dtheta"][0] = hfx / CP * G / dp[0]
    out["dqv"][0] = qfx * G / dp[0]
    out["dqc"][0] = -qc[0] / np.float32(dt)
    out["dqc"][1] = qc[0] / np.float32(dt) * dp[0] / dp[1]
    return {**out, "hpbl": np.full(theta.shape[1:], 800.0, np.float32)}


def _card(cp):
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except cp.cuda.runtime.CUDARuntimeError:
        return False


def _kernel(*args, **kwargs):
    cp = pytest.importorskip("cupy")
    if not _card(cp):
        pytest.skip("no card")
    from arwen_global.core.ysu import launch_ysu

    put = lambda x: cp.asarray(np.ascontiguousarray(x, dtype=np.float32)) if isinstance(x, np.ndarray) else x
    out = launch_ysu(*map(put, args), **{k: put(v) for k, v in kwargs.items()})
    return {k: cp.asnumpy(v) for k, v in out.items()}


def _budget(launch, surface_hpa, *, cloud=0.0):
    """(energy gained, water gained, land mask, batch) of one boundary-layer step under H and E."""
    modules = _fake_modules()
    modules["arwen_global.core.ysu"] = SimpleNamespace(launch_ysu=launch)
    suite = ArwenCudaColumnSuite(_options(), array_module=np, modules=modules)
    exchange = _exchange()
    persistent = suite.step(exchange).physics_state
    # Ten minutes, so that the change stands clear of float32's own steps in theta on these thick layers.
    batch = replace(NativeColumnBatch.from_exchange(exchange, np), dt_s=600.0)
    a, f = batch.arrays, persistent.arrays
    scale = np.float32(surface_hpa * 100.0) / a["p_half"][0].mean()
    for name in ("p_half", "p_full", "dp"):
        a[name] = np.ascontiguousarray(a[name] * scale)
    a["exner"] = (a["p_full"] / np.float32(1e5)) ** np.float32(R / CP)
    a["theta"] = np.ascontiguousarray(a["temperature"] / a["exner"])
    a["qc"][0] = np.float32(cloud)
    for name, value in (("hfx", H), ("qfx", E), ("wspd", 6.0), ("ust", 0.4), ("br", -0.3), ("znt", 0.1),
                        ("fm", 5.0), ("fh", 5.0), ("u10", 4.0), ("v10", 0.0)):
        f[name][...] = np.float32(value)
    before = {k: a[k].astype(np.float64) for k in ("theta", "qv", "qc", "qi")}
    suite._runtime._pbl_step(batch, persistent)
    layer = -np.diff(a["p_half"].astype(np.float64), axis=0) / G / float(batch.dt_s)
    change = {k: a[k].astype(np.float64) - before[k] for k in before}
    ground = (a["p_half"][0].astype(np.float64) / 1e5) ** (R / CP)
    energy = ground * (CP * change["theta"] * layer).sum(axis=0)
    water = (batch.dry_fraction * (change["qv"] + change["qc"] + change["qi"]) * layer).sum(axis=0)
    return energy, water, np.asarray(suite._runtime._xland(batch)) < 1.5, batch


LAUNCH = pytest.mark.parametrize("launch", [_surface_statements, _kernel], ids=["statements", "kernel"])


@LAUNCH
@pytest.mark.parametrize("surface_hpa", [1000.0, 850.0, 600.0])
def test_high_ground_gives_the_air_all_of_its_heat(launch, surface_hpa, monkeypatch):
    monkeypatch.delenv("ARWEN_GLOBAL_FIX_LAND_HEAT", raising=False)
    energy, _, land, _ = _budget(launch, surface_hpa)
    monkeypatch.setenv("ARWEN_GLOBAL_FIX_LAND_HEAT", "0")
    short, _, _, _ = _budget(launch, surface_hpa)
    exner = (surface_hpa / 1000.0) ** (R / CP)
    assert land.any()
    np.testing.assert_allclose(energy[land], H, rtol=3e-3)
    np.testing.assert_allclose(short[land], H * exner, rtol=3e-3)
    # The surface layer's own flux, over the water columns, is already one of potential temperature.
    np.testing.assert_allclose(short[~land], energy[~land], rtol=1e-6)


@LAUNCH
def test_the_column_gains_the_water_the_surface_gave(launch, monkeypatch):
    monkeypatch.delenv("ARWEN_GLOBAL_FIX_PBL_WATER", raising=False)
    _, water, _, batch = _budget(launch, 1000.0, cloud=2e-4)
    np.testing.assert_allclose(water, E, rtol=2e-3)
    assert np.all(batch.arrays["qc"] >= 0.0)
    monkeypatch.setenv("ARWEN_GLOBAL_FIX_PBL_WATER", "0")
    _, short, _, batch = _budget(launch, 1000.0)
    dry = np.asarray(batch.dry_fraction)
    assert np.all(short < (1.0 - 0.5 * (1.0 - dry[0])) * E) and np.all(short / E > dry.min() - 2e-3)


def _edmf_column(cp, flux_heat, flux_vapour, dt=150.0, nz=40):
    """One afternoon column through the runtime's own SA-TKE-EDMF step: (water gained, T_v / T at the bottom)."""
    from arwen_global.physics.native_runtime import NativePhysicsRuntime
    from arwen_global.physics.pbl_budget import column_water_rates

    shape = (nz, 1, 16)
    ph = 100.0 + (101000.0 - 100.0) * np.linspace(1.0, 0.0, nz + 1) ** 1.3
    pf = np.sqrt(ph[1:] * ph[:-1])
    temperature = np.maximum(302.0 * (pf / 1.01e5) ** 0.19, 210.0)
    vapour = 0.016 * (pf / 1.01e5) ** 3
    virtual = temperature * (1.0 + 0.608 * vapour)
    dz = R * virtual / G * np.log(ph[:-1] / ph[1:])
    full = lambda x: cp.asarray(np.ascontiguousarray(np.broadcast_to(np.asarray(x)[:, None, None], (len(x), 1, 16)), np.float32))
    plane = lambda x: cp.full(shape[1:], np.float32(x))
    exner = (pf / 1e5) ** (R / CP)
    arrays = dict(u=full(4.0 + 0 * pf), v=full(0 * pf), theta=full(temperature / exner), qv=full(vapour), qc=full(0 * pf),
                  qr=full(0 * pf), qi=full(0 * pf), p_full=full(pf), p_half=full(ph), exner=full(exner),
                  temperature=full(temperature), virtual_temperature=full(virtual))
    held = dict(rad_rthratensw=full(0 * pf), rad_rthratenlw=full(0 * pf), znt=plane(0.1), br=plane(-0.3), qfx=plane(flux_vapour),
                ust=plane(0.4), wspd=plane(4.2), u10=plane(3.0), v10=plane(0.0), fm=plane(5.0), fh=plane(5.0))
    batch = SimpleNamespace(xp=cp, arrays=arrays, shape=shape, dt_s=dt, dry_fraction=1.0 / (1.0 + arrays["qv"]),
                            surface=SimpleNamespace(vegetation_fraction=plane(50.0), temperature_k=plane(305.0)))
    runtime = SimpleNamespace(options=SimpleNamespace(pbl="satmedmf", dx_m=52100.0), _xland=lambda _: plane(1.0))
    out = NativePhysicsRuntime._satmedmf_pbl(
        runtime, batch, SimpleNamespace(arrays=held, metadata={}), full(dz), plane(flux_heat))
    column_water_rates(cp, arrays, out, batch.dry_fraction, dt, contents=True)
    total = sum(cp.asnumpy(out["d" + k]).astype(np.float64) for k in ("qv", "qc", "qi"))
    return (total * cp.asnumpy(batch.dry_fraction) * (ph[:-1] - ph[1:])[:, None, None] / G).sum(axis=0), virtual[0] / temperature[0]


def test_the_edmf_scheme_delivers_the_evaporation(monkeypatch):
    """The kernel divides by p / (R_d T) where its layer weighs p / (R_d T_v): short by T_v / T without the correction."""
    cp = pytest.importorskip("cupy")
    if not _card(cp):
        pytest.skip("no card")
    monkeypatch.delenv("ARWEN_GLOBAL_FIX_EDMF_AIR_DENSITY", raising=False)
    water, moist = _edmf_column(cp, H, E)
    np.testing.assert_allclose(water, E, rtol=2e-3)
    monkeypatch.setenv("ARWEN_GLOBAL_FIX_EDMF_AIR_DENSITY", "0")
    short, _ = _edmf_column(cp, H, E)
    assert moist > 1.009
    np.testing.assert_allclose(short, E / moist, rtol=2e-3)


def test_the_contents_of_the_edmf_scheme_come_back_over_the_dry_mass():
    """s = r / (1 + r_v) moved by ds must leave d dr = ds in every layer, for vapour and cloud."""
    from arwen_global.physics.pbl_budget import column_water_rates

    rng = np.random.default_rng(3)
    shape, dt = (4, 3, 5), 150.0
    held = {"qv": rng.uniform(1e-3, 2e-2, shape), "qc": rng.uniform(0, 1e-3, shape), "qi": rng.uniform(0, 1e-3, shape)}
    held = {k: v.astype(np.float32) for k, v in held.items()}
    s = {k: held[k].astype(np.float64) / (1.0 + held["qv"].astype(np.float64)) for k in held}
    ds = {k: s[k] * rng.uniform(-0.1, 0.1, shape) for k in held}
    back = {k: (s[k] + ds[k]) / (1.0 - s["qv"] - ds["qv"]) for k in held}
    rates = {"d" + k: ((back[k] - held[k]) / dt).astype(np.float32) for k in held}
    dry = 1.0 / (1.0 + held["qv"].astype(np.float64))
    old = {k: rates["d" + k] * dt * dry for k in held}
    column_water_rates(np, held, rates, dry, dt, contents=True)
    for k in held:
        np.testing.assert_allclose(rates["d" + k] * dt * dry, ds[k], rtol=2e-3, atol=2e-9)
    assert np.abs(old["qv"] / ds["qv"] - 1.0).max() > 5e-3


def test_the_rain_that_lands_is_the_water_the_column_lost(monkeypatch):
    """Vapour condensed and fallen from every layer, totalled as the kernels do: sum(dr rho dz) with rho = p / (R_d T)."""
    exchange = _exchange()
    suite = ArwenCudaColumnSuite(_options(), array_module=np, modules=_fake_modules())
    persistent = suite.step(exchange).physics_state
    runtime, f, landed = suite._runtime, persistent.arrays, {}
    for switch in ("1", "0"):
        monkeypatch.setenv("ARWEN_GLOBAL_FIX_RAIN_MASS", switch)
        batch = NativeColumnBatch.from_exchange(exchange, np)
        a, s = batch.arrays, batch.surface
        a["qv"][...] = np.float32(0.018)
        batch.dry_fraction = np.full_like(a["qv"], 1.0 / 1.018)
        a["virtual_temperature"][...] = a["temperature"] * np.float32(1.0 + 0.608 * 0.018 / 1.018)
        before = batch.atmospheric_water_kg_m2()
        fallen = np.float32(2e-4)
        a["qv"] -= fallen
        weight = a["virtual_temperature"] / a["temperature"] * a["dp"] / np.float32(G)  # rho dz
        f["rainncv"][...] = (fallen * weight).sum(axis=0)
        f["snowncv"][...] = 0.25 * f["rainncv"]
        f["graupelncv"][...] = 0.0
        start = [np.array(x, np.float64) for x in (s.accumulated_rain_kg_m2, s.accumulated_snow_kg_m2, f["land_rainbl"])]
        runtime._book_microphysics(batch, persistent, before)
        rain, snow, land = (np.asarray(x, np.float64) - y for x, y in zip(
            (s.accumulated_rain_kg_m2, s.accumulated_snow_kg_m2, f["land_rainbl"]), start))
        landed[switch] = (rain + snow) / (before - batch.atmospheric_water_kg_m2())
        np.testing.assert_allclose(land, rain + snow, rtol=2e-4)
        np.testing.assert_allclose(snow, 0.25 * (rain + snow), rtol=2e-4)
    np.testing.assert_allclose(landed["1"], 1.0, atol=3e-4)
    assert np.all((landed["0"] > 1.02) & (landed["0"] < 1.04))


def test_convection_dries_by_the_water_its_heating_condensed(monkeypatch):
    """Grell-Freitas has c_p dT + L_v dr sum to nothing over dp / g; so must the column, in the model's own masses."""
    lv = 2.5e6
    exchange = _exchange()
    suite = ArwenCudaColumnSuite(_options(), array_module=np, modules=_fake_modules())
    persistent = suite.step(exchange).physics_state
    runtime, left = suite._runtime, {}
    for switch in ("1", "0"):
        monkeypatch.setenv("ARWEN_GLOBAL_FIX_GF_WATER", switch)
        batch = NativeColumnBatch.from_exchange(exchange, np)
        a, dt = batch.arrays, np.float32(batch.dt_s)
        a["qv"][...] = np.float32(0.016)
        batch.dry_fraction = np.full_like(a["qv"], 1.0 / 1.016)
        theta, vapour = a["theta"].astype(np.float64), a["qv"].astype(np.float64)
        drying = np.zeros_like(a["qv"])
        drying[0], drying[1] = np.float32(5e-4), np.float32(8e-4)
        rain = (drying * a["dp"]).sum(axis=0) / np.float32(G)
        before = np.array(persistent.arrays["land_rainbl"], np.float64)
        runtime._apply_cumulus_result(batch, persistent, SimpleNamespace(
            rthcuten=np.float32(lv / CP) * drying / a["exner"] / dt, rqvcuten=-drying / dt, rqccuten=0 * drying,
            rqicuten=0 * drying, rainc=rain, diagnostics={}))
        mass = a["dp"].astype(np.float64) / G
        heat = (CP * a["exner"].astype(np.float64) * (a["theta"] - theta) * mass).sum(axis=0)
        gone = (batch.dry_fraction * (vapour - a["qv"]) * mass).sum(axis=0)
        left[switch] = heat / (lv * gone)
        np.testing.assert_allclose(persistent.arrays["land_rainbl"] - before, gone, rtol=2e-3)
    np.testing.assert_allclose(left["1"], 1.0, atol=5e-4)
    np.testing.assert_allclose(left["0"], 1.016, atol=5e-4)


def test_a_lake_and_the_ice_lose_the_energy_the_air_gains(monkeypatch):
    """The skins' own steps at 680 hPa, against the same steps with the flux taken as energy."""
    from arwen_global.physics import frozen_surface
    from test_arwen_global_surface_seeding import _freeze

    ps, taken = 68000.0, {}
    stock = frozen_surface.column_step

    def column_step(**kwargs):
        taken["ice"], taken["slope"] = np.array(kwargs["hfx"]), np.array(kwargs["exchange_heat_w_m2_k"])
        return stock(**kwargs)

    monkeypatch.setattr(frozen_surface, "column_step", column_step)
    exchange = _exchange()
    frozen = _freeze(exchange)
    suite = ArwenCudaColumnSuite(_options(), array_module=np, modules=_fake_modules())
    persistent = suite.step(exchange).physics_state
    runtime, f = suite._runtime, persistent.arrays
    batch = NativeColumnBatch.from_exchange(exchange, np)
    batch.arrays["p_half"] = batch.arrays["p_half"] * np.float32(ps / 1e5)
    ground = batch.arrays["p_half"][0].astype(np.float64)
    f["ice_hfx"][...] = np.float32(-40.0)
    f["chs"][...] = np.float32(0.01)
    skin = np.array(batch.surface.soil_temperature_k[0], np.float64)
    runtime._frozen_surface_step(batch, persistent, 300.0)
    exner = (ground / 1e5) ** (R / CP)
    assert frozen.any() and exner.max() < 0.93
    np.testing.assert_allclose(taken["ice"][frozen], (-40.0 * exner)[frozen], rtol=1e-5)
    # rho c_p C_h: the slope of the energy flux in the skin's own temperature.
    np.testing.assert_allclose(taken["slope"][frozen], (ground / (R * skin) * CP * 0.01)[frozen], rtol=2e-3)
    monkeypatch.setenv("ARWEN_GLOBAL_FIX_ICE_LAKE_HEAT", "0")
    runtime._frozen_surface_step(batch, persistent, 300.0)
    np.testing.assert_array_equal(taken["ice"][frozen], np.float32(-40.0))
