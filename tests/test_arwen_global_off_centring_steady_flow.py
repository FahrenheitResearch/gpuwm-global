"""A balanced steady flow keeps its angular momentum under the off-centred step (ARWEN_GLOBAL_FIX_OFF_CENTRING).

Solid-body rotation of an isothermal atmosphere is an exact steady solution of the primitive equations at every level:
u = u0 cos(lat), ln ps = ln p0 - (a Omega u0 + u0**2 / 2) sin(lat)**2 / (R T).  What an off-centred step does to it is
derived in arwen_global.semilag.step.ResidualWeights: with the linear terms weighed alpha and 1 - alpha and the
residual one half and one half, the drag is (alpha - 1/2) dt f w u, w = u tan(lat) / a; with one pair, w**2 u.
"""
import dataclasses

import numpy as np
import pytest

from arwen_global import runner
from arwen_global.config import load_config
from arwen_global.configs_dir import config_root
from arwen_global.dynamics import MoistHybridModel
from arwen_global.lnps_reference import LNPS_REFERENCE, lnps_from_anomaly_coefficients
from arwen_global.spectral.vector import VorticityDivergenceOperator
from arwen_global.testcases import baroclinic_wave_initial_state

A, OMEGA, R, CP, U0, T0 = 6371220.0, 7.292e-5, 287.0, 1004.0, 40.0, 280.0


@pytest.fixture(autouse=True)
def _a_forecast_process(monkeypatch):
    """An adjoint test earlier in the session leaves the earlier path selected for its process."""
    from arwen_global import turbo

    monkeypatch.setattr(turbo, "_EARLIER_PATH", False)


def _config(tmp_path, alpha):
    text = (config_root() / "arwen_global_jw06_t85_sl_si_steady.toml").read_text()
    out, section = [], ""
    put = {("[grid]", "truncation"): "21", ("[arwen_global]", "backend"): '"numpy"',
           ("[arwen_global]", "precision"): '"float64"', ("[diffusion]", "enabled"): "false",
           ("[time]", "dt_s"): "900.0", ("[semi_implicit]", "off_centring_weight"): str(alpha)}
    for line in text.split("\n"):
        if line.startswith("["):
            section = line.strip()
            out.append(line)
            out += [f"{k} = {v}" for (sec, k), v in put.items() if sec == section]
        elif (section, line.split("=")[0].strip()) not in put:
            out.append(line)
    path = tmp_path / "steady.toml"
    path.write_text("\n".join(out))
    return load_config(path)


def _angular_momentum_change_per_day(tmp_path, alpha, steps=6):
    config = _config(tmp_path, alpha)
    transform = runner.build_transform(config)
    lat = np.asarray(transform.grid.lat_rad)[:, None]
    state, _, provenance = baroclinic_wave_initial_state(config, transform)
    shape = np.asarray(transform.inverse(state.atmosphere.theta)).shape
    lnps = np.log(1e5) - (A * OMEGA * U0 + U0**2 / 2) * np.sin(lat) ** 2 / (R * T0) * np.ones(shape[1:])
    p = config.vertical.pressure(np.exp(lnps), transform.backend)["p_full"]
    project = lambda x: transform.project(transform.forward(x))
    vorticity, divergence = VorticityDivergenceOperator(transform).vordiv_from_wind(
        U0 * np.cos(lat) * np.ones(shape), np.zeros(shape))
    state.atmosphere = dataclasses.replace(
        state.atmosphere, vorticity=vorticity, divergence=divergence, theta=project(T0 * (1e5 / p) ** (R / CP)),
        log_surface_pressure=lnps_from_anomaly_coefficients(transform, project(lnps - LNPS_REFERENCE)))
    settings = runner._dynamics_settings(
        config, transform, bands=1, session=None, diffusion=runner.build_diffusion(config))
    settings["sponge_base_pa"] = 0.0
    model = MoistHybridModel(**settings, surface_geopotential=np.zeros(shape[1:]), physics=None,
                             initial_provenance=provenance)
    model.initialize_mass_target(state.atmosphere)
    if model.water_fixer:
        model.initialize_water_target(state)

    def momentum():
        g = model.grid_state(state.atmosphere)
        weight = np.asarray(transform.grid.quadrature_weights).reshape(-1, 1)
        return float((np.asarray(g["u"]) * np.asarray(g["dp"]) * weight * np.cos(lat)).sum())

    before = momentum()
    for _ in range(steps):
        result = model.step(state, 900.0)
        state = result[0] if isinstance(result, tuple) else result
    return (momentum() / before - 1.0) * 86400.0 / (900.0 * steps)


def test_an_off_centred_step_keeps_a_balanced_flow(tmp_path, monkeypatch):
    monkeypatch.delenv("ARWEN_GLOBAL_FIX_OFF_CENTRING", raising=False)
    assert abs(_angular_momentum_change_per_day(tmp_path, 0.55)) < 5e-5
    assert abs(_angular_momentum_change_per_day(tmp_path, 0.6)) < 1e-4


def test_the_old_weights_drag_it_by_the_derived_amount(tmp_path, monkeypatch):
    """(alpha - 1/2) dt w L_v, from the linear tendency the step itself formed."""
    from arwen_global.semilag import step as step_module

    monkeypatch.setenv("ARWEN_GLOBAL_FIX_OFF_CENTRING", "0")
    seen, stock = [], step_module.advective_tendencies

    def advective_tendencies(model, state, g, *args):
        out = stock(model, state, g, *args)
        lat = np.asarray(model.transform.grid.lat_rad)[:, None]
        weight = np.asarray(model.transform.grid.quadrature_weights)[:, None] * np.cos(lat) * np.asarray(g["dp"])
        turning = U0 * np.sin(lat) / A
        seen.append(float((turning * np.asarray(out["l_v"]) * weight).sum() / (np.asarray(g["u"]) * weight).sum()))
        return out

    monkeypatch.setattr(step_module, "advective_tendencies", advective_tendencies)
    measured = _angular_momentum_change_per_day(tmp_path, 0.55, steps=1)
    assert measured == pytest.approx(-0.05 * 900.0 * abs(seen[0]) * 86400.0, rel=5e-3)
    assert measured < -8e-4


def test_centred_weights_are_the_same_step_either_way(tmp_path, monkeypatch):
    monkeypatch.setenv("ARWEN_GLOBAL_FIX_OFF_CENTRING", "0")
    old = _angular_momentum_change_per_day(tmp_path, 0.5, steps=2)
    monkeypatch.setenv("ARWEN_GLOBAL_FIX_OFF_CENTRING", "1")
    assert _angular_momentum_change_per_day(tmp_path, 0.5, steps=2) == pytest.approx(old, abs=1e-9)
