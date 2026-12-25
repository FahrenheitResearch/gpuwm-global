"""The top absorber's ln p ramp, the default since 0.5.0 (a defect fix), on a host with no card.

THE BREAKAGE THESE PREVENT.  The eddy absorber's rate ramped linearly in pressure from 50 hPa, which
puts nearly the whole 15-minute lid rate on every ring a scale height or more above its base: on the
default T255 day the stratosphere's planetary waves were relaxed into a zonal jet (wind RMSE 11.5 to
13.0 m/s at 2 to 10 hPa at +24 h against persistence's 4.9 to 6.2; CHANGELOG 0.5.0, Fixed).  These
hold the default to the ln p ramp from 5 hPa, the old ramp to its 0.4.0 profile and hash, and the
adjoint to the forecast's own ramp.  All of them fail on the tree before the fix (05f6980).
"""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from arwen_global.config import load_config
from arwen_global.configs_dir import config_root
from conftest import as_0_5_3_text

DAY = "arwen_global_gdas_t255_native_sl_si_24h"
PINNED = json.loads((Path(__file__).parent / "data" / "config_hashes_0_4_0.json").read_text(encoding="utf-8"))

#: The 40-level default stack's ring-mean lid and a column of full-level pressures, Pa.
LID_PA = 100.0
COLUMN_PA = np.array([120.0, 170.0, 240.0, 330.0, 460.0, 640.0, 900.0, 1500.0, 3000.0, 5000.0, 8000.0])


def _with_sponge(tmp_path, block):
    path = tmp_path / f"{DAY}.toml"
    path.write_text(as_0_5_3_text((config_root() / f"{DAY}.toml").read_text(encoding="utf-8")) + "\n[sponge]\n" + block,
                    encoding="utf-8")
    return path


def test_a_config_with_no_absorber_runs_the_ln_p_ramp_from_5_hpa():
    cfg = load_config(config_root() / f"{DAY}.toml")
    assert cfg.sponge_absorber_ramp == "log_pressure"
    assert cfg.sponge_base_pa == 500.0
    assert cfg.config_identity["sponge_absorber_ramp"] == "log_pressure"
    assert cfg.config_hash != PINNED["config_hash"][DAY]


def test_the_pressure_ramp_by_name_hashes_as_0_4_0(tmp_path):
    old = load_config(_with_sponge(tmp_path, 'absorber_ramp = "pressure"\n'))
    assert old.sponge_absorber_ramp == "pressure" and old.sponge_base_pa == 5000.0
    assert "sponge_absorber_ramp" not in old.config_identity
    assert old.config_hash == PINNED["config_hash"][DAY]


def _rate_profile(ramp_kind, base_pa, tau_s=900.0, dt_s=300.0):
    """The per-ring rate the forecast's _top_sponge applies to a pure eddy on COLUMN_PA (1/s)."""
    from arwen_global.dynamics import MoistHybridModel

    nlev, nlon = COLUMN_PA.size, 8
    model = SimpleNamespace(
        sponge_base_pa=base_pa, sponge_lid_relaxation_time_s=tau_s, sponge_absorber_ramp=ramp_kind,
        sponge_mean_drag_base_pa=0.0, sponge_mean_drag_time_s=432_000.0,
        transform=SimpleNamespace(backend=SimpleNamespace(xp=np)))
    p_full = np.repeat(COLUMN_PA[:, None, None], nlon, axis=2)
    p_half = np.full((nlev + 1, 1, nlon), LID_PA)
    eddy = np.cos(np.linspace(0.0, 2.0 * np.pi, nlon, endpoint=False))[None, None, :] * np.ones((nlev, 1, 1))
    u, _ = MoistHybridModel._top_sponge(model, eddy, eddy.copy(), p_full, p_half, dt_s)
    with np.errstate(divide="ignore"):
        rate = -np.log(u[:, 0, 0] / eddy[:, 0, 0]) / dt_s
    return np.where(COLUMN_PA < base_pa, rate, 0.0)


def test_the_ln_p_ramp_rate_on_a_known_column():
    rate = _rate_profile("log_pressure", 500.0)
    x = np.clip(np.log(COLUMN_PA / LID_PA) / math.log(500.0 / LID_PA), 0.0, 1.0)
    want = np.where(COLUMN_PA < 500.0, np.cos(0.5 * math.pi * x) ** 2 / 900.0, 0.0)
    assert np.allclose(rate, want, rtol=1e-9, atol=1e-15)
    # Half the lid rate where the ln p span is half done, sqrt(100 * 500) = 223.6 Pa.
    assert math.cos(0.25 * math.pi) ** 2 == pytest.approx(0.5)


def test_the_pressure_ramp_keeps_its_0_4_0_profile():
    rate = _rate_profile("pressure", 5000.0)
    x = np.clip((COLUMN_PA - LID_PA) / (5000.0 - LID_PA), 0.0, 1.0)
    want = np.where(COLUMN_PA < 5000.0, np.cos(0.5 * math.pi * x) ** 2 / 900.0, 0.0)
    assert np.allclose(rate, want, rtol=1e-9, atol=1e-15)
    # The defect, in numbers: at 10 hPa, 1.6 scale heights above the 50 hPa base, the pressure ramp puts
    # 0.92 of the lid rate on the ring, where the ln p ramp from the same base puts 0.36.
    p = 1000.0
    assert math.cos(0.5 * math.pi * (p - LID_PA) / (5000.0 - LID_PA)) ** 2 == pytest.approx(0.919, abs=0.001)
    assert math.cos(0.5 * math.pi * math.log(p / LID_PA) / math.log(50.0)) ** 2 == pytest.approx(0.363, abs=0.001)


def test_the_adjoint_ramps_with_the_forecasts_own_function():
    """The forecast and both adjoint steps call dynamics.absorber_ramp: one copy, so the adjoint cannot
    differentiate another absorber than the one the forecast runs (the numbers on a card:
    tests/test_arwen_global_top_absorber_gpu.py)."""
    from arwen_global import dynamics

    source = inspect.getsource(dynamics.MoistHybridModel._top_sponge)
    assert "absorber_ramp(" in source
    assert "xp.log(ring_p / ring_lid)" not in source


def test_both_adjoint_steps_call_the_forecasts_ramp_and_carry_no_copy():
    import arwen_global

    root = Path(arwen_global.__file__).resolve().parent / "ad" / "ops"
    step = (root / "absorber_ad.py").read_text(encoding="utf-8")
    assert "from arwen_global.dynamics import absorber_ramp" in step
    assert step.count("absorber_ramp(") == 1
    assert "log=v_log, maximum=v_maximum, clip=v_clip, const=dtype" in step
    for name in ("physics_half_ad.py", "tempo_edmf_step_ad.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert "from .absorber_ad import absorber_step as _absorber_step" in text, name
        assert text.count("_absorber_step(") == 1, name
        assert "absorber_ramp(" not in text, name
        assert "v_maximum(dtype(model.sponge_base_pa) - ring_lid" not in text, name
        assert "removed_ke" not in text, name


def test_the_shared_ramp_on_plain_arrays_is_the_formula():
    from arwen_global.dynamics import absorber_ramp

    p, lid = COLUMN_PA[:, None], np.array([[LID_PA]])
    got = absorber_ramp(p, lid, 500.0, "log_pressure", log=np.log, maximum=np.maximum, clip=np.clip)
    assert np.allclose(got[:, 0], np.clip(np.log(COLUMN_PA / LID_PA) / math.log(5.0), 0.0, 1.0), rtol=1e-12)
    old = absorber_ramp(p, lid, 5000.0, "pressure", log=np.log, maximum=np.maximum, clip=np.clip)
    assert np.allclose(old[:, 0], np.clip((COLUMN_PA - LID_PA) / 4900.0, 0.0, 1.0), rtol=1e-12)
