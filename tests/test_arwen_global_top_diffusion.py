"""The scale-selective top diffusion ([diffusion] top_*), opt-in and off by default, on a host with no card.

What it is for.  Between the eddy absorber's base and the stratopause the only scale-selective sink is the
order-16 drain (on the T255 L127 days: e-folding 5.7 h at n = 230, 1.4 h at n = 240).  The top diffusion adds a
third term of the drain's form, weighted level by level with the absorber's ln p ramp, so the degrees next to the
truncation are drained near the lid while the planetary waves the absorber leaves alone stay untouched.  Measured
on the T255 L127 tempo_edmf day (base 10 hPa, order 16, 72 s at the lid): the top-decile band at 0.1-1 hPa holds
3-5 times less energy, the +24 h scores against the GDAS analysis move by at most 0.02, and no shipped day sets it.
These hold the operator to its definition (exactly the drain where its weight is zero, the surface field untouched,
its own transpose for the adjoint), its keys to all-or-none, and every shipped config to carrying none of it.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_only

from arwen_global.config import load_config  # noqa: E402
from arwen_global.configs_dir import config_root  # noqa: E402
from arwen_global.runner import build_diffusion, top_diffusion_weights  # noqa: E402
from arwen_global.spectral.diffusion import ExponentialHyperdiffusion  # noqa: E402
from arwen_global.spectral.transform import SphericalHarmonicTransform  # noqa: E402

#: The measured arm (CHANGELOG 0.5.0, docs/arwen-global-l127.md).
TOP_BASE_PA, TOP_ORDER, TOP_EFOLD_S = 1000.0, 16, 72.0
#: Level 10 of gfs_l127 (0.63 hPa), where the wire fired.
TRIP_LEVEL = 10


def _with_diffusion(tmp_path, name, lines):
    text = (config_root() / f"{name}.toml").read_text(encoding="utf-8")
    text = text.replace("[diffusion]\n", "[diffusion]\n" + lines, 1)
    path = tmp_path / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_named_on_the_127_level_day_it_drains_the_top_decile_under_the_absorber(tmp_path):
    name = "arwen_global_gdas_t255_l127_tempo_edmf_24h"
    cfg = load_config(_with_diffusion(tmp_path, name, (
        f"top_base_pa = {TOP_BASE_PA}\ntop_order = {TOP_ORDER}\n"
        f"top_e_folding_time_s_at_truncation = {TOP_EFOLD_S}\n")))
    assert (cfg.diffusion_top_base_pa, cfg.diffusion_top_order, cfg.diffusion_top_efold_s) == (
        TOP_BASE_PA, TOP_ORDER, TOP_EFOLD_S)
    diffusion = build_diffusion(cfg)
    assert diffusion.top_on and len(diffusion.top_level_weights) == cfg.vertical.nlev == 127
    transform = SphericalHarmonicTransform.create(cfg.truncation, dealias_factor=cfg.dealias_factor)
    level = np.asarray(diffusion.level_factors(transform, cfg.dt_s))
    drain = np.asarray(diffusion.factors(transform, cfg.dt_s))
    assert drain[240] > 0.9
    assert level[TRIP_LEVEL, 240] < 0.85
    # Scale-selective: the planetary and synoptic waves keep what the drain alone leaves them.
    half = cfg.truncation // 2
    assert np.max(np.abs(level[:, :half] - drain[None, :half])) < 1.0e-6
    # Below the base the level is the drain alone.
    assert np.array_equal(level[-1], drain)
    assert "diffusion_top_base_pa" in cfg.config_identity


def test_no_shipped_config_sets_it_and_none_carries_it_in_its_identity():
    """Off, the three keys leave the identity, so every config hash written before they existed is unchanged
    (measured at 6200dae: all 67 shipped run configs hash as at 74f90fa)."""
    loaded = 0
    for path in sorted(config_root().glob("*.toml")):
        try:
            cfg = load_config(path)
        except Exception:  # noqa: BLE001 - the shipped files that are not run configs
            continue
        loaded += 1
        assert cfg.diffusion_top_base_pa == 0.0, path.stem
        assert not any(key.startswith("diffusion_top_") for key in cfg.config_identity), path.stem
        if cfg.diffusion_enabled and cfg.diffusion_closure == "hyperdiffusion":
            assert not build_diffusion(cfg).top_on, path.stem
    assert loaded >= 60


def test_the_weights_are_the_absorbers_ln_p_ramp_from_the_base_to_the_lid():
    cfg = load_config(config_root() / "arwen_global_gdas_t255_l127_24h.toml")
    w = np.asarray(top_diffusion_weights(cfg.vertical, 1000.0))
    a = np.asarray(cfg.vertical.a_half_pa)
    b = np.asarray(cfg.vertical.b_half)
    p_half = a + b * 101_325.0
    p_full = np.sqrt(p_half[:-1] * p_half[1:])
    lid = p_half[0]
    inside = p_full < 1000.0
    expected = np.where(inside, np.cos(0.5 * math.pi * np.log(p_full / lid) / math.log(1000.0 / lid)) ** 2, 0.0)
    assert np.allclose(w, expected, rtol=0, atol=1e-12)
    assert w[0] > 0.99 and np.all(np.diff(w) <= 0.0) and np.all(w[~inside] == 0.0)
    assert 0.3 < w[TRIP_LEVEL] < 0.4
    with pytest.raises(ValueError, match="not below the model lid"):
        top_diffusion_weights(cfg.vertical, 0.5)


def test_the_operator_is_the_drain_where_its_weight_is_zero_and_leaves_the_surface_field():
    t = SphericalHarmonicTransform.create(21)
    drain = ExponentialHyperdiffusion(order=16, e_folding_time_s_at_truncation=720.0)
    top = ExponentialHyperdiffusion(order=16, e_folding_time_s_at_truncation=720.0, top_order=16,
                                    top_e_folding_time_s_at_truncation=72.0, top_level_weights=(1.0, 0.5, 0.0))
    rng = np.random.default_rng(3)
    c = t.project(rng.standard_normal((3, 22, 22)) + 1j * rng.standard_normal((3, 22, 22)))
    a, b = drain.apply(c, t, 300.0, strength=1.5), top.apply(c, t, 300.0, strength=1.5)
    assert np.array_equal(a[2], b[2])
    assert np.allclose(np.abs(b[0, 21] / c[0, 21])[np.abs(c[0, 21]) > 0],
                       math.exp(-1.5 * (300.0 / 720.0 + 300.0 / 72.0)), rtol=1e-12)
    assert np.allclose(np.abs(b[1, 21] / c[1, 21])[np.abs(c[1, 21]) > 0],
                       math.exp(-1.5 * (300.0 / 720.0 + 0.5 * 300.0 / 72.0)), rtol=1e-12)
    surface = c[0]
    assert np.array_equal(drain.apply(surface, t, 300.0), top.apply(surface, t, 300.0))
    # Degrees 0 and 1 are preserved as by the drain.
    assert np.array_equal(b[:, :2], c[:, :2])
    with pytest.raises(ValueError, match="level weights"):
        top.apply(c[:2], t, 300.0)


def test_the_adjoint_reads_the_same_operator_and_it_is_its_own_transpose():
    from arwen_global.ad.ops import spectral_ad as sad

    t = SphericalHarmonicTransform.create(21)
    top = ExponentialHyperdiffusion(order=16, e_folding_time_s_at_truncation=720.0, top_order=16,
                                    top_e_folding_time_s_at_truncation=72.0, top_level_weights=(1.0, 0.5, 0.0))
    rng = np.random.default_rng(5)
    x = t.project(rng.standard_normal((3, 22, 22)) + 1j * rng.standard_normal((3, 22, 22)))
    y = t.project(rng.standard_normal((3, 22, 22)) + 1j * rng.standard_normal((3, 22, 22)))
    lhs = np.vdot(y, top.apply(x, t, 300.0)).real
    rhs = np.vdot(sad.diffusion_adj(top, y, t, 300.0), x).real
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), 1.0)


@pytest.mark.parametrize("lines, words", [
    ("top_base_pa = 1000.0\n", "go together"),
    ("top_base_pa = 1000.0\ntop_order = 0\ntop_e_folding_time_s_at_truncation = 72.0\n", "top_order >= 1"),
    ("top_base_pa = -1.0\ntop_order = 16\ntop_e_folding_time_s_at_truncation = 72.0\n", "must be"),
])
def test_a_partial_or_impossible_top_diffusion_is_refused(tmp_path, lines, words):
    with pytest.raises(ValueError, match=words):
        load_config(_with_diffusion(tmp_path, "arwen_global_gdas_t255_native_sl_si_24h", lines))


def test_a_40_level_day_takes_the_top_diffusion_by_name_and_hashes_apart(tmp_path):
    name = "arwen_global_gdas_t255_native_sl_si_24h"
    plain = load_config(config_root() / f"{name}.toml")
    named = load_config(_with_diffusion(
        tmp_path, name, "top_base_pa = 500.0\ntop_order = 16\ntop_e_folding_time_s_at_truncation = 72.0\n"))
    assert named.config_hash != plain.config_hash
    assert build_diffusion(named).top_on and not build_diffusion(plain).top_on
