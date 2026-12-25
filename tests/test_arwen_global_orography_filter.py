"""The experimental spectral orography filter (``[initial]
orography_filter_half_degree``, arwen_global.spectral.orography_filter).

Held here: the factor's shape (degree 0 kept, one half at n0, monotone
falling, close to one far below n0); the config key (off by default, a
valid value parsed, a negative, non-finite or unresolved half degree
refused by name, the analytic modes refusing the key, the hash unchanged
while off and moved when on); and the analysis start's terrain step, whose
off path is the unfiltered ``inverse(forward(phi))`` bit for bit and whose
on path is the filtered one.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_only

from arwen_global.analysis_initial import (  # noqa: E402
    _global_regridder,
    analysis_initial_state,
)
from arwen_global.config import load_config  # noqa: E402
from arwen_global.constants import GRAVITY_M_S2  # noqa: E402
from arwen_global.runner import build_transform  # noqa: E402
from arwen_global.spectral.orography_filter import (  # noqa: E402
    filter_orography_coefficients,
    orography_filter_factor,
)
from arwen_global.spectral.transform import SphericalHarmonicTransform  # noqa: E402

from test_arwen_global_analysis_initial import (  # noqa: E402
    CONFIG, MAPPING, _synthetic_frame,
)

KEY = "orography_filter_half_degree"


# --- the factor ---------------------------------------------------------

@pytest.mark.parametrize("n0", [1, 5, 85, 400])
def test_factor_keeps_degree_zero_and_is_one_half_at_n0(n0):
    factor = orography_filter_factor(1023, n0)
    assert factor.shape == (1024,) and factor.dtype == np.float64
    assert factor[0] == 1.0
    assert factor[n0] == 0.5


def test_factor_falls_monotonically_and_is_one_far_below_n0():
    n0 = 200.0
    factor = orography_filter_factor(1023, n0)
    assert np.all(np.diff(factor) <= 0.0)
    # Strictly falling until it underflows to zero far above n0.
    positive = factor > 0.0
    assert np.all(np.diff(factor[positive]) < 0.0)
    # Close to one far below n0 (n = n0 / 10: 1 - 1e-4 or better) ...
    assert factor[20] > 1.0 - 1.0e-4
    assert factor[1] > 1.0 - 1.0e-8
    # ... and strongly damped above it.
    assert factor[400] < 1.0e-4
    assert 0.0 <= factor.min() and factor.max() == 1.0


def test_factor_matches_its_formula_at_a_fractional_half_degree():
    n0 = 42.5
    factor = orography_filter_factor(100, n0)
    n = np.arange(101, dtype=np.float64)
    expected = np.exp(-math.log(2.0) * (n * (n + 1.0) / (n0 * (n0 + 1.0))) ** 2)
    expected[0] = 1.0
    assert np.array_equal(factor, expected)
    assert factor[42] > 0.5 > factor[43]


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_factor_refuses_a_half_degree_that_is_not_finite_and_positive(bad):
    with pytest.raises(ValueError, match="finite and positive"):
        orography_filter_factor(21, bad)


# --- the coefficient step on a NumPy transform --------------------------

def _transform():
    return SphericalHarmonicTransform.create(
        truncation=21, dealias_factor=1.5, backend="numpy", precision="float64")


def _degree_power(coeff):
    return np.sum(np.abs(np.asarray(coeff)) ** 2, axis=1)


def test_off_returns_the_coefficients_untouched():
    transform = _transform()
    rng = np.random.default_rng(3)
    field = rng.standard_normal((transform.grid.nlat, transform.grid.nlon))
    coeff = transform.forward(field)
    kept = filter_orography_coefficients(coeff, transform, 0.0)
    assert kept is coeff
    assert np.array_equal(transform.inverse(kept), transform.inverse(coeff))


def test_on_damps_the_high_degrees_and_keeps_the_mean():
    transform = _transform()
    rng = np.random.default_rng(4)
    field = rng.standard_normal((transform.grid.nlat, transform.grid.nlon))
    coeff = transform.forward(field)
    n0 = 8.0
    filtered = filter_orography_coefficients(coeff, transform, n0)
    factor = orography_filter_factor(transform.truncation, n0)
    # Each degree's coefficients scale by its factor (the field is a
    # projection already, so project() moves nothing else).
    expected = transform.project(coeff * factor[:, None])
    assert np.allclose(filtered, expected, rtol=0.0, atol=1.0e-14)
    before, after = _degree_power(coeff), _degree_power(filtered)
    assert after[0] == pytest.approx(before[0], rel=1.0e-15)
    assert np.allclose(after, before * factor ** 2, rtol=1.0e-12, atol=1.0e-28)
    assert after[transform.truncation] < 1.0e-6 * before[transform.truncation]
    assert after[1] == pytest.approx(before[1], rel=1.0e-2)
    assert not np.array_equal(transform.inverse(filtered), transform.inverse(coeff))


# --- the config key -----------------------------------------------------

def _analysis_text(extra: str = "") -> str:
    """The smoke config as an analysis start (the analysis_initial gates'
    own construction), with ``extra`` added to ``[initial]``."""
    text = Path(CONFIG).read_text(encoding="utf-8")
    replaced = text.replace(
        "[initial]\n",
        "[initial]\nmode = \"analysis\"\n"
        "analysis_grib = \"unused.grib\"\n"
        f"analysis_mapping = \"{MAPPING}\"\n" + extra,
        1,
    )
    kept = []
    for line in replaced.splitlines():
        stripped = line.strip()
        if any(stripped.startswith(key) for key in (
            "surface_pressure_pa", "surface_temperature_k", "top_temperature_k",
            "qv_surface", "zonal_wind_m_s", "perturbation_amplitude",
            "zonal_wavenumber", "terrain_amplitude_m",
        )):
            continue
        kept.append(line)
    return "\n".join(kept) + "\n" + '[statics]\nsource = "synthetic"\n'


def _load(tmp_path, extra: str = "", name: str = "analysis.toml"):
    path = tmp_path / name
    path.write_text(_analysis_text(extra), encoding="utf-8")
    return load_config(path)


def test_the_key_is_off_by_default_and_off_keeps_the_hash(tmp_path):
    """Opt-in in 0.5.0: an analysis start that states nothing cuts as before."""
    absent = _load(tmp_path, name="absent.toml")
    assert absent.truncation == 3
    assert absent.orography_filter_half_degree == 0.0
    assert KEY not in absent.config_identity
    off = _load(tmp_path, f"{KEY} = 0.0\n", name="off.toml")
    assert absent.config_hash == off.config_hash


def test_stated_zero_is_off_and_leaves_the_identity(tmp_path):
    first = None
    for spelling in ("0.0", "0", "-0.0"):
        off = _load(tmp_path, f"{KEY} = {spelling}\n", name=f"off{spelling}.toml")
        assert off.orography_filter_half_degree == 0.0
        assert KEY not in off.config_identity
        first = first or off
        assert off.config_hash == first.config_hash


def test_the_default_leaves_a_tenth_at_the_truncation():
    from arwen_global.spectral.orography_filter import default_orography_half_degree

    for truncation in (1, 3, 21, 42, 63, 127, 255, 383, 533, 1023):
        n0 = default_orography_half_degree(truncation)
        assert 0.0 < n0 < truncation
        assert orography_filter_factor(truncation, n0)[-1] == pytest.approx(0.1, rel=1.0e-12)
    assert default_orography_half_degree(255) == pytest.approx(188.75, abs=0.01)
    with pytest.raises(ValueError, match="truncation"):
        default_orography_half_degree(0)


def test_the_t127_to_t383_native_days_filter_their_terrain_and_the_suite_days_do_not():
    """The filter was opt-in in 0.5.0; from 0.5.4 the T127, T255 and T383 native
    semi-Lagrangian days state the half degree that leaves a tenth of the amplitude at their truncation,
    because unfiltered they drew the ripple off Ecuador as rows of rain cells and closed 500 hPa contours over
    the northern Andes.  The experimental tempo_edmf days cut the GDAS terrain at the truncation as before."""
    from arwen_global.configs_dir import config_root
    from arwen_global.spectral.orography_filter import default_orography_half_degree

    for name, truncation in (("arwen_global_gdas_t127_native_sl_si_24h", 127),
                             ("arwen_global_gdas_t255_native_sl_si_24h", 255),
                             ("arwen_global_gdas_t255_native_sl_si_24h_dayone", 255),
                             ("arwen_global_gdas_t383_native_sl_si_24h", 383)):
        cfg = load_config(config_root() / f"{name}.toml")
        assert cfg.orography_filter_half_degree == round(default_orography_half_degree(truncation), 2), name
        assert cfg.orography_filter_drag_variance == (truncation != 127), name
    for name in ("arwen_global_gdas_t255_tempo_edmf_24h",
                 "arwen_global_gdas_t255_l127_tempo_edmf_24h"):
        cfg = load_config(config_root() / f"{name}.toml")
        assert cfg.orography_filter_half_degree == 0.0, name


def _mesa_frame(nlat=181, nlon=360):
    """The synthetic analysis on a 1 degree grid with a sharp-edged 3000 m
    plateau (5 x 10 degrees at the equator) for terrain: a step far finer than
    a T21 model resolves, the shape of the Andes against the Pacific."""
    frame = _synthetic_frame(nlat=nlat, nlon=nlon)
    lat = np.asarray(frame.latitude)[:, None] * np.ones((1, nlon))
    lon = np.asarray(frame.longitude)[None, :] * np.ones((nlat, 1))
    mesa = np.where((np.abs(lat) <= 5.0) & (np.abs(lon - 180.0) <= 2.5), 3000.0, 0.0)
    frame.fields["terrain_height"].values[...] = mesa
    frame.fields["surface_pressure"].values[...] = 101000.0 * np.exp(-mesa / 8000.0)
    return frame, mesa


def test_the_default_half_degree_takes_the_ringing_off_a_sharp_mountain(tmp_path):
    """The analysis start's own terrain step at T21 on the 1 degree mesa:
    far from the plateau (more than 30 degrees of great circle) the terrain
    of a run that states default_orography_half_degree(21) is within a tenth
    of the sharp cut's."""
    from arwen_global.spectral.orography_filter import default_orography_half_degree

    text = _analysis_text().replace("truncation = 3", "truncation = 21", 1)
    assert "truncation = 21" in text
    stated_off = text.replace("[initial]\n", f"[initial]\n{KEY} = 0.0\n", 1)
    stated_default = text.replace(
        "[initial]\n", f"[initial]\n{KEY} = {default_orography_half_degree(21)!r}\n", 1)
    (tmp_path / "default.toml").write_text(stated_default, encoding="utf-8")
    (tmp_path / "off.toml").write_text(stated_off, encoding="utf-8")
    default_cfg = load_config(tmp_path / "default.toml")
    off_cfg = load_config(tmp_path / "off.toml")
    transform = build_transform(default_cfg)
    frame, _mesa = _mesa_frame()
    _s, phi_default, _p = analysis_initial_state(default_cfg, transform, frame=frame)
    _s, phi_off, _p = analysis_initial_state(off_cfg, transform, frame=frame)
    b = transform.backend
    h_default = b.to_numpy(phi_default) / GRAVITY_M_S2
    h_off = b.to_numpy(phi_off) / GRAVITY_M_S2
    lat = np.deg2rad(np.asarray(transform.grid.latitude_deg))[:, None]
    lon = np.deg2rad(np.asarray(transform.grid.longitude_deg))[None, :]
    far = np.cos(lat) * np.cos(lon - np.pi) < math.cos(math.radians(30.0))
    off_ring = float(np.max(np.abs(h_off[far])))
    default_ring = float(np.max(np.abs(h_default[far])))
    assert off_ring > 20.0
    assert default_ring < 0.1 * off_ring


def test_the_shipped_smoke_config_hash_does_not_see_the_field():
    shipped = load_config(CONFIG)
    assert shipped.orography_filter_half_degree == 0.0
    assert KEY not in shipped.config_identity


@pytest.mark.parametrize("value, parsed", [("2.0", 2.0), ("3", 3.0), ("0.5", 0.5)])
def test_a_valid_half_degree_parses_and_joins_the_hash(tmp_path, value, parsed):
    off = _load(tmp_path, f"{KEY} = 0.0\n", name="off.toml")
    on = _load(tmp_path, f"{KEY} = {value}\n", name="on.toml")
    assert on.orography_filter_half_degree == parsed
    assert isinstance(on.orography_filter_half_degree, float)
    assert on.config_identity[KEY] == parsed
    assert on.config_hash != off.config_hash
    # Everything but the key is the unfiltered config's identity.
    rest = dict(on.config_identity)
    del rest[KEY]
    assert rest == off.config_identity


def test_two_half_degrees_hash_apart(tmp_path):
    one = _load(tmp_path, f"{KEY} = 2.0\n", name="a.toml")
    two = _load(tmp_path, f"{KEY} = 2.5\n", name="b.toml")
    assert one.config_hash != two.config_hash


@pytest.mark.parametrize("value, match", [
    ("-1.0", "0 < n0 <= truncation"),
    ("-0.5", "0 < n0 <= truncation"),
    ("3.5", "0 < n0 <= truncation"),
    ("4", "0 < n0 <= truncation"),
    ("nan", "must be finite"),
    ("inf", "must be finite"),
    ("-inf", "must be finite"),
    ("true", "must be a finite number"),
])
def test_an_unusable_half_degree_is_refused_by_name(tmp_path, value, match):
    with pytest.raises(ValueError, match=match) as raised:
        _load(tmp_path, f"{KEY} = {value}\n")
    assert KEY in str(raised.value)


def test_an_analytic_start_refuses_the_key(tmp_path):
    text = Path(CONFIG).read_text(encoding="utf-8").replace(
        "[initial]\n", f"[initial]\n{KEY} = 2.0\n", 1)
    path = tmp_path / "analytic.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=r"unknown keys in \[initial\]: " + KEY):
        load_config(path)


# --- the analysis start's terrain step ----------------------------------

def _unfiltered_phi_model(frame, transform):
    """The shipped terrain step, written out: the regridded analysis
    geopotential through forward and inverse, nothing between."""
    regrid = _global_regridder(frame.latitude, frame.longitude, transform.grid)
    phi_src = GRAVITY_M_S2 * regrid(frame.fields["terrain_height"].values)
    return phi_src, transform.backend.to_numpy(
        transform.inverse(transform.forward(phi_src)))


def test_off_is_the_unfiltered_terrain_step_bit_for_bit(tmp_path):
    cfg = _load(tmp_path, f"{KEY} = 0.0\n")
    transform = build_transform(cfg)
    frame = _synthetic_frame(terrain_zonal_wavenumber=2)
    _state, phi_model, provenance = analysis_initial_state(cfg, transform, frame=frame)
    _phi_src, expected = _unfiltered_phi_model(frame, transform)
    b = transform.backend
    assert np.array_equal(
        b.to_numpy(phi_model), b.to_numpy(b.asarray(expected, dtype=b.float_dtype)))
    assert "orography_filter" not in provenance


def test_on_filters_the_terrain_the_surface_pressure_moves_onto(tmp_path):
    off_cfg = _load(tmp_path, f"{KEY} = 0.0\n", name="off.toml")
    on_cfg = _load(tmp_path, f"{KEY} = 1.0\n", name="on.toml")
    transform = build_transform(on_cfg)
    frame = _synthetic_frame(terrain_zonal_wavenumber=2)
    off_state, phi_off, _p = analysis_initial_state(off_cfg, transform, frame=frame)
    on_state, phi_on, provenance = analysis_initial_state(on_cfg, transform, frame=frame)
    b = transform.backend
    phi_src, _unfiltered = _unfiltered_phi_model(frame, transform)
    expected = b.to_numpy(transform.inverse(
        filter_orography_coefficients(transform.forward(phi_src), transform, 1.0)))
    assert np.allclose(b.to_numpy(phi_on), expected, rtol=0.0, atol=1.0e-9)
    assert not np.allclose(b.to_numpy(phi_on), b.to_numpy(phi_off))
    # Degree 0 is kept: the global-mean terrain is unchanged.
    mean_on = transform.backend.to_numpy(transform.forward(b.to_numpy(phi_on)))[0, 0]
    mean_off = transform.backend.to_numpy(transform.forward(b.to_numpy(phi_off)))[0, 0]
    assert mean_on == pytest.approx(mean_off, rel=1.0e-12)
    # The surface pressure moved onto the filtered terrain, not the other.
    ps_on = b.to_numpy(on_state.atmosphere.log_surface_pressure)
    ps_off = b.to_numpy(off_state.atmosphere.log_surface_pressure)
    assert not np.array_equal(ps_on, ps_off)
    assert provenance["orography_filter"]["half_degree"] == 1.0
