"""Two experimental [initial] keys around the model terrain (0.5.0, off by default):

``terrain_sampling = "area_mean"`` hands the transform the cell area mean of the
analysis terrain instead of its bilinear sample, and ``orography_filter_drag_variance
= true`` adds the terrain the model does not resolve to the orographic drag's VAR.
Held here: both keys out of the identity at their defaults and in it when set, bad
values refused by name, the area mean itself, the terrain step reading it, and the
VAR update.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_only

from arwen_global.analysis_initial import analysis_initial_state  # noqa: E402
from arwen_global.config import load_config  # noqa: E402
from arwen_global.constants import GRAVITY_M_S2  # noqa: E402
from arwen_global.runner import add_unresolved_terrain_variance, build_transform  # noqa: E402
from arwen_global.spectral.transform import SphericalHarmonicTransform  # noqa: E402
from arwen_global.terrain_area_mean import area_mean  # noqa: E402

from test_arwen_global_analysis_initial import _synthetic_frame  # noqa: E402
from test_arwen_global_orography_filter import _analysis_text  # noqa: E402


def _load(tmp_path, extra="", name="c.toml"):
    path = tmp_path / name
    path.write_text(_analysis_text(extra), encoding="utf-8")
    return load_config(path)


def test_both_keys_are_off_by_default_and_out_of_the_identity(tmp_path):
    cfg = _load(tmp_path)
    assert cfg.terrain_sampling == "bilinear"
    assert cfg.orography_filter_drag_variance is False
    assert "terrain_sampling" not in cfg.config_identity
    assert "orography_filter_drag_variance" not in cfg.config_identity
    stated = _load(tmp_path, 'terrain_sampling = "bilinear"\norography_filter_drag_variance = false\n', "s.toml")
    assert stated.config_hash == cfg.config_hash


def test_set_keys_join_the_identity(tmp_path):
    base = _load(tmp_path)
    area = _load(tmp_path, 'terrain_sampling = "area_mean"\n', "a.toml")
    drag = _load(tmp_path, "orography_filter_drag_variance = true\n", "d.toml")
    assert area.config_identity["terrain_sampling"] == "area_mean"
    assert drag.config_identity["orography_filter_drag_variance"] is True
    assert len({base.config_hash, area.config_hash, drag.config_hash}) == 3


@pytest.mark.parametrize("line, match", [
    ('terrain_sampling = "nearest"\n', "terrain_sampling"),
    ("orography_filter_drag_variance = 1\n", "orography_filter_drag_variance"),
])
def test_bad_values_are_refused_by_name(tmp_path, line, match):
    with pytest.raises(ValueError, match=match):
        _load(tmp_path, line)


def test_the_area_mean_is_the_weighted_mean_of_the_points_in_each_cell():
    tr = SphericalHarmonicTransform.create(truncation=21, dealias_factor=1.5, backend="numpy", precision="float64")
    lat = np.linspace(90.0, -90.0, 181)
    lon = np.arange(360) * 1.0 + 0.37  # no source point on a cell edge
    rng = np.random.default_rng(5)
    field = rng.standard_normal((lat.size, lon.size))
    mean = area_mean(field, lat, lon, tr.grid, np.zeros((tr.grid.nlat, tr.grid.nlon)))
    # A constant field comes back exactly, and the field's area-weighted mean is kept.
    const = area_mean(np.full_like(field, 7.0), lat, lon, tr.grid, np.zeros((tr.grid.nlat, tr.grid.nlon)))
    assert np.allclose(const, 7.0)
    # One cell checked by hand: the points whose centres fall in it.
    glat = np.asarray(tr.grid.latitude_deg); glon = np.asarray(tr.grid.longitude_deg)
    order = np.argsort(glat); s = glat[order]
    edges = np.concatenate(([-90.0], 0.5 * (s[1:] + s[:-1]), [90.0]))
    j = int(np.argmin(np.abs(glat - 10.0))); k = 5
    rank = int(np.nonzero(order == j)[0][0])
    rows = (lat >= edges[rank]) & (lat < edges[rank + 1])
    step = glon[1] - glon[0]
    cols = np.abs(((lon - glon[k] + 180.0) % 360.0) - 180.0) < 0.5 * step
    w = np.cos(np.deg2rad(lat[rows]))[:, None] * np.ones((1, int(cols.sum())))
    want = float(np.sum(field[np.ix_(rows, cols)] * w) / np.sum(w))
    assert mean[j, k] == pytest.approx(want, rel=1e-12)


def test_the_terrain_step_transforms_the_area_mean(tmp_path):
    bil = _load(tmp_path, "orography_filter_half_degree = 0.0\n", "b.toml")
    area = _load(tmp_path, 'orography_filter_half_degree = 0.0\nterrain_sampling = "area_mean"\n', "a.toml")
    transform = build_transform(bil)
    frame = _synthetic_frame(terrain_zonal_wavenumber=2)
    _s, phi_b, prov_b = analysis_initial_state(bil, transform, frame=frame)
    _s, phi_a, prov_a = analysis_initial_state(area, transform, frame=frame)
    b = transform.backend
    want = area_mean(np.asarray(frame.fields["terrain_height"].values), frame.latitude, frame.longitude,
                     transform.grid, np.zeros((transform.grid.nlat, transform.grid.nlon)))
    expected = b.to_numpy(transform.inverse(transform.forward(GRAVITY_M_S2 * want)))
    assert np.allclose(b.to_numpy(phi_a), expected, rtol=0.0, atol=1e-6)
    assert not np.allclose(b.to_numpy(phi_a), b.to_numpy(phi_b))
    assert "terrain_sampling" in prov_a and "terrain_sampling" not in prov_b


def test_the_drag_variance_adds_in_quadrature_on_land_only():
    var = np.array([[0.0, 100.0], [300.0, 0.0]], dtype=np.float32)
    stats = SimpleNamespace(planes={"VAR": var.copy()}, _bands={"x": 1}, identity={"self_sha256": "a"})
    physics = SimpleNamespace(adapter=SimpleNamespace(orographic_statistics=stats))
    provenance = {}
    add_unresolved_terrain_variance(physics, np.array([[4.0e4, 7.5e4], [4.0e4, 9.0e4]]), provenance)
    got = stats.planes["VAR"]
    assert got[0, 0] == 0.0 and got[1, 1] == 0.0
    assert got[0, 1] == pytest.approx(np.sqrt(100.0 ** 2 + 7.5e4), rel=1e-6)
    assert got[1, 0] == pytest.approx(np.sqrt(300.0 ** 2 + 4.0e4), rel=1e-6)
    assert stats._bands == {}
    assert "var_with_unresolved_terrain_sha256" in stats.identity
    assert provenance["orography_filter_drag_variance"]["var_max_after_m"] == pytest.approx(got.max())


def test_the_drag_variance_without_a_drag_is_refused():
    with pytest.raises(ValueError, match="orographic drag"):
        add_unresolved_terrain_variance(SimpleNamespace(adapter=None), np.zeros((1, 1)), {})
