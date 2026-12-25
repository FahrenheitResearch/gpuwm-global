"""The drag's terrain statistics over the column's own box (arwen_global.subgrid_terrain), against closed forms."""
import numpy as np
import pytest

from arwen_global import subgrid_terrain as st
from arwen_global.orographic_statics import parse_index

NX, NY, TILE, BORDER = 1440, 720, 240, 3  # a quarter-degree planet in WPS's tiles
RADIUS = 6371220.0


def _planet(root, height):
    """Write ``height(lat, lon)`` (m) as a WPS_GEOG terrain dataset."""
    lat = -90.0 + (np.arange(NY) + 0.5) / 4.0
    lon = (np.arange(NX) + 0.5) / 4.0
    field = np.rint(height(lat[:, None], lon[None, :]) * np.ones((NY, NX))).astype(">i2")
    padded = np.pad(np.pad(field, ((0, 0), (BORDER, BORDER)), mode="wrap"), ((BORDER, BORDER), (0, 0)), mode="edge")
    root.mkdir(parents=True)
    for y in range(0, NY, TILE):
        for x in range(0, NX, TILE):
            tile = padded[y:y + TILE + 2 * BORDER, x:x + TILE + 2 * BORDER]
            tile.tofile(root / f"{x + 1:05d}-{x + TILE:05d}.{y + 1:05d}-{y + TILE:05d}")
    (root / "index").write_text(
        "type = continuous\nsigned = yes\nprojection = regular_ll\ndx = 0.25\ndy = 0.25\nknown_x = 1.0\nknown_y = 1.0\n"
        f"known_lat = -89.875\nknown_lon = 0.125\nwordsize = 2\ntile_x = {TILE}\ntile_y = {TILE}\ntile_z = 1\n"
        f"tile_bdr={BORDER}\n")
    return st.GlobalTerrain(root, parse_index(root / "index"))


def _at(terrain, lat, lon, box_degrees):
    side = box_degrees * np.pi * RADIUS / 180.0
    planes = st.column_statistics(terrain, [lat], [lon], side, np.ones((1, 1), dtype=bool), RADIUS)
    return {name: float(value[0, 0]) for name, value in planes.items()}


def test_a_ridge_has_the_statistics_of_its_sine(tmp_path):
    """h = 1000 + 800 sin(4 lon): over whole waves the spread is 800 / sqrt(2) and E[x^4] / E[x^2]^2 is 3/2; nothing
    leans; and the box, not the 18 km cell, is what holds the ridge."""
    terrain = _planet(tmp_path / "topo", lambda lat, lon: 1000.0 + 800.0 * np.sin(np.radians(4.0 * lon)))
    got = _at(terrain, 0.0, 180.0, 90.0)
    assert got["VAR"] == pytest.approx(800.0 / np.sqrt(2.0), rel=1e-3)
    assert got["CON"] == pytest.approx(1.5, rel=2e-3)
    assert abs(got["OA2"]) < 0.02
    above = 0.5 - np.arcsin((1116.2 - 0.878 * got["VAR"] - 1000.0) / 800.0) / np.pi  # share of the sine over the critical height
    assert got["OL1"] == pytest.approx(above, abs=0.02)
    assert _at(terrain, 0.0, 180.0, 1.0)["VAR"] < 50.0


def test_the_high_ground_is_named_on_the_side_it_stands(tmp_path):
    """OA1 counts west against east, OA2 south against north, OA3 and OA4 the two diagonals."""
    west = _at(_planet(tmp_path / "w", lambda lat, lon: np.where(lon < 180.0, 2000.0, 100.0)), 0.0, 180.0, 10.0)
    south = _at(_planet(tmp_path / "s", lambda lat, lon: np.where(lat < 0.0, 2000.0, 100.0)), 0.0, 180.0, 10.0)
    corner = _at(_planet(tmp_path / "c", lambda lat, lon: np.where((lat < 0.0) & (lon < 180.0), 2000.0, 100.0)), 0.0, 180.0, 10.0)
    assert west["OA1"] > 0.9 and abs(west["OA2"]) < 0.1
    assert south["OA2"] > 0.9 and abs(south["OA1"]) < 0.1
    assert corner["OA3"] > 0.9 and abs(corner["OA4"]) < 0.15
    # The corner fills one of OL3's two squares and neither of OL4's.
    assert corner["OL3"] == pytest.approx(0.5, abs=0.06) and corner["OL4"] < 0.06


def test_the_box_keeps_its_area_near_the_pole_and_crosses_it(tmp_path):
    terrain = _planet(tmp_path / "p", lambda lat, lon: 1000.0 + 500.0 * np.sin(np.radians(12.0 * lat)))
    far, near = _at(terrain, 0.0, 10.0, 30.0), _at(terrain, 60.0, 10.0, 30.0)
    assert near["VAR"] == pytest.approx(far["VAR"], rel=2e-2)
    over = _at(terrain, 89.9, 200.0, 20.0)
    assert np.isfinite(list(over.values())).all() and over["VAR"] > 100.0


def test_columns_not_asked_for_hold_nothing(tmp_path):
    terrain = _planet(tmp_path / "n", lambda lat, lon: 1000.0 + 5.0 * (lon % 7.0))
    wanted = np.array([[True, False], [False, False]])
    planes = st.column_statistics(terrain, [10.0, 20.0], [30.0, 40.0], 4e5, wanted, RADIUS)
    assert planes["VAR"][0, 0] > 0.0 and np.count_nonzero(planes["VAR"]) == 1


def test_a_plain_run_keeps_the_ready_made_set_and_the_opt_in_its_own_cache(monkeypatch):
    from types import SimpleNamespace

    from arwen_global import orographic_statics as drag
    from arwen_global.statics import StaticsOptions

    grid = SimpleNamespace(truncation=255, nlat=384, nlon=768)
    options = StaticsOptions(cache_dir="cache")
    monkeypatch.delenv("ARWEN_GLOBAL_OWN_BOX_TERRAIN", raising=False)
    assert drag.dataset_in_use() == "orogwd_10m"
    plain = drag.cache_paths(options, grid)[0]
    assert plain.name.endswith("-orogwd_10m.npz")
    monkeypatch.setenv("ARWEN_GLOBAL_OWN_BOX_TERRAIN", "1")
    assert drag.dataset_in_use() == "topo_gmted2010_30s"
    assert drag.cache_paths(options, grid)[0].name == plain.name.replace("orogwd_10m", "orography-own-box")
    monkeypatch.setenv("ARWEN_GLOBAL_OWN_BOX_TERRAIN", "yes")
    with pytest.raises(ValueError, match="takes 1 or 0"):
        drag.dataset_in_use()
