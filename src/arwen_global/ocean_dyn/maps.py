"""Maps of an ocean-only run's state, drawn by gpuwm's Rust renderer
(``rw_wrfbatch``, in the gpuwm wheel) through its CF door, the same as
``gpuwm render --cf FILE.nc --variable NAME --cf-table TABLE.json``.

The fields are written as a CF NetCDF file on a regular latitude-longitude
grid at the ocean grid's own spacing (1/4 degree for the tripolar grid: each
map point takes the nearest wet ocean cell on the sphere), beside a products
table giving each field its title, units and colour scale.  No other
plotting library is used; without the renderer the maps are refused by name.

Six maps: sea-surface temperature, surface current speed, the fastest
current below 500 m in each column, sea level, and (with the mEVP ice)
sea-ice concentration and thickness.
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import numpy as np

PRODUCTS = {
    # to 38 C (the renderer takes ten edges), so a sea surface hotter than the open ocean's
    # warmest (about 32 C) shows on the map
    "SST": ("Sea-surface temperature", "degC", {"levels": [-2, 4, 10, 16, 22, 26, 29, 32, 35, 38]}),
    "SPEED": ("Surface current speed", "m s-1", {"levels": [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3]}),
    "DEEPSPEED": ("Fastest current below 500 m", "m s-1",
                  {"levels": [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 3]}),
    "SSH": ("Sea-surface height", "m", {"levels": [-1.5, -1.0, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1.0, 1.5]}),
    "ICECONC": ("Sea-ice concentration", "1", {"levels": [0.15, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]}),
    "ICETHICK": ("Sea-ice thickness", "m", {"levels": [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6]}),
    # the day's mean heat the SST restoring put into the sea (a restored run only): large where
    # the forcing's own flux is wrong
    "RESTOREFLUX": ("SST restoring heat flux into the sea, day mean", "W m-2",
                    {"levels": [-300, -150, -75, -30, -10, 10, 30, 75, 150, 300]}),
    # a coupled run's sea-surface temperature change since its start (``extra``, drawn only when given)
    "SSTCHANGE": ("Sea-surface temperature change since the start", "K",
                  {"levels": [-2.0, -1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0, 2.0]}),
}
STANDARD_NAMES = {"SST": ["sea_surface_temperature"], "ICECONC": ["sea_ice_area_fraction"],
                  "SSH": ["sea_surface_height_above_geoid"]}


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _xyz(lat, lon):
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


class _Regrid:
    """Nearest wet ocean cell for each point of a regular map grid."""

    def __init__(self, grid):
        from scipy.spatial import cKDTree

        lat2 = getattr(grid, "lat_t2", None)
        if lat2 is None:
            lat2, lon2 = np.meshgrid(grid.lat_t, grid.lon_t, indexing="ij")
        else:
            lon2 = grid.lon_t2
        tripolar = getattr(grid, "tripolar", False)
        step = 0.25 if tripolar else float(np.median(np.diff(grid.lon_t)))
        # a tripolar grid's own cell width: the map keeps its 0.25 degree points, and a point is ocean within
        # about half a diagonal of the GRID's cells (a 1 degree tripolar grid drawn with a 0.25 degree reach left holes
        # between its cell centres; at 1/4 degree the reach is what it was)
        reach_deg = max(1.5 * step, 0.75 * 360.0 / float(grid.nx)) if tripolar else 1.5 * step
        self.lat = np.arange(-90.0 + step / 2, 90.0, step)
        self.lon = np.arange(-180.0 + step / 2, 180.0, step)
        wet = np.asarray(grid.wet).ravel()
        self.idx = np.nonzero(wet)[0]
        tree = cKDTree(_xyz(lat2.ravel()[self.idx], lon2.ravel()[self.idx]))
        LA, LO = np.meshgrid(self.lat, self.lon, indexing="ij")
        dist, near = tree.query(_xyz(LA.ravel(), LO.ravel()))
        # a map point is ocean when its nearest wet cell is within about one cell
        self.ok = (dist < np.deg2rad(reach_deg)).reshape(LA.shape)
        self.near = self.idx[near].reshape(LA.shape)

    def __call__(self, field):
        f = np.asarray(field, dtype=np.float64).ravel()[self.near]
        return np.where(self.ok, f, np.nan)


_REGRIDS = {}


def _row(name, title, units, scale):
    row = {"names": [name], "standard_names": STANDARD_NAMES.get(name, []), "product": name.lower(),
           "title": title, "default_units": units, "display_units": units, "unit_factors": {units: 1.0}}
    row.update(scale)
    return row


def _write_cf(rg, fields, path: Path, valid: str):
    from gpuwm.io import nc_writer_bridge

    s = nc_writer_bridge.ClassicSchema()
    y, x, t = s.def_dim("lat", rg.lat.size), s.def_dim("lon", rg.lon.size), s.def_dim("time", 1)
    s.put_global_attr("Conventions", "CF-1.8")
    s.put_global_attr("source", "gpuwm-global dynamic ocean")
    tv = s.def_var("time", "f8", (t,))
    s.put_var_attr(tv, "standard_name", "time")
    s.put_var_attr(tv, "units", "seconds since " + valid.replace("T", " ").replace("Z", ""))
    la, lo = s.def_var("lat", "f4", (y,)), s.def_var("lon", "f4", (x,))
    for v, sn, u in ((la, "latitude", "degrees_north"), (lo, "longitude", "degrees_east")):
        s.put_var_attr(v, "standard_name", sn)
        s.put_var_attr(v, "units", u)
    ids = {}
    for name in fields:
        ids[name] = s.def_var(name, "f4", (t, y, x))
        s.put_var_attr(ids[name], "coordinates", "lat lon")
    path.parent.mkdir(parents=True, exist_ok=True)
    with s.create(path) as w:
        w.write_var(tv, np.zeros(1))
        w.write_var(la, rg.lat.astype(np.float32))
        w.write_var(lo, rg.lon.astype(np.float32))
        for name, a in fields.items():
            w.write_var(ids[name], np.ascontiguousarray(a[None].astype(np.float32)))
    return path


def state_maps(grid, state, ice_state, out, when: datetime, *, sst_note=None, extra=None) -> list:
    """The maps of one state.  ``sst_note`` (a restored run) goes into the SST map's
    title; ``extra`` adds 2-D fields on the ocean grid by product name (RESTOREFLUX)."""
    from gpuwm import rustwx

    exe = rustwx.find_renderer()
    if exe is None:
        raise SystemExit("maps are drawn by gpuwm's Rust renderer (rw_wrfbatch, in the gpuwm wheel), "
                         "and none was found in this environment; run without --maps")
    key = id(grid)
    if key not in _REGRIDS:
        _REGRIDS[key] = _Regrid(grid)
    rg = _REGRIDS[key]
    th = _host(state["theta"])
    u = _host(state["u"]).astype(np.float64)
    v = _host(state["v"]).astype(np.float64)
    spd = np.hypot(u, v)
    deep = np.where((grid.z_t_nom > 500.0)[:, None, None], spd, 0.0).max(axis=0)
    wet = np.asarray(grid.wet)
    fields = {"SST": np.where(wet, th[0], np.nan), "SPEED": np.where(wet, spd[0], np.nan),
              "DEEPSPEED": np.where(wet & (grid.H > 500.0), deep, np.nan),
              "SSH": np.where(wet, _host(state["eta"]), np.nan)}
    for name, f in (extra or {}).items():
        fields[name] = np.where(wet, np.asarray(f, dtype=np.float64), np.nan)
    if ice_state is not None:
        a = _host(ice_state["a_cat"]).sum(axis=0)
        vol = _host(ice_state["v_cat"]).sum(axis=0)
        on = wet & (a >= 0.15)
        fields["ICECONC"] = np.where(on, a, np.nan)
        fields["ICETHICK"] = np.where(on, vol / np.maximum(a, 1e-6), np.nan)
    fields = {k: rg(f) for k, f in fields.items()}
    fields = {k: f for k, f in fields.items() if np.isfinite(f).any()}
    valid = when.strftime("%Y-%m-%dT%H:%M:%SZ")
    out = Path(out)
    nc = _write_cf(rg, fields, out.with_suffix(".nc"), valid)
    out.mkdir(parents=True, exist_ok=True)
    titles = {n: PRODUCTS[n][0] for n in fields}
    if sst_note and "SST" in titles:
        titles["SST"] = f"{titles['SST']} ({sst_note})"
    rows = [_row(n, titles[n], PRODUCTS[n][1], PRODUCTS[n][2]) for n in fields]
    table = out / "cf-products.json"
    table.write_text(json.dumps(rows, indent=1) + "\n")
    pngs = []
    for row in rows:
        name = row["names"][0]
        dest = out / name.lower()
        rc = rustwx.run_cf_renderer(exe, nc, variable=name, out_dir=dest, valid=valid, table=table,
                             bounds=None, size=(1600, 900))
        if rc != 0:
            raise RuntimeError(f"gpuwm's renderer failed on {name} of {nc} (exit {rc})")
        pngs += sorted(dest.rglob("*.png"))
    return pngs


__all__ = ["PRODUCTS", "state_maps"]
