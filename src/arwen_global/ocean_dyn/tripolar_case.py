"""A real start and the ocean-only forcing on a tripolar grid (the opt-in
GFSv17-class configuration; experimental, off by default).

The sources are the stage-1 grid's (NOAA GODAS pentads, WOA23 1991-2020),
interpolated bilinearly to each cell's own latitude and longitude:

* temperature and salinity: GODAS (the time-weighted pentads) where GODAS
  has water at the cell's depth, and below a column's deepest GODAS water
  that water plus WOA23 annual's change with depth, as on the stage-1 grid
  (init.compose_start); WOA23's month of the valid time north and south of
  GODAS's rows (about 74.5S to 64.5N: the Arctic) to that file's deepest
  level, WOA23 annual below it; WOA23 temperature taken from in-situ to
  potential; clamped at -1.9 C as on the stage-1 grid.
* velocity: at rest.  The stage-1 start keeps GODAS's baroclinic velocity on
  its latitude-longitude faces; on the bipolar cap the faces are rotated, and
  that start is not written here (stated in the provenance).
* free surface: GODAS SSHG less its wet-area mean, carried on from GODAS's
  edge rows over the wet cells beyond them (creep fill).
* targets: WOA23 monthly surface salinity for the SSS restoring; no sponge
  (the grid reaches 90N, there is no 65N wall).
* forcing (``gpuwm-global ocean run``): GODAS THFLX, UFLX/VFLX (rotated onto
  the grid's axes), SLTFL where GODAS has rows; none outside them.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path

import numpy as np

from .grid import GRAVITY, RHO0, sha256_of, write_npz
from .init import (COVER, SCHEMA, START_RULE, _interp_depth, _sea_groups, _woa, bracket, compose_start,
                   creep_fill, fill_through_water_many, masked_to_points, sea_to_points,
                   woa_potential_temperature)

#: a WOA23 or GODAS field is "covering" a cell between its first and last row
_LAT_PAD = 1.0e-9

#: threads for the planes of a 3-D interpolation
_THREADS = max(1, min(8, os.cpu_count() or 1))


def interp_points(field, src_lat, src_lon, lat2, lon2, *, clamp_lat=False):
    """Bilinear interpolation of ``field`` (..., nlat, nlon; finite) to the
    points (lat2, lon2) (ny, nx), longitude periodic.  Points outside the
    source's latitudes are NaN, or take the edge row with ``clamp_lat``."""
    lat = np.asarray(src_lat, dtype=np.float64)
    lon = np.asarray(src_lon, dtype=np.float64) % 360.0
    oi = np.argsort(lat)
    oj = np.argsort(lon)
    f = np.asarray(field, dtype=np.float64)[..., oi, :][..., oj]
    lat, lon = lat[oi], lon[oj]
    lonp = np.concatenate([lon[-1:] - 360.0, lon, lon[:1] + 360.0])
    fp = np.concatenate([f[..., -1:], f, f[..., :1]], axis=-1)
    x = np.mod(np.asarray(lon2, dtype=np.float64), 360.0)
    ix = np.clip(np.searchsorted(lonp, x, side="right") - 1, 0, lonp.size - 2)
    wx = (x - lonp[ix]) / (lonp[ix + 1] - lonp[ix])
    y = np.asarray(lat2, dtype=np.float64)
    inside = (y >= lat[0] - _LAT_PAD) & (y <= lat[-1] + _LAT_PAD)
    yc = np.clip(y, lat[0], lat[-1])
    iy = np.clip(np.searchsorted(lat, yc, side="right") - 1, 0, lat.size - 2)
    wy = np.clip((yc - lat[iy]) / (lat[iy + 1] - lat[iy]), 0.0, 1.0)
    # one plane at a time, the four corners taken by flat index: the same sums as the
    # whole array's, without its (levels, ny, nx) temporaries
    npx = fp.shape[-1]
    c00 = iy * npx + ix
    c01, c10, c11 = c00 + 1, c00 + npx, c00 + npx + 1
    wy1, wx1 = 1.0 - wy, 1.0 - wx
    lead = fp.shape[:-2]
    planes = fp.reshape((-1, fp.shape[-2] * npx))
    out = np.empty((planes.shape[0],) + np.shape(lat2), dtype=planes.dtype)

    def plane(k):
        p = planes[k]
        o = wy1 * (wx1 * p[c00] + wx * p[c01]) + wy * (wx1 * p[c10] + wx * p[c11])
        out[k] = o if clamp_lat else np.where(inside, o, np.nan)

    if planes.shape[0] == 1:
        plane(0)
    else:  # the planes are independent; NumPy releases the GIL in each
        with ThreadPoolExecutor(max_workers=min(_THREADS, planes.shape[0])) as pool:
            list(pool.map(plane, range(planes.shape[0])))
    return out.reshape(lead + np.shape(lat2))


def creep_fill_folded(field, valid, max_iter=20000, smooth_iter=2000):
    """``creep_fill`` on a tripolar grid: periodic in x and joined across the north fold
    (row ny-1, column i neighbours row ny-1, column nx-1-i)."""
    # the fill is init.fill_through_water_many's, every cell counted as water and the fold
    # joined (a cell no given value reaches keeps 0)
    valid = np.asarray(valid, dtype=bool)
    (f,) = fill_through_water_many((field,), valid, np.ones_like(valid), fold=True, max_iter=max_iter)
    f = np.where(np.isnan(f), 0.0, f)
    # then relax the filled cells toward the mean of their four neighbours (the given
    # cells held), so the two sides of the fold meet without a step: west + east, then
    # south (row 0 its own value), then north (the last row across the fold), times 1/4
    free = ~valid
    s = np.empty_like(f)
    for _ in range(smooth_iter):
        s[:, 1:] = f[:, :-1]
        s[:, 0] = f[:, -1]
        s[:, :-1] += f[:, 1:]
        s[:, -1] += f[:, 0]
        s[1:] += f[:-1]
        s[0] += f[0]
        s[:-1] += f[1:]
        s[-1] += f[-1, ::-1]
        s *= 0.25
        np.copyto(f, s, where=free)
    return f


def _filled(field):
    return np.stack([creep_fill(level) for level in field]) if np.ndim(field) == 3 else creep_fill(field)


def _woa_read(path, var, s_path=None):
    """A WOA23 field; temperature (``s_path`` given) as potential temperature."""
    if var == "t_an" and s_path is not None:
        return woa_potential_temperature(path, s_path)
    return _woa(path, var)


def _woa_3d(path, var, grid, s_path=None):
    data, z, lat, lon = _woa_read(path, var, s_path)
    col = _interp_depth(_filled(data), z, grid.z_t_nom)
    return interp_points(col, lat, lon, grid.lat_t2, grid.lon_t2, clamp_lat=True), float(z[-1])


def _woa_water(path, var, grid, s_path=None):
    """WOA23's own water at the grid's levels and cells: ``(cover, step)``, its
    change from the level above (init.masked_to_points)."""
    data, z, lat, lon = _woa_read(path, var, s_path)
    _, cover, step = masked_to_points(
        data, z, grid.z_t_nom, lambda f: interp_points(f, lat, lon, grid.lat_t2, grid.lon_t2, clamp_lat=True),
        steps=True)
    return cover, step


def _godas_acc(paths_weights, keys):
    from .grib1 import godas_fields

    acc, meta = None, None
    for path, w in paths_weights:
        f = godas_fields(path)
        part = {k: f[k] for k in keys}
        if acc is None:
            acc, meta = {k: w * v for k, v in part.items()}, f
        else:
            for k in acc:
                acc[k] = acc[k] + w * part[k]
    return acc, meta


def _godas_source(godas_dir, valid: datetime) -> dict:
    """The GODAS source row: the two pentads bracketing ``valid``, time-weighted."""
    godas_dir = Path(godas_dir)
    files = sorted(godas_dir.glob("godas.P.*.grb"))
    dates = [datetime.strptime(p.name.split(".")[2], "%Y%m%d") for p in files]
    d0, d1, w1 = bracket(dates, valid.replace(tzinfo=None))
    p0 = godas_dir / f"godas.P.{d0:%Y%m%d}.grb"
    p1 = godas_dir / f"godas.P.{d1:%Y%m%d}.grb"
    acc, meta = _godas_acc([(p0, 1.0 - w1), (p1, w1)], ("POT", "SALTY", "SSHG"))
    return {"name": "GODAS", "acc": acc, "lat": meta["lats"], "lon": meta["lons"], "z": meta["depth_m"],
            "prov": {"godas": [{"file": p0.name, "sha256": sha256_of(p0), "weight": 1.0 - w1},
                               {"file": p1.name, "sha256": sha256_of(p1), "weight": w1}]},
            "velocity": "at rest (GODAS's velocity is not rotated onto the bipolar cap)",
            "eta": "GODAS SSHG less its wet-area mean; outside GODAS's rows carried on from its edge"}


def rtofs_source(dated) -> dict:
    """The RTOFS source row (experimental, opt-in): NOAA's global RTOFS 00 UTC nowcast of the day as
    converted by gpuwm-ocean (``gpuwm-ocean fetch --analysis rtofs``): RTOFS's 1/12 degree layers summed
    conservatively onto the 0.25 degree OISST cells and onto fixed depth bins, so each bin's temperature
    and salinity are its water's volume means.  It enters the start exactly where GODAS's pentads do
    (``_compose``), so the tripolar start's rules (water by depth, WOA23 below the deepest water and
    outside the rows, the -1.9 C floor, the folded sea-level fill) are the same for both sources.  RTOFS
    reaches the Arctic, so on this grid WOA23 fills only below RTOFS's water."""
    from gpuwm_ocean.data import rtofs as _rtofs

    dated = Path(dated)
    an = _rtofs.load(dated)
    ze = np.asarray(an["zedges"], dtype=np.float64)
    zc = 0.5 * (ze[1:] + ze[:-1])
    # a bin is water where the conversion put any RTOFS water in it (gpuwm-ocean's own rule, to_levels)
    vol = np.asarray(an["vol"], dtype=np.float64)
    t = np.asarray(an["T"], dtype=np.float64)
    s = np.asarray(an["S"], dtype=np.float64)
    water = (vol > 0.0) & np.isfinite(t) & np.isfinite(s)
    pot = np.where(water, t, np.nan)
    salt = np.where(water, s, np.nan)
    del vol, t, s
    ssh = np.asarray(an["ssh"], dtype=np.float64)
    ssh = np.where(np.asarray(an["wet"], dtype=bool) & np.isfinite(ssh), ssh, np.nan)
    ny, nx = ssh.shape
    lat = -90.0 + (np.arange(ny) + 0.5) * (180.0 / ny)
    lon = (np.arange(nx) + 0.5) * (360.0 / nx)
    d = dated / "rtofs" / _rtofs.OUT
    meta = json.loads((d / "meta.json").read_text())
    return {"name": "RTOFS", "acc": {"POT": pot, "SALTY": salt, "SSHG": ssh}, "lat": lat, "lon": lon, "z": zc,
            "prov": {"rtofs": {"converted_dir": str(d), "meta": meta,
                               "files": {p.name: sha256_of(p) for p in sorted(d.glob("*.npy"))}}},
            "velocity": "at rest (RTOFS's currents are not yet rotated onto the bipolar cap)",
            "eta": "RTOFS sea-surface height less its wet-area mean; where RTOFS has no sea, carried on "
                   "from its edge"}


def build_init(grid, *, valid: datetime, godas_dir=None, woa_dir, out_path, source: str = "godas",
               rtofs_dated=None) -> dict:
    """The tripolar start from a source row: ``"godas"`` (the default, the shipped start) or ``"rtofs"``
    (experimental, opt-in: the day's RTOFS nowcast through gpuwm-ocean's conversion)."""
    if source == "godas":
        src = _godas_source(godas_dir, valid)
    elif source == "rtofs":
        if rtofs_dated is None:
            raise SystemExit("--start rtofs needs --rtofs-dir (a dated folder of 'gpuwm-ocean fetch "
                             "--analysis rtofs')")
        src = rtofs_source(rtofs_dated)
    else:
        raise SystemExit(f"unknown tripolar start source {source!r}: godas or rtofs")
    return _compose(grid, src, valid=valid, woa_dir=woa_dir, out_path=out_path)


def _compose(grid, src, *, valid: datetime, woa_dir, out_path) -> dict:
    woa_dir = Path(woa_dir)
    acc = src["acc"]
    lat, lon, z = src["lat"], src["lon"], src["z"]
    lat2, lon2, zt = grid.lat_t2, grid.lon_t2, grid.z_t_nom
    month = valid.month
    s00 = woa_dir / "woa23_decav91C0_s00_01.nc"
    smm = woa_dir / f"woa23_decav91C0_s{month:02d}_01.nc"
    t_ann, _ = _woa_3d(woa_dir / "woa23_decav91C0_t00_01.nc", "t_an", grid, s00)
    s_ann, _ = _woa_3d(s00, "s_an", grid)
    t_mon, zmax_m = _woa_3d(woa_dir / f"woa23_decav91C0_t{month:02d}_01.nc", "t_an", grid, smm)
    s_mon, _ = _woa_3d(smm, "s_an", grid)
    deep_m = (zt > zmax_m)[:, None, None]
    t_woa = np.where(deep_m, t_ann, t_mon)
    s_woa = np.where(deep_m, s_ann, s_mon)
    del t_mon, s_mon, t_ann, s_ann
    tm = grid.tmask
    # columns beyond GODAS's rows take WOA23 (the month, annual below it)
    outside = ~np.isfinite(interp_points(np.zeros(acc["POT"].shape[1:]), lat, lon, lat2, lon2))
    horizontal = lambda f: interp_points(f, lat, lon, lat2, lon2)  # noqa: E731
    # each cover is read only as "at least COVER": kept as that mask (the same cells as
    # min(cover_t, cover_s) >= COVER, NaN counted as none), not as a float array per level
    g_t, cover = masked_to_points(acc["POT"], z, zt, horizontal)
    g_ok = cover >= COVER
    g_s, cover = masked_to_points(acc["SALTY"], z, zt, horizontal)
    g_ok &= cover >= COVER
    cover, w_dt = _woa_water(woa_dir / "woa23_decav91C0_t00_01.nc", "t_an", grid, s00)
    w_ok = cover >= COVER
    cover, w_ds = _woa_water(s00, "s_an", grid)
    w_ok &= cover >= COVER
    del cover
    out = {}
    out["theta"], out["salt"] = compose_start(
        g_t, g_s, g_ok, w_dt, w_ds, w_ok, tm, RHO0 * GRAVITY * zt, fold=True, outside=outside,
        w_fill_t=t_woa, w_fill_s=s_woa)
    del g_t, g_s, g_ok, w_dt, w_ds, w_ok
    del t_woa, s_woa
    # sea level from GODAS's sea only (init.sea_to_points); beyond its rows NaN, carried on below
    (eta_g,) = sea_to_points((acc["SSHG"],), np.isfinite(acc["SSHG"]),
                             lambda f: interp_points(f, lat, lon, lat2, lon2), grid.wet, fold=True)
    theta = np.where(tm, np.maximum(out["theta"], -1.9), 0.0)
    salt = np.where(tm, out["salt"], 0.0)
    area = grid.area
    wet = grid.wet
    # Outside GODAS's rows the sea level is carried on from its edge (creep fill over the
    # wet cells, across the north fold): a 0 there stood 1 m above the North Atlantic and
    # 1.5 m above the Antarctic margin at the edge rows, an unbalanced step for the
    # barotropic mode; a fill blind to the fold left a step across it that drove the ice.
    eta = np.where(wet, creep_fill_folded(eta_g, wet & np.isfinite(eta_g)), 0.0)
    eta = np.where(wet, eta - (eta * area * wet).sum() / (area * wet).sum(), 0.0)
    sss = np.zeros((12, grid.ny, grid.nx), dtype=np.float32)
    for m in range(12):
        sm, _, la, lo = _woa(woa_dir / f"woa23_decav91C0_s{m + 1:02d}_01.nc", "s_an")
        (sm_pts,) = sea_to_points((sm[0],), np.isfinite(sm[0]),
                                  lambda f: interp_points(f, la, lo, lat2, lon2, clamp_lat=True), grid.wet,
                                  fold=True)
        sss[m] = np.where(np.isfinite(sm_pts), sm_pts, 0.0)
    key = src["name"].lower()
    prov = {"valid_utc": valid.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "grid": "tripolar", "grid_sha256": grid.sha256,
            **src["prov"],
            f"{key}_rows_deg": [float(np.min(lat)), float(np.max(lat))],
            "woa23": {p.name: sha256_of(p) for p in sorted(woa_dir.glob("woa23_*.nc"))},
            "theta_floor_c": -1.9,
            "temperature_salinity": START_RULE,
            f"outside_{key}": f"WOA23 month {month:02d} (annual below {zmax_m:g} m)",
            "velocity": src["velocity"],
            "eta": src["eta"],
            "sponge": "none (the grid reaches 90N)"}
    if key != "godas":
        prov["start_source"] = src["name"]
    arrays = {"schema": SCHEMA, "theta": theta, "salt": salt,
              "u": np.zeros(grid.dzt.shape, dtype=np.float32),
              "v": np.zeros(grid.dzt.shape, dtype=np.float32), "eta": eta,
              "valid_utc": prov["valid_utc"], "provenance_json": json.dumps(prov, sort_keys=True),
              "sss_month": sss,
              "sponge_t": np.zeros((12, grid.nz, 0, grid.nx), dtype=np.float32),
              "sponge_s": np.zeros((12, grid.nz, 0, grid.nx), dtype=np.float32),
              "sponge_rows": np.zeros(0, dtype=np.int32)}
    digest = write_npz(Path(out_path), arrays)
    return {"sha256": digest, **prov}


#: the forcing fields read from a GODAS pentad and their names on the grid
_FORCING = (("THFLX", "q_ns"), ("UFLX", "taux"), ("VFLX", "tauy"), ("SLTFL", "salt_flux"),
            ("POT", "godas_sst_c"))


def godas_forcing(paths_weights, grid) -> dict:
    """The stage-1 forcing's fields on the tripolar cells: from GODAS's sea
    only, never across land; 0 outside GODAS's rows (GODAS has no Arctic);
    the stress rotated onto the grid's axes.

    A cell takes the bilinear mean of the GODAS points that are sea at the
    surface, where they carry at least :data:`COVER` of its weight.  The
    cells GODAS holds as land (its shelves and shallow seas: on the 1/4
    degree grid 18,616 wet cells inside GODAS's rows, among them the Java
    Sea, the Gulf of Carpentaria, the Persian Gulf, the Yellow Sea and the
    Baltic) and those with less sea weight take it through the model's own
    water from those cells (:func:`init.fill_through_water_many`, across the
    north fold), as the start does.  A fill over GODAS's land had carried
    the flux and surface temperature of the water beyond a coast into them:
    the Java Sea took the Indian Ocean's upwelling south of Java, a +300 to
    +360 W m-2 heat flux and 25.5 C, where the sea is about 30 C."""
    from .tripolar import rotate_geo_to_grid

    acc, meta = _godas_acc(paths_weights, ("THFLX", "UFLX", "VFLX", "SLTFL", "POT"))
    lat, lon = meta["lats"], meta["lons"]
    planes = {k: (acc[k][0] if k == "POT" else acc[k]) for k, _ in _FORCING}
    # each field from its own sea points (GODAS's stress lacks 3,748 of its heat-flux points, most
    # of the Red Sea among them: a mask shared by all the fields gave the Red Sea the Gulf of
    # Aden's heat flux); fields with the same sea go through the fill together
    filled = dict(zip([k for k, _ in _FORCING], _sea_groups(
        [planes[k] for k, _ in _FORCING],
        lambda f: interp_points(f, lat, lon, grid.lat_t2, grid.lon_t2), grid.wet, fold=True)))
    out = {}
    for k, name in _FORCING:
        out[name] = np.where(grid.wet & np.isfinite(filled[k]), filled[k], 0.0)
    # no SST target where GODAS's sea does not reach (beyond its rows; the White Sea, whose water
    # meets GODAS's only north of 64.5N): such a cell is not restored (model.step), not pulled to 0 C
    out["godas_sst_c"] = np.where(grid.wet & np.isfinite(filled["POT"]), filled["POT"], np.nan)
    out["taux"], out["tauy"] = rotate_geo_to_grid(out["taux"], out["tauy"], grid.cos_rot, grid.sin_rot)
    return out


def oisst_ice(path, grid) -> np.ndarray:
    """Sea-ice concentration (0-1) on the tripolar cells from an OISST v2.1
    daily file's ``ice`` (its 1/4 degree cells; 0 where OISST has none)."""
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        ice = np.ma.filled(ds.variables["ice"][0, 0].astype(np.float64), np.nan)
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
    ice = np.where(np.isfinite(ice), ice, 0.0)
    g = interp_points(ice, lat, lon, grid.lat_t2, grid.lon_t2, clamp_lat=True)
    return np.where(grid.wet, np.clip(g, 0.0, 1.0), 0.0)


__all__ = ["build_init", "godas_forcing", "interp_points", "oisst_ice"]
