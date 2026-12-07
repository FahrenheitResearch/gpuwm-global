"""The dynamic ocean's initial state and climatological targets (design 10).

``build_init`` writes ``ocean-init-<YYYYMMDDHH>.npz`` (byte-reproducible,
schema :data:`SCHEMA`):

* temperature, salinity, velocity and free surface from NOAA GODAS pentads
  (GRIB1, arwen_global.ocean_dyn.grib1), interpolated linearly in time
  between the two pentads whose centres bracket the valid time (a pentad
  dated D is the mean of D-4 .. D, centred on D-2 days);
* temperature and salinity from the sources' own water only
  (:func:`compose_start`): GODAS where it has water at a cell's depth
  (linear in depth, bilinear over its wet points), else GODAS's water at
  the same depth carried through the model's own water (never across
  land); where none reaches (below GODAS's deepest level, 4,478 m, or in a
  basin closed at that depth), the cell above plus the WOA23 1991-2020
  annual climatology's change with depth (its in-situ temperature taken to
  potential temperature);
* velocities: each GODAS level creep-filled over land (iterative neighbour
  averaging), then interpolated linearly in depth to the model's level
  centres and bilinearly to its U and V points;
* the velocities' depth mean removed (the barotropic flow is the model's own
  to spin up; GODAS's on its own sea floor would start a barotropic shock),
  the free surface GODAS's SSHG less its area mean;
* GODAS gives u and v on the same latitude-longitude coordinates as T in its
  GRIB records; they are taken at those coordinates (a stated choice);
* the targets: WOA23 monthly sea-surface salinity (SSS restoring) and WOA23
  monthly temperature and salinity on the sponge rows (60-65N; monthly to
  1500 m, annual below).

``godas_forcing`` reads the pentads' surface fluxes (THFLX, UFLX, VFLX,
SLTFL) onto the ocean grid for the ocean-only driver.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from .grid import OceanGrid, sha256_of, write_npz

SCHEMA = "gpuwm.arwen-global-ocean-init/v1"
GODAS_BASE = "https://ftp.cpc.ncep.noaa.gov/godas/pentad"


def creep_fill(field, valid=None, max_iter=2000):
    """Fill NaN (or ~valid) cells of a 2-D field by repeated averaging of
    their filled 4-neighbours (periodic in x)."""
    f = np.array(field, dtype=np.float64)
    ok = np.isfinite(f) if valid is None else (np.asarray(valid, bool) & np.isfinite(f))
    if not ok.any():
        return np.zeros_like(f)
    f = np.where(ok, f, 0.0)
    for _ in range(max_iter):
        if ok.all():
            break
        s = np.zeros_like(f)
        n = np.zeros_like(f)
        for sh, ax in ((1, 1), (-1, 1)):
            s += np.roll(f * ok, sh, axis=ax)
            n += np.roll(ok, sh, axis=ax)
        s[1:] += (f * ok)[:-1]
        n[1:] += ok[:-1]
        s[:-1] += (f * ok)[1:]
        n[:-1] += ok[1:]
        new = (~ok) & (n > 0)
        f = np.where(new, s / np.maximum(n, 1), f)
        ok = ok | new
    return f


def _interp_lat(field, src_lat, dst_lat):
    """Linear in latitude, clamped at the ends; field (..., nlat, nlon)."""
    idx = np.clip(np.searchsorted(src_lat, dst_lat) - 1, 0, src_lat.size - 2)
    t = np.clip((dst_lat - src_lat[idx]) / (src_lat[idx + 1] - src_lat[idx]), 0.0, 1.0)
    a = np.take(field, idx, axis=-2)
    b = np.take(field, idx + 1, axis=-2)
    return a + t[:, None] * (b - a)


def _interp_lon(field, src_lon, dst_lon):
    """Linear in longitude, periodic; src_lon uniform ascending."""
    d = src_lon[1] - src_lon[0]
    x = ((dst_lon - src_lon[0]) / d) % src_lon.size
    i0 = np.floor(x).astype(int) % src_lon.size
    i1 = (i0 + 1) % src_lon.size
    t = x - np.floor(x)
    return np.take(field, i0, axis=-1) * (1 - t) + np.take(field, i1, axis=-1) * t


def _interp_depth(field, src_z, dst_z):
    """Linear in depth (axis 0), constant beyond the ends."""
    out = np.empty((dst_z.size,) + field.shape[1:])
    for k, z in enumerate(dst_z):
        if z <= src_z[0]:
            out[k] = field[0]
        elif z >= src_z[-1]:
            out[k] = field[-1]
        else:
            j = int(np.searchsorted(src_z, z) - 1)
            t = (z - src_z[j]) / (src_z[j + 1] - src_z[j])
            out[k] = field[j] * (1 - t) + field[j + 1] * t
    return out


def pentad_center(date: datetime) -> datetime:
    return date - timedelta(days=2)


def pentad_dates(start: datetime, end: datetime, anchor=datetime(2026, 7, 29)):
    """GODAS pentad file dates whose centres cover [start, end] (pentads are
    every 5 days; ``anchor`` is one of them)."""
    d0 = anchor + timedelta(days=5 * int(np.floor(((start - anchor).days + 2) / 5.0)) - 5)
    out = []
    d = d0
    while pentad_center(d) <= end + timedelta(days=5):
        out.append(d)
        d += timedelta(days=5)
    return out


def bracket(dates, when):
    """``(d0, d1, w1)``: the two pentads whose centres bracket ``when`` and the
    weight of the second."""
    centers = [pentad_center(d) for d in dates]
    for a, b, ca, cb in zip(dates[:-1], dates[1:], centers[:-1], centers[1:]):
        if ca <= when <= cb:
            return a, b, (when - ca).total_seconds() / (cb - ca).total_seconds()
    raise ValueError(f"no two pentads bracket {when:%Y-%m-%d %H}Z (have {dates[0]:%Y%m%d}.."
                     f"{dates[-1]:%Y%m%d})")


def _woa(path, var):
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        v = ds.variables[var][0]
        z = np.asarray(ds.variables["depth"][:], dtype=np.float64)
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        data = np.ma.filled(v.astype(np.float64), np.nan)
    # to 0..360 E
    order = np.argsort(lon % 360.0)
    return data[..., order], z, lat, (lon % 360.0)[order]


def woa_potential_temperature(t_path, s_path):
    """WOA23 temperature as potential temperature (deg C), on WOA23's own
    grid: ``t_an`` is in-situ temperature (warmer than potential by about
    0.1 K at 1,500 m and 0.45 K at 4,600 m), and this model's temperature is
    potential.  The pressure is the model's own nominal pressure of the
    depth (rho0 g z).  Returns (theta, depth, lat, lon)."""
    from .eos import potential_temperature
    from .grid import GRAVITY, RHO0

    t, z, lat, lon = _woa(t_path, "t_an")
    s, _, _, _ = _woa(s_path, "s_an")
    p_dbar = (RHO0 * GRAVITY * z / 1.0e4)[:, None, None]
    return potential_temperature(t, np.where(np.isfinite(s), s, 35.0), p_dbar), z, lat, lon


#: carried water lighter than the cell above it by more than this is refused
#: (compose_start); smaller differences are the rounding of averaged
#: neighbours in a well-mixed layer, and refusing them hands a whole mixed
#: layer to WOA23's change with depth
INVERSION_KG_M3 = 0.01

#: the start's temperature and salinity, as its provenance states them
START_RULE = ("GODAS where it has water at the cell's depth, else GODAS's water at that depth carried "
              "through the model's own water; where none reaches, the cell above plus WOA23 annual's "
              "change with depth (potential temperature)")

#: a model cell takes a source's water when at least this share of the
#: source's interpolation weight at its depth is wet source water
COVER = 0.5


def _interp_depth_masked(field, valid, src_z, dst_z):
    """``(value, valid)`` at ``dst_z`` from the source levels that hold water
    (axis 0): linear between two wet levels, the upper level's value where the
    source's floor lies between them, nothing below the deepest wet level or
    beyond the source's deepest level (never the deepest water carried down)."""
    shape = (dst_z.size,) + field.shape[1:]
    out = np.zeros(shape)
    ok = np.zeros(shape, dtype=bool)
    f = np.where(valid, field, 0.0)
    for k, z in enumerate(dst_z):
        if z <= src_z[0]:
            out[k], ok[k] = f[0], valid[0]
        elif z <= src_z[-1]:
            j = int(np.searchsorted(src_z, z) - 1)
            t = (z - src_z[j]) / (src_z[j + 1] - src_z[j])
            both = valid[j] & valid[j + 1]
            out[k] = np.where(both, f[j] * (1 - t) + f[j + 1] * t, f[j])
            ok[k] = valid[j]
    return out, ok


def masked_to_points(field, src_z, dst_z, horizontal, *, steps=False):
    """A source's water at the model's levels and points: ``(value, cover)``,
    the value from wet source points only (NaN where none) and ``cover`` the
    wet share of the interpolation weight.  ``horizontal`` interpolates a
    (nz, nlat, nlon) array of the source to the points.  With ``steps``, also
    the change from the level above, each source column's own change, weighed
    over the source columns that have water at the level (so where a column
    ends, its neighbours' water does not enter as a change with depth)."""
    valid = np.isfinite(field)
    v, ok = _interp_depth_masked(field, valid, src_z, dst_z)
    # the divisions in place (the same quotients; on the 1/4 degree grid each array
    # at the model's points is 0.9 GB)
    value = horizontal(np.where(ok, v, 0.0))
    cover = horizontal(ok.astype(np.float64))
    has = cover > 0.0
    np.divide(value, np.where(has, cover, 1.0), out=value)
    value[~has] = np.nan
    del has
    if not steps:
        return value, cover
    both = np.zeros_like(ok)
    both[1:] = ok[1:] & ok[:-1]          # a column's change counts only where it has water at both levels
    d = np.zeros_like(v)
    d[1:] = np.where(both[1:], v[1:] - v[:-1], 0.0)
    w = horizontal(both.astype(np.float64))
    step = horizontal(d)
    has = w > 0.0
    np.divide(step, np.where(has, w, 1.0), out=step)
    step[~has] = np.nan
    del has, w
    step[0] = 0.0
    return value, cover, step


def fill_through_water(field, defined, wet, *, fold=False, max_iter=2000):
    """Fill the wet cells of a level that have no value by repeated averaging
    of their defined wet 4-neighbours (periodic in x; with ``fold`` the last
    row joins itself reversed, the tripolar fold).  Water only: a value never
    crosses land.  NaN where no defined water reaches."""
    return fill_through_water_many((field,), defined, wet, fold=fold, max_iter=max_iter)[0]


def fill_through_water_many(fields, defined, wet, *, fold=False, max_iter=2000):
    """:func:`fill_through_water` of several fields of one level that share
    ``defined`` (the start's temperature and salinity), in one pass.

    Each pass fills the wet cells next to the water filled in the pass before
    (a cell takes the mean of its filled wet neighbours: west + east, then
    south, north and across the fold, in that order, the unfilled ones adding
    0), so only that front is visited: the work is the number of cells filled,
    not the passes times the level (on the 1/4 degree tripolar grid a deep
    level is filled across the whole ocean in up to ``max_iter`` passes).  The
    values are the same, to the bit, as averaging the whole level each pass."""
    wet = np.asarray(wet, dtype=bool)
    ny, nx = wet.shape
    ok = (np.asarray(defined, dtype=bool) & wet).ravel()
    vals = [np.where(defined, np.asarray(f, dtype=np.float64), 0.0).ravel() for f in fields]
    wetf = wet.ravel()
    mark = np.zeros(ny * nx, dtype=bool)
    front = np.flatnonzero(ok)
    for _ in range(max_iter):
        if front.size == 0:
            break
        j, i = np.divmod(front, nx)
        parts = [j * nx + (i - 1) % nx, j * nx + (i + 1) % nx, front[j >= 1] - nx, front[j < ny - 1] + nx]
        if fold:
            top = front[j == ny - 1]
            parts.append((ny - 1) * nx + (nx - 1 - (top - (ny - 1) * nx)))
        nb = np.concatenate(parts)
        nb = nb[wetf[nb] & ~ok[nb]]
        if nb.size == 0:
            break
        # each cell once, in order (a mark plane read over the span the front touches)
        mark[nb] = True
        lo, hi = int(nb.min()), int(nb.max()) + 1
        cand = np.flatnonzero(mark[lo:hi]) + lo
        mark[cand] = False
        cj, ci = np.divmod(cand, nx)
        west, east = cj * nx + (ci - 1) % nx, cj * nx + (ci + 1) % nx
        south_in, north_in = cj >= 1, cj < ny - 1
        south = np.where(south_in, cand - nx, cand)
        north = np.where(north_in, cand + nx, cand)
        okf = lambda idx: ok[idx].astype(np.float64)  # noqa: E731
        n = okf(west) + okf(east)
        n = np.where(south_in, n + okf(south), n)
        n = np.where(north_in, n + okf(north), n)
        if fold:
            last = cj == ny - 1
            across = np.where(last, (ny - 1) * nx + (nx - 1 - ci), cand)
            n = np.where(last, n + okf(across), n)
        new = []
        for f in vals:
            fo = lambda idx: f[idx] * ok[idx]  # noqa: E731  (an unfilled cell adds 0, as f * ok)
            s = fo(west) + fo(east)
            s = np.where(south_in, s + fo(south), s)
            s = np.where(north_in, s + fo(north), s)
            if fold:
                s = np.where(last, s + fo(across), s)
            new.append(s / np.maximum(n, 1.0))
        for f, v in zip(vals, new):
            f[cand] = v
        ok[cand] = True
        front = cand
    ok = ok.reshape(ny, nx)
    return [np.where(ok, f.reshape(ny, nx), np.nan) for f in vals]


def sea_to_points(fields, sea, horizontal, wet, *, fold=False):
    """2-D source fields at the model's points from the source's sea only, never
    across land: a point takes the mean of the source's sea points in its
    interpolation weight where they carry at least :data:`COVER` of it, and the
    model's other wet points take that through the model's own water
    (:func:`fill_through_water_many`; across the north fold with ``fold``).
    ``horizontal`` interpolates a source plane to the points; where it gives NaN
    (beyond the source's rows) nothing is filled.  NaN where no value reaches.

    A fill over the source's land (``creep_fill`` before interpolating) carries
    the water beyond a coast into a sea the source holds as land: GODAS has no
    Java Sea, and the fill gave it the upwelling south of Java (THFLX +302 to
    +337 W m-2, 25.5 to 26.0 C, where OISST reads 30.2 to 30.5 C)."""
    sea = np.asarray(sea, dtype=bool)
    wet = np.asarray(wet, dtype=bool)
    cover = horizontal(sea.astype(np.float64))
    inside = np.isfinite(cover)
    cover = np.where(inside, cover, 0.0)
    defined = wet & (cover >= COVER)
    share = np.where(defined, cover, 1.0)
    values = [np.where(defined, horizontal(np.where(sea, np.asarray(f, np.float64), 0.0)) / share, 0.0)
              for f in fields]
    return fill_through_water_many(values, defined, wet & inside, fold=fold)


def _sea_groups(fields, horizontal, wet, *, fold=False):
    """:func:`sea_to_points` of several fields, each from its own sea (its finite
    points); the fields that share a sea are filled together."""
    out = [None] * len(fields)
    groups = {}
    for n, f in enumerate(fields):
        sea = np.isfinite(f)
        groups.setdefault(sea.tobytes(), (sea, []))[1].append(n)
    for sea, members in groups.values():
        filled = sea_to_points([fields[n] for n in members], sea, horizontal, wet, fold=fold)
        for n, f in zip(members, filled):
            out[n] = f
    return out


def compose_start(g_t, g_s, g_cover, w_dt, w_ds, w_cover, wet3, p_pa, *, fold=False,
                  outside=None, w_fill_t=None, w_fill_s=None):
    """Potential temperature and salinity of the start on the model's cells
    (nz, ny, nx) from GODAS (``g_t``, ``g_s`` where ``g_cover`` >= COVER) and
    WOA23 (``w_dt``, ``w_ds``: its change from the level above,
    :func:`masked_to_points`, where ``w_cover`` >= COVER; either cover may be
    given as that mask already); ``p_pa`` the model's nominal pressure of each
    level.  Level by level from the top:

    1. GODAS where it has water at the cell's depth (with ``outside``, the
       columns beyond GODAS's rows, ``w_fill_t``/``w_fill_s`` there);
    2. a wet cell without it takes GODAS's water at the same depth through the
       model's own water (:func:`fill_through_water`), unless that water would
       lie lighter under the cell above (by more than INVERSION_KG_M3; in a
       trench, water carried along it
       from far away; the Hjort Trench took 0.61 C under its own 0.26 C);
    3. else, and where no such water reaches (below GODAS's deepest level, or
       in a basin closed at that depth), the cell above plus WOA23's change
       with depth there;
    4. anything left: filled through the model's water from 1-3, then the
       cell above.

    No source's water is carried across land, and no column joins two
    sources at a fixed depth.  (Before this, each GODAS level was creep-filled
    across land and WOA23's in-situ temperature took over below 4,478 m: in
    the Celebes, Banda and Cayman basins, whose GODAS deep water is the open
    ocean's, 0.76-2.09 C lay over WOA23's 3.2-4.3 C at 4,461 m, and the model
    ran 2.5-3.9 m/s near the floor within two days.)"""
    from .eos import density

    nz = g_t.shape[0]
    gok = (g_cover >= COVER) & np.isfinite(g_t) & np.isfinite(g_s) & wet3
    t = np.where(gok, g_t, np.nan)
    s = np.where(gok, g_s, np.nan)
    if outside is not None:
        far = np.isnan(t) & outside[None] & wet3
        t = np.where(far, w_fill_t, t)
        s = np.where(far, w_fill_s, s)
    wok = (w_cover >= COVER) & np.isfinite(w_dt) & np.isfinite(w_ds) & wet3

    def carry(lev):
        todo = wet3[lev] & np.isnan(t[lev])
        have = np.isfinite(t[lev]) & wet3[lev]
        if not (todo.any() and have.any()):
            return np.zeros_like(todo)
        ft, fs = fill_through_water_many((t[lev], s[lev]), have, wet3[lev], fold=fold)
        got = todo & np.isfinite(ft)
        t[lev] = np.where(got, ft, t[lev])
        s[lev] = np.where(got, fs, s[lev])
        return got

    def lighter_than_above(lev, cells):
        # the densities of the asked cells only (elementwise, the same values as the level's)
        p = p_pa[lev]
        out = cells & np.isfinite(t[lev - 1])
        out[out] = (density(t[lev][out], s[lev][out], p) + INVERSION_KG_M3
                    < density(t[lev - 1][out], s[lev - 1][out], p))
        return out

    for lev in range(nz):
        carried = carry(lev)
        if lev == 0:
            continue
        refused = lighter_than_above(lev, carried)
        t[lev] = np.where(refused, np.nan, t[lev])
        s[lev] = np.where(refused, np.nan, s[lev])
        down = wok[lev] & np.isnan(t[lev]) & np.isfinite(t[lev - 1])
        t[lev] = np.where(down, t[lev - 1] + w_dt[lev], t[lev])
        s[lev] = np.where(down, s[lev - 1] + w_ds[lev], s[lev])
        again = carry(lev)
        rest = (wet3[lev] & np.isnan(t[lev])) | lighter_than_above(lev, again | refused & ~down)
        t[lev] = np.where(rest, t[lev - 1], t[lev])
        s[lev] = np.where(rest, s[lev - 1], s[lev])
    if np.isnan(t[wet3]).any():  # a wet cell no water reaches would start the model at NaN
        raise ValueError(f"{int(np.isnan(t[wet3]).sum())} wet cells of the start have no source water")
    return np.where(wet3, t, 0.0), np.where(wet3, s, 0.0)


def _to_grid_3d(field, src_lat, src_lon, src_z, grid: OceanGrid, lats, lons):
    """Creep-fill each source level, then depth then horizontal interpolation
    to the given destination points (lats (ny,), lons (nx,))."""
    filled = np.stack([creep_fill(level) for level in field])
    col = _interp_depth(filled, src_z, grid.z_t_nom)
    return _interp_lon(_interp_lat(col, src_lat, lats), src_lon, lons)


def _to_grid_2d(field, src_lat, src_lon, lats, lons):
    return _interp_lon(_interp_lat(creep_fill(field), src_lat, lats), src_lon, lons)


def _sea_2d(field, src_lat, src_lon, grid: OceanGrid):
    """A 2-D field at the T points from the source's sea only (:func:`sea_to_points`); 0 where
    no value reaches."""
    (out,) = _sea_2d_many((field,), np.isfinite(field), src_lat, src_lon, grid)
    return out


def _sea_2d_many(fields, sea, src_lat, src_lon, grid: OceanGrid):
    def horizontal(f):
        return _interp_lon(_interp_lat(f, src_lat, grid.lat_t), src_lon, grid.lon_t)

    filled = sea_to_points(fields, sea, horizontal, grid.wet)
    return [np.where(grid.wet & np.isfinite(f), f, 0.0) for f in filled]


def godas_state(paths_weights, grid: OceanGrid):
    """Time-weighted GODAS fields on the model grid: theta, salt (T points),
    u (U points), v (V points), eta."""
    from .grib1 import godas_fields

    acc = None
    for path, w in paths_weights:
        f = godas_fields(path)
        part = {k: f[k] for k in ("POT", "SALTY", "UOGRD", "VOGRD", "SSHG", "THFLX", "UFLX",
                                  "VFLX", "SLTFL")}
        if acc is None:
            acc = {k: w * v for k, v in part.items()}
            meta = f
        else:
            for k in acc:
                acc[k] = acc[k] + w * part[k]
    lat, lon, z = meta["lats"], meta["lons"], meta["depth_m"]
    lat_u, lon_u = grid.lat_t, grid.lon_edges_deg[1:]
    lat_v, lon_v = grid.lat_edges_deg[1:], grid.lon_t

    def to_t(f):
        return _interp_lon(_interp_lat(f, lat, grid.lat_t), lon, grid.lon_t)

    theta, theta_cover = masked_to_points(acc["POT"], z, grid.z_t_nom, to_t)
    salt, salt_cover = masked_to_points(acc["SALTY"], z, grid.z_t_nom, to_t)
    out = {
        "theta": theta, "theta_cover": theta_cover, "salt": salt, "salt_cover": salt_cover,
        "u":_to_grid_3d(np.where(np.isfinite(acc["UOGRD"]), acc["UOGRD"], 0.0), lat, lon, z,
                         grid, lat_u, lon_u),
        "v": _to_grid_3d(np.where(np.isfinite(acc["VOGRD"]), acc["VOGRD"], 0.0), lat, lon, z,
                         grid, lat_v, lon_v),
        "eta": _sea_2d(acc["SSHG"], lat, lon, grid),
        "godas_depth_max_m": float(z[-1]),
    }
    return out


def _compose_with_woa(state, grid, woa_t00, woa_s00):
    """Temperature and salinity of the start: GODAS's water, and below each
    column's deepest GODAS water the WOA23 annual change with depth
    (:func:`compose_start`)."""
    from .grid import GRAVITY, RHO0

    def to_t(f):
        return _interp_lon(_interp_lat(f, lat, grid.lat_t), lon, grid.lon_t)

    theta_w, z, lat, lon = woa_potential_temperature(woa_t00, woa_s00)
    salt_w, _, _, _ = _woa(woa_s00, "s_an")
    _, w_cover, w_dt = masked_to_points(theta_w, z, grid.z_t_nom, to_t, steps=True)
    _, w_cover_s, w_ds = masked_to_points(salt_w, z, grid.z_t_nom, to_t, steps=True)
    state["theta"], state["salt"] = compose_start(
        state["theta"], state["salt"], np.minimum(state["theta_cover"], state["salt_cover"]),
        w_dt, w_ds, np.minimum(w_cover, w_cover_s), grid.tmask, RHO0 * GRAVITY * grid.z_t_nom)


def targets_from_woa(grid: OceanGrid, woa_dir, sponge_lat0=60.0):
    """Monthly SSS (12, ny, nx) and sponge-row T and S (12, nz, nrows, nx)."""
    woa_dir = Path(woa_dir)
    rows = np.nonzero(grid.lat_t > sponge_lat0)[0]
    lat_rows = grid.lat_t[rows]
    # potential temperature, as the model's (t_an is in-situ)
    t_ann, z_ann, la, lo = woa_potential_temperature(woa_dir / "woa23_decav91C0_t00_01.nc",
                                                     woa_dir / "woa23_decav91C0_s00_01.nc")
    s_ann, _, _, _ = _woa(woa_dir / "woa23_decav91C0_s00_01.nc", "s_an")
    sss = np.zeros((12, grid.ny, grid.nx))
    st = np.zeros((12, grid.nz, rows.size, grid.nx))
    ss = np.zeros_like(st)
    t_ann_rows = _to_grid_3d(t_ann, la, lo, z_ann, grid, lat_rows, grid.lon_t)
    s_ann_rows = _to_grid_3d(s_ann, la, lo, z_ann, grid, lat_rows, grid.lon_t)
    for m in range(12):
        tm, zm, _, _ = woa_potential_temperature(woa_dir / f"woa23_decav91C0_t{m + 1:02d}_01.nc",
                                                 woa_dir / f"woa23_decav91C0_s{m + 1:02d}_01.nc")
        sm, _, _, _ = _woa(woa_dir / f"woa23_decav91C0_s{m + 1:02d}_01.nc", "s_an")
        sss[m] = _sea_2d(sm[0], la, lo, grid)
        tr = _to_grid_3d(tm, la, lo, zm, grid, lat_rows, grid.lon_t)
        sr = _to_grid_3d(sm, la, lo, zm, grid, lat_rows, grid.lon_t)
        deep = grid.z_t_nom > zm[-1]
        tr[deep] = t_ann_rows[deep]
        sr[deep] = s_ann_rows[deep]
        st[m], ss[m] = tr, sr
    return {"sss_month": sss.astype(np.float32), "sponge_t": st.astype(np.float32),
            "sponge_s": ss.astype(np.float32), "sponge_rows": rows.astype(np.int32)}


def build_init(grid: OceanGrid, *, valid: datetime, godas_dir, woa_dir, out_path,
               barotropic: str = "remove", source: str = "godas", rtofs_dated=None) -> dict:
    """``barotropic``: "remove" (the default) drops GODAS's depth-mean
    velocity, so the model spins its own barotropic flow up on its own sea
    floor; "godas" keeps GODAS's full velocity (measured: on this grid it
    drains the Amazon shelf, eta -40 m, in 2.5 days of the spin-up).

    ``source``: "godas" (the default) or, on a tripolar grid only, "rtofs"
    (experimental, opt-in: the day's RTOFS nowcast as converted by
    ``gpuwm-ocean fetch --analysis rtofs``, folder ``rtofs_dated``)."""
    if getattr(grid, "tripolar", False):
        from .tripolar_case import build_init as tripolar_init

        return tripolar_init(grid, valid=valid, godas_dir=godas_dir, woa_dir=woa_dir, out_path=out_path,
                             source=source, rtofs_dated=rtofs_dated)
    if source != "godas":
        raise SystemExit(f"--start {source} is a tripolar-grid start only (this grid takes GODAS)")
    godas_dir = Path(godas_dir)
    files = sorted(godas_dir.glob("godas.P.*.grb"))
    dates = [datetime.strptime(p.name.split(".")[2], "%Y%m%d") for p in files]
    d0, d1, w1 = bracket(dates, valid.replace(tzinfo=None))
    p0 = godas_dir / f"godas.P.{d0:%Y%m%d}.grb"
    p1 = godas_dir / f"godas.P.{d1:%Y%m%d}.grb"
    state = godas_state([(p0, 1.0 - w1), (p1, w1)], grid)
    woa_dir = Path(woa_dir)
    _compose_with_woa(state, grid, woa_dir / "woa23_decav91C0_t00_01.nc",
                      woa_dir / "woa23_decav91C0_s00_01.nc")
    tm = grid.tmask
    # GODAS carries values below the surface freezing point under the ice
    # shelves' edges (-3.0 C seen at 72.5S 94.5W); the model's frazil works
    # at -1.8 C, so the start is clamped at -1.9 C (stated in the provenance).
    theta = np.where(tm, np.maximum(state["theta"], -1.9), 0.0)
    salt = np.where(tm, state["salt"], 0.0)
    u = np.where(grid.umask, state["u"], 0.0)
    v = np.where(grid.vmask, state["v"], 0.0)
    if barotropic == "remove":
        # Remove the depth mean of the velocities.
        for vel, dz, H in ((u, grid.dzu.astype(np.float64), grid.Hu),
                           (v, grid.dzv.astype(np.float64), grid.Hv)):
            mean = (vel * dz).sum(axis=0) / np.where(H > 0, H, 1.0)
            vel -= np.where(dz > 0, mean[None], 0.0)
    area = np.broadcast_to(grid.area, (grid.ny, grid.nx))
    eta = np.where(grid.wet, state["eta"], 0.0)
    eta = np.where(grid.wet, eta - (eta * area * grid.wet).sum() / (area * grid.wet).sum(), 0.0)
    targets = targets_from_woa(grid, woa_dir)
    prov = {"valid_utc": valid.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "godas": [{"file": p0.name, "sha256": sha256_of(p0), "weight": 1.0 - w1},
                      {"file": p1.name, "sha256": sha256_of(p1), "weight": w1}],
            "woa23": {p.name: sha256_of(p) for p in sorted(woa_dir.glob("woa23_*.nc"))},
            "grid_sha256": grid.sha256, "theta_floor_c": -1.9,
            "temperature_salinity": START_RULE,
            "velocity": ("GODAS full velocity" if barotropic == "godas" else
                         "GODAS baroclinic part (depth mean removed)"),
            "eta": "GODAS SSHG less its wet-area mean"}
    arrays = {"schema": SCHEMA, "theta": theta, "salt": salt, "u": u.astype(np.float32),
              "v": v.astype(np.float32), "eta": eta, "valid_utc": prov["valid_utc"],
              "provenance_json": json.dumps(prov, sort_keys=True), **targets}
    digest = write_npz(Path(out_path), arrays)
    return {"sha256": digest, **prov}


def init_from_state(grid: OceanGrid, *, base_init, state_path, out_path) -> dict:
    """An initial file from an ocean-only run's state (driver.save_state):
    temperature, salinity, velocity (barotropic flow included: it is the
    model's own) and free surface from the state, the targets from
    ``base_init``.  The valid time is the state's."""
    base = OceanInit(base_init)
    state_path = Path(state_path)
    with np.load(state_path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta_json"]))
        theta, salt = d["theta"], d["salt"]
        u, v, eta = d["u"], d["v"], d["eta"]
    valid = meta["valid"]
    prov = {"valid_utc": valid if valid.endswith("Z") else valid + "Z",
            "from_state": {"file": state_path.name, "sha256": sha256_of(state_path),
                           "step": meta.get("step")},
            "base_init": {"file": Path(base_init).name, "sha256": base.sha256,
                          "provenance": base.provenance},
            "grid_sha256": grid.sha256,
            "velocity": "the ocean-only run's own (barotropic flow included)",
            "eta": "the ocean-only run's own"}
    arrays = {"schema": SCHEMA, "theta": np.asarray(theta, np.float64),
              "salt": np.asarray(salt, np.float64), "u": np.asarray(u, np.float32),
              "v": np.asarray(v, np.float32), "eta": np.asarray(eta, np.float64),
              "valid_utc": prov["valid_utc"], "provenance_json": json.dumps(prov, sort_keys=True)}
    for name in ("sss_month", "sponge_t", "sponge_s", "sponge_rows"):
        arrays[name] = base.arrays[name]
    digest = write_npz(Path(out_path), arrays)
    return {"sha256": digest, **prov}


def refuse_older_start(provenance: dict, path) -> None:
    """Refuse a GODAS start built before the start rule :data:`START_RULE`, by name.

    Guard for the deep-trench jets (fix/050-dynamic-ocean-trenches): gpuwm-global
    0.4.0's ``build-init`` creep-filled GODAS levels across land and took WOA23's
    in-situ temperature as potential, leaving 20,205 cells below 2,000 m on lighter
    water at 1 degree; the model ran them to 2.5-3.9 m/s near the floor of deep
    basins within two days.  Such a start's provenance (or, for
    ``init-from-state``, its base start's) names no ``temperature_salinity``.
    Test starts that name no GODAS source are not affected."""
    root = provenance
    while isinstance(root.get("base_init"), dict):
        root = root["base_init"].get("provenance") or {}
    if "godas" not in root or "temperature_salinity" in root:
        return
    kind = " --kind tripolar_025" if root.get("grid") == "tripolar" else ""
    raise ValueError(
        f"{path}: this dynamic-ocean start was built by an older gpuwm-global start builder "
        f"(0.4.0 or earlier), which filled GODAS across land and read WOA23's in-situ temperature "
        f"as potential; the inverted deep water drives near-bottom currents of 1.5 to 3 m/s in deep "
        f"trenches. Rebuild the grid and then the start from it: gpuwm-global ocean build-grid{kind} "
        f"--etopo-bed BED [--etopo-surface SURF] --out GRID; gpuwm-global ocean build-init "
        f"--grid GRID --valid YYYYMMDDHH --godas-dir D --woa-dir W --out INIT")


class OceanInit:
    def __init__(self, path):
        path = Path(path)
        with np.load(path, allow_pickle=False) as d:
            if str(d["schema"]) != SCHEMA:
                raise ValueError(f"{path} is not a dynamic-ocean initial file ({SCHEMA})")
            self.arrays = {k: d[k] for k in d.files}
        self.path = path
        self.sha256 = sha256_of(path)
        self.valid_utc = str(self.arrays["valid_utc"])
        self.provenance = json.loads(str(self.arrays["provenance_json"]))
        refuse_older_start(self.provenance, path)


class Targets:
    """The SSS-restoring and sponge targets, linear between mid-months."""

    def __init__(self, init: OceanInit, start_utc: datetime, xp):
        self.start = start_utc.replace(tzinfo=None)
        self.xp = xp
        self.sss = init.arrays["sss_month"]
        self.t = init.arrays["sponge_t"]
        self.s = init.arrays["sponge_s"]
        self._cache = {}

    def _bracket(self, time_s):
        when = self.start + timedelta(seconds=float(time_s))
        mid = datetime(when.year, when.month, 15)
        if when < mid:
            m1 = (when.month - 2) % 12
            y = when.year if when.month > 1 else when.year - 1
            a = datetime(y, m1 + 1, 15)
            b = mid
            ia, ib = m1, when.month - 1
        else:
            ia = when.month - 1
            ib = when.month % 12
            y = when.year if when.month < 12 else when.year + 1
            a = mid
            b = datetime(y, ib + 1, 15)
        w = (when - a).total_seconds() / (b - a).total_seconds()
        return ia, ib, w

    def _get(self, arr, time_s, key):
        ia, ib, w = self._bracket(time_s)
        # one plane pair per day is plenty: cache by (key, ia, ib, rounded w), and take the plane AT the rounded
        # w.  THE BREAKAGE IT PREVENTS: the plane was taken at the w of whichever step first fell in the tag, so
        # a run resumed from a checkpoint (whose first step in the tag is another) restored the sea-surface
        # salinity toward another target and left the uninterrupted run (every cell's salinity, 3e-6 psu after
        # one step of the 1 degree tripolar run resumed at day 15).
        w = round(w, 3)
        tag = (key, ia, ib, w)
        if tag not in self._cache:
            self._cache = {k: v for k, v in self._cache.items() if k[0] != key}
            val = (1.0 - w) * arr[ia].astype(np.float64) + w * arr[ib].astype(np.float64)
            self._cache[tag] = self.xp.asarray(val)
        return self._cache[tag]

    def sss_target(self, time_s):
        return self._get(self.sss, time_s, "sss")

    def sponge_target(self, time_s):
        return self._get(self.t, time_s, "t"), self._get(self.s, time_s, "s")

    def as_model_targets(self):
        return {"sss": self.sss_target, "sponge": self.sponge_target}


def godas_forcing(paths_weights, grid: OceanGrid):
    """Surface forcing on the ocean grid from (path, weight) pentads: q_ns =
    THFLX (all heat at the surface: GODAS carries no shortwave split), taux,
    tauy = UFLX, VFLX (stress on the ocean, N m-2, positive east/north),
    salt_flux = SLTFL (taken as psu m s-1 into the ocean), from GODAS's sea
    only (:func:`sea_to_points`)."""
    if getattr(grid, "tripolar", False):
        from .tripolar_case import godas_forcing as tripolar_forcing

        return tripolar_forcing(paths_weights, grid)
    from .grib1 import godas_fields

    acc = None
    for path, w in paths_weights:
        f = godas_fields(path)
        part = {k: f[k] for k in ("THFLX", "UFLX", "VFLX", "SLTFL")}
        part["SST"] = f["POT"][0]
        if acc is None:
            acc = {k: w * v for k, v in part.items()}
            lat, lon = f["lats"], f["lons"]
        else:
            for k in acc:
                acc[k] = acc[k] + w * part[k]
    keys = (("THFLX", "q_ns"), ("UFLX", "taux"), ("VFLX", "tauy"), ("SLTFL", "salt_flux"),
            ("SST", "godas_sst_c"))
    # each field from its own sea points, through the model's water where GODAS has none there
    # (sea_to_points; GODAS's stress has fewer sea points than its heat flux: _sea_groups)
    def horizontal(f):
        return _interp_lon(_interp_lat(f, lat, grid.lat_t), lon, grid.lon_t)

    planes = _sea_groups([acc[k] for k, _ in keys], horizontal, grid.wet)
    return {name: np.where(grid.wet & np.isfinite(p), p, 0.0) for (_, name), p in zip(keys, planes)}


__all__ = ["COVER", "OceanInit", "SCHEMA", "START_RULE", "Targets", "bracket", "build_init",
           "compose_start", "creep_fill", "fill_through_water", "fill_through_water_many", "sea_to_points",
           "godas_forcing", "godas_state",
           "masked_to_points", "pentad_center", "refuse_older_start", "targets_from_woa",
           "woa_potential_temperature"]
