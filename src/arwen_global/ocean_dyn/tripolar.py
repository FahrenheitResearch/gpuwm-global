"""Tripolar Murray (1996) eddy-permitting ocean grid, 75-level GFSv17 z*
vertical coordinate, exact C-grid north-fold halo exchange, and ETOPO 2022
bathymetry + subgrid topographic roughness regridder.

Mathematics:
* North of ``join_lat_deg`` (default 65 N), a stereographic conformal bipolar
  mapping (Murray 1996, J. Comput. Phys. 126, 251-273) places two coordinate
  poles on the join circle at ``lon0_deg`` (default 80 E, Eurasia/Siberia)
  and ``lon0_deg + 180`` (260 E / 100 W, North America/Canada).
* The stereographic coordinate w = tan((pi/2 - phi)/2) exp(i (lam - lam0))
  maps the join circle |w| = R0 to the imaginary axis via the Mobius map
  Z = (w - R0)/(w + R0), the Arctic cap |w| < R0 to Re(Z) < 0, and the
  fold segment [-R0, +R0] (passing through the geographic North Pole w = 0)
  to the negative real axis.  In polar coordinates of Z, curves of constant
  longitude parameter theta and constant bipolar latitude alpha are
  everywhere orthogonal, join smoothly to the Mercator grid at phi = 65 N,
  and fold symmetrically across the north edge of row j = ny - 1.
* South of 65 N: Mercator grid from 65 S to 65 N (isotropic dx ~ dy) and
  uniform spacing from 78 S to 65 S.  Default 1/4-deg GFSv17 layout is
  1440 x 1080 x 75 (124 Antarctic + 690 Mercator + 266 bipolar Arctic rows).

North-fold pairing along row j = ny - 1 (Arakawa C grid, fold on V/Q faces):
* T-point (ny-1, i) pairs across the fold with T-point (ny-1, nx - 1 - i).
* V-point (ny-1, i) sits ON the fold and is the same physical face as
  V-point (ny-1, nx - 1 - i) with opposite local normal:
  v[ny-1, i] = -v[ny-1, nx - 1 - i].
  Its northern neighbor is V-point (ny-2, nx - 1 - i) with sign flip.
* U-point (ny-1, i) (east face of T(ny-1, i)) pairs across the fold with
  U-point (ny-1, (nx - 2 - i) % nx) with vector sign flip
  u_north[ny-1, i] = -u[ny-1, (nx - 2 - i) % nx] (and no sign flip for
  scalar face properties like thickness or mask).
* Q-point (ny-1, i) (NE corner of T(ny-1, i)) sits ON the fold and pairs
  with Q-point (ny-1, (nx - 2 - i) % nx) with EVEN parity (vorticity and f
  are invariant under 180-deg frame rotation).

Written from first principles (Murray 1996); 100% Apache-2.0 clean.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import numpy as np

from .grid import (
    BAROTROPIC_SAFETY,
    BOTTOM_M,
    COUPLING_S,
    GRAVITY,
    MIN_DEPTH_M,
    OMEGA,
    OceanGrid,
    RADIUS,
    STRAITS,
    _etopo_rows,
    _label_periodic,
    partial_bottom,
    shoal_channels,
    CHANNEL_DEPTH_M,
    refuse_older_grid,
    sha256_of,
    write_npz,
)

TRIPOLAR_SCHEMA = "gpuwm.arwen-global-ocean-grid-tripolar/v2"

#: Operational GFSv17 MOM6 1/4-deg layout defaults.
GFSV17_NX = 1440
GFSV17_NY_SOUTH = 124
GFSV17_NY_MERC = 690
GFSV17_NY_BIPOLAR = 266
GFSV17_NY = GFSV17_NY_SOUTH + GFSV17_NY_MERC + GFSV17_NY_BIPOLAR  # 1080
GFSV17_NZ = 75
GFSV17_JOIN_LAT_DEG = 65.0
GFSV17_MERC_SOUTH_DEG = -65.0
GFSV17_SOUTH_DEG = -78.0
GFSV17_LON0_DEG = 80.0  # Pole 1: 65N 80E (Siberia), Pole 2: 65N 260E (Canada)
#: The same tripolar grid at 1 degree (``ocean build-grid --kind tripolar_1deg``, experimental): 360 columns,
#: 31 rows from 78S to 65S, 172 Mercator rows to 65N and 67 bipolar rows (270 in all), the 75 levels, the
#: same poles, depth floor and channel rules.  It is the grid the coupled hex runs beside a 60 km atmosphere
#: on a 32 GB card were built on (byte for byte, tests/test_ocean_dyn_tripolar_1deg.py).
TRIPOLAR_1DEG = {"nx": 360, "ny_south": 31, "ny_merc": 172, "ny_bipolar": 67}

#: Additional high-latitude Arctic straits opened when resolving to 90 N.
ARCTIC_STRAITS = (
    ("Bering", 65.7, 191.0, 50.0),
    ("Fram", 79.0, 0.0, 2000.0),
    ("Denmark", 66.0, 333.0, 600.0),
    ("Davis", 66.5, 302.5, 600.0),
    ("Nares", 81.0, 297.0, 200.0),
    ("Barents Opening", 73.0, 20.0, 300.0),
)


# -- 75-level GFSv17 MOM6 z* vertical coordinate -----------------------------

def level_edges_gfsv17(
    nlev: int = GFSV17_NZ,
    top_dz_m: float = 2.0,
    bottom_m: float = BOTTOM_M,
) -> np.ndarray:
    """75-level GFSv17-class z* vertical interface depths (m, positive down).

    Starts with a ``top_dz_m`` (2.0 m) surface layer to resolve diurnal
    warming and sea-ice/ocean exchange, smoothly stretches through the
    upper thermocline (sub-10 m spacing down to ~100 m), and reaches
    ``bottom_m`` (5500 m) with abyssal thicknesses ~200-250 m.
    """
    k = np.arange(nlev, dtype=np.float64)
    s = k / max(nlev - 1, 1)
    # Smooth two-regime stretching: gentle upper-ocean growth + tanh abyssal ramp.
    shape = (
        0.10 * (s ** 1.35)
        + 0.90 * (0.5 * (1.0 + np.tanh((s - 0.56) / 0.19)))
    )
    shape = (shape - shape[0]) / max(shape[-1] - shape[0], 1e-12)
    # Solve peak abyssal thickness dz_max so sum(dz) == bottom_m exactly.
    lo, hi = top_dz_m, 2000.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        total = float(np.sum(top_dz_m + (mid - top_dz_m) * shape))
        if total > bottom_m:
            hi = mid
        else:
            lo = mid
    dz = top_dz_m + (0.5 * (lo + hi) - top_dz_m) * shape
    dz[0] = top_dz_m
    if nlev > 1:
        dz[1:] *= (bottom_m - top_dz_m) / float(dz[1:].sum())
    edges = np.concatenate([[0.0], np.cumsum(dz)])
    edges[-1] = bottom_m
    return edges


# -- Murray (1996) conformal bipolar mapping ---------------------------------

def bipolar_latlon(
    theta_rad: np.ndarray,
    alpha_rad: np.ndarray,
    *,
    join_lat_deg: float = GFSV17_JOIN_LAT_DEG,
    lon0_deg: float = GFSV17_LON0_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact conformal Murray (1996) bipolar projection north of ``join_lat_deg``.

    ``theta_rad`` in [0, 2*pi] (longitude parameter along the join circle
    starting from ``lon0_deg``); ``alpha_rad`` in [0, pi/2] (pi/2 at the
    join latitude, 0 along the north fold connecting the two poles through
    the geographic North Pole).  Both arrays broadcast to a common shape.

    Returns ``(lat_deg, lon_deg)`` in [-90, 90] and [0, 360).
    """
    th, al = np.broadcast_arrays(
        np.asarray(theta_rad, dtype=np.float64),
        np.asarray(alpha_rad, dtype=np.float64),
    )
    th_mod = np.mod(th, 2.0 * np.pi)
    phi0 = math.radians(join_lat_deg)
    r0 = math.tan(0.5 * (0.5 * math.pi - phi0))

    half = 0.5 * th_mod
    s_th = np.sin(half)           # >= 0 for th_mod in [0, 2*pi]
    c_th = np.cos(half)           # >= 0 on [0, pi], <= 0 on [pi, 2*pi]
    abs_c = np.abs(c_th)
    sgn = np.where(c_th >= 0.0, 1.0, -1.0)

    ca = np.cos(al)
    sa = np.sin(al)

    # Numerator and denominator of w / R0 = (1 + Z) / (1 - Z) multiplied by |c_th|:
    # Denominator magnitude squared = 1 + 2 |c_th| s_th cos(al) >= 1 everywhere.
    num_re = abs_c - s_th * ca
    num_im = sgn * s_th * sa
    den_re = abs_c + s_th * ca
    den_im = -sgn * s_th * sa

    den2 = den_re * den_re + den_im * den_im
    w_re = r0 * (num_re * den_re + num_im * den_im) / den2
    w_im = r0 * (num_im * den_re - num_re * den_im) / den2

    r = np.hypot(w_re, w_im)
    lat_rad = 0.5 * np.pi - 2.0 * np.arctan(r)
    lon_rad = np.deg2rad(lon0_deg) + np.arctan2(w_im, w_re)
    lat_deg = np.rad2deg(lat_rad)
    lon_deg = np.mod(np.rad2deg(lon_rad), 360.0)
    return lat_deg, lon_deg


def _mercator_edges(south_deg: float, north_deg: float, n_rows: int) -> np.ndarray:
    """Exact Mercator latitude edges (n_rows + 1) spanning [south_deg, north_deg]."""
    y0 = math.log(math.tan(0.25 * math.pi + 0.5 * math.radians(south_deg)))
    y1 = math.log(math.tan(0.25 * math.pi + 0.5 * math.radians(north_deg)))
    y = np.linspace(y0, y1, n_rows + 1)
    lat = np.rad2deg(2.0 * np.arctan(np.exp(y)) - 0.5 * math.pi)
    lat[0] = south_deg
    lat[-1] = north_deg
    return lat


def _sphere_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    la = np.deg2rad(lat_deg)
    lo = np.deg2rad(lon_deg)
    cl = np.cos(la)
    return np.stack([cl * np.cos(lo), cl * np.sin(lo), np.sin(la)], axis=-1)


def _great_circle_dist(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance (m) on a sphere of radius RADIUS using haversine."""
    p1 = np.deg2rad(lat1)
    p2 = np.deg2rad(lat2)
    dp = p2 - p1
    dl = np.deg2rad(lon2 - lon1)
    a = np.sin(0.5 * dp) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(0.5 * dl) ** 2
    return 2.0 * RADIUS * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _spherical_triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Area (m^2) of spherical triangle with unit vectors a, b, c (..., 3)
    via Van Oosterom & Strackee (1983) exact solid angle formula."""
    cross_bc = np.cross(b, c)
    num = np.abs(np.einsum("...i,...i->...", a, cross_bc))
    den = (
        1.0
        + np.einsum("...i,...i->...", a, b)
        + np.einsum("...i,...i->...", b, c)
        + np.einsum("...i,...i->...", c, a)
    )
    omega = 2.0 * np.arctan2(num, np.maximum(den, 1.0e-30))
    return (RADIUS * RADIUS) * omega


def _spherical_quad_area(sw, se, ne, nw) -> np.ndarray:
    """Exact area (m^2) of spherical quadrilateral (sw, se, ne, nw) unit vectors."""
    return _spherical_triangle_area(sw, se, ne) + _spherical_triangle_area(sw, ne, nw)


def build_tripolar_coordinates(
    *,
    nx: int = GFSV17_NX,
    ny_south: int = GFSV17_NY_SOUTH,
    ny_merc: int = GFSV17_NY_MERC,
    ny_bipolar: int = GFSV17_NY_BIPOLAR,
    south_deg: float = GFSV17_SOUTH_DEG,
    merc_south_deg: float = GFSV17_MERC_SOUTH_DEG,
    join_lat_deg: float = GFSV17_JOIN_LAT_DEG,
    lon0_deg: float = GFSV17_LON0_DEG,
) -> dict[str, np.ndarray]:
    """Construct the exact supergrid (2*ny+1, 2*nx+1) of a Murray (1996)
    tripolar C-grid so T, U, V, and Q coordinates and spherical metrics are
    mutually consistent to machine precision.

    Supergrid indexing (s_j, s_i):
    * Corners Q(j, i) [NE corner of cell (j,i)]: (2*j + 2, 2*i + 2)
    * Cell centers T(j, i): (2*j + 1, 2*i + 1)
    * East faces U(j, i):   (2*j + 1, 2*i + 2)
    * North faces V(j, i):  (2*j + 2, 2*i + 1)
    """
    if nx % 4 != 0:
        raise ValueError(f"tripolar nx must be a multiple of 4, got {nx}")
    ny = ny_south + ny_merc + ny_bipolar
    sny = 2 * ny + 1
    snx = 2 * nx + 1

    # Regular + Mercator supergrid latitudes up to join_lat_deg:
    lat_s = np.linspace(south_deg, merc_south_deg, 2 * ny_south + 1)
    lat_m = _mercator_edges(merc_south_deg, join_lat_deg, 2 * ny_merc)
    lat_reg = np.concatenate([lat_s[:-1], lat_m])  # length 2*(ny_south + ny_merc) + 1
    n_reg = lat_reg.size
    j_join = ny_south + ny_merc

    lon_1d = np.mod(lon0_deg + np.linspace(0.0, 360.0, snx), 360.0)
    lon_1d[-1] = lon_1d[0]

    lat_sg = np.empty((sny, snx), dtype=np.float64)
    lon_sg = np.empty((sny, snx), dtype=np.float64)

    lat_sg[:n_reg, :] = lat_reg[:, None]
    lon_sg[:n_reg, :] = lon_1d[None, :]

    # Bipolar cap supergrid: s_j = n_reg - 1 .. sny - 1 (length 2*ny_bipolar + 1)
    theta_sg = np.linspace(0.0, 2.0 * np.pi, snx)
    alpha_sg = np.linspace(0.5 * np.pi, 0.0, 2 * ny_bipolar + 1)
    lat_bp, lon_bp = bipolar_latlon(
        theta_sg[None, :],
        alpha_sg[:, None],
        join_lat_deg=join_lat_deg,
        lon0_deg=lon0_deg,
    )
    lat_sg[n_reg - 1 :, :] = lat_bp
    lon_sg[n_reg - 1 :, :] = lon_bp

    # Extract T, U, V, Q coordinates
    lat_t = lat_sg[1::2, 1::2].copy()
    lon_t = lon_sg[1::2, 1::2].copy()
    lat_u = lat_sg[1::2, 2::2].copy()
    lon_u = lon_sg[1::2, 2::2].copy()
    lat_v = lat_sg[2::2, 1::2].copy()
    lon_v = lon_sg[2::2, 1::2].copy()
    lat_q = lat_sg[2::2, 2::2].copy()
    lon_q = lon_sg[2::2, 2::2].copy()

    # Exact spherical distances for C-grid faces and cells:
    # dxt(j, i): west face to east face across T(j, i)
    dxt = (
        _great_circle_dist(lat_sg[1::2, 0:-2:2], lon_sg[1::2, 0:-2:2], lat_t, lon_t)
        + _great_circle_dist(lat_t, lon_t, lat_sg[1::2, 2::2], lon_sg[1::2, 2::2])
    )
    # dyt(j, i): south face to north face across T(j, i)
    dyt = (
        _great_circle_dist(lat_sg[0:-2:2, 1::2], lon_sg[0:-2:2, 1::2], lat_t, lon_t)
        + _great_circle_dist(lat_t, lon_t, lat_sg[2::2, 1::2], lon_sg[2::2, 1::2])
    )
    # dxu(j, i): T(j, i) to T(j, i+1) across U(j, i)
    lat_t_e = np.roll(lat_t, -1, axis=1)
    lon_t_e = np.roll(lon_t, -1, axis=1)
    dxu = (
        _great_circle_dist(lat_t, lon_t, lat_u, lon_u)
        + _great_circle_dist(lat_u, lon_u, lat_t_e, lon_t_e)
    )
    # dyu(j, i): SE corner to NE corner along east face U(j, i)
    dyu = (
        _great_circle_dist(lat_sg[0:-2:2, 2::2], lon_sg[0:-2:2, 2::2], lat_u, lon_u)
        + _great_circle_dist(lat_u, lon_u, lat_sg[2::2, 2::2], lon_sg[2::2, 2::2])
    )
    # dxv(j, i): NW corner to NE corner along north face V(j, i)
    dxv = (
        _great_circle_dist(lat_sg[2::2, 0:-2:2], lon_sg[2::2, 0:-2:2], lat_v, lon_v)
        + _great_circle_dist(lat_v, lon_v, lat_sg[2::2, 2::2], lon_sg[2::2, 2::2])
    )
    # dyv(j, i): T(j, i) to T_north(j, i) across V(j, i), including north fold!
    lat_t_n = np.empty_like(lat_t)
    lon_t_n = np.empty_like(lon_t)
    lat_t_n[:-1, :] = lat_t[1:, :]
    lon_t_n[:-1, :] = lon_t[1:, :]
    lat_t_n[-1, :] = lat_t[-1, ::-1]
    lon_t_n[-1, :] = lon_t[-1, ::-1]
    dyv = (
        _great_circle_dist(lat_t, lon_t, lat_v, lon_v)
        + _great_circle_dist(lat_v, lon_v, lat_t_n, lon_t_n)
    )

    # Exact spherical quadrilateral areas for T cells:
    xyz_c = _sphere_xyz(lat_sg[0::2, 0::2], lon_sg[0::2, 0::2])  # (ny+1, nx+1, 3)
    area = _spherical_quad_area(
        xyz_c[:-1, :-1], xyz_c[:-1, 1:], xyz_c[1:, 1:], xyz_c[1:, :-1]
    )

    # Q-point metrics (NE corner of cell (j, i)):
    dxq = 0.5 * (dxv + np.roll(dxv, -1, axis=1))
    dyq_n = np.empty_like(dyu)
    dyq_n[:-1, :] = dyu[1:, :]
    # Across the fold, U(ny-1, i) pairs with U(ny-1, (nx-2-i)%nx)
    u_partner = (nx - 2 - np.arange(nx)) % nx
    dyq_n[-1, :] = dyu[-1, u_partner]
    dyq = 0.5 * (dyu + dyq_n)
    area_q = dxq * dyq

    # Exact local grid rotation angle (cos_rot, sin_rot) at T-points:
    # unit vector along +i (west face -> east face) projected onto geographic (East, North).
    xyz_w = _sphere_xyz(lat_sg[1::2, 0:-2:2], lon_sg[1::2, 0:-2:2])
    xyz_e = _sphere_xyz(lat_sg[1::2, 2::2], lon_sg[1::2, 2::2])
    ti = xyz_e - xyz_w
    ti_norm = np.maximum(np.linalg.norm(ti, axis=-1, keepdims=True), 1.0e-30)
    ti = ti / ti_norm
    la_r = np.deg2rad(lat_t)
    lo_r = np.deg2rad(lon_t)
    east = np.stack([-np.sin(lo_r), np.cos(lo_r), np.zeros_like(lo_r)], axis=-1)
    north = np.stack(
        [-np.sin(la_r) * np.cos(lo_r), -np.sin(la_r) * np.sin(lo_r), np.cos(la_r)],
        axis=-1,
    )
    cos_rot = np.einsum("...k,...k->...", ti, east)
    sin_rot = np.einsum("...k,...k->...", ti, north)
    # Orthogonal check: dot(ti, tj)
    xyz_s = _sphere_xyz(lat_sg[0:-2:2, 1::2], lon_sg[0:-2:2, 1::2])
    xyz_n = _sphere_xyz(lat_sg[2::2, 1::2], lon_sg[2::2, 1::2])
    tj = xyz_n - xyz_s
    tj = tj / np.maximum(np.linalg.norm(tj, axis=-1, keepdims=True), 1.0e-30)
    ortho_cos = np.abs(np.einsum("...k,...k->...", ti, tj))

    # Enforce exact north-fold metric symmetry on row ny-1 (eliminates ~1e-16 trig rounding)
    for arr in (dxt, dyt, area, dxv, dyv):
        arr[-1, :] = 0.5 * (arr[-1, :] + arr[-1, ::-1])
    for arr in (dxu, dyu, dxq, dyq, area_q):
        arr[-1, :] = 0.5 * (arr[-1, :] + arr[-1, u_partner])
    lat_t[-1, :] = 0.5 * (lat_t[-1, :] + lat_t[-1, ::-1])
    lat_v[-1, :] = 0.5 * (lat_v[-1, :] + lat_v[-1, ::-1])
    lat_u[-1, :] = 0.5 * (lat_u[-1, :] + lat_u[-1, u_partner])
    lat_q[-1, :] = 0.5 * (lat_q[-1, :] + lat_q[-1, u_partner])

    return {
        "lat_t2": lat_t,
        "lon_t2": lon_t,
        "lat_u2": lat_u,
        "lon_u2": lon_u,
        "lat_v2": lat_v,
        "lon_v2": lon_v,
        "lat_q2": lat_q,
        "lon_q2": lon_q,
        "dxt": np.maximum(dxt, 1.0),
        "dyt": np.maximum(dyt, 1.0),
        "dxu": np.maximum(dxu, 1.0),
        "dyu": np.maximum(dyu, 1.0),
        "dxv": np.maximum(dxv, 1.0),
        "dyv": np.maximum(dyv, 1.0),
        "dxq": np.maximum(dxq, 1.0),
        "dyq": np.maximum(dyq, 1.0),
        "area": np.maximum(area, 1.0),
        "area_q": np.maximum(area_q, 1.0),
        "cos_rot": cos_rot,
        "sin_rot": sin_rot,
        "ortho_max_cos": float(ortho_cos.max()),
        "j_join": int(j_join),
        "lat_edges_south_deg": np.concatenate([lat_s[::2][:-1], lat_m[::2]]),
        "lon_edges_deg": lon0_deg + np.linspace(0.0, 360.0, nx + 1),
    }


# -- Exact GPU-native Tripolar North-Fold Halo Exchange Operators ------------

def u_fold_indices(nx: int, xp=np):
    """Partner column index for U and Q points across the north fold: (nx - 2 - i) % nx."""
    idx = (nx - 2 - np.arange(nx, dtype=np.int64)) % nx
    return xp.asarray(idx)


def nj_t(a, xp):
    """Northern neighbor of a T-point scalar across the tripolar fold.
    Row ny-1 reads mirrored row ny-1: a[..., ny-1, ::-1]."""
    out = xp.empty_like(a)
    out[..., :-1, :] = a[..., 1:, :]
    out[..., -1, :] = a[..., -1, ::-1]
    return out


def nj2_t(a, xp):
    """Two steps north of a T-point scalar across the tripolar fold (for MC limiter):
    * j <= ny - 3: a[..., j + 2, i]
    * j == ny - 2: a[..., ny - 1, nx - 1 - i]
    * j == ny - 1: a[..., ny - 2, nx - 1 - i] (continuing across fold into partner's south!)."""
    out = xp.empty_like(a)
    if a.shape[-2] >= 3:
        out[..., :-2, :] = a[..., 2:, :]
    if a.shape[-2] >= 2:
        out[..., -2, :] = a[..., -1, ::-1]
        out[..., -1, :] = a[..., -2, ::-1]
    else:
        out[..., -1, :] = a[..., -1, ::-1]
    return out


def nj_u_scalar(a, u_partner, xp):
    """Northern neighbor of a scalar quantity at U or Q points across the fold."""
    out = xp.empty_like(a)
    out[..., :-1, :] = a[..., 1:, :]
    out[..., -1, :] = xp.take(a[..., -1, :], u_partner, axis=-1)
    return out


def nj_u_vec(a, u_partner, xp):
    """Northern neighbor of an eastward vector component at U points across the fold
    (SIGN FLIP across the 180-deg rotated bipolar seam!)."""
    out = xp.empty_like(a)
    out[..., :-1, :] = a[..., 1:, :]
    out[..., -1, :] = -xp.take(a[..., -1, :], u_partner, axis=-1)
    return out


def nj_v_scalar(a, xp):
    """Northern neighbor of a scalar quantity at V points across the fold.
    Since V(ny-1, i) sits ON the fold, moving north steps to V(ny-2, nx-1-i)."""
    out = xp.empty_like(a)
    out[..., :-1, :] = a[..., 1:, :]
    if a.shape[-2] >= 2:
        out[..., -1, :] = a[..., -2, ::-1]
    else:
        out[..., -1, :] = a[..., -1, ::-1]
    return out


def nj_v_vec(a, xp):
    """Northern neighbor of a northward vector component at V points across the fold
    (SIGN FLIP: local +j points south on the opposite side of the seam!)."""
    out = xp.empty_like(a)
    out[..., :-1, :] = a[..., 1:, :]
    if a.shape[-2] >= 2:
        out[..., -1, :] = -a[..., -2, ::-1]
    else:
        out[..., -1, :] = -a[..., -1, ::-1]
    return out


def project_v_fold(v, xp):
    """Enforce exact anti-symmetry v[..., ny-1, i] = -v[..., ny-1, nx-1-i] on the fold."""
    out = v.copy()
    row = out[..., -1, :]
    out[..., -1, :] = 0.5 * (row - row[..., ::-1])
    return out


def project_q_fold(q, u_partner, xp):
    """Enforce exact even symmetry q[..., ny-1, i] = q[..., ny-1, (nx-2-i)%nx] on the fold."""
    out = q.copy()
    row = out[..., -1, :]
    out[..., -1, :] = 0.5 * (row + xp.take(row, u_partner, axis=-1))
    return out


def rotate_geo_to_grid(u_east, v_north, cos_rot, sin_rot):
    """Rotate geographic (east, north) vector into local tripolar grid (+i, +j)."""
    return (
        u_east * cos_rot + v_north * sin_rot,
        -u_east * sin_rot + v_north * cos_rot,
    )


def rotate_grid_to_geo(u_grid, v_grid, cos_rot, sin_rot):
    """Rotate local tripolar grid (+i, +j) vector into geographic (east, north)."""
    return (
        u_grid * cos_rot - v_grid * sin_rot,
        u_grid * sin_rot + v_grid * cos_rot,
    )


# -- TripolarGrid class (API-compatible subclass/companion of OceanGrid) -----

@dataclass
class TripolarOceanGrid:
    """Tripolar Murray (1996) Arakawa C-grid (78 S to 90 N, no 65 N wall).

    Exposes the exact same attribute & ``on(xp)`` contract as :class:`OceanGrid`,
    with ``tripolar = True`` and full 2D horizontal metrics, rotation angles,
    and optional subgrid topographic roughness ``h_rough_m`` for St. Laurent
    (2002) internal-tide abyssal mixing.
    """

    z_edges_m: np.ndarray
    kmt: np.ndarray            # (ny, nx) wet levels, 0 = land
    bottom_dz_m: np.ndarray    # (ny, nx) thickness of the bottom wet cell
    coords: dict               # output of build_tripolar_coordinates(...)
    h_rough_m: np.ndarray | None = None   # (ny, nx) subgrid topographic roughness RMS (m)
    substeps: int = 0
    periodic: bool = True
    tripolar: bool = True
    sha256: str | None = None
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        self.z_edges_m = np.asarray(self.z_edges_m, dtype=np.float64)
        self.kmt = np.asarray(self.kmt, dtype=np.int32).copy()
        self.bottom_dz_m = np.asarray(self.bottom_dz_m, dtype=np.float64).copy()
        self.ny, self.nx = self.kmt.shape
        self.nz = self.z_edges_m.size - 1
        # Enforce exact north-fold symmetry on kmt and bottom_dz_m:
        # cell (ny-1, i) and (ny-1, nx-1-i) share their north face V(ny-1, i).
        kmt_min = np.minimum(self.kmt[-1, :], self.kmt[-1, ::-1])
        bdz_sym = np.where(
            kmt_min > 0,
            np.minimum(self.bottom_dz_m[-1, :], self.bottom_dz_m[-1, ::-1]),
            0.0,
        )
        self.kmt[-1, :] = kmt_min
        self.bottom_dz_m[-1, :] = bdz_sym
        if self.h_rough_m is None:
            self.h_rough_m = np.zeros((self.ny, self.nx), dtype=np.float64)
        else:
            self.h_rough_m = np.asarray(self.h_rough_m, dtype=np.float64).copy()
            self.h_rough_m[-1, :] = 0.5 * (self.h_rough_m[-1, :] + self.h_rough_m[-1, ::-1])
        self._derive()
        if not self.substeps:
            self.substeps = self.barotropic_substeps()
        self._device = {}

    def _derive(self):
        c = self.coords
        nz, ny, nx = self.nz, self.ny, self.nx
        self.lat_t2 = np.asarray(c["lat_t2"], dtype=np.float64)
        self.lon_t2 = np.asarray(c["lon_t2"], dtype=np.float64)
        self.lat_u2 = np.asarray(c["lat_u2"], dtype=np.float64)
        self.lon_u2 = np.asarray(c["lon_u2"], dtype=np.float64)
        self.lat_v2 = np.asarray(c["lat_v2"], dtype=np.float64)
        self.lon_v2 = np.asarray(c["lon_v2"], dtype=np.float64)
        self.lat_q2 = np.asarray(c["lat_q2"], dtype=np.float64)
        self.lon_q2 = np.asarray(c["lon_q2"], dtype=np.float64)
        self.cos_rot = np.asarray(c["cos_rot"], dtype=np.float64)
        self.sin_rot = np.asarray(c["sin_rot"], dtype=np.float64)
        self.j_join = int(c["j_join"])
        self.ortho_max_cos = float(c.get("ortho_max_cos", 0.0))

        # 1D compatibility views (mean row lat / nominal lon)
        self.lat_t = self.lat_t2.mean(axis=1)
        self.lon_t = self.lon_t2[0, :].copy()
        self.lon_edges_deg = np.asarray(c["lon_edges_deg"], dtype=np.float64)
        self.lat_edges_deg = np.concatenate([self.lat_t[:1] - 0.1, 0.5 * (self.lat_t[:-1] + self.lat_t[1:]), [90.0]])

        dz_nom = np.diff(self.z_edges_m)
        self.dz_nom = dz_nom
        self.z_t_nom = 0.5 * (self.z_edges_m[:-1] + self.z_edges_m[1:])
        k = np.arange(nz)[:, None, None]
        kmt = self.kmt[None]
        dzt = np.where(k < kmt - 1, dz_nom[:, None, None], 0.0)
        dzt = np.where(k == kmt - 1, self.bottom_dz_m[None], dzt)
        self.dzt = dzt.astype(np.float64)
        self.tmask = self.dzt > 0.0
        self.H = self.dzt.sum(axis=0)
        east = np.roll(self.dzt, -1, axis=2)
        dzu = np.minimum(self.dzt, east)
        if not self.periodic:
            dzu[:, :, -1] = 0.0
        self.dzu = dzu.astype(np.float32)

        # CRITICAL: North face thickness on row ny-1 connects to mirrored row ny-1!
        north = np.empty_like(self.dzt)
        north[:, :-1, :] = self.dzt[:, 1:, :]
        north[:, -1, :] = self.dzt[:, -1, ::-1]
        self.dzv = np.minimum(self.dzt, north).astype(np.float32)

        self.umask = self.dzu > 0
        self.vmask = self.dzv > 0
        self.Hu = self.dzu.astype(np.float64).sum(axis=0)
        self.Hv = self.dzv.astype(np.float64).sum(axis=0)
        self.wet = self.kmt > 0

        # 2D horizontal metrics (ny, nx)
        self.dxt = np.asarray(c["dxt"], dtype=np.float64)
        self.dyt = np.asarray(c["dyt"], dtype=np.float64)
        self.area = np.asarray(c["area"], dtype=np.float64)
        self.dxu = np.asarray(c["dxu"], dtype=np.float64)
        self.dyu = np.asarray(c["dyu"], dtype=np.float64)
        self.dxv = np.asarray(c["dxv"], dtype=np.float64)
        self.dyv = np.asarray(c["dyv"], dtype=np.float64)
        self.dxq = np.asarray(c["dxq"], dtype=np.float64)
        self.dyq = np.asarray(c["dyq"], dtype=np.float64)
        self.area_q = np.asarray(c["area_q"], dtype=np.float64)

        self.f_t = 2.0 * OMEGA * np.sin(np.deg2rad(self.lat_t2))
        self.f_u = 2.0 * OMEGA * np.sin(np.deg2rad(self.lat_u2))
        self.f_v = 2.0 * OMEGA * np.sin(np.deg2rad(self.lat_v2))
        self.f_q = 2.0 * OMEGA * np.sin(np.deg2rad(self.lat_q2))
        self.beta_t = 2.0 * OMEGA * np.cos(np.deg2rad(self.lat_t2)) / RADIUS

    def barotropic_substeps(self, step_s: float = COUPLING_S) -> int:
        H = np.where(self.wet, self.H, 0.0)
        c = np.sqrt(GRAVITY * H)
        inv = np.sqrt(1.0 / self.dxt ** 2 + 1.0 / self.dyt ** 2)
        with np.errstate(divide="ignore"):
            limit = np.where(self.wet, 1.0 / (c * inv + 1e-30), np.inf)
        dt = BAROTROPIC_SAFETY * float(limit.min())
        return int(math.ceil(step_s / dt))

    @property
    def cells(self) -> int:
        return int(self.tmask.sum())

    def volume(self, xp=np):
        return self.on(xp)["dzt"] * self.on(xp)["area"]

    def on(self, xp) -> dict:
        key = xp.__name__
        if key not in self._device:
            names = (
                "dzt", "dzu", "dzv", "tmask", "umask", "vmask", "H", "Hu", "Hv",
                "dxt", "dyt", "area", "dxu", "dyu", "dxv", "dyv", "f_t", "f_u",
                "f_v", "f_q", "dxq", "dyq", "area_q", "beta_t", "z_t_nom",
                "z_edges_m", "dz_nom", "kmt", "wet", "lat_t", "lon_t",
                "lat_t2", "lon_t2", "lat_u2", "lat_v2", "cos_rot", "sin_rot",
                "h_rough_m",
            )
            out = {name: xp.asarray(getattr(self, name)) for name in names}
            out["u_partner"] = u_fold_indices(self.nx, xp)
            self._device[key] = out
        return self._device[key]

    def to_arrays(self) -> dict:
        c = self.coords
        return {
            "schema": TRIPOLAR_SCHEMA,
            "z_edges_m": self.z_edges_m,
            "kmt": self.kmt.astype(np.int16),
            "bottom_dz_m": self.bottom_dz_m,
            "h_rough_m": self.h_rough_m,
            "substeps": np.asarray(self.substeps, dtype=np.int32),
            "periodic": np.asarray(self.periodic),
            "j_join": np.asarray(self.j_join, dtype=np.int32),
            "ortho_max_cos": np.asarray(self.ortho_max_cos, dtype=np.float64),
            "lon_edges_deg": self.lon_edges_deg,
            "lat_t2": self.lat_t2, "lon_t2": self.lon_t2,
            "lat_u2": self.lat_u2, "lon_u2": self.lon_u2,
            "lat_v2": self.lat_v2, "lon_v2": self.lon_v2,
            "lat_q2": self.lat_q2, "lon_q2": self.lon_q2,
            "dxt": self.dxt, "dyt": self.dyt,
            "dxu": self.dxu, "dyu": self.dyu,
            "dxv": self.dxv, "dyv": self.dyv,
            "dxq": self.dxq, "dyq": self.dyq,
            "area": self.area, "area_q": self.area_q,
            "cos_rot": self.cos_rot, "sin_rot": self.sin_rot,
            "provenance_json": json.dumps(self.provenance, sort_keys=True),
        }

    def write(self, path) -> str:
        digest = write_npz(Path(path), self.to_arrays())
        self.sha256 = digest
        return digest

    @classmethod
    def load(cls, path) -> "TripolarOceanGrid":
        path = Path(path)
        with np.load(path, allow_pickle=False) as d:
            if str(d["schema"]) != TRIPOLAR_SCHEMA:
                raise ValueError(f"{path} is not a tripolar ocean grid ({TRIPOLAR_SCHEMA})")
            coords = {k: d[k] for k in (
                "lat_t2", "lon_t2", "lat_u2", "lon_u2", "lat_v2", "lon_v2",
                "lat_q2", "lon_q2", "dxt", "dyt", "dxu", "dyu", "dxv", "dyv",
                "dxq", "dyq", "area", "area_q", "cos_rot", "sin_rot", "lon_edges_deg",
            )}
            coords["j_join"] = int(d["j_join"])
            coords["ortho_max_cos"] = float(d["ortho_max_cos"])
            grid = cls(
                z_edges_m=d["z_edges_m"],
                kmt=d["kmt"],
                bottom_dz_m=d["bottom_dz_m"],
                coords=coords,
                h_rough_m=d["h_rough_m"],
                substeps=int(d["substeps"]),
                periodic=bool(d["periodic"]),
                provenance=json.loads(str(d["provenance_json"])),
            )
        refuse_older_grid(grid.provenance, path)
        grid.sha256 = sha256_of(path)
        return grid

    def receipt(self) -> dict:
        return {
            "schema": TRIPOLAR_SCHEMA,
            "sha256": self.sha256,
            "tripolar": True,
            "nx": self.nx,
            "ny": self.ny,
            "nz": self.nz,
            "j_join": self.j_join,
            "wet_columns": int(self.wet.sum()),
            "wet_cells": self.cells,
            "substeps": self.substeps,
            "south_deg": float(self.lat_t2.min()),
            "north_deg": float(self.lat_t2.max()),
            "ortho_max_cos": self.ortho_max_cos,
            "min_dx_m": float(self.dxt[self.wet].min()) if self.wet.any() else 0.0,
            "min_dy_m": float(self.dyt[self.wet].min()) if self.wet.any() else 0.0,
        }


# -- Idealized & ETOPO 2022 Tripolar Builders --------------------------------

def idealized_tripolar(
    *,
    nx: int = 128,
    ny_south: int = 12,
    ny_merc: int = 44,
    ny_bipolar: int = 24,
    nz: int = 10,
    depth_m: float | np.ndarray = 4000.0,
    pole_island_deg: float = 4.0,
    z_edges_m: np.ndarray | None = None,
    substeps: int = 0,
    join_lat_deg: float = GFSV17_JOIN_LAT_DEG,
    lon0_deg: float = GFSV17_LON0_DEG,
) -> TripolarOceanGrid:
    """Build an idealized tripolar grid (for cross-pole advection/wave tests).

    When ``pole_island_deg > 0``, places small circular land islands centered
    on the two bipolar coordinate poles (65 N, lon0) and (65 N, lon0+180)
    while leaving the entire Arctic Ocean and North Pole 100% open water.
    """
    coords = build_tripolar_coordinates(
        nx=nx, ny_south=ny_south, ny_merc=ny_merc, ny_bipolar=ny_bipolar,
        join_lat_deg=join_lat_deg, lon0_deg=lon0_deg,
    )
    ny = ny_south + ny_merc + ny_bipolar
    if z_edges_m is None:
        z_edges_m = level_edges_gfsv17(nlev=nz, bottom_m=float(np.max(depth_m)))
    if np.ndim(depth_m) == 0:
        H = np.full((ny, nx), float(depth_m), dtype=np.float64)
    else:
        H = np.asarray(depth_m, dtype=np.float64).copy()
    if pole_island_deg > 0.0:
        lat_t = coords["lat_t2"]
        lon_t = coords["lon_t2"]
        rad_m = math.radians(pole_island_deg) * RADIUS
        for plon in (lon0_deg, (lon0_deg + 180.0) % 360.0):
            dist = _great_circle_dist(lat_t, lon_t, join_lat_deg, plon)
            H[dist < rad_m] = 0.0
    # Enforce exact symmetry on the north fold row
    H[-1, :] = np.minimum(H[-1, :], H[-1, ::-1])
    kmt, bottom = partial_bottom(H, np.asarray(z_edges_m, dtype=np.float64), min_depth_m=0.0)
    return TripolarOceanGrid(
        z_edges_m=z_edges_m,
        kmt=kmt,
        bottom_dz_m=bottom,
        coords=coords,
        substeps=substeps,
        provenance={"idealized_tripolar": True, "pole_island_deg": pole_island_deg},
    )


def _label_tripolar(wet: np.ndarray) -> np.ndarray:
    """4-connected components of ``wet``, periodic in x AND folded at j = ny - 1."""
    from scipy import ndimage

    labels, n = ndimage.label(wet, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    parent = np.arange(n + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        if a and b:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

    ny, nx = wet.shape
    for j in range(ny):
        union(labels[j, 0], labels[j, -1])
    for i in range(nx):
        union(labels[-1, i], labels[-1, nx - 1 - i])
    roots = np.array([find(a) for a in range(n + 1)])
    return roots[labels]


def build_tripolar_grid(
    bed_path,
    surface_path=None,
    *,
    nx: int = GFSV17_NX,
    ny_south: int = GFSV17_NY_SOUTH,
    ny_merc: int = GFSV17_NY_MERC,
    ny_bipolar: int = GFSV17_NY_BIPOLAR,
    nlev: int = GFSV17_NZ,
    south_deg: float = GFSV17_SOUTH_DEG,
    merc_south_deg: float = GFSV17_MERC_SOUTH_DEG,
    join_lat_deg: float = GFSV17_JOIN_LAT_DEG,
    lon0_deg: float = GFSV17_LON0_DEG,
    min_depth_m: float = MIN_DEPTH_M,
) -> tuple[TripolarOceanGrid, dict]:
    """Build an operational GFSv17-class tripolar ocean grid from ETOPO 2022 60s.

    Aggregates ETOPO 2022 60-arc-second bed (and optional surface, so Antarctic
    ice shelves are masked as land) onto the exact curvilinear (lat_t2, lon_t2)
    tripolar cells, computing both wet depth AND subgrid topographic roughness
    ``h_rough_m`` (RMS bottom elevation variance per cell) for St. Laurent
    (2002) internal-tide abyssal mixing.
    """
    bed_path = Path(bed_path)
    coords = build_tripolar_coordinates(
        nx=nx, ny_south=ny_south, ny_merc=ny_merc, ny_bipolar=ny_bipolar,
        south_deg=south_deg, merc_south_deg=merc_south_deg,
        join_lat_deg=join_lat_deg, lon0_deg=lon0_deg,
    )
    z_edges = level_edges_gfsv17(nlev=nlev)
    bed, m0 = _etopo_rows(bed_path, south_deg, 90.0)
    surf = None
    if surface_path is not None:
        surf, _ = _etopo_rows(Path(surface_path), south_deg, 90.0)

    ny = ny_south + ny_merc + ny_bipolar
    lat_t2 = coords["lat_t2"]
    lon_t2 = coords["lon_t2"]
    dxt = coords["dxt"]
    dyt = coords["dyt"]

    # Fast vectorized 5x5 sub-cell stencil sampling of ETOPO 60s around each T-cell
    # center (gives exact area-mean depth, wet fraction, and subgrid RMS roughness
    # in seconds even at full 1440 x 1080 = 1.55M columns!).
    nlat_e, nlon_e = bed.shape
    # Half-widths in degrees for each cell
    dlat_deg = np.rad2deg(dyt / RADIUS)
    dlon_deg = np.rad2deg(dxt / np.maximum(RADIUS * np.cos(np.deg2rad(lat_t2)), 1.0e3))
    dlon_deg = np.minimum(dlon_deg, 30.0)

    offsets = np.linspace(-0.4, 0.4, 5)  # 25 sub-points per ocean cell
    wet_cnt = np.zeros((ny, nx), dtype=np.float64)
    sum_d = np.zeros((ny, nx), dtype=np.float64)
    sum_d2 = np.zeros((ny, nx), dtype=np.float64)
    n_sub = offsets.size * offsets.size

    for oy in offsets:
        slat = np.clip(lat_t2 + oy * dlat_deg, south_deg + 1.0 / 120.0, 90.0 - 1.0 / 120.0)
        ir = np.clip(np.floor((slat + 90.0) * 60.0).astype(np.int64) - m0, 0, nlat_e - 1)
        for ox in offsets:
            slon = np.mod(lon_t2 + ox * dlon_deg, 360.0)
            ic = np.floor(slon * 60.0).astype(np.int64) % nlon_e
            zb = bed[ir, ic].astype(np.float64)
            w = zb < 0.0
            if surf is not None:
                w &= surf[ir, ic] < 0.0
            d = np.where(w, -zb, 0.0)
            wet_cnt += w
            sum_d += d
            sum_d2 += d * d

    wet_frac = wet_cnt / float(n_sub)
    mean_d = np.where(wet_cnt > 0.0, sum_d / np.maximum(wet_cnt, 1.0), 0.0)
    var_d = np.where(wet_cnt > 1.0, np.maximum(sum_d2 / np.maximum(wet_cnt, 1.0) - mean_d * mean_d, 0.0), 0.0)
    h_rough = np.sqrt(var_d)

    ocean = wet_frac >= 0.5
    H = np.where(ocean, np.maximum(mean_d, min_depth_m), 0.0)

    # Open critical global + Arctic straits on nearest grid cell
    report: dict = {"nx": nx, "ny": ny, "nz": nlev, "straits": []}
    for name, slat, slon, sill in STRAITS + ARCTIC_STRAITS:
        dist = _great_circle_dist(lat_t2, lon_t2, slat, slon)
        j, i = np.unravel_index(int(np.argmin(dist)), (ny, nx))
        before = float(H[j, i])
        H[j, i] = max(H[j, i], sill)
        report["straits"].append({
            "name": name, "row": int(j), "col": int(i),
            "lat_t": float(lat_t2[j, i]), "lon_t": float(lon_t2[j, i]),
            "depth_before_m": before, "depth_after_m": float(H[j, i]),
        })

    # Enforce fold symmetry before connected-component flood fill
    H[-1, :] = np.minimum(H[-1, :], H[-1, ::-1])

    # Keep only the single global ocean connected across x-periodicity AND the north fold!
    labels = _label_tripolar(H > 0.0)
    # Seed in equatorial Pacific (0 N, 180 E)
    seed_dist = _great_circle_dist(lat_t2, lon_t2, 0.0, 180.0)
    sj, si = np.unravel_index(int(np.argmin(seed_dist)), (ny, nx))
    seed = int(labels[sj, si])
    if seed == 0:
        raise ValueError("equatorial Pacific seed cell is land")
    keep = labels == seed
    H = np.where(keep, H, 0.0)
    h_rough = np.where(keep, h_rough, 0.0)

    for row in report["straits"]:
        row["connected"] = bool(keep[row["row"], row["col"]])

    # Verify both bipolar poles sit on land
    pole_wet = []
    for plon in (lon0_deg, (lon0_deg + 180.0) % 360.0):
        dist = _great_circle_dist(lat_t2, lon_t2, join_lat_deg, plon)
        pj, pi = np.unravel_index(int(np.argmin(dist)), (ny, nx))
        pole_wet.append({"lon": plon, "lat": join_lat_deg, "wet": bool(H[pj, pi] > 0.0)})
    report["bipolar_poles"] = pole_wet

    kmt, bottom = partial_bottom(H, z_edges, min_depth_m=min_depth_m)
    kmt, bottom, shoaled = shoal_channels(kmt, bottom, z_edges, fold=True)
    report["channel_cells_shoaled"] = shoaled
    provenance = {
        "tripolar": True,
        "channels_shoaled_below_m": CHANNEL_DEPTH_M,
        "etopo_bed": bed_path.name,
        "etopo_bed_sha256": sha256_of(bed_path),
        "etopo_surface_sha256": None if surface_path is None else sha256_of(Path(surface_path)),
        "join_lat_deg": join_lat_deg,
        "lon0_deg": lon0_deg,
        "min_depth_m": min_depth_m,
    }
    grid = TripolarOceanGrid(
        z_edges_m=z_edges,
        kmt=kmt,
        bottom_dz_m=bottom,
        coords=coords,
        h_rough_m=h_rough,
        provenance=provenance,
    )
    report.update(grid.receipt())
    return grid, report


__all__ = [
    "ARCTIC_STRAITS",
    "GFSV17_JOIN_LAT_DEG",
    "GFSV17_LON0_DEG",
    "GFSV17_MERC_SOUTH_DEG",
    "GFSV17_NX",
    "GFSV17_NY",
    "GFSV17_NY_BIPOLAR",
    "GFSV17_NY_MERC",
    "GFSV17_NY_SOUTH",
    "GFSV17_NZ",
    "GFSV17_SOUTH_DEG",
    "TRIPOLAR_SCHEMA",
    "TripolarOceanGrid",
    "bipolar_latlon",
    "build_tripolar_coordinates",
    "build_tripolar_grid",
    "idealized_tripolar",
    "level_edges_gfsv17",
    "nj2_t",
    "nj_t",
    "nj_u_scalar",
    "nj_u_vec",
    "nj_v_scalar",
    "nj_v_vec",
    "project_q_fold",
    "project_v_fold",
    "rotate_geo_to_grid",
    "rotate_grid_to_geo",
    "u_fold_indices",
]
