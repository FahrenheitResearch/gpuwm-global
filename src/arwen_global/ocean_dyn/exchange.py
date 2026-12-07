"""The atmosphere-ocean exchange for the dynamic ocean: one coupler for any atmosphere mesh.

Experimental, opt-in. Nothing here runs unless a host model asks for it, so every run that does
not (ArWen Global's own ``[ocean] mode = "dynamic"`` included, which keeps its remap in
``remap.py``) is byte for byte what it was.

An atmosphere joins as a row of :data:`ATMOSPHERES` (how a point on the sphere is found in one
of its cells), not as a second coupler. The pieces, all atmosphere-agnostic:

* :func:`build_weights`: first-order conservative weights between the ocean grid (the 1 degree
  grid or the Murray tripolar grid of ``tripolar.py``) and the atmosphere's cells, made by our
  own code on all cores. Every wet ocean cell is cut into ``ns x ns`` sub-cells (bilinear on the
  sphere between its four corners); each sub-cell's area is its exact spherical-quadrilateral
  area, scaled so a cell's sub-areas sum to the ocean's own ``area`` exactly; each sub-cell goes
  to the atmosphere cell holding its centre. The overlap is sampled (about one sub-cell of error
  along each edge); conservation does not depend on the sampling (below).
* One coastline: sea is the ocean's wet mask. An atmosphere cell exchanges with the ocean
  (is OWNED) when the atmosphere treats it as open sea and it overlaps a wet ocean cell. A wet
  ocean cell takes its forcing from the owned cells it overlaps, scaled to its whole area; one
  that overlaps no owned cell (the atmosphere calls all of it land) takes the nearest owned cell
  whole (counted). Land fluxes never enter the ocean; ocean state is written to owned cells only.
* :class:`Exchange`: the remap both ways on the card, one matrix ``W`` and its transpose:
  ``F_o = sum_a W[o,a] F_a / A_o`` and ``G_a = sum_o W[o,a] G_o / S_a`` with
  ``S_a = sum_o W[o,a]``, so ``sum_o A_o F_o == sum_a S_a F_a`` and
  ``sum_a S_a G_a == sum_o A_o G_o`` to rounding, both ways. A fixed-order CSR kernel in
  float64: a rerun is byte for byte.
* :class:`OceanStepper`: the dynamic ocean stepped once per coupling window from forcing on the
  ocean grid, with restoring, the sponge and the SSS piston off (in a coupled run they would be
  heat and salt from nowhere), on the card it is given.
* :func:`coupling_books`: what the atmosphere handed over against what the ocean took, for heat
  and water, per window.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

SCHEMA = "gpuwm.ocean-exchange-weights/v1"
#: The atmospheres the exchange serves, by how a point on the sphere is found in one of their
#: cells. A new atmosphere is a row here (its cells' generator points and areas come from it).
ATMOSPHERES = {
    "mpas_voronoi": {
        "locate": "nearest_generator",
        "doc": "an MPAS mesh: each cell is the Voronoi region of its generator on the sphere, "
               "so a point lies in the cell whose generator is nearest (exact up to ties)",
    },
}
#: sub-cells per ocean cell edge (ns x ns samples a cell)
DEFAULT_SUBCELLS = 6
#: the books' tolerance: what the atmosphere hands over and what the ocean takes, relative
BOOKS_REL_TOL = 1.0e-12
#: a coupled ocean whose top level leaves these (C) has blown up, not warmed
SST_MIN_C = -5.0
SST_MAX_C = 45.0


# -- geometry ------------------------------------------------------------------------------
def unit_xyz(lat_deg, lon_deg) -> np.ndarray:
    la = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lo = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    cl = np.cos(la)
    return np.stack([cl * np.cos(lo), cl * np.sin(lo), np.sin(la)], axis=-1)


def geo_tangent_basis(lat_deg, lon_deg) -> tuple[np.ndarray, np.ndarray]:
    """Local geographic (east, north) unit 3D vectors on the unit sphere."""
    la = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lo = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    sl, cl = np.sin(la), np.cos(la)
    so, co = np.sin(lo), np.cos(lo)
    east = np.stack([-so, co, np.zeros_like(so)], axis=-1)
    north = np.stack([-sl * co, -sl * so, cl], axis=-1)
    return east, north


def _solid_angle(a, b, c) -> np.ndarray:
    """Area of the unit-sphere triangle (a, b, c) (Van Oosterom and Strackee 1983)."""
    num = np.abs(np.einsum("...i,...i->...", a, np.cross(b, c)))
    den = 1.0 + np.einsum("...i,...i->...", a, b) + np.einsum("...i,...i->...", b, c) \
        + np.einsum("...i,...i->...", c, a)
    return 2.0 * np.arctan2(num, np.maximum(den, 1.0e-300))


def ocean_cell_corners(grid) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(sw, se, ne, nw) unit vectors, each (ny, nx, 3), of every ocean T cell.

    Tripolar grid: the Q points (each the north-east corner of its cell), the south row's
    corners on the grid's south edge. Regular grid: its latitude and longitude edges."""
    ny, nx = int(grid.ny), int(grid.nx)
    if getattr(grid, "tripolar", False):
        lat_q, lon_q = np.asarray(grid.lat_q2, dtype=np.float64), np.asarray(grid.lon_q2, dtype=np.float64)
        ne = unit_xyz(lat_q, lon_q)
        nw = np.roll(ne, 1, axis=1)
        lon_e = np.asarray(grid.lon_edges_deg, dtype=np.float64)
        # the south rows are regular in latitude (a linspace supergrid): row 0's centre is the
        # midpoint of its south edge and its north corners
        south = float(2.0 * np.asarray(grid.lat_t2)[0].mean() - lat_q[0].mean())
        s_row = unit_xyz(np.full(nx + 1, south), lon_e)
        se = np.empty_like(ne)
        sw = np.empty_like(ne)
        se[1:] = ne[:-1]
        sw[1:] = nw[:-1]
        se[0] = s_row[1:]
        sw[0] = s_row[:-1]
        return sw, se, ne, nw
    lat_e = np.asarray(grid.lat_edges_deg, dtype=np.float64)
    lon_e = np.asarray(grid.lon_edges_deg, dtype=np.float64)
    la_s = np.broadcast_to(lat_e[:-1, None], (ny, nx))
    la_n = np.broadcast_to(lat_e[1:, None], (ny, nx))
    lo_w = np.broadcast_to(lon_e[None, :-1], (ny, nx))
    lo_e = np.broadcast_to(lon_e[None, 1:], (ny, nx))
    return unit_xyz(la_s, lo_w), unit_xyz(la_s, lo_e), unit_xyz(la_n, lo_e), unit_xyz(la_n, lo_w)


def ocean_cell_centres(grid) -> np.ndarray:
    if getattr(grid, "tripolar", False):
        return unit_xyz(grid.lat_t2, grid.lon_t2)
    la, lo = np.meshgrid(np.asarray(grid.lat_t, dtype=np.float64), np.asarray(grid.lon_t, dtype=np.float64),
                         indexing="ij")
    return unit_xyz(la, lo)


def ocean_area(grid) -> np.ndarray:
    return np.broadcast_to(np.asarray(grid.area, dtype=np.float64), (int(grid.ny), int(grid.nx)))


def _bilinear(sw, se, ne, nw, s, t):
    p = ((1.0 - s) * (1.0 - t))[..., None] * sw + (s * (1.0 - t))[..., None] * se \
        + (s * t)[..., None] * ne + ((1.0 - s) * t)[..., None] * nw
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


def subcells(sw, se, ne, nw, ns: int) -> tuple[np.ndarray, np.ndarray]:
    """For m cells (corners (m, 3) each): sub-cell centres (m, ns*ns, 3) and their unit-sphere
    areas (m, ns*ns), each the exact area of its spherical quadrilateral."""
    k = np.linspace(0.0, 1.0, ns + 1)
    s, t = np.meshgrid(k, k, indexing="xy")             # (ns+1, ns+1): t rows, s columns
    m = sw.shape[0]
    pts = _bilinear(sw[:, None, None, :], se[:, None, None, :], ne[:, None, None, :], nw[:, None, None, :],
                    s[None], t[None])                   # (m, ns+1, ns+1, 3)
    a, b, c, d = pts[:, :-1, :-1], pts[:, :-1, 1:], pts[:, 1:, 1:], pts[:, 1:, :-1]
    area = _solid_angle(a, b, c) + _solid_angle(a, c, d)
    kc = (np.arange(ns) + 0.5) / ns
    sc, tc = np.meshgrid(kc, kc, indexing="xy")
    centre = _bilinear(sw[:, None, None, :], se[:, None, None, :], ne[:, None, None, :], nw[:, None, None, :],
                       sc[None], tc[None])
    return centre.reshape(m, ns * ns, 3), area.reshape(m, ns * ns)


class NearestGenerator:
    """Point location on an MPAS mesh: the cell whose generator is nearest (all cores)."""

    def __init__(self, gen_xyz: np.ndarray):
        from scipy.spatial import cKDTree

        self.tree = cKDTree(np.asarray(gen_xyz, dtype=np.float64))

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        _, idx = self.tree.query(pts, k=1, workers=-1)
        return np.asarray(idx, dtype=np.int64)


def _locator(kind: str, gen_xyz):
    row = ATMOSPHERES.get(kind)
    if row is None:
        raise ValueError(f"the ocean exchange serves the atmospheres {sorted(ATMOSPHERES)}; got {kind!r}")
    if row["locate"] == "nearest_generator":
        return NearestGenerator(gen_xyz)
    raise ValueError(f"atmosphere row {kind!r} names no locator this exchange has")


# -- weights -------------------------------------------------------------------------------
@dataclass
class ExchangeWeights:
    """The used weights W[o, a] (m2, ocean metric) in both CSR layouts, and what built them."""

    ny: int
    nx: int
    n_atm: int
    wet_index: np.ndarray        # (n_wet,) flat ocean index of each wet cell, ascending
    area_o: np.ndarray           # (n_wet,) the ocean's own cell area
    a2o_indptr: np.ndarray       # rows: wet cells
    a2o_cols: np.ndarray         # atmosphere cells
    a2o_w: np.ndarray            # W / A_o
    o2a_indptr: np.ndarray       # rows: atmosphere cells
    o2a_cols: np.ndarray         # wet-cell positions
    o2a_w: np.ndarray            # W / S_a
    s_area: np.ndarray           # (n_atm,) exchange area of each atmosphere cell (0 off owned cells)
    overlap_area: np.ndarray     # (n_atm,) wet overlap before the owned rule (m2)
    owned: np.ndarray            # (n_atm,) bool
    stats: dict = field(default_factory=dict)

    def arrays(self) -> dict:
        out = {k: getattr(self, k) for k in ("wet_index", "area_o", "a2o_indptr", "a2o_cols", "a2o_w",
                                             "o2a_indptr", "o2a_cols", "o2a_w", "s_area", "overlap_area",
                                             "owned")}
        out.update(schema=np.asarray(SCHEMA), ny=np.asarray(self.ny), nx=np.asarray(self.nx),
                   n_atm=np.asarray(self.n_atm), stats_json=np.asarray(json.dumps(self.stats, sort_keys=True)))
        return out

    @classmethod
    def from_arrays(cls, d) -> "ExchangeWeights":
        if str(d["schema"]) != SCHEMA:
            raise ValueError(f"not an exchange weights file ({SCHEMA})")
        return cls(ny=int(d["ny"]), nx=int(d["nx"]), n_atm=int(d["n_atm"]),
                   **{k: np.asarray(d[k]) for k in ("wet_index", "area_o", "a2o_indptr", "a2o_cols", "a2o_w",
                                                    "o2a_indptr", "o2a_cols", "o2a_w", "s_area",
                                                    "overlap_area", "owned")},
                   stats=json.loads(str(d["stats_json"])))


def _digest(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(str(p.dtype).encode())
            h.update(str(p.shape).encode())
            h.update(np.ascontiguousarray(p).tobytes())
        else:
            h.update(json.dumps(p, sort_keys=True).encode())
    return h.hexdigest()


def build_weights(grid, gen_xyz: np.ndarray, atm_sea: np.ndarray, *, kind: str = "mpas_voronoi",
                  ns: int = DEFAULT_SUBCELLS, atm_area_m2: np.ndarray | None = None,
                  cache_dir=None, chunk_cells: int = 100_000, log=None) -> ExchangeWeights:
    """The exchange weights between ``grid`` (an ``ocean_dyn`` grid) and an atmosphere whose
    cells are found by row ``kind`` from ``gen_xyz`` (n_atm, 3). ``atm_sea`` (n_atm,) is where the
    atmosphere has open sea (its water cells, lakes excluded). Cached by the sha256 of every
    input when ``cache_dir`` is given."""
    gen_xyz = np.ascontiguousarray(np.asarray(gen_xyz, dtype=np.float64))
    gen_xyz = gen_xyz / np.linalg.norm(gen_xyz, axis=-1, keepdims=True)
    atm_sea = np.asarray(atm_sea, dtype=bool).ravel()
    n_atm = int(gen_xyz.shape[0])
    if atm_sea.shape != (n_atm,):
        raise ValueError(f"atm_sea must have one value per atmosphere cell ({n_atm}); got {atm_sea.shape}")
    if int(ns) < 1:
        raise ValueError("ns must be a positive integer")
    wet = np.asarray(grid.wet, dtype=bool)
    area = ocean_area(grid)
    key = _digest(SCHEMA, kind, int(ns), gen_xyz, atm_sea, wet, np.ascontiguousarray(area),
                  str(getattr(grid, "sha256", "")))
    path = None
    if cache_dir is not None:
        path = Path(cache_dir) / f"exchange-{key[:24]}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as d:
                w = ExchangeWeights.from_arrays(d)
            w.stats = {**w.stats, "cache": str(path), "cache_hit": True}
            return w
    t0 = time.perf_counter()
    locate = _locator(kind, gen_xyz)
    sw, se, ne, nw = ocean_cell_corners(grid)
    ny, nx = wet.shape
    wet_index = np.flatnonzero(wet.ravel()).astype(np.int64)
    n_wet = int(wet_index.size)
    area_o = area.ravel()[wet_index].astype(np.float64)
    swf, sef, nef, nwf = (c.reshape(-1, 3)[wet_index] for c in (sw, se, ne, nw))
    rows, cols, vals = [], [], []
    for lo in range(0, n_wet, int(chunk_cells)):
        hi = min(n_wet, lo + int(chunk_cells))
        centre, sub = subcells(swf[lo:hi], sef[lo:hi], nef[lo:hi], nwf[lo:hi], int(ns))
        sub = sub * (area_o[lo:hi] / sub.sum(axis=1))[:, None]   # each cell's sub-areas sum to A_o
        a = locate(centre.reshape(-1, 3))
        o = np.repeat(np.arange(lo, hi, dtype=np.int64), int(ns) * int(ns))
        k = o * n_atm + a
        uk, inv = np.unique(k, return_inverse=True)
        acc = np.bincount(inv, weights=sub.ravel(), minlength=uk.size)
        rows.append(uk // n_atm)
        cols.append(uk % n_atm)
        vals.append(acc)
    r = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    c = np.concatenate(cols) if cols else np.zeros(0, np.int64)
    v = np.concatenate(vals) if vals else np.zeros(0, np.float64)
    overlap = np.bincount(c, weights=v, minlength=n_atm)
    owned = atm_sea & (overlap > 0.0)
    keep = owned[c]
    own_sum = np.bincount(r[keep], weights=v[keep], minlength=n_wet)
    has = own_sum > 0.0
    # a wet cell whose every overlap the atmosphere calls land: its nearest owned cell, whole
    orphan = np.flatnonzero(~has)
    r_used = r[keep]
    c_used = c[keep]
    v_used = v[keep] * (area_o[r_used] / own_sum[r_used])
    orphan_km = np.zeros(0)
    if orphan.size:
        owned_idx = np.flatnonzero(owned)
        if owned_idx.size == 0:
            raise ValueError("no atmosphere cell is both open sea and over ocean water: nothing to couple")
        from scipy.spatial import cKDTree

        tree = cKDTree(gen_xyz[owned_idx])
        cen = ocean_cell_centres(grid).reshape(-1, 3)[wet_index[orphan]]
        dist, near = tree.query(cen, k=1, workers=-1)
        orphan_km = 2.0 * np.arcsin(np.clip(np.asarray(dist) / 2.0, 0.0, 1.0)) * 6371.0
        r_used = np.concatenate([r_used, orphan])
        c_used = np.concatenate([c_used, owned_idx[np.asarray(near, dtype=np.int64)]])
        v_used = np.concatenate([v_used, area_o[orphan]])
    order = np.lexsort((c_used, r_used))
    r_used, c_used, v_used = r_used[order], c_used[order], v_used[order]
    s_area = np.bincount(c_used, weights=v_used, minlength=n_atm)
    a2o_indptr = np.zeros(n_wet + 1, dtype=np.int64)
    np.cumsum(np.bincount(r_used, minlength=n_wet), out=a2o_indptr[1:])
    a2o_w = v_used / area_o[r_used]
    order_t = np.lexsort((r_used, c_used))
    o2a_cols = r_used[order_t]
    o2a_rows = c_used[order_t]
    o2a_indptr = np.zeros(n_atm + 1, dtype=np.int64)
    np.cumsum(np.bincount(o2a_rows, minlength=n_atm), out=o2a_indptr[1:])
    o2a_w = v_used[order_t] / np.where(s_area[o2a_rows] > 0.0, s_area[o2a_rows], 1.0)
    stats = {
        "atmosphere": kind, "subcells_per_edge": int(ns), "n_atm": n_atm, "wet_ocean_cells": n_wet,
        "atm_sea_cells": int(atm_sea.sum()), "owned_cells": int(owned.sum()),
        "atm_sea_cells_off_ocean_water": int((atm_sea & ~(overlap > 0.0)).sum()),
        "atm_land_cells_over_ocean_water": int((~atm_sea & (overlap > 0.0)).sum()),
        "atm_land_overlap_area_m2": float(overlap[~atm_sea].sum()),
        "ocean_cells_fed_from_nearest_owned": int(orphan.size),
        "ocean_cells_fed_from_nearest_owned_area_m2": float(area_o[orphan].sum()) if orphan.size else 0.0,
        "nearest_owned_distance_km_max": float(orphan_km.max()) if orphan_km.size else 0.0,
        "nearest_owned_distance_km_mean": float(orphan_km.mean()) if orphan_km.size else 0.0,
        "pairs": int(v_used.size), "wet_area_m2": float(area_o.sum()), "exchange_area_m2": float(s_area.sum()),
        "seconds": time.perf_counter() - t0, "key": key,
    }
    if atm_area_m2 is not None:
        aa = np.asarray(atm_area_m2, dtype=np.float64).ravel()
        stats["owned_atm_area_m2"] = float(aa[owned].sum())
        stats["owned_atm_area_over_exchange_area"] = float(aa[owned].sum() / max(s_area.sum(), 1.0))
    w = ExchangeWeights(ny=int(ny), nx=int(nx), n_atm=n_atm, wet_index=wet_index, area_o=area_o,
                        a2o_indptr=a2o_indptr, a2o_cols=c_used.astype(np.int64), a2o_w=a2o_w,
                        o2a_indptr=o2a_indptr, o2a_cols=o2a_cols.astype(np.int64), o2a_w=o2a_w,
                        s_area=s_area, overlap_area=overlap, owned=owned, stats=stats)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **w.arrays())
        tmp.replace(path)
        w.stats = {**w.stats, "cache": str(path), "cache_hit": False}
    if log is not None:
        log(f"ocean exchange weights: {n_wet} wet ocean cells x {n_atm} atmosphere cells, {v_used.size} pairs, "
            f"{int(owned.sum())} owned, {orphan.size} fed from the nearest owned cell, {stats['seconds']:.1f} s")
    return w


# -- the remap on the card -----------------------------------------------------------------
_CSR_SRC = r"""
extern "C" __global__ void ocean_exchange_csr(
    const long long* __restrict__ indptr, const long long* __restrict__ cols,
    const double* __restrict__ w, const double* __restrict__ x, double* __restrict__ y,
    const long long n)
{
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    double s = 0.0;
    for (long long p = indptr[r]; p < indptr[r + 1]; ++p) {
        s = __fma_rn(w[p], x[cols[p]], s);
    }
    y[r] = s;
}
"""
_KERNELS: dict = {}


def _csr_kernel(cp):
    dev = int(cp.cuda.Device().id)
    if dev not in _KERNELS:
        _KERNELS[dev] = cp.RawKernel(_CSR_SRC, "ocean_exchange_csr")
    return _KERNELS[dev]


def _csr(xp, indptr, cols, w, x, n):
    """y = A x in a fixed order per row (byte for byte on a rerun), float64."""
    x = xp.ascontiguousarray(xp.asarray(x, dtype=xp.float64).ravel())
    y = xp.empty(n, dtype=xp.float64)
    threads = 256
    if n:
        _csr_kernel(xp)(((n + threads - 1) // threads,), (threads,), (indptr, cols, w, x, y, np.int64(n)))
    return y


def _csr_vectorized(indptr, cols, w, x, n):
    """The same product on the host, vectorized (sums in row order through np.add.reduceat)."""
    prod = w * np.asarray(x, dtype=np.float64).ravel()[cols]
    y = np.zeros(n, dtype=np.float64)
    nz = np.flatnonzero(np.diff(indptr) > 0)
    if nz.size:
        y[nz] = np.add.reduceat(prod, indptr[nz])
    return y


class Exchange:
    """The remap both ways on one module (numpy or the current CuPy card).

    ``atm_area_m2`` (n_atm,): the atmosphere's own cell areas on the ocean's sphere. The weights
    give each owned cell its wet overlap ``S_a``; the atmosphere takes its surface fluxes over its
    whole cell ``A_a``, and the two differ along every coast where the two models' coastlines do
    not agree. With the areas given, :meth:`to_ocean` with ``spread=True`` (the conserved exchanges:
    heat, fresh water) spreads the global difference evenly over the wet cells per unit area, so the
    ocean takes exactly what the atmosphere handed over on its own cells: ArWen Global's remap
    rule (``remap.py``), carried here."""

    def __init__(self, weights: ExchangeWeights, xp=np, atm_area_m2=None, *,
                 grid=None, atm_lat_deg=None, atm_lon_deg=None):
        self.w = weights
        self.xp = xp
        names = ("wet_index", "area_o", "a2o_indptr", "a2o_cols", "a2o_w", "o2a_indptr", "o2a_cols", "o2a_w",
                 "s_area")
        self.d = {k: xp.asarray(getattr(weights, k)) for k in names}
        self.d["owned"] = xp.asarray(weights.owned)
        self.n_wet = int(weights.wet_index.size)
        self.n_atm = int(weights.n_atm)
        self.shape_o = (int(weights.ny), int(weights.nx))
        self.wet_area = float(np.asarray(weights.area_o, dtype=np.float64).sum())
        self.d["area_a"] = None
        area_a_host = None
        if atm_area_m2 is not None:
            area_a_host = np.asarray(atm_area_m2, dtype=np.float64).ravel()
            if area_a_host.shape != (self.n_atm,):
                raise ValueError(f"atm_area_m2 must have one value per atmosphere cell ({self.n_atm}); got {area_a_host.shape}")
            self.d["area_a"] = xp.asarray(area_a_host)
        #: the last spread residual (units of the field times m2): what the coast moved
        self.last_residual = 0.0
        self.tripolar = bool(getattr(grid, "tripolar", False)) if grid is not None else False
        self._vec_ready = False
        self._runoff_ready = False
        if atm_lat_deg is not None and atm_lon_deg is not None:
            ea, na = geo_tangent_basis(np.asarray(atm_lat_deg, dtype=np.float64).ravel(),
                                       np.asarray(atm_lon_deg, dtype=np.float64).ravel())
            self.d["atm_east"] = xp.asarray(np.ascontiguousarray(ea))
            self.d["atm_north"] = xp.asarray(np.ascontiguousarray(na))
            if grid is not None:
                if self.tripolar:
                    lat_o = np.asarray(grid.lat_t2, dtype=np.float64)
                    lon_o = np.asarray(grid.lon_t2, dtype=np.float64)
                    self.d["cos_rot"] = xp.asarray(np.asarray(grid.cos_rot, dtype=np.float64))
                    self.d["sin_rot"] = xp.asarray(np.asarray(grid.sin_rot, dtype=np.float64))
                else:
                    lat_o, lon_o = np.meshgrid(np.asarray(grid.lat_t, dtype=np.float64),
                                               np.asarray(grid.lon_t, dtype=np.float64), indexing="ij")
                eo, no = geo_tangent_basis(lat_o, lon_o)
                self.d["ocn_east"] = xp.asarray(np.ascontiguousarray(eo))
                self.d["ocn_north"] = xp.asarray(np.ascontiguousarray(no))
                self._vec_ready = True
            if area_a_host is not None:
                owned_host = np.asarray(weights.owned, dtype=bool)
                owned_idx = np.flatnonzero(owned_host)
                non_owned = np.flatnonzero(~owned_host)
                if owned_idx.size and non_owned.size:
                    from scipy.spatial import cKDTree

                    gen_a = unit_xyz(atm_lat_deg, atm_lon_deg)
                    tree = cKDTree(gen_a[owned_idx])
                    _, near = tree.query(gen_a[non_owned], k=1, workers=-1)
                    dst = owned_idx[np.asarray(near, dtype=np.int64)]
                    order = np.lexsort((non_owned, dst))
                    dst_s = dst[order]
                    src_s = non_owned[order]
                    indptr = np.zeros(self.n_atm + 1, dtype=np.int64)
                    np.cumsum(np.bincount(dst_s, minlength=self.n_atm), out=indptr[1:])
                    rw = area_a_host[src_s] / np.maximum(area_a_host[dst_s], 1.0e-300)
                    self.d["runoff_indptr"] = xp.asarray(indptr)
                    self.d["runoff_cols"] = xp.asarray(src_s.astype(np.int64))
                    self.d["runoff_w"] = xp.asarray(rw.astype(np.float64))
                    self._runoff_ready = True

    def _mv(self, which: str, x, n):
        d = self.d
        if self.xp is np:
            return _csr_vectorized(d[which + "_indptr"], d[which + "_cols"], d[which + "_w"], x, n)
        return _csr(self.xp, d[which + "_indptr"], d[which + "_cols"], d[which + "_w"], x, n)

    def to_ocean(self, f_atm, *, spread: bool = False):
        """An atmosphere field (per unit area, on its cells) on the ocean grid (ny, nx): the
        owned cells' values, area-weighted over each wet cell; 0 on land.

        ``spread`` (needs ``atm_area_m2``; for the conserved exchanges only, never for a stress, a
        cover or a temperature, where a uniform offset is a bias everywhere): the global difference
        sum_a A_a f_a - sum_o A_o g_o over the owned cells is added evenly per unit area over the
        wet cells, so sum_o A_o g_o equals what the atmosphere handed over on its own areas."""
        xp = self.xp
        f_atm = xp.where(self.d["owned"], xp.asarray(f_atm, dtype=xp.float64).ravel(), 0.0)
        g = xp.zeros(self.shape_o[0] * self.shape_o[1], dtype=xp.float64)
        gw = self._mv("a2o", f_atm, self.n_wet)
        if spread:
            if self.d["area_a"] is None:
                raise ValueError("to_ocean(spread=True) needs the atmosphere's own cell areas (Exchange(atm_area_m2=))")
            residual = xp.sum(f_atm * self.d["area_a"]) - xp.sum(gw * self.d["area_o"])
            gw = gw + residual / self.wet_area
            self.last_residual = residual
        g[self.d["wet_index"]] = gw
        return g.reshape(self.shape_o)

    def to_atmosphere(self, g_ocean):
        """An ocean field (ny, nx) on the atmosphere's owned cells (0 elsewhere)."""
        xp = self.xp
        gw = xp.asarray(g_ocean, dtype=xp.float64).ravel()[self.d["wet_index"]]
        return self._mv("o2a", gw, self.n_atm)

    def integral_atm(self, f_atm, *, own_area: bool = False) -> float:
        """sum over the owned cells of f times the exchange area S_a, or (``own_area``) times the
        atmosphere's own cell area A_a."""
        xp = self.xp
        f = xp.where(self.d["owned"], xp.asarray(f_atm, dtype=xp.float64).ravel(), 0.0)
        if own_area:
            if self.d["area_a"] is None:
                raise ValueError("integral_atm(own_area=True) needs Exchange(atm_area_m2=)")
            return float(xp.sum(f * self.d["area_a"]))
        return float(xp.sum(f * self.d["s_area"]))

    def integral_ocean(self, g_ocean) -> float:
        xp = self.xp
        gw = xp.asarray(g_ocean, dtype=xp.float64).ravel()[self.d["wet_index"]]
        return float(xp.sum(gw * self.d["area_o"]))

    def to_ocean_vector(self, u_east, v_north, *, to_grid: bool = True):
        """Remap geographic (east, north) atmosphere vector field to the ocean grid via 3D Cartesian
        tangent-vector projection (singularity-free across the North Pole), and rotate into the
        Murray tripolar (+i, +j) frame when ``to_grid`` is True on a tripolar grid."""
        if not self._vec_ready:
            raise ValueError("to_ocean_vector requires Exchange(..., grid=grid, atm_lat_deg=..., atm_lon_deg=...)")
        xp = self.xp
        u = xp.where(self.d["owned"], xp.asarray(u_east, dtype=xp.float64).ravel(), 0.0)
        v = xp.where(self.d["owned"], xp.asarray(v_north, dtype=xp.float64).ravel(), 0.0)
        ea, na = self.d["atm_east"], self.d["atm_north"]
        vx = self.to_ocean(u * ea[:, 0] + v * na[:, 0], spread=False)
        vy = self.to_ocean(u * ea[:, 1] + v * na[:, 1], spread=False)
        vz = self.to_ocean(u * ea[:, 2] + v * na[:, 2], spread=False)
        eo, no = self.d["ocn_east"], self.d["ocn_north"]
        u_geo = vx * eo[..., 0] + vy * eo[..., 1] + vz * eo[..., 2]
        v_geo = vx * no[..., 0] + vy * no[..., 1] + vz * no[..., 2]
        if to_grid and self.tripolar:
            from .tripolar import rotate_geo_to_grid

            return rotate_geo_to_grid(u_geo, v_geo, self.d["cos_rot"], self.d["sin_rot"])
        return u_geo, v_geo

    def to_atmosphere_vector(self, u_ocean, v_ocean, *, from_grid: bool = True):
        """Remap ocean vector field (tripolar (+i, +j) when ``from_grid`` on a tripolar grid, else
        geographic) to atmosphere geographic (east, north) on owned sea cells (0 elsewhere)."""
        if not self._vec_ready:
            raise ValueError("to_atmosphere_vector requires Exchange(..., grid=grid, atm_lat_deg=..., atm_lon_deg=...)")
        xp = self.xp
        uo = xp.asarray(u_ocean, dtype=xp.float64)
        vo = xp.asarray(v_ocean, dtype=xp.float64)
        if from_grid and self.tripolar:
            from .tripolar import rotate_grid_to_geo

            u_geo, v_geo = rotate_grid_to_geo(uo, vo, self.d["cos_rot"], self.d["sin_rot"])
        else:
            u_geo, v_geo = uo, vo
        eo, no = self.d["ocn_east"], self.d["ocn_north"]
        vx = self.to_atmosphere(u_geo * eo[..., 0] + v_geo * no[..., 0])
        vy = self.to_atmosphere(u_geo * eo[..., 1] + v_geo * no[..., 1])
        vz = self.to_atmosphere(u_geo * eo[..., 2] + v_geo * no[..., 2])
        ea, na = self.d["atm_east"], self.d["atm_north"]
        u_atm = vx * ea[:, 0] + vy * ea[:, 1] + vz * ea[:, 2]
        v_atm = vx * na[:, 0] + vy * na[:, 1] + vz * na[:, 2]
        return xp.where(self.d["owned"], u_atm, 0.0), xp.where(self.d["owned"], v_atm, 0.0)

    def route_runoff(self, runoff_atm):
        """Conservatively route non-owned (land) runoff onto each cell's nearest owned coastal sea cell
        in deterministic fixed-order float64 CSR arithmetic (sum_owned A_a * out == sum_land A_a * runoff)."""
        xp = self.xp
        if not self._runoff_ready:
            return xp.zeros(self.n_atm, dtype=xp.float64)
        src = xp.where(~self.d["owned"], xp.maximum(xp.asarray(runoff_atm, dtype=xp.float64).ravel(), 0.0), 0.0)
        return self._mv("runoff", src, self.n_atm)


# -- the ocean ----------------------------------------------------------------------------------
def coupled_params(grid, dt_s: float, *, sea_ice: str = "none"):
    """The dynamic ocean's parameters in a coupled run: the GFSv17 class on a tripolar grid (its
    900 s step), the stage-1 class on the 1 degree grid at the same step; restoring, sponge and the
    SSS piston off; the grid's barotropic substeps for the step."""
    from .model import OceanParams

    if sea_ice not in ("none", "mevp", "mevp_5cat"):
        raise ValueError(f"coupled ocean sea_ice must be 'none' or 'mevp'; got {sea_ice!r}")
    ocean_sea_ice = "mevp_5cat" if sea_ice in ("mevp", "mevp_5cat") else "none"
    if ocean_sea_ice != "none" and not getattr(grid, "tripolar", False):
        raise ValueError("coupled sea_ice='mevp' requires a tripolar ocean grid")
    if getattr(grid, "tripolar", False):
        from .driver import gfsv17_settings

        p = replace(OceanParams(), **gfsv17_settings(grid))
        if abs(float(dt_s) - float(p.dt)) > 1.0e-9:
            raise ValueError(f"the coupled tripolar ocean steps at its GFSv17-class {p.dt:g} s and couples every "
                             f"step; a coupling of {dt_s:g} s is refused (a one-hour step blew up the bipolar cap)")
    else:
        p = replace(OceanParams(), dt=float(dt_s))
    p = replace(p, sss_piston_m_per_day=None, sst_restoring_days=None, sponge=False, sea_ice=ocean_sea_ice)
    return replace(p, substeps=grid.barotropic_substeps(p.dt))


class OceanStepper:
    """The dynamic ocean (and optional 5-category mEVP sea ice) in a coupled run, on the card it is built on."""

    _ICE_PREFIX = "ice__"
    _FRAZIL_KEY = "ice__carried_frazil_j_m2"

    def __init__(self, grid_path, init_path, *, dt_s: float = 900.0, xp=np, device: int | None = None,
                 sea_ice: str = "none"):
        from .grid import OceanGrid
        from .init import OceanInit
        from .model import OceanModel

        self.xp = xp
        self.device = device
        self.sea_ice_mode = "mevp" if str(sea_ice) in ("mevp", "mevp_5cat") else str(sea_ice)
        self.grid = OceanGrid.load(grid_path)
        self.init = OceanInit(init_path)
        if self.init.provenance.get("grid_sha256") not in (None, self.grid.sha256):
            raise ValueError(f"the ocean initial file {init_path} was built on another ocean grid "
                             f"({self.init.provenance.get('grid_sha256')}, not {self.grid.sha256})")
        self.params = coupled_params(self.grid, dt_s, sea_ice=self.sea_ice_mode)
        with self._on():
            self.model = OceanModel(self.grid, self.params, xp, targets=None)
        self.ice_model = getattr(self.model, "sea_ice_model", None)
        if self.sea_ice_mode == "mevp" and self.ice_model is None:
            raise RuntimeError(
                "coupled sea_ice='mevp' requested, but OceanModel.sea_ice_model was not initialized"
            )
        self.state = None
        self.ice_state = None
        self.carried_frazil = None
        self.last_ice_heat_to_ocean_j = 0.0
        self.steps = 0
        self.seconds = 0.0

    def _on(self):
        import contextlib

        if self.xp is np or self.device is None:
            return contextlib.nullcontext()
        return self.xp.cuda.Device(int(self.device))

    def start(self, theta_delta_top=None, mixed_layer=True, *,
              ice_conc=None, ice_thickness=None, ice_snow_m=None):
        """The initial state from the init file; ``theta_delta_top`` (ny, nx, C) is added over each
        column's mixed layer (the atmosphere's analysis SST matched on its open sea)."""
        a = self.init.arrays
        theta = np.asarray(a["theta"], dtype=np.float64).copy()
        if theta_delta_top is not None:
            delta = np.asarray(theta_delta_top, dtype=np.float64)
            g = self.grid
            mld = _mixed_layer_depth(theta, np.asarray(a["salt"]), g) if mixed_layer else np.zeros(delta.shape)
            within = (g.z_t_nom[:, None, None] <= np.maximum(mld, 10.0)[None]) & g.tmask
            theta = np.where(within, theta + delta[None], theta)
        with self._on():
            self.state = self.model.new_state(theta, a["salt"], a["u"], a["v"], a["eta"])
            if self.ice_model is not None:
                from .sea_ice_mevp import CAT_BOUNDS_M, NCAT

                g = self.grid
                wet = np.asarray(g.wet, dtype=bool)
                a_host = np.zeros((NCAT, g.ny, g.nx), dtype=np.float64)
                v_host = np.zeros_like(a_host)
                vs_host = np.zeros_like(a_host)
                if ice_conc is not None:
                    conc = np.where(wet, np.clip(np.asarray(ice_conc, dtype=np.float64), 0.0, 1.0), 0.0)
                    if ice_thickness is not None:
                        h_np = np.where(conc > 0.01, np.maximum(np.asarray(ice_thickness, dtype=np.float64), 0.30), 0.0)
                    else:
                        nh = np.asarray(g.lat_t2) > 0.0
                        h_np = np.where(conc > 0.01, np.where(nh, 1.5, 1.0), 0.0)
                    sn_np = (np.where(conc > 0.01, np.clip(np.asarray(ice_snow_m, dtype=np.float64), 0.0, 1.0), 0.0)
                             if ice_snow_m is not None else np.zeros_like(conc))
                    for n in range(NCAT):
                        lo, hi = CAT_BOUNDS_M[n], CAT_BOUNDS_M[n + 1]
                        in_cat = (conc > 0.01) & (h_np >= lo) & (h_np < hi)
                        a_host[n] = np.where(in_cat, conc, 0.0)
                        v_host[n] = a_host[n] * np.where(in_cat, h_np, 0.0)
                        vs_host[n] = a_host[n] * np.where(in_cat, sn_np, 0.0)
                self.ice_state = self.ice_model.new_state(
                    a_cat=a_host, v_cat=v_host, vs_cat=vs_host, t_ice_c=-5.0, t_snow_c=-8.0
                )
                self.carried_frazil = self.xp.zeros((g.ny, g.nx), dtype=self.xp.float64)
        return self.state

    def top_c(self):
        return self.state["theta"][0]

    def surface_currents_grid(self):
        """Top-level ocean velocity averaged to T-points in grid (+i, +j) coordinates (m s-1)."""
        with self._on():
            u0 = self.state["u"][0].astype(self.xp.float64)
            v0 = self.state["v"][0].astype(self.xp.float64)
            u_t = 0.5 * (u0 + self.model.wx(u0))
            v_t = 0.5 * (v0 + self.model.sj(v0))
            wet = self.model.g["wet"]
            return self.xp.where(wet, u_t, 0.0), self.xp.where(wet, v_t, 0.0)

    def sea_ice_fields(self) -> dict | None:
        """Current mEVP sea-ice concentration, mean thickness (m), surface temp (K), and snow (kg m-2)."""
        if self.ice_model is None or self.ice_state is None:
            return None
        xp = self.xp
        with self._on():
            st = self.ice_state
            wet = self.model.g["wet"]
            a_cat = st["a_cat"]
            a_sum = xp.clip(a_cat.sum(axis=0), 0.0, 1.0)
            v_sum = st["v_cat"].sum(axis=0)
            vs_sum = st["vs_cat"].sum(axis=0)
            has = wet & (a_sum > 1.0e-6)
            denom = xp.where(has, a_sum, 1.0)
            h_mean = xp.where(has, v_sum / denom, 0.0)
            tsf_c = xp.where(has, (a_cat * st["t_sf"]).sum(axis=0) / denom, -1.8)
            snow_weasd = xp.where(has, vs_sum * 330.0 / denom, 0.0)
            return {
                "ice_conc": xp.where(wet, a_sum, 0.0),
                "ice_thickness_m": h_mean,
                "ice_tsfc_k": tsf_c + 273.15,
                "snow_weasd_kg_m2": snow_weasd,
            }

    def step(self, fc: dict) -> dict:
        t0 = time.perf_counter()
        self.last_ice_heat_to_ocean_j = 0.0
        with self._on():
            fc = dict(fc)
            pre_rotated = bool(fc.pop("_stress_rotated", False))
            if getattr(self.grid, "tripolar", False) and not pre_rotated:
                from .tripolar import rotate_geo_to_grid

                g = self.model.g
                fc["taux"], fc["tauy"] = rotate_geo_to_grid(fc["taux"], fc["tauy"], g["cos_rot"], g["sin_rot"])
                if "taux_ice" in fc and "tauy_ice" in fc:
                    fc["taux_ice"], fc["tauy_ice"] = rotate_geo_to_grid(
                        fc["taux_ice"], fc["tauy_ice"], g["cos_rot"], g["sin_rot"]
                    )
            if self.ice_model is not None and self.ice_state is not None:
                xp = self.xp
                dt = float(self.params.dt)
                taux_i = fc.pop("taux_ice", fc["taux"])
                tauy_i = fc.pop("tauy_ice", fc["tauy"])
                ice_fc = {
                    "taux_air": taux_i,
                    "tauy_air": tauy_i,
                    "u_ocn": self.state["u"][0].astype(xp.float64),
                    "v_ocn": self.state["v"][0].astype(xp.float64),
                    "eta": self.state["eta"],
                    "t_ocn_c": self.state["theta"][0],
                    "s_ocn": self.state["salt"][0],
                }
                for k in ("f_sw_down", "f_lw_down", "t_air_c", "q_sens_lat_up", "snowfall_kg_m2_s"):
                    if k in fc:
                        ice_fc[k] = fc.pop(k)
                if self.carried_frazil is not None:
                    ice_fc["frazil_j_m2"] = self.carried_frazil
                self.ice_state, idg = self.ice_model.step(self.ice_state, ice_fc)
                a_i = idg["ice_fraction"]
                fc["ice"] = a_i
                fc["ice_u"], fc["ice_v"] = self.ice_state["u_ice"], self.ice_state["v_ice"]
                q_ice_ocn = idg["q_ocn_delta_j_m2"]
                fc["q_ns"] = fc["q_ns"] + q_ice_ocn / dt
                fc["ice_growth_m"] = idg["ice_vol_change_m"]
                wet = self.model.g["wet"]
                area2 = self.model.g["area"] * wet
                self.last_ice_heat_to_ocean_j = float((xp.where(wet, q_ice_ocn, 0.0) * area2).sum())
            else:
                for k in ("taux_ice", "tauy_ice", "f_sw_down", "f_lw_down", "t_air_c",
                          "q_sens_lat_up", "snowfall_kg_m2_s"):
                    fc.pop(k, None)
            self.state, diag = self.model.step(self.state, fc, consume=True)
            if self.ice_model is not None:
                frazil = diag.get("frazil_j_m2")
                self.carried_frazil = (self.xp.zeros((self.grid.ny, self.grid.nx), dtype=self.xp.float64)
                                       if frazil is None else frazil)
        self.steps += 1
        self.seconds += time.perf_counter() - t0
        return diag

    def check(self, t_s: float) -> dict:
        """Refuse a blown-up ocean by name before the atmosphere sees it."""
        xp = self.xp
        with self._on():
            top = self.state["theta"][0]
            wet = self.model.g["wet"]
            finite = bool(xp.isfinite(top[wet]).all())
            hot = float(xp.max(xp.where(wet, top, -100.0)))
            cold = float(xp.min(xp.where(wet, top, 100.0)))
        if not finite or hot > SST_MAX_C or cold < SST_MIN_C:
            raise FloatingPointError(
                f"coupled ocean: the top level reached {hot:.2f} / {cold:.2f} C (finite: {finite}) in the window "
                f"ending at {t_s:.0f} s (allowed {SST_MIN_C:g} to {SST_MAX_C:g} C); nothing was handed to the atmosphere")
        return {"sst_max_c": hot, "sst_min_c": cold}

    def flat_state(self) -> dict:
        from .model import STATE_DTYPES

        out = {k: self.state[k] for k in STATE_DTYPES}
        if self.ice_model is not None and self.ice_state is not None:
            for k, v in self.ice_state.items():
                out[self._ICE_PREFIX + k] = v
            if self.carried_frazil is not None:
                out[self._FRAZIL_KEY] = self.carried_frazil
        return out

    def restore(self, arrays: dict) -> None:
        from .model import STATE_DTYPES

        missing = [k for k in STATE_DTYPES if k not in arrays]
        if missing:
            raise ValueError(f"the coupled ocean restart has no {', '.join(missing)}")
        with self._on():
            self.state = {k: self.xp.asarray(np.asarray(arrays[k]), dtype=STATE_DTYPES[k]) for k in STATE_DTYPES}
            if self.ice_model is not None:
                ice_keys = [k for k in arrays if k.startswith(self._ICE_PREFIX) and k != self._FRAZIL_KEY]
                if not ice_keys:
                    raise ValueError("the coupled ocean restart has no sea-ice state arrays")
                self.ice_state = {
                    k[len(self._ICE_PREFIX):]: self.xp.asarray(np.asarray(arrays[k]))
                    for k in ice_keys
                }
                if self._FRAZIL_KEY in arrays:
                    self.carried_frazil = self.xp.asarray(np.asarray(arrays[self._FRAZIL_KEY]), dtype=self.xp.float64)
                else:
                    self.carried_frazil = self.xp.zeros((self.grid.ny, self.grid.nx), dtype=self.xp.float64)

    def identity(self) -> dict:
        return {"ocean": "arwen_global.ocean_dyn", "grid_sha256": self.grid.sha256,
                "init_sha256": self.init.sha256, "init_valid_utc": self.init.valid_utc,
                "tripolar": bool(getattr(self.grid, "tripolar", False)),
                "shape": [int(self.grid.nz), int(self.grid.ny), int(self.grid.nx)],
                "parameters": self.params.identity()}


def _mixed_layer_depth(theta, salt, grid, drho=0.03):
    from .eos import density

    z = grid.z_t_nom[:, None, None]
    rho = density(theta, salt, 0.0 * z)
    deeper = (rho - rho[0][None] > drho) & grid.tmask
    k = np.argmax(deeper, axis=0)
    return np.where(deeper.any(axis=0), grid.z_t_nom[k], grid.H)


def coupling_books(ex: Exchange, *, heat_atm_j_m2, water_atm_kg_m2, fc: dict, window_s: float,
                   ocean_books_before=None, ocean_books_after=None, own_area: bool = False,
                   heat_gross_j_m2=None, water_gross_kg_m2=None, ice_heat_to_ocean_j: float = 0.0) -> dict:
    """The window's books: heat (J) and water (kg) the owned atmosphere cells handed over
    (sum S_a x the window's integral; with ``own_area``, sum A_a x it: what the atmosphere itself
    lost, which the ocean takes in full when heat and water were remapped with ``spread``) against
    what the ocean took (sum A_o x forcing x window), and their relative differences on both the
    net scale (legacy) and the strictly non-zero gross-flux scale (``heat_gross_rel``,
    ``water_gross_rel``: cannot cross zero diurnally, still catches any conservation leak)."""
    xp = ex.xp
    h_atm = ex.integral_atm(heat_atm_j_m2, own_area=own_area)
    w_atm = ex.integral_atm(water_atm_kg_m2, own_area=own_area)
    h_gross = ex.integral_atm(xp.abs(heat_atm_j_m2) if heat_gross_j_m2 is None else xp.abs(heat_gross_j_m2),
                              own_area=own_area)
    w_gross = ex.integral_atm(xp.abs(water_atm_kg_m2) if water_gross_kg_m2 is None else xp.abs(water_gross_kg_m2),
                              own_area=own_area)
    h_ocn = ex.integral_ocean((xp.asarray(fc["q_ns"]) + xp.asarray(fc["q_sw"])) * window_s)
    w_ocn = ex.integral_ocean(xp.asarray(fc["fw"]) * window_s)
    h_scale = max(h_gross, abs(h_atm), abs(h_ocn), 1.0e-300)
    w_scale = max(w_gross, abs(w_atm), abs(w_ocn), 1.0e-300)
    out = {
        "atm_area": "own" if own_area else "exchange",
        "heat_atm_j": h_atm, "heat_ocean_j": h_ocn,
        "heat_gross_j": h_gross,
        "heat_rel": abs(h_atm - h_ocn) / max(abs(h_atm), abs(h_ocn), 1.0e-300),
        "heat_gross_rel": abs(h_atm - h_ocn) / h_scale,
        "water_atm_kg": w_atm, "water_ocean_kg": w_ocn,
        "water_gross_kg": w_gross,
        "water_rel": abs(w_atm - w_ocn) / max(abs(w_atm), abs(w_ocn), 1.0e-300),
        "water_gross_rel": abs(w_atm - w_ocn) / w_scale,
    }
    if ocean_books_before is not None and ocean_books_after is not None:
        from .model import BOOKS

        b0 = np.asarray(ocean_books_before, dtype=np.float64)
        b1 = np.asarray(ocean_books_after, dtype=np.float64)
        ii = BOOKS.index
        out["ocean_heat_sources_j"] = float(b1[ii("heat_sources_j")] - b0[ii("heat_sources_j")])
        out["ocean_frazil_j"] = float(b1[ii("frazil_j")] - b0[ii("frazil_j")])
        out["ocean_restoring_heat_j"] = float(b1[ii("restoring_heat_j")] - b0[ii("restoring_heat_j")])
        out["ocean_sponge_heat_j"] = float(b1[ii("sponge_heat_j")] - b0[ii("sponge_heat_j")])
        out["ocean_ice_heat_j"] = float(ice_heat_to_ocean_j)
        surface = out["ocean_heat_sources_j"] - out["ocean_frazil_j"] - out["ocean_restoring_heat_j"] \
            - out["ocean_sponge_heat_j"] - out["ocean_ice_heat_j"]
        out["ocean_surface_heat_j"] = surface
        out["ocean_surface_vs_atm_rel"] = abs(surface - h_atm) / max(abs(surface), abs(h_atm), 1.0e-300)
        out["ocean_surface_vs_atm_gross_rel"] = abs(surface - h_atm) / max(h_gross, abs(surface), abs(h_atm), 1.0e-300)
    return out


__all__ = ["ATMOSPHERES", "BOOKS_REL_TOL", "DEFAULT_SUBCELLS", "Exchange", "ExchangeWeights", "OceanStepper",
           "build_weights", "coupled_params", "coupling_books", "geo_tangent_basis", "ocean_cell_corners", "subcells", "unit_xyz"]
