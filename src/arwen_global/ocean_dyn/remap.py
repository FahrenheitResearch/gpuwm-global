"""Exact first-order conservative remapping between the atmosphere's
Gaussian grid and the ocean grid.

Both grids are separable in longitude and latitude, so every overlap area is
the product of two 1-D overlaps (design 5): in sin(latitude) and in
longitude (periodic).  The atmosphere's cells are bounded in sin(latitude)
by the running sum of its Gauss weights, so each cell's area is exactly
R^2 dlambda w_j, the weight the model itself averages with.

* ``to_ocean(f)``: the overlap-weighted mean of ``f`` over the OWNED
  atmosphere columns (the atmosphere's ocean columns at least half covered
  by wet ocean cells), with any wet ocean cell that overlaps no owned
  column taking its nearest owned column; then the global difference
  between sum_a A_a f_a over the owned columns and sum_o A_o f_o over the
  wet cells is spread evenly per unit area and returned, so the ocean gets
  exactly what the atmosphere exchanged.
* ``to_atmosphere(g)``: the overlap-weighted mean of ``g`` over the wet
  ocean cells of each atmosphere column (defined where the column overlaps
  any wet cell), with the coverage (wet overlap / column area).

A tripolar ocean grid (``tripolar == True``, 2-D cell centres to 90 N) maps
each wet ocean cell whole to the atmosphere cell holding its centre (cell
binning), with the same owned-column, nearest-fill and spread rules; on
the separable grids the overlap path above is unchanged.
"""
from __future__ import annotations

import numpy as np


def _overlap_1d(a_edges, b_edges, period=None):
    """(na, nb) overlap lengths of intervals a and b (both ascending)."""
    a0, a1 = a_edges[:-1, None], a_edges[1:, None]
    out = np.zeros((a_edges.size - 1, b_edges.size - 1))
    shifts = [0.0] if period is None else [-period, 0.0, period]
    for s in shifts:
        b0, b1 = b_edges[None, :-1] + s, b_edges[None, 1:] + s
        out += np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0.0, None)
    return out


def gaussian_edges_mu(sin_lat_or_lat_deg, weights):
    """sin(latitude) edges of Gaussian cells in the grid's own row order
    (returned as (lower, upper) per row)."""
    w = np.asarray(weights, dtype=np.float64)
    lat = np.asarray(sin_lat_or_lat_deg, dtype=np.float64)
    order = np.argsort(lat)
    edges = np.concatenate([[-1.0], -1.0 + np.cumsum(w[order])])
    edges[-1] = 1.0
    lower = np.empty_like(w)
    upper = np.empty_like(w)
    lower[order] = edges[:-1]
    upper[order] = edges[1:]
    return lower, upper


class Remap:
    def __init__(self, ocean_grid, *, atm_lat_deg, atm_weights, atm_nlon: int, atm_ocean,
                 radius_m: float):
        og = ocean_grid
        self.og = og
        self.tripolar = bool(getattr(og, "tripolar", False))
        lat_a = np.asarray(atm_lat_deg, dtype=np.float64)
        lo, hi = gaussian_edges_mu(lat_a, atm_weights)
        # (ny_o, nlat_a) overlap in mu, rows in the atmosphere's own order.
        dl = 2.0 * np.pi / int(atm_nlon)
        self.R2 = float(radius_m) ** 2
        self.area_a = (self.R2 * dl * (hi - lo))[:, None] * np.ones((1, int(atm_nlon)))
        self.area_o = np.broadcast_to(og.area, (og.ny, og.nx)).astype(np.float64)
        self.wet_o = og.wet.astype(np.float64)
        atm_ocean = np.asarray(atm_ocean, dtype=bool)
        # Wet coverage of each atmosphere column.
        self.wet_area_total = float((self.area_o * self.wet_o).sum())
        self._dev = {}

        if not self.tripolar:
            mu_o = np.sin(np.deg2rad(og.lat_edges_deg))
            a0, a1 = mu_o[:-1, None], mu_o[1:, None]
            self.wy = np.clip(np.minimum(a1, hi[None]) - np.maximum(a0, lo[None]), 0.0, None)
            lam_a = (np.arange(int(atm_nlon) + 1) - 0.5) * dl
            lam_o = np.deg2rad(og.lon_edges_deg)
            self.wx = _overlap_1d(lam_o, lam_a, period=2.0 * np.pi)
            wet_overlap = self.wy.T @ self.wet_o @ self.wx * self.R2
            self.coverage = np.clip(wet_overlap / self.area_a, 0.0, 1.0)
            self.owned = atm_ocean & (self.coverage >= 0.5)
            own = self.owned.astype(np.float64)
            den = self.wy @ own @ self.wx.T
            need = og.wet & (den <= 0.0)
            self.fill_ocean = np.nonzero(need.ravel())[0]
            self.fill_atm = np.zeros(0, dtype=np.int64)
            if self.fill_ocean.size:
                from scipy.spatial import cKDTree

                def xyz(lat, lon):
                    la, lo_ = np.deg2rad(lat), np.deg2rad(lon)
                    return np.stack([np.cos(la) * np.cos(lo_), np.cos(la) * np.sin(lo_), np.sin(la)], -1)

                lon_a = np.rad2deg(np.arange(int(atm_nlon)) * dl)
                LA, LO = np.meshgrid(lat_a, lon_a, indexing="ij")
                idx = np.nonzero(self.owned.ravel())[0]
                tree = cKDTree(xyz(LA.ravel()[idx], LO.ravel()[idx]))
                LT, LN = np.meshgrid(og.lat_t, og.lon_t, indexing="ij")
                _, near = tree.query(xyz(LT.ravel()[self.fill_ocean], LN.ravel()[self.fill_ocean]))
                self.fill_atm = idx[near]
            self.den_o = np.where(den > 0.0, den, 1.0)
            self.has_o = den > 0.0
            den_a = self.wy.T @ self.wet_o @ self.wx
            self.den_a = np.where(den_a > 0.0, den_a, 1.0)
            self.has_a = den_a > 0.0
        else:
            self._init_tripolar(lat_a, lo, hi, int(atm_nlon), dl, atm_ocean)

    def _init_tripolar(self, lat_a, lo, hi, atm_nlon: int, dl: float, atm_ocean: np.ndarray):
        """Conservative cell-binning remap between 2D tripolar ocean (78S-90N) and
        Gaussian atmosphere grid.  Every wet ocean cell maps to its containing
        atmosphere cell with exact area weight ``area_o``, so area integrals
        conserve to FP64 machine precision across the North Pole!"""
        from scipy.spatial import cKDTree

        og = self.og
        nlat_a = lat_a.size
        n_atm = nlat_a * atm_nlon
        n_ocn = og.ny * og.nx

        # Sort atmosphere mu intervals ascending for O(N log M) searchsorted lookup
        order = np.argsort(lo)
        lo_s = lo[order]
        mu_t = np.sin(np.deg2rad(og.lat_t2)).ravel()
        pos = np.clip(np.searchsorted(lo_s, mu_t, side="right") - 1, 0, nlat_a - 1)
        ja = order[pos]
        lon_rad = np.deg2rad(og.lon_t2).ravel()
        ia = np.floor(((lon_rad + 0.5 * dl) % (2.0 * np.pi)) / dl).astype(np.int64) % atm_nlon
        atm_idx = ja * atm_nlon + ia  # (n_ocn,) atmosphere cell index for each ocean cell

        wet_flat = og.wet.ravel()
        area_flat = self.area_o.ravel()
        wet_area_per_atm = np.bincount(atm_idx[wet_flat], weights=area_flat[wet_flat], minlength=n_atm)
        self.coverage = np.clip(wet_area_per_atm.reshape(nlat_a, atm_nlon) / self.area_a, 0.0, 1.0)
        self.owned = atm_ocean & (self.coverage >= 0.5)

        owned_flat = self.owned.ravel()
        has_o = wet_flat & owned_flat[atm_idx]
        need = wet_flat & ~has_o
        self.fill_ocean = np.nonzero(need)[0]
        self.fill_atm = np.zeros(0, dtype=np.int64)
        self.o2a_idx = atm_idx.copy()
        if self.fill_ocean.size and owned_flat.any():
            def xyz(lat, lon):
                la, lo_ = np.deg2rad(lat), np.deg2rad(lon)
                return np.stack([np.cos(la) * np.cos(lo_), np.cos(la) * np.sin(lo_), np.sin(la)], -1)

            lon_a = np.rad2deg(np.arange(atm_nlon) * dl)
            LA, LO = np.meshgrid(lat_a, lon_a, indexing="ij")
            idx_own = np.nonzero(owned_flat)[0]
            tree = cKDTree(xyz(LA.ravel()[idx_own], LO.ravel()[idx_own]))
            _, near = tree.query(xyz(og.lat_t2.ravel()[self.fill_ocean], og.lon_t2.ravel()[self.fill_ocean]))
            self.fill_atm = idx_own[near]
            self.o2a_idx[self.fill_ocean] = self.fill_atm

        self.has_a = wet_area_per_atm.reshape(nlat_a, atm_nlon) > 0.0
        self.den_a = np.where(self.has_a, wet_area_per_atm.reshape(nlat_a, atm_nlon), 1.0)
        self.wet_idx = np.nonzero(wet_flat)[0]
        self.wet_atm_idx = atm_idx[self.wet_idx]
        self.wet_areas = area_flat[self.wet_idx]
        self.n_atm = n_atm
        self.atm_shape = (nlat_a, atm_nlon)

    def stats(self) -> dict:
        return {"owned_columns": int(self.owned.sum()),
                "partly_covered_unowned": int(((self.coverage > 0) & ~self.owned).sum()),
                "ocean_cells_filled_from_nearest": int(self.fill_ocean.size),
                "owned_area_m2": float((self.area_a * self.owned).sum()),
                "wet_area_m2": self.wet_area_total}

    def on(self, xp):
        key = xp.__name__
        if key not in self._dev:
            if not self.tripolar:
                names = ("wy", "wx", "area_a", "area_o", "wet_o", "owned", "den_o", "has_o", "den_a",
                         "has_a", "fill_ocean", "fill_atm", "coverage")
            else:
                names = ("area_a", "area_o", "wet_o", "owned", "den_a", "has_a",
                         "o2a_idx", "wet_idx", "wet_atm_idx", "wet_areas", "coverage")
            self._dev[key] = {n: xp.asarray(getattr(self, n)) for n in names}
        return self._dev[key]

    def to_ocean(self, f, xp, *, spread: bool = True):
        """``(g, residual)``: g on the ocean grid (0 off the wet cells) and
        the global residual (units of f times m2).  With ``spread`` (the
        conserved exchanges: heat, fresh water, ice-growth salt) the residual
        is spread evenly over the wet cells; without it (stress, ice cover,
        a temperature to match) g is the plain overlap mean, because a
        uniform offset of an intensive field is a bias everywhere: the owned
        area is 0.78 % smaller than the wet area at T255, so the spread
        shifts every cell by about -0.78 % of the field's global mean."""
        d = self.on(xp)
        f = xp.asarray(f, dtype=xp.float64)
        own = d["owned"]
        fm = xp.where(own, f, 0.0)
        if not self.tripolar:
            num = d["wy"] @ fm @ d["wx"].T
            g = xp.where(d["has_o"], num / d["den_o"], 0.0)
            if self.fill_ocean.size:
                flat = g.reshape(-1)
                flat[d["fill_ocean"]] = fm.reshape(-1)[d["fill_atm"]]
                g = flat.reshape(g.shape)
            g = g * d["wet_o"]
        else:
            g = fm.reshape(-1)[d["o2a_idx"]].reshape(self.og.ny, self.og.nx) * d["wet_o"]
        total_a = xp.sum(fm * d["area_a"])
        total_o = xp.sum(g * d["area_o"])
        residual = total_a - total_o
        if spread:
            g = g + d["wet_o"] * (residual / self.wet_area_total)
        return g, residual

    def to_atmosphere(self, g, xp):
        d = self.on(xp)
        g = xp.asarray(g, dtype=xp.float64) * d["wet_o"]
        if not self.tripolar:
            num = d["wy"].T @ g @ d["wx"]
            return xp.where(d["has_a"], num / d["den_a"], 0.0)
        vals = g.reshape(-1)[d["wet_idx"]] * d["wet_areas"]
        num = xp.bincount(d["wet_atm_idx"], weights=vals, minlength=self.n_atm).reshape(self.atm_shape)
        return xp.where(d["has_a"], num / d["den_a"], 0.0)


__all__ = ["Remap", "gaussian_edges_mu"]
