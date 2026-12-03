"""The area mean of a regular latitude-longitude field over each Gaussian cell (experimental).

``[initial] terrain_sampling = "area_mean"`` hands the transform this field
instead of the bilinear sample of the analysis terrain at the Gaussian
points.  A cell is bounded in latitude midway between neighbouring Gaussian
latitudes (and by the poles) and in longitude midway between neighbouring
grid longitudes; every source point whose centre falls in it counts, weighted
by the cosine of its latitude.  A cell no source point falls in (a target
grid finer than the source) takes the bilinear value.  The same cells give
the mean square of (source minus a cell value), which
``[initial] orography_filter_drag_variance`` adds to the drag's VAR.
"""
from __future__ import annotations

import numpy as np


def _cell_index(latitude, longitude, grid):
    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)
    glat = np.asarray(grid.latitude_deg, dtype=np.float64)
    glon = np.asarray(grid.longitude_deg, dtype=np.float64)
    order = np.argsort(glat)
    ascending = glat[order]
    edges = np.concatenate(([-90.0], 0.5 * (ascending[1:] + ascending[:-1]), [90.0]))
    rows = order[np.clip(np.searchsorted(edges, lat, side="right") - 1, 0, ascending.size - 1)]
    step = glon[1] - glon[0]
    cols = np.floor(((lon - glon[0] + 0.5 * step) % 360.0) / step).astype(np.int64) % glon.size
    index = (rows[:, None] * glon.size + cols[None, :]).ravel()
    weight = (np.cos(np.deg2rad(lat))[:, None] * np.ones((1, lon.size))).ravel()
    return index, weight, (glat.size, glon.size)


def area_mean(values, latitude, longitude, grid, fallback):
    """The cos-latitude mean of ``values`` (lat x lon) over each cell of ``grid``."""
    index, weight, shape = _cell_index(latitude, longitude, grid)
    v = np.asarray(values, dtype=np.float64).ravel()
    total = np.bincount(index, weights=v * weight, minlength=shape[0] * shape[1])
    norm = np.bincount(index, weights=weight, minlength=shape[0] * shape[1])
    mean = np.where(norm > 0.0, total / np.where(norm > 0.0, norm, 1.0), 0.0).reshape(shape)
    return np.where(norm.reshape(shape) > 0.0, mean, np.asarray(fallback, dtype=np.float64))


__all__ = ["area_mean"]
