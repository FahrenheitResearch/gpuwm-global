"""The sub-grid terrain statistics of a column, over the column's own box.

The KIM orographic drag (WRF ``gwd_opt = 1``) launches its waves from ten
statistics of the terrain inside a grid cell: the standard deviation (VAR),
the convexity (CON), the asymmetry in four directions (OA1-OA4) and the
share of the cell above the critical height in the same four (OL1-OL4).
Kim and Arakawa (1995) define them over the cell; MPAS-A computes them so
(``core_init_atmosphere/mpas_init_atm_gwd.F``, BSD licence, whose
definitions these are), and WPS ships them ready made for cells of 10, 20 and
30 minutes and 1 and 2 degrees, to be chosen by the grid's spacing.

Here they are computed from the 30-arc-second terrain the land-surface
statics are built from, over a box ``dx`` on a side centred on the column.
Toward the poles the box covers more source points of a row than of a column;
points along the row are then taken at the stride that keeps them about as
far apart as the rows, so the count of points stays an area.

OPT-IN, EXPERIMENTAL (``ARWEN_GLOBAL_OWN_BOX_TERRAIN=1``): at T255 these
statistics make the drag over land seven times what the ready-made set gives,
and no forecast has been scored with them yet.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path

import numpy as np

#: 1 builds the drag's statistics here; unset or 0 takes WPS's ready-made 10-minute set.  EXPERIMENTAL.
VARIABLE = "ARWEN_GLOBAL_OWN_BOX_TERRAIN"
FIELDS = ("VAR", "CON", "OA1", "OA2", "OA3", "OA4", "OL1", "OL2", "OL3", "OL4")
DATASET = "topo_gmted2010_30s"
#: Kim and Arakawa's critical height, from the standard deviation (m).
CRITICAL_HEIGHT_M, CRITICAL_HEIGHT_PER_M = 1116.2, -0.878


def in_use() -> bool:
    """Whether the orographic drag's statistics are those of the column's own box in this process."""
    raw = os.environ.get(VARIABLE, "").strip()
    if raw not in ("", "0", "1"):
        raise ValueError(f"{VARIABLE} takes 1 or 0, got {raw!r}")
    return raw == "1"


class GlobalTerrain:
    """A WPS_GEOG terrain dataset on a global regular grid, read by whole rows of tiles as they are asked for."""

    def __init__(self, directory: Path, index: dict[str, str]):
        self.directory = Path(directory)
        number = lambda key, default=None: float(index[key] if default is None else index.get(key, default))
        self.tile_x, self.tile_y = int(number("tile_x")), int(number("tile_y"))
        self.border = int(number("tile_bdr", 0))
        self.nx, self.ny = round(360.0 / number("dx")), round(180.0 / number("dy"))
        self.lat0, self.lon0 = number("known_lat"), number("known_lon")
        if (index.get("projection") != "regular_ll" or int(number("wordsize")) != 2 or self.lat0 > 0
                or self.nx % self.tile_x or self.ny % self.tile_y or number("known_x", 1) != 1 or number("known_y", 1) != 1):
            raise ValueError(f"{directory}: not a two-byte global regular_ll terrain stored south to north")
        self.scale = number("scale_factor", 1.0)
        self.dtype = ("<" if index.get("endian", "big").lower() == "little" else ">") + (
            "i2" if index.get("signed", "no").lower() == "yes" else "u2")
        self._held: OrderedDict[int, np.ndarray] = OrderedDict()

    def tiles(self, block: int):
        """The tile files of one row of tiles, west to east."""
        y = f"{block * self.tile_y + 1:05d}-{(block + 1) * self.tile_y:05d}"
        return [self.directory / f"{x + 1:05d}-{x + self.tile_x:05d}.{y}" for x in range(0, self.nx, self.tile_x)]

    def _block(self, block: int) -> np.ndarray:
        if block not in self._held:
            b = self.border
            shape = (self.tile_y + 2 * b, self.tile_x + 2 * b)
            self._held[block] = np.concatenate(
                [np.fromfile(path, dtype=self.dtype).reshape(shape)[b:b + self.tile_y, b:b + self.tile_x]
                 for path in self.tiles(block)], axis=1).astype(np.float32) * np.float32(self.scale)
            while len(self._held) > 2:
                self._held.popitem(last=False)
        self._held.move_to_end(block)
        return self._held[block]

    def row(self, j: int) -> np.ndarray:
        """Source row ``j``; beyond a pole, the row on its other side."""
        turn = j < 0 or j >= self.ny
        j = -j - 1 if j < 0 else 2 * self.ny - 1 - j if j >= self.ny else j
        row = self._block(j // self.tile_y)[j % self.tile_y]
        return np.roll(row, self.nx // 2) if turn else row


def box_statistics(box: np.ndarray) -> dict[str, np.ndarray]:
    """The ten statistics of terrain boxes ``(columns, ny, nx)``, rows south to north, points west to east."""
    n, ny, nx = box.shape
    flat = box.reshape(n, -1)
    mean = flat.mean(axis=1, dtype=np.float64)
    departure = flat - mean[:, None]
    variance = (departure**2).mean(axis=1)
    out = {"VAR": np.sqrt(variance)}
    # The convexity is taken about the mean of the land in the box; the dataset holds 0 over the sea.
    land = flat != 0.0
    about = np.where(land.any(axis=1), flat.sum(axis=1, dtype=np.float64) / np.maximum(land.sum(axis=1), 1), mean)
    fourth = ((flat - about[:, None]) ** 4).mean(axis=1)
    out["CON"] = np.where(variance < 1.0, 0.0, fourth / np.maximum(variance, 1.0) ** 2)
    i, j = np.arange(1, nx + 1)[None, :], np.arange(1, ny + 1)[:, None]
    diagonal = np.floor(i * (ny / nx) + 0.5)
    everywhere = np.ones((ny, nx), dtype=bool)
    high = departure > 0.0
    for name, upwind in (("OA1", (i <= nx // 2) & everywhere), ("OA2", (j <= ny // 2) & everywhere),
                         ("OA3", diagonal < ny - j), ("OA4", diagonal < j)):
        up = (high & upwind.ravel()).sum(axis=1)
        down = high.sum(axis=1) - up
        out[name] = (up - down) / np.maximum(up + down, 1)
    above = flat > (CRITICAL_HEIGHT_M + CRITICAL_HEIGHT_PER_M * out["VAR"])[:, None]
    west, south = i <= nx // 2, j <= ny // 2
    for name, strip in (("OL1", (j >= ny // 4) & (j <= 3 * ny // 4) & everywhere),
                        ("OL2", (i >= nx // 4) & (i <= 3 * nx // 4) & everywhere),
                        ("OL3", west == south), ("OL4", west != south)):
        out[name] = above[:, strip.ravel()].mean(axis=1)
    return out


def column_statistics(terrain: GlobalTerrain, latitude_deg, longitude_deg, dx_m: float, wanted, radius_m: float):
    """The ten planes on a latitude-longitude product grid, zero where ``wanted`` is false."""
    lat, lon = np.asarray(latitude_deg, np.float64), np.asarray(longitude_deg, np.float64)
    per_degree = terrain.ny / 180.0
    side = dx_m * 180.0 * per_degree / (math.pi * radius_m)
    ny = math.ceil(side)
    planes = {name: np.zeros((lat.size, lon.size), dtype=np.float32) for name in FIELDS}
    ic = np.rint((lon - terrain.lon0) * per_degree).astype(np.int64)

    def one_row(r, columns, rows, i):
        for name, value in box_statistics(rows[:, i].transpose(1, 0, 2)).items():
            planes[name][r, columns] = value

    workers = min(16, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    with ThreadPoolExecutor(workers) as pool:
        running: deque = deque()
        for r in np.argsort(lat):
            columns = np.flatnonzero(wanted[r])
            if not columns.size:
                continue
            stretch = 1.0 / max(math.cos(math.radians(lat[r])), 1e-6)
            along = min(math.ceil(side * stretch), terrain.nx // 2)
            stride = max(1, along // ny)
            nx = along // stride
            jc = int(np.rint((lat[r] - terrain.lat0) * per_degree))
            rows = np.stack([terrain.row(jc - ny // 2 + k) for k in range(1, ny + 1)])
            i = (ic[columns][:, None] + stride * (np.arange(1, nx + 1) - nx // 2)) % terrain.nx
            running.append(pool.submit(one_row, r, columns, rows, i))
            while len(running) > 2 * workers:
                running.popleft().result()
        for done in running:
            done.result()
    return planes
