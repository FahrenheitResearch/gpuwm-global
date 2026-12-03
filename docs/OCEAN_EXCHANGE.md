# The ocean exchange (experimental)

`arwen_global.ocean_dyn.exchange` couples the dynamic ocean (`ocean_dyn`: the 1 degree grid or
the 1440 x 1080 x 75 tripolar grid at its 900 s GFSv17-class step) to an atmosphere on any
mesh. It is atmosphere-agnostic: an atmosphere joins as a row of `ATMOSPHERES` (how a point on
the sphere is found in one of its cells), not as a second coupler. gpuwm-hex uses it for
`--ocean-mode coupled` (its MPAS mesh is the `mpas_voronoi` row). Nothing in this package calls
it; ArWen Global's own `[ocean] mode = "dynamic"` keeps its remap (`remap.py`), unchanged.

## Weights

```python
from arwen_global.ocean_dyn import exchange as X
w = X.build_weights(ocean_grid, generators_xyz, atmosphere_open_sea, kind="mpas_voronoi", ns=6,
                    cache_dir="weights/")
ex = X.Exchange(w, cupy)          # or numpy
g = ex.to_ocean(f_atm)            # (ny, nx), 0 on land
h = ex.to_atmosphere(g_ocean)     # owned cells, 0 elsewhere
```

- Every wet ocean cell is cut into `ns x ns` sub-cells, bilinear on the sphere between its four
  corners (the tripolar grid's Q points; the 1 degree grid's edges). Each sub-cell's area is its
  exact spherical-quadrilateral area, scaled so the cell's sub-areas sum to the ocean's own
  `area`. Each sub-cell goes to the atmosphere cell holding its centre; for an MPAS mesh that is
  the nearest generator (each cell is the Voronoi region of its generator). The overlap is
  sampled: about one sub-cell of error along each edge.
- **One coastline.** Sea is the ocean's wet mask. An atmosphere cell exchanges (is *owned*) when
  the atmosphere treats it as open sea (its water cells, lakes excluded) and it overlaps a wet
  ocean cell. A wet ocean cell takes its forcing from the owned cells it overlaps, scaled to its
  whole area; a wet cell that overlaps no owned cell (the atmosphere calls it all land) takes
  the nearest owned cell whole, and is counted (`ocean_cells_fed_from_nearest_owned`, with the
  distance). Land fluxes never enter the ocean; the ocean is written back to owned cells only.
- **Conservation.** One matrix `W[o, a]` (m2) and its transpose: to the ocean
  `F_o = sum_a W F_a / A_o`, back `G_a = sum_o W G_o / S_a`, `S_a = sum_o W[o, a]`. So
  `sum_o A_o F_o = sum_a S_a F_a` and `sum_a S_a G_a = sum_o A_o G_o` to float64 rounding, both
  ways, whatever the sampling. On a card the products run in a fixed order: a rerun is byte for
  byte.
- **The coastline spread.** `S_a` is an owned cell's overlap with ocean water; the atmosphere
  takes its surface fluxes over its whole cell `A_a`, and the two differ wherever the two models'
  coastlines do not agree. Given the atmosphere's own areas (`Exchange(w, xp, atm_area_m2=A)`),
  `to_ocean(f, spread=True)` adds the global difference `sum_a A_a f_a - sum_o A_o F_o` evenly per
  unit area over the wet cells, so the ocean takes exactly what the atmosphere handed over on its
  own cells (ArWen Global's remap rule, `remap.py`), and `coupling_books(..., own_area=True)` keeps
  the books on those areas. Only conserved exchanges are spread (heat, fresh water); a stress, a
  cover or a temperature is not (a uniform offset of those is a bias everywhere). Measured on 60 km
  hex and the 1 degree tripolar grid: `A_a` over the owned cells is 1.0044 x `S_a`, and over the
  first 6 h of 2026-11-20 the overlap alone handed the ocean 7.0e18 J less cooling than hex lost
  (22 % of the net), about 0.9 W m-2 over the wet ocean.
- Cached by the sha256 of every input (`exchange-<key>.npz`).

## The coupled ocean

`X.OceanStepper(grid, init, dt_s=900, xp=cupy, device=K)` steps the dynamic ocean once per
coupling window on card `K`, from forcing on the ocean grid (`q_sw`, `q_ns` W m-2, `taux`, `tauy`
N m-2 geographic, rotated onto a tripolar grid inside, `fw` kg m-2 s-1, `ice` cover), with
restoring, the sponge and the SSS piston off (they would be heat and salt from nowhere in a
coupled run). A tripolar grid steps at 900 s only (a one-hour step blew up the bipolar cap).
`X.coupling_books` returns the window's heat and water the atmosphere handed over against what
the ocean took (relative difference at rounding) and the ocean's own books for the window.

## Scope

Experimental. The sampled geometry is not the exact polygon overlap (conservation does not
depend on it). The exchange carries no runoff routing and no sea-ice state; the host keeps its
own ice. Tests: `tests/test_ocean_exchange.py`.
