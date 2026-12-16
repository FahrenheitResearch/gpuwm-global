# ArWen Global benchmarks: the recipe

This page runs the package's benchmark cases from a fresh install, each in two ways: plain (no switch
set) and under the fast profile (`ARWEN_GLOBAL_TURBO=1`, the package's one fast switch; its members are
in `docs/ARWEN_GLOBAL.md`, "The fast profile"). Every figure is printed by `gpuwm-global bench report`
from the run's own receipt; none is computed by hand.

```bash
pip install "gpuwm-global[gpu]"           # add ,ocean for the coupled case
gpuwm-global bench list                   # the cases and their shapes
gpuwm-global bench show t255              # one case's commands, in order
gpuwm-global bench show t255 --mode profile
```

## The cases

| case | shape | start |
|---|---|---|
| `t127` | T127 L40 (192 x 384 Gaussian grid, about 104 km), the full native physics suite (RRTMGP, the surface layer, Noah, YSU, Morrison, Grell-Freitas, the orographic drag) on the semi-Lagrangian core, 24 h at dt 300 s | GDAS 2024-05-21 00Z |
| `t255` | T255 L40 (384 x 768, about 52 km), the same suite, 48 h at dt 300 s, radiation every 3,000 s | GDAS 2024-05-21 00Z |
| `t511` | T511 L40 (768 x 1536, about 26 km), the same suite, 24 h at dt 300 s, radiation every 1,500 s at a 5,000-column chunk | GDAS 2024-05-21 00Z |
| `ocean-1deg` | the 1 degree x 75 tripolar ocean (360 x 270 x 75, 7.29 million cells) with 5-category mEVP sea ice, the GFSv17-class configuration, 30 days at dt 900 s | GODAS and WOA23, 2025-11-08 00Z; ice from OISST v2.1 |
| `ocean-025` | the 0.25 degree x 75 tripolar ocean (1440 x 1080 x 75, 116.6 million cells), the same | the same |
| `coupled-t255-1deg` | T255 L40 coupled hourly to the 1 degree ocean and sea ice of the coupled-ocean door, 24 h | GDAS 2024-05-21 00Z; the ocean from `gpuwm-ocean init` |

The atmosphere configs ship in the package (`gpuwm-global bench config NAME --out DIR` writes one where
its relative path to `cases/` resolves); the ocean cases are command lines.

## Fetch, prepare, run, report

Each step is its own command, so its time is its own. Fetching and preparing are paid once per case;
the run is the benchmark.

**Atmosphere** (`t127`, `t255`, `t511`; shown for `t255`):

```bash
gpuwm-global fetch-analysis --source gdas --cycle 2024-05-21T00 --out cases/bench-2024052100
gpuwm-global bench config bench_t255_gdas_2024052100_48h --out .
gpuwm-global statics bench_t255_gdas_2024052100_48h.toml
gpuwm-global run bench_t255_gdas_2024052100_48h.toml --outdir out/t255-plain --overwrite
ARWEN_GLOBAL_TURBO=1 gpuwm-global run bench_t255_gdas_2024052100_48h.toml --outdir out/t255-profile --overwrite
gpuwm-global bench report out/t255-plain
gpuwm-global bench report out/t255-profile
```

The run door prices each run against the card before the first step and chooses its latitude bands and
host tier; a card that cannot hold the plan is refused with the figure. T511 is weighed by measured days
(the default step held about 20 GiB live, the fast profile about 29 GiB), so the fast profile at T511
needs a card with more than 32 GB.

**Ocean** (`ocean-1deg`; `ocean-025` is the same with `--kind tripolar_025`). `gpuwm-global bench show
ocean-1deg` prints the download lines (ETOPO 2022 60 s bed and surface, eight GODAS pentads, the WOA23
1991-2020 monthly and annual temperature and salinity, the OISST v2.1 day), then:

```bash
gpuwm-global ocean build-grid --kind tripolar_1deg --etopo-bed ocean-inputs/ETOPO_2022_v1_60s_N90W180_bed.nc --etopo-surface ocean-inputs/ETOPO_2022_v1_60s_N90W180_surface.nc --out ocean-inputs/grid-tripolar_1deg.npz
gpuwm-global ocean build-init --grid ocean-inputs/grid-tripolar_1deg.npz --valid 2025110800 --godas-dir ocean-inputs/godas --woa-dir ocean-inputs/woa23 --out ocean-inputs/init-tripolar_1deg-2025110800.npz
gpuwm-global ocean run --grid ocean-inputs/grid-tripolar_1deg.npz --init ocean-inputs/init-tripolar_1deg-2025110800.npz --godas-dir ocean-inputs/godas --start 2025110800 --days 30 --preset gfsv17 --sea-ice mevp_5cat --ice-start ocean-inputs/oisst/oisst-avhrr-v02r01.20251108.nc --checkpoint-days 10 --out out/ocean-1deg-plain
gpuwm-global bench report out/ocean-1deg-plain
```

A plain run on a card takes the fused binary64 step (the default on a tripolar grid since 0.5.2);
`ARWEN_GLOBAL_TURBO=1` adds the mixed-precision step. On a card of about 80 GB or more the quarter
degree keeps its mixing arrays on the card; on a smaller one it parks them in host memory.

**Coupled** (`coupled-t255-1deg`): `pip install "gpuwm-global[gpu,ocean]"`, then

```bash
gpuwm-global fetch-analysis --source gdas --cycle 2024-05-21T00 --out cases/bench-2024052100
gpuwm-ocean fetch --date 2024-05-21
gpuwm-ocean init --date 2024-05-21 --res 1 --out cases/bench-ocean-1deg
gpuwm-global bench config bench_coupled_t255_gdas_2024052100_24h --out .
gpuwm-global statics bench_coupled_t255_gdas_2024052100_24h.toml
gpuwm-global run bench_coupled_t255_gdas_2024052100_24h.toml --coupled-ocean cases/bench-ocean-1deg --outdir out/coupled-plain --overwrite
gpuwm-global bench report out/coupled-plain
```

## What the report prints

From `arwen-global-receipt.json` (atmosphere) or `ocean-receipt.json` (ocean), written by the run:

- the package version, and the source commit when the package runs from a git checkout;
- the card by memory and compute capability, the number of cards, the latitude bands and what was
  parked in host memory;
- the steps, the step length, the simulated hours or days;
- the warm step: the mean of every step after the first three (radiation steps included; the first
  steps compile kernels), its median, and the mean over all steps; for the ocean, the median step and
  sea-ice step after the first model day;
- the forecast-and-output minutes (the run's whole wall: build, cold start, steps and checkpoints) or,
  for the ocean, the step loop's wall;
- simulated years per day, from the warm step and from the whole wall;
- the peak card memory (live and held, or the ocean's pool peak) and the bytes written;
- the switches in force: the fast parts asked for (the receipt's `turbo` row) or the ocean's switches
  and the kernels it took.

`gpuwm-global bench report RUN_DIR --json` prints the same as JSON. Timings are the card's; read them
on a card nothing else is using, and repeat a run to see its spread.
