# ArWen Global: the dynamic ocean (stage 1, experimental, off by default)

`[ocean] mode = "dynamic"` couples the atmosphere to a three-dimensional ocean
with currents: a hydrostatic Boussinesq primitive-equation model on z\*
levels, Arakawa C grid, split-explicit free surface, KPP mixed layer, GM eddy
transport (Ferrari et al. 2010), the Wright (1997) equation of state and
two-band shortwave penetration.  It runs on the card beside the atmosphere,
in the same CuPy, and couples once an hour.  Without the table nothing of it
exists in a run: no array, key, hash or receipt row (every shipped config's
hash is the one v0.2.1 wrote).

This page states what was measured.  Where a gate failed it says so.

## The ocean

| | |
|---|---|
| grid | 360 x 209 x 50: 1 deg in longitude; 1/3 deg in latitude within 10 deg of the equator, a geometric ramp to 1 deg at 30 deg, 1 deg poleward; 78S to 65N |
| levels | 22 of 10 m to 220 m, tanh-stretched to 5500 m; partial bottom cells |
| sea floor | ETOPO 2022 60 s (bed for depth, surface elevation so ice shelves are land); one connected ocean flood-filled from the equatorial Pacific; Caspian and Black Sea left to the slab; hand-opened straits: Gibraltar, Bab-el-Mandeb, Hormuz, Lombok, Ombai, Timor, Makassar, Florida, Gulf of California; below 2,000 m no cell is one cell wide in either direction (such a cell ends one level up: 4,854 cells in 3,858 columns, 0.4 % of the volume) |
| step | 3600 s (the coupling interval), 36 barotropic substeps |
| north of 65N, closed seas | the slab ocean and its thermodynamic ice, exactly as `mode = "slab"`; a 60-65N sponge toward WOA23 stands in for the Nordic Seas |
| fresh water | virtual salt flux (P - E on open water, brine from ice growth), global mean removed; SSS restoring to WOA23 at 50 m / 300 days; rivers: the land's runoff goes, mass for mass, to the nearest ocean column at once (no delay, no river network) |
| sea ice | the slab's thermodynamic ice on the atmosphere grid; under ice the ocean gives it a basal heat flux and the frazil it makes |

## Turning it on

```toml
[ocean]
mode = "dynamic"
climatology = "climatology-t255-mld.npz"   # as for the slab
slab_qflux = "qflux-t255.npz"              # the slab's, for the columns the ocean does not cover
dynamic_grid = "ocean-grid-v1.npz"
dynamic_initial = "ocean-init-2026080100.npz"
# dynamic_sss_restoring_m_per_day = 0.1667   # "none" turns it off
# dynamic_gm_kappa_m2_s = 800.0

[sea_ice]
mode = "match"            # thermodynamic, as for the slab
```

`climatology` and `slab_qflux` are the slab ocean's two files
(`docs/ARWEN_GLOBAL_OCEAN.md`): the climatology from the pinned public OISST
and WOA18 rows, and the Q-flux file from the last checkpoint of a
calibration run, a climatology run with `qflux_calibration = true` (the
TOML on that page, "The switch"); `LAST_CHECKPOINT` is the last
`arwen_global_step*.npz` the calibration run wrote:

```
gpuwm-global climatology fetch --with-mld
gpuwm-global climatology build CONFIG.toml --with-mld --out climatology-t255-mld.npz
gpuwm-global run CALIBRATION.toml --outdir out/calibration
gpuwm-global climatology qflux LAST_CHECKPOINT --out qflux-t255.npz
```

The two ocean files are built on a Linux host:

```
gpuwm-global ocean build-grid --etopo-bed ETOPO_2022_v1_60s_N90W180_bed.nc --etopo-surface ETOPO_2022_v1_60s_N90W180_surface.nc --out ocean-grid-v1.npz
gpuwm-global ocean build-init --grid ocean-grid-v1.npz --valid 2026070200 --godas-dir godas --woa-dir woa23 --out ocean-init-2026070200.npz
gpuwm-global ocean run --grid ocean-grid-v1.npz --init ocean-init-2026070200.npz --godas-dir godas --start 2026070200 --days 30 --out spinup
gpuwm-global ocean init-from-state --grid ocean-grid-v1.npz --base-init ocean-init-2026080100.npz --state spinup/state-000720.npz --out ocean-init-spun-2026080100.npz
```

`ocean run` resumes by default: run into an `--out` folder that already holds `state-*.npz`, it
continues from the newest of them (bit for bit the run that was not stopped) and says so on its first
line. `--fresh` starts over instead: it removes the earlier run's own files in `--out` first and says
so. Both hold for every `ocean run` on this page.

`build-init` reads NOAA GODAS pentads (`https://ftp.cpc.ncep.noaa.gov/godas/pentad/YYYY/godas.P.YYYYMMDD.grb`,
no login) and the WOA23 1991-2020 monthly and annual temperature and salinity
(NCEI).  GODAS's depth-mean velocity is dropped: kept, it drained the Amazon
shelf in two days on this grid's sea floor.

The start's temperature and salinity take each source's own water only:
GODAS where it has water at a cell's depth; else GODAS's water at that depth
carried through the model's own water (never across land), unless it would
lie lighter under the cell above; else the cell above plus WOA23 annual's
change with depth (below GODAS's deepest level, 4,478 m, and in basins
closed at that depth).  WOA23's temperature is in-situ and is taken to
potential temperature (UNESCO 1983); the sponge rows' WOA23 targets too.
Until 0.5.0 each GODAS level was creep-filled across land and WOA23's
in-situ temperature took over below 4,478 m (Fixed in 0.5.0, below).  The ocean-only `run` spins the
model's own barotropic flow up under the GODAS pentad fluxes; its state is
the coupled run's start.

The 2-D fields (the ocean-only run's GODAS forcing, the start's sea level,
the WOA23 surface-salinity targets) are taken from the source's sea only as
well: a cell takes its source sea points' mean where they carry half its
interpolation weight, and the model's other sea cells take it through the
model's own water (on both grids; `init.sea_to_points`).  Until 0.5.0 they
were creep-filled over the source's land, so a sea GODAS holds as land took
the values beyond its coast.  Each field takes its own sea points (GODAS's stress has fewer than
its heat flux).  Scope: on the 1 degree ocean-only run this costs 60S-60N
SST rmse 0.839 -> 0.843 K at day 15 (from GODAS 2026-10-20), all of it in
the 1,281 map cells that moved (1.258 -> 1.324 K), mostly the western Java
Sea (+0.66 -> +1.37 K against OISST), because GODAS's own Java Sea flux
carries GODAS's relaxation of its too-cold Java Sea; that run is not
restored by default (its SST is a forecast), and `--sst-restore-days 5`
(GODAS's own rate on the 10 m top level) removes it (the western Java Sea
-0.32 K at day 15), labelled "restored to observed SST at 5 days: not a
forecast score".

### A restored run's SST is not a forecast score

With `--sst-restore-days D` (on by default on a tripolar grid, below) the
ocean-only run pulls its top level toward GODAS's SST, an analysis of the
observed SST, so its SST error against OISST is not a forecast score.  The
run says so wherever it reports SST: each row of `rows.jsonl` carries
`sst_note` ("restored to observed SST at D days: not a forecast score"),
the log says it at the start and each day, and the SST map's title carries
it.  What such a run is judged by: the currents, temperature and salinity
below the top level, the ice, and the heat the restoring supplies: each
day's row carries its area mean (`sst_restoring_flux_mean_w_m2`, W m-2 into
the sea) and its largest magnitude and where
(`sst_restoring_flux_max_abs_w_m2`, `sst_restoring_flux_max_where`), and
`--maps` draws its day mean (`RESTOREFLUX` in `maps-dayNNN.nc`).  A large
restoring flux marks where the forcing's own flux is wrong.  A coupled run
never restores: `[ocean] dynamic_sst_restoring_days` is refused by name on
either grid kind.

## Measured

Unless stated, on a shared RTX 4090 and a Linux CPU, 2026-11-14.

**Parts.**  Equation of state within 0.011 kg m-3 of the UNESCO EOS-80
one-atmosphere values.  The conservative remap closes to 0 and 1e-16 relative
at T127, T255 and T383.  The GRIB1 reader agrees with eccodes exactly.  The
grid file is byte-reproducible.  CPU and GPU agree to 1e-10 after two forced
steps.  An ocean restart is bitwise.

**Mixed layer.**  Free convection (1e-7 m2 s-3 into N2 = 1e-5) deepens within
12 % of the entrainment law.  Wind-driven deepening (Kato-Phillips, u\* =
0.01 m/s, N2 = 1e-4) is 27 % shallow at 30 h on the model's 10 m levels
(10 % at 1-2 m levels): the 15 % gate FAILS at the model's resolution.

**Idealised** (on the card).  An ocean at rest over the real sea floor stays
at rest within 2.8 mm/s after 30 days (gate 5 mm/s).  Heat, salt and volume
are conserved to 2.0e-15, 2.9e-15 and 1.9e-16 relative over 1000
random-forcing steps.  A wind-driven gyre in a flat box carries the Sverdrup
transport within 2.1 % at mid-basin (gate 10 %; -20 % at 45N and -54 % at
49N, next to the northern wall).  A front slumps with the eddy transport on,
at no volume change.  The equatorial Kelvin and Rossby waves pass their
gates as `tools/ocean_dyn_gates.py` measures them since 0.2.4 (RTX 5090, 60
days): the Kelvin crest fitted over days 10-40 runs +2.4 % against the
first baroclinic mode's c1 = 2.046 m/s (gate 3 %), and the first Rossby
crest +3.4 % against the n = 1 dispersion relation for the bump the test
launches (gate 5 %); the amplitude falls from 4.0 to 2.75 K in 60 days.
The model is the one that failed the earlier form of the gate (Kelvin
+6.6 %, Rossby -10.9 %): that form fitted days 5-25, when the crest still
overlaps the 8-degree source bump (every window starting at day 10 or later
reads +1.7 to +2.7 %), and held the Rossby crest to c1/3, the long-wave
limit, which a bump only three deformation radii wide does not reach (its
exact n = 1 crest moves at -13.8 % of c1/3 over days 10-40).

**Spin-up from GODAS** (2026-07-02 to 08-01, GODAS fluxes), against GODAS on
2026-08-01: Nino3.4 SST +0.23 K, tropical (10S-10N) SST bias +0.27 K (rms
0.79), global +0.75 K (rms 1.71); D20 rms 9.2 m in 10S-10N; Equatorial
Undercurrent at 140W 0.73 m/s at 95 m (GODAS 0.76 at 85 m); Drake 111 Sv,
Indonesian throughflow 11 Sv.  Heat, salt and volume books close to 4e-16.

**Off is byte-identical.**  The 55 shipped run configs hash as under v0.2.1, and
a T127 6-hour run of the shipped native config without an `[ocean]` table
writes the same checkpoints as v0.2.1, all 317 arrays byte for byte, on the
same card.

**Coupled restart.**  The T3 smoke under the dynamic ocean, restarted inside a
coupling interval, equals the straight run byte for byte in float64 and
float32.  On the card at T255 (RTX 4090, GDAS 2026-08-01, 24 steps), runs
restarted at 2700 s (inside a coupling hour) and at 3600 s (on it) write the
straight run's 177 checkpoint arrays byte for byte.  That card test first
found a restart that was not bitwise (the first ice record was skipped at a
cold start and applied at a restart); it is fixed and the smoke test now
covers it.

## Coupled at T255

From GDAS 2026-08-01 00Z (T255 L40, the native suite with orographic drag,
5-day leases on an RTX 5090), against the slab twin of the same start (the
slab carries the long-run Q-flux correction; the dynamic ocean has none) and
OISST v2.1, open water only:

| daily mean | SST bias 60S-60N (dynamic / slab) | 10S-10N | 30N-60N | Nino3.4 (dynamic / slab / OISST) | EUC at 140W (model / GODAS) |
|---|---|---|---|---|---|
| 08-01 | -0.55 / -0.56 K | -0.37 / -0.46 | -0.79 / -0.76 | 29.23 / 29.13 / 29.50 C | 0.73 / 0.76 m/s |
| 08-05 | -0.57 / -0.54 | -0.34 / -0.46 | | 29.25 / 28.99 / 29.48 | 0.81 |
| 08-10 | -0.66 / -0.58 | -0.40 / -0.55 | -1.19 / -0.68 | 29.19 / 28.78 / 29.46 | 0.74 / 0.71 (08-13) |
| 08-15 | -0.71 / -0.62 | -0.40 / -0.62 | -1.54 / -0.68 | 29.20 / 28.62 / 29.43 | 0.67 |
| 08-20 | -0.75 / -0.63 | -0.42 / -0.61 | -1.57 / -0.76 | 29.21 / 28.50 / 29.32 | 0.50 / 0.57 (08-23) |
| 08-25 | -0.80 / -0.68 | -0.49 / -0.69 | -1.78 / -1.02 | 29.16 / 28.36 / 29.36 | 0.34 |
| 08-30 | -0.82 / -0.69 | -0.55 / -0.78 | -1.77 / -1.04 | 29.13 / 28.26 / 29.42 | 0.26 / 0.63 (09-02) |

RMS (60S-60N) on 08-30: dynamic 1.31 K, slab 1.13 K.  D20 on the equatorial
Pacific on day 30: 148 m west and 123 m east (GODAS 09-02: 146 and 131).

Both arms start about 0.55 K below OISST because the model starts from the
GDAS skin, which sits below OISST.  Over the run the dynamic ocean holds the
tropics and Nino3.4 better than the slab (Nino3.4 within 0.3 K of OISST
against the slab's 0.4-1.2 K), and cools the northern mid-latitudes faster
(about 0.8 K below the slab by day 25): it has no Q-flux, so it takes the
atmosphere's open-water deficit in full.  The undercurrent at 140W weakens
as GODAS's does over August, but far faster: 0.26 m/s on day 30 against
GODAS's 0.63, a stage-1 failure to look into.  Heat, salt and volume books
close to rounding every hour; the remap books a residual of -2.7e20 J over
the 30 days (about -0.3 W m-2 over the ocean).  Every lease passed the long-run gates (12 of 12).  This
run used the code before two restart fixes (the first ice record, see
Coupled restart, and a restart identity that named the ocean's files by
path) and before river routing.

## Cost and memory

The ocean step: 0.13-0.25 s per ocean hour on the shared RTX 4090, 0.50 s
per coupling (fluxes, remap and step) at T255 on an RTX 5090.  Held on the
card: 310 MiB (state and static grid) plus 11 float64 planes on the
atmosphere grid; the step's transient peak is 0.77 GiB above that and is
freed before the atmosphere steps.

| one model day, GDAS 2026-09-01 00Z | step | allocator peak (live / pool) | card peak (nvidia-smi) |
|---|---|---|---|
| T383 on the RTX 5070 Ti 16 GB, no ocean coupling | 1.802 s | 11.95 / 13.45 GiB | 14,218 MiB |
| T383 on the RTX 5070 Ti 16 GB, dynamic ocean | 2.048 s (+13.7 %) | 12.39 / 14.20 GiB | 14,990 MiB of 16,303 |
| T255 on an RTX 5090, slab ocean (2026-08-01, days 0-5) | 0.660 s | | |
| T255 on an RTX 5090, dynamic ocean (same start and days) | 0.736 s (+11.6 %) | 7.12 GiB live | |

T383 keeps its one-band plan with the ocean on and fits the 16 GB card with
1.3 GB to spare.  The cost is well above the design's estimate (under 1 %)
and is not yet broken down; the T383 arm without coupling also leaves out the
slab's own services, so part of its 13.7 % is the slab's.  The T383 pair
uses a stand-in climatology and no Q-flux (memory and cost only), and ran
the T383 day as 0.2.1 shipped it (radiation every 2100 s, no orographic
drag); 0.2.3's T383 day (radiation every 3000 s, drag on) has not been run
with the dynamic ocean.

## Limits (stage 1)

- Rivers arrive at once at the nearest ocean column: no river network, no
  delay.  The 30-day coupled run below predates the routing and ran without it.
- No Redi diffusion, Langmuir mixing, tidal mixing, chlorophyll shortwave or
  diurnal warm layer (stage 2).  No Arctic ocean, no moving ice (stage 3).
- The tape carries SSH, the top cell's current, the KPP depth, D20 and the
  0-300 m heat content beside the SST, refreshed hourly.
- A free coupled ocean inherits the atmosphere's surface-flux bias (8-14
  W m-2 less into open water in long runs, measured with the slab).

## Fixed in 0.5.0

- **The start's deep water, and one-cell-wide deep channels.**  From a
  GODAS start the stage-1 ocean ran 2.5 to 4 m/s near the floor of deep
  basins within two days: 3.95 m/s at 5,326 m in the Celebes Sea (ocean
  alone, 2026-10-29, hour 30), 3.02 m/s at 4,979 m in the Banda Sea
  (coupled T127, day 2), 1.86 m/s at 5,326 m in the Cayman Trench (day 4),
  and 3,227 cells below 3,000 m over 0.5 m/s on day 3.  Two causes, each
  measured and fixed (on by default; rebuild the grid and the start):
  1. *The start* stacked two sources at a fixed depth.  Each GODAS level
     was creep-filled across land, and below 4,478 m WOA23's `t_an`, which
     is in-situ temperature, was taken as potential (0.47 K too warm at
     4,633 m).  In basins whose GODAS deep water is the open ocean's (GODAS
     has no sills there: the Celebes Sea 0.76 C at 3,483 m against WOA23's
     3.29 C potential) the trench columns held 0.76-2.09 C over 3.2-4.3 C at
     4,461 m; 20,205 cells below 2,000 m sat on water lighter than
     themselves.  The start now takes each source's own water only (rule
     above); 15 such cells remain, all from GODAS itself.  A uniform
     stratification at rest over the grid was checked first and is not the
     cause: on levels, the pressure gradient is 6e-32 m/s2 and 3e-4 m/s after
     two days; at each partial cell's own depth, 9.8e-7 m/s2 at worst and
     0.065 m/s after two days.
  2. *The grid* kept deep channels one cell wide (cell means of ETOPO 60 s,
     no smoothing).  On a C grid such a channel's single face meets no face
     of the other direction, so it carries no Coriolis force and any
     along-channel pressure gradient accelerates it: in the Hjort Trench
     (58S 157.5E) the Antarctic Circumpolar Current's deep pressure gradient
     (2.4e-5 m/s2 against 1.8e-5 from the free surface) ran 0.6 m/s at
     4,289 m in a day and 1.5 m/s by day 15, with the start fixed.  Below
     2,000 m every cell now keeps a wet neighbour at its level both east-west
     and north-south.  Neither advection, KPP, GM nor the viscosity changed
     that current by more than 0.04 m/s (each switched off for a day).

  3. *Bottom slivers.*  With the start and grid fixed, the fastest deep
     current left was 0.49-0.55 m/s from day 3 to day 15 at 3,278 m in
     Drake Passage (55.5S 304.5E, ocean alone from 2026-10-19 and coupled
     from 2026-10-29), westward along the foot of the North Scotia Ridge
     under an eastward Antarctic Circumpolar Current.  It sat on one bottom
     U face 66 m thick (the partial cell of a 330 m level next to a full
     cell), with the face above at 0.16 m/s and its neighbours under
     0.25 m/s; below 2,000 m every face over 0.3 m/s was a face thinner
     than half its level (they are 6 % of the deep faces).  Neither the
     pressure gradient (-2.10e-5 m/s2 on the sliver, -2.03e-5 above it),
     momentum advection (off: 0.57 m/s), the start, nor a gap in the floor
     (the grid's depths there are ETOPO's cell means within 50 m; the
     channel is seven cells wide at that level) was the cause.  Such a sliver
     is inside the bottom boundary layer, but the interior viscosity
     (1e-4 m2/s) couples it to the water above in years; on a step of the
     floor no face of the other direction meets it, so it runs along the
     step until its own drag stops it.  Deep current meters 50 m above the
     floor in Drake Passage (cDrake, 2007-2011) give record means of at
     most about 0.15 m/s, with eddy events to 0.6-0.7 m/s lasting weeks
     (Chereskin et al. 2009, GRL 36, L23602; Chereskin, Donohue and Watts
     2012, Oceanography 25(3)).  A bottom face thinner than half its level
     now moves with the face above it (viscosity at the interface between
     them coupling the pair at 1/dt; `bottom_sliver_frac`, 0 restores the
     old behaviour).  Ocean alone, 15 days from 2026-10-19: the fastest
     current below 3,000 m 0.54 -> 0.27 m/s, deep faces over 0.3 m/s 4 -> 0,
     the slivers' 99th-percentile speed 0.10 -> 0.065 m/s (full faces
     0.060); books closed to 4e-16.  The 0.85 m/s day-3 transient of the
     coupled run on the Adelie slope (63.5S 143.5E, 3,948 m) sat on a sliver
     of the same kind (98 m of a 340 m level, a step to the south).

  A grid or start built by 0.4.0 or earlier is refused by name when it is
  loaded (a real grid whose provenance names no `channels_shoaled_below_m`,
  a GODAS start whose provenance, or whose base start's, names no
  `temperature_salinity`); the message gives the `ocean build-grid` and
  `ocean build-init` commands that rebuild them.

## Fixed in 0.2.4

- **The stress the ocean receives is the stress the atmosphere loses.** The
  coupler handed the ocean 1.2 u\*², about 8.5 % more momentum than YSU
  removes from the lowest level.  It now hands over YSU's own sink,
  rho u\*² (|V1|/wspd)² at the actual air density (`ysu.cu` 252 and
  687-689), from a plane the surface layer writes after each call
  (`pbl_surface_stress_n_m2`).  Only a dynamic-ocean run carries that plane;
  every other run's namespace, checkpoints and arithmetic are unchanged.  The
  daily stress product reports the same quantity.  Measured on the EUC at
  140W: at most 0.001 m/s over days 16-20 of a paired restart.
- **Stress, ice cover and the start's SST match take the plain overlap
  mean.**  The conservative remap's spread residual, right for heat and fresh
  water, is a uniform shift on an intensive field: at T255 the owned columns
  cover 3.4445e14 m² against the wet ocean's 3.4717e14 m², so the spread
  moved every wet cell by about -0.78 % of the field's global mean.  Heat,
  fresh water and the ice-growth salt keep the spread, and it is still
  booked.  In a 15-day coupled pair from 2026-08-01 the global open-water SST
  bias against OISST moved by less than 0.005 K by day 10; the tropics
  (10S-10N) read 0.01-0.04 K colder from day 1, because the old spread had
  warmed the start's SST match by about 0.09 K at 29 C and hidden that much
  of the coupled run's tropical cold bias.
- **The wave gates** (Measured, above): the model is unchanged; the gate's
  fitting window and its Rossby reference were wrong.

## Open problems (as shipped in 0.2.4)

The dynamic ocean ships experimental and off by default because these are
not solved:

- **The equatorial undercurrent still weakens** in a coupled run from
  2026-08-01: at 140W it falls from 0.73 to 0.26 m/s over 30 days (0.28
  with 0.2.4's coupler and `sfclay_ocean_roughness = "coare35"`), against
  GODAS's 0.76 to 0.63.  The ocean alone, from the same state, reproduces
  it under the coupled run's own daily stress (0.31 m/s at day 30) and holds
  0.61 under GODAS's, so the cause is the atmosphere's equatorial zonal
  stress, not the coupling.  Against a matched reference (the same ocean
  forced by GFS-analysis stress), six coupled starts from 2026-08-01 to
  08-11 (with the coupler fix and COARE on) held 0.85-1.00 of the
  reference's EUC at days 5 and 10 (means 0.97 and 0.93), and the two that reached day 20 held
  0.88 and 0.92; that is short of the eight starts at day 20 the test asked
  for.  ArWen makes the mid-August west-Pacific westerly burst only when it
  starts 2-8 days before it, weaker than the analysis (area-mean peak +3.1
  to +3.8 m/s against +4.9), and every start is 0.5-1.2 m/s too easterly
  there over days 1-5.  The six starts share one El Nino month and one
  burst.
- **Wind-driven mixed-layer deepening** is 27 % too shallow against the
  Kato-Phillips case (15 % gate) on the model's 10 m levels; the
  heat-conserving mixed depth is 10.9 % shallow, inside the gate, and
  convective deepening passes.  The likely fix (LMD94 appendix D's enhanced
  diffusivity at the interface below hbl) is not attempted.
- **The 30-day coupled run predates the 0.2.4 fixes**, so it shows
  stability, not those fixes.
- **`sfclay_ocean_roughness = "coare35"` joins the physics identity,** so a
  slab Q-flux calibrated under WRF's Charnock (every Q-flux file so far) is
  refused with it on; a coupled run with COARE needs a Q-flux calibrated
  with it.
- **SST against OISST** on day 30 (2026-08-30): 60S-60N -0.82 K against the
  slab's -0.69 K, and 30N-60N -1.77 K against -1.04 K; 10S-10N -0.55 K
  against -0.78 K, and Nino-3.4 29.13 C against the slab's 28.26 C (OISST
  29.42 C).
- A run is refused before its first step when `dt_s` does not divide 3600 s
  (the coupler takes exactly one hour per coupling) or when it asks for more
  than one card.
- Cost: +11.6 % a step at T255 and +13.7 % at T383; the T383 day as 0.2.1
  shipped it (radiation every 2100 s, no drag) fit the 16 GB RTX 5070 Ti at
  a card peak of 14,990 of 16,303 MiB.  0.2.3's and 0.2.4's T383 days were
  not measured with the dynamic ocean.

## The GFSv17-class configuration (opt-in, experimental, off by default)

A 1/4 degree x 75 level tripolar grid (1440 x 1080 x 75, Murray 1996
conformal bipolar cap north of 65N, poles on land at 65N 80E and 65N 260E,
78S to 90N, a 2 m top level), a 5-category, 4-layer sea ice with C-grid mEVP
dynamics (120 subcycles, a CUDA kernel on the card), stage-2 mixing
(Langmuir enhancement after Van Roekel et al. 2012, internal-tide mixing
after St. Laurent et al. 2002, LMD94 double diffusion) and biharmonic
Smagorinsky viscosity (Griffies and Hallberg 2000).  Each piece is written
from the papers it names; none is transcribed from MOM6, CICE, Icepack or
CVMix.  With none of it asked for, every run is the stage-1 one byte for
byte (below).

### Running it (ocean-only)

```
gpuwm-global ocean build-grid --kind tripolar_025 --etopo-bed ETOPO_2022_v1_60s_N90W180_bed.nc --etopo-surface ETOPO_2022_v1_60s_N90W180_surface.nc --out ocean-grid-tripolar025.npz
gpuwm-global ocean build-init --grid ocean-grid-tripolar025.npz --valid 2026102900 --godas-dir godas --woa-dir woa23 --out ocean-init-tripolar025-2026102900.npz
gpuwm-global ocean run --grid ocean-grid-tripolar025.npz --init ocean-init-tripolar025-2026102900.npz --godas-dir godas --start 2026102900 --days 5 --preset gfsv17 --sea-ice mevp_5cat --ice-start oisst-avhrr-v02r01.20261029.nc --maps --out gfsv17-run
```

- `build-grid --kind tripolar_025` takes 18 to 38 s and 9 GB of host
  memory; the grid has 1,005,984 wet columns and 57,033,241 wet cells
  (57,160,259 before 0.5.0 shoaled its one-cell-wide deep channels).
- `build-init` on this grid: temperature and salinity from GODAS's water
  where it has rows (74.5S to 64.5N), by the stage-1 start's rule; WOA23's
  month beyond them (the Arctic), WOA23 annual below it; sea level from
  GODAS carried on from its edge rows; the velocity at rest.  About 2 min
  and 14 GB of host memory on a shared 24-core host (6.5 to 7.7 min and
  18 GB with the fill over whole levels, on the same host and day, for the
  same bytes).
- `run --preset gfsv17`: 900 s step, the barotropic substeps from the grid
  at that step (58), stage-2 mixing, biharmonic C4 = 0.06 with a 1e9 m4 s-1
  floor, Laplacian floor 50 m2 s-1, no GM, no sponge.  The forcing is
  GODAS's (THFLX, the stress rotated onto the grid's axes, SLTFL) and is 0
  north of 64.5N and south of 74.5S, where GODAS has no rows.  It is read
  from GODAS's sea only: the cells GODAS holds as land (its shelves and
  shallow seas, 18,616 wet cells of this grid inside its rows: the Sunda
  Shelf and Java Sea, the Bering and Okhotsk shelves, the Gulf of
  Carpentaria, Hudson Bay, the Bohai, the Persian Gulf, the Baltic) take
  it through the model's own water, as the start does.
- On a tripolar grid the top level is restored toward the pentads' own SST
  by default at GODAS's own rate (its 10 m top level over 5 days, a 2 m/day
  piston: 1 day on the 2 m level, about 95 W m-2 K-1).  THFLX is NCEP R2's
  flux plus that relaxation; without it the flux is fixed and all of it
  enters the 2 m level, and where the wind is weak KPP's stable boundary
  layer stays inside that level, so it heated at about the flux over 2 m
  of water (32.39 to 38.10 C in 9 days at 0.4N 169E before 0.5.0).
  `--sst-restore-days D` sets another time, `0` turns it off.  Where
  GODAS has no SST (north of 64.5N, south of 74.5S, and the White Sea,
  whose water meets GODAS's only beyond its rows) a cell is not restored.
- `--sea-ice mevp_5cat --ice-start OISST_FILE`: the ice starts from that
  OISST day's concentration, 1.5 m thick north of the equator and 1.0 m
  south, no snow.  In this ocean-only run its air is the sea-ice module's
  stand-in (-10 C, 220 W m-2 longwave, no shortwave: GODAS carries no air
  temperature or longwave) and its stress GODAS's; the run's `run.json`
  says so.  Its thermodynamics is therefore not a forecast here.
- `--maps`: SST, surface and deep (below 500 m) current speed, sea level,
  ice concentration and thickness, drawn by gpuwm's Rust renderer through
  its CF door on a 1/4 degree latitude-longitude grid, at day 0 and at each
  checkpoint.
- Rows (`rows.jsonl`, once a model day) add the fastest current at any
  depth and below 500 m with where it is, the ice extent, area and mean
  thickness by hemisphere and the ice books, and the step time and the
  card memory pool's peak.

The card: the drop that brought this configuration measured 38.9 GiB on a
96 GB card for the coupled ocean and ice step at this shape, and a 15-day
run with the ice held a 41.21 GiB pool on a larger card.  Without the ice
it runs on a 32 GB sm_120 card: 10 days from GODAS 2026-10-20 (`ocean run
--preset gfsv17 --maps`, 2026-11-29) held a pool of 29.93 GiB at a median
2.01 s a 900 s step (233 to 263 s a model day with the daily maps).  On a
card a tripolar step parks KPP's diffusivities and non-local profile, the
new thicknesses and the implicit vertical transport in pinned host memory
through the stages that do not read them, the ocean-only driver gives the
old state up to the step (`step(consume=True)`), and the row blocks of the
column work are written into the whole arrays as they finish; the same
bytes (tests), a peak of 31.2 against 36.6 float64 3-D arrays.
`ARWEN_OCEAN_SPILL_MIX=0` keeps the parked arrays on the card.

### In a coupled run

`[ocean] mode = "dynamic"` takes `dynamic_grid_kind = "tripolar_025"` (the
grid file must be a tripolar one; a mismatch is refused). The name stands for
any tripolar grid: the 1 degree tripolar grid (`build-grid --kind
tripolar_1deg`) enters this door under `"tripolar_025"` too, and takes its own
lateral friction from the grid file (below); `"tripolar_1deg"` is not a
`dynamic_grid_kind` in this release. This door also takes
`dynamic_mixing_stage2 = true` and `dynamic_visc_biharmonic = C4`.  On a
tripolar grid the ocean takes the GFSv17-class configuration (900 s, its
mixing and viscosity; `dynamic_visc_biharmonic` still sets C4) and couples
every 900 s, so the atmosphere's step must divide 900 s.
`dynamic_sea_ice = "mevp_5cat"` is refused in a coupled run: the atmosphere
keeps its own thermodynamic ice and fluxes while the ocean would see the
mEVP ice forced by the stand-in air, so the two would not share one ice or
one energy budget.

The exchange's own stepper (`ocean_dyn/exchange.py`, `OceanStepper`, the door
gpuwm-hex's `--ocean-mode coupled` takes) carries the 5-category mEVP ice with
`sea_ice="mevp"` (opt-in; the default is none): the atmosphere's stress over
ice, its downward radiation, air temperature, turbulent heat and snowfall
force the ice each window; the ice's concentration, mean thickness, surface
temperature and snow go back; the heat the ice exchanges with the ocean is
in the window's books (`ocean_ice_heat_j`); the ice state and the frazil the
last ocean step formed are in the restart.  Vectors cross between the
atmosphere's cells and the tripolar grid as 3-D tangent vectors, turned into
and out of the grid's own axes; land runoff goes to the nearest owned sea
cell.  New ice formed at the base and as frazil takes at most half the
water's salinity (a fixed 7 and 4 psu grew kilometres of ice in one step in
water fresher than that).

### The barotropic substeps on a card

On a card, a tripolar grid's split-explicit barotropic substeps run as four
fused FP64 kernels (`ocean_dyn/barotropic_cuda.py`: the free surface, U, V
and the north-fold projection of V) in place of the array loop in
`OceanModel.step`.  They give the loop's bits: the same substep order, each
multiply, add, subtract and divide as its round-to-nearest intrinsic in the
loop's order (gpuwm's fast numerics drops `--fmad=false` at its compile
boundary, so the option alone does not hold the bits), the fold's sign flip
and the masked faces' signed zeros.  The 1 degree grid, numpy, and any
layout the kernels do not take (a non-float64 array, a mask that is not
boolean) run the loop.  `ARWEN_OCEAN_BAROTROPIC_CUDA=0` runs the loop, the
referee the kernels are held to
(`tests/test_arwen_global_ocean_barotropic_cuda.py`).

Measured on 2026-11-29 on a 32 GB sm_120 card, on the grid and start above
(1440 x 1080, 57 substeps of a 900 s step, the start's sea level, two
chained steps): U, V and their substep sums are the loop's bytes in fast and
in strict numerics.  The 57 substeps take 8.0 to 8.1 ms (median of 20)
against 45 to 66 ms for the loop, whose time is mostly the host launching
its small array operations.  The whole step at this shape ran out of that
card (32,606,813,696 bytes held when it asked for 933,120,000 more), so its
time is not measured here.

### Fused ocean kernels (the tripolar default on a card since 0.5.2; `GPUWM_OCEAN_FAST_CUDA=0` takes the earlier kernels)

Since 0.5.2 the tripolar ocean and its 5-category sea ice run through the fused binary64 kernels below by
default on a card (before 0.5.2 they ran only under `GPUWM_OCEAN_FAST_CUDA=1`). `GPUWM_OCEAN_FAST_CUDA=0`
keeps the earlier array kernels (0.5.1's arithmetic; the 1 degree friction and the resume fixes below apply to
both); strict numerics (`GPUWM_NUMERICS=strict` or
`GPUWM_WRF_EXACT=1`) take the earlier kernels by themselves; a regular (stage 1) grid is unchanged (its KPP
and vertical-diffusion column kernels are fused only under `GPUWM_OCEAN_FAST_CUDA=1`). The run's log says
which kernels it took (`ocean run: step kernels fused ...` or `... array ...`). What the change moves is
measured below ("The default since 0.5.2").

On a card, the fused step runs the tripolar ocean step through fused CUDA kernels: the equation
of state and its derivatives, GM, the vertical continuity and the vertical Courant split, the tracer
advection, the horizontal diffusion, the KPP column and the implicit vertical diffusion column, with the
barotropic subcycles captured once in a CUDA graph and replayed (`GPUWM_OCEAN_CUDA_GRAPH=0` keeps the
subcycles as plain launches). The sea ice's mEVP subcycles are replayed from a CUDA graph too; that replay
gives the plain launches' bytes. The fused ocean kernels sum in other orders than the array code, so the
ocean's values differ from the default at rounding level and grow apart over a run as any two orderings
do; the heat, salt and volume books close to the same 1e-16. A regular (stage 1) grid keeps the array
code for the step even with the switch on; its KPP column and implicit vertical diffusion take the fused
column kernels. At `GPUWM_OCEAN_FAST_CUDA=0`, nothing of it is imported or built and the step is the earlier
kernels', byte for byte.

Since 0.5.2 the switch also runs (`ocean_dyn/_fused_step_kernels.py`, `ocean_dyn/_fused_workspace.py`):

- the Laplacian and biharmonic viscosity in one fused pass (binary32, the momentum's own precision), the
  baroclinic momentum tendencies with AB3 and the vertical viscosity's coefficients, the barotropic and
  baroclinic reconciliation with the tracer transports, the pre-KPP depths, shortwave fractions and
  T-point velocities, N^2, and the tracers' surface forcing;
- on a tripolar grid of at most 80 levels without GM and with the mixing arrays on the card (the
  GFSv17-class configuration; the arrays stay on the card under the switch wherever 64 float64 3-D arrays of
  the grid fit in three quarters of the card: the 1 degree grid on any 16 GB card, the quarter degree on a
  96 GB card), the whole step on one persistent workspace kept zero on dry cells, so the column kernels
  skip dry columns and the levels below the sea floor: the equation of state with N^2, the vertical
  continuity, the tracer advection in shared-memory tiles (the north fold inside the tile), the horizontal
  diffusion, and the tracers' surface forcing with their paired vertical solve;
- the sea ice's advection of every category and layer in one pass, its ridging and rebinning, and its
  thermodynamics, each a fused binary64 kernel held to SeaIceMEVP's own method on the same inputs
  (`tests/test_ocean_dyn_fused_kernels.py`): the rebinning byte for byte, the ridging, advection and
  thermodynamics to rounding.

Everything else the switch did is unchanged; the values still differ from the default at rounding level
and grow apart over a run as any two orderings do (measured below).

**Mixed precision (experimental, off by default: `ARWEN_OCEAN_MIXED_PREC=1`).** The same fused step (the
switch alone turns it on) with the equation of state outputs and N^2, KPP, the momentum tendencies and their
vertical solve, the tracer advection and horizontal diffusion fluxes, the tracers' vertical solve and the
sea ice's mEVP subcycles in binary32. The Wright (1997) polynomial inside `ocean_eos_n2_out_f32` and
`eos_and_n2_f32` is evaluated in binary64 before subtracting `rho_ref` (avoiding binary32 cancellation in
`rho - rho_ref` at depth), and the prognostic state (temperature, salinity, free surface, barotropic
transports), the barotropic subcycles and every flux divergence, volume and column integral that changes
heat, salt or volume stay binary64, so the books still close; the values move further than rounding
(measured below). The barotropic subcycles have no binary32 mode. The mixed step's tracer advection uses the
same unsplit 3-D discretisation as the default (every face flux evaluated in binary32 from the start-of-step
state and summed in binary64 in one update), avoiding directional-splitting drift along sharp baroclinic
fronts. Each binary32 kernel is held to its binary64 counterpart on the same fields inside real mixed steps
(the advection directly to `OceanModel._advect`; `tests/test_ocean_dyn_fused_kernels.py`). On the workspace
route the mixed step does not record `OceanModel.last_vertical_courant_max` (it is `None`; nothing in the
package reads it).

**One switch for all of it: `ARWEN_GLOBAL_TURBO=1`** is the package's one switch for its fast parts
(`docs/ARWEN_GLOBAL.md`, "The fast profile", lists every member); in the dynamic ocean it turns on both
switches above. Every switch is on when set to `1` and off for any other value. `ARWEN_GLOBAL_TURBO=0` takes
the atmosphere back to its 0.5.2 default step and leaves the ocean on its own default;
`GPUWM_OCEAN_FAST_CUDA=0` takes the ocean's earlier kernels.

**Strict numerics take the earlier kernels and refuse a switch set to 1.** Under the engine's strict
numerics (`GPUWM_NUMERICS=strict` or `GPUWM_WRF_EXACT=1`) the unset fast switch means the earlier array
kernels (nothing to set for a proof run), and any of the three switches set to `1` on a card is refused by
name before the first step, on every grid: a regular (stage 1) grid, which keeps the array step under the switch, would still take the fused
KPP and vertical-diffusion column kernels, and those refuse it too (`ocean_dyn/fast_switches.py`). A proof
run takes the referee's arithmetic or nothing.

**On by default since 0.5.2, the same bytes: the mEVP stress kernel's ice-free shortcut.** Where the ice
has no strength (P = 0 in a T-cell, or in every wet T-cell around a corner) the stress update is the
stresses' relaxation alone (zeta, eta and the replacement pressure are 0); the kernel takes it without
computing the strain rates. The bytes are the 0.5.1 kernel's (`tests/test_ocean_dyn_mevp_ice_free_skip.py`
against that kernel kept verbatim; the 30-day runs below).

Measured for 0.5.2 on 5 December 2026, before the fused step became the default (so "unset" below is the
earlier kernels, `GPUWM_OCEAN_FAST_CUDA=0` now, and "the fast switch" is today's default), every number read
from the runs' own rows and states. The case: the
1 degree x 75 tripolar grid (`build-grid --kind tripolar_1deg`, sha256 b22aa504...), its RTOFS nowcast start
of 2026-11-20 run from 2026-10-15 00Z under the GODAS pentads for 30 days (`ocean run --preset gfsv17
--sea-ice mevp_5cat`, the ice from OISST of 2026-10-15: the start's ocean is five weeks off its forcing's
dates, so this is a test of the code, not a forecast):

- **Unset was 0.5.1, byte for byte.** 0.5.1 and this code, 30 days each: 15 of 15 ocean arrays at days
  25 and 30 and 14 of 14 sea-ice arrays at day 30 identical in the default numerics (a 24 GB sm_89 card);
  again over two days on a 32 GB and on a 16 GB sm_120 card, every daily checkpoint and the sea-ice state
  equal as whole files. Strict numerics (`GPUWM_NUMERICS=strict`) give the default's bytes on this path (no
  kernel of the default ocean step uses what they change), so they are no second check. `GPUWM_WRF_EXACT=1`
  does change the arithmetic (after a day 14 of the 15 checkpoint arrays differ from the default's) and gives
  0.5.1's bytes too: one day on the 32 GB sm_120 card, the checkpoint and the sea-ice state equal as whole
  files.
- **Times of the default** (a 16 GB sm_120 card held alone; the median step of each model day, 0.5.1 and this
  code alternated, three days each): the ocean and ice step 237.2, 237.2 and 238.0 ms in 0.5.1 against
  231.0, 231.6 and 230.6 ms here, of which the sea ice 44.8, 44.9 and 45.1 ms against 38.5, 38.7 and 38.2 ms
  (the ice-free shortcut).
- **Times of the switches** (the median step of a model day in two-day runs on the 24 GB sm_89 card, which
  other work was sharing, the quickest day of each setting; other days ran up to twice as slow): ocean and ice
  step 206.3 ms unset in 0.5.1, 119.1 ms with 0.5.1's `GPUWM_OCEAN_FAST_CUDA=1`, 22.4 ms with it here (sea
  ice 7.8 ms), 13.6 ms with `ARWEN_OCEAN_MIXED_PREC=1` in its first form, with the split advection (sea ice
  3.5 ms); the unsplit form that replaced it took 119.55 against 119.21 ms a step at 0.25 degree (a 96 GB
  sm_120 card held alone, three interleaved pairs). The card memory pool peaked at 2.33,
  2.77 and 2.43 GiB.
- **Books over 30 days:** heat and salt within 4.6e-16 of their sources and volume within 1.9e-16 unset and
  with the fast switch; within 6.9e-14 (heat) and 7.5e-14 (salt) with mixed precision in its first form (split
  advection, binary32 equation of state); the released form's heat book was within 1.7e-15 over three days at
  1 degree (the first form's 7.0e-15 on the same days) and within 1.8e-14 (heat) and 1.9e-14 (salt) over
  30 days at 0.25 degree. The north fold's
  velocity asymmetry 0, no dry cell written, every array finite, in every run.
- **How far each moves the run** (against the default on the same card, on the wet cells). With the fast
  switch, on the 24 GB sm_89 card, the sea-surface temperature differs by 2.0e-6 K rms (5.0e-4 K at most)
  after 6 hours, 1.7e-5 K rms (2.7e-3 K) after a day and 0.016 K rms (0.78 K) after 30 days; 0.5.1's switch
  there differed by 1.2e-5 K rms after a day and 0.016 K rms after 30 days. On the 32 GB sm_120 card after a
  day: 1.4e-5 K rms (2.7e-3 K at most; the 3-D temperature 0.019 K at most), against 2.1e-6 K rms
  (4.0e-4 K; 3.3e-3 K) for 0.5.1's switch, about seven times less. Both are rounding grown by the flow,
  and by 30 days they had grown to the same size on the sm_89 card. With mixed precision: 0.0075 K rms
  (0.39 K at most) after 6 hours, 0.029 K rms (1.36 K) after a day, 0.032 K rms (0.97 K) after 30 days;
  surface currents 0.0013, 0.0024 and 0.0058 m/s rms (0.065, 0.11 and 0.25 m/s at most); sea level 0.11,
  0.12 and 0.91 mm rms; ice concentration 0.0001, 0.0004 and 0.009 rms (sm_89); after a day on the sm_120
  card 0.028 K rms (1.36 K at most) in sea-surface temperature, 0.0023 m/s rms (0.11 m/s) in surface
  currents and 0.13 mm rms in sea level, the same within 5 %. Those mixed figures are of the mixed step in its
  first form (split advection, binary32 equation of state). The released mixed step, on a 16 GB sm_120
  card: sea-surface temperature 0.022 K rms (0.82 K at most) after 18 hours, 0.026 K rms (0.86 K) after a
  day and 0.030 K rms (1.08 K) after three days; sea level 0.019, 0.031 and 0.13 mm rms; surface currents
  0.0020, 0.0022 and 0.0033 m/s rms; the first form on the same card 0.028 K rms (1.36 K) and 0.125 mm rms
  after a day. On the maps (the package's renderer) the mixed step's SST differences after a day are
  single cells and small clusters in the subtropical gyres of the North Pacific, the North Atlantic and the
  Bay of Bengal, not a shift of the field, and after three days still so; after 30 days both switches show
  the same kind of scattered cells, more of them with mixed precision.
- **Coupled** (with the mixed step's first form, split advection and binary32 equation of state; not rerun
  on the released form): gpuwm-hex 0.7.5's 60 km L55 tempo_edmf day from the GFS analysis of 2026-11-20
  coupled to this ocean on the same 1 degree grid (`--ocean-mode coupled`) with `ARWEN_GLOBAL_TURBO=1`, a
  32 GB sm_120 card:
  24 hours, 96 couplings, the exchange's heat within 1.1e-13 and its water within 1.6e-15 in every window,
  4.55 s of ocean time over the day, 3.67 s of it in the first window.
- **Quarter degree** (a 96 GB sm_120 card). The released mixed step over 30 days: sea level within 0.029 m
  of the binary64 fused step (rms 0.76 mm), surface currents within 0.23 m/s. The first form grew a sea-level
  dipole of 0.74 m and 1.45 m/s at the tripolar join row near 65N (Iceland to Norway): its split advection
  seeded it at the front there, and its binary32 `rho - rho_ref` (two numbers near 1028 kg m-3 taken from
  each other) shifted the Arctic's sea level. The binary64 fused step forced off the workspace
  (`ARWEN_OCEAN_SPILL_MIX=1`, 30.4 GiB of pool against 44.3) matched the workspace route after a day to
  5.2e-6 m rms in sea level and 2.6e-4 K rms in the 3-D temperature. The workspace route keeps its arrays on a card of about 80 GB or more
  (64 float64 3-D arrays of 116.6 million cells within three quarters of the card); on smaller cards the
  switch runs the fused kernels with the mixing arrays parked in host memory, as before. The quarter-degree
  ocean with its sea ice held 38.9 GiB on a 96 GB card in 0.5.0's measurements and does not fit a 32 GB card.

**The default since 0.5.2** (measured on 6 December 2026 on the same case, 30 days, a 16 GB sm_120 card, the
fused step against the earlier kernels, both before the fixes below; every number from the runs' own
states and rows):

- The fused step unset is the fused step set to 1, byte for byte: day 29 and day 30, every ocean and sea-ice
  array. `GPUWM_OCEAN_FAST_CUDA=0` and `GPUWM_NUMERICS=strict` (unset) gave the earlier kernels' bytes for
  each day they ran (two days and one).
- Sea-surface temperature 2.0e-5 K rms (2.8e-3 K at most) after a day, 7.2e-3 K rms (0.67 K) after 10 days and
  0.017 K rms (0.81 K, single cells) after 30; 3-D temperature 0.011 K rms after 30 days; sea level 1.0e-4 m
  rms; ice concentration 0.006 rms. The area-mean SST of the tropics, either hemisphere's extratropics, the
  Arctic and the Southern Ocean within 3e-4 K of the earlier kernels' at day 30 and with no trend: rounding
  grown by the flow, not a drift.
- Books: the ocean's heat, salt and volume and the ice's energy and volume within 4e-16 every day in both.
  Ice extent within 0.013 million km2 and volume within 0.002 thousand km3 every day.
- Against OISST v2.1 (daily, the valid day, area-weighted on the model's wet cells): the mean SST error over
  days 1 to 30 the same within 3e-5 K globally and 7e-5 K in every region.
- The day-30 maps of SST, surface speed, sea level and ice (the package's renderer) show scattered single
  cells in the difference and no stripe, dipole or shift along the join row (65N) or in the Arctic, in
  either arm.

**The 1 degree tripolar grid's lateral friction (fixed in 0.5.2).** On the 1 degree tripolar grid the
GFSv17-class configuration carried the quarter degree's lateral friction alone (biharmonic Smagorinsky, a
50 m2/s Laplacian floor, no Laplacian Smagorinsky). From day 10 of the case above the momentum advection drove
a surface jet through a corner of Jones Sound (near 76N 275-278E, the Canadian Arctic Archipelago): 3.5 m/s by
day 13, 6.6 m/s by day 18, the sea ice dragged to 8 m/s, in 0.5.1 as published, with every fast switch and with
the sea ice off. With the momentum advection off it did not grow; with the vertical momentum advection alone
off it grew faster; a Laplacian floor of 1000 m2/s only delayed it (4.2 m/s by day 30). A tripolar grid
coarser than the quarter degree now adds the Laplacian Smagorinsky of the package's 1 degree configuration
(`visc_smag` 2.0, `driver.gfsv17_settings`), read from the grid file: in the ocean-only run, in this
package's dynamic coupled door (`[ocean] mode = "dynamic"`, where the grid enters as
`dynamic_grid_kind = "tripolar_025"`, above) and in the exchange stepper (`OceanStepper`, the door
gpuwm-hex's `--ocean-mode coupled` takes). The figures below are the ocean-only run's. The quarter degree
is unchanged. The same 30 days: no current above 1.4 m/s and no ice above 0.9 m/s anywhere; the mean SST
error against OISST over days 1 to 30 0.913 K globally (0.915 K before) and 0.975 K north of 60N (0.996 K),
every other region within 1 mK of before.

**A resumed run is the uninterrupted run (fixed in 0.5.2).** The frazil the last ocean step formed is kept in
`ice-state.npz` for the next ice step (a checkpoint without it still resumes, with none), and the SSS
restoring target is taken at its cache slot's own time (it was taken at the time of whichever step first
asked, so a resumed run restored toward another target). The 1 degree case resumed at day 15 gives the
uninterrupted run's day-30 checkpoint and sea-ice state, whole files equal; one step after a resume both the
fused and the earlier kernels give the uninterrupted bytes. The target change moves a run by 4e-4 K rms in SST
after a day and 0.014 K rms after 30 days.

Ported onto 0.5.0 from a fused-kernel branch of 2 December 2026. Not taken: that branch's fused sea-ice
advection, ridging and thermodynamics kernels, which carry the sea ice of an older tree (they do not keep
0.5.0's stray-contents repair of the rebinning); 0.5.0 already shares the ice advection's velocity
geometry across every advected field, which is what a separate transport-plan hoist proposed. (0.5.2 takes
other fused sea-ice kernels, which do keep the repair: their rebinning is held to SeaIceMEVP's own method on
columns with volume, snow and enthalpy but no area, and whole fused ice steps close their books;
`tests/test_ocean_dyn_fused_kernels.py`.)

Measured on 2026-12-03 on the 1 degree x 30 tripolar grid (`build_tripolar_grid(nx=360, ny_south=31,
ny_merc=172, ny_bipolar=67, nlev=30)`, sha256 68c539ec...), ten ocean steps of 720 s and five sea-ice steps
from a fixed start (`tools/ocean_step_identity.py`), on a 32 GB sm_120 card that other leases were using
(so the times are not a benchmark):

- **Unset is the default.** 15 of 15 ocean arrays and 14 of 14 sea-ice arrays byte-identical to 0.5.0, on
  the card and on the CPU (three ocean and two ice steps there).
- **On**, the ocean step's median: 46.14 ms against 94.38 ms unset in one pair of runs, 25.55 ms against
  130.64 ms in another. Books: heat 8.9e-17, salt 7.6e-24, volume 0; the north-fold velocity asymmetry 0.
  After ten steps theta is within 1.4e-9 of the default (relative to its largest value), u within 1.6e-7.
- **Quarter degree x 75** (`build-grid --kind tripolar_025` from the ETOPO 2022 bed and surface, ten steps of
  900 s and five sea-ice steps, a 96 GB sm_120 card alone): unset, 15 of 15 ocean and 14 of 14
  sea-ice arrays byte-identical to 0.5.0; the ocean step's median 2069.68 ms on 0.5.0, 2065.35 ms unset and
  1047.21 ms with the switch (1.97x); the sea-ice step 188.31, 193.82 and 194.54 ms (the graph replay gains
  nothing at this size); books 6.6e-17 (heat), 1.8e-16 (salt), 1.9e-16 (volume) with the switch; theta within
  1.9e-9 of the default after ten steps; the card memory pool 30.8 GiB at its largest.

### Measured at the fold (2026-11-27)

On a 32 GB sm_120 card shared with another lease, and its host's CPU, 2026-11-27. Every number was read in
a run's own output.

- **Off is byte-identical.** The stage-1 1 degree ocean-only run from the real GODAS start of 2026-11-01,
  2 days on the card, the 0.5.0 candidate and this code in separate processes: 30 state arrays at 2
  checkpoints, 0 differ; the daily rows and `run.json` equal. The same start, 6 steps on the CPU at the
  final code: 15 arrays, 0 differ. The drop's own regression gate: 0 arrays differ on the CPU and the card,
  the parameter and option identities unchanged.
- **The grid at its shape** (`build-grid --kind tripolar_025`, bed and surface): 18 s, 9 GB of host memory;
  1,005,984 wet columns, 57,160,259 wet cells, the largest cosine between grid lines 1.96e-6, both
  coordinate poles on land.
- **The start** (`build-init` on that grid, valid 2026-10-29 00Z): 95 s, 13.6 GB of host memory; no NaN;
  sea level continuous across GODAS's edge rows and across the north fold (9 mm).
- **The drop's gates 1b, 2 and 3 on the card** (idealized grids): pass; cross-pole heat and salt closed to
  2e-15; the CUDA mEVP kernel against the array path 1.7e-16 m/s; the coupled ice-ocean energy closed
  to 1.3e-15.
- **1 degree real start (2026-10-29), 5 days, stage-2 mixing and biharmonic viscosity on**, against stage
  1: heat, salt and volume books within 4e-16 every day; the mixed layer 2.3 m deeper on day 5 (35.3
  against 32.9 m); the fastest current within 0.3 m/s of stage 1's every day.
- **The mEVP ice alone on the 1/4 degree grid, 5 days** (OISST 2026-10-29 ice, 1.5 m north and 1.0 m
  south; GODAS stress; the start's top ocean held; the stand-in air): finite every day; energy and volume
  books closed to 1e-16; ice speed at most 0.38 m/s. Extent north 7.57 to 7.55 million km2, south 18.76 to
  18.21; mean thickness north 1.50 to 1.51 m, south 1.00 to 0.89 m, the thickest south 3.99 m (ridged).
  Card memory pool 7.0 GiB with the 2-D grid only (9.5 GiB when the ice takes the whole 3-D grid). Step
  176 to 389 ms with 120 subcycles, on a card another lease was using: not a timing. In the day-5 maps,
  streaks along 74.5S where GODAS's stress stops, and a thin curved line in the Canada Basin; neither is
  in the start.
- **The whole configuration at its shape was not run.** It does not fit a 32 GB card (the drop measured
  38.9 GiB on a 96 GB card). Two steps through `run --preset gfsv17 --sea-ice mevp_5cat` on the CPU were
  stopped by the kernel at 62.9 GB resident after 53 minutes, inside the first step.

### The north rows and the ice's books (0.5.0, measured 2026-11-29)

- **A tripolar grid takes the GFSv17-class configuration on every door.** The stage-1 configuration
  (3600 s, GM 800 m2/s, the 1 degree grid's viscosities) blew up the 1/4 degree grid's bipolar cap from
  GODAS 2026-10-20 00Z: 264.5 C at hour 3 north of Greenland (85.6N 39.5W, a 6.3 km cell), 1.1e7 C and
  20,857 cells outside -3 to 40 C at hour 6, non-finite by hour 9 (a 32 GB sm_120 card, CuPy managed
  memory). At 3600 s, 34,056 cap columns have a first-baroclinic wave Courant number over 1 (from the
  start's own stratification); at 900 s the largest is 0.34. `ocean run` therefore takes `--preset gfsv17`
  by default on a tripolar grid and refuses `--preset stage1` there; the coupled door's
  `dynamic_grid_kind = "tripolar_025"` takes the GFSv17-class parameters, the grid's barotropic substeps
  for 900 s, and couples every 900 s, so the atmosphere's step must divide 900 s (the shipped 300 s
  semi-Lagrangian step does; a 40 s Eulerian step is refused at the first coupling).
- **The fold, against geometry.** On the 1/4 degree grid and on a 1 degree tripolar grid from the same
  program (`build_tripolar_grid(nx=360, ny_south=13, ny_merc=131, ny_bipolar=66, nlev=20)`: 360 x 210 x
  20, join row 144), every fold partner the ocean and the ice use (T, U, V and Q points) is the physical
  neighbour across the fold, and a geographic vector's two grid components flip sign across it to within
  the field's own one-row change. The nearest wet cells to the two coordinate poles are 297 and 309 km
  away on the 1/4 degree grid; the thinnest there are 1.7 km by 10.7 km.
- **Air stress over the Arctic** (the ocean-only forcing has none north of 64.5N): with a uniform
  cross-pole stress added north of 60N, the 1 degree grid's ocean and ice (the ocean-only driver's
  coupling) kept the bipolar cap between -1.9 and 10.0 C for 15 days at 0.15 N/m2 (900 and 1,800 s steps,
  across and along the fold) and at 0.40 N/m2 (1,800 s), on a 24 GB sm_89 card; the ice velocity is as
  continuous across the fold as between ordinary rows. The ice alone on the 1/4 degree grid under
  0.15 N/m2 for 15 days, across and along the fold, on a 16 GB sm_120 card: finite, fastest ice
  0.95 m/s, books within 4e-16,
  0.43 s a step, pool 8.8 GiB.
- **The ice's books under a converging cover** were fixed in 0.5.0 (CHANGELOG, Fixed): at 0.40 N/m2 they
  drifted to -1.3e-5 (volume) and +1.2e-5 (energy) before, and stay within 3.4e-16 after.

### Limits

- With the ice the whole configuration needs about 41 GiB of card; it has
  run whole here without the ice (above).
- The tripolar grid is this package's own grid program (a 5 x 5 sample of
  ETOPO per cell, the stage-1 strait list plus six Arctic straits opened at
  one cell, the ocean connected to the equatorial Pacific kept): cut-off
  seas are dropped (the Black Sea), straits are whole cells wide, and no
  sill-keeping smoothing is done.
- The mEVP ice in an ocean-only run has a stand-in air; in ArWen Global's
  coupled run it is refused, and gpuwm-hex's coupled door takes it through
  the exchange's stepper (above).
- Beyond GODAS's rows (the Arctic, south of 74.5S) the start's sea level is
  a fill from GODAS's edge, not an analysis, and the ocean-only forcing is 0.
- The tripolar grid and start take the 0.5.0 rules of "Fixed in 0.5.0"
  (127,018 deep channel cells shoaled; the start's cells on water more than
  0.01 kg/m3 lighter below 2,000 m: 1,411 of 57 million, against 263,633
  from the 0.4.0 rule on the same grid and day).  The fill through the
  model's own water runs level by level; it visits only the cells next to the
  water filled in the pass before, so the start takes about 2 min and 14 GB
  of host memory; the largest single part left is compressing the file
  (about 30 s).
