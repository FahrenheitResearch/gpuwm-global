# ArWen Global: the experimental global spectral model

ArWen Global is a moist hydrostatic global spectral model, shipped as its own
distribution and **experimental**. It runs on the gpuwm engine and is a second
dycore beside gpuwm's regional nonhydrostatic model, not a replacement for it:
an ordinary regional forecast reaches none of this code, and nothing about a
regional run changes because this package is installed.

It is reached through one console script:

```bash
gpuwm-global --help
```

This page is what ships, and where the edges are. The route from nothing
to rendered global maps is
[ARWEN_GLOBAL_QUICKSTART.md](ARWEN_GLOBAL_QUICKSTART.md); the model's
internals are [ARWEN_GLOBAL_FULL.md](ARWEN_GLOBAL_FULL.md).

## What experimental means here

Three things, and the first two are enforced rather than merely stated:

- **Every runnable configuration carries an acknowledgement.** A TOML
  without the exact line `acknowledgement = "research-only-arwen-global-v1"`
  is refused while it is being loaded. The native physics suite requires a
  second one of its own.
- **The configuration surface can move between releases.** Keys, defaults
  and checkpoint schemas are not held stable for this model the way the
  regional namelist surface is. A checkpoint archive is identity-locked to
  the physics-options era it was written under.
- **The output is not a supported product.** No forecast-skill claim is
  made anywhere in this document. What is measured is listed; what is not
  is listed beside it.

## The door

Three legs, and they are the shape of a run:

```bash
gpuwm-global run CONFIG.toml --outdir out/global

gpuwm-global assimilate CONFIG.toml CHECKPOINT.npz --obs OBS.csv --out analysis.npz

gpuwm-global export CONFIG.toml out/global/arwen_global_step*.npz \
  --outdir out/global-tapes
```

`export` dates the tapes from the analysis a config starts from, so no date
is typed for a shipped day. `--start-date` is for an analytic config, which
has no date of its own; a config that starts from an analysis refuses a
`--start-date` that is not its analysis time.

The core a bare config runs is the semi-Lagrangian one, `[time] integrator =
"sl_si"` at a 300 s step at every truncation: a config that says nothing
about the core gets it, with the core's own drain and gather
(`arwen_global_gdas_t255_native_24h_bare` is that file in
the tree; the quickstart's day, `arwen_global_gdas_t255_native_sl_si_24h`,
runs the same core). `integrator = "imex_ssp3"` selects the
Eulerian core by name at the step its CFL gate admits, written out in every
shipped Eulerian config. The grade the default rests on is the equal-cost
scorecard of record (MEASURED 2026-09-06 on the RTX 5090: `sl_si` at T383 and
300 s against `imex_ssp3` at T255 and 120 s for the same card-time, 5 rows
better, 4 worse, 9 level on the ASOS stations at 18Z and 00Z and the IGRA2
soundings at 12Z and 00Z). The four rows it loses are 18Z sea-level pressure
(+0.076 hPa), 00Z 2 m dewpoint (+0.311 K), 12Z 500 hPa height (+0.26 m) and
00Z 850 hPa temperature (+0.072 K); the winning rows, the same-truncation
record and the wall per forecast day are in the full document's
semi-Lagrangian section.

Sizing is not a separate step. `run`, `go`, `cycle` and `assimilate` price
the card before they allocate anything and refuse a plan that will not fit,
and the same estimate is a document of its own for a program:

```bash
gpuwm-global run-plan PLAN.json --estimate
```

The engine's own preflight door does not price a global configuration on a
published engine. MEASURED on the Windows desktop 2026-09-10 against
`gpuwm 2.7.0` and `gpuwm 2.7.2`, and 2026-09-29 against `gpuwm 2.8.0`:
`gpuwm check` on a shipped experiment refuses by name with `unknown table(s) ['arwen_global', 'time', 'semilag', ...]`,
because the engine's sizing route recognises the regional tables and not
these. The
itemizing estimator is this package's (`arwen_global.sizing`) and the engine
calls it the day it routes a global TOML to it; until then the itemization
is what a refusal prints and what `--estimate` carries.

The rest of the research surface stays on the module door and is not part
of the product: pins, checkpoint and export inspection, Level-4 checkpoint
migration, the one-way regional parent bridge, and the native physics
qualification battery.

```bash
gpuwm-global --help
```

## Resolution rungs

The Gaussian grid a truncation implies is arithmetic, not a table:
`dealias_factor` (1.5 in every shipped configuration) sets
`nlon = ceil(2 * 1.5 * (T + 1))` and `nlat = ceil(1.5 * (T + 1))`.

| truncation | Gaussian grid (nlon x nlat) | spacing at the equator | truncation wavelength |
|---|---|---|---|
| T63 | 192 x 96 | 208.5 km | 630.4 km |
| T255 | 768 x 384 | 52.1 km | 156.7 km |
| T533 | 1602 x 801 | 25.0 km | 75.0 km |
| T1023 | 3072 x 1536 | 13.0 km | 39.1 km |

Spacing is `2 pi a / nlon` at `a = 6371.22 km`. The truncation wavelength
is the isotropic convention `2 pi a / sqrt(n(n+1))` at `n = T`, which is
the convention the instrument in
[docs/arwen-global-effective-resolution.md](arwen-global-effective-resolution.md)
reads spectra under; the T63 and T533 entries are quoted from it, and the
T255 and T1023 entries are the same formula at T = 255 and 1023. Nothing on this page is quoted
in multiples of grid spacing. Where that document recomputes a superseded
reading it uses the plainer isotropic `2 pi a / T`, which is 0.8 % longer
at T63 and 0.09 % longer at T533; the one place this page quotes such a
figure says so.

T1023 is the finest rung the model has run: since 0.2.5 the shipped
`arwen_global_gdas_t1023_native_sl_si_24h` runs its day on one 96 GB card
at one latitude band with nothing parked (9.57 s a step on an RTX PRO 6000
Blackwell; the config header has the measurement). Since 2026-09-06 the door
sizes each rung against the card in front of it rather than refusing what
does not fit resident: T383 runs on a 16 GB card and T533 on a 32 GB one,
with nothing set (see Sizing). Vertically, the default is a
surface-stretched hybrid coordinate at 40 levels to a 100 Pa lid, whose
lowest full level sits about 23 m above ground in the standard atmosphere,
because every surface scheme assumes tens of metres rather than hundreds.
A second layout is selectable as `[vertical] coordinate = "jet_refined"`
(48 levels): the same stack with its 120 to 400 hPa band re-laid as
twelve 23.4 hPa layers and a three-layer taper to the kept 56 hPa layer
below, every half level outside 118.73 to 504.19 hPa the default's own.
It exists because the upper-air scorecard's representation floor read the
default's 44 to 60 hPa layers across the jet costing 1.85 m/s of 250 hPa
vector wind and -0.53 m/s of speed before any forecast; on the candidate
the same floor reads 0.57 m/s and -0.16 m/s (`python -m
arwen_global.upper_air_scorecard --floor ANALYSIS --config CFG`
prices a level set before a card runs it). A config that names the
coordinate and no `nlev` gets 48; a count whose band would be coarser
than 25 hPa is refused naming 48. The receipt's `vertical` block reports
the thickest layer in the 120 to 400 hPa band for either layout.
Graded against the 40-level control over the same 24 h at T255 at the
control's own settings (GDAS 2026-09-01 00Z, dt 50, hourly checkpoints,
order-4 hyperdiffusion; 2026-09-05): the
250 hPa vector wind rmse at 24 h falls from 5.00 to 4.73 m/s and its speed
bias from -0.84 to -0.49, Z500 from 8.78 to 8.67 m (northern extratropics
8.77 to 8.51), the northern 250 km kinetic-energy ratio at 250 hPa rises
from 0.67 to 0.89, while the CONUS 2 m warm bias grows 0.06 K, the wall
17 percent and the allocator peak from 8.51 to 10.08 GiB. The 40-level
stack stays the default: the 35 km target at 48 levels prices at
18.51 GiB of pool at the default radiation chunk and 16.68 at a
5,000-column chunk, both above what a 16 GB card can hold RESIDENT, and the
24 h wind gain is a fifth of the floor's.  Since 2026-09-06 that shape
still runs on that card: the sizer streams grid space through it and parks
the persistent state in pinned host memory, with no flag set. The shipped door,
`arwen_global_gdas_t255_jet48_24h`, is the 40-level
verify config with its vertical table changed and nothing else, so it runs
that config's case at the tree's order-8 hyperdiffusion default; the
48-against-40 pair of those two files has not been graded.

The prognostic spectral state is relative vorticity, divergence, potential
temperature, log surface pressure, six water species and five number
moments, at every level, plus two-dimensional surface pressure. The number
moments are transported, diffused, repaired, checkpointed and restarted as
first-class fields rather than hidden inside a microphysics wrapper.

## Two cores, and the step each one takes

ArWen Global has two time integrators and every truncation runs either.
`[time] integrator = "sl_si"`, the two-time-level semi-Lagrangian
semi-implicit core, is the default at T255, T383 and T533 and steps 300 s
when `dt_s` is omitted: a config that names no integrator runs it
(`config.SHIPPED_INTEGRATOR`), and the configs of record
(`configs/arwen_global_gdas_t{255,383,533}_native_24h.toml`) name
neither an integrator nor a step, so a bare run of one is the default with
nothing set. `"imex_ssp3"`, the Eulerian IMEX pair, is selectable by name
at every truncation at the step its own refusal sets (below), with its
ten-step identity pinned in the changelog. The default was chosen on
2026-09-06 on two measured things, the observation grade at equal cost and
the wall per forecast day, and this page carries both;
[ARWEN_GLOBAL_FULL.md](ARWEN_GLOBAL_FULL.md) carries the scheme. What a
config leaves out under `sl_si` reads that core's own defaults:
`[semi_implicit] off_centring_weight` 0.55 (the value every graded arm ran
at), `[time] minimum_fold_determinant` 0.2 (the trajectory fold gate, which
replaced the 0.75 norm ceiling the graded arms ran under), and the drain and gather the dry
ladder of 2026-09-07 chose for the 300 s step, order 16 at 720 s at the
truncation on the six-point quintic gather with three trajectory iterations
(`config.SEMILAG_DIFFUSION_ORDER`, `_EFOLD_S`,
`semilag.options.SemiLagrangianOptions`). The arms of the equal-cost grade
below ran the quasi-monotone cubic gather at order 8 and 2,160 s, the
core's values before the ladder was read; the shipped package's own rows
against the same Eulerian arms are in the second table.

The omitted semi-Lagrangian step is 300 s at every truncation
(`config.DEFAULT_SEMILAG_STEP_S`); a written `dt_s` is read as written.
Under the trajectory fold gate the T533 300 s forecast from GDAS
2026-09-25 12Z completes 120 h with every gate passing (smallest fold
determinant 0.808), where the retired 0.75 norm gate stopped the same
configuration at 41.9 h. This is a stability statement and does not
establish forecast skill.

**The grade at equal cost, on one forecast day.** One forecast day from the GDAS 2026-09-01 00Z
analysis, the whole native suite, both cores on one tree, scored at the
ASOS stations at 18Z and 00Z and the IGRA2 radiosondes at 12Z and 00Z
with the GFS and IFS forecasts beside them, eighteen rows, each
difference a paired bootstrap over stations and sites with the project's
0.03 admission bar in the row's unit (`tools/semilag_grade_tables.py`).
The bootstrap resamples stations and sites within that day; its intervals do
not sample variation across weather days. These win and loss counts are
single-case validation evidence, not an estimate of skill across seasons or
regimes. MEASURED 2026-09-06, the scorecard of record:

| pair (candidate against reference) | wins | losses | ties | the losing rows | wall, same card |
|---|---|---|---|---|---|
| `sl_si` T255 at 300 s against `imex_ssp3` T255 at 120 s | 3 | 3 | 12 | 12Z Z500 +0.39 m, 00Z T850 +0.060 K, 00Z T500 +0.034 K | 279 s against 673 s, RTX 5070 Ti |
| `sl_si` T383 at 300 s against `imex_ssp3` T255 at 120 s (the equal-cost pair) | 5 | 4 | 9 | 18Z MSLP +0.076 hPa, 00Z Td2 +0.311 K, 12Z Z500 +0.26 m, 00Z T850 +0.072 K | 394 s on the RTX 5090 against 673 s on the RTX 5070 Ti |
| `sl_si` T383 at 300 s against `imex_ssp3` T383 at 80 s | 4 | 5 | 9 | 18Z MSLP +0.080 hPa, 00Z Td2 +0.259 K, 12Z Z500 +0.43 m, 12Z W250 +0.129 m/s, 00Z T850 +0.101 K | 394 s against 1,267 s (shared card), RTX 5090 |
| `imex_ssp3` T383 at 80 s against `imex_ssp3` T255 at 120 s (resolution alone) | 4 | 1 | 13 | 18Z Td2 +0.039 K | 1,267 s against 673 s, two cards |

On this case, at the measured truncations, the semi-Lagrangian core wins
at the surface on temperature and wind and loses on dewpoint and aloft; in the equal-cost pair
its 00Z 2 m dewpoint is 0.31 K worse than the T255 Eulerian arm's, ten
times the bar, while its 00Z 2 m temperature is 0.24 K better, eight times
the bar. The rule this line uses is that the core which, at the same
card-time, grades more rows better than worse on the observation
scorecard and runs the forecast day in less wall takes the default, with
every gate of record green and the rows it loses named; so `sl_si` is the
default at all three truncations, and a user who weighs the 00Z dewpoint
or the 850 hPa column above 2 m temperature and 10 m wind selects
`imex_ssp3` by name at its rule step. Where the choice is not clean it is
said: the dewpoint loss above is the largest single row in any pair, and
the T533 pair was not graded (the `sl_si` T533 day never had an empty
RTX 5090 in the window, and the door prices it at 24.45 GiB), so the T533
default follows the two graded truncations and this page says so.

**The same arms on the fixed core.** The lid fix of the semi-Lagrangian
core (the whole-theta gather, ARWEN_GLOBAL_FULL.md) landed while the arms
above ran, so they are the core before the fix; the shipped core is the
one after it, and the same arms re-run on it were scored in the same
table against the Eulerian core at its shipped 90 s. MEASURED 2026-09-07,
same case, same suite, same stations and sites:

| pair (candidate against reference) | wins | losses | ties | the losing rows | wall |
|---|---|---|---|---|---|
| `sl_si` T255 fixed against `sl_si` T255 before the fix | 4 | 1 | 13 | 18Z T2 +0.057 K (the wins: 00Z MSLP -0.034 hPa, 12Z Z500 -0.05 m, 12Z W250 -0.069 m/s, 00Z Z500 -0.21 m) | 293 s against 279 s, RTX 5070 Ti |
| `sl_si` T383 fixed against `sl_si` T383 before the fix | 5 | 2 | 11 | 18Z T2 +0.067 K, 00Z T2 +0.079 K (the wins: 00Z Td2 -0.057 K, 12Z W250 -0.093, 00Z W250 -0.169, 00Z W850 -0.110 m/s, 00Z Z500 -0.15 m) | 338 s against 394 s, RTX 5090 |
| `sl_si` T255 fixed at 300 s against `imex_ssp3` T255 at 90 s | 4 | 4 | 10 | 18Z MSLP +0.041 hPa, 12Z Z500 +0.45 m, 00Z T850 +0.054 K, 00Z T500 +0.035 K (the wins: 18Z T2 -0.056 K, 18Z wind -0.058 m/s, 00Z Td2 -0.121 K, 00Z Z500 -0.45 m) | 293 s against 1,050 s, RTX 5070 Ti |
| `sl_si` T383 fixed at 300 s against `imex_ssp3` T255 at 90 s (the equal-cost pair) | 2 | 4 | 12 | 18Z MSLP +0.057 hPa, 00Z Td2 +0.130 K, 12Z Z500 +0.34 m, 00Z T850 +0.055 K (the wins: 18Z wind -0.066 m/s, 00Z Z500 -0.55 m) | 338 s on the RTX 5090 against 1,050 s on the RTX 5070 Ti |
| `sl_si` T383 fixed at 300 s against `imex_ssp3` T383 at 80 s | 3 | 4 | 11 | 18Z MSLP +0.059 hPa, 00Z Td2 +0.203 K, 12Z Z500 +0.40 m, 00Z T850 +0.086 K | 338 s against 1,267 s, RTX 5090 |
| the shipped package (`sl_si` T255, six-point gather, order 16 at 720 s, the lid fix; the bare door, no flag) against `imex_ssp3` T255 at 90 s | 4 | 4 | 10 | 00Z T2 +0.097 K, 00Z wind +0.048 m/s, 12Z Z500 +0.31 m, 00Z T850 +0.050 K (the wins: 18Z T2 -0.050 K, 18Z Td2 -0.032 K, 18Z wind -0.055 m/s, 00Z Td2 -0.129 K) | 246 s against 1,050 s, RTX 5070 Ti |
| the shipped package against `imex_ssp3` T255 at 120 s | 3 | 2 | 13 | 12Z Z500 +0.20 m, 00Z T850 +0.052 K (the wins: 18Z T2 -0.035 K, 18Z wind -0.050 m/s, 00Z Z500 -0.25 m) | 246 s against 673 s |
| the shipped package against `sl_si` T255 fixed (the cubic gather at order 8 and 2,160 s the rows above ran) | 1 | 3 | 14 | 00Z Z500 +0.47 m, 12Z W850 +0.051 m/s, 00Z W850 +0.064 m/s (the win: 12Z Z500 -0.14 m); it keeps 2.05 times the cubic package's vorticity power at wavenumbers 181 to 230 | 246 s against 293 s, RTX 5070 Ti |

The rows the fix and the package add are small and aloft. The shipped
package's rows (MEASURED 2026-09-07, the bare door run on the RTX 5070 Ti,
246.0 s a forecast day, 8.701 GiB, every gate green, the tripwire silent,
scored with the same chain on the same analysis) are a wash against the
Eulerian core at either step, the same count the cubic package reads at
90 s, and give back 0.47 m of 00Z 500 hPa height and 0.05 to 0.06 m/s of
850 hPa wind head to head with the cubic package while keeping twice its
power at the scales the scorecard cannot read; a second run of the same
door, scored on its own station set, read 2 wins, 2 losses, 14 ties against the 120 s arm,
the 18Z 2 m temperature win at the interval's edge by 0.001 K. The T383
rows are the cubic package's: the shipped package was not run at T383. A
verdict count moves with the station set at one marginal row: the T255
fixed pair against the 90 s arm reads 4 wins, 5 losses, 9 ties on a
T255-only set of 1,577 stations (the 00Z 10 m wind row, +0.045 m/s with an
interval of [+0.003, +0.093], a loss there and a tie on the 1,519-station
set above); every other row keeps its verdict.

The fix moves the column the way its mechanism says it should: the wins
it adds are aloft (250 hPa wind at both hours, 850 hPa wind, 500 hPa
height at 00Z) and the dewpoint loss shrinks from 0.31 to 0.13 K, while
2 m temperature gives back 0.06 to 0.08 K of its win. Every gate stayed
green on every arm. The decision above stands on the scorecard of record
and the wall; these rows are the shipped core's, on the page so a user
reads the core they run and not the one that was graded first. One thing
the rows cannot see is stated here because it is measured: the bare run
of the T255 config of record on the fixed core (MEASURED 2026-09-07, the
archived GDAS 2026-08-30 18Z day, RTX 5090, 186.8 s for the forecast day,
every gate green), read level by level against the Eulerian 24 h
checkpoint of the same day, disagrees at the model lid by +16.4 K at the
top level and -12.0 K at the second, zonally uniform at every latitude,
within 0.1 K from the fourth level down, with the eddies at the lid agreeing
to 2 percent: half the +33.6 K the fix removed, of the same shape, inside
the three-level sponge of a column whose top is 1 hPa, forty levels above
the highest scorecard row. It was carried as open
(`tools/semilag_lid_structure.py` reads it from any two checkpoints), and
its dynamical cause is now fixed (DYC-1): both cores read the top layer
one-sidedly, the semi-Lagrangian search clamping departures at the top full
level instead of the lid interface and the Eulerian flux keeping a zero
boundary gradient. With the physics off, the bare T255 day's global-mean
level-0 drift went from -12.6 K a day to +0.5 K a day (MEASURED 2026-10-05,
RTX 4090, GDAS 2026-09-01 00Z); with the native suite it went from -62.4 to
-54.2 K a day, and that remainder arrives with the physics and stays open
against it (ARWEN_GLOBAL_FULL.md has the level-by-level numbers).

**By scale.** `tools/arwen_global_spectrum_bands.py`, 24 h, vorticity
power by total wavenumber in the candidate over the reference, read on the
model level nearest 500 hPa (level 19 of the 40-level stack, 475 hPa at the
reference surface pressure). Until 2026-09-07 the instrument never found
the level table in the receipt and silently read level 26, which is
793 hPa, so the numbers first published under this heading were the lower
troposphere's; these are the re-read of the same checkpoints (MEASURED
2026-09-07). The semi-Lagrangian core keeps 0.30 of the Eulerian arm's
power at wavenumbers 181 to 230 at T255 (0.34 after the fix, against the
90 s arm) and 0.22 at T383, 0.82 of the whole spectrum at T255 (0.79 after
the fix), while doubling the Eulerian step from 60 to 120 s moves that
band by 3 percent and the whole spectrum by 2 percent (the truncation tail
at 231 to 255 is the one band the Eulerian step moves: 0.64 at 90 s and
1.07 at 120 s against 60 s): the drain is the scheme's, not the step's.
The equal-cost pair carries 0.55 of the T255 Eulerian arm's power at 181
to 230 (0.62 after the fix), 0.84 of its power at 231 to 255 (2.0 after
the fix; the T255 arm's own truncation tail is drained by its
hyperdiffusion) and everything above wavenumber 255 that T255 does not
have. A band ratio on one model level moves with the level: the fixed
T255 core against the 90 s arm reads between 0.19 and 0.71 at 181 to 230
across levels 12 to 21 (100 to 590 hPa) and 0.50 at 240 hPa, and the
pressure-surface instrument (`tools/semilag_scale_diagnostics.py`, linear
in ln p to the 500 hPa surface) reads the T255 core against the 120 s arm
at 0.47 before the fix and 0.45 after it. Surface pressure agrees to
2 percent in every band between arms of one truncation; between the T383
and T255 arms the 231 to 255 band of surface pressure differs by 23
percent, the T255 arm's truncation tail.

**The Eulerian step is a rule, not a number.** The runner refuses an
Eulerian step whose spectral CFL `dt |V|max sqrt(N(N+1)) / a` exceeds
`[time] maximum_cfl` (0.75). The shipped step is the largest multiple of
5 s dividing the hour whose CFL on the strongest analysis day on disk
stays at or under 0.70 of that gate, so it survives a stronger day than
the one it was set on; an Eulerian config that omits `dt_s` gets it
(`config.default_eulerian_step_s`), and a day stronger than any on disk is
refused by name, the refusal and the receipt's `cfl` block both saying
which step that day would have admitted. MEASURED 2026-09-06
(`tools/arwen_global_cfl_sweep.py`): nine GDAS analyses, every cycle on
the nodes from 2026-08-30 18Z to 2026-09-02 00Z and the 2026-09-21 18Z
medicane start, each run for a whole forecast day at T255 on the Eulerian
core with the whole native suite, and each read again at T383 by a
one-step probe on the RTX 5090 (MEASURED 2026-09-07 01:10 to 01:32 UTC).
On every day the maximum is the analysis's own jet at step 1, and the flow
relaxes to 0.37 to 0.46 of it by hour 6; the strongest day is 2026-08-31
00Z at 136.9 m/s implied at T255 and 139.0 m/s at T383 (the probes read
1.015 times the T255 wind on that day, 1.019 across the nine; the table
below keeps the 139.6 the sweep tool derives, the more conservative of
the two). The T533 row reads the same analyses through the ratio a
two-step T533 probe measured on 2026-09-01 00Z (1.033).

| truncation | strongest day on disk, implied wind | shipped step of `imex_ssp3` | CFL on that day at it | step the gate itself admits | shipped before 2026-09-06 |
|---|---|---|---|---|---|
| T255 | 136.9 m/s (2026-08-31 00Z) | **90 s** | 0.494 (66 percent of the gate) | 120 s | 60 s (43 percent of the gate on the day of record) |
| T383 | 139.6 m/s (139.0 measured by the probe) | **60 s** | 0.504 (67 percent) | 80 s | 80 s in the graded arm |
| T533 | 141.3 m/s | **40 s** | 0.473 (63 percent) | 60 s | 25 s (set against a day-2 jet of an earlier tree) |

100 s at T255 fails the rule on 2026-08-31 00Z (0.549, which is 0.73 of
the gate); 45 s at T533 would need that day under 139.3 m/s and it is
not. 120 s at T255 and 80 s at T383 stay selectable
(`arwen_global_gdas_t255_native_imex_24h_dt120`,
`..._t383_native_imex_24h_dt80.toml`) as the steps the CFL gate itself
admits on the day of record, 0.86 and 0.88 of the gate, with no margin
for a stronger day. The Eulerian configs are
`..._t255_native_imex_24h.toml` (90 s), `..._t383_native_imex_24h.toml`
(60 s) and `..._t533_native_imex_24h.toml` (40 s); the semi-Lagrangian
core's spectral CFL is written into the same receipt block as a reading
(about 1.55 at 300 s on the day of record at T255, 2.36 at T383), not a
bound: its trajectories are gathered, not stepped, and the trajectory fold
gate refuses instead where the trajectory map would fold.

**Walls and memory.** MEASURED 2026-09-06 and 07, one forecast day,
in-process wall from the receipt; the card and its other tenants are
stated because a wall shared with another process is a capability row and
not a timing:

| truncation | integrator | dt | steps | wall | minutes a day | device peak | card and tenants |
|---|---|---|---|---|---|---|---|
| T255 | `sl_si` (the shipped package: six-point gather, order 16 at 720 s, the lid fix; the bare door, no flag) | 300 s | 288 | 245.8 and 246.0 s (two runs) | 4.10 | 8.701 GiB | RTX 5070 Ti, a 222 to 342 MiB tenant at the edges of the run (2026-09-07); 228.9 s on an RTX 5090 shared with four processes |
| T255 | `sl_si` (fixed core, the cubic gather at order 8 and 2,160 s the graded arms ran) | 300 s | 288 | 292.8 s | 4.88 | 8.701 GiB | RTX 5070 Ti, shared: four distinct processes seen on the card during the run |
| T255 | `sl_si` (before the fix) | 300 s | 288 | 279.0 s | 4.65 | 8.701 GiB | RTX 5070 Ti, shared (the clean timing of record is 256.7 s, 4.28 minutes) |
| T383 | `sl_si` (fixed core, the cubic gather) | 300 s | 288 | 337.9 s | 5.63 | 15.859 GiB | RTX 5090, shared: three distinct processes |
| T383 | `sl_si` (before the fix) | 300 s | 288 | 394.2 s | 6.57 | 15.858 GiB | RTX 5090, shared: six processes, five over 1 GiB |
| T255 | `imex_ssp3` | 90 s (the rule's step) | 960 | 1,050.2 s | 17.50 | 6.991 GiB | RTX 5070 Ti, shared: two distinct processes |
| T255 | `imex_ssp3` | 100 s | 864 | 723.9 s (715.4 to 728.9 over eight days) | 12.07 | 8.568 GiB | RTX 5070 Ti, ALONE on all eight days (the CFL sweep's own analyses): the one clean Eulerian timing taken |
| T255 | `imex_ssp3` | 60 s | 1,440 | 1,108.8 s | 18.48 | 8.568 GiB | RTX 5070 Ti, the arm of record (its clean timing, card verified empty, is 1,099.3 s) |
| T255 | `imex_ssp3` | 120 s | 720 | 673.4 s | 11.22 | 8.568 GiB | RTX 5070 Ti, shared |
| T383 | `imex_ssp3` | 80 s | 1,080 | 1,266.7 s | 21.11 | 15.560 GiB | RTX 5090, shared: three processes, all over 1 GiB |

Only the sweep row was taken alone; every other row shared its card and
is a capability reading. The timings of record for the two T255 cores at
60 and 300 s, taken on a card verified empty, are 18.322 and 4.278
minutes a day (ARWEN_GLOBAL_FULL.md). On the RTX 5090 the Eulerian core
costs 357 ms a step at T255 (MEASURED 2026-09-06), so the
rule's 960 steps are about 5.7 minutes a day plus initialisation, against
the semi-Lagrangian T383 arm's 5.6 minutes on a shared card: that is the
equal-cost pairing, the T383 semi-Lagrangian day for the price of the
T255 Eulerian one, and it holds on the 5090 within about 15 percent. On
the RTX 5070 Ti the semi-Lagrangian T383 arm does not fit (15.9 GiB of
16.3). The sizing door prices `sl_si` at 8.60, 15.01, 24.45 and 53.78 GiB
at T255, T383, T533 and T799; T383 measured 5.6 percent above it.

**Steps longer than 300 s: cadences in seconds, a stratospheric reading
and Hortal's SETTLS.**
None of these is a default, and a config that sets none of them runs the
forecast it ran before under the config hash it had.

- The in-situ ledger samples its spectra, flushes and energy marks every
  so many steps, so a run at a longer step samples less of its forecast
  and the spectral tripwire's six-sample trailing mean covers a longer
  stretch of it. `[insitu] spectra_every_s`, `flush_every_s` and
  `energy_every_s` give these cadences in seconds of forecast time
  instead. Each must be a whole number of steps, or the config is refused
  at load; a cadence given both in steps and in seconds is refused. The
  steps are counted from the forecast start, so a restarted segment
  samples the steps a straight run samples.
- `[insitu] stratospheric_noise_limit` (experimental, off unless set)
  reports the run's largest top-decile share of kinetic energy on the
  levels between 10 and 100 hPa (`stratospheric_noise_band_hpa`), read
  from the spectra the ledger already samples. It is a reading: it sits in
  the receipt's in-situ block, never in the run's status, and no limit has
  been calibrated for it. `tools/arwen_global_strat_noise_replay.py`
  replays written ledgers through the same code.
- `[semilag] extrapolation = "settls_departure"` (experimental) reads the
  time extrapolation at the departure point, Hortal's form, where the
  shipped `"settls"` reads it at the arrival point, and
  `level_rate_limiter = true` (experimental) keeps the time-n vertical
  rate where it changed sign. With both set, the shipped T255 600 s
  config run 48 h from four GDAS analyses on an RTX 5090 had four-case
  means no worse than the shipped scheme's at 48 h on six global scores
  (500 hPa height, 850 hPa temperature, 250 and 850 hPa wind and 700 hPa
  humidity RMSE, 500 hPa anomaly correlation), and a lower 10 to 100 hPa
  reading in all four cases; 850 hPa temperature at 24 h and the tropics
  at 48 h were slightly worse. The CHANGELOG's 0.1.8 section has the
  numbers and [ARWEN_GLOBAL_FULL.md](ARWEN_GLOBAL_FULL.md) has the scheme.
  Since 0.2.1 it runs on one card at any latitude-band count, and since
  0.2.5 on several cards too (each card takes its neighbours' rows of the
  previous time level once a step; two cards return the one-card run bit
  for bit).
- `[semilag] extrapolation = "settls_residual_departure"` (experimental,
  0.2.1) takes only the residual half of that form and keeps the shipped
  trajectory. It removes the jet ripples the shipped form leaves at T383
  and 300 s (0.26 m/s against 1.21 m/s at 96 h, on the ripple measure
  [ARWEN_GLOBAL_FULL.md](ARWEN_GLOBAL_FULL.md) defines) and costs skill
  there: over four 48 h T383 forecasts the northern-hemisphere 500 hPa
  height RMSE was 21.20 m against 20.38 m. At T255 it is neutral. The
  option's default stays `settls`; the CHANGELOG's 0.2.1 section has the
  numbers. Since 0.2.5 the shipped semi-Lagrangian configs from T383 up
  state the full departure form, `settls_departure`: on four 120 h T383
  forecasts it took the jet noise from about 1.0 to 0.2 m/s and the
  tripwire fires from 9 to 0, with Z500 better or level (CHANGELOG 0.2.5).
- `[semilag] trajectory_solver = "newton"` (opt-in, 0.2.5, device only,
  absent from the identity at its default `"fixed_point"`) solves the
  departure-point equation with the interpolant's own Jacobian, where the
  shipped fixed-point pass can stall under rotation or strong vertical
  shear ([ARWEN_GLOBAL_FULL.md](ARWEN_GLOBAL_FULL.md)). The T1023 day sets
  it; it was not compared with the fixed-point pass there.

Nothing in `[insitu]` enters the config hash.
`tests/test_arwen_global_insitu_cadence_seconds.py` and
`tests/test_arwen_global_semilag_settls_departure.py` hold them to their
contracts on the CPU.

## Two drains at the truncation, and which one is the default

Both cores remove the energy that piles up at the truncation, and there are
two operators for it. `[diffusion] closure` picks one.

**`hyperdiffusion` is the default and nothing changes it.** An exact
exponential factor per total spherical degree at a fixed e-folding time at
the truncation, applied after the semi-implicit map. Under the
semi-Lagrangian core a config that names no drain gets order 16 at 720 s
(`config.SEMILAG_DIFFUSION_ORDER` and `_EFOLD_S`, set on the dry T255 ladder
of 2026-09-07); under the Eulerian core it gets order 8 at 36 min
(`config.DEFAULT_DIFFUSION_ORDER`, 2026-09-04). Every graded arm, every
record hash and every number on this page ran with it.

**`spectral_eddy_viscosity` is selectable and derived rather than tuned.**
`arwen_global.spectral.eddy_viscosity` replaces the chosen e-folding time
with the eddy viscosity the two-point closure theory of turbulence assigns
to a truncation inside a forward energy cascade (EDQNM; Kraichnan 1976,
Chollet and Lesieur 1981, Lesieur and Metais 1996, and on the sphere
Frederiksen and Davies 1997):

```text
nu(k | k_c) = nu_plus(k / k_c) * sqrt(E(k_c) / k_c)
nu_plus(x)  = plateau + cusp_amplitude * exp(-cusp_decay / x)
```

`E(k_c)` is the model's own kinetic-energy spectrum density at the cutoff,
read out of the coefficients every step and per level, as the mean over the
last `tail_degrees` degrees compensated to the truncation along the inertial
slope, so one noisy last degree does not set the drain. On the sphere the
wavenumber of degree n is `sqrt(n (n + 1)) / a`. The constants are the EDQNM
values for a Kolmogorov constant of 1.4: plateau 0.267, cusp 9.21 at decay
3.03, and the eddy Prandtl number 0.6 for potential temperature, vapour and
log surface pressure. The plateau is what the unresolved eddies exert on the
large scales, the cusp is the local transfer across the cutoff, and on a
k^-5/3 range the total drain below the cutoff equals the cascade rate the
spectrum implies, which is the property the constants were derived for and
the property the suite holds. Application is the same exact exponential
factor per degree and per level as the hyperdiffusion, unconditionally
stable, with degrees up to `preserve_degree` untouched. The constants are
options so a sweep can measure the sensitivity to them; at their defaults
nothing in it is tuned. The backscatter term of the same closure, the energy
it also predicts returning from below the cutoff, is not built.

**Record hashes do not move.** The closure's six configuration fields join a
configuration's identity only when the closure is selected, so every
hyperdiffusion config carries the identity it carried before this operator
existed, and the suite holds the two identities apart.
`arwen_global_gdas_t255_native_closure_24h` is the record T255 experiment
with its `[diffusion]` table changed and nothing else.

**It is ungraded on a card.** There is no card run of the closure arm and no
observation score for it: it ships selectable and unmeasured, and the drain
of record is the hyperdiffusion the graded arms ran with. A reader who
selects it is running an arm, not a configuration this model has been judged
on.

## Initialization from one GDAS analysis

A cold start reads a single whole-globe GDAS 0.25 degree pgrb2 f000 object
and decodes it through the Rust mapped-source engine
(`gpuwm.mapped_source.decode_mapped_source`), the same engine the regional
route uses. The source is named as table data, not as a code path:

```toml
[initial]
mode = "analysis"
analysis_grib = "data/gdas-analysis/gdas.t18z.pgrb2.0p25.f000"
analysis_mapping = "gdas-global"
```

A bare id is asked of two authority tables in a fixed order, and it must
resolve to exactly one document in the table that answers, so the spelling
works from an installed wheel as well as from a checkout. Adding an analysis
source here is a mapping document.

**Which table answers, and why there are two.** A source mapping is metadata
the engine owns, which is what keeps adding a source declarative rather than
a code path, so the ENGINE'S table (`gpuwm/authorities`) is asked first for
every spec, every time. No published engine carries any of the six mappings
this model names, and a package whose every shipped GDAS experiment refuses
at its first door is not shipped, so the six travel inside this package
(`arwen_global/data/authorities`) and answer only what the engine's table
does not have. The engine's copy wins the moment it publishes one.
`gpuwm-global doctor` prints which of the two answered each row, with the
SHA-256 of the file that answered it (measured on the Windows desktop
2026-09-10 against `gpuwm 2.7.0`, `2.7.1` and `2.7.2`, there 2026-09-12
against `gpuwm 2.7.3`, and there 2026-09-29 against `gpuwm 2.8.0`: 6 of 6
carried on all five), and
`gpuwm-global sources` carries the same fact per row as `mapping.origin`. A
spec both tables carry with DIFFERENT bytes is refused by name with both
digests rather than chosen between: the engine's row having moved past the
one this model was graded with is exactly the case where picking a winner
silently would grade a run against a source table nobody looked at.

Both spellings the tables use reach the same file. A row is asked for as the
file whose name ends at the id (`<id>.mapping.json`) and then as the family
glob (`rw-wps-<id>-*.mapping.json`), because the six documents are named in
both shapes and asking only one of the two questions reports a gap on a
table that carries the row. A bare name is a key into the tables and never a
file in the working directory; a spec that names a path (a directory part,
an absolute path, or the explicit `./name`) opens that file, and the receipt
records it resolved rather than as typed.

**Where the decode stages its frames.** The decode of a whole-globe object
stages several GB of float64 frames, and this model names the directory that
holds them. A published engine takes the same placement from the
`GPUWM_COMPOSE_SCRATCH` environment variable instead of as an argument, so
`arwen_global.mapped_source_compat` translates between the two spellings:
the read of the caller's value, the placement and the restore are one
critical section held across the decode, so two decodes in one process take
turns rather than staging into each other, and each decode's receipt names
which of the two placed the directory it used. A nested decode names this
package's own enclosing placement rather than crediting a caller who set
nothing. A value the caller set is left alone and reported as theirs.

Two refusals belong to this path and both stay:

- A **cropped** analysis cannot initialize a global model. The initializer
  measures the longitude ring and refuses one that does not close. The
  default GDAS transport is an area crop, so a global cold start asks for
  `--mode full-file` deliberately.
- A **masked or partial-coverage** field is refused by name after
  regridding rather than filled, because a non-finite cell in the initial
  state is a forecast that fails somewhere later with no trace of why.

Model terrain is the spectrally resolved version of the analysis orography
and surface pressure moves hypsometrically onto it, so the lowest layers
stay hydrostatically consistent with the smoothed mountains.

A key filters that terrain further, set by the shipped semi-Lagrangian
T127 to T1023 days (below):
`[initial] orography_filter_half_degree = n0` multiplies its spectral
coefficients by `exp(-ln2 (n(n+1)/(n0(n0+1)))^2)` (half amplitude at total
degree n0, degree 0 kept) before the surface pressure moves onto it, and
the statics carry the filtered terrain. `0.0`, the default, is the
unfiltered path above and leaves the config hash as it was; any other value
must lie in `0 < n0 <= truncation`, joins the hash, and is named in the
receipt's `initial.provenance.orography_filter`. Only an analysis start
reads it; the analytic modes refuse the key.

The unfiltered terrain rings at T255 and below. Cut sharply at
the truncation, the 0.25 degree analysis orography still holds about a
third of its n = 100 amplitude at n = 255, and from GDAS 2026-11-20 00Z the
cut put a sign-changing ripple of 10.0 m RMS and up to 36 m on the open
east Pacific 600-1200 km off the Andes; the default T255 and T127 days draw
it as rows of evenly spaced rain cells west of Ecuador and closed 588 dam
contours over the northern Andes. Stating the half degree that leaves a
tenth of the amplitude at the truncation
(`spectral.orography_filter.default_orography_half_degree`: 46.54 at T63,
93.94 at T127, 188.75 at T255, 283.57 at T383) takes the ripple to 0.98 m
RMS at T255 and the rings off the maps, at a cost measured at +24 h on two
starts (CHANGELOG 0.5.0, Added): a lower mean 500 hPa height and a higher
Z500 RMSE in the northern extratropics on every day (T255 10.34 to 10.93 m
from GDAS 2026-11-20, 8.95 to 9.18 m from 2026-11-10), a tropics gain on
three of the four days, and on the 11-20 start less rain on the northern
Andes (2.40 to 2.08 mm at T255), where the model is already drier than NOAA
CPC's CMORPH (3.37 mm). Two more experimental keys go with it:
`terrain_sampling = "area_mean"` hands the transform the cell area mean of
the analysis terrain instead of its bilinear sample (alone it leaves the
rings), and `orography_filter_drag_variance = true` adds the terrain the
model does not resolve to the orographic drag's sub-grid standard
deviation; with the filter it makes NH Z500 RMSE better than unfiltered on
both starts (10.05 and 8.54 m) but keeps the NH mean lower, loses the
tropics gain and leaves the Andes drier.

From 0.5.4 the T127, T255 and T383 semi-Lagrangian days (and the T255
day-one day) state that half degree with `orography_filter_drag_variance =
true`, beside the two cloud options of `docs/albedo-fixes.md`. Measured on
the T255 day over five days (21 Dec 2026, against IGRA2 radiosondes, Z500
RMSE at 24 / 48 / 72 / 96 / 120 h): from GDAS 2026-01-15 00Z 15.46 / 23.49
/ 28.20 / 36.51 / 48.59 m released, 15.29 / 21.88 / 27.32 / 34.86 / 47.68 m
with the set; from GDAS 2026-11-20 00Z 16.12 / 20.47 / 31.90 / 34.98 /
47.96 m released, 16.05 / 19.92 / 30.57 / 33.19 / 45.17 m with the set;
from GDAS 2026-04-20 00Z 15.73 / 19.89 / 30.02 / 42.61 / 52.33 m released,
15.59 / 19.18 / 28.76 / 43.12 / 52.98 m with the set (better to 72 h, about
1 % worse at 96 and 120 h). Planetary albedo at 120 h went from 0.377 to
0.334, 0.380 to 0.337 and 0.354 to 0.323 (CERES-EBAF about 0.30). On the
24 h day from GDAS 2026-11-20 00Z the 500 hPa height's grid roughness
(RMS five-point Laplacian) over the northern Andes (10S-10N, 80-70W) went
from 15.3 m to 5.0 m, the closed contours over the Andes went, and the rain
there from 3.15 to 2.81 mm (the drier Andes above, still there).

The semi-Lagrangian T533, T799 and T1023 days set it, at `350.0` each (the
T533 configs on other cores, untested, do not). On the T1023 day
(`arwen_global_gdas_t1023_native_sl_si_24h`), unfiltered, the
GDAS 0.25 degree terrain puts a ripple on the 500 hPa height over the
western mountains at that truncation. On 12 h T1023 runs from GDAS
2026-11-15 06Z, the West box's (35-48N 125-105W) Z500 second-difference
roughness against GFS's (sampled onto the GFS grid; identical fields read
about 0.76) went from 3.62 / 2.98 at 9 h and 4.21 / 3.90 at 15 h
(east-west / north-south) to 1.22 / 0.96 at 12 h, and the 10 m wind's from
1.67 / 1.50 and 1.17 / 1.18 to 0.89 / 0.67. The cost is the highest
terrain in NV/UT/ID (37-45N 120-110W), 3170 m down to 2901 m. Every other
shipped config leaves the key at its default, so no other hash moved; each
of the eight with `orography_filter_half_degree = 0.0` (and the drag variance
line taken out) is back to its hash before the default
(`tests/test_arwen_global_orography_filter_defaults.py`).
At T799 the same key brought that ratio to 1.12 / 0.86 at 12 h and
1.31 / 1.10 at 24 h; at T533 from 1.91 / 1.66 to 0.98 / 0.74 at 12 h, for
0.1 K colder West land 2 m temperature and 10-14 % less 0-12 h rain over
the Andes and the Himalaya (CHANGELOG 0.2.5).

Model levels above the analysis top (every level above 10 hPa on the IFS
open-data start under the 1 hPa lid) take the analysis top temperature
plus the ICAO standard atmosphere's change from the top pressure to the
level, so the column's departure from the standard atmosphere at the
analysis top is carried up through the stratospheric warming; humidity
and wind are held at the top value. The receipt's `analysis_top` block
names the analysis top pressure, the number of model levels above it and
both rules. Holding temperature as well left the IFS start 20 to 40 K cold
between 10 and 1 hPa.

A second analysis source is another mapping row. The ECMWF IFS open-data
step-0 object (0.25 degree, 14 pressure levels from 1000 to 10 hPa, or
13 without 10 hPa before 2026-05-13, surface pressure, skin temperature,
land-sea mask, 2 m and 10 m fields, four soil layers) initializes the same
way through `analysis_mapping = "ecmwf-open-data-global-forecast"`, for
objects from 2024-12-03 00Z, the first with a surface geopotential.
`score` reads the IFS analyses from 2024-03-18 12Z through the package's
own `rw-wps-ecmwf-open-data-global-analysis-grib2` row, whose composition
derives the terrain the earlier objects lack and reads their depth-layer
soil records. That product
carries no sea-ice concentration and no snow depth (it publishes a sea-ice
thickness without a concentration, and snow as water equivalent with a
density), so the cold start takes those surface groups from a second
analysis of the same hour, named beside the first:

```toml
[initial]
mode = "analysis"
analysis_grib = "data/ifs-open/20260901000000-0h-oper-fc.grib2"
analysis_mapping = "ecmwf-open-data-global-forecast"
analysis_fill_grib = "data/gdas-analysis/gdas.t00z.pgrb2.0p25.f000"
analysis_fill_mapping = "gdas-global"
```

The IFS open-data soil layers (0-7, 7-28, 28-100 and 100-289 cm) reach Noah's
(0-10, 10-40, 40-100 and 100-200 cm) by depth: each Noah layer is the
depth-overlap mean of the source layers, which keeps the column's soil
water over the top 2 m. A GRIB soil-level index carries no depth, so the
depths come from `arwen_global/data/soil-level-depths.json` under the
mapping's name, and a level-index source without a row there is refused
rather than handed to Noah by position. The GDAS layers are Noah's and pass
unchanged. The receipt's `soil_layers` block names both sets of bounds.

The fill is by surface group (soil temperature with soil moisture, snow
water with snow depth, sea-ice concentration with thickness): a group the
primary product lacks any field of is read whole from the second product,
so a pair the seeding checks against itself (the snow unit by density) is
never half from each. The atmosphere is never filled. A fill of another
hour, a field neither product carries, or an atmospheric field missing
from the primary refuses by name, and the run receipt names every field's
product (`initial.provenance.field_sources`, `initial.provenance.fill`).
The two keys join the config identity only when set, so a GDAS cold start
keeps its hash. Where the two products' land masks disagree, a filled
plane's bitmap is grown over the primary's coast from its finite
neighbours (eight cells, counted in the receipt) and primary land still
inside the second product's water starts snow-free, counted and located;
a land column whose analysed soil water is zero takes WRF's glacial
convention (saturated) on the land-ice class and its soil class's dry
limit elsewhere, because Noah's frozen-soil relation has no value at
zero water. The IFS route is selectable; the default stays GDAS.

## Two physics suites

### The reference suite

A compact executable suite that the model always has: gray shortwave and
longwave radiation, bulk surface exchange, finite grid-resident surface
water and heat reservoirs, implicit vertical diffusion, Betts-Miller deep
convection, saturation adjustment with latent heating, warm-rain
autoconversion and accretion, rain evaporation, freezing, ice-to-snow and
snow-to-graupel conversion, finite-speed fallout, and accumulated surface
precipitation by category. It closes local atmosphere-plus-surface water
and records the global water repair it applied as a run tracker.

It is a model-integration and conservation reference. It is not advertised
as WRF physics parity, and its long-lead envelope is stated below.

### The native Arwen CUDA suite

`physics.mode = "arwen-native"` runs existing Arwen CUDA column physics on
the Gaussian grid, through the launchers the regional model uses rather
than copied equations, in this fixed order:

```text
RTE+RRTMGP -> MM5 SFCLAY -> Noah LSM -> YSU PBL -> Grell-Freitas cumulus -> Morrison two-moment
```

Radiation fires on its own clock (`radiation_interval_s`: 3000 s in the
T255 configs and, from 0.2.3, in the shipped T383 semi-Lagrangian day;
2100 s in the other T383 configs) and walks the grid in
`radiation_column_chunk` columns. The chunk is a memory setting and does
not set the solver's speed: the two RTE solvers launch over spans of about
SMs x 1024 / 32 columns whatever the chunk is, and the shortwave runs the
sunlit columns only. Both give the bytes the whole-chunk, every-column
driver gave (`tests/test_rrtmgp_column_spans_cuda.py`). On the RTX 5070 Ti
a call is 0.96 s at T255 (chunk 12,500) and 2.17 s at T383 (chunk 5,000),
against 2.26 and 4.30 s before (the changelog has the runs).

Grell-Freitas is default on; `cumulus = "none"` removes it. Three
experimental switches on its shallow arm (0.2.2, all off by default, each
joining the config hash only when set) are
`gf_shallow_buoyancy_from_cloud_base`, `gf_shallow_blqe_to_cloud_base` and
`gf_shallow_depth_min_m`: together at 500 m they took a 10-day T255 August
run's excess of reflected sunlight over the tropical ocean from +30.1 to
+7.9 W/m2 against CERES, in one case. A 30-day December run vented the
trades too, but darkened the Peru deck from +8.5 to -28.8 W/m2.
[trade-shallow.md](trade-shallow.md) has the cause and the runs. Since
0.2.5 the deep arm runs the default D: `gf_deep_experiment = 7` (every WRF
formula that reads the convective memory csum at csum = 39, where WRF's
own lev_start reaches its 0.9 cap), `gf_deep_physics = 34` (two UFS CCPP
pieces: the cloud-depth beta and the moisture-convergence closure members
without WRF's divisor) and `gf_momentum_transport = true` (the deep arm's
momentum transport, coupled as WRF couples it). Over 16 autumn and 16
summer T255 starts to 120 h it improved 24 h scores in every region and
tropical 250 hPa wind, sea-level pressure and rain beyond, at the cost of
more negative tropical mean height and pressure biases (the changelog's
0.2.5 section has the numbers). Stating 0, 0 and false brings back 0.2.4's
Grell-Freitas and its config hashes. The other deep placements
(`gf_deep_experiment` 2 to 6 and 8) and the other `gf_deep_physics` bits stay
experimental and not recommended. At the surface, 0.2.4 adds
`sfclay_ocean_roughness = "coare35"`, the COARE 3.5 open-water Charnock, and
two Noah snow albedo options, `snow_fresh_albedo = "masked"` and
`snow_thaw_albedo` ([ARWEN_GLOBAL_LEVEL5.md](ARWEN_GLOBAL_LEVEL5.md)); all
three are off by default. The adapter owns the top-to-surface reversal and the contiguous FP32 packing at the
boundary, and that conversion is part of its arithmetic identity. A native
half step is all-or-nothing: the caller's exchange cannot be partially
mutated if a later scheme fails.

Admission is fail-closed and by evidence, not by name. Every adapter
declares its scheme identity, backend and precision, required fields,
pressure ordering, restart and budget contracts, and two hashes; a TOML
naming an unregistered adapter is refused before a transform is built.
There is no silent fallback to the reference suite. What the built-in
adapter's evidence currently covers is in the envelope below.

### Orographic gravity-wave drag (on in the T255 and T383 forecast days since 0.2.3)

Until `orographic_drag = "kim-gwdo"` the global model had no gravity-wave
drag of any kind: the only momentum sink aloft is the zonal-mean drag in the
top levels. The option adds WRF's `gwd_opt = 1`, the KIM orographic
gravity-wave drag with flow blocking (Choi and Hong 2015), carried from the
engine (`arwen_global/core/terrain_drag.py`, `kernels/terrain_drag.cu`) and
added to YSU's momentum tendencies from the column state YSU read, where
WRF's PBL driver adds it. It is a native adapter option, off by default,
and **on** in the two forecast days a user is pointed at,
`arwen_global_gdas_t255_native_sl_si_24h` and
`arwen_global_gdas_t383_native_sl_si_24h`, from 0.2.3 (every other shipped
config keeps it off and keeps its 0.2.2 hash; `orographic_drag = "none"` in
a copy of the T255 day gives 0.2.2's arithmetic and hash, and a copy of the
T383 day, whose radiation interval also moved, needs
`radiation_interval_s = 2100.0` as well for 0.2.2's hash). It is on
because of the 16-start forecast scorecard (2026-09-14 to 11-08, 120 h,
T255, GFS analysis truth): NH Z500 RMSE at 120 h 54.3 against 52.0 m (14
of 16 starts better), NH MSLP 5.33 against 5.11 hPa (16 of 16), NH 250 hPa
wind 0.40 m/s lower, about 3.6 h of NH Z500 lead at 96-120 h; the southern hemisphere
neutral (SH MSLP +0.08 hPa at 120 h, 5 of 16 better). Its skill at T383
and over a season has not been measured. There is still no non-orographic
gravity-wave drag (the drag of waves from convection and fronts, which
carries most of the momentum into the upper stratosphere and mesosphere).

```toml
native_adapter_options = { ..., dx_m = 52100.0, orographic_drag = "kim-gwdo" }
```

It reads ten sub-grid orography planes per column (VAR, CON, OA1-4, OL1-4)
from WPS_GEOG's `orogwd_10m`, cached once per truncation beside the
land-surface statics. Nothing has to be run by hand: `gpuwm-global statics
CONFIG` builds the drag's cache after the land-surface one, and `run` (and
`go`) builds it before it prices the card when it is missing, from the
WPS_GEOG tree the land cache was built from. When that tree has no
`orogwd_10m` (the WPS_GEOG trees on both of the hosts this release was
checked on had none) the run stages it there with the engine's own
`gpuwm fetch-geog --datasets orogwd_10m --source ncar` (3.3 MB, its SHA-256
pinned by the engine; it took 4.5 s on one host). By hand:

```bash
gpuwm fetch-geog --datasets orogwd_10m --source ncar
gpuwm-global statics CONFIG --orographic
```

What cannot be built or fetched (no network, no write access to the tree)
stops the run before its first step with one sentence naming those two
commands and `orographic_drag = "none"`. What is prescribed, not measured:

* the planes are GEOGRID.TBL.ARW's: `average_4pt` of the 10-arc-minute
  source at each column, 0 on water. They are not re-aggregated over a
  column's own area, so at T255 VAR misses the terrain variance between
  the 18 km and 52 km scales, as it does for a WRF user at 50 km: over land
  a standard deviation of 72 m, where the columns' own boxes hold 122.
  `ARWEN_GLOBAL_OWN_BOX_TERRAIN=1` (EXPERIMENTAL, off by default) computes
  the ten planes over each column's own box from `topo_gmted2010_30s`
  (183 MB, staged the same way), as MPAS-A does for this scheme, into its
  own cache `<stem>-orography-own-box.npz` (22 s at T255). It makes the
  drag over land seven times as strong (0.18 against 0.02 Pa) and no
  forecast has been scored with it yet; a restart keeps the planes its
  checkpoint was made with. The
  engine's static-fields crate refuses the Gaussian grid for these rows,
  so this package reads the dataset itself;
* the scheme's grid length is one value for the globe, `dx_m`;
* the drag adds no heat (WRF's scheme returns none), so the kinetic energy
  it removes is not returned as dissipation;
* the kernel's words are WRF's under the engine's strict numerics
  (`GPUWM_NUMERICS=strict`); in its default fast numerics multiply-adds are
  fused, as in the other carried kernels.

The option joins the config identity only when on. The statistics' cache
identity travels in the physics state, and a restart that would read
different statistics is refused.

One short measurement, and only that: T255 native from the GDAS 2026-10-15
00Z analysis, 72 h with the drag on and off (RTX 4090, default numerics).
Both arms finished every gate with finite fields (largest wind 92.4 and
92.0 m/s at 72 h). With the drag on, the lowest level's zonal-mean wind
over 30-60N read 0.84 m/s against 0.98, the 60N zonal-mean wind 10.35
against 10.74 m/s at 50 hPa and 13.02 against 13.43 at 200 hPa, and the
polar-cap (60-90N) temperature moved by under 0.25 K at every level from
10 to 850 hPa. The run took 712 s against 696 s and the same 8.64 GiB
device peak. A restart at 24 h reproduced the straight run's 48 h
checkpoint bit for bit, all 134 arrays and its metadata. Three days are not
a season: whether the drag helps the month-scale circulation is what the
long-run validation measures.

### The day-one config (opt-in)

The 16-start scorecard against GFS and IFS put most of ArWen's gap into the
first 24 hours. The cause is a cooling driven by the physics. Grell-Freitas
heats too little early on, and the model has no orographic drag. The
`arwen_global_gdas_t255_native_sl_si_24h_dayone` config switches on two
existing options together: `orographic_drag = "kim-gwdo"` and
`cumulus = "ntiedtke"`. Since 0.2.3 the T255 forecast day carries the drag
itself, so the day-one config is that day with New Tiedtke in place of
Grell-Freitas. It stays opt-in. The drag's cache is built as for the
forecast days (or by hand with `gpuwm-global statics
arwen_global_gdas_t255_native_sl_si_24h_dayone --orographic`).

Measured on all 16 of the scorecard's starts with 120 h runs and the GFS
analysis as truth, against 0.2.2 as shipped; the "+ kim-gwdo" column is the
scorecard's drag arm, which is what the 0.2.3 T255 day runs:

| | GFS | 0.2.2 | + kim-gwdo | day-one set | starts better |
|---|---|---|---|---|---|
| NH Z500 RMSE, 24 h (m) | 5.22 | 10.30 | 9.45 | 8.60 | 16/16 |
| NH Z500 RMSE, 120 h (m) | 41.72 | 54.35 | 52.04 | 50.46 | 15/16 |
| NH Z500 ACC, 120 h | 0.894 | 0.835 | 0.845 | 0.852 | 14/16 |
| Tropical T850 RMSE, 24 h (K) | 0.60 | 1.06 | 1.06 | 0.78 | 16/16 |
| Tropical 250 hPa wind RMSE, 120 h (m/s) | 7.55 | 8.47 | 8.38 | 7.59 | 16/16 |
| Tropical Z500 RMSE, 120 h (m) | 9.16 | 11.24 | 11.33 | 14.20 | 1/16 |
| Tropical Z500 bias, 120 h (m) | -5.17 | +0.07 | -0.91 | -8.83 | 1/16 |

Read off the control's NH Z500 ACC curve on the 14 starts verified to
240 h, the set is worth 7.3 h of lead at 120 h (kim-gwdo alone 3.7 h). The
control reaches ACC 0.8 at 130 h, GFS at 150 h and IFS at 166 h; the set
reaches it at about 137 h.

The cost is tropical Z500, and it is mostly a mean offset. New Tiedtke
causes it: on 6 of the starts, with the drag off, New Tiedtke alone gives
-7.96 m at 120 h. On those 6 the tropical MSLP bias at 120 h is
-0.67 hPa, against -0.77 hPa for 0.2.2.
The surface is therefore not lower, and the offset is in the 1000 to
500 hPa thickness. That is about 0.45 K of layer-mean virtual temperature.
T850 is not colder (+0.13 K against +0.08 K), so the deficit sits above
850 hPa or in the moisture. It is not traced further yet, so the config
stays opt-in.

### Where that physics lives, and what is still the engine's

The native suite's schemes are inside this package, at
`arwen_global.core`: the radiation, cumulus, surface-layer, boundary-layer,
land-surface and microphysics modules, the land-use rulebook, the float64
mirror used by the kernel scorecards to compare GPU arithmetic (code
verification, not an observation score), the CUDA loader, thirteen kernels and
three headers, and the four Noah and land-use tables.

They are carried rather than imported because the published engine's copy of
the schemes this model executes is a different scheme. Measured on the
Windows desktop 2026-09-10 against published gpuwm 2.7.0, line endings
normalised: nine of the eleven carried modules differ, and its radiation
constructor has no effective-size bounding, its Grell-Freitas takes no
arguments, its New Tiedtke no column chunk, its surface layer no vegetation
fraction, its boundary layer no free-atmosphere mixing-length flag, and its
land-use rulebook does not assign the ice soil category. Eight of the fifteen
carried kernel files differ too: the seven translation units `gf.cu`,
`ntiedtke.cu`, `sfclay.cu`, `ysu.cu`, `noah.cu`, `morrison.cu` and
`rrtmgp_rte.cu`, and the header `glibc_flt32.cuh`. A forecast against those
raises inside the physics minutes into a run, or, worse, if the arguments
were adapted away, integrates under a scheme no receipt in the run names.

The other two carried modules are `noah` and `morrison`, and they match the
published engine's copies apart from the carve's import rewrites. They travel
anyway because their kernels are two of the eight that differ and the loader
binds its own directory, so a module left on the engine would compile the
engine's `.cu`. The nine-file figure that used to stand here counted the
whole engine kernel directory rather than the fifteen files this package
carried then (the orographic drag's kernel joined them on 2026-11-11).

Everything else the package reaches is still the engine's, and the files it
reaches are pinned by path, size and SHA-256 in
`arwen_global/data/engine-seam.json`. `gpuwm-global doctor` hashes the
installed engine's copies and prints an `engine seam` section:

```text
engine seam
-----------
  ok   seam                       47/47 files proven
                                  pinned against gpuwm 2.8.5
                                  the scope is the DIRECT engine imports of
                                  the carried physics, plus the assimilation's
                                  filter, the local-GPU switch and two files
                                  those reach; it is not the import closure,
                                  which nothing on the run path enters
                                  the engine's DOORS are not pinned here:
                                  they are measured by symbol in the boundary
                                  section above
```

The scope is stated in the row because the row is a coverage claim, and it is
stated as measured. The 47 rows are the 43 engine modules the carried physics
imports DIRECTLY, plus the LETKF the assimilation runs on the engine, the
local-GPU switch, the eigensolver kernel and the scheme-limits table those two
reach. It is not the import closure: following every import from the 46
pinned then reached 109 modules, and the 63 that were not pinned are entered
only through runtimes this package's door cannot select (measured on the
Windows desktop 2026-09-10 against `gpuwm 2.7.0`). The engine's front doors are deliberately
not pinned by bytes: what this package depends on there is an API, measured by
symbol in `tools/measure_boundary.py` and by signature in
`tools/measure_engine_signatures.py`, and pinning them would print a moved
row on every engine release while saying nothing about the physics.

A file whose bytes moved is named, with what this package reaches in it, and
the summary row above it turns to `note` as well, so a reader scanning
verdict tokens is not shown green over a moved file. It
is a warning and not a refusal: the dependency ceiling (`gpuwm<2.9`) is the
refusal, and "these bytes are not the ones I measured" does not name a
breakage on its own. The pin that matters most is `gpuwm/core/constants.py`,
which supplies the `#define` values to every carried kernel's preamble and so
reaches every kernel's assembled source.

Every run receipt records which of these modules actually integrated, its
origin and the SHA-256 of the file that was imported, under
`physics_modules`, with one digest over the kernel directory the loader
bound, and the seam verdict beside it under `engine_seam`: the version the
pins were taken against, the version that resolved, the proven count and any
file whose bytes moved. The module hashes cannot see the staying half:
`gpuwm/core/constants.py` reaches every carried kernel's assembled source, so
a run against an engine that moved it would otherwise write a receipt
identical to yesterday's while every compiled kernel had changed. Two copies of several of these modules exist in one process -- the
carried ones this model calls and the engine's, which the engine's own
regional drivers import -- so the engine's version number does not answer
"whose physics produced this", and the receipt does.

`tools/pin_engine_seam.py --check` re-measures the manifest against whatever
engine is installed, and writes nothing.

## Assimilation

`gpuwm-global assimilate` folds minutes-fresh point observations into a
checkpoint and writes a restartable analysis beside an
o-minus-b/o-minus-a report. It is a data-density-normalised successive
correction against one deterministic background, with the single-report
limit of the optimal-interpolation gain.

Four things about it are worth knowing before reading a report:

- **Reports are compared at their own height.** Surface pressure reduced
  to the station, temperature to 2 m, wind to the 10 m anemometer, by the
  same similarity diagnostic that writes U10/V10 to the render tapes.
- **Wind increments are applied as their rotational part only.** Spreading
  two scalars puts 40 to 51 percent of the increment's kinetic energy into
  divergence, which is gravity-wave energy the dycore keeps and no report
  measured. `--wind-balance unconstrained` applies the predecessor for
  measurement.
- **The gate of record is cross-validation**, not the assimilated rows. A
  seeded tenth of the reports for each variable with at least 50 accepted
  reports is withheld, and O-A rms must fall below O-B rms on those. The
  older assimilated-row gate passed for any positive gain, including
  reports made of pure noise.
- **A cycled background carries its own assimilation chain.** Every
  assimilated report's hashed identity is written into the analysis
  checkpoint, so a later cycle refuses a report the chain already holds and
  refuses outright when nothing new survives.
- **Dewpoint reports can move the vapor (`--moisture-update on`, off by
  default).** The v1 door left water untouched.
  A 2 m dewpoint report is compared against the dewpoint of the model's
  lowest-level vapor at the station pressure; the innovation is spread by
  the same successive correction with its own vertical localization
  (`exp(-z / 1500 m)` above the surface), and at every level the
  background dewpoint moves by the spread increment and the vapor is
  re-derived through Bolton's relation, so the specific-humidity increment
  is the dewpoint change through the local Clausius-Clapeyron slope. It is
  capped at saturation against the analysed temperature, floored at zero,
  passed through the truncation and closed by the model's positivity
  repair; the dewpoint has its own withheld-tenth gate. Graded whole on
  the 24 h hourly T255 cycle against the CONUS stations (the same cycle
  with and without it), the update took the 18 h dewpoint from -2.76 /
  5.68 to -0.97 / 3.59 K bias / rmse and the sea-level pressure from
  2.70 to 4.19 hPa rmse, so it is selectable and not the default. Sounding humidity
  joins through the `igra2-levels-csv` table entry
  (`tools/arwen_global_igra2_levels_csv.py` writes it from the IGRA2
  archive): a level row carries its own pressure and is compared against
  the vapor profile interpolated to it. The IEM ASOS record (`rw_asos
  fetch`, the file the observation scorecard scores against) decodes
  through its own table entry, dewpoint included; with the update off
  the dewpoint rows are still read and their fit reported, never
  applied.
- **A cycle is `--until-s`.** `gpuwm-global run CONFIG --until-s 3600`
  ends a segment at that model time with the config identity unchanged,
  and the next segment restarts from the checkpoint it ends on; a 48 h
  config therefore carries a 24 h hourly cycle and the forecast from its
  final analysis on one checkpoint lineage.

## Observation streams

The observations the assimilation reads come from Rust front doors, each
writing one neutral table (`gpuwm-obs.table.v2`) that every door of the
tree reads unchanged: worldwide METAR through the IEM archive (266
networks; `rw_asos networks`, `fetch --networks`, `table`) and the
Aviation Weather Center cache (`rw_asos awc`), IGRA2 radiosondes with
every level at its own time (`rw_igra2`), GOES-18 and GOES-19 derived
motion winds (`rw_amv`), NDBC buoys and coastal stations (`rw_ndbc`),
GNSS radio-occultation refractivity (`rw_gnssro`; the public bucket ends
at 2025-07-29), and the WMO Information System 2 notification stream
(`rw_wis2`; messages and BUFR payloads archived and measured, not yet
decoded).  A row carries what it measures (a station pressure recovered
from the altimeter setting is never a reduced sea-level pressure), when it
was measured, when its source published it and when this system first
held it.

```
gpuwm obs streams streams                       every stream, its door, latency class
gpuwm obs streams fetch --stream iem-metar --start 2026-09-01T00:00:00Z     --end 2026-09-01T06:00:00Z --out obs        fetch and decode through the Rust door
gpuwm obs streams hours --tables obs/*/*.csv --start 2026-09-01T00:00:00Z     --end 2026-09-01T06:00:00Z --out hours      one table per analysis instant
gpuwm obs streams anchors                       the analyses usable as the background constraint
```

An hourly cycle is a window, not an instant: `hours` writes the reports of
`(t - 30 min, t + 30 min]` per instant and never moves a report's time.
`--cutoff` applies an information cutoff on the receipt time (a report
received after the instant is dropped and counted; one whose arrival was
never recorded is kept and counted latency unverified).  Streams carry a
measured latency class: METAR, buoys and motion vectors are minutes late
and feed the hourly analysis; the IGRA2 archive rebuilds once a day and
feeds the delayed replay; the occultation bucket is retrospective; MADIS
aircraft and the CDAAC feed need accounts and are reported, never fetched.
The external analysis (GDAS, IFS open data; about 7 hours behind their
cycle) is an anchor source for a weak low-pass background constraint, not
a stream of pseudo-observations.  The interface notes and measurements are
in `docs/arwen-global-observations.md`.

## Cycling

`gpuwm-global cycle` runs the forecast and the assimilation in one process:

```
gpuwm-global cycle CONFIG.toml --obs OBS.csv --outdir cycle \
    --cycles 24 --interval-s 3600 --start-utc 2026-08-31T00:00:00Z
```

The model integrates to each analysis instant (the run's start plus a
whole number of intervals), the resident state is analysed against the
observation sources at that instant with the same arithmetic
`gpuwm-global assimilate` applies to a checkpoint, the analysed state is
written as that hour's `arwen_global_analysis_step*.npz` beside its
`assimilation-report-step*.json`, and the integration continues from it
under a new conservation epoch, exactly as a restart from an assimilated
checkpoint opens one. After the last analysis the forecast runs on to
`--until-s` (the config's `duration_s` by default) writing the ordinary
hourly checkpoints, so the analysis of the last cycle is the forecast's
initial condition and the whole lineage shares one config hash.

A cycle whose gate of record fails on some variables withdraws those
variables' reports and analyses the hour again with the rest, which have
to pass on their own (`--partial-analyses`, default on: under hourly
cycling a variable's withheld fit reaches the report noise within a few
hours and ties the background, and a whole-hour carry would throw away
the other variables' improvement for a tie that is not over-fitting); a
cycle that fails on every gated variable, or fails again on the second
pass, carries the background forward unchanged, writes it as that hour's
checkpoint and records the failure in the report and the receipt; a cycle
offered nothing new (every report already in the chain) refuses with a
failure receipt, because that is a defect of the offer rather than
weather. The receipt's `cycle` record
carries every analysis with its withheld verdicts and the wall of every
phase (forecast steps, the background's identity, the analysis phases,
the checkpoint publish), and the seconds per cycled model hour.

The per-segment chain the door replaces (`run --until-s`, `assimilate`,
`run --restart` once per hour, each a process) paid the model build, the
statics, a checkpoint write and a checkpoint read every hour and rebuilt
the analysis operators for every variable; the door pays the build once,
keeps the state on the device between the two halves and names the
background by the identity its checkpoint would carry instead of writing
and reading it. Its analysis checkpoints and the forecast after them are
bit for bit the chain's (`tests/test_arwen_global_cycle.py` holds the two
to the same bytes).

## The data-assimilation door

`gpuwm-global da` is the door a fresh global analysis is made and started
from, built on the cycle above: `fresh` fetches the newest GDAS analysis
(or reads one on disk), derives the run configuration, builds the
ensemble manifest, cycles hourly through observation streams fetched and
recorded per window (`iem-asos` through the Rust `rw_asos`;
`local-tables` for tables already decoded) up to the newest observation
hour before a declared information cutoff, and hands back the analysis
checkpoint with the forecast command; `init`, `cycle`, `analyze` and
`forecast` are its legs one by one. Two filters form the increment: the
deterministic door above (`--filter successive-correction`, the default)
and the dual-resolution ensemble filter (`--filter letkf`: resident
members at their own truncation, the control analysed from its own
innovations through the ensemble covariance with the increment tapered
per total degree, the members recentred on it, RTPS the one inflation by
default). Reports are compared at their own bin instants along the
trajectory, the increment is inserted at once or through the window's
re-integration, an external analysis may hold the largest scales as a
weak low-pass constraint, and every analysis report carries the DA
scorecard as O-B and O-A distributions per stream, variable and region
with four separated assessments (engineering validity the only hard
gate), the lineage (the checkpoint chain names the filter and the streams
of every link) and the wall budget of the cycle. The page a user follows
is `ARWEN_GLOBAL_DA.md`.

### The ensemble filter

Beside the v1 door sits the dual-resolution ensemble filter,
`arwen_global.da`: N members (32 by default) at T127 resident on one
card in one process, stepping sequentially through one model, analysed by
a point-observation LETKF on the sphere (Gaspari-Cohn in kilometres and in
ln p, RTPS) that also forms the T255 control's own analysis from the
control's innovation through the ensemble covariance, the increment
tapered by degree and embedded in the control's triangle; the members are
recentred on the control analysis, every report is compared with the
state at its own time bin, and the receipt carries O-B and O-A
distributions for the ensemble mean and the control with Desroziers
ratios and four assessments (engineering validity the only hard gate).
Its contract, every decision taken while building it and its measurements
are in `docs/arwen-global-ensemble-da.md`; `python -m
arwen_global.da.osse` runs the dual-resolution twin that gates it
and its sweeps, `python -m arwen_global.da.measure` reads a card's
bytes per member and wall per member-step. The `gpuwm-global da` door that
drives it is documented where it lands.

The microwave leg measures ATMS brightness temperatures as an observation
for that filter: `gpuwm-global microwave` (also `gpuwm
global microwave`) fetches a day of NOAA-20 or NOAA-21 Sensor Data Records
from the public JPSS bucket with a manifest, decodes and thins them in Rust
(`rw_atms`), scores a clear-sky over-ocean forward operator against GDAS
analysis columns, and writes an operator entry for the channels inside the
1 K bar (channels 4 to 14 on 2026-09-01; channel 15 refused with its term
named). The entry is registered for the filter, not in its default stream
set. Notes: `docs/arwen-global-microwave-operator.md`.

## Render tapes, and the standard render path

`gpuwm-global export` writes one `wrfout_d01_<valid time>` NetCDF tape per
checkpoint on a regular lat/lon grid (by default the model's own spacing,
never coarser than 360 x 720: 384 x 768 at T255, 1536 x 3072 at T1023; `--bbox` crops
to a window). The tapes carry `MAP_PROJ = 6`, so weather fields go out
through the ordinary render door and land in the ordinary layout:

```bash
gpuwm render out/global-tapes/wrfout_d01_* \
  --products 500mb_height_winds,mslp_10m_winds,2m_temperature \
  --out out/global-png
```

Nothing about that step is global-specific, and nothing about it is a
second renderer. The layout is the shipped one,
`<out>/<run folder>/<domain>/<product>/<valid-day>/`. Maps drawn this way
carry the engine's own name and version in their source line and do not
name the model grid; `gpuwm-global render` draws the
same products with "ArWen Global", this package's version and the model
grid in its source line.

### What a tape carries for a post-processor

A reader of WRF history files asks for eight variables by name when it
derives fields of its own, and every tape carries them beside the state:

| variable | dimensions | units | content |
|---|---|---|---|
| `F` | surface | s-1 | Coriolis parameter, 2 Omega sin(latitude), at the rotation rate the model integrates with, 7.292e-5 rad/s (WRF's own constant is 7.2921e-5) |
| `E` | surface | s-1 | the cosine term, 2 Omega cos(latitude) |
| `MAPFAC_MX` | surface | none | the tape's `DX` over the distance between neighbouring columns: 1 / cos(latitude) |
| `MAPFAC_MY` | surface | none | the tape's `DY` over the distance between neighbouring rows: 1 when `--nlon` is twice `--nlat`, as it is by default |
| `LU_INDEX` | surface | none | land-use category of the nearest model column |
| `IVGTYP` | surface | none | the same category as an integer |
| `XLAND` | surface | none | 1 where the nearest model column runs as land or ice, 2 where it runs as open water |
| `W` | interface | m s-1 | the air's vertical velocity relative to the ground, less one part that is zero at the ground; see below |

"none" is an empty `units` attribute, as WRF writes it.

`P` + `PB` is the pressure at the middle height of the layer, the mean of the
layer's two interface heights, which is the height a reader of WRF files pairs
with it. The model's own layer pressure, the geometric mean of the interfaces',
lies above that height: on forty layers every height read from a tape was 2 m
low at 500 hPa and 6 m low at 250 hPa for it. The two pressures differ by
0.15 hPa and 0.3 hPa there. What is left on a map, 1 to 2 m at 500 hPa and up to
6 m at 250 hPa, is the reader's straight line between two layers.

`DX` and `DY` are both the spacing of the tape's columns at the equator, so
a derivative along a row is `MAPFAC_MX / DX` times the difference between
neighbours and a derivative along a column is `MAPFAC_MY / DY` times it. A
reader that leaves the map factors out differentiates the grid as if a
degree of longitude were as long at 80 degrees as at the equator.

The three land-use planes are picked from the nearest model column (the
nearest Gaussian latitude, then the nearest longitude) and are never a
blend of two. The categories index the land-use table the run's surface
state names, and the tape carries that table's identity in WRF's global
attributes `MMINLU`, `ISWATER`, `ISICE` and `ISURBAN` whenever the
checkpoint names it, with `ISLAKE` beside them. `ISLAKE` is -1, the value
WRF writes for a land-use field with no separate lake class. The model
folds the lake class into water, so a lake carries the water category and
no point of a tape carries the land-use set's own lake number (21 in the
MODIS set); a reader that masks lakes with `LU_INDEX == ISLAKE` finds none,
which is what the planes hold. `XLAND` is the model's own land/water rule
on the same column, so it is 2 exactly where `LU_INDEX` is the water
category, and a column at least half covered by sea ice is 1 and carries
the ice category, as in WRF. `LANDMASK` is a different field, the
bilinearly sampled land fraction at one half: on one 576 x 1152 tape of a
T383 forecast, 83392 points under sea ice are 1 in `XLAND` and water in
`LANDMASK`, and 1451 more along coasts and ice edges differ because one
field is picked and the other blended.

`W` is the air's vertical velocity relative to the ground, positive up, on
every layer interface from the ground to the model top. On a coordinate
surface that follows the terrain that velocity has three parts, and the
tape carries two of them:

- The flux through the surface: the mass flux across the hybrid interface
  divided by density and gravity. It is zero at the model top and at the
  ground. This part alone is the `W` of the regional parent frames
  (`docs/ARWEN_GLOBAL_REGIONAL_PARENT.md`), which are written as they were.
- The wind's climb along the surface: the wind on the interface (the mean
  of the two layers it separates) times the slope of the interface's
  hydrostatic height, the height the tape carries as `PHB`. At the ground
  this is the lowest layer's wind times the terrain slope, and it is all of
  `W` there.
- The rise or fall of the surface itself at a fixed place. This part is
  left out, because one checkpoint does not determine it. It is zero at
  the ground.

`tests/test_arwen_global_tape_derivation_fields.py` holds the first two to
a known answer: air turning as a solid body over a prescribed mountain
crosses no coordinate surface, and its `W` at the ground is the wind times
the slope.

One tape was measured: 576 x 1152 points, 12 h into a T383 forecast from an
analysis valid 2026-11-11 00 UTC, rows within 75 degrees of the equator.

- The climb is 0.016 m/s RMS at the ground and 0.019 to 0.030 m/s from
  there to 260 hPa. The tape's `W` is 0.033 m/s RMS between the ground and
  120 hPa; the flux alone differs from it by 0.022 m/s and correlates with
  it at 0.82. Where the terrain slope is above 0.005, `W` at the ground is
  0.054 m/s RMS and 0.54 m/s at most.
- The model's terrain is a truncated spectral series and is not level over
  the sea (46 m RMS over the tape's open-water points), so `W` at the
  ground is 0.005 m/s RMS there, not zero. Over the other points it is
  0.025 m/s.
- Against an estimate that uses neither the model nor its transform (the
  flux from a tape of the same checkpoint written before the climb was
  added, plus the wind times the slope of `PHB` differenced on the tape's
  own grid) the tape's `W` differs by 0.0012 m/s RMS between the ground and
  120 hPa, 3.7 % of it, with a correlation of 0.9993. At the ground the
  difference is 0.0012 m/s on 0.016, correlation 0.9975.
- The part left out, taken as the change in interface height between tapes
  3 h apart, is 0.0001 m/s RMS near the ground and 0.0014 m/s at 235 hPa:
  under 4 % of `W` up to 100 hPa. It is about 8 % at 30 hPa and 30 % at
  10 hPa, and at 1 hPa it is 0.007 m/s against a `W` of 0.008. Above about
  10 hPa this `W` is not the velocity relative to the ground. A change
  faster than 3 h is not in these figures.

The tape says what its `W` is three times: the variable's `description`
attribute carries it in place of WRF's "z-wind component", the global
attribute `ARWEN_VERTICAL_VELOCITY` carries the definition, and the export
receipt repeats it under `vertical_velocity`. The engine's own renderer
reads `W` as the wind relative to the ground: on a tape that carries `W`,
`gpuwm render` of engine 2.9.13 offers nine named products it reports as
missing a field on a 0.1.4 tape, among them vertical velocity at 1 and 3 km
above ground, 500 hPa omega and three lightning threats. None of the nine
has been drawn and checked on a global tape.

The export receipt lists the eight under `derivation_fields` and each
tape's table under `landuse_table`. A tape written by 0.1.4 or earlier
carries none of the eight, and its receipt has neither entry.

### Sea surface temperature

Every tape carries `SST` (K), as every WRF history file does. `SST` is the
skin temperature, `TSK`, on every point. The model has no ocean model: the
skin of its open water is the water temperature it ran with, the analysis's
sea surface held for the run or a dated series the run followed
(`--surface-series`), and an inland lake's skin is that lake's water. Over
land and under sea ice `SST` is the land or ice skin. That is what WRF's
real.exe writes there when its input carries no SST of its own, as WPS's
GFS table does not: it fills `SST` from `TSK` on every point, land and ice
included. A reader that wants open water only masks with `XLAND` (2 on open
water) or `SEAICE`, as it must on a WRF file. The export receipt states the
rule under `sea_surface_temperature`. A tape written by 0.1.7 or earlier
carries no `SST`. `tests/test_arwen_global_tape_sst.py` holds `SST` to
`TSK` and to the model's own skin.

The skin reaches the tape's regular grid the way every surface field does,
so a point at a coast or an ice edge carries a blend of its neighbours'
skins. MEASURED 2026-11-12 on the 3 h tape of
`arwen_global_gdas_t255_native_sl_si_24h` (360 x 720): `SST` equals `TSK`
bit for bit, every other variable is byte-identical to 0.1.7's tape of the
same checkpoint, and of the 139,415 points with `XLAND` 2 and `SEAICE` 0,
72 read below 271 K, 67 of them beside land (the coldest 235.3 K).

## Checkpoints and restart

A checkpoint binds the resolved config hash, the model pins, the step and
time, every spectral array, every grid-resident surface and soil array,
shape/dtype/SHA-256 per array, the whole-run maxima of every repair
mechanism, and a metadata self-hash. Persistent native scheme state lives
under its own namespace, so a resumed native run does not cold-start Noah,
radiation or Morrison at a checkpoint boundary.

`gpuwm-global run --restart CHECKPOINT` continues from it and refuses a
checkpoint whose config hash is not this configuration's. Restart is
bit-exact at a midpoint: that equality, over the complete checkpoint array
inventory including run trackers, is what the target-device qualification
battery measures.

How a checkpoint is laid on disk is the `[output]` table's. Neither of its
two settings is in the config hash or moves a byte of any array:

```toml
[output]
checkpoint_compression = "none"   # or "deflate"
snapshot_buffer = "pinned"        # or "pageable"
```

`checkpoint_compression = "none"` (the default) writes the members stored,
with `np.savez`; `"deflate"` is `np.savez_compressed`, which is how every
checkpoint was written before 0.1.8. The file is an ordinary `.npz` either
way, with the same member names, the same per-array SHA-256 and the same
`self_sha256`, so a stored checkpoint resumes a deflated lineage and the
other way round, and an earlier release reads a stored checkpoint. A stored
checkpoint is read member by member at its offset in the file and verified
on four threads; a deflated one is read as before. `snapshot_buffer =
"pinned"` copies the state off the card into one page-locked host buffer
kept for the run (the size of one checkpoint), instead of a fresh pageable
array per checkpoint; the writer keeps one write in flight and joins it
before the next copy, which is what makes one buffer safe. Both settings
apply to `run` and to `cycle`; the other commands that write a checkpoint
write it deflated, as before.

What it buys is the time the card sat idle waiting for one thread to
deflate. Measured on one RTX 5090 on 2026-11-12, the shipped
`arwen_global_gdas_t255_native_sl_si_24h` and
`arwen_global_gdas_t383_native_sl_si_24h` configs with the output interval
set to one hour, three hours from their GDAS 2026-09-01 00Z analysis
(36 steps, checkpoints at steps 0, 12, 24 and 36), 0.1.7 and this release
alternated on the same card, three samples each (the host was running
other jobs beside them):

| | T255, 0.1.7 | T255, defaults | T383, 0.1.7 | T383, defaults |
|---|---|---|---|---|
| cold start to 3 h, process wall | 154.7, 176.4, 156.4 s | 68.1, 58.8, 67.2 s | 317.1, 351.9, 318.3 s | 115.6, 107.1, 122.4 s |
| restart at 1 h to 3 h, process wall | 121.9, 118.4, 124.6 s | 60.6, 61.8, 85.4 s | 244.3, 259.8, 251.8 s | 129.2, 104.6, 112.1 s |
| waiting for the last checkpoint at the end of a run | 37.1 to 53.2 s | 4.6 to 32.9 s | 83.0 to 96.0 s | 11.9 to 26.5 s |
| `read_checkpoint` of the step-36 checkpoint, on the host | 6.6 s | 0.8 s | 18.6 s | 1.9 s |

The same configs with `checkpoint_compression = "deflate"` and
`snapshot_buffer = "pageable"` took 151.7 s (T255) and 327.9 s (T383) for
the cold start, as 0.1.7 does.

The price is disk. A stored checkpoint is its arrays' own size: 1,452.9 MB
at T255 against 626.6 to 639.8 MB deflated, 3,268.9 MB at T383 against
1,404.0 to 1,437.3 MB (2.3 times), and the step-0 checkpoint of a cold
start, which deflates far better, 596.4 MB against 48.6 MB at T255 and
1,341.9 MB against 108.0 MB at T383. A run that keeps its checkpoints adds
up: a 90-day T383 run that keeps one every six hours holds 361 of them,
about 1.18 TB stored against about 0.52 TB deflated. Such a run, or a disk
that is short, sets `checkpoint_compression = "deflate"`.

`tests/test_arwen_global_checkpoint_stored.py` holds both containers to one
record and one set of arrays, refuses a flipped byte, a truncated file and
a member whose size disagrees with its header, reads a member past 4 GiB at
its zip64 offset, and resumes a stored run from a stored and from a
deflated midpoint to the same arrays.

A terminal run receipt carries the transform controls, start and final
measurements, all gates, inherited trackers, checkpoint identities,
physics identity and a self-hash. A numerical exception after output setup
writes a self-hashed `status = "error"` receipt and then re-raises.

### The Legendre table cache

Every process that builds the transform (a run, a restarted segment, an
export) needs the Gram-solved Legendre analysis table, one small linear
solve per order. On a busy host a multi-threaded BLAS can stall on those
solves for ten seconds or more. Since 0.2.1 the first process on a
machine writes the table to `~/.gpuwm/cache/arwen-global-legendre` and
later processes read it: one file per truncation, grid, band and dtype,
54 MiB at T255 and 176 MiB at T383 in float32. The file holds exactly the
arrays a build hands to the card, so a run that reads it holds the same
bits as one that builds the table. It is used only when the grid, band,
dtype, Gaussian nodes and weights, the source of the modules involved,
numpy and its BLAS build, the machine, the CPU model and the BLAS
environment variables all match; anything else, or a damaged file, is
built as before and written again. `ARWEN_GLOBAL_LEGENDRE_CACHE` names
another folder, or `off` turns the cache off. Truncations below 127,
tables over 1 GiB, a transform split over several cards and a streaming
transform are never cached. The folder can be deleted at any time.

## Fast parts (on by default)

Seven parts of the step have a faster form that does not give the earlier
words, and a fast-numerics run takes all seven with nothing set
(`arwen_global.turbo.DEFAULT_PARTS`; `PHYSICS`, `POSITIVITY`, `SPONGE` and
`LIPSCHITZ` since 0.5.3, `SPECTRAL`, `TRACER_FIXER` and `SKIP_CHECKS` since
0.5.4). `ARWEN_GLOBAL_TURBO=0` is the one switch back: with it the run is
0.5.2's default run, byte for byte. `ARWEN_GLOBAL_TURBO_<PART>=0` takes the
earlier path of one part. A switch is on when set to `1`, off when set to
anything else, and the default when it is not set. Strict numerics
(`GPUWM_NUMERICS=strict` or `GPUWM_WRF_EXACT=1`) takes the earlier path of all
seven without being asked, and so does every adjoint door (the gradient,
`adjoint-test` and `sensitivity`) for the rest of its process, because the
derivatives are of the earlier step.

Two of them hold card memory: `SPECTRAL` its dense tables and `TRACER_FIXER`
every species' room and weight at once. A run takes them where the card holds
them with the plan the run would have without them, at the same band count and
with nothing more parked in host memory. Elsewhere the part takes its earlier
path and one console line says why; no run is refused, banded or parked for a
part nobody asked for. `ARWEN_GLOBAL_TURBO=1` asks for all seven by name,
whatever they hold, and turns on the dynamic ocean's two fast switches with
them (`docs/ARWEN_GLOBAL_DYNAMIC_OCEAN.md`).

They change no config hash. Every receipt carries a `turbo` row: the parts
asked for with `1` (and their variables), the default parts in effect,
the default parts on their earlier path, and the parts that stepped back for the card's memory. A checkpoint written by a run that
asked for a part with `1` carries a `turbo` entry in its metadata (the parts
and the variables); a default run's checkpoints have no such entry. A part
asked for with `1` is refused by name under strict numerics before the run
allocates anything, and so are the adjoint doors under one: every part
changes the forward step, so a gradient or a gradient check under one would
not be the run's. The test suite runs the earlier path unless a test asks for
a part (`tests/conftest.py`), because its pinned digests and oracle tests hold
the earlier arithmetic.

| variable | what it does |
|---|---|
| `ARWEN_GLOBAL_TURBO_PHYSICS` | the carried physics kernels in native binary32: hardware `expf`/`logf`/`powf` in place of the glibc-exact float32 routines (Grell-Freitas, new Tiedtke), the surface layer's log ratio, Noah's energy residuals and the McICA cloud generator in binary32 where they were binary64, the RTE g-point fold by warp shuffle (reached on every solver call, including the shipped 12,500- and 5,000-column radiation chunks, because the solvers cut each chunk into spans of at most 32 columns per SM so the g-point tile lands on 32 or more) |
| `ARWEN_GLOBAL_TURBO_SPECTRAL` | the Legendre contraction as one GEMM per order over the real and imaginary parts together, against whole dense tables held on the card: `(T+1)^2 x nlat` elements per layout read (0.1 GB at T255 float32, 6.4 GB at T1023), up to five layouts, which the run door adds to its price; refused on a transform split over cards by order. At T255 L40 it added 0.47 GiB of live peak, the priced tables; a T511 L40 day with every part on held 29.02 GiB live, 1.24 GiB above the model with the tables at that run's radiation chunk, so above the fitted domain the run door adds that shortfall to its price and the card decides |
| `ARWEN_GLOBAL_TURBO_TRACER_FIXER` | the semi-Lagrangian tracer mass fixer (`bermejo_conde`, `mass_proportional`, `none`) with every species in one launch per stage and the masses summed in binary64. It holds every species' room and weight at once: +0.56 GiB of live peak on the T255 L40 day (5.63 to 6.19 GiB), which the run door prices for a default run at an upper bound (0.88 GiB there) |
| `ARWEN_GLOBAL_TURBO_POSITIVITY` | the vapour hole filler and the level water readings in one kernel each; on one band, no re-analysis of the vapour when the step left none negative; the model-top pressure averaged on the card |
| `ARWEN_GLOBAL_TURBO_SPONGE` | with no physics suite, the lid absorber synthesizes and analyzes its own top levels only; the levels below keep their spectral words instead of their round trip |
| `ARWEN_GLOBAL_TURBO_LIPSCHITZ` | the trajectory fold gate's derivatives, norms and determinants in one kernel (its readings, not the forecast, move) |
| `ARWEN_GLOBAL_TURBO_SKIP_CHECKS` | the native physics bridge skips its per-call self-checks (the caller-mutation fingerprints and the value checks the suite has already made): the same forecast, and an adapter that wrote into the caller's state would no longer be refused at the call |

What each part does to a forecast, measured: the first six hours of the
T255 L40 GDAS 2026-09-01 day (`arwen_global_gdas_t255_native_sl_si_24h`)
and of the T255 dry baroclinic wave (`arwen_global_jw06_t255_sl_si`), the
part alone against the default on the same card, differences on the
0.5 degree render grid at hour 6 (RMS, largest). The `PHYSICS` row ran on a
16 GB sm_120 card, the other day rows on a 24 GB sm_89 card, the wave's on a
32 GB sm_120 card.

| part | day: surface pressure (Pa) | day: 2 m temperature (K) | wave: surface pressure (Pa) |
|---|---|---|---|
| `PHYSICS` | 0.66, 19 | 0.024, 1.4 | (no physics) |
| `SPECTRAL` | 0.68, 23 | 0.024, 1.4 | 0.32, 1.6 |
| `TRACER_FIXER` | 0.68, 27 | 0.023, 1.9 | (no tracers) |
| `POSITIVITY` | 0.71, 26 | 0.023, 1.6 | (no vapour) |
| `SPONGE` | (physics on) | (physics on) | 0.26, 1.6 |
| `LIPSCHITZ` | identical | identical | identical |
| `SKIP_CHECKS` | identical | identical | (no physics) |

Every part changes the arithmetic at rounding level, or (`PHYSICS`'s McICA
generator, seeded from the column's pressures in binary32) draws another
sample of the same cloud; the rows are what six hours of the day's
convection make of that. None moves the land or the ocean as a whole: with
all seven on, the hour-6 land means of skin temperature, 2 m temperature,
2 m humidity and convective rain differ from the default's by
+0.0006 K, +0.0002 K, +0.0002 g/kg and +0.3 %. `LIPSCHITZ` and `SKIP_CHECKS` leave the forecast's values as
they were: `LIPSCHITZ` changes the fold gate's readings at rounding level,
and `SKIP_CHECKS` removes refusals (strict numerics keeps them). `SPONGE` acts only
without a physics suite; with one, a run is the same with it on or off.

Why the four are the default, measured over two days against observations:
the T255 L40 day from the GFS analysis of 2024-05-21 00Z to 48 h, each part
and sets of parts against the earlier default on the same card, a 16 GB
sm_120 card and a 24 GB sm_89 card, scored with `gpuwm-global score` against
2,588 to 2,664 ASOS stations and the GFS analyses every 6 h. Every run that
changes the arithmetic, the same-precision parts included, moves the scores by
the same small amounts in either direction, and the four-part default sits
inside that spread: mean over the eight leads, ASOS 2 m temperature RMSE
2.4168 K against 2.4152 K for the earlier default (the same-precision parts
read 2.4172 and 2.4198), 10 m wind 2.1647 against 2.1727 m/s, sea-level
pressure 2.1638 against 2.1753 hPa; 500 hPa height against the analysis
8.181 against 8.180 m. Its land means over the two days stay within 0.014 K
(skin), 0.012 K (2 m) and 0.3 % (total precipitation) of the earlier
default's, where the earlier default on the two card types differs from
itself by 0.0075 K, 0.0065 K and 0.32 %; over Borneo and Indochina, where
`--use_fast_math` warmed the land, the means move by amounts of the same size
as the other parts' and the second card's (within 0.13 K in skin temperature). With
all four at `0` the 48 h day is byte-identical to the earlier default, every
checkpoint, and strict numerics gives the same bytes on both trees. On an
idle 16 GB sm_120 card, the first six hours three times interleaved with
`ARWEN_GLOBAL_TURBO=0`, the four took the median step from 474.7 to 484.6 ms
down to 438.3 to 443.8 ms (36.95 s against 39.93 s over steps 3 to 72, 7.5 %
less): `PHYSICS` alone takes 2.5 % off the step, `POSITIVITY` and `LIPSCHITZ`
the rest (`SPONGE` does nothing with physics on).

All seven on, on a 16 GB sm_120 card, three repetitions interleaved with the
default: the day's median step 347.6 ms against 474.9 ms with none set (30.6
s against 40.7 s over steps 3 to 72); at hour 6 the day differs by RMS
0.70 Pa (largest 24 Pa) in surface pressure and 0.024 K (largest 1.1 K) in 2 m temperature, the
wave by 0.30 Pa (largest 1.6 Pa).

`--use_fast_math` is not one of the parts. Compiled with it, Noah's
evaporation shuts down (an afternoon hour over tropical land ends 8.6 K
warmer in the skin with 276 W/m2 less latent heat), and the T255 day's land
runs warm and dry: +0.43 K in skin temperature, +0.14 K at 2 m and -10 % in
convective rain over land at hour 6, visible over Borneo and Indochina. It
bought 2 to 3 % of the step on top of `PHYSICS` (median 453.1 against 463.2
ms, same card and repetitions).

None of them turns on TF32 tensor-core contractions; that remains the
transform's own `tensor_core_contractions` setting, as before.

## Corrections (on by default)

Defects of the carried reference schemes, and of this model's own joints, that
a plain run no longer has (`arwen_global/corrections.py`). Each is switched
back by its variable set to `0`; strict numerics and the adjoint doors run
without them; the receipt's `corrections` entry says which ran.

| Variable | What a run has with it | What it moves |
|---|---|---|
| `ARWEN_GLOBAL_FIX_EDMF_AIR_DENSITY` | the SA-TKE-EDMF suites turn the surface's heat and evaporation into kinematic fluxes with the density of moist air | both reach the air 0.6 to 1.0 percent short over warm sea without it |
| `ARWEN_GLOBAL_FIX_GF_WATER` | the Grell-Freitas convection takes from the column the water its heating condensed: its rates are per unit of air and are laid on the dry part of it | the column kept 1 to 2 percent of the vapour whose heat it had been given, and its convective rain was that much short of the scheme's |
| `ARWEN_GLOBAL_FIX_ICE_LAKE_HEAT` | ice, glaciers and lakes lose the energy the air above them gains | their heat exchange, 12 percent too large at 680 hPa (Antarctic plateau), 6 percent at 820 hPa (Lake Tana) |
| `ARWEN_GLOBAL_FIX_LAND_HEAT` | the land model's sensible heat goes to the boundary-layer scheme as the flux that scheme diffuses (YSU: of potential temperature; SA-TKE-EDMF: of temperature), where WRF hands both whatever the surface wrote | the daytime air over high ground: YSU gained 0.95 of the heat Noah gave at 860 hPa, 0.91 at 765 hPa and 0.83 at 565 hPa |
| `ARWEN_GLOBAL_FIX_OFF_CENTRING` | the semi-Lagrangian step weighs the nonlinear residual at the two ends of a path as it weighs the linear terms, `off_centring_weight` and one minus it, where it used one half and one half | the drag of the off-centring on balanced flow: on solid-body rotation at 40 m/s the loss of angular momentum falls from 2.7e-4 to 9e-6 a day at 300 s, about 0.02 m/s a day at 45 degrees |
| `ARWEN_GLOBAL_FIX_PBL_WATER` | the boundary layer's water rates are those of the dry mass the column's water is counted with | 0.5 to 1.3 percent of the evaporation did not reach the column |
| `ARWEN_GLOBAL_FIX_RAIN_MASS` | the microphysics' rain, snow and graupel on the maps and into the land are the water the column lost | 1 percent (where rain forms at 6 g/kg) to 3 percent (18 g/kg) too much of each |
| `ARWEN_GLOBAL_FIX_START_PRESSURE` | the analysis's surface pressure moved onto the model's ground through the analysis's own temperature profile, where the layer between the two grounds took one temperature | surface pressure at the start up to 2.7 hPa too high, and the 500 hPa height 5 m (500 to 1000 m between the grounds) to 28 m too high, over mountains only; the experimental frame for the regional engine (`translate`) moves the parent's pressure the same way |
| `ARWEN_GLOBAL_FIX_SUN` | the Astronomical Almanac's sun and 1361 W/m2 at one astronomical unit, for WRF `radconst`'s circular orbit and 1370 W/m2 | declination by up to 1.0 degree (1 October), sunlight at the top of the air by up to 10.5 W/m2 |

## The fast profile: `ARWEN_GLOBAL_TURBO=1`

`ARWEN_GLOBAL_TURBO=1` turns on every member below, in the atmosphere and the
dynamic ocean. What a plain run already takes is on without it; the switch adds
the rest. Set to `0`, it takes the atmosphere back to the 0.5.2 default step
(every atmosphere part on its earlier path) and leaves the ocean on its own
default, so the whole run is 0.5.2's default run. A member's own variable set to
`0` does the same for that member. Strict numerics (`GPUWM_NUMERICS=strict` or
`GPUWM_WRF_EXACT=1`) refuses the switch at `1` by name, and so do the adjoint
doors. The members are listed in one place in the code,
`arwen_global/fast_profile.py` (`MEMBERS`), and a test holds that list and this
table to each other both ways.

| member | part of the model | what it turns on |
|---|---|---|
| `ARWEN_GLOBAL_TURBO_PHYSICS` | atmosphere | the carried physics kernels in native binary32 (above); a plain run's default since 0.5.3 |
| `ARWEN_GLOBAL_TURBO_SPECTRAL` | atmosphere | the Legendre contraction against whole dense tables (above; the run door prices the tables); a plain run's default since 0.5.4 where the card holds them |
| `ARWEN_GLOBAL_TURBO_TRACER_FIXER` | atmosphere | the batched semi-Lagrangian tracer mass fixer; a plain run's default since 0.5.4 where the card holds it |
| `ARWEN_GLOBAL_TURBO_POSITIVITY` | atmosphere | the vapour hole filler and water readings in one kernel each; a plain run's default since 0.5.3 |
| `ARWEN_GLOBAL_TURBO_SPONGE` | atmosphere | the dry lid absorber on its own top levels only; a plain run's default since 0.5.3 |
| `ARWEN_GLOBAL_TURBO_LIPSCHITZ` | atmosphere | the trajectory fold gate in one kernel; a plain run's default since 0.5.3 |
| `ARWEN_GLOBAL_TURBO_SKIP_CHECKS` | atmosphere | the native physics bridge without its per-call self-checks; a plain run's default since 0.5.4 |
| `GPUWM_OCEAN_FAST_CUDA` | dynamic ocean | the fused binary64 tripolar ocean and sea-ice step (a plain run's default on a tripolar grid on a card since 0.5.2) |
| `ARWEN_OCEAN_MIXED_PREC` | dynamic ocean | the fused step in mixed precision (`docs/ARWEN_GLOBAL_DYNAMIC_OCEAN.md`) |

The benchmark recipe that runs each shape plain and under the profile, and
prints a run's figures from its own receipt, is `docs/ARWEN_GLOBAL_BENCHMARKS.md`.

## Sizing

`gpuwm-global run`, `gpuwm-global go`, `gpuwm-global cycle` and
`gpuwm-global assimilate` price a global configuration itemized against free
VRAM and refuse before they allocate anything;
`gpuwm-global run-plan PLAN.json --estimate` carries the same figures as a
`gpuwm.run-plan.estimate.v1` document, which is the way to read them without
starting a run. On a published 2.7.0 and 2.8.0 the engine's `gpuwm check`
refuses a global config outright (measured, desktop, 2026-09-10 and
2026-09-29): its sizing route knows the regional tables only. `arwen_global.sizing.global_check_main` is
the itemizing entry the engine's door would call. No command reaches it
today, so `gpuwm-global doctor` prints the engine symbol it also needs,
`preflight.measured_free_vram_bytes`, as an optional note that does not move
the exit code; the row becomes a gap the day a door is wired to it.

### What the door decides, with nothing set

A bare run names no band count and no host tier, and the sizer chooses
both. It reads the card in a short-lived subprocess before a byte is
allocated, walks the band ladder from one upward, and at each count parks
the minimum number of slices of the persistent grid state in pinned host
memory, coldest first: the native physics namespace, then the surface
reservoirs, then the grid tracers. The first combination whose card
requirement fits is taken, so the cheaper relief is bought first, and the
cost order is measured on both sides: banding costs 18 to 48 percent of a
T255 step and 26 percent of a T533 step, where the tier's exposed
transfer time reads 5.9 percent of a T383 step (RTX 5090 and RTX 5070 Ti,
2026-09-06).

One pass, and it is monotone: the plan is the first candidate in that
cost-ordered enumeration whose card figure fits what the card has free,
so freeing memory can only ever buy a cheaper plan. Preferring the
cheapest plan that fits three quarters of free, and falling back to the
whole card when none does, is not monotone once the host tier is a
candidate -- just below a threshold the fallback hands back a light plan
and just above it the budget pass hands back a heavier one, so a user who
frees memory watches the model start spilling -- and swept over T255,
T383 and T533 from two to thirty-four gigabytes free that rule flipped
the parked slice count three times on one truncation. The quarter-free
share survives as a figure in the receipt and a clause at the door,
saying whether the plan leaves a second process anywhere to go. A genuine
out-of-memory prediction is the only refusal below the fitted ceiling.

The receipt's `sizer` block records all of it: the free bytes read, the
budget weighed against, the fragmentation and out-of-pool terms charged,
the predicted live peak and card requirement, what was chosen, who chose
it, and one sentence saying why. `latitude_bands` and `host_spill` in
`[memory]`, and `--latitude-bands` / `--host-spill` on all three doors,
override the choice; a named value is priced rather than searched.

**Retained Legendre bands (experimental, off by default).**
`[memory] retain_legendre_bands = true`, or `--retain-legendre-bands on`,
keeps every band's dense Legendre expansion on the card instead of
rebuilding each band in one scratch buffer at every contraction. The
GEMMs read the same values in the same shapes, so the forecast is the
same bytes and the switch is in no identity; it costs about one dense
table, (T+1)^2 x nlat elements, for each of the three resident tables
(2.55 GiB at T533 float32, by that arithmetic). The sizer prices it, and
the run keeps the bands only when the card's free memory, less the
out-of-pool reserve, covers the run's predicted peak; otherwise it runs
the shipped expansion and says so on stderr and in the receipt's
`memory` row. cupy, one card and resident tables only; numpy, streaming
and multi-card runs refuse it by name. Measured on a 32 GB sm_120 card at
T533 L40, it is not faster there: priced in, it moved the IMEX day from
one latitude band to two (5.47 s a step against 4.75 without it) and left
the semi-Lagrangian day at one band about level (2.80 against 2.77 s a
step). It is for cards with room to spare.

### What a card has to hold

The device figure is a model fitted to allocator-measured peaks, and it
says what it predicts: the maximum live bytes of the CuPy memory pool over
a whole run of the native suite, as the runner's allocator hook reads them
and the receipt records them (`device_memory.peak_used_bytes`).

**A card must hold more than the pool does**, and the door charges the
difference as two measured terms:

```
card required  =  pool live peak  x  fragmentation  +  out-of-pool
```

*Fragmentation* is the pool holding blocks it is not lending. It is
measured per allocation pattern, because the pattern is what moves it
(2026-09-06, twelve runs at T63, T255, T383 and T533 on both cards): at
the default radiation chunk a resident run holds x1.0871 to x1.1668 of
its live bytes, a banded run x1.0695 to x1.1972, a resident run with the
host tier x1.3360, and a banded run with the tier x1.0296 to x1.0748.
**The radiation chunk is part of the pattern**, and two independent pairs
put it there: the same T383 resident run reads x1.2020 at a 5,000-column
chunk against x1.1011 at the default, and T383 at eight bands with the
tier reads x1.1626 against x1.0296, because a smaller chunk takes about
1.5 GiB off the live peak while the pool still grows for the same
allocations. Each class is charged the largest of its own measured rows;
a class with no row falls back to the largest of all of them and the
receipt says it did.

*Out-of-pool* is everything on the card the pool never sees: the CUDA
primary context (measured 0.486 GiB on the RTX 5090), the module images,
and the cuBLAS and cuFFT workspaces. Ten measurements spanning a
sixteenfold grid move by a third of a gigabyte, so it is charged flat at
the largest of them, 0.7437 GiB, rather than scaled through points that do
not trend.

**The pool is held to the plan's figure.** A CuPy pool keeps every block it
has been given and asks the card for another whenever no cached block serves
a request, so on a card with room it grows into the room: the T383 day at one
band held 14.89 GiB of pool around 12.10 GiB live and took 15,624 MiB of a
16 GB card. The run now sets the pool's limit before its first device byte
(`DevicePeakTracker.hold_pool_to`) to the pool figure of the plan the door
chose, and an allocation that finds no room under it raises the limit by what
it needs and 32 MiB; the receipt's `device_memory.pool_limit` row counts the
raises. A `CUPY_GPU_MEMORY_LIMIT` set in the environment stands instead, and
the `async` and `slab` allocators are left alone. Where a held pool ends is
set by how its blocks were cut rather than by the forecast: at T383 every
raise after the first steps is the semi-Lagrangian gather's 810 MiB stack
finding no whole free block while 9.33 GiB is live, and two held days of the
same plan ended at 13,880 and 14,608 MiB of card (MEASURED 2026-11-12, RTX
5070 Ti), so the door prices a held plan at the heaviest of its runs. The
T255 semi-Lagrangian day at one band is priced the same way: its model read
11.09 GiB of card, two held days on the same card took 9,178 and 9,056 MiB
(MEASURED 2026-11-12), and the door prices it at 9,178, so a 16 GB card
with 9 to 11 GiB free runs it at one band.
`tests/test_arwen_global_pool_limit.py` holds the rules on the CPU.

Charging neither is what the door used to do, and the concrete breakage is
on record: at T533 L40 on a 32 GiB RTX 5090 it printed 24.45 GiB against
30.90 GiB free, admitted the run, and the run reached a 27.57 GiB live
peak before the allocator killed it. The check on the corrected form: for
a MEASURED T383 live peak of 16,706,958,848 B the model asks 20.35 GiB of
card, and `nvidia-smi` read 18,300 MiB against that process for the life
of the run, so the door stands above the card reading rather than under
it.

A slice in the pinned host tier is credited with more than its own bytes,
because the device copy the physics suite makes of the scheme namespace
stops existing beside the original: measured x1.675 and x1.641 at T255 and
x1.564 across a T383 pair, and the smallest of the three is what the sizer
credits.

### The calibration, and where it stops

The calibration table in `arwen_global.sizing.DEVICE_PEAK_CALIBRATION`
lists every measured run: T63, T127 and T255 at 40 and 20 levels and at
radiation chunks of 12,500 and 5,000 columns, T255 at 48 levels, a T63 day,
the T255 24 h control, and **T383 at 40 levels at both radiation chunks**,
fourteen runs over twelve distinct shapes, every one on the RTX 5090,
between 2026-09-05 and 2026-09-06. The four fitted coefficients (the step's working set per grid
point, the radiation chunk's per-column workspace, the cumulus chunk's
per-column workspace, which stops growing at the 131,072-column chunk, and
a fixed remainder) are solved from that table at import, and the estimator
carries each point's measured and modelled figure beside the prediction, in
sample (every row within 6.9 percent) and held out (every shape priced by a
refit without it, within 8.9 percent). The `--estimate` document's `basis`
states both residuals wherever it reports a peak.

The probe behind the table is ten steps with the radiation called at step 0
and again at step 6, the ledger every five steps and checkpoints at steps
0, 5 and 10 (`sizing.PROBE_RECIPE`): it reads the T255 control day's peak to
0.0003 percent, where the same ten steps with one radiation call read 18.7
percent under it (`sizing.PROBE_CALIBRATION` holds the pairs). The second
radiation call is what makes it the probe of record: it lands on a full
step working set, which is where a real forecast's peak is.

The door's margin is not a typed number. It is one plus the largest amount
the model has ever under-read a measured run by, in sample or held out,
solved at import; with the two T383 rows it reads 1.0770, and adding a measured
row moves it. Only under-reads count, because over-predicting costs a
parked slice and under-predicting costs the run.

**Above the largest measured truncation the run doors refuse.** The grid
scaling beyond it is the structure's arithmetic and not a measurement, and
it has only ever erred in the direction that admits a run the card cannot
hold. The refusal names the ceiling, the run that died, and the one thing
that lifts it: a ten-step probe of the shape at the recipe above, added to
`DEVICE_PEAK_CALIBRATION` as a row. `run-plan --estimate` still prices the
shape and carries the whole itemization; what is refused is starting a
forecast on a number nothing has weighed. Since 0.2.5 two completed-plan
rows measured on a 96 GB RTX PRO 6000 lift the refusal for exactly the
plans that ran: T799 L40 at one band and the shipped gather batch, and
T1023 L40 at one band with `[semilag] gather_batch = 1` (the shipped T1023
day sets it). A row measured at a smaller gather batch never prices a run
at a larger one, and every other shape above T383 is still refused.

The term that decides everything below that is the Legendre tables: **cubic
in truncation, and carrying no vertical levels at all**, so trimming
`[vertical]` cannot make a tables-bound configuration fit. They are packed
by order band with a lazy derivative and built one band at a time, and the
recurrence runs in float64 on the host whatever the device precision is, so
the host construction peak does not halve at `precision = "float32"` -- but
it is now small: 0.21 GiB at T533, against the 9.4 GiB the dense float64
squares needed before the packed and streamed build landed.

A configuration outside the measured domain in a way other than truncation
(another physics mode, float64, another dealias factor, a level count other
than 20, 40 or 48) is priced by the same structure and the door labels the
figure extrapolated.

## The envelope, stated plainly

### The reference suite is good for about three days

Reference-suite integrations grow their upper-level winds without bound by
day 3 to 4, until the run is refused by its own spectral CFL gate. This is
systematic rather than case-specific: it reproduced on separate
initializations and at several time steps, so it is not a time-step
choice.

The named mechanism, and it is the working explanation rather than a
closed measurement: gray radiation carries no ozone shortwave heating, so
the polar-night upper stratosphere cools without a floor, and the
resulting temperature gradient grows the jet through thermal-wind balance.
The dycore's top absorber tames waves, not the mean jet, so it does not
reach this.

What the suite carries against it is a one-sided Held-Suarez-style
relaxation above 5,000 Pa toward 195 K, default on
(`stratospheric_floor_k <= 0` disables it, for arms measuring the
unfloored sag). That
scaffold stops the cold-pocket deaths it was sized for -- the first T533
run crossed the 140 K research floor at hour 3 without it -- but it does
not reach the 50 to 200 hPa cooling that drives the thermal wind. **Treat
a reference-suite forecast beyond about three days as outside the
envelope.** The native suite is the arm under test against this, because
RRTMGP carries an ozone climatology. It carried the same floor, added
after a 384 h native arm died at hour 83.4 by a slow polar-top sag with
its winds healthy, and it no longer does by default: on the 0.1.3 tree
that death does not reproduce. The same T255 case run 240 h with the floor
off passes every gate, with its top level (about 1.2 hPa) at 189 K at its
coldest point where the floored arm holds 195 K, and the two arms are
identical through hour 144. An arm can still turn it on
(`stratospheric_floor_k = 195`); it then reaches only the levels above
5 hPa (`stratospheric_floor_pa = 500`), because at its former 50 hPa reach
it warmed analysed Antarctic vortex air (4.6 percent of the GDAS
2026-09-01 00Z points above 50 hPa are colder than 195 K) toward 195 K
within an hour. Every receipt carries the floor's bill
(`stratospheric_floor_ledger`), zero when it is off.

### The native suite is experimental, on device evidence for its default stack

The target-device qualification battery **passed on an RTX 5090** on
2026-09-01 for the five-scheme stack (RRTMGP, SFCLAY, Noah, YSU,
Morrison): every gate green, terminal checkpoints bit-exact including run
trackers across a midpoint restart, device identity bound, evidence
`self_sha256 c682dbcc73ea544af04d4892cbeea91af08dc8f7f35f1161fe2485f9c53a04fe`.
Six admission defects were found and fixed by that battery on the way in.
Grell-Freitas cumulus then joined the suite as a sixth component, because
at 25 to 52 km spacing the stack had no convection parameterization and
every convective column rained as a grid-point storm through Morrison, and
the registration went back to `device-pending`.

**The battery passed again on an RTX 5070 Ti on 2026-11-23 with
Grell-Freitas in the order**, on the shipped T255 day (CuPy 14.2.0,
gpuwm 3.0.5): both campaigns passed their receipt gates and the
midpoint-restarted day ended bit-exact with the continuous one, run
trackers included. The registration is `experimental` on that evidence,
`device_evidence_sha256
04f92257b98bc7167fc104d1565f1b5c30ff82515cecbdd48634f584b2ba1185`. It
covers the default stack, not the opt-in schemes of 0.4.0 (SA-TKE-EDMF,
the Scinocca drag, TEMPO, New Tiedtke, the aerosol). The same battery takes
evidence on your own card:

```bash
gpuwm-global native-qualify arwen_global_gdas_t255_native_sl_si_24h --outdir out/native-qualification
```

Read the registration itself rather than this paragraph, because it moves:

```bash
gpuwm-global physics-manifest
```

Named limitations that stand either way: the cumulus advective forcing
lanes are zero and convective momentum tendencies are not coupled; the
scheme reads one scalar `dx_m` rather than the per-column Gaussian
spacing; Noah land categories are configured constants until real static
fields are supplied; and native Strang half-step scheduling is not WRF's
RK3 held-tendency scheduling.

### Effective resolution: what can be said today

The instrument of record is `dynamics.spectrum`, rebuilt on
spherical-harmonic total-degree spectra with an absolute anchor in
physical units:

```text
python -m gpuwm.verify.harness run dynamics.spectrum --config CONFIG.toml \
  --checkpoints out/global/arwen_global_step*.npz
```

**The Eulerian core at dt = 50 s has been read by it at T255, and only
there.** These measurements were made on 2026-09-01 and 2026-09-02 on a
48 h native run and both arms of a 24 h A/B, at 250 and 500 hPa, before the
semi-Lagrangian core became the default on 2026-09-06. The fractions below
have not been measured with this instrument for that default. A separate
one-level comparison found that the semi-Lagrangian core retained 0.30 of
the Eulerian arm's vorticity power at wavenumbers 181-230 at T255 (0.34
after the lid fix), so the Eulerian measurements must not be quoted for it.
For the measured Eulerian runs, there is no half-variance
scale to quote: the control's spectrum never falls below half of the
observed reference inside the resolved range, so every sample returns
`unresolved`, and the gate that would divide such a scale by the
truncation wavelength (156.68 km at T255) carries no number for that
reason rather than a flattering one. What can be quoted without a
crossing is how much of the observed spectrum the core holds, globally at
250 hPa over 13 frames: 0.72 +- 0.08 of it at 500 km and 1.15 +- 0.27 at
250 km. The T533 arm produced no reading at all, because both launches
ran out of device memory before a checkpoint old enough to read, and T63
has not been re-read. Every number, its provenance and its instrument
status are in the effective-resolution document linked below. Nothing is
summarised into a single kilometre here, because no reading of record is
a single kilometre.

The readings that stood before it are **superseded** and are being
re-measured: 560 +- 23 km at T63, quoted then as 1.25x the truncation
scale, and 70 km at T533, quoted then as 1.3x the truncation scale. They
were produced by a 10-row band-FFT instrument in which an independent
audit reproduced six defects, among them a self-anchored reference (a
model with half the real atmosphere's synoptic energy read the same
effective resolution) and a grid-scale fallback returned unflagged when no
departure was found. Both quoted multiples are also against the zonal
wavelength at 45 degrees, a convention the document has retired; against
the isotropic `2 pi a / T` wavelength that document recomputes them under
(635.4 km at T63, 75.1 km at T533), 560 km reads 0.88 and 70 km reads
0.93. Those two figures are quoted as recomputed, so they are not the
table above: that table is `2 pi a / sqrt(n(n+1))` at `n = T`, which is
0.8 % shorter at T63 and 0.09 % shorter at T533, and under it the T63
reading would be 0.89 rather than 0.88.

The full account, including what does and does not rest on the retired
readings, is
[docs/arwen-global-effective-resolution.md](arwen-global-effective-resolution.md).
Quote from that document, and quote its wavelengths against the truncation
scale, never as a multiple of grid spacing.

### Scoring a run against observations

One command scores a finished run of any truncation against what was
measured, with the two operational analyses beside it:

```bash
gpuwm-global score out/global --out out/global-scorecard
```

The observations are the verification of record: ASOS/METAR stations
through `rw_asos` (2 m temperature and dewpoint, 10 m wind speed, sea-level
pressure) and IGRA2 radiosondes through `rw_igra2` (500 hPa height, 850 and
500 hPa temperature, 250 and 850 hPa vector wind), fetched and decoded by
the two Rust doors when not given. The GFS analysis (GDAS f000) and the IFS
analysis (ECMWF open data, 0 h) are fetched for every lead at one of their
cycle hours and read two ways: the model minus each analysis on the run's
grid, a distance from another model and not skill, and each analysis scored
alone against the same reports, the floor of instrument and
representativeness error the model's rows sit on. A radiosonde value every
analysis present at the lead puts beyond a gross-error bar (500 hPa height
80 m, temperature 6 K, vector wind 25 m/s) is dropped from the model's row
and named in the record. At 06Z and 18Z only the GFS analysis exists, so
there one analysis screens; at 00Z and 12Z both do. A lead whose screen
lacked an analysis its rule expects (a failed fetch) is marked degraded in
the record and printed under the scorecard, because the model's sounding
rows then rest on fewer analyses. Each analysis's own floor row is read on
soundings screened by the other analyses only, never by itself. A height
the radiosonde door stamped from the standard atmosphere is never scored as
a height.

The first case through it (MEASURED 2026-10-05, the shipped T255
semi-Lagrangian native configuration from the GDAS 2026-10-01 00Z analysis,
RTX 5070 Ti, 350 s for the forecast day, every gate green), model minus
observation, bias / rmse:

| lead | stations | T2 K | Td2 K | WS10 m/s | MSLP hPa | sondes | Z500 m | T850 K | W250 rmsve |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 h | 2,633 | -0.04 / 2.15 | -1.63 / 2.87 | +1.05 / 2.04 | +0.16 / 1.41 | 492 | -9.14 / 16.21 | -0.33 / 1.29 | 4.83 |
| 24 h | 2,635 | -0.03 / 2.14 | -1.71 / 3.29 | +0.93 / 2.10 | -0.25 / 1.99 | 531 | -10.84 / 18.31 | -0.41 / 1.48 | 5.60 |
| GFS analysis, 24 h | 3,085 | -0.31 / 1.92 | -1.49 / 2.78 | +0.48 / 1.72 | -0.93 / 2.18 | 531 | -7.25 / 13.58 | -0.23 / 0.97 | 3.51 |
| IFS analysis, 24 h | 3,220 | -0.39 / 1.57 | -0.01 / 1.95 | +0.18 / 1.67 | -0.73 / 2.47 | 531 | -1.46 / 10.89 | -0.11 / 0.73 | 2.84 |

Two of the biases the model is charged with are mostly the analysis it
starts from. On the stations both admit (about 2,365 to 2,410; the model
admits fewer, because the T255 terrain refuses 1,190 for terrain mismatch),
the GDAS analysis reads a 2 m dewpoint bias of -1.49 to -1.71 K against the
forecast's -1.69 to -1.90 K (the IFS analysis -0.01 to -0.13 K on its own
station set), and two thirds of the low 500 hPa height (-6.7 to -7.3 m at
00Z and 12Z, against -1.2 to -1.5 m for the IFS). On the same intersected
stations about two thirds of the 10 m wind excess is inherited (+0.39 to
+0.83 m/s in the GDAS analysis against +0.59 to +1.13 m/s in the forecast). Against the GFS analysis on the
run's grid the 500 hPa height rmse grows from 5.3 m at 6 h to 10.4 m at
24 h, anomaly correlation 0.995 at 24 h. One case is one case: the
multi-cycle scorecard is this command run over many cycles.

### What is not claimed

Operational forecast skill. Correct execution on a GPU without a
target-device qualification receipt (code verification, not a comparison
with observations). Direct reuse of unadapted regional Arwen physics wrappers. A
complete energy and angular-momentum conserving hybrid vertical scheme.
The T533 grade of the two cores (the semi-Lagrangian T533 day was not
run in the window; the T533 default follows the two graded truncations,
the two-cores section says so). A fully implicit
three-dimensional primitive-equation solver. Conservation without the explicitly measured
repair mechanisms. An admitted global-to-regional forcing path.
Replacement of regional nonhydrostatic Arwen.

The wall clocks on this page are one forecast day under the shipped
40-level configuration, each with its card, its tenants and its date;
none is a throughput claim for another card.

## Where to go next

- [ARWEN_GLOBAL_QUICKSTART.md](ARWEN_GLOBAL_QUICKSTART.md) -- the
  README's quick start one step at a time, from nothing to rendered global
  maps, plus a no-card rehearsal.
- [ARWEN_GLOBAL_FULL.md](ARWEN_GLOBAL_FULL.md) -- dynamics, hybrid
  coordinate, reference physics, water repair, receipts, non-claims.
- [ARWEN_GLOBAL_LEVEL5.md](ARWEN_GLOBAL_LEVEL5.md) -- the native adapter,
  its transaction and persistence contracts, and the regional parent
  bridge.
- [ARWEN_GLOBAL_CLIENT.md](ARWEN_GLOBAL_CLIENT.md) -- driving this model
  from a program: the versioned documents `run-plan` and `sources` answer,
  the plan envelope, the durable run files a client reattaches to, and what
  the engine offers that this package does not.
- [docs/arwen-global-effective-resolution.md](arwen-global-effective-resolution.md)
  -- the spectral instrument, its calibration and its refusals.
- [DATA.md](https://github.com/FahrenheitResearch/arwen/blob/main/docs/public/DATA.md) -- what GDAS is, and what the regional route still
  refuses.
