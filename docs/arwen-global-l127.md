# 127 levels to an 80 km lid (experimental, opt-in)

`[vertical] coordinate = "gfs_l127"` runs ArWen Global on NOAA's GFS 127-layer hybrid sigma-pressure grid
(GFSv16 and GFSv17), with its top interface at 0.999 Pa, about 80 km. It is **off by default** and
**experimental**: the default forecast keeps its 40 levels to a 1 hPa lid and is byte-identical with or without
this code (measured below), and no forecast skill is claimed.

## Turning it on

Three shipped days carry it and resolve by bare name:

```bash
gpuwm-global run arwen_global_gdas_t255_l127_24h --outdir out/t255-l127
gpuwm-global run arwen_global_gdas_t255_l127_tempo_edmf_24h --outdir out/t255-l127-tempo-edmf
gpuwm-global run arwen_global_gdas_t383_l127_24h --outdir out/t383-l127
```

(`gpuwm-global go NAME` runs the same day with its statics and pictures.) Each is the shipped day of the same
truncation and physics with three tables changed:

```toml
[vertical]
coordinate = "gfs_l127"

[initial]
analysis_mapping = "gdas-mesosphere"

[sponge]
absorber_ramp = "log_pressure"
base_pa = 30.0
```

- **The grid is data.** The coefficients are a row of the package's level table,
  `src/arwen_global/data/vertical-levels/gfs-l127.json`, read as written by `HybridCoordinate.from_table`.
  `vertical.VERTICAL_LEVEL_TABLES` names the rows; a new level set is a file and a row, not code. The level
  count and the top come with the table: a config that restates `nlev` or `p_top_pa` at another value is
  refused.
- **Where the coefficients come from.** NOAA's `global_hyblev.l128.txt`, the global workflow's fix file
  (`https://noaa-nws-global-pds.s3.amazonaws.com/fix/am/20220805/global_hyblev.l128.txt`, sha256
  `abdcdfc7e8e8e322def5e56d51bbea661451c7335fa8bde147eebda9f7cd9ec2`), US government data. The file lists 128
  interfaces from the ground up; the table holds them top first. Cross-check: the `ak` and `bk` global
  attributes of the GDAS 2026-11-20 00Z native analysis (`gdas.t00z.atmanl.nc`, read by range requests) carry
  the same 128 interfaces, A within 0.0005 Pa and B within 5e-9 (float32).
- **The grid.** 127 layers; the top 40 are pure pressure; the first full level is 10.4 m above a 1013.25 hPa
  surface (bottom layer 2.5 hPa); 35 full levels sit above 50 hPa and 12 above 1 hPa; the top full level is
  at 1.27 Pa.
- **The start reaches the lid.** `analysis_mapping = "gdas-mesosphere"` is the `gdas-global` mapping with
  GDAS's 0.01, 0.02, 0.04, 0.07, 0.1, 0.2, 0.4 and 0.7 hPa levels added (temperature, winds, humidity and
  height are all in the GDAS file there). With `gdas-global` every level above 1 hPa would start from the
  standard-atmosphere continuation of the 1 hPa temperature and the 1 hPa winds. The `gdas-global` row is
  untouched.

## What the three days measured

All on gpuwm 3.0.8, from GDAS 2026-11-20 00Z, 24 h (288 steps of 300 s), each through `gpuwm-global run` on a
32 GB sm_120 card to itself. Step time is the receipt's mean wall time per step; live is the pool's peak in use;
card is the peak the driver reported for the process. Each plan is the one the run door chooses for the day on
that card (30.90 GiB free).

| Day | Status | Plan | Step | Per forecast hour | Pool live / held | Card | Dry mass / total water drift (24 h) | Tripwires |
|---|---|---|---|---|---|---|---|---|
| `arwen_global_gdas_t255_l127_24h` | pass, every gate | one band, nothing parked | 1.492 s | 17.9 s | 16.59 / 20.02 GB | 20,780 MiB | 1.6e-7 / 5.2e-9 | none |
| `arwen_global_gdas_t255_l127_tempo_edmf_24h` | pass, every gate | one band, nothing parked | 3.156 s | 37.9 s | 22.47 / 25.93 GB | 26,032 MiB | 3.9e-7 / 1.8e-9 | none with the wire as fixed (one before it, below) |
| `arwen_global_gdas_t383_l127_24h` | pass, every gate | four bands, physics, surface and tracers in the host tier | 4.081 s | 49.0 s | 22.33 / 30.70 GB | 30,986 MiB | 8.3e-7 / 5.2e-10 | none |

**T383 with `tempo_edmf` does not fit one 32 GB card, and the door refuses it there** (the T255 `tempo_edmf` day
at truncation 383, `dx_m = 34750`, shipped as `arwen_global_gdas_t383_l127_tempo_edmf_24h`). Measured twice at the door's old plan, eight bands with the
host tier, priced at 25.83 GiB of card:

- With TEMPO's column work area handed back after each call, the run ran out of card after step 12. The card refused
  3,949,448,576 bytes (the area at 127 levels: 39,136 columns of 100,916 bytes, the same at every band count) with
  2.76 GiB free, while the pool held 27.35 GiB and only 15.30 GiB of it was in use. Every band's call asked for the
  area whole again, and the pool had split the space it left.
- On a banded run the area is now held once per run, as the engine holds it, and that failure is gone (held over
  live 1.114 against 1.216). The run then got to step 49 and ran out on plain size: 28,951,866,368 bytes live,
  the pool at 30.04 GiB, and 62 MiB free when it asked for 321 MiB.

So the shape needs at least 34,462,790,656 bytes (32.10 GiB) of card. The door carries that as a measured floor
(`sizing.NAMED_SUITE_CARD_FLOORS`) for `tempo_edmf` at T383 and up with 127 levels and up: on a 32 GB card it
refuses the shape with that number, and on a card with the room it plans it. A larger card was not run.

The same 40-level days, for what the extra levels cost (same card, same start):

| 40-level day | Engine | Plan | Step | Live | Card |
|---|---|---|---|---|---|
| T255 L40 default, 24 h | gpuwm 3.0.7, before the 0.5.0 absorber | one band, nothing parked | 0.506 s | 6.05 GB | 7,748 MiB |
| T255 L40 `tempo_edmf`, 24 h | gpuwm 3.0.7, before the 0.5.0 absorber | one band, nothing parked | 1.130 s | 15.18 GB | 17,964 MiB |
| T533 L40 default, 24 h | gpuwm 3.0.8 | one band, physics, surface and tracers in the host tier | 2.824 s | 23.24 GB | 29,136 MiB |

The one-band 40- and 127-level rows were measured on different engine releases, so their ratio is not a like
for like. The like for like is one 6 h T255 default run of each on gpuwm 3.0.7, the same card leased whole, both
at eight latitude bands with the host tier: **40 levels 3.132 s a step, 3.64 GB live, 5,706 MiB of card; 127
levels 3.460 s a step, 9.52 GB live, 15,238 MiB of card.** At eight bands the step is mostly the bands' own
overhead, so 3.2 times the levels cost 1.10 times the step and 2.7 times the card.

**Not run on a card.** The T574 (863 x 1726, `dx_m = 23200`) 127-level `tempo_edmf` day ships as
`arwen_global_gdas_t574_l127_tempo_edmf_24h`, a configuration row. The run door sizes it at one band at 129.80 GiB
of card (103.71 GiB live, extrapolated past its measured rows) and the T383 `tempo_edmf` day at 62.62 GiB; it
refuses both on a 32 GB card and plans both at one band on a card with about 180 GB free. Neither has run on a
card for this release.

## At the lid: against the GDAS analysis

The model's checkpoints read at standard pressures against the GDAS 0.25 degree f000 analyses regridded
bilinearly onto the model's Gaussian grid, global, cos-latitude weights. RMSE at +24 h; persistence is the start
held for 24 h (on the T383 grid; the T255 grid's figures are within 0.01).

| Day | Wind, m/s: 0.1 / 0.4 / 1 / 2 / 5 / 10 / 50 hPa | Temperature, K: 0.4 / 1 / 2 / 5 / 10 / 50 hPa |
|---|---|---|
| T383 default | 13.46 / 6.52 / **4.72 / 3.61 / 2.78 / 2.13 / 2.01** | 3.44 / **2.78 / 2.53 / 1.49 / 1.15 / 1.02** |
| T255 default | 13.40 / 6.51 / 4.69 / 3.59 / 2.74 / 2.10 / 1.98 | 3.41 / 2.72 / 2.48 / 1.47 / 1.14 / 1.00 |
| T255 `tempo_edmf` | 14.28 / 7.39 / 4.84 / 3.66 / 2.72 / 2.09 / 1.95 | 3.39 / 2.81 / 2.56 / 1.49 / 1.13 / 0.99 |
| persistence | 11.75 / 7.95 / 6.21 / 6.26 / 6.02 / 4.98 / 4.71 | 3.08 / 3.23 / 2.88 / 2.45 / 2.23 / 1.96 |

- **From 0.4 to 50 hPa every day beats persistence on wind, and from 1 to 50 hPa on temperature.** At 0.4 hPa
  temperature is worse than persistence (3.44 against 3.08 K at T383).
- **Inside the absorber (above 0.3 hPa) the eddies are still damped.** At +6 h the model beats persistence there
  (T383 wind at 0.1 hPa 13.74 against 15.13); by +24 h it does not (13.46 against 11.75), and the 0.2 hPa wind
  reads 10.11 against 8.15.
- **The troposphere** at +24 h, T383 default: wind 3.14 / 2.37 / 2.13 m/s at 250 / 500 / 850 hPa (persistence
  11.02 / 7.05 / 4.53), temperature 0.84 / 0.66 / 1.24 K, height 10.01 / 6.94 / 6.01 gpm.
- **The top level** (1.27 Pa) cools 0.55 K in the global mean over the T383 day (0.61 K at T255, 1.70 K with
  `tempo_edmf`), most over the north polar cap (-3.99 K north of 60N at T383, -5.32 K with `tempo_edmf`); its
  wind slows by 7.0 m/s (6.7 with `tempo_edmf`). It does not run away: the package's RRTMGP takes the column to
  the 1.005 Pa gas-table floor, above which nothing is left unradiated, and the top winds slow rather than grow.
- **The maps** (the engine's Rust renderer, +24 h against the analysis, T383 default and T255 `tempo_edmf`):
  at 1 hPa the model keeps the analysis's planetary waves, with the jet across the North Atlantic and Eurasia
  and the two calm spots at high northern latitudes (over northern Canada and over the Arctic north of Russia)
  where the analysis has them; the North Pacific jet near the date line is weaker than the analysis's. The 1 hPa temperature has the analysis's pattern, the cold
  pool over Greenland and the Arctic and the warm Antarctic, with the model's Greenland core a little warmer.
  At 0.1 hPa, inside the absorber, the model's wind is a zonal band: the analysis's North Atlantic and European
  maxima are gone, and north of about 70N the model is calm where the analysis has 20 to 35 m/s. Both suites
  look the same at 1 hPa. Short streaks of grid-scale waves over Eurasia show at 1 hPa in the model and in the
  analysis.

## The tripwire on the `tempo_edmf` day

With the wire as it was before 0.5.0's fix, one warning fired on the T255 `tempo_edmf` day and none on the two
default days: `spectral_top_decile_growth` at step 80 (+6.7 h), 2.21 against its 2.1 line, at model level 10
counted from the top (0.63 hPa, two levels below the absorber's 0.3 hPa base, where the absorber does nothing).
The same warning, at the same step and level (2.19), fired on a 180 GB sm_100 card. With the wire as fixed, it does
not fire on this day.

**What grew.** The spectral state of the top 24 levels was written every 5 steps of the day (gpuwm 3.0.8, a 32 GB
sm_120 card, GDAS 2026-11-20 00Z):

- **Rotational wind at the truncation end of the spectrum.** Level 10's top-decile band (degrees 230 to 255) went
  from 1.04e-2 to 2.01e-2 m2/s2 between steps 70 and 75 and was 2.20e-2 at step 80. By degree: 230-239 grew 1.8
  times, 240-255 2.3 times, 201-229 1.4 times; 151-200 stayed flat and nothing below degree 150 moved. The
  divergent share of the band fell from 0.35 to 0.16. Half the band's energy sat at zonal orders below 32:
  streaks short north to south and long east to west.
- **Over the Tibetan Plateau and the eastern Himalaya.** The six largest 10 x 10 degree boxes of band-passed
  vorticity at levels 9 to 11, at every sample from step 60 to 90, lie in 18-48N, 80-110E, at 8 to 13 times the
  global rms; band-passed theta peaks there too. The map (the engine's Rust renderer, level 10, step 80 against
  step 70 on one scale) shows one train of short streaks over the eastern Himalaya and Tibet and nothing like it
  anywhere else. It is a terrain-locked train of near-truncation waves, the class the wire's breakage names, at
  a small amplitude: band-passed wind of about 0.2 m/s.
- **It passes and decays.** The burst moved down one level per sample (level 9 at step 70, 10 at 80, 11 at 90),
  and each level fell back at the next sample. Level 10's band was 1.59e-2 at step 100, 1.16e-2 at 160 and
  8.47e-3 at 280, below its 1.03e-2 at step 5; levels 8 and 9 peaked at steps 90 to 110 and were back to half
  that by the end. By step 150 Tibet no longer stood out.

**Neither damping clears it, because the wire read the wrong thing.** A scale-selective top diffusion (below),
based at 10 hPa with 72 s at the truncation at the lid, drained the band at 0.1 to 1 hPa three to five times
harder: level 10's band at step 80 was 6.93e-3 against 2.20e-2, with nothing below degree 200 touched and the
troposphere's band the same. The warning still fired, harder: 2.44 at level 9 at step 70 and 2.27 at level 10 at
step 80. A band's ratio to its own trailing mean reads how bursty the band's source is (here mountain waves
arriving from below), and any damping scales the burst and its background alike. The eddy absorber is a damping
of the same kind, and reaching 0.63 hPa would need its base near 1 hPa or lower, which on the T255 default day
gave 6.08 m/s and 3.94 K at 1 hPa against 4.69 m/s and 2.72 K from 0.3 hPa (above).

**The wire as fixed** (0.5.0, every run): it trips when one level holds its ratio over 2.1 on two successive
samples, and the smaller of the two is the value it reports. A pile-up is growth a level holds; a burst passing
through a level is not. The largest ratio any level held over two successive samples: 1.77 on this day (1.92 with
the band drained), 1.64 on the T255 L127 default day, 1.43 and 1.31 on the T255 40-level default and
`tempo_edmf` days. A level whose band keeps growing still trips, one sample (here 50 minutes) after its onset.

**The top diffusion, opt-in.** `[diffusion] top_base_pa`, `top_order` and
`top_e_folding_time_s_at_truncation` (all three or none) add a third term of the drain's own form,
exp(-(dt / tau) w_k (n(n+1)/N(N+1))^order), on every levelled field, where w_k is the absorber's ln p cos^2 ramp
from the base (0) to the lid (1). It is off on every shipped day. On the T255 L127 `tempo_edmf` day (10 hPa, order
16, 72 s) the +24 h RMSE against the GDAS analysis moved by at most 0.02 at every pressure read:

| | Wind, m/s: 0.4 / 1 / 2 / 5 / 10 / 50 hPa | Temperature, K: 0.4 / 1 / 2 / 5 / 10 / 50 hPa | Height 250 / 500 / 850 hPa, gpm | Wind 250 / 500 / 850 hPa, m/s |
|---|---|---|---|---|
| shipped day | 7.39 / 4.84 / 3.66 / 2.72 / 2.09 / 1.95 | 3.39 / 2.81 / 2.56 / 1.49 / 1.13 / 0.99 | 11.60 / 6.71 / 6.17 | 3.19 / 2.26 / 1.89 |
| with the top diffusion | 7.41 / 4.84 / 3.66 / 2.72 / 2.09 / 1.95 | 3.39 / 2.80 / 2.56 / 1.49 / 1.13 / 0.99 | 11.60 / 6.71 / 6.17 | 3.19 / 2.25 / 1.89 |
| persistence | 7.94 / 6.21 / 6.26 / 6.02 / 4.98 / 4.71 | 3.08 / 3.23 / 2.87 / 2.44 / 2.23 / 1.96 | 84.21 / 59.53 / 39.85 | 11.02 / 7.04 / 4.53 |

## What 127 levels needed

| Piece | At 127 levels |
|---|---|
| Level cap | The fixed `nlev <= 114` was RRTMGP's 128-layer column less the 14 log-spaced layers a 100 Pa lid takes above the model. It is now that rule: a count past 114 must fit with its top's above-lid layers. The 0.999 Pa top is under the 1.005 Pa gas-table floor, so it takes none: 127 layers. |
| Radiation top | The package's RRTMGP closes the column above the lid (a 1 hPa lid takes 14 log-spaced layers to the floor, since 0.1.3). At the GFS lid the model's own top layer starts at the floor: no air above it is left unradiated. The open long-wave top the 127-level hex run found (engine `rrtmgp.py`, fixed in gpuwm 3.0.8) is not this package's radiation. |
| Semi-Lagrangian and semi-implicit core | No fixed level count anywhere: the vertical-mode operator is built and diagonalised at the run's count, the vertical stencil is the run's. |
| Sponge | The eddy absorber relaxes each ring's wind toward its zonal mean, 15 minutes at the lid. The 0.4.0 ramp, linear in pressure from 50 hPa, put 90 % of the lid rate on every ring above about 10 hPa under this lid and erased the stratosphere's planetary waves (T255, +24 h: wind RMSE 11.3 to 13.0 m/s at 1 to 10 hPa against persistence's 5.0 to 6.3). 0.5.0 ramps it in ln p by default from 5 hPa, measured under the 1 hPa lid; the 127-level days start it at 0.3 hPa (`base_pa = 30.0`). On the T255 default day a 1 hPa base gave 6.08 m/s and 3.94 K at 1 hPa, against 4.69 m/s and 2.72 K from 0.3 hPa. The zonal-mean drag (5 hPa, 5 days at the lid) keeps its default. |
| Physics workspaces | Every member of both suites runs at 127: YSU and the KIM drag hold 128, Morrison 256, Grell-Freitas and TEMPO compile at the run's count, SA-TKE-EDMF, SAS and NSCV size their workspaces from it, the GSL drag holds 128. |
| Memory | The run door prices the three days from measured 127-level rows (`sizing.COMPLETED_PLAN_PEAKS`) and chooses bands and the host tier from them: one band at T255 and four bands with the host tier at T383 on a 32 GB card. |

## The default forecast is unchanged

With the mode off, this code changes no byte of the default forecast. Measured on gpuwm 3.0.8 against the
0.5.0 code without it, from GDAS 2026-11-20 00Z on a 24 GB sm_89 card, the two in separate processes, every
checkpoint array and every tape variable compared: the default T127 24 h day, 1,133 arrays (3,065,471,544
bytes) and 544 tape variables (5,716,397,043 bytes), **0 bytes differ**; the default T255 day cut to 6 h, 317
arrays (3,513,987,244 bytes) and 172 tape variables (1,895,788,881 bytes), **0 bytes differ**. The config
hashes are equal on each pair.

## What refuses at 127 levels, and why

- **The `tempo_edmf` adjoint** (`ad._state.check_supported`, `Unsupported`): its TEMPO derivative is compiled at
  `TEMPO_NZ_MAX = 45` and its GSL drag derivative at `TD_KMAX = 64`, and the drag kernels return without
  writing for a deeper column, so a gradient would be silently wrong. The suite's gradient door was already
  refused at every level count; this also closes `adjoint-test` on it. The forward suite runs.
- The default adjoint suite (New Tiedtke, Scinocca) is not refused by level count: its derivative kernels hold
  128 levels or more. It was not run at 127 levels.
