# The adjoint (experimental)

`arwen_global.ad` computes gradients of the full-physics step: the adjoint
of a window of N model steps, from the window's outputs back to its start
state. It is experimental. A forecast never loads it, and nothing in it
changes a forecast, including a forecast continued on a model the adjoint
has just run on (check G1 below).

**The whole-model gradient: one step is open (experimental); what is not
ready is refused by name and planned for a later release.** `gpuwm-global sensitivity`,
`arwen_global.ad.sensitivity` and `Adjoint.gradient` run a one-step window. A
longer window, or a cotangent on cloud water or rain (`atm_qc`, `atm_qr`),
stops at once (exit 2 at the command line) and prints why.

**What the window fixes changed** (branch `fix/050-adjoint-window`, 27 Nov 2026):

- **A radiation call's capture no longer outlives it.** The engine keeps a dict
  keyed on the RRTMGP kernel handles it launched (`core/rrtmgp.py`, the RTE
  kernels' local frame), and the handle the adjoint gave it held that call's
  whole capture of launch arguments. On the T127 L40 real start every
  radiation call kept 22.5 GB of host memory for the life of the process (the
  resident size went 5.5, 28.0, 50.6 GiB over two calls), and the 6 h window was
  killed at 84 GB. The handle now hashes as the kernel it wraps and drops the
  capture when the call ends.
- **Checkpoints are made on a forward-only tape:** the values are the
  recording tape's, but no reverse rule, snapshot or kernel capture is kept,
  since those segments are recorded again before they are reversed. The
  gradient is unchanged (T42, one and two steps with a radiation call in the
  window: checkpointed = stored, 0 bytes).
- **Card memory.** Noah's derivative raised the CUDA per-thread stack to 32 KB
  once and left it raised; the driver keeps that stack for every resident
  thread, outside CuPy's pool (a T42 process with its pool capped at 6.5 GB
  held 11.4 GB of a 24 GB sm_89 card; now 8.5 GB). The radiation reverse holds one
  column chunk, and of it one RTE tile's arguments, at a time. `adjoint-test`'s
  G2 keeps its captured kernel inputs in host memory and forms its dot
  products without float64 copies: on the T42 case it now finishes in a 6.5 GB
  pool (it needed more than 6.5 GB on a 24 GB sm_89 card before; at T127 its inputs
  alone took 24 GB of a 32 GB card).
- **`GPUWM_GLOBAL_AD_SPILL_DIR`**: set to a folder, the window's checkpoints and
  each radiation call's capture are written there instead of host memory and
  read back when needed, for machines with less host memory than a T127
  radiation call's capture beside the model. Same gradient bytes (T42, two
  steps with radiation); host peak 6.3 GB -> 2.8 GB there; the folder is left
  empty.
- **Morrison `process_levels` runs its derivative in float64 for a float32
  request**, as the surface layer's does. In a cell with almost no rain the
  rain slope's derivative is enormous (d lambda / d qr = -lambda / (3 qr)) and the
  terms built on powers of the slope leave float32's range for a rain change
  large against the cell's own rain. On the T127 real start G2's float32 dot
  test was NaN: its direction moves rain by 1.2e-4 kg/kg everywhere, and two
  cells near the surface (254 and 258 K, rain about 1e-14 kg/kg) went non-finite
  from the rain change alone. With a direction of each cell's own size, and in
  the float32 adjoint with random output weights, no cell did. In float64 the
  dot test holds (float32 row 9.5e-8, float64 2.3e-14); it costs 0.33 s against
  0.23 s a call at T127 L40 on a 24 GB sm_89 card and 0.4 GiB more of the card pool.
- **The KIM orographic drag's derivative forms its layer differences exactly,
  and runs in float64 for a float32 request.** Where a level saturates, the
  drag's derivative is ill-conditioned in that layer's temperatures, through the
  Richardson number's static stability g/cp + dVTJ/dz: in one column of the T127
  real start (GDAS 2026-11-08) its 60-digit condition number with respect to the
  two temperatures is 1.7e5. The derivative differenced virtual temperatures
  rounded at their full 280 K, which left its float64 tangent-linear 7.5e-12 and
  adjoint 4.9e-12 from a 60-digit reference of the same formulas, and G2's two
  float64 sides 8.7e-12 apart against a rounding floor of 6.2e-15 (sm_120; 3.5e-12
  on sm_89). It now forms VTJ(k+1) - VTJ(k) as (t2 - t1) + fv (t2 q2 - t1 q1) and
  the virtual potential temperature difference as dVTJ / ex2 + VTJ1 (ex1 - ex2) /
  (ex1 ex2), the same values in exact arithmetic: that column's derivative is now
  within 1e-12 of the reference in both directions (kernel tests on the captured
  column, `tests/data/gwdo_t127_column.json`), and G2's float64 row on the T127
  start is 4.5e-14. In float32 the same condition leaves eps32 x 1.7e5 = 2e-2 in
  that column (G2's float32 row missed by 4.9e-3 on sm_120, and the float32
  adjoint's value there differed between sm_120 and sm_89), so a float32 request
  carries this derivative in float64, as it does the surface layer's and
  Morrison's: its float32 row is now 3.0e-8. The forecast's own drag kernel is not
  touched.
- **YSU's derivative and Morrison `finalize_levels`' run in float64 for a
  float32 request**, as the surface layer's and Morrison `process_levels`' do.
  On sm_89, G2 on the T127 real start (GDAS 2026-11-08) missed two float32 rows
  that held on sm_120: YSU by 6.6e-5 against its rounding floor of 3.3e-5, and
  `finalize_levels` by 1.4e-3 against 2.2e-4. In both the float64 pair agrees
  (5e-15 and 3.6e-16). YSU's float32 tangent-linear was 9.5 % from the float64
  one in G2's dot product, and its float32 adjoint 9.5 % too; in one column its
  tangent-linear's share had the wrong sign. In `finalize_levels` two of the
  2.9 million cells carry 90 % of the miss: at 183 hPa, with 4.6e-10 kg/kg of
  ice and 2e-14 kg/kg of snow, the float32 tangent-linear gave no ice or snow
  response (snow effective radius 0 against -5.4e12) where the float64
  tangent-linear and the float32 adjoint both have one. With the float64 carry
  both rows hold on sm_89 (YSU 4.4e-8, `finalize_levels` 3.6e-8; kernel tests
  on the captured columns and cells, `tests/data/ysu_t127_columns.json` and
  `tests/data/morrison_finalize_t127_cells.json`). The forecast's own kernels
  are not touched.
- `gpuwm-global sensitivity` takes `--precision float32` (default float64).

**What changed in this release's earlier fixes** (branch `fix/050-adjoint-usable`, 26 Nov 2026):

- **The New Tiedtke reverse is fixed.** Its six output gradients were seeded one
  level off: post_run is a 1-based stage handed the whole (nz + 2)-row workspace
  allocation, the adapter copies the tendencies out of rows 1 to nz, and the
  seeds went to rows 0 to nz - 1 (the top level's was lost); exner's gradient was
  read at the same wrong row. This was the fault behind the wrong cloud-water and
  rain derivatives with respect to the wind. New Tiedtke alone, at the inputs it
  had in the first physics half of the shipped T42 case, against finite
  differences of the same call:

  | Input into output | FD/AD before (24 GB sm_89 card), sizes 1, 0.3, 0.1, 0.03 | FD/AD after (16 GB sm_120 card) |
  |---|---|---|
  | omega into cloud water | 3.63, 3.66, 3.62, 3.58 | 0.999, 0.945, 0.957 (1 to 0.1) |
  | omega into vapour | 0.380, 0.386, 0.376, 0.382 | 1.0000, 0.9852, 0.9790, 0.9634 |
  | vapour into vapour | 0.995, 0.989, 0.991, 0.991 | 1.0015, 1.0003, 0.9990, 0.9988 |
  | vapour into cloud water | wrong sign (-0.04 to -0.23) | 0.12 to 0.96, scattered: convection's trigger |

- **The window is checkpointed** (below, "What is differentiated, and how"): card
  memory is one segment's tape whatever the window's length, and the gradient
  is the stored window's byte for byte (T42: 1 and 2 steps, every field, on a
  24 GB sm_89 card and a 16 GB sm_120 card).
- **The radiation capture holds its kernel arguments in host memory as each
  launch finishes** and brings them back to the card one column chunk at a time
  in the reverse: on the T42 case the card memory pool's peak over a six-step
  window that calls radiation fell from 4.7 to 4.8 GiB to 3.1 GiB (16 GB sm_120 card),
  with the same gradient bytes, and the same with the radiation in chunks of
  8,192 or 2,048 columns.
- **Float64 derivative kernels are finite on real starts** (the positivity-borrow
  fix of 7b7c177) and are the door's default.

**Cloud water and rain stay refused.** With the New Tiedtke fix, their
derivative with respect to the wind is the engine's, but only for very small
changes. On the shipped T42 case, one step, a large-scale cloud-water response
(16 GB sm_120 card):
- divergence direction: adjoint -298.0, FD/AD 0.001, 0.41, 1.13, 1.03, 0.94 at
  sizes 0.1 to 1e-3 (before the fix: adjoint -91 against +134, +46, -83, -65);
- vorticity direction: adjoint 916.7, FD/AD 0.43, 0.36, -0.56, -0.50, 0.95
  (before: 2098 against 248 to 1138).

By segment, the dynamics agrees (vorticity into cloud water 1.08 to 0.91 at sizes
1 to 1e-3); both physics halves reach the adjoint only at the smallest sizes.
Scheme by scheme, YSU's response of cloud water to the wind is steep and narrow
(FD/AD 0.0005, 0.016, 0.034, 0.058, 0.26, 0.66, 0.94 at sizes 1 to 1e-3): its
low-shear branch. That is the engine's response, and the derivative is right for
wind changes of about 0.1 m/s and less. A sensitivity of cloud water or rain to
the wind is therefore a statement about a very small neighbourhood of the start,
and `adjoint-test` still classes cloud water `fail` against the first-order rule
(large-scale response, FD/AD 1.063, 1.078, 0.975, 1.015, 1.011, 1.052 at sizes 1 to
3e-3). They open when that holds on a real analysis; planned for a later release.

**Windows of more than one step stay refused** (planned for a later release). They now
run at the working shape: T127 L40 from GDAS 2026-11-08 00Z (12 steps in), 6 h
(72 steps), float32 derivative kernels, on a 16 GB sm_120 card with 30 GB of
host memory and the copies in files: 2,806 s (2,375 s reverse), card pool peak
11.2 GiB, host peak 6.3 GiB, and the forward the adjoint records equals the
engine's own 72-step forecast byte for byte (22 outputs). But its gradient is
not finite, both for a large-scale response on every output and for the
large-scale surface response `sensitivity` takes (3,111 s): the gradients on ice,
snow, graupel and rain grow backwards in time by about a factor of two a step
(3.9e13 at the window's end, 2.9e21 26 steps back) and leave float32's range.
A 12-step window from the same start is finite (446 s).

On the shipped T42 case the 72-step gradient is finite but wrong, and the
window length shows where. For a large-scale surface response along a
large-scale surface direction, finite differences against the adjoint (sizes
0.01 and 1e-3): 1 step 0.9995, 1.0009; 8 steps 0.9986, 0.9911; 32 steps 0.9958,
0.9993; 48 steps 0.9875, 0.9943; 56 steps 0.9309, 0.9432; 64 steps 0.30; 72 steps
0.036. The finite difference stays near -24,900 while the adjoint grows to
-693,590. The checkpointing is not the cause (a checkpoint at every boundary
gives the same bytes). A trace of the 64-step reverse shows the excess entering
in physics segments, first on New Tiedtke's large-scale moisture forcing
(`cumulus_dyn_dqv`: 1.6e8 into the step-49 physics half, 3.4e9 out of it), then
on divergence. That is the convection trigger and closure, steep in columns near
the trigger: the same cause as the cloud-water and rain refusal below, and over
a long window it reaches every output. With the experimental derivative-only
option `convection_trigger_width` (0.1 K or 1.0 K; New Tiedtke's derivative
tapered in weakly convecting columns, below) the same 72-step T42 gradient agrees
with the engine's finite differences: surface direction 0.9999, 0.9990, 0.9902,
1.0107, 0.9989 at sizes 0.1 to 1e-3, whole state 0.9999 to 0.9983. That is the
route for a later release; the same check at T127 L40 over 6 h was not run for this
release, nor was the float64 6 h window without the option.

The check on a real analysis, before these fixes: GDAS 2026-11-08 00Z, T127 L40,
12-step spin-up, a 96 GB sm_120 card. The start has 9,282 sea-ice columns (9,251 of
them partial packs), 8,342 land-ice columns and 191 lakes, of 73,728.
- **G1 holds.** The forecast after the adjoint ran and the continued forecast
  equal a clean process's, and the recorded step is the engine's, byte for
  byte.
- **G4 holds.**
- **G3:** no direction fails. The surface directions agree to first order:
  white 1.0054, 1.0059, 1.0091, 1.0169 at sizes 1 to 0.03; large-scale 0.9932,
  0.9917, 1.0010, 0.9947, 1.0194; surface water 1.0000.
- **The atmospheric directions are not judgeable there.** Their objective has
  white weights, and 17,000 to 34,000 columns switch branch at every size.

That check has not been rerun since the New Tiedtke fix (the legs are in the
release record); it changes the derivative wherever convection runs.

**`adjoint-test` on the shipped T42 case after the fixes** (16 GB sm_120 card, one step
from 36 steps in, `--per-field --no-kernels`): G1 holds (0 arrays differ; the
recorded forward 0 bytes); G4 holds; no non-finite gradient word. G3 now also runs
a large-scale response (`G3_large_response`) on the same engine runs:

| Direction | G3, white response | G3, large-scale response |
|---|---|---|
| whole state, white | not judgeable | first-order (1.0078, 0.9969, 0.9980 at 0.01 to 1e-3) |
| whole state, n<=10 | **fail**: 0.83 to 0.87 at sizes 1 to 3e-3, then 0.98, 0.94, 1.01 | first-order (1.0214, 1.0075, 1.0066, 1.0159, 0.9975, 1.0010, 1.0079) |
| surface, white and n<=10 | first-order | first-order |
| theta, n<=10 | not judgeable | first-order |
| soil temperature, soil water, surface water | first-order | first-order |
| moisture, white | **fail** (1.04 to 1.28) | not judgeable |
| cloud water alone | not judgeable | **fail**, near one (above) |
| vapour alone, n<=10 | not judgeable | **fail**, near one (1.018, 1.071, 1.087, 1.008, 0.991, 0.975) |
| vorticity, divergence alone | not judgeable | not judgeable |

The white whole-state (n<=10) failure, split by output: the cloud-water output
carries it (adjoint -2417, finite differences -257 to -777 at sizes 1 to 3e-3)
and rain adds to it (adjoint 68.6, finite differences between -55 and +13 down
to 1e-3, then 74.7 and 73.6 at 3e-4 and 1e-4). The other outputs are small
against these two: surface water, soil temperature, soil water and surface
pressure agree; skin temperature reaches the adjoint as the size shrinks.

Windows of more than one step, measured on the same start before these fixes, with the whole tape kept (float32 kernels; skin-temperature response):

| Steps | Seconds (record + reverse) | Card pool peak | Host peak | FD/AD, surface, n<=10 (sizes 0.1 to 1e-3) | FD/AD, theta, n<=10 |
|---|---|---|---|---|---|
| 1 | 26 (8 + 18) | 24.0 GiB | 10.3 GB | 1.0001, 0.9985, 0.9975, 0.9958, 1.0017 | 1.0068, 1.0081, 0.9213, 0.6554, 0.9559 |
| 2 | 105 (42 + 63) | 31.6 GiB | 63.9 GB | 0.9609, 0.9526, 0.9775, 0.9641, 1.0605 | 1.0321, 1.2075, 1.4845, 1.4512, 2.2098 |
| 3 | 167 (63 + 103) | 39.9 GiB | 95.1 GB | 1.0108, 1.0357, 1.0212, 0.9626, 1.0881 | 0.8280, 0.9590, 0.9979, 0.1557, 6.3526 |

**The one-step theta ratio.** The large-scale theta direction at one step, at nine sizes:

| Size | 1 | 0.3 | 0.1 | 0.03 | 0.01 | 3e-3 | 1e-3 | 3e-4 | 1e-4 |
|---|---|---|---|---|---|---|---|---|---|
| FD/AD | 0.62 | 0.97 | 1.0068 | 1.0081 | 0.92 | 0.66 | 0.96 | 0.75 | 1.95 |

- From 0.3 to 0.03 it agrees within 1 %; it does not plateau away from 1.
- Below that it scatters beyond the finite difference's own float32 rounding (0.6 % of the derivative at 1e-2,
  1.8 % at 3e-3).
- 23,000 to 41,000 columns switch branch, by a coarse count: any physics plane changing between zero and
  non-zero.
- Setting those columns aside does not remove the scatter (0.29 to 1.07).
- The float64 adjoint gives the same ratios to four digits. So the scatter is in the engine's finite
  difference, not in the adjoint: a kink-dominated response.
- Theta stays open as a seed and a response, with this table.

With the whole tape kept, each added step cost about 8 GiB of card, 31 GB of host and 60 s, so a 6 h window (72
steps) would have needed about 590 GiB of card and 2.2 TB of host. The checkpointed reverse keeps one segment's tape
on the card and about 2 sqrt(3N) states in host memory; its cost at T127 was not measured for this release.

**G2 on that real start** (52 kernels, the step that calls radiation, 7 steps on):
- 48 hold.
- In float32, four miss the 2e-5 rule: spectral diffusion 1.9e-4; KIM drag (`gwdo_column`) 1.4e-4; New Tiedtke
  `ke_dissipation` 8.1e-5; and Morrison `process_levels`, whose float32 tangent-linear overflows to NaN.
- In float64 every dot test holds except KIM drag's, at 1.22e-12 against 1e-12. Morrison's is 9.0e-15.

In double precision every dot test holds except KIM drag's, at 1.22e-12 against 1e-12. Morrison's is 9.0e-15.

The gradient door therefore runs its derivative kernels in float64 about the float32 trajectory by default:
- it holds 51 of 52 dot tests, where float32 holds 48;
- its one-step finite-difference ratios equal the float32 ones to four digits;
- one T127 step takes 68 s, against 26 s in float32.

`precision="float32"` remains the faster option. A float64 pass once gave NaN on real starts. That was the
positivity-borrow adjoint reading float64 gradient buffers as float32 words. It is fixed, and a GPU test holds
it.

What else ships: `adjoint-test`, which runs all four checks and reports them
(with the columns whose physics switched branch), and the per-kernel
derivatives with their dot tests (G2).

It needs the engine's `gpuwm.ad` module (gpuwm 3.0.7 and later; this release
installs 3.0.8), which holds the rules the checks below are judged by, and a
CUDA card. The forward runs in
float32, which is what the shipped configs set (the config loader's own
default is float64, which the adjoint refuses).

**What it costs.** On the shipped T42 L40 case below, on a 32 GB sm_120 card: the
six-step gradient took 28 s inside a 36 s command, and the process peaked at
29.4 GB of host memory, because the window's kernel inputs are kept in host
memory to leave the card free (about 5 GB a step at this size; one step
peaked at 3.8 GB). A machine with less host memory than that cannot run a
six-step window at T42 L40: on a 30 GB machine the process was stopped by
the operating system. The card still holds a good deal: the six-step
command peaked at 21.1 GB of card memory on that card, so a 16 GB card cannot
run it either. `adjoint-test` needs about 24 GB of card, because its G2
records a step that calls radiation; `--no-kernels` leaves G2 out. (Those
figures are from before the checkpointed reverse. With it, on a 16 GB sm_120 card:
one step 3.7 s with the card memory pool at 2.6 GiB, two steps 6 s at 2.7 GiB,
and a six-step window that calls radiation at 3.1 GiB; `adjoint-test
--no-kernels` ran in 300 s on a 2.9 GB share of the card. G2 still records a
step that calls radiation and needed more than 6.5 GB on a 24 GB sm_89 card.)

The Noah derivative raises the CUDA per-thread stack limit to 32 KB around
its own launches (its double-precision helpers need it) and puts it back after
them, so the card does not keep that reservation between launches.

## What a user can run

The worked example is the shipped T42 L40 case,
`arwen_global_adjoint_t42_l40`: an analytic planet (a baroclinic wave over
1,500 m terrain) with the differentiated physics suite. It needs no
download and no statics. The gradient of the mean skin temperature over a
box after six steps (30 minutes), with respect to the start state, from a
state three hours into the run. **Refused in 0.5.0** (above); the command and the numbers below are
what the branch gave before the door was closed, kept so the check can be
repeated when it opens:

```
gpuwm-global sensitivity --config arwen_global_adjoint_t42_l40 --steps 6 --spinup 36 --response sfc_temperature_k:-35,-20,115,150 --out sens.npz
```

`sens.npz` holds one gradient array per differentiated field (`atm_*`
are spectral coefficients, `sfc_*` grid fields); `sens.npz.json` holds the
response's value, the gradient norms and the versions.

**A one-step gradient from a real analysis is open in 0.5.0.** Take the
shipped `arwen_global_gdas_t127_native_sl_si_24h`, point `[initial]
analysis_grib` and `start_time_utc` at the analysis, and add the adjoint
suite's three schemes to `native_adapter_options`: `orographic_drag =
"kim-gwdo"`, `cumulus = "ntiedtke"` (with `cumulus_column_chunk = 8192` and
`ntiedtke_adjustment_time_factor = 0.35`) and `nonorographic_gwd =
"scinocca"`. Then:

```
gpuwm-global fetch-analysis --cycle 2026-11-08T00 --out cases
gpuwm-global sensitivity --config t127.toml --steps 1 --spinup 12 --response sfc_temperature_k:30,50,-100,-80 --out sens.npz
```

Measured on 1 Dec 2026 from a clean install of this release's wheel with
gpuwm 3.0.8 on a 16 GB sm_120 card: the gradient took 274 s (331 s for the
command, host peak 7.7 GB), every gradient word finite, response 279.04 K.
`adjoint-test --steps 1 --spinup 12 --no-kernels --per-field` on the same
start, the same install: G1 holds (110 arrays, 0 differing; the recorded
forward 0 bytes from the engine's), G4 holds, and the G3 ratios of the
absorber section below repeat to the third digit (large-scale whole state
0.976, 0.976, 0.969, 0.995, 0.974; surface 0.999, 1.000, 1.006, 0.976,
1.018); 27,813 to 19,844 of the 73,728 columns switch branch between the
start and the perturbed start at sizes 1 to 0.01.

The four checks, with a receipt:

```
gpuwm-global adjoint-test --config arwen_global_adjoint_t42_l40 --steps 1 --spinup 36 --json receipt.json
```

From Python:

```python
from arwen_global.ad import Adjoint, adjoint_test, sensitivity

result = sensitivity("arwen_global_adjoint_t42_l40", 6, "sfc_temperature_k:-35,-20,115,150", spinup=36)
grad_skin_t = result["gradients"]["sfc_temperature_k"]
```

`Adjoint(model, cfg).gradient(state, steps, cotangents)` gives the gradient
of any weighted sum `sum_k <cotangent_k, output_k>` of the window's outputs.
The window steps at the config's `dt_s` (the engine's model does not carry
its time step, so `Adjoint(model)` without the config needs `dt_s=` on every
call, and refuses a call without it). The window starts as the engine starts
a run: the semi-Lagrangian core carries no second time level into the
window's first step. The model's own second time level is put back when the
call returns, so the model forecasts on afterwards exactly as it would have.

What the example gives, checked against finite differences of the released
engine (gpuwm-global 0.4.0 and gpuwm 3.0.6 from PyPI, nothing of the
adjoint loaded; 32 GB sm_120 card): the soil-temperature and soil-water gradients
sit inside the box. Warming the top soil layer by 1 K inside the box moves
the response by 0.2103 K by the adjoint, and the central differences agree
to within 0.23 % at sizes 1 to 0.01. Warming the skin by 1 K inside the box
moves it by -0.00843 K, and the differences agree to within 1 % at sizes 0.3 to 0.03. Directions whose
effect on the response is below the float32 rounding of the response
(about 3e-5 K here), such as roughness or skin temperature far from the
box, cannot be checked this way.

A soil-water direction moves liquid soil water with it where the soil is
unfrozen (where liquid and total soil water are equal), in the adjoint and
in the finite differences alike. Moving total soil water alone would add
soil ice, which is a different direction.

**A start that has not been through an engine step is refused.** The
engine's first step builds the land model's soil state from the surface
soil fields, outside what the adjoint records; from the shipped case's own
start the soil-temperature gradient came out zero where finite differences
of the engine give a clear non-zero answer. One engine step first is
enough, so the doors run one by default (`--spinup 1`).

**Real-Earth starts (sea ice, land ice, lakes).** Since this branch the
adjoint takes starts with frozen columns. Sea ice at or above half cover and
land ice run the engine's four-node heat-conduction column, and the adjoint
records that column in the engine's own order of operations
(`ad/ops/frozen_surface_ad.py`): the skin and the four layer temperatures,
the surface layer's fluxes into the ice and their implicit coupling to the
new skin (the exchange coefficients and the slope of the saturation humidity
over ice) are differentiated. So are the open-water leads of a partial pack
(their own surface-layer call, composited with the ice tile by area), the
inland lakes' skin budget (and the lake mask the surface layer reads), and
the 2 m diagnostics with the ice tile and the leads.

**Held over the window, as parameters:** the analysed sea-ice fraction and
thickness, which columns are frozen, partial or lake, the snow depth that sets
the column's media and node thicknesses, and the ice's albedo (a class value,
switched by snow cover). None of these changes inside a step of the engine,
so the derivative is the engine step's derivative with them fixed; it is not
the derivative with respect to ice cover or thickness, which this release does
not give (the same pattern as `sea_ice="held"` in the engine's other
adjoints).

## The physics suite

The adjoint covers one suite and refuses any other option by name: RRTMGP
radiation, the MM5 surface layer (`sfclay`), Noah, YSU, Morrison, KIM
orographic drag (or none), New Tiedtke cumulus and Scinocca non-orographic drag, on the
semi-Lagrangian semi-implicit core with the mass and water fixers and the
positivity repair, in float32. The engine's float64 mode is not
differentiated.

**`suite = "tempo_edmf"` (experimental, its gradient door refused for now).**
Its derivatives are in the package:
- Noah-MP's kernels, the SA-TKE-EDMF boundary layer, GSL drag, GFS SAS, NSCV and TEMPO v3.2.5, with the suite's own
  real-surface paths.
- They run through the same window and the same segment-checkpointed reverse as the default suite.
- `adjoint-test` runs them, with its four checks.

`Adjoint.gradient` and `sensitivity` refuse a tempo_edmf model by name (`WholeModelGradientRefused`). Measured
on a real T127 start (GDAS 2026-11-08 00Z, 12-step spin-up, one latitude band, one 32 GB card, gpuwm 3.0.8):
- holds: the recorded step against the engine (G1), with and without the semi-Lagrangian history; a repeat gives
  the same bytes and a zero response gives a zero gradient;
- holds where it can be judged: one physics half, column by column. Every scheme in the half is column-local, so
  a column's finite difference of its own response and the reverse dotted with the direction in that column must
  agree. A column is judged only where its finite differences are smooth (read from the forward alone). Along a
  smooth theta direction 11,964 of the 73,728 columns are smooth: FD/AD 1.005 1.005 1.002 1.002 1.000 0.998 at
  sizes 0.3 to 1e-3, 0.998 to 1.007 by latitude band. Along qv 35,369 columns: 0.997 to 1.001 by latitude band;
- cannot be judged: the one-step theta and moisture rows of `adjoint-test`. Those smooth columns carry about 15 %
  of the theta gradient. The rest sits in columns where SAS's trigger (its rain, cloud top and convective cloud
  planes) or the boundary layer switches between the start and the perturbed start: 27,000 to 56,000 columns at
  every size from 1 to 1e-4. The finite differences of the whole response then change sign between sizes, and no
  size reads the derivative;
- fits a 16 GB card: the one-step gradient at T127 (checkpointed by segment, the whole grid at once; the forecast's
  latitude bands do not split it) ran in 263 s on a 16 GB card with its memory pool limited to 15.2 GB, the pool
  peaking at 11.1 GiB, host memory 13.9 GB. On a 32 GB card the pool peaks at 12.4 GiB (it was 21.5 GiB) and the
  gradient is the same, byte for byte. Between stages the values the later stages do not read wait in host memory;
  TEMPO's, SA-TKE-EDMF's and SAS's workspaces and the Noah-MP and TEMPO reverse tapes are sized to the card.

Fixed on the way (each with a test that fails without it): the Noah-MP trace dropped the derivative of every
kernel the engine had cached (soil temperature into skin plateaued at 0.845; now 0.98 to 1.01); TEMPO's tangent
and reverse linearised about different primals (dot test 1.3e-10; now 7.3e-14, T127 6.1e-15); Noah-MP's rain split
gave the total's derivative to the shallow rain; constant-on-the-left arithmetic in Noah-MP's glue carried no
derivative (the lowest layer's thickness had none, pressure was 1.55 times short); a masked 0 / 0 gave NaN in snow;
the SAS capture and TEMPO's tapes were sized past a 32 GB card at T127. `adjoint-test` records a size whose perturbed
start the engine refuses (Noah-MP's water budget check, seen along soil water at T127) and leaves it out by name.

The Noah-MP, SAS, NSCV, GSL and SA-TKE-EDMF derivatives are built at run time from the installed engine's own
sources. The TEMPO derivative kernels are written copies of gpuwm 3.0.8's TEMPO v3.2.5 (its closed collection
limiters, sedimentation cap and absent arrays for flags that are off included), pinned by sha256 to those sources
(`ad/ops/tempo_ad.py`); an engine whose TEMPO differs, 3.0.7's included, is refused by name.

How the suite's derivative modules are compiled, and why (`ad/ops/_tempo_edmf_compile.py`):
- TEMPO's, Noah-MP's and NSCV's carry the engine's no-contraction marker (`-DGPUWM_AD_NO_CONTRACTION=1`). Without
  it a default (fast-numerics) process drops their `--fmad=false`, and the tangent and the reverse, two modules of
  different code, contract on their own: they linearise about different primals. TEMPO's dot test on a T42 start
  was 1.3e-10; it is 7.3e-14 (T127: 6.1e-15), and the tangent's forward is the engine's TEMPO column compiled the
  same way, word for word. The engine's own forecast TEMPO contracts, so the derivative is taken about a primal
  that differs from it in the last bits (0.04 to 2.5 % of the bytes of a field on that start); the recorded step is
  the engine's.
- Noah-MP's and NSCV's keep subnormals, as the engine compiles those units (`cp.RawModule` appends `-ftz=true`
  after any option). Noah-MP's bare-soil flux, whose recorded forward was 27 bytes off its kernel at T127, is now
  0 bytes off on the T42 start.
- Every module compiles through NVRTC at the engine's compile boundary; an `nvcc` on the machine is not used, so
  it no longer changes a derivative.
- The suite's float64 dot tests are judged by the package's float64 rule (1e-12, raised only to the dot products'
  own rounding floor on the same directions).

## What is differentiated, and how

| Part | How its derivative is made |
|---|---|
| Spectral transforms, semi-implicit solve, diffusion | hand-written adjoints of the package's Python operators (`ad/ops/spectral_ad.py`, `dynamics_glue_ad.py`) |
| Semi-Lagrangian departure points, interpolation, quasi-monotone limiter | hand-written CUDA (`ad/ops/semilag_ad.py`), differentiated through every departure iteration |
| Morrison (3 kernels), Noah (`noah_column`), New Tiedtke (20 kernels) | generated from the package's own `.cu` files at development time and committed under `ad/kernels/generated/`, each pinned to its source's sha256 |
| Surface layer, YSU, KIM drag, Scinocca drag, RRTMGP (9 kernels) | hand transcriptions of the package's own sources, pinned by sha256 in `ad/transcribed.py` |
| Positivity repair, mass and water fixers | differentiated as written |

The forward the adjoint records is the engine's own kernels: it watches their
launches through the engine's launch-observer slot
(`arwen_global.core.launch_observer`), which is empty unless the adjoint is
running.

**The window is checkpointed.** A window of N steps is 3N segments: the first
physics half step with its positivity repair, the semi-Lagrangian dynamics
with diffusion and the mass fixer, and the second physics half step with its
repair and the water fixer. A first forward sweep keeps the state between
segments at every ceil(sqrt(3N))-th boundary in host memory. The reverse sweep
takes those blocks last to first: it recomputes the states inside the block,
then records each segment again from its state and reverses it at once,
handing the gradient of the segment's inputs to the segment before. Each
segment starts from the bytes it starts from when the whole window is kept,
with the same variables shared between fields (the land model's soil state is
the surface soil state), so the gradient is the stored window's byte for byte
(`adjoint-test --compare-stored` checks it; a GPU test holds it at T42). Card
memory is one segment's tape, whatever the window's length; host memory is
about 2 sqrt(3N) states. `Adjoint.gradient(..., checkpoint=None)` keeps the
whole window's tape instead.

**Held (zero derivative):** the McICA cloud mask (held at the forward's
draw), the Noah lookup tables and the land and ice masks, `floor`, `ceil`,
`trunc` and `round`, and the discrete physics schedule (which steps call
radiation and the land model). `fmax` and `fmin` take the derivative of the
branch taken. Nothing is smoothed.

**Refused:** any physics option outside the suite above, the float64
engine mode, and any integrator other than `sl_si`. A derivative whose
engine source changed since it was generated or transcribed is refused,
naming the file.

**Precision:** the gradient doors (`Adjoint.gradient`, `sensitivity`) run
every derivative kernel in float64 about the float32 trajectory by default
(above); `precision="float32"` runs them in float32, except the surface layer's,
which runs in float64 about the float32 inputs and hands back float32: in
float32 its tangent-linear and adjoint missed G2's 2e-5 by a little (2.6e-5 to
3.0e-5, spread over every longitude band) while the float64 pair agreed to
5e-14 on the same inputs, and the float32 tangent-linear's outputs were up to
5e-4 (relative) from the float64 ones. `adjoint-test` judges the float32
kernels.

## The checks and their scope

`adjoint-test` runs four checks; the numbers below were read from its
receipts on the release case.

- **G1.** The forecast after the adjoint has run in the process equals, byte
  for byte, the forecast of a separate process that never loads the adjoint,
  both as the forecast continued from the spin-up on the same model (with
  its semi-Lagrangian history) and as a window started afresh; the forward
  the adjoint records equals it too.
- **G2.** Tangent-linear against adjoint dot products of each derivative
  kernel: 51 of them. The semi-Lagrangian, surface-layer, YSU, drag, Noah,
  Morrison and RRTMGP derivatives are tested on the inputs they were
  launched with in one adjoint step. That step is the first one at or after
  the start that calls radiation (on the shipped case one step in six), so
  the capture moves on up to five engine steps; the receipt says how far
  (`G2_capture`). The 20 New Tiedtke derivatives are tested on 512 made-up
  convective columns on the start's pressure levels, and the spectral
  operators on random fields. Both sides must be non-zero, so a start with
  no cloud fails the cloud-optics rows: use a start a few hours into the run
  (the documented `--spinup 36`). Tolerance: relative 2e-5 in float32,
  1e-12 in float64, or, where it is larger, the float64 dot products' own
  rounding floor: eps64 (2.2e-16) times the larger side's sum of |terms|,
  over the dot product, computed in the same run on the same directions (the
  receipt gives `rounding_floor` beside `tol`). The surface layer's
  derivative is computed in float64 in both cases (see Precision above).
  Why the floor: on the shipped case the shortwave two-stream's G2 draw
  cancels to one part in 244,000 (sum of |terms| 1.0e9, dot product 4,152),
  so its floor is 5.4e-11; its float64 sides differ by 3.3e-12 (24 GB sm_89 card),
  and each side's own rounding noise, measured by running the linear map
  on three times its input and dividing by three, is 3.4e-12 (tangent) and
  3.1e-12 (adjoint). On the four columns carrying the most mismatch, both
  float64 sides agree with a 60-digit reference of the same derivative to
  1.5e-13 of the column's sum of |terms|, neither side biased: the transpose is
  right. Five other random draws on the same inputs cancel less
  (185 to 6,400) and miss by 9e-16 to 1.1e-13, each 0.004 to 0.1 of its
  floor. On the shipped case's receipt (24 GB sm_89 card) one other float64 row's
  floor is above 1e-12: New Tiedtke `cuinin`, 2.7e-12, which agrees to
  2.7e-15 either way; the other 39 float64 rows' floors are at most
  9.6e-13 (the semi-Lagrangian departure), so their bar stays 1e-12.
  The float32 rows follow the same rule with float32's epsilon: the bar is 2e-5,
  or eps32 (1.2e-7) times the larger side's sum of |terms| over the dot product
  where that is larger; the receipt gives `rounding_floor` and `sum_abs_terms`
  beside `tol` for every row of either precision.
  A floor only excuses rounding; it cannot judge a row whose own draw cancels
  so far that a wrong adjoint would pass inside it. On the T127 real start G2's
  spectral-diffusion draw cancels to one part in 1.4e7 (dot product -0.0299
  against a sum of |terms| of 4.06e5, replayed on the CPU to every printed
  digit), so its float32 floor is 1.6 against a miss of 1.9e-4; the operator is
  a real factor per total degree, exactly its own transpose. So a row whose
  floor, in either precision, exceeds 100 times its base bar (2e-3 in float32,
  1e-10 in float64) is judged again on the same directions dx with the output
  weights yb = A dx, each output field scaled to unit rms (the receipt's `form`
  is then `self`). Then <A dx, yb> is a sum of terms of one sign and cannot
  cancel, while <dx, A^T yb> still needs the transpose to be right. The row
  passes only if its first draw passes by its floor and the self-dot draw passes
  too; the first draw's numbers stay in the receipt (`first_draw`). On the T127
  start two rows are judged this way: spectral diffusion (self-dot 3.1e-11 in
  float32) and New Tiedtke `ke_dissipation` (first draw's floors 9.7e-2 in
  float32 and 1.8e-10 in float64; self-dot 1.6e-11 and 1.2e-16). That each can
  fail was shown on the same start by dropping one term from its adjoint, in
  both precisions, and running G2 again: diffusion's top total degree (self-dot
  miss 7.2e-3 against a floor of 1.2e-7), `ke_dissipation`'s `puen` gradient
  (1.5 % of its sum of |terms|: miss 1.01) and the KIM drag's `pi` gradient
  (2.1 %: 4.5e-2 in both precisions) each failed, and every other row still
  passed (sm_120). With the drag fixed, G2 on the T127 start holds all 52 rows
  from the wheel on sm_120: the worst float32 row is at 0.042 of its bar (YSU)
  and the worst float64 row at 0.046 (shortwave gas optics); the drag's rows
  are 2.9e-8 (float32) and 0 (float64). On sm_89, with the YSU and
  `finalize_levels` carries above, all 52 rows hold too: the worst float32 row
  is at 0.52 of its bar (Noah) and the worst float64 row at 0.045 (the drag);
  the same three faulted rows fail and every other row still passes. There the
  capture step (the one-step window with G2's hooks, 20,722 MiB of card memory on
  sm_120) was run on sm_120 and the 22 captured kernels replayed on sm_89 from
  its inputs, each family in its own process; the spectral and New Tiedtke rows
  ran on sm_89's own build of the start.
- **G3.** Finite differences of the engine's own `model.step`, computed in the
  clean process, against the adjoint's directional derivative, at nine sizes
  from 1 to 1e-4 times a fixed random direction, classified by
  `gpuwm.ad.gates.taylor_test`: a Taylor pass (remainder slope at least 1.8
  over two decades above the noise floor), first-order agreement (central
  difference within 2 % of the derivative at three or more sizes over a
  decade), not judgeable (the forward is not smooth at these sizes), or a
  fail. In float32 most directions can show first-order agreement at best;
  that is recorded as such, never as a Taylor pass. The directions are
  random and fixed in advance: white (grid-scale) and large-scale (total
  wavenumbers up to 10) for the grouped fields, and white for each field
  alone with `--per-field`. A field that is zero everywhere in the start
  state (ice, snow and graupel on the shipped case) gives an empty
  direction, which is named `empty` and tests nothing.
- **G4.** Two adjoint runs give the same bytes, and a zero cotangent gives
  exactly zero.

### Results on the shipped case

`gpuwm-global adjoint-test --config arwen_global_adjoint_t42_l40 --steps 1
--spinup 36`: T42 L40 (130 x 65 grid), float32, one 300 s step from a state
three hours into the run, on a 32 GB sm_120 card; this release's adjoint with
gpuwm 3.0.7 (built from its release branch before it was published) and CuPy
14.2.0. G1 was also run against the released wheels from PyPI
(gpuwm-global 0.4.0, gpuwm 3.0.6) in separate processes.

| Check | 32 GB sm_120 card |
|---|---|
| G1, 1 step: forecast arrays differing after the adjoint ran, of 110, as a window and as the forecast continued on the same model | 0 and 0 |
| G1, 1 and 6 steps, separate processes against PyPI: state arrays differing after a one-step gradient on the same model, continued and as a window, of 128 | 0 and 0 at both lengths |
| G1, 1 step: bytes of the recorded forward that differ from the engine's | 0 |
| G2: kernels whose dot product misses its tolerance, of 51 (the capture moved on five engine steps to a step that calls radiation) | 0 (worst float32 5.6e-6, the shortwave gas optics; worst float64 2.6e-13, YSU) |
| G4 | holds |
| Wall time, peak host memory | 83 s, 6.6 GB; the card lease that ran it with the GPU tests peaked at 23.6 GB (G2's capture of a step with radiation is the largest part) |

G3 at one step from the same start, by direction (FD/AD is the central
difference over the adjoint's derivative):

| Direction | Outcome |
|---|---|
| whole state (white), surface (white and large-scale) | first-order agreement (whole state 1.005 to 1.013 at sizes 0.01 to 1e-3; surface 0.9998 to 1.0014 at 0.01 to 1e-3) |
| dynamics and moisture (white and large-scale) | not judgeable |
| whole state (large-scale) | **fail** by the rule: FD/AD 0.873, 0.912, 0.916 at sizes 1 to 0.1, then 0.955, 0.961, 0.951 at 0.03 to 3e-3, where the rounding of J allows about 0.3 %, 1 % and 3 %; the three smallest sizes are within the rounding |

The same direction was then tried against a new random response restricted
to one group of output fields at a time: the responses on the surface fields and
on surface pressure agree to first order (0.9999 to 1.0000; 0.998 to 1.001),
while those on theta, on vorticity and divergence, and on the moisture
fields do not; the moisture one disagrees even in sign (FD/AD -0.33 to -0.71
at sizes 0.3 to 3e-3, where float32 rounding is a small fraction of the
derivative). That is either a wrong derivative of the moisture outputs or
switching (cloud forming and clearing, convection turning on and off) at
these sizes; the check cannot tell which, because it counts no switches and
the whole step has no float64 tangent-linear to compare with. Until that is
settled, treat atmospheric sensitivities, and above all those of cloud and
rain, as unverified.

Per field, on a 16 GB sm_120 card before the surface layer's derivative moved to
float64 (`--per-field`, same start): first-order agreement for the surface
(white and large-scale), soil temperature, soil water and the surface water
store; not judgeable for skin temperature, roughness, albedo, emissivity and
each atmospheric field alone; ice, snow and graupel empty. Which directions
land in which class moves with the start state and the card: these
directions sit at the edge of what float32 finite differences can resolve.

**On the two card architectures, this release's tree** (wheel built from
the 0.5.0 candidate, gpuwm 3.0.7, 26 Nov 2026):

| Check | 96 GB sm_120 card | 24 GB sm_89 card (a 13.6 GB share of it) |
|---|---|---|
| `adjoint-test` 1 step from 36 steps in: G1, G4 | hold | not run: it needs about 24 GB of card |
| G2, every kernel with the capture at a step that calls radiation, of 51 | 0 miss (float64 New Tiedtke `cuascn` 9.9e-16) | not run: out of memory at 4.6 GB allocated beside the card's other tenants |
| G2 with the capture at the start step (no radiation), of 41 | not run separately | **1 miss**: New Tiedtke `momentum_profile` in float64, 2.07e-8 against 1e-12 (float32 2.4e-8 passes); the same bytes twice, and the same with every `__restrict__` taken out of its source, so it is not the sm_89 compiler fault of the shared generator. On sm_120 the same kernel's float64 dot is 0.0 on its own inputs. The inputs are made-up columns on the start's levels, and the start differs between the cards, so this is read as an input-dependent disagreement of that kernel's tangent-linear and adjoint (a branch both take differently), not yet traced |
| G3, large-scale whole state | **fail** (FD/AD 0.873 to 1.057 over sizes 1 to 1e-4) | not run |

The float64 `cuascn` dot was reported above its tolerance (3.9e-12 against
1e-12) on one made-up column with the capture 12 steps in by the fold's
check; at 36 steps in it is 9.9e-16 on the sm_120 card and 3.7e-15 on the sm_89 one. Both misses
are of G2's float64 rule; the float32 derivatives the doors use pass.

An independent check with smooth directions of its own and two smooth
responses (the box mean of skin temperature, and a large-scale functional of
theta and humidity) found first-order agreement in every direction float32
could resolve, over one step from three starts and over a six-step window
that holds a radiation call, except divergence and vorticity in some cases,
at 3 to 8 %.

### The 0.5.0 top absorber and G3

0.5.0's default absorber ramps in ln p from 5 hPa (CHANGELOG, Fixed). Both
adjoint steps record it through one copy (`ad/ops/absorber_ad.absorber_step`,
whose ramp is the forecast's own `dynamics.absorber_ramp`), and that step
alone is its own derivative: on a card, in float64, the gradient of a random
functional of its outputs dotted with a random direction (winds, theta and
the pressures that set the ramp) agrees with central differences of the same
step to 1e-6, for the ln p ramp and the pressure ramp
(`tests/test_arwen_global_top_absorber_gpu.py`).

The forecast the adjoint linearises is less linear over the shipped T42
window with the new absorber, because it keeps the stratospheric eddies the
old one relaxed away. MEASURED 28 Nov 2026, `adjoint-test --steps 1 --spinup
36 --no-kernels --per-field` on one tree (gpuwm 3.0.8, 24 GB sm_89 card) with only the
absorber changed, large-scale response, ratio of central difference to the
adjoint at sizes 1 to 1e-4:

| | pressure ramp (0.4.0) | ln p ramp (0.5.0 default) |
|---|---|---|
| whole state | first-order: 0.982, 0.997, 0.995, 0.990, 0.975, 0.999, 1.039 | **misses the 2 % band**: 0.962, 0.979, 0.978, 0.981, 0.978, 1.001, 1.014 |
| whole state, n <= 10 | fail: 1.050, 1.048, 1.034, 1.034, 1.041, 1.032, 1.002 | first-order: 1.054, 1.055, 1.039, 1.040, 1.039, 1.029, 1.006 |
| moisture | not-judgeable: 0.75 to 0.89 | fail: 1.39 to 1.85 |
| dynamics | not-judgeable (both) | not-judgeable |
| surface | first-order: 0.999 to 1.002 | first-order: 0.999 to 1.002 |

G1 and G4 hold under both absorbers. The pressure ramp's figures are the
0.5.0 candidate's before the fix to the digit, so the change is the absorber
and not the tree. So G3's first-order rule no longer passes for the
large-scale whole state at the default (0.2 to 0.4 % outside the band at the
middle sizes); it passes for that state's n <= 10 part, which it failed before.

The same check at working size does not pass for the large-scale whole state
under either absorber, so the T42 loss is not the smoke shape's alone: the
one-step window on a real start is less linear than the 2 % band whichever ramp
runs. MEASURED 28 Nov 2026, `adjoint-test --steps 1 --spinup 12 --no-kernels
--per-field` at T127 L40 from the GDAS 2026-11-08 00Z analysis with the adjoint
suite (KIM drag, New Tiedtke, Scinocca), one tree (gpuwm 3.0.8, a 16 GB sm_120
card) with only the absorber changed, ratio of central difference to the adjoint
at sizes 1, 0.3, 0.1, 0.03, 0.01:

| | pressure ramp (0.4.0) | ln p ramp (0.5.0 default) |
|---|---|---|
| large-scale response, whole state | fail: 0.969, 0.965, 0.972, 0.979, 0.933 | fail: 0.976, 0.976, 0.969, 0.995, 0.974 |
| large-scale response, whole state, n <= 10 | first-order: 0.996, 0.996, 0.995, 0.995, 0.997 | first-order: 1.004, 1.004, 1.004, 1.002, 1.000 |
| large-scale response, surface | fail: 1.015, 1.018, 1.026, 1.043, 1.093 | first-order: 0.999, 1.000, 1.006, 0.976, 1.018 |
| white response, whole state | first-order: 1.011, 1.011, 1.011, 1.001, 0.943 | fail: 0.977, 0.983, 0.975, 0.946, 0.870 |
| white response, surface | first-order: 0.998, 0.998, 1.004, 1.021, 0.967 | first-order: 0.998, 0.999, 1.003, 1.018, 1.019 |
| dynamics, moisture (both responses) | not-judgeable | not-judgeable |

G1 and G4 hold under both absorbers. At T127 the large-scale whole state misses
the band by 2 to 3 % at the default and by 2 to 7 % on the old ramp; the
large-scale surface response, which failed on the old ramp, passes on the new
one; the white-response whole state, which passed on the old ramp, misses by 2
to 5 % on the new one. The derivative is the step's own (the
absorber step's check above), so these misses are the forecast's own
nonlinearity with the eddies kept, not a wrong adjoint.

## Experimental derivative-only options (all off by default)

Five options change the derivative the adjoint computes. None changes the forecast: the engine's own kernels
run every recorded step, byte for byte as with nothing attached, whatever is set. All are off unless asked
for, and with all off the adjoint is the one described above, byte for byte (checked below). Each is a weight
W fixed by the recorded forward state and applied to a tangent in the reverse sweep, so the adjoint is the
transpose of the correspondingly weighted tangent-linear. They are experimental: none is the derivative of the
engine's step when it is on. Whether any of them extends the window over which a gradient agrees with the
engine was not measured here; G3 below is the only finite-difference comparison, over one step.

| Option | Python (`Regularisation(...)`) | Command line | What it changes in the derivative |
|---|---|---|---|
| Cloud optics held in partial cloud | `cloud_fraction="held"` ("live", off) | `--cloud-fraction held` | **An approximation: the sensitivity of radiation to cloud fraction is omitted.** The derivative through the cloud optics is zero in every layer with cloud fraction below 0.999 (partial cloud, where McICA subcolumns flip over a finite change), and kept in overcast layers and in the clear-sky terms (gases, Planck, surface). |
| Boundary-layer top | `pbl_top_width=W` (levels; 0.0, off) | `--pbl-top-width W` | The YSU tendencies' derivative is multiplied by 1 - exp(-0.5 ((k - (kpbl - 1)) / W)²), damping it within about W levels of the boundary-layer top; the boundary-layer height's derivative by 1 / (1 + W). |
| Convection trigger | `convection_trigger_width=W` (K per half step; 0.0, off) | `--convection-trigger-width W` | The New Tiedtke tendencies' derivative in a column is multiplied by E² / (E² + W²), E the column's largest convective heating per half step (moisture counted as latent heat): columns at the edge of triggering lose their tangent, strong convection keeps it. |
| Freezing line | `freeze_width_k=W` (K; 0.0, off) | `--freeze-width-k W` | The Morrison tendencies' derivative (output minus input; the input's own identity is kept) is multiplied by 1 - exp(-0.5 ((T - 273.15) / W)²), and the precipitation rates' derivative by the column's largest such weight. |
| Condensate threshold | `microphysics_threshold=W` (kg/kg; 0.0, off) | `--microphysics-threshold W` | As the freezing line, with the weight q² / (q² + W²), q the total condensate; with both set the weights multiply. |

```python
from arwen_global.ad import Adjoint, Regularisation
adj = Adjoint(model, cfg, regularisation=Regularisation(cloud_fraction="held", pbl_top_width=1.0))
```

`gpuwm-global adjoint-test` with an option on runs every check with it. G1, G2 and G4 are judged as without
it, and the options' two tape operations get a dot test of their own (`G2_options`: each recorded alone with
weights of the step's shapes, `<TL t, w>` against `<t, AD w>`, float64, 1e-12). G3 is printed but not judged.
There is no whole-step tangent-linear in this package, so the whole step with an option on has no dot test:
it is the composition of the per-kernel adjoints (G2) and the option's operation (`G2_options`).

What was checked, on the shipped T42 L40 case from a 36-step (3 h) state, from installed wheels of this
branch, gpuwm with `gpuwm.ad`, CuPy 14.2.0, NVRTC 13.4, one 96 GB sm_120 card (a third of the card):

| Check | `cloud_fraction` held | `pbl_top_width` 1 | `convection_trigger_width` 0.5 | `freeze_width_k` 1 with `microphysics_threshold` 1e-5 | all five, 6 steps |
|---|---|---|---|---|---|
| G1: forecast arrays differing after the adjoint ran, of 110; recorded forward against the clean engine process | 0; 0 B | 0; 0 B | 0; 0 B | 0; 0 B | 0; 0 B |
| Recorded end states against the branch without the options, 1 and 6 steps | 0 B | 0 B | 0 B | 0 B | |
| `G2_options`: the option's tape operation, float64 | 0 (both sides equal) | 2.2e-16 | 0 (both sides equal) | 6.9e-16 (state), 5.4e-16 (rates) | as left |
| G4: repeat; zero in | 0 B; 0 words | 0 B; 0 words | 0 B; 0 words | 0 B; 0 words | 0 B; 0 words |
| Does the option act? Gradient against the exact one, 1 step / 6 steps | 0 / 5,149,228 bytes differ (it acts through radiation; none at one step here) | 6,639,455 / 7,018,535 | 2,272,808 / 2,773,542 | 6,796,346 / 7,392,590 (freezing line alone); 6,144,541 / 6,890,289 (threshold alone) | |

With every option off, the gradients and recorded end states of 1 and 6 steps equal the branch without the
options byte for byte (88 arrays). The per-kernel dot tests (G2) do not depend on the options; on this card the
exact path's G2 shows the same single miss the table above gives for the 32 GB sm_120 card (the surface layer in float32,
2.6e-5 against 2e-5; its float64 variant 1.4e-14).

G3 with an option on (printed, not judged), one step: the surface directions stay first-order with every option;
the whole-state white direction is first-order with each option alone; with all five on over six steps the
whole-state directions fail the rule and the dynamics and moisture directions are not judgeable.

Not included: the faster float32 adjoint back end of the same source archive. It runs on a compiled tape
library and an active-column library loaded at run time, which a pip install on a user's machine cannot provide;
no parity test with this adjoint was run.

Rerun: `gpuwm-global adjoint-test --config arwen_global_adjoint_t42_l40 --steps 1 --spinup 36 --cloud-fraction held`
(and each width), and `--steps 6` with all five on.

## Through PyTorch (experimental, opt-in)

gpuwm's PyTorch front (`gpuwm.ad.torch`, gpuwm's `docs/ad-torch.md`) drives this
adjoint as the engine `arwen-global`: `torch.autograd` sees a window of
engine steps as one function, whose forward is the engine's own `model.step`
and whose backward is `Adjoint.gradient`, unchanged. This package registers
the engine by an entry point and imports no PyTorch; PyTorch comes with
gpuwm's `torch` extra, and gpuwm 3.0.9 is the first release that carries the front:

```
pip install "gpuwm[gpu-cu13,torch]" "gpuwm-global[gpu-cu13]"      # CUDA 13
pip install "gpuwm[gpu-cu12,torch-cu12]" "gpuwm-global[gpu-cu12]"  # CUDA 12
```

```python
from gpuwm.ad.torch import EngineModel

model = EngineModel.from_case("arwen-global", "t42", inputs=("sfc_soil_temperature_k",),
                              outputs=("sfc_temperature_k",), steps=1)
x = model.initial(requires_grad=True)
y = model(x)
loss = (y["sfc_temperature_k"] ** 2).mean()
loss.backward()                     # Adjoint.gradient: x["sfc_soil_temperature_k"].grad
```

Built-in cases: `t42` (the shipped `arwen_global_adjoint_t42_l40`, one
engine step after its cold start) and `t127` (the same analytic planet at
T127 L40, written from the T42 file with the truncation and `dx_m`
changed). For a model of your own:
`EngineModel("arwen-global", state, arwen_global.ad.torch_adapter.window(model, cfg), ...)`.

**Fields.** Every field the adjoint differentiates can be an input. The
spectral fields (vorticity, divergence, theta, log surface pressure, water
vapour) are complex coefficients; they cross as real tensors of shape
`(..., 2)` (real part, imaginary part) over the engine's own arrays, and
their gradients are the adjoint's complex gradients seen the same way. A
write into soil temperature or soil water moves the land model's soil state
with it, as the adjoint's input does (above).

**Refused, by name:** everything `Adjoint` refuses (a physics option outside
the differentiated suites, the float64 mode, the integrator, an unstepped
start, the `tempo_edmf` gradient door); what the package's own gradient door
refuses, in its words: a window of more than one step, and a loss on cloud
water or rain (`atm_qc`, `atm_qr`); and `slots=` (the adjoint checkpoints its
one-step window by segment itself). Every other output can carry a loss, and
every differentiated field can be an input, as through `Adjoint.gradient`.
Starts with sea ice, land ice and lakes are taken (above). The seeds enter
the adjoint in the engine's float32 and complex64, so the front's linearity
check uses its float32 tolerance; the derivative kernels run in float64 about
the float32 trajectory, the package's default.

Until 0.5.1 (the measurements of 26 Nov below) the front took losses on the
surface fields and log surface pressure only, and windows of more than one
step; 0.5.0 closed those windows in the package's own door, and the front now
follows that door.

**What was run** (26 Nov 2026, one 96 GB sm_120 card, gpuwm
with the front, PyTorch 2.15.0, CuPy 14.2.0, NVRTC 13.4.92 in both
environments; the released reference is `gpuwm-global[gpu-cu13]==0.4.0` and
`gpuwm[gpu-cu13]==3.0.6` from PyPI, run in its own process with `python -I`,
which loads neither PyTorch nor any derivative code), at T42 L40 (1 and 6
steps) and T127 L40 (1 step):

- the forward through the front, with PyTorch and the front loaded, ends in
  the released wheel's bytes: 0 bytes differ in all 22 fields at T42 and T127;
  it is also the window the adjoint records, byte for byte;
- `x.grad` after `loss.backward()` equals `Adjoint.gradient` for the same
  seeds byte for byte in all 22 fields (T42 at 1 and 6 steps, T127 at 1); two
  backward passes give the same bytes, and a zero seed gives zero;
- tensors cross at the same card address on both sides (DLPack), and a
  PyTorch write into an input or an output after the call changes neither the
  module's base state nor the next forward's bytes; a write into an input
  between the forward and `backward()` is refused by PyTorch;
- card memory (CuPy's pool, after a first call): T42 one step 3,456 MiB for
  the adjoint alone and 3,474 MiB through the front; T127 one step 19,823 and
  19,572 MiB. The backward of one T127 step took 15.5 s. The first gradient in
  a fresh environment compiles the derivative kernels (about 8 minutes on
  this card);
- central differences of the forward through the front against the
  gradient, for the area mean of skin temperature after one step and a 1 K
  smooth warming of the skin and every soil layer: 0.992, 1.007 and 1.009 at
  sizes 1, 0.3 and 0.1 (T42); 0.991, 1.002 and 1.004 (T127).

**The worked example**, `python -m arwen_global.ad.torch_example`:
one uniform offset added to every soil-temperature layer
at the start is fitted with L-BFGS so that the skin temperature after one
step matches the same engine run with an offset of +0.5 K (0.5.1; the
numbers that follow were measured on 26 Nov at two steps, which the door now
refuses; the one-step run on 0.5.1 is not recorded on this page yet). On T42 it found
+0.49993 K in 5 evaluations; the loss fell from 3.55e-3 to 6.7e-10 K^2 on
the start it was fitted on, and from 4.17e-3 to 5.1e-10 K^2 on a start three
engine steps later that the fit never saw. On T127, +0.49996 K in 5
evaluations; 3.64e-3 to 1.3e-9 K^2, and 4.32e-3 to 2.5e-9 K^2 on the later
start. The target is made by the model itself, so this shows that a
parameter can be fitted through the front with the adjoint's gradient; it
says nothing about how well the model fits the real atmosphere.

## What it does not do

- There is no tangent-linear of the whole step, so G2 is per kernel only.
- Windows over one step are refused at the doors in this release (above);
  the one six-step window judged was the independent check's, with its own
  directions and responses.
- No derivative with respect to sea-ice cover, ice thickness or snow depth
  (held, above).
- Grids larger than T127 L40 have not been checked. At T127 L40 from the
  GDAS 2026-11-08 00Z analysis, G1 and G4 hold and G2 holds all 52 rows on
  sm_120 and sm_89 (above); G3's large-scale whole state misses its 2 % band
  there (above).
