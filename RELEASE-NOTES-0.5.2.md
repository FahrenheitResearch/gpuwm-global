gpuwm-global 0.5.2 (ArWen Global)

ArWen Global 0.5.2 needs `gpuwm>=3.0.8,<3.1` (the PyTorch front needs gpuwm
3.0.9 with its `torch` extra); it was checked with gpuwm 3.0.12, the engine
`pip` installs today. New features ship experimental and opt-in. The
defaults that change are all in the tripolar ocean and its sea ice: the
fused binary64 ocean step and three defect fixes (see Changed and Fixed).
With every switch unset the atmosphere's forecast is 0.5.1's, byte for
byte. CHANGELOG.md has the full list with every figure.

The README's install and quick start are unchanged:

```bash
pip install --upgrade "gpuwm-global[gpu-cu13]"
gpuwm fetch-bridges
gpuwm-global fetch-doors
gpuwm-global fetch-analysis --cycle 2026-09-01T00 --out cases/baseline-2026090100
gpuwm fetch-geog
gpuwm-global go arwen_global_gdas_t255_native_sl_si_24h --outdir out/day
```

## New

- `ARWEN_GLOBAL_TURBO=1` (experimental, opt-in): one switch for the
  package's fast parts. In the atmosphere it turns on seven parts
  (`ARWEN_GLOBAL_TURBO_<PART>=1` turns on one: PHYSICS, SPECTRAL,
  TRACER_FIXER, POSITIVITY, SPONGE, LIPSCHITZ, SKIP_CHECKS); in the dynamic
  ocean it turns on the fused step and the mixed-precision step. Each part
  changes the forecast's values; strict numerics and the adjoint doors
  refuse each by name, and a run that used one carries a `turbo` row in its
  receipt. With everything on, the T255 L40 GDAS
  2026-09-01 day (a 16 GB sm_120 card) differs from the default by 0.70 Pa
  rms in surface pressure and 0.024 K rms in 2 m temperature at hour 6,
  3.2 Pa and 0.10 K rms at hour 24, with the land and sea means within
  0.25 Pa and 0.002 K; in the ocean it is the mixed-precision step, bit for
  bit. Page: `docs/ARWEN_GLOBAL.md`, "Experimental fast parts".
- `ARWEN_OCEAN_MIXED_PREC=1` (experimental, opt-in): the fused ocean step
  with its auxiliaries, fluxes, mixing, momentum and the sea ice's
  subcycles in binary32; the prognostic state, the barotropic subcycles and
  every flux divergence stay binary64, so heat, salt and volume close. On
  the 1 degree tripolar ocean with its sea ice (a 16 GB sm_120 card) it
  moves sea-surface temperature by 0.027 K rms after a day and 0.032 K rms
  after 30 days, in single cells and small clusters.
- The coupled ocean's exchange (`ocean_dyn/exchange.py`): wind stress and
  surface currents cross between the atmosphere's cells and the tripolar
  grid as 3-D tangent vectors, land runoff reaches the nearest owned sea
  cell with its mass kept, the books judge each window against the gross
  flux, and the 5-category sea ice can step with the ocean
  (`OceanStepper(sea_ice="mevp")`, opt-in), its state and frazil in the
  restart.

## Changed

- **The tripolar ocean and its 5-category sea ice run through the fused
  binary64 kernels by default on a card** (0.5.1's opt-in
  `GPUWM_OCEAN_FAST_CUDA=1`). On the 1 degree tripolar ocean with its sea
  ice from 2026-10-15 (a 16 GB sm_120 card), the kernels alone move
  sea-surface temperature by 9.3e-6 K rms after a day and 0.018 K rms after
  30 days, scattered single cells. This release's default against 0.5.1's,
  the kernels and the three fixes together: sea-surface temperature
  0.0057 K rms (0.32 K at most), sea level 1.3 mm rms and surface currents
  0.0046 m/s rms after a day; 0.013 K rms, 2.7 mm rms and 0.0064 m/s rms
  after three days, nearly all of it the fixes. `GPUWM_OCEAN_FAST_CUDA=0`
  takes the earlier array kernels (with the fixes); strict numerics
  (`GPUWM_NUMERICS=strict` or `GPUWM_WRF_EXACT=1`) take them by themselves,
  bit for bit. A regular (stage 1) grid is unchanged.
- The atmosphere's default step does the same arithmetic in fewer passes
  (semi-Lagrangian gathers read each field where it lies; the Cartesian
  wind, the grid's trigonometry, the tracer floor and the native suite's
  result check in fewer launches). Every checkpoint array of the T255 and T127 days is
  0.5.1's, in fast and in strict numerics. Interleaved against 0.5.1, the
  T255 day's median step is 3.1 % shorter on a 16 GB sm_120 card; on a
  96 GB sm_120 card T255 and T511 L40 are 3.2 % and 3.3 % shorter.
- Under strict numerics, `GPUWM_OCEAN_FAST_CUDA=1`,
  `ARWEN_OCEAN_MIXED_PREC=1` and `ARWEN_GLOBAL_TURBO=1` are refused by name
  on every grid.
- The engine seam (the files `gpuwm-global doctor` checks) is pinned at
  gpuwm 3.0.12; it was pinned at 3.0.9. The T255 day gives the same
  checkpoints on both engines.

## Fixed

- **`render` and `export` of a finished run no longer decode the
  analysis.** A run leaves `arwen-global-render-context.npz` beside its
  checkpoints (its terrain, its forecast clock and the config's hash; the
  checkpoints are unchanged), and `render`, `export`, `export-parent` and
  `export-mapped-parent` read it instead of rebuilding the model from the
  0.25 degree analysis. Before, a host with less free memory than one
  GDAS source time needs (4.76 GB) ended the README's `go` in a traceback
  after the forecast had finished, with no pictures. The tapes are the
  same bytes. Without the file (a run of 0.5.1 or earlier) the doors
  rebuild as before and say why.
- A door that must decode the analysis and finds too little free memory
  prints one line and exits 6, with no traceback; from `go` after a
  finished forecast the line says the forecast is complete and names
  `gpuwm-global render`.
- `gpuwm-global ocean run` says that it resumes from the newest
  `state-*.npz` in its `--out` (the default, bit for bit the run that was
  not stopped), and `--fresh` starts over.
- The coupled ocean's ice thickness is capped at 50 m where it is handed
  to the atmosphere and its tapes (Known issues); below the cap nothing
  changes.
- A run with an experimental fast part on says so on the console; `doctor`
  says whose CUDA runtime its `cuda runtime` row reports.
- The coupled-ocean page's case command carries `--ocean-only`, which
  gpuwm-ocean 0.1.1 needs (without it, `gpuwm-ocean init` stops on
  `pygrib`, which none of its extras installs), and says what the flag
  leaves out. The dynamic-ocean page gives the commands for its
  climatology and Q-flux files. The README's links point at this release.
- **The 1 degree tripolar ocean no longer grows a 4-7 m/s surface jet in
  the Canadian Arctic Archipelago.** Over 30 days from 2026-10-15 (a 16 GB
  sm_120 card), 0.5.1 drove a jet through Jones Sound near 76N from day 10,
  3.5 m/s at the surface by day 13 and 6.6 m/s by day 18; 0.5.2's fastest
  surface current anywhere is 1.34 m/s on any day, and 0.71 m/s in the
  archipelago. The mean SST error against OISST v2.1 is the same in both
  (-0.20 K on day 1, -0.17 K on day 30). The 1 degree tripolar grid (any
  tripolar grid coarser than the quarter degree) now adds the Laplacian
  Smagorinsky viscosity (`visc_smag` 2.0), read from the grid file: in the
  ocean-only run, in the dynamic coupled door (which takes the 1 degree
  tripolar grid as `dynamic_grid_kind = "tripolar_025"`; there is no
  `"tripolar_1deg"` kind) and in the exchange stepper. The quarter degree
  is unchanged.
- A resumed ocean run with the 5-category sea ice is the uninterrupted run:
  the frazil the last ocean step formed is kept in `ice-state.npz`, and the
  SSS restoring target is taken at its cache slot's own time.
- New sea ice in fresh coastal water no longer grows without bound: ice
  formed at the base and as frazil takes at most half the water's salinity
  (a fixed 7 and 4 psu grew tens of kilometres of ice in one step in water
  fresher than that), in the array code and the fused kernel alike.
- Three tests that failed outside the one setting they were written in: the
  engine-seam test beside any engine but the pinned one, the orographic
  drag test when run alone, and the fused sea-ice test's brackish case on a
  24 GB sm_89 card (it judged rounding against an exactly zero reference).

## Known issues

- On gpuwm 3.0.8 to 3.0.11, which the package still admits,
  `gpuwm-global doctor` exits 1 naming the 12 engine-seam files that moved
  before 3.0.12; runs are not refused (the T127 day on gpuwm 3.0.8 gives
  every checkpoint array of the same day on 3.0.12).
- `ARWEN_OCEAN_MIXED_PREC=1` at the quarter degree has been run for 30 days
  only on a 96 GB sm_120 card (no smaller card holds that run); its first
  form grew a sea-level dipole at the tripolar join row there, the released
  form keeps sea level within 0.03 m of the binary64 step.
- Sea ice of near-zero concentration carries an unphysical mean thickness
  in a coupled run. After 72 hours with `--coupled-ocean` on the 1 degree
  case (the T255 day, a 16 GB sm_120 card), the ocean's own state holds
  176 cells at 1e-3 to 1e-2 concentration up to 11.1 m; 289 cells at 1e-6
  to 1e-3 up to 3,430 m (median 34.8 m, at most 1.2 cm of ice per cell
  area); and 5,810 cells at 1e-6 or less reaching 6e293 m. The atmosphere
  is handed a thickness only above 1e-3 concentration (11.09 m at most on
  the tape), now capped at 50 m, and its ice physics reads it clipped to
  0.1 to 5 m. Through `OceanStepper(sea_ice="mevp")` one cell reached
  46.6 m after five days.
- The 1 degree tripolar ocean-only run with the 5-category sea ice
  (opt-in) draws thin straight streaks of lower concentration across the
  Pacific side of the Arctic pack from day 15 (along grid row j = 232
  near 74.4-75.4N 216-223E, 0.62 to 0.79 against 0.88 to 0.90 beside them;
  and along columns i = 136 and i = 110, the latter near 83N), and its ice
  extent drifts from OISST's over 30 days (north 6.94 to 7.29 million km2
  against OISST's 6.32 to 8.82). Not fixed in this release.
- The adjoint's G3 check (`docs/adjoint.md`) still fails for some
  whole-state and single-field directions of the shipped T42 case, as in
  0.5.1, line for line. Atmospheric sensitivities, those of cloud and rain
  above all, remain unverified.
