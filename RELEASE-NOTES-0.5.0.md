gpuwm-global 0.5.0 (ArWen Global)

ArWen Global 0.5.0 needs `gpuwm>=3.0.8,<3.1`. The adjoint of the
full-physics step and a physics suite ship experimental and opt-in. One
default changes, a defect fix: the top absorber (see CHANGELOG.md, Fixed).

The README's install and quick start, from an empty machine to the drawn
maps of a 24 hour T255 forecast:

```bash
pip install --upgrade "gpuwm-global[gpu-cu13]"
gpuwm fetch-bridges
gpuwm-global fetch-doors
gpuwm-global fetch-analysis --cycle 2026-09-01T00 --out cases/baseline-2026090100
gpuwm fetch-geog
gpuwm-global go arwen_global_gdas_t255_native_sl_si_24h --outdir out/day
```

## New

- `arwen_global.ad` (experimental, opt-in): the adjoint of the full-physics
  step for one physics suite on the semi-Lagrangian core in float32, real
  analyses included (sea ice, land ice and lakes differentiated; ice cover,
  thickness and snow depth held). Door: `gpuwm-global adjoint-test`.
  The whole-model gradient (`gpuwm-global sensitivity`, `Adjoint.gradient`)
  is open for one-step windows (experimental), checked on a real T127
  analysis; longer windows and cotangents on cloud water or rain are
  refused by name, and so is the `tempo_edmf` suite's gradient (its
  derivatives run in `adjoint-test`). Page: `docs/adjoint.md`.
- `arwen_global_adjoint_t42_l40`: the T42 L40 case those doors run on.
- Derivative-only options for the adjoint (experimental, opt-in):
  `--cloud-fraction held`, `--pbl-top-width`, `--convection-trigger-width`,
  `--freeze-width-k`, `--microphysics-threshold`.
- `suite = "tempo_edmf"` (experimental, opt-in): RRTMGP, the revised MM5
  surface layer, Noah-MP, SA-TKE-EDMF with the GSL orographic drag, SAS deep
  and NSCV shallow convection, and TEMPO; T127 and T255 L40 from real
  analyses, runs of up to 5 days shown. On gpuwm 3.0.8, days 2 to 5 of a
  T127 run from GDAS 2026-11-20 00Z reflect 2.7 W/m2 less sunlight than
  GOES-East and GOES-West observed on their disks, with total cloud 0.676
  against VIIRS 0.673 and outgoing longwave 2.5 W/m2 high; the stratocumulus
  decks off Peru and Namibia are too thin. Page:
  `docs/arwen-global-tempo-edmf.md`.
- `radiation_cloud_fraction = "thompson2016"` (experimental, opt-in; the
  `tempo_edmf` suite sets it): the radiation's cloud fraction from WRF's
  `icloud = 3` (Thompson et al. 2016), for microphysics that condense only
  at grid saturation.
- `tempo_subgrid_cloud_s` (experimental, opt-in, not in any suite): holds
  boundary-layer and convective cloud water that TEMPO evaporates, for the
  radiation only, with the given lifetime.
- `arwen_global_gdas_t127_tempo_edmf_24h` and
  `arwen_global_gdas_t255_tempo_edmf_24h`: the T127 and T255 days on that
  suite.
- `gpuwm-global run --coupled-ocean CASE_DIR` and `[ocean] mode =
  "coupled_ocean"` (experimental, opt-in; T127 L40 with a 1 degree real-Earth
  ocean, run under `suite = "tempo_edmf"`; useful from about day 10): the
  atmosphere coupled to the gpuwm-ocean ocean and
  sea ice, installed as `gpuwm-global[ocean]` (which pulls `recast-woof-ocean`;
  coupling interface revision 2:
  one surface balance over sea ice, every ocean column the ocean grid
  touches coupled). No derivative of the coupled run in this release. Page:
  `docs/ARWEN_GLOBAL_COUPLED_OCEAN.md`.
- `land_surface = "noahmp"`, `cumulus = "gfs_sas"`,
  `shallow_cumulus = "nscv"`, `orographic_drag = "gsl"` and
  `tempo_cloud_optics = "thompson"` as options of their own (experimental,
  opt-in).

## Changed

- The engine floor is gpuwm 3.0.8, and the engine files the carried physics
  reaches are re-pinned there. 3.0.8 carries what the `tempo_edmf` suite
  needs (the convection's own cloud for the radiation), and the `tempo_edmf`
  adjoint is written from 3.0.8's TEMPO; 3.0.7 added `gpuwm.ad`, which the
  adjoint needs.
- The component order a native suite reports names the land model, boundary
  layer and microphysics that run.

## Fixed

- The cumulus rain check no longer refuses a step from a start far from
  balance for the float32 rounding of its own update.
- A run whose physics carries an integer plane (a `tempo_edmf` run) can be
  restarted from its own checkpoint, byte for byte.
- The `tempo_edmf` suite's T255 day completes on a 16 GB card on gpuwm 3.0.8.
  It stopped out of memory after its first step: the engine keeps two scheme
  workspaces on the card between calls, and the suite now gives them back
  after each call.
