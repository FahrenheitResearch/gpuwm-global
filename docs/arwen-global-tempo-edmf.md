# The `tempo_edmf` physics suite (experimental, opt-in)

`tempo_edmf` is a named physics suite of the native column suite. It is
**off by default** and **experimental**: no default changed, every config
0.4.0 shipped keeps its config hash, and no forecast skill is claimed for it.

## Turning it on

The switch is one option in a config's `[physics]` table, the way every
physics choice of this package is made:

```toml
[physics]
mode = "arwen-native"
native_adapter_name = "arwen-cuda-column-suite-v1"
native_adapter_options = { acknowledgement = "device-pending-arwen-native-physics-v1", suite = "tempo_edmf", dx_m = 104200.0 }
```

Two shipped days carry it and resolve by bare name:

```bash
gpuwm-global go arwen_global_gdas_t127_tempo_edmf_24h --outdir out/t127-tempo-edmf
gpuwm-global go arwen_global_gdas_t255_tempo_edmf_24h --outdir out/t255-tempo-edmf
```

Each is the default day of its truncation (`..._native_sl_si_24h`) with the
physics replaced by the suite and nothing else changed. In Python the same
switch is the same key:

```python
from arwen_global.physics.native_options import NativePhysicsOptions
from arwen_global.constants import NATIVE_PHYSICS_ACKNOWLEDGEMENT

options = NativePhysicsOptions.from_mapping(
    {"acknowledgement": NATIVE_PHYSICS_ACKNOWLEDGEMENT, "suite": "tempo_edmf"})
```

The suite is a row of `arwen_global.physics.physics_suites.PHYSICS_SUITES`: a
name for a set of native options. It fills those options in, and they run
through the same path a config that spelled them one by one would run
through. Restating a member at the suite's own value is admitted; at another
value (for example `suite = "tempo_edmf"` with `pbl = "ysu"`) the config is
refused by name. An unknown suite name is refused with the list of suites.

## What it contains

In call order (the component order a receipt reports):

| Slot | Option the suite sets | Scheme | Where the code is |
|---|---|---|---|
| radiation | `radiation = "rrtmgp"` | RRTMGP | carried in this package (as in the default) |
| surface layer | `surface_layer = "sfclay"`, `sfclay_option = 1` | revised MM5 surface layer | carried (as in the default) |
| land | `land_surface = "noahmp"` | Noah-MP, WRF's driver and land model, tables of WRF v4.6.1 | engine: `gpuwm.core.noahmp_runtime` |
| boundary layer | `pbl = "satmedmf_fp64"` | SA-TKE-EDMF in double precision | engine: `gpuwm.core.satmedmf` (as for 0.4.0's `satmedmf_fp64`) |
| orographic drag | `orographic_drag = "gsl"` | the GSL drag suite, WRF `gwd_opt = 3` | engine: `gpuwm.core.terrain_drag.launch_gwdo_gsl` |
| non-orographic drag | `nonorographic_gwd = "none"` | none | - |
| deep convection | `cumulus = "gfs_sas"`, `sas_pgcon = 0.55`, `sas_shalconv = 0` | SAS, WRF `cu_physics = 94`, its own shallow branch off | engine: `gpuwm.core.sas.GfsSas` |
| shallow convection | `shallow_cumulus = "nscv"` | NSCV, WRF `shcu_physics = 4`, after the deep scheme | engine: `gpuwm.core.shcu_nscv` |
| microphysics | `microphysics = "tempo"` | TEMPO v3.2.5 | engine: `gpuwm.core.tempo_runtime` (as for 0.4.0's `tempo`) |
| cloud optics | `tempo_cloud_optics = "thompson"` | the radiation's Thompson-family cloud optics for TEMPO (`mp_physics = 8`) | carried (`core.rrtmgp`) |
| convective cloud | `radiation_convective_cloud = "samf"` | the deep convection's own cloud water and cover handed to the radiation, as NOAA's SAMF does | carried (`core.cldfra3`), engine `GfsSas.convective_cloud` (gpuwm 3.0.8) |
| cloud fraction | `radiation_cloud_fraction = "thompson2016"` | the Thompson family's cloud fraction for the radiation, WRF `icloud = 3` (Thompson et al. 2016) | carried (`core.cldfra3`) |

Each of `land_surface = "noahmp"`, `orographic_drag = "gsl"`,
`cumulus = "gfs_sas"`, `shallow_cumulus = "nscv"`,
`tempo_cloud_optics = "thompson"` and `radiation_cloud_fraction =
"thompson2016"` is also an option on its own; the suite is the combination
with a name.

How they are coupled here (`arwen_global/physics/native_runtime.py`):

- **Noah-MP** runs on land columns only. Open water, sea ice and frozen
  land keep this package's own frozen-surface and lake steps, and their
  columns are restored after the Noah-MP call. Its options are fixed:
  `dveg = 4`, `opt_run = 3`, `opt_crop = 0`, `opt_irr = 0`, `opt_tdrn = 0`,
  `opt_soil = 1`. Its first call runs the engine's cold start; a soil-water
  clamp in that cold start is booked to the outflow ledger, so the water
  books stay closed. Its runoff and store changes are booked as Noah's are.
  It owns the land screen-level temperature and humidity. It is forced as
  WRF's driver forces it: the deep scheme's rain as `RAINCV`, the shallow
  scheme's as `RAINSHV` and the microphysics' as `RAINNCV`, each carried in
  its own land bucket between land calls.
- **SAS** is called every step (`cudt = 0`). Its rain is booked from the
  water the column lost, as the other cumulus schemes' rain is.
- **NSCV** runs after the deep scheme and reads its rain; its rain is booked
  the same way.
- **The GSL drag** is added to the boundary layer's momentum tendencies,
  reading the boundary layer's top level and height and the surface layer's
  bulk Richardson number.
- **Cloud optics.** The radiation picks its cloud optics from the
  `mp_physics` the native config hands it. 0.4.0's TEMPO route hands it 10
  (Morrison-family optics) and still does; `tempo_cloud_optics = "thompson"`,
  which the suite sets, hands it 8, the Thompson family's, TEMPO's own. The
  engine's SAS and NSCV read the same number for their cloud species, and
  8 and 10 give them the same answer.
- **Cloud fraction** (`radiation_cloud_fraction = "thompson2016"`, which the
  suite sets; default `"xu-randall"`). The default fraction is WRF's
  `icloud = 1` (Xu and Randall 1996): a layer is cloudy only where the
  microphysics holds condensate. TEMPO, like Thompson, condenses only when
  a whole grid cell saturates, which at 50 to 100 km a moist subtropical
  boundary-layer top rarely does, so the suite radiated the stratocumulus
  decks as clear sky. The option radiates WRF's own `icloud = 3`, the
  fraction WRF pairs with the Thompson family (Thompson, Tewari, Ikeda,
  Tessendorf, Weeks, Otkin and Kong 2016, Atmos. Res. 168, 92-104):
  overcast where the microphysics holds condensate, otherwise a fraction
  from relative humidity above a threshold that depends on the grid length
  and on land or water (0.85 over water and 0.77 over land at these grid
  lengths, as WRF computes it from `dx_m`), and cloud water or ice handed to
  the radiation for a partly cloudy layer that holds too little. The model's
  own water is never touched: as in WRF, the added condensate exists for the
  radiation only. It is a transcription of WRF v4.6.1
  `module_radiation_driver.F` (`cal_cldfra3`, `find_cloudLayers`,
  `adjust_cloud*`, lines 4003-4469, with Thompson's saturation functions
  `RSLF`/`RSIF`) and of the radii WRF's RRTMG gives that condensate
  (10.5 um liquid over water, 7.5 over land, the temperature table for ice;
  `module_ra_rrtmg_sw.F:10780-10827`), in `core/cldfra3.py`.
- **Convective cloud** (`radiation_convective_cloud = "samf"`, which the
  suite sets; default `"none"`). SAS hands its condensate to the grid only
  at cloud top, and TEMPO evaporates what lands in an unsaturated cell in
  the same step, so the suite's tropical cloud held almost no liquid (3 to
  13 g/m2 over the tropical oceans against 85 to 154 in the AMSR2
  retrievals of the same days). The option hands the radiation the
  convection's own cloud the way NOAA's SAMF scheme diagnoses it for its
  radiation: the updraft's suspended condensate `etah qlk g/dp`, times the
  cloud-base mass flux and the step, on the cloud layer of a column that
  rained, and the cover `0.04 ln(1 + 675 eta xmb)` capped at 0.6
  (ccpp-physics `samfdeepcnv.f`, Apache-2.0). The water is split ice and
  liquid by SAS's own rule for its detrained condensate (ice below
  233.16 K, water above 263.16 K) and the cover joins the layer's fraction
  as an independent part. It is read by the radiation only: the model's
  water is never written (`cldfra3.add_convective_cloud`). It needs the
  engine's SAS to diagnose that cloud (`GfsSas.convective_cloud`, gpuwm
  3.0.8); an engine without it is refused by name at the first call.
- **Water TEMPO creates** (`tempo_water_closure = "trim"`, which the suite
  sets; default `"none"`, 0.4.0's TEMPO route). TEMPO v3.2.5's rain-snow
  collection below freezing caps the rain it takes at the rain there is, and
  its budget limiter scales the rain sink again, but the snow and graupel
  made of that rain are not scaled with it (upstream `main.F90:2604-2692`;
  gpuwm 3.0.7's TEMPO follows it, as 3.0.8's does under
  `tempo_rain_snow_limiter = "upstream"`; 3.0.8's default in fast numerics
  scales the whole collection). A column with heavy rain under heavy
  snow then gains frozen water no species lost. One T127 forecast from the
  GDAS 2026-11-20 00Z analysis met it over land in the tropics after
  4.5 days: single calls created 21, 42 and 101 kg/m2, the surface reservoir
  paid, and the run stopped at "native physics water closure exceeds the
  explicit surface reservoir". With the closure, a call that creates more
  than its own pricing gap (5 % of its precipitation plus 0.01 kg/m2) gives
  the excess back out of that call's snow and graupel gains, one factor per
  column; every other column keeps the kernel's bytes. The heat released
  freezing the removed water stays (an energy departure of at most the
  latent heat of fusion of the removed water). The call's largest trim and
  the number of columns trimmed are in each call's diagnostics
  (`maximum_tempo_water_trimmed_kg_m2`, `tempo_water_trimmed_columns`).

## What it needs from gpuwm

**This release's own pin, `gpuwm>=3.0.8,<3.1`; the suite is measured on
gpuwm 3.0.8.** It needs three things 3.0.8 adds: GFS SAS's and NSCV's
convective cloud handed to the radiation (`GfsSas.convective_cloud`,
`launch_shcu_nscv(convective_cloud=True)`; without them the suite is refused
by name), an SA-TKE-EDMF launch workspace that narrows when the card cannot
give it in one piece (without it the T255 day stopped out of memory on a
16 GB card), and TEMPO's closed collection limiters, which its clouds were
measured with. On gpuwm 3.0.7 the suite is refused by name at its first
call.

| Option | Engine module | Symbols called |
|---|---|---|
| `land_surface = "noahmp"` | `gpuwm.core.noahmp_runtime` | `NoahmpRuntimeParameters`, `NoahmpSolarGeometry`, `SurfacePrecipitationForcing`, `noahmp_cold_start`, `noahmp_lsm_step`, the `NOAHMP_STATE_*` and `NOAHMP_DIAGNOSTICS_2D` name lists |
| `pbl = "satmedmf_fp64"` | `gpuwm.core.satmedmf` | `run_device`, `recover_physics_rates` |
| `orographic_drag = "gsl"` | `gpuwm.core.terrain_drag` | `launch_gwdo_gsl`, `gsl_kpblmax` |
| `cumulus = "gfs_sas"` | `gpuwm.core.sas` | `GfsSas` |
| `shallow_cumulus = "nscv"` | `gpuwm.core.shcu_nscv` | `launch_shcu_nscv` |
| `microphysics = "tempo"` | `gpuwm.core.tempo_runtime` | `TempoRuntime`, `TempoConfig` |

A run on an engine that lacks any of them is refused by name before any
state is allocated, naming the module, the symbol and the engine to install
(`physics_suites.refuse_missing_engine`).

The engine's boundary-layer fix for a physics call less frequent than the
step (gpuwm `fix/308-satmedmf-positive-bldt`) is not needed: this package
calls the boundary layer every model step at the model step.

## Memory

The door's sizer prices the suite's own device bytes beyond the default
column suite on top of what the default suite's plan is priced at,
including a completed run's measurement of that plan: a fixed part
(`PhysicsSuite.device_fixed_bytes`, 2,605,000,000 bytes: the engine bounds
TEMPO's column work area and SA-TKE-EDMF's launch workspace by bytes) and a
per-level part (`device_arrays_per_level`, 3.06 float32 arrays per grid
point and level), held whole at every band count. Both were solved through
the measured pool live peaks of the GDAS 2026-11-20 00Z days at one band
with nothing parked (28 Nov 2026):

| Shape | Measured | Default suite's plan | Door prices |
| --- | --- | --- | --- |
| T127 L40 (a 24 GB sm_89 card) | 4,786,991,616 | 4,769,118,740 (model) | 7.41e9 |
| T255 L40 (a 16 GB sm_120 card) | 9,940,865,024 | 7,191,547,904 (row) | 9.94e9 |
| T255 L127 (a 32 GB sm_120 card) | 19,654,412,800 | 16,591,554,560 (row) | 19.65e9 |
| T383 L127, four bands, all parked (a 32 GB sm_120 card) | 23,081,519,616 | 21,421,576,192 (row) | 25.06e9 |

Two adapter changes made those figures: SA-TKE-EDMF's columns are packed,
launched and unpacked per chunk instead of converting the whole grid to
float64 first, and on a one-band run TEMPO's column work area is handed back
after every call instead of being held to the end of the run (T255 L40:
14,270,379,520 bytes before both, 12,406,361,600 after the first; every
checkpoint array byte-identical). T255 L40 fits a 16 GB card at one band
(13,690 MiB of card). On a banded run the area is held once per run, as the
engine holds it: handed back there, each band's call asked for it whole
again (3,949,448,576 bytes at 127 levels) from a pool that had split the
space, and T383 L127 at eight bands ran out of a 32 GB card after step 12.
On a plan whose default-suite row records the card it took, the suite is
priced at no less than that card plus its own bytes. Through the door on a
32 GB card: T255 L127 at one band, 23,248 MiB and 5.652 s a step; T383 L127
at four bands with every slice parked, 30,098 MiB and 9.182 s a step.
The figures above were measured before the gpuwm 3.0.8 pin (the 3.0.7 packet).
gpuwm 3.0.8's SA-TKE-EDMF and NSCV keep their launch workspace on the card between
calls; the suite gives it back after each call (`native_runtime.release_engine_workspace`).
Without that the T255 L40 day stopped out of memory after its first step on a whole 16 GB
card (14.64 GiB in use when the card refused 360 MiB); with it the day completes, peaking
at 14.01 GiB in use (pool 14.81 GiB) before the per-chunk packing and TEMPO's release.
On gpuwm 3.0.8 the 24 h T255 L127 day (`arwen_global_gdas_t255_l127_tempo_edmf_24h`, GDAS
2026-11-20 00Z, one band with nothing parked, a 32 GB sm_120 card to itself) read
22,472,993,792 bytes live, 26,032 MiB of card and 3.156 s a step, status pass
(docs/arwen-global-l127.md). The 40-level T255 day through `gpuwm-global run
arwen_global_gdas_t255_tempo_edmf_24h` with no plan flags, gpuwm 3.0.8, 24 h from
the same start, on a 16 GB sm_120 card: one band, nothing parked, status pass,
1.396 s a step, 10,761,908,224 bytes live, 14,864 MiB of card (the code before the
per-chunk packing and the hand-back: 15,044,524,544 live, 15,580 MiB, 1.471 s). Its
1,413 checkpoint arrays are byte-identical to that code's (compared on a 32 GB
sm_120 card).

## Known limits

- **The GSL drag's statistics are stand-ins.** WRF's `gwd_opt = 3` reads a
  large-scale set of sub-grid statistics for its large-scale drag and flow
  blocking, and a small-scale set for its small-scale drag and turbulent
  orographic form drag. `gpuwm-global statics --orographic` builds one set,
  the 10-arc-minute set the KIM drag reads. Until the statics build the GSL
  sets, the large-scale part reads that set, and the small-scale part reads
  it with its variance times 0.35
  (`physics.orographic_drag.GSL_SMALL_SCALE_VARIANCE_STANDIN`). The factor
  has no source in the literature or in WRF. The engine names the GSL sets
  (`gpuwm.static.orographic.GSL_LS_FIELDS` and `GSL_SS_FIELDS`, from
  WPS_GEOG's `orogwd3_10m`); building them into this package's statics is
  the fix.
- **Runs past about four days rest on the suite's water closure until the
  engine's TEMPO fix is in.** Below freezing, TEMPO's collection of rain by
  snow moves rain into snow and graupel in three parts that sum to zero;
  when its rain-depletion limiter scales the rain part down, the snow and
  graupel parts are not scaled with it, so the call adds water. It matters
  where heavy rain meets heavy snow just below 0 C: at T127 L40 from GDAS
  2026-11-20 00Z, in one land column at 16.4 S 53.4 W (108 to 110 h), one
  TEMPO call made 12 to 35 kg/m2 of water, and without a closure the run
  stopped at 111 h with `native physics water closure exceeds the explicit
  surface reservoir`. On gpuwm 3.0.7 the suite's `tempo_water_closure =
  "trim"` (above) takes the created water back: the same start then runs
  the whole 5 days and no call gains more than 5 kg/m2. The cause is fixed
  in the engine's TEMPO in gpuwm 3.0.8 (the rain-snow and rain-ice
  collections scaled whole); on that engine the closure is expected to trim
  nothing and its diagnostics say how much it trimmed (the T255 24 h day on
  gpuwm 3.0.8: 16 readings, largest trim 0 kg/m2; the 4.5-day case above has
  not been rerun on 3.0.8). Scope of what was
  run: T127 L40 for 5 days and T255 L40 for 2 days, from GDAS 2026-11-10
  and 2026-11-20 00Z. Longer runs have not been made.
- **A run continues from its own checkpoint** (`gpuwm-global run
  --restart`), byte for byte: T127 L40 restarted at step 288 matched the
  uninterrupted run at steps 360 and 432 in all 334 arrays. Before this
  release the reader turned Noah-MP's integer snow-layer count into a float
  and the first step after a restart was refused.
- **SA-TKE-EDMF in double precision** is the proof route of 0.4.0's
  boundary layer. It is the slower of the two.
- **Reflected sunlight is near observed on gpuwm 3.0.8** (the suite as shipped: the
  `thompson2016` cloud fraction, the deep and shallow convection's own cloud handed to the
  radiation, and gpuwm 3.0.8's TEMPO, whose droplets honour the aerosol-aware flag being off).
  Against the same days' GOES-East and GOES-West reflected shortwave (about 37 % of the globe),
  NOAA's daily outgoing longwave record and the NOAA-20 VIIRS cloud mask, from GDAS 2026-11-10
  and 2026-11-20 00Z, model minus observed:

  | | 10 Nov | 20 Nov |
  |---|---|---|
  | T255 L40, day 2, reflected shortwave on the GOES disks | +0.9 W/m2 | +2.2 W/m2 |
  | T127 L40, days 2-5 | +1.3 W/m2 | -2.8 W/m2 |
  | tropics (T255 / T127) | -3.6 / -3.7 | +1.7 / -3.2 |

  The T127 20 Nov run repeated on gpuwm 3.0.8 as packaged (the table's runs carried its
  changes as patches) gives -2.7 W/m2 on the GOES disks, -3.0 in the tropics, total cloud 0.676 against
  VIIRS 0.673 and outgoing longwave 240.3 against 237.8.

  Total cloud 0.68 to 0.71 against VIIRS 0.67 (the tropics 0.07 to 0.10 too cloudy); outgoing
  longwave 1 to 3 W/m2 high. Before these changes the suite reflected about 30 W/m2 too little.
  Known and not tuned: the Peru stratocumulus deck runs from 27 W/m2 too dim to 56 too bright
  depending on date and resolution; the east-Pacific cold-tongue cloud is too thick (surface
  sunlight 60 to 71 W/m2 low at the TAO buoys, T255 20 Nov); some trade cumulus is counted by
  both the shallow scheme and the grid. On gpuwm 3.0.7 (this release's floor before 3.0.8) the
  suite's clouds rain out and it reflects about 80 W/m2: it needs gpuwm 3.0.8.

  Before the cloud fraction, tropical land was 1.4 to 2.4 K warm at 2 m
  from day 1 and the tropical lower troposphere warmed about 0.9 K at 850
  hPa by day 4 to 5 (not re-measured since). Precipitation (2.6 to 3.0
  mm/day) and the large-scale flow (500 hPa height and sea-level pressure
  errors against the analyses) are of the default suite's kind and size.
  Precipitable water falls about 0.07 kg/m2 a day below the analyses.
- **Snow cover at the start.** Noah-MP's cold start raises the northern
  hemisphere's snow-covered area by 32 to 38 % in the first 12 hours of a
  GDAS start; which value is right has not been judged against observed
  cover.
- **Speed.** At T127 L40 on one 24 GB sm_89 card the suite takes 0.385 s a step,
  2.0 times the default suite's 0.192.
- **No derivative of it ships.** No code in this release differentiates
  Noah-MP, SAS, NSCV, the GSL drag or TEMPO; the package's adjoint (0.5.0)
  refuses the suite, and a shallow convection scheme, by name.
- **No skill is claimed.** The suite is judged against analyses and
  observations as it is run; what has been measured is recorded with the
  run that measured it, not on this page.

## Licences

This package carries none of the suite's engine code; it calls the engine,
under the engine's NOTICE (this package's `NOTICE` names each scheme). The
Noah-MP here is the engine's port of WRF's own Noah-MP (`module_sf_noahmpdrv.F`
and `module_sf_noahmplsm.F`, tables of WRF v4.6.1), under WRF's
public-domain terms. It is not the separately licensed Noah-MP v5.
