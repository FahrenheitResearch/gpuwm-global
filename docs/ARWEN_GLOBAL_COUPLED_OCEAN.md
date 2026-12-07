# ArWen Global with a coupled ocean and sea ice (experimental, off by default)

`[ocean] mode = "coupled_ocean"` (or `--coupled-ocean CASE_DIR` on `gpuwm-global run`) couples
ArWen Global's atmosphere to the **gpuwm-ocean** ocean and sea-ice model: a hydrostatic
primitive-equation ocean on 30 levels with a split-explicit free surface and K-profile mixing,
and elastic-viscous-plastic sea ice with a four-layer column, on a real-Earth 1 or 0.25
degree grid (gpuwm-ocean 0.1.0 refuses 0.5 degree by name).

- **Off by default.** Without the mode or the switch a run is byte for byte what 0.4.0 runs,
  and every shipped configuration keeps its 0.4.0 hash.
- **One ocean.** ArWen Global carries only the atmosphere's side of the coupling
  (`arwen_global/ocean_coupled/`). The ocean, its kernels and derivatives, its real-Earth case
  builder and its conservative remap are the gpuwm-ocean package (on PyPI as
  `recast-woof-ocean`; import `gpuwm_ocean`, command `gpuwm-ocean`), reached through its
  documented coupling interface (`gpuwm_ocean.coupling`, interface version 1, revision 2 or
  later: revision 2 takes the atmosphere's own surface balance over sea ice). Install it with
  `pip install "gpuwm-global[ocean]"`.
- **Refused by name** when gpuwm-ocean is not installed or is older than that interface, when
  the case folder is not a gpuwm-ocean case, on more than one card, off the card
  (`backend = "numpy"`), with a physics mode other than `arwen-native` (no other mode writes the
  surface fluxes the ocean is driven by), when the run's physics writes no `swdown`, `glw`, `hfx` or
  `qfx` or none of the air state (`t2`, `q2`, `u10`, `v10`, precipitation, surface pressure: no
  constant stands in for one), when the case's start day (`case.json`) is not the atmosphere's,
  when the coupling window is not a whole number of model and ocean steps, and when the ocean
  step is over the grid's step limit (below).
- **Stopped before the atmosphere sees it:** an ocean that goes non-finite, or whose top level
  leaves -5 to 45 C, ends the run at that window with the array and its row and latitude named;
  nothing of it is handed to the atmosphere.
- Experimental: its SST and sea ice are checked against the OISST analysis over 15 days (Scope:
  a cold drift, from a cold start); the coupled ocean is the gpuwm-ocean model as that package
  ships it.

## Use

From a fresh install to a finished coupled run, in order: the atmosphere is the README's T255 day
(GDAS 2026-09-01 00Z) run for 72 hours, and the ocean and sea ice start on the same day.

```bash
pip install "gpuwm-global[gpu,ocean]"
gpuwm fetch-bridges
gpuwm-global fetch-doors

# the atmosphere's start (the README's day) and the land surface's source data
gpuwm-global fetch-analysis --cycle 2026-09-01T00 --out cases/baseline-2026090100
gpuwm fetch-geog

# a real-Earth ocean and sea-ice start for the same day (public NOAA data, no login)
gpuwm-ocean fetch --date 2026-09-01 --ocean-only
gpuwm-ocean init --date 2026-09-01 --res 1 --ocean-only --out cases/ocean-1deg
```

Then save the config below as `coupled-t255-72h.toml`. It is the shipped
`arwen_global_gdas_t255_native_sl_si_24h` (`gpuwm-global configs` lists it) without its comments, with
two lines changed: `name`, and `duration_s` from 86400 to 259200 (72 hours). Its `analysis_grib` is the
file `fetch-analysis` wrote above, and its start (`start_time_utc`) is the ocean case's day; a case built
for another day is refused by name.

```toml
[arwen_global]
schema = "gpuwm.arwen-global-run/v1"
name = "arwen-global-gdas-t255-native-sl-si-72h-coupled"
acknowledgement = "research-only-arwen-global-v1"
backend = "cupy"
precision = "float32"

[grid]
truncation = 255
dealias_factor = 1.5

[time]
dt_s = 300.0
duration_s = 259200.0
output_interval_s = 10800.0
integrator = "sl_si"
minimum_fold_determinant = 0.2

[semilag]
quasi_monotone = true
trajectory_iterations = 3

[vertical]
coordinate = "surface_stretched"
nlev = 40
p_top_pa = 100.0

[initial]
mode = "analysis"
analysis_grib = "cases/baseline-2026090100/gdas.t00z.pgrb2.0p25.f000"
analysis_mapping = "gdas-global"
surface_water_kg_m2 = 500.0

[physics]
mode = "arwen-native"
native_adapter_name = "arwen-cuda-column-suite-v1"
native_adapter_options = { acknowledgement = "device-pending-arwen-native-physics-v1", start_time_utc = "2026-09-01T00:00:00Z", radiation = "rrtmgp", radiation_interval_s = 3000.0, radiation_column_chunk = 12500, radiation_validation_mode = "fused", surface_layer = "sfclay", sfclay_option = 1, land_surface = "noah", land_surface_interval_s = 300.0, pbl = "ysu", ysu_topdown_pblmix = 1, microphysics = "morrison", morr_rimed_ice = 1, dx_m = 52100.0, orographic_drag = "kim-gwdo" }

[diffusion]
enabled = true
order = 16
e_folding_time_s_at_truncation = 720.0
preserve_degree = 1

[semi_implicit]
enabled = true
weight = 1.0
off_centring_weight = 0.55

[repair]
mass_fixer = true
water_fixer = true
positivity_repair = true

[gates]
transform_roundtrip_relative_linf = 1.0e-6
transform_parseval_relative_error = 5.0e-7
mass_relative_drift = 1.0e-4
total_water_relative_drift = 1.0e-3
physics_water_repair_max_step_kg_m2 = 0.010498046875
```

Then the statics for its grid, the coupled run (the switch, on any run whose physics is arwen-native)
and its maps:

```bash
gpuwm-global statics coupled-t255-72h.toml
gpuwm-global run coupled-t255-72h.toml --coupled-ocean cases/ocean-1deg --outdir out/coupled
gpuwm-global render out/coupled --outdir out/coupled-maps --products var:wrf_sst,var:wrf_iceconc,var:wrf_ssh,mslp_10m_winds,2m_temperature
```

Another day works the same way: `fetch-analysis --cycle YYYY-MM-DDT00` for that day, the config's
`analysis_grib` and `start_time_utc` set to it, and the ocean case built with `--date YYYY-MM-DD`.

`--ocean-only` is needed with gpuwm-ocean 0.1.1, and it is the case this door runs from. What it leaves
out of the case:

- the GFS air slab (2 m air temperature and humidity, 10 m wind, surface pressure, downward short and
  long wave and precipitation on gpuwm-ocean's own icosahedral mesh), and the four GFS files `fetch`
  downloads for it. Only gpuwm-ocean's own standalone coupled run reads the slab. This door takes its air
  from ArWen's atmosphere and never opens it;
- the GFS rule for the ice's starting skin temperature, min(GFS 2 m temperature, 271 K), with the ice's
  layer temperatures running from it to -1.8 C. The flag puts the skin at 266.15 K in the north and
  270.15 K in the south instead. For 2026-09-01 at 1 degree this touched the 4,817 ice cells: the GFS rule
  gives 265.0 to 271.0 K in the north (mean 270.6) and 231.6 to 271.0 K in the south (mean 256.8). From
  the first step the ice's skin answers the atmosphere's fluxes either way. The ocean, the sea floor and the
  ice's concentration, thickness and snow are the same bytes with or without the flag.

Without the flag, gpuwm-ocean 0.1.1 decodes the slab with `pygrib`, which none of its extras installs,
and `init` stops with `ModuleNotFoundError: No module named 'pygrib'`. gpuwm-ocean 0.1.2 is to decode
the slab through gpuwm's own GRIB2 reader instead.

The same at 0.25 degree, from the RTOFS analysis, on a 16 GB card (measured 2026-12-01 with a
T127 day: 253 s, a 10.70 GiB live peak). Since 0.5.1 the run door prices the ocean with the
atmosphere (`sizing.coupled_ocean_phase_bytes`): 136 bytes a cell held and 218 more in the coupling
call, so this day is priced at 12.21 GiB of card at eight bands (0.5.0 priced it at 6.43, the
atmosphere alone) and a card with less free is refused before the run starts rather than partway.
`CONFIG.toml` is a config whose start is the case's day (2026-11-08 here), made from that day's
analysis as under "Use":

```bash
gpuwm-ocean fetch --date 2026-11-08 --ocean-only --analysis rtofs
gpuwm-ocean init --date 2026-11-08 --res 0.25 --ocean-only --start rtofs --out cases/ocean-q
gpuwm-global run CONFIG.toml --coupled-ocean cases/ocean-q --latitude-bands 8 --host-spill off --outdir out/coupled-q
gpuwm-global render out/coupled-q --outdir out/coupled-q-maps --products var:wrf_sst,var:wrf_iceconc,var:wrf_ssh
```

In the TOML:

```toml
[ocean]
mode = "coupled_ocean"
coupled_case = "cases/ocean-1deg"
coupled_interval_s = 1800.0   # the coupling window (a whole number of model steps)
coupled_dt_ocn_s = 900.0      # the ocean step (the window is a whole number of them)
coupled_ocean_rivers = "routed"  # the default; "table": the case's river table (River water, below)
```

**The ocean step limit.** The ocean's tracer and momentum steps are explicit, so its step is
limited by its narrowest wet cell (the rows under the closed polar cap): `coupled_dt_ocn_s` may
be at most `0.5 dx / 2.5 m/s` (a Courant number of 0.5 for a 2.5 m/s current). The fastest
surface currents measured at 1 degree: 2.6 m/s in two 15-day coupled runs; in 72-hour T255 L40 coupled
runs of gpuwm-global 0.5.2, 3.64 m/s at hour 57 from GDAS 2026-09-01 00Z (read every 3 hours) and
3.67 m/s at hour 48 from 2026-11-08 00Z (read at hours 24, 48 and 72), a Courant number of 0.20 at the
900 s step on the narrowest wet cell. gpuwm-ocean smooths rows
narrower than `min(2.5 dt / 0.45, 12 km)` with a conservative high-latitude zonal filter (its
docs), and where the filter acts `dx` is the filter's width instead of the narrowest cell. A
larger step is refused by name (gpuwm-ocean refuses it, and the refusal is said again in this
run's key, `coupled_dt_ocn_s`) with the largest one that fits the window. On the cases
`gpuwm-ocean init` builds (polar cap at 82 degrees): 1 degree, limit 3,287 s (narrowest wet
cell 16.4 km; the 900 s default runs; the filter never acts at 1 or 5 degrees, and a run is
byte for byte the run with it forced off); 0.25 degree (narrowest wet cell 3.9 km): at 600 s
the filter does not act; at 900 to 1,800 s it acts (width 5 to 10 km, limit 1,000 to 2,000 s),
so 1,800 s is admitted. Measured before the filter: the 0.25 degree ocean at an 1,800 s step blew up
within 6 hours on its first wet row under the then 85 N cap (2.5 km cells, a 2.7 m/s current at
3 h); at 600 s and at 300 s it ran 5 days, every window finite (fastest current 3.0 m/s).

In Python:

```python
import dataclasses
from arwen_global.boundary_options import with_coupled_ocean
from arwen_global.config import load_config
from arwen_global.runner import run

cfg = load_config("CONFIG.toml")
cfg = dataclasses.replace(cfg, ocean=with_coupled_ocean(cfg.ocean, "cases/ocean-1deg"))
run(cfg, "out/coupled")
```

The case is named in the run's identity by the SHA-256 of its `grid.bin` and `start.npz`, and
by the gpuwm-ocean version, never by its path.

## What crosses, and when

Every model step the atmosphere's own surface fields are added up; at the end of each window
their means go to gpuwm-ocean's `OceanCoupler.step`, once per ocean step, on the atmosphere's
own Gaussian cells:

| To the ocean | From ArWen Global |
|---|---|
| air temperature, humidity | 2 m `t2`, `q2` |
| wind | 10 m `u10`, `v10` |
| surface pressure | the spectral log surface pressure |
| downward shortwave and longwave | RRTMGP `swdown`, `glw` |
| precipitation | `rainnc + rainc` increments |
| open-water net shortwave | `swdown (1 - albedo)` (leads: albedo 0.08) |
| open-water net non-solar heat | `emissivity (glw - sigma T_skin^4) - hfx - L_v qfx` (leads: `lead_hfx`, `lead_qfx`) |
| open-water wind stress | the YSU surface stress `pbl_surface_stress_n_m2` along the 10 m wind |
| open-water freshwater | precipitation minus `qfx`, plus land runoff (`water_outflow_kg_m2` increments shared among the 64 nearest ocean columns; under `coupled_ocean_rivers = "table"` the ocean's own rivers instead, below) |
| open-water sensible and latent heat up | `hfx`, `L_v qfx` |
| over-ice net surface heat and its slope | the atmosphere's ice tile: `swdown (1 - 0.65) + 0.98 (glw - sigma T_ice^4) - ice_hfx - L_s ice_qfx`, and `d(loss)/dT` (radiation, plus sensible and sublimation through `chs` when the physics writes it) |
| over-ice skin, sublimation, rain, snow, heat up, albedo, stress | the ice tile's top temperature, `ice_qfx`, precipitation as rain (2 m air at or above 0 C) or snow, `ice_hfx`, `L_s ice_qfx`, 0.65, the YSU stress |

The open-water fluxes are per unit area of open water, from the atmosphere's ocean columns; an
air cell the ocean grid touches that is not one of the atmosphere's ocean columns takes them
from the nearest one. **Over sea ice there is one surface balance** (interface revision 2):
gpuwm-ocean's ice thermodynamics takes the atmosphere's ice-tile fluxes above as its surface
forcing, moving its skin with the slope `dq/dT` over the window, instead of computing a second
balance of its own; rain on ice goes through to the ocean, sublimation takes ice and snow mass.
Where the atmosphere's column is not frozen (cover under half) its single water tile's fluxes are
handed over for the ice share too.

Back to the atmosphere after each window, on **every** ocean column of the atmosphere that the
ocean grid touches (0.4.x's candidate held the SST on columns the grid covered less than half
of): the ocean's top-level temperature as the sea-surface skin every step, and the ice
concentration and mean thickness at every window (in a coupled run the sea-ice record is the
coupling window; `[sea_ice] record_interval_hours` is not read). On the atmosphere's frozen
columns the ice's surface temperature, its four layer temperatures and its snow depth are
written into the atmosphere's ice column (`soil_temperature_k`, the land model's `noah_tslb`
and `noah_snowh`; the snow mass `noah_snow` is left to the land model) at the start and after
each window. The wrfout tapes carry `SST`, `SSH`, `UOCE`, `VOCE`, `HBL`, `ICECONC` and
`ICETHICK`.

The ocean state rides in the checkpoint as float64 arrays (`ocean_coupled_state__*`), with the
window's partial sums and the last sea-ice record written, so a restart anywhere continues the
straight run byte for byte (a restart between two sea-ice records re-applies nothing: the
surface it restarts from already carries the record).

## River water (experimental, opt-in)

`[ocean] coupled_ocean_rivers` (or `--coupled-ocean-rivers` on `gpuwm-global run`) says where the
ocean's river water comes from. `"routed"`, the default, is the atmosphere's land outflow shared
among the nearest ocean columns (the table above), with gpuwm-ocean's own river table off: a case
built with `gpuwm-ocean init --runoff dai2017` no longer turns its rivers on by itself, which
counted the same water twice. `"table"` takes the rivers from that case's table (Dai and
Trenberth's monthly discharge for 894 rivers, CC BY 4.0, 883 of them placed on the 1 degree grid by
gpuwm-ocean; its date is each coupling window's midpoint) and hands over none of the routed land
outflow. Each window's
book then carries `rivers_kg`, `rivers_heat_j` (the river water at the top level's temperature),
`land_outflow_not_routed_kg` (the routed water left out, which `runoff_kg` books under the default)
and the ocean's volume change against its surface fresh water plus the rivers
(`ocean_volume_residual_m3`). `"table"` joins the run's identity with the SHA-256 of the case's
`runoff.npz`; it is refused by name for a case with no river table and for a gpuwm-ocean without
river runoff. The default joins nothing, so every coupled hash and checkpoint written before the
key is unchanged.

Measured on T127 `tempo_edmf` coupled to the 1 degree ocean, GDAS and RTOFS starts of 2026-11-08,
15 days, every run on the same card at one latitude band. With the key unset the run is byte for
byte the run before the key (3,930 arrays of 17 checkpoints), and on a case built with
`--runoff dai2017` it is byte for byte the run on the same case built without it. Under `"table"`
the rivers brought 0.227 cm of global mean sea level, and the routed outflow left out was 0.189 cm
(`"routed"` handed over 0.190 cm in its 15 days); the ocean's volume change matched its surface
fresh water plus the rivers to 2e-14 of the change. Sea-surface temperature between 60S and 60N
against OISST: RMSE 0.50 / 0.63 / 0.81 K at days 5 / 10 / 15 under both `"table"` and `"routed"`:
the rivers move it far less than the 0.03 K that a change of card type alone moves day 15. They
show in the sea-surface salinity: fresh plumes of 2 psu and more at the large mouths by day 15 (the
Amazon's running north-west along the Guianas). No skill is claimed for either choice.

## How the ocean is started

`gpuwm-ocean init` builds a cold start from public NOAA files, not from an ocean analysis:
temperature and salinity from the World Ocean Atlas 2023 monthly climatology (1991-2020; the
annual fields below 1,500 m), the day's OISST v2.1 surface anomaly blended into the top 30 m
(e-folding 30 m), currents and sea level at rest, a 20 m mixed layer, sea-ice concentration from
the OISST ice field, and assumed ice and snow thicknesses (1.5 m and 0.15 m north, 0.8 m and
0.05 m south); ETOPO 2022 bathymetry, Haney-limited (rx0 0.20), depth clamped to 100-5,500 m,
the polar cap closed poleward of 82 degrees, and seas not connected to the open ocean at the
grid's resolution dropped. `case.json` records each assumption. What follows from it:

- the ocean spins up from rest during the forecast: on the first day currents reach 2.5 m/s and
  sea level 1.5-2.3 m on the shallow shelves held at 100 m (Gulf of Carpentaria, Gulf of
  Thailand, Persian Gulf, North Sea);
- the observed warm upper ocean sits on climatological water below about 30 m, which wind
  mixing brings up: a cold drift (numbers under Scope);
- the OISST ice field puts about 20 % more Antarctic ice at the start than the NSIDC Sea Ice
  Index shows (18.3 against 15.3 million km2 on 2026-11-08), and ice thickness is not observed.

A real ocean analysis would replace this. Public candidates whose terms allow use and
redistribution of derived starts are listed in gpuwm-ocean's docs; none is wired in yet.

## Conservation, as measured

Each window's books are in the run receipt (`surface_update.books`;
`python tools/arwen_global_coupled_ocean_books.py RUN_DIR` prints them with their worst values):

- `interface_air_to_ocean_rel`, `interface_ocean_to_air_rel`: the interface's remap, both ways,
  for the heat, freshwater and salt handed over and taken: the package's conservation statement
  (`sum A_o F_o == sum wet_area F_air`), float64 rounding.
- `open_water_heat_*`, `open_water_fw_*`: what the atmosphere computed over its own ocean
  columns against what the ocean applied over its own open water in the window. These differ by
  the two models' land-sea masks and by the atmosphere's ice cover (held between sea-ice records)
  against the ocean's own; the difference is reported, not spread away.
- `ocean_heat_change_j` against `ocean_heat_in_j` (and the salt pair): the ocean's heat and salt on
  its own z* levels (layer thickness `(H + eta) dz_frac`) against the heat and salt it took
  through the surface over the window. Frazil and the ice-ocean exchange sit between the two, so
  this is a record of how close they come, not a rounding-level closure.
- `runoff_kg`, `runoff_on_ice_covered_columns_kg`: the land runoff routed in the window, and the
  part that landed on columns the atmosphere held fully ice-covered for the whole window (not
  handed over).
- `over_ice_heat_atm_w` against `over_ice_heat_ocean_w` (and `over_ice_heat_mismatch_w_m2`, per
  m2 of the ocean's wet area): the over-ice heat the atmosphere computed on its own ocean columns
  against what the ocean's ice applied; `over_ice_heat_skin_shift_w_m2` is the part the ice skin's
  move over the window (`dq/dT (T_s - T_ref)`) accounts for. They differ by the two land-sea masks
  and by the ice cover each holds; reported, not spread away.
- `ice_water_change_kg`, `ice_water_ocean_exchange_kg`, `ice_water_atm_net_kg`,
  `ice_water_closure_rel`: the ice and snow mass change plus what the ice gave the ocean, against
  snow plus rain minus sublimation handed over on the ice: float64 rounding (a card test holds it
  to 1e-12).

Not closed by the coupler, and reported rather than spread away: the two models' land-sea masks
(the atmosphere's open-water and over-ice heat on its own ocean columns against the ocean's on
its own wet cells).

## Scope

- **What the option is for, and how to run it.** Experimental. Run it under `suite = "tempo_edmf"`
  from a real ocean start (`gpuwm-ocean fetch --date D --analysis rtofs` and `gpuwm-ocean init
  --date D --res 1 --start rtofs --ocean-only --out CASE`: NOAA's RTOFS ocean and NSIDC's sea ice, with the
  day's OISST at the surface), at 1 degree. It is useful from about day 10; at day 5, holding the
  start day's SST analysis is better. Measured, T127 L40 + 1 degree from GDAS 2026-11-08 00Z,
  15 days, SST rmse (K) over 60S-60N against the OISST v2.1 analysis of each valid day:

  | | day 5 | day 10 | day 15 |
  |---|---|---|---|
  | coupled, `tempo_edmf` | 0.50 | 0.64 | 0.81 |
  | coupled, default native suite | 0.52 | | 0.87 |
  | holding the start day's analysis (what the uncoupled model does) | 0.42 | 0.66 | 0.89 |

  Under `tempo_edmf` the 60S-20S band runs warm, +0.36 K at day 15, and the Antarctic ice
  retreats faster than OISST (14.8 against 16.4 million km2 at day 15). It beats holding the
  analysis at day 15 in Nino 3.4 (0.37 against 0.42) and 20-60N (0.87 against 1.22). Measured
  on gpuwm-ocean 0.1.0's shipped grid (grid program 4); fastest current 2.4 m/s. The default
  native suite is
  not the recommended pairing: it gives the tropical ocean about 37 W/m2 too little sunlight
  against the TAO/PIRATA/RAMA moored buoys' 8-23 November climatology (64 buoys), and the coupled
  SST drifts cold with it; `tempo_edmf` gives about 14 W/m2 too much at the same buoys.
- **0.5 degree is not offered in this release.** gpuwm-ocean 0.1.0 refuses a 0.5 degree case by
  name, before any download (a current grows along the steep Sumatra slope there); 1 and 0.25
  degree run.
- **Start from climatology** (`gpuwm-ocean init` without `--analysis`): WOA23 below the day's OISST,
  at rest. It drifts colder: 60S-60N rmse 0.75 K at day 5, 1.11 at day 15.
- **Narrow marginal seas evaporate too much at T127.** Over 8-21 November 2026 the coupled Red Sea
  evaporated 3.1 m/yr against ERA5's 2.1 for the same days, and the uncoupled model does the same,
  so it is the atmosphere's, not the coupling's: a sea two to four columns wide takes the desert's
  dry air, and the surface layer's exchange coefficient is about 19 % above GFS's. At T255 the Red
  Sea comes within 7 % of GFS's own flux and 18 % of ERA5's (8-12 November). The Persian Gulf
  evaporated 4.6 against 3.2, mostly because the 1 degree ocean keeps it about 1.5 K too warm (a
  depth floor of 100 m under a sea about 35 m deep). The Mediterranean is within 15 % of both.
- **Sea ice of near-zero concentration carries an unphysical mean thickness.** gpuwm-ocean's air-side mean
  thickness is the ice volume over the ice concentration, wherever the concentration is above 1e-3. Its
  thin-ice cells keep volume with almost no area. In the T255 L40 GDAS 2026-09-01 day run for 72 hours on the
  1 degree case (a 16 GB sm_120 card), the ocean's own state at hour 72 had:
  - 176 cells at concentration 1e-3 to 1e-2, with mean thickness up to 11.1 m (median 3.4 m);
  - 289 cells at 1e-6 to 1e-3, up to 3,430 m (median 34.8 m), holding at most 1.2 cm of ice per cell area;
  - 5,810 cells at 1e-6 or less, reaching 6e293 m.

  The atmosphere is handed a thickness only where the concentration is above 1e-3. Its largest on the tape
  was 11.09 m, at concentration 0.0012. Its ice physics reads the thickness clipped to 0.1 to 5 m, and only
  on columns at or above the sea-ice threshold. Since 0.5.2 the hand-off and the tapes' `ICETHICK` and
  `ICEDEPTH` are also capped at 50 m, the analysis start's own cap. Below the cap nothing changes; the 72 h
  run stays under it.
- One card, `backend = "cupy"`, `arwen-native` physics, one coupled ocean.
- No derivative of the coupled run is offered in this release. gpuwm-ocean offers the coupled
  ocean step's tangent-linear and adjoint through its own interface (its docs/coupling.md). A
  joined atmosphere-ocean adjoint was written for this release and left out: its recorded window
  is not yet the engine's coupled step (the sea-surface and sea-ice return to the atmosphere
  differ), so its gradients are not the run's; it comes in a later release once its checks pass.
- The ocean is gpuwm-ocean's default model; its named parameters and smoothed variants are not
  exposed here.
