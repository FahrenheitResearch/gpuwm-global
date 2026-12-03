"""Pure, fail-closed options for the built-in Arwen CUDA column suite."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math

from ..core.ysu_contract import YSU_FREE_ATMOSPHERE_MIXING_LENGTHS

from ..constants import NATIVE_PHYSICS_ACKNOWLEDGEMENT
from .cloud_radiation_options import (
    CLOUD_INHOMOGENEITY_FACTORS,
    RADIATION_LIQUID_RADIUS_MODES,
)

#: radiation_aerosol's values; physics.aerosol_climatology holds the same
#: tuple (kept literal here so the options stay import-light).
AEROSOL_CLIMATOLOGIES = ("none", "tegen-wrf")


# Option value -> the name the component order reports for the slot.
# "gfs_sas" is the engine's SAS deep convection (gpuwm.core.sas, WRF
# cu_physics = 94), reached only by an opt-in config.
CUMULUS_COMPONENTS = {"gf": "gf", "own": "arwen-massflux-v1", "ntiedtke": "ntiedtke", "gfs_sas": "gfs-sas"}
#: shallow_cumulus's values: "none" (default) or the engine's NSCV shallow
#: convection (gpuwm.core.shcu_nscv, WRF shcu_physics = 4), run after the
#: deep scheme's call.
SHALLOW_CUMULUS_SCHEMES = frozenset({"none", "nscv"})

#: New Tiedtke's multiplicative storm-intensity switches -> the closed
#: range each admits.  1.0 is WRF's arithmetic for every one of them and
#: leaves the identity; read only where cumulus="ntiedtke".
NTIEDTKE_FACTORS = {
    "ntiedtke_adjustment_time_factor": (0.25, 20.0),
    "ntiedtke_entrainment_factor": (0.25, 8.0),
    "ntiedtke_downdraft_factor": (0.1, 2.0),
}

#: The non-orographic drag's parameters: read only under nonorographic_gwd
#: = "scinocca", so they leave the identity with the scheme.
NOGWD_PARAMETERS = (
    "nogwd_launch_flux_pa", "nogwd_launch_pa", "nogwd_cstar",
    "nogwd_heat_booking", "nogwd_lat_profile",
)

# Morrison droplet-number modes: WRF's single NDCNST, or the declared
# land/ocean departure (see NativePhysicsOptions.morrison_droplet_number).
MORRISON_DROPLET_NUMBER_MODES = frozenset({"fixed", "land_ocean"})
#: RRTMGP gas name -> (the option that overrides it, its unit as a mole
#: fraction).  The order is the order a receipt lists them in.
GAS_OPTIONS = {
    "co2": ("trace_co2_ppm", 1.0e-6),
    "ch4": ("trace_ch4_ppb", 1.0e-9),
    "n2o": ("trace_n2o_ppb", 1.0e-9),
}

#: [world.air] key -> the option it sets (arwen_global.world.spec.Air).
WORLD_AIR_OPTIONS = {
    "co2_ppm": "trace_co2_ppm",
    "ch4_ppb": "trace_ch4_ppb",
    "n2o_ppb": "trace_n2o_ppb",
}

#: The options that leave the identity (and the normalized options) when
#: they are None; trace_co2_ppm is not among them because it has carried
#: its None into every config hash since it existed.
_DATED_UNLESS_SET = ("trace_ch4_ppb", "trace_n2o_ppb")

#: Open upper bound of the methane and nitrous oxide options, ppb: the
#: world table's own bound (arwen_global.world.spec.TRACE_RANGE_PPB).
TRACE_PPB_LIMIT = 1.0e5


@dataclass(frozen=True)
class NativePhysicsOptions:
    acknowledgement: str
    # The instant model time zero stands for (arwen_global.clock).  An
    # analysis start takes it from the analysis frame's valid time, so a
    # config that initialises from an analysis leaves it out; a config that
    # states it anyway is cross-checked against the frame and refused when
    # the two disagree.  Only a run with no analysis needs to state it.
    start_time_utc: str | None = None
    radiation: str = "rrtmgp"
    radiation_interval_s: float = 1800.0
    radiation_column_chunk: int = 12_500
    radiation_validation_mode: str = "fused"
    # What the shortwave does between two radiation calls
    # (arwen_global.physics.radiation_between): "hold" (default) applies
    # the call's planes unchanged until the next call, as every run before
    # the option did; "surface" is WRF's swint_opt = 1 on the surface
    # downward shortwave, as the regional engine runs it (the surface
    # follows the sun every physics call); "column" adds the shortwave
    # heating rate and the top-of-atmosphere shortwave scaled by the
    # cosine ratio.  Joins the identity only when not "hold", so every
    # config hash and checkpoint written without it keeps its bytes.
    radiation_between: str = "hold"
    # The radiation grid (arwen_global.physics.radiation_grid): RRTMGP on
    # every radiation_stride_lat-th row and radiation_stride_lon-th
    # longitude of the physics batch, its planes brought back to the model
    # grid (the shortwave through the cosine of the solar zenith angle),
    # as operational global models compute radiation on a coarser grid.
    # 1 x 1 (default) is the model grid and leaves the identity, so every
    # config hash and checkpoint written without it keeps its bytes.
    radiation_stride_lat: int = 1
    radiation_stride_lon: int = 1
    # The ozone the radiation reads (core.rrtmgp.OZONE_CLIMATOLOGIES):
    # "cam-zonal-monthly" (default, 2026-11-06), the CAM climatology WRF
    # and MPAS-A ship, by date, latitude and pressure; "rfmip-median", the
    # one global-median profile on every column and date this suite read
    # before.  Joins the identity only when "rfmip-median" is NOT chosen,
    # i.e. the new default moves the hash (it changes the arithmetic).
    ozone: str = "cam-zonal-monthly"
    # Which year's greenhouse gases the radiation reads
    # (physics.greenhouse_gases.GHG_YEAR_RULES), spelled in a config as
    # [radiation] ghg_year.  "start" (default): the start time's year for
    # the whole run, the arithmetic of every checkpoint before the option
    # existed, so it leaves the identity.  "valid": re-selected at every
    # radiation call from the call's valid year; joins the identity.
    ghg_year: str = "start"
    # The liquid effective radius the radiation reads for Morrison cloud
    # (physics.cloud_radiation_options).  "scheme" (default): Morrison's own
    # effc, what this package has always radiated.  "wrf_relcalc": what
    # WRF v4.7.1's RRTMG radiates for Morrison, which it leaves out of
    # has_reqc (module_physics_init.F:1000-1024): relcalc's 14 um over ocean
    # and sea ice, 8 um over warm snow-free land.  Joins the identity only
    # when not "scheme".
    radiation_liquid_radius: str = "scheme"
    # Unresolved in-cloud variability in the radiation.  "none" (default):
    # homogeneous cloudy subcolumns, WRF's RRTMG.  "tiedtke1996": liquid and
    # ice in-cloud paths times 0.7 in both solvers (Cahalan et al. 1994;
    # Tiedtke 1996), a declared departure from WRF.  Joins the identity only
    # when not "none".
    radiation_cloud_inhomogeneity: str = "none"
    # Aerosol in the shortwave (physics.aerosol_climatology).  "none"
    # (default): gas and cloud only, WRF's aer_opt = 0.  "tegen-wrf": WRF's
    # aer_opt = 1, the Tegen et al. 1997 monthly six-type climatology with
    # RRTMG's ECMWF optics.  Joins the identity only when not "none".
    radiation_aerosol: str = "none"
    # The cloud fraction the radiation reads (core.rrtmgp
    # CLOUD_FRACTION_SCHEMES).  "xu-randall" (default): WRF's icloud = 1,
    # cloud only where the microphysics holds condensate, what this package
    # has always radiated.  "thompson2016": WRF's icloud = 3 (Thompson et
    # al. 2016, core.cldfra3), a relative-humidity fraction with WRF's
    # grid-length thresholds and the condensate it hands the radiation for
    # partly cloudy layers, which the tempo_edmf suite sets.  Joins the
    # identity only when not "xu-randall".
    radiation_cloud_fraction: str = "xu-randall"
    # The deep convection's own cloud handed to the radiation.  "none"
    # (default): the radiation sees the microphysics' water only.  "samf": the
    # convective cloud water and cover the engine's SAS diagnoses where it
    # rained, as NOAA's SAMF does for its radiation (updraft suspended
    # condensate etah qlk g/dp xmb dt2; cover 0.04 ln(1 + 675 eta xmb) capped
    # at 0.6; ccpp-physics samfdeepcnv.f), and with shallow_cumulus = "nscv"
    # the NSCV updraft's in the same form (samfshalcnv.f, cover capped at
    # 0.2), added for the radiation only
    # (core.cldfra3.add_convective_cloud); the model's water is untouched.
    # Needs cumulus = "gfs_sas" and an engine whose GfsSas has
    # convective_cloud.  The tempo_edmf suite sets it.  Joins the identity
    # only when not "none".
    radiation_convective_cloud: str = "none"
    surface_layer: str = "sfclay"
    sfclay_option: int = 1
    # Land thermal-roughness closure of the surface layer (sfclay.cu
    # iz0tlnd): 0 the Carlson-Boland scalar roughness WRF runs by default
    # (z0h fixed near 4e-4 m under the viscous term, whatever the canopy),
    # 1 Chen-Zhang 2009, 2 Zilitinkevich with czil 0.1, 3 Zilitinkevich
    # with the bare-soil czil 0.8 weighted by the square of the bare
    # fraction (Zheng et al. 2012, the GFS form): a vegetated column
    # exchanges heat with z0h near z0m, bare soil with a large kB^-1.
    # Read under 3 from the surface state's vegetation fraction.  Outside
    # 0 the option joins the identity; at 0 no arithmetic changes and a
    # checkpoint keeps its hash.
    sfclay_iz0tlnd: int = 0
    # Open-water momentum roughness: "wrf" the sfclay Charnock 0.0185,
    # "coare35" the COARE 3.5 wind-dependent Charnock (Edson et al. 2013),
    # sfclay.cu isftcflx 3.  Joins the identity only when not "wrf".
    sfclay_ocean_roughness: str = "wrf"
    land_surface: str = "noah"
    land_surface_interval_s: float = 60.0
    pbl: str = "ysu"
    ysu_topdown_pblmix: int = 1
    # The asymptotic mixing length of YSU's local diffusivity above the
    # boundary layer (arwen_global.core.ysu_contract).  WRF ties it to the layer
    # thickness (0.1 dz clipped to 30..300 m, bl_ysu.F90:1003), so on this
    # suite's 40-level stack, whose layers across the jet are 55 hPa (about
    # 1500 m) thick, the length reads 150 m and the diffusivity 25x what a
    # 300 m regional layer gets for the same shear and Richardson number;
    # measured on the 2026-09-01 00Z T255 control the physics drained the
    # 100 to 400 km kinetic energy at 237 hPa at 0.7 to 1.2 per day, 99.6
    # percent of it this operator (the energy ledger).
    # "wrf-layer" is WRF's rule, bit for bit (the regional model's only
    # setting) and the DEFAULT here.  "fixed" holds the length at WRF's own
    # rlam = 30 m at every spacing, the value WRF's rule gives every layer
    # thinner than 300 m; nothing inside the boundary layer changes.  It is
    # selectable, not default, and is reported as a workaround: its 24 h
    # T255 grade (2026-09-05) lifted the northern 250 km energy ratio at
    # 250 hPa from 0.67 to 0.85 and improved the 250 hPa speed bias, but
    # worsened the northern 250 hPa vector wind rmse against the GFS f024
    # by 0.16 m/s (4.41 to 4.56, the gap opening from hour 9) and lifted
    # the grid-limit ratio above the diffusion package's (0.053 against
    # 0.038); the rule that admits a default asked for both not to worsen.
    # Identity: the flag joins the config identity only as "fixed" (see
    # ``identity``), so every checkpoint written under WRF's rule keeps
    # its hash, bare or with "wrf-layer" spelled.
    ysu_free_atmosphere_mixing_length: str = "wrf-layer"
    # Cumulus parameterization, default ON (fixed means default).  The
    # suite runs at 25-52 km, where the resolved grid cannot carry deep
    # convection: without a scheme every convective column waits for
    # grid-scale saturation and rains through Morrison as a grid-point
    # storm (audit 2026-09-01, the sixth native component).  "gf" is the
    # scale-aware WRF-v4.6.1 Grell-Freitas kernel behind arwen_global.core.gf,
    # run between YSU and Morrison in WRF's order; "ntiedtke" is the
    # WRF-v4.6.1 New Tiedtke scheme behind arwen_global.core.ntiedtke (the
    # regional cu_physics = 16, bitwise against the frozen Fortran at all
    # 21 stages), in the same slot; "none" is the research arm without
    # either.  gf_ishallow follows the MPAS seam
    # (gpuwm/core/mpas_column_batch.py: native MPAS hardwires ishallow=1),
    # read only where cumulus="gf"; the closure is the 16-member ensemble
    # (clos_choice=0), the only arm with oracle coverage, and is not an
    # option here.  "own" is Arwen Global's own closure, arwen-massflux-v1
    # (arwen_global/physics/arwen_massflux.py): a scale-aware
    # deep/shallow mass-flux scheme written for this Gaussian grid, this
    # 40-level split and this step, with convective momentum transport,
    # in the same slot.
    cumulus: str = "gf"
    gf_ishallow: int = 1
    # Read only where cumulus="gf".  WRF's GFDRV rejects a column whose
    # downdraft cannot form (not negatively buoyant, or nothing to
    # evaporate: every deep, saturated column) and hands it to the grid
    # scale; on this 50 km column the grid scale cannot carry deep
    # convection and the hand-off is the grid-point storm (the warm-pool
    # cell of the 2026-09-01 control: 1,200 J/kg of CAPE, seventeen
    # saturated levels, 84 mm/h of grid-scale rain beside 0.06 mm/h from
    # the scheme; the ierr 7 exits and cup_dd_moisture's ierr 51
    # zero-denominator exit, which the control's 311 mm central-Pacific
    # storm cell at 13.3N 211E carried on all 24 calls of its hour-12
    # trace).  True runs the deep arm updraft-only in
    # those columns (gf.cu GF_UPDRAFT_ONLY_WHEN_DOWNDRAFT_DRY); False is
    # WRF's kernel word for word and is the identity every Grell-Freitas
    # checkpoint before this option existed was pinned with, so only True
    # joins the hash.  Default False by the timing lane's grade of
    # 2026-09-05 on the 2026-09-01 00Z T255 case (both arms carrying the
    # advective forcing lanes): the switch halves the grid-scale cells
    # above 200 mm/day (19 to 12 on the export grid, 27 on the control)
    # and lowers the CONUS T2 and MSLP errors by 0.01 K and 0.004 hPa
    # beyond the lanes alone, but takes the northern 250 km energy ratio
    # from 0.806 to 0.791 and the grid-limit ratio from 0.561 to 0.545
    # (0.825 / 0.584 on the control: 0.034 / 0.039 below it, past the
    # 0.03 bar the grade set) and leaves the CONUS diurnal composite at
    # 12.93 LST against Stage-IV's 14.60, so it stays an opt-in until a
    # remedy meets the bar; the forcing lanes ship by themselves.
    gf_updraft_only_when_downdraft_dry: bool = False
    # Read only where cumulus="gf".  The coarse-column form of the deep
    # arm (gf.cu GF_RESOLVED_CONVERGENCE_CLOSURE), a declared divergence
    # from WRF v4.6.1 for a 52 km column that carries the whole of deep
    # convection as resolved forcing: (1) neg_check's 300.01 K/day
    # per-level heating cap, a bound tuned where the grid resolves part of
    # the convection, yields to the latent heat of the column's own
    # resolved moisture convergence (the cap becomes the larger of the
    # two); (2) the downdraft sweeps continue past levels the downdraft's
    # beta profile reaches with no mass, carrying the environment there,
    # where WRF divides by zero and exits with ierr 51 (the control's
    # central-Pacific storm at 13.3N 211E on all 24 calls of its hour-12
    # trace, 10,900 columns per call over the planet); (3) a downdraft that
    # cannot form (ierr 7) leaves the updraft running, the
    # gf_updraft_only_when_downdraft_dry behaviour; (4) the cloud-base mass
    # flux is floored at the ensemble's own Kuo moisture-convergence member
    # (a quarter of the sixteen-member mean's weight in WRF) times the
    # Kuo-Anthes share of the converged moisture that rains out (1 - b,
    # b = 10 (1 - RH) clipped to 0..1, RH the cloud layer's mean relative
    # humidity: nothing under 90 percent, all of it at saturation), so a
    # saturated convecting column precipitates the moisture the grid
    # converges into it instead of handing it to the microphysics as a
    # grid-point storm, and an unsaturated one moistens as WRF's members
    # already do.  True joins the hash
    # (a different trajectory); False is WRF's kernel word for word and
    # keeps the identity every earlier Grell-Freitas checkpoint carried.
    # Default False by the mass-flux lane's grade of 2026-09-05 on the
    # 2026-09-01 00Z T255 case (three arms, this form the last): it takes
    # the grid-scale cells above 200 mm/day from 27 to 0 and the heaviest
    # from 448 to 177 mm with every surface and upper-air score inside the
    # 0.03 bar, but takes the northern 250 km energy ratio from 0.825 to
    # 0.792 (0.034, past the 0.03 bar the grade set), the global grid-scale
    # rain from 1.500 to 1.187 mm/day (0.313, past the 0.3 bar) and the
    # CONUS diurnal composite only to 13.00 LST against Stage-IV's 14.60
    # (the bar was within 1 h), so it is an OPT-IN, a workaround for the
    # grid-point storms until a form meets the bar; the closure reading and
    # its census ship with either value.  The surface gains of that grade
    # (CONUS T2 rmse 2.548 to 2.481 K, MSLP rmse 1.676 to 1.575 hPa) are
    # the dynamics forcing lanes', not the arm's: with the arm off on the
    # same tree they read 2.477 K and 1.588 hPa, the northern 250 km ratio
    # 0.806 and the grid-scale rain 1.418 mm/day.  The floor is compared
    # with the mean after the diurnal-cycle term is taken off it, so a
    # column that term silenced convects on the floor alone (1,298 of
    # 15,357 deep-active columns at the arm's hour 12; the census names
    # them).
    gf_resolved_convergence_closure: bool = False
    # Read only where cumulus="gf" and gf_ishallow=1.  The shallow arm's
    # cloud-top test (module_cu_gf_sh.F:517-551: ktop is one level above
    # the peak of the plume's vertically integrated buoyancy dbyt, and a
    # ktop below kbcon + 1 exits with ierr 5) integrates from cloud base,
    # as MPAS v8.4.2's CUP_gf_sh and the NOAA GSL GFL cu_gfl_sh_run do,
    # instead of from the source level k22 + 1 as WRF v4.6.1 does (gf.cu
    # GF_SHALLOW_BUOYANCY_FROM_CLOUD_BASE).  Below kbcon the unsaturated
    # plume is negatively buoyant by kbcon's definition, so WRF's sum lets
    # the sub-cloud deficit the parcel has already crossed cancel the cloud
    # layer's positive area; over the trade-wind oceans of the 2026-08-01
    # T255 control that exit stopped the scheme in 55-69 percent of the
    # columns, and the moisture it should vent through the trade inversion
    # stayed as a near-saturated sheet under it (docs/trade-shallow.md).
    # True joins the hash; False is WRF's kernel word for word and keeps
    # every earlier checkpoint's identity.
    gf_shallow_buoyancy_from_cloud_base: bool = False
    # Read only where cumulus="gf" and gf_ishallow=1.  The shallow arm's
    # boundary-layer quasi-equilibrium closure (xff_shal(3) = blqe / (hc -
    # he at kbcon)) sums the PBL's moist-static-energy tendency over the
    # sub-cloud layer, k = 1..kbcon, as GSL's GFL cu_gfl_sh_run does (MPAS
    # v8.4.2: 1..kbcon-1), instead of WRF v4.6.1's 1..kpbl
    # (module_cu_gf_sh.F:838; gf.cu GF_SHALLOW_BLQE_TO_CLOUD_BASE).  Under
    # a capped, cloud-topped boundary layer kpbl sits above cloud base and
    # WRF's sum adds the cloud layer's PBL tendency to the sub-cloud source
    # the closure is defined on; with gf_shallow_buoyancy_from_cloud_base
    # the stratocumulus columns of the 2026-08-01 T255 control took 0.17-0.22
    # kg m-2 s-1 from that member for a two-level plume (the probe in
    # docs/trade-shallow.md).  True joins the hash; False is WRF's word for
    # word.
    gf_shallow_blqe_to_cloud_base: bool = False
    # Read only where cumulus="gf" and gf_ishallow=1.  A minimum depth, in
    # whole metres from cloud base to cloud top, for the shallow arm's
    # cloud: shallower plumes exit as the deep arm's do (ierr 6, "cloud
    # depth very shallow", module_cu_gf_deep.F:949, depth_min 1000 m deep
    # and 500 m mid-level; gf.cu GF_SHALLOW_DEPTH_MIN_M).  WRF v4.6.1's
    # shallow arm has no such test; this is the package's own departure.
    # With gf_shallow_buoyancy_from_cloud_base the shallow arm also fires
    # under the stratocumulus decks, where its plume is one or two levels
    # deep (250-490 m interquartile on the 2026-08-01 T255 probe) and vents
    # the capped layer within a day, while the trade-cumulus plumes are
    # 770-1330 m (docs/trade-shallow.md).  0 (the default) is no test and
    # keeps every earlier identity; any other value joins the hash.
    gf_shallow_depth_min_m: int = 0
    # Read only where cumulus="gf".  True couples the deep arm's convective
    # momentum transport (gf.cu DL_dudt/DL_dvdt, the kernel's outu/outv after
    # neg_check, WRF's RUCUTEN/RVCUTEN) into u and v on the lane New
    # Tiedtke's momentum already uses.  WRF couples them for cu_physics=3;
    # the kernel's outt already carries the dissipative heating of that
    # same momentum loss (module_cu_gf_deep.F:1803-1821), so with False the
    # column is heated by a kinetic-energy loss the wind never takes.
    # True is the default since 0.2.5 (one of the three settings of the
    # Grell-Freitas default D, below); False, 0.2.4's arithmetic, leaves the
    # identity, so a config that states it keeps its 0.2.4 hash.
    gf_momentum_transport: bool = True
    # Read only where cumulus="gf".  Where the deep updraft's mass flux peaks
    # (gf.cu GF_DEEP_EXPERIMENT): 0 WRF v4.6.1 (the default, every earlier
    # identity); 2 at kstabi; 3 at the plume's maximum-buoyancy level (UFS
    # CCPP); 4 = 3 with CCPP's deep entrainment 1e-4.  Measured (round5
    # tropics, T255, 24 h): every non-zero value lifts GF's cloud tops and
    # removes the 300-200 hPa cold bias but doubles the scheme's tropical rain
    # and warms 700-500 hPa by 0.4-0.8 K; experimental, not for default.
    # 7 (the default since 0.2.5, with gf_deep_physics = 34 and
    # gf_momentum_transport = True: the Grell-Freitas default D) runs every
    # WRF formula that reads the convective memory csum at csum = 39, where
    # WRF's own lev_start reaches its 0.9 cap; 0, 0.2.4's arithmetic, leaves
    # the identity.  CHANGELOG 0.2.5 has the 16-start scorecards.
    gf_deep_experiment: int = 7
    # Read only where cumulus="gf".  A bit set of the UFS CCPP deep-plume pieces
    # that go with a deeper plume (gf.cu GF_DEEP_PHYS): 1 condensate
    # detrainment c1d = 0.1 * up_massdetr; 2 cloud-depth-dependent beta;
    # 4 CAPE-removal time from the kept cloud top; 8 ice phase of the deep
    # precipitation (freezing heat where it forms, melting in the melting layer);
    # 32 the moisture-convergence closure member is mconv (CCPP), not
    # mconv / max(0.5, 1 - edt zd/zu) (WRF).
    # 0 (the default) keeps every earlier identity; experimental.  Measured
    # (round6 tropics, T255, with gf_deep_experiment = 2, 4 starts): 2 keeps
    # the 300-200 hPa fix to 72 h (tropical T -0.08/-0.08/-0.17 K against
    # GDAS, control -0.63/-0.65/-0.67) with tropical Z500 8.17 m against 8.41,
    # but tropical T850 and W250 are worse on 4/4; 3 (= 1 + 2) cuts the GF
    # rain spike but loses the upper-troposphere fix by 72 h; 1 (with
    # experiment 2) cools the tropical 300-200 hPa layer 1.2-1.4 K more than
    # the control by day 20 (T127, one start); 8 raises GF rain and degrades
    # tropical Z500.  34 (= 2 + 32) is the default since 0.2.5 (D, above);
    # 0, 0.2.4's arithmetic, leaves the identity.
    # Three more bits, experimental and off (fix/rain-character, measured
    # against MRMS radar on the T127 cells of GDAS 2026-10-18 00Z, +6..+72 h,
    # and on T255 72 h scorecards from 09-29 and 10-10 00Z):
    #   64 over-water downdraft cap 1 (CCPP edtmax) and 128 over-water cap
    #   0.4 (WRF at csum 0) leave the warm-ocean drizzle where it was (Hawaii
    #   radar cells wet 16 / 16 % against 20 % for the default, inside the
    #   re-run noise; the Guam box wetter, 58 / 56 % against 52 %) and cost
    #   tropical T850 0.10-0.16 K RMSE and NH Z500 on 2/2 starts: not the
    #   cause.  256 (dicycle for convection rooted in the boundary layer,
    #   Bechtold et al. 2014) cuts CONUS land rain at 09-12 local time from
    #   5.9 to 5.0 (x1e-3 mm/h, radar 3.1) with the scorecard level, but
    #   leaves the wet-cell frequency at 09-12 and the evening deficit as they
    #   were.
    gf_deep_physics: int = 34
    # Read only where cumulus="ntiedtke": True runs the New Tiedtke kernels
    # with classic Tiedtke's deep closure (the fixed 2400 s adjustment time
    # and the moisture-convergence first guess in place of the
    # resolution-scaled time and the geometric fraction;
    # docs/cumulus-new-tiedtke.md).  False leaves every result bit-identical
    # to the port.  Outside cumulus="ntiedtke" the flag is not part of the
    # identity (see ``identity``), so a Grell-Freitas checkpoint keeps its
    # hash.
    ntiedtke_tiedtke_closure: bool = False
    # Read only where cumulus="ntiedtke".  True (the default) is WRF's
    # cu_ntiedtke.F90 lmfdudv = .true.: the scheme's convective momentum
    # transport (cumastrn:927-1056, the momentum profiles, rescale,
    # cududvn and the kinetic-energy dissipation) reaches the wind.  False
    # is WRF's lmfdudv = .false. arm: those four stages do not run, the
    # momentum pair is zero and no dissipation heat is formed.  Experimental;
    # only False joins the identity, so every New Tiedtke checkpoint keeps
    # its hash.  MEASURED (T383 Katrina from ERA5 2005-08-25 00Z, 60 h):
    # False deepens the storm by about 4 hPa (995 against 999 hPa), so the
    # momentum transport is a small part of New Tiedtke's weak storms.
    ntiedtke_momentum_transport: bool = True
    # Read only where cumulus="ntiedtke".  Multiplies the deep CAPE
    # closure's adjustment time (cumastrn:676 ztau = ztauc * scale_fac, or
    # the classic 2400 s): 1.0 (the default) is WRF's arithmetic and keeps
    # every result bit-identical; only a value other than 1.0 joins the
    # identity.  Experimental.  MEASURED (same Katrina case): 3.0 leaves the
    # 60 h storm where it was (1000 against 999 hPa): under quasi-equilibrium
    # a slower closure lets CAPE build until the same heating comes out.
    # The other way it is the TROPICAL MID-LEVEL HEATING SWITCH.  Above
    # dx = 15 km WRF's scale_fac = 1 + 1.33e-5 dx is 1.69 at T255's 52.1 km,
    # and the day-one set (kim-gwdo + New Tiedtke) runs the tropics 0.2-0.4 K
    # cold at 600-300 hPa against the GDAS analysis, about 5 m of tropical
    # Z500 by 72 h.  MEASURED (T255 day-one config, GDAS 2026-09-25 00Z,
    # 72 h, |lat| <= 20, against the GFS analysis; tropical Z500 bias /
    # RMSE m, NH Z500 RMSE m): 1.0 -5.32 / 9.45 / 21.10; 0.5 -3.93 / 8.60 /
    # 20.84; 0.25 -2.80 / 7.83 / 20.68; 0.2.2 (GF) +1.66 / 7.48 / 22.26.
    # At 0.25 the 700-500 hPa layer is within 0.12 K of the analysis.
    # Six starts at 120 h (d1's 09-14 ... 10-28): 0.25 takes the tropical
    # Z500 RMSE from 14.35 to 12.62 m (0.2.2 10.95; 6/6 better than 1.0,
    # 1/6 better than 0.2.2), bias -8.86 to -5.50 m, NH Z500 RMSE 43.64 to
    # 44.34 m (0.2.2 47.81).  It halves the offset; it does not remove it,
    # so it is NOT A RECOMMENDED SETTING YET.
    ntiedtke_adjustment_time_factor: float = 1.0
    # Read only where cumulus="ntiedtke".  Multiplies the organised
    # entrainment constant 1.75e-3 /m (Bechtold et al. 2008, the IFS
    # value) in the deep test parcel (cutypen) and in the updraft
    # (cuascn); 1.0 (the default) is WRF's arithmetic, and only another
    # value joins the identity.  THE STORM-INTENSITY SWITCH.  The constant
    # enters as 1.75e-3 (1.3 - RH)(qs/qs_base)^3, so in a moist tropical
    # cyclone core (RH near 1) the plume is nearly undilute: the scheme
    # fires in every slightly unstable column, holds the core at its own
    # equilibrium and keeps it from saturating, the grid-scale share of
    # core rain stays near 5 % and the core heating never concentrates.
    # MEASURED (T383 Katrina from ERA5, 60 h; min MSLP at 24/36/48/60 h,
    # mean rain within 150 km of the centre per 6 h over 36-60 h):
    #   1.0  1007/1005/1001/999 hPa, 18 m/s, core 9-15 mm
    #   2.0  1004/1002/996/992 hPa, 26 m/s, core 20-28 mm
    #   3.0  1002/997/987/977 hPa, 39 m/s, core 28-48 mm
    #   ERA5 1001/996/987/978 hPa,           core 28-43 mm
    # NOT A RECOMMENDED SETTING YET.  Five-day T383 cases from ERA5 and a
    # T383 global twin from GDAS 2026-11-12 12Z (deepest hPa, track error
    # at 120 h, 5-day peak rain in the storm box):
    #   Katrina 1.0 977, 440 km, 345 mm | 2.0 952, 340 km, 560 mm |
    #     3.0 945, 432 km, 804 mm (331 mm in 6 h of grid-scale rain at one
    #     cell); ERA5 933, best track 902
    #   Ian (3.0) 962 hPa, 92 km (1.0: 994, 397 km); best track 937
    #   Sandy 1.0 951, 304 km | 2.0 951, 567 km | 3.0 964, 1260 km: the
    #     storm goes out to sea (NJ landfall-time error 352 / 744 / 1076 km)
    #   global 0-72 h: cells over 500 mm 0 / 9 / 75; 2.0 keeps the open
    #     ocean clean (the SW Pacific maximum is convective) but puts
    #     598-664 mm of mostly grid-scale rain on the Colombian Pacific
    #     coast and Kelantan (GFS 160-201 mm); TOA net -4.7 / -9.0 W/m2
    #     against 1.0, tropical rain -6 % / +1 %.
    # Measured at T383 only.
    ntiedtke_entrainment_factor: float = 1.0
    # Read only where cumulus="ntiedtke".  Multiplies cmfdeps = 0.3, the
    # downdraft's share of the cloud-base mass flux at its top (cudlfsn);
    # 1.0 (the default) is WRF's arithmetic, and only another value joins
    # the identity.  Experimental.  MEASURED (same Katrina case): 0.333
    # (cmfdeps 0.1) leaves the 60 h storm where it was (999 hPa).
    ntiedtke_downdraft_factor: float = 1.0
    # Read only where cumulus="ntiedtke".  The organised-entrainment
    # factor of the deep TEST PARCEL alone (cutypen, the trigger); None
    # (the default) follows ntiedtke_entrainment_factor, so the trigger and
    # the updraft entrain alike as in WRF and the IFS.  A number splits
    # them (1.0 with an entrainment factor above 1 keeps WRF's trigger and
    # dilutes only the updraft).  Only a number joins the identity.
    ntiedtke_trigger_entrainment_factor: float | None = None
    # Columns the Grell-Freitas seam packs per pass (arwen_global.core.gf
    # GF_COLUMN_CHUNK).  MEASURED on the T533 40-level batch (1,283,202
    # columns, RTX 5090 32 GB): packed whole, the scheme's input and output
    # blocks were 3.07 + 3.28 GB and the run died at its first cumulus
    # call.  Column-independent, so the chunk moves memory and nothing else.
    cumulus_column_chunk: int = 131_072
    microphysics: str = "morrison"
    morr_rimed_ice: int = 1
    # Morrison's fixed cloud droplet number.  "fixed" (the default) is WRF's
    # INUM=1 arm with its single NDCNST = 250 cm-3
    # (module_mp_morr_two_moment.F:271-276), every result bit-identical to
    # the port.  "land_ocean" is a DECLARED DEPARTURE from WRF's Morrison:
    # the constant becomes one value per column, the land value on a column
    # the model calls land (land_fraction above one half, the same split as
    # native_runtime._xland) and the ocean value on every other column,
    # sea ice included.  The pair defaults to MPAS-Thompson's landmask
    # prescription (300 cm-3 land, 100 cm-3 ocean,
    # mpas_atmphys_init_microphysics.F init_thompson_clouddroplets_forMPAS),
    # which is the maritime/continental guidance WRF's own Thompson carries
    # beside its Nt_c (module_mp_thompson.F:80-88, WRF 4.7.1).  The droplet
    # number sets the cloud size distribution, so the liquid effective
    # radius RRTMGP reads, and Khairoutdinov-Kogan autoconversion
    # (PRC ~ N^-1.79, morrison.cu:413-414); both move.  See
    # docs/morrison-droplet-number.md.
    morrison_droplet_number: str = "fixed"
    morrison_droplet_number_land_cm3: float = 300.0
    morrison_droplet_number_ocean_cm3: float = 100.0
    dx_m: float = 50_000.0
    # Measured and reported, never enforced: the suite writes
    # native_water_residual_exceeds_tolerance into its diagnostics and no gate
    # consumes it.  validate() therefore refuses a caller-chosen value rather
    # than accepting a threshold that does nothing.
    water_fix_tolerance_kg_m2: float = 1.0e-5
    energy_change_advisory_j_m2: float = 5.0e4
    initial_pbl_height_m: float = 800.0
    initial_soil_temperature_k: float = 285.0
    initial_soil_water_fraction: float = 0.30
    # The per-column vegetation and soil categories live in the surface
    # state (arwen_global.statics: real WPS_GEOG fields, or the
    # declared synthetic planet); the former vegetation_category /
    # soil_category constants here were that planet and are retired.
    land_ice_category: int = 15
    urban_category: int = 13
    use_monthly_albedo: bool = False
    read_lai_2d: bool = True
    noah_thermal_conductivity_option: int = 1
    wrf_rrtmg_compatibility: str = "none"
    # THE WELL-MIXED GREENHOUSE GASES the radiation (RRTMGP) reads, one
    # override per gas.  None (the default for each) radiates that gas's
    # present-day mole fraction for the run's valid year from the dated
    # NOAA GML table in physics/greenhouse_gases.py; a number overrides that
    # gas alone, on every column and level, for the whole run.  Until
    # 2026-10-05 the CO2 default was a fixed 369.55 ppm, the air of about
    # 2000.
    #
    # trace_co2_ppm: CO2 in ppm (micromoles per mole of dry air), finite
    # and inside (0, 1e4).  trace_ch4_ppb and trace_n2o_ppb: methane and
    # nitrous oxide in ppb (nanomoles per mole), finite and inside
    # (0, 1e5).  The bounds are open because RRTMGP refuses a mole
    # fraction of exactly zero (core.rrtmgp.trace_gases).  What the bounds
    # do NOT say: this radiation's response to a gas is checked only
    # across the RFMIP clear-sky experiments (the CO2 runs reach eight
    # times the pre-industrial 284.3 ppm, 2,274 ppm), by
    # tests/test_arwen_global_world_air_device.py against the published
    # RTE-RRTMGP reference fluxes of those experiments.  A CO2 above eight
    # times pre-industrial is accepted and radiated, and is UNVALIDATED.
    #
    # Identity: a gas left on its dated table (None) is not in the
    # identity, so every checkpoint written before the methane and nitrous
    # oxide options existed keeps its hash; a number joins it (a different
    # trajectory).  CO2 has been in the identity since it was an option,
    # None included, and stays there as it was.
    #
    # A WORLD sets the same three gases from its [world.air] table
    # (co2_ppm, ch4_ppb, n2o_ppb, each "dated" or a number):
    # :func:`world_air_options` writes them onto these options when the
    # physics is built, never into the config, so the world's air joins the
    # config hash once, through the world's own identity.  A gas named in
    # both places is refused ("name it in one place").
    trace_co2_ppm: float | None = None
    trace_ch4_ppb: float | None = None
    trace_n2o_ppb: float | None = None
    # Stratospheric cold-top floor: OFF by default (retired 2026-10-05),
    # kept as an option for research arms.  It was installed after the 384 h
    # native baseline arm (T255, GDAS 2026-09-01 00Z) died at hour 83.4
    # ("temperature outside research bounds: 139.995..298.852 K") by a slow
    # top sag with winds healthy.  That death does not reproduce on the
    # 0.1.3 tree (the dynamics' lid read fixed): MEASURED 2026-10-05, the
    # same case run 240 h with the floor off (T255 L40 sl_si, RTX 4090)
    # passes every gate, its top full level (about 1.2 hPa) holds a minimum
    # potential temperature of 1290 K (about 189 K) at 240 h against 1332 K
    # (195 K) floored, and its global mean differs from the floored run's
    # by 0.12 K of potential temperature; the global minimum temperature
    # stays at 178.9 to 185.6 K in both arms, set by the analysed Antarctic
    # vortex, never near the 140 K bound.  The two arms are identical
    # through hour 144.  With no breakage left to name, a default-on pull of
    # the model top toward 195 K is an unbooked heat source, not a guard.
    # The top level's remaining cooling under the physics, about 8 to 11 K
    # a day at level 0 once the longwave radiates the air above the lid,
    # stays open on its own (CHANGELOG 0.1.3 Open).  At its former 50 hPa
    # reach the floor also
    # warmed ANALYSED Antarctic vortex air (4.6 percent of the GDAS points
    # above 50 hPa are below 195 K), so an arm that turns it on keeps the
    # 5 hPa reach.  Same one-sided Held-Suarez-style pull as reference.py
    # _stratospheric_floor_pull; stratospheric_floor_k <= 0 disables.
    stratospheric_floor_k: float = 0.0
    stratospheric_floor_pa: float = 500.0
    stratospheric_relaxation_time_s: float = 1_800.0
    # The open-water runaway watch (water.OPEN_WATER_EVAPORATION_NAME): the
    # most one open-water column may evaporate in a 24 h block of model
    # time before the run is refused, and whether it is refused or only
    # reported.  60 kg/m2 a day (a mean latent flux of about 1,700 W/m2) is
    # a provisional engineering value until a long run has measured the
    # distribution.  Both are refusal settings, not arithmetic: outside the
    # identity at every value, so a run that only reports shares its
    # lineage with the one that refuses.
    open_water_evaporation_ceiling_kg_m2_day: float = 60.0
    open_water_evaporation_refusal: bool = True
    # Whether the forecast loop books open water to the exchange account
    # (runner.books_open_water_exchange).  False keeps the finite surface
    # reservoir on open water, the bookkeeping of 0.1.8 and every earlier
    # release, so with it off a shipped config writes the checkpoint
    # arrays 0.1.8 wrote; the runaway watch above runs only with
    # the account.  No native kernel reads the reservoir, so the atmosphere
    # is the same either way: bookkeeping, outside the identity, and a run
    # with it off refuses a state that carries an account
    # (dynamics.ensure_exchange_account).
    open_water_exchange: bool = True
    # Noah's snow age (WRF SNOTIME) carried between land calls, so a pack
    # ages and its albedo decays as ALCALC intends (noah.cu:163-188).  Off
    # rebuilds the age as zeros on every call: the arithmetic of 0.1.5 and
    # every earlier release, where each pack sat at its fresh-snow albedo.
    # It changes the numbers of every run with snow, so on it joins the
    # identity: a config that sets it hashes apart from one that does not,
    # and a checkpoint written under the zero-age arithmetic is refused
    # rather than resumed with different physics.  Off is the default, so
    # a shipped forecast keeps 0.1.8's hash and arithmetic; a long run sets
    # it (docs/ARWEN_GLOBAL_LONG_RUNS.md), because a pack that lies for
    # weeks should darken.
    snow_ageing: bool = False
    # How a snowfall makes a carried pack new again (needs snow_ageing).
    # "any" (the default) is WRF's ALCALC: SNOTIME = 0 on any call that
    # snows, of any amount.  On this model a trace of snow falls on most
    # snow-covered land on most calls (Morrison's surface snow flux is
    # rarely exactly zero under cloud), so the age never grows: in the
    # 365-day T127 run with snow_ageing = true, 79 % of the snow-covered
    # land columns Noah integrates (land ice left out) on 2027-02-28 were
    # under 0.01 day old, the 90th percentile 0.35 day, 0.09 % over 5 days,
    # and every pack sat at its fresh-snow albedo all winter.  "amount" is
    # Noah-MP's snowfall-amount refresh (SNOW_AGE, after BATS:
    # DELS = dsnow / SWEMX) applied to WRF's Livneh age: the age still grows
    # by the call's interval with no temperature factor and the albedo curve
    # is still Livneh's, a snowfall of dsnow kg/m2 keeps 1 - min(dsnow / 1, 1)
    # of the age (MPTABLE SWEMX = 1 kg/m2), and bare ground carries no age,
    # so a trace no longer renews a pack, 1 kg/m2 still does, and a pack that
    # forms on bare ground starts new.  Off ("any") keeps every hash and the
    # arithmetic bit for bit; "amount" joins the identity.
    snow_age_refresh: str = "any"
    # The fresh-snow albedo of a snow-covered cell.  "livneh" (the default)
    # is WRF's ALCALC: SNOALB1 = snoalb + LVCOEF (0.85 - snoalb), LVCOEF 0.5,
    # aged on Livneh's curve.  snoalb is the MODIS maximum snow albedo
    # (Barlage et al. 2005), the albedo of the whole cell under deep fresh
    # snow, canopy included, so the lift puts a fresh pack above the
    # observed maximum: an evergreen needleleaf cell (snoalb 0.39) starts
    # at 0.62.  "masked" keeps snoalb as the fresh value and lets only the
    # part of the cell that sees the snow surface age: fexp =
    # (snoalb - alb) / (0.85 - alb) of the cell is snow on Livneh's curve
    # from 0.85, the rest keeps the snow-free albedo alb (the masking
    # canopy, as in the high-vegetation snow tile of IFS HTESSEL).  Off
    # ("livneh") keeps every hash and the arithmetic bit for bit; "masked"
    # joins the identity.
    snow_fresh_albedo: str = "livneh"
    # Livneh's ablation curve for a melting pack (TSNOW = T1 >= 273.16 K):
    # albedo factor 0.82 ** (days ** 0.46) instead of the accumulation curve
    # 0.94 ** (days ** 0.58) (Livneh et al. 2010 after Bras 1990; WRF's
    # ALCALC carries the branch commented out, so every pack ages as a cold
    # one).  Off keeps every hash and the arithmetic; true joins the identity.
    snow_thaw_albedo: bool = False
    # Orographic gravity-wave drag (arwen_global.physics.orographic_drag):
    # "none" (the default) or "kim-gwdo", WRF's gwd_opt = 1, the KIM
    # orographic gravity-wave drag with flow blocking (Choi and Hong 2015),
    # carried from the engine (arwen_global.core.terrain_drag) and added to
    # YSU's momentum tendencies from the column state YSU read, as WRF's PBL
    # driver adds it.  It reads the sub-grid orography statistics of
    # arwen_global.orographic_statics (gpuwm-global statics CONFIG
    # --orographic) and the grid length dx_m above, one value for the globe.
    # Before this option the model had no gravity-wave drag of any kind.
    # OFF by default because nothing has measured it on this model yet: the
    # long-run validation (plan WPG-check) decides the default.  Joins the
    # identity only when not "none", so every earlier checkpoint keeps its
    # hash.
    orographic_drag: str = "none"
    # Non-orographic gravity-wave drag (arwen_global.physics.
    # nonorographic_gwd): "none" (the default) or "scinocca", a simplified
    # spectral scheme written from Scinocca (2003), Warner and McIntyre
    # (1999) and Orr et al. (2010): four azimuths, sixteen phase speeds,
    # critical-level filtering and saturation, launched near 450 hPa.  It is
    # not the IFS or CMAM code and not bitwise to either.  Joins the identity
    # only when not "none", with its five parameters below.
    nonorographic_gwd: str = "none"
    nogwd_launch_flux_pa: float = 0.00375
    nogwd_launch_pa: float = 45000.0
    nogwd_cstar: float = 1.0
    nogwd_heat_booking: bool = True
    nogwd_lat_profile: str = "ifs"
    # A named physics suite (arwen_global.physics.physics_suites): None (the
    # default) or a row's name, "tempo_edmf" today, which fills in the row's
    # members; a member restated at another value is refused.  EXPERIMENTAL.
    # Joins the identity only when set, so every config hash and checkpoint
    # written without it keeps its bytes.
    suite: str | None = None
    # Shallow convection after the deep scheme: "none" (default) or "nscv",
    # the engine's NSCV (gpuwm.core.shcu_nscv, WRF shcu_physics = 4).  Joins
    # the identity only when not "none".
    shallow_cumulus: str = "none"
    # The engine SAS deep convection's two options, read only where
    # cumulus = "gfs_sas" and in the identity only there: the pressure-
    # gradient factor of its momentum transport (WRF sas_pgcon) and its own
    # shallow branch (WRF shalconv; 0 leaves shallow convection to
    # shallow_cumulus).
    sas_pgcon: float = 0.55
    sas_shalconv: int = 0
    # The cloud optics the radiation reads under microphysics = "tempo"
    # (core.rrtmgp.cloud_optics_scheme, chosen by the mp_physics the native
    # config hands it): "morrison" (default) is what 0.4.0's TEMPO route
    # radiates, mp_physics = 10; "thompson" is the Thompson family's optics
    # (mp_physics = 8), TEMPO's own family, which the tempo_edmf suite sets.
    # Read only under TEMPO, and in the identity only there and when not
    # "morrison", so every 0.4.0 TEMPO checkpoint keeps its hash AND its
    # arithmetic.
    tempo_cloud_optics: str = "morrison"
    # What the runtime does with water a TEMPO call creates.  TEMPO v3.2.5's
    # rain-snow collection below freezing (tempo325/tempo_processes.cuh:654-659,
    # main.F90:2604-2692, as upstream) caps the rain it takes at the rain
    # there is, and the budget limiter scales the rain sink again
    # (tempo_column.cuh:498-507), but the snow and graupel gains made of that
    # rain are not scaled with it: a column carrying heavy rain under heavy
    # snow gains frozen water that no species lost (MEASURED 26 Nov 2026,
    # T127 GDAS 2026-11-20 00Z, one land column: 21, 42 and 101 kg/m2 in
    # single 300 s calls, none with no snow or no rain in the column), the
    # surface reservoir pays, and the run stops at "native physics water
    # closure exceeds the explicit surface reservoir".  "none" (default) is
    # 0.4.0's TEMPO route; "trim" removes the created water from that call's
    # snow and graupel gains in the columns where it exceeds the kernel's own
    # pricing gap (TEMPO_CREATED_WATER_TOLERANCE), which the tempo_edmf suite
    # sets.  Read only under TEMPO, in the identity only when "trim".
    tempo_water_closure: str = "none"
    # Diagnostic subgrid cloud timescale (seconds) for TEMPO microphysics:
    # 0.0 (default) leaves 0.4.0's TEMPO route untouched.  When positive,
    # sub-saturated cloud condensate detrained by PBL/deep/shallow schemes
    # that TEMPO's grid-scale saturation adjustment evaporates before RRTMGP
    # runs is held as a water-conserving diagnostic subgrid cloud field with
    # e-folding lifetime tempo_subgrid_cloud_s and handed to RRTMGP (with
    # TEMPO's 1-moment gamma droplet effective radius).  Read only under
    # TEMPO, and joins the normalized options and identity only when > 0.
    # EXPERIMENTAL: the lifetime is a free parameter with no published basis
    # found; the tempo_edmf suite does not set it (docs/arwen-global-
    # tempo-edmf.md, "Clouds").
    tempo_subgrid_cloud_s: float = 0.0

    @classmethod
    def from_mapping(cls, raw: dict[str, object]) -> "NativePhysicsOptions":
        if not isinstance(raw, dict):
            raise TypeError("native adapter options must be a mapping")
        unknown = sorted(set(raw) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(
                "unknown native adapter options: " + ", ".join(unknown)
            )
        from .physics_suites import suite_members

        merged = suite_members(raw)
        try:
            value = cls(**merged)
        except TypeError as exc:
            raise ValueError(f"invalid native adapter options: {exc}") from exc
        value.validate()
        return value

    @property
    def normalized(self) -> dict[str, object]:
        """Every option, validated, with its default filled in: what the
        suite is built from.  ``from_mapping(normalized)`` rebuilds these
        options exactly; ``from_mapping(identity)`` does NOT (an option the
        identity drops comes back as its default), so nothing that runs a
        scheme may be built from the identity.

        A methane or nitrous oxide override left at None is left out: the
        normalized options are stored in the config and written into
        receipts, which must read as they did before those options existed,
        and ``from_mapping`` fills the None back in."""
        payload = asdict(self)
        for name in _DATED_UNLESS_SET:
            if payload[name] is None:
                del payload[name]
        # An unset trigger factor (it follows the entrainment factor) is
        # left out for the same reason: a TOML config cannot carry None.
        if payload["ntiedtke_trigger_entrainment_factor"] is None:
            del payload["ntiedtke_trigger_entrainment_factor"]
        if payload["suite"] is None:
            del payload["suite"]
        if payload["shallow_cumulus"] == "none":
            del payload["shallow_cumulus"]
        if str(payload["cumulus"]).lower() != "gfs_sas":
            del payload["sas_pgcon"]
            del payload["sas_shalconv"]
        if payload["tempo_cloud_optics"] == "morrison":
            del payload["tempo_cloud_optics"]
        if payload["tempo_water_closure"] == "none":
            del payload["tempo_water_closure"]
        if payload["radiation_cloud_fraction"] == "xu-randall":
            del payload["radiation_cloud_fraction"]
        if payload["radiation_convective_cloud"] == "none":
            del payload["radiation_convective_cloud"]
        if float(payload["tempo_subgrid_cloud_s"]) == 0.0:
            del payload["tempo_subgrid_cloud_s"]
        return payload

    @property
    def identity(self) -> dict[str, object]:
        payload = asdict(self)
        # A gas on its dated table changes nothing an earlier checkpoint
        # was written under (the options did not exist); a number does.
        for name in _DATED_UNLESS_SET:
            if payload[name] is None:
                del payload[name]
        # The identity carries every normalised option and the config hash
        # (and so every checkpoint's restart admission) is built from it.
        # A scheme-scoped flag joins only under the scheme that reads it:
        # under cumulus="gf" or "none" the New Tiedtke closure flag changes
        # no arithmetic, so it must not move the hash of a Grell-Freitas
        # checkpoint (tests/test_arwen_global_vertical_surface_stretched.py
        # pins that hash), while under cumulus="ntiedtke" the two closures
        # are different trajectories and never share one.
        if self.cumulus_scheme != "ntiedtke":
            del payload["ntiedtke_tiedtke_closure"]
        # The storm-intensity switches join only when they change the
        # arithmetic, so every New Tiedtke checkpoint written before they
        # existed keeps its hash.
        if self.cumulus_scheme != "ntiedtke" or self.ntiedtke_momentum_transport:
            del payload["ntiedtke_momentum_transport"]
        for name in NTIEDTKE_FACTORS:
            if self.cumulus_scheme != "ntiedtke" or float(getattr(self, name)) == 1.0:
                del payload[name]
        if (self.cumulus_scheme != "ntiedtke"
                or self.ntiedtke_trigger_entrainment_factor is None):
            del payload["ntiedtke_trigger_entrainment_factor"]
        # WRF's thickness-scaled length is the arithmetic every checkpoint
        # before 2026-09-05 was written under, when the option did not
        # exist: spelling it must keep those hashes.  "fixed" is a
        # different trajectory and joins.
        if self.ysu_free_atmosphere_mixing_length == "wrf-layer":
            del payload["ysu_free_atmosphere_mixing_length"]
        if self.cumulus_scheme != "gf" or not self.gf_updraft_only_when_downdraft_dry:
            # The WRF-faithful state keeps the identity Grell-Freitas
            # checkpoints carried before the option existed.
            del payload["gf_updraft_only_when_downdraft_dry"]
        if self.cumulus_scheme != "gf" or not self.gf_resolved_convergence_closure:
            del payload["gf_resolved_convergence_closure"]
        if self.cumulus_scheme != "gf" or not self.gf_shallow_buoyancy_from_cloud_base:
            del payload["gf_shallow_buoyancy_from_cloud_base"]
        if self.cumulus_scheme != "gf" or not self.gf_shallow_blqe_to_cloud_base:
            del payload["gf_shallow_blqe_to_cloud_base"]
        if self.cumulus_scheme != "gf" or self.gf_shallow_depth_min_m == 0:
            del payload["gf_shallow_depth_min_m"]
        if self.cumulus_scheme != "gf" or not self.gf_momentum_transport:
            del payload["gf_momentum_transport"]
        if self.cumulus_scheme != "gf" or self.gf_deep_experiment == 0:
            del payload["gf_deep_experiment"]
        if self.cumulus_scheme != "gf" or self.gf_deep_physics == 0:
            del payload["gf_deep_physics"]
        if self.sfclay_iz0tlnd == 0:
            del payload["sfclay_iz0tlnd"]
        if self.sfclay_ocean_roughness == "wrf":
            del payload["sfclay_ocean_roughness"]
        if self.radiation_between == "hold":
            # The held planes are the arithmetic every checkpoint before
            # the option carried.
            del payload["radiation_between"]
        if (self.radiation_stride_lat, self.radiation_stride_lon) == (1, 1):
            # The model grid: the arithmetic of every checkpoint before it.
            del payload["radiation_stride_lat"]
            del payload["radiation_stride_lon"]
        if self.orographic_drag == "none":
            # The arithmetic every checkpoint before the option carried.
            del payload["orographic_drag"]
        if self.nonorographic_gwd == "none":
            # No non-orographic drag is the arithmetic every checkpoint
            # before the option carried, and its five parameters are not
            # read: they join the identity only with the scheme, so every
            # shipped config keeps its 0.3.0 hash (and every 0.3.0
            # checkpoint its restart admission).
            for name in NOGWD_PARAMETERS:
                del payload[name]
            del payload["nonorographic_gwd"]
        if self.snow_age_refresh == "any":
            # WRF's reset: the arithmetic of every checkpoint before it.
            del payload["snow_age_refresh"]
        if self.snow_fresh_albedo == "livneh":
            # WRF's Livneh lift: the arithmetic of every checkpoint before it.
            del payload["snow_fresh_albedo"]
        if not self.snow_thaw_albedo:
            del payload["snow_thaw_albedo"]
        if self.ozone == "rfmip-median":
            # The arithmetic every checkpoint before the option carried.
            del payload["ozone"]
        if self.ghg_year == "start":
            # The selection every checkpoint before the option carried.
            del payload["ghg_year"]
        # WRF's single droplet number is the arithmetic every checkpoint
        # before the option carried; under it the two values are not read.
        if self.morrison_droplet_number == "fixed":
            del payload["morrison_droplet_number"]
            del payload["morrison_droplet_number_land_cm3"]
            del payload["morrison_droplet_number_ocean_cm3"]
        # The two radiation couplings at their defaults are the call every
        # checkpoint before the options carried.
        if self.radiation_liquid_radius == "scheme":
            del payload["radiation_liquid_radius"]
        if self.radiation_cloud_inhomogeneity == "none":
            del payload["radiation_cloud_inhomogeneity"]
        if self.radiation_aerosol == "none":
            del payload["radiation_aerosol"]
        if self.radiation_cloud_fraction == "xu-randall":
            del payload["radiation_cloud_fraction"]
        if self.radiation_convective_cloud == "none":
            del payload["radiation_convective_cloud"]
        # A config that follows its analysis states no clock; the analysis
        # (initial.analysis_grib, in the identity) is what dates the run.
        if self.start_time_utc is None:
            del payload["start_time_utc"]
        # Ageing on is a new trajectory and always joins the hash; off (the
        # default) is the zero-age arithmetic of 0.1.8 and earlier, and
        # leaves the hash every checkpoint written under it carries.
        if not self.snow_ageing:
            del payload["snow_ageing"]
        if self.suite is None:
            del payload["suite"]
        if self.shallow_cumulus == "none":
            del payload["shallow_cumulus"]
        if self.cumulus_scheme != "gfs_sas":
            del payload["sas_pgcon"]
            del payload["sas_shalconv"]
        if self.microphysics != "tempo" or self.tempo_cloud_optics == "morrison":
            del payload["tempo_cloud_optics"]
        if self.microphysics != "tempo" or self.tempo_water_closure == "none":
            del payload["tempo_water_closure"]
        if self.microphysics != "tempo" or float(self.tempo_subgrid_cloud_s) == 0.0:
            del payload["tempo_subgrid_cloud_s"]
        del payload["open_water_evaporation_ceiling_kg_m2_day"]
        del payload["open_water_evaporation_refusal"]
        del payload["open_water_exchange"]
        return payload

    @property
    def orographic_drag_enabled(self) -> bool:
        return self.orographic_drag != "none"

    @property
    def nonorographic_gwd_enabled(self) -> bool:
        return self.nonorographic_gwd != "none"

    @property
    def cumulus_enabled(self) -> bool:
        return self.cumulus_scheme is not None

    @property
    def cumulus_scheme(self) -> str | None:
        """``"gf"``, ``"ntiedtke"``, ``"own"`` or None for cumulus="none"."""
        name = str(self.cumulus).lower()
        return None if name == "none" else name

    @property
    def uses_grell_freitas(self) -> bool:
        return self.cumulus_scheme == "gf"

    @property
    def cumulus_component(self) -> str | None:
        """The name the component order carries for the cumulus slot."""
        scheme = self.cumulus_scheme
        return None if scheme is None else CUMULUS_COMPONENTS[scheme]

    @property
    def start_time(self) -> datetime:
        text = self.start_time_utc
        if text is None:
            raise ValueError(
                "the native suite has no forecast clock: start_time_utc is "
                "filled from the analysis valid time when the model is built "
                "(arwen_global.clock), or stated in the config for a run with "
                "no analysis"
            )
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        value = datetime.fromisoformat(text)
        if value.tzinfo is None:
            raise ValueError("start_time_utc must carry an explicit UTC offset")
        return value.astimezone(timezone.utc)

    def _gas_overrides(self) -> dict[str, float]:
        """Mole fraction of every gas whose option is set, by RRTMGP name."""
        out: dict[str, float] = {}
        for gas, (name, scale) in GAS_OPTIONS.items():
            value = getattr(self, name)
            if value is not None:
                out[gas] = float(value) * scale
        return out

    def greenhouse_gas_overrides(self, valid: datetime | None = None
                                 ) -> dict[str, float]:
        """The well-mixed gas mole fractions handed to RRTMGP over its
        climatology: the dated present-day CO2, CH4 and N2O of ``valid``'s
        year (the start time when None), with ``trace_co2_ppm``,
        ``trace_ch4_ppb`` and ``trace_n2o_ppb`` over their gas wherever one
        is set."""
        from .greenhouse_gases import present_day_greenhouse_gases

        gases = present_day_greenhouse_gases(
            self.start_time if valid is None else valid)
        gases.update(self._gas_overrides())
        return gases

    def greenhouse_gas_record(self, duration_s: float | None = None
                              ) -> dict[str, object]:
        """The receipt's record of what the radiation ran with, its source
        named, and which gases an option overrode.  Under
        ``ghg_year = "valid"`` it needs the run's ``duration_s`` for the
        year-by-year schedule."""
        from datetime import timedelta

        from .greenhouse_gases import greenhouse_gas_record

        overrides = self._gas_overrides() or None
        end = None
        if self.ghg_year == "valid":
            if duration_s is None:
                raise ValueError(
                    "the ghg_year = \"valid\" record needs the run's duration")
            end = self.start_time + timedelta(seconds=float(duration_s))
        return greenhouse_gas_record(
            self.start_time, overrides, rule=self.ghg_year, end=end)

    def validate(self) -> None:
        if self.acknowledgement != NATIVE_PHYSICS_ACKNOWLEDGEMENT:
            raise ValueError(
                "native adapter acknowledgement must be exactly "
                f"{NATIVE_PHYSICS_ACKNOWLEDGEMENT!r}"
            )
        if self.start_time_utc is not None:
            _ = self.start_time
        required = {
            "radiation": (self.radiation, "rrtmgp"),
            "surface_layer": (self.surface_layer, "sfclay"),
            "land_surface": (self.land_surface, self.land_surface if self.land_surface in {"noah", "noahmp"} else "noah"),
            "pbl": (self.pbl, self.pbl if self.pbl in {"ysu", "satmedmf", "satmedmf_fp32", "satmedmf_fp64"} else "ysu"),
            "microphysics": (self.microphysics, self.microphysics if self.microphysics in {"morrison", "tempo"} else "morrison"),
        }
        for name, (actual, admitted) in required.items():
            if str(actual).lower() != admitted:
                raise ValueError(
                    f"Level-5 built-in adapter admits {name}={admitted!r}, "
                    f"got {actual!r}"
                )
        if str(self.cumulus).lower() not in {*CUMULUS_COMPONENTS, "none"}:
            raise ValueError(
                "Level-5 built-in adapter admits cumulus='gf' (WRF-v4.6.1 "
                "Grell-Freitas, arwen_global/core/kernels/gf.cu), cumulus='ntiedtke' "
                "(WRF-v4.6.1 New Tiedtke, arwen_global/core/kernels/ntiedtke.cu), "
                "cumulus='own' (arwen-massflux-v1, arwen_global/physics/"
                "arwen_massflux.py) or cumulus='none', "
                "or cumulus='gfs_sas' (the engine's SAS, gpuwm.core.sas, WRF "
                f"cu_physics = 94), got {self.cumulus!r}"
            )
        if self.gf_ishallow not in {0, 1} or isinstance(self.gf_ishallow, bool):
            raise ValueError("gf_ishallow must be 0 or 1")
        if self.suite is not None:
            # Options built directly (not through from_mapping) are held to
            # the same rule: the suite's members are its own.
            from .physics_suites import resolve_suite, suite_members

            if self.suite != resolve_suite(self.suite).name:
                raise ValueError(
                    f"suite must be spelled {resolve_suite(self.suite).name!r}, "
                    f"got {self.suite!r}")
            suite_members(asdict(self))
        if str(self.shallow_cumulus).lower() not in SHALLOW_CUMULUS_SCHEMES:
            raise ValueError(f"shallow_cumulus must be one of {sorted(SHALLOW_CUMULUS_SCHEMES)}, got {self.shallow_cumulus!r}")
        if self.tempo_water_closure not in {"none", "trim"}:
            raise ValueError(
                "tempo_water_closure must be 'none' (0.4.0's TEMPO route) or "
                "'trim' (water a TEMPO call creates is taken back out of its "
                f"snow and graupel gains), got {self.tempo_water_closure!r}")
        if (isinstance(self.tempo_subgrid_cloud_s, bool)
                or not isinstance(self.tempo_subgrid_cloud_s, (int, float))
                or not math.isfinite(float(self.tempo_subgrid_cloud_s))
                or not 0.0 <= float(self.tempo_subgrid_cloud_s) <= 86400.0):
            raise ValueError(
                "tempo_subgrid_cloud_s must be a finite number in [0, 86400] seconds, "
                f"got {self.tempo_subgrid_cloud_s!r}")
        if self.tempo_cloud_optics not in {"morrison", "thompson"}:
            raise ValueError(
                "tempo_cloud_optics must be 'morrison' (mp_physics 10's cloud "
                "optics, 0.4.0's TEMPO route) or 'thompson' (mp_physics 8's), "
                f"got {self.tempo_cloud_optics!r}")
        if self.sas_shalconv not in {0, 1} or isinstance(self.sas_shalconv, bool):
            raise ValueError("sas_shalconv must be 0 or 1")
        if isinstance(self.sas_pgcon, bool) or not math.isfinite(float(self.sas_pgcon)):
            raise ValueError("sas_pgcon must be finite")
        if not isinstance(self.ntiedtke_tiedtke_closure, bool):
            raise ValueError("ntiedtke_tiedtke_closure must be true or false")
        if not isinstance(self.ntiedtke_momentum_transport, bool):
            raise ValueError("ntiedtke_momentum_transport must be true or false")
        for name, (low, high) in NTIEDTKE_FACTORS.items():
            factor = getattr(self, name)
            if (isinstance(factor, bool) or not isinstance(factor, (int, float))
                    or not math.isfinite(float(factor))
                    or not low <= float(factor) <= high):
                raise ValueError(f"{name} must be a number in [{low:g}, {high:g}]")
        trigger = self.ntiedtke_trigger_entrainment_factor
        if trigger is not None:
            low, high = NTIEDTKE_FACTORS["ntiedtke_entrainment_factor"]
            if (isinstance(trigger, bool) or not isinstance(trigger, (int, float))
                    or not math.isfinite(float(trigger))
                    or not low <= float(trigger) <= high):
                raise ValueError(
                    "ntiedtke_trigger_entrainment_factor must be unset or a "
                    f"number in [{low:g}, {high:g}]")
        if not isinstance(self.gf_updraft_only_when_downdraft_dry, bool):
            raise ValueError("gf_updraft_only_when_downdraft_dry must be true or false")
        if not isinstance(self.gf_momentum_transport, bool):
            raise ValueError("gf_momentum_transport must be true or false")
        if isinstance(self.gf_deep_experiment, bool) or self.gf_deep_experiment not in (0, 2, 3, 4, 5, 6, 7, 8):
            raise ValueError("gf_deep_experiment must be 0 or 2 to 8")
        # Only bits 1, 2, 4, 8, 32, 64, 128 and 256 exist in gf.cu; any other bit
        # compiled a kernel identical to the one without it under a different
        # config hash.  64 and 128 are two settings of one cap and exclude each other.
        if (isinstance(self.gf_deep_physics, bool) or not isinstance(self.gf_deep_physics, int)
                or not 0 <= self.gf_deep_physics <= 511 or self.gf_deep_physics & 16
                or (self.gf_deep_physics & 192) == 192):
            raise ValueError("gf_deep_physics must be an integer bit set of 1, 2, 4, 8, 32, 64, 128 and 256 "
                             "(64 and 128 not together)")
        if not isinstance(self.snow_ageing, bool):
            raise ValueError("snow_ageing must be true or false")
        if self.snow_age_refresh not in {"any", "amount"}:
            raise ValueError(
                "snow_age_refresh must be 'any' (WRF ALCALC: any snowfall makes "
                "the pack new) or 'amount' (Noah-MP SNOW_AGE: by the new snow "
                f"over 1 kg/m2), got {self.snow_age_refresh!r}")
        if not isinstance(self.snow_thaw_albedo, bool):
            raise ValueError("snow_thaw_albedo must be true or false")
        if self.snow_fresh_albedo not in {"livneh", "masked"}:
            raise ValueError(
                "snow_fresh_albedo must be 'livneh' (WRF ALCALC: snoalb lifted "
                "half way to 0.85) or 'masked' (snoalb is the fresh value, only "
                f"the exposed snow ages), got {self.snow_fresh_albedo!r}")
        if self.snow_age_refresh != "any" and not self.snow_ageing:
            raise ValueError(
                "snow_age_refresh = 'amount' needs snow_ageing = true: without "
                "it the age is rebuilt as zeros on every land call, so there is "
                "no age for a snowfall to refresh")
        if not isinstance(self.gf_resolved_convergence_closure, bool):
            raise ValueError("gf_resolved_convergence_closure must be true or false")
        if not isinstance(self.gf_shallow_buoyancy_from_cloud_base, bool):
            raise ValueError("gf_shallow_buoyancy_from_cloud_base must be true or false")
        if not isinstance(self.gf_shallow_blqe_to_cloud_base, bool):
            raise ValueError("gf_shallow_blqe_to_cloud_base must be true or false")
        if (isinstance(self.gf_shallow_depth_min_m, bool)
                or not isinstance(self.gf_shallow_depth_min_m, int)
                or not 0 <= self.gf_shallow_depth_min_m <= 5000):
            raise ValueError("gf_shallow_depth_min_m must be a whole number of metres, 0..5000")
        if self.nonorographic_gwd not in {"none", "scinocca"}:
            raise ValueError(f"nonorographic_gwd must be none or scinocca, got {self.nonorographic_gwd!r}")
        if self.orographic_drag not in {"none", "kim-gwdo", "gsl"}:
            raise ValueError(
                "orographic_drag must be 'none' or 'kim-gwdo' (WRF gwd_opt = 1, "
                "arwen_global/core/kernels/terrain_drag.cu), or 'gsl' (WRF "
                "gwd_opt = 3, the engine's gpuwm.core.terrain_drag), got "
                f"{self.orographic_drag!r}")
        if self.ozone not in {"cam-zonal-monthly", "rfmip-median"}:
            raise ValueError("ozone must be 'cam-zonal-monthly' or 'rfmip-median'")
        from .radiation_between import validate_mode

        validate_mode(self.radiation_between)
        from .radiation_grid import validate_strides

        validate_strides(self.radiation_stride_lat, self.radiation_stride_lon)
        if self.ghg_year not in {"start", "valid"}:
            raise ValueError(
                f"ghg_year must be 'start' or 'valid', got {self.ghg_year!r}")
        if self.radiation_validation_mode not in {"fused", "full"}:
            raise ValueError("radiation_validation_mode must be 'fused' or 'full'")
        if self.radiation_liquid_radius not in RADIATION_LIQUID_RADIUS_MODES:
            raise ValueError(
                "radiation_liquid_radius must be one of "
                f"{sorted(RADIATION_LIQUID_RADIUS_MODES)}, got "
                f"{self.radiation_liquid_radius!r}"
            )
        if self.radiation_cloud_inhomogeneity not in CLOUD_INHOMOGENEITY_FACTORS:
            raise ValueError(
                "radiation_cloud_inhomogeneity must be one of "
                f"{sorted(CLOUD_INHOMOGENEITY_FACTORS)}, got "
                f"{self.radiation_cloud_inhomogeneity!r}"
            )
        if self.radiation_aerosol not in AEROSOL_CLIMATOLOGIES:
            raise ValueError(
                "radiation_aerosol must be one of "
                f"{sorted(AEROSOL_CLIMATOLOGIES)}, got {self.radiation_aerosol!r}"
            )
        if self.radiation_convective_cloud not in ("none", "samf"):
            raise ValueError(
                "radiation_convective_cloud must be 'none' or 'samf', got "
                f"{self.radiation_convective_cloud!r}")
        if self.radiation_convective_cloud == "samf" and str(self.cumulus).lower() != "gfs_sas":
            raise ValueError(
                "radiation_convective_cloud = 'samf' reads the convective cloud "
                "the engine's SAS diagnoses; it needs cumulus = 'gfs_sas', got "
                f"{self.cumulus!r}")
        if self.radiation_cloud_fraction not in ("xu-randall", "thompson2016"):
            raise ValueError(
                "radiation_cloud_fraction must be 'xu-randall' (WRF icloud = 1) "
                "or 'thompson2016' (WRF icloud = 3), got "
                f"{self.radiation_cloud_fraction!r}")
        if (self.radiation_cloud_fraction == "thompson2016"
                and str(self.microphysics).lower() not in ("tempo", "morrison")):
            raise ValueError(
                "radiation_cloud_fraction = 'thompson2016' reads cloud water "
                "and cloud ice (WRF refuses icloud = 3 without both, "
                "module_radiation_driver.F:1504); microphysics "
                f"{self.microphysics!r} is not one this package couples it to")
        if self.sfclay_option not in {1, 91}:
            raise ValueError("sfclay_option must be 1 or 91")
        if self.sfclay_iz0tlnd not in {0, 1, 2, 3} or isinstance(self.sfclay_iz0tlnd, bool):
            raise ValueError("sfclay_iz0tlnd must be 0, 1, 2 or 3")
        if self.sfclay_ocean_roughness not in {"wrf", "coare35"}:
            raise ValueError("sfclay_ocean_roughness must be wrf or coare35")
        if self.ysu_topdown_pblmix not in {0, 1}:
            raise ValueError("ysu_topdown_pblmix must be 0 or 1")
        # The mode table is the CARRIED contract's, and the kernel that
        # switches on it is carried beside it.  Until 2026-09-09 a second
        # refusal stood here for the engine that could not run "fixed" -- its
        # launcher took no flag and its kernel one fewer argument -- and it
        # is retired because that kernel now travels with this package.
        if self.ysu_free_atmosphere_mixing_length not in YSU_FREE_ATMOSPHERE_MIXING_LENGTHS:
            raise ValueError(
                "ysu_free_atmosphere_mixing_length must be one of "
                f"{sorted(YSU_FREE_ATMOSPHERE_MIXING_LENGTHS)}, got "
                f"{self.ysu_free_atmosphere_mixing_length!r}"
            )
        if self.morr_rimed_ice not in {0, 1}:
            raise ValueError("morr_rimed_ice must be 0 or 1")
        if self.morrison_droplet_number not in MORRISON_DROPLET_NUMBER_MODES:
            raise ValueError(
                "morrison_droplet_number must be one of "
                f"{sorted(MORRISON_DROPLET_NUMBER_MODES)}, got "
                f"{self.morrison_droplet_number!r}"
            )
        for name in ("morrison_droplet_number_land_cm3",
                     "morrison_droplet_number_ocean_cm3"):
            raw = getattr(self, name)
            # Morrison's own droplet bounds are a 1-60 um mean diameter
            # clamp, not a number range; 1 to 2000 cm-3 spans every
            # published cloud regime (Thompson's Nt_c_max is 1999 cm-3).
            if (isinstance(raw, bool) or not isinstance(raw, (int, float))
                    or not math.isfinite(float(raw))
                    or not 1.0 <= float(raw) <= 2000.0):
                raise ValueError(f"{name} must be a number in [1, 2000] cm-3")
        if self.noah_thermal_conductivity_option not in {1, 2}:
            raise ValueError("noah_thermal_conductivity_option must be 1 or 2")
        if self.wrf_rrtmg_compatibility not in {"none", "wrf-v4.6.1-v1", "wrf-v4.6.1-v2"}:
            raise ValueError("unknown wrf_rrtmg_compatibility identity")
        for name in (
            "radiation_interval_s", "land_surface_interval_s", "dx_m",
            "water_fix_tolerance_kg_m2", "energy_change_advisory_j_m2",
            "initial_pbl_height_m", "initial_soil_temperature_k",
            "initial_soil_water_fraction",
            "stratospheric_floor_k", "stratospheric_floor_pa",
            "stratospheric_relaxation_time_s",
        ):
            raw = getattr(self, name)
            if isinstance(raw, bool) or not math.isfinite(float(raw)):
                raise ValueError(f"{name} must be finite")
        if self.trace_co2_ppm is not None and (
            isinstance(self.trace_co2_ppm, bool)
            or not math.isfinite(float(self.trace_co2_ppm))
            or not 0.0 < float(self.trace_co2_ppm) < 1.0e4
        ):
            raise ValueError(
                "trace_co2_ppm must be None (the dated present-day table) "
                "or a finite concentration in (0, 1e4) ppm"
            )
        for name in ("trace_ch4_ppb", "trace_n2o_ppb"):
            raw = getattr(self, name)
            if raw is None:
                continue
            if (isinstance(raw, bool) or not isinstance(raw, (int, float))
                    or not math.isfinite(float(raw))
                    or not 0.0 < float(raw) < TRACE_PPB_LIMIT):
                raise ValueError(
                    f"{name} must be None (the dated present-day table) or "
                    f"a finite concentration in (0, {TRACE_PPB_LIMIT:g}) "
                    f"ppb, got {raw!r}"
                )
        if self.radiation_interval_s <= 0.0 or self.land_surface_interval_s <= 0.0:
            raise ValueError("native physics intervals must be positive")
        if self.stratospheric_floor_pa <= 0.0:
            raise ValueError("stratospheric_floor_pa must be positive")
        if self.stratospheric_relaxation_time_s <= 0.0:
            raise ValueError("stratospheric_relaxation_time_s must be positive")
        if self.radiation_column_chunk < 1:
            raise ValueError("radiation_column_chunk must be positive")
        if (
            isinstance(self.cumulus_column_chunk, bool)
            or int(self.cumulus_column_chunk) != self.cumulus_column_chunk
            or self.cumulus_column_chunk < 1
        ):
            raise ValueError("cumulus_column_chunk must be a positive integer")
        if self.dx_m <= 0.0 or self.water_fix_tolerance_kg_m2 < 0.0:
            raise ValueError("dx_m must be positive and water tolerance nonnegative")
        if self.energy_change_advisory_j_m2 < 0.0:
            raise ValueError("energy_change_advisory_j_m2 must be nonnegative")
        if not 0.0 <= self.initial_soil_water_fraction <= 1.0:
            raise ValueError("initial_soil_water_fraction must lie in [0,1]")
        default_water_tolerance = type(self).__dataclass_fields__[
            "water_fix_tolerance_kg_m2"
        ].default
        if self.water_fix_tolerance_kg_m2 != default_water_tolerance:
            raise ValueError(
                "water_fix_tolerance_kg_m2 is measured and reported, not "
                "enforced: no gate consumes it, so setting "
                f"{self.water_fix_tolerance_kg_m2!r} would change nothing about "
                "when the run refuses.  Read the measured residual from the "
                "receipt tracker maximum_native_water_residual_kg_m2 instead."
            )
        for name in ("land_ice_category", "urban_category"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or int(value) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("use_monthly_albedo", "read_lai_2d"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be true or false")
        ceiling = self.open_water_evaporation_ceiling_kg_m2_day
        if (isinstance(ceiling, bool) or not isinstance(ceiling, (int, float))
                or not math.isfinite(float(ceiling)) or float(ceiling) <= 0.0):
            raise ValueError(
                "open_water_evaporation_ceiling_kg_m2_day must be a finite "
                "positive kg/m2 per 24 h; open_water_evaporation_refusal = "
                "false reports the watch without refusing")
        if not isinstance(self.open_water_evaporation_refusal, bool):
            raise ValueError("open_water_evaporation_refusal must be true or false")
        if not isinstance(self.open_water_exchange, bool):
            raise ValueError("open_water_exchange must be true or false")


def world_air_options(options: Mapping[str, object], world) -> dict[str, object]:
    """The native adapter options a run on ``world`` radiates with.

    ``options`` is the config's ``[physics] native_adapter_options`` (raw
    or normalized); ``world`` its ``cfg.world`` (or None).  For Earth, for
    None and for a world whose air is Earth's, the result is a plain copy of
    ``options``: no world code changes an Earth run.  Otherwise each gas
    the world's ``[world.air]`` names as a number (co2_ppm, ch4_ppb,
    n2o_ppb) is written onto its option (trace_co2_ppm, trace_ch4_ppb,
    trace_n2o_ppb); a gas left "dated" keeps the option's own value.

    Refused by name: a gas the world sets that the options also set (the
    config reader refuses the CO2 pair at load; this is the same rule at the
    point the physics is built, for every gas).

    The result is NOT for the config: the world joins the config hash
    through its own identity, and writing its gases into the stored options
    as well would count them twice and make a config written back out from
    them carry the same gas in two places."""
    out = dict(options)
    if world is None or world.is_earth or not world.changes_air:
        return out
    for key, name in WORLD_AIR_OPTIONS.items():
        value = getattr(world.air, key)
        if isinstance(value, str):
            # "dated": the option (None, or an arm's own number) stands.
            continue
        if out.get(name) is not None:
            raise ValueError(
                f"world.air.{key} and [physics] native_adapter_options "
                f"{name} both set the {key.split('_')[0].upper()}: name it "
                "in one place")
        out[name] = float(value)
    return out


def world_air_physics_refusal(world, physics_mode: str) -> str | None:
    """Why ``world``'s air cannot be radiated under ``physics_mode``, or
    None.  Only the native suite's RRTMGP reads trace gases; the reference
    suite's gray radiation has no CO2, methane or nitrous oxide in it, and
    physics "none" has no radiation at all, so a changed air there would be
    a label on an unchanged run."""
    if world is None or world.is_earth or not world.changes_air:
        return None
    if physics_mode == "arwen-native":
        return None
    gases = ", ".join(
        f"world.{name}" for name in world.changed_settings()
        if name.startswith("air."))
    return (
        f"world {world.label!r} changes its air ({gases}), "
        f"and physics.mode = {physics_mode!r} radiates no trace gas: only "
        "the native suite's RRTMGP reads CO2, methane and nitrous oxide, so "
        "set physics.mode = \"arwen-native\" or leave [world.air] dated")


__all__ = [
    "CUMULUS_COMPONENTS", "GAS_OPTIONS", "NativePhysicsOptions",
    "TRACE_PPB_LIMIT", "WORLD_AIR_OPTIONS", "world_air_options",
    "world_air_physics_refusal",
]
