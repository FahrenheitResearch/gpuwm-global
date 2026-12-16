"""The ocean-only driver (design L2, ``gpuwm-global ocean run``): the dynamic
ocean forced by the GODAS pentads' surface fluxes, linear in time between
pentad centres, with an optional SST-restoring arm.

Opt-in (experimental, off by default): a tripolar grid (``build-grid --kind
tripolar_025``) runs the GFSv17-class configuration (``--preset gfsv17``, its
default there: 900 s step, stage-2 mixing, biharmonic Smagorinsky viscosity,
no GM, no sponge; the stage-1 configuration is refused on it,
TRIPOLAR_STAGE1_REFUSAL), ``--sea-ice mevp_5cat`` steps the 5-category mEVP sea ice with it
(started from an OISST day's ice concentration, ``--ice-start``), and
``--maps`` draws SST, sea level, ice and current maps with gpuwm's renderer.
In this ocean-only run the ice's air is the stand-in of sea_ice_mevp.py (air
-10 C, longwave 220 W m-2: GODAS carries no air temperature or longwave) and
its stress is GODAS's; the run's rows say so.

Resumable: a state checkpoint (``state-<step>.npz``, every array of the
state, bitwise) is written every ``checkpoint_days``; a run started again
in the same folder continues from the newest one, and says so on its first
line.  ``--fresh`` (``fresh=True``) starts over instead: the run's own files
in the folder (:data:`RUN_FILES`) are removed first.  Rows go to
``rows.jsonl`` once a model day.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import time

import numpy as np

from .diagnostics import rows as ocean_rows
from .grid import OceanGrid, sha256_of
from .init import OceanInit, Targets, bracket, godas_forcing, pentad_center
from .model import OceanModel, OceanParams, STATE_DTYPES


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


class GodasForcing:
    def __init__(self, grid, godas_dir, xp):
        self.grid = grid
        self.dir = Path(godas_dir)
        self.dates = sorted(datetime.strptime(p.name.split(".")[2], "%Y%m%d")
                            for p in self.dir.glob("godas.P.*.grb"))
        self.xp = xp
        self.cache = {}

    def _pentad(self, d):
        if d not in self.cache:
            if len(self.cache) > 3:
                self.cache.pop(sorted(self.cache)[0])
            f = godas_forcing([(self.dir / f"godas.P.{d:%Y%m%d}.grb", 1.0)], self.grid)
            self.cache[d] = {k: self.xp.asarray(v) for k, v in f.items()}
        return self.cache[d]

    def at(self, when: datetime) -> dict:
        d0, d1, w = bracket(self.dates, when)
        a, b = self._pentad(d0), self._pentad(d1)
        return {k: (1.0 - w) * a[k] + w * b[k] for k in a}


#: The frazil (J m-2) an ocean step formed, which the next sea-ice step takes in: carried in the ice checkpoint.
#: THE BREAKAGE IT PREVENTS: a run resumed from a checkpoint started its first ice step without the last step's
#: frazil and left the uninterrupted run from there (with init.Targets' restoring-target cache, the other cause:
#: the 1 degree tripolar run with 5-category ice resumed at day 15 was 0.06 K apart in SST a day later; with
#: both fixed its day-30 checkpoint and sea-ice state equal the uninterrupted run's as whole files).
FRAZIL_KEY = "carried_frazil_j_m2"


def save_state(path: Path, state: dict, meta: dict) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **{k: _host(v) for k, v in state.items()}, meta_json=json.dumps(meta))
    tmp.replace(path)


def load_state(path: Path, xp) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta_json"]))
        state = {k: xp.asarray(d[k]) for k in STATE_DTYPES}
    return state, meta


#: the GFSv17-class configuration (opt-in): the drop's operational 1/4 degree settings
GFSV17_PARAMS = dict(dt=900.0, gm=False, kpp=True, mixing_stage2=True, sponge=False,
                     visc_a_min=50.0, visc_smag=0.0, visc_biharmonic=0.06,
                     visc_biharmonic_min=1.0e9, grid="tripolar_025")


#: The tripolar grid GFSV17_PARAMS were set for (the quarter degree: 1440 columns).
GFSV17_NX = 1440


def gfsv17_settings(grid) -> dict:
    """GFSV17_PARAMS for this tripolar grid.  On a grid coarser than the quarter degree (the 1 degree
    tripolar grid) the Laplacian Smagorinsky viscosity of the package's 1 degree configuration
    (``visc_smag`` = OceanParams' 2.0) acts beside the biharmonic one; the quarter degree is unchanged.

    THE BREAKAGE IT PREVENTS: the 1 degree tripolar grid ran the quarter degree's lateral friction alone
    (biharmonic Smagorinsky, a 50 m2 s-1 Laplacian floor and no Laplacian Smagorinsky), and nothing damped the
    flow the momentum advection drove through a corner of the Canadian Arctic Archipelago's channels at its
    30 km cells: from day 10 of the 1 degree run from 2026-10-15 a surface jet grew near 76N 275-278E (Jones
    Sound) to 3.5 m s-1 by day 13 and 6.6 m s-1 by day 18, the same in every numerics, in 0.5.1 as published
    and with the sea ice off; with the momentum advection off it did not grow, and a twenty-fold Laplacian
    floor only delayed it (4.2 m s-1 by day 30).  With the Laplacian Smagorinsky the same 30 days stay under
    1.4 m s-1 everywhere (tests/test_ocean_dyn_tripolar_friction.py holds the setting)."""
    out = dict(GFSV17_PARAMS)
    if int(grid.nx) < GFSV17_NX:
        out["visc_smag"] = OceanParams().visc_smag
    return out


#: GODAS's own SST relaxation as a piston velocity (m/day): its 10 m top level relaxed to the
#: weekly OI SST over 5 days (Behringer 2007).  GODAS's THFLX is R2's flux plus that relaxation term.
GODAS_SST_PISTON_M_PER_DAY = 10.0 / 5.0


def tripolar_sst_restoring_days(grid, piston_m_per_day: float = GODAS_SST_PISTON_M_PER_DAY) -> float:
    """The restoring time (days) of a tripolar grid's top level toward the
    pentads' SST that gives GODAS's own relaxation (on by default in a
    tripolar grid's ocean-only run; 1 day on the 2 m level, about
    95 W m-2 K-1).

    The THFLX the run is forced with is NCEP R2's flux plus the term that
    relaxes GODAS's top level to observed SST.  Applied without that
    relaxation it is a fixed flux that no SST answers, and all of it
    (GODAS carries no shortwave) enters the top level, 2 m on this grid
    (10 m on the stage-1 grid).  Where the wind is weak and the flux into
    the sea large, KPP's stable boundary layer stays inside that level and
    it heats at the flux over 2 m of water."""
    top_m = float(grid.z_edges_m[1] - grid.z_edges_m[0])
    return top_m / float(piston_m_per_day)


#: Why a tripolar grid does not take the stage-1 configuration (its 3600 s step and 1 degree
#: settings): measured on the 1/4 degree grid from GODAS 2026-10-20 00Z.
TRIPOLAR_STAGE1_REFUSAL = (
    "the stage-1 configuration is the 1 degree grid's: on a tripolar grid its 3600 s step blows up "
    "the bipolar cap (the 1/4 degree grid from GODAS 2026-10-20: 264 C at hour 3 north of Greenland, "
    "non-finite by hour 9); a tripolar grid runs the GFSv17-class configuration (--preset gfsv17, "
    "900 s), its default")


def resolve_preset(grid, preset: str | None) -> str:
    """The configuration a run takes: the grid's own when none is named (stage1 on the
    1 degree grid, gfsv17 on a tripolar grid); stage1 named on a tripolar grid is refused."""
    tripolar = bool(getattr(grid, "tripolar", False))
    if preset is None:
        return "gfsv17" if tripolar else "stage1"
    if preset == "stage1" and tripolar:
        raise ValueError(TRIPOLAR_STAGE1_REFUSAL)
    return preset


def gfsv17_params(grid, sea_ice: str = "none") -> OceanParams:
    """The GFSv17-class parameters for a tripolar grid (refused on any other)."""
    from dataclasses import replace

    if not getattr(grid, "tripolar", False):
        raise ValueError("the gfsv17 configuration runs on the tripolar 1/4 degree grid: build it with "
                         "`gpuwm-global ocean build-grid --kind tripolar_025` and its start with build-init")
    p = replace(OceanParams(), **gfsv17_settings(grid), sea_ice=sea_ice)
    return replace(p, substeps=grid.barotropic_substeps(p.dt))


def _ice_rows(ice_model, ice_st, grid, xp) -> dict:
    a = _host(ice_st["a_cat"]).sum(axis=0)
    vol = _host(ice_st["v_cat"]).sum(axis=0)
    area = np.broadcast_to(grid.area, a.shape) * grid.wet
    lat = getattr(grid, "lat_t2", None)
    lat = np.broadcast_to(grid.lat_t[:, None], a.shape) if lat is None else lat
    out = {}
    for name, hemi in (("nh", lat > 0.0), ("sh", lat < 0.0)):
        edge = (a >= 0.15) & hemi
        out[f"ice_extent_{name}_1e6_km2"] = float((area * edge).sum()) / 1e12
        out[f"ice_area_{name}_1e6_km2"] = float((area * a * hemi).sum()) / 1e12
        ai = float((area * a * edge).sum())
        out[f"ice_mean_thickness_{name}_m"] = float((area * vol * edge).sum()) / ai if ai > 0 else None
        out[f"ice_max_thickness_{name}_m"] = float(np.where(edge, vol / np.maximum(a, 1e-6), 0.0).max())
    e, v, s, _ = ice_model.contents(ice_st)
    b = _host(ice_st["ice_books"])
    from .sea_ice_mevp import ICE_BOOKS

    ii = ICE_BOOKS.index
    out["ice_energy_book_residual_rel"] = ((e - b[ii("energy0_j")] - b[ii("energy_sources_j")])
                                           / abs(e) if e else 0.0)
    out["ice_volume_book_residual_rel"] = ((v - b[ii("volume0_m3")] - b[ii("volume_sources_m3")])
                                           / v if v else 0.0)
    return out


def _deep_rows(grid, state) -> dict:
    """The fastest current at any depth and below 500 m, and where."""
    u = np.abs(_host(state["u"]))
    v = np.abs(_host(state["v"]))
    spd = np.maximum(u, v)
    lat = getattr(grid, "lat_t2", None)
    lon = getattr(grid, "lon_t2", None)
    if lat is None:
        lat, lon = np.meshgrid(grid.lat_t, grid.lon_t, indexing="ij")
    out = {}
    for name, sel in (("any", np.ones(grid.nz, bool)), ("below500", grid.z_t_nom > 500.0)):
        s = np.where(sel[:, None, None], spd, 0.0)
        k, j, i = np.unravel_index(int(np.argmax(s)), s.shape)
        out[f"ocean_max_speed_{name}_m_s"] = float(s[k, j, i])
        out[f"ocean_max_speed_{name}_where"] = [round(float(lat[j, i]), 2), round(float(lon[j, i]), 2),
                                               round(float(grid.z_t_nom[k]), 1)]
    return out


def restoring_note(days: float) -> str:
    """What every SST reading of a restored run says beside it."""
    return f"restored to observed SST at {days:g} days: not a forecast score"


def _restoring_rows(grid, flux_sum, steps: int) -> dict:
    """The day's mean restoring heat flux (W m-2 into the sea): its area mean over the
    wet cells, and its largest magnitude and where."""
    f = _host(flux_sum) / max(steps, 1)
    wet = np.asarray(grid.wet)
    area = np.broadcast_to(grid.area, f.shape) * wet
    lat = getattr(grid, "lat_t2", None)
    lon = getattr(grid, "lon_t2", None)
    if lat is None:
        lat, lon = np.meshgrid(grid.lat_t, grid.lon_t, indexing="ij")
    a = np.where(wet, np.abs(f), -1.0)
    j, i = np.unravel_index(int(np.argmax(a)), a.shape)
    return {"sst_restoring_flux_mean_w_m2": float((f * area).sum() / area.sum()),
            "sst_restoring_flux_max_abs_w_m2": float(np.abs(f[j, i])),
            "sst_restoring_flux_max_where": [round(float(lat[j, i]), 2), round(float(lon[j, i]) % 360.0, 2),
                                             round(float(f[j, i]), 1)]}


#: What a run writes into its folder, and all that ``--fresh`` removes there.
#: THE BREAKAGE ``--fresh`` PREVENTS (fresh-install walk of 0.5.2): a second
#: ``ocean run`` into the same ``--out`` resumed from the newest state with
#: nothing in its help to say so, so a user rerunning to start over got a
#: resumed run, and its rows appended to the first run's.
RUN_FILES = ("state-*.npz", "ice-state.npz", "ice-state.tmp.npz", "rows.jsonl", "run.json")


def start_over(out: Path) -> list[Path]:
    """Remove the run's own files and map folders in ``out`` (``--fresh``);
    returns what was removed.  Nothing else in the folder is touched."""
    import shutil

    removed = []
    for pattern in RUN_FILES:
        for path in sorted(out.glob(pattern)):
            if path.is_file():
                path.unlink()
                removed.append(path)
    for path in sorted(out.glob("maps-day[0-9][0-9][0-9]")):
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(path)
    return removed


def run(*, grid_path, init_path, godas_dir, start: datetime, days: float, out_dir, xp,
        params: OceanParams | None = None, checkpoint_days: float = 5.0, log=print,
        sst_restore_days: float | None = None, config: str | None = None, sea_ice: str = "none",
        ice_start=None, maps: bool = False, fresh: bool = False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if fresh:
        removed = start_over(out)
        log(f"ocean run: --fresh: starting over in {out}"
            + (f" (removed {len(removed)} files and folders of the earlier run)" if removed else ""))
    grid = OceanGrid.load(grid_path)
    init = OceanInit(init_path)
    if params is None or config is not None:
        config = resolve_preset(grid, config)
    else:
        config = "stage1"  # the caller's own parameters, recorded as before
    if config == "gfsv17":
        params = gfsv17_params(grid, sea_ice)
    elif sea_ice != "none":
        raise ValueError("--sea-ice mevp_5cat runs with --preset gfsv17 (the tripolar grid)")
    params = params or OceanParams()
    if params.sea_ice != "none" and ice_start is None:
        raise ValueError("--sea-ice mevp_5cat needs --ice-start OISST_FILE (the day's ice concentration)")
    from dataclasses import replace

    if sst_restore_days is not None:
        # 0 turns the restoring off (on a tripolar grid, its default feedback)
        params = replace(params, sst_restoring_days=float(sst_restore_days) or None)
    elif getattr(grid, "tripolar", False) and params.sst_restoring_days is None:
        params = replace(params, sst_restoring_days=tripolar_sst_restoring_days(grid))
    targets = Targets(init, start, xp)
    model = OceanModel(grid, params, xp, targets=targets.as_model_targets())
    if getattr(grid, "tripolar", False) and xp is not np:
        log("ocean run: step kernels " + ("fused (GPUWM_OCEAN_FAST_CUDA, the default on a card; =0 takes the "
                                          "earlier array kernels)" if model._bt_runner is not None else
                                          "array (the earlier kernels: GPUWM_OCEAN_FAST_CUDA=0 or strict numerics)")
            + (", binary32 parts (ARWEN_OCEAN_MIXED_PREC)" if model.mixed_prec else ""))
    forcing = GodasForcing(grid, godas_dir, xp)
    ckpts = sorted(out.glob("state-*.npz"))
    if ckpts:
        state, meta = load_state(ckpts[-1], xp)
        step0 = int(meta["step"])
        log(f"ocean run: resuming from {ckpts[-1].name} (step {step0}) in {out}; "
            "--fresh starts over")
    else:
        a = init.arrays
        state = model.new_state(a["theta"], a["salt"], a["u"], a["v"], a["eta"])
        step0 = 0
        meta = {"grid_sha256": grid.sha256, "init_sha256": init.sha256, "start": start.isoformat(),
                "days": days, "params": params.identity(), "godas_dir": str(godas_dir)}
        if config != "stage1":
            meta["config"] = config
        if params.sea_ice != "none":
            meta["sea_ice_start"] = {"file": Path(ice_start).name, "sha256": sha256_of(Path(ice_start)),
                                     "thickness": "1.5 m north, 1.0 m south of the equator, no snow",
                                     "air": "sea_ice_mevp.py stand-in: -10 C, longwave 220 W m-2, "
                                            "no shortwave; stress GODAS's"}
        (out / "run.json").write_text(json.dumps(meta, indent=1))
    ice_model = model.sea_ice_model
    ice_st, frazil = None, None
    if ice_model is not None:
        ice_path = out / "ice-state.npz"
        if ckpts and ice_path.exists():
            with np.load(ice_path, allow_pickle=False) as d:
                ice_st = {k: xp.asarray(d[k]) for k in d.files if k != FRAZIL_KEY}
                # the frazil the last step formed, which the next ice step takes in (a checkpoint of 0.5.1 and
                # earlier has none)
                if FRAZIL_KEY in d.files:
                    frazil = xp.asarray(d[FRAZIL_KEY])
        else:
            from .tripolar_case import oisst_ice

            conc = oisst_ice(ice_start, grid)
            nh = grid.lat_t2 > 0.0
            a_cat = np.zeros((ice_model.p.ncat, grid.ny, grid.nx))
            v_cat = np.zeros_like(a_cat)
            a_cat[2] = np.where(nh, conc, 0.0)
            v_cat[2] = a_cat[2] * 1.5
            a_cat[1] = np.where(nh, 0.0, conc)
            v_cat[1] = a_cat[1] * 1.0
            ice_st = ice_model.new_state(a_cat=a_cat, v_cat=v_cat)
    note = restoring_note(params.sst_restoring_days) if params.sst_restoring_days else None
    if note:
        log(f"ocean run: {note}; judged in this mode: currents, temperature and salinity below the "
            f"top level, the ice, and the restoring's heat (rows sst_restoring_flux_*, map RESTOREFLUX)")
    if maps and step0 == 0:
        from .maps import state_maps

        state_maps(grid, state, ice_st, out / "maps-day000", start, sst_note=note)
    dt = params.dt
    nsteps = int(round(days * 86400.0 / dt))
    per_day = int(round(86400.0 / dt))
    every = int(round(checkpoint_days * per_day))
    t_wall = time.time()
    run_started = time.perf_counter()
    timed = config != "stage1"
    step_ms, ice_ms, pool_peak = [], [], 0
    restore_sum, restore_n, restore_day = None, 0, None
    with (out / "rows.jsonl").open("a") as rows_out:
        for n in range(step0, nsteps):
            when = start + timedelta(seconds=(n + 0.5) * dt)
            fc = forcing.at(when)
            fc["time_s"] = (n + 0.5) * dt
            # the SST-restoring arm restores toward GODAS's own surface temperature
            sst_godas = fc.pop("godas_sst_c")
            if params.sst_restoring_days:
                fc["sst_target_c"] = sst_godas
            if timed and xp is not np:
                xp.cuda.Device().synchronize()
            t0 = time.perf_counter()
            if ice_model is not None:
                ice_fc = {"taux_air": fc["taux"], "tauy_air": fc["tauy"],
                          "u_ocn": state["u"][0].astype(xp.float64), "v_ocn": state["v"][0].astype(xp.float64),
                          "eta": state["eta"], "t_ocn_c": state["theta"][0], "s_ocn": state["salt"][0]}
                if frazil is not None:
                    ice_fc["frazil_j_m2"] = frazil
                ice_st, idg = ice_model.step(ice_st, ice_fc)
                a_i = idg["ice_fraction"]
                fc["ice"] = a_i
                # the ice's drag acts implicitly from the ice velocity (model.ICE_DRAG_IMPLICIT)
                fc["taux"] = fc["taux"] * (1.0 - a_i)
                fc["tauy"] = fc["tauy"] * (1.0 - a_i)
                fc["ice_u"], fc["ice_v"] = ice_st["u_ice"], ice_st["v_ice"]
                fc["q_ns"] = fc["q_ns"] + idg["q_ocn_delta_j_m2"] / dt
                fc["ice_growth_m"] = idg["ice_vol_change_m"]
                if timed and xp is not np:
                    xp.cuda.Device().synchronize()
                ice_ms.append((time.perf_counter() - t0) * 1e3)
            # the old state is given up: the step drops its arrays at their last use
            state, diag = model.step(state, fc, consume=True)
            frazil = diag.get("frazil_j_m2")
            if "sst_restoring_w_m2" in diag:
                f = diag["sst_restoring_w_m2"]
                restore_sum = f if restore_sum is None else restore_sum + f
                restore_n += 1
            if timed and xp is not np:
                xp.cuda.Device().synchronize()
                step_ms.append((time.perf_counter() - t0) * 1e3)
                pool_peak = max(pool_peak, xp.get_default_memory_pool().total_bytes())
            if (n + 1) % per_day == 0:
                r = ocean_rows(grid, state)
                if timed:
                    r.update(_deep_rows(grid, state))
                    if step_ms:
                        r["step_ms_median"] = float(np.median(step_ms[-per_day:]))
                        r["ice_ms_median"] = float(np.median(ice_ms[-per_day:])) if ice_ms else None
                        r["pool_peak_gib"] = pool_peak / 2 ** 30
                    if ice_model is not None:
                        r.update(_ice_rows(ice_model, ice_st, grid, xp))
                if note:
                    r["sst_restoring_days"] = params.sst_restoring_days
                    r["sst_note"] = note
                    if restore_sum is not None:
                        r.update(_restoring_rows(grid, restore_sum, restore_n))
                        restore_day = _host(restore_sum) / max(restore_n, 1)
                    restore_sum, restore_n = None, 0
                r["day"] = (n + 1) / per_day
                r["valid"] = (start + timedelta(seconds=(n + 1) * dt)).isoformat()
                r["wall_s_per_day"] = (time.time() - t_wall)
                t_wall = time.time()
                rows_out.write(json.dumps(r) + "\n")
                rows_out.flush()
                log(f"day {r['day']:.0f}: nino3.4 {r['ocean_nino34_sst_c'] or float('nan'):.2f} C, EUC140W "
                    f"{r['ocean_euc_140w_max_m_s'] or float('nan'):.2f} m/s @ "
                    f"{r['ocean_euc_140w_depth_m'] or float('nan'):.0f} m, "
                    f"max speed {r['ocean_max_speed_m_s']:.2f}, heat book {r['ocean_heat_book_residual_rel']:.1e}"
                    + (f", restoring flux mean {r['sst_restoring_flux_mean_w_m2']:.1f} W m-2, largest "
                       f"{r['sst_restoring_flux_max_abs_w_m2']:.0f} at {r['sst_restoring_flux_max_where'][:2]} "
                       f"({note})" if note and "sst_restoring_flux_mean_w_m2" in r else ""))
                if r["ocean_mean_sst_c"] is None or not np.isfinite(r["ocean_mean_sst_c"]):
                    raise FloatingPointError(f"the ocean went non-finite on day {r['day']}")
            if (n + 1) % every == 0 or n + 1 == nsteps:
                save_state(out / f"state-{n + 1:06d}.npz", state, {"step": n + 1,
                           "valid": (start + timedelta(seconds=(n + 1) * dt)).isoformat()})
                if ice_st is not None:
                    tmp = out / "ice-state.tmp.npz"
                    carried = {} if frazil is None else {FRAZIL_KEY: _host(frazil)}
                    np.savez(tmp, **{k: _host(v) for k, v in ice_st.items()}, **carried)
                    tmp.replace(out / "ice-state.npz")
                for old in sorted(out.glob("state-*.npz"))[:-2]:
                    old.unlink()
                if maps:
                    from .maps import state_maps

                    extra = {"RESTOREFLUX": restore_day} if restore_day is not None else None
                    state_maps(grid, state, ice_st, out / f"maps-day{round((n + 1) / per_day):03d}",
                               start + timedelta(seconds=(n + 1) * dt), sst_note=note, extra=extra)
    if timed:
        write_ocean_receipt(out, grid=grid, params=params, model=model, start=start, days=days, step0=step0,
                            nsteps=nsteps, step_ms=step_ms, ice_ms=ice_ms, pool_peak=pool_peak,
                            wall_s=time.perf_counter() - run_started, per_day=per_day, xp=xp)
    return {"steps": nsteps, "out": str(out)}


#: The ocean run's receipt, beside run.json and rows.jsonl: what a benchmark reads
#: (`gpuwm-global bench report`).
OCEAN_RECEIPT_NAME = "ocean-receipt.json"


def write_ocean_receipt(out, *, grid, params, model, start, days, step0, nsteps, step_ms, ice_ms, pool_peak,
                        wall_s, per_day, xp) -> Path:
    """The timed (GFSv17-class) run's own figures, written once at its end: the steps this segment
    ran, the median step and sea-ice step over all of them and after the first model day, the card
    memory pool's peak, the wall of the step loop (the forcing reads, rows, checkpoints and maps
    included), the switches read and the kernels taken, the software stack and the files written."""
    import os

    from ..receipt import software_stack
    from .fast_switches import FAST_CUDA, MIXED_PREC, UMBRELLA

    def med(values):
        return float(np.median(values)) if len(values) else None

    after_day1 = step_ms[per_day:] if len(step_ms) > per_day else []
    files = sorted(p for p in Path(out).iterdir() if p.is_file() and p.name != OCEAN_RECEIPT_NAME)
    receipt = {
        "schema": "gpuwm.arwen-global-ocean-receipt/v1",
        "grid": {"nx": int(grid.nx), "ny": int(grid.ny), "nz": int(grid.nz),
                 "cells": int(grid.nx) * int(grid.ny) * int(grid.nz),
                 "tripolar": bool(getattr(grid, "tripolar", False)), "sha256": grid.sha256},
        "start": start.isoformat(), "days": float(days), "dt_s": float(params.dt),
        "sea_ice": str(params.sea_ice),
        "steps": {"first": int(step0), "last": int(nsteps), "run": int(nsteps - step0), "per_day": int(per_day)},
        "timing": {
            "step_ms_median": med(step_ms),
            "step_ms_median_after_day1": med(after_day1),
            "ice_ms_median": med(ice_ms),
            "ice_ms_median_after_day1": med(ice_ms[per_day:] if len(ice_ms) > per_day else []),
            "steps_timed": len(step_ms),
            "loop_wall_s": float(wall_s),
            "measures": "perf_counter around the sea-ice and ocean step, the card synchronized before and after",
        },
        "memory": {"pool_peak_bytes": int(pool_peak),
                   "measures": "the CuPy default pool's total bytes, the largest after any step"},
        "switches": {"variables": {name: os.environ.get(name) for name in (FAST_CUDA, MIXED_PREC, UMBRELLA)},
                     "fused_step": bool(getattr(model, "_bt_runner", None) is not None),
                     "mixed_precision": bool(getattr(model, "mixed_prec", False))},
        "software_stack": software_stack("cupy" if xp is not np else "numpy"),
        "outputs": {"files": len(files), "bytes": int(sum(p.stat().st_size for p in files))},
    }
    path = Path(out) / OCEAN_RECEIPT_NAME
    path.write_text(json.dumps(receipt, indent=1, default=str))
    return path


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="gpuwm-global ocean run")
    ap.add_argument("--grid", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--godas-dir", required=True)
    ap.add_argument("--start", required=True, help="YYYYMMDDHH")
    ap.add_argument("--days", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--xp", default="cupy")
    ap.add_argument("--sst-restore-days", type=float, default=None)
    ap.add_argument("--checkpoint-days", type=float, default=5.0)
    ap.add_argument("--preset", choices=("stage1", "gfsv17"), default=None)
    ap.add_argument("--sea-ice", choices=("none", "mevp_5cat"), default="none")
    ap.add_argument("--ice-start", default=None)
    ap.add_argument("--maps", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args(argv)
    if args.xp == "cupy":
        import cupy as xp
    else:
        xp = np
    start = datetime.strptime(args.start, "%Y%m%d%H")
    run(grid_path=args.grid, init_path=args.init, godas_dir=args.godas_dir, start=start,
        days=args.days, out_dir=args.out, xp=xp, checkpoint_days=args.checkpoint_days,
        sst_restore_days=args.sst_restore_days, log=lambda s: print(s, flush=True),
        config=args.preset, sea_ice=args.sea_ice, ice_start=args.ice_start, maps=args.maps,
        fresh=args.fresh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
