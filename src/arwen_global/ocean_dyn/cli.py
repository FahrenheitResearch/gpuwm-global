"""``gpuwm-global ocean ...``: the dynamic ocean's files and its ocean-only run.

* ``build-grid --etopo-bed BED [--etopo-surface SURF] --out ocean-grid-v1.npz``
  (``--kind tripolar_025``: the opt-in GFSv17-class 1/4 degree x 75 tripolar grid; ``--kind
  tripolar_1deg``: the same grid at 1 degree, 360 x 270 x 75)
* ``build-init --grid G --valid YYYYMMDDHH --godas-dir D --woa-dir W --out F``
* ``init-from-state --grid G --base-init F --state S --out F2``: an initial
  file from an ocean-only run's state (a spun-up start), the targets kept
* ``run --grid G --init F --godas-dir D --start YYYYMMDDHH --days N --out DIR``
  (the ocean-only driver, forced by GODAS pentad fluxes; into a DIR that holds
  ``state-*.npz`` it resumes from the newest, ``--fresh`` starts over)

All of them run on a Linux host; ``run`` on a card (``--xp cupy``) or the CPU.
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

HELP = "the dynamic ocean: build its grid and initial state, run it ocean-only"


def add_arguments(parser) -> None:
    legs = parser.add_subparsers(dest="ocean_command", required=True)
    grid = legs.add_parser("build-grid", help="the stage-1 ocean grid from ETOPO 2022 60 s")
    grid.add_argument("--etopo-bed", type=Path, required=True)
    grid.add_argument("--etopo-surface", type=Path, default=None)
    grid.add_argument("--out", type=Path, required=True)
    grid.add_argument("--kind", choices=("regular_1deg", "tripolar_025", "tripolar_1deg"), default="regular_1deg",
                      help="tripolar_025: the opt-in GFSv17-class grid; tripolar_1deg: the same grid at 1 degree "
                           "(360 x 270 x 75, the one that fits beside a 60 km atmosphere on a 32 GB card) "
                           "(both experimental)")
    init = legs.add_parser("build-init", help="an initial state from GODAS pentads and WOA23")
    init.add_argument("--grid", type=Path, required=True)
    init.add_argument("--valid", required=True, help="YYYYMMDDHH")
    init.add_argument("--godas-dir", type=Path, default=None, help="GODAS pentads (the default start)")
    init.add_argument("--woa-dir", type=Path, required=True)
    init.add_argument("--start", choices=("godas", "rtofs"), default="godas",
                      help="the start's source: godas (default) or, on a tripolar grid, rtofs (experimental, "
                           "opt-in: the day's NOAA RTOFS nowcast; needs --rtofs-dir)")
    init.add_argument("--rtofs-dir", type=Path, default=None,
                      help="with --start rtofs: the dated folder 'gpuwm-ocean fetch --date D --analysis rtofs' "
                           "wrote (it holds rtofs/rtofs_0p25/)")
    init.add_argument("--barotropic", choices=("remove", "godas"), default="remove")
    init.add_argument("--out", type=Path, required=True)
    fs = legs.add_parser("init-from-state", help="an initial file from an ocean-only run's state")
    fs.add_argument("--grid", type=Path, required=True)
    fs.add_argument("--base-init", type=Path, required=True)
    fs.add_argument("--state", type=Path, required=True)
    fs.add_argument("--out", type=Path, required=True)
    run = legs.add_parser(
        "run", help="the ocean-only run forced by GODAS pentad fluxes",
        description="The ocean-only run forced by GODAS pentad fluxes.  RESUMES BY DEFAULT: a run "
                    "into an --out folder that already holds state-*.npz continues from the newest "
                    "of them (bit for bit the uninterrupted run) and says so on its first line; "
                    "--fresh starts over instead.")
    run.add_argument("--grid", type=Path, required=True)
    run.add_argument("--init", type=Path, required=True)
    run.add_argument("--godas-dir", type=Path, required=True)
    run.add_argument("--start", required=True, help="YYYYMMDDHH")
    run.add_argument("--days", type=float, required=True)
    run.add_argument("--out", type=Path, required=True,
                     help="the run's folder; when it already holds state-*.npz the run resumes from the "
                          "newest (see --fresh)")
    run.add_argument("--fresh", action="store_true",
                     help="start over from --init: remove this run's own files in --out first "
                          "(state-*.npz, ice-state.npz, rows.jsonl, run.json, maps-day*/) instead of "
                          "resuming from the newest state-*.npz there")
    run.add_argument("--xp", choices=("cupy", "numpy"), default="cupy")
    run.add_argument("--checkpoint-days", type=float, default=5.0)
    run.add_argument("--sst-restore-days", type=float, default=None,
                     help="restore the top cell toward GODAS's own SST over this many days (the restored "
                          "arm); on a tripolar grid it is on by default at GODAS's own rate (its 10 m "
                          "over 5 days: 1 day on the 2 m top level); 0 turns it off")
    run.add_argument("--preset", choices=("stage1", "gfsv17"), default=None,
                     help="the grid's own configuration when omitted: stage1 on the 1 degree grid, "
                          "gfsv17 (the GFSv17-class configuration, 900 s) on a tripolar grid, where "
                          "stage1 is refused")
    run.add_argument("--sea-ice", choices=("none", "mevp_5cat"), default="none",
                     help="mevp_5cat: the opt-in 5-category mEVP sea ice of the GFSv17-class "
                          "configuration (experimental; ocean-only, refused in a coupled run)")
    run.add_argument("--ice-start", type=Path, default=None, help="OISST v2.1 daily file")
    run.add_argument("--maps", action="store_true", help="draw maps with gpuwm's renderer")


def main(args) -> int:
    from .grid import OceanGrid, build_grid

    if args.ocean_command == "build-grid":
        if args.kind in ("tripolar_025", "tripolar_1deg"):
            from .tripolar import TRIPOLAR_1DEG, build_tripolar_grid

            kw = TRIPOLAR_1DEG if args.kind == "tripolar_1deg" else {}
            grid, report = build_tripolar_grid(args.etopo_bed, args.etopo_surface, **kw)
        else:
            grid, report = build_grid(args.etopo_bed, args.etopo_surface)
        report["sha256"] = grid.write(args.out)
        print(json.dumps(report, indent=1, default=str))
        return 0
    if args.ocean_command == "build-init":
        from .init import build_init

        if args.start == "godas" and args.godas_dir is None:
            raise SystemExit("build-init: --godas-dir is required for the GODAS start")
        grid = OceanGrid.load(args.grid)
        out = build_init(grid, valid=datetime.strptime(args.valid, "%Y%m%d%H"),
                         godas_dir=args.godas_dir, woa_dir=args.woa_dir, out_path=args.out,
                         barotropic=args.barotropic, source=args.start, rtofs_dated=args.rtofs_dir)
        print(json.dumps(out, indent=1, default=str))
        return 0
    if args.ocean_command == "init-from-state":
        from .init import init_from_state

        out = init_from_state(OceanGrid.load(args.grid), base_init=args.base_init,
                              state_path=args.state, out_path=args.out)
        print(json.dumps(out, indent=1, default=str))
        return 0
    if args.ocean_command == "run":
        from .driver import main as run_main

        return run_main(["--grid", str(args.grid), "--init", str(args.init), "--godas-dir",
                         str(args.godas_dir), "--start", args.start, "--days", str(args.days),
                         "--out", str(args.out), "--xp", args.xp, "--checkpoint-days",
                         str(args.checkpoint_days)]
                        + ([] if args.sst_restore_days is None
                           else ["--sst-restore-days", str(args.sst_restore_days)])
                        + ([] if args.preset is None else ["--preset", args.preset])
                        + ["--sea-ice", args.sea_ice]
                        + ([] if args.ice_start is None else ["--ice-start", str(args.ice_start)])
                        + (["--maps"] if args.maps else [])
                        + (["--fresh"] if getattr(args, "fresh", False) else []))
    raise ValueError(args.ocean_command)


__all__ = ["HELP", "add_arguments", "main"]
