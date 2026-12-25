"""``gpuwm-global go``: one command from a config to a day of pictures.

The engine's 2.7 line introduced a one-command launch that prepares,
forecasts and renders while naming the stage it is in, with the detail in the
run's log.  This is that shape for the global model, and it is the command a
terminal workspace drives: it writes ``status.json`` on every stage
transition, so a workspace can draw a progress bar without parsing prose.

Three stages, and each one is a command a reader can also run alone.  Before them a shipped day named
by its name fetches the newest analysis (``--cycle``, ``--hours`` and ``--source``: ``dated_day``).  Nothing
here reimplements them: ``go`` builds the same argument namespaces the
standalone doors take and calls the same handlers, so a flag that works there
works here and there is no second copy of anything to drift.

  statics   build the surface fields for this config's grid, when the config
            asks for a real planet and the cache is not already there.
            Skipped, out loud, for a synthetic planet or a warm cache.
  forecast  integrate the config.
  render    export render-ready tapes and draw them through the Rust
            renderer.  ``--no-render`` stops after the forecast.

WHY A SKIP IS ANNOUNCED.  A stage that quietly does nothing is how a reader
comes to believe statics were built when the cache was stale, or that
pictures were drawn when the renderer was missing.  Every skip prints the
reason and lands in the log.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import types

from .configs_dir import config_argument
from .status import StatusWriter

__all__ = ["EXIT_PARTIAL", "add_go_arguments", "go"]

#: ``go``'s exit when the forecast stopped before its end and the hours it
#: reached were drawn.  THE BREAKAGE THIS PREVENTS: a five-day forecast
#: stopped at hour 117 by a refusal inside the physics (the surface
#: reservoir of one column running dry, GP-2) delivered no picture at all,
#: although 117 hours of checkpoints were on disk.  The stop is still a
#: failure and the code says so; it is not 0 and not the refusal's 1, so a
#: caller can tell "nothing to show" from "the hours before the stop".
EXIT_PARTIAL = 5

#: The stages, in order, so `status.json` can size its own progress from the
#: first write rather than growing a stage count as it goes.
STAGES = ("statics", "forecast", "render")


def add_go_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "config", type=config_argument,
        help="the experiment TOML, or the name of a shipped experiment")
    parser.add_argument(
        "--outdir", type=Path, required=True,
        help="the run directory; checkpoints, receipt, status.json and the log "
             "go here, and pictures under <outdir>/pictures")
    parser.add_argument(
        "--start-date", default=None,
        help="analysis valid time as YYYY-MM-DD_HH:MM:SS for the render stage.  "
             "Optional: a config that starts from an analysis (or states "
             "start_time_utc) renders on its own forecast clock, and a value "
             "that disagrees with it is refused.  An idealized config with no "
             "date and no --start-date still forecasts and skips the render "
             "stage out loud, because a tape with no valid time is a tape "
             "nobody can place in time")
    parser.add_argument(
        "--products", default=None, metavar="LIST",
        help="comma-separated products for the render stage")
    parser.add_argument(
        "--geog-root", type=Path, default=None,
        help="the WPS_GEOG archive for the statics stage; without it the "
             "config's own [statics] geog_root is used")
    parser.add_argument(
        "--no-statics", action="store_true",
        help="skip the statics stage even for a real planet")
    parser.add_argument(
        "--no-render", action="store_true",
        help="stop after the forecast")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="replace an existing run directory's artifacts")
    from .dated_day import add_dated_arguments
    from .render_door import add_map_grid_arguments

    add_map_grid_arguments(parser)
    add_dated_arguments(parser, door="go")


def _statics_needed(cfg, status: StatusWriter) -> bool:
    """Whether the statics stage has anything to do, said out loud."""

    if cfg.statics.source != "real":
        status.note("statics skipped: this config runs a synthetic planet")
        return False
    from arwen_global.spectral.grid import GaussianGrid

    from .statics import cache_paths

    grid = GaussianGrid.create(
        cfg.truncation, nlat=cfg.nlat, nlon=cfg.nlon,
        dealias_factor=cfg.dealias_factor)
    cache, _ = cache_paths(cfg.statics, grid)
    if cache.is_file():
        status.note(f"statics skipped: the cache is already built at {cache}")
        return False
    return True


def _release_forecast_pool(cfg, status) -> None:
    """Hand the forecast's cached device blocks back before the render.

    THE BREAKAGE THIS PREVENTS, measured 2026-11-23 on an RTX 5070 Ti: the
    door prices a day at the card its forecast takes, and `go` then exported
    the tapes in the same process while the pool still held the forecast's
    cached blocks, so the export grew the pool on top of them.  The T383 day
    stayed under its 14.27 GiB price for the whole forecast and then took
    14,898 MiB of card after its receipt was written.  The forecast's arrays
    are gone once `run` returns; only their cached blocks are left, and the
    export takes what it needs from the card instead."""

    import gc
    import sys

    gc.collect()
    cupy = sys.modules.get("cupy")
    if cupy is None or str(getattr(cfg, "backend", "")) != "cupy":
        return
    from .device_memory import installed_pool

    pool = installed_pool(cupy)
    release = getattr(pool, "free_all_blocks", None)
    if release is not None:
        release()
        status.note("the forecast's cached device blocks handed back before the render")


def go(args: argparse.Namespace) -> int:
    from . import cli
    from .config import load_config
    from .render_door import render

    outdir = Path(args.outdir)
    status = StatusWriter(outdir, "go", stages=STAGES)
    if status.log_path is not None:
        print(f"log: {status.log_path}")
    try:
        from .dated_day import dated_config

        # A shipped day named by its name starts from the newest analysis, fetched here; --cycle config
        # keeps the day of record.  Every stage below reads the config this returns.
        args.config = dated_config(
            args.config, outdir, cycle=getattr(args, "cycle", None), hours=getattr(args, "hours", None),
            source=getattr(args, "source", None), analysis_dir=getattr(args, "analysis_dir", None),
            door="go", progress=lambda *words, **_k: (print("go:", *words, flush=True),
                                                       status.note(" ".join(map(str, words)))))
        cfg = load_config(args.config)

        status.stage("statics")
        if args.no_statics:
            status.note("statics skipped: --no-statics")
        elif _statics_needed(cfg, status):
            print("go: building statics")
            leg = types.SimpleNamespace(
                config=args.config, out=None, overwrite=args.overwrite,
                sector_degrees=_default_sector_degrees(),
                geog_root=args.geog_root)
            code = cli._statics(leg)
            if code != 0:
                status.failed("the statics stage did not finish")
                return code

        status.stage("forecast")
        print("go: forecasting")
        leg = _run_namespace(args)
        stopped = None
        try:
            code = cli._run(leg)
        except Exception as exc:  # noqa: BLE001 - re-raised unless the hours before it are drawn
            stopped, code = exc, None
        if stopped is not None:
            return _partial(args, cfg, outdir, status, stopped, render)
        if code != 0:
            status.failed("the forecast stage did not finish")
            return code

        status.stage("render")
        if args.no_render:
            status.note("render skipped: --no-render")
            status.done("forecast complete, render skipped by request")
            return 0
        from .clock import undated_render_reason

        undated = None if args.start_date else undated_render_reason(cfg)
        if undated is not None:
            status.note(
                f"render skipped: {undated}, and a tape with no valid time is "
                "a tape nobody can place in time")
            print("go: render skipped, the run has no date and --start-date "
                  "was not given")
            status.done("forecast complete, render skipped for want of a valid time")
            return 0
        print("go: rendering")
        _release_forecast_pool(cfg, status)
        checkpoints = sorted(outdir.glob("arwen_global_step*.npz"))
        if not checkpoints:
            status.note("render skipped: the forecast wrote no checkpoints")
            status.done("forecast complete, nothing to render")
            return 0
        leg = types.SimpleNamespace(
            config=args.config, inputs=checkpoints,
            outdir=outdir / "pictures", start_date=args.start_date,
            products=args.products or _default_products(),
            size="1600x1000", nlat=getattr(args, "nlat", None),
            nlon=getattr(args, "nlon", None), bbox=None,
            tapes_dir=None, keep_tapes=False, overwrite=args.overwrite)
        try:
            code = render(leg)
        except MemoryError as exc:
            if cli.host_memory_refusal(exc) is None:
                raise
            return _render_refused(outdir, status, exc, len(checkpoints))
        if code != 0:
            status.failed("the render stage did not finish")
            return code
        status.done("statics, forecast and pictures complete")
        return 0
    except Exception as exc:
        status.failed(f"{type(exc).__name__}: {exc}")
        raise


def _render_refused(outdir: Path, status: StatusWriter, exc, checkpoints: int,
                    stopped: str | None = None) -> int:
    """The render stage refused for memory after the forecast wrote its
    checkpoints: one line that says the forecast is on disk and names the
    command that draws it, exit ``cli.EXIT_HOST_MEMORY``, no traceback.

    A run directory this release wrote carries its render context and the
    render reads no analysis, so this is reached only by a run directory
    without one (written by an earlier release, or one whose context could
    not be written)."""
    import sys

    from . import cli

    done = (f"the forecast is complete ({checkpoints} checkpoints in {outdir})"
            if stopped is None else
            f"the forecast stopped ({stopped}) after writing {checkpoints} "
            f"checkpoints in {outdir}")
    line = cli.host_memory_sentence(
        "go", exc, after=f"{done} and its pictures were not drawn")
    line += (f"; draw them later with: gpuwm-global render {outdir} "
             f"--outdir {outdir / 'pictures'}")
    print(line, file=sys.stderr, flush=True)
    status.failed(f"{done}; the render was refused for memory: {exc}")
    return cli.EXIT_HOST_MEMORY


def _partial(args, cfg, outdir: Path, status: StatusWriter, stopped,
             render) -> int:
    """Draw the hours a stopped forecast reached, then report the stop.

    Re-raises the forecast's own exception when there is nothing to draw
    (no checkpoint past the start, no valid time, or ``--no-render``), so
    a run that produced nothing fails exactly as it did before.
    """
    from .clock import undated_render_reason
    from .runner import CHECKPOINT_PREFIX

    reached = sorted(outdir.glob(f"{CHECKPOINT_PREFIX}*.npz"))
    undated = None if args.start_date else undated_render_reason(cfg)
    if args.no_render or undated is not None or len(reached) < 2:
        raise stopped
    reason = f"{type(stopped).__name__}: {stopped}"
    print(f"go: the forecast stopped ({reason}); drawing the {len(reached)} "
          "checkpoints it wrote")
    status.stage("render")
    status.note(f"forecast stopped: {reason}; rendering the hours it reached")
    leg = types.SimpleNamespace(
        config=args.config, inputs=reached,
        outdir=outdir / "pictures", start_date=args.start_date,
        products=args.products or _default_products(),
        size="1600x1000", nlat=getattr(args, "nlat", None),
        nlon=getattr(args, "nlon", None), bbox=None,
        tapes_dir=None, keep_tapes=False, overwrite=args.overwrite)
    try:
        code = render(leg)
    except MemoryError as exc:
        from . import cli

        if cli.host_memory_refusal(exc) is None:
            raise
        return _render_refused(outdir, status, exc, len(reached), stopped=reason)
    if code != 0:
        status.failed(f"the forecast stopped ({reason}) and the render of "
                      "the hours it reached did not finish")
        raise stopped
    status.failed(f"partial: the forecast stopped ({reason}); the pictures of "
                  f"the {len(reached)} checkpoints it wrote are in pictures/")
    import sys

    print(f"go: partial run, exit {EXIT_PARTIAL}: the forecast stopped "
          f"({reason})", file=sys.stderr)
    return EXIT_PARTIAL


def _default_products() -> str:
    from .render_door import DEFAULT_PRODUCTS

    return DEFAULT_PRODUCTS


def _default_sector_degrees() -> float:
    from .statics import SECTOR_DEGREES

    return SECTOR_DEGREES


def _run_namespace(args: argparse.Namespace) -> argparse.Namespace:
    """The `run` door's namespace, built from `go`'s smaller surface.

    Every flag `run` declares and `go` does not is filled with `run`'s OWN
    default, read off `run`'s parser rather than restated here: a second copy
    of a default list is how `go` comes to size a card differently from the
    command it claims to be running.
    """

    from . import cli

    parser = argparse.ArgumentParser()
    cli._add_run_arguments(parser)
    defaults = vars(parser.parse_args([str(args.config), "--outdir", str(args.outdir)]))
    defaults["config"] = args.config
    defaults["outdir"] = Path(args.outdir)
    defaults["overwrite"] = args.overwrite
    return argparse.Namespace(**defaults)
