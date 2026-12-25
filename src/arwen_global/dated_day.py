"""``--cycle``, ``--hours`` and ``--source`` on ``go`` and ``run``: a day on any analysis, fetched by the door.

THE BREAKAGE THIS PREVENTS.  The one-command global forecast ran only the date and the length written in its
settings file.  The shipped days start from the GDAS 2026-09-01 00Z analysis and run 24 hours, so today's
forecast meant fetching the analysis by hand, copying the config and editing three keys in two tables
(``analysis_grib``, ``start_time_utc`` inside the physics options, ``duration_s``), with a refusal for any one
that disagreed with another.

What the doors do now:

* ``go NAME`` (a shipped day named by its name) starts from the newest published GDAS cycle, fetched by the
  door.  ``--cycle YYYY-MM-DDTHH`` takes that cycle; ``--cycle config`` the analysis and instant the config
  names (the shipped day of record, 2026-09-01 00Z).
* ``go PATH.toml`` and ``run`` keep the config's own analysis unless ``--cycle`` is given: a file a reader wrote
  says what they want.
* ``--hours`` sets the forecast length; ``--source era5`` starts from ECMWF ERA5 (any past hour, from Google's
  public ARCO store, no key) instead of GDAS.

The analysis lands in ``data/<source>-analysis/<YYYYMMDDHH>`` (``--analysis-dir`` moves it) and is reused there
by the next run of the same cycle.  The config the run takes is written into the run directory, so the run
directory says what was run, and ``render RUNDIR`` reads it as it reads any run's copy.
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
import re
import tomllib

__all__ = ["SOURCES", "add_dated_arguments", "dated_config", "parse_cycle"]

#: The analyses a dated day starts from.
SOURCES = ("gdas", "era5")
#: The folder a dated day's config is written to, inside the run directory.
DATED_CONFIG_DIR = "dated-config"


def add_dated_arguments(parser: argparse.ArgumentParser, *, door: str) -> None:
    """``--cycle``, ``--hours``, ``--source`` and ``--analysis-dir`` on ``door`` (``go`` or ``run``)."""

    default = ("newest for a shipped day named by its name, the config's own for a TOML path"
               if door == "go" else "the config's own")
    parser.add_argument(
        "--cycle", default=None, metavar="CYCLE",
        help="the analysis the forecast starts from: newest (the newest published GDAS cycle), a cycle "
             "YYYY-MM-DDTHH (GDAS runs at 00, 06, 12 and 18Z; ERA5 any hour), or config (the analysis and "
             "instant the config names); fetched by the door into --analysis-dir and reused there "
             f"(default: {default})")
    parser.add_argument(
        "--hours", type=float, default=None,
        help="forecast length in hours (default: the config's duration_s; the shipped days run 24)")
    parser.add_argument(
        "--source", default=None, choices=SOURCES,
        help="gdas: the NCEP GDAS 0.25-degree analysis; era5: ECMWF ERA5 from Google's public ARCO store, "
             "any hour from 1940 to about six days ago, no key (needs --cycle YYYY-MM-DDTHH) "
             "(default gdas)")
    parser.add_argument(
        "--analysis-dir", type=Path, default=None, metavar="DIR",
        help="where the fetched analysis lands (default data/<source>-analysis/<YYYYMMDDHH>)")


def parse_cycle(value: str) -> dt.datetime:
    from .analysis_fetch import _parse_cycle

    return _parse_cycle(value)


def _is_shipped(config: Path) -> bool:
    from .configs_dir import config_root

    try:
        return Path(config).resolve().parent == Path(config_root()).resolve()
    except OSError:
        return False


def _replace_once(text: str, pattern: str, line: str, what: str, config: Path) -> str:
    found = re.findall(pattern, text, flags=re.M)
    if len(found) != 1:
        raise SystemExit(f"{config} states {what} {len(found)} times; a dated day replaces exactly one "
                         "(set it once, or run the config as it is with --cycle config)")
    return re.sub(pattern, lambda _m: line, text, count=1, flags=re.M)


def _fetch(source: str, cycle: dt.datetime | None, analysis_dir: Path | None, progress):
    """(grib path, mapping id, cycle) of one whole-globe analysis, fetched or reused."""

    if source == "era5":
        from .era5_analysis import ERA5_GLOBAL_MAPPING_ID, fetch_era5_analysis

        if cycle is None:
            raise SystemExit("--source era5 needs --cycle YYYY-MM-DDTHH: ERA5 is a reanalysis of any past "
                             "hour, so there is no newest cycle to default to")
        out = Path(analysis_dir) if analysis_dir else Path("data") / "era5-analysis" / f"{cycle:%Y%m%d%H}"
        record = fetch_era5_analysis(out, cycle, progress=progress)
        return Path(record["analysis"]), ERA5_GLOBAL_MAPPING_ID, cycle
    from .analysis_fetch import analysis_mapping_id
    from .da_streams import fetch_analysis

    if cycle is None:
        from gpuwm import fetch as fetch_door

        newest = fetch_door.resolve_latest_cycle("gdas", 0)
        cycle = (newest.astimezone(dt.timezone.utc).replace(tzinfo=None)
                 if getattr(newest, "tzinfo", None) else newest)
        progress(f"newest published GDAS cycle: {cycle:%Y-%m-%dT%H}Z")
    out = Path(analysis_dir) if analysis_dir else Path("data") / "gdas-analysis" / f"{cycle:%Y%m%d%H}"
    record = fetch_analysis(out, source="gdas", cycle=cycle, progress=progress)
    return Path(record.path), analysis_mapping_id(), cycle


def dated_config(config, outdir, *, cycle=None, hours=None, source=None, analysis_dir=None,
                 door: str = "run", progress=print) -> Path:
    """The config the run takes: ``config`` itself when nothing is asked of it, else a copy in
    ``outdir/dated-config`` that starts from the asked analysis and runs for the asked hours."""

    config = Path(config)
    text = config.read_text(encoding="utf-8")
    initial = tomllib.loads(text).get("initial", {})
    from_analysis = initial.get("mode") == "analysis"
    asked = None if cycle is None else str(cycle).strip().lower()
    if asked is None and source is not None:
        asked = "newest"
    if asked is None and door == "go" and from_analysis and _is_shipped(config):
        asked = "newest"
    if asked == "config":
        if source is not None:
            raise SystemExit("--source names the analysis to fetch, and --cycle config runs the one the "
                             "config names; give one of the two")
        asked = None
    if asked is None and hours is None:
        return config
    if asked is not None and not from_analysis:
        raise SystemExit(f"--cycle needs a config that starts from an analysis ([initial] mode = "
                         f"\"analysis\"); {config.name} starts from {initial.get('mode', 'its own state')!r}")
    stamp = None
    if asked is not None:
        when = None if asked == "newest" else parse_cycle(asked)
        grib, mapping, when = _fetch(source or "gdas", when, analysis_dir, progress)
        stamp = f"{when:%Y%m%d%H}"
        text = _replace_once(text, r"^analysis_grib\s*=.*$",
                             f"analysis_grib = \"{grib.resolve().as_posix()}\"", "analysis_grib", config)
        text = _replace_once(text, r"^analysis_mapping\s*=.*$",
                             f"analysis_mapping = \"{mapping}\"", "analysis_mapping", config)
        # the physics' clock is the analysis instant: a run refuses an analysis whose instant disagrees
        text = re.sub(r'start_time_utc = "[^"]*"', f'start_time_utc = "{when:%Y-%m-%dT%H}:00:00Z"', text)
    if hours is not None:
        if not hours > 0:
            raise SystemExit(f"--hours {hours:g} is not a forecast length")
        text = _replace_once(text, r"^duration_s\s*=.*$", f"duration_s = {float(hours) * 3600.0:.1f}",
                             "[time] duration_s", config)
    name = config.stem + (f"-{stamp}" if stamp else "") + (f"-{float(hours):g}h" if hours is not None else "")
    target = Path(outdir) / DATED_CONFIG_DIR / f"{name}.toml"
    target.parent.mkdir(parents=True, exist_ok=True)
    tomllib.loads(text)  # the edit is still the TOML it was
    target.write_text(text, encoding="utf-8")
    progress(f"{config.stem}: "
             + (f"starts from the {(source or 'gdas').upper()} analysis {stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
                f"T{stamp[8:]}Z" if stamp else "starts from the analysis its config names")
             + (f", {float(hours):g} h" if hours is not None else "") + f"; config {target}")
    return target
