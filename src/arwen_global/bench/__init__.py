# SPDX-License-Identifier: Apache-2.0
"""The benchmark recipe: the cases, the commands that fetch, prepare and run
each, and the report that prints a run's figures from its own receipt.

``gpuwm-global bench list`` names the cases; ``gpuwm-global bench show NAME``
prints the commands of one (fetch, prepare and run are separate steps, so
their times are separate); ``gpuwm-global bench config NAME --out DIR``
writes an atmosphere case's TOML where its relative paths resolve;
``gpuwm-global bench report RUN_DIR`` prints the figures a paper reports,
every one read from the run's receipt (``arwen-global-receipt.json`` for an
atmosphere run, ``ocean-receipt.json`` for an ocean run), none computed by
hand.  The page is ``docs/ARWEN_GLOBAL_BENCHMARKS.md``.

A new case is a row of :data:`CASES` (and, for the atmosphere, a TOML beside
this file), not a new code path.  Each case runs plain (``plain``) and with
the package's one fast switch (``profile``: ``ARWEN_GLOBAL_TURBO=1``).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

HELP = "the benchmark recipe: list the cases, print their commands, write their configs, report a run"

BENCH_ROOT = Path(__file__).resolve().parent

#: The atmosphere's start: the GDAS analysis of 2024-05-21 00Z, fetched by
#: the package's own door into ``cases/bench-2024052100``.
ATMOSPHERE_CASE_DIR = "cases/bench-2024052100"
ATMOSPHERE_FETCH = ("gpuwm-global fetch-analysis --source gdas --cycle 2024-05-21T00 "
                    f"--out {ATMOSPHERE_CASE_DIR}")

#: The ocean's inputs, 2025-11-08 00Z for 30 days (public NOAA data, no login).
OCEAN_START = "2025110800"
OCEAN_GODAS_PENTADS = ("20251106", "20251111", "20251116", "20251121", "20251126", "20251201",
                       "20251206", "20251211")
#: The two ETOPO 2022 60 s files the ocean grid is built from, with their SHA-256 (read 2026-12-15 off complete
#: downloads that read whole).  THE BREAKAGE: NOAA's server sends them without a length and at times stops part way,
#: and curl then ends with code 0 and a short file (203 and 457 of 478 MB seen on 2026-12-15), which `ocean
#: build-grid` refuses with an HDF error.  So each line resumes the download (`-C -`) until the file's digest is the
#: pinned one, six tries at most.
ETOPO_SHA256 = (
    ("bed", "d92483407c6a8f87be6fc8a47e4809332357e2d40c90a49de2e91c39cce08c54"),
    ("surface", "74bbc5c23e85188d93f0beba8116babf69e1a8f160e8dc9f053bf8df01b197b6"),
)


def _etopo_fetch(kind: str, digest: str) -> str:
    name = f"ETOPO_2022_v1_60s_N90W180_{kind}.nc"
    url = (f"https://www.ngdc.noaa.gov/thredds/fileServer/global/ETOPO2022/60s/60s_{kind}_elev_netcdf/{name}")
    return (f"for i in 1 2 3 4 5 6; do curl -fL --retry 4 -C - -o ocean-inputs/{name} {url}; "
            f"echo \"{digest}  ocean-inputs/{name}\" | sha256sum -c --quiet && break; done")


OCEAN_FETCH = (
    "mkdir -p ocean-inputs/godas ocean-inputs/woa23 ocean-inputs/oisst",
    *(_etopo_fetch(kind, digest) for kind, digest in ETOPO_SHA256),
    "for d in " + " ".join(OCEAN_GODAS_PENTADS) + "; do curl -fL --retry 4 -o ocean-inputs/godas/godas.P.$d.grb "
    "https://ftp.cpc.ncep.noaa.gov/godas/pentad/${d:0:4}/godas.P.$d.grb; done",
    "for v in t s; do for m in 00 01 02 03 04 05 06 07 08 09 10 11 12; do "
    "curl -fL --retry 4 -o ocean-inputs/woa23/woa23_decav91C0_${v}${m}_01.nc "
    "https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA/$([ $v = t ] && echo temperature || echo salinity)"
    "/netcdf/decav91C0/1.00/woa23_decav91C0_${v}${m}_01.nc; done; done",
    "curl -fL --retry 4 -o ocean-inputs/oisst/oisst-avhrr-v02r01.20251108.nc "
    "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/"
    "202511/oisst-avhrr-v02r01.20251108.nc",
)


def _ocean_case(kind: str, label: str) -> dict:
    grid = f"ocean-inputs/grid-{kind}.npz"
    init = f"ocean-inputs/init-{kind}-{OCEAN_START}.npz"
    return {
        "kind": "ocean",
        "shape": label,
        "fetch": OCEAN_FETCH,
        "prepare": (
            f"gpuwm-global ocean build-grid --kind {kind} --etopo-bed "
            "ocean-inputs/ETOPO_2022_v1_60s_N90W180_bed.nc --etopo-surface "
            f"ocean-inputs/ETOPO_2022_v1_60s_N90W180_surface.nc --out {grid}",
            f"gpuwm-global ocean build-init --grid {grid} --valid {OCEAN_START} --godas-dir ocean-inputs/godas "
            f"--woa-dir ocean-inputs/woa23 --out {init}",
        ),
        "run": (f"gpuwm-global ocean run --grid {grid} --init {init} --godas-dir ocean-inputs/godas "
                f"--start {OCEAN_START} --days 30 --preset gfsv17 --sea-ice mevp_5cat "
                "--ice-start ocean-inputs/oisst/oisst-avhrr-v02r01.20251108.nc --checkpoint-days 10 "
                "--out OUT"),
    }


def _atmosphere_case(config: str, label: str) -> dict:
    return {
        "kind": "atmosphere",
        "shape": label,
        "config": config,
        "fetch": (ATMOSPHERE_FETCH,),
        "prepare": (f"gpuwm-global bench config {Path(config).stem} --out .",
                    f"gpuwm-global statics {config}"),
        "run": f"gpuwm-global run {config} --outdir OUT --overwrite",
    }


#: Every benchmark case, by name.  ``OUT`` in a run line is the run's folder.
CASES: dict[str, dict] = {
    "t127": _atmosphere_case(
        "bench_t127_gdas_2024052100_24h.toml",
        "T127 L40 (192 x 384 Gaussian grid, about 104 km), full native physics, 24 h at dt 300 s"),
    "t255": _atmosphere_case(
        "bench_t255_gdas_2024052100_48h.toml",
        "T255 L40 (384 x 768 Gaussian grid, about 52 km), full native physics, 48 h at dt 300 s"),
    "t511": _atmosphere_case(
        "bench_t511_gdas_2024052100_24h.toml",
        "T511 L40 (768 x 1536 Gaussian grid, about 26 km), full native physics, 24 h at dt 300 s"),
    "ocean-1deg": _ocean_case(
        "tripolar_1deg", "1 degree x 75 tripolar ocean (360 x 270 x 75, 7.29 million cells) with "
        "5-category mEVP sea ice, 30 days at dt 900 s"),
    "ocean-025": _ocean_case(
        "tripolar_025", "0.25 degree x 75 tripolar ocean (1440 x 1080 x 75, 116.6 million cells) with "
        "5-category mEVP sea ice, 30 days at dt 900 s"),
    "coupled-t255-1deg": {
        "kind": "atmosphere",
        "shape": "T255 L40 full native physics coupled to the 1 degree ocean and sea ice of the "
                 "coupled-ocean door, 24 h at dt 300 s, coupled hourly",
        "config": "bench_coupled_t255_gdas_2024052100_24h.toml",
        "fetch": (ATMOSPHERE_FETCH,
                  "gpuwm-ocean fetch --date 2024-05-21",
                  "gpuwm-ocean init --date 2024-05-21 --res 1 --out cases/bench-ocean-1deg"),
        "prepare": ("gpuwm-global bench config bench_coupled_t255_gdas_2024052100_24h --out .",
                    "gpuwm-global statics bench_coupled_t255_gdas_2024052100_24h.toml"),
        "run": ("gpuwm-global run bench_coupled_t255_gdas_2024052100_24h.toml --coupled-ocean "
                "cases/bench-ocean-1deg --outdir OUT --overwrite"),
    },
}

#: The two ways each case is run: plain, and with the package's one fast switch.
MODES = {"plain": "", "profile": "ARWEN_GLOBAL_TURBO=1 "}


def config_path(name: str) -> Path:
    stem = Path(name).stem
    path = BENCH_ROOT / f"{stem}.toml"
    if not path.is_file():
        known = sorted(p.stem for p in BENCH_ROOT.glob("*.toml"))
        raise FileNotFoundError(f"no benchmark config {stem!r}; the configs are {', '.join(known)}")
    return path


def commands(name: str, mode: str = "plain", out: str | None = None) -> list[str]:
    """The case's command lines in order: fetch, prepare, run, report."""
    case = CASES[name]
    out = out or f"out/{name}-{mode}"
    return ([*case["fetch"], *case["prepare"]]
            + [MODES[mode] + case["run"].replace("OUT", out), f"gpuwm-global bench report {out}"])


# --- the report -----------------------------------------------------------------------------------

ATMOSPHERE_RECEIPT = "arwen-global-receipt.json"
OCEAN_RECEIPT = "ocean-receipt.json"
GIB = float(1 << 30)


def _card(stack: dict | None) -> dict:
    device = (stack or {}).get("device") or {}
    card = device.get("card") or {}
    memory = card.get("total_memory_bytes")
    return {
        # The card's size as it is sold: a card's usable memory is a little under its size in GiB (a 16 GB card
        # reports 15.5 GiB, a 24 GB one 23.5 to 24.0), so the next whole GiB.  THE BREAKAGE: rounded in decimal GB,
        # a 16 GB card printed as 17 GB and a 24 GB card as 25 GB.
        "class": (f"{math.ceil(memory / 2**30)} GB card, compute capability {card.get('compute_capability')}"
                  if memory else "no card recorded"),
        "name": card.get("name"),
        "multiprocessors": card.get("multiprocessors"),
    }


def _output_bytes(run_dir: Path, paths) -> int | None:
    total, seen = 0, False
    for raw in paths or ():
        path = Path(raw)
        for candidate in (path, run_dir / path.name):
            if candidate.is_file():
                total += candidate.stat().st_size
                seen = True
                break
    return total if seen else None


def atmosphere_figures(receipt: dict, run_dir: Path) -> dict:
    cfg = receipt.get("config") or {}
    wall = receipt.get("step_wall") or {}
    stack = receipt.get("software_stack") or {}
    memory = receipt.get("device_memory") or {}
    bands = receipt.get("latitude_bands") or {}
    cards = receipt.get("cards") or {}
    dt = float(cfg.get("dt_s") or 0.0)
    steps = int(wall.get("steps_timed") or 0)
    simulated = steps * dt
    warm = wall.get("warm_mean_step_s") or wall.get("step_s")
    run_wall = receipt.get("wall_seconds")
    year = 365.25 * 86400.0
    return {
        "kind": "atmosphere",
        "name": receipt.get("name") or cfg.get("name"),
        "status": receipt.get("status"),
        "package": stack.get("arwen_global"),
        "source_commit": stack.get("source_commit"),
        "engine": (stack.get("libraries") or {}).get("gpuwm"),
        "card": _card(stack),
        "cards": cards.get("cards"),
        "transport": cards.get("transport"),
        "latitude_bands": bands.get("latitude_bands"),
        "host_parked_gib": (receipt.get("host_spill") or {}).get("parked_gib"),
        "truncation": cfg.get("truncation"),
        "levels": len(cfg.get("b_half") or ()) - 1 if cfg.get("b_half") else None,
        "steps": steps,
        "mean_dt_s": dt or None,
        "simulated_hours": simulated / 3600.0 if steps else None,
        "warm_step_ms": 1000.0 * float(warm) if warm else None,
        "warm_median_step_ms": (1000.0 * float(wall["warm_median_step_s"])
                                if wall.get("warm_median_step_s") else None),
        "mean_step_ms_all_steps": 1000.0 * float(wall["step_s"]) if wall.get("step_s") else None,
        "warm_steps": wall.get("warm_steps"),
        "forecast_and_output_minutes": float(run_wall) / 60.0 if run_wall else None,
        "simulated_years_per_day_warm_step": (dt / float(warm)) / 365.25 if warm and dt else None,
        "simulated_years_per_day_whole_run": (simulated / float(run_wall)) * 86400.0 / year
        if run_wall and steps else None,
        "peak_card_memory_live_gib": (memory.get("peak_used_bytes") or 0) / GIB or None,
        "peak_card_memory_held_gib": (memory.get("peak_total_bytes") or 0) / GIB or None,
        "output_bytes": _output_bytes(run_dir, receipt.get("checkpoints")),
        "switches": receipt.get("turbo") or {"parts": [], "note": "no fast part asked for"},
        "ocean": (cfg.get("ocean") or {}).get("mode") if isinstance(cfg.get("ocean"), dict) else None,
    }


def ocean_figures(receipt: dict, run_dir: Path) -> dict:
    timing = receipt.get("timing") or {}
    steps = receipt.get("steps") or {}
    grid = receipt.get("grid") or {}
    dt = float(receipt.get("dt_s") or 0.0)
    step_ms = timing.get("step_ms_median_after_day1") or timing.get("step_ms_median")
    loop = timing.get("loop_wall_s")
    run = int(steps.get("run") or 0)
    return {
        "kind": "ocean",
        "package": (receipt.get("software_stack") or {}).get("arwen_global"),
        "source_commit": (receipt.get("software_stack") or {}).get("source_commit"),
        "card": _card(receipt.get("software_stack")),
        "cards": 1,
        "grid": f"{grid.get('nx')} x {grid.get('ny')} x {grid.get('nz')} ({grid.get('cells'):,} cells)"
        if grid.get("cells") else None,
        "sea_ice": receipt.get("sea_ice"),
        "steps": run,
        "mean_dt_s": dt or None,
        "simulated_days": run * dt / 86400.0 if run else None,
        "warm_step_ms": step_ms,
        "warm_ice_ms": timing.get("ice_ms_median_after_day1") or timing.get("ice_ms_median"),
        "step_ms_median_all_steps": timing.get("step_ms_median"),
        "loop_minutes": float(loop) / 60.0 if loop else None,
        "simulated_years_per_day_warm_step": (dt / (step_ms / 1000.0)) / 365.25 if step_ms and dt else None,
        "simulated_years_per_day_loop": (run * dt / float(loop)) / 365.25 if loop and run else None,
        "peak_card_memory_pool_gib": ((receipt.get("memory") or {}).get("pool_peak_bytes") or 0) / GIB or None,
        "output_bytes": (receipt.get("outputs") or {}).get("bytes"),
        "switches": receipt.get("switches"),
    }


def figures(run_dir) -> dict:
    run_dir = Path(run_dir)
    for name, reader in ((ATMOSPHERE_RECEIPT, atmosphere_figures), (OCEAN_RECEIPT, ocean_figures)):
        path = run_dir / name
        if path.is_file():
            out = reader(json.loads(path.read_text(encoding="utf-8")), run_dir)
            out["receipt"] = str(path)
            return out
    raise FileNotFoundError(f"{run_dir} holds neither {ATMOSPHERE_RECEIPT} nor {OCEAN_RECEIPT}: "
                            "a benchmark is reported from the run's own receipt")


def _format(value) -> str:
    if isinstance(value, float):
        return f"{value:,.3f}" if abs(value) < 1000 else f"{value:,.1f}"
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return "-" if value is None else str(value)


def report_lines(fig: dict) -> list[str]:
    card = fig.get("card") or {}
    lines = [f"{key.replace('_', ' ')}: {_format(value)}" for key, value in fig.items()
             if key not in ("card",)]
    lines.insert(1, f"card: {card.get('class')} ({fig.get('cards')} card(s))")
    return lines


# --- the command ----------------------------------------------------------------------------------

def add_arguments(parser: argparse.ArgumentParser) -> None:
    legs = parser.add_subparsers(dest="bench_command", required=True)
    legs.add_parser("list", help="the benchmark cases and their shapes")
    show = legs.add_parser("show", help="a case's commands in order: fetch, prepare, run, report")
    show.add_argument("case", choices=sorted(CASES))
    show.add_argument("--mode", choices=sorted(MODES), default="plain",
                      help="plain, or profile (ARWEN_GLOBAL_TURBO=1, the package's one fast switch)")
    show.add_argument("--out", default=None, help="the run's folder (default out/CASE-MODE)")
    config = legs.add_parser("config", help="write a benchmark config into a folder")
    config.add_argument("name", help="the config's name (bench list shows them)")
    config.add_argument("--out", type=Path, default=Path("."))
    report = legs.add_parser("report", help="print a run's figures from its own receipt")
    report.add_argument("run_dir", type=Path)
    report.add_argument("--json", action="store_true", help="the figures as JSON")


def main(args) -> int:
    if args.bench_command == "list":
        for name, case in CASES.items():
            print(f"{name}: {case['shape']}" + (f" [{case['config']}]" if case.get("config") else ""))
        return 0
    if args.bench_command == "show":
        for line in commands(args.case, args.mode, args.out):
            print(line)
        return 0
    if args.bench_command == "config":
        source = config_path(args.name)
        args.out.mkdir(parents=True, exist_ok=True)
        target = args.out / source.name
        shutil.copyfile(source, target)
        print(target)
        return 0
    if args.bench_command == "report":
        fig = figures(args.run_dir)
        if args.json:
            print(json.dumps(fig, indent=1, sort_keys=True, default=str))
        else:
            for line in report_lines(fig):
                print(line)
        return 0
    raise ValueError(args.bench_command)


__all__ = ["CASES", "HELP", "MODES", "add_arguments", "atmosphere_figures", "commands", "config_path",
           "figures", "main", "ocean_figures", "report_lines"]
