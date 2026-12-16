"""The benchmark recipe: its configs parse, its commands are the package's own, its report reads a run's receipt.

THE BREAKAGE THESE PREVENT.  A recipe that ships configs the loader refuses, names a command the CLI does
not take, or a report that computes a figure the receipt does not hold, publishes a benchmark nobody can
repeat from the release.  The recorded receipts in tests/data/bench/ are trimmed from real runs of the
recipe (the card's name removed; the report prints the card by memory and compute capability).
"""
from __future__ import annotations

import json
import shlex
import shutil
from pathlib import Path

import pytest

from arwen_global import bench
from arwen_global.cli import build_parser
from arwen_global.config import load_config

DATA = Path(__file__).resolve().parent / "data" / "bench"


@pytest.mark.parametrize("name", sorted(n for n, c in bench.CASES.items() if c.get("config")))
def test_every_atmosphere_case_config_parses_at_its_shape(name, tmp_path):
    case = bench.CASES[name]
    source = bench.config_path(case["config"])
    shutil.copyfile(source, tmp_path / source.name)
    cfg = load_config(tmp_path / source.name)
    truncation = {"t127": 127, "t255": 255, "t511": 511, "coupled-t255-1deg": 255}[name]
    assert cfg.truncation == truncation
    assert len(cfg.b_half) - 1 == 40
    assert cfg.physics_mode == "arwen-native"
    assert cfg.analysis_grib == "cases/bench-2024052100/gdas.t00z.pgrb2.0p25.f000"
    assert f"{cfg.duration_s / 3600:.0f} h" in case["shape"]


def test_every_shipped_bench_config_is_a_case():
    shipped = {p.name for p in bench.BENCH_ROOT.glob("*.toml")}
    assert shipped == {c["config"] for c in bench.CASES.values() if c.get("config")}


@pytest.mark.parametrize("name", sorted(bench.CASES))
@pytest.mark.parametrize("mode", sorted(bench.MODES))
def test_every_gpuwm_global_line_of_a_case_is_taken_by_the_cli(name, mode, tmp_path, monkeypatch):
    # In the folder the recipe works in: `bench config` has written the case's TOML there.
    monkeypatch.chdir(tmp_path)
    for path in bench.BENCH_ROOT.glob("*.toml"):
        shutil.copyfile(path, tmp_path / path.name)
    parser = build_parser()
    lines = bench.commands(name, mode)
    assert lines[-1] == f"gpuwm-global bench report out/{name}-{mode}"
    assert any(" run " in f" {line} " for line in lines)
    for line in lines:
        words = shlex.split(line)
        while words and "=" in words[0]:
            assert mode == "profile" and words[0] == "ARWEN_GLOBAL_TURBO=1"
            words = words[1:]
        if words[0] != "gpuwm-global":
            continue
        parser.parse_args(words[1:])


def test_the_benchmarks_page_shows_the_same_commands(repo_root):
    page = (repo_root / "docs" / "ARWEN_GLOBAL_BENCHMARKS.md").read_text(encoding="utf-8")
    for name in ("t255", "ocean-1deg", "coupled-t255-1deg"):
        for line in bench.commands(name, "plain"):
            if line.startswith(("gpuwm-global ocean", "gpuwm-global fetch-analysis", "gpuwm-ocean")):
                assert line.split(" --out")[0] in page, line
    for name in bench.CASES:
        assert f"`{name}`" in page


def test_the_report_reads_a_recorded_atmosphere_receipt(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    shutil.copyfile(DATA / "t255-receipt.json", run / bench.ATMOSPHERE_RECEIPT)
    receipt = json.loads((run / bench.ATMOSPHERE_RECEIPT).read_text(encoding="utf-8"))
    fig = bench.figures(run)
    wall = receipt["step_wall"]
    assert fig["kind"] == "atmosphere" and fig["truncation"] == 255 and fig["levels"] == 40
    assert fig["steps"] == wall["steps_timed"]
    assert fig["warm_step_ms"] == pytest.approx(1000 * wall["warm_mean_step_s"])
    assert fig["simulated_years_per_day_warm_step"] == pytest.approx(
        receipt["config"]["dt_s"] / wall["warm_mean_step_s"] / 365.25)
    assert fig["forecast_and_output_minutes"] == pytest.approx(receipt["wall_seconds"] / 60)
    assert fig["peak_card_memory_live_gib"] == pytest.approx(
        receipt["device_memory"]["peak_used_bytes"] / 2**30)
    assert fig["card"]["class"] == (
        f"16 GB card, compute capability {receipt['software_stack']['device']['card']['compute_capability']}")
    assert fig["package"] == receipt["software_stack"]["arwen_global"]
    assert bench.main(build_parser().parse_args(["bench", "report", str(run)])) == 0
    printed = capsys.readouterr().out
    assert "warm step ms" in printed and "simulated years per day warm step" in printed


def test_the_report_reads_a_recorded_ocean_receipt(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    shutil.copyfile(DATA / "ocean-1deg-receipt.json", run / bench.OCEAN_RECEIPT)
    receipt = json.loads((run / bench.OCEAN_RECEIPT).read_text(encoding="utf-8"))
    fig = bench.figures(run)
    assert fig["kind"] == "ocean"
    assert fig["card"]["class"] == "24 GB card, compute capability 8.9"
    assert fig["steps"] == receipt["steps"]["run"]
    step = receipt["timing"]["step_ms_median_after_day1"] or receipt["timing"]["step_ms_median"]
    assert fig["warm_step_ms"] == pytest.approx(step)
    assert fig["simulated_years_per_day_warm_step"] == pytest.approx(
        receipt["dt_s"] / (step / 1000) / 365.25)
    assert fig["switches"]["fused_step"] is receipt["switches"]["fused_step"]


def test_a_folder_without_a_receipt_is_refused_by_name(tmp_path):
    with pytest.raises(FileNotFoundError, match="own receipt"):
        bench.figures(tmp_path)
