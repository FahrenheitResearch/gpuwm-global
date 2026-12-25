"""``go`` and ``run`` start from any analysis and run any length: ``--cycle``, ``--hours``, ``--source``.

Named breakage: the one-command global forecast ran only the date and length written in its config (the
shipped day is 2026-09-01 00Z, 24 hours), so today's forecast meant fetching the analysis by hand and editing
three keys in two tables of a copied config.
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
import tomllib

import pytest

pytestmark = pytest.mark.cpu_only

from arwen_global import cli, dated_day, go_door  # noqa: E402
from arwen_global.configs_dir import config_root  # noqa: E402

DAY = "arwen_global_gdas_t255_native_sl_si_24h"


@pytest.fixture
def fetched(tmp_path, monkeypatch):
    """The fetch door stood in for: a GRIB on disk and the cycle it is, newest 2026-12-20 18Z."""
    calls = []

    def fetch(source, cycle, analysis_dir, progress):
        when = cycle or dt.datetime(2026, 12, 20, 18)
        grib = tmp_path / "data" / f"{source}-{when:%Y%m%d%H}.grib2"
        grib.parent.mkdir(parents=True, exist_ok=True)
        grib.write_bytes(b"GRIB")
        calls.append((source, cycle))
        return grib, "era5-arco-global" if source == "era5" else "gdas-global", when
    monkeypatch.setattr(dated_day, "_fetch", fetch)
    return calls


@pytest.fixture
def forecast(monkeypatch):
    """`go`'s forecast stage stood in for: the config it was handed."""
    seen = []

    def run(leg):
        seen.append(Path(leg.config))
        return 0
    monkeypatch.setattr(cli, "_run", run)
    monkeypatch.setattr(go_door, "_statics_needed", lambda cfg, status: False)
    return seen


def _go(tmp_path, *extra):
    args = cli.build_parser().parse_args(["go", DAY, "--outdir", str(tmp_path / "day"), "--no-render", *extra])
    return go_door.go(args)


def _doc(path):
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def test_go_on_a_shipped_day_starts_from_the_newest_analysis(tmp_path, fetched, forecast):
    assert _go(tmp_path) == 0
    assert fetched == [("gdas", None)]
    config = forecast[0]
    assert config.parent == tmp_path / "day" / dated_day.DATED_CONFIG_DIR
    doc = _doc(config)
    assert doc["initial"]["analysis_grib"].endswith("gdas-2026122018.grib2")
    assert doc["physics"]["native_adapter_options"]["start_time_utc"] == "2026-12-20T18:00:00Z"
    assert doc["time"]["duration_s"] == 86400.0


def test_go_takes_a_cycle_a_length_and_era5(tmp_path, fetched, forecast):
    assert _go(tmp_path, "--cycle", "2026-12-01T06", "--hours", "120", "--source", "era5") == 0
    assert fetched == [("era5", dt.datetime(2026, 12, 1, 6))]
    doc = _doc(forecast[0])
    assert doc["initial"]["analysis_mapping"] == "era5-arco-global"
    assert doc["physics"]["native_adapter_options"]["start_time_utc"] == "2026-12-01T06:00:00Z"
    assert doc["time"]["duration_s"] == 120 * 3600.0


def test_cycle_config_keeps_the_day_of_record(tmp_path, fetched, forecast):
    assert _go(tmp_path, "--cycle", "config") == 0
    assert fetched == [] and forecast[0] == config_root() / f"{DAY}.toml"


def test_a_config_of_ones_own_keeps_its_date_and_takes_hours(tmp_path, fetched):
    mine = tmp_path / "mine.toml"
    mine.write_text((config_root() / f"{DAY}.toml").read_text(encoding="utf-8"), encoding="utf-8")
    assert dated_day.dated_config(mine, tmp_path / "run", door="go") == mine
    longer = dated_day.dated_config(mine, tmp_path / "run", hours=48, door="run")
    doc = _doc(longer)
    assert fetched == [] and doc["time"]["duration_s"] == 172800.0
    assert doc["initial"]["analysis_grib"] == _doc(mine)["initial"]["analysis_grib"]


def test_run_takes_the_same_flags(tmp_path, fetched):
    parser = argparse.ArgumentParser()
    cli._add_run_arguments(parser)
    args = parser.parse_args([DAY, "--outdir", str(tmp_path / "r"), "--cycle", "2026-12-20T00", "--hours", "6"])
    assert (args.cycle, args.hours, args.source) == ("2026-12-20T00", 6.0, None)
    config = dated_day.dated_config(args.config, args.outdir, cycle=args.cycle, hours=args.hours, door="run")
    assert _doc(config)["physics"]["native_adapter_options"]["start_time_utc"] == "2026-12-20T00:00:00Z"
    assert fetched == [("gdas", dt.datetime(2026, 12, 20, 0))]


def test_what_cannot_be_dated_is_said(tmp_path):
    with pytest.raises(SystemExit, match="no newest cycle"):
        dated_day._fetch("era5", None, None, print)
    analytic = config_root() / "arwen_global_jw06_t255_sl_si.toml"
    with pytest.raises(SystemExit, match="starts from an analysis"):
        dated_day.dated_config(analytic, tmp_path / "r", cycle="2026-12-20T00", door="run")
    with pytest.raises(SystemExit, match="give one of the two"):
        dated_day.dated_config(config_root() / f"{DAY}.toml", tmp_path / "r", cycle="config", source="era5")
