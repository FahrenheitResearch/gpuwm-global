# SPDX-License-Identifier: Apache-2.0
"""The config copy beside a run states --coupled-ocean and --coupled-ocean-rivers.

THE BREAKAGE THIS PREVENTS: `gpuwm-global run CONFIG --coupled-ocean CASE` joins the coupled ocean
to the run's config identity, but the copy `run` leaves beside its checkpoints was the bare
CONFIG, so `gpuwm-global render RUNDIR` loaded a config of another identity and refused the run's
own checkpoints ("checkpoint config identity does not match this run"). Measured on a T127 +
0.25 degree coupled day: the switch and `[ocean] mode = "coupled_ocean"` with the same
`coupled_case` give the same config hash, so the copy carries the keys.
"""
from __future__ import annotations

import tomllib

from arwen_global.cli import RUN_CONFIG_COPY_NAME, _with_ocean_keys, write_run_sidecar

BASE = '[arwen_global]\nname = "x"\n\n[grid]\ntruncation = 127\n'


def test_a_config_without_an_ocean_table_gains_one(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text(BASE, encoding="utf-8")
    case = tmp_path / "case"
    write_run_sidecar(tmp_path / "run", cfg,
                      ocean_keys={"mode": "coupled_ocean", "coupled_case": str(case)})
    copy = tomllib.loads((tmp_path / "run" / RUN_CONFIG_COPY_NAME).read_text(encoding="utf-8"))
    assert copy["ocean"] == {"mode": "coupled_ocean", "coupled_case": str(case)}
    assert copy["grid"] == {"truncation": 127}


def test_keys_in_an_existing_ocean_table_are_replaced_and_the_rest_kept():
    text = BASE + '\n[ocean]\nmode = "fixed"\ncoupled_interval_s = 3600.0\n\n[physics]\nmode = "arwen-native"\n'
    out = tomllib.loads(_with_ocean_keys(text, {"mode": "coupled_ocean", "coupled_case": "/c",
                                                "coupled_ocean_rivers": "table"}))
    assert out["ocean"] == {"mode": "coupled_ocean", "coupled_case": "/c",
                            "coupled_ocean_rivers": "table", "coupled_interval_s": 3600.0}
    assert out["physics"] == {"mode": "arwen-native"}


def test_an_ocean_table_at_the_end_of_the_file():
    text = BASE + '\n[ocean]\ncoupled_ocean_rivers = "routed"\n'
    out = tomllib.loads(_with_ocean_keys(text, {"coupled_ocean_rivers": "table"}))
    assert out["ocean"] == {"coupled_ocean_rivers": "table"}


def test_without_the_switches_the_copy_is_the_config_byte_for_byte(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_bytes(BASE.encode("utf-8"))
    write_run_sidecar(tmp_path / "run", cfg)
    assert (tmp_path / "run" / RUN_CONFIG_COPY_NAME).read_bytes() == BASE.encode("utf-8")


def test_a_windows_path_reads_back_from_the_copy(tmp_path):
    """On every platform, a Windows path (backslashes, and a \\U that TOML would take for an escape)
    reads back from the copy unchanged, for the ocean keys and for --surface-series."""
    cfg = tmp_path / "c.toml"
    cfg.write_text(BASE + '\n[surface_update]\nseries = "old"\n', encoding="utf-8")
    case = 'C:\\Unit\\runs\\case "q"'
    series = "D:\\data\\unit\\series.npz"
    write_run_sidecar(tmp_path / "run", cfg, surface_series=series,
                      ocean_keys={"mode": "coupled_ocean", "coupled_case": case})
    copy = tomllib.loads((tmp_path / "run" / RUN_CONFIG_COPY_NAME).read_text(encoding="utf-8"))
    assert copy["ocean"] == {"mode": "coupled_ocean", "coupled_case": case}
    assert copy["surface_update"] == {"series": series}
