"""The run door prices the coupled ocean's card bytes (``[ocean] mode = "coupled_ocean"``).

THE BREAKAGE THIS PREVENTS: the door priced a coupled T127 day with the 0.25 degree ocean at 6.43 GiB of card
(the atmosphere alone) while the run's own allocator measured a 10.70 GiB live peak and its pool rose 43 times
past the price to 11.17 GiB (RTX 5070 Ti, 16 GB, 8 latitude bands, host tier off, 2026-12-01,
``gl-cplq3.log``).  A card with the priced room free and less than the run's need was admitted, and the run
could die out of memory partway; and the pool was held to a figure the run then had to raise 43 times.

On a host with no card: pure arithmetic on the config and the ocean case's grid header.
"""
from __future__ import annotations

import dataclasses
import struct

import pytest

from arwen_global import sizing as Z
from arwen_global.config import load_config
from arwen_global.configs_dir import resolve_config

GIB = 2 ** 30
#: what the measured runs held (``gl-cplq3.log``, and the 1 degree pairs of the band-invariance runs)
CPLQ3_LIVE_PEAK = 10.70 * GIB
CPLQ3_FREE = 15.24 * GIB


def _case(tmp_path, ny, nx, nz):
    d = tmp_path / f"case-{ny}x{nx}x{nz}"
    d.mkdir()
    # gpuwm-ocean's grid.bin header: 8 bytes of magic, then ny, nx, nz as little-endian uint32
    (d / "grid.bin").write_bytes(b"GRID0001" + struct.pack("<III", ny, nx, nz))
    (d / "start.npz").write_bytes(b"")
    return d


def _cfg(case=None, bands=8):
    cfg = load_config(resolve_config("arwen_global_gdas_t127_native_sl_si_24h"))
    cfg = dataclasses.replace(cfg, latitude_bands=bands, host_spill="off")
    if case is not None:
        cfg = dataclasses.replace(cfg, ocean=dataclasses.replace(cfg.ocean, mode="coupled_ocean",
                                                                 coupled_case=str(case)))
    return cfg


def test_the_quarter_degree_coupled_day_is_priced_at_what_it_held(tmp_path):
    cfg = _cfg(_case(tmp_path, 720, 1440, 30))
    plan = Z.plan_run_memory(cfg, int(CPLQ3_FREE))
    # at least the measured live peak and the bytes outside the pool: 0.5.0 asked 6.43 GiB
    assert plan.card_bytes >= CPLQ3_LIVE_PEAK + Z.OUT_OF_POOL_BYTES, plan.card_bytes / GIB
    # the pool is held to the price's pool part, so it no longer has to be raised past it
    assert plan.live_peak_bytes >= CPLQ3_LIVE_PEAK, plan.live_peak_bytes / GIB
    # and the 16 GB card that ran the day still runs it
    assert plan.card_bytes <= CPLQ3_FREE, plan.card_bytes / GIB
    names = [row[0] for row in Z.estimate_global_memory(cfg).itemization()]
    assert "coupled ocean" in names


def test_the_ocean_adds_to_the_atmosphere_and_scales_with_its_grid(tmp_path):
    alone = Z.plan_run_memory(_cfg(), int(CPLQ3_FREE)).card_bytes
    one = Z.plan_run_memory(_cfg(_case(tmp_path, 180, 360, 30)), int(CPLQ3_FREE)).card_bytes
    quarter = Z.plan_run_memory(_cfg(_case(tmp_path, 720, 1440, 30)), int(CPLQ3_FREE)).card_bytes
    # MEASURED at 1 degree: the coupled live peak 0.16 to 0.17 GiB above the same plan alone
    assert one - alone >= 0.16 * GIB
    assert quarter > one > alone


def test_a_case_whose_grid_cannot_be_read_is_priced_at_the_quarter_degree(tmp_path):
    d = tmp_path / "unreadable"
    d.mkdir()
    est = Z.estimate_global_memory(_cfg(d))
    assert est.coupled_ocean_bytes == Z.coupled_ocean_held_bytes((720, 1440, 30))


def test_no_ocean_no_term():
    est = Z.estimate_global_memory(_cfg())
    assert est.coupled_ocean_bytes == 0 and est.coupled_ocean_step_bytes == 0
