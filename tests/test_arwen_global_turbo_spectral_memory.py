"""What the experimental ARWEN_GLOBAL_TURBO_SPECTRAL part holds, and that
the run door prices it.

THE BREAKAGE THESE PREVENT.  The part contracts against whole dense
Legendre tables, ``(T+1)**2 x nlat`` elements per layout (0.1 GB at T255
float32, 6.4 GB at T1023).  Left out of the door's price, a run the door
admitted on a card it fits without the part runs out of memory with it; a
transposed layout that also kept its untransposed copy held twice what it
read.  The part is on with nothing set since 0.5.4, so the price is due
then too; only with the part off does a run hold and pay for none of it.
"""
from __future__ import annotations

import numpy as np
import pytest

from arwen_global import turbo


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for variable in (turbo.UMBRELLA, *(v for v, _ in turbo.PARTS.values())):
        monkeypatch.delenv(variable, raising=False)


def test_a_table_holds_only_the_dense_layouts_it_was_read_in():
    from arwen_global.spectral.transform import (
        BandedLegendreTable,
        SphericalHarmonicTransform,
        _assemble_dense,
    )

    transform = SphericalHarmonicTransform.create(63, backend="numpy", precision="float32")
    table = transform._basis
    assert isinstance(table, BandedLegendreTable)
    assert table.orders_held == 64
    want = _assemble_dense(table)
    transposed = table.dense_resident(transposed=True)
    assert set(table._resident_dense) == {True}
    assert transposed.flags.c_contiguous and transposed.dtype == np.float32
    np.testing.assert_array_equal(transposed, want.transpose(0, 2, 1))
    assert transposed.size == BandedLegendreTable.dense_elements(63, transform.grid.nlat)
    plain = table.dense_resident()
    assert set(table._resident_dense) == {True, False}
    np.testing.assert_array_equal(plain, want)
    assert table.dense_resident(transposed=True) is transposed


def test_the_door_prices_the_dense_tables_unless_the_part_is_off(monkeypatch):
    from arwen_global import sizing
    from arwen_global.config import load_config
    from arwen_global.configs_dir import config_root

    cfg = load_config(str(config_root() / "arwen_global_gdas_t255_native_sl_si_24h.toml"))
    estimate = sizing.estimate_global_memory(cfg)
    free = 30 * 2**30
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_SPECTRAL", "0")
    plain = sizing.plan_run_memory(cfg, free, estimate)
    assert sizing.turbo_spectral_dense_bytes(255, estimate.nlat, 4) == 0
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_SPECTRAL", "1")
    dense = sizing.turbo_spectral_dense_bytes(255, estimate.nlat, 4)
    assert dense == sizing.TURBO_SPECTRAL_DENSE_LAYOUTS * 256 * 256 * estimate.nlat * 4
    assert sizing.turbo_spectral_dense_bytes(255, estimate.nlat, 4, streaming=True) == 0
    priced = sizing.plan_run_memory(cfg, free, estimate)
    assert priced.bands == plain.bands
    assert priced.live_peak_bytes - plain.live_peak_bytes == dense
    assert priced.card_bytes - plain.card_bytes == dense
    assert priced.pool_limit_bytes - plain.pool_limit_bytes == dense
    # Nothing set is the default, which runs the part and pays the same.
    monkeypatch.delenv("ARWEN_GLOBAL_TURBO_SPECTRAL")
    assert sizing.plan_run_memory(cfg, free, estimate).card_bytes == priced.card_bytes
    # The umbrella turns it off, and asks for it.
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO", "0")
    none = sizing.plan_run_memory(cfg, free, estimate)
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO", "1")
    assert sizing.plan_run_memory(cfg, free, estimate).card_bytes - none.card_bytes == dense
