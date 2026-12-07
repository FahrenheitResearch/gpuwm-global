"""The README's T255 day drawn on a card while the engine refuses every
analysis decode: the card gate of ``test_arwen_global_render_without_analysis``.

The engine's own usable-memory budget (``GPUWM_MAPPED_ENGINE_MEMORY_BUDGET_BYTES``)
is set to 1 GB, under the 4.76 GB one GDAS 0.25 degree source time needs: the
same refusal the fresh-install walk of 0.5.2 met on a loaded host.  On 0.5.2 as
first cut the render then ended in that refusal; now it reads the run's own
render context and draws.  Needs a card, the T255 statics cache and the
analysis named by ``ARWEN_GLOBAL_TEST_GDAS_GRIB``; skipped without them.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

#: The engine reads its usable host bytes from this variable when it is set
#: (gpuwm.mapped_engine_bridge.ENGINE_MEMORY_BUDGET_ENV).
BUDGET = "GPUWM_MAPPED_ENGINE_MEMORY_BUDGET_BYTES"


def _real_case():
    """(config, analysis) for the T255 day when this machine holds the
    analysis and the card, else a skip naming what is missing."""
    grib = os.environ.get("ARWEN_GLOBAL_TEST_GDAS_GRIB")
    if not grib or not Path(grib).is_file():
        pytest.skip("set ARWEN_GLOBAL_TEST_GDAS_GRIB to the GDAS 2026-09-01 00Z "
                    "0.25 degree analysis (gpuwm-global fetch-analysis --cycle "
                    "2026-09-01T00) to run the card gate")
    cupy = pytest.importorskip("cupy")
    try:
        if cupy.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no card")
    except Exception:  # noqa: BLE001
        pytest.skip("no card")
    from arwen_global.configs_dir import config_root

    return config_root() / "arwen_global_gdas_t255_native_sl_si_24h.toml", Path(grib)


@pytest.mark.gpu
def test_the_card_draws_a_real_run_under_a_refused_decode(tmp_path):
    """Three hours of the README's T255 day, then a render with the engine's
    usable-memory budget set to 1 GB: the decode would be refused, and the
    pictures are drawn from the checkpoints anyway."""
    shipped, grib = _real_case()
    text = shipped.read_text(encoding="utf-8")
    text = text.replace('analysis_grib = "cases/baseline-2026090100/gdas.t00z.pgrb2.0p25.f000"',
                        f'analysis_grib = "{grib.as_posix()}"', 1)
    assert grib.as_posix() in text
    text = text.replace("duration_s = 86400.0", "duration_s = 10800.0", 1)
    config = tmp_path / "t255-3h.toml"
    config.write_text(text, encoding="utf-8")
    exe = Path(sys.executable).with_name("gpuwm-global")
    env = {k: v for k, v in os.environ.items() if k != BUDGET}
    run = subprocess.run([str(exe), "run", str(config), "--outdir", str(tmp_path / "day")],
                         env=env, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    # The setting refuses a decode: the forecast's own start, re-run under it.
    env[BUDGET] = str(10 ** 9)
    refused = subprocess.run([str(exe), "run", str(config), "--outdir", str(tmp_path / "refused")],
                             env=env, capture_output=True, text=True, check=False)
    assert refused.returncode == 6, refused.stderr[-2000:]
    lines = [line for line in refused.stderr.splitlines() if "refusing before" in line]
    assert len(lines) == 1 and "Traceback" not in refused.stderr, refused.stderr[-2000:]
    drawn = subprocess.run(
        [str(exe), "render", str(tmp_path / "day"), "--outdir", str(tmp_path / "pictures"),
         "--products", "mslp_10m_winds"],
        env=env, capture_output=True, text=True, check=False)
    assert drawn.returncode == 0, drawn.stderr[-2000:]
    assert "the analysis is not decoded again" in drawn.stderr
    assert len(list((tmp_path / "pictures").rglob("*.png"))) >= 2
