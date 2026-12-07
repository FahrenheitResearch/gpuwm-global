"""Drawing or exporting a finished run reads what the run wrote, never the
analysis again; where a rebuild is still needed and the host refuses it, the
user gets one line and an exit code, not a traceback.

THE BREAKAGE THESE GATES PREVENT (fresh-install walk of 0.5.2, 7 Dec 2026).
The README's first forecast, ``gpuwm-global go
arwen_global_gdas_t255_native_sl_si_24h --outdir out/day``, passed its
forecast, then its render stage rebuilt the whole model from the 0.25 degree
analysis before drawing a single checkpoint.  On a 31 GB host with another
job holding 20 GB the engine refused that second decode ("one source time on
one worker needs 4762606533 bytes, but only 4359933952 usable bytes
remain"), and the user got a 50-line traceback, exit 1 and no picture.
``export`` did the same.  The run now leaves its terrain and its clock beside
its checkpoints (``runner.RENDER_CONTEXT_NAME``) and the render reads them.

On the smoke grid (CPU) with a synthetic analysis frame; the refusal is the
engine's own exception class, raised where the decode would run.  The same
door on the shipped T255 day with the engine's own budget variable is
``test_arwen_global_render_without_analysis_card.py`` (card and case data;
skipped without them).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shlex
import shutil
import sys
import types

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_arwen_global_analysis_initial import _analysis_cfg  # noqa: E402
from test_arwen_global_forecast_clock import analysis_at  # noqa: E402,F401

#: The engine's sentence from the walk, word for word.
WALK_REFUSAL = (
    "one source time on one worker needs 4762606533 bytes, but only "
    "4359933952 usable bytes remain; refusing before decode; free host memory "
    "or use a host with enough memory for one source time; a smaller worker "
    "count cannot reduce this minimum")


def _refusal_class():
    try:
        from gpuwm.ingest.memory_refusal import InitializationMemoryRefused
    except ImportError:  # pragma: no cover - an engine without the typed refusal
        class InitializationMemoryRefused(MemoryError):
            pass
    return InitializationMemoryRefused


def _refuse_every_decode(monkeypatch) -> list:
    """From here on the analysis decode is refused, as the engine refuses it
    on a host without the memory for one source time; returns the list each
    attempt is recorded in."""
    from arwen_global import analysis_initial

    attempts: list = []
    refused = _refusal_class()

    def decode(*args, **kwargs):
        attempts.append(1)
        raise refused(WALK_REFUSAL)

    monkeypatch.setattr(analysis_initial, "analysis_initial_state", decode)
    return attempts


class _Renderer:
    """Stands in for ``gpuwm.render``: one picture per tape it is handed."""

    def __init__(self):
        self.tapes: list[Path] = []

    def render_wrfouts_rust(self, tapes, *, outdir, **kwargs):
        drawn = []
        for tape in tapes:
            self.tapes.append(Path(tape))
            assert Path(tape).is_file(), tape
            picture = Path(outdir) / f"{Path(tape).name}.png"
            picture.parent.mkdir(parents=True, exist_ok=True)
            picture.write_bytes(b"png")
            drawn.append(picture)
        return drawn, [], []


@pytest.fixture
def renderer(monkeypatch):
    from arwen_global import render_door

    fake = _Renderer()
    module = types.ModuleType("gpuwm.render")
    module.render_wrfouts_rust = fake.render_wrfouts_rust
    monkeypatch.setitem(sys.modules, "gpuwm.render", module)
    monkeypatch.setattr(render_door, "_require_renderer", lambda: Path("rw_wrfbatch"))
    return fake


@pytest.fixture
def finished_run(tmp_path, analysis_at):
    pytest.importorskip("netCDF4")
    from arwen_global.runner import run

    analysis_at(datetime(2026, 8, 30, 18))
    cfg = _analysis_cfg(tmp_path)
    rundir = tmp_path / "run"
    run(cfg, rundir)
    return cfg, rundir


def _tapes(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.glob("wrfout_*"))}


def test_the_run_leaves_its_render_context(finished_run):
    from arwen_global.runner import RENDER_CONTEXT_NAME, read_render_context, build_transform

    cfg, rundir = finished_run
    assert (rundir / RENDER_CONTEXT_NAME).is_file()
    context, why = read_render_context(rundir, cfg, build_transform(cfg))
    assert context is not None, why
    assert context.provenance["mode"] == "analysis"
    assert context.record["clock"]["start_utc"] == "2026-08-30T18:00:00Z"


def test_an_export_of_a_finished_run_decodes_no_analysis(finished_run, tmp_path,
                                                         monkeypatch):
    """The tapes from the run's own record are the bytes the full rebuild
    writes, and the analysis is never decoded for them."""
    from arwen_global.runner import RENDER_CONTEXT_NAME
    from arwen_global.wrfout_export import export_wrfout

    cfg, rundir = finished_run
    checkpoints = sorted(rundir.glob("arwen_global_step*.npz"))
    assert len(checkpoints) == 3
    # The reference: the model rebuilt from the config and its analysis, as
    # every export did before the run left its context.
    aside = tmp_path / "aside.npz"
    shutil.move(rundir / RENDER_CONTEXT_NAME, aside)
    rebuilt = export_wrfout(cfg, checkpoints, tmp_path / "rebuilt", nlat=8, nlon=16)
    shutil.move(aside, rundir / RENDER_CONTEXT_NAME)
    assert len(rebuilt) == 3

    attempts = _refuse_every_decode(monkeypatch)
    written = export_wrfout(cfg, checkpoints, tmp_path / "from-context", nlat=8, nlon=16)
    assert attempts == []
    assert _tapes(tmp_path / "from-context") == _tapes(tmp_path / "rebuilt")
    assert [p.name for p in written] == [p.name for p in rebuilt]


def test_render_draws_a_finished_run_when_the_decode_is_refused(
        finished_run, tmp_path, monkeypatch, renderer, capsys):
    from arwen_global import cli

    cfg, rundir = finished_run
    attempts = _refuse_every_decode(monkeypatch)
    code = cli.main(["render", str(rundir), "--config", str(tmp_path / "analysis.toml"),
                     "--outdir", str(tmp_path / "pictures"), "--nlat", "8", "--nlon", "16"])
    assert code == 0
    assert attempts == []
    assert len(renderer.tapes) == 3
    assert len(list((tmp_path / "pictures").glob("wrfout_*.png"))) == 3
    assert "the analysis is not decoded again" in capsys.readouterr().err


def test_a_refused_rebuild_is_one_line_and_its_own_exit(finished_run, tmp_path,
                                                         monkeypatch, renderer,
                                                         capsys):
    """A run directory without the context (written by an earlier release)
    still needs the rebuild; refused, it is one line naming the command that
    draws it later, exit ``EXIT_HOST_MEMORY``, and no traceback."""
    from arwen_global import cli
    from arwen_global.runner import RENDER_CONTEXT_NAME

    _cfg, rundir = finished_run
    (rundir / RENDER_CONTEXT_NAME).unlink()
    attempts = _refuse_every_decode(monkeypatch)
    render_argv = ["render", str(rundir), "--config", str(tmp_path / "analysis.toml"),
                   "--outdir", str(tmp_path / "pictures")]
    for argv, command in (
        (render_argv, "gpuwm-global " + shlex.join(render_argv)),
        (["export", str(tmp_path / "analysis.toml"),
          *map(str, sorted(rundir.glob("arwen_global_step*.npz"))),
          "--outdir", str(tmp_path / "tapes"), "--nlat", "8", "--nlon", "16"],
         "run the same command again"),
    ):
        code = cli.main(argv)
        err = capsys.readouterr().err
        assert code == cli.EXIT_HOST_MEMORY == 6, argv[0]
        lines = [line for line in err.splitlines() if line.strip()]
        refusal = [line for line in lines if "4762606533" in line]
        assert len(refusal) == 1, err
        assert "Traceback" not in err
        assert "too little free memory" in refusal[0] and command in refusal[0]
    assert len(attempts) == 2
    assert renderer.tapes == []



def test_the_refused_render_names_every_argument_given(finished_run, tmp_path,
                                                       monkeypatch, renderer,
                                                       capsys):
    """The re-walk of 0.5.2: the exit-6 line named `render RUN --outdir OUT`
    and dropped the `--products` the user gave, so running it as printed
    rendered the default products.  The line carries the command as typed."""
    from arwen_global import cli
    from arwen_global.runner import RENDER_CONTEXT_NAME

    _cfg, rundir = finished_run
    (rundir / RENDER_CONTEXT_NAME).unlink()
    _refuse_every_decode(monkeypatch)
    argv = ["render", str(rundir), "--config", str(tmp_path / "analysis.toml"),
            "--outdir", str(tmp_path / "pictures"), "--products", "mslp_10m_winds",
            "--overwrite"]
    assert cli.main(argv) == cli.EXIT_HOST_MEMORY
    err = capsys.readouterr().err
    refusal = [line for line in err.splitlines() if "4762606533" in line]
    assert len(refusal) == 1, err
    assert refusal[0].endswith(
        "free host memory, then draw them with: gpuwm-global " + shlex.join(argv))
    assert "--products mslp_10m_winds" in refusal[0]
    assert renderer.tapes == []

def _go(tmp_path, rundir, monkeypatch) -> int:
    """``go`` on the smoke grid.  The synthetic frame's forecast fails two of
    the run's water gates (its verdict is not what these gates read), so the
    forecast stage is the real run door with its verdict taken as a pass."""
    from arwen_global import cli

    door = cli._run

    def forecast(leg):
        door(leg)
        return 0

    monkeypatch.setattr(cli, "_run", forecast)
    return cli.main(["go", str(tmp_path / "analysis.toml"), "--outdir", str(rundir),
                     "--overwrite"])


def _refuse_after_the_forecast(monkeypatch) -> list:
    """The forecast's own decode runs; every later one is refused (the walk:
    the forecast passed, then the host had less free memory)."""
    from arwen_global import analysis_initial

    attempts: list = []
    forecast = analysis_initial.analysis_initial_state
    refused = _refusal_class()

    def decode(*args, **kwargs):
        attempts.append(1)
        if len(attempts) > 1:
            raise refused(WALK_REFUSAL)
        return forecast(*args, **kwargs)

    monkeypatch.setattr(analysis_initial, "analysis_initial_state", decode)
    return attempts


def test_go_draws_its_forecast_without_a_second_decode(tmp_path, analysis_at,
                                                        monkeypatch, renderer):
    pytest.importorskip("netCDF4")
    analysis_at(datetime(2026, 8, 30, 18))
    _analysis_cfg(tmp_path)
    attempts = _refuse_after_the_forecast(monkeypatch)
    rundir = tmp_path / "day"
    assert _go(tmp_path, rundir, monkeypatch) == 0
    assert len(attempts) == 1
    assert len(list((rundir / "pictures").glob("wrfout_*.png"))) == 3


def test_go_says_the_forecast_is_complete_when_its_render_is_refused(
        tmp_path, analysis_at, monkeypatch, renderer, capsys):
    """The context could not be written, so the render must rebuild, and the
    host refuses: the forecast is on disk and the line says how to draw it."""
    pytest.importorskip("netCDF4")
    from arwen_global import cli, runner

    analysis_at(datetime(2026, 8, 30, 18))
    _analysis_cfg(tmp_path)
    monkeypatch.setattr(runner, "write_render_context", lambda *a, **k: None)
    attempts = _refuse_after_the_forecast(monkeypatch)
    rundir = tmp_path / "day"
    code = _go(tmp_path, rundir, monkeypatch)
    err = capsys.readouterr().err
    assert code == cli.EXIT_HOST_MEMORY
    assert len(attempts) == 2
    assert "Traceback" not in err
    refusal = [line for line in err.splitlines() if "4762606533" in line]
    assert len(refusal) == 1, err
    assert refusal[0].startswith("go: the forecast is complete (3 checkpoints in ")
    assert f"gpuwm-global render {rundir} --outdir {rundir / 'pictures'}" in refusal[0]
    assert len(sorted(rundir.glob("arwen_global_step*.npz"))) == 3
    assert renderer.tapes == []
