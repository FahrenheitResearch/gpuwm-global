"""The seam manifest, against the engine actually installed.

`arwen_global.core` is what this package carries.  The seam is what it does
not: the engine files it still reaches, pinned by path, size and SHA-256 at
the engine version the decision to leave them was measured against.

WHY THIS FILE EXISTS.  A pip resolution inside `gpuwm>=2.8.0,<2.9` can put a
different engine underneath and print nothing about a file's contents.
`gpuwm/core/constants.py` alone supplies CUDA_DEFINES to the preamble of every
carried kernel, so moving it moves every kernel's assembled source, its
digest, its PTX and its floating-point contraction with no other signal.

WHAT A FAILURE HERE MEANS depends on which test fails, and the split is the
point.  A manifest that does not describe this repository is a defect in this
package.  A manifest that no longer matches the INSTALLED engine is a fact
about the engine: the run is not refused, and `doctor` reports each moved
file as a note naming the engine the pins were taken at, counted in its closing
line; only an absent file is a gap (from 0.5.4; a gap from 0.4.0 to 0.5.3).
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("gpuwm", reason="the engine the seam is measured against")

from arwen_global.engine_seam import (  # noqa: E402
    SEAM_SCHEMA, check_seam, engine_root, load_manifest, manifest_path, pins_at, proven_engines,
)

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src" / "arwen_global"

def _carve_table():
    """`tools/resync_from_owner.py`, loaded by path rather than restated.

    THE BREAKAGE THIS PREVENTS.  What this package carries was written out
    here as a literal beside the same list in the carve table.  Drop a module
    from `CORE_CARVE` and leave it in the literal and the closure test below
    treats it as carried, so it is neither carried nor pinned and nothing
    reports it when the engine underneath moves.  The other direction, added
    to the carve and forgotten here, fails loudly, which is the safe half; a
    table read from the tool has no halves.
    """

    tool = REPO / "tools" / "resync_from_owner.py"
    spec = importlib.util.spec_from_file_location("resync_from_owner", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: What the package carries, so a `gpuwm.` name that resolves to one of these
#: is neither pinned nor a hole: the bytes travel in the wheel.  The Python
#: rows of the carve table, which is where the decision is made.
CARRIED = {src for src, _ in _carve_table().CORE_CARVE if src.endswith(".py")}

#: Pinned files no `import gpuwm...` statement in this tree names.  Each is
#: reached THROUGH another pinned file, which is why a walk of this package's
#: own imports cannot see it, and each is stated here rather than allowed by
#: a pattern that would also allow a rationale nobody checked.
INDIRECT = {
    # staying gpuwm/core/state.py binds both at ITS module scope
    "gpuwm/core/sase_limits.py",
    "gpuwm/core/wdm6_constants.py",
}

#: Content this package depends on outside the carried physics: the batched
#: eigensolver the carried LETKF arithmetic (arwen_global/da/letkf_core.py)
#: calls on the device, and the switch the native suite reads.
OUTSIDE_THE_CORE = {"gpuwm/core/jacobi_eigh.py", "gpuwm/local_gpu.py"}


def _installed_engine_version() -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("gpuwm")
    except PackageNotFoundError:
        return None


_INSTALLED = _installed_engine_version()
_PINNED = proven_engines(load_manifest())

#: THE VERSION THIS TABLE CAN SPEAK ABOUT, and the rule is the one
#: `tests/test_engine_divergence.py` already follows.  Every row is a SHA-256
#: read off one published engine, and the declared range `gpuwm>=2.8.0,<2.9`
#: legitimately resolves others: 2.7.3 moved eight of these files against
#: 2.7.0 with nothing the package reaches changing behaviour.  A hash
#: mismatch there is a fact about somebody else's release, not a defect in
#: this package, and the doctor already prints it file by file as "moved".
#: So the two nodes that COMPARE hashes run against the pinned version and
#: skip, naming both versions, on any other; every other node here is about
#: this repository and always runs.
#:
#: The refusal is elsewhere, on purpose: the dependency ceiling.
needs_pinned_engine = pytest.mark.skipif(
    _INSTALLED not in _PINNED,
    reason=(f"the seam rows were read off gpuwm {', '.join(_PINNED)} and the installed "
            f"engine is {_INSTALLED or 'absent'}; re-pin with "
            "`python tools/pin_engine_seam.py` to hold the table to this "
            "one, and read `gpuwm-global doctor` for the per-file rows"))


def _boundary_instrument():
    """`tools/measure_boundary.py`, loaded by path rather than reimplemented.

    Its `collect` is a pure AST walk of this package's source: it never
    imports the package, which is what makes it usable from a test that is
    asking what the package imports.
    """

    tool = REPO / "tools" / "measure_boundary.py"
    spec = importlib.util.spec_from_file_location("measure_boundary", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _engine_relative(module: str, root: Path) -> str | None:
    """The engine file a dotted `gpuwm...` name resolves to, or None."""

    stem = module.replace(".", "/")
    for candidate in (f"{stem}.py", f"{stem}/__init__.py"):
        if (root / candidate).is_file():
            return candidate
    return None


def _imports_by_file() -> dict[str, set[str]]:
    """{engine module: {files in this package that import it}}."""

    collected = _boundary_instrument().collect(SRC)
    out: dict[str, set[str]] = {}
    for module, symbols in collected.items():
        for symbol, where in symbols.items():
            out.setdefault(module, set()).update(where)
            # `from gpuwm.core import health_ledger` is recorded as the
            # PACKAGE plus a symbol, and the file it actually reaches is
            # `gpuwm/core/health_ledger.py`.  A closure that only resolved
            # the module half would miss every submodule imported that way,
            # which on this tree is the ledger, the constants and the
            # companion-data resolver.
            out.setdefault(f"{module}.{symbol}", set()).update(where)
    return out


def test_the_manifest_ships_inside_the_package():
    path = manifest_path()
    assert path.is_file(), (
        f"{path} is missing from this install; without it the doctor cannot "
        "say whether the engine underneath the carried physics is the one "
        "this package was measured against")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == SEAM_SCHEMA
    assert payload["engine"]["distribution"] == "gpuwm"
    assert payload["engine"]["version"]
    assert len(payload["files"]) >= 20


def test_every_row_says_what_this_package_reaches_in_it():
    """A "moved" row a reader cannot act on is a row that wastes the trip."""

    for entry in load_manifest()["files"]:
        assert entry["path"].startswith("gpuwm/"), entry["path"]
        assert entry["path"].endswith(".py"), entry["path"]
        assert len(entry["sha256"]) == 64, entry["path"]
        # `>= 0`, not `> 0`: `gpuwm/core/__init__.py` is EMPTY at the pinned
        # version, and a pin on an empty file is the thing that catches code
        # arriving in it -- which would then execute on every import of the
        # carried physics.
        assert entry["size"] >= 0, entry["path"]
        assert len(entry.get("reached", "")) > 30, entry["path"]


def test_the_manifest_names_no_file_this_package_carries():
    """A carried file cannot move underneath us; a pin on one is noise."""

    # Non-empty is asserted first: a carve table this test could not
    # read would make the intersection empty and this row green.
    assert len(CARRIED) >= 13, sorted(CARRIED)
    named = {entry["path"] for entry in load_manifest()["files"]}
    assert not (named & CARRIED), sorted(named & CARRIED)


@needs_pinned_engine
def test_the_pins_match_the_installed_engine():
    """The measurement, on this machine, against this wheel.

    Not an assertion about which engine is installed: it reports what it
    found.  A moved row fails here rather than in a run, and the message
    names the file and what the package reaches in it.
    """

    root = engine_root()
    assert root is not None, "the engine is installed but has no file path"
    rows = check_seam(root)
    moved = [row for row in rows if row.verdict != "proven"]
    assert not moved, "\n".join(
        f"{row.path}: {row.verdict}; pinned {row.pinned_sha256[:12]}, "
        f"installed {(row.found_sha256 or 'absent')[:12]}; this package "
        f"reaches {row.reached}" for row in moved)


def _seam_rows(report):
    for title, section in report.sections:
        if title == "engine seam":
            return section
    raise AssertionError("the doctor has no engine seam section")


@needs_pinned_engine
def test_the_doctor_reports_the_seam_with_no_gap_on_the_pinned_engine():
    from arwen_global.doctor import build_report

    rows = _seam_rows(build_report())
    assert any(row.label == "seam" for row in rows)
    for row in rows:
        assert row.verdict != "gap", (row.label, row.finding, row.detail)


def test_a_moved_seam_file_is_a_counted_note_and_an_absent_one_a_gap(monkeypatch):
    """THE BREAKAGE: 0.5.3 on a fresh install of the newest engine failed its own health check with seven
    gaps (moved seam files) and advised going back to gpuwm 3.0.16, although the run worked.  A moved file is a
    note, counted in the closing line beside "No gaps" (0.3.0 printed a bare "No gaps" under seven moved
    rows, 2026-11-22), and advises no downgrade; an absent file is a gap, because the run stops."""

    import dataclasses

    import arwen_global.engine_seam as engine_seam
    from arwen_global.doctor import build_report

    real = engine_seam.check_seam()
    assert real, "the manifest names no file"
    # every file as pinned, then one moved: the doctor's reading is under test, not the installed engine (on
    # an engine other than the pinned one other files move too, and the doctor rightly names each of them;
    # this test held only on the pinned engine and failed beside it, e.g. 0.5.1 with gpuwm 3.0.11)
    as_pinned = tuple(dataclasses.replace(row, found_sha256=row.pinned_sha256, found_size=row.pinned_size)
                      for row in real)
    moved = (dataclasses.replace(as_pinned[0], found_sha256="0" * 64),) + as_pinned[1:]
    monkeypatch.setattr(engine_seam, "check_seam", lambda root=None: moved)
    report = build_report()
    rows = _seam_rows(report)
    name = real[0].path.rsplit("/", 1)[-1]
    assert not [row for row in rows if row.verdict == "gap"]
    note = next(row for row in rows if row.label == name)
    assert (note.finding, note.verdict) == ("moved", "note")
    assert not any("gpuwm==" in line for line in note.detail), note
    assert "1 engine file(s) differ" in report.render()

    pinned = load_manifest()["engine"]["version"]
    absent = (dataclasses.replace(as_pinned[0], found_sha256=None, found_size=None),) + as_pinned[1:]
    monkeypatch.setattr(engine_seam, "check_seam", lambda root=None: absent)
    rows = _seam_rows(build_report())
    gaps = [row for row in rows if row.verdict == "gap"]
    assert [row.label for row in gaps] == [name]
    # The proven engine the installed one was compared with: the pinned one, or the installed engine itself when
    # it is among the proven ones (3.0.19 under a 3.1.0 pin).  The engine alone, because gpuwm pins its own data
    # companion and not at its own number: "gpuwm-data==3.1.0" names no release.
    against = real[0].pinned_engine or pinned
    advice = [line for line in gaps[0].detail if "pip install" in line]
    assert advice and all(f'"gpuwm=={against}"' in line for line in advice), gaps[0]
    assert not any("gpuwm-data==" in line for line in gaps[0].detail), gaps[0]


def _engine_tree(root, payload, version):
    """A folder whose seam files have the digests of one proven engine: the files themselves are stand-ins, so the
    digests are served through the module's reader."""
    for path in pins_at(payload, version):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(f"{version} {path}", encoding="utf-8")
    return root


@pytest.mark.parametrize("which", [0, -1])
def test_every_proven_engine_is_proven_whole(monkeypatch, tmp_path, which):
    """THE BREAKAGE: 0.5.2 pinned gpuwm 3.0.12, `pip` installed 3.0.15, and the doctor of a fresh install exited 1
    naming ten moved files, on an engine that gives the same checkpoints."""
    import arwen_global.engine_seam as engine_seam

    payload = load_manifest()
    version = proven_engines(payload)[which]
    root = _engine_tree(tmp_path, payload, version)
    pins = pins_at(payload, version)
    monkeypatch.setattr(engine_seam, "_sha256",
                        lambda path: pins[path.relative_to(root).as_posix()]["sha256"])
    rows = check_seam(root)
    assert {row.verdict for row in rows} == {"proven"}
    assert {row.pinned_engine for row in rows} == {version}


def test_a_file_of_another_proven_engine_is_moved(monkeypatch, tmp_path):
    """The comparison is with one engine, whole: one proven engine's file in another's tree is not proven."""
    import arwen_global.engine_seam as engine_seam

    payload = load_manifest()
    newest, *others = proven_engines(payload)
    other, path = next((v, p) for v in others for p in payload["proven_engines"][v])
    root = _engine_tree(tmp_path, payload, newest)
    pins = {**pins_at(payload, newest), path: pins_at(payload, other)[path]}
    monkeypatch.setattr(engine_seam, "_sha256",
                        lambda p: pins[p.relative_to(root).as_posix()]["sha256"])
    moved = [row.path for row in check_seam(root) if row.verdict != "proven"]
    same_elsewhere = any(all(pins[p]["sha256"] == pins_at(payload, v)[p]["sha256"] for p in pins) for v in others)
    assert moved == ([] if same_elsewhere else [path])


@needs_pinned_engine
def test_the_pin_tool_reads_the_engine_rather_than_the_manifest():
    """`--check` must be able to disagree, or it proves nothing."""

    proc = subprocess.run(
        [sys.executable, str(REPO / "tools" / "pin_engine_seam.py"), "--check"],
        capture_output=True, text=True, cwd=str(REPO))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "proven against gpuwm" in proc.stdout, proc.stdout


# --------------------------------------------------------- the closure

def test_every_engine_file_the_carried_physics_imports_is_carried_or_pinned():
    """The table covers what the carved physics reaches, or it says so falsely.

    THE BREAKAGE THIS PREVENTS, and it had already happened when this test was
    written.  The first seam table was assembled from the engine names the
    carved SCHEMES bind, which is not the closure: twenty-four further engine
    files were imported by code under `src/arwen_global/core/` and pinned
    nowhere, twelve of them at module scope, so they executed on every import
    of the carried physics driver.  Six of the twenty-four differed between
    the published engine and the tree this model was graded in.  Nothing was
    measurably wrong -- the six differ in code no door of this package enters
    -- but `gpuwm-global doctor` printed "N/N files proven" over a table that
    covered half of what the carried physics imports, and a 2.7.1 that moved
    one of them would have changed what the driver imports with no row
    anywhere.

    The closure is computed here from the same AST walk the boundary
    instrument uses, so this is a set difference rather than a second
    instrument with its own opinion.
    """

    root = engine_root()
    assert root is not None, "the engine is installed but has no file path"
    pinned = {entry["path"] for entry in load_manifest()["files"]}
    missing: list[str] = []
    for module, files in sorted(_imports_by_file().items()):
        inside = sorted(f for f in files if f.startswith("src/arwen_global/core/"))
        if not inside:
            continue
        relative = _engine_relative(module, root)
        if relative is None:
            # Absent from the installed engine entirely.  That is a boundary
            # GAP, which `tools/measure_boundary.py` reports by name and the
            # doctor prints; it is not a file this table can pin.
            continue
        if relative in CARRIED or relative in pinned:
            continue
        missing.append(f"{relative} ({module}), imported by {', '.join(inside)}")
    assert not missing, (
        "an engine file the carried physics imports is neither carried nor "
        "pinned, so nothing reports it when the engine underneath moves:\n  "
        + "\n  ".join(missing))


def test_the_table_stays_inside_the_scope_it_states():
    """Scope drift the other way: a pin nobody can justify is not free.

    Every pinned row is reached by the carried physics, reached THROUGH
    another pinned file, or one of the two content dependencies outside the
    carved core.  The door modules -- the run plan, the fetchers, the obs
    readers, the writers -- are deliberately not here: what this package
    depends on there is an API, measured by symbol and by signature, and
    pinning their bytes would print a moved row on every engine release while
    saying nothing about the physics.
    """

    root = engine_root()
    assert root is not None
    reached_by_core: set[str] = set()
    for module, files in _imports_by_file().items():
        if not any(f.startswith("src/arwen_global/core/") for f in files):
            continue
        relative = _engine_relative(module, root)
        if relative:
            reached_by_core.add(relative)
    allowed = reached_by_core | INDIRECT | OUTSIDE_THE_CORE
    pinned = {entry["path"] for entry in load_manifest()["files"]}
    stray = sorted(pinned - allowed)
    assert not stray, (
        "a pinned row is outside the scope this table states: it is not "
        "imported by the carried physics, not one of the files reached "
        "through another pinned file, and not one of the two content "
        "dependencies outside the carved core:\n  " + "\n  ".join(stray))


def test_the_closure_walk_actually_sees_this_package():
    """A walk that resolved to nothing would make both tests above green."""

    imports = _imports_by_file()
    assert len(imports) > 40, len(imports)
    core = {module for module, files in imports.items()
            if any(f.startswith("src/arwen_global/core/") for f in files)}
    assert len(core) > 20, sorted(core)
    assert "gpuwm.core.constants" in core
