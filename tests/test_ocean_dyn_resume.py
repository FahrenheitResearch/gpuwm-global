# SPDX-License-Identifier: Apache-2.0
"""A tripolar ocean-only run with the 5-category sea ice, resumed from its checkpoint, is the uninterrupted run.

THE BREAKAGE THIS PREVENTS: the driver carried the frazil an ocean step formed to the next sea-ice step in memory
only, so a resumed run's first ice step took no frazil and the run left the uninterrupted one from there (the
1 degree tripolar run resumed at day 15 differed from the uninterrupted run a day later).  On the CPU, a small
tripolar grid losing heat at the freezing point (frazil every step)."""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np

from arwen_global.ocean_dyn import driver
from arwen_global.ocean_dyn import tripolar_case as tc
from arwen_global.ocean_dyn.grid import write_npz
from arwen_global.ocean_dyn.init import SCHEMA
from arwen_global.ocean_dyn.tripolar import idealized_tripolar, level_edges_gfsv17


def _grid():
    edges = level_edges_gfsv17(nlev=8, bottom_m=300.0)
    return idealized_tripolar(nx=24, ny_south=3, ny_merc=8, ny_bipolar=6, nz=8, depth_m=300.0, z_edges_m=edges)


class _Freezing:
    """GODAS stand-in: 250 W m-2 out of the sea, a 0.05 N m-2 stress, the freezing point as the SST."""

    def __init__(self, grid, godas_dir, xp):
        self.grid = grid

    def at(self, when):
        wet = self.grid.wet
        z = np.zeros((self.grid.ny, self.grid.nx))
        return {"q_ns": np.where(wet, -250.0, 0.0), "taux": np.where(wet, 0.05, 0.0),
                "tauy": np.where(wet, -0.02, 0.0), "salt_flux": z.copy(), "godas_sst_c": np.where(wet, -1.8, 0.0)}


def _case(tmp_path, monkeypatch):
    grid = _grid()
    gpath = tmp_path / "grid.npz"
    grid.write(gpath)
    ny, nx, nz = grid.ny, grid.nx, grid.nz
    z = grid.z_t_nom[:, None, None]
    arrays = {"schema": SCHEMA, "theta": np.where(grid.tmask, -1.75 + 0.002 * z, 0.0),
              "salt": np.where(grid.tmask, 33.0 + 0.003 * z, 0.0),
              "u": np.zeros((nz, ny, nx), np.float32), "v": np.zeros((nz, ny, nx), np.float32),
              "eta": np.zeros((ny, nx)), "valid_utc": "2026-10-20T00:00:00Z",
              "provenance_json": json.dumps({"test": True}),
              "sss_month": np.full((12, ny, nx), 33.0, np.float32),
              "sponge_t": np.zeros((12, nz, 0, nx), np.float32),
              "sponge_s": np.zeros((12, nz, 0, nx), np.float32),
              "sponge_rows": np.zeros(0, np.int32)}
    ipath = tmp_path / "init.npz"
    write_npz(ipath, arrays)
    monkeypatch.setattr(driver, "GodasForcing", _Freezing)
    monkeypatch.setattr(tc, "oisst_ice", lambda path, g: np.where(g.wet & (np.abs(g.lat_t2) > 40.0), 0.6, 0.0))
    ice_start = tmp_path / "oisst.nc"
    ice_start.write_bytes(b"stand-in")

    def run(name, days, fresh=False, log=lambda s: None):
        driver.run(grid_path=gpath, init_path=ipath, godas_dir=tmp_path, start=datetime(2026, 10, 20),
                   days=days, out_dir=tmp_path / name, xp=np, config="gfsv17", checkpoint_days=0.125,
                   log=log, sea_ice="mevp_5cat", ice_start=ice_start, fresh=fresh)
        return tmp_path / name

    return run


def _load(out):
    with np.load(sorted(out.glob("state-*.npz"))[-1]) as d:
        st = {k: d[k] for k in d.files if k != "meta_json"}
    with np.load(out / "ice-state.npz") as d:
        ice = {k: d[k] for k in d.files}
    return st, ice


def test_a_resumed_run_with_sea_ice_is_the_uninterrupted_run(tmp_path, monkeypatch):
    run = _case(tmp_path, monkeypatch)
    whole = run("whole", 0.25)
    run("split", 0.125)
    split = run("split", 0.25)
    st_w, ice_w = _load(whole)
    st_s, ice_s = _load(split)
    differ = [k for k in st_w if not np.array_equal(st_w[k], st_s[k])]
    differ += ["ice " + k for k in ice_w if k in ice_s and not np.array_equal(ice_w[k], ice_s[k])]
    assert not differ, differ
    assert float(np.abs(ice_w[driver.FRAZIL_KEY]).max()) > 0.0  # the case forms frazil, so the test can fail


def test_a_checkpoint_without_carried_frazil_still_resumes(tmp_path, monkeypatch):
    """A checkpoint written by 0.5.1 or earlier has no carried frazil: it resumes (with none), as it did."""
    run = _case(tmp_path, monkeypatch)
    out = run("old", 0.125)
    p = out / "ice-state.npz"
    with np.load(p) as d:
        kept = {k: d[k] for k in d.files if k != driver.FRAZIL_KEY}
    np.savez(p, **kept)
    run("old", 0.25)
    st, ice = _load(out)
    assert all(np.isfinite(v).all() for v in st.values())
    assert driver.FRAZIL_KEY in ice


def test_the_restoring_target_does_not_depend_on_which_step_asked_first():
    """THE BREAKAGE THIS PREVENTS: the SSS target was cached at the weight of the first step that fell in its
    cache slot, so a resumed run (whose first step in the slot is another) restored toward another target."""
    from types import SimpleNamespace

    from arwen_global.ocean_dyn.init import Targets

    ny, nx = 3, 4
    sss = np.stack([np.full((ny, nx), 30.0 + m) for m in range(12)]).astype(np.float32)
    init = SimpleNamespace(arrays={"sss_month": sss, "sponge_t": np.zeros((12, 1, 0, nx), np.float32),
                                   "sponge_s": np.zeros((12, 1, 0, nx), np.float32)})
    start = datetime(2026, 10, 15)
    t1, t2 = 15.0 * 86400.0, 15.0 * 86400.0 + 900.0      # two steps in one cache slot
    whole = Targets(init, start, np)
    whole.sss_target(t1)
    resumed = Targets(init, start, np)
    assert np.array_equal(whole.sss_target(t2), resumed.sss_target(t2))


def test_fresh_starts_over_and_resume_stays_the_default(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (fresh-install walk of 0.5.2): a second run into the same --out resumed from
    its newest state with nothing in the help to say so; a user rerunning to start over got a resumed run and
    its rows appended to the first run's.  Resuming stays the default (it is bit for bit the straight run) and
    says so; --fresh removes the run's own files first and is then a first run in an empty folder."""
    run = _case(tmp_path, monkeypatch)
    first = run("first", 0.125)
    lines = []
    run("reused", 0.25)
    resumed = run("reused", 0.25, log=lines.append)
    assert any(line.startswith("ocean run: resuming from state-") and "--fresh starts over" in line
               for line in lines), lines
    (resumed / "notes.txt").write_text("the user's own file")
    lines.clear()
    fresh = run("reused", 0.125, fresh=True, log=lines.append)
    assert lines[0].startswith("ocean run: --fresh: starting over in ") and "removed" in lines[0], lines
    assert not any("resuming" in line for line in lines)
    assert (fresh / "notes.txt").read_text() == "the user's own file"
    assert sorted(p.name for p in fresh.glob("state-*.npz")) == sorted(p.name for p in first.glob("state-*.npz"))
    st_f, ice_f = _load(first)
    st_r, ice_r = _load(fresh)
    differ = [k for k in st_f if not np.array_equal(st_f[k], st_r[k])]
    differ += ["ice " + k for k in ice_f if not np.array_equal(ice_f[k], ice_r[k])]
    assert not differ, differ
    assert (fresh / "rows.jsonl").read_text() == (first / "rows.jsonl").read_text()


def test_the_help_says_the_run_resumes_and_names_fresh():
    import argparse

    from arwen_global.ocean_dyn import cli

    parser = argparse.ArgumentParser(prog="gpuwm-global ocean")
    cli.add_arguments(parser)
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    text = " ".join(sub.choices["run"].format_help().split())
    assert "RESUMES BY DEFAULT" in text and "--fresh" in text and "starts over" in text
