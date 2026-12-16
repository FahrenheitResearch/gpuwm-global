"""The adjoint checks leave a size out by name when the engine refuses its perturbed start.

Noah-MP stops a column whose water, energy or shortwave budget does not close (WRF's wrf_error_fatal). On the T127
tempo_edmf start (GDAS 2026-11-08, one latitude band) a perturbed start of the per-field G3 raised Noah-MP's
WaterBalanceError (ERRWAT 0.31 kg m-2 per step) in the clean forward process and the whole check stopped with no
receipt. The clean process now records the size as refused with the engine's message, and the judge reads the
sizes that ran: a full ladder is judged as before, too few sizes are not judgeable, by name.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest


class _St:
    def __init__(self, x):
        self.x = x


def _fake_state(monkeypatch, api):
    S = api.S
    monkeypatch.setattr(S, "state_dict", lambda st: {"a": st.x})
    monkeypatch.setattr(S, "perturb", lambda st, dx, e: _St(st.x + e * dx["a"]))
    monkeypatch.setattr(S, "rdot", lambda a, b: float(np.sum(np.asarray(a) * np.asarray(b))))
    monkeypatch.setattr(S, "load_arrays", lambda p: {"a": np.ones(4)})


def _rows(sizes, refused=()):
    # J(x) = sum(x)**2 / 2 around x = 1 (four cells): J(x +/- e) and the gradient 4 per cell
    j = lambda e: 0.5 * (4.0 + 4.0 * e) ** 2
    return [{"size": e, "refused": "WaterBalanceError: land column 49640"} if e in refused else
            {"size": e, "J_plus": j(e), "J_minus": j(-e), "switched_columns": 0} for e in sizes]


def test_a_refused_size_is_left_out_by_name(monkeypatch):
    pytest.importorskip("gpuwm.ad.gates")
    from arwen_global.ad import api
    _fake_state(monkeypatch, api)
    st0 = _St(np.ones(4))
    g = {"a": np.full(4, 4.0)}
    clean = {"J0": 8.0, "groups": {"full": _rows(api.SIZES)}}
    ok = api._judge_g3({"full": ["a"]}, [], {"full": "dx"}, g, st0, clean, 1e-12)["full"]
    assert ok["outcome"] != "not-judgeable" and "refused_sizes" not in ok
    clean["groups"]["full"] = _rows(api.SIZES, refused=(1.0,))
    r = api._judge_g3({"full": ["a"]}, [], {"full": "dx"}, g, st0, clean, 1e-12)["full"]
    assert r["outcome"] == "not-judgeable" and not r["passed"]
    assert r["refused_sizes"] == [{"size": 1.0, "reason": "WaterBalanceError: land column 49640"}]
    assert "refused" in r["reason"]


def test_the_clean_process_records_the_engines_refusal(monkeypatch, tmp_path):
    sflx = pytest.importorskip("gpuwm.core.noahmp_sflx")
    from arwen_global.ad import _fd_worker as W
    from arwen_global.ad import _state as S

    class Model:
        pass

    calls = {"n": 0}

    def run_engine(model, st, dt, n):
        calls["n"] += 1
        if getattr(st, "big", False):
            raise sflx.WaterBalanceError("land column 49640: Water budget problem in NOAHMP LSM")
        return st

    class Cfg:
        dt_s = 60.0

    st0 = _St(np.ones(4))
    monkeypatch.setattr(S, "build", lambda c, s, keep_history: (Cfg, Model(), st0))
    monkeypatch.setattr(S, "hash_state", lambda st: "h")
    monkeypatch.setattr(S, "run_contiguous", lambda m, st, dt, n: st)
    monkeypatch.setattr(S, "run_engine", run_engine)
    monkeypatch.setattr(S, "save_arrays", lambda p, d: None)
    monkeypatch.setattr(S, "load_arrays", lambda p: {"a": np.ones(4)})
    monkeypatch.setattr(S, "state_dict", lambda st: {"a": st.x})
    monkeypatch.setattr(S, "objective", lambda d, w: float(np.sum(d["a"])))

    def perturb(st, dx, e):
        out = _St(st.x + e * dx["a"])
        out.big = abs(e) >= 1.0
        return out

    monkeypatch.setattr(S, "perturb", perturb)
    monkeypatch.setattr(W, "_switched_columns", lambda a, b: 0)
    monkeypatch.setattr(S, "write_json", lambda p, d: Path(p).write_text(json.dumps(d)))
    spec = {"config": "c", "spinup": 1, "steps": 1, "forecast_out": "f", "weights": "w",
            "directions": {"full": "dx"}, "sizes": [1.0, 0.1], "out": str(tmp_path / "out.json")}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    assert W.main(str(tmp_path / "spec.json")) == 0
    rows = json.loads((tmp_path / "out.json").read_text())["groups"]["full"]
    assert rows[0]["size"] == 1.0 and rows[0]["refused"].startswith("WaterBalanceError: land column 49640")
    assert rows[1]["size"] == 0.1 and "J_plus" in rows[1]


def test_the_clean_process_takes_the_earlier_path_of_the_default_parts(monkeypatch, tmp_path):
    # The tape is recorded in the adjoint door's process on the earlier path of the default fast parts; the
    # clean process (the G1 reference forward, the G3 finite differences) is a fresh interpreter and must take
    # the same path, or G1 compares the earlier step with the fast one (0.5.3 before this: G1 failed, 2e5 bytes).
    from arwen_global import turbo
    from arwen_global.ad import _fd_worker as W
    from arwen_global.ad import _state as S

    monkeypatch.setattr(turbo, "_EARLIER_PATH", False)
    for name in [turbo.UMBRELLA] + [v[0] for v in turbo.PARTS.values()]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("GPUWM_NUMERICS", raising=False)
    assert turbo.default_parts_in_effect() == turbo.DEFAULT_PARTS
    seen = {}

    class Stop(Exception):
        pass

    def build(c, s, keep_history):
        seen["parts"] = turbo.default_parts_in_effect()
        raise Stop

    monkeypatch.setattr(S, "build", build)
    spec = tmp_path / "fd_spec.json"
    spec.write_text('{"config": "c", "spinup": 0, "steps": 1}', encoding="utf-8")
    with pytest.raises(Stop):
        W.main(str(spec))
    assert seen["parts"] == ()
