"""The adjoint's four checks on a card, on the shipped T42 L40 case (arwen_global.ad).

THE BREAKAGE THIS PREVENTS: a change to the engine or to the derivative code
that makes the adjoint disagree with the engine it differentiates (G1 the
forecast bytes and the recorded forward, G2 the kernel dot products, G3
finite differences of the engine's own step, G4 repeatability).
`docs/adjoint.md` gives the scope.  The case is the analytic planet of
`arwen_global_adjoint_t42_l40`: no download, no statics.  The release-size
run (1 and 6 steps from a 3-hour state, per field) is
tools/arwen_global_adjoint_gate.sh.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.gpu


def test_one_step_meets_g1_g2_g4_and_a_g3_fail_keeps_the_whole_model_gradient_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from arwen_global.ad import adjoint_test

    # From the documented start (3 h into the run): G2's capture moves on to the next step that calls
    # radiation, and by then there is cloud for the cloud-optics derivatives to act on (from 12 steps
    # in, the shortwave one had no cloud to see, so both sides of its dot product were zero).
    rec = adjoint_test("arwen_global_adjoint_t42_l40", 1, spinup=36, workdir=tmp_path,
                       receipt=tmp_path / "receipt.json")
    v = rec["verdict"]
    assert v["G1"], rec["G1"]          # includes the forecast continued on the model the adjoint ran on
    assert v["G4"], rec["G4"]
    assert v["G2"], [r["name"] for fam in rec["G2"].values() for r in fam if not r.get("pass")]
    # G2's capture holds a radiation call, so the RRTMGP derivatives are among the kernels tested
    assert rec["G2_capture"]["window_calls_radiation"], rec["G2_capture"]
    assert len(rec["G2"]["rrtmgp"]) == 10, [r["name"] for r in rec["G2"]["rrtmgp"]]
    # G3: the whole-model gradient's own check.  While any direction fails (26 Nov 2026, RTX PRO 6000:
    # the large-scale whole-state direction, FD/AD 0.87 to 1.06), its door must stay refused by name;
    # lifting it needs that check passed on a real analysis as well (docs/adjoint.md).
    if any(o == "fail" for o in v["G3"].values()):
        from arwen_global.ad import api

        with pytest.raises(api.WholeModelGradientRefused):
            api.sensitivity("arwen_global_adjoint_t42_l40", 6, "sfc_temperature_k", spinup=36)


def test_a_start_that_has_not_been_stepped_is_refused():
    """From the cold start the soil-temperature gradient came out zero against a non-zero finite
    difference of the released engine (its first step builds the land model's soil arrays)."""
    from arwen_global.ad import _state as S

    cfg, model, st = S.build("arwen_global_adjoint_t42_l40", 0)
    with pytest.raises(S.Unsupported, match="has not been through an engine step"):
        S.check_state_supported(model, st)


def test_a_start_with_sea_ice_records_the_engines_step_and_differentiates_it():
    """Sea ice (whole and partial packs) on the shipped planet: the adjoint takes the start, the step it
    records is the engine's byte for byte, and the gradient reaches the ice column's layers.

    THE BREAKAGE THIS PREVENTS: a frozen-surface, lead-tile or 2 m path on the tape that is not the
    engine's (the recorded forward would differ), or one whose derivative is dropped."""
    import cupy as cp

    from arwen_global.ad import _state as S
    from arwen_global.ad.api import Adjoint

    cfg, model, st = S.build("arwen_global_adjoint_t42_l40", 0)
    ice = st.surface.sea_ice_fraction.copy()
    land = st.surface.land_fraction > 0.5
    lat = cp.asarray(model.transform.grid.lat_rad)[:, None] * cp.ones_like(ice)
    ice[land & (lat > 0)] = 1.0      # whole packs
    ice[land & (lat <= 0)] = 0.7     # partial packs (open-water leads)
    st.surface.sea_ice_fraction = ice
    # the analytic planet is warm: a pack at its skin would sit at the melting point, where the
    # column is capped and its derivative is zero, so the packs start at 250 K
    packed = ice >= 0.5
    st.surface.soil_temperature_k = cp.where(packed[None], cp.float32(250.0), st.surface.soil_temperature_k)
    st.surface.temperature_k = cp.where(packed, cp.float32(250.0), st.surface.temperature_k)
    st = S.run_engine(model, st, cfg.dt_s, 1)      # the runtime fixes its masks on this first step
    S.check_state_supported(model, st)
    n = S.surface_columns(model, st)
    assert n["sea_ice"] > 0 and n["partial_pack"] > 0, n
    y = S.state_dict(S.run_engine(model, st, cfg.dt_s, 1))
    w = {"sfc_temperature_k": cp.ones_like(y["sfc_temperature_k"])}
    out, grads, _ = Adjoint(model, cfg)._window_gradient(st, 1, w, dt_s=cfg.dt_s)
    for k, a in y.items():
        assert int(cp.count_nonzero(a.view(cp.uint8) != out[k].view(cp.uint8))) == 0, k
    frozen = S.frozen_columns(model, st)
    assert frozen > 0
    g = grads["sfc_soil_temperature_k"][0]
    assert bool(cp.all(cp.isfinite(g)))
    assert float(cp.abs(g[packed]).max()) > 0.0


def test_the_borrow_adjoint_takes_float64_gradients_on_a_float32_column():
    """THE BREAKAGE THIS PREVENTS: a float64 window (or grad_fp64) handing float64 gradient buffers to the
    float32 positivity-borrow adjoint kernel, which read them as float32 words: on the T127 real start
    (GDAS 2026-11-08) that gave 1.25e37 in 120 cells and NaN in every gradient.  Columns as a real start
    has them: water below zero at some levels, borrowed from the neighbours."""
    import cupy as cp
    import numpy as np

    from arwen_global.ad.ops import spectral_ad as sad

    rng = np.random.default_rng(3)
    nlev, ncol = 40, 64
    mass = rng.standard_normal((nlev, ncol)).astype(np.float32) * np.float32(1e-3)
    mass[rng.random((nlev, ncol)) < 0.15] *= np.float32(-1.0)
    m = cp.asarray(mass)
    b = cp.asarray(rng.standard_normal((nlev, ncol)))
    mv = cp.asarray(rng.standard_normal(ncol))
    out64 = sad.borrow_from_neighbours_adj(m, b, mv)
    out32 = sad.borrow_from_neighbours_adj(m, b.astype(cp.float32), mv.astype(cp.float32))
    assert out64.dtype == cp.float64 and out32.dtype == cp.float32
    assert bool(cp.all(cp.isfinite(out64)))
    np.testing.assert_allclose(cp.asnumpy(out64), cp.asnumpy(out32).astype(np.float64), rtol=1e-5, atol=1e-6)


def test_the_checkpointed_window_is_the_stored_window_byte_for_byte():
    """THE BREAKAGE THIS PREVENTS: a checkpointed reverse (recompute from the state between segments)
    whose segment starts from other bytes than the stored window's, loses a variable shared between two
    keys of the carry (the land model's soil state is the surface soil state), drops a gradient handed
    across a segment boundary, or accumulates it in another order.  Any of these changes gradient bytes.
    Also a checkpoint made on a forward-only tape (no reverse rules, snapshots or kernel captures) whose
    values are not the recording tape's.  Two steps (six segments) from 35 steps in, so the first step's
    second physics half calls radiation and is run forward only before it is recorded, with checkpoints
    at every boundary and at the default stride.  And no radiation capture outlives its call
    (core/rrtmgp.py keys a dict on the kernel handles it launched: a capture held there was 22.5 GB of
    host memory per radiation call at T127 L40, and a 72-step window was killed at 84 GB)."""
    import cupy as cp

    from arwen_global.ad import _state as S
    from arwen_global.ad import api
    from arwen_global.ad.ops.physics_half_ad import _RadiationLaunchProxy
    from arwen_global.core import rrtmgp

    cfg, model, st0 = S.build("arwen_global_adjoint_t42_l40", 35, keep_history=True)
    adj = api.Adjoint(model, cfg)
    w = api._weights(model, st0, 1002)
    out_s, g_s, _ = adj._window_gradient(st0, 2, w, dt_s=cfg.dt_s, checkpoint=None)
    for stride in (1, None):
        out_c, g_c, stats = adj._window_gradient(st0, 2, w, dt_s=cfg.dt_s, stride=stride)
        assert stats.segments == 6 and stats.checkpoint == "segments"
        assert stats.segments_advanced >= 5, stats.as_dict()
        for k in out_s:
            assert int(cp.count_nonzero(out_s[k].view(cp.uint8) != out_c[k].view(cp.uint8))) == 0, (stride, k)
        for k in g_s:
            assert int(cp.count_nonzero(g_s[k].view(cp.uint8) != g_c[k].view(cp.uint8))) == 0, (stride, k)
    assert any(float(cp.abs(v).max()) > 0 for v in g_s.values())
    kept = [k for k in rrtmgp._RTE_FRAME_BYTES if isinstance(k, _RadiationLaunchProxy)]
    assert all(k._capture is None for k in kept), len(kept)


def test_copies_spilled_to_files_give_the_same_gradient_and_leave_no_file(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: GPUWM_GLOBAL_AD_SPILL_DIR (checkpoints and the radiation capture in
    files, for machines with less host memory) handing the card other bytes than it gave, or leaving
    its files behind."""
    import cupy as cp

    from arwen_global.ad import _spill
    from arwen_global.ad import _state as S
    from arwen_global.ad import api

    cfg, model, st0 = S.build("arwen_global_adjoint_t42_l40", 35, keep_history=True)
    adj = api.Adjoint(model, cfg)
    w = api._weights(model, st0, 1003)
    out_m, g_m, _ = adj._window_gradient(st0, 2, w, dt_s=cfg.dt_s)
    monkeypatch.setenv(_spill.SPILL_ENV, str(tmp_path / "spill"))
    out_f, g_f, _ = adj._window_gradient(st0, 2, w, dt_s=cfg.dt_s)
    for a, b in ((out_m, out_f), (g_m, g_f)):
        for k in a:
            assert int(cp.count_nonzero(a[k].view(cp.uint8) != b[k].view(cp.uint8))) == 0, k
    assert list((tmp_path / "spill").iterdir()) == []


def test_the_new_tiedtke_reverse_seeds_and_reads_the_levels_the_adapter_copies():
    """THE BREAKAGE THIS PREVENTS: the New Tiedtke reverse seeding the six tendencies' gradients at row 0 of
    post_run's argument, which is the whole (nz + 2)-row allocation, while the adapter copies the tendencies
    out of rows 1 to nz (``bind(name, 0)``): every level's gradient landed one level down and the top one was
    lost (on the shipped planet the scheme's omega-to-cloud-water derivative came out 3.6 times too small and
    its humidity-to-cloud-water one with the wrong sign).  Exner's gradient was read at the same wrong row."""
    from arwen_global.ad.ops.physics_half_ad import _nt_level_row, _nt_place
    from arwen_global.core.ntiedtke import NtWorkspace

    ws = NtWorkspace(ncol=7, nz=5)
    whole = ws.bind("rthcuten", 1)        # what a 1-based stage (post_run) is handed
    copied = ws.bind("rthcuten", 0)       # what the adapter copies out of
    for view in (whole, copied):
        r0 = _nt_level_row(_nt_place(view), 7)
        assert int(view[r0:r0 + 5].data.ptr) == int(copied[:5].data.ptr)


def test_new_tiedtke_alone_agrees_with_finite_differences_along_omega():
    """THE BREAKAGE THIS PREVENTS: a New Tiedtke reverse whose chain of twenty kernels is wrong as a whole
    while every kernel's own dot test holds (the outputs seeded one level off gave omega-to-vapour FD/AD 0.38
    on this planet).  The scheme is called alone, at the inputs it had in the first physics half of a window,
    and its adjoint is compared with central differences of the same call (the engine's kernels) along a
    large-scale omega direction, for a large-scale response on the scheme's vapour output."""
    import cupy as cp
    import numpy as np

    from arwen_global.ad import _state as S
    from arwen_global.ad import api
    from arwen_global.ad.autograd import RecordingTape, Var
    from arwen_global.ad.ops import full_step_ad as F
    from arwen_global.ad.ops import physics_half_ad as P

    cfg, model, st0 = S.build("arwen_global_adjoint_t42_l40", 36, keep_history=True)
    model.set_trajectory_state(None)
    F._window_targets(model, st0)
    seen = {}
    original = P._cumulus_step_ad

    def capture(tape, runtime, batch, dry_in, sfc, phys, dz, xland, pbl_out, dt_s, **kw):
        if not seen:
            host = lambda d: {k: (cp.asnumpy(v.val), v.requires_grad) for k, v in d.items()}
            seen.update(runtime=runtime, batch=host(batch), sfc=host(sfc), phys=host(phys),
                        dry_in=cp.asnumpy(dry_in.val), dz=cp.asnumpy(dz.val), xland=xland.copy(),
                        pbl={"dtheta": cp.asnumpy(pbl_out["dtheta"].val), "dqv": cp.asnumpy(pbl_out["dqv"].val),
                             "kpbl": pbl_out["kpbl"].copy()}, dt_s=dt_s, kw=kw)
        return original(tape, runtime, batch, dry_in, sfc, phys, dz, xland, pbl_out, dt_s, **kw)

    P._cumulus_step_ad = capture
    try:
        tape = RecordingTape()
        c0, _a, _s = F._initial_carry(tape, st0)
        F.STEP_SEGMENTS[0](tape, model, c0, st0, float(cfg.dt_s), "float32")
        tape.close()
    finally:
        P._cumulus_step_ad = original

    def call(domega=None):
        tp = RecordingTape()
        mk = lambda d: {k: (tp.var(cp.asarray(a)) if g else Var(cp.asarray(a))) for k, (a, g) in d.items()}
        batch = mk(seen["batch"])
        if domega is not None:
            batch["omega_half"] = tp.var(batch["omega_half"].val + domega)
        omega = batch["omega_half"]
        pbl = {"dtheta": tp.var(cp.asarray(seen["pbl"]["dtheta"])), "dqv": tp.var(cp.asarray(seen["pbl"]["dqv"])),
               "kpbl": seen["pbl"]["kpbl"]}
        original(tp, seen["runtime"], batch, tp.var(cp.asarray(seen["dry_in"])), mk(seen["sfc"]), mk(seen["phys"]),
                 tp.var(cp.asarray(seen["dz"])), seen["xland"], pbl, seen["dt_s"], **seen["kw"])
        return tp, omega, batch["qv"]

    rng = cp.random.default_rng(11)
    om = cp.asarray(seen["batch"]["omega_half"][0])
    d = (api._large_scale(model, rng.standard_normal(om.shape).astype(np.float32))
         * np.float32(0.1 * float(cp.std(om)))).astype(om.dtype)
    tp, omega, qv = call()
    w = (api._large_scale(model, rng.standard_normal(qv.shape).astype(np.float32))
         / np.float32(float(cp.std(qv.val)))).astype(qv.val.dtype)
    tp.backward([qv], [w])
    ad = S.rdot(omega.zero_grad(), d)
    tp.close()
    ratios = []
    for e in (1.0, 0.3):
        j = []
        for sg in (1.0, -1.0):
            tq, _o, q = call(np.float32(sg * e) * d)
            j.append(S.rdot(w, q.val))
            tq.close()
        ratios.append((j[0] - j[1]) / (2 * e) / ad)
    assert ad != 0.0
    assert all(abs(r - 1.0) < 0.1 for r in ratios), ratios


def _gwdo_column_fixture(n, dtype):
    """The T127 column of tests/data/gwdo_t127_column.json repeated n times along x, as gwdo's inputs."""
    import json
    from pathlib import Path

    import cupy as cp
    import numpy as np

    col = json.loads((Path(__file__).parent / "data" / "gwdo_t127_column.json").read_text())
    inp = {}
    for k, v in col.items():
        if k.startswith("_") or k in ("scalars", "truth_60_digits"):
            continue
        a = np.asarray(v, dtype=np.float32).astype(dtype)
        if k in ("var", "oc1", "sina", "cosa"):
            inp[k] = cp.asarray(np.broadcast_to(a.reshape(1, 1), (1, n)).copy())
        else:
            inp[k] = cp.asarray(np.broadcast_to(a.reshape(-1, 1, 1), (a.size, 1, n)).copy())
    return inp, col["scalars"], col["truth_60_digits"]


def test_kim_drag_derivative_matches_a_60_digit_reference_where_a_level_saturates():
    """28 Nov 2026, T127 GDAS 2026-11-08: in a column where the drag saturates at one level, the derivative is
    ill-conditioned in that layer's temperatures (60-digit condition number 1.7e5).  Differencing the rounded
    virtual temperatures put its float64 tangent 7.5e-12 and adjoint 4.9e-12 from the 60-digit derivative, and G2's
    two float64 sides 8.7e-12 apart against a rounding floor of 6.2e-15; its float32 tangent was 3.5e-3 off.
    Both sides, both requested precisions, must now be within 1e-12 (float64) and 1e-6 (float32 request, carried
    in float64) of the reference."""
    cp = pytest.importorskip("cupy")
    import numpy as np
    from arwen_global.ad.ops import pbl_sfc_gwd_ad as psgad

    entries = {}
    for key, ref in _gwdo_column_fixture(1, np.float64)[2].items():
        out, inn = key.split("/")
        entries[key] = (out[:2], int(out[3:-1]), inn.split("[")[0], int(inn.split("[")[1][:-1]), float(ref))
    for dtype, tol in ((np.float64, 1e-12), (np.float32, 1e-6)):
        n = len(entries)
        inp, sc, _ = _gwdo_column_fixture(n, dtype)
        dx = {k: cp.zeros_like(v) for k, v in inp.items()}
        for j, (o, lo, i, li, ref) in enumerate(entries.values()):
            dx[i].reshape(-1, n)[li, j] = 1
        dy = psgad.gwdo_column_tlm(inp, dx, sc)
        nz = inp["u"].shape[0]
        wb = {"du": cp.zeros_like(inp["du"]), "dv": cp.zeros_like(inp["dv"])}
        for j, (o, lo, i, li, ref) in enumerate(entries.values()):
            wb[o].reshape(nz, n)[lo, j] = 1
        xb = psgad.gwdo_column_adj(inp, wb, sc)
        for j, (key, (o, lo, i, li, ref)) in enumerate(entries.items()):
            tl = float(dy[o].reshape(nz, n)[lo, j])
            ad = float(xb[i].reshape(-1, n)[li, j])
            assert abs(tl - ref) <= tol * abs(ref), (np.dtype(dtype).name, key, "tangent", tl, ref)
            assert abs(ad - ref) <= tol * abs(ref), (np.dtype(dtype).name, key, "adjoint", ad, ref)


def test_kim_drag_dot_test_on_the_saturating_column_sits_at_its_rounding_floor():
    """The same column's float64 tangent-linear and adjoint, 64 random directions and weights at once: their dot
    products agree to max(1e-12, eps64 x sum|terms| / |dot|), G2's own rule (8.7e-12 before, over all of T127)."""
    cp = pytest.importorskip("cupy")
    import numpy as np
    from arwen_global.ad import kernel_dot as kd
    from arwen_global.ad.ops import pbl_sfc_gwd_ad as psgad

    n = 64
    inp, sc, _ = _gwdo_column_fixture(n, np.float64)
    rng = np.random.default_rng(303)
    dx = {k: cp.asarray(rng.standard_normal(v.shape) * max(float(cp.mean(cp.abs(v))), 1e-4)) for k, v in inp.items()}
    dy = psgad.gwdo_column_tlm(inp, dx, sc)
    yb = {k: cp.asarray(rng.standard_normal(dy[k].shape)) for k in ("du", "dv")}
    xb = psgad.gwdo_column_adj(inp, yb, sc)
    lhs, rhs = kd._dot_dict(dy, yb), kd._dot_dict(dx, xb)
    r = kd._check_dot(lhs, rhs, kd.TOL64, max(kd._absdot_dict(dy, yb), kd._absdot_dict(dx, xb)))
    assert r["pass"], r


def _captured_fixture(name, dtype):
    """tests/data/NAME.json: a few columns (YSU, levels x columns) or cells (Morrison) of G2's captured T127 inputs,
    as float `dtype` arrays shaped for the kernel (3-D fields as (levels, 1, n), 2-D ones as (1, n))."""
    import json
    from pathlib import Path

    import cupy as cp
    import numpy as np

    fx = json.loads((Path(__file__).parent / "data" / f"{name}.json").read_text())
    inp = {}
    for k, v in fx["inputs"].items():
        if isinstance(v, dict):
            a = np.asarray(v["values"], dtype=v["dtype"])
            a = a.reshape(a.shape[0], 1, a.shape[1]) if a.ndim == 2 else a.reshape(1, -1)
        else:
            a = np.asarray(v, dtype=np.float32)
        inp[k] = cp.asarray(a.astype(dtype) if a.dtype.kind == "f" else a)
    return inp, fx


def _float32_request_is_the_float64_derivative(tlm, adj, inp32, inp64, act_in, act_out, seed):
    """The float32 request's tangent-linear and adjoint are the float64 derivative's, in float32 (relative L2
    within 1e-6 per field), and their float32 dot test passes G2's float32 rule."""
    import cupy as cp
    import numpy as np
    from arwen_global.ad import kernel_dot as kd

    rng = np.random.default_rng(seed)
    dx = {k: cp.asarray((rng.standard_normal(inp32[k].shape) * max(float(cp.mean(cp.abs(inp32[k]))), 1e-4))
                        .astype(np.float32)) for k in act_in if k in inp32}
    dy32 = tlm(inp32, dx)
    dy64 = tlm(inp64, {k: v.astype(cp.float64) for k, v in dx.items()})
    yb = {k: cp.asarray(rng.standard_normal(dy32[k].shape).astype(np.float32)) for k in act_out if k in dy32}
    xb32 = adj(inp32, yb)
    xb64 = adj(inp64, {k: v.astype(cp.float64) for k, v in yb.items()})
    for got, ref in ((dy32, dy64), (xb32, xb64)):
        for k in ref:
            if k not in got or got[k] is None or ref[k] is None:
                continue
            assert got[k].dtype == cp.float32, k
            d = float(cp.linalg.norm(got[k].astype(cp.float64) - ref[k]))
            assert d <= 1e-6 * float(cp.linalg.norm(ref[k])) + 1e-30, (k, d, float(cp.linalg.norm(ref[k])))
    r = kd._check_dot(kd._dot_dict(dy32, yb), kd._dot_dict(dx, xb32), kd.TOL32,
                      max(kd._absdot_dict(dy32, yb), kd._absdot_dict(dx, xb32)), kd.EPS32)
    assert r["pass"], r


def test_ysu_float32_request_carries_its_derivative_in_float64():
    """28 Nov 2026, T127 GDAS 2026-11-08, G2's captured inputs: YSU's float32 tangent-linear was 9.5 % from the float64
    one in G2's dot product (in one column its contribution had the wrong sign and 0.06 % of the float64 one's
    size), and the float32
    tangent-linear and adjoint missed G2's float32 bar on sm_89 (6.6e-5 against a floor of 3.3e-5).  On the columns
    that carried the most of both, a float32 request must now give the float64 derivative."""
    pytest.importorskip("cupy")
    import cupy as cp
    import numpy as np
    from arwen_global.ad.ops import pbl_sfc_gwd_ad as psgad

    inp32, fx = _captured_fixture("ysu_t127_columns", np.float32)
    inp64 = {k: (v.astype(cp.float64) if v.dtype.kind == "f" else v) for k, v in inp32.items()}
    sc = fx["scalars"]
    _float32_request_is_the_float64_derivative(
        lambda d, x: psgad.ysu_column_tlm(d, x, sc), lambda d, y: psgad.ysu_column_adj(d, y, sc),
        inp32, inp64, list(psgad.YSU_ALL_ACTIVE_INPUTS), list(psgad.YSU_FLOAT_OUTPUTS), 302)


def test_morrison_finalize_float32_request_carries_its_derivative_in_float64():
    """28 Nov 2026, T127 GDAS 2026-11-08, G2's captured inputs: Morrison finalize_levels' float32 tangent-linear was
    1.3e-3 from the float64 one in G2's dot product on sm_89 while its float32 adjoint was 7.9e-5 from it, a miss of
    1.4e-3 against a floor of 2.2e-4.  On the cells that carried the most of it, a float32 request must now give the
    float64 derivative."""
    pytest.importorskip("cupy")
    import cupy as cp
    import numpy as np
    from arwen_global.ad.ops import morrison_ad as mad

    inp32, fx = _captured_fixture("morrison_finalize_t127_cells", np.float32)
    inp64 = {k: v.astype(cp.float64) for k, v in inp32.items()}
    kw = fx["kw"]
    act = [k for k in inp32]
    outs = list(mad.morrison_finalize_levels_tlm(inp64, {k: cp.zeros_like(v) for k, v in inp64.items()}, **kw))
    _float32_request_is_the_float64_derivative(
        lambda d, x: mad.morrison_finalize_levels_tlm(d, x, **kw), lambda d, y: mad.morrison_finalize_levels_adj(d, y, **kw),
        inp32, inp64, act, outs, 503)
