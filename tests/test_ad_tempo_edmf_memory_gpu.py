"""The tempo_edmf derivative's card memory at T127: values the later stages do not read wait in host memory, and
the derivative's TEMPO runtime gives its column workspace back after each call. Neither changes a word.

Measured on the T127 start (GDAS 2026-11-08, one latitude band, one recorded physics half): the half's card pool in
the reverse 21.3 GiB resident; the TEMPO stage alone held 5.0 GiB, most of it the runtime's 4 GiB workspace.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def test_inactive_values_wait_in_host_memory_and_come_back_byte_for_byte():
    cp = pytest.importorskip("cupy")
    from arwen_global.ad.autograd import RecordingTape
    from arwen_global.ad.ops import tempo_edmf_step_ad as te

    tape = RecordingTape(grad_fp64=True)
    a = tape.var(cp.arange(1 << 16, dtype=cp.float32) * np.float32(0.37), requires_grad=True, name="a")
    b = a * np.float32(3.0)
    c = b + np.float32(1.0)
    live = {"c": c}
    want_b = b.val.copy()
    te._offload_between_stages(tape, True, live)
    assert b._val_host is not None and c._val_host is None      # b waits in host memory, c stays on the card
    assert cp.array_equal(b.val.view(cp.uint32), want_b.view(cp.uint32))
    tape.backward([c], [cp.ones(c.shape, dtype=cp.float32)])
    assert cp.allclose(a.zero_grad(), 3.0)
    te._offload_between_stages(tape, False, live)                 # off: nothing moves


def test_the_tempo_workspace_given_back_changes_no_word():
    cp = pytest.importorskip("cupy")
    tr = pytest.importorskip("gpuwm.core.tempo_runtime")
    if not hasattr(tr, "rain_snow_limiter"):
        pytest.skip("the installed engine's TEMPO predates gpuwm 3.0.8")
    from arwen_global.ad.ops import tempo_ad as T
    from arwen_global.ad.ops import tempo_edmf_step_ad as te
    from test_ad_tempo_edmf_followups_gpu import _columns

    rt = T.get_default_runtime()
    cfg = T.suite_tempo_config()
    outs = []
    for release in (False, True, True):
        fields, exner = _columns(n=512)
        f = {k: v.reshape(v.shape[0], 1, -1).copy() for k, v in fields.items()}
        f["w"] = cp.zeros_like(f["t"])
        d = rt.step(f, 150.0, cfg, exner=exner.copy())
        if release:
            te._release_tempo_workspace(rt)
            assert rt._work is None
        outs.append((f, d))
    for f, d in outs[1:]:
        for k in f:
            assert cp.array_equal(f[k].view(cp.uint32), outs[0][0][k].view(cp.uint32)), k
        assert cp.array_equal(cp.asarray(d["surface"]["rain_precip"]), cp.asarray(outs[0][1]["surface"]["rain_precip"]))


def test_the_derivative_gives_back_sa_tke_edmfs_workspace(monkeypatch):
    """The derivative's SA-TKE-EDMF call is followed by native_runtime's release of the engine's launch workspace
    (gpuwm 3.0.8 keeps it, sized at a quarter of the card's free memory)."""
    pytest.importorskip("cupy")
    import inspect
    from arwen_global.ad.ops import tempo_edmf_step_ad as te
    src = inspect.getsource(te._satmedmf_gsl_step_ad)
    i_run = src.rindex("_satmedmf.run_device(")
    i_rel = src.index("release_engine_workspace(_satmedmf)")
    assert i_rel > i_run


def test_tempos_words_do_not_depend_on_its_column_batch():
    """The derivative's TempoRuntime takes at most AD_TEMPO_WORK_BYTES of column workspace (the engine's 4 GiB did
    not fit beside the T127 window's forward on a 16 GB card); a batch of 96 columns gives the 4 GiB call's words."""
    cp = pytest.importorskip("cupy")
    tr = pytest.importorskip("gpuwm.core.tempo_runtime")
    if not hasattr(tr, "rain_snow_limiter"):
        pytest.skip("the installed engine's TEMPO predates gpuwm 3.0.8")
    from gpuwm.tempo_assets import ensure_tempo_tables
    from arwen_global.ad.ops import tempo_ad as T
    from test_ad_tempo_edmf_followups_gpu import _columns

    assert T.AD_TEMPO_WORK_BYTES <= 1 << 30
    kw = dict(table_dir=ensure_tempo_tables(), hailaware=False, nz_max=T.TEMPO_NZ_MAX, fmad=True, version="v3.2.5")
    big = tr.TempoRuntime(**kw)
    per_col = big.work_bytes + big.col_bytes
    small = tr.TempoRuntime(**kw, max_work_bytes=96 * per_col)
    assert small.batch == 96 < 512
    cfg = T.suite_tempo_config()
    res = []
    for rt in (big, small):
        fields, exner = _columns(n=512)
        d = rt.step(fields, 150.0, cfg, exner=exner)
        res.append((fields, d))
    for k in res[0][0]:
        assert cp.array_equal(res[0][0][k].view(cp.uint32), res[1][0][k].view(cp.uint32)), k
    for k in res[0][1]["surface"]:
        assert cp.array_equal(cp.asarray(res[0][1]["surface"][k]), cp.asarray(res[1][1]["surface"][k])), k


def test_the_reverses_tempo_recompute_in_column_blocks_gives_the_whole_grids_words(monkeypatch):
    """TEMPO's reverse re-runs the unmodified column kernel; on a short card it runs in blocks of whole tiles (at
    T127 on a 16 GB card the whole grid's 2.75 GB workspace did not fit). Blocks of 96 columns give every word."""
    cp = pytest.importorskip("cupy")
    tr = pytest.importorskip("gpuwm.core.tempo_runtime")
    if not hasattr(tr, "rain_snow_limiter"):
        pytest.skip("the installed engine's TEMPO predates gpuwm 3.0.8")
    from gpuwm.core.tempo_runtime import STATE_FIELDS
    from arwen_global.ad.ops import tempo_ad as T
    from test_ad_tempo_edmf_followups_gpu import _columns

    fields, exner = _columns(n=500)
    nz, _, n = fields["t"].shape
    rt = T.get_default_runtime()
    ctx = T.build_tempo_ctx(dt=150.0, cfg=T.suite_tempo_config(), rt=rt)
    S_in = T.tempo_pack_adapter_live_fwd([fields[k] for k in STATE_FIELDS], exner, None, 150.0, nz, n, 0, n)
    whole = T.tempo_columns_live_fwd(S_in, blob=rt.blob, ctx=ctx, ncol=n, nz=nz, use_ad_kernel=False)
    monkeypatch.setattr(T, "_unmod_chunk_cols", lambda ncol: 96)
    blocks = T.tempo_columns_live_fwd(S_in, blob=rt.blob, ctx=ctx, ncol=n, nz=nz, use_ad_kernel=False)
    assert cp.array_equal(whole[0].view(cp.uint32), blocks[0].view(cp.uint32))
    assert cp.array_equal(whole[1].view(cp.uint64), blocks[1].view(cp.uint64))
    assert cp.array_equal(whole[2].view(cp.uint64), blocks[2].view(cp.uint64))
