"""The tempo_edmf adjoint on a card, on the engine it ships with (gpuwm 3.0.8).

TEMPO: the tangent kernel's forward is the engine's TEMPO call word for word (the closed collection limiters
included), and the reverse is the tangent's transpose: a float64 dot test, the derivative kernels being float64
inside.  The CPU half of these checks is ``test_ad_tempo_edmf_followups.py``.

SAS and NSCV: under ``radiation_convective_cloud = "samf"`` (the suite's setting) the engine's convection writes
its cloud water and cover into two physics planes the radiation reads at its next call; the derivative's
convection step writes them too, so a window that crosses a radiation call records the engine's radiation.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _engine_tempo():
    tr = pytest.importorskip("gpuwm.core.tempo_runtime")
    if not hasattr(tr, "rain_snow_limiter"):
        pytest.skip("the installed engine's TEMPO predates gpuwm 3.0.8 (no closed collection limiters)")
    return tr


def _columns(n: int = 512, nz: int = 40, seed: int = 11):
    """Columns that run TEMPO's collections: a moist tropical-to-polar sounding with cloud water, rain, ice,
    snow and graupel patches, and rain and snow together below freezing (the closed rain-snow limiter's case)."""
    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(seed)
    sig = np.linspace(0.995, 0.08, nz)[:, None] * np.ones((1, n))
    ps = 1.0e5 + 2.0e3 * rng.standard_normal((1, n))
    p = sig * ps
    tsurf = 300.0 - 40.0 * rng.random((1, n))
    t = np.maximum(tsurf * sig ** 0.19, 205.0)
    exner = (p / 1.0e5) ** (287.04 / 1004.0)

    def patch(scale, lo, hi):
        mask = (rng.random((nz, n)) < 0.5) & (np.arange(nz)[:, None] >= lo) & (np.arange(nz)[:, None] <= hi)
        return np.where(mask, scale * rng.random((nz, n)), 0.0)

    qvs = 0.622 * 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65)) / p
    f = {"t": t / exner, "p": p, "dz": 250.0 + 0.0 * p, "w": 0.0 * p,
         "qv": qvs * (0.7 + 0.35 * rng.random((nz, n))),
         "qc": patch(1.5e-3, 0, 25), "qr": patch(2.0e-3, 0, 20), "qi": patch(2.0e-4, 10, 35),
         "qs": patch(2.0e-3, 5, 30), "qg": patch(1.0e-3, 5, 25)}
    f["nr"] = np.where(f["qr"] > 0, 1.0e4 * (0.5 + rng.random((nz, n))), 0.0)
    f["ni"] = np.where(f["qi"] > 0, 1.0e5 * (0.5 + rng.random((nz, n))), 0.0)
    f["nc"] = np.where(f["qc"] > 0, 1.0e8, 0.0)
    f["ng"] = np.where(f["qg"] > 0, 1.0e3 * (0.5 + rng.random((nz, n))), 0.0)
    for k in ("nwfa", "nifa", "qb"):
        f[k] = 0.0 * p
    fields = {k: cp.asarray(v.reshape(nz, 1, n), dtype=cp.float32) for k, v in f.items()}
    return fields, cp.asarray(exner.reshape(nz, 1, n), dtype=cp.float32)


@pytest.mark.gpu
def test_the_tempo_derivatives_primal_is_the_engines_column_and_its_reverse_its_transpose():
    """On the 3.0.8 engine: the tangent kernel's forward is the engine's own TEMPO column (its v3.2.5 source as
    ``tempo_fast`` assembles it, compiled beside the derivative with the same arithmetic) word for word, the
    closed limiter is what it runs, and the reverse is the tangent's transpose (float64 dot test)."""
    cp = pytest.importorskip("cupy")
    _engine_tempo()
    from gpuwm.core.tempo_runtime import STATE_FIELDS
    from arwen_global.ad.ops import tempo_ad as T

    fields, exner = _columns()
    nz, _, n = fields["t"].shape
    rt = T.get_default_runtime()
    cfg = T.suite_tempo_config()
    dt = 150.0
    ctx = T.build_tempo_ctx(dt=dt, cfg=cfg, rt=rt)
    assert int(ctx["rain_snow_closed_flag"][0]) == 1
    f17 = [fields[k].reshape(nz, 1, n) for k in STATE_FIELDS]
    S_in = T.tempo_pack_adapter_live_fwd(f17, exner, None, dt, nz, n, 0, n)
    S_tl, sfc_tl, cd_tl = T.tempo_columns_live_fwd(S_in, blob=rt.blob, ctx=ctx, ncol=n, nz=nz, use_ad_kernel=True)
    S_un, sfc_un, cd_un = T.tempo_columns_live_fwd(S_in, blob=rt.blob, ctx=ctx, ncol=n, nz=nz, use_ad_kernel=False)
    assert int(cp.count_nonzero(S_tl.view(cp.uint32) != S_un.view(cp.uint32))) == 0
    assert cp.array_equal(sfc_tl, sfc_un) and cp.array_equal(cd_tl, cd_un)
    # the columns run the closed limiter's case: rain and snow together below freezing, changed by the call
    assert int(cp.count_nonzero(S_un.view(cp.uint32) != T.coltile_as_f32_4d(S_in, n).view(cp.uint32))) > 0
    rng = np.random.default_rng(3)
    act = ("t", "p", "dz", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "nc", "ng")
    dx = {k: cp.asarray(rng.standard_normal(fields[k].shape) * (float(cp.abs(fields[k]).mean()) * 1e-2 + 1e-8),
                        dtype=cp.float32) for k in act}
    dex = cp.asarray(rng.standard_normal(exner.shape) * 1e-3, dtype=cp.float32)
    tl_st, tl_sfc, tl_col = T.tempo_step_tlm(fields, exner, dx, dex, dt, rt=rt, ctx=ctx)
    dy = {k: cp.asarray(rng.standard_normal(v.shape), dtype=cp.float32) for k, v in tl_st.items()}
    dys = {k: cp.asarray(rng.standard_normal(v.shape)) for k, v in tl_sfc.items()}
    dyc = {k: cp.asarray(rng.standard_normal(v.shape)) for k, v in tl_col.items()}
    ad = T.tempo_step_adj(fields, exner, dy, dys, dyc, dt, rt=rt, ctx=ctx)
    dot = lambda a, b: float(cp.sum(a.astype(cp.float64) * b.astype(cp.float64)))
    lhs = (sum(dot(tl_st[k], dy[k]) for k in dy) + sum(dot(tl_sfc[k], dys[k]) for k in dys)
           + sum(dot(tl_col[k], dyc[k]) for k in dyc))
    rhs = sum(dot(dx[k], ad[k]) for k in act) + dot(dex, ad["exner"])
    assert abs(lhs - rhs) <= 1e-10 * max(abs(lhs), abs(rhs)), (lhs, rhs)


def test_the_derivative_modules_reach_nvrtc_with_the_arithmetic_they_need(monkeypatch):
    """A default (fast-numerics) process drops a module's ``--fmad=false`` at the engine's compile boundary unless
    the module carries ``-DGPUWM_AD_NO_CONTRACTION=1``; ``cp.RawModule`` appends ``-ftz=true`` after any option.
    TEMPO's tangent and reverse (two modules of different code) must not contract, or they linearise about
    different primals (TEMPO's dot test missed at 9.0e-4 on a T42 start); Noah-MP and NSCV must keep subnormals,
    as the engine's units do, or the recorded primal is not the engine's (Noah-MP's bare-soil flux was 27 bytes
    off at T127). Read here: the options each family's modules are compiled with, and what the engine's fast
    boundary leaves of them."""
    cp = pytest.importorskip("cupy")
    _engine_tempo()
    from gpuwm import numerics

    from arwen_global.ad.ops import _tempo_edmf_compile as comp
    from arwen_global.ad.ops import noahmp_ad, sas_nscv_ad, tempo_ad

    raw, direct = [], []
    real_raw, real_direct = comp.cp.RawModule, comp._compile_keeping_subnormals

    def spy_raw(*a, **k):
        raw.append(tuple(k.get("options", ())))
        return real_raw(*a, **k)

    def spy_direct(stem, source, options, subdir, inc_dirs):
        direct.append(tuple(options))
        return real_direct(stem, source, options, subdir, inc_dirs)

    monkeypatch.setattr(comp.cp, "RawModule", spy_raw)
    monkeypatch.setattr(comp, "_compile_keeping_subnormals", spy_direct)

    tempo_ad._CACHE.pop("mods", None)
    tempo_ad._get_modules()
    assert len(raw) == 3 and not direct, (raw, direct)
    for opts in raw:
        assert comp.AD_NO_CONTRACTION in opts and "--fmad=false" in numerics.effective_options(opts), opts
    raw.clear()
    noahmp_ad._build_bareflux_mod.cache_clear()
    noahmp_ad._build_bareflux_mod("tl")
    sas_nscv_ad._nscv_ad_module.cache_clear()
    sas_nscv_ad._nscv_ad_module()
    assert not raw and len(direct) == 2, (raw, direct)
    for opts in direct:
        assert opts.count("--ftz=false") == 1 and not any(o.startswith("-ftz") for o in opts), opts
        assert "--fmad=false" in numerics.effective_options(opts), opts


def test_the_suites_float64_dot_tests_take_the_packages_float64_rule():
    """The suite's float64 dot tests are judged as the default suite's (kernel_dot): 1e-12, raised only to the
    dot products' own rounding floor on the same directions; a miss above the floor still fails."""
    cp = pytest.importorskip("cupy")
    from arwen_global.ad.ops import tempo_edmf_dot as d

    big = cp.asarray([1.0e8, -1.0e8, 1.0], dtype=cp.float64)
    one = cp.ones(3, dtype=cp.float64)
    # sum |terms| 2e8 against a dot product of about 1: the floor is eps64 x 2e8 = 4.4e-8
    near = d._check_dot64({"a": big}, {"a": one}, {"x": big + cp.asarray([0.0, 0.0, 1.0e-9])}, {"x": one})
    assert near["pass"] and near["tol"] > 1e-12, near
    far = d._check_dot64({"a": big}, {"a": one}, {"x": big + cp.asarray([0.0, 0.0, 1.0e-3])}, {"x": one})
    assert not far["pass"], far
    plain = d._check_dot64({"a": one}, {"a": one}, {"x": one * (1.0 + 1e-11)}, {"x": one})
    assert not plain["pass"] and plain["tol"] == 1e-12, plain


def test_the_sas_derivative_builds_from_the_installed_engines_gfs_sas():
    """gpuwm 3.0.8's gfs_sas.cu spells its kind_phys type ``sas_real``; the derivative's sections of that file
    did not compile (56 NVRTC errors), so the suite's reverse stopped at SAS."""
    pytest.importorskip("cupy")
    _engine_tempo()
    from arwen_global.ad.ops import sas_nscv_ad

    sas_nscv_ad._sas_ad_module.cache_clear()
    mod = sas_nscv_ad._sas_ad_module()
    for name in ("sas_prepare_fields", "sas_column", "sas_finish"):
        assert mod.get_function(f"{name}_tl") is not None and mod.get_function(f"{name}_ad") is not None


def test_the_derivatives_convection_writes_the_convective_cloud_planes_the_engines_radiation_reads(monkeypatch):
    """Under radiation_convective_cloud = "samf" the engine's deep convection replaces the two planes with its
    cloud (native_runtime._cumulus_result) and the shallow convection adds its water and joins its cover; the
    derivative's convection step does the same with the clouds its own engine calls return, so a window that
    crosses a radiation call hands the radiation the engine's planes.  The schemes are stood in for here (their
    clouds are random); the next test checks the derivative's calls return the engine's clouds."""
    cp = pytest.importorskip("cupy")
    from types import SimpleNamespace

    from arwen_global.ad.autograd import RecordingTape, Var
    from arwen_global.ad.ops import sas_nscv_ad as conv
    from arwen_global.ad.ops import tempo_edmf_step_ad as te
    from arwen_global.physics.native_runtime import CONVECTIVE_RAIN_ACCUMULATOR

    nz, ny, nx = 6, 3, 4
    rng = cp.random.default_rng(5)
    deep = {"cnvw": rng.random((nz, ny, nx), dtype=cp.float32) * 1e-3,
            "cnvc": rng.random((nz, ny, nx), dtype=cp.float32) * 0.5}
    shallow = {"cnvw": rng.random((nz, ny, nx), dtype=cp.float32) * 1e-3,
               "cnvc": rng.random((nz, ny, nx), dtype=cp.float32) * 0.5}
    asked = {}

    def fake_sas(inputs, sc):
        asked["sas"] = bool(sc.get("convective_cloud"))
        out = {k: cp.zeros((nz, ny, nx), dtype=cp.float32) for k in ("rthcuten", "rqvcuten", "rqccuten", "rqicuten")}
        out.update({k: cp.zeros((ny, nx), dtype=cp.float32) for k in ("raincv", "hbot", "htop")})
        if sc.get("convective_cloud"):
            out.update({k: v.copy() for k, v in deep.items()})
        return out

    def fake_nscv(inputs, sc):
        asked["nscv"] = bool(sc.get("convective_cloud"))
        out = {k: cp.zeros((nz, ny, nx), dtype=cp.float32)
               for k in ("rthshten", "rqvshten", "rqcshten", "rqishten", "rushten", "rvshten")}
        if sc.get("convective_cloud"):
            out.update({k: v.copy() for k, v in shallow.items()})
        return out

    monkeypatch.setattr(conv, "sas_chain_fwd", fake_sas)
    monkeypatch.setattr(conv, "nscv_fwd", fake_nscv)
    tape = RecordingTape(grad_fp64=True)

    def lev(v):
        return Var(cp.full((nz, ny, nx), v, dtype=cp.float32))

    def plane(v):
        return Var(cp.full((ny, nx), v, dtype=cp.float32))

    p_half = cp.linspace(1.0e5, 2.0e4, nz + 1, dtype=cp.float32)[:, None, None] * cp.ones((1, ny, nx), cp.float32)
    batch = {"u": lev(5.0), "v": lev(-3.0), "temperature": lev(280.0), "theta": lev(290.0), "exner": lev(0.96),
             "qv": lev(5e-3), "qc": lev(1e-5), "qi": lev(0.0), "qr": lev(0.0), "qs": lev(0.0), "qg": lev(0.0),
             "p_full": Var(np.float32(0.5) * (p_half[:-1] + p_half[1:])), "p_half": Var(p_half),
             "dp": Var(p_half[:-1] - p_half[1:]), "virtual_temperature": lev(281.0),
             "omega_half": Var(cp.zeros((nz + 1, ny, nx), dtype=cp.float32))}
    old_w = rng.random((nz, ny, nx), dtype=cp.float32)
    old_c = rng.random((nz, ny, nx), dtype=cp.float32)

    def run(option):
        phys = {"pblh": plane(800.0), "sas_hbot": plane(0.0), "sas_htop": plane(0.0), "hfx": plane(50.0),
                "qfx": plane(1e-5), CONVECTIVE_RAIN_ACCUMULATOR: plane(0.0), "land_rainbl": plane(0.0),
                "cnv_cloud_water": Var(old_w.copy()), "cnv_cloud_cover": Var(old_c.copy())}
        sfc = {"water_kg_m2": Var(cp.full((ny, nx), 500.0, dtype=cp.float32))}
        runtime = SimpleNamespace(options=SimpleNamespace(sas_pgcon=0.55, sas_shalconv=0, shallow_cumulus="nscv",
                                                          radiation_convective_cloud=option))
        te._gfs_sas_nscv_step_ad(tape, runtime, dict(batch), Var(np.float32(1.0) - batch["qv"].val), sfc, phys,
                                 lev(400.0), cp.ones((ny, nx), dtype=cp.float32), 300.0,
                                 SimpleNamespace(mp_physics=28))
        return phys

    phys = run("samf")
    assert asked == {"sas": True, "nscv": True}
    f1 = np.float32(1.0)
    want_w = deep["cnvw"] + shallow["cnvw"]
    want_c = f1 - (f1 - deep["cnvc"]) * (f1 - shallow["cnvc"])
    assert cp.array_equal(phys["cnv_cloud_water"].val.view(cp.uint32), want_w.view(cp.uint32))
    assert cp.array_equal(phys["cnv_cloud_cover"].val.view(cp.uint32), want_c.view(cp.uint32))
    # without the option the planes are not touched, and the schemes are not asked for a cloud
    phys = run("none")
    assert asked == {"sas": False, "nscv": False}
    assert cp.array_equal(phys["cnv_cloud_water"].val, old_w) and cp.array_equal(phys["cnv_cloud_cover"].val, old_c)


def _unstable_columns(n: int = 256, nz: int = 40, seed: int = 21):
    """Conditionally unstable, moist tropical columns (a warm, nearly saturated boundary layer under 6.5 K/km)."""
    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(seed)
    p8w = np.linspace(1.0e5, 1.0e4, nz + 1)[:, None] * (1.0 + 0.01 * rng.standard_normal((1, n)))
    p = 0.5 * (p8w[:-1] + p8w[1:])
    z = 29.3 * 300.0 * np.log(1.0e5 / p)
    t = np.maximum(303.0 + 2.0 * rng.standard_normal((1, n)) - 6.5e-3 * z, 200.0)
    qvs = 0.622 * 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65)) / p
    qv = qvs * np.where(z < 1500.0, 0.95, 0.6)
    pi = (p / 1.0e5) ** (287.04 / 1004.0)
    rho = p / (287.04 * t * (1.0 + 0.61 * qv))
    dz = np.diff(29.3 * 300.0 * np.log(1.0e5 / p8w), axis=0)
    lev = {"t": t, "qv": qv, "qc": 0.0 * t, "qi": 0.0 * t, "u": 5.0 + 0.0 * t, "v": 0.0 * t, "p": p, "pi": pi,
           "rho": rho, "dz": dz}
    out = {k: cp.asarray(v.reshape(nz, 1, n), dtype=cp.float32) for k, v in lev.items()}
    out["w"] = cp.full((nz + 1, 1, n), 0.05, dtype=cp.float32)
    out["p8w"] = cp.asarray(p8w.reshape(nz + 1, 1, n), dtype=cp.float32)
    return out


def test_the_derivatives_deep_and_shallow_convection_return_the_engines_convective_cloud():
    cp = pytest.importorskip("cupy")
    sas = pytest.importorskip("gpuwm.core.sas")
    nscv = pytest.importorskip("gpuwm.core.shcu_nscv")
    import inspect

    if "convective_cloud" not in inspect.signature(sas.run_columns).parameters:
        pytest.skip("the installed engine's SAS predates gpuwm 3.0.8 (no convective cloud)")
    from arwen_global.ad.ops import sas_nscv_ad as conv

    col = _unstable_columns()
    nz, _, n = col["t"].shape
    xland = cp.ones((1, n), dtype=cp.float32)
    inputs = {**col, "xland": xland, "hpbl": cp.full((1, n), 1000.0, dtype=cp.float32),
              "kpbl": cp.full((1, n), 8, dtype=cp.int32), "hbot": cp.zeros((1, n), dtype=cp.float32),
              "htop": cp.zeros((1, n), dtype=cp.float32)}
    got = conv.sas_chain_fwd(inputs, {"dt": 300.0, "pgcon": 0.55, "shalconv": 0, "mp_physics": 28,
                                      "convective_cloud": True})

    def lv(k, rows=nz):
        return cp.ascontiguousarray(col[k].reshape(rows, n))

    want, _ = sas.run_columns(t3d=lv("t"), qv=lv("qv"), qc=lv("qc"), qi=lv("qi"), u=lv("u"), v=lv("v"),
                              w=lv("w", nz + 1), pcps=lv("p"), pi=lv("pi"), rho=lv("rho"), dz8w=lv("dz"),
                              p8w=lv("p8w", nz + 1), xland=xland.reshape(n), dt=300.0, stepcu=1, pgcon=0.55,
                              has_qc=True, has_qi=True, shalconv=0, convective_cloud=True)
    assert int(cp.count_nonzero(want["cnvc"])) > 0, "the columns must convect deep for the check to mean anything"
    for k in ("cnvw", "cnvc", "rthcuten", "rqvcuten"):
        assert cp.array_equal(got[k].reshape(nz, n).view(cp.uint32), want[k].view(cp.uint32)), k
    shin = {k: col[k] for k in ("t", "qv", "qc", "qi", "p", "p8w", "pi", "rho", "u", "v", "w")}
    shin.update({"dz8w": col["dz"], "raincv": cp.zeros((1, n), dtype=cp.float32), "xland": xland,
                 "hpbl": cp.full((1, n), 1000.0, dtype=cp.float32), "hfx": cp.full((1, n), 150.0, dtype=cp.float32),
                 "qfx": cp.full((1, n), 1.0e-4, dtype=cp.float32), "hbot": cp.zeros((1, n), dtype=cp.float32),
                 "htop": cp.zeros((1, n), dtype=cp.float32)})
    got_sh = conv.nscv_fwd(shin, {"dt": 300.0, "mp_physics": 28, "pgcon": 0.55, "convective_cloud": True})
    want_sh = nscv.launch_shcu_nscv(**{k: (v.copy() if k in ("hbot", "htop") else v) for k, v in shin.items()},
                                    dt=300.0, mp_physics=28, pgcon=0.55, f_qc=True, f_qi=True,
                                    convective_cloud=True)
    for k in ("cnvw", "cnvc", "rthshten"):
        assert cp.array_equal(cp.asarray(got_sh[k]).view(cp.uint32), cp.asarray(want_sh[k]).view(cp.uint32)), k


def test_the_sas_derivative_captures_tiles_of_bounded_width(monkeypatch):
    """gpuwm 3.0.8 raised the engine's SAS tile from 16,384 to 65,536 columns; the derivative's capture keeps each
    tile's inputs and workspace for the reverse, so it tiles at most AD_SAS_TILE_COLUMNS (at T127 the suite's
    reverse otherwise needed more than 29 GB at SAS). Every word is the engine's whatever the width."""
    cp = pytest.importorskip("cupy")
    sas = pytest.importorskip("gpuwm.core.sas")
    from arwen_global.ad.ops import sas_nscv_ad as conv

    monkeypatch.setattr(sas, "SAS_TILE_COLUMNS", 65536)
    col = _unstable_columns(n=40000)
    nz, _, n = col["t"].shape
    inputs = {**col, "xland": cp.ones((1, n), dtype=cp.float32)}
    sc = {"dt": 300.0, "pgcon": 0.55, "shalconv": 0, "mp_physics": 28}
    res, tiles = conv._capture_sas_tiles(inputs, sc)
    width = conv._ad_sas_tile_columns()
    assert width in (conv.AD_SAS_TILE_COLUMNS, conv.SMALL_CARD_SAS_TILE_COLUMNS)
    assert len(tiles) == -(-n // width) and max(c1 - c0 for _, _, c0, c1 in tiles) <= width <= 16384
    whole, _ = sas.run_columns(
        **{a: cp.ascontiguousarray(col[b].reshape(-1, n)) for a, b in (("t3d", "t"), ("qv", "qv"), ("qc", "qc"),
           ("qi", "qi"), ("u", "u"), ("v", "v"), ("w", "w"), ("pcps", "p"), ("pi", "pi"), ("rho", "rho"),
           ("dz8w", "dz"), ("p8w", "p8w"))},
        xland=cp.ones(n, dtype=cp.float32), dt=300.0, stepcu=1, pgcon=0.55, has_qc=True, has_qi=True, shalconv=0)
    for k in ("rthcuten", "rqvcuten", "raincv"):
        assert cp.array_equal(res[k].reshape(whole[k].shape).view(cp.uint32), whole[k].view(cp.uint32)), k


@pytest.mark.gpu
def test_the_tempo_reverse_fits_its_tapes_to_the_cards_free_memory(monkeypatch):
    """TEMPO's reverse batches its per-thread tapes to at most half the card's free memory (a fixed 6 GiB ran the
    suite's T127 reverse out of a 32 GB card at one latitude band); the gradient is the same word for word."""
    cp = pytest.importorskip("cupy")
    _engine_tempo()
    from arwen_global.ad.ops import tempo_ad as T

    fields, exner = _columns(n=1024)
    rt = T.get_default_runtime()
    dt = 150.0
    ctx = T.build_tempo_ctx(dt=dt, cfg=T.suite_tempo_config(), rt=rt)
    rng = np.random.default_rng(5)
    tl_st, tl_sfc, tl_col = T.tempo_step_tlm(fields, exner, {"t": cp.zeros_like(fields["t"])}, cp.zeros_like(exner),
                                             dt, rt=rt, ctx=ctx)
    dy = {k: cp.asarray(rng.standard_normal(v.shape), dtype=cp.float32) for k, v in tl_st.items()}
    dys = {k: cp.asarray(rng.standard_normal(v.shape)) for k, v in tl_sfc.items()}
    dyc = {k: cp.asarray(rng.standard_normal(v.shape)) for k, v in tl_col.items()}
    whole = T.tempo_step_adj(fields, exner, dy, dys, dyc, dt, rt=rt, ctx=ctx)
    batch_whole = T.LAST_TEMPO_STATS["batch_ad"]
    # a card with little free memory: about 300 columns of tape
    per_col = T._CACHE["sizes"]["ad_work"] + T._CACHE["sizes"]["ad_col"] + T.DEFAULT_MAX_NODES * (
        T._CACHE["sizes"]["ad_node"] + 8)
    monkeypatch.setattr(T, "_card_free_bytes", lambda: 600 * per_col)
    small = T.tempo_step_adj(fields, exner, dy, dys, dyc, dt, rt=rt, ctx=ctx)
    assert T.LAST_TEMPO_STATS["batch_ad"] <= 320 < batch_whole
    for k in whole:
        assert cp.array_equal(cp.asarray(whole[k]).view(cp.uint64 if whole[k].dtype == cp.float64 else cp.uint32),
                              cp.asarray(small[k]).view(cp.uint64 if small[k].dtype == cp.float64 else cp.uint32)), k



def test_a_small_card_captures_sas_in_narrower_tiles(monkeypatch):
    """Below 20 GiB of card (or of the memory pool's limit) the SAS capture tiles 4,096 columns (at T127 on a 16 GB
    card the reverse of a 16,384-column tile did not fit); every word is still the whole-width engine call's."""
    cp = pytest.importorskip("cupy")
    sas = pytest.importorskip("gpuwm.core.sas")
    from arwen_global.ad.ops import sas_nscv_ad as conv

    real = cp.cuda.runtime.memGetInfo
    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (real()[0], 16 * 2 ** 30))
    assert conv._ad_sas_tile_columns() == conv.SMALL_CARD_SAS_TILE_COLUMNS
    col = _unstable_columns(n=10000)
    nz, _, n = col["t"].shape
    inputs = {**col, "xland": cp.ones((1, n), dtype=cp.float32)}
    res, tiles = conv._capture_sas_tiles(inputs, {"dt": 300.0, "pgcon": 0.55, "shalconv": 0, "mp_physics": 28})
    assert len(tiles) == 3
    whole, _ = sas.run_columns(
        **{a: cp.ascontiguousarray(col[b].reshape(-1, n)) for a, b in (("t3d", "t"), ("qv", "qv"), ("qc", "qc"),
           ("qi", "qi"), ("u", "u"), ("v", "v"), ("w", "w"), ("pcps", "p"), ("pi", "pi"), ("rho", "rho"),
           ("dz8w", "dz"), ("p8w", "p8w"))},
        xland=cp.ones(n, dtype=cp.float32), dt=300.0, stepcu=1, pgcon=0.55, has_qc=True, has_qi=True, shalconv=0)
    for k in ("rthcuten", "rqvcuten", "raincv"):
        assert cp.array_equal(res[k].reshape(whole[k].shape).view(cp.uint32), whole[k].view(cp.uint32)), k
