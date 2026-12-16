"""The experimental physics build (ARWEN_GLOBAL_TURBO_PHYSICS) against the
default build, kernel by kernel, on real or realistic columns.

The part compiles the carried physics kernels with their
``#ifdef ARWEN_GLOBAL_TURBO_PHYSICS`` branches: the hardware float32
transcendentals in place of the glibc-exact ones (Grell-Freitas and new
Tiedtke), the surface layer's log ratio, Noah's energy residuals and the
McICA cloud generator in binary32, and the RTE g-point fold by warp shuffle.
Each changes rounding, not physics, so each is held to the default build
within a stated tolerance; the default build itself is pinned elsewhere.

THE BREAKAGE THESE PREVENT.  A turbo branch that computes something other
than its default twin (a wrong operand, a dropped term, a fold that loses a
warp's sum) would pass a compile test and move a forecast by far more than
rounding; these catch it at the kernel, where the cause is named.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gpuwm.local_gpu import NO_LOCAL_GPU_ENV, no_local_gpu

from arwen_global import turbo

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def cupy():
    module = pytest.importorskip("cupy")
    if no_local_gpu():
        pytest.skip(f"{NO_LOCAL_GPU_ENV} is set: no device")
    try:
        module.zeros(1)
    except Exception as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"no usable CUDA device: {exc}")
    return module


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    # The reference is every part's earlier path (the four default parts at
    # 0); a test turns its part on with 1.
    monkeypatch.delenv(turbo.UMBRELLA, raising=False)
    for variable, _what in turbo.PARTS.values():
        monkeypatch.setenv(variable, "0")
    monkeypatch.setattr(turbo, "_EARLIER_PATH", False)


def _both(monkeypatch, run):
    """``(earlier, turbo)``: ``run()`` with the physics part at 0, then at 1."""
    default = run()
    monkeypatch.setenv("ARWEN_GLOBAL_TURBO_PHYSICS", "1")
    try:
        fast = run()
    finally:
        monkeypatch.setenv("ARWEN_GLOBAL_TURBO_PHYSICS", "0")
    return default, fast


# ---------------------------------------------------------------------------
# The glibc-exact float32 transcendentals (gf.cu, ntiedtke.cu) against the
# hardware ones the part puts in their place.

_TRANSCENDENTALS = r"""
extern "C" __global__ void probe(const float* x, const float* y, float* out, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[0 * n + i] = gfk_exp(x[i] * 0.05f);
    out[1 * n + i] = gfk_log(fabsf(x[i]) * 1.0e3f + 1.0e-30f);
    out[2 * n + i] = gfk_pow(fabsf(x[i]) * 0.5f + 1.0e-3f, y[i]);
    out[3 * n + i] = gfk_expm1(x[i] * 0.01f);
    out[4 * n + i] = gfk_exp2(x[i] * 0.05f);
}
"""


def _transcendentals(cupy, options):
    from arwen_global.core.kernels import _KDIR

    source = (_KDIR / "glibc_flt32.cuh").read_text(encoding="utf-8") + _TRANSCENDENTALS
    module = cupy.RawModule(code=source, options=("-std=c++17", *options))
    rng = np.random.default_rng(3)
    n = 1 << 20
    # x spans what Grell-Freitas and new Tiedtke hand these routines: the
    # exponents of saturation pressure, entrainment and closure (|arg| < 80),
    # pressure and mixing-ratio logarithms, the closure powers.
    x = cupy.asarray(rng.uniform(-1600.0, 1600.0, n).astype(np.float32))
    y = cupy.asarray(rng.uniform(-3.0, 3.0, n).astype(np.float32))
    out = cupy.empty((5, n), dtype=cupy.float32)
    module.get_function("probe")(((n + 255) // 256,), (256,), (x, y, out, np.int32(n)))
    return cupy.asnumpy(out)


def _ulps(a, b):
    """Distance in float32 units in the last place, finite pairs only."""
    a = a.astype(np.float32).view(np.int32).astype(np.int64)
    b = b.astype(np.float32).view(np.int32).astype(np.int64)
    a = np.where(a < 0, np.int64(-(2**31)) - a, a)
    b = np.where(b < 0, np.int64(-(2**31)) - b, b)
    return np.abs(a - b)


def test_the_hardware_transcendentals_are_the_glibc_ones_within_a_few_ulps(cupy):
    exact = _transcendentals(cupy, ())
    native = _transcendentals(cupy, ("-DARWEN_GLOBAL_TURBO_PHYSICS=1",))
    names = ("exp", "log", "pow", "expm1", "exp2")
    for index, name in enumerate(names):
        a, b = native[index], exact[index]
        finite = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 1.0e-37)
        assert np.array_equal(np.isfinite(a), np.isfinite(b)), name
        assert finite.sum() > 0.9 * a.size, name
        worst = int(_ulps(a[finite], b[finite]).max())
        assert worst <= 4, (name, worst)


# ---------------------------------------------------------------------------
# The surface layer on the T127 real start's columns.

def _sfclay_inputs(cupy):
    """The sixteen captured columns of the T127 GDAS start (tests/data/
    ysu_t127_columns.json), each under thirteen skin temperatures from 6 K
    below to 6 K above its lowest level and two boundary-layer depths: the
    stable, neutral and convective regimes on real winds, moisture,
    pressures, layer depths and roughness."""
    fx = json.loads((DATA / "ysu_t127_columns.json").read_text(encoding="utf-8"))
    raw = {}
    for key, value in fx["inputs"].items():
        array = np.asarray(value["values"] if isinstance(value, dict) else value, dtype=np.float64)
        raw[key] = array[0] if array.ndim == 2 else array
    offsets = np.linspace(-6.0, 6.0, 13)
    depths = np.array([300.0, 1500.0])
    ncol = raw["u"].size

    def tile(value):
        return np.broadcast_to(np.asarray(value, dtype=np.float64)[:, None, None],
                               (ncol, offsets.size, depths.size)).reshape(1, -1)

    t = raw["theta"] * raw["exner"]
    inputs = {
        "u": tile(raw["u"]), "v": tile(raw["v"]), "t": tile(t), "qv": tile(raw["qv"]),
        "p": tile(raw["p"]), "dz8w": tile(raw["dz"]), "psfc": tile(raw["psfc"]),
        "znt": tile(raw["znt"]), "xland": tile(np.where(raw["xland"] >= 1.5, 2.0, 1.0)),
        "mavail": tile(np.where(raw["xland"] >= 1.5, 1.0, 0.3)),
        "ust": tile(raw["ust"]),
    }
    inputs["tsk"] = (np.broadcast_to(t[:, None, None] + offsets[None, :, None],
                                     (ncol, offsets.size, depths.size)).reshape(1, -1))
    inputs["pblh"] = np.broadcast_to(depths[None, None, :],
                                     (ncol, offsets.size, depths.size)).reshape(1, -1)
    return {k: cupy.asarray(np.ascontiguousarray(v, dtype=np.float32)) for k, v in inputs.items()}


@pytest.mark.parametrize("option", [1, 91])
def test_the_turbo_surface_layer_is_the_default_on_real_columns(cupy, monkeypatch, option):
    from arwen_global.core import sfclay

    inputs = _sfclay_inputs(cupy)

    def run():
        out = sfclay.sfclay(
            inputs["u"], inputs["v"], inputs["t"], inputs["qv"], inputs["p"],
            inputs["dz8w"], inputs["psfc"], inputs["tsk"], inputs["znt"],
            inputs["pblh"], inputs["mavail"], inputs["xland"],
            option=option, ust=inputs["ust"], dx=100000.0)
        return {name: cupy.asnumpy(getattr(out, name)).astype(np.float64)
                for name in ("ust", "hfx", "qfx", "lh", "psim", "psih", "u10", "v10",
                             "t2", "q2", "chs", "chs2", "cqs2", "br", "gz1oz0", "regime")}

    default, fast = _both(monkeypatch, run)
    # The regime each column lands in is the default's.
    np.testing.assert_array_equal(fast["regime"], default["regime"])
    for name in default:
        if name == "regime":
            continue
        a, b = fast[name], default[name]
        assert np.all(np.isfinite(a)), name
        scale = max(float(np.max(np.abs(b))), 1.0e-30)
        # The log ratio in binary32 against binary64: a relative 1e-6 in
        # gz1oz0, carried through the stability functions.
        assert float(np.max(np.abs(a - b))) <= 2.0e-5 * scale, (name, float(np.max(np.abs(a - b))), scale)


# ---------------------------------------------------------------------------
# Noah on tropical land in the afternoon, an hour of five-minute calls.

DZS = (0.1, 0.3, 0.6, 1.0)
SIGMA = 5.67e-8


def _warm_columns(noah, params):
    """Afternoon columns over forest, grass, cropland and mosaic, on four
    soils, wet and dry, under a moderate and a strong sun: the land the
    tropical afternoon heats, where the skin temperature is set by the
    energy balance the part's residual reads."""
    columns = []
    for vegtyp in (2, 10, 12, 14):
        for soiltyp in (3, 6, 8, 12):
            row = params.soil[soiltyp - 1]
            smcmax = row[noah.SOIL_COLS.index("smcmax")]
            for wet in (0.35, 0.8):
                for swdown in (450.0, 950.0):
                    sfctmp, sfcprs, dz8w1 = 302.0, 95000.0, 40.0
                    psfc = sfcprs * (1.0 + 9.81 * 0.5 * dz8w1 / (287.0 * sfctmp))
                    es = 611.2 * np.exp(17.67 * (sfctmp - 273.15) / (sfctmp - 29.65))
                    qgh = 0.622 * es / (sfcprs - 0.378 * es)
                    tslb = np.array([304.0, 301.0, 299.0, 298.0])
                    smc = np.full(4, wet * smcmax)
                    columns.append(dict(
                        psfc=psfc, sfcprs=sfcprs, sfctmp=sfctmp,
                        qv1=0.7 * qgh, qgh=qgh, dz8w1=dz8w1,
                        glw=0.85 * SIGMA * sfctmp ** 4, swdown=swdown,
                        rainbl=0.0, sr=0.0, chs=0.02, cqs2=0.01, chs2=0.01, rib=-0.2,
                        ivgtyp=vegtyp, isltyp=soiltyp, vegfra=80.0, shdmin=10.0,
                        shdmax=95.0, tmn=298.0, xland=1.0, xice=0.0, snoalb=0.6,
                        embck=0.95, tsk=306.0, canwat=0.1, snow=0.0, snowh=0.0,
                        snowc=0.0,
                        smois=np.asarray(smc, np.float64),
                        tslb=np.asarray(tslb, np.float64),
                        sh2o=np.asarray(smc, np.float64),
                        albedo=0.15, albbck=0.15, emiss=0.97, z0=0.5, znt=0.5,
                        snotime=0.0, lai=4.0, sfcrunoff=0.0, udrunoff=0.0, acsnow=0.0,
                        acsnom=0.0, snopcx=0.0, potevp=0.0, hfx=0.0, qfx=0.0, lh=0.0,
                        grdflx=0.0, qsfc=0.0))
    return columns


def _noah_hour(cupy, noah, params, columns):
    n = len(columns)

    def plane(name):
        return cupy.asarray(np.array([[float(col.get(name, 0.0)) for col in columns]], np.float32))

    dev = {name: plane(name) for name in noah._F2D}
    for name in noah._F3D:
        if name == "smcrel":
            dev[name] = cupy.zeros((4, 1, n), cupy.float32)
        else:
            dev[name] = cupy.asarray(
                np.stack([np.asarray(col[name], np.float32) for col in columns], axis=1)[:, None, :])
    dev["ivgtyp"] = cupy.asarray(np.array([[col["ivgtyp"] for col in columns]], np.int32))
    dev["isltyp"] = cupy.asarray(np.array([[col["isltyp"] for col in columns]], np.int32))
    dev["ebal"] = cupy.zeros((1, n), cupy.int32)
    for k in range(1, 13):
        noah.launch_noah(dev, params, 300.0, DZS, itimestep=k + 1)
    return {name: cupy.asnumpy(value).astype(np.float64) for name, value in dev.items()}


def test_the_turbo_land_surface_is_the_default_over_tropical_land(cupy, monkeypatch):
    from arwen_global.core import noah

    params = noah.pack_params(noah.load_tables())
    columns = _warm_columns(noah, params)
    default, fast = _both(monkeypatch, lambda: _noah_hour(cupy, noah, params, columns))
    assert float(np.min(default["tsk"])) > 300.0       # the afternoon heated them
    # The part moves only Noah's energy-balance residuals (binary32 in place
    # of binary64); the hour's prognostics and fluxes stay the default's to
    # float32 rounding carried through twelve calls.  (Under --use_fast_math
    # the same hour ended 8.6 K warmer in the skin with 276 W/m2 less latent
    # heat, which is why the part does not use it.)
    for name in default:
        a, b = fast[name], default[name]
        assert np.all(np.isfinite(a) == np.isfinite(b)), name
        scale = max(float(np.max(np.abs(b))), 1.0)
        # The residuals are near-zero sums of fluxes of hundreds of W/m2:
        # their float32 rounding is absolute, a few hundredths of a W/m2.
        limit = 5.0e-2 if name in ("noahres", "reslin") else 1.0e-5 * scale
        assert float(np.max(np.abs(a - b))) <= limit, (name, float(np.max(np.abs(a - b))), scale)


# ---------------------------------------------------------------------------
# One radiation firing (McICA in binary32, the RTE fold by warp shuffle).

def test_the_turbo_radiation_is_the_default_and_its_fold_is_reached(cupy, monkeypatch):
    """At a 1,000-column chunk the RTE g-point tile is 32 or wider on every
    card, so both solvers take the folding path whose turbo form sums by
    warp shuffle; the McICA generator draws in binary32."""
    import test_arwen_global_rrtmgp_chunk_identity as chunk_identity
    from arwen_global.core import rrtmgp

    seen = []
    real = rrtmgp._rte_gpt_tile

    def spy(kernel, ncol, ngpt, *, fold=False):
        tile = real(kernel, ncol, ngpt, fold=fold)
        seen.append((fold, tile, int(ngpt)))
        return tile

    monkeypatch.setattr(rrtmgp, "_rte_gpt_tile", spy)
    default, fast = _both(monkeypatch, lambda: chunk_identity._fire(1000))
    folds = {ngpt for fold, tile, ngpt in seen if fold and tile >= 32 and ngpt % tile == 0}
    assert len(folds) == 2, seen       # the LW and the SW band both folded
    ncol = chunk_identity.NCOL
    clear = np.all(default["cldfra_total"].reshape(-1, ncol) == 0.0, axis=0)
    assert clear.sum() >= 1 and (~clear).sum() > 1000
    for name in chunk_identity.PLANES:
        a, b = fast[name].astype(np.float64), default[name].astype(np.float64)
        assert np.all(np.isfinite(a)), name
        if name in ("coszen", "cldfra_total"):
            np.testing.assert_array_equal(a, b, err_msg=name)
            continue
        scale = max(float(np.max(np.abs(b))), 1.0e-30)
        # A clear column has no cloud draw: only the fold's summation order
        # moves it, at float32 rounding of the flux.
        a_clear = a.reshape(-1, ncol)[:, clear]
        b_clear = b.reshape(-1, ncol)[:, clear]
        assert float(np.max(np.abs(a_clear - b_clear))) <= 1.0e-5 * scale, (
            name, float(np.max(np.abs(a_clear - b_clear))), scale)
        # A cloudy column's subcolumns are drawn by the generator seeded from
        # its pressures in binary32, so they are another sample of the same
        # cloud: the column moves by sampling noise and the grid's mean does
        # not move.
        assert abs(float(np.mean(a)) - float(np.mean(b))) <= 1.0e-2 * float(np.mean(np.abs(b))), name
        rms = float(np.sqrt(np.mean((a - b) ** 2)))
        assert rms <= 5.0e-2 * scale, (name, rms, scale)

# --- End-to-end kernel coverage for sfclay rescue, McICA seed, GF cumulus, and shipped-chunk RTE fold ---

@pytest.mark.parametrize("option", [1, 91])
def test_the_turbo_surface_layer_rescue_branch_matches_default(cupy, monkeypatch, option):
    """Zero and subnormal roughness lengths overflow num/z0 in float32 and enter
    sf_log_zratio's #ifdef ARWEN_GLOBAL_TURBO_PHYSICS rescue branch."""
    from arwen_global.core import sfclay

    inputs = _sfclay_inputs(cupy)
    znt = cupy.asnumpy(inputs["znt"]).copy()
    # Half the columns trigger z0 == 0.0 (floored at FLT_MIN) and half trigger
    # subnormal z0 where num / z0 overflows FP32 into the rescue branch.
    znt[:, 0::2] = np.float32(0.0)
    znt[:, 1::2] = np.float32(2.0e-38)
    inputs["znt"] = cupy.asarray(znt, dtype=cupy.float32)

    def run():
        out = sfclay.sfclay(
            inputs["u"], inputs["v"], inputs["t"], inputs["qv"], inputs["p"],
            inputs["dz8w"], inputs["psfc"], inputs["tsk"], inputs["znt"],
            inputs["pblh"], inputs["mavail"], inputs["xland"],
            option=option, ust=inputs["ust"], dx=100000.0)
        return {name: cupy.asnumpy(getattr(out, name)).astype(np.float64)
                for name in ("ust", "hfx", "qfx", "lh", "psim", "psih",
                             "u10", "v10", "t2", "q2", "chs", "chs2", "cqs2",
                             "br", "gz1oz0", "regime")}

    default, fast = _both(monkeypatch, run)
    np.testing.assert_array_equal(fast["regime"], default["regime"])
    # The rescue branch produces a huge finite log-ratio (~90) rather than NaN/Inf.
    assert float(np.min(default["gz1oz0"])) > 80.0
    for name in default:
        if name == "regime":
            continue
        a, b = fast[name], default[name]
        assert np.all(np.isfinite(a)), name
        scale = max(float(np.max(np.abs(b))), 1.0)
        assert float(np.max(np.abs(a - b))) <= 1.0e-5 * scale, (
            name, float(np.max(np.abs(a - b))), scale)


@pytest.mark.parametrize("ngpt, permuteseed", [(256, 150), (224, 150)])
def test_the_turbo_mcica_seed_and_kiss_match_default_on_exact_fractions(
        cupy, monkeypatch, ngpt, permuteseed):
    """Bottom-four layer pressures with exact binary fractions make the binary32
    and binary64 seeds in mcica_seed identical, holding both mcica_seed and
    mcica_kiss directly against the default build."""
    from arwen_global.core import rrtmgp

    ncol, nlay = 128, 40
    rng = np.random.default_rng(17)
    # Bottom-to-top pressure profile with exact dyadic fractional Pa in layers 0..3
    # so (float)(pmid - (int)pmid) * 1.0e9f is exact in binary32 and matches binary64.
    base_p = np.linspace(100000.0, 2000.0, nlay, dtype=np.float64)
    play = np.broadcast_to(base_p[None, :], (ncol, nlay)).copy()
    dyadic = np.array([0.5, 0.25, 0.75, 0.125], dtype=np.float64)
    for col in range(ncol):
        for k in range(4):
            play[col, k] = np.floor(base_p[k]) - 10.0 * col + dyadic[(col + k) % 4]
    cldfra = np.zeros((ncol, nlay), dtype=np.float32)
    cldfra[:, 5:25] = rng.uniform(0.1, 0.9, (ncol, 20)).astype(np.float32)

    d_play = cupy.asarray(play.astype(np.float32))
    d_cldfra = cupy.asarray(cldfra)

    def run():
        mask = rrtmgp._mcica_cloud_masks(
            d_play, d_cldfra, ngpt, permuteseed, validate=True, out=None)
        return cupy.asnumpy(mask)

    default, fast = _both(monkeypatch, run)
    match_rate = float(np.mean(default == fast))
    # Same integer seeds and KISS stream: only a 1-ULP difference in float32 vs
    # float64 uniform conversion can flip a borderline draw.
    assert match_rate >= 0.999, (ngpt, match_rate)
    assert abs(float(np.mean(fast)) - float(np.mean(default))) <= 1.0e-3


def test_the_turbo_grell_freitas_cumulus_matches_default_on_convective_columns(
        cupy, monkeypatch):
    """The real gf_gfdrv_stage kernel on realistic tropical convective columns:
    verifies active deep convection and holds ARWEN_GLOBAL_TURBO_PHYSICS against
    the default glibc-exact build."""
    from arwen_global.core import gf

    nz = 40
    ncol = 32
    # Standard hydrostatic tropical sounding with strong CAPE and low CIN.
    p_edges = np.linspace(101000.0, 4000.0, nz + 1, dtype=np.float64)
    p_mid = 0.5 * (p_edges[:-1] + p_edges[1:])
    z_edges = -7400.0 * np.log(p_edges / 101000.0)
    dz = np.diff(z_edges)
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])

    # Unstable tropical lapse rate (6.6 K/km below 12 km, isothermal stratosphere).
    t_base = np.maximum(302.0 - 0.0066 * z_mid, 202.0)
    # Near-saturated boundary layer transitioning to moist mid-troposphere.
    es = 611.2 * np.exp(17.67 * (t_base - 273.15) / (t_base - 29.65))
    qsat = 0.622 * es / np.maximum(p_mid - es, 100.0)
    rh = np.where(z_mid < 1500.0, 0.90, np.where(z_mid < 8000.0, 0.72, 0.30))
    qv_base = np.clip(rh * qsat, 1.0e-6, 0.025)

    # DRV_IN_LEV = ["u","v","w","t","qv","p","pi","rho","dz8w","p8w",
    #               "rthften","rqvften","rthraten","rthblten","rqvblten"]
    lvin = np.zeros((ncol, 15, nz), dtype=np.float32)
    scin = np.zeros((ncol, 6), dtype=np.float32)
    iin = np.zeros((ncol, 3), dtype=np.int32)

    for c in range(ncol):
        dt_pert = 0.08 * (c - ncol // 2)
        t_col = t_base + dt_pert
        qv_col = qv_base * (1.0 + 0.005 * (c % 5 - 2))
        pi_col = (p_mid / 100000.0) ** (287.0 / 1004.5)
        tv_col = t_col * (1.0 + 0.608 * qv_col)
        rho_col = p_mid / (287.0 * tv_col)
        # Gentle mid-level ascent to trigger moisture-convergence / omega closures.
        w_col = (0.06 + 0.004 * (c % 8)) * np.sin(np.pi * np.clip(z_mid / 12000.0, 0.0, 1.0))

        lvin[c, 0, :] = 3.0 + 0.0005 * z_mid          # u
        lvin[c, 1, :] = -1.5 + 0.0002 * z_mid         # v
        lvin[c, 2, :] = w_col                         # w
        lvin[c, 3, :] = t_col                         # t
        lvin[c, 4, :] = qv_col                        # qv
        lvin[c, 5, :] = p_mid                         # p
        lvin[c, 6, :] = pi_col                        # pi
        lvin[c, 7, :] = rho_col                       # rho
        lvin[c, 8, :] = dz                            # dz8w
        lvin[c, 9, :] = p_edges[:-1]                  # p8w (nz bottom-up)
        # DRV_IN_SCA = ["ht", "hfx", "qfx", "xland", "dt", "dx"]
        scin[c, 0] = 0.0                              # ht
        scin[c, 1] = 180.0 + 5.0 * (c % 4)            # hfx (W/m2)
        scin[c, 2] = 1.2e-4                           # qfx (kg/m2/s)
        scin[c, 3] = 2.0 if (c % 2 == 0) else 1.0     # xland (ocean / land)
        scin[c, 4] = 300.0                            # dt (s)
        scin[c, 5] = 52100.0                          # dx (m, T255 scale)
        iin[c, 0] = 5                                 # kpbl
        iin[c, 1] = 1                                 # ishallow
        iin[c, 2] = 0                                 # ichoice

    d_lvin = cupy.asarray(lvin)
    d_scin = cupy.asarray(scin)
    d_iin = cupy.asarray(iin)

    def run():
        mod = gf._gf_module(nz)
        fn = mod.get_function("gf_gfdrv_stage")
        d_lev = cupy.zeros((ncol, 16, nz), dtype=cupy.float32)
        d_sca = cupy.zeros((ncol, 25), dtype=cupy.float32)
        d_isc = cupy.zeros((ncol, 10), dtype=cupy.int32)
        d_ws = cupy.empty(gf.gf_workspace_floats(nz, ncol), dtype=cupy.float32)
        fn(((ncol + 63) // 64,), (64,), (
            d_lvin, d_scin, d_iin, d_lev, d_sca, d_isc, d_ws,
            np.int32(1), np.int32(ncol), np.int32(nz)))
        cupy.cuda.Stream.null.synchronize()
        return {
            "rthcuten": cupy.asnumpy(d_lev[:, 0, :]).astype(np.float64),
            "rqvcuten": cupy.asnumpy(d_lev[:, 1, :]).astype(np.float64),
            "rqccuten": cupy.asnumpy(d_lev[:, 2, :]).astype(np.float64),
            "raincv": cupy.asnumpy(d_sca[:, 0]).astype(np.float64),
            "pratec": cupy.asnumpy(d_sca[:, 1]).astype(np.float64),
            "ierr_deep": cupy.asnumpy(d_isc[:, 6]),
        }

    default, fast = _both(monkeypatch, run)
    active = default["raincv"] > 0.0
    assert int(active.sum()) >= ncol // 2, (default["raincv"], default["ierr_deep"])
    np.testing.assert_array_equal(fast["ierr_deep"], default["ierr_deep"])
    # GF's quasi-equilibrium closure divides finite differences (aa1 - xaa0)
    # by a tiny test mass flux, amplifying 1-ULP transcendental rounding to
    # ~1% median / ~5% peak per column with zero systematic drift.
    assert abs(float(np.mean(fast["raincv"])) - float(np.mean(default["raincv"]))) <= 0.01 * float(np.mean(default["raincv"]))
    med_rel = float(np.median(np.abs(fast["raincv"][active] - default["raincv"][active]) / default["raincv"][active]))
    assert med_rel <= 0.02, med_rel
    for name in ("raincv", "pratec", "rthcuten", "rqvcuten", "rqccuten"):
        a, b = fast[name], default[name]
        assert np.all(np.isfinite(a)), name
        scale = max(float(np.max(np.abs(b))), 1.0e-12)
        rel = float(np.max(np.abs(a - b))) / scale
        assert rel <= 0.08, (name, rel, scale)


@pytest.mark.parametrize("ncol, ngpt_lw, ngpt_sw, expected_tile", [
    (12500, 256, 224, 32),   # shipped T255 chunk -> _rte_column_spans -> tile 32
    (5000, 256, 224, 32),    # shipped T511 chunk -> tile 32
    (256, 64, 64, 64),       # multi-warp fold (tile 64) for both rte_fold_emit and rte_fold_emit3
])
def test_the_turbo_rte_warp_fold_runs_at_shipped_chunks_and_matches_default(
        cupy, monkeypatch, ncol, ngpt_lw, ngpt_sw, expected_tile):
    """Both LW (rte_fold_emit) and SW (rte_fold_emit3 + rte_fold_emit) take the
    warp-shuffle fold at the shipped 12,500- and 5,000-column chunks (tile 32)
    and at multi-warp tiles (64), matching the default serial fold at every level
    from surface to TOA."""
    from arwen_global.core import rrtmgp

    nlay = 40
    rng = np.random.default_rng(101 + ncol)
    tau_lw = cupy.asarray(rng.uniform(0.02, 2.0, (ncol, nlay, ngpt_lw)).astype(np.float32))
    lay_src = cupy.asarray(rng.uniform(0.2, 2.5, (ncol, nlay, ngpt_lw)).astype(np.float32))
    lev_src = cupy.asarray(rng.uniform(0.2, 2.5, (ncol, nlay + 1, ngpt_lw)).astype(np.float32))
    sfc_src = cupy.asarray(rng.uniform(0.5, 3.0, (ncol, ngpt_lw)).astype(np.float32))
    sfc_emis = cupy.asarray(rng.uniform(0.85, 0.99, (ncol, ngpt_lw)).astype(np.float32))

    tau_sw = cupy.asarray(rng.uniform(0.01, 1.5, (ncol, nlay, ngpt_sw)).astype(np.float32))
    ssa_sw = cupy.asarray(rng.uniform(0.2, 0.98, (ncol, nlay, ngpt_sw)).astype(np.float32))
    g_sw = cupy.asarray(rng.uniform(0.05, 0.85, (ncol, nlay, ngpt_sw)).astype(np.float32))
    mu0 = cupy.asarray(rng.uniform(0.25, 0.95, (ncol, nlay)).astype(np.float32))
    alb_dir = cupy.asarray(rng.uniform(0.05, 0.40, (ncol, ngpt_sw)).astype(np.float32))
    alb_dif = cupy.asarray(rng.uniform(0.05, 0.40, (ncol, ngpt_sw)).astype(np.float32))
    inc = cupy.asarray(rng.uniform(0.5, 5.0, (ncol, ngpt_sw)).astype(np.float32))

    seen = []
    real_tile = rrtmgp._rte_gpt_tile

    def spy(kernel, span_ncol, ngpt, *, fold=False):
        tile = real_tile(kernel, span_ncol, ngpt, fold=fold)
        seen.append((bool(fold), int(tile), int(ngpt)))
        return tile

    monkeypatch.setattr(rrtmgp, "_rte_gpt_tile", spy)

    def run():
        lw = rrtmgp.lw_rte(tau_lw, lay_src, lev_src, sfc_src, sfc_emis, top_at_1=False)
        sw = rrtmgp.sw_rte(tau_sw, ssa_sw, g_sw, mu0, alb_dir, alb_dif, inc, top_at_1=False)
        return {
            "lw_up": cupy.asnumpy(lw.flux_up).astype(np.float64),
            "lw_dn": cupy.asnumpy(lw.flux_dn).astype(np.float64),
            "sw_up": cupy.asnumpy(sw.flux_up).astype(np.float64),
            "sw_dn": cupy.asnumpy(sw.flux_dn).astype(np.float64),
            "sw_dir": cupy.asnumpy(sw.flux_dir).astype(np.float64),
        }

    default, fast = _both(monkeypatch, run)
    assert seen and all(fold and tile == expected_tile for fold, tile, _ in seen), seen
    for name in ("lw_up", "lw_dn", "sw_up", "sw_dn", "sw_dir"):
        a, b = fast[name], default[name]
        assert np.all(np.isfinite(a)), name
        scale = max(float(np.max(np.abs(b))), 1.0e-30)
        # Check every interface level (including surface lev=0 and TOA lev=nlay).
        max_diff = float(np.max(np.abs(a - b)))
        assert max_diff <= 1.0e-5 * scale, (name, ncol, expected_tile, max_diff, scale)
