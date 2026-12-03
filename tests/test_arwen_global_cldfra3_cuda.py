"""WRF's icloud = 3 cloud fraction on the card (core.cldfra3).

* The kernel is the NumPy transcription, column for column, on marine,
  land, polar, saturated and dry columns with condensate planted at random:
  the same layers cloudy and given condensate, the values within the last
  places of the device's powf / sqrtf / log10f;
* the RRTMGP driver spelled with "xu-randall" is the driver it always was,
  bit for bit;
* under "thompson2016" a sunlit column whose boundary-layer top is moist
  but unsaturated, which icloud = 1 radiates as clear, reflects more and
  heats the surface less; a dry column is untouched;
* the driver refuses the scheme without its inputs.
The CPU half is ``test_arwen_global_cldfra3.py``.
"""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from arwen_global.core import cldfra3, rrtmgp  # noqa: E402

pytestmark = pytest.mark.gpu
F32 = np.float32


def _cpu_half():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name("test_arwen_global_cldfra3.py")
    spec = importlib.util.spec_from_file_location("_cldfra3_cpu_half", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _columns(seed=11, ncol=400):
    _column = _cpu_half()._column

    rng = np.random.default_rng(seed)
    cols, xland = [], []
    for c in range(ncol):
        col = _column(rh_pbl_top=rng.uniform(0.6, 1.02), rh_pbl=rng.uniform(0.5, 0.95),
                      rh_free=rng.uniform(0.05, 0.9), t_sfc=rng.uniform(240.0, 305.0))
        n = col["qv"].size
        for name, prob, top in (("qc", 0.15, 2e-3), ("qi", 0.15, 5e-4), ("qs", 0.15, 1e-3)):
            mask = rng.random(n) < prob
            amount = rng.uniform(0.0, top, n) * rng.random(n) ** 4
            col[name] = np.where(mask, amount, 0.0).astype(F32)
        cols.append(col)
        xland.append(rng.choice([1.0, 2.0]))
    stack = {k: np.stack([c[k] for c in cols]) for k in cols[0]}
    return stack, np.asarray(xland, F32)


def test_kernel_is_the_transcription():
    stack, xland = _columns()
    gridkm = cldfra3.gridkm_from_dx(104200.0)
    cf_d, qc_d, qi_d = (cp.asnumpy(a) for a in cldfra3.cal_cldfra3(
        *(cp.asarray(stack[k]) for k in ("qv", "qc", "qi", "qs", "t", "p", "dz")),
        cp.asarray(xland), gridkm))
    added = 0
    for c in range(xland.size):
        cf, qc, qi = cldfra3.cal_cldfra3_reference(
            *(stack[k][c] for k in ("qv", "qc", "qi", "qs", "t", "p", "dz")),
            xland[c], gridkm)
        assert np.array_equal(cf > 0, cf_d[c] > 0), c
        assert np.allclose(cf_d[c], cf, rtol=2e-6, atol=1e-7), c
        assert np.allclose(qc_d[c], qc, rtol=2e-6, atol=1e-12), c
        assert np.allclose(qi_d[c], qi, rtol=2e-6, atol=1e-12), c
        added += int(np.count_nonzero(qc > stack["qc"][c]))
    # The columns exercise the condensate the scheme adds.
    assert added > 50


NZ, NY, NX = 30, 1, 2


def _case():
    p_half = np.concatenate([np.linspace(101325.0, 70000.0, 15),
                             np.geomspace(66000.0, 100.0, NZ + 1 - 15)])
    p_full = 0.5 * (p_half[:-1] + p_half[1:])
    t = np.empty(NZ)
    for k, pk in enumerate(p_full):
        if pk >= 90000.0:
            t[k] = 291.0 * (pk / 101325.0) ** 0.2857
        else:
            t[k] = max(212.0, 287.0 * (pk / 90000.0) ** 0.19)
    qvs = np.array([float(cldfra3.rslf(F32(pk), F32(tk))) for pk, tk in zip(p_full, t)])
    rh = np.where(p_full >= 90000.0, 0.8, 0.2)
    rh = np.where((p_full >= 90000.0) & (p_full < 93000.0), 0.96, rh)
    qv = np.stack([rh * qvs, 0.2 * qvs], axis=-1)[:, None, :]  # (nz, 1, 2): moist, dry

    def cube(profile):
        return cp.asarray(np.broadcast_to(
            np.asarray(profile, np.float32)[:, None, None], (NZ, NY, NX)).copy())

    zeros = cp.zeros((NZ, NY, NX), cp.float32)
    dz = 287.0 * t / 9.81 * np.log(p_half[:-1] / p_half[1:])
    atmosphere = {
        "pressure": cube(p_full),
        "p_interface": cp.asarray(np.broadcast_to(
            p_half.astype(np.float32)[:, None, None], (NZ + 1, NY, NX)).copy()),
        "temperature": cube(t),
        "exner": cube((p_full / 1.0e5) ** (287.04 / 1004.6)),
        "qv": cp.asarray(qv.astype(np.float32)),
        "qc": zeros.copy(), "qi": zeros.copy(),
    }
    plane = lambda v: cp.full((NY, NX), v, cp.float32)  # noqa: E731
    fields = {"tsk": plane(291.0), "emiss": plane(0.98), "albedo": plane(0.06)}
    state = SimpleNamespace(
        p_top=100.0, elapsed_seconds=0.0,
        qc=zeros.copy(), qr=zeros.copy(), qi=zeros.copy(), qs=zeros.copy(),
        nc=zeros.copy(), nr=zeros.copy(), ni=zeros.copy(), ns=zeros.copy(),
        # TEMPO's background radii where it holds no condensate.
        effc=zeros + cp.float32(2.49), effr=zeros + cp.float32(25.0),
        effi=zeros + cp.float32(4.99), effs=zeros + cp.float32(9.99),
        physics=SimpleNamespace(microphysics_updates=1))
    cfg = SimpleNamespace(
        mp_physics=8, bl_pbl_physics=0, icloud_bl=0,
        wrf_rrtmg_compatibility="none", dt=300.0, clock_dt=300.0,
        radt=50.0, radt_minutes=50.0)
    return atmosphere, fields, state, cfg, cube(dz), plane(2.0)


OUTPUTS = ("rthratenlw", "rthratensw", "swupt", "swdnt", "olr", "swdown",
           "gsw", "glw", "cldfra_total")


def _driver(**kwargs):
    lat = cp.asarray(np.array([[20.0, 20.0]], np.float32))
    lon = cp.asarray(np.array([[0.0, 0.5]], np.float32))
    return rrtmgp.RRTMGPRadiation(
        start_time=datetime(2024, 6, 21, 12, 0, tzinfo=timezone.utc),
        latitude_deg=lat, longitude_deg=lon, **kwargs)


def _run(driver, *, inputs):
    atmosphere, fields, state, cfg, dz, xland = _case()
    if inputs:
        atmosphere["dz"] = dz
        fields["xland"] = xland
    result = driver(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
    return {name: cp.asnumpy(cp.asarray(getattr(result, name))) for name in OUTPUTS}


def test_spelled_default_is_the_driver_it_always_was():
    base = _run(_driver(), inputs=False)
    spelled = _run(_driver(cloud_fraction_scheme="xu-randall"), inputs=True)
    for name in OUTPUTS:
        assert np.array_equal(base[name], spelled[name]), name


def test_moist_unsaturated_boundary_layer_top_is_radiated_as_cloud():
    gridkm = cldfra3.gridkm_from_dx(104200.0)
    base = _run(_driver(), inputs=False)
    on = _run(_driver(cloud_fraction_scheme="thompson2016",
                      cloud_fraction_gridkm=gridkm), inputs=True)
    # icloud = 1 sees no condensate anywhere: clear.
    assert base["cldfra_total"][0, 0] == 0.0
    assert on["cldfra_total"][0, 0] > 0.2
    assert on["swupt"][0, 0] > base["swupt"][0, 0] + 5.0
    assert on["gsw"][0, 0] < base["gsw"][0, 0] - 5.0
    # The dry column is clear either way.
    assert on["cldfra_total"][0, 1] == 0.0
    assert on["swupt"][0, 1] == pytest.approx(base["swupt"][0, 1], abs=1e-3)


def test_the_driver_refuses_the_scheme_without_its_inputs():
    with pytest.raises(ValueError, match="cloud_fraction_gridkm"):
        _driver(cloud_fraction_scheme="thompson2016")
    with pytest.raises(ValueError, match="cloud_fraction_scheme must be"):
        _driver(cloud_fraction_scheme="icloud3")
    driver = _driver(cloud_fraction_scheme="thompson2016",
                     cloud_fraction_gridkm=cldfra3.gridkm_from_dx(104200.0))
    with pytest.raises(ValueError, match="atmosphere\\['dz'\\]"):
        _run(driver, inputs=False)


def test_zero_convective_cloud_is_the_driver_without_it_and_some_brightens():
    """atmosphere["cnvw"] / ["cnvc"] (radiation_convective_cloud = "samf"):
    zero is the call without them, bit for bit; convective cloud water and
    cover in the boundary layer of the moist column reflect more."""
    gridkm = cldfra3.gridkm_from_dx(104200.0)

    def run(cnvw_value, cnvc_value, present):
        atmosphere, fields, state, cfg, dz, xland = _case()
        atmosphere["dz"], fields["xland"] = dz, xland
        if present:
            cnvw = cp.zeros_like(atmosphere["qv"])
            cnvc = cp.zeros_like(atmosphere["qv"])
            cnvw[3:8] = cp.float32(cnvw_value)
            cnvc[3:8] = cp.float32(cnvc_value)
            atmosphere["cnvw"], atmosphere["cnvc"] = cnvw, cnvc
        driver = _driver(cloud_fraction_scheme="thompson2016", cloud_fraction_gridkm=gridkm)
        result = driver(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
        return {n: cp.asnumpy(cp.asarray(getattr(result, n))) for n in OUTPUTS}

    without = run(0.0, 0.0, False)
    zero = run(0.0, 0.0, True)
    for name in OUTPUTS:
        assert np.array_equal(without[name], zero[name]), name
    some = run(3e-4, 0.4, True)
    assert some["swupt"][0, 1] > without["swupt"][0, 1] + 5.0
    assert some["cldfra_total"][0, 1] > without["cldfra_total"][0, 1]
