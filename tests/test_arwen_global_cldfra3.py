"""WRF's icloud = 3 cloud fraction (Thompson et al. 2016) for the radiation.

``radiation_cloud_fraction = "thompson2016"`` (core.cldfra3) radiates WRF
v4.6.1's ``cal_cldfra3`` (module_radiation_driver.F:4003-4469): a
relative-humidity fraction with WRF's grid-length thresholds and the
condensate it hands the radiation for partly cloudy layers.  The tempo_edmf
suite sets it.  What this file holds, without a card:

* the option is off by default, off joins no identity and no normalized
  config, and refuses what it cannot mean;
* the suite row sets it;
* Thompson's saturation functions and WRF's grid length;
* the NumPy transcription's answers on columns whose answer can be worked
  by hand: a saturated layer is overcast; a moist, unsaturated marine
  boundary-layer top is partly cloudy and is handed condensate; the same
  humidity over land, whose threshold is lower, is cloudier; a dry column
  is clear; warm air at 25 C and above is never given a fraction; the
  model's own arrays are never written;
* the RRTMG wrappers' radii for the condensate the scheme adds.
The kernel against this transcription is
``test_arwen_global_cldfra3_cuda.py``.
"""
from __future__ import annotations

import numpy as np
import pytest

from arwen_global.constants import NATIVE_PHYSICS_ACKNOWLEDGEMENT
from arwen_global.core import cldfra3
from arwen_global.physics.native_options import NativePhysicsOptions
from arwen_global.physics.physics_suites import PHYSICS_SUITES

F32 = np.float32


def _options(**extra):
    return NativePhysicsOptions.from_mapping({
        "acknowledgement": NATIVE_PHYSICS_ACKNOWLEDGEMENT,
        "start_time_utc": "2026-11-20T00:00:00Z", **extra})


# ------------------------------------------------------------ the option

def test_default_is_xu_randall_and_joins_nothing():
    options = _options()
    assert options.radiation_cloud_fraction == "xu-randall"
    assert "radiation_cloud_fraction" not in options.identity
    assert "radiation_cloud_fraction" not in options.normalized
    spelled = _options(radiation_cloud_fraction="xu-randall")
    assert spelled.identity == options.identity
    assert spelled.normalized == options.normalized


def test_thompson2016_joins_the_identity():
    on = _options(radiation_cloud_fraction="thompson2016", microphysics="tempo")
    assert on.identity["radiation_cloud_fraction"] == "thompson2016"
    assert on.normalized["radiation_cloud_fraction"] == "thompson2016"
    off = _options(microphysics="tempo")
    assert on.identity != off.identity


@pytest.mark.parametrize("extra, message", [
    ({"radiation_cloud_fraction": "icloud3"}, "radiation_cloud_fraction must be"),
])
def test_the_option_refuses_what_it_cannot_mean(extra, message):
    with pytest.raises(ValueError, match=message):
        _options(**extra)


def test_the_tempo_edmf_suite_sets_it():
    assert PHYSICS_SUITES["tempo_edmf"].members["radiation_cloud_fraction"] == "thompson2016"
    options = _options(suite="tempo_edmf")
    assert options.radiation_cloud_fraction == "thompson2016"
    with pytest.raises(ValueError, match="radiation_cloud_fraction"):
        _options(suite="tempo_edmf", radiation_cloud_fraction="xu-randall")


def test_the_subgrid_cloud_lifetime_is_off_and_not_in_the_suite():
    """tempo_subgrid_cloud_s (the outside drop's held detrained condensate)
    is an experimental option of its own: 0 by default, in no identity at
    0, and the tempo_edmf suite does not set it (its lifetime has no
    published basis; usable/clouds.md, 26 Nov)."""
    default_tempo = _options(microphysics="tempo")
    assert default_tempo.tempo_subgrid_cloud_s == 0.0
    assert "tempo_subgrid_cloud_s" not in default_tempo.identity
    assert "tempo_subgrid_cloud_s" not in default_tempo.normalized
    assert "tempo_subgrid_cloud_s" not in PHYSICS_SUITES["tempo_edmf"].members
    on = _options(microphysics="tempo", tempo_subgrid_cloud_s=1800.0)
    assert on.identity["tempo_subgrid_cloud_s"] == 1800.0
    with pytest.raises(ValueError, match="tempo_subgrid_cloud_s"):
        _options(microphysics="tempo", tempo_subgrid_cloud_s=-1.0)


# ------------------------------------------------ WRF's numbers

def test_saturation_mixing_ratios_are_thompsons():
    """RSLF / RSIF (Flatau et al. 1992) at known points: at 20 C the vapour
    pressure over water is 2339 Pa (WMO), so 0.622 e / (p - e) at 1000 hPa
    is 14.90 g/kg; at -20 C ice saturation is below water saturation; at
    0.01 C the two meet."""
    assert float(cldfra3.rslf(F32(100000.0), F32(293.15))) == pytest.approx(
        0.622 * 2339.0 / (100000.0 - 2339.0), rel=2e-3)
    assert float(cldfra3.rsif(F32(70000.0), F32(253.15))) < float(cldfra3.rslf(F32(70000.0), F32(253.15)))
    # At 0 C the two fits' constant terms, 611.58 and 609.87 Pa, are what
    # each returns: 0.28 percent apart, as Thompson's RSLF/RSIF are.
    w = float(cldfra3.rslf(F32(100000.0), F32(273.16)))
    i = float(cldfra3.rsif(F32(100000.0), F32(273.16)))
    assert w == pytest.approx(i, rel=4e-3)
    assert w / i == pytest.approx(611.583699 / 609.868993, rel=1e-4)


def test_grid_length_is_the_drivers():
    """module_radiation_driver.F:1056, SQRT(dx*dx + dy*dy) in km, dx = dy."""
    assert cldfra3.gridkm_from_dx(104200.0) == pytest.approx(104.2 * np.sqrt(2.0), rel=1e-6)
    assert cldfra3.gridkm_from_dx(52100.0) == pytest.approx(52.1 * np.sqrt(2.0), rel=1e-6)


def _column(rh_pbl_top=0.95, rh_pbl=0.80, rh_free=0.20, t_sfc=290.0):
    """A subtropical marine column, bottom to top, 40 layers from 1000 hPa
    to 1 hPa: a mixed layer to 900 hPa, an 8 K inversion, 6.5 K/km to a
    215 K tropopause near 200 hPa, warming above.  Returns the profiles
    the scheme reads (qv set from the given relative humidities)."""
    p = np.concatenate([np.linspace(100000.0, 70000.0, 16),
                        np.geomspace(66000.0, 100.0, 24)]).astype(np.float64)
    t = np.empty_like(p)
    z = np.zeros_like(p)
    for k in range(1, p.size):
        z[k] = z[k - 1] + 287.0 * 270.0 / 9.81 * np.log(p[k - 1] / p[k])
    for k, (pk, zk) in enumerate(zip(p, z)):
        if pk >= 90000.0:
            t[k] = t_sfc - 0.0098 * zk
        else:
            t_inv = t_sfc - 0.0098 * z[np.argmin(np.abs(p - 90000.0))] + 8.0
            t[k] = max(215.0, t_inv - 0.0065 * (zk - z[np.argmin(np.abs(p - 90000.0))]))
            if pk < 20000.0:
                t[k] = 215.0 + 0.002 * (zk - z[np.argmin(np.abs(p - 20000.0))])
    qvs = np.array([float(cldfra3.rslf(F32(pk), F32(tk))) for pk, tk in zip(p, t)])
    rh = np.where(p >= 92000.0, rh_pbl, rh_free)
    top = (p < 92000.0) & (p >= 90000.0)
    rh = np.where(top, rh_pbl_top, rh)
    qv = rh * qvs
    dz = np.diff(z, append=z[-1] + (z[-1] - z[-2]))
    zeros = np.zeros_like(p)
    return dict(qv=qv.astype(F32), qc=zeros.astype(F32), qi=zeros.astype(F32),
                qs=zeros.astype(F32), t=t.astype(F32), p=p.astype(F32),
                dz=dz.astype(F32))


def _run(col, xland=2.0, gridkm=cldfra3.gridkm_from_dx(104200.0)):
    return cldfra3.cal_cldfra3_reference(
        col["qv"], col["qc"], col["qi"], col["qs"], col["t"], col["p"],
        col["dz"], xland, gridkm)


def test_moist_marine_boundary_layer_top_is_partly_cloudy_and_gets_condensate():
    col = _column()
    before = {k: v.copy() for k, v in col.items()}
    cf, qc, qi = _run(col)
    top = (col["p"] < 92000.0) & (col["p"] >= 90000.0)
    assert top.any()
    # WRF's ocean threshold at ~100 km is 0.85 + a few thousandths; RH 0.95
    # gives 1 - sqrt((1.001 - 0.95) / (1.001 - RH_00)), about 0.4 (halved
    # if find_cloudLayers counts the layer inside the well-mixed layer).
    assert np.all((cf[top] > 0.15) & (cf[top] < 0.5))
    assert np.all(qc[top] > 0.0)
    # Above the inversion (RH 0.2) nothing.
    free = (col["p"] < 85000.0) & (col["p"] > 30000.0)
    assert np.all(cf[free] == 0.0)
    assert np.all(qc[free] == 0.0)
    # The model's arrays are not written.
    for name, value in before.items():
        assert np.array_equal(col[name], value)


def test_the_same_humidity_over_land_is_cloudier():
    """Land's threshold (0.77) is below the ocean's (0.85)."""
    col = _column(rh_pbl_top=0.84, rh_pbl=0.84)
    cf_ocean, _, _ = _run(col, xland=2.0)
    cf_land, _, _ = _run(col, xland=1.0)
    low = col["p"] >= 90000.0
    assert np.all(cf_ocean[low] == 0.0)
    assert np.all(cf_land[low] > 0.0)


def test_grid_saturated_layer_is_overcast_and_keeps_its_water():
    col = _column()
    k = int(np.argmin(np.abs(col["p"] - 91000.0)))
    col["qc"][k] = F32(2.0e-4)
    cf, qc, _ = _run(col)
    assert cf[k] == 1.0
    # A fully cloudy layer is not adjusted (adjust_cloud* touch 0 < cf < 1).
    assert qc[k] == F32(2.0e-4)


def test_dry_column_is_clear():
    col = _column(rh_pbl_top=0.3, rh_pbl=0.3, rh_free=0.1)
    cf, qc, qi = _run(col)
    assert not cf.any() and not qc.any() and not qi.any()


def test_no_fraction_at_25_c_and_above():
    col = _column(rh_pbl_top=0.99, rh_pbl=0.99, t_sfc=305.0)
    cf, _, _ = _run(col)
    warm = col["t"] - 273.15 >= 25.0
    assert warm.any()
    assert np.all(cf[warm] == 0.0)


def test_radius_fill_is_wrfs():
    """module_ra_rrtmg_sw.F:10780-10827: background radii in cloudy layers
    become 10.5 um (water) / 7.5 um (land) liquid and retab ice."""
    rc = np.array([[2.49, 2.49, 12.0, 2.49]], F32)
    ri = np.array([[4.99, 4.99, 30.0, 4.99]], F32)
    rs = np.array([[9.99, 9.99, 300.0, 9.99]], F32)
    cf = np.array([[0.4, 0.0, 1.0, 0.4]], F32)
    t = np.array([[280.0, 280.0, 250.0, 230.5]], F32)
    for xland, liquid in ((2.0, 10.5), (1.0, 7.5)):
        rec, rei, res = cldfra3.wrf_fill_radii(rc, ri, rs, cf, t, np.array([xland], F32), xp=np)
        assert rec[0, 0] == F32(liquid)
        assert rec[0, 1] == F32(2.5)          # clear: only the floor
        assert rec[0, 2] == F32(12.0)         # the scheme's own radius stays
        assert ri[0, 2] == rei[0, 2]
        # retab at 230.5 K: idx = INT(51.5) = 51, corr = 0.5.
        expected = cldfra3.RETAB[50] * F32(0.5) + cldfra3.RETAB[51] * F32(0.5)
        assert rei[0, 3] == pytest.approx(float(expected), rel=1e-6)
        assert res[0, 0] == F32(10.0)


# ------------------------------------- the convection's own cloud (SAMF form)

def test_convective_cloud_option_is_off_joins_nothing_and_the_suite_sets_it():
    off = _options(cumulus="gfs_sas")
    assert off.radiation_convective_cloud == "none"
    assert "radiation_convective_cloud" not in off.identity
    assert "radiation_convective_cloud" not in off.normalized
    assert PHYSICS_SUITES["tempo_edmf"].members["radiation_convective_cloud"] == "samf"
    assert _options(suite="tempo_edmf").identity["radiation_convective_cloud"] == "samf"
    with pytest.raises(ValueError, match="needs cumulus = 'gfs_sas'"):
        _options(radiation_convective_cloud="samf")
    with pytest.raises(ValueError, match="radiation_convective_cloud must be"):
        _options(cumulus="gfs_sas", radiation_convective_cloud="gf")


def test_convective_cloud_is_added_for_the_radiation_and_never_written_back():
    """add_convective_cloud returns new arrays: the model's qc, qi and the
    grid fraction are not written; the water the radiation reads is the
    model's plus the convective cloud water, split ice/liquid by SAS's own
    233.16 / 263.16 K rule; the cover joins as an independent part."""
    qc = np.array([[1e-5, 0.0, 0.0, 0.0]], F32)
    qi = np.array([[0.0, 0.0, 2e-6, 0.0]], F32)
    cf = np.array([[1.0, 0.3, 0.0, 0.0]], F32)
    cnvw = np.array([[1e-4, 2e-4, 3e-4, 0.0]], F32)
    cnvc = np.array([[0.2, 0.4, 0.6, 0.0]], F32)
    t = np.array([[290.0, 248.16, 220.0, 300.0]], F32)
    keep = [a.copy() for a in (qc, qi, cf, cnvw, cnvc, t)]
    qc2, qi2, cf2 = cldfra3.add_convective_cloud(qc, qi, cf, cnvw, cnvc, t, xp=np)
    for a, b in zip((qc, qi, cf, cnvw, cnvc, t), keep):
        assert np.array_equal(a, b)
    # Water is conserved between the model's and what is added, nothing else.
    assert np.allclose(qc2 + qi2, qc + qi + cnvw, rtol=1e-6, atol=0)
    assert qc2[0, 0] == pytest.approx(1e-5 + 1e-4)          # warm: all liquid
    assert qi2[0, 1] == pytest.approx(1e-4, rel=1e-5)       # half way: half ice
    assert qc2[0, 1] == pytest.approx(1e-4, rel=1e-5)
    assert qi2[0, 2] == pytest.approx(2e-6 + 3e-4)          # cold: all ice
    assert cf2[0, 0] == 1.0
    assert cf2[0, 1] == pytest.approx(1 - 0.7 * 0.6)
    assert cf2[0, 2] == pytest.approx(0.6)
    assert cf2[0, 3] == 0.0 and qc2[0, 3] == 0.0 and qi2[0, 3] == 0.0
