"""WRF's ``icloud = 3`` cloud fraction for the radiation (Thompson et al. 2016).

THE BREAKAGE THIS PREVENTS.  The radiation's default cloud fraction is WRF's
``icloud = 1`` (Xu and Randall 1996, :func:`arwen_global.core.rrtmgp.
cal_cldfra1`): a layer is cloudy only where the microphysics holds
condensate, and the Thompson-family schemes (Thompson, TEMPO) condense only
at grid saturation, which a 50 to 100 km cell of a subtropical boundary
layer rarely reaches.  MEASURED (docs/arwen-global-tempo-edmf.md, "Known
limits"; T127 L40, GDAS 2026-11-20 00Z): the tempo_edmf suite radiated the
stratocumulus decks as nearly clear sky (total cloud 0.00 to 0.06 against
0.69 to 0.89 in the NOAA-20 VIIRS cloud mask) and reflected 68 to 77 W/m2 at
the top of the atmosphere; with this scheme its total cloud is 0.625
against 0.673 observed.

WHAT THIS IS.  A transcription, statement for statement in float32, of WRF
v4.6.1 ``phys/module_radiation_driver.F`` (public domain):

* ``cal_cldfra3`` (lines 4003-4150): Thompson's cloud fraction, "Mocko and
  Cotton (1995) in application of the Sundqvist et al. (1989) scheme but
  using a grid-scale dependent RH threshold, one each for land v. ocean"
  (Thompson, Tewari, Ikeda, Tessendorf, Weeks, Otkin and Kong 2016, Atmos.
  Res. 168, 92-104), called by the driver for ``icloud = 3`` (lines
  1462-1505) with ``modify_qvapor = .false.`` and ``max_relh = 1.5``;
* ``find_cloudLayers`` (4157-4341), ``adjust_cloudIce`` (4345-4383),
  ``adjust_cloudH2O`` (4387-4425) and ``adjust_cloudFinal`` (4432-4469):
  the condensate the scheme hands the radiation for a partly cloudy layer
  that holds too little, so the fraction is not radiated empty;
* ``RSLF`` / ``RSIF`` of ``phys/module_mp_thompson.F`` (the saturation
  mixing ratios over water and ice, Flatau et al. 1992 polynomials) that
  ``cal_cldfra3`` uses.

``gridkm`` is the driver's own (``module_radiation_driver.F:1052-1057``):
``SQRT(dx*dx + dy*dy)`` in km, here with dx = dy = the run's ``dx_m``.

Like WRF, the modified cloud water and ice exist for the radiation only:
the driver saves the model's hydrometeors before the call and restores them
after (module_radiation_driver.F:1216-1236, 3141-3161), and this port never
writes the model's arrays.  The radii the radiation reads for that
condensate are the RRTMG wrappers' (:func:`wrf_fill_radii`).

Arrays are packed bottom-to-top ``(ncol, nlay)`` float32 (WRF's ``kts`` is
column index 0).  :func:`cal_cldfra3_reference` is the per-column NumPy
transcription the CUDA kernel (:func:`cal_cldfra3`, one thread a column) is
tested against (tests/test_arwen_global_cldfra3.py): every sum and product
is rounded once in float32 on both sides (the kernel's are written
``__fadd_rn`` / ``__fmul_rn`` so none is contracted into a fused
multiply-add); ``powf``, ``sqrtf`` and ``log10f`` are the device's and may
differ from NumPy's in the last place.
"""
from __future__ import annotations

import numpy as np

F32 = np.float32

#: module_radiation_driver.F:4044, cal_cldfra3's ``entrmnt``.
ENTRAINMENT = 0.5
#: The two arguments the driver passes (line 1489-1491).
MAX_RELH = 1.5
MODIFY_QVAPOR = False

#: module_ra_rrtmg_lw.F:11543-11560 (WRF v4.6.1), the ice effective radius
#: (microns) by temperature the RRTMG wrappers read for a cloudy layer whose
#: scheme radius is at its floor (module_ra_rrtmg_sw.F:10803-10812).
RETAB = np.array((
    5.92779, 6.26422, 6.61973, 6.99539, 7.39234,
    7.81177, 8.25496, 8.72323, 9.21800, 9.74075, 10.2930,
    10.8765, 11.4929, 12.1440, 12.8317, 13.5581, 14.2319,
    15.0351, 15.8799, 16.7674, 17.6986, 18.6744, 19.6955,
    20.7623, 21.8757, 23.0364, 24.2452, 25.5034, 26.8125,
    27.7895, 28.6450, 29.4167, 30.1088, 30.7306, 31.2943,
    31.8151, 32.3077, 32.7870, 33.2657, 33.7540, 34.2601,
    34.7892, 35.3442, 35.9255, 36.5316, 37.1602, 37.8078,
    38.4720, 39.1508, 39.8442, 40.5552, 41.2912, 42.0635,
    42.8876, 43.7863, 44.7853, 45.9170, 47.2165, 48.7221,
    50.4710, 52.4980, 54.8315, 57.4898, 60.4785, 63.7898,
    65.5604, 71.2885, 75.4113, 79.7368, 84.2351, 88.8833,
    93.6658, 98.5739, 103.603, 108.752, 114.025, 119.424,
    124.954, 130.630, 136.457, 142.446, 148.608, 154.956,
    161.503, 168.262, 175.248, 182.473, 189.952, 197.699,
    205.728, 214.055, 222.694, 231.661, 240.971, 250.639), dtype=np.float32)

_RSLF = (.611583699E03, .444606896E02, .143177157E01, .264224321E-1,
         .299291081E-3, .203154182E-5, .702620698E-8, .379534310E-11,
         -.321582393E-13)
_RSIF = (.609868993E03, .499320233E02, .184672631E01, .402737184E-1,
         .565392987E-3, .521693933E-5, .307839583E-7, .105785160E-9,
         .161444444E-12)


def gridkm_from_dx(dx_m: float) -> float:
    """module_radiation_driver.F:1056 with dx = dy = ``dx_m`` (metres)."""
    dx = float(F32(dx_m))
    return float(F32(np.sqrt(F32(F32(dx * F32(0.001)) * F32(dx * F32(0.001)))
                             + F32(F32(dx * F32(0.001)) * F32(dx * F32(0.001))))))


# ---------------------------------------------------------------------------
# NumPy reference (one column at a time, float32 scalars, WRF's statement
# order).  Indices are WRF's 1-based k mapped to k - 1.
# ---------------------------------------------------------------------------


def _poly(c, x):
    c = [F32(v) for v in c]
    return F32(c[0] + x * F32(c[1] + x * F32(c[2] + x * F32(c[3] + x * F32(
        c[4] + x * F32(c[5] + x * F32(c[6] + x * F32(c[7] + x * c[8]))))))))


def rslf(p, t):
    x = F32(max(F32(-80.0), F32(t - F32(273.16))))
    esl = _poly(_RSLF, x)
    esl = F32(min(esl, F32(p * F32(0.15))))
    return F32(F32(F32(0.622) * esl) / F32(p - esl))


def rsif(p, t):
    x = F32(max(F32(-80.0), F32(t - F32(273.16))))
    esi = _poly(_RSIF, x)
    esi = F32(min(esi, F32(p * F32(0.15))))
    return F32(F32(F32(0.622) * esi) / max(F32(1.e-4), F32(p - esi)))


def cal_cldfra3_reference(qv, qc, qi, qs, t, p, dz, xland, gridkm):
    """One column of WRF's cal_cldfra3 (modify_qvapor false, max_relh 1.5).

    Every argument but ``xland`` and ``gridkm`` is a (nlay,) bottom-to-top
    profile.  Returns (cldfra, qc, qi) as new float32 arrays; the inputs are
    not written."""
    qv = np.asarray(qv, F32)
    qc = np.array(qc, F32)
    qi = np.array(qi, F32)
    qs = np.asarray(qs, F32)
    t = np.asarray(t, F32)
    p = np.asarray(p, F32)
    dz = np.asarray(dz, F32)
    xland = F32(xland)
    gridkm = F32(gridkm)
    n = qv.size
    cf = np.zeros(n, F32)
    qvs = np.zeros(n, F32)
    rh = np.zeros(n, F32)
    rhoa = np.zeros(n, F32)
    for k in range(n):
        qvsw = rslf(p[k], t[k])
        qvsi = rsif(p[k], t[k])
        tc = F32(t[k] - F32(273.15))
        if tc >= F32(-12.0):
            qvs[k] = qvsw
        elif tc < F32(-35.0):
            qvs[k] = qvsi
        else:
            qvs[k] = F32(qvsw - F32(F32(F32(qvsw - qvsi) * F32(F32(-12.0) - tc))
                                    / F32(F32(-12.0) + F32(35.0))))
        rh[k] = max(F32(0.01), F32(qv[k] / qvs[k]))
        rhoa[k] = F32(p[k] / F32(F32(287.0) * t[k]))
    for k in range(n):
        delz = max(F32(100.0), dz[k])
        root = F32(np.sqrt(F32(F32(1.0) / F32(F32(50.0) + F32(F32(F32(gridkm * gridkm) * delz) * F32(0.01))))))
        rh00l = F32(F32(0.77) + min(F32(0.22), root))
        rh00o = F32(F32(0.85) + min(F32(0.14), root))
        rhum = rh[k]
        if (qc[k] > F32(1.E-6) or qi[k] >= F32(1.E-7)
                or (qs[k] > F32(1.E-6) and t[k] < F32(273.0))):
            cf[k] = F32(1.0)
        elif F32(qc[k] + qi[k]) > F32(1.E-10) and F32(qc[k] + qi[k]) < F32(1.E-6):
            cf[k] = min(F32(0.99), F32(F32(0.1) * F32(F32(11.0) + F32(np.log10(F32(qc[k] + qi[k]))))))
        else:
            rh00 = rh00o if F32(xland - F32(1.5)) > F32(0.0) else rh00l
            tc = max(F32(-80.0), F32(t[k] - F32(273.15)))
            if tc < F32(-12.0):
                rh00 = rh00l
            if tc >= F32(25.0):
                cf[k] = F32(0.0)
            elif tc >= F32(-12.0):
                rhum = min(rh[k], F32(1.0))
                cf[k] = max(F32(0.0), F32(F32(1.0) - F32(np.sqrt(F32(F32(F32(1.001) - rhum) / F32(F32(1.001) - rh00))))))
            else:
                # max_relh = 1.5 > 1.12: the "HRRR" branch.
                rhum = min(rh[k], F32(1.45))
                rh00 = F32(rh00 + F32(F32(F32(F32(1.45) - rh00) * F32(F32(-12.0) - tc))
                                      / F32(F32(-12.0) + F32(85.0))))
                cf[k] = max(F32(0.0), F32(F32(1.0) - F32(np.sqrt(F32(F32(F32(1.46) - rhum) / F32(F32(1.46) - rh00))))))
            if cf[k] > F32(0.0):
                cf[k] = max(F32(0.01), min(cf[k], F32(0.99)))
        if cf[k] > F32(0.0) and p[k] < F32(7000.0):
            cf[k] = F32(0.0)
    status = _find_cloud_layers(qvs, cf, t, p, dz, F32(ENTRAINMENT), qc, qi, qs)
    if status:
        raise ValueError("cal_cldfra3: no possible way -12 C can occur this "
                         "high up (module_radiation_driver.F:4186-4195)")
    _adjust_cloud_final(cf, qc, qi, rhoa, dz)
    return cf, qc, qi


def _find_cloud_layers(qvs, cfr, t, p, dz, entr, qc, qi, qs):
    n = cfr.size
    kts, kte = 1, n
    T = lambda k: t[k - 1]  # noqa: E731
    P = lambda k: p[k - 1]  # noqa: E731
    DZ = lambda k: dz[k - 1]  # noqa: E731
    theta = np.zeros(n + 1, F32)
    k_m12c = 0
    k_p150 = 0
    expo = F32(F32(287.05) / F32(1004.0))
    for k in range(kte, kts - 1, -1):
        theta[k] = F32(T(k) * F32(np.power(F32(F32(100000.0) / P(k)), expo)))
        if F32(T(k) - F32(273.16)) > F32(-12.0) and P(k) > F32(10100.0):
            k_m12c = max(k_m12c, k)
        if P(k) > F32(14999.0) and k_p150 == 0:
            k_p150 = k
    if k_m12c <= kts:
        k_m12c = kts
    if k_m12c > kte - 3:
        return 1
    if (kte - k_p150) < 3:
        k_p150 = kte - 3
    lapse = F32(F32(10.0) / F32(1500.0))
    k = k_p150 - 2
    while k >= kts:
        theta1, theta2 = theta[k], theta[k + 2]
        delz = F32(F32(F32(F32(0.5) * DZ(k)) + DZ(k + 1)) + F32(F32(0.5) * DZ(k + 2)))
        if F32(F32(theta2 - theta1) / delz) < lapse or P(k) > F32(70000.0):
            break
        k -= 1
    k_tropo = max(kts + 2, min(k + 2, kte - 1))
    if k_tropo > k_p150:
        k = kte - 3
        while k >= k_p150 - 2:
            theta1, theta2 = theta[k], theta[k + 2]
            delz = F32(F32(F32(F32(0.5) * DZ(k)) + DZ(k + 1)) + F32(F32(0.5) * DZ(k + 2)))
            if F32(F32(theta2 - theta1) / delz) < lapse and P(k) > F32(9500.0):
                break
            k -= 1
        k_tropo = max(k_p150 - 1, min(k + 2, kte - 1))
    for k in range(k_tropo + 1, kte + 1):
        if F32(0.0) < cfr[k - 1] < F32(1.0):
            cfr[k - 1] = F32(0.0)
    kbot = kts + 1
    k = kbot
    while k <= k_m12c:
        if F32(theta[k] - theta[k - 1]) > F32(F32(0.010E-3) * DZ(k)):
            break
        k += 1
    kbot = max(kts + 1, k - 2)
    for k in range(kts, kbot + 1):
        if F32(0.0) < cfr[k - 1] < F32(1.0):
            cfr[k - 1] = max(F32(0.01), F32(F32(0.5) * cfr[k - 1]))
    for k in range(kts, k_tropo + 1):
        if cfr[k - 1] > F32(0.0):
            kbot = min(k, kbot)

    def layers(k, while_floor, inner_floor, k_cldb, q, adjust):
        """One of the two DO WHILE walks (lines 4269-4303 and 4306-4337):
        down from ``k`` while ``k > while_floor``, each cloud layer's base
        searched down to ``inner_floor``."""
        in_cloud = False
        while (not in_cloud) and k > while_floor:
            k_cldt = 0
            if cfr[k - 1] >= F32(0.01):
                in_cloud = True
                k_cldt = max(k_cldt, k)
            if in_cloud:
                k2 = k_cldt - 1
                while k2 >= inner_floor:
                    if cfr[k2 - 1] < F32(0.01) or k2 == inner_floor:
                        k_cldb = k2 + 1
                        break
                    k2 -= 1
                in_cloud = False
            if (k_cldt - k_cldb + 1) >= 2:
                adjust(k_cldb, k_cldt)
                k = k_cldb
            elif (k_cldt - k_cldb + 1) == 1:
                if F32(0.0) < cfr[k_cldb - 1] < F32(1.0):
                    q[k_cldb - 1] = F32(q[k_cldb - 1] + F32(
                        F32(F32(0.05) * qvs[k_cldb - 1]) * cfr[k_cldb - 1]))
                k = k_cldb
            k -= 1

    # Ice: from the tropopause down to just above the -12 C level.
    layers(k_tropo, k_m12c + 1, k_m12c, k_tropo, qi,
           lambda k1, k2: _adjust_cloud(cfr, qi, qs, qvs, t, dz, entr, k1, k2,
                                        F32(203.16), with_snow=True))
    # Water: from two levels above the -12 C level down to the mixed-layer top.
    layers(k_m12c + 2, kbot, kbot, k_m12c + 3, qc,
           lambda k1, k2: _adjust_cloud(cfr, qc, None, qvs, t, dz, entr, k1, k2,
                                        F32(258.16), with_snow=False))
    return 0


def _adjust_cloud(cfr, q, qs, qvs, t, dz, entr, k1, k2, tmin, *, with_snow):
    """adjust_cloudIce (with_snow) / adjust_cloudH2O, 1-based k1..k2."""
    tdz = F32(0.0)
    for k in range(k1, k2 + 1):
        tdz = F32(tdz + dz[k - 1])
    mx = max(F32(0.0), F32(qvs[k1 - 1] - qvs[k2 - 1]))
    for k in range(k1, k2 + 1):
        have = F32(q[k - 1] + qs[k - 1]) if with_snow else q[k - 1]
        mx = max(F32(1.E-6), F32(mx - have))
    mx = min(F32(1.E-4), mx)
    this_dz = F32(0.0)
    for k in range(k1, k2 + 1):
        if k == k1:
            this_dz = F32(this_dz + F32(F32(0.5) * dz[k - 1]))
        else:
            this_dz = F32(this_dz + dz[k - 1])
        this_w = F32(F32(mx * this_dz) / tdz)
        w = max(F32(1.E-6), F32(this_w * F32(F32(1.0) - entr)))
        if F32(0.0) < cfr[k - 1] < F32(1.0) and t[k - 1] >= tmin:
            q[k - 1] = F32(q[k - 1] + F32(F32(cfr[k - 1] * cfr[k - 1]) * w))


def _adjust_cloud_final(cfr, qc, qi, rho, dz):
    lwp = F32(0.0)
    iwp = F32(0.0)
    part = (cfr > F32(0.0)) & (cfr < F32(1.0))
    for k in range(cfr.size):
        if part[k]:
            lwp = F32(lwp + F32(F32(qc[k] * rho[k]) * dz[k]))
            iwp = F32(iwp + F32(F32(qi[k] * rho[k]) * dz[k]))
    if lwp > F32(1.0):
        xfac = F32(F32(1.0) / lwp)
        for k in range(cfr.size):
            if part[k]:
                qc[k] = F32(qc[k] * xfac)
    if iwp > F32(1.0):
        xfac = F32(F32(1.0) / iwp)
        for k in range(cfr.size):
            if part[k]:
                qi[k] = F32(qi[k] * xfac)


# ---------------------------------------------------------------------------
# CUDA: the same statements, one thread a column.
# ---------------------------------------------------------------------------


_KERNEL_SOURCE = r"""
#define FA(a, b) __fadd_rn((a), (b))
#define FS(a, b) __fsub_rn((a), (b))
#define FM(a, b) __fmul_rn((a), (b))
#define FD(a, b) __fdiv_rn((a), (b))

__device__ __forceinline__ float poly9(const float* c, float x) {
    float v = FA(c[7], FM(x, c[8]));
    v = FA(c[6], FM(x, v));
    v = FA(c[5], FM(x, v));
    v = FA(c[4], FM(x, v));
    v = FA(c[3], FM(x, v));
    v = FA(c[2], FM(x, v));
    v = FA(c[1], FM(x, v));
    return FA(c[0], FM(x, v));
}

__device__ __forceinline__ float rslf_f(float p, float t) {
    const float c[9] = {.611583699E03f, .444606896E02f, .143177157E01f,
        .264224321E-1f, .299291081E-3f, .203154182E-5f, .702620698E-8f,
        .379534310E-11f, -.321582393E-13f};
    float x = fmaxf(-80.0f, FS(t, 273.16f));
    float e = poly9(c, x);
    e = fminf(e, FM(p, 0.15f));
    return FD(FM(0.622f, e), FS(p, e));
}

__device__ __forceinline__ float rsif_f(float p, float t) {
    const float c[9] = {.609868993E03f, .499320233E02f, .184672631E01f,
        .402737184E-1f, .565392987E-3f, .521693933E-5f, .307839583E-7f,
        .105785160E-9f, .161444444E-12f};
    float x = fmaxf(-80.0f, FS(t, 273.16f));
    float e = poly9(c, x);
    e = fminf(e, FM(p, 0.15f));
    return FD(FM(0.622f, e), fmaxf(1.e-4f, FS(p, e)));
}

__device__ void adjust_cloud(const float* cfr, float* q, const float* qs,
                             const float* qvs, const float* t, const float* dz,
                             float entr, int k1, int k2, float tmin, int with_snow) {
    float tdz = 0.0f;
    for (int k = k1; k <= k2; ++k) tdz = FA(tdz, dz[k - 1]);
    float mx = fmaxf(0.0f, FS(qvs[k1 - 1], qvs[k2 - 1]));
    for (int k = k1; k <= k2; ++k) {
        float have = with_snow ? FA(q[k - 1], qs[k - 1]) : q[k - 1];
        mx = fmaxf(1.E-6f, FS(mx, have));
    }
    mx = fminf(1.E-4f, mx);
    float this_dz = 0.0f;
    for (int k = k1; k <= k2; ++k) {
        this_dz = (k == k1) ? FA(this_dz, FM(0.5f, dz[k - 1])) : FA(this_dz, dz[k - 1]);
        float this_w = FD(FM(mx, this_dz), tdz);
        float w = fmaxf(1.E-6f, FM(this_w, FS(1.0f, entr)));
        float c = cfr[k - 1];
        if (c > 0.0f && c < 1.0f && t[k - 1] >= tmin) {
            q[k - 1] = FA(q[k - 1], FM(FM(c, c), w));
        }
    }
}

__device__ void walk_layers(float* cfr, float* q, const float* qvs, int k,
                            int while_floor, int inner_floor, int k_cldb,
                            const float* qs, const float* t, const float* dz,
                            float entr, float tmin, int with_snow) {
    int in_cloud = 0;
    while (!in_cloud && k > while_floor) {
        int k_cldt = 0;
        if (cfr[k - 1] >= 0.01f) { in_cloud = 1; k_cldt = max(k_cldt, k); }
        if (in_cloud) {
            for (int k2 = k_cldt - 1; k2 >= inner_floor; --k2) {
                if (cfr[k2 - 1] < 0.01f || k2 == inner_floor) { k_cldb = k2 + 1; break; }
            }
            in_cloud = 0;
        }
        if ((k_cldt - k_cldb + 1) >= 2) {
            adjust_cloud(cfr, q, qs, qvs, t, dz, entr, k_cldb, k_cldt, tmin, with_snow);
            k = k_cldb;
        } else if ((k_cldt - k_cldb + 1) == 1) {
            float c = cfr[k_cldb - 1];
            if (c > 0.0f && c < 1.0f) {
                q[k_cldb - 1] = FA(q[k_cldb - 1], FM(FM(0.05f, qvs[k_cldb - 1]), c));
            }
            k = k_cldb;
        }
        k -= 1;
    }
}

extern "C" __global__ void arwen_cal_cldfra3(
        const float* __restrict__ qv_g, const float* __restrict__ qc_g,
        const float* __restrict__ qi_g, const float* __restrict__ qs_g,
        const float* __restrict__ t_g, const float* __restrict__ p_g,
        const float* __restrict__ dz_g, const float* __restrict__ xland_g,
        float gridkm, int ncol, int n,
        float* __restrict__ cf_out, float* __restrict__ qc_out,
        float* __restrict__ qi_out, unsigned int* __restrict__ flags,
        float* __restrict__ scratch) {
    // Every per-column profile lives in device memory (the outputs, the
    // inputs read in place, and a per-column slice of `scratch`), never in
    // per-thread local arrays: a kernel's local memory is reserved for every
    // thread the card can hold at once, outside the memory pool: ten
    // 160-level float arrays were 7,056 bytes a thread, 0.71 GiB on a 70-SM
    // RTX 5070 Ti (107,520 resident threads), which put the T255 suite out of
    // memory on that 16 GB card (MEASURED 26 Nov 2026; now 0 bytes).
    const int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (col >= ncol) return;
    const long long base = (long long)col * n;
    const float* qs = qs_g + base;
    const float* t = t_g + base;
    const float* p = p_g + base;
    const float* dz = dz_g + base;
    float* qc = qc_out + base;
    float* qi = qi_out + base;
    float* cf = cf_out + base;
    float* qvs = scratch + (long long)col * (4LL * n + 1);
    float* rhoa = qvs + n;
    float* rh = rhoa + n;
    float* theta = rh + n;  // n + 1 entries, 1-based as WRF's
    for (int k = 0; k < n; ++k) {
        qc[k] = qc_g[base + k]; qi[k] = qi_g[base + k];
    }
    const float xland = xland_g[col];
    const float entr = @ENTR@f;
    for (int k = 0; k < n; ++k) {
        cf[k] = 0.0f;
        float qvsw = rslf_f(p[k], t[k]);
        float qvsi = rsif_f(p[k], t[k]);
        float tc = FS(t[k], 273.15f);
        if (tc >= -12.0f) qvs[k] = qvsw;
        else if (tc < -35.0f) qvs[k] = qvsi;
        else qvs[k] = FS(qvsw, FD(FM(FS(qvsw, qvsi), FS(-12.0f, tc)), FA(-12.0f, 35.0f)));
        rh[k] = fmaxf(0.01f, FD(qv_g[base + k], qvs[k]));
        rhoa[k] = FD(p[k], FM(287.0f, t[k]));
    }
    for (int k = 0; k < n; ++k) {
        float delz = fmaxf(100.0f, dz[k]);
        float root = sqrtf(FD(1.0f, FA(50.0f, FM(FM(FM(gridkm, gridkm), delz), 0.01f))));
        float rh00l = FA(0.77f, fminf(0.22f, root));
        float rh00o = FA(0.85f, fminf(0.14f, root));
        float rhum = rh[k];
        float qci = FA(qc[k], qi[k]);
        if (qc[k] > 1.E-6f || qi[k] >= 1.E-7f || (qs[k] > 1.E-6f && t[k] < 273.0f)) {
            cf[k] = 1.0f;
        } else if (qci > 1.E-10f && qci < 1.E-6f) {
            cf[k] = fminf(0.99f, FM(0.1f, FA(11.0f, log10f(qci))));
        } else {
            float rh00 = (FS(xland, 1.5f) > 0.0f) ? rh00o : rh00l;
            float tc = fmaxf(-80.0f, FS(t[k], 273.15f));
            if (tc < -12.0f) rh00 = rh00l;
            if (tc >= 25.0f) {
                cf[k] = 0.0f;
            } else if (tc >= -12.0f) {
                rhum = fminf(rh[k], 1.0f);
                cf[k] = fmaxf(0.0f, FS(1.0f, sqrtf(FD(FS(1.001f, rhum), FS(1.001f, rh00)))));
            } else {
                rhum = fminf(rh[k], 1.45f);
                rh00 = FA(rh00, FD(FM(FS(1.45f, rh00), FS(-12.0f, tc)), FA(-12.0f, 85.0f)));
                cf[k] = fmaxf(0.0f, FS(1.0f, sqrtf(FD(FS(1.46f, rhum), FS(1.46f, rh00)))));
            }
            if (cf[k] > 0.0f) cf[k] = fmaxf(0.01f, fminf(cf[k], 0.99f));
        }
        if (cf[k] > 0.0f && p[k] < 7000.0f) cf[k] = 0.0f;
    }
    const int kts = 1, kte = n;
    int k_m12c = 0, k_p150 = 0;
    const float expo = FD(287.05f, 1004.0f);
    for (int k = kte; k >= kts; --k) {
        theta[k] = FM(t[k - 1], powf(FD(100000.0f, p[k - 1]), expo));
        if (FS(t[k - 1], 273.16f) > -12.0f && p[k - 1] > 10100.0f) k_m12c = max(k_m12c, k);
        if (p[k - 1] > 14999.0f && k_p150 == 0) k_p150 = k;
    }
    if (k_m12c <= kts) k_m12c = kts;
    const int ok = (k_m12c <= kte - 3);
    if (!ok) atomicOr(flags, 1u);
    if (ok) {
        if ((kte - k_p150) < 3) k_p150 = kte - 3;
        const float lapse = FD(10.0f, 1500.0f);
        int k = k_p150 - 2;
        for (; k >= kts; --k) {
            float delz = FA(FA(FM(0.5f, dz[k - 1]), dz[k]), FM(0.5f, dz[k + 1]));
            if (FD(FS(theta[k + 2], theta[k]), delz) < lapse || p[k - 1] > 70000.0f) break;
        }
        int k_tropo = max(kts + 2, min(k + 2, kte - 1));
        if (k_tropo > k_p150) {
            for (k = kte - 3; k >= k_p150 - 2; --k) {
                float delz = FA(FA(FM(0.5f, dz[k - 1]), dz[k]), FM(0.5f, dz[k + 1]));
                if (FD(FS(theta[k + 2], theta[k]), delz) < lapse && p[k - 1] > 9500.0f) break;
            }
            k_tropo = max(k_p150 - 1, min(k + 2, kte - 1));
        }
        for (k = k_tropo + 1; k <= kte; ++k) {
            if (cf[k - 1] > 0.0f && cf[k - 1] < 1.0f) cf[k - 1] = 0.0f;
        }
        int kbot = kts + 1;
        for (k = kbot; k <= k_m12c; ++k) {
            if (FS(theta[k], theta[k - 1]) > FM(0.010E-3f, dz[k - 1])) break;
        }
        kbot = max(kts + 1, k - 2);
        for (k = kts; k <= kbot; ++k) {
            if (cf[k - 1] > 0.0f && cf[k - 1] < 1.0f) cf[k - 1] = fmaxf(0.01f, FM(0.5f, cf[k - 1]));
        }
        for (k = kts; k <= k_tropo; ++k) {
            if (cf[k - 1] > 0.0f) kbot = min(k, kbot);
        }
        walk_layers(cf, qi, qvs, k_tropo, k_m12c + 1, k_m12c, k_tropo,
                    qs, t, dz, entr, 203.16f, 1);
        walk_layers(cf, qc, qvs, k_m12c + 2, kbot, kbot, k_m12c + 3,
                    qs, t, dz, entr, 258.16f, 0);
        float lwp = 0.0f, iwp = 0.0f;
        for (k = 0; k < n; ++k) {
            if (cf[k] > 0.0f && cf[k] < 1.0f) {
                lwp = FA(lwp, FM(FM(qc[k], rhoa[k]), dz[k]));
                iwp = FA(iwp, FM(FM(qi[k], rhoa[k]), dz[k]));
            }
        }
        if (lwp > 1.0f) {
            const float xfac = FD(1.0f, lwp);
            for (k = 0; k < n; ++k) if (cf[k] > 0.0f && cf[k] < 1.0f) qc[k] = FM(qc[k], xfac);
        }
        if (iwp > 1.0f) {
            const float xfac = FD(1.0f, iwp);
            for (k = 0; k < n; ++k) if (cf[k] > 0.0f && cf[k] < 1.0f) qi[k] = FM(qi[k], xfac);
        }
    }
}
"""

_KERNELS: dict = {}


def _kernel():
    import cupy as cp

    key = cp.cuda.Device().id
    kernel = _KERNELS.get(key)
    if kernel is None:
        source = _KERNEL_SOURCE.replace("@ENTR@", repr(float(ENTRAINMENT)))
        kernel = cp.RawKernel(source, "arwen_cal_cldfra3", options=("--fmad=false",))
        _KERNELS[key] = kernel
    return kernel


def cal_cldfra3(qv, qc, qi, qs, tlay, play, dz, xland, gridkm):
    """WRF icloud=3 on device for ``(ncol, nlay)`` bottom-to-top columns.

    ``xland`` is WRF's land/water flag per column (1 land and sea ice, 2
    water), ``gridkm`` the driver's grid length (:func:`gridkm_from_dx`).
    Returns new ``(cldfra, qc, qi)`` arrays: the fraction and the cloud
    water and ice the radiation reads; the inputs are not written.
    Refuses, as WRF stops, a column whose -12 C level lies in its top
    three layers (module_radiation_driver.F:4186-4195)."""
    import cupy as cp

    def col(value, name):
        out = cp.ascontiguousarray(cp.asarray(value, dtype=cp.float32))
        if out.ndim != 2:
            raise ValueError(f"cal_cldfra3: {name} must be (ncol, nlay)")
        return out

    qv = col(qv, "qv")
    ncol, nlay = qv.shape
    if nlay < 4:
        raise ValueError("cal_cldfra3 needs at least 4 layers (its tropopause search)")
    arrays = [qv]
    for value, name in ((qc, "qc"), (qi, "qi"), (qs, "qs"), (tlay, "tlay"),
                        (play, "play"), (dz, "dz")):
        a = col(value, name)
        if a.shape != qv.shape:
            raise ValueError(f"cal_cldfra3: {name} shape {a.shape} != {qv.shape}")
        arrays.append(a)
    land = cp.ascontiguousarray(cp.asarray(xland, dtype=cp.float32).reshape(-1))
    if land.size != ncol:
        raise ValueError(f"cal_cldfra3: xland has {land.size} columns, not {ncol}")
    cf = cp.empty_like(qv)
    qc_out = cp.empty_like(qv)
    qi_out = cp.empty_like(qv)
    flags = cp.zeros((1,), dtype=cp.uint32)
    scratch = cp.empty((ncol * (4 * nlay + 1),), dtype=cp.float32)
    threads = 128
    if ncol:
        _kernel()(((ncol + threads - 1) // threads,), (threads,), (
            *arrays, land, np.float32(gridkm), np.int32(ncol), np.int32(nlay),
            cf, qc_out, qi_out, flags, scratch))
    if int(flags.get()[0]):
        raise ValueError(
            "cal_cldfra3: a column's -12 C level lies in its top three layers "
            "(WRF stops here: module_radiation_driver.F:4186-4195)")
    return cf, qc_out, qi_out


def wrf_fill_radii(re_c, re_i, re_s, cldfra, tlay, xland, *, xp):
    """The RRTMG wrappers' radii for a scheme that supplies its own
    (``has_reqc = has_reqi = has_reqs = 1``; module_ra_rrtmg_sw.F:10780-10827
    and the longwave twin), in microns, for ``(ncol, nlay)`` columns:

    * liquid ``MAX(2.5, re_cloud)``; a cloudy layer (``cldfra > 0``) still at
      the 2.5 floor radiates 10.5 over water and 7.5 over land (XLAND 2 / 1);
    * ice ``MAX(5, re_ice)``; a cloudy layer at the 5 floor takes ``retab``
      at its temperature (``idx = INT(T - 179)`` clamped to 1..75, linear in
      ``T - INT(T)``), at least 5;
    * snow ``MAX(10, re_snow)``.

    A layer the microphysics left empty carries the scheme's background
    radius (TEMPO's RE_QC_BG 2.49, RE_QI_BG 4.99, RE_QS_BG 9.99 um), so this
    is the size WRF gives the condensate icloud = 3 adds there.  ``xland``
    is per column."""
    f32 = xp.float32
    land = xp.asarray(xland, dtype=f32).reshape(-1, 1)
    cloudy = xp.asarray(cldfra, dtype=f32) > f32(0.0)
    rec = xp.maximum(f32(2.5), xp.asarray(re_c, dtype=f32))
    low = (rec <= f32(2.5)) & cloudy
    rec = xp.where(low & (land - f32(1.5) > f32(0.0)), f32(10.5), rec)
    rec = xp.where(low & (land - f32(1.5) < f32(0.0)), f32(7.5), rec)
    rei = xp.maximum(f32(5.0), xp.asarray(re_i, dtype=f32))
    t = xp.asarray(tlay, dtype=f32)
    whole = xp.trunc(t)
    idx = xp.clip((t - f32(179.0)).astype(xp.int32), 1, 75)
    corr = (t - whole).astype(f32)
    table = xp.asarray(RETAB)
    interp = table[idx - 1] * (f32(1.0) - corr) + table[idx] * corr
    rei = xp.where((rei <= f32(5.0)) & cloudy, xp.maximum(interp, f32(5.0)), rei)
    res = xp.maximum(f32(10.0), xp.asarray(re_s, dtype=f32))
    return (xp.ascontiguousarray(rec.astype(f32)), xp.ascontiguousarray(rei.astype(f32)),
            xp.ascontiguousarray(res.astype(f32)))


#: SAS's own phase split of its detrained condensate (gfs_sas.cu, WRF
#: module_cu_sas.F): all ice at or below tf, all water at or above tcr.
CONVECTIVE_TF_K = 233.16
CONVECTIVE_TCR_K = 263.16


def add_convective_cloud(qc, qi, cldfra, cnvw, cnvc, tlay, *, xp):
    """The radiation's cloud with the convection's own cloud added.

    ``cnvw`` is the convective cloud water (kg/kg) and ``cnvc`` its cover
    (0..0.6) that the deep scheme diagnoses for the radiation, as NOAA's SAMF
    does (engine ``gpuwm.core.sas`` ``convective_cloud``; ccpp-physics
    samfdeepcnv.f, Apache-2.0): the updraft's suspended condensate
    ``etah * qlk * g / dp * xmb * dt2`` and ``0.04 ln(1 + 675 eta xmb)`` on the
    cloud layer of a column that rained.  The water is split ice/liquid by the
    scheme's own rule for its detrained condensate (all ice below 233.16 K,
    all water above 263.16 K, linear between); the cover joins the grid
    fraction as an independent part of the layer, ``1 - (1 - f)(1 - cnvc)``.

    Returns new ``(qc, qi, cldfra)``: what the radiation reads.  The inputs,
    and so the model's water, are never written."""
    f32 = xp.float32
    w = xp.maximum(xp.asarray(cnvw, dtype=f32), f32(0.0))
    c = xp.clip(xp.asarray(cnvc, dtype=f32), f32(0.0), f32(1.0))
    t = xp.asarray(tlay, dtype=f32)
    ice = xp.clip((f32(CONVECTIVE_TCR_K) - t) / f32(CONVECTIVE_TCR_K - CONVECTIVE_TF_K),
                  f32(0.0), f32(1.0))
    qc_out = xp.asarray(qc, dtype=f32) + w * (f32(1.0) - ice)
    qi_out = xp.asarray(qi, dtype=f32) + w * ice
    frac = f32(1.0) - (f32(1.0) - xp.asarray(cldfra, dtype=f32)) * (f32(1.0) - c)
    return (xp.ascontiguousarray(qc_out.astype(f32)), xp.ascontiguousarray(qi_out.astype(f32)),
            xp.ascontiguousarray(frac.astype(f32)))


__all__ = [
    "CONVECTIVE_TCR_K", "CONVECTIVE_TF_K", "add_convective_cloud",
    "ENTRAINMENT", "RETAB", "cal_cldfra3", "cal_cldfra3_reference",
    "gridkm_from_dx", "rsif", "rslf", "wrf_fill_radii",
]
