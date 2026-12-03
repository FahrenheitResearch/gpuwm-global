
#define TEMPO_TEND_FIELDS(TT) \
  TT(prr_wau) TT(pnr_wau) TT(pnc_wau) TT(prr_rcw) TT(pnc_rcw) TT(pnr_rcr) \
  TT(prs_scw) TT(pnc_scw) TT(png_scw) TT(pbg_scw) TT(prg_gcw) TT(pnc_gcw) TT(pbg_gcw) \
  TT(pri_ihm) TT(pni_ihm) TT(prs_ihm) TT(prg_ihm) TT(prg_scw) \
  TT(prr_rcs) TT(pnr_rcs) TT(prg_rcs) TT(png_rcs) TT(prs_rcs) TT(pbg_rcs) \
  TT(prr_rcg) TT(pnr_rcg) TT(prg_rcg) TT(png_rcg) TT(pbg_rcg) \
  TT(pri_inu) TT(pni_inu) TT(pri_iha) TT(pni_iha) \
  TT(pri_wfz) TT(pni_wfz) \
  TT(prg_rfz) TT(png_rfz) TT(pnr_rfz) TT(pri_rfz) TT(pni_rfz) TT(pbg_rfz) \
  TT(prs_sde) TT(pri_ide) TT(pni_ide) TT(prs_ide) TT(prg_gde) TT(png_gde) \
  TT(pni_iau) TT(prs_iau) \
  TT(prr_sml) TT(prr_gml) TT(pbg_sml) TT(pbg_gml) TT(pnr_sml) TT(pnr_gml) \
  TT(prr_rci) TT(pnr_rci) TT(pri_rci) TT(pni_rci) TT(prg_rci) TT(png_rci) TT(pbg_rci) \
  TT(pni_sci) TT(prs_sci) \
  TT(prw_vcd) TT(pnc_wcd) TT(prv_rev) TT(pnr_rev) \
  TT(pna_rca) TT(pna_sca) TT(pna_gca) TT(pnd_rcd) TT(pnd_scd) TT(pnd_gcd) \
  TT(prr_hml) TT(pnr_hml) TT(prh_hcw) TT(pnc_hcw) TT(prh_rch) TT(prr_rch) TT(pnr_rch) TT(prh_hde)

struct TempoTend {
#define TEMPO_TT_MEMBER(name) TColAD<ad_t> name;
  TEMPO_TEND_FIELDS(TEMPO_TT_MEMBER)
#undef TEMPO_TT_MEMBER
};

// ---------------------------------------------------------------------------
// Fortran intrinsic helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float tmax(float a, float b) { return a > b ? a : b; }
__device__ __forceinline__ float tmin(float a, float b) { return a < b ? a : b; }
__device__ __forceinline__ ad_t tmax(const ad_t& a, const ad_t& b) { return a.v > b.v ? a : b; }
__device__ __forceinline__ ad_t tmin(const ad_t& a, const ad_t& b) { return a.v < b.v ? a : b; }
__device__ __forceinline__ ad_t tmax3(const ad_t& a, const ad_t& b, const ad_t& c) { return tmax(tmax(a, b), c); }
__device__ __forceinline__ ad_t tmin3(const ad_t& a, const ad_t& b, const ad_t& c) { return tmin(tmin(a, b), c); }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }
__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int tnint(float x) {
  float t = ::truncf(x);
  float f = x - t;
  if (f >= 0.5f) t += 1.0f;
  else if (f <= -0.5f) t -= 1.0f;
  return (int)t;
}
__device__ __forceinline__ int tnint(const ad_t& x) { return tnint(x.v); }
__device__ __forceinline__ ad_t tsign(const ad_t& a, const ad_t& b) { return tempo_ad::copysign(tempo_ad::fabs(a), b); }
// gpuwm 3.0.8 closed collection (tempo_common.cuh tempo_cap_scale): the factor (at most scale) that keeps a
// rate at or above its floor (floor <= 0).
TEMPO_HD ad_t tempo_cap_scale(const ad_t& scale, const ad_t& rate, const ad_t& floor) {
  return rate < floor ? tmin(scale, floor / rate) : scale;
}
// gpuwm 3.0.8 (tempo_column.cuh): a limiter scales the whole rain-snow / rain-ice collection by its ratio.
TEMPO_HD void tempo_scale_rain_snow(TempoTend& T, int k, const ad_t& ratio) {
  T.prg_rcs[k] = T.prg_rcs[k] * ratio;
  T.pbg_rcs[k] = T.pbg_rcs[k] * ratio;
  T.pnr_rcs[k] = T.pnr_rcs[k] * ratio;
  T.png_rcs[k] = T.png_rcs[k] * ratio;
}
TEMPO_HD void tempo_scale_rain_ice(TempoTend& T, int k, const ad_t& ratio) {
  T.prg_rci[k] = T.prg_rci[k] * ratio;
  T.pbg_rci[k] = T.pbg_rci[k] * ratio;
  T.pni_rci[k] = T.pni_rci[k] * ratio;
  T.pnr_rci[k] = T.pnr_rci[k] * ratio;
  T.png_rci[k] = T.png_rci[k] * ratio;
}
// libgcc __powidf2 order for real ** integer
TEMPO_HD ad_t tpowi(ad_t x, int m) {
  unsigned int n = m < 0 ? (unsigned int)(-m) : (unsigned int)m;
  ad_t y = (n % 2) ? x : 1.0f;
  while (n >>= 1) {
    x = x * x;
    if (n % 2) y = y * x;
  }
  return m < 0 ? 1.0f / y : y;
}

// ---------------------------------------------------------------------------
// module_mp_tempo_utils (column-callable parts)
// ---------------------------------------------------------------------------
TEMPO_HD ad_t calc_rslf(ad_t p, ad_t t) {
  const ad_t c0 = .611583699E03f, c1 = .444606896E02f, c2 = .143177157e01f;
  const ad_t c3 = .264224321e-1f, c4 = .299291081e-3f, c5 = .203154182e-5f;
  const ad_t c6 = .702620698e-8f, c7 = .379534310e-11f, c8 = -.321582393e-13f;
  ad_t x = tmax(-80.0f, t - 273.16f);
  ad_t esl = c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * (c5 + x * (c6 + x * (c7 + x * c8)))))));
  esl = tmin(esl, p * 0.15f);
  return .622f * esl / (p - esl);
}

TEMPO_HD ad_t calc_rsif(ad_t p, ad_t t) {
  const ad_t c0 = .609868993e03f, c1 = .499320233e02f, c2 = .184672631e01f;
  const ad_t c3 = .402737184e-1f, c4 = .565392987e-3f, c5 = .521693933e-5f;
  const ad_t c6 = .307839583e-7f, c7 = .105785160e-9f, c8 = .161444444e-12f;
  ad_t x = tmax(-80.0f, t - 273.16f);
  ad_t esi = c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * (c5 + x * (c6 + x * (c7 + x * c8)))))));
  esi = tmin(esi, p * 0.15f);
  return .622f * esi / tmax(1.e-4f, (p - esi));
}

__device__ __forceinline__ int get_nuc(const TempoParams& P, const ad_t& nc_ad) {
  float nc = nc_ad.v;
  if ((PS(nu_c_scale) / nc) >= 12.5f) return 15;
  return imin(15, tnint(PS(nu_c_scale) / nc) + 2);
}

TEMPO_HD ad_t calc_gamma_series(ad_t a, ad_t x) {
  const int it_max = 100;
  const ad_t smallvalue = 1.e-7f;
  ad_t ap1 = a;
  ad_t sum_term = 1.0f / tgamma(ap1 + 1.0f);
  ad_t sum = sum_term;
  for (int k = 1; k <= it_max; ++k) {
    ap1 = ap1 + 1.0f;
    sum_term = sum_term * x / ap1;
    sum = sum + sum_term;
    if (fabs(sum_term) < (fabs(sum) * smallvalue)) break;
  }
  return sum * tempo_pow(x, a) * tempo_exp(-x);
}

TEMPO_HD ad_t calc_gamma_cf(ad_t a, ad_t x) {
  const int it_max = 100;
  const ad_t smallvalue = 1.e-7f;
  const ad_t offset = 1.e-30f;
  ad_t b = 1.0f - a + x;
  ad_t d = 1.0f / b;
  ad_t h0 = offset;
  ad_t c = b + (1.0f / offset);
  ad_t delta = c * d;
  ad_t h = h0 * delta;
  for (int k = 1; k <= it_max; ++k) {
    ad_t aj = k * (a - k);
    b = b + 2.0f;
    d = b + aj * d;
    if (fabs(d) < offset) d = offset;
    c = b + aj / c;
    if (fabs(c) < offset) c = offset;
    d = 1.0f / d;
    delta = c * d;
    h = h * delta;
    if (fabs(delta - 1.0f) < smallvalue) break;
  }
  return tempo_exp(-x + a * tempo_log(x)) * h / tgamma(a);
}

TEMPO_HD ad_t calc_gamma_p(ad_t a, ad_t x) {
  if (x < (a + 1.0f)) return calc_gamma_series(a, x);
  return 1.0f - calc_gamma_cf(a, x);
}

// snow_moments: optional outputs are nullptr when absent.  As in the
// Fortran, smoz reads the smo2 OUTPUT (callers always pass smo2 with smoz).
TEMPO_HD void snow_moments(const TempoParams& P, ad_t rs, ad_t tc,
                           TSP<ad_t> smob, TSP<ad_t> smoc, TSP<ad_t> ns, TSP<ad_t> smo0,
                           TSP<ad_t> smo1, TSP<ad_t> smo2, TSP<ad_t> smoe, TSP<ad_t> smof,
                           TSP<ad_t> smog, TSP<ad_t> smoz) {
  const ad_t bm_s = PS(bm_s);
  ad_t loga_, a_, b_, smo2_, m0, mrat, slam1, slam2, cc;
#define SA(i) PA1(sa, i)
#define SB(i) PA1(sb, i)
  *smob = rs * PS(oams);
  if (bm_s > 2.0f - 1.e-3f && bm_s < 2.0f + 1.e-3f) {
    loga_ = SA(1) + SA(2) * tc + SA(3) * bm_s + SA(4) * tc * bm_s + SA(5) * tc * tc
          + SA(6) * bm_s * bm_s + SA(7) * tc * tc * bm_s + SA(8) * tc * bm_s * bm_s
          + SA(9) * tc * tc * tc + SA(10) * bm_s * bm_s * bm_s;
    a_ = tempo_pow(10.0f, loga_);
    b_ = SB(1) + SB(2) * tc + SB(3) * bm_s + SB(4) * tc * bm_s + SB(5) * tc * tc
       + SB(6) * bm_s * bm_s + SB(7) * tc * tc * bm_s + SB(8) * tc * bm_s * bm_s
       + SB(9) * tc * tc * tc + SB(10) * bm_s * bm_s * bm_s;
    smo2_ = tempo_pow((*smob / a_), (1.0f / b_));
  } else {
    smo2_ = *smob;
  }
  if (smo2) *smo2 = smo2_;

#define TEMPO_SNOW_AB(cc)                                                              \
  loga_ = SA(1) + SA(2) * tc + SA(3) * (cc) + SA(4) * tc * (cc) + SA(5) * tc * tc        \
        + SA(6) * (cc) * (cc) + SA(7) * tc * tc * (cc) + SA(8) * tc * (cc) * (cc)        \
        + SA(9) * tc * tc * tc + SA(10) * (cc) * (cc) * (cc);                            \
  a_ = tempo_pow(10.0f, loga_);                                                                 \
  b_ = SB(1) + SB(2) * tc + SB(3) * (cc) + SB(4) * tc * (cc) + SB(5) * tc * tc           \
     + SB(6) * (cc) * (cc) + SB(7) * tc * tc * (cc) + SB(8) * tc * (cc) * (cc)           \
     + SB(9) * tc * tc * tc + SB(10) * (cc) * (cc) * (cc);

  cc = PA1(cse, 1);
  TEMPO_SNOW_AB(cc)
  *smoc = a_ * tempo_pow(smo2_, b_);

  loga_ = SA(1) + SA(2) * tc + SA(5) * tc * tc + SA(9) * tc * tc * tc;
  a_ = tempo_pow(10.0f, loga_);
  b_ = SB(1) + SB(2) * tc + SB(5) * tc * tc + SB(9) * tc * tc * tc;
  if (smo0) *smo0 = a_ * tempo_pow(smo2_, b_);

  loga_ = SA(1) + SA(2) * tc + SA(3) + SA(4) * tc + SA(5) * tc * tc + SA(6)
        + SA(7) * tc * tc + SA(8) * tc + SA(9) * tc * tc * tc + SA(10);
  a_ = tempo_pow(10.0f, loga_);
  b_ = SB(1) + SB(2) * tc + SB(3) + SB(4) * tc + SB(5) * tc * tc + SB(6)
     + SB(7) * tc * tc + SB(8) * tc + SB(9) * tc * tc * tc + SB(10);
  if (smo1) *smo1 = a_ * tempo_pow(smo2_, b_);

  m0 = *smob / *smoc;
  mrat = *smob * m0 * m0 * m0;
  slam1 = m0 * PS(lam0);
  slam2 = m0 * PS(lam1);
  if (ns) {
    *ns = mrat * PS(kap0) / slam1
        + mrat * PS(kap1) * tempo_pow(m0, PS(mu_s)) * PA1(csg, 15) / tempo_pow(slam2, PA1(cse, 15));
  }

  cc = PA1(cse, 13);
  TEMPO_SNOW_AB(cc)
  if (smoe) *smoe = a_ * tempo_pow(smo2_, b_);

  cc = PA1(cse, 16);
  TEMPO_SNOW_AB(cc)
  if (smof) *smof = a_ * tempo_pow(smo2_, b_);

  cc = PA1(cse, 17);
  TEMPO_SNOW_AB(cc)
  if (smog) *smog = a_ * tempo_pow(smo2_, b_);

  cc = PA1(cse, 3);
  TEMPO_SNOW_AB(cc)
  if (smoz) *smoz = a_ * tempo_pow(*smo2, b_);
#undef TEMPO_SNOW_AB
#undef SA
#undef SB
}

// TEMPO microphysics port for WOOF: process-rate routines.
// Line-by-line transliteration of NCAR/TEMPO c62699f (tag tempo_v3.2.5)
//   src/module_mp_tempo_main.F90 lines 2284-3500 (the v3.0.3 port is
//   ../tempo/tempo_processes.cuh; line notes below cite v3.0.3 where unchanged)
//   src/module_mp_tempo_aerosols.F90 (whole module)
// Apache-2.0, Copyright 2026 NOAA, UCAR/NCAR, CU/CIRES.
// Conventions: see tempo_common.cuh.  Column arrays are 1-based (a[1..nz]).
// Fortran quirks are preserved bug-for-bug; each is marked "Fortran quirk".
#pragma once


// ---------------------------------------------------------------------------
// module_mp_tempo_aerosols.F90
// ---------------------------------------------------------------------------

// aerosols.F90:14-42
TEMPO_HDN inline void init_water_friendly_aerosols(const TempoParams& P, int nz,
                                                   TSP<const ad_t> dz1d, TSP<ad_t> nwfa) {
  ad_t hgt[TEMPO_NZP];
  ad_t h_01, niccn3;
  for (int k = 0; k < TEMPO_NZP; ++k) hgt[k] = 0.0f;
  // Fortran quirk: hgt(k) accumulates dz1d(k), not dz1d(k-1); hgt(1) = 0.f
  for (int k = 2; k <= nz; ++k) hgt[k] = hgt[k - 1] + dz1d[k];
  if (hgt[1] <= 1000.0f) {
    h_01 = 0.8f;
  } else if (hgt[1] >= 2500.0f) {
    h_01 = 0.01f;
  } else {
    h_01 = 0.8f * cos(hgt[1] * 0.001f - 1.0f);
  }
  niccn3 = -1.0f * tempo_log(PS(naccn1) / PS(naccn0)) / h_01;
  // Fortran quirk: level 1 uses the level-2 height.
  nwfa[1] = PS(naccn1) + PS(naccn0) * tempo_exp(-((hgt[2] - hgt[1]) / 1000.0f) * niccn3);
  for (int k = 2; k <= nz; ++k) {
    nwfa[k] = PS(naccn1) + PS(naccn0) * tempo_exp(-((hgt[k] - hgt[1]) / 1000.0f) * niccn3);
  }
}

// aerosols.F90:45-73
TEMPO_HDN inline void init_ice_friendly_aerosols(const TempoParams& P, int nz,
                                                 TSP<const ad_t> dz1d, TSP<ad_t> nifa) {
  ad_t hgt[TEMPO_NZP];
  ad_t h_01, niin3;
  for (int k = 0; k < TEMPO_NZP; ++k) hgt[k] = 0.0f;
  for (int k = 2; k <= nz; ++k) hgt[k] = hgt[k - 1] + dz1d[k];
  if (hgt[1] <= 1000.0f) {
    h_01 = 0.8f;
  } else if (hgt[1] >= 2500.0f) {
    h_01 = 0.01f;
  } else {
    h_01 = 0.8f * cos(hgt[1] * 0.001f - 1.0f);
  }
  niin3 = -1.0f * tempo_log(PS(nain1) / PS(nain0)) / h_01;
  nifa[1] = PS(nain1) + PS(nain0) * tempo_exp(-((hgt[2] - hgt[1]) / 1000.0f) * niin3);
  for (int k = 2; k <= nz; ++k) {
    nifa[k] = PS(nain1) + PS(nain0) * tempo_exp(-((hgt[k] - hgt[1]) / 1000.0f) * niin3);
  }
}

// aerosols.F90:76-118
TEMPO_HDN inline ad_t aerosol_collection_efficiency(const TempoParams& P, ad_t d, ad_t da,
                                                      ad_t visc, ad_t rhoa, ad_t temp,
                                                      char species) {
  ad_t aval, cc, diff, re, sc, st, st2, vt, eff, rho_p;
  const ad_t boltzman = 1.3806503e-23f;
  const ad_t meanpath = 0.0256e-6f;
  vt = 1.0f;
  rho_p = PS(rho_w);
  if (species == 'r') {
    vt = -0.1021f + 4.932e3f * d - 0.9551e6f * d * d + 0.07934e9f * d * d * d
       - 0.002362e12f * d * d * d * d;
    rho_p = PS(rho_w);
  } else if (species == 's') {
    vt = PS(av_s) * tempo_pow(d, PS(bv_s));
    rho_p = PS(rho_s);
  } else if (species == 'g') {
    vt = PA1(av_g, PI(idx_bg1)) * tempo_pow(d, PA1(bv_g, PI(idx_bg1)));
    rho_p = PA1(rho_g, PI(idx_bg1));
  }
  cc = 1.0f + 2.0f * meanpath / da * (1.257f + 0.4f * tempo_exp(-0.55f * da / meanpath));
  diff = boltzman * temp * cc / (3.0f * PS(pi) * visc * da);
  re = 0.5f * rhoa * d * vt / visc;
  sc = visc / (rhoa * diff);
  st = (rho_p - rhoa) * da * da * vt * cc / (9.0f * visc * d);
  aval = tempo_log(1.0f + re);
  st2 = (1.2f + 1.0f / 12.0f * aval) / (1.0f + aval);
  eff = 4.0f / (re * sc) * (1.0f + 0.4f * sqrt(re) * tempo_pow(sc, 0.3333f) + 0.16f * sqrt(re) * sqrt(sc))
      + 4.0f * da / d * (0.02f + da / d * (1.0f + 2.0f * sqrt(re)));
  if (st > st2) eff = eff + tempo_pow(((st - st2) / (st - st2 + 0.666667f)), 1.5f);
  return tmax(1.e-5f, tmin(eff, 1.0f));
}

// ---------------------------------------------------------------------------
// table index helpers (main.F90:2459-2601, 2802-2821)
// ---------------------------------------------------------------------------

// Fortran pattern: do nn = m-1, m+1; n = nn; if (x/10**nn in [1,10)) exit
// enddo.  Without an exit n keeps the last value m+1.f
__device__ __forceinline__ float tpowi_passive(float x, int m) {
  unsigned int n = m < 0 ? (unsigned int)(-m) : (unsigned int)m;
  float y = (n % 2) ? x : 1.0f;
  while (n >>= 1) {
    x = x * x;
    if (n % 2) y = y * x;
  }
  return m < 0 ? 1.0f / y : y;
}
__device__ __forceinline__ int tempo_decade(float x, int m) {
  int n = m - 1;
  for (int nn = m - 1; nn <= m + 1; ++nn) {
    n = nn;
    if ((x / tpowi_passive(10.0f, nn)) >= 1.0f && (x / tpowi_passive(10.0f, nn)) < 10.0f) break;
  }
  return n;
}
__device__ __forceinline__ int tempo_decade(const ad_t& x_ad, int m) {
  return tempo_decade(x_ad.v, m);
}

// main.F90:2459-2474
TEMPO_HDN inline void get_snow_table_index(const TempoParams& P, ad_t rs, TSP<int> idx_s) {
  int nis = tnint(tempo_log10(rs));
  int n = tempo_decade(rs, nis);
  int v = (int)(rs / tpowi(10.0f, n)) + 10 * (n - PI(nis2)) - (n - PI(nis2));
  *idx_s = imax(1, imin(v, PI(ntb_s)));
}

// main.F90:2477-2489
TEMPO_HDN inline void get_temperature_table_index(const TempoParams& P, ad_t tempk, TSP<int> idx_t) {
  ad_t tempc = tempk - PS(t0);
  int v = (int)((tempc - 2.5f) / 5.0f) - 1;
  v = imax(1, -v);
  *idx_t = imin(v, PI(ntb_t));
}

// main.F90:2492-2521
TEMPO_HDN inline void get_rain_table_index(const TempoParams& P, ad_t rr, ad_t ilamr,
                                           TSP<int> idx_r, TSP<int> idx_r1) {
  ad_t lamr, lam_exp, n0_exp;
  int nir = tnint(tempo_log10(rr));
  int n = tempo_decade(rr, nir);
  int v = (int)(rr / tpowi(10.0f, n)) + 10 * (n - PI(nir2)) - (n - PI(nir2));
  *idx_r = imax(1, imin(v, PI(ntb_r)));

  lamr = 1.f / ilamr;
  lam_exp = lamr * tempo_pow((PA1(crg, 3) * PS(org2) * PS(org1)), PS(bm_r));
  n0_exp = PS(org1) * rr / PS(am_r) * tempo_pow(lam_exp, PA1(cre, 1));
  nir = tnint(tempo_log10(n0_exp));
  n = tempo_decade(n0_exp, nir);
  v = (int)(n0_exp / tpowi(10.0f, n)) + 10 * (n - PI(nir3)) - (n - PI(nir3));
  *idx_r1 = imax(1, imin(v, PI(ntb_r1)));
}

// main.F90:2524-2554
TEMPO_HDN inline void get_graupel_table_index(const TempoParams& P, ad_t rg, ad_t ilamg,
                                              int idx, TSP<int> idx_g, TSP<int> idx_g1) {
  ad_t lamg, lam_exp, n0_exp;
  int nig = tnint(tempo_log10(rg));
  int n = tempo_decade(rg, nig);
  int v = (int)(rg / tpowi(10.0f, n)) + 10 * (n - PI(nig2)) - (n - PI(nig2));
  *idx_g = imax(1, imin(v, PI(ntb_g)));

  lamg = 1.f / ilamg;
  lam_exp = lamg * tempo_pow((PA2(cgg, 3, 1) * PS(ogg2) * PS(ogg1)), PS(bm_g));
  n0_exp = PS(ogg1) * rg / PA1(am_g, idx) * tempo_pow(lam_exp, PA2(cge, 1, 1));
  nig = tnint(tempo_log10(n0_exp));
  n = tempo_decade(n0_exp, nig);
  v = (int)(n0_exp / tpowi(10.0f, n)) + 10 * (n - PI(nig3)) - (n - PI(nig3));
  *idx_g1 = imax(1, imin(v, PI(ntb_g1)));
}

// main.F90:2557-2575
TEMPO_HDN inline void get_cloud_table_index(const TempoParams& P, ad_t rc, ad_t nc,
                                            TSP<int> idx_c, TSP<int> idx_n) {
  int nic = tnint(tempo_log10(rc));
  int n = tempo_decade(rc, nic);
  int v = (int)(rc / tpowi(10.0f, n)) + 10 * (n - PI(nic2)) - (n - PI(nic2));
  *idx_c = imax(1, imin(v, PI(ntb_c)));

  v = tnint(1.0f + (float)PI(nbc) * tempo_log(nc / PA1(t_nc, 1)) / PS(nic1));
  *idx_n = imax(1, imin(v, PI(nbc)));
}

// main.F90:2578-2601
TEMPO_HDN inline void get_ice_table_index(const TempoParams& P, ad_t ri, ad_t ni,
                                          TSP<int> idx_i, TSP<int> idx_i1) {
  int nii = tnint(tempo_log10(ri));
  int n = tempo_decade(ri, nii);
  int v = (int)(ri / tpowi(10.0f, n)) + 10 * (n - PI(nii2)) - (n - PI(nii2));
  *idx_i = imax(1, imin(v, PI(ntb_i)));

  nii = tnint(tempo_log10(ni));
  n = tempo_decade(ni, nii);
  v = (int)(ni / tpowi(10.0f, n)) + 10 * (n - PI(nii3)) - (n - PI(nii3));
  *idx_i1 = imax(1, imin(v, PI(ntb_i1)));
}

// main.F90:2802-2821
TEMPO_HDN inline void get_in_table_index(const TempoParams& P, ad_t xni, TSP<int> idx_in) {
  if (xni > PA1(nt_in, 1)) {
    int niin = tnint(tempo_log10(xni));
    int n = tempo_decade(xni, niin);
    int v = (int)(xni / tpowi(10.0f, n)) + 10 * (n - PI(niin2)) - (n - PI(niin2));
    *idx_in = imax(1, imin(v, PI(ntb_in)));
  } else {
    *idx_in = 1;
  }
}

// ---------------------------------------------------------------------------
// nucleation / activation functions
// ---------------------------------------------------------------------------

// v3.2.5 main.F90:2472-2499.f  The caller passes supersaturation, so
// delta_aw = ssatw + 1 - a_w_i (v3.2.0 #48 Koop bug fix).
TEMPO_HDN inline ad_t koop_nucleation(const TempoParams& P, const TempoCtx& C, ad_t temp,
                                        ad_t ssatw, ad_t naero) {
  ad_t xni, mu_diff, a_w_i, delta_aw, log_j_rate, j_rate, prob_h;
  xni = 0.0f;
  mu_diff = 210368.0f + (131.438f * temp) - (3.32373e6f / temp) - (41729.1f * tempo_log(temp));
  a_w_i = tempo_exp(mu_diff / (PS(r_uni) * temp));
  delta_aw = ssatw + 1.0f - a_w_i;
  log_j_rate = -906.7f + (8502.0f * delta_aw) - (26924.0f * delta_aw * delta_aw)
             + (29180.0f * delta_aw * delta_aw * delta_aw);
  log_j_rate = tmin(20.0f, log_j_rate);
  j_rate = tempo_pow(10.0f, log_j_rate);
  prob_h = tmin(1.0f - tempo_exp(-j_rate * PS(ar_volume) * C.global_dt), 1.0f);
  if (prob_h > 0.0f) {
    xni = tmin(prob_h * naero, 1000.e3f);
  }
  return tmax(0.0f, xni);
}

// main.F90:2166-2244.f  land is the optional Fortran dummy (nullptr = absent).
TEMPO_HDN inline ad_t activate_cloud_number(const TempoParams& P, ad_t temp, ad_t w1d,
                                              ad_t nwfa, TSP<const int> land) {
  ad_t n_local, w_local;
  ad_t a, b, c, d, t, u, x1, x2, y1, y2, nx, wy, fraction;
  ad_t lower_lim_nuc_frac;
  int i, j, k, l, m, n;
  const int ntb_arc = PI(ntb_arc), ntb_arw = PI(ntb_arw), ntb_art = PI(ntb_art);

  n_local = nwfa * 1.e-6f;
  if (n_local >= PA1(ta_na, ntb_arc)) {
    n_local = PA1(ta_na, ntb_arc) - 1.0f;
  } else if (n_local <= PA1(ta_na, 1)) {
    n_local = PA1(ta_na, 1) + 1.0f;
  }
  // Fortran DO: without an exit n ends at ntb_arc+1.f
  for (n = 2; n <= ntb_arc; ++n) {
    if (n_local >= PA1(ta_na, n - 1) && n_local < PA1(ta_na, n)) break;
  }
  i = n;
  x1 = tempo_log(PA1(ta_na, i - 1));
  x2 = tempo_log(PA1(ta_na, i));

  w_local = w1d;
  if (w_local >= PA1(ta_ww, ntb_arw)) {
    w_local = PA1(ta_ww, ntb_arw) - 1.0f;
  } else if (w_local <= PA1(ta_ww, 1)) {
    w_local = PA1(ta_ww, 1) + 0.001f;
  }
  for (n = 2; n <= ntb_arw; ++n) {
    if (w_local >= PA1(ta_ww, n - 1) && w_local < PA1(ta_ww, n)) break;
  }
  j = n;
  y1 = tempo_log(PA1(ta_ww, j - 1));
  y2 = tempo_log(PA1(ta_ww, j));

  k = imax(1, imin(tnint((temp - PA1(ta_tk, 1)) * 0.1f) + 1, ntb_art));

  l = 3;
  m = 2;

  lower_lim_nuc_frac = 0.f;
  if (land != nullptr) {
    if (*land == 1) {
      lower_lim_nuc_frac = 0.f;
    } else if (*land == 0) {
      lower_lim_nuc_frac = 0.15f;
    } else {
      lower_lim_nuc_frac = 0.15f;
    }
  }

  a = PA5(tnccn_act, i - 1, j - 1, k, l, m);
  b = PA5(tnccn_act, i, j - 1, k, l, m);
  c = PA5(tnccn_act, i, j, k, l, m);
  d = PA5(tnccn_act, i - 1, j, k, l, m);
  nx = tempo_log(n_local);
  wy = tempo_log(w_local);
  t = (nx - x1) / (x2 - x1);
  u = (wy - y1) / (y2 - y1);

  fraction = (1.0f - t) * (1.0f - u) * a + t * (1.0f - u) * b + t * u * c + (1.0f - t) * u * d;
  fraction = tmax(fraction, lower_lim_nuc_frac);

  return nwfa * fraction;
}

// main.F90:2786-2799
TEMPO_HDN inline ad_t demott_nucleation(const TempoParams& P, ad_t tempc, ad_t rho,
                                          ad_t nifa) {
  ad_t xni, nifa_cc;
  xni = 0.0f;
  nifa_cc = tmax(0.5f, nifa * PS(rho_not0) * 1.e-6f / rho);
  xni = (5.94e-5f * tempo_pow((-tempc), 3.33f)) * tempo_pow(nifa_cc, ((-0.0264f * (tempc)) + 0.0033f));
  xni = xni * rho / PS(rho_not0) * 1000.0f;
  return tmax(0.0f, xni);
}

// ---------------------------------------------------------------------------
// condensation / evaporation
// ---------------------------------------------------------------------------

// v3.2.5 main.F90:2284-2361.f  nwfa1d and ncsave are optional (nullptr = absent).
TEMPO_HDN inline void cloud_condensation(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rho, TSP<const ad_t> temp, TSP<const ad_t> w1d, TSP<const ad_t> ssatw,
    TSP<const ad_t> lvap, TSP<const ad_t> tcond, TSP<const ad_t> diffu, TSP<const ad_t> lvt2,
    TSP<const ad_t> nwfa1d, TSP<const ad_t> nwfa, TSP<const ad_t> ncsave, TSP<const ad_t> qv,
    TSP<const ad_t> qvs, TSP<const bool> l_qc, TSP<const ad_t> rc, TSP<const ad_t> nc, TempoTend& T) {
  ad_t clap, fcd, dfcd, xrc, xnc, orho, tempc, otemp, rvs, rvs_p, rvs_pp, gamsc, alphsc,
      xsat, t1_evap;
  ad_t dc_star;
  int idx_d, idx_n, idx_c;
  const ad_t orv = PS(orv), pi = PS(pi);
  for (int k = 1; k <= nz; ++k) {
    // v3.0.5 #29: CYCLE (v3.0.3 returned, leaving the rest of the column).
    if (fabs(ssatw[k]) < PS(eps)) continue;

    orho = 1.0f / rho[k];
    clap = (qv[k] - qvs[k]) / (1.0f + lvt2[k] * qvs[k]);
    for (int n = 1; n <= 3; ++n) {
      fcd = qvs[k] * tempo_exp(lvt2[k] * clap) - qv[k] + clap;
      dfcd = qvs[k] * lvt2[k] * tempo_exp(lvt2[k] * clap) + 1.0f;
      clap = clap - fcd / dfcd;
    }
    xrc = rc[k] + clap * rho[k];
    xnc = 0.0f;

    if (xrc > PS(r1)) {
      T.prw_vcd[k] = clap * C.global_inverse_dt;

      if (clap > PS(eps)) {
        if (nwfa1d != nullptr) {
          xnc = tmax(PS(nt_c_min), activate_cloud_number(P, temp[k], w1d[k], nwfa[k], nullptr));
        } else if (ncsave != nullptr) {
          xnc = ncsave[k];
        } else {
          xnc = PS(nt_c_l);
        }
        T.pnc_wcd[k] = 0.5f * (xnc - nc[k] + fabs(xnc - nc[k])) * C.global_inverse_dt * orho;
      } else if (l_qc[k] && ssatw[k] < -1.e-6f && clap < -PS(eps)) {
        tempc = temp[k] - PS(t0);
        otemp = 1.0f / temp[k];
        rvs = rho[k] * qvs[k];
        rvs_p = rvs * otemp * (lvap[k] * otemp * orv - 1.0f);
        rvs_pp = rvs * (otemp * (lvap[k] * otemp * orv - 1.0f) * otemp * (lvap[k] * otemp * orv - 1.0f)
               + (-2.0f * lvap[k] * otemp * otemp * otemp * orv) + otemp * otemp);
        gamsc = lvap[k] * diffu[k] / tcond[k] * rvs_p;
        alphsc = 0.5f * (gamsc / (1.0f + gamsc)) * (gamsc / (1.0f + gamsc)) * rvs_pp / rvs_p * rvs / rvs_p;
        alphsc = tmax(1.e-9f, alphsc);
        xsat = ssatw[k];
        if (fabs(xsat) < 1.e-9f) xsat = 0.0f;
        t1_evap = 2.0f * pi * (1.0f - alphsc * xsat + 2.0f * alphsc * alphsc * xsat * xsat
                - 5.0f * alphsc * alphsc * alphsc * xsat * xsat * xsat) / (1.0f + gamsc);

        dc_star = sqrt(-2.0f * C.global_dt * t1_evap / (2.0f * pi) * 4.0f * diffu[k] * ssatw[k] * rvs
                       / PS(rho_w));
        idx_d = imax(1, imin((int)(1.e6f * dc_star), PI(nbc)));
        get_cloud_table_index(P, rc[k], nc[k], &idx_c, &idx_n);

        T.prw_vcd[k] = tmax(-rc[k] * 0.99f * orho * C.global_inverse_dt, T.prw_vcd[k]);
        T.pnc_wcd[k] = tmax(-nc[k] * 0.99f * orho * C.global_inverse_dt,
                            -PA3(tnc_wev, idx_d, idx_c, idx_n) * orho * C.global_inverse_dt);
      }
    } else {
      T.prw_vcd[k] = -rc[k] * orho * C.global_inverse_dt;
      T.pnc_wcd[k] = -nc[k] * orho * C.global_inverse_dt;
    }
  }
}

// main.F90:2029-2090
TEMPO_HDN inline void rain_evaporation(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rho, TSP<const ad_t> temp, TSP<const ad_t> ssatw, TSP<const ad_t> lvap,
    TSP<const ad_t> tcond, TSP<const ad_t> diffu, TSP<const ad_t> vsc2, TSP<const ad_t> rhof2,
    TSP<const ad_t> qv, TSP<const ad_t> qvs, TSP<const bool> l_qr, TSP<const ad_t> rr,
    TSP<const ad_t> nr, TSP<const ad_t> ilamr, TempoTend& T) {
  ad_t orho, tempc, otemp, rvs, rvs_p, rvs_pp, gamsc, alphsc, xsat, t1_evap, rate_max,
      eva_factor;
  ad_t lamr, n0_r;
  const ad_t orv = PS(orv), pi = PS(pi);
  for (int k = 1; k <= nz; ++k) {
    if (l_qr[k]) {
      if ((ssatw[k] < -PS(eps)) && T.prw_vcd[k] <= 0.0f) {
        orho = 1.0f / rho[k];
        tempc = temp[k] - PS(t0);
        otemp = 1.0f / temp[k];
        rvs = rho[k] * qvs[k];
        rvs_p = rvs * otemp * (lvap[k] * otemp * orv - 1.0f);
        rvs_pp = rvs * (otemp * (lvap[k] * otemp * orv - 1.0f) * otemp * (lvap[k] * otemp * orv - 1.0f)
               + (-2.0f * lvap[k] * otemp * otemp * otemp * orv) + otemp * otemp);
        gamsc = lvap[k] * diffu[k] / tcond[k] * rvs_p;
        alphsc = 0.5f * (gamsc / (1.0f + gamsc)) * (gamsc / (1.0f + gamsc)) * rvs_pp / rvs_p * rvs / rvs_p;
        alphsc = tmax(1.e-9f, alphsc);
        xsat = tmin(-1.e-9f, ssatw[k]);
        t1_evap = 2.0f * pi * (1.0f - alphsc * xsat + 2.0f * alphsc * alphsc * xsat * xsat
                - 5.0f * alphsc * alphsc * alphsc * xsat * xsat * xsat) / (1.0f + gamsc);

        if (qv[k] / qvs[k] < 0.95f && rr[k] * orho <= 1.e-8f) {
          T.prv_rev[k] = rr[k] * orho * C.global_inverse_dt;
        } else {
          lamr = 1.0f / ilamr[k];
          n0_r = nr[k] * PS(org2) * tempo_pow(lamr, PA1(cre, 2));
          T.prv_rev[k] = t1_evap * diffu[k] * (-ssatw[k]) * n0_r * rvs
                       * (PS(t1_qr_ev) * tempo_pow(ilamr[k], PA1(cre, 10))
                          + PS(t2_qr_ev) * vsc2[k] * rhof2[k]
                            * (tempo_pow((lamr + 0.5f * PS(fv_r)), (-PA1(cre, 11)))));
          rate_max = tmin((rr[k] * orho * C.global_inverse_dt), (qvs[k] - qv[k]) * C.global_inverse_dt);
          T.prv_rev[k] = tmin(rate_max, T.prv_rev[k] * orho);
          if (T.prr_gml[k] > 0.0f) {
            eva_factor = tmin(1.0f, 0.01f + (0.99f - 0.01f) * (tempc / 20.0f));
            T.prv_rev[k] = T.prv_rev[k] * eva_factor;
          }
        }
        T.pnr_rev[k] = tmin(nr[k] * 0.99f * orho * C.global_inverse_dt, T.prv_rev[k] * nr[k] / rr[k]);
      }
    }
  }
}

// main.F90:2093-2133.f  nc1d and ncsave are optional (nullptr = absent).
TEMPO_HDN inline void freeze_cloud_melt_ice(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> temp, TSP<const ad_t> rho, TSP<const ad_t> ocp, TSP<const ad_t> lvap,
    TSP<const ad_t> qi1d, TSP<const ad_t> ni1d, TSP<ad_t> qiten, TSP<ad_t> niten,
    TSP<const ad_t> qc1d, TSP<const ad_t> nc1d, TSP<ad_t> qcten, TSP<ad_t> ncten, TSP<ad_t> tten,
    TSP<const ad_t> ncsave) {
  ad_t xri, xrc, lfus2, xnc;
  for (int k = 1; k <= nz; ++k) {
    xri = tmax(0.0f, qi1d[k] + qiten[k] * C.global_dt);
    if ((temp[k] > PS(t0)) && (xri > 0.0f)) {
      qcten[k] = qcten[k] + xri * C.global_inverse_dt;
      ncten[k] = ncten[k] + ni1d[k] * C.global_inverse_dt;
      qiten[k] = qiten[k] - xri * C.global_inverse_dt;
      niten[k] = -ni1d[k] * C.global_inverse_dt;
      tten[k] = tten[k] - PS(lfus) * ocp[k] * xri * C.global_inverse_dt;
    }
    xrc = tmax(0.0f, qc1d[k] + qcten[k] * C.global_dt);
    if ((temp[k] < PS(hgfrz)) && (xrc > 0.0f)) {
      lfus2 = PS(lsub) - lvap[k];
      if (nc1d != nullptr) {
        xnc = nc1d[k] + ncten[k] * C.global_dt;
      } else if (ncsave != nullptr) {
        xnc = ncsave[k] / rho[k] + ncten[k] * C.global_dt;
      } else {
        xnc = PS(nt_c_l) / rho[k] + ncten[k] * C.global_dt;
      }
      qiten[k] = qiten[k] + xrc * C.global_inverse_dt;
      niten[k] = niten[k] + xnc * C.global_inverse_dt;
      qcten[k] = qcten[k] - xrc * C.global_inverse_dt;
      ncten[k] = ncten[k] - xnc * C.global_inverse_dt;
      tten[k] = tten[k] + lfus2 * ocp[k] * xrc * C.global_inverse_dt;
    }
  }
}

// ---------------------------------------------------------------------------
// warm rain, riming, collection
// ---------------------------------------------------------------------------

// main.F90:2247-2322
TEMPO_HDN inline void warm_rain(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rhof, TSP<const bool> l_qc, TSP<const ad_t> rc, TSP<const ad_t> nc,
    TSP<const ad_t> ilamc, TSP<const ad_t> mvd_c, TSP<const bool> l_qr, TSP<const ad_t> rr,
    TSP<const ad_t> nr, TSP<const ad_t> mvd_r, TempoTend& T) {
  ad_t lamr, lamc, n0_r;
  ad_t ef_rr, dc_g, dc_b, xdc, zeta1, zeta, taud, tau, ef_rw;
  int nu_c, idx;
  const ad_t d0r = PS(d0r), d0c = PS(d0c), am_r = PS(am_r);
  for (int k = 1; k <= nz; ++k) {
    if (l_qr[k]) {
      if (mvd_r[k] > d0r) {
        ef_rr = tmax(-0.1f, 1.0f - tempo_exp(2300.0f * (mvd_r[k] - 1950.0e-6f)));
        T.pnr_rcr[k] = ef_rr * 2.0f * nr[k] * rr[k];
      }
    }

    if (l_qc[k]) {
      if (rc[k] > 0.01e-3f) {
        nu_c = get_nuc(P, nc[k]);
        lamc = 1.0f / ilamc[k];
        xdc = tmax(d0c * 1.e6f, (tempo_pow((rc[k] / (am_r * nc[k])), PS(obmr))) * 1.e6f);
        dc_g = (tempo_pow((PA2(ccg, 3, nu_c) * PA1(ocg2, nu_c)), PS(obmr)) / lamc) * 1.e6f;
        dc_b = tempo_pow((xdc * xdc * xdc * dc_g * dc_g * dc_g - xdc * xdc * xdc * xdc * xdc * xdc),
                   (1.0f / 6.0f));
        zeta1 = 0.5f * ((6.25e-6f * xdc * dc_b * dc_b * dc_b - 0.4f)
                       + fabs(6.25e-6f * xdc * dc_b * dc_b * dc_b - 0.4f));
        zeta = 0.027f * rc[k] * zeta1;
        taud = 0.5f * ((0.5f * dc_b - 7.5f) + fabs(0.5f * dc_b - 7.5f)) + PS(r1);
        tau = 3.72f / (rc[k] * taud);
        T.prr_wau[k] = zeta / tau;
        T.prr_wau[k] = tmin(rc[k] * C.global_inverse_dt, T.prr_wau[k]);
        T.pnr_wau[k] = T.prr_wau[k] / (am_r * nu_c * PS(autocon_nr_factor) * d0r * d0r * d0r);
        T.pnc_wau[k] = tmin(nc[k] * C.global_inverse_dt,
                            T.prr_wau[k] / (am_r * mvd_c[k] * mvd_c[k] * mvd_c[k]));
      }
    }

    if (l_qr[k] && l_qc[k]) {
      if (mvd_r[k] > d0r && mvd_c[k] > d0c) {
        lamr = (3.0f + PS(mu_r) + 0.672f) / mvd_r[k];
        idx = 1 + (int)(PI(nbr) * tempo_log(mvd_r[k] / PA1(dr, 1)) / tempo_log(PA1(dr, PI(nbr)) / PA1(dr, 1)));
        idx = imin(idx, PI(nbr));
        ef_rw = PA2(t_efrw, idx, (int)(mvd_c[k] * 1.e6f));
        n0_r = nr[k] * PS(org2) * tempo_pow(lamr, PA1(cre, 2));
        T.prr_rcw[k] = rhof[k] * PS(t1_qr_qc) * ef_rw * rc[k] * n0_r
                     * (tempo_pow((lamr + PS(fv_r)), (-PA1(cre, 9))));
        T.prr_rcw[k] = tmin(rc[k] * C.global_inverse_dt, T.prr_rcw[k]);
        T.pnc_rcw[k] = rhof[k] * PS(t1_qr_qc) * ef_rw * nc[k] * n0_r
                     * (tempo_pow((lamr + PS(fv_r)), (-PA1(cre, 9))));
        T.pnc_rcw[k] = tmin(nc[k] * C.global_inverse_dt, T.pnc_rcw[k]);
      }
    }
  }
}

// v3.2.5 main.F90:2662-2810.f  vtboost is intent(out).
TEMPO_HDN inline void riming(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> temp, TSP<const ad_t> rhof, TSP<const ad_t> visco, TSP<const bool> l_qc,
    TSP<const ad_t> rc, TSP<const ad_t> nc, TSP<const ad_t> ilamc, TSP<const ad_t> mvd_c,
    TSP<const bool> l_qs, TSP<const ad_t> rs, TSP<const ad_t> smo0, TSP<const ad_t> smob,
    TSP<const ad_t> smoc, TSP<const ad_t> smoe, TSP<ad_t> vtboost, TSP<const bool> l_qg,
    TSP<const ad_t> rg, TSP<const ad_t> ng, TSP<const ad_t> ilamg, TSP<const int> idx,
    TSP<const bool> l_qh, TSP<const ad_t> rh, TSP<const ad_t> nh, TSP<const ad_t> ilamh, TempoTend& T) {
  ad_t xds, xdg, n0_g, lamc, xdh, n0_h;
  ad_t ef_sw, vtg, stoke_g, const_ri, tempc, rime_dens, ef_gw, ef_hw;
  ad_t t1_qg_qc, r_frac, g_frac, vts, tf, snow_dens_frac, t1_qh_qc;
  const int nrhg = PI(nrhg);
  int idxs, nu_c;
  const ad_t t0 = PS(t0), eps = PS(eps), mtl = PS(meters3_to_liters);
  for (int k = 1; k <= nz; ++k) {
    tempc = temp[k] - t0;
    vtboost[k] = 1.0f;
    if (l_qc[k] && l_qs[k]) {
      nu_c = get_nuc(P, nc[k]);
      lamc = 1.0f / ilamc[k];
      (void)nu_c;
      (void)lamc;
      xds = smoc[k] / smob[k];
      if ((mvd_c[k] > PS(d0c)) && (xds > PS(d0s))) {
        idxs = 1 + (int)(PI(nbs) * tempo_log(xds / PA1(ds, 1)) / tempo_log(PA1(ds, PI(nbs)) / PA1(ds, 1)));
        idxs = imin(idxs, PI(nbs));
        ef_sw = PA2(t_efsw, idxs, (int)(mvd_c[k] * 1.e6f));
        T.prs_scw[k] = rhof[k] * PS(t1_qs_qc) * ef_sw * rc[k] * smoe[k];
        T.prs_scw[k] = tmin(rc[k] * C.global_inverse_dt, T.prs_scw[k]);
        T.pnc_scw[k] = rhof[k] * PS(t1_qs_qc) * ef_sw * nc[k] * smoe[k];
        T.pnc_scw[k] = tmin(nc[k] * C.global_inverse_dt, T.pnc_scw[k]);

        if (temp[k] < t0) {
          if (T.prs_scw[k] > PS(rime_threshold) * T.prs_sde[k] && T.prs_sde[k] > eps) {
            r_frac = tmin(30.0f, T.prs_scw[k] / T.prs_sde[k]);
            g_frac = tmin(PS(rime_conversion), 0.15f + (r_frac - 2.0f) * .028f);
            vtboost[k] = tmin(1.5f, 1.1f + (r_frac - 2.f) * .014f);
            T.prg_scw[k] = g_frac * T.prs_scw[k];
            T.png_scw[k] = T.prg_scw[k] * smo0[k] / rs[k];
            vts = PS(av_s) * tempo_pow(xds, PS(bv_s)) * tempo_exp(-PS(fv_s) * xds);
            const_ri = -1.0f * (mvd_c[k] * 0.5e6f) * vts / tmin(-0.1f, tempc);
            const_ri = tmax(0.1f, tmin(const_ri, 10.0f));
            rime_dens = (0.051f + 0.114f * const_ri - 0.0055f * const_ri * const_ri) * 1000.0f;
            if (rime_dens < 150.0f) {
              g_frac = 0.0f;
              T.prg_scw[k] = 0.0f;
              T.png_scw[k] = 0.0f;
            }
            snow_dens_frac = tmin(1.0f, tmax(0.0f, rs[k] * C.global_inverse_dt
                                  / (rs[k] * C.global_inverse_dt + T.prg_scw[k])));
            T.pbg_scw[k] = mtl * T.prg_scw[k]
                         / (PS(rho_s) * snow_dens_frac + rime_dens * (1.0f - snow_dens_frac));
            T.prs_scw[k] = (1.0f - g_frac) * T.prs_scw[k];
          }
        }
      }
    }

    // hail collecting cloud water (v3.2.0 #48)
    if (l_qh[k] && l_qc[k]) {
      if (rh[k] >= PA1(r_g, 1) && mvd_c[k] > PS(d0c)) {
        xdh = (PS(bm_g) + PS(mu_g) + 1.0f) * ilamh[k];
        if (xdh > PS(d0g)) {
          ef_hw = 0.95f;
          t1_qh_qc = PS(pi) * .25f * PA1(av_g, nrhg) * PA2(cgg, 9, nrhg);
          n0_h = nh[k] / ilamh[k];
          T.prh_hcw[k] = rhof[k] * t1_qh_qc * ef_hw * rc[k] * n0_h * tempo_pow(ilamh[k], PA2(cge, 9, nrhg));
          T.pnc_hcw[k] = rhof[k] * t1_qh_qc * ef_hw * nc[k] * n0_h * tempo_pow(ilamh[k], PA2(cge, 9, nrhg));
          T.pnc_hcw[k] = tmin(nc[k] * C.global_inverse_dt, T.pnc_hcw[k]);
        }
      }
    }

    if (l_qc[k] && l_qg[k]) {
      if (rg[k] >= PA1(r_g, 1) && mvd_c[k] > PS(d0c)) {
        xdg = (PS(bm_g) + PS(mu_g) + 1.0f) * ilamg[k];
        vtg = rhof[k] * PA1(av_g, idx[k]) * PA2(cgg, 6, idx[k]) * PS(ogg3)
            * tempo_pow(ilamg[k], PA1(bv_g, idx[k]));
        stoke_g = mvd_c[k] * mvd_c[k] * vtg * PS(rho_w) / (9.0f * visco[k] * xdg);
        const_ri = -1.0f * (mvd_c[k] * 0.5e6f) * vtg / tmin(-0.1f, tempc);
        const_ri = tmax(0.1f, tmin(const_ri, 10.0f));
        rime_dens = (0.051f + 0.114f * const_ri - 0.0055f * const_ri * const_ri) * 1000.0f;
        if (xdg > PS(d0g)) {
          // Fortran quirk: ef_gw is undefined when stoke_g is NaN; 0 here.
          ef_gw = 0.0f;
          if (stoke_g >= 0.4f && stoke_g <= 10.0f) {
            ef_gw = 0.55f * tempo_log10(2.51f * stoke_g);
          } else if (stoke_g < 0.4f) {
            ef_gw = 0.0f;
          } else if (stoke_g > 10.0f) {
            ef_gw = 0.77f;
          }
          if (temp[k] > t0)
            ef_gw = ef_gw * tmin(tmax(tempo_pow(10.0f, (-0.33f * (temp[k] - t0))), 0.1f), 1.0f);
          t1_qg_qc = PS(pi) * .25f * PA1(av_g, idx[k]) * PA2(cgg, 9, idx[k]);
          n0_g = ng[k] * PS(ogg2) * tempo_pow((1.0f / ilamg[k]), PA2(cge, 2, 1));
          T.prg_gcw[k] = rhof[k] * t1_qg_qc * ef_gw * rc[k] * n0_g * tempo_pow(ilamg[k], PA2(cge, 9, idx[k]));
          T.pnc_gcw[k] = rhof[k] * t1_qg_qc * ef_gw * nc[k] * n0_g * tempo_pow(ilamg[k], PA2(cge, 9, idx[k]));
          T.pnc_gcw[k] = tmin(nc[k] * C.global_inverse_dt, T.pnc_gcw[k]);
          if (temp[k] < t0) T.pbg_gcw[k] = mtl * T.prg_gcw[k] / rime_dens;

          if (temp[k] < t0) {
            if (T.prg_gcw[k] > eps && tempc > -8.0f) {
              tf = 0.0f;
              if (tempc >= -5.0f && tempc < -3.0f) {
                tf = 0.5f * (-3.0f - tempc);
              } else if (tempc > -8.0f && tempc < -5.0f) {
                tf = 0.33333333f * (8.0f + tempc);
              }
              T.pni_ihm[k] = 3.5e8f * tf * T.prg_gcw[k];
              T.pri_ihm[k] = PS(xm0i) * T.pni_ihm[k];
              T.prs_ihm[k] = T.prs_scw[k] / (T.prs_scw[k] + T.prg_gcw[k]) * T.pri_ihm[k];
              T.prg_ihm[k] = T.prg_gcw[k] / (T.prs_scw[k] + T.prg_gcw[k]) * T.pri_ihm[k];
            }
          }
        }
      }
    }
  }
}

// main.F90:2604-2692
TEMPO_HDN inline void rain_snow_rain_graupel(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> temp, TSP<const bool> l_qr, TSP<const ad_t> rr, TSP<const ad_t> nr,
    TSP<const ad_t> ilamr, TSP<const bool> l_qs, TSP<const ad_t> rs, TSP<const bool> l_qg,
    TSP<const ad_t> rg, TSP<const ad_t> ng, TSP<const ad_t> ilamg, TSP<const int> idx,
    TSP<const bool> l_qh, TSP<const ad_t> rh, TSP<const ad_t> ilamh, TempoTend& T) {
  int idx_r, idx_r1, idx_s, idx_t, idx_g, idx_g1, idx_h, idx_h1;
  const ad_t t0 = PS(t0), mtl = PS(meters3_to_liters);
  const int nrhg = PI(nrhg);
  for (int k = 1; k <= nz; ++k) {
    if (l_qr[k] && l_qs[k]) {
      if (rr[k] >= PA1(r_r, 1) && rs[k] >= PA1(r_s, 1)) {
        get_temperature_table_index(P, temp[k], &idx_t);
        get_rain_table_index(P, rr[k], ilamr[k], &idx_r, &idx_r1);
        get_snow_table_index(P, rs[k], &idx_s);
#define TQS(tab) PA4(tab, idx_s, idx_t, idx_r1, idx_r)
        if (temp[k] < t0) {
          T.prr_rcs[k] = -(TQS(tmr_racs2) + TQS(tcr_sacr2) + TQS(tmr_racs1) + TQS(tcr_sacr1));
          T.prs_rcs[k] = TQS(tmr_racs2) + TQS(tcr_sacr2) - TQS(tcs_racs1) - TQS(tms_sacr1);
          T.prg_rcs[k] = TQS(tmr_racs1) + TQS(tcr_sacr1) + TQS(tcs_racs1) + TQS(tms_sacr1);
          ad_t rcs_scale = 1.0f;
          if (C.rain_snow_closed_flag) {
            // gpuwm 3.0.8 closed collection: one factor for the three parts, so rain + snow + graupel
            // stays zero.  Its derivative is carried: the factor is floor / rate where a cap binds.
            rcs_scale = tempo_cap_scale(rcs_scale, T.prr_rcs[k], -rr[k] * C.global_inverse_dt);
            rcs_scale = tempo_cap_scale(rcs_scale, T.prs_rcs[k], -rs[k] * C.global_inverse_dt);
            rcs_scale = tempo_cap_scale(rcs_scale, -T.prg_rcs[k], -(rr[k] + rs[k]) * C.global_inverse_dt);
            T.prr_rcs[k] = T.prr_rcs[k] * rcs_scale;
            T.prs_rcs[k] = T.prs_rcs[k] * rcs_scale;
            T.prg_rcs[k] = T.prg_rcs[k] * rcs_scale;
          } else {
          T.prr_rcs[k] = tmax(-rr[k] * C.global_inverse_dt, T.prr_rcs[k]);
          T.prs_rcs[k] = tmax(-rs[k] * C.global_inverse_dt, T.prs_rcs[k]);
          T.prg_rcs[k] = tmin((rr[k] + rs[k]) * C.global_inverse_dt, T.prg_rcs[k]);
          }
          T.pnr_rcs[k] = TQS(tnr_racs1) + TQS(tnr_racs2) + TQS(tnr_sacr1) + TQS(tnr_sacr2);
          if (C.rain_snow_closed_flag) T.pnr_rcs[k] = T.pnr_rcs[k] * rcs_scale;
          T.pnr_rcs[k] = tmin(nr[k] * C.global_inverse_dt, T.pnr_rcs[k]);
          // v3.2.0 #48: graupel number from the racs1 + sacr1 parts only, and
          // frozen-drop volume at rho_g(nrhg) instead of rho_i.
          T.png_rcs[k] = TQS(tnr_racs1) + TQS(tnr_sacr1);
          if (C.rain_snow_closed_flag) T.png_rcs[k] = T.png_rcs[k] * rcs_scale;
          T.png_rcs[k] = tmin(nr[k] * C.global_inverse_dt, T.png_rcs[k]);
          T.pbg_rcs[k] = mtl * T.prg_rcs[k] / PA1(rho_g, nrhg);
        } else {
          T.prs_rcs[k] = -TQS(tcs_racs1) - TQS(tms_sacr1) + TQS(tmr_racs2) + TQS(tcr_sacr2);
          T.prs_rcs[k] = tmax(-rs[k] * C.global_inverse_dt, T.prs_rcs[k]);
          T.prr_rcs[k] = -T.prs_rcs[k];
        }
#undef TQS
      }
    }

    if (l_qr[k] && l_qg[k]) {
      if (rr[k] >= PA1(r_r, 1) && rg[k] >= PA1(r_g, 1)) {
        get_temperature_table_index(P, temp[k], &idx_t);
        get_rain_table_index(P, rr[k], ilamr[k], &idx_r, &idx_r1);
        get_graupel_table_index(P, rg[k], ilamg[k], idx[k], &idx_g, &idx_g1);
#define TQG(tab) PA5(tab, idx_g1, idx_g, idx[k], idx_r1, idx_r)
        if (temp[k] < t0) {
          T.prg_rcg[k] = TQG(tmr_racg) + TQG(tcr_gacr);
          T.prg_rcg[k] = tmin(rr[k] * C.global_inverse_dt, T.prg_rcg[k]);
          T.prr_rcg[k] = -T.prg_rcg[k];
          T.pnr_rcg[k] = TQG(tnr_racg) + TQG(tnr_gacr);
          T.pnr_rcg[k] = tmin(nr[k] * C.global_inverse_dt, T.pnr_rcg[k]);
          T.pbg_rcg[k] = mtl * T.prg_rcg[k] / PA1(rho_g, nrhg);
        } else {
          T.prr_rcg[k] = TQG(tcg_racg);
          T.prr_rcg[k] = tmin(rg[k] * C.global_inverse_dt, T.prr_rcg[k]);
          T.prg_rcg[k] = -T.prr_rcg[k];
          T.png_rcg[k] = TQG(tnr_racg);
          T.png_rcg[k] = tmin(ng[k] * C.global_inverse_dt, T.png_rcg[k]);
          T.pbg_rcg[k] = mtl * T.prg_rcg[k] / PA1(rho_g, idx[k]);
          T.pnr_rcg[k] = -1.5f * TQG(tnr_gacr);
        }
#undef TQG
      }
    }

    // rain-hail collection (v3.2.0 #48): graupel tables at the densest class
    if (l_qh[k] && l_qr[k]) {
      if (rh[k] >= PA1(r_g, 1)) {
        if (temp[k] < t0) {
          get_temperature_table_index(P, temp[k], &idx_t);
          get_rain_table_index(P, rr[k], ilamr[k], &idx_r, &idx_r1);
          get_graupel_table_index(P, rh[k], ilamh[k], nrhg, &idx_h, &idx_h1);
#define TQH(tab) PA5(tab, idx_h1, idx_h, nrhg, idx_r1, idx_r)
          T.prh_rch[k] = TQH(tmr_racg) + TQH(tcr_gacr);
          T.prh_rch[k] = tmin(rr[k] * C.global_inverse_dt, T.prh_rch[k]);
          T.prr_rch[k] = -T.prh_rch[k];
          T.pnr_rch[k] = TQH(tnr_racg) + TQH(tnr_gacr);
          T.pnr_rch[k] = tmin(nr[k] * C.global_inverse_dt, T.pnr_rch[k]);
#undef TQH
        }
      }
    }
  }
}

// v3.2.5 main.F90:3070-3168.f  nwfa1d and nifa1d are optional (nullptr =
// absent); nwfa and nifa are tempo_main's local number concentrations.
TEMPO_HDN inline void ice_nucleation(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> temp, TSP<const ad_t> rho, TSP<const ad_t> w1d, TSP<const ad_t> qv,
    TSP<const ad_t> qvsi, TSP<const ad_t> ssati, TSP<const ad_t> ssatw, TSP<const ad_t> nwfa1d,
    TSP<const ad_t> nifa1d, TSP<const ad_t> nwfa, TSP<const ad_t> nifa, TSP<const ad_t> ni,
    TSP<const ad_t> ns, TSP<const ad_t> rc, TSP<const ad_t> nc, TSP<const ad_t> rr,
    TSP<const ad_t> nr, TSP<const ad_t> ilamr, TempoTend& T) {
  ad_t rate_max, tempc, xni, xnc, rime_autoconv_ratio;
  (void)w1d;
  int idx_in, idx_r, idx_r1, idx_tc, idx_c, idx_n;
  const ad_t t0 = PS(t0), xm0i = PS(xm0i);
  for (int k = 1; k <= nz; ++k) {
    if (temp[k] < t0) {
      tempc = temp[k] - t0;
      idx_tc = imax(1, imin(tnint(-tempc), 45));
      rate_max = (qv[k] - qvsi[k]) * rho[k] * C.global_inverse_dt * 0.999f;
      if (nifa1d != nullptr) {
        xni = demott_nucleation(P, tempc, rho[k], nifa[k]);
      } else {
        xni = 1.0f * 1000.0f;
      }
      get_in_table_index(P, xni, &idx_in);

      if (rr[k] > PA1(r_r, 1)) {
        get_rain_table_index(P, rr[k], ilamr[k], &idx_r, &idx_r1);
        T.prg_rfz[k] = PA4(tpg_qrfz, idx_r, idx_r1, idx_tc, idx_in) * C.global_inverse_dt;
        T.pri_rfz[k] = PA4(tpi_qrfz, idx_r, idx_r1, idx_tc, idx_in) * C.global_inverse_dt;
        T.pni_rfz[k] = PA4(tni_qrfz, idx_r, idx_r1, idx_tc, idx_in) * C.global_inverse_dt;
        T.pnr_rfz[k] = PA4(tnr_qrfz, idx_r, idx_r1, idx_tc, idx_in) * C.global_inverse_dt;
        T.prg_rfz[k] = tmin(rr[k] * C.global_inverse_dt, T.prg_rfz[k]);
        T.pnr_rfz[k] = tmin(nr[k] * C.global_inverse_dt, T.pnr_rfz[k]);
        T.png_rfz[k] = T.pnr_rfz[k];
        // v3.2.0 #48: fewer frozen drops become graupel the larger the
        // collection rate is against cloud-water autoconversion.
        if (T.prr_wau[k] < PS(eps)) {
          if (T.prh_rch[k] + T.prg_rcg[k] + T.prg_rcs[k] > PS(eps)) {
            T.png_rfz[k] = 0.1f * T.pnr_rfz[k];
          }
        } else {
          rime_autoconv_ratio = (T.prh_rch[k] + T.prg_rcg[k] + T.prg_rcs[k]) / T.prr_wau[k];
          rime_autoconv_ratio = tmax(tmin(rime_autoconv_ratio, 1.f), 0.f);
          T.png_rfz[k] = T.pnr_rfz[k] * tmax(tempo_pow(10.f, (-2.0f * rime_autoconv_ratio)), 0.1f);
        }
      } else if (rr[k] > PS(r1) && temp[k] < PS(hgfrz)) {
        T.pri_rfz[k] = rr[k] * C.global_inverse_dt;
        T.pni_rfz[k] = nr[k] * C.global_inverse_dt;
      }
      T.pbg_rfz[k] = PS(meters3_to_liters) * T.prg_rfz[k] / PA1(rho_g, PI(nrhg));

      if (rc[k] > PA1(r_c, 1)) {
        get_cloud_table_index(P, rc[k], nc[k], &idx_c, &idx_n);
        T.pri_wfz[k] = PA4(tpi_qcfz, idx_c, idx_n, idx_tc, idx_in) * C.global_inverse_dt;
        T.pri_wfz[k] = tmin(rc[k] * C.global_inverse_dt, T.pri_wfz[k]);
        T.pni_wfz[k] = PA4(tni_qcfz, idx_c, idx_n, idx_tc, idx_in) * C.global_inverse_dt;
        T.pni_wfz[k] = tmin3(nc[k] * C.global_inverse_dt, T.pri_wfz[k] / (2.0f * xm0i), T.pni_wfz[k]);
      } else if (rc[k] > PS(r1) && temp[k] < PS(hgfrz)) {
        T.pri_wfz[k] = rc[k] * C.global_inverse_dt;
        T.pni_wfz[k] = nc[k] * C.global_inverse_dt;
      }

      // demott_nuc_tempc = -20 (params.F90:115, v3.2.0)
      if ((ssati[k] >= PS(demott_nuc_ssati)) || (ssatw[k] > PS(eps) && tempc < -20.0f)) {
        if (nifa1d != nullptr) {
          xnc = demott_nucleation(P, tempc, rho[k], nifa[k]);
        } else {
          xnc = tmin(PS(icenuc_max), PS(tno) * tempo_exp(PS(ato) * (t0 - temp[k])));
        }
        xni = ni[k] + (T.pni_rfz[k] + T.pni_wfz[k]) * C.global_dt;
        T.pni_inu[k] = 0.5f * (xnc - xni + fabs(xnc - xni)) * C.global_inverse_dt;
        T.pri_inu[k] = tmin(rate_max, xm0i * T.pni_inu[k]);
        T.pni_inu[k] = T.pri_inu[k] / xm0i;
      }

      // v3.2.3 #51: snow number ns (v3.0.3 used smo0)
      xni = ns[k] + ni[k] + (T.pni_rfz[k] + T.pni_wfz[k] + T.pni_inu[k]) * C.global_dt;
      if (nwfa1d != nullptr) {
        if ((xni <= PS(max_ni)) && (temp[k] < 238.0f) && (ssati[k] >= 0.4f)) {
          xnc = koop_nucleation(P, C, temp[k], ssatw[k], nwfa[k]);
          T.pni_iha[k] = xnc * C.global_inverse_dt;
          T.pri_iha[k] = tmin(rate_max, xm0i * 0.1f * T.pni_iha[k]);
          T.pni_iha[k] = T.pri_iha[k] / (xm0i * 0.1f);
        }
      }
    }
  }
}

// main.F90:2824-2851
TEMPO_HDN inline void get_t1_subl(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rho, TSP<const ad_t> temp, TSP<const ad_t> qvsi, TSP<const ad_t> tcond,
    TSP<const ad_t> diffu, TSP<const ad_t> ssati, TSP<ad_t> t1_subl) {
  ad_t otemp, rvs, rvs_p, rvs_pp, gamsc, alphsc, xsat;
  const ad_t lsub = PS(lsub), orv = PS(orv);
  (void)C;
  for (int k = 1; k <= nz; ++k) {
    otemp = 1.0f / temp[k];
    rvs = rho[k] * qvsi[k];
    rvs_p = rvs * otemp * (lsub * otemp * orv - 1.0f);
    rvs_pp = rvs * (otemp * (lsub * otemp * orv - 1.0f) * otemp * (lsub * otemp * orv - 1.0f)
           + (-2.f * lsub * otemp * otemp * otemp * orv) + otemp * otemp);
    gamsc = lsub * diffu[k] / tcond[k] * rvs_p;
    alphsc = 0.5f * (gamsc / (1.0f + gamsc)) * (gamsc / (1.0f + gamsc)) * rvs_pp / rvs_p * rvs / rvs_p;
    alphsc = tmax(1.e-9f, alphsc);
    xsat = ssati[k];
    if (fabs(xsat) < 1.e-9f) xsat = 0.0f;
    t1_subl[k] = 4.0f * PS(pi) * (1.0f - alphsc * xsat + 2.0f * alphsc * alphsc * xsat * xsat
               - 5.0f * alphsc * alphsc * alphsc * xsat * xsat * xsat) / (1.0f + gamsc);
  }
}

// main.F90:2854-2980
TEMPO_HDN inline void ice_processes(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rhof, TSP<const ad_t> rhof2, TSP<const ad_t> rho, TSP<const ad_t> w1d,
    TSP<const ad_t> temp, TSP<const ad_t> qv, TSP<const ad_t> qvsi, TSP<const ad_t> tcond,
    TSP<const ad_t> diffu, TSP<const ad_t> vsc2, TSP<const ad_t> ssati, TSP<const bool> l_qi,
    TSP<const ad_t> ri, TSP<const ad_t> ni, TSP<const ad_t> ilami, TSP<const bool> l_qs,
    TSP<const ad_t> rs, TSP<const ad_t> smoe, TSP<const ad_t> smof, TSP<const ad_t> smo1,
    TSP<const ad_t> rr, TSP<const ad_t> nr, TSP<const ad_t> ilamr, TSP<const ad_t> mvd_r,
    TSP<const bool> l_qg, TSP<const ad_t> rg, TSP<const ad_t> ng, TSP<const ad_t> ilamg,
    TSP<const int> idx, TSP<const bool> l_qh, TSP<const ad_t> rh, TSP<const ad_t> nh,
    TSP<const ad_t> ilamh, TempoTend& T) {
  ad_t xdi, xmi, oxmi, c_snow, rate_max, otemp, rvs, t2_qg_sd, rime_autoconv_ratio;
  ad_t lamr, n0_r, n0_g, n0_h;
  const int nrhg = PI(nrhg);
  int idx_i, idx_i1;
  ad_t t1_subl[TEMPO_NZP];
  const ad_t t0 = PS(t0), c_cube = PS(c_cube), c_sqrd = PS(c_sqrd);
  const ad_t bm_i = PS(bm_i), mu_i = PS(mu_i), am_i = PS(am_i), d0i = PS(d0i);
  for (int k = 0; k < TEMPO_NZP; ++k) t1_subl[k] = 0.0f;
  get_t1_subl(P, C, nz, rho, temp, qvsi, tcond, diffu, ssati, t1_subl);

  for (int k = 1; k <= nz; ++k) {
    otemp = 1.0f / temp[k];
    rvs = rho[k] * qvsi[k];
    rate_max = (qv[k] - qvsi[k]) * rho[k] * C.global_inverse_dt * 0.999f;

    if (temp[k] < t0) {
      if (l_qi[k]) {
        get_ice_table_index(P, ri[k], ni[k], &idx_i, &idx_i1);
        xdi = tmax(d0i, (bm_i + mu_i + 1.f) * ilami[k]);
        xmi = am_i * tempo_pow(xdi, bm_i);
        oxmi = 1.0f / xmi;
        T.pri_ide[k] = c_cube * t1_subl[k] * diffu[k] * ssati[k] * rvs * PS(oig1) * PA1(cig, 5)
                     * ni[k] * ilami[k];
        if (T.pri_ide[k] < 0.0f) {
          T.pri_ide[k] = tmax3(-ri[k] * C.global_inverse_dt, T.pri_ide[k], rate_max);
          T.pni_ide[k] = T.pri_ide[k] * oxmi;
          T.pni_ide[k] = tmax(-ni[k] * C.global_inverse_dt, T.pni_ide[k]);
        } else {
          T.pri_ide[k] = tmin(T.pri_ide[k], rate_max);
          T.prs_ide[k] = (1.0f - PA2(tpi_ide, idx_i, idx_i1)) * T.pri_ide[k];
          T.pri_ide[k] = PA2(tpi_ide, idx_i, idx_i1) * T.pri_ide[k];
        }

        if ((idx_i == PI(ntb_i)) || (xdi > 5.0f * PS(d0s))) {
          T.prs_iau[k] = ri[k] * .99f * C.global_inverse_dt;
          T.pni_iau[k] = ni[k] * .95f * C.global_inverse_dt;
        } else if (xdi < 0.1f * PS(d0s)) {
          T.prs_iau[k] = 0.0f;
          T.pni_iau[k] = 0.0f;
        } else {
          T.prs_iau[k] = PA2(tps_iaus, idx_i, idx_i1) * C.global_inverse_dt;
          T.prs_iau[k] = tmin(ri[k] * .99f * C.global_inverse_dt, T.prs_iau[k]);
          T.pni_iau[k] = PA2(tni_iaus, idx_i, idx_i1) * C.global_inverse_dt;
          T.pni_iau[k] = tmin(ni[k] * .95f * C.global_inverse_dt, T.pni_iau[k]);
        }

        xdi = tmax(d0i, (bm_i + mu_i + 1.f) * ilami[k]);
        xmi = am_i * tempo_pow(xdi, bm_i);
        oxmi = 1.f / xmi;
        if (rs[k] >= PA1(r_s, 1)) {
          T.prs_sci[k] = PS(t1_qs_qi) * rhof[k] * PS(ef_si) * ri[k] * smoe[k];
          T.pni_sci[k] = T.prs_sci[k] * oxmi;
        }

        if (rr[k] >= PA1(r_r, 1) && mvd_r[k] > 4.0f * xdi) {
          lamr = 1.0f / ilamr[k];
          n0_r = nr[k] * PS(org2) * tempo_pow(lamr, PA1(cre, 2));
          T.pri_rci[k] = rhof[k] * PS(t1_qr_qi) * PS(ef_ri) * ri[k] * n0_r
                       * (tempo_pow((lamr + PS(fv_r)), (-PA1(cre, 9))));
          T.pnr_rci[k] = rhof[k] * PS(t1_qr_qi) * PS(ef_ri) * ni[k] * n0_r
                       * (tempo_pow((lamr + PS(fv_r)), (-PA1(cre, 9))));
          T.pnr_rci[k] = tmin(nr[k] * C.global_inverse_dt, T.pnr_rci[k]);
          T.png_rci[k] = T.pnr_rci[k];
          if (T.prr_wau[k] < PS(eps)) {
            if (T.prh_rch[k] + T.prg_rcg[k] + T.prg_rcs[k] > PS(eps)) {
              T.png_rci[k] = 0.1f * T.pnr_rci[k];
            }
          } else {
            rime_autoconv_ratio = (T.prh_rch[k] + T.prg_rcg[k] + T.prg_rcs[k]) / T.prr_wau[k];
            rime_autoconv_ratio = tmax(tmin(rime_autoconv_ratio, 1.f), 0.f);
            T.png_rci[k] = T.pnr_rci[k] * tmax(tempo_pow(10.f, (-2.0f * rime_autoconv_ratio)), 0.1f);
          }
          T.pni_rci[k] = T.pri_rci[k] * oxmi;
          T.prr_rci[k] = rhof[k] * PS(t2_qr_qi) * PS(ef_ri) * ni[k] * n0_r
                       * (tempo_pow((lamr + PS(fv_r)), (-PA1(cre, 8))));
          T.prr_rci[k] = tmin(rr[k] * C.global_inverse_dt, T.prr_rci[k]);
          T.prg_rci[k] = T.pri_rci[k] + T.prr_rci[k];
          // v3.2.0 #48 graupel-volume fix: meters3_to_liters, rho_g(nrhg)
          T.pbg_rci[k] = PS(meters3_to_liters) * T.prg_rci[k] / PA1(rho_g, nrhg);
        }
      }

      if (l_qs[k]) {
        c_snow = c_sqrd + (temp[k] - t0 + 1.5f) * (c_cube - c_sqrd) / (-30.0f + 1.5f);
        c_snow = tmax(c_sqrd, tmin(c_snow, c_cube));
        T.prs_sde[k] = c_snow * t1_subl[k] * diffu[k] * ssati[k] * rvs
                     * (PS(t1_qs_sd) * smo1[k] + PS(t2_qs_sd) * rhof2[k] * vsc2[k] * smof[k]);
        if (T.prs_sde[k] < 0.0f) {
          T.prs_sde[k] = tmax3(-rs[k] * C.global_inverse_dt, T.prs_sde[k], rate_max);
        } else {
          T.prs_sde[k] = tmin(T.prs_sde[k], rate_max);
        }
      }
      if (l_qg[k]) {
        if (ssati[k] < -PS(eps)) {
          n0_g = ng[k] * PS(ogg2) * tempo_pow((1.0f / ilamg[k]), PA2(cge, 2, 1));
          t2_qg_sd = 0.28f * PS(sc3) * sqrt(PA1(av_g, idx[k])) * PA2(cgg, 11, idx[k]);
          T.prg_gde[k] = c_cube * t1_subl[k] * diffu[k] * ssati[k] * rvs * n0_g
                       * (PS(t1_qg_sd) * tempo_pow(ilamg[k], PA2(cge, 10, 1))
                          + t2_qg_sd * vsc2[k] * rhof2[k] * tempo_pow(ilamg[k], PA2(cge, 11, idx[k])));
          if (T.prg_gde[k] < 0.0f) {
            T.prg_gde[k] = tmax3(-rg[k] * C.global_inverse_dt, T.prg_gde[k], rate_max);
            T.png_gde[k] = T.prg_gde[k] * ng[k] / rg[k];
          } else {
            T.prg_gde[k] = tmin(T.prg_gde[k], rate_max);
          }
        }
      }
      if (l_qh[k]) {
        if (ssati[k] < -PS(eps)) {
          t2_qg_sd = 0.28f * PS(sc3) * sqrt(PA1(av_g, nrhg)) * PA2(cgg, 11, nrhg);
          n0_h = nh[k] / ilamh[k];
          T.prh_hde[k] = c_cube * t1_subl[k] * diffu[k] * ssati[k] * rvs * n0_h
                       * (PS(t1_qg_sd) * tempo_pow(ilamh[k], PA2(cge, 10, 1))
                          + t2_qg_sd * vsc2[k] * rhof2[k] * tempo_pow(ilamh[k], PA2(cge, 11, nrhg)));
          if (T.prh_hde[k] < 0.0f) {
            T.prh_hde[k] = tmax3(-rh[k] * C.global_inverse_dt, T.prh_hde[k], rate_max);
          } else {
            T.prh_hde[k] = tmin(T.prh_hde[k], rate_max);
          }
        }
      }
    }
  }
  (void)otemp;
}

// main.F90:2983-3080
TEMPO_HDN inline void melting(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rhof2, TSP<const ad_t> rho, TSP<const ad_t> temp, TSP<const ad_t> qvsi,
    TSP<const ad_t> tcond, TSP<const ad_t> diffu, TSP<const ad_t> vsc2, TSP<const ad_t> ssati,
    TSP<const ad_t> delqvs, TSP<const bool> l_qs, TSP<const ad_t> rs, TSP<const ad_t> smof,
    TSP<const ad_t> smo0, TSP<const ad_t> smo1, TSP<const bool> l_qg, TSP<const ad_t> rg,
    TSP<const ad_t> ng, TSP<const ad_t> ilamg, TSP<const int> idx, TSP<const bool> l_qh,
    TSP<const ad_t> rh, TSP<const ad_t> nh, TSP<const ad_t> ilamh, TSP<const ad_t> hail_fraction,
    bool hail_fraction_flag, TempoTend& T) {
  ad_t tempc, otemp, rvs, melt_f, t2_qg_me, t2_qg_sd, t2_qh_me, melt_constant_1,
      melt_constant_2;
  ad_t n0_g, n0_melt, lamg, n0_h;
  const int nrhg = PI(nrhg);
  ad_t t1_subl[TEMPO_NZP];
  const ad_t t0 = PS(t0), c_cube = PS(c_cube), olfus = PS(olfus), lvap0 = PS(lvap0);
  const ad_t pi = PS(pi), mtl = PS(meters3_to_liters);
  for (int k = 0; k < TEMPO_NZP; ++k) t1_subl[k] = 0.0f;
  get_t1_subl(P, C, nz, rho, temp, qvsi, tcond, diffu, ssati, t1_subl);

  for (int k = 1; k <= nz; ++k) {
    otemp = 1.0f / temp[k];
    tempc = temp[k] - t0;
    rvs = rho[k] * qvsi[k];

    if (temp[k] > t0) {
      if (l_qs[k]) {
        T.prr_sml[k] = (tempc * tcond[k] - lvap0 * diffu[k] * delqvs[k])
                     * (PS(t1_qs_me) * smo1[k] + PS(t2_qs_me) * rhof2[k] * vsc2[k] * smof[k]);

        if (T.prr_sml[k] > 0.0f) {
          T.prr_sml[k] = T.prr_sml[k] + 4218.0f * olfus * tempc * (T.prr_rcs[k] + T.prs_scw[k]);
          T.prr_sml[k] = tmin(rs[k] * C.global_inverse_dt, tmax(0.0f, T.prr_sml[k]));
          T.pnr_sml[k] = smo0[k] / rs[k] * T.prr_sml[k] * tempo_pow(10.0f, (-0.25f * tempc));
          T.pnr_sml[k] = tmin(smo0[k] * C.global_inverse_dt, T.pnr_sml[k]);
        } else {
          T.prr_sml[k] = 0.0f;
          T.pnr_sml[k] = 0.0f;
          if (ssati[k] < 0.0f) {
            // v3.2.3 #51: c_sqrd (plate/aggregate capacitance), as WRF
            T.prs_sde[k] = PS(c_sqrd) * t1_subl[k] * diffu[k] * ssati[k] * rvs
                         * (PS(t1_qs_sd) * smo1[k] + PS(t2_qs_sd) * rhof2[k] * vsc2[k] * smof[k]);
            T.prs_sde[k] = tmax(-rs[k] * C.global_inverse_dt, T.prs_sde[k]);
          }
        }
      }

      if (l_qg[k]) {
        n0_g = ng[k] * PS(ogg2) * tempo_pow((1.0f / ilamg[k]), PA2(cge, 2, 1));
        n0_melt = ng[k] * PS(ogg2) * tempo_pow((1.0f / ilamg[k]), PA2(cge, 2, 1));
        if ((rg[k] * ng[k]) < 1.e-4f) {
          lamg = 1.f / ilamg[k];
          n0_melt = (1.e-4f / rg[k]) * PS(ogg2) * tempo_pow(lamg, PA2(cge, 2, 1));
        }
        // v3.0.5 #29: ventilation coefficient 0.28f (v3.0.3 used 0.2f)
        t2_qg_me = pi * 4.0f * c_cube * olfus * 0.28f * PS(sc3) * sqrt(PA1(av_g, idx[k]))
                 * PA2(cgg, 11, idx[k]);
        T.prr_gml[k] = (tempc * tcond[k] - lvap0 * diffu[k] * delqvs[k]) * n0_melt
                     * (PS(t1_qg_me) * tempo_pow(ilamg[k], PA2(cge, 10, 1))
                        + t2_qg_me * rhof2[k] * vsc2[k] * tempo_pow(ilamg[k], PA2(cge, 11, idx[k])));
        T.prr_gml[k] = tmin(rg[k] * C.global_inverse_dt, tmax(0.0f, T.prr_gml[k]));
        if (T.prr_gml[k] > 0.0f) {
          melt_f = tmax(0.05f, tmin(T.prr_gml[k] * C.global_dt / rg[k], 1.0f));
          T.pbg_gml[k] = mtl * T.prr_gml[k]
                       / tmax(tmin(melt_f * PA1(rho_g, idx[k]), PA1(rho_g, nrhg)), PA1(rho_g, 1));
          // v3.2.0 #48 logistic number change from melting
          melt_constant_1 = tmax(tmin(5.0f * tempo_pow((hail_fraction[k] / 0.25f), .33f), 5.0f), 0.0f);
          if (!hail_fraction_flag) melt_constant_1 = 0.0f;
          melt_constant_2 = (1.0f + tempo_exp(-1.215f * melt_constant_1))
                          / (1.0f + tempo_exp(1.215f * (temp[k] - t0 - melt_constant_1)));
          T.pnr_gml[k] = T.prr_gml[k] * ng[k] / rg[k] * tmax(tmin(melt_constant_2, 1.0f), 0.0f);
        } else {
          T.prr_gml[k] = 0.0f;
          T.pnr_gml[k] = 0.0f;
          T.pbg_gml[k] = 0.0f;
          if (ssati[k] < 0.0f) {
            t2_qg_sd = 0.28f * PS(sc3) * sqrt(PA1(av_g, idx[k])) * PA2(cgg, 11, idx[k]);
            T.prg_gde[k] = c_cube * t1_subl[k] * diffu[k] * ssati[k] * rvs * n0_g
                         * (PS(t1_qg_sd) * tempo_pow(ilamg[k], PA2(cge, 10, 1))
                            + t2_qg_sd * vsc2[k] * rhof2[k] * tempo_pow(ilamg[k], PA2(cge, 11, idx[k])));
            T.prg_gde[k] = tmax(-rg[k] * C.global_inverse_dt, T.prg_gde[k]);
            T.png_gde[k] = T.prg_gde[k] * ng[k] / rg[k];
          }
        }
      }
      if (C.global_dt > PS(timestep_conversion_rime_to_rain)) {
        T.prr_rcw[k] = T.prr_rcw[k] + T.prs_scw[k] + T.prg_gcw[k];
        T.prs_scw[k] = 0.0f;
        T.prg_gcw[k] = 0.0f;
      }

      if (l_qh[k]) {
        t2_qh_me = pi * 4.0f * c_cube * olfus * 0.28f * PS(sc3) * sqrt(PA1(av_g, nrhg)) * PA2(cgg, 11, nrhg);
        n0_h = nh[k] / ilamh[k];
        T.prr_hml[k] = (tempc * tcond[k] - lvap0 * diffu[k] * delqvs[k]) * n0_h
                     * (PS(t1_qg_me) * tempo_pow(ilamh[k], PA2(cge, 10, 1))
                        + t2_qh_me * rhof2[k] * vsc2[k] * tempo_pow(ilamh[k], PA2(cge, 11, nrhg)));
        T.prr_hml[k] = tmin(rh[k] * C.global_inverse_dt, tmax(0.0f, T.prr_hml[k]));
        if (T.prr_hml[k] > 0.0f) {
          T.pnr_hml[k] = T.prr_hml[k] * nh[k] / rh[k];
        } else {
          T.prr_hml[k] = 0.0f;
          T.pnr_hml[k] = 0.0f;
        }
      }
    }
  }
  (void)otemp;
}

// main.F90:3083-3153
TEMPO_HDN inline void aerosol_scavenging(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> temp, TSP<const ad_t> rho, TSP<const ad_t> rhof, TSP<const ad_t> visco,
    TSP<const ad_t> nwfa, TSP<const ad_t> nifa, TSP<const bool> l_qr, TSP<const ad_t> nr,
    TSP<const ad_t> ilamr, TSP<const ad_t> mvd_r, TSP<const bool> l_qs, TSP<const ad_t> rs,
    TSP<const ad_t> smob, TSP<const ad_t> smoc, TSP<const ad_t> smoe, TSP<const bool> l_qg,
    TSP<const ad_t> rg, TSP<const ad_t> ng, TSP<const ad_t> ilamg, TSP<const int> idx, TempoTend& T) {
  ad_t ef_ra, ef_sa, ef_ga, t1_qg_qc;
  ad_t n0_r, xds, xdg, n0_g, lamr;
  const ad_t wf_aerosol_size = 0.04e-6f;
  const ad_t if_aerosol_size = 0.8e-6f;
  for (int k = 1; k <= nz; ++k) {
    if (l_qr[k] && mvd_r[k] > PS(d0r)) {
      ef_ra = aerosol_collection_efficiency(P, mvd_r[k], wf_aerosol_size, visco[k], rho[k], temp[k], 'r');
      lamr = 1.0f / ilamr[k];
      n0_r = nr[k] * PS(org2) * tempo_pow(lamr, PA1(cre, 2));
      T.pna_rca[k] = rhof[k] * PS(t1_qr_qc) * ef_ra * nwfa[k] * n0_r
                   * (tempo_pow((lamr + PS(fv_r)), (-PA1(cre, 9))));
      T.pna_rca[k] = tmin(nwfa[k] * C.global_inverse_dt, T.pna_rca[k]);
      ef_ra = aerosol_collection_efficiency(P, mvd_r[k], if_aerosol_size, visco[k], rho[k], temp[k], 'r');
      T.pnd_rcd[k] = rhof[k] * PS(t1_qr_qc) * ef_ra * nifa[k] * n0_r
                   * (tempo_pow((lamr + PS(fv_r)), (-PA1(cre, 9))));
      T.pnd_rcd[k] = tmin(nifa[k] * C.global_inverse_dt, T.pnd_rcd[k]);
    }

    if (l_qs[k] && rs[k] > PA1(r_s, 1)) {
      xds = smoc[k] / smob[k];
      ef_sa = aerosol_collection_efficiency(P, xds, wf_aerosol_size, visco[k], rho[k], temp[k], 's');
      T.pna_sca[k] = rhof[k] * PS(t1_qs_qc) * ef_sa * nwfa[k] * smoe[k];
      T.pna_sca[k] = tmin(nwfa[k] * C.global_inverse_dt, T.pna_sca[k]);
      ef_sa = aerosol_collection_efficiency(P, xds, if_aerosol_size, visco[k], rho[k], temp[k], 's');
      T.pnd_scd[k] = rhof[k] * PS(t1_qs_qc) * ef_sa * nifa[k] * smoe[k];
      T.pnd_scd[k] = tmin(nifa[k] * C.global_inverse_dt, T.pnd_scd[k]);
    }

    if (l_qg[k] && rg[k] > PA1(r_g, 1)) {
      xdg = (PS(bm_g) + PS(mu_g) + 1.0f) * ilamg[k];
      ef_ga = aerosol_collection_efficiency(P, xdg, wf_aerosol_size, visco[k], rho[k], temp[k], 'g');
      t1_qg_qc = PS(pi) * .25f * PA1(av_g, idx[k]) * PA2(cgg, 9, idx[k]);
      n0_g = ng[k] * PS(ogg2) * tempo_pow((1.0f / ilamg[k]), PA2(cge, 2, 1));
      T.pna_gca[k] = rhof[k] * t1_qg_qc * ef_ga * nwfa[k] * n0_g * tempo_pow(ilamg[k], PA2(cge, 9, idx[k]));
      T.pna_gca[k] = tmin(nwfa[k] * C.global_inverse_dt, T.pna_gca[k]);
      ef_ga = aerosol_collection_efficiency(P, xdg, if_aerosol_size, visco[k], rho[k], temp[k], 'g');
      T.pnd_gcd[k] = rhof[k] * t1_qg_qc * ef_ga * nifa[k] * n0_g * tempo_pow(ilamg[k], PA2(cge, 9, idx[k]));
      T.pnd_gcd[k] = tmin(nifa[k] * C.global_inverse_dt, T.pnd_gcd[k]);
    }
  }
}

// TEMPO microphysics port for WOOF: diagnostics.
// Line-by-line transliteration of NCAR/TEMPO c62699f (tag tempo_v3.2.5)
//   src/module_mp_tempo_diags.F90 (whole module)
// Apache-2.0, Copyright 2026 NOAA, UCAR/NCAR, CU/CIRES.
// Conventions: see tempo_common.cuh.  Column arrays are 1-based (a[1..nz]).
#pragma once


// ---------------------------------------------------------------------------
// Minimal complex(dp) arithmetic for the melting-reflectivity path (device
// safe, no std::complex).  Division uses Smith's algorithm; sqrt and log are
// the principal branches, as Fortran's intrinsics.  Results can differ from
// libgcc's __divdc3 / csqrt in the last bits.
// ---------------------------------------------------------------------------
struct tcplx {
  ad_t re, im;
};
TEMPO_HD tcplx tc_make(ad_t re, ad_t im) { tcplx z; z.re = re; z.im = im; return z; }
TEMPO_HD tcplx tc_add(tcplx a, tcplx b) { return tc_make(a.re + b.re, a.im + b.im); }
TEMPO_HD tcplx tc_sub(tcplx a, tcplx b) { return tc_make(a.re - b.re, a.im - b.im); }
TEMPO_HD tcplx tc_mul(tcplx a, tcplx b) {
  return tc_make(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
TEMPO_HD tcplx tc_scale(ad_t s, tcplx a) { return tc_make(s * a.re, s * a.im); }
TEMPO_HD tcplx tc_addr(tcplx a, ad_t r) { return tc_make(a.re + r, a.im); }
TEMPO_HD tcplx tc_div(tcplx a, tcplx b) {
  if (fabs(b.re) >= fabs(b.im)) {
    ad_t r = b.im / b.re;
    ad_t den = b.re + b.im * r;
    return tc_make((a.re + a.im * r) / den, (a.im - a.re * r) / den);
  }
  ad_t r = b.re / b.im;
  ad_t den = b.re * r + b.im;
  return tc_make((a.re * r + a.im) / den, (a.im * r - a.re) / den);
}
TEMPO_HD ad_t tc_abs(tcplx a) { return hypot(a.re, a.im); }
TEMPO_HD tcplx tc_conj(tcplx a) { return tc_make(a.re, -a.im); }
TEMPO_HD tcplx tc_sqrt(tcplx a) {
  ad_t r = hypot(a.re, a.im);
  if (r == 0.0f) return tc_make(0.0f, 0.0f);
  if (a.re >= 0.0f) {
    ad_t t = sqrt(0.5f * (r + a.re));
    return tc_make(t, a.im / (2.0f * t));
  }
  ad_t t = sqrt(0.5f * (r - a.re));
  return tc_make(fabs(a.im) / (2.0f * t), copysign(t, a.im));
}
TEMPO_HD tcplx tc_log(tcplx a) { return tc_make(tempo_log(hypot(a.re, a.im)), atan2(a.im, a.re)); }

// diags.F90:13-56
TEMPO_HDN inline void effective_radius(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> temp, TSP<const bool> l_qc, TSP<const ad_t> nc, TSP<const ad_t> ilamc,
    TSP<const bool> l_qi, TSP<const ad_t> ilami, TSP<const bool> l_qs, TSP<const ad_t> rs,
    TSP<ad_t> re_qc, TSP<ad_t> re_qi, TSP<ad_t> re_qs) {
  ad_t smob, smoc;
  ad_t tc0;
  int nu_c;
  (void)C;
  for (int k = 1; k <= nz; ++k) {
    re_qc[k] = 0.0f;
    re_qi[k] = 0.0f;
    re_qs[k] = 0.0f;
    if (l_qc[k]) {
      nu_c = get_nuc(P, nc[k]);
      re_qc[k] = tmax(2.51e-6f, tmin(0.5f * (3.0f + (float)nu_c) * ilamc[k], 50.e-6f));
    }
    if (l_qi[k]) {
      re_qi[k] = tmax(2.51e-6f, tmin(0.5f * (3.0f + PS(mu_i)) * ilami[k], 125.e-6f));
    }
    if (l_qs[k]) {
      tc0 = tmin(-0.1f, temp[k] - PS(t0));
      snow_moments(P, rs[k], tc0, &smob, &smoc, nullptr, nullptr, nullptr, nullptr, nullptr,
                   nullptr, nullptr, nullptr);
      re_qs[k] = tmax(5.01e-6f, tmin(0.5f * (smoc / smob), 999.e-6f));
    }
  }
}

// diags.F90:124-141
TEMPO_HDN inline int find_melting_level(const TempoParams& P, int nz, TSP<const ad_t> temp,
                                        TSP<const bool> l_qr, TSP<const bool> l_qs, TSP<const bool> l_qg) {
  int k_melt = 1;
  for (int k = nz - 1; k >= 1; --k) {
    if ((temp[k] > PS(t0)) && l_qr[k] && (l_qs[k + 1] || l_qg[k + 1])) {
      k_melt = imax(k + 1, k_melt);
      break;
    }
  }
  return k_melt;
}

// diags.F90:144-172
TEMPO_HDN inline tcplx complex_water_ray(const TempoParams& P, ad_t lambda, ad_t t) {
  ad_t epsinf, epss, epsr, epsi, alpha, lambdas, nenner;
  const ad_t pi = PS(pi);
  epsinf = 5.27137f + 0.02164740f * t - 0.00131198f * t * t;
  epss = 78.54f * (1.0f - 4.579e-3f * (t - 25.0f) + 1.190e-5f * (t - 25.0f) * (t - 25.0f)
                  - 2.800e-8f * (t - 25.0f) * (t - 25.0f) * (t - 25.0f));
  alpha = -16.8129f / (t + 273.16f) + 0.0609265f;
  lambdas = 0.00033836f * tempo_exp(2513.98f / (t + 273.16f)) * 1e-2f;

  nenner = 1.0f + 2.0f * tempo_pow((lambdas / lambda), (1.0f - alpha)) * sin(alpha * pi * 0.5f)
         + tempo_pow((lambdas / lambda), (2.0f - 2.0f * alpha));
  epsr = epsinf + ((epss - epsinf) * (tempo_pow((lambdas / lambda), (1.0f - alpha)) * sin(alpha * pi * 0.5f)
                                      + 1.0f)) / nenner;
  epsi = ((epss - epsinf) * (tempo_pow((lambdas / lambda), (1.0f - alpha)) * cos(alpha * pi * 0.5f) + 0.0f))
       / nenner + lambda * 1.25664f / 1.88496f;

  return tc_sqrt(tc_make(epsr, -epsi));
}

// diags.F90:175-201
TEMPO_HDN inline tcplx complex_ice_maetzler(ad_t lambda, ad_t t) {
  ad_t f, c, tk, b1, b2, b, deltabeta, betam, beta, theta, alfa, e;
  tcplx refractive_index;
  c = 2.99e8f;
  tk = t + 273.16f;
  f = c / lambda * 1e-9f;
  b1 = 0.0207f;
  b2 = 1.16e-11f;
  b = 335.0f;
  deltabeta = tempo_exp(-10.02f + 0.0364f * (tk - 273.16f));
  e = tempo_exp(b / tk) - 1.0f;
  betam = (b1 / tk) * (tempo_exp(b / tk) / (e * e)) + b2 * f * f;
  beta = betam + deltabeta;
  theta = 300.0f / tk - 1.0f;
  alfa = (0.00504f + 0.0062f * theta) * tempo_exp(-22.1f * theta);

  refractive_index = tc_make(3.1884f + 9.1e-4f * (tk - 273.16f), 0.0f);
  refractive_index = tc_add(refractive_index, tc_make(0.0f, (alfa / f + beta * f)));
  return tc_sqrt(tc_conj(refractive_index));
}

// Maxwell-Garnett beta term: 2*m1t/(m2t-m1t) * (m2t/(m2t-m1t)*log(m2t/m1t)-1)
TEMPO_HD tcplx tempo_mg_beta(tcplx m1t, tcplx mxt) {
  tcplx dm = tc_sub(mxt, m1t);
  tcplx inner = tc_addr(tc_mul(tc_div(mxt, dm), tc_log(tc_div(mxt, m1t))), -1.0f);
  return tc_mul(tc_div(tc_scale(2.0f, m1t), dm), inner);
}

// diags.F90:309-395
TEMPO_HDN inline void rayleigh_soak_wetgraupel(const TempoParams& P, ad_t x_g, ad_t a_geo,
    ad_t b_geo, ad_t fmelt, ad_t lambda_radar, ad_t meltratio_outside, tcplx m_w,
    tcplx m_i, TSP<ad_t> backscatter) {
  ad_t fm, mra, x_w, d_g, vg, rhog, meltratio_outside_grenz, volg, fmgrenz, d_large,
      volwater, volice, volair, volmix1, volmix2, vol1, vol2, vol3;
  tcplx m_core, m_air, m_tmp, m1t, m2t, m3t, beta2, beta3, num, den;
  const ad_t pi = PS(pi);

  m_air = tc_make(1.0f, 0.0f);
  fm = tmax(tmin(fmelt, 1.0f), 0.0f);
  mra = tmax(tmin(meltratio_outside, 1.0f), 0.0f);
  mra = mra + (1.0f - mra) * fm;

  x_w = x_g * fm;
  d_g = a_geo * tempo_pow(x_g, b_geo);
  if (d_g >= PS(r1)) {
    vg = pi / 6.0f * tpowi(d_g, 3);
    rhog = tmax(tmin(x_g / vg, 900.0f), 10.0f);
    vg = x_g / rhog;
    meltratio_outside_grenz = 1.0f - rhog / 1000.0f;

    if (mra <= meltratio_outside_grenz) {
      volg = vg * (1.0f - mra * fm);
    } else {
      fmgrenz = (900.0f - rhog) / (mra * 900.0f - rhog + 900.0f * rhog / 1000.0f);
      if (fm <= fmgrenz) {
        volg = (1.0f - mra * fm) * vg;
      } else {
        volg = (x_g - x_w) / 900.0f + x_w / 1000.0f;
      }
    }

    d_large = tempo_pow((6.0f / pi * volg), (1.0f / 3.0f));
    volice = (x_g - x_w) / (volg * 900.0f);
    volwater = x_w / (1000.0f * volg);
    volair = 1.0f - volice - volwater;

    volmix1 = volice / tmax(volice + volwater, 1e-10f);
    volmix2 = 1.0f - volmix1;

    m1t = tc_mul(m_w, m_w);
    m2t = tc_mul(m_air, m_air);
    m3t = tc_mul(m_i, m_i);
    vol1 = volmix2;
    vol2 = 0.0f;
    vol3 = volmix1;
    (void)vol1;

    beta2 = tempo_mg_beta(m1t, m2t);
    beta3 = tempo_mg_beta(m1t, m3t);

    num = tc_add(tc_add(tc_scale((1.0f - vol2 - vol3), m1t), tc_mul(tc_scale(vol2, beta2), m2t)),
                 tc_mul(tc_scale(vol3, beta3), m3t));
    den = tc_add(tc_addr(tc_scale(vol2, beta2), 1.0f - vol2 - vol3), tc_scale(vol3, beta3));
    m_tmp = tc_sqrt(tc_div(num, den));

    m1t = tc_mul(m_tmp, m_tmp);
    m2t = tc_mul(m_air, m_air);
    m3t = tc_mul(tc_scale(2.0f, m_air), tc_scale(2.0f, m_air));
    vol1 = (1.0f - volair);
    vol2 = volair;
    vol3 = 0.0f;

    beta2 = tempo_mg_beta(m1t, m2t);
    beta3 = tempo_mg_beta(m1t, m3t);

    num = tc_add(tc_add(tc_scale((1.0f - vol2 - vol3), m1t), tc_mul(tc_scale(vol2, beta2), m2t)),
                 tc_mul(tc_scale(vol3, beta3), m3t));
    den = tc_add(tc_addr(tc_scale(vol2, beta2), 1.0f - vol2 - vol3), tc_scale(vol3, beta3));
    m_core = tc_sqrt(tc_div(num, den));

    tcplx mc2 = tc_mul(m_core, m_core);
    ad_t kk = tc_abs(tc_div(tc_addr(mc2, -1.0f), tc_addr(mc2, 2.0f)));
    *backscatter = tpowi(kk, 2) * pi * pi * pi * pi * pi * tpowi(d_large, 6)
                 / (lambda_radar * lambda_radar * lambda_radar * lambda_radar);
  } else {
    *backscatter = 0.0f;
  }
}

// Simpson weights shared by the two binned melting routines (diags.F90:223-230, 273-280).
TEMPO_HD void tempo_simpson(int radar_bins, TSP<ad_t> simpson) {
  const ad_t basis1 = 1.0f / 3.0f, basis2 = 4.0f / 3.0f, basis3 = 1.0f / 3.0f;
  for (int n = 1; n <= radar_bins + 1; ++n) simpson[n] = 0.0f;
  for (int n = 1; n <= radar_bins - 1; n += 2) {
    simpson[n] = simpson[n] + basis1;
    simpson[n + 1] = simpson[n + 1] + basis2;
    simpson[n + 2] = simpson[n + 2] + basis3;
  }
}

#define TEMPO_RADAR_BINS_MAX 50

// diags.F90:204-252
TEMPO_HDN inline ad_t reflectivity_from_melting_graupel(const TempoParams& P, ad_t rg,
    ad_t ng, ad_t ilamg, int idx, ad_t rr) {
  const ad_t melt_outside = 0.9f;
  const ad_t lambda_radar = 0.10f;
  const int radar_bins = PI(radar_bins);
  tcplx m_w_0, m_i_0;
  ad_t simpson[TEMPO_RADAR_BINS_MAX + 2];
  ad_t sr, fmelt, eta, lamg, backscatter, f_d, n0_g, mass, k_w;
  const ad_t pi = PS(pi);

  tempo_simpson(radar_bins, simpson);
  m_w_0 = complex_water_ray(P, lambda_radar, 0.0f);
  m_i_0 = complex_ice_maetzler(lambda_radar, 0.0f);
  tcplx mw2 = tc_mul(m_w_0, m_w_0);
  k_w = tpowi(tc_abs(tc_div(tc_addr(mw2, -1.0f), tc_addr(mw2, 2.0f))), 2);

  // v3.2.x: guard the sum (diags.F90:179)
  sr = tmax(0.01f, tmin(1.0f - rg / tmax(rg + rr, PS(r1)), 0.99f));
  fmelt = sr * sr;
  eta = 0.0f;
  lamg = 1.0f / ilamg;
  n0_g = ng * PS(ogg2) * tempo_pow(lamg, PA2(cge, 2, 1));

  for (int n = 1; n <= radar_bins; ++n) {
    mass = PA1(am_g, idx) * tempo_pow(PA1(gbins_radar, n), PS(bm_g));
    rayleigh_soak_wetgraupel(P, mass, PA1(ocmg, idx), PS(obmg), fmelt, lambda_radar,
                             melt_outside, m_w_0, m_i_0, &backscatter);
    f_d = n0_g * tempo_pow(PA1(gbins_radar, n), PS(mu_g)) * tempo_exp(-lamg * PA1(gbins_radar, n));
    eta = eta + f_d * backscatter * simpson[n] * PA1(dgbins_radar, n);
  }
  return lambda_radar * lambda_radar * lambda_radar * lambda_radar / (pi * pi * pi * pi * pi * k_w)
       * eta;
}

// diags.F90:255-306
TEMPO_HDN inline ad_t reflectivity_from_melting_snow(const TempoParams& P, ad_t rs,
    ad_t smob, ad_t smoc, ad_t rr) {
  const ad_t melt_outside = 0.9f;
  const ad_t lambda_radar = 0.10f;
  const int radar_bins = PI(radar_bins);
  tcplx m_w_0, m_i_0;
  ad_t simpson[TEMPO_RADAR_BINS_MAX + 2];
  ad_t sr, fmelt, eta, backscatter, f_d, mass, k_w, om3, m0, mrat, slam1, slam2;
  const ad_t pi = PS(pi);

  tempo_simpson(radar_bins, simpson);
  m_w_0 = complex_water_ray(P, lambda_radar, 0.0f);
  m_i_0 = complex_ice_maetzler(lambda_radar, 0.0f);
  tcplx mw2 = tc_mul(m_w_0, m_w_0);
  k_w = tpowi(tc_abs(tc_div(tc_addr(mw2, -1.0f), tc_addr(mw2, 2.0f))), 2);

  sr = tmax(0.01f, tmin(1.0f - rs / (rs + rr), 0.99f));
  fmelt = sr * sr;
  eta = 0.0f;

  om3 = 1.0f / smoc;
  m0 = (smob * om3);
  mrat = smob * m0 * m0 * m0;
  slam1 = m0 * PS(lam0);
  slam2 = m0 * PS(lam1);
  for (int n = 1; n <= radar_bins; ++n) {
    mass = PS(am_s) * tempo_pow(PA1(sbins_radar, n), PS(bm_s));
    rayleigh_soak_wetgraupel(P, mass, PS(ocms), PS(obms), fmelt, lambda_radar, melt_outside,
                             m_w_0, m_i_0, &backscatter);
    f_d = mrat * (PS(kap0) * tempo_exp(-slam1 * PA1(sbins_radar, n))
                  + PS(kap1) * tempo_pow((m0 * PA1(sbins_radar, n)), PS(mu_s)) * tempo_exp(-slam2 * PA1(sbins_radar, n)));
    eta = eta + f_d * backscatter * simpson[n] * PA1(dsbins_radar, n);
  }
  return lambda_radar * lambda_radar * lambda_radar * lambda_radar / (pi * pi * pi * pi * pi * k_w)
       * eta;
}

// diags.F90:59-121
TEMPO_HDN inline void reflectivity_10cm(const TempoParams& P, const TempoCtx& C, int nz,
    int refl10cm_from_melting_flag, TSP<const ad_t> temp, TSP<const bool> l_qr, TSP<const ad_t> rr,
    TSP<const ad_t> nr, TSP<const ad_t> ilamr, TSP<const bool> l_qs, TSP<const ad_t> rs,
    TSP<const ad_t> smoc, TSP<const ad_t> smob, TSP<const ad_t> smoz, TSP<const bool> l_qg,
    TSP<const ad_t> rg, TSP<const ad_t> ng, TSP<const int> idx, TSP<const ad_t> ilamg, TSP<const bool> l_qh,
    TSP<const ad_t> nh, TSP<const ad_t> ilamh, TSP<ad_t> dbz) {
  ad_t ze_rain, ze_snow, ze_graupel, ze_hail;
  ad_t n0_r, lamr, n0_g, n0_h;
  const int nrhg = PI(nrhg);
  int k_melt = 1;
  const ad_t pi = PS(pi), am_s = PS(am_s);
  (void)C;

  if (refl10cm_from_melting_flag) {
    k_melt = find_melting_level(P, nz, temp, l_qr, l_qs, l_qg);
  }

  for (int k = nz; k >= 1; --k) {
    // v3.2.0 #48: floor 0.75e-22f per species (four species)
    ze_rain = 0.75e-22f;
    ze_snow = 0.75e-22f;
    ze_graupel = 0.75e-22f;
    ze_hail = 0.75e-22f;
    dbz[k] = -35.0f;

    if (l_qr[k]) {
      lamr = 1.0f / ilamr[k];
      n0_r = nr[k] * PS(org2) * tempo_pow(lamr, PA1(cre, 2));
      ze_rain = n0_r * PA1(crg, 4) * tempo_pow(ilamr[k], PA1(cre, 4));
    }
    if (l_qs[k]) {
      ze_snow = (0.176f / 0.93f) * (6.0f / pi) * (6.0f / pi) * (am_s / 900.0f) * (am_s / 900.0f) * smoz[k];
      if (refl10cm_from_melting_flag) {
        if (k_melt > 2 && k < k_melt - 1) {
          ze_snow = reflectivity_from_melting_snow(P, rs[k], smob[k], smoc[k], rr[k]);
        }
      }
    }
    if (l_qg[k]) {
      n0_g = ng[k] * PS(ogg2) * tempo_pow((1.0f / ilamg[k]), PA2(cge, 2, 1));
      ze_graupel = (0.176f / 0.93f) * (6.0f / pi) * (6.0f / pi) * (PA1(am_g, idx[k]) / 900.0f)
                 * (PA1(am_g, idx[k]) / 900.0f) * n0_g * PA2(cgg, 4, 1) * tempo_pow(ilamg[k], PA2(cge, 4, 1));
      if (refl10cm_from_melting_flag) {
        if (k_melt > 2 && k < k_melt - 1) {
          ze_graupel = reflectivity_from_melting_graupel(P, rg[k], ng[k], ilamg[k], idx[k], rr[k]);
        }
      }
    }
    if (l_qh[k]) {
      n0_h = nh[k] / ilamh[k];
      ze_hail = (0.176f / 0.93f) * (6.0f / pi) * (6.0f / pi) * (PA1(am_g, nrhg) / 900.0f)
              * (PA1(am_g, nrhg) / 900.0f) * n0_h * PA2(cgg, 4, 1) * tempo_pow(ilamh[k], PA2(cge, 4, 1));
    }
    dbz[k] = tmax(-35.0f, 10.0f * tempo_log10((ze_rain + ze_snow + ze_graupel + ze_hail) * 1.e18f));
  }
}

// diags.F90:398-438
TEMPO_HDN inline void max_hail_diam(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rho, TSP<const ad_t> rg, TSP<const ad_t> ng, TSP<const ad_t> ilamg,
    TSP<const int> idx, TSP<ad_t> max_hail_diameter) {
  ad_t lamg, n0_g, sum_nh, sum_t, f_d, hail_max;
  int n;
  const ad_t threshold_conc = 0.0005f;
  const int nhbins = PI(nhbins);
  (void)C;
  for (int k = 1; k <= nz; ++k) {
    max_hail_diameter[k] = 0.0f;
    if (rg[k] / rho[k] >= 1.e-6f) {
      if (PA1(rho_g, idx[k]) < 350.0f) continue;
      lamg = 1.0f / ilamg[k];
      n0_g = ng[k] * PS(ogg2) * tempo_pow(lamg, PA2(cge, 2, 1));

      sum_nh = 0.0f;
      sum_t = 0.0f;
      // Fortran DO: without an exit n ends at 0.f
      for (n = nhbins; n >= 1; --n) {
        f_d = n0_g * tempo_pow(PA1(hbins, n), PS(mu_g)) * tempo_exp(-lamg * PA1(hbins, n)) * PA1(dhbins, n);
        sum_nh = sum_nh + f_d;
        if (sum_nh > threshold_conc) break;
        sum_t = sum_nh;
      }
      if (n >= nhbins) {
        hail_max = PA1(hbins, nhbins);
      } else if (PA1(hbins, n + 1) > 1.e-3f) {
        // Fortran quirk: n = 0 here would read hbins(0); unreachable because
        // hbins(1) is about 0.53f mm, below the 1 mm test.
        hail_max = PA1(hbins, n) - (sum_nh - threshold_conc) / (sum_nh - sum_t)
                 * (PA1(hbins, n) - PA1(hbins, n + 1));
      } else {
        hail_max = 1.e-4f;
      }
      max_hail_diameter[k] = 1000.0f * hail_max;
    }
  }
}

// diags.F90:441-456.f  cloud_precip is optional in the Fortran; tempo_main always
// passes it, so it is taken by value here.
TEMPO_HDN inline void freezing_rain(const TempoParams& P, ad_t temp, ad_t rain_precip,
                                    ad_t cloud_precip, TSP<ad_t> frz_rain) {
  *frz_rain = 0.0f;
  if ((temp - PS(t0)) < -0.5f) {
    *frz_rain = rain_precip;
    *frz_rain = *frz_rain + cloud_precip;
  }
}


// All locals of tempo_main plus diagnostics.  One per column, in global
// memory on the GPU (too large for registers or stack).
#define TEMPO_WORK_ARRAYS(WA) \
  WA(tten) WA(qvten) WA(qcten) WA(qiten) WA(qrten) WA(qsten) WA(qgten) WA(qbten) \
  WA(niten) WA(nrten) WA(ncten) WA(ngten) WA(nwfaten) WA(nifaten) \
  WA(temp) WA(pres) WA(qv) WA(rho) WA(rhof) WA(rhof2) WA(qvs) WA(qvsi) WA(delqvs) \
  WA(satw) WA(sati) WA(ssatw) WA(ssati) WA(diffu) WA(visco) WA(vsc2) WA(tcond) \
  WA(lvap) WA(ocp) WA(lvt2) \
  WA(rc) WA(ri) WA(rr) WA(rs) WA(rg) WA(rb) WA(ni) WA(nr) WA(nc) WA(ng) WA(nwfa) WA(nifa) \
  WA(ilamc) WA(ilami) WA(ilamr) WA(ilamg) WA(mvd_r) WA(mvd_c) WA(mvd_g)   WA(qhten) WA(rh) WA(nh) WA(qh1d) WA(ilamh) WA(vtrh) WA(hail_fraction) \
  WA(smob) WA(smo2) WA(smo1) WA(smo0) WA(smoc) WA(smoe) WA(smof) WA(smog) WA(ns) WA(smoz) \
  WA(xrx) WA(xnx) WA(xncx) WA(xngx) WA(xqbx) WA(ncsave) \
  WA(vtrr) WA(vtnr) WA(vtrs) WA(vtri) WA(vtni) WA(vtrg) WA(vtng) WA(vtrc) WA(vtnc) WA(vtboost) \
  WA(refl10cm) WA(re_cloud) WA(re_ice) WA(re_snow) WA(max_hail_diameter) \
  WA(rain_med_vol_diam) WA(graupel_med_vol_diam) WA(cloud_number_mixing_ratio) \
  WA(sl_zi) WA(sl_wi) WA(sl_za) WA(sl_dza) WA(sl_qa) WA(sl_qmi) WA(sl_qpi) \
  WA(sl_net_flx) WA(sl_precip_flx) WA(sl_rr_save) WA(sed_r)
// A tile of TEMPO_TILE columns; a column sees it through TEMPO_VIEW(TempoWorkAD, tile, lane).
struct TempoWorkAD {
#define TEMPO_WA_MEMBER(name) TColAD<ad_t> name;
  TEMPO_WORK_ARRAYS(TEMPO_WA_MEMBER)
#undef TEMPO_WA_MEMBER
  TColAD<bool> l_qc;
  TColAD<bool> l_qi;
  TColAD<bool> l_qr;
  TColAD<bool> l_qs;
  TColAD<bool> l_qg;
  TColAD<bool> l_qh;
  TColAD<int> idx_bg;
  TempoTend T;
  ad_t rain_precip;
  ad_t cloud_precip;
  ad_t ice_liquid_equiv_precip;
  ad_t snow_liquid_equiv_precip;
  ad_t graupel_liquid_equiv_precip;
  ad_t hail_liquid_equiv_precip;
  ad_t frozen_fraction;
  ad_t frz_rain_precip;
  int did_micro;
};

TEMPO_HD bool tempo_any(TSP<const bool> l, int nz) {
  bool a = false;  // gpuwm.core.tempo_fast: branch-free (sm_120), same value
  for (int k = 1; k <= nz; ++k) a = a | l[k];
  return a;
}

// 828-848
TEMPO_HDN inline void aerosol_check_and_update(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rho, TSP<const ad_t> nwfa1d, TSP<const ad_t> nifa1d, TSP<ad_t> nwfa, TSP<ad_t> nifa,
    TSP<ad_t> nwfaten, TSP<ad_t> nifaten) {
  for (int k = 1; k <= nz; ++k) {
    if (nwfa1d != nullptr) nwfa[k] = (nwfa1d[k] + nwfaten[k] * C.global_dt) * rho[k];
    if (nifa1d != nullptr) nifa[k] = (nifa1d[k] + nifaten[k] * C.global_dt) * rho[k];
    nwfa[k] = tmax(PS(nwfa_default) * rho[k], tmin(PS(aero_max) * rho[k], nwfa[k]));
    nifa[k] = tmax(PS(nifa_default) * rho[k], tmin(PS(aero_max) * rho[k], nifa[k]));
  }
}

// 851-941 (optional dt never passed by tempo_main: dt_ = global_dt)
TEMPO_HDN inline void cloud_check_and_update(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rho, TSP<bool> l_qc, TSP<ad_t> qc1d, TSP<ad_t> nc1d, TSP<const ad_t> ncsave,
    TSP<ad_t> rc, TSP<ad_t> nc, TSP<ad_t> qcten, TSP<ad_t> ncten, TSP<ad_t> ilamc, TSP<ad_t> mvd_c) {
  const ad_t dt_ = C.global_dt;
  const ad_t odt_ = 1.0f / dt_;
  int nu_c;
  ad_t lamc, xdc;
  for (int k = 1; k <= nz; ++k) {
    bool hit_limit = false;
    if (qc1d[k] + qcten[k] * dt_ > PS(r1)) {
      l_qc[k] = true;
      rc[k] = (qc1d[k] + qcten[k] * dt_) * rho[k];
      qc1d[k] = qc1d[k] + qcten[k] * dt_;
      if (nc1d != nullptr) {
        nc[k] = tmax(PS(nt_c_min), (nc1d[k] + ncten[k] * dt_) * rho[k]);
        if (nc[k] <= PS(nt_c_min)) {
          hit_limit = true;
          nc[k] = PS(nt_c_min);
        }
        if (nc[k] > PS(nt_c_max)) {
          hit_limit = true;
          nc[k] = PS(nt_c_max);
        }
        nu_c = get_nuc(P, nc[k]);
        lamc = tempo_pow((nc[k] * PS(am_r) * PA2(ccg, 2, nu_c) * PA1(ocg1, nu_c) / rc[k]), PS(obmr));
        xdc = (PS(bm_r) + nu_c + 1.0f) / lamc;
        if (xdc < PS(d0c)) {
          lamc = PA2(cce, 2, nu_c) / PS(d0c);
          hit_limit = true;
        } else if (xdc > PS(d0r) * 2.0f) {
          lamc = PA2(cce, 2, nu_c) / (PS(d0r) * 2.0f);
          hit_limit = true;
        }
        nc[k] = PA2(ccg, 1, nu_c) * PA1(ocg2, nu_c) * rc[k] / PS(am_r) * tempo_pow(lamc, PS(bm_r));
        if (hit_limit) ncten[k] = (nc[k] / rho[k] - nc1d[k]) * odt_;
        nc1d[k] = tmax(PS(nt_c_min) / rho[k],
            tmin(PA2(ccg, 1, nu_c) * PA1(ocg2, nu_c) * qc1d[k] / PS(am_r) * tempo_pow(lamc, PS(bm_r)),
                 PS(nt_c_max) / rho[k]));
      } else {
        if (ncsave != nullptr) {
          nc[k] = ncsave[k];
        } else {
          nc[k] = PS(nt_c_l);
        }
      }
      nu_c = get_nuc(P, nc[k]);
      lamc = tempo_pow((nc[k] * PS(am_r) * PA2(ccg, 2, nu_c) * PA1(ocg1, nu_c) / rc[k]), PS(obmr));
      ilamc[k] = 1.0f / lamc;
      mvd_c[k] = tmax(tmin((3.0f + nu_c + 0.672f) * ilamc[k], PS(d0r)), PS(d0c));
    } else {
      l_qc[k] = false;
      rc[k] = PS(r1);
      nc[k] = PS(nt_c_min);
      mvd_c[k] = PS(d0c);
      ilamc[k] = 0.0f;
      qcten[k] = -qc1d[k] * odt_;
      qc1d[k] = 0.0f;
      if (nc1d != nullptr) {
        ncten[k] = -nc1d[k] * odt_;
        nc1d[k] = 0.0f;
      }
    }
  }
}

// 944-1009
TEMPO_HDN inline void rain_check_and_update(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rho, TSP<bool> l_qr, TSP<ad_t> qr1d, TSP<ad_t> nr1d, TSP<ad_t> rr, TSP<ad_t> nr,
    TSP<ad_t> qrten, TSP<ad_t> nrten, TSP<ad_t> ilamr, TSP<ad_t> mvd_r) {
  ad_t lamr = 0.0f;
  for (int k = 1; k <= nz; ++k) {
    bool hit_limit = false;
    if (qr1d[k] + qrten[k] * C.global_dt > PS(r1)) {
      l_qr[k] = true;
      rr[k] = (qr1d[k] + qrten[k] * C.global_dt) * rho[k];
      qr1d[k] = qr1d[k] + qrten[k] * C.global_dt;
      nr[k] = tmax(PS(r2), (nr1d[k] + nrten[k] * C.global_dt) * rho[k]);
      if (nr[k] <= PS(r2)) {
        hit_limit = true;
        mvd_r[k] = 1.0e-3f;
        lamr = (3.0f + PS(mu_r) + 0.672f) / mvd_r[k];
        nr[k] = PA1(crg, 2) * PS(org3) * rr[k] * tempo_pow(lamr, PS(bm_r)) / PS(am_r);
      }
      lamr = tempo_pow((PS(am_r) * PA1(crg, 3) * PS(org2) * nr[k] / rr[k]), PS(obmr));
      mvd_r[k] = (3.0f + PS(mu_r) + 0.672f) / lamr;
      if (mvd_r[k] > PS(d0r_max)) {
        hit_limit = true;
        mvd_r[k] = PS(d0r_max);
        lamr = (3.0f + PS(mu_r) + 0.672f) / mvd_r[k];
        nr[k] = PA1(crg, 2) * PS(org3) * rr[k] * tempo_pow(lamr, PS(bm_r)) / PS(am_r);
      } else if (mvd_r[k] < PS(d0r) * 0.75f) {
        hit_limit = true;
        mvd_r[k] = PS(d0r) * 0.75f;
        lamr = (3.0f + PS(mu_r) + 0.672f) / mvd_r[k];
        nr[k] = PA1(crg, 2) * PS(org3) * rr[k] * tempo_pow(lamr, PS(bm_r)) / PS(am_r);
      }
      if (hit_limit) nrten[k] = (nr[k] / rho[k] - nr1d[k]) * C.global_inverse_dt;
      nr1d[k] = PA1(crg, 2) * PS(org3) * qr1d[k] * tempo_pow(lamr, PS(bm_r)) / PS(am_r);
      ilamr[k] = 1.0f / lamr;
    } else {
      l_qr[k] = false;
      rr[k] = PS(r1);
      nr[k] = PS(r2);
      mvd_r[k] = PS(d0r);
      ilamr[k] = 0.0f;
      qrten[k] = -qr1d[k] * C.global_inverse_dt;
      nrten[k] = -nr1d[k] * C.global_inverse_dt;
      qr1d[k] = 0.0f;
      nr1d[k] = 0.0f;
    }
  }
}

// 1012-1082 (optional dt never passed by tempo_main)
TEMPO_HDN inline void ice_check_and_update(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rho, TSP<bool> l_qi, TSP<ad_t> qi1d, TSP<ad_t> ni1d, TSP<ad_t> ri, TSP<ad_t> ni,
    TSP<ad_t> qiten, TSP<ad_t> niten, TSP<ad_t> ilami) {
  const ad_t dt_ = C.global_dt;
  const ad_t odt_ = 1.0f / dt_;
  ad_t lami, xdi;
  for (int k = 1; k <= nz; ++k) {
    bool hit_limit = false;
    if (qi1d[k] + qiten[k] * dt_ > PS(r1)) {
      l_qi[k] = true;
      ri[k] = (qi1d[k] + qiten[k] * dt_) * rho[k];
      qi1d[k] = qi1d[k] + qiten[k] * dt_;
      ni[k] = tmax(PS(r2), (ni1d[k] + niten[k] * dt_) * rho[k]);
      if (ni[k] <= PS(r2)) {
        hit_limit = true;
        lami = PA1(cie, 2) / 5.e-6f;
        ni[k] = tmin(PS(max_ni), PA1(cig, 1) * PS(oig2) * ri[k] / PS(am_i) * tempo_pow(lami, PS(bm_i)));
      }
      lami = tempo_pow((PS(am_i) * PA1(cig, 2) * PS(oig1) * ni[k] / ri[k]), PS(obmi));
      xdi = (PS(bm_i) + PS(mu_i) + 1.0f) / lami;
      if (xdi < 5.e-6f) {
        hit_limit = true;
        lami = PA1(cie, 2) / 5.e-6f;
        ni[k] = tmin(PS(max_ni), PA1(cig, 1) * PS(oig2) * ri[k] / PS(am_i) * tempo_pow(lami, PS(bm_i)));
      } else if (xdi > PS(d0s)) {
        hit_limit = true;
        lami = PA1(cie, 2) / PS(d0s);
        ni[k] = PA1(cig, 1) * PS(oig2) * ri[k] / PS(am_i) * tempo_pow(lami, PS(bm_i));
      }
      if (hit_limit) niten[k] = (ni[k] / rho[k] - ni1d[k]) * odt_;
      ni1d[k] = tmax(PS(r2) / rho[k],
          tmin(PA1(cig, 1) * PS(oig2) * qi1d[k] / PS(am_i) * tempo_pow(lami, PS(bm_i)), PS(max_ni) / rho[k]));
      ilami[k] = 1.0f / lami;
    } else {
      l_qi[k] = false;
      ri[k] = PS(r1);
      ni[k] = PS(r2);
      ilami[k] = 0.0f;
      qiten[k] = -qi1d[k] * odt_;
      niten[k] = -ni1d[k] * odt_;
      qi1d[k] = 0.0f;
      ni1d[k] = 0.0f;
    }
  }
}

// 1085-1117
TEMPO_HDN inline void snow_check_and_update(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rho, TSP<bool> l_qs, TSP<ad_t> qs1d, TSP<ad_t> rs, TSP<ad_t> qsten) {
  const ad_t dt_ = C.global_dt;
  const ad_t odt_ = 1.0f / dt_;
  for (int k = 1; k <= nz; ++k) {
    if (qs1d[k] + qsten[k] * dt_ > PS(r1)) {
      l_qs[k] = true;
      rs[k] = (qs1d[k] + qsten[k] * dt_) * rho[k];
      qs1d[k] = qs1d[k] + qsten[k] * dt_;
    } else {
      l_qs[k] = false;
      rs[k] = PS(r1);
      qsten[k] = -qs1d[k] * odt_;
      qs1d[k] = 0.0f;
    }
  }
}

// 1120-1213
TEMPO_HDN inline void graupel_check_and_update(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rho, TSP<bool> l_qg, TSP<ad_t> qg1d, TSP<ad_t> ng1d, TSP<ad_t> qb1d, TSP<ad_t> rg,
    TSP<ad_t> ng, TSP<ad_t> rb, TSP<int> idx, TSP<ad_t> qgten, TSP<ad_t> ngten, TSP<ad_t> qbten,
    TSP<ad_t> ilamg, TSP<ad_t> mvd_g) {
  const int nrhg = PI(nrhg);
  ad_t lamg = 0.0f, ygra1, zans1, n0_exp, lam_exp;
  for (int k = 1; k <= nz; ++k) {
    bool hit_limit = false;
    if (qg1d[k] + qgten[k] * C.global_dt > PS(r1)) {
      l_qg[k] = true;
      rg[k] = (qg1d[k] + qgten[k] * C.global_dt) * rho[k];
      qg1d[k] = qg1d[k] + qgten[k] * C.global_dt;
      if (ng1d != nullptr && qb1d != nullptr) {
        ng[k] = tmax(PS(r2), (ng1d[k] + ngten[k] * C.global_dt) * rho[k]);
        rb[k] = tmin(tmax(rg[k] * PS(meters3_to_liters) / PA1(rho_g, nrhg),
                          (qb1d[k] + qbten[k] * C.global_dt) * rho[k]),
                     rg[k] * PS(meters3_to_liters) / PA1(rho_g, 1));
        idx[k] = imax(1, imin(tnint(10.0f * rg[k] / rb[k]) + 1, nrhg));
        if (ng[k] <= PS(r2)) {
          hit_limit = true;
          mvd_g[k] = 1.5e-3f;
          lamg = (3.0f + PS(mu_g) + 0.672f) / mvd_g[k];
          ng[k] = PA2(cgg, 2, 1) * PS(ogg3) * rg[k] * tempo_pow(lamg, PS(bm_g)) / PA1(am_g, idx[k]);
        }
        lamg = tempo_pow((PA1(am_g, idx[k]) * PA2(cgg, 3, 1) * PS(ogg2) * ng[k] / rg[k]), PS(obmg));
        mvd_g[k] = (3.0f + PS(mu_g) + 0.672f) / lamg;
        if (mvd_g[k] > 25.4e-3f) {
          hit_limit = true;
          mvd_g[k] = 25.4e-3f;
          lamg = (3.0f + PS(mu_g) + 0.672f) / mvd_g[k];
          ng[k] = PA2(cgg, 2, 1) * PS(ogg3) * rg[k] * tempo_pow(lamg, PS(bm_g)) / PA1(am_g, idx[k]);
        } else if (mvd_g[k] < PS(d0r)) {
          hit_limit = true;
          mvd_g[k] = PS(d0r);
          lamg = (3.0f + PS(mu_g) + 0.672f) / mvd_g[k];
          ng[k] = PA2(cgg, 2, 1) * PS(ogg3) * rg[k] * tempo_pow(lamg, PS(bm_g)) / PA1(am_g, idx[k]);
        }
        if (hit_limit) ngten[k] = (ng[k] / rho[k] - ng1d[k]) * C.global_inverse_dt;
        ng1d[k] = PA2(cgg, 2, 1) * PS(ogg3) * qg1d[k] * tempo_pow(lamg, PS(bm_g)) / PA1(am_g, idx[k]);
        qb1d[k] = tmin(tmax(qg1d[k] * PS(meters3_to_liters) / PA1(rho_g, nrhg),
                            qb1d[k] + qbten[k] * C.global_dt),
                       PS(meters3_to_liters) * qg1d[k] / PA1(rho_g, 1));
        idx[k] = imax(1, imin(tnint(10.0f * qg1d[k] / qb1d[k]) + 1, nrhg));
      } else {
        idx[k] = PI(idx_bg1);
        ygra1 = tempo_log10(tmax(1.e-9f, rg[k]));
        zans1 = 3.4f + 2.0f / 7.0f * (ygra1 + 8.0f);
        n0_exp = tmax(PS(gonv_min), tmin(tempo_pow(10.0f, zans1), PS(gonv_max)));
        lam_exp = tempo_pow((n0_exp * PA1(am_g, idx[k]) * PA2(cgg, 1, 1) / rg[k]), PS(oge1));
        lamg = lam_exp * tempo_pow((PA2(cgg, 3, 1) * PS(ogg2) * PS(ogg1)), PS(obmg));
        ng[k] = PA2(cgg, 2, 1) * PS(ogg3) * rg[k] * tempo_pow(lamg, PS(bm_g)) / PA1(am_g, idx[k]);
        rb[k] = PS(meters3_to_liters) * rg[k] / PA1(rho_g, idx[k]);
      }
      ilamg[k] = 1.0f / lamg;
      mvd_g[k] = (3.0f + PS(mu_g) + 0.672f) * ilamg[k];
    } else {
      l_qg[k] = false;
      rg[k] = PS(r1);
      ng[k] = PS(r2);
      mvd_g[k] = PS(d0g);
      ilamg[k] = 0.0f;
      idx[k] = PI(idx_bg1);
      rb[k] = PS(meters3_to_liters) * PS(r1) / PA1(rho_g, idx[k]);
      qgten[k] = -qg1d[k] * C.global_inverse_dt;
      qg1d[k] = 0.0f;
      if (ng1d != nullptr && qb1d != nullptr) {
        ngten[k] = -ng1d[k] * C.global_inverse_dt;
        qbten[k] = -qb1d[k] * C.global_inverse_dt;
        ng1d[k] = 0.0f;
        qb1d[k] = 0.0f;
      }
    }
  }
}

// v3.2.5 main.F90:1410-1448 (v3.2.0 #48 hail-hyperaware)
TEMPO_HDN inline void hail_check_and_update(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rho, TSP<bool> l_qh, TSP<ad_t> qh1d, TSP<ad_t> rh, TSP<ad_t> nh, TSP<ad_t> qhten,
    TSP<ad_t> ilamh) {
  const int nrhg = PI(nrhg);
  ad_t lamh, ygra1, zans1, n0_exp, lam_exp;
  for (int k = 1; k <= nz; ++k) {
    if (qh1d[k] + qhten[k] * C.global_dt > PS(r1)) {
      l_qh[k] = true;
      rh[k] = (qh1d[k] + qhten[k] * C.global_dt) * rho[k];
      ygra1 = tempo_log10(tmax(1.e-9f, rh[k]));
      zans1 = 3.0f + 2.0f / 7.0f * (ygra1 + 8.0f);
      n0_exp = tmax(PS(gonv_min), tmin(tempo_pow(10.0f, zans1), PS(gonv_max)));
      lam_exp = tempo_pow((n0_exp * PA1(am_g, nrhg) * PA2(cgg, 1, 1) / rh[k]), PS(oge1));
      lamh = lam_exp * tempo_pow((PA2(cgg, 3, 1) * PS(ogg2) * PS(ogg1)), PS(obmg));
      ilamh[k] = 1.0f / lamh;
      nh[k] = PA2(cgg, 2, 1) * PS(ogg3) * rh[k] * tempo_pow(lamh, PS(bm_g)) / PA1(am_g, nrhg);
      qh1d[k] = qh1d[k] + qhten[k] * C.global_dt;
    } else {
      l_qh[k] = false;
      rh[k] = PS(r1);
      nh[k] = PS(r2);
      ilamh[k] = 0.0f;
      qhten[k] = -qh1d[k] * C.global_inverse_dt;
      qh1d[k] = 0.0f;
    }
  }
}

// v3.2.5 main.F90:980-1040
TEMPO_HDN inline void compute_hail_fraction(const TempoParams& P, int nz, TSP<const bool> l_qg,
    TSP<const ad_t> qg1d, TSP<const ad_t> mvd_g, TSP<const int> idx_bg, TSP<const ad_t> qr1d,
    TSP<const ad_t> qc1d, TSP<const ad_t> temp, TSP<const ad_t> tcond, TSP<const ad_t> diffu,
    TSP<const ad_t> delqvs, TSP<ad_t> qh1d, TSP<ad_t> hail_fraction) {
  const ad_t t0 = PS(t0);
  ad_t tempc, melt_prefactor, rho_g_val;
  for (int k = 1; k <= nz; ++k) {
    hail_fraction[k] = 0.0f;
    qh1d[k] = 0.0f;
    tempc = temp[k] - t0;
    melt_prefactor = tempc * tcond[k] - PS(lvap0) * diffu[k] * delqvs[k];
    rho_g_val = PA1(rho_g, idx_bg[k]);
    if (l_qg[k]) {
      if (rho_g_val >= 350.0f && qg1d[k] > 1.e-6f) {
        if (mvd_g[k] > 2.e-3f && tempc <= 0.0f) hail_fraction[k] = 0.1f;
        if (qg1d[k] > 5.e-4f) {
          hail_fraction[k] = tmax(tmin(tempo_exp(12.0f * (rho_g_val / 1070.0f) - 9.9f) + 0.1f, 1.0f), 0.1f);
          if (mvd_g[k] > 2.e-3f) hail_fraction[k] = hail_fraction[k] + (mvd_g[k] * 1000.0f - 2.0f) * 0.1f;
          hail_fraction[k] = tmax(tmin(hail_fraction[k], 0.5f), 0.2f);
          if (qr1d[k] + qc1d[k] > 1.e-3f) {
            if (qg1d[k] > 1.e-3f && rho_g_val > 699.0f) hail_fraction[k] = hail_fraction[k] + 0.2f;
          } else {
            if (rho_g_val < 699.0f && qg1d[k] > 5.e-3f) {
              hail_fraction[k] = tmin(hail_fraction[k], tmin(0.001f / qg1d[k], 1.0f) * 0.5f);
            }
          }
          qh1d[k] = hail_fraction[k] * qg1d[k];
          if (rho_g_val >= 749.0f && melt_prefactor > PS(eps) && tempc > 0.0f) {
            if (mvd_g[k] > 2.e-3f) {
              hail_fraction[k] = hail_fraction[k]
                  + (1.0f - tmax(tmin((1.0f / (1.0f + tempo_exp(temp[k] - t0 - 5.0f))), 1.0f), 0.0f));
              hail_fraction[k] = tmin(hail_fraction[k], 0.8f + (mvd_g[k] * 1000.0f - 6.0f) * 0.1f);
              hail_fraction[k] = tmax(tmin(hail_fraction[k], 0.8f), 0.0f);
            } else {
              hail_fraction[k] = 0.0f;
            }
            qh1d[k] = hail_fraction[k] * qg1d[k];
          }
        }
      }
    }
  }
}

// 1216-1242
TEMPO_HDN inline void graupel_init(const TempoParams& P, int nz, TSP<const ad_t> rho,
    TSP<const ad_t> qg1d, TSP<ad_t> ng1d, TSP<ad_t> qb1d) {
  for (int k = 1; k <= nz; ++k) {
    if (qg1d[k] > PS(r1)) {
      ad_t rg = qg1d[k] * rho[k];
      ad_t rb = rg * PS(meters3_to_liters) / PA1(rho_g, PI(idx_bg1));
      int idx = imax(1, imin(tnint(10.0f * rg / rb) + 1, PI(nrhg)));
      ad_t mvd_g = 5.e-3f;
      ad_t lamg = (3.0f + PS(mu_g) + 0.672f) / mvd_g;
      ad_t ng = PA2(cgg, 2, 1) * PS(ogg3) * rg * tempo_pow(lamg, PS(bm_g)) / PA1(am_g, idx);
      ng1d[k] = ng / rho[k];
      qb1d[k] = rb / rho[k];
    }
  }
}

// 1245-1292
TEMPO_HDN inline void thermo_vars(const TempoParams& P, int nz, TSP<const ad_t> qv,
    TSP<const ad_t> temp, TSP<const ad_t> pres, TSP<const ad_t> rho, TSP<ad_t> rhof, TSP<ad_t> rhof2,
    TSP<ad_t> qvs, TSP<ad_t> delqvs, TSP<ad_t> qvsi, TSP<ad_t> satw, TSP<ad_t> sati, TSP<ad_t> ssatw,
    TSP<ad_t> ssati, TSP<ad_t> diffu, TSP<ad_t> visco, TSP<ad_t> vsc2, TSP<ad_t> ocp, TSP<ad_t> lvap,
    TSP<ad_t> tcond, TSP<ad_t> lvt2, TSP<bool> supersaturated) {
  const ad_t t0 = PS(t0);
  *supersaturated = false;
  for (int k = 1; k <= nz; ++k) {
    ad_t otemp = 1.0f / temp[k];
    ad_t tempc = temp[k] - t0;
    rhof[k] = sqrt(PS(rho_not) / rho[k]);
    rhof2[k] = sqrt(rhof[k]);
    qvs[k] = calc_rslf(pres[k], temp[k]);
    delqvs[k] = tmax(0.0f, calc_rslf(pres[k], t0) - qv[k]);
    if (tempc <= 0.0f) {
      qvsi[k] = calc_rsif(pres[k], temp[k]);
    } else {
      qvsi[k] = qvs[k];
    }
    satw[k] = qv[k] / qvs[k];
    sati[k] = qv[k] / qvsi[k];
    ssatw[k] = satw[k] - 1.0f;
    ssati[k] = sati[k] - 1.0f;
    if (fabs(ssatw[k]) < PS(eps)) ssatw[k] = 0.0f;
    if (fabs(ssati[k]) < PS(eps)) ssati[k] = 0.0f;
    if (ssati[k] > 0.0f) *supersaturated = true;
    diffu[k] = 2.11e-5f * tempo_pow((temp[k] / t0), 1.94f) * (101325.0f / pres[k]);
    if (tempc >= 0.0f) {
      visco[k] = (1.718f + 0.0049f * tempc) * 1.0e-5f;
    } else {
      visco[k] = (1.718f + 0.0049f * tempc - 1.2e-5f * tempc * tempc) * 1.0e-5f;
    }
    ocp[k] = 1.0f / (PS(cp) * (1.0f + 0.887f * qv[k]));
    vsc2[k] = sqrt(rho[k] / visco[k]);
    lvap[k] = PS(lvap0) + (2106.0f - 4218.0f) * tempc;
    tcond[k] = (5.69f + 0.0168f * tempc) * 1.0e-5f * 418.936f;
    lvt2[k] = lvap[k] * lvap[k] * ocp[k] * PS(orv) * otemp * otemp;
  }
}

// 1295-1419
TEMPO_HDN inline void check_over_depletion(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rho, TSP<const ad_t> temp, TSP<const ad_t> qvsi, TSP<const ad_t> qv,
    TSP<const bool> l_qc, TSP<const ad_t> rc, TSP<const bool> l_qi, TSP<const ad_t> ri, TSP<const bool> l_qr,
    TSP<const ad_t> rr, TSP<const bool> l_qs, TSP<const ad_t> rs, TSP<const bool> l_qg, TSP<const ad_t> rg,
    TSP<const bool> l_qh, TSP<const ad_t> rh, TempoTend& T) {
  ad_t sump, rate_max, ratio;
  const ad_t eps = PS(eps);
  const bool closed = C.rain_snow_closed_flag != 0;
  for (int k = 1; k <= nz; ++k) {
    sump = T.pri_inu[k] + T.pri_ide[k] + T.prs_ide[k] + T.prs_sde[k] + T.prg_gde[k] + T.pri_iha[k];
    rate_max = (qv[k] - qvsi[k]) * rho[k] * C.global_inverse_dt * 0.999f;
    if ((sump > eps && sump > rate_max) || (sump < -eps && sump < rate_max)) {
      ratio = rate_max / sump;
      T.pri_inu[k] = T.pri_inu[k] * ratio;
      T.pri_ide[k] = T.pri_ide[k] * ratio;
      T.pni_ide[k] = T.pni_ide[k] * ratio;
      T.prs_ide[k] = T.prs_ide[k] * ratio;
      T.prs_sde[k] = T.prs_sde[k] * ratio;
      T.prg_gde[k] = T.prg_gde[k] * ratio;
      T.pri_iha[k] = T.pri_iha[k] * ratio;
    }

    sump = -T.prr_wau[k] - T.pri_wfz[k] - T.prr_rcw[k] - T.prs_scw[k] - T.prg_scw[k] - T.prg_gcw[k]
         - T.prh_hcw[k];
    rate_max = -rc[k] * C.global_inverse_dt;
    if (l_qc[k]) {
      if (sump < rate_max) {
        ratio = rate_max / sump;
        T.prr_wau[k] = T.prr_wau[k] * ratio;
        T.pri_wfz[k] = T.pri_wfz[k] * ratio;
        T.prr_rcw[k] = T.prr_rcw[k] * ratio;
        T.prs_scw[k] = T.prs_scw[k] * ratio;
        T.prg_scw[k] = T.prg_scw[k] * ratio;
        T.prg_gcw[k] = T.prg_gcw[k] * ratio;
        T.prh_hcw[k] = T.prh_hcw[k] * ratio;
      }
    }

    sump = T.pri_ide[k] - T.prs_iau[k] - T.prs_sci[k] - T.pri_rci[k];
    rate_max = -ri[k] * C.global_inverse_dt;
    if (l_qi[k]) {
      if (sump < rate_max) {
        ratio = rate_max / sump;
        T.pri_ide[k] = T.pri_ide[k] * ratio;
        T.prs_iau[k] = T.prs_iau[k] * ratio;
        T.prs_sci[k] = T.prs_sci[k] * ratio;
        T.pri_rci[k] = T.pri_rci[k] * ratio;
        if (closed) {
          T.prr_rci[k] = T.prr_rci[k] * ratio;
          tempo_scale_rain_ice(T, k, ratio);
        }
      }
    }

    sump = -T.prg_rfz[k] - T.pri_rfz[k] - T.prr_rci[k] + T.prr_rcs[k] + T.prr_rcg[k] + T.prr_rch[k];
    rate_max = -rr[k] * C.global_inverse_dt;
    if (l_qr[k]) {
      if (sump < rate_max) {
        ratio = rate_max / sump;
        T.prg_rfz[k] = T.prg_rfz[k] * ratio;
        T.pbg_rfz[k] = T.pbg_rfz[k] * ratio;
        T.pri_rfz[k] = T.pri_rfz[k] * ratio;
        T.prr_rci[k] = T.prr_rci[k] * ratio;
        T.prr_rcs[k] = T.prr_rcs[k] * ratio;
        T.prr_rcg[k] = T.prr_rcg[k] * ratio;
        T.prr_rch[k] = T.prr_rch[k] * ratio;
        if (closed) {
          T.pri_rci[k] = T.pri_rci[k] * ratio;
          tempo_scale_rain_ice(T, k, ratio);
          if (temp[k] < PS(t0)) {
            T.prs_rcs[k] = T.prs_rcs[k] * ratio;
            tempo_scale_rain_snow(T, k, ratio);
          }
        }
      }
    }

    sump = T.prs_sde[k] - T.prs_ihm[k] - T.prr_sml[k] + T.prs_rcs[k];
    rate_max = -rs[k] * C.global_inverse_dt;
    if (l_qs[k]) {
      if (sump < rate_max) {
        ratio = rate_max / sump;
        T.prs_sde[k] = T.prs_sde[k] * ratio;
        T.prs_ihm[k] = T.prs_ihm[k] * ratio;
        T.prr_sml[k] = T.prr_sml[k] * ratio;
        T.prs_rcs[k] = T.prs_rcs[k] * ratio;
        if (closed && temp[k] < PS(t0)) {
          T.prr_rcs[k] = T.prr_rcs[k] * ratio;
          tempo_scale_rain_snow(T, k, ratio);
        }
      }
    }

    sump = T.prg_gde[k] - T.prg_ihm[k] - T.prr_gml[k] + T.prg_rcg[k];
    rate_max = -rg[k] * C.global_inverse_dt;
    if (l_qg[k]) {
      if (sump < rate_max) {
        ratio = rate_max / sump;
        T.prg_gde[k] = T.prg_gde[k] * ratio;
        T.prg_ihm[k] = T.prg_ihm[k] * ratio;
        T.prr_gml[k] = T.prr_gml[k] * ratio;
        T.prg_rcg[k] = T.prg_rcg[k] * ratio;
        T.pbg_rcg[k] = T.pbg_rcg[k] * ratio;
      }
    }

    sump = T.prh_hde[k] - T.prr_hml[k];
    rate_max = -rh[k] * C.global_inverse_dt;
    if (l_qh[k]) {
      if (sump < rate_max) {
        ratio = rate_max / sump;
        T.prr_hml[k] = T.prr_hml[k] * ratio;
        T.prh_hde[k] = T.prh_hde[k] * ratio;
      }
    }

    T.pri_ihm[k] = T.prs_ihm[k] + T.prg_ihm[k];
    ratio = tmin(fabs(T.prr_rcg[k]), fabs(T.prg_rcg[k]));
    T.prr_rcg[k] = ratio * tsign(1.0f, T.prr_rcg[k]);
    T.prg_rcg[k] = -T.prr_rcg[k];
    T.pbg_rcg[k] = PS(meters3_to_liters) * T.prg_rcg[k] / PA1(rho_g, PI(nrhg));
    if (temp[k] >= PS(t0)) {
      ratio = tmin(fabs(T.prr_rcs[k]), fabs(T.prs_rcs[k]));
      T.prr_rcs[k] = ratio * tsign(1.0f, T.prr_rcs[k]);
      T.prs_rcs[k] = -T.prr_rcs[k];
    }
    ratio = tmin(fabs(T.prr_rch[k]), fabs(T.prh_rch[k]));
    T.prr_rch[k] = ratio * tsign(1.0f, T.prr_rch[k]);
    T.prh_rch[k] = ratio * tsign(1.0f, T.prh_rch[k]);
    if (C.rain_snow_closed_flag == 2) {
      // gpuwm 3.0.8 closed-reclosure, opt-in (rain_snow_closed_flag 2): negative losses scaled with their
      // paired counterparts so every species stays non-negative.
      if (l_qr[k]) {
        ad_t r_gain = T.prr_wau[k] + T.prr_rcw[k] + T.prr_sml[k] + T.prr_gml[k] + T.prr_hml[k]
                    + tmax(0.0f, T.prr_rcs[k]) + tmax(0.0f, T.prr_rcg[k]) + tmax(0.0f, T.prr_rch[k]);
        ad_t r_loss = -T.prg_rfz[k] - T.pri_rfz[k] - T.prr_rci[k]
                    + tmin(0.0f, T.prr_rcs[k]) + tmin(0.0f, T.prr_rcg[k]) + tmin(0.0f, T.prr_rch[k]);
        ad_t r_cap = -rr[k] * C.global_inverse_dt - r_gain;
        if (r_loss < r_cap && r_loss < -eps) {
          ratio = tmax(0.0f, r_cap / r_loss);
          T.prg_rfz[k] *= ratio; T.pbg_rfz[k] *= ratio; T.pri_rfz[k] *= ratio;
          T.prr_rci[k] *= ratio; T.pri_rci[k] *= ratio; tempo_scale_rain_ice(T, k, ratio);
          if (T.prr_rcs[k] < 0.0f) {
            T.prr_rcs[k] *= ratio; T.prs_rcs[k] *= ratio;
            if (temp[k] < PS(t0)) tempo_scale_rain_snow(T, k, ratio);
          }
          if (T.prr_rcg[k] < 0.0f) {
            T.prr_rcg[k] *= ratio; T.prg_rcg[k] *= ratio; T.pbg_rcg[k] *= ratio;
          }
          if (T.prr_rch[k] < 0.0f) {
            T.prr_rch[k] *= ratio; T.prh_rch[k] *= ratio;
          }
        }
      }
      if (l_qs[k]) {
        ad_t s_gain = T.prs_iau[k] + T.prs_sci[k] + T.prs_scw[k] + T.prs_ide[k]
                    + tmax(0.0f, T.prs_sde[k]) + tmax(0.0f, T.prs_rcs[k]);
        ad_t s_loss = tmin(0.0f, T.prs_sde[k]) - T.prs_ihm[k] - T.prr_sml[k]
                    + tmin(0.0f, T.prs_rcs[k]);
        ad_t s_cap = -rs[k] * C.global_inverse_dt - s_gain;
        if (s_loss < s_cap && s_loss < -eps) {
          ratio = tmax(0.0f, s_cap / s_loss);
          if (T.prs_sde[k] < 0.0f) T.prs_sde[k] *= ratio;
          T.prs_ihm[k] *= ratio; T.prr_sml[k] *= ratio;
          if (T.prs_rcs[k] < 0.0f) {
            T.prs_rcs[k] *= ratio; T.prr_rcs[k] *= ratio;
            if (temp[k] < PS(t0)) tempo_scale_rain_snow(T, k, ratio);
          }
          T.pri_ihm[k] = T.prs_ihm[k] + T.prg_ihm[k];
        }
      }
      if (l_qg[k]) {
        ad_t g_gain = T.prg_scw[k] + T.prg_rfz[k] + T.prg_gcw[k] + T.prg_rci[k] + T.prg_rcs[k]
                    + tmax(0.0f, T.prg_gde[k]) + tmax(0.0f, T.prg_rcg[k]);
        ad_t g_loss = tmin(0.0f, T.prg_gde[k]) - T.prg_ihm[k] - T.prr_gml[k]
                    + tmin(0.0f, T.prg_rcg[k]);
        ad_t g_cap = -rg[k] * C.global_inverse_dt - g_gain;
        if (g_loss < g_cap && g_loss < -eps) {
          ratio = tmax(0.0f, g_cap / g_loss);
          if (T.prg_gde[k] < 0.0f) T.prg_gde[k] *= ratio;
          T.prg_ihm[k] *= ratio; T.prr_gml[k] *= ratio;
          if (T.prg_rcg[k] < 0.0f) {
            T.prg_rcg[k] *= ratio; T.prr_rcg[k] *= ratio; T.pbg_rcg[k] *= ratio;
          }
          T.pri_ihm[k] = T.prs_ihm[k] + T.prg_ihm[k];
        }
      }
    }
  }
}

// 1422-1494
TEMPO_HDN inline void sum_tendencies(const TempoParams& P, int nz, TSP<const ad_t> rho,
    TSP<const ad_t> temp, TSP<const int> idx, TSP<const ad_t> lvap, TSP<const ad_t> ocp,
    const TempoTend& T, TSP<ad_t> tten, TSP<ad_t> qvten, TSP<ad_t> qcten, TSP<ad_t> ncten,
    TSP<ad_t> qiten, TSP<ad_t> niten, TSP<ad_t> qsten, TSP<ad_t> qrten, TSP<ad_t> nrten, TSP<ad_t> qgten,
    TSP<ad_t> ngten, TSP<ad_t> qbten, TSP<ad_t> qhten) {
  ad_t massg_sources, volg_sources, dens_weight, final_weight, frozen_terms, riming_terms;
  for (int k = 1; k <= nz; ++k) {
    ad_t orho = 1.f / rho[k];
    ad_t lfus2 = PS(lsub) - lvap[k];
    qvten[k] = qvten[k] + (-T.pri_inu[k] - T.pri_iha[k] - T.pri_ide[k] - T.prs_ide[k]
        - T.prs_sde[k] - T.prg_gde[k] - T.prh_hde[k]) * orho;
    qcten[k] = qcten[k] + (-T.prr_wau[k] - T.pri_wfz[k] - T.prr_rcw[k] - T.prs_scw[k]
        - T.prg_scw[k] - T.prg_gcw[k] - T.prh_hcw[k]) * orho;
    ncten[k] = ncten[k] + (-T.pnc_wau[k] - T.pnc_rcw[k] - T.pni_wfz[k] - T.pnc_scw[k]
        - T.pnc_gcw[k] - T.pnc_hcw[k]) * orho;
    qiten[k] = qiten[k] + (T.pri_inu[k] + T.pri_iha[k] + T.pri_ihm[k] + T.pri_wfz[k]
        + T.pri_rfz[k] + T.pri_ide[k] - T.prs_iau[k] - T.prs_sci[k] - T.pri_rci[k]) * orho;
    niten[k] = niten[k] + (T.pni_inu[k] + T.pni_iha[k] + T.pni_ihm[k] + T.pni_wfz[k]
        + T.pni_rfz[k] + T.pni_ide[k] - T.pni_iau[k] - T.pni_sci[k] - T.pni_rci[k]) * orho;
    qrten[k] = qrten[k] + (T.prr_wau[k] + T.prr_rcw[k] + T.prr_sml[k] + T.prr_gml[k]
        + T.prr_rcs[k] + T.prr_rcg[k] + T.prr_rch[k] - T.prg_rfz[k] - T.pri_rfz[k]
        - T.prr_rci[k] + T.prr_hml[k]) * orho;
    nrten[k] = nrten[k] + (T.pnr_wau[k] + T.pnr_sml[k] + T.pnr_gml[k] + T.pnr_hml[k]
        - (T.pnr_rfz[k] + T.pnr_rcr[k] + T.pnr_rcg[k] + T.pnr_rch[k] + T.pnr_rcs[k]
        + T.pnr_rci[k] + T.pni_rfz[k])) * orho;
    qsten[k] = qsten[k] + (T.prs_iau[k] + T.prs_sde[k] + T.prs_sci[k] + T.prs_scw[k]
        + T.prs_rcs[k] + T.prs_ide[k] - T.prs_ihm[k] - T.prr_sml[k]) * orho;
    qgten[k] = qgten[k] + (T.prg_scw[k] + T.prg_rfz[k] + T.prg_gde[k] + T.prg_rcg[k]
        + T.prg_gcw[k] + T.prg_rci[k] + T.prg_rcs[k] - T.prg_ihm[k] - T.prr_gml[k]) * orho;
    ngten[k] = ngten[k] + (T.png_scw[k] + T.png_rfz[k] - T.png_rcg[k] + T.png_rci[k]
        + T.png_rcs[k] + T.png_gde[k] - T.pnr_gml[k]) * orho;
    qbten[k] = qbten[k] + (T.pbg_scw[k] + T.pbg_rfz[k] + T.pbg_gcw[k] + T.pbg_rci[k]
        + T.pbg_rcs[k] + T.pbg_rcg[k] + T.pbg_sml[k] - T.pbg_gml[k]
        + PS(meters3_to_liters) * (T.prg_gde[k] - T.prg_ihm[k]) / PA1(rho_g, 1)) * orho;
    // v3.2.4 #53: raise the volume tendency density when frozen drops
    // dominate graupel growth.
    if (temp[k] < PS(t0)) {
      frozen_terms = T.prg_rfz[k] + T.prg_rcg[k] + T.prg_rci[k] + T.prg_rcs[k];
      riming_terms = T.prg_scw[k] + T.prg_gcw[k];
      massg_sources = frozen_terms + riming_terms;
      volg_sources = T.pbg_scw[k] + T.pbg_gcw[k] + T.pbg_rfz[k] + T.pbg_rcg[k] + T.pbg_rci[k]
                   + T.pbg_rcs[k];
      if (frozen_terms > PS(r1) && frozen_terms > riming_terms) {
        // Upstream defect: v3.2.5 reads final_weight unset when the test
        // below fails (main.F90:1752-1755).  Defined here as 1, no scaling.
        final_weight = 1.0f;
        dens_weight = PA1(rho_g, PI(nrhg)) * frozen_terms / massg_sources;
        if (T.pbg_scw[k] > PS(eps))
          dens_weight = dens_weight + T.prg_scw[k] / T.pbg_scw[k] * (T.prg_scw[k] / massg_sources);
        if (T.pbg_gcw[k] > PS(eps))
          dens_weight = dens_weight + T.prg_gcw[k] / T.pbg_gcw[k] * (T.prg_gcw[k] / massg_sources);
        if (dens_weight > PS(r1) && volg_sources > PS(r1)) {
          final_weight = (1.0f / dens_weight) * (massg_sources / volg_sources);
        }
        if (final_weight <= 1.0f) qbten[k] = qbten[k] * final_weight;
      }
    }
    qhten[k] = qhten[k] + (T.prh_rch[k] + T.prh_hcw[k] + T.prh_hde[k] - T.prr_hml[k]) * orho;
    // v3.2.0 #48 / v3.2.3 #51: freezing heat counts the rain frozen in
    // rain-snow and rain-graupel collection.
    if (temp[k] < PS(t0)) {
      tten[k] = tten[k]
          + (PS(lsub) * ocp[k] * (T.pri_inu[k] + T.pri_ide[k] + T.prs_ide[k] + T.prs_sde[k]
             + T.prg_gde[k] + T.prh_hde[k] + T.pri_iha[k])
             + lfus2 * ocp[k] * (T.pri_wfz[k] + T.pri_rfz[k] + T.prg_rfz[k] + T.prs_scw[k]
             + T.prg_scw[k] + T.prg_gcw[k] + T.prh_hcw[k] - T.prr_rcs[k] + T.prr_rci[k]
             - T.prr_rcg[k] - T.prr_rch[k])) * orho;
    } else {
      tten[k] = tten[k]
          + (PS(lfus) * ocp[k] * (-T.prr_sml[k] - T.prr_gml[k] - T.prr_hml[k] - T.prr_rcg[k]
             - T.prr_rcs[k])
             + PS(lsub) * ocp[k] * (T.prs_sde[k] + T.prg_gde[k] + T.prh_hde[k])) * orho;
    }
  }
}

// 1497-1542.f  precip may be nullptr.  ktop_sedi always passed by tempo_main.
TEMPO_HDN inline void sedimentation(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<ad_t> xr, TSP<const ad_t> vt, TSP<const ad_t> dz1d, TSP<const ad_t> rho, TSP<ad_t> xten,
    ad_t limit, int steps, int ktop_sedi, TSP<ad_t> precip, TSP<ad_t> sed_r) {
  ad_t odz, orho;
  int ktop = ktop_sedi;
  for (int k = nz; k >= 1; --k) {
    sed_r[k] = vt[k] * xr[k];
    // gpuwm 3.0.8 closed: a substep moves at most what the level holds.
    if (C.rain_snow_closed_flag)
      sed_r[k] = tmin(sed_r[k], xr[k] * dz1d[k] * (float)steps * C.global_inverse_dt);
  }
  int k = nz;
  odz = 1.0f / dz1d[k];
  orho = 1.0f / rho[k];
  xten[k] = xten[k] - sed_r[k] * odz * (1.0f / (float)steps) * orho;
  xr[k] = tmax(limit, xr[k] - sed_r[k] * odz * C.global_dt * (1.0f / (float)steps));
  for (k = ktop; k >= 1; --k) {
    odz = 1.0f / dz1d[k];
    orho = 1.0f / rho[k];
    xten[k] = xten[k] + (sed_r[k + 1] - sed_r[k]) * odz * (1.0f / (float)steps) * orho;
    xr[k] = tmax(limit, xr[k] + (sed_r[k + 1] - sed_r[k]) * odz * C.global_dt * (1.0f / (float)steps));
  }
  if (precip != nullptr) {
    // gpuwm 3.0.8 closed: the flux out of the lowest level leaves the column whatever that level holds.
    if (C.rain_snow_closed_flag || xr[1] > PS(low_limit_mass_for_precip)) {
      *precip = *precip + sed_r[1] * C.global_dt * (1.0f / (float)steps);
    }
  }
}

// 1545-1731 semi-Lagrangian sedimentation (Juang and Hong 2010).  W supplies scratch.
TEMPO_HDN inline void semilagrangian_sedimentation(const TempoParams& P, const TempoCtx& C,
    int nz, TempoWorkAD& W, TSP<const ad_t> dz1d, TSP<const ad_t> rho, TSP<ad_t> xr, TSP<ad_t> xten,
    TSP<const ad_t> vt, int steps, ad_t limit, TSP<ad_t> precip) {
  ad_t fa1, fa2, con1, decfl, dip, dim, tl, th, tl2, th2, qqd, qqh, qql, zsum, qsum, orho, dql, dqh;
  TSP<ad_t> zi = W.sl_zi;
  TSP<ad_t> wi = W.sl_wi;
  TSP<ad_t> za = W.sl_za;
  TSP<ad_t> dza = W.sl_dza;
  TSP<ad_t> qa = W.sl_qa;
  TSP<ad_t> qmi = W.sl_qmi;
  TSP<ad_t> qpi = W.sl_qpi;
  TSP<ad_t> net_flx = W.sl_net_flx;
  TSP<ad_t> precip_flx = W.sl_precip_flx;
  TSP<ad_t> rr_save = W.sl_rr_save;
  int k, kk, kb, kt, m;
  for (k = 1; k <= nz + 2; ++k) {
    zi[k] = 0.0f; wi[k] = 0.0f; dza[k] = 0.0f; za[k] = 0.0f; qa[k] = 0.0f; qmi[k] = 0.0f; qpi[k] = 0.0f;
  }
  for (k = 1; k <= nz; ++k) {
    net_flx[k] = 0.0f;
    precip_flx[k] = 0.0f;
    rr_save[k] = xr[k];
  }
  zi[1] = 0.0f;
  for (k = 1; k <= nz; ++k) zi[k + 1] = zi[k] + dz1d[k];
  fa1 = 9.0f / 16.0f;
  fa2 = 1.0f / 16.0f;
  wi[1] = vt[1];
  wi[2] = 0.5f * (vt[2] + vt[1]);
  for (k = 3; k <= nz - 1; ++k) wi[k] = fa1 * (vt[k] + vt[k - 1]) - fa2 * (vt[k + 1] + vt[k - 2]);
  wi[nz] = 0.5f * (vt[nz] + vt[nz - 1]);
  wi[nz + 1] = vt[nz + 1];
  for (k = 2; k <= nz; ++k)
    if (vt[k] == 0.0f) wi[k] = vt[k - 1];
  con1 = 0.05f;
  for (k = nz; k >= 1; --k) {
    decfl = (wi[k + 1] - wi[k]) * C.global_dt * (1.0f / (float)steps) / dz1d[k];
    if (decfl > con1) wi[k] = wi[k + 1] - con1 * dz1d[k] * C.global_inverse_dt * (float)steps;
  }
  for (k = 1; k <= nz + 1; ++k) za[k] = zi[k] - wi[k] * C.global_dt * (1.0f / (float)steps);
  za[nz + 2] = zi[nz + 1];
  for (k = 1; k <= nz + 1; ++k) dza[k] = za[k + 1] - za[k];
  for (k = 1; k <= nz; ++k) qa[k] = xr[k] * dz1d[k] / dza[k];
  qa[nz + 1] = 0.0f;
  for (k = 2; k <= nz; ++k) {
    dip = (qa[k + 1] - qa[k]) / (dza[k + 1] + dza[k]);
    dim = (qa[k] - qa[k - 1]) / (dza[k - 1] + dza[k]);
    if (dip * dim <= 0.0f) {
      qmi[k] = qa[k];
      qpi[k] = qa[k];
    } else {
      qpi[k] = qa[k] + 0.5f * (dip + dim) * dza[k];
      qmi[k] = 2.0f * qa[k] - qpi[k];
      if ((C.rain_snow_closed_flag ? qpi[k] < 0.0f : qpi[k] > 0.0f) || qmi[k] < 0.0f) {
        qpi[k] = qa[k];
        qmi[k] = qa[k];
      }
    }
  }
  qpi[1] = qa[1];
  qmi[1] = qa[1];
  qmi[nz + 1] = qa[nz + 1];
  qpi[nz + 1] = qa[nz + 1];

  kb = 1;
  kt = 1;
  for (k = 1; k <= nz; ++k) {
    kb = imax(kb - 1, 1);
    kt = imax(kt - 1, 1);
    if (zi[k] >= za[nz + 1]) {
      break;
    } else {
      for (kk = kb; kk <= nz; ++kk) {
        if (zi[k] <= za[kk + 1]) {
          kb = kk;
          break;
        }
      }
      for (kk = kt; kk <= nz + 2; ++kk) {
        if (zi[k + 1] <= za[kk]) {
          kt = kk;
          break;
        }
      }
      kt = kt - 1;
      if (kt == kb) {
        tl = (zi[k] - za[kb]) / dza[kb];
        th = (zi[k + 1] - za[kb]) / dza[kb];
        tl2 = tl * tl;
        th2 = th * th;
        qqd = 0.5f * (qpi[kb] - qmi[kb]);
        qqh = qqd * th2 + qmi[kb] * th;
        qql = qqd * tl2 + qmi[kb] * tl;
        xr[k] = (qqh - qql) / (th - tl);
      } else if (kt > kb) {
        tl = (zi[k] - za[kb]) / dza[kb];
        tl2 = tl * tl;
        qqd = 0.5f * (qpi[kb] - qmi[kb]);
        qql = qqd * tl2 + qmi[kb] * tl;
        dql = qa[kb] - qql;
        zsum = (1.0f - tl) * dza[kb];
        qsum = dql * dza[kb];
        if (kt - kb > 1) {
          for (m = kb + 1; m <= kt - 1; ++m) {
            zsum = zsum + dza[m];
            qsum = qsum + qa[m] * dza[m];
          }
        }
        th = (zi[k + 1] - za[kt]) / dza[kt];
        th2 = th * th;
        qqd = 0.5f * (qpi[kt] - qmi[kt]);
        dqh = qqd * th2 + qmi[kt] * th;
        zsum = zsum + th * dza[kt];
        qsum = qsum + dqh * dza[kt];
        xr[k] = qsum / zsum;
      }
    }
    orho = 1.0f / rho[k];
    xr[k] = tmax(xr[k], limit);
    xten[k] = xten[k] + (xr[k] - rr_save[k]) * orho * C.global_inverse_dt;
  }

  for (k = 1; k <= nz; ++k) {
    if (za[k] < 0.0f && za[k + 1] <= 0.0f) {
      if (precip != nullptr) *precip = *precip + qa[k] * dza[k];
      net_flx[k] = qa[k] * dza[k];
    } else if (za[k] < 0.0f && za[k + 1] > 0.0f) {
      th = (0.0f - za[k]) / dza[k];
      th2 = th * th;
      qqd = 0.5f * (qpi[k] - qmi[k]);
      qqh = qqd * th2 + qmi[k] * th;
      if (precip != nullptr) *precip = *precip + qqh * dza[k];
      net_flx[k] = qqh * dza[k];
      break;
    }
  }
  for (k = nz; k >= 1; --k) {
    if (k == nz) precip_flx[k] = net_flx[k];
    else precip_flx[k] = precip_flx[k + 1] + net_flx[k];
  }
}

// 1734-1771
TEMPO_HDN inline void rain_fallspeed(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rhof, TSP<const bool> l_qr, TSP<const ad_t> rr, TSP<const ad_t> ilamr,
    TSP<const ad_t> dz1d, TSP<ad_t> vt, TSP<ad_t> vtn, TSP<int> substeps_sedi, TSP<int> ktop_sedi) {
  ad_t dz_by_vt, lamr;
  if (ktop_sedi) *ktop_sedi = 1;
  if (substeps_sedi) *substeps_sedi = 1;
  for (int k = nz; k >= 1; --k) {
    if (rr[k] > PS(r1)) {
      lamr = 1.0f / ilamr[k];
      vt[k] = rhof[k] * PS(av_r) * PA1(crg, 6) * PS(org3) * tempo_pow(lamr, PA1(cre, 3))
            * (tempo_pow((lamr + PS(fv_r)), (-PA1(cre, 6))));
      vtn[k] = rhof[k] * PS(av_r) * PA1(crg, 7) / PA1(crg, 12) * tempo_pow(lamr, PA1(cre, 12))
             * (tempo_pow((lamr + PS(fv_r)), (-PA1(cre, 7))));
    } else {
      vt[k] = vt[k + 1];
      vtn[k] = vtn[k + 1];
    }
    if (tmax(vt[k], vtn[k]) > 1.e-3f) {
      if (ktop_sedi) *ktop_sedi = imax(*ktop_sedi, k);
      dz_by_vt = dz1d[k] / (tmax(vt[k], vtn[k]));
      if (substeps_sedi) *substeps_sedi = imax(*substeps_sedi, (int)(C.global_dt / dz_by_vt + 1.0f));
    }
  }
  if (ktop_sedi) {
    if (*ktop_sedi == nz) *ktop_sedi = nz - 1;
  }
}

// v3.2.5 main.F90:2056-2093
TEMPO_HDN inline void hail_fallspeed(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rhof, TSP<const ad_t> rh, TSP<const ad_t> ilamh, TSP<const ad_t> dz1d, TSP<ad_t> vt,
    TSP<int> substeps_sedi, TSP<int> ktop_sedi) {
  ad_t dz_by_vt, vth;
  const int nrhg = PI(nrhg);
  if (ktop_sedi) *ktop_sedi = 1;
  if (substeps_sedi) *substeps_sedi = 1;
  for (int k = nz; k >= 1; --k) {
    if (rh[k] > PS(r1)) {
      vth = rhof[k] * PA1(av_g, nrhg) * PA2(cgg, 6, nrhg) * PS(ogg3) * tempo_pow(ilamh[k], PA1(bv_g, nrhg));
      vt[k] = vth;
    } else {
      vt[k] = vt[k + 1];
    }
    if (vt[k] > 1.e-3f) {
      if (ktop_sedi) *ktop_sedi = imax(*ktop_sedi, k);
      dz_by_vt = dz1d[k] / vt[k];
      if (substeps_sedi) *substeps_sedi = imax(*substeps_sedi, (int)(C.global_dt / dz_by_vt + 1.0f));
    }
  }
  if (ktop_sedi) {
    if (*ktop_sedi == nz) *ktop_sedi = nz - 1;
  }
}

// 1774-1828.f  has_qb1d = present(qb1d).
TEMPO_HDN inline void graupel_fallspeed(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rhof, TSP<const ad_t> rho, TSP<const ad_t> visco, TSP<const bool> l_qg,
    TSP<const ad_t> rg, TSP<const ad_t> rb, bool has_qb1d, TSP<const int> idx, TSP<const ad_t> ilamg,
    TSP<const ad_t> dz1d, TSP<ad_t> vt, TSP<ad_t> vtn, TSP<int> substeps_sedi, TSP<int> ktop_sedi) {
  ad_t dz_by_vt, dens_g, afall, bfall;
  const int nrhg = PI(nrhg);
  if (ktop_sedi) *ktop_sedi = 1;
  if (substeps_sedi) *substeps_sedi = 1;
  for (int k = nz; k >= 1; --k) {
    if (rg[k] > PS(r1)) {
      if (has_qb1d) {
        dens_g = tmax(PA1(rho_g, 1), tmin(PS(meters3_to_liters) * rg[k] / rb[k], PA1(rho_g, nrhg)));
        // v3.2.0 #48: constant reference density (earth_gravity = 9.8f)
        afall = tempo_pow((4.0f * dens_g * 9.8f / (3.0f * 0.504843467198652f * PS(rho_not))), PS(b_coeff));
        bfall = 3.0f * PS(b_coeff) - 1.0f;
      } else {
        afall = PS(av_g_old);
        bfall = PS(bv_g_old);
      }
      vt[k] = rhof[k] * afall * PA2(cgg, 6, idx[k]) * PS(ogg3) * tempo_pow(ilamg[k], bfall);
      if (PS(mu_g) == 0) {
        vtn[k] = rhof[k] * afall * PA2(cgg, 7, idx[k]) / PA2(cgg, 12, idx[k]) * tempo_pow(ilamg[k], bfall);
      } else {
        vtn[k] = rhof[k] * afall * PA2(cgg, 8, idx[k]) * PS(ogg2) * tempo_pow(ilamg[k], bfall);
      }
    } else {
      vt[k] = vt[k + 1];
      vtn[k] = vtn[k + 1];
    }
    if (vt[k] > 1.e-3f) {
      if (ktop_sedi) *ktop_sedi = imax(*ktop_sedi, k);
      dz_by_vt = dz1d[k] / vt[k];
      if (substeps_sedi) *substeps_sedi = imax(*substeps_sedi, (int)(C.global_dt / dz_by_vt + 1.0f));
    }
  }
  if (ktop_sedi) {
    if (*ktop_sedi == nz) *ktop_sedi = nz - 1;
  }
}

// 1831-1885
TEMPO_HDN inline void snow_fallspeed(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rhof, TSP<const bool> l_qs, TSP<const ad_t> rs, TSP<const ad_t> prr_sml,
    TSP<const ad_t> smob, TSP<const ad_t> smoc, TSP<const ad_t> rr, TSP<const ad_t> vtrr,
    TSP<const ad_t> dz1d, TSP<ad_t> vt, TSP<const ad_t> vtboost, TSP<int> substeps_sedi, TSP<int> ktop_sedi) {
  ad_t dz_by_vt, vts, sr, xds, mrat, ils1, ils2, t1_vts, t2_vts, t3_vts, t4_vts;
  if (ktop_sedi) *ktop_sedi = 1;
  if (substeps_sedi) *substeps_sedi = 1;
  for (int k = nz; k >= 1; --k) {
    if (rs[k] > PS(r1)) {
      xds = smoc[k] / smob[k];
      mrat = 1.0f / xds;
      ils1 = 1.0f / (mrat * PS(lam0) + PS(fv_s));
      ils2 = 1.0f / (mrat * PS(lam1) + PS(fv_s));
      t1_vts = PS(kap0) * PA1(csg, 4) * tempo_pow(ils1, PA1(cse, 4));
      t2_vts = PS(kap1) * tempo_pow(mrat, PS(mu_s)) * PA1(csg, 10) * tempo_pow(ils2, PA1(cse, 10));
      ils1 = 1.0f / (mrat * PS(lam0));
      ils2 = 1.0f / (mrat * PS(lam1));
      t3_vts = PS(kap0) * PA1(csg, 1) * tempo_pow(ils1, PA1(cse, 1));
      t4_vts = PS(kap1) * tempo_pow(mrat, PS(mu_s)) * PA1(csg, 7) * tempo_pow(ils2, PA1(cse, 7));
      vts = rhof[k] * PS(av_s) * (t1_vts + t2_vts) / (t3_vts + t4_vts);
      if (prr_sml[k] > 0.0f) {
        sr = rs[k] / (rs[k] + rr[k]);
        vt[k] = vts * sr + (1.0f - sr) * vtrr[k];
      } else {
        vt[k] = vts * vtboost[k];
      }
    } else {
      vt[k] = vt[k + 1];
    }
    if (vt[k] > 1.e-3f) {
      if (ktop_sedi) *ktop_sedi = imax(*ktop_sedi, k);
      dz_by_vt = dz1d[k] / vt[k];
      if (substeps_sedi) *substeps_sedi = imax(*substeps_sedi, (int)(C.global_dt / dz_by_vt + 1.0f));
    }
  }
  if (ktop_sedi) {
    if (*ktop_sedi == nz) *ktop_sedi = nz - 1;
  }
}

// 1888-1920
TEMPO_HDN inline void ice_fallspeed(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rhof, TSP<const bool> l_qi, TSP<const ad_t> ri, TSP<const ad_t> ilami,
    TSP<const ad_t> dz1d, TSP<ad_t> vt, TSP<ad_t> vtn, TSP<int> substeps_sedi, TSP<int> ktop_sedi) {
  ad_t dz_by_vt;
  *ktop_sedi = 1;
  *substeps_sedi = 1;
  for (int k = nz; k >= 1; --k) {
    if (ri[k] > PS(r1)) {
      vt[k] = rhof[k] * PS(av_i) * PA1(cig, 3) * PS(oig2) * tempo_pow(ilami[k], PS(bv_i));
      vtn[k] = rhof[k] * PS(av_i) * PA1(cig, 6) / PA1(cig, 7) * tempo_pow(ilami[k], PS(bv_i));
    } else {
      vt[k] = vt[k + 1];
      vtn[k] = vtn[k + 1];
    }
    if (vt[k] > 1.e-3f) {
      *ktop_sedi = imax(*ktop_sedi, k);
      dz_by_vt = dz1d[k] / vt[k];
      *substeps_sedi = imax(*substeps_sedi, (int)(C.global_dt / dz_by_vt + 1.0f));
    }
  }
  if (*ktop_sedi == nz) *ktop_sedi = nz - 1;
}

// 1923-1955
TEMPO_HDN inline void cloud_fallspeed(const TempoParams& P, const TempoCtx& C, int nz,
    TSP<const ad_t> rhof, TSP<const ad_t> w1d, TSP<const bool> l_qc, TSP<const ad_t> rc,
    TSP<const ad_t> nc, TSP<const ad_t> ilamc, TSP<const ad_t> dz1d, TSP<ad_t> vt, TSP<ad_t> vtn,
    TSP<int> ktop_sedi) {
  ad_t hgt;
  int nu_c;
  *ktop_sedi = 1;
  hgt = 0.0f;
  for (int k = 1; k <= nz - 1; ++k) {
    if (rc[k] > PS(r2)) *ktop_sedi = k;
    hgt = hgt + dz1d[k];
    if (hgt > 500.0f) break;
  }
  for (int k = *ktop_sedi; k >= 1; --k) {
    if (rc[k] > PS(r1) && w1d[k] < 0.1f) {
      nu_c = get_nuc(P, nc[k]);
      vt[k] = rhof[k] * PS(av_c) * PA2(ccg, 5, nu_c) * PA1(ocg2, nu_c) * tempo_pow(ilamc[k], PS(bv_c));
      vtn[k] = rhof[k] * PS(av_c) * PA2(ccg, 4, nu_c) * PA1(ocg1, nu_c) * tempo_pow(ilamc[k], PS(bv_c));
    }
  }
}

TEMPO_HD void tempo_copy(TSP<ad_t> dst, TSP<const ad_t> src, int n) {
  for (int k = 1; k <= n; ++k) dst[k] = src[k];
}

TEMPO_HD void tempo_fill(TSP<ad_t> dst, ad_t v, int n) {
  for (int k = 1; k <= n; ++k) dst[k] = v;
}

// ---------------------------------------------------------------------------
// tempo_main, v3.2.5 main.F90 lines 75-977.f  Optional Fortran arguments are
// nullable pointers (nc1d, nwfa1d, nifa1d, ng1d, qb1d).  The land1d, ML
// cloud-number, boundary-layer, radiation and cloud-fraction optional arrays
// are not passed by the MPAS/WOOF drivers and are not ported (the qc_bl1d
// effective-radius block is the separate tempo_subgrid_cloud_radii).
// C.first_call_main is tempo_run's is_first_step (itimestep == 1), applied
// to every column (v3.1.1 #38; v3.0.3's SAVE flag seeded the first column).
// ---------------------------------------------------------------------------
TEMPO_HDN inline void tempo_main_column(const TempoParams& P, const TempoCtx& C, int nz,
    TempoWorkAD& W, TSP<ad_t> qv1d, TSP<ad_t> qc1d, TSP<ad_t> qi1d, TSP<ad_t> qr1d, TSP<ad_t> qs1d,
    TSP<ad_t> qg1d, TSP<ad_t> qb1d, TSP<ad_t> ni1d, TSP<ad_t> nr1d, TSP<ad_t> nc1d, TSP<ad_t> ng1d,
    TSP<ad_t> nwfa1d, TSP<ad_t> nifa1d, TSP<ad_t> t1d, TSP<const ad_t> p1d, TSP<const ad_t> w1d,
    TSP<const ad_t> dz1d) {
  TempoTend& T = W.T;
  const int nz1 = nz + 1;
  const int nrhg = PI(nrhg);
  int substeps_sedi, ktop_sedi, n;
  ad_t semi_sedi_factor, tempc, tc0;
  bool do_micro = false, supersaturated = false;
  const ad_t t0 = PS(t0);
  const bool local_first_step = C.first_call_main != 0;
  W.did_micro = 0;

#define TEMPO_TT_ZERO(name) for (int k = 0; k < TEMPO_NZP; ++k) T.name[k] = 0.0f;
  TEMPO_TEND_FIELDS(TEMPO_TT_ZERO)
#undef TEMPO_TT_ZERO

  for (int k = 1; k <= nz; ++k) {
    W.tten[k] = 0.0f; W.qvten[k] = 0.0f; W.qcten[k] = 0.0f; W.qiten[k] = 0.0f; W.qrten[k] = 0.0f;
    W.qsten[k] = 0.0f; W.qgten[k] = 0.0f; W.qhten[k] = 0.0f; W.ngten[k] = 0.0f; W.qbten[k] = 0.0f;
    W.niten[k] = 0.0f; W.nrten[k] = 0.0f; W.ncten[k] = 0.0f; W.nwfaten[k] = 0.0f; W.nifaten[k] = 0.0f;
    W.smo0[k] = 0.0f; W.smo1[k] = 0.0f; W.smo2[k] = 0.0f; W.smob[k] = 0.0f; W.smoc[k] = 0.0f;
    W.smoe[k] = 0.0f; W.smof[k] = 0.0f; W.smog[k] = 0.0f; W.smoz[k] = 0.0f; W.ns[k] = 0.0f;
    W.vtboost[k] = 1.0f;
  }
  for (int k = 1; k <= nz1; ++k) {
    W.vtrr[k] = 0.0f; W.vtnr[k] = 0.0f; W.vtrs[k] = 0.0f; W.vtri[k] = 0.0f; W.vtni[k] = 0.0f;
    W.vtrc[k] = 0.0f; W.vtnc[k] = 0.0f; W.vtrg[k] = 0.0f; W.vtng[k] = 0.0f; W.vtrh[k] = 0.0f;
  }
  W.rain_precip = 0.0f;
  W.cloud_precip = 0.0f;
  W.ice_liquid_equiv_precip = 0.0f;
  W.snow_liquid_equiv_precip = 0.0f;
  W.graupel_liquid_equiv_precip = 0.0f;
  W.hail_liquid_equiv_precip = 0.0f;
  W.frz_rain_precip = 0.0f;
  W.frozen_fraction = 0.0f;
  for (int k = 1; k <= nz; ++k) {
    W.refl10cm[k] = -35.0f; W.re_cloud[k] = 0.0f; W.re_ice[k] = 0.0f; W.re_snow[k] = 0.0f;
    W.max_hail_diameter[k] = 0.0f; W.rain_med_vol_diam[k] = 0.0f; W.graupel_med_vol_diam[k] = 0.0f;
    W.cloud_number_mixing_ratio[k] = 0.0f;
  }

  // initialization
  for (int k = 1; k <= nz; ++k) {
    W.temp[k] = t1d[k];
    W.qv[k] = tmax(PS(min_qv), qv1d[k]);
    W.pres[k] = p1d[k];
    W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
  }

  if (nwfa1d != nullptr) {
    if (local_first_step) {
      ad_t s = 0.0f;
      for (int k = 1; k <= nz; ++k) s += nwfa1d[k];
      if (s < PS(eps)) init_water_friendly_aerosols(P, nz, dz1d, W.nwfa);
    }
  } else {
    init_water_friendly_aerosols(P, nz, dz1d, W.nwfa);
  }
  if (nifa1d != nullptr) {
    if (local_first_step) {
      ad_t s = 0.0f;
      for (int k = 1; k <= nz; ++k) s += nifa1d[k];
      if (s < PS(eps)) init_ice_friendly_aerosols(P, nz, dz1d, W.nifa);
    }
  } else {
    init_ice_friendly_aerosols(P, nz, dz1d, W.nifa);
  }

  aerosol_check_and_update(P, C, nz, W.rho, nwfa1d, nifa1d, W.nwfa, W.nifa, W.nwfaten, W.nifaten);
  rain_check_and_update(P, C, nz, W.rho, W.l_qr, qr1d, nr1d, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
  ice_check_and_update(P, C, nz, W.rho, W.l_qi, qi1d, ni1d, W.ri, W.ni, W.qiten, W.niten, W.ilami);
  snow_check_and_update(P, C, nz, W.rho, W.l_qs, qs1d, W.rs, W.qsten);
  for (int k = 1; k <= nz; ++k) {
    if (W.l_qs[k]) {
      tc0 = tmin(-0.1f, W.temp[k] - t0);
      snow_moments(P, W.rs[k], tc0, &W.smob[k], &W.smoc[k], &W.ns[k], &W.smo0[k], &W.smo1[k],
                   &W.smo2[k], &W.smoe[k], &W.smof[k], &W.smog[k], nullptr);
    }
  }

  // one-moment cloud number: single_moment_nc_opt = 'land' (land1d absent,
  // ml_for_nc off), main.F90:375-391
  TSP<const ad_t> ncsave = nullptr;
  if (nc1d == nullptr) {
    for (int k = 1; k <= nz; ++k) W.nc[k] = PS(nt_c_l);
    tempo_copy(W.ncsave, W.nc, nz);
    ncsave = W.ncsave;
  }

  cloud_check_and_update(P, C, nz, W.rho, W.l_qc, qc1d, nc1d, ncsave, W.rc, W.nc, W.qcten,
                         W.ncten, W.ilamc, W.mvd_c);

  if (local_first_step) {
    if (ng1d != nullptr && qb1d != nullptr) {
      ad_t sq = 0.0f, sn = 0.0f, sb = 0.0f;
      for (int k = 1; k <= nz; ++k) { sq += qg1d[k]; sn += ng1d[k]; sb += qb1d[k]; }
      if (sq > PS(r1) && sn < PS(eps) && sb < PS(eps)) graupel_init(P, nz, W.rho, qg1d, ng1d, qb1d);
    }
  }
  graupel_check_and_update(P, C, nz, W.rho, W.l_qg, qg1d, ng1d, qb1d, W.rg, W.ng, W.rb, W.idx_bg,
                           W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);

#define TEMPO_THERMO()                                                                      \
  thermo_vars(P, nz, W.qv, W.temp, W.pres, W.rho, W.rhof, W.rhof2, W.qvs, W.delqvs, W.qvsi, \
              W.satw, W.sati, W.ssatw, W.ssati, W.diffu, W.visco, W.vsc2, W.ocp, W.lvap,    \
              W.tcond, W.lvt2, &supersaturated)
  TEMPO_THERMO();

  // hail split from graupel (v3.2.0 #48), main.F90:418-445
  for (int k = 1; k <= nz; ++k) {
    W.qh1d[k] = 0.0f;
    W.hail_fraction[k] = 0.0f;
    W.l_qh[k] = false;
  }
  if (C.hailhyperaware_flag) {
    compute_hail_fraction(P, nz, W.l_qg, qg1d, W.mvd_g, W.idx_bg, qr1d, qc1d, W.temp, W.tcond,
                          W.diffu, W.delqvs, W.qh1d, W.hail_fraction);
  }
  hail_check_and_update(P, C, nz, W.rho, W.l_qh, W.qh1d, W.rh, W.nh, W.qhten, W.ilamh);
  bool any_qh = false;
  for (int k = 1; k <= nz; ++k) {
    if (W.l_qh[k]) {
      any_qh = true;
      qg1d[k] = qg1d[k] - W.qh1d[k];
      // hyperaware is forced off without hail-aware (tempo_init), so ng1d
      // and qb1d are present whenever l_qh is set
      ng1d[k] = ng1d[k] - W.nh[k] / W.rho[k];
      qb1d[k] = qb1d[k] - W.qh1d[k] * PS(meters3_to_liters) / PA1(rho_g, nrhg);
      W.qgten[k] = 0.0f;
      W.ngten[k] = 0.0f;
      W.qbten[k] = 0.0f;
    }
  }
  if (any_qh) {
    graupel_check_and_update(P, C, nz, W.rho, W.l_qg, qg1d, ng1d, qb1d, W.rg, W.ng, W.rb, W.idx_bg,
                             W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);
  }

  for (int k = 1; k <= nz; ++k) {
    W.qcten[k] = 0.0f; W.qiten[k] = 0.0f; W.qrten[k] = 0.0f; W.qsten[k] = 0.0f; W.qgten[k] = 0.0f;
    W.qhten[k] = 0.0f; W.ngten[k] = 0.0f; W.qbten[k] = 0.0f; W.niten[k] = 0.0f; W.nrten[k] = 0.0f;
    W.ncten[k] = 0.0f;
  }

  do_micro = tempo_any(W.l_qc, nz) || tempo_any(W.l_qr, nz) || tempo_any(W.l_qi, nz) ||
             tempo_any(W.l_qs, nz) || tempo_any(W.l_qg, nz) || tempo_any(W.l_qh, nz);
  if (!do_micro && !supersaturated) return;
  W.did_micro = 1;

  if (!C.turn_off_micro_flag) {
    warm_rain(P, C, nz, W.rhof, W.l_qc, W.rc, W.nc, W.ilamc, W.mvd_c, W.l_qr, W.rr, W.nr, W.mvd_r, T);
    rain_snow_rain_graupel(P, C, nz, W.temp, W.l_qr, W.rr, W.nr, W.ilamr, W.l_qs, W.rs, W.l_qg,
                           W.rg, W.ng, W.ilamg, W.idx_bg, W.l_qh, W.rh, W.ilamh, T);
    ice_nucleation(P, C, nz, W.temp, W.rho, w1d, W.qv, W.qvsi, W.ssati, W.ssatw, nwfa1d, nifa1d,
                   W.nwfa, W.nifa, W.ni, W.ns, W.rc, W.nc, W.rr, W.nr, W.ilamr, T);
    ice_processes(P, C, nz, W.rhof, W.rhof2, W.rho, w1d, W.temp, W.qv, W.qvsi, W.tcond, W.diffu,
                  W.vsc2, W.ssati, W.l_qi, W.ri, W.ni, W.ilami, W.l_qs, W.rs, W.smoe, W.smof,
                  W.smo1, W.rr, W.nr, W.ilamr, W.mvd_r, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg,
                  W.l_qh, W.rh, W.nh, W.ilamh, T);
    riming(P, C, nz, W.temp, W.rhof, W.visco, W.l_qc, W.rc, W.nc, W.ilamc, W.mvd_c, W.l_qs, W.rs,
           W.smo0, W.smob, W.smoc, W.smoe, W.vtboost, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg,
           W.l_qh, W.rh, W.nh, W.ilamh, T);
    melting(P, C, nz, W.rhof2, W.rho, W.temp, W.qvsi, W.tcond, W.diffu, W.vsc2, W.ssati, W.delqvs,
            W.l_qs, W.rs, W.smof, W.smo0, W.smo1, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg,
            W.l_qh, W.rh, W.nh, W.ilamh, W.hail_fraction, C.hailhyperaware_flag != 0, T);
    if (nwfa1d != nullptr || nifa1d != nullptr) {
      aerosol_scavenging(P, C, nz, W.temp, W.rho, W.rhof, W.visco, W.nwfa, W.nifa, W.l_qr, W.nr,
                         W.ilamr, W.mvd_r, W.l_qs, W.rs, W.smob, W.smoc, W.smoe, W.l_qg, W.rg, W.ng,
                         W.ilamg, W.idx_bg, T);
    }
  }

  check_over_depletion(P, C, nz, W.rho, W.temp, W.qvsi, W.qv, W.l_qc, W.rc, W.l_qi, W.ri, W.l_qr,
                       W.rr, W.l_qs, W.rs, W.l_qg, W.rg, W.l_qh, W.rh, T);
  sum_tendencies(P, nz, W.rho, W.temp, W.idx_bg, W.lvap, W.ocp, T, W.tten, W.qvten, W.qcten,
                 W.ncten, W.qiten, W.niten, W.qsten, W.qrten, W.nrten, W.qgten, W.ngten, W.qbten,
                 W.qhten);

  for (int k = 1; k <= nz; ++k) {
    W.temp[k] = t1d[k] + W.tten[k] * C.global_dt;
    tempc = W.temp[k] - t0;
    W.qv[k] = tmax(PS(min_qv), qv1d[k] + W.qvten[k] * C.global_dt);
    W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
    W.nwfaten[k] = W.nwfaten[k] - (T.pna_rca[k] + T.pna_sca[k] + T.pna_gca[k] + T.pni_iha[k]) / W.rho[k];
    // v3.2.4 #53: the nucleated ice leaves the ice-friendly aerosol
    W.nifaten[k] = W.nifaten[k] - (T.pnd_rcd[k] + T.pnd_scd[k] + T.pnd_gcd[k] + T.pni_inu[k]) / W.rho[k];
  }
  (void)tempc;

  aerosol_check_and_update(P, C, nz, W.rho, nwfa1d, nifa1d, W.nwfa, W.nifa, W.nwfaten, W.nifaten);

  // temporaries so the 1d variables are not updated here
  TSP<ad_t> xncx = nullptr;
  TSP<ad_t> xngx = nullptr;
  TSP<ad_t> xqbx = nullptr;
  tempo_copy(W.xrx, qc1d, nz);
  if (nc1d != nullptr) {
    tempo_copy(W.xncx, nc1d, nz);
    xncx = W.xncx;
  }
  cloud_check_and_update(P, C, nz, W.rho, W.l_qc, W.xrx, xncx, ncsave, W.rc, W.nc, W.qcten,
                         W.ncten, W.ilamc, W.mvd_c);

  tempo_copy(W.xrx, qr1d, nz);
  tempo_copy(W.xnx, nr1d, nz);
  rain_check_and_update(P, C, nz, W.rho, W.l_qr, W.xrx, W.xnx, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);

  tempo_copy(W.xrx, qi1d, nz);
  tempo_copy(W.xnx, ni1d, nz);
  ice_check_and_update(P, C, nz, W.rho, W.l_qi, W.xrx, W.xnx, W.ri, W.ni, W.qiten, W.niten, W.ilami);

  tempo_copy(W.xrx, qs1d, nz);
  snow_check_and_update(P, C, nz, W.rho, W.l_qs, W.xrx, W.rs, W.qsten);
  for (int k = 1; k <= nz; ++k) {
    W.smo0[k] = 0.0f; W.smo1[k] = 0.0f; W.smo2[k] = 0.0f; W.smob[k] = 0.0f; W.smoc[k] = 0.0f;
    W.smoe[k] = 0.0f; W.smof[k] = 0.0f; W.smog[k] = 0.0f; W.ns[k] = 0.0f;
    if (W.l_qs[k]) {
      tc0 = tmin(-0.1f, W.temp[k] - t0);
      snow_moments(P, W.rs[k], tc0, &W.smob[k], &W.smoc[k], nullptr, nullptr, nullptr,
                   &W.smo2[k], nullptr, nullptr, nullptr, nullptr);
    }
  }

  tempo_copy(W.xrx, qg1d, nz);
  if (ng1d != nullptr && qb1d != nullptr) {
    tempo_copy(W.xngx, ng1d, nz);
    tempo_copy(W.xqbx, qb1d, nz);
    xngx = W.xngx;
    xqbx = W.xqbx;
  }
  graupel_check_and_update(P, C, nz, W.rho, W.l_qg, W.xrx, xngx, xqbx, W.rg, W.ng, W.rb, W.idx_bg,
                           W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);

  tempo_copy(W.xrx, W.qh1d, nz);
  hail_check_and_update(P, C, nz, W.rho, W.l_qh, W.xrx, W.rh, W.nh, W.qhten, W.ilamh);

  TEMPO_THERMO();

  // cloud condensation
  if (!C.turn_off_micro_flag && C.cloud_condensation_flag) {
    cloud_condensation(P, C, nz, W.rho, W.temp, w1d, W.ssatw, W.lvap, W.tcond, W.diffu, W.lvt2,
                       nwfa1d, W.nwfa, ncsave, W.qv, W.qvs, W.l_qc, W.rc, W.nc, T);
    for (int k = 1; k <= nz; ++k) {
      W.qvten[k] = W.qvten[k] - T.prw_vcd[k];
      W.qcten[k] = W.qcten[k] + T.prw_vcd[k];
      W.ncten[k] = W.ncten[k] + T.pnc_wcd[k];
      W.nwfaten[k] = W.nwfaten[k] - T.pnc_wcd[k];
      W.tten[k] = W.tten[k] + W.lvap[k] * W.ocp[k] * T.prw_vcd[k];
    }
    tempo_copy(W.xrx, qc1d, nz);
    if (nc1d != nullptr) {
      tempo_copy(W.xncx, nc1d, nz);
      xncx = W.xncx;
    }
    cloud_check_and_update(P, C, nz, W.rho, W.l_qc, W.xrx, xncx, ncsave, W.rc, W.nc, W.qcten,
                           W.ncten, W.ilamc, W.mvd_c);
    for (int k = 1; k <= nz; ++k) {
      W.qv[k] = tmax(PS(min_qv), qv1d[k] + W.qvten[k] * C.global_dt);
      W.temp[k] = t1d[k] + W.tten[k] * C.global_dt;
      W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
    }
    TEMPO_THERMO();
  }

  // rain evaporation
  if (!C.turn_off_micro_flag) {
    rain_evaporation(P, C, nz, W.rho, W.temp, W.ssatw, W.lvap, W.tcond, W.diffu, W.vsc2, W.rhof2,
                     W.qv, W.qvs, W.l_qr, W.rr, W.nr, W.ilamr, T);
    for (int k = 1; k <= nz; ++k) {
      W.qrten[k] = W.qrten[k] - T.prv_rev[k];
      W.qvten[k] = W.qvten[k] + T.prv_rev[k];
      W.nrten[k] = W.nrten[k] - T.pnr_rev[k];
      W.nwfaten[k] = W.nwfaten[k] + T.pnr_rev[k];
      W.tten[k] = W.tten[k] - W.lvap[k] * W.ocp[k] * T.prv_rev[k];
    }
    tempo_copy(W.xrx, qr1d, nz);
    tempo_copy(W.xnx, nr1d, nz);
    rain_check_and_update(P, C, nz, W.rho, W.l_qr, W.xrx, W.xnx, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
    for (int k = 1; k <= nz; ++k) {
      W.qv[k] = tmax(PS(min_qv), qv1d[k] + W.qvten[k] * C.global_dt);
      W.temp[k] = t1d[k] + W.tten[k] * C.global_dt;
      W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
    }
    TEMPO_THERMO();
  }

  // sedimentation: rain.  v3.0.5 #29: the sub-stepped (not semi-Lagrangian)
  // path no longer recomputes the fall speeds inside the sub-steps.
  ktop_sedi = 1;
  substeps_sedi = 1;
  semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f;
  if (tempo_any(W.l_qr, nz)) {
    rain_fallspeed(P, C, nz, W.rhof, W.l_qr, W.rr, W.ilamr, dz1d, W.vtrr, W.vtnr, &substeps_sedi, &ktop_sedi);
    if (C.semi_sedi_flag) {
      substeps_sedi = imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1);
      for (n = 1; n <= substeps_sedi; ++n) {
        semilagrangian_sedimentation(P, C, nz, W, dz1d, W.rho, W.rr, W.qrten, W.vtrr, substeps_sedi, PS(r1), &W.rain_precip);
        semilagrangian_sedimentation(P, C, nz, W, dz1d, W.rho, W.nr, W.nrten, W.vtnr, substeps_sedi, PS(r2), nullptr);
        tempo_fill(W.vtrr, 0.0f, nz1);
        tempo_fill(W.vtnr, 0.0f, nz1);
        tempo_copy(W.xrx, qr1d, nz);
        tempo_copy(W.xnx, nr1d, nz);
        rain_check_and_update(P, C, nz, W.rho, W.l_qr, W.xrx, W.xnx, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
        rain_fallspeed(P, C, nz, W.rhof, W.l_qr, W.rr, W.ilamr, dz1d, W.vtrr, W.vtnr, nullptr, nullptr);
      }
    } else {
      for (n = 1; n <= substeps_sedi; ++n) {
        sedimentation(P, C, nz, W.rr, W.vtrr, dz1d, W.rho, W.qrten, PS(r1), substeps_sedi, ktop_sedi, &W.rain_precip, W.sed_r);
        sedimentation(P, C, nz, W.nr, W.vtnr, dz1d, W.rho, W.nrten, PS(r2), substeps_sedi, ktop_sedi, nullptr, W.sed_r);
      }
    }
  }

  // graupel
  ktop_sedi = 1;
  substeps_sedi = 1;
  semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f;
  const bool has_qb1d = (qb1d != nullptr);
  const ad_t rb_limit = PS(meters3_to_liters) * PS(r1) / PA1(rho_g, nrhg);
  if (tempo_any(W.l_qg, nz)) {
    graupel_fallspeed(P, C, nz, W.rhof, W.rho, W.visco, W.l_qg, W.rg, W.rb, has_qb1d, W.idx_bg,
                      W.ilamg, dz1d, W.vtrg, W.vtng, &substeps_sedi, &ktop_sedi);
    if (C.semi_sedi_flag) {
      substeps_sedi = imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1);
      for (n = 1; n <= substeps_sedi; ++n) {
        semilagrangian_sedimentation(P, C, nz, W, dz1d, W.rho, W.rg, W.qgten, W.vtrg, substeps_sedi, PS(r1), &W.graupel_liquid_equiv_precip);
        semilagrangian_sedimentation(P, C, nz, W, dz1d, W.rho, W.ng, W.ngten, W.vtng, substeps_sedi, PS(r2), nullptr);
        semilagrangian_sedimentation(P, C, nz, W, dz1d, W.rho, W.rb, W.qbten, W.vtrg, substeps_sedi, rb_limit, nullptr);
        tempo_fill(W.vtrg, 0.0f, nz1);
        tempo_fill(W.vtng, 0.0f, nz1);
        tempo_copy(W.xrx, qg1d, nz);
        if (ng1d != nullptr && qb1d != nullptr) {
          tempo_copy(W.xngx, ng1d, nz);
          tempo_copy(W.xqbx, qb1d, nz);
          xngx = W.xngx;
          xqbx = W.xqbx;
        }
        graupel_check_and_update(P, C, nz, W.rho, W.l_qg, W.xrx, xngx, xqbx, W.rg, W.ng, W.rb, W.idx_bg,
                                 W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);
        graupel_fallspeed(P, C, nz, W.rhof, W.rho, W.visco, W.l_qg, W.rg, W.rb, has_qb1d, W.idx_bg,
                          W.ilamg, dz1d, W.vtrg, W.vtng, nullptr, nullptr);
      }
    } else {
      for (n = 1; n <= substeps_sedi; ++n) {
        sedimentation(P, C, nz, W.rg, W.vtrg, dz1d, W.rho, W.qgten, PS(r1), substeps_sedi, ktop_sedi, &W.graupel_liquid_equiv_precip, W.sed_r);
        sedimentation(P, C, nz, W.ng, W.vtng, dz1d, W.rho, W.ngten, PS(r2), substeps_sedi, ktop_sedi, nullptr, W.sed_r);
        sedimentation(P, C, nz, W.rb, W.vtrg, dz1d, W.rho, W.qbten, rb_limit, substeps_sedi, ktop_sedi, nullptr, W.sed_r);
      }
    }
  }

  // hail (v3.2.0 #48)
  ktop_sedi = 1;
  substeps_sedi = 1;
  semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f;
  if (tempo_any(W.l_qh, nz)) {
    hail_fallspeed(P, C, nz, W.rhof, W.rh, W.ilamh, dz1d, W.vtrh, &substeps_sedi, &ktop_sedi);
    if (C.semi_sedi_flag) {
      substeps_sedi = imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1);
      for (n = 1; n <= substeps_sedi; ++n) {
        semilagrangian_sedimentation(P, C, nz, W, dz1d, W.rho, W.rh, W.qhten, W.vtrh, substeps_sedi, PS(r1), &W.hail_liquid_equiv_precip);
        tempo_fill(W.vtrh, 0.0f, nz1);
        tempo_copy(W.xrx, W.qh1d, nz);
        hail_check_and_update(P, C, nz, W.rho, W.l_qh, W.xrx, W.rh, W.nh, W.qhten, W.ilamh);
        hail_fallspeed(P, C, nz, W.rhof, W.rh, W.ilamh, dz1d, W.vtrh, nullptr, nullptr);
      }
    } else {
      for (n = 1; n <= substeps_sedi; ++n) {
        sedimentation(P, C, nz, W.rh, W.vtrh, dz1d, W.rho, W.qhten, PS(r1), substeps_sedi, ktop_sedi, &W.hail_liquid_equiv_precip, W.sed_r);
      }
    }
  }

  // snow
  ktop_sedi = 1;
  substeps_sedi = 1;
  if (tempo_any(W.l_qs, nz)) {
    snow_fallspeed(P, C, nz, W.rhof, W.l_qs, W.rs, T.prr_sml, W.smob, W.smoc, W.rr, W.vtrr, dz1d,
                   W.vtrs, W.vtboost, &substeps_sedi, &ktop_sedi);
    for (n = 1; n <= substeps_sedi; ++n) {
      sedimentation(P, C, nz, W.rs, W.vtrs, dz1d, W.rho, W.qsten, PS(r1), substeps_sedi, ktop_sedi,
                    &W.snow_liquid_equiv_precip, W.sed_r);
    }
  }

  // ice.  v3.2.3 #51: sub-stepped like the other species (v3.0.3 ran one
  // pass with a 1/substeps flux, so cloud ice fell substeps times too slowly).
  ktop_sedi = 1;
  substeps_sedi = 1;
  if (tempo_any(W.l_qi, nz)) {
    ice_fallspeed(P, C, nz, W.rhof, W.l_qi, W.ri, W.ilami, dz1d, W.vtri, W.vtni, &substeps_sedi, &ktop_sedi);
    for (n = 1; n <= substeps_sedi; ++n) {
      sedimentation(P, C, nz, W.ri, W.vtri, dz1d, W.rho, W.qiten, PS(r1), substeps_sedi, ktop_sedi,
                    &W.ice_liquid_equiv_precip, W.sed_r);
      sedimentation(P, C, nz, W.ni, W.vtni, dz1d, W.rho, W.niten, PS(r2), substeps_sedi, ktop_sedi,
                    nullptr, W.sed_r);
    }
  }

  // cloud
  ktop_sedi = 1;
  substeps_sedi = 1;
  if (tempo_any(W.l_qc, nz)) {
    cloud_fallspeed(P, C, nz, W.rhof, w1d, W.l_qc, W.rc, W.nc, W.ilamc, dz1d, W.vtrc, W.vtnc, &ktop_sedi);
    sedimentation(P, C, nz, W.rc, W.vtrc, dz1d, W.rho, W.qcten, PS(r1), substeps_sedi, ktop_sedi,
                  &W.cloud_precip, W.sed_r);
    sedimentation(P, C, nz, W.nc, W.vtnc, dz1d, W.rho, W.ncten, PS(r2), substeps_sedi, ktop_sedi,
                  nullptr, W.sed_r);
  }

  if (!C.turn_off_micro_flag) {
    freeze_cloud_melt_ice(P, C, nz, W.temp, W.rho, W.ocp, W.lvap, qi1d, ni1d, W.qiten, W.niten,
                          qc1d, nc1d, W.qcten, W.ncten, W.tten, ncsave);
  }

  // final update
  for (int k = 1; k <= nz; ++k) {
    t1d[k] = t1d[k] + W.tten[k] * C.global_dt;
    qv1d[k] = tmax(PS(min_qv), (qv1d[k] + W.qvten[k] * C.global_dt));
    W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
    if (nwfa1d != nullptr)
      nwfa1d[k] = tmax(PS(nwfa_default), tmin(PS(aero_max), (nwfa1d[k] + W.nwfaten[k] * C.global_dt)));
    if (nifa1d != nullptr)
      nifa1d[k] = tmax(PS(nifa_default), tmin(PS(aero_max), (nifa1d[k] + W.nifaten[k] * C.global_dt)));
  }

  cloud_check_and_update(P, C, nz, W.rho, W.l_qc, qc1d, nc1d, ncsave, W.rc, W.nc, W.qcten,
                         W.ncten, W.ilamc, W.mvd_c);
  rain_check_and_update(P, C, nz, W.rho, W.l_qr, qr1d, nr1d, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
  ice_check_and_update(P, C, nz, W.rho, W.l_qi, qi1d, ni1d, W.ri, W.ni, W.qiten, W.niten, W.ilami);
  snow_check_and_update(P, C, nz, W.rho, W.l_qs, qs1d, W.rs, W.qsten);
  for (int k = 1; k <= nz; ++k) {
    W.smo0[k] = 0.0f; W.smo1[k] = 0.0f; W.smo2[k] = 0.0f; W.smob[k] = 0.0f; W.smoc[k] = 0.0f;
    W.smoe[k] = 0.0f; W.smof[k] = 0.0f; W.smog[k] = 0.0f; W.smoz[k] = 0.0f; W.ns[k] = 0.0f;
    if (W.l_qs[k]) {
      tc0 = tmin(-0.1f, W.temp[k] - t0);
      snow_moments(P, W.rs[k], tc0, &W.smob[k], &W.smoc[k], nullptr, nullptr, nullptr,
                   &W.smo2[k], nullptr, nullptr, nullptr, &W.smoz[k]);
    }
  }
  graupel_check_and_update(P, C, nz, W.rho, W.l_qg, qg1d, ng1d, qb1d, W.rg, W.ng, W.rb, W.idx_bg,
                           W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);
  hail_check_and_update(P, C, nz, W.rho, W.l_qh, W.qh1d, W.rh, W.nh, W.qhten, W.ilamh);

  // diagnostics
  W.frozen_fraction =
      (W.ice_liquid_equiv_precip + W.snow_liquid_equiv_precip + W.graupel_liquid_equiv_precip
       + W.hail_liquid_equiv_precip) /
      (W.ice_liquid_equiv_precip + W.snow_liquid_equiv_precip + W.graupel_liquid_equiv_precip
       + W.hail_liquid_equiv_precip + W.rain_precip + PS(r1));
  W.graupel_liquid_equiv_precip = W.graupel_liquid_equiv_precip + W.hail_liquid_equiv_precip;
  freezing_rain(P, W.temp[1], W.rain_precip, W.cloud_precip, &W.frz_rain_precip);
  // gpuwm 3.0.8 closed: cloud water that sediments out of the column reaches the ground.
  if (C.rain_snow_closed_flag) W.rain_precip = W.rain_precip + W.cloud_precip;
  for (int k = 1; k <= nz; ++k) {
    W.cloud_number_mixing_ratio[k] = W.nc[k] * W.rho[k];
    W.rain_med_vol_diam[k] = W.mvd_r[k];
    W.graupel_med_vol_diam[k] = W.mvd_g[k];
  }
  if (C.refl10cm_flag) {
    reflectivity_10cm(P, C, nz, C.refl10cm_from_melting_flag, W.temp, W.l_qr, W.rr, W.nr, W.ilamr,
                      W.l_qs, W.rs, W.smoc, W.smob, W.smoz, W.l_qg, W.rg, W.ng, W.idx_bg, W.ilamg,
                      W.l_qh, W.nh, W.ilamh, W.refl10cm);
  }

  // graupel and hail recombined for the model state and the hail-size
  // diagnostic, main.F90:913-937
  for (int k = 1; k <= nz; ++k) {
    if (W.l_qh[k]) {
      qg1d[k] = qg1d[k] + W.qh1d[k];
      if (W.ngten[k] >= 0.0f) ng1d[k] = ng1d[k] + W.nh[k] / W.rho[k];
      qb1d[k] = qb1d[k] + W.qh1d[k] * PS(meters3_to_liters) / PA1(rho_g, nrhg);
    }
  }
  for (int k = 1; k <= nz; ++k) { W.qgten[k] = 0.0f; W.ngten[k] = 0.0f; W.qbten[k] = 0.0f; }
  graupel_check_and_update(P, C, nz, W.rho, W.l_qg, qg1d, ng1d, qb1d, W.rg, W.ng, W.rb, W.idx_bg,
                           W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);
  if (C.max_hail_diameter_flag) {
    max_hail_diam(P, C, nz, W.rho, W.rg, W.ng, W.ilamg, W.idx_bg, W.max_hail_diameter);
  }
  if (C.re_cloud_flag && C.re_ice_flag && C.re_snow_flag) {
    effective_radius(P, C, nz, W.temp, W.l_qc, W.nc, W.ilamc, W.l_qi, W.ilami, W.l_qs, W.rs,
                     W.re_cloud, W.re_ice, W.re_snow);
  }
#undef TEMPO_THERMO
}

// TEMPO 9adf9ef module_mp_tempo_ml.F90:28-81,104-203 (numerically unchanged at
// tempo_v3.2.5 c62699f: the v3.2.x edits only move allocations).
// Public TEMPO constants and network; covered by NOTICE-TEMPO.txt.
#pragma once

TEMPO_HD float tempo_nc_ml_trans_mean(int i) {
  const float values[7] = {0.000191556196486247f, 3.58145042772654e-05f,     3.12611085359273e-07f, 5.74303078738579e-05f, 84191.2092225319f,     279.070551773565f, 0.123679354084004f};
  return values[i];
}
TEMPO_HD float tempo_nc_ml_trans_var(int i) {
  const float values[7] = {5.78143564171777e-08f, 3.22834309750552e-08f,     6.45745893307455e-11f, 4.16625579383794e-08f, 215694631.771185f,     94.6576255386858f, 0.384841247662964f};
  return values[i];
}
TEMPO_HD float tempo_nc_ml_w00(int i) {
  const float values[168] = {-2.006957f, -0.2812008f, -0.339073f, 1.596426f, 2.395225f, 1.76315f,     -0.0626798f, 1.267002f, -0.02234177f, -6.522605e-33f, 0.4792154f, -0.1253034f,     -3.217191f, -3.092887f, -0.0863651f, 1.071625f, 0.09741028f, 0.2255831f,     -0.6929023f, -0.02693799f, -3.432344e-33f, -0.8791879f, -0.9359049f, 1.083484f,     -0.07909214f, -0.0122418f, -0.02815927f, 0.1676407f, 0.08252326f, 0.6697816f,     -0.4019359f, 0.4687141f, 0.001813132f, -9.792186e-33f, 0.0409322f, 0.0113192f,     -0.01354596f, 0.00307771f, -0.4635534f, 0.03835761f, -0.1015553f, 0.7316446f,     -0.05791711f, -0.0002690362f, -7.920147e-33f, -0.1216918f, -0.3190572f, 0.09809405f,     -0.16476f, -0.03387314f, 0.005422261f, 0.04043967f, 0.03901243f, 0.07444729f,     0.01954299f, 0.06918761f, 0.04823543f, -8.637957e-33f, 0.06371575f, -0.09250915f,     -1.109653f, -1.373999f, -0.2412623f, -0.04482195f, 0.1584691f, 0.06353725f,     0.0006248798f, 0.04593191f, -8.878673e-33f, -0.4988684f, 0.01110262f, 0.04623203f,     0.006581791f, 0.03536217f, -0.1890567f, -0.08839592f, 0.1327181f, 0.03478973f,     -0.1565902f, -0.100401f, -0.1179777f, -8.879818e-33f, -0.1383738f, 0.02847495f,     -0.005902881f, 0.005615512f, -0.6308192f, -0.02431803f, -0.141971f, -0.3490018f,     -0.9850957f, -0.1449479f, -8.059166e-33f, -0.1186465f, -1.165381f, 0.069015f,     0.003388841f, -0.04041302f, 0.1638467f, 0.1147008f, -0.04833491f, -0.07755993f,     -0.5137688f, 0.04546477f, 0.04101883f, 6.752353e-33f, 0.3541977f, 0.04880851f,     -0.00102834f, -0.01280629f, -0.1116254f, -0.02204754f, 0.07100908f, 0.2354002f,     0.07129629f, 0.2489657f, 8.080785e-33f, -0.03449865f, 0.06037927f, -0.02023619f,     0.7779589f, 0.04680278f, 0.7492616f, 0.6545208f, -1.09497f, -1.176524f,     -0.451585f, 0.881124f, -0.4551499f, -8.708624e-33f, 1.006558f, -0.04979523f,     -0.0006915367f, -0.002993054f, 0.01654614f, -0.07141764f, -0.2216591f, 0.8637336f,     0.8358089f, -0.7576646f, 8.186339e-33f, 0.1161914f, 0.7121871f, -1.146734f,     0.03925339f, 0.9975697f, -0.06953461f, -0.07598846f, -0.06418022f, -0.01897495f,     -0.03612464f, -0.06703389f, -0.103049f, 9.364858e-33f, -0.03949085f, 1.005938f,     0.0001625419f, -0.01027657f, 0.03823901f, 0.3197246f, -0.1160718f, 0.04449431f,     0.009831783f, 0.6551342f, -8.470687e-33f, 0.1374123f, -0.01782138f, 0.01719949f};
  return values[i];
}
TEMPO_HD float tempo_nc_ml_w01(int i) {
  const float values[24] = {-4.045869f, 0.558111f, -1.567351f, -1.64972f, 2.748608f,     -1.909901f, 0.3955558f, 1.507247f, 0.3599722f, -0.0001173223f, -0.9398569f,     -0.6867028f, -61.72853f, -63.13766f, 1.165811f, -0.6848684f, 0.1931683f,     1.1208f, 2.63087f, 0.740169f, -21.62499f, 1.545568f, 3.575141f, -1.299604f};
  return values[i];
}
TEMPO_HD float tempo_nc_ml_b00(int i) {
  const float values[24] = {-0.9842531f, 0.3064759f, -0.4500185f, 1.28336f, 1.384105f, 0.528031f,     0.8453538f, 1.579872f, 2.245679f, -0.008679952f, 0.4549862f, -0.136581f,     -2.576741f, -2.483647f, -0.2089484f, 0.7607977f, 1.847745f, 0.7316047f,     -0.287945f, 2.227298f, -2.314714f, -0.2561245f, -0.6993448f, -0.1359731f};
  return values[i];
}
TEMPO_HD float tempo_nc_ml_b01(int i) {
  const float values[1] = {1.572826f};
  return values[i];
}
TEMPO_HD ad_t tempo_cloud_number(ad_t qc, ad_t qr, ad_t qi, ad_t qs,
                                  ad_t pressure, ad_t temperature, ad_t w) {
  const ad_t input[7] = {qc, qr, qi, qs, pressure, temperature, w};
  ad_t transformed[7], activated[24];
  for (int i = 0; i < 7; ++i)
    transformed[i] = (input[i] - tempo_nc_ml_trans_mean(i)) / sqrt(tempo_nc_ml_trans_var(i));
  for (int node = 0; node < 24; ++node) {
    ad_t value = 0.0f;
    for (int i = 0; i < 7; ++i) value += tempo_nc_ml_w00(node + 24*i) * transformed[i];
    activated[node] = tmax(value + tempo_nc_ml_b00(node), 0.0f);
  }
  ad_t value = 0.0f;
  for (int node = 0; node < 24; ++node) value += tempo_nc_ml_w01(node) * activated[node];
  value = tmax(value + tempo_nc_ml_b01(0), 0.0f);
  const ad_t p = tmin(9.3010299957f, tmax(-6.0f, value));
  ad_t bias = 1.0f;
  if (p >= 0.0f && p < 3.0f) {
    const ad_t p2 = p*p, p3 = p2*p, p4 = p2*p2, p5 = p4*p;
    bias = -0.2704f*p5 + 1.838f*p4 - 5.127f*p3 + 8.547f*p2 - 8.439f*p + 4.297f;
  }
  return bias * tempo_pow(10.0f, p);
}

// Native TEMPO main:801-823.f Update internal cloud moments for radiation
// only; the prognostic cloud and droplet number have already been committed.
TEMPO_HDN inline void tempo_subgrid_cloud_radii(const TempoParams& P, const TempoCtx& C,
    int nz, TempoWorkAD& W, TSP<const ad_t> qc, TSP<const ad_t> qr, TSP<const ad_t> qi,
    TSP<const ad_t> qs, TSP<const ad_t> nc, TSP<const ad_t> w,
    const float* qc_bl, const float* fraction_bl, int nt, int c0) {
  if (!W.did_micro || !C.re_cloud_flag || !C.re_ice_flag || !C.re_snow_flag) return;
  for (int k = 1; k <= nz; ++k) {
    const long long index = (long long)(k-1)*nt + c0;
    W.xrx[k] = qc[k];
    if (qc[k] <= PS(r1) && qc_bl[index] > 1.0e-9f && fraction_bl[index] > 0.0f)
      W.xrx[k] += (float)qc_bl[index] / (float)fraction_bl[index];
    if (W.xrx[k] <= 1.0e-12f) W.xrx[k] = 0.0f;
    W.xncx[k] = tempo_cloud_number(W.xrx[k], qr[k], qi[k], qs[k], W.pres[k], W.temp[k], w[k]);
    W.qcten[k] = 0.0f;
    W.ncten[k] = 0.0f;
  }
  cloud_check_and_update(P, C, nz, W.rho, W.l_qc, W.xrx, W.xncx, nullptr,
                        W.rc, W.nc, W.qcten, W.ncten, W.ilamc, W.mvd_c);
  effective_radius(P, C, nz, W.temp, W.l_qc, W.nc, W.ilamc, W.l_qi, W.ilami,
                   W.l_qs, W.rs, W.re_cloud, W.re_ice, W.re_snow);
}

