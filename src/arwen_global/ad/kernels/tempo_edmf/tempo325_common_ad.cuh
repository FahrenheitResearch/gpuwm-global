// AUTO-GENERATED from unmodified gpuwm/core/kernels/tempo325/ by gen_tempo325_ad.py
// Derived from gpuwm TEMPO v3.2.5 kernels; carries upstream Apache-2.0 NOAA/UCAR/CU notice.
#pragma once
#include "tempo325_ad_core.cuh"

#ifndef TEMPO_NZ_MAX
#define TEMPO_NZ_MAX 45
#endif
#define TEMPO_NZP (TEMPO_NZ_MAX + 3)
#ifndef TEMPO_TILE
#define TEMPO_TILE 32
#endif
#define TEMPO_LEVEL_BYTES (4 * TEMPO_TILE)
#define NFLD 17

#define TEMPO_HD __device__ __forceinline__
#define TEMPO_HDN __device__

// float math overloads come from global CUDA/NVRTC math declarations

template <class T> struct TSP {
  T* p; int s;
  TEMPO_HD TSP() : p(nullptr), s(1) {}
  TEMPO_HD TSP(decltype(nullptr)) : p(nullptr), s(1) {}
  TEMPO_HD TSP(T* q) : p(q), s(1) {}
  TEMPO_HD TSP(T* q, int st) : p(q), s(st) {}
  template <class U> TEMPO_HD TSP(const TSP<U>& o) : p(o.p), s(o.s) {}
  TEMPO_HD T& operator[](int k) const { return p[k * s]; }
  TEMPO_HD T& operator*() const { return *p; }
  TEMPO_HD explicit operator bool() const { return p != nullptr; }
  TEMPO_HD bool operator==(decltype(nullptr)) const { return p == nullptr; }
  TEMPO_HD bool operator!=(decltype(nullptr)) const { return p != nullptr; }
};

template <class T> struct TColAD {
  T data[TEMPO_NZP];
  TEMPO_HD T& operator[](int k) { return data[k]; }
  TEMPO_HD const T& operator[](int k) const { return data[k]; }
  TEMPO_HD operator TSP<T>() { return TSP<T>(data, 1); }
  TEMPO_HD operator TSP<const T>() const { return TSP<const T>(data, 1); }
};

template <class T> struct TColTile {
  alignas(16) unsigned char raw[TEMPO_NZP * TEMPO_LEVEL_BYTES];
  TEMPO_HD T& operator[](int k) { return *reinterpret_cast<T*>(raw + k * TEMPO_LEVEL_BYTES); }
  TEMPO_HD const T& operator[](int k) const {
    return *reinterpret_cast<const T*>(raw + k * TEMPO_LEVEL_BYTES);
  }
};
struct ColTile { TColTile<float> f[NFLD]; };
#define TEMPO_VIEW(type, tile, lane) \
  (*reinterpret_cast<type*>(reinterpret_cast<char*>(tile) + 4 * (lane)))
#define TEMPO_CVIEW(type, tile, lane) \
  (*reinterpret_cast<const type*>(reinterpret_cast<const char*>(tile) + 4 * (lane)))

#define TEMPO_FIELDS(TX) \
  TX(av_r,1,1,1,1,1) TX(bv_r,1,1,1,1,1) TX(av_s,1,1,1,1,1) TX(bv_s,1,1,1,1,1) \
  TX(fv_s,1,1,1,1,1) TX(bv_c,1,1,1,1,1) TX(bv_i,1,1,1,1,1) TX(av_g_old,1,1,1,1,1) \
  TX(bv_g_old,1,1,1,1,1) TX(av_g_new,1,1,1,1,1) TX(bv_g_new,1,1,1,1,1) TX(fv_r,1,1,1,1,1) \
  TX(av_c,1,1,1,1,1) TX(a_coeff,1,1,1,1,1) TX(b_coeff,1,1,1,1,1) TX(av_i,1,1,1,1,1) \
  TX(am_s,1,1,1,1,1) TX(bm_s,1,1,1,1,1) TX(bm_g,1,1,1,1,1) TX(bm_i,1,1,1,1,1) \
  TX(bm_r,1,1,1,1,1) TX(rho_i,1,1,1,1,1) TX(xm0i,1,1,1,1,1) TX(d0c,1,1,1,1,1) \
  TX(d0r,1,1,1,1,1) TX(d0s,1,1,1,1,1) TX(d0g,1,1,1,1,1) TX(d0r_max,1,1,1,1,1) \
  TX(c_cube,1,1,1,1,1) TX(c_sqrd,1,1,1,1,1) TX(mu_r,1,1,1,1,1) TX(mu_s,1,1,1,1,1) \
  TX(mu_g,1,1,1,1,1) TX(mu_i,1,1,1,1,1) TX(nu_c_scale,1,1,1,1,1) TX(nu_c_max,1,1,1,1,1) \
  TX(nu_c_min,1,1,1,1,1) TX(naccn0,1,1,1,1,1) TX(naccn1,1,1,1,1,1) TX(nain0,1,1,1,1,1) \
  TX(nain1,1,1,1,1,1) TX(nwfa_default,1,1,1,1,1) TX(nifa_default,1,1,1,1,1) TX(aero_max,1,1,1,1,1) \
  TX(hgfrz,1,1,1,1,1) TX(nt_c_o,1,1,1,1,1) TX(nt_c_l,1,1,1,1,1) TX(nt_c_max,1,1,1,1,1) \
  TX(nt_c_min,1,1,1,1,1) TX(tno,1,1,1,1,1) TX(ato,1,1,1,1,1) TX(rho_s,1,1,1,1,1) \
  TX(demott_nuc_ssati,1,1,1,1,1) TX(max_ni,1,1,1,1,1) TX(icenuc_max,1,1,1,1,1) \
  TX(rime_threshold,1,1,1,1,1) TX(rime_conversion,1,1,1,1,1) TX(ef_si,1,1,1,1,1) \
  TX(ef_rs,1,1,1,1,1) TX(ef_rg,1,1,1,1,1) TX(ef_ri,1,1,1,1,1) TX(autocon_nr_factor,1,1,1,1,1) \
  TX(timestep_conversion_rime_to_rain,1,1,1,1,1) TX(nrhg,1,1,1,1,1) TX(nrhg1,1,1,1,1,1) \
  TX(min_qv,1,1,1,1,1) TX(r1,1,1,1,1,1) TX(r2,1,1,1,1,1) TX(low_limit_mass_for_precip,1,1,1,1,1) \
  TX(eps,1,1,1,1,1) TX(meters3_to_liters,1,1,1,1,1) TX(gonv_min,1,1,1,1,1) TX(gonv_max,1,1,1,1,1) \
  TX(t0,1,1,1,1,1) TX(rho_w,1,1,1,1,1) TX(sc,1,1,1,1,1) TX(pi,1,1,1,1,1) TX(lsub,1,1,1,1,1) \
  TX(lvap0,1,1,1,1,1) TX(rv,1,1,1,1,1) TX(rdry,1,1,1,1,1) TX(roverrv,1,1,1,1,1) TX(r,1,1,1,1,1) \
  TX(rho_not,1,1,1,1,1) TX(rho_not0,1,1,1,1,1) TX(cp,1,1,1,1,1) TX(r_uni,1,1,1,1,1) \
  TX(kap0,1,1,1,1,1) TX(kap1,1,1,1,1,1) TX(lam0,1,1,1,1,1) TX(lam1,1,1,1,1,1) \
  TX(nbins,1,1,1,1,1) TX(nbc,1,1,1,1,1) TX(nbr,1,1,1,1,1) TX(nbs,1,1,1,1,1) TX(nbi,1,1,1,1,1) \
  TX(nbg,1,1,1,1,1) TX(ntb_i,1,1,1,1,1) TX(ntb_i1,1,1,1,1,1) TX(ntb_c,1,1,1,1,1) \
  TX(ntb_t,1,1,1,1,1) TX(ntb_g1,1,1,1,1,1) TX(ntb_s,1,1,1,1,1) TX(ntb_g,1,1,1,1,1) \
  TX(ntb_r,1,1,1,1,1) TX(ntb_r1,1,1,1,1,1) TX(ntb_t1,1,1,1,1,1) TX(ntb_in,1,1,1,1,1) \
  TX(ntb_arc,1,1,1,1,1) TX(ntb_arw,1,1,1,1,1) TX(ntb_art,1,1,1,1,1) TX(ntb_arr,1,1,1,1,1) \
  TX(ntb_ark,1,1,1,1,1) TX(idx_bg1,1,1,1,1,1) TX(nhbins,1,1,1,1,1) TX(radar_bins,1,1,1,1,1) \
  TX(rho_g,9,1,1,1,1) TX(r_c,37,1,1,1,1) TX(r_i,64,1,1,1,1) TX(r_r,37,1,1,1,1) \
  TX(r_s,37,1,1,1,1) TX(r_g,37,1,1,1,1) TX(n0r_exp,37,1,1,1,1) TX(n0g_exp,37,1,1,1,1) \
  TX(nt_i,55,1,1,1,1) TX(nt_in,55,1,1,1,1) TX(ta_na,7,1,1,1,1) TX(ta_ww,9,1,1,1,1) \
  TX(ta_tk,7,1,1,1,1) TX(ta_ra,5,1,1,1,1) TX(ta_ka,4,1,1,1,1) TX(sa,10,1,1,1,1) \
  TX(sb,10,1,1,1,1) TX(tc,9,1,1,1,1) \
  TX(dim_nrhg,1,1,1,1,1) TX(av_g,9,1,1,1,1) TX(bv_g,9,1,1,1,1) TX(am_i,1,1,1,1,1) \
  TX(am_r,1,1,1,1,1) TX(am_g,9,1,1,1,1) TX(lfus,1,1,1,1,1) TX(olfus,1,1,1,1,1) \
  TX(orv,1,1,1,1,1) TX(ar_volume,1,1,1,1,1) TX(sc3,1,1,1,1,1) TX(d0i,1,1,1,1,1) \
  TX(xm0s,1,1,1,1,1) TX(xm0g,1,1,1,1,1) TX(obmi,1,1,1,1,1) TX(obmr,1,1,1,1,1) \
  TX(oams,1,1,1,1,1) TX(obms,1,1,1,1,1) TX(ocms,1,1,1,1,1) TX(oamg,9,1,1,1,1) \
  TX(ocmg,9,1,1,1,1) TX(obmg,1,1,1,1,1) TX(cce,5,15,1,1,1) TX(ccg,5,15,1,1,1) \
  TX(ocg1,15,1,1,1,1) TX(ocg2,15,1,1,1,1) TX(cie,7,1,1,1,1) TX(cig,7,1,1,1,1) \
  TX(oig1,1,1,1,1,1) TX(oig2,1,1,1,1,1) TX(cre,13,1,1,1,1) TX(crg,13,1,1,1,1) \
  TX(ore1,1,1,1,1,1) TX(org1,1,1,1,1,1) TX(org2,1,1,1,1,1) TX(org3,1,1,1,1,1) \
  TX(cse,17,1,1,1,1) TX(csg,17,1,1,1,1) TX(cge,12,9,1,1,1) TX(cgg,12,9,1,1,1) \
  TX(oge1,1,1,1,1,1) TX(ogg1,1,1,1,1,1) TX(ogg2,1,1,1,1,1) TX(ogg3,1,1,1,1,1) \
  TX(t1_qr_qc,1,1,1,1,1) TX(t1_qr_qi,1,1,1,1,1) TX(t2_qr_qi,1,1,1,1,1) \
  TX(t1_qs_qc,1,1,1,1,1) TX(t1_qs_qi,1,1,1,1,1) TX(t1_qr_ev,1,1,1,1,1) TX(t2_qr_ev,1,1,1,1,1) \
  TX(t1_qs_sd,1,1,1,1,1) TX(t2_qs_sd,1,1,1,1,1) TX(t1_qs_me,1,1,1,1,1) TX(t2_qs_me,1,1,1,1,1) \
  TX(t1_qg_sd,1,1,1,1,1) TX(t1_qg_me,1,1,1,1,1) \
  TX(nic2,1,1,1,1,1) TX(nii2,1,1,1,1,1) TX(nii3,1,1,1,1,1) TX(nir2,1,1,1,1,1) \
  TX(nir3,1,1,1,1,1) TX(nis2,1,1,1,1,1) TX(nig2,1,1,1,1,1) TX(nig3,1,1,1,1,1) \
  TX(niin2,1,1,1,1,1) TX(nic1,1,1,1,1,1) \
  TX(dc,100,1,1,1,1) TX(dtc,100,1,1,1,1) TX(di,100,1,1,1,1) TX(dti,100,1,1,1,1) \
  TX(dr,100,1,1,1,1) TX(dtr,100,1,1,1,1) TX(ds,100,1,1,1,1) TX(dts,100,1,1,1,1) \
  TX(dg,100,1,1,1,1) TX(dtg,100,1,1,1,1) TX(t_nc,100,1,1,1,1) \
  TX(hbins,50,1,1,1,1) TX(dhbins,50,1,1,1,1) TX(sbins_radar,50,1,1,1,1) \
  TX(dsbins_radar,50,1,1,1,1) TX(gbins_radar,50,1,1,1,1) TX(dgbins_radar,50,1,1,1,1) \
  TX(t_efrw,100,100,1,1,1) TX(t_efsw,100,100,1,1,1) \
  TX(tpc_wev,100,37,100,1,1) TX(tnc_wev,100,37,100,1,1) \
  TX(tnccn_act,7,9,7,5,4) \
  TX(tps_iaus,64,55,1,1,1) TX(tni_iaus,64,55,1,1,1) TX(tpi_ide,64,55,1,1,1) \
  TX(tpi_qcfz,37,100,45,55,1) TX(tni_qcfz,37,100,45,55,1) \
  TX(tpi_qrfz,37,37,45,55,1) TX(tpg_qrfz,37,37,45,55,1) \
  TX(tni_qrfz,37,37,45,55,1) TX(tnr_qrfz,37,37,45,55,1) \
  TX(tcs_racs1,37,9,37,37,1) TX(tmr_racs1,37,9,37,37,1) TX(tcs_racs2,37,9,37,37,1) \
  TX(tmr_racs2,37,9,37,37,1) TX(tcr_sacr1,37,9,37,37,1) TX(tms_sacr1,37,9,37,37,1) \
  TX(tcr_sacr2,37,9,37,37,1) TX(tms_sacr2,37,9,37,37,1) TX(tnr_racs1,37,9,37,37,1) \
  TX(tnr_racs2,37,9,37,37,1) TX(tnr_sacr1,37,9,37,37,1) TX(tnr_sacr2,37,9,37,37,1) \
  TX(tcg_racg,37,37,9,37,37) TX(tmr_racg,37,37,9,37,37) TX(tcr_gacr,37,37,9,37,37) \
  TX(tnr_racg,37,37,9,37,37) TX(tnr_gacr,37,37,9,37,37)

struct TempoBlob {
#define TEMPO_TX_MEMBER(name, d1, d2, d3, d4, d5) float name[(d1) * (d2) * (d3) * (d4) * (d5)];
  TEMPO_FIELDS(TEMPO_TX_MEMBER)
#undef TEMPO_TX_MEMBER
};

// Leading dimensions per field, for the multi-dimensional accessors.
#define TEMPO_TX_DIMS(name, d1, d2, d3, d4, d5) \
  enum : long long { TD1_##name = (d1), TD2_##name = (d2), TD3_##name = (d3), TD4_##name = (d4) };
TEMPO_FIELDS(TEMPO_TX_DIMS)
#undef TEMPO_TX_DIMS

struct TempoParams {
  const TempoBlob* L;
};

#define PS(name) (P.L->name[0])
#define PI(name) ((int)(P.L->name[0]))
#define PA1(name, i) (P.L->name[(long long)(i) - 1])
#define PA2(name, i, j) (P.L->name[((long long)(i) - 1) + TD1_##name * ((long long)(j) - 1)])
#define PA3(name, i, j, k) (P.L->name[((long long)(i) - 1) + TD1_##name * (((long long)(j) - 1) + \
    TD2_##name * ((long long)(k) - 1))])
#define PA4(name, i, j, k, l) (P.L->name[((long long)(i) - 1) + TD1_##name * (((long long)(j) - 1) + \
    TD2_##name * (((long long)(k) - 1) + TD3_##name * ((long long)(l) - 1)))])
#define PA5(name, i, j, k, l, m) (P.L->name[((long long)(i) - 1) + TD1_##name * (((long long)(j) - 1) + \
    TD2_##name * (((long long)(k) - 1) + TD3_##name * (((long long)(l) - 1) + \
    TD4_##name * ((long long)(m) - 1))))])

// Per-call context: the Fortran module variables global_dt / global_inverse_dt
// and the configuration flags (module_mp_tempo_cfgs::ty_tempo_cfgs).
struct TempoCtx {
  float global_dt;
  float global_inverse_dt;
  int aerosolaware_flag;
  int hailaware_flag;
  int semi_sedi_flag;
  int refl10cm_from_melting_flag;
  int turn_off_micro_flag;
  int cloud_condensation_flag;
  int refl10cm_flag;
  int re_cloud_flag;
  int re_ice_flag;
  int re_snow_flag;
  int max_hail_diameter_flag;
  int first_call_main;  // v3.2.5: tempo_run is_first_step (itimestep == 1), every column
  int hailhyperaware_flag;       // ty_tempo_cfgs%hailhyperaware_flag (v3.2.x, default on)
  int diagnostic_aerosols_flag;  // ty_tempo_cfgs%diagnostic_aerosols_flag (default off)
  int rain_snow_closed_flag;     // gpuwm 3.0.8: 1 closed collection limiters (default), 2 closed-reclosure, 0 upstream
  int semi_sedi_decfl;           // the semi-Lagrangian fall's Courant limit (0: TEMPO's 10); also keeps sizeof a whole number of doubles, as the engine's
};


