// Derived from gpuwm TEMPO v3.2.5 kernels; carries upstream Apache-2.0 NOAA/UCAR/CU notice.
#include "tempo325_common_ad.cuh"

namespace tempo_tl {
using namespace tempo_ad;
using ad_t = tempo_ad::ADual;
#include "tempo325_body_ad.cuh"

struct ColStateAD {
    ad_t f[NFLD][TEMPO_NZP];
};
} // namespace tempo_tl

extern "C" __global__ void tempo_columns_tl_sizes(long long* out) {
    out[0] = (long long)sizeof(tempo_tl::TempoWorkAD);
    out[1] = (long long)sizeof(tempo_tl::ColStateAD);
}

extern "C" __global__ void tempo_columns_tl(
    const float* blob,
    TempoCtx C,
    int ncol,
    int nz,
    int col0,
    int batch_n,
    const ColTile* S_in,
    ColTile* S_out,
    const double* dS_in,
    double* dS_out,
    double* sfc_out,
    double* d_sfc_out,
    double* cd_out,
    double* d_cd_out,
    tempo_tl::TempoWorkAD* work_ad,
    tempo_tl::ColStateAD* col_ad,
    const float* qc_bl,
    const float* fraction_bl,
    int nt)
{
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= batch_n) return;
    int i = col0 + bi;
    if (i >= ncol) return;

    TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
    TempoCtx c = C;
    const ColTile& sin_view = TEMPO_CVIEW(ColTile, &S_in[i / TEMPO_TILE], i % TEMPO_TILE);
    ColTile* sout_ptr = S_out ? &TEMPO_VIEW(ColTile, &S_out[i / TEMPO_TILE], i % TEMPO_TILE) : nullptr;

    tempo_tl::ColStateAD& s = col_ad[bi];
    tempo_tl::TempoWorkAD& W = work_ad[bi];

    for (int j = 0; j < NFLD; ++j) {
        s.f[j][0] = tempo_ad::ADual(sin_view.f[j][0], 0.0);
        for (int k = 1; k <= nz; ++k) {
            long long off = ((long long)j * nz + (long long)(k - 1)) * ncol + i;
            double dv = dS_in ? dS_in[off] : 0.0;
            s.f[j][k] = tempo_ad::ADual(sin_view.f[j][k], dv);
        }
        for (int k = nz + 1; k < TEMPO_NZP; ++k) {
            s.f[j][k] = tempo_ad::ADual(sin_view.f[j][k], 0.0);
        }
    }

    tempo_tl::tempo_main_column(
        P, c, nz, W,
        TSP<tempo_ad::ADual>(s.f[4]), TSP<tempo_ad::ADual>(s.f[5]), TSP<tempo_ad::ADual>(s.f[7]),
        TSP<tempo_ad::ADual>(s.f[6]), TSP<tempo_ad::ADual>(s.f[8]), TSP<tempo_ad::ADual>(s.f[9]),
        // gpuwm 3.0.8 (a61d1b50af): a flag that is off means its arrays are absent, as the engine's
        // tempo_columns passes them (hail volume and number with hail-aware off; cloud number and the
        // two aerosols with aerosol-aware off).
        c.hailaware_flag ? TSP<tempo_ad::ADual>(s.f[16]) : TSP<tempo_ad::ADual>(nullptr), TSP<tempo_ad::ADual>(s.f[10]), TSP<tempo_ad::ADual>(s.f[11]),
        c.aerosolaware_flag ? TSP<tempo_ad::ADual>(s.f[12]) : TSP<tempo_ad::ADual>(nullptr),
        c.hailaware_flag ? TSP<tempo_ad::ADual>(s.f[15]) : TSP<tempo_ad::ADual>(nullptr),
        c.aerosolaware_flag ? TSP<tempo_ad::ADual>(s.f[13]) : TSP<tempo_ad::ADual>(nullptr),
        c.aerosolaware_flag ? TSP<tempo_ad::ADual>(s.f[14]) : TSP<tempo_ad::ADual>(nullptr), TSP<tempo_ad::ADual>(s.f[0]), TSP<const tempo_ad::ADual>(s.f[1]),
        TSP<const tempo_ad::ADual>(s.f[2]), TSP<const tempo_ad::ADual>(s.f[3]));

    if (qc_bl && fraction_bl) {
        tempo_tl::tempo_subgrid_cloud_radii(
            P, c, nz, W,
            TSP<const tempo_ad::ADual>(s.f[5]), TSP<const tempo_ad::ADual>(s.f[6]),
            TSP<const tempo_ad::ADual>(s.f[7]), TSP<const tempo_ad::ADual>(s.f[8]),
            TSP<const tempo_ad::ADual>(s.f[12]), TSP<const tempo_ad::ADual>(s.f[2]),
            qc_bl, fraction_bl, nt, i);
    }

    for (int j = 0; j < NFLD; ++j) {
        if (sout_ptr) sout_ptr->f[j][0] = s.f[j][0].v;
        for (int k = 1; k <= nz; ++k) {
            if (sout_ptr) sout_ptr->f[j][k] = s.f[j][k].v;
            if (dS_out) {
                long long off = ((long long)j * nz + (long long)(k - 1)) * ncol + i;
                dS_out[off] = s.f[j][k].d;
            }
        }
        if (sout_ptr) {
            for (int k = nz + 1; k < TEMPO_NZP; ++k) sout_ptr->f[j][k] = s.f[j][k].v;
        }
    }

    if (sfc_out || d_sfc_out) {
        tempo_ad::ADual mh = W.max_hail_diameter[1];
        for (int k = 2; k <= nz; ++k) {
            mh = (W.max_hail_diameter[k].v > mh.v) ? W.max_hail_diameter[k] : mh;
        }
        tempo_ad::ADual sv[8] = {
            W.rain_precip, W.ice_liquid_equiv_precip, W.snow_liquid_equiv_precip,
            W.graupel_liquid_equiv_precip, W.frz_rain_precip, W.frozen_fraction,
            W.max_hail_diameter[1], mh
        };
        for (int m = 0; m < 8; ++m) {
            long long off = (long long)m * ncol + i;
            if (sfc_out)   sfc_out[off]   = (double)sv[m].v;
            if (d_sfc_out) d_sfc_out[off] = sv[m].d;
        }
    }

    if (cd_out || d_cd_out) {
        long long plane = (long long)nz * ncol;
        for (int k = 1; k <= nz; ++k) {
            long long o = (long long)(k - 1) * ncol + i;
            if (cd_out) {
                cd_out[o]             = (double)W.refl10cm[k].v;
                cd_out[plane + o]     = (double)W.re_cloud[k].v;
                cd_out[2 * plane + o] = (double)W.re_ice[k].v;
                cd_out[3 * plane + o] = (double)W.re_snow[k].v;
            }
            if (d_cd_out) {
                d_cd_out[o]             = W.refl10cm[k].d;
                d_cd_out[plane + o]     = W.re_cloud[k].d;
                d_cd_out[2 * plane + o] = W.re_ice[k].d;
                d_cd_out[3 * plane + o] = W.re_snow[k].d;
            }
        }
    }
}

extern "C" __global__ void tempo_pack_adapter_tl(
    const float* const* f,
    const double* const* df,
    const float* pii,
    const double* dpii,
    const float* emission,
    const double* demission,
    double dt,
    int nz,
    int nt,
    int c0,
    int n,
    ColTile* S_out,
    double* dS_out)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    long long g = c0 + c;
    ColTile& s = TEMPO_VIEW(ColTile, &S_out[c / TEMPO_TILE], c % TEMPO_TILE);
    for (int j = 0; j < NFLD; ++j) {
        const float* a = f[j];
        const double* da = df ? df[j] : nullptr;
        s.f[j][0] = 0.0f;
        for (int k = 1; k <= nz; ++k) {
            long long o = (long long)(k - 1) * nt + g;
            long long soff = ((long long)j * nz + (long long)(k - 1)) * n + c;
            float val = a[o];
            double dval = da ? da[o] : 0.0;
            if (j == 0) {
                float p = pii[o];
                double dp = dpii ? dpii[o] : 0.0;
                s.f[0][k] = val * p;
                if (dS_out) dS_out[soff] = dval * (double)p + (double)val * dp;
            } else if (j == 16) {
                s.f[16][k] = val * 1000.0f;
                if (dS_out) dS_out[soff] = dval * 1000.0;
            } else {
                s.f[j][k] = val;
                if (dS_out) dS_out[soff] = dval;
            }
        }
        for (int k = nz + 1; k < TEMPO_NZP; ++k) s.f[j][k] = 0.0f;
    }
    if (emission) {
        float dtf = (float)dt;
        s.f[13][1] += emission[g] * dtf;
        if (dS_out && demission) {
            long long soff = ((long long)13 * nz + 0) * n + c;
            dS_out[soff] += demission[g] * (double)dtf;
        }
    }
}

extern "C" __global__ void tempo_unpack_adapter_tl(
    float* const* f_out,
    double* const* df_out,
    const int* which,
    int nwhich,
    const float* pii,
    const double* dpii,
    const float* emission,
    const double* demission,
    double dt,
    int nz,
    int nt,
    int c0,
    int n,
    const ColTile* S_in,
    const double* dS_in,
    ColTile* S_out,
    double* dS_out,
    const double* sfc_in,
    const double* d_sfc_in,
    const double* cd_in,
    const double* d_cd_in,
    double* sfc_out,
    double* d_sfc_out,
    double* cd_out,
    double* d_cd_out)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    long long g = c0 + c;
    const ColTile& sin_v = TEMPO_CVIEW(ColTile, &S_in[c / TEMPO_TILE], c % TEMPO_TILE);
    ColTile& sout_v = TEMPO_VIEW(ColTile, &S_out[c / TEMPO_TILE], c % TEMPO_TILE);

    for (int j = 0; j < NFLD; ++j) {
        sout_v.f[j][0] = sin_v.f[j][0];
        for (int k = nz + 1; k < TEMPO_NZP; ++k) sout_v.f[j][k] = sin_v.f[j][k];
        for (int k = 1; k <= nz; ++k) {
            long long o = (long long)(k - 1) * nt + g;
            long long soff = ((long long)j * nz + (long long)(k - 1)) * n + c;
            float sv = sin_v.f[j][k];
            double dsv = dS_in ? dS_in[soff] : 0.0;
            if (j == 13 && k == 1 && emission) {
                float dtf = (float)dt;
                sv += emission[g] * dtf;
                if (demission) dsv += demission[g] * (double)dtf;
            }
            if (j == 0) {
                float p = pii[o];
                double dp = dpii ? dpii[o] : 0.0;
                float outv = sv / p;
                double inv_p = 1.0 / (double)p;
                double doutv = (dsv - ((double)outv) * dp) * inv_p;
                sout_v.f[0][k] = outv;
                if (dS_out) dS_out[soff] = doutv;
            } else if (j == 16) {
                float outv = sv * 1.0e-3f;
                double doutv = dsv * (double)1.0e-3f;
                sout_v.f[16][k] = outv;
                if (dS_out) dS_out[soff] = doutv;
            } else {
                sout_v.f[j][k] = sv;
                if (dS_out) dS_out[soff] = dsv;
            }
        }
    }

    for (int m = 0; m < nwhich; ++m) {
        int j = which[m];
        float* a = f_out ? f_out[m] : nullptr;
        double* da = df_out ? df_out[m] : nullptr;
        for (int k = 1; k <= nz; ++k) {
            long long o = (long long)(k - 1) * nt + g;
            long long soff = ((long long)j * nz + (long long)(k - 1)) * n + c;
            if (a) a[o] = sout_v.f[j][k];
            if (da) {
                float sv = sin_v.f[j][k];
                double dsv = dS_in ? dS_in[soff] : 0.0;
                if (j == 13 && k == 1 && emission && demission) dsv += demission[g] * (double)((float)dt);
                if (j == 0) {
                    float p = pii[o];
                    double dp = dpii ? dpii[o] : 0.0;
                    float outv = sv / p;
                    double inv_p = 1.0 / (double)p;
                    da[o] = (dsv - ((double)outv) * dp) * inv_p;
                } else if (j == 16) {
                    da[o] = dsv * (double)1.0e-3f;
                } else {
                    da[o] = dsv;
                }
            }
        }
    }

    if (sfc_in && sfc_out) {
        for (int m = 0; m < 8; ++m) {
            long long o_in = (long long)m * n + c;
            long long o_out = (long long)m * nt + g;
            sfc_out[o_out] = sfc_in[o_in];
            if (d_sfc_out) d_sfc_out[o_out] = d_sfc_in ? d_sfc_in[o_in] : 0.0;
        }
    }
    if (cd_in && cd_out) {
        long long plane_in = (long long)nz * n;
        long long plane_out = (long long)nz * nt;
        for (int m = 0; m < 4; ++m) {
            for (int k = 1; k <= nz; ++k) {
                long long o_in = (long long)m * plane_in + (long long)(k - 1) * n + c;
                long long o_out = (long long)m * plane_out + (long long)(k - 1) * nt + g;
                cd_out[o_out] = cd_in[o_in];
                if (d_cd_out) d_cd_out[o_out] = d_cd_in ? d_cd_in[o_in] : 0.0;
            }
        }
    }
}

extern "C" __global__ void tempo_coltile_to_flat_f32(
    const ColTile* S, int nz, int ncol, float* flat_out)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    const ColTile& s = TEMPO_CVIEW(ColTile, &S[c / TEMPO_TILE], c % TEMPO_TILE);
    for (int j = 0; j < NFLD; ++j) {
        for (int k = 1; k <= nz; ++k) {
            long long off = ((long long)j * nz + (long long)(k - 1)) * ncol + c;
            flat_out[off] = s.f[j][k];
        }
    }
}

extern "C" __global__ void tempo_flat_f32_to_coltile(
    const float* flat_in, int nz, int ncol, ColTile* S)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    ColTile& s = TEMPO_VIEW(ColTile, &S[c / TEMPO_TILE], c % TEMPO_TILE);
    for (int j = 0; j < NFLD; ++j) {
        s.f[j][0] = 0.0f;
        for (int k = 1; k <= nz; ++k) {
            long long off = ((long long)j * nz + (long long)(k - 1)) * ncol + c;
            s.f[j][k] = flat_in[off];
        }
        for (int k = nz + 1; k < TEMPO_NZP; ++k) s.f[j][k] = 0.0f;
    }
}
