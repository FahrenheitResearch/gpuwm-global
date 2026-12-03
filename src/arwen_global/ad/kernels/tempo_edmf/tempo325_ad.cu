// Derived from gpuwm TEMPO v3.2.5 kernels; carries upstream Apache-2.0 NOAA/UCAR/CU notice.
#include "tempo325_common_ad.cuh"

namespace tempo_rev {
using namespace tempo_ad;
using ad_t = tempo_ad::ARev;
#include "tempo325_body_ad.cuh"

struct ColStateAD {
    ad_t f[NFLD][TEMPO_NZP];
};
} // namespace tempo_rev

extern "C" __global__ void tempo_columns_ad_sizes(long long* out) {
    out[0] = (long long)sizeof(tempo_rev::TempoWorkAD);
    out[1] = (long long)sizeof(tempo_rev::ColStateAD);
    out[2] = (long long)sizeof(tempo_ad::ARevNode);
}

extern "C" __global__ void tempo_columns_ad(
    const float* blob,
    TempoCtx C,
    int ncol,
    int nz,
    int col0,
    int batch_n,
    const ColTile* S_in,
    ColTile* S_out,
    const double* gS_out,
    const double* g_sfc_out,
    const double* g_cd_out,
    double* gS_in,
    double* sfc_out,
    double* cd_out,
    tempo_rev::TempoWorkAD* work_ad,
    tempo_rev::ColStateAD* col_ad,
    tempo_ad::ARevNode* global_nodes,
    double* global_adj,
    uint32_t max_nodes_per_thread,
    int* overflow_flag,
    uint32_t* peak_nodes,
    const float* qc_bl,
    const float* fraction_bl,
    int nt)
{
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= batch_n) return;
    int i = col0 + bi;
    if (i >= ncol) return;

    tempo_ad::ARevTape tape(global_nodes, global_adj, (size_t)bi, max_nodes_per_thread, overflow_flag, peak_nodes);

    TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
    TempoCtx c = C;
    const ColTile& sin_view = TEMPO_CVIEW(ColTile, &S_in[i / TEMPO_TILE], i % TEMPO_TILE);
    ColTile* sout_ptr = S_out ? &TEMPO_VIEW(ColTile, &S_out[i / TEMPO_TILE], i % TEMPO_TILE) : nullptr;

    tempo_rev::ColStateAD& s = col_ad[bi];
    tempo_rev::TempoWorkAD& W = work_ad[bi];

    for (int j = 0; j < NFLD; ++j) {
        s.f[j][0] = tempo_ad::ARev(sin_view.f[j][0]);
        for (int k = 1; k <= nz; ++k) {
            s.f[j][k] = tape.input((uint32_t)j, (uint64_t)k, sin_view.f[j][k]);
        }
        for (int k = nz + 1; k < TEMPO_NZP; ++k) {
            s.f[j][k] = tempo_ad::ARev(sin_view.f[j][k]);
        }
    }

    tempo_rev::tempo_main_column(
        P, c, nz, W,
        TSP<tempo_ad::ARev>(s.f[4]), TSP<tempo_ad::ARev>(s.f[5]), TSP<tempo_ad::ARev>(s.f[7]),
        TSP<tempo_ad::ARev>(s.f[6]), TSP<tempo_ad::ARev>(s.f[8]), TSP<tempo_ad::ARev>(s.f[9]),
        // gpuwm 3.0.8 (a61d1b50af): a flag that is off means its arrays are absent, as the engine's
        // tempo_columns passes them (hail volume and number with hail-aware off; cloud number and the
        // two aerosols with aerosol-aware off).
        c.hailaware_flag ? TSP<tempo_ad::ARev>(s.f[16]) : TSP<tempo_ad::ARev>(nullptr), TSP<tempo_ad::ARev>(s.f[10]), TSP<tempo_ad::ARev>(s.f[11]),
        c.aerosolaware_flag ? TSP<tempo_ad::ARev>(s.f[12]) : TSP<tempo_ad::ARev>(nullptr),
        c.hailaware_flag ? TSP<tempo_ad::ARev>(s.f[15]) : TSP<tempo_ad::ARev>(nullptr),
        c.aerosolaware_flag ? TSP<tempo_ad::ARev>(s.f[13]) : TSP<tempo_ad::ARev>(nullptr),
        c.aerosolaware_flag ? TSP<tempo_ad::ARev>(s.f[14]) : TSP<tempo_ad::ARev>(nullptr), TSP<tempo_ad::ARev>(s.f[0]), TSP<const tempo_ad::ARev>(s.f[1]),
        TSP<const tempo_ad::ARev>(s.f[2]), TSP<const tempo_ad::ARev>(s.f[3]));

    if (qc_bl && fraction_bl) {
        tempo_rev::tempo_subgrid_cloud_radii(
            P, c, nz, W,
            TSP<const tempo_ad::ARev>(s.f[5]), TSP<const tempo_ad::ARev>(s.f[6]),
            TSP<const tempo_ad::ARev>(s.f[7]), TSP<const tempo_ad::ARev>(s.f[8]),
            TSP<const tempo_ad::ARev>(s.f[12]), TSP<const tempo_ad::ARev>(s.f[2]),
            qc_bl, fraction_bl, nt, i);
    }

    for (int j = 0; j < NFLD; ++j) {
        if (sout_ptr) sout_ptr->f[j][0] = s.f[j][0].v;
        for (int k = 1; k <= nz; ++k) {
            if (sout_ptr) sout_ptr->f[j][k] = s.f[j][k].v;
            if (gS_out) {
                long long off = ((long long)j * nz + (long long)(k - 1)) * ncol + i;
                tape.seed(s.f[j][k], gS_out[off]);
            }
        }
        if (sout_ptr) {
            for (int k = nz + 1; k < TEMPO_NZP; ++k) sout_ptr->f[j][k] = s.f[j][k].v;
        }
    }

    if (sfc_out || g_sfc_out) {
        tempo_ad::ARev mh = W.max_hail_diameter[1];
        for (int k = 2; k <= nz; ++k) {
            mh = (W.max_hail_diameter[k].v > mh.v) ? W.max_hail_diameter[k] : mh;
        }
        tempo_ad::ARev sv[8] = {
            W.rain_precip, W.ice_liquid_equiv_precip, W.snow_liquid_equiv_precip,
            W.graupel_liquid_equiv_precip, W.frz_rain_precip, W.frozen_fraction,
            W.max_hail_diameter[1], mh
        };
        for (int m = 0; m < 8; ++m) {
            long long off = (long long)m * ncol + i;
            if (sfc_out)   sfc_out[off] = (double)sv[m].v;
            if (g_sfc_out) tape.seed(sv[m], g_sfc_out[off]);
        }
    }

    if (cd_out || g_cd_out) {
        long long plane = (long long)nz * ncol;
        for (int k = 1; k <= nz; ++k) {
            long long o = (long long)(k - 1) * ncol + i;
            if (cd_out) {
                cd_out[o]             = (double)W.refl10cm[k].v;
                cd_out[plane + o]     = (double)W.re_cloud[k].v;
                cd_out[2 * plane + o] = (double)W.re_ice[k].v;
                cd_out[3 * plane + o] = (double)W.re_snow[k].v;
            }
            if (g_cd_out) {
                tape.seed(W.refl10cm[k], g_cd_out[o]);
                tape.seed(W.re_cloud[k], g_cd_out[plane + o]);
                tape.seed(W.re_ice[k],   g_cd_out[2 * plane + o]);
                tape.seed(W.re_snow[k],  g_cd_out[3 * plane + o]);
            }
        }
    }

    for (int j = 0; j < NFLD; ++j) {
        for (int k = 1; k <= nz; ++k) {
            long long off = ((long long)j * nz + (long long)(k - 1)) * ncol + i;
            gS_in[off] = 0.0;
        }
    }
    tape.reverse_sweep_col(gS_in, nz, ncol, i);
}

extern "C" __global__ void tempo_pack_adapter_ad(
    const float* const* f,
    double* const* gf,
    const float* pii,
    double* gpii,
    const float* emission,
    double* gemission,
    double dt,
    int nz,
    int nt,
    int c0,
    int n,
    const double* gS_out)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    long long g = c0 + c;
    for (int j = 0; j < NFLD; ++j) {
        const float* a = f[j];
        double* ga = gf ? gf[j] : nullptr;
        for (int k = 1; k <= nz; ++k) {
            long long o = (long long)(k - 1) * nt + g;
            long long soff = ((long long)j * nz + (long long)(k - 1)) * n + c;
            double gs = gS_out[soff];
            if (j == 0) {
                if (ga) ga[o] = gs * (double)pii[o];
                if (gpii) gpii[o] = gs * (double)a[o];
            } else if (j == 16) {
                if (ga) ga[o] = gs * 1000.0;
            } else {
                if (ga) ga[o] = gs;
            }
        }
    }
    if (emission && gemission) {
        long long soff = ((long long)13 * nz + 0) * n + c;
        gemission[g] = gS_out[soff] * (double)((float)dt);
    }
}

extern "C" __global__ void tempo_unpack_adapter_ad(
    const double* const* gf_out,
    const int* which,
    int nwhich,
    const float* pii,
    double* gpii,
    const float* emission,
    double* gemission,
    double dt,
    int nz,
    int nt,
    int c0,
    int n,
    const ColTile* S_in,
    const double* gS_out,
    double* gS_in,
    const double* g_sfc_out,
    const double* g_cd_out,
    double* g_sfc_in,
    double* g_cd_in)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    long long g = c0 + c;
    const ColTile& sin_v = TEMPO_CVIEW(ColTile, &S_in[c / TEMPO_TILE], c % TEMPO_TILE);

    int f2m[NFLD];
    for (int j = 0; j < NFLD; ++j) f2m[j] = -1;
    for (int m = 0; m < nwhich; ++m) {
        int j = which[m];
        if (j >= 0 && j < NFLD) f2m[j] = m;
    }

    for (int j = 0; j < NFLD; ++j) {
        int m = f2m[j];
        const double* gfm = (m >= 0 && gf_out) ? gf_out[m] : nullptr;
        for (int k = 1; k <= nz; ++k) {
            long long o = (long long)(k - 1) * nt + g;
            long long soff = ((long long)j * nz + (long long)(k - 1)) * n + c;
            double gpost = (gS_out ? gS_out[soff] : 0.0) + (gfm ? gfm[o] : 0.0);
            if (j == 0) {
                float sv = sin_v.f[0][k];
                float p = pii[o];
                float outv = sv / p;
                double inv_p = 1.0 / (double)p;
                if (gS_in) gS_in[soff] = gpost * inv_p;
                if (gpii) gpii[o] = -gpost * ((double)outv) * inv_p;
            } else if (j == 16) {
                if (gS_in) gS_in[soff] = gpost * (double)1.0e-3f;
            } else {
                if (gS_in) gS_in[soff] = gpost;
            }
            if (j == 13 && k == 1 && emission && gemission) {
                gemission[g] = gpost * (double)((float)dt);
            }
        }
    }

    if (g_sfc_in && g_sfc_out) {
        for (int m = 0; m < 8; ++m) {
            long long o_in = (long long)m * n + c;
            long long o_out = (long long)m * nt + g;
            g_sfc_in[o_in] = g_sfc_out[o_out];
        }
    }
    if (g_cd_in && g_cd_out) {
        long long plane_in = (long long)nz * n;
        long long plane_out = (long long)nz * nt;
        for (int m = 0; m < 4; ++m) {
            for (int k = 1; k <= nz; ++k) {
                long long o_in = (long long)m * plane_in + (long long)(k - 1) * n + c;
                long long o_out = (long long)m * plane_out + (long long)(k - 1) * nt + g;
                g_cd_in[o_in] = g_cd_out[o_out];
            }
        }
    }
}
