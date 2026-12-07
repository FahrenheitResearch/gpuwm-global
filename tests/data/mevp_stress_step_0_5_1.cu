extern "C" __global__
void mevp_stress_step(
    const double* __restrict__ u,
    const double* __restrict__ v,
    const double* __restrict__ P,
    const double* __restrict__ dxt,
    const double* __restrict__ dyt,
    const double* __restrict__ dxq,
    const double* __restrict__ dyq,
    const unsigned char* __restrict__ wet,
    const unsigned char* __restrict__ qmask,
    double* __restrict__ s1,
    double* __restrict__ s2,
    double* __restrict__ s12,
    int ny, int nx, int tripolar,
    double inv_e2, double delta_min2, double delta_min, double inv_alpha
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int total = ny * nx;
    if (idx >= total) return;
    int j = idx / nx;
    int i = idx - j * nx;
    int im = (i == 0) ? (nx - 1) : (i - 1);
    int ip = (i == nx - 1) ? 0 : (i + 1);

    // Strain rates e11, e22 at T(j, i)
    if (wet[idx]) {
        double e11 = (u[idx] - u[j * nx + im]) / dxt[idx];
        double v_s = (j > 0) ? v[(j - 1) * nx + i] : 0.0;
        double e22 = (v[idx] - v_s) / dyt[idx];
        double div = e11 + e22;
        double shear_t = e11 - e22;

        // Average e12^2 from surrounding 4 q-points (computed inline from u, v)
        // For efficiency, use s12's previous step? No: compute exact e12 at q(j,i)!
        // We compute e12 at the 4 corners around T(j,i): (j,i), (j,im), (j-1,i), (j-1,im)
        double e12_sq_sum = 0.0;
        for (int dj = -1; dj <= 0; ++dj) {
            int jq = j + dj;
            if (jq < 0) continue;
            for (int di = -1; di <= 0; ++di) {
                int iq = (i + di + nx) % nx;
                int qidx = jq * nx + iq;
                if (qmask[qidx]) {
                    int iqp = (iq == nx - 1) ? 0 : (iq + 1);
                    double u_n;
                    if (jq < ny - 1) {
                        u_n = u[(jq + 1) * nx + iq];
                    } else if (tripolar) {
                        int ipart = (nx - 2 - iq + nx) % nx;
                        u_n = -u[(ny - 1) * nx + ipart];
                    } else {
                        u_n = 0.0;
                    }
                    double dudy = (u_n - u[qidx]) / dyq[qidx];
                    double dvdx = (v[jq * nx + iqp] - v[qidx]) / dxq[qidx];
                    double e12c = 0.5 * (dudy + dvdx);
                    e12_sq_sum += e12c * e12c;
                }
            }
        }
        double e12_sq = 0.25 * e12_sq_sum;
        double delta = sqrt(div * div + inv_e2 * (shear_t * shear_t + 4.0 * e12_sq) + delta_min2);
        double Pi = P[idx];
        double zeta = Pi / (2.0 * delta);
        double eta = zeta * inv_e2;
        double Pr = Pi * delta / (delta + delta_min);

        s1[idx] += inv_alpha * (2.0 * zeta * div - Pr - s1[idx]);
        s2[idx] += inv_alpha * (2.0 * eta * shear_t - s2[idx]);
    } else {
        s1[idx] = 0.0;
        s2[idx] = 0.0;
    }

    // Shear stress s12 at q(j, i)
    if (qmask[idx]) {
        double u_n;
        if (j < ny - 1) {
            u_n = u[(j + 1) * nx + i];
        } else if (tripolar) {
            int ipart = (nx - 2 - i + nx) % nx;
            u_n = -u[(ny - 1) * nx + ipart];
        } else {
            u_n = 0.0;
        }
        double e12 = 0.5 * ((u_n - u[idx]) / dyq[idx] + (v[j * nx + ip] - v[idx]) / dxq[idx]);
        // Average P and delta from surrounding 4 T-cells (here P_q from wet neighbors)
        double P_sum = 0.0;
        int cnt = 0;
        int jn = (j < ny - 1) ? (j + 1) : (ny - 1);
        int i_nw = (j < ny - 1) ? i : (nx - 1 - i);
        int i_ne = (j < ny - 1) ? ip : (nx - 1 - ip);
        int t_idx[4] = { j * nx + i, j * nx + ip, jn * nx + i_nw, jn * nx + i_ne };
        for (int k = 0; k < 4; ++k) {
            if (j == ny - 1 && !tripolar && k >= 2) continue;
            if (wet[t_idx[k]]) {
                P_sum += P[t_idx[k]];
                cnt += 1;
            }
        }
        double Pq = (cnt > 0) ? (P_sum / cnt) : 0.0;
        // Approximate delta at q from local e12 + average div/shear
        double delta_q = sqrt(inv_e2 * 4.0 * e12 * e12 + delta_min2);
        double eta_q = (Pq / (2.0 * delta_q)) * inv_e2;
        s12[idx] += inv_alpha * (2.0 * eta_q * e12 - s12[idx]);
    } else {
        s12[idx] = 0.0;
    }
}
