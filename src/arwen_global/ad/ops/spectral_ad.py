# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Adjoints of the spectral transform, its projection and the batched contractions.
"""
from __future__ import annotations

import cupy as cp
import numpy as np


def real_dot(a, b) -> float:
    """Exact FP64 real inner product <a, b>_R = sum(Re(a)*Re(b) + Im(a)*Im(b))."""
    a64 = cp.asarray(a)
    b64 = cp.asarray(b)
    if cp.iscomplexobj(a64) or cp.iscomplexobj(b64):
        val = cp.sum(
            a64.real.astype(cp.float64) * b64.real.astype(cp.float64)
            + a64.imag.astype(cp.float64) * b64.imag.astype(cp.float64)
        )
    else:
        val = cp.sum(a64.astype(cp.float64) * b64.astype(cp.float64))
    return float(val)


def _contract_adj(transform, values, table, *, forward_transposed: bool = False):
    """Exact adjoint of transform._batched_contract(x, table, transposed=forward_transposed)."""
    xp = transform.backend.xp
    arr = xp.asarray(values, dtype=transform.backend.complex_dtype)
    lead = arr.shape[:-2]
    k = arr.shape[-2]
    m_width = arr.shape[-1]
    assert m_width == transform.truncation + 1

    if table.layout == "jn":
        n_out = transform.grid.nlat if not forward_transposed else (transform.truncation + 1)
        adj_transpose = not forward_transposed
    else:
        n_out = (transform.truncation + 1) if not forward_transposed else transform.grid.nlat
        adj_transpose = not forward_transposed

    stacked = xp.moveaxis(arr, -1, 0).reshape(m_width, -1, k)
    real_in = xp.ascontiguousarray(stacked.real)
    imag_in = xp.ascontiguousarray(stacked.imag)
    batch = stacked.shape[1]

    real_out = xp.empty((m_width, batch, n_out), dtype=transform.backend.float_dtype)
    imag_out = xp.empty_like(real_out)

    with transform._contraction_scope():
        for m0, m1, dense in table.expanded():
            mat = dense.transpose(0, 2, 1) if adj_transpose else dense
            real_out[m0:m1] = real_in[m0:m1] @ mat
            imag_out[m0:m1] = imag_in[m0:m1] @ mat

    out = xp.empty(real_out.shape, dtype=transform.backend.complex_dtype)
    out.real = real_out
    out.imag = imag_out
    return xp.moveaxis(out.reshape(m_width, *lead, n_out), 0, -1)


def fourier_waist_adj(transform, waist_bar):
    """Exact adjoint of transform.fourier_waist(field) -> (*lead, nlat, T+1)."""
    xp = transform.backend.xp
    nlon = transform.grid.nlon
    t1 = transform.truncation + 1
    w = xp.asarray(waist_bar, dtype=transform.backend.complex_dtype)
    lead = w.shape[:-2]
    nlat = w.shape[-2]
    half_n = nlon // 2 + 1
    spec = xp.zeros((*lead, nlat, half_n), dtype=transform.backend.complex_dtype)
    spec[..., 0] = w[..., 0].real
    if t1 > 1:
        if nlon % 2 == 0 and t1 == half_n:
            spec[..., 1:t1 - 1] = 0.5 * w[..., 1:t1 - 1]
            spec[..., t1 - 1] = w[..., t1 - 1].real
        else:
            spec[..., 1:t1] = 0.5 * w[..., 1:t1]
    grid_bar = xp.fft.irfft(spec, n=nlon, axis=-1)
    return grid_bar.astype(transform.backend.float_dtype, copy=False)


def waist_to_grid_adj(transform, grid_bar):
    """Exact adjoint of transform.waist_to_grid(waist) -> (*lead, nlat, nlon)."""
    xp = transform.backend.xp
    nlon = transform.grid.nlon
    t1 = transform.truncation + 1
    g = xp.asarray(grid_bar, dtype=transform.backend.float_dtype)
    r = xp.fft.rfft(g, n=nlon, axis=-1)[..., :t1].astype(transform.backend.complex_dtype, copy=False)
    out = r.copy()
    out[..., 0] = r[..., 0].real
    if t1 > 1:
        if nlon % 2 == 0 and t1 == nlon // 2 + 1:
            out[..., 1:t1 - 1] = 2.0 * r[..., 1:t1 - 1]
            out[..., t1 - 1] = r[..., t1 - 1].real
        else:
            out[..., 1:t1] = 2.0 * r[..., 1:t1]
    return out


def project_adj(transform, coeff_bar):
    return transform.project(coeff_bar)


def forward_adj(transform, coeff_bar):
    xp = transform.backend.xp
    c = xp.asarray(coeff_bar, dtype=transform.backend.complex_dtype).copy()
    c[..., :, 0] = c[..., :, 0].real
    w_bar = _contract_adj(transform, c, transform._analysis, forward_transposed=False)
    return fourier_waist_adj(transform, w_bar)


def inverse_adj(transform, grid_bar):
    w_bar = waist_to_grid_adj(transform, grid_bar)
    return _contract_adj(transform, w_bar, transform._basis, forward_transposed=False)


def inverse_meridional_derivative_adj(transform, grid_bar):
    w_bar = waist_to_grid_adj(transform, grid_bar)
    return _contract_adj(transform, w_bar, transform._derivative_basis, forward_transposed=False)


def inverse_zonal_derivative_adj(transform, grid_bar):
    c_bar = inverse_adj(transform, grid_bar)
    return c_bar * (-transform._zonal_wavenumber)


def gradient_adj(transform, east_bar, north_bar):
    xp = transform.backend.xp
    eb = xp.asarray(east_bar, dtype=transform.backend.float_dtype)
    nb = xp.asarray(north_bar, dtype=transform.backend.float_dtype)
    scale_e = eb / (transform.grid.radius_m * transform._coslat)
    scale_n = nb / transform.grid.radius_m
    return inverse_zonal_derivative_adj(transform, scale_e) + inverse_meridional_derivative_adj(transform, scale_n)


def laplacian_adj(transform, coeff_bar):
    return transform.laplacian(coeff_bar)


def inverse_laplacian_adj(transform, coeff_bar):
    xp = transform.backend.xp
    cb = transform.project(coeff_bar)
    out = xp.zeros_like(cb)
    eig = transform._laplacian_eigen
    out[..., 1:, :] = cb[..., 1:, :] / eig[1:, None]
    return out


def wind_from_vordiv_adj(vec_op, u_bar, v_bar):
    t = vec_op.transform
    xp = t.backend.xp
    ub = xp.asarray(u_bar, dtype=t.backend.float_dtype)
    vb = xp.asarray(v_bar, dtype=t.backend.float_dtype)
    psi_bar = gradient_adj(t, vb, -ub)
    chi_bar = gradient_adj(t, ub, vb)
    vor_bar = inverse_laplacian_adj(t, psi_bar)
    div_bar = inverse_laplacian_adj(t, chi_bar)
    return vor_bar, div_bar


def vordiv_from_wind_adj(vec_op, vor_bar, div_bar):
    t = vec_op.transform
    xp = t.backend.xp
    zb = project_adj(t, vor_bar)
    db = project_adj(t, div_bar)
    rot_bar = xp.stack([db, zb], axis=0)
    shr_bar = xp.stack([zb, -db], axis=0)
    fm_rot_bar = _contract_adj(t, rot_bar, t._basis, forward_transposed=True)
    fm_shr_bar = _contract_adj(t, shr_bar, t._derivative_basis, forward_transposed=True)
    fm_bar = fm_rot_bar * xp.conj(vec_op._rotation_weight) + fm_shr_bar * vec_op._shear_weight
    pair_bar = fourier_waist_adj(t, fm_bar)
    return pair_bar[0], pair_bar[1]


def diffusion_adj(diffusion, coeff_bar, transform, dt_s: float, *, strength: float = 1.0, background: bool = True):
    return diffusion.apply(coeff_bar, transform, dt_s, strength=strength, background=background)


def semi_implicit_apply_adj(si, d_new_bar, theta_new_bar, lnps_new_bar, transform, vertical, dt_s: float):
    if not si.active:
        return d_new_bar, theta_new_bar, lnps_new_bar
    backend = transform.backend
    xp = backend.xp
    operator = si.operator(vertical)
    b_matrix, c_matrix, structure = operator.device_matrices(backend)
    k2_host = si._wave_operator(transform)
    k2 = backend.asarray(k2_host, dtype=backend.float_dtype)
    dt = backend.float_dtype(float(dt_s) * si.divergence_weight)
    alpha = backend.float_dtype(si.off_centring_weight)
    one_minus_alpha = backend.float_dtype(1.0 - si.off_centring_weight)
    inverse = operator.helmholtz_inverse(
        backend, k2_host, float(dt_s) * si.divergence_weight, si.off_centring_weight
    )

    d_out_bar = project_adj(transform, d_new_bar)
    x_out_bar = xp.concatenate(
        [project_adj(transform, theta_new_bar), project_adj(transform, lnps_new_bar)[None]], axis=0
    )

    div_bar = xp.zeros_like(d_out_bar)
    x_bar = xp.zeros_like(x_out_bar)
    div_bar[..., 0, :] = d_out_bar[..., 0, :]
    x_bar[..., 0, :] = x_out_bar[..., 0, :]

    d_new_b = d_out_bar.copy()
    d_new_b[..., 0, :] = 0
    x_new_b = x_out_bar.copy()
    x_new_b[..., 0, :] = 0

    x_bar = x_bar + x_new_b
    c_adj = dt * xp.einsum("ij,inm->jnm", c_matrix, x_new_b)
    div_bar = div_bar + one_minus_alpha * c_adj
    d_new_b = d_new_b + alpha * c_adj

    forcing_b = xp.einsum("nij,inm->jnm", inverse, d_new_b)

    k2_col = k2[None, :, None]
    div_bar = div_bar + forcing_b
    x_bar = x_bar + dt * xp.einsum("ij,inm->jnm", b_matrix, k2_col * forcing_b)
    div_bar = div_bar - (alpha * one_minus_alpha * dt * dt) * xp.einsum(
        "ij,inm->jnm", structure, k2_col * forcing_b
    )

    return div_bar, x_bar[:-1], x_bar[-1]


def semi_implicit_solve_shifted_adj(si, d_new_bar, theta_new_bar, lnps_new_bar, transform, vertical, tau_s: float):
    if not si.active:
        return d_new_bar, theta_new_bar, lnps_new_bar
    backend = transform.backend
    xp = backend.xp
    operator = si.operator(vertical)
    b_matrix, c_matrix, _structure = operator.device_matrices(backend)
    k2_host = si._wave_operator(transform)
    k2 = backend.asarray(k2_host, dtype=backend.float_dtype)
    tw_host = float(tau_s) * si.divergence_weight
    tw = backend.float_dtype(tw_host)
    inverse = operator.helmholtz_inverse(backend, k2_host, tw_host, 1.0)

    d_out_bar = project_adj(transform, d_new_bar)
    x_out_bar = xp.concatenate(
        [project_adj(transform, theta_new_bar), project_adj(transform, lnps_new_bar)[None]], axis=0
    )

    div_bar = xp.zeros_like(d_out_bar)
    x_bar = xp.zeros_like(x_out_bar)
    div_bar[..., 0, :] = d_out_bar[..., 0, :]
    x_bar[..., 0, :] = x_out_bar[..., 0, :]

    d_new_b = d_out_bar.copy()
    d_new_b[..., 0, :] = 0
    x_new_b = x_out_bar.copy()
    x_new_b[..., 0, :] = 0

    x_bar = x_bar + x_new_b
    d_new_b = d_new_b + tw * xp.einsum("ij,inm->jnm", c_matrix, x_new_b)

    forcing_b = xp.einsum("nij,inm->jnm", inverse, d_new_b)

    div_bar = div_bar + forcing_b
    x_bar = x_bar + tw * xp.einsum("ij,inm->jnm", b_matrix, k2[None, :, None] * forcing_b)

    return div_bar, x_bar[:-1], x_bar[-1]


_BORROW_ADJ_SRC = r"""
extern "C" __global__ void arwen_borrow_from_neighbours_adj_PTYPE_TYPE(
    const PTYPE* __restrict__ mass_in,
    const TYPE* __restrict__ mass_out_bar,
    const TYPE* __restrict__ moved_bar,
    TYPE* __restrict__ mass_in_bar,
    const long long plane, const int nlev)
{
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= plane) return;
    PTYPE mloc[256];
    signed char branch[512];
    for (int k = 0; k < nlev; ++k) {
        mloc[k] = mass_in[(long long)k * plane + p];
    }
    int step = 0;
    for (int k = 0; k < nlev; ++k) {
        for (int side = 0; side < 2; ++side) {
            const int j = side == 0 ? k - 1 : k + 1;
            if (j < 0 || j >= nlev) {
                branch[step++] = 0;
                continue;
            }
            PTYPE mj = mloc[j];
            PTYPE mk = mloc[k];
            PTYPE pos_j = (mj > (PTYPE)0) ? mj : (PTYPE)0;
            PTYPE neg_k = (-mk > (PTYPE)0) ? (-mk) : (PTYPE)0;
            PTYPE give;
            signed char b = 0;
            if (pos_j <= neg_k) {
                give = pos_j;
                b = (mj > (PTYPE)0) ? 1 : 0;
            } else {
                give = neg_k;
                b = (-mk > (PTYPE)0) ? 2 : 0;
            }
            mloc[j] = mj - give;
            mloc[k] = mk + give;
            branch[step++] = b;
        }
    }
    TYPE mbar[256];
    for (int k = 0; k < nlev; ++k) {
        mbar[k] = mass_out_bar[(long long)k * plane + p];
    }
    TYPE mv_bar = moved_bar[p];
    for (int k = nlev - 1; k >= 0; --k) {
        for (int side = 1; side >= 0; --side) {
            --step;
            const int j = side == 0 ? k - 1 : k + 1;
            if (j < 0 || j >= nlev) continue;
            signed char b = branch[step];
            TYPE give_bar = mv_bar + mbar[k] - mbar[j];
            if (b == 1) {
                mbar[j] += give_bar;
            } else if (b == 2) {
                mbar[k] -= give_bar;
            }
        }
    }
    for (int k = 0; k < nlev; ++k) {
        mass_in_bar[(long long)k * plane + p] = mbar[k];
    }
}
"""

_BORROW_ADJ_CACHE = {}


def borrow_from_neighbours_adj(mass_in, mass_out_bar, moved_bar):
    # The kernel is typed by the GRADIENTS, not the primal: with float64 gradients (a float64 window, or
    # grad_fp64) a float32 primal picked the float kernel, which then read the float64 gradient buffers as
    # float32 words (2026-11-26, T127 real start: 1.25e37 in 120 cells, then NaN in every gradient).  The
    # primal is widened exactly, so the kernel's branches on it are the same in either precision.
    # The branches are replayed in the primal's own type, as the forward took them.
    dtype = np.result_type(mass_in.dtype, mass_out_bar.dtype, moved_bar.dtype)
    type_name = "double" if dtype == np.float64 else "float"
    p_name = "double" if mass_in.dtype == np.float64 else "float"
    mass_out_bar = mass_out_bar.astype(dtype, copy=False)
    moved_bar = moved_bar.astype(dtype, copy=False)
    key = (p_name, type_name)
    if key not in _BORROW_ADJ_CACHE:
        src = _BORROW_ADJ_SRC.replace("PTYPE", p_name).replace("TYPE", type_name)
        mod = cp.RawModule(code=src, options=("-fmad=false",))
        _BORROW_ADJ_CACHE[key] = mod.get_function(f"arwen_borrow_from_neighbours_adj_{p_name}_{type_name}")
    ker = _BORROW_ADJ_CACHE[key]
    nlev = int(mass_in.shape[0])
    plane = int(mass_in.size // nlev)
    mass_in_bar = cp.empty(mass_in.shape, dtype=dtype)
    threads = 256
    blocks = (plane + threads - 1) // threads
    ker((blocks,), (threads,), (
        cp.ascontiguousarray(mass_in),
        cp.ascontiguousarray(mass_out_bar),
        cp.ascontiguousarray(moved_bar),
        mass_in_bar,
        np.int64(plane),
        np.int32(nlev),
    ))
    return mass_in_bar


def pack_lanes_adj(block_bar, nlanes: int, *, lo: int, n: int, ncol: int, nz: int, present_mask=None):
    out = []
    for j in range(nlanes):
        if present_mask is not None and not present_mask[j]:
            out.append(None)
            continue
        arr = cp.zeros((nz, ncol), dtype=block_bar.dtype)
        arr[:, lo:lo + n] = block_bar[:, j, :].T
        out.append(arr)
    return out


def unpack_lanes_adj(dst_bars, lane_index, nlanes: int, *, lo: int, n: int, nz: int):
    block_bar = cp.zeros((n, nlanes, nz), dtype=dst_bars[0].dtype)
    for i, db in enumerate(dst_bars):
        j = int(lane_index[i])
        block_bar[:, j, :] += db[:, lo:lo + n].T
    return block_bar


def unpack_table_adj(dst_bars, cols, width: int, *, lo: int, n: int):
    table_bar = cp.zeros((n, width), dtype=dst_bars[0].dtype)
    for i, db in enumerate(dst_bars):
        table_bar[:, int(cols[i])] += db[lo:lo + n]
    return table_bar
