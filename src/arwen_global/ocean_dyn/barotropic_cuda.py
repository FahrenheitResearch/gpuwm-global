"""Fused FP64 tripolar split-explicit substeps. Layout is row-major (j, i).

Every multiply, add, subtract and divide is written as its round-to-nearest
intrinsic (``__dmul_rn`` and the like), which the compiler never contracts
into a fused multiply-add, in the order the array loop in
``OceanModel.step`` evaluates it.  ``--fmad=false`` alone is not enough: in
gpuwm's default fast numerics the compile boundary drops that option
(gpuwm/numerics.py), and the kernels then part from the loop by an ulp
(measured on a 32 GB sm_120 card).  Written this way they give the loop's
bits in fast and strict numerics alike.
"""
from functools import lru_cache

import numpy as np


_SOURCE = r"""
#define MUL __dmul_rn
#define ADD __dadd_rn
#define SUB __dsub_rn
#define DIV __ddiv_rn

extern "C" __global__ void surface(
    int nx, int ny, double dt, double bebt, const bool* wet, const double* area,
    const double* dyu, const double* dxv, const double* u, const double* v,
    double* eta, double* ep, double* usum, double* vsum)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nx * ny) return;
    int i = k % nx;
    int w = (i > 0 ? k-1 : k+nx-1);
    double uf = MUL(u[k], dyu[k]), uw = MUL(u[w], dyu[w]);
    double vf = MUL(v[k], dxv[k]), vs = (k >= nx ? MUL(v[k-nx], dxv[k-nx]) : 0.0);
    double divergence = DIV(SUB(ADD(SUB(uf, uw), vf), vs), area[k]);
    double old = eta[k];
    double next = wet[k] ? SUB(old, MUL(dt, divergence)) : 0.0;
    eta[k] = next;
    ep[k] = ADD(next, MUL(bebt, SUB(next, old)));
    usum[k] = ADD(usum[k], u[k]);
    vsum[k] = ADD(vsum[k], v[k]);
}

extern "C" __global__ void advance_u(
    int nx, int ny, double dt, double gravity, const bool* mask,
    const double* depth, const double* dxu, const double* q, const double* force,
    const double* ep, const double* v, double* u)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nx * ny) return;
    if (!mask[k]) {u[k] = 0.0; return;}
    int i = k % nx, east = (i+1 < nx ? k+1 : k+1-nx);
    double qs = (k >= nx ? q[k-nx] : 0.0);
    double vs = (k >= nx ? v[k-nx] : 0.0);
    double ves = (k >= nx ? v[east-nx] : 0.0);
    double here = MUL(MUL(q[k], 0.5), ADD(v[k], v[east]));
    double south = MUL(MUL(qs, 0.5), ADD(vs, ves));
    double rotation = MUL(MUL(0.5, ADD(here, south)), depth[k]);
    double pressure = DIV(MUL(MUL(-gravity, depth[k]), SUB(ep[east], ep[k])), dxu[k]);
    u[k] = ADD(u[k], MUL(dt, ADD(ADD(pressure, rotation), force[k])));
}

extern "C" __global__ void advance_v(
    int nx, int ny, double dt, double gravity, const bool* mask,
    const double* depth, const double* dyv, const double* q, const double* force,
    const double* ep, const double* u, double* v)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nx * ny) return;
    if (!mask[k]) {v[k] = 0.0; return;}
    int i = k % nx, j = k / nx;
    int iw = (i > 0 ? i-1 : nx-1);
    int w = j*nx + iw;
    int fold_base = (ny-1)*nx;
    int n = (j+1 < ny ? k+nx : fold_base + nx-1-i);
    double un, uwn;
    if (j+1 < ny) {un = u[k+nx]; uwn = u[w+nx];}
    else {
        un = -u[fold_base+(nx-2-i+nx)%nx];
        uwn = -u[fold_base+(nx-2-iw+nx)%nx];
    }
    double here = MUL(MUL(q[k], 0.5), ADD(u[k], un));
    double west = MUL(MUL(q[w], 0.5), ADD(u[w], uwn));
    double rotation = MUL(MUL(0.5, ADD(here, west)), depth[k]);
    double pressure = DIV(MUL(MUL(-gravity, depth[k]), SUB(ep[n], ep[k])), dyv[k]);
    v[k] = ADD(v[k], MUL(dt, ADD(SUB(pressure, rotation), force[k])));
}

extern "C" __global__ void fold_v(int nx, int ny, double* v)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (nx+1)/2) return;
    int left = (ny-1)*nx+i, right = ny*nx-1-i;
    double l = v[left], r = v[right];
    v[left] = MUL(0.5, SUB(l, r));
    if (left != right) v[right] = MUL(0.5, SUB(r, l));
}
"""


@lru_cache(maxsize=None)
def _functions(device_id):
    import cupy as cp
    mod = cp.RawModule(code=_SOURCE, options=("--fmad=false", "--prec-div=true", "--ftz=false"))
    return tuple(mod.get_function(name) for name in ("surface", "advance_u", "advance_v", "fold_v"))


def barotropic_subcycle(cp, g, eta, u0, v0, du, dv, gu, gv, q, um, vm, count, dt, bebt, gravity):
    """Return updated transports and their time sums, or None for nonnative layouts."""
    shape = eta.shape
    arrays = (eta, u0, v0, du, dv, gu, gv, q, g["area"], g["dyu"], g["dxv"], g["dxu"], g["dyv"])
    masks = (g["wet"], um, vm)
    if (len(shape) != 2 or eta.size > np.iinfo(np.int32).max or
            any(a.shape != shape or a.dtype != cp.float64 for a in arrays) or
            any(a.shape != shape or a.dtype != cp.bool_ for a in masks)):
        return None
    ny, nx = shape
    eta, u0, v0, du, dv, gu, gv, q, area, dyu, dxv, dxu, dyv = map(cp.ascontiguousarray, arrays)
    wet, um, vm = map(cp.ascontiguousarray, masks)
    u, v, em = u0.copy(), v0.copy(), eta.copy()
    ep = cp.empty_like(em)
    usum, vsum = cp.zeros_like(u), cp.zeros_like(v)
    threads = (256,)
    blocks = ((eta.size + threads[0] - 1) // threads[0],)
    fold_blocks = (((nx + 1) // 2 + threads[0] - 1) // threads[0],)
    size = (np.int32(nx), np.int32(ny))
    dt = np.float64(dt)
    update_surface, update_u, update_v, fold = _functions(cp.cuda.Device().id)
    surface_args = (*size, dt, np.float64(bebt), wet, area, dyu, dxv, u, v, em, ep, usum, vsum)
    u_args = (*size, dt, np.float64(gravity), um, du, dxu, q, gu, ep, v, u)
    v_args = (*size, dt, np.float64(gravity), vm, dv, dyv, q, gv, ep, u, v)
    fold_args = (*size, v)
    for m in range(count):
        update_surface(blocks, threads, surface_args)
        if m % 2 == 0:
            update_u(blocks, threads, u_args)
        update_v(blocks, threads, v_args)
        fold(fold_blocks, threads, fold_args)
        if m % 2 != 0:
            update_u(blocks, threads, u_args)
    return u, v, usum, vsum
