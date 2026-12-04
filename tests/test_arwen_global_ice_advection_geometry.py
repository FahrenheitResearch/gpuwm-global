"""The sea ice's shared advection geometry moves every field to the bytes of the per-field form.

The velocity- and grid-only terms of the ice's flux-limited transport (face fluxes, upwind areas,
Courant numbers, the sub-step count and the CFL read) are computed once per step and shared by
the five transported fields.  ``_per_field_advect`` below is the per-field form:
each field recomputes them, with the sub-step count the package uses.  Both are run on the same tripolar grid, velocities and fields; the
result must be the same bytes, field by field, on the CPU and on a card.
"""
from __future__ import annotations

import math

import numpy as np

from arwen_global.ocean_dyn.sea_ice_mevp import SeaIceMEVP, SeaIceMEVPParams
from arwen_global.ocean_dyn.tripolar import idealized_tripolar, project_v_fold


def _per_field_advect(ice, q, u_ice, v_ice, dt):
    xp, g = ice.xp, ice.g
    wet = g["wet"]
    um = g["umask"][0]
    vm = g["vmask"][0]
    area = g["area"]
    Tx = xp.where(um, u_ice * g["dyu"], 0.0)
    Ty = xp.where(vm, v_ice * g["dxv"], 0.0)
    if ice.tripolar:
        Ty = project_v_fold(Ty, xp)
    # The sub-step count reads every face's outgoing transport (east, west, north, south), as the
    # package has since 0.5.1: with |Tx| + |Ty| at the east and north faces alone, a cell draining
    # through all four faces went negative.
    outflow = (xp.maximum(Tx, 0.0) + xp.maximum(-ice._wx(Tx), 0.0)
               + xp.maximum(Ty, 0.0) + xp.maximum(-ice._sj(Ty), 0.0))
    cfl = float(xp.max(xp.where(wet, outflow * dt / xp.maximum(area, 1.0), 0.0)))
    nsub = max(1, int(math.ceil(cfl / 0.45)))
    dts = dt / nsub
    ex, wx, nj, sj, nj2 = ice._ex, ice._wx, ice._nj_t, ice._sj, ice._nj2_t
    um_w, um_e = wx(um), ex(um)
    vm_s, vm_n = sj(vm), ice._nj_v_scalar(vm)
    out = q.copy()
    for _ in range(nsub):
        pos_x = Tx >= 0.0
        qR = ex(out)
        up = xp.where(pos_x, out, qR)
        dn = xp.where(pos_x, qR, out)
        uu = xp.where(pos_x, xp.where(um_w, wx(out), out), xp.where(um_e, ex(qR), qR))
        dd = dn - up
        nz = xp.abs(dd) > 0.0
        r = (up - uu) / xp.where(nz, dd, 1.0)
        a_up = xp.where(pos_x, area, ex(area))
        c = xp.minimum(xp.abs(Tx) * dts / xp.maximum(a_up, 1.0), 1.0)
        face_x = up + 0.5 * (1.0 - c) * xp.where(nz, ice._mc(r, xp), 0.0) * dd
        fx = xp.where(um, Tx * face_x, 0.0)
        pos_y = Ty >= 0.0
        qN = nj(out)
        up = xp.where(pos_y, out, qN)
        dn = xp.where(pos_y, qN, out)
        uu = xp.where(pos_y, xp.where(vm_s, sj(out), out), xp.where(vm_n, nj2(out), qN))
        dd = dn - up
        nz = xp.abs(dd) > 0.0
        r = (up - uu) / xp.where(nz, dd, 1.0)
        a_up = xp.where(pos_y, area, nj(area))
        c = xp.minimum(xp.abs(Ty) * dts / xp.maximum(a_up, 1.0), 1.0)
        face_y = up + 0.5 * (1.0 - c) * xp.where(nz, ice._mc(r, xp), 0.0) * dd
        fy = xp.where(vm, Ty * face_y, 0.0)
        if ice.tripolar:
            fy = project_v_fold(fy, xp)
        out = xp.where(wet, out - (dts / area) * (fx - wx(fx) + fy - sj(fy)), 0.0)
    return out


def _case(xp):
    g = idealized_tripolar(nx=48, ny_south=4, ny_merc=12, ny_bipolar=10, nz=4, depth_m=1000.0)
    ice = SeaIceMEVP(g, SeaIceMEVPParams(dt=3600.0, use_cuda_kernel=False), xp=xp)
    rng = np.random.default_rng(11)
    shape = (g.ny, g.nx)
    wet = np.asarray(g.wet, bool)
    # Fast enough that the transport sub-steps (CFL well past 0.45 on the smallest cells).
    u = xp.asarray(np.where(wet, rng.normal(0.0, 3.0, shape), 0.0))
    v = xp.asarray(np.where(wet, rng.normal(0.0, 3.0, shape), 0.0))
    fields = {
        "a_cat": rng.uniform(0.0, 0.2, (5,) + shape),
        "v_cat": rng.uniform(0.0, 0.8, (5,) + shape),
        "vs_cat": rng.uniform(0.0, 0.1, (5,) + shape),
        "e_ice": -rng.uniform(1e7, 3e8, (5, 4) + shape),
        "e_snow": -rng.uniform(0.0, 3e7, (5, 1) + shape),
    }
    fields = {k: xp.asarray(np.where(wet, f, 0.0)) for k, f in fields.items()}
    return g, ice, u, v, fields


def _check(xp):
    g, ice, u, v, fields = _case(xp)
    area = xp.asarray(g.area)
    # One transport step, and (the coarse test grid's cells are ~800 km) a step long enough to
    # sub-step several times.
    substeps = []
    for dt in (3600.0, 2.5e5):
        geometry = ice._advection_geometry(u, v, dt)
        substeps.append(geometry[0])
        _check_dt(xp, ice, u, v, fields, area, dt, geometry)
    assert substeps[0] == 1 and substeps[1] > 1, substeps


def _check_dt(xp, ice, u, v, fields, area, dt, geometry):
    for name, q in fields.items():
        ref = _per_field_advect(ice, q, u, v, dt)
        shared = ice._advect_2d(q, u, v, dt, geometry=geometry)
        alone = ice._advect_2d(q, u, v, dt)
        ref_h, shared_h, alone_h = (np.ascontiguousarray(a.get() if xp is not np else a)
                                    for a in (ref, shared, alone))
        assert ref_h.tobytes() == shared_h.tobytes(), name
        assert ref_h.tobytes() == alone_h.tobytes(), name
        before = float(xp.sum(area * q))
        after = float(xp.sum(area * shared))
        assert abs(after - before) <= 1e-13 * max(abs(before), 1.0), name


def test_shared_ice_advection_geometry_same_bytes_cpu():
    _check(np)
