"""One slot through which a caller may watch the column-suite kernel launches.

THE BREAKAGE THIS PREVENTS.  The adjoint (``arwen_global.ad``) has to see the
arguments the engine's own kernels are launched with, so that it can record
the step the engine really takes.  Without a declared place to watch from, it
would have to rebind module attributes of this package while it runs, which
no test of this package can see.  This slot is that declared place.

The slot is empty (``None``) unless a caller fills it inside
:func:`attached`.  Every loader that consults it returns the very handle it
returned before the slot existed when the slot is empty, so a forecast that
never imports :mod:`arwen_global.ad` takes the same code path and produces
the same bytes.

A filled slot is a callable ``observer(module, func, handle) -> handle``.  It
is asked for every kernel handle the loaders below hand out, and may return a
wrapper that records the launch and then calls ``handle``.  ``module`` names
the translation unit (``"noah"``, ``"morrison"``, ``"rrtmgp_..."``,
``"ntiedtke"``, ``"rrtmgp_cam_ozone"``, ``"rrtmgp_bound_cloud_sizes"``) and
``func`` the kernel symbol.

Consulted by: ``core.kernels.get_kernel``, ``core.kernels.get_kernel_int_defines``,
``core.rrtmgp._cam_ozone_kernel``, ``core.rrtmgp._bound_cloud_sizes_fused`` and
``core.ntiedtke.NtStages.launch``.
"""
from __future__ import annotations

from contextlib import contextmanager

_SLOT = None


def observe(module: str, func: str, handle):
    """Return ``handle``, or the filled slot's replacement for it."""
    observer = _SLOT
    if observer is None:
        return handle
    return observer(module, func, handle)


def current():
    """The observer in the slot, or ``None``."""
    return _SLOT


@contextmanager
def attached(observer):
    """Fill the slot with ``observer`` for the body of a ``with`` block, then restore it."""
    global _SLOT
    if not callable(observer):
        raise TypeError("a launch observer is a callable (module, func, handle) -> handle")
    previous = _SLOT
    _SLOT = observer
    try:
        yield observer
    finally:
        _SLOT = previous
