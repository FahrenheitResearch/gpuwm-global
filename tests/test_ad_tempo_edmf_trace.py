"""The tempo_edmf suite's Noah-MP trace sees every kernel the engine launches.

The Noah-MP derivative is recorded by running the engine's own ``noahmp_lsm_step`` with its kernel loaders
hooked. The engine keeps the handles it launches in module-level dicts (``noahmp_slab_libm._KERNEL_CACHE``
holds the expf / powf / tanhf kernels). A handle cached before the trace -- every engine step in the process
caches them -- skipped the hooks: its launch ran untraced and its derivative was dropped silently. The skin
temperature is ``powf(.., 0.25)`` of the tile-averaged emission, so on a real T127 start the land skin had
no derivative at all, and the one-step theta gradient (whose response is mostly skin) was off by a steady
factor of about -18 against finite differences.

The card test is that op alone, at a column of real skin-temperature magnitudes: the kernel is cached
first, as an engine step leaves it, then traced; the reverse must agree with finite differences of the
engine's own kernel. The CPU test checks the hook empties every such cache while it runs and puts the
engine's back afterwards.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def test_the_trace_empties_the_engines_kernel_caches_and_restores_them():
    libm = pytest.importorskip("gpuwm.core.noahmp_slab_libm")
    from arwen_global.ad.ops import noahmp_bridge as nb

    held = object()
    libm._KERNEL_CACHE[("sentinel", "nmp_slab_powf")] = held
    before = libm._KERNEL_CACHE
    try:
        bridge = nb.NoahmpTapeBridge()
        with nb._hook_noahmp_slab_and_kernels(bridge):
            assert libm._KERNEL_CACHE is not before
            assert libm._KERNEL_CACHE == {}
        assert libm._KERNEL_CACHE is before
        assert libm._KERNEL_CACHE[("sentinel", "nmp_slab_powf")] is held
    finally:
        before.pop(("sentinel", "nmp_slab_powf"), None)
    names = [a for a, v in vars(libm).items() if isinstance(v, dict) and nb.KERNEL_CACHE_NAME.match(a)]
    assert "_KERNEL_CACHE" in names and "_ROOT_FRACTION_KERNELS" in names


@pytest.mark.gpu
def test_a_slab_kernel_cached_before_the_trace_is_differentiated():
    libm = pytest.importorskip("gpuwm.core.noahmp_slab_libm")
    from arwen_global.ad.ops import noahmp_bridge as nb

    # skin-temperature magnitudes: (emitted longwave / (emissivity sigma)) is about T^4
    t = np.linspace(210.0, 330.0, 4096, dtype=np.float32)
    base = cp.asarray(t.astype(np.float64) ** 4, dtype=cp.float32)
    libm.slab_powf(base, np.float32(0.25))  # an engine step caches the handle first

    bridge = nb.NoahmpTapeBridge()
    bridge.active = True
    buf = base.copy()
    bridge.pin(buf)
    try:
        with nb._hook_noahmp_slab_and_kernels(bridge), nb._trace_cupy_glue(bridge):
            y = libm.slab_powf(buf.view(nb.TracedArray), np.float32(0.25))
    finally:
        bridge.active = False
    w = cp.asarray(np.random.default_rng(7).standard_normal(base.size))
    bridge.add_grad(nb._raw(y), w)
    bridge.reverse_all()
    g = bridge.take_and_zero_grad(buf)
    assert g is not None, "the traced powf launch recorded no reverse"

    h = base * np.float32(1e-3)
    fd = (libm.slab_powf(base + h, np.float32(0.25)).astype(cp.float64)
          - libm.slab_powf(base - h, np.float32(0.25)).astype(cp.float64)) / (2.0 * h.astype(cp.float64))
    ad = float(cp.sum(g * h.astype(cp.float64)))
    fdd = float(cp.sum(w * fd * h.astype(cp.float64)))
    assert abs(fdd / ad - 1.0) < 1e-3, (fdd, ad)
    bridge.close()


def test_the_convection_derivatives_take_the_engines_workspace_layout():
    """SAS's and NSCV's derivative kernels are built from the engine's sources, so their workspace must be
    sized from the engine: gpuwm 3.0.8 added the convective cloud slots (SAS 54 -> 56, NSCV 22 -> 23) and
    buffers sized from the old counts let every tile's last lanes write past their workspace (NaN
    gradients, then an illegal address, on the first reverse through them). The NSCV transcription also
    leaves out the engine's output-only convective cloud block, whose pointers its column does not have."""
    import re

    pytest.importorskip("gpuwm.core.shcu_nscv")
    from gpuwm.core import kernels as gwk

    from arwen_global.ad.ops import sas_nscv_ad as conv

    nscv_src = gwk.module_source("shcu_nscv")
    sas_src = gwk.module_source("gfs_sas")
    assert conv.nscv_slots() == int(re.search(r"#define NSCV_SLOTS (\d+)", nscv_src).group(1))
    enum = sas_src[sas_src.index("enum"):]
    enum = enum[:enum.index("S_COUNT")]
    assert conv.sas_slots() == len(re.findall(r"\bS_[A-Z0-9_]+", enum))
    built = re.sub(r"/\*.*?\*/|//[^\n]*", "", conv._build_shcu_nscv_source(), flags=re.S)
    assert "cnvw_out" not in built and "cnvc_out" not in built
