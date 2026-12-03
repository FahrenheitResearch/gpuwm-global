"""The tempo_edmf derivative hands Noah-MP's rain split the total's derivative.

Noah-MP reads the convective, shallow and non-convective rain only through their sum. The native runtime splits
the land's accumulated rain as convective = clip(deep, 0, rain), shallow = clip(shallow, 0, rain - convective),
non-convective = max(rain - convective - shallow, 0). Where the rain is all convective the remainder is exactly 0,
and the clip's and the maximum's tie rules gave the total's derivative to the shallow rain and none to the total
(a T42 start: Noah-MP's land skin and sensible heat against the total 1/90 and 1/300 of their finite differences).
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def test_the_rain_split_keeps_the_engines_words_and_the_totals_derivative():
    cp = pytest.importorskip("cupy")
    from arwen_global.ad.autograd import RecordingTape
    from arwen_global.ad.ops import tempo_edmf_step_ad as te

    # columns: all convective (deep + shallow = rain), mixed, all non-convective, no rain, shallow over the total
    rain = np.array([3.0, 5.0, 2.0, 0.0, 1.0], dtype=np.float32)
    deep = np.array([1.0, 1.0, 0.0, 0.0, 0.5], dtype=np.float32)
    shal = np.array([2.0, 1.5, 0.0, 0.0, 0.75], dtype=np.float32)
    tape = RecordingTape(grad_fp64=True)
    r, d, s = (tape.var(cp.asarray(a), requires_grad=True, name=n) for a, n in ((rain, "r"), (deep, "d"), (shal, "s")))
    conv, shv, ncv = te._land_rain_split(r, d, s)
    # the engine's words
    e_conv = cp.clip(cp.asarray(deep), np.float32(0), cp.asarray(rain))
    e_shv = cp.clip(cp.asarray(shal), np.float32(0), cp.asarray(rain) - e_conv)
    e_ncv = cp.maximum(cp.asarray(rain) - e_conv - e_shv, np.float32(0))
    for got, want in ((conv, e_conv), (shv, e_shv), (ncv, e_ncv)):
        assert cp.array_equal(got.val.view(cp.uint32), want.view(cp.uint32))
    total = conv + shv + ncv
    tape.backward([total], [cp.ones(5, dtype=cp.float32)])
    assert cp.allclose(r.zero_grad(), 1.0)          # the total follows the land's rain, all convective included
    assert cp.allclose(d.zero_grad()[:4], 0.0) and cp.allclose(s.zero_grad()[:4], 0.0)
