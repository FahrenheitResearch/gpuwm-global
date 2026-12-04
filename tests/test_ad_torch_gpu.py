"""ArWen Global through gpuwm's PyTorch front, on a card: the gradient is the adjoint's, byte for byte.

THE BREAKAGE THIS PREVENTS: the front (or the adapter's real views of the spectral fields) changing the
gradient the package's adjoint gives, or the front's forward not being the window the adjoint records.
Needs PyTorch, CuPy and gpuwm's front (``pip install "gpuwm[gpu-cu13,torch]"``); skipped without them.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

cp = pytest.importorskip("cupy")
torch = pytest.importorskip("torch")
pytest.importorskip("gpuwm.ad.torch.bridge")


def test_xgrad_is_the_adjoints_gradient_byte_for_byte():
    from gpuwm.ad.torch import EngineModel
    from arwen_global.ad import Adjoint
    from arwen_global.ad import _state as S
    from arwen_global.ad import torch_adapter as T

    model = EngineModel.from_case("arwen-global", "t42", outputs=("sfc_temperature_k", "atm_log_surface_pressure"),
                                  steps=1)
    win, base, ad = model.cfg, model._base, model.adapter
    rng = np.random.default_rng(5)
    w = {f: rng.standard_normal(model.shapes[f]) for f in model.outputs}
    x = model.initial(requires_grad=True)
    y = model(x)
    sum((y[f] * torch.as_tensor(w[f], device=model.device)).sum() for f in model.outputs).backward()

    cot = {"sfc_temperature_k": cp.asarray(w["sfc_temperature_k"].astype(np.float32))}
    lnps = w["atm_log_surface_pressure"].astype(np.float32)
    cot["atm_log_surface_pressure"] = cp.asarray((lnps[..., 0] + 1j * lnps[..., 1]).astype(np.complex64))
    out, g, _ = Adjoint(win.model, win.cfg).gradient(S.clone_state(base), 1, cot, dt_s=win.dt_s)
    for f in model.inputs:
        n = g[f]
        n = cp.asnumpy(n.astype(cp.complex128)).view(np.float64).reshape(*n.shape, 2) if cp.iscomplexobj(n) \
            else cp.asnumpy(n.astype(cp.float64))
        assert np.array_equal(x[f].grad.cpu().numpy().view(np.uint8), np.ascontiguousarray(n).view(np.uint8)), f
    o = cp.asnumpy(out["sfc_temperature_k"])
    assert np.array_equal(y["sfc_temperature_k"].detach().cpu().numpy().astype(np.float32).view(np.uint8), o.view(np.uint8))

    m_qc = EngineModel(ad, base, win, inputs=("sfc_temperature_k",), outputs=("atm_qc",), steps=1)
    xt = m_qc.initial(requires_grad=True)
    with pytest.raises(T.Unsupported, match="a loss on atm_qc"):
        m_qc(xt)["atm_qc"].sum().backward()
    m_two = EngineModel(ad, base, win, inputs=("sfc_temperature_k",), outputs=("sfc_temperature_k",), steps=2)
    x2 = m_two.initial(requires_grad=True)
    with pytest.raises(T.Unsupported, match="steps = 2"):
        m_two(x2)["sfc_temperature_k"].sum().backward()
