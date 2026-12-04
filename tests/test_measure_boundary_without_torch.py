"""tools/measure_boundary.py on a host without PyTorch (gpuwm's PyTorch front is an optional extra).

THE BREAKAGE THIS PREVENTS: 0.5.1 reaches gpuwm.ad.torch.EngineModel, a lazy attribute that raises an
ImportError when PyTorch is absent; the tool looked it up with hasattr(), which lets that through, so the
measurement the README tells a reader to run stopped with a traceback on every host without PyTorch.
"""
from __future__ import annotations

import importlib.util
import types
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "measure_boundary.py"


def _tool():
    if not TOOL.exists():
        pytest.skip("not a source tree")
    spec = importlib.util.spec_from_file_location("measure_boundary_under_test", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_lazy_attribute_that_needs_torch_is_an_optional_backend_not_a_crash(monkeypatch):
    tool = _tool()
    fake = types.ModuleType("gpuwm_fake_front")

    def __getattr__(name):
        if name == "EngineModel":
            try:
                raise ModuleNotFoundError("No module named 'torch'", name="torch")
            except ModuleNotFoundError as exc:
                raise ImportError("gpuwm.ad.torch needs PyTorch, an optional extra") from exc
        raise AttributeError(name)

    fake.__getattr__ = __getattr__
    monkeypatch.setattr(tool.importlib, "import_module",
                        lambda name: fake if name == "gpuwm_fake_front" else (_ for _ in ()).throw(ImportError(name)))
    rows = tool.resolve({"gpuwm_fake_front": {"EngineModel": ["x.py:1"]}})
    assert [r["verdict"] for r in rows] == ["optional backend absent"]
