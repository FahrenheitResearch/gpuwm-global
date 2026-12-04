"""ArWen Global as an engine of gpuwm's PyTorch front (arwen_global/ad/torch_adapter.py), on a host with no card.

THE BREAKAGES THESE PREVENT.
- A forecast or a plain import loading PyTorch: PyTorch is the front's optional extra, and this package
  never depends on it.  Importing the package or the adapter module must load neither PyTorch nor CuPy.
- The front not finding the engine: the entry point in the group ``gpuwm.ad.torch_engines``.
- The front giving a gradient the package's own door refuses: a loss on cloud water or rain, a window of
  more than one step and a checkpoint schedule the adjoint does not take are refused by name, before any
  card is touched; and the front's refusals drifting from the package door's.
- The T127 case drifting off the differentiated suite.

This module must not spell a CuPy import (tests/conftest.py marks such a module as a device module).
"""
from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import arwen_global

PKG = Path(arwen_global.__file__).resolve().parent
ROOT = PKG.parent.parent


def test_importing_the_adapter_loads_neither_torch_nor_cupy():
    code = ("import sys, arwen_global, arwen_global.ad, arwen_global.ad.torch_adapter as T; "
            "T.output_allowed('sfc_temperature_k'); "
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'cupy')); "
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_entry_point_is_declared():
    pyproject = ROOT / "pyproject.toml"
    if not pyproject.exists():
        pytest.skip("not a source tree")
    eps = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["entry-points"]
    assert eps["gpuwm.ad.torch_engines"] == {"arwen-global": "arwen_global.ad.torch_adapter:adapter"}


def test_outputs_taken_and_refused():
    from arwen_global.ad import torch_adapter as T

    from arwen_global.ad import api

    for f in ("sfc_temperature_k", "sfc_soil_temperature_k", "sfc_soil_water_fraction", "atm_log_surface_pressure",
              "atm_theta", "atm_vorticity", "atm_divergence", "atm_qv"):
        assert T.output_allowed(f)
    for f in ("atm_qc", "atm_qr"):
        assert not T.output_allowed(f)
    assert tuple(T.OUTPUTS_REFUSED) == tuple(api.REFUSED_COTANGENTS)
    msg = T.OUTPUTS_REFUSED_WHY.format(field="atm_qc")
    assert "docs/adjoint.md" in msg and "atm_qc" in msg
    assert T.steps_refused_why(2).startswith("steps = 2: ") and api.WHOLE_MODEL_GRADIENT_REFUSED in T.steps_refused_why(2)


def test_cases_name_shipped_configs_in_the_suite():
    from arwen_global.ad import _state as S
    from arwen_global.ad import torch_adapter as T
    from arwen_global.config import load_config

    for name, (conf, spinup) in T.CASES.items():
        assert spinup >= 1   # an unstepped start is refused by the adjoint
        cfg = load_config(T.config_path(conf))
        S.check_supported(cfg)
        assert cfg.truncation == {"t42": 42, "t127": 127}[name]
        assert len(cfg.a_half_pa) - 1 == 40


def _front():
    return pytest.importorskip("gpuwm.ad.torch.registry", reason="gpuwm's PyTorch front (gpuwm.ad.torch) is not installed")


def test_the_front_table_resolves_the_engine():
    reg = _front()
    from importlib.metadata import entry_points

    if "arwen-global" not in {ep.name for ep in entry_points(group=reg.ENTRY_POINT_GROUP)}:
        pytest.skip("this gpuwm-global is not installed with its entry points")
    code = ("import sys; from gpuwm.ad.torch.registry import get; ad = get('arwen-global'); "
            "assert ad.name == 'arwen-global' and ad.cases == ('t42', 't127') and ad.precision == 'float32'; "
            "assert 'atm_theta' in ad.fields and 'sfc_temperature_k' in ad.fields; "
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'cupy')); "
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_refusals_before_any_card():
    _front()
    from arwen_global.ad import torch_adapter as T

    ad = T.adapter()
    with pytest.raises(T.Unsupported, match="slots=3: the ArWen Global adjoint checkpoints"):
        ad.gradient(None, None, 1, {}, 3)
    with pytest.raises(T.Unsupported, match="steps = 2: the whole-model gradient is refused"):
        ad.gradient(None, None, 2, {}, None)
    with pytest.raises(T.Unsupported, match=r"window\(model, cfg\)"):
        ad.check(None, object())
