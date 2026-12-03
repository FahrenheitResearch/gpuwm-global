"""The New Tiedtke derivatives' float64 arithmetic is pinned as the forward's float32 arithmetic is.

THE BREAKAGE THIS PREVENTS.  The forward kernel (core/kernels/ntiedtke.cu) writes every add, multiply and
divide as __fadd_rn/__fmul_rn/__fdiv_rn, which the compiler never fuses.  The derivative's float64
instantiation once mapped them to plain ``a + b`` and ``a * b``, which NVRTC fuses into multiply-adds,
and differently per card architecture (the float64 adjoint of ``ntiedtke_momentum_profile`` compiles to
10 fused multiply-adds for sm_89 and 18 for sm_120).  Below the last downdraft level the forward cancels
exactly (pmfd(k-1) + pmfdde(k) = 0) and then multiplies by 1/cmfcmin = 1e10; a fused rounding survived
that as a value, so the float64 dot test of that kernel missed by 2.07e-8 (rule 1e-12) on an RTX 4090
and passed on sm_120.  Pinned, the float64 instantiation cancels exactly, as the float32 one does.

No card is needed: this reads the generated sources and the generator.  (No CuPy import is spelt here,
so the CPU tiers run it.)
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

import arwen_global

GEN = Path(arwen_global.__file__).resolve().parent / "ad" / "kernels" / "generated"
GENERATOR = Path(arwen_global.__file__).resolve().parent / "ad" / "ops" / "ntiedtke_ad.py"

PINNED = (
    "static double add(double a, double b) { return __dadd_rn(a, b); }",
    "static double mul(double a, double b) { return __dmul_rn(a, b); }",
    "static double div(double a, double b) { return __ddiv_rn(a, b); }",
    "double nt_add(double a, double b) { return __dadd_rn(a, b); }",
    "double nt_mul(double a, double b) { return __dmul_rn(a, b); }",
    "double nt_div(double a, double b) { return __ddiv_rn(a, b); }",
)
#: a double add, multiply or divide written as a plain operator in a scalar overload
_PLAIN = re.compile(r"(?:static )?double (?:nt_)?(?:add|mul|div)\([^)]*\)\s*\{\s*return [^;_]*[-+*/][^;]*;\s*\}")


def _files():
    files = sorted(GEN.glob("ntiedtke__*.cu"))
    assert files, f"no generated New Tiedtke derivative under {GEN}"
    return files


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.stem)
def test_every_new_tiedtke_derivative_pins_its_float64_arithmetic(path):
    text = path.read_text(encoding="utf-8")
    for line in PINNED:
        assert line in text, f"{path.name}: {line!r} missing"
    plain = [m.group(0) for m in _PLAIN.finditer(text)]
    assert not plain, f"{path.name}: float64 scalar arithmetic written as a fusable operator: {plain}"


def test_the_generator_writes_the_pins():
    text = GENERATOR.read_text(encoding="utf-8")
    for line in PINNED:
        assert line in text, line
