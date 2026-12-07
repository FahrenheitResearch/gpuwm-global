# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""The engine files whose derivatives are hand transcriptions, pinned by sha256.

The surface layer, YSU, orographic and non-orographic drag, RRTMGP and semi-Lagrangian derivatives
(``arwen_global.ad.ops``) are written by hand from these files.  If one of them changes, the
transcription no longer matches the kernel the engine runs, so :func:`check` refuses the adjoint,
naming the file, until the transcription is redone and the pin moved.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent

PINS = {
    "core/kernels/sfclay.cu": "eb924522e03db3cb6fa3dee906659d3168cd8f5a288b7517a26848bcb038a8f6",
    "core/kernels/ysu.cu": "4a346e92b6d33aa76833fbef22c3bcee657f18d8f28b8b1e612f931d117e081e",
    "core/kernels/terrain_drag.cu": "bfd7b5d16071faaa03d7e76d5f4ea383a276784ff9cbc602d9910d1d5d9c66c0",
    "core/kernels/rrtmgp_cloud.cu": "015aec6065be8a23bcec1ce5421ae28cfbc74de1d6a7713a75bc1a78d1f7bc08",
    "core/kernels/rrtmgp_gas.cu": "7dd5ac4db690b4cf3825091fd661e40f1e0f51183b4b85c6b10f5de6b756f0c6",
    "core/kernels/rrtmgp_mcica.cu": "25723c613eeac694b11111fbaa033aec637872b048356815d011f3b5a30c5662",
    "core/kernels/rrtmgp_rte.cu": "01da8e87cbd0b8b59f1d96f5366d45bf6d4b66b702ed3a10766f69d87aa19025",
    "core/kernels/rrtmgp_planck_common.cuh": "48f7a09c7a39adcb962e45fee8fb573fccc5f56c82abe33b42331e9286d3443b",
    "core/kernels/rrtmgp_validation.cu": "c3a2554827e7c39db269d0fa1d5ad594d1623d6974be859a1ae3a044d438951f",
    "semilag/kernels.cu": "3acca06498e45a7869f7ea67a5ff56371097b187a302e52219e9ac1c9ecc03b0",
    "physics/nonorographic_gwd.py": "00227184d57a2a54af92388652566fb5cb64af79651b2245dfe5f84213f94987",
    # the frozen-surface column the adjoint re-expresses on its tape (ad/ops/frozen_surface_ad.py)
    "physics/frozen_surface.py": "8d3c61ab530864ed3130bf54b321c0f3a096d6638aabf8975c697943df9216bf",
}


class StaleTranscription(RuntimeError):
    """An engine file changed after its derivative was transcribed."""


def changed() -> dict[str, str]:
    """{file: installed sha256} for every pinned file that no longer matches its pin."""
    out = {}
    for rel, want in PINS.items():
        got = hashlib.sha256((PACKAGE / rel).read_bytes()).hexdigest()
        if got != want:
            out[rel] = got
    return out


def check() -> None:
    bad = changed()
    if bad:
        names = ", ".join(sorted(bad))
        raise StaleTranscription(f"the adjoint's hand-written derivatives were transcribed from other versions of "
                                 f"{names}; the adjoint is refused until they are transcribed again")
