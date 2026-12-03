# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Host copies of card arrays the adjoint keeps for later: in memory, or in files under a spill folder.

The checkpointed window keeps the state between segments, and a radiation call's reverse keeps the
arguments of every RRTMGP launch (22.5 GB a call at T127 L40).  By default those copies live in host
memory.  With ``GPUWM_GLOBAL_AD_SPILL_DIR`` set to a folder, each copy is written to a file there
instead and read back when it is needed, so the process's host memory stays near its base on a
machine with less of it (a 30 GB node cannot hold a T127 radiation call's capture beside the
model).  The files of a store are removed when the store is closed or dropped.  The bytes the card
gets back are the bytes it handed over, either way.
"""
from __future__ import annotations

import os
import tempfile

import cupy as cp
import numpy as np

SPILL_ENV = "GPUWM_GLOBAL_AD_SPILL_DIR"


def spill_dir() -> str | None:
    """The spill folder (``GPUWM_GLOBAL_AD_SPILL_DIR``), or None: copies stay in host memory."""
    d = os.environ.get(SPILL_ENV, "").strip()
    return d or None


class Spilled:
    """A card array's bytes in a file."""

    __slots__ = ("path", "dtype", "shape", "nbytes")

    def __init__(self, path: str, dtype, shape, nbytes: int):
        self.path, self.dtype, self.shape, self.nbytes = path, dtype, shape, nbytes

    def load(self) -> np.ndarray:
        return np.fromfile(self.path, dtype=self.dtype).reshape(self.shape)


class HostStore:
    """Where one set of host copies lives: host memory, or a folder of its own under the spill folder."""

    def __init__(self, tag: str):
        d = spill_dir()
        if d is not None:
            os.makedirs(d, exist_ok=True)
        self._dir = tempfile.TemporaryDirectory(prefix=f"gpuwm-global-ad-{tag}-", dir=d) if d else None
        self._n = 0

    @property
    def spills(self) -> bool:
        return self._dir is not None

    def put(self, x: cp.ndarray):
        """A host copy of ``x``: a NumPy array, or a :class:`Spilled` file."""
        if self._dir is None:
            return cp.asnumpy(x)
        path = os.path.join(self._dir.name, f"{self._n}.bin")
        self._n += 1
        a = cp.asnumpy(x)
        a.tofile(path)
        return Spilled(path, a.dtype, a.shape, int(a.nbytes))

    def close(self) -> None:
        if self._dir is not None:
            self._dir.cleanup()
            self._dir = None


def to_card(h) -> cp.ndarray:
    """The card array a host copy was made from (same bytes)."""
    return cp.asarray(h.load() if isinstance(h, Spilled) else h)


def nbytes(h) -> int:
    return int(h.nbytes)
