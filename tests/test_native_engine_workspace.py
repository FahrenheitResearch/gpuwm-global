# SPDX-License-Identifier: Apache-2.0
"""The engine schemes' per-card launch workspaces are given back after each call (CPU).

gpuwm 3.0.8's SA-TKE-EDMF and NSCV keep their launch workspace on the card between calls; the tempo_edmf
suite's T255 L40 day on a 16 GB card then stopped out of memory after step 0.  The native runtime drops the
block after each launch (``native_runtime.release_engine_workspace``).
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

from arwen_global.physics import native_runtime
from arwen_global.physics.native_runtime import release_engine_workspace


def test_a_kept_workspace_is_released_and_its_bytes_returned():
    calls = []

    def release():
        calls.append(1)
        return 1_234_567

    assert release_engine_workspace(SimpleNamespace(release_workspace=release)) == 1_234_567
    assert calls == [1]


def test_an_engine_that_keeps_no_workspace_is_left_alone():
    assert release_engine_workspace(SimpleNamespace()) == 0


def test_both_launches_give_their_workspace_back():
    """Each engine launch the suite makes is followed by the release of that module's workspace."""
    source = Path(native_runtime.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    released = {node.args[0].id for node in ast.walk(tree)
                if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "release_engine_workspace"
                and node.args and isinstance(node.args[0], ast.Name)}
    assert {"satmedmf", "shcu_nscv"} <= released, released
