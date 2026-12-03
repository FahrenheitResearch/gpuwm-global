"""Write the config hash and the native options identity of every shipped config.

Run it with the INSTALLED package you want to pin (a released wheel in a
clean environment), never from a checkout:

    python tools/pin_config_hashes.py OUT.json

``tests/data/config_hashes_0_4_0.json`` was written this way from the PyPI
gpuwm-global 0.4.0 wheel; ``tests/test_arwen_global_physics_suites.py``
holds every later tree to it, so a new option that leaks into the identity
of a config that does not use it is caught on a host with no card.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    import arwen_global
    from arwen_global.config import load_config
    from arwen_global.configs_dir import config_root, list_configs

    try:
        from importlib.metadata import version

        release = version("gpuwm-global")
    except Exception:  # noqa: BLE001
        release = "unknown"
    wheel_tree = Path(arwen_global.__file__).resolve().parent
    hashes, options = {}, {}
    for name in list_configs():
        try:
            cfg = load_config(config_root() / f"{name}.toml")
        except Exception as exc:  # noqa: BLE001 - a config that refuses is pinned as refused
            hashes[name] = f"refused: {type(exc).__name__}"
            continue
        hashes[name] = cfg.config_hash
        payload = cfg.config_identity.get("native_adapter_options")
        if payload is not None:
            options[name] = sorted(payload)
    source = hashlib.sha256()
    for path in sorted(wheel_tree.rglob("*.py")):
        source.update(path.relative_to(wheel_tree).as_posix().encode())
        source.update(path.read_bytes())
    out = {
        "_what": ("config_hash and the keys of the native options identity of "
                  "every shipped config, read from an installed gpuwm-global"),
        "gpuwm_global": release,
        "python_sources_sha256": source.hexdigest(),
        "config_hash": hashes,
        "native_options_identity_keys": options,
    }
    Path(argv[0]).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n",
                             encoding="utf-8")
    print(f"{len(hashes)} configs pinned from gpuwm-global {release}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
