# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""Command-line doors of the adjoint: ``adjoint-test`` and ``sensitivity``.

Building these parsers imports nothing from the derivative code or CuPy.
"""
from __future__ import annotations

import argparse
import json
import sys

from arwen_global.configs_dir import config_argument

ADJOINT_TEST_HELP = ("check the adjoint on a config: forecast bytes unchanged (G1), kernel dot products (G2), "
                     "finite differences of the engine (G3), repeatability and zero in, zero out (G4)")
SENSITIVITY_HELP = ("gradient of one response (a surface field's mean over a box after N steps) "
                    "with respect to the start state")


def add_adjoint_test_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", required=True, type=config_argument,
                   help="a config path or a shipped experiment name (the suite must be the differentiated one)")
    p.add_argument("--steps", type=int, default=1, help="window length in model steps (default 1)")
    p.add_argument("--spinup", type=int, default=1,
                   help="engine steps run before the window, so the state is model-evolved (default 1; "
                        "a start that has not been through an engine step is refused)")
    p.add_argument("--per-field", action="store_true",
                   help="also run G3 with a direction in each field alone")
    p.add_argument("--no-kernels", action="store_true", help="skip the per-kernel dot tests (G2)")
    p.add_argument("--json", metavar="PATH", default=None, help="write the receipt to PATH")
    p.add_argument("--workdir", default=None, help="keep the clean process's files here (default: a temporary folder)")
    p.add_argument("--compare-stored", action="store_true",
                   help="also run the window with its whole tape kept and compare it with the checkpointed "
                        "window byte for byte (the stored tape grows with the window: about 8 GiB of card a "
                        "step at T127 L40)")
    p.add_argument("--stride", type=int, default=None,
                   help="checkpoint every STRIDE-th segment boundary (3 segments a step; default "
                        "ceil(sqrt(segments)))")
    add_regularisation_arguments(p)


def add_regularisation_arguments(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("experimental derivative-only options (all off by default; the forecast is untouched)")
    g.add_argument("--cloud-fraction", choices=("live", "held"), default="live",
                   help="live (default): the cloud optics are differentiated; held: an approximation with no "
                        "cloud-optics derivative in partial-cloud layers (the sensitivity of radiation to cloud "
                        "fraction omitted)")
    g.add_argument("--pbl-top-width", type=float, default=0.0, metavar="LEVELS",
                   help="damp YSU's derivative within this many levels of the boundary-layer top (0: off)")
    g.add_argument("--convection-trigger-width", type=float, default=0.0, metavar="K",
                   help="taper New Tiedtke's derivative in columns whose heating per half step is below about "
                        "this (0: off)")
    g.add_argument("--freeze-width-k", type=float, default=0.0, metavar="K",
                   help="damp Morrison's tendency derivative within this many kelvin of freezing (0: off)")
    g.add_argument("--microphysics-threshold", type=float, default=0.0, metavar="KG_PER_KG",
                   help="taper Morrison's tendency derivative where total condensate is below about this (0: off)")


def regularisation(args: argparse.Namespace, door: str):
    """The options of ``args`` (arwen_global.ad.options.Regularisation), or None after printing why not."""
    from .options import Regularisation
    try:
        return Regularisation(cloud_fraction=args.cloud_fraction, pbl_top_width=args.pbl_top_width,
                              convection_trigger_width=args.convection_trigger_width,
                              freeze_width_k=args.freeze_width_k, microphysics_threshold=args.microphysics_threshold)
    except ValueError as exc:
        print(f"gpuwm-global {door}: {exc}", file=sys.stderr)
        return None


def add_sensitivity_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", required=True, type=config_argument, help="a config path or a shipped experiment name")
    p.add_argument("--steps", type=int, required=True, help="window length in model steps")
    p.add_argument("--response", required=True,
                   help="FIELD or FIELD:lat0,lat1,lon0,lon1 (degrees); FIELD is sfc_temperature_k, "
                        "sfc_soil_temperature_k (top layer), sfc_soil_water_fraction (top layer) or sfc_water_kg_m2")
    p.add_argument("--spinup", type=int, default=1,
                   help="engine steps run before the window (default 1; a start that has not been through "
                        "an engine step is refused)")
    p.add_argument("--out", required=True, help="write the gradients to this .npz (and a .json beside it)")
    p.add_argument("--precision", choices=("float64", "float32"), default="float64",
                   help="the derivative kernels' precision about the float32 forecast (default float64; "
                        "float32 is about four times faster)")
    add_regularisation_arguments(p)


def _summary_line(rec: dict) -> str:
    v = rec["verdict"]
    g3 = ", ".join(f"{k} {o}" for k, o in v["G3"].items())
    g3l = ", ".join(f"{k} {o}" for k, o in v.get("G3_large_response", {}).items())
    return (f"G1 {'holds' if v['G1'] else 'FAILS'}; G2 {'not run' if v['G2'] is None else ('holds' if v['G2'] else 'FAILS')}; "
            f"G3 (white response) {g3}; G3 (large-scale response) {g3l}; G4 {'holds' if v['G4'] else 'FAILS'}")


def adjoint_test_main(args: argparse.Namespace) -> int:
    from ._state import Unsupported
    reg = regularisation(args, "adjoint-test")
    if reg is None:
        return 2
    try:
        from .api import adjoint_test
        rec = adjoint_test(args.config, args.steps, spinup=args.spinup, per_field=args.per_field,
                           kernels=not args.no_kernels, workdir=args.workdir, receipt=args.json,
                           regularisation=reg, compare_stored=args.compare_stored, stride=args.stride)
    except Unsupported as exc:
        print(f"gpuwm-global adjoint-test: {exc}", file=sys.stderr)
        return 2
    print(f"gpuwm-global adjoint-test: {rec['grid']}, {rec['steps']} step(s) from {rec['config']} "
          f"(spin-up {rec['spinup']}), {rec['seconds']:.0f} s")
    t = rec.get("tape", {})
    if t.get("checkpoint"):
        print(f"  gradient: {t.get('seconds', 0):.0f} s ({t['f_rec_ms'] / 1e3:.0f} s recording, {t['b_ms'] / 1e3:.0f} s "
              f"reverse), {t['segments']} segments, checkpoint every {t['stride']}, card pool peak "
              f"{t['pool_peak_bytes'] / 2**30:.1f} GiB, checkpoints in host memory up to "
              f"{t['checkpoint_host_bytes_max'] / 2**30:.2f} GiB")
    if rec.get("checkpoint"):
        c = rec["checkpoint"]
        print(f"  checkpointed against the stored tape: {'identical, byte for byte' if c['identical'] else 'DIFFERS'} "
              f"(output bytes differing {sum(c['output_bytes_differing'].values())}, gradient bytes differing "
              f"{sum(c['gradient_bytes_differing'].values())})")
    for label, g3 in (("G3", rec["G3"]), ("G3L", rec.get("G3_large_response", {}))):
        for name, r in g3.items():
            if "ratios" not in r:
                print(f"  {label} {name:12s} {r['outcome']:14s} {r['reason']}")
                continue
            ratios = ", ".join("-" if x is None else f"{x:.4f}" for x in r["ratios"])
            sw = r.get("switched_columns")
            sw_text = f"; columns switching branch: {', '.join(str(x) for x in sw)}" if sw and any(sw) else ""
            ref = [x["size"] for x in r.get("refused_sizes") or ()]
            ref_text = f"; sizes the engine refused: {', '.join(f'{x:g}' for x in ref)}" if ref else ""
            print(f"  {label} {name:12s} {r['outcome']:14s} FD/AD by size: {ratios}{sw_text}{ref_text}")
    if rec.get("nonfinite_gradient_words") or rec.get("nonfinite_gradient_words_large_response"):
        print(f"  NON-FINITE gradient words: {rec.get('nonfinite_gradient_words')} "
              f"{rec.get('nonfinite_gradient_words_large_response')}")
    if rec.get("surface_columns"):
        print(f"  surface columns: {rec['surface_columns']}")
    print("  " + _summary_line(rec))
    if rec.get("regularisation_active"):
        print(f"  derivative-only options on (experimental): {rec['regularisation']}; G3 above is reported, "
              "not judged")
        for name, r in rec.get("G2_options", {}).items():
            print(f"  G2 option {name}: relative {r.get('relative')} ({'holds' if r.get('holds') else 'FAILS'})")
    if args.json:
        print(f"  receipt: {args.json}")
    v = rec["verdict"]
    g3_ok = (all(o != "fail" for o in (*v["G3"].values(), *v.get("G3_large_response", {}).values()))
             or not v.get("G3_judged", True))
    ok = (v["G1"] and v["G4"] and v["G2"] is not False and g3_ok and v.get("G2_options") is not False
          and v.get("finite", True) and v.get("checkpoint_equals_stored") is not False)
    return 0 if ok else 1


def sensitivity_main(args: argparse.Namespace) -> int:
    from ._state import Unsupported
    reg = regularisation(args, "sensitivity")
    if reg is None:
        return 2
    try:
        from .api import sensitivity
        res = sensitivity(args.config, args.steps, args.response, spinup=args.spinup, out=args.out,
                          precision=args.precision, regularisation=reg)
    except Unsupported as exc:
        print(f"gpuwm-global sensitivity: {exc}", file=sys.stderr)
        return 2
    res.pop("gradients", None)
    print(json.dumps({k: res[k] for k in ("response", "steps", "response_value", "seconds")}, indent=1))
    print(f"gradients: {args.out}")
    return 0
