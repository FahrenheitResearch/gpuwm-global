# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""A coupled-ocean run's books, from its own receipt.

Usage: python tools/arwen_global_coupled_ocean_books.py RUN_DIR

Prints, as JSON, what [ocean] mode = "coupled_ocean" kept in the run receipt (surface_update):
the number of coupling windows, the gpuwm-ocean version and interface, the case hashes, the worst
interface closure both ways (heat, freshwater, salt), the range over windows of the atmosphere's
open-water heat and freshwater against the ocean's, the ocean's heat closure, the runoff, and the
first and last window in full.  Nothing is recomputed: every number is the run's own.
"""
import glob
import json
import os
import sys

d = sys.argv[1]
rec = None
for p in sorted(glob.glob(f"{d}/*.json")):
    try:
        j = json.load(open(p))
    except Exception:
        continue
    if isinstance(j, dict) and isinstance(j.get("surface_update"), dict) and "books" in j["surface_update"]:
        rec, path = j, p
if rec is None:
    print(json.dumps({"run": d, "error": "no receipt with books"})); sys.exit(1)
su = rec["surface_update"]; b = su["books"]
def mx(k): return max((max(x[k].values()) if isinstance(x[k], dict) else x[k]) for x in b)
out = {"run": d, "receipt": os.path.basename(path), "couplings": len(b),
       "ocean_package": su.get("ocean_package"), "ocean_interface": su.get("ocean_interface"),
       "grid_sha256": su.get("ocean_grid_sha256"), "start_sha256": su.get("ocean_start_sha256"),
       "ocean_grid": su.get("ocean_config", {}).get("grid"), "dt_ocn_s": su.get("dt_ocn_s"),
       "max_interface_air_to_ocean_rel": mx("interface_air_to_ocean_rel"),
       "max_interface_ocean_to_air_rel": mx("interface_ocean_to_air_rel"),
       "open_water_heat_mismatch_rel": [min(x["open_water_heat_mismatch_rel"] for x in b), max(x["open_water_heat_mismatch_rel"] for x in b)],
       "open_water_fw_mismatch_rel": [min(x["open_water_fw_mismatch_rel"] for x in b), max(x["open_water_fw_mismatch_rel"] for x in b)],
       "ocean_heat_closure_rel": [min(x["ocean_heat_closure_rel"] for x in b), max(x["ocean_heat_closure_rel"] for x in b)],
       "runoff_kg_total": sum(x["runoff_kg"] for x in b),
       "runoff_on_ice_covered_kg_total": sum(x["runoff_on_ice_covered_columns_kg"] for x in b),
       "rivers": su.get("rivers", "routed"),
       "all_finite": all(x["finite"] for x in b), "stats": su.get("stats"),
       "first_book": b[0], "last_book": b[-1]}
if any("rivers_kg" in x for x in b):  # coupled_ocean_rivers = "table"
    out.update({
        "rivers_kg_total": sum(x["rivers_kg"] for x in b),
        "rivers_heat_j_total": sum(x["rivers_heat_j"] for x in b),
        "land_outflow_not_routed_kg_total": sum(x["land_outflow_not_routed_kg"] for x in b),
        "ocean_volume_change_m3_total": sum(x["ocean_volume_change_m3"] for x in b),
        "ocean_volume_in_m3_total": sum(x["ocean_volume_in_m3"] for x in b),
        "ocean_volume_residual_m3": [min(x["ocean_volume_residual_m3"] for x in b), max(x["ocean_volume_residual_m3"] for x in b)],
        "ocean_heat_closure_with_rivers_rel": [min(x["ocean_heat_closure_with_rivers_rel"] for x in b),
                                               max(x["ocean_heat_closure_with_rivers_rel"] for x in b)],
    })
for k in ("wall_seconds", "wall_s", "elapsed_s", "timing"):
    if k in rec: out[k] = rec[k]
print(json.dumps(out, indent=1, default=str))
