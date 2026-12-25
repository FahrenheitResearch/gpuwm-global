"""The IFS open-data rows read every publication of the 0.25 degree oper feed they can, and name the ones they cannot.

THE BREAKAGE THIS PREVENTS.  The row declared the 14 pressure levels the feed
carries from 2026-05-13 (10 to 1000 hPa) and nothing else, so every analysis
the feed published before then refused with "air_temperature vertical coverage
mismatch; missing=[1000.0]" (Pa).  The level lists below are read from the
feed's own index files (``*-0h-oper-fc.index``).  Before 2024-12-03 00Z the
object carries no orography, and before 2024-11-12 12Z it writes its soil as
depth-layer records of WMO and ECMWF local parameters; the score door's
analysis row has a composition that derives the terrain those files lack and
reads that soil spelling, so it decodes them.  Before 2024-03-18 12Z the soil
is incomplete and the score door names those instants instead of fetching
110 MB that cannot decode.  A level every publication carries, missing from a
file, still refuses by name.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from arwen_global.analysis_initial import resolve_analysis_mapping
from arwen_global.forecast_scorecard import REFERENCE_FAMILIES, gather_references
from arwen_global.mapped_source_compat import composition_beside, decode_through_engine, load_mapping

mapped_source = pytest.importorskip("gpuwm.mapped_source")

NY, NX = 3, 4

#: Pressure levels (hPa) of the oper 0 h object, every pressure-level
#: parameter alike, read from each file's ECMWF index.
PUBLISHED_HPA = {
    "2024-12-03T00": (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000),
    "2026-05-12T00": (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000),
    "2026-05-13T00": (10, 50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000),
    "2026-12-19T00": (10, 50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000),
}


def _mapping() -> dict:
    return load_mapping(resolve_analysis_mapping("ecmwf-open-data-global-forecast"))


def _stacked(mapping: dict) -> list[str]:
    return [name for name, field in mapping["fields"].items()
            if field.get("derivation") is None and "vertical" in field["source_axes"]]


def _record(index: int, selector: dict, level_pa: float, cycle: datetime):
    known = {
        "source": Path("/staged/open-data.grib2"), "index": index,
        "reference_time": cycle, "valid_time": cycle, "member": None,
        "parameter": int(selector["parameter"]), "level_type": int(selector["level_type"]),
        "level_value": float(level_pa), "table_version": None, "center": None, "subcenter": None,
        "master_table_version": None, "local_table_version": None,
        "discipline": int(selector["discipline"]), "category": int(selector["category"]),
        "second_level_type": None, "second_level_value": None, "process_identity": None,
        "time_semantics": (0,), "values": np.full((NY, NX), float(level_pa)),
        "latitude": np.linspace(40.0, 38.0, NY), "longitude": np.linspace(-100.0, -97.0, NX),
        "grid_fingerprint": "grid",
    }
    names = {field.name for field in dataclasses.fields(mapped_source._GribRecord)}
    return mapped_source._GribRecord(**{key: value for key, value in known.items() if key in names})


def _decode(mapping: dict, levels_hpa, stamp: str):
    cycle = datetime.strptime(stamp, "%Y-%m-%dT%H")
    records = []
    for name in _stacked(mapping):
        selector = mapping["fields"][name]["selectors"][0]
        for level in levels_hpa:
            records.append(_record(len(records), selector, level * 100.0, cycle))
    return mapped_source._assemble_grib(mapping, records)


@pytest.mark.parametrize("stamp", sorted(PUBLISHED_HPA))
def test_each_publication_decodes_on_the_levels_its_file_carries(stamp):
    mapping = _mapping()
    assert {"geopotential_height", "air_temperature", "specific_humidity",
            "eastward_wind", "northward_wind"} <= set(_stacked(mapping))
    levels_pa = tuple(sorted(level * 100.0 for level in PUBLISHED_HPA[stamp]))
    collection = _decode(mapping, PUBLISHED_HPA[stamp], stamp)
    assert tuple(collection.vertical_values) == levels_pa
    temperature = next(value for value in collection.direct.values()
                       if value.name == "air_temperature")
    assert temperature.values.shape == (len(levels_pa), NY, NX)
    assert temperature.values[0, 0, 0] == levels_pa[0]
    assert temperature.values[-1, 0, 0] == 100000.0


def test_a_level_every_publication_carries_still_refuses_by_name():
    mapping = _mapping()
    gappy = tuple(level for level in PUBLISHED_HPA["2026-05-12T00"] if level != 500)
    with pytest.raises(ValueError, match=r"vertical coverage mismatch; missing=\[[^]]*50000\.0"):
        _decode(mapping, gappy, "2026-05-12T00")


def test_an_instant_the_row_cannot_read_is_named_and_not_fetched(tmp_path):
    asked = []

    def fetch(family, valid, root):
        asked.append(valid)
        return tmp_path / "analysis.grib2"

    by_family: dict = {}
    early = datetime(2024, 3, 18, 0, tzinfo=timezone.utc)
    late = datetime(2024, 3, 18, 12, tzinfo=timezone.utc)
    failures = gather_references(by_family, ("ifs",), [early, late], tmp_path,
                                 progress=lambda *_: None, fetch=fetch)
    assert asked == [late]
    assert list(by_family["ifs"]) == ["2024-03-18T12:00:00Z"]
    assert failures == [{"family": "ifs", "valid_time": "2024-03-18T00:00:00Z",
                         "reason": REFERENCE_FAMILIES["ifs"].unreadable_before}]
    assert "all eight soil records only from 2024-03-18 12Z" in failures[0]["reason"]


# ----------------------------------------------- the score door's analysis row

ANALYSIS_ROW = "rw-wps-ecmwf-open-data-global-analysis-grib2.mapping.json"
FORECAST_ROW = "rw-wps-ecmwf-open-data-global-forecast-grib2.mapping.json"


def _document(name: str) -> dict:
    return json.loads(resolve_analysis_mapping(name).read_text(encoding="utf-8"))


def test_the_score_door_reads_the_analysis_row_this_package_writes():
    from arwen_global.analysis_initial import PACKAGE_OWN_MAPPINGS_DIR, resolve_analysis_mapping_row

    assert REFERENCE_FAMILIES["ifs"].mapping == ANALYSIS_ROW
    row = resolve_analysis_mapping_row(ANALYSIS_ROW)
    assert row.origin == "package"
    assert row.path.parent == PACKAGE_OWN_MAPPINGS_DIR
    composition, provenance = composition_beside(row.path)
    assert composition.is_file() and provenance.is_file()
    assert composition_beside(resolve_analysis_mapping(FORECAST_ROW)) is None


def test_the_analysis_row_is_the_forecast_row_with_the_engine_rows_terrain_rule_and_soil_spellings():
    """One row, two documents: the analysis row may differ from the forecast
    row only where its composition needs it to, and what it adds is the
    engine's oper row's own statement, so the two cannot drift apart."""

    analysis, forecast = _document(ANALYSIS_ROW), _document(FORECAST_ROW)
    assert analysis["coordinates"] == forecast["coordinates"]
    assert analysis["target"] == forecast["target"]
    assert set(analysis["fields"]) == set(forecast["fields"])
    for name, field in forecast["fields"].items():
        if name != "terrain_height":
            assert analysis["fields"][name] == field, name
    terrain = dict(analysis["fields"]["terrain_height"])
    when_absent = terrain.pop("when_absent")
    published = dict(forecast["fields"]["terrain_height"])
    # The forecast row reads one step file with the step-0 orography appended
    # and binds it to the cycle; a composition broadcasts its terrain
    # supplement itself and refuses a row whose only decoded field is bound.
    assert published.pop("time_binding") == "cycle_invariant"
    assert terrain == published
    assert when_absent["operation"] == "height_at_surface_pressure"
    oper_path = resolve_analysis_mapping("rw-wps-ecmwf-open-data-oper-grib2.mapping.json")
    oper = json.loads(oper_path.read_text(encoding="utf-8"))
    assert when_absent == oper["fields"]["terrain_height"]["when_absent"]
    soil = [alias for alias in oper["record_aliases"]
            if alias["reads_as"].get("level_type") == 151]
    assert analysis["record_aliases"] == soil
    assert len(soil) == 8


def test_the_composition_validates_against_its_row_on_the_installed_engine():
    composition_module = pytest.importorskip("gpuwm.mapped_composition")
    mapping = resolve_analysis_mapping(ANALYSIS_ROW)
    composition, _provenance = composition_beside(mapping)
    contract = composition_module.load_composition(composition, mapping)
    assert set(contract["supplements"]) == {"terrain_height"}
    assert contract["soil_layers"]["selector_depth_binding"]["level_type"] == 151


def test_the_door_decodes_a_composed_row_through_an_authored_manifest(tmp_path, monkeypatch):
    """The door hands the files to the primary role and to the in-band
    terrain role, the provenance beside the row to its role, and an input
    manifest the engine's own author wrote; the receipt says how the terrain
    was supplied and how many records were read through an older spelling."""

    composition_module = pytest.importorskip("gpuwm.mapped_composition")
    authoring = pytest.importorskip("gpuwm.mapped_authoring")
    mapping = resolve_analysis_mapping(ANALYSIS_ROW)
    composition, provenance = composition_beside(mapping)
    grib = tmp_path / "20240521120000-0h-oper-fc.grib2"
    grib.write_bytes(b"GRIB")
    seen = {}

    def author(output, **keywords):
        seen["author"] = keywords
        Path(output).write_text("{}", encoding="utf-8")
        return {}

    def compose(composition_path, mapping_path, primary, supplements, provenances, **keywords):
        seen["compose"] = (composition_path, mapping_path, list(primary), supplements, provenances, keywords)
        return SimpleNamespace(
            frames=iter(["frame"]), composition_sha256="c" * 64,
            record_aliases={"soil_temperature": 4, "volumetric_soil_moisture": 4},
            alignment_receipt={"derived": {"operation": "height_at_surface_pressure"}})

    monkeypatch.setattr(authoring, "author_input_manifest", author)
    monkeypatch.setattr(composition_module, "decode_composed_source", compose)
    decoded = decode_through_engine(mapping, [grib])
    assert decoded.frames == ("frame",)
    composition_path, mapping_path, primary, supplements, provenances, keywords = seen["compose"]
    assert (Path(composition_path), Path(mapping_path), primary) == (composition, mapping, [grib])
    assert supplements == {"ecmwf_open_data_in_band_surface": [grib]}
    assert provenances == {"ecmwf_open_data_in_band_surface_provenance": provenance}
    assert seen["author"]["supplement_files"] == supplements
    assert len(keywords["input_manifest_sha256"]) == 64
    assert decoded.receipt["composition"] == str(composition)
    assert decoded.receipt["terrain"] == "derived where the files carry none"
    assert decoded.receipt["record_aliases"] == {"soil_temperature": 4, "volumetric_soil_moisture": 4}


def test_a_supplement_from_another_product_is_refused_by_the_door(tmp_path):
    pytest.importorskip("gpuwm.mapped_composition")
    mapping = tmp_path / "x.mapping.json"
    mapping.write_bytes(resolve_analysis_mapping(ANALYSIS_ROW).read_bytes())
    contract = json.loads(composition_beside(resolve_analysis_mapping(ANALYSIS_ROW))[0].read_text())
    contract["supplements"]["terrain_height"]["data_role"] = "static_terrain_product"
    (tmp_path / "x.composition.json").write_text(json.dumps(contract), encoding="utf-8")
    grib = tmp_path / "a.grib2"
    grib.write_bytes(b"GRIB")
    with pytest.raises(ValueError, match="not in band"):
        decode_through_engine(mapping, [grib])
