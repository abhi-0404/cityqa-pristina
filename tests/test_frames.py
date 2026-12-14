"""Structured sources as frames: GeoJSON features become rows with computed metrics."""
from __future__ import annotations

import json

from cityqa.frames import load_frame, sniff_kind
from cityqa.llm import LLM, MockBackend
from cityqa.pipeline import Answerer, Question
from cityqa.retrieval import Store
from cityqa.types import Chunk


def _sq(lon, lat, d):
    return {"type": "Polygon", "coordinates": [[[lon, lat], [lon + d, lat], [lon + d, lat + d], [lon, lat + d], [lon, lat]]]}


def _write(tmp_path):
    p = tmp_path / "SRC_g__parks.geojson"
    feats = [
        {"type": "Feature", "id": "P1", "properties": {"name": "Gradski Park", "type": "park"}, "geometry": _sq(21.40, 42.0, 0.01)},
        {"type": "Feature", "id": "P2", "properties": {"name": "Zena Borec", "type": "park"}, "geometry": _sq(21.43, 41.99, 0.003)},
        {"type": "Feature", "id": "L1", "properties": {"name": "Cycle lane 1", "type": "lane"},
         "geometry": {"type": "LineString", "coordinates": [[21.40, 42.0], [21.41, 42.0]]}},
        {"type": "Feature", "id": "X1", "properties": {"name": "Plot RD", "type": "plot"},
         "geometry": _sq(155000, 463000, 100)},  # projected metres
    ]
    p.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    return p


def test_geojson_frame_metrics(tmp_path):
    p = _write(tmp_path)
    assert sniff_kind(p) == "geojson"
    df = load_frame(p).set_index("feature_id")
    assert 900_000 < df.loc["P1", "area_m2"] < 940_000
    assert 820 < df.loc["L1", "length_m"] < 840          # 0.01 deg of longitude at 42N is about 827 m
    assert df.loc["X1", "area_m2"] == 10_000              # projected square of 100 m
    assert df.loc["P1", "__locator__"] == "feature P1"


def test_largest_park_through_table_route(tmp_path):
    p = _write(tmp_path)
    spec = {"relevant": True, "filters": [{"column": "type", "op": "==", "value": "park"}],
            "agg": {"func": "max", "column": "area_m2"}}
    import json as _j
    llm = LLM(MockBackend(lambda m, s: _j.dumps(spec)))
    st = Store([Chunk("SRC_g", "feature P1", "name: Gradski Park", kind="feature")])
    a = Answerer(st, llm, {"SRC_g": [p]}).answer(Question("Q", "Which park has the largest area?", ["SRC_g"]))
    assert a.route == "table", a.route
    assert a.text.startswith("Gradski Park"), a.text
    assert any(e.locator == "feature P1" for e in a.evidence)
