import math

import pytest
from shapely.geometry import LineString, Point, Polygon, box

from cityqa.tools import call_tool, register_features
from cityqa.tools.spatial import (area_m2, distance_m, haversine_m, length_m, nearest,
                                  points_in_polygon, project, utm_crs_for, within_buffer)

# Skopje city centre
LON, LAT = 21.4314, 41.9981
D_LAT = 100 / 111_195.0                      # ~100 m north-south
D_LON = 100 / (111_195.0 * math.cos(math.radians(LAT)))  # ~100 m east-west


def square(lon=LON, lat=LAT):
    return box(lon, lat, lon + D_LON, lat + D_LAT)


def test_utm_zones():
    assert utm_crs_for(21.43, 41.99) == 32634   # Skopje
    assert utm_crs_for(21.16, 42.66) == 32634   # Pristina
    assert utm_crs_for(26.25, 50.62) == 32635   # Rivne
    assert utm_crs_for(5.1, 52.1) == 32631
    assert utm_crs_for(-70, -33) == 32719


def test_area_square_skopje():
    a = area_m2(square())
    assert a == pytest.approx(10_000, rel=0.01)


def test_length_and_perimeter():
    assert length_m(LineString([(LON, LAT), (LON + D_LON, LAT)])) == pytest.approx(100, rel=0.01)
    assert length_m(square()) == pytest.approx(400, rel=0.01)


def test_distance_matches_haversine():
    a, b = Point(LON, LAT), Point(LON + 0.01, LAT + 0.01)
    assert distance_m(a, b) == pytest.approx(haversine_m(LON, LAT, LON + 0.01, LAT + 0.01), rel=0.005)
    assert distance_m((LON, LAT), (LON, LAT)) == 0


def test_projected_coordinates_used_as_metres():
    sq = box(500000, 4650000, 500100, 4650100)
    assert area_m2(sq) == pytest.approx(10_000)
    assert distance_m(Point(0, 0), Point(300, 400)) == pytest.approx(500)


def test_rd_new_hint():
    # Amersfoort area in RD New
    poly = box(155000, 463000, 155050, 463020)
    assert area_m2(poly, crs=28992) == pytest.approx(1000)
    assert area_m2(poly, crs="EPSG:28992") == pytest.approx(1000)
    assert length_m(LineString([(155000, 463000), (155030, 463040)]), crs="rd") == pytest.approx(50)


def test_project_roundtrip_area():
    p = project(square(), 4326)
    assert p.bounds[0] > 1000  # metres
    back = project(p, 32634, 4326)
    assert back.bounds[0] == pytest.approx(LON, abs=1e-6)


def _features():
    return [
        {"id": 1, "properties": {"name": "near"}, "geometry": Point(LON + 0.0005, LAT), "locator": "feature id=1"},
        {"id": 2, "properties": {"name": "mid"}, "geometry": Point(LON + 0.005, LAT), "locator": "feature id=2"},
        {"id": 3, "properties": {"name": "far"}, "geometry": Point(LON + 0.05, LAT), "locator": "feature id=3"},
    ]


def test_within_buffer_and_nearest():
    c = Point(LON, LAT)
    hits = within_buffer(_features(), c, 500)
    assert [h["id"] for h in hits] == [1, 2] or [h["id"] for h in hits] == [1]
    # 0.0005 deg lon ~ 41 m, 0.005 ~ 413 m
    assert [h["id"] for h in hits] == [1, 2]
    assert hits[0]["distance_m"] == pytest.approx(41.3, rel=0.02)
    assert hits[0]["locator"] == "feature id=1"
    n = nearest(_features(), c, k=2)
    assert [h["locator"] for h in n] == ["feature id=1", "feature id=2"]
    assert len(within_buffer(_features(), c, 10)) == 0


def test_points_in_polygon():
    poly = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    feats = [{"id": "a", "geometry": Point(5, 5)}, {"id": "b", "geometry": Point(11, 5)},
             {"id": "c", "geometry": Point(10, 10)}]
    res = points_in_polygon(feats, poly)
    assert [r["id"] for r in res] == ["a", "c"]
    assert res[0]["locator"] == "feature id=a"


def test_geojson_inputs_and_tools():
    gj = {"type": "Polygon", "coordinates": [[(LON, LAT), (LON + D_LON, LAT), (LON + D_LON, LAT + D_LAT),
                                               (LON, LAT + D_LAT), (LON, LAT)]]}
    assert area_m2(gj) == pytest.approx(10_000, rel=0.01)
    r = call_tool("area", {"geometry": gj})
    assert r["unit"] == "m2" and r["value"] == pytest.approx(10_000, rel=0.01)
    register_features("pts", _features())
    r = call_tool("count_within", {"features": "pts", "center": [LON, LAT], "radius_m": 500})
    assert r["value"] == 2 and r["locators"] == ["feature id=1", "feature id=2"]
    d = call_tool("distance", {"a": [LON, LAT], "b": [LON, LAT + D_LAT]})
    assert d["value"] == pytest.approx(100, rel=0.01)
    assert call_tool("length", {"geometry": {"type": "LineString", "coordinates": [(LON, LAT), (LON + D_LON, LAT)]}})["value"] == pytest.approx(100, rel=0.01)
