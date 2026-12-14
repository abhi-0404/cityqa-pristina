"""Deterministic geometry measurements (area, length, distance, buffers).

Geometries are shapely objects (or GeoJSON dicts, or (lon, lat) tuples). Input
is WGS84 lon/lat by default and is projected to the local UTM zone before
measuring. If coordinates look projected (abs > 180) they are used as metres,
which also covers Dutch RD New (EPSG:28992). A `crs` hint overrides detection.
Features are dicts {"id", "properties", "geometry", "locator"}.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Iterable

from pyproj import CRS, Transformer
from shapely.geometry import Point, shape
from shapely.geometry.base import BaseGeometry
import numpy as np
import shapely

WGS84 = 4326
RD_NEW = 28992  # Dutch Rijksdriehoek (metres)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def as_geom(g: Any) -> BaseGeometry:
    """Accept shapely, GeoJSON geometry/feature dict, feature dict with 'geometry', or (lon, lat)."""
    if isinstance(g, BaseGeometry):
        return g
    if isinstance(g, dict):
        if "geometry" in g:  # GeoJSON Feature or our feature dict
            return as_geom(g["geometry"])
        return shape(g)
    if isinstance(g, (tuple, list)) and len(g) == 2 and all(isinstance(v, (int, float)) for v in g):
        return Point(g[0], g[1])
    raise TypeError(f"cannot interpret {type(g).__name__} as a geometry")


def _crs_obj(crs: Any) -> CRS:
    if isinstance(crs, str) and crs.strip().lower() in ("rd", "rd new", "rd_new", "rdnew", "amersfoort"):
        return CRS.from_epsg(RD_NEW)
    return CRS.from_user_input(crs)


def _looks_projected(g: BaseGeometry) -> bool:
    if g.is_empty:
        return False
    minx, miny, maxx, maxy = g.bounds
    return max(abs(minx), abs(maxx)) > 180 or max(abs(miny), abs(maxy)) > 90


def utm_crs_for(lon: float, lat: float) -> int:
    """EPSG code of the UTM zone containing (lon, lat). Pristina/Skopje -> 32634, Rivne -> 32635."""
    zone = int((lon + 180.0) // 6.0) + 1
    zone = min(max(zone, 1), 60)
    return (32600 if lat >= 0 else 32700) + zone


@lru_cache(maxsize=64)
def _transformer(src: int | str, dst: int | str) -> Transformer:
    return Transformer.from_crs(CRS.from_user_input(src), CRS.from_user_input(dst), always_xy=True)


def _apply(tr: Transformer, g: BaseGeometry) -> BaseGeometry:
    """Reproject every coordinate of g with a pyproj transformer."""
    def fn(xy: np.ndarray) -> np.ndarray:
        x, y = tr.transform(xy[:, 0], xy[:, 1])
        return np.column_stack([x, y])
    return shapely.transform(g, fn)


def _hint_key(crs: Any) -> int | str:
    c = _crs_obj(crs)
    e = c.to_epsg()
    return e if e else c.to_wkt()


def project(geom: Any, crs_from: Any = WGS84, crs_to: Any = None) -> BaseGeometry:
    """Reproject. With crs_to=None, project to the UTM zone of the geometry's centroid."""
    g = as_geom(geom)
    if g.is_empty:
        return g
    src = _crs_obj(crs_from)
    if crs_to is None:
        if src.is_geographic:
            c = g.centroid
            lon, lat = c.x, c.y
        else:
            c = _apply(_transformer(_hint_key(src), WGS84), g.centroid)
            lon, lat = c.x, c.y
        dst: int | str = utm_crs_for(lon, lat)
    else:
        dst = _hint_key(crs_to)
    return _apply(_transformer(_hint_key(src), dst), g)


def to_metric(geom: Any, crs: Any = None, like: Any = None) -> BaseGeometry:
    """Return geometry in metres. `like` picks the UTM zone (default: geometry itself)."""
    g = as_geom(geom)
    if crs is not None:
        c = _crs_obj(crs)
        if c.is_projected:
            return g  # assume metres (RD New and UTM are)
        if like is not None:
            return project(g, c, _utm_for_geom(as_geom(like)))
        return project(g, c)
    if _looks_projected(g):
        return g
    if like is not None:
        return project(g, WGS84, _utm_for_geom(as_geom(like)))
    return project(g, WGS84)


def _utm_for_geom(g: BaseGeometry) -> int:
    c = g.centroid
    return utm_crs_for(c.x, c.y)


def _metric_pair(a: Any, b: Any, crs: Any = None) -> tuple[BaseGeometry, BaseGeometry]:
    ga, gb = as_geom(a), as_geom(b)
    if (crs is not None and _crs_obj(crs).is_projected) or (crs is None and (_looks_projected(ga) or _looks_projected(gb))):
        return ga, gb
    both = ga.union(gb).centroid
    epsg = utm_crs_for(both.x, both.y)
    src = _crs_obj(crs) if crs is not None else CRS.from_epsg(WGS84)
    return project(ga, src, epsg), project(gb, src, epsg)


# ---------------------------------------------------------------------------
# measurements
# ---------------------------------------------------------------------------

def area_m2(geom: Any, crs: Any = None) -> float:
    """Planar area in square metres (after projecting from lon/lat)."""
    return float(abs(to_metric(geom, crs).area))


def length_m(geom: Any, crs: Any = None) -> float:
    """Length in metres (perimeter for polygons)."""
    return float(to_metric(geom, crs).length)


def distance_m(a: Any, b: Any, crs: Any = None) -> float:
    """Minimum distance in metres between two geometries."""
    ma, mb = _metric_pair(a, b, crs)
    return float(ma.distance(mb))


# ---------------------------------------------------------------------------
# feature queries
# ---------------------------------------------------------------------------

def normalize_feature(f: Any, i: int = 0) -> dict[str, Any]:
    """Return {"id", "properties", "geometry", "locator"} from a feature dict, geometry or (lon, lat)."""
    if isinstance(f, dict) and "geometry" in f:
        fid = f.get("id", (f.get("properties") or {}).get("id", i))
        return {
            "id": fid,
            "properties": f.get("properties") or {},
            "geometry": as_geom(f["geometry"]),
            "locator": f.get("locator") or f"feature id={fid}",
        }
    return {"id": i, "properties": {}, "geometry": as_geom(f), "locator": f"feature #{i}"}


def _norm_features(features: Iterable[Any]) -> list[dict[str, Any]]:
    return [normalize_feature(f, i) for i, f in enumerate(features)]


def _hit(f: dict[str, Any], d: float | None = None) -> dict[str, Any]:
    out = {"id": f["id"], "locator": f["locator"], "properties": f["properties"], "geometry": f["geometry"]}
    if d is not None:
        out["distance_m"] = d
    return out


def _distances(features: list[dict[str, Any]], geom: Any, crs: Any) -> list[tuple[float, dict[str, Any]]]:
    center = as_geom(geom)
    return [(distance_m(f["geometry"], center, crs), f) for f in features if not f["geometry"].is_empty]


def within_buffer(features: Iterable[Any], center_geom: Any, radius_m: float, crs: Any = None) -> list[dict[str, Any]]:
    """Features within radius_m metres of center_geom, nearest first, each with locator and distance_m."""
    hits = [(d, f) for d, f in _distances(_norm_features(features), center_geom, crs) if d <= radius_m]
    hits.sort(key=lambda t: t[0])
    return [_hit(f, d) for d, f in hits]


def nearest(features: Iterable[Any], geom: Any, k: int = 1, crs: Any = None) -> list[dict[str, Any]]:
    """The k nearest features to geom, nearest first, with locator and distance_m."""
    ds = _distances(_norm_features(features), geom, crs)
    ds.sort(key=lambda t: t[0])
    return [_hit(f, d) for d, f in ds[: max(0, int(k))]]


def points_in_polygon(points: Iterable[Any], polygon: Any) -> list[dict[str, Any]]:
    """Features whose geometry lies inside (or on the edge of) polygon. Same CRS for both."""
    poly = as_geom(polygon)
    return [_hit(f) for f in _norm_features(points) if not f["geometry"].is_empty and poly.covers(f["geometry"])]


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Great-circle distance in metres, as an independent sanity check."""
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))
