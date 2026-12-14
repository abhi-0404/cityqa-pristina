"""Turn any structured source into one pandas frame for the table route.

* spreadsheets / csv  -> ingest.load_table (one sheet at a time)
* GeoJSON layers      -> one row per feature: properties + geometry type, area_m2 / length_m
                         (computed in the local UTM zone), centroid lon/lat
* CityJSON (3D BAG)   -> ingest.cityjson_attribute_table (one row per CityObject)

Every frame has a `__locator__` column so evidence can cite the exact row,
feature or CityObject.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

TABLE_EXT = {".csv", ".tsv", ".xlsx", ".xlsm", ".xls", ".ods", ".gpkg"}
GEO_EXT = {".geojson", ".json", ".jsonl", ".ndjson", ".cityjson", ".cjseq", ".geojsonl"}


def sniff_kind(path: Path) -> str | None:
    """'table', 'geojson', 'cityjson' or None (not structured)."""
    suf = path.suffix.lower()
    if suf in TABLE_EXT:
        return "table"
    if suf not in GEO_EXT:
        return None
    try:
        with path.open("rb") as f:
            head = f.read(65536).decode("utf-8", errors="ignore")
    except OSError:
        return None
    if '"CityJSON' in head:
        return "cityjson"
    if '"FeatureCollection"' in head or '"Feature"' in head:
        return "geojson"
    return None


def geojson_frame(path: Path):
    import pandas as pd
    from .ingest import geometry_metrics, load_features
    rows = []
    for f in load_features(path):
        props = {str(k): v for k, v in (f.get("properties") or {}).items()
                 if not isinstance(v, (dict, list))}
        geom = f.get("geometry")
        m = geometry_metrics(geom) if geom is not None else {}
        if geom is not None and "centroid_xy" in m:  # projected CRS: coordinates are already metres
            gt = geom.geom_type
            if "Polygon" in gt:
                m["area_m2"] = float(geom.area)
            elif "Line" in gt:
                m["length_m"] = float(geom.length)
        row: dict[str, Any] = {"feature_id": f.get("id"), **props}
        row["geometry_type"] = getattr(geom, "geom_type", None)
        for k in ("area_m2", "length_m"):
            if m.get(k) is not None:
                row[k] = round(float(m[k]), 2)
        c = m.get("centroid")
        if c:
            row["centroid_lon"], row["centroid_lat"] = round(c[0], 6), round(c[1], 6)
        row["__locator__"] = f.get("locator") or f"feature {f.get('id')}"
        rows.append(row)
    df = pd.DataFrame(rows)
    if "area_m2" in df.columns:
        df["area_ha"] = (df["area_m2"] / 10_000).round(4)
    if "length_m" in df.columns:
        df["length_km"] = (df["length_m"] / 1000).round(4)
    return df


def load_frame(path: Path, sheet: Any = None):
    kind = sniff_kind(path)
    if kind == "table":
        from .ingest import load_table
        return load_table(path, sheet=sheet)
    if kind == "geojson":
        return geojson_frame(path)
    if kind == "cityjson":
        from .ingest import cityjson_attribute_table
        return cityjson_attribute_table(path)
    raise ValueError(f"not a structured source: {path.name}")
