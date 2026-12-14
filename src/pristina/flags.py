"""Route review flag engine: deterministic, transparent, evidence attached.

    compute_flags(data_dir, config=None) -> list[dict]
    flags_to_markdown(flags, decisions)  -> str

The engine never recommends a route change. Every flag says "review suggested" and lists the rows
it was computed from; planners decide (human in the loop). Rules (defaults in DEFAULT_CONFIG):

    low_punctuality          on-time share over the last N weeks (trip weighted) below threshold
    complaint_density_line   complaints linked to a line in the last 30 days above threshold
    complaint_density_stop   complaints linked to a stop in the last 30 days above threshold
    uncovered_zone           new residential zone with no stop within 400 m (metric CRS EPSG:32634)
    long_peak_headway        mean scheduled peak headway above threshold (minutes)

Evidence items: {"source_file", "row", "id", "quoted", optional "computed"}. `row` is the 1-based data
row of a CSV (header not counted) or the 1-based feature number of a GeoJSON. `quoted` holds the raw
cell text of that row; `computed` holds numbers the engine derived (never quoted from a file).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.ops import transform

DEFAULT_CONFIG: dict = {
    "punctuality_threshold": 0.75,        # on-time share (0-1) below which a line is flagged
    "punctuality_weeks": 4,               # most recent weeks averaged (weighted by trips observed)
    "complaint_window_days": 30,          # review window; ends at as_of
    "complaints_per_line": 12,            # flag when count in window is above this (per 30 days)
    "complaints_per_stop": 5,             # flag when count in window is above this (per 30 days)
    "zone_stop_distance_m": 400.0,        # zone is uncovered when no stop is within this distance
    "zone_population_high": 3000,         # severity by population estimate
    "zone_population_medium": 1000,
    "peak_headway_min": 15.0,             # flag when mean peak headway is above this
    "peak_windows": [["06:30", "09:00"], ["15:30", "18:00"]],  # start inclusive, end exclusive
    "as_of": None,                        # YYYY-MM-DD; default = latest complaint date
    "metric_crs": "EPSG:32634",
    "max_evidence": 6,                    # cap on evidence rows per complaint or departure list
}
KIND_ORDER = ["low_punctuality", "long_peak_headway", "complaint_density_line", "complaint_density_stop",
              "uncovered_zone"]
SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}
REVIEW = "Review suggested: "


# ---------------------------------------------------------------- loading
def _read(data_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / name, dtype=str, keep_default_na=False, encoding="utf-8")


def _ev(source: str, df: pd.DataFrame, idx: int, id_col: str, cols: list[str], computed: dict | None = None) -> dict:
    item = {"source_file": source, "row": int(idx) + 1, "id": str(df.at[idx, id_col]),
            "quoted": {c: str(df.at[idx, c]) for c in cols}}
    if computed:
        item["computed"] = computed
    return item


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")[:2]
    return int(h) * 60 + int(m)


def _seconds(hms: str) -> int:
    h, m, s = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def _line_label(routes: pd.DataFrame, rid: str) -> str:
    r = routes[routes.route_id == rid].iloc[0]
    return f"Line {r.route_short_name} ({r.route_long_name})"


def _sev_ratio(value: float, threshold: float) -> str:
    ratio = value / threshold if threshold else 0.0
    return "high" if ratio >= 1.5 else "medium" if ratio >= 1.2 else "low"


# ---------------------------------------------------------------- schedule metrics (shared with make_eval)
def compute_headways(data_dir: Path, config: dict | None = None) -> dict:
    """Scheduled headways per route and direction from the first-stop departures.

    Returns {route_id: {"peak_min", "offpeak_min", "by_direction": {dir: {...}}}}. Headway = mean gap
    between consecutive departures at the first stop, counting only pairs that both fall inside a peak
    window (or both outside every peak window). Each by_direction entry also keeps the departures.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    data_dir = Path(data_dir)
    trips = _read(data_dir, "trips.txt")
    times = _read(data_dir, "stop_times.txt")
    times["seq"] = times.stop_sequence.astype(int)
    first = times.sort_values(["trip_id", "seq"]).groupby("trip_id", sort=False).head(1).copy()
    first["dep_s"] = first.departure_time.map(_seconds)
    first["row"] = first.index
    merged = first.merge(trips[["trip_id", "route_id", "direction_id"]], on="trip_id")
    windows = [(_minutes(a) * 60, _minutes(b) * 60) for a, b in cfg["peak_windows"]]

    def win_of(sec: int) -> int:
        for i, (a, b) in enumerate(windows):
            if a <= sec < b:
                return i
        return -1

    out: dict = {}
    for (rid, direction), g in merged.groupby(["route_id", "direction_id"], sort=True):
        g = g.sort_values("dep_s")
        deps = list(zip(g.dep_s, g.row, g.trip_id, g.departure_time, g.stop_id, g.stop_sequence))
        peak_gaps, off_gaps, peak_pairs = [], [], []
        for a, b in zip(deps, deps[1:]):
            wa, wb = win_of(a[0]), win_of(b[0])
            if wa >= 0 and wa == wb:
                peak_gaps.append((b[0] - a[0]) / 60.0)
                peak_pairs.append((a, b))
            elif wa == -1 and wb == -1:
                off_gaps.append((b[0] - a[0]) / 60.0)
        entry = {"peak_min": float(np.mean(peak_gaps)) if peak_gaps else None,
                 "offpeak_min": float(np.mean(off_gaps)) if off_gaps else None,
                 "peak_departures": [d for d in deps if win_of(d[0]) >= 0],
                 "n_trips": len(deps), "first_departure": deps[0][3] if deps else None}
        out.setdefault(rid, {"by_direction": {}})["by_direction"][str(direction)] = entry
    for rid, info in out.items():
        peaks = [d["peak_min"] for d in info["by_direction"].values() if d["peak_min"] is not None]
        offs = [d["offpeak_min"] for d in info["by_direction"].values() if d["offpeak_min"] is not None]
        info["peak_min"] = max(peaks) if peaks else None
        info["offpeak_min"] = max(offs) if offs else None
    return out


def window_bounds(complaints: pd.DataFrame, cfg: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    dates = pd.to_datetime(complaints["date"])
    as_of = pd.Timestamp(cfg["as_of"]) if cfg.get("as_of") else dates.max()
    start = as_of - pd.Timedelta(days=int(cfg["complaint_window_days"]) - 1)
    return start, as_of


# ---------------------------------------------------------------- rules
def _punctuality_flags(d: Path, cfg: dict, routes: pd.DataFrame, synthetic: bool) -> list[dict]:
    p = _read(d, "punctuality.csv")
    p["on"] = p.on_time_share.astype(float)
    p["trips"] = p.trips_observed.astype(int)
    p["delay"] = p.mean_delay_min.astype(float)
    weeks = sorted(p.week_start.unique())[-int(cfg["punctuality_weeks"]):]
    thr = float(cfg["punctuality_threshold"])
    flags = []
    for rid in routes.route_id:
        sub = p[(p.route_id == rid) & p.week_start.isin(weeks)]
        if sub.empty:
            continue
        total = int(sub.trips.sum())
        share = float((sub.on * sub.trips).sum() / total)
        delay = float((sub.delay * sub.trips).sum() / total)
        if share >= thr:
            continue
        gap = thr - share
        sev = "high" if gap >= 0.10 else "medium" if gap >= 0.05 else "low"
        label = _line_label(routes, rid)
        summary = (f"{REVIEW}{label} was on time in {share * 100:.1f}% of {total} observed trips over the "
                   f"last {len(weeks)} weeks ({weeks[0]} to {weeks[-1]}), below the {thr * 100:.0f}% threshold; "
                   f"mean delay {delay:.1f} min. The planner decides whether this needs attention.")
        evidence = [_ev("punctuality.csv", p, i, "week_start",
                        ["week_start", "route_id", "trips_observed", "on_time_share", "mean_delay_min"])
                    for i in sub.sort_values("week_start").index]
        flags.append({
            "id": f"low_punctuality:{rid}", "kind": "low_punctuality",
            "target": {"type": "line", "id": rid, "name": label}, "severity": sev, "summary": summary,
            "evidence": evidence,
            "metrics": {"on_time_share": round(share, 4), "mean_delay_min": round(delay, 2),
                        "trips_observed": total, "weeks": weeks},
            "thresholds": {"punctuality_threshold": thr, "punctuality_weeks": int(cfg["punctuality_weeks"])},
            "data_synthetic": synthetic})
    return flags


def _headway_flags(d: Path, cfg: dict, routes: pd.DataFrame, synthetic: bool) -> list[dict]:
    heads = compute_headways(d, cfg)
    times = _read(d, "stop_times.txt")
    thr = float(cfg["peak_headway_min"])
    flags = []
    for ridx, r in routes.iterrows():
        info = heads.get(r.route_id)
        if not info or info["peak_min"] is None or info["peak_min"] <= thr:
            continue
        peak = info["peak_min"]
        worst_dir = max(info["by_direction"], key=lambda k: info["by_direction"][k]["peak_min"] or 0)
        deps = info["by_direction"][worst_dir]["peak_departures"][: int(cfg["max_evidence"])]
        label = _line_label(routes, r.route_id)
        summary = (f"{REVIEW}the scheduled peak headway on {label} is {peak:.0f} minutes "
                   f"(off-peak {info['offpeak_min']:.0f} minutes), longer than the {thr:.0f} minute threshold. "
                   f"The planner decides whether this needs attention.")
        evidence = [_ev("routes.txt", routes, ridx, "route_id",
                        ["route_id", "route_short_name", "route_long_name"])]
        evidence += [_ev("stop_times.txt", times, dep[1], "trip_id",
                         ["trip_id", "stop_id", "stop_sequence", "departure_time"]) for dep in deps]
        flags.append({
            "id": f"long_peak_headway:{r.route_id}", "kind": "long_peak_headway",
            "target": {"type": "line", "id": r.route_id, "name": label}, "severity": _sev_ratio(peak, thr),
            "summary": summary, "evidence": evidence,
            "metrics": {"peak_headway_min": round(peak, 2), "offpeak_headway_min": round(info["offpeak_min"], 2),
                        "direction_checked": worst_dir, "peak_windows": cfg["peak_windows"],
                        "departures_in_peak_direction": len(info["by_direction"][worst_dir]["peak_departures"])},
            "thresholds": {"peak_headway_min": thr},
            "data_synthetic": synthetic})
    return flags


def _top(series: pd.Series, n: int = 3) -> dict:
    counts = series[series != ""].value_counts()
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
    return {k: int(v) for k, v in ordered}


def _complaint_flags(d: Path, cfg: dict, routes: pd.DataFrame, synthetic: bool) -> list[dict]:
    c = _read(d, "complaints.csv")
    stops = _read(d, "stops.txt")
    start, as_of = window_bounds(c, cfg)
    dates = pd.to_datetime(c["date"])
    win = c[(dates >= start) & (dates <= as_of)].copy()
    scale = 30.0 / float(cfg["complaint_window_days"])
    cols = ["complaint_id", "date", "line_id", "stop_id", "category", "language", "text"]
    window = {"window_start": start.strftime("%Y-%m-%d"), "window_end": as_of.strftime("%Y-%m-%d"),
              "window_days": int(cfg["complaint_window_days"])}
    flags = []

    def evidence_for(sub: pd.DataFrame) -> list[dict]:
        s = sub.assign(_d=pd.to_datetime(sub["date"])).sort_values(["_d", "complaint_id"], ascending=False)
        return [_ev("complaints.csv", c, i, "complaint_id", cols) for i in s.index[: int(cfg["max_evidence"])]]

    thr_line = float(cfg["complaints_per_line"])
    for rid in routes.route_id:
        sub = win[win.line_id == rid]
        density = len(sub) * scale
        if density <= thr_line:
            continue
        label = _line_label(routes, rid)
        cats = _top(sub.category)
        top_txt = ", ".join(f"{k} ({v})" for k, v in cats.items())
        flags.append({
            "id": f"complaint_density_line:{rid}", "kind": "complaint_density_line",
            "target": {"type": "line", "id": rid, "name": label}, "severity": _sev_ratio(density, thr_line),
            "summary": (f"{REVIEW}{len(sub)} resident complaints name {label} in the {window['window_days']} days "
                        f"to {window['window_end']}, above the threshold of {thr_line:.0f}. "
                        f"Most frequent categories: {top_txt}. The planner decides whether this needs attention."),
            "evidence": evidence_for(sub),
            "metrics": {"complaints_in_window": int(len(sub)), "complaints_per_30_days": round(density, 2),
                        "top_categories": cats, "languages": _top(sub.language, 4),
                        "evidence_shown": min(len(sub), int(cfg["max_evidence"])), **window},
            "thresholds": {"complaints_per_line": thr_line, "complaint_window_days": window["window_days"]},
            "data_synthetic": synthetic})

    thr_stop = float(cfg["complaints_per_stop"])
    name_of = dict(zip(stops.stop_id, stops.stop_name))
    for sid in stops.stop_id:
        sub = win[win.stop_id == sid]
        density = len(sub) * scale
        if density <= thr_stop:
            continue
        cats = _top(sub.category)
        top_txt = ", ".join(f"{k} ({v})" for k, v in cats.items())
        flags.append({
            "id": f"complaint_density_stop:{sid}", "kind": "complaint_density_stop",
            "target": {"type": "stop", "id": sid, "name": name_of[sid]}, "severity": _sev_ratio(density, thr_stop),
            "summary": (f"{REVIEW}{len(sub)} resident complaints name the stop {name_of[sid]} ({sid}) in the "
                        f"{window['window_days']} days to {window['window_end']}, above the threshold of "
                        f"{thr_stop:.0f}. Most frequent categories: {top_txt}. "
                        f"The planner decides whether this needs attention."),
            "evidence": evidence_for(sub),
            "metrics": {"complaints_in_window": int(len(sub)), "complaints_per_30_days": round(density, 2),
                        "top_categories": cats, "lines_named": _top(sub.line_id),
                        "languages": _top(sub.language, 4),
                        "evidence_shown": min(len(sub), int(cfg["max_evidence"])), **window},
            "thresholds": {"complaints_per_stop": thr_stop, "complaint_window_days": window["window_days"]},
            "data_synthetic": synthetic})
    return flags


def zone_distances(d: Path, cfg: dict | None = None) -> list[dict]:
    """Per zone: nearest stop and distance in metres (polygon to stop, metric CRS) for every zone."""
    cfg = {**DEFAULT_CONFIG, **(cfg or {})}
    d = Path(d)
    stops = _read(d, "stops.txt")
    gj = json.loads((d / "new_zones.geojson").read_text(encoding="utf-8"))
    fwd = Transformer.from_crs("EPSG:4326", cfg["metric_crs"], always_xy=True)
    pts = [transform(fwd.transform, Point(float(lo), float(la))) for la, lo in zip(stops.stop_lat, stops.stop_lon)]
    out = []
    for k, feat in enumerate(gj["features"]):
        poly = transform(fwd.transform, shape(feat["geometry"]))
        dist = [poly.distance(p) for p in pts]
        order = int(np.argmin(dist))
        out.append({"feature": k, "zone_id": feat["properties"]["zone_id"], "name": feat["properties"]["name"],
                    "population": int(feat["properties"]["population_estimate"]),
                    "nearest_stop_row": order, "nearest_stop_id": str(stops.at[order, "stop_id"]),
                    "nearest_stop_name": str(stops.at[order, "stop_name"]), "nearest_m": float(dist[order]),
                    "stops_within": int(sum(1 for x in dist if x <= float(cfg["zone_stop_distance_m"])))})
    return out


def _zone_flags(d: Path, cfg: dict, synthetic: bool) -> list[dict]:
    stops = _read(d, "stops.txt")
    thr = float(cfg["zone_stop_distance_m"])
    flags = []
    for z in zone_distances(d, cfg):
        if z["stops_within"] > 0:
            continue
        sev = ("high" if z["population"] >= cfg["zone_population_high"]
               else "medium" if z["population"] >= cfg["zone_population_medium"] else "low")
        summary = (f"{REVIEW}the new residential zone {z['name']} ({z['zone_id']}, about {z['population']:,} "
                   f"residents) has no stop within {thr:.0f} m; the nearest is {z['nearest_stop_name']} at "
                   f"{z['nearest_m']:.0f} m. The planner decides whether this needs attention.")
        evidence = [
            {"source_file": "new_zones.geojson", "row": z["feature"] + 1, "id": z["zone_id"],
             "quoted": {"zone_id": z["zone_id"], "name": z["name"], "population_estimate": str(z["population"])}},
            _ev("stops.txt", stops, z["nearest_stop_row"], "stop_id", ["stop_id", "stop_name", "stop_lat", "stop_lon"],
                computed={"distance_to_zone_m": round(z["nearest_m"], 1)})]
        flags.append({
            "id": f"uncovered_zone:{z['zone_id']}", "kind": "uncovered_zone",
            "target": {"type": "zone", "id": z["zone_id"], "name": z["name"]}, "severity": sev, "summary": summary,
            "evidence": evidence,
            "metrics": {"population_estimate": z["population"], "nearest_stop_id": z["nearest_stop_id"],
                        "nearest_stop_distance_m": round(z["nearest_m"], 1), "stops_within_threshold": 0,
                        "metric_crs": cfg["metric_crs"]},
            "thresholds": {"zone_stop_distance_m": thr, "zone_population_high": cfg["zone_population_high"],
                           "zone_population_medium": cfg["zone_population_medium"]},
            "data_synthetic": synthetic})
    return flags


# ---------------------------------------------------------------- public API
def compute_flags(data_dir: Path, config: dict | None = None) -> list[dict]:
    """Run every rule on the data folder and return the flags, most severe first (stable order)."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    d = Path(data_dir)
    routes = _read(d, "routes.txt")
    gj = json.loads((d / "new_zones.geojson").read_text(encoding="utf-8"))
    synthetic = bool(gj.get("synthetic", False))
    flags = (_punctuality_flags(d, cfg, routes, synthetic) + _headway_flags(d, cfg, routes, synthetic)
             + _complaint_flags(d, cfg, routes, synthetic) + _zone_flags(d, cfg, synthetic))
    flags.sort(key=lambda f: (SEVERITY_RANK[f["severity"]], KIND_ORDER.index(f["kind"]), f["id"]))
    return flags


def _decision(decisions: dict | None, flag_id: str) -> tuple[str, str]:
    raw = (decisions or {}).get(flag_id)
    if isinstance(raw, str):
        raw = {"decision": raw}
    raw = raw or {}
    decision = str(raw.get("decision", "")).strip().lower()
    return (decision if decision in ("accept", "dismiss") else "pending"), str(raw.get("note", "") or "").strip()


def flags_to_markdown(flags: list[dict], decisions: dict | None = None) -> str:
    """Review memo: each flag with its evidence and the planner's decision (accept, dismiss or pending)."""
    decisions = decisions or {}
    lines = ["# Route review memo", ""]
    if any(f.get("data_synthetic") for f in flags):
        lines += ["> **SYNTHETIC DATA.** This memo was produced from the synthetic demo pack, not from real "
                  "Pristina records.", ""]
    states = [_decision(decisions, f["id"])[0] for f in flags]
    lines += [f"{len(flags)} flag(s): {states.count('accept')} accepted for review, {states.count('dismiss')} "
              f"dismissed, {states.count('pending')} pending.", "",
              "This memo only prepares evidence. Every item says that a review is suggested; the tool makes no "
              "operational decision. Planners remain responsible for any decision.", ""]
    for n, f in enumerate(flags, 1):
        decision, note = _decision(decisions, f["id"])
        lines += [f"## {n}. [{f['severity'].upper()}] {f['target']['name']} ({f['kind']})", "",
                  f"- Flag id: `{f['id']}`",
                  f"- Target: {f['target']['type']} `{f['target']['id']}`",
                  f"- Summary: {f['summary']}", "", "Evidence:"]
        for e in f["evidence"]:
            quoted = "; ".join(f"{k}={v}" for k, v in e["quoted"].items())
            extra = ""
            if e.get("computed"):
                extra = " | computed: " + "; ".join(f"{k}={v}" for k, v in e["computed"].items())
            lines.append(f"- `{e['source_file']}` row {e['row']} ({e['id']}): {quoted}{extra}")
        lines += ["", "Metrics: " + "; ".join(f"{k}={v}" for k, v in f["metrics"].items()),
                  "Thresholds used: " + "; ".join(f"{k}={v}" for k, v in f["thresholds"].items()), "",
                  f"**Planner decision:** {decision}", f"**Note:** {note or '(none)'}", ""]
    return "\n".join(lines).rstrip() + "\n"
