"""Generate the SYNTHETIC Pristina data pack (deterministic, offline).

Usage:
    python -m pristina.make_data [out_dir]        (default: demo/pristina/data)

Every file is synthetic: Pristina has no public GTFS feed. Each CSV carries a `synthetic` column
(always "true"), the GeoJSON carries a top-level `"synthetic": true`, and README.md says so too.

Planted patterns (see PLANTED and the data README; the flag engine must find exactly these):
    low punctuality         line L2 (about 62 percent), line L7 (about 73 percent); L6 (about 77) is a near miss
    long peak headway       line L4 (25 min); line L8 sits at exactly 15 min and must NOT be flagged
    complaint cluster, line line L5 (16 complaints in the last 30 days, no single stop above 4)
    complaint cluster, stop stop "Dragodan Veri" (8 complaints in the last 30 days)
    unserved new zones      Z1 Veternik Jug, Z2 Hajvalia Lindje, Z3 Maticane Veri (no stop within 400 m)
    served new zones        Z4 Kalabria e Re, Z5 Dardania e Re (well served), Z6 Mati 3 (near miss, about 363 m)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Polygon, mapping
from shapely.ops import transform

SEED = 20261211
AS_OF = "2026-11-30"  # last complaint date; the review window is the 30 days up to this date
COMPLAINT_START = "2026-09-01"
FIRST_WEEK = "2026-09-07"  # Monday of the first punctuality week
N_WEEKS = 12
TRAFFIC_START = "2026-11-17"
TRAFFIC_DAYS = 14
SERVICE_ID = "WEEKDAY"
PEAK_WINDOWS = (("06:30", "09:00"), ("15:30", "18:00"))  # start inclusive, end exclusive
METRIC_CRS = "EPSG:32634"

# (name, lat, lon, Serbian name or "")
STOPS = [
    ("Sheshi Nëna Terezë", 42.6600, 21.1655, "Trg Majke Terezije"),
    ("Stacioni i Autobusëve", 42.6567, 21.1515, "Autobuska stanica"),
    ("QKUK Spitali", 42.6480, 21.1585, "Klinički centar"),
    ("Universiteti", 42.6560, 21.1600, "Univerzitet"),
    ("Dardania 1", 42.6690, 21.1545, ""),
    ("Dardania 2", 42.6715, 21.1560, ""),
    ("Arbëria", 42.6740, 21.1600, ""),
    ("Kalabria", 42.6735, 21.1690, ""),
    ("Bregu i Diellit", 42.6690, 21.1740, ""),
    ("Ulpiana", 42.6495, 21.1700, ""),
    ("Ulpiana Lindje", 42.6475, 21.1745, ""),
    ("Mati 1", 42.6625, 21.1780, ""),
    ("Mati 2", 42.6640, 21.1830, ""),
    ("Matiçan", 42.6510, 21.1930, ""),
    ("Gërmia", 42.6660, 21.1960, ""),
    ("Hajvalia Qendra", 42.6845, 21.2080, ""),
    ("Hajvalia Shkolla", 42.6870, 21.2010, ""),
    ("Dragodan", 42.6595, 21.1450, ""),
    ("Dragodan Veri", 42.6640, 21.1410, ""),
    ("Lakrishta", 42.6690, 21.1330, ""),
    ("Veternik Qendra", 42.6530, 21.1120, ""),
    ("Veternik Lindje", 42.6535, 21.1250, ""),
    ("Fushë Kosovë Stacioni", 42.6350, 21.0970, ""),
    ("Fushë Kosovë Qendra", 42.6395, 21.1040, ""),
    ("Aktash", 42.6430, 21.1560, ""),
    ("Prishtina e Re", 42.6420, 21.1700, ""),
    ("Sunny Hill", 42.6455, 21.1490, ""),
    ("Çagllavica", 42.6040, 21.1500, "Čaglavica"),
    ("Graçanica", 42.6020, 21.1930, "Gračanica"),
    ("Fakulteti Teknik", 42.6530, 21.1550, "Tehnički fakultet"),
    ("Tregu i Gjelbër", 42.6630, 21.1610, "Zelena pijaca"),
    ("Stadiumi", 42.6660, 21.1590, "Stadion"),
]
STOP_ID = {name: f"S{i + 1:03d}" for i, (name, *_rest) in enumerate(STOPS)}

# line -> (stop names in direction 0, peak headway min, off-peak headway min, first departure offset min)
LINES = {
    "L1": (["Stacioni i Autobusëve", "Sheshi Nëna Terezë", "Tregu i Gjelbër", "Stadiumi", "Dardania 1",
            "Dardania 2", "Arbëria", "Kalabria", "Bregu i Diellit"], 8, 15, 0),
    "L2": (["Sheshi Nëna Terezë", "Universiteti", "Fakulteti Teknik", "QKUK Spitali", "Sunny Hill", "Aktash",
            "Prishtina e Re", "Ulpiana", "Ulpiana Lindje"], 10, 20, 3),
    "L3": (["Stacioni i Autobusëve", "Dragodan", "Dragodan Veri", "Lakrishta", "Veternik Lindje",
            "Veternik Qendra"], 12, 20, 6),
    "L4": (["Sheshi Nëna Terezë", "Mati 1", "Mati 2", "Matiçan", "Gërmia"], 25, 40, 0),
    "L5": (["Sheshi Nëna Terezë", "Kalabria", "Gërmia", "Hajvalia Shkolla", "Hajvalia Qendra"], 10, 20, 9),
    "L6": (["Fushë Kosovë Stacioni", "Fushë Kosovë Qendra", "Veternik Qendra", "Veternik Lindje",
            "Stacioni i Autobusëve", "Sheshi Nëna Terezë"], 12, 25, 12),
    "L7": (["Sheshi Nëna Terezë", "Sunny Hill", "Aktash", "Çagllavica"], 12, 30, 15),
    "L8": (["Sheshi Nëna Terezë", "Prishtina e Re", "Çagllavica", "Graçanica"], 15, 30, 18),
}
RUN_SPEED_KMH = 17.0
DWELL_S = 30

# punctuality plan: base on-time share and trips observed per week
PUNCTUALITY = {"L1": 0.86, "L2": 0.62, "L3": 0.84, "L4": 0.88, "L5": 0.80, "L6": 0.775, "L7": 0.73, "L8": 0.83}
TRIPS_WEEK = {"L1": 780, "L2": 640, "L3": 520, "L4": 300, "L5": 560, "L6": 480, "L7": 400, "L8": 380}

# complaints plan: line -> (early count Sep-Oct, late count Nov)
COMPLAINT_PLAN = {"L1": (8, 4), "L2": (9, 7), "L3": (6, 2), "L4": (6, 5), "L5": (6, 16), "L6": (5, 3),
                  "L7": (7, 6), "L8": (5, 4)}
CLUSTER_STOP = "Dragodan Veri"  # 8 complaints in the last 30 days (line L3), 1 earlier
CLUSTER_LATE = 8
CLUSTER_EARLY = 1
CATEGORY_MIX = {
    "L2": (["delay", "overcrowding", "frequency"], [0.6, 0.25, 0.15]),
    "L4": (["frequency", "delay", "overcrowding"], [0.7, 0.2, 0.1]),
    "L5": (["overcrowding", "delay", "frequency"], [0.5, 0.3, 0.2]),
}
DEFAULT_CATS = ["delay", "overcrowding", "frequency", "driver_behaviour", "cleanliness", "stop_condition"]

JUNCTIONS = [
    ("J1", "Sheshi Nëna Terezë", "Sheshi Nëna Terezë", 1.0, 34.0),
    ("J2", "Rrethi i Veternikut", "Veternik Qendra", 0.8, 40.0),
    ("J3", "Bulevardi Bill Clinton - Rruga Fehmi Agani", "Universiteti", 1.2, 36.0),
    ("J4", "Hyrja e Hajvalisë", "Hajvalia Qendra", 1.1, 38.0),  # planted: slow, heavy at peak
    ("J5", "Kalabria - Bregu i Diellit", "Kalabria", 0.9, 37.0),
]
HOURLY_PROFILE = [60, 40, 30, 30, 50, 140, 380, 700, 820, 600, 480, 500, 540, 520, 500, 560, 720, 800, 650, 440, 330, 240,
                  150, 90]

# category -> language family -> (template with stop, template without stop)
TEMPLATES = {
    "delay": {
        "sq": ("Autobusi i linjës {line} vonohet çdo ditë, sot prita {n} minuta te stacioni {stop}.",
               "Autobusi i linjës {line} vonohet çdo ditë, sot prita {n} minuta."),
        "sr": ("Autobus linije {line} kasni svakog dana, danas sam čekao {n} minuta na stanici {stop}.",
               "Autobus linije {line} kasni svakog dana, danas sam čekao {n} minuta."),
        "en": ("Line {line} is late every day, I waited {n} minutes at {stop} today.",
               "Line {line} is late every day, I waited {n} minutes today."),
    },
    "overcrowding": {
        "sq": ("Autobusi i linjës {line} është plot në orët e pikut, nuk hyj dot te stacioni {stop}.",
               "Autobusi i linjës {line} është plot në orët e pikut, shpesh nuk hyj dot."),
        "sr": ("Autobus linije {line} je prepun u špicu, ne mogu da uđem na stanici {stop}.",
               "Autobus linije {line} je prepun u špicu, često ne mogu da uđem."),
        "en": ("The bus on line {line} is packed at rush hour, I cannot board at {stop}.",
               "The bus on line {line} is packed at rush hour, I often cannot board."),
    },
    "frequency": {
        "sq": ("Linja {line} kalon shumë rrallë, presim mbi {n} minuta te stacioni {stop}.",
               "Linja {line} kalon shumë rrallë, presim mbi {n} minuta."),
        "sr": ("Linija {line} dolazi veoma retko, čekamo više od {n} minuta na stanici {stop}.",
               "Linija {line} dolazi veoma retko, čekamo više od {n} minuta."),
        "en": ("Line {line} runs far too rarely, we wait more than {n} minutes at {stop}.",
               "Line {line} runs far too rarely, we wait more than {n} minutes."),
    },
    "driver_behaviour": {
        "sq": ("Shoferi i linjës {line} nuk ndaloi te stacioni {stop} edhe pse bëra shenjë.",
               "Shoferi i linjës {line} nuk ndaloi edhe pse bëra shenjë."),
        "sr": ("Vozač linije {line} nije stao na stanici {stop} iako sam mahnuo.",
               "Vozač linije {line} nije stao iako sam mahnuo."),
        "en": ("The driver on line {line} did not stop at {stop} although I waved.",
               "The driver on line {line} did not stop although I waved."),
    },
    "cleanliness": {
        "sq": ("Autobusi i linjës {line} është i papastër brenda, e pashë te stacioni {stop}.",
               "Autobusi i linjës {line} është i papastër brenda."),
        "sr": ("Autobus linije {line} je prljav unutra, video sam ga na stanici {stop}.",
               "Autobus linije {line} je prljav unutra."),
        "en": ("The bus on line {line} is dirty inside, I saw it at {stop}.",
               "The bus on line {line} is dirty inside."),
    },
    "stop_condition": {
        "sq": ("Strehimorja te stacioni {stop} është e thyer dhe nuk ka stol.",
               "Strehimorja është e thyer dhe nuk ka stol."),
        "sr": ("Nadstrešnica na stanici {stop} je polomljena i nema klupe.",
               "Nadstrešnica je polomljena i nema klupe."),
        "en": ("The shelter at {stop} is broken and there is no bench.",
               "The shelter is broken and there is no bench."),
    },
    "safety": {
        "sq": ("Stacioni {stop} nuk ka ndriçim në mbrëmje, ndihem e pasigurt.",
               "Stacioni nuk ka ndriçim në mbrëmje, ndihem e pasigurt."),
        "sr": ("Stanica {stop} nema osvetljenje uveče, osećam se nesigurno.",
               "Stanica nema osvetljenje uveče, osećam se nesigurno."),
        "en": ("{stop} has no lighting in the evening, I feel unsafe.",
               "The stop has no lighting in the evening, I feel unsafe."),
    },
    "coverage_gap": {
        "sq": ("Lagjja jonë e re nuk ka linjë autobusi, stacioni më i afërt {stop} është shumë larg.",
               "Lagjja jonë e re nuk ka linjë autobusi."),
        "sr": ("Naše novo naselje nema autobusku liniju, najbliža stanica {stop} je predaleko.",
               "Naše novo naselje nema autobusku liniju."),
        "en": ("Our new neighbourhood has no bus line, the nearest stop {stop} is too far.",
               "Our new neighbourhood has no bus line."),
    },
}

# zone id, name, population, anchor stop, dx east (m), dy north (m)
ZONES = [
    ("Z1", "Veternik Jug", 4200, "Veternik Lindje", 0, -1100),
    ("Z2", "Hajvalia Lindje", 1800, "Hajvalia Qendra", 900, 0),
    ("Z3", "Matiçan Veri", 900, "Matiçan", 0, 650),
    ("Z4", "Kalabria e Re", 2600, "Kalabria", 250, 0),
    ("Z5", "Dardania e Re", 5200, "Dardania 1", 0, 150),
    ("Z6", "Mati 3", 1500, "Mati 2", 480, 0),
]
ZONE_SHAPE = [(-110, -90), (120, -100), (130, 80), (-20, 110), (-120, 60)]  # metres around the centre

PLANTED = {
    "low_punctuality": ["L2", "L7"],
    "long_peak_headway": ["L4"],
    "complaint_density_line": ["L5"],
    "complaint_density_stop": [STOP_ID[CLUSTER_STOP]],
    "uncovered_zone": ["Z1", "Z2", "Z3"],
}


# ---------------------------------------------------------------- helpers
def fold_sr(name: str) -> str:
    """Albanian spelling to a Serbian Latin spelling (used for sr names without an entry)."""
    out = name.translate(str.maketrans({"ë": "e", "Ë": "E", "ç": "č", "Ç": "Č"}))
    return out.replace("sh", "š").replace("Sh", "Š").replace("zh", "ž").replace("Zh", "Ž")


_CYR_DIGRAPHS = [("Lj", "Љ"), ("LJ", "Љ"), ("lj", "љ"), ("Nj", "Њ"), ("NJ", "Њ"), ("nj", "њ"),
                 ("Dž", "Џ"), ("DŽ", "Џ"), ("dž", "џ")]
_CYR_SINGLE = dict(zip("abcčćdđefghijklmnoprsštuvzž", "абцчћдђефгхијклмнопрсштувзж"))


def to_cyrillic(text: str) -> str:
    """Serbian Latin to Serbian Cyrillic (deterministic transliteration)."""
    for lat, cyr in _CYR_DIGRAPHS:
        text = text.replace(lat, cyr)
    out = []
    for ch in text:
        low = ch.lower()
        if low in _CYR_SINGLE:
            c = _CYR_SINGLE[low]
            out.append(c.upper() if ch != low else c)
        else:
            out.append(ch)
    return "".join(out)


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _hms(seconds: int) -> str:
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    df = df.copy()
    df["synthetic"] = "true"
    df.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")


# ---------------------------------------------------------------- builders
def build_stops() -> pd.DataFrame:
    rows = [{"stop_id": STOP_ID[n], "stop_name": n, "stop_name_sr": sr, "stop_lat": f"{lat:.6f}", "stop_lon": f"{lon:.6f}"}
            for n, lat, lon, sr in STOPS]
    return pd.DataFrame(rows)


def build_routes() -> pd.DataFrame:
    rows = []
    for rid, (names, peak, off, _o) in LINES.items():
        rows.append({"route_id": rid, "agency_id": "SYN-TU", "route_short_name": rid[1:],
                     "route_long_name": f"{names[0]} - {names[-1]}", "route_type": 3})
    return pd.DataFrame(rows)


def build_trips_and_times() -> tuple[pd.DataFrame, pd.DataFrame]:
    coord = {n: (lat, lon) for n, lat, lon, _ in STOPS}
    trips, times = [], []
    p_win = [(_minutes(a), _minutes(b)) for a, b in PEAK_WINDOWS]
    for rid, (names, peak, off, offset) in LINES.items():
        for direction in (0, 1):
            seq = names if direction == 0 else names[::-1]
            cum, t = [0], 0.0
            for a, b in zip(seq, seq[1:]):
                d = _haversine_m(*coord[a], *coord[b])
                t += d / (RUN_SPEED_KMH / 3.6) + DWELL_S
                cum.append(int(round(t)))
            start = 5 * 60 + 30 + offset + (2 if direction else 0)
            dep = start
            while dep <= 21 * 60 + 30:
                in_peak = any(a <= dep < b for a, b in p_win)
                trip_id = f"{rid}_{direction}_{dep // 60:02d}{dep % 60:02d}"
                trips.append({"route_id": rid, "service_id": SERVICE_ID, "trip_id": trip_id,
                              "trip_headsign": seq[-1], "direction_id": direction})
                for i, name in enumerate(seq):
                    sec = dep * 60 + cum[i]
                    # departure = arrival + dwell, except at the last stop
                    arr = sec - (DWELL_S if i > 0 else 0)
                    dpt = sec if i < len(seq) - 1 else arr
                    times.append({"trip_id": trip_id, "arrival_time": _hms(arr), "departure_time": _hms(dpt),
                                  "stop_id": STOP_ID[name], "stop_sequence": i + 1})
                dep += peak if in_peak else off
    return pd.DataFrame(trips), pd.DataFrame(times)


def build_punctuality(rng: np.random.Generator) -> pd.DataFrame:
    weeks = pd.date_range(FIRST_WEEK, periods=N_WEEKS, freq="7D")
    rows = []
    for rid, base in PUNCTUALITY.items():
        for w in weeks:
            share = float(np.clip(base + rng.normal(0, 0.012), 0.3, 0.99))
            trips = int(TRIPS_WEEK[rid] + rng.integers(-25, 26))
            delay = max(0.3, (1 - share) * 14 + rng.normal(0, 0.25))
            rows.append({"week_start": w.strftime("%Y-%m-%d"), "route_id": rid, "trips_observed": trips,
                         "on_time_share": round(share, 3), "mean_delay_min": round(delay, 1)})
    return pd.DataFrame(rows)


def build_traffic(rng: np.random.Generator) -> pd.DataFrame:
    coord = {n: (lat, lon) for n, lat, lon, _ in STOPS}
    rows = []
    days = pd.date_range(TRAFFIC_START, periods=TRAFFIC_DAYS, freq="D")
    for jid, jname, anchor, scale, free_speed in JUNCTIONS:
        lat, lon = coord[anchor]
        for day in days:
            weekend = day.weekday() >= 5
            for hour in range(24):
                base = HOURLY_PROFILE[hour] * scale * (0.7 if weekend else 1.0)
                veh = int(max(5, base * rng.normal(1.0, 0.06)))
                load = HOURLY_PROFILE[hour] / 820.0
                slow = 0.62 if jid == "J4" else 0.38  # the Hajvalia entrance clogs at peak
                speed = free_speed * (1 - slow * load ** 1.5) * rng.normal(1.0, 0.03)
                rows.append({"junction_id": jid, "junction_name": jname, "lat": f"{lat:.6f}", "lon": f"{lon:.6f}",
                             "date": day.strftime("%Y-%m-%d"), "hour": hour, "vehicles": veh,
                             "avg_speed_kmh": round(float(speed), 1)})
    return pd.DataFrame(rows)


def _lang_probs(route: str) -> list[float]:
    # order: sq, sr-Latn, sr-Cyrl, en ; the Cagllavica / Gracanica lines get more Serbian
    return [0.10, 0.30, 0.40, 0.20] if route in ("L7", "L8") else [0.65, 0.07, 0.08, 0.20]


def _complaint_text(rng: np.random.Generator, category: str, lang: str, line: str, stop_name: str, stop_sr: str) -> str:
    fam = "sr" if lang.startswith("sr") else lang
    with_stop, without = TEMPLATES[category][fam]
    template = with_stop if stop_name else without
    n = int(rng.integers(25, 41)) if category == "frequency" else int(rng.integers(12, 36))
    shown_stop = (stop_sr or fold_sr(stop_name)) if fam == "sr" else stop_name
    text = template.format(line=line, stop=shown_stop, n=n)
    return to_cyrillic(text) if lang == "sr-Cyrl" else text


def build_complaints(rng: np.random.Generator) -> pd.DataFrame:
    name_of = {STOP_ID[n]: (n, sr) for n, _la, _lo, sr in STOPS}
    start = pd.Timestamp(COMPLAINT_START)
    as_of = pd.Timestamp(AS_OF)
    window_start = as_of - pd.Timedelta(days=29)  # 30 day window, inclusive
    specs: list[dict] = []  # route, stop_id, category, date, forced_lang
    late_stop_count: dict[str, int] = {}

    def pick_date(late: bool) -> pd.Timestamp:
        if late:
            return window_start + pd.Timedelta(days=int(rng.integers(0, 30)))
        span = (window_start - start).days
        return start + pd.Timedelta(days=int(rng.integers(0, span)))

    cluster_id = STOP_ID[CLUSTER_STOP]
    for rid in ["L5"] + [r for r in COMPLAINT_PLAN if r != "L5"]:  # L5 first: its stop counts are fixed
        early, late = COMPLAINT_PLAN[rid]
        stops = [STOP_ID[n] for n in LINES[rid][0]]
        cats, probs = CATEGORY_MIX.get(rid, (DEFAULT_CATS, None))
        for is_late, count in ((False, early), (True, late)):
            for i in range(count):
                category = str(rng.choice(cats, p=probs))
                # stop assignment: cyclic on L5 (late) so no stop passes 4; otherwise random, capped
                if rid == "L5" and is_late:
                    stop_id = stops[i % len(stops)]
                else:
                    cand = [s for s in stops if s != cluster_id and (not is_late or late_stop_count.get(s, 0) < 2)]
                    stop_id = str(rng.choice(cand)) if cand and rng.random() < 0.8 else ""
                if category in ("stop_condition", "safety") and not stop_id:
                    stop_id = str(rng.choice([s for s in stops if s != cluster_id]))
                if is_late and stop_id:
                    late_stop_count[stop_id] = late_stop_count.get(stop_id, 0) + 1
                specs.append({"route": rid, "stop": stop_id, "category": category, "date": pick_date(is_late)})
    cluster_cats = ["safety"] * 4 + ["stop_condition"] * 3 + ["driver_behaviour"]
    for i in range(CLUSTER_LATE + CLUSTER_EARLY):
        late = i < CLUSTER_LATE
        cat = cluster_cats[i] if late else "safety"
        specs.append({"route": "L3", "stop": cluster_id, "category": cat, "date": pick_date(late)})
    # coverage gap complaints from the unserved zones: stop only, no line
    for stop_name, late in (("Veternik Lindje", True), ("Hajvalia Qendra", True), ("Matiçan", False)):
        specs.append({"route": "", "stop": STOP_ID[stop_name], "category": "coverage_gap", "date": pick_date(late)})

    specs.sort(key=lambda s: (s["date"], s["route"], s["stop"], s["category"]))
    langs = ["sq", "sr-Latn", "sr-Cyrl", "en"]
    rows = []
    for i, s in enumerate(specs):
        probs = _lang_probs(s["route"] or "L1")
        lang = str(rng.choice(langs, p=probs))
        stop_name, stop_sr = name_of[s["stop"]] if s["stop"] else ("", "")
        line_no = s["route"][1:] if s["route"] else ""
        text = _complaint_text(rng, s["category"], lang, line_no, stop_name, stop_sr)
        rows.append({"complaint_id": f"C{i + 1:04d}", "date": s["date"].strftime("%Y-%m-%d"), "line_id": s["route"],
                     "stop_id": s["stop"], "category": s["category"], "language": lang, "text": text})
    return pd.DataFrame(rows)


def build_zones() -> dict:
    to_m = Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True)
    to_ll = Transformer.from_crs(METRIC_CRS, "EPSG:4326", always_xy=True)
    coord = {n: (lat, lon) for n, lat, lon, _ in STOPS}
    feats = []
    for zid, name, pop, anchor, dx, dy in ZONES:
        lat, lon = coord[anchor]
        x, y = to_m.transform(lon, lat)
        ring_m = [(x + dx + px, y + dy + py) for px, py in ZONE_SHAPE]
        poly = transform(to_ll.transform, Polygon(ring_m))
        ring = [(round(lo, 6), round(la, 6)) for lo, la in poly.exterior.coords]
        feats.append({
            "type": "Feature",
            "properties": {"zone_id": zid, "name": name, "population_estimate": pop,
                           "status": "new residential zone", "built_since": 2023, "synthetic": True},
            "geometry": mapping(Polygon(ring)),
        })
    return {"type": "FeatureCollection", "name": "new_zones", "synthetic": True,
            "comment": "SYNTHETIC data for the Route Evidence Assistant demo; not real Pristina zones.",
            "features": feats}


README = """# Pristina demo data pack (SYNTHETIC)

**All files here are synthetic.** Pristina has no public GTFS feed, so this pack imitates the shape of
the sources named in the IEEE GenAI for Good use case (route and schedule data, GPS tracking, traffic
monitoring, resident complaints, new residential areas). Names of neighbourhoods and streets are real
or realistic, but every number, time, count, complaint and polygon was generated by code. Nothing here
describes the real Pristina bus network. Real data access is to be confirmed with the Mobility
Department.

Each CSV has a `synthetic` column (always `true`); the GeoJSON has a top-level `"synthetic": true`.

## How it was generated
`python -m pristina.make_data [out_dir]` (module `src/pristina/make_data.py`). Fixed seed (20261211),
no network, no wall-clock input: running it twice gives byte-identical files. The reference date of
the pack is 2026-11-30 (last complaint date).

## Files
| File | Rows | Holds |
|---|---|---|
| `routes.txt` | 8 | GTFS-style routes (lines 1-8): route_id, route_short_name, route_long_name |
| `stops.txt` | 32 | Stops around 42.66 N, 21.16 E: stop_id, stop_name (Albanian), stop_name_sr (Serbian, only for some), lat, lon |
| `trips.txt` | one weekday service | trip_id, route_id, direction_id, trip_headsign |
| `stop_times.txt` | one row per trip and stop | arrival and departure time, stop_sequence. Peak windows 06:30-09:00 and 15:30-18:00 |
| `punctuality.csv` | 96 | GPS punctuality export, one row per line and week (12 weeks from 2026-09-07): trips_observed, on_time_share (0-1), mean_delay_min |
| `traffic_counts.csv` | 1680 | Hourly vehicle counts and mean speed at 5 junctions for 14 days from 2026-11-17 |
| `complaints.csv` | 111 | Resident complaints 2026-09-01 to 2026-11-30 in Albanian (`sq`), Serbian Latin (`sr-Latn`), Serbian Cyrillic (`sr-Cyrl`) and English (`en`), linked to a line and/or a stop, with category |
| `new_zones.geojson` | 6 | New residential zones (polygons, WGS84) with `population_estimate` |

## Planted patterns (what the flag engine should find with default thresholds)
- Low punctuality (below 75 percent over the last 4 weeks): line 2 (about 62 percent) and line 7 (about 73 percent). Line 6 (about 77 percent) is a near miss and is not flagged.
- Long peak headway (above 15 minutes): line 4 (25 minutes). Line 8 is exactly 15 minutes and is not flagged.
- Complaint density per line (above 12 in the last 30 days): line 5 (16 complaints). No single stop on it passes 4.
- Complaint density per stop (above 5 in the last 30 days): stop S019 Dragodan Veri (8 complaints).
- New zones with no stop within 400 m: Z1 Veternik Jug, Z2 Hajvalia Lindje, Z3 Maticane Veri. Z4, Z5 (well served) and Z6 (about 363 m, near miss) are served.
- The Hajvalia entrance junction (J4) is slow at peak hours; this is not a flag, only data for questions.

The flag engine only prepares evidence (`review suggested`); planners decide.
"""


# ---------------------------------------------------------------- main
def main(out_dir: str | Path | None = None) -> Path:
    """Write the full synthetic pack to out_dir (default demo/pristina/data) and return the folder."""
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[2] / "demo" / "pristina" / "data"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    _write_csv(build_routes(), out / "routes.txt")
    _write_csv(build_stops(), out / "stops.txt")
    trips, times = build_trips_and_times()
    _write_csv(trips, out / "trips.txt")
    _write_csv(times, out / "stop_times.txt")
    _write_csv(build_punctuality(rng), out / "punctuality.csv")
    _write_csv(build_traffic(rng), out / "traffic_counts.csv")
    _write_csv(build_complaints(rng), out / "complaints.csv")
    (out / "new_zones.geojson").write_text(
        json.dumps(build_zones(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (out / "README.md").write_text(README, encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    folder = main(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"wrote synthetic Pristina data pack to {folder}")
