"""Build the held-out Pristina eval set: demo/pristina/heldout.csv (same columns as eval.csv).

The questions were written by looking only at the data files in demo/pristina/data. Every reference
answer below is computed directly from those files with pandas and shapely, with no call into the
project's own planner or flag code, so the numbers are independent of the system under test.
Run:  uv run --offline --frozen python tests/make_pristina_heldout.py
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.ops import transform as shp_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "demo" / "pristina" / "data"
OUT = ROOT / "demo" / "pristina" / "heldout.csv"

_TO_UTM = Transformer.from_crs(4326, 32634, always_xy=True)

routes = pd.read_csv(DATA / "routes.txt")
stops = pd.read_csv(DATA / "stops.txt")
trips = pd.read_csv(DATA / "trips.txt")
stop_times = pd.read_csv(DATA / "stop_times.txt")
punct = pd.read_csv(DATA / "punctuality.csv")
traffic = pd.read_csv(DATA / "traffic_counts.csv")
compl = pd.read_csv(DATA / "complaints.csv")
zones = json.loads((DATA / "new_zones.geojson").read_text(encoding="utf-8"))["features"]


def fmt(x: float) -> str:
    x = round(float(x), 1)
    return str(int(x)) if x == int(x) else str(x)


def haversine(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def zone_nearest(feature) -> tuple[float, float, str]:
    """(distance centroid to nearest stop, distance polygon edge to nearest stop, nearest stop name by polygon distance).

    The nearest stop to a zone is measured from the polygon (UTM 34N, metres), the natural reading of
    "nearest stop to the zone". The first version of this script used the centroid; the two readings give a
    different stop for Dardania e Re (45 m vs 55 m), see tests/audit-log.md.
    """
    g = shape(feature["geometry"])
    c = g.centroid
    by_c = min(haversine(c.y, c.x, s.stop_lat, s.stop_lon) for s in stops.itertuples())
    gm = shp_transform(_TO_UTM.transform, g)
    by_p = min((gm.distance(Point(*_TO_UTM.transform(s.stop_lon, s.stop_lat))), s.stop_name) for s in stops.itertuples())
    return by_c, by_p[0], by_p[1]


# ---------- reference values ----------
trips_l3_dir0 = int(((trips.route_id == "L3") & (trips.direction_id == 0)).sum())

mean_ot = punct.groupby("route_id").on_time_share.mean()
worst_route = mean_ot.idxmin()
worst_long = routes.set_index("route_id").loc[worst_route, "route_long_name"]
worst_dest = worst_long.split(" - ")[-1]

zone_pop_total = sum(f["properties"]["population_estimate"] for f in zones)

l7_serbian = int(((compl.line_id == "L7") & compl.language.isin(["sr-Latn", "sr-Cyrl"])).sum())

j4 = traffic[traffic.junction_id == "J4"].groupby("hour").avg_speed_kmh.mean()
j4_slowest_hour = int(j4.idxmin())

l6_trip = trips[(trips.route_id == "L6") & (trips.direction_id == 0)].trip_id.iloc[0]
l6_stops = stop_times[stop_times.trip_id == l6_trip].sort_values("stop_sequence").merge(stops, on="stop_id").stop_name.tolist()
assert set(l6_stops) == set(
    stop_times.merge(trips, on="trip_id").query("route_id == 'L6'").merge(stops, on="stop_id").stop_name
)

nov_clean = int(((compl.category == "cleanliness") & compl.date.str.startswith("2026-11")).sum())

j2_day = int(traffic[(traffic.junction_id == "J2") & (traffic.date == "2026-11-20")].vehicles.sum())

near = [zone_nearest(f) for f in zones]
far_500 = [(f["properties"]["name"], f["properties"]["population_estimate"]) for f, n in zip(zones, near) if n[0] > 500]
# the answer must not depend on centroid vs nearest vertex, so check both agree at 500 m
assert [f["properties"]["name"] for f, n in zip(zones, near) if n[0] > 500] == \
       [f["properties"]["name"] for f, n in zip(zones, near) if n[1] > 500]
far_500_count = len(far_500)
far_500_pop = sum(p for _, p in far_500)
dardania = [f for f in zones if f["properties"]["name"] == "Dardania e Re"][0]
dardania_stop = zone_nearest(dardania)[2]

trips_l7_dir0 = int(((trips.route_id == "L7") & (trips.direction_id == 0)).sum())

l6_ot_pct = punct[punct.route_id == "L6"].on_time_share.mean() * 100

l8_cats = sorted(compl[compl.line_id == "L8"].category.unique())

j3_h8 = traffic[(traffic.junction_id == "J3") & (traffic.hour == 8)].vehicles.mean()

l2_complaints = int((compl.line_id == "L2").sum())

l2_stops = stop_times.merge(trips, on="trip_id").query("route_id == 'L2'").stop_id.nunique()

l4_t = trips[(trips.route_id == "L4") & (trips.direction_id == 1)]
l4_first = stop_times[stop_times.trip_id.isin(l4_t.trip_id) & (stop_times.stop_sequence == 1)]
l4_last_dep = l4_first.departure_time.max()[:5]
l4_origin = stops.set_index("stop_id").loc[l4_first.stop_id.iloc[0], "stop_name"]
assert l4_origin == "Gërmia"

busiest = traffic.groupby("junction_name").vehicles.sum().idxmax()
assert busiest.startswith("Bulevardi Bill Clinton")

l4_t0 = trips[(trips.route_id == "L4") & (trips.direction_id == 0)]
l4_dep0 = stop_times[stop_times.trip_id.isin(l4_t0.trip_id) & (stop_times.stop_sequence == 1)].departure_time.str[:5]
l4_morning_peak = int(((l4_dep0 >= "06:30") & (l4_dep0 <= "09:00")).sum())

l7_delay = punct[punct.route_id == "L7"].mean_delay_min.mean()
stop_condition = int((compl.category == "stop_condition").sum())
albanian_share = (compl.language == "sq").mean() * 100
biggest_zone = max(zones, key=lambda f: f["properties"]["population_estimate"])["properties"]["name"]
l2_min_ot = punct[punct.route_id == "L2"].on_time_share.min() * 100
dragodan_veri = int((compl.stop_id == "S019").sum())

# ---------- questions ----------
# (id, lang, question, expected, type, source_files)
Q = [
    ("PH01", "sq", "Sa nisje ditore ka linja 3 nga Stacioni i Autobusëve drejt Veternik Qendrës, në një ditë pune?", trips_l3_dir0, "number", "trips.txt"),
    ("PH02", "sq", "Cila linjë ka respektuar orarin më keq gjatë 12 javëve të monitoruara? Më thuaj emrin e plotë të linjës.", worst_dest, "text", "punctuality.csv;routes.txt"),
    ("PH03", "sq", "Sa është popullsia e përgjithshme e vlerësuar e gjashtë zonave të reja banimi?", zone_pop_total, "number", "new_zones.geojson"),
    ("PH04", "sq", "Sa nga ankesat për linjën 7 janë shkruar në serbisht?", l7_serbian, "number", "complaints.csv"),
    ("PH05", "sq", "Në cilën orë të ditës lëviz më ngadalë trafiku, mesatarisht gjatë dy javëve, te Hyrja e Hajvalisë?", j4_slowest_hour, "number", "traffic_counts.csv"),
    ("PH06", "sq", "Radhitni stacionet ku ndalon linja 6.", ";".join(l6_stops), "list", "trips.txt;stop_times.txt;stops.txt"),
    ("PH07", "sq", "Sa ankesa për pastërtinë janë regjistruar gjatë nëntorit 2026?", nov_clean, "number", "complaints.csv"),
    ("PH08", "sq", "Sa automjete gjithsej kaluan nëpër Rrethin e Veternikut më 20 nëntor 2026?", j2_day, "number", "traffic_counts.csv"),
    ("PH09", "sq", "Sa kushton bileta e vetme në autobusët e qytetit?", "insufficient information", "insufficient", ""),
    ("PH10", "sq", "Sa nga zonat e reja të banimit e kanë stacionin më të afërt më larg se 500 metra?", far_500_count, "number", "new_zones.geojson;stops.txt"),
    ("PH11", "sr-Latn", "Koliko polazaka dnevno ima linija 7 ka Čaglavici radnim danom?", trips_l7_dir0, "number", "trips.txt"),
    ("PH12", "sr-Latn", "Koliki je prosečan procenat vožnji na vreme za liniju 6 u 12 nedelja praćenja? Odgovor daj u procentima.", fmt(l6_ot_pct), "number", "punctuality.csv"),
    ("PH13", "sr-Latn", "Navedi sve vrste pritužbi koje su građani podneli za liniju 8.", ";".join(l8_cats), "list", "complaints.csv"),
    ("PH14", "sr-Latn", "Koliko ukupno stanovnika živi u novim zonama čija je najbliža stanica udaljena više od 500 m?", far_500_pop, "number", "new_zones.geojson;stops.txt"),
    ("PH15", "sr-Latn", "Koja je stanica najbliža novoj zoni Dardania e Re?", dardania_stop, "text", "new_zones.geojson;stops.txt"),
    ("PH16", "sr-Cyrl", "Колико је возила у просеку прошло кроз раскрсницу Булевар Бил Клинтон - Фехми Агани између 8 и 9 часова?", fmt(j3_h8), "number", "traffic_counts.csv"),
    ("PH17", "sr-Cyrl", "Колико је укупно притужби поднето за линију 2?", l2_complaints, "number", "complaints.csv"),
    ("PH18", "sr-Cyrl", "Колико станица има линија 2?", l2_stops, "number", "trips.txt;stop_times.txt"),
    ("PH19", "sr-Cyrl", "У колико часова полази последњи аутобус линије 4 из Гермије?", l4_last_dep, "text", "trips.txt;stop_times.txt;stops.txt"),
    ("PH20", "sr-Cyrl", "Колико путника дневно превезе линија 1?", "insufficient information", "insufficient", ""),
    ("PH21", "en", "Which junction was the busiest by total vehicles over the two weeks of counts?", "Bill Clinton", "text", "traffic_counts.csv"),
    ("PH22", "en", "How many line 4 buses leave Sheshi Nëna Terezë between 06:30 and 09:00 on a weekday?", l4_morning_peak, "number", "trips.txt;stop_times.txt"),
    ("PH23", "en", "Averaged over the monitored weeks, how many minutes late is a line 7 bus?", fmt(l7_delay), "number", "punctuality.csv"),
    ("PH24", "en", "How many complaints are about the condition of stops?", stop_condition, "number", "complaints.csv"),
    ("PH25", "en", "What percentage of all complaints were written in Albanian?", fmt(albanian_share), "number", "complaints.csv"),
    ("PH26", "en", "Which new residential zone has the most people living in it?", biggest_zone, "text", "new_zones.geojson"),
    ("PH27", "en", "What was the worst weekly on-time percentage recorded for line 2?", fmt(l2_min_ot), "number", "punctuality.csv"),
    ("PH28", "en", "How many complaints have been filed about the Dragodan Veri stop?", dragodan_veri, "number", "complaints.csv"),
    ("PH29", "en", "How many buses are in the fleet and how old is the average vehicle?", "insufficient information", "insufficient", ""),
    ("PH30", "en", "What was the average on-time share of line 5 during 2025?", "insufficient information", "insufficient", ""),
]
assert "Bill Clinton" in busiest

if __name__ == "__main__":
    with OUT.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "lang", "question", "expected_answer", "answer_type", "source_files"])
        for row in Q:
            w.writerow(row)
    for row in Q:
        print(row[0], row[1], row[3], "|", row[4])
    print("wrote", OUT, len(Q), "questions")
