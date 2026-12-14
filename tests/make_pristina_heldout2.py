"""Build the SECOND blind held-out question set for the Pristina planner demo.

    uv run --offline --frozen python tests/make_pristina_heldout2.py

Writes demo/pristina/heldout2.csv with the columns id, lang, question, expected_answer, answer_type,
source_files (same layout as heldout.csv). 30 questions: 10 Albanian (sq), 5 Serbian Latin (sr-Latn),
5 Serbian Cyrillic (sr-Cyrl), 10 English (en); 5 of them cannot be answered from the data (the correct
behaviour is to abstain).

Every reference answer is computed here from the synthetic data files in demo/pristina/data with pandas
and shapely (distances in metres in EPSG:32634, UTM zone 34N). Nothing numeric is typed twice.
Deterministic: no randomness other than a fixed-seed shuffle of the row order.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.ops import transform as shp_transform
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "demo" / "pristina" / "data"
OUT = ROOT / "demo" / "pristina" / "heldout2.csv"
ABSTAIN = "The provided sources do not contain enough information to answer this question."
COLUMNS = ["id", "lang", "question", "expected_answer", "answer_type", "source_files"]


def fmt(x: float, d: int = 1) -> str:
    s = f"{x:.{d}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def main(out: Path = OUT) -> None:
    complaints = pd.read_csv(DATA / "complaints.csv", dtype=str, keep_default_na=False)
    punct = pd.read_csv(DATA / "punctuality.csv")
    traffic = pd.read_csv(DATA / "traffic_counts.csv")
    stops = pd.read_csv(DATA / "stops.txt")
    stop_times = pd.read_csv(DATA / "stop_times.txt")
    trips = pd.read_csv(DATA / "trips.txt")
    zones = json.loads((DATA / "new_zones.geojson").read_text(encoding="utf-8"))

    to_m = Transformer.from_crs(4326, 32634, always_xy=True)
    stops["x"], stops["y"] = to_m.transform(stops.stop_lon.values, stops.stop_lat.values)
    by_name = stops.set_index("stop_name")

    def dist_m(a: str, b: str) -> float:
        return float(np.hypot(by_name.x[a] - by_name.x[b], by_name.y[a] - by_name.y[b]))

    # zone polygons in metres and their distance to the nearest stop
    zone_rows = []
    for f in zones["features"]:
        poly = shp_transform(lambda x, y, z=None: to_m.transform(x, y), shape(f["geometry"]))
        d = min(poly.distance(Point(x, y)) for x, y in zip(stops.x, stops.y))
        zone_rows.append({"name": f["properties"]["name"], "pop": f["properties"]["population_estimate"], "d": d})

    def no_border(values, threshold: float, margin: float = 20.0) -> None:
        for v in values:
            assert abs(v - threshold) > margin, f"value {v:.1f} too close to threshold {threshold}"

    rows: list[dict] = []

    def add(lang: str, question: str, expected: str, kind: str, files: str) -> None:
        rows.append({"lang": lang, "question": question, "expected_answer": expected, "answer_type": kind,
                     "source_files": files})

    # ------------------------------------------------------------------ Albanian (10)
    n_clean = int((complaints.category == "cleanliness").sum())
    add("sq", "Sa ankesa janë regjistruar me kategorinë 'cleanliness' (pastërtia)?", str(n_clean), "number", "complaints.csv")

    l3 = punct[punct.route_id == "L3"].on_time_share.mean() * 100
    add("sq", "Sa është përqindja mesatare e udhëtimeve në kohë për linjën 3, mesatarja e 12 javëve në të dhënat e saktësisë?",
        fmt(l3), "number", "punctuality.csv")

    j2 = traffic[(traffic.junction_id == "J2") & (traffic.date == "2026-11-20")].vehicles.sum()
    add("sq", "Sa automjete janë numëruar gjithsej në kryqëzimin J2 (Rrethi i Veternikut) më 20 nëntor 2026?",
        str(int(j2)), "number", "traffic_counts.csv")

    dists = [dist_m("Sheshi Nëna Terezë", n) for n in stops.stop_name if n != "Sheshi Nëna Terezë"]
    no_border(dists, 900)
    within = sum(1 for d in dists if d <= 900)
    add("sq", "Sa stacione të tjera ndodhen brenda 900 metrash nga stacioni Sheshi Nëna Terezë?",
        str(within), "number", "stops.txt")

    cnt = complaints[complaints.stop_id != ""].groupby("stop_id").size().sort_values(ascending=False)
    assert cnt.iloc[0] > cnt.iloc[1], "tie for most complaints per stop"
    top_stop = stops.set_index("stop_id").stop_name[cnt.index[0]]
    add("sq", "Cili stacion ka marrë më shumë ankesa gjithsej (sipas stop_id te ankesat)?",
        top_stop, "text", "complaints.csv;stops.txt")

    no_border([z["d"] for z in zone_rows], 600)
    unserved = [z["name"] for z in zone_rows if z["d"] > 600]
    add("sq", "Cilat zona të reja banimi nuk kanë asnjë stacion brenda 600 metrash nga kufiri i tyre?",
        "; ".join(unserved), "list", "new_zones.geojson;stops.txt")

    add("sq", "Sa kushton bileta mujore për autobusët e Prishtinës?", ABSTAIN, "insufficient", "routes.txt")
    add("sq", "Sa aksidente janë regjistruar te kryqëzimi Sheshi Nëna Terezë gjatë tetorit 2026?", ABSTAIN, "insufficient",
        "traffic_counts.csv")

    oct_freq = complaints[(complaints.category == "frequency") & complaints.date.between("2026-10-01", "2026-10-31")]
    add("sq", "Sa ankesa me kategorinë 'frequency' janë regjistruar në tetor 2026?", str(len(oct_freq)), "number",
        "complaints.csv")

    first = stop_times[stop_times.stop_sequence == 1].merge(trips, on="trip_id")
    l4 = first[(first.route_id == "L4") & (first.direction_id == 0)]
    assert not l4.departure_time.isin(["07:00:00", "09:00:00"]).any()
    n_l4 = int(((l4.departure_time >= "07:00:00") & (l4.departure_time < "09:00:00")).sum())
    add("sq", "Sa udhëtime të linjës 4 në drejtimin 0 fillojnë midis orës 07:00 dhe 09:00?", str(n_l4), "number",
        "trips.txt;stop_times.txt")

    # ------------------------------------------------------------------ Serbian Latin (5)
    l7 = complaints[(complaints.line_id == "L7") & complaints.language.isin(["sr-Latn", "sr-Cyrl"])]
    add("sr-Latn", "Koliko je žalbi na srpskom jeziku (latinicom i ćirilicom zajedno) zabeleženo za liniju 7?",
        str(len(l7)), "number", "complaints.csv")

    low7 = punct[punct.route_id == "L7"].on_time_share.min() * 100
    add("sr-Latn", "Koliki je najniži nedeljni udeo vožnji na vreme na liniji 7, u procentima?", fmt(low7), "number",
        "punctuality.csv")

    j5 = traffic[(traffic.junction_id == "J5") & (traffic.date == "2026-11-17") & traffic.hour.isin([7, 8, 9])].vehicles.sum()
    add("sr-Latn", "Koliko je ukupno vozila prebrojano na raskrsnici J5 (Kalabria - Bregu i Diellit) dana 17. novembra 2026. u časovima 7, 8 i 9?",
        str(int(j5)), "number", "traffic_counts.csv")

    others = {n: dist_m("QKUK Spitali", n) for n in stops.stop_name if n != "QKUK Spitali"}
    ordered = sorted(others.items(), key=lambda kv: kv[1])
    assert ordered[1][1] - ordered[0][1] > 20, "nearest stop too close to a tie"
    add("sr-Latn", "Koja stanica je najbliža stanici QKUK Spitali (Klinički centar), ne računajući nju samu?",
        ordered[0][0], "text", "stops.txt")

    add("sr-Latn", "Koliko autobusa ima u voznom parku na liniji 6?", ABSTAIN, "insufficient", "routes.txt")

    # ------------------------------------------------------------------ Serbian Cyrillic (5)
    ov2 = complaints[(complaints.line_id == "L2") & (complaints.category == "overcrowding")]
    add("sr-Cyrl", "Колико је притужби у категорији 'overcrowding' евидентирано за линију 2?", str(len(ov2)), "number",
        "complaints.csv")

    share_delay = (complaints.category == "delay").mean() * 100
    add("sr-Cyrl", "Колики је удео притужби у категорији 'delay' у односу на све притужбе, у процентима?",
        fmt(share_delay), "number", "complaints.csv")

    d12 = dist_m("Sheshi Nëna Terezë", "Stacioni i Autobusëve")
    add("sr-Cyrl", "Колико је растојање у метрима између станица 'Sheshi Nëna Terezë' и 'Stacioni i Autobusëve'?",
        str(int(round(d12))), "number", "stops.txt")

    no_border([z["d"] for z in zone_rows], 700)
    pop_served = sum(z["pop"] for z in zone_rows if z["d"] <= 700)
    add("sr-Cyrl", "Колики је укупан процењени број становника нових стамбених зона које имају станицу на мање од 700 метара од границе зоне?",
        str(pop_served), "number", "new_zones.geojson;stops.txt")

    add("sr-Cyrl", "Колико путника дневно превезе линија 3?", ABSTAIN, "insufficient", "routes.txt")

    # ------------------------------------------------------------------ English (10)
    share_sq = (complaints.language == "sq").mean() * 100
    add("en", "What percentage of all complaints are written in Albanian?", fmt(share_sq), "number", "complaints.csv")

    per_line = complaints[complaints.line_id != ""].groupby("line_id").size().sort_values()
    assert per_line.iloc[0] < per_line.iloc[1], "tie for fewest complaints"
    add("en", "Which line number has the fewest complaints in total?", per_line.index[0].lstrip("L"), "number",
        "complaints.csv")

    l4o = punct[(punct.route_id == "L4") & punct.week_start.between("2026-10-01", "2026-10-31")].trips_observed.sum()
    add("en", "How many trips were observed in total on line 4 in the weeks starting in October 2026?", str(int(l4o)),
        "number", "punctuality.csv")

    j4 = traffic[(traffic.junction_id == "J4") & traffic.hour.isin([7, 8])].avg_speed_kmh.mean()
    add("en", "What is the mean average speed in km/h at junction J4 (Hajvalia entrance) during hours 7 and 8, over all 14 days?",
        fmt(j4), "number", "traffic_counts.csv")

    tot = traffic.groupby("junction_name").vehicles.sum().sort_values(ascending=False)
    assert tot.iloc[0] > tot.iloc[1] * 1.05
    assert tot.index[0].startswith("Bulevardi Bill Clinton")
    add("en", "Which junction has the highest total vehicle count over the 14 days of data?", "Bill Clinton", "text",
        "traffic_counts.csv")

    hr = traffic[traffic.junction_id == "J4"].groupby("hour").vehicles.sum().sort_values(ascending=False)
    assert hr.iloc[0] > hr.iloc[1] * 1.005
    add("en", "At junction J4 (Hajvalia entrance), which hour of the day has the highest total vehicle count summed over all days?",
        str(int(hr.index[0])), "number", "traffic_counts.csv")

    big = complaints.groupby("category").size()
    cats = sorted(big[big > 20].index, key=lambda c: -big[c])
    add("en", "Which complaint categories have more than 20 complaints?", "; ".join(cats), "list", "complaints.csv")

    t7 = stop_times[stop_times.trip_id == "L7_0_0545"].sort_values("stop_sequence")

    def mins(t: str) -> float:
        h, m, s = (int(v) for v in t.split(":"))
        return h * 60 + m + s / 60

    run7 = mins(t7.arrival_time.iloc[-1]) - mins(t7.departure_time.iloc[0])
    add("en", "What is the scheduled running time in minutes of trip L7_0_0545, from departure at its first stop to arrival at its last stop?",
        fmt(run7), "number", "stop_times.txt")

    delay2 = punct[(punct.route_id == "L2") & (punct.week_start == "2026-11-02")].mean_delay_min.iloc[0]
    add("en", "What was the mean delay in minutes on line 2 in the week starting 2026-11-02?", fmt(delay2), "number",
        "punctuality.csv")

    add("en", "What was the average on-time share of line 4 in June 2025?", ABSTAIN, "insufficient", "punctuality.csv")

    # ------------------------------------------------------------------ write
    rng = random.Random(20261213)
    rng.shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["id"] = f"PX{i:02d}"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    assert len(rows) == 30
    langs = {l: sum(1 for r in rows if r["lang"] == l) for l in ("sq", "sr-Latn", "sr-Cyrl", "en")}
    assert langs == {"sq": 10, "sr-Latn": 5, "sr-Cyrl": 5, "en": 10}, langs
    kinds = {k: sum(1 for r in rows if r["answer_type"] == k) for k in ("number", "text", "list", "insufficient")}
    assert kinds["insufficient"] == 5
    print(f"wrote {out} ({len(rows)} questions)")
    print("by language:", langs)
    print("by answer type:", kinds)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
