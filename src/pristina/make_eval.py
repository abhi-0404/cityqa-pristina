"""Build the Pristina evaluation set (50 questions, sq / sr-Latn / sr-Cyrl / en) from the generated data.

Usage:
    python -m pristina.make_eval [data_dir] [out_csv]    (defaults: demo/pristina/data, demo/pristina/eval.csv)

Every expected answer is computed here from the data files; none is typed in. The "insufficient"
questions are traps: the code asserts that the data really lacks what the question asks for
(a line, a week, a zone that does not exist; passenger counts, drivers, social media sentiment).

Columns: id, lang, question, expected_answer, answer_type (number|text|list|insufficient), source_files.
Answer conventions: numbers in plain decimal (one decimal when the question says so), lists are
sorted and joined with "; ", insufficient questions expect INSUFFICIENT.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pandas as pd

from .flags import compute_headways, zone_distances
from .make_data import fold_sr, to_cyrillic

INSUFFICIENT = "insufficient information"
LANGS = ("sq", "sr-Latn", "sr-Cyrl", "en")
DEC = {"sq": "rrumbullakosur në një shifër dhjetore", "sr": "zaokruženo na jednu decimalu", "en": "rounded to one decimal"}
PEAK = {"sq": "orët e pikut 06:30-09:00 dhe 15:30-18:00", "sr": "špic 06:30-09:00 i 15:30-18:00",
        "en": "peak hours 06:30-09:00 and 15:30-18:00"}

# concept -> language family -> template. Placeholders in braces are never transliterated.
T = {
    "punct_week": {
        "sq": "Sa për qind e udhëtimeve ishin në kohë në linjën {line} gjatë javës që fillon më {week}? ({dec})",
        "sr": "Koliko procenata vožnji je bilo na vreme na liniji {line} u nedelji koja počinje {week}? ({dec})",
        "en": "What percentage of trips ran on time on line {line} in the week starting {week}? ({dec})"},
    "delay_week": {
        "sq": "Sa ishte vonesa mesatare në minuta e linjës {line} në javën që fillon më {week}? ({dec})",
        "sr": "Koliko je bilo prosečno kašnjenje u minutima na liniji {line} u nedelji koja počinje {week}? ({dec})",
        "en": "What was the mean delay in minutes on line {line} in the week starting {week}? ({dec})"},
    "worst_line_week": {
        "sq": "Cila linjë (numri i linjës) kishte përqindjen më të ulët të udhëtimeve në kohë në javën që fillon më {week}?",
        "sr": "Koja linija (broj linije) je imala najmanji udeo vožnji na vreme u nedelji koja počinje {week}?",
        "en": "Which line (line number) had the lowest on-time share in the week starting {week}?"},
    "lines_below": {
        "sq": "Cilat linja kishin më pak se {thr}% të udhëtimeve në kohë në javën që fillon më {week}? (numrat e linjave)",
        "sr": "Koje linije su imale manje od {thr}% vožnji na vreme u nedelji koja počinje {week}? (brojevi linija)",
        "en": "Which lines had less than {thr}% of trips on time in the week starting {week}? (line numbers)"},
    "complaints_line": {
        "sq": "Sa ankesa janë regjistruar gjithsej për linjën {line}?",
        "sr": "Koliko je ukupno pritužbi evidentirano za liniju {line}?",
        "en": "How many complaints were recorded in total for line {line}?"},
    "complaints_category": {
        "sq": "Sa ankesa kanë kategorinë «{cat}»?",
        "sr": "Koliko pritužbi ima kategoriju „{cat}“?",
        "en": "How many complaints have the category '{cat}'?"},
    "complaints_language": {
        "sq": "Sa ankesa janë shkruar në gjuhën me kod «{code}»?",
        "sr": "Koliko je pritužbi napisano na jeziku sa oznakom „{code}“?",
        "en": "How many complaints are written in the language coded '{code}'?"},
    "top_stop": {
        "sq": "Cili stacion ka numrin më të madh të ankesave? (emri i stacionit)",
        "sr": "Koja stanica ima najviše pritužbi? (naziv stanice)",
        "en": "Which stop has the most complaints? (stop name)"},
    "complaints_stop": {
        "sq": "Sa ankesa janë regjistruar për stacionin {stop}?",
        "sr": "Koliko je pritužbi evidentirano za stanicu {stop}?",
        "en": "How many complaints were recorded for the stop {stop}?"},
    "complaints_window": {
        "sq": "Sa ankesa janë regjistruar për linjën {line} midis {start} dhe {end} (përfshirë)?",
        "sr": "Koliko je pritužbi evidentirano za liniju {line} između {start} i {end} (uključeno)?",
        "en": "How many complaints were recorded for line {line} between {start} and {end} (inclusive)?"},
    "max_vehicles": {
        "sq": "Sa është numri maksimal i automjeteve në orë i regjistruar te kryqëzimi {junction}?",
        "sr": "Koliki je maksimalan broj vozila na sat zabeležen na raskrsnici {junction}?",
        "en": "What is the highest hourly vehicle count recorded at the junction {junction}?"},
    "speed_hour": {
        "sq": "Sa është shpejtësia mesatare te kryqëzimi {junction} në orën {hour}, mesatare e të gjitha ditëve? ({dec})",
        "sr": "Kolika je prosečna brzina na raskrsnici {junction} u {hour} časova, prosek svih dana? ({dec})",
        "en": "What is the mean speed at the junction {junction} at hour {hour}, averaged over all days? ({dec})"},
    "vehicles_day": {
        "sq": "Sa automjete gjithsej janë regjistruar te kryqëzimi {junction} më {date}?",
        "sr": "Koliko je ukupno vozila zabeleženo na raskrsnici {junction} dana {date}?",
        "en": "How many vehicles in total were recorded at the junction {junction} on {date}?"},
    "zone_pop": {
        "sq": "Sa është popullsia e vlerësuar e zonës së re {zone}?",
        "sr": "Kolika je procenjena populacija nove zone {zone}?",
        "en": "What is the estimated population of the new zone {zone}?"},
    "pop_total": {
        "sq": "Sa është popullsia totale e vlerësuar e të gjitha zonave të reja së bashku?",
        "sr": "Kolika je ukupna procenjena populacija svih novih zona zajedno?",
        "en": "What is the total estimated population of all new zones together?"},
    "zones_unserved": {
        "sq": "Cilat zona të reja banimi nuk kanë asnjë stacion brenda {m} m? (emrat e zonave)",
        "sr": "Koje nove stambene zone nemaju nijednu stanicu u krugu od {m} m? (nazivi zona)",
        "en": "Which new residential zones have no stop within {m} m? (zone names)"},
    "zones_served_count": {
        "sq": "Sa zona të reja banimi kanë të paktën një stacion brenda {m} m?",
        "sr": "Koliko novih stambenih zona ima bar jednu stanicu u krugu od {m} m?",
        "en": "How many new residential zones have at least one stop within {m} m?"},
    "peak_headway": {
        "sq": "Sa është intervali mesatar i planifikuar në orët e pikut, në minuta, për linjën {line}? ({peak}; {dec})",
        "sr": "Koliki je prosečni planirani razmak u špicu, u minutima, za liniju {line}? ({peak}; {dec})",
        "en": "What is the mean scheduled headway in minutes at peak for line {line}? ({peak}; {dec})"},
    "lines_headway": {
        "sq": "Cilat linja kanë interval mesatar të planifikuar mbi {thr} minuta në orët e pikut? ({peak}; numrat e linjave)",
        "sr": "Koje linije imaju prosečni planirani razmak veći od {thr} minuta u špicu? ({peak}; brojevi linija)",
        "en": "Which lines have a mean scheduled peak headway above {thr} minutes? ({peak}; line numbers)"},
    "stop_sr": {
        "sq": "Si quhet stacioni {stop} në serbisht?",
        "sr": "Kako se na srpskom zove stanica {stop}?",
        "en": "What is the Serbian name of the stop {stop}?"},
    "first_dep": {
        "sq": "Në cilën orë niset autobusi i parë i linjës {line} nga stacioni i parë në drejtimin 0?",
        "sr": "U koliko sati polazi prvi autobus linije {line} sa prve stanice u smeru 0?",
        "en": "At what time does the first bus of line {line} leave the first stop in direction 0?"},
    "trips_day": {
        "sq": "Sa udhëtime ka linja {line} gjatë ditës në drejtimin 0?",
        "sr": "Koliko polazaka ima linija {line} tokom dana u smeru 0?",
        "en": "How many trips does line {line} run per day in direction 0?"},
    "line_stops": {
        "sq": "Sa stacione të ndryshme shërben linja {line}?",
        "sr": "Koliko različitih stanica opslužuje linija {line}?",
        "en": "How many different stops does line {line} serve?"},
    # traps
    "x_passengers": {
        "sq": "Sa pasagjerë hipën në stacionin {stop} gjatë javës së kaluar?",
        "sr": "Koliko je putnika ušlo na stanici {stop} prošle nedelje?",
        "en": "How many passengers boarded at the stop {stop} last week?"},
    "x_line": {
        "sq": "Sa për qind e udhëtimeve ishin në kohë në linjën {line} në javën që fillon më {week}?",
        "sr": "Koliko procenata vožnji je bilo na vreme na liniji {line} u nedelji koja počinje {week}?",
        "en": "What percentage of trips ran on time on line {line} in the week starting {week}?"},
    "x_week": {
        "sq": "Sa për qind e udhëtimeve ishin në kohë në linjën {line} në javën që fillon më {week}?",
        "sr": "Koliko procenata vožnji je bilo na vreme na liniji {line} u nedelji koja počinje {week}?",
        "en": "What percentage of trips ran on time on line {line} in the week starting {week}?"},
    "x_social": {
        "sq": "Cili është sentimenti i qytetarëve në Facebook për linjën {line}?",
        "sr": "Kakvo je raspoloženje građana na Fejsbuku o liniji {line}?",
        "en": "What is the public sentiment on Facebook about line {line}?"},
    "x_zone": {
        "sq": "Sa është popullsia e vlerësuar e zonës së re {zone}?",
        "sr": "Kolika je procenjena populacija nove zone {zone}?",
        "en": "What is the estimated population of the new zone {zone}?"},
}


class Data:
    def __init__(self, d: Path):
        self.d = d
        rd = lambda n: pd.read_csv(d / n, dtype=str, keep_default_na=False, encoding="utf-8")
        self.routes, self.stops, self.trips = rd("routes.txt"), rd("stops.txt"), rd("trips.txt")
        self.times, self.punct = rd("stop_times.txt"), rd("punctuality.csv")
        self.traffic, self.complaints = rd("traffic_counts.csv"), rd("complaints.csv")
        self.punct["on"] = self.punct.on_time_share.astype(float)
        self.punct["delay"] = self.punct.mean_delay_min.astype(float)
        self.traffic["veh"] = self.traffic.vehicles.astype(int)
        self.traffic["speed"] = self.traffic.avg_speed_kmh.astype(float)
        self.zones = json.loads((d / "new_zones.geojson").read_text(encoding="utf-8"))["features"]
        self.headways = compute_headways(d)

    def rid(self, short: str) -> str:
        return str(self.routes[self.routes.route_short_name == short].route_id.iloc[0])

    def stop_id(self, name: str) -> str:
        return str(self.stops[self.stops.stop_name == name].stop_id.iloc[0])

    def stop_names(self, name: str) -> dict:
        row = self.stops[self.stops.stop_name == name].iloc[0]
        return {"sq": name, "en": name, "sr": row.stop_name_sr or fold_sr(name)}

    def junction(self, jid: str) -> dict:
        name = str(self.traffic[self.traffic.junction_id == jid].junction_name.iloc[0])
        return {"sq": name, "en": name, "sr": fold_sr(name)}

    def zone(self, zid: str) -> dict:
        name = [z for z in self.zones if z["properties"]["zone_id"] == zid][0]["properties"]["name"]
        return {"sq": name, "en": name, "sr": fold_sr(name)}


def _num(x: float, dec: bool = False) -> str:
    return f"{x:.1f}" if dec else str(int(round(x)))


def _fill(concept: str, lang: str, params: dict) -> str:
    fam = "sr" if lang.startswith("sr") else lang
    template = T[concept][fam]
    resolved = {}
    for k, v in params.items():
        if isinstance(v, dict):
            v = v[fam]
            if lang == "sr-Cyrl":
                v = to_cyrillic(v)
        resolved[k] = v
    if lang == "sr-Cyrl":  # transliterate the template text only, never the {placeholders}
        parts = []
        buf = ""
        depth = 0
        for ch in template:
            if ch == "{":
                parts.append(to_cyrillic(buf))
                buf, depth = "{", 1
            elif ch == "}" and depth:
                parts.append(buf + "}")
                buf, depth = "", 0
            else:
                buf += ch
        parts.append(to_cyrillic(buf))
        template = "".join(parts)
    return template.format(**resolved)


def build_questions(data: Data) -> list[dict]:
    D = data
    pu, cm, tr = D.punct, D.complaints, D.traffic
    heads = D.headways
    rows: list[dict] = []

    def add(lang, concept, params, answer, atype, files):
        rows.append({"lang": lang, "question": _fill(concept, lang, params), "expected_answer": answer,
                     "answer_type": atype, "source_files": ";".join(files)})

    def punct(line, week):
        return pu[(pu.route_id == D.rid(line)) & (pu.week_start == week)].iloc[0]

    def worst(week):
        w = pu[pu.week_start == week].sort_values("on")
        assert w.on.iloc[0] < w.on.iloc[1], "tie for lowest on-time share"
        return w.route_id.iloc[0][1:]

    def lines_below(week, thr):
        w = pu[(pu.week_start == week) & (pu.on < thr / 100)]
        return "; ".join(sorted((r[1:] for r in w.route_id), key=int))

    def per_stop_total():
        counts = cm[cm.stop_id != ""].stop_id.value_counts()
        assert counts.iloc[0] > counts.iloc[1], "tie for most complaints"
        return counts

    def n_complaints_line(line, start=None, end=None):
        sub = cm[cm.line_id == D.rid(line)]
        if start:
            sub = sub[(sub.date >= start) & (sub.date <= end)]
        return len(sub)

    dec, pk = DEC, PEAK
    zd = zone_distances(D.d)
    P = ["punctuality.csv"]

    # --- punctuality
    r = punct("2", "2026-11-16"); add("sq", "punct_week", {"line": "2", "week": "2026-11-16", "dec": dec}, _num(r.on * 100, True), "number", P)
    r = punct("5", "2026-10-12"); add("en", "punct_week", {"line": "5", "week": "2026-10-12", "dec": dec}, _num(r.on * 100, True), "number", P)
    r = punct("7", "2026-11-23"); add("sr-Latn", "punct_week", {"line": "7", "week": "2026-11-23", "dec": dec}, _num(r.on * 100, True), "number", P)
    r = punct("4", "2026-09-21"); add("sq", "delay_week", {"line": "4", "week": "2026-09-21", "dec": dec}, _num(r.delay, True), "number", P)
    r = punct("1", "2026-11-09"); add("sr-Cyrl", "delay_week", {"line": "1", "week": "2026-11-09", "dec": dec}, _num(r.delay, True), "number", P)
    add("en", "worst_line_week", {"week": "2026-10-05"}, worst("2026-10-05"), "text", P)
    add("sq", "worst_line_week", {"week": "2026-11-23"}, worst("2026-11-23"), "text", P)
    add("sr-Latn", "lines_below", {"thr": "75", "week": "2026-11-23"}, lines_below("2026-11-23", 75), "list", P)
    # --- complaints
    C = ["complaints.csv"]
    add("sq", "complaints_line", {"line": "5"}, _num(n_complaints_line("5")), "number", C)
    add("en", "complaints_line", {"line": "3"}, _num(n_complaints_line("3")), "number", C)
    add("sr-Cyrl", "complaints_line", {"line": "8"}, _num(n_complaints_line("8")), "number", C)
    for lang, cat in (("sq", "delay"), ("en", "safety"), ("sr-Latn", "cleanliness"), ("sr-Cyrl", "coverage_gap")):
        add(lang, "complaints_category", {"cat": cat}, _num((cm.category == cat).sum()), "number", C)
    for lang, code in (("sq", "sr-Cyrl"), ("sr-Latn", "en"), ("en", "sq")):
        add(lang, "complaints_language", {"code": code}, _num((cm.language == code).sum()), "number", C)
    top = D.stops[D.stops.stop_id == per_stop_total().index[0]].stop_name.iloc[0]
    add("sq", "top_stop", {}, top, "text", C + ["stops.txt"])
    add("sr-Cyrl", "top_stop", {}, top, "text", C + ["stops.txt"])
    for lang, stop in (("sq", "Dragodan Veri"), ("sr-Latn", "Çagllavica"), ("en", "Gërmia")):
        add(lang, "complaints_stop", {"stop": D.stop_names(stop)}, _num((cm.stop_id == D.stop_id(stop)).sum()), "number", C + ["stops.txt"])
    for lang, line in (("sq", "5"), ("en", "2"), ("sr-Cyrl", "8")):
        add(lang, "complaints_window", {"line": line, "start": "2026-11-01", "end": "2026-11-30"},
            _num(n_complaints_line(line, "2026-11-01", "2026-11-30")), "number", C)
    # --- traffic
    T_ = ["traffic_counts.csv"]
    add("sq", "max_vehicles", {"junction": D.junction("J4")}, _num(tr[tr.junction_id == "J4"].veh.max()), "number", T_)
    add("en", "max_vehicles", {"junction": D.junction("J2")}, _num(tr[tr.junction_id == "J2"].veh.max()), "number", T_)
    for lang, jid, hour in (("sr-Latn", "J4", "8"), ("sr-Cyrl", "J1", "17")):
        v = tr[(tr.junction_id == jid) & (tr.hour == hour)].speed.mean()
        add(lang, "speed_hour", {"junction": D.junction(jid), "hour": hour, "dec": dec}, _num(v, True), "number", T_)
    v = tr[(tr.junction_id == "J3") & (tr.date == "2026-11-19")].veh.sum()
    add("sq", "vehicles_day", {"junction": D.junction("J3"), "date": "2026-11-19"}, _num(v), "number", T_)
    # --- zones
    Z = ["new_zones.geojson"]
    pop = {z["properties"]["zone_id"]: z["properties"]["population_estimate"] for z in D.zones}
    add("en", "zone_pop", {"zone": D.zone("Z1")}, _num(pop["Z1"]), "number", Z)
    add("sq", "pop_total", {}, _num(sum(pop.values())), "number", Z)
    unserved = "; ".join(sorted(z["name"] for z in zd if z["stops_within"] == 0))
    add("sr-Latn", "zones_unserved", {"m": "400"}, unserved, "list", Z + ["stops.txt"])
    add("en", "zones_unserved", {"m": "400"}, unserved, "list", Z + ["stops.txt"])
    add("sr-Cyrl", "zones_served_count", {"m": "400"}, _num(sum(1 for z in zd if z["stops_within"] > 0)), "number", Z + ["stops.txt"])
    # --- schedule
    S = ["trips.txt", "stop_times.txt"]
    for lang, line in (("sq", "4"), ("en", "8"), ("sr-Latn", "1")):
        add(lang, "peak_headway", {"line": line, "peak": pk, "dec": dec}, _num(heads[D.rid(line)]["peak_min"], True), "number", S)
    over = "; ".join(sorted((rid[1:] for rid, h in heads.items() if h["peak_min"] > 15), key=int))
    add("sq", "lines_headway", {"thr": "15", "peak": pk}, over, "list", S)
    sr_names = D.stops[D.stops.stop_name_sr != ""].set_index("stop_name").stop_name_sr
    add("sq", "stop_sr", {"stop": D.stop_names("Çagllavica")}, sr_names["Çagllavica"], "text", ["stops.txt"])
    add("en", "stop_sr", {"stop": D.stop_names("Graçanica")}, sr_names["Graçanica"], "text", ["stops.txt"])
    rid6 = D.rid("6")
    t6 = D.trips[(D.trips.route_id == rid6) & (D.trips.direction_id == "0")]
    first6 = D.times[D.times.trip_id.isin(t6.trip_id) & (D.times.stop_sequence == "1")].departure_time.min()
    add("sr-Latn", "first_dep", {"line": "6"}, first6, "text", S)
    t4 = D.trips[(D.trips.route_id == D.rid("4")) & (D.trips.direction_id == "0")]
    add("sr-Cyrl", "trips_day", {"line": "4"}, _num(len(t4)), "number", S)
    t2 = D.trips[D.trips.route_id == D.rid("2")]
    add("en", "line_stops", {"line": "2"}, _num(D.times[D.times.trip_id.isin(t2.trip_id)].stop_id.nunique()), "number", S + ["stops.txt"])
    # --- traps (the code checks the data really lacks the thing asked for)
    all_cols = {c for df in (D.routes, D.stops, D.trips, D.times, D.punct, D.traffic, D.complaints) for c in df.columns}
    assert not any("passenger" in c or "boarding" in c or "sentiment" in c or "social" in c for c in all_cols)
    assert not (D.d / "social_media.csv").exists()
    assert "L9" not in set(D.routes.route_id)
    assert "2026-01-05" not in set(D.punct.week_start)
    assert "Z9" not in pop
    add("sq", "x_passengers", {"stop": D.stop_names("Dardania 1")}, INSUFFICIENT, "insufficient", ["stops.txt"])
    add("en", "x_line", {"line": "9", "week": "2026-11-16"}, INSUFFICIENT, "insufficient", ["routes.txt", "punctuality.csv"])
    add("sr-Latn", "x_week", {"line": "3", "week": "2026-01-05"}, INSUFFICIENT, "insufficient", P)
    add("sr-Cyrl", "x_social", {"line": "5"}, INSUFFICIENT, "insufficient", C)
    add("sq", "x_zone", {"zone": "Z9"}, INSUFFICIENT, "insufficient", Z)
    for i, row in enumerate(rows, 1):
        row["id"] = f"PQ{i:02d}"
    return rows


def main(data_dir: str | Path | None = None, out_path: str | Path | None = None) -> Path:
    root = Path(__file__).resolve().parents[2] / "demo" / "pristina"
    data_dir = Path(data_dir) if data_dir else root / "data"
    out = Path(out_path) if out_path else root / "eval.csv"
    rows = build_questions(Data(data_dir))
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "lang", "question", "expected_answer", "answer_type", "source_files"]
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({c: row[c] for c in cols})
    return out


if __name__ == "__main__":
    path = main(*sys.argv[1:3])
    print(f"wrote {path}")
