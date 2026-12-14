"""Build a HELD-OUT synthetic competition folder: same layout as tests/fixtures/hard, different content.

    python tests/make_fixture_heldout.py tests/fixtures/heldout

Why: the "hard" fixture drove rule fixes, so its score is self-fitted. This one uses other cities (Tirana,
Novi Sad, Lviv, Bitola), other numbers, other source documents (Serbian Cyrillic note, Ukrainian xlsx with
Ukrainian headers, a Ukrainian PDF with no-break-space thousands, Macedonian note with dot thousands, Albanian
CSV, two GeoJSON layers) and other question phrasings, in en, sq, sr, uk and mk. It was written without
reading the cityqa rules. All reference answers are COMPUTED here from the generated data.
Question language and type are written to tests/fixtures/heldout_meta.csv (outside the data folder).
Deterministic: fixed seed. All content is invented.
"""
from __future__ import annotations

import csv
import json
import random
import sys
import zipfile
from collections import Counter, OrderedDict
from pathlib import Path

import openpyxl
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import transform as shp_transform

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdfgen import PdfBuilder  # noqa: E402
from make_fixture_hard import ABSTAIN, Qs, comma_dec, cyr_font, n0, n1, uk_int, write_lines  # noqa: E402

SEED = 7

SRC_TI_EN = "SRC_ti11en"   # Tirana mobility brief (PDF, English, with a table)
SRC_NS_SR = "SRC_ns12sr"   # Novi Sad transit notice (.md, Serbian Cyrillic)
SRC_TI_SQ = "SRC_ti13sq"   # Tirana bicycle counters (csv, Albanian headers, ';')
SRC_TI_ST = "SRC_ti14st"   # Tirana bus stops (GeoJSON)
SRC_NS_BK = "SRC_ns15bk"   # Novi Sad bike lanes (GeoJSON, lines)
SRC_LV_XL = "SRC_lv16xl"   # Lviv building register (xlsx, Ukrainian headers)
SRC_LV_UK = "SRC_lv17uk"   # Lviv energy report (PDF, Ukrainian)
SRC_BT_MK = "SRC_bt18mk"   # Bitola green note (.md, Macedonian)
SRC_BT_GC = "SRC_bt19gc"   # Bitola green layer (GeoJSON)

_TO_UTM = Transformer.from_crs(4326, 32634, always_xy=True)   # all four cities lie in UTM zone 34N


def geom_of(kind: str, pts):
    return Polygon(pts) if kind == "poly" else LineString(pts)


def metric(kind: str, pts):
    return shp_transform(_TO_UTM.transform, geom_of(kind, pts))


def nbsp_int(x: int) -> str:
    return f"{x:,}".replace(",", " ")


def dot_int(x: int) -> str:
    return f"{x:,}".replace(",", ".")


# ---------------------------------------------------------------- data model

def build_world(rng: random.Random) -> dict:
    w: dict = {}
    # Tirana mobility brief
    w["lines"] = OrderedDict([
        (2, {"km": 11.2, "stops": 21, "trips": 96}),
        (5, {"km": 8.7, "stops": 16, "trips": 142}),
        (8, {"km": 14.9, "stops": 26, "trips": 78}),
        (11, {"km": 6.3, "stops": 12, "trips": 188}),
        (14, {"km": 19.6, "stops": 33, "trips": 54}),
    ])
    w["rid20"], w["rid22"] = 28400, 37900
    w["parking"] = 3150
    w["bike20"], w["bike22"] = 17.9, 26.4
    w["fleet"] = 112

    # Tirana bicycle counters (14 days)
    counters = {"Ura e Tabakëve": (310, 520), "Bulevardi Dëshmorët e Kombit": (420, 760), "Parku i Madh": (150, 410)}
    days = [f"2023-05-{d:02d}" for d in range(1, 15)]
    cnt = []
    for d in days:
        for name, (lo, hi) in counters.items():
            cnt.append({"date": d, "counter": name, "bikes": rng.randint(lo, hi)})
    w["counts"] = cnt
    means = {n: sum(c["bikes"] for c in cnt if c["counter"] == n) / len(days) for n in counters}
    vals = sorted(means.values())
    assert vals[-1] > vals[-2] * 1.02

    # Tirana stops around Skanderbeg Square
    names = ["Sheshi Skënderbej", "Kinostudio", "Stadiumi Air Albania", "Porta Veriore", "Tirana e Re", "Ish-Blloku", "Kopshti Zoologjik",
             "Liqeni Artificial", "Don Bosko", "Selita", "Komuna e Parisit", "Fabrika e Sheqerit", "Kashar", "Yzberisht", "Laprakë", "21 Dhjetori"]
    stops = []
    for i, nm in enumerate(names):
        ls = sorted(rng.sample([2, 5, 8, 11, 14], rng.choice([1, 2, 2, 3])))
        stops.append({"id": f"T{i + 1:02d}", "name": nm, "lines": ls,
                      "lon": round(19.800 + rng.uniform(0, 0.040), 5), "lat": round(41.310 + rng.uniform(0, 0.030), 5)})
    w["stops"] = stops
    w["center"] = (19.8189, 41.3275)   # lon, lat of Skanderbeg Square
    w["radius"] = 1200

    # Novi Sad bike lanes
    lanes = []
    surfaces = ["asphalt"] * 4 + ["paving"] * 2 + ["gravel"]
    lane_names = ["Dunavska staza", "Bulevar Evrope lane", "Futoski put lane", "Liman path", "Kej route", "Petrovaradin link", "Sajlovo track"]
    for i, (nm, sf) in enumerate(zip(lane_names, surfaces), 1):
        lon, lat = 19.80 + rng.uniform(0, 0.06), 45.24 + rng.uniform(0, 0.03)
        pts = [(lon, lat)]
        for _ in range(rng.randint(3, 4)):
            lon += rng.uniform(0.002, 0.008)
            lat += rng.uniform(-0.002, 0.003)
            pts.append((lon, lat))
        lanes.append({"id": f"K{i}", "name": nm, "surface": sf, "pts": [(round(a, 6), round(b, 6)) for a, b in pts]})
    w["lanes"] = lanes

    # Lviv building register
    spec = ([(f"Школа № {n}", "Школа") for n in (12, 24, 37, 52)] + [("Гімназія № 8", "Школа"), ("Ліцей № 3", "Школа")]
            + [(f"Дитячий садок № {n}", "Дитячий садок") for n in (6, 14, 29, 41)]
            + [("Міська лікарня № 5", "Лікарня"), ("Пологовий будинок № 1", "Лікарня")]
            + [("Ратуша (адміністрація)", "Адмінбудівля"), ("Центр адміністративних послуг", "Адмінбудівля")]
            + [("Бібліотека імені Франка", "Бібліотека"), ("Дитяча бібліотека", "Бібліотека")])
    area_rng = {"Школа": (2100, 5400), "Дитячий садок": (600, 1500), "Лікарня": (5200, 12500), "Адмінбудівля": (1300, 4600), "Бібліотека": (800, 2400)}
    blds = []
    for name, typ in spec:
        lo, hi = area_rng[typ]
        area = int(round(rng.randint(lo, hi), -1))
        h20 = rng.randint(105, 215)
        h23 = round(h20 * rng.uniform(0.68, 0.96))
        blds.append({"name": name, "type": typ, "year": rng.randint(1948, 2015), "area": area, "h20": h20, "h23": h23})
    for b in blds:
        if b["name"] == "Бібліотека імені Франка":
            b.update(area=2840, h23=118, h20=152)
    h23s = [b["h23"] for b in blds]
    assert h23s.count(max(h23s)) == 1, "pick another SEED: tie in the highest heat use"
    w["blds"] = blds
    measures = ["Заміна вікон", "Утеплення даху", "Теплова помпа", "Утеплення фасаду"]
    w["retro"] = [{"building": rng.choice(blds)["name"], "measure": measures[i % 4] if i < 8 else rng.choice(measures),
                   "year": rng.randint(2020, 2023), "cost": int(round(rng.randint(250000, 3500000), -3)),
                   "savings": round(rng.uniform(10, 120), 1)} for i in range(9)]
    w["tariff"] = 1840
    w["el21"], w["el23"] = 11.6, 13.1   # GWh

    # Bitola green cadastre
    parks = [("Park Magnolija", 21.335, 41.030, 0.0090, 0.0060, "Centar"), ("Park Dragor", 21.350, 41.040, 0.0050, 0.0035, "Sever"),
             ("Park Heraklea", 21.320, 41.020, 0.0140, 0.0045, "Jug"), ("Park Pelister", 21.360, 41.025, 0.0040, 0.0030, "Centar"),
             ("Park Kej", 21.340, 41.045, 0.0065, 0.0050, "Sever")]
    feats = []
    for i, (nm, lon, lat, dx, dy, d) in enumerate(parks, 1):
        feats.append({"id": f"B{i}", "name": nm, "type": "park", "district": d, "trees": rng.randint(180, 1300), "kind": "poly",
                      "pts": [(lon, lat), (lon + dx, lat), (lon + dx, lat + dy), (lon, lat + dy), (lon, lat)]})
    dists = ["Sever", "Sever", "Sever", "Centar", "Jug", "Jug"]
    for i, d in enumerate(dists, 1):
        lon, lat = 21.31 + rng.uniform(0, 0.07), 41.01 + rng.uniform(0, 0.04)
        pts = [(lon, lat)]
        for _ in range(rng.randint(2, 3)):
            lon += rng.uniform(0.002, 0.006)
            lat += rng.uniform(-0.002, 0.003)
            pts.append((lon, lat))
        feats.append({"id": f"A{i}", "name": f"Alley {i}", "type": "alley", "district": d, "trees": rng.randint(30, 260), "kind": "line",
                      "pts": [(round(a, 6), round(b, 6)) for a, b in pts]})
    w["green"] = feats
    w["bt21"], w["bt22"], w["bt25"] = 920, 1340, 2100
    w["bt_budget"] = 1.85
    return w


# ---------------------------------------------------------------- source writers

def make_pdf_tirana(path: Path, w: dict) -> None:
    L = w["lines"]
    doc = PdfBuilder()
    p1 = doc.new_page()
    write_lines(p1, [
        ("Tirana Urban Mobility Brief 2022", 16),
        ("Overview", 12),
        ("This brief reports on public transport, parking and cycling in Tirana for the period 2020 to 2022. "
         "Figures come from operator logs and municipal registers.", 10),
        (f"Mean daily bus ridership was {n0(w['rid20'])} passengers in 2020 and {n0(w['rid22'])} passengers in 2022.", 10),
        (f"The municipality managed {n0(w['parking'])} paid parking spaces in 2022. The bus fleet counted {w['fleet']} vehicles.", 10),
        (f"The dedicated cycling network measured {w['bike20']} km at the end of 2020 and {w['bike22']} km at the end of 2022.", 10),
    ], "helv", 90)
    p2 = doc.new_page()
    y = write_lines(p2, [("Bus network", 12), ("Table 1 gives route length, number of stops and the number of daily trips for each of the five main lines.", 10)], "helv", 90)
    y += 10
    rows = [["Line", "Route length (km)", "Stops", "Daily trips"]] + [[str(k), str(v["km"]), str(v["stops"]), str(v["trips"])] for k, v in L.items()]
    widths, rh, x0 = [60, 120, 70, 100], 24, 72
    tot = sum(widths)
    for i in range(len(rows) + 1):
        p2.draw_line((x0, y + i * rh), (x0 + tot, y + i * rh), width=0.8)
    xs = [x0]
    for wd in widths:
        xs.append(xs[-1] + wd)
    for x in xs:
        p2.draw_line((x, y), (x, y + len(rows) * rh), width=0.8)
    for ri, row in enumerate(rows):
        for ci, cell in enumerate(row):
            p2.insert_text((xs[ci] + 6, y + ri * rh + 16), cell, fontsize=10, fontname="hebo" if ri == 0 else "helv")
    p3 = doc.new_page()
    write_lines(p3, [("Scope", 12), ("All series in this brief end in 2022. A follow-up edition will cover 2023 and 2024.", 10)], "helv", 90)
    doc.save(path)


def make_note_ns(path: Path) -> None:
    path.write_text(
        "# Обавештење Градског саобраћајног предузећа Нови Сад\n\n"
        "Датум: 8. фебруар 2024.\n\n"
        "- Цена појединачне карте у градском превозу повећава се са 80 на 95 динара од 1. марта 2024. године.\n"
        "- Предузеће тренутно располаже са 214 аутобуса, од којих је 38 на електрични погон.\n"
        "- Линија 11 ће у вршном периоду саобраћати на сваких 12 минута.\n"
        "- Ноћна линија N2 вози једном на сат између 23:00 и 04:00.\n\n"
        "За све остале информације путници могу позвати центар за кориснике.\n", encoding="utf-8")


def make_counters_csv(path: Path, w: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["Data", "Numëruesi", "Biçikleta"])
        for c in w["counts"]:
            wr.writerow([c["date"], c["counter"], c["bikes"]])


def make_stops_geojson(path: Path, w: dict) -> None:
    feats = [{"type": "Feature", "id": s["id"], "properties": {"name": s["name"], "lines": ", ".join(str(x) for x in s["lines"])},
              "geometry": {"type": "Point", "coordinates": [s["lon"], s["lat"]]}} for s in w["stops"]]
    path.write_text(json.dumps({"type": "FeatureCollection", "name": "tirana_bus_stops", "features": feats}, ensure_ascii=False), encoding="utf-8")


def make_lanes_geojson(path: Path, w: dict) -> None:
    feats = [{"type": "Feature", "id": l["id"], "properties": {"name": l["name"], "surface": l["surface"]},
              "geometry": {"type": "LineString", "coordinates": [list(p) for p in l["pts"]]}} for l in w["lanes"]]
    path.write_text(json.dumps({"type": "FeatureCollection", "name": "novi_sad_bike_lanes", "features": feats}, ensure_ascii=False), encoding="utf-8")


def make_register_xlsx(path: Path, w: dict) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Реєстр"
    ws.append(["Реєстр комунальних будівель Львова, 2023"])
    ws.append(["Назва", "Тип", "Рік побудови", "Опалювана площа (м²)", "Теплоспоживання 2020 (кВт·год/м²)", "Теплоспоживання 2023 (кВт·год/м²)"])
    for b in w["blds"]:
        ws.append([b["name"], b["type"], b["year"], b["area"], b["h20"], b["h23"]])
    ws2 = wb.create_sheet("Заходи")
    ws2.append(["Заклад", "Захід", "Рік", "Вартість (грн)", "Економія (МВт·год/рік)"])
    for r in w["retro"]:
        ws2.append([r["building"], r["measure"], r["year"], r["cost"], r["savings"]])
    wb.save(path)


def make_pdf_lviv(path: Path, w: dict) -> None:
    doc = PdfBuilder()
    doc.add_font("cyr", cyr_font())
    p1 = doc.new_page()
    write_lines(p1, [
        ("Звіт про енергоспоживання бюджетних закладів Львова, 2023", 16),
        ("1. Основні показники", 12),
        (f"У реєстр включено {len(w['blds'])} закладів: школи, дитячі садки, лікарні, адміністративні будівлі та бібліотеки.", 10),
        (f"Середній тариф на теплову енергію у 2023 році становив {nbsp_int(w['tariff'])} грн за МВт·год.", 10),
        (f"Споживання електроенергії бюджетними закладами у 2021 році становило {comma_dec(w['el21'])} ГВт·год, "
         f"а у 2023 році - {comma_dec(w['el23'])} ГВт·год.", 10),
        ("Опалювальний сезон 2023 року тривав 183 доби.", 10),
    ], "cyr", 80)
    doc.save(path)


def make_note_bt(path: Path, w: dict) -> None:
    path.write_text(
        "Белешка за зелените површини на Општина Битола\n\n"
        "Зелениот катастар за 2022 година ги опфаќа паркови и дрвореди во три населби.\n"
        f"Буџетот за одржување на зеленилото во 2022 година изнесува {comma_dec(w['bt_budget'], 2)} милиони евра.\n"
        f"Во 2021 година се засадени {dot_int(w['bt21'])} дрвја, а во 2022 година се засадени {dot_int(w['bt22'])} дрвја.\n"
        f"За 2025 година е планирано садење на {dot_int(w['bt25'])} дрвја.\n", encoding="utf-8")


def make_green_geojson(path: Path, w: dict) -> None:
    feats = []
    for f in w["green"]:
        geom = ({"type": "Polygon", "coordinates": [[list(p) for p in f["pts"]]]} if f["kind"] == "poly"
                else {"type": "LineString", "coordinates": [list(p) for p in f["pts"]]})
        feats.append({"type": "Feature", "id": f["id"], "properties": {"name": f["name"], "type": f["type"], "district": f["district"], "trees": f["trees"]},
                      "geometry": geom})
    path.write_text(json.dumps({"type": "FeatureCollection", "name": "bitola_green_cadastre", "features": feats}, ensure_ascii=False), encoding="utf-8")


def make_sources(tmp: Path, w: dict) -> list[Path]:
    tmp.mkdir(parents=True, exist_ok=True)
    files = {
        SRC_TI_EN: tmp / f"{SRC_TI_EN}__tirana_mobility_brief_2022.pdf",
        SRC_NS_SR: tmp / f"{SRC_NS_SR}__gsp_novi_sad_obavestenje.md",
        SRC_TI_SQ: tmp / f"{SRC_TI_SQ}__tirana_numeruesit_biciklete.csv",
        SRC_TI_ST: tmp / f"{SRC_TI_ST}__tirana_bus_stops.geojson",
        SRC_NS_BK: tmp / f"{SRC_NS_BK}__novi_sad_bike_lanes.geojson",
        SRC_LV_XL: tmp / f"{SRC_LV_XL}__lviv_reiestr_budivel.xlsx",
        SRC_LV_UK: tmp / f"{SRC_LV_UK}__lviv_energy_report_uk.pdf",
        SRC_BT_MK: tmp / f"{SRC_BT_MK}__bitola_zelenilo_beleska.md",
        SRC_BT_GC: tmp / f"{SRC_BT_GC}__bitola_green_cadastre.geojson",
    }
    make_pdf_tirana(files[SRC_TI_EN], w)
    make_note_ns(files[SRC_NS_SR])
    make_counters_csv(files[SRC_TI_SQ], w)
    make_stops_geojson(files[SRC_TI_ST], w)
    make_lanes_geojson(files[SRC_NS_BK], w)
    make_register_xlsx(files[SRC_LV_XL], w)
    make_pdf_lviv(files[SRC_LV_UK], w)
    make_note_bt(files[SRC_BT_MK], w)
    make_green_geojson(files[SRC_BT_GC], w)
    return list(files.values())


# ---------------------------------------------------------------- questions (answers computed from the data)

def build_questions(w: dict) -> tuple[Qs, dict[str, tuple[str, str]]]:
    q = Qs()
    meta: dict[str, tuple[str, str]] = {}   # qid -> (language, type)

    def add(domain, lang, qtype, text, srcs, answer, ev):
        q.add(domain, qtype, text, srcs, answer, ev)
        meta[q.rows[-1]["ID"]] = (lang, qtype)

    L, blds, stops, green = w["lines"], w["blds"], w["stops"], w["green"]
    xl = lambda i: f"Реєстр!A{i + 3}:F{i + 3}"

    # ===== TRANSPORT =====
    add("transport", "en", "lookup_text", "How many paid parking spaces did Tirana manage in 2022?", [SRC_TI_EN], f"Tirana managed {n0(w['parking'])} paid parking spaces in 2022.",
        [(SRC_TI_EN, "p. 1", f"{n0(w['parking'])} paid parking spaces in 2022")])
    grow = round(w["bike22"] - w["bike20"], 1)
    add("transport", "en", "text_calc", "By how many kilometres did the cycling network in Tirana grow between the end of 2020 and the end of 2022?", [SRC_TI_EN],
        f"The cycling network grew by {grow} km.", [(SRC_TI_EN, "p. 1", f"{w['bike20']} km in 2020 and {w['bike22']} km in 2022")])
    top = max(L.items(), key=lambda kv: kv[1]["trips"])
    add("transport", "en", "table_extreme", "Which of the five bus lines in the Tirana brief makes the most trips per day, and how many?", [SRC_TI_EN],
        f"Line {top[0]} makes the most daily trips, {top[1]['trips']}.", [(SRC_TI_EN, "p. 2 (Table 1)", f"Line {top[0]} daily trips {top[1]['trips']}")])
    cn = w["counts"]
    ura = sum(c["bikes"] for c in cn if c["counter"] == "Ura e Tabakëve")
    add("transport", "sq", "table_sum_filter", "Sa biçikleta janë numëruar gjithsej te Ura e Tabakëve gjatë 14 ditëve të të dhënave?", [SRC_TI_SQ],
        f"Te Ura e Tabakëve u numëruan {n0(ura)} biçikleta gjithsej.", [(SRC_TI_SQ, "rows 2-43", "sum of Biçikleta where Numëruesi == Ura e Tabakëve")])
    names = sorted({c["counter"] for c in cn})
    mean = {n: sum(c["bikes"] for c in cn if c["counter"] == n) / 14 for n in names}
    best = max(mean, key=mean.get)
    add("transport", "sq", "table_extreme", "Cili numërues ka mesataren ditore më të lartë të biçikletave dhe sa është ajo?", [SRC_TI_SQ],
        f"{best} ka mesataren më të lartë, {n1(mean[best])} biçikleta në ditë.", [(SRC_TI_SQ, "rows 2-43", f"mean of Biçikleta for {best}")])
    add("transport", "sr", "lookup_text", "Колика је нова цена појединачне карте у градском превозу у Новом Саду од 1. марта 2024?", [SRC_NS_SR],
        "Нова цена појединачне карте је 95 динара.", [(SRC_NS_SR, "line 1", "повећава се са 80 на 95 динара од 1. марта 2024.")])
    add("transport", "sr", "lookup_text", "Koliko autobusa novosadskog GSP-a vozi na električni pogon?", [SRC_NS_SR],
        "38 autobusa je na električni pogon.", [(SRC_NS_SR, "line 2", "214 аутобуса, од којих је 38 на електрични погон")])
    asph = [l for l in w["lanes"] if l["surface"] == "asphalt"]
    tl = sum(metric("line", l["pts"]).length for l in asph)
    add("transport", "en", "spatial_length_sum", "What is the total length in kilometres of the bike lanes with an asphalt surface in the Novi Sad layer?", [SRC_NS_BK],
        f"The asphalt bike lanes are {tl / 1000:.2f} km long in total.", [(SRC_NS_BK, "features " + ", ".join(l["id"] for l in asph), f"sum of LineString lengths {tl:.0f} m (UTM 34N)")])
    cx, cy = _TO_UTM.transform(*w["center"])
    dists = [(Point(*_TO_UTM.transform(s["lon"], s["lat"])).distance(Point(cx, cy)), s) for s in stops]
    ds = sorted(d for d, _ in dists)
    k = next(k for k in (6, 5, 7, 4, 8, 9, 3) if ds[k] - ds[k - 1] > 100)   # a radius with a clear gap on both sides
    w["radius"] = int(round((ds[k] + ds[k - 1]) / 2, -1))
    near = [s for d, s in dists if d <= w["radius"]]
    assert len(near) == k and all(abs(d - w["radius"]) > 40 for d, _ in dists)
    add("transport", "en", "spatial_radius_count", f"How many bus stops in the Tirana stop layer lie within {n0(w['radius'])} metres of Skanderbeg Square (41.3275 N, 19.8189 E)?", [SRC_TI_ST],
        f"{len(near)} stops lie within {n0(w['radius'])} m of Skanderbeg Square.", [(SRC_TI_ST, "features " + ", ".join(s["id"] for s in near), f"distance in UTM 34N <= {w['radius']} m")])
    add("transport", "sr", "trap_not_in_sources", "Kolika je cena mesečne pretplatne karte za studente u Novom Sadu?", [SRC_NS_SR], ABSTAIN,
        [(SRC_NS_SR, "all", "the notice gives only the single fare")])
    add("transport", "en", "trap_year_outside", "What was the mean daily bus ridership in Tirana in 2024?", [SRC_TI_EN], ABSTAIN,
        [(SRC_TI_EN, "p. 3", "all series end in 2022")])

    # ===== ENERGY =====
    add("energy", "uk", "lookup_text", "Який середній тариф на теплову енергію у Львові у 2023 році за звітом?", [SRC_LV_UK],
        f"Середній тариф становив {nbsp_int(w['tariff'])} грн за МВт·год.", [(SRC_LV_UK, "p. 1", f"{nbsp_int(w['tariff'])} грн за МВт·год")])
    sch = sum(b["area"] for b in blds if b["type"] == "Школа")
    add("energy", "uk", "table_sum_filter", "Яка загальна опалювана площа всіх шкіл у реєстрі будівель, у квадратних метрах?", [SRC_LV_XL],
        f"Загальна опалювана площа шкіл становить {n0(sch)} м².", [(SRC_LV_XL, "Реєстр!A3:F8", "sum of Опалювана площа where Тип == Школа")])
    up = (w["el23"] - w["el21"]) / w["el21"] * 100
    add("energy", "uk", "text_pct_change", "На скільки відсотків зросло споживання електроенергії бюджетними закладами між 2021 і 2023 роками?", [SRC_LV_UK],
        f"Споживання електроенергії зросло на {up:.1f}%.", [(SRC_LV_UK, "p. 1", f"{comma_dec(w['el21'])} ГВт·год у 2021, {comma_dec(w['el23'])} ГВт·год у 2023")])
    hosp = [b for b in blds if b["type"] == "Лікарня"]
    hm = sum(b["h23"] for b in hosp) / len(hosp)
    add("energy", "en", "table_mean", "What is the average 2023 heat use in kWh/m2 of the buildings of type Лікарня (hospitals) in the Lviv register?", [SRC_LV_XL],
        f"The hospitals averaged {hm:.1f} kWh/m2 in 2023.", [(SRC_LV_XL, "Реєстр", f"mean Теплоспоживання 2023 over {len(hosp)} hospitals")])
    hi = max(range(len(blds)), key=lambda i: blds[i]["h23"])
    add("energy", "en", "table_extreme", "Which building in the Lviv register had the highest heat use per square metre in 2023, and what was the value?", [SRC_LV_XL],
        f"{blds[hi]['name']} had the highest 2023 heat use, {blds[hi]['h23']} kWh/m2.", [(SRC_LV_XL, xl(hi), f"{blds[hi]['name']} 2023 = {blds[hi]['h23']}")])
    lib = next(b for b in blds if b["name"] == "Бібліотека імені Франка")
    mwh = lib["area"] * lib["h23"] / 1000
    cost = mwh * w["tariff"]
    add("energy", "en", "two_source", "Using the 2023 average heat tariff from the Ukrainian report and the heated area and 2023 heat use of the Franko Library in the register, "
        "what did the library's heating cost in 2023, in hryvnia?", [SRC_LV_UK, SRC_LV_XL],
        f"About {n0(cost)} UAH ({mwh:.2f} MWh at {n0(w['tariff'])} UAH per MWh).",
        [(SRC_LV_UK, "p. 1", f"тариф {nbsp_int(w['tariff'])} грн за МВт·год"), (SRC_LV_XL, xl(blds.index(lib)), f"area {lib['area']} m2, 2023 use {lib['h23']} kWh/m2")])
    add("energy", "en", "trap_not_in_sources", "How many tonnes of CO2 did the Lviv city hospital emit through heating in 2023?", [SRC_LV_XL, SRC_LV_UK], ABSTAIN,
        [(SRC_LV_XL, "Реєстр", "no emissions column")])

    # ===== GREENERY =====
    add("greenery", "mk", "lookup_text", "Колкав е буџетот за одржување на зеленилото во Битола во 2022 година?", [SRC_BT_MK],
        f"Буџетот е {comma_dec(w['bt_budget'], 2)} милиони евра.", [(SRC_BT_MK, "line 3", f"{comma_dec(w['bt_budget'], 2)} милиони евра")])
    diff = w["bt22"] - w["bt21"]
    add("greenery", "mk", "text_calc", "Колку повеќе дрвја се засадени во 2022 година отколку во 2021 година?", [SRC_BT_MK],
        f"Во 2022 се засадени {diff} повеќе дрвја ({dot_int(w['bt22'])} наспроти {dot_int(w['bt21'])}).", [(SRC_BT_MK, "line 4", f"{dot_int(w['bt21'])} и {dot_int(w['bt22'])} дрвја")])
    parks = [f for f in green if f["type"] == "park"]
    ar = sorted(((metric("poly", f["pts"]).area, f) for f in parks), key=lambda t: -t[0])
    assert ar[0][0] > ar[1][0] * 1.05
    add("greenery", "en", "spatial_area_max", "Which park in the Bitola green cadastre covers the largest area, and how many hectares is it?", [SRC_BT_GC],
        f"{ar[0][1]['name']} is the largest, about {ar[0][0] / 10000:.1f} ha.", [(SRC_BT_GC, f"feature {ar[0][1]['id']}", f"area {ar[0][0] / 10000:.1f} ha (UTM 34N)")])
    al = [f for f in green if f["type"] == "alley" and f["district"] == "Sever"]
    tl2 = sum(metric("line", f["pts"]).length for f in al)
    add("greenery", "en", "spatial_length_sum", "What is the combined length in metres of the tree alleys located in the Sever district of the Bitola cadastre?", [SRC_BT_GC],
        f"The alleys in Sever are {tl2:.0f} m long in total.", [(SRC_BT_GC, "features " + ", ".join(f["id"] for f in al), f"sum of lengths {tl2:.0f} m")])
    pt = sum(f["trees"] for f in parks)
    add("greenery", "mk", "table_sum_filter", "Колку дрвја вкупно се евидентирани во сите паркови во зелениот катастар на Битола?", [SRC_BT_GC],
        f"Во парковите се евидентирани {n0(pt)} дрвја.", [(SRC_BT_GC, "features " + ", ".join(f["id"] for f in parks), "sum of trees where type == park")])
    add("greenery", "mk", "trap_not_in_sources", "Која е просечната висина на дрвјата во паркот Магнолија?", [SRC_BT_GC, SRC_BT_MK], ABSTAIN,
        [(SRC_BT_GC, "properties", "features carry name, type, district and trees only")])
    return q, meta


# ---------------------------------------------------------------- output

def main(out: Path) -> None:
    rng = random.Random(SEED)
    w = build_world(rng)
    out.mkdir(parents=True, exist_ok=True)
    files = make_sources(out / "_build", w)
    with zipfile.ZipFile(out / "SourceMaterials.json", "w", zipfile.ZIP_DEFLATED) as z:   # a zip with a .json name, like the real data
        for p in files:
            z.write(p, f"SourceMaterials/{p.name}")
    for p in files:
        p.unlink()
    (out / "_build").rmdir()

    qs, meta = build_questions(w)
    rows = qs.rows
    with (out / "Test.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["ID", "Domain", "Question", "Source_IDs"])
        for r in rows:
            wr.writerow([r["ID"], r["Domain"], r["Question"], r["Source_IDs"]])
    with (out / "Train.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["ID", "Domain", "Question", "Source_IDs", "Answer", "Evidence"])
        for r in rows:
            wr.writerow([r["ID"], r["Domain"], r["Question"], r["Source_IDs"], r["Answer"], r["Evidence"]])
    with (out / "SourceManifest.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["Source_ID", "File_Name", "Publisher", "Licence"])
        for p in files:
            wr.writerow([p.name.split("__")[0], p.name, "synthetic", "CC-BY-4.0"])
    sample = ["# GenAI for Good submission", ""]
    for r in rows:
        sample += [f"## {r['ID']}", "", "Answer text here.", "", "### Evidence", "", "- SRC_x | p. 1 | claim", ""]
    (out / "SampleSubmission.md").write_text("\n".join(sample), encoding="utf-8")
    with (out.parent / "heldout_meta.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["ID", "lang", "type"])
        for r in rows:
            wr.writerow([r["ID"], *meta[r["ID"]]])

    print(f"held-out fixture written to {out}: {len(files)} sources, {len(rows)} questions")
    c = Counter((meta[r["ID"]][1].split("_")[0]) for r in rows)
    print("types:", dict(c), "languages:", dict(Counter(meta[r["ID"]][0] for r in rows)))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/heldout"))
