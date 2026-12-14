"""Build a HARD synthetic competition folder that mimics the Zindi "GenAI for Good: Cities Edition" data.

    python tests/make_fixture_hard.py tests/fixtures/hard

Same layout as make_fixture.py (Train.csv, Test.csv, SampleSubmission.md, SourceManifest.csv and a zip of
sources saved under a .json name), but with 9 mixed sources in four languages for Pristina (transport),
Rivne (buildings and energy) and Skopje (urban greenery), and 30 questions whose reference answers are
COMPUTED here from the generated data (nothing numeric is typed twice). Deterministic: fixed seed.

All content is invented; it imitates the shape of municipal documents, not any real publication.
"""
from __future__ import annotations

import csv
import json
import random
import sys
import textwrap
import zipfile
from collections import Counter, OrderedDict
from pathlib import Path

import openpyxl
from pyproj import Transformer
from shapely.geometry import LineString, Polygon
from shapely.ops import transform as shp_transform

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdfgen import PdfBuilder, PageBuilder  # noqa: E402

SEED = 20240611
ABSTAIN = "The provided sources do not contain enough information to answer this question."

SRC_EN = "SRC_pr01tr"      # English transport report (PDF)
SRC_UK = "SRC_rv02uk"      # Ukrainian energy audit (PDF)
SRC_SQ = "SRC_pr03sq"      # Albanian municipal note (.md)
SRC_MK = "SRC_sk04mk"      # Macedonian green cadastre note (.txt)
SRC_XLS = "SRC_rv05xl"     # building register (xlsx)
SRC_FLEET = "SRC_pr06fl"   # fleet register (csv, ';' and decimal commas)
SRC_GREEN = "SRC_sk07gc"   # green cadastre layer (GeoJSON)
SRC_CJ = "SRC_rv08cj"      # CityJSON buildings
SRC_STOPS = "SRC_pr09bs"   # bus stop layer (GeoJSON)

FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


# ---------------------------------------------------------------- helpers

def n0(x: float) -> str:
    return f"{x:,.0f}"


def n1(x: float) -> str:
    return f"{x:,.1f}"


def uk_int(x: int) -> str:
    """Ukrainian style thousands separator: 1 250."""
    return f"{x:,}".replace(",", " ")


def comma_dec(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def cyr_font() -> str:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return p
    raise SystemExit("no TrueType font with Cyrillic glyphs found; add one to FONT_CANDIDATES")


def write_lines(page: PageBuilder, lines: list[tuple[str, int]], fontname: str, width: int, x: float = 72, y: float = 72) -> float:
    """lines: (text, fontsize). Wraps long paragraphs, returns the next free y."""
    for text, size in lines:
        if not text:
            y += 8
            continue
        for part in textwrap.wrap(text, width=width if size <= 11 else int(width * 0.7)) or [""]:
            page.insert_text((x, y), part, fontsize=size, fontname=fontname)
            y += size + 5
        y += 3
    return y


class Qs:
    """Collects questions and prints a summary by type."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.counters: Counter = Counter()

    def add(self, domain: str, qtype: str, text: str, srcs: list[str], answer: str, evidence: list[tuple[str, str, str]]) -> None:
        prefix = {"transport": "TR", "energy": "EN", "greenery": "GR"}[domain]
        self.counters[domain] += 1
        qid = f"Q_{prefix}_{self.counters[domain]:03d}"
        ev = "; ".join(f"{s} | {loc} | {claim}" for s, loc, claim in evidence)
        self.rows.append({"ID": qid, "Domain": domain, "Question": text, "Source_IDs": ", ".join(srcs),
                          "Answer": answer, "Evidence": ev, "type": qtype})


# ---------------------------------------------------------------- data model

def build_world(rng: random.Random) -> dict:
    w: dict = {}

    # ---- Pristina transport report constants
    w["routes"] = OrderedDict([
        (1, {"km": 9.8, "stops": 18, "headway": 6}),
        (4, {"km": 12.4, "stops": 23, "headway": 8}),
        (7, {"km": 15.1, "stops": 27, "headway": 12}),
        (9, {"km": 7.6, "stops": 14, "headway": 15}),
        (12, {"km": 18.3, "stops": 31, "headway": 20}),
    ])
    w["rid19"], w["rid23"] = 41200, 52700
    w["line4_weekday"] = 6300
    w["subsidy22"], w["subsidy23"] = 3.8, 4.6

    # ---- fleet register
    props = ["Electric"] * 16 + ["Hybrid"] * 10 + ["CNG"] * 4 + ["Diesel"] * 30
    rng.shuffle(props)
    lines = [1, 4, 7, 9, 12]
    buses = []
    for i, p in enumerate(props):
        buses.append({"id": f"B-{2001 + i}", "line": lines[i % 5] if i < 55 else rng.choice(lines), "prop": p,
                      "year": rng.randint(2009, 2023), "seats": rng.choice([38, 45, 52, 90]),
                      "km": round(rng.uniform(21000, 78000), 1)})
    rng.shuffle(buses)
    for i, b in enumerate(buses):
        b["id"] = f"B-{2001 + i}"
    assert len({b["km"] for b in buses}) == len(buses)
    w["buses"] = buses

    # ---- bus stops (Pristina)
    stop_names = ["Qendra", "Sheshi Nena Tereze", "Arberia", "Dardania", "Ulpiana", "Kalabria", "Veternik", "Mati 1",
                  "Lakrishta", "Fakulteti Teknik", "Stacioni i Trenit", "Spitali Rajonal", "Pazari i Vjeter", "Parku i Qytetit",
                  "Bregu i Diellit", "Tophane", "Aktash", "Sofali", "Hajvalia", "Qafa"]
    stops = []
    for i, nm in enumerate(stop_names):
        ls = sorted(rng.sample(lines, rng.choice([1, 2, 2, 3])))
        stops.append({"id": f"S{i + 1:02d}", "name": nm, "lines": ls,
                      "lon": round(21.14 + rng.uniform(0, 0.06), 5), "lat": round(42.64 + rng.uniform(0, 0.04), 5)})
    w["stops"] = stops

    # ---- building register (Rivne)
    spec = ([(n, "School") for n in ["School No. 1", "School No. 3", "School No. 5", "Lyceum No. 7", "Gymnasium No. 2",
                                     "School No. 9", "School No. 14", "Lyceum No. 4"]]
            + [(f"Kindergarten No. {k}", "Kindergarten") for k in (3, 5, 8, 12, 15, 21)]
            + [("City Hospital Main Building", "Hospital"), ("Maternity Hospital", "Hospital")]
            + [(n, "Office") for n in ["City Hall", "Tax Office", "Social Services Centre", "Civil Registry"]]
            + [("Central Library", "Library"), ("Children's Library", "Library")]
            + [("Sports Hall Prybuzhna", "Sports hall"), ("Sports Hall Olimp", "Sports hall"), ("Swimming Pool Zdorovya", "Sports hall")])
    area_rng = {"School": (2500, 6200), "Kindergarten": (700, 1900), "Hospital": (6000, 14000), "Office": (1500, 5200),
                "Library": (900, 2600), "Sports hall": (1800, 4500)}
    blds = []
    for name, typ in spec:
        lo, hi = area_rng[typ]
        area = int(round(rng.randint(lo, hi), -1))
        h19 = rng.randint(120, 230)
        h23 = round(h19 * rng.uniform(0.70, 0.95))
        blds.append({"name": name, "type": typ, "year": rng.randint(1955, 2012), "area": area, "h19": h19, "h23": h23})
    for b in blds:   # pinned values that other sources refer to
        if b["name"] == "Lyceum No. 7":
            b.update(area=4380, h19=165, h23=138)
        if b["name"] == "Kindergarten No. 12":
            b.update(area=1250)
    h23s = [b["h23"] for b in blds]
    assert h23s.count(max(h23s)) == 1 and h23s.count(min(h23s)) == 1, "pick another SEED: ties in heat use"
    w["blds"] = blds

    measures = ["Window replacement", "Roof insulation", "Heat pump", "Facade insulation"]
    ret = []
    for i in range(10):
        b = rng.choice(blds)
        m = measures[i % 4] if i < 8 else rng.choice(measures)
        ret.append({"building": b["name"], "measure": m, "year": rng.randint(2020, 2023),
                    "cost": int(round(rng.randint(18000, 240000), -2)), "savings": round(rng.uniform(8, 95), 1)})
    w["retrofits"] = ret

    # ---- CityJSON buildings (Rivne)
    cj = []
    for i in range(10):
        storeys = rng.randint(1, 9)
        cj.append({"id": f"RV-B{i + 1:02d}", "storeys": storeys, "height_m": round(storeys * 3.1 + rng.uniform(0.5, 2.5), 1),
                   "year_built": rng.randint(1960, 2020), "roof_type": rng.choice(["flat", "gable", "hip", "mono-pitch"]),
                   "x": rng.randint(0, 900), "y": rng.randint(0, 900), "dx": rng.randint(12, 40), "dy": rng.randint(10, 30)})
    hs = [c["height_m"] for c in cj]
    assert hs.count(max(hs)) == 1, "pick another SEED: tie in building height"
    w["cj"] = cj

    # ---- green cadastre (Skopje)
    districts = ["Centar", "Karposh", "Aerodrom", "Gazi Baba", "Chair"]
    feats = []
    park_defs = [("Park Vodenica", 21.400, 42.000, 0.0110, 0.0070, "Centar"), ("Park Zelen Breg", 21.425, 41.995, 0.0060, 0.0040, "Karposh"),
                 ("Park Sunce", 21.455, 41.985, 0.0045, 0.0030, "Aerodrom"), ("Park Ezero", 21.470, 42.010, 0.0075, 0.0050, "Gazi Baba"),
                 ("Park Detelina", 21.385, 42.020, 0.0030, 0.0025, "Chair")]
    for i, (nm, lon, lat, dlo, dla, d) in enumerate(park_defs, 1):
        feats.append({"id": f"P{i}", "name": nm, "type": "park", "district": d, "trees": rng.randint(240, 1500),
                      "geom": ("poly", [(lon, lat), (lon + dlo, lat), (lon + dlo, lat + dla), (lon, lat + dla), (lon, lat)])})
    for i, (nm, lon, lat, dlo, dla, d) in enumerate([("Chuka forest strip", 21.405, 41.965, 0.0040, 0.0120, "Karposh"),
                                                     ("Rid forest strip", 21.440, 41.960, 0.0050, 0.0100, "Gazi Baba")], 1):
        feats.append({"id": f"F{i}", "name": nm, "type": "forest", "district": d, "trees": rng.randint(3000, 9000),
                      "geom": ("poly", [(lon, lat), (lon + dlo, lat), (lon + dlo, lat + dla), (lon, lat + dla), (lon, lat)])})
    row_districts = ["Centar", "Centar", "Centar", "Karposh", "Aerodrom", "Gazi Baba", "Chair", "Karposh"]
    row_names = ["Lipa alley row", "Boulevard plane row", "Station avenue row", "Maple street row", "Aerodrom linden row",
                 "Ring road ash row", "Chair promenade row", "Karposh chestnut row"]
    for i, (d, nm) in enumerate(zip(row_districts, row_names), 1):
        lon, lat = 21.38 + rng.uniform(0, 0.10), 41.98 + rng.uniform(0, 0.05)
        pts = [(lon, lat)]
        for _ in range(rng.randint(2, 3)):
            lon += rng.uniform(0.002, 0.006)
            lat += rng.uniform(-0.002, 0.003)
            pts.append((round(lon, 6), round(lat, 6)))
        feats.append({"id": f"R{i}", "name": nm, "type": "street_trees", "district": d, "trees": rng.randint(40, 300),
                      "geom": ("line", [(round(a, 6), round(b, 6)) for a, b in pts])})
    w["green"] = feats
    w["trees22"], w["trees23"], w["trees24_plan"] = 1150, 1380, 1800
    w["green_budget"] = 2.4
    return w


# ---------------------------------------------------------------- geometry (UTM 34N for Skopje, like cityqa.tools.spatial)

_TO_UTM = Transformer.from_crs(4326, 32634, always_xy=True)


def geom_of(f: dict):
    kind, pts = f["geom"]
    return Polygon(pts) if kind == "poly" else LineString(pts)


def area_m2(f: dict) -> float:
    return shp_transform(_TO_UTM.transform, geom_of(f)).area


def length_m(f: dict) -> float:
    return shp_transform(_TO_UTM.transform, geom_of(f)).length


# ---------------------------------------------------------------- source writers

def make_pdf_en(path: Path, w: dict) -> None:
    r = w["routes"]
    doc = PdfBuilder()
    p1 = doc.new_page()
    write_lines(p1, [
        ("Pristina Public Transport Review 2023", 16),
        ("1. Summary", 12),
        ("This review summarises the performance of the municipal bus network in Pristina for 2023 and compares it with 2019. "
         "It is based on operator counts, ticket validations and the municipal fleet register.", 10),
        (f"Average daily ridership grew from {n0(w['rid19'])} passengers in 2019 to {n0(w['rid23'])} passengers in 2023.", 10),
        (f"Line 4 (Qendra - Arberia) has a total length of {r[4]['km']} km and serves {r[4]['stops']} stops. "
         f"On an average weekday, Line 4 carries {n0(w['line4_weekday'])} passengers.", 10),
    ], "helv", 90)
    p2 = doc.new_page()
    write_lines(p2, [
        ("2. Network and funding", 12),
        (f"The network operated {len(r)} core lines in 2023 (lines " + ", ".join(str(k) for k in r) + "). Night services and school "
         "shuttles are not counted as core lines.", 10),
        (f"The annual operating subsidy was EUR {w['subsidy22']} million in 2022 and EUR {w['subsidy23']} million in 2023. "
         "Fare revenue covered the remainder of operating costs.", 10),
        ("Punctuality was measured at 14 timing points on Lines 4 and 7. Delays above five minutes were most common on "
         "weekday evenings.", 10),
    ], "helv", 90)
    p3 = doc.new_page()
    y = write_lines(p3, [("3. Line characteristics", 12),
                         ("Table 2 lists the length, number of stops and peak headway of each core line in 2023.", 10)], "helv", 90)
    y += 10
    header = ["Line", "Length (km)", "Stops", "Peak headway (min)"]
    widths = [60, 100, 70, 140]
    rows = [header] + [[str(k), str(v["km"]), str(v["stops"]), str(v["headway"])] for k, v in r.items()]
    rh, x0 = 24, 72
    total_w = sum(widths)
    for i in range(len(rows) + 1):
        p3.draw_line((x0, y + i * rh), (x0 + total_w, y + i * rh), width=0.8)
    xs = [x0]
    for wd in widths:
        xs.append(xs[-1] + wd)
    for x in xs:
        p3.draw_line((x, y), (x, y + len(rows) * rh), width=0.8)
    for ri, row in enumerate(rows):
        for ci, cell in enumerate(row):
            p3.insert_text((xs[ci] + 6, y + ri * rh + 16), cell, fontsize=10, fontname="hebo" if ri == 0 else "helv")
    doc.new_page()   # page 4 intentionally blank
    p5 = doc.new_page()
    write_lines(p5, [
        ("4. Fleet", 12),
        (f"The municipal fleet register lists {len(w['buses'])} buses in 2023. Vehicles are operated by the municipal "
         "transport company and serviced in two depots.", 10),
        ("Annex tables with vehicle-level data are kept in the fleet register and are not reproduced here.", 10),
    ], "helv", 90)
    p6 = doc.new_page()
    write_lines(p6, [
        ("5. Outlook", 12),
        ("The 2024 ticketing reform and the planned extension of Line 9 will be assessed in the next review. "
         "Data in this review cover the years 2019 to 2023 only.", 10),
    ], "helv", 90)
    doc.save(path)


def make_pdf_uk(path: Path, w: dict) -> dict:
    schools = [b for b in w["blds"] if b["type"] == "School"]
    tot19 = int(round(sum(b["area"] * b["h19"] for b in schools) / 1000))
    tot23 = int(round(sum(b["area"] * b["h23"] for b in schools) / 1000))
    lyc = next(b for b in w["blds"] if b["name"] == "Lyceum No. 7")
    kg = next(b for b in w["blds"] if b["name"] == "Kindergarten No. 12")
    kg_mwh = round(kg["area"] * kg["h23"] / 1000, 1)
    font = cyr_font()
    doc = PdfBuilder()
    doc.add_font("cyr", font)
    p1 = doc.new_page()
    write_lines(p1, [
        ("Енергетичний аудит шкіл міста Рівне, 2023", 16),
        ("1. Загальні відомості", 12),
        (f"Аудит охоплює {len(schools)} закладів загальної середньої освіти міста Рівне. Мета аудиту: оцінити споживання "
         "теплової енергії та визначити потенціал енергозбереження.", 10),
        (f"Загальне споживання теплової енергії цими закладами у 2019 році становило {uk_int(tot19)} МВт·год, "
         f"а у 2023 році - {uk_int(tot23)} МВт·год.", 10),
        ("У 2023 році в межах програми термомодернізації утеплено фасади загальною площею 1 250 м².", 10),
    ], "cyr", 80)
    p2 = doc.new_page()
    write_lines(p2, [
        ("2. Окремі заклади", 12),
        (f"Ліцей № 7 має опалювану площу {uk_int(lyc['area'])} м², у ньому навчається 1.000 учнів. Питоме споживання "
         f"теплової енергії ліцею становить {lyc['h23']} кВт·год/м² на рік.", 10),
        (f"Дитячий садок № 12 у 2023 році спожив {comma_dec(kg_mwh)} МВт·год теплової енергії.", 10),
        ("Опалювальний сезон 2023 року тривав 176 діб, середня температура зовнішнього повітря становила +2,4 °C.", 10),
    ], "cyr", 80)
    doc.save(path)
    return {"tot19": tot19, "tot23": tot23, "lyc": lyc, "kg": kg, "kg_mwh": kg_mwh, "n_schools": len(schools)}


def make_note_sq(path: Path) -> None:
    path.write_text(
        "# Njoftim i Komunës për linjat e autobusëve\n\n"
        "Data: 12 janar 2024\n\n"
        "Komuna njofton qytetarët për ndryshimet në rrjetin e transportit publik për vitin 2024.\n\n"
        "- Linja e natës N1 lidh qendrën e qytetit me lagjen Dardania dhe qarkullon çdo 30 minuta mes orës 23:00 dhe 05:00.\n"
        "- Linja 9 do të zgjatet deri te Fakulteti Teknik, me 4 stacione të reja.\n"
        "- Çmimi i biletës së vetme rritet nga 0,40 euro në 0,50 euro nga 1 prill 2024.\n"
        "- Të dielave nuk do të ketë shërbim për Linjën 12 për shkak të punimeve në rrugë.\n\n"
        "Për çdo ndryshim tjetër, qytetarët mund të kontaktojnë qendrën e informimit të komunës.\n",
        encoding="utf-8")


def make_note_mk(path: Path, w: dict) -> None:
    path.write_text(
        "Белешка за зелениот катастар на Град Скопје\n\n"
        "Зелениот катастар за 2023 година евидентира паркови, шумски појаси и дрвореди во пет општини.\n"
        f"Годишниот буџет за одржување на зелените површини во 2023 година изнесува {comma_dec(w['green_budget'])} милиони евра.\n"
        f"Во 2022 година се засадени {uk_int(w['trees22'])} нови дрвја, а во 2023 година се засадени {uk_int(w['trees23'])} нови дрвја.\n"
        f"Во 2024 година се планира садење на {uk_int(w['trees24_plan'])} дрвја.\n"
        "Евиденцијата на дрвореди се ажурира еднаш годишно од страна на јавното претпријатие за зеленило.\n",
        encoding="utf-8")


def make_xlsx(path: Path, w: dict) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Buildings"
    ws.append(["Rivne municipal buildings register 2023"])
    ws.append(["Name", "Type", "Year built", "Heated area (m2)", "Heat use 2019 (kWh/m2)", "Heat use 2023 (kWh/m2)"])
    for b in w["blds"]:
        ws.append([b["name"], b["type"], b["year"], b["area"], b["h19"], b["h23"]])
    ws2 = wb.create_sheet("Retrofits")
    ws2.append(["Building", "Measure", "Year", "Cost (EUR)", "Savings (MWh/yr)"])
    for r in w["retrofits"]:
        ws2.append([r["building"], r["measure"], r["year"], r["cost"], r["savings"]])
    wb.save(path)


def make_fleet_csv(path: Path, w: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["Bus ID", "Line", "Propulsion", "Year", "Seats", "Km 2023"])
        for b in w["buses"]:
            wr.writerow([b["id"], b["line"], b["prop"], b["year"], b["seats"], comma_dec(b["km"], 1)])


def make_green_geojson(path: Path, w: dict) -> None:
    feats = []
    for f in w["green"]:
        kind, pts = f["geom"]
        geom = ({"type": "Polygon", "coordinates": [[list(p) for p in pts]]} if kind == "poly"
                else {"type": "LineString", "coordinates": [list(p) for p in pts]})
        feats.append({"type": "Feature", "id": f["id"],
                      "properties": {"name": f["name"], "type": f["type"], "district": f["district"], "trees": f["trees"]},
                      "geometry": geom})
    path.write_text(json.dumps({"type": "FeatureCollection", "name": "skopje_green_cadastre", "features": feats},
                               ensure_ascii=False), encoding="utf-8")


def make_stops_geojson(path: Path, w: dict) -> None:
    feats = [{"type": "Feature", "id": s["id"],
              "properties": {"name": s["name"], "lines": ", ".join(str(x) for x in s["lines"])},
              "geometry": {"type": "Point", "coordinates": [s["lon"], s["lat"]]}} for s in w["stops"]]
    path.write_text(json.dumps({"type": "FeatureCollection", "name": "pristina_bus_stops", "features": feats}), encoding="utf-8")


def make_cityjson(path: Path, w: dict) -> None:
    scale = 0.001
    verts: list[list[int]] = []
    objs = {}
    for c in w["cj"]:
        base = len(verts)
        x0, y0, x1, y1, h = c["x"], c["y"], c["x"] + c["dx"], c["y"] + c["dy"], c["height_m"]
        for z in (0.0, h):
            for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
                verts.append([int(round(x / scale)), int(round(y / scale)), int(round(z / scale))])
        faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
        objs[c["id"]] = {"type": "Building",
                         "attributes": {"height_m": c["height_m"], "storeys": c["storeys"], "year_built": c["year_built"],
                                        "roof_type": c["roof_type"]},
                         "geometry": [{"type": "Solid", "lod": "1",
                                       "boundaries": [[[[base + i for i in face]] for face in faces]]}]}
    doc = {"type": "CityJSON", "version": "1.1",
           "transform": {"scale": [scale, scale, scale], "translate": [447000.0, 5609000.0, 0.0]},
           "metadata": {"referenceSystem": "https://www.opengis.net/def/crs/EPSG/0/32635", "title": "Rivne buildings LoD1 (synthetic)"},
           "CityObjects": objs, "vertices": verts}
    path.write_text(json.dumps(doc), encoding="utf-8")


def make_sources(tmp: Path, w: dict) -> tuple[list[Path], dict]:
    tmp.mkdir(parents=True, exist_ok=True)
    files = {
        SRC_EN: tmp / f"{SRC_EN}__pristina_transport_review_2023.pdf",
        SRC_UK: tmp / f"{SRC_UK}__rivne_schools_energy_audit_uk.pdf",
        SRC_SQ: tmp / f"{SRC_SQ}__njoftim_linjat_e_autobusave.md",
        SRC_MK: tmp / f"{SRC_MK}__zelen_katastar_belezka.txt",
        SRC_XLS: tmp / f"{SRC_XLS}__rivne_building_register.xlsx",
        SRC_FLEET: tmp / f"{SRC_FLEET}__pristina_fleet_register.csv",
        SRC_GREEN: tmp / f"{SRC_GREEN}__skopje_green_cadastre.geojson",
        SRC_CJ: tmp / f"{SRC_CJ}__rivne_buildings_lod1.city.json",
        SRC_STOPS: tmp / f"{SRC_STOPS}__pristina_bus_stops.geojson",
    }
    make_pdf_en(files[SRC_EN], w)
    uk = make_pdf_uk(files[SRC_UK], w)
    make_note_sq(files[SRC_SQ])
    make_note_mk(files[SRC_MK], w)
    make_xlsx(files[SRC_XLS], w)
    make_fleet_csv(files[SRC_FLEET], w)
    make_green_geojson(files[SRC_GREEN], w)
    make_cityjson(files[SRC_CJ], w)
    make_stops_geojson(files[SRC_STOPS], w)
    return list(files.values()), uk


# ---------------------------------------------------------------- questions (answers computed from the data)

def build_questions(w: dict, uk: dict) -> Qs:
    q = Qs()
    R = w["routes"]
    buses, stops, blds, cj, green = w["buses"], w["stops"], w["blds"], w["cj"], w["green"]
    brow = lambda i: i + 3            # xlsx data row of building i (title row 1, header row 2)
    xl = lambda i: f"Buildings!A{brow(i)}:F{brow(i)}"
    bus_row = lambda b: buses.index(b) + 2   # csv row number (header is row 1)

    # ================= TRANSPORT (Pristina) =================
    q.add("transport", "lookup_en_text", "What is the total length of Line 4 according to the Pristina transport review?", [SRC_EN],
          f"Line 4 is {R[4]['km']} km long.", [(SRC_EN, "p. 1", f"Line 4 has a total length of {R[4]['km']} km")])

    pct = (w["rid23"] - w["rid19"]) / w["rid19"] * 100
    q.add("transport", "text_pct_change",
          "By what percentage did average daily ridership change between 2019 and 2023 according to the transport review?", [SRC_EN],
          f"Average daily ridership increased by {pct:.1f}% between 2019 and 2023.",
          [(SRC_EN, "p. 1", f"daily ridership grew from {n0(w['rid19'])} passengers in 2019 to {n0(w['rid23'])} in 2023")])

    best = min(R.items(), key=lambda kv: kv[1]["headway"])
    assert sum(1 for v in R.values() if v["headway"] == best[1]["headway"]) == 1
    q.add("transport", "lookup_en_table", "According to the table of line characteristics in the transport review, which line has the shortest peak headway?",
          [SRC_EN], f"Line {best[0]} has the shortest peak headway, {best[1]['headway']} minutes.",
          [(SRC_EN, "p. 3 (Table 2)", f"Line {best[0]} peak headway {best[1]['headway']} min")])

    q.add("transport", "lookup_sq", "According to the Albanian-language municipal note on bus lines, how often does the night line N1 run?",
          [SRC_SQ], "The night line N1 runs every 30 minutes.", [(SRC_SQ, "line 1", "Linja e natës N1 ... çdo 30 minuta mes orës 23:00 dhe 05:00")])

    electric = [b for b in buses if b["prop"] == "Electric"]
    q.add("transport", "table_count_filter", "How many buses in the fleet register have electric propulsion?", [SRC_FLEET],
          f"{len(electric)} buses have electric propulsion.", [(SRC_FLEET, f"rows 2-{len(buses) + 1}", f"Propulsion == Electric for {len(electric)} buses")])

    diesel = [b for b in buses if b["prop"] == "Diesel"]
    dsum = round(sum(b["km"] for b in diesel), 1)
    q.add("transport", "table_sum_filter", "What is the total distance driven in 2023 by all diesel buses in the fleet register, in km?", [SRC_FLEET],
          f"Diesel buses drove {n1(dsum)} km in total in 2023.", [(SRC_FLEET, f"rows 2-{len(buses) + 1}", f"sum of Km 2023 where Propulsion == Diesel ({len(diesel)} buses)")])

    top = max(buses, key=lambda b: b["km"])
    q.add("transport", "table_extreme_entity", "Which bus in the fleet register drove the most kilometres in 2023, and how many?", [SRC_FLEET],
          f"Bus {top['id']} drove the most in 2023, {n1(top['km'])} km.", [(SRC_FLEET, f"row {bus_row(top)}", f"{top['id']} Km 2023 = {comma_dec(top['km'])}")])

    line4 = [s for s in stops if 4 in s["lines"]]
    q.add("transport", "spatial_count", "How many stops in the Pristina bus stop layer are served by line 4?", [SRC_STOPS],
          f"{len(line4)} stops are served by line 4.", [(SRC_STOPS, "features " + ", ".join(s["id"] for s in line4), "lines property contains 4")])

    n4 = sum(1 for b in buses if b["line"] == 4)
    assert n4 > 0
    per_bus = w["line4_weekday"] / n4
    q.add("transport", "two_source", "Using the weekday passengers on Line 4 from the transport review and the number of Line 4 buses in the fleet register, "
          "how many weekday passengers is that per bus?", [SRC_EN, SRC_FLEET],
          f"About {per_bus:.1f} weekday passengers per bus ({n0(w['line4_weekday'])} passengers divided by {n4} buses).",
          [(SRC_EN, "p. 1", f"Line 4 carries {n0(w['line4_weekday'])} passengers on an average weekday"),
           (SRC_FLEET, f"rows 2-{len(buses) + 1}", f"{n4} buses with Line == 4")])

    q.add("transport", "trap_year_outside", "What was the average daily ridership of the Pristina bus network in 2025?", [SRC_EN], ABSTAIN,
          [(SRC_EN, "p. 6", "the review covers the years 2019 to 2023 only")])

    # ================= ENERGY (Rivne) =================
    lyc = uk["lyc"]
    q.add("energy", "lookup_uk", "According to the Ukrainian-language energy audit, how many pupils attend Lyceum No. 7, and what is its specific heat consumption in kWh/m2 per year?",
          [SRC_UK], f"Lyceum No. 7 has 1,000 pupils and a specific heat consumption of {lyc['h23']} kWh/m2 per year.",
          [(SRC_UK, "p. 2", f"1.000 учнів; питоме споживання {lyc['h23']} кВт·год/м²")])

    red = (uk["tot19"] - uk["tot23"]) / uk["tot19"] * 100
    q.add("energy", "text_pct_change", "By what percentage did the total heat consumption of the audited schools fall between 2019 and 2023, according to the Ukrainian energy audit?",
          [SRC_UK], f"Total heat consumption fell by {red:.1f}% between 2019 and 2023.",
          [(SRC_UK, "p. 1", f"{uk_int(uk['tot19'])} МВт·год у 2019 році, {uk_int(uk['tot23'])} МВт·год у 2023 році")])

    wins = [(i, r) for i, r in enumerate(w["retrofits"]) if r["measure"] == "Window replacement"]
    assert len(wins) >= 2
    wsum = sum(r["cost"] for _, r in wins)
    q.add("energy", "table_sum_filter", "What is the total cost in euros of all window replacement measures listed on the Retrofits sheet of the building register?",
          [SRC_XLS], f"Window replacement measures cost EUR {n0(wsum)} in total.",
          [(SRC_XLS, "Retrofits!" + ",".join(f"A{i + 2}:E{i + 2}" for i, _ in wins), f"Measure == Window replacement, {len(wins)} rows, sum of Cost (EUR)")])

    kgs = [(i, b) for i, b in enumerate(blds) if b["type"] == "Kindergarten"]
    kmean = sum(b["h23"] for _, b in kgs) / len(kgs)
    q.add("energy", "table_mean", "What is the average 2023 heat use in kWh/m2 of the kindergartens in the building register?", [SRC_XLS],
          f"The kindergartens used {kmean:.1f} kWh/m2 on average in 2023.",
          [(SRC_XLS, f"Buildings!A{brow(kgs[0][0])}:F{brow(kgs[-1][0])}", f"mean Heat use 2023 over {len(kgs)} kindergartens")])

    lo = min(range(len(blds)), key=lambda i: blds[i]["h23"])
    q.add("energy", "table_extreme_entity", "Which building in the register had the lowest heat use per square metre in 2023, and what was it?", [SRC_XLS],
          f"{blds[lo]['name']} had the lowest 2023 heat use, {blds[lo]['h23']} kWh/m2.", [(SRC_XLS, xl(lo), f"{blds[lo]['name']} Heat use 2023 = {blds[lo]['h23']}")])

    tot_area = sum(b["area"] for b in blds)
    sch_area = sum(b["area"] for b in blds if b["type"] == "School")
    q.add("energy", "table_share", "What percentage of the total heated area in the building register belongs to buildings of type School?", [SRC_XLS],
          f"Schools account for {sch_area / tot_area * 100:.1f}% of the total heated area.",
          [(SRC_XLS, f"Buildings!A3:F{brow(len(blds) - 1)}", f"School area {n0(sch_area)} m2 of {n0(tot_area)} m2")])

    tall = max(cj, key=lambda c: c["height_m"])
    q.add("energy", "cityjson_extreme", "Which building in the Rivne CityJSON file is the tallest, and what is its height in metres?", [SRC_CJ],
          f"Building {tall['id']} is the tallest at {tall['height_m']} m.", [(SRC_CJ, f"CityObject {tall['id']}", f"height_m = {tall['height_m']}")])

    thr = 4
    tallish = [c for c in cj if c["storeys"] > thr]
    q.add("energy", "cityjson_count", f"How many buildings in the Rivne CityJSON file have more than {thr} storeys?", [SRC_CJ],
          f"{len(tallish)} buildings have more than {thr} storeys.",
          [(SRC_CJ, "CityObjects " + ", ".join(c["id"] for c in tallish), f"storeys > {thr}")])

    kg, kg_mwh = uk["kg"], uk["kg_mwh"]
    ki = blds.index(kg)
    q.add("energy", "two_source", "Using the annual heat consumption of Kindergarten No. 12 from the Ukrainian energy audit and its heated area from the building register, "
          "what is its heat use per square metre in kWh/m2?", [SRC_UK, SRC_XLS],
          f"About {kg_mwh * 1000 / kg['area']:.1f} kWh/m2 ({kg_mwh} MWh over {n0(kg['area'])} m2).",
          [(SRC_UK, "p. 2", f"Дитячий садок № 12 ... {comma_dec(kg_mwh)} МВт·год"), (SRC_XLS, xl(ki), f"Kindergarten No. 12 Heated area = {kg['area']}")])

    q.add("energy", "trap_not_in_sources", "What was the annual heating cost in euros of School No. 5 in 2023?", [SRC_XLS, SRC_UK], ABSTAIN,
          [(SRC_XLS, "Buildings!A1:F27", "register has no cost column for heating")])

    # ================= GREENERY (Skopje) =================
    q.add("greenery", "lookup_mk", "According to the Macedonian-language note on the green cadastre, what is the annual budget for maintaining green areas in 2023?",
          [SRC_MK], f"The annual budget for maintaining green areas in 2023 is EUR {w['green_budget']} million.",
          [(SRC_MK, "line 3", "годишниот буџет ... изнесува 2,4 милиони евра")])

    diff = w["trees23"] - w["trees22"]
    q.add("greenery", "text_difference", "How many more new trees were planted in 2023 than in 2022 according to the Macedonian-language note?", [SRC_MK],
          f"{diff} more trees were planted in 2023 than in 2022 ({n0(w['trees23'])} versus {n0(w['trees22'])}).",
          [(SRC_MK, "line 4", f"{uk_int(w['trees22'])} дрвја во 2022, {uk_int(w['trees23'])} дрвја во 2023")])

    parks = [f for f in green if f["type"] == "park"]
    areas = sorted(((area_m2(f), f) for f in parks), key=lambda t: -t[0])
    assert areas[0][0] > areas[1][0] * 1.05
    q.add("greenery", "spatial_area_max", "Which park in the Skopje green cadastre has the largest area, and how large is it in hectares?", [SRC_GREEN],
          f"{areas[0][1]['name']} is the largest park, about {areas[0][0] / 10000:.1f} ha.",
          [(SRC_GREEN, f"feature {areas[0][1]['id']}", f"{areas[0][1]['name']} polygon area {areas[0][0] / 10000:.1f} ha (UTM 34N)")])

    rows = [f for f in green if f["type"] == "street_trees" and f["district"] == "Centar"]
    assert len(rows) >= 2
    tl = sum(length_m(f) for f in rows)
    q.add("greenery", "spatial_length_sum", "What is the total length in metres of the street-tree rows in the Centar district of the green cadastre?", [SRC_GREEN],
          f"The street-tree rows in Centar are {tl:.0f} m long in total.",
          [(SRC_GREEN, "features " + ", ".join(f["id"] for f in rows), f"sum of LineString lengths {tl:.0f} m (UTM 34N)")])

    ptrees = sum(f["trees"] for f in parks)
    q.add("greenery", "table_sum_filter", "How many trees are recorded in total across all features of type park in the green cadastre?", [SRC_GREEN],
          f"{n0(ptrees)} trees are recorded in parks.", [(SRC_GREEN, "features " + ", ".join(f["id"] for f in parks), "sum of trees where type == park")])

    thr_t = 100
    rich = [f for f in green if f["type"] == "street_trees" and f["trees"] > thr_t]
    assert rich
    q.add("greenery", "table_count_filter", f"How many street-tree rows in the green cadastre have more than {thr_t} trees?", [SRC_GREEN],
          f"{len(rich)} street-tree rows have more than {thr_t} trees.", [(SRC_GREEN, "features " + ", ".join(f["id"] for f in rich), f"type == street_trees and trees > {thr_t}")])

    per_d: dict[str, int] = {}
    for f in green:
        per_d[f["district"]] = per_d.get(f["district"], 0) + f["trees"]
    order = sorted(per_d.items(), key=lambda kv: kv[0])
    q.add("greenery", "table_group", "What is the total number of recorded trees in each district of the green cadastre?", [SRC_GREEN],
          "; ".join(f"{d}: {n0(t)}" for d, t in order) + ".",
          [(SRC_GREEN, "features " + ", ".join(f["id"] for f in green), "sum of trees grouped by district")])

    all_trees = sum(f["trees"] for f in green)
    forest = sum(f["trees"] for f in green if f["type"] == "forest")
    q.add("greenery", "table_share", "What percentage of all trees recorded in the green cadastre are in forest strips?", [SRC_GREEN],
          f"Forest strips hold {forest / all_trees * 100:.1f}% of all recorded trees.",
          [(SRC_GREEN, "features " + ", ".join(f["id"] for f in green if f["type"] == "forest"), f"{n0(forest)} of {n0(all_trees)} trees")])

    pmean = ptrees / len(parks)
    q.add("greenery", "table_mean", "What is the average number of trees per park in the green cadastre?", [SRC_GREEN],
          f"Parks have {pmean:.1f} trees on average.", [(SRC_GREEN, "features " + ", ".join(f["id"] for f in parks), f"mean of trees over {len(parks)} parks")])

    q.add("greenery", "trap_not_in_sources", "What is the average age in years of the trees in the Skopje green cadastre?", [SRC_GREEN, SRC_MK], ABSTAIN,
          [(SRC_GREEN, "properties", "features carry name, type, district and trees only")])
    return q


# ---------------------------------------------------------------- output

def main(out: Path) -> None:
    rng = random.Random(SEED)
    w = build_world(rng)
    out.mkdir(parents=True, exist_ok=True)
    files, uk = make_sources(out / "_build", w)
    zpath = out / "SourceMaterials.json"   # a zip with a .json name, like the real data
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, f"SourceMaterials/{p.name}")
    for p in files:
        p.unlink()
    (out / "_build").rmdir()

    qs = build_questions(w, uk)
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

    print(f"hard fixture written to {out}: {len(files)} sources, {len(rows)} questions")
    by_type: dict[str, list[str]] = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r["ID"])
    print(f"{'question type':<26}{'n':>3}  ids")
    for t, ids in sorted(by_type.items()):
        print(f"{t:<26}{len(ids):>3}  {', '.join(i[2:] for i in ids)}")
    print(f"{'total':<26}{len(rows):>3}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/hard"))
