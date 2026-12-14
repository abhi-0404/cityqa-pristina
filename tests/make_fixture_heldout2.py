"""Build the SECOND blind held-out Zindi-style folder (new cities, new numbers, 20 questions).

    uv run --offline --frozen python tests/make_fixture_heldout2.py tests/fixtures/heldout2

Same layout as make_fixture_hard.py: Train.csv, Test.csv, SampleSubmission.md, SourceManifest.csv and a zip of
sources saved under a .json name (SourceMaterials.json). Also writes <out>_meta.csv (ID, lang, type) next to
the folder, e.g. tests/fixtures/heldout2_meta.csv.

Cities: Lviv (waste, en), Tirana (school buses, sq), Odesa (water, uk), Novi Sad (cycling, sr), Bitola (street
lighting, trees and parks, mk). 12 sources: 2 PDFs, 3 notes (.md/.txt), 2 spreadsheets, 3 semicolon CSVs and
2 GeoJSON files. Several tables use European number formats on purpose (dotted thousands and comma decimals, as
real municipal exports do): the Odesa spreadsheet holds them as text cells, the Tirana, Novi Sad and Bitola CSVs
as ';' separated values.

Reference answers are COMPUTED here from the generated data (nothing numeric is typed twice). Deterministic:
fixed seed. All content is invented; it imitates the shape of municipal documents, not any real publication.
Questions are written in the language given in the meta file; answers and evidence are in English.
"""
from __future__ import annotations

import csv
import json
import random
import sys
import textwrap
import zipfile
from collections import Counter
from pathlib import Path

import openpyxl
from pyproj import Transformer
from shapely.geometry import LineString, Polygon
from shapely.ops import transform as shp_transform

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdfgen import PageBuilder, PdfBuilder  # noqa: E402

SEED = 20261213
ABSTAIN = "The provided sources do not contain enough information to answer this question."

SRC_LV_PDF = "SRC_lv01en"   # Lviv waste review (PDF, en)
SRC_LV_XLS = "SRC_lv02xl"   # Lviv district waste table (xlsx, numeric cells)
SRC_TI_MD = "SRC_ti03sq"    # Tirana notice (md, sq)
SRC_TI_CSV = "SRC_ti04bs"   # Tirana school bus register (csv ';', dotted thousands, comma decimals)
SRC_OD_PDF = "SRC_od05uk"   # Odesa water report (PDF, uk)
SRC_OD_XLS = "SRC_od06xl"   # Odesa water consumption (xlsx, text cells in European format)
SRC_NS_MD = "SRC_ns07sr"    # Novi Sad cycling note (md, sr Cyrillic)
SRC_NS_CSV = "SRC_ns08bc"   # Novi Sad bike counters (csv ';', dotted thousands)
SRC_NS_GJ = "SRC_ns09bl"    # Novi Sad bike lanes (GeoJSON)
SRC_BT_TXT = "SRC_bt10mk"   # Bitola street lighting note (txt, mk)
SRC_BT_CSV = "SRC_bt11tr"   # Bitola tree register (csv ';', dotted thousands)
SRC_BT_GJ = "SRC_bt12pk"    # Bitola parks (GeoJSON)

FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]

TO_UTM = Transformer.from_crs(4326, 32634, always_xy=True)


# ---------------------------------------------------------------- helpers

def n0(x: float) -> str:
    return f"{x:,.0f}"


def n1(x: float) -> str:
    return f"{x:,.1f}"


def eu(x: float, d: int = 1) -> str:
    """European number format: dotted thousands, comma decimals (12.450,5)."""
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def eu_int(x: int) -> str:
    return f"{x:,}".replace(",", ".")


def space_int(x: int) -> str:
    return f"{x:,}".replace(",", " ")


def comma_dec(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def cyr_font() -> str:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return p
    raise SystemExit("no TrueType font with Cyrillic glyphs found; add one to FONT_CANDIDATES")


def write_lines(page: PageBuilder, lines: list[tuple[str, int]], fontname: str, width: int, x: float = 72, y: float = 72) -> float:
    for text, size in lines:
        if not text:
            y += 8
            continue
        for part in textwrap.wrap(text, width=width if size <= 11 else int(width * 0.7)) or [""]:
            page.insert_text((x, y), part, fontsize=size, fontname=fontname)
            y += size + 5
        y += 3
    return y


def utm(coords: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return [TO_UTM.transform(x, y) for x, y in coords]


def length_km(coords: list[tuple[float, float]]) -> float:
    return LineString(utm(coords)).length / 1000


def area_ha(coords: list[tuple[float, float]]) -> float:
    return Polygon(utm(coords)).area / 10000


class Qs:
    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.counters: Counter = Counter()

    def add(self, domain: str, lang: str, qtype: str, text: str, srcs: list[str], answer: str,
            evidence: list[tuple[str, str, str]]) -> None:
        prefix = {"transport": "TR", "energy": "EN", "greenery": "GR"}[domain]
        self.counters[domain] += 1
        qid = f"Q_{prefix}_{self.counters[domain]:03d}"
        ev = "; ".join(f"{s} | {loc} | {claim}" for s, loc, claim in evidence)
        self.rows.append({"ID": qid, "Domain": domain, "Question": text, "Source_IDs": ", ".join(srcs),
                          "Answer": answer, "Evidence": ev, "type": qtype, "lang": lang})


# ---------------------------------------------------------------- data model

def build_world(rng: random.Random) -> dict:
    w: dict = {}

    # ---- Lviv waste
    lv_districts = ["Halytskyi", "Frankivskyi", "Lychakivskyi", "Sykhivskyi", "Shevchenkivskyi", "Zaliznychnyi"]
    lv = []
    for d in lv_districts:
        t = int(round(rng.randint(26000, 58000), -1))
        lv.append({"district": d, "waste": t, "recycled": int(round(t * rng.uniform(0.10, 0.32), -1))})
    w["lv"] = lv
    w["lv_total23"] = sum(r["waste"] for r in lv)
    w["lv_total19"] = int(round(w["lv_total23"] * rng.uniform(1.04, 1.11), -2))
    w["lv_sykhiv_pop"] = int(round(rng.randint(150000, 190000), -2))
    w["lv_plant_cap"] = int(round(rng.randint(41000, 66000), -3))
    w["lv_pop"] = int(round(rng.randint(715000, 735000), -2))

    # ---- Tirana school bus register
    fuels = ["Elektrik"] * 7 + ["Hibrid"] * 9 + ["Dizel"] * 14 + ["GNC"] * 6
    rng.shuffle(fuels)
    buses = []
    for i, f in enumerate(fuels):
        buses.append({"id": f"TR-{101 + i}", "line": rng.choice(["A1", "A2", "B1", "B2", "C1"]), "fuel": f,
                      "year": rng.randint(2008, 2023), "seats": rng.choice([30, 40, 52, 60]),
                      "km": round(rng.uniform(18000, 74000), 1)})
    assert len({b["km"] for b in buses}) == len(buses)
    w["buses"] = buses
    w["ti_new_stations"] = rng.choice([38, 41, 46, 52, 57])

    # ---- Odesa water
    od_districts = ["Kyivskyi", "Malynovskyi", "Prymorskyi", "Suvorovskyi"]
    od = []
    for d in od_districts:
        od.append({"district": d, "sector": "Household", "use": round(rng.uniform(9500, 21000), 1), "loss": round(rng.uniform(8, 26), 1)})
        od.append({"district": d, "sector": "Industrial", "use": round(rng.uniform(1800, 8200), 1), "loss": round(rng.uniform(4, 17), 1)})
        od.append({"district": d, "sector": "Municipal", "use": round(rng.uniform(1200, 4900), 1), "loss": round(rng.uniform(5, 19), 1)})
    w["od"] = od
    w["od_kyiv_pop"] = int(round(rng.randint(240000, 310000), -2))
    w["od_pumps"] = rng.randint(29, 61)
    w["od_net_km"] = int(round(rng.randint(1900, 2900), -1))

    # ---- Novi Sad cycling
    w["ns_trips18"] = int(round(rng.randint(21000, 27000), -2))
    w["ns_trips22"] = int(round(w["ns_trips18"] * rng.uniform(1.18, 1.45), -2))
    ns_districts = ["Stari grad", "Liman", "Detelinara", "Telep", "Novo naselje"]
    counters = []
    for i in range(14):
        counters.append({"id": f"BR-{i + 1:02d}", "district": ns_districts[i % 5] if i < 10 else rng.choice(ns_districts),
                         "count": rng.randint(900, 34000)})
    sums: Counter = Counter()
    for c in counters:
        sums[c["district"]] += c["count"]
    top = sums.most_common(2)
    assert top[0][1] > top[1][1] * 1.05, "pick another SEED: close race for the busiest district"
    w["ns_counters"] = counters
    lanes = []
    kinds = ["protected"] * 4 + ["painted"] * 3 + ["shared"] * 2
    for i, kd in enumerate(kinds, 1):
        lon, lat = 19.80 + rng.uniform(0, 0.08), 45.23 + rng.uniform(0, 0.04)
        pts = [(round(lon, 6), round(lat, 6))]
        for _ in range(rng.randint(2, 4)):
            lon += rng.uniform(0.003, 0.012)
            lat += rng.uniform(-0.003, 0.004)
            pts.append((round(lon, 6), round(lat, 6)))
        lanes.append({"id": f"L{i}", "name": f"Lane {i:02d}", "type": kd, "district": rng.choice(ns_districts), "pts": pts})
    w["ns_lanes"] = lanes

    # ---- Bitola
    w["bt_led"] = int(round(rng.randint(900, 2400), -1))
    w["bt_points"] = int(round(rng.randint(8000, 12000), -1))
    w["bt_budget23"] = round(rng.uniform(1.2, 2.3), 2)
    w["bt_budget24"] = round(w["bt_budget23"] + rng.uniform(0.15, 0.6), 2)
    species = ["Липа", "Јавор", "Платан", "Костен", "Бреза", "Бор", "Даб", "Топола"]
    w["bt_trees"] = [{"species": s, "n": rng.randint(380, 3900)} for s in species]
    parks = []
    park_names = ["Парк Магнолија", "Парк Сириг", "Парк Хераклеја", "Парк Широк Сокак", "Парк Беласица"]
    for i, nm in enumerate(park_names, 1):
        lon, lat = 21.30 + rng.uniform(0, 0.08), 41.01 + rng.uniform(0, 0.04)
        dx, dy = rng.uniform(0.002, 0.012), rng.uniform(0.0015, 0.008)
        pts = [(lon, lat), (lon + dx, lat + rng.uniform(-0.0004, 0.0004)), (lon + dx * 1.05, lat + dy),
               (lon + dx * 0.4, lat + dy * 1.08), (lon - dx * 0.05, lat + dy * 0.9)]
        pts = [(round(x, 6), round(y, 6)) for x, y in pts]
        pts.append(pts[0])
        parks.append({"id": f"P{i}", "name": nm, "pts": pts, "ha": area_ha(pts)})
    ha = sorted((p["ha"] for p in parks), reverse=True)
    assert ha[0] > ha[1] * 1.08, "pick another SEED: close race for the largest park"
    w["bt_parks"] = parks
    return w


# ---------------------------------------------------------------- source files

def make_pdf_lviv(path: Path, w: dict) -> None:
    syk = next(r for r in w["lv"] if r["district"] == "Sykhivskyi")
    doc = PdfBuilder()
    p1 = doc.new_page()
    write_lines(p1, [
        ("Lviv Municipal Waste Review 2023", 16),
        ("1. Summary", 12),
        ("This review describes the collection and treatment of municipal solid waste in Lviv in 2023 and compares the "
         "results with 2019. Figures come from the collection contractors and the city sorting plant.", 10),
        (f"The city collected {n0(w['lv_total19'])} tonnes of municipal waste in 2019 and {n0(w['lv_total23'])} tonnes in 2023.", 10),
        (f"Lviv had about {n0(w['lv_pop'])} registered residents at the end of 2023.", 10),
    ], "helv", 90)
    p2 = doc.new_page()
    write_lines(p2, [
        ("2. Treatment capacity and districts", 12),
        (f"The city sorting plant has an annual capacity of {n0(w['lv_plant_cap'])} tonnes of mixed recyclable waste.", 10),
        (f"Sykhivskyi district is the most densely built district and has {n0(w['lv_sykhiv_pop'])} residents.", 10),
        ("Collection by district is listed in the district waste table (spreadsheet) that accompanies this review.", 10),
        ("Fees for disposal are set by the city council in a separate decision and are not part of this review.", 10),
    ], "helv", 90)
    doc.save(path)
    assert syk


def make_pdf_odesa(path: Path, w: dict) -> None:
    font = cyr_font()
    doc = PdfBuilder()
    doc.add_font("cyr", font)
    p1 = doc.new_page()
    write_lines(p1, [
        ("Звіт водоканалу міста Одеса за 2023 рік", 16),
        ("1. Загальні відомості", 12),
        ("Звіт описує водопостачання міста Одеса у 2023 році. Дані подано за чотирма адміністративними районами міста.", 10),
        (f"Загальна довжина водопровідних мереж міста становить {space_int(w['od_net_km'])} км.", 10),
    ], "cyr", 80)
    p2 = doc.new_page()
    write_lines(p2, [
        ("2. Обладнання та населення", 12),
        (f"У 2023 році у водопровідній мережі діяло {w['od_pumps']} насосних станцій.", 10),
        (f"У Київському районі проживає {space_int(w['od_kyiv_pop'])} жителів.", 10),
        ("Споживання води за секторами та районами наведено у таблиці споживання, яка додається до звіту.", 10),
    ], "cyr", 80)
    doc.save(path)


def make_note_tirana(path: Path, w: dict) -> None:
    path.write_text(
        "# Njoftim i Bashkisë së Tiranës për mobilitetin e qytetarëve\n\n"
        "Data: 8 shkurt 2025\n\n"
        "Bashkia e Tiranës njofton planet e mobilitetit për vitin 2025.\n\n"
        f"- Në vitin 2025 do të hapen {w['ti_new_stations']} stacione të reja të biçikletave të përbashkëta në lagjet periferike.\n"
        "- Autobusët shkollorë do të nisin nga ora 07:15 në ditët e punës.\n"
        "- Parkimi në qendër të qytetit do të jetë pa pagesë të dielave.\n\n"
        "Për pyetje, qytetarët mund të kontaktojnë zyrën e mobilitetit të bashkisë.\n",
        encoding="utf-8")


def make_note_novi_sad(path: Path, w: dict) -> None:
    path.write_text(
        "# Белешка о бициклистичком саобраћају у Новом Саду\n\n"
        "Град Нови Сад прати бициклистички саобраћај помоћу бројача постављених на главним правцима.\n\n"
        f"- Просечан дневни број вожњи бициклом у 2018. години износио је {eu_int(w['ns_trips18'])}.\n"
        f"- Просечан дневни број вожњи бициклом у 2022. години износио је {eu_int(w['ns_trips22'])}.\n"
        "- Подаци о бројачима налазе се у регистру бројача бицикала, а трасе стаза у слоју бициклистичких стаза.\n\n"
        "Цене превозних карата нису предмет ове белешке.\n",
        encoding="utf-8")


def make_note_bitola(path: Path, w: dict) -> None:
    path.write_text(
        "Белешка за јавното осветлување во Битола\n\n"
        f"Градот Битола одржува {eu_int(w['bt_points'])} улични светилки.\n"
        f"Во 2023 година се заменети {eu_int(w['bt_led'])} светилки со LED технологија.\n"
        f"Буџетот за јавно осветлување во 2023 година изнесува {comma_dec(w['bt_budget23'], 2)} милиони евра.\n"
        f"За 2024 година се планира буџет од {comma_dec(w['bt_budget24'], 2)} милиони евра.\n"
        "Одржувањето го врши јавното претпријатие за комунални услуги.\n",
        encoding="utf-8")


def make_xlsx_lviv(path: Path, w: dict) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Waste 2023"
    ws.append(["Lviv waste collection by district, 2023"])
    ws.append(["District", "Waste collected 2023 (t)", "Recycled 2023 (t)"])
    for r in w["lv"]:
        ws.append([r["district"], r["waste"], r["recycled"]])
    wb.save(path)


def make_xlsx_odesa(path: Path, w: dict) -> None:
    """Cells are TEXT in European number format, like an export from a Ukrainian accounting system."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Споживання"
    ws.append(["Споживання води в Одесі за районами та секторами, 2023"])
    ws.append(["Район", "Сектор", "Споживання 2023 (тис. м3)", "Втрати 2023 (%)"])
    ua_sector = {"Household": "Побутовий", "Industrial": "Промисловий", "Municipal": "Комунальний"}
    ua_district = {"Kyivskyi": "Київський", "Malynovskyi": "Малиновський", "Prymorskyi": "Приморський", "Suvorovskyi": "Суворовський"}
    for r in w["od"]:
        ws.append([ua_district[r["district"]], ua_sector[r["sector"]], eu(r["use"], 1), comma_dec(r["loss"], 1)])
    wb.save(path)


def make_csv_buses(path: Path, w: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["Autobusi", "Linja", "Karburanti", "Viti", "Vende", "Km 2023"])
        for b in w["buses"]:
            wr.writerow([b["id"], b["line"], b["fuel"], b["year"], b["seats"], eu(b["km"], 1)])


def make_csv_counters(path: Path, w: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["Brojač", "Gradska četvrt", "Biciklisti 2022"])
        for c in w["ns_counters"]:
            wr.writerow([c["id"], c["district"], eu_int(c["count"])])


def make_csv_trees(path: Path, w: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["Вид на дрво", "Број на дрвја"])
        for t in w["bt_trees"]:
            wr.writerow([t["species"], eu_int(t["n"])])


def make_geojson_lanes(path: Path, w: dict) -> None:
    feats = [{"type": "Feature", "id": ln["id"],
              "properties": {"name": ln["name"], "type": ln["type"], "district": ln["district"]},
              "geometry": {"type": "LineString", "coordinates": [list(p) for p in ln["pts"]]}} for ln in w["ns_lanes"]]
    path.write_text(json.dumps({"type": "FeatureCollection", "name": "novi_sad_bike_lanes", "features": feats},
                               ensure_ascii=False), encoding="utf-8")


def make_geojson_parks(path: Path, w: dict) -> None:
    feats = [{"type": "Feature", "id": p["id"], "properties": {"name": p["name"], "type": "park"},
              "geometry": {"type": "Polygon", "coordinates": [[list(q) for q in p["pts"]]]}} for p in w["bt_parks"]]
    path.write_text(json.dumps({"type": "FeatureCollection", "name": "bitola_parks", "features": feats},
                               ensure_ascii=False), encoding="utf-8")


def make_sources(tmp: Path, w: dict) -> list[Path]:
    tmp.mkdir(parents=True, exist_ok=True)
    files = {
        SRC_LV_PDF: tmp / f"{SRC_LV_PDF}__lviv_waste_review_2023.pdf",
        SRC_LV_XLS: tmp / f"{SRC_LV_XLS}__lviv_district_waste_table.xlsx",
        SRC_TI_MD: tmp / f"{SRC_TI_MD}__njoftim_mobiliteti_tirane.md",
        SRC_TI_CSV: tmp / f"{SRC_TI_CSV}__tirane_regjistri_autobusave_shkollore.csv",
        SRC_OD_PDF: tmp / f"{SRC_OD_PDF}__odesa_vodokanal_zvit_uk.pdf",
        SRC_OD_XLS: tmp / f"{SRC_OD_XLS}__odesa_spozhyvannia_vody.xlsx",
        SRC_NS_MD: tmp / f"{SRC_NS_MD}__novi_sad_biciklizam_belezka.md",
        SRC_NS_CSV: tmp / f"{SRC_NS_CSV}__novi_sad_brojaci_bicikala.csv",
        SRC_NS_GJ: tmp / f"{SRC_NS_GJ}__novi_sad_biciklisticke_staze.geojson",
        SRC_BT_TXT: tmp / f"{SRC_BT_TXT}__bitola_javno_osvetluvanje_belezka.txt",
        SRC_BT_CSV: tmp / f"{SRC_BT_CSV}__bitola_registar_drvja.csv",
        SRC_BT_GJ: tmp / f"{SRC_BT_GJ}__bitola_parkovi.geojson",
    }
    make_pdf_lviv(files[SRC_LV_PDF], w)
    make_xlsx_lviv(files[SRC_LV_XLS], w)
    make_note_tirana(files[SRC_TI_MD], w)
    make_csv_buses(files[SRC_TI_CSV], w)
    make_pdf_odesa(files[SRC_OD_PDF], w)
    make_xlsx_odesa(files[SRC_OD_XLS], w)
    make_note_novi_sad(files[SRC_NS_MD], w)
    make_csv_counters(files[SRC_NS_CSV], w)
    make_geojson_lanes(files[SRC_NS_GJ], w)
    make_note_bitola(files[SRC_BT_TXT], w)
    make_csv_trees(files[SRC_BT_CSV], w)
    make_geojson_parks(files[SRC_BT_GJ], w)
    return list(files.values())


# ---------------------------------------------------------------- questions (answers computed from the data)

def build_questions(w: dict) -> Qs:
    q = Qs()

    # ============================== English (Lviv)
    q.add("energy", "en", "lookup_text",
          "According to the Lviv municipal waste review, what is the annual capacity of the city sorting plant in tonnes?",
          [SRC_LV_PDF], f"The sorting plant has an annual capacity of {n0(w['lv_plant_cap'])} tonnes.",
          [(SRC_LV_PDF, "p. 2", f"annual capacity of {n0(w['lv_plant_cap'])} tonnes of mixed recyclable waste")])

    pct = (w["lv_total23"] - w["lv_total19"]) / w["lv_total19"] * 100
    verb = "increased" if pct >= 0 else "decreased"
    q.add("energy", "en", "text_pct_change",
          "By what percentage did the total municipal waste collected in Lviv change between 2019 and 2023 according to the waste review?",
          [SRC_LV_PDF], f"Total municipal waste {verb} by {abs(pct):.1f}% between 2019 and 2023.",
          [(SRC_LV_PDF, "p. 1", f"{n0(w['lv_total19'])} tonnes in 2019 and {n0(w['lv_total23'])} tonnes in 2023")])

    syk = next(r for r in w["lv"] if r["district"] == "Sykhivskyi")
    idx = w["lv"].index(syk) + 3
    kg = syk["waste"] * 1000 / w["lv_sykhiv_pop"]
    q.add("energy", "en", "two_source",
          "Using the district waste table and the population given in the waste review, how many kilograms of waste per resident were collected in Sykhivskyi district in 2023?",
          [SRC_LV_XLS, SRC_LV_PDF], f"About {kg:.1f} kg of waste per resident ({n0(syk['waste'])} t over {n0(w['lv_sykhiv_pop'])} residents).",
          [(SRC_LV_XLS, f"Waste 2023!A{idx}:C{idx}", f"Sykhivskyi waste collected 2023 = {syk['waste']} t"),
           (SRC_LV_PDF, "p. 2", f"Sykhivskyi district has {n0(w['lv_sykhiv_pop'])} residents")])

    q.add("energy", "en", "trap_not_in_sources",
          "What is the landfill gate fee per tonne charged to waste contractors in Lviv?",
          [SRC_LV_PDF, SRC_LV_XLS], ABSTAIN,
          [(SRC_LV_PDF, "p. 2", "disposal fees are set in a separate council decision and are not in the review")])

    # ============================== Albanian (Tirana)
    q.add("transport", "sq", "lookup_text",
          "Sipas njoftimit të Bashkisë së Tiranës, sa stacione të reja të biçikletave të përbashkëta do të hapen në vitin 2025?",
          [SRC_TI_MD], f"{w['ti_new_stations']} new bike-sharing stations will open in 2025.",
          [(SRC_TI_MD, "line 5", f"do të hapen {w['ti_new_stations']} stacione të reja të biçikletave të përbashkëta")])

    ele = [b for b in w["buses"] if b["fuel"] == "Elektrik"]
    rows_e = ", ".join(f"A{i + 2}:F{i + 2}" for i, b in enumerate(w["buses"]) if b["fuel"] == "Elektrik")
    mean_e = sum(b["km"] for b in ele) / len(ele)
    q.add("transport", "sq", "table_mean",
          "Sa është mesatarja e kilometrave të përshkuar në vitin 2023 nga autobusët me karburant Elektrik në regjistrin e autobusëve shkollorë të Tiranës?",
          [SRC_TI_CSV], f"Electric buses drove {n1(mean_e)} km on average in 2023.",
          [(SRC_TI_CSV, f"rows {rows_e}", f"mean Km 2023 over {len(ele)} buses with Karburanti == Elektrik")])

    old = [(i, b) for i, b in enumerate(w["buses"]) if b["fuel"] == "Dizel" and b["year"] < 2015]
    q.add("transport", "sq", "table_count_filter",
          "Sa autobusë me karburant Dizel në regjistrin e autobusëve shkollorë janë të vitit para 2015 (viti i prodhimit më i vogël se 2015)?",
          [SRC_TI_CSV], f"{len(old)} diesel buses were built before 2015.",
          [(SRC_TI_CSV, "rows " + ", ".join(f"A{i + 2}:F{i + 2}" for i, _ in old), "Karburanti == Dizel and Viti < 2015")])

    q.add("transport", "sq", "trap_year_outside",
          "Sa kilometra gjithsej kanë përshkuar autobusët shkollorë të Tiranës në vitin 2021?",
          [SRC_TI_CSV], ABSTAIN, [(SRC_TI_CSV, "header", "the register has a single km column, Km 2023")])

    # ============================== Serbian (Novi Sad)
    pct = (w["ns_trips22"] - w["ns_trips18"]) / w["ns_trips18"] * 100
    q.add("transport", "sr", "text_pct_change",
          "За колико процената се променио просечан дневни број вожњи бициклом у Новом Саду између 2018. и 2022. године према белешци о бициклистичком саобраћају?",
          [SRC_NS_MD], f"The average daily number of bicycle trips {'rose' if pct >= 0 else 'fell'} by {abs(pct):.1f}% between 2018 and 2022.",
          [(SRC_NS_MD, "lines 5-6", f"{eu_int(w['ns_trips18'])} вожњи у 2018, {eu_int(w['ns_trips22'])} вожњи у 2022")])

    sums: Counter = Counter()
    for c in w["ns_counters"]:
        sums[c["district"]] += c["count"]
    best, bv = sums.most_common(1)[0]
    q.add("transport", "sr", "table_extreme",
          "Koja gradska četvrt ima najveći ukupan broj biciklista u 2022. godini prema registru brojača bicikala u Novom Sadu?",
          [SRC_NS_CSV], f"{best} has the most cyclists in 2022 ({n0(bv)} in total).",
          [(SRC_NS_CSV, "rows 2-15", f"sum of Biciklisti 2022 grouped by Gradska četvrt; {best} = {bv}")])

    prot = [ln for ln in w["ns_lanes"] if ln["type"] == "protected"]
    total = sum(length_km(ln["pts"]) for ln in prot)
    q.add("transport", "sr", "spatial_length_sum",
          "Kolika je ukupna dužina zaštićenih biciklističkih staza (tip protected) u sloju biciklističkih staza Novog Sada, u kilometrima?",
          [SRC_NS_GJ], f"The protected bicycle lanes are {total:.2f} km long in total.",
          [(SRC_NS_GJ, "features " + ", ".join(ln["id"] for ln in prot), f"sum of LineString lengths {total:.2f} km (UTM 34N)")])

    q.add("transport", "sr", "trap_not_in_sources",
          "Колико кошта годишња претплатна карта за јавни превоз у Новом Саду?",
          [SRC_NS_MD], ABSTAIN, [(SRC_NS_MD, "line 8", "fares are explicitly outside the note")])

    # ============================== Ukrainian (Odesa)
    q.add("energy", "uk", "lookup_text",
          "Скільки насосних станцій діяло у водопровідній мережі Одеси у 2023 році згідно зі звітом водоканалу?",
          [SRC_OD_PDF], f"{w['od_pumps']} pumping stations were in operation in 2023.",
          [(SRC_OD_PDF, "p. 2", f"діяло {w['od_pumps']} насосних станцій")])

    ind = [(i, r) for i, r in enumerate(w["od"]) if r["sector"] == "Industrial"]
    s_ind = sum(r["use"] for _, r in ind)
    q.add("energy", "uk", "table_sum_filter",
          "Яке сумарне споживання води промисловим сектором у всіх районах Одеси у 2023 році за таблицею споживання, у тисячах кубометрів?",
          [SRC_OD_XLS], f"Industrial water consumption in 2023 was {n1(s_ind)} thousand m3 in total.",
          [(SRC_OD_XLS, "Споживання!" + ", ".join(f"C{i + 3}" for i, _ in ind), "Сектор == Промисловий, sum of column C")])

    ki = next((i, r) for i, r in enumerate(w["od"]) if r["district"] == "Kyivskyi" and r["sector"] == "Household")
    lpd = ki[1]["use"] * 1_000_000 / (w["od_kyiv_pop"] * 365)
    q.add("energy", "uk", "two_source",
          "Скільки літрів води на добу у 2023 році припадає на одного жителя Київського району Одеси, якщо взяти побутове споживання з таблиці та кількість жителів зі звіту (у році 365 діб)?",
          [SRC_OD_XLS, SRC_OD_PDF], f"About {lpd:.1f} litres per resident per day ({n1(ki[1]['use'])} thousand m3 over {n0(w['od_kyiv_pop'])} residents).",
          [(SRC_OD_XLS, f"Споживання!C{ki[0] + 3}", f"Київський, Побутовий = {eu(ki[1]['use'], 1)} тис. м3"),
           (SRC_OD_PDF, "p. 2", f"У Київському районі проживає {space_int(w['od_kyiv_pop'])} жителів")])

    q.add("energy", "uk", "trap_year_outside",
          "Яким було споживання води у Приморському районі Одеси у 2025 році?",
          [SRC_OD_XLS], ABSTAIN, [(SRC_OD_XLS, "header", "the table has the year 2023 only")])

    # ============================== Macedonian (Bitola)
    q.add("energy", "mk", "lookup_text",
          "Колку светилки се заменети со LED технологија во Битола во 2023 година според белешката за јавното осветлување?",
          [SRC_BT_TXT], f"{n0(w['bt_led'])} street lights were replaced with LED in 2023.",
          [(SRC_BT_TXT, "line 4", f"се заменети {eu_int(w['bt_led'])} светилки со LED технологија")])

    tot = sum(t["n"] for t in w["bt_trees"])
    linden = next(t for t in w["bt_trees"] if t["species"] == "Липа")
    share = linden["n"] / tot * 100
    q.add("greenery", "mk", "table_share",
          "Кој процент од сите дрвја во регистарот на дрвја на Битола отпаѓа на липите?",
          [SRC_BT_CSV], f"Lindens (Липа) make up {share:.1f}% of all registered trees ({n0(linden['n'])} of {n0(tot)}).",
          [(SRC_BT_CSV, "rows 2-9", f"Липа = {linden['n']} of {tot} trees")])

    big = max(w["bt_parks"], key=lambda p: p["ha"])
    q.add("greenery", "mk", "spatial_area_max",
          "Кој парк во слојот на паркови на Битола има најголема површина и колку хектари изнесува таа?",
          [SRC_BT_GJ], f"{big['name']} is the largest park, about {big['ha']:.1f} ha.",
          [(SRC_BT_GJ, f"feature {big['id']}", f"{big['name']} polygon area {big['ha']:.1f} ha (UTM 34N)")])

    diff = w["bt_budget24"] - w["bt_budget23"]
    q.add("energy", "mk", "text_calc",
          "За колку милиони евра е поголем планираниот буџет за јавно осветлување за 2024 година од буџетот за 2023 година?",
          [SRC_BT_TXT], f"The planned 2024 budget is EUR {diff:.2f} million higher ({w['bt_budget24']:.2f} versus {w['bt_budget23']:.2f}).",
          [(SRC_BT_TXT, "lines 5-6", f"{comma_dec(w['bt_budget23'], 2)} милиони евра во 2023, {comma_dec(w['bt_budget24'], 2)} милиони евра во 2024")])

    return q


# ---------------------------------------------------------------- main

def main(out: Path) -> None:
    rng = random.Random(SEED)
    w = build_world(rng)
    out.mkdir(parents=True, exist_ok=True)
    files = make_sources(out / "_build", w)
    zpath = out / "SourceMaterials.json"   # a zip with a .json name, like the real data
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, f"SourceMaterials/{p.name}")
    for p in files:
        p.unlink()
    (out / "_build").rmdir()

    rows = build_questions(w).rows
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
    meta = out.parent / f"{out.name}_meta.csv"
    with meta.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["ID", "lang", "type"])
        for r in rows:
            wr.writerow([r["ID"], r["lang"], r["type"]])

    print(f"heldout2 fixture written to {out}: {len(files)} sources, {len(rows)} questions; meta {meta}")
    langs = Counter(r["lang"] for r in rows)
    types = Counter(r["type"] for r in rows)
    print("by language:", dict(langs))
    for t, n in sorted(types.items()):
        print(f"  {t:<22}{n:>3}")
    assert len(rows) == 20 and set(langs.values()) == {4} and set(langs) == {"en", "sq", "sr", "uk", "mk"}
    assert sum(1 for r in rows if r["type"].startswith("trap_")) == 4


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tests/fixtures/heldout2"))
