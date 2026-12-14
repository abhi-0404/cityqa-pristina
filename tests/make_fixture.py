"""Build a small synthetic competition folder that mimics the real layout.

    python tests/make_fixture.py tests/fixtures/mini

Creates Test.csv / Train.csv / SampleSubmission.md / SourceManifest.csv and a
SourceMaterials zip (deliberately saved with a .json name, like the real one)
holding a PDF report, a register spreadsheet (csv), an xlsx and a GeoJSON layer.
"""
from __future__ import annotations

import csv
import json
import sys
import zipfile
from pathlib import Path

import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdfgen import PdfBuilder  # noqa: E402

SRC_PDF = "SRC_aa11pdf"
SRC_REG = "SRC_bb22reg"
SRC_XLS = "SRC_cc33xls"
SRC_GEO = "SRC_dd44geo"

QUESTIONS = [
    ("Q_TR_001", "What is the total length of bus route 4 according to the transport report?", SRC_PDF,
     "Route 4 is 12.4 km long.", f"{SRC_PDF} | p. 1 | Route 4 length 12.4 km", "transport"),
    ("Q_TR_002", "How many buses in the fleet register are battery-electric?", SRC_REG,
     "18 buses are battery-electric.", f"{SRC_REG} | rows | Propulsion == Electric", "transport"),
    ("Q_EN_001", "What is the total heated floor area of all schools in the building register?", SRC_XLS,
     "The total heated floor area of schools is 9,600 m².", f"{SRC_XLS} | Buildings | Type == School", "energy"),
    ("Q_EN_002", "What was the city's public lighting budget in 2015?", SRC_PDF,
     "The provided sources do not contain enough information to answer this question.", f"{SRC_PDF} | p. 2 | not stated",
     "energy"),
    ("Q_GR_001", "Which park in the green cadastre has the largest area?", SRC_GEO,
     "Gradski Park is the largest.", f"{SRC_GEO} | feature P1 | Gradski Park", "greenery"),
]


def make_sources(tmp: Path) -> list[Path]:
    tmp.mkdir(parents=True, exist_ok=True)
    pdf = tmp / f"{SRC_PDF}__transport_report.pdf"
    doc = PdfBuilder()
    page = doc.new_page()
    for k, line in enumerate(["Pristina public transport review 2023.",
                              "Route 4 (Qendra - Arberia) has a total length of 12.4 km and 23 stops.",
                              "Route 7 runs every 15 minutes."]):
        page.insert_text((72, 72 + 14 * k), line, fontsize=10)
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Annex: maintenance depots and the 2024 ticketing reform.", fontsize=10)
    doc.save(pdf)

    reg = tmp / f"{SRC_REG}__fleet_register.csv"
    with reg.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["Bus ID", "Model", "Propulsion", "Year", "Seats"])
        props = ["Electric"] * 18 + ["Hybrid"] * 6 + ["Diesel"] * 96
        for i, p in enumerate(props, 1):
            w.writerow([f"B-{1000 + i}", "Model X" if p == "Electric" else "Model D", p, 2015 + i % 9, "45"])

    xls = tmp / f"{SRC_XLS}__buildings.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Buildings"
    ws.append(["Rivne municipal buildings register 2024"])
    ws.append(["Name", "Type", "Heated area (m2)", "Heat use (kWh/m2)"])
    for row in [("School No. 5", "School", 4200, 182), ("School No. 9", "School", 5400, 150),
                ("Kindergarten No. 12", "Kindergarten", 1300, 120), ("City Hall", "Office", 3100, 95)]:
        ws.append(list(row))
    wb.save(xls)

    geo = tmp / f"{SRC_GEO}__green_cadastre.geojson"

    def sq(lon, lat, d):
        return {"type": "Polygon", "coordinates": [[[lon, lat], [lon + d, lat], [lon + d, lat + d], [lon, lat + d], [lon, lat]]]}

    feats = [
        {"type": "Feature", "id": "P1", "properties": {"name": "Gradski Park", "type": "park"}, "geometry": sq(21.40, 42.00, 0.010)},
        {"type": "Feature", "id": "P2", "properties": {"name": "Zena Borec Park", "type": "park"}, "geometry": sq(21.43, 41.99, 0.003)},
        {"type": "Feature", "id": "P3", "properties": {"name": "Vodno forest strip", "type": "forest"}, "geometry": sq(21.42, 41.97, 0.005)},
    ]
    geo.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    return [pdf, reg, xls, geo]


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    files = make_sources(out / "_build")
    with zipfile.ZipFile(out / "SRC_ffff__3dbag_page_a.json", "w") as z:  # a zip with a .json name, like the real data
        for p in files:
            z.write(p, f"SourceMaterials/{p.name}")
    for p in files:
        p.unlink()
    (out / "_build").rmdir()

    with (out / "Test.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Domain", "Question", "Source_IDs"])
        for qid, q, src, *_rest, dom in QUESTIONS:
            w.writerow([qid, dom, q, src])
    with (out / "Train.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Domain", "Question", "Source_IDs", "Answer", "Evidence"])
        for qid, q, src, ans, ev, dom in QUESTIONS:
            w.writerow([qid, dom, q, src, ans, ev])
    with (out / "SourceManifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Source_ID", "File_Name", "Publisher", "Licence"])
        for p in files:
            w.writerow([p.name.split("__")[0], p.name, "synthetic", "CC-BY-4.0"])
    sample = ["# GenAI for Good submission", ""]
    for qid, *_ in QUESTIONS:
        sample += [f"## {qid}", "", "Answer text here.", "", "### Evidence", "", "- SRC_x | p. 1 | claim", ""]
    (out / "SampleSubmission.md").write_text("\n".join(sample), encoding="utf-8")
    print(f"fixture written to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/mini"))
