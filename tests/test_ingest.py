"""Tests for cityqa.ingest using small synthetic files."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from cityqa import ingest
from cityqa.ingest import (
    cityjson_attribute_table,
    extract_zip_safely,
    ingest_dir,
    iter_chunks,
    load_features,
    load_table,
)


def chunks(path: Path, root: Path, sid: str | None = None):
    return list(iter_chunks(path, root, sid))


# ---------- helpers that build synthetic files ----------

def make_pdf(path: Path) -> None:
    from pdfgen import PdfBuilder

    doc = PdfBuilder()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Skopje air quality report: PM10 exceeded the daily limit on 41 days in 2023.")
    doc.new_page()  # blank page, needs OCR
    p3 = doc.new_page()  # long page: must be split into windows
    y = 60
    for i in range(60):
        p3.insert_text((40, y), f"Line {i}: the municipality reported measurement number {i} at station Centar.", fontsize=8)
        y += 11
    doc.save(path)


def make_table_pdf(path: Path) -> None:
    from pdfgen import PdfBuilder

    doc = PdfBuilder()
    page = doc.new_page()
    page.insert_text((72, 60), "Budget overview of the city districts for the year.", fontsize=11)
    x0, y0, cw, rh = 72, 100, 120, 24
    rows = [["District", "Budget", "Year"], ["Centar", "1200", "2023"], ["Karpos", "900", "2023"]]
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            rect = (x0 + c * cw, y0 + r * rh, x0 + (c + 1) * cw, y0 + (r + 1) * rh)
            page.draw_rect(rect, width=0.8)
            page.insert_text((rect[0] + 4, rect[3] - 8), val, fontsize=10)
    doc.save(path)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "src"
    r.mkdir()
    return r


CITYJSON = {
    "type": "CityJSON",
    "version": "2.0",
    "transform": {"scale": [0.001, 0.001, 0.001], "translate": [100.0, 200.0, 0.0]},
    "metadata": {"referenceSystem": "https://www.opengis.net/def/crs/EPSG/0/7415", "title": "Test tile"},
    "CityObjects": {
        "NL.IMBAG.Pand.1": {
            "type": "Building",
            "attributes": {"b3_h_dak_max": 12.5, "oorspronkelijkbouwjaar": 1987, "status": "Pand in gebruik"},
            "geometry": [{"type": "Solid", "lod": "2.2", "boundaries": [[[[0, 1, 2]]]]}],
            "children": ["NL.IMBAG.Pand.1-0"],
        },
        "NL.IMBAG.Pand.1-0": {
            "type": "BuildingPart",
            "attributes": {"b3_h_dak_max": 12.5},
            "parents": ["NL.IMBAG.Pand.1"],
            "geometry": [],
        },
        "NL.IMBAG.Pand.2": {"type": "Building", "attributes": {"b3_h_dak_max": 7.0, "oorspronkelijkbouwjaar": 1923}},
    },
    "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
}


# ---------- PDF ----------

def test_pdf_pages_ocr_and_windows(root: Path):
    f = root / "SRC_aaa111__report.pdf"
    make_pdf(f)
    cs = chunks(f, root)
    assert all(c.source_id == "SRC_aaa111" and c.file == "SRC_aaa111__report.pdf" for c in cs)
    p1 = [c for c in cs if c.locator == "p. 1" and c.kind == "text"]
    assert len(p1) == 1 and "PM10" in p1[0].text
    ocr = [c for c in cs if c.kind == "ocr_needed"]
    assert len(ocr) == 1 and ocr[0].locator == "p. 2" and ocr[0].meta == {"page": 2}
    p3 = [c for c in cs if c.locator == "p. 3" and c.kind == "text"]
    assert len(p3) >= 2
    assert [c.meta["part"] for c in p3] == list(range(1, len(p3) + 1))
    assert all(len(c.text) <= 1300 for c in p3)


def test_pdf_ocr_hook_is_used(root: Path, monkeypatch: pytest.MonkeyPatch):
    f = root / "scan.pdf"
    make_pdf(f)
    monkeypatch.setattr(ingest, "ocr_page", lambda path, n: "Recognised text from the scan page" if n == 2 else None)
    kinds = {c.locator: c.kind for c in chunks(f, root) if c.locator == "p. 2"}
    assert kinds == {"p. 2": "ocr"}


def test_pdf_encrypted_and_corrupt_do_not_stop_the_run(root: Path):
    from pdfgen import write_encrypted_pdf

    make_pdf(root / "SRC_ccc333__good.pdf")
    write_encrypted_pdf(root / "SRC_ddd444__locked.pdf", "secret text here and more text for chunk")
    (root / "SRC_eee555__garbage.pdf").write_bytes(b"%PDF-1.7\n" + bytes(range(256)) * 20)
    with pytest.raises(ValueError):
        chunks(root / "SRC_ddd444__locked.pdf", root)
    stats = ingest_dir(root, root.parent / "out.jsonl", None)
    assert stats["chunks"] > 0
    assert {Path(e["file"]).name for e in stats["errors"]} == {"SRC_ddd444__locked.pdf", "SRC_eee555__garbage.pdf"}


def test_pdf_table(root: Path):
    f = root / "SRC_bbb222__budget.pdf"
    make_table_pdf(f)
    tables = [c for c in chunks(f, root) if c.kind == "table"]
    assert tables, "pdfplumber should detect the drawn grid"
    assert tables[0].locator == "p. 1, table 1"
    lines = tables[0].text.splitlines()
    assert lines[0] == "District | Budget | Year"
    assert "Centar | 1200 | 2023" in lines


# ---------- spreadsheets ----------

def test_xlsx_title_row_and_locators(root: Path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Assets"
    ws["A1"] = "Asset register of Skopje 2023"  # title row
    ws.append([])
    ws.append(["Asset", "Type", "Value"])  # header at row 3
    ws.append(["Бунар 1", "well", 1200.5])  # row 4
    ws.append([None, None, None])  # row 5 empty
    ws.append(["Pump Ç", "pump", 300])  # row 6
    ws2 = wb.create_sheet("Second sheet")
    ws2.append(["a", "b"])
    ws2.append([1, 2])
    f = root / "SRC_ccc333__assets.xlsx"
    wb.save(f)

    cs = chunks(f, root)
    rows = [c for c in cs if c.kind == "table_row" and c.meta["sheet"] == "Assets"]
    assert [c.locator for c in rows] == ["Assets!A4:C4", "Assets!A6:C6"]
    assert rows[0].text == "Sheet: Assets | Asset: Бунар 1 | Type: well | Value: 1200.5"
    assert "Pump Ç" in rows[1].text
    summ = [c for c in cs if c.kind == "table" and c.meta["sheet"] == "Assets"][0]
    assert summ.locator == "Sheet Assets"
    assert "Columns: Asset, Type, Value" in summ.text and "Rows: 2" in summ.text
    assert "Asset register of Skopje 2023" in summ.text
    other = [c for c in cs if c.kind == "table_row" and c.meta["sheet"] == "Second sheet"][0]
    assert other.locator == "'Second sheet'!A2:B2"

    df = load_table(f, "Assets")
    assert list(df.columns) == ["Asset", "Type", "Value", "__locator__"]
    assert df["__locator__"].tolist() == ["Assets!A4:C4", "Assets!A6:C6"]
    assert df["Value"].tolist() == [1200.5, 300]
    assert load_table(f)["Asset"].tolist() == ["Бунар 1", "Pump Ç"]  # default: first sheet with data


def test_csv_semicolon_decimal_comma(root: Path):
    pytest.importorskip("pandas")
    f = root / "SRC_ddd444__parks.csv"
    f.write_text("Park;Area;Trees\nГоце Делчев;12,5;300\nÇarshia;3,25;40\n\n", encoding="utf-8")
    cs = chunks(f, root)
    rows = [c for c in cs if c.kind == "table_row"]
    assert [c.locator for c in rows] == ["row 2", "row 3"]
    assert rows[0].text == "Sheet: SRC_ddd444__parks | Park: Гоце Делчев | Area: 12,5 | Trees: 300"
    summ = [c for c in cs if c.kind == "table"][0]
    assert "Columns: Park, Area, Trees" in summ.text and "Rows: 2" in summ.text
    df = load_table(f)
    assert df["Area"].tolist() == [12.5, 3.25]
    assert df["Trees"].tolist() == [300, 40]
    assert df["__locator__"].tolist() == ["row 2", "row 3"]


def test_csv_cp1251_encoding(root: Path):
    f = root / "data.csv"
    f.write_bytes("Име,Град\nМарија,Скопје\nПетар,Битола\n".encode("cp1251"))
    rows = [c for c in chunks(f, root) if c.kind == "table_row"]
    assert "Име: Марија" in rows[0].text and "Град: Битола" in rows[1].text


# ---------- GeoJSON / JSON ----------

def test_geojson_features_with_metrics(root: Path):
    pytest.importorskip("shapely")
    pytest.importorskip("pyproj")
    pytest.importorskip("ijson")
    gj = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "id": "p1", "properties": {"name": "Park Zena Borec", "kind": "park"},
             "geometry": {"type": "Polygon", "coordinates": [[[21.43, 41.99], [21.431, 41.99], [21.431, 41.991],
                                                              [21.43, 41.991], [21.43, 41.99]]]}},
            {"type": "Feature", "properties": {"name": "Bulevar", "id": 77},
             "geometry": {"type": "LineString", "coordinates": [[21.43, 42.0], [21.44, 42.0]]}},
            {"type": "Feature", "properties": {"name": "no geometry"}, "geometry": None},
        ],
    }
    f = root / "SRC_eee555__layer.geojson"
    f.write_text(json.dumps(gj), encoding="utf-8")
    cs = chunks(f, root)
    assert [c.locator for c in cs] == ["feature p1", "feature 77", "feature 2"]
    assert all(c.kind == "feature" for c in cs)
    area = cs[0].meta["area_m2"]
    assert 8000 < area < 10500  # about 83 m x 111 m
    assert "area_m2:" in cs[0].text and "name: Park Zena Borec" in cs[0].text
    assert 800 < cs[1].meta["length_m"] < 860
    assert "length_m:" in cs[1].text and "centroid lon/lat" in cs[1].text
    assert "geometry" not in cs[2].meta.get("geom_type", "")

    feats = load_features(f)
    assert [x["locator"] for x in feats] == ["feature p1", "feature 77", "feature 2"]
    assert feats[0]["geometry"].geom_type == "Polygon" and feats[2]["geometry"] is None
    assert feats[1]["properties"]["name"] == "Bulevar"


def test_generic_json_paths(root: Path):
    pytest.importorskip("ijson")
    data = {"city": "Skopje", "population": {"2021": 526502, "2002": 506926}, "districts": [{"name": "Centar"}, {"name": "Karpos"}]}
    f = root / "stats.json"
    f.write_text(json.dumps(data), encoding="utf-8")
    cs = chunks(f, root)
    assert len(cs) == 1  # small file: one window
    assert cs[0].locator == "$"
    assert "$.population.2021: 526502" in cs[0].text and "$.districts[1].name: Karpos" in cs[0].text
    big = {"rows": [{"name": f"item {i}", "note": "x" * 100} for i in range(100)]}
    g = root / "big.json"
    g.write_text(json.dumps(big), encoding="utf-8")
    cs = chunks(g, root)
    assert len(cs) > 3 and all(len(c.text) <= 1400 for c in cs)
    assert cs[0].locator.startswith("$.rows[0..")


# ---------- CityJSON ----------

def test_cityjson_single_file(root: Path):
    pytest.importorskip("ijson")
    f = root / "SRC_535ab8cab643__3dbag_page_a.json"
    f.write_text(json.dumps(CITYJSON), encoding="utf-8")
    cs = chunks(f, root)
    feats = [c for c in cs if c.kind == "feature"]
    assert [c.locator for c in feats] == ["CityObject NL.IMBAG.Pand.1", "CityObject NL.IMBAG.Pand.1-0", "CityObject NL.IMBAG.Pand.2"]
    assert all(c.source_id == "SRC_535ab8cab643" for c in cs)
    assert "type: Building" in feats[0].text and "b3_h_dak_max: 12.5" in feats[0].text
    assert "oorspronkelijkbouwjaar: 1987" in feats[0].text and "lod: 2.2" in feats[0].text
    assert "vertices" not in feats[0].text
    assert feats[0].meta["crs"].endswith("7415")
    meta = [c for c in cs if c.kind == "meta"]
    assert meta and "Test tile" in meta[0].text

    df = cityjson_attribute_table(f)
    assert df["id"].tolist() == ["NL.IMBAG.Pand.1", "NL.IMBAG.Pand.1-0", "NL.IMBAG.Pand.2"]
    assert df["b3_h_dak_max"].tolist() == [12.5, 12.5, 7.0]
    assert df["__locator__"].iloc[2] == "CityObject NL.IMBAG.Pand.2"
    assert df["type"].tolist() == ["Building", "BuildingPart", "Building"]


def test_cityjsonseq(root: Path):
    pytest.importorskip("ijson")
    header = {"type": "CityJSON", "version": "2.0", "transform": {"scale": [0.001] * 3, "translate": [0, 0, 0]},
              "metadata": {"referenceSystem": "EPSG:7415"}, "CityObjects": {}, "vertices": []}
    feats = [
        {"type": "CityJSONFeature", "id": "b1", "CityObjects": {
            "b1": {"type": "Building", "attributes": {"b3_h_dak_max": 9.1}, "children": ["b1-0"]},
            "b1-0": {"type": "BuildingPart", "attributes": {"b3_h_dak_max": 9.1}, "parents": ["b1"]}}, "vertices": [[0, 0, 0]]},
        {"type": "CityJSONFeature", "id": "b2", "CityObjects": {"b2": {"type": "Building", "attributes": {"oorspronkelijkbouwjaar": 2001}}},
         "vertices": []},
    ]
    f = root / "SRC_fff666__tile.city.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in [header, *feats]) + "\n", encoding="utf-8")
    cs = [c for c in chunks(f, root) if c.kind == "feature"]
    assert [c.locator for c in cs] == ["CityObject b1", "CityObject b1-0", "CityObject b2"]
    assert "oorspronkelijkbouwjaar: 2001" in cs[2].text and cs[0].meta["crs"] == "EPSG:7415"
    df = cityjson_attribute_table(f)
    assert df["id"].tolist() == ["b1", "b1-0", "b2"]
    assert df["oorspronkelijkbouwjaar"].dropna().tolist() == [2001]


# ---------- text, docx, images ----------

def test_text_markdown_and_docx_and_image(root: Path):
    lines = [f"Paragraph {i} about Skopje waste collection routes and the schedule." for i in range(60)]
    t = root / "notes.md"
    t.write_text("\n".join(lines), encoding="utf-8")
    cs = chunks(t, root)
    assert len(cs) >= 3 and cs[0].locator.startswith("lines 1-") and cs[0].source_id == "notes"
    assert all(len(c.text) <= 1300 for c in cs)
    last_b = int(cs[-1].locator.split("-")[1])
    assert last_b == 60

    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    xml = (f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{w}"><w:body>'
           '<w:p><w:r><w:t>Первиот параграф</w:t></w:r></w:p><w:p/>'
           '<w:p><w:r><w:t>Second</w:t></w:r><w:r><w:t xml:space="preserve"> paragraph</w:t></w:r></w:p>'
           '</w:body></w:document>')
    d = root / "SRC_ggg777__doc.docx"
    with zipfile.ZipFile(d, "w") as zf:
        zf.writestr("word/document.xml", xml)
    dc = chunks(d, root)
    assert len(dc) == 1 and dc[0].locator == "para 1-2"
    assert "Первиот параграф Second paragraph" == dc[0].text

    img = root / "scan.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    ic = chunks(img, root)
    assert len(ic) == 1 and ic[0].kind == "ocr_needed"


def test_source_id_resolution(root: Path):
    sub = root / "SRC_abc123" / "files"
    sub.mkdir(parents=True)
    f = sub / "plain.txt"
    f.write_text("hello world, this is some text", encoding="utf-8")
    c = chunks(f, root)[0]
    assert c.source_id == "SRC_abc123" and c.file == "SRC_abc123/files/plain.txt"
    assert chunks(f, root, "SRC_override")[0].source_id == "SRC_override"


# ---------- zip ----------

def test_zip_slip_members_skipped_and_safe_zip_extracted(tmp_path: Path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("ok.txt", "fine")
        zf.writestr("../evil.txt", "boom")
    files = extract_zip_safely(bad, tmp_path / "out_bad")   # the traversal member is skipped, the rest extracted
    assert [p.name for p in files] == ["ok.txt"]
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "out_bad" / "evil.txt").exists()

    absolute = tmp_path / "abs.zip"
    with zipfile.ZipFile(absolute, "w") as zf:
        zf.writestr("/etc/passwd", "x")
    assert extract_zip_safely(absolute, tmp_path / "out_abs") == []
    assert not (tmp_path / "out_abs" / "etc").exists()

    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr("a/b.txt", "text inside the archive")
    files = extract_zip_safely(good, tmp_path / "out_good")
    assert [p.name for p in files] == ["b.txt"] and files[0].read_text() == "text inside the archive"


def test_zip_ingested_through_iter_chunks(root: Path):
    z = root / "SRC_hhh888__bundle.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("inner/readme.txt", "Inner file content about Skopje water supply network.")
    cs = chunks(z, root)
    assert len(cs) == 1
    assert cs[0].file == "SRC_hhh888__bundle.zip/inner/readme.txt" and cs[0].source_id == "SRC_hhh888"


# ---------- ingest_dir ----------

def test_ingest_dir_with_manifest_errors_and_cap(root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (root / "a.txt").write_text("alpha beta gamma delta", encoding="utf-8")
    (root / "SRC_zzz999__b.csv").write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
    (root / "broken.json").write_text("{not valid json", encoding="utf-8")
    (root / "broken.pdf").write_bytes(b"this is not a pdf")
    (root / "weird.bin").write_bytes(b"\x00\x01")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("File Name,Source ID,Title\na.txt,SRC_manifest1,Alpha\n", encoding="utf-8")
    out = tmp_path / "out" / "chunks.jsonl"

    stats = ingest_dir(root, out, manifest)
    assert stats["files"] == 4 and stats["skipped"] == ["weird.bin"]
    assert {e["file"] for e in stats["errors"]} == {"broken.json", "broken.pdf"}
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == stats["chunks"] and sum(stats["chunks_by_kind"].values()) == stats["chunks"]
    by_file = {r["file"]: r for r in rows}
    assert by_file["a.txt"]["source_id"] == "SRC_manifest1"
    assert by_file["SRC_zzz999__b.csv"]["source_id"] == "SRC_zzz999"

    # per-file cap
    monkeypatch.setattr(ingest, "MAX_CHUNKS_PER_FILE", 5)
    (root / "many.csv").write_text("n\n" + "\n".join(str(i) for i in range(50)), encoding="utf-8")
    capped = chunks(root / "many.csv", root)
    assert len(capped) == 5


def test_cli(root: Path, tmp_path: Path):
    (root / "a.txt").write_text("some text to ingest through the command line", encoding="utf-8")
    out = tmp_path / "cli.jsonl"
    assert ingest.main([str(root), str(out)]) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1


# ---------- zip limits and per-member chunk cap ----------

def test_zip_cap_is_64_gib_and_disk_space_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert ingest.ZIP_MAX_BYTES == 64 * 1024**3
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("x.txt", "x" * 5000)
    monkeypatch.setattr(ingest, "_free_bytes", lambda p: 1024**3 + 100)   # 100 bytes usable
    with pytest.raises(OSError, match="not enough disk space"):
        extract_zip_safely(z, tmp_path / "out")
    assert not (tmp_path / "out" / "x.txt").exists()
    monkeypatch.setattr(ingest, "_free_bytes", lambda p: 1024**3 + 10_000)
    assert len(extract_zip_safely(z, tmp_path / "out")) == 1
    with pytest.raises(ValueError, match="limit"):
        extract_zip_safely(z, tmp_path / "out2", max_bytes=100)


def test_chunk_cap_is_per_zip_member_and_recorded(root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ingest, "MAX_CHUNKS_PER_FILE", 5)
    z = root / "SRC_zip001__bundle.zip"
    rows = "n\n" + "\n".join(str(i) for i in range(50))
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("one.csv", rows)
        zf.writestr("two.csv", "n\n1\n2\n3\n")
        zf.writestr("three.csv", "n\n7\n8\n9\n")
    out = tmp_path / "c.jsonl"
    stats = ingest_dir(root, out)
    by_file: dict[str, int] = {}
    for line in out.read_text(encoding="utf-8").splitlines():
        f = json.loads(line)["file"]
        by_file[f] = by_file.get(f, 0) + 1
    # Without a per-member cap the zip total would have stopped at 5 chunks.
    assert by_file["SRC_zip001__bundle.zip/one.csv"] == 5
    assert by_file["SRC_zip001__bundle.zip/two.csv"] >= 3 and by_file["SRC_zip001__bundle.zip/three.csv"] >= 3
    assert stats["capped"] == ["SRC_zip001__bundle.zip/one.csv"]


def test_plain_file_cap_recorded_in_stats(root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ingest, "MAX_CHUNKS_PER_FILE", 5)
    (root / "many.csv").write_text("n\n" + "\n".join(str(i) for i in range(50)), encoding="utf-8")
    (root / "few.csv").write_text("n\n1\n2\n", encoding="utf-8")
    stats = ingest_dir(root, tmp_path / "c.jsonl")
    assert stats["capped"] == ["many.csv"]


def test_source_id_for_file_matches_ingest(root: Path, tmp_path: Path):
    (root / "SRC_dir9" / "d").mkdir(parents=True)
    f1 = root / "SRC_dir9" / "d" / "t.csv"
    f1.write_text("a\n1\n", encoding="utf-8")
    f2 = root / "m.csv"
    f2.write_text("a\n1\n", encoding="utf-8")
    f3 = root / "free.csv"
    f3.write_text("a\n1\n", encoding="utf-8")
    man = tmp_path / "man.csv"
    man.write_text("Source ID,File Name\nSRC_m1,m.csv\n", encoding="utf-8")
    mapping = ingest.load_manifest(man)
    assert ingest.source_id_for_file(f1, root, mapping) == "SRC_dir9"
    assert ingest.source_id_for_file(f2, root, mapping) == "SRC_m1"
    assert ingest.source_id_for_file(f3, root, mapping) is None
    out = tmp_path / "c.jsonl"
    ingest_dir(root, out, man)
    sids = {json.loads(l)["file"]: json.loads(l)["source_id"] for l in out.read_text(encoding="utf-8").splitlines()}
    assert sids["SRC_dir9/d/t.csv"] == "SRC_dir9" and sids["m.csv"] == "SRC_m1"


# ---------- OCR budget ----------

def _blank_pdf(path: Path, pages: int) -> None:
    from pdfgen import PdfBuilder

    doc = PdfBuilder()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "A page with a real text layer that must always be indexed.")
    for _ in range(pages):
        doc.new_page()
    doc.save(path)


def test_ocr_max_pages_per_document(root: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    f = root / "scans.pdf"
    _blank_pdf(f, 5)
    seen: list[int] = []
    monkeypatch.setattr(ingest, "ocr_page", lambda path, n: seen.append(n) or f"Recognised text of scan page {n}")
    monkeypatch.setenv("CITYQA_OCR_MAX_PAGES", "2")
    ingest.reset_ocr_budget()
    with caplog.at_level("WARNING", logger="cityqa.ingest"):
        cs = chunks(f, root)
    assert seen == [2, 3]                                   # only the first two blank pages were OCR'd
    kinds = {c.locator: c.kind for c in cs}
    assert kinds["p. 1"] == "text" and kinds["p. 2"] == "ocr" and kinds["p. 3"] == "ocr"
    assert kinds["p. 4"] == kinds["p. 5"] == kinds["p. 6"] == "ocr_needed"
    assert sum("OCR skipped" in r.message for r in caplog.records) == 1   # one warning per document


def test_ocr_total_time_budget_for_the_run(root: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    f = root / "scans.pdf"
    _blank_pdf(f, 4)
    seen: list[int] = []
    clock = [0.0]
    monkeypatch.setattr(ingest, "_monotonic", lambda: clock[0])

    def slow_ocr(path, n):
        seen.append(n)
        clock[0] += 10.0                                    # every page "takes" 10 s
        return f"Recognised text of scan page {n}"

    monkeypatch.setattr(ingest, "ocr_page", slow_ocr)
    monkeypatch.setenv("CITYQA_OCR_BUDGET_S", "15")
    ingest.reset_ocr_budget()
    with caplog.at_level("WARNING", logger="cityqa.ingest"):
        cs = chunks(f, root)
    assert seen == [2, 3]                                   # 10 s < 15 s, 20 s >= 15 s: stop after page 3
    assert {c.locator: c.kind for c in cs}["p. 4"] == "ocr_needed"
    assert any("CITYQA_OCR_BUDGET_S" in r.message for r in caplog.records)
    # the budget is per run: a new run starts fresh
    ingest.reset_ocr_budget()
    seen.clear()
    chunks(f, root)
    assert seen == [2, 3]


def test_ocr_defaults_allow_normal_documents(root: Path, monkeypatch: pytest.MonkeyPatch):
    f = root / "scan.pdf"
    make_pdf(f)
    monkeypatch.delenv("CITYQA_OCR_MAX_PAGES", raising=False)
    monkeypatch.delenv("CITYQA_OCR_BUDGET_S", raising=False)
    monkeypatch.setattr(ingest, "ocr_page", lambda path, n: "Recognised text from the scan page")
    ingest.reset_ocr_budget()
    assert {c.locator: c.kind for c in chunks(f, root) if c.locator == "p. 2"} == {"p. 2": "ocr"}
