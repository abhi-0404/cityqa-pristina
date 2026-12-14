"""ODS reading, stacked / side-by-side workbook tables, record lookups and two-year comparisons."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd

from cityqa.ingest import iter_chunks, load_table, sheet_names
from cityqa.lookup import answer_lookup, id_tokens, stated_crs
from cityqa.periods import compare_periods, question_years

_NS = ('xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
       'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
       'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"')


def _cell(v) -> str:
    if v is None:
        return "<table:table-cell/>"
    if isinstance(v, tuple):   # (stored value, displayed text)
        return (f'<table:table-cell office:value-type="float" office:value="{v[0]}">'
                f"<text:p>{v[1]}</text:p></table:table-cell>")
    if isinstance(v, (int, float)):
        return f'<table:table-cell office:value-type="float" office:value="{v}"><text:p>{v}</text:p></table:table-cell>'
    return f'<table:table-cell office:value-type="string"><text:p>{v}</text:p></table:table-cell>'


def make_ods(path: Path, sheets: dict[str, list[list]]) -> None:
    body = ""
    for name, rows in sheets.items():
        body += f'<table:table table:name="{name}">'
        for r in rows:
            body += "<table:table-row>" + "".join(_cell(v) for v in r) + \
                    '<table:table-cell table:number-columns-repeated="1000"/></table:table-row>'
        body += '<table:table-row table:number-rows-repeated="1000"><table:table-cell/></table:table-row>'
        body += "</table:table>"
    xml = (f'<?xml version="1.0" encoding="UTF-8"?><office:document-content {_NS}><office:body>'
           f"<office:spreadsheet>{body}</office:spreadsheet></office:body></office:document-content>")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/vnd.oasis.opendocument.spreadsheet")
        z.writestr("content.xml", xml)


def test_ods_title_rows_header_display_values_and_markers(tmp_path: Path):
    p = tmp_path / "SRC_abc123__bus.ods"
    make_ods(p, {
        "Notes": [["Note number", "Note text"], ["note 1", "[z] = not applicable"]],
        "T1": [["Passenger journeys (millions)"], ["Table T1"],
               ["Year ending March", "London", "Rest of England"],
               [2019, (2198.4, "2,198"), (2113.2, "2,113")],
               [2025, (1821.3, "1,821"), "[z]"]],
    })
    assert sheet_names(p) == ["Notes", "T1"]
    df = load_table(p, "T1")
    assert list(df.columns)[:3] == ["Year ending March", "London", "Rest of England"]
    assert df["London"].tolist() == [2198, 1821]            # visible formatting, not stored decimals
    assert df["Rest of England"].tolist()[1] == "[z]"        # the marker stays visible
    assert df["__locator__"].tolist()[0] == "T1!A4:C4"
    assert "Passenger journeys" in df.attrs["title"]
    texts = [c.text for c in iter_chunks(p, tmp_path)]
    assert any("[z] = not applicable" in t for t in texts)


def test_stacked_blocks_and_side_by_side_tables(tmp_path: Path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Results"
    years = [2022, 2023, 2024]
    ws.append(["Energy (GWh)", None, None, None, None, None, "Per resident (kWh)"])
    blocks = {"Region": [("Heat", 10, 11, 12), ("Power", 20, 21, 24), ("Total", 30, 32, 36)],
              "CityA": [("Heat", 4, 5, 5), ("Power", 8, 9, 10), ("Total", 12, 14, 15)],
              "CityB": [("Heat", 6, 6, 7), ("Power", 12, 12, 14), ("Total", 18, 18, 21)]}
    for city, rows in blocks.items():
        ws.append([city, *years, "Change-% 2023-2024", None, city, *years])
        for item, *vals in rows:
            ws.append([item, *vals, round((vals[2] - vals[1]) / vals[1] * 100, 2), None, item, *[v * 100 for v in vals]])
    p = tmp_path / "energy.xlsx"
    wb.save(p)
    names = sheet_names(p)
    assert names == ["Results | Energy (GWh)", "Results | Per resident (kWh)"]
    df = load_table(p, names[0])
    assert list(df.columns)[:5] == ["Section", "Item", "2022", "2023", "2024"]
    assert len(df) == 9 and set(df["Section"]) == {"Region", "CityA", "CityB"}
    right = load_table(p, names[1])
    assert right["__locator__"].iloc[0].startswith("Results!G")
    assert right.loc[0, "2024"] == 1200

    q = "How much did total energy use in the metropolitan region rise from 2023 to 2024, in GWh and percent?"
    text, ev = compare_periods(q, df, "energy.xlsx")
    assert "Region: 32 in 2023 and 36 in 2024, so it rose by 4 GWh (12.50%)" in text
    q2 = "Compare CityA and CityB from 2023 to 2024: which had the largest increase and the fastest percentage growth?"
    text2, _ = compare_periods(q2, df, "energy.xlsx")
    assert "Largest increase: CityB (+3)" in text2 and "Fastest percentage growth: CityB (16.67%)" in text2
    # A phrase no label matches is mapped by the picker, which may only return the table's own labels.
    q3 = "Did heating consumption in CityA increase from 2023 to 2024?"
    text3, _ = compare_periods(q3, df, "energy.xlsx", pick=lambda s, labels, **k: ["Heat", "Bogus"])
    assert text3.startswith("CityA: 5 in 2023 and 5 in 2024")


def test_compare_years_as_rows_and_rest_of():
    df = pd.DataFrame({"Year ending March": [2019, 2020, 2025], "London [note 2]": [2198, 2091, 1821],
                       "England": [4311, 4075, 3672], "England outside London": [2113, 1984, 1851],
                       "__locator__": ["T!A3:D3", "T!A4:D4", "T!A5:D5"]})
    q = "Which is closer to its 2019 total: London or the rest of England? Compare 2025 with 2019 as a percentage."
    assert question_years(q) == [2019, 2025]
    text, ev = compare_periods(q, df, "t.ods")
    assert "82.85% of 2019" in text and "87.60% of 2019" in text
    assert "England: " not in text.replace("England outside London", "")
    assert "Closest to its 2019 level: England outside London" in text


def test_id_tokens_and_crs():
    q = "I'm checking TPO453 in trees-dataset-2026-06-23.csv. What were its made and confirmed dates in 2018?"
    assert id_tokens(q) == ["TPO453"]
    assert id_tokens("area of zone 1912/A1 in hectares, 3 km away, 2023/24") == ["1912/A1"]
    assert stated_crs("calculate in British National Grid metres") == 27700
    assert stated_crs("use EPSG:3067") == 3067


def test_record_lookup_fields_and_days(tmp_path: Path):
    df = pd.DataFrame({"reference": ["TPO1", "TPO453"], "name": ["a", "b"],
                       "made_date": ["2017-01-01", "2018-04-20"], "confirmed_date": ["2017-02-01", "2018-05-25"],
                       "entry_date": ["2017-02-01", "2018-05-25"], "__locator__": ["row 2", "row 3"]})
    q = ("I'm checking TPO453 in the register trees.csv. What were its made and confirmed dates, and how many "
         "calendar days elapsed between them, excluding the starting day?")
    text, ev = answer_lookup(q, [("SRC_x", tmp_path / "SRC_x__trees.csv", None, df)])
    assert "made date: 20 April 2018" in text and "confirmed date: 25 May 2018" in text
    assert "was 35 calendar days" in text and "entry" not in text
    assert ev[0][1].endswith("row 3")
    # An aggregation that mentions an id is not a lookup.
    assert answer_lookup("How many trees does TPO453 protect in total?",
                         [("SRC_x", tmp_path / "t.csv", None, df)]) is None


def test_geojson_area_in_stated_crs(tmp_path: Path):
    from cityqa.frames import load_frame
    # A ~100 m x 100 m square near Liverpool in lon/lat.
    sq = [[-2.9, 53.4], [-2.9 + 0.0015, 53.4], [-2.9 + 0.0015, 53.4009], [-2.9, 53.4009], [-2.9, 53.4]]
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": "Z/A1", "properties": {"reference": "Z/A1", "name": "Green"},
         "geometry": {"type": "Polygon", "coordinates": [sq]}}]}
    p = tmp_path / "SRC_g__zones.geojson"
    p.write_text(json.dumps(fc), encoding="utf-8")
    df = load_frame(p)
    q = "Give the area of zone Z/A1 in hectares, rounded to two decimal places, calculated in British National Grid metres."
    text, ev = answer_lookup(q, [("SRC_g", p, None, df)])
    assert "hectares" in text and "EPSG:27700" in text
    ha = float(text.split("area ")[1].split(" hectares")[0])
    assert 0.9 < ha < 1.1


def test_marker_question_answered_from_definition_and_cells(tmp_path: Path):
    from cityqa.markers import answer_marker, question_markers
    df = pd.DataFrame({"Year ending March": [2021, 2022], "London": [2593, 2526],
                       "English metropolitan areas [note 3]": ["[z]", "[z]"], "England": [6512, 6266],
                       "__locator__": ["T!A5:D5", "T!A6:D6"]})
    df.attrs["title"] = "Operating revenue / Some shorthand is used in this table, [z] = not applicable, [r] = revision."
    q = "Can we publish a zero share for the metropolitan group in the year ending March 2022? Someone treated the [z] entries as zeros."
    assert question_markers(q) == ["[z]"]
    text, ev = answer_marker(q, [("SRC_b", tmp_path / "SRC_b__bus.ods", "T", df)])
    assert text.startswith("No. The workbook uses [z] to mean not applicable")
    assert "English metropolitan areas" in text and ev[0][1].endswith("T!A6:D6")
    assert answer_marker("What was London's revenue in 2022?", [("SRC_b", tmp_path / "b.ods", "T", df)]) is None


def test_gpkg_reader_and_key_check(tmp_path: Path):
    import sqlite3
    import struct
    from cityqa.keys import answer_keys
    p = tmp_path / "SRC_g__trees.gpkg"
    con = sqlite3.connect(p)
    con.execute("create table gpkg_contents (table_name text, data_type text, srs_id int)")
    con.execute("create table gpkg_geometry_columns (table_name text, column_name text)")
    con.execute("insert into gpkg_contents values ('trees', 'features', 27700)")
    con.execute("insert into gpkg_geometry_columns values ('trees', 'geom')")
    con.execute("create table trees (fid integer primary key, geom blob, reference text)")
    wkb = struct.pack("<BIdd", 1, 1, 342473.85, 387380.03)
    blob = b"GP\x00\x01" + struct.pack("<i", 27700) + wkb
    for i, r in enumerate(["T1", "T2", "T3"], 1):
        con.execute("insert into trees values (?, ?, ?)", (i, blob, r))
    con.commit()
    con.close()
    g = load_table(p)
    assert g["reference"].tolist() == ["T1", "T2", "T3"] and g["geom"].iloc[0] == "POINT (342473.85 387380.03)"
    csv = pd.DataFrame({"reference": ["T1", "T2", "T2", "T4"], "name": list("abcd"), "__locator__": list("wxyz")})
    q = "Before I join the point CSV to the GeoPackage: are any references present in only one file, and are there duplicate references?"
    text, ev = answer_keys(q, [("SRC_c", tmp_path / "SRC_c__pts.csv", None, csv), ("SRC_g", p, "trees", g)])
    assert "1 only in pts.csv (e.g. T4)" in text and "1 only in trees.gpkg (e.g. T3)" in text
    assert "pts.csv has 1 duplicated reference values (e.g. T2)" in text


def test_ratio_of_two_tables_with_stated_scales(tmp_path: Path):
    from cityqa.periods import ratio_two_tables
    km = pd.DataFrame({"Year ending March": [2024, 2025], "England": [21.6, 22.3], "London": [8.5, 8.6],
                       "__locator__": ["K!A3:C3", "K!A4:C4"]})
    km.attrs["title"] = "Passenger kilometres on local bus services / Passenger kilometres (billions)"
    jr = pd.DataFrame({"Year ending March": [2024, 2025], "England": [3629, 3672], "England outside London": [1781, 1851],
                       "__locator__": ["J!A3:C3", "J!A4:C4"]})
    jr.attrs["title"] = "Passenger journeys on local bus services / Passenger journeys (millions)"
    q = ("Estimate the average distance travelled per bus passenger journey in England in the year ending March 2025 "
         "from the displayed passenger-kilometre and journey totals.")
    text, ev = ratio_two_tables(q, [("SRC_j", tmp_path / "SRC_j__bus01.ods", "J", jr),
                                    ("SRC_k", tmp_path / "SRC_k__bus03.ods", "K", km)])
    assert text.startswith("About 6.07 kilometres per journey") and ev[0][0] == "SRC_k"


# ---------- review fixes ----------

def _tpo_df():
    return pd.DataFrame({"reference": ["TPO1", "TPO453"], "made_date": ["2017-01-01", "2018-04-20"],
                         "confirmed_date": ["2017-02-01", "2018-05-25"], "__locator__": ["row 2", "row 3"]})


def test_lookup_steps_aside_for_non_lookup_questions(tmp_path: Path):
    frames = [("SRC_x", tmp_path / "t.csv", None, _tpo_df())]
    for q in ["Which tree order is nearest to TPO453?", "Is TPO453 confirmed?",
              "Can TPO453 be compared with other orders?", "Why was TPO453 made?",
              "Did TPO453 get its made date before 2019?"]:
        assert answer_lookup(q, frames) is None, q
    assert answer_lookup("What were the made and confirmed dates of TPO453?", frames) is not None


def test_id_tokens_skip_cell_refs_and_words_with_a_digit():
    assert id_tokens("See cell AA9 and B3:D9 of sheet Tulokset, and cell ABC12") == []
    assert id_tokens("Check AA9 and order TPO453") == ["TPO453"]
    assert id_tokens("Is the file UTF-8 encoded, code-2 or kgCO2?") == []
    assert id_tokens("zone 1912/A1 and order TPO453") == ["1912/A1", "TPO453"]


def test_key_check_needs_explicit_wording_and_two_files(tmp_path: Path):
    from cityqa.keys import answer_keys
    a = pd.DataFrame({"reference": ["T1", "T2"], "__locator__": ["r1", "r2"]})
    b = pd.DataFrame({"reference": ["T1", "T3"], "__locator__": ["r1", "r2"]})
    frames = [("SRC_a", tmp_path / "SRC_a__a.csv", None, a), ("SRC_b", tmp_path / "SRC_b__b.gpkg", "l", b)]
    assert answer_keys("Can I join the CSV reference to the GeoPackage reference?", frames) is None
    assert answer_keys("Which references match up?", frames) is None
    ok = answer_keys("Are any references present in only one file, the CSV or the GeoPackage?", frames)
    assert ok is not None and "1 only in a.csv" in ok[0]
    same_file = [("SRC_a", tmp_path / "SRC_a__a.xlsx", "s1", a), ("SRC_a", tmp_path / "SRC_a__a.xlsx", "s2", b)]
    assert answer_keys("Are any references present in only one of the two files?", same_file) is None


def test_periods_skip_range_totals_and_three_years():
    from cityqa.periods import is_range_total
    df = pd.DataFrame({"Year": [2019, 2020, 2021], "London": [10, 12, 13], "__locator__": ["a", "b", "c"]})
    assert compare_periods("What were London's total journeys from 2019 to 2021?", df, "t") is None
    assert compare_periods("How much did London change across 2019 to 2021 combined?", df, "t") is None
    assert compare_periods("Did London rise from 2019 to 2020 and 2021?", df, "t") is None
    assert not is_range_total("How much did total London journeys rise from 2019 to 2021?")
    assert compare_periods("How much did London rise from 2019 to 2021?", df, "t") is not None


def test_ods_display_value_must_agree_with_stored():
    from cityqa.ingest import _ods_displayed, ods_value_mode
    assert _ods_displayed("1,234.6", 1234.56) == 1234.6
    assert _ods_displayed("1 234,6", 1234.56) == 1234.6          # European grouping and decimal comma
    assert _ods_displayed("12,3 %", 12.34) == 12.3               # percent (stored value already scaled)
    assert _ods_displayed("1,234", 1.234) == 1.234               # decimal comma, not a thousands separator
    assert _ods_displayed("99", 1234.0) is None                   # disagrees: use the stored value
    assert ods_value_mode("Use the numbers as they are visibly formatted, rather than decimals stored in cells") == "display"
    assert ods_value_mode("Use the stored numeric cell values; the display format rounds them") == "stored"
    assert ods_value_mode("Report percentages to two decimal places") is None


def test_ods_mode_follows_question_context(tmp_path: Path):
    from cityqa.ingest import ODS_VALUES
    p = tmp_path / "v.ods"
    make_ods(p, {"T": [["Year", "Value"], [2020, (12.3456, "12")], [2021, (13.6, "14")]]})
    tok = ODS_VALUES.set("stored")
    try:
        assert load_table(p, "T")["Value"].tolist() == [12.3456, 13.6]
    finally:
        ODS_VALUES.reset(tok)
    assert load_table(p, "T")["Value"].tolist() == [12, 14]


def test_trailing_footnote_row_is_not_a_section(tmp_path: Path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Area", "2022", "2023", "2024"])
    ws.append(["North", 1, 2, 3])
    ws.append(["South", 4, 5, 6])
    ws.append(["Source: national statistics office"])
    p = tmp_path / "f.xlsx"
    wb.save(p)
    df = load_table(p)
    assert "Section" not in df.columns and df["Area"].tolist() == ["North", "South"]


def test_area_with_geographic_crs_is_measured_in_metres(tmp_path: Path):
    from cityqa.frames import load_frame
    sq = [[-2.9, 53.4], [-2.8985, 53.4], [-2.8985, 53.4009], [-2.9, 53.4009], [-2.9, 53.4]]
    fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "id": "Z/A1",
          "properties": {"reference": "Z/A1"}, "geometry": {"type": "Polygon", "coordinates": [sq]}}]}
    p = tmp_path / "SRC_g__z.geojson"
    p.write_text(json.dumps(fc), encoding="utf-8")
    text, _ = answer_lookup("Give the area of zone Z/A1 in hectares using WGS84 coordinates.",
                            [("SRC_g", p, None, load_frame(p))])
    ha = float(text.split("area ")[1].split(" hectares")[0])
    assert 0.9 < ha < 1.1 and "local UTM metres" in text


def test_length_and_dates_nits():
    from cityqa.lookup import LENGTH_Q, _as_date, date_order
    assert not LENGTH_Q.search("How long did the order take to confirm?")
    assert LENGTH_Q.search("What is the length of street S12?")
    from datetime import date as d
    assert _as_date("2018-04-05") == d(2018, 4, 5)
    assert _as_date("20 April 2018") == d(2018, 4, 20)
    assert _as_date("03/04/2020") is None                       # ambiguous with no evidence
    assert _as_date("03/04/2020", "dmy") == d(2020, 4, 3)
    assert _as_date("13/04/2020") == d(2020, 4, 13)
    assert date_order(["01/03/2020", "25/12/2021"]) == "dmy"
    assert date_order(["03/25/2020"]) == "mdy"
    assert date_order(["01/03/2020"], "UK register") == "dmy"
