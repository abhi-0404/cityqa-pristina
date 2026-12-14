"""Regression tests for the 12 Dec 2026 stress test (odd inputs the real competition data may contain).

All inputs are generated in tmp_path. See tests/audit-log.md, section "12 Dec 2026, stress test".
"""
from __future__ import annotations

import json
import logging
import time
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from cityqa import ingest
from cityqa.ingest import (_coerce_numeric, _detect_encoding, _find_header, _split_long, extract_zip_safely,
                           iter_chunks, load_features, load_table)
from cityqa.numbers import parse_number
from cityqa.pipeline import load_questions
from cityqa.tools.table_ops import run_query


def _w(path: Path, text: str, enc: str = "utf-8") -> Path:
    path.write_bytes(text.encode(enc))
    return path


# ---------------------------------------------------------------- 1. load_questions

QS = ("Q1", "What is route 4 length?"), ("Q2", "How many parks, in total, are there?"), ("Q3", "Naslov: Што?")


def _csv_text(delim: str, rows=QS, header=("ID", "Question", "Source_IDs")) -> str:
    def cell(c):
        return f'"{c}"' if delim in c or "\n" in c else c
    lines = [delim.join(header)] + [delim.join(cell(c) for c in (a, b, "SRC_a1")) for a, b in rows]
    return "\r\n".join(lines) + "\r\n"


@pytest.mark.parametrize("delim", [",", ";", "\t", "|"])
def test_questions_delimiters_sniffed(tmp_path, delim):
    qs = load_questions(_w(tmp_path / "Test.csv", _csv_text(delim), "utf-8-sig"))
    assert [q.qid for q in qs] == ["Q1", "Q2", "Q3"]
    assert qs[1].text == "How many parks, in total, are there?" and qs[0].source_ids == ["SRC_a1"]


@pytest.mark.parametrize("enc", ["utf-8", "utf-8-sig", "utf-16", "cp1251"])
def test_questions_encodings(tmp_path, enc):
    rows = (("Q1", "Колку е должината на линија 4?"),
            ("Q2", "Скольки паркив?"))
    qs = load_questions(_w(tmp_path / "Test.csv", _csv_text(";", rows), enc))
    assert [q.qid for q in qs] == ["Q1", "Q2"]
    assert qs[0].text == rows[0][1] and qs[1].text == rows[1][1]


def test_questions_latin1_albanian(tmp_path):
    rows = (("Q1", "Sa është sipërfaqja e parkut?"),)
    qs = load_questions(_w(tmp_path / "Test.csv", _csv_text(",", rows), "cp1252"))
    assert qs[0].text == rows[0][1]


def test_duplicate_ids_keep_id_column_and_first_row(tmp_path, caplog):
    p = _w(tmp_path / "Test.csv", "ID,Question\nQ1,What is route 4 length?\nQ1,Again?\nQ2,Other question here?\n")
    with caplog.at_level(logging.WARNING, logger="cityqa.pipeline"):
        qs = load_questions(p)
    assert [q.qid for q in qs] == ["Q1", "Q2"]                       # IDs, never question texts
    assert qs[0].text == "What is route 4 length?"                   # first answer per ID is kept
    assert "repeat an ID" in caplog.text and "Test.csv" in caplog.text


def test_blank_id_gets_stable_synthetic_id(tmp_path, caplog):
    p = _w(tmp_path / "Test.csv", "ID,Question\nQ1,What is route 4 length?\n,Blank id question?\nQ3,Third?\n")
    with caplog.at_level(logging.WARNING, logger="cityqa.pipeline"):
        a = load_questions(p)
    b = load_questions(p)
    assert [q.qid for q in a] == ["Q1", "Q_row2", "Q3"] == [q.qid for q in b]   # stable across runs
    assert a[1].text == "Blank id question?" and "blank" in caplog.text


@pytest.mark.parametrize("header", ["question_id", "Q_ID", "qid", "Id"])
def test_id_header_names_win_even_with_duplicates(tmp_path, header):
    p = _w(tmp_path / "Test.csv", f"{header},Question\nA,One long question text here?\nA,Two long question text here?\n")
    assert [q.qid for q in load_questions(p)] == ["A"]


def test_single_column_questions_are_not_split(tmp_path):
    p = _w(tmp_path / "Test.csv", 'Question\n"How many parks, in total, are there; and where?"\nWhat is route 4 length?\n')
    qs = load_questions(p)
    assert [q.text for q in qs] == ["How many parks, in total, are there; and where?", "What is route 4 length?"]
    assert [q.qid for q in qs] == ["Q_row1", "Q_row2"]


def test_extra_cells_are_ignored_not_a_crash(tmp_path):
    p = _w(tmp_path / "Test.csv", "ID,Question\nQ1,How many parks, trees, benches?\nQ2,Plain question?\n")
    qs = load_questions(p)
    assert [q.qid for q in qs] == ["Q1", "Q2"]
    assert qs[0].text == "How many parks, trees, benches?"           # unquoted comma in the last column is rejoined
    p = _w(tmp_path / "Test2.csv", "ID,Question,Source_IDs\nQ1,Question one?,SRC_a1,junk,more\n")
    assert load_questions(p)[0].source_ids == ["SRC_a1"]


def test_huge_question_field_in_fresh_process(tmp_path):
    import subprocess
    import sys
    p = _w(tmp_path / "Test.csv", "ID,Question\nQ1," + "x" * 300_000 + "\n")
    code = f"from pathlib import Path; from cityqa.pipeline import load_questions; q = load_questions(Path(r'{p}')); print(len(q[0].text))"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": str(Path(ingest.__file__).parents[1])})
    assert r.returncode == 0 and r.stdout.strip() == "300000", r.stderr[-300:]


def test_unreadable_questions_file_names_the_file(tmp_path):
    p = tmp_path / "Test.csv"
    p.write_bytes(b"\x00\x00\x00")
    with pytest.raises(ValueError, match="Test.csv"):
        load_questions(p)
    assert load_questions(_w(tmp_path / "Empty.csv", "")) == []


# ---------------------------------------------------------------- 2. zip members

def test_zip_one_bad_member_never_aborts_the_archive(tmp_path):
    z = tmp_path / "SourceMaterials.zip"
    long_dir = "d" * 100 + "/" + "e" * 100 + "/" + "f" * 100
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("SRC_aaa111__good.txt", "good file")
        zf.writestr("SRC_bbb222__report 10:30.txt", "colon name")
        zf.writestr("SRC_ccc333__what?.txt", "question mark")
        zf.writestr("SRC_ddd444__star*.csv", "a,b\n1,2\n")
        zf.writestr(f"{long_dir}/SRC_eee555__" + "n" * 150 + ".txt", "long path")
        zf.writestr("../escape.txt", "zip slip")
        zf.writestr("/abs.txt", "absolute")
    out = tmp_path / "out"
    files = extract_zip_safely(z, out)
    names = sorted(p.name for p in files)
    assert len(files) == 5, names
    assert not (tmp_path / "escape.txt").exists()
    # source ids and extensions survive the renaming
    assert {n.split("__")[0] for n in names} == {"SRC_aaa111", "SRC_bbb222", "SRC_ccc333", "SRC_ddd444", "SRC_eee555"}
    assert all(p.exists() and len(str(p)) < 260 for p in files)
    assert {p.suffix for p in files} == {".txt", ".csv"}
    assert any(p.read_text() == "colon name" for p in files)


def test_zip_member_that_fails_to_write_is_skipped(tmp_path, monkeypatch):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("one.txt", "1")
        zf.writestr("two.txt", "2")
        zf.writestr("three.txt", "3")
    real = zipfile.ZipFile.open

    def flaky(self, name, *a, **k):
        if getattr(name, "filename", name) == "two.txt":
            raise OSError("disk says no")
        return real(self, name, *a, **k)

    monkeypatch.setattr(zipfile.ZipFile, "open", flaky)
    files = extract_zip_safely(z, tmp_path / "out")
    assert sorted(p.name for p in files) == ["one.txt", "three.txt"]
    assert not (tmp_path / "out" / "two.txt").exists()


def test_zip_with_colon_member_is_ingested_by_iter_chunks(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    with zipfile.ZipFile(root / "SRC_zzz999__pack.zip", "w") as zf:
        zf.writestr("note 10:30.txt", "Heat use fell by twenty percent in 2023.")
        zf.writestr("fine.txt", "A second member.")
    chunks = list(iter_chunks(root / "SRC_zzz999__pack.zip", root))
    assert len(chunks) == 2 and {c.source_id for c in chunks} == {"SRC_zzz999"}


# ---------------------------------------------------------------- 3. numbers

@pytest.mark.parametrize("text", ["1e400", "12E500", "1e99999999", "1e" + "9" * 5000, "5E-400", "9" * 400, "1e308 mln"])
def test_parse_number_huge_exponent_is_none_and_instant(text):
    t = time.time()
    assert parse_number(text) is None
    assert time.time() - t < 0.5


def test_parse_number_exponent_still_works():
    assert parse_number("1e5") == 100000.0
    assert parse_number("1.5e-3") == pytest.approx(0.0015)
    assert parse_number("2E3 kWh") == 2000.0


@pytest.mark.parametrize("text,expected", [
    ("2,5 млн грн", 2.5e6),
    ("3 млрд", 3e9),
    ("1 234 тис.", 1234e3),
    ("12 тыс", 12e3),
    ("12 хил.", 12e3),
    ("5 милиона", 5e6),
    ("7 милијарди", 7e9),
    ("4 хиљада", 4e3),
    ("3 тисяч", 3e3),
    ("2 mln", 2e6), ("1,5 mld", 1.5e9), ("3 mijë", 3e3), ("3 mije", 3e3),
    ("2 milion", 2e6), ("4 milione", 4e6), ("2 miliard", 2e9), ("3 milijarde", 3e9), ("5 hiljada", 5e3),
])
def test_parse_number_balkan_scale_words(text, expected):
    assert parse_number(text) == pytest.approx(expected)


@pytest.mark.parametrize("text,expected", [
    ("12 м", 12.0), ("12 m", 12.0), ("12 m2", 12.0), ("5 M", 5.0), ("120 м²", 120.0),
    ("10 тиск", 10.0),
])
def test_parse_number_bare_metre_is_not_a_scale_word(text, expected):
    assert parse_number(text) == expected


# ---------------------------------------------------------------- 4. _split_long

def test_split_long_is_linear_on_one_huge_line():
    text = "w" * 5 + (" abcdefgh" * 400_000)       # 3.6 MB, one line
    t = time.time()
    parts = _split_long(text)
    dt = time.time() - t
    assert dt < 3.0, dt
    assert all(len(p) <= ingest.WINDOW for p in parts) and "".join(parts).replace(" ", "") == text.replace(" ", "")
    nospace = "x" * 2_000_000
    t = time.time()
    assert len(_split_long(nospace)) == -(-len(nospace) // ingest.WINDOW)
    assert time.time() - t < 3.0


def test_split_long_keeps_sentence_boundaries():
    s = ("Sentence number one is here. " * 100).strip()
    parts = _split_long(s, 200)
    assert all(len(p) <= 200 for p in parts) and all(p.endswith(".") for p in parts)


# ---------------------------------------------------------------- 5. UTF-16 BOM

def test_detect_encoding_utf16_and_utf32_bom():
    assert _detect_encoding("A,B\n1,2\n".encode("utf-16")) == "utf-16"
    assert _detect_encoding("A,B\n".encode("utf-16-be").join([b"\xfe\xff", b""])) == "utf-16"
    assert _detect_encoding("A,B\n".encode("utf-32")) == "utf-32"
    assert _detect_encoding("plain".encode("utf-8")) == "utf-8-sig"


def test_utf16_csv_and_txt_ingest(tmp_path):
    root = tmp_path / "d"
    root.mkdir()
    csvp = _w(root / "SRC_u16__t.csv", "Name\tTrees\nPark A\t10\nPark B\t20\n", "utf-16")
    df = load_table(csvp)
    assert list(df.columns)[:2] == ["Name", "Trees"] and df["Trees"].sum() == 30
    txt = _w(root / "SRC_u16__n.txt", "Energy use in 2023 was high. " * 5, "utf-16")
    assert next(iter_chunks(txt, root)).text.startswith("Energy use")


# ---------------------------------------------------------------- 6. GeoJSON NaN / Infinity

def _geojson(tmp_path: Path, nan_first: bool = False) -> Path:
    feats = [{"type": "Feature", "id": i, "properties": {"name": f"P{i}", "trees": i * 10,
                                                          "score": float("nan") if i % 2 else 1.5},
              "geometry": {"type": "Point", "coordinates": [21.0 + i / 100, 42.0]}} for i in range(5)]
    feats[2]["properties"]["ratio"] = float("inf")
    doc = {"type": "FeatureCollection", "features": feats}
    if nan_first:
        doc = {"meta": float("nan"), **doc}
    p = tmp_path / "SRC_geo001__layer.geojson"
    p.write_text(json.dumps(doc), encoding="utf-8")   # json.dumps writes NaN / Infinity literals
    return p


@pytest.mark.parametrize("nan_first", [False, True])
def test_geojson_with_nan_and_infinity_is_read(tmp_path, nan_first):
    p = _geojson(tmp_path, nan_first)
    assert "NaN" in p.read_text()
    chunks = list(iter_chunks(p, tmp_path))
    assert len(chunks) == 5 and chunks[0].source_id == "SRC_geo001"
    feats = load_features(p)
    assert [f["properties"]["trees"] for f in feats] == [0, 10, 20, 30, 40]


def test_geojson_nan_fallback_refused_above_size_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "JSON_FALLBACK_BYTES", 10)
    with pytest.raises(Exception):
        list(iter_chunks(_geojson(tmp_path), tmp_path))


# ---------------------------------------------------------------- 7. dotted thousands

def test_dotted_thousands_column_is_read_as_thousands():
    # with a comma-decimal locale signal from the table, or a value with two dot groups
    assert _coerce_numeric(["135.612", "51.152", "418.495", "19.836"], True) == [135612.0, 51152.0, 418495.0, 19836.0]
    assert sum(_coerce_numeric(["1.234", "2.500", "10.000", "999"], True)) == 14733
    assert _coerce_numeric(["1.234.567", "2.345.678", "999", "12.000"]) == [1234567.0, 2345678.0, 999.0, 12000.0]
    assert _coerce_numeric(["135.612", None, "51.152", "418.495"], True) == [135612.0, None, 51152.0, 418495.0]


def test_three_decimal_column_without_locale_signal_stays_decimal(tmp_path):
    assert _coerce_numeric(["4.512", "12.030", "7.800"]) == [4.512, 12.03, 7.8]
    p = _w(tmp_path / "routes.csv", "Route,Length_km\nA,4.512\nB,12.030\nC,7.800\n")
    got = run_query(load_table(p), {"agg": {"column": "Length_km", "func": "sum"}}).value
    assert abs(got - 24.342) < 1e-9


def test_three_digit_comma_values_follow_the_locale():
    col = ["1,250", "2,375", "3,125"]
    # no locale signal: English thousands, as before
    assert _coerce_numeric(col) == [1250.0, 2375.0, 3125.0]
    # comma-decimal table: they are decimals (hectares)
    assert _coerce_numeric(col, True) == [1.25, 2.375, 3.125]
    # a mixed column with dotted thousands in a comma table still reads as comma decimals
    assert _coerce_numeric(["1.234,5", "2,375", "12"], True) == [1234.5, 2.375, 12.0]


def test_three_digit_comma_decimals_through_load_table(tmp_path):
    p = _w(tmp_path / "area.csv", "Name;Area_ha\nA;1,250\nB;2,375\nC;3,125\n")
    assert abs(run_query(load_table(p), {"agg": {"column": "Area_ha", "func": "sum"}}).value - 6.75) < 1e-9
    # same digits in a comma-delimited English table stay thousands
    p = _w(tmp_path / "usage.csv", 'Name,Use\nA,"1,250"\nB,"2,375"\nC,"3,125"\n')
    assert run_query(load_table(p), {"agg": {"column": "Use", "func": "sum"}}).value == 6750


def test_headerless_rows_with_years_keep_their_first_row(tmp_path):
    p = _w(tmp_path / "years.csv", "Zagreb,1995,2001\nSplit,1990,2005\nPula,1980,2010\n")
    df = load_table(p)
    assert len(df) == 3
    p = _w(tmp_path / "hdr.csv", "District,2019,2020,2021\nCentar,10,12,14\nSever,3,4,5\n")
    df = load_table(p)
    assert len(df) == 2 and "2020" in [str(c) for c in df.columns]


def test_mostly_utf8_with_a_stray_byte_stays_utf8():
    from cityqa.ingest import _detect_encoding
    raw = "ID,Question\nq1,Колико становника има Приштина?\nq2,Sa banorë ka Prishtina?\n".encode("utf-8") + b"\xff\n"
    assert _detect_encoding(raw) == "utf-8-sig"


@pytest.mark.parametrize("col", [
    ["1.5", "2.25", "3.125", "4.5"],
    ["1.234", "2.500", "10.000", "1.5"],          # one real decimal: keep decimals
    ["0.125", "0.500", "0.250", "0.750"],         # leading '0.' is never a thousands group
    ["1.234", "2.500", "12345"],                  # fewer than 3 dotted values and a long integer
    ["1.234", "2.500"],                           # only two dotted values: ambiguous, keep decimals
    ["12.5", "13.5", "14.25"],
])
def test_dotted_decimals_stay_decimals(col):
    got = _coerce_numeric(col)
    assert got == [float(x) for x in col]


def test_dotted_thousands_through_load_table(tmp_path):
    p = _w(tmp_path / "pop.csv", "Name;Population\nA;135.612\nB;51.152\nC;418.495\nD;19.836\n")
    df = load_table(p)
    assert run_query(df, {"agg": {"column": "Population", "func": "sum"}}).value == 625095
    p = _w(tmp_path / "dec.csv", "Name;Area\nA;1.5\nB;2.25\nC;3.75\n")
    assert run_query(load_table(p), {"agg": {"column": "Area", "func": "sum"}}).value == 7.5


# ---------------------------------------------------------------- 8. dates in table_ops

def _dates_df(tmp_path: Path, name: str = "dates.csv") -> pd.DataFrame:
    p = _w(tmp_path / name, "Name;Date;Value\nA;2023-05-01;10\nB;2021-01-15;20\nC;2024-12-31;30\nD;15.03.2022;40\n")
    return load_table(p)


def test_date_column_max_min_compare_dates_and_return_original_text(tmp_path):
    df = _dates_df(tmp_path)
    assert run_query(df, {"agg": {"column": "Date", "func": "max"}}).value == "2024-12-31"
    r = run_query(df, {"agg": {"column": "Date", "func": "min"}})
    assert r.value == "2021-01-15" and len(r.rows_used) == 1
    df2 = pd.DataFrame({"D": ["15.03.2022", "01.02.2021", "30.11.2023"], "N": [1, 2, 3]})
    assert run_query(df2, {"agg": {"column": "D", "func": "max"}}).value == "30.11.2023"
    assert run_query(df2, {"agg": {"column": "D", "func": "min"}}).value == "01.02.2021"
    df3 = pd.DataFrame({"D": ["10/03/2022", "01/02/2021", "30/11/2023"]})
    assert run_query(df3, {"agg": {"column": "D", "func": "max"}}).value == "30/11/2023"


def test_date_column_filters_and_sum(tmp_path):
    df = _dates_df(tmp_path)
    cnt = lambda op, v: run_query(df, {"filters": [{"column": "Date", "op": op, "value": v}], "agg": {"func": "count"}}).value
    assert cnt(">", "2023-06-01") == 1
    assert cnt("<", "2022-01-01") == 1
    assert cnt("==", "2022-03-15") == 1                      # 15.03.2022 equals the ISO date
    r = run_query(df, {"agg": {"column": "Date", "func": "sum"}})
    assert r.value is None and any("dates" in w for w in r.warnings)


def test_number_columns_are_not_mistaken_for_dates(tmp_path):
    p = _w(tmp_path / "n.csv", "Name;Use;Code\nA;1,5;12.3\nB;2,5;4.5\nC;10;7.25\n")
    df = load_table(p)
    assert run_query(df, {"agg": {"column": "Use", "func": "max"}}).value == 10
    assert run_query(df, {"agg": {"column": "Code", "func": "sum"}}).value == pytest.approx(24.05)


# ---------------------------------------------------------------- 9. integer-year headers

def test_header_of_integer_years_is_found():
    rows = [(1, ["District", 2019, 2020, 2021]), (2, ["North", 10, 20, 30]), (3, ["South", 11, 21, 31])]
    assert _find_header(rows) == 0
    rows = [(1, ["Energy use by district"]), (2, ["District", 2019, 2020, 2021]), (3, ["North", 10, 20, 30])]
    assert _find_header(rows) == 1
    rows = [(1, ["Region", "2021", "2022", "2023"]), (2, ["A", "5", "6", "7"])]
    assert _find_header(rows) == 0
    # a row of text plus years followed by more text is not taken for a header
    rows = [(1, ["Zagreb", 1995, 2001]), (2, ["Skopje", "Capital", "Big"])]
    assert _find_header(rows) != 0


def test_xlsx_with_integer_year_header(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Use"
    ws.append(["District", 2019, 2020, 2021])
    ws.append(["North", 10, 20, 30])
    ws.append(["South", 11, 21, 31])
    p = tmp_path / "years.xlsx"
    wb.save(p)
    df = load_table(p)
    assert list(df.columns)[:4] == ["District", "2019", "2020", "2021"]
    assert run_query(df, {"agg": {"column": "2020", "func": "sum"}}).value == 41
    assert [c.kind for c in iter_chunks(p, tmp_path)].count("table_row") == 2


def test_short_cp1251_question_among_latin_header_is_decoded(tmp_path):
    text = "ID,Question,Source_IDs\nQ1,Яка загальна довжина?,SRC_a1\n"
    qs = load_questions(_w(tmp_path / "Test.csv", text, "cp1251"))
    assert qs[0].text == "Яка загальна довжина?"
    sq = "ID,Question\nQ1,Sa banorë ka Tiranë çdo vit?\nQ2,Sipërfaqja e parkut?\n"
    assert load_questions(_w(tmp_path / "Test2.csv", sq, "cp1252"))[0].text == "Sa banorë ka Tiranë çdo vit?"


def test_english_text_thousands_are_never_read_as_decimals():
    from cityqa.numbers import parse_number
    assert parse_number("1,200") == 1200.0
    assert parse_number("1,200", dot_thousands=True) == 1200.0


def test_one_comma_cell_does_not_switch_an_english_table_to_comma_decimals(tmp_path):
    p = _w(tmp_path / "wards.csv", 'Name,Wards,Use\nA,"3,4","1,250"\nB,5,"2,500"\nC,6,12\n')
    got = run_query(load_table(p), {"agg": {"column": "Use", "func": "sum"}}).value
    assert got == 3762
