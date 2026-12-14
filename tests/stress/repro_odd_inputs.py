"""Large / odd input cases for ingest, tables, numbers (no model). Not collected by pytest.

    python tests/stress/repro_odd_inputs.py [case ...]      (env: STRESS_TMP = scratch folder)

Each case prints one line:  RESULT | case | seconds | observed
Inputs are generated under STRESS_TMP/cityqa_stress/odd, never in the repo data folders.
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path

import stress_common  # noqa: F401  (puts src/ on sys.path)

import cityqa.ingest as ing
from cityqa.ingest import ingest_dir, iter_chunks, load_table
from cityqa.numbers import parse_number
from cityqa.tools.table_ops import run_query

CASES: dict = {}
BASE = Path(os.environ.get("STRESS_TMP", tempfile.gettempdir())) / "cityqa_stress" / "odd"
BASE.mkdir(parents=True, exist_ok=True)   # never wiped as a whole: several invocations may run at once
_FRESH: set = set()


def case(f):
    CASES[f.__name__] = f
    return f


def rss_mb() -> float:
    """Peak working set of this process in MB (Windows, ctypes; no psutil dependency)."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 1e6
    except Exception:
        return -1.0


def emit(name: str, secs: float, observed: str) -> None:
    print(f"RESULT | {name} | {secs:.1f}s | {observed}", flush=True)


def chunks_of(path: Path, root: Path | None = None) -> list:
    return list(iter_chunks(path, root or path.parent))


def d(name: str) -> Path:
    import shutil
    p = BASE / name
    if name not in _FRESH:
        shutil.rmtree(p, ignore_errors=True)
        _FRESH.add(name)
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- huge / empty

@case
def huge_csv():
    p = d("huge") / "SRC_big001__huge.csv"
    n = int(os.environ.get("HUGE_ROWS", 1_000_000))
    t = time.time()
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "district", "trees", "area_ha", "note"])
        for i in range(n):
            w.writerow([i, f"D{i % 50}", i % 977, f"{(i % 1000) / 7:.3f}", "x" * 20])
    mb = p.stat().st_size / 1e6
    t = time.time()
    k = sum(1 for _ in iter_chunks(p, p.parent))
    t_ing = time.time() - t
    t = time.time()
    df = load_table(p)
    t_load = time.time() - t
    r = run_query(df, {"agg": {"column": "trees", "func": "sum"}})
    expect = sum(i % 977 for i in range(n))
    ok = "OK" if r.value == expect else f"WRONG sum {r.value} != {expect}"
    emit("huge_csv", t_ing + t_load, f"{n} rows {mb:.0f} MB: iter_chunks {k} chunks in {t_ing:.1f}s, load_table {len(df)} rows "
         f"in {t_load:.1f}s, sum {ok}, peak rss {rss_mb():.0f} MB")


@case
def empty_files():
    out = []
    t = time.time()
    root = d("empty")
    for ext in ("csv", "tsv", "xlsx", "xls", "pdf", "json", "geojson", "txt", "docx", "zip", "png", "html", "jsonl"):
        p = root / f"SRC_e{ext}__empty.{ext}"
        p.write_bytes(b"")
        try:
            n = len(chunks_of(p, root))
            out.append(f"{ext}:{n}ch")
        except Exception as e:
            out.append(f"{ext}:RAISES {type(e).__name__}")
    # whole-directory ingest must survive all of them
    try:
        st = ingest_dir(root, BASE / "empty_chunks.jsonl", None)
        out.append(f"ingest_dir ok files={st.get('files')} errors={len(st.get('errors', []))}")
    except Exception as e:
        out.append(f"ingest_dir RAISES {type(e).__name__}: {e}")
    # load_table on empty tables
    for ext in ("csv", "xlsx"):
        try:
            df = load_table(root / f"SRC_e{ext}__empty.{ext}")
            out.append(f"load_table {ext}: shape {df.shape}")
        except Exception as e:
            out.append(f"load_table {ext} RAISES {type(e).__name__}: {e}")
    emit("empty_files", time.time() - t, "; ".join(out))


# --------------------------------------------------------------------------- xlsx

@case
def xlsx_offset_merged():
    import openpyxl
    t = time.time()
    root = d("xlsx")
    p = root / "SRC_x1__offset.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Energy 2023"
    ws["A1"] = "Municipal energy report"
    ws.merge_cells("A1:D1")
    ws["A2"] = "Prepared by the department"
    ws.merge_cells("A2:D2")
    ws["A4"] = "Notes: figures in kWh"
    for c, h in enumerate(["Building", "Category", "Consumption (kWh)", "Area (m2)"], 1):
        ws.cell(row=6, column=c, value=h)
    rows = [("School 1", "Education", 120000, 900), ("Library", "Culture", 45000, 400), ("Town hall", "Admin", 98000, 1200)]
    for r, row in enumerate(rows, 7):
        for c, v in enumerate(row, 1):
            ws.cell(row=r, column=c, value=v)
    ws.merge_cells("A10:A11")          # merged data cells
    ws["A10"] = "Annex"
    ws["B10"] = "Admin"; ws["C10"] = 5000; ws["D10"] = 100
    ws["B11"] = "Admin"; ws["C11"] = 6000; ws["D11"] = 110
    ws2 = wb.create_sheet("Empty sheet")
    ws3 = wb.create_sheet("Hidden")
    ws3.sheet_state = "hidden"
    ws3["A1"] = "k"; ws3["B1"] = "v"; ws3["A2"] = "secret"; ws3["B2"] = 1
    ws4 = wb.create_sheet("Years")
    for c, h in enumerate(["Region", 2021, 2022, 2023], 1):
        ws4.cell(row=1, column=c, value=h)
    for r, row in enumerate([("North", 10, 12, 15), ("South", 20, 22, 21)], 2):
        for c, v in enumerate(row, 1):
            ws4.cell(row=r, column=c, value=v)
    wb.save(p)
    ch = chunks_of(p, root)
    df = load_table(p)
    r = run_query(df, {"agg": {"column": "Consumption (kWh)", "func": "sum"}}) if "Consumption (kWh)" in df.columns else None
    cols = [c for c in df.columns if not c.startswith("__")]
    sheets = ing.sheet_names(p)
    yrs = load_table(p, sheet="Years")
    expect = 120000 + 45000 + 98000 + 5000 + 6000
    obs = (f"{len(ch)} chunks, sheets {sheets}, default-sheet cols {cols}, rows {len(df)}, "
           f"sum kWh {r.value if r else None} (expect {expect}), Years cols {[c for c in yrs.columns if not c.startswith('__')]}, "
           f"annex row A cell = {df.iloc[3, 0] if len(df) > 3 else None!r}")
    emit("xlsx_offset_merged", time.time() - t, obs)


@case
def xlsx_wide_and_big():
    import openpyxl
    t = time.time()
    root = d("xlsxbig")
    p = root / "SRC_x2__big.xlsx"
    n, w = int(os.environ.get("XLSX_ROWS", 10_000)), int(os.environ.get("XLSX_COLS", 100))
    wb = openpyxl.Workbook(write_only=True)
    ws = wb.create_sheet("data")
    ws.append([f"col{i}" for i in range(w)])
    for i in range(n):
        ws.append([i] + [f"v{i}_{j}" for j in range(1, 20)] + [i * 1.5] * (w - 20))
    wb.save(p)
    mb = p.stat().st_size / 1e6
    t_write = time.time() - t
    t0 = time.time()
    k = sum(1 for _ in iter_chunks(p, root))
    t1 = time.time() - t0
    t0 = time.time()
    df = load_table(p)
    t2 = time.time() - t0
    emit("xlsx_wide_and_big", time.time() - t, f"{n}x{w} cells={n*w} {mb:.0f} MB (write {t_write:.0f}s): iter_chunks {k} chunks {t1:.1f}s; load_table {df.shape} {t2:.1f}s; peak rss {rss_mb():.0f} MB")


@case
def xlsx_corrupt_and_text_export():
    t = time.time()
    root = d("xlsxbad")
    out = []
    (root / "SRC_b1__trunc.xlsx").write_bytes(b"PK\x03\x04" + b"\x00" * 50)
    (root / "SRC_b2__text.xlsx").write_text("a;b\n1;2\n3;4\n", encoding="utf-8")
    (root / "SRC_b3__legacy.xls").write_bytes(b"\xd0\xcf\x11\xe0" + b"\x00" * 100)
    for n in ("SRC_b1__trunc.xlsx", "SRC_b2__text.xlsx", "SRC_b3__legacy.xls"):
        try:
            out.append(f"{n}: {len(chunks_of(root / n, root))}ch")
        except Exception as e:
            out.append(f"{n}: RAISES {type(e).__name__}")
    try:
        st = ingest_dir(root, BASE / "xlsxbad.jsonl", None)
        out.append(f"ingest_dir errors={len(st.get('errors', []))} chunks={st.get('chunks')}")
    except Exception as e:
        out.append(f"ingest_dir RAISES {type(e).__name__}")
    emit("xlsx_corrupt_and_text_export", time.time() - t, "; ".join(out))


# --------------------------------------------------------------------------- encodings

@case
def encodings_csv():
    t = time.time()
    root = d("enc")
    cases = {
        "cp1251_ua": ("Район;Кількість дерев;Площа (га)\nШевченківський;1 234,5;12,5\nПодільський;2 000;8,25\nДарницький;998;3,5\n", "cp1251"),
        "cp1251_mk": ("Општина;Население\nСкопје;506926\nБитола;95385\nЏ;1\n", "cp1251"),
        "cp1250_pl_sq": ("Qyteti;Popullsia;Sipërfaqe\nShkodër;135.612;10,5\nKorçë;51.152;8,2\nTiranë;418.495;41,8\nGjirokastër;19.836;2,1\n", "cp1250"),
        "cp1250_cz": ("Město;Obyvatelé\nPraha;1 275 406\nBrno;382 405\nŠumperk;27 000\nŘeka;5 000\n", "cp1250"),
        "latin1_alb": ("Qyteti;Popullsia\nDurrës;113.249\nVlorë;79.513\n", "latin-1"),
        "utf16": ("A;B\nxx;1\nyy;2\n", "utf-16"),
        "utf8sig": ("Qyteti;Popullsia\nDurrës;113.249\n", "utf-8-sig"),
    }
    res = []
    for name, (txt, enc) in cases.items():
        p = root / f"SRC_en{len(res)}__{name}.csv"
        p.write_bytes(txt.encode(enc))
        try:
            df = load_table(p)
            cols = [c for c in df.columns if not c.startswith("__")]
            first = df.iloc[0, 0] if len(df) else None
            res.append(f"{name}: cols={cols} first={first!r} rows={len(df)}")
        except Exception as e:
            res.append(f"{name}: RAISES {type(e).__name__}: {e}")
    emit("encodings_csv", time.time() - t, " || ".join(res))


@case
def encodings_txt_chunks():
    t = time.time()
    root = d("enct")
    res = []
    for name, enc in (("cp1251", "cp1251"), ("cp1250", "cp1250"), ("utf16", "utf-16")):
        p = root / f"SRC_t_{name}__t.txt"
        txt = {"cp1251": "Споживання електроенергії у 2023 році склало 1 234,5 МВт·год.",
               "cp1250": "Spotřeba energie v roce 2023 byla šedesát tisíc kWh, Šumperk.",
               "utf16": "Energy use in 2023 was 60000 kWh."}[name]
        p.write_bytes(txt.encode(enc))
        ch = chunks_of(p, root)
        res.append(f"{name}: {ch[0].text[:50]!r}" if ch else f"{name}: no chunks")
    emit("encodings_txt_chunks", time.time() - t, " || ".join(res))


# --------------------------------------------------------------------------- numbers

@case
def number_formats():
    t = time.time()
    root = d("num")
    cases = [
        ("alb_dot_thousands", "Qyteti;Popullsia\nA;135.612\nB;51.152\nC;418.495\nD;19.836\n", "Popullsia", 135612 + 51152 + 418495 + 19836),
        ("alb_dot_thousands_ambig", "Qyteti;Use\nA;1.234\nB;2.500\nC;10.000\nD;999\n", "Use", 14733),
        ("dec_comma_dot_thou", "Q;V\nA;1.234,5\nB;2.000,25\nC;10,5\n", "V", 1234.5 + 2000.25 + 10.5),
        ("space_thou_dec_comma", "Q;V\nA;1 234,5\nB;12 000,25\nC;10,5\n", "V", 1234.5 + 12000.25 + 10.5),
        ("nbsp_thou", "Q;V\nA;1 234,5\nB;12 000,25\nC;10,5\n", "V", 1234.5 + 12000.25 + 10.5),
        ("narrow_nbsp_thou", "Q;V\nA;1 234,5\nB;12 000,25\nC;10,5\n", "V", 1234.5 + 12000.25 + 10.5),
        ("mixed_in_column", "Q;V\nA;1.234,5\nB;1,234.5\nC;12\n", "V", None),
        ("comma_thousands_en", "Q,V\nA,\"1,234\"\nB,\"2,500\"\nC,\"10,000\"\n", "V", 13734),
        ("ambig_single_comma", "Q;V\nA;1,234\nB;2,500\nC;3,5\n", "V", None),
        ("units_in_cells", "Q;V\nA;1 234,5 kWh\nB;2 000 kWh\n", "V", 3234.5),
        ("currency", "Q;V\nA;€ 1.234,50\nB;€ 2.000,00\n", "V", 3234.5),
        ("negative_paren", "Q;V\nA;(1.234,5)\nB;2.000,5\n", "V", 766.0),
        ("percent_comma", "Q;V\nA;12,5%\nB;7,5%\n", "V", 20.0),
        ("cyr_thousand_marker", "Q;V\nA;1 234 тис.\nB;2 000 тис.\n", "V", None),
    ]
    res = []
    for name, txt, col, expect in cases:
        p = root / f"SRC_n{len(res)}__{name}.csv"
        p.write_text(txt, encoding="utf-8")
        try:
            df = load_table(p)
            r = run_query(df, {"agg": {"column": col, "func": "sum"}})
            v = r.value
            if expect is None:
                status = f"INFO {v!r} dtype={df[col].dtype}"
            else:
                status = "OK" if v is not None and abs(float(v) - expect) < 1e-6 else f"WRONG got {v!r} expect {expect} dtype={df[col].dtype}"
            res.append(f"{name}: {status}")
        except Exception as e:
            res.append(f"{name}: RAISES {type(e).__name__}: {e}")
    emit("number_formats", time.time() - t, " || ".join(res))


@case
def parse_number_formats():
    t = time.time()
    pairs = [("1.234,5", 1234.5), ("1 234,5", 1234.5), ("1 234,5", 1234.5), ("1 234,5", 1234.5), ("12 345 678,9", 12345678.9),
             ("1'234.5", 1234.5), ("1234,5", 1234.5), ("1.234.567,89", 1234567.89), (",5", 0.5), ("1e400", None),
             ("1e5000", None), ("9" * 400, None), ("١٢٣", 123.0), ("1 234 тис.", 1234000.0),
             ("1,2,3", None), ("− 5", -5.0), ("12,5 %", 12.5), ("1.5e-3", 0.0015), ("0,000", 0.0), ("--5", None)]
    res = []
    for s, expect in pairs:
        t0 = time.time()
        try:
            v = parse_number(s)
        except Exception as e:
            res.append(f"{s[:12]!r}: RAISES {type(e).__name__}")
            continue
        dt = time.time() - t0
        flag = ""
        if expect is not None and (v is None or abs(v - expect) > 1e-9 * max(1, abs(expect))):
            flag = f" WRONG(expect {expect})"
        if dt > 1:
            flag += f" SLOW {dt:.1f}s"
        res.append(f"{s[:12]!r}->{v!r}{flag}")
    emit("parse_number_formats", time.time() - t, "; ".join(res))


@case
def parse_number_exponent_dos():
    """Exponent 1e5000000 builds a 10**5000000 int: 11 s here, superlinear (1e99999999 hangs for many minutes)."""
    t = time.time()
    try:
        v = parse_number("1e5000000")
        obs = f"returned {v!r}"
    except Exception as e:
        obs = f"RAISES {type(e).__name__}"
    emit("parse_number_exponent_dos", time.time() - t, obs)


# --------------------------------------------------------------------------- zip

def _zip_with(root: Path, name: str, members: dict) -> Path:
    z = root / name
    with zipfile.ZipFile(z, "w") as zf:
        for k, v in members.items():
            zf.writestr(k, v)
    return z


@case
def zip_nested_nonascii():
    """Each odd member in its own archive, plus one archive with all the harmless ones."""
    from cityqa.run import prepare_sources
    t = time.time()
    root = d("zipna")
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as iz:
        iz.writestr("SRC_in01__nested.txt", "Nested zip text: kiosks 42.")
    probes = {
        "albanian_dir": {"SourceMaterials/Zhasht\u00eb/SRC_a001__Raport vjetor 2023.txt": "Raporti vjetor: energjia 1.234,5 kWh."},
        "cyrillic_dirs": {"SourceMaterials/\u041a\u0438\u0457\u0432/\u0417\u0432\u0456\u0442\u0438/SRC_a002__\u0437\u0432\u0456\u0442_2023.csv": "\u0420\u0430\u0439\u043e\u043d;\u0414\u0435\u0440\u0435\u0432\u0430\nA;1 200\n"},
        "emoji_dir": {"SourceMaterials/emoji \U0001F333/SRC_a004__tree.txt": "emoji folder text"},
        "deep_dirs": {"SourceMaterials/a/b/c/d/e/f/g/h/SRC_a005__deep.txt": "deep text"},
        "nested_zip": {"SourceMaterials/SRC_a006__nested.zip": inner.getvalue()},
        "trailing_dot_dir": {"SourceMaterials/trailing dot./SRC_a007__x.txt": "trailing dot folder"},
        "reserved_CON_dir": {"SourceMaterials/CON/SRC_a008__reserved.txt": "reserved device name folder"},
        "reserved_aux_file": {"SourceMaterials/SRC_a009__aux.txt": "plain", "SourceMaterials/AUX.txt": "reserved file name"},
        "long_path_280": {"SourceMaterials/" + "long" * 70 + "/SRC_a010__longpath.txt": "very long folder name"},
        "question_mark_name": {"SourceMaterials/SRC_a011__q?.txt": "question mark in name"},
        "asterisk_name": {"SourceMaterials/SRC_a012__a*b.txt": "asterisk in name"},
        "colon_name": {"SourceMaterials/SRC_a013__10:30.txt": "colon in name"},
        "dupe_case_names": {"SourceMaterials/SRC_a014__Report.txt": "one", "SourceMaterials/SRC_a014__report.txt": "two"},
        "leading_dotdot_like": {"SourceMaterials/SRC_a015__notes..v2.txt": "dots"},
        "dir_only": {"SourceMaterials/": ""},
    }
    ok_all = {}
    res = []
    for name, members in probes.items():
        sub = d(f"zipna_{name}")
        _zip_with(sub, "SourceMaterials.zip", members)
        # a healthy sibling archive member shows whether one bad member costs the other sources
        t0 = time.time()
        try:
            st = ingest_dir(sub, BASE / f"zipna_{name}.jsonl", None)
            errs = [str(e.get("error"))[:60] for e in st.get("errors", [])]
            res.append(f"{name}: chunks={st.get('chunks')}{' ERR ' + repr(errs) if errs else ''}")
        except Exception as e:
            res.append(f"{name}: ingest_dir RAISES {type(e).__name__}")
        try:
            sd = prepare_sources(sub, BASE / f"zipna_{name}_work")
            res[-1] += f" | prepare_sources ok ({sum(1 for p in sd.rglob('*') if p.is_file())} files)"
        except Exception as e:
            res[-1] += f" | prepare_sources RAISES {type(e).__name__}: {str(e)[:50]!r}"
    emit("zip_nested_nonascii", time.time() - t, " || ".join(res))


@case
def zip_cp437_names():
    """Zip written by Windows Explorer / old tools: non-UTF8 names without the UTF-8 flag."""
    t = time.time()
    root = d("zipcp")
    z = root / "SourceMaterials.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zi = zipfile.ZipInfo("SRC_c001__xxxx.txt")
        zf.writestr(zi, "plain")
    # patch a name with raw cp1251 bytes and no utf-8 flag
    raw = bytearray(z.read_bytes())
    name = b"SRC_c001__x.txt"
    new = "SRC_c001__отчет.txt".encode("cp1251")[:len(name)]
    new = new.ljust(len(name), b"_")
    raw = raw.replace(name, new)
    z.write_bytes(bytes(raw))
    out = []
    try:
        st = ingest_dir(root, BASE / "zipcp.jsonl", None)
        out.append(f"ingest_dir files={st.get('files')} chunks={st.get('chunks')} errors={st.get('errors')}")
    except Exception as e:
        out.append(f"RAISES {type(e).__name__}: {e}")
    emit("zip_cp437_names", time.time() - t, "; ".join(out))


@case
def zip_bomb_like():
    """Highly compressible 2 GB member: extraction time and disk use."""
    t = time.time()
    root = d("zipbomb")
    z = root / "SourceMaterials.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        with zf.open("SourceMaterials/SRC_zb01__zeros.txt", "w", force_zip64=True) as f:
            blk = b"0123456789 " * 100_000
            for _ in range(int(os.environ.get("BOMB_MB", 400))):
                f.write(blk[:1_000_000])
    t0 = time.time()
    try:
        st = ingest_dir(root, BASE / "zipbomb.jsonl", None)
        obs = f"zip {z.stat().st_size/1e3:.0f} KB -> files={st.get('files')} chunks={st.get('chunks')} errors={st.get('errors')}"
    except Exception as e:
        obs = f"RAISES {type(e).__name__}: {e}"
    emit("zip_bomb_like", time.time() - t, obs + f" peak rss {rss_mb():.0f} MB")


# --------------------------------------------------------------------------- pdf

@case
def corrupt_pdfs():
    from pdfgen import PdfBuilder, write_encrypted_pdf
    t = time.time()
    root = d("pdf")
    good = root / "SRC_p0__good.pdf"
    doc = PdfBuilder()
    for i in range(5):
        pg = doc.new_page()
        pg.insert_text((72, 72), f"Page {i} budget was 1234 EUR " * 3)
    doc.save(good)
    raw = good.read_bytes()
    (root / "SRC_p1__trunc.pdf").write_bytes(raw[: len(raw) // 2])
    (root / "SRC_p2__garbage.pdf").write_bytes(b"%PDF-1.7\n" + os.urandom(5000))
    (root / "SRC_p3__html.pdf").write_text("<html><body>Not a pdf, budget 5 EUR</body></html>", encoding="utf-8")
    (root / "SRC_p4__zero.pdf").write_bytes(b"")
    (root / "SRC_p5__trailer.pdf").write_bytes(raw[:-40] + b"\x00" * 40)
    write_encrypted_pdf(root / "SRC_p6__encrypted.pdf", "secret text here and more text for chunk")
    out = []
    for p in sorted(root.glob("*.pdf")):
        t0 = time.time()
        try:
            ch = chunks_of(p, root)
            out.append(f"{p.name[:9]}: {len(ch)}ch {time.time() - t0:.1f}s")
        except Exception as e:
            out.append(f"{p.name[:9]}: RAISES {type(e).__name__}: {str(e)[:50]}")
    try:
        st = ingest_dir(root, BASE / "pdf.jsonl", None)
        out.append(f"ingest_dir ok chunks={st.get('chunks')} errors={len(st.get('errors', []))}")
    except Exception as e:
        out.append(f"ingest_dir RAISES {type(e).__name__}: {e}")
    emit("corrupt_pdfs", time.time() - t, "; ".join(out))


@case
def pdf_scanned_and_table_heavy():
    from pdfgen import PdfBuilder
    t = time.time()
    root = d("pdf2")
    p = root / "SRC_s1__scan.pdf"
    doc = PdfBuilder()
    for _ in range(30):
        doc.new_page()          # blank pages stand in for scans
    doc.save(p)
    q = root / "SRC_s2__grid.pdf"
    doc = PdfBuilder()
    for i in range(5):
        pg = doc.new_page()
        for r in range(40):
            for c in range(6):
                pg.draw_rect((40 + c * 80, 40 + r * 18, 120 + c * 80, 58 + r * 18))
                pg.insert_text((44 + c * 80, 53 + r * 18), f"{r}{c} {i}", fontsize=8)
    doc.save(q)
    t0 = time.time(); n1 = len(chunks_of(p, root)); d1 = time.time() - t0
    t0 = time.time(); n2 = len(chunks_of(q, root)); d2 = time.time() - t0
    emit("pdf_scanned_and_table_heavy", time.time() - t, f"30 blank pages: {n1} chunks {d1:.1f}s; 5 pages of 40x6 grid tables: {n2} chunks {d2:.1f}s ({d2/5:.1f}s/page)")


# --------------------------------------------------------------------------- geojson

@case
def geojson_null_geometries():
    t = time.time()
    root = d("geo")
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": 1, "properties": {"name": "Park A", "trees": 10}, "geometry": {"type": "Polygon", "coordinates": [[[21.43, 41.99], [21.44, 41.99], [21.44, 42.0], [21.43, 42.0], [21.43, 41.99]]]}},
        {"type": "Feature", "id": 2, "properties": {"name": "No geom", "trees": 5}, "geometry": None},
        {"type": "Feature", "id": 3, "properties": None, "geometry": None},
        {"type": "Feature", "properties": {"name": "empty poly", "trees": 1}, "geometry": {"type": "Polygon", "coordinates": []}},
        {"type": "Feature", "properties": {"name": "bad coords", "trees": 2}, "geometry": {"type": "Point", "coordinates": ["a", "b"]}},
        {"type": "Feature", "properties": {"name": "missing geometry key", "trees": 3}},
        {"type": "Feature", "properties": {"name": "line", "trees": 4}, "geometry": {"type": "LineString", "coordinates": [[21.43, 41.99], [21.44, 42.0]]}},
        {"type": "Feature", "properties": {"name": "geomcoll", "trees": 6}, "geometry": {"type": "GeometryCollection", "geometries": []}},
        {"type": "Feature", "properties": {"name": "nested", "trees": 7, "extra": {"a": [1, 2]}}, "geometry": {"type": "Point", "coordinates": [21.4, 41.9]}},
        {"type": "Feature", "properties": {"name": "ring unclosed", "trees": 8}, "geometry": {"type": "Polygon", "coordinates": [[[21.43, 41.99], [21.44, 41.99], [21.44, 42.0]]]}},
    ]}
    p = root / "SRC_g1__layer.geojson"
    p.write_text(json.dumps(fc), encoding="utf-8")
    out = []
    try:
        ch = chunks_of(p, root)
        out.append(f"iter_chunks {len(ch)} chunks")
    except Exception as e:
        out.append(f"iter_chunks RAISES {type(e).__name__}: {str(e)[:60]!r}")
    try:
        from cityqa.frames import load_frame
        df = load_frame(p)
        r = run_query(df, {"agg": {"column": "trees", "func": "sum"}})
        out.append(f"frame rows={len(df)} cols={[c for c in df.columns if not c.startswith('__')]} sum trees={r.value} (expect 46)")
    except Exception as e:
        out.append(f"load_frame RAISES {type(e).__name__}: {str(e)[:60]!r}")
    # all-null layer and an empty collection
    (root / "SRC_g2__allnull.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"a": 1}, "geometry": None}] * 3}), encoding="utf-8")
    (root / "SRC_g3__empty.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8")
    (root / "SRC_g4__nofeat.geojson").write_text('{"type": "FeatureCollection"}', encoding="utf-8")
    (root / "SRC_g5__trunc.geojson").write_text('{"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"a": 1}, "geometry": nu', encoding="utf-8")
    # json.dumps writes NaN / Infinity for non-finite floats (not strict JSON, but very common in the wild)
    (root / "SRC_g6__nanprop.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "a", "trees": float("nan")}, "geometry": {"type": "Point", "coordinates": [21.4, 41.9]}},
        {"type": "Feature", "properties": {"name": "b", "trees": 3}, "geometry": {"type": "Point", "coordinates": [21.5, 41.9]}}]}), encoding="utf-8")
    (root / "SRC_g7__infcoord.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "b", "trees": 3}, "geometry": {"type": "Point", "coordinates": [float("inf"), 41.9]}}]}), encoding="utf-8")
    from cityqa.frames import load_frame
    for n in ("SRC_g2__allnull", "SRC_g3__empty", "SRC_g4__nofeat", "SRC_g5__trunc", "SRC_g6__nanprop", "SRC_g7__infcoord"):
        pp = root / f"{n}.geojson"
        try:
            ch = len(chunks_of(pp, root))
            s1 = f"{ch}ch"
        except Exception as e:
            s1 = f"chunks RAISES {type(e).__name__}"
        try:
            df = load_frame(pp)
            s2 = f"frame {df.shape}"
        except Exception as e:
            s2 = f"frame RAISES {type(e).__name__}: {str(e)[:40]!r}"
        out.append(f"{n[:6]}: {s1}, {s2}")
    try:
        st = ingest_dir(root, BASE / "geo.jsonl", None)
        out.append(f"ingest_dir chunks={st.get('chunks')} errors={len(st.get('errors', []))}")
    except Exception as e:
        out.append(f"ingest_dir RAISES {type(e).__name__}")
    emit("geojson_null_geometries", time.time() - t, " || ".join(out))


@case
def geojson_big():
    t = time.time()
    root = d("geobig")
    p = root / "SRC_gb__big.geojson"
    n = int(os.environ.get("GEO_N", 100_000))
    with p.open("w", encoding="utf-8") as f:
        f.write('{"type":"FeatureCollection","features":[')
        for i in range(n):
            x = 21.0 + (i % 1000) * 1e-4
            y = 41.0 + (i // 1000) * 1e-4
            ring = [[x, y], [x + 5e-5, y], [x + 5e-5, y + 5e-5], [x, y + 5e-5], [x, y]]
            f.write(("," if i else "") + json.dumps({"type": "Feature", "properties": {"n": i, "name": f"p{i}"}, "geometry": {"type": "Polygon", "coordinates": [ring]}}))
        f.write("]}")
    mb = p.stat().st_size / 1e6
    t0 = time.time(); k = sum(1 for _ in iter_chunks(p, root)); t1 = time.time() - t0
    from cityqa.frames import load_frame
    t0 = time.time(); df = load_frame(p); t2 = time.time() - t0
    emit("geojson_big", time.time() - t, f"{n} polygons {mb:.0f} MB: iter_chunks {k} ch {t1:.1f}s; load_frame {df.shape} {t2:.1f}s; peak rss {rss_mb():.0f} MB")


# --------------------------------------------------------------------------- questions file

@case
def questions_file_variants():
    from cityqa.pipeline import load_questions
    t = time.time()
    root = d("q")
    variants = {
        "bom_comma": "﻿ID,Question,Source_IDs\r\nQ1,How many trees?,SRC_a1\r\nQ2,How long?,SRC_a2\r\n".encode("utf-8"),
        "bom_semicolon": "﻿ID;Question;Source_IDs\r\nQ1;How many trees?;SRC_a1\r\n".encode("utf-8"),
        "tab_sep": "ID\tQuestion\tSource_IDs\nQ1\tHow many?\tSRC_a1\n".encode("utf-8"),
        "cp1251": "ID,Question,Source_IDs\nQ1,Яка загальна довжина?,SRC_a1\n".encode("cp1251"),
        "cp1250": "ID,Question,Source_IDs\nQ1,Sa banorë ka Tiranë çdo vit?,SRC_a1\n".encode("cp1250"),
        "utf16": "ID,Question,Source_IDs\nQ1,How many?,SRC_a1\n".encode("utf-16"),
        "dup_ids": b"ID,Question,Source_IDs\nQ1,A?,SRC_a1\nQ1,B?,SRC_a1\n",
        "dup_ids_case": b"ID,Question,Source_IDs\nQ1,A?,SRC_a1\nq1,B?,SRC_a1\n",
        "dup_ids_ws": b"ID,Question,Source_IDs\nQ1,A?,SRC_a1\nQ1 ,B?,SRC_a1\n",
        "blank_id": b"ID,Question,Source_IDs\nQ1,A?,SRC_a1\n,B?,SRC_a1\n",
        "blank_lines": b"ID,Question,Source_IDs\n\nQ1,A?,SRC_a1\n\n\nQ2,B?,SRC_a1\n\n",
        "short_row": b"ID,Question,Source_IDs\nQ1,A?\nQ2\n",
        "extra_cols": b"ID,Question,Source_IDs,Answer\nQ1,A?,SRC_a1,x,y,z\n",
        "quoted_newline": b"ID,Question,Source_IDs\nQ1,\"line one\nline two?\",\"SRC_a1, SRC_a2\"\n",
        "huge_question": ("ID,Question,Source_IDs\nQ1," + "word " * 200000 + ",SRC_a1\n").encode("utf-8"),
        "header_only": b"ID,Question,Source_IDs\n",
        "zero_bytes": b"",
        "only_blank_lines": b"\n\n\n",
        "one_column": b"Question\nHow many?\nHow long?\n",
        "no_header_data": b"Q1,How many trees?,SRC_a1\nQ2,How long?,SRC_a2\n",
        "numeric_ids": b"ID,Question\n1,A?\n2,B?\n10,C?\n",
        "binary_junk": os.urandom(2000),
    }
    res = []
    for name, data in variants.items():
        p = root / f"{name}.csv"
        p.write_bytes(data)
        t0 = time.time()
        try:
            qs = load_questions(p)
            res.append(f"{name}: {len(qs)} q ids={[q.qid for q in qs][:3]} q0={(qs[0].text[:25] if qs else '')!r} src0={(qs[0].source_ids if qs else '')}")
        except Exception as e:
            res.append(f"{name}: RAISES {type(e).__name__}: {str(e)[:70]}")
    emit("questions_file_variants", time.time() - t, " || ".join(res))


@case
def questions_huge_field_fresh_process():
    """load_questions in a fresh interpreter (the real run order: questions are read before ingest raises the
    csv field limit). 150k-char and 2 MB question fields."""
    import subprocess
    from stress_common import PY, env
    t = time.time()
    root = d("qhuge")
    res = []
    for n_chars in (100_000, 150_000, 2_000_000):
        p = root / f"q_{n_chars}.csv"
        p.write_text("ID,Question,Source_IDs\nQ1," + "a" * n_chars + ",SRC_a1\n", encoding="utf-8")
        code = ("from pathlib import Path; from cityqa.pipeline import load_questions; "
                f"q = load_questions(Path(r'{p}')); print('ok', len(q), len(q[0].text))")
        r = subprocess.run([PY, "-W", "ignore", "-c", code], env=env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
        last = (r.stdout.strip() or r.stderr.strip().splitlines()[-1])[:90]
        res.append(f"{n_chars}: {last}")
    emit("questions_huge_field_fresh_process", time.time() - t, " || ".join(res))


@case
def long_single_line_text():
    """One huge line without newlines (minified export, OCR dump): _split_long copies the remainder per piece."""
    t = time.time()
    root = d("oneline")
    res = []
    for mb in (1, 4, 16):
        p = root / f"SRC_ol{mb}__oneline.txt"
        p.write_text(("The municipality spent 1234 EUR on lighting. " * (mb * 1_000_000 // 45)), encoding="utf-8")
        t0 = time.time()
        k = sum(1 for _ in iter_chunks(p, root))
        res.append(f"{mb} MB: {k} chunks {time.time() - t0:.1f}s")
    emit("long_single_line_text", time.time() - t, "; ".join(res) + f"; peak rss {rss_mb():.0f} MB")


if __name__ == "__main__":
    names = sys.argv[1:] or list(CASES)
    for n in names:
        try:
            CASES[n]()
        except Exception as e:
            emit(n, 0.0, f"HARNESS RAISED {type(e).__name__}: {e} {traceback.format_exc(limit=4)}")
