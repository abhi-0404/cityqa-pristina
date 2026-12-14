"""Ingestion: turn every source file into Chunks with exact, human-verifiable locators.

Public API
    iter_chunks(path, root, source_id=None) -> Iterator[Chunk]
    ingest_dir(root, out_jsonl, manifest_csv=None) -> dict      (also a CLI)
    load_table(path, sheet=None) -> DataFrame                   (adds __locator__)
    load_features(path) -> list[dict]                           (id, properties, geometry, locator)
    cityjson_attribute_table(path) -> DataFrame                 (adds __locator__)
    extract_zip_safely(zip_path, dest) -> list[Path]
    ocr_page(path, page_no) -> str | None                       (hook, returns None for now)

Readers stream where it matters (CityJSON via ijson, CSV via csv, GeoJSON via ijson) so
files of hundreds of MB do not have to fit in memory. A bad file never stops ingest_dir.
"""
from __future__ import annotations

import argparse
import codecs
import csv
import errno
import io
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import unicodedata
import zipfile
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime, time
from functools import lru_cache
from html.parser import HTMLParser
from itertools import chain, islice
from pathlib import Path
from time import monotonic as _monotonic
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator
from xml.etree import ElementTree as ET

from cityqa.types import Chunk, source_id_from_filename

if TYPE_CHECKING:  # pandas is imported lazily (it is slow to import)
    import pandas as pd

log = logging.getLogger("cityqa.ingest")
csv.field_size_limit(2**27)   # cells above the 128 KB default (also needed before _csv_rows runs)

MAX_CHUNKS_PER_FILE = 50_000   # safety cap per file
WINDOW = 1200                  # target characters per text window
PDF_PAGE_MAX = 1500            # pages up to this size stay one chunk
OCR_MIN_CHARS = 30             # pages with less text need OCR
HEADER_SCAN = 10               # rows scanned when looking for the table header
PDF_TABLES = True              # try pdfplumber find_tables() on each text page
LOCATOR_COL = "__locator__"

Rows = Iterator[tuple[int, list[Any]]]   # (1-based row number, cell values)


# --------------------------------------------------------------------------- text helpers

_WS = re.compile(r"\s+")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _norm(s: Any) -> str:
    """Collapse whitespace, drop control chars, NFC-normalise (keeps Cyrillic/Albanian)."""
    s = _CTRL.sub(" ", str(s))
    s = _WS.sub(" ", s).strip()
    return unicodedata.normalize("NFC", s)


def _split_long(text: str, size: int = WINDOW) -> list[str]:
    """Split one long string at sentence or word boundaries into pieces <= size (linear time)."""
    out: list[str] = []
    text = text.strip()
    n, pos = len(text), 0
    while n - pos > size:
        lo, hi = pos + size // 2, pos + size
        cut = max(text.rfind(". ", lo, hi), text.rfind("; ", lo, hi))
        cut = cut + 1 if cut > 0 else text.rfind(" ", lo, hi)
        if cut <= 0:
            cut = hi
        out.append(text[pos:cut].strip())
        pos = cut
        while pos < n and text[pos].isspace():
            pos += 1
    if pos < n:
        out.append(text[pos:])
    return out


def _pack(units: Iterable[tuple[int, str]], size: int = WINDOW) -> Iterator[tuple[int, int, str]]:
    """Pack (number, text) units into windows of about `size` chars.

    Blank units are paragraph breaks: they close a window once it is at least half full.
    Yields (first_number, last_number, text).
    """
    buf: list[str] = []
    first = last = 0
    length = 0

    def flush() -> tuple[int, int, str] | None:
        nonlocal buf, length
        if not buf:
            return None
        res = (first, last, " ".join(buf))
        buf, length = [], 0
        return res

    for n, raw in units:
        t = _norm(raw)
        if not t:
            if length >= size // 2:
                r = flush()
                if r:
                    yield r
            continue
        for piece in _split_long(t, size) if len(t) > size else [t]:
            if buf and length + len(piece) + 1 > size:
                r = flush()
                if r:
                    yield r
            if not buf:
                first = n
            buf.append(piece)
            length += len(piece) + 1
            last = n
    r = flush()
    if r:
        yield r


def _decode(data: bytes) -> str:
    """Decode bytes: utf-8 first, then cp1251 (if it looks Cyrillic) or cp1252, then latin-1."""
    return data.decode(_detect_encoding(data), errors="replace")


def _detect_encoding(sample: bytes) -> str:
    if sample[:4] in (codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE):
        return "utf-32"
    if sample[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE):
        return "utf-16"   # Excel "Unicode text"; the codec consumes the BOM
    try:
        codecs.getincrementaldecoder("utf-8-sig")().decode(sample, final=False)
        return "utf-8-sig"
    except UnicodeDecodeError:
        pass
    # Mostly valid UTF-8 with a few stray bytes: keep UTF-8 (the stray bytes become U+FFFD) rather
    # than reading every Cyrillic/Albanian letter through a single-byte code page.
    u = sample.decode("utf-8", errors="replace")
    bad = u.count("\ufffd")
    good = sum(ord(c) > 127 for c in u) - bad
    if bad and good >= 5 * bad:
        log.warning("text is UTF-8 with %d undecodable byte(s); they are replaced", bad)
        return "utf-8-sig"
    try:
        t1251 = sample.decode("cp1251")
    except UnicodeDecodeError:
        t1251 = None
    try:
        sample.decode("cp1252")
        ok1252 = True
    except UnicodeDecodeError:
        ok1252 = False
    if t1251 is not None:
        letters = sum(c.isalpha() for c in t1251)
        cyr = sum("Ѐ" <= c <= "ӿ" for c in t1251)
        if not ok1252 or (letters and cyr / letters > 0.5):
            return "cp1251"
        # A short Cyrillic text among Latin headers/ids: its words are pure Cyrillic, while cp1252 Albanian
        # or Czech read as cp1251 gives words that mix both scripts ('Sip\u043brfaqe').
        words = [w for w in re.findall(r"[^\W\d_]+", t1251) if any("Ѐ" <= c <= "ӿ" for c in w)]
        pure = sum(all("Ѐ" <= c <= "ӿ" for c in w) for w in words)
        if pure and pure >= 0.8 * len(words) and any(len(w) > 2 for w in words if all("Ѐ" <= c <= "ӿ" for c in w)):
            return "cp1251"
    return "cp1252" if ok1252 else "latin-1"


def _read_text(path: Path) -> str:
    return _decode(path.read_bytes())


def _mk(sid: str, locator: str, text: str, kind: str = "text", **meta: Any) -> Chunk:
    return Chunk(source_id=sid, locator=locator, text=text, kind=kind, meta=dict(meta))


def _fmt(v: Any) -> str:
    """Format one cell or attribute value as short readable text."""
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return str(int(v)) if v.is_integer() and abs(v) < 1e15 else str(v)
    if isinstance(v, datetime):
        return v.date().isoformat() if v.time() == time(0) else v.isoformat(sep=" ")
    if isinstance(v, (date, time)):
        return v.isoformat()
    if isinstance(v, (dict, list)):
        s = json.dumps(v, ensure_ascii=False, default=str)
        return s if len(s) <= 300 else s[:300] + "..."
    return _norm(v)


def _has(v: Any) -> bool:
    if v is None:
        return False
    if isinstance(v, float) and math.isnan(v):
        return False
    return not (isinstance(v, str) and not v.strip())


# --------------------------------------------------------------------------- OCR hook

def ocr_page(path: Path, page_no: int) -> str | None:
    """Hook for OCR of one PDF page (1-based). Returns None until a backend is plugged in."""
    return None


# OCR is slow (up to 120 s a page): cap the total seconds per run and the pages per document.
# Past a cap the page stays 'ocr_needed' and the text layer is still used.
_OCR_SPENT = [0.0]   # seconds spent in ocr_page during this run


def reset_ocr_budget() -> None:
    _OCR_SPENT[0] = 0.0


def _env_number(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _ocr_over_budget(pages_done: int, rel: str, warned: list[bool]) -> bool:
    """True when this page must not be OCR'd. Logs one warning per document."""
    max_pages = _env_number("CITYQA_OCR_MAX_PAGES", 60)
    budget = _env_number("CITYQA_OCR_BUDGET_S", 1800)
    why = (f"{pages_done} pages already OCR'd (CITYQA_OCR_MAX_PAGES={max_pages:g})" if pages_done >= max_pages else
           f"{_OCR_SPENT[0]:.0f} s spent (CITYQA_OCR_BUDGET_S={budget:g})" if _OCR_SPENT[0] >= budget else "")
    if why and not warned[0]:
        warned[0] = True
        log.warning("%s: OCR skipped for the remaining pages, %s; the text layer is still used", rel, why)
    return bool(why)


# --------------------------------------------------------------------------- PDF

def _render_table(rows: list[list[str]]) -> str:
    return "\n".join(" | ".join(r) for r in rows)


def _pdf_chunks(path: Path, sid: str, rel: str) -> Iterator[Chunk]:
    """Text per page with pypdfium2 (Apache/BSD), ruled tables with pdfplumber (MIT)."""
    import pypdfium2 as pdfium

    try:
        doc = pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError as e:
        if "password" in str(e).lower():
            raise ValueError("encrypted PDF") from e
        raise ValueError(f"unreadable PDF: {e}") from e
    plumber = None
    ocr_pages, ocr_warned = 0, [False]
    try:
        n_pages = len(doc)
        for idx in range(n_pages):
            n = idx + 1
            try:
                page = doc[idx]
                try:
                    tp = page.get_textpage()
                    try:
                        raw = tp.get_text_range()
                    finally:
                        tp.close()
                finally:
                    page.close()
            except Exception as e:  # one broken page must not stop the file
                log.warning("%s p. %d: text extraction failed: %s", rel, n, e)
                continue
            text = _norm(raw)
            loc = f"p. {n}"
            if len(text) < OCR_MIN_CHARS:
                if _ocr_over_budget(ocr_pages, rel, ocr_warned):
                    ocr = None
                else:
                    ocr_pages += 1
                    t_ocr = _monotonic()
                    try:
                        ocr = ocr_page(path, n)
                    finally:
                        _OCR_SPENT[0] += _monotonic() - t_ocr
                if ocr and _norm(ocr):
                    for k, (_, _, w) in enumerate(_pack(enumerate(ocr.splitlines(), 1)), 1):
                        yield _mk(sid, loc, w, "ocr", page=n, part=k)
                else:
                    yield _mk(sid, loc, text, "ocr_needed", page=n)
                continue
            if len(text) <= PDF_PAGE_MAX:
                yield _mk(sid, loc, text, "text", page=n)
            else:
                for k, (_, _, w) in enumerate(_pack(enumerate(raw.splitlines(), 1)), 1):
                    yield _mk(sid, loc, w, "text", page=n, part=k)
            if PDF_TABLES:
                if plumber is None:
                    plumber = _open_plumber(path, rel)
                if plumber:
                    yield from _pdf_tables(plumber, sid, rel, n)
    finally:
        if plumber:
            try:
                plumber.close()
            except Exception:
                pass
        doc.close()


def _open_plumber(path: Path, rel: str) -> Any:
    """pdfplumber handle for table finding, or False when the file cannot be opened by it."""
    try:
        import pdfplumber

        logging.getLogger("pdfminer").setLevel(logging.ERROR)  # e.g. 'CropBox missing' on every page
        return pdfplumber.open(path)
    except Exception as e:  # table finding is optional: text extraction already worked
        log.debug("%s: pdfplumber unavailable: %s", rel, e)
        return False


def _pdf_tables(plumber: Any, sid: str, rel: str, n: int) -> Iterator[Chunk]:
    page = None
    try:
        page = plumber.pages[n - 1]
        tables = page.find_tables()
    except Exception as e:  # odd page
        log.debug("%s p. %d: find_tables unavailable: %s", rel, n, e)
        return
    k = 0
    try:
        for t in tables:
            try:
                rows = [[_norm(c or "") for c in r] for r in t.extract()]
            except Exception as e:
                log.warning("%s p. %d: table extract failed: %s", rel, n, e)
                continue
            rows = [r for r in rows if any(r)]
            if len(rows) < 2 or max(len(r) for r in rows) < 2:
                continue
            k += 1
            yield _mk(sid, f"p. {n}, table {k}", _render_table(rows), "table",
                      page=n, table=k, rows=len(rows) - 1)
    finally:
        try:
            page.flush_cache()  # free parsed objects of this page
        except Exception:
            pass


# --------------------------------------------------------------------------- spreadsheets

_NUM_RE = re.compile(r"^[+-]?\d+([.,]\d+)?$")
_NA_TOKENS = {"", "-", chr(0x2013), "n/a", "na", "null", "none", "/"}  # chr: en dash as a missing-value marker


def _col_letter(i: int) -> str:
    from openpyxl.utils import get_column_letter
    return get_column_letter(i)


def _sheet_ref(name: str) -> str:
    """Sheet name as written in an Excel reference (quoted when needed)."""
    return name if re.fullmatch(r"[^\W\d][\w.]*", name) else "'" + name.replace("'", "''") + "'"


def _sniff_delimiter(sample: str, ext: str) -> str:
    if ext == ".tsv":
        return "\t"
    lines = [ln for ln in sample.splitlines() if ln.strip()][:30]
    best, best_score = ",", (-1.0, -1)
    for d in (",", ";", "\t", "|"):
        counts = [ln.count(d) for ln in lines]
        if not counts:
            continue
        mode, freq = Counter(counts).most_common(1)[0]
        if mode == 0:
            continue
        score = (freq / len(counts), mode)
        if score > best_score:
            best, best_score = d, score
    return best


def _csv_rows(path: Path) -> Rows:
    """Stream a CSV/TSV file as (file line number, cells). Line numbers count the header."""
    with path.open("rb") as fb:
        sample = fb.read(256 * 1024)
    enc = _detect_encoding(sample)
    delim = _sniff_delimiter(sample.decode(enc, errors="replace"), path.suffix.lower())
    csv.field_size_limit(2**27)
    with path.open("r", encoding=enc, errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter=delim)
        for row in reader:
            yield reader.line_num, row


def _xlsx_sheets(path: Path, only: str | None) -> Iterator[tuple[str, bool, Rows]]:
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        for ws in wb.worksheets:
            if only is not None and ws.title != only:
                continue
            try:
                ws.reset_dimensions()  # dimension tags are often wrong in read-only mode
            except Exception:
                pass
            yield ws.title, True, ((i, list(r)) for i, r in enumerate(ws.iter_rows(values_only=True), 1))
    finally:
        wb.close()


def _xls_sheets(path: Path, only: str | None) -> Iterator[tuple[str, bool, Rows]]:
    import pandas as pd

    try:
        frames = pd.read_excel(path, sheet_name=None, header=None, engine="xlrd")
    except ImportError as e:
        raise RuntimeError("reading .xls needs the xlrd package, which is not installed") from e
    for name, df in frames.items():
        df = df.astype(object).where(df.notna(), None)
        yield str(name), True, ((i, list(r)) for i, r in enumerate(df.itertuples(index=False, name=None), 1))


_ODS_T = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
_ODS_O = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
_ODS_X = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
ODS_MAX_REPEAT = 512        # a repeated non-empty cell or row is expanded at most this many times


def _ods_text(el: ET.Element) -> str:
    """Visible text of an ODS cell: paragraphs joined by newlines, <text:s/> as spaces."""
    paras = []
    for p in el.iter(_ODS_X + "p"):
        buf: list[str] = []

        def walk(e: ET.Element) -> None:
            if e.tag == _ODS_X + "s":
                buf.append(" " * int(e.get(_ODS_X + "c", "1") or 1))
            elif e.tag == _ODS_X + "tab":
                buf.append("\t")
            elif e.tag == _ODS_X + "line-break":
                buf.append("\n")
            elif e.text:
                buf.append(e.text)
            for ch in e:
                walk(ch)
                if ch.tail:
                    buf.append(ch.tail)
        walk(p)
        paras.append("".join(buf))
    return "\n".join(paras).strip()


def _ods_displayed(text: str, val: float | None) -> int | float | None:
    """The number as displayed ('1,234.6', '1 234,6', '12,3 %', '(5)'), accepted only when it agrees
    with the stored value within the shown precision; otherwise None (use the stored value)."""
    t = re.sub(r"[%\s\u00a0\u202f£$€]", "", text)
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()")
    if not re.fullmatch(r"[+-]?[\d.,]*\d", t or ""):
        return None
    cands = []
    for dec, grp in ((".", ","), (",", ".")):
        u = t.replace(grp, "")
        if u.count(dec) > 1:
            continue
        u = u.replace(dec, ".")
        try:
            x = float(u)
        except ValueError:
            continue
        nd = len(u.split(".")[1]) if "." in u else 0
        cands.append((-x if neg else x, nd))
    for x, nd in cands:
        if val is None or abs(x - val) <= 0.5 * 10 ** -nd + 1e-9 * max(1.0, abs(val)):
            return int(x) if nd == 0 and abs(x) < 1e15 else x
    return None


# Per question: the answerer sets 'display' or 'stored' from the question's context (None: default).
ODS_VALUES: "ContextVar[str | None]" = ContextVar("cityqa_ods_values", default=None)


def ods_value_mode(context: str) -> str | None:
    """'display' or 'stored' when a question's context states which numbers to use, else None."""
    disp = re.search(r"visibly formatted|as (?:they are )?(?:displayed|shown|formatted)|displayed (?:values|numbers|figures)"
                     r"|as they appear", context or "", re.I)
    sto = re.search(r"stored (?:numeric )?(?:cell )?values|underlying (?:cell )?values|unrounded (?:cell )?values"
                    r"|full (?:stored )?precision|including their decimal precision", context or "", re.I)
    if disp and sto:
        return "display" if disp.start() < sto.start() else "stored"
    return "display" if disp else ("stored" if sto else None)


def _ods_value(cell: ET.Element, stored: bool) -> Any:
    """Cell value: numbers as they are displayed (e.g. '1,234.6' -> 1234.6, '12.3%' -> 12.3), unless
    CITYQA_ODS_VALUES=stored asks for the full stored value. Text and markers like '[z]' stay text."""
    vt = cell.get(_ODS_O + "value-type")
    text = _ods_text(cell)
    if vt in ("float", "percentage", "currency"):
        raw = cell.get(_ODS_O + "value")
        try:
            val = float(raw) if raw is not None else None
        except ValueError:
            val = None
        if vt == "percentage" and val is not None:
            val *= 100
        if not stored and text:
            shown = _ods_displayed(text, val)
            if shown is not None:
                return shown
        if val is not None:
            return int(val) if val.is_integer() and abs(val) < 1e15 else val
        return text or None
    if vt == "date":
        dv = cell.get(_ODS_O + "date-value") or ""
        try:
            return datetime.fromisoformat(dv) if "T" in dv else date.fromisoformat(dv[:10])
        except ValueError:
            return text or dv or None
    if vt == "boolean":
        return text or cell.get(_ODS_O + "boolean-value")
    return text or None


def _ods_sheets(path: Path, only: str | None) -> Iterator[tuple[str, bool, Rows]]:
    """OpenDocument spreadsheets (.ods) with the standard library. Repeated rows / columns are
    expanded (trailing empty repeats are dropped). A parsed workbook is cached, since the table
    route opens its sheets one by one."""
    import os
    mode = ODS_VALUES.get() or os.environ.get("CITYQA_ODS_VALUES", "display")
    stored = mode.lower() == "stored"
    st = path.stat()
    for name, rows in _ods_read(str(path), st.st_mtime_ns, st.st_size, stored):
        if only is None or only == name:
            yield name, True, iter(rows)


@lru_cache(maxsize=2)
def _ods_read(path_s: str, _mtime: int, _size: int, stored: bool) -> tuple[tuple[str, tuple], ...]:
    only = None
    path = Path(path_s)
    with zipfile.ZipFile(path) as z, z.open("content.xml") as f:
        sheets: list[tuple[str, list[tuple[int, list[Any]]]]] = []
        cur_name, cur_rows, row_no, depth = None, [], 0, 0
        for ev, el in ET.iterparse(f, events=("start", "end")):
            if el.tag == _ODS_T + "table":
                if ev == "start":
                    depth += 1
                    if depth == 1:
                        cur_name, cur_rows, row_no = el.get(_ODS_T + "name") or f"Sheet{len(sheets) + 1}", [], 0
                    continue
                depth -= 1
                if depth == 0:
                    if only is None or only == cur_name:
                        sheets.append((cur_name, cur_rows))
                    el.clear()
                continue
            if ev != "end" or el.tag != _ODS_T + "table-row" or depth != 1:
                continue
            reps = int(el.get(_ODS_T + "number-rows-repeated", "1") or 1)
            vals: list[Any] = []
            if only is None or only == cur_name:
                for cell in el:
                    if cell.tag not in (_ODS_T + "table-cell", _ODS_T + "covered-table-cell"):
                        continue
                    n = int(cell.get(_ODS_T + "number-columns-repeated", "1") or 1)
                    v = _ods_value(cell, stored)
                    if v is None or (isinstance(v, str) and not v.strip()):
                        vals.extend([None] * min(n, 16384))
                    else:
                        vals.extend([v] * min(n, ODS_MAX_REPEAT))
                while vals and vals[-1] is None:
                    vals.pop()
            el.clear()
            if vals:
                for k in range(min(reps, ODS_MAX_REPEAT)):
                    cur_rows.append((row_no + k + 1, list(vals)))
            row_no += reps
    return tuple((name, tuple(rows)) for name, rows in sheets)


GPKG_MAX_ROWS = 50_000


def _gpkg_geom(blob: Any) -> str | None:
    """GeoPackage geometry blob -> short WKT (points keep full coordinates)."""
    if not isinstance(blob, (bytes, bytearray)) or len(blob) < 8 or blob[:2] != b"GP":
        return None
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}.get((blob[3] >> 1) & 7, 0)
    try:
        import shapely
        g = shapely.from_wkb(bytes(blob[8 + env:]))
    except Exception:
        return None
    if g is None or g.is_empty:
        return None
    if g.geom_type == "Point":
        return f"POINT ({g.x:.2f} {g.y:.2f})"
    c = g.centroid
    return f"{g.geom_type.upper()} (centroid {c.x:.2f} {c.y:.2f})"


def _gpkg_sheets(path: Path, only: str | None) -> Iterator[tuple[str, bool, Rows]]:
    """GeoPackage (SQLite) feature and attribute tables, read with the standard library. The
    geometry column becomes short WKT in the layer's own CRS."""
    import sqlite3
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        tables = [r[0] for r in con.execute(
            "select table_name from gpkg_contents where data_type in ('features', 'attributes') order by table_name")]
        geom_cols = {r[0]: r[1] for r in con.execute("select table_name, column_name from gpkg_geometry_columns")}
        for t in tables:
            if only is not None and only != t:
                continue
            cols = [r[1] for r in con.execute(f'pragma table_info("{t}")')]
            gc = geom_cols.get(t)
            rows: list[tuple[int, list[Any]]] = [(1, list(cols))]
            for i, rec in enumerate(con.execute(f'select * from "{t}" limit {GPKG_MAX_ROWS}'), 2):
                vals = list(rec)
                if gc in cols:
                    j = cols.index(gc)
                    vals[j] = _gpkg_geom(vals[j])
                vals = [None if isinstance(v, (bytes, bytearray)) else v for v in vals]
                rows.append((i, vals))
            yield t, False, iter(rows)
    finally:
        con.close()


def _iter_sheets(path: Path, only: str | None = None) -> Iterator[tuple[str, bool, Rows]]:
    """Yield (sheet name, cell-addressed?, rows). Dispatches on content, not just extension."""
    ext = path.suffix.lower()
    if ext == ".ods":
        yield from _ods_sheets(path, only)
        return
    if ext == ".gpkg":
        yield from _gpkg_sheets(path, only)
        return
    if ext in (".xlsx", ".xlsm", ".xls"):
        with path.open("rb") as f:
            magic = f.read(4)
        if magic[:2] == b"PK":
            yield from _xlsx_sheets(path, only)
            return
        if magic == b"\xd0\xcf\x11\xe0":
            yield from _xls_sheets(path, only)
            return
        # a text export saved with an Excel extension: read it as CSV
    name = path.stem
    if only is None or only == name:
        yield name, False, _csv_rows(path)


def _is_textual(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip()) and not _NUM_RE.match(v.strip().replace(" ", ""))


def _is_year(v: Any) -> bool:
    """A cell that is a calendar year (1900-2100), typed as a number or written as text."""
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return float(v).is_integer() and 1900 <= v <= 2100
    return isinstance(v, str) and bool(re.fullmatch(r"(19|20)\d\d", v.strip()))


def _yearish(v: Any) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, str) and re.fullmatch(r"\d{4}", v.strip()):
        v = int(v.strip())
    return v if isinstance(v, int) and 1900 <= v <= 2100 else None


def _textual_cells(vals: list[Any]) -> list[bool]:
    """Which non-empty cells read as labels. Years count as labels when a row holds three or more
    distinct ones ('Region | 1990 | 2000 | 2001 ...' is a header, not data)."""
    cells = [v for v in vals if _has(v)]
    years = [y for y in (_yearish(v) for v in cells) if y is not None]
    year_hdr = len(set(years)) >= 3 and 2 * len(set(years)) >= len(years)   # two tables side by side repeat years
    return [_is_textual(v) or (year_hdr and _yearish(v) is not None) for v in cells]


def _find_header(head: list[tuple[int, list[Any]]]) -> int | None:
    """Index in `head` of the header row: the first wide row made mostly of text cells."""
    counts = [sum(_has(v) for v in vals) for _, vals in head]
    width = max(counts, default=0)
    if width == 0:
        return None
    need = max(2 if width >= 2 else 1, math.ceil(0.6 * width))
    for i, (_, vals) in enumerate(head):
        cells = [v for v in vals if _has(v)]
        if len(cells) < need:
            continue
        frac = sum(_textual_cells(vals)) / len(cells)
        if frac >= 0.8:
            return i
        if _is_textual(cells[0]) and sum(_is_textual(v) or _is_year(v) for v in cells) / len(cells) >= 0.8:
            # "District | 2019 | 2020 | 2021": year columns count as header cells when numbers follow
            # The years must rise strictly and the next row must not hold years in the same columns,
            # or a headerless "Zagreb | 1995 | 2001" data row would be taken for the header.
            years = [(j, int(float(str(v).strip()))) for j, v in enumerate(vals) if _has(v) and _is_year(v)]
            rising = all(b[1] > a[1] for a, b in zip(years, years[1:]))
            nxt = next((c for c in head[i + 1:] if any(_has(v) for v in c[1])), None)
            if rising and nxt is not None:
                nc = [v for v in nxt[1] if _has(v)]
                year_below = any(j < len(nxt[1]) and _has(nxt[1][j]) and _is_year(nxt[1][j]) for j, _ in years)
                if not year_below and sum(_is_textual(v) for v in nc) / len(nc) < 0.5:
                    return i
        if frac >= 0.5:  # e.g. "Region | 2021 | 2022": text first, then a numeric data row
            nxt = next((c for c in head[i + 1:] if any(_has(v) for v in c[1])), None)
            if nxt is not None:
                nc = [v for v in nxt[1] if _has(v)]
                if sum(_textual_cells(nxt[1])) / len(nc) < frac:
                    return i
    return None


SECTION_COL = "Section"


@dataclass
class _Table:
    name: str
    addressed: bool           # True: locator is an Excel range, False: "row N"
    header: list[str]
    header_row: int           # 0 when no header row was found
    col_lo: int               # 0-based first header column
    preamble: list[str]       # text rows above the header (titles)
    rows: Rows                # data rows (still may contain empty rows)
    ref_name: str = ""        # the real sheet name for locators (name may carry a part title)
    sections: dict[int, str] | None = None   # row number -> section label (stacked blocks)

    def label(self, i: int) -> str:
        return self.header[i] if i < len(self.header) else f"Col {_col_letter(i + 1)}"

    def locator(self, row_no: int, vals: list[Any]) -> str:
        if not self.addressed:
            return f"row {row_no}"
        last = max((i for i, v in enumerate(vals) if _has(v)), default=0) + 1
        lo, hi = self.col_lo + 1, max(len(self.header), last)
        a, b = f"{_col_letter(lo)}{row_no}", f"{_col_letter(hi)}{row_no}"
        ref = _sheet_ref(self.ref_name or self.name)
        return f"{ref}!{a}" if lo == hi else f"{ref}!{a}:{b}"


def _header_names(hvals: list[Any]) -> list[str]:
    last = max(i for i, v in enumerate(hvals) if _has(v))
    names: list[str] = []
    seen: Counter[str] = Counter()
    for i in range(last + 1):
        nm = _fmt(hvals[i]) if _has(hvals[i]) else f"Col {_col_letter(i + 1)}"
        seen[nm] += 1
        names.append(nm if seen[nm] == 1 else f"{nm} ({seen[nm]})")
    return names


def _parse_sheet(name: str, addressed: bool, rows: Rows) -> _Table:
    head = list(islice(rows, HEADER_SCAN))
    hi = _find_header(head)
    if hi is None:
        width = max((len(v) for _, v in head), default=0)
        header = [f"Col {_col_letter(i + 1)}" for i in range(width)]
        return _Table(name, addressed, header, 0, 0, [], chain(head, rows))
    hrow, hvals = head[hi]
    names = _header_names(hvals)
    pre = [" | ".join(_fmt(v) for v in vals if _has(v)) for _, vals in head[:hi]]
    lo = next(i for i, v in enumerate(hvals) if _has(v))
    return _Table(name, addressed, names, hrow, lo, [p for p in pre if p], chain(head[hi + 1:], rows))


SHEET_MAX_ROWS = 50_000       # sheets up to this many rows are restructured in memory


def _slice(vals: list[Any], lo: int, hi: int) -> list[Any]:
    """Cells outside [lo, hi] blanked, positions kept (so locators stay true to the sheet)."""
    out = [v if lo <= i <= hi else None for i, v in enumerate(vals[:hi + 1])]
    while out and not _has(out[-1]):
        out.pop()
    return out


def _sectioned(name: str, ref: str, hrow: int, hvals: list[Any], pre: list[str],
               body: list[tuple[int, list[Any]]]) -> _Table:
    """One table from its header and body rows. Stacked blocks are flattened: a row repeating the
    header's labels ('Helsinki | 1990 | 2000 ...' after 'PKS | 1990 | 2000 ...') starts a new block
    named by its first cell, and so does a row holding only a first-column label. The block name
    goes into a 'Section' column; the repeated header rows themselves are not data."""
    lo = next(i for i, v in enumerate(hvals) if _has(v))
    names = _header_names(hvals)
    key = [_fmt(v) for v in hvals[lo + 1:]]
    n_key = sum(1 for k in key if k)
    sections: dict[int, str] = {}
    data: list[tuple[int, list[Any]]] = []
    first_label = _fmt(hvals[lo]) if _has(hvals[lo]) else ""
    current = first_label
    repeats, labels = 0, {first_label}
    pending: str | None = None
    width = len(names)
    for row_no, vals in body:
        cells = [(i, v) for i, v in enumerate(vals) if _has(v)]
        if not cells:
            continue
        rest = [_fmt(v) for v in vals[lo + 1:lo + 1 + len(key)]]
        rest += [""] * (len(key) - len(rest))
        if n_key >= 2 and sum(1 for a, b in zip(rest, key) if a and a == b) >= max(2, int(0.8 * n_key)):
            pending = _fmt(vals[lo]) if lo < len(vals) and _has(vals[lo]) else current
            continue
        if width >= 3 and len(cells) == 1 and cells[0][0] == lo and _is_textual(cells[0][1]) and data:
            pending = _fmt(cells[0][1])   # a block label, or a footnote ('Source: ...') if no data follows
            continue
        if pending is not None:   # a label counts as a section only when data rows follow it
            current, pending = pending, None
            repeats += 1
            labels.add(current)
        sections[row_no] = current
        data.append((row_no, vals))
    if repeats and len(labels) > 1:
        if first_label and first_label in labels:
            names[lo] = "Item"
        t = _Table(name, True, names, hrow, lo, pre, iter(data), ref_name=ref, sections=sections)
    else:
        t = _Table(name, True, names, hrow, lo, pre, iter(data), ref_name=ref)
    return t


def _parse_parts(name: str, addressed: bool, rows: Rows) -> list[_Table]:
    """Tables of one sheet. Spreadsheets are read whole and may hold several tables side by side
    (separated by an empty column) and stacked blocks with repeated headers; csv files stream."""
    if not addressed:
        return [_parse_sheet(name, addressed, rows)]
    allrows = list(islice(rows, SHEET_MAX_ROWS + 1))
    if len(allrows) > SHEET_MAX_ROWS:
        return [_parse_sheet(name, addressed, chain(allrows, rows))]
    head = allrows[:HEADER_SCAN]
    hi = _find_header(head)
    if hi is None:
        return [_parse_sheet(name, addressed, iter(allrows))]
    hrow, hvals = head[hi]
    below = allrows[hi + 1:]
    width = max([len(hvals)] + [len(v) for _, v in below])
    used = [False] * width
    for _, vals in [head[hi]] + below:
        for i, v in enumerate(vals):
            if _has(v):
                used[i] = True
    runs, start = [], None
    for i in range(width + 1):
        if i < width and used[i]:
            start = i if start is None else start
        elif start is not None:
            runs.append((start, i - 1))
            start = None
    runs = [r for r in runs if r[1] - r[0] + 1 >= 3 and any(_has(v) for v in hvals[r[0]:r[1] + 1])]
    if len(runs) < 2:
        runs = [(0, width - 1)]
    tables = []
    for k, (lo, hi_c) in enumerate(runs):
        part_h = _slice(hvals, lo, hi_c)
        if not any(_has(v) for v in part_h):
            continue
        pre_rows = [_slice(v, max(0, lo - 2) if k else 0, hi_c) for _, v in head[:hi]]
        pre = [" | ".join(_fmt(v) for v in vals if _has(v)) for vals in pre_rows]
        pre = [p for p in pre if p]
        title = ""
        for vals in pre_rows:
            cell = next((v for v in vals if _is_textual(v)), None)
            if cell is not None:
                title = _fmt(cell)
                break
        pname = name
        if len(runs) > 1:
            pname = f"{name} | {title[:60]}" if title else f"{name} | {_col_letter(lo + 1)}-{_col_letter(hi_c + 1)}"
            if any(t.name == pname for t in tables):
                pname = f"{pname} ({_col_letter(lo + 1)})"
        body = [(r, _slice(v, lo, hi_c)) for r, v in below]
        tables.append(_sectioned(pname, name, hrow, part_h, pre, body))
    return tables or [_parse_sheet(name, addressed, iter(allrows))]


def _iter_tables(path: Path, only: str | None = None) -> Iterator[_Table]:
    """Every table of a workbook or csv; `only` selects one by its (part) name."""
    base = only.split(" | ", 1)[0] if only else None
    for name, addressed, raw in _iter_sheets(path, base):
        for t in _parse_parts(name, addressed, raw):
            if only is None or t.name == only or (t.name.split(" | ", 1)[0] == only and " | " not in only):
                yield t


def _row_text(t: _Table, vals: list[Any], row_no: int | None = None) -> str:
    parts = [f"{t.label(i)}: {_fmt(v)}" for i, v in enumerate(vals) if _has(v) and _fmt(v)]
    if t.sections is not None and row_no in t.sections:
        parts.insert(0, f"{SECTION_COL}: {t.sections[row_no]}")
    return " | ".join([f"Sheet: {t.name}"] + parts)


def _table_chunks(path: Path, sid: str, rel: str) -> Iterator[Chunk]:
    limit = MAX_CHUNKS_PER_FILE - 1
    for t in _iter_tables(path):
        name = t.name
        count, firsts = 0, []
        for row_no, vals in t.rows:
            if not any(_has(v) for v in vals):
                continue
            count += 1
            text = _row_text(t, vals, row_no)
            if len(firsts) < 3:
                firsts.append(text.split(" | ", 1)[1] if " | " in text else "")
            if count <= limit:
                yield _mk(sid, t.locator(row_no, vals), text, "table_row", sheet=name, row=row_no)
        if count > limit:
            log.warning("%s sheet %s: %d rows, only the first %d become chunks", rel, name, count, limit)
        if count == 0 and t.header_row == 0:
            continue
        cols = ", ".join(t.header)
        summary = [f"Sheet: {name}", f"Columns: {cols}", f"Rows: {count}"]
        if t.preamble:
            summary.append("Title rows: " + " / ".join(t.preamble[:3]))
        summary += [f"Row {i}: {r}" for i, r in enumerate(firsts, 1)]
        yield _mk(sid, f"Sheet {name}", "\n".join(summary), "table",
                  sheet=name, rows=count, columns=t.header, header_row=t.header_row)


def _semicolon_csv(path: Path) -> bool:
    """True for a ';'-delimited CSV, the usual export of comma-decimal (Albanian/Serbian) locales."""
    if path.suffix.lower() not in (".csv", ".txt"):
        return False
    try:
        with path.open("rb") as fb:
            sample = fb.read(64 * 1024)
    except OSError:
        return False
    return _sniff_delimiter(sample.decode(_detect_encoding(sample), errors="replace"), path.suffix.lower()) == ";"


_COMMA_DECIMAL = re.compile(r"^[+-]?\d+,\d{1,2}$|^[+-]?\d+,\d{4,}$")


def _coerce_numeric(values: list[Any], comma_locale: bool = False) -> list[Any] | None:
    """Parse a column of strings as numbers ('1,5', '1.234,5', '1,234.5', '12'); None if not numeric.

    `comma_locale` says the table itself shows a comma-decimal locale (';' delimiter or comma
    decimals in other cells); only then may '4.512' be read as 4512 rather than 4.512."""
    items = [None if (v is None or _norm(v).lower() in _NA_TOKENS) else re.sub(r"(?<=\d)[  ](?=\d{3})", "", _norm(v))
             for v in values]
    present = [s for s in items if s is not None]
    if not present or any(re.match(r"^[+-]?0\d", s) or len(re.sub(r"\D", "", s)) > 15 for s in present):
        return None  # leading zeros or very long digit runs are identifiers, not numbers
    thousands = re.compile(r"^[+-]?[1-9]\d{0,2}(\.\d{3})+$")
    multi_group = any(s.count(".") >= 2 for s in present)
    if ((comma_locale or multi_group) and sum(bool(thousands.match(s)) for s in present) >= 3
            and all(thousands.match(s) or re.match(r"^[+-]?\d{1,3}$", s) for s in present)):
        # Albanian/Serbian dotted thousands ('135.612', '1.234.567'): every value is a 1-3 digit
        # group, or dot groups of exactly 3 digits. A column with any other decimal ('1.5') stays decimal.
        return [None if s is None else float(s.replace(".", "")) for s in items]
    dot = (re.compile(r"^[+-]?\d+(\.\d+)?$"), re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$"))
    comma = (re.compile(r"^[+-]?\d+(,\d+)?$"), re.compile(r"^[+-]?\d{1,3}(\.\d{3})+(,\d+)?$"))
    def as_dot() -> list[Any] | None:
        if all(any(p.match(s) for p in dot) for s in present):
            return [None if s is None else float(s.replace(",", "")) for s in items]
        return None

    def as_comma() -> list[Any] | None:
        if all(any(p.match(s) for p in comma) for s in present):
            return [None if s is None else float(s.replace(".", "").replace(",", ".")) for s in items]
        return None

    if comma_locale and not any("." in s for s in present):
        # '1,250' in a comma-decimal table is 1.25 (hectares), not 1250: comma reading first
        return as_comma() or as_dot()
    return as_dot() or as_comma()


def sheet_names(path: Path) -> list[str]:
    """Sheet names of a workbook; a csv/tsv has one 'sheet' named after the file."""
    return [t.name for t in _iter_tables(Path(path))]


def load_table(path: Path, sheet: str | int | None = None) -> "pd.DataFrame":
    """Load one sheet (default: the first with data) as a cleaned DataFrame.

    Title rows above the header are dropped, empty rows and columns removed, numeric text
    converted, and an extra column `__locator__` holds each row's locator.
    """
    import pandas as pd

    path = Path(path)
    for idx, t in enumerate(_iter_tables(path, sheet if isinstance(sheet, str) else None)):
        if isinstance(sheet, int) and idx != sheet:
            continue
        data: list[list[Any]] = []
        locs: list[str] = []
        secs: list[Any] = []
        for row_no, vals in t.rows:
            if any(_has(v) for v in vals):
                data.append([_norm(v) if isinstance(v, str) and v.strip() else (v if _has(v) else None) for v in vals])
                locs.append(t.locator(row_no, vals))
                if t.sections is not None:
                    secs.append(t.sections.get(row_no))
        if not data and sheet is None:
            continue
        ncols = max([len(t.header)] + [len(r) for r in data])
        cols = [t.label(i) for i in range(ncols)]
        data = [r + [None] * (ncols - len(r)) for r in data]
        df = pd.DataFrame(data, columns=cols, dtype=object)
        comma_locale = _semicolon_csv(path) or sum(
            1 for r in data for v in r if isinstance(v, str) and _COMMA_DECIMAL.match(v)) >= 3
        for c in list(df.columns):
            col = df[c].tolist()
            if all(v is None for v in col):
                df = df.drop(columns=c)
                continue
            if all(v is None or isinstance(v, str) for v in col):
                num = _coerce_numeric(col, comma_locale)
                if num is not None:
                    s = pd.Series(num, dtype="float64")
                    df[c] = s.astype("Int64") if s.dropna().apply(float.is_integer).all() else s
        if t.sections is not None:
            df.insert(0, SECTION_COL if SECTION_COL not in df.columns else f"{SECTION_COL} (block)", secs)
        df[LOCATOR_COL] = locs
        df = df.reset_index(drop=True)
        # Table title rows (first ones name the table, the last one often states the unit), to rank tables.
        df.attrs["title"] = " / ".join(dict.fromkeys(t.preamble[:3] + t.preamble[-2:]))[:600]
        return df
    return pd.DataFrame({LOCATOR_COL: []})


# --------------------------------------------------------------------------- JSON helpers

def _open_bin(path: Path) -> io.BufferedReader:
    f = path.open("rb")
    if f.read(3) != b"\xef\xbb\xbf":
        f.seek(0)
    return f  # type: ignore[return-value]


def _ijson() -> Any:
    import ijson
    return ijson


JSON_FALLBACK_BYTES = 200 * 1024**2   # whole-file json.load fallback only below this size


def _json_whole(f: Any) -> Any:
    """Parse a whole JSON file with the stdlib parser, which accepts NaN, Infinity and -Infinity."""
    f.seek(0)
    if f.seek(0, 2) > JSON_FALLBACK_BYTES:
        raise ValueError(f"JSON is not valid for the streaming parser and is over {JSON_FALLBACK_BYTES >> 20} MB")
    f.seek(0)
    data = f.read()
    return json.loads(data[3:] if data[:3] == b"\xef\xbb\xbf" else data)


def _items_of(obj: Any, prefix: str) -> Iterator[Any]:
    """The values ijson.items(prefix) would yield from an already parsed document."""
    nodes = [obj]
    for part in [p for p in prefix.split(".") if p]:
        if part == "item":
            nodes = [x for n in nodes if isinstance(n, list) for x in n]
        else:
            nodes = [n[part] for n in nodes if isinstance(n, dict) and part in n]
    yield from nodes


def _ij_items(f: Any, prefix: str) -> Iterator[Any]:
    ij = _ijson()
    done = 0
    try:
        try:
            for item in ij.items(f, prefix, use_float=True):
                yield item
                done += 1
        except TypeError:  # old ijson without use_float
            f.seek(0)
            done = 0
            for item in ij.items(f, prefix):
                yield item
                done += 1
    except ij.JSONError:
        # e.g. NaN / Infinity, which json.dumps writes but ijson rejects: reparse with the stdlib parser
        log.warning("streaming JSON parse failed, retrying with the standard parser")
        for i, item in enumerate(_items_of(_json_whole(f), prefix)):
            if i >= done:
                yield item


def _sniff_json(path: Path) -> str:
    """Classify a JSON file from its top-level keys without loading it."""
    ij = _ijson()
    kinds = {"CityJSON": "cityjson", "CityJSONFeature": "cityjson_feature", "FeatureCollection": "featurecollection",
             "Feature": "feature"}
    geom = {"Point", "MultiPoint", "LineString", "MultiLineString", "Polygon", "MultiPolygon", "GeometryCollection"}
    try:
        with _open_bin(path) as f:
            for i, (prefix, event, value) in enumerate(ij.parse(f)):
                if i == 0 and event == "start_array":
                    return "other"
                if prefix == "" and event == "map_key":
                    if value == "CityObjects":
                        return "cityjson"
                    if value == "features":
                        return "featurecollection"
                if prefix == "type" and event == "string":
                    return kinds.get(value, "geometry" if value in geom else "other")
                if i > 200_000:
                    break
    except ij.JSONError:   # NaN / Infinity before the decisive key: classify from the parsed document
        with _open_bin(path) as f:
            doc = _json_whole(f)
        if isinstance(doc, dict):
            for key, value in doc.items():
                if key == "CityObjects":
                    return "cityjson"
                if key == "features":
                    return "featurecollection"
                if key == "type" and isinstance(value, str):
                    return kinds.get(value, "geometry" if value in geom else "other")
    return "other"


_ID_KEYS = ("id", "ID", "Id", "fid", "FID", "objectid", "OBJECTID", "osm_id", "gid")


def _leaf_path(path: str, key: str) -> str:
    return f"{path}.{key}" if re.fullmatch(r"[\w\-]+", key) else f'{path}["{key}"]'


def _flatten(obj: Any, path: str = "$") -> Iterator[tuple[str, str]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flatten(v, _leaf_path(path, str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _flatten(v, f"{path}[{i}]")
    elif obj is not None and _fmt(obj):
        yield path, _fmt(obj) if not isinstance(obj, str) else _norm(obj)


_TOKEN = re.compile(r'\.[^.\[\]]+|\[\d+\]|\["[^"]*"\]')


def _common_path(paths: list[str]) -> str:
    """Locator for several JSON leaves: the single path or their shared parent ('$' at worst)."""
    if len(paths) == 1:
        return paths[0]
    toks = [_TOKEN.findall(p) for p in paths]
    common: list[str] = []
    span = ""
    for parts in zip(*toks):
        if len(set(parts)) != 1:
            idx = [re.fullmatch(r"\[(\d+)\]", p) for p in parts]
            if all(idx):  # same array, different elements: show the index range
                nums = [int(m.group(1)) for m in idx if m]
                span = f"[{min(nums)}..{max(nums)}]"
            break
        common.append(parts[0])
    if not span and len(common) == min(len(t) for t in toks):  # one path is the parent of the others
        common = common[:-1]
    return "$" + "".join(common) + span


def _json_chunks_generic(data: Any, sid: str, base: str = "$", kind: str = "text", **meta: Any) -> Iterator[Chunk]:
    """Flatten arbitrary JSON into ~WINDOW char chunks located by JSON path."""
    buf: list[tuple[str, str]] = []
    length = 0

    def emit() -> Chunk:
        nonlocal buf, length
        c = _mk(sid, _common_path([p for p, _ in buf]), "\n".join(f"{p}: {v}" for p, v in buf), kind, **meta)
        buf, length = [], 0
        return c

    for path, val in _flatten(data, base):
        line = f"{path}: {val}"
        if len(line) > WINDOW:
            if buf:
                yield emit()
            for k, piece in enumerate(_split_long(val), 1):
                yield _mk(sid, path, f"{path}: {piece}", kind, part=k, **meta)
            continue
        if buf and length + len(line) + 1 > WINDOW:
            yield emit()
        buf.append((path, val))
        length += len(line) + 1
    if buf:
        yield emit()


# --------------------------------------------------------------------------- GeoJSON

@lru_cache(maxsize=64)
def _utm(epsg: int) -> Any:
    from pyproj import Transformer
    return Transformer.from_crs(4326, epsg, always_xy=True)


def geometry_metrics(geom: Any) -> dict[str, Any]:
    """Centroid lon/lat and, for polygons, area (m2) or, for lines, length (m) in the local UTM zone."""
    if geom is None or geom.is_empty:
        return {}
    c = geom.centroid
    lon, lat = float(c.x), float(c.y)
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        return {"centroid_xy": [round(lon, 3), round(lat, 3)]}  # projected coordinates, no metrics
    out: dict[str, Any] = {"centroid": [round(lon, 6), round(lat, 6)]}
    try:
        import shapely
        import numpy as np

        zone = min(60, max(1, int((lon + 180) // 6) + 1))
        tr = _utm((32600 if lat >= 0 else 32700) + zone)
        proj = shapely.transform(shapely.force_2d(geom), lambda a: np.column_stack(tr.transform(a[:, 0], a[:, 1])))
        gt = geom.geom_type
        if "Polygon" in gt or (gt == "GeometryCollection" and proj.area > 0):
            out["area_m2"] = round(float(proj.area), 2)
        elif "Line" in gt or gt == "GeometryCollection":
            out["length_m"] = round(float(proj.length), 2)
    except Exception as e:
        log.debug("metrics failed: %s", e)
    return out


def _feature_id(feat: dict[str, Any], index: int) -> Any:
    if feat.get("id") not in (None, ""):
        return feat["id"]
    props = feat.get("properties") or {}
    for k in _ID_KEYS:
        if props.get(k) not in (None, ""):
            return props[k]
    return index


def _raw_features(path: Path) -> Iterator[dict[str, Any]]:
    """Stream raw GeoJSON feature dicts from a FeatureCollection, a Feature or a bare geometry."""
    kind = _sniff_json(path)
    with _open_bin(path) as f:
        if kind == "featurecollection":
            yield from _ij_items(f, "features.item")
        elif kind == "feature":
            yield from _ij_items(f, "")
        elif kind == "geometry":
            for g in _ij_items(f, ""):
                yield {"type": "Feature", "properties": {}, "geometry": g}
        else:
            raise ValueError("not a GeoJSON file")


def _to_shape(geometry: Any) -> Any:
    if not geometry:
        return None
    from shapely.geometry import shape
    try:
        return shape(geometry)
    except Exception as e:
        log.warning("bad geometry skipped: %s", e)
        return None


def _feature_record(feat: dict[str, Any], index: int) -> dict[str, Any]:
    fid = _feature_id(feat, index)
    return {"id": fid, "properties": feat.get("properties") or {}, "geometry": _to_shape(feat.get("geometry")),
            "locator": f"feature {fid}", "index": index}


def load_features(path: Path) -> list[dict[str, Any]]:
    """All features of a GeoJSON file: id, properties, geometry (shapely or None), locator."""
    return [_feature_record(f, i) for i, f in enumerate(_raw_features(Path(path)))]


def _feature_chunk(rec: dict[str, Any], sid: str) -> Chunk:
    props = rec["properties"] if isinstance(rec["properties"], dict) else {}
    parts = [f"Feature {rec['id']}"]
    parts += [f"{k}: {_fmt(v)}" for k, v in props.items() if _has(v) and _fmt(v)]
    geom = rec["geometry"]
    meta: dict[str, Any] = {"index": rec["index"], "id": rec["id"]}
    if geom is not None:
        parts.append(f"geometry: {geom.geom_type}")
        m = geometry_metrics(geom)
        meta.update(geom_type=geom.geom_type, **m)
        if "centroid" in m:
            parts.append(f"centroid lon/lat: {m['centroid'][0]}, {m['centroid'][1]}")
        if "area_m2" in m:
            parts.append(f"area_m2: {m['area_m2']}")
        if "length_m" in m:
            parts.append(f"length_m: {m['length_m']}")
    text = " | ".join(parts)
    return _mk(sid, rec["locator"], text[:4000], "feature", **meta)


def _geojson_chunks(path: Path, sid: str, rel: str) -> Iterator[Chunk]:
    for i, feat in enumerate(_raw_features(path)):
        try:
            yield _feature_chunk(_feature_record(feat, i), sid)
        except Exception as e:
            log.warning("%s feature %d skipped: %s", rel, i, e)


# --------------------------------------------------------------------------- CityJSON

class _Limited:
    """File wrapper that stops after `limit` bytes (used to read a header cheaply)."""

    def __init__(self, f: Any, limit: int) -> None:
        self.f, self.left = f, limit

    def read(self, n: int = -1) -> bytes:
        n = self.left if n < 0 else min(n, self.left)
        data = self.f.read(n)
        self.left -= len(data)
        return data


def _cityjson_header(path: Path, limit: int = 64 * 1024 * 1024) -> dict[str, Any]:
    """Read version, transform and metadata when they sit in the first `limit` bytes."""
    from ijson.common import ObjectBuilder

    keys = ("version", "transform", "metadata")
    out: dict[str, Any] = {}
    builder: Any = None
    target = ""
    try:
        with _open_bin(path) as f:
            for prefix, event, value in _ijson().parse(_Limited(f, limit)):
                if builder is not None:
                    builder.event(event, value)
                    if prefix == target and event in ("end_map", "end_array"):
                        out[target], builder = builder.value, None
                elif prefix in keys:
                    if event in ("start_map", "start_array"):
                        target, builder = prefix, ObjectBuilder()
                        builder.event(event, value)
                    elif event not in ("map_key",):
                        out[prefix] = value
                if len(out) == len(keys):
                    break
    except Exception:  # truncated stream or odd file: the header is optional
        pass
    return out


def _iter_city_objects(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield (object id, CityObject dict) from CityJSON, CityJSONSeq or a CityJSONFeature file."""
    if path.suffix.lower() in _JSONL_EXT:
        for _, rec in _jsonl_records(path):
            if rec.get("type") in ("CityJSON", "CityJSONFeature"):
                yield from ((str(k), v) for k, v in (rec.get("CityObjects") or {}).items())
        return
    kind = _sniff_json(path)
    ij = _ijson()
    with _open_bin(path) as f:
        if kind == "cityjson":
            try:
                yield from ij.kvitems(f, "CityObjects", use_float=True)
            except TypeError:
                f.seek(0)
                yield from ij.kvitems(f, "CityObjects")
        elif kind == "cityjson_feature":
            for rec in _ij_items(f, ""):
                yield from ((str(k), v) for k, v in (rec.get("CityObjects") or {}).items())
        else:
            raise ValueError("not a CityJSON file")


def _city_attrs(obj: dict[str, Any]) -> dict[str, Any]:
    attrs = obj.get("attributes")
    return attrs if isinstance(attrs, dict) else {}


def _city_chunk(oid: str, obj: dict[str, Any], sid: str, crs: str | None = None) -> Chunk:
    otype = obj.get("type", "")
    parts = [f"CityObject {oid}", f"type: {otype}"]
    parts += [f"{k}: {_fmt(v)}" for k, v in _city_attrs(obj).items() if _has(v) and _fmt(v)]
    for key in ("parents", "children"):
        if obj.get(key):
            parts.append(f"{key}: {', '.join(map(str, obj[key]))}")
    lods = sorted({str(g.get("lod")) for g in obj.get("geometry") or [] if isinstance(g, dict) and g.get("lod") is not None})
    if lods:
        parts.append("lod: " + ", ".join(lods))
    meta: dict[str, Any] = {"id": oid, "object_type": otype}
    if crs:
        meta["crs"] = crs
    return _mk(sid, f"CityObject {oid}", " | ".join(parts), "feature", **meta)


def _header_chunk(header: dict[str, Any], sid: str) -> Chunk | None:
    md = header.get("metadata")
    if not isinstance(md, dict) or not md:
        return None
    text = "CityJSON metadata | " + " | ".join(f"{k}: {_fmt(v)}" for k, v in md.items() if _fmt(v))
    return _mk(sid, "metadata", text[:4000], "meta", version=header.get("version"))


def _crs(header: dict[str, Any]) -> str | None:
    md = header.get("metadata")
    ref = md.get("referenceSystem") if isinstance(md, dict) else None
    return str(ref) if ref else None


def _cityjson_chunks(path: Path, sid: str, rel: str) -> Iterator[Chunk]:
    if path.suffix.lower() in _JSONL_EXT:
        yield from _jsonl_chunks(path, sid, rel)
        return
    header = _cityjson_header(path)
    hc = _header_chunk(header, sid)
    if hc:
        yield hc
    crs = _crs(header)
    for oid, obj in _iter_city_objects(path):
        if isinstance(obj, dict):
            yield _city_chunk(oid, obj, sid, crs)


def cityjson_attribute_table(path: Path) -> "pd.DataFrame":
    """One row per CityObject: id, type, all attributes, plus `__locator__`. Geometry is skipped."""
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for oid, obj in _iter_city_objects(Path(path)):
        if not isinstance(obj, dict):
            continue
        row: dict[str, Any] = {"id": oid, "type": obj.get("type")}
        for k, v in _city_attrs(obj).items():
            row[k + "_attr" if k in ("id", "type", LOCATOR_COL) else k] = v
        row[LOCATOR_COL] = f"CityObject {oid}"
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- JSON lines

_JSONL_EXT = {".jsonl", ".ndjson", ".jsonseq", ".cjseq", ".geojsonl"}


def _jsonl_records(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Stream (line number, dict) from a JSON-lines file; bad lines are skipped with a warning."""
    bad = 0
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for n, line in enumerate(f, 1):
            line = line.strip().lstrip("\x1e")  # \x1e: record separator of RFC 8142 sequences
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                bad += 1
                if bad <= 5:
                    log.warning("%s line %d: invalid JSON skipped", path.name, n)
                continue
            if isinstance(rec, dict):
                yield n, rec
            else:
                yield n, {"value": rec}
    if bad > 5:
        log.warning("%s: %d invalid JSON lines skipped in total", path.name, bad)


def _jsonl_chunks(path: Path, sid: str, rel: str) -> Iterator[Chunk]:
    crs: str | None = None
    for n, rec in _jsonl_records(path):
        t = rec.get("type")
        if t == "CityJSON":
            hc = _header_chunk(rec, sid)
            if hc:
                yield hc
            crs = _crs(rec)
            for oid, obj in (rec.get("CityObjects") or {}).items():
                yield _city_chunk(str(oid), obj, sid, crs)
        elif t == "CityJSONFeature":
            for oid, obj in (rec.get("CityObjects") or {}).items():
                if isinstance(obj, dict):
                    yield _city_chunk(str(oid), obj, sid, crs)
        elif t == "Feature":
            yield _feature_chunk(_feature_record(rec, n - 1), sid)
        else:
            for c in _json_chunks_generic(rec, sid, "$", "text", line=n):
                c.locator = f"line {n}, {c.locator}"
                yield c


def _json_chunks(path: Path, sid: str, rel: str) -> Iterator[Chunk]:
    kind = _sniff_json(path)
    if kind in ("featurecollection", "feature", "geometry"):
        yield from _geojson_chunks(path, sid, rel)
    elif kind in ("cityjson", "cityjson_feature"):
        yield from _cityjson_chunks(path, sid, rel)
    else:
        with path.open("r", encoding="utf-8-sig", errors="replace") as f:
            data = json.load(f)
        yield from _json_chunks_generic(data, sid)


# --------------------------------------------------------------------------- plain text, html, docx, images

class _HtmlText(HTMLParser):
    _BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section", "article", "ul", "ol"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in ("script", "style"):
            self.skip += 1
        elif tag in self._BLOCK:
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self.skip = max(0, self.skip - 1)
        elif tag in self._BLOCK:
            self.out.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.out.append(data)


def _text_chunks(path: Path, sid: str, rel: str) -> Iterator[Chunk]:
    text = _read_text(path)
    if path.suffix.lower() in (".html", ".htm"):
        p = _HtmlText()
        p.feed(text)
        text = "".join(p.out)
    for a, b, w in _pack(enumerate(text.splitlines(), 1)):
        yield _mk(sid, f"lines {a}-{b}", w, "text", start=a, end=b)


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_paragraphs(path: Path) -> Iterator[str]:
    with zipfile.ZipFile(path) as zf:
        with zf.open("word/document.xml") as f:
            root = ET.parse(f).getroot()
    for p in root.iter(f"{_W}p"):
        pieces = []
        for el in p.iter():
            if el.tag == f"{_W}t" and el.text:
                pieces.append(el.text)
            elif el.tag == f"{_W}tab":
                pieces.append(" ")
            elif el.tag in (f"{_W}br", f"{_W}cr"):
                pieces.append(" ")
        yield "".join(pieces)


def _docx_chunks(path: Path, sid: str, rel: str) -> Iterator[Chunk]:
    paras = [t for t in (_norm(p) for p in _docx_paragraphs(path)) if t]  # numbered over non-empty paragraphs
    for a, b, w in _pack(enumerate(paras, 1)):
        yield _mk(sid, f"para {a}-{b}", w, "text", start=a, end=b)


def _image_chunks(path: Path, sid: str, rel: str) -> Iterator[Chunk]:
    yield _mk(sid, "image", "", "ocr_needed", image=True)


# --------------------------------------------------------------------------- zip

ZIP_MAX_BYTES = 64 * 1024**3   # expanded-size cap for one archive
FREE_SPACE_MARGIN = 1024**3    # always leave this much free on the destination disk


def _free_bytes(path: Path) -> int:
    """Free disk space at `path` (or its nearest existing parent)."""
    p = Path(path).resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


_BAD_NAME_CHARS = re.compile(r'[<>:"|?*\x00-\x1f]')
ZIP_PATH_LIMIT = 240   # Windows MAX_PATH is 260; leave room for what ingest appends


def _safe_component(part: str) -> str:
    """One path component with the characters Windows cannot store replaced by '_'."""
    return _BAD_NAME_CHARS.sub("_", part)


def _shorten_component(part: str, keep: int, is_file: bool) -> str:
    """Cut a component to about `keep` characters. The start (the SRC_ id) and the extension stay."""
    if len(part) <= keep:
        return part
    stem, dot, ext = part.rpartition(".") if is_file and "." in part[1:] else (part, "", "")
    ext = (dot + ext)[:12]
    return stem[:max(keep - len(ext), 20)] + ext


def _plan_zip_member(base: Path, parts: list[str], is_dir: bool, taken: set[str]) -> Path | None:
    """Target path for one member (sanitised and shortened when needed), None if it cannot fit."""
    parts = [_safe_component(p) for p in parts]
    parts = [_shorten_component(p, 120, i == len(parts) - 1 and not is_dir) for i, p in enumerate(parts)]
    if sys.platform == "win32":
        for keep in (80, 40, 24):
            if len(str(base)) + 1 + len("/".join(parts)) <= ZIP_PATH_LIMIT:
                break
            parts = [_shorten_component(p, keep, i == len(parts) - 1 and not is_dir) for i, p in enumerate(parts)]
        if len(str(base)) + 1 + len("/".join(parts)) > ZIP_PATH_LIMIT:
            return None
    target = base.joinpath(*parts)
    if not is_dir:
        n = 1
        while str(target).lower() in taken:   # two members that sanitise to the same name
            n += 1
            stem, dot, ext = parts[-1].rpartition(".")
            alt = f"{stem}_{n}.{ext}" if dot and stem else f"{parts[-1]}_{n}"
            target = base.joinpath(*parts[:-1], alt)
        taken.add(str(target).lower())
    return target


def extract_zip_safely(zip_path: Path, dest: Path, max_bytes: int = ZIP_MAX_BYTES) -> list[Path]:
    """Extract a zip into `dest`. One bad member never aborts the archive.

    A member is skipped with a warning when its path escapes `dest` (absolute path, '..': zip-slip).
    Characters Windows cannot store (':' '?' '*' ...) are replaced by '_' and over-long paths are
    shortened, keeping the SRC_ prefix and the extension so the source id survives. A member that
    fails to extract (corrupt data, encrypted, a name clash) is skipped with a warning too.
    Refuses the whole archive up front only when the expanded size exceeds `max_bytes` or the free
    disk space on the destination minus 1 GB.
    """
    dest = Path(dest)
    free = _free_bytes(dest)
    dest.mkdir(parents=True, exist_ok=True)
    base = dest.resolve()
    plan: list[tuple[zipfile.ZipInfo, Path]] = []
    total = 0
    taken: set[str] = set()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if name.startswith("__MACOSX/"):
                continue
            parts = [p for p in name.split("/") if p not in ("", ".")]
            if name.startswith("/") or ".." in parts or re.match(r"^[A-Za-z]:[/\\]", name) or not parts:
                if parts:
                    log.warning("%s: skipped unsafe member %r", Path(zip_path).name, info.filename)
                continue
            target = _plan_zip_member(base, parts, info.is_dir(), taken)
            if target is None or (target != base and base not in target.resolve().parents):
                log.warning("%s: skipped member %r (path cannot be created here)", Path(zip_path).name, info.filename)
                continue
            if target.name != parts[-1]:
                log.warning("%s: member %r extracted as %r", Path(zip_path).name, info.filename, target.name)
            total += info.file_size
            plan.append((info, target))
        if total > max_bytes:
            raise ValueError(f"zip expands to {total} bytes, over the {max_bytes} limit")
        if total > free - FREE_SPACE_MARGIN:
            raise OSError(f"not enough disk space to extract {Path(zip_path).name}: needs {total} bytes, "
                          f"{max(free - FREE_SPACE_MARGIN, 0)} usable (free {free} minus 1 GB margin) at {dest}")
        out: list[Path] = []
        failed = 0
        for info, target in plan:
            try:
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                out.append(target)
            except Exception as e:   # one bad member must not cost the other sources
                if isinstance(e, OSError) and e.errno in (errno.ENOSPC, errno.EACCES, errno.EROFS):
                    raise   # the destination itself is broken: every later member would fail too
                failed += 1
                log.warning("%s: skipped member %r: %s: %s", Path(zip_path).name, info.filename, type(e).__name__, e)
                try:
                    target.unlink(missing_ok=True)
                except OSError:
                    pass
        if failed and not out:
            raise ValueError(f"{Path(zip_path).name}: none of its {failed} files could be extracted")
    return out


def _zip_chunks(path: Path, sid: str, rel: str) -> Iterator[Chunk]:
    if rel.lower().count(".zip/") >= 2:
        log.warning("%s: nested zip depth limit reached, skipped", rel)
        return
    with tempfile.TemporaryDirectory(prefix="cityqa_zip_") as tmp:
        root = Path(tmp)
        for inner in sorted(extract_zip_safely(path, root)):
            if _handler_for(inner) is None:
                continue
            inner_rel = inner.relative_to(root).as_posix()
            inner_sid = _resolve_source_id(inner, root, None, default=sid)
            caps = _capped_list()
            mark = len(caps)
            try:
                for c in iter_chunks(inner, root, inner_sid):
                    c.file = f"{rel}/{c.file}"
                    yield c
                caps[mark:] = [f"{rel}/{x}" for x in caps[mark:]]
            except Exception as e:  # one bad member must not stop the archive
                log.warning("%s/%s: %s: %s", rel, inner_rel, type(e).__name__, e)


# --------------------------------------------------------------------------- dispatch

_Handler = Callable[[Path, str, str], Iterator[Chunk]]

_HANDLERS: dict[str, _Handler] = {
    ".pdf": _pdf_chunks,
    ".xlsx": _table_chunks, ".xlsm": _table_chunks, ".xls": _table_chunks, ".ods": _table_chunks,
    ".gpkg": _table_chunks,
    ".csv": _table_chunks, ".tsv": _table_chunks,
    ".geojson": _geojson_chunks, ".json": _json_chunks,
    ".jsonl": _jsonl_chunks, ".ndjson": _jsonl_chunks, ".jsonseq": _jsonl_chunks,
    ".cjseq": _jsonl_chunks, ".geojsonl": _jsonl_chunks,
    ".txt": _text_chunks, ".md": _text_chunks, ".markdown": _text_chunks, ".html": _text_chunks,
    ".htm": _text_chunks, ".rst": _text_chunks, ".log": _text_chunks,
    ".docx": _docx_chunks,
    ".png": _image_chunks, ".jpg": _image_chunks, ".jpeg": _image_chunks, ".tif": _image_chunks,
    ".tiff": _image_chunks, ".bmp": _image_chunks, ".gif": _image_chunks, ".webp": _image_chunks,
    ".zip": _zip_chunks,
}


def _handler_for(path: Path) -> _Handler | None:
    return _HANDLERS.get(path.suffix.lower())


def _resolve_source_id(path: Path, root: Path, override: str | None, default: str | None = None) -> str:
    """Override, else SRC_ id in the file name, else in a parent folder name, else default/stem."""
    if override:
        return override
    sid = source_id_from_filename(path.name)
    if sid:
        return sid
    try:
        parents = path.relative_to(root).parent.parts
    except ValueError:
        parents = path.parent.parts[-3:]
    for part in reversed(parents):
        sid = source_id_from_filename(part)
        if sid:
            return sid
    return default or path.stem


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


_CAPS = threading.local()   # files that hit the chunk cap (per thread), read by ingest_dir


def _capped_list() -> list[str]:
    if not hasattr(_CAPS, "files"):
        _CAPS.files = []
    return _CAPS.files


def iter_chunks(path: Path, root: Path, source_id: str | None = None) -> Iterator[Chunk]:
    """Yield the chunks of one file. Raises on an unreadable file; caps at MAX_CHUNKS_PER_FILE.

    The cap counts per file; a zip archive is not capped as a whole, each member is.
    """
    path, root = Path(path), Path(root)
    handler = _handler_for(path)
    if handler is None:
        log.warning("%s: unsupported file type", path.name)
        return
    sid = _resolve_source_id(path, root, source_id)
    rel = _rel(path, root)
    n = 0
    is_zip = handler is _zip_chunks
    for c in handler(path, sid, rel):
        if n >= MAX_CHUNKS_PER_FILE and not is_zip:
            log.warning("%s: hit the %d chunk cap, the rest of the file is ignored", rel, MAX_CHUNKS_PER_FILE)
            _capped_list().append(rel)
            return
        if not c.file:
            c.file = rel
        n += 1
        yield c
    if n >= MAX_CHUNKS_PER_FILE and not is_zip:   # a reader that capped itself (tables) fills the quota exactly
        _capped_list().append(rel)


# --------------------------------------------------------------------------- directory ingest

_JUNK = {".ds_store", "thumbs.db", "desktop.ini", ".done"}


def _load_manifest(manifest_csv: Path) -> dict[str, str]:
    """Map file name / relative path / stem (lower case) to a source id."""
    rows = [r for _, r in _csv_rows(Path(manifest_csv)) if any(c.strip() for c in r)]
    if not rows:
        return {}
    head = [c.strip().lower() for c in rows[0]]
    id_cols = [i for i, h in enumerate(head) if "source" in h and "id" in h]
    file_cols = [i for i, h in enumerate(head) if "file" in h] or [i for i, h in enumerate(head) if "path" in h or "name" in h]
    if not id_cols or not file_cols:
        log.warning("manifest %s: no source id / file columns found in %s", manifest_csv, head)
        return {}
    ic, fc = id_cols[0], file_cols[0]
    mapping: dict[str, str] = {}
    for r in rows[1:]:
        if len(r) <= max(ic, fc) or not r[ic].strip() or not r[fc].strip():
            continue
        f, sid = r[fc].strip().replace("\\", "/").lower(), r[ic].strip()
        mapping[f] = sid
        mapping.setdefault(f.rsplit("/", 1)[-1], sid)
        mapping.setdefault(f.rsplit("/", 1)[-1].rsplit(".", 1)[0], sid)
    return mapping


def load_manifest(manifest_csv: Path | None) -> dict[str, str]:
    """Public wrapper: file name / path / stem (lower case) -> source id; empty when absent."""
    try:
        return _load_manifest(Path(manifest_csv)) if manifest_csv and Path(manifest_csv).exists() else {}
    except Exception as e:  # a broken manifest must not stop a run
        log.warning("manifest %s unreadable: %s", manifest_csv, e)
        return {}


def source_id_for_file(path: Path, root: Path, mapping: dict[str, str] | None = None) -> str | None:
    """Source id of a file exactly as ingest_dir resolves it: manifest, SRC_ in the name,
    SRC_ in a parent folder. None when nothing identifies it."""
    path, root = Path(path), Path(root)
    mapping = mapping or {}
    rel = _rel(path, root).lower()
    sid = mapping.get(rel) or mapping.get(path.name.lower()) or mapping.get(path.stem.lower())
    if sid:
        return sid
    got = _resolve_source_id(path, root, None, default="\0")
    return None if got == "\0" else got


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if len(self.messages) < 500:
            self.messages.append(record.getMessage())


def ingest_dir(root: Path, out_jsonl: Path, manifest_csv: Path | None = None) -> dict[str, Any]:
    """Walk `root`, write every chunk as a JSON line to `out_jsonl`, never stopping on a bad file.

    Returns {"files", "chunks", "chunks_by_kind", "errors", "skipped", "capped", "warnings"}.
    """
    reset_ocr_budget()
    root, out_jsonl = Path(root).resolve(), Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    mapping = _load_manifest(Path(manifest_csv)) if manifest_csv else {}
    skip_paths = {out_jsonl.resolve()} | ({Path(manifest_csv).resolve()} if manifest_csv else set())
    stats: dict[str, Any] = {"files": 0, "chunks": 0, "chunks_by_kind": {}, "errors": [], "skipped": [], "capped": []}
    kinds: Counter[str] = Counter()
    collector = _Collect()
    log.addHandler(collector)
    try:
        with out_jsonl.open("w", encoding="utf-8", newline="\n") as out:
            for p in sorted(x for x in root.rglob("*") if x.is_file()):
                rel = p.relative_to(root).as_posix()
                if p.resolve() in skip_paths or p.name.lower() in _JUNK:
                    continue
                if _handler_for(p) is None:
                    stats["skipped"].append(rel)
                    continue
                sid = mapping.get(rel.lower()) or mapping.get(p.name.lower()) or mapping.get(p.stem.lower())
                stats["files"] += 1
                n = 0
                caps = _capped_list()
                caps.clear()
                try:
                    for c in iter_chunks(p, root, sid):
                        out.write(json.dumps(c.to_dict(), ensure_ascii=False, default=str) + "\n")
                        kinds[c.kind] += 1
                        n += 1
                except Exception as e:
                    log.warning("%s: failed: %s: %s", rel, type(e).__name__, e)
                    stats["errors"].append({"file": rel, "error": f"{type(e).__name__}: {e}"})
                stats["capped"].extend(caps)
                caps.clear()
                stats["chunks"] += n
    finally:
        log.removeHandler(collector)
    stats["chunks_by_kind"] = dict(kinds)
    stats["warnings"] = collector.messages
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cityqa.ingest", description="Chunk all source files under a folder.")
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path, help="output .jsonl")
    ap.add_argument("--manifest", type=Path, default=None, help="CSV mapping file names to source ids")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    stats = ingest_dir(args.root, args.out, args.manifest)
    print(json.dumps({k: v for k, v in stats.items() if k != "warnings"}, indent=2, ensure_ascii=False))
    print(f"{len(stats['errors'])} file errors, {len(stats['warnings'])} warnings", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
