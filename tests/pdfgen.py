"""Tiny PDF writer for test fixtures, built on pypdfium2's raw PDFium API (no extra dependency).

Replaces the PyMuPDF calls the fixtures used before (AGPL). Coordinates follow the old
convention: origin at the top-left corner of an A4 page (595 x 842 pt), y grows downwards.

    doc = PdfBuilder()
    page = doc.new_page()
    page.insert_text((72, 72), "Hello", fontsize=10)          # Helvetica
    page.insert_text((72, 90), "Привіт", fontname="cyr")      # TrueType added with doc.add_font
    page.draw_line((72, 100), (300, 100), width=0.8)
    page.draw_rect((72, 120, 192, 144), width=0.8)
    doc.save(path)
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as raw

PAGE_W, PAGE_H = 595.0, 842.0


class PdfBuilder:
    def __init__(self) -> None:
        self.doc = pdfium.PdfDocument.new()
        self._fonts: dict[str, object] = {}
        self._keep: list[object] = []   # font bytes must outlive the document
        self._pages: list[PageBuilder] = []

    def add_font(self, name: str, ttf_path: str | Path) -> None:
        """Embed a TrueType font (as a Type0 font with a ToUnicode map) under `name`."""
        data = Path(ttf_path).read_bytes()
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        self._keep.append(buf)
        font = raw.FPDFText_LoadFont(self.doc.raw, buf, len(data), raw.FPDF_FONT_TRUETYPE, True)
        if not font:
            raise RuntimeError(f"could not load font {ttf_path}")
        self._fonts[name] = font

    def _font(self, name: str):
        if name not in self._fonts:
            std = {"helv": "Helvetica", "hebo": "Helvetica-Bold"}.get(name, name)
            font = raw.FPDFText_LoadStandardFont(self.doc.raw, std.encode())
            if not font:
                raise RuntimeError(f"unknown font {name}")
            self._fonts[name] = font
        return self._fonts[name]

    def new_page(self) -> "PageBuilder":
        page = self.doc.new_page(PAGE_W, PAGE_H)
        pb = PageBuilder(self, page)
        self._pages.append(pb)
        return pb

    def save(self, path: str | Path) -> None:
        for pb in self._pages:
            pb.finish()
        self.doc.save(str(path))
        self.close()

    def close(self) -> None:
        for pb in self._pages:
            pb.page.close()
        self._pages = []
        self.doc.close()


class PageBuilder:
    def __init__(self, owner: PdfBuilder, page: pdfium.PdfPage) -> None:
        self.owner = owner
        self.page = page
        self._done = False

    def insert_text(self, point: tuple[float, float], text: str, fontsize: float = 11, fontname: str = "helv") -> None:
        x, y = point
        font = self.owner._font(fontname)
        obj = raw.FPDFPageObj_CreateTextObj(self.owner.doc.raw, font, float(fontsize))
        wide = (ctypes.c_ushort * (len(text.encode("utf-16-le")) // 2 + 1)).from_buffer_copy(
            text.encode("utf-16-le") + b"\x00\x00")
        raw.FPDFText_SetText(obj, ctypes.cast(wide, ctypes.POINTER(ctypes.c_ushort)))
        raw.FPDFPageObj_Transform(obj, 1, 0, 0, 1, float(x), PAGE_H - float(y))
        raw.FPDFPage_InsertObject(self.page.raw, obj)

    def _path(self, pts: list[tuple[float, float]], width: float, close: bool = False) -> None:
        x0, y0 = pts[0]
        obj = raw.FPDFPageObj_CreateNewPath(float(x0), PAGE_H - float(y0))
        for x, y in pts[1:]:
            raw.FPDFPath_LineTo(obj, float(x), PAGE_H - float(y))
        if close:
            raw.FPDFPath_Close(obj)
        raw.FPDFPageObj_SetStrokeColor(obj, 0, 0, 0, 255)
        raw.FPDFPageObj_SetStrokeWidth(obj, float(width))
        raw.FPDFPath_SetDrawMode(obj, 0, True)   # no fill, stroke
        raw.FPDFPage_InsertObject(self.page.raw, obj)

    def draw_line(self, p1: tuple[float, float], p2: tuple[float, float], width: float = 1.0) -> None:
        self._path([p1, p2], width)

    def draw_rect(self, rect: tuple[float, float, float, float], width: float = 1.0) -> None:
        x0, y0, x1, y1 = rect
        self._path([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], width, close=True)

    def finish(self) -> None:
        if not self._done:
            raw.FPDFPage_GenerateContent(self.page.raw)
            self._done = True


# --------------------------------------------------------------------------- encrypted sample

_PAD = bytes.fromhex("28BF4E5E4E758A4164004E56FFFA01082E2E00B6D0683E802F0CA9FE6453697A")


def _rc4(key: bytes, data: bytes) -> bytes:
    s = list(range(256))
    j = 0
    for i in range(256):
        j = (j + s[i] + key[i % len(key)]) % 256
        s[i], s[j] = s[j], s[i]
    out = bytearray()
    i = j = 0
    for b in data:
        i = (i + 1) % 256
        j = (j + s[i]) % 256
        s[i], s[j] = s[j], s[i]
        out.append(b ^ s[(s[i] + s[j]) % 256])
    return bytes(out)


def write_encrypted_pdf(path: str | Path, text: str, user_pw: str = "pw") -> None:
    """One-page PDF protected with a user password (standard handler, RC4 40-bit), for error-isolation tests."""
    import hashlib

    pw = (user_pw.encode("latin-1") + _PAD)[:32]
    owner_key = hashlib.md5(pw).digest()[:5]
    o = _rc4(owner_key, pw)
    p_flags = -4
    file_id = hashlib.md5(b"cityqa-test").digest()
    key = hashlib.md5(pw + o + p_flags.to_bytes(4, "little", signed=True) + file_id).digest()[:5]
    u = _rc4(key, _PAD)
    content = f"BT /F1 10 Tf 72 770 Td ({text}) Tj ET".encode("latin-1")
    ckey = hashlib.md5(key + (4).to_bytes(3, "little") + b"\x00\x00").digest()[:10]
    enc_content = _rc4(ckey, content)

    def hexs(b: bytes) -> str:
        return "<" + b.hex() + ">"

    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(enc_content) + enc_content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Filter /Standard /V 1 /R 2 /O {hexs(o)} /U {hexs(u)} /P {p_flags} >>".encode(),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Encrypt 6 0 R /ID [{hexs(file_id)} {hexs(file_id)}] >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    Path(path).write_bytes(bytes(out))
