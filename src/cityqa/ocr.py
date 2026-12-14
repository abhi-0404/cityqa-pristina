"""OCR for scanned PDF pages with the Tesseract binary (staff-approved, non-generative).

No Python dependency: the page is rendered with pypdfium2 at 300 dpi and passed to
`tesseract` on the command line. Languages are whatever subset of
eng/sqi/ukr/mkd/srp/rus is installed. When tesseract is missing, enable() returns
False and scanned pages stay `ocr_needed` (abstentions can cite them).

Ubuntu: apt-get install tesseract-ocr tesseract-ocr-sqi tesseract-ocr-ukr tesseract-ocr-mkd tesseract-ocr-srp
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

WANTED = ["eng", "sqi", "ukr", "mkd", "srp", "rus"]


@lru_cache(maxsize=1)
def tesseract_cmd() -> str | None:
    cmd = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
    if not cmd:
        for p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
            if Path(p).exists():
                return p
    return cmd


@lru_cache(maxsize=1)
def languages() -> str:
    cmd = tesseract_cmd()
    if not cmd:
        return ""
    try:
        out = subprocess.run([cmd, "--list-langs"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    have = {l.strip() for l in out.splitlines()[1:]}
    return "+".join(l for l in WANTED if l in have) or "eng"


def ocr_pdf_page(path: Path, page_no: int, dpi: int = 300, timeout: int = 120) -> str | None:
    cmd = tesseract_cmd()
    if not cmd:
        return None
    import pypdfium2 as pdfium
    with tempfile.TemporaryDirectory() as td:
        img = Path(td) / "page.png"
        try:
            doc = pdfium.PdfDocument(str(path))
        except pdfium.PdfiumError:
            return None
        try:
            page = doc[page_no - 1]
            try:
                page.render(scale=dpi / 72).to_pil().save(img, format="PNG")
            finally:
                page.close()
        except Exception:
            return None
        finally:
            doc.close()
        try:
            r = subprocess.run([cmd, str(img), "stdout", "-l", languages() or "eng", "--psm", "3"],
                               capture_output=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            return None
        text = r.stdout.decode("utf-8", errors="replace").strip()
        return text or None


def enable() -> bool:
    """Plug Tesseract into ingest's OCR hook. Returns True when OCR is active."""
    if not tesseract_cmd():
        return False
    from . import ingest
    ingest.ocr_page = ocr_pdf_page
    return True
