"""Ingest speed per PDF page with and without table finding (pdfplumber)."""
import sys, time, tempfile
from pathlib import Path
import stress_common  # noqa
from pdfgen import PdfBuilder
import cityqa.ingest as ing

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
tmp = Path(tempfile.mkdtemp(prefix="cq_pdf_"))
p = tmp / "SRC_perf01__big.pdf"
doc = PdfBuilder()
for i in range(N):
    pg = doc.new_page()
    y = 72
    for k in range(40):
        pg.insert_text((72, y), f"Page {i+1} line {k}: the municipality spent {1000+i*k} EUR on lighting in district {k}.", fontsize=9)
        y += 14
doc.save(p)
root = tmp
for flag in (True, False):
    ing.PDF_TABLES = flag
    t = time.time(); n = sum(1 for _ in ing.iter_chunks(p, root)); dt = time.time() - t
    print(f"PDF_TABLES={flag}: {N} pages, {n} chunks, {dt:.1f}s, {dt/N:.2f}s/page")
