"""
test_page_number_provenance.py

Where does a chunk's page number come from?

The parser used to count headings and call the result a page number:
a three-page document with ten headings reported "page 11". That is a
heading count wearing a page label, and it had a second effect — the
count drove MAX_PAGES_PER_DOCUMENT, so a five-page DOCX with 10 001
headings was refused as a 10 001-page document.

The contract this file locks in:

  - A format that carries its own page boundaries keeps them: PDF
    pages, DOCX page breaks, PPTX slides, EPUB chapters.
  - A format with no page concept has no page number at all: HTML,
    Markdown, XLSX, ODT, TXT, CSV, JSON. Its headings are numbered
    into `section_index` instead, so the structure is still citable.
"""
from __future__ import annotations

import io
from pathlib import Path

import pytest

from trovell.universal_parser import UniversalParser

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
ODT_MIME = "application/vnd.oasis.opendocument.text"

PARSING_FIXTURES = Path(__file__).parent / "parsing_fixtures"
BENCH_FIXTURES = Path(__file__).parent / "benchmarks" / "fixtures"


# -- builders ---------------------------------------------------------------

def _html() -> bytes:
    return b"""<html><body>
<h1>Alpha Section</h1><p>Alpha body text.</p>
<h2>Alpha Subsection</h2><p>More alpha text.</p>
<h1>Beta Section</h1><p>Beta body text.</p>
</body></html>"""


def _markdown() -> bytes:
    return b"""# Alpha Section

Alpha body text.

## Alpha Subsection

More alpha text.

# Beta Section

Beta body text.
"""


def _docx(paragraphs: int = 1) -> bytes:
    import docx

    doc = docx.Document()
    for i in range(paragraphs):
        doc.add_heading(f"Section {i}", level=1)
        doc.add_paragraph(f"Body text for section {i}.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _xlsx() -> bytes:
    import openpyxl

    wb = openpyxl.Workbook()
    wb.active.title = "Sheet One"
    wb.active.append(["name", "value"])
    wb.active.append(["alpha", "1"])
    second = wb.create_sheet("Sheet Two")
    second.append(["name", "value"])
    second.append(["beta", "2"])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _odt() -> bytes:
    from odf.opendocument import OpenDocumentText
    from odf.text import H, P

    odt = OpenDocumentText()
    odt.text.addElement(H(outlinelevel=1, text="Alpha Section"))
    odt.text.addElement(P(text="Alpha body text."))
    odt.text.addElement(H(outlinelevel=2, text="Alpha Subsection"))
    odt.text.addElement(P(text="More alpha text."))
    odt.text.addElement(H(outlinelevel=1, text="Beta Section"))
    odt.text.addElement(P(text="Beta body text."))
    buf = io.BytesIO()
    odt.save(buf)
    return buf.getvalue()


def _pptx() -> bytes:
    from pptx import Presentation

    prs = Presentation()
    for title, body in [("Alpha Section", "Alpha body text."),
                         ("Beta Section", "Beta body text.")]:
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = body
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _pdf() -> bytes:
    """A two-page PDF, built by hand so the test needs no extra library.

    Two pages, each with a heading and four lines of body text — the
    parser treats a page with almost no text as a scanned page, and a
    scanned page with no OCR adapter is skipped.
    """
    body = [
        "This paragraph describes the quarterly results in detail.",
        "Revenue grew across every region of the business this year.",
        "Operating costs stayed flat while the team shipped new work.",
        "The outlook for next year remains broadly unchanged.",
    ]
    pages = [
        [(18, "Alpha Section")] + [(11, t) for t in body],
        [(18, "Beta Section")] + [(11, t) for t in body],
    ]
    n = len(pages)
    kids, objs = [], []
    font_id = 3 + 2 * n
    for i in range(n):
        kids.append(f"{3 + 2 * i + 1} 0 R")
    objs.append((1, "<< /Type /Catalog /Pages 2 0 R >>"))
    objs.append((2, f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {n} >>"))
    for i, lines in enumerate(pages):
        content_id = 3 + 2 * i
        parts, y = ["BT"], 720
        for size, text in lines:
            parts.append(f"/F1 {size} Tf 72 {y} Td ({text}) Tj")
            y -= size + 6
        parts.append("ET")
        stream = "\n".join(parts)
        objs.append((content_id, f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"))
        objs.append((content_id + 1, (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>")))
    objs.append((font_id, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"))

    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for num, body_text in sorted(objs):
        offsets[num] = len(out)
        out += f"{num} 0 obj\n{body_text}\nendobj\n".encode()
    xref = len(out)
    maxnum = max(offsets)
    out += f"xref\n0 {maxnum + 1}\n".encode() + b"0000000000 65535 f \n"
    for num in range(1, maxnum + 1):
        out += f"{offsets[num]:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {maxnum + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    return bytes(out)


# -- formats with no pages --------------------------------------------------

def test_html_has_no_page_numbers_but_has_sections():
    elements = UniversalParser().parse(_html(), "doc.html", "text/html")

    assert elements
    assert all(e.page is None for e in elements), (
        f"HTML has no pages, got pages {[e.page for e in elements]}"
    )
    # The headings still number the document's sections.
    assert [e.section_index for e in elements] == [1, 1, 2, 2, 3, 3]


def test_markdown_has_no_page_numbers_but_has_sections():
    elements = UniversalParser().parse(_markdown(), "doc.md", "text/markdown")

    assert elements
    assert all(e.page is None for e in elements), (
        f"Markdown has no pages, got pages {[e.page for e in elements]}"
    )
    assert [e.section_index for e in elements] == [1, 1, 2, 2, 3, 3]


def test_xlsx_sheets_become_sections_not_pages():
    elements = UniversalParser().parse(_xlsx(), "doc.xlsx", XLSX_MIME)

    assert elements
    assert all(e.page is None for e in elements), (
        f"a spreadsheet has no pages, got pages {[e.page for e in elements]}"
    )
    # One section per sheet — the sheet name is the level-1 heading.
    assert [e.section_index for e in elements] == [1, 1, 2, 2]


def test_odt_has_no_page_numbers_but_has_sections():
    elements = UniversalParser().parse(_odt(), "doc.odt", ODT_MIME)

    assert elements
    assert all(e.page is None for e in elements), (
        f"ODT has no pages, got pages {[e.page for e in elements]}"
    )
    assert [e.section_index for e in elements] == [1, 1, 2, 2, 3, 3]


@pytest.mark.parametrize("fixture,mime", [
    ("24_txt/source.txt", "text/plain"),
    ("21_csv/source.csv", "text/csv"),
    ("22_json/source.json", "application/json"),
])
def test_plain_text_formats_have_no_page_numbers(fixture, mime):
    path = PARSING_FIXTURES / fixture
    if not path.exists():
        pytest.skip(f"{fixture} not present")
    elements = UniversalParser().parse(path.read_bytes(), path.name, mime)

    assert elements
    assert all(e.page is None for e in elements), (
        f"{fixture} has no pages, got pages {[e.page for e in elements]}"
    )


# -- formats that keep their own page boundaries ----------------------------

def test_pdf_pages_are_the_real_pages():
    elements = UniversalParser().parse(_pdf(), "doc.pdf", "application/pdf")

    assert elements
    assert {e.page for e in elements} == {1, 2}, (
        f"a two-page PDF has pages 1 and 2, got {sorted({e.page for e in elements})}"
    )


def test_pptx_slides_are_the_real_pages():
    elements = UniversalParser().parse(_pptx(), "doc.pptx", PPTX_MIME)

    assert elements
    assert {e.page for e in elements} == {1, 2}, (
        f"a two-slide deck has pages 1 and 2, got {sorted({e.page for e in elements})}"
    )


def test_epub_chapters_are_the_real_pages():
    path = BENCH_FIXTURES / "08_gutenberg_epub" / "source.epub"
    if not path.exists():
        pytest.skip("08_gutenberg_epub fixture not present")
    elements = UniversalParser().parse(path.read_bytes(), "source.epub", "application/epub+zip")

    assert elements
    assert all(e.page is not None for e in elements), "EPUB chapters are page-like"
    assert min(e.page for e in elements) == 1


# -- what the chunker carries ----------------------------------------------

def test_chunks_of_a_page_less_document_carry_a_section_not_a_page():
    from trovell.smart_chunker import chunk_with_mode

    elements = UniversalParser().parse(_html(), "doc.html", "text/html")
    chunks = chunk_with_mode(elements, doc_id="d1", file_name="doc.html")

    assert chunks
    for c in chunks:
        assert c.source.page_number is None, (
            f"a chunk of an HTML document has no page, got {c.source.page_number}"
        )
        assert c.source.page_numbers == [], (
            f"a chunk of an HTML document spans no pages, got {c.source.page_numbers}"
        )
        assert c.source.section_index is not None, "a chunk still knows its section"


# -- the resource limit -----------------------------------------------------

def test_a_document_with_many_headings_is_not_a_many_page_document(monkeypatch):
    """The knock-on effect of the fabricated counter.

    A DOCX with 200 headings is one page, because that is the number
    of page breaks in the file. Before the fix the heading count
    drove MAX_PAGES_PER_DOCUMENT and the document was refused as a
    200-page document.
    """
    from trovell.pipeline import _check_document_size
    from trovell.smart_chunker import chunk_with_mode

    monkeypatch.setenv("MAX_PAGES_PER_DOCUMENT", "2")

    elements = UniversalParser().parse(_docx(paragraphs=200), "doc.docx", DOCX_MIME)
    assert len([e for e in elements if e.type == "heading"]) == 200
    assert {e.page for e in elements} == {1}, "no page break in the file, so one page"

    chunks = chunk_with_mode(elements, doc_id="d1", file_name="doc.docx")
    _check_document_size(elements, chunks)  # must not raise


def test_a_real_multi_page_document_is_still_refused(monkeypatch):
    """The page limit still bites where the pages are real."""
    from trovell.pipeline import _check_document_size
    from trovell.smart_chunker import chunk_with_mode

    monkeypatch.setenv("MAX_PAGES_PER_DOCUMENT", "1")

    elements = UniversalParser().parse(_pdf(), "doc.pdf", "application/pdf")
    chunks = chunk_with_mode(elements, doc_id="d1", file_name="doc.pdf")

    with pytest.raises(ValueError) as excinfo:
        _check_document_size(elements, chunks)
    assert "MAX_PAGES_PER_DOCUMENT" in str(excinfo.value)
