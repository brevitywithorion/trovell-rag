"""
test_docx_page_derivation.py

Focused regression test for where a DOCX's page numbers come from
(UniversalParser.__init__, trovell/universal_parser.py).

Why this exists:
- A DOCX has two independent structural signals: the page breaks
  Word writes into the file (`<w:br w:type="page"/>`), and the
  headings that divide it into sections. Only the first is a page
  number. The second used to be written into `page` as well, so a
  five-page document with ten headings reported "page 11" — and a
  document with 10 001 headings was refused by MAX_PAGES_PER_DOCUMENT
  as a 10 001-page document.
- The heading count now goes into `section_index`, and
  `docx_page_by_heading` decides which headings count: Heading 1
  only (the opt-in) or Heading 1 + Heading 2 (the default).

Each test uses the 10_gov_docx fixture (the only DOCX in the 19-set)
and a few synthetic DOCX bodies built in the test itself, so we cover
both real-fixture behaviour and the unit-level boundary cases
(single H1, multiple H1s, no H1 at all).
"""
from __future__ import annotations

import io
from pathlib import Path

import docx
import pytest

from trovell.universal_parser import UniversalParser

FIXTURES = Path(__file__).parent / "benchmarks" / "fixtures" / "10_gov_docx"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def _read_fixture() -> tuple[bytes, str, str]:
    """The 10_gov_docx fixture.

    It is a real government document and is not part of this
    repository, so the tests that need it skip rather than fail.
    """
    src = FIXTURES / "source.docx"
    if not src.exists():
        pytest.skip("10_gov_docx fixture not present")
    return src.read_bytes(), "source.docx", DOCX_MIME


def _build_docx_with_headings(heading_levels: list[int], heading_texts: list[str], bodies: list[str]) -> bytes:
    """Build a minimal DOCX in-memory with the given heading/body pairs.

    Each `heading_levels[i]` and `heading_texts[i]` produces one heading
    paragraph; the corresponding `bodies[i]` is a non-heading paragraph
    emitted right after. Returns raw DOCX bytes."""
    doc = docx.Document()
    for level, text, body in zip(heading_levels, heading_texts, bodies):
        doc.add_heading(text, level=level)
        if body:
            doc.add_paragraph(body)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _build_docx_with_page_break() -> bytes:
    """A DOCX with one explicit page break between two sections.

    The break is the only page boundary in the file, so the content
    after it is on the document's second page."""
    from docx.enum.text import WD_BREAK

    doc = docx.Document()
    doc.add_heading("Section A", level=1)
    doc.add_paragraph("body A")
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    doc.add_heading("Section B", level=1)
    doc.add_paragraph("body B")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_docx_pages_come_from_page_breaks_not_headings():
    """The 10_gov_docx fixture has no explicit page break, so every
    element is on page 1 — whatever its heading says. Before the fix
    the headings pushed the last chunks out to "page 13"."""
    fb, fn, mime = _read_fixture()
    elements = UniversalParser().parse(fb, fn, mime)

    assert elements, "the fixture should parse into elements"
    assert {e.page for e in elements} == {1}, (
        f"a DOCX with no page break has one page, got pages {sorted({e.page for e in elements})}"
    )
    # The headings still divide the document — into sections.
    assert len({e.section_index for e in elements}) > 1, (
        "the fixture's headings should still produce more than one section"
    )


def test_a_docx_page_break_moves_the_content_onto_the_next_page():
    """The page number is the number of page breaks before the element."""
    elements = UniversalParser().parse(_build_docx_with_page_break(), "doc.docx", DOCX_MIME)

    pages = [e.page for e in elements]
    assert pages == [1, 1, 2, 2], f"expected [1,1,2,2] around the page break, got {pages}"


def test_opt_in_aligns_dense_corpus_to_heading1_sections():
    """Under `docx_page_by_heading=True`, the 10_gov_docx fixture's
    Research Team, Timeline, and Budget table chunks land in the
    sections the ground truth expects (7, 8, 9)."""
    from trovell.smart_chunker import chunk_with_mode

    fb, fn, mime = _read_fixture()
    parser = UniversalParser(docx_page_by_heading=True)
    elements = parser.parse(fb, fn, mime)
    chunks = chunk_with_mode(
        elements, doc_id="test", file_name=fn, mode="auto", config=None,
    )

    # The Title page also contains "Dr. Jane Smith" (author line), so
    # we filter to chunks inside a section path (the body chunks, not
    # the title chunk which has section_path=[]).
    pi_chunks = [
        c for c in chunks
        if "Dr. Jane Smith" in (c.text or "")
        and c.source.section_path  # exclude title page (no section_path)
    ]
    timeline_chunks = [
        c for c in chunks
        if "Year 1" in (c.text or "") and "Months" in (c.text or "")
    ]
    budget_chunks = [
        c for c in chunks
        if "Personnel" in (c.text or "") and "$420K" in (c.text or "")
    ]

    assert pi_chunks, "Research Team chunk should contain 'Dr. Jane Smith' (excluding title page)"
    assert pi_chunks[0].source.section_index == 7, (
        f"Research Team should be in section 7 (Heading 1 boundary), got section {pi_chunks[0].source.section_index}"
    )
    assert pi_chunks[0].source.page_number == 1, (
        f"Research Team should still be on page 1 (no page break in the file), got page {pi_chunks[0].source.page_number}"
    )

    assert timeline_chunks, "Timeline chunk should contain 'Year 1' / 'Months'"
    assert timeline_chunks[0].source.section_index == 8, (
        f"Timeline should be in section 8, got section {timeline_chunks[0].source.section_index}"
    )

    assert budget_chunks, "Budget table chunk should contain 'Personnel' and '$420K'"
    assert budget_chunks[0].source.section_index == 9, (
        f"Budget table should be in section 9, got section {budget_chunks[0].source.section_index}"
    )


def test_default_flag_keeps_heading1_plus_heading2_behavior():
    """Without the opt-in, the section numbering still bumps on Heading
    1 + Heading 2 (the production default — must not silently
    regress)."""
    from trovell.smart_chunker import chunk_with_mode

    fb, fn, mime = _read_fixture()
    parser = UniversalParser()  # default: docx_page_by_heading=False
    elements = parser.parse(fb, fn, mime)
    chunks = chunk_with_mode(
        elements, doc_id="test", file_name=fn, mode="auto", config=None,
    )
    pi_chunks = [
        c for c in chunks
        if "Dr. Jane Smith" in (c.text or "")
        and c.source.section_path  # exclude title page
    ]
    assert pi_chunks, "Research Team chunk should still exist under default flag"
    # Under default, the H1+H2 bumps push Research Team to section 11
    # (verified against the 2026-10-17 baseline run).
    assert pi_chunks[0].source.section_index == 11, (
        f"Default flag should keep Research Team in section 11; got {pi_chunks[0].source.section_index}. "
        "If this regresses, the production default silently changed and other DOCX consumers may be affected."
    )


def test_heading1_only_numbers_one_section_per_h1():
    """Unit-level boundary: a 4-H1 doc with no Heading 2 should produce
    exactly 4 sections under the opt-in flag. Pre-heading content
    lands in section 1; each H1 starts the next section."""
    fb = _build_docx_with_headings(
        heading_levels=[1, 1, 1, 1],
        heading_texts=["Section A", "Section B", "Section C", "Section D"],
        bodies=["body A", "body B", "body C", "body D"],
    )
    parser = UniversalParser(docx_page_by_heading=True)
    elements = parser.parse(fb, "doc.docx", DOCX_MIME)
    sections = [e.section_index for e in elements]
    # Pre-heading-1 content (none here, since H1 is the first element) +
    # first H1 → section 1 (first H1 doesn't bump because out is empty)
    # second H1 → section 2, third → section 3, fourth → section 4
    assert sections == [1, 1, 2, 2, 3, 3, 4, 4], (
        f"Expected sections [1,1,2,2,3,3,4,4] for 4 H1s with bodies, got {sections}"
    )
    # And the heading count never becomes a page number.
    assert {e.page for e in elements} == {1}, (
        f"a DOCX with no page break has one page, got {sorted({e.page for e in elements})}"
    )


def test_heading1_plus_heading2_default_behavior_kept():
    """Default flag bumps on both H1 and H2. 2 H1s + 2 H2s = 4 sections
    instead of 2 — proves the default flag preserves the original
    behaviour and is non-trivially different from the opt-in."""
    fb = _build_docx_with_headings(
        heading_levels=[1, 2, 1, 2],
        heading_texts=["Section A", "Subsection A.1", "Section B", "Subsection B.1"],
        bodies=["body", "", "body", ""],
    )
    parser = UniversalParser()  # default: H1+H2
    elements = parser.parse(fb, "doc.docx", DOCX_MIME)
    sections = [e.section_index for e in elements]
    # Empty-body paragraphs are filtered out by the parser. With
    # H1+H2 bump_levels, the surviving 6 elements land in:
    #   H1 Section A → section 1 (out was empty, no bump)
    #   body "body" → section 1
    #   H2 Subsection A.1 → section 2
    #   H1 Section B → section 3
    #   body "body" → section 3
    #   H2 Subsection B.1 → section 4
    assert sections == [1, 1, 2, 3, 3, 4], (
        f"Expected [1,1,2,3,3,4] for H1+H2 default, got {sections}"
    )


def test_no_headings_at_all_stays_on_page_one():
    """A doc with zero headings should produce a single page-1 chunk
    under both flag settings — sanity check that the absence of
    headings doesn't blow up."""
    from docx import Document
    doc = Document()
    doc.add_paragraph("Just a plain paragraph, no headings anywhere.")
    doc.add_paragraph("Another plain paragraph.")
    buf = io.BytesIO()
    doc.save(buf)
    fb = buf.getvalue()
    for opt_in in (False, True):
        parser = UniversalParser(docx_page_by_heading=opt_in)
        elements = parser.parse(fb, "doc.docx", DOCX_MIME)
        assert all(e.page == 1 for e in elements), (
            f"opt_in={opt_in}: expected all page=1 for no-heading input, got {[e.page for e in elements]}"
        )


def test_opt_in_does_not_affect_non_docx_parsers():
    """The opt-in flag must be inert on PDF / HTML / ODT / MD / etc.
    Sanity-check by parsing an HTML fixture and asserting the section
    distribution is unchanged regardless of the flag."""
    html_path = FIXTURES.parent / "07_wikipedia_html" / "source.html"
    if not html_path.exists():
        pytest.skip("07_wikipedia_html fixture not present")
    fb = html_path.read_bytes()
    p_default = UniversalParser()
    p_optin = UniversalParser(docx_page_by_heading=True)
    el_default = p_default.parse(fb, "source.html", "text/html")
    el_optin = p_optin.parse(fb, "source.html", "text/html")
    sections_default = [e.section_index for e in el_default]
    sections_optin = [e.section_index for e in el_optin]
    assert sections_default == sections_optin, (
        f"HTML section distribution must be identical regardless of docx_page_by_heading. "
        f"default={sections_default[:10]} optin={sections_optin[:10]}"
    )
