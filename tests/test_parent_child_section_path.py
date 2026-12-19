"""
tests/test_parent_child_section_path.py

Regression tests for issue #75 — the `context_rich` (parent-child)
strategy stripped `section_path` from every searchable chunk.

Why this exists:
- `context_rich` re-chunks a PARENT's text to make its children. The
  parent's text carries no heading element, so `chunk_elements` had
  nothing to read the breadcrumb from: `pending_context` started empty
  and every child was written with `section_path=[]` and an
  `embed_text` with no heading prefix.
- The parents kept the correct path. The children — the only rows
  `search_children` returns, so the only rows a user ever sees — had
  none. The dense ranking lost exactly the signal the preset exists
  to add.
- `section_path` is a real column in the SQLite store and a real
  field in the Qdrant/pgvector payload, so the empty path reached the
  hit dict unchanged (`retrieve_and_rerank` copies it verbatim).

These tests pin the fix at three levels: the chunker (children carry
the parent's path), the fixture (a real DOCX reaches that code path
with a non-empty path), and the store (a search hit reports it).

Run:  pytest tests/test_parent_child_section_path.py -v
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from trovell.smart_chunker import chunk_with_mode
from trovell.universal_parser import ParsedElement

FIXTURES = Path(__file__).parent / "benchmarks" / "fixtures" / "10_gov_docx"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def _read_fixture() -> tuple[bytes, str, str]:
    """The 10_gov_docx fixture — a real document with heading sections."""
    src = FIXTURES / "source.docx"
    if not src.exists():
        pytest.skip("10_gov_docx fixture not present")
    return src.read_bytes(), "source.docx", DOCX_MIME


def _elements_with_headings() -> list[ParsedElement]:
    """Two sections, each with a heading and a body paragraph."""
    return [
        ParsedElement(
            type="heading", text="Background", page=1, heading_level=1,
            section_path=["Background"],
        ),
        ParsedElement(
            type="paragraph",
            text=("The system was built to solve a real problem. " * 8),
            page=1,
            section_path=["Background"],
        ),
        ParsedElement(
            type="heading", text="Methodology", page=2, heading_level=1,
            section_path=["Methodology"],
        ),
        ParsedElement(
            type="paragraph",
            text=("We collected data from three public archives. " * 8),
            page=2,
            section_path=["Methodology"],
        ),
    ]


def _split(chunks):
    """(children, parents) — a chunk is a child iff it names a parent."""
    children = [c for c in chunks if getattr(c, "parent_id", None)]
    parents = [c for c in chunks if not getattr(c, "parent_id", None)]
    return children, parents


# ---------------------------------------------------------------------------
# The chunker: a child carries the path of the parent it was cut from
# ---------------------------------------------------------------------------

class TestContextRichChildrenCarryTheSectionPath:
    def test_a_child_carries_its_parents_section_path(self):
        chunks = chunk_with_mode(
            _elements_with_headings(), "doc-1", "doc.md", mode="context_rich"
        )
        children, parents = _split(chunks)
        assert children, "expected at least one child chunk"
        assert parents, "expected at least one parent chunk"

        by_id = {p.chunk_id: p for p in parents}
        for child in children:
            parent = by_id[child.parent_id]
            assert child.source.section_path == parent.source.section_path, (
                "child section_path %r != parent section_path %r"
                % (child.source.section_path, parent.source.section_path)
            )

    def test_the_path_is_not_simply_empty(self):
        """The fix must produce a REAL path, not an empty one everywhere.

        A test that only asserted "child path == parent path" would
        pass on a build where every path is empty. This one asserts
        the parents actually carry sections, and that the children
        carry them too."""
        chunks = chunk_with_mode(
            _elements_with_headings(), "doc-1", "doc.md", mode="context_rich"
        )
        children, parents = _split(chunks)
        parent_paths = {tuple(p.source.section_path) for p in parents}
        assert ("Background",) in parent_paths, (
            f"fixture did not reach the heading code path: {parent_paths}"
        )
        child_paths = {tuple(c.source.section_path) for c in children}
        assert ("Background",) in child_paths, (
            f"children lost the heading path: {child_paths}"
        )

    def test_the_embedded_vector_carries_the_heading_breadcrumb(self):
        """`embed_text` is what the embedder sees.

        A child with the right `section_path` but a bare `embed_text`
        would still lose the heading context in the vector itself."""
        chunks = chunk_with_mode(
            _elements_with_headings(), "doc-1", "doc.md", mode="context_rich"
        )
        children, _ = _split(chunks)
        breadcrumbed = [c for c in children if c.embed_text.startswith("[")]
        assert breadcrumbed, "no child embed_text carried a heading breadcrumb"
        assert any("Background" in c.embed_text for c in breadcrumbed), (
            "the breadcrumb on the child embed_text did not name its section"
        )

    def test_a_parent_without_a_section_gives_its_children_an_empty_path(self):
        """No heading, no path — and none invented.

        The fix threads the parent's path down. It must not manufacture
        one for a document that has no sections."""
        elements = [
            ParsedElement(
                type="paragraph",
                text=("A document with no headings at all. " * 20),
                page=1,
                section_path=[],
            ),
        ]
        chunks = chunk_with_mode(elements, "doc-1", "doc.txt", mode="context_rich")
        children, _ = _split(chunks)
        assert children, "expected at least one child chunk"
        for child in children:
            assert child.source.section_path == []
            assert not child.embed_text.startswith("[")


# ---------------------------------------------------------------------------
# The fixture: a real document reaches that code path
# ---------------------------------------------------------------------------

class TestTheDocxFixtureReachesTheCodePath:
    def test_every_child_of_a_sectioned_parent_carries_the_path(self):
        from trovell.universal_parser import UniversalParser

        raw, name, mime = _read_fixture()
        elements = UniversalParser().parse(raw, name, mime)
        chunks = chunk_with_mode(elements, "doc-1", name, mode="context_rich")
        children, parents = _split(chunks)
        assert children and parents

        by_id = {p.chunk_id: p for p in parents}
        sectioned = [
            c for c in children
            if by_id[c.parent_id].source.section_path
        ]
        assert len(sectioned) >= 5, (
            f"only {len(sectioned)}/{len(children)} children sit under a "
            "parent with a section path — the fixture did not reach the "
            "heading code path"
        )
        for child in sectioned:
            parent = by_id[child.parent_id]
            assert child.source.section_path == parent.source.section_path


# ---------------------------------------------------------------------------
# The store: a search hit reports the path
# ---------------------------------------------------------------------------

class TestTheSearchHitReportsTheSectionPath:
    def test_a_hit_from_a_context_rich_corpus_carries_a_section_path(self):
        """The end-to-end symptom from issue #75.

        Every hit from a `context_rich` corpus reported
        `section_path: []`. The path is a real column in the SQLite
        store, so the fix has to survive the write and the read."""
        from trovell.local_store import SqliteAdapter
        from trovell.pipeline import ingest_document
        from trovell.retrieval import retrieve_and_rerank
        from trovell.universal_parser import UniversalParser

        class _Embedder:
            dimension = 4

            def embed(self, texts):
                return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        raw, name, mime = _read_fixture()
        tmp = tempfile.mkdtemp()
        db = SqliteAdapter(path=os.path.join(tmp, "trovell_local.db"))
        db.ensure_collection("documents", dim=4)

        ingest_document(
            doc_id="doc-1",
            file_bytes=raw,
            filename=name,
            mime_type=mime,
            parser=UniversalParser(),
            embedder=_Embedder(),
            db=db,
            chunking_mode="context_rich",
        )

        hits = retrieve_and_rerank(db, [0.1, 0.2, 0.3, 0.4], query_text="climate", top_k=5)
        assert hits, "expected at least one hit"
        with_path = [h for h in hits if h.get("section_path")]
        assert with_path, (
            "every hit reported section_path: [] — the path did not "
            "survive the store round trip"
        )
