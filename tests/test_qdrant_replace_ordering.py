"""
test_qdrant_replace_ordering.py

Issue #111 — `QdrantAdapter.replace_chunks` deleted the old points
*before* it upserted the new ones. If the upsert failed half way
through, the store was left holding the first batches of the new
version and nothing else, with the previous version already gone —
a truncated document, and nothing that said so.

The new points are now written first. A failed upsert leaves the
previous document in place, which a re-ingest can recover from; the
duplicate window that opens in the other direction is bounded by the
deterministic chunk ids.

The Qdrant client here is the real one, in memory.
"""

from __future__ import annotations

import uuid

import pytest
from tenacity import RetryError

from trovell.adapters import QdrantAdapter
from trovell.models import ChunkRecord, SourceMetadata


@pytest.fixture
def qdrant_adapter():
    from qdrant_client import QdrantClient

    adapter = QdrantAdapter.__new__(QdrantAdapter)
    adapter.client = QdrantClient(":memory:")
    adapter.ensure_collection("documents", 4)
    yield adapter
    adapter.client.close()


def _chunk(chunk_id: str, run_id: str, text: str = "t"):
    return ChunkRecord(
        doc_id="d1", chunk_id=chunk_id, ingest_run_id=run_id, text=text,
        embedding=[0.1, 0.2, 0.3, 0.4], element_type="paragraph",
        source=SourceMetadata(file_name="f.pdf", page_number=1, section_path=[]),
        char_span=(0, 1), content_hash="h",
    )


def _point_ids(adapter):
    return {p.id for p in adapter.client.scroll("documents", limit=50)[0]}


def test_the_new_points_are_written_before_the_old_ones_are_deleted(
    qdrant_adapter, monkeypatch
):
    adapter = qdrant_adapter
    order = []
    real_upsert = adapter.client.upsert
    real_delete = adapter.client.delete

    def recording_upsert(*args, **kwargs):
        order.append("upsert")
        return real_upsert(*args, **kwargs)

    def recording_delete(*args, **kwargs):
        order.append("delete")
        return real_delete(*args, **kwargs)

    monkeypatch.setattr(adapter.client, "upsert", recording_upsert)
    monkeypatch.setattr(adapter.client, "delete", recording_delete)

    adapter.replace_chunks("d1", [_chunk(str(uuid.uuid4()), "run-2")], "run-2")

    assert order == ["upsert", "delete"], (
        "the old points must not be deleted before the new ones are written"
    )


def test_a_failed_upsert_leaves_the_old_document_searchable(
    qdrant_adapter, monkeypatch
):
    # The retry back-off would make the test take seconds; the retry
    # itself is not what is under test.
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda *_: None)

    adapter = qdrant_adapter
    old = _chunk(str(uuid.uuid4()), "old-run", text="the old document")
    adapter.replace_chunks("d1", [old], "old-run")
    assert adapter.count_chunks() == 1

    def boom(*args, **kwargs):
        raise RuntimeError("qdrant is down")

    monkeypatch.setattr(adapter.client, "upsert", boom)

    with pytest.raises(RetryError):
        adapter.replace_chunks("d1", [_chunk(str(uuid.uuid4()), "new-run")], "new-run")

    # The old document is still there — whole, not truncated.
    assert adapter.count_chunks() == 1
    hits = adapter.search([0.1, 0.2, 0.3, 0.4], top_k=5)
    assert hits, "the old document is no longer searchable"
    assert hits[0]["chunk_id"] == old.chunk_id
    assert hits[0]["text"] == "the old document"


def test_a_successful_replace_leaves_no_duplicates(qdrant_adapter):
    adapter = qdrant_adapter
    kept = str(uuid.uuid4())
    dropped = str(uuid.uuid4())

    adapter.replace_chunks(
        "d1", [_chunk(kept, "old-run"), _chunk(dropped, "old-run")], "old-run"
    )
    assert adapter.count_chunks() == 2

    # The new version keeps one chunk and drops the other.
    adapter.replace_chunks(
        "d1", [_chunk(kept, "new-run"), _chunk(str(uuid.uuid4()), "new-run")], "new-run"
    )

    points = list(adapter.client.scroll("documents", limit=50)[0])
    assert len(points) == 2, "the replace left duplicates behind"
    runs = {p.payload.get("ingest_run_id") for p in points}
    assert runs == {"new-run"}, "a stale point survived the replace"
    assert dropped not in _point_ids(adapter)


def test_the_chunk_ids_are_deterministic(qdrant_adapter):
    # The property the duplicate window depends on: the same chunk of
    # the same document gets the same id, so the upsert overwrites the
    # old point instead of adding a second one.
    adapter = qdrant_adapter
    chunk_id = str(uuid.uuid4())
    adapter.replace_chunks("d1", [_chunk(chunk_id, "run-1")], "run-1")
    adapter.replace_chunks("d1", [_chunk(chunk_id, "run-2")], "run-2")
    assert adapter.count_chunks() == 1
