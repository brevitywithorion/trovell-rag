"""
test_store_stale_predicates.py

Issue #115 — the three stores disagreed about a row with a NULL
`ingest_run_id`.

SQLite (`ingest_run_id != ?`) and pgvector (`ingest_run_id != %s`)
never deleted such a row: in SQL, `NULL != 'run-2'` is NULL, not
true, so the row survived every re-ingest. Qdrant's
`must_not MatchValue` did delete it — a point with no run id does not
match the condition, so the condition is satisfied and the point is
selected.

The three backends now delete the same set of rows: this document's
rows whose run id is NULL or is not the current run.

  - SQLite: the real local store, over a real file.
  - pgvector: the statement the adapter sends, executed against a
    throwaway SQLite database (the predicate is plain SQL, and
    `IS NULL OR !=` reads the same in both engines).
  - Qdrant: the real client, in-memory.
"""

from __future__ import annotations

import sqlite3
from unittest.mock import MagicMock

import pytest

from trovell.local_store import SqliteAdapter


# ---------------------------------------------------------------------------
# SQLite — the local store.
# ---------------------------------------------------------------------------


def _local_store(tmp_path):
    store = SqliteAdapter(path=str(tmp_path / "trovell_local.db"))
    store.ensure_collection("documents", 4)
    return store


def _insert_row(conn, chunk_id: str, doc_id: str, run_id) -> None:
    conn.execute(
        "INSERT INTO chunks (chunk_id, doc_id, ingest_run_id, text, dim, vector, payload)"
        " VALUES (?, ?, ?, 't', 4, X'00000000', '{}')",
        (chunk_id, doc_id, run_id),
    )
    conn.commit()


def test_sqlite_deletes_a_null_run_id_row(tmp_path):
    store = _local_store(tmp_path)
    conn = store._connect()
    _insert_row(conn, "null-row", "d1", None)

    store.delete_stale_chunks("d1", "run-2")

    left = conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE chunk_id = 'null-row'"
    ).fetchone()[0]
    assert left == 0, "a row with a NULL ingest_run_id was never deleted"


def test_sqlite_keeps_the_current_run_and_deletes_the_others(tmp_path):
    store = _local_store(tmp_path)
    conn = store._connect()
    _insert_row(conn, "current", "d1", "run-2")
    _insert_row(conn, "old", "d1", "run-1")
    _insert_row(conn, "null", "d1", None)
    _insert_row(conn, "other-doc", "d2", "run-1")

    store.delete_stale_chunks("d1", "run-2")

    left = {
        row["chunk_id"]
        for row in conn.execute("SELECT chunk_id FROM chunks").fetchall()
    }
    assert left == {"current", "other-doc"}


def test_sqlite_replace_chunks_deletes_a_null_run_id_row(tmp_path):
    # The same predicate, on the path the pipeline actually uses.
    from trovell.models import ChunkRecord, SourceMetadata

    store = _local_store(tmp_path)
    conn = store._connect()
    _insert_row(conn, "null-row", "d1", None)

    store.replace_chunks("d1", [
        ChunkRecord(
            doc_id="d1", chunk_id="new", ingest_run_id="run-2", text="t",
            embedding=[0.1] * 4, element_type="paragraph",
            source=SourceMetadata(file_name="f.pdf", page_number=1, section_path=[]),
            char_span=(0, 1), content_hash="h",
        )
    ], "run-2")

    left = {
        row["chunk_id"]
        for row in conn.execute("SELECT chunk_id FROM chunks").fetchall()
    }
    assert left == {"new"}


# ---------------------------------------------------------------------------
# pgvector — the statement the adapter sends.
# ---------------------------------------------------------------------------


def _pg_adapter():
    """A PgVectorAdapter with a MagicMock pool (no live Postgres)."""
    from trovell.adapters import PgVectorAdapter

    pool = MagicMock()
    conn = MagicMock()
    cursor = MagicMock()
    conn.__enter__.return_value = conn
    conn.__exit__.return_value = False
    cursor.__enter__.return_value = cursor
    cursor.__exit__.return_value = False
    conn.cursor.return_value = cursor
    cm = MagicMock()
    cm.__enter__.return_value = conn
    cm.__exit__.return_value = False
    pool.connection.return_value = cm

    adapter = PgVectorAdapter.__new__(PgVectorAdapter)
    adapter.pool = pool
    return adapter, conn


def _pg_delete_statement(conn):
    """The DELETE the adapter sent, and its parameters."""
    calls = [
        c for c in conn.execute.call_args_list
        if "DELETE" in c.args[0]
    ]
    assert calls, "the adapter sent no DELETE"
    sql, params = calls[0].args[0], calls[0].args[1]
    return sql, params


def test_pgvector_deletes_a_null_run_id_row():
    adapter, conn = _pg_adapter()
    adapter.delete_stale_chunks("d1", "run-2")
    sql, params = _pg_delete_statement(conn)

    assert "IS NULL" in sql, (
        "the delete predicate has no NULL branch, so a row with a NULL "
        "ingest_run_id is never deleted"
    )
    # Run the predicate the adapter sent against a throwaway database:
    # the statement is plain SQL, and `IS NULL OR !=` reads the same
    # in SQLite as in Postgres.
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE chunks (chunk_id TEXT, doc_id TEXT, ingest_run_id TEXT)"
    )
    db.execute("INSERT INTO chunks VALUES ('null', 'd1', NULL)")
    db.execute("INSERT INTO chunks VALUES ('current', 'd1', 'run-2')")
    db.execute(
        "DELETE FROM chunks WHERE doc_id = ? "
        "AND (ingest_run_id IS NULL OR ingest_run_id != ?)",
        params,
    )
    left = {row[0] for row in db.execute("SELECT chunk_id FROM chunks")}
    assert left == {"current"}


def test_pgvector_replace_chunks_deletes_a_null_run_id_row():
    adapter, conn = _pg_adapter()
    adapter.replace_chunks("d1", [], "run-2")
    sql, params = _pg_delete_statement(conn)
    assert "IS NULL" in sql
    assert params == ("d1", "run-2")


# ---------------------------------------------------------------------------
# Qdrant — the real client, in-memory.
# ---------------------------------------------------------------------------


@pytest.fixture
def qdrant_adapter():
    from qdrant_client import QdrantClient

    from trovell.adapters import QdrantAdapter

    adapter = QdrantAdapter.__new__(QdrantAdapter)
    adapter.client = QdrantClient(":memory:")
    adapter.ensure_collection("documents", 4)
    yield adapter
    adapter.client.close()


def _point(point_id: int, payload: dict):
    from qdrant_client.models import PointStruct

    return PointStruct(id=point_id, vector=[0.1, 0.2, 0.3, 0.4], payload=payload)


def test_qdrant_deletes_a_point_with_no_run_id(qdrant_adapter):
    adapter = qdrant_adapter
    adapter.client.upsert("documents", points=[
        _point(1, {"doc_id": "d1", "ingest_run_id": "run-2"}),
        _point(2, {"doc_id": "d1", "ingest_run_id": "run-1"}),
        _point(3, {"doc_id": "d1"}),
        _point(4, {"doc_id": "d1", "ingest_run_id": None}),
    ])

    adapter.delete_stale_chunks("d1", "run-2")

    left = {
        p.id for p in adapter.client.scroll("documents", limit=10)[0]
    }
    assert left == {1}, "the point with no run id survived the delete"


def test_qdrant_keeps_the_current_run_and_the_other_document(qdrant_adapter):
    adapter = qdrant_adapter
    adapter.client.upsert("documents", points=[
        _point(1, {"doc_id": "d1", "ingest_run_id": "run-2"}),
        _point(2, {"doc_id": "d2", "ingest_run_id": "run-1"}),
    ])

    adapter.delete_stale_chunks("d1", "run-2")

    left = {
        p.id for p in adapter.client.scroll("documents", limit=10)[0]
    }
    assert left == {1, 2}
