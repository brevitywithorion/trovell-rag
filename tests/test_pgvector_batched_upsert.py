"""
test_pgvector_batched_upsert.py

Issue #114 — pgvector's upsert ran one `INSERT` per chunk, so a
10k-chunk document was 10k round trips inside a single transaction,
even though the adapter accepts a `batch_size` and ignored it.

The rows now go in with `executemany`, one statement per batch: the
number of round trips is bounded by the batch size, not the chunk
count, and the whole write still happens in one transaction.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from trovell.adapters import PgVectorAdapter
from trovell.models import ChunkRecord, SourceMetadata


@pytest.fixture
def pg(monkeypatch):
    """A PgVectorAdapter with a MagicMock pool (no live Postgres)."""
    import trovell.adapters as adapters

    monkeypatch.setattr(adapters, "register_vector", lambda conn: None)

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
    return adapter, pool, conn, cursor


def _chunks(n: int):
    return [
        ChunkRecord(
            doc_id="d1", chunk_id=f"c{i}", ingest_run_id="run-1", text="t",
            embedding=[0.1] * 4, element_type="paragraph",
            source=SourceMetadata(file_name="f.pdf", page_number=1, section_path=[]),
            char_span=(0, 1), content_hash="h",
        )
        for i in range(n)
    ]


def test_the_round_trips_are_bounded_by_the_batch_size(pg):
    adapter, _pool, _conn, cursor = pg
    adapter.upsert(_chunks(250), batch_size=100)

    # Three batches of 100/100/50 — three statements, not 250.
    assert cursor.executemany.call_count == 3
    assert cursor.execute.call_count == 0, (
        "the rows are still inserted one statement at a time"
    )
    sizes = [len(call.args[1]) for call in cursor.executemany.call_args_list]
    assert sizes == [100, 100, 50]
    assert sum(sizes) == 250


def test_a_small_write_is_one_statement(pg):
    adapter, _pool, _conn, cursor = pg
    adapter.upsert(_chunks(10), batch_size=100)
    assert cursor.executemany.call_count == 1


def test_no_batches_are_sent_for_an_empty_write(pg):
    adapter, _pool, _conn, cursor = pg
    adapter.upsert([], batch_size=100)
    assert cursor.executemany.call_count == 0


def test_the_write_is_one_transaction(pg):
    adapter, pool, conn, cursor = pg
    adapter.upsert(_chunks(250), batch_size=100)

    # One connection, one transaction: the batches share it, so the
    # whole write commits (or rolls back) as a unit. No batch commits
    # on its own.
    assert pool.connection.call_count == 1
    assert conn.commit.call_count == 0, (
        "the adapter must not commit between batches"
    )


def test_replace_chunks_batches_its_inserts(pg):
    adapter, _pool, _conn, cursor = pg
    adapter.replace_chunks("d1", _chunks(250), "run-1", batch_size=100)

    assert cursor.executemany.call_count == 3
    assert cursor.execute.call_count == 0
    sizes = [len(call.args[1]) for call in cursor.executemany.call_args_list]
    assert sizes == [100, 100, 50]


def test_the_rows_carry_the_same_values_a_single_insert_would(pg):
    adapter, _pool, _conn, cursor = pg
    adapter.upsert(_chunks(3), batch_size=100)

    sql, rows = cursor.executemany.call_args.args
    assert "ON CONFLICT (chunk_id) DO UPDATE" in sql
    assert [r[0] for r in rows] == ["c0", "c1", "c2"]
    assert all(r[1] == "d1" for r in rows)
    assert all(r[2] == "run-1" for r in rows)
