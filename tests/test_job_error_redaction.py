"""Tests for failed-job error truncation and redaction."""

from __future__ import annotations

import logging

import pytest

from trovell.pipeline import NoReadableContentError, run_ingestion
from trovell.security import sanitize_job_error


class _FakeJobStore:
    def __init__(self):
        self.updates: list[dict] = []

    def update(self, job_id: str, **kwargs):
        self.updates.append({"job_id": job_id, **kwargs})


class _FailingParser:
    def __init__(self, exc: Exception):
        self._exc = exc

    def parse(self, *_args, **_kwargs):
        raise self._exc


def test_sanitize_job_error_strips_urls_and_paths_and_caps_length():
    exc = RuntimeError(
        "Failed connecting to https://user:pass@internal.db:6333/collections/docs "
        "while reading /srv/trovell/data/secret.pdf and C:\\Users\\ops\\keys.pem: "
        + ("x" * 1000)
    )
    out = sanitize_job_error(exc)
    assert len(out) <= 500
    assert out.endswith("...")
    assert "internal.db" not in out
    assert "6333" not in out
    assert "/srv/trovell/data/secret.pdf" not in out
    assert "C:\\Users\\ops\\keys.pem" not in out
    assert "[redacted-url]" in out
    assert "[redacted-path]" in out


def test_run_ingestion_redacts_truncates_and_logs_full_exception(caplog):
    store = _FakeJobStore()
    secret_detail = (
        "Connection refused to postgresql://admin:pw@10.0.0.5:5432/prod "
        "reading /var/lib/trovell/uploads/doc.pdf " + ("z" * 800)
    )
    parser = _FailingParser(RuntimeError(secret_detail))

    with caplog.at_level(logging.ERROR, logger="trovell.pipeline"):
        with pytest.raises(RuntimeError):
            run_ingestion(
                job_id="job-1",
                doc_id="doc-1",
                file_bytes=b"hello",
                filename="doc.pdf",
                mime_type="application/pdf",
                parser=parser,
                embedder=None,
                db=None,
                job_store=store,
            )

    failed = [u for u in store.updates if u.get("status") == "failed"]
    assert len(failed) == 1
    stored_error = failed[0]["error"]
    assert len(stored_error) <= 500
    assert "10.0.0.5" not in stored_error
    assert "/var/lib/trovell/uploads/doc.pdf" not in stored_error
    assert "[redacted-url]" in stored_error
    assert "[redacted-path]" in stored_error

    # Full exception is still logged server-side
    assert any(
        "10.0.0.5" in rec.getMessage() or (rec.exc_info and "10.0.0.5" in str(rec.exc_info[1]))
        for rec in caplog.records
    )


def test_run_ingestion_redacts_no_readable_content_error(caplog):
    store = _FakeJobStore()
    exc = NoReadableContentError(
        "No readable text in /tmp/private/upload.pdf from https://internal.host/a " + ("a" * 600),
        skipped_elements=1,
        skipped_reasons={"blank": 1},
    )
    parser = _FailingParser(exc)

    with caplog.at_level(logging.WARNING, logger="ingest.pipeline"):
        with pytest.raises(NoReadableContentError):
            run_ingestion(
                job_id="job-2",
                doc_id="doc-2",
                file_bytes=b"hello",
                filename="upload.pdf",
                mime_type="application/pdf",
                parser=parser,
                embedder=None,
                db=None,
                job_store=store,
            )

    failed = [u for u in store.updates if u.get("status") == "failed"]
    assert len(failed) == 1
    stored_error = failed[0]["error"]
    assert len(stored_error) <= 500
    assert "/tmp/private/upload.pdf" not in stored_error
    assert "internal.host" not in stored_error
    # A document with nothing readable in it is a fact about the
    # document, logged as one line rather than a traceback (the worker
    # logs it again on its side).
    records = [rec for rec in caplog.records if rec.name == "ingest.pipeline"]
    assert records
    assert all(rec.levelno == logging.WARNING and rec.exc_info is None for rec in records)
    assert any("internal.host" in rec.getMessage() for rec in records)
