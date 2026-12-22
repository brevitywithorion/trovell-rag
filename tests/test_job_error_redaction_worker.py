"""Review follow-ups for failed-job error redaction (PR #145).

Covers single-segment Unix paths, scheme-less hosts and logins, and the
worker's own writes to the job error column, which go through
``JobStore.update`` / ``JobStore.requeue`` rather than the pipeline.
"""

from __future__ import annotations

import base64

import pytest

from trovell.job_store import JobStore
from trovell.security import sanitize_job_error
from trovell.universal_parser import ParsedElement
from trovell.worker import _process_one

SECRETS = ("10.0.0.5", "5432", "admin@db.internal", "/data.pdf", "/uploads")
SENSITIVE = (
    "connect failed to 10.0.0.5:5432 as admin@db.internal "
    "while reading /data.pdf from /uploads"
)


def _assert_clean(stored):
    assert stored is not None
    assert len(stored) <= 500
    for secret in SECRETS:
        assert secret not in stored, stored
    assert "[redacted-host]" in stored
    assert "[redacted-path]" in stored


# -- sanitizer ---------------------------------------------------------------


# The review named "/data.pdf" and "/uploads". "/x" is the shortest
# single-segment form the regex can see.
@pytest.mark.parametrize("path", ["/data.pdf", "/uploads", "/x"])
def test_single_segment_unix_paths_are_redacted(path):
    out = sanitize_job_error(RuntimeError(f"could not open {path} for reading"))
    assert path not in out
    assert out == "RuntimeError: could not open [redacted-path] for reading"


def test_multi_segment_and_trailing_slash_paths_still_redacted():
    out = sanitize_job_error("a /srv/trovell/data/secret.pdf b /var/lib/trovell/ c")
    assert out == "a [redacted-path] b [redacted-path] c"


def test_slashes_that_are_not_paths_are_left_alone():
    text = "ratio 1/2 and/or 3/4, date 12/21/2026, and / or"
    assert sanitize_job_error(text) == text


@pytest.mark.parametrize(
    "host",
    [
        "10.0.0.5:5432",
        "10.0.0.5",
        "admin@db.internal",
        "admin:pw@db.internal:5432",
        "db.internal:5432",
        "localhost:6333",
    ],
)
def test_scheme_less_hosts_and_logins_are_redacted(host):
    out = sanitize_job_error(RuntimeError(f"connection to {host} refused"))
    assert host not in out
    assert out == "RuntimeError: connection to [redacted-host] refused"


def test_sanitize_accepts_plain_strings_and_keeps_empty_string():
    assert sanitize_job_error("bad payload: /uploads") == "bad payload: [redacted-path]"
    assert sanitize_job_error("") == ""


def test_sanitize_is_idempotent_and_counts_characters_not_bytes():
    once = sanitize_job_error(SENSITIVE)
    assert sanitize_job_error(once) == once
    text = "é中" * 400 + " /data.pdf"
    out = sanitize_job_error(text)
    assert len(out) <= 500
    assert out.endswith("...")


def test_truncation_happens_after_redaction():
    # A path straddling the 500-character cut must not leave a partial path.
    text = "x" * 480 + " /srv/private/secret-file.pdf " + "y" * 100
    out = sanitize_job_error(text)
    assert "secret" not in out
    assert len(out) <= 500


# -- job store (central) -----------------------------------------------------


@pytest.fixture
def store(tmp_path):
    s = JobStore(db_path=str(tmp_path / "jobs.db"))
    yield s
    s.close()


def test_job_store_update_sanitizes_error_column(store):
    store.create("j1", "d1")
    store.update("j1", status="running")
    store.update("j1", status="failed", error="RuntimeError: " + SENSITIVE)
    _assert_clean(store.get("j1")["error"])


def test_job_store_requeue_sanitizes_error_column(store):
    store.enqueue("j2", "d2", {"file_bytes_b64": "aGk="})
    assert store.claim_next("w1") is not None
    store.requeue("j2", delay_seconds=0, error="ConnectionError: " + SENSITIVE)
    record = store.get("j2")
    assert record["status"] == "pending"
    _assert_clean(record["error"])


def test_job_store_leaves_null_error_null(store):
    store.create("j3", "d3")
    store.update("j3", status="running")
    store.update("j3", status="failed", error=None)
    assert store.get("j3")["error"] is None


# -- worker path -------------------------------------------------------------


class _Parser:
    def __init__(self, exc=None):
        self._exc = exc

    def parse(self, file_bytes, filename, mime_type):
        if self._exc is not None:
            raise self._exc
        return [ParsedElement(type="paragraph", text="hello", page=1)]


class _Embedder:
    dimension = 4

    def embed(self, texts):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


class _Store:
    def replace_chunks(self, doc_id, chunks, ingest_run_id):
        pass


def _claim(store, payload, job_id="w-job"):
    store.enqueue(job_id, "doc", payload)
    return store.claim_next("worker-1")


def _run(job, store, parser=None):
    _process_one(job, parser or _Parser(), None, None, _Embedder(), _Store(), store)


def test_worker_bad_payload_error_is_sanitized(store, monkeypatch):
    def boom(*_args, **_kwargs):
        raise ValueError(SENSITIVE)

    monkeypatch.setattr("trovell.worker.base64.b64decode", boom)
    job = _claim(store, {"file_bytes_b64": "aGk=", "filename": "a.txt"})
    _run(job, store)
    record = store.get("w-job")
    assert record["status"] == "failed"
    assert record["error"].startswith("bad payload:")
    _assert_clean(record["error"])


def test_worker_missing_payload_key_is_sanitized(store):
    job = _claim(store, {"filename": "a.txt"})
    _run(job, store)
    record = store.get("w-job")
    assert record["status"] == "failed"
    assert record["error"].startswith("bad payload:")


def test_worker_parser_build_failure_is_sanitized(store, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError(SENSITIVE)

    monkeypatch.setattr("trovell.worker._build_parser_for_call", boom)
    job = _claim(
        store,
        {"file_bytes_b64": base64.b64encode(b"hello").decode(), "filename": "a.txt"},
    )
    _run(job, store)
    record = store.get("w-job")
    assert record["status"] == "failed"
    assert record["error"].startswith("RuntimeError:")
    _assert_clean(record["error"])


def test_worker_parse_failure_through_pipeline_is_sanitized(store):
    job = _claim(
        store,
        {
            "file_bytes_b64": base64.b64encode(b"hello").decode(),
            "filename": "a.txt",
            "mime": "text/plain",
        },
    )
    _run(job, store, parser=_Parser(ValueError(SENSITIVE + " " + "z" * 800)))
    record = store.get("w-job")
    assert record["status"] == "failed"
    _assert_clean(record["error"])


class _DownEmbedder:
    dimension = 4

    def embed(self, texts):
        import httpx

        from trovell.errors import TrovellSetupError

        error = TrovellSetupError("The embedding endpoint at " + SENSITIVE + " is not answering.")
        error.__cause__ = httpx.ConnectError("connection refused")
        raise error


def test_worker_dependency_requeue_error_is_sanitized(store, monkeypatch):
    monkeypatch.setattr("trovell.worker.RETRY_BASE_SECONDS", 30.0)
    job = _claim(
        store,
        {
            "file_bytes_b64": base64.b64encode(b"hello").decode(),
            "filename": "a.txt",
            "mime": "text/plain",
        },
    )
    _process_one(job, _Parser(), None, None, _DownEmbedder(), _Store(), store)
    record = store.get("w-job")
    assert record["status"] == "pending"
    _assert_clean(record["error"])
