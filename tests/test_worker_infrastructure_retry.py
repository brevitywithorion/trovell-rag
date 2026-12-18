"""
test_worker_infrastructure_retry.py

Issue #72 — the worker treated an infrastructure failure as a document
failure.

When the embedder or the vector store was briefly down, the job row
was written `failed`. `failed` is terminal, so every queued document
was lost during a dependency blip: the document was fine, the
dependency was not.

These tests drive the worker's own job-processing path with a
dependency that is down, and check what the job row says afterwards.
"""

from __future__ import annotations

import base64

import httpx
import pytest

from trovell.errors import TrovellSetupError
from trovell.job_store import JobStore
from trovell.universal_parser import ParsedElement
from trovell.worker import _process_one

# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


class _StubParser:
    """A parser that always finds one paragraph."""

    def __init__(self, exc=None):
        self._exc = exc

    def parse(self, file_bytes, filename, mime_type):
        if self._exc is not None:
            raise self._exc
        return [ParsedElement(type="paragraph", text="hello", page=1)]


class _StubEmbedder:
    """An embedder. `exc` is what it raises instead of embedding."""

    dimension = 4

    def __init__(self, exc=None):
        self._exc = exc

    def embed(self, texts):
        if self._exc is not None:
            raise self._exc
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


class _StubStore:
    """A vector store. `exc` is what it raises instead of writing."""

    def __init__(self, exc=None):
        self._exc = exc
        self.written = []

    def replace_chunks(self, doc_id, chunks, ingest_run_id):
        if self._exc is not None:
            raise self._exc
        self.written.append((doc_id, chunks, ingest_run_id))


def _embedder_down_error():
    """What the real embedder raises when the endpoint is not there.

    `OpenAICompatibleEmbedder.embed` turns a connection error into a
    `TrovellSetupError`, so that is what the pipeline sees.
    """
    cause = httpx.ConnectError("connection refused")
    error = TrovellSetupError(
        "The embedding endpoint at http://localhost:11434/v1 is not answering."
    )
    error.__cause__ = cause
    return error


def _store_down_error():
    """What a vector store raises when it is not reachable."""
    return ConnectionRefusedError("connection refused: the vector store is down")


@pytest.fixture
def store(tmp_path):
    s = JobStore(db_path=str(tmp_path / "jobs.db"))
    yield s
    s.close()


def _enqueue(store: JobStore, job_id="job-1", doc_id="doc-1") -> dict:
    """A queued job, as the API would leave it, and its claimed form."""
    store.enqueue(job_id, doc_id, {
        "file_bytes_b64": base64.b64encode(b"hello").decode(),
        "filename": "a.txt",
        "mime": "text/plain",
    })
    return store.claim_next("worker-1")


def _process(job, store, parser=None, embedder=None, db=None):
    _process_one(
        job,
        parser or _StubParser(),
        None,                                   # vision
        None,                                   # ocr adapter
        embedder or _StubEmbedder(),
        db or _StubStore(),
        store,
    )


# ---------------------------------------------------------------------------
# The defect
# ---------------------------------------------------------------------------


def test_a_down_embedder_requeues_the_job_instead_of_failing_it(store):
    """The embedder is briefly down: the job waits, it is not lost."""
    job = _enqueue(store)
    _process(job, store, embedder=_StubEmbedder(_embedder_down_error()))

    record = store.get("job-1")
    assert record["status"] == "pending"
    assert record["attempts"] == 1
    assert "not answering" in record["error"]


def test_a_down_vector_store_requeues_the_job_instead_of_failing_it(store):
    """The vector store is briefly down: the job waits, it is not lost."""
    job = _enqueue(store)
    _process(job, store, db=_StubStore(_store_down_error()))

    record = store.get("job-1")
    assert record["status"] == "pending"
    assert record["attempts"] == 1
    assert "vector store is down" in record["error"]


def test_a_requeued_job_is_not_claimed_again_straight_away(store, monkeypatch):
    """A broken dependency must not be retried in a hot loop."""
    monkeypatch.setattr("trovell.worker.RETRY_BASE_SECONDS", 30.0)
    job = _enqueue(store)
    _process(job, store, embedder=_StubEmbedder(_embedder_down_error()))

    assert store.get("job-1")["status"] == "pending"
    assert store.claim_next("worker-2") is None


def test_a_document_that_will_not_parse_is_failed_not_requeued(store):
    """A bad document is a fact about the document: it fails, once."""
    job = _enqueue(store)
    _process(job, store, parser=_StubParser(ValueError("No content parsed.")))

    record = store.get("job-1")
    assert record["status"] == "failed"
    assert "No content parsed" in record["error"]


def test_a_misconfigured_embedder_is_failed_not_requeued(store):
    """A dependency that is answering but unhappy fails at once.

    A rejected API key or a dimension mismatch will fail the same
    way on the next attempt, so retrying it only delays the operator's
    fix. Only a dependency that is *down* is worth waiting out.
    """
    job = _enqueue(store)
    _process(job, store, embedder=_StubEmbedder(
        TrovellSetupError("The embedding endpoint rejected the API key (HTTP 401).")
    ))

    record = store.get("job-1")
    assert record["status"] == "failed"
    assert "HTTP 401" in record["error"]


def test_an_overloaded_embedder_is_requeued(store):
    """HTTP 503 from the endpoint is a blip, not a bad configuration."""
    response = httpx.Response(503, request=httpx.Request("POST", "http://x/embeddings"))
    cause = httpx.HTTPStatusError("503", request=response.request, response=response)
    error = TrovellSetupError("The embedding endpoint returned HTTP 503.")
    error.__cause__ = cause

    job = _enqueue(store)
    _process(job, store, embedder=_StubEmbedder(error))

    assert store.get("job-1")["status"] == "pending"


def test_a_job_that_keeps_failing_is_given_up_on(store, monkeypatch):
    """The attempts are a bound, not an invitation to retry for ever."""
    monkeypatch.setattr("trovell.worker.MAX_JOB_ATTEMPTS", 1)
    job = _enqueue(store)
    _process(job, store, embedder=_StubEmbedder(_embedder_down_error()))

    record = store.get("job-1")
    assert record["status"] == "failed"
    assert "gave up" in record["error"]


def test_the_requeued_job_is_retried_and_completes_when_the_dependency_is_back(
    store, monkeypatch
):
    """The document is not lost: it lands in the corpus on the retry."""
    monkeypatch.setattr("trovell.worker.RETRY_BASE_SECONDS", 0.0)
    job = _enqueue(store)
    _process(job, store, embedder=_StubEmbedder(_embedder_down_error()))
    assert store.get("job-1")["status"] == "pending"

    # The dependency comes back, and the worker picks the job up again.
    retried = store.claim_next("worker-2")
    assert retried is not None
    assert retried["attempts"] == 2
    db = _StubStore()
    _process(retried, store, db=db)

    record = store.get("job-1")
    assert record["status"] == "complete"
    assert record["chunks_written"] == 1
    assert len(db.written) == 1


def test_the_inline_path_still_fails_the_job_on_a_dependency_error(store):
    """The HTTP path has no queue to retry into, so it fails the job.

    The worker path requeues; the inline path answers the client. One
    of them has to give up, and the inline path is the one that talks
    to a user.
    """
    from trovell.pipeline import run_ingestion

    store.create("job-1", "doc-1")
    with pytest.raises(TrovellSetupError):
        run_ingestion(
            "job-1", "doc-1", b"hello", "a.txt", "text/plain",
            _StubParser(), _StubEmbedder(_embedder_down_error()),
            _StubStore(), store,
        )

    assert store.get("job-1")["status"] == "failed"
