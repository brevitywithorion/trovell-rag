"""Second review round on failed-job error redaction (PR #145).

Covers:

* source locations and file names survive redaction
  (``universal_parser.py:2730``, ``trovell/worker.py:42``);
* bare scheme-less hostnames such as ``db.internal`` are redacted;
* ``POST /ingest`` returns sanitized 422 and 500 messages, and
  ``GET /jobs/{id}`` serves the sanitized error;
* ``NoReadableContentError`` is logged as one warning line;
* an exception is stored as ``ExcType: message`` while a string is
  re-sanitized without gaining a prefix;
* only a bounded prefix of a huge message is scanned.
"""

from __future__ import annotations

import logging
import time

import pytest
from fastapi.testclient import TestClient

from trovell.job_store import JobStore
from trovell.pipeline import NoReadableContentError, run_ingestion
from trovell.security import sanitize_job_error

PDF = (b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<<>>\nendobj\nxref\n0 1\n"
       b"0000000000 65535 f\ntrailer\n<<>>\nstartxref\n9\n%%EOF")


# -- 1. source locations and file names are kept -----------------------------


@pytest.mark.parametrize(
    "text",
    [
        "IndexError in universal_parser.py:2730 while chunking",
        "failed at trovell/worker.py:42",
        "cannot open report.pdf",
        "cannot open report.pdf:3",
        "bad config settings.yaml and notes.md",
        "archive bundle.tar.gz is empty",
        "REPORT.PDF could not be read",
    ],
)
def test_source_locations_and_file_names_are_kept(text):
    assert sanitize_job_error(text) == text


def test_source_location_survives_alongside_a_real_host():
    out = sanitize_job_error("universal_parser.py:2730 failed talking to db.internal:5432")
    assert out == "universal_parser.py:2730 failed talking to [redacted-host]"


# -- 2. bare hostnames are redacted ------------------------------------------


@pytest.mark.parametrize(
    "host",
    [
        "db.internal",
        "DB.INTERNAL",
        "redis-1.cache.svc",
        "qdrant.local",
        "db.internal:5432",
        "example.com",
    ],
)
def test_bare_hostnames_are_redacted(host):
    out = sanitize_job_error(f"could not connect to {host}: Connection refused")
    assert host not in out
    assert out == "could not connect to [redacted-host]: Connection refused"


@pytest.mark.parametrize(
    "text",
    [
        "could not connect to [db.internal]",
        "host 'db.internal' refused",
        'host "db.internal", retrying',
        "db.internal.",
    ],
)
def test_bare_hostname_next_to_punctuation_is_redacted(text):
    assert "db.internal" not in sanitize_job_error(text)


def test_versions_and_short_abbreviations_are_not_hosts():
    text = "parser 1.2.3 failed, e.g. on page 2, i.e. empty"
    assert sanitize_job_error(text) == text


def test_unambiguous_host_shapes_are_still_redacted():
    for host in ("localhost:6333", "10.0.0.5", "10.0.0.5:5432", "admin@db.internal"):
        assert sanitize_job_error(f"to {host} refused") == "to [redacted-host] refused"


# -- type prefix and idempotence ---------------------------------------------


def test_exception_input_is_prefixed_with_its_type():
    assert sanitize_job_error(ValueError("bad page")) == "ValueError: bad page"
    assert sanitize_job_error(KeyError("k")) == "KeyError: 'k'"


class _EmptyError(Exception):
    pass


def test_exception_with_empty_message_is_just_its_type():
    assert sanitize_job_error(_EmptyError()) == "_EmptyError"
    assert sanitize_job_error(RuntimeError()) == "RuntimeError"


def test_string_input_is_not_prefixed():
    assert sanitize_job_error("bad payload: missing key") == "bad payload: missing key"


def test_resanitizing_does_not_duplicate_the_type_prefix():
    once = sanitize_job_error(RuntimeError("connect to db.internal failed at /srv/x"))
    assert once == "RuntimeError: connect to [redacted-host] failed at [redacted-path]"
    assert sanitize_job_error(once) == once
    assert sanitize_job_error(sanitize_job_error(once)) == once


def test_placeholders_are_unchanged_by_a_second_pass():
    text = "[redacted-url] [redacted-host] [redacted-path] [redacted-host]:12"
    assert sanitize_job_error(text) == text


# -- input cap before the regex passes ---------------------------------------


def test_huge_message_is_only_scanned_up_to_a_bounded_prefix():
    # The tail lies beyond max_chars * 100, so it is never scanned and
    # never stored. What is stored is capped and redacted as usual.
    text = "start /srv/secret " + "word " * 20_000 + " tailmarker db.internal"
    out = sanitize_job_error(text)
    assert len(out) <= 500
    assert out.startswith("start [redacted-path] word")
    assert "tailmarker" not in out


def test_scan_cut_does_not_split_a_url_and_leak_its_host():
    # A single URL that straddles the max_chars * 100 cut. Cutting it
    # mid-token would drop the scheme and leave the host behind.
    limit = 500 * 100
    prefix = "x" * (limit - 40) + " "
    text = prefix + "https://very-secret-host.example:6333/" + "p" * 200
    out = sanitize_job_error(text)
    assert "very-secret-host" not in out
    assert len(out) <= 500


def test_scan_cut_inside_one_unbroken_token_is_bounded():
    out = sanitize_job_error("y" * 200_000)
    assert len(out) <= 500


def test_multibyte_text_is_capped_by_characters():
    out = sanitize_job_error(RuntimeError("é中" * 300 + " db.internal"))
    assert len(out) <= 500
    assert out.startswith("RuntimeError: é中")


def test_zero_and_negative_caps_do_not_raise():
    assert sanitize_job_error("abc", max_chars=0) == ""
    assert sanitize_job_error("abc", max_chars=-5) == ""


# -- pipeline and worker store the same format -------------------------------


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


def test_pipeline_stores_exception_type_prefix():
    store = _FakeJobStore()
    with pytest.raises(ValueError):
        run_ingestion(
            job_id="job-p",
            doc_id="doc-p",
            file_bytes=b"hello",
            filename="doc.txt",
            mime_type="text/plain",
            parser=_FailingParser(ValueError("broken at universal_parser.py:2730")),
            embedder=None,
            db=None,
            job_store=store,
        )
    failed = [u for u in store.updates if u.get("status") == "failed"]
    assert failed[0]["error"] == "ValueError: broken at universal_parser.py:2730"


def test_no_readable_content_is_logged_once_as_a_warning(caplog):
    store = _FakeJobStore()
    exc = NoReadableContentError(
        "No readable text in scan.pdf", skipped_elements=1, skipped_reasons={"blank": 1}
    )
    with caplog.at_level(logging.DEBUG, logger="ingest.pipeline"):
        with pytest.raises(NoReadableContentError):
            run_ingestion(
                job_id="job-n",
                doc_id="doc-n",
                file_bytes=b"hello",
                filename="scan.pdf",
                mime_type="application/pdf",
                parser=_FailingParser(exc),
                embedder=None,
                db=None,
                job_store=store,
            )
    records = [r for r in caplog.records if "no readable content" in r.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.WARNING
    assert records[0].exc_info is None
    assert "No readable text in scan.pdf" in records[0].getMessage()


# -- HTTP: POST /ingest responses and GET /jobs/{id} -------------------------


LEAKY = (
    "failed talking to https://user:pw@qdrant.internal.example:6333/collections "
    "and db.internal while reading /srv/trovell/uploads/private.pdf"
)
SECRETS = (
    "user:pw",
    "qdrant.internal.example",
    "6333",
    "db.internal",
    "/srv/trovell/uploads/private.pdf",
)


@pytest.fixture
def api(monkeypatch, tmp_path):
    import trovell.main as main

    store = JobStore(db_path=str(tmp_path / "jobs.db"))
    monkeypatch.setattr(main, "job_store", store)
    yield main, store, TestClient(main.app)
    store.close()


def _post(client):
    return client.post("/ingest", files=[("files", ("a.pdf", PDF, "application/pdf"))])


def _only_job(store):
    jobs = store.list_jobs()
    assert len(jobs) == 1
    return jobs[0]["job_id"]


def _assert_no_secrets(text):
    for secret in SECRETS:
        assert secret not in text, text


def test_sync_500_response_is_sanitized(api, monkeypatch):
    main, _store, client = api

    def boom(*_args, **_kwargs):
        raise RuntimeError(LEAKY)

    monkeypatch.setattr(main, "run_ingestion", boom)
    res = _post(client)
    assert res.status_code == 500, res.text
    detail = res.json()["detail"]
    _assert_no_secrets(detail)
    assert detail.startswith("ingestion failed: RuntimeError: ")
    assert "[redacted-url]" in detail
    assert "[redacted-host]" in detail
    assert "[redacted-path]" in detail


def test_sync_422_response_is_sanitized_but_readable(api, monkeypatch):
    main, _store, client = api

    def unparseable(*_args, **_kwargs):
        raise ValueError("Could not parse the document: " + LEAKY)

    monkeypatch.setattr(main, "run_ingestion", unparseable)
    res = _post(client)
    assert res.status_code == 422, res.text
    detail = res.json()["detail"]
    _assert_no_secrets(detail)
    # Written for the uploader: no exception-type prefix is added.
    assert detail.startswith("Could not parse the document: ")
    assert not detail.startswith("ValueError")


def test_sync_422_plain_parse_message_is_unchanged(api, monkeypatch):
    main, _store, client = api

    def unparseable(*_args, **_kwargs):
        raise ValueError("No content parsed from report.pdf (page 3).")

    monkeypatch.setattr(main, "run_ingestion", unparseable)
    res = _post(client)
    assert res.status_code == 422, res.text
    assert res.json()["detail"] == "No content parsed from report.pdf (page 3)."


def test_get_job_serves_sanitized_error_with_type_prefix(api, monkeypatch):
    main, store, client = api

    def failing_parse(*_args, **_kwargs):
        raise RuntimeError(LEAKY + " at universal_parser.py:2730")

    monkeypatch.setattr(main.parser, "parse", failing_parse)
    res = _post(client)
    assert res.status_code == 500, res.text
    _assert_no_secrets(res.json()["detail"])

    job_id = _only_job(store)
    got = client.get(f"/jobs/{job_id}")
    assert got.status_code == 200, got.text
    body = got.json()
    assert body["status"] == "failed"
    error = body["error"]
    _assert_no_secrets(error)
    assert len(error) <= 500
    assert error.startswith("RuntimeError: ")
    assert "universal_parser.py:2730" in error
    # The same text is what the store holds.
    assert store.get(job_id)["error"] == error


def test_get_job_serves_sanitized_worker_style_error(api):
    _main, store, client = api
    store.create("w-1", "d-1")
    store.update("w-1", status="running")
    # The worker writes "ExcType: message"; the store sanitizes it as a
    # string and must not add a second prefix.
    store.update("w-1", status="failed", error="ConnectionError: " + LEAKY)
    body = client.get("/jobs/w-1").json()
    _assert_no_secrets(body["error"])
    assert body["error"].startswith("ConnectionError: failed talking to ")
    assert body["error"].count("ConnectionError") == 1


def test_get_job_unknown_id_is_404(api):
    _main, _store, client = api
    assert client.get(f"/jobs/missing-{time.time_ns()}").status_code == 404
