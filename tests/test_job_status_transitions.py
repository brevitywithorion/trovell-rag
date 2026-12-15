"""
test_job_status_transitions.py

Issue #118 — `JobStore.update` wrote whatever status it was given, so
a completed job could go back to `running`.

The legal transitions live in `trovell.job_store.ALLOWED_TRANSITIONS`.
This file walks every one of them, checks the illegal ones are
rejected, and checks that a rejected transition writes *nothing* — not
the status, and not the other columns that came with it.
"""

from __future__ import annotations

import pytest

from trovell.job_store import (
    ALLOWED_TRANSITIONS,
    STATUS_COMPLETE,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_RUNNING,
    JobStore,
)


@pytest.fixture
def store(tmp_path):
    s = JobStore(db_path=str(tmp_path / "jobs.db"))
    yield s
    s.close()


def _set_status(store: JobStore, job_id: str, status: str) -> None:
    """Put a job into a given state, bypassing `update`.

    Only the test setup needs this: `update` is the thing under test,
    so it cannot also be the thing that sets up the starting state.
    """
    store._conn.execute(
        "UPDATE jobs SET status = ? WHERE job_id = ?", (status, job_id)
    )


# ---------------------------------------------------------------------------
# The legal transitions, one test each.
# ---------------------------------------------------------------------------


def test_pending_to_running_is_applied(store):
    store.create("j1", "doc-1")
    store.update("j1", status=STATUS_RUNNING)
    assert store.get("j1")["status"] == STATUS_RUNNING


def test_running_to_complete_is_applied(store):
    store.create("j1", "doc-1")
    _set_status(store, "j1", STATUS_RUNNING)
    store.update("j1", status=STATUS_COMPLETE)
    assert store.get("j1")["status"] == STATUS_COMPLETE


def test_running_to_failed_is_applied(store):
    store.create("j1", "doc-1")
    _set_status(store, "j1", STATUS_RUNNING)
    store.update("j1", status=STATUS_FAILED)
    assert store.get("j1")["status"] == STATUS_FAILED


def test_running_to_running_is_applied(store):
    # The worker claims a job (which writes `running`) and the ingest
    # then re-asserts the same status. That is not a transition.
    store.create("j1", "doc-1")
    _set_status(store, "j1", STATUS_RUNNING)
    store.update("j1", status=STATUS_RUNNING)
    assert store.get("j1")["status"] == STATUS_RUNNING


def test_running_to_pending_is_applied(store):
    # A stale claim is released back to the queue.
    store.create("j1", "doc-1")
    _set_status(store, "j1", STATUS_RUNNING)
    store.update("j1", status=STATUS_PENDING)
    assert store.get("j1")["status"] == STATUS_PENDING


# ---------------------------------------------------------------------------
# The illegal ones.
# ---------------------------------------------------------------------------


def test_complete_to_running_is_rejected(store):
    store.create("j1", "doc-1")
    _set_status(store, "j1", STATUS_COMPLETE)
    with pytest.raises(ValueError) as excinfo:
        store.update("j1", status=STATUS_RUNNING)
    assert "complete" in str(excinfo.value)
    assert store.get("j1")["status"] == STATUS_COMPLETE


def test_failed_to_pending_is_rejected(store):
    store.create("j1", "doc-1")
    _set_status(store, "j1", STATUS_FAILED)
    with pytest.raises(ValueError):
        store.update("j1", status=STATUS_PENDING)
    assert store.get("j1")["status"] == STATUS_FAILED


def test_pending_to_complete_is_rejected(store):
    # A job that never ran cannot be complete.
    store.create("j1", "doc-1")
    with pytest.raises(ValueError):
        store.update("j1", status=STATUS_COMPLETE)
    assert store.get("j1")["status"] == STATUS_PENDING


def test_an_unknown_status_is_rejected(store):
    store.create("j1", "doc-1")
    with pytest.raises(ValueError):
        store.update("j1", status="done")
    assert store.get("j1")["status"] == STATUS_PENDING


def test_a_rejected_transition_writes_nothing(store):
    # The status is not applied — and neither is anything else that
    # came with it.
    store.create("j1", "doc-1")
    _set_status(store, "j1", STATUS_COMPLETE)
    with pytest.raises(ValueError):
        store.update("j1", status=STATUS_RUNNING, chunks_written=42)
    row = store.get("j1")
    assert row["status"] == STATUS_COMPLETE
    assert row["chunks_written"] is None


# ---------------------------------------------------------------------------
# The map itself.
# ---------------------------------------------------------------------------


def test_every_transition_in_the_map_is_accepted(store):
    # Walk the documented map: every pair it lists must be applied.
    n = 0
    for current, targets in ALLOWED_TRANSITIONS.items():
        for target in targets:
            n += 1
            job_id = f"j{n}"
            store.create(job_id, "doc-1")
            _set_status(store, job_id, current)
            store.update(job_id, status=target)
            assert store.get(job_id)["status"] == target, (
                f"{current} -> {target} is in the map but was refused"
            )


def test_the_map_is_the_documented_machine(store):
    # The terminal states have no way out, and every status is known.
    assert ALLOWED_TRANSITIONS[STATUS_COMPLETE] == frozenset()
    assert ALLOWED_TRANSITIONS[STATUS_FAILED] == frozenset()
    assert ALLOWED_TRANSITIONS[STATUS_PENDING] == frozenset({STATUS_RUNNING})
    assert ALLOWED_TRANSITIONS[STATUS_RUNNING] == frozenset({
        STATUS_PENDING, STATUS_RUNNING, STATUS_COMPLETE, STATUS_FAILED,
    })
    assert set(ALLOWED_TRANSITIONS) == {
        STATUS_PENDING, STATUS_RUNNING, STATUS_COMPLETE, STATUS_FAILED,
    }


def test_a_job_that_does_not_exist_is_not_a_transition(store):
    # `update` on an unknown job writes nothing; that is not a status
    # transition, so it must not raise.
    store.update("no-such-job", status=STATUS_RUNNING)
    assert store.get("no-such-job") is None
