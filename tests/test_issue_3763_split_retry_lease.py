"""A backfill stopped before a split retry must give its lease back (#3763).

When the chunk model is replaced while a rejected request is being split, the run stops
before it sends the next piece. It still owns the backfill lease at that point, unlike a
run stopped at publication, where the publish transaction has already released it.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing

import pytest

from hermes_lcm import command
from hermes_lcm.vector_store import EmbeddingPublishOutcome, VectorStore
from tests.test_issue_3751_oversized_chunk_batch import (
    _OVERSIZED,
    _PROVIDERS,
    _inflight,
    _runner,
    _stored_ids,
)

pytestmark = pytest.mark.issue(3763)

_MESSAGES = ["alpha message.", _OVERSIZED, "charlie message."]


def _claim(engine):
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        row = conn.execute(
            "SELECT value FROM metadata WHERE key = ?", (command._EMBEDDING_BACKFILL_CLAIM_KEY,)
        ).fetchone()
    return None if row is None else row[0]


def _take_lease(engine, *, now):
    """Another worker acquires the lease; returns the stored claim."""
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        assert command._acquire_embedding_backfill_lease(conn, ttl_s=600, heartbeat_s=60, now=now)
    return _claim(engine)


def _switch_model(engine, provider_name):
    with closing(VectorStore(engine._store.db_path, config=engine._config)) as store:
        revision = "" if provider_name == "ollama" else "privacy:off"
        store.register_profile("other-model", provider_name, 2, revision=revision, task="chunk")


def _on_first_call(transport, action):
    """Run ``action`` while the first request is out."""
    reject = transport.reject

    def reject_after_action(inputs):
        if len(transport.calls) == 1:
            action()
        return reject(inputs)

    transport.reject = reject_after_action


def _run(engine, *, incremental):
    return command._chunk_backfill_run(
        engine._config, engine._store.db_path, apply=True, limit=2000,
        retry_uncertain=False, policy="conversational", confirm_raw_text=True,
        incremental=incremental,
    )


_MODES = pytest.mark.parametrize("incremental", [False, True], ids=["manual", "automatic"])


@_PROVIDERS
@_MODES
def test_next_backfill_starts_at_once_after_a_model_change_in_a_split_retry(
    tmp_path, monkeypatch, provider_name, incremental,
):
    engine, chunks, transport = _runner(tmp_path, monkeypatch, provider_name, _MESSAGES)
    _on_first_call(transport, lambda: _switch_model(engine, provider_name))

    first = _run(engine, incremental=incremental)

    assert first["stop_reason"] == "identity_superseded"
    assert len(transport.calls) == 1
    assert _inflight(engine) == 0

    # The next run resolves the endpoint for the new model.
    command.resolve_provider()._model_id = "other-model"
    second = _run(engine, incremental=incremental)

    assert not isinstance(second, str), second
    assert second["model"] == "other-model"
    oversized = {chunk_id for chunk_id, text in chunks.items() if text == _OVERSIZED}
    assert _stored_ids(engine) == set(chunks) - oversized
    assert _claim(engine) is None


@_MODES
def test_a_lease_taken_over_during_a_split_retry_is_left_alone(tmp_path, monkeypatch, incremental):
    engine, _chunks, transport = _runner(tmp_path, monkeypatch, "openai-compatible", _MESSAGES)
    successor = []

    def switch_and_take_over():
        _switch_model(engine, "openai-compatible")
        # The lease lapsed while the request was out, and another worker took it.
        successor.append(_take_lease(engine, now=time.time() + 3600))

    _on_first_call(transport, switch_and_take_over)

    _run(engine, incremental=incremental)

    assert len(transport.calls) == 1
    assert successor[0] is not None
    assert _claim(engine) == successor[0]


@_MODES
def test_a_lease_released_by_publication_is_not_released_again(tmp_path, monkeypatch, incremental):
    engine, _chunks, transport = _runner(
        tmp_path, monkeypatch, "openai-compatible", ["alpha message.", "charlie message."],
    )
    _on_first_call(transport, lambda: _switch_model(engine, "openai-compatible"))
    publish = VectorStore.publish_chunk_embedding_batch_under_lease
    successor = []

    def publish_then_hand_over(self, rows, **kwargs):
        results = publish(self, rows, **kwargs)
        assert results[-1].outcome is EmbeddingPublishOutcome.IDENTITY_SUPERSEDED
        # Publication released the lease, so another worker can start at once.
        successor.append(_take_lease(engine, now=time.time()))
        return results

    monkeypatch.setattr(VectorStore, "publish_chunk_embedding_batch_under_lease", publish_then_hand_over)

    report = _run(engine, incremental=incremental)

    assert report["stop_reason"] == "identity_superseded"
    assert successor[0] is not None
    assert _claim(engine) == successor[0]
