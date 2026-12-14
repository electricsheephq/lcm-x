"""Ingest's frozen observable protocol and independent observer inventory."""
from __future__ import annotations

import json
import hashlib
import re
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest

from tests.behaviour import ingest_trace_harness as harness
from tests.behaviour.frontier_observer import REFUSED_INPUT
from tests.behaviour.ingest_trace_harness import (
    GOLDEN, OBSERVED_ATTRIBUTES, SCENARIOS, TRACE_GUIDANCE, IngestCanonical,
    engine_attributes, engine_module, first_difference, observe,
    install_clock, reopen, search_observation, snapshot,
)
from tests.behaviour.reconcile_trace_harness import ATTEMPT_ATTRIBUTES
from tests.harness import engine_context, pin_char_counter


@pytest.mark.parametrize("case", SCENARIOS, ids=lambda case: case.name)
def test_ingest_golden(case: Any, tmp_path: Path) -> None:
    # #2293 M5: BEGIN moves to the first write; evidence savepoints are issued only once the lock is held.
    # T1-18 admits six held-lock discarded passes; T1-28 admits fault-keyed poison reruns (durable: one; prematch: two outer attempts).
    # #2293 step 1, M2: remove repeated folded-tail reads within an ingest attempt; protected events stay identical.
    # #2293 N1: the identity-anchor presence check is skipped when it has no call or result row and no rewrite to
    # check, so its predecessor, sizing and tail reads leave three scenarios; every other event is unchanged.
    # #2293 R3l: after an implicit BEGIN already spent the busy budget, admission rechecks the lock with busy_timeout 0
    # and restores it, so the two lock scenarios gain three PRAGMA busy_timeout events; every other event is unchanged.
    # P1b-1 regeneration moves BEGIN before classification, collapses evidence
    # commits into one, and moves cache observations after COMMIT. Fail-open
    # faults roll back their savepoint; escaping faults roll back the ingest.
    # #1674 adds the pre-write UID lookups and skips the known, re-stamped occurrence.
    expected: dict[str, list[str]] = json.loads(GOLDEN.read_text())
    payloads: list[str] = []
    actual = observe(case, tmp_path, payloads=payloads)
    difference = first_difference(expected[case.name], actual)
    cache_diagnostics = []
    if difference is not None:
        (tmp_path / "actual-payload.json").write_text(json.dumps(payloads, ensure_ascii=False))
        for payload in payloads:
            stage, marker, data = payload.partition("attr _no_progress_public_rows ")
            if marker and isinstance(cache := json.loads(data), dict):
                entries = {}
                for key, value in cache.items():
                    label = key if re.fullmatch(r"(?:retained-message|message|cached-occurrence)-\d+", key) else "<unlabelled>"
                    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"))
                    entries[label] = dict(sha12=hashlib.sha256(encoded.encode()).hexdigest()[:12],
                                         fields=len(value) if isinstance(value, dict) else 0, chars=len(encoded))
                cache_diagnostics.append(dict(stage=stage, entries=entries))
    assert difference is None, f"{case.name}: {difference}\n{TRACE_GUIDANCE}\ncache-metadata: {json.dumps(cache_diagnostics, sort_keys=True)}"


def test_observer_completeness(tmp_path: Path) -> None:
    discovered, methods = engine_attributes(Path(engine_module.__file__).parent)
    assert "_ingest_messages" in methods
    unobserved = discovered - OBSERVED_ATTRIBUTES - ATTEMPT_ATTRIBUTES
    assert not unobserved, f"Unobserved engine state: {sorted(unobserved)}"
    assert "_ingest_cursor" in discovered
    assert REFUSED_INPUT in discovered
    assert "_identity_anchor_commit" in methods
    # The closure follows a future extracted phase and that phase's helper.
    (tmp_path / "engine.py").write_text(
        "class LCMEngine:\n"
        " def _ingest_messages(self): return self._moved_phase()\n"
        " def _moved_phase(self): return self._helper()\n"
        " def _helper(self): return self._trace_inventory_probe\n")
    extra, reachable = engine_attributes(tmp_path)
    assert extra == {"_trace_inventory_probe"}
    assert reachable == {"_ingest_messages", "_moved_phase", "_helper"}
    assert not extra <= OBSERVED_ATTRIBUTES


def test_fixture_scenario_inventory_and_size() -> None:
    data: dict[str, list[str]] = json.loads(GOLDEN.read_text())
    names = [case.name for case in SCENARIOS]
    assert len(names) == 202
    assert len(names) == len(set(names))
    assert set(data) == set(names), TRACE_GUIDANCE
    # Initial, next and cold ingests now each retain their full observer stream.
    # Owned evidence savepoints enlarge the complete observer stream (round up to 100,000 bytes).
    # P1b-2b's shadow-ledger SQL adds about 140,000 bytes (4,138,779 in all; largest trace 46,288).
    # P1f's adopted attempt adds the transaction-start salt/lineage prelude (no outcome delta).
    # P1g adds the indexed lag probe, conditional store mark and nested exact rebind stream.
    assert GOLDEN.stat().st_size <= 4_500_000
    assert all(len(json.dumps(trace).encode()) <= 52_000 for trace in data.values())


def test_snapshot_rejects_mismatched_binding_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin_char_counter(monkeypatch)
    install_clock(monkeypatch)
    with engine_context(tmp_path, window=200000, embeddings_enabled=False) as engine:
        engine._db_path = tmp_path / "wrong-profile.db"
        with pytest.raises(AssertionError, match="storage binding path differs from open store"):
            snapshot(engine, IngestCanonical(tmp_path, []))


def test_first_divergence() -> None:
    assert first_difference(["BEGIN", "row", "COMMIT"], ["BEGIN", "row", "ROLLBACK"]) == (
        "first divergence event 2: expected 'COMMIT', got 'ROLLBACK'")
    assert first_difference(["row"], []) == "first divergence event 0: expected 'row', got '<end>'"
    assert first_difference([], []) is None


def test_occurrence_uids_and_structured_payload_bytes_stay_distinct(tmp_path: Path) -> None:
    canonical = IngestCanonical(tmp_path, [])
    first = {"role": "user", "content": {"mtime_ns": 100, "message_uid": "nested"},
             "message_uid": "12345678123412341234123456789abc", "timestamp": 10.}
    second = {**first, "message_uid": "fedcba9876543210fedcba9876543210"}
    assert canonical.value(first) != canonical.value(second)
    assert canonical.value(first)["content"] == first["content"]
    assert canonical.value({"content": "mtime_ns=123"}) == {"content": "mtime_ns=123"}
    assert canonical.value(first) != canonical.value({**first, "timestamp": 11.})
    replay = canonical.value(("S", "C", "sandbox-digest-a"), "_no_progress_replay")
    assert replay == canonical.value(("S", "C", "sandbox-digest-a"), "_no_progress_replay")
    assert replay != canonical.value(("S", "C", "sandbox-digest-b"), "_no_progress_replay")
    assert canonical.value({id(first): first}, "_no_progress_public_rows") == {
        "cached-occurrence-0": canonical.value(first)}


def test_search_observation_detects_unindexed_ingest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin: Any = pin_char_counter
    context: Any = engine_context
    pin(monkeypatch)
    install_clock(monkeypatch)
    with context(tmp_path, window=200000, conversation_id="trace-conversation", embeddings_enabled=False) as engine:
        first = [{"role": "user", "content": "indexed trace observation"}]
        engine._ingest_messages(first)
        assert search_observation(engine, first) == [[first[0]["content"], [[1, "S", first[0]["content"]]]]]
        # A real SQLite trigger failure leaves durable bytes but no FTS entry.
        engine._store._conn.execute("DROP TRIGGER msg_fts_insert")
        missing = {"role": "user", "content": "unindexed distinct needle"}
        engine._ingest_messages([*first, missing])
        observations = dict(search_observation(engine, [missing]))
        assert engine._store.get_session_count("S") == 2
        assert observations[missing["content"]] == []


def test_reopen_discards_instance_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin: Any = pin_char_counter
    context: Any = engine_context
    pin(monkeypatch)
    install_clock(monkeypatch)
    with context(tmp_path, window=200000, conversation_id="trace-conversation", embeddings_enabled=False) as old, ExitStack() as engines:
        old._host_uid_lineage_cache = {"stale": True}
        old._host_uid_counters = {"stale": 7}
        old._engine_uids_pending = {"stale": True}
        fresh = reopen(old, tmp_path, engines)
        assert fresh is not old
        assert fresh._config is old._config
        for name in ("_host_uid_lineage_cache", "_host_uid_counters", "_engine_uids_pending"):
            assert "stale" not in getattr(fresh, name, {})


def test_snapshot_keeps_labelled_messages_alive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin: Any = pin_char_counter
    context: Any = engine_context
    pin(monkeypatch)
    install_clock(monkeypatch)
    with context(tmp_path, window=200000, embeddings_enabled=False) as engine:
        message = {"role": "assistant", "content": "retained identity"}
        engine._last_active_replay_messages = [message]
        canonical = IngestCanonical(tmp_path, [])
        snapshot(engine, canonical)
        engine._last_active_replay_messages = []
        assert canonical.retained_messages[id(message)] is message


def test_copy_return_observer_retains_replaced_owners(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    owners = {}
    harness.retain_replay_copy_owners(monkeypatch, owners)
    with engine_context(tmp_path, window=200000, embeddings_enabled=False) as engine:
        def copy_occurrence(content):
            rows = engine._copy_active_replay_messages_preserving_generated_ids([
                {"role": "assistant", "content": content}])
            return id(rows[0])

        first = copy_occurrence("first synthetic occurrence")
        second = copy_occurrence("second synthetic occurrence")
        assert first != second
        assert owners[first]["content"] == "first synthetic occurrence"
        assert owners[second]["content"] == "second synthetic occurrence"
        assert set(engine._no_progress_public_rows) == {second}


@pytest.mark.parametrize("name", [case.name for case in SCENARIOS if case.shape == "uid"])
def test_uid_scenarios_bind_durable_rows(name: str, tmp_path: Path) -> None:
    payloads: list[str] = []
    observe(next(case for case in SCENARIOS if case.name == name), tmp_path, payloads=payloads)
    state = json.loads(next(event.removeprefix("state-after ") for event in payloads
                            if event.startswith("state-after ")))
    bindings = state["tables"]["host_uid_bindings"]
    assert len(bindings) == (1 if name == "uid-bindings-new" else 4)
    assert all(row[3] == "canonical" for row in bindings)
    assert state["_host_uid_counters"]["unbound.agree_new"] == len(bindings)
    skipped = {key: count for key, count in state["_host_uid_counters"].items() if key.startswith("skipped.")}
    # #1674 leaves the four canonical bindings intact and suppresses one write after capture.
    assert skipped == ({"skipped.not_stored": 1} if name == "uid-bindings-new-occurrence" else {})


@pytest.mark.parametrize("damage", ["truncate", "delete"])
def test_payload_observation_detects_damaged_externalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    pin: Any = pin_char_counter
    context: Any = engine_context
    pin(monkeypatch)
    install_clock(monkeypatch)
    with context(tmp_path, window=200000, conversation_id="trace-conversation", embeddings_enabled=False,
                 large_output_externalization_enabled=True, large_output_externalization_threshold_chars=100,
                 large_output_active_replay_stubbing_enabled=True,
                 large_output_active_replay_stub_threshold_tokens=10,
                 large_output_externalization_path=str(tmp_path / "home" / "payloads")) as engine:
        incoming = [{"role": "tool", "tool_call_id": "call-1", "content": "durable output words " * 100}]
        engine._ingest_messages(incoming)
        canonical = IngestCanonical(tmp_path, incoming)
        before = canonical.value(harness.payload_observation(engine))
        assert len(before) == 1
        entry = before[0]
        path = tmp_path / "home" / "payloads" / entry["ref"]
        raw = path.read_bytes()
        assert entry["exists"] is True
        assert entry["bytes"] == len(raw)
        assert entry["sha256"] == hashlib.sha256(raw).hexdigest()
        assert entry["read"]["content"] == incoming[0]["content"]
        assert entry["read"]["content_truncated"] is False
        if damage == "truncate":
            path.write_bytes(b"{")
        else:
            path.unlink()
        after = canonical.value(harness.payload_observation(engine))
        assert after != before
        assert after[0]["ref"] == entry["ref"]
        assert after[0]["exists"] is (damage == "truncate")
        assert after[0]["bytes"] == (1 if damage == "truncate" else None)
        assert "error" in after[0]["read"]
        with ExitStack() as engines:
            fresh = reopen(engine, tmp_path, engines)
            assert canonical.value(harness.payload_observation(fresh)) == after


@pytest.mark.parametrize("name", [case.name for case in SCENARIOS if case.shape == "tool-stub"])
def test_externalized_manifest_recorded_after_ingest_and_cold_reopen(name: str, tmp_path: Path) -> None:
    payloads: list[str] = []
    observe(next(case for case in SCENARIOS if case.name == name), tmp_path, payloads=payloads)
    for label in ("payloads-after", "payloads-cold"):
        manifest = json.loads(next(event.removeprefix(label + " ") for event in payloads
                                   if event.startswith(label + " ")))
        assert len(manifest) == (2 if name in {"tool-stub-pair", "tool-stub-host-held"} else 1)
        assert all(entry["exists"] and entry["bytes"] > 0 and len(entry["sha256"]) == 64
                   and entry["read"]["content"] for entry in manifest)


def test_reopen_preserves_bound_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin: Any = pin_char_counter
    context: Any = engine_context
    pin(monkeypatch)
    install_clock(monkeypatch)
    with context(tmp_path, window=131072, platform="cli", conversation_id="bound-conversation",
                 embeddings_enabled=False) as old, ExitStack() as engines:
        old._ingest_messages([{"role": "user", "content": "before reopen"}])
        fresh = reopen(old, tmp_path, engines)
        fresh._ingest_messages([{"role": "user", "content": "after reopen"}])
        rows = fresh._store.get_session_messages("S")
        assert len(rows) == 2
        assert rows[0]["source"] == rows[1]["source"] == "cli"
        assert fresh._conversation_id == "bound-conversation"
        assert fresh.context_length == 131072


def test_sequence_rotation_cold_row_stays_in_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = harness.reopen

    def reopen_with_cold_row(engine: Any, root: Path, engines: ExitStack) -> Any:
        fresh = original(engine, root, engines)
        fresh._ingest_messages([{"role": "user", "content": "cold-phase row"}])
        return fresh

    monkeypatch.setattr(harness, "reopen", reopen_with_cold_row)
    payloads: list[str] = []
    observe(next(case for case in SCENARIOS if case.name == "sequence-rotation"), tmp_path, payloads=payloads)
    state = json.loads(next(event.removeprefix("cold-state ") for event in payloads
                            if event.startswith("cold-state ")))
    rows = [row for row in state["tables"]["messages"] if row[5] == "cold-phase row"]
    assert len(rows) == 1
    assert rows[0][1] == "child"
    assert state["_session_id"] == "child"
