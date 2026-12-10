import sqlite3
import sys
from collections import namedtuple
from contextlib import closing
from importlib import import_module
from types import ModuleType, SimpleNamespace

import pytest

from bench.instruments.quick_card import overlay, p2, run

Entry = namedtuple("Entry", "ref is_descriptor")
NewRow = namedtuple("NewRow", "index")
Descriptor = namedtuple("Descriptor", "view_seq output_index")


def test_plan_resolves_only_this_calls_new_rows_and_preserves_descriptor():
    classifier = SimpleNamespace(NewRow=NewRow)
    plan = SimpleNamespace(entries=[
        Entry(Descriptor(4, 0), True), Entry(NewRow(1), False),
        Entry(NewRow(2), False), Entry(38, False),
    ])
    vector = overlay.resolved_entries(
        classifier, plan, {1: 9}, {9: 29, 10: 30},
        [{"view_seq": 4, "output_index": 0, "emission_id": 58}],
    )
    assert vector == (Entry(58, True), Entry(29, False), Entry(None, False), Entry(38, False))
    assert overlay.retained_entry(Entry(None, False), vector[0]) == Entry(58, True)


def test_retention_uses_exact_position_then_unique_digest():
    row = {"role": "user", "content": "same"}
    twin = row.copy()
    unique = row | {"content": "unique"}
    modified = row | {"content": "before"}
    source = overlay.source_vector([row, twin, unique, modified])
    modified["content"] = "after"
    output = overlay.source_vector([twin, row.copy(), unique.copy(), modified])
    assert list(overlay.source_positions(source, output)) == [1, None, 2, None]
    assert list(overlay.source_positions(overlay.source_vector([row]),
                                         overlay.source_vector([row.copy(), twin]))) == [None, None]
    assert overlay.retained_entry(Entry(None, False), None) == Entry(None, False)


def test_divergence_keeps_first_view_and_quarantines_later_counts():
    observer = overlay.Overlay()
    rows = [SimpleNamespace(verdict=verdict, reason=None) for verdict in ("new", "replay")]
    first = observer.event("ingest", 2)
    observer.compare(first, rows, {1: 9}, 0)
    second = observer.event("ingest", 2)
    observer.compare(second, rows, {0: 10}, 0)

    card = observer.result({"neutral": True})
    assert first["disagreements"] == [
        {"index": 0, "p2": "new", "engine": "known"},
        {"index": 1, "p2": "replay", "engine": "stored"},
    ]
    assert card["totals"]["divergence_affected"] == 1
    assert card["totals"]["both_new"] == card["totals"]["both_known"] == 0
    assert card["totals"]["p2_new_engine_known"] == card["totals"]["p2_known_engine_stored"] == 1
    assert card["views"] == card["head_rules"]["unclassified"] == 2


def test_empty_fallback_counts_only_on_column_access():
    event = {}
    emission = overlay.Emission({"next_occ_id": None}, event)
    assert event == {}
    assert emission["next_occ_id"] is None
    assert event == {"next_occ_fallback_empty": 1}


def test_ingest_commit_cannot_resolve_new_rows_from_an_earlier_call(monkeypatch, tmp_path):
    db = tmp_path / "store.db"
    observer = overlay.Overlay()
    observer.classifier = SimpleNamespace(NewRow=NewRow)
    snap = SimpleNamespace(lineage="L", emissions=[], bindings={28: {"store_id": 8}, 29: {"store_id": 9}})
    monkeypatch.setattr(observer, "snapshot", lambda *_: snap)
    monkeypatch.setattr(observer, "sequence", lambda _: 0)
    rows = [SimpleNamespace(verdict="new", reason=None)] * 2
    plan = SimpleNamespace(entries=[Entry(NewRow(i), False) for i in range(2)])
    result = SimpleNamespace(lineage="L", writes=plan, rows=rows)
    monkeypatch.setattr(observer, "classify", lambda *args: (result, overlay.source_vector(args[-1])))

    def ingest(messages):
        callbacks = []
        engine._ingest_messages_transaction(messages, callbacks, prepared={"stored_at": {0: 8, 1: 9}})
        with conn:
            conn.execute("INSERT INTO messages VALUES (9, 'C', 'S')")
        for callback in callbacks:
            callback()
        return messages

    engine = SimpleNamespace(_config=SimpleNamespace(database_path=db), _conversation_id="C", _session_id="S",
                             _ingest_messages=ingest, _ingest_messages_transaction=lambda *_, **kw: None, compress=None)
    with closing(sqlite3.connect(db)) as conn:
        with conn:
            conn.execute("CREATE TABLE messages (store_id INTEGER, conversation_id TEXT, session_id TEXT)")
            conn.execute("INSERT INTO messages VALUES (8, 'C', 'S')")
        observer.attach(engine)
        messages = [{"content": "earlier row"}, {"content": "new row"}]
        assert engine._ingest_messages(messages) is messages
    assert observer.records["L"][-1]["entries"] == (Entry(None, False), Entry(29, False))
    assert observer.turns[0]["both_new"] == observer.turns[0]["p2_new_engine_known"] == 1


def test_descriptor_survives_build_handoff_and_reaches_classifier_snapshot(monkeypatch, tmp_path):
    # Load the product codec without installing a host or replacing its package in other tests.
    package = ModuleType("_quick_card_test_tree")
    package.__path__ = [str(run.rt.REPO)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    ledger = import_module(f"{package.__name__}.ingest_ledger")
    descriptor = ledger.ViewEntry(b"d" * 16, None, None, 58, True)
    emission = {"view_seq": 4, "eligible": True}
    snap = SimpleNamespace(lineage="L", salt=b"test", emissions=[emission])
    expected_chain = ledger.prefix_chain(snap.salt, (descriptor,))

    def classify(_, snapshot, oracle, **kwargs):
        record, = snapshot.records
        assert record["kind"] == "emission" and record["eligible"] and record["view_seq"] == 4
        assert record["entries"] == (descriptor,) and record["prefix_chain"] == expected_chain
        return SimpleNamespace(head=SimpleNamespace(kind="h1"), run=object())

    classifier = SimpleNamespace(EngineOracle=lambda _: SimpleNamespace(store=SimpleNamespace(_conn=None)),
                                 build_view=lambda *_, **kw: [], classify=classify)
    monkeypatch.setattr(overlay, "import_module", lambda name: ledger if name.endswith("ledger") else classifier)

    def build(args, observation):
        assert args.build_only and args.restart_clearing == "host"
        observation.overlay.remember(snap, "emission", (descriptor,), 4, emission=True)
        return {"p2_observations": observation.state()}

    def launch(command, *, check):
        assert check and command[2:4] == ["-m", "bench.instruments.quick_card.run"]
        assert run.main(command[4:]) == 0

    monkeypatch.setattr(run, "run", build)
    monkeypatch.setattr(run.subprocess, "run", launch)
    args = SimpleNamespace(build_tree=".", config="prep", shape="aligned", screenshot_turns=(), inject=None,
                           smoke=False, soft_seconds=None, p2_shadow=False, p2_overlay=True,
                           p2_overlay_fault=False, p2_baseline=False, turns_given=False, restart_after_given=False,
                           restart_form="kit", restart_clearing="host", same_reply=False, leading_system=False)
    handoff = run.build_in_subprocess(args, tmp_path)
    observation = p2.Observation(False)
    observation.overlay = observer = overlay.Overlay()
    observation.extend(handoff["p2_observations"])
    monkeypatch.setattr(observer, "snapshot", lambda *_: snap)
    event = observer.event("ingest", 0)
    observer.classify(event, None, [])
    assert event["head_rule"] == "h1"


def test_sanitize_only_compaction_keeps_the_two_real_emission_records(monkeypatch, tmp_path):
    observer = overlay.Overlay()
    db = tmp_path / "store.db"
    with closing(sqlite3.connect(db)):
        pass
    engine = SimpleNamespace(_config=SimpleNamespace(database_path=db), _emission_handle=None)
    snap = SimpleNamespace(lineage="L", salt=b"test", emissions=[])
    monkeypatch.setattr(observer, "snapshot", lambda *_: snap)
    monkeypatch.setattr(observer, "sequence", lambda _: 2)
    row = SimpleNamespace(index=0, identity_digest=b"d", stamp_digest=None, uidset_digest=None)
    observer.classifier = SimpleNamespace(build_view=lambda *_, **kw: [row])
    observer.ledger = SimpleNamespace(ViewEntry=lambda *_: Entry(None, False))
    observer.remember(snap, "emission", (), 1, emission=True)
    observer.remember(snap, "emission", (), 2, emission=True)
    returned = [{"content": "sanitized"}]
    event = observer.event("emission") | {"unresolved_retained": 0}
    assert observer.finish_compress(event, engine, (2, overlay.source_vector(returned)), returned)
    assert [r["view_seq"] for r in observer.records["L"]] == [1, 2]
    snap.emissions = [{"view_seq": 3, "output_index": 0}]
    assert observer.finish_compress(event, engine, (2, overlay.source_vector(returned)), returned) is False


@pytest.mark.parametrize("reason", ["hook_error", "ingest_raised", "early_return"])
def test_session_start_ingest_gap_marks_later_views_and_no_view_is_ignored(monkeypatch, reason):
    observer = overlay.Overlay(fault=reason == "hook_error")
    messages = [{"content": "start"}]
    started = False

    def ingest(incoming, *, no_view=False):
        if no_view or started or reason != "early_return":
            callbacks = []
            engine._ingest_messages_transaction(incoming, callbacks, prepared={})
            for callback in callbacks:
                callback()
            if not (no_view or started) and reason == "ingest_raised":
                raise ValueError("after commit")
        return incoming

    def start(*args, **kwargs):
        engine._ingest_messages(messages, no_view=True)
        if reason == "ingest_raised":
            with pytest.raises(ValueError, match="after commit"):
                engine._ingest_messages(messages)
        else:
            engine._ingest_messages(messages)

    engine = SimpleNamespace(_ingest_messages=ingest, on_session_start=start,
                             _ingest_messages_transaction=lambda *_, **kw: None, compress=None)
    monkeypatch.setattr(observer, "before_ingest", lambda *_: (object(), 0))
    monkeypatch.setattr(observer, "finish_ingest", lambda _, __, observed, inserted, ___:
                        observed is not None and inserted is not None)
    kit = {"target": dict(session_id="S", conversation_id="C", platform="test", context_length=100)}
    with observer.installed():
        assert run.rt.engine(SimpleNamespace(LCMEngine=lambda **kw: engine), None, kit, ".") is engine
        started = True
        observer.fault = False
        assert engine._ingest_messages(messages) is messages
    first, second = observer.turns
    assert first["skip_reason"] == reason and first["divergence_affected"] == 0
    assert "skip_reason" not in second and second["divergence_affected"] == 1
    assert observer.result({})["totals"]["skipped_views"] == 1


@pytest.mark.parametrize("stage", ["before_compress", "finish_compress"])
def test_compaction_hook_gap_marks_later_ingest_views(monkeypatch, stage):
    observer = overlay.Overlay()
    messages = [{"content": "fresh row"}]

    def fail(*args):
        raise ValueError("compaction observer failed")

    def finish_ingest(event, *_):
        observer.compare(event, [SimpleNamespace(verdict="new", reason=None)], {0: 1}, 0)
        return True

    engine = SimpleNamespace(_ingest_messages=lambda rows: rows,
                             _ingest_messages_transaction=lambda: None, compress=lambda rows: rows)
    monkeypatch.setattr(observer, "before_ingest", lambda *_: (object(), 0))
    monkeypatch.setattr(observer, "finish_ingest", finish_ingest)
    monkeypatch.setattr(observer, "before_compress", lambda *_: (0, ()))
    monkeypatch.setattr(observer, "finish_compress", lambda *_: True)
    monkeypatch.setattr(observer, stage, fail)
    observer.attach(engine)

    assert engine._ingest_messages(messages) is messages
    assert engine.compress(messages) is messages
    assert engine._ingest_messages(messages) is messages
    assert engine._ingest_messages(messages) is messages

    first, emission, *later = observer.turns
    assert first["both_new"] == 1
    assert emission["skipped_views"] == 1 and emission["skip_reason"] == "compress_hook_error"
    assert all(view["divergence_affected"] == 1 and view["error"] == 0 for view in later)
    assert all(not any(view[bucket] for bucket in p2.BUCKETS) for view in later)
