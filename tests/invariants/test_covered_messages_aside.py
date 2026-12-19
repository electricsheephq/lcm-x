"""Same-pass selection behind old rows already represented in the DAG (I1, I2, I11)."""

from copy import deepcopy
import gzip
import hashlib
import json
import logging
from pathlib import Path
import sqlite3

from hermes_lcm.escalation import SweepBudgetExhausted

import pytest

import hermes_lcm.engine as lcm_engine
from hermes_lcm.engine import _summary_part_text
from hermes_lcm.emission_projection import _emission_identity, _finalize_emission_descriptors
from hermes_lcm.tokens import count_messages_tokens
from tests.invariants.test_issue_2815_uid_restart import _open
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _covered, _rows, _stage
from tests.test_issue_581_582_store_complete_survival import summaries as summaries


def _user(text, n, *, uid=True):
    return {"role": "user", "content": text, "timestamp": 1000.0 + n,
            **({"message_uid": f"u{n}"} if uid else {})}


def _seed(engine, *, uid=True):
    stored = [_user("old covered " * 480, 0, uid=uid),
              *[_user(f"hidden {i}", i, uid=uid) for i in range(1, 5)],
              _user("new source " * 300, 5, uid=uid),
              _user("newest question", 6, uid=uid),
              {"role": "assistant", "content": "recent reply", "timestamp": 1007.0,
               **({"message_uid": "u7"} if uid else {})}]
    engine.ingest(deepcopy(stored))
    ids = [row["store_id"] for row in _rows(engine)]
    assert len(ids) == len(stored)
    _stage(engine, 0, ids[:5])
    engine._last_compacted_store_id = ids[4]
    summary = _summary_part_text(engine._summary_frontier_nodes()[0])
    view = [{"role": "user", "content": summary}, stored[0], *stored[5:]]
    return view, ids


def _open_aside(tmp_path):
    return _open(tmp_path, fresh_tail_count=2, leaf_chunk_tokens=300, survival_fit=False,
                 dynamic_leaf_chunk_enabled=False, dynamic_leaf_chunk_max=300,
                 temporal_rollups_enabled=False, embeddings_enabled=False)


@pytest.mark.parametrize("failure", [None, "locked", "deadline", "rebound"])
def test_one_compress_commits_the_aside_only_with_its_leaf(tmp_path, monkeypatch, summaries, caplog, failure):
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        caplog.set_level(logging.INFO)
        view, ids = _seed(engine)
        selections = []
        choose = engine._select_oldest_leaf_chunk

        def select(rows, budget):
            selections.append((rows[0]["content"], engine._foreground_budget))
            return choose(rows, budget)

        monkeypatch.setattr(engine, "_select_oldest_leaf_chunk", select)
        if failure == "locked":
            def locked(*args, **kwargs):
                raise sqlite3.OperationalError("database is locked")
            monkeypatch.setattr(engine, "_publish_leaf_node", locked)
        elif failure in {"deadline", "rebound"}:
            summarize = engine._summarize_leaf_chunk_with_rescue

            def interrupted(*args, **kwargs):
                answer = summarize(*args, **kwargs)
                if failure == "deadline":
                    raise SweepBudgetExhausted("model wait expired")
                engine._pressure_yield_reset_epoch += 1
                return answer

            monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", interrupted)
        sent = deepcopy(view)
        result = engine.compress(view, current_tokens=count_messages_tokens(view))
        assert len(selections) == 2, (selections, engine._last_compression_noop_reason, caplog.text)
        assert selections[0][1] is selections[1][1]
        assert len(summaries) == 1
        assert "new source" in summaries[0] and "old covered" not in summaries[0]
        assert "newest question" not in summaries[0]
        assert view == sent
        if failure:
            assert result == sent if failure == "rebound" else (
                _digest(result) == "0458eb3b3f2cf895a0ebc9655c0bc4452ea678b5f114f1c4c20fca1a1ed40e3d")
            assert _covered(engine) == ids[:5]
        else:
            assert result[-2:] == view[-2:]
            assert "newest question" not in result[0]["content"]
            assert "old covered" not in result[0]["content"]
            assert _covered(engine) == ids[:6]
        assert [row["store_id"] for row in _rows(engine)] == ids
        logs = [r.message for r in caplog.records if "covered messages set aside" in r.message]
        # #3202: the aside is recorded only with its stored leaf. A locked write is a failed repair: one warning (the
        # summariser is stubbed above the provider seam here, so the attempt's call marker is not set).
        assert logs == (["LCM covered messages set aside: the repair failed (no call was made); nothing is stored"]
                        if failure == "locked" else [] if failure else ["LCM covered messages set aside: 1 left"])
    finally:
        engine.shutdown()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


_ROW_KEYS = ("store_id", "source", "role", "content", "tool_call_id", "tool_calls", "tool_name", "conversation_id",
             "observed_at")


def _outcome(engine, result):
    """What a pass leaves: the returned list, the stored rows, the summary nodes and their sources, the status."""
    return {
        "result": result,
        "rows": [{key: row.get(key) for key in _ROW_KEYS} for row in _rows(engine)],
        "nodes": [(node.node_id, node.depth, node.summary, list(node.source_ids), node.source_type)
                  for node in engine._dag.get_session_nodes(engine._session_id)],
        "status": (engine._last_compression_status, engine._last_compression_noop_reason),
    }


def _ends_as_main(tmp_path, monkeypatch, run, summaries=None):
    """#3202: ``run(path)`` builds a chat in a fresh store and compresses it; it returns ``(engine, result)``. The control
    is the same chat with the retry unable to act. Both end alike. Returns both outcomes and their summary calls."""
    outcomes = []
    for name in ("retry", "control"):
        path = tmp_path / name
        path.mkdir()
        before = len(summaries) if summaries is not None else 0
        with monkeypatch.context() as patch:
            if name == "control":
                patch.setattr(lcm_engine.LCMEngine, "_retry_covered_leaf", lambda *args, **kwargs: None)
            engine, result = run(path)
            try:
                outcomes.append({**_outcome(engine, result),
                                 "calls": len(summaries) - before if summaries is not None else None})
            finally:
                engine.shutdown()
    assert outcomes[0] == outcomes[1]
    return outcomes


def test_healthy_repeated_text_chats_match_base(tmp_path, summaries):
    results = []
    for i in range(50):
        path = tmp_path / str(i)
        path.mkdir()
        _state_db(path, [("S", None, None)])
        engine = _open_aside(path)
        view = []
        try:
            for batch in range(2):
                for turn in range(batch * 18, (batch + 1) * 18):
                    view.extend([
                        _user("continue" if (turn + i) % 4 else f"request {turn}", 2 * turn, uid=i % 2 == 0),
                        {"role": "assistant", "content": (f"reply {i}-{turn} " + "more detail " * 22),
                         "timestamp": 1001.0 + 2 * turn,
                         **({"message_uid": f"u{2 * turn + 1}"} if i % 2 == 0 else {})},
                    ])
                engine.ingest(view)
                view = engine.compress(view, current_tokens=count_messages_tokens(view))
                engine.note_turn_complete()
                results.append(_digest([view, _covered(engine)]))
        finally:
            engine.shutdown()
    # Recorded on main at ac59d6afe, without this change: a healthy chat must end exactly as it does there.
    assert _digest(results) == "5a23234af32a90475371a839314d5222479ddf293552d8ec9871bd072923f91c"


def _staged_view(engine, stored, covered, shown):
    engine.ingest(deepcopy(stored))
    ids = [row["store_id"] for row in _rows(engine)]
    assert len(ids) == len(stored)
    _stage(engine, 0, ids[:covered])
    engine._last_compacted_store_id = ids[covered - 1]
    summary = {"role": "user", "content": _summary_part_text(engine._summary_frontier_nodes()[0])}
    return [summary, *(deepcopy(stored[i]) for i in shown)], ids


@pytest.mark.parametrize("old_visible", [True, False], ids=["both-visible", "old-repeat-hidden"])
def test_order_distinguishes_equal_text_and_cold_replay_appends_one(tmp_path, summaries, caplog, old_visible):
    """The visible late repeat stays even when the earlier one leaves. The cold host sends another repeat."""
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    repeated = "continue " * 480
    stored = [_user(text, n, uid=False) for n, text in enumerate((
        repeated, "left neighbour " * 480, "hidden history", "new source " * 320, repeated, "newest question",
    ))]
    stored += [{"role": "assistant", "content": "recent reply", "timestamp": 1006.0}]
    caplog.set_level(logging.INFO)
    try:
        # The unique neighbour between the two repeats proves which one the old host row is.
        view, ids = _staged_view(engine, stored, 3, (0, 1, 3, 4, 5, 6) if old_visible else (1, 3, 4, 5, 6))
        before = _rows(engine)
        result = engine.compress(view, current_tokens=count_messages_tokens(view))
        assert _covered(engine) == ids[:4], caplog.text
        assert _rows(engine) == before
        assert [row for row in result if row["content"] == repeated] == [stored[4]]
        assert result[-2:] == stored[-2:]
        assert "newest question" not in result[0]["content"]
        assert "continue" not in summaries[-1]  # #3202: main's own call on its first choice comes first
        assert [r.message for r in caplog.records if "covered messages set aside" in r.message] == [
            f"LCM covered messages set aside: {2 if old_visible else 1} left"]
    finally:
        engine.shutdown()
    cold = _open_aside(tmp_path)
    try:
        cold.ingest([*deepcopy(result), _user(repeated, 7, uid=False)])
        after = _rows(cold)
        assert after[:len(before)] == before
        assert len(after) == len(before) + 1 and after[-1]["content"] == repeated
        assert _covered(cold) == ids[:4]
    finally:
        cold.shutdown()


def test_pruned_uid_group_leaves_and_reused_call_id_in_fresh_tail_stays(tmp_path, summaries, caplog):
    from hermes_lcm.reconcile import _HERMES_PRUNED_TOOL_PLACEHOLDER

    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    call = {"id": "same_call", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    stored = [_user("old covered " * 480, 0),
              {"role": "assistant", "content": "", "tool_calls": [call], "message_uid": "u1"},
              {"role": "tool", "content": "same result", "tool_call_id": "same_call", "message_uid": "u2"},
              *[_user(f"hidden {i}", i) for i in range(3, 7)],
              _user("new source " * 310, 8), _user("newest question", 9),
              {"role": "assistant", "content": "", "tool_calls": [call], "message_uid": "u6"},
              {"role": "tool", "content": "same result", "tool_call_id": "same_call", "message_uid": "u7"}]
    caplog.set_level(logging.INFO)
    try:
        view, ids = _staged_view(engine, stored, 7, (0, 1, 2, 7, 8, 9, 10))
        view[3]["content"] = _HERMES_PRUNED_TOOL_PLACEHOLDER
        result = engine.compress(view, current_tokens=count_messages_tokens(view))
        assert _covered(engine) == ids[:8], caplog.text
        assert result[-3:] == stored[-3:]
        assert "newest question" not in result[0]["content"]
        assert len(summaries) == 1 and "same result" not in summaries[0]
        assert [r.message for r in caplog.records if "covered messages set aside" in r.message] == [
            "LCM covered messages set aside: 3 left"]
    finally:
        engine.shutdown()


def test_foreign_leaf_cannot_supply_the_coverage(tmp_path, summaries, caplog):
    caplog.set_level(logging.INFO)
    for scope in ("foreign", "own"):
        path = tmp_path / scope
        path.mkdir()
        _state_db(path, [("S", None, None)])
        engine = _open_aside(path)
        try:
            view, ids = _seed(engine, uid=False)
            caplog.clear()
            if scope == "foreign":
                engine._store.connection.execute("UPDATE summary_nodes SET session_id = 'foreign'")
                engine._store.connection.commit()
                view = view[1:]
            result = engine.compress(view, current_tokens=count_messages_tokens(view))
            if scope == "foreign":
                assert any("old covered" in row["content"] for row in result)
                assert not any("covered messages set aside" in r.message for r in caplog.records)
            else:
                assert _covered(engine) == ids[:6], caplog.text
                assert not any("old covered" in row["content"] for row in result)
        finally:
            engine.shutdown()


def test_prepared_input_without_a_new_source_does_not_spend_a_call(tmp_path, monkeypatch, summaries, caplog):
    """The first choice had a source, but the input preparation cut it off before serialization."""
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        caplog.set_level(logging.INFO)
        view, ids = _seed(engine)
        engine._config.dynamic_leaf_chunk_max = 6000
        prepare = engine._identity_anchor_summary_input

        def shorten(chunk, full_map, *args, **kwargs):
            if chunk and chunk[0].get("message_uid") == "u0":
                assert len(chunk) > 1 and id(chunk[1]) in full_map
                return [(chunk[0], [])]
            return prepare(chunk, full_map, *args, **kwargs)

        monkeypatch.setattr(engine, "_identity_anchor_summary_input", shorten)
        result = engine.compress(view, current_tokens=count_messages_tokens(view))
        # #3202: main's own call on its first choice comes first; the repair's follows it.
        assert len(summaries) == 2 and "new source" in summaries[-1] and "old covered" not in summaries[-1], caplog.text
        assert _covered(engine) == ids[:6]
        assert result[-2:] == view[-2:]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("head", ["one", "two", "covered-carrier", "folded-carrier", "uncovered-carrier", "edited-summary"])
def test_retry_walk_at_an_emitted_head(tmp_path, summaries, caplog, head):
    # The refusal cases also run an unaltered control that must recover.
    controls = {"uncovered-carrier": "covered-carrier", "edited-summary": "plain"}
    for kind in (head, controls[head]) if head in controls else (head,):
        path = tmp_path / kind
        path.mkdir()
        _state_db(path, [("S", None, None)])
        engine = _open_aside(path)
        try:
            stored = [_user(text, n, uid=False) for n, text in enumerate((
                "continue", "covered old " * 480, "hidden one", "hidden two",
                "new source " * 320, "newest question",
            ))]
            stored.append({"role": "assistant", "content": "recent reply", "timestamp": 1006.0})
            tail_count = 2
            if kind == "one":
                # With two fresh user rows, ordinary assembly could fold the first into the summary.
                stored.extend([_user("follow-up", 7, uid=False),
                               {"role": "assistant", "content": "follow-up reply", "timestamp": 1008.0}])
                tail_count = engine._config.fresh_tail_count = 4
            engine.ingest(deepcopy(stored))
            before = _rows(engine)
            ids = [row["store_id"] for row in before]
            if kind == "two":
                _stage(engine, 0, ids[:2])
            if kind == "two":
                _stage(engine, ids[1], ids[2:4])
            else:
                _stage(engine, 0, ids[:4], node_source=ids[1:4] if kind == "uncovered-carrier" else None)
            engine._last_compacted_store_id = ids[3]
            if kind == "one":
                # Let the plain summary fill the first choice on its own.
                engine._store.connection.execute("UPDATE summary_nodes SET summary = ?", ("earlier history " * 480,))
                engine._store.connection.commit()
            heads = [{"role": "user", "content": _summary_part_text(node)}
                     for node in engine._summary_frontier_nodes()]
            view = [*heads, *([] if kind == "one" else [stored[1]]), *stored[4:]]
            binding = engine._emission_binding()
            candidates = []
            if kind.endswith("carrier"):
                span = heads[0]["content"] + ("\n\n---\n\n" if kind == "folded-carrier" else "\n\n")
                heads[0]["content"] = span + "continue"
                if kind == "folded-carrier":
                    assert engine._write_folded_tail_lineage(heads[0], ids[0])
                else:
                    candidates = [{"kind": "carrier", "span": span, "row": heads[0],
                                   "full_identity": _emission_identity(heads[0]), "retained_source": {"store_id": ids[0]}}]
            engine._last_emission_descriptors = {
                **binding, "version": 4, "emissions": _finalize_emission_descriptors(view, candidates, binding),
            }
            if kind == "edited-summary":
                heads[0]["content"] = heads[0]["content"].replace("\ns\n", "\nhost edited\n")
                assert not engine._is_verified_replay_scaffold_message(heads[0])
            caplog.clear()
            calls_before = len(summaries)
            result = engine.compress(view, current_tokens=count_messages_tokens(view))
            if kind in controls:
                assert _covered(engine) == (ids[1:4] if kind == "uncovered-carrier" else ids[:4]), caplog.text
                assert all(row in result for row in view)
                assert len(summaries) == calls_before
            else:
                assert _covered(engine) == ids[:-tail_count], caplog.text
                assert result[-tail_count:] == view[-tail_count:]
                assert len(summaries) == calls_before + 1
                assert "covered old" not in summaries[-1]
                assert all(row not in result for row in view[:-tail_count])
            assert _rows(engine) == before
        finally:
            engine.shutdown()


@pytest.mark.parametrize("shape", ["one", "two", "repeated"])
def test_a_carried_question_is_taken_first_and_the_retry_follows(tmp_path, summaries, caplog, shape):
    """The question behind a summary head is a new message: the first choice reads it, as before. The next pass goes on."""
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    caplog.set_level(logging.INFO)
    carried = "continue" if shape == "repeated" else "request behind the summary "
    stored = [_user(text, n, uid=False) for n, text in enumerate((
        "covered first " * 90, "covered second " * 480,
        carried.rstrip(), "covered neighbour",
        carried, "new source " * 95, "newest question",
    ))]
    stored.append({"role": "assistant", "content": "recent reply", "timestamp": 1007.0})
    try:
        engine.ingest(deepcopy(stored))
        before = _rows(engine)
        ids = [row["store_id"] for row in before]
        if shape == "two":
            _stage(engine, 0, ids[:2])
            _stage(engine, ids[1], ids[2:4])
        else:
            _stage(engine, 0, ids[:4])
        engine._last_compacted_store_id = ids[3]
        heads = [{"role": "user", "content": _summary_part_text(node)}
                 for node in engine._summary_frontier_nodes()]
        carrier = heads[-1]
        span = carrier["content"] + "\n\n"
        carrier["content"] = span + carried
        view = [*heads, *deepcopy(stored[:4]), *deepcopy(stored[5:])]
        binding = engine._emission_binding()
        candidates = [{"kind": "carrier", "span": span, "row": carrier,
                       "full_identity": _emission_identity(carrier), "retained_source": {"store_id": ids[4]}}]
        engine._last_emission_descriptors = {
            **binding, "version": 4, "emissions": _finalize_emission_descriptors(view, candidates, binding),
        }
        view = engine.compress(view, current_tokens=count_messages_tokens(view))
        assert _covered(engine) == ids[:5] and f"[USER]: {carried}" in summaries[0], caplog.text
        engine.on_session_start("S", boundary_reason="compression", old_session_id="S", platform="telegram", conversation_id="conv")
        engine.ingest(deepcopy(view))
        view = engine.compress(view, current_tokens=count_messages_tokens(view))
        read = "\n".join(summaries)
        leaves = [text for text in summaries if "[USER]" in text]  # two old summaries are merged in a call of their own
        assert len(leaves) == 2 and _covered(engine) == ids[:6], caplog.text
        assert read.count(f"[USER]: {carried.rstrip()}") == 1 and "new source" in summaries[1]
        assert not any(text in read for text in ("covered first", "covered second", "covered neighbour", "newest question"))
        assert view[-2:] == stored[-2:] and _rows(engine) == before
    finally:
        engine.shutdown()


@pytest.mark.parametrize("shape", ["joined-head", "two-runs", "three-runs", "failed-summary"])
def test_retry_reads_unproven_rows_between_covered_runs(tmp_path, monkeypatch, summaries, caplog, shape):
    caplog.set_level(logging.INFO)
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    call = {"id": "lookup", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    assistant = {"role": "assistant", "content": "first part", "message_uid": "u0"}
    caller = {**assistant, "content": "second part", "tool_calls": [call], "message_uid": "u1"}
    tool = {"role": "tool", "content": "lookup output", "tool_call_id": "lookup", "message_uid": "u2"}
    old = [_user(f"covered run {i} " * 390, i, uid=False) for i in range(3, 6)]
    stored = [assistant, caller, tool, *old, _user("new source " * 80, 6, uid=False),
              _user("fresh question", 8, uid=False),
              {"role": "assistant", "content": "fresh answer", "message_uid": "u9"}]
    joined = {**caller, "content": "first part\n\nsecond part", "_absorbed_message_uids": ["u0"]}
    gap = _user("unproven text", 20)
    another_gap = _user("another unproven text", 21)
    try:
        _, ids = _staged_view(engine, stored, 6, ())
        if shape == "joined-head":
            prefix = [joined, tool, *old]
            unproven = ["first part", "second part", "lookup output"]
        elif shape in {"three-runs", "failed-summary"}:
            prefix = [old[0], gap, old[1], another_gap, old[2]]
            unproven = [gap["content"], another_gap["content"]]
        else:
            prefix = [old[0], gap, *old[1:]]
            unproven = [gap["content"]]
        view = deepcopy([*prefix, *stored[6:]])
        sent = deepcopy(view)
        before = _rows(engine)
        # Exercise the retry on the replay view, with the original store held fixed.
        monkeypatch.setattr(engine, "_ingest_messages", lambda rows: rows)
        if shape == "failed-summary":
            def fail(**kwargs):
                summaries.append(kwargs["text"])
                raise SweepBudgetExhausted("model wait expired")

            monkeypatch.setattr(lcm_engine, "summarize_with_escalation", fail)

        result = engine.compress(view, current_tokens=count_messages_tokens(view))
        assert len(summaries) == 1, caplog.text
        assert all(text in summaries[0] for text in [*unproven, "new source"])
        assert "covered run" not in summaries[0]
        assert view == sent and _rows(engine) == before
        if shape == "failed-summary":
            assert result == sent and _covered(engine) == ids[:6]
        else:
            assert _covered(engine) == ids[:7]
            assert all(row not in result for row in prefix)
            assert len(result) == 3 and result[1:] == sent[-2:]
    finally:
        engine.shutdown()


def test_retry_refuses_a_second_choice_that_still_has_a_covered_row(tmp_path, monkeypatch, summaries, caplog):
    """#3202: the retry refuses, gives no result and records no aside; the pass ends as without the retry."""
    def run(path):
        _state_db(path, [("S", None, None)])
        engine = _open_aside(path)
        view, ids = _seed(engine, uid=False)
        view = view[1:]
        prepare = engine._leaf_summary_input

        def include_covered_row(anchored, selected):
            rows, originals, claims = prepare(anchored, selected)
            if any(row["content"] == view[1]["content"] for row in rows):
                covered = view[0]
                rows.insert(0, covered)
                claims[id(covered)] = [ids[0]]
            return rows, originals, claims

        monkeypatch.setattr(engine, "_leaf_summary_input", include_covered_row)
        return engine, engine.compress(view, current_tokens=count_messages_tokens(view))

    caplog.set_level(logging.INFO)
    _ends_as_main(tmp_path, monkeypatch, run, summaries)
    assert not [r.message for r in caplog.records if "covered messages set aside" in r.message]


def _call(i, uid=True):
    return {"role": "assistant", "content": f"read {i}", **({"message_uid": f"c{i}"} if uid else {}), "tool_calls": [
        {"id": "read", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}


def _result(i, text, uid=True):
    return {"role": "tool", "content": text, "tool_call_id": "read", **({"message_uid": f"t{i}"} if uid else {})}


def _tail(uid=True):
    return [_user("tail question", 90, uid=uid),
            {"role": "assistant", "content": "tail answer", **({"message_uid": "u91"} if uid else {})}]


def test_no_call_is_paid_for_a_choice_that_cannot_be_stored(tmp_path, summaries):
    """The whole list ties the last "done" to its extra stored copy, the new choice alone to the first one. That is known
    before the call."""
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    done = [{"role": "assistant", "content": "done", "timestamp": 1000.0 + n} for n in (1, 3, 3)]
    stored = [_user("first request " * 480, 0, uid=False), done[0], _user("neighbour", 2, uid=False), *done[1:],
              _user("fresh request " * 300, 4, uid=False), *_tail(uid=False)]
    try:
        view, ids = _staged_view(engine, stored, 3, [0, 1, 2, 3, 5, 6, 7])
        covered = _covered(engine)
        engine.compress(view, current_tokens=count_messages_tokens(view))
        assert bool(summaries) == (_covered(engine) != covered), (len(summaries), _covered(engine))
    finally:
        engine.shutdown()


def _recorded_stuck_chat(tmp_path, case):
    chats = json.loads(gzip.decompress((Path(__file__).parent / "fixtures/stuck_chats_3202.json.gz").read_bytes()))
    chat = chats[case]
    _state_db(tmp_path, [("S", None, None)])
    _open(tmp_path, **chat["settings"]).shutdown()
    with sqlite3.connect(tmp_path / "lcm.db") as db:
        for table, rows in chat["tables"].items():
            if table != "metadata":
                db.execute(f"DELETE FROM {table}")
            for row in rows:
                db.execute(f"INSERT OR REPLACE INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", [
                    value.replace("{home}", str(tmp_path)) if isinstance(value, str) else value for value in row.values()])
    engine = _open(tmp_path, **chat["settings"])
    engine.threshold_tokens = chat["threshold"]
    return engine, chat


def test_a_recorded_stuck_chat_compacts_again(tmp_path, summaries):
    """The list and store drifted apart. The retry drops a proven question, stops before
    the next covered group, and reads an unstored row without claiming it."""
    engine, chat = _recorded_stuck_chat(tmp_path, "lost-commit")
    view, trail = chat["list"], []
    try:
        for turn in [[], *chat["turns"]]:
            view = [*view, *deepcopy(turn)]
            engine._no_progress_hold = None
            engine._clear_persisted_no_progress_hold()
            view = engine.compress(view, current_tokens=chat["threshold"] + 1)
            trail.append(engine._last_compression_status)
        assert "compacted" in trail[-3:] and len(summaries) >= trail.count("compacted"), trail
    finally:
        engine.shutdown()


def test_a_recorded_trimmed_proof_stays_stuck_when_neither_claimant_owns_the_row(tmp_path, monkeypatch, summaries):
    """#3202: neither claimant owns the row, so the retry gives no result; every turn ends as without the retry."""
    def run(path):
        engine, chat = _recorded_stuck_chat(path, "trimmed-proof")
        view, trail = chat["list"], []
        for turn in [[], *chat["turns"]]:
            view = [*view, *deepcopy(turn)]
            engine._no_progress_hold = None
            engine._clear_persisted_no_progress_hold()
            trail.append((engine.compress(view, current_tokens=chat["threshold"] + 1),
                          engine._last_compression_status, engine._last_compression_noop_reason))
        return engine, trail

    _ends_as_main(tmp_path, monkeypatch, run, summaries)


_STEER = "\n[OUT-OF-BAND USER MESSAGE]\nSend the next report to Lee\n[/OUT-OF-BAND USER MESSAGE]"


@pytest.mark.parametrize("shape", ["steer", "late-result", "clipped", "api-only", "no-anchor"])
def test_nothing_leaves_unread_and_no_call_is_wasted(tmp_path, monkeypatch, summaries, shape):
    """A pass that cannot prove or read every row of its choice changes nothing and pays for nothing."""
    _state_db(tmp_path, [("S", None, None)])
    if shape == "no-anchor":
        monkeypatch.setenv("LCM_IDENTITY_ANCHOR", "off")
    engine = _open_aside(tmp_path)
    uid = shape != "steer"
    old, other, hole, new = [_user(text, i, uid=uid) for i, text in enumerate(
        ["old covered " * 480, "other covered", "uncovered hole", "new source " * 300])]
    long = "before " * 480 + "ONLY HERE" + " after" * 480
    try:
        if shape == "steer":  # the same call id twice; the list shows the instruction in the first result as well
            rows = [old, _call(1, uid), _result(1, "done", uid), _user("middle", 4, uid=uid), other, new,
                    _user("next", 7, uid=uid), _call(2, uid), _result(2, "done" + _STEER, uid), *_tail(uid)]
            view, ids = _staged_view(engine, rows, 5, [i for i in range(len(rows)) if i != 4])
            view[3]["content"] += _STEER
            kept = view[3]
        elif shape in {"late-result", "clipped"}:  # beside its call in the list, but stored behind the tail or nowhere
            view, ids = _staged_view(engine, [old, other, _call(2), *_tail()], 2, (0, 2, 3, 4))
            view.insert(3, kept := _result(2, long))
        elif shape == "api-only":
            new["content"] = "new source"
            view, ids = _staged_view(engine, [old, other, new, *_tail()], 2, (0, 2, 3, 4))
            view.insert(2, kept := {"role": "assistant", "content": "", "api_content": "ONLY HERE", "message_uid": "gap"})
        else:  # a stored row between the covered and the shown ones that the list does not show
            view, ids = _staged_view(engine, [old, other, hole, new, *_tail()], 2, (0, 3, 4, 5))
            kept = view[2]
        if shape in {"clipped", "api-only"}:
            monkeypatch.setattr(engine, "_ingest_messages", lambda rows: rows)
        def shown(rows):
            return sum(all(row.get(key) == kept.get(key) for key in ("role", "content", "api_content")) for row in rows)

        before, covered = shown(view), _covered(engine)
        result = engine.compress(view, current_tokens=count_messages_tokens(view))
        assert shown(result) == before
        assert not summaries and _covered(engine) == covered or shape == "steer" and _STEER not in summaries[0]
    finally:
        engine.shutdown()


@pytest.mark.parametrize(("case", "leaves"), [
    ("empty-call", True), ("compact-arguments", True), ("second-try-whole", True),
    ("second-try-shortened", False), ("call-without-result", False), ("equal-calls", False), ("left-out-text", False),
    ("hidden-block", False), ("second-text", False)])
def test_a_row_without_a_stored_copy_leaves_only_if_the_prompt_held_it_whole(tmp_path, monkeypatch, summaries, case, leaves):
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    call, answer, prompts = _call(8), _result(8, "answer data"), summaries
    asked = _user("I got Acknowledged, with {}", 2)  # a later message that repeats what the prompt leaves out
    old = [_user("old covered " * 480, 0), _user("hidden", 1)]
    try:
        if case.startswith("second-try"):  # the model refuses the first prompt for its size
            monkeypatch.setattr(lcm_engine, "_LEAF_RESCUE_FLOOR_TOKENS", 100)
            answer["content"] = "answer data " * 60
            if case == "second-try-shortened":  # only a text above 3,000 characters is ever shortened
                engine._config.leaf_chunk_tokens = engine._config.dynamic_leaf_chunk_max = 1_500
                old[0]["content"] *= 4
                answer["content"] = "before " * 400 + "ONLY HERE" + " after" * 200
            prompts = []

            def refuse_first(**kwargs):
                prompts.append(kwargs["text"])
                if len(prompts) == 1:
                    raise RuntimeError("maximum context length exceeded")
                return "summary of the prompt", 1

            monkeypatch.setattr(lcm_engine, "summarize_with_escalation", refuse_first)
            view, ids = _staged_view(engine, [*old, call, *_tail()], 2, (0, 2, 3, 4))
            view.insert(3, answer)
        else:
            view, ids = _staged_view(engine, [*old, asked, *_tail()], 2, (0, 2, 3, 4))
            gap = [call, answer]
            if case == "empty-call":
                call["content"] = None
            elif case == "compact-arguments":
                call["tool_calls"][0]["function"]["arguments"] = '{"q":"blue"}'
            elif case == "call-without-result":
                gap = [call]
            elif case == "equal-calls":  # the prompt writes the first one without its tool call
                gap = [{**deepcopy(call), "tool_calls": [{**call["tool_calls"][0], "id": "lost"}]}, call, answer]
            elif case == "left-out-text":
                gap = [{"role": "assistant", "content": "Acknowledged"}]
            elif case == "second-text":  # Hermes keeps another text beside the message, and the prompt does not show it
                gap = [{"role": "assistant", "content": "the answer", "api_content": "another text, ONLY HERE"}]
            else:
                answer["content"] = "answer data\n<active_memory>\nONLY HERE\n</active_memory>"
            view[2:2] = gap
        engine._ingest_cursor = len(view)  # Hermes has them in the list, the store does not
        result = engine.compress(view, current_tokens=count_messages_tokens(view))
        assert len(prompts) == (2 if case.startswith("second-try") else leaves)
        if leaves:
            assert _covered(engine) == ids[:3] and "answer data" in prompts[-1] and answer not in result
        else:
            assert _covered(engine) == ids[:2] and [row for row in result if row in view[2:-2]] == view[2:-2]
            assert not any("ONLY HERE" in text for text in prompts[1:])
    finally:
        engine.shutdown()


def _emitted_carrier(engine, view, text, source):
    """The view's first row as this engine writes it: the summary, and behind it the user's text from a stored row."""
    head, span = view[0], view[0]["content"] + "\n\n"
    head["content"], binding = span + text, engine._emission_binding()
    engine._last_emission_descriptors = {**binding, "version": 4, "emissions": _finalize_emission_descriptors(view, [
        {"kind": "carrier", "row": head, "span": span, "full_identity": _emission_identity(head),
         "retained_source": {"store_id": source}}], binding)}


@pytest.mark.parametrize("ours", ["", "continue"], ids=["bare-summary", "summary-with-a-question"])
def test_new_text_that_the_host_puts_behind_our_summary_is_not_taken_for_an_old_message(tmp_path, summaries, ours):
    """A summary covers an older message with the same text as the new one, alone or together with the question before it."""
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    new = "use the revised draft"
    try:
        rows = [_user(f"{ours}\n\n{new}" if ours else new, 0), _user("covered old " * 480, 1), _user("continue", 2),
                _user("hidden two", 3), _user("new source " * 320, 4), *_tail()]
        view, ids = _staged_view(engine, rows, 4, (4, 5, 6))
        engine._store.connection.execute("UPDATE summary_nodes SET summary = 's'")
        engine._store.connection.commit()
        view[0] = {"role": "user", "content": _summary_part_text(engine._summary_frontier_nodes()[0]), "timestamp": 1003.5}
        if ours:
            _emitted_carrier(engine, view, ours, ids[2])
        view[0]["content"] += "\n\n" + new
        engine._ingest_cursor = len(view)  # the host joined it to a row that the store knows
        result = engine.compress(view, current_tokens=count_messages_tokens(view))
        assert any(new in text for text in [*summaries, *(str(row["content"]) for row in result)])
    finally:
        engine.shutdown()


def test_a_row_of_another_conversation_does_not_keep_the_pass_on_its_first_choice(tmp_path, monkeypatch, summaries):
    """#3202: main's own publication of its first choice meets the other conversation's row and the pass ends there,
    before the repair's place, so the pass ends as main's (a known limit of the repair after main's course)."""
    def run(path):
        _state_db(path, [("S", None, None)])
        engine = _open_aside(path)
        texts = ["covered first " * 90, "covered second " * 480, "continue", "covered neighbour", "continue",
                 "new source " * 95]
        view, ids = _staged_view(engine, [*(_user(text, n, uid=False) for n, text in enumerate(texts)), *_tail(uid=False)],
                                 4, (0, 1, 2, 3, 5, 6, 7))
        engine._store.connection.execute("UPDATE messages SET conversation_id = 'other' WHERE store_id = ?", (ids[4],))
        engine._store.connection.commit()
        _emitted_carrier(engine, view, "continue", ids[2])
        return engine, engine.compress(view, current_tokens=count_messages_tokens(view))

    _ends_as_main(tmp_path, monkeypatch, run, summaries)
