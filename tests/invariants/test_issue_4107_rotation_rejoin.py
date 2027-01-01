"""I1, I2: a crash after the end hook leaves the summary nodes in the compression parent.

Only with ``compression.in_place: false``. The known cases are issue #871: LCM-X stores its own summary, alone or
joined with the person's question, as the person's message. The others hold today and have to go on holding with a repair:
a quotation, a branch, a helper or another chat is never taken for LCM-X's own.
"""

from contextlib import ExitStack, closing
from copy import deepcopy
import json
import sqlite3

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.engine import LCMEngine
from hermes_lcm.summary_prefix import _stored_summary_part_text, _summary_part_text
from tests.test_compression_boundary import _config, _stub_summarizer, _turn
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_2989_picture_message_once import asked, saved
from tests.test_issue_3663_legacy_coverage_line import _node, _old_entry

def _stored(got, expected, fault=None):
    """`fault` is what gets stored instead today, to the letter. Anything else fails: another fault, or #871 repaired
    (then the case leaves the known ones)."""
    if fault is not None:
        assert got == fault != expected
        pytest.xfail("#871: after a crash between two sessions the summary is not known as LCM-X's own")
    assert got == expected


def _open(tmp_path, session):
    config = _config(tmp_path, embeddings_enabled=False, fresh_tail_count=19)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path))
    engine.on_session_start(session, conversation_id="chat", platform="acp", context_length=200_000)
    return engine


def _rotation(tmp_path, monkeypatch, mode, shape, *, finish=False):
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    _state_db(tmp_path, [("S0", None, None)])
    turns = [row for turn in range(1, 15) for row in _turn(turn)]
    before = [dict(row, timestamp=100 + i, message_uid=f"turn-{i}") for i, row in enumerate(turns[:-1])]
    if shape == "two":
        before.insert(9, dict(role="user", content="And where?", timestamp=108.5, message_uid="extra"))
    if shape == "picture":
        before[8]["content"] = asked("What colour?", 1)
    writer = _open(tmp_path, "S0")
    try:
        writer.ingest(before)
        if shape == "compacted":
            monkeypatch.setattr("hermes_lcm.engine.summarize_with_escalation", _stub_summarizer())
            host = writer.compress(deepcopy(before), force=True)
            assert writer._generated_context_carrier_remainder(host[0]) == before[8]["content"]
            host[0]["timestamp"] = 200
        else:
            parts = []
            for i in range(4):
                owner = "other" if shape == "foreign" and i == 3 else "S0"
                body = f"Stub summary #{i + 1}: confirm shutdown"
                node_id = _node(writer, [2 * i + 1, 2 * i + 2], body=body, session=owner)
                node = writer._dag.get_node(node_id)
                if shape == "numbers":
                    node.legacy_coverage_line = _old_entry(writer, node_id)
                parts.append((_stored_summary_part_text if shape == "old" else _summary_part_text)(node))
            head = dict(role="user", content="\n\n---\n\n".join(parts), timestamp=200)
            writer._mint_engine_uids([(head, "summary", None, "summary")])
            writer._host_uid_record_engine([head])
            host = [head, *deepcopy(before[8:])]
        # Hermes published the child. Only the uninterrupted control reaches the start hook here.
        branch = '{"_branched_from":"S0"}' if shape == "branch" else None
        _state_db(tmp_path, [("S0", None, "compression"), ("S1", "S0", None, None, branch)])
        writer.on_session_end("S0", before)
        if finish:
            writer.on_session_start("S1", conversation_id="chat", platform="acp", context_length=200_000,
                                    boundary_reason="compression", old_session_id="S0")
        original = writer._store.get_session_messages("S0")
        assert len(original) == len(before) and original[8]["store_id"] == 9
    finally:
        writer.shutdown()
    return host, original


@pytest.mark.parametrize("finish", [True, False], ids=["before-crash", "on-restart"])
def test_stored_question_is_not_copied_when_the_child_owns_the_summary(tmp_path, monkeypatch, finish):
    """Keep the handover separate from discovering the parent. Both starts know the right parent."""
    host, original = _rotation(tmp_path, monkeypatch, "shadow", "compacted", finish=finish)
    copies = []
    for restart in range(2):
        child = LCMEngine(config=_config(tmp_path, embeddings_enabled=False, fresh_tail_count=19),
                          hermes_home=str(tmp_path))
        try:
            boundary = {} if finish or restart else dict(boundary_reason="compression", old_session_id="S0")
            child.on_session_start("S1", conversation_id="chat", platform="acp", context_length=200_000, **boundary)
            assert child._rotation_predecessor_session_ids("S1") == ["S0"]
            assert not child._dag.get_session_nodes("S0")
            assert child._generated_context_carrier_remainder(host[0]) == original[8]["content"]
            child.ingest(deepcopy(host))
            assert not child._ingest_failure_count
            assert child._store.get_session_messages("S0") == original
            copies.append([(row["role"], row["content"]) for row in child._store.get_session_messages("S1")])
        finally:
            child.shutdown()
    _stored(copies, [[], []], None if finish else [[("user", host[0]["content"])]] * 2)


@pytest.mark.parametrize("mode", ["off", "shadow", "on"])
@pytest.mark.parametrize("shape", [
    "stored", "alone", "compacted", "two", "picture", "new", "repeat", "old", "numbers",
    "words-first", "foreign", "edited", "branch",
])
def test_restart_after_end_keeps_only_the_persons_words(tmp_path, monkeypatch, mode, shape):
    host, original = _rotation(tmp_path, monkeypatch, mode, shape)
    head = host[0]
    expected = []
    if shape not in ("alone", "compacted"):
        questions = [host.pop(1) for _ in range(2 if shape == "two" else 1)]
        if shape in ("new", "repeat"):
            text = original[0]["content"] if shape == "repeat" else "  A new question\n\nwith a second paragraph.  "
            questions = [dict(content=text, message_uid="fresh")]
            expected = [text]
        if shape == "picture":
            questions[0]["content"] = saved("What colour?", 1)
        head["content"] += "".join("\n\n" + row["content"] for row in questions)
        if mode != "off":
            head["_absorbed_message_uids"] = [row["message_uid"] for row in questions]
    if shape == "words-first":
        head["content"] = "Is this right?\n\n" + head["content"]
    if shape == "edited":
        head["content"] = head["content"].replace("Stub summary #4", "Edited", 1)
    if shape in ("words-first", "foreign", "edited", "branch"):
        expected = [head["content"]]
        host = [head] if shape == "branch" else host
    stored = []
    for _ in range(2):
        child = _open(tmp_path, "S1")
        try:
            child.ingest(deepcopy(host))
            assert child._store.get_session_messages("S0") == original
            added = child._store.get_session_messages("S1")
            stored.append([row["content"] for row in added])
        finally:
            child.shutdown()
    known = shape not in ("words-first", "foreign", "edited", "branch")
    _stored(stored, [expected] * 2, [[head["content"]]] * 2 if known else None)


@pytest.mark.parametrize("shape", ["same-words", "mixed", "gateway", "person"])
def test_restart_respects_the_absorbed_question_id(tmp_path, monkeypatch, shape):
    host, original = _rotation(tmp_path, monkeypatch, "shadow", "stored")
    head, question = host[0], host.pop(1)
    head["content"] += "\n\n" + question["content"]
    head["_absorbed_message_uids"] = [question["message_uid"]]
    expected = []
    if shape == "same-words":
        head["_absorbed_message_uids"] = ["said-again"]
        expected = [question["content"]]
    if shape == "mixed":
        head["content"] += "\n\nAnd when?"
        head["_absorbed_message_uids"].append("new")
        expected = ["And when?"]
    if shape == "person":
        head["message_uid"] = "person-quoted-this"
        del head["_absorbed_message_uids"]
        expected = [head["content"]]
    if shape == "gateway":
        for row in host:
            if row["role"] == "assistant":
                row.pop("timestamp")
    child = _open(tmp_path, "S1")
    try:
        child.ingest(host)
        added = child._store.get_session_messages("S1")
        assert child._store.get_session_messages("S0") == original
        _stored([row["content"] for row in added if row["role"] == "user"], expected,
                None if shape == "person" else [head["content"]])
    finally:
        child.shutdown()


@pytest.mark.parametrize("case", ["branch", "helper", "tool", "new", "living", "other-chat", "other-profile",
                                  "resumed", "ambiguous", "in-place", "busy", "unreadable", "missing"])
def test_cold_bind_preserves_unrelated_summaries(tmp_path, monkeypatch, case):
    host, _ = _rotation(tmp_path, monkeypatch, "shadow", "stored", finish=case == "resumed")
    marker = {"branch": "_branched_from", "helper": "_delegate_from", "new": "_reset_from"}.get(case)
    config = json.dumps({marker: "S0"}) if marker else None
    _state_db(tmp_path, [("S0", None, None if case == "living" else "compression"),
                         ("S1", "S0", None, "tool" if case == "tool" else "acp", config)])
    if case == "ambiguous":
        _state_db(tmp_path, [("S2", "S0", None, "acp")])
    if case == "resumed":
        child = _open(tmp_path, "S1")
        try:
            child.ingest([*host, dict(role="assistant", content="answer", timestamp=300)])
            assert child._store.get_session_messages("S1")[-1]["content"] == "answer"
        finally:
            child.shutdown()
    with ExitStack() as stack:
        if case in ("busy", "unreadable"):
            db = stack.enter_context(closing(sqlite3.connect(tmp_path / "state.db")))
            db.execute("BEGIN EXCLUSIVE" if case == "busy" else "ALTER TABLE sessions RENAME TO missing")
        home = tmp_path
        if case == "other-profile":
            home = tmp_path / "other"
            home.mkdir()
            _state_db(home, [("S0", None, "compression"), ("S1", "S0", None)])
        engine = LCMEngine(config=_config(home, embeddings_enabled=False), hermes_home=str(home))
        stack.callback(engine.shutdown)
        if case == "missing":
            monkeypatch.setattr(engine, "_state_db_path", lambda *a, **kw: home / "absent.db")
        owners = [engine._dag.get_session_node_count(s) for s in ("S0", "S1")]
        sid = "S0" if case in ("resumed", "in-place") else "S1"
        engine.on_session_start(sid, platform="acp", conversation_id="elsewhere" if case == "other-chat" else "chat")
        assert [engine._dag.get_session_node_count(s) for s in ("S0", "S1")] == owners
        with closing(sqlite3.connect(tmp_path / "lcm.db")) as first:  # in "other-profile" the engine has a store of its own
            kept = dict(first.execute("SELECT session_id, COUNT(*) FROM summary_nodes GROUP BY session_id"))
        assert kept == {"S1" if case == "resumed" else "S0": 4}
