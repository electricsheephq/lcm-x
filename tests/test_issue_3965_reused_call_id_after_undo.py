"""#3965: After /undo, a new tool call under a reused call id with a distinct host message_uid is stored (I1, I8)."""
import json

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from tests.test_host_uid_shadow import _state_db


def _make_engine(tmp_path, monkeypatch, *, capability=True):
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)  # default setting
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", capability)
    _state_db(tmp_path, [("S", None, None)])
    engine = LCMEngine(
        config=LCMConfig(
            database_path=str(tmp_path / "lcm.db"),
            embeddings_enabled=False,
            temporal_rollups_enabled=False,
        ),
        hermes_home=str(tmp_path),
    )
    engine.on_session_start("S", platform="cli", context_length=48_000, conversation_id="conv")
    return engine


def _turn_factory():
    count = iter(range(1, 100))

    def row(role, content, **more):
        n = next(count)
        return {"role": role, "content": content, "message_uid": f"m{n}", "timestamp": 1_790_000_000.0 + n, **more}

    def turn(question, used, city, weather, *, uids=None):
        call = {"id": used, "type": "function", "function": {"name": "weather", "arguments": json.dumps({"city": city})}}
        rows = [
            row("user", question),
            row("assistant", "", tool_calls=[call]),
            row("tool", weather, tool_call_id=used, tool_name="weather"),
            row("assistant", f"answer to {question}"),
        ]
        if uids is not None:
            for item, uid in zip(rows, uids):
                if uid is None:
                    item.pop("message_uid", None)
                else:
                    item["message_uid"] = uid
        return rows

    return turn


def _stored(engine):
    return [
        f"call {r['tool_calls'][0]['function']['arguments']}" if r.get("tool_calls") else f"{r['role']} {r['content']}"
        for r in engine._store.get_session_messages("S", limit=100)
    ]


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("call_id", ["call_0_d3", "call_0_d4"], ids=["used-id", "new-id"])
def test_new_call_after_undo_is_stored(tmp_path, monkeypatch, mode, call_id):
    engine = _make_engine(tmp_path, monkeypatch)
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    turn = _turn_factory()
    try:
        kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
        engine.ingest(kept)
        engine.ingest([*kept, *turn("three", "call_0_d3", "Lima", "fog")])
        before = len(_stored(engine))
        engine.ingest([*kept, *turn("four", call_id, "Cairo", "wind")])
        assert _stored(engine)[before:] == [
            "user four",
            'call {"city": "Cairo"}',
            "tool wind",
            "assistant answer to four",
        ]
    finally:
        engine.shutdown()


def test_reused_call_id_without_distinct_canonical_uid_keeps_main_plan(tmp_path, monkeypatch):
    engine = _make_engine(tmp_path, monkeypatch)
    turn = _turn_factory()
    try:
        kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
        engine.ingest(kept)
        engine.ingest([*kept, *turn("three", "call_0_d3", "Lima", "fog", uids=[None, None, None, None])])
        before = len(_stored(engine))
        engine.ingest([*kept, *turn("four", "call_0_d3", "Cairo", "wind")])
        # Unbound legacy stored rows cannot prove distinctness, so main's conservative result stays.
        assert _stored(engine)[before:] == ["user four", "assistant answer to four"]
    finally:
        engine.shutdown()


def test_reused_call_id_with_same_message_uid_is_not_duplicated(tmp_path, monkeypatch):
    engine = _make_engine(tmp_path, monkeypatch)
    turn = _turn_factory()
    try:
        kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
        engine.ingest(kept)
        third = turn("three", "call_0_d3", "Lima", "fog")
        uids = [row["message_uid"] for row in third]
        engine.ingest([*kept, *third])
        before = len(_stored(engine))
        # Same canonical message_uids: must not treat a rewritten in-place occurrence as new.
        engine.ingest([*kept, *turn("four", "call_0_d3", "Cairo", "wind", uids=["m99", uids[1], uids[2], "m98"])])
        assert _stored(engine)[before:] == ["user four", "assistant answer to four"]
    finally:
        engine.shutdown()


def test_reused_call_id_rejects_alias_candidate_and_disagree_seen_and_off_mode(tmp_path, monkeypatch):
    for case in ("alias_candidate", "disagree_seen", "off_mode"):
        sub = tmp_path / case
        sub.mkdir()
        engine = _make_engine(sub, monkeypatch)
        turn = _turn_factory()
        try:
            kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
            engine.ingest(kept)
            third = turn("three", "call_0_d3", "Lima", "fog")
            engine.ingest([*kept, *third])
            fourth = turn("four", "call_0_d3", "Cairo", "wind")
            lineage, _ = engine._host_uid_lineage_key()
            call_sid = next(
                int(r["store_id"]) for r in engine._store.get_session_messages("S", limit=100)
                if r.get("tool_calls") and r["tool_calls"][0]["id"] == "call_0_d3"
            )
            if case == "alias_candidate":
                engine._store._conn.execute(
                    "INSERT INTO host_uid_bindings "
                    "(store_id, uid, lineage_key, kind, binding_version, proof_kind, created_at, disagree_seen) "
                    "VALUES (?, ?, ?, 'alias_candidate', 1, 'stored_new', 1.0, 0)",
                    (call_sid, fourth[1]["message_uid"], lineage),
                )
                engine._store._conn.commit()
            elif case == "disagree_seen":
                engine._store._conn.execute(
                    "UPDATE host_uid_bindings SET disagree_seen = 1 WHERE store_id = ?",
                    (call_sid,),
                )
                engine._store._conn.commit()
            elif case == "off_mode":
                monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "off")
            before = len(_stored(engine))
            engine.ingest([*kept, *fourth])
            assert _stored(engine)[before:] == ["user four", "assistant answer to four"], case
            monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
        finally:
            engine.shutdown()


def test_reused_call_id_identical_args_with_distinct_uid_is_stored(tmp_path, monkeypatch):
    engine = _make_engine(tmp_path, monkeypatch)
    turn = _turn_factory()
    try:
        kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
        engine.ingest(kept)
        engine.ingest([*kept, *turn("three", "call_0_d3", "Lima", "fog")])
        before = len(_stored(engine))
        engine.ingest([*kept, *turn("four", "call_0_d3", "Lima", "fog")])
        assert _stored(engine)[before:] == [
            "user four",
            'call {"city": "Lima"}',
            "tool fog",
            "assistant answer to four",
        ]
    finally:
        engine.shutdown()


def test_reused_call_id_query_uses_idx_host_uid_store(tmp_path, monkeypatch):
    engine = _make_engine(tmp_path, monkeypatch)
    turn = _turn_factory()
    try:
        kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
        engine.ingest(kept)
        engine.ingest([*kept, *turn("three", "call_0_d3", "Lima", "fog")])
        sql = []
        engine._store._conn.set_trace_callback(sql.append)
        try:
            engine.ingest([*kept, *turn("four", "call_0_d3", "Cairo", "wind")])
        finally:
            engine._store._conn.set_trace_callback(None)
        proof_queries = [statement for statement in sql
                         if statement.startswith("SELECT store_id, uid, kind, proof_kind, disagree_seen")]
        assert proof_queries
        for proof_query in dict.fromkeys(proof_queries):
            plan = list(engine._store._conn.execute("EXPLAIN QUERY PLAN " + proof_query))
            detail = " ".join(str(row[-1]) for row in plan)
            assert "idx_host_uid_store" in detail, detail
    finally:
        engine.shutdown()


def test_reused_call_id_nonadjacent_old_result_at_cursor_does_not_split(tmp_path, monkeypatch):
    engine = _make_engine(tmp_path, monkeypatch)
    turn = _turn_factory()
    try:
        kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
        engine.ingest(kept)
        third = turn("three", "call_0_d3", "Lima", "fog")
        engine.ingest([*kept, *third])
        # Construct a new call before the old cursor with a steer row separating it from the old result at/past cursor.
        old_res_retagged = {**third[2], "timestamp": 1_790_000_099.0}
        new_turn = turn("four", "call_0_d3", "Cairo", "wind")
        before = len(_stored(engine))
        engine.ingest([*kept, new_turn[0], new_turn[1], new_turn[3], {"role": "user", "content": "steer", "message_uid": "m90", "timestamp": 1_790_000_098.0}, old_res_retagged])
        added = _stored(engine)[before:]
        calls = [x for x in added if x.startswith("call ") and "Cairo" in x]
        assert not calls, added
    finally:
        engine.shutdown()


def test_reused_call_id_guards_absorbed_uid_asymmetric_pair_and_non_stored_new_proof(tmp_path, monkeypatch):
    for case in ("absorbed", "call_only_distinct", "result_only_distinct", "anchor_replay", "version", "view_repeat"):
        sub = tmp_path / case
        sub.mkdir()
        engine = _make_engine(sub, monkeypatch)
        turn = _turn_factory()
        try:
            kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
            engine.ingest(kept)
            third = turn("three", "call_0_d3", "Lima", "fog")
            fourth = turn("four", "call_0_d3", "Cairo", "wind")
            if case == "absorbed":
                third_ws = [*third]
                third_ws[1] = {**third[1], "content": "Checking weather "}
                engine.ingest([*kept, *third_ws[:2]])
                joined = {**third_ws[1], "message_uid": "m_joined_new", "content": "Checking weather",
                          "_absorbed_message_uids": [third_ws[1]["message_uid"]]}
                incoming = [*kept, third_ws[0], joined]
                expected = []
            else:
                engine.ingest([*kept, *third])
                call_sid = next(
                    int(r["store_id"]) for r in engine._store.get_session_messages("S", limit=100)
                    if r.get("tool_calls") and r["tool_calls"][0]["id"] == "call_0_d3"
                )
                if case == "call_only_distinct":
                    fourth[2].pop("message_uid")
                    incoming = [*kept, *fourth]
                    expected = ["user four", "assistant answer to four"]
                elif case == "result_only_distinct":
                    fourth[1].pop("message_uid")
                    incoming = [*kept, *fourth]
                    expected = ["user four", "assistant answer to four"]
                elif case == "anchor_replay":
                    engine._store._conn.execute(
                        "UPDATE host_uid_bindings SET proof_kind = 'anchor_replay' WHERE store_id = ?",
                        (call_sid,),
                    )
                    engine._store._conn.commit()
                    incoming = [*kept, *fourth]
                    expected = ["user four", "assistant answer to four"]
                elif case == "version":
                    engine._store._conn.execute(
                        "UPDATE host_uid_bindings SET kind = 'version' WHERE store_id = ?",
                        (call_sid,),
                    )
                    engine._store._conn.commit()
                    incoming = [*kept, *fourth]
                    expected = ["user four", "assistant answer to four"]
                else:
                    engine.ingest([*kept, *third, *turn("tail", "call_tail", "Bern", "snow")])
                    fifth = turn("five", "call_0_d3", "Oslo", "mist")
                    incoming = [*kept, *fourth, *fifth]
                    expected = ["user four", "assistant answer to four", "user five", "assistant answer to five"]
            before = len(_stored(engine))
            engine.ingest(incoming)
            assert _stored(engine)[before:] == expected, case
        finally:
            engine.shutdown()


def test_reused_call_id_after_undone_call_without_result_is_stored(tmp_path, monkeypatch):
    engine = _make_engine(tmp_path, monkeypatch)
    turn = _turn_factory()
    try:
        kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
        engine.ingest(kept)
        # Stopped turn: call was stored with no result before /undo.
        stopped = turn("three", "call_0_d3", "Lima", "fog")[:2]
        engine.ingest([*kept, *stopped])
        before = len(_stored(engine))
        engine.ingest([*kept, *turn("four", "call_0_d3", "Cairo", "wind")])
        assert _stored(engine)[before:] == [
            "user four",
            'call {"city": "Cairo"}',
            "tool wind",
            "assistant answer to four",
        ]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on"])
def test_reused_call_id_late_result_for_stored_newer_call_is_stored(tmp_path, monkeypatch, mode):
    engine = _make_engine(tmp_path, monkeypatch)
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    turn = _turn_factory()
    try:
        kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
        engine.ingest(kept)
        engine.ingest([*kept, *turn("three", "call_0_d3", "Lima", "fog")])
        fourth = turn("four", "call_0_d3", "Cairo", "wind")
        go_on = {"role": "user", "content": "go on", "message_uid": "m_go_on", "timestamp": 1_790_000_090.0}
        # First pass stores the replacement call before its result arrives.
        engine.ingest([*kept, fourth[0], fourth[1], go_on])
        before = len(_stored(engine))
        # Late result arrives between the stored call and "go on".
        engine.ingest([*kept, fourth[0], fourth[1], fourth[2], go_on])
        assert _stored(engine)[before:] == ["tool wind"]
        # Re-ingesting the same list does not store the late result twice.
        after = len(_stored(engine))
        engine.ingest([*kept, fourth[0], fourth[1], fourth[2], go_on])
        assert _stored(engine)[after:] == []
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on"])
def test_reused_call_id_late_result_rejects_same_uid_changed_call_args(tmp_path, monkeypatch, mode):
    engine = _make_engine(tmp_path, monkeypatch)
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    turn = _turn_factory()
    try:
        kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
        engine.ingest(kept)
        engine.ingest([*kept, *turn("three", "call_0_d3", "Lima", "fog")])
        fourth = turn("four", "call_0_d3", "Cairo", "wind")
        tokyo_call = {
            **fourth[1],
            "tool_calls": [{
                **fourth[1]["tool_calls"][0],
                "function": {
                    **fourth[1]["tool_calls"][0]["function"],
                    "arguments": json.dumps({"city": "Tokyo"}),
                },
            }],
        }
        go_on = {"role": "user", "content": "go on", "message_uid": "m_go_on", "timestamp": 1_790_000_090.0}
        engine.ingest([*kept, fourth[0], fourth[1], go_on])
        before = len(_stored(engine))
        engine.ingest([*kept, fourth[0], tokyo_call, fourth[2], go_on])
        assert not any(x.startswith("tool ") for x in _stored(engine)[before:])
    finally:
        engine.shutdown()


def test_reused_call_id_without_earlier_canonical_row_keeps_main_plan(tmp_path, monkeypatch):
    for case in ("cut_first", "non_canonical_prior", "absorbed_prior"):
        sub = tmp_path / case
        sub.mkdir()
        engine = _make_engine(sub, monkeypatch)
        turn = _turn_factory()
        try:
            if case == "cut_first":
                first = turn("one", "call_0", "Oslo", "rain")
                engine.ingest(first)
                replay = [
                    {k: v for k, v in row.items() if k not in ("timestamp", "message_uid")}
                    | {"message_uid": f"fresh_{i}"}
                    for i, row in enumerate(first[1:])
                ]
                before = len(_stored(engine))
                engine.ingest(replay)
                assert not any(x.startswith("call ") or x.startswith("tool ") for x in _stored(engine)[before:]), case
                continue
            kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
            engine.ingest(kept)
            engine.ingest([*kept, *turn("three", "call_0_d3", "Lima", "fog")])
            fourth = turn("four", "call_0_d3", "Cairo", "wind")
            if case == "non_canonical_prior":
                kept_uids = [row["message_uid"] for row in kept]
                engine._store._conn.execute(
                    f"UPDATE host_uid_bindings SET kind = 'version' WHERE uid IN ({','.join('?' * len(kept_uids))})",
                    kept_uids,
                )
                engine._store._conn.commit()
                incoming = [*kept, *fourth]
            else:
                absorbed_kept = [{**row, "_absorbed_message_uids": [f"m_abs_{i}"]} for i, row in enumerate(kept)]
                incoming = [*absorbed_kept, *fourth]
            before = len(_stored(engine))
            engine.ingest(incoming)
            assert _stored(engine)[before:] == ["user four", "assistant answer to four"], case
        finally:
            engine.shutdown()


def test_reused_call_id_negative_caller_and_legacy_undone_guards(tmp_path, monkeypatch):
    for case in ("tainted_caller", "anchor_replay_caller", "version_caller", "older_caller", "absorbed_caller", "legacy_undone_no_result"):
        sub = tmp_path / case
        sub.mkdir()
        engine = _make_engine(sub, monkeypatch)
        turn = _turn_factory()
        try:
            kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
            engine.ingest(kept)
            if case == "legacy_undone_no_result":
                stopped = turn("three", "call_0_d3", "Lima", "fog")[:2]
                stopped[1].pop("message_uid")
                go_on = {"role": "user", "content": "go on", "message_uid": "m_go_on", "timestamp": 1_790_000_090.0}
                engine.ingest([*kept, *stopped, go_on])
                before = len(_stored(engine))
                fourth = turn("four", "call_0_d3", "Cairo", "wind")
                engine.ingest([*kept, fourth[0], fourth[1], fourth[2], go_on])
                assert _stored(engine)[before:] == ["user four"], case
                continue
            third = turn("three", "call_0_d3", "Lima", "fog")
            go_on = {"role": "user", "content": "go on", "message_uid": "m_go_on", "timestamp": 1_790_000_090.0}
            fourth = turn("four", "call_0_d3", "Cairo", "wind")
            if case == "anchor_replay_caller":
                # Undone call stored with no result and bound via anchor_replay, cursor past go_on,
                # then rewritten call + unbound result before go_on.
                engine.ingest([*kept, third[0], third[1], go_on])
                call_sid = next(
                    int(r["store_id"]) for r in engine._store.get_session_messages("S", limit=100)
                    if r.get("tool_calls") and r["tool_calls"][0]["id"] == "call_0_d3"
                )
                engine._store._conn.execute(
                    "UPDATE host_uid_bindings SET proof_kind = 'anchor_replay' WHERE store_id = ?",
                    (call_sid,),
                )
                engine._store._conn.commit()
                rewritten_call = {**fourth[1], "message_uid": third[1]["message_uid"]}
                before = len(_stored(engine))
                engine.ingest([*kept, fourth[0], rewritten_call, fourth[2], go_on])
                assert not any(x.startswith("tool ") for x in _stored(engine)[before:]), case
                continue
            engine.ingest([*kept, *third])
            if case == "older_caller":
                # Caller is the older turn's call (sid < latest_result_sid), not a newer replacement call.
                before = len(_stored(engine))
                engine.ingest([*kept, third[0], third[1], fourth[2], go_on])
                assert not any(x.startswith("tool ") for x in _stored(engine)[before:]), case
                continue
            engine.ingest([*kept, fourth[0], fourth[1], go_on])
            call_sid = max(
                int(r["store_id"]) for r in engine._store.get_session_messages("S", limit=100)
                if r.get("tool_calls") and r["tool_calls"][0]["id"] == "call_0_d3"
            )
            if case == "tainted_caller":
                engine._store._conn.execute(
                    "UPDATE host_uid_bindings SET disagree_seen = 1 WHERE store_id = ?",
                    (call_sid,),
                )
                engine._store._conn.commit()
                caller_msg = fourth[1]
            elif case == "version_caller":
                engine._store._conn.execute(
                    "UPDATE host_uid_bindings SET kind = 'version' WHERE store_id = ?",
                    (call_sid,),
                )
                engine._store._conn.commit()
                caller_msg = fourth[1]
            else:
                caller_msg = {**fourth[1], "_absorbed_message_uids": ["m_abs"]}
            before = len(_stored(engine))
            engine.ingest([*kept, fourth[0], caller_msg, fourth[2], go_on])
            assert not any(x.startswith("tool ") for x in _stored(engine)[before:]), case
        finally:
            engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on"])
def test_reused_call_id_result_before_cursor_after_undone_call_without_result_is_stored(tmp_path, monkeypatch, mode):
    engine = _make_engine(tmp_path, monkeypatch)
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    turn = _turn_factory()
    try:
        kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
        engine.ingest(kept)
        # Stopped turn: the call never got a result and the user typed on, so the cursor lies past the new result.
        stopped = turn("three", "call_0_d3", "Lima", "fog")[:2]
        go_on = {"role": "user", "content": "go on", "message_uid": "m_go_on", "timestamp": 1_790_000_090.0}
        engine.ingest([*kept, *stopped, go_on])
        before = len(_stored(engine))
        fourth = turn("four", "call_0_d3", "Cairo", "wind")
        # The second pass sends the same list again: nothing may be stored twice.
        for _ in range(2):
            engine.ingest([*kept, *fourth])
            assert _stored(engine)[before:] == [
                "user four",
                'call {"city": "Cairo"}',
                "tool wind",
                "assistant answer to four",
            ]
        rows = engine._store.get_session_messages("S", limit=100)
        assert [r["tool_calls"][0]["function"]["arguments"] for r in rows
                if r.get("tool_calls") and r["tool_calls"][0]["id"] == "call_0_d3"] == ['{"city": "Lima"}', '{"city": "Cairo"}']
        assert [r["content"] for r in rows if r.get("tool_call_id") == "call_0_d3"] == ["wind"]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("case", ["undone rows", "newer call"])
def test_reused_call_id_beside_a_row_with_a_second_binding_is_not_stored(tmp_path, monkeypatch, case):
    """A stored row that is also bound to another uid proves nothing, although it has a clean binding of its own."""
    engine = _make_engine(tmp_path, monkeypatch)
    turn = _turn_factory()

    def bind_again(row):
        lineage, _ = engine._host_uid_lineage_key()
        with engine._store.atomic():
            engine._store._conn.execute(
                "INSERT INTO host_uid_bindings "
                "(store_id, uid, lineage_key, kind, binding_version, proof_kind, created_at, disagree_seen) "
                "VALUES (?, ?, ?, 'alias_candidate', 1, 'stored_new', 1.0, 0)",
                (row["store_id"], f"m_other_{row['store_id']}", lineage))

    try:
        kept = [*turn("one", "call_0", "Oslo", "rain"), *turn("two", "call_0_d2", "Rome", "sun")]
        engine.ingest(kept)
        engine.ingest([*kept, *turn("three", "call_0_d3", "Lima", "fog")])
        user, call, result, answer = turn("four", "call_0_d3", "Cairo", "wind")
        go_on = {"role": "user", "content": "go on", "message_uid": "m_go_on", "timestamp": 1_790_000_090.0}
        if case == "newer call":
            engine.ingest([*kept, user, call, go_on])
        rows = [r for r in engine._store.get_session_messages("S", limit=100)
                if "call_0_d3" in (r.get("tool_call_id"), *(c["id"] for c in r.get("tool_calls") or ()))]
        assert len(rows) == (3 if case == "newer call" else 2)
        for row in rows[-1:] if case == "newer call" else rows:
            bind_again(row)
        before = len(_stored(engine))
        engine.ingest([*kept, user, call, result, go_on] if case == "newer call" else [*kept, user, call, result, answer])
        assert _stored(engine)[before:] == ([] if case == "newer call" else ["user four", "assistant answer to four"])
    finally:
        engine.shutdown()
