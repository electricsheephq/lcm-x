"""A stub-only commit preserves the canonical head through replay (I1, I2)."""

import json
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.tokens import count_messages_tokens
from tests.behaviour.test_ingest_trace import reopen
from tests.harness import pin_char_counter
from tests.invariants.test_hotfix_host_shaped_passes import _stored_rows
from tests.invariants.test_issue_3006_post_refusal import _host_flush
from tests.test_compression_boundary import _host_merge_consecutive_users
from tests.test_host_uid_hygiene import _state_db
from tests.test_issue_671_stub_first_exit import (
    STUB,
    exit_engine,
    make_engine,  # noqa: F401
    run,
    stop_line,
    summaries,  # noqa: F401
    text_view,
    tool_pair,
    tool_view,
)
from tests.test_refused_compaction_rollback import _drain_session_end_maintenance


class KnownStubPairCopy(AssertionError):
    """Cold bind stored exactly the five known stub pairs again."""


@pytest.fixture(params=[False, True], ids=["no-system", "leading-system"])
def split_head_stub_exit(request, uid_mode, make_engine, summaries, monkeypatch, caplog, tmp_path):  # noqa: F811
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", uid_mode)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    pin_char_counter(monkeypatch)
    if uid_mode == "shadow":  # the shipped default: Hermes' own database says which chat an id belongs to
        _state_db(tmp_path / "hermes", [("issue-671-0", None, None)])
    model_only = request.param == "model-only"
    engine = exit_engine(make_engine, threshold_full_sweep_enabled=False, l3_truncate_tokens=1,
                         fresh_tail_count=4 if model_only else 2)
    assert host_uid_emit.identity_emit_enabled() == (uid_mode != "off")
    flush = _host_flush()

    def stamp(rows):
        stamped = flush(rows)
        if uid_mode != "off":
            stamped = [{**row, "message_uid": row.get("message_uid", f"{row['_row_id']:032x}")}
                       for row in stamped]
        return stamped

    head_index = int(bool(request.param))
    initial = text_view()
    if model_only:
        initial[-4:-2] = tool_pair("seed-tool", "seed tool result")
    first = run(engine, stamp(initial if request.param else initial[1:]), caplog)
    assert stop_line(caplog).group(2) == "1"
    if request.param:
        assert first[0]["role"] == "system"
    head = first[head_index]
    assert engine._is_verified_replay_scaffold_message(head)
    if model_only:
        assert head["content"].startswith("[Recent Summary (")
        assert head["display_metadata"] == {"model_only": True}
        assert [row["role"] for row in first[head_index + 1:head_index + 3]] == ["assistant", "tool"]
    else:
        assert head["role"] == first[head_index + 1]["role"] == "user"
    supplied = stamp([*first, *tool_view()[1:]])
    engine.ingest(supplied)
    engine.note_turn_complete()
    before = _stored_rows(engine)
    nodes = engine._dag.get_session_nodes(engine._session_id)
    supplied_before = deepcopy(supplied)  # the host's rows as sent, before any in-place change by the pass
    returned = run(engine, supplied, caplog)
    assert supplied == supplied_before, "the stub-only exit changed the host's rows in place"
    assert stop_line(caplog).group(1, 2) == ("stub_first_exit", "0")
    assert engine._dag.get_session_nodes(engine._session_id) == nodes
    assert _stored_rows(engine) == before, "stub-only pass copied or lost a durable row"
    assert engine._ingest_cursor == len(returned)
    assert engine._load_generated_ignored_placeholder_hash_counts() == (
        engine._generated_placeholder_digest_budget_for_active_replay(returned)
    )
    assert engine._load_generated_ignored_placeholder_hash_ordinals() == (
        engine._generated_placeholder_digest_ordinals_for_active_replay(returned)
    )
    status = engine._last_stub_first_exit
    assert status["tokens_after"] == count_messages_tokens(returned) <= status["target_tokens"]
    return engine, stamp, supplied, returned, before


@pytest.fixture
def replayed_stub_exit(bind, split_head_stub_exit, tmp_path):
    engine, stamp, supplied, returned, before = split_head_stub_exit

    new_rows = [{"role": "user", "content": "Check the final account."},
                *tool_pair("next-account", "final account result"),
                {"role": "assistant", "content": "The final account balances."}]
    with ExitStack() as engines:
        if bind == "cold":
            engine = reopen(engine, tmp_path, engines)
        live = stamp([*returned, *new_rows])
        engine.ingest(live)
        stored = _stored_rows(engine)
        assert stored[:len(before)] == before, "replay changed or lost a durable row"
        appended = stored[len(before):]
        assert [row[2:5] for row in appended[-len(new_rows):]] == [
            (row["role"], row["content"], row.get("tool_call_id")) for row in new_rows
        ], "replay lost, changed, or reordered the new rows"
        engine.ingest(deepcopy(live))
        assert _stored_rows(engine) == stored, "retry copied or lost a durable row"

    return supplied, returned, appended[:-len(new_rows)]


@pytest.mark.parametrize("uid_mode", ["off"])
def test_split_stub_exit_survives_rotation_with_host_merge(uid_mode, split_head_stub_exit):
    engine, stamp, supplied, returned, before = split_head_stub_exit
    parent, child = engine._session_id, "split-head-rotation-child"
    _drain_session_end_maintenance(engine)
    engine.on_session_end(parent, supplied)
    assert engine._compress_commit_proof["end_consumed"]
    engine.on_session_start(child, boundary_reason="compression", old_session_id=parent,
                            platform="cli", conversation_id=engine._conversation_id, context_length=200_000)
    assert engine._session_id == child
    assert _stored_rows(engine) == before, "rotation copied, changed, or lost a durable row"

    turn = [{"role": "user", "content": "New request after rotation."},
            {"role": "assistant", "content": "Reply after rotation."}]
    live = stamp(_host_merge_consecutive_users([*returned, *turn]))
    head_index = int(supplied[0]["role"] == "system")
    summary, retained = supplied[head_index:head_index + 2]
    assert live[head_index]["content"] == summary["content"] + "\n\n" + retained["content"]
    engine.ingest(live)

    after = _stored_rows(engine)
    assert after[:len(before)] == before, "replay changed or lost a durable row"
    assert not any(role == "user" and summary["content"] in content
                   for _, _, role, content, _, _ in after), "replay stored summary text as a user row"
    assert [row[1:5] for row in after[len(before):]] == [
        (child, row["role"], row["content"], None) for row in turn
    ], "replay copied a row or failed to store the new turn once in the child"
    engine.ingest(deepcopy(live))
    assert _stored_rows(engine) == after, "retry copied or lost a durable row"
    assert returned[:head_index + 2] == supplied[:head_index + 2], "stub-only exit rewrote the split head before rotation"


@pytest.mark.parametrize("uid_mode", ["off", "on"])
@pytest.mark.parametrize("bind", ["warm", "cold"])
def test_canonical_stub_exit_preserves_head_on_replay(bind, uid_mode, replayed_stub_exit):
    supplied, returned, extras = replayed_stub_exit
    if bind == "warm":
        assert not extras, "warm replay copied a row"
    else:
        head_index = int(supplied[0]["role"] == "system")
        summary = supplied[head_index]["content"]
        assert not any(
            role == "user" and summary in content for _, _, role, content, _, _ in extras
        ), "cold replay stored the summary or a folded carrier"

    assert len(returned) == len(supplied)
    expected = deepcopy(supplied)
    stubs = 0
    for index, (original, output) in enumerate(zip(supplied, returned)):
        if original.get("role") == "tool" and output.get("content", "").startswith(STUB):
            expected[index]["content"] = output["content"]
            stubs += 1
    assert stubs > 0
    assert returned == expected


@pytest.mark.parametrize("uid_mode", ["off", "on"])
@pytest.mark.parametrize("bind", ["cold"])
@pytest.mark.xfail(
    strict=True,
    raises=KnownStubPairCopy,
    reason="pre-existing cold-bind stub-pair copy (stub tier vs stored originals), tracked separately by the release manager",
)
def test_cold_stub_exit_copies_only_known_stub_pairs(bind, uid_mode, replayed_stub_exit):
    _, _, extras = replayed_stub_exit
    if not extras:
        return  # A repair must remove the strict xfail.

    observed = Counter()
    for _, _, role, content, tool_call_id, tool_calls in extras:
        if role == "assistant":
            call_ids = tuple(call["id"] for call in json.loads(tool_calls or "[]"))
        elif role == "tool" and content.startswith(STUB):
            call_ids = (tool_call_id,)
        else:
            pytest.fail(f"unexpected cold replay extra row with role {role} and tool call {tool_call_id}")
        observed[role, call_ids] += 1

    expected = Counter(
        (role, (f"call-{index}",)) for index in range(5) for role in ("assistant", "tool")
    )
    if observed != expected:
        pytest.fail(f"unexpected cold replay stub pairs: {observed}")
    raise KnownStubPairCopy("cold replay stored five assistant calls and their five tool stubs")


@pytest.mark.parametrize("uid_mode", ["shadow"])
@pytest.mark.parametrize("bind", ["warm", "cold"])
def test_stub_exit_copies_nothing_with_host_ids_as_shipped(bind, uid_mode, replayed_stub_exit):
    """#3073: the host's id says which stored row a stub stands for, and the file behind the stub proves it."""
    assert not replayed_stub_exit[2]


@pytest.mark.parametrize("uid_mode", ["off", "on"])
@pytest.mark.parametrize("bind", ["warm", "cold"])
@pytest.mark.parametrize("split_head_stub_exit", ["model-only"], indirect=True)
def test_model_only_stub_exit_preserves_head_on_replay(bind, uid_mode, replayed_stub_exit, record_property):
    supplied, returned, extras = replayed_stub_exit
    head = supplied[1]
    assert "timestamp" in head and "_row_id" in head
    record_property("head_preserved", returned[1] == head)
    record_property("head_keys", ",".join(sorted(returned[1])))
    record_property("extra_rows", len(extras))
    record_property("extra_roles", ",".join(row[2] for row in extras))
    assert returned[1] == head, "stub-only exit regenerated the model-only summary head"
    # The base already restores these four aged stub pairs on a cold bind.
    expected_calls = [f"call-{index}" for index in range(4)] if bind == "cold" else []
    assert [row[2] for row in extras] == ["assistant", "tool"] * len(expected_calls)
    assert [row[4] for row in extras[1::2]] == expected_calls
    assert [[call["id"] for call in json.loads(row[5])] for row in extras[::2]] == [
        [call_id] for call_id in expected_calls
    ]
