"""Regression cases for forced overflow on restored and host-counted prompts."""

import json
from unittest.mock import Mock

import pytest

import hermes_lcm.engine as engine_module
import hermes_lcm.survival_fit as survival_fit
import hermes_lcm.tokens as tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_message_tokens, count_messages_tokens


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("LCM_DATABASE_PATH", raising=False)
    monkeypatch.setattr(survival_fit, "_host_estimate", lambda messages: None)
    monkeypatch.setattr(tokens, "count_tokens", lambda text: len(text) // 4 if text else 0)
    monkeypatch.setattr(
        engine_module,
        "summarize_with_escalation",
        Mock(return_value=("Earlier file reads.\nExpand for details about: file reads", 1)),
    )
    instances = []

    def make(max_assembly_tokens=0, **config_overrides):
        engine = LCMEngine(
            config=LCMConfig(
                database_path=str(tmp_path / f"lcm-{len(instances)}.db"),
                context_threshold=0.666,
                reserve_tokens_floor=40_000,
                max_assembly_tokens=max_assembly_tokens,
                embeddings_enabled=False,
                empty_lifecycle_gc_enabled=False,
                **config_overrides,
            ),
            hermes_home=str(tmp_path),
        )
        instances.append(engine)
        engine.on_session_start("issue-3072", conversation_id="restored", context_length=200_000)
        return engine

    yield make

    for engine in reversed(instances):
        engine.shutdown()


def _read_file(call_id, arguments, result):
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps(arguments)},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": result},
    ]


def _restored_messages():
    messages = []
    for index in range(230):
        messages.extend(
            [
                {"role": "user", "content": f"USER-TURN-{index}: please look at file {index}"},
                *_read_file(
                    f"call-{index}",
                    {"file": f"f{index}.txt"},
                    f"TOOL-{index}: " + "lorem ipsum " * (4000 // 12),
                ),
                {"role": "assistant", "content": f"Done with file {index}."},
            ]
        )
    messages.append({"role": "user", "content": "NEWEST-USER-TURN: summarise what you found"})
    return messages


def _middle_of_tool_turn(messages):
    newest = {
        "role": "user",
        "content": "NEWEST-USER-TURN: read the big file please " + "x" * 200,
    }
    return (
        [*messages[:-1], newest, *_read_file("latest", {}, "BIG " * 500)],
        newest,
    )


def _user_contents(messages):
    return [row["content"] for row in messages if row["role"] == "user"]


def _report(engine, source, observed, result, cap):
    status = engine.get_status()
    failed = status["overflow_recovery_failed"]
    print(
        f"rows_in={len(source)} list_tokens={count_messages_tokens(source)} "
        f"observed={observed} cap={cap} rows_out={len(result)} "
        f"status={engine._last_compression_status} failed={failed}"
    )
    return failed


def test_restored_prompt_keeps_newest_user_with_bounded_overhead(make_engine):
    engine = make_engine()
    messages = _restored_messages()
    observed = int(count_messages_tokens(messages) * 2.149)
    assert len(messages) == 921
    assert engine._should_force_overflow_recovery(observed_tokens=observed, messages=messages)
    cap = engine._overflow_recovery_assembly_cap(observed_tokens=observed, messages=messages)

    result = engine.compress(messages, current_tokens=observed)

    failed = _report(engine, messages, observed, result, cap)
    assert messages[-1]["content"] in _user_contents(result)
    assert cap == 80_000
    assert engine._last_compression_status == "compacted"
    assert failed is False


@pytest.mark.parametrize("mid_tool_group", [False, True], ids=["user-last", "mid-tool-group"])
def test_committed_leaf_at_cap_one_keeps_newest_user(make_engine, monkeypatch, mid_tool_group):
    engine = make_engine()
    messages = _restored_messages()
    newest = messages[-1]
    if mid_tool_group:
        messages, newest = _middle_of_tool_turn(messages)
    monkeypatch.setattr(engine, "_overflow_recovery_assembly_cap", lambda **kwargs: 1)
    observed = int(count_messages_tokens(messages) * 2.149)

    result = engine.compress(messages, current_tokens=observed)

    failed = _report(engine, messages, observed, result, cap=1)
    assert _user_contents(result) == [newest["content"]]
    assert engine._last_compression_status == "compacted"
    assert failed is True


def test_committed_leaf_at_cap_forty_reports_over_cap_newest_user(make_engine, monkeypatch):
    engine = make_engine()
    messages, newest = _middle_of_tool_turn(_restored_messages())
    monkeypatch.setattr(engine, "_overflow_recovery_assembly_cap", lambda **kwargs: 40)
    observed = int(count_messages_tokens(messages) * 2.149)

    result = engine.compress(messages, current_tokens=observed)

    failed = _report(engine, messages, observed, result, cap=40)
    user_contents = _user_contents(result)
    assert any(
        f"Your latest message ({count_message_tokens(newest)} tokens) is stored "
        "but exceeds the recovery budget of 40 tokens" in content
        for content in user_contents
    ), result
    assert newest["content"] not in user_contents
    assert engine._last_compression_status == "compacted"
    assert failed is True


def test_recovery_nothing_fits_prefers_newest_over_cap_user(make_engine):
    engine = make_engine()
    old_user = {"role": "user", "content": "Earlier request"}
    messages, newest = _middle_of_tool_turn([old_user, {"role": "user", "content": "Replaced"}])

    result = engine._assemble_overflow_recovery_context(None, messages, assembly_cap_override=1)

    assert _user_contents(result) == [newest["content"]]


@pytest.mark.parametrize(
    ("max_assembly", "observed", "listed", "expected"),
    [
        (0, 507_004, 235_903, 80_000),
        (0, 322_730, 236_430, 80_000),
        (100_000, 152_000, 3_000, 50_000),
        (100_000, 250_000, 3_000, 50_000),
    ],
)
def test_overhead_clamps_at_half_effective_cap(make_engine, max_assembly, observed, listed, expected):
    engine = make_engine(max_assembly)
    messages = [{"role": "user", "content": "abcd" * (listed - 4)}]
    assert count_messages_tokens(messages) == listed
    # Below the clamp and at its boundary, retain the previous arithmetic.
    effective_cap = engine._effective_assembly_token_cap()
    for overhead in (0, 2_000, effective_cap // 2):
        assert engine._overflow_recovery_assembly_cap(
            observed_tokens=listed + overhead, messages=messages
        ) == effective_cap - overhead

    cap = engine._overflow_recovery_assembly_cap(observed_tokens=observed, messages=messages)

    assert cap == expected


@pytest.mark.parametrize("uid_mode", ["on", "off"])
@pytest.mark.parametrize("entry", ["overflow", "preflight"])
@pytest.mark.parametrize("observed", [152_000, 250_000])
def test_configured_cap_keeps_rows_with_large_host_count(
    make_engine, monkeypatch, uid_mode, entry, observed
):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", uid_mode)
    engine = make_engine(100_000, fresh_tail_count=4, leaf_chunk_tokens=1_000)
    messages = [
        {
            "role": "assistant" if index % 2 else "user",
            "content": f"Conversation row {index}. " + "Context from the restored session. " * 14,
        }
        for index in range(23)
    ]
    if uid_mode == "on":
        for index, row in enumerate(messages):
            row["message_uid"] = f"host-{index}"
    if entry == "preflight":
        assert engine.should_compress(prompt_tokens=observed)
        engine.should_compress_preflight(messages)
    cap = engine._overflow_recovery_assembly_cap(observed_tokens=observed, messages=messages)

    result = engine.compress(messages, current_tokens=observed, bypass_cooldown=(entry == "overflow"))

    failed = _report(engine, messages, observed, result, cap)
    assert messages[-1]["content"] in _user_contents(result)
    assert cap == 50_000
    assert failed is False
