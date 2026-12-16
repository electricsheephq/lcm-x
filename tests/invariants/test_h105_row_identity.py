"""I1, floor report B13 rows 1 and 3: one host row, seen live, on the next turn and after a restart, is stored once.

Rows are built as Hermes v1.0.5 (e84079c395) builds them, each with the host's ``message_uid`` and stamp. Model-only
notes are copied below; ``test_note_copies_match_the_host`` checks them against the host's own helpers.
- model note: gateway/slash_commands_model.py:243; skills note: gateway/slash_commands.py:1358-1372 and
  hermes_cli/cli_info_mixin.py:1186-1193; speech note: speech/synthesis/streaming.py:55. Order: gateway/run_turn_runner.py
  :1084-1149 (model, resume, skills outermost); CLI hermes_cli/cli_chat_turn_mixin.py:538-552 (model, skills, speech).
- clip note kept in the saved row: run_turn_runner.py:1185-1188 with gateway/run_inbound_native_media.py:113-121.
- saved row: agent/turn_finalizer.py:296 rewrites the live dict in place; agent/session_persistence.py:74-84 keeps the
  live text as ``api_content`` and :203 saves ``tool_name or name``; session_rules/turns.py:1341-1345 saves audio as a
  marker. Name-only tool rows: agent/turn_tool_round.py:126-133; restored rows carry ``tool_name`` (persistence/
  conversation/messages.py:619).
"""
from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from tests.harness import engine_context

TEXT = "please summarise the log"
MODEL = ("[Note: model was just switched from model-a to model-b via router. "
         "Adjust your self-identification accordingly.]")
SKILL = {"name": "grep-logs", "description": "search logs [beta] for errors"}
SKILLS = "\n".join(["[USER INITIATED SKILLS RELOAD:", "", "Added Skills:", "    - grep-logs: search logs [beta] for errors",
                    "", "Use skills_list to see the updated catalog.]"])
SPEECH = "[Note: the user interrupted your previous spoken reply before it finished.]"
RESUME = ("[System note: The previous turn was interrupted by a gateway restart; the gateway is now back online. "
          "Any restart/shutdown command in the history has already run — do NOT re-execute or verify it. The user's "
          "NEW message below comes first. If it asks to continue, or steers or corrects the interrupted task, carry on "
          "with that task from the preserved conversation history. If it cancels the task or asks about something "
          "else, follow the new message instead and do not resume the old task unasked. Do NOT re-run tool calls "
          "whose results already appear in the history — resume from the first step that has no recorded result. "
          "A tool call with no recorded result has an UNKNOWN effect: inspect current state before retrying it. If "
          "the effect cannot be verified and retrying could duplicate an external or irreversible action, stop and "
          "ask the user one specific question about that step.]")
CLIP_PATH = "/cache/audio/a1_b2_memo.ogg"
CLIP = ("[The user sent an audio file attachment: 'memo.ogg'. It is saved at: /cache/audio/a1_b2_memo.ogg. Its "
        "content is not inlined here. If the user's request involves what the audio contains, transcribe or process "
        "it yourself — for example by passing the path to a transcription or media tool — instead of asking the user "
        "to describe it. Only ask what to do with it if their intent is genuinely unclear.]"
        "\n[Not attached natively: a1_b2_memo.ogg: it could not be prepared]")
AUDIO = [{"type": "text", "text": TEXT}, {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}]
AUDIO_SAVED = TEXT + "\n[audio omitted: not kept in saved history]"


@pytest.fixture(autouse=True)
def uid_mode(monkeypatch: pytest.MonkeyPatch) -> str:
    """``H105_UID_MODE`` (test-only) sets LCM_HOST_MESSAGE_UID (config.py:305-322, read live; shadow by default)."""
    from hermes_lcm.config import host_message_uid_mode

    if mode := os.environ.get("H105_UID_MODE"):
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    return host_message_uid_mode()


def note(text: str, *notes: str) -> str:
    """hermes_cli/cli_render.py:855 and run_turn_runner.py:1077 on a string: each note goes in front."""
    for item in notes:
        text = f"{item}\n\n{text}"
    return text


# shape: (live content, saved content). The model note is the positive control.
USER_SHAPES = {
    "model-switch": (note(TEXT, MODEL), TEXT),
    "skills-reload": (note(TEXT, SKILLS), TEXT),
    "speech-interrupted": (note(TEXT, SPEECH), TEXT),
    "stacked-cli": (note(TEXT, MODEL, SKILLS, SPEECH), TEXT),
    "stacked-gateway": (note(TEXT, MODEL, RESUME, SKILLS), TEXT),
    "resume-guidance": (note(TEXT, RESUME), TEXT),
    "clip-path": (note(TEXT, MODEL, CLIP), note(TEXT, CLIP)),
    "audio-part": (AUDIO, AUDIO_SAVED),
}


def row(role: str, content: Any, stamp: float, uid: str, **extra: Any) -> dict[str, Any]:
    return {"role": role, "content": content, "timestamp": stamp, "message_uid": uid.encode().hex().ljust(32, "0"), **extra}


def outcome(engine: Any, phase_counts: dict, label: str, expected: int) -> None:
    rows = engine._store.get_session_messages("S")
    phase_counts[label] = len(rows)
    phase_counts[label + "_tool_names"] = [r.get("tool_name") for r in rows if r["role"] == "tool"]
    phase_counts[label + "_users"] = [str(r["content"])[:40] for r in rows if r["role"] == "user"]
    phase_counts[label + "_reconcile"] = {k: engine._last_ingest_reconciliation.get(k)
                                         for k in ("action", "reason", "cursor")}
    phase_counts[label + "_expected"] = expected


def verdict(counts: dict) -> str:
    gaps = [counts[p] - counts[p + "_expected"] for p in ("live", "next", "restart")]
    return "neither" if not any(gaps) else "duplicated" if max(gaps) > 0 else "lost"


def three_phases(tmp_path: Path, live: list[dict], next_turn, restored: list[dict]) -> dict:
    """Live ingest, the next turn in process, then a cold restart fed the rows as the host restores them."""
    counts: dict[str, Any] = {}
    with engine_context(tmp_path, window=128000, session_id="S", conversation_id="conv") as engine:
        engine.ingest(live)
        outcome(engine, counts, "live", len(live))
        view = next_turn(live)
        engine.ingest(view)
        outcome(engine, counts, "next", len(view))
    with engine_context(tmp_path, window=128000, session_id="S", conversation_id="conv") as engine:
        view = [*deepcopy(restored), row("assistant", "second reply", 31., "a2"), row("user", "third", 40., "u3")]
        engine.ingest(view)
        outcome(engine, counts, "restart", len(view))
    counts["label"], counts["uid_mode"] = verdict(counts), os.environ.get("LCM_HOST_MESSAGE_UID", "unset")
    print("ROWS-A " + json.dumps(counts, sort_keys=True))
    return counts


def assert_once(counts: dict) -> None:
    assert counts["label"] == "neither", counts
    assert counts["restart_reconcile"]["action"] != "persisted batch", counts  # a cursor-0 re-ingest


@pytest.mark.parametrize("next_turn", ["same-dict", "transcript"])
@pytest.mark.parametrize("shape", list(USER_SHAPES))
def test_user_row_with_host_note_is_stored_once(tmp_path: Path, shape: str, next_turn: str) -> None:
    live_content, saved_content = USER_SHAPES[shape]
    head = [row("user", "earlier request", 10., "u0"), row("assistant", "earlier reply", 11., "a0")]
    current = row("user", deepcopy(live_content), 20., "u1")
    tail = [row("assistant", "reply", 21., "a1"), row("user", "next request", 30., "u2")]
    sidecar = {"api_content": live_content} if isinstance(live_content, str) else {}  # an audio list has none
    saved = [*head, row("user", saved_content, 20., "u1", **sidecar), *tail]

    def advance(live: list[dict]) -> list[dict]:
        if next_turn == "transcript":  # the gateway rebuilds history from the saved rows each turn
            return deepcopy(saved)
        if isinstance(live_content, str):  # the CLI finalizer's in-place override; an audio list has none
            live[-1]["content"] = saved_content
        return [*live, *deepcopy(tail)]

    assert_once(three_phases(tmp_path, [*deepcopy(head), current], advance, saved))


INVALID = "Tool 'no_such_tool' does not exist. Available tools: probe"  # agent/conversation_loop.py:1140
TOOL_SHAPES = {  # shape: (keys on the live first result, keys on the restored first result)
    "name-only": ({"name": "no_such_tool"}, {"tool_name": "no_such_tool"}),
    "tool_name-only": ({"tool_name": "no_such_tool"}, {"tool_name": "no_such_tool"}),
    "both-keys": ({"name": "no_such_tool", "tool_name": "no_such_tool"}, {"tool_name": "no_such_tool"}),
    "stored-null-then-name": ({"name": "no_such_tool"}, {"name": "no_such_tool"}),
}


@pytest.mark.parametrize("restore", ["cli", "gateway"])
@pytest.mark.parametrize("shape", list(TOOL_SHAPES))
def test_tool_row_name_keys_store_once(tmp_path: Path, shape: str, restore: str) -> None:
    """A mixed batch: the invalid call's result first (turn_tool_round.py:126-133), then a real result.
    The gateway restore drops the stamp of every tool-call and tool row (gateway/run.py:1267-1270)."""
    live_keys, restored_keys = TOOL_SHAPES[shape]
    calls = [{"id": f"call_{n}", "type": "function", "function": {"name": n, "arguments": "{}"}}
             for n in ("no_such_tool", "probe")]

    def batch(first_keys: dict) -> list[dict]:
        return [row("user", "run the probes", 10., "u0"), row("assistant", "", 11., "a0", tool_calls=deepcopy(calls)),
                row("tool", INVALID, 12., "t0", tool_call_id="call_no_such_tool", **first_keys),
                row("tool", "probe ok", 13., "t1", tool_call_id="call_probe", name="probe", tool_name="probe"),
                row("assistant", "done", 14., "a1")]

    restored = batch(restored_keys)
    restored[3].pop("name")  # a restored row carries tool_name only
    for item in restored[1:4] if restore == "gateway" else ():
        item.pop("timestamp")
    counts = three_phases(tmp_path, batch(live_keys), lambda live: [*live, row("user", "next", 30., "u2")],
                          [*restored, row("user", "next", 30., "u2")])
    assert_once(counts)


def test_note_copies_match_the_host() -> None:
    """Run with the host tree importable; a host that changes a note's form turns this red."""
    src = os.environ.get("LCM_REAL_HERMES_SRC")
    if not src:
        pytest.skip("set LCM_REAL_HERMES_SRC to a Hermes source tree")
    from gateway.run import build_resume_recovery_note
    from hermes_cli.cli_info_mixin import _skill_line
    from hermes_cli.cli_render import _prepend_note_to_message
    from session_rules.turns import _durable_content
    from speech.synthesis.streaming import SPEECH_INTERRUPTED_NOTE

    assert SPEECH == SPEECH_INTERRUPTED_NOTE
    assert note(TEXT, RESUME) == build_resume_recovery_note("restart_timeout", TEXT, interactive=True, history=())
    assert SKILLS.splitlines()[3] == _skill_line(SKILL)
    cli = _prepend_note_to_message(_prepend_note_to_message(_prepend_note_to_message(TEXT, MODEL), SKILLS), SPEECH)
    assert cli == USER_SHAPES["stacked-cli"][0]
    sources = {name: (Path(src) / name).read_text(encoding="utf-8") for name in (
        "gateway/slash_commands_model.py", "gateway/slash_commands.py", "hermes_cli/cli_info_mixin.py")}
    assert 'f"[Note: model was just switched from {' in sources["gateway/slash_commands_model.py"]
    for line in ('"[USER INITIATED SKILLS RELOAD:"', '"Added Skills:"', '"Use skills_list to see the updated catalog.]"'):
        assert all(line in sources[name] for name in ("gateway/slash_commands.py", "hermes_cli/cli_info_mixin.py"))
    absent = []
    if (Path(src) / "gateway/run_inbound_native_media.py").is_file():  # v1.0.5 only
        from gateway.run_inbound import GatewayInboundMixin
        head = GatewayInboundMixin._prepend_inbound_media_file_notes("", [CLIP_PATH], []).rstrip()
        assert CLIP == head + "\n[Not attached natively: a1_b2_memo.ogg: it could not be prepared]"
    else:
        absent.append("clip-path")
    saved_audio = _durable_content(deepcopy(AUDIO))
    if saved_audio == TEXT:  # a host without the omission marker drops the audio part
        absent.append("audio-part")
    else:
        assert saved_audio == AUDIO_SAVED
    print("ROWS-A absent on this host: " + json.dumps(absent))


@pytest.mark.parametrize("shape", ["model-switch", "resume-guidance"])
def test_noted_row_through_compaction_is_stored_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     shape: str) -> None:
    """The preflight compress sees the noted row last; the finalizer then rewrites that dict in place to the clean
    text before ``post_llm_call`` hands ``list(messages)`` to LCM-X's turn-end ingest (agent/turn_finalizer.py:799
    -> :298, then :519-527; v1.0.3 :784 -> :285, then :506-514). The compress pass ingests at compaction.py:3599."""
    from tests.harness import ScriptedSummarizer, pin_char_counter

    pin_char_counter(monkeypatch)
    ScriptedSummarizer("healthy").install(monkeypatch)
    live_content, saved_content = USER_SHAPES[shape]
    history = [row(role, f"{role} turn {i}: " + "context words " * 40, 10. + i, f"{role[0]}{i}")
               for i in range(16) for role in ("user", "assistant")]
    counts: dict[str, Any] = {}

    def person(engine: Any, label: str) -> None:
        rows = engine._store.get_session_messages("S")
        mine = [str(r["content"])[:40] for r in rows if r["role"] == "user" and str(r["content"]).endswith(TEXT)]
        counts[label] = {"rows": len(rows), "person": len(mine), "heads": mine}

    with engine_context(tmp_path, window=128000, session_id="S", conversation_id="conv", fresh_tail_count=4,
                        leaf_chunk_tokens=400, context_threshold=0.001) as engine:
        view = list(engine.compress([*deepcopy(history), row("user", live_content, 100., "u1")], force=True))
        counts["status"] = [engine._last_compression_status, engine._last_compression_noop_reason]
        counts["uid_mode"] = os.environ.get("LCM_HOST_MESSAGE_UID", "unset")
        counts["last_row_noted"] = view[-1].get("content") == live_content
        person(engine, "after_compress")
        view[-1]["content"] = saved_content  # the finalizer's in-place override
        view.append(row("assistant", "reply", 101., "a1"))
        engine.ingest(list(view))
        person(engine, "after_turn_end")
        engine.ingest([*view, row("user", "next request", 110., "u2")])
        person(engine, "after_next_turn")
    print("ROWS-A-E2E " + shape + " " + json.dumps(counts, sort_keys=True))
    assert counts["status"][0] == "compacted", counts
    assert [counts[k]["person"] for k in ("after_compress", "after_turn_end", "after_next_turn")] == [1, 1, 1], counts
