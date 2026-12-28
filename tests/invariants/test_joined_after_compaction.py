"""What the next agent sees after a cut, an update or a stopped compaction."""
import sys
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from types import ModuleType

import pytest

from hermes_lcm import host_uid_emit, message_content
from hermes_lcm.compaction import CompactionMixin
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _covered, _rows, _stage, summaries as summaries
from tests.test_issue_2989_picture_message_once import FORMS, asked, saved


@contextmanager
def opened(path, window=200_000, **settings):
    config = LCMConfig(database_path=str(path / "lcm.db"), embeddings_enabled=False, **settings)
    engine = LCMEngine(config=config, hermes_home=str(path))
    try:
        engine.on_session_start("S", platform="telegram", context_length=window, conversation_id="conv")
        yield engine
    finally:
        engine.shutdown()


def row(n, text, role="user", **extra):
    return dict(role=role, timestamp=1_790_000_000.0 + n, message_uid=f"uid-{n:04d}", content=text, **extra)


@pytest.fixture(autouse=True)
def host(tmp_path, monkeypatch):
    _state_db(tmp_path, [("S", None, None)])
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
@pytest.mark.parametrize("times", [False, True])
def test_saved_picture_behind_a_summary_is_not_a_new_question(tmp_path, monkeypatch, mode, times):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    stamps, clock = ModuleType("gateway.message_timestamps"), ModuleType("hermes_time")

    def formatted(at, tz=timezone.utc):
        return f"[{datetime.fromtimestamp(at, tz):%a %Y-%m-%d %H:%M:%S %Z}]"

    stamps.format_message_timestamp = formatted
    clock.get_timezone = lambda: timezone.utc
    monkeypatch.setitem(sys.modules, stamps.__name__, stamps)
    monkeypatch.setitem(sys.modules, clock.__name__, clock)
    monkeypatch.setattr(message_content, "_host_time", None, raising=False)

    cut, before = cut_media(tmp_path, asked("look", 1), saved("look", 1), tools=False)
    if mode != "off":
        assert cut[0]["_absorbed_message_uids"] == ["uid-0003"]
    if times:
        for message in cut:
            if message["role"] == "user":
                message["content"] = stamps.format_message_timestamp(message["timestamp"]) + " " + message["content"]
    with opened(tmp_path) as engine:
        engine.ingest(cut)
        assert _rows(engine) == before


def cut_media(tmp_path, parts, shown, system=False, tools=True):
    call = {"id": "see", "type": "function", "function": {"name": "look", "arguments": "{}"}}
    pair = [row(4, "", "assistant", tool_calls=[call]), row(5, "two cats", "tool", tool_call_id="see")] if tools else []
    rows = [row(1, "hello"), row(2, "hi", "assistant"), row(3, parts), *pair,
            row(4 + len(pair), "two cats", "assistant"), row(5 + len(pair), "what else?"),
            row(6 + len(pair), "a dog", "assistant")]
    with opened(tmp_path) as engine:
        engine.ingest(deepcopy(rows))
        _stage(engine, 0, [1, 2])
        before = _rows(engine)
        block = engine._render_summary_part(engine._dag.get_node(1))
        front = [{"role": "system", "content": "Help."}] if system else []
        view = [*front, {"role": "user", "content": block + "\n\nhello"}, rows[1], row(3, shown), *rows[3:]]
        cut, *_ = engine._survival_cut(view, len(front) + 1, 1000, True, "emergency", {}, whole_turns=True)
        assert cut and len(cut) < len(view)
        head = cut[len(front)]
        assert head["content"] == block + "\n\n" + shown
        assert cut[len(front) + 1:] == rows[3:] and _covered(engine) == [1, 2] and len(before) == len(rows)
        head.setdefault("message_uid", "new-head")
        head["timestamp"] = 1_790_000_100.0
        return cut, before


@pytest.mark.parametrize("form", ["two pictures", "sound", "desktop, after a restart", "literal mark"])
@pytest.mark.parametrize("system", [False, True])
def test_only_the_saved_message_behind_the_summary_is_known(tmp_path, form, system):
    caption = "what does [screenshot] mean?"
    parts, shown = (asked(caption, 1), saved(caption, 1)) if form == "literal mark" else FORMS[form]
    cut, before = cut_media(tmp_path, parts, shown, system=system)
    with opened(tmp_path) as engine:
        engine.ingest(cut)
        assert _rows(engine) == before
        assert engine._get_store_id_map_for_messages(cut)[id(cut[int(system)])] == 3


@pytest.mark.parametrize("change", ["heading", "picture", "words", "another picture", "other id"])
def test_a_persons_addition_to_a_join_is_stored(tmp_path, change):
    cut, before = cut_media(tmp_path, asked("look", 1), saved("look", 1))
    head = cut[0]
    if change == "heading":
        head["content"] = head["content"].splitlines()[0] + "\n\n" + saved("look", 1)
    elif change == "picture":
        head["content"] = head["content"].replace("/m/1.png", "/m/2.png")
    elif change == "words":
        head["content"] += "\nDo not send it"
    elif change == "another picture":
        head["content"] += "\n[screenshot]"
    else:
        head["_absorbed_message_uids"] = ["new-picture"]
    with opened(tmp_path) as engine:
        engine.ingest(deepcopy(cut))
        after = _rows(engine)
        assert after[:len(before)] == before
        assert [(r["role"], r["content"]) for r in after[len(before):]] == [("user", head["content"])]


def test_instruction_behind_an_old_file_reference_survives_restart(tmp_path, monkeypatch, summaries):
    settings = dict(fresh_tail_count=2, leaf_chunk_tokens=200, context_threshold=0.005,
                    large_output_externalization_enabled=True)
    rows = [row(n, f"line {n} " + "word " * 200, "assistant" if n % 2 == 0 else "user") for n in range(1, 13)]
    rows.append(row(13, "word " * 22_000))
    # Older writers did not flag quoted marks. There are no quotations until the next start.
    with monkeypatch.context() as old, opened(tmp_path, **settings) as engine:
        payload = CompactionMixin._compress_commit_proof_payload
        old.setattr(CompactionMixin, "_compress_commit_proof_payload",
                    lambda *a, **kw: {k: v for k, v in payload(*a, **kw).items() if k != "quoted_marks"})
        engine.ingest(deepcopy(rows))
        engine.note_turn_complete()
        history = engine.compress(deepcopy(rows), current_tokens=engine.threshold_tokens + 1)
        proof = engine._durable_commit_proof_payload()
        assert proof and "quoted_marks" not in proof
        before = _rows(engine)
        mark = history[-1]["content"]
        assert mark == before[-1]["content"]
        assert mark.startswith("[Externalized payload: ") and len(mark) < 2000
        assert len(before) == len(rows) and _covered(engine) and len(history) < len(rows)
        assert history[-1]["message_uid"] == rows[-1]["message_uid"]
        assert history[-1]["timestamp"] == rows[-1]["timestamp"]
        assert history[-2]["content"] == rows[-2]["content"]
        shown = "\n".join(m["content"] for m in history)
        assert all(f"node {node.node_id})" in shown for node in engine._dag.get_session_nodes("S"))
        covered = set(_covered(engine))
        assert all(r["store_id"] in covered or r["content"] in shown for r in before)
    history[-1] = {**history[-1], "content": mark + "\n\nCancel the booking"}
    for _ in range(2):
        with opened(tmp_path, **settings) as engine:
            engine.ingest(deepcopy(history))
            assert [r["content"] for r in _rows(engine)[:len(before)]] == [r["content"] for r in before]
            added = _rows(engine)[len(before):]
            assert [(r["role"], r["content"].endswith("Cancel the booking")) for r in added] == [("user", True)]
