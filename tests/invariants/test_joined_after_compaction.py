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


@contextmanager
def opened(path, window=200_000, conversation_id="conv", **settings):
    config = LCMConfig(database_path=str(path / "lcm.db"), embeddings_enabled=False, **settings)
    engine = LCMEngine(config=config, hermes_home=str(path))
    try:
        engine.on_session_start("S", platform="telegram", context_length=window, conversation_id=conversation_id)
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

    caption = "look\n\n[Image attached at: /m/1.png]"
    parts = [{"type": "text", "text": caption},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "1" * 30_000}}]
    rows = [row(1, "hello"), row(2, "hi", "assistant"), row(3, parts), row(4, "two cats", "assistant"),
            row(5, "what else?"), row(6, "a dog", "assistant")]
    with opened(tmp_path) as engine:
        engine.ingest(deepcopy(rows))
        _stage(engine, 0, [1, 2])
        before = _rows(engine)
        block = engine._render_summary_part(engine._dag.get_node(1))
        saved = caption + "\n[screenshot]"
        view = [{"role": "user", "content": block + "\n\nhello"}, rows[1], row(3, saved), *rows[3:]]
        cut, *_ = engine._survival_cut(view, 1, 1000, True, "emergency", {}, whole_turns=True)
        assert cut[0]["content"] == block + "\n\n" + saved
        assert cut[1:] == rows[3:] and _covered(engine) == [1, 2] and len(before) == len(rows)
        cut[0].setdefault("message_uid", "new-head")
        cut[0]["timestamp"] = 1_790_000_100.0
        if mode != "off":
            assert cut[0]["_absorbed_message_uids"] == [rows[2]["message_uid"]]
    if times:
        for message in cut:
            if message["role"] == "user":
                message["content"] = stamps.format_message_timestamp(message["timestamp"]) + " " + message["content"]
    with opened(tmp_path) as engine:
        engine.ingest(cut)
        assert [r["content"] for r in _rows(engine)[:len(before)]] == [r["content"] for r in before]
        added = _rows(engine)[len(before):]
        assert added == []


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


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
@pytest.mark.parametrize("times", [False, True])
def test_new_words_behind_summary_and_saved_picture_still_ingest(tmp_path, monkeypatch, mode, times):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    stamps, clock = ModuleType("gateway.message_timestamps"), ModuleType("hermes_time")

    def formatted(at, tz=timezone.utc):
        return f"[{datetime.fromtimestamp(at, tz):%a %Y-%m-%d %H:%M:%S %Z}]"

    stamps.format_message_timestamp = formatted
    clock.get_timezone = lambda: timezone.utc
    monkeypatch.setitem(sys.modules, stamps.__name__, stamps)
    monkeypatch.setitem(sys.modules, clock.__name__, clock)
    monkeypatch.setattr(message_content, "_host_time", None, raising=False)

    caption = "look\n\n[Image attached at: /m/1.png]"
    parts = [{"type": "text", "text": caption},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "1" * 30_000}}]
    rows = [row(1, "hello"), row(2, "hi", "assistant"), row(3, parts), row(4, "two cats", "assistant"),
            row(5, "what else?"), row(6, "a dog", "assistant")]
    with opened(tmp_path) as engine:
        engine.ingest(deepcopy(rows))
        _stage(engine, 0, [1, 2])
        before = _rows(engine)
        block = engine._render_summary_part(engine._dag.get_node(1))
        saved = caption + "\n[screenshot]"
        view = [{"role": "user", "content": block + "\n\nhello"}, rows[1], row(3, saved), *rows[3:]]
        cut, *_ = engine._survival_cut(view, 1, 1000, True, "emergency", {}, whole_turns=True)
        cut[0]["content"] = cut[0]["content"] + "\n\nWait, check the second cat"
        cut[0].setdefault("message_uid", "new-head")
        cut[0]["timestamp"] = 1_790_000_100.0
    if times:
        for message in cut:
            if message["role"] == "user":
                message["content"] = stamps.format_message_timestamp(message["timestamp"]) + " " + message["content"]
    with opened(tmp_path) as engine:
        engine.ingest(cut)
        assert [r["content"] for r in _rows(engine)[:len(before)]] == [r["content"] for r in before]
        added = _rows(engine)[len(before):]
        assert len(added) == 1
        assert added[0]["role"] == "user"
        assert "Wait, check the second cat" in added[0]["content"]


def _picture_cut_fixture(tmp_path, monkeypatch, mode, times):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    stamps, clock = ModuleType("gateway.message_timestamps"), ModuleType("hermes_time")

    def formatted(at, tz=timezone.utc):
        return f"[{datetime.fromtimestamp(at, tz):%a %Y-%m-%d %H:%M:%S %Z}]"

    stamps.format_message_timestamp = formatted
    clock.get_timezone = lambda: timezone.utc
    monkeypatch.setitem(sys.modules, stamps.__name__, stamps)
    monkeypatch.setitem(sys.modules, clock.__name__, clock)
    monkeypatch.setattr(message_content, "_host_time", None, raising=False)

    caption = "look\n\n[Image attached at: /m/1.png]"
    parts = [{"type": "text", "text": caption},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "1" * 30_000}}]
    rows = [row(1, "hello"), row(2, "hi", "assistant"), row(3, parts), row(4, "two cats", "assistant"),
            row(5, "what else?"), row(6, "a dog", "assistant")]
    with opened(tmp_path) as engine:
        engine.ingest(deepcopy(rows))
        _stage(engine, 0, [1, 2])
        before = _rows(engine)
        block = engine._render_summary_part(engine._dag.get_node(1))
        saved = caption + "\n[screenshot]"
        view = [{"role": "user", "content": block + "\n\nhello"}, rows[1], row(3, saved), *rows[3:]]
        cut, *_ = engine._survival_cut(view, 1, 1000, True, "emergency", {}, whole_turns=True)
        cut[0].setdefault("message_uid", "new-head")
        cut[0]["timestamp"] = 1_790_000_100.0
    return before, block, saved, cut, stamps


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
@pytest.mark.parametrize("times", [False, True])
@pytest.mark.parametrize("absorbed_uids", [["uid-new-question"], None], ids=["new-uid", "no-uid"])
def test_repeated_saved_picture_under_new_uid_still_ingests(tmp_path, monkeypatch, mode, times, absorbed_uids):
    before, block, saved, cut, stamps = _picture_cut_fixture(tmp_path, monkeypatch, mode, times)
    repeated = {k: v for k, v in cut[0].items() if k != "_absorbed_message_uids"}
    if absorbed_uids is not None:
        repeated["_absorbed_message_uids"] = absorbed_uids
    incoming = [repeated, row(7, "fresh reply", "assistant"), row(8, "next question")]
    if times:
        for message in incoming:
            if message["role"] == "user":
                message["content"] = stamps.format_message_timestamp(message["timestamp"]) + " " + message["content"]
    with opened(tmp_path) as engine:
        engine.ingest(incoming)
        assert [r["content"] for r in _rows(engine)[:len(before)]] == [r["content"] for r in before]
        added = _rows(engine)[len(before):]
        assert [(r["role"], r["content"]) for r in added] == [
            ("user", block + "\n\n" + saved),
            ("assistant", "fresh reply"),
            ("user", incoming[2]["content"]),
        ]


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("times", [False, True])
def test_repeated_saved_picture_with_mismatched_absorbed_uid_behind_followers_still_ingests(
    tmp_path, monkeypatch, mode, times
):
    before, block, saved, cut, stamps = _picture_cut_fixture(tmp_path, monkeypatch, mode, times)
    cut[0] = {**cut[0], "_absorbed_message_uids": ["uid-new-question"]}
    if times:
        for message in cut:
            if message["role"] == "user":
                message["content"] = stamps.format_message_timestamp(message["timestamp"]) + " " + message["content"]
    with opened(tmp_path) as engine:
        engine.ingest(cut)
        assert [r["content"] for r in _rows(engine)[:len(before)]] == [r["content"] for r in before]
        added = _rows(engine)[len(before):]
        assert [(r["role"], r["content"]) for r in added] == [("user", block + "\n\n" + saved)]


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
@pytest.mark.parametrize("times", [False, True])
def test_saved_picture_behind_summary_in_moved_conversation_still_ingests(tmp_path, monkeypatch, mode, times):
    before, block, saved, cut, stamps = _picture_cut_fixture(tmp_path, monkeypatch, mode, times)
    if times:
        for message in cut:
            if message["role"] == "user":
                message["content"] = stamps.format_message_timestamp(message["timestamp"]) + " " + message["content"]
    with opened(tmp_path, conversation_id="moved-here") as engine:
        engine.ingest(cut)
        assert [r["content"] for r in _rows(engine)[:len(before)]] == [r["content"] for r in before]
        added = _rows(engine)[len(before):]
        assert [(r["role"], r["content"], r["conversation_id"]) for r in added] == [
            ("user", block + "\n\n" + saved, "moved-here"),
            ("assistant", "two cats", "moved-here"),
            ("user", cut[2]["content"], "moved-here"),
            ("assistant", "a dog", "moved-here"),
        ]


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_r3_remainder_on_same_stamp_is_not_dropped_by_media_carrier_fallback(tmp_path, monkeypatch, mode):
    before, block, saved, cut, _stamps = _picture_cut_fixture(tmp_path, monkeypatch, mode, False)
    head_prefix = block + "\n\nlook"
    expected_remainder = "[Image attached at: /m/1.png]\n[screenshot]"
    assert cut[0]["content"] == head_prefix + "\n\n" + expected_remainder
    with opened(tmp_path) as engine:
        engine.ingest([
            {
                "role": "user",
                "content": head_prefix,
                "timestamp": cut[0]["timestamp"],
                "message_uid": "head-prefix-uid",
            }
        ])
        before_with_head = _rows(engine)
        assert before_with_head[-1]["content"] == head_prefix
        assert before_with_head[-1]["observed_at"] == cut[0]["timestamp"]
    with opened(tmp_path) as engine:
        engine.ingest(cut)
        added = _rows(engine)[len(before_with_head):]
        assert [(r["role"], r["content"]) for r in added] == [("user", expected_remainder)]


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_saved_picture_behind_summary_on_rotation_child_is_not_a_new_question(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    _state_db(tmp_path, [("S", None, "compression"), ("S-child", "S", None)])
    caption = "look\n\n[Image attached at: /m/1.png]"
    parts = [{"type": "text", "text": caption},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "1" * 30_000}}]
    rows = [row(1, "hello"), row(2, "hi", "assistant"), row(3, parts), row(4, "two cats", "assistant"),
            row(5, "what else?"), row(6, "a dog", "assistant")]
    with opened(tmp_path) as engine:
        engine.ingest(deepcopy(rows))
        _stage(engine, 0, [1, 2])
        block = engine._render_summary_part(engine._dag.get_node(1))
        saved = caption + "\n[screenshot]"
        view = [{"role": "user", "content": block + "\n\nhello"}, rows[1], row(3, saved), *rows[3:]]
        cut, *_ = engine._survival_cut(view, 1, 1000, True, "emergency", {}, whole_turns=True)
        cut[0].setdefault("message_uid", "new-head")
        cut[0]["timestamp"] = 1_790_000_100.0
        engine.on_session_end("S", deepcopy(rows))
    config = LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False)
    child = LCMEngine(config=config, hermes_home=str(tmp_path))
    try:
        child.on_session_start(
            "S-child",
            boundary_reason="compression",
            old_session_id="S",
            platform="telegram",
            context_length=200_000,
            conversation_id="conv",
        )
        child.ingest(cut)
        child_rows = child._store.get_session_messages("S-child", limit=100)
        assert child_rows == []
    finally:
        child.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_saved_picture_without_state_db_replays_carrier_and_ingests_repeat(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    no_state = tmp_path / "no-state"
    no_state.mkdir()
    caption = "look\n\n[Image attached at: /m/1.png]"
    parts = [{"type": "text", "text": caption},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "1" * 30_000}}]
    rows = [row(1, "hello"), row(2, "hi", "assistant"), row(3, parts), row(4, "two cats", "assistant"),
            row(5, "what else?"), row(6, "a dog", "assistant")]
    with opened(no_state) as engine:
        assert engine._host_uid_lineage_key() == (None, "unresolved")
        engine.ingest(deepcopy(rows))
        _stage(engine, 0, [1, 2])
        before = _rows(engine)
        block = engine._render_summary_part(engine._dag.get_node(1))
        saved = caption + "\n[screenshot]"
        view = [{"role": "user", "content": block + "\n\nhello"}, rows[1], row(3, saved), *rows[3:]]
        cut, *_ = engine._survival_cut(view, 1, 1000, True, "emergency", {}, whole_turns=True)
        cut[0].setdefault("message_uid", "new-head")
        cut[0]["timestamp"] = 1_790_000_100.0
        if mode != "off":
            assert cut[0]["_absorbed_message_uids"] == [rows[2]["message_uid"]]
    with opened(no_state) as engine:
        assert engine._host_uid_lineage_key() == (None, "unresolved")
        engine.ingest(deepcopy(cut))
        assert _rows(engine)[len(before):] == []
    repeated = {**cut[0], "_absorbed_message_uids": ["uid-new-question"]}
    incoming = [repeated, row(7, "fresh reply", "assistant"), row(8, "next question")]
    with opened(no_state) as engine:
        engine.ingest(incoming)
        added = _rows(engine)[len(before):]
        assert [(r["role"], r["content"]) for r in added] == [
            ("user", block + "\n\n" + saved),
            ("assistant", "fresh reply"),
            ("user", "next question"),
        ]


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_dd_plan_ii_unstamped_carrier_with_absorbed_uids_without_state_db(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    no_state = tmp_path / "no-state-dd"
    no_state.mkdir()
    u1, u2 = row(3, "first follow-up question"), row(4, "second follow-up question")
    rows = [row(1, "hello"), row(2, "hi", "assistant"), u1, u2, row(5, "got both", "assistant")]
    with opened(no_state) as engine:
        assert engine._host_uid_lineage_key() == (None, "unresolved")
        engine.ingest(deepcopy(rows))
        _stage(engine, 0, [1, 2])
        before = _rows(engine)
        block = engine._render_summary_part(engine._dag.get_node(1))
    merged = {
        "role": "user",
        "content": "\n\n".join([block, u1["content"], u2["content"]]),
        "message_uid": "dd-carrier-head",
        "_absorbed_message_uids": [u1["message_uid"], u2["message_uid"]],
    }
    incoming = [merged, rows[4], row(6, "next question")]
    with opened(no_state) as engine:
        assert engine._host_uid_lineage_key() == (None, "unresolved")
        engine.ingest(incoming)
        added = _rows(engine)[len(before):]
        assert [(r["role"], r["content"]) for r in added] == [("user", "next question")]
