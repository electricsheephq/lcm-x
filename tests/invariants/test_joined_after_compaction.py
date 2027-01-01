"""What the next agent sees after a cut, an update or a stopped compaction."""
import sqlite3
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
from tests.test_host_uid_shadow import _counts, _state_db
from tests.test_issue_581_582_store_complete_survival import (
    _assert_contiguous, _covered, _rows, _stage, summaries as summaries,
)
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


@pytest.fixture
def stamps(monkeypatch):
    stamps, clock = ModuleType("gateway.message_timestamps"), ModuleType("hermes_time")

    def formatted(at, tz=timezone.utc):
        return f"[{datetime.fromtimestamp(at, tz):%a %Y-%m-%d %H:%M:%S %Z}]"

    stamps.format_message_timestamp = formatted
    clock.get_timezone = lambda: timezone.utc
    monkeypatch.setitem(sys.modules, stamps.__name__, stamps)
    monkeypatch.setitem(sys.modules, clock.__name__, clock)
    monkeypatch.setattr(message_content, "_host_time", None, raising=False)

    return stamps


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
@pytest.mark.parametrize("times", [False, True])
def test_saved_picture_behind_a_summary_is_not_a_new_question(tmp_path, monkeypatch, mode, times, stamps):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    cut, before = cut_media(tmp_path, asked("look", 1), saved("look", 1), tools=False)
    if mode != "off":
        assert cut[0]["_absorbed_message_uids"] == ["uid-0003"]
    check_restarts(tmp_path, cut, before, 0, 3, stamps if times else None)


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("form", ["one picture", "two pictures", "sound"])
@pytest.mark.parametrize("system", [False, True])
@pytest.mark.parametrize("times", [False, True])
def test_cut_past_an_uncovered_turn_keeps_the_saved_message(tmp_path, monkeypatch, mode, form, system, times, stamps):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    cut, before = cut_media(tmp_path, *FORMS[form], system=system, gap=True)
    head = cut[int(system)]
    assert head["_absorbed_message_uids"] == ["uid-0005"]
    check_restarts(tmp_path, cut, before, int(system), 5, stamps if times else None)


def check_restarts(tmp_path, cut, before, head, expected, stamps):
    if stamps:
        for message in cut:
            if message["role"] == "user":
                message["content"] = stamps.format_message_timestamp(message["timestamp"]) + " " + message["content"]
    for restart in range(2):
        with opened(tmp_path) as engine:
            history = deepcopy(cut)
            engine.ingest(history)
            after = _rows(engine)
            assert len(after) == len(before) and after == before, restart
            read, _ = engine._with_send_times_as_stored(history)
            assert engine._get_store_id_map_for_messages(read)[id(read[head])] == expected
            if expected == 5 and restart == 0:
                assert _counts(engine)["generated.agree.remainder"] == 1


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("system", [False, True])
def test_the_turns_a_cut_left_out_are_summarised_after_the_restart(tmp_path, monkeypatch, summaries, mode, system):
    """Finding the picture behind them must not count them as seen: every stored row ends in a summary or in the list."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    cut, before = cut_media(tmp_path, *FORMS["one picture"], system=system, gap=True)
    chat = deepcopy(cut)
    for n in range(20, 32, 2):
        chat += [row(n, f"question {n} " * 150), row(n + 1, f"answer {n + 1} " * 150, "assistant")]
    with opened(tmp_path, fresh_tail_count=2, leaf_chunk_tokens=400, context_threshold=0.001,
                threshold_full_sweep_enabled=False) as engine:
        engine.ingest(chat)
        rows = _rows(engine)
        assert rows[:len(before)] == before and len(rows) == len(before) + 12
        for _ in range(12):
            chat = engine.compress(chat, current_tokens=150_000)
            engine.note_turn_complete()
        assert _rows(engine) == rows
        _assert_contiguous(engine)
        covered, text = set(_covered(engine)), str(chat)
        left = [r["store_id"] for r in rows if r["store_id"] not in covered and str(r["content"])[:40] not in text]
        assert not left and {3, 4, 5} <= covered, (left, sorted(covered))


@pytest.mark.parametrize("system", [False, True])
def test_without_ids_a_skipped_answer_rules_out_the_earlier_picture(tmp_path, monkeypatch, system):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "off")
    cut, before = cut_media(tmp_path, *FORMS["one picture"], system=system, gap=True, tools=False)
    for _ in range(2):
        with opened(tmp_path) as engine:
            history = deepcopy(cut)
            engine.ingest(history)
            after = _rows(engine)
            assert after[:len(before)] == before
            head = history[int(system)]
            assert [(r["role"], r["content"]) for r in after[len(before):]] == [("user", head["content"])]
            assert engine._get_store_id_map_for_messages(history)[id(head)] == after[-1]["store_id"]


def cut_media(tmp_path, parts, shown, system=False, tools=True, gap=False):
    # The first cut would keep the earlier turn. Its long answer forces the cutter past both uncovered rows.
    skipped = [row(3, parts), row(4, "long " * 3000, "assistant")] if gap else []
    first = 3 + len(skipped)
    call = {"id": "see", "type": "function", "function": {"name": "look", "arguments": "{}"}}
    pair = [row(first + 1, "", "assistant", tool_calls=[call]),
            row(first + 2, "two cats", "tool", tool_call_id="see")] if tools else []
    answer = first + len(pair) + 1
    rows = [row(1, "hello"), row(2, "hi", "assistant"), *skipped, row(first, parts), *pair,
            row(answer, "two cats", "assistant"), row(answer + 1, "what else?"), row(answer + 2, "a dog", "assistant")]
    with opened(tmp_path) as engine:
        engine.ingest(deepcopy(rows))
        _stage(engine, 0, [1, 2])
        before = _rows(engine)
        block = engine._render_summary_part(engine._dag.get_node(1))
        front = [{"role": "system", "content": "Help."}] if system else []
        earlier = [row(3, shown), rows[3]] if gap else []
        view = [*front, {"role": "user", "content": block + "\n\nhello"}, rows[1], *earlier, row(first, shown),
                *rows[first:]]
        cut, count, *_ = engine._survival_cut(view, len(front) + 1, 1000, True, "emergency", {}, whole_turns=True)
        assert cut and count == first - 1 and _rows(engine) == before
        head = cut[len(front)]
        assert head["content"] == block + "\n\n" + shown
        assert cut[len(front) + 1:] == rows[first:] and _covered(engine) == [1, 2] and len(before) == len(rows)
        if gap:  # As compress does when it publishes the returned list.
            engine._host_uid_record_engine(cut)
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


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
@pytest.mark.parametrize("system", [False, True])
def test_new_words_behind_a_later_message_are_stored_alone(tmp_path, monkeypatch, mode, system):
    """Recognising the picture must not end the comparison of the messages behind it."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    cut, before = cut_media(tmp_path, asked("look", 1), saved("look", 1), system=system, tools=False)
    later = cut[int(system) + 2]
    assert later["content"] == "what else?"
    later["content"] += "\n\nCancel the booking"
    with opened(tmp_path) as engine:
        engine.ingest(deepcopy(cut))
        after = _rows(engine)
        assert after[:len(before)] == before
        assert [(r["role"], r["content"]) for r in after[len(before):]] == [("user", "Cancel the booking")]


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


@pytest.mark.parametrize("case", ["two ids", "another row", "two rows", "two bindings", "already used", "covered",
                                  "assistant", "other session", "other conversation"])
def test_only_one_unused_user_row_of_this_chat_can_supply_the_picture(tmp_path, monkeypatch, case):
    cut, _ = cut_media(tmp_path, *FORMS["one picture"])
    head = cut[0]
    with opened(tmp_path) as engine:
        store = engine._store
        lineage = engine._host_uid_lineage_key()[0]
        assert engine._identity_anchor_carried_media(head, set(), None)[0]["store_id"] == 3
        used = set()
        if case == "two ids":
            head["_absorbed_message_uids"].append("another-id")
        elif case == "already used":
            used.add(3)
        elif case == "covered":
            monkeypatch.setattr(engine._dag, "coverage_end", lambda nodes: 3)
        elif case in ("two rows", "two bindings"):
            store.add_host_uid_bindings(lineage, [(4 if case == "two rows" else 3, "uid-0003", "version", "changed")])
            assert len(store.host_uid_bindings_for(lineage, ["uid-0003"])["uid-0003"]) == 2
        else:
            other = row(9, asked("look", 2 if case == "another row" else 1),
                        "assistant" if case == "assistant" else "user")
            sid = store.append("T" if case == "other session" else "S", other,
                               conversation_id="elsewhere" if case == "other conversation" else "conv")
            store.add_host_uid_bindings(lineage, [(sid, other["message_uid"], "canonical", "stored_new")])
            head["_absorbed_message_uids"] = [other["message_uid"]]
        assert engine._identity_anchor_carried_media(head, used, None) is None


def test_a_redacted_caption_cannot_identify_the_saved_picture(tmp_path):
    caption = "[LCM sensitive redaction: name=password_assignment; length=8]"
    cut, _ = cut_media(tmp_path, asked(caption, 1), saved(caption, 1))
    with opened(tmp_path) as engine:
        assert engine._identity_anchor_carried_media(cut[0], set(), None) is None


def test_a_head_already_matched_by_the_ledger_does_not_claim_the_picture(tmp_path):
    cut, _ = cut_media(tmp_path, *FORMS["one picture"])
    with opened(tmp_path) as engine:
        sid = engine._store.append("S", cut[0], conversation_id="conv")
        plan = engine._identity_anchor_prematch(cut, cut, 0, ledger_pairs={0: engine._store.get(sid)})
        assert 0 not in plan["replayed"] and not plan.get("ws")


def test_a_failed_picture_read_still_replays_the_rest_of_the_chat(tmp_path, monkeypatch, caplog):
    cut, before = cut_media(tmp_path, *FORMS["one picture"])
    with opened(tmp_path) as engine:
        bindings = engine._store.host_uid_bindings_for

        def read(lineage, uids, *args, **kwargs):
            if uids == ["uid-0003"]:
                raise OSError("picture lookup")
            return bindings(lineage, uids, *args, **kwargs)

        monkeypatch.setattr(engine._store, "host_uid_bindings_for", read)
        engine.ingest(cut)
        assert "OSError" in caplog.text and "identity-anchor pre-match failed" not in caplog.text
        after = _rows(engine)
        assert after[:len(before)] == before
        assert [r["content"] for r in after[len(before):]] == [cut[0]["content"]]


def test_a_busy_picture_read_still_reaches_the_ingest_retry(tmp_path, monkeypatch):
    cut, _ = cut_media(tmp_path, *FORMS["one picture"])
    with opened(tmp_path) as engine:
        busy = sqlite3.OperationalError("busy reading the picture")
        busy.sqlite_errorcode = sqlite3.SQLITE_BUSY

        def read(*args, **kwargs):
            raise busy

        monkeypatch.setattr(engine._store, "host_uid_bindings_for", read)
        with engine._store.atomic(), pytest.raises(sqlite3.OperationalError, match="busy reading the picture"):
            engine._identity_anchor_prematch(cut, cut, 0)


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


def test_child_copy_does_not_hide_the_parents_joined_picture(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    cut, _ = cut_media(tmp_path, *FORMS["one picture"])
    with opened(tmp_path) as engine:
        store = engine._store
        lineage = engine._host_uid_lineage_key()[0]
        copy = store.append("T", store.get_batch([3])[3], conversation_id="conv")
        store.add_host_uid_bindings(lineage, [(copy, "uid-0003", "version", "version_new")])
        assert engine._identity_anchor_carried_media(cut[0], set(), None)[0]["store_id"] == 3
