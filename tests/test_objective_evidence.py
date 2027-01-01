"""A repeated task can leave a copy of the objective, summary and next question in one row."""

from types import SimpleNamespace

import pytest

from tests.test_evidence_is_the_persons_words import CHALLENGE, LAUNCH, compile_auto, compute
from tests.test_issue_1286_joined_summary import (  # noqa: F401
    covered_question, cut, default_mode, opened, start, stored, with_task,
)
from tests.test_issue_581_582_store_complete_survival import _covered, _rows, _turn
from tests.test_old_chat_opens_fast import SUMMARY_REFUSED, expand, pack, say


@pytest.fixture
def summaries(monkeypatch):
    monkeypatch.setattr("hermes_lcm.engine.summarize_with_escalation",
                        lambda **kw: (CHALLENGE + "\nExpand for details about: turns", 1))


def test_a_repeated_task_does_not_make_the_summary_user_evidence(cut, default_mode):  # noqa: F811
    task = covered_question(cut)
    with opened(cut.path) as engine, engine._store.connection as db:
        other = next(sid for role, text, _, sid in stored(engine) if role == "user" and text != task)
        assert other <= engine._store_complete_frontier()
        db.execute("UPDATE messages SET content = ? WHERE store_id = ?", (task, other))
    head = with_task(task, cut.block, cut.row("next", "user", LAUNCH))
    head["timestamp"] = 1_700_000_000.0
    start(cut, head)
    with opened(cut.path) as engine:
        ask = SimpleNamespace(engine=engine)
        text = head["content"]
        row, = [sid for _, body, _, sid in stored(engine) if body == text]
        assert CHALLENGE in text
        ref = f"lcm:{row}:{len(text) - len(LAUNCH)}-{len(text)}"
        assert pack(ask, 0, len(text), LAUNCH, row) == ([(ref, LAUNCH, "user")], [])
        assert pack(ask, 0, len(task), task, other)[0]
        refused = pack(ask, 0, len(text), CHALLENGE, row)
        calculated = compute(ask, [row, row])
        baseline = compile_auto(ask, [{"exact_ref": f"lcm:{row}:0-{len(text)}", "quote": CHALLENGE}])
        assert (refused, calculated.get("reason"), baseline["baseline"]["hydrated_exact_ref_count"]) == (
            ([], [SUMMARY_REFUSED]), f"operands[0]: {SUMMARY_REFUSED}", 0)
        assert expand(engine, row, include_exact_ref=True)["exact_ref"] == ref
        real = say(engine, 20, CHALLENGE, session=engine.current_session_id, name="conv")
        assert compute(ask, [real, row])["trace"]["result"] == "4 days"


@pytest.mark.parametrize("system", [False, True])
def test_compaction_keeps_the_last_exchange_beside_the_summary(tmp_path, summaries, system):
    prefix = [{"role": "system", "content": "Answer briefly."}] if system else []
    tail = _turn("latest", 300.0, tool=True)
    view = [*prefix, *_turn("early", 100.0), *_turn("middle", 200.0), *tail]
    with opened(tmp_path, fresh_tail_count=4, leaf_chunk_tokens=400) as engine:
        engine.ingest(view)
        before = _rows(engine)
        out = engine.compress(view, current_tokens=40_000, force=True)
        assert out and engine._last_compression_status == "compacted"
        shown = "\n".join(m["content"] for m in out)
        assert CHALLENGE in shown and all(m["content"] in shown for m in tail if m["content"])
        assert [c["id"] for m in out for c in m.get("tool_calls", [])] == ["call_latest"]
        assert [m["tool_call_id"] for m in out if m["role"] == "tool"] == ["call_latest"]
        assert _rows(engine) == before
        covered = _covered(engine)
        assert covered and len(covered) == len(set(covered))
        assert all(m["store_id"] in covered or m["content"] in shown for m in before)


def test_a_changed_summary_after_a_task_stays_quotable(tmp_path):
    from tests.test_old_chat_opens_fast import head, marked
    from tests.test_issue_1286_joined_summary import TASK

    with opened(tmp_path) as engine:
        old = say(engine, 1, "first", session="S", name="conv")
        quoted = head(engine, [old], CHALLENGE, session="S").replace("2023", "2024")
        text = f"{TASK}\nfirst\n\n---\n\n{quoted}\n\n{LAUNCH}"
        row = marked(engine, 2, text, session="S", name="conv")
        assert pack(SimpleNamespace(engine=engine), 0, len(text), "2024-10-05", row)[0]


def test_load_session_keeps_the_task_in_front_of_a_summary(tmp_path):
    from tests.test_issue_1286_joined_summary import TASK
    from tests.test_old_chat_opens_fast import head, load, marked, shown

    with opened(tmp_path) as engine:
        old = say(engine, 1, "first")
        text = f"{TASK}\nfirst\n\n---\n\n{head(engine, [old])}"
        row = marked(engine, 2, text)
        assert shown(load(engine)).get(row) == text


def test_expand_does_not_call_the_task_our_summary(tmp_path):
    from tests.test_issue_1286_joined_summary import TASK
    from tests.test_old_chat_opens_fast import head, marked

    with opened(tmp_path) as engine:
        old = say(engine, 1, "first")
        text = f"{TASK}\nfirst\n\n---\n\n{head(engine, [old])}"
        row = marked(engine, 2, text)
        result = expand(engine, row, include_exact_ref=True)
        assert "summary_in_front" not in result and result["content"] == text
        assert "exact_ref" not in result


@pytest.mark.parametrize("quoted_kind", ["changed", "foreign", "behind-head", pytest.param("our-multipart", marks=pytest.mark.xfail(
    strict=True, reason="as before #4035: the first verified block ends the search; taking the last would hide words between two"))])
def test_a_quoted_header_in_the_task_does_not_hide_our_summary(tmp_path, quoted_kind):
    from tests.test_issue_1286_joined_summary import TASK
    from tests.test_old_chat_opens_fast import head, marked

    with opened(tmp_path) as engine:
        old = say(engine, 1, "first")
        ours = head(engine, [old], CHALLENGE)
        quoted = (head(engine, [old], "another", session="elsewhere") if quoted_kind == "foreign"
                  else ours.replace("2023", "2024"))
        if quoted_kind == "our-multipart":
            quoted = head(engine, [old], "one") + "\n\n---\n\n" + head(engine, [old], "two") + "\n\nExplain these."
        text = f"{TASK}\nfirst\n\n---\n\n{quoted}\n\n---\n\n{ours}\n\n{LAUNCH}"
        if quoted_kind == "behind-head":
            text = head(engine, [old], "earlier") + "\n\n" + text
        row = marked(engine, 2, text)
        assert pack(SimpleNamespace(engine=engine), 0, len(text), CHALLENGE, row) == ([], [SUMMARY_REFUSED])
        ref = f"lcm:{row}:{len(text) - len(LAUNCH)}-{len(text)}"
        assert expand(engine, row, include_exact_ref=True)["exact_ref"] == ref
