"""Compression moves the summary node, while the message that quotes it stays in the old session."""

from types import SimpleNamespace

import pytest

from tests.test_evidence_is_the_persons_words import CHALLENGE, LAUNCH, compile_auto, compute
from tests.test_issue_2989_picture_message_once import opened
from tests.test_old_chat_opens_fast import SUMMARY_REFUSED, expand, head, marked, pack, say


def test_a_moved_summary_is_still_ours_after_restart(tmp_path):
    with opened(tmp_path) as engine:
        old = say(engine, 1, "first", session="S", name="conv")
        ours = head(engine, [old], CHALLENGE, session="S")
        text = ours + "\n\n" + LAUNCH
        row = marked(engine, 2, text, session="S", name="conv")
        engine.on_session_start("B", old_session_id="S", boundary_reason="compression", platform="telegram",
                                conversation_id="conv", context_length=200_000)
    with opened(tmp_path, "B") as engine:
        ask = SimpleNamespace(engine=engine)
        assert engine._dag.get_node(1).session_id == "B" and engine._store.get(row)["session_id"] == "S"
        assert engine._rotation_predecessor_session_ids("B") == ["S"]
        ref = f"lcm:{row}:{len(ours) + 2}-{len(text)}"
        assert pack(ask, 0, len(text), LAUNCH, row) == ([(ref, LAUNCH, "user")], [])
        refused = pack(ask, 0, len(text), CHALLENGE, row)
        calculated = compute(ask, [row, row])
        baseline = compile_auto(ask, [{"exact_ref": f"lcm:{row}:0-{len(text)}", "quote": CHALLENGE}])
        assert (refused, calculated.get("reason"), baseline["baseline"]["hydrated_exact_ref_count"]) == (
            ([], [SUMMARY_REFUSED]), f"operands[0]: {SUMMARY_REFUSED}", 0)
        opened_row = expand(engine, row, include_exact_ref=True)
        assert opened_row["exact_ref"] == ref
        assert opened_row["content"] == text and "summary_in_front" not in opened_row
        real = say(engine, 20, CHALLENGE, session=engine.current_session_id, name="conv")
        assert compute(ask, [real, row])["trace"]["result"] == "4 days"


def test_a_sibling_session_does_not_own_the_quote(tmp_path):
    with opened(tmp_path) as engine:
        engine._record_rotation_predecessor("one", "S")
        engine._record_rotation_predecessor("two", "S")
        old = say(engine, 1, "first", session="one", name="conv")
        text = head(engine, [old], CHALLENGE, session="one") + "\n\n" + LAUNCH
        row = marked(engine, 2, text, session="two", name="conv")
        assert pack(SimpleNamespace(engine=engine), 0, len(text), CHALLENGE, row)[0]


@pytest.mark.parametrize("depth", [0, 1, 2])
@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception, reason="/new loses the link to the old summary")
def test_new_session_does_not_make_an_old_summary_the_persons_words(tmp_path, depth):
    from hermes_lcm.dag import SummaryNode
    from hermes_lcm.summary_prefix import _summary_part_text

    with opened(tmp_path) as engine:
        old = say(engine, 1, "first", session="S", name="conv")
        node = engine._dag.add_node(SummaryNode(session_id="S", depth=depth, summary=CHALLENGE,
                                                expand_hint="so far", source_ids=[old]))
        text = _summary_part_text(engine._dag.get_node(node)) + "\n\n" + LAUNCH
        row = marked(engine, 2, text, session="S", name="conv")
        ask = SimpleNamespace(engine=engine)
        assert pack(ask, 0, len(text), CHALLENGE, row) == ([], [SUMMARY_REFUSED])
        engine.rollover_session("S", "B", platform="telegram", context_length=200_000)
        moved = engine._dag.get_node(node)
        assert (moved.session_id if moved else None) == ("B" if depth == 2 else None)
        assert engine._rotation_predecessor_session_ids("B") == []
        evidence, refused = pack(ask, 0, len(text), CHALLENGE, row)
        if evidence:
            pytest.fail("The old summary became user evidence after /new")
        assert refused == [SUMMARY_REFUSED]
