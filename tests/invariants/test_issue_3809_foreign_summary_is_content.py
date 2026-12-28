"""#3809: a summary block of another chat is content here. Hermes' ``/branch`` copies the compacted list, first chat's
summaries included; nothing in the branch writes them again, so a compaction must not take them out as its own."""

import copy
from types import SimpleNamespace

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.reconcile import _PRESERVED_OBJECTIVE_CONTEXT_PREFIX as OBJECTIVE
from hermes_lcm.summary_prefix import summary_part_renderings
from tests.invariants.test_issue_3328_head_copy_none_path import rotation, uid_mode  # noqa: F401
from tests.test_issue_436_identity_anchor import _turns

FILES = " src/module/file.py line 12 reads the setting;" * 300
KEYS = ("role", "content", "timestamp")


@pytest.fixture
def model(monkeypatch):
    seen = []

    def summarize(**kw):
        seen.append(kw["text"])
        return f"SUMMARY-{len(seen)} of earlier turns.\nExpand for details about: turns {len(seen)}", 1

    monkeypatch.setattr("hermes_lcm.engine.summarize_with_escalation", summarize)
    return seen


def _engine(tmp_path, session, conversation="conv"):
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db")))  # shipped settings
    engine.on_session_start(session, platform="telegram", context_length=128_000, conversation_id=conversation)
    return engine


def _long(start, count, stamp):
    return [{**row, "content": row["content"] + FILES} for row in _turns(start, count, stamp)]


def _copy(rows):
    return [{key: row[key] for key in KEYS if key in row} for row in rows]


def _text(rows):
    return "\n".join(str(row.get("content")) for row in rows)


def _compacted(tmp_path, model):
    """The first chat, compacted once: its engine, its list and the place of the summary block, a row of its own."""
    first = _engine(tmp_path, "first")
    view = _copy(first.compress(_long(1, 30, 0.0), current_tokens=120_000))
    at = next(i for i, row in enumerate(view) if "Summary (d0, node" in row["content"])
    if (rest := first._generated_context_carrier_remainder(view[at])) is not None:  # joined to the next question
        block = view[at]["content"].removesuffix(rest).rstrip("\n-")
        view[at:at + 1] = [{**view[at], "content": block}, {**view[at], "content": rest}]
    assert model and first._verified_lcm_summary_prefix_end(view[at]["content"]) == len(view[at]["content"])
    return first, view, at


def _objective(first, block):
    question = next(row["content"] for row in first._store.get_session_messages("first") if row["role"] == "user")
    return f"{OBJECTIVE}\n{question}\n\n---\n\n{block}"


@pytest.mark.parametrize("conversation", ["conv", "topic"])
@pytest.mark.parametrize("shape", ["plain", "objective", "joined", "edited", "restart", "objective restart"])
def test_a_branch_keeps_the_copied_summary(tmp_path, model, shape, conversation):
    first, view, at = _compacted(tmp_path, model)
    marks = [f"SUMMARY-{n + 1} " for n in range(len(model))]
    kept = [(r["store_id"], r["content"]) for r in first._store.get_session_messages("first")]
    if shape.startswith("objective"):
        view[at]["content"] = _objective(first, view[at]["content"])
    elif shape == "joined":
        view[at]["content"] += "\n\nand what about the harbour?"
    elif shape == "edited":
        view[at]["content"] = view[at]["content"].replace("earlier turns", "older turns")
    branch = _engine(tmp_path, "branch", conversation)
    view += _long(60, 1, 5000.0)
    branch.ingest(view)
    if shape.endswith("restart"):
        branch.shutdown()
        branch = _engine(tmp_path, "branch", conversation)
        branch.ingest(view)
    before = len(model)
    for step in range(2):
        view = _copy(branch.compress(view + _long(70 + 30 * step, 26, 6000.0 + 1000 * step), current_tokens=120_000))
    assert len(model) > before and branch._last_compression_status == "compacted"
    assert all(mark in _text(view) + "\n".join(model[before:]) for mark in marks)
    stored = [row["content"] for row in branch._store.get_session_messages("branch")]
    # A restart stores one row again where the copied block begins with the objective: an older fault, not decided here.
    assert len(stored) - len(set(stored)) == (1 if shape == "objective restart" else 0)
    assert [(r["store_id"], r["content"]) for r in first._store.get_session_messages("first")] == kept


def _row(content, role="user"):
    return {"role": role, "content": content}


def test_only_own_summaries_may_leave_the_list(tmp_path, model):
    first, view, at = _compacted(tmp_path, model)
    block = view[at]["content"]
    edited = block.replace("earlier turns", "older turns")
    rows = {"plain": block, "objective": _objective(first, block), "edited": edited,
            "objective edited": _objective(first, edited), "quoted": f"What does this mean?\n{block}"}
    branch = _engine(tmp_path, "branch")
    for name, content in rows.items():
        assert first._is_regenerated_context_message(_row(content)), name
        assert not branch._is_regenerated_context_message(_row(content)), name
        # The shape test stays: it writes the mark of a user's own text, and older versions recompute it.
        assert branch._is_replayed_context_scaffold_message(_row(content)), name
    assert not branch._is_regenerated_context_message(_row(f"{block}\n\nand what about the harbour?"))


def test_rows_that_name_no_foreign_summary_are_judged_as_before(tmp_path, model):
    first, _view, _at = _compacted(tmp_path, model)
    for content in (f"{OBJECTIVE}\nrepair the harbour table", "[Your active task list was preserved across context compression]\n- [ ] x"):
        assert first._is_regenerated_context_message(_row(content))
    assert not first._is_regenerated_context_message(_row("an ordinary question"))


def test_a_deleted_summary_is_content_only_where_its_row_is_stored(tmp_path, model):
    """#255: a block without nodes and without a stored row can't go into a summary; it still leaves the list."""
    first, view, at = _compacted(tmp_path, model)
    branch = _engine(tmp_path, "branch")
    block = view[at]["content"]
    with first._dag._conn:
        first._dag._conn.execute("DELETE FROM summary_nodes")
    assert branch._is_regenerated_context_message(_row(block))
    branch.ingest(view)
    assert not branch._is_regenerated_context_message(_row(block))


def test_an_own_summary_that_quotes_a_foreign_one_leaves_the_list(tmp_path, model, monkeypatch):
    first, view, at = _compacted(tmp_path, model)
    foreign = view[at]["content"]
    monkeypatch.setattr("hermes_lcm.engine.summarize_with_escalation",
                        lambda **kw: (f"The chat began with:\n\n---\n\n{foreign}\nEND", 1))
    branch = _engine(tmp_path, "branch")
    branch.compress(_long(60, 30, 5000.0), current_tokens=120_000)
    node = branch._dag.get_session_nodes("branch")[-1]
    block = next(iter(summary_part_renderings(node)))
    assert foreign in block
    assert branch._is_regenerated_context_message(_row(block))
    assert branch._is_regenerated_context_message(_row(f"{OBJECTIVE}\nmy goal\n\n---\n\n{block}"))


def test_an_objective_that_quotes_a_foreign_summary_leaves_the_list(tmp_path, model):
    first, view, at = _compacted(tmp_path, model)
    question = {"role": "user", "content": f"What does this mean?\n\n---\n\n{view[at]['content']}", "timestamp": 1.0}
    branch = _engine(tmp_path, "branch")
    branch.ingest([question])
    assert not branch._is_regenerated_context_message(question)
    assert branch._is_regenerated_context_message(_row(f"{OBJECTIVE}\n{question['content']}"))


def test_rows_that_the_store_cannot_look_up_as_they_are(tmp_path, model):
    first, view, at = _compacted(tmp_path, model)
    branch = _engine(tmp_path, "branch")
    quote = "What does this mean?\n[Recent Summary (d0, node {})]\nold\n[Expand for details: old]"
    for number in ("987654", "9" * 20):
        picture = {"role": "user", "timestamp": 1.0, "content": [
            {"type": "text", "text": quote.format(number)}, {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}
        assert branch._is_regenerated_context_message(_row(quote.format(number)))  # neither nodes nor a stored row
        assert branch._is_regenerated_context_message(picture)
        branch.ingest([picture])
        assert not branch._is_regenerated_context_message(picture)
        branch = _engine(tmp_path, f"branch{number}")


def test_without_a_session_the_shape_decides(tmp_path, model):
    _first, view, at = _compacted(tmp_path, model)
    unbound = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db")))
    assert not unbound._session_id
    assert unbound._is_regenerated_context_message(view[at])


def test_a_foreign_part_beside_an_own_one_is_content(tmp_path, model):
    first, view, at = _compacted(tmp_path, model)
    foreign = view[at]["content"].split("\n\n---\n\n")[0]
    branch = _engine(tmp_path, "branch")
    branch.compress(_long(60, 30, 5000.0), current_tokens=120_000)
    own = next(iter(summary_part_renderings(branch._dag.get_session_nodes("branch")[-1])))
    assert branch._is_regenerated_context_message(_row(own))
    for parts in ((own, foreign), (foreign, own)):
        assert not branch._is_regenerated_context_message(_row("\n\n---\n\n".join(parts)))
    task_list = "[Your active task list was preserved across context compression]\n- [ ] read this: "
    assert branch._is_regenerated_context_message(_row(f"{task_list}{foreign}"))
    assert branch._is_regenerated_context_message(_row(f"{OBJECTIVE}\nWhat does this mean? {foreign}"))
    assert not branch._is_regenerated_context_message(_row(f"What does this mean? {foreign}"))


def test_the_other_places_that_take_rows_out_keep_a_foreign_block(tmp_path, model, monkeypatch):
    first, view, at = _compacted(tmp_path, model)
    own, block = first, view[at]
    branch = _engine(tmp_path, "branch")
    rows = [block, *_long(60, 6, 5000.0)]
    branch.ingest(rows)

    for engine in (own, branch):
        engine._compress_occurrences = None  # as in a compaction without a commit proof
    drops = [engine._uid_pretrim_replay_drops(rows, False, occurrences=None)[2] for engine in (own, branch)]
    assert drops == [1, 0]

    def merge_is_due(engine):
        monkeypatch.setattr(engine, "_working_leaf_chunk_tokens", lambda tokens: 10)
        monkeypatch.setattr(engine, "_raw_backlog_messages", lambda messages: messages)
        return engine._merge_is_due(SimpleNamespace(
            working_messages=[block], estimated_active_tokens=10 * engine.threshold_tokens))

    assert [merge_is_due(engine) for engine in (own, branch)] == [True, False]


def test_a_pass_without_a_summary_keeps_a_foreign_block(tmp_path, model):
    """The stub-first exit: large tool results become placeholders and no model is called."""
    _first, view, at = _compacted(tmp_path, model)
    marks = [f"SUMMARY-{n + 1} " for n in range(len(model))]
    rows = [view[at], {"role": "assistant", "content": "Going on.", "timestamp": 4999.0}]
    for turn in range(12):
        call = f"call{turn}"
        rows += [{"role": "user", "content": f"read file {turn}", "timestamp": 5000.0 + 10 * turn},
                 {"role": "assistant", "content": "", "timestamp": 5001.0 + 10 * turn, "tool_calls": [
                     {"id": call, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": call, "tool_name": "read_file", "timestamp": 5002.0 + 10 * turn,
                  "content": f"result {turn} " + FILES * 3},
                 {"role": "assistant", "content": f"read {turn}", "timestamp": 5003.0 + 10 * turn}]
    branch = _engine(tmp_path, "branch")
    branch.ingest(rows)
    before = len(model)
    out = branch.compress(rows, current_tokens=120_000)
    assert len(model) == before and branch._last_stub_first_exit, branch._last_compression_status
    assert all(mark in _text(out) for mark in marks)


@pytest.mark.parametrize("uid_mode", ["unset"], indirect=True)
@pytest.mark.parametrize("rotation", ["address"], indirect=True)
def test_a_foreign_block_counts_as_something_to_summarise(rotation):  # noqa: F811
    """Beside a carrier the check before a compaction looks at the leading rows too."""
    engine, _head, original, carrier = rotation
    tokens = {}
    for owner in ("child", "another chat"):
        node = engine._dag.get_node(engine._dag.add_node(SummaryNode(
            session_id=owner, summary="Summary of an earlier turn", token_count=1, source_token_count=1,
            source_ids=[original["store_id"]])))
        block = _row(next(iter(summary_part_renderings(node))))
        rows = [block, carrier, *_long(300, 1, 9000.0)]
        tokens[owner] = engine._leaf_compaction_candidate_status_once(copy.deepcopy(rows))[2]
    assert tokens["child"] == 0 < tokens["another chat"]


def test_an_ordinary_turn_never_asks(tmp_path, model, monkeypatch):
    first, view, _at = _compacted(tmp_path, model)
    branch = _engine(tmp_path, "branch")
    monkeypatch.setattr(LCMEngine, "_is_regenerated_context_message", lambda self, msg: pytest.fail("asked in an ordinary turn"))
    for engine in (first, branch):
        for turn in range(3):
            rows = view + _long(100, turn + 1, 9000.0)
            engine.should_compress_preflight(rows)
            engine.ingest(rows)
            engine.should_compress(20_000)
