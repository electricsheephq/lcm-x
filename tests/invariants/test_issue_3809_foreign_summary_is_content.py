"""#3809: a summary block of another chat is content here. Hermes' ``/branch`` copies the compacted list, first chat's
summaries included; nothing in the branch writes them again, so a compaction must not take them out as its own."""

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.reconcile import _PRESERVED_OBJECTIVE_CONTEXT_PREFIX as OBJECTIVE
from hermes_lcm.summary_prefix import summary_part_renderings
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


def test_a_turn_without_a_compaction_never_asks(tmp_path, model, monkeypatch):
    first, view, _at = _compacted(tmp_path, model)
    branch = _engine(tmp_path, "branch")
    monkeypatch.setattr(LCMEngine, "_is_regenerated_context_message", lambda self, msg: pytest.fail("asked outside a compaction"))
    for engine in (first, branch):
        for turn in range(3):
            rows = view + _long(100, turn + 1, 9000.0)
            engine.ingest(rows)
            engine.should_compress(20_000)
