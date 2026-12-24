"""#3809: a summary block of another chat is content here. Hermes' ``/branch`` copies the compacted list, first chat's
summaries included; nothing in the branch writes them again, so a compaction must not take them out as its own."""

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.reconcile import _PRESERVED_OBJECTIVE_CONTEXT_PREFIX as OBJECTIVE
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
    """The first chat, compacted once: its engine, its list and the place of the summary block."""
    first = _engine(tmp_path, "first")
    view = _copy(first.compress(_long(1, 30, 0.0), current_tokens=120_000))
    at = next(i for i, row in enumerate(view) if "Summary (d0, node" in row["content"])
    assert model and "SUMMARY-1" in view[at]["content"]
    return first, view, at


def _objective(first, block):
    question = next(row["content"] for row in first._store.get_session_messages("first") if row["role"] == "user")
    return f"{OBJECTIVE}\n{question}\n\n---\n\n{block}"


@pytest.mark.parametrize("conversation", ["conv", "topic"])
@pytest.mark.parametrize("shape", ["plain", "objective", "joined", "edited", "restart"])
def test_a_branch_keeps_the_copied_summary(tmp_path, model, shape, conversation):
    first, view, at = _compacted(tmp_path, model)
    marks = [f"SUMMARY-{n + 1} " for n in range(len(model))]
    kept = [(r["store_id"], r["content"]) for r in first._store.get_session_messages("first")]
    if shape == "objective":
        view[at]["content"] = _objective(first, view[at]["content"])
    elif shape == "joined":
        view[at]["content"] += "\n\nand what about the harbour?"
    elif shape == "edited":
        view[at]["content"] = view[at]["content"].replace("earlier turns", "older turns")
    branch = _engine(tmp_path, "branch", conversation)
    view += _long(60, 1, 5000.0)
    branch.ingest(view)
    if shape == "restart":
        branch.shutdown()
        branch = _engine(tmp_path, "branch", conversation)
        branch.ingest(view)
    before = len(model)
    for step in range(2):
        view = _copy(branch.compress(view + _long(70 + 30 * step, 26, 6000.0 + 1000 * step), current_tokens=120_000))
    assert len(model) > before and branch._last_compression_status == "compacted"
    assert all(mark in _text(view) + "\n".join(model[before:]) for mark in marks)
    stored = [row["content"] for row in branch._store.get_session_messages("branch")]
    assert len(stored) == len(set(stored))  # nothing is stored twice
    assert [(r["store_id"], r["content"]) for r in first._store.get_session_messages("first")] == kept


def test_a_foreign_block_is_content_and_an_own_one_is_not(tmp_path, model):
    first, view, at = _compacted(tmp_path, model)
    block = view[at]["content"]
    rows = {"plain": block, "objective": _objective(first, block), "edited": block.replace("earlier turns", "older turns"),
            "objective edited": _objective(first, block.replace("earlier turns", "older turns")),
            "quoted": f"What does this mean?\n{block}"}
    branch = _engine(tmp_path, "branch")
    for name, content in rows.items():
        row = {"role": "user", "content": content}
        assert first._is_replayed_context_scaffold_message(row), name
        assert not branch._is_replayed_context_scaffold_message(row), name
        assert branch._is_replayed_context_scaffold_message(row, bound=False), name  # another store's row: its shape only


def test_an_own_summary_that_quotes_a_foreign_one_stays_generated(tmp_path, model, monkeypatch):
    first, view, at = _compacted(tmp_path, model)
    foreign = view[at]["content"]
    branch = _engine(tmp_path, "branch")
    monkeypatch.setattr("hermes_lcm.engine.summarize_with_escalation", lambda **kw: (f"The chat began with:\n{foreign}\nEND", 1))
    own = _copy(branch.compress(_long(60, 30, 5000.0), current_tokens=120_000))
    block = next(row for row in own if "The chat began with:" in row["content"])
    assert branch._is_replayed_context_scaffold_message(block)
    assert branch._is_replayed_context_scaffold_message({**block, "content": f"{OBJECTIVE}\nmy goal\n\n---\n\n{block['content']}"})


def test_an_objective_that_quotes_a_foreign_summary_stays_generated(tmp_path, model):
    first, view, at = _compacted(tmp_path, model)
    question = {"role": "user", "content": f"What does this mean?\n{view[at]['content']}", "timestamp": 1.0}
    branch = _engine(tmp_path, "branch")
    branch.ingest([question])
    assert not branch._is_replayed_context_scaffold_message(question)
    assert branch._is_replayed_context_scaffold_message({"role": "user", "content": f"{OBJECTIVE}\n{question['content']}"})


@pytest.mark.parametrize("objective", [False, True])
def test_an_ordinary_turn_reads_nothing_more(tmp_path, model, objective):
    """The own block of a compacted chat: once it is proven, asking again costs no statement for the objective form,
    and for the plain form only the proof that ran before this question already."""
    first, view, at = _compacted(tmp_path, model)
    row = {"role": "user", "content": _objective(first, view[at]["content"]) if objective else view[at]["content"]}
    assert first._is_replayed_context_scaffold_message(row)
    statements = []
    first._dag._conn.set_trace_callback(statements.append)
    first._generated_context_carrier_remainder(row)
    proof, statements[:] = len(statements), []
    assert first._is_replayed_context_scaffold_message(row)
    first._dag._conn.set_trace_callback(None)
    assert len(statements) == proof
    first.on_session_reset()  # deletes the nodes: what was proven before does not count any more
    assert first._own_summary_texts == ("", ())
