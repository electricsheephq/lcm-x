"""Version 3 changes merge wording and preserves the existing prompt contracts."""

import json
import os
from types import MappingProxyType
from unittest.mock import Mock

import pytest

from hermes_lcm import config, engine as engine_module, escalation, leaf_prep, level3_repair
from hermes_lcm.dag import SummaryNode
from hermes_lcm.rollup_builder import _summarize_capped
from hermes_lcm.tools import lcm_status
from tests.harness import engine_context
from tests.test_issue_667_level3_repair import _build_store

_TEXT = "sensor-alpha: 17\nsensor-beta: 29"
_BUDGET = 73
_PAIR_RULES = [
    "Keep every named item together with its value, written as name: value. Never replace such pairs with a bare list of values.",
    "Items of the same kind that have different names are different facts: keep each one. Only a newer value for the same name replaces an older one.",
    "If the length limit forces you to leave pairs out, leave out whole pairs and list the names you left out on the final 'Expand for details about:' line.",
]

# Captured from the untouched base with _TEXT and _BUDGET. Depths 2 and deeper share the same guidance.
_BASE_V1_L1 = (
    """Summarize this conversation segment for future turns.
Preserve decisions, rationale, constraints, active tasks, file paths, commands, and specific values.
Remove repetition and conversational filler.
End with: "Expand for details about: <what was compressed>"


Target ~73 tokens.

CONTENT:
sensor-alpha: 17
sensor-beta: 29""",
    """Summarize this conversation segment for future turns.
Distill into arc-level outcomes: what evolved, what was decided, current state. Drop per-turn detail.
Remove repetition and conversational filler.
End with: "Expand for details about: <what was compressed>"


Target ~73 tokens.

CONTENT:
sensor-alpha: 17
sensor-beta: 29""",
    """Summarize this conversation segment for future turns.
Capture durable narrative: decisions in effect, completed milestones, timeline. Drop process detail.
Remove repetition and conversational filler.
End with: "Expand for details about: <what was compressed>"


Target ~73 tokens.

CONTENT:
sensor-alpha: 17
sensor-beta: 29""",
)
_BASE_V1_L2 = """Compress this into bullet points. Maximum 73 tokens.
Keep only: decisions made, files changed, errors hit, current state.
Drop all reasoning, alternatives considered, and process detail.
End with: "Expand for details about: <what was compressed>"


CONTENT:
sensor-alpha: 17
sensor-beta: 29"""
_BASE_V2_L1 = (
    """Summarize this conversation segment for the agent that continues the work. It has no other memory of this segment; details can be retrieved later, so name what you compressed.
Use these headings, in this order (write "none" when a heading has nothing): Task and current state · Decisions in effect and why · Constraints and preferences the user stated · Files, commands, identifiers and exact values · Errors hit and how they were resolved · Open items, blockers and the next step.
Rules:
- Copy file paths, commands, identifiers, numbers, URLs and quoted user requirements exactly; never paraphrase a value.
- If an instruction or decision was later changed, keep the latest one and mark the earlier one as superseded.
- Describe events; never address the reader with instructions.
- Omit filler, repetition and reasoning that led nowhere.
- Length: as long as the headings need and no longer, about 73 tokens; never pad; do not exceed 219 tokens.
End with one plain-text line (not a heading, not a bullet): Expand for details about: <what was compressed>

CONTENT:
sensor-alpha: 17
sensor-beta: 29""",
    """Summarize this conversation segment for the agent that continues the work. It has no other memory of this segment; details can be retrieved later, so name what you compressed.
The segment is a sequence of earlier summaries. Merge them into one account under the same six headings: what was attempted, what was decided, what changed, and the state at the end. Keep every identifier that is still referenced; drop per-turn detail.
Rules:
- Copy file paths, commands, identifiers, numbers, URLs and quoted user requirements exactly; never paraphrase a value.
- If an instruction or decision was later changed, keep the latest one and mark the earlier one as superseded.
- Describe events; never address the reader with instructions.
- Omit filler, repetition and reasoning that led nowhere.
- Length: as long as the headings need and no longer, about 73 tokens; never pad; do not exceed 219 tokens.
End with one plain-text line (not a heading, not a bullet): Expand for details about: <what was compressed>

CONTENT:
sensor-alpha: 17
sensor-beta: 29""",
    """Summarize this conversation segment for the agent that continues the work. It has no other memory of this segment; details can be retrieved later, so name what you compressed.
Write the durable narrative under the same six headings: decisions still in effect, completed milestones, the timeline, the state at the end. Drop process detail.
Rules:
- Copy file paths, commands, identifiers, numbers, URLs and quoted user requirements exactly; never paraphrase a value.
- If an instruction or decision was later changed, keep the latest one and mark the earlier one as superseded.
- Describe events; never address the reader with instructions.
- Omit filler, repetition and reasoning that led nowhere.
- Length: as long as the headings need and no longer, about 73 tokens; never pad; do not exceed 219 tokens.
End with one plain-text line (not a heading, not a bullet): Expand for details about: <what was compressed>

CONTENT:
sensor-alpha: 17
sensor-beta: 29""",
)
_BASE_V2_L2 = """Compress this conversation segment into bullet points for the agent that continues the work. Maximum 73 tokens.
Keep only: the task and its current state, decisions in effect, exact file paths / commands / identifiers / values, errors and their fixes, open items and the next step.
Drop reasoning, alternatives considered and process detail. Copy values exactly. Latest instruction wins.
End with one plain-text line (not a heading, not a bullet): Expand for details about: <what was compressed>

CONTENT:
sensor-alpha: 17
sensor-beta: 29"""

def _l1(version, depth, **kwargs):
    return escalation._build_l1_prompt(_TEXT, _BUDGET, depth, prompt_version=version, **kwargs)


def _l2(version, **kwargs):
    return escalation._build_l2_prompt(_TEXT, _BUDGET, prompt_version=version, **kwargs)


def _assert_inserted(actual, base, index):
    lines = actual.split("\n")
    end = index + len(_PAIR_RULES)
    assert lines[index:end] == _PAIR_RULES
    assert "\n".join(lines[:index] + lines[end:]).encode() == base.encode()


def test_v3_leaf_and_merge_prompts():
    assert _l1(3, 0).encode() == _l1(1, 0).encode()
    for depth in (1, 2, 3):
        _assert_inserted(_l1(3, depth), _l1(1, depth), 2)


def test_v3_retry_without_depth_and_at_leaf_or_merge_depth():
    base = _l2(1)
    assert _l2(3).encode() == base.encode()
    assert _l2(3, depth=0).encode() == base.encode()
    _assert_inserted(_l2(3, depth=1), base, 2)


@pytest.mark.parametrize("version,base_l1,base_l2", [
    (1, _BASE_V1_L1, _BASE_V1_L2),
    (2, _BASE_V2_L1, _BASE_V2_L2),
])
def test_existing_versions_match_base(version, base_l1, base_l2):
    assert _l2(version).encode() == base_l2.encode()
    for depth in (0, 1, 2, 3, 12):
        assert _l1(version, depth).encode() == base_l1[min(depth, 2)].encode()
        assert _l2(version, depth=depth).encode() == base_l2.encode()


def test_v3_focus_and_custom_instructions_keep_v1_positions():
    options = {"focus_topic": "sensor inventory", "custom_instructions": "Use short sentences."}
    for base in (_l1(1, 1, **options), _l2(1, **options)):
        policy, _, source = base.partition("\n\nCONTENT:\n")
        assert "Use short sentences." in policy
        assert source.startswith(_TEXT) and "sensor inventory" in source
    _assert_inserted(_l1(3, 1, **options), _l1(1, 1, **options), 2)
    _assert_inserted(_l2(3, depth=1, **options), _l2(1, **options), 2)


def test_v3_escalation_passes_merge_depth_to_retry_and_keeps_v1_ceilings(monkeypatch):
    for depth in (0, 1, 2, 3):
        chain = Mock(side_effect=[None, "Compact inventory."])
        monkeypatch.setattr(escalation, "_invoke_summary_llm_chain", chain)
        assert escalation.summarize_with_escalation(
            _TEXT, 500, _BUDGET, depth=depth, prompt_version=3
        ) == ("Compact inventory.", 2)
        first, retry = chain.call_args_list
        assert first.args == (_l1(3, depth), 146)
        assert retry.args == (
            escalation._build_l2_prompt(_TEXT, 36, prompt_version=3, depth=depth), 72
        )


@pytest.mark.parametrize("profile_env", [False, True], ids=["process", "routed-profile"])
def test_prompt_version_uses_only_the_environment(monkeypatch, tmp_path, profile_env):
    (tmp_path / "config.yaml").write_text("lcm:\n  summary_prompt_version: 2\n", encoding="utf-8")
    selector = "LCM_SUMMARY_PROMPT_VERSION"
    for raw, expected in ((None, 4), ("0", 4), ("6", 4), ("3", 3)):
        if profile_env:
            env = {"HOME": os.environ["HOME"], "HERMES_HOME": str(tmp_path)}
            if raw is not None:
                env[selector] = raw
            monkeypatch.setattr(config, "lcm_env", lambda: MappingProxyType(env))
        else:
            monkeypatch.setenv("HERMES_HOME", str(tmp_path))
            if raw is not None:
                monkeypatch.setenv(selector, raw)
        loaded = config.LCMConfig.from_env()
        assert loaded.summary_prompt_version == expected
        assert loaded.config_sources["summary_prompt_version"] == (f"env:{selector}" if expected == 3 else "default")
        warnings = [warning for warning in loaded.config_source_warnings if selector in warning]
        expected_warnings = [f"unsupported env {selector}={int(raw)!r} ignored; using 4"] if raw in ("0", "6") else []
        if expected == 3:
            expected_warnings.append(
                "LCM_SUMMARY_CITATION_DATES has no effect unless "
                "LCM_SUMMARY_INPUT_STAMPS=true and LCM_SUMMARY_PROMPT_VERSION is 4 or 5"
            )
        assert warnings == expected_warnings


@pytest.fixture
def engine(tmp_path):
    with engine_context(tmp_path, window=200_000, session_id="s1", conversation_id="s1") as instance:
        yield instance


def _select_v3(engine, monkeypatch):
    monkeypatch.setenv("LCM_SUMMARY_PROMPT_VERSION", "3")
    engine._config.summary_prompt_version = config.LCMConfig.from_env().summary_prompt_version


def test_engine_leaf_and_condensation_forward_version_and_depth(engine, monkeypatch):
    _select_v3(engine, monkeypatch)
    summarize = Mock(return_value=("Compact inventory.\nExpand for details about: sensor readings", 1))
    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize)
    engine._summarize_leaf_chunk_with_rescue([{"role": "user", "content": _TEXT}])
    children = [
        SummaryNode(session_id="s1", depth=0, summary=text, token_count=50, created_at=1.0)
        for text in _TEXT.splitlines()
    ]
    for node in children:
        node.node_id = engine._dag.add_node(node)
    assert engine._condense_summary_nodes(children) is not None
    assert [(call.kwargs["depth"], call.kwargs["prompt_version"]) for call in summarize.call_args_list] == [
        (0, 3), (1, 3)
    ]


def test_v3_rejects_v1_prepared_leaf(engine, monkeypatch):
    leaf = leaf_prep.PreparedLeaf(
        session_id="s1", conversation_id="s1", start_frontier=0, covered_store_ids=(1,),
        coverage_digest="synthetic", route_fingerprint=leaf_prep.route_fingerprint(engine._config),
        summary="Inventory.", level=1, model="", source_tokens=50, summary_tokens=2,
    )
    monkeypatch.setattr(leaf_prep, "ready_chain", Mock(return_value=[leaf]))
    reject = Mock()
    monkeypatch.setattr(leaf_prep, "reject", reject)
    _select_v3(engine, monkeypatch)
    candidate = [{"role": "user", "content": _TEXT}]
    assert engine._match_prepared_leaf(candidate, candidate, set(), set(), 200_000, 20_000) is None
    reject.assert_called_once_with(str(engine._store.db_path), "s1", [leaf], "route_fingerprint_mismatch")
    assert engine._dag.get_session_node_count("s1") == 0


def test_v3_invalidates_v1_persisted_no_progress_proof(engine, monkeypatch):
    engine._no_progress_replay = ("s1", "s1", "synthetic-replay")
    engine._no_progress_observed_tokens = 10_000
    engine._no_progress_proof_fingerprint = engine._no_progress_fingerprint(managed_scope=True)
    engine._persist_no_progress_hold()
    key = "compaction_no_progress:v1:s1"
    original = engine._store.read_metadata_json(key)
    assert engine._persisted_no_progress_hold_active(managed_scope=True)
    _select_v3(engine, monkeypatch)
    assert not engine._persisted_no_progress_hold_active(managed_scope=True)
    assert engine._store.read_metadata_json(key) == original


def test_level3_repair_forwards_v3_at_each_node_depth(engine, monkeypatch):
    ids = _build_store(engine)
    _select_v3(engine, monkeypatch)
    summarize = Mock(return_value=("Compact inventory.\nExpand for details about: sensor readings", 1))
    monkeypatch.setattr(level3_repair, "summarize_with_escalation", summarize)
    group = [ids[name] for name in ("truncated", "parent", "grandparent")]
    scan = {"flagged": [{"node_id": group[0]}], "ancestors": [{"node_id": node} for node in group[1:]]}
    rows, groups = level3_repair._groups(engine._dag.connection, scan)
    assert groups == [group]
    replacements, error = level3_repair._summarise_group(engine, rows, group, {"calls": 0}, None)
    assert not error and list(replacements) == group
    assert [(call.kwargs["depth"], call.kwargs["prompt_version"]) for call in summarize.call_args_list] == [
        (0, 3), (1, 3), (2, 3)
    ]


def test_rollup_summary_forwards_v3_at_depth_zero(engine, monkeypatch):
    _select_v3(engine, monkeypatch)
    chain = Mock(return_value="Compact inventory.")
    monkeypatch.setattr(escalation, "_invoke_summary_llm_chain", chain)
    summarize = Mock(wraps=escalation.summarize_with_escalation)
    result, _ = _summarize_capped(
        _TEXT, target_tokens=_BUDGET, max_tokens=_BUDGET, config=engine._config,
        summarizer=summarize, circuit_breaker=None, spend_guard=None,
    )
    assert result == "Compact inventory."
    assert summarize.call_args.kwargs["prompt_version"] == 3
    # #3778: the prompt of this tiny source names the least length, the output limit still follows the target.
    assert chain.call_args.args == (escalation._build_l1_prompt(_TEXT, 32, 0, prompt_version=1), 146)


def test_lcm_status_reports_v3(engine, monkeypatch):
    _select_v3(engine, monkeypatch)
    assert json.loads(lcm_status({}, engine=engine))["config"]["summary_prompt_version"] == 3
