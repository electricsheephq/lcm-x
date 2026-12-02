"""Threshold sweep ordering with stub summaries and explicitly seeded caches."""

import hashlib
import json
import sqlite3
import time
from dataclasses import asdict, replace
from itertools import product
from unittest.mock import Mock

import pytest

from hermes_lcm import compaction, engine as engine_module, leaf_prep, tokens
from hermes_lcm.escalation import ForegroundBudget
from hermes_lcm.tokens import count_messages_tokens, count_tokens
from tests.test_787_slice1_background_leaf_prep import _engine, _view
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_issue_605_foreground_budget import _depth_0_nodes
from tests.test_issue_605_foreground_budget import clock as clock
from tests.test_prepared_merges_pass_side import _seed
from tests.test_prepared_merges_pass_side import calls as calls
from tests.test_prepared_merges_pass_side import make_engine as make_engine
from tests.test_prepared_merges_pass_side import prep as prep


CAP = 136
LEAF = "Leaf summary." + " alpha beta gamma delta epsilon" * 15
MERGE = "Merged summary. Expand for details about: earlier turns"


@pytest.mark.parametrize(
    "leaf,merge,active,prior,started,still", list(product((False, True), repeat=6)),
)
def test_foreground_repair_truth_table(leaf, merge, active, prior, started, still):
    expected = active and still
    if leaf and merge:
        expected = expected and prior and started
    assert compaction._should_condense_before_foreground(
        leaf_prep_enabled=leaf, merge_prep_enabled=merge, sweep_active=active,
        prior_sweep_ran=prior, started_oversized=started, still_oversized=still,
    ) == expected


@pytest.fixture
def scripted(tmp_path, monkeypatch, clock, caplog):
    """Run real compress entry points and publication against temporary stores."""
    events = []
    engines = []
    caplog.set_level("INFO")
    monkeypatch.setattr(clock, "_real", lambda: 1000.0)
    monkeypatch.setattr(time, "time", clock)
    monkeypatch.setattr(time, "perf_counter", clock)
    monkeypatch.setattr(ForegroundBudget, "estimate", lambda *_: 30.0)
    # Pin the archive comparison to the character counter without starting an encoder download.
    monkeypatch.setattr(tokens, "_encoder", None)
    monkeypatch.setattr(tokens, "_encoder_ready", True)
    monkeypatch.setattr(tokens, "_encoder_generation", -1)

    def summarize_leaf(self, chunk, **kwargs):
        events.append("L")
        clock.offset += leaf_seconds
        return chunk, count_messages_tokens(chunk), leaf_text, 1, 0

    def summarize_merge(**kwargs):
        events.append("M")
        clock.offset += merge_seconds if "group " in kwargs["text"] else min(merge_seconds, 20)
        return MERGE, 1

    original_promote = leaf_prep.promoted
    original_merge = leaf_prep._LeafPrep.merge_published

    def promoted(*args):
        events.append("P")
        original_promote(*args)

    def merged(*args):
        events.append("C")
        original_merge(*args)

    monkeypatch.setattr(engine_module.LCMEngine, "_summarize_leaf_chunk_with_rescue", summarize_leaf)
    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize_merge)
    monkeypatch.setattr(leaf_prep, "promoted", promoted)
    monkeypatch.setattr(leaf_prep._LeafPrep, "merge_published", merged)

    def run(
        *, turns=(2, 1, 1), prep=0, restart=False, cached_merge=False, her=False, locked=False,
        switches=(True, True), slow=True, target=CAP,
    ):
        nonlocal leaf_text, leaf_seconds, merge_seconds
        leaf_text = LEAF if slow or her else "Leaf summary."
        leaf_seconds = 20 if slow else 0
        merge_seconds = 50 if slow else 0
        directory = tmp_path / str(len(engines))
        directory.mkdir()

        def open_engine():
            engine = _engine(
                directory, background_leaf_prep_enabled=switches[0],
                background_merge_prep_enabled=switches[1], condensation_fanin=2,
                survival_fit=False, embeddings_enabled=False, summary_prefix_target_tokens=target,
                foreground_soft_seconds=0, foreground_hard_seconds=100, leaf_chunk_tokens=1200,
                depth_target_ratio=0.70 if her else 0, proactive_recall_enabled=False,
            )
            engines.append(engine)
            return engine

        engine = open_engine()
        if her:
            engine._dag.add_node(engine_module.SummaryNode(
                session_id="S", summary="Prior conversation", token_count=80, source_token_count=200, created_at=1,
            ))
        else:
            _depth_0_nodes(engine, 3)
        if locked:
            # Keep the first cached publication, then fail the second publication.
            _depth_0_nodes(engine, 2)
            nodes = engine._summary_frontier_nodes()
            _seed(engine, nodes[:2])
            _seed(engine, nodes[2:4])
            add_node = engine._dag.add_node

            def publish(node, **kwargs):
                if node.depth and node.source_ids == [source.node_id for source in nodes[2:4]]:
                    raise sqlite3.OperationalError("database is locked")
                return add_node(node, **kwargs)

            monkeypatch.setattr(engine._dag, "add_node", publish)

        output = _view(0)
        end = 0
        history = []
        for index, added in enumerate(turns):
            if restart and index == 1:
                engine.shutdown()
                engine = open_engine()
                assert engine.get_status()["threshold_full_sweep"]["status"] == "never_run"
            if cached_merge and index == 1:
                _seed(engine, engine._select_threshold_sweep_condensation_group(), summary=MERGE)
            view = output + _view(end + added)[1 + 2 * end:]
            end += added
            engine.ingest(view)
            if prep and switches[0]:
                _seed_leaves(engine, view, abs(prep), refuse=prep < 0)
            if not switches[0] and switches[1]:
                group = engine._select_threshold_sweep_condensation_group()
                if group:
                    _seed(engine, group)

            caplog.clear()
            events.clear()
            before = engine._summary_frontier_tokens()
            previous_leaves = engine._dag.count_at_depth("S", 0)
            output = engine.compress(view, current_tokens=engine.threshold_tokens + 9_000)
            status = engine.get_status()["threshold_full_sweep"]
            logs = list(caplog.messages)
            history.append({
                "before": before, "after": engine._summary_frontier_tokens(),
                "leaves": engine._dag.count_at_depth("S", 0) - previous_leaves,
                "merges": status["condensation_passes"], "pre": status.get("pre_leaf_condensation_passes", 0),
                "total": status["total_passes"], "order": "".join(events),
                "tokens": count_messages_tokens(output), "reason": status["stop_reason"],
                "depth_target": status.get("depth_target_tokens"),
                "logs": logs, "nodes": [asdict(node) for node in engine._dag.get_session_nodes("S")],
                "return_is_input": output == view,
            })
        return history

    leaf_text, leaf_seconds, merge_seconds = "", 0, 0
    yield run
    for engine in reversed(engines):
        if not engine._compaction_is_closing():
            engine.shutdown()


def _seed_leaves(engine, view, limit, *, refuse):
    mapping = engine._get_store_id_map_for_messages(view)
    frontier = engine._store_complete_frontier()
    systems = tuple(mapping[id(row)] for row in view if row["role"] == "system" and mapping.get(id(row), 0) > frontier)
    rows = [(mapping[id(row)], row) for row in view if mapping.get(id(row), 0) > frontier and row["role"] != "system"]
    prepared = []
    for index in range(0, min(len(rows) - 2, 2 * limit), 2):
        ids, chunk = zip(*rows[index:index + 2])
        leaf = leaf_prep.PreparedLeaf(
            "S", "conv", frontier, ids, leaf_prep.committed_coverage_digest(engine._store.connection, ids),
            leaf_prep.route_fingerprint(engine._config), LEAF, 1, "stub",
            count_messages_tokens(chunk), count_tokens(LEAF), systems if not prepared else (),
        )
        prepared.append(replace(leaf, coverage_digest="stale") if refuse and not prepared else leaf)
        frontier = leaf.covered_end
    if prepared:
        leaf_prep._LEAF_PREP._cache[str(engine._store.db_path), "conv"] = prepared


def _summary(history):
    return [(row["after"], row["leaves"], row["merges"], row["order"]) for row in history]


def _progress(history):
    return [(row["leaves"], row["tokens"]) for row in history]


def _off_snapshot(history):
    return hashlib.sha256(json.dumps(
        [(row["order"], row["nodes"], row["logs"]) for row in history], sort_keys=True,
    ).encode()).hexdigest()


def test_stopped_worker_repairs_on_later_sweeps(scripted):
    first, second, third = scripted()
    assert first["before"] > CAP and first["order"].startswith("LM") and first["merges"]
    assert second["order"].startswith("ML")
    assert "L" in third["order"]
    assert any(row["after"] <= CAP for row in (first, second, third)), _summary((first, second, third))


def test_restart_defers_repair_for_one_sweep(scripted):
    history = scripted(restart=True)
    assert [row["order"][:2] for row in history] == ["LM", "LM", "ML"], _summary(history)
    assert sum(row["after"] > CAP for row in history) <= 2


def test_prepared_merge_satisfies_repair_before_the_leaf(scripted):
    first, second = scripted(turns=(2, 1), cached_merge=True)
    assert first["after"] > CAP
    assert second["order"].startswith("CL")
    assert second["after"] <= CAP
    assert second["pre"] == 1
    assert second["total"] == second["leaves"] + second["merges"]


def test_her_under_cap_before_promotion(scripted, monkeypatch):
    original = engine_module.LCMEngine._run_threshold_sweep_condensation
    before_cached_merges = []

    def run(self, **kwargs):
        if kwargs.get("cached_only"):
            before_cached_merges.append(self._summary_frontier_tokens())
        return original(self, **kwargs)

    monkeypatch.setattr(engine_module.LCMEngine, "_run_threshold_sweep_condensation", run)
    row, = scripted(turns=(4,), prep=1, her=True, slow=False)
    assert row["depth_target"] and row["before"] < CAP < before_cached_merges[0]
    assert row["order"] == "PLLMM"  # Archived HEAD also skips pre-leaf condensation when it starts under the cap.


# Per-pass (new leaves, returned tokens) from git archive a651945e, using this same script.
@pytest.mark.parametrize(("prep", "base"), [
    pytest.param(4, [(4, 1339), (4, 1340), (4, 1373)], id="all"),
    pytest.param(3, [(4, 1257), (4, 1324), (4, 1392)], id="most"),
    pytest.param(1, [(4, 1260), (4, 1447), (4, 1396)], id="few"),
    pytest.param(0, [(4, 1260), (4, 1334), (4, 1409)], id="none"),
    pytest.param(-1, [(4, 1260), (4, 1334), (4, 1409)], id="refused"),
])
def test_three_sweeps_match_or_exceed_base_progress(scripted, prep, base):
    history = scripted(turns=(5, 4, 4), prep=prep, slow=False)
    for (leaves, returned_tokens), (base_leaves, base_tokens) in zip(_progress(history), base, strict=True):
        assert leaves >= base_leaves and returned_tokens <= base_tokens
    for row in history:
        assert row["order"].count("P") == max(0, prep)
        refused = "LCM prepared leaf promotion rejected: reason=coverage_digest_mismatch leaves=1"
        assert (refused in row["logs"]) == (prep < 0)


def test_cache_miss_is_not_the_pass_stop(scripted, monkeypatch):
    original = engine_module.LCMEngine._run_threshold_sweep_condensation
    cached_stops = []

    def run(self, **kwargs):
        result = original(self, **kwargs)
        if kwargs.get("cached_only"):
            cached_stops.append(result)
        return result

    monkeypatch.setattr(engine_module.LCMEngine, "_run_threshold_sweep_condensation", run)
    row, = scripted(turns=(2,))
    assert cached_stops == [(0, "no_prepared_merge")]
    assert row["reason"] in {"summary_prefix_target_reached", "time_budget_exhausted"}
    stop, = [line for line in row["logs"] if line.startswith("LCM compaction stop:")]
    assert f"reason={row['reason']} " in stop and "no_prepared_merge" not in stop


def test_cached_only_checks_group_without_foreground_gates(make_engine, calls, monkeypatch):
    engine = make_engine(leaves=4)
    route_stop = Mock(side_effect=AssertionError("foreground route consulted"))
    monkeypatch.setattr(engine, "_summary_route_stop_applies", route_stop)

    def run(target):
        return engine._run_threshold_sweep_condensation(
            target_tokens=target, pass_budget=0, deadline=-1, cached_only=True, on_cached_merge=published,
        )

    published = Mock()
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes[2:])
    assert run(CAP) == (0, "no_prepared_merge")
    _seed(engine, nodes[:2])
    assert run(500) == (2, "summary_prefix_target_reached")
    assert run(1) == (0, "no_prepared_merge")
    _seed(engine, engine._select_threshold_sweep_condensation_group())
    assert run(1) == (1, "no_same_depth_condensation_group")
    assert published.call_count == 3 and not calls
    route_stop.assert_not_called()


def test_cached_publication_lock_returns_replay_safe_input(scripted, monkeypatch):
    original = engine_module.LCMEngine._condense_before_leaves
    remaining = []

    def condense(self, state, *args, **kwargs):
        result = original(self, state, *args, **kwargs)
        remaining.append(state.max_leaf_passes)
        return result

    monkeypatch.setattr(engine_module.LCMEngine, "_condense_before_leaves", condense)
    row, = scripted(turns=(2,), locked=True)
    assert row["reason"] == "sqlite_publication_locked" and row["return_is_input"]
    assert row["order"] == "C" and row["leaves"] == 0
    assert row["merges"] == row["pre"] == row["total"] == 1
    assert remaining == [compaction._THRESHOLD_FULL_SWEEP_MAX_PASSES]
    # The replay-safe outcome, published DAG and log lines match the archived pre-leaf lock.
    assert _off_snapshot([row]) == "c6947db89a3743272ed39e22e85966cc412951f94011712967cda49ee097138b"


def test_first_promotion_is_restored_before_cached_merges(scripted, monkeypatch):
    original = engine_module.LCMEngine._condense_before_leaves
    before_cached_merges = []

    def condense(self, state, *args, **kwargs):
        before_cached_merges.append((state.leaf_passes, state.budget.selected))
        return original(self, state, *args, **kwargs)

    monkeypatch.setattr(engine_module.LCMEngine, "_condense_before_leaves", condense)
    row, = scripted(turns=(2,), prep=-1)
    assert "LCM prepared leaf promotion rejected: reason=coverage_digest_mismatch leaves=1" in row["logs"]
    assert before_cached_merges == [(0, False)]
    assert row["order"] == "LM" and row["leaves"] == 1


# Archived HEAD digests include every published node and every captured log line, with a fresh clock per case.
@pytest.mark.parametrize(("switches", "expected"), [
    pytest.param((False, True), "81c1f00e9c20ba824872dfe497bee179ffe53a18ca45489f2f843c6b9b0b157c", id="leaf-off"),
    pytest.param((True, False), "5a3f268681341f1068de65cf342c6987d7feece66cfdde2044a6f3948ea4462b", id="merge-off"),
])
def test_either_switch_off_matches_base(scripted, switches, expected):
    history = scripted(prep=1, switches=switches)
    assert _off_snapshot(history) == expected
