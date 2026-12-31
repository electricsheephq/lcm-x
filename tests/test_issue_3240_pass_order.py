"""Threshold sweep ordering with stub summaries and explicitly seeded caches."""

import hashlib
import json
import re
import sqlite3
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from itertools import product
from unittest.mock import Mock

import pytest

from hermes_lcm import compaction, engine as engine_module, leaf_prep, tokens
from hermes_lcm.escalation import ForegroundBudget, ForegroundEstimates, SweepBudgetExhausted
from hermes_lcm.summary_stamps import without_span
from hermes_lcm.tokens import count_messages_tokens, count_tokens
from tests.old_form import without_spans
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
SOFT_PUSH = dict(turns=(4,), prep=2, cached_merge=True, initial_nodes=2, node_tokens=40, soft=60, estimate=70)

# Recorded with the same scripted fixture on a git archive of a651945e.
BASE_OVERLOAD = [
    ("ML", 1, 1134), ("ML", 1, 148), ("ML", 1, 254), ("ML", 1, 148),
    ("LLLL", 4, 628), ("ML", 1, 522), ("ML", 1, 416), ("ML", 1, 310),
]
BASE_OVERLOAD_SNAPSHOTS = {
    True: "91b8e676f4e47365e843ad642c4ff457f7f8602e91b5b0f6260e335eaa752070",
    False: "37311ab0a4c9d540020ee130fa9ca35922fe5510bda453abfa45dd8524a6a6be",
}
BASE_GRID = {
    4: [(4, 388), (4, 416), (4, 444)],
    3: [(4, 1494), (4, 868), (4, 1122)],
    1: [(2, 1254), (2, 388), (2, 402)],
    0: [(1, 1134), (1, 148), (1, 254)],
    -1: [(1, 1134), (1, 148), (1, 254)],
}
BASE_INTERRUPTED_SNAPSHOT = "05e2e45464634f633070c66f37a8f065a71d5b67b020add0588fe9a3ac02d340"


@pytest.mark.parametrize(
    "leaf,merge,active,started,still", list(product((False, True), repeat=5)),
)
def test_foreground_repair_truth_table(leaf, merge, active, started, still):
    expected = active and still
    if leaf and merge:
        expected = expected and started
    assert compaction._should_condense_before_foreground(
        leaf_prep_enabled=leaf, merge_prep_enabled=merge, sweep_active=active,
        started_oversized=started, still_oversized=still,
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
    monkeypatch.setattr(ForegroundBudget, "estimate", lambda *_: estimate_seconds)
    # Pin the archive comparison to the character counter without starting an encoder download.
    monkeypatch.setattr(tokens, "_encoder", None)
    monkeypatch.setattr(tokens, "_encoder_ready", True)
    monkeypatch.setattr(tokens, "_encoder_generation", -1)

    def summarize_leaf(self, chunk, **kwargs):
        events.append("L")
        clock.offset += 20
        return chunk, count_messages_tokens(chunk), LEAF, 1, 0

    def summarize_merge(**kwargs):
        events.append("M")
        clock.offset += 20 if legacy_merge_cost and "group " not in kwargs["text"] else 50
        return MERGE, 1

    original_promote = leaf_prep.promoted
    original_merge = leaf_prep._LeafPrep.merge_published

    def promoted(*args):
        events.append("P")
        original_promote(*args)
        if expire_during_promotion:
            clock.offset += 101

    def merged(*args):
        events.append("C")
        original_merge(*args)

    monkeypatch.setattr(engine_module.LCMEngine, "_summarize_leaf_chunk_with_rescue", summarize_leaf)
    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize_merge)
    monkeypatch.setattr(leaf_prep, "promoted", promoted)
    monkeypatch.setattr(leaf_prep._LeafPrep, "merge_published", merged)

    def run(
        *, turns=(2, 1, 1), prep=0, fresh_engine_each_pass=False, cached_merge=False, her=False,
        locked=False, switches=(True, True), initial_nodes=3, promotion_deadline=False,
        preserve_off_clock=False, node_tokens=1000, soft=0, hard=100, estimate=30, depth_target=False,
    ):
        nonlocal expire_during_promotion, legacy_merge_cost, estimate_seconds
        clock.offset = 0
        expire_during_promotion = promotion_deadline
        legacy_merge_cost = preserve_off_clock
        estimate_seconds = estimate
        directory = tmp_path / str(len(engines))
        directory.mkdir()

        def open_engine():
            engine = _engine(
                directory, background_leaf_prep_enabled=switches[0],
                background_merge_prep_enabled=switches[1], condensation_fanin=2,
                survival_fit=False, embeddings_enabled=False, summary_prefix_target_tokens=CAP,
                foreground_soft_seconds=soft, foreground_hard_seconds=hard, leaf_chunk_tokens=1200,
                depth_target_ratio=0.70 if her or depth_target else 0,
            )
            engines.append(engine)
            return engine

        engine = open_engine()
        if her:
            engine._dag.add_node(engine_module.SummaryNode(
                session_id="S", summary="Prior conversation", token_count=80, source_token_count=200, created_at=1,
            ))
        elif node_tokens != 1000:
            for index in range(initial_nodes):
                engine._dag.add_node(engine_module.SummaryNode(
                    session_id="S", depth=0, summary=f"small {index}", token_count=node_tokens,
                    source_token_count=200, source_ids=[], source_type="messages", created_at=float(index + 1),
                ))
        else:
            _depth_0_nodes(engine, initial_nodes)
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
            if fresh_engine_each_pass and index:
                engine.shutdown()
                engine = open_engine()
            if cached_merge and index == 0:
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
            previous_leaves = engine._dag.get_session_depth_stats("S").get(0, {}).get("count", 0)
            output = engine.compress(view, current_tokens=engine.threshold_tokens + 9_000)
            status = engine.get_status()["threshold_full_sweep"]
            logs = list(caplog.messages)
            if preserve_off_clock:
                # The archived log digest includes prompt sizes and the raw backlog after each sweep.
                sizes = f"{count_messages_tokens(view)}→{count_messages_tokens(output)} tokens"
                plain_view, plain_output = without_spans(view), without_spans(output)
                old_sizes = f"{count_messages_tokens(plain_view)}→{count_messages_tokens(plain_output)} tokens"
                backlog = f"backlog_tokens={engine._raw_backlog_tokens(output)} "
                old_backlog = f"backlog_tokens={engine._raw_backlog_tokens(plain_output)} "
                logs = [line.replace(sizes, old_sizes).replace(backlog, old_backlog) for line in logs]
            history.append({
                "before": before, "after": engine._summary_frontier_tokens(),
                "leaves": engine._dag.get_session_depth_stats("S").get(0, {}).get("count", 0) - previous_leaves,
                "merges": status["condensation_passes"], "pre": status.get("pre_leaf_condensation_passes", 0),
                "total": status["total_passes"], "order": "".join(events),
                "output": output, "reason": status["stop_reason"],
                "depth_target": status.get("depth_target_tokens"),
                "logs": logs, "nodes": [asdict(node) for node in engine._dag.get_session_nodes("S")],
                "return_is_input": output == view,
            })
        return history

    expire_during_promotion = legacy_merge_cost = False
    estimate_seconds = 30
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
    return [(row["order"], row["leaves"], row["after"]) for row in history]


def _plain_nodes(row):
    # Keep the original synthetic counts on seeded nodes. Only undo the cost of a new range.
    extra = {n["node_id"]: n["token_count"] - count_tokens(without_span(n["summary"]))
             for n in row["nodes"] if without_span(n["summary"]) != n["summary"]}
    for node in row["nodes"]:
        if node["node_id"] in extra:
            assert node["token_count"] == count_tokens(node["summary"])
    return [dict(n, summary=without_span(n["summary"]), token_count=n["token_count"] - extra.get(n["node_id"], 0),
                 source_token_count=n["source_token_count"] - (
                     sum(extra.get(i, 0) for i in n["source_ids"]) if n["source_type"] == "nodes" else 0))
            for n in row["nodes"]]


def _published_and_returned(history):
    return hashlib.sha256(json.dumps(
        [(_plain_nodes(row), without_spans(row["output"])) for row in history], sort_keys=True,
    ).encode()).hexdigest()


def _returned_digest(row, *, normalize_node_ids=False):
    output = without_spans(row["output"])
    if normalize_node_ids:
        # Moving the cached merge before the leaf changes their allocation order in the DAG.
        header = re.compile(r"^(\[[^\n\]]+ Summary \(d\d+, node )\d+(\)\])$", re.M)
        output = [dict(message, content=header.sub(r"\g<1>ID\2", message["content"])) for message in output]
    return hashlib.sha256(json.dumps(output, sort_keys=True).encode()).hexdigest()


def _overload(scripted, fresh):
    return scripted(turns=(6,) * 8, fresh_engine_each_pass=fresh)


def _grid(scripted, prepared):
    return scripted(turns=(5, 4, 4), prep=prepared)


def _promotion_interrupted(scripted, monkeypatch):
    original = engine_module.LCMEngine._condense_before_leaves
    prepared_leaf_waiting = []

    def condense(engine, *args, **kwargs):
        prepared_leaf_waiting.append(leaf_prep.has_cached_leaf(
            engine._store.db_path, engine._conversation_id, engine._store_complete_frontier(),
        ))
        return original(engine, *args, **kwargs)

    monkeypatch.setattr(engine_module.LCMEngine, "_condense_before_leaves", condense)
    row, = scripted(turns=(5,), prep=2, cached_merge=True, promotion_deadline=True)
    assert prepared_leaf_waiting == [True]
    return row


def _off_snapshot(history):
    return hashlib.sha256(json.dumps(
        [(row["order"], _plain_nodes(row),
          [line for line in row["logs"] if not line.startswith("LCM compaction work: ")])
         for row in history], sort_keys=True,
    ).encode()).hexdigest()


@pytest.mark.parametrize("fresh", [True, False], ids=["fresh-engine", "same-engine"])
def test_stopped_worker_matches_base_on_every_sweep(scripted, fresh):
    history = _overload(scripted, fresh)
    assert history[0]["before"] > CAP
    assert _summary(history) == BASE_OVERLOAD
    assert _published_and_returned(history) == BASE_OVERLOAD_SNAPSHOTS[fresh]


@pytest.mark.parametrize(
    "initial_nodes, first_calls", [(2, "CL"), (4, "CM")], ids=["under-cap-after-merge", "still-over"],
)
def test_prepared_merge_decides_foreground_order(scripted, monkeypatch, initial_nodes, first_calls):
    original = engine_module.LCMEngine._run_threshold_sweep_condensation
    prepared_steps = []

    def condense(engine, **kwargs):
        result = original(engine, **kwargs)
        if kwargs.get("cached_only"):
            prepared_steps.append((result, engine._summary_frontier_tokens()))
        return result

    monkeypatch.setattr(engine_module.LCMEngine, "_run_threshold_sweep_condensation", condense)
    row, = scripted(turns=(4,), cached_merge=True, initial_nodes=initial_nodes)
    ((published, reason), remaining), = prepared_steps
    covered = initial_nodes == 2
    assert published == 1 and (remaining <= CAP) == covered
    assert reason == ("summary_prefix_target_reached" if covered else "no_prepared_merge")
    assert row["before"] > CAP and row["order"].startswith(first_calls)
    assert row["pre"] == (1 if covered else 2)
    assert row["total"] == row["leaves"] + row["merges"]


def test_her_under_cap_before_promotion(scripted, monkeypatch):
    original = engine_module.LCMEngine._run_threshold_sweep_condensation
    before_cached_merges = []

    def run(self, **kwargs):
        if kwargs.get("cached_only"):
            before_cached_merges.append(self._summary_frontier_tokens())
        return original(self, **kwargs)

    monkeypatch.setattr(engine_module.LCMEngine, "_run_threshold_sweep_condensation", run)
    row, = scripted(turns=(4,), prep=1, her=True)
    assert row["depth_target"] and row["before"] < CAP < before_cached_merges[0]
    # The observed prompt is still above the trigger after one leaf. Finish the ordinary pass before merging.
    assert row["order"] == "PLLM"
    assert (row["leaves"], row["merges"], row["total"]) == (3, 1, 4)
    assert row["output"][-2:] == _view(4)[-2:]


@pytest.fixture
def admissions(scripted, monkeypatch):
    attempts = []
    admit_attempt = ForegroundBudget.admit_attempt
    summarize_leaf = engine_module.LCMEngine._summarize_leaf_chunk_with_rescue

    def observe(budget, route):
        try:
            result = admit_attempt(budget, route)
        except SweepBudgetExhausted as exc:
            attempts.append((budget.progress, budget.leaf_reserve, exc.reason))
            raise
        attempts.append((budget.progress, budget.leaf_reserve, ""))
        return result

    def summarize(engine, chunk, **kwargs):
        engine._foreground_call_budget().admit_attempt(engine._primary_summary_route())
        return summarize_leaf(engine, chunk, **kwargs)

    monkeypatch.setattr(ForegroundBudget, "admit_attempt", observe)
    monkeypatch.setattr(engine_module.LCMEngine, "_summarize_leaf_chunk_with_rescue", summarize)
    return attempts


def test_under_cap_prepared_merge_preserves_first_leaf(scripted, admissions):
    row, = scripted(**SOFT_PUSH)
    assert row["before"] < CAP < row["after"]
    assert (row["leaves"], count_messages_tokens(without_spans(row["output"]))) == (3, 1576)
    assert row["order"] in {"PPLC", "PPCL"}
    assert admissions[0] == ("", 0, "")
    stop, = [line for line in row["logs"] if line.startswith("LCM compaction stop:")]
    assert "progress=leaf " in stop


# Returned-list digests from the same probe on a651945e.
@pytest.mark.parametrize("overrides, tokens_returned, returned_digest", [
    pytest.param(dict(estimate=40), 1340, "78240bbec5f353189a122d9aee46743d7d4cbed9c83466ab3d4275463b4f98cb",
                 id="estimate-fits"),
    pytest.param(dict(soft=0), 1340, "78240bbec5f353189a122d9aee46743d7d4cbed9c83466ab3d4275463b4f98cb",
                 id="soft-off"),
    pytest.param(dict(cached_merge=False), 1576, "a92965ca2725a4a6d311c26f11e185543481d75a405b91ff198ebb87a10f930c",
                 id="cache-empty"),
])
def test_under_cap_prepared_merge_controls(scripted, admissions, overrides, tokens_returned, returned_digest):
    row, = scripted(**(SOFT_PUSH | overrides))
    assert (row["leaves"], count_messages_tokens(without_spans(row["output"]))) == (3, tokens_returned)
    assert _returned_digest(row, normalize_node_ids=True) == returned_digest


def test_under_cap_prepared_merge_with_default_budgets_and_depth_target(scripted, admissions):
    row, = scripted(**(SOFT_PUSH | dict(hard=0, depth_target=True)))
    assert row["depth_target"]
    assert row["before"] < CAP < row["after"]
    # The cached merge leaves room for the first leaf. Depth cannot buy another 70s call past the 60s target.
    assert row["order"] in {"PPLC", "PPCL"}
    assert row["reason"] == "soft_target_reached"
    assert (row["leaves"], count_messages_tokens(without_spans(row["output"]))) == (3, 1576)
    assert _returned_digest(row, normalize_node_ids=True) == (
        "3895d4f45d4d91910a804685f83890711f812f94039efcffe2af8c57912765fd"
    )


def test_over_cap_prepared_merge_keeps_repair_reserve_and_leaf_admission(scripted, admissions):
    row, = scripted(turns=(4,), cached_merge=True, initial_nodes=4, soft=75, estimate=70)
    assert row["before"] > CAP and row["after"] > CAP
    assert admissions == [
        ("condensation", 70, "time_budget_exhausted"),  # Repair merge with the leaf reserve held.
        ("condensation", 0, ""),  # Leaf pre-check and first attempt.
        ("condensation", 0, ""),
        ("condensation", 0, "soft_target_reached"),  # Next leaf, after the first has spent 20 s.
    ]
    assert (row["order"], row["leaves"], count_messages_tokens(without_spans(row["output"]))) == ("CL", 1, 3354)
    assert _returned_digest(row) == "dae676f1bff3ec45da79ba04c5c178e13ccb29b85c516925a6b94636b63a1677"


def test_under_cap_prepared_merge_restores_progress_before_after_leaf_merges(scripted, admissions):
    row, = scripted(**(SOFT_PUSH | dict(turns=(3,))))
    assert row["before"] < CAP < row["after"]
    assert row["order"] == "PPC" and row["leaves"] == 2
    assert row["reason"] == "soft_target_reached"
    assert admissions == [("condensation", 0, "soft_target_reached")]
    assert count_messages_tokens(without_spans(row["output"])) == 1441
    assert _returned_digest(row) == "493224fc05c5f6c0ae1f886b8f3c0bcf8e853e04784ea11c9cfb82ad57d12e04"


@pytest.mark.parametrize("mode, progress", [
    pytest.param(dict(cached_only=True, count_as_progress=False), "", id="cached-only-suppressed"),
    pytest.param(dict(cached_only=True), "condensation", id="cached-only-default"),
    pytest.param({}, "condensation", id="normal"),
])
def test_seeded_merge_progress_in_sweep_loop(make_engine, calls, monkeypatch, mode, progress):
    engine = make_engine()
    _seed(engine, engine._summary_frontier_nodes())
    budget = ForegroundBudget(soft=60, hard=120, configured_timeout=120, estimates=ForegroundEstimates())
    monkeypatch.setattr(engine, "_foreground_call_budget", lambda: budget)
    assert engine._run_threshold_sweep_condensation(
        target_tokens=CAP, pass_budget=1, deadline=budget.step_deadline, **mode,
    ) == (1, "summary_prefix_target_reached")
    assert budget.progress == progress and not calls


@pytest.mark.parametrize("prep", [4, 3, 1, 0, -1], ids=["all", "most", "few", "none", "refused"])
def test_three_sweeps_match_base_with_no_prepared_merge(scripted, prep):
    history = _grid(scripted, prep)
    assert [(row["leaves"], row["after"]) for row in history] == BASE_GRID[prep]
    for row in history:
        assert row["order"].count("P") == max(0, prep)
        refused = "LCM prepared leaf promotion rejected: reason=coverage_digest_mismatch leaves=1"
        assert (refused in row["logs"]) == (prep < 0)


def test_deadline_with_ready_leaf_still_runs_post_loop_step(scripted, monkeypatch):
    row = _promotion_interrupted(scripted, monkeypatch)
    assert row["before"] > CAP and row["reason"] == "time_budget_exhausted"
    assert row["order"] == "PC" and row["pre"] == 1
    assert _published_and_returned([row]) == BASE_INTERRUPTED_SNAPSHOT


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


def test_cached_only_stops_when_selected_group_vanishes(make_engine, calls, monkeypatch):
    engine = make_engine()
    group = engine._summary_frontier_nodes()
    _seed(engine, group)
    select = Mock(side_effect=[group])
    monkeypatch.setattr(engine, "_select_threshold_sweep_condensation_group", select)
    monkeypatch.setattr(engine, "_condensation_in_flight", lambda group: nullcontext())
    published = Mock()
    assert engine._run_threshold_sweep_condensation(
        target_tokens=CAP, pass_budget=0, deadline=-1, cached_only=True, on_cached_merge=published,
    ) == (0, "no_prepared_merge")
    select.assert_called_once_with()
    published.assert_not_called()
    assert not calls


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
    assert row["order"] == "ML" and row["leaves"] == 1


# Archived HEAD digests include every published node and every captured log line, with a fresh clock per case.
@pytest.mark.parametrize(("switches", "expected"), [
    pytest.param((False, True), "81c1f00e9c20ba824872dfe497bee179ffe53a18ca45489f2f843c6b9b0b157c", id="leaf-off"),
    pytest.param((True, False), "5a3f268681341f1068de65cf342c6987d7feece66cfdde2044a6f3948ea4462b", id="merge-off"),
])
def test_either_switch_off_matches_base(scripted, switches, expected):
    history = scripted(prep=1, switches=switches, preserve_off_clock=True)
    assert _off_snapshot(history) == expected
