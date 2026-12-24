"""Two-tree UID differential. Set PORTA_MAIN_REF to a detached checkout of main at MAIN.

The lane checkout is discovered automatically. PORTA_UID_ON_REF optionally supplies a detached
checkout of the release line's tip at RELEASE (all uid rounds, steps A to C) for the same workload
in mode on.
"""

import hashlib
import json
import logging
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
from contextlib import closing
from copy import deepcopy

import pytest


ROOT = Path(__file__).resolve().parents[2]
REFS = ROOT.parent / "refs"
# The comparators: main at the port's last main merge (a later merge sets PORTA_MAIN_SHA to the new
# main commit), and the release line's tip with every uid round in.
MAIN = os.environ.get("PORTA_MAIN_SHA", "6e4cbadd6b56db0c9afaee43eee51cdcd6335735")
RELEASE = "cf36ccb79adbac1c2cbcbe94b371de4260ae9a5d"
SEED = 2815005
ORIGINAL_CASE_COUNT = 208
NO_LEAF_SEED = 2815020
NO_LEAF_EXITS = (
    "hard-budget", "budget-after-condensation", "stub-first", "below-threshold-cleanup",
    "route-unavailable", "anchor_ids", "replay_drops", "adopted-replay",
)
CASE_COUNT = ORIGINAL_CASE_COUNT + 2 * len(NO_LEAF_EXITS)


def _digest(value):
    data = value if isinstance(value, str) else json.dumps(value, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8", errors="surrogatepass")).hexdigest()


def _turns(rng, count, *, offset=0):
    rows = []
    for i in range(offset, offset + count):
        turn = [
            {"role": "user", "content": f"Request {i}: " + "alpha beta " * rng.randrange(12, 35)},
            {"role": "assistant", "content": f"Reply {i}: " + "gamma delta " * rng.randrange(8, 24)},
        ]
        if i == 1 or rng.random() < 0.45:
            call_id = f"call-{i}"
            turn[1:1] = [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": call_id, "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": call_id, "content": f"Output {i}: " + "epsilon " * 120},
            ]
        for j, row in enumerate(turn):
            row.update(message_uid=f"uid-{i}-{j}", timestamp=float(1000 + 10 * i + j))
        rows.extend(turn)
    return rows


def _snapshot(engine, returned=None):
    conn = engine._store._conn
    rows = [[sid, session, role, _digest(content), stamp] for sid, session, role, content, stamp in conn.execute(
        "SELECT store_id, session_id, role, content, observed_at FROM messages ORDER BY store_id")]
    bindings = list(conn.execute(
        "SELECT * FROM host_uid_bindings ORDER BY store_id, uid, lineage_key, kind, binding_version, "
        "proof_kind, created_at, first_check, disagree_seen")) if engine._store._host_uid_table_exists() else None
    lifecycle = engine._lifecycle.get_by_conversation("port-a")
    reconciliation = engine._last_ingest_reconciliation
    return {
        "rows": rows,
        "bindings": None if bindings is None else [list(row) for row in bindings],
        "session": engine._session_id,
        "ingest_cursor": engine._ingest_cursor,
        "reconciliation": dict(reconciliation),
        "compaction_cursor": engine._last_compacted_store_id,
        "frontier": lifecycle.current_frontier_store_id if lifecycle else None,
        "compression_status": engine._last_compression_status,
        "compression_reason": engine._last_compression_noop_reason,
        "returned": None if returned is None else _digest(returned),
    }


def _case(home, index, rng):
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.engine import LCMEngine
    from hermes_lcm.reconcile import _HERMES_PRUNED_TOOL_PLACEHOLDER

    settings = LCMConfig(
        database_path=str(home / "lcm.db"), fresh_tail_count=rng.randrange(2, 5),
        leaf_chunk_tokens=rng.choice((260, 400, 650)), context_threshold=0.001,
        threshold_full_sweep_enabled=False, embeddings_enabled=False,
        temporal_rollups_enabled=False, empty_lifecycle_gc_enabled=False,
        large_output_externalization_enabled=True, large_output_externalization_threshold_chars=500,
        large_output_externalization_path=str(home / "payloads"),
    )
    count = rng.randrange(5, 13)
    rows = _turns(rng, count)
    if index % 4 == 0:
        rows[0]["content"] = [
            {"type": "text", "text": rows[0]["content"]},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "AAAB" * 270}},
        ]
    incoming = deepcopy(rows)
    for row in incoming:
        if row["role"] == "tool" and index % 3 != 0 and rng.random() < 0.8:
            row["content"] = _HERMES_PRUNED_TOOL_PLACEHOLDER
        if row["role"] != "user" and index % 3 == 1:
            row["timestamp"] += 0.5
        elif row["role"] != "user" and index % 3 == 2:
            row.pop("timestamp")
    incoming += _turns(rng, rng.randrange(1, 4), offset=count)
    if index % 8 == 0:
        # Exercise a long fresh suffix at the UID cursor cut-budget boundary.
        incoming += _turns(rng, 28, offset=count + 3)

    binding = dict(platform="telegram", conversation_id="port-a", context_length=200_000)
    engine = LCMEngine(config=settings, hermes_home=str(home))
    try:
        engine.on_session_start("S", **binding)
        engine.ingest(rows)
        snapshot = {"seed": _snapshot(engine)}
    finally:
        engine.shutdown()
    assert snapshot["seed"]["bindings"], "fixture must seed real UID evidence"

    engine = LCMEngine(config=settings, hermes_home=str(home))
    try:
        engine.on_session_start("S", **binding)
        engine.ingest(incoming)
        snapshot["cold"] = _snapshot(engine)
        returned = engine.compress(incoming, current_tokens=24_000)
        snapshot["compact"] = _snapshot(engine, returned)
        if index % 2 == 0:
            engine.on_session_end("S", returned)
            engine.on_session_start("R", old_session_id="S", boundary_reason="compression", **binding)
            snapshot["rotate"] = _snapshot(engine)
        engine.note_turn_complete()
        returned = engine.compress(returned, current_tokens=rng.choice((10, 24_000)))
        snapshot["second"] = _snapshot(engine, returned)
    finally:
        engine.shutdown()
    return snapshot


def _no_leaf_case(home, rng, exit_name, carrier, mode, patch):
    from hermes_lcm import compaction, engine as engine_module, host_uid_emit
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.dag import SummaryNode
    from hermes_lcm.engine import LCMEngine, _summary_part_text
    from hermes_lcm.reconcile import _HERMES_PRUNED_TOOL_PLACEHOLDER
    from hermes_lcm.tokens import count_messages_tokens, count_tokens
    from tests.test_issue_671_stub_first_exit import STUB, payload_of, tool_pair

    stub_first = exit_name == "stub-first"
    condense = exit_name == "budget-after-condensation"
    sweep = exit_name in {"hard-budget", "budget-after-condensation", "route-unavailable", "anchor_ids", "replay_drops"}
    settings = LCMConfig(
        database_path=str(home / "lcm.db"), fresh_tail_count=2, leaf_chunk_tokens=1000 if stub_first else 50_000,
        threshold_full_sweep_enabled=sweep, foreground_soft_seconds=60, foreground_hard_seconds=120,
        condensation_fanin=2, summary_prefix_target_tokens=400, l3_truncate_tokens=2,
        survival_fit=exit_name == "route-unavailable", embeddings_enabled=False, temporal_rollups_enabled=False,
        background_leaf_prep_enabled=False, fresh_tail_pressure_yield_enabled=False,
        large_output_externalization_enabled=stub_first, large_output_externalization_threshold_chars=1_000_000,
        large_output_active_replay_stubbing_enabled=stub_first,
        large_output_externalization_path=str(home / "payloads"),
    )
    # Turn 1 always has a tool group. Seed two durable groups from full rows, and
    # replay one covered tool result as the host's pruned placeholder.
    first, second, backlog = _turns(rng, 2), _turns(rng, 2, offset=10), _turns(rng, 6, offset=20)
    if stub_first:
        for row in backlog:
            if row["role"] == "tool":
                row["content"] = payload_of(8000, row["message_uid"])
    rows = [*first, *second, *backlog]
    patch.setattr(host_uid_emit, "_host_uid_capability", True)
    engine = LCMEngine(config=settings, hermes_home=str(home))
    try:
        engine.on_session_start("S", platform="telegram", conversation_id="port-a", context_length=200_000)
        engine.ingest(deepcopy(rows))
        ids = [row[0] for row in engine._store._conn.execute("SELECT store_id FROM messages ORDER BY store_id")]
        assert len(ids) == len(rows)
        frontier, nodes = 0, []
        for group in (ids[:len(first)], ids[len(first):len(first) + len(second)]):
            summary = f"Synthetic covered conversation through row {group[-1]}."
            if condense:
                summary += " Earlier synthetic conversation detail." * 150
            node = SummaryNode(session_id="S", summary=summary, token_count=count_tokens(summary),
                               source_ids=group, created_at=float(group[-1]))

            def publish(conn, node_id):
                engine._lifecycle.stage_compaction_publication(conn, "port-a", "S", node_id, frontier, group)

            nodes.append(engine._dag.get_node(engine._dag.add_node(node, before_commit=publish)))
            frontier = group[-1]
        engine._last_compacted_store_id = frontier
        head = {"role": "user", "content": "\n\n---\n\n".join(_summary_part_text(node) for node in reversed(nodes))}
        if carrier:
            head["content"] += "\n\n" + backlog[0]["content"]
            head["_absorbed_message_uids"] = [backlog[0]["message_uid"]]
        engine._mint_engine_uids([(head, "summary", None, "summary")])
        engine._host_uid_record_engine([head])
        covered = deepcopy([*first, *second])
        next(row for row in covered if row["role"] == "tool")["content"] = _HERMES_PRUNED_TOOL_PLACEHOLDER
        unanswered, _ = tool_pair("port-b-unanswered", "")
        unanswered.update(content="", message_uid="port-b-unanswered")
        # A committed raw prefix would make stub-first defer to the replay path.
        view = [head, *([] if stub_first else covered), *backlog[int(carrier):], unanswered]

        engine.threshold_tokens = 1 if sweep else 8_000
        tokens = 24_000
        offset = 0
        monotonic = compaction.time.monotonic
        patch.setattr(compaction.time, "monotonic", lambda: monotonic() + offset)
        summary_calls = []

        def summarize(**kwargs):
            nonlocal offset
            summary_calls.append(kwargs["depth"])
            if condense:
                offset += 95
            return "Earlier synthetic turns.\nExpand for details about: turns", 1

        patch.setattr(engine_module, "summarize_with_escalation", summarize)
        if exit_name == "hard-budget":
            prepare = engine._prepare_retained_user_anchor

            def spend_budget(*args, **kwargs):
                nonlocal offset
                result = prepare(*args, **kwargs)
                offset += 121
                return result

            patch.setattr(engine, "_prepare_retained_user_anchor", spend_budget)
        if exit_name == "route-unavailable":
            patch.setattr(engine, "_summary_route_available", lambda: False)
        if exit_name == "below-threshold-cleanup":
            tokens = count_messages_tokens(view)
            engine.threshold_tokens = 2 * tokens
            engine._compaction_request.below_threshold_cleanup_only = True
        if exit_name == "adopted-replay":
            tokens = count_messages_tokens(view)
        if stub_first:
            tokens = count_messages_tokens(view)
            engine.threshold_tokens = 14_000

        deadline_steps = []
        if exit_name in {"anchor_ids", "replay_drops"}:
            admit = engine._admit_leaf_and_adopt_replay

            def admit_with_deadline(state, leaf, passes, step_done):
                def clock(step, started):
                    now = step_done(step, started)
                    if step == exit_name:
                        deadline_steps.append(step)
                        return float("inf")
                    return now

                return admit(state, leaf, passes, clock)

            patch.setattr(engine, "_admit_leaf_and_adopt_replay", admit_with_deadline)

        trimmed = []
        if mode == "on":
            drop = engine._drop_uid_covered_live_rows

            def observe_trim(messages):
                result = drop(messages)
                trimmed.append(len(result) < len(messages))
                return result

            patch.setattr(engine, "_drop_uid_covered_live_rows", observe_trim)

        returned = engine.compress(view, current_tokens=tokens)
        seeded_ids = {node.node_id for node in nodes}
        new_nodes = [node for node in engine._dag.get_session_nodes("S") if node.node_id not in seeded_ids]
        assert all(node.source_type != "messages" for node in new_nodes), exit_name
        assert engine._last_compression_status != "error", exit_name
        assert summary_calls == ([1] if condense else []), (exit_name, summary_calls)
        if stub_first:
            assert engine._last_stub_first_exit, (carrier, mode, tokens)
            assert any(row["role"] == "tool" and row["content"].startswith(STUB) for row in returned)
        if exit_name == "below-threshold-cleanup":
            assert engine._last_compression_status == "sanitized"
        if exit_name in {"anchor_ids", "replay_drops"}:
            assert deadline_steps == [exit_name], (carrier, mode, deadline_steps)
        stop = (engine._last_threshold_full_sweep or {}).get("stop_reason")
        expected_stop = {
            "hard-budget": "time_budget_exhausted", "anchor_ids": "time_budget_exhausted",
            "replay_drops": "time_budget_exhausted", "budget-after-condensation": "time_budget_exhausted",
            "route-unavailable": "summary_route_unavailable",
        }.get(exit_name)
        if expected_stop:
            assert stop == expected_stop, (exit_name, carrier, mode, stop)
        if mode == "on" and exit_name not in {"stub-first", "below-threshold-cleanup"}:
            assert any(trimmed), (exit_name, carrier, trimmed)
        return {f"{exit_name}-{'carrier' if carrier else 'head'}": {
            **_snapshot(engine, returned), "input": _digest(view), "same_object": returned is view,
            "stop": stop, "condensations": [node.summary for node in new_nodes],
        }}
    finally:
        engine.shutdown()


def _worker(tree, home, mode, output):
    sys.path.insert(0, str(tree))
    import tests.conftest  # noqa: F401
    import hermes_lcm.engine as engine_module
    from tests.behaviour.ingest_trace_harness import install_clock
    from tests.harness import pin_char_counter
    from tests.test_host_uid_shadow import _state_db

    assert Path(engine_module.__file__).resolve().parent == tree
    logging.disable(logging.CRITICAL)
    home.mkdir(exist_ok=True)
    _state_db(home, [("S", None, "compression"), ("R", "S", None)])
    rng = random.Random(SEED)
    with pytest.MonkeyPatch.context() as patch, closing(sqlite3.connect(":memory:")) as empty:
        patch.setenv("HERMES_HOME", str(home))
        if mode == "unset":
            patch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
        else:
            patch.setenv("LCM_HOST_MESSAGE_UID", mode)
        pin_char_counter(patch)
        install_clock(patch)
        patch.setattr(engine_module, "summarize_with_escalation",
                      lambda **kwargs: ("Earlier turns.\nExpand for details about: turns", 1))
        with output.open("w") as stream:
            for index in range(ORIGINAL_CASE_COUNT):
                # Reset the single synthetic store in place between isolated cases.
                with closing(sqlite3.connect(home / "lcm.db")) as target:
                    empty.backup(target)
                snapshot = _case(home, index, rng)
                stream.write(json.dumps(snapshot, sort_keys=True, separators=(",", ":")) + "\n")
            no_leaf_rng = random.Random(NO_LEAF_SEED)
            for exit_name in NO_LEAF_EXITS:
                for carrier in (False, True):
                    with closing(sqlite3.connect(home / "lcm.db")) as target:
                        empty.backup(target)
                    with patch.context() as case_patch:
                        snapshot = _no_leaf_case(home, no_leaf_rng, exit_name, carrier, mode, case_patch)
                    stream.write(json.dumps(snapshot, sort_keys=True, separators=(",", ":")) + "\n")


def _run(tree, home, mode, output):
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "TZ": "UTC"}
    # The selected checkout supplies both product imports and test helpers.
    paths = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and Path(p).resolve() != ROOT]
    env["PYTHONPATH"] = os.pathsep.join([str(tree), *paths])
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tree), str(home), mode, str(output)],
        cwd=tree, env=env, check=True, timeout=1080,
    )
    return [json.loads(line) for line in output.read_text().splitlines()]


def _known_main_storage_difference(change, before, after):
    """#3013 (7bcaa80d3) stores the otherwise unproven stub-first caller on main."""
    cases = {(212, "stub-first-head"), (213, "stub-first-carrier")}
    if (change["case"], change["at"]) not in cases or change["fields"] != ["bindings", "rows"]:
        return False
    store_id = before["rows"][-1][0] + 1
    lineage = before["bindings"][-1][2]
    row = [store_id, "S", "assistant", _digest(""), None]
    binding = [store_id, "port-b-unanswered", lineage, "canonical", 1, "stored_new", 1_700_001_000.0, None, 0]
    return after["rows"] == [*before["rows"], row] and after["bindings"] == [*before["bindings"], binding]


def _compare(tmp_path, mode, variable, name, sha):
    explicit = os.environ.get(variable)
    ref = Path(explicit).resolve() if explicit else REFS / name
    if not ref.is_dir() and not explicit:
        pytest.skip(f"provide the pinned detached checkout via {variable}")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ref, text=True).strip()
    assert head in ((sha,) if isinstance(sha, str) else sha)
    assert subprocess.run(["git", "symbolic-ref", "-q", "HEAD"], cwd=ref).returncode == 1
    assert not subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ref, text=True)
    home = tmp_path / "sandbox"
    expected = _run(ref, home, mode, tmp_path / "reference.jsonl")
    actual = _run(ROOT, home, mode, tmp_path / "candidate.jsonl")
    assert len(expected) == len(actual) == CASE_COUNT
    differences = [
        {"case": i, "at": stage, "fields": fields}
        for i, (before, after) in enumerate(zip(expected, actual, strict=True))
        for stage in sorted(before.keys() | after.keys())
        if (fields := sorted(k for k in before.get(stage, {}).keys() | after.get(stage, {}).keys()
                             if before.get(stage, {}).get(k) != after.get(stage, {}).get(k)))
    ]
    (tmp_path / "differences.json").write_text(json.dumps(differences, indent=2) + "\n")
    unexplained = [
        change for change in differences
        if mode != "on" or not _known_main_storage_difference(
            change, expected[change["case"]].get(change["at"], {}), actual[change["case"]].get(change["at"], {}))
    ]
    assert not unexplained, f"{mode}: {len(unexplained)} unexplained checkpoints; see {tmp_path}/differences.json"


@pytest.mark.parametrize("mode", ("unset", "shadow"))
def test_mode_unset_identity(tmp_path, mode):
    _compare(tmp_path, mode, "PORTA_MAIN_REF", "portA-main", MAIN)


def test_mode_on_release_identity(tmp_path):
    _compare(tmp_path, "on", "PORTA_UID_ON_REF", "portA-release", RELEASE)


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
