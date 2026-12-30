"""Drive the synthetic #3255 history through repeated cold restarts."""

import argparse
import json
import logging
import os
import sqlite3
import subprocess
import threading
from contextlib import closing, contextmanager
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from bench.instruments.gate_kit.live_rows import rt
from bench.instruments.quick_card import reach
from bench.instruments.quick_card.run import CompactionLogs, isolate

SESSION, CONVERSATION = "S", "conv"
SUMMARY = "Earlier turns.\nExpand for details about: turns"
CONFIGS = {"prep": {"background_leaf_prep_enabled": True}, "default": {},
           "default-no-prep": {"background_leaf_prep_enabled": False}}


def _row(role, uid, size=0, **fields):
    return {"role": role, "message_uid": uid, "content": uid + " apple" * size, **fields}


def _body(count, prefix=""):
    return [
        _row(role, f"{prefix}{letter}{index}", 25)
        for index in range(1, count + 1)
        for role, letter in (("user", "u"), ("assistant", "a"))
    ]


def _fill(prefix):
    return [
        _row("user" if i % 2 == 0 else "assistant", f"{prefix}{'v' if i % 2 == 0 else 'w'}{i}", 25)
        for i in range(10)
    ]


HEAD = [_row("user", "u0", 60), _row("assistant", "a0", 20)]
TAIL = [_row("user", "tq", 20), _row("assistant", "ta", 20)]


def cycle_views(view, cycle, variant):
    """Keep retained IDs and give only the newly appended rows this cycle's IDs."""
    prefix = "" if cycle == 1 else f"cycle{cycle}-"
    body = _body(8, prefix)
    call_id, uid = f"call-{cycle}", f"r{cycle}"
    call = _row("assistant", f"c{cycle}", tool_calls=[
        {"id": call_id, "type": "function", "function": {"name": "read", "arguments": "{}"}},
    ])
    result = _row("tool", uid, 40, tool_call_id=call_id)
    replay = dict(result, content=f"{uid} rewritten by host" + " pear" * 10) if variant == "S" else result
    tail = TAIL if cycle == 1 else [_row(row["role"], prefix + row["message_uid"], 20) for row in TAIL]
    return [*view, call, result, *body], [*view, call, replay, body[0], *body[2:], *tail]


@contextmanager
def _session(engine_module, config_module, home, arm):
    db = home / "lcm.db"
    with closing(sqlite3.connect(home / "state.db")) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, parent_session_id TEXT, "
                     "end_reason TEXT, source TEXT, model_config TEXT)")
        conn.execute("INSERT OR REPLACE INTO sessions (id) VALUES (?)", (SESSION,))
    config = config_module.LCMConfig(
        database_path=str(db), background_leaf_prep_max_calls=64, fresh_tail_count=2,
        # This card reads which rows each single summary covers; a prepared merge would hide that.
        background_merge_prep_enabled=False, depth_target_ratio=0.0,
        leaf_chunk_tokens=300, dynamic_leaf_chunk_enabled=False, context_threshold=0.75,
        threshold_full_sweep_enabled=True, embeddings_enabled=False, large_output_externalization_enabled=True,
        large_output_active_replay_stubbing_enabled=False, temporal_rollups_enabled=False,
        l3_truncate_tokens=2, incremental_max_depth=0, **CONFIGS[arm],
    )
    engine = engine_module.LCMEngine(config=config)
    try:
        engine.on_session_start(SESSION, platform="telegram", context_length=8_000, conversation_id=CONVERSATION)
        engine._hermes_home = engine._store._hermes_home = str(home)
        yield engine
    finally:
        engine.shutdown()


def _seed_boundary(engine, logs):
    with patch.object(engine, "_continue_in_place_compression_boundary",
                      wraps=engine._continue_in_place_compression_boundary) as handler:
        before = logs.in_place_boundaries
        engine.on_session_start(SESSION, old_session_id=SESSION, boundary_reason="compression",
                                conversation_id=engine._conversation_id)
        if handler.call_count != 1 or logs.in_place_boundaries != before + 1:
            raise RuntimeError("the in-place compression boundary did not keep the session bound")


def _count_tokens(tokens, text):
    if not text:
        return 0
    return tokens._fallback_token_estimate(text) if isinstance(text, str) else len(text) // 4 + 1


def _turn(engine, view, leaf_prep, calls, logs):
    pressure = engine.threshold_tokens + 1
    engine.last_prompt_tokens = pressure
    engine._prepare_leaves_after_turn(view)
    if not leaf_prep._LEAF_PREP.wait_idle(10):
        raise RuntimeError("preparation worker did not drain before compaction")
    state = engine._lifecycle.get_by_conversation(engine._conversation_id)
    ready = leaf_prep.ready_chain(engine._store.db_path, state.conversation_id, state.current_frontier_store_id)
    promoted = leaf_prep.status()["promoted"]
    call_start, log_start = len(calls), len(logs.refusal_lines)
    sweep = engine._last_threshold_full_sweep
    sql = "SELECT MAX(node_id) FROM summary_nodes"
    before = engine._dag._conn.execute(sql).fetchone()
    returned = engine.compress(view, current_tokens=pressure)
    stored = engine._dag._conn.execute(sql).fetchone() != before
    summary_calls = calls[call_start:].count("MainThread")
    ran_pass = stored or engine._last_threshold_full_sweep is not sweep or summary_calls > 0
    return returned if isinstance(returned, list) else view, ran_pass, stored, {
        "summary_calls": summary_calls,
        "prepared_promoted": leaf_prep.status()["promoted"] - promoted,
        "ready_before": len(ready),
        "refusal_lines": logs.refusal_lines[log_start:],
    }


def run(args, out):
    home = out / "home"
    out.mkdir(parents=True)
    os.environ["TMPDIR"] = str(out)
    os.environ["HOME"] = os.environ["HERMES_HOME"] = str(home)
    isolate(home, {"LCM_HOST_MESSAGE_UID": args.id_mode, "LCM_IDENTITY_ANCHOR": "true"})
    commit = subprocess.check_output(["git", "-C", str(args.tree), "rev-parse", "HEAD"], text=True).strip()
    config_module, engine_module, _ = rt.load(args.tree, rt.load_kit())
    leaf_prep = import_module("hermes_lcm.leaf_prep")
    tokens = import_module("hermes_lcm.tokens")
    import_module("hermes_lcm.survival_fit")._host_estimate = lambda messages: None
    tokens.count_tokens = lambda value: _count_tokens(tokens, value)
    calls = []

    def summarize(prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        calls.append(threading.current_thread().name)
        return SUMMARY

    import_module("hermes_lcm.escalation")._invoke_summary_llm = summarize
    leaf_prep._LEAF_PREP = leaf_prep._LeafPrep()
    prefix = import_module("hermes_lcm.summary_prefix")
    logs = CompactionLogs()
    logging.getLogger("hermes_lcm").addHandler(logs)

    def window(engine, host, cycle, turn):
        return {"cycle": cycle, "turn": turn,
                **reach.measure(engine._store.db_path, CONVERSATION, host, prefix.verify_summary_prefix,
                                load_coverage=getattr(prefix, "load_legacy_coverage_line", None))}

    view, passes, real, windows = HEAD, [], [], []
    for cycle in range(1, args.cycles + 1):
        first, view = cycle_views(view, cycle, args.variant)
        with _session(engine_module, config_module, home, args.config) as engine:
            engine.ingest(first)
            if cycle == 1:
                engine.ingest([*first, TAIL[0]])
            _seed_boundary(engine, logs)
        with _session(engine_module, config_module, home, args.config) as engine:
            for index in range(3):
                turn = (cycle - 1) * 3 + index + 1
                engine.ingest(view)
                if index == 0:
                    windows.append(window(engine, view, cycle, 0))
                view, ran_pass, stored, sample = _turn(engine, view, leaf_prep, calls, logs)
                if ran_pass:
                    passes.append({"cycle": cycle, "turn": turn, **sample})
                if stored:
                    real.append(turn)
                windows.append(window(engine, view, cycle, turn))
                fill_prefix = f"h{index}" if cycle == 1 else f"cycle{cycle}-h{index}"
                view = [*view, *_fill(fill_prefix)]
    return {
        "config": args.config, "variant": args.variant, "id_mode": args.id_mode, "cycles": args.cycles,
        "commit": commit, "passes": passes, "real_compactions": real, "preparation": leaf_prep.status(),
        "prepared_refusals": logs.preparation_receipt(),
        "store_windows": windows,
        "reach_summary": reach.summarize(windows),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=("S", "P"))
    parser.add_argument("--config", required=True, choices=CONFIGS)
    parser.add_argument("--id-mode", required=True, choices=("shadow", "on"))
    parser.add_argument("--cycles", required=True, type=int)
    args = parser.parse_args(argv)
    out = rt.plain_dir(args.out)
    if out.resolve().is_relative_to(args.tree.resolve()):
        parser.error("--out must be outside --tree")
    if out.exists():
        parser.error("--out must be new")
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    card = run(args, out)
    (out / "history.json").write_text(json.dumps(card, indent=2) + "\n")


if __name__ == "__main__":
    main()
