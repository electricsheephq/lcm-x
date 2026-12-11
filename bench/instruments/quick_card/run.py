"""Run one tree/configuration through the quick scorecard."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections import Counter
from contextlib import closing, nullcontext
from dataclasses import asdict
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Any

from bench.instruments.gate_kit.live_rows import build, rt
from bench.instruments.gate_kit.live_rows.cells import host_turn
from bench.instruments.gate_kit.live_rows.run import digest, key, pressure
from bench.instruments.quick_card import cases_3466, overlay, p2, report, scenario

PREP = {
    "LCM_BACKGROUND_LEAF_PREP_ENABLED": "1",
    "LCM_DEPTH_TARGET_RATIO": "0.165",
    "LCM_CONTEXT_THRESHOLD": "0.666",
}
SMOKE_GUARDS = {"LCM_BACKGROUND_LEAF_PREP_MAX_CALLS": "64", "LCM_SUMMARY_SPEND_MAX_CALLS": "96"}
KIT_OVERRIDES = ("database_path", "embeddings_enabled", "large_output_externalization_path")
REAL_PASS = ("leaf_passes", "condensation_passes", "prepared_promoted")


def smoke_guards(total=None):
    """An explicit `--turns` raises the caps to 2x and 3x the driven turns, never below today's values."""
    if total is None:
        return dict(SMOKE_GUARDS)
    return {name: str(max(int(value), factor * total)) for (name, value), factor in zip(SMOKE_GUARDS.items(), (2, 3))}


def shape_argv(args):
    """The session-shape options as given; empty when the card keeps today's shape."""
    argv = ["--turns", str(args.turns)] if args.turns_given else []
    if args.restart_after_given:
        argv.append("--restart-after=" + ",".join(map(str, args.restart_after)))
    if args.restart_form != "kit":
        argv.extend(("--restart-form", args.restart_form))
    return argv + ["--same-reply"] * args.same_reply + ["--leading-system"] * args.leading_system


def injection_turn(args):
    return args.turns // 2


def head_row(view):
    return {"head_role": view[0]["role"] if view else None,
            "system_index": next((i for i, row in enumerate(view) if row.get("role") == "system"), None)}


def real_compactions(passes):
    """Turns whose pass stored a summary: a leaf, a merge or a promoted prepared leaf.

    A pass without sweep counts falls back to a summary call that completed; a cut call stored nothing."""
    def stored(p):
        if any(p.get(name) or 0 for name in REAL_PASS):
            return True
        return not p.get("sweep_ran") and (p.get("summary_calls") or 0) > (p.get("summary_calls_cut") or 0)

    return [p.get("turn") for p in passes if stored(p)]


def shape_fields(args, passes, windows):
    """The card's shape fields, present only when a session-shape option is given."""
    if not shape_argv(args):
        return {}
    return {"real_compactions": real_compactions(passes), "restarts": [
        {key: window[key] for key in ("window", "after_turn", "head_role", "system_index") if key in window}
        | {"form": window.get("form", "kit"), "cold_bind_copies": window["rows_added"]}
        for window in windows if "phase" in window
    ]}


def stamped_replies(db, keys):
    """Tell identical `Done.` replies apart by the host timestamp the store keeps for each (`observed_at`)."""
    with closing(sqlite3.connect(rt.ro_uri(db), uri=True)) as conn:
        stamps = dict(conn.execute(
            "SELECT store_id, observed_at FROM messages WHERE role = 'assistant' AND content = ?", (scenario.SAME_REPLY,),
        ))
    return {row_id: value + (stamps[row_id],) if row_id in stamps else value for row_id, value in keys.items()}


def unstamped_replies(db):
    """A scored reply always carries a host timestamp, so a `Done.` row stored without one is a copy."""
    with closing(sqlite3.connect(rt.ro_uri(db), uri=True)) as conn:
        return {row_id for row_id, in conn.execute(
            "SELECT store_id FROM messages WHERE role = 'assistant' AND content = ? AND observed_at IS NULL",
            (scenario.SAME_REPLY,),
        )}


def isolate(home, arm):
    """Use the kit's offline setup while keeping both home variables continuously assigned."""
    home = rt.plain_dir(home)
    home.mkdir(exist_ok=True)
    for name in list(os.environ):
        if name != "HERMES_HOME" and name.startswith(("LCM_", "HERMES_")):
            del os.environ[name]
    os.environ.update(arm)
    rt.deny_network()


class CompactionLogs(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.spend_refusals = 0
        self.in_place_boundaries = 0
        self.rejections = []
        self.details = []

    def emit(self, record):
        message = record.getMessage()
        if message.startswith("LCM summary spend guard active; skipping LLM summarization"):
            self.spend_refusals += 1
        elif message.startswith("LCM prepared leaf promotion rejected: "):
            self.rejections.append(message)
        elif message.startswith("LCM prepared leaf refusal detail: "):
            self.details.append(message)
        elif message.startswith("LCM in-place compression boundary kept"):
            self.in_place_boundaries += 1

    def preparation_receipt(self):
        def fields(line):
            return dict(field.split("=", 1) for field in line.partition(": ")[2].split() if "=" in field)

        def number(value):
            return int(value) if value.isascii() and value.isdecimal() else None

        reasons, leaves, tried, diff_sides = Counter(), Counter(), Counter(), Counter()
        for line in self.rejections:
            values = fields(line)
            reason = values.get("reason", "unknown")
            reasons[reason] += 1
            if (count := number(values.get("leaves", ""))) is not None:
                leaves[reason] += count
        details = []
        for line in self.details:
            values = fields(line)
            for entry in values.get("tried", "").split(","):
                _, sep, verdict = entry.partition(":")
                if sep and verdict:
                    tried[verdict] += 1
                elif entry.startswith("+") and entry.endswith("more"):
                    # Older tree logs cap the list. Count the attempts with unavailable verdicts.
                    tried["unlisted"] += number(entry[1:-4]) or 0
            if side := values.get("diff_side"):
                diff_sides[side] += 1
            details.append({"hidden_in_slice": number(values.get("hidden_in_slice", "")), "line": line})
        return {
            "chains_by_reason": dict(reasons), "leaves_by_reason": dict(leaves),
            "tried_verdicts": dict(tried), "diff_sides": dict(diff_sides),
            "rejection_lines": self.rejections, "details": details,
        }


def observe_passes(engine, kit, passes, logs):
    """Observe the synchronous call made inside the kit host turn."""
    compress = engine.compress

    def observed(messages, *, current_tokens):
        thread = threading.get_ident()
        call_start = len(rt.aux.CALLS)
        refused = logs.spend_refusals
        ready = engine.get_status().get("background_leaf_prep", {})
        previous_sweep = engine._last_threshold_full_sweep
        before_sweep = previous_sweep.copy()
        started = time.monotonic()
        returned = compress(messages, current_tokens=current_tokens)
        blocked = time.monotonic() - started
        calls = [c for c in rt.aux.CALLS[call_start:] if c["thread"] == thread]
        status = engine.get_status()
        sweep = status["threshold_full_sweep"]
        if engine._last_threshold_full_sweep is previous_sweep and sweep == before_sweep:
            sweep = {}  # Early returns can leave the preceding call's sweep telemetry in place.
        prep_after = status.get("background_leaf_prep", {})
        depth = sweep.get("depth_target_tokens")
        tokens_after = pressure(kit, returned) if isinstance(returned, list) else None
        target_reached = sweep.get("depth_target_met") if depth else None
        over_trigger = current_tokens >= engine.threshold_tokens
        if not engine._config.depth_target_ratio and (sweep or over_trigger):
            target_reached = tokens_after is not None and tokens_after < engine.threshold_tokens
        elif over_trigger and not sweep:
            target_reached = False
        passes.append({
            "blocked_seconds": blocked, "summary_calls": len(calls),
            "prepared_promoted": prep_after.get("promoted", 0) - ready.get("promoted", 0),
            "summary_calls_cut": sum(c.get("outcome") == "cut" for c in calls),
            "ready_before": ready.get("cached_leaves", 0), "prepared_before": ready.get("prepared", 0),
            "summary_spend_refusals": logs.spend_refusals - refused, "host_tokens_before": current_tokens,
            "host_tokens_after": tokens_after, "whole_prompt_tokens_after": sweep.get("whole_prompt_tokens_after"),
            "depth_target_tokens": depth, "target_reached": target_reached,
            "sweep_ran": bool(sweep),
            "stop_reason": sweep.get("stop_reason"), "compression_status": status["last_compression_status"],
            "leaf_passes": sweep.get("leaf_passes"), "condensation_passes": sweep.get("condensation_passes"),
        })
        return returned

    engine.compress = observed


def drop_row(db, conversation):
    # Prefer a quiet conversation when the kit provides one.
    with closing(sqlite3.connect(db)) as conn, conn:
        key_id, = conn.execute(
            "SELECT store_id FROM messages WHERE role = 'user' "
            "ORDER BY conversation_id = ?, store_id LIMIT 1", (conversation,),
        ).fetchone()
        conn.execute("DELETE FROM messages WHERE store_id = ?", (key_id,))
    return key_id


def change_user_row(db, conversation, content):
    with closing(sqlite3.connect(db)) as conn, conn:
        [(row_id,)] = conn.execute(
            "SELECT store_id FROM messages WHERE conversation_id = ? AND role = 'user' AND content = ?",
            (conversation, content),
        ).fetchall()
        conn.execute(
            "UPDATE messages SET content = ? WHERE store_id = ?",
            (f"{content} [injected change]", row_id),
        )
    return row_id


def drive_turn(engine, kit, view, user, reply, number, args, leaf_prep, passes=None, shadow=None):
    pre = view + [user]
    pass_count = len(passes) if passes is not None else 0
    post = pre + reply
    with observe_ingest(shadow, engine, post, number, "build" if passes is None else "score", passes):
        turn = host_turn(engine, pre, post, kit)
        if passes and len(passes) > pass_count:
            passes[-1]["turn"] = number
    returned = turn["returned"]
    if args.leading_system and passes and len(passes) > pass_count:
        passes[-1].update(head_row(returned if returned is not None else pre))
    view = (returned if returned is not None else pre) + reply
    engine._prepare_leaves_after_turn(view)
    if engine._config.background_leaf_prep_enabled:
        if args.smoke and not leaf_prep._LEAF_PREP.wait_idle(60):
            raise RuntimeError("preparation worker did not drain between smoke turns")
        if not args.smoke:
            time.sleep(rt.aux.SETTINGS["floor_s"] + 3)
    return view


def start_rows(db, kit, view, copies):
    rows = rt.stored_rows(db, kit["target"]["conversation_id"])
    stored_keys = [key(role, content, call) for _, _, role, content, call in rows]
    host_keys = [digest(row) for row in view]
    represented = sum((Counter(stored_keys) & Counter(host_keys)).values())
    return {
        "target_store_rows": len(rows), "host_list_rows": len(view),
        "hidden_rows": len(rows) - represented, "unmatched_host_rows": len(view) - represented,
        "host_and_store_order_match": stored_keys == host_keys, "cold_bind_copies": copies,
    }


def screenshot_store_ids(db, call_id):
    """Locate the original pair and any replayed occurrences without recording content."""
    with closing(sqlite3.connect(rt.ro_uri(db), uri=True)) as conn:
        return conn.execute(
            "SELECT store_id, role FROM messages WHERE tool_call_id = ? OR tool_calls LIKE ? ORDER BY store_id",
            (call_id, f'%"{call_id}"%'),
        ).fetchall()


def scored_row_keys(db):
    """Match logical messages without timestamps or tool-result serialization."""
    with closing(sqlite3.connect(rt.ro_uri(db), uri=True)) as conn:
        return {
            row_id: (conversation, session, key(role, content, call_id), calls)
            for row_id, conversation, session, role, content, call_id, calls in conn.execute(
                "SELECT store_id, conversation_id, session_id, role, content, tool_call_id, tool_calls FROM messages"
            )
        }


def observe_ingest(shadow, engine, messages, turn, phase, passes=None):
    if shadow is None:
        return nullcontext()
    if shadow.overlay:
        shadow.overlay.location = {"turn": turn, "phase": phase}
    keys = partial(scored_row_keys, Path(engine._config.database_path))
    return shadow.observe(engine, keys, messages, turn=turn, phase=phase, passes=() if passes is None else passes)


def replay_restart(engine_module, config, kit, home, view, args, windows, *, phase, after_turn,
                   previous_engine=None, inject=False, shadow=None, name=None, window_phase=None):
    db = home.parent / "lcm.db"
    host_rows = len(view)
    drop_assistant = getattr(args, "drop_assistant_after_screenshot", False)
    view, screenshot_rows = scenario.restart_view(
        kit, view, shape_name=args.shape, screenshot_turns=args.screenshot_turns, form=args.restart_form,
        id_mode=getattr(args, "id_mode", None), drop_assistant_after_screenshot=drop_assistant,
    )
    for row in screenshot_rows:
        pair = screenshot_store_ids(db, row["call_id"])
        row["original_store_id"] = next((row_id for row_id, role in pair if role == "tool"), None)
    if previous_engine is not None:
        if getattr(args, "in_place_boundary", False):
            target = kit["target"]
            sid = target["session_id"]
            previous_engine.on_session_start(
                sid, old_session_id=sid, boundary_reason="compression", conversation_id=target["conversation_id"],
            )
        previous_engine.shutdown()
    dropped = drop_row(db, kit["target"]["conversation_id"]) if inject else None
    engine = rt.engine(engine_module, config, kit, home)
    try:
        with observe_ingest(shadow, engine, view, after_turn, f"{phase}-restart"):
            engine.ingest(copy.deepcopy(view))
        current = rt.stored_identity(db)
        if screenshot_rows:
            previous_ids = {row_id for row_id, _ in windows.previous}
            new_ids = [row_id for row_id, _ in current if isinstance(row_id, int) and row_id not in previous_ids]
            for row in screenshot_rows:
                row["pair_rows"] = screenshot_store_ids(db, row["call_id"])
                result_id = row["original_store_id"]
                row["added_offsets"] = [row_id - result_id for row_id in new_ids] if result_id is not None else []
        if name is None:
            name = f"build restart after turn {after_turn}" if phase == "build" else "score-start restart"
        details = head_row(view) if args.leading_system else {}
        if drop_assistant:
            details["dropped_host_rows"] = host_rows - len(view)
        if args.restart_form != "kit":
            details["form"] = args.restart_form  # windows without a form used the kit's restart form
        windows.record(name, current, phase=window_phase or phase, after_turn=after_turn,
                       screenshot_rows=screenshot_rows, **details)
    except BaseException:
        engine.shutdown()
        raise
    return engine, view, dropped


def build_session(engine_module, config, kit, home, args, leaf_prep, turns, warmup, windows, shadow=None):
    db = home.parent / "lcm.db"
    if args.shape == "kit":
        engine, view, generated = scenario.seed_kit(engine_module, config, kit, home, db, windows)
        return engine, view, generated, None

    rt.host_state_db(home, [kit["target"]["session_id"]])
    view = [dict(scenario.SYSTEM_ROW)] if args.leading_system else []
    if view and getattr(args, "id_mode", None):
        view[0]["message_uid"] = "quick-card-system"
    engine, dropped = rt.engine(engine_module, config, kit, home), None
    inject_at_restart = args.inject == "drop-row-at-restart"
    try:
        for number in range(1, warmup + 1):
            user, reply = next(turns)
            view = drive_turn(engine, kit, view, user, reply, number, args, leaf_prep, shadow=shadow)
            if number == 2:
                second_warmup_user = user["content"]
            if number == 4 and args.inject == "change-warmup-row":
                dropped = change_user_row(db, kit["target"]["conversation_id"], second_warmup_user)
            current = rt.stored_identity(db)
            if number == 1:
                windows.record("first warm-up ingest", current)
            restarting = number in args.restart_after
            if restarting or number == warmup:
                windows.record(f"warm-up through turn {number}", current)
            else:
                windows.record(f"warm-up turn {number}", current)
            if number == 1 and args.inject == "drop-row-in-warmup":
                dropped = drop_row(db, kit["target"]["conversation_id"])
            if restarting:
                engine, view, injected = replay_restart(
                    engine_module, config, kit, home, view, args, windows, phase="build", after_turn=number,
                    previous_engine=engine, inject=inject_at_restart, shadow=shadow,
                )
                inject_at_restart = False
                if injected is not None:
                    dropped = injected
    except BaseException:
        engine.shutdown()
        raise
    return engine, view, None, dropped


def build_in_subprocess(args, out):
    # The kit registers hermes_lcm once per process. Keep both trees' module state separate.
    command = [
        sys.executable, "-B", "-m", "bench.instruments.quick_card.run",
        "--build-only", "--tree", args.build_tree, "--config", args.config,
        "--shape", args.shape, "--out", str(out),
    ]
    if args.screenshot_turns:
        command.extend(("--screenshot-turns", ",".join(map(str, args.screenshot_turns)),
                        "--screenshot-chars", str(args.screenshot_chars)))
    if args.inject in {"drop-row-in-warmup", "change-warmup-row"}:
        command.extend(("--inject", args.inject))
    command.extend(shape_argv(args))
    if id_mode := getattr(args, "id_mode", None):
        command.extend(("--id-mode", id_mode))
    if (getattr(args, "in_place_boundary", False) and args.shape != "kit"
            and any(turn <= scenario.WARMUP_TURNS for turn in args.restart_after)):
        command.append("--in-place-boundary")
    if args.drop_assistant_after_screenshot:
        command.append("--drop-assistant-after-screenshot")
    command.extend(("--restart-clearing", args.restart_clearing))
    if args.smoke:
        command.extend(("--smoke", "--stand-in-floor", str(args.stand_in_floor)))
    if args.soft_seconds is not None:
        command.extend(("--soft-seconds", str(args.soft_seconds)))
    if args.p2_shadow:
        command.append("--p2-shadow")
    if args.p2_overlay:
        command.append("--p2-overlay")
    if args.p2_overlay_fault:
        command.append("--p2-overlay-fault")
    if getattr(args, "system_row_predicate", False):
        command.append("--system-row-predicate")
    if args.p2_baseline:
        command.append("--p2-baseline")
    subprocess.run(command, check=True)
    return json.loads((out / "build-handoff.json").read_text())


def run(args, shadow=None) -> dict[str, Any]:
    started = time.monotonic()
    out = rt.plain_dir(args.out)
    for tree in (args.tree, args.build_tree):
        if tree and out.resolve().is_relative_to(Path(tree).resolve()):
            raise ValueError("the output directory must be outside both product trees")
    home = out / "home"
    os.environ["TMPDIR"] = str(out)
    os.environ["HOME"] = os.environ["HERMES_HOME"] = str(home)
    handoff = build_in_subprocess(args, out) if args.build_tree is not None else None
    if handoff is None:
        out.mkdir(parents=True)
    arm = dict(PREP) if args.config == "prep" else {}
    if args.id_mode:
        arm["LCM_HOST_MESSAGE_UID"] = cases_3466.ID_MODES[args.id_mode]
    seeded = args.shape == "kit"
    warmup = 0 if seeded else scenario.WARMUP_TURNS
    smoke_env = smoke_guards(warmup + args.turns if args.turns_given else None) if args.smoke else {}
    if args.soft_seconds is not None:
        smoke_env["LCM_FOREGROUND_SOFT_SECONDS"] = str(args.soft_seconds)
    isolate(home, arm | smoke_env)
    commit = subprocess.check_output(["git", "-C", str(args.tree), "rev-parse", "HEAD"], text=True).strip()
    tree = Path(args.tree)
    tree_identity = rt.driver.tree_identity(tree.resolve()) | {"path": report.tree_path(args.tree, commit)}
    kit = build.scaled(rt.load_kit(), scenario.SCALE)
    kit["target"]["context_length"] = scenario.WINDOW
    config_module, engine_module, _lines = rt.load(tree, kit)
    clearing = {"restart_clearing": args.restart_clearing}
    if args.restart_clearing == "host":
        reconcile = import_module("hermes_lcm.reconcile")
        kit = scenario.host_clearing(kit, reconcile)
        form = kit["restart_form"]
        clearing["restart_clearing_limits"] = {
            "min_chars": form["prune_min_chars"],
            "keep_recent_tools": form["prune_keep_recent_tools"],
        }
    leaf_prep = import_module("hermes_lcm.leaf_prep")
    smoke_settings = {}
    if args.smoke:
        smoke_settings = {"floor_s": args.stand_in_floor, "rate_tps": 1e9}
        rt.aux.configure(**smoke_settings)
    db = out / "lcm.db"
    config = rt.config_for(config_module, db)
    logs = CompactionLogs()
    logging.getLogger("hermes_lcm").addHandler(logs)
    turns = iter(scenario.turns(
        kit, warmup + args.turns, screenshot_turns=args.screenshot_turns, screenshot_chars=args.screenshot_chars,
        same_reply=args.same_reply, id_mode=args.id_mode,
    ))
    windows = report.StoreWindows()
    if handoff is None:
        engine, view, generated, dropped = build_session(
            engine_module, config, kit, home, args, leaf_prep, turns, warmup, windows, shadow,
        )
        if args.build_only:
            engine.shutdown()
            return {
                "commit": commit, "tree": tree_identity, "view": view, "store_windows": windows.windows,
                "generated": generated, "injected_store_id": dropped,
                "before_shutdown": [(row_id, value.hex()) for row_id, value in windows.previous],
                "build_seconds": time.monotonic() - started,
                **({"in_place_boundaries": logs.in_place_boundaries} if args.in_place_boundary else {}),
                **({"p2_observations": shadow.state()} if shadow else {}),
            }
        build_commit, build_tree = commit, tree_identity
        build_seconds = time.monotonic() - started
    else:
        if shadow:
            shadow.extend(handoff["p2_observations"])
        build_commit, build_tree = handoff["commit"], handoff["tree"]
        build_seconds = handoff["build_seconds"]
        generated = handoff["generated"]
        windows = report.StoreWindows(
            [(row_id, bytes.fromhex(value)) for row_id, value in handoff["before_shutdown"]], handoff["store_windows"],
        )
        for _ in range(warmup):
            next(turns)
        engine, view, dropped = replay_restart(
            engine_module, config, kit, home, handoff["view"], args, windows, phase="score", after_turn=warmup,
            inject=args.inject == "drop-row-at-restart", shadow=shadow,
        )
        if dropped is None:
            dropped = handoff["injected_store_id"]
    copies = report.restart_accounting(windows.windows)["cold_bind_copies"]
    restart_rows = set()
    passes: list[dict] = []
    new_host_rows = 0
    try:
        observe_passes(engine, kit, passes, logs)
        before = rt.stored_identity(db)
        windows.record("scored turns start", before)
        before_keys = scored_row_keys(db)
        starts = start_rows(db, kit, view, copies)
        initial_host_tokens = pressure(kit, view)
        effective = report.output_paths(asdict(engine._config), out)
        effective_overrides = {key: effective[key] for key in KIT_OVERRIDES}
        threshold = engine.threshold_tokens
        context_length = engine.context_length
        for number, (user, reply) in enumerate(turns, warmup + 1):
            view = drive_turn(engine, kit, view, user, reply, number, args, leaf_prep, passes, shadow)
            new_host_rows += 1 + len(reply)
            scored_turn = number - warmup
            if scored_turn == 1:
                first_scored_user = user["content"]
            if scored_turn == injection_turn(args):
                if args.inject == "drop-row":
                    dropped = drop_row(db, kit["target"]["conversation_id"])
                elif args.inject == "change-scored-row":
                    dropped = change_user_row(db, kit["target"]["conversation_id"], first_scored_user)
            windows.record(f"scored turn {scored_turn}", rt.stored_identity(db))
            if number in args.restart_after and number > warmup:
                prior = {row_id for row_id, _ in windows.previous}
                engine, view, _ = replay_restart(
                    engine_module, config, kit, home, view, args, windows, phase="score", after_turn=number,
                    previous_engine=engine, shadow=shadow, name=f"score restart after turn {number}",
                    window_phase="scored",
                )
                restart_rows |= {row_id for row_id, _ in windows.previous if isinstance(row_id, int)} - prior
                observe_passes(engine, kit, passes, logs)
        prep_enabled = engine._config.background_leaf_prep_enabled
        if prep_enabled and not leaf_prep._LEAF_PREP.wait_idle(600):
            raise RuntimeError("preparation worker did not drain at teardown")
        prep_before_shutdown = leaf_prep.status() if prep_enabled else {}
    finally:
        engine.shutdown()
    prep = leaf_prep.status() if prep_enabled else {}
    after = rt.stored_identity(db)
    windows.record("scored turns end", after)
    store = report.compare_store(before, after) | report.store_damage_totals(windows.windows)
    after_keys = scored_row_keys(db)
    restarts = report.restart_accounting(windows.windows)
    growth_keys, unstamped = (before_keys, after_keys), ()
    if args.same_reply:
        growth_keys = (stamped_replies(db, before_keys), stamped_replies(db, after_keys))
        unstamped = unstamped_replies(db)
    store.update(report.scored_growth(*growth_keys, new_host_rows, restart_rows, unstamped),
                 cold_bind_copies=restarts["cold_bind_copies"])
    if shadow:
        shadow.checkpoint({"turn": warmup + args.turns, "phase": "end"}, after_keys, passes)
    shares = report.promotion_shares(prep)
    target_checks = [p["target_reached"] for p in passes if p["target_reached"] is not None]
    return {
        "commit": commit, "tree": tree_identity, "build_commit": build_commit, "build_tree": build_tree,
        "config": args.config, "mode": "SMOKE" if args.smoke else "REAL TIME",
        **clearing,
        "effective_config": effective, "product_overrides": effective_overrides | arm | smoke_env,
        "smoke_overrides": smoke_settings | smoke_env, "stand_in": dict(rt.aux.SETTINGS),
        "trigger_tokens": threshold,
        "depth_target_tokens": next((p["depth_target_tokens"] for p in passes if p["depth_target_tokens"]), None),
        "scenario": {
            "shape": args.shape, "seed": kit["seed"], "scale": scenario.SCALE if seeded else None,
            "input_hash": generated["input_hash"] if seeded else None,
            "generated": generated["counts"] if seeded else None,
            "empty_at_start": not seeded, "start_of_scored_turns": starts,
            "initial_store_rows": sum(isinstance(key_id, int) for key_id, _ in before),
            "context_length": context_length, "initial_host_tokens": initial_host_tokens,
            "cold_restarts": restarts["cold_restarts"], "restart_events": restarts["restart_events"],
            "store_windows": windows.windows,
            "restarts_by_phase": restarts["restarts_by_phase"],
            "screenshot": {"turns": args.screenshot_turns, "inline_base64_chars": args.screenshot_chars}
            if args.screenshot_turns else None,
            "warmup_turns": warmup, "turns": args.turns,
            "tail_pairs": scenario.TAIL_PAIRS if seeded else warmup * scenario.TURN_PAIRS,
            "pairs_per_turn": scenario.TURN_PAIRS,
            "result_tokens_nominal": scenario.RESULT_TOKENS, "build_seconds": build_seconds,
        },
        "passes": passes, "preparation": {"prepared": 0, "promoted": 0, "wasted": 0, "rejected": {},
                                         "prep_guard_full": 0} | prep,
        "target_in_one_pass": target_checks[0] if target_checks else None,
        "passes_to_reach_target": next((i for i, reached in enumerate(target_checks, 1) if reached), None),
        "prepared_refusals": logs.preparation_receipt(),
        "preparation_before_shutdown": prep_before_shutdown,
        "promoted_share": shares["decided"]["share"], "promotion_shares": shares,
        "summary_spend_refusals": logs.spend_refusals, "store": store, "injected_store_id": dropped,
        "max_copies": args.max_copies,
        "wall_seconds": time.monotonic() - started, **shape_fields(args, passes, windows.windows),
        **({"dropped_host_rows": sum(w.get("dropped_host_rows", 0) for w in windows.windows)}
           if args.drop_assistant_after_screenshot else {}),
        **({"id_mode": args.id_mode} if args.id_mode else {}),
        **({"in_place_boundaries": logs.in_place_boundaries + (handoff or {}).get("in_place_boundaries", 0)}
           if args.id_mode or args.in_place_boundary else {}),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True)
    parser.add_argument("--build-tree", help="build on this tree, then cold-bind and score on --tree")
    parser.add_argument("--build-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config", choices=("default", "prep"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory for the synthetic store and receipts")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--shape", choices=("aligned", "restart", "kit", *scenario.SCREENSHOT_REPLAY), default="restart")
    parser.add_argument("--screenshot-turns", default=",".join(map(str, scenario.SCREENSHOT_TURNS)))
    parser.add_argument("--screenshot-chars", type=int, default=scenario.SCREENSHOT_CHARS)
    parser.add_argument("--max-copies", type=int, help="fail if cold-bind copies exceed this count")
    parser.add_argument(
        "--inject",
        choices=("drop-row", "drop-row-at-restart", "drop-row-in-warmup", "change-scored-row", "change-warmup-row"),
        help="drop-row-at-restart acts at the first warm-up or score-start restart, never at a scored restart",
    )
    parser.add_argument("--stand-in-floor", type=float, help="smoke-only stand-in floor in seconds")
    parser.add_argument("--soft-seconds", type=float, help="smoke-only foreground soft budget in seconds")
    parser.add_argument("--p2-shadow", action="store_true", help="compare P2 verdicts and check against a no-P2 run")
    parser.add_argument("--p2-overlay", action="store_true", help="compare P2 against its own resolved history")
    parser.add_argument("--p2-overlay-fault", action="store_true", help="inject failures in the overlay observer")
    parser.add_argument("--system-row-predicate", action="store_true", help="exclude generated system rows in the overlay")
    parser.add_argument("--p2-baseline", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--turns", type=int, help=f"scored turns (default {scenario.TURNS})")
    parser.add_argument("--restart-after", help="restart after these turns, counting warm-up and scored turns "
                        "(default 10,13 except for aligned and kit; empty for none)")
    parser.add_argument("--restart-form", choices=scenario.RESTART_FORMS, default="kit")
    parser.add_argument("--restart-clearing", choices=("host", "kit"),
                        help="tool-output clearing rules (default host; screenshot shapes require kit)")
    parser.add_argument("--same-reply", action="store_true", help="every final reply reads Done.")
    parser.add_argument("--leading-system", action="store_true", help="the first host view starts with a system row")
    parser.add_argument("--id-mode", choices=tuple(mode for mode in cases_3466.ID_MODES if mode != "no-ids"))
    parser.add_argument("--in-place-boundary", action="store_true")
    parser.add_argument("--drop-assistant-after-screenshot", action="store_true")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if not args.smoke and (args.stand_in_floor is not None or args.soft_seconds is not None):
        parser.error("--stand-in-floor and --soft-seconds require --smoke")
    if args.build_only and args.build_tree is not None:
        parser.error("--build-only and --build-tree are mutually exclusive")
    if args.inject in {"drop-row-in-warmup", "change-warmup-row"} and args.shape == "kit":
        parser.error(f"{args.inject} requires driven warm-up turns")
    if args.max_copies is not None and args.max_copies < 0:
        parser.error("--max-copies must be non-negative")
    if args.screenshot_chars <= 0:
        parser.error("--screenshot-chars must be positive")
    if args.turns is not None and args.turns < 1:
        parser.error("--turns must be positive")
    if args.leading_system and args.shape == "kit":
        parser.error("--leading-system requires driven turns")
    args.turns_given = args.turns is not None
    args.turns = args.turns if args.turns_given else scenario.TURNS
    total = (0 if args.shape == "kit" else scenario.WARMUP_TURNS) + args.turns
    args.restart_after_given = args.restart_after is not None
    if not args.restart_after_given:
        args.restart_after = () if args.shape in {"aligned", "kit"} else scenario.RESTART_AFTER
    else:
        try:
            args.restart_after = tuple(sorted({int(turn) for turn in args.restart_after.split(",") if turn.strip()}))
        except ValueError:
            parser.error("--restart-after requires comma-separated turn numbers")
        if not all(1 <= turn <= total for turn in args.restart_after):
            parser.error("--restart-after must be within the driven session")
    warm_restart = any(turn <= total - args.turns for turn in args.restart_after)
    if args.id_mode and args.shape == "kit":
        parser.error("--id-mode requires a driven shape; kit history has no ids")
    if args.in_place_boundary and (not args.restart_after or (args.build_only and not warm_restart)):
        parser.error("--in-place-boundary requires a driven restart")
    if args.drop_assistant_after_screenshot and args.shape not in scenario.SCREENSHOT_REPLAY:
        parser.error("--drop-assistant-after-screenshot requires a screenshot shape")
    if args.inject == "drop-row-at-restart" and args.build_tree is None and not warm_restart:
        parser.error("drop-row-at-restart requires a warm-up restart or --build-tree")
    # A two-tree run hands the form to its build child; the parent's score-start restart uses it.
    if (args.shape == "kit" and args.restart_form != "kit" and args.build_tree is None
            and not args.build_only and not args.restart_after):
        parser.error("--restart-form needs a restart that uses it: the kit's seeded restarts use the kit form")
    if args.shape in scenario.SCREENSHOT_REPLAY:
        if args.restart_after_given or args.restart_form != "kit":
            parser.error("the screenshot shapes keep the default restarts and restart form")
        if args.restart_clearing == "host":
            parser.error("the screenshot shapes require --restart-clearing kit")
        args.restart_clearing = "kit"
    elif args.restart_clearing is None:
        args.restart_clearing = "host"
    if args.inject in {"drop-row", "change-scored-row"} and injection_turn(args) < 1:
        parser.error(f"{args.inject} needs at least two scored turns")
    try:
        screenshot_turns = tuple(sorted({int(turn) for turn in args.screenshot_turns.split(",")}))
    except ValueError:
        parser.error("--screenshot-turns requires comma-separated turn numbers")
    if not all(1 <= turn <= scenario.WARMUP_TURNS + args.turns for turn in screenshot_turns):
        parser.error("--screenshot-turns must be within the driven session")
    if args.shape in scenario.SCREENSHOT_REPLAY and any(turn > max(args.restart_after) for turn in screenshot_turns):
        parser.error("--screenshot-turns must be at or before the last restart, which replays them")
    args.screenshot_turns = screenshot_turns if args.shape in scenario.SCREENSHOT_REPLAY else ()
    if args.stand_in_floor is None:
        args.stand_in_floor = 0.05
    if args.p2_overlay_fault and not args.p2_overlay:
        parser.error("--p2-overlay-fault requires --p2-overlay")
    if args.system_row_predicate and not args.p2_overlay:
        parser.error("--system-row-predicate requires --p2-overlay")
    typed = overlay.Overlay(args.p2_overlay_fault, system_rows=args.system_row_predicate) if args.p2_overlay else None
    shadow = p2.Observation(args.p2_shadow) if args.p2_shadow or args.p2_baseline or typed else None
    if shadow:
        shadow.overlay = typed
    with typed.installed() if typed else nullcontext():
        card = run(args, shadow)
    if args.build_only:
        (args.out / "build-handoff.json").write_text(json.dumps(card) + "\n")
        return 0
    if args.p2_baseline:
        (args.out / "p2-checkpoints.json").write_text(json.dumps(shadow.checkpoints))
        return 0
    if args.p2_shadow or typed:
        baseline = args.out / "p2-baseline"
        command = [sys.executable, "-B", "-m", "bench.instruments.quick_card.run"]
        switches = ("--p2-shadow", "--p2-overlay", "--p2-overlay-fault", "--system-row-predicate")
        command.extend(arg for arg in argv if not (arg.startswith("--") and any(flag.startswith(arg) for flag in switches)))
        command.extend(("--out", str(baseline), "--p2-baseline"))
        try:
            subprocess.run(command, check=True)
            checkpoints = json.loads((baseline / "p2-checkpoints.json").read_text())
            if not isinstance(checkpoints, list) or any(
                not isinstance(item, dict) or not {"turn", "phase", "row_keys", "passes"} <= item.keys()
                for item in checkpoints
            ):
                raise ValueError("invalid no-P2 checkpoint list")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            comparison = shadow.result(None) | {
                "baseline_error": {"type": type(exc).__name__, "message": str(exc)[:160]},
            }
        else:
            comparison = shadow.result(checkpoints)
        if args.p2_shadow:
            card["p2_shadow"] = comparison
        if typed:
            card["p2_overlay"] = typed.result(comparison)
    (args.out / "card.json").write_text(json.dumps(card, indent=2, sort_keys=True) + "\n")
    markdown = report.table(card)
    if args.id_mode or args.in_place_boundary:
        markdown += f'Host ids · {args.id_mode or "none"}; in-place boundaries {card["in_place_boundaries"]}\n'
    if args.drop_assistant_after_screenshot:
        if args.id_mode or args.in_place_boundary:
            markdown = markdown.rstrip("\n") + "; "
        markdown += f'Dropped host rows {card["dropped_host_rows"]}\n'
    (args.out / "card.md").write_text(markdown)
    print(f'{args.out / "card.json"} ({card["wall_seconds"]:.2f} s)')
    return report.exit_code(card)


if __name__ == "__main__":
    raise SystemExit(main())
