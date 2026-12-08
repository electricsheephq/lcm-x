"""Synthetic host turns and the live-rows kit’s seeded comparison shape."""

from __future__ import annotations

import copy
import random

from bench.instruments.gate_kit.live_rows import build, rt, shape
from bench.instruments.quick_card.report import compare_store

SCALE = 0.06
WINDOW = 250_000
TURNS = 22
WARMUP_TURNS = 13
RESTART_AFTER = (10, 13)
TAIL_PAIRS = 78
TURN_PAIRS = 6
RESULT_TOKENS = 1_500
SCREENSHOT_TURN = 3
SCREENSHOT_CALL = f"quick-card-turn-{SCREENSHOT_TURN}-0"
SCREENSHOT_CAPTION = "Quick card synthetic browser screenshot." + " pear" * 30
SCREENSHOT_CHARS = 14_000


def small_pairs(rng, prefix, count, stamp):
    rows = []
    for index in range(count):
        tag = f"quick-card-{prefix}-{index}"
        rows.extend((
            {"role": "assistant", "content": "", "timestamp": stamp + 2 * index, "tool_calls": [
                {"id": tag, "type": "function", "function": {"name": "read", "arguments": "{}"}},
            ]},
            {"role": "tool", "content": shape.text(rng, RESULT_TOKENS, tag), "tool_call_id": tag,
             "tool_name": "read", "timestamp": stamp + 2 * index + 1},
        ))
    return rows


def screenshot_parts():
    return [
        {"type": "text", "text": SCREENSHOT_CAPTION},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "QUJD" * (SCREENSHOT_CHARS // 4)}},
    ]


def screenshot_reply(reply):
    call, result = reply[:2]
    call["tool_calls"][0]["function"]["name"] = "browser_snapshot"
    result.update(tool_name="browser_snapshot", content=screenshot_parts())


SCREENSHOT_REPLAY = {
    "screenshot-restart": "durable caption and [screenshot]",
    "screenshot-restart-parts": "original text and image parts",
}


def restart_view(kit, view, *, shape_name):
    reloaded = shape.restart_view(kit, view)
    for row in reloaded:
        if row.get("tool_call_id") == SCREENSHOT_CALL:
            if shape_name == "screenshot-restart":
                # Hermes's _durable_content projects each image to this marker.
                row["content"] = f"{SCREENSHOT_CAPTION}\n[screenshot]"
            elif shape_name == "screenshot-restart-parts":
                row["content"] = screenshot_parts()
    return reloaded


def turns(kit, count, *, screenshot=False):
    rng = random.Random(kit["seed"] + 2_000)
    for number in range(1, count + 1):
        stamp = kit["start_epoch"] + 200_000 + 30 * number
        user = {"role": "user", "content": f"Quick card question {number}", "timestamp": stamp}
        reply = {"role": "assistant", "content": f"Quick card reply {number}", "timestamp": stamp + 29}
        pairs = small_pairs(rng, f"turn-{number}", TURN_PAIRS, stamp + 1)
        if screenshot and number == SCREENSHOT_TURN:
            screenshot_reply(pairs)
        yield user, [*pairs, reply]


def seed_kit(engine_module, config, kit, home, db):
    """Preserve the kit’s hidden seed rows and original cold-bind sequence."""
    generated = shape.build(kit)
    for index, rows in enumerate(generated["others"]):
        build.ingest_history(engine_module, config, kit, home, rows, f"other{index}-s", f"other{index}-conv")
    target = kit["target"]
    history = generated["target_history"]
    stamp = kit["start_epoch"] + 100_000
    tail = small_pairs(random.Random(kit["seed"]), "tail", TAIL_PAIRS, stamp)
    build.ingest_history(engine_module, config, kit, home, history, target["session_id"], target["conversation_id"])
    events = []
    restarts, bound = target["cold_restarts"], target["bound_restarts"]
    view = generated["restart_list"]
    # Like the kit build, only the last two starts can resolve the host session lineage.
    for number in range(restarts):
        if bound and number == restarts - bound:
            rt.host_state_db(home, [target["session_id"]])
        before = rt.stored_identity(db)
        cold = rt.engine(engine_module, config, kit, home)
        try:
            cold.ingest(copy.deepcopy(view))
        finally:
            cold.shutdown()
        events.append({"phase": "build", **compare_store(before, rt.stored_identity(db))})
    before = rt.stored_identity(db)
    engine = rt.engine(engine_module, config, kit, home)
    try:
        engine.ingest(copy.deepcopy(view))
        events.append({"phase": "build", **compare_store(before, rt.stored_identity(db))})
        view = view + tail
        engine.ingest(copy.deepcopy(view))
    except BaseException:
        engine.shutdown()
        raise
    return engine, view, events, {"input_hash": generated["input_hash"], "counts": generated["counts"]}
