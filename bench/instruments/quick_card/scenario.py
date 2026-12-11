"""Synthetic host turns and the live-rows kit’s seeded comparison shape."""

from __future__ import annotations

import copy
import random

from bench.instruments.gate_kit.live_rows import build, rt, shape

SCALE = 0.06
WINDOW = 250_000
TURNS = 22
WARMUP_TURNS = 13
RESTART_AFTER = (10, 13)
TAIL_PAIRS = 78
TURN_PAIRS = 6
RESULT_TOKENS = 1_500
SCREENSHOT_TURNS = RESTART_AFTER
SCREENSHOT_CAPTION = "Quick card synthetic browser screenshot." + " pear" * 30
SCREENSHOT_CHARS = 14_000
RESTART_FORMS = ("kit", "unchanged", "stamped-cleared")
SAME_REPLY = "Done."
SYSTEM_ROW = {"role": "system", "content": "Quick card system prompt. " + "Answer from the tools you are given. " * 21}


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


def screenshot_call(turn):
    return f"quick-card-turn-{turn}-0"


def screenshot_parts(chars):
    return [
        {"type": "text", "text": SCREENSHOT_CAPTION},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + ("QUJD" * ((chars + 3) // 4))[:chars]}},
    ]


def screenshot_reply(reply, chars):
    call, result = reply[:2]
    call["tool_calls"][0]["function"]["name"] = "browser_snapshot"
    result.update(tool_name="browser_snapshot", content=screenshot_parts(chars))


SCREENSHOT_REPLAY = {
    "screenshot-restart": "durable text",
    "screenshot-restart-parts": "original parts",
}


def host_clearing(kit, reconcile):
    """Apply the loaded product tree's salvage limits to every quick-card restart."""
    return kit | {"restart_form": (kit.get("restart_form") or {}) | {
        "prune_min_chars": reconcile._HERMES_PRUNE_MIN_CHARS,
        "prune_keep_recent_tools": reconcile._HERMES_SALVAGE_KEEP_RECENT_TOOLS,
    }}


def restart_view(kit, view, *, shape_name, screenshot_turns=(), form="kit", id_mode=None,
                 drop_assistant_after_screenshot=False):
    if form == "unchanged":
        reloaded = copy.deepcopy(view)
    elif form == "stamped-cleared":
        kept = kit | {"restart_form": (kit.get("restart_form") or {}) | {"unstamp_roles": []}}
        reloaded = shape.restart_view(kept, view)
    else:
        reloaded = shape.restart_view(kit, view)
    screenshot_ids = {screenshot_call(turn): turn for turn in screenshot_turns}
    forms = []
    for row in reloaded:
        call_id = row.get("tool_call_id")
        if call_id not in screenshot_ids:
            continue
        if row["content"] == shape.PRUNED_PLACEHOLDER:
            replay = "cleared placeholder"
        else:
            replay = SCREENSHOT_REPLAY[shape_name]
            if replay == "durable text":
                # Hermes's _durable_content projects each image to this marker.
                row["content"] = f"{SCREENSHOT_CAPTION}\n[screenshot]"
                if id_mode and id_mode.endswith("-fresh") and not row["message_uid"].endswith("-text"):
                    row["message_uid"] += "-text"
        forms.append({"turn": screenshot_ids[call_id], "call_id": call_id, "form": replay})
    if screenshot_turns == SCREENSHOT_TURNS and not any(
        item["form"] == SCREENSHOT_REPLAY[shape_name] for item in forms
    ):
        raise SystemExit(f"{shape_name}: restart replayed no uncleared screenshot with default turns {SCREENSHOT_TURNS}")
    if drop_assistant_after_screenshot:
        replayed = {item["call_id"] for item in forms if item["form"] != "cleared placeholder"}
        kept, pending = [], False
        for row in reloaded:
            if pending and row["role"] == "assistant" and not row.get("tool_calls"):
                pending = False
                continue
            pending = pending or row.get("tool_call_id") in replayed
            kept.append(row)
        reloaded = kept
    return reloaded, forms


def turns(kit, count, *, screenshot_turns=(), screenshot_chars=SCREENSHOT_CHARS, same_reply=False, id_mode=None):
    rng = random.Random(kit["seed"] + 2_000)
    for number in range(1, count + 1):
        stamp = kit["start_epoch"] + 200_000 + 30 * number
        user = {"role": "user", "content": f"Quick card question {number}", "timestamp": stamp}
        text = SAME_REPLY if same_reply else f"Quick card reply {number}"
        reply = {"role": "assistant", "content": text, "timestamp": stamp + 29}
        pairs = small_pairs(rng, f"turn-{number}", TURN_PAIRS, stamp + 1)
        if number in screenshot_turns:
            screenshot_reply(pairs, screenshot_chars)
        if id_mode:
            for index, row in enumerate([user, *pairs, reply]):
                row["message_uid"] = f"quick-card-{number}-{index}"
        yield user, [*pairs, reply]


def seed_kit(engine_module, config, kit, home, db, windows):
    """Preserve the kit’s hidden seed rows and original cold-bind sequence."""
    generated = shape.build(kit)
    for index, rows in enumerate(generated["others"]):
        build.ingest_history(engine_module, config, kit, home, rows, f"other{index}-s", f"other{index}-conv")
        windows.record(f"kit history ingest {index + 1}", rt.stored_identity(db))
    target = kit["target"]
    history = generated["target_history"]
    stamp = kit["start_epoch"] + 100_000
    tail = small_pairs(random.Random(kit["seed"]), "tail", TAIL_PAIRS, stamp)
    build.ingest_history(engine_module, config, kit, home, history, target["session_id"], target["conversation_id"])
    windows.record("kit target history ingest", rt.stored_identity(db))
    restarts, bound = target["cold_restarts"], target["bound_restarts"]
    view = generated["restart_list"]
    # Like the kit build, only the last two starts can resolve the host session lineage.
    for number in range(restarts):
        if bound and number == restarts - bound:
            rt.host_state_db(home, [target["session_id"]])
        cold = rt.engine(engine_module, config, kit, home)
        try:
            cold.ingest(copy.deepcopy(view))
        finally:
            cold.shutdown()
        windows.record(f"build restart {number + 1}", rt.stored_identity(db), phase="build")
    engine = rt.engine(engine_module, config, kit, home)
    try:
        engine.ingest(copy.deepcopy(view))
        windows.record(f"build restart {restarts + 1}", rt.stored_identity(db), phase="build")
        view = view + tail
        engine.ingest(copy.deepcopy(view))
        windows.record("kit tail ingest", rt.stored_identity(db))
    except BaseException:
        engine.shutdown()
        raise
    return engine, view, {"input_hash": generated["input_hash"], "counts": generated["counts"]}
