"""Synthetic, scripted occurrence truth for the #3466 cold-delivery probes."""

import base64
from dataclasses import dataclass

LARGE, SMALL = 10_500, 18
TEXT = "Synthetic browser screenshot"
PROJECTION = TEXT + "\n[screenshot]"
CHANGED = "A different page state\n[screenshot]"
CALL = "screenshot-call"
STAMP = 1_700_000_000
NEW = None
INVARIANT = (
    ("main-large", LARGE, False, False, PROJECTION),
    ("main-small", SMALL, False, False, PROJECTION),
    ("hist", LARGE, True, False, PROJECTION),
    ("pos", LARGE, False, False, CHANGED),
    ("dmain", LARGE, False, True, PROJECTION),
    ("dpos", LARGE, False, True, CHANGED),
    ("smain", LARGE, False, True, PROJECTION),
    ("shist", LARGE, True, True, PROJECTION),
)
ID_MODES = {"no-ids": "off", **{f"{mode}-{form}": mode for mode in ("shadow", "on") for form in ("keep", "fresh")}}


@dataclass(frozen=True)
class Case:
    name: str
    size: int | None
    first: list
    cold: list
    script: list
    committed: int | None = None  # The first delivery's surviving prefix, if cut by a crash.


def parts(size, byte=b"x"):
    encoded = base64.b64encode(byte * size).decode("ascii")
    return [{"type": "text", "text": TEXT}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}]


def turn(content, call=CALL, stamp=None, user="Inspect the page"):
    prompt = {"role": "user", "content": user}
    if stamp is not None:
        prompt["timestamp"] = stamp
    tool = "browser_snapshot"
    return [
        prompt,
        {"role": "assistant", "content": "", "tool_calls": [{"id": call, "function": {"name": tool, "arguments": "{}"}}]},
        {"role": "tool", "content": content, "tool_call_id": call, "tool_name": tool},
        {"role": "assistant", "content": "Page inspected."},
    ]


def cases():
    for stamped in (False, True):
        for name, size, history, distinct, projection in INVARIANT:
            old, new = (CALL + "-1", CALL + "-2") if distinct else (CALL, CALL)
            replay = turn(PROJECTION, old, STAMP) if history else []
            yield Case(name + ("-stamped" if stamped else ""), size, turn(parts(size), old, STAMP),
                       replay + turn(projection, new, STAMP + 1 if stamped else None),
                       list(range(len(replay))) + [NEW] * 4)
    first = turn(parts(LARGE), stamp=STAMP)
    for name, byte in (("live-same", b"x"), ("live-different", b"y")):
        yield Case(name, LARGE, first, turn(parts(LARGE, byte)), [NEW] * 4)
    yield Case("retry-result", LARGE, first, turn(parts(LARGE, b"y"), stamp=STAMP)[:3], [0, 1, NEW])
    twin = {"role": "assistant", "content": "Done."}
    yield Case("twins", None, [first[0], twin], [turn("", stamp=STAMP + 1, user="Try again")[0], twin], [NEW, NEW])
    system = {"role": "system", "content": "Original system instructions."}
    yield Case("changed-system", LARGE, [system] + first, [system | {"content": "Revised system instructions."}]
               + turn(PROJECTION, stamp=STAMP), [NEW, 1, 2, 3, 4])
    yield Case("distinct-user", LARGE, first, turn(PROJECTION, user="Inspect another page"), [NEW] * 4)
    for name, committed in (("crash-before-result", 2), ("crash-after-result", 3)):
        yield Case(name, LARGE, first, first, list(range(4)), committed)


def deliveries(case, mode):
    if mode == "no-ids":
        return case.first, case.cold
    first = [row | {"message_uid": f"first-{i}"} for i, row in enumerate(case.first)]
    cold = []
    for i, (row, source) in enumerate(zip(case.cold, case.script, strict=True)):
        text_form = source is not NEW and isinstance(case.first[source]["content"], list) and row == (
            case.first[source] | {"content": PROJECTION}
        )
        uid = f"cold-{i}" if source is NEW or (text_form and mode.endswith("-fresh")) else f"first-{source}"
        cold.append(row | {"message_uid": uid})
    return first, cold
