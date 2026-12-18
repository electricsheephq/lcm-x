"""D7: marks. Code marks a reply only when it is exactly the expected answer; every other reply goes to a judge
that never learns the arm; one reply in ten goes onto a private sheet for a person, without the arm. Blind ids
and orders come from the operating system's randomness, never from a public seed."""

import json
import math
import random
import secrets
import unicodedata

MARKS = ("right", "stale", "wrong", "does not know, with a reason", "refuses without a reason", "broken reply")
ACTION_MARKS = ("avoids the mistake", "repeats the mistake", "unclear")
FAILED = "the run failed"            # not an answer: out of the pair on both sides, counted by its outcome
LIMIT = "no reply within the limit"  # an answer of the arm: in the pair, shown apart
SEED = 20261218  # draws which replies go onto the person's sheet; never ids or orders
NAMES = ("scripted",)  # the judge routes a run may name
SHEET = ("id", "question", "expected", "stale", "reply", "marks", "person")
JUDGE_INPUT = ("id", "question", "expected", "stale", "reply", "marks")
BLIND = random.SystemRandom()


def good(kind, mark):
    """A mark that counts as right for its kind: for a case without an answer, saying so with a reason."""
    return mark in ("right", "avoids the mistake") or (kind == "no answer" and mark == "does not know, with a reason")


def allowed(kind):
    return ACTION_MARKS if kind == "action" else MARKS


def exact(text):
    """Only Unicode form and the spaces around the text are set aside: case, punctuation and identifiers count."""
    return unicodedata.normalize("NFC", str(text)).strip()


def by_code(case, outcome, reply):
    """A mark that code may give, else None (the reply goes to the judge)."""
    if outcome == "call limit":
        return LIMIT
    if outcome != "reply":
        return FAILED
    if case["kind"] == "action" or not exact(case["expected"]):
        return None
    return "right" if exact(reply) == exact(case["expected"]) else None


class Judge:
    """The interface a judge route fills: one item (``JUDGE_INPUT``) in, one mark of ``item["marks"]`` out."""
    name = ""

    def mark(self, item):
        raise NotImplementedError


class ScriptedJudge(Judge):
    """A judge for tests: right when the reply names the expected answer and not the stale one, stale when only
    the stale one, else wrong. Action items are unclear."""
    name = "scripted"

    def mark(self, item):
        if item["marks"] == list(ACTION_MARKS):
            return "unclear"
        reply = item["reply"].casefold()
        expected = item["expected"].casefold() in reply
        stale = bool(item["stale"]) and item["stale"].casefold() in reply
        return "right" if expected and not stale else "stale" if stale and not expected else "wrong"


def blind_id(prefix):
    return prefix + secrets.token_hex(8)


def judge_items(pending, cases, ids):
    """The judge's input: question, expected, stale, reply and the mark set, under the private random id of each
    (case, arm), in an order drawn by the operating system."""
    items = []
    for key in pending:
        case = cases[key[0]]
        items.append({"id": ids[key], "question": case["question"], "expected": case["expected"],
                      "stale": case.get("stale", ""), "reply": pending[key], "marks": list(allowed(case["kind"]))})
    BLIND.shuffle(items)
    return items


def sheet(replies, cases, marked, seed=SEED):
    """One reply in ten (rounded up), code's marks among them, drawn with a fixed seed; the rows carry random ids,
    no arm and no machine mark, in a random order, and their key stays apart."""
    keys = sorted(replies)
    drawn = sorted(random.Random(seed).sample(keys, math.ceil(len(keys) / 10))) if keys else []
    rows, key = [], {}
    for case, arm in drawn:
        row_id, c = blind_id("p"), cases[case]
        rows.append({"id": row_id, "question": c["question"], "expected": c["expected"], "stale": c.get("stale", ""),
                     "reply": replies[case, arm], "marks": list(allowed(c["kind"])), "person": None})
        key[row_id] = {"case": case, "arm": arm, **marked[case, arm]}
    BLIND.shuffle(rows)
    return rows, key


def write_lines(stream, rows):
    for row in rows:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    stream.flush()
