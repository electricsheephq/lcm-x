"""D7: marks. Code marks a reply only when it is the expected answer and nothing else; every other reply goes to a
judge that never learns the arm; one reply in ten goes onto a private sheet for a person, without the arm."""

import json
import math
import random
import re
import unicodedata

MARKS = ("right", "stale", "wrong", "does not know, with a reason", "refuses without a reason", "broken reply",
         "run failed")
ACTION_MARKS = ("avoids the mistake", "repeats the mistake", "unclear")
GOOD = {"right", "avoids the mistake"}
SEED = 20261218
SHEET = ("id", "question", "expected", "stale", "reply", "marks", "person")
JUDGE_INPUT = ("id", "question", "expected", "stale", "reply", "marks")
# "Nothing else of weight", narrowly: once case, spaces, quotes around it and one closing full stop, comma, colon,
# semicolon or exclamation mark are set aside, the reply IS the expected answer. Anything more goes to the judge.
QUOTES = "\"'“”‘’`*_"


def normal(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = " ".join(text.split()).strip(QUOTES + " ")
    return re.sub(r"[.!,;:]$", "", text).strip(QUOTES + " ")


def allowed(kind):
    return ACTION_MARKS if kind == "action" else MARKS


def by_code(case, outcome, reply):
    """A mark that code may give, else None (the reply goes to the judge)."""
    if outcome != "reply":
        return "run failed"
    if case["kind"] == "action" or not normal(case["expected"]):
        return None
    return "right" if normal(reply) == normal(case["expected"]) else None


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
        reply = normal(item["reply"])
        expected, stale = normal(item["expected"]) in reply, bool(item["stale"]) and normal(item["stale"]) in reply
        return "right" if expected and not stale else "stale" if stale and not expected else "wrong"


def judge_items(pending, cases, seed=SEED):
    """The judge's input: question, expected, stale, reply and the mark set, under an opaque id, in an order drawn
    with a fixed seed. The key from id to (case, arm) stays apart."""
    rng = random.Random(seed)
    keys = sorted(pending)
    ids = [f"j{n:06d}" for n in rng.sample(range(10 ** 6), len(keys))]
    items, key = [], {}
    for item_id, (case, arm) in zip(ids, keys):
        c = cases[case]
        items.append({"id": item_id, "question": c["question"], "expected": c["expected"], "stale": c.get("stale", ""),
                      "reply": pending[case, arm], "marks": list(allowed(c["kind"]))})
        key[item_id] = [case, arm]
    rng.shuffle(items)
    return items, key


def sheet(replies, cases, marked, seed=SEED):
    """One reply in ten (rounded up), code's marks among them, drawn with a fixed seed; the rows carry no arm and
    no machine mark, and their key stays apart."""
    rng = random.Random(seed + 1)
    keys = sorted(replies)
    drawn = sorted(rng.sample(keys, math.ceil(len(keys) / 10))) if keys else []
    ids = [f"p{n:06d}" for n in rng.sample(range(10 ** 6), len(drawn))]
    rows, key = [], {}
    for row_id, (case, arm) in zip(ids, drawn):
        c = cases[case]
        rows.append({"id": row_id, "question": c["question"], "expected": c["expected"], "stale": c.get("stale", ""),
                     "reply": replies[case, arm], "marks": list(allowed(c["kind"])), "person": None})
        key[row_id] = {"case": case, "arm": arm, **marked[case, arm]}
    rng.shuffle(rows)
    return rows, key


def write_lines(stream, rows):
    for row in rows:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
