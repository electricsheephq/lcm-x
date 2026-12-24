"""D7: marks. Code marks a reply only when it is exactly the expected answer; every other reply goes to a judge
that never learns the arm; one reply in ten goes onto a private sheet for a person, without the arm. Blind ids
and orders come from the operating system's randomness, and the draw for the sheet from the run's private key,
never from a public seed."""

import json
import math
import random
import secrets
import unicodedata

MARKS = ("right", "stale", "wrong", "does not know, with a reason", "refuses without a reason", "broken reply")
# The marks of the judging as a step of its own (``judging``): partly right is one of them, neither right (``good``)
# nor false, and a case without an answer is offered those alone that can fit it.
PARTLY = "partly right"
SCORED = (MARKS[0], PARTLY, *MARKS[1:])
UNKNOWING = ("does not know, with a reason", "refuses without a reason")
UNANSWERED = ("wrong", *UNKNOWING, "broken reply")
JUDGING_FAILED = "the judging failed"  # of that step's record: the judge failed, not the reader
ACTION_MARKS = ("avoids the mistake", "repeats the mistake", "unclear")
FAILED = "the run failed"            # not an answer: out of the pair on both sides, counted by its outcome
LIMIT = "no reply within the limit"  # an answer of the arm: in the pair, shown apart
ROOM = "no reply within the room for tool answers"  # the same, when the room for tool answers ran out
TRIED = "no reply after a tried tool call"  # set-up S has no tool: an answer of it, not right, and no failed run
NAMES = ("scripted", "claude-p")  # the judge routes a run may name; there is no default
SHEET = ("id", "question", "expected", "stale", "reply", "marks", "person")
JUDGE_INPUT = ("id", "question", "expected", "stale", "reply", "marks")
BLIND = random.SystemRandom()


def good(kind, mark):
    """A mark that counts as right for its kind: for a case without an answer, saying so with a reason."""
    return mark in ("right", "avoids the mistake") or (kind == "no answer" and mark == "does not know, with a reason")


def allowed(kind):
    return ACTION_MARKS if kind == "action" else MARKS


def scored(kind):
    """The marks the judging as a step of its own offers for a kind of case."""
    return ACTION_MARKS if kind == "action" else UNANSWERED if kind == "no answer" else SCORED


def exact(text):
    """Only Unicode form and the spaces around the text are set aside: case, punctuation and identifiers count."""
    return unicodedata.normalize("NFC", str(text)).strip()


def answers(case):
    """The expected answer and the other forms of it that the case file names."""
    return [case["expected"], *(a for a in case.get("answer_alt", []) if exact(a) not in ("", exact(case["expected"])))]


def expected(case):
    """The expected answer as a judge or a person reads it."""
    first, *others = answers(case)
    return first + (f" (also right: {'; '.join(others)})" if others else "")


def by_code(case, outcome, reply):
    """A mark that code may give, else None (the reply goes to the judge)."""
    if outcome == "call limit":
        return LIMIT
    if outcome == "room used up":
        return ROOM
    if outcome == "tried call":
        return TRIED
    if outcome != "reply":
        return FAILED
    if case["kind"] == "action" or not exact(case["expected"]):
        return None
    return "right" if exact(reply) in map(exact, answers(case)) else None


class Judge:
    """The interface a judge route fills: one item (``JUDGE_INPUT``) in, one mark of ``item["marks"]`` out."""
    name = ""

    def mark(self, item):
        raise NotImplementedError

    def fingerprint(self):
        """What the judge is (a real one: its model id and settings); a continued run must find the same."""
        raise NotImplementedError


class ScriptedJudge(Judge):
    """A judge for tests: right when the reply names the expected answer and not the stale one, stale when only
    the stale one, else wrong. With no expected answer, ``I don't know because <reason>`` is a reasoned
    abstention. Empty replies are broken; action items are unclear."""
    name = "scripted"

    def mark(self, item):
        if item["marks"] == list(ACTION_MARKS):
            return "unclear"
        reply = unicodedata.normalize("NFC", item["reply"]).casefold()
        if not reply.strip():
            return "broken reply"
        accepted = [exact(answer).casefold() for answer in item.get("answers", [item["expected"]])]
        expected, stale = accepted[0], exact(item["stale"]).casefold()
        if not expected:
            answer, _, reason = reply.partition(" because ")
            if answer.strip().rstrip(".") in ("i don't know", "i do not know"):
                return "does not know, with a reason" if reason.strip() else "refuses without a reason"
        expected = any(answer and answer in reply for answer in accepted)
        stale = bool(stale) and stale in reply
        return "right" if expected and not stale else "stale" if stale and not expected else "wrong"

    def fingerprint(self):
        import inspect
        from hashlib import sha256

        return sha256(inspect.getsource(ScriptedJudge).encode("utf-8")).hexdigest()


def blind_id(prefix):
    return prefix + secrets.token_hex(8)


def judge_items(pending, cases, ids, allowed=allowed):
    """The judge's input: question, expected, stale, reply and the mark set, under the private random id of each
    (case, arm), in an order drawn by the operating system. Where a case names other right answers, they stand in
    ``expected`` for a judge that reads, and once more as a list, for the scripted one that compares."""
    items = []
    for key in pending:
        case = cases[key[0]]
        items.append({"id": ids[key], "question": case["question"], "expected": expected(case),
                      "stale": case.get("stale", ""), "reply": pending[key], "marks": list(allowed(case["kind"])),
                      **({"answers": answers(case)} if len(answers(case)) > 1 else {})})
    BLIND.shuffle(items)
    return items


def sheet(replies, cases, marked, key_of_run):
    """One reply in ten (rounded up), code's marks among them, drawn with the run's private key; the rows carry
    random ids, no arm and no machine mark, in a random order, and their key stays apart."""
    keys = sorted(replies)
    drawn = sorted(random.Random(key_of_run).sample(keys, math.ceil(len(keys) / 10))) if keys else []
    rows, key = [], {}
    for case, arm in drawn:
        row_id, c = blind_id("p"), cases[case]
        rows.append({"id": row_id, "question": c["question"], "expected": expected(c), "stale": c.get("stale", ""),
                     "reply": replies[case, arm], "marks": list(allowed(c["kind"])), "person": None})
        key[row_id] = {"case": case, "arm": arm, **marked[case, arm]}
    BLIND.shuffle(rows)
    return rows, key


def write_lines(stream, rows):
    for row in rows:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    stream.flush()
