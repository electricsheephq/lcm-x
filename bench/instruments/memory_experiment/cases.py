"""The case file of a test whose questions come in several files, and which of its cases are left out by rule, both
settled before any reader runs. Everything written here is private; the commands print counts only."""

import contextlib
import json
import re
import unicodedata
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, private_file

from . import asof, clock, prompt, reader, stage0
from .run import CASE, KINDS, answer_ids, case_snapshot, folder

IN_PROMPT, ASKED_BEFORE = "still in the prompt", "the question's own text is stored before T"
WHERE = ("messages", "summary", "nowhere", "none")  # where the answer stands: in that order, the first that holds
PINS = ("cases_sha256", "built", "counter", "window", "answers", "reserve", "checkout_commit", "checkout_source")
LIST = {**dict.fromkeys(("cases_sha256", "built", "checkout_source"), read.keyed_hash), 
        "checkout_commit": lambda v: v is None or isinstance(v, str),
        "counter": ("exact", "estimate"), **dict.fromkeys(("window", "answers", "reserve"), int),
        "cases": [{"case": int, "id?": str, "turn": int, "kind": KINDS, "set?": ("old", "new"), "t_time?": read.number,
                   "reason?": asof.REASONS + prompt.CASE_REASONS, "out": [(IN_PROMPT, ASKED_BEFORE)],
                   "answer_in?": WHERE, "value_in_messages?": bool, "tail_left?": int, "summaries_left?": int}]}


def chain_fields(row, promises):
    """What a line in stage 0's form lacks for the chain. Its answer messages stay listed (``answer_ids``)."""
    cohort = row.get("cohort")
    if cohort not in ("fact", "superseded", "no_answer"):
        raise RehearsalError("cases: a line has neither a kind nor a cohort with a question")
    stage0.form(row, {**stage0.COMMON, **stage0.FORMS[cohort], "question": str}, "of a joined file")
    if cohort == "no_answer":
        return {"kind": "no answer", "expected": "", "holds": None}
    ids = row["new" if cohort == "superseded" else "sources"]
    if not ids:
        raise RehearsalError("cases: a line names no answer message")
    found = {"expected": row["answer"], "holds": max(ids)}
    if cohort == "superseded":
        return {**found, "kind": "changed fact", "stale": row["stale_answer"]}
    return {**found, "kind": "promise" if row["id"] in promises else "old fact"}


def joined(files, promises=()):
    """The lines of ``files`` ((set, path) pairs) as one list of cases, and the counts. A line keeps every field it
    came with; added are the fields the chain needs, its set and its file's checksum."""
    promises, cases, counts, turns, seen = set(promises), [], [], {}, set()
    for label, path in files:
        data = Path(path).read_bytes()
        digest = sha256(data).hexdigest()
        if label not in ("old", "new") or any(entry["sha256"] == digest for entry in counts):
            raise RehearsalError("cases: a file is named twice, or neither old nor new")
        mine = []
        for text in data.decode("utf-8").split("\n"):
            if not text.strip():
                continue
            try:
                row = json.loads(text, object_pairs_hook=stage0.unique)
            except ValueError:
                raise RehearsalError("cases: a line is not JSON") from None
            if not isinstance(row, dict) or "set" in row or "source_sha256" in row:
                raise RehearsalError("cases: a line is no case, or is joined already")
            case = {**({} if "kind" in row else chain_fields(row, promises)), **row, "set": label, "source_sha256": digest}
            read.validate(case, CASE, "cases")
            if not (case.get("question") or "").strip():
                raise RehearsalError("cases: a line has no question")
            if (case["kind"] == "no answer") == bool(case["expected"].strip()):
                raise RehearsalError("cases: a line's expected answer does not fit its kind")
            if "id" in case and case["id"] in seen:
                raise RehearsalError("cases: two lines have the same id")
            seen.add(case.get("id"))
            mine.append(case)
        if not mine:
            raise RehearsalError("cases: a file holds no case")
        for turn in {case["turn"] for case in mine} if label == "new" else ():
            if turns.setdefault(turn, digest) != digest:
                raise RehearsalError("cases: two new files share a moment")
        counts.append({"set": label, "cases": len(mine), "moments": len({case["turn"] for case in mine}), "sha256": digest})
        cases += mine
    if missing := promises - {case.get("id") for case in cases if case["kind"] == "promise"}:
        raise RehearsalError(f"cases: {len(missing)} of the promises are no fact of these files")
    return cases, {"files": counts, "cases": len(cases), "kinds": {
        label: dict(sorted(Counter(case["kind"] for case in cases if case["set"] == label).items()))
        for label in ("new", "old") if any(entry["set"] == label for entry in counts)}}


def join(files, out, promises=None):
    asof.refuse_output(out)
    named = [line.strip() for line in Path(promises).read_text(encoding="utf-8").split("\n") if line.strip()] \
        if promises else ()
    cases, counts = joined(files, named)
    data = "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
    with private_file(out) as stream:
        stream.write(data)
    return {**counts, "sha256": sha256(data.encode("utf-8")).hexdigest()}


def plain(text):
    """Form, case and spacing set aside: what is compared as "the exact words"."""
    return " ".join(unicodedata.normalize("NFC", str(text or "")).casefold().split())


ESCAPES = re.compile(r'(?:\\u[0-9a-fA-F]{4})+|\\["\\/bfnrt]')
# The fields of the product's answers that hold stored words, whole or cut short with the answer; its ids, ranks, times
# and hints, and the query it repeats, are none.
STORED = re.compile(r'"(?:content|content_preview|snippet|summary|text|arguments)"\s*:\s*"((?:[^"\\]|\\.)*)', re.DOTALL)
CUT = reader.CUT.split("{")[0]  # where the harness's own note begins, at the end of an answer it cut


def unescaped(text):
    return ESCAPES.sub(lambda found: json.loads(f'"{found[0]}"'), text)


def strings(value):
    """Every text inside a JSON value; a text that is JSON itself (a call's arguments) is opened too. One that JSON was cut
    out of, or that quotes some, is given a second time without its escapes, as deep as they go."""
    if isinstance(value, str):
        yield value
        if value.lstrip()[:1] in ("{", "["):
            with contextlib.suppress(ValueError, RecursionError):
                value = json.loads(value)
        while isinstance(value, str) and (opened := unescaped(value)) != value:
            yield (value := opened)
    if isinstance(value, (dict, list)):
        for inner in value.values() if isinstance(value, dict) else value:
            yield from strings(inner)


def quoted(answer):
    """The stored words in an answer of the product's tools, a stored call's arguments among them, opened, without the marks
    around a word that matched."""
    for text in STORED.findall(str(answer or "").split(CUT)[0]):
        yield from strings(re.sub(">>>|<<<", "", unescaped(text)))


def stored_texts(moment):
    """Every text of the store as of T that a tool can bring up: messages, calls, summaries, saved results."""
    for content, calls in moment.conn.execute("SELECT content, tool_calls FROM messages"):
        yield from strings(content)
        yield from strings(calls)
    for text, in moment.conn.execute("SELECT summary FROM summary_nodes"):
        yield text
    saved = moment.home / asof.PAYLOADS
    for path in sorted(saved.iterdir()) if saved.is_dir() else ():
        yield from strings(path.read_text(encoding="utf-8", errors="replace"))


def visible(moment, tail, room):
    """The messages an assistant without search would see: the prompt's own newest ones, and before them, newest
    first, as many as fit ``room`` tokens, whether a summary covers them or not; the one that crosses the edge
    counts, and so does any that lies between those of the prompt. Returns {store id: (its text, its line and every text inside it)}."""
    sessions, tail, seen = moment.chain(), set(tail), {}
    first = min(tail, default=None)
    for row in moment.conn.execute(
            "SELECT store_id, role, content, tool_calls, tool_name, tool_call_id FROM messages WHERE session_id IN "
            f"({', '.join('?' * len(sessions))}) ORDER BY store_id DESC", sessions):
        text = prompt.line(row[1:])
        if first is None or row[0] < first:
            if room <= 0:
                break
            room -= prompt.count(text + "\n\n")
        seen[row[0]] = plain(row[2]), [plain(text), *(plain(inner) for part in row[2:4] for inner in strings(part))]
    return seen


NUMBER = r"\d{1,18}(?:[.:]\d{1,18})*"


def ranged(found):
    """A range, given apart: its numbers rise ("40-1" is an id), or both are times ("22:00-06:00")."""
    first, last = found.groups()
    low, high = ([int(part) for part in re.split("[.:]", number)] for number in (first, last))
    return f"{first} - {last}" if low < high or ":" in first and ":" in last else found[0]


# Where a number stands joined to its neighbours and is one of its own all the same; each is given apart, in this order.
JOINED = ((re.compile(r"(\d{4}-\d\d-\d\d)t(?=\d\d:)"), r"\1 "),  # a date before its time
          (re.compile(r"(?<![\w.:])(\d{1,2}:\d\d):00(?![\w:])"), r"\1"),  # a time with its full minute
          (re.compile(rf"(?<![\w.,:/-])({NUMBER})-({NUMBER})(?!\w|[.,:/-]\d)"), ranged),  # three are a date
          (re.compile(r"(?<![\w.,:/-])(?!\d{1,3}(?:,\d{3})+(?![\w,]))\d+(?:,\d+){2,}(?!\w|[.,:/-]\d)"),  # a list, no grouped number
           lambda found: found[0].replace(",", ", ")))


def names(value, text):
    """``value`` stands in ``text`` as words of its own; a number inside another number, an amount, a time or a date ("40"
    in 40.5, 1,040, 40 000, 12:40) does not, one in a list, a range or a full time ("10,40,50", "40-50") does."""
    if value[:1].isdigit() or value[-1:].isdigit():
        apart = text
        for pattern, given in JOINED:
            apart = pattern.sub(given, apart)
        text = f"{text}\n{apart}"
    before, after = (r"(?<!\d[.,:/-])" if value[:1].isdigit() else "", r"(?![.,:/-]\d| \d{3}(?!\d))" if value[-1:].isdigit() else "")
    return bool(value) and re.search(rf"(?<!\w){before}{re.escape(value)}(?!\w){after}", text) is not None


def judged(moment, case, found, room):
    """Where the answer of ``case`` stands in what a reader without tools could see."""
    ids = answer_ids(case)
    if case["kind"] == "no answer" or not ids:
        return {"out": [], "answer_in": "none", "value_in_messages": False}
    seen = visible(moment, found.tail, room)
    contents, lines = {text for text, _ in seen.values()}, [line for _, given in seen.values() for line in given]

    def held(store_id):
        if store_id in seen:
            return True
        row = moment.conn.execute("SELECT content FROM messages WHERE store_id = ?", (store_id,)).fetchone()
        words = plain(row[0]) if row else ""
        # A copy: the same whole text, or one of five words or more inside another message (a shorter one, "yes, at
        # nine", would be found inside messages that say something else).
        return bool(words) and (words in contents or len(words.split()) >= 5 and any(words in line for line in lines))
    values = [plain(value) for value in (case["expected"], *case.get("answer_alt", []))]
    value = any(names(v, line) for v in values for line in lines)
    if any(held(store_id) for store_id in ids):
        return {"out": [IN_PROMPT], "answer_in": "messages", "value_in_messages": value}
    summaries = plain(prompt.summaries(moment, found.nodes, prompt.BASE))
    return {"out": [], "answer_in": "summary" if any(names(v, summaries) for v in values) else "nowhere",
            "value_in_messages": value}


def left_out(built, cases_path, out, *, window=prompt.WINDOW, answers=prompt.ANSWERS, reserve=prompt.RESERVE):
    """The list of the cases left out by rule, made with the prompt builder, the token counter and the rooms of the
    readers' runs, which the check before the judging compares."""
    from . import chain

    asof.refuse_output(out)
    built = Path(built).resolve()
    cases, cases_sha = case_snapshot(cases_path)
    stage1, hashes, built_sha = chain.checked_moments(built, cases_sha)
    entries = []
    with chain.fixed_counter() as counter:
        for i, case in enumerate(cases):
            entry = {"case": i, "turn": case["turn"], "kind": case["kind"], "out": [],
                     **{key: case[key] for key in ("id", "set") if key in case}}
            if "reason" in stage1["cases"][i]:
                entry["reason"] = stage1["cases"][i]["reason"]
            entries.append(entry)
        for turn in hashes:
            with ExitStack() as stack:
                moment = prompt.Moment.from_folder(folder(built, turn))
                with clock.at(moment.t_time):
                    stack.enter_context(moment)
                    tools = chain.tool_lists(moment)
                    members = [entry for entry in entries if entry["turn"] == turn and "reason" not in entry]
                    asked = {}
                    for entry in members:
                        case, entry["t_time"] = cases[entry["case"]], moment.t_time
                        try:
                            found = prompt.evidence(moment, case, tools, window=window, answers=answers, reserve=reserve)
                        except prompt.Refused as refused:  # the runs leave it out themselves, for the same reason
                            entry["reason"] = refused.reason
                            continue
                        entry.update(judged(moment, case, found, answers + reserve), tail_left=found.left["tail"],
                                     summaries_left=found.left["summaries"])
                        asked[entry["case"]] = plain(case["question"])
                    for text in map(plain, stored_texts(moment)) if asked else ():
                        for i in [i for i, question in asked.items() if question in text]:
                            entries[i]["out"].append(ASKED_BEFORE)
                            del asked[i]
    record = {"cases_sha256": cases_sha, "built": built_sha, "counter": counter, "window": window, "answers": answers,
              "reserve": reserve, "checkout_commit": chain.checkout_commit(),
              "checkout_source": chain.checkout_source(), "cases": entries}
    read.validate(record, LIST, "left-out list")
    with private_file(out) as stream:
        json.dump(record, stream, indent=1, sort_keys=True)
    return counts_of(record)


def counts_of(record):
    """The list in counts, for the screen: by set, and how the counted new cases lie in the moments, in their order."""
    found = {}
    for label in sorted({entry.get("set", "unnamed") for entry in record["cases"]}):
        mine = [entry for entry in record["cases"] if entry.get("set", "unnamed") == label]
        found[label] = {"cases": len(mine), "refused": sum("reason" in entry for entry in mine),
                        **{reason: sum(reason in entry["out"] for entry in mine) for reason in (IN_PROMPT, ASKED_BEFORE)},
                        "answer in": dict(Counter(entry["answer_in"] for entry in mine if "answer_in" in entry)),
                        "answer's value in another message": sum(
                            entry.get("value_in_messages", False) and IN_PROMPT not in entry["out"] for entry in mine),
                        "counted, by moment": [n for _, n in sorted(Counter(
                            entry["t_time"] for entry in mine if "reason" not in entry and not entry["out"]).items())]}
    return found
