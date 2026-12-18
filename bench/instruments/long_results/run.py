"""Inventory and grade long tool results on a closed, offline store copy."""

import argparse
import fcntl
import json
import logging
import os
import re
import sqlite3
import stat
import sys
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from os.path import commonprefix
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from unicodedata import normalize

from bench.instruments.exact_rerun_rehearsal.read import keyed_hash, load_public, number, validate
from bench.instruments.exact_rerun_rehearsal.run import isolated_home
from bench.instruments.exact_rerun_rehearsal.safety import (
    COPY, RehearsalError, SocketGuard, backup, private_file, refuse_live, source_digest, source_store,
)

from . import read

RULE = Path(__file__).with_name("RULE.md")
HOUR = 3600
ANSWERS = "private-answers.jsonl"
PRIOR_PASSAGE = "That passage already appears earlier in this session. Mark what the result adds."
FULLWIDTH_ASCII = {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}
# Han and kana can begin or end a match without a space between words.
CJK = r"\u3005\u303b\u3041-\u309f\u30a1-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af"
NON_CJK_WORD = rf"[^\W{CJK}]"


def size_or_unknown(value):
    return value is None or (type(value) is int and value >= 0)


SIZES = {"id": int, "chars": size_or_unknown, "bytes": size_or_unknown}


def emit(directory, name, data, schema):
    validate(data, schema, name)
    # Check can replace a provisional reading after the private marks are finished.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as handle:
        json.dump(data, handle, ensure_ascii=False)
        handle.write("\n")
    os.replace(handle.name, directory / name)


def draw_schema(records):
    return {"store": keyed_hash, "seed": int, "selected": [int],
            "rows": [{**SIZES, "reason": records.REASONS}]}


def load_draw(directory, records):
    draw = load_public(directory / "draw.json", draw_schema(records))
    ids = draw["selected"]
    rows = {row["id"]: row for row in draw["rows"]}
    if (set(ids) != {key for key, row in rows.items() if row["reason"] == "selected"}
            or len(ids) != len(set(ids)) or len(rows) != len(draw["rows"])
            or len(ids) > records.DRAW_SIZE or draw["seed"] != records.SEED):
        raise RehearsalError("invalid draw")
    return [rows[key] for key in ids]


def inventory(source, directory, out, records):
    if (out / "inventory.json").resolve() == source.resolve():
        raise RehearsalError("inventory output is the source store")
    start = time.monotonic()
    with source_store(source) as (conn, _):
        conn.row_factory = sqlite3.Row
        rows, totals, opened, uncovered = records.scan(conn, directory)
    forms = [{"form": form, "file": status, "structured": structured, "count": n}
             for (form, status, structured), n in sorted(totals.items())]
    schema = {**SIZES, "form": records.FORMS, "file": records.STATUSES, "structured": bool}
    data = {"rows": rows, "counts": forms, "opened": opened, "long_uncovered": uncovered,
            "seconds": time.monotonic() - start}
    emit(out, "inventory.json", data, {"rows": [schema],
         "counts": [{"form": records.FORMS, "file": records.STATUSES, "structured": bool, "count": int}],
         "opened": int, "long_uncovered": int, "seconds": number})
    return (f"{len(rows)} tool results, {opened} opened by exact reference, "
            f"{uncovered} long results without a summary, {data['seconds']:.3f} s")


def draw(source, directory, out, records):
    if (out / "draw.json").exists():
        raise RehearsalError("draw already exists; choose an empty run directory")
    with source_store(source) as (conn, file):
        conn.row_factory = sqlite3.Row
        digest = source_digest(file)
        rows, _, _, _ = records.scan(conn, directory, draw=True)
    selected = records.sample(rows)
    for row in rows:
        del row["session"]
    with TemporaryDirectory(dir=out) as stage:
        stage = Path(stage)
        staged_copy = stage / COPY
        backup(source, staged_copy, digest)
        emit(stage, "draw.json", {"store": digest, "seed": records.SEED, "selected": selected, "rows": rows},
             draw_schema(records))
        try:
            os.link(staged_copy, out / COPY)
        except FileExistsError:
            raise RehearsalError("private backup already exists; choose an empty run directory") from None
        try:
            os.link(stage / "draw.json", out / "draw.json")
        except BaseException:
            (out / COPY).unlink()
            raise
    return f"{len(selected)} selected from {len(rows)} tool results"


def display_text(text):
    return "".join(c if c.isprintable() or c in "\n\t" else " " if c.isspace() else ascii(c)[1:-1]
                   for c in text.replace("\r\n", "\n"))


def normalized(text):
    return " ".join(normalize("NFC", display_text(text).translate(FULLWIDTH_ASCII).casefold()).split())


def whole_words(passage):
    left = rf"(?<!{NON_CJK_WORD})" if re.match(NON_CJK_WORD, passage[0]) else ""
    right = rf"(?!{NON_CJK_WORD})" if re.match(NON_CJK_WORD, passage[-1]) else ""
    words = r"\s+".join(map(re.escape, passage.split(" ")))
    # A passage can recur at overlapping word positions.
    return re.compile(f"(?={left}({words}){right})")


def argument_texts(value):
    if isinstance(value, dict):
        yield from value
        for item in value.values():
            yield from argument_texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from argument_texts(item)
    elif value is not None:
        yield value if isinstance(value, str) else json.dumps(value)


def call_arguments(function):
    arguments = function.get("arguments") if isinstance(function, dict) else None
    while isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, RecursionError):
            break
    return argument_texts(arguments)


def passage_problem(full, answer, function=None, request=None):
    if len(" ".join(normalize("NFC", answer).split())) < 8 or len(answer) > 200:
        return "Passage must be present in 8–200 characters. Try a longer passage or shorten it.", False
    pattern = whole_words(normalized(answer))
    count = sum(1 for _ in pattern.finditer(normalized(full)))
    if not count:
        return "Passage must be present as whole words in the result. Check the wording.", False
    if count > 3:
        return f"The result has {count} matches. Try a longer passage or :unknown.", True
    if any(pattern.search(normalized(text)) for text in call_arguments(function)):
        return "That passage already appears in the call arguments. Mark what the result adds.", False
    if request and pattern.search(normalized(request)):
        return "That passage already appears in the request. Mark what the result adds.", False
    return "", False


def valid_passage(full, answer):
    return not passage_problem(full, answer)[0]


def replay_answers(file, out, notify):
    log = []
    for line in file:
        try:
            row = json.loads(line.decode("utf-8"))
        except (ValueError, RecursionError):
            if line.endswith(b"\n"):
                raise RehearsalError("malformed private answer record") from None
            offset = file.tell() - len(line)
            # Keep the original bytes, including any cut-off UTF-8 sequence,
            # in an exclusive private file before shortening the log.
            with NamedTemporaryFile(dir=out, prefix=ANSWERS + ".", suffix=".fragment", delete=False) as saved:
                saved.write(line)
                saved.flush()
                os.fsync(saved.fileno())
            file.truncate(offset)
            os.fsync(file.fileno())
            message = "Recovered marks; incomplete final record saved beside the private answers."
            if notify is None:
                print(message, file=sys.stderr)
            else:
                notify(message)
            break
        log.append(row)
        if not line.endswith(b"\n"):
            file.write(b"\n")
            file.flush()
            os.fsync(file.fileno())
            break
    return log


@contextmanager
def answer_log(out, notify=None):
    path = out / ANSWERS
    if not path.exists():
        private_file(path).close()
    descriptor = os.open(path, os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "a+b") as file:
        mode = os.fstat(file.fileno()).st_mode
        if not stat.S_ISREG(mode) or stat.S_IMODE(mode) != 0o600:
            raise RehearsalError("private answers must be a regular mode-600 file")
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file.seek(0)
        yield file, replay_answers(file, out, notify)


def append(file, row):
    file.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    file.flush()
    os.fsync(file.fileno())


class Terminal:
    def __init__(self, source, destination):
        self.source, self.destination = source, destination

    def show(self, text):
        print(display_text(text), file=self.destination, flush=True)

    def ask(self, prompt):
        self.show(prompt)
        line = self.source.readline()
        return line.rstrip("\r\n") if line else None


def private_terminal(stack, source, destination):
    if source.isatty() and destination.isatty() and os.ttyname(source.fileno()) == os.ttyname(destination.fileno()):
        return Terminal(source, destination)
    try:
        return Terminal(stack.enter_context(open("/dev/tty")), stack.enter_context(open("/dev/tty", "w")))
    except OSError:
        raise RehearsalError("this command requires a terminal") from None


def search(lines, needle, show):
    text = "\n".join(map(normalized, lines))
    words = r"\s+".join(map(re.escape, normalized(needle).split(" ")))
    pattern = re.compile(f"(?={words})")
    matches, total = [], 0
    for total, match in enumerate(pattern.finditer(text), 1):
        if total <= 20:
            matches.append(match.start())
    show(f"{total} matching places" + ("; showing first 20" if total > 20 else ""))
    for offset in matches:
        line = text.count("\n", 0, offset) + 1
        show(f"Line {line}: {text[max(0, offset - 120):offset + 200]}")


def mark(full, terminal, *, function=None, request=None, can_correct=False, was_known=None):
    lines = full.replace("\r\n", "\n").split("\n")
    terminal.show("\n".join(line[-320:] for line in lines[-6:]))
    draft, repeated = "", False
    while True:
        correction = ", :correct" if can_correct else ""
        answer = terminal.ask("Decisive passage (8–200 chars, end with an empty line), "
                              f":find WORD, :all, :append, :no-fact, :unknown{correction}, or :stop")
        if answer in (None, ":stop"):
            return None
        if not answer.strip() and not draft:
            continue
        if answer == ":correct" and can_correct:
            return {"correct": True}
        if answer == ":no-fact":
            return {"answer": "no fact"}
        if answer == ":unknown":
            return {"answer": "unknown", "repeated": True} if repeated else {"answer": "unknown"}
        if answer == ":all":
            terminal.show(full)
        elif answer == ":append" and not draft:
            terminal.show("No draft yet. Type a passage before using :append.")
        elif answer.startswith(":find ") and answer[6:].strip():
            search(lines, answer[6:].strip(), terminal.show)
        else:
            if answer in {":find", ":correct"}:
                continue
            if answer.strip():
                answer = draft if answer == ":append" else answer[:201]
                while True:
                    line = terminal.ask("Next line (empty line ends the passage)")
                    if line in (None, ":stop"):
                        return None
                    if not line:
                        break
                    answer = (answer + "\n" + line)[:201]
                draft = answer
            problem, repeated = passage_problem(full, draft, function, request)
            if not problem and was_known and was_known(whole_words(normalized(draft))):
                problem = PRIOR_PASSAGE
            if problem:
                terminal.show(problem)
                terminal.show(f"Draft passage\n{draft}\nType a replacement or :append to add lines.")
                continue
            terminal.show(f"Confirm passage\n{draft}")
            confirmation = terminal.ask("Keep this passage? [y/N], or :stop")
            if confirmation in (None, ":stop"):
                return None
            if confirmation.strip().lower() in {"y", "yes"}:
                return {"answer": "fact", "passage": draft}
            terminal.show(f"Draft passage\n{draft}\nType a replacement, :append to add lines, or Enter to confirm again.")


def progress(log, entries):
    answers = []
    for row in log:
        if "answer" not in row:
            continue
        if row.get("correction"):
            if not answers or row["id"] != answers[-1]["id"]:
                raise RehearsalError("private correction does not match the last marked case")
            answers[-1] = {**row, "seconds": answers[-1].get("seconds", 0)}
        else:
            index = len(answers)
            if index >= len(entries) or row["id"] != entries[index]["id"]:
                raise RehearsalError("private answers do not match the draw")
            answers.append(row)
    spent = sum(row.get("seconds", 0) for row in log)
    return answers, spent


def view(cases, entries, out, terminal, clock=time.monotonic):
    with answer_log(out, terminal.show) as (file, log):
        done, spent = progress(log, entries)
        correcting = False
        findings_exist = (out / "findings.json").exists()
        while True:
            index = len(done) if correcting else len(done) + 1
            if not correcting and (index > len(entries) or spent >= HOUR):
                if not done:
                    break
                choice = terminal.ask(":correct for the last marked case, or :stop")
                if choice in (None, ":stop"):
                    break
                correcting = choice == ":correct"
                continue
            entry = entries[index - 1]
            started = clock()
            row, _, function, request, full = cases.case(entry)
            terminal.show(f"Case {index}/{len(entries)} — {entry['chars']} chars, {entry['bytes']} bytes; used {spent:.1f} s")
            terminal.show(f"Request\n{request or '(no stored request)'}")
            terminal.show(f"Call\n{json.dumps(function, ensure_ascii=False)}\nResult tail")
            if correcting:
                last = done[-1]
                terminal.show(f"Current mark: {last.get('passage', last['answer'])}")
            answer = None

            def was_known(pattern):
                return cases.prior_facts([(row["session_id"], entry["id"], pattern)], normalized, call_arguments)

            try:
                answer = mark(full, terminal, function=function, request=request,
                              can_correct=bool(done) and not correcting, was_known=was_known)
            finally:
                elapsed = max(0, clock() - started)
                record = {"id": entry["id"], "seconds": elapsed}
                if answer and "answer" in answer:
                    if findings_exist:
                        emit(out, "findings.json", {"rule": read.RULE_HASH, "seconds": spent, "cases": []},
                             read.FINDINGS)
                        findings_exist = False
                    record.update(answer)
                    if correcting:
                        record["correction"] = True
                append(file, record)
                spent += elapsed
            if answer is None:
                break
            if answer.get("correct"):
                correcting = True
                continue
            if correcting:
                done[-1] = {**record, "seconds": done[-1].get("seconds", 0)}
                correcting = False
            else:
                done.append(record)
            if not record.get("correction") and index <= 5:
                mean = sum(row.get("seconds", 0) for row in done) / index
                terminal.show(f"Case {index} took {elapsed:.1f} s; forecast {mean * len(entries):.1f} s for {len(entries)} cases")
        terminal.show(f"{len(done)}/{len(entries)} marked; used {spent:.1f} s" + ("; hour reached" if spent >= HOUR else ""))


def grades(full, passage):
    from hermes_lcm.extraction import sanitize_pre_compaction_content
    from hermes_lcm.summary_input_clip import externalized_preview

    text = sanitize_pre_compaction_content(full)
    splits = ((len(text), 0) if len(text) <= 900 else (600, 300),
              (200, 700), (400, 1600), (450, 450), (800, 3200), (12_000, 0))
    excerpts = (externalized_preview(text), f"\n[preview: {text[:200]} … {text[-700:]}]",
                f"\n[preview: {text[:400]} … {text[-1600:]}]")
    estimates = {arm: (len(excerpt) + 3) // 4 for arm, excerpt in zip(("A", "E", "L"), excerpts)}
    source = normalized(text)
    backward = source[::-1]
    matches = [match.span(1) for match in whole_words(passage).finditer(source)]
    kept = {}
    for arm, (head, tail) in zip(read.EXCERPTS, splits):
        # Align the kept spans with the normalized source. A cut can change
        # Unicode composition or trim spaces, so count only the shared edges.
        head_end = len(commonprefix((source, normalized(text[:head]))))
        tail_start = len(source) - len(commonprefix((backward, normalized(text[-tail:])[::-1]))) if tail else len(source)
        kept[arm] = any(end <= head_end or start >= tail_start for start, end in matches)
    return kept, estimates


def match_contexts(text, pattern):
    shown = re.sub(r"\s+", lambda gap: "\n" if "\n" in gap[0] else " ", normalize("NFC", display_text(text)).strip())
    folded_text = normalized(text)
    for match in pattern.finditer(folded_text):
        left, right = match.span(1)
        # Use the comparison text when case folding shifts the offsets.
        original = len(shown) == len(folded_text) and normalized(shown[left:right]) == match[1]
        source = shown if original else folded_text
        prefix, suffix = ("…" if left > 150 else ""), ("…" if len(source) - right > 150 else "")
        yield prefix + source[max(0, left - 150):left] + "⟦" + source[left:right] + "⟧" + source[right:right + 150] + suffix


def judge_evidence(text, pattern):
    matches = list(match_contexts(text, pattern))
    return bool(matches), "\n\n---\n\n".join(matches) if matches else text


def judge(terminal, review, file):
    for identifier, arm, index, evidence, passage, full, marks in review:
        matched = marks[index][1]
        source = "Found by code (⟦passage⟧)" if matched else "No code match"
        label = f"S (summary {index + 1}/{len(marks)})" if arm == "S" else arm
        terminal.show(f"Case {identifier} — {label}\nMarked passage: {passage}\n{source}\n{evidence}")
        prompt = "says it | says it wrongly | does not say it | :stop" + (" | :all" if matched else "")
        mark = terminal.ask(prompt)
        while mark not in (None, ":stop") and mark not in read.JUDGMENTS:
            if mark == ":all" and matched:
                terminal.show(full)
            mark = terminal.ask(prompt)
        if mark in (None, ":stop"):
            break
        row = {"id": identifier, "arm": arm, "mark": mark, "code_match": matched}
        if arm == "S":
            # Covering leaves are ordered by node ID in the frozen backup.
            row["summary"] = index
        append(file, row)
        marks[index] = (mark, matched)


def aggregate(finding, arm, marks):
    held = [matched for mark, matched in marks if mark == "says it"]
    priority = ("says it", "pending", "says it wrongly", "does not say it")
    present = {mark for mark, _ in marks}
    finding[arm] = next((mark for mark in priority if mark in present), "absent")
    finding[f"{arm}_code_match"] = any(held) if held else any(matched for _, matched in marks)
    if arm == "S" and held and "pending" in present:
        finding["S_pending"] = True


def check(cases, entries, out, terminal=None, *, notify=None):
    with answer_log(out, terminal.show if terminal else notify) as (file, log):
        answers, spent = progress(log, entries)
        saved = defaultdict(dict)
        for row in log:
            if "arm" in row:
                saved[row["id"]][row["arm"], row.get("summary")] = (row["mark"], row.get("code_match", False))
            if row.get("correction"):
                saved.pop(row["id"], None)
        findings, review, graded, prior_candidates = [], [], [], []
        for entry, answer in zip(entries, answers):
            identifier = entry["id"]
            finding = {"id": identifier, "answer": answer["answer"]}
            findings.append(finding)
            if answer["answer"] != "fact":
                if answer["answer"] == "unknown" and answer.get("repeated") is True:
                    finding["repeated"] = True
                continue
            row, call_id, function, request, full = cases.case(entry)
            problem, _ = passage_problem(full, answer["passage"], function, request)
            if problem:
                raise RehearsalError(f"private passage no longer matches the rule: {problem}")
            passage = normalized(answer["passage"])
            s, b = cases.evidence(row, call_id)
            excerpt, tokens = grades(full, passage)
            finding.update(excerpt=excerpt, token_estimates=tokens)
            pattern = whole_words(passage)
            prior_candidates.append((row["session_id"], identifier, pattern))
            for arm, texts in (("S", s), ("B", (b,) if b else ())):
                marks = []
                graded.append((finding, arm, marks))
                previous = saved.get(identifier, {})
                for index, text in enumerate(texts):
                    matched, evidence = judge_evidence(text, pattern)
                    key = (arm, index if arm == "S" else None)
                    # A legacy aggregate S mark identifies the summary only in a single-leaf case.
                    old, old_match = previous.get(key, previous.get((arm, None), (None, None))
                                                  if len(texts) == 1 else (None, None))
                    mark = old if old in read.JUDGMENTS and old_match is matched else "pending"
                    marks.append((mark, matched))
                    if mark == "pending":
                        review.append((identifier, arm, index, evidence, answer["passage"], text, marks))
        prior = cases.prior_facts(prior_candidates, normalized, call_arguments)
        if prior:
            raise RehearsalError(f"private passage no longer matches the rule (case {min(prior)}): {PRIOR_PASSAGE}")
        if terminal:
            judge(terminal, review, file)
        for finding, arm, marks in graded:
            aggregate(finding, arm, marks)
        emit(out, "findings.json", {"rule": read.RULE_HASH, "seconds": spent, "cases": findings}, read.FINDINGS)
        pending = sum(mark == "pending" for _, _, marks in graded for mark, _ in marks)
        return f"{len(findings)} checked; {pending} judgments pending"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inventory", "draw", "view", "check", "read"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, required=True)
        if name in {"inventory", "draw"}:
            command.add_argument("--store", type=Path, required=True)
        if name != "read":
            command.add_argument("--payloads", type=Path, required=True)
        if name == "check":
            command.add_argument("--judge", action="store_true", help="judge S/B privately on the controlling terminal")
    args = parser.parse_args()
    guard = SocketGuard().install()
    logging.disable(logging.CRITICAL)
    standard_input, standard_output, standard_error = sys.stdin, sys.stdout, sys.stderr
    try:
        read.rule_hash(RULE)
        with ExitStack() as stack:
            sink = stack.enter_context(open(os.devnull, "w"))
            stack.enter_context(redirect_stdout(sink))
            stack.enter_context(redirect_stderr(sink))
            isolated_home()
            from bench.instruments.history_card.run import load_cells

            load_cells()
            from . import records

            terminal = None
            if args.command == "view" or (args.command == "check" and args.judge):
                terminal = private_terminal(stack, standard_input, standard_output)
            out = args.out
            directory = None if args.command == "read" else args.payloads.resolve(strict=True)
            if directory is not None:
                if not directory.is_dir() or out.resolve().is_relative_to(directory):
                    raise RehearsalError("payloads must be a directory outside the output directory's write path")
                refuse_live(directory / "payload-reference")
            if args.command in {"inventory", "draw"}:
                out.mkdir(mode=0o700, parents=True, exist_ok=True)
            if args.command == "inventory":
                report = inventory(args.store, directory, out, records)
            elif args.command == "draw":
                report = draw(args.store, directory, out, records)
            else:
                entries = load_draw(out, records)
                ids = [row["id"] for row in entries]
                if args.command == "read":
                    report = read.read_report(out, ids)
                else:
                    conn, _ = stack.enter_context(source_store(out / COPY))
                    conn.row_factory = sqlite3.Row
                    cases = records.Cases(conn, ids, directory)
                    if args.command == "view":
                        report = view(cases, entries, out, terminal)
                    else:
                        report = check(cases, entries, out, terminal,
                                       notify=lambda message: print(message, file=standard_error))
            guard.check()
        if report:
            print(report)
        return 0
    except KeyboardInterrupt:
        print("Paused. Answers already recorded can be resumed.", file=sys.stderr)
        return 130
    except RehearsalError as error:
        print(f"long results: {error}", file=sys.stderr)
    except Exception:
        message = "socket attempt blocked" if guard.attempted.is_set() else "operation failed"
        print(f"long results: {message} during {args.command}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
