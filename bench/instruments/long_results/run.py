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
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import NamedTemporaryFile

from bench.instruments.exact_rerun_rehearsal.read import keyed_hash, load_public, number, validate
from bench.instruments.exact_rerun_rehearsal.run import isolated_home
from bench.instruments.exact_rerun_rehearsal.safety import (
    COPY, RehearsalError, SocketGuard, backup, private_file, refuse_live, source_digest, source_store,
)

from . import read

RULE = Path(__file__).with_name("RULE.md")
HOUR = 3600
ANSWERS = "private-answers.jsonl"
JUDGMENTS = read.MARKS[1:4]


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
    start = time.monotonic()
    with source_store(source) as (conn, _):
        conn.row_factory = sqlite3.Row
        rows, totals, opened = records.scan(conn, directory)
    forms = [{"form": form, "file": status, "structured": structured, "count": n}
             for (form, status, structured), n in sorted(totals.items())]
    schema = {**SIZES, "form": records.FORMS, "file": records.STATUSES, "structured": bool}
    data = {"rows": rows, "counts": forms, "opened": opened, "seconds": time.monotonic() - start}
    emit(out, "inventory.json", data, {"rows": [schema],
         "counts": [{"form": records.FORMS, "file": records.STATUSES, "structured": bool, "count": int}],
         "opened": int, "seconds": number})
    return f"{len(rows)} tool results, {opened} opened by exact reference, {data['seconds']:.3f} s"


def draw(source, directory, out, records):
    if (out / "draw.json").exists():
        raise RehearsalError("draw already exists; choose an empty run directory")
    with source_store(source) as (conn, file):
        conn.row_factory = sqlite3.Row
        digest = source_digest(file)
        rows, _, _ = records.scan(conn, directory, draw=True)
    selected = records.sample(rows)
    backup(source, out / COPY, digest)
    for row in rows:
        del row["session"]
    emit(out, "draw.json", {"store": digest, "seed": records.SEED, "selected": selected, "rows": rows},
         draw_schema(records))
    return f"{len(selected)} selected from {len(rows)} tool results"


def normalized(text):
    return " ".join(text.casefold().split())


@contextmanager
def answer_log(out):
    path = out / ANSWERS
    if not path.exists():
        private_file(path).close()
    descriptor = os.open(path, os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "a+", encoding="utf-8") as file:
        mode = os.fstat(file.fileno()).st_mode
        if not stat.S_ISREG(mode) or stat.S_IMODE(mode) != 0o600:
            raise RehearsalError("private answers must be a regular mode-600 file")
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file.seek(0)
        yield file, [json.loads(line) for line in file]


def append(file, row):
    file.write(json.dumps(row, ensure_ascii=False) + "\n")
    file.flush()
    os.fsync(file.fileno())


class Terminal:
    def __init__(self, source, destination):
        self.source, self.destination = source, destination

    def show(self, text):
        safe = "".join(c if c.isprintable() or c in "\n\t" else ascii(c)[1:-1] for c in text)
        print(safe, file=self.destination, flush=True)

    def ask(self, prompt):
        self.show(prompt)
        return self.source.readline().rstrip("\r\n") or ":stop"


def private_terminal(stack, source, destination):
    if source.isatty() and destination.isatty() and os.ttyname(source.fileno()) == os.ttyname(destination.fileno()):
        return Terminal(source, destination)
    return Terminal(stack.enter_context(open("/dev/tty")), stack.enter_context(open("/dev/tty", "w")))


def search(lines, needle, show):
    pattern = re.compile(re.escape(needle), re.IGNORECASE)
    matches = {i: [match.start() for match in pattern.finditer(line)]
               for i, line in enumerate(lines) if pattern.search(line)}
    nearby = sorted({i for hit in matches for i in range(max(0, hit - 2), min(len(lines), hit + 3))})
    show(f"{len(matches)} matching lines")
    for i in nearby:
        line = lines[i]
        if len(line) <= 320:
            show(f"{i + 1}  {line}")
        else:
            for offset in matches.get(i, [0]):
                start = max(0, offset - 120)
                show(f"{i + 1}:{offset + 1}  {line[start:start + 320]}")


def mark(full, terminal):
    lines = full.splitlines()
    terminal.show("\n".join(line[-320:] for line in lines[-6:]))
    while True:
        answer = terminal.ask("Shortest decisive passage (≤200 chars), :find WORD, :all, :no-fact, :unknown, or :stop")
        if answer == ":stop":
            return None
        if answer == ":no-fact":
            return {"answer": "no fact"}
        if answer == ":unknown":
            return {"answer": "unknown"}
        if answer == ":all":
            terminal.show(full)
        elif answer.startswith(":find ") and answer[6:].strip():
            search(lines, answer[6:].strip(), terminal.show)
        elif len(answer) <= 200 and normalized(answer) and normalized(answer) in normalized(full):
            return {"answer": "fact", "passage": answer}
        else:
            terminal.show("Passage must be present in the full result and at most 200 characters.")


def progress(log, entries):
    answers = [row for row in log if "answer" in row]
    if [row["id"] for row in answers] != [entry["id"] for entry in entries[:len(answers)]]:
        raise RehearsalError("private answers do not match the draw")
    spent = sum(row.get("seconds", 0) for row in log)
    return answers, spent


def view(cases, entries, out, terminal, clock=time.monotonic):
    with answer_log(out) as (file, log):
        done, spent = progress(log, entries)
        for index, entry in enumerate(entries[len(done):], len(done) + 1):
            if spent >= HOUR:
                break
            started = clock()
            _, _, function, request, full = cases.case(entry)
            terminal.show(f"Case {index}/{len(entries)} — {entry['chars']} chars, {entry['bytes']} bytes; used {spent:.1f} s")
            terminal.show(f"Request\n{request or '(no stored request)'}")
            terminal.show(f"Call\n{json.dumps(function, ensure_ascii=False)}\nResult tail")
            answer = None
            try:
                answer = mark(full, terminal)
            finally:
                elapsed = max(0, clock() - started)
                append(file, {**(answer or {}), "id": entry["id"], "seconds": elapsed})
                spent += elapsed
            if answer is None:
                break
            done.append({"seconds": elapsed})
            if index <= 5:
                mean = sum(row["seconds"] for row in done) / index
                terminal.show(f"Case {index} took {elapsed:.1f} s; forecast {mean * len(entries):.1f} s for {len(entries)} cases")
        terminal.show(f"{len(done)}/{len(entries)} marked; used {spent:.1f} s" + ("; hour reached" if spent >= HOUR else ""))


def grades(full, passage):
    from hermes_lcm.extraction import sanitize_pre_compaction_content
    from hermes_lcm.summary_input_clip import externalized_preview
    from hermes_lcm.tokens import count_tokens

    text = sanitize_pre_compaction_content(full)
    excerpts = dict(zip(read.EXCERPTS, (
        externalized_preview(text),
        f"\n[preview: {text[:200]} … {text[-700:]}]",
        f"\n[preview: {text[:400]} … {text[-1600:]}]",
        f"\n[preview: {text[:450]} … {text[-450:]}]",
        f"\n[preview: {text[:800]} … {text[-3200:]}]",
        text[:12_000],
    )))
    tokens = {arm: count_tokens(excerpts[arm]) for arm in ("A", "E", "L")}
    return {arm: passage in normalized(text) for arm, text in excerpts.items()}, tokens


def judgment(text, passage):
    if not text:
        return "absent"
    return "literal" if passage in normalized(text) else "pending"


def check(cases, entries, out, terminal=None):
    with answer_log(out) as (file, log):
        answers, spent = progress(log, entries)
        saved = {(row["id"], row["arm"]): row["mark"] for row in log if "arm" in row}
        findings, review, prior_candidates = [], [], []
        for entry, answer in zip(entries, answers):
            identifier = entry["id"]
            finding = {"id": identifier, "answer": answer["answer"]}
            findings.append(finding)
            if answer["answer"] != "fact":
                continue
            row, call_id, _, _, full = cases.case(entry)
            passage = normalized(answer["passage"])
            if not passage or len(answer["passage"]) > 200 or passage not in normalized(full):
                raise RehearsalError("private passage no longer matches the full result")
            s, b = cases.evidence(row, call_id)
            excerpt, tokens = grades(full, passage)
            finding.update(excerpt=excerpt, tokens=tokens, S=judgment(s, passage), B=judgment(b, passage))
            if b and call_id:
                prior_candidates.append((row["session_id"], identifier, call_id, passage))
            for arm, text in (("S", s), ("B", b)):
                if finding[arm] != "pending":
                    continue
                old = saved.get((identifier, arm))
                if old in JUDGMENTS:
                    finding[arm] = old
                else:
                    review.append((finding, arm, text, answer["passage"]))
        prior = cases.prior_facts(prior_candidates, normalized)
        for finding in findings:
            if finding["id"] in prior:
                finding["B"] = "prior"
        review = [(row, arm, text, passage) for row, arm, text, passage in review
                  if row[arm] == "pending"]
        if terminal:
            for finding, arm, text, passage in review:
                terminal.show(f"Case {finding['id']} — {arm}\nMarked passage: {passage}\n{text}")
                mark_value = terminal.ask("says it | says it wrongly | does not say it | :stop")
                while mark_value != ":stop" and mark_value not in JUDGMENTS:
                    mark_value = terminal.ask("Choose one of the three judgments, or :stop")
                if mark_value == ":stop":
                    break
                append(file, {"id": finding["id"], "arm": arm, "mark": mark_value})
                finding[arm] = mark_value
        emit(out, "findings.json", {"rule": read.RULE_HASH, "seconds": spent, "cases": findings}, read.FINDINGS)
        return f"{len(findings)} checked; {sum(row[arm] == 'pending' for row, arm, _, _ in review)} judgments pending"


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
    standard_input, standard_output = sys.stdin, sys.stdout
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
                    terminal = None
                    if args.command == "view" or args.judge:
                        terminal = private_terminal(stack, standard_input, standard_output)
                    report = view(cases, entries, out, terminal) if args.command == "view" else check(cases, entries, out, terminal)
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
