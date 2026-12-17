"""Build, draw, replay, mark and read a store hint offline."""

import argparse
import logging
import os
import random
import sqlite3
import sys
import time
from collections import Counter
from contextlib import closing, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal.run import encode, isolated_home
from bench.instruments.exact_rerun_rehearsal.safety import (
    COPY,
    RehearsalError,
    SocketGuard,
    backup,
    private_file,
    source_digest,
    source_store,
)

from . import read
from .rules import PROMPT

SEED = 20261218
PROMPT_BUDGET = 160_000
DEFAULT_MARKS = Path(__file__).with_name("turn-marks.txt")


def save(path, text):
    with private_file(path) as file:
        file.write(text)


def cases_from(path):
    cases = {}
    with path.open(encoding="utf-8") as file:
        for index, line in enumerate(file, 1):
            values = line.rstrip("\r\n").split("\t")
            if index == 1 and values == ["turn", "answer"]:
                continue
            if len(values) != 2 or any(
                not s.isascii() or not s.isdecimal() or len(s) > 19 or not 0 < int(s) < 2**63 for s in values
            ):
                raise RehearsalError(f"invalid case ids at line {index}")
            turn, answer = map(int, values)
            if turn in cases:
                raise RehearsalError(f"duplicate case turn at line {index}")
            cases[turn] = answer
    return cases


def draw(source, cases_path, out, guard, *, marks_path=DEFAULT_MARKS):
    from .hint import StoreScope, clean, terms

    cases = cases_from(cases_path)
    mark_bytes = marks_path.read_bytes()
    marks = tuple(line.casefold() for line in mark_bytes.decode("utf-8").splitlines() if line.strip())
    mark_counts = [0] * len(marks)
    excluded = Counter(dict.fromkeys(read.EXCLUSIONS, 0))
    index = []
    with source_store(source) as (conn, file):
        scope = StoreScope(conn)
        case_texts, successors = set(), set()

        def prefix_index(content):
            text = clean(content).lstrip().casefold()
            return next((i for i, mark in enumerate(marks) if text.startswith(mark)), None)

        def entry(turn, answer=None):
            content, saved, observed, imported = conn.execute(
                f"SELECT m.content, m.timestamp, {scope.observed}, {scope.imported} "
                "FROM messages m WHERE m.store_id=?", (turn,),
            ).fetchone()
            if imported:
                excluded["imported turn"] += 1
                return
            if turn in scope.tool_exclusions:
                excluded["stored outside"] += 1
                return
            boundary = scope.boundary(conn, turn, saved, observed)
            if boundary is None:
                excluded["boundary"] += 1
                return
            if answer is not None and not conn.execute(
                f"SELECT 1 FROM messages m WHERE m.store_id=? AND m.store_id <= ? AND {scope.saved} < ?",
                (answer, boundary.store_id, boundary.at),
            ).fetchone():
                raise RehearsalError(f"case {turn}: answer was stored after the boundary")
            if not terms(content, exclude_numbers=True):
                excluded["empty"] += 1
                return
            case_exclusion = scope.case_exclusion(conn, answer, boundary.at) if answer is not None else None
            index.append(dict(turn=turn, answer=answer, boundary=boundary.store_id, at=boundary.at,
                              case_exclusion=case_exclusion))
            return True

        for turn, answer in cases.items():
            row = conn.execute(
                f"SELECT {scope.person}, m.content, m.session_id FROM messages m WHERE m.store_id=?", (turn,),
            ).fetchone()
            if row is None:
                raise RehearsalError(f"case {turn}: turn id missing")
            person, content, session = row
            if not person or turn in scope.head or prefix_index(content) is not None:
                raise RehearsalError(f"case {turn}: turn is not a message of the person")
            if not conn.execute("SELECT 1 FROM messages WHERE store_id=?", (answer,)).fetchone():
                raise RehearsalError(f"case {turn}: answer id missing")
            if answer >= turn:
                raise RehearsalError(f"case {turn}: answer is newer than or equals the turn")
            case_texts.add(content)
            with closing(conn.execute(
                f"SELECT m.store_id, m.content FROM messages m WHERE m.session_id=? AND m.store_id>? "
                f"AND {scope.person} ORDER BY m.store_id", (session, turn),
            )) as later:
                for next_turn, next_content in later:
                    if next_turn not in scope.head and prefix_index(next_content) is None:
                        successors.add(next_turn)
                        break
            entry(turn, answer)

        population = []
        for turn, content in conn.execute(
            f"SELECT m.store_id, m.content FROM messages m WHERE {scope.person} ORDER BY m.store_id",
        ):
            if turn in cases:
                continue
            if turn in scope.head:
                excluded["head copy"] += 1
            elif (prefix := prefix_index(content)) is not None:
                excluded["marked"] += 1
                mark_counts[prefix] += 1
            elif turn in successors:
                excluded["case successor"] += 1
            elif content is not None and content in case_texts:
                excluded["case copy"] += 1
            else:
                population.append(turn)
        random.Random(SEED).shuffle(population)
        ordinary = 0
        for turn in population:
            ordinary += bool(entry(turn))
            if ordinary == read.SAMPLE:
                break
        index.sort(key=lambda item: item["turn"])
        digest = source_digest(file)
    meta = dict(sha256=digest, marks_sha256=sha256(mark_bytes).hexdigest(), excluded=dict(excluded),
                mark_counts=mark_counts, stored_outside=scope.stored_outside)
    read.validate(meta, read.SOURCE, "source.json")
    read.validate(index, read.INDEX, "turns.json")
    guard.check()
    out.mkdir(mode=0o700)
    save(out / "source.json", encode(meta))
    save(out / "turns.json", encode(index))


def check_index(conn, *, compare_content=False):
    from .hint import table_exists

    if not table_exists(conn, "messages_fts_docsize") or conn.execute(
        "SELECT (SELECT count(*) FROM messages_fts_docsize) < (SELECT count(*) FROM messages)",
    ).fetchone()[0]:
        raise RehearsalError("NOT READABLE (word index is incomplete)")
    if compare_content:
        try:
            # FTS5 rank=1 also checks the postings against the external content.
            conn.execute("INSERT INTO messages_fts(messages_fts, rank) VALUES('integrity-check', 1)")
        except sqlite3.Error:
            raise RehearsalError("NOT READABLE (word index is incomplete or inconsistent)") from None


def replay_connection(copied):
    return closing(sqlite3.connect(copied.as_uri() + "?mode=ro&immutable=1", uri=True, timeout=0))


def view(out, guard):
    from .hint import Boundary, StoreScope, count_readings

    index, rows = read.public_rows(out)
    lines = ["Private view — this file must not leave this machine."]
    with source_store(out / COPY) as (conn, _):
        check_index(conn)
        scope = StoreScope(conn)
        scope.prepare_notes(conn)
        conn.execute("PRAGMA query_only=ON")
        for item in index:
            turn = item["turn"]
            arms = rows[turn]
            counts = {}
            if any(arms[name]["topics"] for name in read.JUDGED):
                content, = conn.execute("SELECT content FROM messages WHERE store_id=?", (turn,)).fetchone()
                counts = count_readings(content, Boundary(item["boundary"], item["at"]), conn,
                                        scope=scope, arms=tuple(read.JUDGED))
            for name in read.JUDGED:
                recorded = arms[name]
                if not recorded["topics"]:
                    lines.append(f"{turn}\t{name}\t{recorded['state'] if recorded['state'] != 'done' else 'silent'}")
                    continue
                state, topics, ms = counts[name]
                check = observation(topics, item["answer"], state, ms)
                if any(check[key] != recorded[key] for key in ("state", "hit", "topics")):
                    raise RehearsalError("private view could not reproduce a recorded line")
                rendered = []
                for topic in topics:
                    date = datetime.fromtimestamp(topic.newest, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                    rendered.append(f"{topic.expression} ×{topic.count}, {topic.date_kind} {date}")
                lines.append(f"{turn}\t{name}\t" + encode(rendered).rstrip())
    guard.check()
    save(out / read.PRIVATE_VIEW, "\n".join(lines) + "\n")


def rebuild_prompt(conn, scratch, scope, session, boundary):
    from .hint import availability, clean

    left = PROMPT_BUDGET
    scratch.execute("DELETE FROM prompt")
    for content, tokens in conn.execute(
        f"SELECT m.content, m.token_estimate FROM messages m WHERE m.session_id=:session_id AND m.store_id <= :row "
        f"AND {scope.saved} < :at ORDER BY m.store_id DESC",
        dict(row=boundary.store_id, at=boundary.at, session_id=session),
    ):
        left -= max(1, tokens or 0)
        if left < 0:
            break
        scratch.execute("INSERT INTO prompt VALUES (?)", (clean(content),))

    for summary, in conn.execute(
        f"SELECT s.summary FROM summary_nodes s WHERE s.session_id=? AND {availability(conn, summary=True)} < ?",
        (session, boundary.at),
    ):
        scratch.execute("INSERT INTO prompt VALUES (?)", (summary,))


def suppress(scratch, topics):
    from .hint import same_literal

    return tuple(topic for topic in topics if not any(
        same_literal(topic.literal, content) for content, in scratch.execute(
            "SELECT content FROM prompt WHERE prompt MATCH ?", (topic.expression,),
        )
    ))


def observation(topics, answer, state, ms):
    return dict(state=state, ms=ms, hit=any(answer in topic.ids for topic in topics),
                topics=[dict(kind=t.kind, count=t.count, newest=t.newest, date_kind=t.date_kind) for t in topics])


def turn_readings(conn, scratch, scope, item):
    from .hint import Boundary, count_readings

    session, content = conn.execute(
        "SELECT session_id,content FROM messages WHERE store_id=?", (item["turn"],),
    ).fetchone()
    boundary = None if item["boundary"] is None else Boundary(item["boundary"], item["at"])
    answer = item["answer"]
    counts = count_readings(content, boundary, conn, scope=scope)
    readings = {name: observation(topics, answer, state, ms) for name, (state, topics, ms) in counts.items()}
    start = time.monotonic_ns()
    if any(counts[name][1] for name in PROMPT.values()):
        rebuild_prompt(conn, scratch, scope, session, boundary)
    for arm, name in PROMPT.items():
        state, topics, _ = counts[name]
        visible = suppress(scratch, topics)
        readings[arm] = observation(visible, answer, state, (time.monotonic_ns() - start) / 1e6)
    return dict(turn=item["turn"], arms=readings)


def replay(source, out, guard):
    from .hint import StoreScope

    digest = read.load_public(out / "source.json", read.SOURCE)["sha256"]
    index = read.load_public(out / "turns.json", read.INDEX)
    copied = out / COPY
    backup(source, copied, digest)
    # FTS5 exposes integrity-check as a write command. Close without committing it.
    with closing(sqlite3.connect(copied.as_uri() + "?mode=rw", uri=True, timeout=0)) as conn:
        check_index(conn, compare_content=True)
    with (
        replay_connection(copied) as conn,
        closing(sqlite3.connect(":memory:")) as scratch,
    ):
        scratch.execute("CREATE VIRTUAL TABLE prompt USING fts5(content)")
        scope = StoreScope(conn)
        scope.prepare_notes(conn)
        conn.execute("PRAGMA query_only=ON")
        rows = [turn_readings(conn, scratch, scope, item) for item in index]
    with source_store(source) as (_, file):
        if source_digest(file) != digest:
            raise RehearsalError("source changed during replay")
    guard.check()
    read.validate(rows, read.ROWS, "readings.jsonl")
    save(out / "readings.jsonl", "".join(map(encode, rows)))
    save(out / "DONE", "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "draw", "run", "view", "sheet", "read"):
        cli = commands.add_parser(name)
        if name in {"build", "draw", "run"}:
            cli.add_argument("--store", required=True, type=Path)
        if name != "build":
            cli.add_argument("--out", required=True, type=Path)
        if name == "build":
            cli.add_argument("--rows", required=True, type=int)
            cli.add_argument("--host-notes", choices=("start", "end"))
            cli.add_argument("--structured", action="store_true", help="store every third row as text parts")
        if name == "draw":
            cli.add_argument("--cases", required=True, type=Path)
            cli.add_argument("--marks-list", default=DEFAULT_MARKS, type=Path)
        if name == "read":
            cli.add_argument("--marks", type=Path)
    args = parser.parse_args()
    guard = SocketGuard().install()
    logging.disable(logging.CRITICAL)
    try:
        read.rule_hash()
        isolated_home()
        if args.command in {"read", "sheet"}:
            if not (args.out / "DONE").is_file():
                raise RehearsalError("run has no completion marker")
            index, rows = read.public_rows(args.out)
            spoken = read.speaking_turns(index, rows)
            guard.check()
            if args.command == "sheet":
                print(read.SHEET_HEADER)
                for turn, rules in spoken.items():
                    for rule in rules:
                        print(f"{turn}\t{rule}\t")
            else:
                marks = read.load_marks(args.marks, spoken) if args.marks else None
                meta = read.load_public(args.out / "source.json", read.SOURCE)
                print(read.render(index, rows, marks, excluded=meta["excluded"], mark_counts=meta["mark_counts"],
                                  stored_outside=meta["stored_outside"]),
                      end="")
            return 0
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            if args.command == "build":
                from .fixture import build

                if args.rows < 1:
                    raise RehearsalError("build size must be positive")
                build(args.store, args.rows, host_notes=args.host_notes, structured=args.structured)
            else:
                from bench.instruments.history_card.run import load_cells

                load_cells()
                if args.command == "draw":
                    draw(args.store, args.cases, args.out, guard, marks_path=args.marks_list)
                elif args.command == "run":
                    replay(args.store.resolve(), args.out.resolve(), guard)
                else:
                    if not (args.out / "DONE").is_file():
                        raise RehearsalError("run has no completion marker")
                    view(args.out.resolve(), guard)
            guard.check()
        return 0
    except RehearsalError as error:
        print(f"store hint replay failed: {error}", file=sys.stderr)
    except Exception:  # SQLite and parser diagnostics can contain source text.
        reason = "socket attempt blocked" if guard.attempted.is_set() else "unreadable input or local error"
        print(f"store hint replay failed during {args.command}: {reason}", file=sys.stderr)
    if args.command in {"read", "run"}:
        print("NOT READABLE")
    return 1


if __name__ == "__main__":
    sys.exit(main())
