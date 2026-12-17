"""Offline build, draw, run and read for the exact-rerun rehearsal."""

import argparse
import json
import logging
import os
import sqlite3
import sys
from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path

from . import read
from .safety import COPY, PRIVATE, RehearsalError, SocketGuard, backup, leak_check, private_file, source_digest, source_store


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"


def draw(source, out):
    from .draw import draw_queries, unnamed_tool_exclusions

    out.mkdir(mode=0o700)
    with source_store(source) as (conn, file):
        excluded, unresolved_tools = unnamed_tool_exclusions(conn)
        index, queries, key = draw_queries(conn, excluded)
        index_text = encode(index)
        digest = source_digest(file)
        leak_check(conn, [alias for row in queries for alias in row["aliases"]], [index_text], [row["hash"] for row in index])
    with private_file(out / PRIVATE) as stream:
        stream.write(encode({"source_sha256": digest, "queries": queries, "hash_key": key,
                             "unresolved_tools": unresolved_tools}))
    (out / "index.json").write_text(index_text, encoding="utf-8")


def require_ready_index(conn):
    state_sql = "SELECT value FROM metadata WHERE key='fts_stem_state'"
    if conn.execute(state_sql).fetchone() != ("ready",):
        raise RehearsalError(f'NOT READABLE (word index) — sqlite3 -readonly {COPY} "{state_sql}" in the run folder')


def rehearse(source, out, home, guard, digest, test_limit=None):
    from hermes_lcm.dag import SummaryDAG
    from hermes_lcm.store import MessageStore

    from .recall import ARMS, REASONS, active_stubs, exercise, host_engine, observe

    index_text = (out / "index.json").read_text(encoding="utf-8")
    index = json.loads(index_text)
    private = json.loads((out / PRIVATE).read_text(encoding="utf-8"))
    if "unresolved_tools" not in private:
        raise RehearsalError("draw predates tool result checks; draw again in a fresh run folder")
    queries = [dict(row, targets=set(row["targets"])) for row in private["queries"]]
    db = out / COPY
    backup(source, db, private["source_sha256"])
    with closing(sqlite3.connect(db)) as copied:
        require_ready_index(copied)
    with (
        closing(MessageStore(db, hermes_home=str(home))) as store,
        closing(SummaryDAG(db)) as dag,
    ):
        require_ready_index(store._conn)
        config, stubs = active_stubs(store._conn)
        if test_limit is not None:
            from .fixture import PROVIDER
            if config.embedding_provider != PROVIDER or not 0.001 <= test_limit < config.recall_query_timeout_s:
                raise RehearsalError("test limit requires a generated fixture and a lower positive limit")
            config.recall_query_timeout_s = test_limit
        config.database_path = str(db)
        engines = {arm: host_engine(store, dag, replace(config, recall_exact_rerun_enabled=arm == "on"), home)
                   for arm in ARMS}
        with observe(stubs):
            records = dict(exercise(engines, queries, guard))
        guard.check()
        meta = {"recall_limit": config.recall_query_timeout_s, "test_run": test_limit is not None,
                "unresolved_tools": private["unresolved_tools"]}
        report = read.render(index, records, digest=digest, **meta)
        outputs = {
            "meta.json": encode(meta),
            **{f"{mode}.jsonl": "".join(map(encode, rows)) for mode, rows in records.items()},
            "table.txt": report,
            "DONE": "",
        }
        # Check against the original stored text, including any messages the
        # product's copy-open migrations might represent differently.
        with source_store(source) as (original, file):
            if source_digest(file) != private["source_sha256"]:
                raise RehearsalError("source changed during the rehearsal")
            fixed = {digest, *REASONS, *map(json.dumps, REASONS), *(row["hash"] for row in index)}
            fixed.update(("Cut without targets (indices)", "Time, cut queries (p95)",
                          "Time, other queries (median)", "<max(5%, 50 ms) difference"))
            leak_check(original, [alias for row in queries for alias in row["aliases"]], [index_text, *outputs.values()], fixed)
    guard.check()
    for name, value in outputs.items():
        with (out / name).open("x", encoding="utf-8") as stream:
            stream.write(value)


def generate(args, home, guard):
    from .calibrate import calibration
    from .fixture import HEAVY, build
    from .recall import REASONS

    attempts = []
    probe = calibration(home, guard, attempts, args.test_limit) if args.calibrate else None
    scale = build(args.store, str(home), args.rows, args.repeats, probe)
    if probe:
        report = encode({"selected_scale": scale, "attempts": attempts})
        with closing(sqlite3.connect(args.store.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            leak_check(conn, HEAVY, [report], set(map(json.dumps, REASONS)) | REASONS)
        with args.store.with_suffix(".calibration.json").open("x", encoding="utf-8") as stream:
            stream.write(report)
        if scale is None:
            raise RehearsalError("no second-try calibration succeeded below 300 MB")
        return report
    return ""


def isolated_home():
    # Keep data-plane imports away from the operator's regular HOME/config.
    # An already isolated caller can supply a dedicated home by environment.
    home = Path(os.environ["HOME"]).resolve()
    if Path(os.environ["HERMES_HOME"]).resolve() != home or home.name == ".hermes":
        raise RehearsalError("HOME and HERMES_HOME must name the same isolated scratch directory")
    for key in list(os.environ):
        if key.startswith(("LCM_", "HERMES_")) and key != "HERMES_HOME":
            del os.environ[key]
    return home


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "draw", "run", "read"):
        command = commands.add_parser(name)
        if name != "read":
            command.add_argument("--store", required=True, type=Path)
        if name != "build":
            command.add_argument("--out", required=True, type=Path)
        if name in {"run", "read"}:
            command.add_argument("--rule", required=True, type=Path)
        if name in {"build", "run"}:
            command.add_argument("--test-limit", type=float, help="lower recall limit for generated TEST runs")
        if name == "build":
            command.add_argument("--rows", type=int, default=128, help="start with this many dense rows")
            command.add_argument("--repeats", type=int, default=16, help="identifier repeats per dense row")
            command.add_argument("--calibrate", action="store_true", help="grow the rows until real FTS rerun delivers a target")
    args = parser.parse_args()
    try:
        if args.command == "read":
            if not (args.out / "DONE").is_file():
                raise RehearsalError("run has no completion marker")
            index, records, meta = read.rows_from(args.out)
            if not isinstance(meta.get("test_run"), bool) or "unresolved_tools" not in meta:
                raise RehearsalError("run predates the required report metadata; draw and run again")
            report = read.render(index, records, digest=read.rule_hash(args.rule), **meta)
            if report != (args.out / "table.txt").read_text(encoding="utf-8"):
                raise RehearsalError("computed table differs from the leak-checked table")
            print(report, end="")
            return 0
        home = isolated_home()
        guard = SocketGuard().install()
        logging.disable(logging.CRITICAL)
        report = ""
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            from bench.instruments.history_card.run import load_cells

            load_cells()
            if args.command == "build":
                if args.rows < 1 or args.repeats < 1:
                    raise RehearsalError("build sizes must be positive")
                report = generate(args, home, guard)
            elif args.command == "draw":
                draw(args.store, args.out)
            else:
                rehearse(args.store, args.out, home, guard, read.rule_hash(args.rule), args.test_limit)
            guard.check()
        if report:
            print(report, end="")
        return 0
    except RehearsalError as error:
        print(f"rehearsal failed: {error}", file=sys.stderr)
    except Exception as error:  # Fail without printing store-derived exception text.
        if args.command != "read" and "guard" in locals() and guard.attempted.is_set():
            print("rehearsal failed: socket attempt blocked", file=sys.stderr)
        else:
            print(f"rehearsal failed during {args.command} ({type(error).__name__})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
