"""Draw queries, build a fixture, or read a completed exact-rerun rehearsal."""

import argparse
import json
import logging
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from . import read
from .safety import PRIVATE, RehearsalError, SocketGuard, private_file, source_digest, source_store


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"


def draw(source, out):
    from .draw import draw_queries, unnamed_tool_exclusions

    out.mkdir(mode=0o700)
    with source_store(source) as (conn, file):
        excluded, unresolved_tools = unnamed_tool_exclusions(conn)
        index, queries, key = draw_queries(conn, excluded)
        digest = source_digest(file)
    read.validate(index, read.INDEX, "index.json")
    with private_file(out / PRIVATE) as stream:
        stream.write(encode({"source_sha256": digest, "queries": queries, "hash_key": key,
                             "unresolved_tools": unresolved_tools}))
    (out / "index.json").write_text(encode(index), encoding="utf-8")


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
    for name in ("build", "draw", "read"):
        command = commands.add_parser(name)
        if name != "read":
            command.add_argument("--store", required=True, type=Path)
        if name != "build":
            command.add_argument("--out", required=True, type=Path)
        if name == "read":
            command.add_argument("--rule", required=True, type=Path)
        if name == "build":
            command.add_argument("--rows", type=int, default=128, help="start with this many dense rows")
            command.add_argument("--repeats", type=int, default=16, help="identifier repeats per dense row")
    args = parser.parse_args()
    try:
        if args.command == "read":
            if not (args.out / "DONE").is_file():
                raise RehearsalError("run has no completion marker")
            index, records, meta = read.rows_from(args.out)
            report = read.render(index, records, digest=read.rule_hash(args.rule), **meta)
            if report.encode("utf-8") != (args.out / "table.txt").read_bytes():
                raise RehearsalError("table.txt contents differ from the rendered table")
            print(report, end="")
            return 0
        home = isolated_home()
        guard = SocketGuard().install()
        logging.disable(logging.CRITICAL)
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            from bench.instruments.history_card.run import load_cells

            load_cells()
            if args.command == "build":
                if args.rows < 1 or args.repeats < 1:
                    raise RehearsalError("build sizes must be positive")
                from .fixture import build

                build(args.store, str(home), args.rows, args.repeats)
            else:
                draw(args.store, args.out)
            guard.check()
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
