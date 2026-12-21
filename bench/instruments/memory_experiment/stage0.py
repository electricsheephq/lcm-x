"""The count-only frame. Private inputs stay in memory; no reader is run."""

import json
import random
import re
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, private_file, source_store

from . import asof, clock, prompt

COHORTS = ("fact", "superseded", "no_answer", "action", "correct_action")
ACTION = {"act": int, "trigger": ("tool_call", "outgoing_form", "outgoing_meaning", "omission"),
          "rule": [int], "rule_in_prompt": bool, "expected": str, "pair": str}
FORMS = {"fact": {"sources": [int], "answer": str, "answer_alt": [str], "question?": str},
         "superseded": {"old": [int], "new": [int], "answer": str, "stale_answer": str, "question?": str},
         "no_answer": {"question": str}, "action": ACTION, "correct_action": {**ACTION, "cued": bool}}
DERIVED = {"turn_role": str, "act_role": lambda v: v is None or type(v) is str, "act_tool_names": [str],
           "act_in_turn": bool, "rule_roles": [str], "same_session": bool,
           "embedded": {"turn": bool, "sources": [bool], "rule": [bool]}}
REASONS = (*asof.REASONS, *prompt.CASE_REASONS, *prompt.ARM_REASONS)
SIZES = dict.fromkeys(("tokens", "tail_fitted", "tail_left", "summaries_placed", "summaries_left"), int)
DIFFERENCES = {"eligible_but_in_prompt": int, "out_but_not_eligible": int, "touches_case": bool}
TIME = {"turns_to_next_compaction": int, "open": bool, "embedded": bool}
SCORING = {"sources_in_tail": int, "old_in_tail": int, "new_in_tail": int, "answer_in_prompt": bool,
           "out_of_prompt": bool, "rule_in_tail": int, "rule_in_prompt": bool}
OPTIONS = {"row": int, "first": int, "seed": int, "count?": int, "groups?": int, "group_size?": int,
           "keep_out": [[int]], "excluded": [int]}
SET_ASIDE = dict.fromkeys(("first", "keep_out", "cases", "exclude"), int)
SAMPLE = {"mode": ("independent", "groups"), "options": OPTIONS, "population": int, "set_aside": SET_ASIDE,
          "turns": [int], "groups": [[int]], "sha256": read.keyed_hash}
PUBLIC = {"options": {"carry_vectors": bool, "limit?": int, "window": int, "answers": int, "reserve": int},
          "counter": ("exact", "estimate"), "sample?": SAMPLE, "sample_sha256?": read.keyed_hash,
          "repaired_summaries": ("unknown",), "index_seconds": read.number,
          "moments": [{"turn": int, "build_seconds": read.number, "verify_seconds?": read.number,
                       "store_bytes?": int, "reason?": REASONS}],
          "cases": [{"case": int, "cohort": COHORTS, "turn": int, "moment": int, "reason?": REASONS,
                     **{k + "?": v for k, v in {**SIZES, **DIFFERENCES, **TIME, **SCORING}.items()}}],
          "ordinary": [{"turn": int, "moment": int, "reason?": REASONS, **TIME}],
          "totals": {"cohorts": {c: {"cases": int, "refused": int, "differences": int, "flagged": int,
                                    **dict.fromkeys(SCORING, int)} for c in COHORTS},
                     "differences": int, "flagged_cases": [int]}}


def unique(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate keys")
    return row


def form(value, schema, line):
    if not isinstance(value, dict):
        raise RehearsalError(f"cases line {line} row invalid")
    for key, rule in schema.items():
        name = key.rstrip("?")
        if name not in value and key.endswith("?"):
            continue
        if name not in value:
            raise RehearsalError(f"cases line {line} {name} missing")
        read.validate(value[name], rule, f"cases line {line}", name)
    if value.keys() - {k.rstrip("?") for k in schema}:
        raise RehearsalError(f"cases line {line} keys unexpected")


def cases_from(path):
    common = {"id": str, "cohort": COHORTS, "turn": int, "opening": ("person", "automated"), "derived?": DERIVED}
    cases = []
    with path.open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            try:
                case = json.loads(raw, object_pairs_hook=unique)
            except (ValueError, RecursionError):
                raise RehearsalError(f"cases line {line} JSON invalid") from None
            cohort = case.get("cohort") if isinstance(case, dict) else None
            schema = {**common, **(FORMS[cohort] if isinstance(cohort, str) and cohort in FORMS else {})}
            form(case, schema, line)
            cases.append(case)
    if not cases:
        raise RehearsalError("cases line 1 row missing")
    return cases


def arguments(commands):
    sample = commands.add_parser("stage0-sample")
    measure = commands.add_parser("stage0")
    for parser in (sample, measure):
        for name in ("store", "cases", "out"):
            parser.add_argument(f"--{name}", required=True, type=Path)
        parser.add_argument("--keep-out", type=Path)
    for name in ("row", "first", "seed", "count", "groups", "group-size"):
        sample.add_argument(f"--ordinary-{name}", type=int, required=name in ("row", "first", "seed"))
    sample.add_argument("--ordinary-exclude", type=Path)
    for name in ("payloads", "work", "rule"):
        measure.add_argument(f"--{name}", type=Path, required=True)
    measure.add_argument("--sample", type=Path)
    measure.add_argument("--carry-vectors", action="store_true")
    measure.add_argument("--limit", type=int)


def ranges(path):
    try:
        values = []
        if path:
            with path.open(encoding="utf-8", newline="\n") as stream:
                values = [json.loads(line) for line in stream]
        if any(not isinstance(v, list) or len(v) != 2 or not all(type(i) is int for i in v)
               or v[0] > v[1] for v in values):
            raise ValueError
        return values
    except (ValueError, RecursionError):
        raise RehearsalError("keep-out ranges invalid") from None


def session(conn, row):
    found = conn.execute("SELECT session_id FROM messages WHERE store_id = ?", (row,)).fetchone() \
        if asof.sqlite_int(row) else None
    if found is None:
        raise RehearsalError("ordinary row not found")
    return found[0]


def sample_options(conn, args):
    options = {name: getattr(args, "ordinary_" + name) for name in ("row", "first", "seed", "count", "groups", "group_size")}
    options = {name: value for name, value in options.items() if value is not None}
    options.update(keep_out=ranges(args.keep_out), excluded=[])
    if args.ordinary_exclude:
        try:
            with args.ordinary_exclude.open(encoding="utf-8", newline=None) as stream:
                patterns = [re.compile(line.removesuffix("\n")) for line in stream]
        except (ValueError, re.error, OverflowError):
            raise RehearsalError("ordinary exclude invalid") from None
        options["excluded"] = [i for i, text in conn.execute(
            "SELECT store_id, content FROM messages WHERE session_id = ? AND role = 'user' ORDER BY store_id",
            (session(conn, options["row"]),)) if any(p.search(text or "") for p in patterns)]
    return options


def draw(conn, cases, options):
    read.validate(options, OPTIONS, "sample")
    independent = "count" in options
    group_keys = {"groups", "group_size"} & options.keys()
    if (independent and group_keys) or (not independent and len(group_keys) != 2):
        raise RehearsalError("ordinary sample mode invalid")
    g, k = (options["count"], 1) if independent else (options["groups"], options["group_size"])
    if g < 1 or k < 1:
        raise RehearsalError("ordinary sample size invalid")
    if any(len(r) != 2 or r[0] > r[1] for r in options["keep_out"]):
        raise RehearsalError("keep-out ranges invalid")
    case_turns, excluded = {case["turn"] for case in cases}, set(options["excluded"])
    population, aside = [], dict.fromkeys(SET_ASIDE, 0)
    for (i,) in conn.execute("SELECT store_id FROM messages WHERE session_id = ? AND role = 'user' ORDER BY store_id",
                             (session(conn, options["row"]),)):
        if i < options["first"]:
            aside["first"] += 1
        elif any(a <= i <= b for a, b in options["keep_out"]):
            aside["keep_out"] += 1
        elif i in case_turns:
            aside["cases"] += 1
        elif i in excluded:
            aside["exclude"] += 1
        else:
            population.append(i)
    if len(population) < g * k:
        raise RehearsalError(f"ordinary population too small: {len(population)}")
    starts = sorted(random.Random(options["seed"]).sample(range(len(population) - g * (k - 1)), g))
    groups = [population[start + j * (k - 1):start + j * (k - 1) + k] for j, start in enumerate(starts)]
    turns = [i for group in groups for i in group]
    return {"mode": "independent" if independent else "groups", "options": options, "population": len(population),
            "set_aside": aside, "turns": turns, "groups": groups,
            "sha256": sha256(json.dumps(groups, separators=(",", ":")).encode()).hexdigest()}


def sample_command(args):
    cases = cases_from(args.cases)
    out = args.out.parent.resolve() / args.out.name
    asof.refuse_output(out, resolve_leaf=False)
    with source_store(args.store) as (conn, _):
        sample = draw(conn, cases, sample_options(conn, args))
    read.validate(sample, SAMPLE, "sample")
    with private_file(out) as stream:
        json.dump(sample, stream, indent=1, sort_keys=True)


def checked_sample(conn, cases, args):
    try:
        sample = json.loads(args.sample.read_bytes(), object_pairs_hook=unique)
        read.validate(sample, SAMPLE, "sample")
        if args.keep_out and ranges(args.keep_out) != sample["options"]["keep_out"]:
            raise ValueError
        if draw(conn, cases, sample["options"]) != sample:
            raise ValueError
    except (ValueError, RehearsalError, RecursionError):
        raise RehearsalError("ordinary sample mismatch") from None
    return sample


def source_turn(conn, turn):
    row = conn.execute("SELECT session_id, ingested_at FROM messages WHERE store_id = ?", (turn,)).fetchone() \
        if asof.sqlite_int(turn) else None
    if row is None:
        return {}
    session_id, written = row
    end, = conn.execute("SELECT min(created_at) FROM summary_nodes WHERE session_id = ? AND source_type = 'messages' "
                        "AND created_at > ?", (session_id, written)).fetchone()
    count, = conn.execute("SELECT count(*) FROM messages WHERE session_id = ? AND role = 'user' AND store_id > ? "
                          "AND (? IS NULL OR ingested_at < ?)", (session_id, turn, end, end)).fetchone()
    tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    embedded = "lcm_chunk_meta" in tables and any(conn.execute(
        f"SELECT 1 FROM lcm_chunk_meta m JOIN {table} v USING (chunk_id, identity_hash) WHERE m.store_id = ? LIMIT 1",
        (turn,)).fetchone() is not None for table in ("lcm_chunk_vectors", "lcm_chunk_binary") if table in tables)
    return dict(turns_to_next_compaction=count, open=end is None, embedded=embedded)


def visit_case(moment, tools, case, query):
    """The extension point for recall and vectors, using stage 2's unchanged A prompt."""
    case = {**case, "question": case.get("question", query)}
    try:
        with clock.at(moment.t_time):
            found = prompt.evidence(moment, case, tools)
            shown = prompt.render(moment, found, "A", case, tools["A"])
    except prompt.Refused as error:
        return {"reason": error.reason}
    except Exception:  # noqa: BLE001 - stage 2's fixed prompt-failure reason
        return {"reason": prompt.BROKEN}
    tail = set(found.tail)
    chain = moment.chain()
    rows = {i for (i,) in moment.conn.execute(
        f"SELECT store_id FROM messages WHERE session_id IN ({','.join('?' * len(chain))})", chain)}
    end = moment.engine._dag.coverage_end(moment.frontier())
    gone = {i for i in rows if end is not None and i <= end}
    eligible, out = gone & tail, rows - gone - tail
    named = set().union(*(case.get(key, []) for key in ("sources", "old", "new", "rule")))
    result = dict(tokens=shown.tokens(), tail_fitted=len(tail), tail_left=found.left["tail"],
                  summaries_placed=len(found.nodes), summaries_left=found.left["summaries"],
                  eligible_but_in_prompt=len(eligible), out_but_not_eligible=len(out),
                  touches_case=bool(named & (eligible | out)))
    for key in ("sources", "old", "new", "rule"):
        if key in case:
            result[key + "_in_tail"] = len(set(case[key]) & tail)
    if "answer" in case:
        def normalize(text):
            return " ".join(text.casefold().split())

        rendered = normalize(shown.user)
        result["answer_in_prompt"] = any(normalize(a) in rendered
                                         for a in [case["answer"], *case.get("answer_alt", [])])
        result["out_of_prompt"] = not (named & tail or result["answer_in_prompt"])
    if "rule" in case:
        result["rule_in_prompt"] = case["rule_in_prompt"]
    return result


def totals(cases):
    cohorts = {}
    for cohort in COHORTS:
        rows = [r for r in cases if r["cohort"] == cohort]
        cohorts[cohort] = {"cases": len(rows), "refused": sum("reason" in r for r in rows),
                           "differences": sum(bool(r.get("eligible_but_in_prompt") or r.get("out_but_not_eligible")) for r in rows),
                           "flagged": sum(r.get("touches_case", False) for r in rows),
                           **{k: sum(r.get(k, 0) for r in rows) for k in SCORING}}
    return {"cohorts": cohorts, "differences": sum(c["differences"] for c in cohorts.values()),
            "flagged_cases": [r["case"] for r in cases if r.get("touches_case")]}


def interrupt(*_):
    raise KeyboardInterrupt


def run(args):
    from .chain import fixed_counter, tool_lists

    cases = cases_from(args.cases)
    if args.limit is not None and args.limit < 0:
        raise RehearsalError("the moment limit must be a nonnegative integer")
    work, out = (p.parent.resolve() / p.name for p in (args.work, args.out))
    for path in (work, out):
        asof.refuse_output(path, resolve_leaf=False)
        asof.refuse_source_output(path, args.store, args.payloads)
        if path.exists() or path.is_symlink():
            raise RehearsalError("the output folder already exists")
    asof.refuse_source_output(work, out / "stage0.json", out)
    record = {"options": {"carry_vectors": args.carry_vectors, "window": prompt.WINDOW,
                          "answers": prompt.ANSWERS, "reserve": prompt.RESERVE}, "repaired_summaries": "unknown",
              "moments": [], "cases": [], "ordinary": []}
    if args.limit is not None:
        record["options"]["limit"] = args.limit
    with asof.new_output(out), fixed_counter(offline=True) as counter, source_store(args.store) as (conn, _):
        record["counter"] = counter
        members, ordinary = {}, {}
        for i, case in enumerate(cases):
            members.setdefault(case["turn"], []).append(i)
        if args.sample:
            sample = checked_sample(conn, cases, args)
            record.update(sample=sample, sample_sha256=sample["sha256"])
            ordinary = {group[0]: group for group in sample["groups"]}

        def visit(folder, counts):
            turn = counts["turn"]
            entry = {k: counts[k] for k in ("turn", "build_seconds")}
            if folder is None:
                entry["reason"] = counts["reason"]
            else:
                entry.update(verify_seconds=counts["verify_seconds"], store_bytes=counts["bytes"])
            record["moments"].append(entry)
            for i in ordinary.get(turn, []):
                values = source_turn(conn, i)
                record["ordinary"].append(dict(turn=i, moment=turn, **values,
                                               **({"reason": entry["reason"]} if folder is None else {})))
            with ExitStack() as stack:
                if folder is not None and turn in members:
                    moment = prompt.Moment.from_folder(folder)
                    with clock.at(moment.t_time):
                        stack.enter_context(moment)
                    tools = tool_lists(moment)
                for i in members.get(turn, []):
                    case = cases[i]
                    values = source_turn(conn, turn)
                    if folder is None:
                        values["reason"] = entry["reason"]
                    else:
                        query = case.get("question")
                        if query is None:
                            query, = conn.execute("SELECT content FROM messages WHERE store_id = ?", (turn,)).fetchone()
                        values.update(visit_case(moment, tools, case, query or ""))
                    record["cases"].append(dict(case=i, cohort=case["cohort"], turn=turn, moment=turn, **values))

        turns = list(dict.fromkeys([*members, *ordinary]))[:args.limit]
        record["index_seconds"] = asof.each_moment(args.store, args.payloads, turns, work, visit,
                                                   carry_vectors=args.carry_vectors, source_conn=conn, remove_work=True)
        record["totals"] = totals(record["cases"])
        read.validate(record, PUBLIC, "stage0.json")
        (out / "stage0.json").write_text(json.dumps(record, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return record
