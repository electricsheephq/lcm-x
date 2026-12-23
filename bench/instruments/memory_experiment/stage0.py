"""The count-only frame. Private inputs stay in memory; no reader is run."""

import json
import os
import random
import re
from contextlib import ExitStack
from hashlib import sha256
from itertools import groupby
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
REASONS = (*asof.REASONS, *prompt.CASE_REASONS, *prompt.ARM_REASONS, "after_boundary")
SIZES = dict.fromkeys(("tokens", "tail_fitted", "tail_left", "summaries_placed", "summaries_left"), int)
DIFFERENCES = {"eligible_but_in_prompt": int, "out_but_not_eligible": int, "touches_case": bool}
TIME = {"turns_until_compacted": int, "open": bool, "embedded": bool}
SCORING = {"sources_in_tail": int, "old_in_tail": int, "new_in_tail": int, "answer_in_prompt": bool,
           "answer_in_query": bool, "out_of_prompt": bool, "rule_in_tail": int, "rule_in_prompt_declared": bool}
OPTIONS = {"row": int, "first": int, "seed": int, "count?": int, "groups?": int, "group_size?": int,
           "keep_out": [[int]], "excluded_count": int, "excluded_sha256": read.keyed_hash}
SET_ASIDE = dict.fromkeys(("first", "keep_out", "cases", "exclude"), int)
SAMPLE = {"mode": ("independent", "groups"), "options": OPTIONS, "population": int, "set_aside": SET_ASIDE,
          "turns": [int], "groups": [[int]], "sha256": read.keyed_hash}
WANTED = ("sources", "old", "new", "rule")
FITTED = {"reason?": REASONS, "said_in_prompt?": [WANTED], **{k + "?": v for k, v in {**SIZES, **DIFFERENCES, **SCORING}.items()}}  # what one fitted prompt holds
PUBLIC = {"options": {"carry_vectors": bool, "limit?": int, "window": int, "answers": int, "reserve": int,
                      "vectors?": ("local", "voyage")},
          "counter": ("exact", "estimate"), "sample?": SAMPLE, "sample_sha256?": read.keyed_hash,
          "repaired_summaries": ("unknown",), "index_seconds": read.number,
          "moments": [{"turn": int, "build_seconds": read.number, "verify_seconds?": read.number,
                       "store_bytes?": int, "reason?": REASONS}],
          "cases": [{"case": int, "cohort": COHORTS, "turn": int, "moment": int, **FITTED,
                     **{k + "?": v for k, v in TIME.items()}}],
          "ordinary": [{"turn": int, "moment": int, "reason?": REASONS, **TIME}],
          "totals": {"cohorts": {c: {"cases": int, "refused": int, "differences": int, "flagged": int,
                                    **dict.fromkeys(SCORING, int)} for c in COHORTS},
                     "differences": int, "flagged_cases": [int]}}

# The record so far, on disk after each rebuild: it never passes for a finished one, nor a finished one for it. ``cases``: how
# many of all rebuilds hold cases; they come first.
PARTIAL = {**{key: rule for key, rule in PUBLIC.items() if key != "index_seconds"}, "index_seconds?": read.number,
           "complete": lambda v: v is False, "rebuilds": {"done": int, "of": int, "cases": int}}
STOPPED = []  # a stop came: raised inside a search of the product it can be taken for the search's own error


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


def cases_from(path, *, optional_questions=False, digest=None):
    common = {"id": str, "cohort": COHORTS, "turn": int, "opening": ("person", "automated"), "derived?": DERIVED}
    cases = []
    with path.open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            if digest is not None:
                digest.update(raw)
            try:
                case = json.loads(raw, object_pairs_hook=unique)
            except (ValueError, RecursionError):
                raise RehearsalError(f"cases line {line} JSON invalid") from None
            cohort = case.get("cohort") if isinstance(case, dict) else None
            schema = {**common, **(FORMS[cohort] if isinstance(cohort, str) and cohort in FORMS else {})}
            if optional_questions and cohort == "no_answer":
                schema["question?"] = schema.pop("question")
            form(case, schema, line)
            for key in ("answer", "stale_answer", "answer_alt"):
                if key in case and any(not a.strip() for a in (case[key] if key == "answer_alt" else [case[key]])):
                    raise RehearsalError(f"cases line {line} {key} empty")
            cases.append(case)
    if not cases:
        raise RehearsalError("cases line 1 row missing")
    return cases


def arguments(commands):
    from . import stage0_arms

    sample = commands.add_parser("stage0-sample")
    measure = commands.add_parser("stage0")
    for parser in (sample, measure):
        for name in ("store", "cases", "out"):
            parser.add_argument(f"--{name}", required=True, type=Path)
        parser.add_argument("--keep-out", type=Path)
        parser.add_argument("--ordinary-exclude", type=Path)
    for name in ("row", "first", "seed", "count", "groups", "group-size"):
        sample.add_argument(f"--ordinary-{name}", type=int, required=name in ("row", "first", "seed"))
    sample.add_argument("--payloads", type=Path, required=True)
    for name in ("payloads", "work", "rule"):
        measure.add_argument(f"--{name}", type=Path, required=True)
    measure.add_argument("--sample", type=Path)
    measure.add_argument("--carry-vectors", action="store_true")
    measure.add_argument("--limit", type=int)
    measure.add_argument("--allow-estimate", action="store_true")
    stage0_arms.arguments(measure)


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


def sample_options(args):
    options = {name: getattr(args, "ordinary_" + name) for name in ("row", "first", "seed", "count", "groups", "group_size")}
    options = {name: value for name, value in options.items() if value is not None}
    options.update(keep_out=ranges(args.keep_out))
    return options


def excluded_rows(conn, options, path):
    if path is None:
        return []
    try:
        with path.open(encoding="utf-8", newline=None) as stream:
            patterns = [re.compile(line.removesuffix("\n")) for line in stream if line.strip()]
    except (ValueError, re.error, OverflowError):
        raise RehearsalError("ordinary exclude invalid") from None
    return [i for i, text in conn.execute(
        "SELECT store_id, content FROM messages WHERE session_id = ? AND role = 'user' ORDER BY store_id",
        (session(conn, options["row"]),)) if any(p.search(text or "") for p in patterns)]


def digest_ids(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def draw_groups(runs, g, k, rng):
    capacity = sum(len(run) // k for run in runs)
    if capacity < g:
        raise RehearsalError(f"ordinary group capacity too small: {capacity}")
    groups = []
    for remaining in range(g - 1, -1, -1):
        # Draw from windows that leave room for every remaining group.
        candidates = [(i, start) for i, run in enumerate(runs) for start in range(len(run) - k + 1)
                      if capacity - len(run) // k + start // k + (len(run) - start - k) // k >= remaining]
        i, start = rng.choice(candidates)
        run = runs.pop(i)
        groups.append(run[start:start + k])
        left, right = run[:start], run[start + k:]
        capacity += len(left) // k + len(right) // k - len(run) // k
        runs.extend((left, right))
    return sorted(groups)


def draw(conn, cases, options, exclude_path=None):
    excluded = excluded_rows(conn, options, exclude_path)
    options = {**options, "excluded_count": len(excluded), "excluded_sha256": digest_ids(excluded)}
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
    case_turns, excluded = {case["turn"] for case in cases}, set(excluded)
    population, rows, aside = [], [], dict.fromkeys(SET_ASIDE, 0)
    for (i,) in conn.execute("SELECT store_id FROM messages WHERE session_id = ? AND role = 'user' ORDER BY store_id",
                             (session(conn, options["row"]),)):
        rows.append(i)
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
    if independent and len(population) < g:
        raise RehearsalError(f"ordinary population too small: {len(population)}")
    rng = random.Random(options["seed"])
    if independent:
        groups = [[i] for i in sorted(rng.sample(population, g))]
    else:
        eligible = set(population)
        runs = [list(run) for keep, run in groupby(rows, key=eligible.__contains__) if keep]
        groups = draw_groups(runs, g, k, rng)
    turns = [i for group in groups for i in group]
    return {"mode": "independent" if independent else "groups", "options": options, "population": len(population),
            "set_aside": aside, "turns": turns, "groups": groups,
            "sha256": digest_ids(groups)}


def sample_command(args):
    cases = cases_from(args.cases)
    out = args.out.parent.resolve() / args.out.name
    asof.refuse_output(out, resolve_leaf=False)
    asof.refuse_source_output(out, args.store, args.payloads)
    with source_store(args.store) as (conn, _):
        sample = draw(conn, cases, sample_options(args), args.ordinary_exclude)
    read.validate(sample, SAMPLE, "sample")
    with private_file(out) as stream:
        json.dump(sample, stream, indent=1, sort_keys=True)


def checked_sample(conn, cases, args):
    try:
        sample = json.loads(args.sample.read_bytes(), object_pairs_hook=unique)
        read.validate(sample, SAMPLE, "sample")
        if args.keep_out and ranges(args.keep_out) != sample["options"]["keep_out"]:
            raise ValueError
        if draw(conn, cases, sample["options"], args.ordinary_exclude) != sample:
            raise ValueError
    except (ValueError, RehearsalError, RecursionError):
        raise RehearsalError("ordinary sample mismatch") from None
    return sample


def source_turn(index, turn):
    conn = index.conn
    row = conn.execute("SELECT session_id, ingested_at FROM messages WHERE store_id = ?", (turn,)).fetchone() \
        if asof.sqlite_int(turn) else None
    if row is None:
        return {}
    session_id, written = row
    written = index.time(turn, written)
    end = min((published for _, kind, published, leaves, _ in index.nodes.values()
               if kind == "messages" and written < published < asof.LATE
               and any(store_id == turn for store_id, *_ in leaves)), default=None)
    # Moment.chain walks predecessor links backward; here follow every successor, once.
    chain, pending = {session_id}, [session_id]
    while pending:
        parent = pending.pop()
        for child, predecessor in index.links.items():
            if predecessor == parent and child not in chain:
                chain.add(child)
                pending.append(child)
    count = sum(end is None or index.time(store_id, at) <= end for store_id, at in conn.execute(
        f"SELECT store_id, ingested_at FROM messages WHERE session_id IN ({','.join('?' * len(chain))}) "
        "AND role = 'user' AND store_id > ?", (*chain, turn)))
    # Does the row have a usable vector under the active chunk profile?
    embedded = {"lcm_embedding_profile", "lcm_chunk_meta", "lcm_chunk_vectors"} <= index.tables and conn.execute(
        "WITH profile AS (SELECT identity_hash, dim, dtype FROM lcm_embedding_profile "
        "WHERE active = 1 AND archived_at IS NULL AND task IN ('chunk', 'chunk+prefix') "
        "ORDER BY registered_at DESC, identity_hash DESC LIMIT 1) "
        "SELECT 1 FROM lcm_chunk_meta m JOIN lcm_chunk_vectors v USING (chunk_id, identity_hash) "
        "JOIN profile p ON p.identity_hash = m.identity_hash WHERE m.store_id = ? AND m.archived = 0 "
        "AND typeof(v.vec) = 'blob' AND length(v.vec) = CASE WHEN p.dtype = 'int8' THEN p.dim + 4 ELSE p.dim * 4 END "
        "LIMIT 1", (turn,)).fetchone() is not None
    return dict(turns_until_compacted=count, open=end is None, embedded=embedded)


def visit_case(moment, tools, case, query, *, said=False):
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
    named = set().union(*(case.get(key, []) for key in WANTED))
    result = dict(tokens=shown.tokens(), tail_fitted=len(tail), tail_left=found.left["tail"],
                  summaries_placed=len(found.nodes), summaries_left=found.left["summaries"],
                  eligible_but_in_prompt=len(eligible), out_but_not_eligible=len(out),
                  touches_case=bool(named & (eligible | out)))
    for key in WANTED:
        if key in case:
            result[key + "_in_tail"] = len(set(case[key]) & tail)

    def words(ids):  # a row without text (only a tool call, say) has none to compare
        return {(row["role"], row["content"]) for i in ids if asof.sqlite_int(i) and (row := moment.engine._store.get(i))
                and (row["content"] or "").strip()}

    if said:
        held = words(tail) | {("user", case["question"])}
        if kinds := [key for key in WANTED if key in case and words(case[key]) & held]:
            result["said_in_prompt"] = kinds  # the row itself or another one with the same words
    if "answer" in case:
        def normalize(text):
            return " ".join(text.casefold().split())

        rendered = normalize("\n\n".join(shown.sections[k] for k in ("summaries", "extra", "tail") if shown.sections[k]))
        answers = [normalize(a) for a in [case["answer"], *case.get("answer_alt", [])]]
        result["answer_in_prompt"] = any(a in rendered for a in answers)
        result["answer_in_query"] = any(a in normalize(case["question"]) for a in answers)
        result["out_of_prompt"] = not (named & tail or result["answer_in_prompt"])
    if "rule" in case:
        result["rule_in_prompt_declared"] = case["rule_in_prompt"]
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


def save_partial(path, record, schema, **rebuilds):
    """The counts of the rebuilds done, checked as the finished record is, whole on disk before the next one begins."""
    so_far = {**record, "totals": totals(record["cases"]), "complete": False, "rebuilds": rebuilds}
    read.validate(so_far, {**PARTIAL, **schema}, path.name)
    with prompt.whole(path) as stream:
        stream.write(json.dumps(so_far, sort_keys=True) + "\n")  # on one line: written after every rebuild
        stream.flush()
        os.fsync(stream.fileno())


def interrupt(*_):
    STOPPED.append(True)
    raise KeyboardInterrupt


def run(args, guard=None):
    from .chain import fixed_counter, tool_lists
    from . import stage0_arms

    STOPPED.clear()
    digest = sha256()
    cases = cases_from(args.cases, optional_questions=args.arms, digest=digest)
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
    complete, partial = out / "stage0.json", out / "partial.json"
    with fixed_counter(None if args.allow_estimate else "exact", offline=True) as counter, \
            asof.new_output(out, completed=complete, partial=partial), ExitStack() as source_stack, ExitStack() as arm_stack:
        conn, _ = source_stack.enter_context(source_store(args.store))
        record["counter"] = counter
        members, ordinary = {}, {}
        for i, case in enumerate(cases):
            members.setdefault(case["turn"], []).append(i)
        sample = None
        if args.sample:
            sample = checked_sample(conn, cases, args)
            record.update(sample=sample, sample_sha256=sample["sha256"])
            ordinary = {group[0]: group for group in sample["groups"]}

        arms = stage0_arms.Arms(args, conn, counter, cases, sample, arm_stack) if args.arms else None
        if arms:
            record["arms"] = arms.record
            arms.record["cases_sha256"] = digest.hexdigest()  # of the bytes that were read
            record["options"]["vectors"] = args.vectors
            groups = {i: g for g, group in enumerate(ordinary.values()) for i in group}
        ungrouped = iter(())
        individual = False

        index = None

        def make_index(conn, payloads):
            nonlocal index
            index = asof.Index(conn, payloads, guard_sources=True)
            return index

        def visit(folder, counts):
            turn = counts["turn"]
            if individual:
                arms.visit(folder, turn, [(dict(turn=turn, moment=turn, group=next(ungrouped), ungrouped=True), None)],
                           counts.get("reason"))
                return
            entry = {k: counts[k] for k in ("turn", "build_seconds")}
            if folder is None:
                entry["reason"] = counts["reason"]
            else:
                entry.update(verify_seconds=counts["verify_seconds"], store_bytes=counts["bytes"])
            record["moments"].append(entry)
            after = bool(arms and arms.boundary is not None and folder is not None and
                         prompt.Moment.from_folder(folder).t_time >= arms.boundary)
            for i in ordinary.get(turn, []):
                values = source_turn(index, i)
                record["ordinary"].append(dict(turn=i, moment=turn, **values,
                                               **({"reason": entry["reason"]} if folder is None else {})))
            with ExitStack() as stack:
                if folder is not None and turn in members and not after:
                    moment = prompt.Moment.from_folder(folder)
                    with clock.at(moment.t_time):
                        stack.enter_context(moment)
                    tools = tool_lists(moment)
                for i in members.get(turn, []):
                    case = cases[i]
                    values = source_turn(index, turn)
                    if folder is None:
                        values["reason"] = entry["reason"]
                    elif after:
                        values["reason"] = "after_boundary"
                    else:
                        query = case.get("question")
                        if query is None:
                            query, = conn.execute("SELECT content FROM messages WHERE store_id = ?", (turn,)).fetchone()
                        values.update(visit_case(moment, tools, case, query or "", said=args.arms))
                    record["cases"].append(dict(case=i, cohort=case["cohort"], turn=turn, moment=turn, **values))
            if arms:
                entries = [(dict(case=i, turn=turn, moment=turn), cases[i]) for i in members.get(turn, [])]
                entries.extend((dict(turn=i, moment=turn, group=groups[i], ungrouped=False), None) for i in ordinary.get(turn, []))
                arms.visit(folder, turn, entries, counts.get("reason"))

        turns = list(dict.fromkeys([*members, *ordinary]))[:args.limit]  # the cases first: a cut costs the least
        extra = [(i, groups[i]) for group in list(ordinary.values())[:args.ungrouped] if group[0] in turns for i in group] \
            if arms and arms.local and args.ungrouped else []
        done, schema = 0, {"arms": stage0_arms.PUBLIC} if arms else {}

        def rebuilt(folder, counts):
            nonlocal done
            visit(folder, counts)
            if STOPPED:
                raise KeyboardInterrupt
            done += 1
            if guard is not None:
                guard.check()
            save_partial(partial, record, schema, done=done, of=len(turns) + len(extra), cases=sum(t in members for t in turns))

        record["index_seconds"] = asof.each_moment(args.store, args.payloads, turns, work, rebuilt,
                                                   carry_vectors=args.carry_vectors, source_conn=conn, remove_work=True,
                                                   index_factory=make_index)
        if extra:
            individual = True
            ungrouped = iter(g for _, g in extra)
            asof.each_moment(args.store, args.payloads, [i for i, _ in extra], work, rebuilt,
                             carry_vectors=True, source_conn=conn, remove_work=True, index_factory=make_index)
        record["totals"] = totals(record["cases"])
        read.validate(record, {**PUBLIC, **schema}, "stage0.json")
        try:
            arm_stack.close()
            source_stack.close()  # prove the original copy is unchanged before publishing
            if guard is not None:
                guard.check()
        except Exception:
            partial.unlink(missing_ok=True)  # no cut: the run's own proofs refuse its counts
            raise
        pending = out / "stage0.pending"
        with private_file(pending) as stream:
            stream.write(json.dumps(record, sort_keys=True, indent=1) + "\n")
        args._stage0_publishing = complete
        pending.replace(complete)
        partial.unlink(missing_ok=True)
    return record
