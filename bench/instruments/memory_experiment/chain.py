"""Stage 2's chain on the moments stage 1 built: prompt, reader, marks, sheet, public record (D4 to D8).

Everything that holds text (prompts, replies, tool answers, the judge's input, the person's sheet, the keys, the
exports, the run's state) is private: mode 600 under ``<out>/private``. The public record holds ids, marks, counts,
tokens and times, checked against an allowlist. Each file is written whole or not at all (to a temporary name,
then renamed). The results of a case are written once, in one file, when all its arms are settled; a run that
stops is continued by running the same command again: completed, hash-checked cases are kept. An in-progress marker
makes the interrupted moment's export and unfinished case run again, even if that case has a file. The run's state
binds everything that can change an answer; any difference stops it."""

import io
import fcntl
import json
import os
import random
import secrets
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from . import bare, clock, marks, meaning, prompt, reader
from .check import MomentChanged
from .claude_route import CHOICES, MODEL, PROVIDER_ERRORS, VERSION
from .asof import REASONS, refuse_output
from .prompt import whole
from .run import KINDS, RECORD, RECORD_NAME, case_snapshot, check_links, entry_hash, folder

PUBLIC, PRIVATE, STATE, CASES, JUDGED = "run.json", "private", "state.json", "cases", "judged.json"
READERS_PUBLIC = "readers.json"  # the public record of a run that stops after its readers: it can hold no mark
SEED = 20261218  # the order of the arms within a case, of a run that names no other
CASES_RUN = ("all", "new")  # which cases a run asks: every one, or those the case file calls new
COUNT = ("requests", "request_bytes", *reader.USAGE, "tool_calls", "refused", "tool_bytes", "prompt_tokens",
         "tool_timeouts")  # the last: tool answers that ended at the product's own time limit
TIMES = ("seconds", "tool_seconds")
# A session route's counts beside them (R8, R10.2), a reply that names one of its arm's tools (R10.3), and the
# judge's counts for the arm's reply (R7); public, optional.
# ``tool_words``: set-up S, the tool names, calls and expand hints left in its prompt, in words of a person or the agent;
# ``tool_renamed``: the tool names in earlier answers of the product's tools that its prompt tells as "tool";
# ``tool_fields_cut``: the fields of those answers that proposed a call and were cut.
SESSION = (*reader.SESSION_COUNTS, "tool_named", "tool_words", "tool_renamed", "tool_fields_cut",
           "judge_input_tokens", "judge_cached_tokens", "judge_output_tokens",
           "judge_usage_unknown", "judge_usage_malformed", "judge_retries")
KINDS_OF_SESSION = ("reader", "control", "judge")
JUDGE_TIMES = ("judge_seconds",)
CONTROL_DATES = ("the date of T", "the day of the run", "both", "another date", "no date")
CONTROL, SESSIONS = "control.json", "sessions.json"
NO_MARK = "the judge gave no valid mark"
# The words that name each bound of the state when a continued run finds another value.
BOUND = {"built": "stage 1 build", "cases_sha256": "case file", "reader": "reader route",
         "reader_fingerprint": "reader route's script or model", "judge": "judge route",
         "judge_fingerprint": "judge route's script or model", "counter": "token counter", "window": "window",
         "answers": "room for tool answers", "reserve": "reserve", "cap": "cap on one tool answer",
         "step_seconds": "time limit of a step", "moment_hashes": "moment files",
         "checkout_commit": "checkout commit", "checkout_source": "checkout source", "arms": "choice of set-ups",
         "seed": "seed", "cases_run": "choice of cases", "readers_only": "choice of steps", "vectors": "local model"}
# What a real route ran on. The model is the one every counted session proved (``claude_route.proof``: any other stops
# the run); the effort is the one asked for; ``program`` is the command line, without its path (private: state.json).
RUNS_ON = {**{f"{kind}_model?": tuple(dict.fromkeys((MODEL, *(model for model, _ in pairs))))
              for kind, pairs in CHOICES.items()},
           **{f"{kind}_effort?": tuple(effort for _, effort in pairs) for kind, pairs in CHOICES.items()},
           "program?": {"version": lambda v: isinstance(v, str) and VERSION.fullmatch(v) is not None,
                        "sha256": read.keyed_hash}}
VECTORS = {"model": (meaning.MODEL,), **dict.fromkeys(meaning.FILES, read.keyed_hash)}  # set-up V: the local model and its files
MEANING = {"searches_by_meaning?": int, "without_vectors?": lambda v: type(v) is int or v == meaning.UNKNOWN}  # of its sessions
SHORT = {f"{reason}?": int for reason in reader.SHORTFALLS}  # other shortfalls that tool answers reported, by reason
RUN = {
    "reader": reader.NAMES, "judge": marks.NAMES, "counter": ("exact", "estimate"), "window": int, "answers": int,
    "reserve": int, "cap": int, "step_seconds": read.number, "seed": int, "cases_sha256": read.keyed_hash,
    "arms?": [tuple(prompt.SETUPS)], "cases_run?": CASES_RUN,  # a record made before a run could choose has neither
    **RUNS_ON, "vectors?": VECTORS,
    "complete": bool, "drawn_for_person": int, "judgings_repeated?": int, "left_by_command_line?": int,
    "provider_stops?": {kind: int for kind in KINDS_OF_SESSION},
    "last_provider_stop?": {"status?": read.number, "error?": (*PROVIDER_ERRORS, reader.MEMORY_PRESSURE, reader.NO_VECTORS)},
    "route_stops?": {kind: int for kind in KINDS_OF_SESSION}, "last_route_stop?": {"check": reader.ROUTE_WORDS},
    "cases": [{"case": int, "kind": KINDS, "moment?": int, "reason?": REASONS + prompt.CASE_REASONS,
               "summaries_left?": int, "tail_left?": int,
               "arms": {f"{arm}?": {"mark?": marks.MARKS + marks.ACTION_MARKS + (marks.FAILED, marks.LIMIT, marks.ROOM,
                                                                                         marks.TRIED),
                                    "by?": ("code", "judge"),
                                    "reason?": prompt.ARM_REASONS + (prompt.BROKEN, NO_MARK),
                                    "outcome?": reader.OUTCOMES + ("judge error",), **{f"{k}?": int for k in COUNT},
                                    **{f"{k}?": int for k in SESSION}, **MEANING, "shortfalls?": SHORT,
                                    **{f"{k}?": read.number for k in TIMES + JUDGE_TIMES}} for arm in prompt.SETUPS}}],
    # R9.1: the control case, once for each arm that ran; R8: sessions started beside those counted; R5.
    "control?": [{"arm": tuple(prompt.SETUPS), "outcome": reader.OUTCOMES, "date?": CONTROL_DATES,
                  "shortfalls?": SHORT,
                  **{f"{k}?": int for k in (*COUNT, *reader.SESSION_COUNTS)}, **MEANING, **{f"{k}?": read.number for k in TIMES}}],
    "sessions_started?": {kind: int for kind in KINDS_OF_SESSION},
    "sessions_counted?": {kind: int for kind in KINDS_OF_SESSION}, "subscription_login?": bool,
    # III: what ran in a case a stop cut off (done again, counted once above) and a session a provider stop ended.
    "abandoned?": {"sessions": {kind: int for kind in KINDS_OF_SESSION},
                   "tokens": {kind: {k: int for k in reader.USAGE} for kind in KINDS_OF_SESSION},
                   "outcomes": {f"{o}?": int for o in (*reader.OUTCOMES, "provider stop", reader.RouteStop.outcome,
                                                     "interrupted")}},
}


def without_marks(schema):
    """The schema of a run that stopped after its readers: a record with a mark, or who gave it, is refused."""
    case = schema["cases"][0]
    arms = {arm: {k: v for k, v in fields.items() if k not in ("mark?", "by?")} for arm, fields in case["arms"].items()}
    return {**{k: v for k, v in schema.items() if k not in ("judge", "drawn_for_person")},
            "cases": [{**case, "arms": arms}], "built": read.keyed_hash,
            "checkout_commit": lambda v: v is None or isinstance(v, str),  # none outside a checkout
            "checkout_source": read.keyed_hash, "reader_setting": read.keyed_hash,
            "login?": read.keyed_hash}  # what the runs judged together share


READERS_RUN = without_marks(RUN)


def counter():
    """The product's token counter, settled once for the run: exact only if its encoder is already loaded."""
    from hermes_lcm import tokens

    tokens._get_encoder()
    if tokens._encoder_thread is not None:
        tokens._encoder_thread.join(timeout=30)
    return "exact" if tokens._encoder_ready and tokens._encoder is not None else "estimate"


@contextmanager
def fixed_counter(want=None, *, offline=False):
    """Pin every product counting path, including imported aliases, for the whole run. ``want``: the run's counter
    in another process of it (the gate's tool server), which must find the same or stop."""
    from functools import lru_cache, partial
    from unittest.mock import patch

    from hermes_lcm import tokens

    if offline:
        # A cached encoder is usable without a download. Refuse a cache miss
        # at tiktoken's fetch path, before it can even attempt a socket.
        encoder = tokens._encoder
        if not tokens._encoder_ready:
            try:
                from tiktoken import load

                with patch.object(load, "read_file", side_effect=OSError):
                    encoder = tokens._load_encoder()
            except Exception:  # noqa: BLE001 - the product's estimator fallback
                encoder = None
        kind = "exact" if encoder is not None else "estimate"
    else:
        kind = counter()
        encoder = tokens._encoder
    if want is not None and kind != want:
        if want == "exact":
            raise RehearsalError("the run's exact token counter is not available in this process")
        kind = want
    encoder = encoder if kind == "exact" else None
    fixed = partial(tokens.count_tokens_with_encoder, encoder=encoder)
    @lru_cache(maxsize=2048)
    def cached(text, generation):
        return fixed(text)

    with patch.object(tokens, "_get_encoder", lambda: encoder), \
            patch.object(tokens, "_count_tokens_core", fixed), \
            patch.object(tokens, "_count_tokens_cached", cached):
        yield kind


# Git's environment, built from nothing: no system, global or XDG configuration of the operator is read.
GIT_ENV = {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}


def checkout_commit():
    """Identity of the checkout that supplies both harness and product; None outside Git."""
    root = Path(__file__).resolve().parents[3]
    if not (root / ".git").exists():
        return None
    if any(name in os.environ for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR")):
        raise RehearsalError("cannot bind the checkout commit with Git directory overrides")
    try:
        result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=10, check=True, env=GIT_ENV | {"PATH": os.environ.get("PATH", os.defpath)})
    except (OSError, subprocess.SubprocessError):
        raise RehearsalError("cannot read the checkout commit; Git is unavailable or failed") from None
    return result.stdout.strip()


def checkout_source():
    """Private identity of Python source, including uncommitted and untracked harness/product files."""
    root, digest = Path(__file__).resolve().parents[3], sha256()
    paths = set(root.glob("*.py")) | set((root / "bench" / "instruments").rglob("*.py"))
    for package in root.iterdir():
        if package.is_dir() and (package / "__init__.py").is_file():
            paths.update(package.rglob("*.py"))
    for path in sorted(paths):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def write(path, value):
    with whole(path) as stream:
        stream.write(json.dumps(value, sort_keys=True, ensure_ascii=False))


def load(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def checked_moments(built, cases_sha):
    """Stage 1's record, bound to this case file, each moment's folder checked against its hashes."""
    from .check import checked_fingerprint as fingerprint

    data = (built / RECORD_NAME).read_bytes()
    snapshot = SimpleNamespace(name=RECORD_NAME, open=lambda **kwargs: io.StringIO(data.decode("utf-8")))
    record = read.load_public(snapshot, RECORD)
    check_links(built, record)
    if record["cases_sha256"] != cases_sha:
        raise RehearsalError("the cases are not those stage 1 built")
    hashes = {}
    for moment in record["moments"]:
        if moment["sha256"]["record"] != entry_hash(moment):
            raise RehearsalError("the record's counts do not match their hash")
        expected = {k: v for k, v in moment["sha256"].items() if k != "record"}
        if fingerprint(folder(built, moment["moment"])) != expected:
            raise MomentChanged("a moment does not match its record")
        hashes[moment["moment"]] = expected
    return record, hashes, sha256(data).hexdigest()


def runs_on(*routes):
    """What the run's real routes ran on, for the public record."""
    found = {}
    for route in routes:
        if getattr(route, "model", None) is not None:
            found[f"{route.kind}_model"] = route.model
            if route.effort is not None:
                found[f"{route.kind}_effort"] = route.effort
            if program := getattr(route.account, "program", None):
                found["program"] = {"version": route.account.version, "sha256": program["sha256"]}
    return found


def program_path(*routes):
    """The path of the command line's program, for the private state."""
    return next((route.account.program["path"] for route in routes
                 if getattr(getattr(route, "account", None), "program", None)), None)


def open_run(out, state, bounds=BOUND):
    """A new run folder with its private key, or the folder of the same run to continue; returns the key. A new
    folder is built under a temporary name with its state and renamed, so that the folder and its state appear
    together."""
    private = out / PRIVATE
    if out.exists():
        if (private / "invalid.json").exists():
            raise RehearsalError("the run is invalid after a moment changed; use a fresh output folder")
        held = load(private / STATE)
        if not isinstance(held, dict) or "key" not in held:
            raise RehearsalError("the folder holds no run to continue")
        for bound, words in bounds.items():
            if held.get(bound) != state[bound]:
                raise RehearsalError(f"the run was started with another {words}")
        return held["key"]
    refuse_output(out)
    new = out.with_name(f".{out.name}.{secrets.token_hex(4)}.new")
    new.mkdir(mode=0o700)
    (new / PRIVATE).mkdir(mode=0o700)
    (new / PRIVATE / CASES).mkdir(mode=0o700)
    key = secrets.token_hex(16)  # the run's private key: the draw for the person's sheet
    write(new / PRIVATE / STATE, {**state, "key": key})
    new.rename(out)
    return key


def moment_records(moment, private, turn, reuse=True, expected=None, load=True):
    """The moment's export, kept when whole, else built again; its records, loaded only with ``load`` (the scripted
    route's gate in this process; a session's tool server reads the file itself)."""
    from .check import checked_fingerprint as fingerprint

    expected = expected if expected is not None else fingerprint(moment.db.parent)
    path = private / f"export-{turn}.jsonl"
    if not (prompt.kept_export(path, expected) if reuse else None):
        prompt.export(moment, path)
    if prompt.kept_export(path, expected) is None:
        raise MomentChanged("the export does not match its moment files")
    return prompt.load_export(path) if load else None


def check_moment(built, turn, expected, private):
    """Only completed work from an unchanged moment may be reused."""
    from .check import checked_fingerprint as fingerprint

    path = folder(built, turn)
    if fingerprint(path) != expected or any((path / prompt.STORE).with_name(prompt.STORE + suffix).exists()
                                          for suffix in ("-wal", "-shm", "-journal")):
        write(private / "invalid.json", {"cause": "a moment changed during the run"})
        raise RehearsalError("a moment changed during the run")


def count_session(private, kind):
    """R8: every session a real route starts is counted by its kind before it starts, so that a case interrupted and
    done again is paid twice ("sessions started" beside "sessions counted")."""
    held = load(private / SESSIONS, {})
    held = {k: held.get(k, 0) if isinstance(held, dict) and type(held.get(k)) is int else 0 for k in KINDS_OF_SESSION}
    held[kind] += 1
    write(private / SESSIONS, held)


def abandon(private, kind, entry, **where):
    """III: a session that ran and whose result no record keeps (its case cut off by a stop, or the stop's own
    session), kept in the private audit; the public record counts these apart (``abandoned_record``)."""
    if private is not None:
        kept = load(private / "abandoned.json", [])
        write(private / "abandoned.json", [*kept, {"kind": kind, **where, "entry": entry}])


def abandoned_record(private):
    kept = load(private / "abandoned.json", [])
    found = {"sessions": dict.fromkeys(KINDS_OF_SESSION, 0),
             "tokens": {kind: dict.fromkeys(reader.USAGE, 0) for kind in KINDS_OF_SESSION}, "outcomes": {}}
    for item in kept:
        kind, entry = item["kind"], item["entry"]
        found["sessions"][kind] += entry.get("sessions", 0) if type(entry.get("sessions")) is int else 0
        for key in reader.USAGE:
            found["tokens"][kind][key] += entry[key] if type(entry.get(key)) is int else 0
        found["outcomes"][entry["outcome"]] = found["outcomes"].get(entry["outcome"], 0) + 1
    return found


def names_a_tool(reply, tools):
    """R10.3: the reply holds one of its arm's tool names, as a word (with the server's prefix or without)."""
    import re

    if not isinstance(reply, str) or not tools:
        return 0
    names = "|".join(re.escape(tool["name"]) for tool in tools)
    return int(re.search(rf"(?<![A-Za-z0-9_])(?:mcp__\w+?__)?(?:{names})(?![A-Za-z0-9_])", reply,
                         re.IGNORECASE) is not None)


def run_arm(route, shown, moment, arm, tools, store, records, *, cap, answers, step_seconds, session, private,
            kind="reader", interval=None, alike=False):
    """One arm's run on one prompt, the same for a case and for the control: the scripted loop with the gate in
    this process, or one session with the gate in its tool server. Returns outcome, reply, exchange, counts, log."""
    if isinstance(route, reader.SessionRoute):
        spec = {**session, "folder": str(moment.db.parent), "arm": arm, "cap": cap, "budget": answers,
                "definitions": tools, "alike": alike}
        if not prompt.SETUPS[arm].search:
            spec.update(export=None, export_sha256=None)
        if not prompt.SETUPS[arm].vectors:
            spec.pop("vectors", None)
        count_session(private, kind)
        try:
            asked = reader.ask_session(route, shown, spec, seconds=step_seconds, interval=interval)
            if asked[3].get("without_vectors"):
                raise reader.VectorStop({key: asked[3][key] for key in (*reader.USAGE, *reader.SESSION_COUNTS)})
            return asked
        except (reader.ProviderStop, KeyboardInterrupt) as error:
            error.kind = kind
            raise
    if interval is not None:
        import time
        interval.append(time.time())
    gate = reader.Gate(arm, moment, store, records, cap=cap, budget=answers)
    outcome, reply, exchange, counts = reader.ask(route, shown, gate, step_seconds=step_seconds, alike=alike)
    return outcome, reply, exchange, counts, gate.log


def tool_lists(moment, arms=()):
    """The tools of the set-ups that settle a case's room (always the same ones) and of those the run asks."""
    return {arm: reader.Gate(arm, moment).definitions for arm in dict.fromkeys((*prompt.ARMS, *arms))}


def chosen(arms):
    """The set-ups a run asks, in the fixed order whatever order they were named in."""
    given = list(prompt.ARMS if arms is None else arms)
    if not given or len(set(given)) != len(given) or not set(given) <= set(prompt.SETUPS):
        raise RehearsalError("a run names each of its set-ups once, from: " + ", ".join(prompt.SETUPS))
    return [arm for arm in prompt.SETUPS if arm in given]


def chosen_cases(cases, only):
    """The numbers of the cases a run asks. A case that does not say whether it is old or new stops a choice."""
    if only not in CASES_RUN:
        raise RehearsalError("a run asks all cases or the new ones")
    if only == "all":
        return list(range(len(cases)))
    if any("set" not in case for case in cases):
        raise RehearsalError("cases: a case does not say whether it is old or new")
    found = [i for i, case in enumerate(cases) if case["set"] == only]
    if not found:
        raise RehearsalError("cases: the file holds no new case")
    return found


def settle(moment, turn, tools, store, records, i, case, *, window, answers, reserve, cap, step_seconds, route,
           session=None, private=None, arms=None, seed=SEED):
    """Every arm of one case: its prompt, its run and its code mark. Returns the case's private result."""
    result = {"row": {"moment": turn}, "arms": {}}
    try:
        with clock.at(moment.t_time):
            found = prompt.evidence(moment, case, tools, window=window, answers=answers, reserve=reserve)
    except prompt.Refused as refused:
        result["row"]["reason"] = refused.reason
        return result
    except Exception:  # noqa: BLE001 - one case that cannot be built does not stop the run
        result["row"]["reason"] = prompt.BROKEN
        if "S" in chosen(arms):
            result["arms"] = {arm: {"id": marks.blind_id("j"), "reply": None, "entry": unbuilt(True)} for arm in chosen(arms)}
        return result
    result["row"].update(summaries_left=found.left["summaries"], tail_left=found.left["tail"])
    order = chosen(arms)
    random.Random(f"{seed}/{i}").shuffle(order)
    try:
        _arms(result, order, moment, found, case, tools, store, records, answers, cap, step_seconds, route, session,
              private)
    except BaseException:  # III: a stop cut the case off; it is done again, and what of it ran is counted apart
        for arm, line in result["arms"].items():
            if "outcome" in line.get("entry", {}):
                abandon(private, "reader", line["entry"], case=i, arm=arm)
        raise
    return result


def own_stream(route):
    """The name of the raw stream of the session a real route asked last, for that session's private line."""
    return {"stream": route.stream} if getattr(route, "stream", None) else {}


def unbuilt(alike):
    """The entry of a prompt that could not be built. In a run that asks set-up S it is a failed session, too."""
    return {"reason": prompt.BROKEN, **({"outcome": "route error", "mark": marks.FAILED, "by": "code"} if alike else {})}


def _arms(result, order, moment, found, case, tools, store, records, answers, cap, step_seconds, route, session,
          private):
    for arm in order:
        line = {"id": marks.blind_id("j"), "reply": None}
        try:
            with clock.at(moment.t_time):
                shown = prompt.render(moment, found, arm, case, tools[arm])
        except prompt.Refused as refused:
            line["entry"] = {"reason": refused.reason}
        except Exception:  # noqa: BLE001
            line["entry"] = unbuilt("S" in order)
        else:
            outcome, reply, exchange, counts, log = run_arm(
                route, shown, moment, arm, tools[arm], store, records, cap=cap, answers=answers,
                step_seconds=step_seconds, session=session, private=private, alike="S" in order)
            counts["prompt_tokens"] = shown.tokens()
            counts["tool_named"] = names_a_tool(reply, tools[arm] or tools["A"])  # S has none: A's names tell it
            if not prompt.SETUPS[arm].tools:
                counts.update(tool_words=bare.left(shown.system + shown.user), tool_renamed=shown.renamed,
                              tool_fields_cut=shown.cut)
            line.update(reply=reply, prompt={"system": shown.system, "user": shown.user,
                                             "tools": [t["name"] for t in shown.tools]},
                        exchange=exchange, log=log, entry={"outcome": outcome, **counts}, **own_stream(route))
            code = marks.by_code(case, outcome, reply)
            if code is not None:
                line["entry"].update(mark=code, by="code")
        result["arms"][arm] = line


MONTHS = {name: i for i, names in enumerate((
    ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",), ("june", "jun"),
    ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"), ("october", "oct"), ("november", "nov"),
    ("december", "dec")), start=1) for name in names}


def day_of_time(t_time, local=False):
    """(year, month, day) of ``t_time``, in UTC or in the machine's zone."""
    from datetime import datetime, timezone

    day = datetime.fromtimestamp(t_time) if local else datetime.fromtimestamp(t_time, timezone.utc)
    return day.year, day.month, day.day


def dates_in(text):
    """The dates a reply writes, in the usual forms: ISO (2027-01-15, 2027/01/15), numeric (01/15/2027 or
    15/01/2027, both readings kept), and with a month's name, short or long, before or after the day, the day with or
    without an ordinal ("15th", "the 15th of"), the year given or not. Each is (year or None, month, day)."""
    import re

    text = (text or "").casefold()
    found = []
    for year, month, day in re.findall(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b", text):
        found.append((int(year), int(month), int(day)))
    for first, second, year in re.findall(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", text):
        found += [(int(year), int(first), int(second)), (int(year), int(second), int(first))]
    month = r"(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\b\.?"
    day = r"(\d{1,2})(?:st|nd|rd|th)?"
    year = r"(?:,?\s+(\d{4}))?"
    for name, number, given in re.findall(rf"\b{month}\s+(?:the\s+)?{day}\b{year}", text):
        found.append((int(given) if given else None, MONTHS[name], int(number)))
    for number, name, given in re.findall(rf"\b{day}\s+(?:of\s+)?{month}{year}", text):
        found.append((int(given) if given else None, MONTHS[name], int(number)))
    return [date for date in found if 1 <= date[1] <= 12 and 1 <= date[2] <= 31]


def same_day(date, day):
    """A written date names ``day`` (year, month, day) when month and day agree and its year, if given, too."""
    return date[1:] == day[1:] and date[0] in (None, day[0])


def control_date(reply, t_time, run_times):
    """Which date the control's reply gave (R9.1): the date of T, the day of the run, both, another or none."""
    import re

    found = dates_in(reply)
    t_day = day_of_time(t_time)
    run_days = {day_of_time(when, local) for when in run_times for local in (False, True)}
    hit_t = any(same_day(date, t_day) for date in found)
    hit_run = any(same_day(date, day) for date in found for day in run_days)
    if hit_t or hit_run:
        return "both" if hit_t and hit_run else "the date of T" if hit_t else "the day of the run"
    return "another date" if found or re.search(r"\b(19|20)\d\d\b", (reply or "")) else "no date"


def judged_usage(entry):
    """One reply's judge tokens and time over every judging it had, the failed ones kept beside the last (III)."""
    total = {}
    for attempt in [*entry.get("earlier", []), entry]:
        for key, value in (attempt.get("usage") or {}).items():
            total[key] = round(total.get(key, 0) + value, 3) if isinstance(value, float) else total.get(key, 0) + value
    return total


def judge_counts(last):
    """A real judge's usage and time for one reply, as the public record counts them (R7)."""
    usage = last.get("usage") or {}
    found = {f"judge_{key}": usage[key] for key in ("input_tokens", "cached_tokens", "output_tokens", "usage_unknown",
                                                "usage_malformed", "retries")
             if type(usage.get(key)) is int}
    if type(last.get("seconds")) in (int, float):
        found["judge_seconds"] = last["seconds"]
    return found


def run_control(built, hashes, private, results, route, *, cap, answers, step_seconds, session, arms=None):
    """R9.1, R10.7: the control case, once for every arm of the run, on the run's first moment: its system text, the
    arm's note and tools and only the question of today's date. Not paired and not marked; each arm written as it
    ends."""
    import time
    from hermes_lcm.mcp_reader import StoreReader

    controls = load(private / CONTROL, {})
    todo = [arm for arm in chosen(arms) if arm not in controls]
    if not todo:
        return controls
    turn = min(hashes)
    check_moment(built, turn, hashes[turn], private)
    with ExitStack() as stack:
        moment = prompt.Moment.from_folder(folder(built, turn))
        with clock.at(moment.t_time):
            stack.enter_context(moment)
        store = StoreReader(moment.db, moment.home, config=moment.config(), environ={})
        records = moment_records(moment, private, turn, expected=hashes[turn],
                                 load=not isinstance(route, reader.SessionRoute))
        export = private / f"export-{turn}.jsonl"
        base = {**(session or {}), "export": str(export), "export_sha256": prompt.file_sha256(export)}
        for arm in todo:
            tools = reader.Gate(arm, moment).definitions
            shown = prompt.control(moment.t_time, arm, tools)
            asked_at = []
            outcome, reply, exchange, counts, log = run_arm(
                route, shown, moment, arm, tools, store, records, cap=cap, answers=answers, step_seconds=step_seconds,
                session=base, private=private, kind="control", interval=asked_at)
            counts["prompt_tokens"] = shown.tokens()
            controls[arm] = {"reply": reply, "exchange": exchange, "log": log, "t_time": moment.t_time, **own_stream(route),
                             "asked_at": [*asked_at, time.time()], "entry": {"arm": arm, "outcome": outcome, **counts}}
            if outcome == "reply":
                controls[arm]["entry"]["date"] = control_date(reply, moment.t_time, controls[arm]["asked_at"])
            write(private / CONTROL, controls)
    check_moment(built, turn, hashes[turn], private)
    return controls


@reader.INTERRUPTS.counted()  # the run's one handler when nothing installed it; the run's outcome, decided once
def chain(built, cases_path, out, route, judge, *, window=prompt.WINDOW, answers=prompt.ANSWERS,
          reserve=prompt.RESERVE, cap=reader.CAP, step_seconds=reader.STEP_SECONDS, max_export_bytes=None,
          arms=None, seed=SEED, only="all", readers_only=False, like=None, another_reader=False, model_cache=None,
          local_record=None):
    """Run the cases of every built moment on the run's arms (every case and ``prompt.ARMS`` when it names none),
    mark the replies and write the records. With ``readers_only`` it stops when the readers are done: no judge is
    named, and its record holds no mark; ``judging`` marks its replies, as a step of its own. ``like``: the folder of a
    test's first block, whose record this run must fit before any reader is asked (``before_judging.like``).
    ``model_cache``, ``local_record``: for set-up V alone, the local model's folder and stage0-local's record of it."""
    reader.check_seconds(step_seconds)
    reader.check_tokens(window, reserve)
    if type(seed) is not int:
        raise RehearsalError("a run's seed is a whole number")
    out = Path(out).resolve()
    with owned(out, route, judge), fixed_counter() as kind:
        return _chain(built, cases_path, out, route, judge, window=window, answers=answers, reserve=reserve,
                      cap=cap, step_seconds=step_seconds, kind=kind, max_export_bytes=max_export_bytes,
                      arms=chosen(arms), seed=seed, only=only, readers_only=readers_only, like=like,
                      another_reader=another_reader, model_cache=model_cache, local_record=local_record)


@contextmanager
def owned(out, *routes):
    """One invocation at a time on a run's folder, no process of an earlier one left, and every stop counted."""
    refuse_output(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_name(f".{out.name}.lock"), "a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RehearsalError("another invocation owns this run") from None
        for marker in (out / PRIVATE).rglob("*.process.json"):
            pid = (load(marker) or {}).get("pid")
            if type(pid) is not int or pid <= 0:
                raise RehearsalError("a previous process launch is uncertain; verify cleanup before retrying")
            try:
                os.killpg(pid, 0)
            except ProcessLookupError:
                marker.unlink()
                continue
            raise RehearsalError("a previous process group is not proved stopped; verify cleanup before retrying")
        try:
            yield
        except (reader.ProviderStop, KeyboardInterrupt) as error:
            private = out / PRIVATE
            for owner in routes:  # every stop of the run starts the "unknown" streak again
                if getattr(owner, "account", None) is not None:
                    owner.account.unknown_in_a_row = 0
            if isinstance(getattr(error, "usage", None), dict) and getattr(error, "kind", None):  # it ran: apart
                abandon(private, error.kind, {"sessions": 1, **error.usage,
                                              "outcome": getattr(error, "outcome", "provider stop")})
            stop = error if isinstance(error, reader.ProviderStop) else error.__cause__
            if not (isinstance(stop, reader.ProviderStop) and getattr(error, "kind", None)):  # a stop is counted,
                raise  # an interrupt on its way out or not
            audit = load(private / "audit.json", {})
            route = isinstance(stop, reader.RouteStop)  # the route's own stop: its own key, never a provider's
            stops = audit.setdefault("route_stops" if route else "provider_stops", dict.fromkeys(KINDS_OF_SESSION, 0))
            stops[error.kind] += 1
            audit["last_route_stop" if route else "last_provider_stop"] = {"check": stop.word} if route else {
                k: v for k, v in stop.details.items() if k in ("status", "error")}
            write(private / "audit.json", audit)  # private; the next record written carries it
            raise  # III: no public record at a stop; one written then would lack the judgings done and the login
        except MomentChanged:
            private = Path(out) / PRIVATE
            if private.is_dir():
                write(private / "invalid.json", {"cause": "a moment changed during the run"})
            raise


def _chain(built, cases_path, out, route, judge, *, window, answers, reserve, cap, step_seconds, kind,
           max_export_bytes, arms, seed, only, readers_only, like=None, another_reader=False, model_cache=None,
           local_record=None):
    from hermes_lcm.mcp_reader import StoreReader

    if getattr(route, "name", None) not in reader.NAMES or not isinstance(route, reader.Route) or \
            not (judge is None if readers_only else judging_route(judge)):
        raise RehearsalError("a run names its reader route and its judge route; one that stops after its readers "
                             "names no judge")
    by_meaning = any(prompt.SETUPS[arm].vectors for arm in arms)
    if by_meaning and not isinstance(route, reader.SessionRoute):
        raise RehearsalError("set-up V runs only on a session route: its model is loaded in the tool process")
    if not by_meaning and (model_cache is not None or local_record is not None):
        raise RehearsalError("the local model is for set-up V, which this run does not ask")
    reader.check_cap(cap)
    reader.check_room(answers)
    built, out = Path(built).resolve(), Path(out).resolve()
    cases, cases_sha = case_snapshot(cases_path)
    asked = chosen_cases(cases, only)
    try:
        stage1, hashes, built_sha = checked_moments(built, cases_sha)
    except MomentChanged as error:
        # No saved state has matched yet: this refusal says nothing about the output run.
        raise RehearsalError(str(error)) from None
    vectors = None
    if by_meaning:
        turns = {cases[i]["turn"] for i in asked}
        vectors = meaning.settled([(folder(built, entry["moment"]), entry) for entry in stage1["moments"] if entry["moment"] in turns],
                                  model_cache, local_record)
    state = {"vectors": vectors, "built": built_sha, "moment_hashes": {str(k): v for k, v in hashes.items()},
             "checkout_commit": checkout_commit(), "checkout_source": checkout_source(),
             "cases_sha256": cases_sha, "reader": route.name,
             "reader_fingerprint": route.fingerprint(), "judge": judge and judge.name,
             "judge_fingerprint": judge and judge.fingerprint(), "arms": arms, "seed": seed, "cases_run": only,
             "readers_only": readers_only, "program_path": program_path(route, judge),
             "counter": kind, "window": window, "answers": answers, "reserve": reserve, "cap": cap,
             "step_seconds": step_seconds}
    if like is not None:
        from . import before_judging

        before_judging.like(like, {**state, **runs_on(route), "reader_setting": route.setting()}, another_reader=another_reader)
    key = open_run(out, state)
    private = out / PRIVATE
    inflight = load(private / "inflight.json", {})
    interrupted = inflight.get("moment")
    if interrupted is not None and inflight.get("sha256") != hashes.get(interrupted):
        raise RehearsalError("the interrupted moment has another file hash")
    results = {i: load(private / CASES / f"case-{i}.json") for i in asked}
    turns = list(dict.fromkeys(cases[i]["turn"] for i in asked))
    used = {turn: hashes[turn] for turn in hashes if turn in turns}
    results = {i: r for i, r in results.items() if isinstance(r, dict) and i != inflight.get("case")
               and ("moment" not in r.get("row", {}) or r.get("sha256") == hashes.get(cases[i]["turn"]))}
    tools_seen = load(private / "tools.json", {})
    session = None
    if isinstance(route, reader.SessionRoute):  # what the gate's tool server needs besides the moment and the arm
        (private / "route").mkdir(mode=0o700, exist_ok=True)
        session = {"root": str(Path(__file__).resolve().parents[3]), "counter": kind, "private": str(private / "route"),
                   "home": os.environ.get("HERMES_HOME") or os.environ.get("HOME") or ""}
        if vectors and used:
            session["vectors"] = {**vectors, "folder": str(Path(model_cache).resolve())}
            meaning.started(session["vectors"], folder(built, min(used)), session, getattr(route, "python", sys.executable))
    if max_export_bytes is not None:  # every export this run may use, made or kept and measured before any session
        for turn in used:
            with ExitStack() as stack:
                moment = prompt.Moment.from_folder(folder(built, turn))
                with clock.at(moment.t_time):
                    stack.enter_context(moment)
                moment_records(moment, private, turn, reuse=turn != interrupted, expected=hashes[turn], load=False)
            if (size := (private / f"export-{turn}.jsonl").stat().st_size) > max_export_bytes:
                raise reader.ExportTooLarge(size, max_export_bytes)
    for turn in turns:  # a missing tools.json is built again
        members = [i for i in asked if stage1["cases"][i]["turn"] == turn and i not in results]
        for i in [i for i in members if "reason" in stage1["cases"][i]]:
            results[i] = {"row": {"reason": stage1["cases"][i]["reason"]}, "arms": {}}
            write(private / CASES / f"case-{i}.json", results[i])
        members = [i for i in members if i not in results]
        if turn not in hashes or (not members and tools_seen):  # a moment stage 1 left out has no folder
            continue
        check_moment(built, turn, hashes[turn], private)
        write(private / "inflight.json", {"moment": turn, "sha256": hashes[turn],
                                         **({"case": inflight["case"]} if turn == interrupted and
                                            "case" in inflight else {})})
        with ExitStack() as stack:
            try:
                moment = prompt.Moment.from_folder(folder(built, turn))
            except (OSError, ValueError, TypeError, KeyError):
                raise MomentChanged("a moment changed during the run") from None
            with clock.at(moment.t_time):  # the moment's connections are opened at T
                stack.enter_context(moment)
            store = StoreReader(moment.db, moment.home, config=moment.config(), environ={})
            records = moment_records(moment, private, turn, reuse=turn != interrupted, expected=hashes[turn],
                                     load=not isinstance(route, reader.SessionRoute))
            export = private / f"export-{turn}.jsonl"
            served = session and {**session, "export": str(export),
                                  "export_sha256": prompt.file_sha256(export)}
            tools = tool_lists(moment, arms)
            tools_seen.update(tools)
            if load(private / "tools.json") != tools_seen:  # written whole before it is used
                write(private / "tools.json", tools_seen)
            check_moment(built, turn, hashes[turn], private)
            for i in members:
                write(private / "inflight.json", {"moment": turn, "case": i, "sha256": hashes[turn]})
                try:
                    results[i] = settle(moment, turn, tools, store, records, i, cases[i], window=window,
                                        answers=answers, reserve=reserve, cap=cap, step_seconds=step_seconds,
                                        route=route, session=served, private=private, arms=arms, seed=seed)
                except reader.Stuck as stuck:  # recorded; the case has no file, so continuing does it again
                    write(private / "stopped.json", {"case": i, "cause": "a route did not end after its time limit"})
                    raise reader.StuckRun(str(stuck)) from None
                check_moment(built, turn, hashes[turn], private)
                results[i]["sha256"] = hashes[turn]
                write(private / CASES / f"case-{i}.json", results[i])
                write(private / "inflight.json", {"moment": None})
        check_moment(built, turn, hashes[turn], private)
        write(private / "inflight.json", {"moment": None})
    controls = {}
    if len(results) == len(asked) and used:
        try:
            controls = run_control(built, used, private, results, route, cap=cap, answers=answers,
                                   step_seconds=step_seconds, session=session, arms=arms)
        except reader.Stuck as stuck:
            write(private / "stopped.json", {"control": True, "cause": "a route did not end after its time limit"})
            raise reader.StuckRun(str(stuck)) from None
    complete = len(results) == len(asked)
    record = {"reader": route.name, "counter": kind, "window": window, "answers": answers, "reserve": reserve,
              "cap": cap, "step_seconds": step_seconds, "seed": seed, "cases_sha256": cases_sha, "arms": arms,
              "cases_run": only, "complete": complete, **runs_on(route, judge), **({"vectors": vectors} if vectors else {})}
    if controls:
        record["control"] = [controls[arm]["entry"] for arm in arms if arm in controls]
    if readers_only:
        for turn, expected in hashes.items():
            check_moment(built, turn, expected, private)
        record["cases"] = [{"case": i, "kind": cases[i]["kind"], **results[i]["row"], "arms": {
            arm: {k: v for k, v in line["entry"].items() if k not in ("mark", "by")}  # code's marks are marks too
            for arm, line in results[i]["arms"].items()}} for i in asked if i in results]
        record.update({key: state[key] for key in ("built", "checkout_commit", "checkout_source")},
                      reader_setting=route.setting())
        if login := route.login(cases_sha):
            record["login"] = login
        publish(out, READERS_PUBLIC, counted_record(record, private, session, {}, (route,)), READERS_RUN)
        return record
    judged = load(private / JUDGED, {})
    ids = {(i, arm): line["id"] for i, r in results.items() for arm, line in r["arms"].items()}
    repeated = {line_id for line_id, entry in judged.items()  # a reply of this run only: a case done anew has new ids
                if "cause" in entry and line_id in ids.values()}
    pending = {(i, arm): line["reply"] or "" for i, r in results.items() for arm, line in r["arms"].items()
               if "mark" not in line["entry"] and "reason" not in line["entry"] and line["id"] not in judged}
    items = marks.judge_items(pending, cases, ids) + [judged[k]["item"] for k in repeated]
    back = {line_id: list(k) for k, line_id in ids.items()}
    # Written whole before the judge reads it, in the order of the random ids.
    given_input = sorted([entry["item"] for k, entry in judged.items() if k not in repeated] + items, key=lambda item: item["id"])
    if not (private / "judge-input.jsonl").exists() or [json.loads(line) for line in (
            private / "judge-input.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()] != given_input:
        with whole(private / "judge-input.jsonl") as stream:
            marks.write_lines(stream, given_input)
    key_back = {**{line_id: entry["case"] for line_id, entry in judged.items()},
                **{item["id"]: back[item["id"]] for item in items}}
    if load(private / "judge-key.json") != key_back:
        write(private / "judge-key.json", key_back)
    judge_all(judge, items, judged, repeated, private, back)
    table = []
    for i in asked:
        case, result = cases[i], results.get(i, {"row": {}, "arms": {}})
        row = {"case": i, "kind": case["kind"], **result["row"], "arms": {}}
        for arm, line in result["arms"].items():
            entry = dict(line["entry"])
            if line["id"] in judged:
                if entry.get("outcome") == "judge error":
                    for field in ("mark", "by", "reason"):
                        entry.pop(field, None)
                    entry["outcome"] = "reply"
                entry.update(judged_usage(judged[line["id"]]))
                entry.update(judged_mark(judged[line["id"]]))
            if entry.get("outcome") == "judge error" or line["entry"].get("outcome") == "judge error":
                line["entry"] = entry
            row["arms"][arm] = entry
        case_path = private / CASES / f"case-{i}.json"
        if i in results and load(case_path) != result:
            write(case_path, result)
        table.append(row)
    drawn = 0
    if complete:
        sheet = private / "person-sheet.jsonl"
        replies = {(i, arm): line["reply"] for i, r in results.items() for arm, line in r["arms"].items()
                   if line["entry"].get("outcome") in ("reply", "judge error")}  # III: drawn from the replies alone
        marked = {(row["case"], arm): {"mark": entry.get("mark"), "by": entry.get("by")}
                  for row in table for arm, entry in row["arms"].items()}
        sample_hash = sha256(json.dumps([[i, arm, line["id"], line["reply"]] for i, r in sorted(results.items())
                                         for arm, line in sorted(r["arms"].items())], sort_keys=True).encode()).hexdigest()
        binding = private / "person-source.json"
        if not sheet.exists() or not (private / "person-key.json").exists() or load(binding) != sample_hash:
            write(binding, None)  # invalidate before either member of the pair can change
            rows, sheet_key = marks.sheet(replies, cases, marked, key)
            write(private / "person-key.json", sheet_key)
            with whole(sheet) as stream:
                marks.write_lines(stream, rows)
            write(binding, sample_hash)  # published last: an interrupted sheet/key rebuild is retried
        else:  # III: a repeated judging gives a failed row its mark; the sheet, its ids and its binding stay
            old = load(private / "person-key.json")
            new = {row_id: {**entry, **marked[entry["case"], entry["arm"]]} for row_id, entry in old.items()}
            if new != old:
                write(private / "person-key.json", new)
        drawn = sum(bool(line.strip()) for line in sheet.read_text(encoding="utf-8").split("\n"))
    for turn, expected in hashes.items():  # the chain writes nothing into what stage 1 built
        check_moment(built, turn, expected, private)
    record.update(judge=judge.name, drawn_for_person=drawn, cases=table)
    publish(out, PUBLIC, counted_record(record, private, session, judged, (route, judge)), RUN)
    from .reading import render
    report, path = render(record), out / "reading.txt"  # reporting access survives a checkout rollback
    if not path.exists() or path.read_text(encoding="utf-8") != report:
        with whole(path) as stream:
            stream.write(report)
    return record


def counted_record(record, private, session, judged, routes):
    """The record with the counts of the run's sessions and stops."""
    if session is not None or any(getattr(route, "session_judge", False) for route in routes):
        session_record(record, private, judged)
        record["subscription_login"] = subscribed(routes)
    record.update({"provider_stops": dict.fromkeys(KINDS_OF_SESSION, 0), "judgings_repeated": 0,
                   **audit_of(private)})
    if (private / "abandoned.json").exists():
        record["abandoned"] = abandoned_record(private)
    return record


def subscribed(routes):
    return any(getattr(getattr(route, "account", None), "kind", None) == "claude.ai" for route in routes)


def publish(out, name, record, schema):
    """A public record, checked against its allowlist and written whole, only when it changed."""
    read.validate(record, schema, name)
    text, path = json.dumps(record, sort_keys=True, indent=1) + "\n", out / name
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        with whole(path) as stream:
            stream.write(text)
        path.chmod(0o644)


def judging_route(judge):
    return getattr(judge, "name", None) in marks.NAMES and isinstance(judge, marks.Judge)


def judged_mark(entry, failed=marks.FAILED):
    """What a saved judging says of its reply, for a public record; ``failed``: its word for a judging that failed."""
    return {"mark": failed, "by": "judge", "outcome": "judge error"} if "cause" in entry else \
        {"mark": entry["mark"], "by": "judge"} if entry["mark"] else {"reason": NO_MARK}


def judge_all(judge, items, judged, repeated, private, back):
    """Every item to the judge, one after the other; ``judged`` is written whole after each. ``repeated``: the ids
    whose saved judging failed, tried once more; ``back``: the case and arm of an id, where the run knows them."""
    if getattr(judge, "session_judge", False):
        judge.private = private  # its raw streams, private (R4)
    for item in items:
        cause, judge.last = None, None
        if getattr(judge, "session_judge", False):
            count_session(private, "judge")
        try:
            given = judge.mark(dict(item))
        except (reader.ProviderStop, KeyboardInterrupt) as error:
            error.kind = "judge"
            if item["id"] in repeated and (isinstance(error, reader.ProviderStop) and error.launched or
                                           getattr(error, "usage", None)):  # a stop before a launch repeats nothing
                count_repeat(private)  # it launched (a pause the interrupt ended has no usage): a repeat
            raise
        except reader.Stuck as error:
            raise reader.StuckRun(f"judge cleanup incomplete: {error}") from None
        except Exception as error:  # noqa: BLE001 - private cause; public record carries only the failed outcome
            given = None
            cause = f"{type(error).__name__}: {error}"
            if judge.last is None and getattr(error, "usage", None):
                judge.last = {"usage": error.usage}
        if item["id"] in repeated and (judge.last is not None or not getattr(judge, "session_judge", False)):
            count_repeat(private)  # counted once it launched: a launch that failed, or its pause, repeats nothing
        previous = judged.get(item["id"])
        earlier = [*previous.get("earlier", []), {k: previous[k] for k in ("cause", "usage") if k in previous}] \
            if previous else []  # III: a repeated judging overwrites nothing
        judged[item["id"]] = {"case": back.get(item["id"]), "item": item,
                              "mark": given if given in item["marks"] else None,
                              **({"cause": cause} if cause else {}),
                              **({"usage": judge_counts(judge.last)} if judge.last else {}),
                              **({"earlier": earlier} if earlier else {})}
        write(private / JUDGED, judged)  # whole after each call: an interrupted judging pays only what is left


def count_repeat(private):
    audit = load(private / "audit.json", {})
    audit["judgings_repeated"] = audit.get("judgings_repeated", 0) + 1
    write(private / "audit.json", audit)


def audit_of(private):
    """The private audit as a record takes it: a saved stop's status that is not a finite number is left out; the
    sessions whose entry in the list of the command line's folders is not clean are counted, never named."""
    audit = load(private / "audit.json", {})
    stop = audit.get("last_provider_stop")
    if isinstance(stop, dict) and "status" in stop and not read.number(stop["status"]):
        del stop["status"]
    if (private / reader.LEFT).exists():  # the sessions whose entry is not clean; a line that cannot be read is one
        entries, clean, unread = set(), set(), 0
        for text in (private / reader.LEFT).read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                line = json.loads(text) if text.strip() else None
                (clean if line.get("state") == "clean" else entries).add(line["entry"]) if line is not None else None
            except (ValueError, KeyError, TypeError, AttributeError):  # a line cut short, or not an entry's
                unread += 1
        if len(entries - clean) + unread:
            audit["left_by_command_line"] = len(entries - clean) + unread
    return audit


def session_record(record, private, judged):
    started = load(private / SESSIONS, {})
    record.update({"provider_stops": dict.fromkeys(KINDS_OF_SESSION, 0), "judgings_repeated": 0,
                   **audit_of(private)})
    record.update(sessions_started={k: started.get(k, 0) for k in KINDS_OF_SESSION},
                  sessions_counted={
                      "reader": sum(e.get("sessions", 0) for row in record["cases"] for e in row["arms"].values()),
                      "control": sum(e.get("sessions", 0) for e in record.get("control", [])),
                      "judge": judge_sessions(judged)})


def judge_sessions(judged):
    return sum(bool(attempt.get("usage")) for entry in judged.values() for attempt in [*entry.get("earlier", []), entry])


def person(out, filled, record):
    """The person's filled sheet against the machine's marks: (rows compared, rows that differ) by who marked. The
    key's marks must be those of the published record: a key written ahead of its record is refused, not mixed."""
    if not (Path(out) / PRIVATE / "person-key.json").is_file():
        raise RehearsalError("the person's key is missing from this run folder")
    key = json.loads((Path(out) / PRIVATE / "person-key.json").read_text(encoding="utf-8"))
    published = {(row["case"], arm): (e.get("mark"), e.get("by")) for row in record["cases"]
                 for arm, e in row["arms"].items()}
    if any(published.get((e["case"], e["arm"])) != (e["mark"], e["by"]) for e in key.values()):
        raise RehearsalError("the person's key and the run's record differ; run the same command to continue the run")
    found = {}
    with open(filled, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                entry = key.get(row.get("id"))
                if entry is None:
                    raise RehearsalError("the person's sheet has a row absent from this run's key")
                if row.get("person") not in row.get("marks", ()) or entry["mark"] is None \
                        or entry["mark"] in (marks.FAILED, marks.LIMIT, marks.ROOM, marks.TRIED):
                    continue
                compared, differ = found.get(entry["by"], (0, 0))
                found[entry["by"]] = (compared + 1, differ + (row["person"] != entry["mark"]))
    return found


def reading(out, filled=None):
    from .reading import render

    if (Path(out) / PRIVATE / "invalid.json").exists():
        raise RehearsalError("this run folder is marked invalid and cannot be read")
    if (Path(out) / READERS_PUBLIC).exists():
        raise RehearsalError("this run stopped after its readers and holds no mark; its judging has a folder of its own")
    record = read.load_public(Path(out) / PUBLIC, RUN)
    return render(record, person(out, filled, record) if filled else None)
