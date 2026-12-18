"""The real route (R1 to R9) without a model: the gate's tool server driven over its protocol, a fake `claude`
program for the sessions, the judge, the account check and the scan; and one live run, off by default."""

import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError
from bench.instruments.memory_experiment import chain, claude_route, clock, fixture, gate_server, marks, prompt, \
    reader, run

REPO = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
EMAIL = "reader.test@example.invalid"  # invented; the real account's email never reaches a test
OS = f"{platform.system()} {platform.release()}"
QUESTION = "Which row holds the beans?"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The continued conversation (no upper summary: N is left out), one case, stage 1 built."""
    base = tmp_path_factory.mktemp("route")
    (base / "home").mkdir()
    info = fixture.continued(base / "store.sqlite3", base / "home")
    case = {"turn": info["turns"]["turn"], "question": QUESTION, "expected": "row 1", "stale": "row 2", "holds": 1,
            "kind": "old fact"}
    path = base / "cases.jsonl"
    path.write_text(json.dumps(case) + "\n", encoding="utf-8")
    run.asof(base / "store.sqlite3", base / "home" / "lcm_payloads", path, base / "built")
    return SimpleNamespace(base=base, path=path, case=case, turn=case["turn"],
                           folder=run.folder(base / "built", case["turn"]))


def fake(tmp_path, reader_rules=(), judge_rules=(), **plan):
    """The fake command line in its own folder, with its plan; returns its path."""
    folder = tmp_path / "fake"
    folder.mkdir(exist_ok=True)
    program = folder / "claude"
    program.write_text(f"#!{sys.executable}\n" + (HERE / "fake_claude.py").read_text(encoding="utf-8"),
                       encoding="utf-8")
    program.chmod(0o755)
    (folder / "fake_claude.plan.json").write_text(json.dumps(
        {"email": EMAIL, "reader": list(reader_rules), "judge": list(judge_rules), **plan}), encoding="utf-8")
    return str(program)


def records_of(program):
    path = Path(program).with_name("fake_claude.record.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def server_spec(tmp_path, folder, arm, *, cap=reader.CAP, budget=prompt.ANSWERS, export=None):
    moment = prompt.Moment.from_folder(folder)
    log = tmp_path / f"gate-{arm}.jsonl"
    spec = {"root": str(REPO), "home": str(tmp_path / "home"), "folder": str(folder), "arm": arm, "cap": cap,
            "budget": budget, "counter": chain.counter(), "definitions": reader.Gate(arm, moment).definitions,
            "log": str(log), "export": None, "export_sha256": None}
    if export:
        import hashlib

        spec.update(export=str(export), export_sha256=hashlib.sha256(Path(export).read_bytes()).hexdigest())
    (tmp_path / "home").mkdir(exist_ok=True)
    path = tmp_path / f"spec-{arm}.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path, log, moment


class Protocol:
    """The gate's tool server as the command line drives it: lines of the tool protocol."""

    def __init__(self, spec_path, env=None):
        self.proc = subprocess.Popen([sys.executable, "-I", "-B", str(Path(gate_server.__file__)), str(spec_path)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     env=env or {"PATH": "/usr/bin:/bin"})
        self.ident = 0

    def ask(self, method, params=None):
        self.ident += 1
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.ident, "method": method,
                                          "params": params or {}}) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def call(self, name, arguments):
        answer = self.ask("tools/call", {"name": name, "arguments": arguments})["result"]
        return answer["content"][0]["text"], answer["isError"]

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(30)


def in_process(moment, arm, calls, records=(), **gate):
    """The same calls through the gate in this process: what the server must answer."""
    from hermes_lcm.mcp_reader import StoreReader

    with moment:
        store = StoreReader(moment.db, moment.home, config=moment.config(), environ={})
        g = reader.Gate(arm, moment, store, list(records), **gate)
        found = []
        for name, arguments in calls:
            entry, stop = g.turn(name, arguments)
            found.append((reader.NO_CALL if stop == "call limit" else reader.ROOM_UP, False) if stop else
                         (entry["result"] + (f"\n\n{entry['notice']}" if "notice" in entry else ""),
                          entry["refused"]))
        return found


CALLS = [("lcm_grep", {"query": "beans"}), ("lcm_expand", {"node_id": 1}), ("search", {"query": "beans"}),
         ("lcm_describe", {}), ("lcm_grep", {"query": "row", "limit": 3})]


@pytest.mark.parametrize("arm", ["A", "G"])
def test_the_server_answers_every_call_as_the_gate_in_this_process(built, tmp_path, arm):
    export = None
    if arm == "G":
        export = tmp_path / "export.jsonl"
        with prompt.Moment.from_folder(built.folder) as moment:
            prompt.export(moment, export)
    spec, log, moment = server_spec(tmp_path, built.folder, arm, export=export)
    records = prompt.load_export(export) if export else []
    calls = [(name, args) for name, args in CALLS] + [("search" if arm == "G" else "lcm_grep", {"query": "row"})] * 18
    expected = in_process(moment, arm, calls, records)
    server = Protocol(spec, env={"PATH": "/usr/bin:/bin", "CLAUDE_CODE_MESSAGING_TOKEN": "invented-token",
                                 "ANTHROPIC_API_KEY": "invented-key", "TMPDIR": str(tmp_path)})
    assert server.ask("initialize", {"protocolVersion": "2025-06-18"})["result"]["serverInfo"]["name"] == "store"
    listed = server.ask("tools/list")["result"]["tools"]
    assert [t["name"] for t in listed] == [t["name"] for t in reader.Gate(arm, moment).definitions]
    assert all(t["_meta"]["anthropic/maxResultSizeChars"] == 500_000 for t in listed)  # R9.5: no preview
    got = [server.call(name, args) for name, args in calls]
    server.close()
    assert got == expected  # every rule: refusal with the tool list, notices, the limit; the same answers at T
    assert reader.LAST_CALL in got[18][0] and got[19][0].endswith(reader.NO_CALL)  # before the last call, at it
    assert got[20:] == [(reader.NO_CALL, False)] * 3  # past the limit the case ends
    assert any(refused for _, refused in got[:5])  # a tool the arm does not have is refused at the call
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert set(entries[0]["environment"]) <= {"PATH", "HOME", "HERMES_HOME", "LANG", "LC_ALL", "TMPDIR"}  # R9.4
    assert entries[-1]["stop"] == "call limit" and [e for e in entries if "tool" in e][-1]["tool_calls"] == reader.LIMIT
    assert "beans" not in log.read_text()  # the log holds sizes, flags and hashes, no argument and no answer
    assert stat.S_IMODE(log.stat().st_mode) == 0o600


def sample(definition):
    """Plausible arguments for a tool: each required field filled by its type."""
    fill = {"string": "beans", "integer": 1, "number": 1, "boolean": False, "array": [], "object": {}}
    properties = definition.get("inputSchema", {}).get("properties", {})
    found = {}
    for name in definition.get("inputSchema", {}).get("required", []):
        kind = properties.get(name, {}).get("type", "string")
        found[name] = fill.get(kind[0] if isinstance(kind, list) else kind, "beans")
    return found


def test_every_tool_of_arm_A_answers_in_a_fresh_server_process(built, tmp_path):
    """Each tool the LCM-X arms have, called once in a new server process: none trips the clock's check of a product
    module first loaded at T, and each answers as in this process."""
    spec, log, moment = server_spec(tmp_path, built.folder, "A")
    calls = [(d["name"], sample(d)) for d in reader.Gate("A", moment).definitions]
    assert {"lcm_grep", "lcm_recall", "lcm_expand", "lcm_describe"} <= {name for name, _ in calls}
    expected = in_process(moment, "A", calls)
    server = Protocol(spec)
    server.ask("initialize")
    got = [server.call(name, args) for name, args in calls]
    server.close()
    assert got == expected and not [e for e in map(json.loads, log.read_text().splitlines()) if e.get("stop")]


def test_the_server_reads_every_clock_at_T(tmp_path):
    """A store whose hybrid order and recall move with the wall clock: the server's answers are those of T, not
    those of the machine's day (which differ here)."""
    from contextlib import ExitStack

    from hermes_lcm.mcp_reader import StoreReader

    base = tmp_path / "spread"
    (base / "home").mkdir(parents=True)
    with fixture.Clock() as clock_, ExitStack() as stack:
        w = fixture.Writer(base / "store.sqlite3", base / "home", clock_, stack)
        fillers = [w.say("s", "c", "user", f"Filler {i} about gardens and weather.") for i in range(10)]
        w.summarize("s", fillers, "Fillers about gardens.")
        w.say("s", "c", "user", "harbour old note about the harbour crane")
        clock_.tick(300 * 86400)
        w.say("s", "c", "assistant", "Other words about gardens and boats. " * 40 + "Also the harbour.")
        clock_.tick(86400)
        turn = w.say("s", "c", "user", "What about the harbour?")
    from bench.instruments.memory_experiment import asof

    asof.build(base / "store.sqlite3", base / "home" / asof.PAYLOADS, turn, base / "m")
    calls = [("lcm_grep", {"query": "harbour", "sort": "hybrid"}), ("lcm_recall", {"query": "harbour crane"})]
    spec, log, moment = server_spec(tmp_path, base / "m", "A")
    at_t = in_process(moment, "A", calls)
    store = StoreReader(moment.db, moment.home, config=moment.config(), environ={})
    raw = []
    for world in (clock.at(moment.t_time), clock.shifted(-3 * 365 * 86400.0)):  # T, and another day than T
        with world:
            raw.append([reader.unwrap(store.call(name, dict(args))[0]) for name, args in calls])
    assert raw[0] != raw[1]  # the precondition: these answers move with the clock
    server = Protocol(spec)
    server.ask("initialize")
    got = [server.call(name, args) for name, args in calls]
    server.close()
    assert got == at_t


def test_the_command_line_runs_the_route_with_its_guards(built, tmp_path):
    """run.py chain with claude-p for reader and judge, through the fake command line: the socket block, the
    isolated home and the private mode hold, and the run completes."""
    plan, rules = chain_plan(built)
    program = fake(tmp_path, rules, [{"steps": [{"reply": "right"}]}], **plan)
    home = tmp_path / "home"
    home.mkdir()
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "HERMES_HOME": str(home), "LANG": "C.UTF-8"}
    done = subprocess.run([sys.executable, "-B", "-m", "bench.instruments.memory_experiment.run", "chain", "--built",
                           str(built.base / "built"), "--cases", str(built.path), "--out", str(tmp_path / "run"),
                           "--reader", "claude-p", "--judge", "claude-p", "--claude", program, "--spacing", "0"],
                          cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0 and done.stdout == "1 cases run\n", done.stderr
    record = read.load_public(tmp_path / "run" / chain.PUBLIC, chain.RUN)
    assert record["reader"] == record["judge"] == "claude-p" and record["step_seconds"] == reader.SESSION_SECONDS
    assert record["complete"] and record["subscription_login"] and EMAIL not in written(tmp_path / "run")


def test_the_server_cuts_at_the_cap_and_holds_the_room(built, tmp_path):
    spec, log, moment = server_spec(tmp_path, built.folder, "A", cap=reader.MIN_ANSWER + 200,
                                    budget=reader.margin() + 900)
    calls = [("lcm_grep", {"query": "row", "limit": 50})] * 4
    expected = in_process(moment, "A", calls, cap=reader.MIN_ANSWER + 200, budget=reader.margin() + 900)
    server = Protocol(spec)
    server.ask("initialize")
    got = [server.call(name, args) for name, args in calls]
    server.close()
    assert got == expected and any(reader.ROOM_UP in text for text, _ in got)
    assert [json.loads(line).get("stop") for line in log.read_text().splitlines()][-1] == "room used up"


def test_the_server_refuses_tools_it_was_not_given(built, tmp_path):
    spec, log, _ = server_spec(tmp_path, built.folder, "A")
    data = json.loads(spec.read_text())
    data["definitions"] = [reader.SEARCH]
    spec.write_text(json.dumps(data))
    server = Protocol(spec)
    server.ask("initialize")
    answer = server.ask("tools/call", {"name": "search", "arguments": {"query": "x"}})
    server.close()
    assert "error" in answer and json.loads(log.read_text().splitlines()[-1]) == {"cause": "RuntimeError",
                                                                                   "stop": "gate error"}


def test_the_child_environment_is_built_from_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-invented")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "invented")
    monkeypatch.setenv("HOME", str(tmp_path))
    env = claude_route.child_env("/opt/x/claude", tmp_path)
    assert set(env) == {"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "USER", "LOGNAME", *claude_route.SWITCHES}
    assert env["HOME"] == claude_route.real_home() != str(tmp_path)  # the real home, never a surrounding variable
    assert all(env[key] == value for key, value in claude_route.SWITCHES.items())
    assert {"DISABLE_TELEMETRY", "DISABLE_ERROR_REPORTING", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
            "CLAUDE_CODE_SKIP_PROMPT_HISTORY"} == set(claude_route.SWITCHES)


def test_the_command_carries_every_switch(tmp_path):
    account = claude_route.Account.check(fake(tmp_path))
    flags = claude_route.ClaudeReader(account).flags("CONFIG", "SYSTEM")
    for pair in (["--model", "claude-opus-5-5"], ["--tools", ""], ["--mcp-config", "CONFIG"],
                 ["--allowedTools", "mcp__store__*"], ["--permission-mode", "dontAsk"],
                 ["--permission-prompts", "none"], ["--setting-sources", ""], ["--system-prompt", "SYSTEM"],
                 ["--output-format", "stream-json"], ["--max-turns", str(reader.LIMIT + 2)]):
        assert flags[flags.index(pair[0]):flags.index(pair[0]) + 2] == pair
    assert {"-p", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"} <= set(flags)
    judge = claude_route.ClaudeJudge(account).flags("SCHEMA")
    assert "--mcp-config" not in judge and judge[judge.index("--json-schema") + 1] == "SCHEMA"
    assert judge[judge.index("--tools") + 1] == ""


@pytest.mark.parametrize("plan, works", [({}, True), ({"auth": "api_key"}, False), ({"logged_in": False}, False)])
def test_the_account_check(tmp_path, plan, works):
    program = fake(tmp_path, **plan)
    if not works:
        with pytest.raises(RehearsalError, match="subscription login") as error:
            claude_route.Account.check(program)
        assert EMAIL not in str(error.value)
        return
    account = claude_route.Account.check(program)
    assert (account.kind, account.version) == ("claude.ai", "9.9.9 (Fake)") and EMAIL not in repr(account)
    assert len(account.identity) == 64 and EMAIL not in account.identity
    again = claude_route.Account.check(program)
    assert again.identity == account.identity
    reader_ = claude_route.ClaudeReader(account)
    assert reader_.fingerprint() == claude_route.ClaudeReader(again).fingerprint() and EMAIL not in reader_.fingerprint()
    assert "auth" in records_of(program)[0]["args"]
    with pytest.raises(RehearsalError, match="not found"):
        claude_route.Account.check(str(tmp_path / "missing"))


def session_of(tmp_path, built, rules, *, arm="A", seconds=60.0, **plan):
    """One session of the reader through the fake command line and the real gate."""
    program = fake(tmp_path, rules, **plan)
    route = claude_route.ClaudeReader(claude_route.Account.check(program))
    moment = prompt.Moment.from_folder(built.folder)
    tools = reader.Gate(arm, moment).definitions
    shown = prompt.Prompt({"system": prompt.system_text(moment.t_time), "note": prompt.note_for(prompt.ARMS[arm]),
                           "summaries": "", "extra": "", "tail": "", "question": "user: " + QUESTION}, tools)
    (tmp_path / "private").mkdir(exist_ok=True)
    (tmp_path / "home").mkdir(exist_ok=True)
    spec = {"root": str(REPO), "home": str(tmp_path / "home"), "counter": chain.counter(),
            "private": str(tmp_path / "private"), "folder": str(built.folder), "arm": arm, "cap": reader.CAP,
            "budget": prompt.ANSWERS, "definitions": tools, "export": None, "export_sha256": None}
    got = reader.ask_session(route, shown, spec, seconds=seconds, grace=2.0)
    return got, program


def written(folder):
    return "\n".join(path.read_text(errors="replace") for path in Path(folder).rglob("*") if path.is_file())


def test_a_session_runs_the_gate_scans_and_counts(built, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-invented")
    rules = [{"steps": [{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans {email} {cwd} {os}"}},
                        {"call": "Bash", "arguments": {"command": "ls"}},
                        {"reply": "Row 1. Mail {email}, folder {cwd}, system {os}."}]}]
    (outcome, reply, exchange, counts, log), program = session_of(tmp_path, built, rules)
    assert outcome == "reply" and reply == f"Row 1. Mail {claude_route.MARK}, folder {claude_route.MARK}, " \
                                          f"system {claude_route.MARK}."
    # R9.3: three in the reply, three in the call's arguments, three where the tool's answer repeats its query
    assert counts["hidden"] == 9 and not [t for t in (EMAIL, OS) if t in json.dumps(exchange) + reply]
    assert (counts["tool_calls"], counts["refused"], counts["requests"]) == (2, 1, 3)  # the Bash call: refused
    assert counts["input_tokens"] == 3 + 300 and counts["cached_tokens"] == 30 and counts["output_tokens"] == 7
    assert counts["provider_prompt_tokens"] == 3 + 100 + 10 and counts["sessions"] == 1
    assert exchange[0]["name"] == "lcm_grep" and claude_route.MARK in exchange[0]["arguments"]["query"]
    assert exchange[1]["refused"] and any("tool" in entry for entry in log)
    seen = [entry for entry in records_of(program) if "-p" in entry["args"]][0]
    assert not [key for key in seen["env"] if key.startswith(("ANTHROPIC_", "CLAUDE_"))
                and key not in claude_route.SWITCHES]
    cwd = seen["cwd"]
    assert os.path.realpath(cwd).startswith(os.path.realpath(claude_route.system_temp()))  # R9.2
    assert not os.path.exists(cwd) and Path(cwd).name.startswith("tmp")  # a random name, removed when empty
    text = written(tmp_path / "private")
    assert EMAIL not in text and cwd not in text and Path(cwd).name not in text and OS not in text
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in (tmp_path / "private").iterdir())


@pytest.mark.parametrize("rule, outcome", [
    ({"init": {"tools": ["Bash", "mcp__store__lcm_grep"]}, "steps": [{"reply": "x"}]}, "route error"),
    ({"init": {"apiKeySource": "ANTHROPIC_API_KEY"}, "steps": [{"reply": "x"}]}, "route error"),
    ({"init": {"mcp_servers": [{"name": "store", "status": "connected"}, {"name": "other", "status": "connected"}]},
      "steps": [{"reply": "x"}]}, "route error"),
    ({"steps": [{"call": "mcp__store__lcm_grep", "arguments": {"query": "row"}, "preview": True}, {"reply": "x"}]},
     "route error"),
    ({"steps": [{"reply": "x", "result": {"is_error": True}}]}, "route error"),
    ({"steps": [{"reply": "x", "result": {"subtype": "error_max_turns"}}]}, "route error"),
    ({"steps": []}, "route error"),
    ({"steps": [{"call": "mcp__store__lcm_grep", "arguments": {"query": "row"}}] * 22 + [{"reply": "x"}]}, "call limit"),
])
def test_a_session_that_is_not_clean_is_refused(built, tmp_path, rule, outcome):
    (got, reply, _, counts, _), _ = session_of(tmp_path, built, [rule])
    assert got == outcome and reply is None and marks.by_code({"kind": "old fact", "expected": "x"}, got, reply) != \
        "right"


def test_a_stuck_child_is_interrupted_then_terminated_then_killed(built, tmp_path, monkeypatch):
    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.3, 0.3))
    rule = {"deaf": True, "steps": [{"sleep": 30}, {"reply": "late"}]}
    started = time.monotonic()
    (outcome, reply, _, counts, _), _ = session_of(tmp_path, built, [rule], seconds=1.0)
    assert outcome == "timeout" and reply is None and time.monotonic() - started < 15
    assert counts["usage_unknown"] == 1


def test_an_interrupt_ends_the_session_without_a_reply(built, tmp_path, monkeypatch):
    rule = {"steps": [{"sleep": 30}, {"reply": "late"}]}
    (outcome, reply, _, counts, _), _ = session_of(tmp_path, built, [rule], seconds=1.0)
    assert (outcome, reply, counts["usage_unknown"], counts["input_tokens"]) == ("timeout", None, 1, 0)


def test_the_judge_marks_through_a_schema_and_scans_its_answer(tmp_path):
    program = fake(tmp_path, judge_rules=[{"if": "Reply: blue", "steps": [{"reply": "right"}]},
                                          {"steps": [{"reply": "right {email}"}]}])
    judge = claude_route.ClaudeJudge(claude_route.Account.check(program))
    item = {"id": "j1", "question": "Which door?", "expected": "blue", "stale": "", "reply": "blue",
            "marks": list(marks.MARKS)}
    assert judge.mark(item) == "right" and judge.last["usage"]["output_tokens"] == 7
    seen = [entry for entry in records_of(program) if "-p" in entry["args"]][-1]["args"]
    schema = json.loads(seen[seen.index("--json-schema") + 1])
    assert schema["properties"]["mark"]["enum"] == list(marks.MARKS) and "--mcp-config" not in seen
    assert judge.mark({**item, "reply": "red"}) == f"right {claude_route.MARK}" and judge.last["hidden"] == 1
    assert claude_route.judge_text(item).index("Question") < claude_route.judge_text(item).index("Reply")


def test_the_date_sentence_is_the_same_in_every_arm(built):
    moment = prompt.Moment.from_folder(built.folder)
    with clock.at(moment.t_time), moment:
        tools = {arm: reader.Gate(arm, moment).definitions for arm in prompt.ARMS}
        found = prompt.evidence(moment, built.case, tools)
        shown = {arm: prompt.render(moment, found, arm, built.case, tools[arm]) for arm in prompt.ARMS
                 if arm not in found.refused}
    day = prompt.day_of(moment.t_time)
    sentence = prompt.TODAY.format(date=day)
    assert len({p.sections["system"] for p in shown.values()}) == 1 and len(shown) == 4
    assert all(p.system.count(sentence) == 1 for p in shown.values())
    controls = {arm: prompt.control(moment.t_time, arm, tools[arm]) for arm in prompt.ARMS}
    assert {p.sections["system"] for p in controls.values()} == {shown["A"].sections["system"]}
    assert all(p.user == "user: " + prompt.CONTROL for p in controls.values())


def test_the_control_date_is_read_by_code():
    t = 1800014400.0  # 2027-01-15, noon UTC
    run_day = [1797000000.0]
    assert chain.control_date("2027-01-15", t, run_day) == "the date of T"
    assert chain.control_date("January 15, 2027", t, run_day) == "the date of T"
    assert chain.control_date("It is 2026-12-10.", t, [1796904000.0]) == "the day of the run"
    assert chain.control_date("2027-01-15, or 2026-12-10", t, [1796904000.0]) == "both"
    assert chain.control_date("1999-01-01", t, run_day) == "another date"
    assert chain.control_date("I cannot tell.", t, run_day) == "no date"


def chain_plan(built):
    moment = prompt.Moment.from_folder(built.folder)
    return {"today": prompt.day_of(moment.t_time)}, [
        {"if": prompt.CONTROL, "steps": [{"reply": "{today}"}]},
        {"if": "search finds records", "steps": [{"call": "mcp__store__search", "arguments": {"query": "beans"}},
                                                  {"reply": "row 1"}]},
        {"steps": [{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans {email}"}},
                   {"reply": "The beans are in row 1, as {email} noted in {cwd} on {os}."}]}]


def test_the_whole_chain_through_the_fake_command_line(built, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    plan, rules = chain_plan(built)
    program = fake(tmp_path, rules, [{"steps": [{"reply": "right {email}"}]}], **plan)
    account = claude_route.Account.check(program)
    out = tmp_path / "run"
    record = chain.chain(built.base / "built", built.path, out, claude_route.ClaudeReader(account),
                         claude_route.ClaudeJudge(account))
    read.validate(record, chain.RUN, chain.PUBLIC)
    arms = record["cases"][0]["arms"]
    assert set(arms) == set(prompt.ARMS) and arms["N"]["reason"] == prompt.NO_UPPER
    assert arms["G"]["mark"] == "right" and arms["G"]["by"] == "code"
    assert {arms[a]["reason"] for a in ("0", "A", "A2")} == {chain.NO_MARK}  # the judge's mark held the email
    # the reply's three, the argument's one and its echo in the tool's answer; the judge's mark its one
    assert {(arms[a]["hidden"], arms[a]["judge_hidden"]) for a in ("0", "A", "A2")} == {(5, 1)}
    assert arms["G"]["hidden"] == 0
    assert all(arms[a]["provider_prompt_tokens"] == 113 and arms[a]["prompt_tokens"] > 0 for a in ("0", "A", "G"))
    assert [(c["arm"], c["date"]) for c in record["control"]] == [(a, "the date of T") for a in ("0", "A", "G", "A2")]
    assert record["sessions_started"] == record["sessions_counted"] == 8 and record["subscription_login"] is True
    cwds = {entry["cwd"] for entry in records_of(program) if "-p" in entry["args"]}
    assert len(cwds) == 11 and not any(os.path.exists(c) for c in cwds)  # 8 sessions, 3 judge calls
    text = written(out)
    assert EMAIL not in text and OS not in text and not any(Path(c).name in text for c in cwds)
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in (out / chain.PRIVATE).rglob("*") if p.is_file())
    reading_ = chain.reading(out)
    assert "Control case" in reading_ and "| A | reply | the date of T |" in reading_
    assert "subscription login: yes" in reading_
    again = chain.chain(built.base / "built", built.path, out, claude_route.ClaudeReader(account),
                        claude_route.ClaudeJudge(account))
    assert again == record and len({e["cwd"] for e in records_of(program) if "-p" in e["args"]}) == 11


@pytest.mark.skipif(os.environ.get("LCMX_MEMORY_LIVE") != "1", reason="live model run: set LCMX_MEMORY_LIVE=1")
def test_live_one_case_through_the_whole_chain(built, tmp_path, monkeypatch):
    """With the model: the fixture's one case through reader, control and judge (4 + 4 sessions, at most 2 judge
    calls; a third judge call is refused here and counted as a judge error). Generated text only."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    account = claude_route.Account.check(os.environ.get("LCMX_MEMORY_CLAUDE") or shutil.which("claude")
                                         or os.path.join(claude_route.real_home(), ".local", "bin", "claude"))

    class Capped(claude_route.ClaudeJudge):
        calls = 0

        def mark(self, item, seconds=600.0):
            Capped.calls += 1
            if Capped.calls > 2:
                raise claude_route.RouteError("the live test's budget of judge calls is spent")
            return super().mark(item, seconds)

    class FailFast(claude_route.ClaudeReader):
        """After a session that is not an answer of the model, no further session starts (the budget is fixed)."""
        failed = False

        def session(self, prompt_, tools, spec, seconds):
            if FailFast.failed:
                raise claude_route.RouteError("stopped after an earlier failed session")
            result = super().session(prompt_, tools, spec, seconds)
            FailFast.failed = result.outcome in ("route error", "bad reply", "timeout")
            return result

    out = Path(os.environ.get("LCMX_MEMORY_LIVE_OUT") or tmp_path / "run")
    record = chain.chain(built.base / "built", built.path, out, FailFast(account, spacing=2.0),
                         Capped(account, spacing=2.0), step_seconds=600.0)
    assert record["complete"] and record["sessions_started"] == record["sessions_counted"] == 8
    assert all(entry["outcome"] == "reply" for entry in record["control"])
    assert re.search(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}", written(out)) is None  # no address in any written file
