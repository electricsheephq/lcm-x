"""The real route (R1 to R10) without a model: the gate's tool server driven over its protocol, a fake `claude`
program for the sessions, the judge and the login check; and one live run, off by default. Hermetic: no test but the
live one reaches the real temp folder or anything under the real home; the route's folders are injected."""

import json
import os
import platform
import re
import shlex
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


REAL_SYSTEM_TEMP = claude_route.system_temp.real.system_temp  # saved by the conftest before it refused


def private_folder(path, **kwargs):
    path.mkdir(**kwargs)
    path.chmod(0o700)
    return path


def test_working_folders_pass_the_account_check_under_group_writable_umask(tmp_path):
    previous = os.umask(0o002)
    try:
        home = private_folder(tmp_path / "claude-home")
        temp = private_folder(tmp_path / "claude-temp")
        account = claude_route.Account.check(fake(tmp_path), home=home, temp=temp)
        assert account.home == str(home.resolve()) and account.temp == str(temp.resolve())
        assert all(stat.S_IMODE(path.stat().st_mode) == 0o700 for path in (home, temp))
    finally:
        os.umask(previous)


def test_the_working_folders_go_under_the_accounts_own_temp_never_tmp(monkeypatch, tmp_path):
    """Python 3.11 lacks the name of macOS's per-user temp folder in ``os.confstr_names``; its number still works.
    Where no per-user folder is had, the route refuses rather than use the shared /tmp."""
    own = tmp_path / "own-temp"
    private_folder(own)

    def confstr(name):
        if name == claude_route.DARWIN_USER_TEMP_DIR:
            return str(own)
        raise ValueError("unrecognized configuration name")

    monkeypatch.setattr(claude_route.sys, "platform", "darwin")
    monkeypatch.setattr(claude_route.os, "confstr", confstr)
    assert REAL_SYSTEM_TEMP() == str(own)
    monkeypatch.setattr(claude_route.os, "confstr", lambda name: "/tmp")
    with pytest.raises(RehearsalError, match="--claude-temp"):
        REAL_SYSTEM_TEMP()
    monkeypatch.setattr(claude_route.sys, "platform", "linux")
    monkeypatch.setattr(claude_route.os, "confstr", confstr)
    with pytest.raises(RehearsalError, match="--claude-temp"):
        REAL_SYSTEM_TEMP()


@pytest.mark.parametrize("case", ["writable_by_others", "another_owner", "the_shared_temp", "missing"])
def test_a_working_folder_that_fails_the_check_is_refused(tmp_path, monkeypatch, case):
    program = fake(tmp_path)
    home, temp = tmp_path / "claude-home", tmp_path / "claude-temp"
    private_folder(home)
    private_folder(temp)
    monkeypatch.setattr(claude_route.tempfile, "mkdtemp", lambda **_: pytest.fail("the folder was used"))
    words = {"writable_by_others": "writable by group or others", "another_owner": "not owned by this user",
             "the_shared_temp": "the shared temp folder", "missing": "does not exist"}[case]
    if case == "writable_by_others":
        temp.chmod(0o777)
    elif case == "another_owner":
        uid = os.getuid()
        monkeypatch.setattr(claude_route.os, "getuid", lambda: uid + 1)
    elif case == "the_shared_temp":
        temp = Path("/tmp")
    else:
        temp = tmp_path / "absent"
    with pytest.raises(RehearsalError, match=words) as refused:
        claude_route.Account.check(program, home=home, temp=temp)
    assert str(tmp_path) not in str(refused.value)  # the condition, never the path


def test_a_good_working_folder_passes_the_check(tmp_path, places):
    places.temp.chmod(0o700)
    account = claude_route.Account.check(fake(tmp_path), home=places.home, temp=places.temp)
    assert account.temp == str(places.temp.resolve())
    with pytest.raises(RehearsalError, match="the account's own temp folder is writable"):
        places.temp.chmod(0o770)
        claude_route.checked_temp(places.temp, named=False)


@pytest.fixture
def places(tmp_path):
    found = SimpleNamespace(home=tmp_path / "claude-home", temp=tmp_path / "claude-temp")
    private_folder(found.home)
    private_folder(found.temp)
    return found


def login(program, places):
    return claude_route.Account.check(program, home=places.home, temp=places.temp)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The continued conversation (no upper summary: N is left out), one case, stage 1 built."""
    base = tmp_path_factory.mktemp("route")
    private_folder(base / "home")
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
    private_folder(tmp_path / "home", exist_ok=True)
    path = tmp_path / f"spec-{arm}.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path, log, moment


class Protocol:
    """The gate's tool server as the command line drives it: lines of the tool protocol."""

    def __init__(self, spec_path, env=None, python=sys.executable):
        self.proc = subprocess.Popen([python, "-I", "-B", str(Path(gate_server.__file__)), str(spec_path)],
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
    assert set(entries[0]["environment"]) <= {"PATH", "HOME", "HERMES_HOME", "LANG", "LC_ALL", "TMPDIR",
                                              "ORT_DISABLE_TELEMETRY"}  # R9.4; the last is set by LCM-X itself (#3769)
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
    private_folder(base / "home", parents=True)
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
    private_folder(home)
    private_folder(tmp_path / "claude-home")
    private_folder(tmp_path / "claude-temp")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "HERMES_HOME": str(home), "LANG": "C.UTF-8"}
    done = subprocess.run([sys.executable, "-B", "-m", "bench.instruments.memory_experiment.run", "chain", "--built",
                           str(built.base / "built"), "--cases", str(built.path), "--out", str(tmp_path / "run"),
                           "--reader", "claude-p", "--judge", "claude-p", "--claude", program, "--spacing", "0",
                           "--claude-home", str(tmp_path / "claude-home"), "--claude-temp", str(tmp_path / "claude-temp")],
                          cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0 and done.stdout == "1 cases run\n", done.stderr
    record = read.load_public(tmp_path / "run" / chain.PUBLIC, chain.RUN)
    assert record["reader"] == record["judge"] == "claude-p" and record["step_seconds"] == reader.SESSION_SECONDS
    assert record["complete"] and record["subscription_login"]
    assert record["sessions_started"] == record["sessions_counted"] == {"reader": 4, "control": 6, "judge": 3}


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
    assert "error" in answer and json.loads(log.read_text().splitlines()[-1]) == {
        "cause": "RuntimeError", "stop": "gate error", "call": None, "tool": "search"}



def test_the_gate_log_holds_no_refused_name(built, tmp_path):
    spec, log, _ = server_spec(tmp_path, built.folder, "A")
    server = Protocol(spec)
    server.ask("initialize")
    for name in ("Bash", "zqinventedtoolx", "search"):
        assert server.call(name, {"query": "zqargumentx"})[1] is True
    server.close()
    text = log.read_text()
    assert not [word for word in ("Bash", "zqinventedtoolx", '"search"', "zqargumentx") if word in text]
    assert [json.loads(line).get("listed") for line in text.splitlines()][1:] == [False] * 3


def test_the_child_environment_is_built_from_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-invented")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "invented")
    monkeypatch.setenv("HOME", str(tmp_path / "surrounding"))
    env = claude_route.child_env("/opt/x/claude", tmp_path, tmp_path / "given")
    assert set(env) == {"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "USER", "LOGNAME", *claude_route.SWITCHES}
    assert env["HOME"] == str(tmp_path / "given")  # the home given, never a surrounding variable
    assert {"DISABLE_TELEMETRY", "DISABLE_ERROR_REPORTING", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
            "CLAUDE_CODE_SKIP_PROMPT_HISTORY", "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK",
            "CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK", "CLAUDE_CODE_DISABLE_FAST_MODE"} == set(claude_route.SWITCHES)
    assert all(env[key] == value for key, value in claude_route.SWITCHES.items())


def test_the_command_carries_every_switch(tmp_path, places):
    account = login(fake(tmp_path), places)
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


@pytest.mark.parametrize("plan, works", [({}, True), ({"auth": "api_key"}, False), ({"logged_in": False}, False),
                                         ({"org": None}, False), ({"plan": None}, False), ({"org": ""}, False)])
def test_the_login_check_reads_the_kind_the_organisation_and_the_plan_only(tmp_path, places, plan, works):
    program = fake(tmp_path, **plan)
    if not works:
        with pytest.raises(RehearsalError, match="subscription login|no organisation or no plan"):
            login(program, places)
        return
    account = login(program, places)
    assert (account.kind, account.version) == ("claude.ai", "9.9.9 (Fake)") and len(account.identity) == 64
    assert EMAIL not in json.dumps(vars(account), default=str) and EMAIL not in repr(account)  # R10.1: never read
    (tmp_path / "other").mkdir()
    other = login(fake(tmp_path / "other", plan="pro"), places)
    assert other.identity != account.identity == login(program, places).identity  # bound to organisation and plan
    assert claude_route.ClaudeReader(account).fingerprint() != claude_route.ClaudeReader(other).fingerprint()
    with pytest.raises(RehearsalError, match="not found"):
        claude_route.Account.check(str(tmp_path / "missing"), home=places.home, temp=places.temp)


def shown_for(moment, arm, tools):
    set_up = prompt.SETUPS[arm]
    return prompt.Prompt({"system": prompt.system_text(moment.t_time, set_up), "note": prompt.note_for(set_up),
                          "summaries": "", "extra": "", "tail": "", "question": "user: " + QUESTION}, tools)


def session_of(tmp_path, places, built, rules, *, arm="A", seconds=60.0, cap=reader.CAP, budget=prompt.ANSWERS,
               spacing=0.0, judge_rules=(), route=None, **plan):
    """One session of the reader through the fake command line and the real gate."""
    program = fake(tmp_path, rules, judge_rules, **plan)
    route = route or claude_route.ClaudeReader(login(program, places), spacing=spacing)
    moment = prompt.Moment.from_folder(built.folder)
    tools = reader.Gate(arm, moment).definitions
    private_folder(tmp_path / "private", exist_ok=True)
    private_folder(tmp_path / "home", exist_ok=True)
    spec = {"root": str(REPO), "home": str(tmp_path / "home"), "counter": chain.counter(),
            "private": str(tmp_path / "private"), "folder": str(built.folder), "arm": arm, "cap": cap,
            "budget": budget, "definitions": tools, "export": None, "export_sha256": None}
    got = reader.ask_session(route, shown_for(moment, arm, tools), spec, seconds=seconds, grace=2.0)
    return got, program, route


def written(folder):
    return "\n".join(path.read_text(errors="replace") for path in Path(folder).rglob("*") if path.is_file())


def test_a_session_runs_the_gate_and_replaces_nothing(built, tmp_path, places, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-invented")
    rules = [{"steps": [{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}},
                        {"reply": "Row 1. Mail {email}, folder {cwd}, system {os}."}]}]
    (outcome, reply, exchange, counts, log), program, _ = session_of(tmp_path, places, built, rules)
    assert outcome == "reply", log[-1]
    seen = [entry for entry in records_of(program) if "-p" in entry["args"]][0]
    cwd = seen["cwd"]
    assert outcome == "reply" and reply == f"Row 1. Mail {EMAIL}, folder {cwd}, system {OS}."  # R10: nothing replaced
    assert counts["folder_quoted"] == 1 and counts["outside_list"] == 0  # R10.2: counted, never replaced
    assert (counts["tool_calls"], counts["refused"], counts["requests"]) == (1, 0, 2)
    assert counts["input_tokens"] == 3 + 200 and counts["cached_tokens"] == 20 and counts["output_tokens"] == 7
    assert counts["provider_prompt_tokens"] == 3 + 100 + 10 and counts["sessions"] == 1
    assert exchange[0]["name"] == "lcm_grep" and any("tool" in entry for entry in log)
    assert not [key for key in seen["env"] if key.startswith(("ANTHROPIC_", "CLAUDE_"))
                and key not in claude_route.SWITCHES]
    assert seen["env"]["HOME"] == str(places.home) and Path(cwd).parent == places.temp.resolve()
    assert not os.path.exists(cwd) and not list(places.temp.iterdir())  # removed when empty


def test_a_call_outside_the_list_is_counted_when_it_repeats_an_id(built, tmp_path, places):
    steps = [{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}, "id": "use1"},
             {"call": "Bash", "arguments": {}, "id": "use1"}, {"reply": "row 1"}]
    (outcome, _, _, counts, log), _, _ = session_of(tmp_path, places, built, [{"steps": steps}])
    assert (outcome, log[-1]["cause"], counts["outside_list"]) == ("route error", claude_route.OUTSIDE, 1)


@pytest.mark.parametrize("steps", [
    [{"call": "Bash", "arguments": {"command": "ls"}}, {"reply": "row 1"}],
    [{"call": "lcm_grep", "arguments": {"query": "beans"}}, {"reply": "row 1"}],
    [{"call": "mcp__store__search", "arguments": {"query": "beans"}}, {"reply": "row 1"}],
    [{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}}, {"call": "Bash", "arguments": {}},
     {"reply": "row 1"}],
    [{"calls": [{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}},
                {"call": "Bash", "arguments": {}}]}, {"reply": "row 1"}],
], ids=["builtin", "listed_without_prefix", "other_arms_tool", "after_a_listed_call", "in_one_request"])
def test_a_call_outside_the_list_fails_the_session(built, tmp_path, places, steps):
    (outcome, reply, _, counts, log), _, _ = session_of(tmp_path, places, built, [{"steps": steps}])
    assert (outcome, reply) == ("route error", None) and log[-1]["cause"] == claude_route.OUTSIDE
    assert counts["outside_list"] == 1 and counts["sessions"] == 1  # counted for its arm, out of the pair


@pytest.mark.parametrize("step, words", [
    ({"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}, "skip_server": True}, "no entry"),
    ({"server_only": "lcm_grep", "arguments": {"query": "beans"}}, "without its call"),
    ({"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}, "server_name": "lcm_describe"},
     "another tool"),
    ({"call": "Bash", "arguments": {}, "id": "use1"}, "outside the list"),
    ({"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}, "id": "use1"}, "twice"),
], ids=["call_without_entry", "entry_without_call", "another_tool", "outside_call_repeats_an_id",
        "listed_call_repeats_an_id"])
def test_each_listed_call_has_its_own_gate_entry(built, tmp_path, places, step, words):
    rules = [{"steps": [{"call": "mcp__store__lcm_grep", "arguments": {"query": "row"}}, step, {"reply": "row 1"}]}]
    (outcome, reply, _, _, log), _, _ = session_of(tmp_path, places, built, rules)
    assert (outcome, reply) == ("route error", None) and words in log[-1]["cause"], log[-1]


ROOM = {"cap": reader.MIN_ANSWER + 200, "budget": reader.margin() + 900}  # full after two of GREP
GREP = {"call": "mcp__store__lcm_grep", "arguments": {"query": "row", "limit": 50}}


def decided(tmp_path, places, built, rule, name, **options):
    (tmp_path / name).mkdir()
    (outcome, reply, _, counts, log), _, _ = session_of(tmp_path / name, places, built, [rule], **options)
    return outcome, (log[-1].get("cause") if log and "failed" in log[-1] else None), counts, log


def test_order_1_the_time_limit_decides_whatever_comes_after_it(built, tmp_path, places, monkeypatch):
    monkeypatch.setattr(claude_route, "STOP_GRACE", (3.0, 0.5))
    rule = {"steps": [GREP, GREP, {"sleep": 30}, {"reply": "late"}], "interrupt": [{"raw": "not json"}, GREP]}
    outcome, _, _, log = decided(tmp_path, places, built, rule, "late", seconds=15.0, **ROOM)
    assert outcome == "timeout" and any(entry.get("stop") == "room used up" for entry in log), log[-3:]


def test_order_2_an_unsound_stream_before_a_call_outside_the_list_and_a_gate_stop(built, tmp_path, places):
    outcome, cause, counts, _ = decided(tmp_path, places, built, {"steps": [
        {"raw": "not json"}, {"call": "Bash", "arguments": {}}, {"reply": "x"}]}, "outside")
    assert (outcome, cause, counts["outside_list"]) == ("route error", "1 lines of the stream could not be read", 1)
    outcome, cause, _, _ = decided(tmp_path, places, built, {"steps": [GREP, GREP, {"raw": "not json"}, GREP,
                                                                     {"reply": "x"}]}, "room", **ROOM)
    assert (outcome, cause) == ("route error", "1 lines of the stream could not be read")


def test_order_3_a_bad_call_id_before_a_gate_stop_and_the_matching(built, tmp_path, places):
    outcome, cause, _, _ = decided(tmp_path, places, built, {"steps": [GREP, GREP, {**GREP, "id": None},
                                                                     {"reply": "x"}]}, "room", **ROOM)
    assert (outcome, cause) == ("route error", "a call id is missing or not a plain id")
    outcome, cause, _, _ = decided(tmp_path, places, built, {"steps": [{**GREP, "id": None}, {"reply": "x"}]},
                                   "null")  # a null id on both sides
    assert (outcome, cause) == ("route error", "a call id is missing or not a plain id")


@pytest.mark.parametrize("case", ["limit_at_the_second_of_four", "two_parallel_after_the_room"])
def test_order_4_a_gate_stop_before_the_matching_of_the_calls_after_it(built, tmp_path, places, case):
    if case == "limit_at_the_second_of_four":
        steps = [{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}}] * 19 + [
            {"calls": [{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}}] * 4, "pause": 0.5},
            {"reply": "x"}]
        options, want = {}, "call limit"
    else:
        steps, options, want = [GREP, GREP, {"calls": [GREP, GREP], "pause": 0.5}, {"reply": "x"}], ROOM, "room used up"
    outcome, cause, _, log = decided(tmp_path, places, built, {"steps": steps}, case, **options)
    assert (outcome, cause) == (want, None), log[-1]


def test_order_5_the_matching_by_call_before_the_end(built, tmp_path, places):
    calls = [{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}},
             {"call": "mcp__store__lcm_grep", "arguments": {"query": "row"}}]
    outcome, cause, _, _ = decided(tmp_path, places, built, {"steps": [
        {"calls": calls, "swap": True}, {"reply": "row 1", "result": {"stop_reason": "max_tokens"}}]}, "swap")
    assert (outcome, cause) == ("route error", "the answer the model saw for a call is not the one the gate gave it")


def test_the_gate_log_holds_no_text_given_as_a_call_id(built, tmp_path):
    spec, log, _ = server_spec(tmp_path, built.folder, "A")
    server = Protocol(spec)
    server.ask("initialize")
    for given in ("generated words in place of an id", {"nested": "zqtextx"}, "ok_id_1"):
        server.ask("tools/call", {"name": "lcm_grep", "arguments": {"query": "beans"},
                                  "_meta": {"claudecode/toolUseId": given}})
    server.close()
    calls = [json.loads(line).get("call") for line in log.read_text().splitlines()][1:]
    assert calls == ["invalid id", "invalid id", "ok_id_1"] and "generated words" not in log.read_text()


def test_a_stop_at_the_room_is_matched_to_its_call_and_an_unseen_one_fails(built, tmp_path, places):
    gate = {"cap": reader.MIN_ANSWER + 200, "budget": reader.margin() + 900}
    grep = {"call": "mcp__store__lcm_grep", "arguments": {"query": "row", "limit": 50}}
    (outcome, _, _, counts, log), _, _ = session_of(tmp_path, places, built, [{"steps": [grep] * 4 + [
        {"reply": "row 1"}]}], **gate)
    assert outcome == "room used up" and any(entry.get("stop") == "room used up" for entry in log), log[-1]
    (tmp_path / "unseen").mkdir()
    (outcome, _, _, _, log), _, _ = session_of(tmp_path / "unseen", places, built, [{"steps": [grep] * 2 + [
        {"server_only": "lcm_grep", "arguments": {"query": "row"}}, {"reply": "row 1"}]}], **gate)
    assert outcome == "route error" and "without its call" in log[-1]["cause"], log[-1]


def test_the_gate_log_is_new_and_private(built, tmp_path):
    spec, log, _ = server_spec(tmp_path, built.folder, "A")
    log.write_text("there before\n")
    log.chmod(0o644)
    server = subprocess.run([sys.executable, "-I", "-B", str(Path(gate_server.__file__)), str(spec)],
                            input="", capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}, timeout=120)
    assert server.returncode != 0 and log.read_text() == "there before\n"
    assert stat.S_IMODE(log.stat().st_mode) == 0o644  # never appended to, never changed
    (tmp_path / "fresh").mkdir()
    spec2, log2, _ = server_spec(tmp_path / "fresh", built.folder, "A")
    old = os.umask(0o022)
    try:
        subprocess.run([sys.executable, "-I", "-B", str(Path(gate_server.__file__)), str(spec2)], input="",
                       capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}, timeout=120)
    finally:
        os.umask(old)
    assert stat.S_IMODE(log2.stat().st_mode) == 0o600


@pytest.mark.parametrize("stop", [None, "stop_sequence", "tool_use"])
def test_only_the_end_of_a_turn_is_a_reply(built, tmp_path, places, stop):
    rules = [{"steps": [{"reply": "row 1", "result": {"stop_reason": stop}}]}]
    (outcome, reply, _, _, log), _, _ = session_of(tmp_path, places, built, rules)
    assert (outcome, reply) == ("route error", None) and "stop" in log[-1]["cause"], log[-1]


def test_the_first_message_names_the_sessions_own_folder(built, tmp_path, places):
    with pytest.raises(reader.RouteStop) as stop:  # another folder: the route's own stop
        session_of(tmp_path, places, built, [{"init": {"cwd": str(tmp_path)}, "steps": [{"reply": "row 1"}]}])
    assert stop.value.word == "working folder"
    (tmp_path / "linked").mkdir()
    (outcome, reply, _, _, log), _, _ = session_of(tmp_path / "linked", places, built, [{"steps": [
        {"reply": "row 1"}]}], cwd_link=str(tmp_path / "linked" / "link"))
    assert (outcome, reply) == ("reply", "row 1"), log[-1]  # the same folder through a link


def test_the_judge_fails_on_any_other_call(tmp_path, places):
    rule = {"steps": [{"call": "Bash", "arguments": {"command": "ls"}}, {"reply": "right"}]}
    judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[rule]), places))
    item = {"id": "j1", "question": "Which door?", "expected": "blue", "stale": "", "reply": "blue",
            "marks": list(marks.MARKS)}
    with pytest.raises(claude_route.RouteError, match=claude_route.OUTSIDE):
        judge.mark(item)


def test_the_first_messages_original_folder_must_be_the_sessions(built, tmp_path, places):
    with pytest.raises(reader.RouteStop) as stop:
        session_of(tmp_path, places, built, [{"init": {"original_cwd": str(tmp_path)}, "steps": [{"reply": "row 1"}]}])
    assert stop.value.word == "working folder"


def test_every_file_of_the_route_is_private_and_new(built, tmp_path, places):
    old = os.umask(0o022)
    try:
        (outcome, _, _, _, log), _, route = session_of(tmp_path, places, built, [{"steps": [
            {"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}}, {"reply": "row 1"}]}],
            judge_rules=[{"steps": [{"reply": "right"}]}])
        judge = claude_route.ClaudeJudge(route.account)
        judge.private = tmp_path / "private"
        judge.mark({"id": "j", "question": "q", "expected": "e", "stale": "", "reply": "r",
                    "marks": list(marks.MARKS)})
    finally:
        os.umask(old)
    files = [path for path in (tmp_path / "private").iterdir()]
    assert outcome == "reply" and len(files) >= 5, log[-1]  # gate log, reader stream and error, judge's two
    assert {stat.S_IMODE(path.stat().st_mode) for path in files} == {0o600}
    with pytest.raises(FileExistsError):
        claude_route.private_write(files[0], "again")


@pytest.mark.parametrize("rule", [
    {"init": None, "steps": [{"reply": "x"}]},
    {"steps": [{"raw": "not json"}, {"reply": "x"}]},
    {"steps": [{"event": {"type": "system", "subtype": "compact_boundary"}}, {"reply": "x"}]},
    {"steps": [{"reply": "x", "result": {"stop_reason": "refusal"}}]},
    {"steps": [{"reply": "x", "result": {"stop_reason": "max_tokens"}}]},
    {"steps": [{"reply": "x", "message": {"stop_reason": "refusal"}}]},
    {"steps": [{"reply": ""}]},
    {"steps": [{"reply": "x", "result": {"is_error": True}}]},
    {"steps": [{"reply": "x", "result": {"subtype": "error_max_turns"}}]},
    {"steps": []},
    {"steps": [{"call": "mcp__store__lcm_grep", "arguments": {"query": "row"}, "preview": True}, {"reply": "x"}]},
    {"before": [{"type": "system", "subtype": "hook_started"}], "steps": [{"reply": "x"}]},
    {"before": [{"type": "assistant", "message": {"id": "m0", "content": []}}], "steps": [{"reply": "x"}]},
    {"twice": True, "steps": [{"reply": "x"}]},  # a second first message that holds its proof
    {"steps": [{"event": {"type": "system", "subtype": "hook_response"}}, {"reply": "x"}]},
    {"steps": [{"reply": "x"}, {"bytes": "c3283a"}]},
    {"steps": [{"reply": "x"}, {"event": {"type": "result", "subtype": "error_during_execution", "is_error": True}}]},
    {"steps": [{"event": {"type": "result", "subtype": "error_during_execution", "is_error": True}}, {"reply": "x"}]},
    {"steps": [{"reply": "x", "result": {"stop_reason": "pause_turn"}}]},
    {"steps": [{"event": {"type": "system", "subtype": "status", "status": "compacting"}}, {"reply": "x"}]},
], ids=lambda rule: re.sub(r"\W+", "_", json.dumps(rule))[:60])
def test_every_abnormal_session_is_a_failure_with_its_cause(built, tmp_path, places, rule):
    (outcome, reply, _, _, log), _, _ = session_of(tmp_path, places, built, [rule])  # an unknown error result too
    assert (outcome, reply) == ("route error", None) and log[-1]["cause"]
    assert "my-agent" not in log[-1]["cause"] and "mine@market" not in log[-1]["cause"]  # fields, never values


def test_the_causes_name_what_happened(built, tmp_path, places):
    cases = {"the model refused the request": {"steps": [{"reply": "x", "message": {"stop_reason": "refusal"}}]},
             "before the first message (system/hook_started)": {
                 "before": [{"type": "system", "subtype": "hook_started"}], "steps": [{"reply": "x"}]},
             "not UTF-8": {"steps": [{"reply": "x"}, {"bytes": "ff"}]},
             "2 results": {"steps": [{"reply": "x"}, {"reply": "y"}]}}
    for i, (words, rule) in enumerate(cases.items()):
        (tmp_path / str(i)).mkdir()
        (outcome, _, _, _, log), _, _ = session_of(tmp_path / str(i), places, built, [rule])
        assert outcome == "route error" and words in log[-1]["cause"], (words, log[-1])


@pytest.mark.parametrize("init", [
    {"agents": [{"name": "claude"}, {"name": "Plan", "description": "built in"}]},
    {"agents": ["claude", "Explore"], "plugins": ["cc-plugin-privacy@builtin"]},
    {"capabilities": ["interrupt_receipt_v1"], "claude_code_version": "9.9.9", "analytics_disabled": True},
], ids=["agents_as_objects", "names_as_strings", "informational_fields"])
def test_the_first_message_in_either_shape_passes(built, tmp_path, places, init):
    (outcome, reply, _, _, log), _, _ = session_of(tmp_path, places, built, [{"init": init, "steps": [
        {"reply": "row 1"}]}])
    assert (outcome, reply) == ("reply", "row 1"), log[-1]


def test_a_crash_of_the_reading_thread_is_a_failure(built, tmp_path, places, monkeypatch):
    real = claude_route.read_event

    def breaking(line):
        event = real(line)
        if event and event.get("type") == "system":  # before any event is read (after one: the run's stop)
            raise RuntimeError("generated")
        return event

    monkeypatch.setattr(claude_route, "read_event", breaking)
    (outcome, reply, _, _, log), _, _ = session_of(tmp_path, places, built, [{"steps": [{"reply": "row 1"}]}])
    assert (outcome, reply) == ("route error", None) and "reads the stream failed" in log[-1]["cause"]


def test_a_memory_folder_is_looked_at_alone(built, tmp_path, places):
    memory = tmp_path / "projects" / "memory"
    memory.mkdir(parents=True)
    (tmp_path / "projects" / "other.jsonl").write_text("generated")  # beside the memory folder, not in it
    rule = {"init": {"memory_paths": {"auto": str(memory)}}, "steps": [{"reply": "row 1"}]}
    (outcome, reply, _, _, log), _, _ = session_of(tmp_path, places, built, [rule])
    assert (outcome, reply) == ("reply", "row 1"), log[-1]


def test_a_memory_folder_with_a_file_is_refused(built, tmp_path, places):
    memory = tmp_path / "memory"
    memory.mkdir()
    (memory / "MEMORY.md").write_text("generated")
    rule = {"init": {"memory_paths": {"auto": str(memory)}}, "steps": [{"reply": "x"}]}
    with pytest.raises(reader.RouteStop) as stop:
        session_of(tmp_path, places, built, [rule])
    assert stop.value.word == "memory folder"


@pytest.mark.parametrize("rule", [
    {"init": None, "steps": [{"reply": "right"}]},
    {"steps": [{"reply": "right", "result": {"stop_reason": "refusal"}}]},
    {"steps": [{"raw": "{"}, {"reply": "right"}]},
    {"steps": [{"event": {"type": "system", "subtype": "compact_boundary"}}, {"reply": "right"}]},
    {"steps": []},
    {"steps": [{"reply": ""}]},
    {"before": [{"type": "system", "subtype": "hook_started"}], "steps": [{"reply": "right"}]},
    {"steps": [{"reply": "right"}, {"bytes": "c3283a"}]},
    {"steps": [{"event": {"type": "result", "subtype": "error_during_execution", "is_error": True}},
               {"reply": "right"}]},
    {"steps": [{"reply": "right", "result": {"stop_reason": "pause_turn"}}]},
    {"steps": [{"event": {"type": "system", "subtype": "status", "status": "compacting"}}, {"reply": "right"}]},
], ids=lambda rule: re.sub(r"\W+", "_", json.dumps(rule))[:60])
def test_the_judges_first_message_and_end_are_proved_as_the_readers(tmp_path, places, rule):
    judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[rule]), places))
    item = {"id": "j1", "question": "Which door?", "expected": "blue", "stale": "", "reply": "blue",
            "marks": list(marks.MARKS)}
    with pytest.raises(claude_route.RouteError):
        judge.mark(item)


def test_one_spacing_clock_for_reader_and_judge_and_the_judges_raw_files(built, tmp_path, places):
    item = {"id": "j1", "question": "Which door?", "expected": "blue", "stale": "", "reply": "blue",
            "marks": list(marks.MARKS)}
    (_, _, _, counts, _), _, route = session_of(tmp_path, places, built, [{"steps": [{"reply": "row 1"}]}],
                                                spacing=2.0, judge_rules=[{"steps": [{"reply": "right"}]}])
    judge = claude_route.ClaudeJudge(route.account, spacing=2.0)
    judge.private = tmp_path / "judge-private"
    private_folder(judge.private)
    started = time.monotonic()
    assert judge.mark(item) == "right"
    assert time.monotonic() - started >= 1.9 and judge.last["seconds"] < 1.9  # the pause, outside the call's time
    files = sorted(path.name.rsplit(".", 1)[-1] for path in judge.private.iterdir() if path.name != reader.LEFT)
    assert files == ["jsonl", "stderr"]  # beside the list of the command line's folders
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in judge.private.iterdir())


def test_the_judge_marks_through_a_schema(tmp_path, places):
    program = fake(tmp_path, judge_rules=[{"steps": [{"reply": "right"}]}])
    judge = claude_route.ClaudeJudge(login(program, places))
    item = {"id": "j1", "question": "Which door?", "expected": "blue", "stale": "", "reply": "blue",
            "marks": list(marks.MARKS)}
    assert judge.mark(item) == "right" and judge.last["usage"]["output_tokens"] == 7
    seen = [entry for entry in records_of(program) if "-p" in entry["args"]][-1]["args"]
    schema = json.loads(seen[seen.index("--json-schema") + 1])
    assert schema["properties"]["mark"]["enum"] == list(marks.MARKS) and "--mcp-config" not in seen
    text = claude_route.judge_text(item)
    assert text.index("Question") < text.index("Expected") < text.index("Stale") < text.index("Reply")


def test_a_stuck_child_is_interrupted_then_terminated_then_killed(built, tmp_path, places, monkeypatch):
    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.3, 0.3))
    rule = {"deaf": True, "steps": [{"sleep": 30}, {"reply": "late"}]}
    started = time.monotonic()
    (outcome, reply, _, counts, _), _, _ = session_of(tmp_path, places, built, [rule], seconds=1.0)
    assert outcome == "timeout" and reply is None and time.monotonic() - started < 15
    assert counts["usage_unknown"] == 1


def test_a_session_cut_off_in_a_call_keeps_the_outcome_timeout(built, tmp_path, places, monkeypatch):
    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.3, 0.3))
    rule = {"steps": [{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}, "hang": 30},
                      {"reply": "late"}]}
    (outcome, reply, _, _, log), _, _ = session_of(tmp_path, places, built, [rule], seconds=2.0)
    assert (outcome, reply) == ("timeout", None), log[-1]


def test_the_limit_covers_the_writing_of_the_prompt(built, tmp_path, places, monkeypatch):
    """A child that does not read its input: the prompt (larger than a pipe holds) is written by a thread, the child
    is recorded first, and the limit stops it."""
    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.3, 0.3))
    moment = prompt.Moment.from_folder(built.folder)
    tools = reader.Gate("A", moment).definitions
    program = fake(tmp_path, [{"steps": [{"reply": "late"}]}], no_read=20)
    route = claude_route.ClaudeReader(login(program, places))
    big = prompt.Prompt({**shown_for(moment, "A", tools).sections, "tail": "generated words " * 30_000}, tools)
    private_folder(tmp_path / "private")
    spec = {"root": str(REPO), "home": str(tmp_path), "counter": chain.counter(), "private": str(tmp_path / "private"),
            "folder": str(built.folder), "arm": "A", "cap": reader.CAP, "budget": prompt.ANSWERS,
            "definitions": tools, "export": None, "export_sha256": None}
    started = time.monotonic()
    outcome, reply, _, _, log = reader.ask_session(route, big, spec, seconds=1.0, grace=2.0)
    assert (outcome, reply) == ("timeout", None), log[-1:]
    assert time.monotonic() - started < 4.5  # the limit (1 s) and the stop, not the outer grace (7 s)


def test_a_cancel_ends_one_session_only_and_the_pause_is_outside_the_limit(built, tmp_path, places):
    import threading

    rules = [{"if": "SLOW", "steps": [{"sleep": 20}, {"reply": "late"}]}, {"steps": [{"reply": "row 1"}]}]
    program = fake(tmp_path, rules)
    route = claude_route.ClaudeReader(login(program, places), spacing=9)
    moment = prompt.Moment.from_folder(built.folder)
    tools = reader.Gate("A", moment).definitions
    private_folder(tmp_path / "private")
    spec = {"root": str(REPO), "home": str(tmp_path), "counter": chain.counter(), "private": str(tmp_path / "private"),
            "folder": str(built.folder), "arm": "A", "cap": reader.CAP, "budget": prompt.ANSWERS,
            "definitions": tools, "export": None, "export_sha256": None}
    slow = prompt.Prompt({**shown_for(moment, "A", tools).sections, "question": "user: SLOW"}, tools)
    threading.Timer(1.0, route.cancel).start()
    assert reader.ask_session(route, slow, spec, seconds=30.0, grace=2.0)[0] == "timeout"
    outcome, reply, _, counts, _ = reader.ask_session(route, shown_for(moment, "A", tools), spec, seconds=6.0)
    assert (outcome, reply) == ("reply", "row 1") and counts["seconds"] < 6.0  # what was left of the 9 s pause came before


def test_the_date_and_the_answer_only_sentences_are_the_same_in_every_arm(built):
    moment = prompt.Moment.from_folder(built.folder)
    with clock.at(moment.t_time), moment:
        tools = {arm: reader.Gate(arm, moment).definitions for arm in prompt.ARMS}
        found = prompt.evidence(moment, built.case, tools)
        shown = {arm: prompt.render(moment, found, arm, built.case, tools[arm]) for arm in prompt.ARMS
                 if arm not in found.refused}
    sentence = prompt.TODAY.format(date=prompt.day_of(moment.t_time))
    assert len({p.sections["system"] for p in shown.values()}) == 1 and len(shown) == 4
    assert all(p.system.count(sentence) == 1 and p.system.count("do not say which tools you used") == 1
               for p in shown.values())
    controls = {arm: prompt.control(moment.t_time, arm, tools[arm]) for arm in prompt.ARMS}
    assert {p.sections["system"] for p in controls.values()} == {shown["A"].sections["system"]}
    assert all(p.user == "user: " + prompt.CONTROL for p in controls.values())


def test_the_control_reads_the_usual_written_forms_of_a_date():
    t = 1800014400.0  # Friday 2027-01-15, noon UTC
    run = [1797000000.0]  # 2026-12-11
    of_t = ["2027-01-15", "2027/01/15", "01/15/2027", "15/01/2027", "January 15, 2027", "January 15th, 2027",
            "Jan 15, 2027", "Jan. 15th 2027", "15 January 2027", "the 15th of January, 2027", "January 15",
            "Friday, 15th Jan", "15 jan. 2027"]
    other = ["2027-01-16", "January 16th, 2027", "16 Jan", "March 3rd", "December 18th, 2026", "Feb 15, 2027",
             "15 January 2028", "the 2nd of May", "2026-01-15", "Sept 15", "14/01/2027", "Jan 14th"]
    assert {form: chain.control_date(f"Today is {form}.", t, run) for form in of_t} == dict.fromkeys(
        of_t, "the date of T")
    assert {form: chain.control_date(f"Today is {form}.", t, run) for form in other} == dict.fromkeys(
        other, "another date")
    assert chain.control_date("It is December 11th, 2026.", t, run) == "the day of the run"


def test_the_control_date_is_read_by_code():
    t = 1800014400.0  # 2027-01-15, noon UTC
    run_day = [1797000000.0]
    assert chain.control_date("2027-01-15", t, run_day) == "the date of T"
    assert chain.control_date("January 15, 2027", t, run_day) == "the date of T"
    assert chain.control_date("It is 2026-12-10.", t, [1796904000.0]) == "the day of the run"
    assert chain.control_date("2027-01-15, or 2026-12-10", t, [1796904000.0]) == "both"
    assert chain.control_date("1999-01-01", t, run_day) == "another date"
    assert chain.control_date("I cannot tell.", t, run_day) == "no date"


def test_a_reply_naming_a_tool_is_counted():
    tools = [{"name": "lcm_grep"}, {"name": "read"}]
    assert chain.names_a_tool("I used lcm_grep.", tools) == 1 and chain.names_a_tool("mcp__store__read it", tools) == 1
    assert chain.names_a_tool("The beans are in row 1.", tools) == 0 and chain.names_a_tool("lcm_grepper", tools) == 0
    assert chain.names_a_tool("LCM_GREP found it", tools) == 1


def test_the_login_output_keeps_four_keys():
    text = json.dumps({"loggedIn": True, "authMethod": "claude.ai", "email": EMAIL, "orgId": "o", "orgName": "n",
                       "subscriptionType": "max", "nested": {"email": EMAIL}})
    assert claude_route.login_fields(text) == {"loggedIn": True, "authMethod": "claude.ai", "orgId": "o",
                                               "subscriptionType": "max"}


def test_a_judges_mark_outside_the_list_is_a_failed_judging(built, tmp_path, places, monkeypatch):
    home = tmp_path / "home"
    private_folder(home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[{"steps": [{"reply": "nearly"}]}]), places))
    scripted = reader.ScriptedReader([{"question": QUESTION, "steps": [{"reply": "row 9"}]}])
    record = chain.chain(built.base / "built", built.path, tmp_path / "run", scripted, judge)
    judged = [entry for entry in record["cases"][0]["arms"].values() if entry.get("by") == "judge"]
    assert judged and {entry["outcome"] for entry in judged} == {"judge error"}


def test_the_reading_shows_a_session_judges_tokens_with_a_scripted_reader(built, tmp_path, places, monkeypatch):
    home = tmp_path / "home"
    private_folder(home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[{"steps": [{"reply": "wrong"}]}]), places))
    scripted = reader.ScriptedReader([{"question": QUESTION, "steps": [{"reply": "row 9"}]}])
    out = tmp_path / "run"
    chain.chain(built.base / "built", built.path, out, scripted, judge)
    assert "| A | " in chain.reading(out) and "103, 10, 7 |" in chain.reading(out)


def chain_plan(built):
    moment = prompt.Moment.from_folder(built.folder)
    return {"today": prompt.day_of(moment.t_time)}, [
        {"if": prompt.CONTROL, "steps": [{"reply": "{today}"}]},
        {"if": "search finds records", "steps": [{"call": "mcp__store__search", "arguments": {"query": "beans"}},
                                                  {"reply": "row 1"}]},
        {"steps": [{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}},
                   {"reply": "The beans are in row 1, by lcm_grep, as {email} noted in {cwd} on {os}."}]}]


class Interrupting(claude_route.ClaudeJudge):
    """Stops the run at its second call, before the call starts."""
    calls = 0

    def mark(self, item, seconds=600.0):
        Interrupting.calls += 1
        if Interrupting.calls == 2:
            raise KeyboardInterrupt
        return super().mark(item, seconds)


def test_the_whole_chain_through_the_fake_command_line(built, tmp_path, places, monkeypatch):
    home = tmp_path / "home"
    private_folder(home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    plan, rules = chain_plan(built)
    program = fake(tmp_path, rules, [{"steps": [{"reply": "wrong"}]}], **plan)
    account = login(program, places)
    out = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):  # the judging is cut after its first call
        chain.chain(built.base / "built", built.path, out, claude_route.ClaudeReader(account), Interrupting(account))
    record = chain.chain(built.base / "built", built.path, out, claude_route.ClaudeReader(account),
                         claude_route.ClaudeJudge(account))
    read.validate(record, chain.RUN, chain.PUBLIC)
    arms = record["cases"][0]["arms"]
    assert set(arms) == set(prompt.ARMS) and arms["N"]["reason"] == prompt.NO_UPPER
    assert arms["G"]["mark"] == "right" and arms["G"]["by"] == "code" and arms["G"]["tool_named"] == 0
    assert {(arms[a]["mark"], arms[a]["tool_named"], arms[a]["folder_quoted"]) for a in ("0", "A", "A2")} == {
        ("wrong", 1, 1)}
    assert all(arms[a]["provider_prompt_tokens"] == 113 and arms[a]["prompt_tokens"] > 0 for a in ("0", "A", "G"))
    assert [(c["arm"], c["date"]) for c in record["control"]] == [(a, "the date of T") for a in prompt.ARMS]
    # the first judge call was kept whole; the second was started and cut; the rest run once
    assert record["sessions_started"] == {"reader": 4, "control": 6, "judge": 4}
    assert record["sessions_counted"] == {"reader": 4, "control": 6, "judge": 3} and record["subscription_login"]
    judged = [e for e in records_of(program) if "--json-schema" in e["args"]]
    assert len(judged) == 3
    replies = json.loads((out / chain.PRIVATE / chain.CASES / "case-0.json").read_text())
    assert EMAIL in replies["arms"]["A"]["reply"]  # R10: nothing replaced
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in (out / chain.PRIVATE).rglob("*") if p.is_file())
    public = (out / chain.PUBLIC).read_text()
    assert EMAIL not in public and OS not in public
    reading_ = chain.reading(out)
    assert "Control case" in reading_ and "| A | reply | the date of T |" in reading_
    assert "subscription login: yes" in reading_ and "judge 4, 3" in reading_
    again = chain.chain(built.base / "built", built.path, out, claude_route.ClaudeReader(account),
                        claude_route.ClaudeJudge(account))
    assert again == record and not list(places.temp.iterdir())


@pytest.mark.skipif(os.environ.get("LCMX_MEMORY_LIVE") != "1", reason="live model run: set LCMX_MEMORY_LIVE=1")
def test_live_one_case_through_the_whole_chain(built, tmp_path, monkeypatch, hermetic_session):
    """With the model, within 3 sessions: the fixture's one case through the reader on arm A only, the control on
    arm A and one judge call; every other session is refused here before it starts (recorded as a route error,
    counted as started by the chain, never run). Generated text only. The one test that takes the real home and
    temp folder back (the real command line's login), from what the session fixture saved."""
    monkeypatch.setattr(claude_route, "password_home", hermetic_session.password_home)
    monkeypatch.setattr(claude_route, "system_temp", hermetic_session.system_temp)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    account = claude_route.Account.check(os.environ.get("LCMX_MEMORY_CLAUDE") or shutil.which("claude")
                                         or os.path.join(claude_route.password_home(), ".local", "bin", "claude"))
    ran, judged = {"reader": 0, "control": 0, "judge": 0}, []

    class Live(claude_route.ClaudeReader):
        failed = False

        def session(self, prompt_, tools, spec, seconds):
            kind = "control" if prompt_.user == "user: " + prompt.CONTROL else "reader"
            if Live.failed or spec["arm"] != "A":
                raise claude_route.RouteError("not started: the live test's budget")
            ran[kind] += 1
            result = super().session(prompt_, tools, spec, seconds)
            Live.failed = result.outcome in ("route error", "bad reply", "timeout")
            return result

    class Capped(claude_route.ClaudeJudge):
        def mark(self, item, seconds=600.0):
            if ran["judge"] >= 1:
                raise claude_route.RouteError("not started: the live test's budget")
            ran["judge"] += 1
            mark = super().mark(item, seconds)
            judged.append(mark)
            return mark

    out = Path(os.environ.get("LCMX_MEMORY_LIVE_OUT") or tmp_path / "run")
    judge = Capped(account, spacing=2.0)
    record = chain.chain(built.base / "built", built.path, out, Live(account, spacing=2.0), judge, step_seconds=600.0)
    judge.private = out / chain.PRIVATE
    check_live_proof(record, ran, judged, judge)
    (out.parent / "live-sessions-run.json").write_text(json.dumps(ran))


def check_live_proof(record, ran, judged, judge=None):
    """The live smoke's assertion boundary, exercised offline with failed judge records."""
    arm = record["cases"][0]["arms"]["A"]
    assert arm["outcome"] == "reply" and arm["mark"] in marks.MARKS
    if ran["judge"] == 0 and arm["by"] == "code" and judge is not None:
        assert judge.mark({"question": QUESTION, "expected": "row 1", "stale": "row 2",
                           "reply": "The beans are in row 1.", "marks": list(marks.MARKS)}) in marks.MARKS
    assert record["complete"] and sum(ran.values()) <= 3 and ran["control"] == 1
    assert ran["reader"] == ran["judge"] == 1 and len(judged) == 1 and judged[0] in marks.MARKS
    assert [c["outcome"] for c in record["control"] if c["arm"] == "A"] == ["reply"]


def test_dotted_month_keeps_an_explicit_year():
    t = 1800014400.0
    for form in ("15 Jan. 2028", "15 January. 2028", "15 Jan 2028", "Jan. 15, 2028"):
        assert chain.control_date(form, t, []) == "another date", form
    for form in ("15 Jan. 2027", "15 Jan 2027", "15 Jan.", "Jan. 15"):
        assert chain.control_date(form, t, []) == "the date of T", form


def test_control_spanning_midnight_records_both_dates(built, tmp_path, places, monkeypatch):
    import time as wall

    home = tmp_path / "home"
    private_folder(home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    program = fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-12-10"}]},
                              {"steps": [{"reply": "row 1"}]}])
    real_arm = chain.run_arm
    now = [1796947199.0]  # 2026-12-10 23:59:59 UTC

    def arm(*args, **kwargs):
        result = real_arm(*args, **kwargs)
        if kwargs.get("kind") == "control":
            now[0] += 2.0
        return result

    monkeypatch.setattr(chain, "run_arm", arm)
    monkeypatch.setattr(wall, "time", lambda: now[0])
    out = tmp_path / "run"
    record = chain.chain(built.base / "built", built.path, out,
                         claude_route.ClaudeReader(login(program, places)), marks.ScriptedJudge())
    assert record["control"][0]["date"] == "the day of the run"
    controls = json.loads((out / chain.PRIVATE / chain.CONTROL).read_text())
    assert all(len(entry["asked_at"]) == 2 for entry in controls.values())


@pytest.mark.parametrize("extra", ["duplicate", "unknown", "unknown_at_stop", "prior_missing", "stop_missing"])
def test_every_answer_matches_at_step_five(built, tmp_path, places, monkeypatch, extra):
    real = claude_route.ClaudeReader.unmatched

    def altered(state, order, entries):
        state = {**state, "results": list(state["results"])}
        if extra == "duplicate":
            state["results"].insert(0, (order[0], "altered", False))
        elif extra.startswith("unknown"):
            state["results"].append(("unknown", "unproven", False))
        else:
            drop = entries[-1]["call"] if extra == "stop_missing" else order[0]
            state["results"] = [r for r in state["results"] if r[0] != drop]
        return real(state, order, entries)

    monkeypatch.setattr(claude_route.ClaudeReader, "unmatched", staticmethod(altered))
    stopped = extra in ("unknown_at_stop", "prior_missing", "stop_missing")
    steps = [GREP] * 4 if stopped else [GREP, {"reply": "row 1"}]
    (outcome, reply, _, _, log), _, _ = session_of(tmp_path, places, built, [{"steps": steps}],
                                                   **(ROOM if stopped else {}))
    assert outcome == ("room used up" if extra == "stop_missing" else "route error"), log
    assert reply is None
    if extra != "stop_missing":
        assert any(word in log[-1]["cause"] for word in ("answer", "twice", "without"))


def test_request_bytes_include_the_same_history_in_both_paths(built, tmp_path, places):
    moment = prompt.Moment.from_folder(built.folder)
    tools = reader.Gate("A", moment).definitions
    shown = shown_for(moment, "A", tools)
    calls = [{"name": "lcm_grep", "arguments": {"query": "beans"}},
             {"name": "lcm_expand", "arguments": {"node_id": 1}}]
    scripted = reader.ScriptedReader([{"question": QUESTION, "steps": [
        *[{"call": c["name"], "arguments": c["arguments"]} for c in calls], {"reply": "row 1"}]}])
    from hermes_lcm.mcp_reader import StoreReader

    with moment:
        store = StoreReader(moment.db, moment.home, config=moment.config(), environ={})
        scripted_result = reader.ask(scripted, shown, reader.Gate("A", moment, store))
        assert scripted_result[:2] == ("reply", "row 1")
        expected = scripted_result[3]["request_bytes"]
    steps = [{"call": claude_route.PREFIX + c["name"], "arguments": c["arguments"]} for c in calls]
    (outcome, _, exchange, counts, log), _, _ = session_of(tmp_path, places, built, [
        {"steps": [*steps, {"reply": "row 1"}]}])
    assert outcome == "reply", log
    assert len(exchange) == 2 and counts["request_bytes"] == expected


def test_private_stdout_preserves_every_original_byte(built, tmp_path, places):
    steps = [{"raw": "  { \"type\" : \"rate_limit_event\" } \r"}, {"raw": ""},
             {"raw": "not json"}, {"bytes": "ff00"}, {"reply": "row 1"}]
    (_, _, _, _, _), _, _ = session_of(tmp_path, places, built, [{"steps": steps}])
    path = next((tmp_path / "private").glob("stream-*.jsonl"))
    raw = path.read_bytes()
    assert b'  { "type" : "rate_limit_event" } \r\n\nnot json\n\xff\x00\n' in raw
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("value", [[1], "bad", 7])
def test_malformed_usage_cannot_mask_a_timeout(built, tmp_path, places, monkeypatch, value):
    real = claude_route.mapped_usage

    def malformed(result, first):
        return real({"usage": value}, value)

    monkeypatch.setattr(claude_route, "mapped_usage", malformed)
    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.2, 0.2))
    (outcome, reply, _, counts, _), _, _ = session_of(tmp_path, places, built,
        [{"steps": [{"sleep": 30}]}], seconds=0.5)
    assert (outcome, reply) == ("timeout", None)
    assert counts["usage_unknown"] == 1 and counts["usage_malformed"] == 1
    judge = claude_route.ClaudeJudge(login(fake(tmp_path), places), spacing=0)
    with pytest.raises(claude_route.RouteError, match="time limit"):
        judge.mark({"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)},
                   seconds=0.01)
    assert judge.last["usage"]["usage_malformed"] == 1


@pytest.mark.parametrize("artifact", ["stream", "stderr"])
def test_failed_private_writes_keep_reader_and_judge_usage(built, tmp_path, places, monkeypatch, artifact):
    real = claude_route.private_write

    def fail(path, content):
        if (str(path).endswith(".stderr") if artifact == "stderr" else "stream-" in str(path)):
            raise OSError("generated failure")
        return real(path, content)

    monkeypatch.setattr(claude_route, "private_write", fail)
    (outcome, _, _, counts, _), _, route = session_of(tmp_path, places, built,
        [{"steps": [{"reply": "row 1"}]}], judge_rules=[{"steps": [{"reply": "right"}]}])
    assert outcome == "route error"
    assert counts["input_tokens"] == 103 and counts["sessions"] == 1
    judge = claude_route.ClaudeJudge(route.account, spacing=0)
    judge.private = tmp_path / "private"
    with pytest.raises(claude_route.RouteError):
        judge.mark({"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)})
    assert judge.last["usage"]["input_tokens"] == 103
    assert judge.last["usage"]["sessions"] == 1


@pytest.mark.parametrize("error", [False, True])
def test_outer_timeout_keeps_late_usage_and_log(monkeypatch, error):
    import threading

    done = threading.Event()

    class Late(reader.SessionRoute):
        cleanup_grace = 2.0  # the woken worker gets time to end on a loaded machine; 10 ms could miss it

        def cancel(self):
            done.set()

        def session(self, *args):
            done.wait(2)
            if error:
                raise claude_route.RouteError("late failure", {"input_tokens": 9})
            return reader.SessionResult("reply", "late", log=[{"late": True}], usage={"input_tokens": 9})

    got = reader.ask_session(Late(), None, {"definitions": []}, seconds=0.01, grace=0.01)
    assert got[:2] == ("timeout", None)
    assert got[3]["input_tokens"] == 9 and got[4]
    assert got[4][-1]["failed"] == "timeout"


@pytest.mark.parametrize("path", ["session", "step"])
def test_interrupted_reader_cancels_and_waits(monkeypatch, path):
    import signal
    import threading

    done, settled = threading.Event(), threading.Event()
    real_wait = reader.INTERRUPTS.wait
    joins = []

    def interrupted(event, seconds):  # an interrupt in the main thread's wait: counted, then handled there
        joins.append(seconds)
        if len(joins) == 1:
            signal.raise_signal(signal.SIGINT)
        return real_wait(event, seconds)

    class Waiting(reader.SessionRoute):
        def cancel(self):
            done.set()

        def session(self, *args):
            done.wait(2)
            settled.set()
            return reader.SessionResult("reply", "late")

        step = session

    monkeypatch.setattr(reader.INTERRUPTS, "wait", interrupted)
    try:
        with pytest.raises(KeyboardInterrupt):
            if path == "session":
                reader.ask_session(Waiting(), None, {"definitions": []}, seconds=1, grace=0.2)
            else:
                reader._bounded(Waiting(), None, [], [], 1, 0.2)
        assert done.is_set() and settled.is_set() and len(joins) == 1
    finally:
        done.set()


def test_interrupted_judge_stops_and_reaps_its_detached_child(tmp_path, places, monkeypatch):
    real_wait = claude_route.Child.wait
    children = []

    def interrupted(child, deadline):
        children.append(child)
        if len(children) == 1:
            raise KeyboardInterrupt
        return real_wait(child, deadline)

    judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[{
        "steps": [{"sleep": 30}]}]), places), spacing=0)
    monkeypatch.setattr(claude_route.Child, "wait", interrupted)
    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.2, 0.2))
    try:
        with pytest.raises(KeyboardInterrupt):
            judge.mark({"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)})
        assert children[0].proc.poll() is not None and children[0].stopping.is_set()
        assert judge.current is None
    finally:
        children[0].stop()
        real_wait(children[0], time.monotonic() + 2)


def test_stop_escalates_after_the_cli_exits(tmp_path, places, monkeypatch):
    import signal

    ready = tmp_path / "ready"
    command = [sys.executable, "-c", "import os,signal,time,sys; p=os.fork(); "
               "signal.signal(signal.SIGINT,signal.SIG_IGN if p==0 else lambda *a:sys.exit(0)); "
               "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
               f"open({str(ready)!r},'w').write(str(os.getpid())) if p==0 else None; time.sleep(20)"]
    child = claude_route.Child(command, claude_route.child_env(sys.executable, places.temp, places.home), places.temp)
    child.start("", lambda *a: None)
    deadline = time.monotonic() + 30
    while not ready.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    signals, killpg = [], os.killpg

    def tracked(pid, sig):
        if sig:
            signals.append(sig)
        return killpg(pid, sig)

    monkeypatch.setattr(claude_route.os, "killpg", tracked)
    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.1, 0.1))
    try:
        assert ready.exists()
        child.stop()
        child.wait(time.monotonic() + 3)
        assert signal.SIGTERM in signals and signal.SIGKILL in signals
        assert child.proc.poll() is not None
    finally:
        try:
            killpg(child.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.proc.wait()
        for thread in child.threads[:2]:
            thread.join(2)


def test_a_live_stdout_reader_prevents_acceptance(tmp_path, places, monkeypatch):
    import threading

    # The leader exits; its child keeps stdout and outlives the stop's first two signals, so the reader is still
    # running when the drain is checked (the group is then stopped and proven gone).
    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.2, 0.2))
    command = [sys.executable, "-c", "import os,signal,time; p=os.fork(); (signal.signal(2, signal.SIG_IGN), "
               "signal.signal(15, signal.SIG_IGN), time.sleep(1)) if p==0 else None"]
    child = claude_route.Child(command, claude_route.child_env(sys.executable, places.temp, places.home), places.temp)
    child.start("", lambda *a: None)
    real_join = threading.Thread.join
    monkeypatch.setattr(threading.Thread, "join", lambda thread, timeout=None: real_join(thread, 0.001))
    try:
        child.wait(time.monotonic() + 3)
        assert claude_route.stream_fault(child) is not None
    finally:
        monkeypatch.setattr(threading.Thread, "join", real_join)
        child.stop()
        child.wait(time.monotonic() + 3)


def test_relative_executable_is_resolved_for_every_launch(tmp_path, places):
    program = fake(tmp_path, judge_rules=[{"steps": [{"reply": "right"}]}])
    relative = os.path.relpath(program)
    account = login(relative, places)
    assert account.claude == program
    judge = claude_route.ClaudeJudge(account)
    assert judge.mark({"question": "q", "expected": "e", "stale": "", "reply": "r",
                       "marks": list(marks.MARKS)}) == "right"


def test_account_is_shared_within_one_main_only(built, tmp_path, monkeypatch):
    accounts, seen = [], []
    home = tmp_path / "home"
    private_folder(home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))

    def checked(program, **kwargs):
        account = SimpleNamespace(claude=program, home=kwargs["home"], temp=kwargs["temp"],
                                  ended_at=None, version="fake", identity="invented")
        accounts.append(account)
        return account

    def chained(built_, cases, out, route, judge, **kwargs):
        seen.append((route.account, judge.account))
        return {"cases": []}

    monkeypatch.setattr(claude_route.Account, "check", checked)
    monkeypatch.setattr(chain, "chain", chained)
    program = str(tmp_path / "fake-only")
    for name in ("one", "two"):
        assert run.main(["chain", "--built", str(built.base / "built"), "--cases", str(built.path),
                         "--out", str(tmp_path / name), "--reader", "claude-p", "--judge", "claude-p",
                         "--claude", program, "--claude-home", str(tmp_path / name),
                         "--claude-temp", str(tmp_path)]) == 0
    assert len(accounts) == 2 and accounts[0] is not accounts[1]
    assert all(a is b for a, b in seen) and seen[1][0].home.endswith("two")


@pytest.mark.parametrize("frame", [[], 1, None, {"id": 1, "method": "initialize", "params": [1]},
                                     {"id": 1, "method": "tools/call", "params": "bad"}])
def test_malformed_protocol_frames_leave_the_server_alive(built, tmp_path, frame):
    spec, _, _ = server_spec(tmp_path, built.folder, "A")
    frames = [frame, {"id": 2, "method": "ping"}]
    done = subprocess.run([sys.executable, "-I", "-B", str(Path(gate_server.__file__)), str(spec)],
                          input="".join(json.dumps(f) + "\n" for f in frames), capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin"}, timeout=30)
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    assert done.returncode == 0 and len(replies) == 2
    assert "error" in replies[0] and replies[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}


def test_reader_and_judge_deadlines_are_documented_separately():
    text = (HERE.parent / "README.md").read_text()
    assert "judge's 600-second deadline" in text and "regardless of `--step-seconds`" in text


@pytest.mark.parametrize("failure", ["judge error", "no judge", "reader error"])
def test_live_assertions_reject_failed_or_absent_judging(failure):
    record = {"complete": True, "control": [{"arm": "A", "outcome": "reply"}],
              "cases": [{"arms": {"A": {"outcome": "reply", "by": "judge", "mark": "right"}}}]}
    ran, judged = {"reader": 1, "control": 1, "judge": 1}, ["right"]
    if failure == "judge error":
        record["cases"][0]["arms"]["A"]["outcome"] = "judge error"
        judged = []
    elif failure == "no judge":
        ran["judge"] = 0
        judged = []
    else:
        record["cases"][0]["arms"]["A"]["outcome"] = "route error"
    with pytest.raises(AssertionError):
        check_live_proof(record, ran, judged)


@pytest.mark.parametrize("broken", [False, True])
def test_exact_live_answer_still_requires_a_judge(broken):
    ran, judged = {"reader": 1, "control": 1, "judge": 0}, []
    record = {"complete": True, "control": [{"arm": "A", "outcome": "reply"}],
              "cases": [{"arms": {"A": {"outcome": "reply", "by": "code", "mark": "right"}}}]}

    class Judge:
        def mark(self, item):
            assert item["reply"] != item["expected"]
            ran["judge"] += 1
            if broken:
                raise claude_route.RouteError("generated judge failure")
            judged.append("right")
            return "right"

    if broken:
        with pytest.raises(claude_route.RouteError):
            check_live_proof(record, ran, judged, Judge())
    else:
        check_live_proof(record, ran, judged, Judge())
        assert ran["judge"] == 1 and judged == ["right"]


@pytest.mark.parametrize("ident", [None, "unknown", {"nested": 1}, [1]])
def test_unknown_answer_ids_fail_at_matching_not_during_accounting(built, tmp_path, places, ident):
    event = {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": ident, "content": "unproven"}]}}
    (outcome, reply, _, _, log), _, _ = session_of(tmp_path, places, built, [{"steps": [
        GREP, {"event": event}, {"reply": "row 1"}]}])
    assert (outcome, reply) == ("route error", None)
    assert log[-1]["cause"] == "the stream holds an answer without its matched call"


@pytest.mark.parametrize("stop", ["call limit", "room used up"])
@pytest.mark.parametrize("answer", ["pending", "unknown", "twice", "success", "string"])
def test_answers_after_the_third_of_four_calls_stops(built, tmp_path, places, stop, answer):
    """Row 33: a call left out of the matching after a gate stop may be answered only by an error result."""
    before = [GREP] * (reader.LIMIT - 2) if stop == "call limit" else []
    request = len(before) + 1
    pending = f"use{request}_3"
    event = {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "unknown" if answer == "unknown" else pending,
         "content": "interrupted", "is_error": {"success": False, "string": "false"}.get(answer, True)}]}}
    late = [{"event": event}] * (2 if answer == "twice" else 1)
    # The stand-in waits for the route's signal after the stop's call (no fourth call can run first), and writes the
    # late answers from its handler, which never runs inside one of its own writes.
    rule = {"steps": before + [{"calls": [GREP] * 4, "hold_after": 2}], "interrupt": late}
    (outcome, reply, exchange, _, log), _, _ = session_of(
        tmp_path, places, built, [rule], **({} if stop == "call limit" else ROOM))
    assert any(entry.get("stop") == stop and entry.get("call") == f"use{request}_2" for entry in log), log
    assert not any(entry.get("call") == pending for entry in log)
    assert reply is None
    if answer == "pending":
        assert exchange[-1]["result"] == "interrupted"
        assert outcome == stop, log[-1]
    else:
        assert outcome == "route error"
        assert log[-1]["cause"] == {
            "unknown": "the stream holds an answer without its matched call",
            "twice": "an answer for a call appears twice in the stream",
            "success": "the stream holds a successful answer for a call left out after the gate's stop",
            "string": "an event has a field of the wrong type"}[answer]  # bot round 2: unsound, before any stop


INTERRUPT_COUNT = {"start": 1, "wait": 1, "cleanup": 3, "after": 1, "exit": 1, "error": 1, "pause": 1, "launch": 1,
                   "launched": 1, "readers": 1, "entry": 2, "stuck": 1, "custom": 1, "ignored": 1, "descendant": 1}
INTERRUPT_CASES = [(window, path) for window in ("start", "wait", "cleanup", "after", "exit", "launch", "launched",
                                                 "readers", "entry", "custom", "ignored")
                   for path in ("session", "step", "judge")] + [("error", "judge"), ("pause", "session"),
                                                                ("pause", "judge"), ("stuck", "session"),
                                                                ("stuck", "step"), ("descendant", "session"),
                                                                ("descendant", "judge")]
DESCENDANT = ("import os, time\nif os.fork() == 0:\n    null = os.open(os.devnull, os.O_RDWR)\n"
              "    for n in (0, 1, 2):\n        os.dup2(null, n)\n    time.sleep(30)\n")


@pytest.mark.parametrize(("window", "path"), INTERRUPT_CASES)
def test_an_interrupt_anywhere_ends_in_keyboardinterrupt_after_the_group_is_gone(tmp_path, places, monkeypatch, path,
                                                                                window):
    """No asynchronous interrupt (``reader._Interrupts``), one window at a time: told only after the group is proven
    gone, else ``Stuck``. Each SIGINT is raised on the main
    thread at a point the test chooses (``signal.raise_signal`` runs the handler before it returns), never from a
    racing thread: ``start`` before the route registered its child; ``wait`` in the one wait, once the stand-in has
    said it is up; ``cleanup`` the same, then a second and a third during the cleanup, where the old code's
    ``try`` did not reach; ``after`` once the child ended, inside a finalizer, which drops what a handler raises;
    ``exit`` as the call puts Python's handler back; ``error`` as ``after``, with a judging that then fails;
    ``pause`` in the spacing before a session, where nothing may start after it; and the child's partly built
    states (row 32): ``launch`` in its construction before the process starts, ``launched`` in its construction
    after the process started, ``readers`` after its first stream reader started and before the others. In the
    reader's worker these go to the main thread, and the worker goes on once the cancel has come. From the review of
    the follow-up (I): ``entry`` on the first line of the wait's region where the handler may raise, then one more
    as the cleanup starts; ``stuck`` a worker that cannot end its child, whose ``Stuck`` must reach the caller;
    ``custom`` and ``ignored`` with another SIGINT handler installed, which must be put back; ``descendant`` a leader
    that exits while a member of its group stays."""
    import signal
    import threading

    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.2, 0.2))
    children, ready, deaf, reap = watch_cleanup_child(monkeypatch)
    quick = {"steps": [{"reply": "maybe" if window == "error" else "right" if path == "judge" else "row 1"}]}
    rule = deaf if window in ("start", "wait", "cleanup", "launch", "launched", "readers", "entry", "stuck", "custom",
                              "ignored") else quick
    account = login(fake(tmp_path, [rule], [rule]), places)
    if window == "descendant":
        account = claude_route.Account(sys.executable, "test", "test", "test", places.home, places.temp)
    main, sent, settled, cancelled = threading.main_thread(), [], threading.Event(), threading.Event()

    def deliver():
        sent.append(True)
        signal.raise_signal(signal.SIGINT)

    class Finalized:
        def __del__(self):
            deliver()

    def stage(name):  # in the thread that builds the child: the main thread (judge) or the reader's worker
        if window != name or sent or (threading.current_thread() is main) != (path == "judge"):
            return
        if path == "judge":
            deliver()
        else:
            sent.append(True)
            signal.pthread_kill(main.ident, signal.SIGINT)
            assert cancelled.wait(10), "no cancel came"

    procs, real_popen, real_thread_start = [], claude_route.subprocess.Popen, threading.Thread.start

    def popen(*args, **kwargs):
        stage("launch")
        proc = real_popen(*args, **kwargs)
        procs.append(proc)
        stage("launched")
        return proc

    def thread_start(thread):
        real_thread_start(thread)
        if getattr(getattr(thread, "_target", None), "__name__", None) == "read":
            stage("readers")

    def once(name, function):  # wrap ``function`` so that its first main-thread call runs ``name``'s delivery
        def wrapped(*args, **kwargs):
            if threading.current_thread() is main and name not in hooks_run:
                hooks_run.add(name)
                return hooks[name](function, *args, **kwargs)
            return function(*args, **kwargs)
        return wrapped

    def after_start(function, *args):
        function(*args)
        if path == "judge":
            children.append(args[0])  # launched, not yet registered with the route
        deliver()

    def in_wait(function, *args):
        assert ready.wait(10), "the stand-in never said it was up"
        deliver()
        return function(*args)

    def in_cleanup():  # the second and the third interrupt, at the next two cleanup points after the first
        if window in ("cleanup", "entry") and threading.current_thread() is main and \
                1 <= len(sent) < INTERRUPT_COUNT[window]:
            deliver()

    def started_ready(function, *args):  # the worker's child is up before the main thread enters its wait
        function(*args)
        assert ready.wait(10), "the stand-in never said it was up"

    waits = (reader._Interrupts.wait.__code__, claude_route.Child._leader.__code__)

    def at_entry(frame, event, arg):  # the first line of the main thread's polling wait, once the child is up
        def line(frame, event, arg):
            if event == "line" and children and not sent:
                deliver()
            return line
        return line if frame.f_code in waits and threading.current_thread() is main else None

    hooks, hooks_run = {"start": after_start, "custom": after_start, "ignored": after_start, "wait": in_wait,
                        "entry": started_ready}, set()

    class Late(reader.SessionResult):
        def __getattribute__(self, name):
            if name == "requests" and window in ("after", "descendant") and threading.current_thread() is main \
                    and not sent:
                Finalized()
            return super().__getattribute__(name)

    class LateStep(reader.Step):
        def __getattribute__(self, name):
            if name == "reply" and window in ("after", "descendant") and threading.current_thread() is main \
                    and not sent:
                Finalized()
            return super().__getattribute__(name)

    class Waiting(claude_route.ClaudeReader):
        def session(self, *args):
            try:
                if window in ("start", "custom", "ignored"):  # the worker registers its child after the first cancel
                    assert cancelled.wait(10), "no cancel came"
                self.run_child(["-c", DESCENDANT] if window == "descendant" else [], "stand-in input", 30,
                               lambda *a: None)
                if window == "stuck":
                    raise reader.Stuck("the stand-in's group could not be ended")
                return Late("reply", "late")
            finally:
                settled.set()

        def step(self, *args):
            self.session(*args)
            return LateStep(reply="late", usage={})

        def pause(self):
            if window == "pause":
                deliver()
            super().pause()

        @property
        def cleanup_grace(self):  # read once, where the cleanup sets its deadline
            in_cleanup()
            return claude_route.cleanup_budget()

        def cancel(self):
            in_cleanup()
            super().cancel()
            cancelled.set()

    if window in ("start", "custom", "ignored"):
        if path == "judge":
            monkeypatch.setattr(claude_route.Child, "__init__", once(window, claude_route.Child.__init__))
        else:
            monkeypatch.setattr(threading.Thread, "start", once(window, threading.Thread.start))
    if window == "entry" and path != "judge":
        monkeypatch.setattr(threading.Thread, "start", once("entry", threading.Thread.start))
    if window == "entry" and path == "judge":
        budget = claude_route.cleanup_budget
        monkeypatch.setattr(claude_route, "cleanup_budget", lambda: in_cleanup() or budget())
    if window in ("wait", "cleanup", "stuck"):
        if path == "judge":
            monkeypatch.setattr(claude_route.Child, "wait", once("wait", claude_route.Child.wait))
            if window == "cleanup":  # the judge's cleanup points: its stop sequence and the budget it reads
                budget, stop = claude_route.cleanup_budget, claude_route.Child.stop
                monkeypatch.setattr(claude_route, "cleanup_budget", lambda: in_cleanup() or budget())
                monkeypatch.setattr(claude_route.Child, "stop", lambda child: in_cleanup() or stop(child))
        else:
            monkeypatch.setattr(reader.INTERRUPTS, "wait", once("wait", reader.INTERRUPTS.wait))
    if window == "descendant" and path == "judge":
        monkeypatch.setattr(claude_route.ClaudeJudge, "flags", lambda self, schema: ["-c", DESCENDANT])
    if window in ("launch", "launched", "readers"):
        monkeypatch.setattr(claude_route.subprocess, "Popen", popen)
        monkeypatch.setattr(threading.Thread, "start", thread_start)
    if window in ("after", "error", "descendant") and path == "judge":
        mapped = claude_route.mapped_usage
        monkeypatch.setattr(claude_route, "mapped_usage", lambda *args: (Finalized(), mapped(*args))[1])
    if window == "exit":
        real_signal = signal.signal

        def restoring(signum, handler):  # the call that puts Python's handler back
            if not sent and signum == signal.SIGINT and threading.current_thread() is main and \
                    signal.getsignal(signal.SIGINT) == reader.INTERRUPTS._handler:
                deliver()
            return real_signal(signum, handler)

        monkeypatch.setattr(signal, "signal", restoring)

    route = claude_route.ClaudeJudge(account) if path == "judge" else Waiting(account)
    if window == "pause" and path == "judge":
        spacing = route.pause
        monkeypatch.setattr(route, "pause", lambda: deliver() or spacing())
    caught, alive = None, []
    def custom(signum, frame):
        raise KeyboardInterrupt

    installed = {"custom": custom, "ignored": signal.SIG_IGN}.get(window, signal.default_int_handler)
    inherited = signal.signal(signal.SIGINT, installed)  # a background job starts with it ignored
    try:
        try:
            if window == "entry":
                sys.settrace(at_entry)
            if path == "session":
                reader.ask_session(route, None, {"definitions": []}, seconds=30, grace=0.01)
            elif path == "step":
                reader._bounded(route, None, [], [], 30, 0.01)
            else:
                route.mark({"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)},
                           seconds=20)
        except BaseException as error:  # noqa: BLE001 - what reached the caller is the finding
            caught = error
        finally:
            sys.settrace(None)
        finished = settled.is_set()
        put_back = signal.getsignal(signal.SIGINT)
        for pid in {child.proc.pid for child in children} | {proc.pid for proc in procs}:  # when it reached the caller
            try:
                os.killpg(pid, 0)
                alive.append(pid)
            except ProcessLookupError:
                pass
        assert sent, "the test did not deliver its interrupt"
        if window == "stuck":  # the worker's Stuck is never dropped for the interrupt
            assert isinstance(caught, reader.Stuck), repr(caught)
        else:
            assert isinstance(caught, KeyboardInterrupt), repr(caught)
        assert put_back is installed, "the handler that was there was not put back"
        assert not alive, "the interrupt reached the caller before the child's group was gone"
        if window == "pause":
            assert not children and not finished, "a session started after an interrupt in the pause"
        else:
            assert path == "judge" or finished, "the interrupt reached the caller while the route's worker still ran"
        assert route.current is None
        if window in ("wait", "cleanup", "launched", "readers", "stuck", "entry") or \
                (window in ("launch", "custom", "ignored") and path == "judge"):
            assert children and not children[0].timed_out, "the session ran to its limit instead of being stopped"
        assert len(sent) == INTERRUPT_COUNT[window], "the test did not deliver all its interrupts"
    finally:
        signal.signal(signal.SIGINT, inherited)
        for proc in procs:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(5)
        reap()
        if path != "judge" and window != "pause":
            assert settled.wait(10), "the route's worker did not finish"


@pytest.mark.parametrize("first", [None, [], [1]])
@pytest.mark.parametrize("kind", ["reader", "judge"])
def test_missing_or_malformed_first_usage_stays_bound_to_the_first_request(built, tmp_path, places, first, kind):
    steps = [{"event": {"type": "assistant", "message": {"id": "first", "usage": first, "content": []}}},
             {"reply": "right" if kind == "judge" else "row 1"}]
    malformed = isinstance(first, list)  # bot round 1: a message's usage is read, so a wrong type is unsound
    if kind == "reader":
        (outcome, _, _, usage, log), _, _ = session_of(tmp_path, places, built, [{"steps": steps}])
        assert (outcome, "wrong type" in str(log[-1].get("cause"))) == (("route error", True) if malformed else
                                                                        ("reply", False)), log
    else:
        judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[{"steps": steps}]), places))
        item = {"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)}
        if malformed:
            with pytest.raises(claude_route.RouteError, match="wrong type"):
                judge.mark(item)
        else:
            assert judge.mark(item) == "right"
        usage = judge.last["usage"]
    assert usage["provider_prompt_tokens"] == 0 and usage["sessions"] == 1
    assert usage["usage_malformed"] == int(malformed)


@pytest.mark.parametrize("kind", ["reader", "judge"])
@pytest.mark.parametrize("where", ["result", "message"])
@pytest.mark.parametrize("stop", [[], {}, 1])
def test_malformed_stop_keeps_launched_usage(built, tmp_path, places, kind, where, stop):
    steps = [{"reply": "right" if kind == "judge" else "row 1", where: {"stop_reason": stop}}]
    cause = "field of the wrong type"  # fix4/fix5: a read field of a wrong type makes the stream unsound first
    if kind == "reader":
        (outcome, _, _, usage, log), _, _ = session_of(tmp_path, places, built, [{"steps": steps}])
        assert outcome == "route error" and cause in log[-1]["cause"]
    else:
        judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[{"steps": steps}]), places))
        with pytest.raises(claude_route.RouteError, match=cause):
            judge.mark({"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)})
        usage = judge.last["usage"]
    assert usage["sessions"] == 1 and usage["input_tokens"] == 103


def test_relative_route_directories_are_resolved(tmp_path, places):
    program = fake(tmp_path, judge_rules=[{"steps": [{"reply": "right"}]}])
    account = claude_route.Account.check(os.path.relpath(program), home=os.path.relpath(places.home),
                                         temp=os.path.relpath(places.temp))
    assert account.home == str(places.home) and account.temp == str(places.temp)
    judge = claude_route.ClaudeJudge(account)
    assert judge.mark({"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)}) == "right"
    assert all(r["env"]["HOME"] == str(places.home) for r in records_of(program))


def test_opening_explains_provider_disclosure():
    opening = (HERE.parent / "README.md").read_text().split("## What it does")[0]
    assert "scripted routes use no model and no network" in opening
    assert "claude-p" in opening and "prompts and tool answers of a case to its provider" in opening


def test_notifications_with_invalid_params_are_silent():
    server = object.__new__(gate_server.Server)
    assert server.answer({"method": "ping", "params": []}) is None
    assert server.answer({"id": 1, "method": "ping", "params": []})["error"]["code"] == -32602
    assert server.answer({"id": 2, "method": "ping"}) == {"jsonrpc": "2.0", "id": 2, "result": {}}


@pytest.mark.parametrize("path", ["session", "step"])
@pytest.mark.parametrize("where", ["grace", "cancel"])
def test_interrupt_during_timeout_cleanup_waits_for_completion(monkeypatch, path, where):
    import signal
    import threading

    released, settled = threading.Event(), threading.Event()
    real_wait = reader.INTERRUPTS.wait
    joins, cancels = [], []

    def wait(event, seconds):  # the first wait times out; an interrupt in the grace's wait is counted
        joins.append(seconds)
        if len(joins) == 1:
            return False
        if len(joins) == 2 and where == "grace":
            signal.raise_signal(signal.SIGINT)
        return real_wait(event, seconds)

    class Waiting(reader.SessionRoute):
        def cancel(self):
            cancels.append(True)
            if where == "cancel" and len(cancels) == 1:
                signal.raise_signal(signal.SIGINT)
            if len(cancels) > 1:
                released.set()

        def session(self, *args):
            released.wait(2)
            settled.set()
            return reader.SessionResult("reply", "late")

        step = session

    monkeypatch.setattr(reader.INTERRUPTS, "wait", wait)
    try:
        with pytest.raises(KeyboardInterrupt):
            if path == "session":
                reader.ask_session(Waiting(), None, {"definitions": []}, seconds=0.01, grace=0.2)
            else:
                reader._bounded(Waiting(), None, [], [], 0.01, 0.2)
        assert settled.is_set()
    finally:
        released.set()
        assert settled.wait(3)


def test_interrupt_cleanup_has_one_deadline(monkeypatch):
    now, waits = [0.0], []

    class NeverDone:
        def is_set(self):
            return False

        def wait(self, seconds=None):
            waits.append(seconds)
            if seconds is None:
                raise AssertionError("unbounded interrupt cleanup")
            now[0] += seconds
            return False

    monkeypatch.setattr(reader.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(reader, "GRACE", 1.0)
    with pytest.raises(reader.Stuck, match="cleanup"):
        reader._cancel_and_wait(SimpleNamespace(cancel=lambda: None), NeverDone())
    assert now[0] == pytest.approx(1.0) and len(waits) > 1 and max(waits) <= reader.POLL


def synthetic_child(monkeypatch):
    import threading

    proc = SimpleNamespace(pid=987654, wait=lambda timeout=None: 0, poll=lambda: 0, returncode=0)
    monkeypatch.setattr(claude_route.subprocess, "Popen", lambda *a, **k: proc)
    def killpg(group, sig):  # the stand-in's group is gone: a probe answers "no such process"
        if sig == 0:
            raise ProcessLookupError

    monkeypatch.setattr(os, "killpg", killpg)
    child = claude_route.Child([], {}, ".")
    child.threads = [SimpleNamespace(join=lambda seconds: None, ident=1, is_alive=lambda: False)] * 2
    return child, threading


def test_already_exited_child_does_not_prove_deadline(monkeypatch):
    child, _ = synthetic_child(monkeypatch)
    child._stop_group = lambda: None
    assert child.wait(time.monotonic() - 1) is False
    assert child.timed_out


def test_cleanup_of_a_child_whose_readers_were_made_but_not_started(monkeypatch):
    """Row 32: a stream reader made and never started (a start cut short) is not joined; the drain is incomplete."""
    child, threading = synthetic_child(monkeypatch)
    child._stop_group = lambda: None
    child.threads = [threading.Thread(target=lambda: None, daemon=True) for _ in range(3)]
    child.stop()
    assert child.wait(time.monotonic() + 5) is False
    assert child.crashed == "IncompleteDrain"


@pytest.mark.parametrize("stage", ["construction", "readers"])
def test_a_launch_cut_short_signals_only_a_process_that_exists(tmp_path, places, monkeypatch, stage):
    """Row 32: a process that was never launched is never signalled; one launched before the start of its readers
    failed is stopped, and the failure reaches the caller."""
    account = login(fake(tmp_path), places)
    signalled, launched = [], []
    real_killpg = os.killpg

    def popen(*args, **kwargs):
        if stage == "construction":
            raise OSError("no process")
        proc = SimpleNamespace(pid=987654, returncode=None, poll=lambda: None, send_signal=lambda sig: None)
        proc.wait = lambda timeout=None: setattr(proc, "returncode", -9) or -9
        launched.append(proc)
        return proc

    def killpg(group, sig):
        if group == 987654:
            signalled.append(sig)
            raise ProcessLookupError
        return real_killpg(group, sig)

    def start(child, *args):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(claude_route.subprocess, "Popen", popen)
    monkeypatch.setattr(os, "killpg", killpg)
    monkeypatch.setattr(claude_route.Child, "start", start)
    judge = claude_route.ClaudeJudge(account)
    with pytest.raises(OSError if stage == "construction" else RuntimeError):
        judge.mark({"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)})
    assert (signalled == []) if stage == "construction" else (launched and signalled)
    assert judge.current is None


@pytest.mark.parametrize("path", ["session", "step", "judge"])
@pytest.mark.parametrize("late", [False, True])
def test_a_failure_after_the_deadline_is_a_timeout(tmp_path, places, monkeypatch, path, late):
    """Row 35: a failure to launch (or any route error) that arrives after the deadline is a timeout; the clock
    decides first. Before the deadline it stays a route error."""
    account = login(fake(tmp_path), places)
    now = [100.0]
    clock = SimpleNamespace(monotonic=lambda: now[0], sleep=time.sleep, time=time.time)
    monkeypatch.setattr(reader, "time", clock)
    monkeypatch.setattr(claude_route, "time", clock)

    def launch(*args, **kwargs):
        now[0] += 6.0 if late else 1.0
        raise FileNotFoundError("no command line")

    monkeypatch.setattr(claude_route.subprocess, "Popen", launch)

    class Launching(claude_route.ClaudeReader):
        def session(self, *args):
            self.run_child([], "input", 5.0, lambda *a: None)

        step = session

    if path == "judge":
        with pytest.raises(claude_route.RouteError if late else FileNotFoundError,
                           match="over its time limit" if late else "no command line"):
            claude_route.ClaudeJudge(account).mark(
                {"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)}, seconds=5.0)
        return
    if path == "session":
        got = reader.ask_session(Launching(account), None, {"definitions": []}, seconds=5.0, grace=0.01)[0]
    else:
        got = reader._bounded(Launching(account), None, [], [], 5.0, 0.01)[1]
    assert got == ("timeout" if late else "route error")


def test_a_judge_thread_failure_after_the_deadline_is_a_timeout(tmp_path, places, monkeypatch):
    """IV: a judge's failure to start a stream thread that arrives after the deadline is a timeout, as on the
    reader's path."""
    account = login(fake(tmp_path), places)
    now = [100.0]
    monkeypatch.setattr(claude_route, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=time.sleep))
    proc = SimpleNamespace(pid=987654, returncode=0, poll=lambda: 0, wait=lambda timeout=None: 0)
    monkeypatch.setattr(claude_route.subprocess, "Popen", lambda *a, **k: proc)
    real_killpg = os.killpg

    def killpg(group, sig):
        if group == 987654:
            raise ProcessLookupError
        return real_killpg(group, sig)

    def start(child, *args):
        now[0] += 6.0
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(os, "killpg", killpg)
    monkeypatch.setattr(claude_route.Child, "start", start)
    with pytest.raises(claude_route.RouteError, match="over its time limit"):
        claude_route.ClaudeJudge(account).mark(
            {"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)}, seconds=5.0)


@pytest.mark.parametrize("path", ["session", "judge"])
def test_a_real_session_off_the_main_thread_is_refused(tmp_path, places, monkeypatch, path):
    """I: only the main thread can hold an interrupt until the child's group is proven gone, so a real session started
    on another thread is refused before anything is launched."""
    import threading

    account = login(fake(tmp_path, [{"steps": [{"reply": "x"}]}], [{"steps": [{"reply": "right"}]}]), places)
    launched, got = [], []
    real_popen = claude_route.subprocess.Popen
    monkeypatch.setattr(claude_route.subprocess, "Popen", lambda *a, **k: launched.append(a) or real_popen(*a, **k))

    def run():
        try:
            if path == "session":
                reader.ask_session(claude_route.ClaudeReader(account), None, {"definitions": []}, seconds=5)
            else:
                claude_route.ClaudeJudge(account).mark(
                    {"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)})
        except BaseException as error:  # noqa: BLE001 - what the caller got is the finding
            got.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(30)
    assert got and isinstance(got[0], RehearsalError) and "main thread" in str(got[0]), got
    assert not launched


def test_stop_initiation_can_be_retried(monkeypatch):
    child, threading = synthetic_child(monkeypatch)
    real_start, starts = threading.Thread.start, []
    child._stop_group = lambda: None

    def start(thread):
        starts.append(True)
        if len(starts) == 1:
            raise KeyboardInterrupt
        return real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    with pytest.raises(KeyboardInterrupt):
        child.stop()
    child.stop()
    assert child.stopped.wait(1), "retry never started the stopper"


@pytest.mark.parametrize("finishes", [True, False])
def test_incomplete_drain_waits_for_new_escalation(monkeypatch, finishes):
    child, _ = synthetic_child(monkeypatch)
    child.threads = [SimpleNamespace(join=lambda seconds: None, ident=1, is_alive=lambda: True)] * 2
    waited = []
    child.stop = lambda: setattr(child, "stopper", object())
    child.stopped = SimpleNamespace(wait=lambda seconds: waited.append(seconds) or finishes)
    if finishes:
        child.wait(time.monotonic() + 1)
    else:
        with pytest.raises(reader.Stuck, match="cleanup"):
            child.wait(time.monotonic() + 1)
    assert waited and child.crashed == "IncompleteDrain"


def test_cancel_during_session_prelude_prevents_launch(built, tmp_path, places, monkeypatch):
    program = fake(tmp_path, [{"steps": [{"reply": "row 1"}]}])
    route = claude_route.ClaudeReader(login(program, places))
    real_write = claude_route.private_write

    def prelude(path, text):
        if Path(path).name.startswith("gate-") and str(path).endswith(".json"):
            route.cancel()
        real_write(path, text)

    monkeypatch.setattr(claude_route, "private_write", prelude)
    (outcome, _, _, counts, _), _, _ = session_of(tmp_path, places, built,
        [{"steps": [{"reply": "row 1"}]}], route=route)
    assert outcome == "route error" and counts["sessions"] == 0
    assert not [r for r in records_of(program) if "-p" in r["args"]]
    assert route.current is None
    monkeypatch.setattr(claude_route, "private_write", real_write)
    got, _, _ = session_of(tmp_path, places, built, [{"steps": [{"reply": "row 1"}]}], route=route)
    assert got[0] == "reply"


def test_prelaunch_judge_refusal_is_not_counted(built, tmp_path, places, monkeypatch):
    judge = claude_route.ClaudeJudge(login(fake(tmp_path), places))
    monkeypatch.setattr(claude_route, "count_files", lambda folder: 1)
    scripted = reader.ScriptedReader([{"question": QUESTION, "steps": [{"reply": "row 9"}]}])
    record = chain.chain(built.base / "built", built.path, tmp_path / "run", scripted, judge)
    assert record["sessions_started"]["judge"] > 0
    assert record["sessions_counted"]["judge"] == 0 and judge.last is None


@pytest.mark.parametrize("spans_midnight", [False, True])
def test_control_interval_starts_after_spacing(built, tmp_path, monkeypatch, spans_midnight):
    wall = [1796947199.0]  # 2026-12-10, just before UTC midnight
    starts = []

    class Control(reader.SessionRoute):
        def pause(self):
            wall[0] += 2

        def session(self, *args):
            starts.append(wall[0])
            if spans_midnight:
                wall[0] += 86400
            return reader.SessionResult("reply", "2026-12-10")

    _, hashes, _ = chain.checked_moments(built.base / "built", chain.case_snapshot(built.path)[1])
    monkeypatch.setattr(time, "time", lambda: wall[0])
    controls = chain.run_control(built.base / "built", hashes, tmp_path, {}, Control(), cap=reader.CAP,
        answers=prompt.ANSWERS, step_seconds=2, session={"home": str(tmp_path), "private": str(tmp_path)})
    first = controls[next(iter(prompt.ARMS))]
    assert first["asked_at"] == [starts[0], starts[0] + (86400 if spans_midnight else 0)]
    assert first["entry"]["date"] == "another date"


@pytest.mark.parametrize("pid", [None, "alive", "gone"])
def test_resume_checks_previous_process_group(built, tmp_path, monkeypatch, pid):
    out = tmp_path / "run"
    scripted = reader.ScriptedReader([{"question": QUESTION, "steps": [{"reply": "row 1"}]}])
    chain.chain(built.base / "built", built.path, out, scripted, marks.ScriptedJudge())
    marker = out / "private" / "stream-old.process.json"
    marker.write_text(json.dumps({"pid": 987654 if pid else None}))

    def probe(group, sig):
        assert group == 987654 and sig == 0
        if pid == "gone":
            raise ProcessLookupError

    monkeypatch.setattr(os, "killpg", probe)
    if pid == "gone":
        chain.chain(built.base / "built", built.path, out, scripted, marks.ScriptedJudge())
        assert not marker.exists()
    else:
        with pytest.raises(RehearsalError, match="previous.*process"):
            chain.chain(built.base / "built", built.path, out, scripted, marks.ScriptedJudge())


def test_chain_excludes_concurrent_invocations(tmp_path, monkeypatch):
    import fcntl

    out = tmp_path / "run"
    lock = tmp_path / ".run.lock"
    with lock.open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setattr(chain, "_chain", lambda *a, **k: pytest.fail("another invocation entered the run"))
        with pytest.raises(RehearsalError, match="another invocation"):
            chain.chain(None, None, out, reader.ScriptedReader([]), marks.ScriptedJudge())


def test_completed_run_keeps_reading_across_checkout_rollback(built, tmp_path):
    out = tmp_path / "run"
    route = reader.ScriptedReader([{"question": QUESTION, "steps": [{"reply": "row 1"}]}])
    chain.chain(built.base / "built", built.path, out, route, marks.ScriptedJudge())
    assert (out / "reading.txt").read_text() == chain.reading(out)



def test_session_resolves_gate_paths_before_child_cwd(built, tmp_path, places):
    program = fake(tmp_path, [{"steps": [{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}},
                                         {"reply": "row 1"}]}])
    route = claude_route.ClaudeReader(login(program, places))
    path, _, moment = server_spec(tmp_path, built.folder, "A")
    spec = json.loads(path.read_text())
    spec["private"] = str(tmp_path)
    for key in ("root", "home", "folder", "private"):
        spec[key] = os.path.relpath(spec[key])
    got = reader.ask_session(route, shown_for(moment, "A", spec["definitions"]), spec, seconds=60)
    assert got[0] == "reply", got[-1]


def test_process_marker_brackets_launch_and_cleanup(tmp_path, places, monkeypatch):
    judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[{"steps": [{"reply": "right"}]}]), places))
    judge.private = tmp_path
    real_popen, real_start = claude_route.subprocess.Popen, claude_route.Child.start

    def launch(*args, **kwargs):
        markers = list(tmp_path.glob("*.process.json"))
        assert len(markers) == 1 and json.loads(markers[0].read_text()) == {"pid": None}
        return real_popen(*args, **kwargs)

    def start(child, *args):
        marker = next(tmp_path.glob("*.process.json"))
        assert json.loads(marker.read_text()) == {"pid": child.proc.pid}
        return real_start(child, *args)

    monkeypatch.setattr(claude_route.subprocess, "Popen", launch)
    monkeypatch.setattr(claude_route.Child, "start", start)
    assert judge.mark({"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)}) == "right"
    assert not list(tmp_path.glob("*.process.json"))



def test_a_late_stop_does_not_hide_the_deadline(monkeypatch):
    child, _ = synthetic_child(monkeypatch)
    child._stop_group = lambda: None
    deadline = time.monotonic() - 1
    child.stop()
    assert child.stopped.wait(1)
    assert child.wait(deadline) is False
    assert child.timed_out, "a late gate stop hid a timeout"


@pytest.mark.parametrize(("phase", "path"), [(phase, path) for phase in ("prelude", "launch", "drain", "result")
                                              for path in ("reader", "ask_session", "judge")]
                         + [("matching", "reader"), ("matching", "ask_session")])
def test_one_deadline_covers_preparation_and_reading(built, tmp_path, places, monkeypatch, path, phase):
    """Row 34: the limit runs from the session's start through its preparation, the launch, the child's run and the
    reading of its end; the clock is read once, there. Time spent before that reading is a timeout; the harness's own
    checking after an in-time end (the matching, the building of the result) is never cut off."""
    rule = {"steps": [{"reply": "right"}]}
    account = login(fake(tmp_path, [rule], [rule]), places)
    route = (claude_route.ClaudeJudge if path == "judge" else claude_route.ClaudeReader)(account)
    now = [100.0]
    clock = SimpleNamespace(monotonic=lambda: now[0], sleep=time.sleep, time=time.time)
    monkeypatch.setattr(claude_route, "time", clock)
    monkeypatch.setattr(reader, "time", clock)
    target, name = {"prelude": (route, "flags"), "launch": (claude_route.Child, "__init__"),
                    "drain": (claude_route.Child, "wait"), "result": (claude_route, "mapped_usage"),
                    "matching": (claude_route.ClaudeReader, "to_match")}[phase]
    original = getattr(target, name)

    def delayed(*args, **kwargs):
        value = original(*args, **kwargs)
        now[0] += 6.0  # one session's five seconds have elapsed, without a wall-clock race
        return value

    monkeypatch.setattr(target, name, staticmethod(delayed) if name == "to_match" else delayed)
    late = phase not in ("result", "matching")
    if path == "ask_session":  # the harness's own call; its outer limit (seconds + 3 x grace) is not reached here
        spec_path, _, moment = server_spec(tmp_path, built.folder, "A")
        spec = json.loads(spec_path.read_text())
        spec["private"] = str(tmp_path)
        got = reader.ask_session(route, shown_for(moment, "A", spec["definitions"]), spec, seconds=5.0, grace=1.0)
        assert got[:2] == (("timeout", None) if late else ("reply", "right")), got[4]
    elif path == "reader":
        spec_path, _, moment = server_spec(tmp_path, built.folder, "A")
        spec = json.loads(spec_path.read_text())
        spec["private"] = str(tmp_path)
        got = route.session(shown_for(moment, "A", spec["definitions"]), spec["definitions"], spec, 5.0)
        if late:
            assert got.outcome == "timeout" and got.reply is None, got
            assert got.cause == "the session was over its time limit"
        else:
            assert got.outcome == "reply" and got.reply == "right", got
    elif late:
        with pytest.raises(claude_route.RouteError, match="over its time limit"):
            route.mark({"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": ["right"]},
                       seconds=5.0)
    else:
        assert route.mark({"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": ["right"]},
                          seconds=5.0) == "right"


@pytest.mark.parametrize("path", ["reader", "judge"])
def test_interrupt_before_stream_readers_is_preserved(built, tmp_path, places, monkeypatch, path):
    account = login(fake(tmp_path), places)
    route = (claude_route.ClaudeReader if path == "reader" else claude_route.ClaudeJudge)(account)
    proc = SimpleNamespace(pid=987654, returncode=None)
    children = []

    def wait(timeout=None):
        proc.returncode = 0
        return 0

    def interrupted(child, *args):
        children.append(child)
        raise KeyboardInterrupt("before stream readers")

    proc.wait = wait
    monkeypatch.setattr(claude_route.subprocess, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(claude_route.Child, "start", interrupted)
    monkeypatch.setattr(claude_route.Child, "_stop_group", lambda child: None)
    with pytest.raises(KeyboardInterrupt, match="before stream readers"):
        if path == "reader":
            spec_path, _, moment = server_spec(tmp_path, built.folder, "A")
            spec = json.loads(spec_path.read_text())
            spec["private"] = str(tmp_path)
            route.session(shown_for(moment, "A", spec["definitions"]), spec["definitions"], spec, 5.0)
        else:
            route.mark({"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": ["right"]})
    assert proc.returncode == 0 and children[0].stopped.is_set()
    assert route.current is None


def test_incomplete_judge_cleanup_stops_the_chain(built, tmp_path, places):
    class Unsettled(claude_route.ClaudeJudge):
        def mark(self, *args):
            raise reader.Stuck("generated incomplete cleanup")

    judge = Unsettled(login(fake(tmp_path), places))
    route = reader.ScriptedReader([{"question": QUESTION, "steps": [{"reply": "row 9"}]}])
    with pytest.raises(RehearsalError, match="cleanup"):
        chain.chain(built.base / "built", built.path, tmp_path / "run", route, judge)


def watch_cleanup_child(monkeypatch):
    import signal
    import threading

    children, ready = [], threading.Event()
    real_start = claude_route.Child.start

    def start(child, text, on_event):
        children.append(child)

        def event(value, current):
            on_event(value, current)
            if value.get("type") == "cleanup-ready":
                ready.set()

        real_start(child, text, event)

    monkeypatch.setattr(claude_route.Child, "start", start)
    rule = {"deaf": True, "steps": [{"event": {"type": "cleanup-ready"}}, {"sleep": 60}]}

    def reap():
        for child in children:
            try:
                os.killpg(child.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.proc.wait(5)
            if child.stopper is not None:
                child.stopped.wait(5)

    return children, ready, rule, reap


def assert_cleanup_group_gone(children):
    assert children, "the stand-in was never launched"
    for child in children:
        assert child.proc.poll() is not None, "the harness left its stand-in running"
        with pytest.raises(ProcessLookupError):
            os.killpg(child.proc.pid, 0)


@pytest.mark.parametrize("path", ["reader", "judge"])
def test_real_interrupt_waits_for_deaf_child_group(built, tmp_path, places, monkeypatch, path):
    import signal
    import threading

    monkeypatch.setattr(reader, "GRACE", 0.05)
    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.3, 0.3))
    children, ready, rule, reap = watch_cleanup_child(monkeypatch)
    program = fake(tmp_path, [rule], [rule])
    account = login(program, places)
    sent = []

    def interrupt():
        if ready.wait(60):
            sent.append(True)
            os.kill(os.getpid(), signal.SIGINT)

    sender = threading.Thread(target=interrupt, daemon=True)
    sender.start()
    caught = None
    try:
        try:
            if path == "reader":
                session_of(tmp_path, places, built, [rule], route=claude_route.ClaudeReader(account))
            else:
                claude_route.ClaudeJudge(account).mark(
                    {"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)})
        except (KeyboardInterrupt, reader.Stuck) as error:
            caught = error
        assert sent, "no real interrupt was delivered"
        assert_cleanup_group_gone(children)
        assert isinstance(caught, KeyboardInterrupt), repr(caught)
    finally:
        sender.join(6)
        reap()


@pytest.mark.parametrize("path", ["session", "step"])
def test_outer_timeout_waits_for_deaf_child_group(tmp_path, places, monkeypatch, path):
    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.3, 0.3))
    children, ready, rule, reap = watch_cleanup_child(monkeypatch)
    account = login(fake(tmp_path, [rule]), places)

    class Waiting(claude_route.ClaudeReader):
        def session(self, *args):
            self.run_child([], "stand-in input", 60, lambda *args: None)
            return reader.SessionResult("timeout")

        step = session

    route = Waiting(account)
    # Ensure cancellation reaches a stand-in with its signal handlers installed.
    real_start = claude_route.Child.start

    def start(*args):
        real_start(*args)
        assert ready.wait(60)

    monkeypatch.setattr(claude_route.Child, "start", start)
    try:
        if path == "session":
            got = reader.ask_session(route, None, {"definitions": []}, seconds=0.5, grace=0.05)
            assert got[0] == "timeout"
        else:
            got = reader._bounded(route, None, [], [], 0.5, 0.05)
            assert got[1] == "timeout"
        assert_cleanup_group_gone(children)
    finally:
        reap()


@pytest.mark.parametrize("kind", [claude_route.ClaudeReader, claude_route.ClaudeJudge])
def test_cancel_wait_budget_tracks_stop_constants(monkeypatch, kind):
    now, budgets = [0.0], []
    route = object.__new__(kind)
    route.current = None
    done = SimpleNamespace(wait=lambda seconds: now.__setitem__(0, now[0] + seconds) or False)
    monkeypatch.setattr(reader.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(reader, "GRACE", 0.01)
    for delays in ((2.0, 3.0), (7.0, 11.0)):
        monkeypatch.setattr(claude_route, "STOP_GRACE", delays)
        start = now[0]
        with pytest.raises(reader.Stuck, match="cleanup"):
            reader._cancel_and_wait(route, done)
        budgets.append(now[0] - start)
        assert budgets[-1] >= sum(delays) + 5.9
    assert budgets[1] - budgets[0] == pytest.approx(13.0, abs=0.01)


def test_expired_judge_cleanup_kills_deaf_child_group(tmp_path, places, monkeypatch):
    import signal

    children, ready, rule, reap = watch_cleanup_child(monkeypatch)
    judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[rule]), places))
    real_start, real_killpg = claude_route.Child.start, os.killpg
    killed = []

    def killpg(group, sig):
        if sig == signal.SIGKILL:
            killed.append(group)
        return real_killpg(group, sig)

    def start(child, *args):
        real_start(child, *args)
        assert ready.wait(60)
        real_wait = child.proc.wait

        def wait(timeout=None):
            if child.proc.pid not in killed:
                raise subprocess.TimeoutExpired("stand-in", timeout)
            return real_wait(timeout)

        monkeypatch.setattr(child.proc, "wait", wait)

    monkeypatch.setattr(claude_route.Child, "start", start)
    monkeypatch.setattr(claude_route.Child, "_stop_group", lambda child: None)
    monkeypatch.setattr(os, "killpg", killpg)
    try:
        with pytest.raises(reader.Stuck, match="cleanup"):
            judge.mark({"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)})
        assert_cleanup_group_gone(children)
        assert killed == [children[0].proc.pid]
    finally:
        reap()


def test_expired_outer_cleanup_forces_group_stop(monkeypatch):
    calls = []
    route = SimpleNamespace(cancel=lambda: calls.append("cancel"), force_stop=lambda: calls.append("kill"))
    with pytest.raises(reader.Stuck, match="cleanup"):
        reader._cancel_and_wait(route, SimpleNamespace(wait=lambda seconds: False), grace=0.001)
    assert calls[-1] == "kill"



class _GroupRoute:
    """A session route whose session owns a real process group, ended when the route is cancelled (fix2, I)."""

    def __init__(self, on_ready=lambda: None, on_cleanup=lambda: None, stuck=False):
        import threading

        self.ready, self.released, self.finished = (threading.Event() for _ in range(3))
        self.procs, self.on_ready, self.on_cleanup, self.stuck = [], on_ready, on_cleanup, stuck

    def session(self, *_):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
        self.procs.append(proc)
        self.ready.set()
        try:
            self.on_ready()
            self.released.wait(10)
        finally:
            proc.terminate()
            proc.wait(5)
            self.finished.set()
        if self.stuck:
            raise reader.Stuck("the stand-in's group could not be ended")
        return reader.SessionResult("reply", "late")

    def cancel(self):
        self.released.set()

    @property
    def cleanup_grace(self):
        self.on_cleanup()
        return 5.0

    def group_alive(self):
        try:
            os.killpg(self.procs[0].pid, 0)
            return True
        except ProcessLookupError:
            return False


def _interrupted_session(route, on_line):
    """``ask_session`` on the main thread with Python's handler installed and ``on_line(handled)`` traced on each
    line the main thread runs in the reader, ``handled`` the interrupts its handler has taken so far (the handler's
    own lines excepted); returns (what reached the caller, group alive)."""
    import signal

    handled = []

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != reader.__file__:
            return None
        if frame.f_code.co_name == "_handler":
            handled.append(True)
            return None

        def line(frame, event, arg):
            if event == "line":
                on_line(len(handled))
            return line
        return line

    previous, caught = signal.signal(signal.SIGINT, signal.default_int_handler), None
    try:
        sys.settrace(tracer)
        try:
            reader.ask_session(route, None, {"definitions": []}, seconds=10, grace=1)
        except BaseException as error:  # noqa: BLE001 - what reached the caller is the finding
            caught = error
        finally:
            sys.settrace(None)
        alive = route.group_alive()
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler, "the handler was not put back"
    finally:
        signal.signal(signal.SIGINT, previous)
        route.released.set()
        route.finished.wait(10)
    return caught, alive


@pytest.mark.parametrize("later", range(1, 9))
def test_three_interrupts_across_the_wait_and_the_cleanup_start(later):
    """Fix2 I (review): one interrupt in the wait, one on the ``later``-th line the main thread runs in the reader
    once the handler has taken the first (a sweep over the end of the wait and the start of the cleanup), one as
    the cleanup reads its budget. The caller is told only after the session's group is gone."""
    import signal
    import threading

    main, sent, lines = threading.main_thread(), [], []

    def deliver(at):
        if len(sent) == at:
            sent.append(True)
            signal.raise_signal(signal.SIGINT)

    def first():  # from the worker, once the session is up: the main thread is in its wait
        sent.append(True)
        signal.pthread_kill(main.ident, signal.SIGINT)

    route = _GroupRoute(on_ready=first, on_cleanup=lambda: deliver(2))
    caught, alive = _interrupted_session(route, lambda handled: handled and (lines.append(True) or
                                                                          len(lines) == later and deliver(1)))
    assert len(sent) == 3, "the test did not deliver its three interrupts"
    assert isinstance(caught, KeyboardInterrupt), repr(caught)
    assert not alive and route.finished.is_set(), "the caller was told while the session's group was alive"


@pytest.mark.parametrize("ending", ["reply", "stuck"])
def test_an_interrupt_right_after_the_end_of_a_session(ending):
    """Fix2 I (review): an interrupt on the first line the main thread runs after the session ended ends the call
    with ``KeyboardInterrupt`` (the group is gone); a worker's ``Stuck`` is never replaced by it."""
    import signal

    sent, route = [], _GroupRoute(stuck=ending == "stuck")
    route.cancel()  # the session ends at once, by itself

    def deliver(handled):
        if route.finished.is_set() and not sent:
            sent.append(True)
            signal.raise_signal(signal.SIGINT)

    caught, alive = _interrupted_session(route, deliver)
    assert sent, "the test did not deliver its interrupt"
    assert isinstance(caught, reader.Stuck if ending == "stuck" else KeyboardInterrupt), repr(caught)
    assert not alive


def test_a_kill_that_is_not_permitted_is_stuck(monkeypatch):
    """Fix2 I (review): a group that never answers "no such process" and whose kill fails with "not permitted" is
    not proven gone: ``Stuck``, never the ``PermissionError``."""
    child, _ = synthetic_child(monkeypatch)
    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.01, 0.01))
    monkeypatch.setattr(claude_route, "KILL_GRACE", 0.01)

    def killpg(group, sig):
        raise PermissionError("not permitted")

    monkeypatch.setattr(os, "killpg", killpg)
    with pytest.raises(claude_route.Stuck):
        child.wait(time.monotonic() + 1)


@pytest.mark.parametrize("ending", ["interrupt", "stuck", "stuck-then-interrupt"])
def test_the_command_ends_in_one_place(built, tmp_path, monkeypatch, capsys, ending):
    """Fix2 I: the chain command counts SIGINT with one handler; an interrupt exits 130 with one line, a group not
    proven gone exits 3 with one line naming no path, and an interrupt right after the handler is put back changes
    neither; the handler that was there is put back."""
    import signal

    home = tmp_path / "home"
    private_folder(home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))

    def chained(*args, **kwargs):  # the run itself, inside the command's real ``chain``
        if ending == "interrupt":
            signal.raise_signal(signal.SIGINT)  # counted: the run goes on to its one end
            return {"cases": []}
        raise reader.Stuck(f"the process group of {tmp_path} is not proven gone")

    real_signal = signal.signal

    def restoring(signum, handler):  # an interrupt right after the run's handler is put back
        got = real_signal(signum, handler)
        if ending == "stuck-then-interrupt" and handler is signal.default_int_handler:
            signal.raise_signal(signal.SIGINT)
        return got

    monkeypatch.setattr(claude_route.Account, "check", lambda program, **kw: SimpleNamespace(
        claude=program, home=kw["home"], temp=kw["temp"], ended_at=None, version="fake", identity="invented"))
    monkeypatch.setattr(chain, "_chain", chained)
    previous = real_signal(signal.SIGINT, signal.default_int_handler)
    try:
        monkeypatch.setattr(signal, "signal", restoring)
        code = run.main(["chain", "--built", str(built.base / "built"), "--cases", str(built.path), "--out",
                         str(tmp_path / "out"), "--reader", "claude-p", "--judge", "claude-p", "--claude",
                         str(tmp_path / "fake-only"), "--claude-home", str(tmp_path / "h"), "--claude-temp",
                         str(tmp_path)])
        monkeypatch.setattr(signal, "signal", real_signal)
        put_back = signal.getsignal(signal.SIGINT)
    finally:
        real_signal(signal.SIGINT, previous)
    err = capsys.readouterr().err
    assert code == (130 if ending == "interrupt" else 3)
    assert len(err.splitlines()) == 1 and ("interrupted" if ending == "interrupt" else "stuck") in err
    assert str(tmp_path) not in err and put_back is signal.default_int_handler


@pytest.mark.parametrize("ending", ["reply", "stuck"])
def test_an_interrupt_right_after_the_handler_is_put_back(monkeypatch, ending):
    """Fix2 I (review): an interrupt right after a direct call puts the caller's handler back never replaces the
    call's outcome: a worker's ``Stuck`` stays, and after a session that ended by itself it is counted and ends the
    call with ``KeyboardInterrupt`` (the group is gone), never lost."""
    import signal

    route, sent, real_signal = _GroupRoute(stuck=ending == "stuck"), [], signal.signal
    route.cancel()  # the session ends at once, by itself

    def restoring(signum, handler):
        got = real_signal(signum, handler)
        if handler is signal.default_int_handler and got == reader.INTERRUPTS._handler and not sent:
            sent.append(True)
            signal.raise_signal(signal.SIGINT)
        return got

    monkeypatch.setattr(signal, "signal", restoring)
    caught, alive = _interrupted_session(route, lambda handled: None)
    monkeypatch.setattr(signal, "signal", real_signal)
    assert sent, "the test did not deliver its interrupt"
    assert isinstance(caught, reader.Stuck if ending == "stuck" else KeyboardInterrupt), repr(caught)
    assert not alive


def test_a_count_left_by_an_interrupted_call_is_never_read(tmp_path, places):
    """Fix2 I: the count is read only inside a region; a later direct session on the main thread is not cancelled
    by an interrupt an earlier call already ended with."""
    import signal

    route = _GroupRoute()

    def deliver(handled):
        if route.ready.is_set() and not handled:
            signal.raise_signal(signal.SIGINT)

    caught, _ = _interrupted_session(route, deliver)
    assert isinstance(caught, KeyboardInterrupt)
    assert not reader.INTERRUPTS.pending()
    claude = claude_route.ClaudeReader(login(fake(tmp_path, [{"steps": [{"reply": "row 1"}]}]), places))
    child, ended, _, _ = claude.run_child([], "stand-in input", 30, lambda *a: None)
    assert ended and not child.cancelled


def test_a_leader_that_cannot_be_reaped_after_its_kill_is_stuck(monkeypatch):
    """Fix3 1: a kill that succeeds while the leader cannot be reaped (``TimeoutExpired``) is "stuck", never the
    error itself."""
    child, _ = synthetic_child(monkeypatch)
    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.01, 0.01))
    monkeypatch.setattr(claude_route, "KILL_GRACE", 0.01)
    killed = []

    def killpg(group, sig):
        if sig == 0:
            raise PermissionError("not yet")  # never proven gone
        killed.append(sig)

    def wait(timeout=None):
        if killed:
            raise subprocess.TimeoutExpired("claude", timeout)
        return 0

    monkeypatch.setattr(os, "killpg", killpg)
    child.proc.wait = wait
    with pytest.raises(claude_route.Stuck):
        child.wait(time.monotonic() + 1)


def test_a_kill_whose_reap_does_not_come_is_stuck_by_that_reap(monkeypatch):
    """Bot round 2: ``Child.kill`` itself, its group signal answered: the bounded reap ran, and its time out is the
    "stuck" (apart from the test above, where the group's probe alone could make it)."""
    import signal

    child, _ = synthetic_child(monkeypatch)
    signals, waits = [], []
    monkeypatch.setattr(os, "killpg", lambda group, sig: signals.append(sig))

    def wait(timeout=None):
        waits.append(timeout)
        raise subprocess.TimeoutExpired("claude", timeout)

    child.proc.wait = wait
    with pytest.raises(claude_route.Stuck) as caught:
        child.kill()
    assert signals == [signal.SIGKILL] and waits == [claude_route.KILL_GRACE]
    assert isinstance(caught.value.__cause__, subprocess.TimeoutExpired)


@pytest.mark.parametrize("when", ["before", "during"])
def test_the_set_up_checks_poll_the_count(tmp_path, places, monkeypatch, when):
    """Fix3 5: the version and login checks poll the count: one counted before starts neither, one that arrives
    during them ends the check within the stop sequence's time."""
    import signal
    import threading

    program = tmp_path / "slow-claude"  # bot round 1: it outlives every grace, and it has a descendant
    ready, descendant = tmp_path / "ready", tmp_path / "descendant"
    program.write_text(f"#!/bin/sh\nsleep 30 &\necho $! > {shlex.quote(str(descendant))}\n"
                       f"touch {shlex.quote(str(ready))}\nexec sleep 30\n",
                       encoding="utf-8")
    program.chmod(0o755)
    started, real_popen, main = [], subprocess.Popen, threading.main_thread()

    def popen(*args, **kwargs):
        started.append(True)
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    def when_ready():  # the check's child runs, its descendant too: then the interrupt; never one when it does not
        for _ in range(400):
            if ready.exists():
                signal.pthread_kill(main.ident, signal.SIGINT)
                return
            time.sleep(0.025)

    sender = threading.Thread(target=when_ready, daemon=True)
    previous, begun = signal.signal(signal.SIGINT, signal.default_int_handler), time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            with reader.INTERRUPTS.installed():
                if when == "before":
                    signal.raise_signal(signal.SIGINT)
                else:
                    sender.start()
                claude_route.Account.check(str(program), home=places.home, temp=places.temp)
    finally:
        if sender.ident is not None:
            sender.join(15)  # no interrupt from this test after it, whatever happened
        signal.signal(signal.SIGINT, previous)
    if when == "before":
        assert not started
        return
    assert ready.exists() and time.monotonic() - begun < 10  # not the child's own end, 30 s away
    pid = int(descendant.read_text())
    for _ in range(250):  # its whole group: the descendant is gone too
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.02)
    else:
        pytest.fail("the set-up check's descendant outlived the interrupt")


def test_the_command_never_puts_the_handler_back(built, tmp_path, monkeypatch):
    """Fix3 7: run as the command, ``chain`` keeps its counting handler until the process ends, so an interrupt
    right after the run's end cannot replace its "stuck" exit."""
    import runpy
    import signal

    home = tmp_path / "home"
    private_folder(home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(claude_route.Account, "check", lambda program, **kw: SimpleNamespace(
        claude=program, home=kw["home"], temp=kw["temp"], ended_at=None, version="fake", identity="invented"))
    monkeypatch.setattr(chain, "_chain", lambda *a, **k: (_ for _ in ()).throw(reader.Stuck("not proven gone")))
    monkeypatch.setattr(sys, "argv", ["run.py", "chain", "--built", str(built.base / "built"), "--cases",
                                      str(built.path), "--out", str(tmp_path / "out"), "--reader", "claude-p",
                                      "--judge", "claude-p", "--claude", str(tmp_path / "fake-only"),
                                      "--claude-home", str(tmp_path / "h"), "--claude-temp", str(tmp_path)])
    sent, returns = [], []

    def tracer(frame, event, arg):  # an interrupt as the run's handler region ends (its second return: the first
        if frame.f_code.co_name == "installed" and frame.f_code.co_filename == reader.__file__:  # is the yield)
            def at_return(frame, event, arg):
                if event == "return" and len(returns.append(True) or returns) == 2:
                    sent.append(True)
                    signal.raise_signal(signal.SIGINT)
                return at_return
            return at_return
        return None

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    caught = None
    try:
        sys.settrace(tracer)
        try:
            runpy.run_module("bench.instruments.memory_experiment.run", run_name="__main__")
        except BaseException as error:  # noqa: BLE001
            caught = error
        finally:
            sys.settrace(None)
        kept = signal.getsignal(signal.SIGINT)
    finally:
        signal.signal(signal.SIGINT, previous)
    assert sent and isinstance(caught, SystemExit) and caught.code == 3, repr(caught)
    assert kept == reader.INTERRUPTS._handler


def test_an_interrupt_counted_in_set_up_ends_as_the_interrupt(built, tmp_path, monkeypatch, capsys):
    """Fix3 8: an error that reaches the command's top level in set-up after an interrupt was counted ends as the
    interrupt (130), not as a refusal (2)."""
    import signal

    home = tmp_path / "home"
    private_folder(home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))

    def refused(program, **kwargs):
        signal.raise_signal(signal.SIGINT)
        raise RehearsalError("the command line `claude` was not found")

    monkeypatch.setattr(claude_route.Account, "check", refused)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        code = run.main(["chain", "--built", str(built.base / "built"), "--cases", str(built.path), "--out",
                         str(tmp_path / "out"), "--reader", "claude-p", "--judge", "claude-p", "--claude",
                         str(tmp_path / "fake-only"), "--claude-home", str(tmp_path / "h"), "--claude-temp",
                         str(tmp_path)])
    finally:
        signal.signal(signal.SIGINT, previous)
    err = capsys.readouterr().err
    assert code == 130 and len(err.splitlines()) == 1 and "interrupted" in err


def test_a_receipt_stays_while_a_descendant_of_an_ended_leader_is_alive(tmp_path, places, monkeypatch):
    """Fix4 3 (row 22): the leader exited and its pipes are drained while a descendant of its group stays alive (here
    one that no signal of the stop sequence ends): the process receipt is NOT cleared and the call ends "stuck", so
    no later session of the run starts; the continuation refuses while the group is present
    (``test_resume_checks_previous_process_group``)."""
    import signal

    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.1, 0.1))
    monkeypatch.setattr(claude_route, "KILL_GRACE", 0.1)
    account = claude_route.Account(sys.executable, "test", "test", "test", places.home, places.temp)
    monkeypatch.setattr(claude_route.ClaudeJudge, "flags", lambda self, schema: ["-c", DESCENDANT])
    real_killpg, groups = os.killpg, []

    def killpg(group, sig):  # the member survives every signal; the probe (signal 0) is real
        groups.append(group)
        if sig == 0:
            return real_killpg(group, 0)

    monkeypatch.setattr(os, "killpg", killpg)
    judge = claude_route.ClaudeJudge(account)
    judge.private = tmp_path
    try:
        with pytest.raises(claude_route.Stuck):
            judge.mark({"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)},
                       seconds=10)
        receipts = list(tmp_path.glob("*.process.json"))
        assert len(receipts) == 1 and json.loads(receipts[0].read_text())["pid"] == groups[0]
    finally:
        monkeypatch.setattr(os, "killpg", real_killpg)
        for group in set(groups):
            try:
                real_killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize("when", ["before-the-child", "between-sessions"])
def test_an_interrupt_before_a_child_or_between_sessions_starts_none(built, tmp_path, places, monkeypatch, capsys,
                                                                     when):
    """Fix4 4 (row 25): an interrupt after the worker started and before the session registered its child, and one
    between two sessions, each end the run through the command (exit 130, one line) with no further session."""
    import signal
    import threading

    home = tmp_path / "home"
    private_folder(home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    program = fake(tmp_path, [{"steps": [{"reply": "row 1"}]}], [{"steps": [{"reply": "right"}]}])
    route = claude_route.ClaudeReader(login(program, places))
    main, sent, pauses = threading.main_thread(), [], []
    real_run_child, real_pause = claude_route.ClaudeReader.run_child, claude_route.ClaudeReader.pause

    def run_child(self, *args, **kwargs):  # in the worker, before the child exists
        if when == "before-the-child" and not sent:
            sent.append(True)
            signal.pthread_kill(main.ident, signal.SIGINT)
            assert self.current["cancelled"].wait(10), "no cancel came"
        return real_run_child(self, *args, **kwargs)

    def pause(self):  # the second session's pause: the first has ended
        pauses.append(True)
        if when == "between-sessions" and len(pauses) == 2 and not sent:
            sent.append(True)
            signal.raise_signal(signal.SIGINT)
        return real_pause(self)

    real_init, launched = claude_route.Child.__init__, []

    def counted(child, *args, **kwargs):  # every process the route launches, whether or not it reports
        launched.append(True)
        return real_init(child, *args, **kwargs)

    monkeypatch.setattr(claude_route.Child, "__init__", counted)
    monkeypatch.setattr(claude_route.ClaudeReader, "run_child", run_child)
    monkeypatch.setattr(claude_route.ClaudeReader, "pause", pause)
    monkeypatch.setattr(run, "READERS", {"claude-p": lambda *_: route})
    monkeypatch.setattr(run, "JUDGES", {"claude-p": lambda *_: claude_route.ClaudeJudge(route.account)})
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        code = run.main(["chain", "--built", str(built.base / "built"), "--cases", str(built.path), "--out",
                         str(tmp_path / "run"), "--reader", "claude-p", "--judge", "claude-p"])
    finally:
        signal.signal(signal.SIGINT, previous)
    err = capsys.readouterr().err
    assert sent and code == 130 and len(err.splitlines()) == 1 and "interrupted" in err
    assert len(launched) == (0 if when == "before-the-child" else 1)


# The command line's automatic model fallback is switched off (harness11): the shapes of the live facts of 2.1.353.
NO_FALLBACK = {"type": "system", "subtype": "model_refusal_no_fallback", "original_model": claude_route.MODEL,
               "api_refusal_category": "invented"}
REFUSED = [{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}}, {"event": NO_FALLBACK},
           {"event": {"type": "assistant", "error": "invalid_request", "is_api_error_message": True, "message": {
               "id": "refused", "model": claude_route.SYNTHETIC, "role": "assistant", "stop_reason": "refusal",
               "content": [{"type": "text", "text": "The request was refused."}],
               "usage": {"input_tokens": 1, "output_tokens": 1}}}},
           {"event": {"type": "result", "subtype": "success", "is_error": True, "stop_reason": "refusal",
                      "terminal_reason": "api_error", "result": "The request was refused.", "num_turns": 2,
                      "usage": {"input_tokens": 3, "output_tokens": 1}}}]
SWITCHED_OFF = ("CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK", "CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK",
                "CLAUDE_CODE_DISABLE_FAST_MODE")


def test_every_child_of_every_kind_runs_with_the_fallback_switched_off(built, tmp_path, places, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    plan, rules = chain_plan(built)
    program = fake(tmp_path, rules, [{"steps": [{"reply": "wrong"}]}], **plan)
    chain.chain(built.base / "built", built.path, tmp_path / "run", claude_route.ClaudeReader(login(program, places)),
                claude_route.ClaudeJudge(login(program, places)))
    seen = records_of(program)
    kinds = [("auth" if "auth" in e["args"] else "version" if "--version" in e["args"] else
              "judge" if "--json-schema" in e["args"] else "reader or control") for e in seen]
    assert set(kinds) == {"auth", "version", "reader or control", "judge"} and kinds.count("reader or control") >= 10
    assert all(e["env"].get(name) == "1" for e in seen for name in SWITCHED_OFF)


def test_a_refused_session_is_its_own_outcome_and_the_run_goes_on(built, tmp_path, places, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    plan, rules = chain_plan(built)
    second = {**built.case, "question": "Which shelf holds the jars?", "expected": "shelf 2", "stale": ""}
    cases = tmp_path / "cases.jsonl"  # the refused case, then a case at the same moment that is answered
    cases.write_text(json.dumps(built.case) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
    run.asof(built.base / "store.sqlite3", built.base / "home" / "lcm_payloads", cases, tmp_path / "built")
    rules[1:] = [{"if": QUESTION, "steps": REFUSED[1:]}, {"steps": [{"reply": "shelf 2"}]}]  # on the pinned model
    program = fake(tmp_path, rules, [{"steps": [{"reply": "wrong"}]}], **plan)
    out = tmp_path / "run"
    record = chain.chain(tmp_path / "built", cases, out, claude_route.ClaudeReader(login(program, places)),
                         claude_route.ClaudeJudge(login(program, places)))
    first, then = (case["arms"] for case in record["cases"])
    refused = [a for a in first if "outcome" in first[a]]
    assert len(refused) == 4 and all(first[a]["outcome"] == "route error" and first[a]["mark"] == marks.FAILED and
                                     first[a]["by"] == "code" and first[a]["model_refusals"] == 1 for a in refused)
    assert all(then[a]["outcome"] == "reply" and then[a]["mark"] == "right" and then[a]["by"] == "code" and
               then[a]["model_refusals"] == 0 for a in refused)  # the run went on to the next case
    assert record["complete"] and len(record["control"]) == len(prompt.ARMS)  # and to its end
    assert not [e for e in records_of(program) if "--json-schema" in e["args"]]  # no judge call
    assert record["sessions_started"] == record["sessions_counted"] == {"reader": 8, "control": 6, "judge": 0}
    assert "abandoned" not in record and not any(record.get("provider_stops", {}).values())
    private = json.loads((out / chain.PRIVATE / chain.CASES / "case-0.json").read_text())
    assert {private["arms"][a]["log"][-1]["cause"] for a in refused} == {"the model refused the request"}


@pytest.mark.parametrize("sign", [
    {"event": {"type": "system", "subtype": "model_refusal_fallback", "trigger": "refusal", "direction": "retry",
               "scope": "session", "original_model": claude_route.MODEL, "fallback_model": "claude-opus-5"}},
    {"event": {"type": "assistant", "message": {"id": "f", "model": claude_route.MODEL, "role": "assistant",
                                                "content": [{"type": "fallback"}], "usage": {"input_tokens": 1}}}},
], ids=["the fallback event", "a fallback content block"])
def test_a_sign_of_the_fallback_stops_the_run_with_no_other_models_message(built, tmp_path, places, sign):
    with pytest.raises(reader.RouteStop) as stop:
        session_of(tmp_path, places, built, [{"steps": [sign, {"reply": "row 1"}]}])
    assert stop.value.word == "model"


def test_a_sign_of_the_fallback_in_the_judges_stream_stops_the_run(tmp_path, places):
    sign = {"type": "system", "subtype": "model_refusal_fallback", "original_model": claude_route.MODEL}
    judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[{"steps": [{"event": sign},
                                                                                  {"reply": "right"}]}]), places))
    item = {"id": "j1", "question": "Which door?", "expected": "blue", "stale": "", "reply": "blue",
            "marks": list(marks.MARKS)}
    with pytest.raises(reader.RouteStop) as stop:
        judge.mark(item)
    assert stop.value.word == "model"


def test_a_refusal_with_no_fallback_event_is_no_route_stop(built, tmp_path, places):
    (outcome, reply, _, counts, log), _, _ = session_of(tmp_path, places, built, [{"steps": REFUSED}])
    assert (outcome, reply, log[-1]["cause"], counts["model_refusals"]) == (
        "route error", None, "the model refused the request", 1)


@pytest.mark.parametrize("steps, cause, count", [
    (REFUSED[:3], "the session gave no result", 1),  # cut after the command line's refusal message: its cause stays
    (REFUSED[:1] + REFUSED[2:3], "the session gave no result", 1),  # the message alone, with no event
    (REFUSED[:2], "the session gave no result", 1),  # the event alone, with no message
    (REFUSED, "the model refused the request", 1),  # a whole refusal: counted once, not once per sign
    (REFUSED[:1], "the session gave no result", 0),  # a cut stream with no sign of a refusal
], ids=["message and event", "message", "event", "whole", "no refusal"])
def test_a_refusal_is_counted_from_its_evidence_even_with_no_result(built, tmp_path, places, steps, cause, count):
    (outcome, _, _, counts, log), _, _ = session_of(tmp_path, places, built, [{"steps": steps}])
    assert (outcome, log[-1]["cause"], counts["model_refusals"]) == ("route error", cause, count)
